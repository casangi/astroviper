#pragma once

// The device side of asp=gpu (astroviper._kernels.gpu.aspclean), compiled only
// into _aspclean_dev_ext: asp_clean_fast.cpp and bindings.cpp built again with
// ASP_DEVICE=1. Every use of this header in those files sits in an
// "#if ASP_DEVICE ... [#else <the fast's line>] #endif" block, so the fast
// module (_aspclean_fast_ext) is built from the same bytes as before
// (tools/check_device_blocks.py checks it).
//
// Part 1, the host side of the contract:
//  * Sum: a sum of squares with a radius, so that a sum the device adds in
//    another order than the reference's serial loop can still decide;
//  * CertifiedStopTest: the reference's divergence test
//    (deconvolvers::PlaneStopTest<double>, plane_stop_test.hpp) on such sums.
//    It returns the reference's decision whenever every sum consistent with
//    the radii gives the same one, and throws Uncertain otherwise. On exact
//    sums (radius 0) it is PlaneStopTest<double>, decision for decision;
//  * Uncertain, NonFinite and DeviceFailure: the three reasons a plane is
//    replayed on the host from its snapshot (DESIGN P6);
//  * the test-only overrides ASTROVIPER_KERNELS_TEST_ASP_<KNOB>
//    (_kernels/_knobs.py: override_name("asp", knob)).
//
// Part 2, the device step (DESIGN §5):
//  * DeviceTable: what gpu/aspclean.py gives the module for a call
//    (_set_device): the CUDA context, the kernels' CUfunction handles, the
//    slots (per slot a stream and its device buffers; with shared_psf one PSF
//    buffer for all), the pixel floor and the test knobs, and the call's
//    counts (DeviceStats); the calling thread's table is thread_table();
//  * DeviceLink<T>: one plane on one slot. enter() uploads the PSF as doubles
//    (once per plane), the scale-0 box mask as bytes (once per plane, checked
//    to be exactly 0.0 or 1.0) and the residual; step() runs one Hogbom-mode
//    point update on the device (cuda/asp_exact.cu) and returns the box's
//    extrema and its sum of squares as a Sum; leave() downloads the residual;
//  * StepResult and its decoding into the values of the host's serial scans
//    (masked_peak: peakResidualMasked; search_extrema: the scale-0
//    find_max_abs_mask_box).
//
// Part 3, a plane's device mode inside the fast cleaner (DESIGN §5, P6):
//  * PlaneDevice<T>: made by clean_plane for every plane it cleans, it holds
//    the plane's snapshot (its residual and model at the first write), its
//    slot (taken at the plane's first write, returned at its end) and its
//    DeviceLink, applies the test knobs, and restores the snapshot for the
//    replay;
//  * call_table() and ThreadTable: the calling thread's table, gated on its
//    floating-point state, carried to the threads of a cube's workers.
//
// Stage 2 (asp_gpu_exec.hpp, included after the replay reasons, DESIGN §6):
// the table places the device passes (Placement) and holds their kernels
// (PassKernels) and each slot's stage-2 buffers (Stage2Buffers). A plane takes
// its slot at its first device pass or its first write, whichever comes first
// (the snapshot stays at the first write), and DeviceLink keeps the residual,
// and the model from the scale updates on, as two copies, each valid or stale
// (DESIGN §6.2, residency): a copy moves only to a side whose copy is stale,
// a host write makes the device's stale and a device write the host's.
//  * SetupProbe, probe_setup: the setup passes' outputs of one cleaner, for
//    the dev module's _pass_check (tests).

#include <xmmintrin.h>  // _mm_getcsr: the dev module is built for x86-64 only

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "asp_clean.hpp"  // deconvolvers::PlaneStopTest, DivergenceControl, StopReason
#include "cuda_driver.hpp"
#include "strict_fp.hpp"

namespace aspdev {

// ---------------------------------------------------------------------------
// The reasons a plane leaves the device and is replayed on the host.
// ---------------------------------------------------------------------------

// Their common base, which clean_plane's replay frame catches; reason() is the
// name the trace counts the replay under (replay_reasons).
struct Replay : std::runtime_error {
    using std::runtime_error::runtime_error;
    virtual const char* reason() const noexcept = 0;
};

// A decision that the radius of a sum leaves open (CertifiedStopTest), or a
// read of a sum that the device left inexact (require_exact).
struct Uncertain : Replay {
    using Replay::Replay;
    const char* reason() const noexcept override { return "uncertain"; }
};

// A device step produced a value that is not finite. An overflow to +-inf
// would still be the reference's bits, but a NaN made on the device (inf -
// inf) is the GPU's default NaN, not SSE2's, so the device never carries a
// value that is not finite forward.
struct NonFinite : Replay {
    using Replay::Replay;
    const char* reason() const noexcept override { return "nonfinite"; }
};

// A CUDA call failed (or a test knob made it fail). The later planes of the
// call then stay on the host.
struct DeviceFailure : Replay {
    using Replay::Replay;
    const char* reason() const noexcept override { return "device_failure"; }
};

// ---------------------------------------------------------------------------
// Sums with a radius.
// ---------------------------------------------------------------------------

// The reference's sum of squares s of the scale-0 box, or a value near it:
// s lies in [value - radius, value + radius]. radius 0 means value is s
// itself (the host's serial sum, the reference's own loop and order); any
// other radius must be finite and positive, with a finite value >= 0 and a
// finite value + radius (a device sum, see below), or the sum decides nothing.
//
// Why a device sum gets the radius 4 n u value (DESIGN §4 P4). The reference
// adds the n terms x_k = v_k * v_k >= 0 of the box serially from +0 in
// row-major order: s_ser. The device forms the same x_k bit for bit and adds
// them in a tree whose longest path has h <= n - 1 additions: s_par. With
// u = 2^-53, gamma_m = m u / (1 - m u) and S the exact sum of the x_k,
// Higham's bound for terms >= 0 gives |s_ser - S| <= gamma_(n-1) S and
// |s_par - S| <= gamma_h S, so
//   |s_ser - s_par| <= 2 gamma_(n-1) S <= 2 gamma_(n-1) s_par / (1 - gamma_h)
//                   <= 2.00001 n u s_par            for n u <= 2^-20.
// The radius 4 n u s_par is computed in double: 4 n u is exact (n < 2^53) and
// its product with s_par loses at most half an ulp, or 2^-1075 where it is
// subnormal; the bounds lo = value - radius and hi = value + radius lose at
// most u value more each. The slack 4 n u - 2.00001 n u covers both:
// (1.99999 n - 1) u s_par >= 2^-1075 holds for every n >= 1 once s_par is
// normal (s_par >= 2^-1022). Below that, every partial sum of either order is
// subnormal (the terms are >= 0 and add up to no more than s_par), additions
// with a subnormal result are exact, and so s_ser = s_par = S: no radius is
// needed (n = 1 needs none either: both sums are x_1). Addition never
// underflows with an error, and FP64 is never flushed on the device. s_par = 0
// means every term is +0, so s_ser = +0 and the radius is 0. A device sum that
// is not finite, or whose hi is not, is not a Sum: the plane replays
// (NonFinite).
struct Sum {
    double value = 0.0;
    double radius = 0.0;
};

// Throws Uncertain unless every radius is 0: a decision of the reference that
// reads a sum the device left inexact (the bounding-box sum of squares, which
// the device does not compute, has radius +inf there). The runlong tests and
// the stop after a Hogbom run read it; by design they never see a device sum
// (DESIGN §4 P5), and this guard keeps a future path from deciding on one.
template <typename... Radius>
inline void require_exact(const char* where, Radius... radius) {
    if (((radius != 0.0) || ...))
        throw Uncertain(std::string("asp device: ") + where + " read a sum of squares the device left inexact");
}

// ---------------------------------------------------------------------------
// CertifiedStopTest: PlaneStopTest<double>::check_divergence on Sums.
// ---------------------------------------------------------------------------
//
// The reference's test (plane_stop_test.hpp), with T = double:
//   peak not finite                         -> STOP_DIVERGED;
//   first call: start_peak = peak, min = s;
//   if max_iter_divergence >= 0:
//     peak > peak_factor * start_peak       -> STOP_DIVERGED;
//     s > rms_factor * rms_factor * min     ("above") ? ++n_above >= max_iter_divergence -> STOP_DIVERGED
//                                                     : n_above = 0;
//   if (s < min) min = s;                   -> STOP_NONE.
// Only the "above" decision reads a sum. Here the current sum is known as
// [lo, hi] = [value - radius, value + radius] (lo = hi = value when exact),
// and the lowest sum so far as [mLo, mHi], updated as
//   mLo = lo if lo < mLo,  mHi = hi if hi < mHi,
// the reference's own update applied to each end. It is exact because
// min(s, m) is monotone in both: invariant I: either the reference's min m and
// both ends are NaN (its first sum was an exact NaN: s < NaN is false, so it
// stays NaN), or none is and mLo <= m <= mHi. With every radius 0 the ends are
// the reference's min itself, bit for bit.
//
// With c = rms_factor * rms_factor (>= +0, or NaN; f * f is never negative)
// and t(m) = c * m, both rounded as the reference rounds them, t is monotone in
// m where it is not NaN (the exact product is, and rounding to nearest is
// monotone; for c = +inf, t = -inf, NaN, +inf on m < 0, = 0, > 0). With
// tLo = t(mLo), tHi = t(mHi), the decision, in this order:
//   R1 lo > tHi                -> above;
//   R2 hi <= tLo               -> not above;
//   R3 tLo and tHi are NaN     -> not above;
//   R4 an exact NaN sum        -> not above;
//   otherwise                  -> throw Uncertain (the plane replays).
// Soundness: take any s in [lo, hi] and m in [mLo, mHi] (I).
//   R1: tHi is not NaN. If t(m) is NaN, then (c = +inf, m = 0) or
//       (c = 0, m = +-inf). In the first case mHi >= 0, so tHi is NaN or
//       +inf, and lo > tHi is false. In the second, mHi = m, so tHi is NaN:
//       a non-exact Sum has finite ends, so m = -inf was an exact sum, whose
//       hi = -inf bounds mHi, and m = +inf means every sum so far was an
//       exact +inf. So t(m) is not NaN, and t(m) <= tHi < lo <= s: the
//       reference is above.
//   R2: tLo is not NaN; t(m) is NaN or t(m) >= tLo >= hi >= s: either way
//       s > t(m) is false.
//   R3: c NaN gives t(m) NaN. c = +inf: tLo = tHi = NaN means mLo = mHi = 0,
//       so m = 0 and t(m) NaN. c = 0: mLo and mHi are +-inf, which only exact
//       sums set (as in R1: mLo = -inf needs an exact -inf, which makes mHi
//       -inf too), so m = mLo = mHi and t(m) is NaN. s > NaN is false.
//   R4: NaN > t(m) is false.
// Completeness on exact sums: when every radius so far is 0, lo = hi = s and
// mLo = mHi = m (bitwise), so tLo = tHi = t. If t is NaN, R3; if s is NaN, R4;
// otherwise s > t (R1) or s <= t (R2). Each gives the reference's decision,
// and the counter, the start peak and the min then change as in the
// reference: with exact sums this class is PlaneStopTest<double>, decision for
// decision (T2 of DESIGN §11 checks it on 10^4 sequences). The peak tests read
// only the peak, which the host always has exactly.
//
// A call that throws leaves the state unchanged (the decision is taken before
// any update), so the caller may report it; the plane is replayed anyway.
// A non-exact Sum that is not as Sum requires throws Uncertain too.
//
// Margins in production (DESIGN §4 P5): s / min <= 1.0007 against c = 1.69,
// so a device sum is uncertain only if s / (c m) lies within about 5e-9 of 1.
class CertifiedStopTest {
public:
    using Control = deconvolvers::DivergenceControl<double>;

    // An exact sum (the residual-component phase's own serial sum).
    int check_divergence(double peak, double sum_squares, const Control& control) {
        return check_divergence(peak, Sum{sum_squares, 0.0}, control);
    }

    int check_divergence(double peak, Sum sum, const Control& control) {
        if (!std::isfinite(peak)) return deconvolvers::STOP_DIVERGED;
        const bool exact = sum.radius == 0.0;
        double lo = sum.value, hi = sum.value;
        if (!exact) {
            if (!(sum.radius > 0.0) || !std::isfinite(sum.radius) || !std::isfinite(sum.value) ||
                !(sum.value >= 0.0) || !std::isfinite(sum.value + sum.radius))
                throw Uncertain("asp device: a sum of squares with no usable radius");
            lo = sum.value - sum.radius;
            hi = sum.value + sum.radius;
        }
        const bool first = !started_;
        const double startPeak = first ? peak : startPeak_;
        const double mLo = first ? lo : minLo_;
        const double mHi = first ? hi : minHi_;
        bool peakAbove = false, above = false;
        if (control.max_iter_divergence >= 0) {
            peakAbove = peak > control.peak_factor * startPeak;
            if (!peakAbove) above = decideAbove(lo, hi, exact && std::isnan(sum.value), mLo, mHi, control);
        }
        // The reference's updates, in its order.
        if (first) {
            started_ = true;
            startPeak_ = peak;
            minLo_ = lo;
            minHi_ = hi;
        }
        lastAbove_ = above;
        if (control.max_iter_divergence >= 0) {
            if (peakAbove) return deconvolvers::STOP_DIVERGED;
            if (above) {
                if (++nAbove_ >= control.max_iter_divergence) return deconvolvers::STOP_DIVERGED;
            } else {
                nAbove_ = 0;
            }
        }
        if (lo < minLo_) minLo_ = lo;
        if (hi < minHi_) minHi_ = hi;
        return deconvolvers::STOP_NONE;
    }

    // The state, for _stop_test_trace (tests).
    bool started() const { return started_; }
    double start_peak() const { return startPeak_; }
    double min_lo() const { return minLo_; }
    double min_hi() const { return minHi_; }
    int n_above() const { return nAbove_; }
    bool last_above() const { return lastAbove_; }

private:
    static bool decideAbove(double lo, double hi, bool exactNaN, double mLo, double mHi, const Control& control) {
        // The reference's expression, rms_factor * rms_factor * min, at each end.
        const double tLo = control.rms_factor * control.rms_factor * mLo;
        const double tHi = control.rms_factor * control.rms_factor * mHi;
        if (lo > tHi) return true;                         // R1
        if (hi <= tLo) return false;                       // R2
        if (std::isnan(tLo) && std::isnan(tHi)) return false;  // R3
        if (exactNaN) return false;                        // R4
        throw Uncertain("asp device: the divergence test is uncertain on a device sum of squares");
    }

    bool started_ = false;
    double startPeak_ = 0.0;
    double minLo_ = 0.0, minHi_ = 0.0;
    int nAbove_ = 0;
    bool lastAbove_ = false;
};

// ---------------------------------------------------------------------------
// Test-only overrides, ASTROVIPER_KERNELS_TEST_ASP_<KNOB> (_knobs.py's scheme).
// ---------------------------------------------------------------------------
//
//   ..._UNCERTAIN=1   every device sum's radius x 1e12, so that the divergence
//                     test is uncertain and the plane replays;
//   ..._NONFINITE=k   the k-th device step of each plane reports a value that
//                     is not finite (k >= 1; 0 is off);
//   ..._FAIL=k        the k-th device step of each plane fails (DeviceFailure);
//   ..._POISON=1      the host residual is filled with NaN while the device
//                     holds the plane, so that a host read the device sites
//                     missed (no ensureHost) changes the bits.
// Unset, empty or 0 is off. Any other value throws std::invalid_argument
// (ValueError in Python) naming the variable, as _knobs.count does.
struct TestKnobs {
    double radius_scale = 1.0;
    std::int64_t nonfinite_at = 0;
    std::int64_t fail_at = 0;
    bool poison = false;
};

inline constexpr const char* kTestKnobPrefix = "ASTROVIPER_KERNELS_TEST_ASP_";

namespace detail {

// A count of decimal digits only (no sign, space or underscore), at most 18 of
// them; -1 for anything else.
inline std::int64_t knob_count(const std::string& value) {
    if (value.empty() || value.size() > 18) return -1;
    std::int64_t n = 0;
    for (const char c : value) {
        if (c < '0' || c > '9') return -1;
        n = n * 10 + (c - '0');
    }
    return n;
}

}  // namespace detail

// The knobs from `get` (the variable's value, or null when it is unset; in
// the module, std::getenv).
inline TestKnobs parse_test_knobs(const std::function<const char*(const char*)>& get) {
    TestKnobs knobs;
    auto read = [&](const char* knob, const char* expected, bool flag) -> std::int64_t {
        const std::string name = std::string(kTestKnobPrefix) + knob;
        const char* raw = get(name.c_str());
        if (raw == nullptr || raw[0] == '\0') return 0;
        const std::string value(raw);
        const std::int64_t n = detail::knob_count(value);
        if (n < 0 || (flag && n > 1))
            throw std::invalid_argument(name + "='" + value + "': expected " + expected);
        return n;
    };
    if (read("UNCERTAIN", "0 or 1", true) != 0) knobs.radius_scale = 1e12;
    knobs.nonfinite_at = read("NONFINITE", "a device step count >= 0", false);
    knobs.fail_at = read("FAIL", "a device step count >= 0", false);
    knobs.poison = read("POISON", "0 or 1", true) != 0;
    return knobs;
}

}  // namespace aspdev

// Stage 2's executor and passes (Pass, Placement, PassKernels, Stage2Buffers, Transfers, ExecSlot), which throw
// DeviceFailure.
#define ASPDEV_REPLAY_REASONS 1
#include "asp_gpu_exec.hpp"

namespace aspdev {

// ===========================================================================
// Part 2: the device step.
// ===========================================================================

// The layouts that cuda/asp_exact.cu writes, and its launch shapes.
inline constexpr std::size_t kRowBytes = 48;     // RowPartial: the partials of one box row
inline constexpr std::size_t kResultBytes = 64;  // StepOut: one step's result
inline constexpr unsigned int kStepThreads = 256;
inline constexpr unsigned int kFinishThreads = 1024;
// The largest plane side and box the device takes: the kernels index columns
// in int with a stride of kStepThreads, and the radius of a device sum needs
// n u <= 2^-20 (Sum).
inline constexpr int kMaxSide = 1 << 30;
inline constexpr double kMaxBoxPixels = 0x1p33;

// StepOut of cuda/asp_exact.cu, as the host reads it.
struct StepWords {
    double mx, mn, s, v00;
    std::int64_t kmx, kmn;
    std::uint32_t flag, acc;
    std::int64_t pad;
};
static_assert(sizeof(StepWords) == kResultBytes, "StepWords is asp_exact.cu's StepOut");
static_assert(offsetof(StepWords, acc) == kStepFlagWordOffset, "a pass's flag word is the step's acc");

// The scale-0 mask box of a plane, inclusive (the fast's Box).
struct BoxIndex {
    int i0 = 0, j0 = 0, i1 = -1, j1 = -1;
    bool empty() const { return i1 < i0 || j1 < j0; }
    std::int64_t width() const { return static_cast<std::int64_t>(i1) - i0 + 1; }
    std::int64_t height() const { return static_cast<std::int64_t>(j1) - j0 + 1; }
};

// The overlap of a point component's shifted PSF with the plane, as the
// fast's point update computes it (and the reference's, asp_clean.cpp): the
// pixels [i0, i1) x [j0, j1) get r(i, j) - sf * psf(i + di, j + dj).
struct Overlap {
    int i0, i1, j0, j1, di, dj;
};
inline Overlap point_overlap(int nx, int ny, int posI, int posJ) {
    const int di = nx / 2 - posI, dj = ny / 2 - posJ;
    return Overlap{std::max(0, -di), std::min(nx, nx - di), std::max(0, -dj), std::min(ny, ny - dj), di, dj};
}

// One device step's result: over the box, after the update, the largest and
// the smallest v = double(r) * mask with the lowest linear index (j * nx + i)
// of each (DESIGN Lemma L1), v at (0, 0) (when the box holds it), and the sum
// of the v * v with its radius.
struct StepResult {
    double mx = 0.0, mn = 0.0;
    std::int64_t kmx = 0, kmn = 0;
    double v00 = 0.0;
    Sum sum;
};

// peakResidualMasked's return value, with its peakSigned_, from a step's
// extrema: its scan starts at maxVal = minVal = +0.0 and takes a value only
// when it is strictly larger (smaller), so maxVal is the box's largest v when
// that is > 0 (every v equal to it has its bits) and +0.0 otherwise; minVal
// likewise.
inline double masked_peak(const StepResult& r, double& peakSigned) {
    const double maxVal = r.mx > 0.0 ? r.mx : 0.0;
    const double minVal = r.mn < 0.0 ? r.mn : 0.0;
    peakSigned = std::fabs(maxVal) >= std::fabs(minVal) ? maxVal : minVal;
    return std::max(std::fabs(maxVal), std::fabs(minVal));
}

// The scale-0 find_max_abs_mask_box's result from a step's extrema: its scan
// starts at +0.0 at (0, 0), or at v(0, 0) when the box is the whole image
// (`whole`), and takes a pixel only when its value is strictly larger
// (smaller): by Lemma L1 that is the start unless the box's largest v exceeds
// it, and then the value at the lowest index that holds it; then
// |min| > |max| picks the minimum.
inline void search_extrema(const StepResult& r, bool whole, int nx, double& maxAbs, int& posI, int& posJ) {
    const double start = whole ? r.v00 : 0.0;
    double mx = start, mn = start;
    std::int64_t kmx = 0, kmn = 0;
    if (r.mx > mx) { mx = r.mx; kmx = r.kmx; }
    if (r.mn < mn) { mn = r.mn; kmn = r.kmn; }
    std::int64_t k = kmx;
    maxAbs = mx;
    if (std::abs(mn) > std::abs(mx)) { maxAbs = mn; k = kmn; }
    posI = static_cast<int>(k % nx);
    posJ = static_cast<int>(k / nx);
}

// The radius of a device sum s of n terms (Sum): 4 n u s, where 4 n u is
// exact (n <= kMaxBoxPixels) and the product rounds once.
inline double sum_radius(double n, double s) { return (4.0 * n * 0x1p-53) * s; }

// One slot: a stream and the device buffers of one plane at a time (DESIGN
// §10, D1), allocated from CuPy's pool by gpu/aspclean.py, with their sizes.
struct Slot {
    cudadrv::CUstream stream = nullptr;
    cudadrv::CUdeviceptr residual = 0, psf = 0, mask = 0, rows = 0, result = 0;
    std::size_t residualBytes = 0, psfBytes = 0, maskBytes = 0, rowsBytes = 0;
    void* pinned = nullptr;  // kResultBytes of page-locked host memory
    Stage2Buffers stage2;    // stage 2's buffers (DESIGN §10, D2; absent: 0)
    std::shared_ptr<ExecCache> exec = make_exec_cache();  // what the executor keeps between passes (R4, R7)
};

// The counts of a call (its table's), for the trace (_take_device_stats). The
// planes add theirs at their end; times are summed over the planes.
struct DeviceStats {
    std::int64_t planes = 0;      // planes that entered the device at least once
    std::int64_t runs = 0;        // entries, HOST -> DEVICE
    std::int64_t iterations = 0;  // device steps
    std::int64_t snapshots = 0;   // replay snapshots taken (a plane's first write)
    std::int64_t replays = 0;
    std::int64_t uncertain = 0, nonfinite = 0, device_failure = 0;  // the replays by reason
    std::int64_t fp_state = 0;    // calls or planes kept on the host by the thread's MXCSR
    bool failed = false;          // a DeviceFailure: the later planes of the call stayed on the host
    bool declined = false;        // the call ran the reference (the fast's decline rule)
    std::string failure;          // the first DeviceFailure's message (empty: none)
    double upload_s = 0.0, step_s = 0.0, download_s = 0.0;
    std::array<std::int64_t, kPassCount> passes{};  // stage 2: the device passes run, by pass
    double pass_s = 0.0;                            // their seconds, but for the nested ones (pass_nested_s)
    double pass_nested_s = 0.0;  // the passes' nested seconds: their link's uploads, measures and downloads, which
                                 // upload_s, step_s and download_s count (so pass_s excludes them, R2)
    std::int64_t upload_bytes = 0, download_bytes = 0;  // every copy to and from the device
    std::int64_t lazy_sums = 0;  // the bounding-box sums of squares made exact at their readers (DESIGN §6.2)
    std::int64_t residual_uploads = 0;  // the residual's uploads (its device copy was stale)
    std::int64_t psf_uploads = 0, mask_uploads = 0;  // the PSF's and the box mask's (lazy: at a first step, R5)
    std::int64_t index_uploads = 0;  // the uploads of a plane's noise sample indices (once per slot it uses, R4)
    std::int64_t spectra_reused = 0;  // the residual spectra a pass on the scales took from the last one (R7)

    void add(const DeviceStats& o) {
        lazy_sums += o.lazy_sums;
        residual_uploads += o.residual_uploads;
        psf_uploads += o.psf_uploads;
        mask_uploads += o.mask_uploads;
        index_uploads += o.index_uploads;
        spectra_reused += o.spectra_reused;
        planes += o.planes; runs += o.runs; iterations += o.iterations; snapshots += o.snapshots;
        replays += o.replays; uncertain += o.uncertain; nonfinite += o.nonfinite;
        device_failure += o.device_failure; fp_state += o.fp_state;
        failed = failed || o.failed; declined = declined || o.declined;
        if (failure.empty()) failure = o.failure;
        upload_s += o.upload_s; step_s += o.step_s; download_s += o.download_s;
        for (std::size_t p = 0; p < kPassCount; ++p) passes[p] += o.passes[p];
        pass_s += o.pass_s; pass_nested_s += o.pass_nested_s;
        upload_bytes += o.upload_bytes; download_bytes += o.download_bytes;
    }
};

// What a call gives the module (gpu/aspclean.py, _set_device), read by the
// threads that clean its planes; a slot is taken by one plane at a time.
struct DeviceTable {
    const cudadrv::Driver* driver = nullptr;
    cudadrv::CUcontext context = nullptr;
    cudadrv::CUfunction step_float = nullptr, step_double = nullptr, finish = nullptr;
    std::vector<Slot> slots;
    std::int64_t floor = 0;  // planes of fewer pixels stay on the host
    TestKnobs knobs;         // read at _set_device
    // Every slot's psf buffer is one buffer, for a call whose planes share one
    // PSF plane (DESIGN §10: D1's 8 N counted once): the first plane to enter
    // uploads its PSF there; a plane whose PSF is another stays on the host.
    bool shared_psf = false;
    // Stage 2: the passes the call places on the device (by grid size) and their kernels.
    Placement placement;
    PassKernels passKernels;

    explicit DeviceTable(std::size_t nslots) : slots(nslots), busy_(new std::atomic<bool>[nslots]) {
        for (std::size_t s = 0; s < nslots; ++s) busy_[s].store(false);
    }

    // Whether a DeviceFailure ended the device for this call.
    bool failed() const { return failed_.load(); }
    void fail() { failed_.store(true); }

    // A plane's counts, added at its end; the call's, read and reset.
    void add_stats(const DeviceStats& s) {
        std::lock_guard<std::mutex> hold(statsMutex_);
        stats_.add(s);
    }
    DeviceStats take_stats() {
        std::lock_guard<std::mutex> hold(statsMutex_);
        DeviceStats s = stats_;
        s.failed = s.failed || failed();
        stats_ = DeviceStats{};
        return s;
    }

    // The shared PSF buffer (shared_psf), for the host PSF `key` (the first
    // plane's to enter): claim_psf at a plane's first entry, true when the
    // buffer is that PSF's, false (nothing done) when it is another one's;
    // upload_shared_psf at a plane's first device step (the upload is lazy,
    // R5) runs `upload` once per table (it throws DeviceFailure, and the next
    // plane tries again), true when this call uploaded.
    bool claim_psf(const void* key) {
        std::lock_guard<std::mutex> hold(psfMutex_);
        if (psfKey_ == nullptr) psfKey_ = key;
        return psfKey_ == key;
    }
    template <typename Upload>
    bool upload_shared_psf(Upload&& upload) {
        std::lock_guard<std::mutex> hold(psfMutex_);
        if (psfUploaded_) return false;
        upload();
        psfUploaded_ = true;
        return true;
    }

    // A free slot, now taken, or -1 when every slot is taken.
    int take_slot() {
        for (std::size_t s = 0; s < slots.size(); ++s) {
            bool expected = false;
            if (busy_[s].compare_exchange_strong(expected, true)) return static_cast<int>(s);
        }
        return -1;
    }
    void return_slot(int slot) { busy_[static_cast<std::size_t>(slot)].store(false); }

    // The step kernel of the residual's type (null when it was not compiled).
    template <typename T>
    cudadrv::CUfunction step() const {
        static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
        return std::is_same_v<T, float> ? step_float : step_double;
    }

private:
    std::unique_ptr<std::atomic<bool>[]> busy_;
    std::atomic<bool> failed_{false};
    std::mutex statsMutex_, psfMutex_;
    DeviceStats stats_;
    const void* psfKey_ = nullptr;  // the host PSF the shared buffer holds
    bool psfUploaded_ = false;      // and whether it is there yet
};

// The calling thread's table (set and cleared by _set_device), shared with the
// threads that clean its planes.
inline std::shared_ptr<DeviceTable>& thread_table() {
    thread_local std::shared_ptr<DeviceTable> table;
    return table;
}

// One plane on one slot of a table (the slot taken by the caller). Not
// thread-safe: one thread drives it. Every CUDA error throws DeviceFailure,
// and a step that made a value that is not finite throws NonFinite (the plane
// replays: DESIGN P6).
// Residency (DESIGN §6.2): the residual has a host copy (the plane's buffer)
// and a device copy (the slot's), each valid or stale. A new link has a valid
// host copy and no device copy; enter() uploads the residual only when the
// device copy is stale, a device step makes the host copy stale, leave()
// downloads only when the host copy is stale (both are valid after it), and a
// host write (host_wrote) makes the device copy stale. The model has the same
// two copies (the slot's model buffer, used by stage 2's later passes).
// `transfers` (null: not counted) gets the bytes moved.
template <typename T>
class DeviceLink {
public:
    DeviceLink(DeviceTable& table, int slot, int nx, int ny, Transfers* transfers = nullptr)
        : table_(table), slot_(table.slots.at(static_cast<std::size_t>(slot))), nx_(nx), ny_(ny),
          transfers_(transfers) {
        if (table_.step<T>() == nullptr || table_.finish == nullptr)
            throw DeviceFailure("asp device: the table has no step kernel for this residual type");
        check(table_.driver->ctx_set_current(table_.context), "cuCtxSetCurrent");
    }

    // Moves the plane's residual (nx * ny values) to the device, or returns
    // false, having changed nothing, when the plane cannot go there: a side
    // above kMaxSide, an empty box, a box outside the plane or of more than
    // kMaxBoxPixels, a buffer of the slot too small, a box mask that is not
    // exactly 0.0 and 1.0 (+0.0 and 1.0 bit for bit), or a table with a shared
    // PSF that holds another plane's PSF (psfKey: the host PSF's address; null
    // never shares), which then keep the plane on the host for good. At the
    // plane's first entry it keeps the PSF (psfd, nx * ny doubles: the fast's
    // psfd_, which outlives the link) and the bytes of the box mask (mask0: the
    // scale-0 mask, nx * ny doubles), and claims the shared buffer for its PSF;
    // they go up lazily (R5): the box mask at the first step or measure, the
    // PSF at the first step (into the shared buffer once per table), so that a
    // plane whose passes only read the residual moves neither. Every entry
    // moves the residual only when the device copy is stale.
    bool enter(const T* residual, const double* psfd, const double* mask0, BoxIndex box,
               const void* psfKey = nullptr) {
        if (!eligible_) return false;
        const std::size_t n = static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_);
        if (!planeReady_) {
            eligible_ = false;  // until every check has passed
            if (nx_ < 1 || ny_ < 1 || nx_ > kMaxSide || ny_ > kMaxSide || box.empty() || box.i0 < 0 ||
                box.j0 < 0 || box.i1 >= nx_ || box.j1 >= ny_)
                return false;
            const std::size_t nb = static_cast<std::size_t>(box.width() * box.height());
            if (static_cast<double>(nb) > kMaxBoxPixels || slot_.residualBytes < sizeof(T) * n ||
                slot_.psfBytes < sizeof(double) * n || slot_.maskBytes < nb ||
                slot_.rowsBytes < kRowBytes * static_cast<std::size_t>(box.height()))
                return false;
            std::vector<unsigned char> bytes(nb);
            std::size_t k = 0;
            for (int j = box.j0; j <= box.j1; ++j) {
                const double* row = mask0 + static_cast<std::size_t>(j) * nx_;
                for (int i = box.i0; i <= box.i1; ++i) {
                    std::uint64_t bits;
                    std::memcpy(&bits, row + i, sizeof bits);
                    if (bits != kOneBits && bits != 0) return false;
                    bytes[k++] = bits == kOneBits ? 1 : 0;
                }
            }
            if (table_.shared_psf && (psfKey == nullptr || !table_.claim_psf(psfKey))) return false;
            box_ = box;
            nb_ = static_cast<double>(nb);
            whole_ = box.i0 == 0 && box.j0 == 0 && box.i1 == nx_ - 1 && box.j1 == ny_ - 1;
            psfd_ = psfd;
            maskBytes_ = std::move(bytes);
            eligible_ = true;
            planeReady_ = true;
        }
        const StepWords zero{};
        if (!residualDevice_) {
            copy_up(slot_.residual, residual, sizeof(T) * n, "the residual");
            residualDevice_ = true;
            ++residualUploads_;
            residualGen_ = next_stamp();
        }
        copy_up(slot_.result, &zero, kResultBytes, "the step result");
        sync("the residual upload");
        return true;
    }

    // A Hogbom run's entry that moves nothing (R6): true, the step result cleared, when the plane entered before and
    // the residual's device copy is valid (a pass or an earlier run left it there, with no host write since); false,
    // having changed nothing, otherwise (the plane stays eligible).
    bool reenter() {
        if (!eligible_ || !planeReady_ || !residualDevice_) return false;
        const StepWords zero{};
        copy_up(slot_.result, &zero, kResultBytes, "the step result");
        sync("the step result");
        return true;
    }

    // The point update of the component at (posI, posJ) with the factor sf
    // (the host's iterationGain * strengthOptimum_) on the device, and the
    // box's extrema and sum of squares after it (DESIGN §5, one iteration,
    // steps 3 and 4): two launches, a copy of kResultBytes to page-locked
    // memory and a wait for the stream. The plane's first step uploads the PSF (R5).
    StepResult step(int posI, int posJ, double sf) {
        ensure_psf();
        return launch_step(point_overlap(nx_, ny_, posI, posJ), sf, true);
    }

    // The box's extrema and sum of squares of the residual the device holds, which nothing changes here: a step
    // without an overlap (stage 2: the peakResidualMasked of a residual that a device pass wrote, DESIGN §6.2). A flag
    // word that the pass set reports NonFinite.
    StepResult measure() { return launch_step(Overlap{0, 0, 0, 0, 0, 0}, 0.0, false); }

    // A device pass wrote the residual (whose device copy it read: valid): the host copy is stale.
    void device_wrote_residual() {
        if (!residualDevice_) throw DeviceFailure("asp device: a pass wrote a residual the device did not hold");
        residualHost_ = false;
        residualGen_ = next_stamp();
    }

    // The rows [j0, j1) of the residual the device holds (j1 - j0 rows of nx values) into `dst`.
    void download_rows(T* dst, int j0, int j1) {
        if (!residualDevice_ || j0 < 0 || j1 > ny_ || j1 < j0)
            throw DeviceFailure("asp device: rows of a residual the device does not hold");
        const std::size_t row = sizeof(T) * static_cast<std::size_t>(nx_);
        const std::size_t bytes = row * static_cast<std::size_t>(j1 - j0);
        if (bytes == 0) return;
        check(table_.driver->memcpy_dtoh_async(dst, slot_.residual + row * static_cast<std::size_t>(j0), bytes,
                                               slot_.stream),
              "cuMemcpyDtoHAsync (the residual's rows)");
        if (transfers_ != nullptr) transfers_->download += static_cast<std::int64_t>(bytes);
        sync("the residual's rows' download");
    }

    // Whether the host's copy of the model is valid.
    bool model_on_host() const { return modelHost_; }

private:
    // The PSF and the box mask, each at the first launch that reads it (R5): into the slot's buffers, the PSF into
    // the table's shared buffer once per table; the step's or the measure's wait follows the copies (the host data
    // outlive them: psfd_ is the fast's psfd_, the mask's bytes are freed after that wait).
    void ensure_psf() {
        if (psfReady_) return;
        const std::size_t bytes = sizeof(double) * static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_);
        if (table_.shared_psf) {
            const bool uploaded = table_.upload_shared_psf([&] {
                copy_up(slot_.psf, psfd_, bytes, "the shared PSF");
                sync("the shared PSF upload");
            });
            if (uploaded) ++psfUploads_;
        } else {
            copy_up(slot_.psf, psfd_, bytes, "the PSF");
            ++psfUploads_;
        }
        psfReady_ = true;
    }
    void ensure_mask() {
        if (maskReady_) return;
        copy_up(slot_.mask, maskBytes_.data(), maskBytes_.size(), "the box mask");
        ++maskUploads_;
        maskReady_ = true;
    }

    StepResult launch_step(const Overlap& o, double sf, bool update) {
        ensure_mask();
        int r0 = box_.j0, r1 = box_.j1 + 1;
        if (o.i1 > o.i0 && o.j1 > o.j0) {
            r0 = std::min(r0, o.j0);
            r1 = std::max(r1, o.j1);
        }
        int nx = nx_, i0 = o.i0, i1 = o.i1, j0 = o.j0, j1 = o.j1, di = o.di, dj = o.dj;
        int bi0 = box_.i0, bi1 = box_.i1, bj0 = box_.j0, bj1 = box_.j1, rowBase = r0;
        int nrows = box_.j1 - box_.j0 + 1;
        double factor = sf;
        cudadrv::CUdeviceptr r = slot_.residual, psf = slot_.psf, mask = slot_.mask, rows = slot_.rows;
        cudadrv::CUdeviceptr out = slot_.result;
        // asp_point_step<T>'s parameters, in order
        void* stepParams[] = {&r,  &psf,    &mask, &nx,  &i0,  &i1,  &j0,      &j1,   &di,
                              &dj, &factor, &bi0,  &bi1, &bj0, &bj1, &rowBase, &rows, &out};
        void* finishParams[] = {&rows, &nrows, &out};
        const cudadrv::Driver& d = *table_.driver;
        check(d.launch_kernel(table_.step<T>(), static_cast<unsigned int>(r1 - r0), 1, 1, kStepThreads, 1, 1, 0,
                              slot_.stream, stepParams, nullptr),
              "cuLaunchKernel (asp_point_step)");
        check(d.launch_kernel(table_.finish, 1, 1, 1, kFinishThreads, 1, 1, 0, slot_.stream, finishParams, nullptr),
              "cuLaunchKernel (asp_point_finish)");
        check(d.memcpy_dtoh_async(slot_.pinned, slot_.result, kResultBytes, slot_.stream),
              "cuMemcpyDtoHAsync (the step result)");
        if (transfers_ != nullptr) transfers_->download += static_cast<std::int64_t>(kResultBytes);
        if (update) {  // the device wrote the residual
            residualHost_ = false;
            residualGen_ = next_stamp();
        }
        sync("the device step");
        if (!maskBytes_.empty()) maskBytes_ = std::vector<unsigned char>();  // on the device now (ensure_mask)
        StepWords w;
        std::memcpy(&w, slot_.pinned, sizeof w);
        if (w.flag != 0) throw NonFinite("asp device: a device step made a value that is not finite");
        StepResult result;
        result.mx = w.mx;
        result.mn = w.mn;
        result.kmx = w.kmx;
        result.kmn = w.kmn;
        result.v00 = w.v00;
        result.sum = Sum{w.s, sum_radius(nb_, w.s)};
        if (!std::isfinite(w.s) || !std::isfinite(w.s + result.sum.radius))
            throw NonFinite("asp device: the sum of squares of a device step is not finite");
        return result;
    }

public:
    // Moves the residual back into the host buffer `residual` (nx * ny values)
    // when the host copy is stale; both copies are valid after it.
    void leave(T* residual) {
        if (residualHost_) return;
        const std::size_t n = static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_);
        check(table_.driver->memcpy_dtoh_async(residual, slot_.residual, sizeof(T) * n, slot_.stream),
              "cuMemcpyDtoHAsync (the residual)");
        if (transfers_ != nullptr) transfers_->download += static_cast<std::int64_t>(sizeof(T) * n);
        sync("the residual download");
        residualHost_ = true;
    }

    // The host is about to write the residual or the model (its copy must be
    // valid: the device sites bring it back first): the device's copy is then
    // stale. A host write to a stale host copy would lose the device's values,
    // so it throws Uncertain (the plane replays) instead.
    void host_wrote(bool residual, bool model) {
        if ((residual && !residualHost_) || (model && !modelHost_))
            throw Uncertain("asp device: a host write to a stale host copy");
        if (residual) {
            residualDevice_ = false;
            residualGen_ = next_stamp();
        }
        if (model) modelDevice_ = false;
    }

    // The model's copies (stage 2's scale updates and later passes): upload
    // the host model `model` (nx * ny values) when the device copy is stale
    // (false, nothing done, when the slot has no model buffer of b N bytes),
    // download it when the host copy is stale, and mark a device write.
    bool ensure_device_model(const T* model) {
        const std::size_t bytes = sizeof(T) * static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_);
        if (slot_.stage2.model == 0 || slot_.stage2.modelBytes < bytes) return false;
        if (!modelDevice_) {
            copy_up(slot_.stage2.model, model, bytes, "the model");
            sync("the model upload");
            modelDevice_ = true;
        }
        return true;
    }
    void ensure_host_model(T* model) {
        if (modelHost_) return;
        const std::size_t bytes = sizeof(T) * static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_);
        check(table_.driver->memcpy_dtoh_async(model, slot_.stage2.model, bytes, slot_.stream),
              "cuMemcpyDtoHAsync (the model)");
        if (transfers_ != nullptr) transfers_->download += static_cast<std::int64_t>(bytes);
        sync("the model download");
        modelHost_ = true;
    }
    void device_wrote_model() { modelHost_ = false; }

    // Whether the device holds the plane's residual: its host copy is stale.
    bool on_device() const { return !residualHost_; }
    bool whole_image() const { return whole_; }  // the box is the whole plane
    std::int64_t residual_uploads() const { return residualUploads_; }
    // The generation of the residual's device copy (a stamp that every change of it renews: an upload, a device
    // step, a pass's write, a host write; R7), 0 when that copy is stale.
    std::uint64_t residual_generation() const { return residualDevice_ ? residualGen_ : 0; }
    std::int64_t psf_uploads() const { return psfUploads_; }    // 0 or 1 (a shared PSF: the plane that uploaded it)
    std::int64_t mask_uploads() const { return maskUploads_; }  // 0 or 1

private:
    static constexpr std::uint64_t kOneBits = 0x3ff0000000000000ULL;  // 1.0

    void check(cudadrv::CUresult result, const char* what) const {
        if (result != cudadrv::kSuccess)
            throw DeviceFailure(std::string("asp device: ") + what + " failed: " + table_.driver->error_name(result));
    }
    void copy_up(cudadrv::CUdeviceptr dst, const void* src, std::size_t bytes, const char* what) const {
        check(table_.driver->memcpy_htod_async(dst, src, bytes, slot_.stream),
              (std::string("cuMemcpyHtoDAsync (") + what + ")").c_str());
        if (transfers_ != nullptr) transfers_->upload += static_cast<std::int64_t>(bytes);
    }
    void sync(const char* what) const {
        check(table_.driver->stream_synchronize(slot_.stream),
              (std::string("cuStreamSynchronize (") + what + ")").c_str());
    }

    DeviceTable& table_;
    const Slot& slot_;
    int nx_, ny_;
    Transfers* transfers_;
    BoxIndex box_;
    double nb_ = 0.0;
    bool whole_ = false;
    bool eligible_ = true, planeReady_ = false;
    // the residency of the residual and the model (see the class comment)
    bool residualHost_ = true, residualDevice_ = false;
    bool modelHost_ = true, modelDevice_ = false;
    std::int64_t residualUploads_ = 0;
    std::uint64_t residualGen_ = next_stamp();  // residual_generation
    // the PSF and the box mask, uploaded lazily (R5): kept from the plane's first entry until then
    const double* psfd_ = nullptr;
    std::vector<unsigned char> maskBytes_;
    bool psfReady_ = false, maskReady_ = false;
    std::int64_t psfUploads_ = 0, maskUploads_ = 0;
};

// ===========================================================================
// Part 3: a plane's device mode, its snapshot and its replay.
// ===========================================================================

// Whether the calling thread's MXCSR leaves the device to a call: no flush to
// zero (bit 15), no denormals-are-zero (bit 6), rounding to nearest (bits 13
// and 14 clear). The device never flushes, and under FTZ or DAZ the fast's bits
// are the reference's only at 1 thread (DESIGN §5, floating-point state), so
// such a call keeps every plane on the host.
inline constexpr unsigned int kFpStateBits = 0xE040u;
inline bool fp_state_default() { return (_mm_getcsr() & kFpStateBits) == 0; }

// The calling thread's table for a call (clean_cube's driver), or null when
// its floating-point state keeps the call on the host (counted as fp_state).
inline std::shared_ptr<DeviceTable> call_table() {
    std::shared_ptr<DeviceTable> table = thread_table();
    if (table && !fp_state_default()) {
        DeviceStats s;
        s.fp_state = 1;
        table->add_stats(s);
        return nullptr;
    }
    return table;
}

// The table of a thread that cleans a cube's planes: the calling thread's
// (call_table), for the scope's lifetime; the thread's own after it.
class ThreadTable {
public:
    explicit ThreadTable(std::shared_ptr<DeviceTable> table) : saved_(thread_table()) {
        thread_table() = std::move(table);
    }
    ThreadTable(const ThreadTable&) = delete;
    ThreadTable& operator=(const ThreadTable&) = delete;
    ~ThreadTable() { thread_table() = std::move(saved_); }

private:
    std::shared_ptr<DeviceTable> saved_;
};

// One plane's device mode (DESIGN §5, the state machine per plane; P6). The
// fast cleaner's device sites drive it; clean_plane owns it and replays the
// plane from its snapshot. Not thread-safe: the plane's thread drives it.
//  * A plane may use the device when the thread has a table with a step
//    kernel of its type, it has at least the table's floor of pixels, the
//    thread's floating-point state is the default one, the call allows it
//    (`takes`: clean_plane's rules) and no DeviceFailure ended the device for
//    the call.
//  * before_write(): at the plane's first write to its residual or model (the
//    residual phase's write-back, a point update, a scale update) it takes a
//    free slot, unless a device pass took one first (acquire), which it keeps
//    to its end, and keeps a copy of both arrays (2 b N bytes): the snapshots
//    are bounded by the slots (DESIGN §10, P6). A plane that finds every slot
//    taken there, or has no room for the copy, stays on the host for good; a
//    plane with no snapshot never enters.
//  * places(), pass_slot(), pass_done(): stage 2's device passes (the setup
//    passes run before any write): a pass the table places for its grid size
//    gets the plane's slot (taken now when the plane has none; every slot
//    taken: the pass and the plane stay on the host for good). Once a pass has
//    left data in the slot (the padded PSF spectrum, the scale masks), the
//    plane keeps its slot to its end even when it leaves the device for good,
//    since its host copies of them are made from the slot on demand
//    (exec_slot).
//  * host_writes(): the host is about to write the residual or the model (the
//    device's copy is then stale, DeviceLink::host_wrote).
//  * enter(): HOST -> DEVICE, at a Hogbom run's second point update (or its
//    first, with a pass placed, when the device's copy is valid: R6), on the
//    plane's slot; a plane that the slot or its box mask cannot take stays on
//    the host for good and returns its slot (DeviceLink::enter).
//  * step(), leave(): the device step and DEVICE -> HOST (the cleaner's
//    ensureHost), with the test knobs applied (TestKnobs, per plane: the
//    k-th device step of the plane; the poison fills the host residual
//    whenever its copy becomes stale, at a device step after a valid one).
//  * replay(): the snapshot back into the residual and the model, the reason
//    counted; a DeviceFailure ends the device for the call.
// A device pass's clock (PlaneDevice::pass_clock): its start, and the plane's nested seconds then.
struct PassClock {
    std::chrono::steady_clock::time_point t0;
    double nested0 = 0.0;
};

template <typename T>
class PlaneDevice {
public:
    PlaneDevice(std::shared_ptr<DeviceTable> table, T* residual, T* model, int nx, int ny, bool takes)
        : table_(std::move(table)), residual_(residual), model_(model), nx_(nx), ny_(ny),
          n_(static_cast<std::size_t>(std::max(nx, 0)) * static_cast<std::size_t>(std::max(ny, 0))) {
        if (!table_) return;
        if (!fp_state_default()) {
            mine_.fp_state = 1;
            return;
        }
        eligible_ = takes && table_->step<T>() != nullptr && n_ > 0 &&
                    static_cast<double>(n_) >= static_cast<double>(table_->floor);
    }
    PlaneDevice(const PlaneDevice&) = delete;
    PlaneDevice& operator=(const PlaneDevice&) = delete;
    ~PlaneDevice() {
        release(true);
        if (table_) table_->add_stats(stats());
    }

    // Whether the plane may still use the device.
    bool active() const { return eligible_ && !table_->failed(); }

    // The plane's slot: the one it holds, or a free one taken now; false (the
    // plane then stays on the host for good) when every slot is taken.
    bool acquire() {
        if (slot_ >= 0) return true;
        if (!active()) return false;
        slot_ = table_->take_slot();
        if (slot_ < 0) {
            eligible_ = false;
            return false;
        }
        return true;
    }

    void before_write() {
        if (snapped_ || !active()) return;
        if (!acquire()) return;  // every slot is taken: the plane stays on the host, with no snapshot
        try {
            snapResidual_.assign(residual_, residual_ + n_);
            snapModel_.assign(model_, model_ + n_);
        } catch (const std::bad_alloc&) {  // no room for the snapshot: the plane stays on the host
            snapResidual_ = std::vector<T>();
            snapModel_ = std::vector<T>();
            eligible_ = false;
            release();
            return;
        }
        snapped_ = true;
        ++mine_.snapshots;
    }

    // HOST -> DEVICE (DeviceLink::enter, psfKey its shared-PSF key) on the
    // plane's slot (taken by before_write); false when the plane stays on the
    // host, having changed nothing. residentOnly (a run's first point update
    // with a pass placed, R6): only when the device's copy of the residual is
    // valid (DeviceLink::reenter: nothing moves); false otherwise, the plane
    // still eligible.
    bool enter(const double* psfd, const double* mask0, BoxIndex box, const void* psfKey, bool residentOnly = false) {
        if (!snapped_ || !active()) return false;
        if (residentOnly) {
            if (!link_) return false;
            const auto t0 = Clock::now();
            const bool entered = link_->reenter();
            timed(mine_.upload_s, t0);
            if (!entered) return false;
            if (mine_.runs++ == 0) mine_.planes = 1;
            return true;
        }
        if (!link_) link_.emplace(*table_, slot_, nx_, ny_, &transfers_);
        const auto t0 = Clock::now();
        const std::int64_t uploads = link_->residual_uploads();
        const bool entered = link_->enter(residual_, psfd, mask0, box, psfKey);
        mine_.residual_uploads += link_->residual_uploads() - uploads;
        timed(mine_.upload_s, t0);
        if (!entered) {
            eligible_ = false;
            release();
            return false;
        }
        if (mine_.runs++ == 0) mine_.planes = 1;
        return true;
    }

    StepResult step(int posI, int posJ, double sf) {
        const TestKnobs& knobs = table_->knobs;
        if (knobs.fail_at > 0 && steps_ + 1 == knobs.fail_at)
            throw DeviceFailure("asp device: a device failure injected by " + std::string(kTestKnobPrefix) + "FAIL");
        const auto t0 = Clock::now();
        const bool hostValid = !link_->on_device();
        StepResult r = link_->step(posI, posJ, sf);
        if (knobs.poison && hostValid)  // the host copy is now stale: a host read the device sites missed shows
            std::fill_n(residual_, n_, std::numeric_limits<T>::quiet_NaN());
        timed(mine_.step_s, t0);
        ++steps_;
        ++mine_.iterations;
        if (knobs.nonfinite_at > 0 && steps_ == knobs.nonfinite_at)
            throw NonFinite("asp device: a value that is not finite injected by " + std::string(kTestKnobPrefix) +
                            "NONFINITE");
        r.sum.radius *= knobs.radius_scale;  // UNCERTAIN: a radius that leaves the divergence test open
        return r;
    }

    // DEVICE -> HOST: the residual into the plane's host buffer.
    void leave() {
        const auto t0 = Clock::now();
        link_->leave(residual_);
        timed(mine_.download_s, t0);
    }

    bool on_device() const { return link_ && link_->on_device(); }
    // The residual device copy's generation (DeviceLink::residual_generation; 0: none or stale), for the executor's
    // spectrum cache (R7).
    std::uint64_t residual_stamp() const { return link_ ? link_->residual_generation() : 0; }
    bool whole_image() const { return link_ && link_->whole_image(); }

    // The host is about to write the residual and/or the model.
    void host_writes(bool residual, bool model) {
        if (link_) link_->host_wrote(residual, model);
    }

    // Stage 2's passes on the residual (DESIGN §6.2). resident(): the residual's device copy made valid for a pass on
    // the plane's slot (the link made and entered, DeviceLink::enter: the residual when its device copy is stale; the
    // PSF and the box mask go up only at a first step or measure, R5), with no snapshot (a pass that only reads
    // writes nothing) and not counted as a run; false, as at enter(), when the slot or the box mask cannot take the
    // plane, which then stays on the host for good.
    bool resident(const double* psfd, const double* mask0, BoxIndex box, const void* psfKey) {
        if (!active() || !acquire()) return false;
        if (!link_) link_.emplace(*table_, slot_, nx_, ny_, &transfers_);
        const auto t0 = Clock::now();
        const std::int64_t uploads = link_->residual_uploads();
        const bool entered = link_->enter(residual_, psfd, mask0, box, psfKey);
        mine_.residual_uploads += link_->residual_uploads() - uploads;
        timed(mine_.upload_s, t0);
        if (!entered) {
            eligible_ = false;
            release();
            return false;
        }
        return true;
    }
    // The measure of the residual a device pass wrote (DeviceLink::measure), its radius scaled as a step's
    // (UNCERTAIN); not a device step (neither counted nor seen by the step knobs).
    StepResult measure() {
        const auto t0 = Clock::now();
        StepResult r = link_->measure();
        timed(mine_.step_s, t0);
        r.sum.radius *= table_->knobs.radius_scale;
        return r;
    }
    // A device pass wrote the residual and/or the model: their host copies are stale (the poison fills each host
    // copy that was valid, as at a device step).
    void device_wrote(bool residual, bool model) {
        const bool poison = table_->knobs.poison;
        if (residual) {
            const bool wasValid = !link_->on_device();
            link_->device_wrote_residual();
            if (poison && wasValid) std::fill_n(residual_, n_, std::numeric_limits<T>::quiet_NaN());
        }
        if (model) {
            const bool wasValid = link_->model_on_host();
            link_->device_wrote_model();
            if (poison && wasValid) std::fill_n(model_, n_, std::numeric_limits<T>::quiet_NaN());
        }
    }
    // The model's copies (DeviceLink): its device copy made valid (false: the slot has no model buffer), its host copy.
    bool ensure_device_model() { return link_ && link_->ensure_device_model(model_); }
    void ensure_host_model() {
        if (link_) link_->ensure_host_model(model_);
    }
    // The rows [j0, j1) of the residual the device holds, into `rows`.
    void residual_rows(int j0, int j1, std::vector<T>& rows) {
        rows.resize(static_cast<std::size_t>(std::max(nx_, 0)) * static_cast<std::size_t>(std::max(j1 - j0, 0)));
        link_->download_rows(rows.data(), j0, j1);
    }
    void lazy_sum() { ++mine_.lazy_sums; }  // a bounding-box sum made exact at its reader (counted)

    // Whether the table places `pass` on the device for a grid of `pixels` pixels and the plane may still use it.
    bool places(Pass pass, double pixels) const { return active() && table_->placement.device(pass, pixels); }
    // Whether the table places any pass on the device (stage 2) and the plane may still use it.
    bool places_any() const { return active() && table_->placement.any(); }

    // The slot a device pass runs on (places() and acquire(), the context made current on this thread), or nothing:
    // the pass stays on the host.
    std::optional<ExecSlot> pass_slot(Pass pass, double pixels) {
        if (!places(pass, pixels) || !acquire()) return std::nullopt;
        const cudadrv::CUresult made = table_->driver->ctx_set_current(table_->context);
        if (made != cudadrv::kSuccess)
            throw DeviceFailure("asp device: cuCtxSetCurrent failed: " + table_->driver->error_name(made));
        return exec_slot();
    }

    // A device pass's clock (R2): pass_done counts the seconds since pass_clock() in pass_s but for the nested ones
    // (the link's uploads, measures and downloads in the window, which upload_s, step_s and download_s count), and
    // those in pass_nested_s, so that the trace's device_s counts each second once.
    PassClock pass_clock() const { return PassClock{Clock::now(), nested_}; }
    // A device pass ran (since `clock`): counted, and its data now in the slot keep the slot with the plane to its end.
    void pass_done(Pass pass, const PassClock& clock) {
        ++mine_.passes[pass_slot_index(pass)];
        const double nested = nested_ - clock.nested0;
        mine_.pass_s += std::max(0.0, seconds(clock.t0) - nested);
        mine_.pass_nested_s += nested;
        holdsData_ = true;
    }

    // The plane's slot for the host copies of what its passes made (the plane holds it).
    ExecSlot exec_slot() {
        if (slot_ < 0) throw DeviceFailure("asp device: the plane holds no slot");
        const Slot& s = table_->slots.at(static_cast<std::size_t>(slot_));
        ExecSlot e{table_->driver, s.stream, &table_->passKernels, s.stage2, &transfers_};
        e.cache = s.exec.get();
        e.residual = s.residual;
        e.residualBytes = s.residualBytes;
        e.result = s.result;
        return e;
    }

    // The plane's counts so far, the bytes moved among them.
    DeviceStats stats() const {
        DeviceStats s = mine_;
        s.upload_bytes += transfers_.upload;
        s.download_bytes += transfers_.download;
        s.index_uploads += transfers_.indexUploads;
        s.spectra_reused += transfers_.spectraReused;
        if (link_) {  // the live link's lazy uploads (release() folds a dropped link's into mine_)
            s.psf_uploads += link_->psf_uploads();
            s.mask_uploads += link_->mask_uploads();
        }
        return s;
    }

    // The replay (DESIGN P6): the snapshot back into the residual and the
    // model (a plane without one never wrote, so its arrays are its inputs),
    // `why` counted, the slot returned; the plane then runs on the host.
    void replay(const Replay& why) {
        if (dynamic_cast<const DeviceFailure*>(&why) != nullptr) {
            table_->fail();
            mine_.failed = true;
            if (mine_.failure.empty()) mine_.failure = why.what();
        }
        ++mine_.replays;
        const std::string reason = why.reason();
        if (reason == "uncertain") ++mine_.uncertain;
        else if (reason == "nonfinite") ++mine_.nonfinite;
        else ++mine_.device_failure;
        if (snapped_) {
            std::copy(snapResidual_.begin(), snapResidual_.end(), residual_);
            std::copy(snapModel_.begin(), snapModel_.end(), model_);
        }
        snapResidual_ = std::vector<T>();
        snapModel_ = std::vector<T>();
        eligible_ = false;
        release(true);  // the replay's cleaner has no device: the slot's data are no one's
    }

private:
    using Clock = std::chrono::steady_clock;
    static double seconds(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }
    // The seconds since t0 into `field` (upload_s, step_s or download_s) and into the nested total (pass_clock).
    void timed(double& field, Clock::time_point t0) {
        const double s = seconds(t0);
        field += s;
        nested_ += s;
    }

    // The link goes; the slot goes back to the table at the plane's end (`end`), or now when no pass left data in it.
    void release(bool end = false) {
        if (link_) {
            mine_.psf_uploads += link_->psf_uploads();
            mine_.mask_uploads += link_->mask_uploads();
        }
        link_.reset();
        if (slot_ >= 0 && (end || !holdsData_)) {
            table_->return_slot(slot_);
            slot_ = -1;
        }
    }

    std::shared_ptr<DeviceTable> table_;
    T* residual_;
    T* model_;
    int nx_, ny_;
    std::size_t n_;
    bool eligible_ = false, snapped_ = false;
    std::vector<T> snapResidual_, snapModel_;
    int slot_ = -1;
    std::optional<DeviceLink<T>> link_;
    std::int64_t steps_ = 0;  // the plane's device steps (the test knobs count them)
    DeviceStats mine_;
    Transfers transfers_;     // the bytes moved by the plane's link and passes
    bool holdsData_ = false;  // a device pass left data in the slot
    double nested_ = 0.0;     // the seconds timed() counted (pass_clock)
};

// ===========================================================================
// The setup probe of the dev module's _pass_check (tests): one fast cleaner's
// setup() on a plane, with a table attached through a PlaneDevice that takes
// it (null: none, the fast's host code), and what the setup passes made, as
// the host holds it after setup (the host copies of the device's made then).
// Defined in asp_clean_fast.cpp's device blocks.
// ===========================================================================
struct SetupProbe {
    int padNx = 0, padNy = 0, scales = 0;  // scales: the initial scales (0 for noClean_)
    bool noClean = false;
    bool psfDevice = false, masksDevice = false;      // the device made psfXfrPad_, the scale masks
    bool psfHostCopy = false, masksHostCopy = false;  // the setup itself needed their host copies
    std::vector<std::complex<double>> psfXfr;        // [padNy][padNx/2 + 1]
    std::vector<std::vector<double>> masks;          // per scale, [ny][nx]
    std::vector<std::array<int, 4>> boxes;           // per scale (i0, j0, i1, j1)
    std::vector<double> noise;                       // noiseScale_ (empty: the setup estimated none)
    std::vector<std::vector<double>> noiseSamples;   // per scale, the samples before their medians
    std::vector<double> maxima;                      // the setup's search: per scale, its extreme and position
    std::vector<int> posI, posJ;
    DeviceStats stats;
};

// The phase probe of the dev module's _phase_check (tests): residualComponentPhase's status, counts and residual
// fits after the setup, and the plane's arrays (bytes) after its write-back.
struct PhaseProbe {
    int status = 0, iterations = 0, components = 0, evaluations = 0;
    std::vector<double> fits;
    // after the write-back: peakResidualMasked's peak, signed peak, sum and radius, the exact bounding-box sum, and
    // whether the device held the residual (its host copy stale)
    double peak = 0.0, peakSigned = 0.0, sum = 0.0, radius = 0.0, bboxSum = 0.0;
    bool deviceAtEnd = false;
    std::vector<unsigned char> residual, model;
    DeviceStats stats;
};

// An objective evaluation's grid and inputs for the device (FastObjective's deviceSpectra hook, asp_clean_fast.cpp):
// the grid lx x ly, the padded branch or a cutout's, the host's PSF spectrum of the grid (psfFT: its cutout spectrum,
// [ly][lx/2 + 1] complex128), the 1-D spectra, the norms, and the rows and columns the sum reads.
struct ObjectiveGrid {
    int lx, ly;
    bool padded;
    const void* psfFT;
    const std::vector<std::complex<double>>* Gx;
    const std::vector<std::complex<double>>* Hx;
    const std::vector<std::complex<double>>* Gy;
    const std::vector<std::complex<double>>* Hy;
    double norm, dnorm;
    int r0, nr, c0, nc;
};

// The objective probe of the dev module's _objective_check (tests): per point, the value and the gradient of the
// setup search's FastObjective (its position and rescale), whether the evaluation took the padded branch.
struct ObjectiveProbe {
    std::vector<double> value, grad0, grad1;
    std::vector<unsigned char> padded;
    int posI = 0, posJ = 0;
    bool psfHostCopy = false;  // the host made psfXfrPad_ from the device's (for a host consumer, R3)
    DeviceStats stats;
};

// The update probe of the dev module's _update_check (tests): per component, peakResidualMasked's values after its
// scale update and a search of every initial scale; then the exact bounding-box sum and the plane's arrays (bytes).
struct UpdateProbe {
    std::vector<double> peak, peakSigned, sum, radius;
    std::vector<std::vector<double>> maxima;
    std::vector<std::vector<int>> posI, posJ;
    bool deviceAtEnd = false;  // the device held the residual (its host copy stale) after the last component
    double bboxSum = 0.0;
    std::vector<unsigned char> residual, model;
    DeviceStats stats;
};

// The cleaner's arguments that change its setup (the rest are clean's defaults).
struct ProbeOptions {
    double psfWidth = -1.0;
    int largestScale = -1;
    double minMaskCoverage = 0.995;
    bool scaleSignificance = false;
    int threads = 1;
    double threshold = 0.0;     // the phase probe's threshold_per_cycle
    int maxIter = 100;          // and max_iter_per_cycle_updated
    bool positiveOnly = false;  // asp_residual_component_positive_only
};

}  // namespace aspdev

namespace aspclean_fast {

// residual and model: the plane's (the setup reads them only); psf and mask (null: none): nx * ny values.
template <typename T>
aspdev::SetupProbe probe_setup(T* residual, T* model, const T* psf, const T* mask, int nx, int ny,
                               const aspdev::ProbeOptions& options, std::shared_ptr<aspdev::DeviceTable> table);
template <typename T>
aspdev::PhaseProbe probe_phase(T* residual, T* model, const T* psf, const T* mask, int nx, int ny,
                               const aspdev::ProbeOptions& options, std::shared_ptr<aspdev::DeviceTable> table);
// points: (amp, scale) each, the objective's argument x at the setup's search position.
template <typename T>
aspdev::ObjectiveProbe probe_objective(T* residual, T* model, const T* psf, const T* mask, int nx, int ny,
                                       const aspdev::ProbeOptions& options, std::shared_ptr<aspdev::DeviceTable> table,
                                       const std::vector<std::array<double, 2>>& points);
// components: (posI, posJ, scale, factor) each, a scale >= 0.4.
template <typename T>
aspdev::UpdateProbe probe_update(T* residual, T* model, const T* psf, const T* mask, int nx, int ny,
                                 const aspdev::ProbeOptions& options, std::shared_ptr<aspdev::DeviceTable> table,
                                 const std::vector<std::array<double, 4>>& components);

}  // namespace aspclean_fast
