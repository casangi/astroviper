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

#include "asp_certified.hpp"  // Replay, Uncertain, NonFinite, DeviceFailure, Sum, require_exact, CertifiedStopTest
#include "asp_clean.hpp"  // deconvolvers::PlaneStopTest, DivergenceControl, StopReason
#include "cuda_driver.hpp"
#include "strict_fp.hpp"

namespace aspdev {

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

    void add(const DeviceStats& o) {
        planes += o.planes; runs += o.runs; iterations += o.iterations; snapshots += o.snapshots;
        replays += o.replays; uncertain += o.uncertain; nonfinite += o.nonfinite;
        device_failure += o.device_failure; fp_state += o.fp_state;
        failed = failed || o.failed; declined = declined || o.declined;
        if (failure.empty()) failure = o.failure;
        upload_s += o.upload_s; step_s += o.step_s; download_s += o.download_s;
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

    // The shared PSF buffer (shared_psf): uploads `psfd` into it with
    // `upload`, once per table, for the host PSF `key`; true when it holds
    // that PSF, false (nothing done) when it holds another one.
    template <typename Upload>
    bool share_psf(const void* key, Upload&& upload) {
        std::lock_guard<std::mutex> hold(psfMutex_);
        if (psfKey_ == nullptr) {
            upload();  // throws DeviceFailure, and the next plane tries again
            psfKey_ = key;
        }
        return psfKey_ == key;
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
template <typename T>
class DeviceLink {
public:
    DeviceLink(DeviceTable& table, int slot, int nx, int ny)
        : table_(table), slot_(table.slots.at(static_cast<std::size_t>(slot))), nx_(nx), ny_(ny) {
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
    // plane's first entry it also uploads the PSF (psfd, nx * ny doubles: the
    // fast's psfd_; into the shared buffer once per table) and the bytes of the
    // box mask (mask0: the scale-0 mask, nx * ny doubles); later only the
    // residual.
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
            if (table_.shared_psf) {
                if (psfKey == nullptr) return false;
                const bool held = table_.share_psf(psfKey, [&] {
                    copy_up(slot_.psf, psfd, sizeof(double) * n, "the shared PSF");
                    sync("the shared PSF upload");
                });
                if (!held) return false;
            } else {
                copy_up(slot_.psf, psfd, sizeof(double) * n, "the PSF");
            }
            box_ = box;
            nb_ = static_cast<double>(nb);
            whole_ = box.i0 == 0 && box.j0 == 0 && box.i1 == nx_ - 1 && box.j1 == ny_ - 1;
            eligible_ = true;
            copy_up(slot_.mask, bytes.data(), nb, "the box mask");
            sync("the PSF and box mask upload");
            planeReady_ = true;
        }
        const StepWords zero{};
        copy_up(slot_.residual, residual, sizeof(T) * n, "the residual");
        copy_up(slot_.result, &zero, kResultBytes, "the step result");
        sync("the residual upload");
        onDevice_ = true;
        return true;
    }

    // The point update of the component at (posI, posJ) with the factor sf
    // (the host's iterationGain * strengthOptimum_) on the device, and the
    // box's extrema and sum of squares after it (DESIGN §5, one iteration,
    // steps 3 and 4): two launches, a copy of kResultBytes to page-locked
    // memory and a wait for the stream.
    StepResult step(int posI, int posJ, double sf) {
        const Overlap o = point_overlap(nx_, ny_, posI, posJ);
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
        sync("the device step");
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

    // Moves the residual back into the host buffer `residual` (nx * ny values).
    void leave(T* residual) {
        const std::size_t n = static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_);
        onDevice_ = false;
        check(table_.driver->memcpy_dtoh_async(residual, slot_.residual, sizeof(T) * n, slot_.stream),
              "cuMemcpyDtoHAsync (the residual)");
        sync("the residual download");
    }

    bool on_device() const { return onDevice_; }
    bool whole_image() const { return whole_; }  // the box is the whole plane

private:
    static constexpr std::uint64_t kOneBits = 0x3ff0000000000000ULL;  // 1.0

    void check(cudadrv::CUresult result, const char* what) const {
        if (result != cudadrv::kSuccess)
            throw DeviceFailure(std::string("asp device: ") + what + " failed: " + table_.driver->error_name(result));
    }
    void copy_up(cudadrv::CUdeviceptr dst, const void* src, std::size_t bytes, const char* what) const {
        check(table_.driver->memcpy_htod_async(dst, src, bytes, slot_.stream),
              (std::string("cuMemcpyHtoDAsync (") + what + ")").c_str());
    }
    void sync(const char* what) const {
        check(table_.driver->stream_synchronize(slot_.stream),
              (std::string("cuStreamSynchronize (") + what + ")").c_str());
    }

    DeviceTable& table_;
    const Slot& slot_;
    int nx_, ny_;
    BoxIndex box_;
    double nb_ = 0.0;
    bool whole_ = false;
    bool eligible_ = true, planeReady_ = false, onDevice_ = false;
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
//    free slot, which it keeps to its end, and keeps a copy of both arrays
//    (2 b N bytes): the snapshots are bounded by the slots (DESIGN §10, P6).
//    A plane that finds every slot taken there, or has no room for the copy,
//    stays on the host for good; a plane with no snapshot never enters.
//  * enter(): HOST -> DEVICE, at a Hogbom run's second point update, on the
//    plane's slot; a plane that the slot or its box mask cannot take stays on
//    the host for good and returns its slot (DeviceLink::enter).
//  * step(), leave(): the device step and DEVICE -> HOST (the cleaner's
//    ensureHost), with the test knobs applied (TestKnobs, per plane: the
//    k-th device step of the plane).
//  * replay(): the snapshot back into the residual and the model, the reason
//    counted; a DeviceFailure ends the device for the call.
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
        release();
        if (table_) table_->add_stats(mine_);
    }

    // Whether the plane may still use the device.
    bool active() const { return eligible_ && !table_->failed(); }

    void before_write() {
        if (snapped_ || !active()) return;
        slot_ = table_->take_slot();
        if (slot_ < 0) {  // every slot is taken: the plane stays on the host, with no snapshot
            eligible_ = false;
            return;
        }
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
    // host, having changed nothing.
    bool enter(const double* psfd, const double* mask0, BoxIndex box, const void* psfKey) {
        if (!snapped_ || !active()) return false;
        if (!link_) link_.emplace(*table_, slot_, nx_, ny_);
        const auto t0 = Clock::now();
        const bool entered = link_->enter(residual_, psfd, mask0, box, psfKey);
        mine_.upload_s += seconds(t0);
        if (!entered) {
            eligible_ = false;
            release();
            return false;
        }
        if (mine_.runs++ == 0) mine_.planes = 1;
        if (table_->knobs.poison)  // a host read of the residual that the device sites missed now shows
            std::fill_n(residual_, n_, std::numeric_limits<T>::quiet_NaN());
        return true;
    }

    StepResult step(int posI, int posJ, double sf) {
        const TestKnobs& knobs = table_->knobs;
        if (knobs.fail_at > 0 && steps_ + 1 == knobs.fail_at)
            throw DeviceFailure("asp device: a device failure injected by " + std::string(kTestKnobPrefix) + "FAIL");
        const auto t0 = Clock::now();
        StepResult r = link_->step(posI, posJ, sf);
        mine_.step_s += seconds(t0);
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
        mine_.download_s += seconds(t0);
    }

    bool on_device() const { return link_ && link_->on_device(); }
    bool whole_image() const { return link_ && link_->whole_image(); }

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
        release();
    }

private:
    using Clock = std::chrono::steady_clock;
    static double seconds(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

    void release() {
        link_.reset();
        if (slot_ >= 0) table_->return_slot(slot_);
        slot_ = -1;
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
};

}  // namespace aspdev
