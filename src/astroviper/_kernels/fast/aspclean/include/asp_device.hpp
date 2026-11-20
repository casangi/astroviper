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

#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>

#include "asp_clean.hpp"  // deconvolvers::PlaneStopTest, DivergenceControl, StopReason
#include "strict_fp.hpp"

namespace aspdev {

// ---------------------------------------------------------------------------
// The reasons a plane leaves the device and is replayed on the host.
// ---------------------------------------------------------------------------

// A decision that the radius of a sum leaves open (CertifiedStopTest), or a
// read of a sum that the device left inexact (require_exact).
struct Uncertain : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A device step produced a value that is not finite. An overflow to +-inf
// would still be the reference's bits, but a NaN made on the device (inf -
// inf) is the GPU's default NaN, not SSE2's, so the device never carries a
// value that is not finite forward.
struct NonFinite : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A CUDA call failed (or a test knob made it fail).
struct DeviceFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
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
