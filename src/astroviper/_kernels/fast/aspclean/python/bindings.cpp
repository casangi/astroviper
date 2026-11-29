// Python entries of the fast Asp model update: clean and clean_cube of the
// reference binding (deconvolvers/aspclean/python/bindings.cpp at e0c0d126),
// with its names, parameters, defaults, docstrings, checks, exceptions and
// results, calling aspclean_fast:: instead of aspclean::. The reference's test
// helpers (psf_gaussian_width, convolve_centered, lbfgs_minimize) are not
// hooked and not repeated here. The changes, none of which changes a value:
//  * after the checks, a call that needs the reference (its PSF, model or
//    searched residual holds a value that is not finite, or one of magnitude
//    2^64 or more: aspclean_fast::needs_reference), or whose model overlaps
//    its residual without being it, is declined: the reference binding runs
//    it with the same arguments, and the kernel switch traces it with path
//    "declined". In a cube only the planes that need the reference run it,
//    each alone (ReferencePlanes), unless all do or the cube's arrays overlap;
//    the call's path is then "fast";
//  * the PSF and the mask are read in place at any alignment (Unaligned); a
//    misaligned residual or model is updated through an aligned copy
//    (Aligned) that goes back to the caller's buffer at the end; an argument
//    that is the residual or the model itself (the same address) is read from
//    that array's working buffer, as the reference updates such an array in
//    place;
//  * the components are copied only when there is one (memcpy from the null
//    data() of an empty vector is undefined, even of 0 bytes).

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "asp_clean_fast.hpp"
#include "isa.hpp"
#include "strict_fp.hpp"

namespace py = pybind11;

#if ASP_DEVICE
// The dev module (_aspclean_dev_ext, asp=gpu's host side) adds test entries:
//  * _stop_test_trace: aspdev::CertifiedStopTest on a sequence of (peak, sum,
//    radius) beside deconvolvers::PlaneStopTest<double> on a sequence of exact
//    sums, with each one's return code and state after every call. The
//    reference's state is private, so it is read by probes: calls on copies
//    of the test whose return code shows one value (a bisection over the
//    doubles for the start peak and the lowest sum, over the counts for the
//    counter);
//  * _parse_test_knobs: aspdev::parse_test_knobs on a dict of variables.
// and the device entries (device_check below):
//  * _set_device: the calling thread's aspdev::DeviceTable, from the dict that
//    gpu/aspclean.py builds (None clears it), which clean and clean_cube then
//    use (their planes' device mode: asp_clean_fast.cpp, aspdev::PlaneDevice);
//  * _take_device_stats: the counts of the calls made with that table since
//    the last take (aspdev::DeviceStats), for the trace;
//  * _fp_state_default: whether the calling thread's MXCSR lets a call use
//    the device (aspdev::fp_state_default), for gpu/aspclean.py's route;
//  * _device_step_check: device steps (aspdev::DeviceLink) on given arrays,
//    returned with the host step's values: the reference's lines for the
//    point update, peakResidualMasked and the scale-0 find_max_abs_mask_box;
//  * _device_sum_check: one device step that changes nothing (a zero PSF) on
//    a given plane and box, for its sum of squares, radius and extrema.
#include <array>
#include <climits>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>

#include "asp_device.hpp"

namespace stop_trace {

using Control = deconvolvers::DivergenceControl<double>;
using Reference = deconvolvers::PlaneStopTest<double>;
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// The doubles that are not NaN in their order, as integers: -0 and +0 are 0,
// -inf and +inf the ends.
std::int64_t key(double x) {
    std::uint64_t b;
    std::memcpy(&b, &x, sizeof b);
    const auto magnitude = static_cast<std::int64_t>(b & 0x7fffffffffffffffULL);
    return (b >> 63) ? -magnitude : magnitude;
}

double of_key(std::int64_t k) {
    const std::uint64_t b = k < 0 ? (static_cast<std::uint64_t>(-k) | (1ULL << 63)) : static_cast<std::uint64_t>(k);
    double x;
    std::memcpy(&x, &b, sizeof x);
    return x;
}

// The least k in [lo, hi] for which `holds` (false, then true) is true, or hi + 1.
// hi - lo can exceed the range of int64 (the keys of -inf and +inf), so the
// half span is taken in uint64, where the difference is exact (below 2^64).
template <typename P>
std::int64_t least(std::int64_t lo, std::int64_t hi, P holds) {
    while (lo <= hi) {
        const std::uint64_t span = static_cast<std::uint64_t>(hi) - static_cast<std::uint64_t>(lo);
        const std::int64_t mid = lo + static_cast<std::int64_t>(span / 2);
        if (holds(mid))
            hi = mid - 1;
        else
            lo = mid + 1;
    }
    return lo;
}

// Whether s is above the lowest sum of `test` (rms_factor 1; a NaN peak
// factor keeps the peak test off): a call that is above it stops at once.
bool above(const Reference& test, double s) {
    Reference copy = test;
    return copy.check_divergence(1.0, s, Control{1, 1.0, kNaN}) == deconvolvers::STOP_DIVERGED;
}

// The lowest sum of a started test: the double below the least sum above it;
// +inf or NaN when no sum is (told apart by a sum 0, which lowers +inf only).
double lowest_sum(const Reference& test) {
    const std::int64_t hi = key(kInf);
    const std::int64_t k = least(key(-kInf), hi, [&](std::int64_t k) { return above(test, of_key(k)); });
    if (k <= hi) return of_key(k - 1);
    Reference copy = test;
    copy.check_divergence(1.0, 0.0, Control{-1, 1.0, 1.0});
    return above(copy, of_key(1)) ? kInf : kNaN;
}

// The counter of calls above the lowest sum, or -1 when no sum is above it
// (a lowest sum of +inf or NaN; then every call that tests resets it). A call
// above it with max_iter_divergence = M stops when counter + 1 >= M, so the
// least M at which it carries on is counter + 2.
int counter(const Reference& test) {
    if (!above(test, kInf)) return -1;
    const std::int64_t m = least(1, INT_MAX, [&](std::int64_t limit) {
        Reference copy = test;
        return copy.check_divergence(1.0, kInf, Control{static_cast<int>(limit), 1.0, kNaN}) ==
               deconvolvers::STOP_NONE;
    });
    return static_cast<int>(m - 2);
}

// The start peak of a started test: the double below the least finite peak
// that stops it with peak_factor 1 (a NaN sum is never above).
double start_peak(const Reference& test) {
    const double kMax = std::numeric_limits<double>::max();
    const std::int64_t hi = key(kMax);
    const std::int64_t k = least(key(-kMax), hi, [&](std::int64_t k) {
        Reference copy = test;
        return copy.check_divergence(of_key(k), kNaN, Control{0, 1.0, 1.0}) == deconvolvers::STOP_DIVERGED;
    });
    return k <= hi ? of_key(k - 1) : kMax;
}

using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;

// Code -1: the certified test threw Uncertain; -2: not called after that.
py::dict trace(const Doubles& peaks, const Doubles& values, const Doubles& radii, const Doubles& exact,
               int max_iter_divergence, double rms_factor, double peak_factor) {
    const py::ssize_t n = peaks.size();
    if (values.size() != n || radii.size() != n || exact.size() != n)
        throw std::invalid_argument("_stop_test_trace: peaks, values, radii and exact differ in length");
    const Control control{max_iter_divergence, rms_factor, peak_factor};
    py::array_t<int> code(n), n_above(n), ref_code(n), ref_n_above(n);
    py::array_t<std::int8_t> is_above(n), started(n), ref_started(n);
    py::array_t<double> start(n), min_lo(n), min_hi(n), ref_start(n), ref_min(n);
    aspdev::CertifiedStopTest certified;
    Reference reference;
    bool certain = true, refStarted = false;
    for (py::ssize_t k = 0; k < n; ++k) {
        if (certain) {
            try {
                code.mutable_at(k) =
                    certified.check_divergence(peaks.at(k), aspdev::Sum{values.at(k), radii.at(k)}, control);
            } catch (const aspdev::Uncertain&) {
                code.mutable_at(k) = -1;
                certain = false;
            }
        } else {
            code.mutable_at(k) = -2;
        }
        is_above.mutable_at(k) = static_cast<std::int8_t>(certain ? certified.last_above() : -1);
        started.mutable_at(k) = static_cast<std::int8_t>(certified.started());
        n_above.mutable_at(k) = certified.n_above();
        start.mutable_at(k) = certified.start_peak();
        min_lo.mutable_at(k) = certified.min_lo();
        min_hi.mutable_at(k) = certified.min_hi();

        ref_code.mutable_at(k) = reference.check_divergence(peaks.at(k), exact.at(k), control);
        refStarted = refStarted || std::isfinite(peaks.at(k));
        ref_started.mutable_at(k) = static_cast<std::int8_t>(refStarted);
        ref_n_above.mutable_at(k) = refStarted ? counter(reference) : -1;
        ref_start.mutable_at(k) = refStarted ? start_peak(reference) : kNaN;
        ref_min.mutable_at(k) = refStarted ? lowest_sum(reference) : kNaN;
    }
    py::dict r;
    r["code"] = code;
    r["above"] = is_above;
    r["started"] = started;
    r["n_above"] = n_above;
    r["start_peak"] = start;
    r["min_lo"] = min_lo;
    r["min_hi"] = min_hi;
    r["ref_code"] = ref_code;
    r["ref_started"] = ref_started;
    r["ref_n_above"] = ref_n_above;
    r["ref_start_peak"] = ref_start;
    r["ref_min"] = ref_min;
    return r;
}

py::dict parse_knobs(const py::dict& environ) {
    std::string value;
    const aspdev::TestKnobs knobs = aspdev::parse_test_knobs([&](const char* name) -> const char* {
        if (!environ.contains(name)) return nullptr;
        value = py::cast<std::string>(environ[name]);
        return value.c_str();
    });
    py::dict r;
    r["radius_scale"] = knobs.radius_scale;
    r["nonfinite_at"] = knobs.nonfinite_at;
    r["fail_at"] = knobs.fail_at;
    r["poison"] = knobs.poison;
    return r;
}

}  // namespace stop_trace

namespace device_check {

using aspdev::BoxIndex;
using Box4 = std::array<int, 4>;  // (i0, j0, i1, j1), inclusive

BoxIndex box_index(const Box4& b) { return BoxIndex{b[0], b[1], b[2], b[3]}; }

std::uint64_t address(const py::dict& d, const char* key, bool nonzero) {
    const std::uint64_t value = py::cast<std::uint64_t>(d[key]);
    if (nonzero && value == 0) throw std::invalid_argument(std::string("_set_device: ") + key + " is 0");
    return value;
}

std::size_t bytes(const py::dict& d, const char* key) { return py::cast<std::size_t>(d[key]); }

// The table of the calling thread, from gpu/aspclean.py's dict (or None to
// clear it): "context", "step_float32", "step_float64" (0: not compiled),
// "finish", "floor", "shared_psf" (optional, default False: every slot's
// "psf" is then the same buffer) and "slots", each slot a dict of "stream",
// the device buffers "residual", "psf", "mask", "rows" and "result" with their
// sizes "<name>_bytes" (the result's is kResultBytes), and "pinned"
// (kResultBytes of page-locked memory). The CUDA driver must be loaded
// (RuntimeError), and the test knobs are read from the environment
// (ValueError).
void set_device(const py::object& table) {
    std::shared_ptr<aspdev::DeviceTable>& current = aspdev::thread_table();
    if (table.is_none()) {
        current.reset();
        return;
    }
    const py::dict t = table.cast<py::dict>();
    const py::list slots = t["slots"].cast<py::list>();
    if (slots.size() == 0) throw std::invalid_argument("_set_device: the table has no slot");
    auto made = std::make_shared<aspdev::DeviceTable>(slots.size());
    made->context = reinterpret_cast<cudadrv::CUcontext>(address(t, "context", true));
    made->step_float = reinterpret_cast<cudadrv::CUfunction>(address(t, "step_float32", false));
    made->step_double = reinterpret_cast<cudadrv::CUfunction>(address(t, "step_float64", false));
    made->finish = reinterpret_cast<cudadrv::CUfunction>(address(t, "finish", true));
    if (made->step_float == nullptr && made->step_double == nullptr)
        throw std::invalid_argument("_set_device: the table has no step kernel");
    made->floor = py::cast<std::int64_t>(t["floor"]);
    if (made->floor < 0) throw std::invalid_argument("_set_device: the floor is negative");
    for (std::size_t s = 0; s < slots.size(); ++s) {
        const py::dict d = slots[s].cast<py::dict>();
        aspdev::Slot& slot = made->slots[s];
        slot.stream = reinterpret_cast<cudadrv::CUstream>(address(d, "stream", false));
        slot.residual = address(d, "residual", true);
        slot.psf = address(d, "psf", true);
        slot.mask = address(d, "mask", true);
        slot.rows = address(d, "rows", true);
        slot.result = address(d, "result", true);
        slot.pinned = reinterpret_cast<void*>(address(d, "pinned", true));
        slot.residualBytes = bytes(d, "residual_bytes");
        slot.psfBytes = bytes(d, "psf_bytes");
        slot.maskBytes = bytes(d, "mask_bytes");
        slot.rowsBytes = bytes(d, "rows_bytes");
        if (bytes(d, "result_bytes") < aspdev::kResultBytes)
            throw std::invalid_argument("_set_device: a slot's result buffer is under kResultBytes");
    }
    made->shared_psf = t.contains("shared_psf") && py::cast<bool>(t["shared_psf"]);
    for (const aspdev::Slot& slot : made->slots)
        if (made->shared_psf && (slot.psf != made->slots[0].psf || slot.psfBytes != made->slots[0].psfBytes))
            throw std::invalid_argument("_set_device: a shared PSF needs one psf buffer in every slot");
    made->knobs = aspdev::parse_test_knobs([](const char* name) -> const char* { return std::getenv(name); });
    std::string error;
    made->driver = cudadrv::load(error);
    if (made->driver == nullptr) throw std::runtime_error("asp=gpu: " + error);
    current = std::move(made);
}

// The counts of the calling thread's table since the last take (None without
// a table), reset.
py::object take_device_stats() {
    const std::shared_ptr<aspdev::DeviceTable>& table = aspdev::thread_table();
    if (!table) return py::none();
    const aspdev::DeviceStats s = table->take_stats();
    py::dict reasons;
    reasons["uncertain"] = s.uncertain;
    reasons["nonfinite"] = s.nonfinite;
    reasons["device_failure"] = s.device_failure;
    py::dict r;
    r["planes"] = s.planes;
    r["runs"] = s.runs;
    r["iterations"] = s.iterations;
    r["snapshots"] = s.snapshots;
    r["replays"] = s.replays;
    r["replay_reasons"] = reasons;
    r["fp_state"] = s.fp_state;
    r["failed"] = s.failed;
    r["declined"] = s.declined;
    r["failure"] = s.failure;
    r["upload_s"] = s.upload_s;
    r["step_s"] = s.step_s;
    r["download_s"] = s.download_s;
    return r;
}

// A slot of the calling thread's table, taken for one check.
class HeldSlot {
public:
    HeldSlot() : table_(aspdev::thread_table()) {
        if (!table_) throw std::runtime_error("asp device: no table is set (_set_device)");
        slot_ = table_->take_slot();
        if (slot_ < 0) throw std::runtime_error("asp device: every slot of the table is taken");
    }
    HeldSlot(const HeldSlot&) = delete;
    HeldSlot& operator=(const HeldSlot&) = delete;
    ~HeldSlot() { table_->return_slot(slot_); }
    aspdev::DeviceTable& table() const { return *table_; }
    int slot() const { return slot_; }

private:
    std::shared_ptr<aspdev::DeviceTable> table_;
    int slot_ = -1;
};

// The host step, in the reference's lines (deconvolvers/aspclean asp_clean.cpp).
// The point update of the component at (posI, posJ) (aspclean(), "A point
// component: the shifted PSF").
template <typename T>
void host_point_update(std::vector<T>& residual, const std::vector<double>& psfd, int nx, int ny, int posI,
                       int posJ, double scaleFactor) {
    const int di = nx / 2 - posI, dj = ny / 2 - posJ;
    const int i0 = std::max(0, -di), i1 = std::min(nx, nx - di);
    const int j0 = std::max(0, -dj), j1 = std::min(ny, ny - dj);
    for (int j = j0; j < j1; ++j) {
        const double* prow = psfd.data() + static_cast<std::size_t>(j + dj) * nx;
        for (int i = i0; i < i1; ++i) {
            T& r = residual[static_cast<std::size_t>(j) * nx + i];
            r = static_cast<T>(static_cast<double>(r) - scaleFactor * prow[i + di]);
        }
    }
}

struct HostScan {
    double peak = 0.0, peakSigned = 0.0, sumSquares = 0.0, maxAbs = 0.0;
    int posI = 0, posJ = 0;
};

// peakResidualMasked() on the bounding box `bbox` (blc0, blc1, trc0, trc1 as
// i0, j0, i1, j1), then find_max_abs_mask_box on the scale-0 box.
template <typename T>
HostScan host_scan(const std::vector<T>& residual, const std::vector<double>& mask0, int nx, int ny,
                   const BoxIndex& box, const BoxIndex& bbox) {
    HostScan h;
    double minVal = 0.0;
    double maxVal = 0.0;
    double sumSquares = 0.0;
    for (int j = bbox.j0; j <= bbox.j1; ++j) {
        const bool inRows = (j >= box.j0 && j <= box.j1);
        for (int i = bbox.i0; i <= bbox.i1; ++i) {
            const double d = static_cast<double>(residual[static_cast<std::size_t>(j) * nx + i]);
            if (inRows && i >= box.i0 && i <= box.i1) {
                const double v = d * mask0[static_cast<std::size_t>(j) * nx + i];
                sumSquares += v * v;
                if (v > maxVal) maxVal = v;
                if (v < minVal) minVal = v;
            }
        }
    }
    h.peakSigned = std::fabs(maxVal) >= std::fabs(minVal) ? maxVal : minVal;
    h.peak = std::max(std::fabs(maxVal), std::fabs(minVal));
    h.sumSquares = sumSquares;

    double mn = 0.0, mx = 0.0;
    int mnI = 0, mnJ = 0, mxI = 0, mxJ = 0;
    if (box.i0 == 0 && box.j0 == 0 && box.i1 == nx - 1 && box.j1 == ny - 1)
        mn = mx = static_cast<double>(residual[0]) * mask0[0];
    for (int j = box.j0; j <= box.j1; ++j) {
        for (int i = box.i0; i <= box.i1; ++i) {
            const double v = static_cast<double>(residual[static_cast<std::size_t>(j) * nx + i]) *
                             mask0[static_cast<std::size_t>(j) * nx + i];
            if (v > mx) { mx = v; mxI = i; mxJ = j; }
            if (v < mn) { mn = v; mnI = i; mnJ = j; }
        }
    }
    h.maxAbs = mx; h.posI = mxI; h.posJ = mxJ;
    if (std::abs(mn) > std::abs(mx)) { h.maxAbs = mn; h.posI = mnI; h.posJ = mnJ; }
    return h;
}

template <typename T>
std::vector<T> plane_copy(const py::array& a, const char* name, py::ssize_t& ny, py::ssize_t& nx) {
    if (a.ndim() != 2) throw std::invalid_argument(std::string(name) + " must be a 2-D array");
    const auto c = py::array_t<T, py::array::c_style | py::array::forcecast>::ensure(a);
    if (!c || !a.dtype().equal(py::dtype::of<T>()))
        throw std::invalid_argument(std::string(name) + " has another dtype than the residual");
    ny = c.shape(0);
    nx = c.shape(1);
    return std::vector<T>(c.data(), c.data() + c.size());
}

template <typename T>
py::array_t<T> plane_array(const std::vector<T>& v, py::ssize_t ny, py::ssize_t nx) {
    py::array_t<T> a({ny, nx});
    std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(T));
    return a;
}

template <typename T>
py::dict step_check_t(const py::array& residual, const py::array& psf, const py::array& mask, const Box4& box4,
                      const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& positions,
                      const py::array_t<double, py::array::c_style | py::array::forcecast>& factors,
                      const std::optional<Box4>& bbox4, bool reenter) {
    py::ssize_t ny = 0, nx = 0, pny = 0, pnx = 0, mny = 0, mnx = 0;
    std::vector<T> host = plane_copy<T>(residual, "residual", ny, nx);
    const std::vector<T> psfT = plane_copy<T>(psf, "psf", pny, pnx);
    const std::vector<double> mask0 = plane_copy<double>(mask, "mask", mny, mnx);
    if (pny != ny || pnx != nx || mny != ny || mnx != nx)
        throw std::invalid_argument("residual, psf and mask differ in shape");
    if (positions.ndim() != 2 || positions.shape(1) != 2 || factors.ndim() != 1 ||
        factors.shape(0) != positions.shape(0))
        throw std::invalid_argument("positions must be (k, 2) and factors (k,)");
    const BoxIndex box = box_index(box4), bbox = box_index(bbox4.value_or(box4));
    const int inx = static_cast<int>(nx), iny = static_cast<int>(ny);
    std::vector<double> psfd(psfT.size());
    for (std::size_t k = 0; k < psfT.size(); ++k) psfd[k] = static_cast<double>(psfT[k]);  // the fast's psfd_
    std::vector<T> dev = host;

    const py::ssize_t k = factors.shape(0);
    py::array_t<double> mx(k), mn(k), v00(k), sum(k), radius(k), peak(k), peakSigned(k), maxAbs(k);
    py::array_t<std::int64_t> kmx(k), kmn(k), posI(k), posJ(k);
    py::array_t<double> hostPeak(k), hostPeakSigned(k), hostSum(k), hostMaxAbs(k);
    py::array_t<std::int64_t> hostPosI(k), hostPosJ(k);
    py::dict r;
    HeldSlot held;
    aspdev::DeviceLink<T> link(held.table(), held.slot(), inx, iny);
    const bool entered = link.enter(dev.data(), psfd.data(), mask0.data(), box);
    r["entered"] = entered;
    py::ssize_t done = 0, nonfinite = -1;
    if (entered) {
        for (py::ssize_t s = 0; s < k; ++s) {
            const int pi = static_cast<int>(positions.at(s, 0)), pj = static_cast<int>(positions.at(s, 1));
            host_point_update(host, psfd, inx, iny, pi, pj, factors.at(s));
            const HostScan h = host_scan(host, mask0, inx, iny, box, bbox);
            hostPeak.mutable_at(s) = h.peak;
            hostPeakSigned.mutable_at(s) = h.peakSigned;
            hostSum.mutable_at(s) = h.sumSquares;
            hostMaxAbs.mutable_at(s) = h.maxAbs;
            hostPosI.mutable_at(s) = h.posI;
            hostPosJ.mutable_at(s) = h.posJ;
            aspdev::StepResult d;
            try {
                d = link.step(pi, pj, factors.at(s));
            } catch (const aspdev::NonFinite&) {
                nonfinite = s;
                break;
            }
            mx.mutable_at(s) = d.mx;
            mn.mutable_at(s) = d.mn;
            kmx.mutable_at(s) = d.kmx;
            kmn.mutable_at(s) = d.kmn;
            v00.mutable_at(s) = d.v00;
            sum.mutable_at(s) = d.sum.value;
            radius.mutable_at(s) = d.sum.radius;
            double ps = 0.0;
            peak.mutable_at(s) = aspdev::masked_peak(d, ps);
            peakSigned.mutable_at(s) = ps;
            double ma = 0.0;
            int ii = 0, jj = 0;
            aspdev::search_extrema(d, link.whole_image(), inx, ma, ii, jj);
            maxAbs.mutable_at(s) = ma;
            posI.mutable_at(s) = ii;
            posJ.mutable_at(s) = jj;
            done = s + 1;
            if (reenter && s + 1 < k) {
                link.leave(dev.data());
                if (!link.enter(dev.data(), psfd.data(), mask0.data(), box))
                    throw std::runtime_error("asp device: a plane that entered once did not enter again");
            }
        }
        link.leave(dev.data());
    }
    r["steps"] = done;
    r["nonfinite_at"] = nonfinite;
    r["whole_image"] = link.whole_image();
    r["device_residual"] = plane_array(dev, ny, nx);
    r["host_residual"] = plane_array(host, ny, nx);
    r["mx"] = mx; r["mn"] = mn; r["kmx"] = kmx; r["kmn"] = kmn; r["v00"] = v00;
    r["sum"] = sum; r["radius"] = radius;
    r["peak"] = peak; r["peak_signed"] = peakSigned;
    r["max_abs"] = maxAbs; r["pos_i"] = posI; r["pos_j"] = posJ;
    r["host_peak"] = hostPeak; r["host_peak_signed"] = hostPeakSigned; r["host_sum"] = hostSum;
    r["host_max_abs"] = hostMaxAbs; r["host_pos_i"] = hostPosI; r["host_pos_j"] = hostPosJ;
    return r;
}

py::dict step_check(const py::array& residual, const py::array& psf, const py::array& mask, const Box4& box,
                    const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>& positions,
                    const py::array_t<double, py::array::c_style | py::array::forcecast>& factors,
                    const std::optional<Box4>& bbox, bool reenter) {
    if (residual.dtype().equal(py::dtype::of<float>()))
        return step_check_t<float>(residual, psf, mask, box, positions, factors, bbox, reenter);
    if (residual.dtype().equal(py::dtype::of<double>()))
        return step_check_t<double>(residual, psf, mask, box, positions, factors, bbox, reenter);
    throw std::invalid_argument("residual must be float32 or float64");
}

template <typename T>
py::dict sum_check_t(const py::array& plane, const Box4& box4) {
    py::ssize_t ny = 0, nx = 0;
    const std::vector<T> input = plane_copy<T>(plane, "plane", ny, nx);
    const BoxIndex box = box_index(box4);
    const int inx = static_cast<int>(nx), iny = static_cast<int>(ny);
    std::vector<double> psfd(input.size(), 0.0), mask0(input.size(), 0.0);
    if (!box.empty() && box.i0 >= 0 && box.j0 >= 0 && box.i1 < inx && box.j1 < iny)
        for (int j = box.j0; j <= box.j1; ++j)
            for (int i = box.i0; i <= box.i1; ++i) mask0[static_cast<std::size_t>(j) * nx + i] = 1.0;
    std::vector<T> dev = input;
    py::dict r;
    HeldSlot held;
    aspdev::DeviceLink<T> link(held.table(), held.slot(), inx, iny);
    const bool entered = link.enter(dev.data(), psfd.data(), mask0.data(), box);
    r["entered"] = entered;
    r["nonfinite"] = false;
    if (!entered) return r;
    aspdev::StepResult d;
    try {
        d = link.step(inx / 2, iny / 2, 0.0);  // r - 0 * (+0) = r: nothing changes
    } catch (const aspdev::NonFinite&) {
        r["nonfinite"] = true;
        link.leave(dev.data());
        return r;
    }
    link.leave(dev.data());
    r["unchanged"] = std::memcmp(dev.data(), input.data(), input.size() * sizeof(T)) == 0;
    r["n"] = static_cast<double>(box.width() * box.height());
    r["mx"] = d.mx;
    r["kmx"] = d.kmx;
    r["mn"] = d.mn;
    r["kmn"] = d.kmn;
    r["value"] = d.sum.value;
    r["radius"] = d.sum.radius;
    r["lo"] = d.sum.value - d.sum.radius;  // the ends CertifiedStopTest takes
    r["hi"] = d.sum.value + d.sum.radius;
    return r;
}

py::dict sum_check(const py::array& plane, const Box4& box) {
    if (plane.dtype().equal(py::dtype::of<float>())) return sum_check_t<float>(plane, box);
    if (plane.dtype().equal(py::dtype::of<double>())) return sum_check_t<double>(plane, box);
    throw std::invalid_argument("plane must be float32 or float64");
}

}  // namespace device_check

#endif
// Compare dtype values: pickle/Dask may reconstruct an equivalent NumPy dtype
// with a different descriptor object, while the underlying buffer is unchanged.

// Validate that `arr` has dtype T, ndim dimensions, the expected shape and is
// C-contiguous. If `writable`, also require it writeable. Returns buffer_info
// so the caller can take the raw pointer with no copy.
template <typename T>
static py::buffer_info check_array(py::array& arr, const char* name, int ndim,
                                   const std::vector<py::ssize_t>& shape,
                                   bool writable) {
    if (!arr.dtype().equal(py::dtype::of<T>()))
        throw std::runtime_error(std::string(name) + " has wrong dtype; expected " +
                                 py::cast<std::string>(py::dtype::of<T>().attr("name")));
    if (!(arr.flags() & py::array::c_style))
        throw std::runtime_error(std::string(name) +
                                 " must be C-contiguous (no copy is made)");
    if (writable && !arr.writeable())
        throw std::runtime_error(std::string(name) +
                                 " must be writeable (modified in place)");
    py::buffer_info info = arr.request(writable);
    if (info.ndim != ndim)
        throw std::runtime_error(std::string(name) + " must be a " +
                                 std::to_string(ndim) + "-D array");
    for (int d = 0; d < ndim; ++d)
        if (info.shape[d] != shape[d])
            throw std::runtime_error(std::string(name) + " has an unexpected shape");
    return info;
}

// The iteration history fields (record_iteration_history), with their records.
static const std::pair<const char*, std::vector<double> aspclean::AspResult::*>
    kIterationHistoryRecords[] = {
        {"iteration_peak_residual", &aspclean::AspResult::history_peak},
        {"iteration_residual_rms", &aspclean::AspResult::history_rms},
        {"iteration_component_l", &aspclean::AspResult::history_l},
        {"iteration_component_m", &aspclean::AspResult::history_m},
        {"iteration_component_scale", &aspclean::AspResult::history_scale},
        {"iteration_component_flux", &aspclean::AspResult::history_flux},
};

static py::array_t<double> history_array(const std::vector<double>& values) {
    return py::array_t<double>(static_cast<py::ssize_t>(values.size()), values.data());
}

// Components of each kind the model update of every plane of a cube
// subtracted (clean_cube's count arrays).
static const std::pair<const char*, int aspclean::AspResult::*> kCubeCounts[] = {
    {"n_residual_components", &aspclean::AspResult::n_residual_components},
    {"n_scale_components", &aspclean::AspResult::n_scale_components},
    {"n_point_components", &aspclean::AspResult::n_point_components},
    {"n_significance_components", &aspclean::AspResult::n_significance_components},
    {"n_hogbom_runs", &aspclean::AspResult::n_hogbom_runs},
    {"n_switch_no_change", &aspclean::AspResult::n_switch_no_change},
    {"n_switch_point_scales", &aspclean::AspResult::n_switch_point_scales},
    {"n_switch_fused", &aspclean::AspResult::n_switch_fused},
};

// The first item of the array `name` of a result dict.
template <typename V>
static V first_item(const py::dict& r, const char* name) {
    const py::array a = r[name].cast<py::array>();
    V v;
    std::memcpy(&v, a.data(), sizeof(V));
    return v;
}

// The plane of a 1 x 1 x 1 cube from the reference's clean_cube, as the
// arrays of clean_cube report a plane (the GIL is held).
static aspclean::AspResult reference_plane(const py::dict& r, bool history) {
    aspclean::AspResult res;
    res.iterations = first_item<int>(r, "iterations_performed");
    res.retval = first_item<int>(r, "retval");
    res.stop_code = first_item<int>(r, "stop_code");
    res.peak_residual = first_item<double>(r, "peak_residual");
    res.model_flux = first_item<double>(r, "model_flux");
    for (const auto& [name, member] : kCubeCounts) res.*member = first_item<int>(r, name);
    if (history)
        for (const auto& [name, record] : kIterationHistoryRecords) {
            const py::list per_time = r[name].cast<py::list>();
            const py::array a = per_time[0].cast<py::list>()[0].cast<py::list>()[0].cast<py::array>();
            const double* values = static_cast<const double*>(a.data());
            (res.*record).assign(values, values + a.size());
        }
    return res;
}

// The data of a checked array, or an aligned copy of it when its address is
// not a multiple of alignof(T): Dask can hand a worker an array at any byte
// offset of a frame it received, and reading a T at such an address is
// undefined (the reference reads it in place, which x86-64 tolerates). The
// copy has the same bytes, so the results are the same; with `write_back` it
// goes back to the caller's buffer at the end of the call (the residual and
// the model are updated in place).
template <typename T>
class Aligned {
public:
    Aligned(void* caller, std::size_t count, bool write_back)
        : caller_(caller), count_(count), write_back_(write_back) {
        if (count_ == 0 || reinterpret_cast<std::uintptr_t>(caller_) % alignof(T) == 0) {
            data_ = static_cast<T*>(caller_);
            return;
        }
        copy_.resize(count_);
        std::memcpy(copy_.data(), caller_, count_ * sizeof(T));
        data_ = copy_.data();
    }
    Aligned(const py::buffer_info& info, bool write_back)
        : Aligned(info.ptr, static_cast<std::size_t>(info.size), write_back) {}
    Aligned(const Aligned&) = delete;
    Aligned& operator=(const Aligned&) = delete;
    ~Aligned() {
        if (write_back_ && !copy_.empty()) std::memcpy(caller_, copy_.data(), count_ * sizeof(T));
    }
    T* get() const { return data_; }

private:
    void* caller_;
    std::size_t count_;
    bool write_back_;
    std::vector<T> copy_;
    T* data_ = nullptr;
};

template <typename T>
static aspclean_fast::Unaligned<T> items(const void* p) {
    return {static_cast<const unsigned char*>(p)};
}

// A read-only argument at `p` (null: absent): read in place at any alignment,
// or from the residual's or the model's working buffer when it is that array
// itself (the same address), so that the kernel sees the updates of it, as the
// reference, which works in place, does.
template <typename T>
static aspclean_fast::Unaligned<T> read_only(const void* p, const void* residual, const T* residual_data,
                                            const void* model, const T* model_data) {
    if (p != nullptr && p == residual) return items<T>(residual_data);
    if (p != nullptr && p == model) return items<T>(model_data);
    return items<T>(p);
}

// Whether two checked arrays share a byte (an absent mask shares none).
static bool overlap(const py::buffer_info& a, const py::buffer_info& b) {
    if (a.ptr == nullptr || b.ptr == nullptr || a.size == 0 || b.size == 0) return false;
    const auto a0 = reinterpret_cast<std::uintptr_t>(a.ptr), b0 = reinterpret_cast<std::uintptr_t>(b.ptr);
    return a0 < b0 + static_cast<std::uintptr_t>(b.size * b.itemsize) &&
           b0 < a0 + static_cast<std::uintptr_t>(a.size * a.itemsize);
}

// A model that overlaps the residual without being it: the reference updates
// the two in one order at any thread count; this kernel's threads would race.
static bool entangled(const py::buffer_info& residual, const py::buffer_info& model) {
    return model.ptr != residual.ptr && overlap(residual, model);
}

// Whether the call must run the reference (aspclean_fast::needs_reference),
// from the caller's buffers before anything is written; the GIL is released.
template <typename T>
static bool declines(const py::buffer_info& residual, const py::buffer_info& model, const py::buffer_info& psf,
                     const py::buffer_info& mask, int threads) {
    if (entangled(residual, model)) return true;
    py::gil_scoped_release release;
    return aspclean_fast::needs_reference<T>(items<T>(residual.ptr), items<T>(model.ptr), items<T>(psf.ptr),
                                             items<T>(mask.ptr), static_cast<std::size_t>(residual.size),
                                             static_cast<std::size_t>(psf.size), threads);
}

static constexpr const char* kReference = "astroviper.processing_functions.imaging.deconvolvers.aspclean._aspclean_ext";

// Runs a declined call: the reference's entry with the call's arguments (so
// its result, exception and bits are the reference's), after telling the
// kernel switch, whose trace line of the call then has path "declined".
static py::dict run_reference(const char* entry, const py::dict& arguments) {
#if ASP_DEVICE
    if (const std::shared_ptr<aspdev::DeviceTable>& table = aspdev::thread_table()) {
        aspdev::DeviceStats declined;  // asp=gpu then keeps the "declined" trace line
        declined.declined = true;
        table->add_stats(declined);
    }
#endif
    py::module_::import("astroviper._kernels._switch").attr("report_path")("asp", "declined");
    return py::module_::import(kReference).attr(entry)(**arguments).cast<py::dict>();
}

// The keyword arguments of the options that clean and clean_cube share.
static void add_options(py::dict& a, const aspclean::AspOptions& o) {
    a["asp_scale_significance"] = o.asp_scale_significance;
    a["asp_significance"] = o.asp_significance;
    a["asp_residual_components"] = o.asp_residual_components;
    a["asp_residual_component_noise_floor"] = o.asp_residual_component_noise_floor;
    a["asp_residual_component_min_fraction"] = o.asp_residual_component_min_fraction;
    a["asp_residual_component_max_epsilon_fraction"] = o.asp_residual_component_max_epsilon_fraction;
    a["asp_residual_component_switch_factor"] = o.asp_residual_component_switch_factor;
    a["asp_residual_component_floor_at_threshold"] = o.asp_residual_component_floor_at_threshold;
    a["asp_residual_component_positive_only"] = o.asp_residual_component_positive_only;
    a["asp_significance_gain"] = o.asp_significance_gain;
    a["asp_no_change_tolerance"] = o.asp_no_change_tolerance;
    a["record_iteration_history"] = o.record_iteration_history;
    a["asp_min_mask_coverage"] = o.asp_min_mask_coverage;
}

template <typename T, typename Arguments>
static py::dict plane_impl(py::array residual, py::array psf, py::array model,
                           py::array mask, double gain, double threshold_per_cycle,
                           int max_iter_per_cycle_updated, double asp_fused_threshold,
                           double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode,
                           int asp_scale_normalization_method,
                           bool verbose, int max_iter_divergence,
                           double divergence_rms_factor, double divergence_peak_factor,
                           int processing_function_threads, bool asp_stop_after_hogbom_run,
                           const aspclean::AspOptions& options, const Arguments& arguments) {
    const int ny = static_cast<int>(residual.shape(0));
    const int nx = static_cast<int>(residual.shape(1));
    const std::vector<py::ssize_t> shp = {ny, nx};

    py::buffer_info ri = check_array<T>(residual, "residual", 2, shp, true);
    py::buffer_info mi = check_array<T>(model, "model", 2, shp, true);
    py::buffer_info pi = check_array<T>(psf, "psf", 2, shp, false);

    py::buffer_info ki;
    if (mask.size() > 0) ki = check_array<T>(mask, "mask", 2, shp, false);
    // No mask: a null pointer (ki holds none).
    aspclean_fast::check_controls(asp_psf_width, asp_largest_scale, asp_stop_point_mode,
                                  asp_scale_normalization_method, options.asp_min_mask_coverage);
    if (declines<T>(ri, mi, pi, ki, processing_function_threads))
        return run_reference("clean", arguments());
    // A model that is the residual itself shares its working buffer.
    const bool shared = mi.ptr == ri.ptr;
    const Aligned<T> rd(ri, true);
    const Aligned<T> md(shared ? nullptr : mi.ptr, shared ? 0 : static_cast<std::size_t>(mi.size), true);
    T* const modelp = shared ? rd.get() : md.get();

    deconvolvers::DivergenceControl<double> divergence;
    divergence.max_iter_divergence = max_iter_divergence;
    divergence.rms_factor = divergence_rms_factor;
    divergence.peak_factor = divergence_peak_factor;
    aspclean::AspResult res;
    {
        py::gil_scoped_release release;  // C++ touches no Python objects
        res = aspclean_fast::aspclean_plane<T>(
            rd.get(), modelp, read_only<T>(pi.ptr, ri.ptr, rd.get(), mi.ptr, modelp),
            read_only<T>(ki.ptr, ri.ptr, rd.get(), mi.ptr, modelp), nx, ny, gain, threshold_per_cycle,
            max_iter_per_cycle_updated, asp_fused_threshold, asp_psf_width, asp_largest_scale,
            asp_stop_point_mode, asp_scale_normalization_method, asp_stop_after_hogbom_run,
            verbose, divergence, processing_function_threads, options);
    }

    py::dict out;
    out["iterations_performed"] = res.iterations;
    out["retval"] = res.retval;
    out["stop_code"] = res.stop_code;
    out["converged"] = (res.retval == 1);
    out["diverged"] = (res.retval == -3);
    out["peak_residual"] = res.peak_residual;
    out["model_flux"] = res.model_flux;
    out["switched_to_hogbom"] = res.switched_to_hogbom;
    out["psf_width"] = res.psf_width;
    py::dict timing;
    timing["setup"] = res.t_setup;
    timing["search"] = res.t_search;
    timing["fit"] = res.t_fit;
    timing["update_scale"] = res.t_update_scale;
    timing["update_point"] = res.t_update_point;
    timing["bookkeeping"] = res.t_bookkeeping;
    timing["n_scale_components"] = res.n_scale_components;
    timing["n_point_components"] = res.n_point_components;
    timing["n_fits"] = res.n_fits;
    timing["n_fit_evaluations"] = res.n_fit_evaluations;
    timing["residual_components"] = res.t_residual_components;
    timing["n_residual_components"] = res.n_residual_components;
    timing["n_residual_fit_evaluations"] = res.n_residual_fit_evaluations;
    timing["significance"] = res.t_significance;
    timing["n_significance_components"] = res.n_significance_components;
    timing["n_hogbom_runs"] = res.n_hogbom_runs;
    timing["n_switch_no_change"] = res.n_switch_no_change;
    timing["n_switch_point_scales"] = res.n_switch_point_scales;
    timing["n_switch_fused"] = res.n_switch_fused;
    out["timing"] = timing;
    if (options.record_iteration_history)
        for (const auto& [name, record] : kIterationHistoryRecords) out[name] = history_array(res.*record);
    if (options.record_components) {
        const py::ssize_t n = static_cast<py::ssize_t>(res.components.size() / 4);
        py::array_t<double> components({n, static_cast<py::ssize_t>(4)});
        if (n) std::memcpy(components.mutable_data(), res.components.data(), res.components.size() * sizeof(double));
        out["components"] = components;
        const py::ssize_t m = static_cast<py::ssize_t>(res.residual_fits.size() / 6);
        py::array_t<double> fits({m, static_cast<py::ssize_t>(6)});
        if (m) std::memcpy(fits.mutable_data(), res.residual_fits.data(), res.residual_fits.size() * sizeof(double));
        out["residual_fits"] = fits;
    }
    if (options.asp_scale_significance) out["scale_noise"] = res.scale_noise;
    return out;
}

static py::dict clean_dispatch(py::array residual, py::array psf, py::array model,
                               py::array mask, double gain, double threshold_per_cycle,
                               int max_iter_per_cycle_updated, double asp_fused_threshold,
                               double asp_psf_width, int asp_largest_scale,
                               int asp_stop_point_mode, int asp_scale_normalization_method,
                               bool verbose, int max_iter_divergence,
                               double divergence_rms_factor,
                               double divergence_peak_factor,
                               int processing_function_threads, bool asp_stop_after_hogbom_run,
                               bool asp_scale_significance, double asp_significance,
                               bool record_components, bool asp_residual_components,
                               double asp_residual_component_noise_floor,
                               double asp_residual_component_min_fraction,
                               double asp_residual_component_max_epsilon_fraction,
                               double asp_residual_component_switch_factor,
                               bool asp_residual_component_floor_at_threshold,
                               bool asp_residual_component_positive_only,
                               double asp_significance_gain, double asp_no_change_tolerance,
                               bool record_iteration_history, double asp_min_mask_coverage) {
    aspclean::AspOptions options;
    options.asp_scale_significance = asp_scale_significance;
    options.asp_significance = asp_significance;
    options.record_components = record_components;
    options.asp_residual_components = asp_residual_components;
    options.asp_residual_component_noise_floor = asp_residual_component_noise_floor;
    options.asp_residual_component_min_fraction = asp_residual_component_min_fraction;
    options.asp_residual_component_max_epsilon_fraction = asp_residual_component_max_epsilon_fraction;
    options.asp_residual_component_switch_factor = asp_residual_component_switch_factor;
    options.asp_residual_component_floor_at_threshold = asp_residual_component_floor_at_threshold;
    options.asp_residual_component_positive_only = asp_residual_component_positive_only;
    options.asp_significance_gain = asp_significance_gain;
    options.asp_no_change_tolerance = asp_no_change_tolerance;
    options.record_iteration_history = record_iteration_history;
    options.asp_min_mask_coverage = asp_min_mask_coverage;
    // The call's arguments by name, for the reference when the call declines.
    const auto arguments = [&] {
        py::dict a;
        a["residual"] = residual;
        a["psf"] = psf;
        a["model"] = model;
        a["mask"] = mask;
        a["gain"] = gain;
        a["threshold_per_cycle"] = threshold_per_cycle;
        a["max_iter_per_cycle_updated"] = max_iter_per_cycle_updated;
        a["asp_fused_threshold"] = asp_fused_threshold;
        a["asp_psf_width"] = asp_psf_width;
        a["asp_largest_scale"] = asp_largest_scale;
        a["asp_stop_point_mode"] = asp_stop_point_mode;
        a["asp_scale_normalization_method"] = asp_scale_normalization_method;
        a["verbose"] = verbose;
        a["max_iter_divergence"] = max_iter_divergence;
        a["divergence_rms_factor"] = divergence_rms_factor;
        a["divergence_peak_factor"] = divergence_peak_factor;
        a["processing_function_threads"] = processing_function_threads;
        a["asp_stop_after_hogbom_run"] = asp_stop_after_hogbom_run;
        a["record_components"] = record_components;
        add_options(a, options);
        return a;
    };
    if (residual.ndim() != 2)
        throw std::runtime_error("residual must be a 2D array [ny, nx]");
    auto dt = residual.dtype();
    if (dt.equal(py::dtype::of<float>()))
        return plane_impl<float>(residual, psf, model, mask, gain, threshold_per_cycle,
                                 max_iter_per_cycle_updated, asp_fused_threshold, asp_psf_width,
                                 asp_largest_scale, asp_stop_point_mode,
                                 asp_scale_normalization_method, verbose, max_iter_divergence,
                                 divergence_rms_factor, divergence_peak_factor,
                                 processing_function_threads, asp_stop_after_hogbom_run, options,
                                 arguments);
    if (dt.equal(py::dtype::of<double>()))
        return plane_impl<double>(residual, psf, model, mask, gain, threshold_per_cycle,
                                  max_iter_per_cycle_updated, asp_fused_threshold, asp_psf_width,
                                  asp_largest_scale, asp_stop_point_mode,
                                  asp_scale_normalization_method, verbose, max_iter_divergence,
                                  divergence_rms_factor, divergence_peak_factor,
                                  processing_function_threads, asp_stop_after_hogbom_run, options,
                                  arguments);
    throw std::runtime_error("residual must be float32 or float64");
}

template <typename T, typename Arguments>
static py::dict cube_impl(py::array residual, py::array psf, py::array model,
                          py::array mask, double gain, py::array threshold_per_cycle,
                          py::array max_iter_per_cycle_updated, double asp_fused_threshold,
                          double asp_psf_width, int asp_largest_scale, int asp_stop_point_mode,
                          int asp_scale_normalization_method,
                          int processing_function_threads, int max_iter_divergence,
                          double divergence_rms_factor, double divergence_peak_factor,
                          bool asp_stop_after_hogbom_run, const aspclean::AspOptions& options,
                          const Arguments& arguments) {
    const int nt = static_cast<int>(residual.shape(0));
    const int nf = static_cast<int>(residual.shape(1));
    const int np_img = static_cast<int>(residual.shape(2));
    const int ny = static_cast<int>(residual.shape(3));
    const int nx = static_cast<int>(residual.shape(4));
    const std::vector<py::ssize_t> shp = {nt, nf, np_img, ny, nx};

    py::buffer_info ri = check_array<T>(residual, "residual", 5, shp, true);
    py::buffer_info mi = check_array<T>(model, "model", 5, shp, true);

    if (!psf.dtype().equal(py::dtype::of<T>()))
        throw std::runtime_error("psf has wrong dtype");
    if (psf.ndim() != 5)
        throw std::runtime_error("psf must be a 5D array");
    if (psf.shape(0) != nt || psf.shape(1) != nf || psf.shape(3) != ny ||
        psf.shape(4) != nx)
        throw std::runtime_error("psf must match residual on (t, f, y, x)");
    const int np_psf = static_cast<int>(psf.shape(2));
    if (np_psf != np_img && np_psf != 1)
        throw std::runtime_error(
            "psf polarization axis must equal residual's or be 1 (broadcast)");
    const std::vector<py::ssize_t> pshp = {nt, nf, np_psf, ny, nx};
    py::buffer_info pi = check_array<T>(psf, "psf", 5, pshp, false);

    py::buffer_info ki;
    if (mask.size() > 0) ki = check_array<T>(mask, "mask", 5, shp, false);

    // Per-plane iteration control: threshold_per_cycle (float64) and
    // max_iter_per_cycle_updated (int32) are (nt, nf, np_img) arrays so every
    // (time, frequency, polarization) plane is cleaned with its own threshold
    // and iteration limit.
    const std::vector<py::ssize_t> cshp = {nt, nf, np_img};
    py::buffer_info thr_info =
        check_array<double>(threshold_per_cycle, "threshold_per_cycle", 3, cshp, false);
    py::buffer_info nit_info =
        check_array<int>(max_iter_per_cycle_updated, "max_iter_per_cycle_updated", 3, cshp, false);
    // No mask: a null pointer (ki holds none).
    aspclean_fast::check_controls(asp_psf_width, asp_largest_scale, asp_stop_point_mode,
                                  asp_scale_normalization_method, options.asp_min_mask_coverage);
    if (entangled(ri, mi)) return run_reference("clean_cube", arguments());
    // The planes that need the reference (needs_reference of each plane).
    const int nplanes = nt * nf * np_img;
    const std::size_t plane = static_cast<std::size_t>(ny) * nx;
    std::vector<unsigned char> declined(static_cast<std::size_t>(std::max(nplanes, 0)), 0);
    int ndeclined = 0;
    {
        py::gil_scoped_release release;
        ndeclined = aspclean_fast::planes_needing_reference<T>(items<T>(ri.ptr), items<T>(mi.ptr), items<T>(pi.ptr),
                                                                items<T>(ki.ptr), nt, nf, np_img, np_psf, plane,
                                                                processing_function_threads, declined.data());
    }
    // The reference runs the whole cube when all its planes need it, or when
    // some do and the PSF or the mask overlaps the residual or the model (the
    // planes of the two kernels would then read each other's updates).
    const bool apart = !overlap(pi, ri) && !overlap(pi, mi) && !overlap(ki, ri) && !overlap(ki, mi);
    if (ndeclined > 0 && (ndeclined == nplanes || !apart)) return run_reference("clean_cube", arguments());
    // A model that is the residual itself shares its working buffer.
    const bool shared = mi.ptr == ri.ptr;
    const Aligned<T> rd(ri, true);
    const Aligned<T> md(shared ? nullptr : mi.ptr, shared ? 0 : static_cast<std::size_t>(mi.size), true);
    T* const modelp = shared ? rd.get() : md.get();
    const Aligned<double> thr(thr_info, false);
    const Aligned<int> nit(nit_info, false);

    // A plane that needs the reference: the reference's clean_cube on that
    // plane alone, a 1 x 1 x 1 cube of views of the working buffers (and of
    // the caller's PSF and mask), with the call's options and its own
    // threshold and iteration limit; called by the cube's workers.
    const py::object reference_cube =
        ndeclined > 0 ? py::module_::import(kReference).attr("clean_cube") : py::object();
    aspclean_fast::ReferencePlanes reference;
    if (ndeclined > 0) {
        reference.declined = declined.data();
        reference.run = [&](int p, int threads) {
            py::gil_scoped_acquire gil;
            const int tt = p / (nf * np_img), nn = (p / np_img) % nf, pp = p % np_img;
            const std::size_t off = static_cast<std::size_t>(p) * plane * sizeof(T);
            const std::size_t psf_off =
                ((static_cast<std::size_t>(tt) * nf + nn) * np_psf + (np_psf == 1 ? 0 : pp)) * plane * sizeof(T);
            const std::vector<py::ssize_t> one = {1, 1, 1, ny, nx};
            py::dict a = arguments();
            a["residual"] = py::array(residual.dtype(), one, reinterpret_cast<unsigned char*>(rd.get()) + off,
                                      residual);
            a["model"] = py::array(model.dtype(), one, reinterpret_cast<unsigned char*>(modelp) + off, model);
            a["psf"] = py::array(psf.dtype(), one, static_cast<const unsigned char*>(pi.ptr) + psf_off, psf);
            if (ki.ptr != nullptr)
                a["mask"] = py::array(mask.dtype(), one, static_cast<const unsigned char*>(ki.ptr) + off, mask);
            py::array_t<double> threshold(std::vector<py::ssize_t>{1, 1, 1});
            py::array_t<int> limit(std::vector<py::ssize_t>{1, 1, 1});
            *threshold.mutable_data() = thr.get()[p];
            *limit.mutable_data() = nit.get()[p];
            a["threshold_per_cycle"] = threshold;
            a["max_iter_per_cycle_updated"] = limit;
            a["processing_function_threads"] = threads;
            return reference_plane(reference_cube(**a).cast<py::dict>(), options.record_iteration_history);
        };
    }

    std::vector<aspclean::AspResult> results(nplanes);
    deconvolvers::DivergenceControl<double> divergence;
    divergence.max_iter_divergence = max_iter_divergence;
    divergence.rms_factor = divergence_rms_factor;
    divergence.peak_factor = divergence_peak_factor;
    {
        py::gil_scoped_release release;
        aspclean_fast::aspclean_cube<T>(
            rd.get(), modelp, read_only<T>(pi.ptr, ri.ptr, rd.get(), mi.ptr, modelp),
            read_only<T>(ki.ptr, ri.ptr, rd.get(), mi.ptr, modelp), nt, nf, np_img, np_psf, nx,
            ny, gain, thr.get(), nit.get(), asp_fused_threshold, asp_psf_width, asp_largest_scale,
            asp_stop_point_mode, asp_scale_normalization_method, asp_stop_after_hogbom_run,
            processing_function_threads, divergence, results.data(), options, reference);
    }

    py::array_t<int> iters({nt, nf, np_img});
    py::array_t<int> retval({nt, nf, np_img});
    py::array_t<int> stop_code({nt, nf, np_img});
    py::array_t<bool> converged({nt, nf, np_img});
    py::array_t<bool> diverged({nt, nf, np_img});
    py::array_t<double> peak({nt, nf, np_img});
    py::array_t<double> flux({nt, nf, np_img});
    int* ip = iters.mutable_data();
    int* rp = retval.mutable_data();
    int* sp = stop_code.mutable_data();
    bool* cp = converged.mutable_data();
    bool* dp = diverged.mutable_data();
    double* pp = peak.mutable_data();
    double* fp = flux.mutable_data();
    for (int i = 0; i < nplanes; ++i) {
        ip[i] = results[i].iterations;
        rp[i] = results[i].retval;
        sp[i] = results[i].stop_code;
        cp[i] = (results[i].retval == 1);
        dp[i] = (results[i].retval == -3);
        pp[i] = results[i].peak_residual;
        fp[i] = results[i].model_flux;
    }

    py::dict out;
    out["iterations_performed"] = iters;
    out["retval"] = retval;
    out["stop_code"] = stop_code;
    out["converged"] = converged;
    out["diverged"] = diverged;
    out["peak_residual"] = peak;
    out["model_flux"] = flux;
    for (const auto& [name, member] : kCubeCounts) {
        py::array_t<int> a({nt, nf, np_img});
        int* ap = a.mutable_data();
        for (int i = 0; i < nplanes; ++i) ap[i] = results[i].*member;
        out[name] = a;
    }
    // The iteration history: nested lists [t][f][p] of 1-D arrays, one value
    // per component of the plane's model update.
    if (options.record_iteration_history) {
        for (const auto& [name, record] : kIterationHistoryRecords) {
            py::list per_time;
            for (int tt = 0, i = 0; tt < nt; ++tt) {
                py::list per_frequency;
                for (int ff = 0; ff < nf; ++ff) {
                    py::list per_polarization;
                    for (int pp = 0; pp < np_img; ++pp, ++i)
                        per_polarization.append(history_array(results[i].*record));
                    per_frequency.append(per_polarization);
                }
                per_time.append(per_frequency);
            }
            out[name] = per_time;
        }
    }
    return out;
}

static py::dict clean_cube_dispatch(py::array residual, py::array psf,
                                    py::array model, py::array mask, double gain,
                                    py::array threshold_per_cycle, py::array max_iter_per_cycle_updated,
                                    double asp_fused_threshold, double asp_psf_width,
                                    int asp_largest_scale, int asp_stop_point_mode,
                                    int asp_scale_normalization_method,
                                    int processing_function_threads,
                                    int max_iter_divergence, double divergence_rms_factor,
                                    double divergence_peak_factor, bool asp_stop_after_hogbom_run,
                                    bool asp_scale_significance, double asp_significance,
                                    bool asp_residual_components,
                                    double asp_residual_component_noise_floor,
                                    double asp_residual_component_min_fraction,
                                    double asp_residual_component_max_epsilon_fraction,
                                    double asp_residual_component_switch_factor,
                                    bool asp_residual_component_floor_at_threshold,
                                    bool asp_residual_component_positive_only,
                                    double asp_significance_gain, double asp_no_change_tolerance,
                                    bool record_iteration_history, double asp_min_mask_coverage) {
    aspclean::AspOptions options;
    options.asp_scale_significance = asp_scale_significance;
    options.asp_significance = asp_significance;
    options.asp_residual_components = asp_residual_components;
    options.asp_residual_component_noise_floor = asp_residual_component_noise_floor;
    options.asp_residual_component_min_fraction = asp_residual_component_min_fraction;
    options.asp_residual_component_max_epsilon_fraction = asp_residual_component_max_epsilon_fraction;
    options.asp_residual_component_switch_factor = asp_residual_component_switch_factor;
    options.asp_residual_component_floor_at_threshold = asp_residual_component_floor_at_threshold;
    options.asp_residual_component_positive_only = asp_residual_component_positive_only;
    options.asp_significance_gain = asp_significance_gain;
    options.asp_no_change_tolerance = asp_no_change_tolerance;
    options.record_iteration_history = record_iteration_history;
    options.asp_min_mask_coverage = asp_min_mask_coverage;
    // The call's arguments by name, for the reference when the call declines.
    const auto arguments = [&] {
        py::dict a;
        a["residual"] = residual;
        a["psf"] = psf;
        a["model"] = model;
        a["mask"] = mask;
        a["gain"] = gain;
        a["threshold_per_cycle"] = threshold_per_cycle;
        a["max_iter_per_cycle_updated"] = max_iter_per_cycle_updated;
        a["asp_fused_threshold"] = asp_fused_threshold;
        a["asp_psf_width"] = asp_psf_width;
        a["asp_largest_scale"] = asp_largest_scale;
        a["asp_stop_point_mode"] = asp_stop_point_mode;
        a["asp_scale_normalization_method"] = asp_scale_normalization_method;
        a["processing_function_threads"] = processing_function_threads;
        a["max_iter_divergence"] = max_iter_divergence;
        a["divergence_rms_factor"] = divergence_rms_factor;
        a["divergence_peak_factor"] = divergence_peak_factor;
        a["asp_stop_after_hogbom_run"] = asp_stop_after_hogbom_run;
        add_options(a, options);
        return a;
    };
    if (residual.ndim() != 5)
        throw std::runtime_error(
            "residual must be a 5D array [time, frequency, polarization, y, x]");
    auto dt = residual.dtype();
    if (dt.equal(py::dtype::of<float>()))
        return cube_impl<float>(residual, psf, model, mask, gain, threshold_per_cycle,
                                max_iter_per_cycle_updated, asp_fused_threshold, asp_psf_width,
                                asp_largest_scale, asp_stop_point_mode,
                                asp_scale_normalization_method, processing_function_threads,
                                max_iter_divergence, divergence_rms_factor,
                                divergence_peak_factor, asp_stop_after_hogbom_run, options, arguments);
    if (dt.equal(py::dtype::of<double>()))
        return cube_impl<double>(residual, psf, model, mask, gain, threshold_per_cycle,
                                 max_iter_per_cycle_updated, asp_fused_threshold, asp_psf_width,
                                 asp_largest_scale, asp_stop_point_mode,
                                 asp_scale_normalization_method, processing_function_threads,
                                 max_iter_divergence, divergence_rms_factor,
                                 divergence_peak_factor, asp_stop_after_hogbom_run, options, arguments);
    throw std::runtime_error("residual must be float32 or float64");
}

// Lane U1, tests only: the private entries of the fast module (defined in its own branch of the module below; never
// kernel-switch entries). _with_force runs `entry` with the test knobs (the dict form of asp=gpu's _force) and returns
// its result with the call's counts; _pass_check runs the box pass beside the reference's serial lines.
namespace certified_entries {

inline aspclean_fast::CertifiedForce parse_force(const py::dict& force) {
    aspclean_fast::CertifiedForce f;
    const std::string takes = " (asp=fast takes radius_scale, replay_at and snapshot_fails)";
    for (const auto& item : force) {
        if (!py::isinstance<py::str>(item.first))
            throw py::value_error("_force: keys are knob names" + takes + ", not " +
                                  py::repr(item.first).cast<std::string>());
        const std::string key = item.first.cast<std::string>();
        const py::handle v = item.second;
        const std::string value = py::repr(v).cast<std::string>();
        // A value outside the C++ type's range (an int beyond a double's or beyond 64 bits) fails pybind11's cast
        // (py::cast_error, a RuntimeError): it is refused as any other value, with a ValueError naming the key.
        if (key == "radius_scale") {
            bool number =
                !py::isinstance<py::bool_>(v) && (py::isinstance<py::float_>(v) || py::isinstance<py::int_>(v));
            double x = 0.0;
            if (number) {
                try {
                    x = v.cast<double>();
                } catch (const py::cast_error&) {
                    number = false;
                }
            }
            if (!number || !std::isfinite(x) || !(x >= 1.0))
                throw py::value_error("_force: radius_scale=" + value + ": expected a finite number >= 1");
            f.radius_scale = x;
        } else if (key == "replay_at") {
            const bool integer = !py::isinstance<py::bool_>(v) && py::isinstance<py::int_>(v);
            long long k = -1;
            if (integer) {
                try {
                    k = v.cast<long long>();
                } catch (const py::cast_error&) {
                    k = -1;
                }
            }
            if (k < 0)
                throw py::value_error("_force: replay_at=" + value + ": expected an int >= 0 and < 2**63 (0: off)");
            f.replay_at = k;
        } else if (key == "snapshot_fails") {
            if (!py::isinstance<py::bool_>(v))
                throw py::value_error("_force: snapshot_fails=" + value + ": expected True or False");
            f.snapshot_fails = v.cast<bool>();
        } else if (key == "nonfinite_at" || key == "fail_at" || key == "poison") {
            throw py::value_error("_force: " + key + " is a device knob of asp=gpu" + takes);
        } else {
            throw py::value_error("_force: unknown knob '" + key + "'" + takes);
        }
    }
    return f;
}

inline py::tuple with_force(const py::module_& m, const py::dict& force, const std::string& entry,
                            const py::args& args, const py::kwargs& kwargs) {
    if (entry != "clean" && entry != "clean_cube")
        throw py::value_error("_with_force: entry '" + entry + "': expected 'clean' or 'clean_cube'");
    aspclean_fast::CertifiedCall call;
    call.force = parse_force(force);
    py::object result;
    {
        const aspclean_fast::CertifiedCallScope scope(&call);
        result = m.attr(entry.c_str())(*args, **kwargs);
    }
    const aspclean_fast::CertifiedStats& s = call.stats;
    py::dict stats;
    stats["planes"] = s.planes.load();
    stats["certified_planes"] = s.certified_planes.load();
    stats["snapshots"] = s.snapshots.load();
    stats["box_passes"] = s.box_passes.load();
    stats["cached_searches"] = s.cached_searches.load();
    stats["restores"] = s.restores.load();
    stats["inexact_decisions"] = s.inexact_decisions.load();
    stats["resolved"] = s.resolved.load();
    stats["resolve_restores"] = s.resolve_restores.load();
    stats["replays"] = s.replays.load();
    return py::make_tuple(result, stats);
}

template <typename T>
inline py::dict pass_check_t(const py::array& residual, const py::array& mask0, const std::array<int, 4>& box,
                             const std::array<int, 4>& bbox, int threads, bool byte_mask) {
    const int ny = static_cast<int>(residual.shape(0)), nx = static_cast<int>(residual.shape(1));
    if (!mask0.dtype().equal(py::dtype::of<double>()) || mask0.ndim() != 2 || mask0.shape(0) != ny ||
        mask0.shape(1) != nx || !(mask0.flags() & py::array::c_style))
        throw py::value_error("_pass_check: mask0 must be a C-contiguous float64 array of the residual's shape");
    const bool empty = box[0] == nx && box[1] == ny && box[2] == -1 && box[3] == -1;
    const bool inBbox =
        0 <= bbox[0] && bbox[0] <= bbox[2] && bbox[2] < nx && 0 <= bbox[1] && bbox[1] <= bbox[3] && bbox[3] < ny;
    const bool inside = bbox[0] <= box[0] && box[0] <= box[2] && box[2] <= bbox[2] && bbox[1] <= box[1] &&
                        box[1] <= box[3] && box[3] <= bbox[3];
    if (!inBbox || !(empty || inside))
        throw py::value_error("_pass_check: bbox must lie in the plane and box in bbox (or be {nx, ny, -1, -1})");
    const aspclean_fast::PassCheck c =
        aspclean_fast::pass_check<T>(static_cast<const T*>(residual.data()), static_cast<const double*>(mask0.data()),
                                     nx, ny, box.data(), bbox.data(), threads, byte_mask);
    py::dict d;
    d["peak"] = c.peak;
    d["peak_signed"] = c.peak_signed;
    d["search"] = py::make_tuple(c.search, c.search_i, c.search_j);
    d["sum"] = c.sum;
    d["radius"] = c.radius;
    d["terms"] = c.terms;
    d["serial_peak"] = c.serial_peak;
    d["serial_peak_signed"] = c.serial_peak_signed;
    d["serial_sum"] = c.serial_sum;
    d["serial_bbox_sum"] = c.serial_bbox_sum;
    d["serial_search"] = py::make_tuple(c.serial_search, c.serial_search_i, c.serial_search_j);
    return d;
}

inline py::dict pass_check(const py::array& residual, const py::array& mask0, const std::array<int, 4>& box,
                           const std::array<int, 4>& bbox, int threads, bool byte_mask) {
    if (residual.ndim() != 2 || !(residual.flags() & py::array::c_style))
        throw py::value_error("_pass_check: residual must be a C-contiguous 2-D array");
    if (residual.dtype().equal(py::dtype::of<float>()))
        return pass_check_t<float>(residual, mask0, box, bbox, threads, byte_mask);
    if (residual.dtype().equal(py::dtype::of<double>()))
        return pass_check_t<double>(residual, mask0, box, bbox, threads, byte_mask);
    throw py::value_error("_pass_check: residual must be float32 or float64");
}

}  // namespace certified_entries

#if ASP_DEVICE
PYBIND11_MODULE(_aspclean_dev_ext, m) {
    m.doc() =
        "The host side of asp=gpu (astroviper._kernels.gpu.aspclean): the fast "
        "Asp model update compiled with its device sites (ASP_DEVICE). With no "
        "device attached, clean and clean_cube are those of the fast module, "
        "bit for bit.";
#else
PYBIND11_MODULE(_aspclean_fast_ext, m) {
    m.doc() =
        "Fast Asp model update: clean and clean_cube of the reference "
        "(deconvolvers.aspclean), with its arguments and results, bit for bit.";
    // Lane U1, tests only: private entries of this module (asp_clean_fast.hpp's CertifiedCall, PassCheck).
    // params: _force joins fast.aspclean.bind(entry, *, isa="best", _force=None) at the conversion (WAVE2 §1.5 #1),
    // which then returns a wrapper of _with_force (the result only); _with_force stays a private attribute of this
    // module (the tests' counts), never an impl() entry (WAVE2 §2.0).
    m.def(
        "_with_force",
        [m](const py::dict& force, const std::string& entry, const py::args& args, const py::kwargs& kwargs) {
            return certified_entries::with_force(m, force, entry, args, kwargs);
        },
        "Tests (lane U1): run clean or clean_cube (entry) with the test knobs force, a dict of radius_scale (a "
        "number >= 1 that multiplies every box pass's radius), replay_at (the k-th divergence decision on a "
        "box pass's sum replays the plane; 0 off) and snapshot_fails (True: every replay snapshot's allocation "
        "fails); returns (the entry's result, the call's counts).",
        py::arg("force"), py::arg("entry"));
    // params: _pass_check stays a private attribute of this module at the conversion (never an impl() entry or a
    // bind keyword; WAVE2 §2.0).
    m.def("_pass_check", &certified_entries::pass_check,
          "Tests (lane U1): the box pass on residual with the scale-0 mask mask0 over box {i0, j0, i1, j1} (or "
          "{nx, ny, -1, -1}) at threads, beside the reference's serial lines over bbox; a dict of both. byte_mask: the "
          "box pass reads mask0 as bytes (U1.2; mask0 must hold only 1.0 and +0.0 in the box).",
          py::arg("residual"), py::arg("mask0"), py::arg("box"), py::arg("bbox"), py::arg("threads") = 1,
          py::arg("byte_mask") = false);
#endif
    // Every fast module reads ASTROVIPER_KERNELS_ISA at its import (an unknown
    // value fails it); this one has the baseline routines only.
    static_cast<void>(astroviper::fast::select_isa());
    m.attr("ISA") = "generic";

    m.def("clean", &clean_dispatch,
          "Run the Asp model update on a single 2D plane in place. `residual` and "
          "`model` (float32 or float64, C-contiguous, writeable) are modified: "
          "the residual replaces the dirty image and Asp/Hogbom components are "
          "accumulated into the model. `psf` and optional `mask` share the dtype "
          "and shape. asp_psf_width = -1 estimates the PSF width internally. The "
          "model update also stops as diverged (retval -3, diverged) on the "
          "divergence test shared with the other deconvolvers: the RMS of the "
          "masked residual above divergence_rms_factor x its lowest value for "
          "max_iter_divergence consecutive iterations, its peak above "
          "divergence_peak_factor x its starting peak, or a peak that is not "
          "finite (max_iter_divergence < 0 disables the first two tests). "
          "stop_code reports why the model update ended, as the other "
          "deconvolvers do: 0 did not run, 1 spent max_iter_per_cycle_updated, "
          "2 reached threshold_per_cycle, 4 diverged, 5 a test of Asp itself "
          "(optimum strength, end of a Hogbom run, stop point mode). "
          "processing_function_threads is the number of threads of every "
          "2-D transform. asp_stop_after_hogbom_run ends the model update after a "
          "Hogbom run unless the RMS of the residual has fallen, by less than "
          "a factor 1.5, since its start (CASA and LibRA); off, the model "
          "update goes on to its threshold or iteration limit. Options beyond "
          "CASA and LibRA (all off by default here but asp_min_mask_coverage, "
          "see AspOptions in asp_clean.hpp): asp_min_mask_coverage is the least "
          "share of the flux of a Gaussian component on the mask, in [0, 1). "
          "asp_residual_components cleans first with components "
          "shaped by the residual (Ma, Zhang & Zhang 2026), C = R tanh((sR - "
          "T) / eps) on the mask pixels with sR >= T, T = max(frac |R_peak|, "
          "asp_residual_component_noise_floor x noise, and the threshold with "
          "asp_residual_component_floor_at_threshold), (frac, eps) fitted within "
          "[asp_residual_component_min_fraction, 0.99] x [1e-3, "
          "asp_residual_component_max_epsilon_fraction] by least squares of the "
          "masked residual, down to asp_residual_component_switch_factor x "
          "threshold_per_cycle; then the Asp iterations. asp_scale_significance "
          "measures the noise of the residual smoothed with each initial scale "
          "and, with the peak below "
          "threshold_per_cycle, goes on cleaning the most significant smoothed "
          "residual while its significance reaches that of the threshold at "
          "scale 0 (or asp_significance, when > 0), with the gain "
          "asp_significance_gain (when > 0); scale_noise is returned. "
          "record_components returns the Asp components (i, j, scale, flux) "
          "and the residual-shaped fits (peak, frac, eps_frac, 0, 0, "
          "objective).",
          py::arg("residual"), py::arg("psf"), py::arg("model"),
          py::arg("mask") = py::array(), py::arg("gain") = 0.1,
          py::arg("threshold_per_cycle") = 0.0, py::arg("max_iter_per_cycle_updated") = 100,
          py::arg("asp_fused_threshold") = 0.0, py::arg("asp_psf_width") = -1.0,
          py::arg("asp_largest_scale") = -1, py::arg("asp_stop_point_mode") = -1,
          py::arg("asp_scale_normalization_method") = 1, py::arg("verbose") = false,
          py::arg("max_iter_divergence") = -1, py::arg("divergence_rms_factor") = 1.0,
          py::arg("divergence_peak_factor") = 1.0, py::arg("processing_function_threads") = 1,
          py::arg("asp_stop_after_hogbom_run") = false, py::arg("asp_scale_significance") = false,
          py::arg("asp_significance") = 0.0, py::arg("record_components") = false,
          py::arg("asp_residual_components") = false,
          py::arg("asp_residual_component_noise_floor") = 2.0,
          py::arg("asp_residual_component_min_fraction") = 0.3,
          py::arg("asp_residual_component_max_epsilon_fraction") = 10.0,
          py::arg("asp_residual_component_switch_factor") = 1.0,
          py::arg("asp_residual_component_floor_at_threshold") = true,
          py::arg("asp_residual_component_positive_only") = false,
          py::arg("asp_significance_gain") = 0.0, py::arg("asp_no_change_tolerance") = 0.0,
          py::arg("record_iteration_history") = false,
          py::arg("asp_min_mask_coverage") = 0.995);

    m.def("clean_cube", &clean_cube_dispatch,
          "Run the Asp model update independently on every (time, frequency, "
          "polarization) plane of a 5D cube in place, across processing_function_threads worker "
          "threads. The PSF cube may be single-polarization (broadcast). "
          "Iteration control is independent per plane: threshold_per_cycle "
          "(float64) and max_iter_per_cycle_updated (int32) are (nt, nf, np) "
          "arrays giving each plane its own threshold and iteration limit; the "
          "divergence test, asp_stop_after_hogbom_run and the options beyond "
          "CASA (asp_residual_components, asp_scale_significance, ...) are those of "
          "clean. "
          "Returns per-plane arrays of shape (nt, nf, np), stop_code among "
          "them.",
          py::arg("residual"), py::arg("psf"), py::arg("model"),
          py::arg("mask") = py::array(), py::arg("gain") = 0.1,
          py::arg("threshold_per_cycle") = py::array(), py::arg("max_iter_per_cycle_updated") = py::array(),
          py::arg("asp_fused_threshold") = 0.0, py::arg("asp_psf_width") = -1.0,
          py::arg("asp_largest_scale") = -1, py::arg("asp_stop_point_mode") = -1,
          py::arg("asp_scale_normalization_method") = 1, py::arg("processing_function_threads") = 1,
          py::arg("max_iter_divergence") = -1, py::arg("divergence_rms_factor") = 1.0,
          py::arg("divergence_peak_factor") = 1.0, py::arg("asp_stop_after_hogbom_run") = false,
          py::arg("asp_scale_significance") = false, py::arg("asp_significance") = 0.0,
          py::arg("asp_residual_components") = false,
          py::arg("asp_residual_component_noise_floor") = 2.0,
          py::arg("asp_residual_component_min_fraction") = 0.3,
          py::arg("asp_residual_component_max_epsilon_fraction") = 10.0,
          py::arg("asp_residual_component_switch_factor") = 1.0,
          py::arg("asp_residual_component_floor_at_threshold") = true,
          py::arg("asp_residual_component_positive_only") = false,
          py::arg("asp_significance_gain") = 0.0, py::arg("asp_no_change_tolerance") = 0.0,
          py::arg("record_iteration_history") = false,
          py::arg("asp_min_mask_coverage") = 0.995);
#if ASP_DEVICE

    m.def("_stop_test_trace", &stop_trace::trace,
          "Tests: aspdev::CertifiedStopTest on (peaks, values, radii) and "
          "deconvolvers::PlaneStopTest<double> on (peaks, exact), with the "
          "control (max_iter_divergence, rms_factor, peak_factor); a dict of "
          "the return codes (-1: Uncertain, -2: not called after it) and the "
          "states after each call.",
          py::arg("peaks"), py::arg("values"), py::arg("radii"), py::arg("exact"),
          py::arg("max_iter_divergence"), py::arg("rms_factor"), py::arg("peak_factor"));
    m.def("_parse_test_knobs", &stop_trace::parse_knobs,
          "Tests: the ASTROVIPER_KERNELS_TEST_ASP_<KNOB> overrides read from "
          "the dict `environ`, as the module reads them from the environment.",
          py::arg("environ"));
    m.def("_set_device", &device_check::set_device,
          "The calling thread's device table (astroviper._kernels.gpu.aspclean "
          "builds it): a dict of the CUDA context, the kernels' CUfunction "
          "handles, the floor and the slots with their streams and device "
          "buffers; None clears it. RuntimeError when the CUDA driver is not "
          "loaded, ValueError for an invalid table or test knob.",
          py::arg("table"));
    m.def("_take_device_stats", &device_check::take_device_stats,
          "The counts of the clean and clean_cube calls made with the calling "
          "thread's device table since the last take, reset: planes (that "
          "entered the device), runs (entries), iterations (device steps), "
          "snapshots, replays and replay_reasons, fp_state (calls or planes "
          "that the thread's MXCSR kept on the host), failed (a device "
          "failure) and failure (its message, \"\" without one), declined (a "
          "call ran the reference), and the seconds of uploads, steps and "
          "downloads, summed over the planes; None without a table.");
    m.def("_fp_state_default", &aspdev::fp_state_default,
          "Whether the calling thread's floating-point state is the default "
          "one (MXCSR: flush-to-zero, denormals-are-zero and the rounding bits "
          "clear), which a call needs to use the device.");
    m.def("_device_step_check", &device_check::step_check,
          "Tests: the point updates of the components at positions[s] (i, j) "
          "with the factors factors[s] on a copy of residual, on the device "
          "(a slot of the calling thread's table) and on the host (the "
          "reference's lines), with the scale-0 mask `mask` (doubles) and its "
          "box (i0, j0, i1, j1), and peakResidualMasked on bbox (default: the "
          "box); a dict of both residuals and, per step, the device's extrema, "
          "sum and radius and the values both derive from them. With reenter "
          "the plane leaves the device and enters again after each step.",
          py::arg("residual"), py::arg("psf"), py::arg("mask"), py::arg("box"), py::arg("positions"),
          py::arg("factors"), py::arg("bbox") = py::none(), py::arg("reenter") = false);
    m.def("_device_sum_check", &device_check::sum_check,
          "Tests: one device step that changes nothing (a zero PSF) on a copy "
          "of `plane` with the mask 1.0 on `box` (i0, j0, i1, j1): its sum of "
          "squares, radius and certified ends, and the box's extrema with "
          "their lowest linear indices.",
          py::arg("plane"), py::arg("box"));
    m.attr("_DEVICE_LAYOUT") = py::dict(
        py::arg("row_bytes") = aspdev::kRowBytes, py::arg("result_bytes") = aspdev::kResultBytes,
        py::arg("step_threads") = aspdev::kStepThreads, py::arg("finish_threads") = aspdev::kFinishThreads);
#endif
}
