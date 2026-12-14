// Python entries of the fast imaging-weight gridder and degridder.
//
// grid_imaging_weights(*args, **kwargs) and degrid_imaging_weights(*args,
// **kwargs) take the reference's arguments and return the path they took:
// "fast" (the outputs are written) or "declined" (nothing was written, and the
// caller runs the reference binding with the same arguments). They never
// raise for the reference's arguments: they decline every call that the
// reference binding (imaging_weighting/grid_imaging_weights_cpp/python/
// bindings.cpp, main's #460 form) would not run exactly as given with
// defined behaviour, or that the fast path cannot run, so that pybind11's
// conversions, the defaults and every error message stay the reference's.
// The rules are checked here with the GIL held, in this order, before
// anything is written:
//
// 1. binding: at most 10 (grid) or 12 (degrid) positional arguments, keyword
//    names compared in place with the reference's (no conversion that could
//    raise), none unknown or given twice, and every parameter without a
//    default given;
// 2. types the reference takes without a conversion: the density grid an
//    ndarray whose dtype equals float32 or float64 (the reference compares
//    by equality, so an equal copy of a descriptor is taken); sum_weight
//    (grid) and imaging_weight (degrid) ndarrays whose dtype equals float64;
//    the other arrays of the reference's element type, native byte order and
//    C-contiguous by NumPy's flags (pybind11's own test, check_), so not a
//    list nor another dtype, which pybind11 would convert into a copy, with
//    one exception (D-L7-11, as grid=fast's U3): a float32 data_weights
//    (data_weight), native and C-contiguous, which the reference converts into
//    a float64 copy, is read in place and each value widened exactly, the
//    values of that copy; n_uv and delta_lm as the reference's forcecast
//    casters make them;
//    processing_function_threads and truncate_uv_cells as its int and bool
//    casters take them (with conversions: pybind11 makes one pass, with
//    conversions, over the reference's single overload);
// 3. the reference binding's checks (bindings.cpp:113-178, 236-311): the
//    dimensions, C-contiguity (require_c_contiguous on the requested buffer,
//    which is NumPy's C-contiguity), element counts within int64,
//    writable outputs, extents within int, the shapes, at least one
//    polarization (grid), pol_map no longer than the data's polarizations
//    (degrid), the map values inside the grid, a delta_lm of shape (2,);
// 4. what the reference would not run to its end with defined results: a
//    NaN in briggs_factors (degrid: the reference throws on one that it reads;
//    a declined call gets the reference's outcome), every floating-point
//    exception masked on the calling thread (fp_exceptions_masked: the fast
//    path runs the reference's operations in another order across samples,
//    so a trap would stop it elsewhere), and a float32 data_weights
//    (data_weight) without a signalling NaN: the reference's float64 copy is
//    NumPy's cast, which reports widening one as an invalid operation (a
//    RuntimeWarning by default; a TypeError under np.errstate(invalid=
//    "raise") or a warnings filter "error"), so such a call is the
//    reference's. That row is checked by the drivers, whose team scans the
//    array in parallel before anything is written (weights_fast.hpp), not by
//    _accept (weights=gpu scans it with _signalling_nan);
// 5. memory: no written array (grid and sum_weight; imaging_weight) sharing
//    memory with another array argument;
// 6. resources: the drivers allocate their scratch (std::nothrow) and start
//    the threads of the call before they write anything, and decline when
//    they cannot.
//
// Every array is read (and written) by memcpy at any alignment, as the
// reference's ScalarBuffer does, so the arrays that Dask hands its workers at
// arbitrary offsets run without copies. The drivers run without the GIL, on
// processing_function_threads threads at most (<= 0: the hardware
// concurrency; at most the CPUs of the affinity mask and one thread per 2^15
// samples), which the reference accepts and ignores; the bits do not depend
// on the thread count.
//
// Private entries (for the tests and for weights=gpu):
// _weights_blocked(entry, *args, block=0, bands_per_thread=2, work_cap=True,
// fail_alloc=False, fail_thread_start=0, **kwargs) runs one call of `entry`
// through the same rules and drivers, the gridder with block length `block`
// (0: block_length's) and bands_per_thread bands per thread, the thread count
// capped by the work unless work_cap is false, with faults injected (rule 6),
// and returns (path, stats), stats["reason"] naming the rule a declined call
// breaks (None when it runs);
// _accept(entry, *args, **kwargs) applies rules 1-5 only (rule 4's
// signalling-NaN row excepted) and returns (reason, call): reason None and
// the call's arguments as the reference binding takes them when they pass,
// else the rule broken and None;
// _signalling_nan(array) is whether a C-contiguous native float32 array
// holds a signalling NaN, scanned on several threads without the GIL;
// _fold_sums(flags, first, *args, **kwargs) adds the sum_weight terms of
// samples [first, first + flags.size) of an accepted grid_imaging_weights
// call whose cells were found elsewhere (weights_fast::fold_sums), raising
// ValueError for a call that rules 1-5 do not accept or flags that do not fit
// it;
// _fp_default() is whether the calling thread's floating-point control state
// is the default one: round to nearest, no flush-to-zero, no
// denormals-are-zero.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>

#include "strict_fp.hpp"
#include "weights_fast.hpp"

namespace py = pybind11;

using weights_fast::Element;
using weights_fast::i64;

namespace {

constexpr const char* kFast = "fast";
constexpr const char* kDeclined = "declined";

// Why a call declines: the rule it breaks (a static string, so that the rules
// allocate nothing).
constexpr const char* kBinding = "rule 1: arguments";
constexpr const char* kGridType = "rule 2: grid type";
constexpr const char* kOutputType = "rule 2: output type";
constexpr const char* kArrayType = "rule 2: array type";
constexpr const char* kCast = "rule 2: n_uv or delta_lm";
constexpr const char* kScalar = "rule 2: int or bool argument";
constexpr const char* kDimensions = "rule 3: dimensions";
constexpr const char* kContiguous = "rule 3: C-contiguity";
constexpr const char* kCount = "rule 3: element count";
constexpr const char* kWritable = "rule 3: read-only output";
constexpr const char* kIntRange = "rule 3: int range";
constexpr const char* kShape = "rule 3: shapes";
constexpr const char* kMapValue = "rule 3: map values";
constexpr const char* kBriggs = "rule 4: NaN Briggs factor";
constexpr const char* kTraps = "rule 4: floating-point traps";
constexpr const char* kSignallingNan = "rule 4: signalling NaN weights";
constexpr const char* kOverlap = "rule 5: overlap";
constexpr const char* kScratch = "rule 6: scratch";
constexpr const char* kThreadStart = "rule 6: thread start";
constexpr const char* kUnjudged = "rules: not judged (an exception in the checks)";

// The parameters of the reference's entries, in order
// (bindings.cpp:358-367, 380-391); the last two of each have defaults (1 and
// False).
constexpr std::array<const char*, 10> kGridParameters = {
    "grid",     "sum_weight",   "uvw",  "frequency_coord", "chan_map", "data_weights",
    "n_uv",     "delta_lm",     "processing_function_threads", "truncate_uv_cells"};
constexpr std::array<const char*, 12> kDegridParameters = {
    "imaging_weight", "grid_imaging_weight", "briggs_factors", "uvw",
    "frequency_coord", "chan_map", "pol_map", "data_weight", "n_uv", "delta_lm",
    "processing_function_threads", "truncate_uv_cells"};
constexpr std::size_t kMaxParameters = kDegridParameters.size();

enum class Entry { grid, degrid };

// Rule 1: the arguments matched to the parameters as pybind11 matches them,
// or false where the reference's call would fail. Names are compared in
// place, so that matching allocates nothing and cannot raise (a name that
// UTF-8 cannot encode declines).
template <std::size_t N>
bool match(const py::args& args, const py::dict& kwargs, const std::array<const char*, N>& names,
           std::array<py::handle, kMaxParameters>& bound) {
    if (args.size() > N) return false;
    for (std::size_t i = 0; i < args.size(); ++i) bound[i] = args[i].ptr();
    for (const auto& [key, value] : kwargs) {
        const auto found = std::find_if(names.begin(), names.end(), [&](const char* name) {
            return PyUnicode_Check(key.ptr()) &&
                   PyUnicode_CompareWithASCIIString(key.ptr(), name) == 0;
        });
        if (found == names.end()) return false;
        py::handle& slot = bound[static_cast<std::size_t>(found - names.begin())];
        if (slot) return false;  // given by position and by name
        slot = value;
    }
    for (std::size_t i = 0; i + 2 < N; ++i) {
        if (!bound[i]) return false;
    }
    return true;
}

// NPY_ARRAY_WRITEABLE of NumPy's C API (numpy/ndarraytypes.h, stable ABI
// value); pybind11 names the C-contiguity flag (py::array::c_style) only.
constexpr int kNpyArrayWriteable = 0x0400;

// An argument the reference takes as array_t<T, c_style>, when it reads it as
// given (pybind11's own test, check_): an ndarray of element type T in native
// byte order, C-contiguous by NumPy's flags. Anything else pybind11 converts
// into a copy, or refuses.
template <typename T>
std::optional<py::array> typed(py::handle object) {
    if (!object || !py::array_t<T, py::array::c_style>::check_(object)) return std::nullopt;
    return py::reinterpret_borrow<py::array>(object);
}

// An argument the reference takes as an untyped py::array (an ndarray, any
// subclass included).
std::optional<py::array> untyped(py::handle object) {
    if (!object || !py::isinstance<py::array>(object)) return std::nullopt;
    return py::reinterpret_borrow<py::array>(object);
}

// The element type of a density grid: float32 or float64 when its dtype
// equals NumPy's (the reference's dtype().equal), else none.
std::optional<Element> grid_type(const py::array& array) {
    if (array.dtype().equal(py::dtype::of<float>())) return Element::float32;
    if (array.dtype().equal(py::dtype::of<double>())) return Element::float64;
    return std::nullopt;
}

// The reference's require_c_contiguous (bindings.cpp:18-26) on the array's
// buffer, which the reference requests the same way (py::array::request):
// every stride that of a C-ordered array of the shape. (NumPy exports a
// C-contiguous array with those strides whatever its own strides of size-1
// axes are, so this is NumPy's C-contiguity.) The request may raise
// (BufferError for a dtype without a buffer format), as the reference's.
bool exactly_c_contiguous(const py::array& array) {
    const py::buffer_info info = array.request();
    py::ssize_t stride = info.itemsize;
    for (py::ssize_t i = info.ndim - 1; i >= 0; --i) {
        const auto axis = static_cast<std::size_t>(i);
        if (info.strides[axis] != stride) return false;
        stride *= info.shape[axis];
    }
    return true;
}

// The reference's require_int64_element_count (bindings.cpp:28-40).
bool int64_element_count(const py::array& array) {
    std::int64_t total = 1;
    for (py::ssize_t i = 0; i < array.ndim(); ++i) {
        const py::ssize_t dimension = array.shape(i);
        if (dimension < 0 ||
            (dimension != 0 && total > std::numeric_limits<std::int64_t>::max() / dimension))
            return false;
        total *= static_cast<std::int64_t>(dimension);
    }
    return true;
}

// The reference's checked_int_dimension (bindings.cpp:42-47), as a predicate.
bool int_dimension(py::ssize_t dimension) {
    return dimension >= 0 && dimension <= std::numeric_limits<int>::max();
}

bool writable(const py::array& array) {
    return (array.flags() & kNpyArrayWriteable) != 0;
}

// Whether every value of a 1-D int64 map lies in [0, limit); read by memcpy
// (a map may be misaligned), as the reference's require_map_indices.
bool valid_map(const py::array& map, i64 limit) {
    const auto* bytes = static_cast<const unsigned char*>(map.data());
    for (i64 i = 0; i < map.shape(0); ++i) {
        i64 value;
        std::memcpy(&value, bytes + 8 * i, sizeof(value));
        if (value < 0 || value >= limit) return false;
    }
    return true;
}

// Whether any of the n doubles at `data` is a NaN; read by memcpy.
bool any_nan(const void* data, i64 n) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (i64 i = 0; i < n; ++i) {
        double value;
        std::memcpy(&value, bytes + 8 * i, sizeof(value));
        if (std::isnan(value)) return true;
    }
    return false;
}

// Whether every floating-point exception is masked on the calling thread, as
// NumPy and Python leave it (rule 4). x86: the six mask bits of MXCSR (the
// arithmetic is SSE2; x87 is not used). AArch64: the six trap-enable bits of
// FPCR. Any other target declines every call.
bool fp_exceptions_masked() {
#if defined(__x86_64__) || defined(_M_X64) || (defined(__i386__) && defined(__SSE2__))
    constexpr unsigned kMasks = 0x1F80u;  // IM, DM, ZM, OM, UM, PM
    return (__builtin_ia32_stmxcsr() & kMasks) == kMasks;
#elif defined(__aarch64__)
    std::uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    constexpr std::uint64_t kTrapEnables = 0x9F00u;  // IOE, DZE, OFE, UFE, IXE, IDE
    return (fpcr & kTrapEnables) == 0;
#else
    return false;
#endif
}

// Whether the calling thread rounds to nearest without flushing subnormals
// (results or operands) to zero: x86 MXCSR RC = 0, FTZ = 0, DAZ = 0; AArch64
// FPCR RMode = 0, FZ = 0, and DN, AH and FIZ clear (default NaNs and
// alternate handling would change the NaN bits; FIZ is DAZ's counterpart).
bool fp_default() {
#if defined(__x86_64__) || defined(_M_X64) || (defined(__i386__) && defined(__SSE2__))
    return (__builtin_ia32_stmxcsr() & 0xE040u) == 0;
#elif defined(__aarch64__)
    std::uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    return (fpcr & 0x03C00003u) == 0;
#else
    return false;
#endif
}

bool overlaps(const py::array& a, const py::array& b) {
    const auto* a_begin = static_cast<const char*>(a.data());
    const auto* b_begin = static_cast<const char*>(b.data());
    return a.nbytes() > 0 && b.nbytes() > 0 && a_begin < b_begin + b.nbytes() &&
           b_begin < a_begin + a.nbytes();
}

// Whether a written array shares memory with another of `arrays` (rule 5).
template <std::size_t N>
bool any_overlap(const std::array<const py::array*, N>& arrays, std::size_t written) {
    for (std::size_t o = 0; o < written; ++o) {
        for (std::size_t i = 0; i < N; ++i) {
            if (i != o && overlaps(*arrays[o], *arrays[i])) return true;
        }
    }
    return false;
}

double load_double(const py::array& array, i64 index) {
    double value;
    std::memcpy(&value, static_cast<const unsigned char*>(array.data()) + 8 * index, sizeof(value));
    return value;
}

const unsigned char* bytes(const py::array& a) {
    return static_cast<const unsigned char*>(a.data());
}

// A call as the drivers run it, the arguments as the reference binding takes
// them (for _accept), and the arrays it holds while it runs (n_uv and
// delta_lm as cast).
struct Accepted {
    Entry entry = Entry::grid;
    weights_fast::GridCall grid{};
    weights_fast::DegridCall degrid{};
    py::dict arguments;
};

// Rules 1-2 shared by the entries: n_uv, delta_lm and the two scalars (from
// parameter `at` on); nullptr when they pass.
const char* tail(const std::array<py::handle, kMaxParameters>& bound, std::size_t at,
                 py::array& n_uv, py::array& delta_lm, int& threads, bool& truncate) {
    // the casters' own conversions (a failure clears its error)
    n_uv = py::array_t<i64, py::array::c_style | py::array::forcecast>::ensure(bound[at]);
    delta_lm = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(bound[at + 1]);
    if (!n_uv || !delta_lm) return kCast;
    threads = 1;
    truncate = false;
    try {  // pybind11's int and bool casters with conversions, as for the reference
        if (bound[at + 2]) threads = py::cast<int>(bound[at + 2]);
        if (bound[at + 3]) truncate = py::cast<bool>(bound[at + 3]);
    } catch (const py::cast_error&) {
        return kScalar;
    }
    if (delta_lm.ndim() != 1 || delta_lm.shape(0) != 2) return kDimensions;
    return nullptr;
}

// The rules for grid_imaging_weights: nullptr when the fast path runs the
// call (`out` then holds it), else the reason it declines. Nothing is written.
const char* accept_grid(const py::args& args, const py::dict& kwargs, Accepted& out) {
    // 1. binding
    std::array<py::handle, kMaxParameters> bound{};
    if (!match(args, kwargs, kGridParameters, bound)) return kBinding;

    // 2. types the reference takes without a conversion
    auto grid = untyped(bound[0]);
    if (!grid) return kGridType;
    const std::optional<Element> type = grid_type(*grid);
    if (!type) return kGridType;
    auto sum_weight = untyped(bound[1]);
    if (!sum_weight || !sum_weight->dtype().equal(py::dtype::of<double>())) return kOutputType;
    const auto uvw = typed<double>(bound[2]);
    const auto frequency_coord = typed<double>(bound[3]);
    const auto chan_map = typed<i64>(bound[4]);
    // D-L7-11: a float32 data_weights (as WEIGHT data often are), which the
    // reference converts into a float64 copy, is read in place and each value
    // widened exactly as it is read, the values of that copy.
    auto data_weights = typed<double>(bound[5]);
    Element weights_type = Element::float64;
    if (!data_weights) {
        data_weights = typed<float>(bound[5]);
        weights_type = Element::float32;
    }
    if (!uvw || !frequency_coord || !chan_map || !data_weights) return kArrayType;
    py::array n_uv, delta_lm;
    int threads;
    bool truncate;
    if (const char* reason = tail(bound, 6, n_uv, delta_lm, threads, truncate)) return reason;

    // 3. the reference binding's checks, as predicates (bindings.cpp:113-178)
    if (grid->ndim() != 4 || sum_weight->ndim() != 2 || uvw->ndim() != 3 || uvw->shape(2) != 3 ||
        data_weights->ndim() != 4 || frequency_coord->ndim() != 1 || chan_map->ndim() != 1)
        return kDimensions;
    if (!exactly_c_contiguous(*grid) || !exactly_c_contiguous(*sum_weight) ||
        !exactly_c_contiguous(*uvw) || !exactly_c_contiguous(*data_weights))
        return kContiguous;
    if (!int64_element_count(*grid) || !int64_element_count(*sum_weight) ||
        !int64_element_count(*uvw) || !int64_element_count(*data_weights))
        return kCount;
    if (!writable(*grid) || !writable(*sum_weight)) return kWritable;
    for (int i = 0; i < 4; ++i) {
        if (!int_dimension(grid->shape(i))) return kIntRange;
    }
    if (!int_dimension(uvw->shape(0)) || !int_dimension(uvw->shape(1)) ||
        !int_dimension(data_weights->shape(2)) || !int_dimension(data_weights->shape(3)))
        return kIntRange;
    const i64 n_chan_g = grid->shape(0), n_pol_g = grid->shape(1);
    const i64 m_u = grid->shape(2), m_v = grid->shape(3);
    const i64 n_time = uvw->shape(0), n_baseline = uvw->shape(1);
    const i64 n_vis_chan = data_weights->shape(2), n_pol = data_weights->shape(3);
    if (frequency_coord->shape(0) != n_vis_chan || chan_map->shape(0) != n_vis_chan ||
        data_weights->shape(0) != n_time || data_weights->shape(1) != n_baseline ||
        sum_weight->shape(0) != n_chan_g || sum_weight->shape(1) != n_pol_g || n_pol == 0 ||
        n_pol_g == 0)
        return kShape;
    if (!valid_map(*chan_map, n_chan_g)) return kMapValue;

    // 4. what would not run to its end with defined results
    if (!fp_exceptions_masked()) return kTraps;

    // 5. memory: no written array shares memory with another array argument
    const std::array<const py::array*, 8> arrays = {
        &*grid, &*sum_weight, &*uvw, &*frequency_coord, &*chan_map, &*data_weights, &n_uv,
        &delta_lm};
    if (any_overlap(arrays, 2)) return kOverlap;

    // The call. (6. resources: its scratch and threads, in the driver.)
    out.entry = Entry::grid;
    weights_fast::GridCall& call = out.grid;
    call.grid = grid->mutable_data();
    call.grid_type = *type;
    call.sum_weight = sum_weight->mutable_data();
    call.uvw = bytes(*uvw);
    call.frequency_coord = bytes(*frequency_coord);
    call.chan_map = bytes(*chan_map);
    call.data_weights = bytes(*data_weights);
    call.weights_type = weights_type;
    call.n_chan_g = n_chan_g;
    call.n_pol_g = n_pol_g;
    call.m_u = m_u;
    call.m_v = m_v;
    call.n_time = n_time;
    call.n_baseline = n_baseline;
    call.n_vis_chan = n_vis_chan;
    call.n_pol = n_pol;
    call.delta_l = load_double(delta_lm, 0);
    call.delta_m = load_double(delta_lm, 1);
    call.truncate = truncate;
    call.threads = threads;
    py::dict& a = out.arguments;
    for (std::size_t i = 0; i < 6; ++i) a[kGridParameters[i]] = bound[i];
    a["n_uv"] = n_uv;
    a["delta_lm"] = delta_lm;
    a["processing_function_threads"] = threads;
    a["truncate_uv_cells"] = truncate;
    return nullptr;
}

// The rules for degrid_imaging_weights, likewise (bindings.cpp:236-311).
const char* accept_degrid(const py::args& args, const py::dict& kwargs, Accepted& out) {
    // 1. binding
    std::array<py::handle, kMaxParameters> bound{};
    if (!match(args, kwargs, kDegridParameters, bound)) return kBinding;

    // 2. types the reference takes without a conversion
    auto imaging_weight = untyped(bound[0]);
    if (!imaging_weight || !imaging_weight->dtype().equal(py::dtype::of<double>()))
        return kOutputType;
    const auto grid = untyped(bound[1]);
    if (!grid) return kGridType;
    const std::optional<Element> type = grid_type(*grid);
    if (!type) return kGridType;
    const auto briggs = typed<double>(bound[2]);
    const auto uvw = typed<double>(bound[3]);
    const auto frequency_coord = typed<double>(bound[4]);
    const auto chan_map = typed<i64>(bound[5]);
    const auto pol_map = typed<i64>(bound[6]);
    auto data_weight = typed<double>(bound[7]);  // or float32, as data_weights (D-L7-11)
    Element weights_type = Element::float64;
    if (!data_weight) {
        data_weight = typed<float>(bound[7]);
        weights_type = Element::float32;
    }
    if (!briggs || !uvw || !frequency_coord || !chan_map || !pol_map || !data_weight)
        return kArrayType;
    py::array n_uv, delta_lm;
    int threads;
    bool truncate;
    if (const char* reason = tail(bound, 8, n_uv, delta_lm, threads, truncate)) return reason;

    // 3. the reference binding's checks, as predicates
    if (imaging_weight->ndim() != 4 || grid->ndim() != 4 || briggs->ndim() != 3 ||
        briggs->shape(0) != 2 || uvw->ndim() != 3 || uvw->shape(2) != 3 ||
        data_weight->ndim() != 4 || frequency_coord->ndim() != 1 || chan_map->ndim() != 1 ||
        pol_map->ndim() != 1)
        return kDimensions;
    if (!exactly_c_contiguous(*imaging_weight) || !exactly_c_contiguous(*grid) ||
        !exactly_c_contiguous(*briggs) || !exactly_c_contiguous(*uvw) ||
        !exactly_c_contiguous(*data_weight))
        return kContiguous;
    if (!int64_element_count(*imaging_weight) || !int64_element_count(*grid) ||
        !int64_element_count(*briggs) || !int64_element_count(*uvw) ||
        !int64_element_count(*data_weight))
        return kCount;
    if (!writable(*imaging_weight)) return kWritable;
    for (int i = 0; i < 4; ++i) {
        if (!int_dimension(grid->shape(i))) return kIntRange;
    }
    if (!int_dimension(uvw->shape(0)) || !int_dimension(uvw->shape(1)) ||
        !int_dimension(data_weight->shape(2)) || !int_dimension(data_weight->shape(3)) ||
        !int_dimension(pol_map->shape(0)))
        return kIntRange;
    const i64 n_chan_g = grid->shape(0), n_pol_g = grid->shape(1);
    const i64 m_u = grid->shape(2), m_v = grid->shape(3);
    const i64 n_time = uvw->shape(0), n_baseline = uvw->shape(1);
    const i64 n_vis_chan = data_weight->shape(2), n_pol = data_weight->shape(3);
    const i64 n_pol_out = pol_map->shape(0);
    const auto same = [&](const py::array& a) {
        return a.shape(0) == n_time && a.shape(1) == n_baseline && a.shape(2) == n_vis_chan &&
               a.shape(3) == n_pol;
    };
    if (frequency_coord->shape(0) != n_vis_chan || chan_map->shape(0) != n_vis_chan ||
        !same(*data_weight) || !same(*imaging_weight) || briggs->shape(1) != n_chan_g ||
        briggs->shape(2) != n_pol_g || n_pol_out > n_pol)
        return kShape;
    if (!valid_map(*chan_map, n_chan_g) || !valid_map(*pol_map, n_pol_g)) return kMapValue;

    // 4. what would not run to its end with defined results
    if (any_nan(briggs->data(), 2 * n_chan_g * n_pol_g)) return kBriggs;
    if (!fp_exceptions_masked()) return kTraps;

    // 5. memory: the output shares no memory with another array argument
    const std::array<const py::array*, 10> arrays = {
        &*imaging_weight, &*grid, &*briggs, &*uvw, &*frequency_coord, &*chan_map, &*pol_map,
        &*data_weight, &n_uv, &delta_lm};
    if (any_overlap(arrays, 1)) return kOverlap;

    out.entry = Entry::degrid;
    weights_fast::DegridCall& call = out.degrid;
    call.imaging_weight = imaging_weight->mutable_data();
    call.grid = grid->data();
    call.grid_type = *type;
    call.briggs_factors = bytes(*briggs);
    call.uvw = bytes(*uvw);
    call.frequency_coord = bytes(*frequency_coord);
    call.chan_map = bytes(*chan_map);
    call.pol_map = bytes(*pol_map);
    call.data_weight = bytes(*data_weight);
    call.weights_type = weights_type;
    call.n_chan_g = n_chan_g;
    call.n_pol_g = n_pol_g;
    call.m_u = m_u;
    call.m_v = m_v;
    call.n_time = n_time;
    call.n_baseline = n_baseline;
    call.n_vis_chan = n_vis_chan;
    call.n_pol = n_pol;
    call.n_pol_out = n_pol_out;
    call.delta_l = load_double(delta_lm, 0);
    call.delta_m = load_double(delta_lm, 1);
    call.truncate = truncate;
    call.threads = threads;
    py::dict& a = out.arguments;
    for (std::size_t i = 0; i < 8; ++i) a[kDegridParameters[i]] = bound[i];
    a["n_uv"] = n_uv;
    a["delta_lm"] = delta_lm;
    a["processing_function_threads"] = threads;
    a["truncate_uv_cells"] = truncate;
    return nullptr;
}

// The rules of `entry`; a call that they cannot judge (an exception on the
// way, such as a buffer that cannot be requested) declines with kUnjudged.
const char* accept(Entry entry, const py::args& args, const py::dict& kwargs, Accepted& out) {
    try {
        return entry == Entry::grid ? accept_grid(args, kwargs, out)
                                    : accept_degrid(args, kwargs, out);
    } catch (...) {
        return kUnjudged;
    }
}

// Runs an accepted call without the GIL: "declined" only when its scratch
// cannot be allocated or a thread of its team cannot be started (rule 6), or
// its float32 data weights hold a signalling NaN (rule 4), before anything is
// written.
weights_fast::Path execute(const Accepted& accepted, const weights_fast::Tuning& tuning,
                           weights_fast::Stats* stats) {
    py::gil_scoped_release release;
    if (accepted.entry == Entry::grid) return weights_fast::grid_call(accepted.grid, tuning, stats);
    return weights_fast::degrid_call(accepted.degrid, tuning, stats);
}

const char* path_name(weights_fast::Path path) {
    return path == weights_fast::Path::fast ? kFast : kDeclined;
}

// A public entry: the rules, then the driver; never raises for the
// reference's arguments (a call that the rules cannot judge is left to the
// reference).
template <Entry kEntry>
py::str run(const py::args& args, const py::kwargs& kwargs) {
    Accepted accepted;
    try {
        if (accept(kEntry, args, kwargs, accepted) != nullptr) return kDeclined;
    } catch (...) {
        return kDeclined;
    }
    return path_name(execute(accepted, weights_fast::Tuning{}, nullptr));
}

Entry entry_of(const std::string& name, const char* who) {
    if (name == "grid_imaging_weights") return Entry::grid;
    if (name == "degrid_imaging_weights") return Entry::degrid;
    throw py::value_error(std::string(who) +
                          ": entry must be 'grid_imaging_weights' or 'degrid_imaging_weights'");
}

py::dict stats_dict(const weights_fast::Stats& stats, const char* reason) {
    py::dict out;
    out["threads"] = stats.threads;
    out["R"] = stats.block;
    out["blocks"] = stats.blocks;
    out["bands"] = stats.bands;
    out["scratch_bytes"] = stats.scratch_bytes;
    out["phase_a_ns"] = stats.phase_a_ns;
    out["phase_b_ns"] = stats.phase_b_ns;
    out["sum_ns"] = stats.sum_ns;
    out["scan_ns"] = stats.scan_ns;
    out["reason"] = reason != nullptr ? py::object(py::str(reason)) : py::object(py::none());
    return out;
}

py::tuple weights_blocked(const py::str& entry_name, const py::args& args, const py::kwargs& kwargs) {
    weights_fast::Tuning tuning;
    py::dict rest;
    for (const auto& [key, value] : kwargs) {
        const std::string name = py::isinstance<py::str>(key) ? key.cast<std::string>() : "";
        if (name == "block") {
            tuning.block = value.cast<i64>();
        } else if (name == "bands_per_thread") {
            tuning.bands_per_thread = value.cast<int>();
        } else if (name == "work_cap") {
            tuning.work_cap = value.cast<bool>();
        } else if (name == "fail_alloc") {
            tuning.fail_alloc = value.cast<bool>();
        } else if (name == "fail_thread_start") {
            tuning.fail_thread_start = value.cast<int>();
        } else {
            rest[key] = value;
        }
    }
    if (tuning.block < 0 || tuning.bands_per_thread < 1 || tuning.fail_thread_start < 0)
        throw py::value_error(
            "block must be >= 0, bands_per_thread >= 1 and fail_thread_start >= 0");
    const Entry entry = entry_of(entry_name.cast<std::string>(), "_weights_blocked");
    Accepted accepted;
    weights_fast::Stats stats;
    const char* reason = accept(entry, args, rest, accepted);
    weights_fast::Path path = weights_fast::Path::declined;
    if (reason == nullptr) {
        path = execute(accepted, tuning, &stats);
        if (path == weights_fast::Path::declined) {
            reason = stats.decline == weights_fast::Decline::thread_start     ? kThreadStart
                     : stats.decline == weights_fast::Decline::signalling_nan ? kSignallingNan
                                                                              : kScratch;
        }
    }
    return py::make_tuple(path_name(path), stats_dict(stats, reason));
}

py::tuple accept_entry(const py::str& entry_name, const py::args& args, const py::kwargs& kwargs) {
    const Entry entry = entry_of(entry_name.cast<std::string>(), "_accept");
    Accepted accepted;
    const char* reason = accept(entry, args, kwargs, accepted);
    if (reason != nullptr) return py::make_tuple(py::str(reason), py::none());
    return py::make_tuple(py::none(), accepted.arguments);
}

bool signalling_nan_entry(const py::array& array) {
    if (!py::array_t<float, py::array::c_style>::check_(array))
        throw py::value_error(
            "_signalling_nan: the array must be a C-contiguous native float32 array");
    const auto* data = static_cast<const unsigned char*>(array.data());
    const auto n = static_cast<i64>(array.size());
    py::gil_scoped_release release;
    return weights_fast::any_signalling_nan_parallel(data, n);
}

void fold_sums_entry(const py::array& flags, i64 first, const py::args& args,
                     const py::kwargs& kwargs) {
    Accepted accepted;
    const char* reason = accept_grid(args, kwargs, accepted);
    if (reason != nullptr)
        throw py::value_error(std::string("_fold_sums: the call is not accepted (") + reason + ")");
    const weights_fast::GridCall& call = accepted.grid;
    const i64 n = call.n_time * call.n_baseline * call.n_vis_chan;
    if (!py::array_t<std::uint8_t, py::array::c_style>::check_(flags) || flags.ndim() != 1)
        throw py::value_error("_fold_sums: flags must be a C-contiguous 1-D uint8 array");
    const i64 count = flags.shape(0);
    if (first < 0 || count > n - first)
        throw py::value_error("_fold_sums: flags must lie within the call's samples");
    const auto* data = static_cast<const unsigned char*>(flags.data());
    py::gil_scoped_release release;
    weights_fast::fold_sums(call, data, first, count);
}

}  // namespace

PYBIND11_MODULE(_weights_fast_ext, module) {
    module.doc() =
        "Fast imaging-weight gridder and degridder: the reference's bits at any "
        "processing_function_threads, declining every other call to the reference";
    module.attr("ISA") = "generic";
    module.attr("DECLINED") = kDeclined;
    module.def("grid_imaging_weights", &run<Entry::grid>,
               "grid_imaging_weights(*args, **kwargs) with the reference's arguments: adds to "
               "grid and sum_weight and returns 'fast', or writes nothing and returns "
               "'declined' (the caller then runs the reference).");
    module.def("degrid_imaging_weights", &run<Entry::degrid>,
               "degrid_imaging_weights(*args, **kwargs) with the reference's arguments: writes "
               "imaging_weight and returns 'fast', or writes nothing and returns 'declined' "
               "(the caller then runs the reference).");
    module.def("_weights_blocked", &weights_blocked,
               "Test entry: _weights_blocked(entry, *args, block=0, bands_per_thread=2, "
               "work_cap=True, fail_alloc=False, fail_thread_start=0, **kwargs) runs a call of "
               "entry ('grid_imaging_weights' or 'degrid_imaging_weights') through the decline "
               "rules and the fast driver, the gridder with block length `block` (0: the "
               "default) and bands_per_thread bands per thread, the thread count capped by the "
               "work unless work_cap is false, a failing scratch allocation (fail_alloc) or "
               "start of worker fail_thread_start injected, and returns (path, stats); "
               "stats['reason'] names the rule a declined call breaks (None when it runs).",
               py::arg("entry"));
    module.def("_accept", &accept_entry,
               "Private entry of weights=gpu: _accept(entry, *args, **kwargs) applies the "
               "decline rules 1-5 (rule 4's signalling-NaN row excepted: _signalling_nan) and "
               "returns (None, arguments), the arguments as the reference binding takes them "
               "(by name; n_uv and delta_lm as cast), or (reason, None).",
               py::arg("entry"));
    module.def("_signalling_nan", &signalling_nan_entry,
               "Private entry of weights=gpu: _signalling_nan(array) is whether a C-contiguous "
               "native float32 array holds a signalling NaN (rule 4), scanned on several "
               "threads without the GIL.",
               py::arg("array"));
    module.def("_fold_sums", &fold_sums_entry,
               "Private entry of weights=gpu: _fold_sums(flags, first, *args, **kwargs) adds the "
               "sum_weight terms of samples [first, first + flags.size) of an accepted "
               "grid_imaging_weights call, flags[i] bit 0 (bit 1) set when sample first + i "
               "adds its weight to its direct (conjugate) cell, in sample order.",
               py::arg("flags"), py::arg("first"));
    module.def("_fp_default", &fp_default,
               "Private entry of weights=gpu: whether the calling thread rounds to nearest "
               "without flushing subnormals to zero.");
}
