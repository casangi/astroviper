// Python entries of the fast anti-aliasing gridder and degridder.
//
// anti_alias_grid(*args, isa="best", **kwargs),
// anti_alias_grid_uv_sampling(...) and anti_alias_degrid(...) take the
// reference's arguments and return the path they took: "fast" (the outputs
// are written) or "declined" (nothing was written, and the caller runs the
// reference binding with the same arguments). isa names the routines of the
// call (fast/common/isa.hpp): "best" or "generic", which give the same bits;
// any other value raises ValueError. They never raise for the reference's
// arguments: they decline every call that the reference binding would not
// run exactly as given, with defined behaviour, or that the fast path cannot
// run, so that pybind11's conversions, the defaults and every error message
// stay the reference's. The rules (DESIGN section 5) are checked here with
// the GIL held, in this order, before anything is written:
//
// 1. binding: at most 16, 15 or 14 positional arguments (anti_alias_grid,
//    anti_alias_grid_uv_sampling, anti_alias_degrid), keyword names compared
//    in place with the reference's (no conversion that could raise), none
//    unknown or given twice, and every parameter without a default given;
// 2. types the reference takes without a conversion: grid (and the degrid's
//    vis_data) an ndarray whose dtype is NumPy's native complex64 or
//    complex128 by identity (the reference's test before main #460, which
//    compares by equality: an equal copy of the descriptor declines here and
//    runs on the reference); anti_alias_grid's vis_data complex128 or, by
//    user decision U3, complex64 (read in place and widened exactly, the bits
//    of the reference's own complex128 copy); the other arrays of the
//    reference's element type, native and C-contiguous (pybind11's own test,
//    check_); n_uv and delta_lm as the reference's forcecast caster makes
//    them; support, oversampling, interpolation and
//    processing_function_threads as its int caster takes them;
// 3. the reference binding's checks: the dimensions, C-contiguity, a
//    writable grid and normalization (grid entries) or vis_data (degrid), a
//    delta_lm of shape (2,);
// 4. what the reference would run as undefined behaviour: an extent, a size
//    or an index beyond int (exceeds_int); the shapes it never checks
//    (normalization against the grid, vis_data and weight against uvw and
//    the maps, the maps and frequency_coord 1-D of their lengths); map values
//    outside the grid; and the fast path's limits: support 1 to 128,
//    oversampling 1 to 2^20, a kernel table that every offset reads inside
//    of, and every floating-point exception masked on the calling thread
//    (fp_exceptions_masked);
// 5. memory: the grid entries' grid and normalization aligned (the reference
//    adds to them with atomic compare-exchange); no written array sharing
//    memory with another array argument;
// 6. resources: the drivers allocate their scratch (std::nothrow) and start
//    the threads of the call before they write anything, and decline when
//    they cannot.
//
// Every other array is read (and the degrid's vis_data written) by memcpy at
// any alignment, so that the arrays Dask hands its workers at arbitrary
// offsets run without copies; a misaligned cgk_1D, which the reference's
// kernel lookup dereferences, is read through an aligned copy. The drivers
// run without the GIL, on processing_function_threads threads at most (DESIGN
// section 4.3: <= 0 is the hardware concurrency; at most the CPUs of the
// affinity mask and one thread per 2^21 cell updates); the bits do not
// depend on the thread count.
//
// Test entries (private): _grid_blocked(entry, *args, block=0,
// bands_per_thread=2, work_cap=True, fail_alloc=False, fail_thread_start=0,
// fail_cgk_copy=False, isa="best", **kwargs) runs one call of `entry`
// ("anti_alias_grid", "anti_alias_grid_uv_sampling" or "anti_alias_degrid")
// with the routines of isa through the same
// rules and drivers, the gridders with block length `block` (0: the formula
// of DESIGN section 4.1) and bands_per_thread bands per thread, the thread
// count capped by the work unless work_cap is false, and with faults injected
// (rule 6: a failing scratch allocation, the start of worker
// fail_thread_start failing; rule 5: the aligned copy of a misaligned cgk_1D
// failing), and returns (path, stats), stats["reason"] naming the rule a
// declined call breaks (None when it runs) and stats["isa"] the instruction
// set of the routines (Kernels::isa);
// _exceeds_int(grid_shape, vis_shape, uvw_shape) is rule 4's int predicate,
// on shapes only.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <climits>
#include <complex>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <utility>

#include "grid_fast.hpp"
#include "strict_fp.hpp"

namespace py = pybind11;

using grid_fast::Element;
using grid_fast::i64;

namespace {

constexpr const char* kFast = "fast";
constexpr const char* kDeclined = "declined";

// Why a call declines: the rule of DESIGN section 5 it breaks (a static
// string, so that the rules allocate nothing).
constexpr const char* kBinding = "rule 1: arguments";
constexpr const char* kGridType = "rule 2: grid type";
constexpr const char* kVisType = "rule 2: vis_data type";
constexpr const char* kArrayType = "rule 2: array type";
constexpr const char* kCast = "rule 2: n_uv or delta_lm";
constexpr const char* kInt = "rule 2: int argument";
constexpr const char* kDimensions = "rule 3: dimensions";
constexpr const char* kContiguous = "rule 3: C-contiguity";
constexpr const char* kWritable = "rule 3: read-only output";
constexpr const char* kIntRange = "rule 4: int range";
constexpr const char* kShape = "rule 4: shapes";
constexpr const char* kMapValue = "rule 4: map values";
constexpr const char* kLimits = "rule 4: support or oversampling";
constexpr const char* kTable = "rule 4: kernel table";
constexpr const char* kTraps = "rule 4: floating-point traps";
constexpr const char* kAlignment = "rule 5: misaligned output";
constexpr const char* kOverlap = "rule 5: overlap";
constexpr const char* kCopy = "rule 5: cgk_1D copy";
constexpr const char* kScratch = "rule 6: scratch";
constexpr const char* kThreadStart = "rule 6: thread start";

// The parameters of the reference's entries, in order
// (gridders/anti_alias_grid_cpp/python/bindings.cpp:367-434); the last two of
// each have defaults (0 and 1).
constexpr std::array<const char*, 16> kGridParameters = {
    "grid",       "normalization", "vis_data", "uvw",          "frequency_coord",
    "frequency_map", "time_map",   "pol_map",  "weight",       "cgk_1D",
    "n_uv",       "delta_lm",      "support",  "oversampling", "interpolation",
    "processing_function_threads"};
constexpr std::array<const char*, 15> kUvParameters = {
    "grid",     "normalization", "uvw",    "frequency_coord", "frequency_map",
    "time_map", "pol_map",       "weight", "cgk_1D",          "n_uv",
    "delta_lm", "support",       "oversampling", "interpolation",
    "processing_function_threads"};
constexpr std::array<const char*, 14> kDegridParameters = {
    "grid",    "vis_data", "uvw",      "frequency_coord", "frequency_map",
    "time_map", "pol_map", "cgk_1D",   "n_uv",            "delta_lm",
    "support", "oversampling", "interpolation", "processing_function_threads"};

enum class Entry { grid, uv, degrid };

// An entry's parameters and where its arguments are among them: the grid is
// first; uvw, frequency_coord, frequency_map, time_map and pol_map follow
// each other from `uvw`, and cgk_1D, n_uv, delta_lm, support, oversampling,
// interpolation and processing_function_threads from `cgk`; -1: none.
struct Layout {
    const char* const* names;
    std::size_t count;
    std::size_t required;
    int normalization, vis, uvw, weight, cgk;
};

constexpr std::size_t kMaxParameters = kGridParameters.size();

Layout layout_of(Entry entry) {
    switch (entry) {
        case Entry::grid:
            return {kGridParameters.data(), kGridParameters.size(), 14, 1, 2, 3, 8, 9};
        case Entry::uv:
            return {kUvParameters.data(), kUvParameters.size(), 13, 1, -1, 2, 7, 8};
        case Entry::degrid:
            break;
    }
    return {kDegridParameters.data(), kDegridParameters.size(), 12, -1, 1, 2, -1, 7};
}

// Rule 1: the arguments matched to the parameters as pybind11 matches them,
// or false where the reference's call would fail. Names are compared in
// place, so that matching allocates nothing and cannot raise (a name that
// UTF-8 cannot encode declines).
bool match(const py::args& args, const py::dict& kwargs, const Layout& layout,
           std::array<py::handle, kMaxParameters>& bound) {
    if (args.size() > layout.count) return false;
    for (std::size_t i = 0; i < args.size(); ++i) bound[i] = args[i].ptr();
    const char* const* names = layout.names;
    for (const auto& [key, value] : kwargs) {
        const char* const* found = std::find_if(names, names + layout.count, [&](const char* name) {
            return PyUnicode_Check(key.ptr()) &&
                   PyUnicode_CompareWithASCIIString(key.ptr(), name) == 0;
        });
        if (found == names + layout.count) return false;
        py::handle& slot = bound[static_cast<std::size_t>(found - names)];
        if (slot) return false;  // given by position and by name
        slot = value;
    }
    for (std::size_t i = 0; i < layout.required; ++i) {
        if (!bound[i]) return false;
    }
    return true;
}

// NPY_ARRAY_ALIGNED and NPY_ARRAY_WRITEABLE of NumPy's C API
// (numpy/ndarraytypes.h, stable ABI values); pybind11 names the C-contiguity
// flag (py::array::c_style) only.
constexpr int kNpyArrayAligned = 0x0100;
constexpr int kNpyArrayWriteable = 0x0400;

bool has_flag(const py::array& array, int flag) {
    return (array.flags() & flag) != 0;
}

// An argument the reference takes as array_t<T, c_style>, when it reads it as
// given (pybind11's own test, check_): an ndarray of element type T in native
// byte order, C-contiguous. Anything else pybind11 converts into a copy, or
// refuses.
template <typename T>
std::optional<py::array> typed(py::handle object) {
    if (!object || !py::array_t<T, py::array::c_style>::check_(object)) return std::nullopt;
    return py::reinterpret_borrow<py::array>(object);
}

// The element type of an argument the reference takes as an untyped py::array
// and dispatches on (grid, and the degrid's vis_data): complex64 or
// complex128 when its dtype is NumPy's native one, by identity (see rule 2
// above), else none.
std::optional<Element> complex_type(const py::array& array) {
    if (array.dtype().is(py::dtype::of<std::complex<float>>())) return Element::complex64;
    if (array.dtype().is(py::dtype::of<std::complex<double>>())) return Element::complex128;
    return std::nullopt;
}

// Whether an extent of `shape` (n values), or a product of its trailing
// extents, exceeds INT_MAX.
bool trailing_exceeds_int(const i64* shape, int n) {
    i64 product = 1;  // at most INT_MAX
    for (int i = n - 1; i >= 0; --i) {
        const i64 extent = shape[i];
        if (extent > INT_MAX) return true;
        if (extent != 0 && product > INT_MAX / extent) return true;
        product *= extent;
    }
    return false;
}

// Rule 4's int predicate: whether the reference's int extents, strides or
// indices overflow, for a grid of shape grid_shape (5 extents), samples of
// shape vis_shape (n_time, n_baseline, n_vis_chan, n_pol) and uvw of shape
// uvw_shape (3 extents): any extent, or any product of the trailing extents
// of the grid, of the normalization (grid_shape[:3]), of vis_shape or of
// uvw_shape, above INT_MAX.
bool exceeds_int(const i64* grid_shape, const i64* vis_shape, const i64* uvw_shape) {
    return trailing_exceeds_int(grid_shape, 5) || trailing_exceeds_int(grid_shape, 3) ||
           trailing_exceeds_int(vis_shape, 4) || trailing_exceeds_int(uvw_shape, 3);
}

// Whether `array` has the n extents of `shape`.
bool has_shape(const py::array& array, const i64* shape, int n) {
    if (array.ndim() != n) return false;
    for (int i = 0; i < n; ++i) {
        if (array.shape(i) != shape[i]) return false;
    }
    return true;
}

// Whether every value of a 1-D int64 map lies in [0, limit); read by memcpy
// (a map may be misaligned).
bool valid_map(const py::array& map, i64 limit) {
    const auto* bytes = static_cast<const unsigned char*>(map.data());
    for (i64 i = 0; i < map.shape(0); ++i) {
        i64 value;
        std::memcpy(&value, bytes + 8 * i, sizeof(value));
        if (value < 0 || value >= limit) return false;
    }
    return true;
}

// The shortest kernel table that every offset reads only inside of (DESIGN
// section 5, rule 4).
i64 table_length(int support, int oversampling, int interpolation) {
    const i64 sc = support / 2, os = oversampling;
    if (interpolation == 1) return os * (sc + 1);
    return os * sc + (os + 1) / 2 + 1;
}

// Whether every floating-point exception is masked on the calling thread, as
// NumPy and Python leave it, so that no operation traps (DESIGN section 5,
// rule 4). The fast path runs some operations whose results it discards and
// the reference never runs: uv sampling's sums on the imaginary lanes (whose
// old bits it stores back), the degrid's chains of a polarization it skips in
// a pair and of the padded slots of a group, the normalization terms of the
// polarizations that add nothing. With every exception masked they change
// only the sticky status flags; with one unmasked (feenableexcept, or MXCSR
// set directly; the call's threads inherit it) they could raise SIGFPE on a
// call that the reference completes. x86: the six mask bits of MXCSR (the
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

bool overlaps(const py::array& a, const py::array& b) {
    const auto* a_begin = static_cast<const char*>(a.data());
    const auto* b_begin = static_cast<const char*>(b.data());
    return a.nbytes() > 0 && b.nbytes() > 0 && a_begin < b_begin + b.nbytes() &&
           b_begin < a_begin + a.nbytes();
}

double load_double(const py::array& array, i64 index) {
    double value;
    std::memcpy(&value, static_cast<const unsigned char*>(array.data()) + 8 * index, sizeof(value));
    return value;
}

// A call as the fast drivers run it (GridCall for the two gridder entries,
// DegridCall for the degrid), and the arrays it holds while it runs: n_uv and
// delta_lm as cast, and cgk_1D (or its aligned copy).
struct Accepted {
    Entry entry = Entry::grid;
    grid_fast::GridCall grid{};
    grid_fast::DegridCall degrid{};
    std::array<py::object, 3> held;
};

// The rules of DESIGN section 5, in order: nullptr when the fast path runs
// the call (`out` then holds it, with the routines of isa), else the reason it
// declines. Nothing is written. fail_copy (the test entry's injected fault):
// the aligned copy of a misaligned cgk_1D fails, as when NumPy cannot
// allocate it.
const char* accept(Entry entry, astroviper::fast::Isa isa, const py::args& args,
                   const py::dict& kwargs, Accepted& out, bool fail_copy = false) {
    // 1. binding
    const Layout at = layout_of(entry);
    std::array<py::handle, kMaxParameters> bound{};
    if (!match(args, kwargs, at, bound)) return kBinding;
    const bool gridder = entry != Entry::degrid;
    const auto arg = [&bound](int index) { return bound[static_cast<std::size_t>(index)]; };

    // 2. types the reference takes without a conversion
    if (!py::isinstance<py::array>(bound[0])) return kGridType;
    auto grid = py::reinterpret_borrow<py::array>(bound[0]);
    const std::optional<Element> grid_type = complex_type(grid);
    if (!grid_type) return kGridType;
    std::optional<py::array> vis;
    Element vis_type = Element::complex128;
    if (entry == Entry::grid) {
        vis = typed<std::complex<double>>(arg(at.vis));
        if (!vis) {  // U3: a complex64 vis_data, widened exactly as it is read
            vis = typed<std::complex<float>>(arg(at.vis));
            vis_type = Element::complex64;
        }
        if (!vis) return kVisType;
    } else if (entry == Entry::degrid) {
        if (!py::isinstance<py::array>(arg(at.vis))) return kVisType;
        vis = py::reinterpret_borrow<py::array>(arg(at.vis));
        const std::optional<Element> type = complex_type(*vis);
        if (!type) return kVisType;
        vis_type = *type;
    }
    std::optional<py::array> normalization, weight;
    if (gridder) {
        normalization = typed<double>(arg(at.normalization));
        weight = typed<double>(arg(at.weight));
        if (!normalization || !weight) return kArrayType;
    }
    const auto uvw = typed<double>(arg(at.uvw));
    const auto frequency_coord = typed<double>(arg(at.uvw + 1));
    const auto frequency_map = typed<i64>(arg(at.uvw + 2));
    const auto time_map = typed<i64>(arg(at.uvw + 3));
    const auto pol_map = typed<i64>(arg(at.uvw + 4));
    const auto cgk = typed<double>(arg(at.cgk));
    if (!uvw || !frequency_coord || !frequency_map || !time_map || !pol_map || !cgk)
        return kArrayType;
    // the casters' own conversions (a failure clears its error)
    auto n_uv =
        py::array_t<i64, py::array::c_style | py::array::forcecast>::ensure(arg(at.cgk + 1));
    auto delta_lm =
        py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(arg(at.cgk + 2));
    if (!n_uv || !delta_lm) return kCast;
    int ints[4] = {0, 0, 0, 1};  // support, oversampling, interpolation, threads
    for (int i = 0; i < 4; ++i) {
        const py::handle given = arg(at.cgk + 3 + i);
        if (!given) continue;
        try {  // pybind11's int caster with conversions, as for the reference
            ints[i] = py::cast<int>(given);
        } catch (const py::cast_error&) {
            return kInt;
        }
    }
    const auto [support, oversampling, interpolation, threads] = ints;

    // 3. the reference binding's checks, as predicates
    if (grid.ndim() != 5 || (gridder && normalization->ndim() != 3) || (vis && vis->ndim() != 4) ||
        uvw->ndim() != 3 || uvw->shape(2) != 3 || delta_lm.ndim() != 1 || delta_lm.shape(0) != 2)
        return kDimensions;
    if (!has_flag(grid, py::array::c_style) || (vis && !has_flag(*vis, py::array::c_style)))
        return kContiguous;
    if (gridder ? !has_flag(grid, kNpyArrayWriteable) || !has_flag(*normalization, kNpyArrayWriteable)
                : !has_flag(*vis, kNpyArrayWriteable))
        return kWritable;

    // 4. what the reference would run as undefined behaviour, and the fast
    // path's limits
    if (frequency_map->ndim() != 1 || time_map->ndim() != 1 || pol_map->ndim() != 1 ||
        frequency_coord->ndim() != 1)
        return kShape;
    const i64 grid_shape[5] = {grid.shape(0), grid.shape(1), grid.shape(2), grid.shape(3),
                               grid.shape(4)};
    const i64 n_time = uvw->shape(0), n_baseline = uvw->shape(1);
    const i64 n_chan = frequency_map->shape(0), n_pol = pol_map->shape(0);
    const i64 rows_shape[4] = {n_time, n_baseline, n_chan, n_pol};
    const i64 uvw_shape[3] = {n_time, n_baseline, 3};
    if (exceeds_int(grid_shape, rows_shape, uvw_shape)) return kIntRange;
    if ((gridder && !has_shape(*normalization, grid_shape, 3)) ||
        (vis && !has_shape(*vis, rows_shape, 4)) || (weight && !has_shape(*weight, rows_shape, 4)) ||
        frequency_coord->shape(0) != n_chan || time_map->shape(0) != n_time)
        return kShape;
    const auto [m_time, m_chan, m_pol, m_u, m_v] = grid_shape;
    if (!valid_map(*frequency_map, m_chan) || !valid_map(*time_map, m_time) ||
        !valid_map(*pol_map, m_pol))
        return kMapValue;
    if (support < 1 || support > grid_fast::kMaxSupport || oversampling < 1 ||
        oversampling > (1 << 20))
        return kLimits;
    if (cgk->ndim() != 1 || cgk->shape(0) < table_length(support, oversampling, interpolation))
        return kTable;
    if (!fp_exceptions_masked()) return kTraps;

    // 5. memory: the outputs the reference adds to atomically are aligned, and
    // no written array shares memory with another array argument
    if (gridder &&
        (!has_flag(grid, kNpyArrayAligned) || !has_flag(*normalization, kNpyArrayAligned)))
        return kAlignment;
    std::array<const py::array*, 12> arrays{};
    std::size_t count = 0;
    const std::optional<py::array>* const inputs[] = {
        &normalization, &vis, &uvw, &frequency_coord, &frequency_map, &time_map, &pol_map,
        &weight, &cgk};
    for (const std::optional<py::array>* array : inputs) {
        if (*array) arrays[count++] = &**array;
    }
    arrays[count++] = &grid;
    arrays[count++] = &n_uv;
    arrays[count++] = &delta_lm;
    const py::array* written[2] = {gridder ? &grid : &*vis, gridder ? &*normalization : nullptr};
    for (const py::array* output : written) {
        if (output == nullptr) continue;
        for (std::size_t i = 0; i < count; ++i) {
            if (arrays[i] != output && overlaps(*output, *arrays[i])) return kOverlap;
        }
    }
    py::array table = *cgk;  // read by the reference's kernel lookup: aligned
    if (!has_flag(table, kNpyArrayAligned)) {
        if (fail_copy) return kCopy;
        table = py::array::ensure(table, kNpyArrayAligned | py::array::c_style);
        if (!table) return kCopy;
    }

    // The call. (6. resources: its scratch and threads, in the driver.)
    const auto bytes = [](const py::array& a) { return static_cast<const unsigned char*>(a.data()); };
    out.entry = entry;
    const auto fill = [&](auto& call) {
        call.grid_type = *grid_type;
        call.vis_type = vis_type;
        call.uvw = bytes(*uvw);
        call.frequency_coord = bytes(*frequency_coord);
        call.frequency_map = bytes(*frequency_map);
        call.time_map = bytes(*time_map);
        call.pol_map = bytes(*pol_map);
        call.cgk_1D = static_cast<const double*>(table.data());
        call.m_time = m_time;
        call.m_chan = m_chan;
        call.m_pol = m_pol;
        call.m_u = m_u;
        call.m_v = m_v;
        call.n_time = n_time;
        call.n_baseline = n_baseline;
        call.n_chan = n_chan;
        call.n_pol = n_pol;
        call.delta_l = load_double(delta_lm, 0);
        call.delta_m = load_double(delta_lm, 1);
        call.support = support;
        call.oversampling = oversampling;
        call.interpolation = interpolation;
        call.threads = threads;
        call.isa = isa;
    };
    if (gridder) {
        grid_fast::GridCall& call = out.grid;
        fill(call);
        call.grid = grid.mutable_data();
        call.normalization = static_cast<double*>(normalization->mutable_data());
        call.vis = vis ? bytes(*vis) : nullptr;
        call.weight = bytes(*weight);
    } else {
        grid_fast::DegridCall& call = out.degrid;
        fill(call);
        call.grid = grid.data();
        call.vis = vis->mutable_data();
    }
    out.held = {std::move(n_uv), std::move(delta_lm), std::move(table)};
    return nullptr;
}

// Runs an accepted call without the GIL: "declined" only when its scratch
// cannot be allocated or a thread of its team cannot be started (rule 6),
// before anything is written.
grid_fast::Path execute(const Accepted& accepted, const grid_fast::Tuning& tuning,
                        grid_fast::Stats* stats) {
    py::gil_scoped_release release;
    switch (accepted.entry) {
        case Entry::grid:
            return grid_fast::grid_call(accepted.grid, tuning, stats);
        case Entry::uv:
            return grid_fast::uv_call(accepted.grid, tuning, stats);
        case Entry::degrid:
            break;
    }
    return grid_fast::degrid_call(accepted.degrid, tuning, stats);
}

const char* path_name(grid_fast::Path path) {
    return path == grid_fast::Path::fast ? kFast : kDeclined;
}

// A public entry: the rules, then the driver with the routines of isa; never
// raises for the reference's arguments (a call that the rules cannot judge is
// left to the reference); ValueError for another isa.
template <Entry kEntry>
py::str run(const py::args& args, const std::string& isa, const py::kwargs& kwargs) {
    const astroviper::fast::Isa routines = astroviper::fast::parse_isa(isa);
    Accepted accepted;
    try {
        if (accept(kEntry, routines, args, kwargs, accepted) != nullptr) return kDeclined;
    } catch (...) {
        return kDeclined;
    }
    return path_name(execute(accepted, grid_fast::Tuning{}, nullptr));
}  // the held arrays (and the cgk_1D copy) are released here, with the GIL

py::dict stats_dict(const grid_fast::Stats& stats, const char* reason) {
    py::dict out;
    out["threads"] = stats.threads;
    out["R"] = stats.block;
    out["blocks"] = stats.blocks;
    out["bands"] = stats.bands;
    out["scratch_bytes"] = stats.scratch_bytes;
    out["phase_a_ns"] = stats.phase_a_ns;
    out["phase_b_ns"] = stats.phase_b_ns;
    out["norm_ns"] = stats.norm_ns;
    out["reason"] = reason != nullptr ? py::object(py::str(reason)) : py::object(py::none());
    return out;
}

py::tuple grid_blocked(const py::str& entry_name, const py::args& args, const py::kwargs& kwargs) {
    grid_fast::Tuning tuning;
    bool fail_copy = false;
    astroviper::fast::Isa isa = astroviper::fast::best_isa();
    py::dict rest;
    for (const auto& [key, value] : kwargs) {
        if (py::isinstance<py::str>(key) && key.cast<std::string>() == "fail_cgk_copy") {
            fail_copy = value.cast<bool>();
        } else if (py::isinstance<py::str>(key) && key.cast<std::string>() == "isa") {
            isa = astroviper::fast::parse_isa(value.cast<std::string>());
        } else if (py::isinstance<py::str>(key) && key.cast<std::string>() == "block") {
            tuning.block = value.cast<i64>();
        } else if (py::isinstance<py::str>(key) && key.cast<std::string>() == "bands_per_thread") {
            tuning.bands_per_thread = value.cast<int>();
        } else if (py::isinstance<py::str>(key) && key.cast<std::string>() == "work_cap") {
            tuning.work_cap = value.cast<bool>();
        } else if (py::isinstance<py::str>(key) && key.cast<std::string>() == "fail_alloc") {
            tuning.fail_alloc = value.cast<bool>();
        } else if (py::isinstance<py::str>(key) &&
                   key.cast<std::string>() == "fail_thread_start") {
            tuning.fail_thread_start = value.cast<int>();
        } else {
            rest[key] = value;
        }
    }
    if (tuning.block < 0 || tuning.bands_per_thread < 1 || tuning.fail_thread_start < 0)
        throw py::value_error(
            "block must be >= 0, bands_per_thread >= 1 and fail_thread_start >= 0");
    const std::string name = entry_name.cast<std::string>();
    Entry entry;
    if (name == "anti_alias_grid") {
        entry = Entry::grid;
    } else if (name == "anti_alias_grid_uv_sampling") {
        entry = Entry::uv;
    } else if (name == "anti_alias_degrid") {
        entry = Entry::degrid;
    } else {
        throw py::value_error(
            "_grid_blocked: entry must be 'anti_alias_grid', 'anti_alias_grid_uv_sampling' or "
            "'anti_alias_degrid'");
    }
    Accepted accepted;
    grid_fast::Stats stats;
    const char* reason = accept(entry, isa, args, rest, accepted, fail_copy);
    grid_fast::Path path = grid_fast::Path::declined;
    if (reason == nullptr) {
        path = execute(accepted, tuning, &stats);
        if (path == grid_fast::Path::declined) {
            reason = stats.decline == grid_fast::Decline::thread_start ? kThreadStart : kScratch;
        }
    }
    py::dict out = stats_dict(stats, reason);
    out["isa"] = grid_fast::kernels(isa).isa;
    return py::make_tuple(path_name(path), out);
}

// The extents of `shape` (a sequence of n non-negative ints).
void extents(const py::sequence& shape, i64* out, py::ssize_t n, const char* name) {
    if (py::len(shape) != static_cast<std::size_t>(n))
        throw py::value_error(std::string(name) + " must have " + std::to_string(n) + " extents");
    for (py::ssize_t i = 0; i < n; ++i) {
        out[i] = shape[i].cast<i64>();
        if (out[i] < 0) throw py::value_error(std::string(name) + " has a negative extent");
    }
}

bool exceeds_int_entry(const py::sequence& grid_shape, const py::sequence& vis_shape,
                       const py::sequence& uvw_shape) {
    i64 grid[5], vis[4], uvw[3];
    extents(grid_shape, grid, 5, "grid_shape");
    extents(vis_shape, vis, 4, "vis_shape");
    extents(uvw_shape, uvw, 3, "uvw_shape");
    return exceeds_int(grid, vis, uvw);
}

}  // namespace

PYBIND11_MODULE(_grid_fast_ext, module) {
    module.doc() =
        "Fast anti-aliasing gridder and degridder: the reference's bits at "
        "processing_function_threads=1, declining every other call to the reference";
    // The routines that isa="best" selects in this process.
    module.attr("ISA") = grid_fast::kernels(astroviper::fast::best_isa()).isa;
    module.attr("DECLINED") = kDeclined;
    module.def("anti_alias_grid", &run<Entry::grid>,
               "anti_alias_grid(*args, isa='best', **kwargs) with the reference's arguments: adds "
               "to grid and normalization and returns 'fast', or writes nothing and returns "
               "'declined' (the caller then runs the reference). isa: the routines of the call, "
               "'best' (those of ISA) or 'generic', which give the same bits.",
               py::arg("isa") = "best");
    module.def("anti_alias_grid_uv_sampling", &run<Entry::uv>,
               "anti_alias_grid_uv_sampling(*args, isa='best', **kwargs) with the reference's "
               "arguments: adds to grid and normalization and returns 'fast', or writes nothing "
               "and returns 'declined' (the caller then runs the reference); isa as for "
               "anti_alias_grid.",
               py::arg("isa") = "best");
    module.def("anti_alias_degrid", &run<Entry::degrid>,
               "anti_alias_degrid(*args, isa='best', **kwargs) with the reference's arguments: "
               "writes vis_data and returns 'fast', or writes nothing and returns 'declined' (the "
               "caller then runs the reference); isa as for anti_alias_grid.",
               py::arg("isa") = "best");
    module.def("_grid_blocked", &grid_blocked,
               "Test entry: _grid_blocked(entry, *args, block=0, bands_per_thread=2, "
               "work_cap=True, fail_alloc=False, fail_thread_start=0, fail_cgk_copy=False, "
               "isa='best', **kwargs) runs a call of "
               "entry ('anti_alias_grid', 'anti_alias_grid_uv_sampling' or 'anti_alias_degrid') "
               "with the routines of isa "
               "through the decline rules and the fast driver, the gridders with block length "
               "`block` (0: the design's formula) and bands_per_thread bands per thread, the "
               "thread count capped by the work unless work_cap is false, a failing scratch "
               "allocation (fail_alloc), start of worker fail_thread_start or aligned copy of a "
               "misaligned cgk_1D (fail_cgk_copy) injected, and "
               "returns (path, stats); stats['reason'] names the rule a declined call breaks "
               "(None when it runs), stats['isa'] the instruction set of the routines.",
               py::arg("entry"));
    module.def("_exceeds_int", &exceeds_int_entry,
               "Test entry: _exceeds_int(grid_shape, vis_shape, uvw_shape) is the decline rule "
               "on int ranges, on shapes only: whether an extent, or a product of trailing "
               "extents of the grid (5), the normalization (the grid's first 3), the samples "
               "(n_time, n_baseline, n_vis_chan, n_pol) or uvw (3) exceeds INT_MAX.",
               py::arg("grid_shape"), py::arg("vis_shape"), py::arg("uvw_shape"));
}
