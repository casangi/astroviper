// Python entries of the fast anti-aliasing gridder and degridder.
//
// anti_alias_grid(*args, **kwargs), anti_alias_grid_uv_sampling(...) and
// anti_alias_degrid(...) take the reference's arguments and return the path
// they took: "fast" (the outputs are written) or "declined" (nothing was
// written, and the caller runs the reference binding with the same
// arguments). They never raise. In this version every call declines, so a
// selected grid=fast runs the reference.
//
// _grid_blocked(entry, *args, block=0, bands_per_thread=2, **kwargs) is a test
// entry: it runs one anti_alias_grid call with the reference's arguments
// through the fast driver with block length `block` (0: the formula of DESIGN
// section 4.1) and returns (path, stats). It takes canonical calls only (the
// reference's dtypes, shapes and layouts, maps within the grid, a kernel table
// long enough, extents within int) and raises ValueError naming the first
// argument that is not.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <climits>
#include <complex>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string>

#include "grid_fast.hpp"
#include "strict_fp.hpp"

namespace py = pybind11;

using grid_fast::i64;

namespace {

constexpr const char* kFast = "fast";
constexpr const char* kDeclined = "declined";

// The parameters of the reference's anti_alias_grid, in order
// (gridders/anti_alias_grid_cpp/python/bindings.cpp:374-389); the last two
// have defaults (0 and 1).
constexpr std::array<const char*, 16> kGridParameters = {
    "grid",       "normalization", "vis_data", "uvw",          "frequency_coord",
    "frequency_map", "time_map",   "pol_map",  "weight",       "cgk_1D",
    "n_uv",       "delta_lm",      "support",  "oversampling", "interpolation",
    "processing_function_threads"};
constexpr std::size_t kGridRequired = 14;

// The arguments matched to the parameters as pybind11 matches them, or the
// reason the reference's call would fail. Names are compared in place.
template <std::size_t N>
std::string match(const py::args& args, const py::dict& kwargs,
                  const std::array<const char*, N>& parameters, std::size_t required,
                  std::array<py::handle, N>& bound) {
    if (args.size() > N) return "too many positional arguments";
    for (std::size_t i = 0; i < args.size(); ++i) bound[i] = args[i].ptr();
    for (const auto& [key, value] : kwargs) {
        const auto* found =
            std::find_if(parameters.begin(), parameters.end(), [&](const char* name) {
                return PyUnicode_Check(key.ptr()) &&
                       PyUnicode_CompareWithASCIIString(key.ptr(), name) == 0;
            });
        if (found == parameters.end()) return "an unknown keyword argument";
        py::handle& slot = bound[static_cast<std::size_t>(found - parameters.begin())];
        if (slot) return std::string(*found) + " is given twice";
        slot = value;
    }
    for (std::size_t i = 0; i < required; ++i) {
        if (!bound[i]) return std::string(parameters[i]) + " is missing";
    }
    return "";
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
// byte order, C-contiguous.
template <typename T>
std::optional<py::array> typed(py::handle object) {
    if (!object || !py::array_t<T, py::array::c_style>::check_(object)) return std::nullopt;
    return py::reinterpret_borrow<py::array>(object);
}

bool fits_int(i64 value) {
    return value >= 0 && value <= INT_MAX;
}

// Whether the product of `values` stays within int.
bool product_fits_int(std::initializer_list<i64> values) {
    i64 product = 1;
    for (const i64 value : values) {
        if (!fits_int(value)) return false;
        if (value != 0 && product > INT_MAX / value) return false;
        product *= value;
    }
    return true;
}

// A 1-D int64 map of `length` values in [0, limit).
bool valid_map(const py::array& map, i64 length, i64 limit) {
    if (map.ndim() != 1 || map.shape(0) != length) return false;
    const auto* bytes = static_cast<const unsigned char*>(map.data());
    for (i64 i = 0; i < length; ++i) {
        i64 value;
        std::memcpy(&value, bytes + 8 * i, sizeof(value));
        if (value < 0 || value >= limit) return false;
    }
    return true;
}

// The shortest kernel table the fast path reads only inside of (DESIGN
// section 5, rule 4).
i64 table_length(int support, int oversampling, int interpolation) {
    const i64 sc = support / 2, os = oversampling;
    if (interpolation == 1) return os * (sc + 1);
    return os * sc + (os + 1) / 2 + 1;
}

// An anti_alias_grid call as the fast driver runs it, and the arrays it
// holds while it runs.
struct AcceptedGrid {
    grid_fast::GridCall call;
    std::array<py::object, 3> held;  // n_uv and delta_lm as cast, the grid
};

// A canonical anti_alias_grid call, or the reason it is not (in `why`).
std::optional<AcceptedGrid> canonical_grid(const py::args& args, const py::dict& kwargs,
                                           std::string& why) {
    std::array<py::handle, kGridParameters.size()> bound{};
    why = match(args, kwargs, kGridParameters, kGridRequired, bound);
    if (!why.empty()) return std::nullopt;

    // grid: complex64 or complex128 (the reference's .is() test), 5-D,
    // C-contiguous, writable and aligned.
    if (!py::isinstance<py::array>(bound[0])) {
        why = "grid is not an ndarray";
        return std::nullopt;
    }
    auto grid = py::reinterpret_borrow<py::array>(bound[0]);
    const bool c64 = grid.dtype().is(py::dtype::of<std::complex<float>>());
    const bool c128 = grid.dtype().is(py::dtype::of<std::complex<double>>());
    if (!(c64 || c128) || grid.ndim() != 5 || !has_flag(grid, py::array::c_style) ||
        !has_flag(grid, kNpyArrayWriteable) || !has_flag(grid, kNpyArrayAligned)) {
        why = "grid is not a writable, aligned, C-contiguous 5-D complex64 or complex128 array";
        return std::nullopt;
    }
    auto normalization = typed<double>(bound[1]);
    const auto vis = typed<std::complex<double>>(bound[2]);
    const auto uvw = typed<double>(bound[3]);
    const auto frequency_coord = typed<double>(bound[4]);
    const auto frequency_map = typed<i64>(bound[5]);
    const auto time_map = typed<i64>(bound[6]);
    const auto pol_map = typed<i64>(bound[7]);
    const auto weight = typed<double>(bound[8]);
    const auto cgk = typed<double>(bound[9]);
    if (!normalization || !vis || !uvw || !frequency_coord || !frequency_map || !time_map ||
        !pol_map || !weight || !cgk) {
        why = "an array argument does not have the reference's dtype or is not C-contiguous";
        return std::nullopt;
    }
    auto n_uv = py::array_t<i64, py::array::c_style | py::array::forcecast>::ensure(bound[10]);
    auto delta_lm =
        py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(bound[11]);
    if (!n_uv || !delta_lm || delta_lm.ndim() != 1 || delta_lm.size() < 2) {
        PyErr_Clear();
        why = "n_uv or delta_lm";
        return std::nullopt;
    }
    int ints[4] = {0, 0, 0, 1};  // support, oversampling, interpolation, threads
    for (int i = 0; i < 4; ++i) {
        if (!bound[12 + i]) continue;
        try {
            ints[i] = py::cast<int>(bound[12 + i]);
        } catch (const py::cast_error&) {
            why = std::string(kGridParameters[12 + i]) + " is not an int";
            return std::nullopt;
        }
    }
    const auto [support, oversampling, interpolation, threads] = ints;

    // The shapes: the reference's checks and the ones it leaves out.
    const i64 m_time = grid.shape(0), m_chan = grid.shape(1), m_pol = grid.shape(2),
              m_u = grid.shape(3), m_v = grid.shape(4);
    if (normalization->ndim() != 3 || normalization->shape(0) != m_time ||
        normalization->shape(1) != m_chan || normalization->shape(2) != m_pol ||
        !has_flag(*normalization, kNpyArrayWriteable) ||
        !has_flag(*normalization, kNpyArrayAligned)) {
        why = "normalization is not a writable, aligned array of shape grid.shape[:3]";
        return std::nullopt;
    }
    if (uvw->ndim() != 3 || uvw->shape(2) != 3) {
        why = "uvw is not (n_time, n_baseline, 3)";
        return std::nullopt;
    }
    const i64 n_time = uvw->shape(0), n_baseline = uvw->shape(1);
    if (frequency_map->ndim() != 1 || pol_map->ndim() != 1) {
        why = "frequency_map or pol_map is not 1-D";
        return std::nullopt;
    }
    const i64 n_chan = frequency_map->shape(0), n_pol = pol_map->shape(0);
    const auto rows_shape = [&](const py::array& a) {
        return a.ndim() == 4 && a.shape(0) == n_time && a.shape(1) == n_baseline &&
               a.shape(2) == n_chan && a.shape(3) == n_pol;
    };
    if (!rows_shape(*vis) || !rows_shape(*weight)) {
        why = "vis_data or weight is not (n_time, n_baseline, n_chan, n_pol)";
        return std::nullopt;
    }
    if (frequency_coord->ndim() != 1 || frequency_coord->shape(0) != n_chan) {
        why = "frequency_coord is not (n_chan,)";
        return std::nullopt;
    }
    if (!product_fits_int({m_time, m_chan, m_pol, m_u, m_v}) ||
        !product_fits_int({n_time, n_baseline, n_chan, n_pol}) ||
        !product_fits_int({n_time, n_baseline, 3})) {
        why = "an extent or a size exceeds int";
        return std::nullopt;
    }
    if (!valid_map(*frequency_map, n_chan, m_chan) || !valid_map(*time_map, n_time, m_time) ||
        !valid_map(*pol_map, n_pol, m_pol)) {
        why = "a map has another length or a value outside the grid";
        return std::nullopt;
    }
    if (support < 1 || support > grid_fast::kMaxSupport || oversampling < 1 ||
        oversampling > (1 << 20)) {
        why = "support or oversampling outside the fast path's limits";
        return std::nullopt;
    }
    if (cgk->ndim() != 1 || cgk->shape(0) < table_length(support, oversampling, interpolation) ||
        !has_flag(*cgk, kNpyArrayAligned)) {
        why = "cgk_1D is not an aligned 1-D table long enough";
        return std::nullopt;
    }

    const auto bytes = [](const py::array& a) {
        return static_cast<const unsigned char*>(a.data());
    };
    const auto* dlm = static_cast<const double*>(delta_lm.data());
    grid_fast::GridCall call{};
    call.grid = grid.mutable_data();
    call.grid_type = c64 ? grid_fast::Element::complex64 : grid_fast::Element::complex128;
    call.normalization = static_cast<double*>(normalization->mutable_data());
    call.vis = bytes(*vis);
    call.uvw = bytes(*uvw);
    call.frequency_coord = bytes(*frequency_coord);
    call.frequency_map = bytes(*frequency_map);
    call.time_map = bytes(*time_map);
    call.pol_map = bytes(*pol_map);
    call.weight = bytes(*weight);
    call.cgk_1D = static_cast<const double*>(cgk->data());
    call.m_time = m_time;
    call.m_chan = m_chan;
    call.m_pol = m_pol;
    call.m_u = m_u;
    call.m_v = m_v;
    call.n_time = n_time;
    call.n_baseline = n_baseline;
    call.n_chan = n_chan;
    call.n_pol = n_pol;
    call.delta_l = dlm[0];
    call.delta_m = dlm[1];
    call.support = support;
    call.oversampling = oversampling;
    call.interpolation = interpolation;
    call.threads = threads;
    return AcceptedGrid{call, {std::move(n_uv), std::move(delta_lm), grid}};
}

py::dict stats_dict(const grid_fast::Stats& stats) {
    py::dict out;
    out["threads"] = stats.threads;
    out["R"] = stats.block;
    out["blocks"] = stats.blocks;
    out["bands"] = stats.bands;
    out["scratch_bytes"] = stats.scratch_bytes;
    out["phase_a_ns"] = stats.phase_a_ns;
    out["phase_b_ns"] = stats.phase_b_ns;
    out["norm_ns"] = stats.norm_ns;
    return out;
}

const char* path_name(grid_fast::Path path) {
    return path == grid_fast::Path::fast ? kFast : kDeclined;
}

py::str declined(const py::args&, const py::kwargs&) {
    return kDeclined;
}

py::tuple grid_blocked(const py::str& entry, const py::args& args, const py::kwargs& kwargs) {
    grid_fast::Tuning tuning;
    py::dict rest;
    for (const auto& [key, value] : kwargs) {
        if (py::isinstance<py::str>(key) && key.cast<std::string>() == "block") {
            tuning.block = value.cast<i64>();
        } else if (py::isinstance<py::str>(key) && key.cast<std::string>() == "bands_per_thread") {
            tuning.bands_per_thread = value.cast<int>();
        } else {
            rest[key] = value;
        }
    }
    if (tuning.block < 0 || tuning.bands_per_thread < 1)
        throw py::value_error("block must be >= 0 and bands_per_thread >= 1");
    if (entry.cast<std::string>() != "anti_alias_grid")
        throw py::value_error("_grid_blocked: entry must be 'anti_alias_grid'");
    std::string why;
    const std::optional<AcceptedGrid> accepted = canonical_grid(args, rest, why);
    if (!accepted) throw py::value_error("_grid_blocked: not a canonical call: " + why);
    grid_fast::Stats stats;
    grid_fast::Path path;
    {
        py::gil_scoped_release release;
        path = grid_fast::grid_call(accepted->call, tuning, &stats);
    }
    return py::make_tuple(path_name(path), stats_dict(stats));
}

}  // namespace

PYBIND11_MODULE(_grid_fast_ext, module) {
    module.doc() =
        "Fast anti-aliasing gridder and degridder: the reference's bits at "
        "processing_function_threads=1, declining every other call to the reference";
    module.attr("ISA") = grid_fast::kernels().isa;  // chosen once, at this import
    module.attr("DECLINED") = kDeclined;
    module.def("anti_alias_grid", &declined,
               "anti_alias_grid(*args, **kwargs) with the reference's arguments: returns "
               "'declined' (nothing written; the caller runs the reference).");
    module.def("anti_alias_grid_uv_sampling", &declined,
               "anti_alias_grid_uv_sampling(*args, **kwargs) with the reference's arguments: "
               "returns 'declined' (nothing written; the caller runs the reference).");
    module.def("anti_alias_degrid", &declined,
               "anti_alias_degrid(*args, **kwargs) with the reference's arguments: returns "
               "'declined' (nothing written; the caller runs the reference).");
    module.def("_grid_blocked", &grid_blocked,
               "Test entry: _grid_blocked('anti_alias_grid', *args, block=0, "
               "bands_per_thread=2, **kwargs) runs a canonical anti_alias_grid call through "
               "the fast driver with block length `block` (0: the design's formula) and "
               "returns (path, stats); raises ValueError for any other call.",
               py::arg("entry"));
}
