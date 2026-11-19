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
// entry: it runs one call of `entry` ("anti_alias_grid",
// "anti_alias_grid_uv_sampling" or "anti_alias_degrid") with the reference's
// arguments through the fast driver, the gridders with block length `block`
// (0: the formula of DESIGN section 4.1), and returns (path, stats). It takes
// canonical calls only (the reference's dtypes, shapes and layouts, or a
// complex64 vis_data of anti_alias_grid, which the driver widens exactly as
// it reads it: user decision U3; maps within the grid, a kernel table long
// enough, extents within int) and raises ValueError naming the first argument
// that is not.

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

// The arguments matched to the parameters as pybind11 matches them, or the
// reason the reference's call would fail. Names are compared in place.
std::string match(const py::args& args, const py::dict& kwargs, const Layout& layout,
                  std::array<py::handle, kMaxParameters>& bound) {
    if (args.size() > layout.count) return "too many positional arguments";
    for (std::size_t i = 0; i < args.size(); ++i) bound[i] = args[i].ptr();
    const char* const* names = layout.names;
    for (const auto& [key, value] : kwargs) {
        const char* const* found = std::find_if(names, names + layout.count, [&](const char* name) {
            return PyUnicode_Check(key.ptr()) &&
                   PyUnicode_CompareWithASCIIString(key.ptr(), name) == 0;
        });
        if (found == names + layout.count) return "an unknown keyword argument";
        py::handle& slot = bound[static_cast<std::size_t>(found - names)];
        if (slot) return std::string(*found) + " is given twice";
        slot = value;
    }
    for (std::size_t i = 0; i < layout.required; ++i) {
        if (!bound[i]) return std::string(names[i]) + " is missing";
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

// An argument the reference takes as an untyped py::array and dispatches on
// (grid, and the degrid's vis_data): its element type when its dtype is
// NumPy's native complex64 or complex128 (the reference's .is() test), else
// none.
std::optional<grid_fast::Element> complex_type(const py::array& array) {
    if (array.dtype().is(py::dtype::of<std::complex<float>>()))
        return grid_fast::Element::complex64;
    if (array.dtype().is(py::dtype::of<std::complex<double>>()))
        return grid_fast::Element::complex128;
    return std::nullopt;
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

// A call as the fast drivers run it (grid for the two gridder entries, degrid
// for the degrid), and the arrays it holds while it runs.
struct Accepted {
    Entry entry;
    grid_fast::GridCall grid{};
    grid_fast::DegridCall degrid{};
    std::array<py::object, 2> held;  // n_uv and delta_lm as cast
};

// A canonical call of `entry`, or the reason it is not (in `why`).
std::optional<Accepted> canonical(Entry entry, const py::args& args, const py::dict& kwargs,
                                  std::string& why) {
    const Layout at = layout_of(entry);
    std::array<py::handle, kMaxParameters> bound{};
    why = match(args, kwargs, at, bound);
    if (!why.empty()) return std::nullopt;
    const bool gridder = entry != Entry::degrid;
    const auto arg = [&bound](int index) { return bound[static_cast<std::size_t>(index)]; };

    // grid: complex64 or complex128 (the reference's .is() test), 5-D,
    // C-contiguous; the gridders write it: writable and aligned (the
    // reference's atomics). The degrid reads it by memcpy, at any alignment.
    if (!py::isinstance<py::array>(bound[0])) {
        why = "grid is not an ndarray";
        return std::nullopt;
    }
    auto grid = py::reinterpret_borrow<py::array>(bound[0]);
    const std::optional<grid_fast::Element> grid_type = complex_type(grid);
    if (!grid_type || grid.ndim() != 5 || !has_flag(grid, py::array::c_style) ||
        (gridder && (!has_flag(grid, kNpyArrayWriteable) || !has_flag(grid, kNpyArrayAligned)))) {
        why = gridder ? "grid is not a writable, aligned, C-contiguous 5-D complex64 or "
                        "complex128 array"
                      : "grid is not a C-contiguous 5-D complex64 or complex128 array";
        return std::nullopt;
    }

    // vis_data: anti_alias_grid's is complex128 (array_t<complex<double>,
    // c_style>), or complex64 (U3: widened exactly as it is read); the
    // degrid's is complex64 or complex128 (the .is() test), C-contiguous and
    // writable, at any alignment.
    std::optional<py::array> vis;
    grid_fast::Element vis_type = grid_fast::Element::complex128;
    if (entry == Entry::grid) {
        vis = typed<std::complex<double>>(arg(at.vis));
        if (!vis) {
            vis = typed<std::complex<float>>(arg(at.vis));
            vis_type = grid_fast::Element::complex64;
        }
    } else if (entry == Entry::degrid && py::isinstance<py::array>(arg(at.vis))) {
        auto array = py::reinterpret_borrow<py::array>(arg(at.vis));
        const std::optional<grid_fast::Element> type = complex_type(array);
        if (type && has_flag(array, py::array::c_style) && has_flag(array, kNpyArrayWriteable)) {
            vis = array;
            vis_type = *type;
        }
    }
    if (entry != Entry::uv && !vis) {
        why = "vis_data does not have a dtype the fast path takes, is not C-contiguous or (degrid) "
              "is not writable";
        return std::nullopt;
    }

    std::optional<py::array> normalization, weight;
    if (gridder) {
        normalization = typed<double>(arg(at.normalization));
        weight = typed<double>(arg(at.weight));
    }
    const auto uvw = typed<double>(arg(at.uvw));
    const auto frequency_coord = typed<double>(arg(at.uvw + 1));
    const auto frequency_map = typed<i64>(arg(at.uvw + 2));
    const auto time_map = typed<i64>(arg(at.uvw + 3));
    const auto pol_map = typed<i64>(arg(at.uvw + 4));
    const auto cgk = typed<double>(arg(at.cgk));
    if ((gridder && (!normalization || !weight)) || !uvw || !frequency_coord || !frequency_map ||
        !time_map || !pol_map || !cgk) {
        why = "an array argument does not have the reference's dtype or is not C-contiguous";
        return std::nullopt;
    }
    auto n_uv =
        py::array_t<i64, py::array::c_style | py::array::forcecast>::ensure(arg(at.cgk + 1));
    auto delta_lm =
        py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(arg(at.cgk + 2));
    if (!n_uv || !delta_lm || delta_lm.ndim() != 1 || delta_lm.size() < 2) {
        PyErr_Clear();
        why = "n_uv or delta_lm";
        return std::nullopt;
    }
    int ints[4] = {0, 0, 0, 1};  // support, oversampling, interpolation, threads
    for (int i = 0; i < 4; ++i) {
        const py::handle given = arg(at.cgk + 3 + i);
        if (!given) continue;
        try {
            ints[i] = py::cast<int>(given);
        } catch (const py::cast_error&) {
            why = std::string(at.names[at.cgk + 3 + i]) + " is not an int";
            return std::nullopt;
        }
    }
    const auto [support, oversampling, interpolation, threads] = ints;

    // The shapes: the reference's checks and the ones it leaves out.
    const i64 m_time = grid.shape(0), m_chan = grid.shape(1), m_pol = grid.shape(2),
              m_u = grid.shape(3), m_v = grid.shape(4);
    if (gridder && (normalization->ndim() != 3 || normalization->shape(0) != m_time ||
                    normalization->shape(1) != m_chan || normalization->shape(2) != m_pol ||
                    !has_flag(*normalization, kNpyArrayWriteable) ||
                    !has_flag(*normalization, kNpyArrayAligned))) {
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
    if ((vis && !rows_shape(*vis)) || (weight && !rows_shape(*weight))) {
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
    Accepted accepted{entry, {}, {}, {std::move(n_uv), std::move(delta_lm)}};
    if (gridder) {
        grid_fast::GridCall& call = accepted.grid;
        call.grid = grid.mutable_data();
        call.grid_type = *grid_type;
        call.normalization = static_cast<double*>(normalization->mutable_data());
        call.vis = vis ? bytes(*vis) : nullptr;
        call.vis_type = vis_type;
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
    } else {
        grid_fast::DegridCall& call = accepted.degrid;
        call.grid = grid.data();
        call.grid_type = *grid_type;
        call.vis = vis->mutable_data();
        call.vis_type = vis_type;
        call.uvw = bytes(*uvw);
        call.frequency_coord = bytes(*frequency_coord);
        call.frequency_map = bytes(*frequency_map);
        call.time_map = bytes(*time_map);
        call.pol_map = bytes(*pol_map);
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
    }
    return accepted;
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

py::tuple grid_blocked(const py::str& entry_name, const py::args& args, const py::kwargs& kwargs) {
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
    std::string why;
    const std::optional<Accepted> accepted = canonical(entry, args, rest, why);
    if (!accepted) throw py::value_error("_grid_blocked: not a canonical call: " + why);
    grid_fast::Stats stats;
    grid_fast::Path path;
    {
        py::gil_scoped_release release;
        switch (entry) {
            case Entry::grid:
                path = grid_fast::grid_call(accepted->grid, tuning, &stats);
                break;
            case Entry::uv:
                path = grid_fast::uv_call(accepted->grid, tuning, &stats);
                break;
            case Entry::degrid:
            default:
                path = grid_fast::degrid_call(accepted->degrid, tuning, &stats);
                break;
        }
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
               "Test entry: _grid_blocked(entry, *args, block=0, bands_per_thread=2, **kwargs) "
               "runs a canonical call of entry ('anti_alias_grid', "
               "'anti_alias_grid_uv_sampling' or 'anti_alias_degrid'; a complex64 vis_data of "
               "anti_alias_grid is widened exactly as it is read) through the fast driver, the "
               "gridders with block length `block` (0: the design's formula), and returns "
               "(path, stats); raises ValueError for any other call.",
               py::arg("entry"));
}
