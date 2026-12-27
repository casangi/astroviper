// Python entries of the fast DFT imager (_dft_image_fast_ext).
//
// dft_image(*args, isa="best", **kwargs) and dft_image_uv_sampling(*args,
// isa="best", **kwargs) take the reference's arguments and return the path
// they took: "I" or "X" (engine IR or engine XA wrote the image and the
// normalization) or "declined" (nothing was written, and the caller runs the
// reference binding with the same arguments). isa names the routines
// (dft_image_fast.hpp):
// "best" or "generic", which give the same bits; any other value raises
// ValueError. For their other arguments they never raise: they decline every
// call that the reference binding would not run exactly as given, so that
// pybind11's conversions, the defaults and every error message stay the
// reference's (accept, below, with fast/common/pyaccept.hpp):
//
// * argument names, as pybind11 binds them to the reference's parameters;
// * types and layouts: an array the reference would convert (another dtype,
//   a list, a non-contiguous or byte-swapped array) or reject (it takes
//   vis_data and weight in single or double precision with any strides), an
//   image or
//   normalization that is not an ndarray, or a processing_function_threads
//   that pybind11 cannot convert to int;
// * the reference binding's checks (check_image, visibility_shape, the weight
//   shape, the frequency length, require_map, require_direction_cosines, the
//   image dtype), as predicates;
// * an image or normalization sharing memory with the other or with an input.
//
// vis_data and weight are read in place, in double precision
// (sample_view.hpp). Another misaligned input, which the reference reads in
// place (Dask hands its workers arrays at arbitrary offsets), is read through
// an aligned copy of its bytes; the image and the normalization are read and
// written in place at any alignment. The domain's checks of the values and the path are decided
// in C++ (src/dft_image.cpp), without the GIL, before anything is written.
//
// The private entries (decide, pack, image_part, image, cos_sin_turns, core)
// serve the module's private Python functions, its tests and the GPU imager.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <array>
#include <complex>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "array_dtype.hpp"
#include "dft_image_fast.hpp"
#include "isa.hpp"
#include "pyaccept.hpp"
#include "strict_fp.hpp"

namespace py = pybind11;
namespace pa = astroviper::fast::pyaccept;

using dft_image_fast::Call;
using dft_image_fast::Core;
using dft_image_fast::Decision;
using dft_image_fast::Element;
using dft_image_fast::Engine;
using dft_image_fast::Entry;
using dft_image_fast::i64;
using dft_image_fast::Isa;
using dft_image_fast::Knobs;
using dft_image_fast::Path;
using dft_image_fast::Reason;
using dft_image_fast::XaTables;

namespace {

constexpr const char* kIr = "I";
constexpr const char* kXa = "X";
constexpr const char* kDeclined = "declined";

// The reference's parameters, in order; the last one has a default (1).
constexpr std::array<const char*, 12> kImageParameters = {
    "image",  "normalization", "vis_data", "uvw", "frequency_coord", "frequency_map",
    "time_map", "pol_map",     "weight",   "l",   "m",               "processing_function_threads"};
constexpr std::array<const char*, 11> kUvParameters = {
    "image",    "normalization", "uvw", "frequency_coord", "frequency_map", "time_map",
    "pol_map",  "weight",        "l",   "m",               "processing_function_threads"};

Entry parse_entry(const std::string& name) {
    if (name == "dft_image") return Entry::image;
    if (name == "dft_image_uv_sampling") return Entry::uv_sampling;
    throw std::invalid_argument("entry='" + name +
                                "': expected 'dft_image' or 'dft_image_uv_sampling'");
}

// The isa option of the entries: "best" (best_isa()) or "generic", else
// std::invalid_argument (ValueError), the fast modules' parse_isa (isa.hpp).
using astroviper::fast::parse_isa;

// The engine option: "auto" or "I" for decide and image_part (the GPU
// imager's), and also "X" for the tests' image entry (xa).
Engine parse_engine(const std::string& engine, bool xa = false) {
    if (engine == "auto") return Engine::automatic;
    if (engine == "I") return Engine::ir;
    if (xa && engine == "X") return Engine::xa;
    if (xa) {
        throw std::invalid_argument("engine='" + engine +
                                    "': expected 'auto' (the routing rule), 'I' (engine IR) or "
                                    "'X' (engine XA)");
    }
    throw std::invalid_argument("engine='" + engine +
                                "': expected 'auto' (the routing rule) or 'I' (engine IR)");
}

// The work-cutting options of the private image entry (dft_image_fast.hpp,
// Knobs), none of which changes a bit; 0 and "auto" are the production rule.
Knobs parse_knobs(i64 band_rows, i64 block, bool share_chains, i64 c_tile,
                  const std::string& core) {
    using dft_image_fast::kMaxBandRows;
    using dft_image_fast::kMaxBlock;
    using dft_image_fast::kMaxColumnVectors;
    if (band_rows != 0 && (band_rows < 4 || band_rows > kMaxBandRows || band_rows % 4 != 0))
        throw std::invalid_argument("band_rows=" + std::to_string(band_rows) +
                                    ": expected 0 (the production rule) or a multiple of 4 "
                                    "from 4 to 64");
    if (block < 0 || block > kMaxBlock)
        throw std::invalid_argument("block=" + std::to_string(block) +
                                    ": expected 0 (the production block, 64 samples) or a "
                                    "sample count from 1 to 64");
    if (c_tile < 0 || c_tile > kMaxColumnVectors)
        throw std::invalid_argument("c_tile=" + std::to_string(c_tile) +
                                    ": expected 0 (the production rule) or a column range of "
                                    "1 to 64 vectors of 4 columns");
    Core evaluation;
    if (core == "auto") {
        evaluation = Core::automatic;
    } else if (core == "full") {
        evaluation = Core::full;
    } else {
        throw std::invalid_argument("core='" + core +
                                    "': expected 'auto' (the reduction-free core on the "
                                    "small-angle tiles) or 'full' (the full cos_sin_of_turns)");
    }
    // c_tile: engine IR's column ranges (vectors) and engine XA's C tile
    // (classes), whichever engine the call takes
    return {band_rows, block, share_chains, c_tile, evaluation, c_tile};
}

// Engine XA's tables option of the private image entry (Knobs::xa_tables).
XaTables parse_tables(const std::string& tables) {
    if (tables == "auto") return XaTables::automatic;
    if (tables == "unit") return XaTables::unit;
    if (tables == "shared") return XaTables::shared;
    throw std::invalid_argument("tables='" + tables +
                                "': expected 'auto' (the production rule), 'unit' (each unit "
                                "its own tables) or 'shared' (once per plane and block)");
}

const char* path_name(Path path) {
    switch (path) {
        case Path::ir:
            return kIr;
        case Path::xa:
            return kXa;
        case Path::declined:
            return kDeclined;
    }
    return kDeclined;
}

const char* reason_name(Reason reason) {
    switch (reason) {
        case Reason::none:
            return nullptr;
        case Reason::args:
            return "args";
        case Reason::overlap:
            return "overlap";
        case Reason::empty:
            return "empty";
        case Reason::range:
            return "range";
        case Reason::values:
            return "values";
        case Reason::resources:
            return "resources";
    }
    return "args";
}

// The image's element type as the reference binding dispatches it.
std::optional<Element> image_element(const py::array& image, Entry entry) {
    const py::dtype dtype = image.dtype();
    if (dtype.equal(py::dtype::of<double>())) return Element::float64;
    if (dtype.equal(py::dtype::of<float>())) return Element::float32;
    if (entry == Entry::uv_sampling) return std::nullopt;
    if (dtype.equal(py::dtype::of<std::complex<double>>())) return Element::complex128;
    if (dtype.equal(py::dtype::of<std::complex<float>>())) return Element::complex64;
    return std::nullopt;
}

// A call as the fast imager runs it: its view, and the arrays that may be
// aligned copies of misaligned ones, held while it runs.
struct Accepted {
    Call call;
    std::array<py::array, 7> inputs;  // uvw, frequency_coord, the 3 maps, l, m
};

// The call as the fast imager runs it, or why it declines before the
// decision on the samples (Reason::args or Reason::overlap).
std::pair<std::optional<Accepted>, Reason> accept(Entry entry, const py::tuple& args,
                                                  const py::dict& kwargs) {
    const std::pair<std::optional<Accepted>, Reason> args_declined{std::nullopt, Reason::args};
    const bool image_entry = entry == Entry::image;
    const char* const* names = image_entry ? kImageParameters.data() : kUvParameters.data();
    const std::size_t n = image_entry ? kImageParameters.size() : kUvParameters.size();
    std::array<py::handle, kImageParameters.size()> bound{};
    if (!pa::match(names, n, n - 1, args, kwargs, bound.data())) return args_declined;
    const std::size_t o = image_entry ? 1 : 0;  // the position of uvw is 2 + o

    // The outputs: ndarrays (the reference's py::array would convert anything else).
    if (!py::isinstance<py::array>(bound[0]) || !py::isinstance<py::array>(bound[1]))
        return args_declined;
    auto image = py::reinterpret_borrow<py::array>(bound[0]);
    auto normalization = py::reinterpret_borrow<py::array>(bound[1]);
    // The typed arguments: uvw is .noconvert() (the reference rejects another),
    // the others it would convert into copies.
    std::optional<py::array> vis;
    if (image_entry) {
        vis = pa::samples<std::complex<float>, std::complex<double>>(bound[2]);
        if (!vis) return args_declined;
    }
    const std::optional<py::array> uvw = pa::typed<double>(bound[2 + o]);
    const std::optional<py::array> frequency = pa::typed<double>(bound[3 + o]);
    const std::optional<py::array> frequency_map = pa::typed<i64>(bound[4 + o]);
    const std::optional<py::array> time_map = pa::typed<i64>(bound[5 + o]);
    const std::optional<py::array> pol_map = pa::typed<i64>(bound[6 + o]);
    const std::optional<py::array> weight = pa::samples<float, double>(bound[7 + o]);
    const std::optional<py::array> l = pa::typed<double>(bound[8 + o]);
    const std::optional<py::array> m = pa::typed<double>(bound[9 + o]);
    if (!uvw || !frequency || !frequency_map || !time_map || !pol_map || !weight || !l || !m)
        return args_declined;
    int threads = 1;
    if (bound[10 + o]) {
        const std::optional<int> value = pa::int_argument(bound[10 + o]);
        if (!value) return args_declined;
        threads = *value;
    }

    // check_image of the reference binding.
    if (image.ndim() != 5) return args_declined;
    if (normalization.ndim() != 3 || normalization.shape(0) != image.shape(0) ||
        normalization.shape(1) != image.shape(1) || normalization.shape(2) != image.shape(2))
        return args_declined;
    if (!pa::c_contiguous(image) || !pa::c_contiguous(normalization)) return args_declined;
    if (!image.writeable() || !normalization.writeable()) return args_declined;
    if (!normalization.dtype().equal(py::dtype::of<double>())) return args_declined;
    // visibility_shape and the weight's shape.
    const py::array& data = image_entry ? *vis : *weight;
    if (uvw->ndim() != 3 || uvw->shape(2) != 3 || data.ndim() != 4 ||
        data.shape(0) != uvw->shape(0) || data.shape(1) != uvw->shape(1))
        return args_declined;
    if (weight->ndim() != 4) return args_declined;
    for (int axis = 0; axis < 4; ++axis) {
        if (weight->shape(axis) != data.shape(axis)) return args_declined;
    }
    const py::ssize_t n_time = data.shape(0), n_baseline = data.shape(1),
                      n_vis_chan = data.shape(2), n_pol = data.shape(3);
    const py::ssize_t m_time = image.shape(0), m_chan = image.shape(1), m_pol = image.shape(2),
                      n_l = image.shape(3), n_m = image.shape(4);
    if (frequency->ndim() != 1 || frequency->shape(0) != n_vis_chan) return args_declined;
    const std::optional<Element> element = image_element(image, entry);
    if (!element) return args_declined;

    // The checks of the values, which are read through aligned arrays.
    std::array<py::array, 7> inputs = {*uvw,     *frequency, *frequency_map, *time_map,
                                       *pol_map, *l,         *m};
    for (py::array& input : inputs) {
        std::optional<py::array> copy = pa::aligned(input);
        if (!copy) return args_declined;
        input = std::move(*copy);
    }
    const auto& [uvw_in, frequency_in, frequency_map_in, time_map_in, pol_map_in, l_in, m_in] =
        inputs;
    if (!pa::valid_map(frequency_map_in, n_vis_chan, m_chan) ||
        !pa::valid_map(time_map_in, n_time, m_time) || !pa::valid_map(pol_map_in, n_pol, m_pol) ||
        !pa::valid_direction_cosines(l_in, m_in, n_l, n_m))
        return args_declined;

    // An output that shares bytes with the other or with an input (as given).
    const std::array<const py::array*, 8> read = {&*uvw,     &*frequency, &*frequency_map,
                                                  &*time_map, &*pol_map,   &*weight,
                                                  &*l,        &*m};
    if (pa::overlaps(image, normalization)) return {std::nullopt, Reason::overlap};
    for (const py::array* output : {&image, &normalization}) {
        if (vis && pa::overlaps(*output, *vis)) return {std::nullopt, Reason::overlap};
        for (const py::array* input : read) {
            if (pa::overlaps(*output, *input)) return {std::nullopt, Reason::overlap};
        }
    }

    const std::array<py::ssize_t, 4> samples{n_time, n_baseline, n_vis_chan, n_pol};
    const Call call{entry,
                    *element,
                    image.mutable_data(),
                    normalization.mutable_data(),
                    vis ? astroviper::complex_samples(*vis, samples, "vis_data")
                        : astroviper::ComplexSamples{},
                    static_cast<const double*>(uvw_in.data()),
                    static_cast<const double*>(frequency_in.data()),
                    static_cast<const i64*>(frequency_map_in.data()),
                    static_cast<const i64*>(time_map_in.data()),
                    static_cast<const i64*>(pol_map_in.data()),
                    astroviper::real_samples(*weight, samples, "weight"),
                    static_cast<const double*>(l_in.data()),
                    static_cast<const double*>(m_in.data()),
                    m_time,
                    m_chan,
                    m_pol,
                    n_l,
                    n_m,
                    n_time,
                    n_baseline,
                    n_vis_chan,
                    n_pol,
                    threads};
    return {Accepted{call, std::move(inputs)}, Reason::none};
}

py::str image_entry(Entry entry, const py::args& args, const std::string& isa,
                    const py::kwargs& kwargs) {
    const Isa routines = parse_isa(isa);
    const auto [accepted, reason] = accept(entry, args, kwargs);
    if (!accepted) return kDeclined;
    const Call& call = accepted->call;
    Path path;
    {
        py::gil_scoped_release release;
        path = dft_image_fast::run(call, Engine::automatic, routines, {0, call.n_l, true});
    }
    return path_name(path);
}  // the inputs (and their aligned copies) are released here, with the GIL

py::tuple decide_entry(const std::string& entry, const py::tuple& args, const py::dict& kwargs,
                       const std::string& engine) {
    const Entry which = parse_entry(entry);
    const Engine selected = parse_engine(engine);
    const auto [accepted, reason] = accept(which, args, kwargs);
    Decision d{Path::declined, reason, 0, 0, 0, 0.0};
    if (accepted) {
        py::gil_scoped_release release;
        d = dft_image_fast::decide(accepted->call, selected, nullptr);
    }
    py::dict info;
    const bool taken = d.path != Path::declined;
    info["engine"] = taken ? py::object(py::str(path_name(d.path))) : py::object(py::none());
    info["F"] = taken ? py::object(py::float_(d.fold)) : py::object(py::none());
    info["samples"] = taken ? py::object(py::int_(d.n_samples)) : py::object(py::none());
    info["planes_with_samples"] =
        taken ? py::object(py::int_(d.planes_with_samples)) : py::object(py::none());
    info["small_angle_tiles"] =
        taken ? py::object(py::int_(d.small_angle_tiles)) : py::object(py::none());
    const char* why = reason_name(d.reason);
    info["reason"] = why != nullptr ? py::object(py::str(why)) : py::object(py::none());
    return py::make_tuple(path_name(d.path), info);
}

py::object pack_entry(const std::string& entry, const py::tuple& args, const py::dict& kwargs,
                      bool write_normalization) {
    const Entry which = parse_entry(entry);
    const auto [accepted, reason] = accept(which, args, kwargs);
    if (!accepted) return py::none();
    const Call& call = accepted->call;
    py::array_t<i64> plane_start(call.m_time * call.m_chan + 1);
    Decision d;
    {
        py::gil_scoped_release release;
        d = dft_image_fast::decide(call, Engine::automatic, plane_start.mutable_data());
    }
    if (d.path == Path::declined) return py::none();
    const py::ssize_t components = which == Entry::image ? 2 : 1;
    py::array_t<double> u(d.n_samples), v(d.n_samples), w(d.n_samples);
    // one integer type for the shape's braced list: int64_t is long on Linux but long long on macOS
    py::array_t<double> values(py::array::ShapeContainer{static_cast<py::ssize_t>(d.n_samples),
                                                         static_cast<py::ssize_t>(call.n_pol), components});
    {
        py::gil_scoped_release release;
        dft_image_fast::pack(call, plane_start.data(), u.mutable_data(), v.mutable_data(),
                             w.mutable_data(), values.mutable_data(), write_normalization);
    }
    return py::make_tuple(plane_start, u, v, w, values);
}

py::str image_part_entry(const std::string& entry, const py::tuple& args, const py::dict& kwargs,
                         i64 row_begin, i64 row_end, bool write_normalization,
                         const std::string& engine, const std::string& isa) {
    const Entry which = parse_entry(entry);
    const Engine selected = parse_engine(engine);
    const Isa routines = parse_isa(isa);
    const std::string rows =
        "rows=(" + std::to_string(row_begin) + ", " + std::to_string(row_end) + ")";
    if (row_begin < 0 || row_begin % 4 != 0 || row_end < row_begin)
        throw std::invalid_argument(rows + ": expected (r0, r1) with 0 <= r0 <= r1 and r0 a "
                                           "multiple of 4 (a reference tile's first row)");
    const auto [accepted, reason] = accept(which, args, kwargs);
    if (!accepted) return kDeclined;
    const Call& call = accepted->call;
    if (row_end > call.n_l)
        throw std::invalid_argument(rows + ": r1 is beyond the image's " +
                                    std::to_string(call.n_l) + " rows");
    Path path;
    {
        py::gil_scoped_release release;
        path = dft_image_fast::run(call, selected, routines,
                                   {row_begin, row_end, write_normalization});
    }
    return path_name(path);
}

py::str image_knobs_entry(const std::string& entry, const py::tuple& args, const py::dict& kwargs,
                          const std::string& engine, i64 band_rows, i64 block, bool share_chains,
                          i64 c_tile, const std::string& core, const std::string& isa,
                          const std::string& tables, i64 units) {
    const Entry which = parse_entry(entry);
    const Engine selected = parse_engine(engine, true);
    Knobs knobs = parse_knobs(band_rows, block, share_chains, c_tile, core);
    knobs.xa_tables = parse_tables(tables);
    if (units < 0 || units > dft_image_fast::kXaMaxUnitsPerWorker)
        throw std::invalid_argument("units=" + std::to_string(units) +
                                    ": expected 0 (the production rule) or 1 to 64 units per "
                                    "worker");
    knobs.xa_units = units;
    const Isa routines = parse_isa(isa);
    const auto [accepted, reason] = accept(which, args, kwargs);
    if (!accepted) return kDeclined;
    const Call& call = accepted->call;
    Path path;
    {
        py::gil_scoped_release release;
        path = dft_image_fast::run(call, selected, routines, {0, call.n_l, true}, knobs);
    }
    return path_name(path);
}

// (cos, sin) of 2 pi turns by the vector cos_sin_of_turns of isa's routines,
// or by its reduction-free core.
py::tuple turns_entry(py::array_t<double, py::array::c_style | py::array::forcecast> turns,
                      const std::string& isa, bool core) {
    const dft_image_fast::Kernels& routines = dft_image_fast::kernels(parse_isa(isa));
    py::array_t<double> cos_values(turns.size());
    py::array_t<double> sin_values(turns.size());
    (core ? routines.core : routines.cos_sin_turns)(turns.data(), static_cast<i64>(turns.size()),
                                                    cos_values.mutable_data(),
                                                    sin_values.mutable_data());
    return py::make_tuple(cos_values, sin_values);
}

}  // namespace

PYBIND11_MODULE(_dft_image_fast_ext, module) {
    module.doc() =
        "Fast DFT imager: the reference's arithmetic vectorised across pixels (engine IR), "
        "with its small-angle series replaced by the function it truncates (mode P), or "
        "the exact algebra of a grid folded into mirror classes (engine XA), declining every "
        "call outside its domain to the reference";
    // The routines that isa="best" selects in this process.
    module.attr("ISA") = dft_image_fast::kernels(astroviper::fast::best_isa()).isa;
    module.attr("DECLINED") = kDeclined;
    module.attr("SMALL_ANGLE") = dft_image_fast::kSmallAngleMode;
    // The routing rule's sample floors for engine XA, per entry: kept samples
    // per plane with a kept sample.
    py::dict floors;
    floors["dft_image"] = dft_image_fast::kXaMinSamplesImage;
    floors["dft_image_uv_sampling"] = dft_image_fast::kXaMinSamplesUv;
    module.attr("XA_MIN_SAMPLES") = floors;
    module.def(
        "dft_image",
        [](const py::args& args, const std::string& isa, const py::kwargs& kwargs) {
            return image_entry(Entry::image, args, isa, kwargs);
        },
        "dft_image(*args, isa='best', **kwargs) with the reference's arguments: writes the "
        "image and the normalization and returns 'I' or 'X', or writes nothing and returns "
        "'declined' (the caller then runs the reference). isa: the routines, 'best' (those "
        "of ISA) or 'generic' (the baseline ones, the same bits).",
        py::arg("isa") = "best");
    module.def(
        "dft_image_uv_sampling",
        [](const py::args& args, const std::string& isa, const py::kwargs& kwargs) {
            return image_entry(Entry::uv_sampling, args, isa, kwargs);
        },
        "dft_image_uv_sampling(*args, isa='best', **kwargs), as dft_image.",
        py::arg("isa") = "best");
    module.def("decide", &decide_entry,
               "decide(entry, args, kwargs, engine) -> (path, info): the path the entry would "
               "take for the call, without writing anything.",
               py::arg("entry"), py::arg("args"), py::arg("kwargs"), py::arg("engine"));
    module.def("pack", &pack_entry,
               "pack(entry, args, kwargs, write_normalization) -> (plane_start, u, v, w, "
               "values) or None for a declined call: the stored samples.",
               py::arg("entry"), py::arg("args"), py::arg("kwargs"),
               py::arg("write_normalization"));
    module.def("image_part", &image_part_entry,
               "image_part(entry, args, kwargs, r0, r1, write_normalization, engine, isa) -> "
               "path: the image rows [r0, r1) of the call, with the whole call's bits.",
               py::arg("entry"), py::arg("args"), py::arg("kwargs"), py::arg("r0"),
               py::arg("r1"), py::arg("write_normalization"), py::arg("engine"),
               py::arg("isa"));
    module.def("image", &image_knobs_entry,
               "image(entry, args, kwargs, engine, band_rows, block, share_chains, c_tile, core, "
               "isa, tables='auto', units=0) -> path: the whole call as the entry runs it, its "
               "work cut by the knobs (0 and 'auto': the production rule), with the same bits. "
               "Tests only.",
               py::arg("entry"), py::arg("args"), py::arg("kwargs"), py::arg("engine"),
               py::arg("band_rows"), py::arg("block"), py::arg("share_chains"),
               py::arg("c_tile"), py::arg("core"), py::arg("isa"), py::arg("tables") = "auto",
               py::arg("units") = 0);
    module.def(
        "cos_sin_turns",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> turns,
           const std::string& isa) { return turns_entry(std::move(turns), isa, false); },
        "cos(2 pi t) and sin(2 pi t) of angles t in turns by engine IR's vector "
        "cos_sin_of_turns, with the routines of isa.",
        py::arg("turns"), py::kw_only(), py::arg("isa") = "best");
    module.def(
        "core",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> turns,
           const std::string& isa) { return turns_entry(std::move(turns), isa, true); },
        "cos(2 pi t) and sin(2 pi t) by the reduction-free core of engine IR's vector "
        "cos_sin_of_turns (its bits for |t| < 1/8, where engine IR uses it), with the "
        "routines of isa.",
        py::arg("turns"), py::kw_only(), py::arg("isa") = "best");
}
