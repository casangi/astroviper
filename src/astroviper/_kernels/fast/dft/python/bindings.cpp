// Python entry of the fast dft_predict.
//
// dft_predict(*args, isa="best", _core="auto", _engine="auto", _decision=None,
// **kwargs) takes the reference's arguments and returns the path it took: "S"
// or "B" (the visibilities are written) or "declined" (nothing was written,
// and the caller runs the reference binding with the same arguments). isa
// names the routines of paths S and B (fast/common/isa.hpp): "best" or
// "generic", which give the same bits. _core and _engine are test and
// benchmark options of path B's engine O: _core "auto" (its core where
// |w (n - 1)| <= 1/8 in a tile) or "full" (the full function everywhere),
// which give the same bits; _engine "auto" (the engine rule: per plane, engine
// O where its counting pass says so in a call with w != 0, else engine R, as
// in every D-B2 call), "R" or "O" (that engine on every plane of path B). Any
// other string value of the three raises ValueError, and a value that is not
// a string TypeError (pybind11's conversion). _decision is a router's (L4,
// L4b: decide, then dft_predict): None, or the decision that decide(...,
// _keep=True) kept for the same arguments and options, whose engines and
// counting passes path B takes instead of choosing and counting again (the
// same bits; ValueError, before anything is written, if it was kept for other
// arguments; TypeError for another object). For its other arguments it never
// raises: it declines every call that the reference binding would not run
// exactly as given, so that pybind11's conversions, the defaults and every
// error message stay the reference's:
//
// * argument names, as pybind11 binds them to the reference's parameters
//   (too many positional ones, an unknown, repeated or missing name);
// * types and layouts: an array the reference would convert (another dtype,
//   a list, a non-contiguous map) or reject, or a processing_function_threads
//   that pybind11 cannot convert to int;
// * the reference binding's checks (shapes, C-contiguity, a writable
//   vis_data, maps within their image axes, finite direction cosines in front
//   of the horizon), as predicates here;
// * a vis_data that shares memory with an input (the reference would read
//   inputs that it has already overwritten).
//
// A misaligned input, which the reference reads in place (Dask hands its
// workers arrays at arbitrary offsets of the frames it received), is read
// through an aligned copy of its bytes; paths S and B read and write the
// values of vis_data in place, as bytes, at any alignment. The path is then
// decided in C++ from the inputs (dft_separable.cpp), without the GIL, before
// anything is written.
//
// decide(*args, isa="best", _core="auto", _engine="auto", _keep=False,
// **kwargs) takes the same arguments, runs the same acceptance and then the
// same decision (dft_fast::decide), and returns it without writing anything:
// (path, engines), the path that dft_predict takes and the engine of each
// model plane, a_time * m_chan + a_chan: "S" (path S), "R" or "O" (path B's
// engine R or O, as the engine rule or the _engine option gives it: the
// decision runs the counting pass of engine O) or None (a plane without
// samples); () if it declines. decide(..., _keep=True) returns (path, engines,
// decision), decision a _Decision (dft_fast::KeptDecision: the engines and
// engine O's counting passes) for dft_predict's _decision, or None where the
// call declines.
//
// cos_sin_turns_core(turns, *, isa="best") is a test entry of engine O's core
// of cos_sin_of_turns, for |turns| <= 1/8 (ValueError for any other or
// non-finite value), where it is bitwise the reference's cos_sin_turns.
//
// _analyse(plane, pol_map, m, threads=1, *, isa="best") and _pack(plane,
// layout, l, m, threads=1, *, isa="best") are private entries for dft=gpu's
// path S (L4b's gpu_s; they replace the second module of dft-gpu's design,
// §6.4, by INTEGRATION's P2), not impl() entries: path S's layout of one model
// plane (analyse_plane, the analysis that decide and dft_predict run) and its
// packed weights (pack_plane, path S's packing), as NumPy values. They run
// without the GIL and never decline: a bad argument raises TypeError or
// ValueError naming it. isa is the fast entries' uniform option; the analysis
// and the packing are generic code, so both of its values run the same
// routines and return the same values.
//
// plane_engines(model, l, m, pol_map, *, _threads=1, _miscount=None) is a test
// entry of path B's engine O, the engine rule's choice exposed: per model
// plane, a_time * m_chan + a_chan, None where analyse_plane rejects it, else
// (engine, n4, n8, F_O, F_R, M_O, M_R) of its counting pass (count_orbits,
// engine_of; the engine that a call with w != 0 gives the plane).
// It also packs every plane (pack_orbits) and checks the packed layout against
// the counting pass (check_layout), raising RuntimeError where they differ;
// _miscount perturbs the counts before the packing (the check's negative
// controls). _threads: the workers of the analysis, the counting pass and the
// packing, none of which depends on them.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "dft_call.hpp"
#include "dft_exact_w.hpp"
#include "dft_fast.hpp"
#include "strict_fp.hpp"

namespace py = pybind11;

using dft_fast::Element;
using dft_fast::i64;

namespace {

constexpr const char* kSeparable = "S";
constexpr const char* kExactW = "B";
constexpr const char* kDeclined = "declined";

// The name of a path, as dft_predict returns it.
const char* name_of(dft_fast::Path path) {
    switch (path) {
        case dft_fast::Path::separable:
            return kSeparable;
        case dft_fast::Path::exact_w:
            return kExactW;
        case dft_fast::Path::declined:
            break;
    }
    return kDeclined;
}

// The name of a plane's engine, as decide returns it (none for no engine).
py::object name_of(dft_fast::Engine engine) {
    switch (engine) {
        case dft_fast::Engine::S:
            return py::str("S");
        case dft_fast::Engine::R:
            return py::str("R");
        case dft_fast::Engine::O:
            return py::str("O");
        case dft_fast::Engine::none:
            break;
    }
    return py::none();
}

// The reference's parameters, in order; the last one has a default (1).
constexpr std::array<const char*, 10> kParameters = {
    "model",   "vis_data", "uvw", "frequency_coord", "frequency_map",
    "time_map", "pol_map", "l",   "m",               "processing_function_threads"};

// The arguments matched to the parameters as pybind11 matches them, or false
// where the reference's call would fail. Names are compared in place, so that
// matching allocates nothing and cannot raise (an unencodable name declines).
bool match(const py::args& args, const py::kwargs& kwargs,
           std::array<py::handle, kParameters.size()>& bound) {
    if (args.size() > kParameters.size()) return false;
    for (std::size_t i = 0; i < args.size(); ++i) bound[i] = args[i].ptr();
    for (const auto& [key, value] : kwargs) {
        const auto* found =
            std::find_if(kParameters.begin(), kParameters.end(), [&](const char* name) {
                return PyUnicode_Check(key.ptr()) &&
                       PyUnicode_CompareWithASCIIString(key.ptr(), name) == 0;
            });
        if (found == kParameters.end()) return false;
        py::handle& slot = bound[static_cast<std::size_t>(found - kParameters.begin())];
        if (slot) return false;  // given by position and by name
        slot = value;
    }
    return std::all_of(bound.begin(), bound.end() - 1, [](py::handle h) { return bool(h); });
}

// NPY_ARRAY_ALIGNED of NumPy's C API (numpy/ndarraytypes.h, a stable ABI
// value); pybind11 names the C-contiguity flag (py::array::c_style) only.
constexpr int kNpyArrayAligned = 0x0100;

bool has_flag(const py::array& array, int flag) {
    return (array.flags() & flag) != 0;
}

// array if NumPy flags it aligned, else an aligned C-contiguous copy of its
// bytes (same dtype), or nothing if the copy cannot be made.
std::optional<py::array> aligned(const py::array& array) {
    if (has_flag(array, kNpyArrayAligned)) return array;
    py::array copy = py::array::ensure(array, kNpyArrayAligned | py::array::c_style);
    if (!copy) return std::nullopt;
    return copy;
}

// An argument the reference takes as array_t<T, c_style>, when the reference
// reads it as given: an ndarray (or subclass) of element type T in native
// byte order and C-contiguous (anything else the reference converts to a
// copy, or rejects).
template <typename T>
std::optional<py::array> typed(py::handle object) {
    if (!py::isinstance<py::array>(object)) return std::nullopt;
    auto array = py::reinterpret_borrow<py::array>(object);
    if (!array.dtype().equal(py::dtype::of<T>()) || !has_flag(array, py::array::c_style))
        return std::nullopt;
    return array;
}

// Element type of the model or of vis_data, as the reference dispatches them.
std::optional<Element> element_of(const py::array& array) {
    const py::dtype dtype = array.dtype();
    if (dtype.equal(py::dtype::of<float>())) return Element::float32;
    if (dtype.equal(py::dtype::of<double>())) return Element::float64;
    if (dtype.equal(py::dtype::of<std::complex<float>>())) return Element::complex64;
    if (dtype.equal(py::dtype::of<std::complex<double>>())) return Element::complex128;
    return std::nullopt;
}

// require_c_contiguous of the reference binding: it checks the strides of the
// array's buffer, which NumPy exports in their canonical form for an array it
// flags C-contiguous (whatever the strides of axes of length 1), so it is
// NumPy's C-contiguous flag.
bool c_contiguous(const py::array& array) {
    return has_flag(array, py::array::c_style);
}

// require_map of the reference binding.
bool valid_map(const py::array& map, py::ssize_t length, i64 limit) {
    if (map.ndim() != 1 || map.shape(0) != length) return false;
    const auto* values = static_cast<const i64*>(map.data());
    for (py::ssize_t i = 0; i < length; ++i) {
        if (values[i] < 0 || values[i] >= limit) return false;
    }
    return true;
}

// require_direction_cosines of the reference binding.
bool valid_direction_cosines(const py::array& l, const py::array& m, py::ssize_t n_l,
                             py::ssize_t n_m) {
    if (l.ndim() != 1 || l.shape(0) != n_l) return false;
    if (m.ndim() != 1 || m.shape(0) != n_m) return false;
    double l2_max = 0.0, m2_max = 0.0;
    for (py::ssize_t i = 0; i < n_l; ++i) {
        const double value = static_cast<const double*>(l.data())[i];
        if (!std::isfinite(value)) return false;
        l2_max = std::max(l2_max, value * value);
    }
    for (py::ssize_t j = 0; j < n_m; ++j) {
        const double value = static_cast<const double*>(m.data())[j];
        if (!std::isfinite(value)) return false;
        m2_max = std::max(m2_max, value * value);
    }
    return l2_max + m2_max < 1.0;
}

bool overlaps(const py::array& a, const py::array& b) {
    const auto* a_begin = static_cast<const char*>(a.data());
    const auto* b_begin = static_cast<const char*>(b.data());
    return a.nbytes() > 0 && b.nbytes() > 0 && a_begin < b_begin + b.nbytes() &&
           b_begin < a_begin + a.nbytes();
}

// A call as the fast path runs it: its view for dft_fast::predict, and its
// input arrays (model, uvw, frequency_coord, the three maps, l, m), each
// aligned (a copy of a misaligned argument), held while it runs.
struct Accepted {
    dft_fast::Call call;
    std::array<py::array, 8> inputs;
};

// The call as the fast path runs it, or nothing if it declines it before the
// decision on the inputs' values.
std::optional<Accepted> accept(const py::args& args, const py::kwargs& kwargs,
                               astroviper::fast::Isa isa) {
    std::array<py::handle, kParameters.size()> bound{};
    if (!match(args, kwargs, bound)) return std::nullopt;

    // model and vis_data: arrays of any of the reference's dtypes.
    if (!py::isinstance<py::array>(bound[0]) || !py::isinstance<py::array>(bound[1]))
        return std::nullopt;
    const auto model = py::reinterpret_borrow<py::array>(bound[0]);
    auto vis = py::reinterpret_borrow<py::array>(bound[1]);
    const std::optional<Element> model_type = element_of(model);
    const std::optional<Element> vis_type = element_of(vis);
    if (!model_type || !vis_type) return std::nullopt;
    if (*vis_type != Element::complex64 && *vis_type != Element::complex128) return std::nullopt;
    // The typed arguments (uvw is .noconvert(): the reference rejects another).
    const std::optional<py::array> uvw = typed<double>(bound[2]);
    const std::optional<py::array> frequency = typed<double>(bound[3]);
    const std::optional<py::array> frequency_map = typed<i64>(bound[4]);
    const std::optional<py::array> time_map = typed<i64>(bound[5]);
    const std::optional<py::array> pol_map = typed<i64>(bound[6]);
    const std::optional<py::array> l = typed<double>(bound[7]);
    const std::optional<py::array> m = typed<double>(bound[8]);
    if (!uvw || !frequency || !frequency_map || !time_map || !pol_map || !l || !m)
        return std::nullopt;
    int threads = 1;
    if (bound[9]) {
        try {  // pybind11's int caster with conversions, as for the reference
            threads = py::cast<int>(bound[9]);
        } catch (const py::cast_error&) {
            return std::nullopt;
        }
    }

    // The checks of dft_predict_bind on the shapes and layouts, in its order.
    if (model.ndim() != 5 || !c_contiguous(model)) return std::nullopt;
    if (uvw->ndim() != 3 || uvw->shape(2) != 3 || vis.ndim() != 4 ||
        vis.shape(0) != uvw->shape(0) || vis.shape(1) != uvw->shape(1))
        return std::nullopt;
    if (!c_contiguous(vis) || !c_contiguous(*uvw) || !vis.writeable()) return std::nullopt;
    const py::ssize_t n_time = vis.shape(0), n_baseline = vis.shape(1), n_vis_chan = vis.shape(2),
                      n_pol = vis.shape(3);
    const py::ssize_t m_time = model.shape(0), m_chan = model.shape(1), m_pol = model.shape(2),
                      n_l = model.shape(3), n_m = model.shape(4);
    if (frequency->ndim() != 1 || frequency->shape(0) != n_vis_chan) return std::nullopt;
    std::array<py::array, 8> inputs = {model,     *uvw,     *frequency, *frequency_map,
                                       *time_map, *pol_map, *l,         *m};
    for (const py::array& input : inputs) {
        if (overlaps(vis, input)) return std::nullopt;
    }

    // Then its checks of the values, which are read through aligned arrays.
    for (py::array& input : inputs) {
        std::optional<py::array> copy = aligned(input);
        if (!copy) return std::nullopt;
        input = std::move(*copy);
    }
    const auto& [model_in, uvw_in, frequency_in, frequency_map_in, time_map_in, pol_map_in, l_in,
                 m_in] = inputs;
    if (!valid_map(frequency_map_in, n_vis_chan, m_chan) ||
        !valid_map(time_map_in, n_time, m_time) || !valid_map(pol_map_in, n_pol, m_pol) ||
        !valid_direction_cosines(l_in, m_in, n_l, n_m))
        return std::nullopt;

    const dft_fast::Call call{
        model_in.data(),
        vis.mutable_data(),
        static_cast<const double*>(uvw_in.data()),
        static_cast<const double*>(frequency_in.data()),
        static_cast<const i64*>(frequency_map_in.data()),
        static_cast<const i64*>(time_map_in.data()),
        static_cast<const i64*>(pol_map_in.data()),
        static_cast<const double*>(l_in.data()),
        static_cast<const double*>(m_in.data()),
        m_time, m_chan, m_pol, n_l, n_m, n_time, n_baseline, n_vis_chan, n_pol,
        *model_type, *vis_type, threads, isa};
    return Accepted{call, std::move(inputs)};
}

// The call of dft_predict and decide with its options: they are parsed first, so that a bad
// string value raises ValueError (std::invalid_argument) whether or not the call declines (a
// value that is not a string fails pybind11's conversion before this: TypeError).
std::optional<Accepted> accept_with(const py::args& args, const py::kwargs& kwargs,
                                    const std::string& isa, const std::string& core,
                                    const std::string& engine) {
    const astroviper::fast::Isa routines = astroviper::fast::parse_isa(isa);
    const dft_fast::Core core_option = dft_fast::parse_core(core);
    const dft_fast::EngineChoice engine_option = dft_fast::parse_engine(engine);
    std::optional<Accepted> accepted = accept(args, kwargs, routines);
    if (accepted) {
        accepted->call.core = core_option;
        accepted->call.engine = engine_option;
    }
    return accepted;
}

// The decision that decide(..., _keep=True) keeps for dft_predict's _decision
// (dft_fast::KeptDecision): opaque and immutable, made by decide only.
struct KeptDecisionObject {
    std::shared_ptr<const dft_fast::KeptDecision> kept;
};

// dft_predict's _decision: None, or a decision that decide kept (TypeError otherwise).
std::shared_ptr<const dft_fast::KeptDecision> kept_of(const py::object& decision) {
    if (decision.is_none()) return nullptr;
    if (!py::isinstance<KeptDecisionObject>(decision)) {
        throw py::type_error(
            "_decision: expected None or the decision that decide(..., _keep=True) returns, "
            "not " +
            std::string(py::str(py::type::of(decision).attr("__name__"))));
    }
    return decision.cast<const KeptDecisionObject&>().kept;
}

py::str dft_predict(const py::args& args, const std::string& isa, const std::string& core,
                    const std::string& engine, const py::object& decision,
                    const py::kwargs& kwargs) {
    const std::shared_ptr<const dft_fast::KeptDecision> kept = kept_of(decision);
    const std::optional<Accepted> accepted = accept_with(args, kwargs, isa, core, engine);
    if (!accepted) return kDeclined;
    dft_fast::Path path;
    {
        py::gil_scoped_release release;
        path = dft_fast::predict(accepted->call, kept.get());
    }
    return name_of(path);
}  // the inputs (and their aligned copies) are released here, with the GIL

py::tuple decide(const py::args& args, const std::string& isa, const std::string& core,
                 const std::string& engine, bool keep, const py::kwargs& kwargs) {
    const std::optional<Accepted> accepted = accept_with(args, kwargs, isa, core, engine);
    if (!accepted) {
        if (keep) return py::make_tuple(kDeclined, py::tuple(), py::none());
        return py::make_tuple(kDeclined, py::tuple());
    }
    dft_fast::Route route;
    std::shared_ptr<const dft_fast::KeptDecision> kept;
    {
        py::gil_scoped_release release;
        route = dft_fast::decide(accepted->call, keep ? &kept : nullptr);
    }
    py::tuple engines(route.engines.size());
    for (std::size_t plane = 0; plane < route.engines.size(); ++plane)
        engines[plane] = name_of(route.engines[plane]);
    if (!keep) return py::make_tuple(name_of(route.path), engines);
    py::object kept_object = py::none();
    if (kept) kept_object = py::cast(KeptDecisionObject{kept});
    return py::make_tuple(name_of(route.path), engines, kept_object);
}

py::tuple cos_sin_turns(py::array_t<double, py::array::c_style | py::array::forcecast> turns,
                        const std::string& isa) {
    const dft_fast::Kernels& routines = dft_fast::kernels(astroviper::fast::parse_isa(isa));
    py::array_t<double> cos_values(turns.size());
    py::array_t<double> sin_values(turns.size());
    routines.cos_sin_turns(turns.data(), static_cast<i64>(turns.size()),
                           cos_values.mutable_data(), sin_values.mutable_data());
    return py::make_tuple(cos_values, sin_values);
}

py::tuple cos_sin_turns_staged(
    py::array_t<double, py::array::c_style | py::array::forcecast> turns, const std::string& isa) {
    const dft_fast::Kernels& routines = dft_fast::kernels(astroviper::fast::parse_isa(isa));
    py::array_t<double> cos_values(turns.size());
    py::array_t<double> sin_values(turns.size());
    routines.cos_sin_turns_staged(turns.data(), static_cast<i64>(turns.size()),
                                             cos_values.mutable_data(),
                                             sin_values.mutable_data());
    return py::make_tuple(cos_values, sin_values);
}

py::tuple cos_sin_turns_core(py::array_t<double, py::array::c_style | py::array::forcecast> turns,
                             const std::string& isa) {
    const dft_fast::Kernels& routines = dft_fast::kernels(astroviper::fast::parse_isa(isa));
    const double* values = turns.data();
    const auto count = static_cast<i64>(turns.size());
    for (i64 k = 0; k < count; ++k) {
        if (!(std::abs(values[k]) <= 0.125)) {
            throw py::value_error("turns: " + std::string(py::repr(py::float_(values[k]))) +
                                  " at index " + std::to_string(k) +
                                  " is outside the core's domain, finite turns with |t| <= 1/8");
        }
    }
    py::array_t<double> cos_values(turns.size());
    py::array_t<double> sin_values(turns.size());
    routines.cos_sin_turns_core(values, count, cos_values.mutable_data(),
                                sin_values.mutable_data());
    return py::make_tuple(cos_values, sin_values);
}

// ---------------------------------------------------------------- _analyse and _pack

std::string type_name(const py::handle object) {
    return Py_TYPE(object.ptr())->tp_name;
}

std::string dtype_name(const py::array& array) {
    return py::str(array.dtype());
}

// The model plane of _analyse and _pack, read in place.
struct PlaneArgument {
    py::array array;  // (m_pol, n_l, n_m), aligned and C-contiguous
    Element element;
    i64 m_pol, n_l, n_m;
};

PlaneArgument plane_argument(const py::object& object) {
    if (!py::isinstance<py::array>(object))
        throw py::type_error("plane: expected a numpy.ndarray, not " + type_name(object));
    auto array = py::reinterpret_borrow<py::array>(object);
    const std::optional<Element> element = element_of(array);
    if (!element) {
        throw py::type_error("plane: dtype " + dtype_name(array) +
                             ", expected float32, float64, complex64 or complex128");
    }
    if (array.ndim() != 3) {
        throw py::value_error("plane: expected 3 dimensions (m_pol, n_l, n_m), not " +
                              std::to_string(array.ndim()));
    }
    if (!c_contiguous(array)) throw py::value_error("plane: expected a C-contiguous array");
    if (!has_flag(array, kNpyArrayAligned))
        throw py::value_error("plane: expected an aligned array");
    return {array, *element, array.shape(0), array.shape(1), array.shape(2)};
}

// A 1-D ndarray of T named name (of length values unless length < 0, where
// what names the length), as an aligned C-contiguous array (a copy if it is not).
template <typename T>
py::array vector_argument(const py::object& object, const std::string& name, const char* dtype,
                          py::ssize_t length = -1, const char* what = "") {
    if (!py::isinstance<py::array>(object)) {
        throw py::type_error(name + ": expected a numpy.ndarray of " + dtype + ", not " +
                             type_name(object));
    }
    auto array = py::reinterpret_borrow<py::array>(object);
    if (!array.dtype().equal(py::dtype::of<T>()))
        throw py::type_error(name + ": dtype " + dtype_name(array) + ", expected " + dtype);
    if (array.ndim() != 1) {
        throw py::value_error(name + ": expected 1 dimension, not " +
                              std::to_string(array.ndim()));
    }
    if (length >= 0 && array.shape(0) != length) {
        throw py::value_error(name + ": expected " + std::to_string(length) + " values (" + what +
                              "), not " + std::to_string(array.shape(0)));
    }
    if (has_flag(array, kNpyArrayAligned) && c_contiguous(array)) return array;
    py::array copy = py::array::ensure(array, kNpyArrayAligned | py::array::c_style);
    if (!copy) throw std::bad_alloc();
    return copy;
}

// ValueError unless every value of pol_map (1-D int64) is in [0, m_pol).
void check_pol_map(const py::array& pol_map, i64 m_pol) {
    const auto* pol_values = static_cast<const i64*>(pol_map.data());
    for (i64 p = 0; p < pol_map.shape(0); ++p) {
        if (pol_values[p] < 0 || pol_values[p] >= m_pol) {
            throw py::value_error("pol_map: value " + std::to_string(pol_values[p]) +
                                  " at index " + std::to_string(p) + " is outside [0, m_pol = " +
                                  std::to_string(m_pol) + ")");
        }
    }
}

template <typename T>
py::array_t<T> to_array(const std::vector<T>& values) {
    py::array_t<T> array(static_cast<py::ssize_t>(values.size()));
    std::copy(values.begin(), values.end(), array.mutable_data());
    return array;
}

// function(ModelT{}) for the model type of element.
template <typename Function>
auto with_model_type(Element element, Function&& function) {
    switch (element) {
        case Element::float32:
            return function(float{});
        case Element::float64:
            return function(double{});
        case Element::complex64:
            return function(std::complex<float>{});
        case Element::complex128:
            break;
    }
    return function(std::complex<double>{});
}

// A layout as _analyse returns it (below).
py::dict layout_dict(const dft_fast::PlaneLayout& layout);

py::object analyse_entry(const py::object& plane_object, const py::object& pol_map_object,
                         const py::object& m_object, int threads, const std::string& isa) {
    static_cast<void>(astroviper::fast::parse_isa(isa));  // the same generic code for both values
    const PlaneArgument plane = plane_argument(plane_object);
    const py::array pol_map = vector_argument<i64>(pol_map_object, "pol_map", "int64");
    const py::array m = vector_argument<double>(m_object, "m", "float64", plane.n_m, "n_m");
    const auto* pol_values = static_cast<const i64*>(pol_map.data());
    const i64 n_pol = pol_map.shape(0);
    check_pol_map(pol_map, plane.m_pol);
    const void* values = plane.array.data();
    const auto* m_values = static_cast<const double*>(m.data());
    dft_fast::PlaneLayout layout;
    bool analysed = false;
    {
        py::gil_scoped_release release;
        analysed = with_model_type(plane.element, [&](auto zero) {
            using ModelT = decltype(zero);
            return dft_fast::analyse_plane(static_cast<const ModelT*>(values), plane.n_l,
                                           plane.n_m, pol_values, n_pol, m_values, threads,
                                           layout);
        });
    }
    if (!analysed) return py::none();
    return layout_dict(layout);
}

// A layout as _analyse returns it (a dict of NumPy values).
py::dict layout_dict(const dft_fast::PlaneLayout& layout) {
    py::tuple components(layout.components.size());
    for (std::size_t c = 0; c < layout.components.size(); ++c)
        components[c] = py::make_tuple(layout.components[c].pol, layout.components[c].part);
    py::tuple correlations(layout.correlations.size());
    for (std::size_t p = 0; p < layout.correlations.size(); ++p) {
        const dft_fast::PlaneLayout::Correlation& c = layout.correlations[p];
        correlations[p] = py::make_tuple(c.re, c.im, c.re_sign, c.im_sign);
    }
    py::dict result;
    result["components"] = components;
    result["correlations"] = correlations;
    result["rows"] = to_array(layout.rows);
    result["column_a"] = to_array(layout.column_a);
    result["column_b"] = to_array(layout.column_b);
    result["m_a"] = to_array(layout.m_a);
    result["nonzero_pixels"] = layout.nonzero_pixels;
    return result;
}

py::object layout_item(const py::dict& layout, const char* key) {
    if (!layout.contains(key)) {
        throw py::value_error(std::string("layout: no key '") + key +
                              "' (expected the dict that _analyse returns)");
    }
    return layout[key];
}

std::vector<dft_fast::PlaneLayout::Component> layout_components(const py::dict& layout,
                                                                const PlaneArgument& plane) {
    const py::object value = layout_item(layout, "components");
    if (!py::isinstance<py::tuple>(value) && !py::isinstance<py::list>(value)) {
        throw py::type_error("layout['components']: expected a tuple of (pol, part) pairs, not " +
                             type_name(value));
    }
    const bool complex_model =
        plane.element == Element::complex64 || plane.element == Element::complex128;
    const auto entries = py::reinterpret_borrow<py::sequence>(value);
    std::vector<dft_fast::PlaneLayout::Component> components;
    for (std::size_t c = 0; c < entries.size(); ++c) {
        const std::string name = "layout['components'][" + std::to_string(c) + "]";
        const py::object entry = entries[c];
        if ((!py::isinstance<py::tuple>(entry) && !py::isinstance<py::list>(entry)) ||
            py::len(entry) != 2)
            throw py::type_error(name + ": expected a (pol, part) pair");
        const auto pair = py::reinterpret_borrow<py::sequence>(entry);
        i64 pol = 0, part = 0;
        try {
            pol = pair[std::size_t{0}].cast<i64>();
            part = pair[std::size_t{1}].cast<i64>();
        } catch (const py::cast_error&) {
            throw py::type_error(name + ": expected a pair of ints");
        }
        if (pol < 0 || pol >= plane.m_pol) {
            throw py::value_error(name + ": pol " + std::to_string(pol) +
                                  " is outside [0, m_pol = " + std::to_string(plane.m_pol) + ")");
        }
        if (part != 0 && !(part == 1 && complex_model)) {
            throw py::value_error(name + ": part " + std::to_string(part) +
                                  ", expected 0, or 1 for a complex model");
        }
        components.push_back({pol, static_cast<int>(part)});
    }
    return components;
}

std::vector<i64> layout_indices(const py::dict& layout, const char* key) {
    const py::array array = vector_argument<i64>(layout_item(layout, key),
                                                 std::string("layout['") + key + "']", "int64");
    const auto* values = static_cast<const i64*>(array.data());
    return std::vector<i64>(values, values + array.shape(0));
}

// The layout of _pack, with every key that pack_plane reads checked, so that
// none of its indices is out of bounds.
dft_fast::PlaneLayout layout_argument(const py::object& object, const PlaneArgument& plane,
                                      const py::array& m) {
    if (!py::isinstance<py::dict>(object)) {
        throw py::type_error("layout: expected the dict that _analyse returns, not " +
                             type_name(object));
    }
    const auto dict = py::reinterpret_borrow<py::dict>(object);
    dft_fast::PlaneLayout layout;
    layout.components = layout_components(dict, plane);
    layout.rows = layout_indices(dict, "rows");
    layout.column_a = layout_indices(dict, "column_a");
    layout.column_b = layout_indices(dict, "column_b");
    const py::array m_a = vector_argument<double>(layout_item(dict, "m_a"), "layout['m_a']",
                                                  "float64");
    const auto* m_a_values = static_cast<const double*>(m_a.data());
    layout.m_a.assign(m_a_values, m_a_values + m_a.shape(0));

    for (std::size_t k = 0; k < layout.rows.size(); ++k) {
        const i64 row = layout.rows[k];
        if (row < 0 || row >= plane.n_l) {
            throw py::value_error("layout['rows']: row " + std::to_string(row) + " at index " +
                                  std::to_string(k) + " is outside [0, n_l = " +
                                  std::to_string(plane.n_l) + ")");
        }
        if (k > 0 && row <= layout.rows[k - 1]) {
            throw py::value_error("layout['rows']: not strictly increasing at index " +
                                  std::to_string(k));
        }
    }
    const std::size_t n_columns = layout.column_a.size();
    if (layout.column_b.size() != n_columns || layout.m_a.size() != n_columns) {
        throw py::value_error("layout: column_a, column_b and m_a have lengths " +
                              std::to_string(n_columns) + ", " +
                              std::to_string(layout.column_b.size()) + " and " +
                              std::to_string(layout.m_a.size()) + " (expected equal lengths)");
    }
    const auto* m_values = static_cast<const double*>(m.data());
    const auto bits = [](double x) { return std::bit_cast<std::uint64_t>(x); };
    const std::string bounds = " is outside [0, n_m = " + std::to_string(plane.n_m) + ")";
    for (std::size_t f = 0; f < n_columns; ++f) {
        const i64 a = layout.column_a[f], b = layout.column_b[f];
        const std::string at = " at index " + std::to_string(f);
        if (a < 0 || a >= plane.n_m)
            throw py::value_error("layout['column_a']: column " + std::to_string(a) + at + bounds);
        if (b != -1 && (b < 0 || b >= plane.n_m)) {
            throw py::value_error("layout['column_b']: column " + std::to_string(b) + at +
                                  " is neither -1 (unpaired) nor in [0, n_m = " +
                                  std::to_string(plane.n_m) + ")");
        }
        if (bits(layout.m_a[f]) != bits(m_values[a]))
            throw py::value_error("layout['m_a']: not m[column_a] bit for bit" + at);
    }
    return layout;
}

py::tuple pack_entry(const py::object& plane_object, const py::object& layout_object,
                     const py::object& l_object, const py::object& m_object, int threads,
                     const std::string& isa) {
    static_cast<void>(astroviper::fast::parse_isa(isa));  // the same generic code for both values
    const PlaneArgument plane = plane_argument(plane_object);
    const py::array l = vector_argument<double>(l_object, "l", "float64", plane.n_l, "n_l");
    const py::array m = vector_argument<double>(m_object, "m", "float64", plane.n_m, "n_m");
    const dft_fast::PlaneLayout layout = layout_argument(layout_object, plane, m);
    const auto n_rows = static_cast<i64>(layout.rows.size());
    const auto n_columns = static_cast<i64>(layout.column_a.size());
    const auto n_components = static_cast<i64>(layout.components.size());
    const i64 padded = dft_fast::round_up(n_rows * n_components, dft_fast::kTileRows);
    const std::vector<py::ssize_t> shape{padded / dft_fast::kTileRows, n_columns,
                                         dft_fast::kTileRows};
    py::array_t<double> p(shape), q(shape);
    double* p_values = p.mutable_data();
    double* q_values = q.mutable_data();
    const void* values = plane.array.data();
    const auto* l_values = static_cast<const double*>(l.data());
    const auto* m_values = static_cast<const double*>(m.data());
    {
        py::gil_scoped_release release;
        if (padded > 0 && n_columns > 0) {  // as predict: no packing of an empty plane
            const int workers = dft_fast::resolve_threads(threads, n_rows);
            std::vector<dft_fast::Scratch> scratch(static_cast<std::size_t>(workers));
            dft_fast::Team team(workers);
            with_model_type(plane.element, [&](auto zero) {
                using ModelT = decltype(zero);
                dft_fast::pack_plane(static_cast<const ModelT*>(values), plane.n_l, plane.n_m,
                                     layout, l_values, m_values, team, scratch, p_values,
                                     q_values);
            });
        }
    }
    return py::make_tuple(p, q);
}

// ---------------------------------------------------------------- plane_engines

// plane_engines' _miscount values: what it perturbs in the counts of each plane with a tile,
// before the packing, so that the packing or check_layout must fail.
constexpr std::array<const char*, 5> kMiscounts = {"o4", "o8", "rows", "columns", "tiles"};

// The counts with one perturbation: the first tile with one O4 record fewer ("o4"), one O4
// record counted as O8 or the other way round ("o8"), one row class more ("rows") or one
// column class fewer ("columns"), or without the last tile ("tiles").
void miscount(dft_fast::OCounts& counts, const std::string& what) {
    if (what.empty() || counts.tiles.empty()) return;
    dft_fast::OCounts::Tile& first = counts.tiles.front();
    if (what == "o4") {
        --first.n4;
    } else if (what == "o8") {
        const i64 step = first.n8 > 0 ? -1 : 1;
        first.n8 += step;
        first.n4 -= step;
    } else if (what == "rows") {
        ++first.rows;
    } else if (what == "columns") {
        --first.columns;
    } else {  // "tiles"
        counts.tiles.pop_back();
        counts.n_tiles = static_cast<i64>(counts.tiles.size());
        for (i64& begin : counts.tile_row_begin) begin = std::min(begin, counts.n_tiles);
    }
}

py::tuple plane_engines_entry(const py::object& model_object, const py::object& l_object,
                              const py::object& m_object, const py::object& pol_map_object,
                              int threads, const py::object& miscount_object) {
    std::string what;
    if (!miscount_object.is_none()) {
        if (py::isinstance<py::str>(miscount_object)) what = py::cast<std::string>(miscount_object);
        if (std::find(kMiscounts.begin(), kMiscounts.end(), what) == kMiscounts.end()) {
            throw py::value_error("_miscount: " + std::string(py::repr(miscount_object)) +
                                  ", expected None, 'o4', 'o8', 'rows', 'columns' or 'tiles'");
        }
    }
    if (!py::isinstance<py::array>(model_object))
        throw py::type_error("model: expected a numpy.ndarray, not " + type_name(model_object));
    auto model = py::reinterpret_borrow<py::array>(model_object);
    const std::optional<Element> element = element_of(model);
    if (!element) {
        throw py::type_error("model: dtype " + dtype_name(model) +
                             ", expected float32, float64, complex64 or complex128");
    }
    if (model.ndim() != 5) {
        throw py::value_error(
            "model: expected 5 dimensions (m_time, m_chan, m_pol, n_l, n_m), not " +
            std::to_string(model.ndim()));
    }
    if (!has_flag(model, kNpyArrayAligned) || !c_contiguous(model)) {
        model = py::array::ensure(model, kNpyArrayAligned | py::array::c_style);
        if (!model) throw std::bad_alloc();
    }
    const i64 m_time = model.shape(0), m_chan = model.shape(1), m_pol = model.shape(2),
              n_l = model.shape(3), n_m = model.shape(4);
    const py::array l = vector_argument<double>(l_object, "l", "float64", n_l, "n_l");
    const py::array m = vector_argument<double>(m_object, "m", "float64", n_m, "n_m");
    const py::array pol_map = vector_argument<i64>(pol_map_object, "pol_map", "int64");
    check_pol_map(pol_map, m_pol);
    if (!valid_direction_cosines(l, m, n_l, n_m)) {
        throw py::value_error(
            "l, m: expected finite values with max(l^2) + max(m^2) < 1 (in front of the "
            "horizon)");
    }

    struct Result {
        bool analysed = false;
        dft_fast::BEngine engine = dft_fast::BEngine::R;
        i64 n4 = 0, n8 = 0, f_o = 0, f_r = 0, m_o = 0, m_r = 0;
    };
    std::vector<Result> results(static_cast<std::size_t>(m_time * m_chan));
    const void* values = model.data();
    const auto* l_values = static_cast<const double*>(l.data());
    const auto* m_values = static_cast<const double*>(m.data());
    const auto* pol_values = static_cast<const i64*>(pol_map.data());
    const i64 n_pol = pol_map.shape(0);
    {
        py::gil_scoped_release release;
        with_model_type(*element, [&](auto zero) {
            using ModelT = decltype(zero);
            const i64 plane_size = m_pol * n_l * n_m;
            dft_fast::Team team(dft_fast::resolve_threads(threads, std::max<i64>(n_l, 1)));
            dft_fast::OLayout packed;
            for (std::size_t index = 0; index < results.size(); ++index) {
                const ModelT* plane =
                    static_cast<const ModelT*>(values) + static_cast<i64>(index) * plane_size;
                dft_fast::PlaneLayout layout;
                if (!dft_fast::analyse_plane(plane, n_l, n_m, pol_values, n_pol, m_values,
                                             threads, layout))
                    continue;
                dft_fast::OCounts counts = dft_fast::count_orbits(
                    plane, n_l, n_m, layout, l_values, m_values, pol_values, n_pol, team);
                Result& result = results[index];
                result.analysed = true;
                result.engine = counts.engine;
                result.n4 = counts.n4;
                result.n8 = counts.n8;
                result.f_o = counts.f_o;
                result.f_r = counts.f_r;
                result.m_o = counts.m_o;
                result.m_r = counts.m_r;
                miscount(counts, what);
                packed.reserve(counts);
                dft_fast::pack_orbits(plane, n_l, n_m, layout, l_values, m_values, counts, team,
                                      packed);
                dft_fast::check_layout(counts, packed);
            }
        });
    }
    py::tuple engines(results.size());
    for (std::size_t index = 0; index < results.size(); ++index) {
        const Result& r = results[index];
        if (!r.analysed) {
            engines[index] = py::none();
            continue;
        }
        engines[index] = py::make_tuple(py::str(r.engine == dft_fast::BEngine::O ? "O" : "R"),
                                        r.n4, r.n8, r.f_o, r.f_r, r.m_o, r.m_r);
    }
    return engines;
}

}  // namespace

PYBIND11_MODULE(_dft_fast_ext, module) {
    module.doc() =
        "Fast dft_predict: the exact separable sum at w = 0 (path S) and path B (w != 0, and "
        "the w = 0 calls that path S would cost too much for): engine R, the reference's own "
        "arithmetic, vectorised (the reference's bits), or engine O, the exact sum over the "
        "orbits of the axes' mirror symmetries (within an oracle bound, as path S), plane by "
        "plane as the engine rule chooses; declining every other call to the reference";
    // The routines that isa="best" selects in this process.
    module.attr("ISA") = dft_fast::kernels(astroviper::fast::best_isa()).isa;
    module.attr("DECLINED") = kDeclined;
    py::class_<KeptDecisionObject>(
        module, "_Decision",
        "A decision that decide(..., _keep=True) kept for dft_predict's _decision: path B's "
        "engines and engine O's counting passes, for the same arguments. Made by decide only.")
        .def(
            "_layouts",
            [](const KeptDecisionObject& decision) {
                const std::vector<dft_fast::PlaneLayout>& layouts =
                    dft_fast::kept_layouts(*decision.kept);
                py::tuple result(layouts.size());
                for (std::size_t p = 0; p < layouts.size(); ++p)
                    result[p] = layout_dict(layouts[p]);
                return result;
            },
            "_layouts() -> the layouts of decide's analysis of the planes with samples of a "
            "path S decision, in their order (a_time, then a_chan; () for path B), each the "
            "dict that _analyse returns: for a router (dft=gpu's gpu_s), which then analyses "
            "no plane again.");
    module.def("dft_predict", &dft_predict,
               "dft_predict(*args, isa='best', _core='auto', _engine='auto', _decision=None, "
               "**kwargs) with the reference's arguments: writes the visibilities and returns 'S' "
               "or 'B' (engine R's planes: the reference's bits; engine O's: within an oracle "
               "bound), or writes nothing and returns 'declined' (the caller then runs the "
               "reference). isa: the routines of paths S and B, 'best' (those of ISA) or "
               "'generic' (the baseline ones, the same bits). _core and _engine, test and "
               "benchmark options of path B's engine O: _core 'auto' (its core where |w (n - 1)| "
               "<= 1/8 in a tile) or 'full' (the full function everywhere), the same bits; "
               "_engine 'auto' (the engine rule: per plane, engine O where its counting pass "
               "chooses it in a call with w != 0, else engine R), 'R' or 'O' (that engine on "
               "every plane of path B). _decision, for a router that called decide first: the "
               "decision that decide(..., _keep=True) returned for the same arguments and "
               "options, whose engines and counting passes path B then takes instead of "
               "counting again (the same bits); ValueError, before anything is written, for a "
               "decision of other arguments. Another string value of an option raises ValueError, "
               "and a value that is not a string TypeError.",
               py::arg("isa") = "best", py::arg("_core") = "auto", py::arg("_engine") = "auto",
               py::arg("_decision") = py::none());
    module.def("decide", &decide,
               "decide(*args, isa='best', _core='auto', _engine='auto', _keep=False, **kwargs) "
               "with dft_predict's arguments and options: its decision, made by the same "
               "function without writing anything, as (path, engines): the path that "
               "dft_predict takes ('S', 'B' or 'declined'; it declines where decide does not "
               "when it cannot allocate its buffers or start its threads), and per model plane, "
               "a_time * m_chan + a_chan, 'S' (path S), 'R' or 'O' (path B's engine R or O: the "
               "engine rule's or the _engine option's; the decision runs engine O's counting "
               "pass of every plane of path B with w != 0) or None (a plane without samples); () "
               "if it declines. With _keep=True: (path, engines, decision), decision a _Decision "
               "for dft_predict's _decision (None where the call declines). Another string value "
               "of an option raises ValueError, and a value that is not a string (or a _keep "
               "that is not a bool) TypeError.",
               py::arg("isa") = "best", py::arg("_core") = "auto", py::arg("_engine") = "auto",
               py::arg("_keep").noconvert() = false);
    module.def("cos_sin_turns", &cos_sin_turns,
               "cos(2 pi t) and sin(2 pi t) of angles t in turns, by the function of path S's "
               "phasors (the reference's cos_sin_of_turns in its default form, with the routines "
               "of isa, as for dft_predict, which path S evaluates at its exact reduced phases, "
               "all below 2^51 turns): bitwise the reference's cos_sin_turns for finite turns "
               "below 2^51 in magnitude. From 2^51 turns on the reference reduces exactly "
               "(reduce_turns) and this function does not. For NaN or infinite turns both give "
               "NaN, not always with the same sign bit or payload.",
               py::arg("turns"), py::kw_only(), py::arg("isa") = "best");
    module.def("cos_sin_turns_staged", &cos_sin_turns_staged,
               "cos(2 pi t) and sin(2 pi t) of angles t in turns, by the staged evaluation of "
               "path B's phasors (the reference's cos_sin_of_turns in its default form, node by "
               "node across lanes and pixels, with the routines of isa, through each chain "
               "count that they stage): bitwise the reference's cos_sin_turns for finite turns "
               "below 2^51 in magnitude (path B declines the calls whose phases can reach 2^51 "
               "turns).",
               py::arg("turns"), py::kw_only(), py::arg("isa") = "best");
    module.def("cos_sin_turns_core", &cos_sin_turns_core,
               "cos_sin_turns_core(turns, *, isa='best'): cos(2 pi t) and sin(2 pi t) of angles "
               "t in turns with |t| <= 1/8, by engine O's core of the reference's "
               "cos_sin_of_turns (no reduction, staged as engine O stages it, with the routines "
               "of isa): bitwise the reference's cos_sin_turns there. ValueError for any other "
               "or non-finite value (a test entry).",
               py::arg("turns"), py::kw_only(), py::arg("isa") = "best");
    module.def("_analyse", &analyse_entry,
               "_analyse(plane, pol_map, m, threads=1, *, isa='best'): path S's layout of one "
               "model plane, for dft=gpu's path S (private, not an impl() entry). plane: an "
               "aligned, C-contiguous (m_pol, n_l, n_m) ndarray of float32, float64, complex64 "
               "or complex128 (such as model[a_time, a_chan]), read in place without the GIL; "
               "pol_map: 1-D int64, values in [0, m_pol); m: 1-D float64 of n_m values; "
               "threads: processing_function_threads (<= 0: the hardware concurrency). Runs "
               "analyse_plane, the analysis of decide and dft_predict: None where a referenced "
               "value is not finite or too large for path S, else a dict: components (a tuple "
               "of (pol, part)), correlations (per visibility polarization (re, im, re_sign, "
               "im_sign), component indices, -1 for no part), rows, column_a, column_b (int64 "
               "arrays: the kept image rows, the folded columns, column_b -1 where unpaired), "
               "m_a (float64, m[column_a]) and nonzero_pixels (int). isa: 'best' or 'generic', "
               "the fast entries' uniform option; the analysis is generic code, so both run the "
               "same routines and return the same layout. A bad argument raises TypeError or "
               "ValueError naming it.",
               py::arg("plane"), py::arg("pol_map"), py::arg("m"), py::arg("threads") = 1,
               py::kw_only(), py::arg("isa") = "best");
    module.def("_pack", &pack_entry,
               "_pack(plane, layout, l, m, threads=1, *, isa='best') -> (P, Q): path S's packed "
               "weights of one model plane, for dft=gpu's path S (private, not an impl() entry). "
               "plane and m as for _analyse; layout: the dict that _analyse returned for the "
               "same plane, pol_map and m, every key that the packing reads checked (ValueError "
               "naming it); l: 1-D float64 of n_l values. Runs pack_plane, path S's packing, "
               "without the GIL on up to threads workers: P = W_a + W_b and Q = W_a - W_b (W = "
               "M / n as the reference forms it; P = Q = W_a for an unpaired column) as float64 "
               "arrays of shape (padded // 6, n_columns, 6), padded = rows x components rounded "
               "up to a multiple of 6: element (r, f) of path S's micro-panel order at "
               "[r // 6, f, r % 6], r = kept row x components + component, the padding rows 0. "
               "isa as for _analyse (the packing is generic code: the same arrays).",
               py::arg("plane"), py::arg("layout"), py::arg("l"), py::arg("m"),
               py::arg("threads") = 1, py::kw_only(), py::arg("isa") = "best");
    module.def("plane_engines", &plane_engines_entry,
               "plane_engines(model, l, m, pol_map, *, _threads=1, _miscount=None): a test entry "
               "of path B's engine O (the engine rule's choice). model: an ndarray (m_time, "
               "m_chan, m_pol, n_l, n_m) of float32, float64, complex64 or complex128; l, m: "
               "float64 of n_l and n_m finite values with max(l^2) + max(m^2) < 1; pol_map: 1-D "
               "int64, values in "
               "[0, m_pol). Per model plane, a_time * m_chan + a_chan: None where its analysis "
               "rejects it (a referenced value not finite or too large), else (engine, n4, n8, "
               "F_O, F_R, M_O, M_R) of its counting pass: engine 'O' if 2 F_O <= F_R and M_O <= "
               "M_R, else 'R' (before the call's D-B2); n4 and n8 its O4 and O8 records; F_O "
               "and F_R the flops per sample of each engine, M_O and M_R the bytes of its packed "
               "plane. Every plane is also packed and its layout checked against the counting "
               "pass (RuntimeError where they differ). _threads: the workers (none of the "
               "values depends on them); _miscount ('o4', 'o8', 'rows', 'columns' or 'tiles'): "
               "a perturbation of the counts before the packing, which must then raise "
               "RuntimeError (the check's negative controls). A bad argument raises TypeError "
               "or ValueError naming it.",
               py::arg("model"), py::arg("l"), py::arg("m"), py::arg("pol_map"), py::kw_only(),
               py::arg("_threads") = 1, py::arg("_miscount") = py::none());
}
