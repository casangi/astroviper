#pragma once

// Predicates of a fast module's binding: whether the reference binding would
// run a call with its arguments exactly as given (no conversion into a copy,
// no error), so that the fast entry may take it and otherwise declines it to
// the reference (its conversions, its bits, its exceptions). They mirror
// pybind11's argument matching and casters and the reference bindings'
// checks (require_c_contiguous, require_map, require_direction_cosines) as
// predicates, without raising and without allocating except for an aligned
// copy. For the bindings of generic units only (python/bindings.cpp): pybind11
// and these inline functions must stay out of an *_avx2.cpp unit.
//
// They are the helpers of fast/dft/python/bindings.cpp, which keeps its own
// copy of them (moving that copy here would be a separate change).

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace astroviper::fast::pyaccept {

namespace py = pybind11;

// The arguments matched to the parameters names[0 .. n) as pybind11 matches
// them, into bound[0 .. n) (null handles on entry), or false where the
// reference's call would fail: too many positional arguments, an unknown,
// repeated or missing name (the parameters from required on have defaults).
// Names are compared in place, so that matching allocates nothing and cannot
// raise (an unencodable name declines).
inline bool match(const char* const* names, std::size_t n, std::size_t required,
                  const py::tuple& args, const py::dict& kwargs, py::handle* bound) {
    if (args.size() > n) return false;
    for (std::size_t i = 0; i < args.size(); ++i) bound[i] = args[i].ptr();
    for (const auto& [key, value] : kwargs) {
        const char* const* found = std::find_if(names, names + n, [&](const char* name) {
            return PyUnicode_Check(key.ptr()) &&
                   PyUnicode_CompareWithASCIIString(key.ptr(), name) == 0;
        });
        if (found == names + n) return false;
        py::handle& slot = bound[static_cast<std::size_t>(found - names)];
        if (slot) return false;  // given by position and by name
        slot = value;
    }
    return std::all_of(bound, bound + required, [](py::handle h) { return bool(h); });
}

// NPY_ARRAY_ALIGNED of NumPy's C API (numpy/ndarraytypes.h, a stable ABI
// value); pybind11 names the C-contiguity flag (py::array::c_style) only.
constexpr int kNpyArrayAligned = 0x0100;

inline bool has_flag(const py::array& array, int flag) {
    return (array.flags() & flag) != 0;
}

// require_c_contiguous of the reference bindings: it checks the strides of the
// array's buffer, which NumPy exports in their canonical form for an array it
// flags C-contiguous (whatever the strides of axes of length 1), so it is
// NumPy's C-contiguous flag.
inline bool c_contiguous(const py::array& array) {
    return has_flag(array, py::array::c_style);
}

// array if NumPy flags it aligned, else an aligned C-contiguous copy of its
// bytes (same dtype), or nothing if the copy cannot be made.
inline std::optional<py::array> aligned(const py::array& array) {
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
    if (!array.dtype().equal(py::dtype::of<T>()) || !c_contiguous(array)) return std::nullopt;
    return array;
}

// An argument of visibility samples (sample_view.hpp), when the reference reads
// it as given: an ndarray of element type Single or Double in native byte
// order, with any strides and at any alignment. sample_view (array_dtype.hpp)
// gives its view once the shape is checked.
template <typename Single, typename Double>
std::optional<py::array> samples(py::handle object) {
    if (!object || !py::isinstance<py::array>(object)) return std::nullopt;
    auto array = py::reinterpret_borrow<py::array>(object);
    if (!array.dtype().equal(py::dtype::of<Single>()) &&
        !array.dtype().equal(py::dtype::of<Double>()))
        return std::nullopt;
    return array;
}

// pybind11's int caster with conversions, as the reference's
// processing_function_threads takes its value, or nothing where it refuses it.
inline std::optional<int> int_argument(py::handle object) {
    try {
        return py::cast<int>(object);
    } catch (const py::cast_error&) {
        return std::nullopt;
    }
}

// require_map of the reference bindings, on an aligned int64 map.
inline bool valid_map(const py::array& map, py::ssize_t length, std::int64_t limit) {
    if (map.ndim() != 1 || map.shape(0) != length) return false;
    const auto* values = static_cast<const std::int64_t*>(map.data());
    for (py::ssize_t i = 0; i < length; ++i) {
        if (values[i] < 0 || values[i] >= limit) return false;
    }
    return true;
}

// require_direction_cosines of the reference bindings, on aligned float64 l
// and m.
inline bool valid_direction_cosines(const py::array& l, const py::array& m, py::ssize_t n_l,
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

// The first byte of an array that is not empty, and the byte after its last.
inline std::pair<const char*, const char*> byte_range(const py::array& array) {
    const auto* first = static_cast<const char*>(array.data());
    const char* last = first;
    for (py::ssize_t axis = 0; axis < array.ndim(); ++axis) {
        const py::ssize_t reach = (array.shape(axis) - 1) * array.strides(axis);
        (reach < 0 ? first : last) += reach;
    }
    return {first, last + array.itemsize()};
}

// Whether the byte ranges of two arrays meet (for C-contiguous arrays: whether
// they share a byte).
inline bool overlaps(const py::array& a, const py::array& b) {
    if (a.size() == 0 || b.size() == 0) return false;
    const auto [a_begin, a_end] = byte_range(a);
    const auto [b_begin, b_end] = byte_range(b);
    return a_begin < b_end && b_begin < a_end;
}

}  // namespace astroviper::fast::pyaccept
