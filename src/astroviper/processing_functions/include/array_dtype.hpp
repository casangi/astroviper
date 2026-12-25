#pragma once

#include <pybind11/numpy.h>
#include "sample_view.hpp"
#include <array>
#include <bit>
#include <complex>
#include <stdexcept>
#include <string>

namespace astroviper {
// NumPy's dtype.name omits byte order. Include dtype.str and the effective
// order so swapped float64 is distinguishable from native float64. Call only
// with the GIL held; this reads metadata and never converts array storage.
inline std::string dtype_error(const pybind11::array& array, const char* name,
                               const char* expected) {
    const auto dtype = array.dtype();
    const bool native = pybind11::cast<bool>(dtype.attr("isnative"));
    const auto order = pybind11::cast<std::string>(dtype.attr("byteorder"));
    const char* native_order = std::endian::native == std::endian::little
        ? "little-endian" : "big-endian";
    const char* actual_order = order == ">" ? "big-endian" : order == "<" ? "little-endian"
        : order == "|" ? "byte-order independent" : native_order;
    return std::string(name) + (native ? " has wrong dtype; " : " has non-native byte order; ") +
        "expected native " + expected + " (" + native_order + "), got " +
        pybind11::cast<std::string>(dtype.attr("name")) + " (" +
        pybind11::cast<std::string>(dtype.attr("str")) + ", " + actual_order +
        "); no implicit conversion is performed";
}

template <typename T>
inline void require_dtype(const pybind11::array& array, const char* name) {
    const auto expected = pybind11::dtype::of<T>();
    if (!array.dtype().equal(expected)) {
        const auto expected_name = pybind11::cast<std::string>(expected.attr("name"));
        throw std::runtime_error(dtype_error(array, name, expected_name.c_str()));
    }
}

// The view of a read-only argument of visibility samples, of single or double
// precision, any strides and the given shape (time, baseline, channel,
// polarization). Another element type or shape is refused: no implicit
// conversion is performed.
template <typename Single, typename Double>
SampleView<Single, Double> sample_view(const pybind11::array& array,
                                       const std::array<pybind11::ssize_t, 4>& shape,
                                       const char* name, const char* types) {
    const bool single = array.dtype().equal(pybind11::dtype::of<Single>());
    if (!single && !array.dtype().equal(pybind11::dtype::of<Double>()))
        throw std::runtime_error(dtype_error(array, name, types));
    if (array.ndim() != 4)
        throw std::runtime_error(std::string(name) +
                                 " must be 4-D (n_time, n_baseline, n_vis_chan, n_pol)");
    std::array<std::ptrdiff_t, 4> strides;
    for (int axis = 0; axis < 4; ++axis) {
        if (array.shape(axis) != shape[axis])
            throw std::runtime_error(std::string(name) + " has the wrong shape: " +
                                     std::to_string(array.shape(axis)) + " elements along axis " +
                                     std::to_string(axis) + ", expected " +
                                     std::to_string(shape[axis]));
        strides[axis] = array.strides(axis);
    }
    return {array.data(), strides, single};
}

inline RealSamples real_samples(const pybind11::array& array,
                                const std::array<pybind11::ssize_t, 4>& shape, const char* name) {
    return sample_view<float, double>(array, shape, name, "float32 or float64");
}

inline ComplexSamples complex_samples(const pybind11::array& array,
                                      const std::array<pybind11::ssize_t, 4>& shape,
                                      const char* name) {
    return sample_view<std::complex<float>, std::complex<double>>(array, shape, name,
                                                                  "complex64 or complex128");
}
}  // namespace astroviper
