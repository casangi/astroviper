#pragma once

// Checks of the arguments of a kernel in its binding, before the loops.

#include "array_dtype.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace astroviper {

/**
 * Validate dtype / contiguity / dimensionality of a Python-owned array and
 * return its buffer (no copy, no implicit conversion).  Follows the AstroVIPER
 * Python<->C++ memory contract (processing_functions/AGENTS.md).
 */
template <typename T>
pybind11::buffer_info checked_buffer(const pybind11::array& arr, const char* name, int ndim, bool writable) {
    require_dtype<T>(arr, name);
    if (!(arr.flags() & pybind11::array::c_style)) {
        throw std::runtime_error(std::string(name) +
                                 " must be C-contiguous (use np.ascontiguousarray; no copy is made)");
    }
    if (writable && !arr.writeable()) {
        throw std::runtime_error(std::string(name) + " must be writeable (modified in place)");
    }
    pybind11::buffer_info info = arr.request(writable);
    if (info.ndim != ndim) {
        throw std::runtime_error(std::string(name) + " must be a " + std::to_string(ndim) + "-D array");
    }
    return info;
}

template <typename T>
const T* ptr_of(const pybind11::buffer_info& info) {
    return static_cast<const T*>(info.ptr);
}

inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

}  // namespace astroviper
