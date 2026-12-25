#pragma once

// Python arguments of the kernels that evaluate beam models: checked buffers
// and the packed beam models of the Python function pack_beam_models().

#include "array_dtype.hpp"
#include "scalar_buffer.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "beam_model.hpp"

namespace beam_model {

namespace py = pybind11;

/**
 * Validate dtype / contiguity / dimensionality of a Python-owned array and
 * return its buffer (no copy, no implicit conversion).  Follows the AstroVIPER
 * Python<->C++ memory contract (processing_functions/AGENTS.md).
 */
template <typename T>
py::buffer_info checked_buffer(const py::array& arr, const char* name, int ndim, bool writable) {
    astroviper::require_dtype<T>(arr, name);
    if (!(arr.flags() & py::array::c_style)) {
        throw std::runtime_error(std::string(name) +
                                 " must be C-contiguous (use np.ascontiguousarray; no copy is made)");
    }
    if (writable && !arr.writeable()) {
        throw std::runtime_error(std::string(name) + " must be writeable (modified in place)");
    }
    py::buffer_info info = arr.request(writable);
    if (info.ndim != ndim) {
        throw std::runtime_error(std::string(name) + " must be a " + std::to_string(ndim) + "-D array");
    }
    return info;
}

template <typename T>
const T* ptr_of(const py::buffer_info& info) {
    return static_cast<const T*>(info.ptr);
}

inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

/** A buffer of one array of a beam model, kept alive in `keep`. */
template <typename T>
const py::buffer_info& model_buffer(const py::dict& model, const char* key, int ndim, const std::string& name,
                                    std::vector<py::buffer_info>& keep) {
    const std::string label = name + "['" + key + "']";
    keep.push_back(checked_buffer<T>(py::cast<py::array>(model[key]), label.c_str(), ndim, false));
    return keep.back();
}

/** An element of the list that pack_beam_models() returns, with its buffers kept alive in `keep`. */
inline BeamModel beam_model_from_dict(const py::dict& d, std::int64_t n_frequency,
                                      std::vector<py::buffer_info>& keep, const std::string& name) {
    BeamModel model;
    const std::string kind = py::cast<std::string>(d["kind"]);
    model.max_rad_1GHz = py::cast<double>(d["max_rad_1GHz"]);
    if (kind == "analytic") {
        model.kind = BeamModel::Kind::analytic;
        const std::string func = py::cast<std::string>(d["func"]);
        if (func == "none") model.function = BeamModel::Function::none;
        else if (func == "casa_airy") model.function = BeamModel::Function::casa_airy;
        else if (func == "airy") model.function = BeamModel::Function::airy;
        else throw std::runtime_error("Unknown analytic beam function '" + func + "'");
        model.dish_diameter = py::cast<double>(d["dish_diameter"]);
        model.blockage_diameter = py::cast<double>(d["blockage_diameter"]);
    } else if (kind == "polynomial") {
        model.kind = BeamModel::Kind::polynomial;
        const py::buffer_info& coefficients = model_buffer<double>(d, "coefficients", 2, name, keep);
        require(coefficients.shape[0] == n_frequency,
                name + "['coefficients'] must have shape [n_frequency, n_coefficient]");
        model.poly_coefficients = ptr_of<double>(coefficients);
        model.n_poly_coefficient = coefficients.shape[1];
        model.poly_n_sample = py::cast<std::int64_t>(d["n_sample"]);
        require(model.poly_n_sample >= 0 && model.poly_n_sample != 1,
                "beam polynomial n_sample must be 0 (exact radius) or at least 2");
    } else if (kind == "aperture") {
        model.kind = BeamModel::Kind::aperture;
        const auto& coefficients = model_buffer<std::complex<double>>(d, "coefficients", 4, name, keep);
        model.n_elevation = coefficients.shape[0];
        model.n_coefficient = coefficients.shape[2];
        require(model.n_elevation > 0 && coefficients.shape[1] == n_frequency && coefficients.shape[3] == 4,
                name + "['coefficients'] must have shape [n_elevation, n_frequency, n_coefficient, 4]");
        model.aperture_coefficients = ptr_of<std::complex<double>>(coefficients);
        const auto of_channels = [&](const char* key) {
            const py::buffer_info& info = model_buffer<double>(d, key, 2, name, keep);
            require(info.shape[0] == model.n_elevation && info.shape[1] == n_frequency,
                    name + "['" + key + "'] must have shape [n_elevation, n_frequency]");
            return ptr_of<double>(info);
        };
        model.radius = of_channels("radius");
        model.axis_ratio = of_channels("axis_ratio");
        const py::buffer_info& elevation = model_buffer<double>(d, "elevation", 1, name, keep);
        require(elevation.shape[0] == model.n_elevation, name + "['elevation'] must have shape [n_elevation]");
        model.elevation = ptr_of<double>(elevation);
        const auto of_coefficients = [&](const char* key) {
            const py::buffer_info& info = model_buffer<std::int64_t>(d, key, 1, name, keep);
            require(info.shape[0] == model.n_coefficient, name + "['" + key + "'] must have shape [n_coefficient]");
            return ptr_of<std::int64_t>(info);
        };
        model.radial_order = of_coefficients("radial_order");
        model.azimuthal_frequency = of_coefficients("azimuthal_frequency");
        for (std::int64_t i = 0; i < model.n_coefficient; ++i) {
            const std::int64_t n = astroviper::scalar_load(model.radial_order, i);
            const std::int64_t m = astroviper::scalar_load(model.azimuthal_frequency, i);
            require(n >= 0 && m >= -n && m <= n, name + ": a radial order n must be at least 0 and |m| at most n");
            model.max_radial_order = std::max(model.max_radial_order, n);
        }
    } else {
        throw std::runtime_error("Unknown packed beam model kind '" + kind + "'");
    }
    return model;
}

}  // namespace beam_model
