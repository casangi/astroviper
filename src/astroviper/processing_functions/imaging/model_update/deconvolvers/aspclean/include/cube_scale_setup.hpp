// Private binding-side ownership of the small ASP setup. The cube imaging loop
// owns the dict and guarantees a fixed PSF within a cycle sequence. A weak
// reference prevents retaining a whole PSF cube or reusing a recycled address.
#pragma once
#include "asp_clean.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <memory>

namespace aspclean {
namespace py = pybind11;
struct CubeScaleSetup {
    py::weakref psf;
    py::tuple key;
    std::vector<ScaleSetup> planes;
    CubeScaleSetup(py::array image, py::tuple signature, size_t n)
        : psf(image), key(std::move(signature)), planes(n) {}
    CubeScaleSetup(const CubeScaleSetup&) = delete;
};

inline std::shared_ptr<CubeScaleSetup> cube_scale_setup(
    py::object owner, const char* backend, py::array psf,
    const std::vector<py::ssize_t>& shape, double width, int largest) {
    if (owner.is_none()) return {};
    auto cache = owner.cast<py::dict>();
    auto key = py::make_tuple(shape, psf.dtype(), width, largest);
    if (cache.contains(backend)) {
        auto entry = cache[backend].cast<std::shared_ptr<CubeScaleSetup>>();
        if (entry && entry->psf().is(psf) && entry->key.equal(key)) return entry;
    }
    auto entry = std::make_shared<CubeScaleSetup>(
        psf, key, static_cast<size_t>(shape[0]) * shape[1] * shape[2]);
    cache[backend] = py::cast(entry);
    return entry;
}
}  // namespace aspclean
