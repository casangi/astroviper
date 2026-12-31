// The dataset owns the NumPy storage. This binding adapter owns references and
// per-plane synchronization only until the native workers join this call.
#pragma once
#include "asp_clean.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <memory>

namespace aspclean {
namespace py = pybind11;
struct CubeScaleSetup {
    py::tuple buffers;
    std::vector<ScaleSetup> planes;
    CubeScaleSetup(py::tuple arrays, size_t n, size_t hx, size_t ny)
        : buffers(std::move(arrays)), planes(n) {
        auto widths = buffers[0].cast<py::array_t<double, 0>>();
        auto counts = buffers[1].cast<py::array_t<int, 0>>();
        auto sizes = buffers[2].cast<py::array_t<double, 0>>();
        auto x = buffers[3].cast<py::array_t<ScaleSetup::Complex, 0>>();
        auto y = buffers[4].cast<py::array_t<ScaleSetup::Complex, 0>>();
        for (size_t p = 0; p < n; ++p) {
            // A count of zero means missing; never index user-visible buffers
            // using a malformed count, including when several planes share a PSF.
            const int count = counts.data()[p];
            if (count < 0 || count > 5) throw py::value_error("invalid ASP_SCALE_COUNT");
            auto& entry = planes[p];
            if (count) {
                entry.ready_count = count;
                entry.ready_width = widths.data()[p];
                entry.ready_sizes = sizes.data() + 5 * p;
                entry.ready_x = x.data() + 4 * p * hx;
                entry.ready_y = y.data() + 4 * p * ny;
            } else {
                entry.width = widths.mutable_data() + p;
                entry.count = counts.mutable_data() + p;
                entry.sizes = sizes.mutable_data() + 5 * p;
                entry.x = x.mutable_data() + 4 * p * hx;
                entry.y = y.mutable_data() + 4 * p * ny;
            }
            entry.hx = hx;
            entry.ny = ny;
        }
    }
};

inline std::unique_ptr<CubeScaleSetup> cube_scale_setup(
    py::object owner, const char* backend, py::array psf,
    const std::vector<py::ssize_t>& shape, double width, int largest) {
    if (owner.is_none()) return {};
    auto buffers = py::module_::import(
        "astroviper.processing_functions.imaging.model_update.deconvolvers.aspclean.static_setup"
    ).attr("scale_buffers")(owner, shape, psf.dtype(), backend, width, largest);
    return std::make_unique<CubeScaleSetup>(buffers.cast<py::tuple>(),
        static_cast<size_t>(shape[0]) * shape[1] * shape[2], shape[4] / 2 + 1, shape[3]);
}
}  // namespace aspclean
