#include "array_alignment.hpp"
#include "packed_beam_model.hpp"
#include "parallel_for.hpp"
#include "scalar_buffer.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <complex>
#include <cstdint>
#include <vector>

namespace py = pybind11;
using beam_model::checked_buffer;
using beam_model::ptr_of;
using beam_model::require;

namespace {

void sample_jones_py(py::array jones, const py::dict& packed_model, py::array lm, py::array frequency,
                     py::array elevation, int processing_function_threads) {
    const auto jones_info = checked_buffer<std::complex<double>>(jones, "jones", 3, true);
    const auto lm_info = checked_buffer<double>(lm, "lm", 2, false);
    const auto frequency_info = checked_buffer<double>(frequency, "frequency", 1, false);
    const auto elevation_info = checked_buffer<double>(elevation, "elevation", 1, false);
    const std::int64_t n_direction = lm_info.shape[0], n_frequency = frequency_info.shape[0];
    require(lm_info.shape[1] == 2, "lm must have shape [n_direction, 2]");
    require(elevation_info.shape[0] == n_direction, "elevation must have shape [n_direction]");
    require(jones_info.shape[0] == n_direction && jones_info.shape[1] == n_frequency && jones_info.shape[2] == 4,
            "jones must have shape [n_direction, n_frequency, 4]");
    astroviper::require_aligned(jones, "jones");
    std::vector<py::buffer_info> keep;  // keeps the buffers of the model alive during compute
    const beam_model::BeamModel model =
        beam_model::beam_model_from_dict(packed_model, n_frequency, keep, "packed_model");
    auto* const jones_ptr = static_cast<std::complex<double>*>(jones_info.ptr);
    const double* const lm_ptr = ptr_of<double>(lm_info);
    const double* const frequency_ptr = ptr_of<double>(frequency_info);
    const double* const elevation_ptr = ptr_of<double>(elevation_info);
    py::gil_scoped_release release;
    astroviper::parallel_for(processing_function_threads, n_direction, [&](std::int64_t begin, std::int64_t end) {
        std::vector<double> work;
        for (std::int64_t i = begin; i < end; ++i)
            beam_model::sample_jones(model, astroviper::scalar_load(lm_ptr, 2 * i),
                                     astroviper::scalar_load(lm_ptr, 2 * i + 1),
                                     astroviper::scalar_load(elevation_ptr, i), frequency_ptr, n_frequency,
                                     jones_ptr + 4 * n_frequency * i, work);
    });
}

}  // namespace

PYBIND11_MODULE(_beam_model_ext, m) {
    m.doc() = "Jones matrices of the packed beam models";
    m.def("sample_jones", &sample_jones_py, py::arg("jones"), py::arg("packed_model"), py::arg("lm"),
          py::arg("frequency"), py::arg("elevation"), py::arg("processing_function_threads") = 1,
          "Write the Jones matrices [J_pp, J_pq, J_qp, J_qq] at each direction and frequency into `jones` "
          "(complex128, C-contiguous).");
    m.def("bessel_j1", &beam_model::bessel_j1, py::arg("x"),
          "Bessel J1 (the Cephes algorithm, which scipy.special.j1 uses).");
    m.def(
        "bessel_j_over_x",
        [](double x, std::int64_t n_max) {
            require(x >= 0.0 && n_max >= 0, "x and n_max must not be negative");
            std::vector<double> values(static_cast<std::size_t>(n_max + 1));
            beam_model::bessel_j_over_x(x, n_max, values.data());
            return values;
        },
        py::arg("x"), py::arg("n_max"), "J_{n + 1}(x) / x for n = 0 .. n_max.");
}
