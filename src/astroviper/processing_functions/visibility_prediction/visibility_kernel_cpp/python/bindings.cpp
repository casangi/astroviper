#include "packed_beam_model.hpp"
#include "scalar_buffer.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <complex>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "../include/visibility_kernel.hpp"

namespace py = pybind11;
using beam_model::beam_model_from_dict;
using beam_model::BeamModel;
using beam_model::checked_buffer;
using beam_model::ptr_of;
using beam_model::require;

namespace {

void calculate_visibilities_py(py::array visibility, py::array uvw, py::array antenna1, py::array antenna2,
                               py::array frequency, py::array correlation_index, py::array flux,
                               py::array direction_offset, py::array source_ra_dec, py::array pointing_ra_dec,
                               py::array beam_model_map, py::list beam_models, py::array parallactic_angle,
                               py::array elevation, py::array receptor_position_angle, py::array corrected_angle,
                               bool circular_receptors, py::array mueller_selection,
                               int processing_function_threads) {
    const auto visibility_info = checked_buffer<std::complex<double>>(visibility, "visibility", 4, true);
    const auto uvw_info = checked_buffer<double>(uvw, "uvw", 3, false);
    const auto antenna1_info = checked_buffer<std::int64_t>(antenna1, "antenna1", 1, false);
    const auto antenna2_info = checked_buffer<std::int64_t>(antenna2, "antenna2", 1, false);
    const auto frequency_info = checked_buffer<double>(frequency, "frequency", 1, false);
    const auto correlation_info = checked_buffer<std::int64_t>(correlation_index, "correlation_index", 1, false);
    const auto flux_info = checked_buffer<std::complex<double>>(flux, "point_source_flux", 4, false);
    const auto offset_info = checked_buffer<double>(direction_offset, "direction_offset", 3, false);
    const auto source_info = checked_buffer<double>(source_ra_dec, "point_source_ra_dec", 3, false);
    const auto pointing_info = checked_buffer<double>(pointing_ra_dec, "pointing_ra_dec", 3, false);
    const auto map_info = checked_buffer<std::int64_t>(beam_model_map, "beam_model_map", 1, false);
    const auto parallactic_info = checked_buffer<double>(parallactic_angle, "parallactic_angle", 2, false);
    const auto elevation_info = checked_buffer<double>(elevation, "elevation", 2, false);
    const auto receptor_info = checked_buffer<double>(receptor_position_angle, "receptor_position_angle", 2, false);
    const auto corrected_info = checked_buffer<double>(corrected_angle, "corrected_angle", 2, false);
    const auto mueller_info = checked_buffer<std::int64_t>(mueller_selection, "mueller_selection", 1, false);

    visibility_kernel::Inputs in;
    in.n_time = visibility_info.shape[0];
    in.n_baseline = visibility_info.shape[1];
    in.n_frequency = visibility_info.shape[2];
    in.n_polarization = visibility_info.shape[3];
    in.n_source = source_info.shape[1];
    in.n_antenna = map_info.shape[0];
    in.n_mueller = mueller_info.shape[0];
    in.n_flux_time = flux_info.shape[1];
    in.n_flux_frequency = flux_info.shape[2];
    in.n_offset_time = offset_info.shape[0];
    in.n_source_time = source_info.shape[0];
    in.n_pointing_time = pointing_info.shape[0];
    in.n_pointing_antenna = pointing_info.shape[1];

    require(uvw_info.shape[0] == in.n_time && uvw_info.shape[1] == in.n_baseline && uvw_info.shape[2] == 3,
            "uvw must have shape [n_time, n_baseline, 3]");
    require(antenna1_info.shape[0] == in.n_baseline && antenna2_info.shape[0] == in.n_baseline,
            "antenna1/antenna2 must have shape [n_baseline]");
    require(frequency_info.shape[0] == in.n_frequency, "frequency must have shape [n_frequency]");
    require(correlation_info.shape[0] == in.n_polarization, "correlation_index must have shape [n_polarization]");
    require(flux_info.shape[0] == in.n_source && flux_info.shape[3] == 4 &&
                (in.n_flux_time == 1 || in.n_flux_time == in.n_time) &&
                (in.n_flux_frequency == 1 || in.n_flux_frequency == in.n_frequency),
            "point_source_flux must have shape [n_source, n_time|1, n_frequency|1, 4]");
    require((in.n_offset_time == 1 || in.n_offset_time == in.n_time) && offset_info.shape[1] == in.n_source &&
                offset_info.shape[2] == 3,
            "direction_offset must have shape [n_time|1, n_source, 3]");
    require((in.n_source_time == 1 || in.n_source_time == in.n_time) && source_info.shape[2] == 2,
            "point_source_ra_dec must have shape [n_time|1, n_source, 2]");
    require((in.n_pointing_time == 1 || in.n_pointing_time == in.n_time) &&
                (in.n_pointing_antenna == 1 || in.n_pointing_antenna == in.n_antenna) && pointing_info.shape[2] == 2,
            "pointing_ra_dec must have shape [n_time|1, n_antenna|1, 2]");
    for (const auto& [info, name] : {std::pair{&parallactic_info, "parallactic_angle"}, {&elevation_info, "elevation"},
                                     {&receptor_info, "receptor_position_angle"}, {&corrected_info, "corrected_angle"}})
        require(info->shape[0] == in.n_time && info->shape[1] == in.n_antenna,
                std::string(name) + " must have shape [n_time, n_antenna]");

    in.uvw = ptr_of<double>(uvw_info);
    in.antenna1 = ptr_of<std::int64_t>(antenna1_info);
    in.antenna2 = ptr_of<std::int64_t>(antenna2_info);
    in.frequency = ptr_of<double>(frequency_info);
    in.correlation_index = ptr_of<std::int64_t>(correlation_info);
    in.flux = ptr_of<std::complex<double>>(flux_info);
    in.direction_offset = ptr_of<double>(offset_info);
    in.source_ra_dec = ptr_of<double>(source_info);
    in.pointing_ra_dec = ptr_of<double>(pointing_info);
    in.beam_model_map = ptr_of<std::int64_t>(map_info);
    in.parallactic_angle = ptr_of<double>(parallactic_info);
    in.elevation = ptr_of<double>(elevation_info);
    in.receptor_position_angle = ptr_of<double>(receptor_info);
    in.corrected_angle = ptr_of<double>(corrected_info);
    in.circular_receptors = circular_receptors;
    in.mueller_selection = ptr_of<std::int64_t>(mueller_info);

    const auto require_indices = [](const std::int64_t* values, std::int64_t n, std::int64_t size, const char* message) {
        for (std::int64_t i = 0; i < n; ++i) {
            const std::int64_t value = astroviper::scalar_load(values, i);
            require(value >= 0 && value < size, message);
        }
    };
    require_indices(in.correlation_index, in.n_polarization, 4, "correlation_index values must be in 0..3");
    require_indices(in.mueller_selection, in.n_mueller, 16, "mueller_selection values must be in 0..15");
    require_indices(in.antenna1, in.n_baseline, in.n_antenna, "antenna indices must be in 0..n_antenna-1");
    require_indices(in.antenna2, in.n_baseline, in.n_antenna, "antenna indices must be in 0..n_antenna-1");
    require_indices(in.beam_model_map, in.n_antenna, static_cast<std::int64_t>(beam_models.size()),
                    "beam_model_map must index beam_models");

    std::vector<py::buffer_info> keep;  // keeps beam-model buffers alive during compute
    std::vector<BeamModel> models;
    for (auto item : beam_models)
        models.push_back(beam_model_from_dict(py::cast<py::dict>(item), in.n_frequency, keep,
                                              "beam_models[" + std::to_string(models.size()) + "]"));

    auto* visibility_ptr = static_cast<std::complex<double>*>(visibility_info.ptr);
    {
        py::gil_scoped_release release;
        visibility_kernel::calculate_visibilities(visibility_ptr, in, models, processing_function_threads);
    }
}

}  // namespace

PYBIND11_MODULE(_visibility_kernel_ext, m) {
    m.doc() = "Point-source visibility DFT kernel with direction-dependent antenna beams";
    m.attr("BLOCK_BYTES") = visibility_kernel::kBlockBytes;
    m.def("calculate_visibilities", &calculate_visibilities_py, py::arg("visibility"), py::arg("uvw"),
          py::arg("antenna1"), py::arg("antenna2"), py::arg("frequency"), py::arg("correlation_index"),
          py::arg("point_source_flux"), py::arg("direction_offset"), py::arg("point_source_ra_dec"),
          py::arg("pointing_ra_dec"), py::arg("beam_model_map"), py::arg("beam_models"),
          py::arg("parallactic_angle"), py::arg("elevation"), py::arg("receptor_position_angle"), py::arg("corrected_angle"),
          py::arg("circular_receptors"), py::arg("mueller_selection"), py::arg("processing_function_threads") = 1,
          "Add the visibilities of point sources to `visibility` in place (complex128, C-contiguous).");
}
