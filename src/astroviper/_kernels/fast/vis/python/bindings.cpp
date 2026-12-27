// The Python module of the fast visibility kernel. calculate_visibilities() has the arguments of
// the reference (visibility_kernel_cpp) after the instruction set. It returns "fast", or, with
// nothing written, "declined" for a call that the reference shall judge, which __init__.py then
// calls. Only a complex64 visibility, which the reference does not take, is judged here, with the
// errors that the reference has for a complex128 one. direction_offset can also be the phase centres
// (see __init__.py). Without an instruction set it only judges the call, for the version on the GPU
// (gpu/vis.py), which takes the same calls.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <complex>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

#include "isa.hpp"
#include "packed_beam_model.hpp"
#include "pyaccept.hpp"
#include "scalar_buffer.hpp"
#include "strict_fp.hpp"
#include "vis_fast.hpp"

namespace py = pybind11;
using vis_fast::i64;

namespace {

constexpr const char* kFast = "fast";
constexpr const char* kDeclined = "declined";

template <typename T>
bool has_dtype(const py::array& array) {
    return array.dtype().equal(py::dtype::of<T>());
}

// The size of an axis, or -1 without the axis.
i64 size(const py::array& array, int axis) {
    return axis < array.ndim() ? static_cast<i64>(array.shape(axis)) : -1;
}

// Whether the reference would take an input as it is, and the call can too; sets its pointer.
template <typename T>
bool take(const py::array& array, std::initializer_list<i64> shape, const py::array& visibility, const T*& data) {
    namespace pyaccept = astroviper::fast::pyaccept;
    int axis = 0;
    if (array.ndim() != static_cast<py::ssize_t>(shape.size())) return false;
    for (const i64 length : shape)
        if (size(array, axis++) != length) return false;
    data = static_cast<const T*>(array.data());
    return has_dtype<T>(array) && pyaccept::c_contiguous(array) && !pyaccept::overlaps(visibility, array);
}

bool all_below(const i64* values, i64 n, i64 limit) {
    for (i64 i = 0; i < n; ++i) {
        const i64 value = astroviper::scalar_load(values, i);
        if (value < 0 || value >= limit) return false;
    }
    return true;
}

const char* calculate_visibilities(const std::optional<std::string>& isa, py::array visibility, py::array uvw,
                               py::array antenna1, py::array antenna2, py::array frequency,
                               py::array correlation_index, py::array flux, py::array direction_offset,
                               py::array source_ra_dec, py::array pointing_ra_dec, py::array beam_model_map,
                               py::list beam_models, py::array parallactic_angle, py::array elevation,
                               py::array receptor_position_angle, py::array corrected_angle, bool circular_receptors,
                               py::array mueller_selection, int processing_function_threads,
                               const std::optional<py::array>& array_velocity,
                               const std::optional<py::array>& frequency_factor, double channel_width,
                               bool hanning_smoothing, const std::optional<py::array>& uvw_rotation,
                               const std::optional<py::array>& pointing_motion,
                               const std::optional<py::array>& mean_antenna_weight,
                               const std::optional<py::array>& mean_antenna_map) {
    vis_fast::Call call;
    call.single = has_dtype<std::complex<float>>(visibility);
    if (call.single) beam_model::checked_buffer<std::complex<float>>(visibility, "visibility", 4, true);
    if (!(call.single || has_dtype<std::complex<double>>(visibility)) || visibility.ndim() != 4 ||
        !astroviper::fast::pyaccept::c_contiguous(visibility) || !visibility.writeable())
        return kDeclined;
    call.visibility = visibility.mutable_data();
    call.n_time = size(visibility, 0);
    call.n_baseline = size(visibility, 1);
    call.n_frequency = size(visibility, 2);
    call.n_polarization = size(visibility, 3);
    call.n_source = size(source_ra_dec, 1);
    call.n_antenna = size(beam_model_map, 0);
    call.n_mean_antenna = mean_antenna_weight ? size(*mean_antenna_weight, 0) : 0;
    call.n_mueller = size(mueller_selection, 0);
    const auto one_or = [](i64 all, i64 length) { return length == 1 ? 1 : all; };
    call.n_flux_time = one_or(call.n_time, size(flux, 1));
    call.n_flux_frequency = one_or(call.n_frequency, size(flux, 2));
    call.n_offset_time = one_or(call.n_time, size(direction_offset, 0));
    call.n_source_time = one_or(call.n_time, size(source_ra_dec, 0));
    call.n_pointing_time = one_or(call.n_time, size(pointing_ra_dec, 0));
    call.n_pointing_antenna = one_or(call.n_antenna, size(pointing_ra_dec, 1));
    call.circular_receptors = circular_receptors;
    call.processing_function_threads = processing_function_threads;
    call.channel_width = channel_width;
    call.hanning_smoothing = hanning_smoothing;

    const py::array& out = visibility;
    const i64 n_observing = call.n_antenna - call.n_mean_antenna;
    const auto take_effect = [&](const std::optional<py::array>& array, std::initializer_list<i64> shape,
                                 const double*& data) { return !array || take(*array, shape, out, data); };
    const i64 n_model = static_cast<i64>(beam_models.size());
    if (!take(uvw, {call.n_time, call.n_baseline, 3}, out, call.uvw) ||
        !take(antenna1, {call.n_baseline}, out, call.antenna1) ||
        !take(antenna2, {call.n_baseline}, out, call.antenna2) ||
        !take(frequency, {call.n_frequency}, out, call.frequency) ||
        !take(correlation_index, {call.n_polarization}, out, call.correlation_index) ||
        !take(flux, {call.n_source, call.n_flux_time, call.n_flux_frequency, 4}, out, call.flux) ||
        !(direction_offset.ndim() == 2
              ? take(direction_offset, {call.n_offset_time, 2}, out, call.phase_center_ra_dec)
              : take(direction_offset, {call.n_offset_time, call.n_source, 3}, out, call.direction_offset)) ||
        !take(source_ra_dec, {call.n_source_time, call.n_source, 2}, out, call.source_ra_dec) ||
        !take(pointing_ra_dec, {call.n_pointing_time, call.n_pointing_antenna, 2}, out, call.pointing_ra_dec) ||
        !take(beam_model_map, {call.n_antenna}, out, call.beam_model_map) ||
        !take(parallactic_angle, {call.n_time, call.n_antenna}, out, call.parallactic_angle) ||
        !take(elevation, {call.n_time, call.n_antenna}, out, call.elevation) ||
        !take(receptor_position_angle, {call.n_time, call.n_antenna}, out, call.receptor_position_angle) ||
        !take(corrected_angle, {call.n_time, call.n_antenna}, out, call.corrected_angle) ||
        !take(mueller_selection, {call.n_mueller}, out, call.mueller_selection) ||
        !take_effect(array_velocity, {call.n_time, 3}, call.array_velocity) ||
        !take_effect(frequency_factor, {call.n_time}, call.frequency_factor) ||
        !take_effect(uvw_rotation, {call.n_time, 3}, call.uvw_rotation) ||
        !take_effect(pointing_motion, {call.n_time, 2}, call.pointing_motion) ||
        !take_effect(mean_antenna_weight, {call.n_mean_antenna}, call.mean_antenna_weight) ||
        (array_velocity && call.phase_center_ra_dec == nullptr) || n_observing <= 0 ||
        mean_antenna_weight.has_value() != mean_antenna_map.has_value() ||
        (mean_antenna_map && (!take(*mean_antenna_map, {n_observing}, out, call.mean_antenna_map) ||
                              !all_below(call.mean_antenna_map, n_observing, call.n_mean_antenna))) ||
        !all_below(call.correlation_index, call.n_polarization, 4) ||
        !all_below(call.mueller_selection, call.n_mueller, 16) ||
        !all_below(call.antenna1, call.n_baseline, n_observing) ||
        !all_below(call.antenna2, call.n_baseline, n_observing) ||
        !all_below(call.beam_model_map, call.n_antenna, n_model))
        return kDeclined;
    std::vector<py::buffer_info> keep;  // the buffers of the beam models
    try {
        for (const py::handle model : beam_models)
            call.beam_models.push_back(
                beam_model::beam_model_from_dict(py::cast<py::dict>(model), call.n_frequency, keep, "beam_models"));
    } catch (const std::exception&) {  // the reference raises its own error for this model
        return kDeclined;
    }
    if (isa) {
        const astroviper::fast::Isa routines = astroviper::fast::parse_isa(*isa);
        py::gil_scoped_release release;
        vis_fast::calculate_visibilities(call, routines);
    }
    return kFast;
}

py::array_t<double> radial_table() {
    using Table = vis_fast::RadialTable;
    return py::array_t<double>({Table::kIntervals, Table::kPowers, Table::kOrders},
                               &vis_fast::radial_table().coefficient[0][0][0]);
}

using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Integers = py::array_t<i64, py::array::c_style | py::array::forcecast>;

py::tuple antenna_uvw(const Doubles& uvw, const Integers& antenna1, const Integers& antenna2, i64 n_antenna) {
    const i64 n_time = size(uvw, 0), n_baseline = size(uvw, 1);
    if (uvw.ndim() != 3 || size(uvw, 2) != 3 || antenna1.ndim() != 1 || size(antenna1, 0) != n_baseline ||
        antenna2.ndim() != 1 || size(antenna2, 0) != n_baseline)
        throw py::value_error("uvw must have shape [n_time, n_baseline, 3], antenna1 and antenna2 [n_baseline]");
    if (!all_below(antenna1.data(), n_baseline, n_antenna) || !all_below(antenna2.data(), n_baseline, n_antenna))
        throw py::value_error("antenna1 and antenna2 must be in 0..n_antenna-1");
    const vis_fast::AntennaUvw antennas(antenna1.data(), antenna2.data(), n_baseline, n_antenna);
    py::array_t<double> of_antennas({n_time, n_antenna, i64{3}}), difference(n_time);
    for (i64 t = 0; t < n_time; ++t)
        difference.mutable_at(t) = antennas.solve(uvw.data() + 3 * n_baseline * t, of_antennas.mutable_data(t));
    return py::make_tuple(of_antennas, difference);
}

}  // namespace

PYBIND11_MODULE(_vis_fast_ext, module) {
    module.doc() = "Fast visibilities of point sources with the beam and pointing of each antenna";
    module.attr("ISA") = astroviper::fast::best_isa() == astroviper::fast::Isa::avx2 ? "avx2" : "generic";
    module.attr("DECLINED") = kDeclined;
    module.attr("UVW_TOLERANCE") = vis_fast::kUvwTolerance;
    module.attr("RADIAL_INTERVALS_PER_UNIT") = vis_fast::RadialTable::kIntervalsPerUnit;
    module.attr("RADIAL_END") = vis_fast::RadialTable::kEnd;
    module.attr("RADIAL_ORDERS") = vis_fast::RadialTable::kOrders;
    module.def("calculate_visibilities", &calculate_visibilities, py::arg("isa"), py::pos_only(), py::arg("visibility"),
               py::arg("uvw"), py::arg("antenna1"), py::arg("antenna2"), py::arg("frequency"),
               py::arg("correlation_index"), py::arg("point_source_flux"), py::arg("direction_offset"),
               py::arg("point_source_ra_dec"), py::arg("pointing_ra_dec"), py::arg("beam_model_map"),
               py::arg("beam_models"), py::arg("parallactic_angle"), py::arg("elevation"),
               py::arg("receptor_position_angle"), py::arg("corrected_angle"), py::arg("circular_receptors"),
               py::arg("mueller_selection"), py::arg("processing_function_threads") = 1, py::kw_only(),
               py::arg("array_velocity") = py::none(), py::arg("frequency_factor") = py::none(),
               py::arg("channel_width") = 0.0, py::arg("hanning_smoothing") = false,
               py::arg("uvw_rotation") = py::none(), py::arg("pointing_motion") = py::none(),
               py::arg("mean_antenna_weight") = py::none(), py::arg("mean_antenna_map") = py::none(),
               "Adds the visibilities to `visibility` (complex64 or complex128) and returns 'fast', or writes "
               "nothing and returns 'declined'. isa: 'best', 'generic', or None, which returns the same and "
               "calculates nothing.");
    module.def("radial_table", &radial_table,
               "A copy of the table T[n_interval, n_power, RADIAL_ORDERS] of the aperture models (vis_kernels.hpp):\n"
               "J_(n+1)(k) / k = sum over p of T[i, p, n] t**p for 0 <= k < RADIAL_END, where\n"
               "i + (1 + t) / 2 = RADIAL_INTERVALS_PER_UNIT k with an integer i and -1 <= t < 1.");
    module.def("antenna_uvw", &antenna_uvw, py::arg("uvw"), py::arg("antenna1"), py::arg("antenna2"),
               py::arg("n_antenna"),
               "The uvw [n_time, n_antenna, 3] of the antennas, and for each time the largest difference (m) between "
               "uvw and those of antenna1 minus those of antenna2.");
}
