#include "array_dtype.hpp"
#include "checked_buffer.hpp"
#include "scalar_buffer.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../include/aw_projection_grid.hpp"

namespace py = pybind11;
using astroviper::checked_buffer;
using astroviper::require;
using astroviper::scalar_load;
using aw_projection::Inputs;

namespace {

using Shape = std::vector<py::ssize_t>;

// The arguments that both functions take, as Python gives them.
struct SharedArguments {
    py::array uvw, frequency, time_map, frequency_map, correlation_index, plane_correlation_index, antenna1, antenna2,
        phase_center_lm, pointing_lm, antenna_axes, receptor_angle, corrected_angle;
    bool circular_receptors;
    py::array beam_model_map, table, table_index, table_frequency, table_support, table_step, mueller_element;
    double w_layer, w_layer_width;
    bool w_term;
    py::array image_center_lm, cell_uv;
};

[[noreturn]] void refuse(const char* name, const std::string& value, const std::string& rule) {
    throw std::runtime_error(std::string(name) + " " + rule + ", got " + value);
}

std::string text(const Shape& shape) {
    std::string result = "(";
    for (const py::ssize_t size : shape) result += (result.size() > 1 ? ", " : "") + std::to_string(size);
    return result + ")";
}

// The values of an array that the kernel reads. Its dtype, layout and shape are checked.
template <typename T>
const T* values_of(const py::array& array, const char* name, const Shape& shape) {
    const py::buffer_info info = checked_buffer<T>(array, name, static_cast<int>(shape.size()), false);
    if (info.shape != shape) refuse(name, text(info.shape), "must have shape " + text(shape));
    return static_cast<const T*>(info.ptr);
}

const std::int64_t* indices_of(const py::array& array, const char* name, const Shape& shape, std::int64_t size,
                               std::int64_t lowest = 0) {
    const std::int64_t* values = values_of<std::int64_t>(array, name, shape);
    for (py::ssize_t i = 0; i < array.size(); ++i) {
        const std::int64_t value = scalar_load(values, i);
        if (value < lowest || value >= size)
            refuse(name, std::to_string(value),
                   "must be in " + std::to_string(lowest) + ".." + std::to_string(size - 1));
    }
    return values;
}

// Different numbers in 0..size-1.
const std::int64_t* different_indices_of(const py::array& array, const char* name, std::int64_t size) {
    const std::int64_t* values = indices_of(array, name, {array.size()}, size);
    std::vector<bool> found(static_cast<std::size_t>(size), false);
    for (py::ssize_t i = 0; i < array.size(); ++i) {
        const auto value = static_cast<std::size_t>(scalar_load(values, i));
        if (found[value]) refuse(name, std::to_string(value) + " twice", "must have different values");
        found[value] = true;
    }
    return values;
}

const double* finite_values_of(const py::array& array, const char* name, const Shape& shape, bool positive = false) {
    const double* values = values_of<double>(array, name, shape);
    for (py::ssize_t i = 0; i < array.size(); ++i) {
        const double value = scalar_load(values, i);
        if (!std::isfinite(value) || (positive && value <= 0.0))
            refuse(name, std::to_string(value), positive ? "must be finite and positive" : "must be finite");
    }
    return values;
}

// Directions (l, m) in front of the tangent point. NaN is a direction that is not known.
const double* directions_of(const py::array& array, const char* name, const Shape& shape, bool can_be_nan = false) {
    const double* values = values_of<double>(array, name, shape);
    for (py::ssize_t i = 0; i < array.size() / 2; ++i) {
        const double l = scalar_load(values, 2 * i), m = scalar_load(values, 2 * i + 1), square = l * l + m * m;
        if (!(square < 1.0) && !(can_be_nan && std::isnan(square)))
            refuse(name, "(" + std::to_string(l) + ", " + std::to_string(m) + ")", "must have l^2 + m^2 < 1");
    }
    return values;
}

// Refuses a table that is wider than the grid, or that ends before the largest w' of the
// samples of the w layer.
void check_table(const Inputs& in) {
    double n_pointing = 1.0;
    for (std::int64_t i = 0; i < in.n_time * in.n_antenna; ++i) {
        const double l = scalar_load(in.pointing_lm, 2 * i), m = scalar_load(in.pointing_lm, 2 * i + 1);
        if (std::isfinite(l + m)) n_pointing = std::min(n_pointing, std::sqrt(1.0 - (l * l + m * m)));
    }
    double support = 0.0, end = std::numeric_limits<double>::infinity();
    const std::int64_t n_pair = in.n_model * in.n_model;
    for (std::int64_t i_time = 0; i_time < in.n_table_time; ++i_time)
        for (std::int64_t i_frequency = 0; i_frequency < in.n_frequency; ++i_frequency) {
            const std::int64_t plane = i_time * in.n_frequency_image + scalar_load(in.frequency_map, i_frequency);
            for (std::int64_t pair = 0; pair < n_pair; ++pair) {
                const std::int64_t table = scalar_load(in.table_index, plane * n_pair + pair);
                if (table < 0) continue;
                const double ratio = scalar_load(in.table_frequency, table) / scalar_load(in.frequency, i_frequency);
                for (std::int64_t w = 0; w < in.n_w; ++w)
                    support = std::max(support, scalar_load(in.table_support, table * in.n_w + w) / ratio);
                const double last_w = static_cast<double>(in.n_w - 1) * scalar_load(in.table_step, 3 * table + 2);
                end = std::min(end, last_w / (ratio * ratio));
            }
        }
    // An ellipse of the grid is longer than the circle in the table by 1 / n.
    std::array<double, 2> width;
    for (int axis = 0; axis < 2; ++axis)
        width[axis] = std::floor(2.0 * support / n_pointing / std::abs(scalar_load(in.cell_uv, axis))) + 1.0;
    std::ostringstream message;
    if (width[0] > static_cast<double>(in.n_u) || width[1] > static_cast<double>(in.n_v)) {
        message << "The table needs up to " << width[0] << " x " << width[1] << " cells of the uv grid, which has only "
                << in.n_u << " x " << in.n_v << ".";
        throw py::value_error(message.str());
    }
    const double in_layer = std::fmod(in.w_layer, in.w_layer_width);
    const double largest_w = std::max(in_layer, in.w_layer_width - in_layer) / n_pointing;
    // make_aw_term makes the layers 1e-9 wider than the data.
    if (in.w_term && largest_w > end * (1.0 + 1e-6)) {
        message << "The w layer needs w' up to " << largest_w << " wavelengths, and the table ends at " << end << ".";
        throw py::value_error(message.str());
    }
}

Inputs checked_inputs(const SharedArguments& a, const py::array& grid, const py::array& visibility) {
    require(grid.ndim() == 5, "grid must be a 5-D array");
    require(visibility.ndim() == 4, "visibility must be a 4-D array");
    require(a.table.ndim() == 5, "table must be a 5-D array");
    require(a.table_index.ndim() == 4, "table_index must be a 4-D array");
    constexpr bool positive = true;

    Inputs in;
    in.n_time = visibility.shape(0);
    in.n_baseline = visibility.shape(1);
    in.n_frequency = visibility.shape(2);
    in.n_correlation = visibility.shape(3);
    require(in.n_correlation > 0, "visibility must have at least one correlation");
    in.n_frequency_image = grid.shape(1);
    in.n_polarization = grid.shape(2);
    in.n_u = grid.shape(3);
    in.n_v = grid.shape(4);
    in.n_antenna = a.beam_model_map.size();
    in.uvw = values_of<double>(a.uvw, "uvw", {in.n_time, in.n_baseline, 3});
    in.frequency = finite_values_of(a.frequency, "frequency", {in.n_frequency}, positive);
    in.time_map = indices_of(a.time_map, "time_map", {in.n_time}, grid.shape(0));
    in.frequency_map = indices_of(a.frequency_map, "frequency_map", {in.n_frequency}, in.n_frequency_image);
    require(a.correlation_index.size() == in.n_correlation && a.plane_correlation_index.size() == in.n_polarization,
            "correlation_index and plane_correlation_index must have one value for each correlation of visibility and "
            "each plane of grid");
    in.correlation_index = different_indices_of(a.correlation_index, "correlation_index", 4);
    in.plane_correlation_index = different_indices_of(a.plane_correlation_index, "plane_correlation_index", 4);
    in.antenna1 = indices_of(a.antenna1, "antenna1", {in.n_baseline}, in.n_antenna);
    in.antenna2 = indices_of(a.antenna2, "antenna2", {in.n_baseline}, in.n_antenna);
    in.phase_center_lm = directions_of(a.phase_center_lm, "phase_center_lm", {in.n_time, 2});
    in.pointing_lm = directions_of(a.pointing_lm, "pointing_lm", {in.n_time, in.n_antenna, 2}, true);
    in.antenna_axes = values_of<double>(a.antenna_axes, "antenna_axes", {in.n_time, in.n_antenna, 2, 2});
    in.receptor_angle = values_of<double>(a.receptor_angle, "receptor_angle", {in.n_time, in.n_antenna});
    in.corrected_angle = values_of<double>(a.corrected_angle, "corrected_angle", {in.n_time, in.n_antenna});
    in.circular_receptors = a.circular_receptors;

    const std::int64_t n_table = a.table.shape(0);
    in.n_w = a.table.shape(1);
    in.n_x = a.table.shape(2);
    in.n_y = a.table.shape(3);
    in.n_element = a.table.shape(4);
    require(a.table.size() > 0, "table must have at least one value");
    in.table = values_of<std::complex<float>>(a.table, "table", {n_table, in.n_w, in.n_x, in.n_y, in.n_element});
    in.mueller_element = different_indices_of(a.mueller_element, "mueller_element", 16);
    in.round_beam = a.mueller_element.size() == 0;
    require(in.round_beam ? in.n_y == 1 && in.n_element == 1 : in.n_element == a.mueller_element.size(),
            "table must have the shape [n_table, n_w, n_x, n_y, n_element] with one element for each value of "
            "mueller_element, or n_y = n_element = 1 for a round beam");
    require(!a.w_term || in.n_w > 1, "table must have at least 2 values of w for w_term = True");
    in.w_term = a.w_term;
    in.table_frequency = finite_values_of(a.table_frequency, "table_frequency", {n_table}, positive);
    in.table_support = finite_values_of(a.table_support, "table_support", {n_table, in.n_w}, positive);
    in.table_step = finite_values_of(a.table_step, "table_step", {n_table, 3}, positive);
    // From nu = 0, in the middle of the table or at the start for a round beam.
    const std::int64_t n_step_x = in.round_beam ? in.n_x - 1 : (in.n_x - 1) / 2, n_step_y = (in.n_y - 1) / 2;
    for (std::int64_t i = 0; i < n_table * in.n_w; ++i) {
        const double support = scalar_load(in.table_support, i);
        const double* step = in.table_step + 3 * (i / in.n_w);
        require(support <= static_cast<double>(n_step_x) * scalar_load(step, 0) &&
                    (in.round_beam || support <= static_cast<double>(n_step_y) * scalar_load(step, 1)),
                "table_support has a value beyond the end of table");
    }

    in.n_table_time = a.table_index.shape(0);
    in.n_model = a.table_index.shape(2);
    require(in.n_table_time == 1 || in.n_table_time == in.n_time,
            "table_index must have the size 1 or n_time along its first axis");
    in.table_index = indices_of(a.table_index, "table_index",
                                {in.n_table_time, in.n_frequency_image, in.n_model, in.n_model}, n_table, -1);
    in.beam_model_map = indices_of(a.beam_model_map, "beam_model_map", {in.n_antenna}, in.n_model);
    std::vector<bool> found(static_cast<std::size_t>(in.n_model * in.n_model), false);
    for (std::int64_t i = 0; i < in.n_baseline; ++i) {
        const std::int64_t model1 = scalar_load(in.beam_model_map, scalar_load(in.antenna1, i));
        const std::int64_t model2 = scalar_load(in.beam_model_map, scalar_load(in.antenna2, i));
        found[model1 * in.n_model + model2] = found[model2 * in.n_model + model1] = true;
    }
    for (py::ssize_t i = 0; i < a.table_index.size(); ++i)
        require(scalar_load(in.table_index, i) >= 0 || !found[i % found.size()],
                "table_index is -1 for beam models of a baseline");

    require(std::isfinite(a.w_layer) && a.w_layer >= 0.0, "w_layer must be finite and at least 0");
    require(a.w_layer_width > 0.0, "w_layer_width must be positive");
    in.w_layer = a.w_layer;
    in.w_layer_width = a.w_layer_width;
    in.image_center_lm = directions_of(a.image_center_lm, "image_center_lm", {2});
    in.cell_uv = finite_values_of(a.cell_uv, "cell_uv", {2});
    require(scalar_load(in.cell_uv, 0) != 0.0 && scalar_load(in.cell_uv, 1) != 0.0, "cell_uv must not be 0");
    check_table(in);
    return in;
}

// function(float) or function(double), for the precision of a complex array.
template <typename Function>
void with_precision_of(const py::array& array, const char* name, Function function) {
    if (array.dtype().equal(py::dtype::of<std::complex<float>>()))
        function(float{});
    else if (array.dtype().equal(py::dtype::of<std::complex<double>>()))
        function(double{});
    else
        throw std::runtime_error(astroviper::dtype_error(array, name, "complex64 or complex128"));
}

void aw_projection_grid_py(const SharedArguments& arguments, int processing_function_threads, py::array grid,
                           py::array normalization, py::array visibility, py::array weight) {
    const Inputs in = checked_inputs(arguments, grid, visibility);
    const std::array<py::ssize_t, 4> shape = {in.n_time, in.n_baseline, in.n_frequency, in.n_correlation};
    const auto visibility_samples = astroviper::complex_samples(visibility, shape, "visibility");
    const auto weight_samples = astroviper::real_samples(weight, shape, "weight");
    const auto normalization_info = checked_buffer<double>(normalization, "normalization", 3, true);
    require(std::equal(normalization_info.shape.begin(), normalization_info.shape.end(), grid.shape()),
            "normalization must have the shape of the first three axes of grid");
    with_precision_of(grid, "grid", [&](auto precision) {
        using Value = std::complex<decltype(precision)>;
        const auto grid_info = checked_buffer<Value>(grid, "grid", 5, true);
        const py::gil_scoped_release release;
        aw_projection::aw_projection_grid(static_cast<Value*>(grid_info.ptr),
                                          static_cast<double*>(normalization_info.ptr), visibility_samples,
                                          weight_samples, in, processing_function_threads);
    });
}

void aw_projection_degrid_py(const SharedArguments& arguments, int processing_function_threads, py::array visibility,
                             py::array grid) {
    const Inputs in = checked_inputs(arguments, grid, visibility);
    with_precision_of(grid, "grid", [&](auto grid_precision) {
        with_precision_of(visibility, "visibility", [&](auto precision) {
            using GridValue = std::complex<decltype(grid_precision)>;
            using Value = std::complex<decltype(precision)>;
            const auto grid_info = checked_buffer<GridValue>(grid, "grid", 5, false);
            const auto visibility_info = checked_buffer<Value>(visibility, "visibility", 4, true);
            const py::gil_scoped_release release;
            aw_projection::aw_projection_degrid(static_cast<Value*>(visibility_info.ptr),
                                                static_cast<const GridValue*>(grid_info.ptr), in,
                                                processing_function_threads);
        });
    });
}

// Defines a function that takes its own arrays, then the shared arguments, then the
// number of threads.
template <typename... Own, typename... Names>
void define(py::module_& m, const char* name, void (*function)(const SharedArguments&, int, Own...), const char* doc,
            const Names&... names) {
    m.def(
        name,
        [function](Own... own, py::array uvw, py::array frequency, py::array time_map, py::array frequency_map,
                   py::array correlation_index, py::array plane_correlation_index, py::array antenna1,
                   py::array antenna2, py::array phase_center_lm, py::array pointing_lm, py::array antenna_axes,
                   py::array receptor_angle, py::array corrected_angle, bool circular_receptors,
                   py::array beam_model_map, py::array table, py::array table_index, py::array table_frequency,
                   py::array table_support, py::array table_step, py::array mueller_element, double w_layer,
                   double w_layer_width, bool w_term, py::array image_center_lm, py::array cell_uv,
                   int processing_function_threads) {
            function({uvw, frequency, time_map, frequency_map, correlation_index, plane_correlation_index, antenna1,
                      antenna2, phase_center_lm, pointing_lm, antenna_axes, receptor_angle, corrected_angle,
                      circular_receptors, beam_model_map, table, table_index, table_frequency, table_support,
                      table_step, mueller_element, w_layer, w_layer_width, w_term, image_center_lm, cell_uv},
                     processing_function_threads, own...);
        },
        doc, py::arg(names).noconvert()..., py::arg("uvw").noconvert(), py::arg("frequency").noconvert(),
        py::arg("time_map").noconvert(), py::arg("frequency_map").noconvert(),
        py::arg("correlation_index").noconvert(), py::arg("plane_correlation_index").noconvert(),
        py::arg("antenna1").noconvert(), py::arg("antenna2").noconvert(),
        py::arg("phase_center_lm").noconvert(), py::arg("pointing_lm").noconvert(),
        py::arg("antenna_axes").noconvert(), py::arg("receptor_angle").noconvert(),
        py::arg("corrected_angle").noconvert(), py::arg("circular_receptors"), py::arg("beam_model_map").noconvert(),
        py::arg("table").noconvert(), py::arg("table_index").noconvert(), py::arg("table_frequency").noconvert(),
        py::arg("table_support").noconvert(), py::arg("table_step").noconvert(),
        py::arg("mueller_element").noconvert(), py::arg("w_layer"), py::arg("w_layer_width"), py::arg("w_term"),
        py::arg("image_center_lm").noconvert(), py::arg("cell_uv").noconvert(),
        py::arg("processing_function_threads") = 1);
}

}  // namespace

PYBIND11_MODULE(_aw_projection_grid_ext, m) {
    m.doc() = "Gridder and degridder with the beams of the antennas and the w term";
    define(m, "aw_projection_grid", &aw_projection_grid_py,
           "Add the visibilities of one w layer to grid (complex64 or complex128) and their weights to normalization, "
           "in place.",
           "grid", "normalization", "visibility", "weight");
    define(m, "aw_projection_degrid", &aw_projection_degrid_py,
           "Add the samples of one w layer from grid to visibility (complex64 or complex128), in place.", "visibility",
           "grid");
}
