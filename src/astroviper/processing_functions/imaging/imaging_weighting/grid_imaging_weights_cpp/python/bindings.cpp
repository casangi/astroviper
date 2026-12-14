#include "array_dtype.hpp"
#include "scalar_buffer.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <initializer_list>
#include <stdexcept>
#include <vector>
#include "../include/grid_imaging_weights.hpp"

namespace py = pybind11;

// ---------------------------------------------------------------------------
// Helpers for enforcing the zero-copy array contract. Large writable arrays
// are accepted untyped so pybind11 cannot silently allocate a converted
// temporary before these checks run.
// ---------------------------------------------------------------------------
static void require_c_contiguous(const py::buffer_info& info, const char* name) {
    py::ssize_t stride = info.itemsize;
    for (int i = info.ndim - 1; i >= 0; --i) {
        if (info.strides[i] != stride)
            throw std::runtime_error(
                std::string(name) + " must be C-contiguous (pass np.ascontiguousarray() if needed)");
        stride *= info.shape[i];
    }
}

static void require_int64_element_count(
    const py::buffer_info& info, const char* name
) {
    std::int64_t total = 1;
    for (const py::ssize_t dimension : info.shape) {
        if (dimension < 0 ||
            (dimension != 0 &&
             total > std::numeric_limits<std::int64_t>::max() / dimension))
            throw std::overflow_error(
                std::string(name) + " element count exceeds int64 indexing");
        total *= static_cast<std::int64_t>(dimension);
    }
}

static int checked_int_dimension(py::ssize_t dimension, const char* name) {
    if (dimension < 0 || dimension > std::numeric_limits<int>::max())
        throw std::overflow_error(
            std::string(name) + " dimension exceeds the kernel int range");
    return static_cast<int>(dimension);
}

// Cross-array contracts must be checked before releasing the GIL or writing
// either accumulator. Map validation uses byte-safe scalar reads so spilled,
// unaligned inputs retain their zero-copy support.
static void require_shape(const py::buffer_info& info,
                          std::initializer_list<py::ssize_t> expected,
                          const char* name) {
    bool matches = info.shape.size() == expected.size();
    std::size_t axis = 0;
    for (const auto dimension : expected) {
        if (axis >= info.shape.size() || info.shape[axis] != dimension) matches = false;
        ++axis;
    }
    if (matches) return;
    std::string message = std::string(name) + " must have shape (";
    axis = 0;
    for (const auto dimension : expected) {
        if (axis++) message += ", ";
        message += std::to_string(dimension);
    }
    throw std::runtime_error(message + ")");
}

static void require_map_indices(const py::array_t<int64_t, py::array::c_style>& map,
                                py::ssize_t limit, const char* name) {
    const astroviper::ScalarBuffer<const int64_t, false> values(map.data());
    for (py::ssize_t i = 0; i < map.shape(0); ++i) {
        const int64_t value = values[i];
        if (value < 0 || value >= limit)
            throw std::runtime_error(std::string(name) + " entry " + std::to_string(value) +
                                     " is outside [0, " + std::to_string(limit) + ")");
    }
}

// Whether chan_map and pol_map select a NaN Briggs factor, the only kind the
// degrid kernel can read (byte-safe reads, as for the maps).
static bool maps_select_nan_briggs_factor(
    const py::array_t<double, py::array::c_style>& briggs_factors,
    const py::array_t<int64_t, py::array::c_style>& chan_map,
    const py::array_t<int64_t, py::array::c_style>& pol_map) {
    const astroviper::ScalarBuffer<const double, false> factors(briggs_factors.data());
    const astroviper::ScalarBuffer<const int64_t, false> chans(chan_map.data());
    const astroviper::ScalarBuffer<const int64_t, false> pols(pol_map.data());
    const py::ssize_t n_pol_g = briggs_factors.shape(2);
    const py::ssize_t plane = briggs_factors.shape(1) * n_pol_g;
    for (py::ssize_t i = 0; i < chan_map.shape(0); ++i)
        for (py::ssize_t j = 0; j < pol_map.shape(0); ++j) {
            const py::ssize_t k = chans[i] * n_pol_g + pols[j];
            if (std::isnan(factors[k]) || std::isnan(factors[plane + k])) return true;
        }
    return false;
}

// ---------------------------------------------------------------------------
// grid_imaging_weights
//
// The weight-density grid is an image-domain array and may be single (float32)
// or double (float64) precision. It is taken as an untyped py::array and the
// binding dispatches on its dtype, so pybind11 cannot silently safe-cast a
// float32 buffer into a float64 temporary copy. Every other large array stays
// double precision. Memory is owned by Python throughout; no large array is
// copied. The kernel itself is serial so weight sums stay bit-reproducible;
// processing_function_threads is accepted for API consistency across the
// stack and ignored.
// ---------------------------------------------------------------------------
void grid_imaging_weights_bind(
    py::array                                                        grid,        // (n_chan_g, n_pol_g, m_u, m_v)  float32 or float64, writable
    py::array                                                        sum_weight,  // (n_chan_g, n_pol_g)             float64, writable
    py::array_t<double,  py::array::c_style>                         uvw,         // (n_time, n_baseline, 3)        float64
    py::array_t<double,  py::array::c_style>                         frequency_coord, // (n_vis_chan,)              float64
    py::array_t<int64_t, py::array::c_style>                         chan_map,    // (n_vis_chan,)                  int64
    py::array_t<double,  py::array::c_style>                         data_weights, // (n_time, n_baseline, n_vis_chan, n_pol) float64
    py::array_t<int64_t, py::array::c_style | py::array::forcecast>  n_uv,        // (2,) — tiny, forcecast OK
    py::array_t<double,  py::array::c_style | py::array::forcecast>  delta_lm,    // (2,) — tiny, forcecast OK
    int processing_function_threads,
    bool truncate_uv_cells
) {
    (void)processing_function_threads;  // serial kernel: bit-reproducible sums

    auto grid_info = grid.request();
    auto sum_info  = sum_weight.request();
    auto uvw_info  = uvw.request();
    auto wt_info   = data_weights.request();

    if (grid_info.ndim != 4)
        throw std::runtime_error("grid must be 4-D (n_chan, n_pol, m_u, m_v)");
    if (sum_info.ndim != 2)
        throw std::runtime_error("sum_weight must be 2-D (n_chan, n_pol)");
    if (uvw_info.ndim != 3 || uvw_info.shape[2] != 3)
        throw std::runtime_error("uvw must be 3-D (n_time, n_baseline, 3)");
    if (wt_info.ndim != 4)
        throw std::runtime_error(
            "data_weights must be 4-D (n_time, n_baseline, n_vis_chan, n_pol)");

    if (frequency_coord.ndim() != 1)
        throw std::runtime_error("frequency_coord must be 1-D (n_vis_chan,)");
    if (chan_map.ndim() != 1)
        throw std::runtime_error("chan_map must be 1-D (n_vis_chan,)");

    require_c_contiguous(grid_info, "grid");
    require_c_contiguous(sum_info,  "sum_weight");
    require_c_contiguous(uvw_info,  "uvw");
    require_c_contiguous(wt_info,   "data_weights");
    require_int64_element_count(grid_info, "grid");
    require_int64_element_count(sum_info, "sum_weight");
    require_int64_element_count(uvw_info, "uvw");
    require_int64_element_count(wt_info, "data_weights");

    if (grid_info.readonly)
        throw std::runtime_error("grid must be a writable array (modified in place)");
    if (sum_info.readonly)
        throw std::runtime_error(
            "sum_weight must be a writable array (modified in place)");

    // Compare dtype values, independently of buffer alignment and descriptor identity.
    const bool grid_is_f32 =
        grid.dtype().equal(py::dtype::of<float>());
    const bool grid_is_f64 =
        grid.dtype().equal(py::dtype::of<double>());
    if (!grid_is_f32 && !grid_is_f64)
        throw std::runtime_error(astroviper::dtype_error(grid, "grid", "float32 or float64"));
    astroviper::require_dtype<double>(sum_weight, "sum_weight");

    const int n_chan_g = checked_int_dimension(grid_info.shape[0], "grid channel");
    const int n_pol_g = checked_int_dimension(grid_info.shape[1], "grid polarization");
    const int m_u = checked_int_dimension(grid_info.shape[2], "grid u");
    const int m_v = checked_int_dimension(grid_info.shape[3], "grid v");

    const int n_time = checked_int_dimension(uvw_info.shape[0], "uvw time");
    const int n_baseline = checked_int_dimension(
        uvw_info.shape[1], "uvw baseline");
    const int n_vis_chan = checked_int_dimension(
        wt_info.shape[2], "visibility channel");
    const int n_pol = checked_int_dimension(
        wt_info.shape[3], "data-weight polarization");

    require_shape(frequency_coord.request(), {n_vis_chan}, "frequency_coord");
    require_shape(chan_map.request(), {n_vis_chan}, "chan_map");
    require_shape(wt_info, {n_time, n_baseline, n_vis_chan, n_pol}, "data_weights");
    require_shape(sum_info, {n_chan_g, n_pol_g}, "sum_weight");
    if (n_pol == 0)
        throw std::runtime_error("data_weights must have at least one polarization");
    if (n_pol_g == 0)
        throw std::runtime_error("grid must have at least one polarization");
    require_map_indices(chan_map, n_chan_g, "chan_map");

    (void)n_uv;  // grid dimensions are taken from the grid array itself

    if (delta_lm.ndim() != 1 || delta_lm.shape(0) != 2)
        throw std::runtime_error("delta_lm must have shape (2,)");
    astroviper::ScalarBuffer<const double, false> dlm(delta_lm.request().ptr);

    // Capture raw pointers before releasing the GIL; the underlying numpy
    // buffers remain valid for the duration of the call because Python owns
    // the arrays.
    void* sum_ptr = sum_info.ptr;
    const void* uvw_ptr = uvw_info.ptr;
    const void* freq_ptr = frequency_coord.request().ptr;
    const void* chan_map_ptr = chan_map.request().ptr;
    const void* wt_ptr = wt_info.ptr;
    const double   dl           = dlm[0];
    const double   dm           = dlm[1];

    if (grid_is_f64) {
        void* grid_ptr = grid_info.ptr;
        py::gil_scoped_release release;
        imaging_weighting::grid_imaging_weights<double>(
            grid_ptr, sum_ptr, uvw_ptr, freq_ptr, chan_map_ptr, wt_ptr,
            n_chan_g, n_pol_g, m_u, m_v,
            n_time, n_baseline, n_vis_chan, n_pol, dl, dm,
            truncate_uv_cells);
    } else {
        void* grid_ptr = grid_info.ptr;
        py::gil_scoped_release release;
        imaging_weighting::grid_imaging_weights<float>(
            grid_ptr, sum_ptr, uvw_ptr, freq_ptr, chan_map_ptr, wt_ptr,
            n_chan_g, n_pol_g, m_u, m_v,
            n_time, n_baseline, n_vis_chan, n_pol, dl, dm,
            truncate_uv_cells);
    }
}

// ---------------------------------------------------------------------------
// degrid_imaging_weights
// ---------------------------------------------------------------------------
void degrid_imaging_weights_bind(
    py::array                                                        imaging_weight, // (n_time, n_baseline, n_vis_chan, n_pol) float64, writable
    py::array                                                        grid_imaging_weight, // (n_chan_g, n_pol_g, m_u, m_v) float32 or float64
    py::array_t<double,  py::array::c_style>                         briggs_factors, // (2, n_chan_g, n_pol_g)          float64
    py::array_t<double,  py::array::c_style>                         uvw,            // (n_time, n_baseline, 3)         float64
    py::array_t<double,  py::array::c_style>                         frequency_coord, // (n_vis_chan,)                  float64
    py::array_t<int64_t, py::array::c_style>                         chan_map,       // (n_vis_chan,)                   int64
    py::array_t<int64_t, py::array::c_style>                         pol_map,        // (n_pol_out,)                    int64
    py::array_t<double,  py::array::c_style>                         data_weight,    // (n_time, n_baseline, n_vis_chan, n_pol) float64
    py::array_t<int64_t, py::array::c_style | py::array::forcecast>  n_uv,           // (2,) — tiny, forcecast OK
    py::array_t<double,  py::array::c_style | py::array::forcecast>  delta_lm,       // (2,) — tiny, forcecast OK
    int processing_function_threads,
    bool truncate_uv_cells
) {
    (void)processing_function_threads;  // serial kernel: bit-reproducible sums

    auto out_info    = imaging_weight.request();
    auto grid_info   = grid_imaging_weight.request();
    auto briggs_info = briggs_factors.request();
    auto uvw_info    = uvw.request();
    auto wt_info     = data_weight.request();

    if (out_info.ndim != 4)
        throw std::runtime_error(
            "imaging_weight must be 4-D (n_time, n_baseline, n_vis_chan, n_pol)");
    if (grid_info.ndim != 4)
        throw std::runtime_error(
            "grid_imaging_weight must be 4-D (n_chan, n_pol, m_u, m_v)");
    if (briggs_info.ndim != 3 || briggs_info.shape[0] != 2)
        throw std::runtime_error("briggs_factors must be 3-D (2, n_chan, n_pol)");
    if (uvw_info.ndim != 3 || uvw_info.shape[2] != 3)
        throw std::runtime_error("uvw must be 3-D (n_time, n_baseline, 3)");
    if (wt_info.ndim != 4)
        throw std::runtime_error(
            "data_weight must be 4-D (n_time, n_baseline, n_vis_chan, n_pol)");

    if (frequency_coord.ndim() != 1)
        throw std::runtime_error("frequency_coord must be 1-D (n_vis_chan,)");
    if (chan_map.ndim() != 1)
        throw std::runtime_error("chan_map must be 1-D (n_vis_chan,)");
    if (pol_map.ndim() != 1)
        throw std::runtime_error("pol_map must be 1-D (n_pol_out,)");

    require_c_contiguous(out_info,    "imaging_weight");
    require_c_contiguous(grid_info,   "grid_imaging_weight");
    require_c_contiguous(briggs_info, "briggs_factors");
    require_c_contiguous(uvw_info,    "uvw");
    require_c_contiguous(wt_info,     "data_weight");
    require_int64_element_count(out_info, "imaging_weight");
    require_int64_element_count(grid_info, "grid_imaging_weight");
    require_int64_element_count(briggs_info, "briggs_factors");
    require_int64_element_count(uvw_info, "uvw");
    require_int64_element_count(wt_info, "data_weight");

    if (out_info.readonly)
        throw std::runtime_error(
            "imaging_weight must be a writable array (modified in place)");

    // Keep the check stable across process serialization (see the grid path).
    const bool grid_is_f32 =
        grid_imaging_weight.dtype().equal(py::dtype::of<float>());
    const bool grid_is_f64 =
        grid_imaging_weight.dtype().equal(py::dtype::of<double>());
    if (!grid_is_f32 && !grid_is_f64)
        throw std::runtime_error(astroviper::dtype_error(grid_imaging_weight, "grid_imaging_weight", "float32 or float64"));
    astroviper::require_dtype<double>(imaging_weight, "imaging_weight");

    const int n_chan_g = checked_int_dimension(grid_info.shape[0], "grid channel");
    const int n_pol_g = checked_int_dimension(grid_info.shape[1], "grid polarization");
    const int m_u = checked_int_dimension(grid_info.shape[2], "grid u");
    const int m_v = checked_int_dimension(grid_info.shape[3], "grid v");

    const int n_time = checked_int_dimension(uvw_info.shape[0], "uvw time");
    const int n_baseline = checked_int_dimension(
        uvw_info.shape[1], "uvw baseline");
    const int n_vis_chan = checked_int_dimension(
        wt_info.shape[2], "visibility channel");
    const int n_pol = checked_int_dimension(
        wt_info.shape[3], "data-weight polarization");
    const int n_pol_out = checked_int_dimension(
        pol_map.shape(0), "output polarization");

    require_shape(frequency_coord.request(), {n_vis_chan}, "frequency_coord");
    require_shape(chan_map.request(), {n_vis_chan}, "chan_map");
    require_shape(wt_info, {n_time, n_baseline, n_vis_chan, n_pol}, "data_weight");
    require_shape(out_info, {n_time, n_baseline, n_vis_chan, n_pol}, "imaging_weight");
    require_shape(briggs_info, {2, n_chan_g, n_pol_g}, "briggs_factors");
    // A prefix of the data polarizations may be reweighted, but the kernel
    // uses the complete data/output shape for its channel and baseline strides.
    if (n_pol_out > n_pol)
        throw std::runtime_error("pol_map length must not exceed data_weight polarization count");
    require_map_indices(chan_map, n_chan_g, "chan_map");
    require_map_indices(pol_map, n_pol_g, "pol_map");

    (void)n_uv;  // grid dimensions are taken from the grid array itself

    if (delta_lm.ndim() != 1 || delta_lm.shape(0) != 2)
        throw std::runtime_error("delta_lm must have shape (2,)");
    astroviper::ScalarBuffer<const double, false> dlm(delta_lm.request().ptr);

    void* out_ptr = out_info.ptr;
    const void* briggs_ptr = briggs_info.ptr;
    const void* uvw_ptr = uvw_info.ptr;
    const void* freq_ptr = frequency_coord.request().ptr;
    const void* chan_map_ptr = chan_map.request().ptr;
    const void* pol_map_ptr = pol_map.request().ptr;
    const void* wt_ptr = wt_info.ptr;
    const double   dl           = dlm[0];
    const double   dm           = dlm[1];

    // The kernel reads a Briggs factor only for a sample on the grid whose
    // natural weight and density are finite and non-zero, and raises on the
    // first NaN factor it reads, after writing the elements before it. If the
    // maps select a NaN factor, first run the kernel into one row of scratch
    // per (time, baseline): the same calls raise, before any output is written.
    if (maps_select_nan_briggs_factor(briggs_factors, chan_map, pol_map)) {
        const auto degrid = grid_is_f64 ? &imaging_weighting::degrid_imaging_weights<double>
                                        : &imaging_weighting::degrid_imaging_weights<float>;
        const std::int64_t n_row = static_cast<std::int64_t>(n_time) * n_baseline;
        const std::size_t row_size = static_cast<std::size_t>(n_vis_chan) * n_pol;
        std::vector<double> scratch(n_row > 0 ? row_size : 0);
        for (std::int64_t row = 0; row < n_row; ++row)
            degrid(scratch.data(), grid_info.ptr, briggs_ptr,
                   static_cast<const char*>(uvw_ptr) + row * 3 * sizeof(double), freq_ptr,
                   chan_map_ptr, pol_map_ptr,
                   static_cast<const char*>(wt_ptr) + row * row_size * sizeof(double),
                   n_chan_g, n_pol_g, m_u, m_v, 1, 1, n_vis_chan, n_pol, n_pol_out,
                   dl, dm, truncate_uv_cells);
    }

    if (grid_is_f64) {
        const void* grid_ptr = grid_info.ptr;
        py::gil_scoped_release release;
        imaging_weighting::degrid_imaging_weights<double>(
            out_ptr, grid_ptr, briggs_ptr, uvw_ptr, freq_ptr,
            chan_map_ptr, pol_map_ptr, wt_ptr,
            n_chan_g, n_pol_g, m_u, m_v,
            n_time, n_baseline, n_vis_chan, n_pol, n_pol_out, dl, dm,
            truncate_uv_cells);
    } else {
        const void* grid_ptr = grid_info.ptr;
        py::gil_scoped_release release;
        imaging_weighting::degrid_imaging_weights<float>(
            out_ptr, grid_ptr, briggs_ptr, uvw_ptr, freq_ptr,
            chan_map_ptr, pol_map_ptr, wt_ptr,
            n_chan_g, n_pol_g, m_u, m_v,
            n_time, n_baseline, n_vis_chan, n_pol, n_pol_out, dl, dm,
            truncate_uv_cells);
    }
}

PYBIND11_MODULE(_grid_imaging_weights_ext, m) {
    m.doc() = "C++ imaging-weight UV gridding / degridding (Briggs weighting)";

    m.def("grid_imaging_weights",
          &grid_imaging_weights_bind,
          "Grid per-visibility data weights onto a UV plane using rounded "
          "nearest cells or CASA continuum truncation. Nearest mode requires "
          "both Hermitian cells; truncation mode skips cell zero and accepts "
          "the direct and conjugate cells independently. The grid may be "
          "float32 or float64. The kernel is serial so weight sums are "
          "bit-reproducible; processing_function_threads is accepted for API "
          "consistency and ignored. Unaligned contiguous buffers are supported "
          "without array copies.",
          py::arg("grid"),
          py::arg("sum_weight"),
          py::arg("uvw"),
          py::arg("frequency_coord"),
          py::arg("chan_map"),
          py::arg("data_weights"),
          py::arg("n_uv"),
          py::arg("delta_lm"),
          py::arg("processing_function_threads") = 1,
          py::arg("truncate_uv_cells") = false);

    m.def("degrid_imaging_weights",
          &degrid_imaging_weights_bind,
          "Sample a UV imaging-weight grid at each visibility's (u, v) and "
          "apply the Briggs/robust denominator, writing per-visibility "
          "imaging weights into imaging_weight in place. The grid may be "
          "float32 or float64. Coordinates use rounded nearest cells by "
          "default; CASA continuum mode truncates and skips cell zero. The "
          "kernel is serial so results are "
          "bit-reproducible; processing_function_threads is accepted for API "
          "consistency and ignored. Unaligned contiguous buffers are supported "
          "without array copies.",
          py::arg("imaging_weight"),
          py::arg("grid_imaging_weight"),
          py::arg("briggs_factors"),
          py::arg("uvw"),
          py::arg("frequency_coord"),
          py::arg("chan_map"),
          py::arg("pol_map"),
          py::arg("data_weight"),
          py::arg("n_uv"),
          py::arg("delta_lm"),
          py::arg("processing_function_threads") = 1,
          py::arg("truncate_uv_cells") = false);
}
