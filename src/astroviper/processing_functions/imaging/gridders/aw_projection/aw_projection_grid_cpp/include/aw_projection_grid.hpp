#pragma once

#include "sample_view.hpp"

#include <complex>
#include <cstdint>

namespace aw_projection {

// The arguments that the gridder and the degridder share. The arrays belong to
// Python. Their shapes and units are in the docstring of the Python function
// aw_projection_grid_numpy, and the binding has checked them.
struct Inputs {
    std::int64_t n_time, n_baseline, n_frequency, n_correlation, n_antenna;
    std::int64_t n_frequency_image, n_polarization, n_u, n_v;
    std::int64_t n_table_time, n_model, n_w, n_x, n_y, n_element;
    const double* uvw;
    const double* frequency;
    const std::int64_t* time_map;
    const std::int64_t* frequency_map;
    const std::int64_t* correlation_index;
    const std::int64_t* plane_correlation_index;
    const std::int64_t* antenna1;
    const std::int64_t* antenna2;
    const double* phase_center_lm;
    const double* pointing_lm;
    const double* antenna_axes;
    const double* receptor_angle;
    const double* corrected_angle;
    bool circular_receptors;
    const std::int64_t* beam_model_map;
    const std::complex<float>* table;
    const std::int64_t* table_index;
    const double* table_frequency;
    const double* table_support;
    const double* table_step;
    const std::int64_t* mueller_element;
    bool round_beam;  // mueller_element is empty
    double w_layer, w_layer_width;
    bool w_term;
    const double* image_center_lm;
    const double* cell_uv;
};

// Add the visibilities of one w layer to grid, [n_time_image, n_frequency_image,
// n_polarization, n_u, n_v], and their weights to normalization, [n_time_image,
// n_frequency_image, n_polarization].
template <typename Real>
void aw_projection_grid(std::complex<Real>* grid, double* normalization,
                        const astroviper::ComplexSamples& visibility, const astroviper::RealSamples& weight,
                        const Inputs& in, int processing_function_threads);

// Add to visibility, [n_time, n_baseline, n_frequency, n_correlation], the
// samples of one w layer from grid: the adjoint of aw_projection_grid.
template <typename Real, typename VisibilityReal>
void aw_projection_degrid(std::complex<VisibilityReal>* visibility, const std::complex<Real>* grid, const Inputs& in,
                          int processing_function_threads);

}  // namespace aw_projection
