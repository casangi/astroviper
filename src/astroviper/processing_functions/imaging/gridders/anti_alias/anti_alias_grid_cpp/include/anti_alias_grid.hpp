#pragma once

#include <complex>
#include <cstdint>

#include "sample_view.hpp"

namespace anti_alias {

/**
 * Grid weighted visibilities onto a UV plane using an anti-aliasing convolution kernel.
 *
 * Accumulates weighted, convolved visibility samples into grid and the
 * corresponding sum of convolution weights into normalization. Both arrays
 * are modified in place.
 *
 * The grid (an image-domain array) is templated on its element precision
 * @p GridT (``float`` or ``double``), so a single-precision image grid can be
 * accumulated directly without an extra full-resolution copy. The visibilities
 * and the weights are views of single or double precision and any strides, read
 * in double precision; the per-cell convolution is computed in double precision and only
 * the final atomic accumulation narrows to @p GridT. The normalization
 * accumulator stays ``double`` for an accurate weight sum.
 *
 * @tparam GridT  Grid element type: ``float`` or ``double``.
 *
 * @param grid             Complex UV grid accumulator, shape (m_time, m_chan, m_pol, m_u, m_v)
 * @param normalization    Per-cell weight accumulator, shape (m_time, m_chan, m_pol)
 * @param vis_data         Visibility data, shape (n_time, n_baseline, n_vis_chan, n_pol)
 * @param uvw              UVW coordinates in metres, shape (n_time, n_baseline, 3)
 * @param frequency_coord  Channel frequencies in Hz, shape (n_vis_chan,)
 * @param frequency_map    Maps vis channel index to image channel index, shape (n_vis_chan,)
 * @param time_map         Maps vis time index to image time index, shape (n_time,)
 * @param pol_map          Maps vis pol index to image pol index, shape (n_pol,)
 * @param weight           Imaging weights, shape (n_time, n_baseline, n_vis_chan, n_pol)
 * @param cgk_1D           Oversampled 1-D anti-aliasing kernel (prolate spheroidal by default)
 * @param m_time_g         Grid time dimension
 * @param m_chan_g         Grid channel dimension
 * @param m_pol_g          Grid polarization dimension
 * @param m_u              Grid U dimension (== n_uv[0])
 * @param m_v              Grid V dimension (== n_uv[1])
 * @param n_time           Number of visibility time samples
 * @param n_baseline       Number of baselines
 * @param n_vis_chan        Number of visibility channels
 * @param n_pol            Number of polarizations
 * @param delta_l          Image cell size in l (radians)
 * @param delta_m          Image cell size in m (radians)
 * @param support          Full convolution support width in grid pixels
 * @param oversampling     Oversampling factor of cgk_1D
 * @param interpolation    Kernel lookup: 0 nearest table entry, 1 linear interpolation
 *                         (kernel_lookup.hpp)
 * @param processing_function_threads      Number of worker threads; a count below 1
 *                         runs one thread, as 1 does (serial).
 */
template <typename GridT>
void anti_alias_grid(
    std::complex<GridT>* grid,
    double* normalization,
    const astroviper::ComplexSamples& vis_data,
    const double* uvw,
    const double* frequency_coord,
    const int64_t* frequency_map,
    const int64_t* time_map,
    const int64_t* pol_map,
    const astroviper::RealSamples& weight,
    const double* cgk_1D,
    int m_time_g, int m_chan_g, int m_pol_g, int m_u, int m_v,
    int n_time, int n_baseline, int n_vis_chan, int n_pol,
    double delta_l, double delta_m,
    int support, int oversampling, int interpolation,
    int processing_function_threads
);

extern template void anti_alias_grid<double>(
    std::complex<double>*, double*, const astroviper::ComplexSamples&, const double*,
    const double*, const int64_t*, const int64_t*, const int64_t*,
    const astroviper::RealSamples&, const double*,
    int, int, int, int, int, int, int, int, int,
    double, double, int, int, int, int);

extern template void anti_alias_grid<float>(
    std::complex<float>*, double*, const astroviper::ComplexSamples&, const double*,
    const double*, const int64_t*, const int64_t*, const int64_t*,
    const astroviper::RealSamples&, const double*,
    int, int, int, int, int, int, int, int, int,
    double, double, int, int, int, int);

/**
 * Grid imaging weights onto a UV plane to form the UV-sampling function (PSF numerator).
 *
 * PSF variant: grids imaging weights instead of weighted visibility data. The
 * grid element precision is templated on @p GridT exactly as in
 * ::anti_alias_grid.
 *
 * @tparam GridT  Grid element type: ``float`` or ``double``.
 */
template <typename GridT>
void anti_alias_grid_uv_sampling(
    std::complex<GridT>* grid,
    double* normalization,
    const double* uvw,
    const double* frequency_coord,
    const int64_t* frequency_map,
    const int64_t* time_map,
    const int64_t* pol_map,
    const astroviper::RealSamples& weight,
    const double* cgk_1D,
    int m_time_g, int m_chan_g, int m_pol_g, int m_u, int m_v,
    int n_time, int n_baseline, int n_vis_chan, int n_pol,
    double delta_l, double delta_m,
    int support, int oversampling, int interpolation,
    int processing_function_threads
);

extern template void anti_alias_grid_uv_sampling<double>(
    std::complex<double>*, double*, const double*, const double*,
    const int64_t*, const int64_t*, const int64_t*, const astroviper::RealSamples&,
    const double*,
    int, int, int, int, int, int, int, int, int,
    double, double, int, int, int, int);

extern template void anti_alias_grid_uv_sampling<float>(
    std::complex<float>*, double*, const double*, const double*,
    const int64_t*, const int64_t*, const int64_t*, const astroviper::RealSamples&,
    const double*,
    int, int, int, int, int, int, int, int, int,
    double, double, int, int, int, int);

} // namespace anti_alias
