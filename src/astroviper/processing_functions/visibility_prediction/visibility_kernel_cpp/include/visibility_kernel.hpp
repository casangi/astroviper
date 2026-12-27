#pragma once

#include <complex>
#include <cstdint>
#include <vector>

#include "beam_model.hpp"

namespace visibility_kernel {

/**
 * The arguments of calculate_visibilities(). All pointers refer to
 * Python-owned, C-contiguous, read-only buffers, which need not be aligned.
 */
struct Inputs {
    const double* uvw = nullptr;                      // [n_time, n_baseline, 3], m
    const std::int64_t* antenna1 = nullptr;           // [n_baseline]
    const std::int64_t* antenna2 = nullptr;           // [n_baseline]
    const double* frequency = nullptr;                // [n_frequency], Hz
    const std::int64_t* correlation_index = nullptr;  // [n_polarization], 0..3 in the order pp, pq, qp, qq
    const std::complex<double>* flux = nullptr;       // [n_source, n_flux_time, n_flux_frequency, 4]
    // The offsets (l, m, n - 1) of the sources from the phase centre, [n_offset_time, n_source, 3], or null
    // and the phase centres, [n_offset_time, 2], rad.
    const double* direction_offset = nullptr;
    const double* phase_center_ra_dec = nullptr;
    const double* source_ra_dec = nullptr;            // [n_source_time, n_source, 2], rad
    const double* pointing_ra_dec = nullptr;          // [n_pointing_time, n_pointing_antenna, 2], rad
    const std::int64_t* beam_model_map = nullptr;     // [n_antenna]
    // Of each antenna at each time, [n_time, n_antenna], rad:
    const double* parallactic_angle = nullptr;        // in the direction in which it points
    const double* elevation = nullptr;                // in which it points
    const double* receptor_position_angle = nullptr;           // position angle of its receptors, in that direction
    const double* corrected_angle = nullptr;          // position angle of its receptors, at the phase centre
    bool circular_receptors = false;                  // R and L; otherwise X and Y
    const std::int64_t* mueller_selection = nullptr;  // [n_mueller], 0..15
    // The effects of a measurement, each null or 0 without it:
    const double* array_velocity = nullptr;       // [n_time, 3], in units of the speed of light
    const double* frequency_factor = nullptr;     // [n_time], from `frequency` to that of the beams
    double channel_width = 0.0;                   // Hz
    bool hanning_smoothing = false;               // of channels with this width; otherwise the mean over it
    const double* uvw_rotation = nullptr;         // [n_time, 3], rad, of the baselines in an integration
    const double* pointing_motion = nullptr;      // [n_time, 2], rad, of the antennas in it, to the east and north
    const double* mean_antenna_weight = nullptr;  // [n_mean_antenna]: these are the last antennas
    // [n_antenna - n_mean_antenna], the number of the mean antenna that stands for each other one
    const std::int64_t* mean_antenna_map = nullptr;

    std::int64_t n_time = 0;
    std::int64_t n_baseline = 0;
    std::int64_t n_frequency = 0;
    std::int64_t n_polarization = 0;
    std::int64_t n_source = 0;
    std::int64_t n_antenna = 0;
    std::int64_t n_mean_antenna = 0;
    std::int64_t n_mueller = 0;
    // 1 or the full size of the axis
    std::int64_t n_flux_time = 0;
    std::int64_t n_flux_frequency = 0;
    std::int64_t n_offset_time = 0;
    std::int64_t n_source_time = 0;
    std::int64_t n_pointing_time = 0;
    std::int64_t n_pointing_antenna = 0;
};

/**
 * Add the visibilities of point sources to
 * visibility[n_time, n_baseline, n_frequency, n_polarization].
 *
 * The equation is that of the Python module point_source_visibilities, of which
 * this is the multithreaded implementation. The Jones matrices of all antennas
 * are calculated once for each time and source, in blocks of times and sources
 * that take at most kBlockBytes (or one time and source); the baselines then
 * share them. Every visibility is summed by one thread in the order of the
 * sources, so the result does not depend on the number of threads.
 */
void calculate_visibilities(std::complex<double>* visibility, const Inputs& inputs,
                            const std::vector<beam_model::BeamModel>& beam_models, int processing_function_threads);

inline constexpr std::int64_t kBlockBytes = std::int64_t{16} << 20;

}  // namespace visibility_kernel
