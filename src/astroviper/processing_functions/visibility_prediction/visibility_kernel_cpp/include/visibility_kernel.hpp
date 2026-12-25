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
    const double* direction_offset = nullptr;         // [n_offset_time, n_source, 3], (l, m, n - 1) from the phase centre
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

    std::int64_t n_time = 0;
    std::int64_t n_baseline = 0;
    std::int64_t n_frequency = 0;
    std::int64_t n_polarization = 0;
    std::int64_t n_source = 0;
    std::int64_t n_antenna = 0;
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
