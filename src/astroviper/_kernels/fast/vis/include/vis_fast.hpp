#pragma once

// The fast visibility kernel (kernels="vis=fast"): a call of calculate_visibilities(), and the
// parts of it that the version for the GPU shares.

#include <complex>
#include <cstdint>
#include <vector>

#include "beam_model.hpp"
#include "isa.hpp"
#include "vis_kernels.hpp"

namespace vis_fast {

// The arguments of calculate_visibilities(), as visibility_kernel.hpp of the reference has them.
// All buffers belong to Python and are C-contiguous, but need not be aligned.
struct Call {
    void* visibility = nullptr;  // [n_time, n_baseline, n_frequency, n_polarization], complex
    bool single = false;         // complex64, else complex128
    const double* uvw = nullptr;                      // [n_time, n_baseline, 3], m
    const i64* antenna1 = nullptr;                    // [n_baseline]
    const i64* antenna2 = nullptr;                    // [n_baseline]
    const double* frequency = nullptr;                // [n_frequency], Hz
    const i64* correlation_index = nullptr;           // [n_polarization], 0..3 in the order pp, pq, qp, qq
    const std::complex<double>* flux = nullptr;       // [n_source, n_flux_time, n_flux_frequency, 4], Jy
    // The offsets (l, m, n - 1) of the sources from the phase centre, [n_offset_time, n_source, 3], or
    // null and the phase centres, [n_offset_time, 2], rad.
    const double* direction_offset = nullptr;
    const double* phase_center_ra_dec = nullptr;
    const double* source_ra_dec = nullptr;            // [n_source_time, n_source, 2], rad
    const double* pointing_ra_dec = nullptr;          // [n_pointing_time, n_pointing_antenna, 2], rad
    const i64* beam_model_map = nullptr;              // [n_antenna]
    const double* parallactic_angle = nullptr;        // [n_time, n_antenna], rad, as the next three
    const double* elevation = nullptr;
    const double* receptor_position_angle = nullptr;
    const double* corrected_angle = nullptr;
    bool circular_receptors = false;
    const i64* mueller_selection = nullptr;  // [n_mueller], 0..15
    // The effects of a measurement, each null or 0 without it. The first four have a row for each time.
    const double* array_velocity = nullptr;       // [n_time, 3], in units of the speed of light
    const double* frequency_factor = nullptr;     // [n_time], from `frequency` to that of the beams
    const double* uvw_rotation = nullptr;         // [n_time, 3], rad, of the baselines in an integration
    const double* pointing_motion = nullptr;      // [n_time, 2], rad, of the antennas in it, east and north
    const double* mean_antenna_weight = nullptr;  // [n_mean_antenna]: these are the last antennas
    // [n_antenna - n_mean_antenna], the number of the mean antenna that stands for each other one
    const i64* mean_antenna_map = nullptr;
    double channel_width = 0.0;                   // Hz
    bool hanning_smoothing = false;               // of channels with this width; otherwise the mean over it
    std::vector<beam_model::BeamModel> beam_models;
    int processing_function_threads = 1;

    i64 n_time = 0, n_baseline = 0, n_frequency = 0, n_polarization = 0;
    i64 n_source = 0, n_antenna = 0, n_mean_antenna = 0, n_mueller = 0;
    // 1 or the full size of the axis
    i64 n_flux_time = 0, n_flux_frequency = 0, n_offset_time = 0, n_source_time = 0;
    i64 n_pointing_time = 0, n_pointing_antenna = 0;
};

// Adds the visibilities of the sources to call.visibility. The scratch is allocated before
// anything is written.
//
// The phases of a complex64 call are those of the antennas, at each time and channel at which the
// uvw of the baselines are differences between antennas within kUvwTolerance, and for the blocks of
// sources whose phases turn by at most kMostTurns over a channel and an integration; else, and for
// complex128, they are those of the baselines, as in the reference. The bits of a visibility
// depend neither on the number of threads nor on the other times and channels of the call: the
// same blocks of sources are added in the same order.
void calculate_visibilities(const Call& call, astroviper::fast::Isa isa);

// In wavelengths, for each of u, v and w: the error of a phase (rad) is at most
// 2 pi (|l| + |m| + |n - 1|) times as large.
inline constexpr double kUvwTolerance = 1e-7;

// How far a phase turns in a channel and in an integration is the difference between two antennas in
// single precision. With this limit the two have an error of at most 2.4e-7 turns together, which is
// 3.3e-7 of the mean of a fringe and 7.5e-7 of a smoothed one (measured with the rest of the errors:
// 5e-7 and 8e-7, rms 6e-8 and 1.1e-7).
inline constexpr double kMostTurns = 4.0;

// The table of the aperture models, made at the first call with bessel_j_over_x() of the reference.
const RadialTable& radial_table();

// The uvw of the antennas from those of the baselines.
class AntennaUvw {
public:
    AntennaUvw(const i64* antenna1, const i64* antenna2, i64 n_baseline, i64 n_antenna);

    // For the uvw[n_baseline, 3] of one time the antenna_uvw[n_antenna, 3] with
    // uvw[b] = antenna_uvw[antenna1[b]] - antenna_uvw[antenna2[b]]. Returns the largest
    // difference between the two sides, NaN if one of the uvw is not finite. The first antenna
    // of those that baselines connect is at zero.
    double solve(const double* uvw, double* antenna_uvw) const;

private:
    struct Step {  // over a baseline, from an antenna that is known to the next one
        i64 baseline, from, to;
        double sign;
    };
    std::vector<i64> antenna1_, antenna2_;
    i64 n_antenna_;
    std::vector<Step> steps_;
};

}  // namespace vis_fast
