#pragma once

// The part of the fast visibility kernel that is built once for each instruction set: the
// visibilities of a block of sources at one time and channel. src/vis_kernels.inc is compiled by
// src/vis_generic.cpp (baseline) and by src/vis_avx2.cpp (AVX2, x86-64 only). Both perform the
// same rounded operations in the same order, without FMA, so both give the same bits.
//
// The AVX2 unit includes this header and must define no weak symbol
// (cmake/AstroviperKernels.cmake): plain types and functions only.

#include <cstdint>

#include "sky_frame.hpp"

namespace vis_fast {

using astroviper::SkyFrame;
using i64 = std::int64_t;

// The sources of a block. Its visibilities are summed in the precision of the output, and the
// blocks in double precision, so that the error of independent sources grows like the square root
// of their number and not in proportion to it.
constexpr i64 kBlock = 128;

// The factor J_{n + 1}(k) / k of the transform of a Zernike polynomial of radial order n, for the
// aperture models. In each interval of k it is a polynomial of t, which goes from -1 to 1 there,
// with an error below 1e-15.
struct RadialTable {
    static constexpr i64 kIntervals = 512;
    static constexpr i64 kPowers = 10;  // t^0 .. t^9
    static constexpr i64 kOrders = 16;  // n = 0 .. 15
    static constexpr double kIntervalsPerUnit = 2.0;
    static constexpr double kEnd = kIntervals / kIntervalsPerUnit;  // the table has k < kEnd
    alignas(64) double coefficient[kIntervals][kPowers][kOrders];
};

// The sources of a block, as arrays over the sources.
struct Sources {
    alignas(64) double toward[3][kBlock];  // unit vector to the source,
    double east[3][kBlock];                // and to the east and the north there
    double north[3][kBlock];
    double offset[3][kBlock];  // (l, m, n - 1) from the phase centre
    double flux[8][kBlock];    // Jy, real and imaginary parts of the elements pp, pq, qp, qq
    // For visibilities that are means over a channel and an integration: the products of offset_moves
    // with the uvw are the changes of the paths in an integration, and place is the mean place of
    // the source in the channel and in the integration, from the middle and in units of the width.
    double offset_moves[3][kBlock];
    double place[2][kBlock];
};

struct Beam;  // a beam model at one channel and elevation (vis_fast.cpp)

// Antennas with the same beam model, pointing and angles at a time, which have the same Jones
// matrices, and their beam at one channel.
struct AntennaGroup {
    const i64* antenna;  // [n_antenna]
    i64 n_antenna;
    SkyFrame pointing;
    double cos_parallactic, sin_parallactic;
    double cos_receptor, sin_receptor;    // of the position angle of the receptors at the pointing,
    double cos_corrected, sin_corrected;  // and at the phase centre, which the data do not have

    i64 mean_antenna;  // the number of the one that stands for these antennas (Block)

    const Beam* beam;
    double beam_radius;  // rad: the response is zero there and beyond

    // An aperture model whose radial orders the table has; for other models n_coefficient is 0
    // and sample_beam() gives the response.
    i64 n_coefficient;
    i64 n_order;                  // 1 + the largest radial order
    const std::int32_t* radial;   // [n_coefficient], the radial order n
    const std::int32_t* angular;  // [n_coefficient], m for cos(m phi), kOrders + m for sin(m phi)
    const double* coefficient;    // [n_coefficient, 8], as the elements of Sources::flux
    double k_l, k_m;  // 2 pi / wavelength times the radius along azimuth and along elevation
};

// The response of a beam in the frame of the antenna by beam_model.cpp, as Sources::flux: for the
// directions that the table does not have and the models without a table. In vis_fast.cpp.
void sample_beam(const Beam& beam, double l, double m, double* jones);

// The sum over i of the selected K[p, i] S[i, j], for the first antenna of a baseline with the
// Jones matrix K and a source with the flux S.
struct FirstSum {
    i64 p, j;
    bool selected[2];  // i = 0, 1
    bool operator==(const FirstSum&) const = default;
};

// An output correlation (p, q): the sum over j of the first antenna's sums first[j] times
// conj(K[q, j]) of the second antenna.
struct Correlation {
    i64 first[2];  // j = 0, 1: numbers of a FirstSum
    i64 q;
};

struct Block {
    const RadialTable* table;
    Sources* sources;  // with mean antennas add_block() sets the place
    i64 n_source;      // a multiple of 8, at most kBlock
    double scale;  // frequency / speed of light, 1 / m
    bool circular_receptors;

    const AntennaGroup* group;  // [n_group]
    i64 n_group;
    const i64* group_of_antenna;  // [n_antenna]
    const double* antenna_uvw;    // [n_antenna, 3], m; null: each baseline has its own phases

    const i64* antenna1;  // [n_baseline]
    const i64* antenna2;
    const double* uvw;  // [n_baseline, 3], m
    i64 n_baseline;

    // Whether the visibilities are means over a channel or an integration, and that over the channel is
    // the smoothing of channels of this width. The phase of a source turns by channel_scale times its
    // path over the channel, and at most by these turns over the two.
    bool are_means, hanning_smoothing;
    double channel_scale;  // channel width / speed of light, 1 / m
    double largest_over_channel, largest_over_time;
    // The antennas that tell how the beams change, with their weights: over the channel, whose width
    // is relative_width times its frequency, and over the integration with the way pointing_motion.
    const AntennaGroup* mean_antenna;  // [n_mean_antenna]
    const double* mean_antenna_weight;
    const i64* mean_antenna_map;  // [n_antenna], the number of the one that stands for an antenna
    i64 n_mean_antenna;
    double relative_width;
    double pointing_motion[2];  // rad, east and north

    const FirstSum* first_sum;  // [n_first], n_first <= kMaxFirst
    i64 n_first;
    const Correlation* correlation;  // [n_polarization]
    i64 n_polarization;

    // Scratch, aligned to 64 bytes: for each antenna, or each group if the baselines have their
    // own phases, n_first and 4 complex arrays over the sources.
    double* first;   // [n_antenna, n_first, 2, kBlock]
    double* second;  // [n_antenna, 4, 2, kBlock]
    // For the means only: for each antenna the turns of its phases over the channel and over the
    // integration and their cosine and sine, and what the mean over the channel leaves of the fringes,
    // which the first channel of a block sets for all of them.
    float* turns;           // [n_antenna, 4, kBlock]
    float* channel_factor;  // [n_baseline, kBlock]
    bool first_channel;
    // With mean antennas also the change of the beam of each one from the middle to the mean, in the
    // basis of the receptors, and the visibilities that all baselines between two of them have in common.
    double* mean_change;       // [n_mean_antenna, 4, 2, kBlock]
    double* of_all_baselines;  // [n_mean_antenna, n_mean_antenna, n_polarization, 2, kBlock]
    double* steps;             // [n_mean_antenna, kMeanPlaces, kStepSize]
};

constexpr i64 kMaxFirst = 16;  // two p, two j and four selections of i
// The middle, and two places in the channel and in the integration.
constexpr i64 kMeanPlaces = 5;
constexpr i64 kStepSize = (4 + kMaxFirst) * 2 * 4;  // complex numbers for up to 4 sources

struct Kernels {
    // Add the visibilities of a block to visibility[n_baseline, n_polarization, 2] (real and
    // imaginary part), with the sums over its sources in single or in double precision.
    void (*add_block_single)(const Block& block, double* visibility);
    void (*add_block_double)(const Block& block, double* visibility);
};

Kernels generic_kernels();
#if defined(AV_HAVE_AVX2)
Kernels avx2_kernels();
#endif

}  // namespace vis_fast
