#pragma once

// What the paths of the fast dft_predict share (dft_separable.cpp): the
// samples and model planes of a call, and the write of their visibilities.

#include <cmath>
#include <complex>
#include <cstring>
#include <vector>

#include "dft_fast.hpp"

namespace dft_fast {

template <typename T>
constexpr bool kComplex = false;
template <typename T>
constexpr bool kComplex<std::complex<T>> = true;

// Part 0 (real) or 1 (imaginary) of a model value, as the reference reads it (read_model).
template <typename ModelT>
double part_of(const ModelT& value, int part) {
    if constexpr (kComplex<ModelT>) {
        return static_cast<double>(part == 0 ? value.real() : value.imag());
    } else {
        return static_cast<double>(value);
    }
}

inline constexpr double kSpeedOfLight = 299792458.0;

// |u| and |v| below 2^51 turns keep u l and v m (|l|, |m| < 1) in the range
// where cos_sin_of_turns reduces exactly.
inline constexpr double kMaxTurns = 0x1p51;

// The reference's large_phases bound (main #480): a sample with |u| + |v| + |w| of
// 2^50 turns or more can have a phase of 2^51 turns, which the reference reduces
// with reduce_turns (exact at any magnitude) and neither path does, so a call with
// such a sample declines. Below it every phase stays under 2^51 turns, where both
// reductions are the same bits.
inline constexpr double kLargePhases = 0x1p50;

// A row of the visibilities that the reference predicts (the others are left
// unchanged by both).
inline bool used(const double* uvw) {
    return std::isfinite(uvw[0]) && std::isfinite(uvw[1]) && std::isfinite(uvw[2]);
}

inline i64 round_up(i64 x, i64 step) {
    return (x + step - 1) / step * step;
}

// The samples of every model plane (a_time, a_chan) are the used rows of model
// time a_time times the channels of model channel a_chan; sample s of a plane
// is row rows[row_start[a_time] + s / n_channels] and channel
// channels[channel_start[a_chan] + s % n_channels].
struct Samples {
    std::vector<i64> row_start, rows;
    std::vector<i64> channel_start, channels;

    explicit Samples(const Call& call)
        : row_start(static_cast<std::size_t>(call.m_time + 1), 0),
          channel_start(static_cast<std::size_t>(call.m_chan + 1), 0) {
        const i64 n_rows = call.n_time * call.n_baseline;
        for (i64 row = 0; row < n_rows; ++row) {
            if (used(call.uvw + 3 * row)) ++row_start[call.time_map[row / call.n_baseline] + 1];
        }
        for (i64 c = 0; c < call.n_vis_chan; ++c) ++channel_start[call.frequency_map[c] + 1];
        for (i64 t = 0; t < call.m_time; ++t) row_start[t + 1] += row_start[t];
        for (i64 c = 0; c < call.m_chan; ++c) channel_start[c + 1] += channel_start[c];
        rows.resize(static_cast<std::size_t>(row_start[call.m_time]));
        channels.resize(static_cast<std::size_t>(channel_start[call.m_chan]));
        std::vector<i64> next(row_start.begin(), row_start.end() - 1);
        for (i64 row = 0; row < n_rows; ++row) {
            if (used(call.uvw + 3 * row)) rows[next[call.time_map[row / call.n_baseline]]++] = row;
        }
        next.assign(channel_start.begin(), channel_start.end() - 1);
        for (i64 c = 0; c < call.n_vis_chan; ++c) channels[next[call.frequency_map[c]]++] = c;
    }

    i64 n_rows(i64 a_time) const { return row_start[a_time + 1] - row_start[a_time]; }
    i64 n_channels(i64 a_chan) const { return channel_start[a_chan + 1] - channel_start[a_chan]; }
};

// A model plane with samples, and its layout.
struct Plane {
    i64 a_time, a_chan, n_samples;
    PlaneLayout layout;
};

// Writes samples first, ..., first + count - 1 of plane: sample first + k has
// the sums X[c] = x_re[c * width + k] + i x_im[c * width + k], and visibility
// polarization p is the combination correlations[p] of them
// (PlaneLayout::Correlation), or 0 for every p when correlations is null (a
// plane without sums).
template <typename VisT>
void write_samples(const Call& call, const Samples& samples, const Plane& plane,
                   const PlaneLayout::Correlation* correlations, const double* x_re,
                   const double* x_im, i64 width, i64 first, i64 count) {
    const i64* rows = samples.rows.data() + samples.row_start[plane.a_time];
    const i64* channels = samples.channels.data() + samples.channel_start[plane.a_chan];
    const i64 n_channels = samples.n_channels(plane.a_chan);

    // The visibilities, written where the reference writes them: the NaN
    // values are kept, the others overwritten by the double sums narrowed.
    // vis_data may be misaligned, so its values are read and written as bytes.
    using VisElement = typename VisT::value_type;
    constexpr auto kBytes = static_cast<i64>(sizeof(VisT));
    auto* const vis = static_cast<unsigned char*>(call.vis);
    for (i64 k = 0; k < count; ++k) {
        const i64 row = rows[(first + k) / n_channels];
        const i64 sample = row * call.n_vis_chan + channels[(first + k) % n_channels];
        for (i64 pol = 0; pol < call.n_pol; ++pol) {
            unsigned char* out = vis + (sample * call.n_pol + pol) * kBytes;
            VisT current;
            std::memcpy(&current, out, sizeof(VisT));
            if (std::isnan(static_cast<double>(current.real())) ||
                std::isnan(static_cast<double>(current.imag())))
                continue;
            double re = 0.0, im = 0.0;
            if (correlations != nullptr) {
                const PlaneLayout::Correlation& correlation = correlations[pol];
                if (correlation.re >= 0) {
                    re = correlation.re_sign * x_re[correlation.re * width + k];
                    im = correlation.re_sign * x_im[correlation.re * width + k];
                }
                if (correlation.im >= 0) {  // i X = -X_im + i X_re
                    re = re - correlation.im_sign * x_im[correlation.im * width + k];
                    im = im + correlation.im_sign * x_re[correlation.im * width + k];
                }
            }
            const VisT value(static_cast<VisElement>(re), static_cast<VisElement>(im));
            std::memcpy(out, &value, sizeof(VisT));
        }
    }
}

}  // namespace dft_fast
