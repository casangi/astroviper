#include "../include/visibility_kernel.hpp"
#include "cos_sin_of_turns.hpp"
#include "parallel_for.hpp"
#include "scalar_buffer.hpp"
#include "sky_frame.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace visibility_kernel {

using astroviper::dot;
using astroviper::scalar_load;
using astroviper::SkyFrame;
using beam_model::BeamModel;
using beam_model::sample_jones;
using Complex = std::complex<double>;
using Matrix = std::array<Complex, 4>;  // 2x2, row by row

namespace {

constexpr double kSpeedOfLight = 299792458.0;

// As _MEAN_POINT to _SMOOTHED_WEIGHT of the Python module point_source_visibilities.
const double kMeanPoint = 0.5 * std::sqrt(0.6);
constexpr double kMeanWeight = 5.0 / 18.0;
constexpr double kSmoothedPoint = 1.0, kSmoothedWeight = 0.25;

// The plain products: std::complex would also test every result for NaN.
inline Complex multiply(Complex a, Complex b) {
    return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}
inline Complex multiply_conj(Complex a, Complex b) {  // a conj(b)
    return {a.real() * b.real() + a.imag() * b.imag(), a.imag() * b.real() - a.real() * b.imag()};
}
inline Matrix multiply(const Matrix& a, const Matrix& b) {
    return {multiply(a[0], b[0]) + multiply(a[1], b[2]), multiply(a[0], b[1]) + multiply(a[1], b[3]),
            multiply(a[2], b[0]) + multiply(a[3], b[2]), multiply(a[2], b[1]) + multiply(a[3], b[3])};
}

inline Matrix matrix_of(const Complex* values) {
    return {values[0], values[1], values[2], values[3]};
}

// The frame of a direction, ra_dec[2 * i] and ra_dec[2 * i + 1] in rad, as the array sees it at time t.
inline SkyFrame seen_frame(const Inputs& in, std::int64_t t, const double* ra_dec, std::int64_t i) {
    const SkyFrame frame = astroviper::sky_frame(scalar_load(ra_dec, 2 * i), scalar_load(ra_dec, 2 * i + 1));
    if (in.array_velocity == nullptr) return frame;
    const double velocity[3] = {scalar_load(in.array_velocity, 3 * t), scalar_load(in.array_velocity, 3 * t + 1),
                                scalar_load(in.array_velocity, 3 * t + 2)};
    return astroviper::seen_by(frame, velocity);
}

// One antenna at one time.
struct AntennaFrame {
    SkyFrame pointing;
    double elevation;
    double cos_parallactic, sin_parallactic;
    double cos_receptor, sin_receptor;  // of the position angle of the receptors at the pointing
    Matrix correction;                  // P^-1: takes the rotation at the phase centre out of the data
};

// From the polarization in the basis of receptors at position angle 0 to that
// of receptors at an angle: receptor_rotation() of the Python module jones_beams.
inline Matrix receptor_rotation(double cosine, double sine, bool circular) {
    if (circular) return {Complex(cosine, -sine), 0.0, 0.0, Complex(cosine, sine)};
    return {cosine, sine, -sine, cosine};
}

inline AntennaFrame antenna_frame(const Inputs& in, std::int64_t t, std::int64_t a) {
    const std::int64_t i_time = in.n_pointing_time == 1 ? 0 : t;
    const std::int64_t i_antenna = in.n_pointing_antenna == 1 ? 0 : a;
    const std::int64_t row = t * in.n_antenna + a;
    const double parallactic = scalar_load(in.parallactic_angle, row);
    const double receptor = scalar_load(in.receptor_position_angle, row);
    const double corrected = scalar_load(in.corrected_angle, row);
    return {seen_frame(in, t, in.pointing_ra_dec, i_time * in.n_pointing_antenna + i_antenna),
            scalar_load(in.elevation, row),
            std::cos(parallactic),
            std::sin(parallactic),
            std::cos(receptor),
            std::sin(receptor),
            receptor_rotation(std::cos(corrected), -std::sin(corrected), in.circular_receptors)};
}

// A source at one time.
struct Source {
    SkyFrame frame;
    double offset[3];        // (l, m, n - 1) from the phase centre
    double offset_moves[3];  // its product with uvw is the change of the path in an integration
};

// The antennas and the frequencies of their beams at one time.
struct AtTime {
    explicit AtTime(const Inputs& in)
        : antennas(static_cast<std::size_t>(in.n_antenna)), received(static_cast<std::size_t>(in.n_frequency)) {}

    void set(const Inputs& in, std::int64_t t) {
        if (t == time) return;
        time = t;
        for (std::int64_t i = 0; i < in.n_antenna; ++i) antennas[i] = antenna_frame(in, t, i);
        const double factor = in.frequency_factor == nullptr ? 1.0 : scalar_load(in.frequency_factor, t);
        for (std::int64_t c = 0; c < in.n_frequency; ++c) received[c] = factor * scalar_load(in.frequency, c);
    }

    std::int64_t time = -1;
    std::vector<AntennaFrame> antennas;
    std::vector<double> received;  // Hz
};

// A source as an antenna sees it.
struct View {
    double l, m, n;   // direction cosines from the pointing, towards east and north
    Matrix rotation;  // F: from the polarization at the source to the receptors
};

inline View view_of(const Inputs& in, const AntennaFrame& antenna, const SkyFrame& source) {
    const SkyFrame& pointing = antenna.pointing;
    const double n = dot(source.toward, pointing.toward);
    // Position angle of the receptors at the source: north turns on the great
    // circle to it (meridian_convergence() of the Python module coordinate_transforms).
    const double cos_turn = (dot(pointing.east, source.east) + dot(pointing.north, source.north)) / (1.0 + n);
    const double sin_turn = (dot(pointing.north, source.east) - dot(pointing.east, source.north)) / (1.0 + n);
    return {dot(source.toward, pointing.east), dot(source.toward, pointing.north), n,
            receptor_rotation(antenna.cos_receptor * cos_turn - antenna.sin_receptor * sin_turn,
                              antenna.sin_receptor * cos_turn + antenna.cos_receptor * sin_turn,
                              in.circular_receptors)};
}

// jones[n_frequency, 4]: the beam J of an antenna at the offset (l, m) of a source from its pointing, with the
// size at `frequency`. For a source less than 90 degrees from the pointing: the others have no response.
void beam_of(const Inputs& in, const AntennaFrame& antenna, double l, double m, const BeamModel& model,
             const double* frequency, Complex* jones, std::vector<double>& work) {
    sample_jones(model, -antenna.cos_parallactic * l + antenna.sin_parallactic * m,
                 antenna.sin_parallactic * l + antenna.cos_parallactic * m, antenna.elevation, frequency,
                 in.n_frequency, jones, work);
}

// Which output correlations a call has, and of which Mueller elements.
struct Correlations {
    explicit Correlations(const Inputs& in) : n_first(2 * in.n_polarization) {
        for (std::int64_t i = 0; i < in.n_polarization; ++i) output.push_back(scalar_load(in.correlation_index, i));
        for (std::int64_t i = 0; i < in.n_mueller; ++i) selected[scalar_load(in.mueller_selection, i)] = true;
    }

    // first[n_first]: for each output correlation (p, q) and j the sum over i of the selected K[p, i] S[i, j],
    // for the first antenna of a baseline with the matrix K and a source with the flux S.
    void set_first(const Matrix& k, const Complex* flux, Complex* first) const {
        for (std::size_t o = 0; o < output.size(); ++o)
            for (std::int64_t j = 0; j < 2; ++j) {
                Complex sum = 0.0;
                for (std::int64_t i = 0; i < 2; ++i)
                    if (selected[4 * output[o] + 2 * i + j])
                        sum += multiply(k[2 * (output[o] / 2) + i], scalar_load(flux, 2 * i + j));
                first[2 * o + j] = sum;
            }
    }

    // The visibility of the output correlation o, from this and the matrix K of the second antenna.
    Complex visibility(const Complex* first, const Complex* second, std::int64_t o) const {
        const std::int64_t q = output[o] % 2;
        return multiply_conj(first[2 * o], second[2 * q]) + multiply_conj(first[2 * o + 1], second[2 * q + 1]);
    }

    std::vector<std::int64_t> output;  // [n_polarization], 0..3 in the order pp, pq, qp, qq
    // Element f of the Mueller matrix, row by row, takes the flux of
    // correlation (i, j) to correlation (p, q) with J1[p, i] conj(J2[q, j]).
    std::array<bool, 16> selected{};
    std::int64_t n_first;
};

// The means over a channel and an integration that the change of the beams makes, for one source at one
// time, from the mean antennas: _change_of_beams() of the Python module point_source_visibilities.
class ChangeOfBeams {
public:
    ChangeOfBeams(const Inputs& in, const std::vector<BeamModel>& beam_models, const Correlations& correlations)
        : in_(in), beam_models_(beam_models), correlations_(correlations), at_(in.n_frequency),
          power_(2 * in.n_frequency), moment_(2 * in.n_frequency) {
        const auto add_places = [this](int effect, double point, double weight) {
            places_.insert(places_.end(), {{effect, -point, weight}, {effect, point, weight}});
            weight_of_middle_[effect] = 1.0 - 2.0 * weight;
        };
        if (in.channel_width != 0.0 && in.hanning_smoothing) add_places(0, kSmoothedPoint, kSmoothedWeight);
        if (in.channel_width != 0.0 && !in.hanning_smoothing) add_places(0, kMeanPoint, kMeanWeight);
        if (in.pointing_motion != nullptr) add_places(1, kMeanPoint, kMeanWeight);
        // The other places have the numbers 1, 2, ... after the middle, which later has the mean.
        const std::size_t n_place = places_.size() + 1, n_channel = in.n_frequency;
        jones_.resize(n_place * n_channel * 4);
        on_sky_.resize(in.n_mean_antenna * n_place * n_channel);
        as_first_.resize(in.n_mean_antenna * n_place * n_channel * correlations.n_first);
    }

    // The numbers that one source at one time has, besides its place, for each channel.
    static std::int64_t n_change(const Inputs& in) { return in.n_mean_antenna * 4; }
    static std::int64_t n_of_all_baselines(const Inputs& in) {
        return in.n_mean_antenna * in.n_mean_antenna * in.n_polarization;
    }

    // antennas[n_antenna] at time t, received[n_frequency] the frequencies of the beams, flux_at(c) the flux
    // [4] at a channel. Sets, for each channel, the mean place[2] of the source in the channel and in the
    // integration, mean_change[n_mean_antenna, 4], in the basis of the receptors, and
    // of_all_baselines[n_mean_antenna, n_mean_antenna, n_polarization].
    template <typename FluxAt>
    void operator()(std::int64_t t, const std::vector<AntennaFrame>& antennas, const SkyFrame& source,
                    const std::vector<double>& received, const FluxAt& flux_at, double* place, Complex* mean_change,
                    Complex* of_all_baselines) {
        const std::int64_t n_channel = in_.n_frequency, n_place = std::ssize(places_) + 1, n_mean = in_.n_mean_antenna;
        std::fill(power_.begin(), power_.end(), 0.0);
        std::fill(moment_.begin(), moment_.end(), 0.0);
        for (std::int64_t i = 0; i < n_mean; ++i) {
            set_jones(t, antennas[in_.n_antenna - n_mean + i], source,
                      beam_models_[scalar_load(in_.beam_model_map, in_.n_antenna - n_mean + i)], received,
                      &on_sky_[i * n_place * n_channel]);
            const double weight = scalar_load(in_.mean_antenna_weight, i);
            for (std::int64_t c = 0; c < n_channel; ++c) {
                Matrix* const on_sky = &on_sky_[(i * n_place) * n_channel + c];
                Complex* const jones = &jones_[4 * c];
                // Without the direction of a mean antenna (NaN) nothing is known about its change.
                double of_all = 0.0;
                for (std::int64_t p = 0; p < n_place; ++p) of_all += power_of(on_sky[p * n_channel]);
                const bool is_known = std::isfinite(of_all);
                add_power(c, is_known ? weight : 0.0);
                Complex* const change = mean_change + (c * n_mean + i) * 4;
                std::fill(change, change + 4, 0.0);
                Matrix mean{};
                for (std::int64_t p = 1; p < n_place; ++p)
                    for (int e = 0; e < 4; ++e) {
                        Complex& of_place = on_sky[p * n_channel][e];
                        of_place = is_known ? of_place - on_sky[0][e] : 0.0;
                        mean[e] += weight_at(p) * of_place;
                        if (is_known) change[e] += weight_at(p) * (jones[4 * p * n_channel + e] - jones[e]);
                    }
                on_sky[0] = mean;
                for (std::int64_t p = 0; p < n_place; ++p)
                    correlations_.set_first(on_sky[p * n_channel], flux_at(c), first_of(i, p, c));
            }
        }
        for (std::int64_t c = 0; c < n_channel; ++c) {
            for (int effect = 0; effect < 2; ++effect) {
                const double power = power_[2 * c + effect];
                place[2 * c + effect] = power > 0.0 ? moment_[2 * c + effect] / power : 0.0;
            }
            for (std::int64_t i = 0; i < n_mean; ++i)
                for (std::int64_t j = 0; j < n_mean; ++j)
                    for (std::int64_t o = 0; o < in_.n_polarization; ++o) {
                        Complex sum = 0.0;
                        for (std::int64_t p = 0; p < n_place; ++p)
                            sum += (p == 0 ? -1.0 : weight_at(p)) *
                                   correlations_.visibility(first_of(i, p, c),
                                                            on_sky_[(j * n_place + p) * n_channel + c].data(), o);
                        *of_all_baselines++ = sum;
                    }
        }
    }

private:
    struct Place {
        int effect;     // in the channel (0) or in the integration (1)
        double point;   // from the middle, in units of its width
        double weight;  // in the mean
    };
    double weight_at(std::int64_t p) const { return places_[p - 1].weight; }

    // jones_[n_place, n_frequency, 4] of a mean antenna, and P^-1 J F as on_sky[n_place, n_frequency].
    void set_jones(std::int64_t t, const AntennaFrame& antenna, const SkyFrame& source, const BeamModel& model,
                   const std::vector<double>& received, Matrix* on_sky) {
        const std::int64_t n_channel = in_.n_frequency, n_place = std::ssize(places_) + 1;
        const View view = view_of(in_, antenna, source);
        if (view.n <= 0.0) {
            std::fill(jones_.begin(), jones_.end(), 0.0);
            std::fill(on_sky, on_sky + n_place * n_channel, Matrix{});
            return;
        }
        for (std::int64_t p = 0; p < n_place; ++p) {
            double l = view.l, m = view.m;
            at_ = received;
            if (p > 0) {
                const auto [effect, point, weight] = places_[p - 1];
                if (effect == 0) {
                    for (std::int64_t c = 0; c < n_channel; ++c)
                        at_[c] *= 1.0 + point * (in_.channel_width / scalar_load(in_.frequency, c));
                } else {
                    l -= point * scalar_load(in_.pointing_motion, 2 * t);
                    m -= point * scalar_load(in_.pointing_motion, 2 * t + 1);
                }
            }
            Complex* const jones = &jones_[4 * p * n_channel];
            beam_of(in_, antenna, l, m, model, at_.data(), jones, work_);
            for (std::int64_t c = 0; c < n_channel; ++c)
                on_sky[p * n_channel + c] =
                    multiply(antenna.correction, multiply(matrix_of(jones + 4 * c), view.rotation));
        }
    }

    // Adds the power of a mean antenna, whose Jones matrices are in jones_, and the places times it.
    void add_power(std::int64_t c, double weight) {
        if (weight == 0.0) return;
        const auto power_at = [&](std::int64_t p) {
            return power_of(matrix_of(&jones_[4 * (p * in_.n_frequency + c)]));
        };
        for (int effect = 0; effect < 2; ++effect)
            power_[2 * c + effect] += weight_of_middle_[effect] * weight * power_at(0);
        for (std::size_t p = 0; p < places_.size(); ++p) {
            const double power = places_[p].weight * weight * power_at(p + 1);
            power_[2 * c + places_[p].effect] += power;
            moment_[2 * c + places_[p].effect] += places_[p].point * power;
        }
    }

    Complex* first_of(std::int64_t i, std::int64_t p, std::int64_t c) {
        const std::int64_t n_place = std::ssize(places_) + 1;
        return &as_first_[((i * n_place + p) * in_.n_frequency + c) * correlations_.n_first];
    }
    static double power_of(const Matrix& k) {
        return std::norm(k[0]) + std::norm(k[1]) + std::norm(k[2]) + std::norm(k[3]);
    }

    const Inputs& in_;
    const std::vector<BeamModel>& beam_models_;
    const Correlations& correlations_;
    std::vector<Place> places_;
    double weight_of_middle_[2] = {1.0, 1.0};  // in the mean over the channel and over the integration
    std::vector<double> at_, work_;
    std::vector<double> power_, moment_;  // [n_frequency, 2], of the channel and of the integration
    std::vector<Complex> jones_;          // [n_place, n_frequency, 4]
    std::vector<Matrix> on_sky_;          // [n_mean_antenna, n_place, n_frequency]
    std::vector<Complex> as_first_;       // [n_mean_antenna, n_place, n_frequency, n_first]
};

// The fringes of a source on a few baselines at one time, in loops that the compiler vectorises.
class Fringes {
public:
    static constexpr std::int64_t kBaselines = 32;

    explicit Fringes(const Inputs& in)
        : cosine(kBaselines * in.n_frequency), sine(kBaselines * in.n_frequency), in_(in),
          scale_(in.n_frequency), turns_(kBaselines * in.n_frequency), over_time_(kBaselines * in.n_frequency) {
        for (std::int64_t c = 0; c < in.n_frequency; ++c) scale_[c] = scalar_load(in.frequency, c) / kSpeedOfLight;
    }

    // Sets the first n rows of cosine and sine for uvw[n, 3]. For visibilities that are means over a channel
    // or an integration, `place` is the mean place[n_frequency, 2] of the source in the two; else null.
    void set(const Source& source, const double* uvw, std::int64_t n, const double* place) {
        const std::int64_t n_frequency = in_.n_frequency, n_turns = n * n_frequency;
        double* const turns = turns_.data();
        double* const c_ = cosine.data();
        double* const s_ = sine.data();
        double largest = 0.0;
        for (std::int64_t b = 0; b < n; ++b) {
            double of_baseline[3];
            for (int x = 0; x < 3; ++x) of_baseline[x] = scalar_load(uvw, 3 * b + x);
            const double path = dot(of_baseline, source.offset);
            for (std::int64_t c = 0; c < n_frequency; ++c) {
                turns[b * n_frequency + c] = path * scale_[c];
                largest = std::max(largest, std::abs(turns[b * n_frequency + c]));
            }
            if (place == nullptr) continue;
            // How far the fringe turns over the channel and over the integration.
            const double over_channel = in_.channel_width / kSpeedOfLight * path;
            const double change = in_.uvw_rotation == nullptr ? 0.0 : dot(of_baseline, source.offset_moves);
            over_channel_[b] = over_channel;
            for (std::int64_t c = 0; c < n_frequency; ++c) {
                const double over_time = change * scale_[c];
                over_time_[b * n_frequency + c] = over_time;
                turns[b * n_frequency + c] += over_channel * place[2 * c] + over_time * place[2 * c + 1];
            }
        }
        if (largest < astroviper::kTwoTo51)
            for (std::int64_t i = 0; i < n_turns; ++i) astroviper::cos_sin_of_turns(turns[i], c_[i], s_[i]);
        else
            for (std::int64_t i = 0; i < n_turns; ++i) astroviper::cos_sin_of_turns<true>(turns[i], c_[i], s_[i]);
        if (place == nullptr) return;
        for (std::int64_t i = 0; i < n_turns; ++i) over_time_[i] = sinc(over_time_[i]);
        for (std::int64_t b = 0; b < n; ++b)
            over_channel_[b] = in_.hanning_smoothing ? smoothed(over_channel_[b]) : sinc(over_channel_[b]);
        for (std::int64_t b = 0; b < n; ++b)
            for (std::int64_t i = b * n_frequency; i < (b + 1) * n_frequency; ++i) {
                const double weaker = over_channel_[b] * over_time_[i];
                c_[i] *= weaker;
                s_[i] *= weaker;
            }
    }

    std::vector<double> cosine, sine;  // [kBaselines, n_frequency]

private:
    static double sinc(double x) {  // sin(pi x) / (pi x)
        double cosine_of_half, sine_of_half;
        astroviper::cos_sin_of_turns<true>(0.5 * x, cosine_of_half, sine_of_half);
        const double angle = 0.5 * astroviper::kTwoPi * x;
        return angle == 0.0 ? 1.0 : sine_of_half / (angle == 0.0 ? 1.0 : angle);
    }
    static double smoothed(double x) {  // cos^2(pi x) up to half a turn, then 0
        double cosine_of_half, sine_of_half;
        astroviper::cos_sin_of_turns<true>(0.5 * x, cosine_of_half, sine_of_half);
        return std::abs(x) >= 0.5 ? 0.0 : cosine_of_half * cosine_of_half;
    }

    const Inputs& in_;
    std::vector<double> scale_, turns_, over_time_;
    double over_channel_[kBaselines];
};

}  // namespace

void calculate_visibilities(Complex* visibility, const Inputs& in, const std::vector<BeamModel>& beam_models,
                            int processing_function_threads) {
    const Correlations correlations(in);
    const bool beams_change = in.n_mean_antenna > 0;
    // Whether the visibilities are means over a channel or an integration.
    const bool are_means = beams_change || in.channel_width != 0.0 || in.uvw_rotation != nullptr;
    const std::int64_t n_observing = in.n_antenna - in.n_mean_antenna;

    // Of each time and source, antenna and channel: the Jones matrix K of the
    // antenna as the second of a baseline, and for each output correlation
    // (p, q) and j the sum over i of the selected K[p, i] S[i, j] as the first.
    const std::int64_t n_pair = in.n_time * in.n_source;
    const std::int64_t n_first = correlations.n_first;
    const std::int64_t n_sample = n_observing * in.n_frequency;
    // With mean antennas also what ChangeOfBeams has of each time, source and channel.
    const std::int64_t n_change = ChangeOfBeams::n_change(in), n_of_all = ChangeOfBeams::n_of_all_baselines(in);
    const std::int64_t pair_bytes =
        std::max<std::int64_t>(1, (n_sample * (4 + n_first) + in.n_frequency * (n_change + n_of_all)) *
                                      static_cast<std::int64_t>(sizeof(Complex)));
    const std::int64_t n_block = std::min(n_pair, std::max<std::int64_t>(1, kBlockBytes / pair_bytes));
    std::vector<Complex> as_first(static_cast<std::size_t>(n_block * n_sample * n_first));
    std::vector<Complex> as_second(static_cast<std::size_t>(n_block * n_sample * 4));
    std::vector<Source> sources(static_cast<std::size_t>(n_block));
    std::vector<double> places(static_cast<std::size_t>(are_means ? n_block * in.n_frequency * 2 : 0));
    std::vector<Complex> mean_changes(static_cast<std::size_t>(n_block * in.n_frequency * n_change));
    std::vector<Complex> of_all_baselines(static_cast<std::size_t>(n_block * in.n_frequency * n_of_all));

    for (std::int64_t block = 0; block < n_pair; block += n_block) {
        const std::int64_t n_in_block = std::min(n_block, n_pair - block);
        const auto flux_at = [&](std::int64_t t, std::int64_t s, std::int64_t c) {
            return in.flux + ((s * in.n_flux_time + (in.n_flux_time == 1 ? 0 : t)) * in.n_flux_frequency +
                              (in.n_flux_frequency == 1 ? 0 : c)) * 4;
        };
        const auto source_worker = [&](std::int64_t begin, std::int64_t end) {
            AtTime at_time(in);
            ChangeOfBeams change_of_beams(in, beam_models, correlations);
            for (std::int64_t item = begin; item < end; ++item) {
                const std::int64_t t = (block + item) / in.n_source, s = (block + item) % in.n_source;
                Source& source = sources[item];
                source.frame = seen_frame(in, t, in.source_ra_dec, (in.n_source_time == 1 ? 0 : t) * in.n_source + s);
                const std::int64_t i_time = in.n_offset_time == 1 ? 0 : t;
                if (in.direction_offset == nullptr) {
                    const SkyFrame center = seen_frame(in, t, in.phase_center_ra_dec, i_time);
                    astroviper::direction_offset(center, source.frame.toward, source.offset);
                } else {
                    for (int x = 0; x < 3; ++x)
                        source.offset[x] = scalar_load(in.direction_offset, (i_time * in.n_source + s) * 3 + x);
                }
                if (in.uvw_rotation != nullptr) {  // offset x rotation
                    const double* const o = source.offset;
                    double r[3];
                    for (int x = 0; x < 3; ++x) r[x] = scalar_load(in.uvw_rotation, 3 * t + x);
                    source.offset_moves[0] = o[1] * r[2] - o[2] * r[1];
                    source.offset_moves[1] = o[2] * r[0] - o[0] * r[2];
                    source.offset_moves[2] = o[0] * r[1] - o[1] * r[0];
                }
                if (!beams_change) continue;
                at_time.set(in, t);
                const std::int64_t row = item * in.n_frequency;
                change_of_beams(t, at_time.antennas, source.frame, at_time.received,
                                [&](std::int64_t c) { return flux_at(t, s, c); }, places.data() + row * 2,
                                mean_changes.data() + row * n_change, of_all_baselines.data() + row * n_of_all);
            }
        };
        const auto antenna_worker = [&](std::int64_t begin, std::int64_t end) {
            AtTime at_time(in);
            std::vector<double> work;
            for (std::int64_t item = begin; item < end; ++item) {
                const std::int64_t i_pair = item / n_observing, a = item % n_observing;
                const std::int64_t t = (block + i_pair) / in.n_source, s = (block + i_pair) % in.n_source;
                at_time.set(in, t);
                const AntennaFrame& antenna = at_time.antennas[a];
                Complex* second = as_second.data() + item * in.n_frequency * 4;
                Complex* first = as_first.data() + item * in.n_frequency * n_first;
                const View view = view_of(in, antenna, sources[i_pair].frame);
                if (view.n <= 0.0) {
                    std::fill(second, second + in.n_frequency * 4, 0.0);
                    std::fill(first, first + in.n_frequency * n_first, 0.0);
                    continue;
                }
                beam_of(in, antenna, view.l, view.m, beam_models[scalar_load(in.beam_model_map, a)],
                        at_time.received.data(), second, work);
                for (std::int64_t c = 0; c < in.n_frequency; ++c, second += 4, first += n_first) {
                    if (beams_change) {
                        const Complex* const change = mean_changes.data() + (i_pair * in.n_frequency + c) * n_change +
                                                      4 * scalar_load(in.mean_antenna_map, a);
                        for (int e = 0; e < 4; ++e) second[e] += change[e];
                    }
                    const Matrix k = multiply(antenna.correction, multiply(matrix_of(second), view.rotation));
                    std::copy(k.begin(), k.end(), second);
                    correlations.set_first(k, flux_at(t, s, c), first);
                }
            }
        };
        const auto baseline_worker = [&](std::int64_t begin, std::int64_t end) {
            Fringes fringes(in);
            for (std::int64_t item = 0; item < n_in_block; ++item) {
                const std::int64_t row = (block + item) / in.n_source * in.n_baseline;
                const double* place = are_means ? places.data() + item * in.n_frequency * 2 : nullptr;
                for (std::int64_t b = begin; b < end; ++b) {
                    const std::int64_t i_fringe = (b - begin) % Fringes::kBaselines;
                    if (i_fringe == 0)
                        fringes.set(sources[item], in.uvw + (row + b) * 3, std::min(end - b, Fringes::kBaselines),
                                    place);
                    const std::int64_t antenna1 = scalar_load(in.antenna1, b), antenna2 = scalar_load(in.antenna2, b);
                    const Complex* first = as_first.data() + (item * n_observing + antenna1) * in.n_frequency * n_first;
                    const Complex* second = as_second.data() + (item * n_observing + antenna2) * in.n_frequency * 4;
                    const Complex* of_all = nullptr;
                    if (beams_change)
                        of_all = of_all_baselines.data() + item * in.n_frequency * n_of_all +
                                 (scalar_load(in.mean_antenna_map, antenna1) * in.n_mean_antenna +
                                  scalar_load(in.mean_antenna_map, antenna2)) * in.n_polarization;
                    Complex* out = visibility + (row + b) * in.n_frequency * in.n_polarization;
                    for (std::int64_t c = 0; c < in.n_frequency; ++c) {
                        const Complex fringe(fringes.cosine[i_fringe * in.n_frequency + c],
                                             fringes.sine[i_fringe * in.n_frequency + c]);
                        for (std::int64_t o = 0; o < in.n_polarization; ++o) {
                            Complex value = correlations.visibility(first + c * n_first, second + 4 * c, o);
                            if (beams_change) value += of_all[c * n_of_all + o];
                            astroviper::scalar_add(out, c * in.n_polarization + o, multiply(value, fringe));
                        }
                    }
                }
            }
        };
        astroviper::parallel_for(processing_function_threads, n_in_block, source_worker);
        astroviper::parallel_for(processing_function_threads, n_in_block * n_observing, antenna_worker);
        astroviper::parallel_for(processing_function_threads, in.n_baseline, baseline_worker);
    }
}

}  // namespace visibility_kernel
