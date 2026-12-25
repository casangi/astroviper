#include "../include/visibility_kernel.hpp"
#include "cos_sin_of_turns.hpp"
#include "parallel_for.hpp"
#include "scalar_buffer.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace visibility_kernel {

using astroviper::scalar_load;
using beam_model::BeamModel;
using beam_model::sample_jones;
using Complex = std::complex<double>;
using Matrix = std::array<Complex, 4>;  // 2x2, row by row

namespace {

constexpr double kSpeedOfLight = 299792458.0;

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

// A direction on the sky and the directions of east and north there, as unit vectors.
struct SkyFrame {
    std::array<double, 3> toward, east, north;
};

inline SkyFrame sky_frame(double ra, double dec) {
    const double cos_ra = std::cos(ra), sin_ra = std::sin(ra), cos_dec = std::cos(dec), sin_dec = std::sin(dec);
    return {{cos_ra * cos_dec, sin_ra * cos_dec, sin_dec},
            {-sin_ra, cos_ra, 0.0},
            {-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec}};
}

inline double dot(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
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
    const double* pointing = in.pointing_ra_dec + (i_time * in.n_pointing_antenna + i_antenna) * 2;
    const std::int64_t row = t * in.n_antenna + a;
    const double parallactic = scalar_load(in.parallactic_angle, row);
    const double receptor = scalar_load(in.receptor_position_angle, row);
    const double corrected = scalar_load(in.corrected_angle, row);
    return {sky_frame(scalar_load(pointing, 0), scalar_load(pointing, 1)),
            scalar_load(in.elevation, row),
            std::cos(parallactic),
            std::sin(parallactic),
            std::cos(receptor),
            std::sin(receptor),
            receptor_rotation(std::cos(corrected), -std::sin(corrected), in.circular_receptors)};
}

// jones[n_frequency, 4]: P^-1 J F of one antenna for one source, zero for a
// source more than 90 degrees from the direction in which the antenna points.
void jones_on_sky(const Inputs& in, const AntennaFrame& antenna, const SkyFrame& source, const BeamModel& model,
                  Complex* jones, std::vector<double>& work) {
    const SkyFrame& pointing = antenna.pointing;
    const double n = dot(source.toward, pointing.toward);
    if (n <= 0.0) {
        std::fill(jones, jones + 4 * in.n_frequency, 0.0);
        return;
    }
    // Direction cosines towards east and north, then in the frame of the antenna.
    const double l = dot(source.toward, pointing.east), m = dot(source.toward, pointing.north);
    sample_jones(model, -antenna.cos_parallactic * l + antenna.sin_parallactic * m,
                 antenna.sin_parallactic * l + antenna.cos_parallactic * m, antenna.elevation, in.frequency,
                 in.n_frequency, jones, work);
    // Position angle of the receptors at the source: north turns on the great
    // circle to it (meridian_convergence() of the Python module coordinate_transforms).
    const double cos_turn = (dot(pointing.east, source.east) + dot(pointing.north, source.north)) / (1.0 + n);
    const double sin_turn = (dot(pointing.north, source.east) - dot(pointing.east, source.north)) / (1.0 + n);
    const Matrix rotation = receptor_rotation(antenna.cos_receptor * cos_turn - antenna.sin_receptor * sin_turn,
                                              antenna.sin_receptor * cos_turn + antenna.cos_receptor * sin_turn,
                                              in.circular_receptors);
    for (std::int64_t c = 0; c < in.n_frequency; ++c) {
        Complex* matrix = jones + 4 * c;
        const Matrix on_sky =
            multiply(antenna.correction, multiply({matrix[0], matrix[1], matrix[2], matrix[3]}, rotation));
        std::copy(on_sky.begin(), on_sky.end(), matrix);
    }
}

}  // namespace

void calculate_visibilities(Complex* visibility, const Inputs& in, const std::vector<BeamModel>& beam_models,
                            int processing_function_threads) {
    // Element f of the Mueller matrix, row by row, takes the flux of
    // correlation (i, j) to correlation (p, q) with J1[p, i] conj(J2[q, j]).
    std::array<bool, 16> selected{};
    for (std::int64_t i = 0; i < in.n_mueller; ++i) selected[scalar_load(in.mueller_selection, i)] = true;

    std::vector<SkyFrame> sources(static_cast<std::size_t>(in.n_source_time * in.n_source));
    for (std::size_t i = 0; i < sources.size(); ++i)
        sources[i] = sky_frame(scalar_load(in.source_ra_dec, 2 * i), scalar_load(in.source_ra_dec, 2 * i + 1));

    std::vector<double> scale(static_cast<std::size_t>(in.n_frequency));
    double max_scale = 0.0;
    for (std::int64_t c = 0; c < in.n_frequency; ++c) {
        scale[c] = scalar_load(in.frequency, c) / kSpeedOfLight;
        max_scale = std::max(max_scale, std::abs(scale[c]));
    }

    // Of each time and source, antenna and channel: the Jones matrix K of the
    // antenna as the second of a baseline, and for each output correlation
    // (p, q) and j the sum over i of the selected K[p, i] S[i, j] as the first.
    const std::int64_t n_pair = in.n_time * in.n_source;
    const std::int64_t n_first = 2 * in.n_polarization;
    const std::int64_t n_sample = in.n_antenna * in.n_frequency;
    const std::int64_t pair_bytes = std::max<std::int64_t>(
        1, n_sample * (4 + n_first) * static_cast<std::int64_t>(sizeof(Complex)));
    const std::int64_t n_block = std::min(n_pair, std::max<std::int64_t>(1, kBlockBytes / pair_bytes));
    std::vector<Complex> as_first(static_cast<std::size_t>(n_block * n_sample * n_first));
    std::vector<Complex> as_second(static_cast<std::size_t>(n_block * n_sample * 4));

    for (std::int64_t block = 0; block < n_pair; block += n_block) {
        const std::int64_t n_in_block = std::min(n_block, n_pair - block);
        const auto antenna_worker = [&](std::int64_t begin, std::int64_t end) {
            std::vector<AntennaFrame> antennas(static_cast<std::size_t>(in.n_antenna));
            std::int64_t time_of_antennas = -1;
            std::vector<double> work;
            for (std::int64_t item = begin; item < end; ++item) {
                const std::int64_t pair = block + item / in.n_antenna, a = item % in.n_antenna;
                const std::int64_t t = pair / in.n_source, s = pair % in.n_source;
                if (t != time_of_antennas) {
                    for (std::int64_t i = 0; i < in.n_antenna; ++i) antennas[i] = antenna_frame(in, t, i);
                    time_of_antennas = t;
                }
                Complex* second = as_second.data() + item * in.n_frequency * 4;
                jones_on_sky(in, antennas[a],
                             sources[(in.n_source_time == 1 ? 0 : t) * in.n_source + s],
                             beam_models[scalar_load(in.beam_model_map, a)], second, work);
                Complex* first = as_first.data() + item * in.n_frequency * n_first;
                const Complex* flux_of_time =
                    in.flux + (s * in.n_flux_time + (in.n_flux_time == 1 ? 0 : t)) * in.n_flux_frequency * 4;
                for (std::int64_t c = 0; c < in.n_frequency; ++c) {
                    const Complex* flux = flux_of_time + (in.n_flux_frequency == 1 ? 0 : c) * 4;
                    for (std::int64_t o = 0; o < in.n_polarization; ++o) {
                        const std::int64_t correlation = scalar_load(in.correlation_index, o), p = correlation / 2;
                        for (std::int64_t j = 0; j < 2; ++j) {
                            Complex sum = 0.0;
                            for (std::int64_t i = 0; i < 2; ++i)
                                if (selected[4 * correlation + 2 * i + j])
                                    sum += multiply(second[4 * c + 2 * p + i], scalar_load(flux, 2 * i + j));
                            first[c * n_first + 2 * o + j] = sum;
                        }
                    }
                }
            }
        };
        const auto baseline_worker = [&](std::int64_t begin, std::int64_t end) {
            std::vector<double> cosine(static_cast<std::size_t>(in.n_frequency)), sine(cosine);
            for (std::int64_t item = 0; item < n_in_block; ++item) {
                const std::int64_t pair = block + item, t = pair / in.n_source, s = pair % in.n_source;
                const double* offset = in.direction_offset + ((in.n_offset_time == 1 ? 0 : t) * in.n_source + s) * 3;
                const double l = scalar_load(offset, 0), m = scalar_load(offset, 1), n_minus_1 = scalar_load(offset, 2);
                for (std::int64_t b = begin; b < end; ++b) {
                    const double* uvw = in.uvw + (t * in.n_baseline + b) * 3;
                    const double path =
                        scalar_load(uvw, 0) * l + scalar_load(uvw, 1) * m + scalar_load(uvw, 2) * n_minus_1;
                    if (std::abs(path) * max_scale < astroviper::kTwoTo51)
                        for (std::int64_t c = 0; c < in.n_frequency; ++c)
                            astroviper::cos_sin_of_turns(path * scale[c], cosine[c], sine[c]);
                    else
                        for (std::int64_t c = 0; c < in.n_frequency; ++c)
                            astroviper::cos_sin_of_turns<true>(path * scale[c], cosine[c], sine[c]);
                    const std::int64_t first_antenna = item * in.n_antenna + scalar_load(in.antenna1, b);
                    const std::int64_t second_antenna = item * in.n_antenna + scalar_load(in.antenna2, b);
                    const Complex* first = as_first.data() + first_antenna * in.n_frequency * n_first;
                    const Complex* second = as_second.data() + second_antenna * in.n_frequency * 4;
                    Complex* out = visibility + (t * in.n_baseline + b) * in.n_frequency * in.n_polarization;
                    for (std::int64_t c = 0; c < in.n_frequency; ++c) {
                        const Complex fringe(cosine[c], sine[c]);
                        for (std::int64_t o = 0; o < in.n_polarization; ++o) {
                            const std::int64_t q = scalar_load(in.correlation_index, o) % 2;
                            const Complex value =
                                multiply_conj(first[c * n_first + 2 * o], second[4 * c + 2 * q]) +
                                multiply_conj(first[c * n_first + 2 * o + 1], second[4 * c + 2 * q + 1]);
                            astroviper::scalar_add(out, c * in.n_polarization + o, multiply(value, fringe));
                        }
                    }
                }
            }
        };
        astroviper::parallel_for(processing_function_threads, n_in_block * in.n_antenna, antenna_worker);
        astroviper::parallel_for(processing_function_threads, in.n_baseline, baseline_worker);
    }
}

}  // namespace visibility_kernel
