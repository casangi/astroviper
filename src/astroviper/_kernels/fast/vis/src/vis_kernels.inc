// The code of the fast visibility kernel that is built for each instruction set
// (vis_kernels.hpp). vis_generic.cpp and vis_avx2.cpp include it inside an anonymous namespace,
// after <cmath> and vis_kernels.hpp, so that all of it is internal to the unit and the AVX2 unit
// defines no weak symbol. This includes the reference's cos_sin_of_turns: the <cmath> of its
// header is already there.
//
// Each lane of a Vec is a source, and performs the rounded operations of the scalar code of the
// reference (visibility_kernel.cpp, beam_model.cpp), except for the radial functions of the aperture
// models, which come from RadialTable. The sums over the sources (add_baseline) have another order
// than there. Both are the same in all units, so the number of lanes changes no bit.

#include "cos_sin_of_turns.hpp"

using vis_fast::AntennaGroup;
using vis_fast::Block;
using vis_fast::Correlation;
using vis_fast::FirstSum;
using vis_fast::i64;
using vis_fast::kBlock;
using vis_fast::kMaxFirst;
using vis_fast::kMeanPlaces;
using vis_fast::kStepSize;
using vis_fast::RadialTable;
using vis_fast::SkyFrame;
using vis_fast::Sources;

// A Vec fills one register. GCC copies a number to all lanes of a longer one through the memory,
// which would make the baseline version 10 times as slow.
#if defined(__AVX__)
constexpr i64 kLanes = 4;
#else
constexpr i64 kLanes = 2;
#endif
typedef double Vec __attribute__((vector_size(8 * kLanes), may_alias));
typedef long long Mask __attribute__((vector_size(8 * kLanes), may_alias));

[[gnu::always_inline]] inline const Vec& at(const double* p) {
    return *reinterpret_cast<const Vec*>(p);  // aligned to 8 * kLanes bytes
}
[[gnu::always_inline]] inline Vec& at(double* p) {
    return *reinterpret_cast<Vec*>(p);
}

[[gnu::always_inline]] inline Vec all_lanes(double x) {
#if defined(__AVX__)
    return Vec{x, x, x, x};
#else
    return Vec{x, x};
#endif
}

[[gnu::always_inline]] inline bool any(const Mask& mask) {
    long long bits = 0;
#pragma GCC unroll 4
    for (i64 lane = 0; lane < kLanes; ++lane) bits |= mask[lane];
    return bits != 0;
}

// The square root of each lane, for x >= 0 or NaN. std::sqrt also sets errno, which keeps it from
// being vectorised.
[[gnu::always_inline]] inline Vec square_root(const Vec& x) {
#if __has_builtin(__builtin_elementwise_sqrt)
    return __builtin_elementwise_sqrt(x);  // Clang
#elif defined(__AVX__)
    return __builtin_ia32_sqrtpd256(x);
#elif defined(__SSE2__)
    return __builtin_ia32_sqrtpd(x);
#else
    return Vec{std::sqrt(x[0]), std::sqrt(x[1])};
#endif
}

// out[i][j] = in[j][i]
[[gnu::always_inline]] inline void transpose(const Vec (&in)[kLanes], Vec* out) {
#if defined(__AVX__)
    const Vec even_low = __builtin_shufflevector(in[0], in[1], 0, 4, 2, 6);
    const Vec odd_low = __builtin_shufflevector(in[0], in[1], 1, 5, 3, 7);
    const Vec even_high = __builtin_shufflevector(in[2], in[3], 0, 4, 2, 6);
    const Vec odd_high = __builtin_shufflevector(in[2], in[3], 1, 5, 3, 7);
    out[0] = __builtin_shufflevector(even_low, even_high, 0, 1, 4, 5);
    out[1] = __builtin_shufflevector(odd_low, odd_high, 0, 1, 4, 5);
    out[2] = __builtin_shufflevector(even_low, even_high, 2, 3, 6, 7);
    out[3] = __builtin_shufflevector(odd_low, odd_high, 2, 3, 6, 7);
#else
    out[0] = __builtin_shufflevector(in[0], in[1], 0, 2);
    out[1] = __builtin_shufflevector(in[0], in[1], 1, 3);
#endif
}

struct Complex {
    Vec re, im;
};

[[gnu::always_inline]] inline Complex operator+(const Complex& a, const Complex& b) {
    return {a.re + b.re, a.im + b.im};
}

[[gnu::always_inline]] inline Complex operator-(const Complex& a, const Complex& b) {
    return {a.re - b.re, a.im - b.im};
}

[[gnu::always_inline]] inline Complex operator*(const Complex& a, const Complex& b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

[[gnu::always_inline]] inline Vec norm(const Complex& a) {
    return a.re * a.re + a.im * a.im;
}

struct Matrix {  // 2 x 2, row by row
    Complex element[4];
};

[[gnu::always_inline]] inline Matrix operator*(const Matrix& a, const Matrix& b) {
    return {{a.element[0] * b.element[0] + a.element[1] * b.element[2],
             a.element[0] * b.element[1] + a.element[1] * b.element[3],
             a.element[2] * b.element[0] + a.element[3] * b.element[2],
             a.element[2] * b.element[1] + a.element[3] * b.element[3]}};
}

[[gnu::always_inline]] inline Matrix operator+(const Matrix& a, const Matrix& b) {
    return {{a.element[0] + b.element[0], a.element[1] + b.element[1], a.element[2] + b.element[2],
             a.element[3] + b.element[3]}};
}

[[gnu::always_inline]] inline Matrix operator-(const Matrix& a, const Matrix& b) {
    return {{a.element[0] - b.element[0], a.element[1] - b.element[1], a.element[2] - b.element[2],
             a.element[3] - b.element[3]}};
}

// a conj(b)
[[gnu::always_inline]] inline Complex times_conjugate(const Complex& a, const Complex& b) {
    return {a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im};
}

// As visibility_kernel.cpp.
[[gnu::always_inline]] inline Matrix receptor_rotation(const Vec& cosine, const Vec& sine,
                                                       bool circular) {
    const Vec zero{};
    if (circular) return {{{cosine, -sine}, {zero, zero}, {zero, zero}, {cosine, sine}}};
    return {{{cosine, zero}, {sine, zero}, {-sine, zero}, {cosine, zero}}};
}

// The scalar product of an array of vectors, at source s, with one vector.
[[gnu::always_inline]] inline Vec dot(const double (&a)[3][kBlock], i64 s, const double (&b)[3]) {
    return at(a[0] + s) * b[0] + at(a[1] + s) * b[1] + at(a[2] + s) * b[2];
}

// The Jones matrices of an aperture model at the point (x, y), at the distance k < kEnd from the
// beam centre: aperture_response() of beam_model.cpp, with J_{n + 1}(k) / k from the table.
[[gnu::always_inline]] inline void aperture_response(const RadialTable& table,
                                                     const AntennaGroup& group, const Vec& x,
                                                     const Vec& y, const Vec& k, Vec (&jones)[8]) {
    constexpr i64 kOrders = RadialTable::kOrders, kPowers = RadialTable::kPowers;
    const double(*row[kLanes])[kOrders];
    Vec t[kLanes];  // that of a source in all lanes
#pragma GCC unroll 4
    for (i64 lane = 0; lane < kLanes; ++lane) {
        const double position = k[lane] * RadialTable::kIntervalsPerUnit;
        const i64 interval = static_cast<i64>(position);
        row[lane] = table.coefficient[interval];
        t[lane] = all_lanes(2.0 * (position - static_cast<double>(interval)) - 1.0);
    }
    Vec radial[kOrders];
    for (i64 n = 0; n < group.n_order; n += kLanes) {
        Vec r[kLanes];  // the orders n .. n + kLanes - 1 of a source
#pragma GCC unroll 4
        for (i64 lane = 0; lane < kLanes; ++lane) r[lane] = at(row[lane][kPowers - 1] + n);
        for (i64 power = kPowers - 2; power >= 0; --power) {
#pragma GCC unroll 4
            for (i64 lane = 0; lane < kLanes; ++lane)
                r[lane] = r[lane] * t[lane] + at(row[lane][power] + n);
        }
        transpose(r, radial + n);
    }

    const Vec zero{}, one = all_lanes(1.0);
    const Vec cos_phi = k > 0.0 ? x / k : one, sin_phi = k > 0.0 ? y / k : zero;
    Vec angular[2 * kOrders];  // cos(m phi), then sin(m phi)
    angular[0] = one;
    angular[kOrders] = zero;
    for (i64 m = 1; m < group.n_order; ++m) {
        const Vec cosine = angular[m - 1], sine = angular[kOrders + m - 1];
        angular[m] = cosine * cos_phi - sine * sin_phi;
        angular[kOrders + m] = sine * cos_phi + cosine * sin_phi;
    }

    Vec sum[8] = {};
    for (i64 i = 0; i < group.n_coefficient; ++i) {
        const Vec pattern = radial[group.radial[i]] * angular[group.angular[i]];
        const double* coefficient = group.coefficient + 8 * i;
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) sum[j] += pattern * coefficient[j];
    }
#pragma GCC unroll 8
    for (int j = 0; j < 8; ++j) jones[j] = sum[j];
}

// The Jones matrices of a beam in the frame of the antenna, zero from beam_radius on and for a
// source more than 90 degrees from the pointing (n <= 0).
[[gnu::always_inline]] inline void beam_response(const RadialTable& table,
                                                 const AntennaGroup& group, const Vec& l,
                                                 const Vec& m, const Vec& n, Vec (&jones)[8]) {
    const Vec zero{};
#pragma GCC unroll 8
    for (int j = 0; j < 8; ++j) jones[j] = zero;
    // A direction that is NaN is not among those without a response: its visibilities are NaN.
    const Mask without = (Mask)(n <= 0.0) | (Mask)(square_root(l * l + m * m) >= group.beam_radius);
    Mask left = ~without;  // the sources whose response is still to be calculated
    if (!any(left)) return;
    if (group.n_coefficient > 0) {
        const Vec x = group.k_l * l, y = group.k_m * m;
        const Vec k = square_root(x * x + y * y);
        const Mask in_table = (Mask)(k < RadialTable::kEnd);
        aperture_response(table, group, x, y, in_table ? k : zero, jones);
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) jones[j] = (Vec)((Mask)jones[j] & left & in_table);
        left &= ~in_table;
        if (!any(left)) return;
    }
    for (i64 lane = 0; lane < kLanes; ++lane) {
        if (left[lane] == 0) continue;
        double of_source[8];
        vis_fast::sample_beam(*group.beam, l[lane], m[lane], of_source);
        for (int j = 0; j < 8; ++j) jones[j][lane] = of_source[j];
    }
}

// The source s and those after it as a group of antennas sees them.
struct View {
    Vec l, m, n;      // direction cosines from the pointing, towards east and north
    Matrix rotation;  // from the polarization at the source to the receptors, F
};

[[gnu::always_inline]] inline View view_of(const Block& block, const AntennaGroup& group, i64 s) {
    const Sources& source = *block.sources;
    const SkyFrame& pointing = group.pointing;
    View view;
    view.l = dot(source.toward, s, pointing.east);
    view.m = dot(source.toward, s, pointing.north);
    view.n = dot(source.toward, s, pointing.toward);
    // The position angle of the receptors at the source: the north turns on the great circle.
    const Vec cos_turn = (dot(source.east, s, pointing.east) +
                          dot(source.north, s, pointing.north)) / (1.0 + view.n);
    const Vec sin_turn = (dot(source.east, s, pointing.north) -
                          dot(source.north, s, pointing.east)) / (1.0 + view.n);
    view.rotation =
        receptor_rotation(group.cos_receptor * cos_turn - group.sin_receptor * sin_turn,
                          group.sin_receptor * cos_turn + group.cos_receptor * sin_turn,
                          block.circular_receptors);
    return view;
}

// The beam J of a group at the offset (l, m) of the sources from the pointing, in the basis of the
// receptors.
[[gnu::always_inline]] inline Matrix beam_of(const Block& block, const AntennaGroup& group,
                                             const View& view, const Vec& l, const Vec& m) {
    Vec jones[8];
    beam_response(*block.table, group, -group.cos_parallactic * l + group.sin_parallactic * m,
                  group.sin_parallactic * l + group.cos_parallactic * m, view.n, jones);
    return {{{jones[0], jones[1]}, {jones[2], jones[3]}, {jones[4], jones[5]}, {jones[6], jones[7]}}};
}

[[gnu::always_inline]] inline Matrix where(const Mask& mask, const Matrix& k) {
    Matrix out;
#pragma GCC unroll 4
    for (int e = 0; e < 4; ++e)
        out.element[e] = {(Vec)((Mask)k.element[e].re & mask), (Vec)((Mask)k.element[e].im & mask)};
    return out;
}

// P^-1 J F of an antenna with the beam J, which takes the parallactic angle at the phase centre out of the
// data. Zero for sources behind the antenna, where the turn of the north can be infinite.
[[gnu::always_inline]] inline Matrix on_sky(const Matrix& correction, const Matrix& jones, const View& view) {
    return where(~(Mask)(view.n <= 0.0), correction * (jones * view.rotation));
}

[[gnu::always_inline]] inline Matrix correction_of(const Block& block, const AntennaGroup& group) {
    return receptor_rotation(all_lanes(group.cos_corrected), all_lanes(-group.sin_corrected),
                             block.circular_receptors);
}

// The sum over i of the selected K[p, i] S[i, j] for the source s and those after it.
[[gnu::always_inline]] inline Complex sum_as_first(const Sources& source, const FirstSum& what, const Matrix& k,
                                                   i64 s) {
    Complex sum{};
#pragma GCC unroll 2
    for (i64 i = 0; i < 2; ++i) {
        if (!what.selected[i]) continue;
        const double(*flux)[kBlock] = source.flux + 2 * (2 * i + what.j);
        sum = sum + k.element[2 * what.p + i] * Complex{at(flux[0] + s), at(flux[1] + s)};
    }
    return sum;
}

// Of a group of antennas and each source: the Jones matrix K on the sky, with mean antennas its mean over
// the channel and the integration, for the second antenna of a baseline (second[4][2][kBlock], real and
// imaginary parts), and the sums over the selected K[p, i] S[i, j] for the first one
// (first[n_first][2][kBlock]).
void jones_on_sky(const Block& block, const AntennaGroup& group, double* first, double* second) {
    const Matrix correction = correction_of(block, group);
    for (i64 s = 0; s < block.n_source; s += kLanes) {
        const View view = view_of(block, group, s);
        Matrix jones = beam_of(block, group, view, view.l, view.m);
        if (block.n_mean_antenna > 0) {
            const double* const change = block.mean_change + 8 * group.mean_antenna * kBlock + s;
#pragma GCC unroll 4
            for (int e = 0; e < 4; ++e) {
                jones.element[e].re += at(change + 2 * e * kBlock);
                jones.element[e].im += at(change + (2 * e + 1) * kBlock);
            }
        }
        const Matrix k = on_sky(correction, jones, view);
#pragma GCC unroll 4
        for (int e = 0; e < 4; ++e) {
            at(second + 2 * e * kBlock + s) = k.element[e].re;
            at(second + (2 * e + 1) * kBlock + s) = k.element[e].im;
        }
        for (i64 f = 0; f < block.n_first; ++f) {
            const Complex sum = sum_as_first(*block.sources, block.first_sum[f], k, s);
            at(first + 2 * f * kBlock + s) = sum.re;
            at(first + (2 * f + 1) * kBlock + s) = sum.im;
        }
    }
}

// The change of the K of a mean antenna from the middle to a place in the channel or in the integration, or
// the mean of these changes: for the second antenna of a baseline, and the sums over i for the first one.
struct Step {
    Matrix second;
    Complex first[kMaxFirst];
};
static_assert(sizeof(Step) <= kStepSize * sizeof(double));

// The means over a channel and an integration that the change of the beams makes, from the mean antennas, as
// ChangeOfBeams of visibility_kernel.cpp: sets the place of the sources, block.mean_change and, as Real,
// block.of_all_baselines.
template <typename Real>
void change_of_beams(const Block& block) {
    constexpr double kMeanPoint = 0.38729833462074168852;  // sqrt(0.6) / 2
    constexpr double kMeanWeight = 5.0 / 18.0;
    constexpr double kSmoothedPoint = 1.0, kSmoothedWeight = 0.25;
    const auto power_of = [](const Matrix& k) {
        return norm(k.element[0]) + norm(k.element[1]) + norm(k.element[2]) + norm(k.element[3]);
    };
    const auto times = [](double weight, const Matrix& k) {
        Matrix out;
#pragma GCC unroll 4
        for (int e = 0; e < 4; ++e) out.element[e] = {weight * k.element[e].re, weight * k.element[e].im};
        return out;
    };
    struct Place {
        int effect;     // in the channel (0) or in the integration (1)
        double point;   // from the middle, in units of its width
        double weight;  // in the mean
    } places[kMeanPlaces] = {{0, 0.0, -1.0}};  // the first one is the middle, which later has the mean
    i64 n_place = 1;
    double weight_of_middle[2] = {1.0, 1.0};  // in the mean over the channel and over the integration
    for (int effect = 0; effect < 2; ++effect) {
        const bool changes = effect == 0 ? block.relative_width != 0.0
                                         : block.pointing_motion[0] != 0.0 || block.pointing_motion[1] != 0.0;
        if (!changes) continue;
        const bool smoothed = effect == 0 && block.hanning_smoothing;
        const double point = smoothed ? kSmoothedPoint : kMeanPoint;
        const double weight = smoothed ? kSmoothedWeight : kMeanWeight;
        places[n_place++] = {effect, -point, weight};
        places[n_place++] = {effect, point, weight};
        weight_of_middle[effect] = 1.0 - 2.0 * weight;
    }
    Sources& source = *block.sources;
    const i64 n_mean = block.n_mean_antenna;
    const auto step = [&](i64 a, i64 place) -> Step& {
        return reinterpret_cast<Step*>(block.steps + a * kMeanPlaces * kStepSize)[place];
    };
    for (i64 s = 0; s < block.n_source; s += kLanes) {
        Vec power[2] = {}, moment[2] = {};
        for (i64 a = 0; a < n_mean; ++a) {
            const AntennaGroup& group = block.mean_antenna[a];
            const Matrix correction = correction_of(block, group);
            const View view = view_of(block, group, s);
            const Matrix middle = beam_of(block, group, view, view.l, view.m);
            const Vec of_middle = power_of(middle);
            Vec of_mean[2] = {weight_of_middle[0] * of_middle, weight_of_middle[1] * of_middle};
            Vec shift[2] = {}, of_all = of_middle;
            Matrix change{}, mean{};
            for (i64 p = 1; p < n_place; ++p) {
                const auto [effect, point, weight] = places[p];
                // Another frequency changes the beam as a scale of the directions.
                const double frequency = 1.0 + point * block.relative_width;
                const Vec l = effect == 0 ? frequency * view.l : view.l - point * block.pointing_motion[0];
                const Vec m = effect == 0 ? frequency * view.m : view.m - point * block.pointing_motion[1];
                const Matrix jones = beam_of(block, group, view, l, m);
                const Vec there = weight * power_of(jones);
                of_mean[effect] += there;
                shift[effect] += point * there;
                Matrix& k = step(a, p).second;
                k = on_sky(correction, jones - middle, view);
                of_all += power_of(k);
                change = change + times(weight, jones - middle);
                mean = mean + times(weight, k);
            }
            // Without the direction of a mean antenna (NaN) nothing is known about its change.
            const Mask known = (Mask)(of_all == of_all);
            step(a, 0).second = mean;
            for (i64 p = 0; p < n_place; ++p) {
                Step& at_place = step(a, p);
                at_place.second = where(known, at_place.second);
                for (i64 f = 0; f < block.n_first; ++f)
                    at_place.first[f] = sum_as_first(source, block.first_sum[f], at_place.second, s);
            }
            change = where(known, change);
#pragma GCC unroll 4
            for (int e = 0; e < 4; ++e) {
                at(block.mean_change + (8 * a + 2 * e) * kBlock + s) = change.element[e].re;
                at(block.mean_change + (8 * a + 2 * e + 1) * kBlock + s) = change.element[e].im;
            }
            for (int effect = 0; effect < 2; ++effect) {
                power[effect] += block.mean_antenna_weight[a] * (Vec)((Mask)of_mean[effect] & known);
                moment[effect] += block.mean_antenna_weight[a] * (Vec)((Mask)shift[effect] & known);
            }
        }
        for (int effect = 0; effect < 2; ++effect) {
            const Mask positive = (Mask)(power[effect] > 0.0);
            at(source.place[effect] + s) = (Vec)((Mask)(moment[effect] / power[effect]) & positive);
        }
        Real* out = reinterpret_cast<Real*>(block.of_all_baselines) + s;
        for (i64 a1 = 0; a1 < n_mean; ++a1)
            for (i64 a2 = 0; a2 < n_mean; ++a2)
                for (i64 o = 0; o < block.n_polarization; ++o, out += 2 * kBlock) {
                    const Correlation& c = block.correlation[o];
                    Complex sum{};
                    for (i64 p = 0; p < n_place; ++p) {
                        const Complex(&first)[kMaxFirst] = step(a1, p).first;
                        const Complex* const second = step(a2, p).second.element + 2 * c.q;
                        const Complex term = times_conjugate(first[c.first[0]], second[0]) +
                                             times_conjugate(first[c.first[1]], second[1]);
                        sum = sum + Complex{places[p].weight * term.re, places[p].weight * term.im};
                    }
#pragma GCC unroll 4
                    for (i64 lane = 0; lane < kLanes; ++lane) {
                        out[lane] = static_cast<Real>(sum.re[lane]);
                        out[kBlock + lane] = static_cast<Real>(sum.im[lane]);
                    }
                }
    }
}

// The cosine and sine of the phase of each source at a point of the uv plane (m).
void phases(const Block& block, const double* uvw, double* __restrict cosine,
            double* __restrict sine) {
    const double u = uvw[0], v = uvw[1], w = uvw[2], scale = block.scale;
    const double* const l = block.sources->offset[0];
    const double* const m = block.sources->offset[1];
    const double* const n_minus_1 = block.sources->offset[2];
    for (i64 s = 0; s < block.n_source; ++s)
        astroviper::cos_sin_of_turns<true>((u * l[s] + v * m[s] + w * n_minus_1[s]) * scale,
                                           cosine[s], sine[s]);
}

// The same for visibilities that are means over a channel and an integration, with the phase at the
// mean place of the source in them, and how far the phase turns over the two.
template <typename Real>
void mean_phases(const Block& block, const double* uvw, double* __restrict cosine,
                 double* __restrict sine, Real* __restrict over_channel, Real* __restrict over_time) {
    const double u = uvw[0], v = uvw[1], w = uvw[2];
    const double scale = block.scale, channel_scale = block.channel_scale;
    const double(&offset)[3][kBlock] = block.sources->offset;
    const double(&moves)[3][kBlock] = block.sources->offset_moves;
    const double(&place)[2][kBlock] = block.sources->place;
    for (i64 s = 0; s < block.n_source; ++s) {
        const double path = u * offset[0][s] + v * offset[1][s] + w * offset[2][s];
        const double change = u * moves[0][s] + v * moves[1][s] + w * moves[2][s];
        const double channel_turns = channel_scale * path, time_turns = change * scale;
        astroviper::cos_sin_of_turns<true>(
            path * scale + (channel_turns * place[0][s] + time_turns * place[1][s]), cosine[s], sine[s]);
        over_channel[s] = static_cast<Real>(channel_turns);
        over_time[s] = static_cast<Real>(time_turns);
    }
}

// Multiplies the fringe of each source with what the means over the channel and the integration leave of
// it, for the turns x of its phase over each: sin(pi x) / (pi x), and with kSmoothed over the channel
// cos^2(pi x), but nothing from half a turn on.
template <bool kSmoothed>
void weaken(i64 n_source, const double* __restrict over_channel, const double* __restrict over_time,
            double* __restrict cosine, double* __restrict sine) {
    const auto sinc = [](double x) {
        double cosine_of_half, sine_of_half;
        astroviper::cos_sin_of_turns<true>(0.5 * x, cosine_of_half, sine_of_half);
        const double angle = 0.5 * astroviper::kTwoPi * x;
        return angle == 0.0 ? 1.0 : sine_of_half / (angle == 0.0 ? 1.0 : angle);
    };
    const auto of_channel = [&](double x) {
        if constexpr (!kSmoothed) return sinc(x);
        double cosine_of_half, sine_of_half;
        astroviper::cos_sin_of_turns<true>(0.5 * x, cosine_of_half, sine_of_half);
        return x * x >= 0.25 ? 0.0 : cosine_of_half * cosine_of_half;
    };
    for (i64 s = 0; s < n_source; ++s) {
        const double weaker = of_channel(over_channel[s]) * sinc(over_time[s]);
        cosine[s] *= weaker;
        sine[s] *= weaker;
    }
}

// out = (cosine + i sine) in, for n_array complex arrays over the sources.
template <typename Real>
void turn(const double* __restrict cosine, const double* __restrict sine, i64 n_source,
          const double* __restrict in, i64 n_array, Real* __restrict out) {
    for (i64 i = 0; i < n_array; ++i, in += 2 * kBlock, out += 2 * kBlock) {
        for (i64 s = 0; s < n_source; ++s) {
            const double re = in[s], im = in[kBlock + s];
            out[s] = static_cast<Real>(re * cosine[s] - im * sine[s]);
            out[kBlock + s] = static_cast<Real>(re * sine[s] + im * cosine[s]);
        }
    }
}

[[gnu::always_inline]] inline double sum_of_lanes(const double* v) {
    return (v[0] + v[1]) + (v[2] + v[3]);
}
[[gnu::always_inline]] inline double sum_of_lanes(const float* v) {
    return ((v[0] + v[4]) + (v[1] + v[5])) + ((v[2] + v[6]) + (v[3] + v[7]));
}

typedef float Floats __attribute__((vector_size(32), may_alias));
typedef std::int32_t FloatMask __attribute__((vector_size(32), may_alias));

// The turns x of a phase for which a mean is calculated: |x| <= kFewTurns, |x| <= 0.5, or |x| < 2^21.
enum class Turns { few, half, any };
constexpr double kFewTurns = 0.06;

// Multiplies the factor with sin(pi x) / (pi x), to 1e-8 besides the rounding.
template <Turns kTurns>
[[gnu::always_inline]] inline void multiply_by_sinc(const Floats& x, Floats& factor) {
    if constexpr (kTurns == Turns::few) {
        const Floats z = x * x;
        factor *= 1.0f - z * (1.6449340668f - 0.8117424253f * z);
        return;
    }
    Floats r = x;
    if constexpr (kTurns == Turns::any) {
        // With the integer n nearest to x it is (-1)^n r / x times that of r = x - n. The last bit of
        // the sum tells whether n is odd.
        const Floats sum = x + 12582912.0f;  // 1.5 * 2^23
        const Floats n = sum - 12582912.0f;
        r = x - n;
        const Floats turned = (Floats)((FloatMask)(factor * (r / x)) ^ ((FloatMask)sum << 31));
        factor = n == 0.0f ? factor : turned;
    }
    const Floats z = r * r;
    factor *= 1.0f + z * (-1.6449340582f +
                          z * (0.8117417097f + z * (-0.1907498837f + z * (0.0261020660f - 0.0022474919f * z))));
}

// Multiplies the factor with cos^2(pi x), or with 0 from half a turn on, to 2e-8 besides the rounding.
template <Turns kTurns>
[[gnu::always_inline]] inline void multiply_by_smoothing(const Floats& x, Floats& factor) {
    const Floats z = x * x;
    Floats cosine;
    if constexpr (kTurns == Turns::few)
        cosine = 1.0f - z * (4.9347947804f - 4.0520333398f * z);
    else
        cosine = 1.0f + z * (-4.9348021857f +
                             z * (4.0587110137f + z * (-1.3352366262f + z * (0.2350691575f - 0.0246404700f * z))));
    factor *= cosine * cosine;
    if constexpr (kTurns == Turns::any) factor = z >= 0.25f ? Floats{} : factor;
}

// The factor of each source by which a mean makes its fringe weaker (see weaken()), for the turns of the
// phases of a baseline from those of its antennas, times `in` if there is one.
template <Turns kTurns, bool kSmoothed>
void factors_of_baseline(i64 n_source, const float* first, const float* second, const float* in, float* factor) {
    constexpr i64 kCount = sizeof(Floats) / sizeof(float);
    const Floats* const a = reinterpret_cast<const Floats*>(first);
    const Floats* const b = reinterpret_cast<const Floats*>(second);
    const Floats one = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    for (i64 i = 0; i < n_source / kCount; ++i) {
        Floats of_source = in == nullptr ? one : reinterpret_cast<const Floats*>(in)[i];
        if constexpr (kSmoothed)
            multiply_by_smoothing<kTurns>(a[i] - b[i], of_source);
        else
            multiply_by_sinc<kTurns>(a[i] - b[i], of_source);
        reinterpret_cast<Floats*>(factor)[i] = of_source;
    }
}

// The function above for phases that turn by at most `largest`.
template <bool kSmoothed>
auto factors_over(double largest) {
    if (largest <= kFewTurns) return factors_of_baseline<Turns::few, kSmoothed>;
    return largest <= 0.5 ? factors_of_baseline<Turns::half, kSmoothed> : factors_of_baseline<Turns::any, kSmoothed>;
}

// The fringe[2, kBlock] of a baseline (cosine, sine) from those of its antennas.
template <typename Real>
void fringe_of_baseline(i64 n_source, const Real* __restrict first, const Real* __restrict second,
                        Real* __restrict fringe) {
    for (i64 s = 0; s < n_source; ++s) {
        fringe[s] = first[s] * second[s] + first[kBlock + s] * second[kBlock + s];
        fringe[kBlock + s] = first[kBlock + s] * second[s] - first[s] * second[kBlock + s];
    }
}

// Adds the sums over the sources for one baseline to visibility[n_polarization][2], with a factor for
// each source if Weaker, and with BeamsChange the visibilities of_all[n_polarization][2][kBlock] times
// the fringe[2][kBlock] of each source.
template <bool Weaker, bool BeamsChange, typename Real>
void add_baseline(const Block& block, const Real* first, const Real* second, const Real* factor, const Real* of_all,
                  const Real* fringe, double* visibility) {
    typedef Real Lanes __attribute__((vector_size(32), may_alias));
    constexpr i64 kCount = sizeof(Lanes) / sizeof(Real);
    constexpr i64 kIm = kBlock / kCount;  // from a real part to the imaginary part
    const i64 n = block.n_source / kCount;
    const Lanes* const g = reinterpret_cast<const Lanes*>(factor);
    const Lanes* const e = reinterpret_cast<const Lanes*>(fringe);
    for (i64 o = 0; o < block.n_polarization; ++o) {
        const Correlation& c = block.correlation[o];
        const Lanes* const a = reinterpret_cast<const Lanes*>(first + 2 * c.first[0] * kBlock);
        const Lanes* const b = reinterpret_cast<const Lanes*>(first + 2 * c.first[1] * kBlock);
        const Lanes* const k0 = reinterpret_cast<const Lanes*>(second + 4 * c.q * kBlock);
        const Lanes* const k1 = k0 + 2 * kIm;
        const Lanes* const all = BeamsChange ? reinterpret_cast<const Lanes*>(of_all + 2 * o * kBlock) : nullptr;
        Lanes re{}, im{};
        for (i64 i = 0; i < n; ++i) {  // a conj(k0) + b conj(k1)
            Lanes real = (a[i] * k0[i] + a[kIm + i] * k0[kIm + i]) +
                         (b[i] * k1[i] + b[kIm + i] * k1[kIm + i]);
            Lanes imaginary = (a[kIm + i] * k0[i] - a[i] * k0[kIm + i]) +
                              (b[kIm + i] * k1[i] - b[i] * k1[kIm + i]);
            if constexpr (BeamsChange) {
                real += all[i] * e[i] - all[kIm + i] * e[kIm + i];
                imaginary += all[i] * e[kIm + i] + all[kIm + i] * e[i];
            }
            if constexpr (Weaker) {
                re += g[i] * real;
                im += g[i] * imaginary;
            } else {
                re += real;
                im += imaginary;
            }
        }
        visibility[2 * o] += sum_of_lanes(reinterpret_cast<const Real*>(&re));
        visibility[2 * o + 1] += sum_of_lanes(reinterpret_cast<const Real*>(&im));
    }
}

template <typename Real>
void add_block(const Block& block, double* visibility) {
    const bool beams_change = block.n_mean_antenna > 0;
    if (beams_change) change_of_beams<Real>(block);
    const i64 n_source = block.n_source, n_first = block.n_first;
    const i64 first_size = 2 * n_first * kBlock, second_size = 8 * kBlock, turns_size = 4 * kBlock;  // of an antenna
    const bool of_antennas = block.antenna_uvw != nullptr;
    Real* const all_first = reinterpret_cast<Real*>(block.first);
    Real* const all_second = reinterpret_cast<Real*>(block.second);
    alignas(64) double first[2 * kMaxFirst * kBlock], second[8 * kBlock];
    alignas(64) double cosine[kBlock], sine[kBlock];
    for (i64 g = 0; g < block.n_group; ++g) {
        const AntennaGroup& group = block.group[g];
        if (of_antennas) {
            jones_on_sky(block, group, first, second);
            for (i64 i = 0; i < group.n_antenna; ++i) {
                const i64 a = group.antenna[i];
                if (block.are_means) {
                    float* const turns = block.turns + a * turns_size;
                    mean_phases(block, block.antenna_uvw + 3 * a, cosine, sine, turns, turns + kBlock);
                    for (i64 s = 0; s < n_source; ++s) turns[2 * kBlock + s] = static_cast<float>(cosine[s]);
                    for (i64 s = 0; s < n_source; ++s) turns[3 * kBlock + s] = static_cast<float>(sine[s]);
                } else {
                    phases(block, block.antenna_uvw + 3 * a, cosine, sine);
                }
                turn(cosine, sine, n_source, first, n_first, all_first + a * first_size);
                turn(cosine, sine, n_source, second, 4, all_second + a * second_size);
            }
        } else {
            jones_on_sky(block, group, block.first + g * first_size, second);
            for (i64 i = 0; i < second_size; ++i)
                all_second[g * second_size + i] = static_cast<Real>(second[i]);
        }
    }
    alignas(64) Real turned[2 * kMaxFirst * kBlock], factor[kBlock], fringe[2 * kBlock];
    alignas(64) double over_channel[kBlock], over_time[kBlock];
    const auto factors_over_channel = block.hanning_smoothing ? factors_over<true>(block.largest_over_channel)
                                                              : factors_over<false>(block.largest_over_channel);
    const auto factors_over_time = factors_over<false>(block.largest_over_time);
    for (i64 b = 0; b < block.n_baseline; ++b, visibility += 2 * block.n_polarization) {
        const i64 a1 = block.antenna1[b], a2 = block.antenna2[b];
        const Real* of_all = nullptr;
        if (beams_change)
            of_all = reinterpret_cast<const Real*>(block.of_all_baselines) +
                     (block.mean_antenna_map[a1] * block.n_mean_antenna + block.mean_antenna_map[a2]) *
                         block.n_polarization * 2 * kBlock;
        if (of_antennas) {
            const Real* const first_of_1 = all_first + a1 * first_size;
            const Real* const second_of_2 = all_second + a2 * second_size;
            if constexpr (sizeof(Real) == sizeof(float)) {  // the phases of antennas are for single precision
                if (block.are_means) {
                    const float* const turns_of_1 = block.turns + a1 * turns_size;
                    const float* const turns_of_2 = block.turns + a2 * turns_size;
                    float* const over_channel = block.channel_factor + b * kBlock;
                    if (block.first_channel)
                        factors_over_channel(n_source, turns_of_1, turns_of_2, nullptr, over_channel);
                    factors_over_time(n_source, turns_of_1 + kBlock, turns_of_2 + kBlock, over_channel, factor);
                    if (beams_change) {
                        fringe_of_baseline(n_source, turns_of_1 + 2 * kBlock, turns_of_2 + 2 * kBlock, fringe);
                        add_baseline<true, true>(block, first_of_1, second_of_2, factor, of_all, fringe, visibility);
                    } else {
                        add_baseline<true, false>(block, first_of_1, second_of_2, factor, of_all, fringe, visibility);
                    }
                    continue;
                }
            }
            add_baseline<false, false>(block, first_of_1, second_of_2, factor, of_all, fringe, visibility);
        } else {
            if (block.are_means) {
                mean_phases(block, block.uvw + 3 * b, cosine, sine, over_channel, over_time);
                const auto weaken_fringe = block.hanning_smoothing ? weaken<true> : weaken<false>;
                weaken_fringe(n_source, over_channel, over_time, cosine, sine);
            } else {
                phases(block, block.uvw + 3 * b, cosine, sine);
            }
            turn(cosine, sine, n_source, block.first + block.group_of_antenna[a1] * first_size,
                 n_first, turned);
            const Real* const second_of_2 = all_second + block.group_of_antenna[a2] * second_size;
            if (beams_change) {
                for (i64 s = 0; s < n_source; ++s) fringe[s] = static_cast<Real>(cosine[s]);
                for (i64 s = 0; s < n_source; ++s) fringe[kBlock + s] = static_cast<Real>(sine[s]);
                add_baseline<false, true>(block, turned, second_of_2, factor, of_all, fringe, visibility);
            } else {
                add_baseline<false, false>(block, turned, second_of_2, factor, of_all, fringe, visibility);
            }
        }
    }
}
