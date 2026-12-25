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

[[gnu::always_inline]] inline Complex operator*(const Complex& a, const Complex& b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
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

// Of a group of antennas and each source: the Jones matrix K on the sky, for the second antenna
// of a baseline (second[4][2][kBlock], real and imaginary parts), and the sums over the selected
// K[p, i] S[i, j] for the first one (first[n_first][2][kBlock]).
void jones_on_sky(const Block& block, const AntennaGroup& group, double* first, double* second) {
    const Sources& source = *block.sources;
    const Matrix correction = receptor_rotation(
        all_lanes(group.cos_corrected), all_lanes(-group.sin_corrected), block.circular_receptors);
    for (i64 s = 0; s < block.n_source; s += kLanes) {
        // Direction cosines towards east and north, then in the frame of the antenna.
        const SkyFrame& pointing = group.pointing;
        const Vec l = dot(source.toward, s, pointing.east);
        const Vec m = dot(source.toward, s, pointing.north);
        const Vec n = dot(source.toward, s, pointing.toward);
        Vec jones[8];
        beam_response(*block.table, group, -group.cos_parallactic * l + group.sin_parallactic * m,
                      group.sin_parallactic * l + group.cos_parallactic * m, n, jones);
        // The position angle of the receptors at the source: the north turns on the great circle.
        const Vec cos_turn = (dot(source.east, s, pointing.east) +
                              dot(source.north, s, pointing.north)) / (1.0 + n);
        const Vec sin_turn = (dot(source.east, s, pointing.north) -
                              dot(source.north, s, pointing.east)) / (1.0 + n);
        const Matrix rotation =
            receptor_rotation(group.cos_receptor * cos_turn - group.sin_receptor * sin_turn,
                              group.sin_receptor * cos_turn + group.cos_receptor * sin_turn,
                              block.circular_receptors);
        Matrix k = correction * (Matrix{{{jones[0], jones[1]},
                                         {jones[2], jones[3]},
                                         {jones[4], jones[5]},
                                         {jones[6], jones[7]}}} *
                                 rotation);
        const Mask behind = (Mask)(n <= 0.0);  // where the turn can be infinite
#pragma GCC unroll 4
        for (int e = 0; e < 4; ++e) {
            k.element[e].re = (Vec)((Mask)k.element[e].re & ~behind);
            k.element[e].im = (Vec)((Mask)k.element[e].im & ~behind);
            at(second + 2 * e * kBlock + s) = k.element[e].re;
            at(second + (2 * e + 1) * kBlock + s) = k.element[e].im;
        }
        for (i64 f = 0; f < block.n_first; ++f) {
            const FirstSum& what = block.first_sum[f];
            Complex sum{};
#pragma GCC unroll 2
            for (i64 i = 0; i < 2; ++i) {
                if (!what.selected[i]) continue;
                const double(*flux)[kBlock] = source.flux + 2 * (2 * i + what.j);
                sum = sum + k.element[2 * what.p + i] * Complex{at(flux[0] + s), at(flux[1] + s)};
            }
            at(first + 2 * f * kBlock + s) = sum.re;
            at(first + (2 * f + 1) * kBlock + s) = sum.im;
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

// Adds the sums over the sources for one baseline to visibility[n_polarization][2].
template <typename Real>
void add_baseline(const Block& block, const Real* first, const Real* second, double* visibility) {
    typedef Real Lanes __attribute__((vector_size(32), may_alias));
    constexpr i64 kCount = sizeof(Lanes) / sizeof(Real);
    constexpr i64 kIm = kBlock / kCount;  // from a real part to the imaginary part
    const i64 n = block.n_source / kCount;
    for (i64 o = 0; o < block.n_polarization; ++o) {
        const Correlation& c = block.correlation[o];
        const Lanes* const a = reinterpret_cast<const Lanes*>(first + 2 * c.first[0] * kBlock);
        const Lanes* const b = reinterpret_cast<const Lanes*>(first + 2 * c.first[1] * kBlock);
        const Lanes* const k0 = reinterpret_cast<const Lanes*>(second + 4 * c.q * kBlock);
        const Lanes* const k1 = k0 + 2 * kIm;
        Lanes re{}, im{};
        for (i64 i = 0; i < n; ++i) {  // a conj(k0) + b conj(k1)
            re += (a[i] * k0[i] + a[kIm + i] * k0[kIm + i]) +
                  (b[i] * k1[i] + b[kIm + i] * k1[kIm + i]);
            im += (a[kIm + i] * k0[i] - a[i] * k0[kIm + i]) +
                  (b[kIm + i] * k1[i] - b[i] * k1[kIm + i]);
        }
        visibility[2 * o] += sum_of_lanes(reinterpret_cast<const Real*>(&re));
        visibility[2 * o + 1] += sum_of_lanes(reinterpret_cast<const Real*>(&im));
    }
}

template <typename Real>
void add_block(const Block& block, double* visibility) {
    const i64 n_source = block.n_source, n_first = block.n_first;
    const i64 first_size = 2 * n_first * kBlock, second_size = 8 * kBlock;  // of an antenna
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
                phases(block, block.antenna_uvw + 3 * a, cosine, sine);
                turn(cosine, sine, n_source, first, n_first, all_first + a * first_size);
                turn(cosine, sine, n_source, second, 4, all_second + a * second_size);
            }
        } else {
            jones_on_sky(block, group, block.first + g * first_size, second);
            for (i64 i = 0; i < second_size; ++i)
                all_second[g * second_size + i] = static_cast<Real>(second[i]);
        }
    }
    alignas(64) Real turned[2 * kMaxFirst * kBlock];
    for (i64 b = 0; b < block.n_baseline; ++b, visibility += 2 * block.n_polarization) {
        const i64 a1 = block.antenna1[b], a2 = block.antenna2[b];
        if (of_antennas) {
            add_baseline(block, all_first + a1 * first_size, all_second + a2 * second_size,
                         visibility);
        } else {
            phases(block, block.uvw + 3 * b, cosine, sine);
            turn(cosine, sine, n_source, block.first + block.group_of_antenna[a1] * first_size,
                 n_first, turned);
            add_baseline(block, turned, all_second + block.group_of_antenna[a2] * second_size,
                         visibility);
        }
    }
}
