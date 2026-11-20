// The routines of engine IR shared by every ISA build (dft_image_fast.hpp).
// Included inside an anonymous namespace by dft_image_generic.cpp and
// dft_image_avx2.cpp, after <cmath>, dft_image_fast.hpp and the path S code of
// the fast dft module (fast/dft/src/dft_s_kernels.inc: the reference's
// constants, round_to_integer and cos_sin_of_turns, verbatim and text-tested
// there). Plain functions and internal templates only (no code from a header
// is instantiated, so the AVX2 unit defines no weak symbol).
//
// A vector is a GCC vector of 4 doubles: one ymm register in the AVX2 unit,
// two xmm in the generic one. Every lane of a vector operation is the
// correctly rounded scalar result (no FMA: -ffp-contract=off, and -mavx2 does
// not enable it), so a lane computes what the scalar code computes.

using dft_image_fast::i64;
using dft_image_fast::IrTile;

typedef double Vec __attribute__((vector_size(32)));
typedef long long Bits __attribute__((vector_size(32)));

// The bound of the reference's small-angle tiles (cpp:31-34): a term with
// w != 0 is on the reference's small-angle branch of a tile (path 1) when
// |2 pi w| max|n - 1| <= this, rounded as written; it then takes the
// separable product rotated by the w phasor, else the full phase (path 2).
constexpr double kSmallAngleTile = 0.0078125;  // 2^-7

[[gnu::always_inline]] inline Vec splat(double x) {
    return Vec{x, x, x, x};
}

[[gnu::always_inline]] inline Vec load(const double* p) {
    return *reinterpret_cast<const Vec*>(p);  // 32-byte aligned
}

[[gnu::always_inline]] inline void store(double* p, Vec v) {
    *reinterpret_cast<Vec*>(p) = v;
}

// round_to_integer of each lane.
[[gnu::always_inline]] inline Vec round_lanes(Vec x) {
    const Vec magic = splat(kRoundMagic);
    return (x + magic) - magic;
}

// |x| of each lane: its sign bit cleared, as std::abs does.
[[gnu::always_inline]] inline Vec abs_lanes(Vec x) {
    const Bits magnitude = {0x7fffffffffffffffLL, 0x7fffffffffffffffLL, 0x7fffffffffffffffLL,
                            0x7fffffffffffffffLL};
    return __builtin_bit_cast(Vec, __builtin_bit_cast(Bits, x) & magnitude);
}

// cos_sin_of_turns of each lane, node by node: the same operations on the
// same operands in the same order, so each lane is the scalar function's
// value, bit for bit.
[[gnu::always_inline]] inline void cos_sin_lanes(Vec turns, Vec& cos_value, Vec& sin_value) {
    const Vec reduced = turns - round_lanes(turns);
    const Vec quarter = round_lanes(splat(4.0) * reduced);
    const Vec x = splat(kTwoPi) * (reduced - splat(0.25) * quarter);
    const Vec z = x * x;
    const Vec sin_x =
        x + (x * z) * (((((splat(kSin0) * z + splat(kSin1)) * z + splat(kSin2)) * z +
                         splat(kSin3)) * z + splat(kSin4)) * z + splat(kSin5));
    const Vec cos_x =
        (splat(1.0) - splat(0.5) * z) +
        (z * z) * (((((splat(kCos0) * z + splat(kCos1)) * z + splat(kCos2)) * z +
                     splat(kCos3)) * z + splat(kCos4)) * z + splat(kCos5));
    const Vec abs_quarter = abs_lanes(quarter);
    const Vec cos_quarter = splat(1.0) - abs_quarter;
    const Vec sin_quarter = quarter * (splat(2.0) - abs_quarter);
    cos_value = cos_quarter * cos_x - sin_quarter * sin_x;
    sin_value = sin_quarter * cos_x + cos_quarter * sin_x;
}

void cos_sin_turns_lanes(const double* turns, i64 count, double* cos_values,
                         double* sin_values) {
    for (i64 k = 0; k < count; k += 4) {
        alignas(32) double in[4], c[4], s[4];
        for (int lane = 0; lane < 4; ++lane) in[lane] = k + lane < count ? turns[k + lane] : 0.0;
        Vec cv, sv;
        cos_sin_lanes(load(in), cv, sv);
        store(c, cv);
        store(s, sv);
        for (int lane = 0; lane < 4 && k + lane < count; ++lane) {
            cos_values[k + lane] = c[lane];
            sin_values[k + lane] = s[lane];
        }
    }
}

// One sample's term added to the sums of one pixel vector: value * exp(-i
// phase) = (re c + im s) + i (im c - re s) per polarization (cpp:104-133), or
// weight c for the uv sampling.
template <int Components, bool ComplexImage>
[[gnu::always_inline]] inline void accumulate(const double* value, i64 n_pol, Vec c, Vec s,
                                              double* acc_re, double* acc_im, i64 pol_stride) {
    for (i64 p = 0; p < n_pol; ++p) {
        const Vec re = splat(value[Components * p]);
        double* sum_re = acc_re + p * pol_stride;
        if constexpr (Components == 2) {
            const Vec im = splat(value[2 * p + 1]);
            store(sum_re, load(sum_re) + (re * c + im * s));
            if constexpr (ComplexImage) {
                double* sum_im = acc_im + p * pol_stride;
                store(sum_im, load(sum_im) + (im * c - re * s));
            }
        } else {
            store(sum_re, load(sum_re) + re * c);
        }
    }
}

// The reference's image_samples (cpp:337-441) for one tile, mode P: per
// sample in stored order, its w evaluation on the tile as the reference
// chooses it (w == 0: the separable product; the small-angle tiles: the
// separable product rotated by cos_sin_of_turns(fl(w (n - 1))), the function
// whose Taylor polynomial the reference evaluates there; else the full phase
// ((u l) + (v m)) + w (n - 1)), then the term added to every polarization's
// sums.
template <int Components, bool ComplexImage>
void ir_tile_typed(const IrTile& t) {
    const i64 stride = 4 * t.vectors;          // doubles per row of a pol's sums
    const i64 pol_stride = t.rows * stride;  // doubles per pol's sums
    for (i64 i = 0; i < t.n_pol * pol_stride; ++i) t.acc_re[i] = 0.0;
    if constexpr (ComplexImage) {
        for (i64 i = 0; i < t.n_pol * pol_stride; ++i) t.acc_im[i] = 0.0;
    }
    double cos_u[4], sin_u[4];
    for (i64 k = 0; k < t.n_samples; ++k) {
        const double u = t.u[k], v = t.v[k], w = t.w[k];
        const double two_pi_w = kTwoPi * w;
        const int w_term = w == 0.0                                         ? 0
                           : std::abs(two_pi_w) * t.tile_max <= kSmallAngleTile ? 1
                                                                                 : 2;
        if (w_term != 2) {
            for (i64 r = 0; r < t.rows; ++r) cos_sin_of_turns(u * t.l[r], cos_u[r], sin_u[r]);
            const Vec v_lanes = splat(v);
            for (i64 q = 0; q < t.vectors; ++q) {
                Vec c, s;
                cos_sin_lanes(v_lanes * load(t.m + 4 * q), c, s);
                store(t.cos_v + 4 * q, c);
                store(t.sin_v + 4 * q, s);
            }
        }
        const double* value = t.values + k * t.n_pol * Components;
        for (i64 r = 0; r < t.rows; ++r) {
            const double* nm1_row = t.nm1 + r * stride;
            double* acc_re = t.acc_re + r * stride;
            double* acc_im = ComplexImage ? t.acc_im + r * stride : nullptr;
            const Vec ca = splat(cos_u[r]), sa = splat(sin_u[r]);
            for (i64 q = 0; q < t.vectors; ++q) {
                Vec c, s;
                if (w_term != 2) {
                    // exp(2 pi i (u l + v m))
                    const Vec cv = load(t.cos_v + 4 * q), sv = load(t.sin_v + 4 * q);
                    c = ca * cv - sa * sv;
                    s = ca * sv + sa * cv;
                    if (w_term == 1) {
                        // times exp(2 pi i w (n - 1)), of the w term's turns
                        Vec cw, sw;
                        cos_sin_lanes(splat(w) * load(nm1_row + 4 * q), cw, sw);
                        const Vec c0 = c, s0 = s;
                        c = c0 * cw - s0 * sw;
                        s = c0 * sw + s0 * cw;
                    }
                } else {
                    const Vec turns = (splat(u * t.l[r]) + splat(v) * load(t.m + 4 * q)) +
                                      splat(w) * load(nm1_row + 4 * q);
                    cos_sin_lanes(turns, c, s);
                }
                accumulate<Components, ComplexImage>(value, t.n_pol, c, s, acc_re + 4 * q,
                                                     acc_im ? acc_im + 4 * q : nullptr,
                                                     pol_stride);
            }
        }
    }
}

void ir_tile(const IrTile& t) {
    if (t.components == 1) {
        ir_tile_typed<1, false>(t);
    } else if (t.complex_image) {
        ir_tile_typed<2, true>(t);
    } else {
        ir_tile_typed<2, false>(t);
    }
}
