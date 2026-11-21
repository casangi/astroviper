// The routines of engine IR shared by every ISA build (dft_image_fast.hpp).
// Included inside an anonymous namespace by dft_image_generic.cpp and
// dft_image_avx2.cpp, after <cmath>, dft_image_fast.hpp and the path S code of
// the fast dft module (fast/dft/src/dft_s_kernels.inc: the reference's
// constants, round_to_integer and cos_sin_of_turns, verbatim and text-tested
// there). Plain functions and internal templates on raw pointers only (no
// code from a header is instantiated, so the AVX2 unit defines no weak
// symbol).
//
// A vector is a GCC vector of 4 doubles: one ymm register in the AVX2 unit,
// two xmm in the generic one. Every lane of a vector operation is the
// correctly rounded scalar result (no FMA: -ffp-contract=off, and -mavx2 does
// not enable it), so a lane computes what the scalar code computes.

using dft_image_fast::Core;
using dft_image_fast::i64;
using dft_image_fast::IrUnit;
using dft_image_fast::kMaxBlock;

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

// The Cephes trees of cos_sin_of_turns (cpp:66-81) at x = 2 pi (reduced
// turns), node by node: sin x = x + (x z) P_s(z), cos x = (1 - z / 2) +
// (z z) P_c(z), z = x x.
[[gnu::always_inline]] inline void cos_sin_of_x(Vec x, Vec& cos_x, Vec& sin_x) {
    const Vec z = x * x;
    sin_x = x + (x * z) * (((((splat(kSin0) * z + splat(kSin1)) * z + splat(kSin2)) * z +
                             splat(kSin3)) * z + splat(kSin4)) * z + splat(kSin5));
    cos_x = (splat(1.0) - splat(0.5) * z) +
            (z * z) * (((((splat(kCos0) * z + splat(kCos1)) * z + splat(kCos2)) * z +
                         splat(kCos3)) * z + splat(kCos4)) * z + splat(kCos5));
}

// cos_sin_of_turns of each lane, node by node: the same operations on the
// same operands in the same order, so each lane is the scalar function's
// value, bit for bit.
[[gnu::always_inline]] inline void cos_sin_lanes(Vec turns, Vec& cos_value, Vec& sin_value) {
    const Vec reduced = turns - round_lanes(turns);
    const Vec quarter = round_lanes(splat(4.0) * reduced);
    const Vec x = splat(kTwoPi) * (reduced - splat(0.25) * quarter);
    Vec cos_x, sin_x;
    cos_sin_of_x(x, cos_x, sin_x);
    const Vec abs_quarter = abs_lanes(quarter);
    const Vec cos_quarter = splat(1.0) - abs_quarter;
    const Vec sin_quarter = quarter * (splat(2.0) - abs_quarter);
    cos_value = cos_quarter * cos_x - sin_quarter * sin_x;
    sin_value = sin_quarter * cos_x + cos_quarter * sin_x;
}

// The reduction-free core of cos_sin_of_turns: cos_sin_lanes's value, bit for
// bit, for every |t| < 1/8. There t - round(t) = t - (+0) = t and round(4 t) =
// +0, so x = fl(2 pi t), and the quarter rotation computes 1 cos x - (+0
// sin x) = cos x (cos x is near 1) and (+0 cos x) + 1 sin x = sin x (sin x is
// never -0: for t = -0 it is -0 + (-0 +0) P_s(0) = -0 + +0 = +0, P_s(0) =
// kSin5 < 0). Engine IR's w term on the reference's small-angle tiles, where
// |fl(w (n - 1))| <= 2^-7 (1 + 3 eps) / (2 pi) < 1/8.
[[gnu::always_inline]] inline void core_lanes(Vec turns, Vec& cos_value, Vec& sin_value) {
    cos_sin_of_x(splat(kTwoPi) * turns, cos_value, sin_value);
}

template <bool Core>
void turns_lanes(const double* turns, i64 count, double* cos_values, double* sin_values) {
    for (i64 k = 0; k < count; k += 4) {
        alignas(32) double in[4], c[4], s[4];
        for (int lane = 0; lane < 4; ++lane) in[lane] = k + lane < count ? turns[k + lane] : 0.0;
        Vec cv, sv;
        if constexpr (Core) {
            core_lanes(load(in), cv, sv);
        } else {
            cos_sin_lanes(load(in), cv, sv);
        }
        store(c, cv);
        store(s, sv);
        for (int lane = 0; lane < 4 && k + lane < count; ++lane) {
            cos_values[k + lane] = c[lane];
            sin_values[k + lane] = s[lane];
        }
    }
}

void cos_sin_turns_lanes(const double* turns, i64 count, double* cos_values,
                         double* sin_values) {
    turns_lanes<false>(turns, count, cos_values, sin_values);
}

void core_turns_lanes(const double* turns, i64 count, double* cos_values, double* sin_values) {
    turns_lanes<true>(turns, count, cos_values, sin_values);
}

// Stage A of one pixel vector: the block's terms value * exp(-i phase) =
// (re c + im s) + i (im c - re s) (cpp:104-133), or weight c for the uv
// sampling, added to each polarization's sums in sample order, the sums in
// registers within the block and in memory between blocks.
template <int Components, bool ComplexImage>
[[gnu::always_inline]] inline void stage_a(const IrUnit& t, const double* values, i64 count,
                                           const double* stage, double* sums_re,
                                           double* sums_im, i64 pol_stride) {
    const i64 sample_stride = t.n_pol * Components;
    for (i64 p = 0; p < t.n_pol; ++p) {
        const double* value = values + Components * p;
        Vec acc_re = load(sums_re + p * pol_stride);
        Vec acc_im = ComplexImage ? load(sums_im + p * pol_stride) : splat(0.0);
        for (i64 k = 0; k < count; ++k) {
            const Vec c = load(stage + 8 * k), s = load(stage + 8 * k + 4);
            const Vec re = splat(value[k * sample_stride]);
            if constexpr (Components == 2) {
                const Vec im = splat(value[k * sample_stride + 1]);
                acc_re = acc_re + (re * c + im * s);
                if constexpr (ComplexImage) acc_im = acc_im + (im * c - re * s);
            } else {
                acc_re = acc_re + re * c;
            }
        }
        store(sums_re + p * pol_stride, acc_re);
        if constexpr (ComplexImage) store(sums_im + p * pol_stride, acc_im);
    }
}

// One block of samples of a unit (FD 3.2.4 items 1-3 and 5), mode P: per
// sample its w evaluation on each reference tile of the unit as the reference
// chooses it (w == 0: the separable product; the small-angle tiles: the
// separable product rotated by cos_sin_of_turns(fl(w (n - 1))), the function
// whose Taylor polynomial the reference evaluates there, here by its
// reduction-free core unless FullCore; else the full phase ((u l) + (v m)) +
// w (n - 1)); the row phasors and the column panels of the block; then per
// pixel vector stage P, its (cos, sin) per sample in sample order, and stage
// A.
template <int Components, bool ComplexImage, bool FullCore>
void ir_block_typed(const IrUnit& t, i64 first, i64 count) {
    const i64 row_tiles = (t.rows + 3) / 4;
    const i64 sample_paths = row_tiles * t.column_tiles;
    const double* u = t.u + first;
    const double* v = t.v + first;
    const double* w = t.w + first;
    const double* values = t.values + first * t.n_pol * Components;

    // 1. the w evaluation per (sample, row tile, column tile), as the reference
    // tests it on the whole tile (cpp:378-382)
    for (i64 k = 0; k < count; ++k) {
        const double two_pi_w = kTwoPi * w[k];
        unsigned char* path = t.paths + k * sample_paths;
        bool separable = false;
        for (i64 q = 0; q < row_tiles; ++q) {
            const double* maxima = t.tile_max + q * t.tile_max_stride;
            for (i64 c = 0; c < t.column_tiles; ++c) {
                const unsigned char p = w[k] == 0.0                                        ? 0
                                        : std::abs(two_pi_w) * maxima[c] <= kSmallAngleTile ? 1
                                                                                            : 2;
                path[q * t.column_tiles + c] = p;
                separable = separable || p != 2;
            }
        }
        t.phasors[k] = separable;
    }

    // 2. the rows: fl(u l) and, for a sample on the separable product in some
    // tile, cos_sin_of_turns of it (the scalar function)
    for (i64 r = 0; r < t.rows; ++r) {
        const double l = t.l[r];
        double* turns = t.row_turns + r * kMaxBlock;
        double* cos_row = t.row_cos + r * kMaxBlock;
        double* sin_row = t.row_sin + r * kMaxBlock;
        for (i64 k = 0; k < count; ++k) {
            turns[k] = u[k] * l;
            if (t.phasors[k]) cos_sin_of_turns(turns[k], cos_row[k], sin_row[k]);
        }
    }

    // 3. the columns: fl(v m) and its cos_sin_of_turns where needed, as panels
    // [vector][sample][4 lanes]
    for (i64 q = 0; q < t.vectors; ++q) {
        const Vec m = load(t.m + 4 * q);
        double* turns = t.column_turns + q * kMaxBlock * 4;
        double* cos_column = t.column_cos + q * kMaxBlock * 4;
        double* sin_column = t.column_sin + q * kMaxBlock * 4;
        for (i64 k = 0; k < count; ++k) {
            const Vec vm = splat(v[k]) * m;
            store(turns + 4 * k, vm);
            if (t.phasors[k]) {
                Vec c, s;
                cos_sin_lanes(vm, c, s);
                store(cos_column + 4 * k, c);
                store(sin_column + 4 * k, s);
            }
        }
    }

    // 4. per pixel vector: stage P into the stage buffer, then stage A
    const i64 stride = 4 * t.vectors;         // doubles per row of a polarization's sums
    const i64 pol_stride = t.rows * stride;  // doubles per polarization's sums
    for (i64 r = 0; r < t.rows; ++r) {
        const unsigned char* row_paths = t.paths + (r / 4) * t.column_tiles;
        const double* nm1_row = t.nm1 + r * t.nm1_stride;
        const double* row_turns = t.row_turns + r * kMaxBlock;
        const double* cos_row = t.row_cos + r * kMaxBlock;
        const double* sin_row = t.row_sin + r * kMaxBlock;
        for (i64 q = 0; q < t.vectors; ++q) {
            const unsigned char* paths = row_paths + t.vector_tile[q];
            const Vec nm1 = load(nm1_row + 4 * q);
            const double* column_turns = t.column_turns + q * kMaxBlock * 4;
            const double* cos_column = t.column_cos + q * kMaxBlock * 4;
            const double* sin_column = t.column_sin + q * kMaxBlock * 4;
            for (i64 k = 0; k < count; ++k) {
                const unsigned char path = paths[k * sample_paths];
                Vec c, s;
                if (path == 2) {
                    const Vec phase = (splat(row_turns[k]) + load(column_turns + 4 * k)) +
                                      splat(w[k]) * nm1;
                    cos_sin_lanes(phase, c, s);
                } else {
                    // exp(2 pi i (u l + v m))
                    const Vec ca = splat(cos_row[k]), sa = splat(sin_row[k]);
                    const Vec cv = load(cos_column + 4 * k), sv = load(sin_column + 4 * k);
                    c = ca * cv - sa * sv;
                    s = ca * sv + sa * cv;
                    if (path == 1) {
                        // times exp(2 pi i w (n - 1)), of the w term's turns
                        Vec cw, sw;
                        if constexpr (FullCore) {
                            cos_sin_lanes(splat(w[k]) * nm1, cw, sw);
                        } else {
                            core_lanes(splat(w[k]) * nm1, cw, sw);
                        }
                        const Vec c0 = c, s0 = s;
                        c = c0 * cw - s0 * sw;
                        s = c0 * sw + s0 * cw;
                    }
                }
                store(t.stage + 8 * k, c);
                store(t.stage + 8 * k + 4, s);
            }
            const i64 at = r * stride + 4 * q;
            stage_a<Components, ComplexImage>(t, values, count, t.stage, t.acc_re + at,
                                              ComplexImage ? t.acc_im + at : nullptr, pol_stride);
        }
    }
}

template <bool FullCore>
void ir_block_core(const IrUnit& t, i64 first, i64 count) {
    if (t.components == 1) {
        ir_block_typed<1, false, FullCore>(t, first, count);
    } else if (t.complex_image) {
        ir_block_typed<2, true, FullCore>(t, first, count);
    } else {
        ir_block_typed<2, false, FullCore>(t, first, count);
    }
}

void ir_block(const IrUnit& t, i64 first, i64 count) {
    if (t.core == Core::full) {
        ir_block_core<true>(t, first, count);
    } else {
        ir_block_core<false>(t, first, count);
    }
}
