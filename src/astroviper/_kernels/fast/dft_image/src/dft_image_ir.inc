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
// sampling, added to each chain's sums in sample order, the sums in
// registers within the block and in memory between blocks.
template <int Components, bool ComplexImage>
[[gnu::always_inline]] inline void stage_a(const IrUnit& t, const double* values, i64 count,
                                           const double* stage, double* sums_re,
                                           double* sums_im, i64 chain_stride, bool start) {
    const i64 sample_stride = t.n_pol * Components;
    for (i64 h = 0; h < t.chains; ++h) {
        const double* value = values + Components * t.chain_pol[h];
        Vec acc_re = start ? splat(0.0) : load(sums_re + h * chain_stride);
        Vec acc_im = ComplexImage && !start ? load(sums_im + h * chain_stride) : splat(0.0);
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
        store(sums_re + h * chain_stride, acc_re);
        if constexpr (ComplexImage) store(sums_im + h * chain_stride, acc_im);
    }
}

// The separable phasors of a block (FD 3.2.4 items 2-3), for the samples
// whose t.phasors entry is set: the rows' fl(u l) and its cos_sin_of_turns,
// 4 samples at a time (the vector function, whose lanes are the scalar
// function's values; a group is evaluated when one of its samples needs it,
// lanes past the block's last sample compute on u = 0 and are never read),
// and the columns' fl(v m) and its cos_sin_of_turns as panels
// [vector][sample][4 lanes]. fl(u l) and fl(v m) are stored for every sample
// (path 2 adds them). A vector of fewer than 4 columns (a tile's last, its
// padded lanes holding the tile's last column) takes each of its columns 4
// samples at a time, as the rows do, and gives its padded lanes the last
// column's values: the operands of the padded m, so the same bits.
[[gnu::always_inline]] inline void padded_column_phasors(const IrUnit& t, i64 q,
                                                         const double* v_block,
                                                         const bool* needed, i64 count,
                                                         double* turns, double* cos_column,
                                                         double* sin_column) {
    const int last = t.vector_last_lane[q];
    const i64 groups = (count + 3) / 4;
    for (i64 g = 0; g < groups; ++g) {
        alignas(32) double turns_of[4][4], cos_of[4][4], sin_of[4][4];
        for (int column = 0; column <= last; ++column) {
            const Vec vm = load(v_block + 4 * g) * splat(t.m[4 * q + column]);
            store(turns_of[column], vm);
            if (needed[g]) {
                Vec c, s;
                cos_sin_lanes(vm, c, s);
                store(cos_of[column], c);
                store(sin_of[column], s);
            }
        }
        for (i64 k = 4 * g; k < count && k < 4 * g + 4; ++k) {
            alignas(32) double turns_k[4], cos_k[4], sin_k[4];
            for (int lane = 0; lane < 4; ++lane) {
                const int column = lane < last ? lane : last;
                turns_k[lane] = turns_of[column][k - 4 * g];
                cos_k[lane] = cos_of[column][k - 4 * g];
                sin_k[lane] = sin_of[column][k - 4 * g];
            }
            store(turns + 4 * k, load(turns_k));
            if (needed[g]) {
                store(cos_column + 4 * k, load(cos_k));
                store(sin_column + 4 * k, load(sin_k));
            }
        }
    }
}

[[gnu::always_inline]] inline void block_phasors(const IrUnit& t, const double* u,
                                                 const double* v, i64 count) {
    alignas(32) double u_block[kMaxBlock], v_block[kMaxBlock];
    bool needed[kMaxBlock / 4];
    const i64 groups = (count + 3) / 4;
    for (i64 g = 0; g < groups; ++g) {
        bool any = false;
        for (i64 k = 4 * g; k < 4 * g + 4; ++k) {
            u_block[k] = k < count ? u[k] : 0.0;
            v_block[k] = k < count ? v[k] : 0.0;
            any = any || (k < count && t.phasors[k]);
        }
        needed[g] = any;
    }
    for (i64 r = 0; r < t.rows; ++r) {
        const Vec l = splat(t.l[r]);
        double* turns = t.row_turns + r * kMaxBlock;
        double* cos_row = t.row_cos + r * kMaxBlock;
        double* sin_row = t.row_sin + r * kMaxBlock;
        for (i64 g = 0; g < groups; ++g) {
            const Vec ul = load(u_block + 4 * g) * l;
            store(turns + 4 * g, ul);
            if (needed[g]) {
                Vec c, s;
                cos_sin_lanes(ul, c, s);
                store(cos_row + 4 * g, c);
                store(sin_row + 4 * g, s);
            }
        }
    }
    for (i64 q = 0; q < t.vectors; ++q) {
        double* turns = t.column_turns + q * kMaxBlock * 4;
        double* cos_column = t.column_cos + q * kMaxBlock * 4;
        double* sin_column = t.column_sin + q * kMaxBlock * 4;
        if (t.vector_last_lane[q] < 3) {
            padded_column_phasors(t, q, v_block, needed, count, turns, cos_column, sin_column);
            continue;
        }
        const Vec m = load(t.m + 4 * q);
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
}

// ------------------------------------------------- the fused path-0 kernel
// (FD 3.2.4 item 4) of a block whose samples all have w == 0, so that every
// term of the unit is on the reference's path 0: per pixel vector and sample
// the separable product c = ca cv - sa sv, s = ca sv + sa cv (stage P's path
// 0), and per chain stage A's term added to its sums, without the stage
// buffer. A register block of RB rows by VB vectors keeps its chains' sums in
// registers over the block's samples (in memory between blocks); each sum
// gets the same terms in the same order as in stage P and stage A.

// RB x VB per chain group (FD's table, 8 vectors of sums each): a complex
// image 1 x 1 for 4 chains, 1 x 2 for 2, 2 x 2 for 1; a real image or the
// uv sampling 1 x 2 for 4 chains, 2 x 2 for 2, 4 x 2 for 1.
constexpr int register_rows(bool complex_image, int chains) {
    return complex_image ? (chains == 1 ? 2 : 1) : (chains == 4 ? 1 : chains == 2 ? 2 : 4);
}

constexpr int register_vectors(bool complex_image, int chains) {
    return complex_image && chains == 4 ? 1 : 2;
}

// One register block: rows r0 .. r0 + RB - 1 and vectors q0 .. q0 + VB - 1
// of the unit, chains h0 .. h0 + C - 1.
template <int Components, bool ComplexImage, int C, int RB, int VB>
[[gnu::always_inline]] inline void fused_tile(const IrUnit& t, const double* values, i64 count,
                                              i64 r0, i64 q0, i64 h0, i64 stride,
                                              i64 chain_stride, bool start) {
    constexpr int CI = ComplexImage ? C : 1;
    const i64 sample_stride = t.n_pol * Components;
    const double* value[C];
#pragma GCC unroll 4
    for (int h = 0; h < C; ++h) value[h] = values + Components * t.chain_pol[h0 + h];
    Vec acc_re[C][RB][VB];
    Vec acc_im[CI][RB][VB];
#pragma GCC unroll 4
    for (int h = 0; h < C; ++h) {
#pragma GCC unroll 4
        for (int i = 0; i < RB; ++i) {
#pragma GCC unroll 4
            for (int j = 0; j < VB; ++j) {
                const i64 at = (h0 + h) * chain_stride + (r0 + i) * stride + 4 * (q0 + j);
                acc_re[h][i][j] = start ? splat(0.0) : load(t.acc_re + at);
                if constexpr (ComplexImage) {
                    acc_im[h][i][j] = start ? splat(0.0) : load(t.acc_im + at);
                }
            }
        }
    }
    const double* cos_row = t.row_cos + r0 * kMaxBlock;
    const double* sin_row = t.row_sin + r0 * kMaxBlock;
    const double* cos_column = t.column_cos + q0 * kMaxBlock * 4;
    const double* sin_column = t.column_sin + q0 * kMaxBlock * 4;
    // A sample's values are broadcast once per sample where the register block
    // has several tiles to share them, else where they are used (fewer
    // registers live).
    constexpr bool kShared = RB * VB > 1;
    for (i64 k = 0; k < count; ++k) {
        Vec re[C], im[C];
        if constexpr (kShared) {
#pragma GCC unroll 4
            for (int h = 0; h < C; ++h) {
                re[h] = splat(value[h][k * sample_stride]);
                if constexpr (Components == 2) im[h] = splat(value[h][k * sample_stride + 1]);
            }
        }
        Vec cv[VB], sv[VB];
#pragma GCC unroll 4
        for (int j = 0; j < VB; ++j) {
            cv[j] = load(cos_column + j * kMaxBlock * 4 + 4 * k);
            sv[j] = load(sin_column + j * kMaxBlock * 4 + 4 * k);
        }
#pragma GCC unroll 4
        for (int i = 0; i < RB; ++i) {
            const Vec ca = splat(cos_row[i * kMaxBlock + k]), sa = splat(sin_row[i * kMaxBlock + k]);
#pragma GCC unroll 4
            for (int j = 0; j < VB; ++j) {
                const Vec c = ca * cv[j] - sa * sv[j];
                const Vec s = ca * sv[j] + sa * cv[j];
#pragma GCC unroll 4
                for (int h = 0; h < C; ++h) {
                    if constexpr (!kShared) {
                        re[h] = splat(value[h][k * sample_stride]);
                        if constexpr (Components == 2) {
                            im[h] = splat(value[h][k * sample_stride + 1]);
                        }
                    }
                    if constexpr (Components == 2) {
                        acc_re[h][i][j] = acc_re[h][i][j] + (re[h] * c + im[h] * s);
                        if constexpr (ComplexImage) {
                            acc_im[h][i][j] = acc_im[h][i][j] + (im[h] * c - re[h] * s);
                        }
                    } else {
                        acc_re[h][i][j] = acc_re[h][i][j] + re[h] * c;
                    }
                }
            }
        }
    }
#pragma GCC unroll 4
    for (int h = 0; h < C; ++h) {
#pragma GCC unroll 4
        for (int i = 0; i < RB; ++i) {
#pragma GCC unroll 4
            for (int j = 0; j < VB; ++j) {
                const i64 at = (h0 + h) * chain_stride + (r0 + i) * stride + 4 * (q0 + j);
                store(t.acc_re + at, acc_re[h][i][j]);
                if constexpr (ComplexImage) store(t.acc_im + at, acc_im[h][i][j]);
            }
        }
    }
}

// The register blocks of rows r0 .. r0 + RB - 1 along the unit's vectors,
// the vector remainder one vector at a time.
template <int Components, bool ComplexImage, int C, int RB, int VB>
[[gnu::always_inline]] inline void fused_row_block(const IrUnit& t, const double* values,
                                                   i64 count, i64 r0, i64 h0, i64 stride,
                                                   i64 chain_stride, bool start) {
    i64 q = 0;
    for (; q + VB <= t.vectors; q += VB) {
        fused_tile<Components, ComplexImage, C, RB, VB>(t, values, count, r0, q, h0, stride,
                                                        chain_stride, start);
    }
    if constexpr (VB > 1) {
        for (; q < t.vectors; ++q) {
            fused_tile<Components, ComplexImage, C, RB, 1>(t, values, count, r0, q, h0, stride,
                                                           chain_stride, start);
        }
    }
}

// Chains h0 .. h0 + C - 1 over the unit's rows in register blocks of RB rows,
// the row remainder by blocks of 2 rows, then of 1.
template <int Components, bool ComplexImage, int C>
void fused_chains(const IrUnit& t, const double* values, i64 count, i64 h0, i64 stride,
                  i64 chain_stride, bool start) {
    constexpr int RB = register_rows(ComplexImage, C);
    constexpr int VB = register_vectors(ComplexImage, C);
    i64 r = 0;
    for (; r + RB <= t.rows; r += RB) {
        fused_row_block<Components, ComplexImage, C, RB, VB>(t, values, count, r, h0, stride,
                                                             chain_stride, start);
    }
    if constexpr (RB > 2) {
        if (r + 2 <= t.rows) {
            fused_row_block<Components, ComplexImage, C, 2, VB>(t, values, count, r, h0, stride,
                                                                chain_stride, start);
            r += 2;
        }
    }
    if constexpr (RB > 1) {
        for (; r < t.rows; ++r) {
            fused_row_block<Components, ComplexImage, C, 1, VB>(t, values, count, r, h0, stride,
                                                                chain_stride, start);
        }
    }
}

// The fused kernel of a block: the chains in groups of 4, then 2, then 1
// (3 chains = 2 + 1, 6 = 4 + 2; each chain's sums are its own, so the
// grouping changes no bit).
template <int Components, bool ComplexImage>
void fused_block(const IrUnit& t, const double* values, i64 count, bool start) {
    const i64 stride = 4 * t.vectors;       // doubles per row of a chain's sums
    const i64 chain_stride = t.rows * stride;  // doubles per chain's sums
    i64 h = 0;
    for (; h + 4 <= t.chains; h += 4) {
        fused_chains<Components, ComplexImage, 4>(t, values, count, h, stride, chain_stride, start);
    }
    if (h + 2 <= t.chains) {
        fused_chains<Components, ComplexImage, 2>(t, values, count, h, stride, chain_stride, start);
        h += 2;
    }
    if (h < t.chains) {
        fused_chains<Components, ComplexImage, 1>(t, values, count, h, stride, chain_stride, start);
    }
}

// One block of samples of a unit (FD 3.2.4), mode P. A block whose samples
// all have w == 0 takes the fused kernel. Otherwise: per sample its w
// evaluation on each reference tile of the unit as the reference chooses it
// (w == 0: the separable product; the small-angle tiles: the separable
// product rotated by cos_sin_of_turns(fl(w (n - 1))), the function whose
// Taylor polynomial the reference evaluates there, here by its
// reduction-free core unless FullCore; else the full phase ((u l) + (v m)) +
// w (n - 1)); the row phasors and the column panels of the block; then per
// pixel vector stage P, its (cos, sin) per sample in sample order, and stage
// A. A plane without chains (every polarization stored as +-0) adds nothing.
template <int Components, bool ComplexImage, bool FullCore>
void ir_block_typed(const IrUnit& t, i64 first, i64 count) {
    if (t.chains == 0) return;  // every sum stays +0
    const bool start = first == 0;  // the unit's first block: every sum from +0
    const i64 row_tiles = (t.rows + 3) / 4;
    const i64 sample_paths = row_tiles * t.column_tiles;
    const double* u = t.u + first;
    const double* v = t.v + first;
    const double* w = t.w + first;
    const double* values = t.values + first * t.n_pol * Components;

    bool fused = true;
    for (i64 k = 0; k < count && fused; ++k) fused = w[k] == 0.0;
    if (fused) {
        for (i64 k = 0; k < count; ++k) t.phasors[k] = 1;
        block_phasors(t, u, v, count);
        fused_block<Components, ComplexImage>(t, values, count, start);
        return;
    }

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

    // 2-3. the row phasors and the column panels where needed
    block_phasors(t, u, v, count);

    // 4. per pixel vector: stage P into the stage buffer, then stage A
    const i64 stride = 4 * t.vectors;          // doubles per row of a chain's sums
    const i64 chain_stride = t.rows * stride;  // doubles per chain's sums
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
                                              ComplexImage ? t.acc_im + at : nullptr,
                                              chain_stride, start);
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

// ------------------------------------------------------------ the geometry
// The square root of each lane, correctly rounded (sqrt of the ISA: one
// vsqrtpd, or two sqrtpd on the x86-64 baseline; std::sqrt per lane
// elsewhere). Its argument here is 1 - r2 > 0 (the binding admits only
// direction cosines with max l^2 + max m^2 < 1), where std::sqrt has the
// same value and sets no errno.
[[gnu::always_inline]] inline Vec sqrt_lanes(Vec x) {
#if defined(__AVX__)
    return __builtin_ia32_sqrtpd256(x);
#elif defined(__SSE2__)
    typedef double Half __attribute__((vector_size(16)));
    const Half low = __builtin_ia32_sqrtpd(Half{x[0], x[1]});
    const Half high = __builtin_ia32_sqrtpd(Half{x[2], x[3]});
    return Vec{low[0], low[1], high[0], high[1]};
#else
    return Vec{std::sqrt(x[0]), std::sqrt(x[1]), std::sqrt(x[2]), std::sqrt(x[3])};
#endif
}

// direction_n of the reference (cpp:165-171) for rows x n_m pixels, 4
// columns at a time: r2 = l l + m m, n = sqrt(1 - r2), n - 1 = -r2 / (1 +
// n), the same operations in the same order in every lane (no FMA).
void direction_n_rows(const double* l, i64 rows, const double* m, i64 n_m, double* n,
                      double* n_minus_one) {
    for (i64 i = 0; i < rows; ++i) {
        const double l2 = l[i] * l[i];
        double* n_row = n + i * n_m;
        double* n_minus_one_row = n_minus_one == nullptr ? nullptr : n_minus_one + i * n_m;
        i64 j = 0;
        for (; j + 4 <= n_m; j += 4) {
            Vec mj;
            __builtin_memcpy(&mj, m + j, sizeof mj);
            const Vec r2 = splat(l2) + mj * mj;
            const Vec nj = sqrt_lanes(splat(1.0) - r2);
            __builtin_memcpy(n_row + j, &nj, sizeof nj);
            if (n_minus_one_row != nullptr) {
                const Vec nm1 = -r2 / (splat(1.0) + nj);
                __builtin_memcpy(n_minus_one_row + j, &nm1, sizeof nm1);
            }
        }
        for (; j < n_m; ++j) {
            const double r2 = l2 + m[j] * m[j];
            n_row[j] = std::sqrt(1.0 - r2);
            if (n_minus_one_row != nullptr) n_minus_one_row[j] = -r2 / (1.0 + n_row[j]);
        }
    }
}
