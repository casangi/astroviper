// The routines of engine XA shared by every ISA build (dft_image_fast.hpp,
// XaUnit; dft-image-fast DESIGN 3.3). Included inside an anonymous namespace
// by dft_image_generic.cpp and dft_image_avx2.cpp, after the path S code of
// the fast dft module (fast/dft/src/dft_s_kernels.inc: kSplitter, the
// constants of cos_sin_of_turns) and dft_image_ir.inc (the vectors of 4
// doubles, splat, load, store, round_lanes, abs_lanes, cos_sin_lanes and
// core_lanes, the reference's cos_sin_of_turns node by node). Plain
// functions and internal templates on raw pointers only, as dft_image_ir.inc
// (no code from a header is instantiated, so the AVX2 unit defines no weak
// symbol); no FMA: every lane of a vector operation is the correctly rounded
// scalar result.
//
// The Z part of a unit (FD 3.3.3), per block of at most kXaBlock (K_B = 256)
// of the plane's w == 0 samples:
//   1. the block's u and v, split as path S splits them (Veltkamp);
//   2. the tables: per row class a of the band and sample k, (cos_a, sin_a)
//      = cos_sin_of_turns(reduced_turns(u_k, l_a)), and per column class b of
//      the tile, (cos_b, sin_b) = cos_sin_of_turns(reduced_turns(v_k, m_b)),
//      4 samples at a time (xa_z_block: the unit's own; or once per (plane,
//      block) for every class by xa_z_table, which the units then read);
//   3. per 8 GEMM rows, the A panel [k][8] (x cos_a, y sin_a, y cos_a,
//      x sin_a per (class, chain), or w cos_a, w sin_a for the uv
//      sampling: one rounded product each), then the 8 x 6 micro-kernel
//      against every 3 column classes (6 GEMM columns): 12 vectors of sums,
//      each from +0 over the block's samples in stored order, one rounded
//      product A B and one rounded add per sample, then added once to the C
//      tile (xa_z_gemm).
// Every element of the C tile is therefore the sequential sum from +0 of
// each block's terms, the block sums added in block order: the frozen order
// of FD 3.3.6, whatever the unit's classes, panels, tables or ISA.
//
// The N part of a unit (FD 3.3.4), per block of at most kXaBlockN (K_BN =
// 128) of the plane's w != 0 samples:
//   1. the block's u and v, split as above;
//   2. the row table as above (the unit's own);
//   3. the column table: per quad of the tile's column classes (4 lanes) and
//      sample k, (cos_b, sin_b) of the 4 classes, one vector each;
//   4. per row class a and quad: the stage, per sample t = fl(w_k (n - 1))
//      in the 4 lanes (n - 1 at the representatives (a, b)), its
//      cos_sin_of_turns (the reduction-free core, bit for bit the same, when
//      every lane has |t| <= 1/8 and the unit's core is automatic), P1 =
//      cos_a cos_b, P2 = sin_a sin_b, P3 = sin_a cos_b, P4 = cos_a sin_b;
//      then per chain the slots of XaUnit in their order, each a vector of
//      sums from +0 over the block's samples in stored order, one rounded
//      product and one rounded add per sample, then added once to C_N.
// Every slot of C_N is therefore the sequential sum from +0 of each block's
// terms, the block sums added in block order, whatever the unit, the core
// choice or the ISA.

using dft_image_fast::kXaBlock;
using dft_image_fast::kXaBlockN;
using dft_image_fast::XaUnit;

typedef double Pair __attribute__((vector_size(16)));

// Veltkamp's x = hi + lo of each lane (path S's split, dft_s_kernels.inc).
[[gnu::always_inline]] inline void split_lanes(Vec x, Vec& hi, Vec& lo) {
    const Vec t = splat(kSplitter) * x;
    hi = t - (t - x);
    lo = x - hi;
}

// Path S's reduced_turns(a, b) of each lane (dft_s_kernels.inc): a b = p + e
// exactly (Dekker's two-product from the splits), then (p - round(p)) + e,
// the turns a b reduced by a whole number, rounded once; a the sample's
// coordinate, b the direction cosine, in this order (the two cross products
// are added in the order the scalar function adds them).
[[gnu::always_inline]] inline Vec reduced_turns_lanes(Vec a, Vec a_hi, Vec a_lo, Vec b, Vec b_hi,
                                                      Vec b_lo) {
    const Vec p = a * b;
    const Vec e = (((a_hi * b_hi - p) + a_hi * b_lo) + a_lo * b_hi) + a_lo * b_lo;
    return (p - round_lanes(p)) + e;
}

// A block's coordinate of each sample (u or v, by the samples' indices) and
// its split, from out: x at out[k], hi at out[kXaBlock + k], lo at out[2
// kXaBlock + k], for k up to count rounded up to 4 (0 past count).
[[gnu::always_inline]] inline void xa_split_block(const double* coordinate, const i64* index,
                                                  i64 count, double* out) {
    const i64 padded = (count + 3) / 4 * 4;
    for (i64 k = 0; k < padded; ++k) out[k] = k < count ? coordinate[index[k]] : 0.0;
    for (i64 k = 0; k < padded; k += 4) {
        Vec hi, lo;
        split_lanes(load(out + k), hi, lo);
        store(out + kXaBlock + k, hi);
        store(out + 2 * kXaBlock + k, lo);
    }
}

// The turns of 4 samples (from k) at one direction cosine, and their phasor.
[[gnu::always_inline]] inline void xa_phasor(const double* split, i64 k, Vec b, Vec b_hi,
                                             Vec b_lo, Vec& cos_value, Vec& sin_value) {
    const Vec turns = reduced_turns_lanes(load(split + k), load(split + kXaBlock + k),
                                          load(split + 2 * kXaBlock + k), b, b_hi, b_lo);
    cos_sin_lanes(turns, cos_value, sin_value);
}

// Step 2: a table, (cos, sin) of sample k at class i's direction cosine x[i]
// at table[i stride + 2 k], for the count samples of a split block (lanes
// past count are computed on a coordinate of 0 and never read; stride holds
// 2 count rounded up to 4).
[[gnu::always_inline]] inline void xa_phasor_table(const double* split, i64 count,
                                                   const double* x, i64 n, double* table,
                                                   i64 stride) {
    const i64 padded = (count + 3) / 4 * 4;
    for (i64 i = 0; i < n; ++i) {
        const Vec b = splat(x[i]);
        Vec b_hi, b_lo;
        split_lanes(b, b_hi, b_lo);
        double* row = table + i * stride;
        for (i64 k = 0; k < padded; k += 4) {
            Vec c, s;
            xa_phasor(split, k, b, b_hi, b_lo, c, s);
            store(row + 2 * k, __builtin_shufflevector(c, s, 0, 4, 1, 5));
            store(row + 2 * k + 4, __builtin_shufflevector(c, s, 2, 6, 3, 7));
        }
    }
}

// The 8 x 6 micro-kernel: c[j ldc + r] += sum over k < count, from +0 in k
// order, of a[8 k + r] b_j(k), for 8 GEMM rows r (two vectors) and 6 GEMM
// columns j (broadcast), the columns (cos, sin) of 3 column classes, whose
// tables are b0, b1, b2 ((cos, sin) of sample k at [2 k]): 12 vectors of
// sums, one rounded product and one rounded add per sample each, then one
// add into the C tile.
[[gnu::always_inline]] inline void xa_micro(i64 count, const double* a, const double* b0,
                                            const double* b1, const double* b2, double* c,
                                            i64 ldc) {
    Vec low[6], high[6];
#pragma GCC unroll 6
    for (int j = 0; j < 6; ++j) {
        low[j] = splat(0.0);
        high[j] = splat(0.0);
    }
    for (i64 k = 0; k < count; ++k) {
        const Vec a0 = load(a + 8 * k), a1 = load(a + 8 * k + 4);
        const double b[6] = {b0[2 * k], b0[2 * k + 1], b1[2 * k],
                             b1[2 * k + 1], b2[2 * k], b2[2 * k + 1]};
#pragma GCC unroll 6
        for (int j = 0; j < 6; ++j) {
            const Vec bj = splat(b[j]);
            low[j] = low[j] + a0 * bj;
            high[j] = high[j] + a1 * bj;
        }
    }
#pragma GCC unroll 6
    for (int j = 0; j < 6; ++j) {
        store(c + j * ldc, load(c + j * ldc) + low[j]);
        store(c + j * ldc + 4, load(c + j * ldc + 4) + high[j]);
    }
}

// Step 3 for dft_image (4 parts): A panel q holds GEMM rows 8 q .. 8 q + 7,
// the 2 (class, chain) groups 2 q and 2 q + 1, each x cos_a, y sin_a, y
// cos_a, x sin_a: {x, y, y, x} times {cos_a, sin_a, cos_a, sin_a}, lane by
// lane (a group past the last is 0).
[[gnu::always_inline]] inline void xa_a_panel_image(const XaUnit& t, i64 first, i64 count,
                                                    i64 q) {
    const i64 groups = t.rows * t.chains;
    const i64 stride = t.n_pol * 2;
    for (i64 g = 0; g < 2; ++g) {
        const i64 group = 2 * q + g;
        double* lanes = t.a_panel + 4 * g;
        if (group >= groups) {
            for (i64 k = 0; k < count; ++k) store(lanes + 8 * k, splat(0.0));
            continue;
        }
        const double* trig = t.row_table + (group / t.chains) * t.row_stride;
        const double* value = t.values + 2 * t.chain_pol[group % t.chains];
        const i64* index = t.z_index + first;
        for (i64 k = 0; k < count; ++k) {
            Pair xy, cs;
            __builtin_memcpy(&xy, value + index[k] * stride, sizeof xy);
            __builtin_memcpy(&cs, trig + 2 * k, sizeof cs);
            const Vec x = __builtin_shufflevector(xy, xy, 0, 1, 1, 0);
            const Vec trig4 = __builtin_shufflevector(cs, cs, 0, 1, 0, 1);
            store(lanes + 8 * k, x * trig4);
        }
    }
}

// Step 3 for the uv sampling (2 parts): A panel q holds the 4 (class, chain)
// groups 4 q .. 4 q + 3, each w cos_a, w sin_a (a group past the last is 0).
[[gnu::always_inline]] inline void xa_a_panel_uv(const XaUnit& t, i64 first, i64 count, i64 q) {
    const i64 groups = t.rows * t.chains;
    const i64* index = t.z_index + first;
    for (i64 g = 0; g < 4; ++g) {
        const i64 group = 4 * q + g;
        double* lanes = t.a_panel + 2 * g;
        if (group >= groups) {
            for (i64 k = 0; k < count; ++k) {
                lanes[8 * k] = 0.0;
                lanes[8 * k + 1] = 0.0;
            }
            continue;
        }
        const double* trig = t.row_table + (group / t.chains) * t.row_stride;
        const double* value = t.values + t.chain_pol[group % t.chains];
        for (i64 k = 0; k < count; ++k) {
            const double weight = value[index[k] * t.n_pol];
            lanes[8 * k] = weight * trig[2 * k];
            lanes[8 * k + 1] = weight * trig[2 * k + 1];
        }
    }
}

// The GEMM of one block from the unit's tables: per A panel, the
// micro-kernel against each 3 column classes of the tile (a class past the
// tile's last reads the first's table: its sums are never read).
template <bool Image>
void xa_gemm(const XaUnit& t, i64 first, i64 count) {
    const i64 b_panels = (t.columns + 2) / 3;
    for (i64 q = 0; q < t.ldc / 8; ++q) {
        if constexpr (Image) {
            xa_a_panel_image(t, first, count, q);
        } else {
            xa_a_panel_uv(t, first, count, q);
        }
        for (i64 p = 0; p < b_panels; ++p) {
            const double* b[3];
            for (int i = 0; i < 3; ++i) {
                const i64 j = 3 * p + i;
                b[i] = t.column_table + (j < t.columns ? j : 0) * t.column_stride;
            }
            xa_micro(count, t.a_panel, b[0], b[1], b[2], t.c + 6 * p * t.ldc + 8 * q, t.ldc);
        }
    }
}

void xa_z_gemm(const XaUnit& t, i64 first, i64 count) {
    if (t.components == 2) {
        xa_gemm<true>(t, first, count);
    } else {
        xa_gemm<false>(t, first, count);
    }
}

// The unit's own tables of one block (into its row_table and column_table),
// then its GEMM.
void xa_z_block(const XaUnit& t, i64 first, i64 count) {
    xa_split_block(t.u, t.z_index + first, count, t.u_split);
    xa_split_block(t.v, t.z_index + first, count, t.v_split);
    xa_phasor_table(t.u_split, count, t.l, t.rows, t.row_table, t.row_stride);
    xa_phasor_table(t.v_split, count, t.m, t.columns, t.column_table, t.column_stride);
    xa_z_gemm(t, first, count);
}

// One table of a block for the units to share: the coordinate (u or v) of
// samples index[0 .. count - 1], split into split (3 x kXaBlock), and the
// table of n classes x[0 .. n - 1] as xa_phasor_table writes it.
void xa_z_table(const double* coordinate, const i64* index, i64 count, const double* x, i64 n,
                double* table, i64 stride, double* split) {
    xa_split_block(coordinate, index, count, split);
    xa_phasor_table(split, count, x, n, table, stride);
}

// N part, step 3: the column table, quad q's cos_b of sample k at
// n_columns[8 (q kXaBlockN + k)] and its sin_b at + 4, lane by lane path S's
// reduced_turns(v_k, m_b) (the sample's coordinate first, as in step 2) and
// cos_sin_of_turns (a lane past the tile's last class on m = +0, never
// read).
[[gnu::always_inline]] inline void xa_n_columns(const XaUnit& t, i64 count) {
    for (i64 q = 0; q < t.quads; ++q) {
        alignas(32) double lanes[4];
        for (int lane = 0; lane < 4; ++lane) {
            const i64 j = 4 * q + lane;
            lanes[lane] = j < t.columns ? t.m[j] : 0.0;
        }
        const Vec b = load(lanes);
        Vec b_hi, b_lo;
        split_lanes(b, b_hi, b_lo);
        double* column = t.n_columns + 8 * q * kXaBlockN;
        for (i64 k = 0; k < count; ++k) {
            const Vec turns =
                reduced_turns_lanes(splat(t.v_split[k]), splat(t.v_split[kXaBlock + k]),
                                    splat(t.v_split[2 * kXaBlock + k]), b, b_hi, b_lo);
            Vec c, s;
            cos_sin_lanes(turns, c, s);
            store(column + 8 * k, c);
            store(column + 8 * k + 4, s);
        }
    }
}

// The core's domain: |t| <= 1/8 turn, where cos_sin_of_turns reduces nothing
// (t - round(t) = t and round(4 t) = +0, the tie 4 |t| = 1/2 rounding to the
// even +0), so that core_lanes is its value bit for bit (dft_image_ir.inc).
constexpr double kCoreTurns = 0.125;

[[gnu::always_inline]] inline bool within_core(Vec turns) {
    const auto within = abs_lanes(turns) <= splat(kCoreTurns);
    return (within[0] & within[1] & within[2] & within[3]) != 0;
}

// N part, step 4: the stage and the slots of every (row class, quad, chain)
// of the unit for one block. Full: the full cos_sin_of_turns for every
// sample (core "full"), else the core where every lane is within its domain.
template <bool Image, bool Full>
void xa_n_sums(const XaUnit& t, i64 first, i64 count) {
    constexpr i64 kSlots = Image ? 8 : 4;
    const i64* index = t.n_index + first;
    const i64 stride = t.n_pol * t.components;
    const i64 ldn = 4 * t.quads;
    for (i64 i = 0; i < t.rows; ++i) {
        const double* trig = t.n_rows + 2 * i * kXaBlockN;
        for (i64 q = 0; q < t.quads; ++q) {
            const Vec nu = load(t.nu + 4 * (i * t.quads + q));
            const double* column = t.n_columns + 8 * q * kXaBlockN;
            for (i64 k = 0; k < count; ++k) {
                const Vec turns = splat(t.w[index[k]]) * nu;
                Vec cos_e, sin_e;
                if (!Full && within_core(turns)) {
                    core_lanes(turns, cos_e, sin_e);
                } else {
                    cos_sin_lanes(turns, cos_e, sin_e);
                }
                const Vec cos_a = splat(trig[2 * k]), sin_a = splat(trig[2 * k + 1]);
                const Vec cos_b = load(column + 8 * k), sin_b = load(column + 8 * k + 4);
                double* stage = t.n_stage + 24 * k;
                store(stage, cos_e);
                store(stage + 4, sin_e);
                store(stage + 8, cos_a * cos_b);
                store(stage + 12, sin_a * sin_b);
                store(stage + 16, sin_a * cos_b);
                store(stage + 20, cos_a * sin_b);
            }
            for (i64 h = 0; h < t.chains; ++h) {
                const double* value = t.values + t.components * t.chain_pol[h];
                Vec sum[kSlots];
#pragma GCC unroll 8
                for (i64 s = 0; s < kSlots; ++s) sum[s] = splat(0.0);
                for (i64 k = 0; k < count; ++k) {
                    const double* stage = t.n_stage + 24 * k;
                    const Vec cos_e = load(stage), sin_e = load(stage + 4);
                    const Vec p1 = load(stage + 8), p2 = load(stage + 12);
                    const Vec p3 = load(stage + 16), p4 = load(stage + 20);
                    if constexpr (Image) {
                        const Vec x = splat(value[index[k] * stride]);
                        const Vec y = splat(value[index[k] * stride + 1]);
                        const Vec zx = x * cos_e + y * sin_e;
                        const Vec zy = y * cos_e - x * sin_e;
                        sum[0] = sum[0] + zx * p1;  // S1c
                        sum[1] = sum[1] + zy * p3;  // S2c
                        sum[2] = sum[2] + zy * p4;  // S3s
                        sum[3] = sum[3] + zx * p2;  // S4s
                        sum[4] = sum[4] + zy * p1;  // S3c
                        sum[5] = sum[5] + zx * p3;  // S4c
                        sum[6] = sum[6] + zx * p4;  // S1s
                        sum[7] = sum[7] + zy * p2;  // S2s
                    } else {
                        const Vec weight = splat(value[index[k] * stride]);
                        const Vec zx = weight * cos_e;
                        const Vec zy = -(weight * sin_e);
                        sum[0] = sum[0] + zx * p1;  // U1
                        sum[1] = sum[1] + zx * p2;  // U2
                        sum[2] = sum[2] + zy * p3;  // U3
                        sum[3] = sum[3] + zy * p4;  // U4
                    }
                }
                double* out = t.c_n + (i * t.chains + h) * kSlots * ldn + 4 * q;
#pragma GCC unroll 8
                for (i64 s = 0; s < kSlots; ++s) {
                    store(out + s * ldn, load(out + s * ldn) + sum[s]);
                }
            }
        }
    }
}

template <bool Full>
void xa_n_block_core(const XaUnit& t, i64 first, i64 count) {
    if (t.components == 2) {
        xa_n_sums<true, Full>(t, first, count);
    } else {
        xa_n_sums<false, Full>(t, first, count);
    }
}

void xa_n_block(const XaUnit& t, i64 first, i64 count) {
    xa_split_block(t.u, t.n_index + first, count, t.u_split);
    xa_split_block(t.v, t.n_index + first, count, t.v_split);
    xa_phasor_table(t.u_split, count, t.l, t.rows, t.n_rows, 2 * kXaBlockN);
    xa_n_columns(t, count);
    if (t.core == Core::full) {
        xa_n_block_core<true>(t, first, count);
    } else {
        xa_n_block_core<false>(t, first, count);
    }
}
