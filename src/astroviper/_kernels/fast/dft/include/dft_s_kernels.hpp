#pragma once

// The routines of path S that are built once per instruction set: the
// phasors (the reference's cos_sin_of_turns, of the exact phases u l and v m
// reduced by whole turns and rounded once), the micro-kernel of the GEMM and
// the sums over the model rows; those of path B's engine R, the reference's
// phasors and sums (src/dft_b_kernels.inc); and those of its engine O, the
// tables and sums over the orbits of a plane (src/dft_o_kernels.inc).
// src/dft_s_kernels.inc holds the code of path S that they share;
// src/dft_s_generic.cpp (baseline ISA) and src/dft_s_avx2.cpp (AVX2, x86-64
// only) each compile the three files once, with their own micro-kernel.
//
// Every version performs the same rounded operations element by element, in
// the same order and without FMA, so every version gives the same bits.
//
// This header is included by the AVX2 unit and therefore declares only plain
// types and functions: an AVX2 unit must define no weak symbol (no inline or
// template code is instantiated in it), see cmake/AstroviperKernels.cmake.

#include <cstdint>

namespace dft_fast {

using i64 = std::int64_t;

// The micro-kernel's tile: kTileRows packed model rows by kTileSamples samples.
constexpr int kTileRows = 6;
constexpr int kTileSamples = 8;

// Path B's lane group: up to kLanes samples, one per lane, as 1 to kLanes / 4 vectors of 4.
constexpr int kLanes = 16;

// Path B's engine O (src/dft_orbits.cpp, dft_exact_w.hpp). Its tiles are kOTileCells x
// kOTileCells cells of (row-class rank, column-class rank): the tile shape orders the records
// and cuts the sums, so it is part of the arithmetic (it selects bits), a frozen constant and
// not a tuning knob. An item is up to kOBlockSamples samples of a plane (orbit_item_samples, which
// selects no bit), computed in lane groups of kOGroupLanes (2 vectors of 4); kOChunkComponents
// components are summed at a time (more are processed in chunks of it).
constexpr int kOTileCells = 64;
constexpr int kOGroupLanes = 8;
constexpr int kOBlockSamples = 256;
constexpr int kOChunkComponents = 4;

// The records of one row class of a packed tile of engine O (OTile): its O8 records
// [o8_begin, o4_begin), then its O4 records [o4_begin, end), indices among the tile's records
// (a tile holds at most kOTileCells^2 records); row is its rank less the tile's row_begin.
struct ORowRecords {
    std::uint16_t row, o8_begin, o4_begin, end;
};

// A view of one packed tile of engine O: the row classes [row_begin, row_end) by the column
// classes [column_begin, column_end) (ranks). Its records, as structure-of-arrays, are per row
// class with a record (rows, ascending row) its O8 records and then its O4 records, each in
// ascending column. Record k is the quad of row class row_begin + (its row) and column class
// column_begin + column[k], with nu[k] = n - 1 = -r2 / (1 + n) at the quad's representatives,
// and its folded weights follow those of record k - 1 in weights: per component c, an O4
// record has 4 (P1, P2, P3, P4 at 4 c ..) and an O8 record 8 (P1 .. P4, then its partner
// quad's P'1 .. P'4, at 8 c ..).
struct OTile {
    i64 row_begin, row_end;
    i64 column_begin, column_end;
    i64 n_rows;  // its row classes with a record (rows_t)
    const ORowRecords* rows;
    std::uint64_t column_mask;  // bit c: column class column_begin + c has a record (cols_t bits)
    double max_abs_nu;          // the largest |nu| of its records
    bool has_o8;
    i64 n_records;
    const std::int32_t* column;
    const double* nu;
    const double* weights;
};

// The class tables of a packed plane of engine O, by rank (OLayout): the representative's l of
// each row class and m of each column class, and those of the octant partners, m of A*'s
// representative per row class A and l of B*'s per column class B (0.0 where none).
struct OClasses {
    const double* row_l;
    const double* row_star_m;
    const double* column_m;
    const double* column_star_l;
};

// The tables of one tile for one lane group of engine O (o_tables writes them, o_tile reads
// them): kind k at local index i (0 .. kOTileCells - 1) holds the cosines of the group's
// kOGroupLanes lanes at tables + 2 (k kOTileCells + i) kOGroupLanes and their sines right
// after; the kinds are R_A by row (kORowR), G_B by column (kOColumnG), G'_A by row
// (kORowGStar) and R'_B by column (kOColumnRStar).
constexpr int kORowR = 0, kOColumnG = 1, kORowGStar = 2, kOColumnRStar = 3;
constexpr i64 kOTableDoubles = 4 * kOTileCells * 2 * kOGroupLanes;

struct Kernels {
    const char* isa;  // "generic" or "avx2"

    // cos(2 pi t) and sin(2 pi t) of count angles t in turns (the reference's
    // cos_sin_of_turns, which the phasors below evaluate).
    void (*cos_sin_turns)(const double* turns, i64 count, double* cos_values,
                          double* sin_values);

    // The phasors of the columns for a block of count samples, as micro-panels
    // of kTileSamples samples: for panel p, column f and lane s,
    //     cos_panels[(p * columns + f) * kTileSamples + s] = cos(2 pi v[k] m[f])
    // with k = p * kTileSamples + s, and sin_panels likewise; v[k] is taken as
    // 0 for k >= count (the lanes past the block's end).
    void (*column_phasors)(const double* v, i64 count, const double* m, i64 columns,
                           double* cos_panels, double* sin_panels);

    // cos(2 pi u[k] l) and sin(2 pi u[k] l) for k < count.
    void (*row_phasors)(const double* u, i64 count, double l, double* cos_values,
                        double* sin_values);

    // x += (cos + i sin) (t_re + i t_im), element by element, for count elements.
    void (*add_row)(const double* cos_values, const double* sin_values, const double* t_re,
                    const double* t_im, i64 count, double* x_re, double* x_im);

    // The kTileRows x kTileSamples tile c (row stride ldc) set to
    //     (accumulate ? c : 0) + sum_k a[k * kTileRows + r] b[k * kTileSamples + s]
    // over k = 0 .. depth - 1 in that order, each step a rounded product and a
    // rounded sum. b is 32-byte aligned.
    void (*multiply)(i64 depth, const double* a, const double* b, double* c, i64 ldc,
                     bool accumulate);

    // Path B's engine R (src/dft_b_kernels.inc): the reference's own operations in its order,
    // for a lane group of 4 * vectors samples (vectors = 1 .. kLanes / 4), lane s being sample
    // s. Each lane's bits are those of the reference's scalar code for that sample.

    // The phasors of count pixels q of one image row (l), m[q] and nm1[q] = n - 1 there: with
    //     turns = (u[s] * l + v[s] * m[q]) + w[s] * nm1[q]
    // (the reference's block_cos_sin), cos_out[q * kLanes + s] and sin_out[q * kLanes + s] are
    // the reference's cos_sin_of_turns(turns), evaluated node by node across the lanes and
    // pixels, for s < 4 * vectors. u, v and w hold 4 * vectors values each.
    void (*b_phasors)(const double* u, const double* v, const double* w, int vectors, double l,
                      const double* m, const double* nm1, i64 count, double* cos_out,
                      double* sin_out);

    // A real model's sums (weight W = M / n): for q = 0 .. count - 1 in order, s < 4 * vectors,
    //     re[s] = re[s] + W[q] * cos_in[q * kLanes + s]
    //     im[s] = im[s] + W[q] * sin_in[q * kLanes + s]
    // (the reference adds W c - (+0) s and W s + (+0) c, the same sums for sums that start at
    // +0, see dft_b_kernels.inc).
    void (*b_accumulate_real)(const double* weight, const double* cos_in, const double* sin_in,
                              int vectors, i64 count, double* re, double* im);

    // A complex model's sums, the reference's sum_pixels: for q = 0 .. count - 1 in order,
    // s < 4 * vectors, c = cos_in[q * kLanes + s] and sn = sin_in[q * kLanes + s],
    //     re[s] = re[s] + (weight_re[q] * c - weight_im[q] * sn)
    //     im[s] = im[s] + (weight_re[q] * sn + weight_im[q] * c)
    void (*b_accumulate_complex)(const double* weight_re, const double* weight_im,
                                 const double* cos_in, const double* sin_in, int vectors,
                                 i64 count, double* re, double* im);

    // cos_sin_turns by b_phasors' staged evaluation of cos_sin_of_turns, through each of the
    // chain counts it stages (the test entry of that evaluation).
    void (*cos_sin_turns_staged)(const double* turns, i64 count, double* cos_values,
                                 double* sin_values);

    // Path B's engine O (src/dft_o_kernels.inc), for a lane group of kOGroupLanes samples (lane
    // s being sample s), u, v and w in turns.

    // The tables of tile (kOTableDoubles doubles, the layout above) for the group of u and v:
    // per row class A of the tile with a record, R_A = e(rho(u, l_A)) and, if the tile has O8
    // records, G'_A = e(gamma(v, m_A*)); per column class B with a record, G_B = e(gamma(v,
    // m_B)) and, if it has O8 records, R'_B = e(rho(u, l_B*)). e(t) = (cos 2 pi t, sin 2 pi t)
    // is the reference's cos_sin_of_turns, rho and gamma path S's reduced_turns (u l and v m
    // reduced exactly before one rounding), l and m those of the classes' representatives.
    void (*o_tables)(const OTile& tile, const OClasses& classes, const double* u,
                     const double* v, double* tables);

    // The sums of tile for the group, from its tables: per row class with a record, in order,
    // sums from +0 of the terms of its O8 records and then of its O4 records, each term
    // e(w nu) (q_r + i q_i) with q_r, q_i the record's quad sums (dft_o_kernels.inc), the row's
    // sums then added to the tile's sums from +0, which are added to x_re[c x_stride + s] and
    // x_im[c x_stride + s] (component c < n_components, lane s < kOGroupLanes). e(w nu) is
    // the core of cos_sin_of_turns where core is true (the caller's test that |w nu| <= 1/8 in
    // the tile, where it gives the same bits), else the full function.
    void (*o_tile)(const OTile& tile, const double* tables, const double* w, i64 n_components,
                   bool core, double* x_re, double* x_im, i64 x_stride);

    // That core of count turns, each |t| <= 1/8 (the caller checks it), where it is bitwise the
    // reference's cos_sin_turns: through each chain count that o_tile stages, with 1 to 8-lane
    // tails (the test entry of the core).
    void (*cos_sin_turns_core)(const double* turns, i64 count, double* cos_values,
                               double* sin_values);
};

Kernels generic_kernels();
#if defined(AV_HAVE_AVX2)
Kernels avx2_kernels();
#endif

}  // namespace dft_fast
