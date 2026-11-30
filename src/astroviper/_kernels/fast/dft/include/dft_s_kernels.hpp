#pragma once

// The routines of path S that are built once per instruction set: the
// phasors (the reference's cos_sin_of_turns, of the exact phases u l and v m
// reduced by whole turns and rounded once), the micro-kernel of the GEMM and
// the sums over the model rows; and those of path B's engine R, the
// reference's phasors and sums (src/dft_b_kernels.inc). src/dft_s_kernels.inc
// holds the code of path S that they share; src/dft_s_generic.cpp (baseline
// ISA) and src/dft_s_avx2.cpp (AVX2, x86-64 only) each compile both files
// once, with their own micro-kernel.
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
};

Kernels generic_kernels();
#if defined(AV_HAVE_AVX2)
Kernels avx2_kernels();
#endif

}  // namespace dft_fast
