#pragma once

// The routines of the fast gridder that are built once per instruction set:
// the stencil sums of 16 samples side by side and the row kernels that add one
// sample's terms to the stencil rows of a band. src/grid_fast_kernels.inc
// holds their code, in GCC/Clang vector extensions; src/grid_fast_generic.cpp
// (baseline ISA) and src/grid_fast_avx2.cpp (AVX2, x86-64 only) each compile
// it once.
//
// Every version performs the reference's rounded operations element by
// element, in its order and without FMA: the vector operations are lane-wise
// IEEE operations, and the only operations across lanes are loads, stores and
// shuffles, which are exact. So every version gives the same bits (a NaN
// result is a NaN in every version, its sign and payload unspecified).
//
// This header is included by the AVX2 unit and therefore declares only
// aggregates without member functions, and plain functions: an AVX2 unit must
// define no weak symbol (no inline or template code is emitted in it), see
// cmake/AstroviperKernels.cmake.

#include <cstdint>

namespace grid_fast {

// The largest support (stencil points along one axis) of the fast path; a
// call with a larger one declines (DESIGN section 5, rule 4).
constexpr int kMaxSupport = 128;

// One visit of a sample's stencil rows inside a band: for each live
// polarization p (live[p] != 0) in increasing p, and for each visited row i in
// increasing i, the cells c = 0 .. support - 1 of that row become
//     cell + (ku[i] * kv[c]) * (wr[p], wi[p])
// componentwise in double, then narrowed to the grid's element type (round to
// nearest) and added in it: the reference's
//     cell += (GridT)(conv * wd), conv = kernel_u * conv_v[c].
// The first visited cell of polarization p, row i is
//     first + pol_map[p] * plane_bytes + i * row_bytes,
// pol_map read by memcpy (any alignment); every cell is read and written by
// memcpy too.
struct RowVisit {
    unsigned char* first;          // the first visited cell of plane pol_map = 0
    std::int64_t plane_bytes;      // bytes from one polarization plane to the next
    std::int64_t row_bytes;        // bytes from one grid row to the next
    const unsigned char* pol_map;  // n_pol int64 values
    const std::uint8_t* live;      // n_pol flags
    const double* wr;              // n_pol values: vis.real * weight
    const double* wi;              // n_pol values: vis.imag * weight
    int n_pol;
    const double* ku;  // the kernel values along u of the visited rows
    int rows;          // the visited rows
    const double* kv;  // the support kernel values along v
    int support;
};

struct Kernels {
    const char* isa;  // "generic" or "avx2"

    // sums[q] for q = 0 .. 15: the reference's chain
    //     norm = 0.0; for iu: for iv: norm += ku[q][iu] * kv[q][iv]
    // (iu outer, iv inner, each step a rounded product and a rounded sum),
    // one chain per vector lane. support <= kMaxSupport.
    void (*stencil_sums16)(const double* const* ku, const double* const* kv, int support,
                           double* sums);

    // RowVisit on a complex128 grid.
    void (*rows_c128)(const RowVisit& visit);
    // RowVisit on a complex64 grid: the terms are narrowed to float with one
    // rounding each (cvtpd2ps, as the reference's cvtsd2ss) and added in float.
    void (*rows_c64)(const RowVisit& visit);
};

// The AVX2 routines exist where the build adds the AVX2 unit (AV_HAVE_AVX2)
// and the target is x86-64, the condition of that unit's body.
#if defined(AV_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
#define GRID_FAST_AVX2 1
#endif

Kernels generic_kernels();
#if defined(GRID_FAST_AVX2)
Kernels avx2_kernels();
#endif

}  // namespace grid_fast
