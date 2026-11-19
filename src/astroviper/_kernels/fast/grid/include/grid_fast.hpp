#pragma once

// The fast anti-aliasing gridder (ASTROVIPER_KERNELS=grid=fast): the calls as
// the binding (python/bindings.cpp) hands them to the drivers
// (src/grid_fast.cpp) once it has accepted them, and the drivers.
//
// Gridder (anti_alias_grid). The samples s = (t, b, ch), flat in the
// reference's key order, are taken in blocks of R consecutive samples
// (block_length). Per block:
//   phase A: in key order, each sample's centre test, each polarization's
//            liveness and terms (vis * weight, componentwise), and for a sample
//            with a live polarization its kernel values (the reference's own
//            stencil_kernel_values) and its record; the stencil sums of the
//            live records, 16 side by side (Kernels::stencil_sums16), give the
//            normalization terms weight * norm;
//   phase B: the block's normalization chain (in record order, each live
//            polarization in order) and the grid's u rows, cut into bands:
//            the owner of a band applies, in record order and for each live
//            polarization in order, every stencil row of the band
//            (Kernels::rows_c128 / rows_c64).
// So every grid part and every normalization element receives its terms in
// the reference's order at processing_function_threads = 1, with the same
// rounded operations on the same operands (DESIGN section 3): the reference's
// bits, NaN sign and payload aside.

#include <cstdint>

#include "grid_fast_kernels.hpp"

namespace grid_fast {

using i64 = std::int64_t;

// The path of a call: the fast kernel ran, or nothing was written and the
// caller runs the reference (its scratch could not be allocated).
enum class Path { fast, declined };

// The element type of a grid.
enum class Element { complex64, complex128 };

// An anti_alias_grid call the binding accepted. The input arrays are
// C-contiguous with the reference's dtypes and shapes and are read by memcpy,
// at any alignment: vis_data (complex128), uvw, frequency_coord and weight
// (float64), the three maps (int64). grid and normalization are aligned;
// cgk_1D is aligned (the binding gives an aligned copy of a misaligned one),
// as the reference's kernel lookup dereferences it. All extents are int64
// (each within int, which the binding checks).
struct GridCall {
    void* grid;  // (m_time, m_chan, m_pol, m_u, m_v), complex64 or complex128
    Element grid_type;
    double* normalization;  // (m_time, m_chan, m_pol)
    const unsigned char* vis;  // (n_time, n_baseline, n_chan, n_pol)
    const unsigned char* uvw;  // (n_time, n_baseline, 3)
    const unsigned char* frequency_coord;  // (n_chan,)
    const unsigned char* frequency_map;    // (n_chan,), values in [0, m_chan)
    const unsigned char* time_map;         // (n_time,), values in [0, m_time)
    const unsigned char* pol_map;          // (n_pol,), values in [0, m_pol)
    const unsigned char* weight;           // (n_time, n_baseline, n_chan, n_pol)
    const double* cgk_1D;
    i64 m_time, m_chan, m_pol, m_u, m_v;
    i64 n_time, n_baseline, n_chan, n_pol;
    double delta_l, delta_m;
    int support, oversampling, interpolation;
    int threads;  // processing_function_threads as given (the bits do not depend on it)
};

// Test settings of a call (the private entry _grid_blocked): the block length
// R (0: block_length's formula) and the bands per thread k.
struct Tuning {
    i64 block = 0;
    int bands_per_thread = 2;
};

// What a call did, for the tests and the benchmarks: the threads, the block
// length, the blocks, the bands of phase B per block, the heap bytes of its
// scratch, and worker 0's time in phase A, in the grid rows of phase B and in
// the normalization chain, summed over the blocks.
struct Stats {
    int threads = 0;
    i64 block = 0;
    i64 blocks = 0;
    i64 bands = 0;
    i64 scratch_bytes = 0;
    i64 phase_a_ns = 0;
    i64 phase_b_ns = 0;
    i64 norm_ns = 0;
};

// The bytes of one record: UC, VC (int32), TC (int64), KU and KV (support
// doubles each), and per polarization LIVE (uint8), WR, WI and TERM (double).
i64 record_bytes(int support, i64 n_pol);

// The block length of DESIGN section 4.1: min(n, clamp(2^20 / b, 256, 65,536))
// for n samples of b = record_bytes(support, n_pol) bytes.
i64 block_length(i64 n, int support, i64 n_pol);

// anti_alias_grid as the reference runs it at processing_function_threads = 1.
// Runs without the GIL and never throws; declines only when its scratch
// cannot be allocated, before anything is written.
Path grid_call(const GridCall& call, const Tuning& tuning, Stats* stats) noexcept;

// The routines of this process's instruction set
// (astroviper::fast::select_isa of fast/common/isa.hpp), chosen once, at the
// first call (the module's import); throws std::invalid_argument for an
// invalid ASTROVIPER_KERNELS_ISA.
const Kernels& kernels();

}  // namespace grid_fast
