#pragma once

// The fast anti-aliasing gridder (kernels="grid=fast"): the calls as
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
// bits, NaN sign and payload aside. anti_alias_grid_uv_sampling is the same
// driver with the weight as the term of the real parts
// (Kernels::rows_uv_c128 / rows_uv_c64).
//
// Threads (DESIGN section 4.3). A call runs on T threads (thread_count), the
// caller as worker 0 and T - 1 threads started for the call, after its
// scratch exists, and joined before it returns. In each block every worker
// takes an equal contiguous part of phase A (and counts its live stencils by
// centre row in its own histogram); the last to arrive at the first barrier
// cuts the u rows into N = k * T bands of about equal work (N = 1 at T = 1);
// then the workers claim tickets from one counter: ticket 0 is the block's
// normalization chain, ticket q >= 1 the band [cuts[q - 1], cuts[q]); a
// second barrier ends the block. A band is applied by one thread, in record
// order, so the bits do not depend on T, k, the cuts or who claims what.
//
// Degridder (anti_alias_degrid). The samples are taken in chunks of
// kDegridChunk, which the T workers claim from one counter; in each chunk, in
// key order, each sample's centre test, its polarizations' liveness (the
// current visibility has no NaN part) and, for a sample with a live
// polarization, its kernel values in a slot of the worker's group; each full
// group (and the chunk's last) runs Kernels::degrid_<grid>_<vis>, which
// writes each live visibility once, from its own chains (the reference's at
// any thread count).

#include <cstdint>

#include "grid_fast_kernels.hpp"
#include "isa.hpp"

namespace grid_fast {

using i64 = std::int64_t;

// The path of a call: the fast kernel ran, or nothing was written and the
// caller runs the reference (its scratch could not be allocated, or a thread
// of its team could not be started).
enum class Path { fast, declined };

// Why a driver declined (rule 6 of DESIGN section 5).
enum class Decline { none, scratch, thread_start };

// The element type of a grid or of visibilities.
enum class Element { complex64, complex128 };

// The samples of a degrid chunk (DESIGN section 4.2).
constexpr i64 kDegridChunk = 1024;

// An anti_alias_grid or anti_alias_grid_uv_sampling call the binding
// accepted. The input arrays are C-contiguous with the reference's dtypes and
// shapes and are read by memcpy, at any alignment: vis_data (complex128, or
// complex64, which is widened exactly to double as it is read: user decision
// U3, the bits of the reference's own complex128 copy; not read by uv
// sampling), uvw, frequency_coord and weight (float64), the three maps
// (int64). grid and normalization are aligned; cgk_1D is aligned (the binding
// gives an aligned copy of a misaligned one), as the reference's kernel lookup
// dereferences it. All extents are int64 (each within int, which the binding
// checks).
struct GridCall {
    void* grid;  // (m_time, m_chan, m_pol, m_u, m_v), complex64 or complex128
    Element grid_type;
    double* normalization;  // (m_time, m_chan, m_pol)
    const unsigned char* vis;  // (n_time, n_baseline, n_chan, n_pol); uv sampling: none
    Element vis_type;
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
    astroviper::fast::Isa isa;  // the routines of the call (the entry's isa option)
};

// An anti_alias_degrid call the binding accepted: grid (complex64 or
// complex128) and vis_data (complex64 or complex128, written in place) at any
// alignment, read and written by memcpy and sharing no memory; the other
// arrays as in GridCall.
struct DegridCall {
    const void* grid;  // (m_time, m_chan, m_pol, m_u, m_v)
    Element grid_type;
    void* vis;  // (n_time, n_baseline, n_chan, n_pol)
    Element vis_type;
    const unsigned char* uvw;
    const unsigned char* frequency_coord;
    const unsigned char* frequency_map;
    const unsigned char* time_map;
    const unsigned char* pol_map;
    const double* cgk_1D;
    i64 m_time, m_chan, m_pol, m_u, m_v;
    i64 n_time, n_baseline, n_chan, n_pol;
    double delta_l, delta_m;
    int support, oversampling, interpolation;
    int threads;
    astroviper::fast::Isa isa;
};

// Test settings of a call (the private entry _grid_blocked): the block length
// R (0: block_length's formula), the bands per thread k, whether the thread
// count is capped by the work (false: by the request and the CPUs only, so
// that the tests' small calls run on several threads), and faults to inject
// (rule 6): a scratch allocation that fails, or the start of worker
// fail_thread_start (1 .. T - 1; 0: none) that fails.
struct Tuning {
    i64 block = 0;
    int bands_per_thread = 2;
    bool work_cap = true;
    bool fail_alloc = false;
    int fail_thread_start = 0;
};

// What a call did, for the tests and the benchmarks: the threads, the block
// length, the blocks, the bands of phase B per block, the bytes of its
// scratch, worker 0's time in phase A, in the grid-row tickets of phase B and
// in the normalization ticket, summed over the blocks, and why it declined.
struct Stats {
    int threads = 0;
    i64 block = 0;
    i64 blocks = 0;
    i64 bands = 0;
    i64 scratch_bytes = 0;
    i64 phase_a_ns = 0;
    i64 phase_b_ns = 0;
    i64 norm_ns = 0;
    Decline decline = Decline::none;
};

// The bytes of one record: UC, VC (int32), TC (int64), KU and KV (support
// doubles each), and per polarization LIVE (uint8), WR, WI and TERM (double).
i64 record_bytes(int support, i64 n_pol);

// The block length of DESIGN section 4.1: min(n, clamp(2^20 / b, 256, 65,536))
// for n samples of b = record_bytes(support, n_pol) bytes.
i64 block_length(i64 n, int support, i64 n_pol);

// The thread count of a call (DESIGN section 4.3): the requested
// processing_function_threads (<= 0: std::thread::hardware_concurrency, at
// least 1), at most the CPUs of the process's affinity mask and, with
// work_cap, at most one thread per 2^21 cell updates of
// n * n_pol * support^2 (at least 1).
int thread_count(int requested, i64 n, i64 n_pol, int support, bool work_cap);

// The rows of a centre-histogram bin, gb = max(1, ceil(T * m_u / 65,536)), so
// that the T histograms of m' = ceil(m_u / gb) bins hold at most about
// 65,536 counts in all (DESIGN section 8).
i64 histogram_bin(i64 m_u, int threads);

// The bytes of a gridder call's scratch (DESIGN section 8), one allocation:
//     16 * n_chan                    the per-channel uv scales
//   + R * record_bytes(S, n_pol)     the records of a block
//   + T * 4 * m'                     the workers' centre histograms (int32)
//   + 8 * (m' + 1)                   the cumulative row work (double)
//   + 16 * (k * T + 1)               the band cuts (int64) and the workers'
//                                    touched bins (2 int32 each)
// with m' = ceil(m_u / histogram_bin(m_u, T)).
i64 grid_scratch_bytes(i64 block, int support, i64 n_pol, i64 n_chan, i64 m_u, int threads,
                       int bands_per_thread);

// anti_alias_grid as the reference runs it at processing_function_threads = 1,
// on thread_count(call.threads, ...) threads. Runs without the GIL and never
// throws; declines only when its scratch cannot be allocated or a thread of
// its team cannot be started, before anything is written.
Path grid_call(const GridCall& call, const Tuning& tuning, Stats* stats) noexcept;

// anti_alias_grid_uv_sampling, likewise (call.vis is not read).
Path uv_call(const GridCall& call, const Tuning& tuning, Stats* stats) noexcept;

// The bytes of a degrid call's scratch for `workers` workers (DESIGN section
// 8): the per-channel uv scales and, per worker, kDegridGroup slots of
// 16 * support + n_pol + 64 bytes (the kernel values, the first cell and the
// sample index, the liveness; the rest unused).
i64 degrid_scratch_bytes(int support, i64 n_pol, i64 n_chan, int workers);

// anti_alias_degrid as the reference runs it (at any thread count: every
// visibility is written once, from its own chains), on
// thread_count(call.threads, ...) threads. Runs without the GIL and never
// throws; declines only when its scratch cannot be allocated or a thread of
// its team cannot be started, before anything is written. The stats: the
// chunk length (block), the chunks (blocks) and worker 0's whole time in
// phase_b_ns.
Path degrid_call(const DegridCall& call, const Tuning& tuning, Stats* stats) noexcept;

// The routines of instruction set isa (fast/common/isa.hpp), which a call
// chooses (parse_isa of its isa option). isa is avx2 only where best_isa()
// returns it.
const Kernels& kernels(astroviper::fast::Isa isa);

}  // namespace grid_fast
