#pragma once

// The fast imaging-weight gridder and degridder (kernels="weights=fast"):
// the calls as the binding (python/bindings.cpp) hands them to the drivers
// (src/weights_fast.cpp) once it has accepted them, and the drivers.
//
// Gridder (grid_imaging_weights). The samples s = (t, b, ch), flat in the
// reference's key order, are taken in blocks of R consecutive samples. Per
// block:
//   phase A: each worker takes an equal contiguous part of the block and, in
//            key order, makes each sample's record with the reference's
//            operations (grid_imaging_weights.cpp:65-151): the direct and
//            conjugate cells that it adds its weight to (each with its u row,
//            -1 when it adds nothing there) and the weight; and counts its
//            cell updates by u row in its own histogram;
//   phase B: the last worker to reach the first barrier cuts the u rows into
//            N = k * T bands of about equal updates; the workers then claim
//            tickets from one counter: ticket 0 is the block's sum_weight
//            chain (in record order: 2 w per accepted sample, or w per
//            accepted cell, direct then conjugate, when truncating), ticket
//            q >= 1 the band [cuts[q - 1], cuts[q]) of u rows of every
//            channel plane, which its owner applies in record order, the
//            direct cell before the conjugate one: g = (GridT)((double)g + w).
// So every grid cell and every sum_weight element receives its terms in the
// reference's order, with the same rounded operations on the same operands:
// the reference's bits, NaNs included (a term is never a NaN), at any thread
// count, block length and band cut.
//
// Degridder (degrid_imaging_weights). Every (sample, output polarization)
// element is independent: the workers claim chunks of kDegridChunk samples
// from one counter and write each element once, with the reference's
// operations (grid_imaging_weights.cpp:212-279). The binding declines a call
// whose briggs_factors hold a NaN (the reference throws on one that it reads;
// a declined call gets the reference's outcome).
//
// Threads. A call runs on T threads, the caller as worker 0 and T - 1
// threads started for the call (each in the caller's floating-point control
// state), after its scratch exists, and joined before it returns.
//
// Signalling NaNs. A float32 data-weight array is scanned for a signalling NaN
// by the team before anything is written (each worker an equal part, then a
// barrier: the gridder's first, the degrid's own); with one, the call
// declines (Decline::signalling_nan), so that the reference binding's float64
// copy reports it as NumPy's error policy says.

#include <cstdint>

namespace weights_fast {

using i64 = std::int64_t;

// The path of a call: the fast kernel ran, or nothing was written and the
// caller runs the reference (its scratch could not be allocated, a thread of
// its team could not be started, or its float32 data weights hold a
// signalling NaN).
enum class Path { fast, declined };

// Why a driver declined: rule 6 of the binding (scratch, thread_start), or
// the row of rule 4 that the drivers check (signalling_nan: a float32
// data-weight array holding a signalling NaN, which the reference binding's
// float64 copy reports as an invalid operation: a RuntimeWarning under
// NumPy's default policy, a TypeError under "raise").
enum class Decline { none, scratch, thread_start, signalling_nan };

// The element type of a weight-density grid.
enum class Element { float32, float64 };

// The samples of a degrid chunk.
constexpr i64 kDegridChunk = 4096;

// A grid_imaging_weights call that the binding accepted. Every array is
// C-contiguous with the reference's dtype and shape, at any alignment, and
// is read (grid and sum_weight also written) by memcpy; no written array
// shares memory with another argument. data_weights is float64, or float32
// read in place and each value widened exactly as it is read: the values of
// the float64 copy that the reference binding makes (decision D-L7-11, as
// grid=fast takes a complex64 vis_data, user decision U3). chan_map's values
// lie in [0, n_chan_g). All extents are within int (the binding checks it),
// held as int64.
struct GridCall {
    void* grid;                            // (n_chan_g, n_pol_g, m_u, m_v), float32 or float64
    Element grid_type;
    void* sum_weight;                      // (n_chan_g, n_pol_g) float64
    const unsigned char* uvw;              // (n_time, n_baseline, 3) float64
    const unsigned char* frequency_coord;  // (n_vis_chan,) float64
    const unsigned char* chan_map;         // (n_vis_chan,) int64
    const unsigned char* data_weights;     // (n_time, n_baseline, n_vis_chan, n_pol)
    Element weights_type;                  // float64, or float32 (each value widened exactly)
    i64 n_chan_g, n_pol_g, m_u, m_v;
    i64 n_time, n_baseline, n_vis_chan, n_pol;
    double delta_l, delta_m;
    bool truncate;
    int threads;  // processing_function_threads as given (the bits do not depend on it)
};

// A degrid_imaging_weights call that the binding accepted (as GridCall; no
// NaN in briggs_factors, pol_map's values in [0, n_pol_g), n_pol_out <= n_pol).
struct DegridCall {
    void* imaging_weight;                  // (n_time, n_baseline, n_vis_chan, n_pol) float64
    const void* grid;                      // (n_chan_g, n_pol_g, m_u, m_v), float32 or float64
    Element grid_type;
    const unsigned char* briggs_factors;   // (2, n_chan_g, n_pol_g) float64
    const unsigned char* uvw;
    const unsigned char* frequency_coord;
    const unsigned char* chan_map;
    const unsigned char* pol_map;          // (n_pol_out,) int64
    const unsigned char* data_weight;      // (n_time, n_baseline, n_vis_chan, n_pol)
    Element weights_type;                  // float64, or float32 (each value widened exactly)
    i64 n_chan_g, n_pol_g, m_u, m_v;
    i64 n_time, n_baseline, n_vis_chan, n_pol, n_pol_out;
    double delta_l, delta_m;
    bool truncate;
    int threads;
};

// Test settings of a call (the private entry _weights_blocked): the block
// length R of the gridder (0: block_length's), the bands per thread k,
// whether the thread count is capped by the work (false: by the request and
// the CPUs only, so that the tests' small calls run on several threads), and
// faults to inject (rule 6): a scratch allocation that fails, or the start of
// worker fail_thread_start (1 .. T - 1; 0: none) that fails.
struct Tuning {
    i64 block = 0;
    int bands_per_thread = 2;
    bool work_cap = true;
    bool fail_alloc = false;
    int fail_thread_start = 0;
};

// What a call did, for the tests and the benchmarks: the threads, the block
// length (the degrid: its chunk), the blocks (chunks), the bands per block,
// the bytes of its scratch, worker 0's time in phase A, in the band tickets
// and in the sum ticket summed over the blocks (the degrid: its whole time in
// phase_b_ns), worker 0's time in the signalling-NaN scan of a float32
// data-weight array (with the wait for the team's scans, at T > 1), and why
// it declined.
struct Stats {
    int threads = 0;
    i64 block = 0;
    i64 blocks = 0;
    i64 bands = 0;
    i64 scratch_bytes = 0;
    i64 phase_a_ns = 0;
    i64 phase_b_ns = 0;
    i64 sum_ns = 0;
    i64 scan_ns = 0;
    Decline decline = Decline::none;
};

// Whether any of the n float32 words at `data` (any alignment) is a
// signalling NaN: exponent all ones, quiet bit clear, fraction nonzero.
bool any_signalling_nan(const unsigned char* data, i64 n) noexcept;

// any_signalling_nan on up to the hardware's threads, one per 2^20 words
// (thread_count(0, n >> 5, true)), the caller one of them (serially when a
// thread cannot be started): for weights=gpu, whose calls do not run the
// drivers.
bool any_signalling_nan_parallel(const unsigned char* data, i64 n) noexcept;

// The bytes of one gridder record: the u rows of its two cells (int32), the
// cells (int64) and the weight (double).
constexpr i64 kRecordBytes = 32;

// The gridder's block length: min(n, 2^16) for n samples (2 MiB of records).
i64 block_length(i64 n);

// The thread count of a call: the requested processing_function_threads
// (<= 0: std::thread::hardware_concurrency, at least 1), at most the CPUs of
// the process's affinity mask and, with work_cap, at most one thread per
// 2^15 samples (at least 1).
int thread_count(int requested, i64 n, bool work_cap);

// The u rows of a histogram bin, max(1, ceil(T * m_u / 65,536)).
i64 histogram_bin(i64 m_u, int threads);

// The bytes of a gridder call's scratch, one allocation:
//     24 * n_vis_chan               the per-channel uv scales and grid planes
//   + R * kRecordBytes              the records of a block
//   + T * 4 * m'                    the workers' row histograms (int32)
//   + 4 * m'                        their sum (int32)
//   + 8 * (k T + 1)                 the band cuts (int64)
//   + 8 * T                         the workers' first and last touched bins
// with m' = ceil(m_u / histogram_bin(m_u, T)).
i64 grid_scratch_bytes(i64 block, i64 n_vis_chan, i64 m_u, int threads, int bands_per_thread);

// grid_imaging_weights with the reference's bits, on
// thread_count(call.threads, ...) threads. Runs without the GIL and never
// throws; declines only when its scratch cannot be allocated or a thread of
// its team cannot be started, before anything is written.
Path grid_call(const GridCall& call, const Tuning& tuning, Stats* stats) noexcept;

// The bytes of a degrid call's scratch: the per-channel uv scales and grid
// planes (24 * n_vis_chan) and the output polarizations' planes
// (8 * n_pol_out).
i64 degrid_scratch_bytes(i64 n_vis_chan, i64 n_pol_out);

// degrid_imaging_weights with the reference's bits, on
// thread_count(call.threads, ...) threads; likewise.
Path degrid_call(const DegridCall& call, const Tuning& tuning, Stats* stats) noexcept;

// The sum_weight chain of samples [first, first + n) of a call whose cells
// were found elsewhere (weights=gpu): flags[i] bit 0 when sample first + i
// adds its weight to its direct cell, bit 1 to its conjugate cell (both or
// neither without truncation). Adds 2 w (nearest) or w per set bit (direct,
// then conjugate) to sum_weight[chan_map[ch] * n_pol_g], in sample order:
// the reference's chain. call.grid is not read. Never throws.
void fold_sums(const GridCall& call, const unsigned char* flags, i64 first, i64 n) noexcept;

}  // namespace weights_fast
