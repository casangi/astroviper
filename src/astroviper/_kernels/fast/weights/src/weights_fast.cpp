// The fast imaging-weight gridder's and degridder's drivers
// (weights_fast.hpp): blocks of records, phase A, the row cuts, the
// sum_weight chain and the bands of phase B, the degrid driver, the sum chain
// of weights=gpu, and the team of threads of a call.
//
// The arithmetic below is the reference's, line by line; the comments cite
// imaging_weighting/grid_imaging_weights_cpp/src/grid_imaging_weights.cpp
// (weights.cpp).

#include "weights_fast.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <thread>
#include <type_traits>

#if defined(__linux__)
#include <sched.h>
#endif

#include "strict_fp.hpp"

namespace weights_fast {

namespace {

constexpr double kSpeedOfLight = 299792458.0;  // weights.cpp:12

// Element `index` of an array of T at `base`, read by memcpy (any alignment).
template <typename T>
T load(const void* base, i64 index) {
    T value;
    std::memcpy(&value, static_cast<const unsigned char*>(base) + index * static_cast<i64>(sizeof(T)),
                sizeof(T));
    return value;
}

// Element `index` of an array of T at `base`, written by memcpy.
template <typename T>
void store(void* base, i64 index, T value) {
    std::memcpy(static_cast<unsigned char*>(base) + index * static_cast<i64>(sizeof(T)), &value,
                sizeof(T));
}

// Element `index` of a data-weight array as a double: a float64 as stored, a
// float32 widened exactly (cvtss2sd, as NumPy's cast that makes the
// reference's float64 copy).
double load_weight(const void* base, Element type, i64 index) {
    return type == Element::float32 ? static_cast<double>(load<float>(base, index))
                                    : load<double>(base, index);
}

i64 now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

i64 min64(i64 a, i64 b) {
    return a < b ? a : b;
}

i64 max64(i64 a, i64 b) {
    return a > b ? a : b;
}

// ------------------------------------------------------------------ threads

// The floating-point control state of a thread (x86-64: MXCSR, its rounding,
// flush-to-zero, denormals-are-zero and exception masks; AArch64: FPCR),
// which each started thread takes from the caller before it works, so that
// its operations round as the caller's (as the reference's, which runs on the
// caller's thread) whatever state a new thread starts in.
struct FpControl {
#if defined(__x86_64__) || defined(_M_X64) || (defined(__i386__) && defined(__SSE2__))
    unsigned mxcsr = __builtin_ia32_stmxcsr();
    void apply() const { __builtin_ia32_ldmxcsr(mxcsr); }
#elif defined(__aarch64__)
    std::uint64_t fpcr = read();
    static std::uint64_t read() {
        std::uint64_t value;
        __asm__ volatile("mrs %0, fpcr" : "=r"(value));
        return value;
    }
    void apply() const { __asm__ volatile("msr fpcr, %0" : : "r"(fpcr)); }
#else
    void apply() const {}
#endif
};

// The polls of a waiting thread before it sleeps in std::atomic::wait (about
// 40 microseconds), so that the threads of oversubscribed Dask workers do not
// burn their CPUs.
constexpr int kPolls = 4000;

void relax() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

// A sense-reversing barrier of n threads with a completion function: the
// last thread to arrive runs the completion while the others wait, then
// releases them all by advancing the generation. Arrivals are
// acquire-release, so everything written before a thread arrives is visible
// to the completion and, through the generation, to every thread after the
// barrier. A waiting thread polls kPolls times, then sleeps on the generation.
class Barrier {
public:
    explicit Barrier(int n) : n_(n), count_(n) {}

    template <typename Completion>
    void wait(Completion&& completion) noexcept {
        const unsigned generation = generation_.load(std::memory_order_acquire);
        if (count_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            completion();
            count_.store(n_, std::memory_order_relaxed);
            generation_.store(generation + 1, std::memory_order_release);
            generation_.notify_all();
            return;
        }
        for (int poll = 0; generation_.load(std::memory_order_acquire) == generation; ++poll) {
            if (poll < kPolls) {
                relax();
            } else {
                generation_.wait(generation, std::memory_order_acquire);
            }
        }
    }

private:
    const int n_;
    std::atomic<int> count_;
    std::atomic<unsigned> generation_{0};
};

// The CPUs this process may run on (its affinity mask), else the hardware
// concurrency.
int available_cpus() {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        const int count = CPU_COUNT(&set);
        if (count > 0) return count;
    }
#endif
    const unsigned count = std::thread::hardware_concurrency();
    return count > 0 ? static_cast<int>(count) : 1;
}

// The start barrier of a team: the started threads wait at it until the
// caller has started the whole team (open) or failed to (abort).
enum : int { kClosed, kOpen, kAbort };

bool pass_start(const std::atomic<int>& start) noexcept {
    int state;
    for (int poll = 0; (state = start.load(std::memory_order_acquire)) == kClosed; ++poll) {
        if (poll < kPolls) {
            relax();
        } else {
            start.wait(kClosed, std::memory_order_acquire);
        }
    }
    return state == kOpen;
}

// One fork-join: work(w) for w = 0 .. threads - 1, worker 0 on the calling
// thread and the others on threads started here, in the caller's
// floating-point control state, after every buffer of the call exists, and
// joined before this returns (no thread outlives the call). The started
// threads wait at the start barrier until the whole team is started; if a
// thread cannot be started (std::system_error or std::bad_alloc from its
// constructor, or the injected fault at worker fail_start), the barrier
// aborts: the started threads return without working, are joined, and the
// result is false, nothing having been done. work must not throw.
template <typename Work>
bool run_team(int threads, int fail_start, const Work& work) noexcept {
    if (threads <= 1) {
        work(0);
        return true;
    }
    std::unique_ptr<std::thread[]> team(new (std::nothrow) std::thread[threads - 1]);
    if (!team) return false;
    const FpControl control;
    std::atomic<int> start{kClosed};
    int started = 0;
    for (int w = 1; w < threads; ++w) {
        if (w == fail_start) break;
        try {
            team[w - 1] = std::thread([&start, &work, &control, w] {
                if (pass_start(start)) {
                    control.apply();
                    work(w);
                }
            });
        } catch (...) {
            break;
        }
        ++started;
    }
    const bool complete = started == threads - 1;
    start.store(complete ? kOpen : kAbort, std::memory_order_release);
    start.notify_all();
    if (complete) work(0);
    for (int i = 0; i < started; ++i) team[i].join();
    return complete;
}

// Worker w's equal part [first, last) of n words (of a team of T).
struct Part {
    i64 first, last;
    Part(i64 n, int w, int T) : first(n * w / T), last(n * (w + 1) / T) {}
};

// weights.cpp:68-71 (215-218): the per-channel uv scales, and the grid plane
// of each visibility channel.
void channels(const unsigned char* frequency_coord, const unsigned char* chan_map, i64 n_vis_chan,
              double delta_l, double delta_m, i64 m_u64, i64 m_v64, double* scale_u,
              double* scale_v, i64* plane) {
    const int m_u = static_cast<int>(m_u64), m_v = static_cast<int>(m_v64);
    for (i64 i = 0; i < n_vis_chan; ++i) {
        const double f = load<double>(frequency_coord, i);
        scale_u[i] = -(f * delta_l * m_u) / kSpeedOfLight;
        scale_v[i] = -(f * delta_m * m_v) / kSpeedOfLight;
        plane[i] = load<i64>(chan_map, i);
    }
}

// ------------------------------------------------------------------ gridder

// The shape of a gridder call's work: the threads T, the block length R, the
// bands per thread k and the bands N of a block (1 at T = 1), and the u rows
// of a histogram bin and the bins.
struct Plan {
    int threads = 1;
    i64 block = 0;
    i64 k = 2;
    i64 bands = 1;
    i64 bin = 1;
    i64 bins = 0;
};

// The scratch of a gridder call, one allocation of grid_scratch_bytes: the
// per-channel uv scales and grid planes; the records of one block of R
// samples, as structures of arrays (record j is sample block_start + j; a u
// row of -1 marks a cell that the sample adds nothing to); and the row cuts'
// buffers. The 8-byte fields come first, then the 4-byte ones.
struct Scratch {
    std::unique_ptr<unsigned char[]> memory;
    i64 bytes = 0;
    double* scale_u = nullptr;    // n_vis_chan
    double* scale_v = nullptr;    // n_vis_chan
    i64* plane = nullptr;         // n_vis_chan: chan_map
    i64* cell = nullptr;          // R: the direct cell (an element index of the grid)
    i64* cell_conj = nullptr;     // R: the conjugate cell
    double* weight = nullptr;     // R
    i64* cuts = nullptr;          // k T + 1: the bands' first rows, then m_u
    std::int32_t* row = nullptr;       // R: the direct cell's u row, or -1
    std::int32_t* row_conj = nullptr;  // R: the conjugate cell's u row, or -1
    std::int32_t* hist = nullptr;      // T x m': each worker's cell updates by row bin
    std::int32_t* merged = nullptr;    // m': all workers' updates by row bin
    std::int32_t* touched = nullptr;   // 2 T: each worker's first and last touched bin
};

bool allocate(Scratch& s, const Plan& p, i64 n_vis_chan, i64 m_u, bool fail) {
    s.bytes = grid_scratch_bytes(p.block, n_vis_chan, m_u, p.threads, static_cast<int>(p.k));
    if (fail) return false;
    s.memory.reset(new (std::nothrow) unsigned char[static_cast<std::size_t>(s.bytes)]);
    if (!s.memory) return false;
    unsigned char* at = s.memory.get();
    auto take = [&at](i64 bytes) {
        unsigned char* here = at;
        at += bytes;
        return here;
    };
    const i64 R = p.block, T = p.threads;
    s.scale_u = reinterpret_cast<double*>(take(8 * n_vis_chan));
    s.scale_v = reinterpret_cast<double*>(take(8 * n_vis_chan));
    s.plane = reinterpret_cast<i64*>(take(8 * n_vis_chan));
    s.cell = reinterpret_cast<i64*>(take(8 * R));
    s.cell_conj = reinterpret_cast<i64*>(take(8 * R));
    s.weight = reinterpret_cast<double*>(take(8 * R));
    s.cuts = reinterpret_cast<i64*>(take(8 * (p.k * T + 1)));
    s.row = reinterpret_cast<std::int32_t*>(take(4 * R));
    s.row_conj = reinterpret_cast<std::int32_t*>(take(4 * R));
    s.hist = reinterpret_cast<std::int32_t*>(take(4 * T * p.bins));
    s.merged = reinterpret_cast<std::int32_t*>(take(4 * p.bins));
    s.touched = reinterpret_cast<std::int32_t*>(take(8 * T));
    return true;
}

// One grid_imaging_weights call on its team; kSingle: a float32 grid;
// kTruncate: truncate_uv_cells. worker(w) is worker w's whole part of the call.
template <bool kSingle, bool kTruncate>
class Gridder {
public:
    Gridder(const GridCall& call, const Plan& plan, Scratch& scratch, Stats& stats)
        : c_(call), p_(plan), s_(scratch), stats_(stats), first_(plan.threads),
          second_(plan.threads) {
        s_.cuts[0] = 0;
        s_.cuts[p_.bands] = c_.m_u;  // N = 1: the one band, whole
        if (p_.threads > 1) {
            std::memset(s_.hist, 0, static_cast<std::size_t>(4 * p_.threads * p_.bins));
        }
    }

    // Whether the call's float32 data weights hold a signalling NaN (then it
    // wrote nothing): set before the first barrier of the first block.
    bool signalling_nan() const { return signalling_nan_.load(std::memory_order_relaxed); }

    // A float32 data-weight array: the worker's equal part of it scanned for
    // a signalling NaN. Then every block in order: phase A on the worker's
    // part of the block; the first barrier, whose completion cuts the rows
    // into bands (after which, in the first block, a signalling NaN found by
    // any worker ends the call: nothing has been written); the tickets of
    // phase B; the second barrier (none after the last block). One worker
    // runs the block alone, without the barriers.
    void worker(int w) {
        const i64 n = c_.n_time * c_.n_baseline * c_.n_vis_chan;
        const i64 R = p_.block;
        const bool team = p_.threads > 1;
        if (c_.weights_type == Element::float32) {
            const i64 t0 = now_ns();
            const Part part(n * c_.n_pol, w, p_.threads);
            if (any_signalling_nan(c_.data_weights + 4 * part.first, part.last - part.first))
                signalling_nan_.store(true, std::memory_order_relaxed);
            if (w == 0) stats_.scan_ns = now_ns() - t0;
            if (!team && signalling_nan()) return;
        }
        for (i64 b0 = 0; b0 < n; b0 += R) {
            const i64 nb = min64(R, n - b0);
            const i64 t0 = now_ns();
            phase_a(w, b0, nb);
            const i64 t1 = now_ns();
            i64 sum_ns = 0, band_ns = 0;
            if (!team) {
                sums(b0, nb);
                const i64 t2 = now_ns();
                band(nb, 0, c_.m_u);
                sum_ns = t2 - t1;
                band_ns = now_ns() - t2;
            } else {
                first_.wait([this] {
                    if (p_.bands > 1) cut();
                    ticket_.store(0, std::memory_order_relaxed);
                });
                // every worker's scan happens-before the barrier's release
                if (b0 == 0 && signalling_nan()) return;
                for (;;) {
                    const i64 q = ticket_.fetch_add(1, std::memory_order_relaxed);
                    if (q > p_.bands) break;
                    const i64 start = now_ns();
                    if (q == 0) {
                        sums(b0, nb);
                        sum_ns += now_ns() - start;
                    } else {
                        band(nb, s_.cuts[q - 1], s_.cuts[q]);
                        band_ns += now_ns() - start;
                    }
                }
            }
            if (w == 0) {
                stats_.phase_a_ns += t1 - t0;
                stats_.sum_ns += sum_ns;
                stats_.phase_b_ns += band_ns;
                stats_.blocks += 1;
            }
            if (team && b0 + R < n) second_.wait([] {});
        }
    }

private:
    // Phase A of worker w on its equal part [j0, j1) of the block
    // [b0, b0 + nb): the records, in key order, and (T > 1) the worker's
    // cell updates by row bin and its first and last touched bin.
    void phase_a(int w, i64 b0, i64 nb) {
        const int m_u = static_cast<int>(c_.m_u), m_v = static_cast<int>(c_.m_v);
        const int uv_center_u = m_u / 2;  // weights.cpp:37-38
        const int uv_center_v = m_v / 2;
        const i64 grid_chan_stride = c_.n_pol_g * (static_cast<i64>(m_u) * m_v);  // :41-44
        const i64 n_vis_chan = c_.n_vis_chan, n_pol = c_.n_pol;
        const int T = p_.threads;
        const bool count = T > 1;
        std::int32_t* const hist = s_.hist + w * p_.bins;
        const i64 g = p_.bin;
        i64 lo = p_.bins, hi = -1;
        const auto tally = [&](i64 r) {
            const i64 b = r / g;
            hist[b] += 1;
            lo = min64(lo, b);
            hi = max64(hi, b);
        };
        const i64 j0 = nb * w / T, j1 = nb * (w + 1) / T;
        i64 tb = (b0 + j0) / n_vis_chan;  // flat (time, baseline)
        i64 ch = (b0 + j0) % n_vis_chan;
        for (i64 j = j0; j < j1; ++j) {
            s_.row[j] = -1;
            s_.row_conj[j] = -1;
            const i64 i_tb = tb, i_chan = ch;
            if (++ch == n_vis_chan) {
                ch = 0;
                ++tb;
            }
            // weights.cpp:73-76
            const double u = load<double>(c_.uvw, i_tb * 3 + 0) * s_.scale_u[i_chan];
            const double v = load<double>(c_.uvw, i_tb * 3 + 1) * s_.scale_v[i_chan];
            if (std::isnan(u) || std::isnan(v)) continue;
            // :78-106
            const double u_pos = u + uv_center_u;
            const double v_pos = v + uv_center_v;
            const double u_pos_conj = -u + uv_center_u;
            const double v_pos_conj = -v + uv_center_v;
            double u_center, v_center, u_center_conj, v_center_conj;
            bool direct_in_bounds, conjugate_in_bounds;
            if constexpr (kTruncate) {
                u_center = std::trunc(u_pos);
                v_center = std::trunc(v_pos);
                u_center_conj = std::trunc(u_pos_conj);
                v_center_conj = std::trunc(v_pos_conj);
                direct_in_bounds =
                    u_center > 0 && u_center < m_u && v_center > 0 && v_center < m_v;
                conjugate_in_bounds = u_center_conj > 0 && u_center_conj < m_u &&
                                      v_center_conj > 0 && v_center_conj < m_v;
                if (!direct_in_bounds && !conjugate_in_bounds) continue;  // :113-114
            } else {
                u_center = std::floor(u_pos + 0.5);
                v_center = std::floor(v_pos + 0.5);
                u_center_conj = std::floor(u_pos_conj + 0.5);
                v_center_conj = std::floor(v_pos_conj + 0.5);
                direct_in_bounds =
                    u_center >= 0 && u_center < m_u && v_center >= 0 && v_center < m_v;
                conjugate_in_bounds = u_center_conj >= 0 && u_center_conj < m_u &&
                                      v_center_conj >= 0 && v_center_conj < m_v;
                if (!direct_in_bounds || !conjugate_in_bounds) continue;  // :111-112
            }
            // :118-119: polarization 0 only
            const double weight =
                load_weight(c_.data_weights, c_.weights_type, (b0 + j) * n_pol);
            if (std::isnan(weight)) continue;
            s_.weight[j] = weight;
            const i64 base = s_.plane[i_chan] * grid_chan_stride;
            // :121-151: the cells
            if (!kTruncate || direct_in_bounds) {
                s_.row[j] = static_cast<std::int32_t>(u_center);
                s_.cell[j] = base + static_cast<i64>(u_center) * m_v + static_cast<i64>(v_center);
                if (count) tally(s_.row[j]);
            }
            if (!kTruncate || conjugate_in_bounds) {
                s_.row_conj[j] = static_cast<std::int32_t>(u_center_conj);
                s_.cell_conj[j] =
                    base + static_cast<i64>(u_center_conj) * m_v + static_cast<i64>(v_center_conj);
                if (count) tally(s_.row_conj[j]);
            }
        }
        if (count) {
            s_.touched[2 * w] = static_cast<std::int32_t>(lo);
            s_.touched[2 * w + 1] = static_cast<std::int32_t>(hi);
        }
    }

    // The first barrier's completion (T > 1): the block's u rows cut into N
    // bands of about equal cell updates: band q - 1 ends at the first row bin
    // where the updates so far reach q / N of the block's. Then the touched
    // bins are zeroed for the next block. The cuts change no bits: they only
    // decide which thread applies which rows.
    void cut() {
        const int T = p_.threads;
        const i64 N = p_.bands, g = p_.bin, bins = p_.bins;
        i64* const cuts = s_.cuts;
        i64 lo = bins, hi = -1;
        for (int w = 0; w < T; ++w) {
            lo = min64(lo, s_.touched[2 * w]);
            hi = max64(hi, s_.touched[2 * w + 1]);
        }
        i64 total = 0;
        for (i64 b = lo; b <= hi; ++b) {
            std::int32_t sum = 0;
            for (int w = 0; w < T; ++w) sum += s_.hist[w * bins + b];
            s_.merged[b] = sum;
            total += sum;
        }
        i64 b = lo, reached = 0;
        for (i64 q = 1; q < N; ++q) {
            const i64 goal = total * q / N;
            while (b <= hi && reached < goal) reached += s_.merged[b++];
            cuts[q] = max64(cuts[q - 1], min64(c_.m_u, (hi >= lo ? b : 0) * g));
        }
        for (int w = 0; w < T; ++w) {
            std::int32_t* const hist = s_.hist + w * bins;
            for (i64 x = s_.touched[2 * w]; x <= s_.touched[2 * w + 1]; ++x) hist[x] = 0;
        }
    }

    // Ticket 0: the block's sum_weight chain, weights.cpp:133, 141, 149, in
    // record order. The running sum of the element that consecutive records
    // add to stays in a register (the same adds, in the same order).
    void sums(i64 b0, i64 nb) const {
        const i64 n_vis_chan = c_.n_vis_chan, n_pol_g = c_.n_pol_g;
        i64 ch = b0 % n_vis_chan;
        i64 current = -1;
        double sum = 0.0;
        for (i64 j = 0; j < nb; ++j) {
            const i64 i_chan = ch;
            if (++ch == n_vis_chan) ch = 0;
            const bool direct = s_.row[j] >= 0, conjugate = s_.row_conj[j] >= 0;
            if (!direct && !conjugate) continue;
            const i64 element = s_.plane[i_chan] * n_pol_g + 0;
            if (element != current) {
                if (current >= 0) store<double>(c_.sum_weight, current, sum);
                current = element;
                sum = load<double>(c_.sum_weight, element);
            }
            const double weight = s_.weight[j];
            if constexpr (!kTruncate) {
                sum = sum + 2.0 * weight;
            } else {
                if (direct) sum = sum + weight;
                if (conjugate) sum = sum + weight;
            }
        }
        if (current >= 0) store<double>(c_.sum_weight, current, sum);
    }

    // A band ticket: the cells of u rows [lo, hi) of every plane, in record
    // order, the direct cell before the conjugate one, weights.cpp:128-131,
    // 139-140, 147-148: g = (GridT)((double)g + w).
    void band(i64 nb, i64 lo, i64 hi) const {
        using GridT = std::conditional_t<kSingle, float, double>;
        void* const grid = c_.grid;
        const auto span = static_cast<std::uint64_t>(hi - lo);
        const auto add = [grid](i64 cell, double weight) {
            const GridT g = load<GridT>(grid, cell);
            store<GridT>(grid, cell, static_cast<GridT>(static_cast<double>(g) + weight));
        };
        for (i64 j = 0; j < nb; ++j) {
            if (static_cast<std::uint64_t>(s_.row[j] - lo) < span) add(s_.cell[j], s_.weight[j]);
            if (static_cast<std::uint64_t>(s_.row_conj[j] - lo) < span)
                add(s_.cell_conj[j], s_.weight[j]);
        }
    }

    const GridCall& c_;
    const Plan& p_;
    Scratch& s_;
    Stats& stats_;  // worker 0's
    std::atomic<i64> ticket_{0};
    std::atomic<bool> signalling_nan_{false};
    Barrier first_, second_;
};

// The call on its team: false when a thread could not be started, else true
// with `signalling_nan` set when the call's float32 data weights hold one
// (nothing written either way).
template <bool kSingle, bool kTruncate>
bool run_grid(const GridCall& c, const Plan& plan, Scratch& scratch, const Tuning& tuning,
              Stats& stats, bool& signalling_nan) {
    Gridder<kSingle, kTruncate> gridder(c, plan, scratch, stats);
    const bool ran = run_team(plan.threads, tuning.fail_thread_start,
                              [&gridder](int w) { gridder.worker(w); });
    signalling_nan = gridder.signalling_nan();
    return ran;
}

// ------------------------------------------------------------------ degrid

// The scratch of a degrid call, one allocation of degrid_scratch_bytes.
struct Slots {
    std::unique_ptr<unsigned char[]> memory;
    i64 bytes = 0;
    double* scale_u = nullptr;  // n_vis_chan
    double* scale_v = nullptr;  // n_vis_chan
    i64* plane = nullptr;       // n_vis_chan: chan_map
    i64* pol = nullptr;         // n_pol_out: pol_map
};

bool allocate(Slots& s, i64 n_vis_chan, i64 n_pol_out, bool fail) {
    s.bytes = degrid_scratch_bytes(n_vis_chan, n_pol_out);
    if (fail) return false;
    s.memory.reset(new (std::nothrow) unsigned char[static_cast<std::size_t>(s.bytes)]);
    if (!s.memory) return false;
    unsigned char* at = s.memory.get();
    s.scale_u = reinterpret_cast<double*>(at);
    s.scale_v = s.scale_u + n_vis_chan;
    s.plane = reinterpret_cast<i64*>(s.scale_v + n_vis_chan);
    s.pol = s.plane + n_vis_chan;
    return true;
}

// The samples [s0, s1) of a degrid call, weights.cpp:205-279; kSingle: a
// float32 grid. Each written element is written once, with its final value
// (the reference writes the natural weight first and may overwrite it).
template <bool kSingle, bool kTruncate>
void degrid_range(const DegridCall& c, const Slots& s, i64 s0, i64 s1) {
    using GridT = std::conditional_t<kSingle, float, double>;
    const int m_u = static_cast<int>(c.m_u), m_v = static_cast<int>(c.m_v);
    const int uv_center_u = m_u / 2;  // :179-180
    const int uv_center_v = m_v / 2;
    const i64 grid_pol_stride = static_cast<i64>(m_u) * m_v;  // :183-186
    const i64 grid_chan_stride = c.n_pol_g * grid_pol_stride;
    const i64 briggs_plane_stride = c.n_chan_g * c.n_pol_g;  // :189-190
    const i64 n_vis_chan = c.n_vis_chan, n_pol = c.n_pol, n_pol_out = c.n_pol_out;
    i64 tb = s0 / n_vis_chan, ch = s0 % n_vis_chan;
    for (i64 sample = s0; sample < s1; ++sample) {
        const i64 i_tb = tb, i_chan = ch;
        if (++ch == n_vis_chan) {
            ch = 0;
            ++tb;
        }
        // :220-243
        const double u = load<double>(c.uvw, i_tb * 3 + 0) * s.scale_u[i_chan];
        const double v = load<double>(c.uvw, i_tb * 3 + 1) * s.scale_v[i_chan];
        if (std::isnan(u) || std::isnan(v)) continue;
        const double u_pos = u + uv_center_u;
        const double v_pos = v + uv_center_v;
        double u_center, v_center;
        if constexpr (kTruncate) {
            u_center = std::trunc(u_pos);
            v_center = std::trunc(v_pos);
            if (u_center <= 0 || u_center >= m_u) continue;
            if (v_center <= 0 || v_center >= m_v) continue;
        } else {
            u_center = std::floor(u_pos + 0.5);
            v_center = std::floor(v_pos + 0.5);
            const double u_center_conj = std::floor(-u + uv_center_u + 0.5);
            const double v_center_conj = std::floor(-v + uv_center_v + 0.5);
            if (u_center < 0 || u_center >= m_u) continue;
            if (v_center < 0 || v_center >= m_v) continue;
            if (u_center_conj < 0 || u_center_conj >= m_u) continue;
            if (v_center_conj < 0 || v_center_conj >= m_v) continue;
        }
        const i64 u_center_indx = static_cast<i64>(u_center);
        const i64 v_center_indx = static_cast<i64>(v_center);
        const i64 a_chan = s.plane[i_chan];
        const i64 cell = a_chan * grid_chan_stride + u_center_indx * m_v + v_center_indx;
        // :250-278
        for (i64 i_pol = 0; i_pol < n_pol_out; ++i_pol) {
            const i64 a_pol = s.pol[i_pol];
            const i64 wt_idx = sample * n_pol + i_pol;
            const double natural_weight = load_weight(c.data_weight, c.weights_type, wt_idx);
            double value = natural_weight;
            if (!(std::isnan(natural_weight) || natural_weight == 0.0)) {
                const double gij =
                    static_cast<double>(load<GridT>(c.grid, cell + a_pol * grid_pol_stride));
                if (!(std::isnan(gij) || gij == 0.0)) {
                    const double briggs_a =
                        load<double>(c.briggs_factors, 0 * briggs_plane_stride + a_chan * c.n_pol_g + a_pol);
                    const double briggs_b =
                        load<double>(c.briggs_factors, 1 * briggs_plane_stride + a_chan * c.n_pol_g + a_pol);
                    value = natural_weight / (briggs_a * gij + briggs_b);
                }
            }
            store<double>(c.imaging_weight, wt_idx, value);
        }
    }
}

// The call on its team, as run_grid: a float32 data-weight array is first
// scanned for a signalling NaN, each worker its equal part, then the team
// waits at a barrier, so that none writes when any found one.
template <bool kSingle, bool kTruncate>
bool run_degrid(const DegridCall& c, const Slots& slots, int threads, int fail_start,
                Stats& stats, bool& signalling_nan) {
    const i64 n = c.n_time * c.n_baseline * c.n_vis_chan;
    std::atomic<i64> next{0};
    std::atomic<bool> found{false};
    Barrier scanned(threads);
    const bool ran = run_team(threads, fail_start, [&](int w) {
        if (c.weights_type == Element::float32) {
            const i64 t0 = now_ns();
            const Part part(n * c.n_pol, w, threads);
            if (any_signalling_nan(c.data_weight + 4 * part.first, part.last - part.first))
                found.store(true, std::memory_order_relaxed);
            if (threads > 1) scanned.wait([] {});
            if (w == 0) stats.scan_ns = now_ns() - t0;
            if (found.load(std::memory_order_relaxed)) return;
        }
        const i64 t0 = now_ns();
        for (;;) {
            const i64 first = next.fetch_add(kDegridChunk, std::memory_order_relaxed);
            if (first >= n) break;
            degrid_range<kSingle, kTruncate>(c, slots, first, min64(n, first + kDegridChunk));
        }
        if (w == 0) stats.phase_b_ns = now_ns() - t0;
    });
    signalling_nan = found.load(std::memory_order_relaxed);
    return ran;
}

}  // namespace

bool any_signalling_nan(const unsigned char* data, i64 n) noexcept {
    // In steps of 4,096 words (an early end), each a branch-free pass that
    // the compiler vectorizes: |bits| in [0x7F800001, 0x7FBFFFFF].
    constexpr i64 kStep = 4096;
    for (i64 i0 = 0; i0 < n; i0 += kStep) {
        const i64 i1 = min64(n, i0 + kStep);
        std::uint32_t found = 0;
        for (i64 i = i0; i < i1; ++i) {
            const std::uint32_t magnitude = load<std::uint32_t>(data, i) & 0x7FFFFFFFu;
            found |= static_cast<std::uint32_t>(magnitude - 0x7F800001u < 0x003FFFFFu);
        }
        if (found != 0) return true;
    }
    return false;
}

bool any_signalling_nan_parallel(const unsigned char* data, i64 n) noexcept {
    const int threads = thread_count(0, n >> 5, true);  // one thread per 2^20 words
    std::atomic<bool> found{false};
    const bool ran = run_team(threads, 0, [&](int w) {
        const Part part(n, w, threads);
        if (any_signalling_nan(data + 4 * part.first, part.last - part.first))
            found.store(true, std::memory_order_relaxed);
    });
    return ran ? found.load(std::memory_order_relaxed) : any_signalling_nan(data, n);
}

i64 block_length(i64 n) {
    return min64(n, i64{1} << 16);
}

int thread_count(int requested, i64 n, bool work_cap) {
    i64 threads = requested;
    if (threads <= 0) {
        const unsigned hardware = std::thread::hardware_concurrency();
        threads = hardware > 0 ? static_cast<i64>(hardware) : 1;
    }
    threads = min64(threads, available_cpus());
    if (work_cap) threads = min64(threads, max64(1, n >> 15));
    return static_cast<int>(threads);
}

i64 histogram_bin(i64 m_u, int threads) {
    return max64(1, (static_cast<i64>(threads) * m_u + 65535) / 65536);
}

i64 grid_scratch_bytes(i64 block, i64 n_vis_chan, i64 m_u, int threads, int bands_per_thread) {
    const i64 gb = histogram_bin(m_u, threads);
    const i64 bins = (m_u + gb - 1) / gb;
    const i64 T = threads;
    return 24 * n_vis_chan + block * kRecordBytes + (T + 1) * 4 * bins +
           8 * (bands_per_thread * T + 1) + 8 * T;
}

Path grid_call(const GridCall& call, const Tuning& tuning, Stats* stats) noexcept {
    Stats local;
    Stats& st = stats != nullptr ? *stats : local;
    st = Stats{};
    st.threads = 1;
    const i64 n = call.n_time * call.n_baseline * call.n_vis_chan;
    if (n <= 0) return Path::fast;  // weights.cpp:58-65: nothing to add
    Plan plan;
    plan.threads = thread_count(call.threads, n, tuning.work_cap);
    plan.block = tuning.block > 0 ? min64(n, tuning.block) : block_length(n);
    plan.k = tuning.bands_per_thread;
    plan.bands = plan.threads == 1 ? 1 : plan.k * plan.threads;
    plan.bin = histogram_bin(call.m_u, plan.threads);
    plan.bins = (call.m_u + plan.bin - 1) / plan.bin;
    st.threads = plan.threads;
    st.block = plan.block;
    st.bands = plan.bands;
    Scratch scratch;
    if (!allocate(scratch, plan, call.n_vis_chan, call.m_u, tuning.fail_alloc)) {
        st.decline = Decline::scratch;
        return Path::declined;
    }
    st.scratch_bytes = scratch.bytes;
    channels(call.frequency_coord, call.chan_map, call.n_vis_chan, call.delta_l, call.delta_m,
             call.m_u, call.m_v, scratch.scale_u, scratch.scale_v, scratch.plane);
    const bool single = call.grid_type == Element::float32;
    bool ran, signalling_nan = false;
    if (call.truncate) {
        ran = single ? run_grid<true, true>(call, plan, scratch, tuning, st, signalling_nan)
                     : run_grid<false, true>(call, plan, scratch, tuning, st, signalling_nan);
    } else {
        ran = single ? run_grid<true, false>(call, plan, scratch, tuning, st, signalling_nan)
                     : run_grid<false, false>(call, plan, scratch, tuning, st, signalling_nan);
    }
    if (!ran || signalling_nan) {
        st.decline = ran ? Decline::signalling_nan : Decline::thread_start;
        return Path::declined;
    }
    return Path::fast;
}

i64 degrid_scratch_bytes(i64 n_vis_chan, i64 n_pol_out) {
    return 24 * n_vis_chan + 8 * n_pol_out;
}

Path degrid_call(const DegridCall& call, const Tuning& tuning, Stats* stats) noexcept {
    Stats local;
    Stats& st = stats != nullptr ? *stats : local;
    st = Stats{};
    st.threads = 1;
    st.block = kDegridChunk;
    const i64 n = call.n_time * call.n_baseline * call.n_vis_chan;
    if (n <= 0) return Path::fast;  // nothing to write
    if (call.n_pol_out <= 0) {  // nothing to write, but the reference still copies the weights
        if (call.weights_type == Element::float32 &&
            any_signalling_nan(call.data_weight, n * call.n_pol)) {
            st.decline = Decline::signalling_nan;
            return Path::declined;
        }
        return Path::fast;
    }
    const int threads = thread_count(call.threads, n, tuning.work_cap);
    st.threads = threads;
    st.blocks = (n + kDegridChunk - 1) / kDegridChunk;
    Slots slots;
    if (!allocate(slots, call.n_vis_chan, call.n_pol_out, tuning.fail_alloc)) {
        st.decline = Decline::scratch;
        return Path::declined;
    }
    st.scratch_bytes = slots.bytes;
    channels(call.frequency_coord, call.chan_map, call.n_vis_chan, call.delta_l, call.delta_m,
             call.m_u, call.m_v, slots.scale_u, slots.scale_v, slots.plane);
    for (i64 p = 0; p < call.n_pol_out; ++p) slots.pol[p] = load<i64>(call.pol_map, p);
    const bool single = call.grid_type == Element::float32;
    const int fail = tuning.fail_thread_start;
    bool ran, signalling_nan = false;
    if (call.truncate) {
        ran = single ? run_degrid<true, true>(call, slots, threads, fail, st, signalling_nan)
                     : run_degrid<false, true>(call, slots, threads, fail, st, signalling_nan);
    } else {
        ran = single ? run_degrid<true, false>(call, slots, threads, fail, st, signalling_nan)
                     : run_degrid<false, false>(call, slots, threads, fail, st, signalling_nan);
    }
    if (!ran || signalling_nan) {
        st.decline = ran ? Decline::signalling_nan : Decline::thread_start;
        return Path::declined;
    }
    return Path::fast;
}

void fold_sums(const GridCall& call, const unsigned char* flags, i64 first, i64 n) noexcept {
    const i64 n_vis_chan = call.n_vis_chan, n_pol = call.n_pol, n_pol_g = call.n_pol_g;
    if (n <= 0 || n_vis_chan <= 0) return;
    i64 ch = first % n_vis_chan;
    i64 current = -1;
    double sum = 0.0;
    for (i64 i = 0; i < n; ++i) {
        const i64 i_chan = ch;
        if (++ch == n_vis_chan) ch = 0;
        const unsigned char flag = flags[i];
        if (flag == 0) continue;
        const i64 element = load<i64>(call.chan_map, i_chan) * n_pol_g + 0;
        if (element != current) {
            if (current >= 0) store<double>(call.sum_weight, current, sum);
            current = element;
            sum = load<double>(call.sum_weight, element);
        }
        const double weight =
            load_weight(call.data_weights, call.weights_type, (first + i) * n_pol);
        if (!call.truncate) {
            sum = sum + 2.0 * weight;  // weights.cpp:133
        } else {
            if (flag & 1) sum = sum + weight;  // :141
            if (flag & 2) sum = sum + weight;  // :149
        }
    }
    if (current >= 0) store<double>(call.sum_weight, current, sum);
}

}  // namespace weights_fast
