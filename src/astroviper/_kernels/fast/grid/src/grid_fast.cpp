// The fast gridder's driver (grid_fast.hpp): blocks of records, phase A,
// the row cuts, the normalization chain and the bands of phase B, the degrid
// driver, the team of threads of a call, and the choice of the instruction
// set. A generic unit: it includes the reference's kernel_lookup.hpp (read
// only) for the kernel values, which are then the reference's own.
//
// The arithmetic below mirrors the reference line by line; the comments cite
// gridders/anti_alias_grid_cpp/src/anti_alias_grid.cpp (grid.cpp),
// src/anti_alias_degrid.cpp (degrid.cpp) and include/kernel_lookup.hpp.

#include "grid_fast.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <thread>

#if defined(__linux__)
#include <sched.h>
#endif
#include <sys/mman.h>

#include "isa.hpp"
#include "kernel_lookup.hpp"
#include "strict_fp.hpp"

namespace grid_fast {

namespace {

constexpr double kLightSpeed = 299792458.0;  // grid.cpp:64

// Element `index` of an array of T at `base`, read by memcpy (any alignment).
template <typename T>
T load(const unsigned char* base, i64 index) {
    T value;
    std::memcpy(&value, base + index * static_cast<i64>(sizeof(T)), sizeof(T));
    return value;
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

i64 clamp64(i64 value, i64 lo, i64 hi) {
    return value < lo ? lo : (value > hi ? hi : value);
}

// ------------------------------------------------------------------ memory

// A call's scratch memory, allocated once and released when the call ends.
// One of kMappedBytes or more is mapped from the system and unmapped at the
// end, so that the call leaves nothing in malloc's heaps: glibc's malloc maps
// such a block itself at first, but when it frees the mapped block it raises
// its mmap threshold to the block's size, then serves the next calls' blocks
// (and every other allocation up to that size) from its heap and keeps them
// there, resident, as free memory after the call (about 1 MB per process,
// which made tests/component/test_node_task_memory.py's warmed run exceed its
// budget under grid=fast). A smaller one comes from operator new, which glibc
// never maps below its lowest threshold, 128 KiB.
constexpr std::size_t kMappedBytes = std::size_t(128) << 10;

class ScratchMemory {
public:
    ScratchMemory() = default;
    ScratchMemory(const ScratchMemory&) = delete;
    ScratchMemory& operator=(const ScratchMemory&) = delete;
    ~ScratchMemory() { release(); }

    // Allocates `bytes` (no exception): false if it cannot.
    bool allocate(std::size_t bytes) noexcept {
        release();
        if (bytes >= kMappedBytes) {
            void* mapped =
                mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mapped == MAP_FAILED) return false;
            data_ = static_cast<unsigned char*>(mapped);
        } else {
            data_ = new (std::nothrow) unsigned char[bytes];
            if (data_ == nullptr) return false;
        }
        bytes_ = bytes;
        return true;
    }

    unsigned char* get() const noexcept { return data_; }

private:
    void release() noexcept {
        if (data_ == nullptr) return;
        if (bytes_ >= kMappedBytes) {
            munmap(data_, bytes_);
        } else {
            delete[] data_;
        }
        data_ = nullptr;
        bytes_ = 0;
    }

    unsigned char* data_ = nullptr;
    std::size_t bytes_ = 0;
};

// ------------------------------------------------------------------ threads

// The polls of a waiting thread before it sleeps in std::atomic::wait (DESIGN
// section 4.3: about 40 microseconds), so that the threads of oversubscribed
// Dask workers do not burn their CPUs.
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
// releases them all by advancing the generation (the sense). Arrivals are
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
// thread and the others on threads started here, after every buffer of the
// call exists, and joined before this returns (no thread outlives the call).
// The started threads wait at the start barrier until the whole team is
// started; if a thread cannot be started (std::system_error or
// std::bad_alloc from its constructor, or the injected fault at worker
// fail_start), the barrier aborts: the started threads return without
// working, are joined, and the result is false, nothing having been done.
// work must not throw.
template <typename Work>
bool run_team(int threads, int fail_start, const Work& work) noexcept {
    if (threads <= 1) {
        work(0);
        return true;
    }
    std::unique_ptr<std::thread[]> team(new (std::nothrow) std::thread[threads - 1]);
    if (!team) return false;
    std::atomic<int> start{kClosed};
    int started = 0;
    for (int w = 1; w < threads; ++w) {
        if (w == fail_start) break;
        try {
            team[w - 1] = std::thread([&start, &work, w] {
                if (pass_start(start)) work(w);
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

// ------------------------------------------------------------------ gridder

// The shape of a gridder call's work: the threads T, the block length R, the
// bands per thread k and the bands N of a block (1 at T = 1), and the rows of
// a centre-histogram bin and the bins.
struct Plan {
    int threads = 1;
    i64 block = 0;
    i64 k = 2;
    i64 bands = 1;
    i64 bin = 1;
    i64 bins = 0;
};

// The scratch of a gridder call, one allocation of grid_scratch_bytes
// (DESIGN section 8): the per-channel uv scales; the records of one block of
// R samples, as structures of arrays (record j is sample block_start + j;
// uc[j] = -1 marks a record that adds nothing: its stencil is off the grid,
// or no polarization is live); and the row cuts' buffers. The 8-byte fields
// come first, then the 4-byte and the 1-byte ones.
struct Scratch {
    ScratchMemory memory;
    i64 bytes = 0;
    double* uv_scale_u = nullptr;  // n_chan
    double* uv_scale_v = nullptr;  // n_chan
    double* ku = nullptr;          // R x support: kernel values along u
    double* kv = nullptr;          // R x support: kernel values along v
    double* wr = nullptr;          // R x n_pol: vis.real * weight (uv: the weight)
    double* wi = nullptr;          // R x n_pol: vis.imag * weight (uv: the weight)
    double* term = nullptr;        // R x n_pol: weight, then weight * norm
    i64* tc = nullptr;             // R: the plane index without the polarization
    double* work = nullptr;        // m' + 1: a block's cumulative row work, by row bin
    i64* cuts = nullptr;           // k T + 1: the bands' first rows, then m_u
    std::int32_t* uc = nullptr;    // R: the stencil centre along u, or -1
    std::int32_t* vc = nullptr;    // R: the stencil centre along v
    std::int32_t* hist = nullptr;  // T x m': each worker's live (sample, pol) counts by centre bin
    std::int32_t* touched = nullptr;  // 2 (k T + 1): each worker's first and last touched bin
    std::uint8_t* live = nullptr;  // R x n_pol: the reference's liveness
};

// Allocates the scratch (ScratchMemory): false if it cannot (or `fail`).
bool allocate(Scratch& s, const Plan& p, int support, i64 n_pol, i64 n_chan, i64 m_u, bool fail) {
    s.bytes = grid_scratch_bytes(p.block, support, n_pol, n_chan, m_u, p.threads,
                                 static_cast<int>(p.k));
    if (fail) return false;
    if (!s.memory.allocate(static_cast<std::size_t>(s.bytes))) return false;
    unsigned char* at = s.memory.get();
    auto take = [&at](i64 bytes) {
        unsigned char* here = at;
        at += bytes;
        return here;
    };
    const i64 R = p.block, T = p.threads, cut_entries = p.k * T + 1;
    s.uv_scale_u = reinterpret_cast<double*>(take(8 * n_chan));
    s.uv_scale_v = reinterpret_cast<double*>(take(8 * n_chan));
    s.ku = reinterpret_cast<double*>(take(8 * R * support));
    s.kv = reinterpret_cast<double*>(take(8 * R * support));
    s.wr = reinterpret_cast<double*>(take(8 * R * n_pol));
    s.wi = reinterpret_cast<double*>(take(8 * R * n_pol));
    s.term = reinterpret_cast<double*>(take(8 * R * n_pol));
    s.tc = reinterpret_cast<i64*>(take(8 * R));
    s.work = reinterpret_cast<double*>(take(8 * (p.bins + 1)));
    s.cuts = reinterpret_cast<i64*>(take(8 * cut_entries));
    s.uc = reinterpret_cast<std::int32_t*>(take(4 * R));
    s.vc = reinterpret_cast<std::int32_t*>(take(4 * R));
    s.hist = reinterpret_cast<std::int32_t*>(take(4 * T * p.bins));
    s.touched = reinterpret_cast<std::int32_t*>(take(8 * cut_entries));  // 2 T of them used
    s.live = reinterpret_cast<std::uint8_t*>(take(R * n_pol));
    return true;
}

// What a gridder call adds: the visibilities times the weights (anti_alias_grid,
// complex128 or complex64 visibilities) or the weights (uv sampling).
enum class Source { vis128, vis64, weight };

// One anti_alias_grid or anti_alias_grid_uv_sampling call on its team;
// kSingle: a complex64 grid. worker(w) is worker w's whole part of the call.
template <bool kSingle, Source kSource>
class Gridder {
public:
    Gridder(const GridCall& call, const Kernels& kernels, const Plan& plan, Scratch& scratch,
            Stats& stats)
        : c_(call),
          k_(kernels),
          p_(plan),
          s_(scratch),
          stats_(stats),
          first_(plan.threads),
          second_(plan.threads) {
        s_.cuts[0] = 0;
        s_.cuts[p_.bands] = c_.m_u;  // N = 1: the one band, whole
        if (p_.threads > 1) {
            std::memset(s_.hist, 0, static_cast<std::size_t>(4 * p_.threads * p_.bins));
        }
    }

    // Every block in order: phase A on the worker's part of the block; the
    // first barrier, whose completion cuts the rows into bands; the tickets of
    // phase B; the second barrier (none after the last block).
    void worker(int w) {
        const i64 n = c_.n_time * c_.n_baseline * c_.n_chan;
        const i64 R = p_.block;
        for (i64 b0 = 0; b0 < n; b0 += R) {
            const i64 nb = min64(R, n - b0);
            const i64 t0 = now_ns();
            phase_a(w, b0, nb);
            const i64 t1 = now_ns();
            first_.wait([this] {
                if (p_.bands > 1) cut();
                ticket_.store(0, std::memory_order_relaxed);
            });
            i64 norm_ns = 0, band_ns = 0;
            for (;;) {
                const i64 q = ticket_.fetch_add(1, std::memory_order_relaxed);
                if (q > p_.bands) break;
                const i64 start = now_ns();
                if (q == 0) {
                    normalization(nb);
                    norm_ns += now_ns() - start;
                } else {
                    band(nb, static_cast<int>(s_.cuts[q - 1]), static_cast<int>(s_.cuts[q]));
                    band_ns += now_ns() - start;
                }
            }
            if (w == 0) {
                stats_.phase_a_ns += t1 - t0;
                stats_.norm_ns += norm_ns;
                stats_.phase_b_ns += band_ns;
                stats_.blocks += 1;
            }
            if (b0 + R < n) second_.wait([] {});
        }
    }

private:
    // Phase A of worker w on its equal part [j0, j1) of the block
    // [b0, b0 + nb): the records, in key order, and (T > 1) the worker's
    // counts of live (sample, pol) pairs by centre bin and its first and last
    // touched bin.
    void phase_a(int w, i64 b0, i64 nb) {
        const int S = c_.support;
        const int support_center = S / 2;  // grid.cpp:75-77
        const int m_u = static_cast<int>(c_.m_u), m_v = static_cast<int>(c_.m_v);
        const int uv_center_u = m_u / 2, uv_center_v = m_v / 2;
        const i64 n_pol = c_.n_pol;
        const int T = p_.threads;
        const bool count = T > 1;
        std::int32_t* const hist = s_.hist + w * p_.bins;
        i64 lo = p_.bins, hi = -1;
        const i64 j0 = nb * w / T, j1 = nb * (w + 1) / T;
        // the live records waiting for their stencil sums, at most 16
        i64 lanes[16];
        int waiting = 0;
        i64 tb = (b0 + j0) / c_.n_chan;  // flat (time, baseline)
        i64 ch = (b0 + j0) % c_.n_chan;
        for (i64 j = j0; j < j1; ++j) {
            s_.uc[j] = -1;
            const i64 s = b0 + j;
            const i64 i_tb = tb, i_chan = ch;
            if (++ch == c_.n_chan) {
                ch = 0;
                ++tb;
            }
            // grid.cpp:122-146: the position, its centre and the bounds tests in double
            const double u = load<double>(c_.uvw, i_tb * 3 + 0) * s_.uv_scale_u[i_chan];
            const double v = load<double>(c_.uvw, i_tb * 3 + 1) * s_.uv_scale_v[i_chan];
            if (std::isnan(u) || std::isnan(v)) continue;
            const double u_pos = u + uv_center_u;
            const double v_pos = v + uv_center_v;
            const double u_center = std::floor(u_pos + 0.5);
            const double v_center = std::floor(v_pos + 0.5);
            if (u_center + support_center >= m_u) continue;
            if (v_center + support_center >= m_v) continue;
            if (u_center - support_center < 0) continue;
            if (v_center - support_center < 0) continue;
            // each polarization's terms and liveness
            int live = 0;
            for (i64 p = 0; p < n_pol; ++p) {
                const i64 at = s * n_pol + p;
                const double weight = load<double>(c_.weight, at);
                double wr = weight, wi = weight;
                bool is_live;
                if constexpr (kSource == Source::weight) {
                    // grid.cpp:341-343: the weight, unless NaN or zero
                    is_live = !(std::isnan(weight) || weight == 0.0);
                } else {
                    // grid.cpp:158-165: vis * weight componentwise, unless a part is NaN or
                    // both are zero. A complex64 visibility (U3) is widened exactly, as
                    // NumPy's complex64 -> complex128 cast of the reference's copy.
                    if constexpr (kSource == Source::vis64) {
                        wr = static_cast<double>(load<float>(c_.vis, 2 * at)) * weight;
                        wi = static_cast<double>(load<float>(c_.vis, 2 * at + 1)) * weight;
                    } else {
                        wr = load<double>(c_.vis, 2 * at) * weight;
                        wi = load<double>(c_.vis, 2 * at + 1) * weight;
                    }
                    is_live = !(std::isnan(wr) || std::isnan(wi)) && !(wr == 0.0 && wi == 0.0);
                }
                s_.wr[j * n_pol + p] = wr;
                s_.wi[j * n_pol + p] = wi;
                s_.term[j * n_pol + p] = weight;
                s_.live[j * n_pol + p] = is_live ? 1 : 0;
                live += is_live ? 1 : 0;
            }
            if (live == 0) continue;
            // grid.cpp:148-154: the reference's kernel values
            const int u_center_indx = static_cast<int>(u_center);
            const int v_center_indx = static_cast<int>(v_center);
            anti_alias::stencil_kernel_values(c_.cgk_1D, S, c_.oversampling, c_.interpolation,
                                              u_center_indx - u_pos, s_.ku + j * S);
            anti_alias::stencil_kernel_values(c_.cgk_1D, S, c_.oversampling, c_.interpolation,
                                              v_center_indx - v_pos, s_.kv + j * S);
            s_.uc[j] = u_center_indx;
            s_.vc[j] = v_center_indx;
            const i64 a_time = load<i64>(c_.time_map, i_tb / c_.n_baseline);
            s_.tc[j] = (a_time * c_.m_chan + load<i64>(c_.frequency_map, i_chan)) * c_.m_pol;
            if (count) {
                const i64 bin = u_center_indx / p_.bin;
                hist[bin] += live;
                lo = min64(lo, bin);
                hi = max64(hi, bin);
            }
            lanes[waiting++] = j;
            if (waiting == 16) {
                terms(lanes, waiting);
                waiting = 0;
            }
        }
        if (waiting > 0) terms(lanes, waiting);
        if (count) {
            s_.touched[2 * w] = static_cast<std::int32_t>(lo);
            s_.touched[2 * w + 1] = static_cast<std::int32_t>(hi);
        }
    }

    // The first barrier's completion (T > 1): the block's u rows cut into N
    // bands of about equal work. The live (sample, pol) pairs of centre bin b
    // add S cells to each of the S rows [b gb - S/2, b gb - S/2 + S) (as if
    // every centre of the bin were its first; exact for gb = 1); a sweep over
    // the touched bins only integrates that row work by row bin into the
    // cumulative work[], and band q - 1 ends at the first row bin whose
    // cumulative work reaches q / N of the total. Then the touched bins are
    // zeroed for the next block. The cuts change no bits: they only decide
    // which thread applies which rows.
    void cut() {
        const int T = p_.threads;
        const i64 N = p_.bands, g = p_.bin, bins = p_.bins;
        const i64 m_u = c_.m_u, S = c_.support, sc = S / 2;
        i64* const cuts = s_.cuts;
        i64 lo = bins, hi = -1;
        for (int w = 0; w < T; ++w) {
            lo = min64(lo, s_.touched[2 * w]);
            hi = max64(hi, s_.touched[2 * w + 1]);
        }
        const auto first_row = [&](i64 b) { return clamp64(b * g - sc, 0, m_u); };
        const auto end_row = [&](i64 b) { return clamp64(b * g - sc + S, 0, m_u); };
        const auto pairs = [&](i64 b) {
            double sum = 0.0;
            for (int w = 0; w < T; ++w) sum += static_cast<double>(s_.hist[w * bins + b]);
            return sum;
        };
        for (i64 q = 1; q < N; ++q) cuts[q] = 0;  // no work: everything in the last band
        const i64 r_lo = hi >= lo ? first_row(lo) : 0;
        const i64 r_hi = hi >= lo ? end_row(hi) : 0;
        if (r_hi > r_lo) {
            constexpr i64 kNever = INT64_MAX;
            const i64 rb_lo = r_lo / g, rb_hi = (r_hi - 1) / g;
            double rate = 0.0, total = 0.0;  // cells per row; cells so far
            i64 add = lo, drop = lo, x = r_lo;  // the next bin to start, to end; the row reached
            for (i64 rb = rb_lo; rb <= rb_hi; ++rb) {
                const i64 end = min64((rb + 1) * g, r_hi);
                for (;;) {
                    const i64 start_at = add <= hi ? first_row(add) : kNever;
                    const i64 end_at = drop < add ? end_row(drop) : kNever;
                    const i64 at = min64(start_at, end_at);
                    if (at > x) {
                        const i64 to = min64(at, end);
                        total += rate * static_cast<double>(to - x);
                        x = to;
                        if (x == end) break;
                    }
                    if (end_at <= start_at) {
                        rate -= static_cast<double>(S) * pairs(drop++);
                    } else {
                        rate += static_cast<double>(S) * pairs(add++);
                    }
                }
                s_.work[rb - rb_lo] = total;
            }
            const i64 last = rb_hi - rb_lo;
            i64 i = 0;
            for (i64 q = 1; q < N; ++q) {
                const double goal = total * static_cast<double>(q) / static_cast<double>(N);
                while (i < last && s_.work[i] < goal) ++i;
                cuts[q] = max64(cuts[q - 1], min64(m_u, (rb_lo + i) * g));
            }
        }
        for (int w = 0; w < T; ++w) {
            std::int32_t* const hist = s_.hist + w * bins;
            for (i64 b = s_.touched[2 * w]; b <= s_.touched[2 * w + 1]; ++b) hist[b] = 0;
        }
    }

    // Ticket 0: the block's normalization chain, grid.cpp:196, in key order.
    void normalization(i64 nb) const {
        const i64 n_pol = c_.n_pol;
        for (i64 j = 0; j < nb; ++j) {
            if (s_.uc[j] < 0) continue;
            for (i64 p = 0; p < n_pol; ++p) {
                if (!s_.live[j * n_pol + p]) continue;
                double* x = c_.normalization + s_.tc[j] + load<i64>(c_.pol_map, p);
                *x = *x + s_.term[j * n_pol + p];
            }
        }
    }

    // A band ticket: phase B on the u rows [lo, hi) of every plane,
    // grid.cpp:176-194 (uv sampling: 354-378), the records in order, each live
    // polarization in order, the rows in order.
    void band(i64 nb, int lo, int hi) const {
        const int S = c_.support, support_center = S / 2;
        constexpr i64 cell = kSingle ? 8 : 16;
        void (*const kernel)(const RowVisit&) =
            kSource == Source::weight ? (kSingle ? k_.rows_uv_c64 : k_.rows_uv_c128)
                                      : (kSingle ? k_.rows_c64 : k_.rows_c128);
        unsigned char* const grid = static_cast<unsigned char*>(c_.grid);
        const i64 plane = c_.m_u * c_.m_v;
        RowVisit visit;
        visit.plane_bytes = plane * cell;
        visit.row_bytes = c_.m_v * cell;
        visit.pol_map = c_.pol_map;
        visit.n_pol = static_cast<int>(c_.n_pol);
        visit.support = S;
        for (i64 j = 0; j < nb; ++j) {
            const int uc = s_.uc[j];
            if (uc < 0) continue;
            const int r0 = uc - support_center;
            const int a = r0 > lo ? r0 : lo;
            const int b = r0 + S < hi ? r0 + S : hi;
            if (a >= b) continue;
            visit.first = grid + (s_.tc[j] * plane + static_cast<i64>(a) * c_.m_v +
                                  (s_.vc[j] - support_center)) *
                                     cell;
            visit.live = s_.live + j * c_.n_pol;
            visit.wr = s_.wr + j * c_.n_pol;
            visit.wi = s_.wi + j * c_.n_pol;
            visit.ku = s_.ku + j * S + (a - r0);
            visit.rows = b - a;
            visit.kv = s_.kv + j * S;
            kernel(visit);
        }
    }

    // The normalization terms of the waiting live records: weight * norm
    // (grid.cpp:196, 380), norm their stencil sum (grid.cpp:176-193). Lanes past
    // `count` repeat the first record; their sums are not used.
    void terms(const i64* lanes, int count) {
        const int S = c_.support;
        const double* ku[16];
        const double* kv[16];
        for (int q = 0; q < 16; ++q) {
            const i64 j = lanes[q < count ? q : 0];
            ku[q] = s_.ku + j * S;
            kv[q] = s_.kv + j * S;
        }
        double sums[16];
        k_.stencil_sums16(ku, kv, S, sums);
        for (int q = 0; q < count; ++q) {
            double* term = s_.term + lanes[q] * c_.n_pol;
            for (i64 p = 0; p < c_.n_pol; ++p) term[p] = term[p] * sums[q];
        }
    }

    const GridCall& c_;
    const Kernels& k_;
    const Plan& p_;
    Scratch& s_;
    Stats& stats_;  // worker 0's
    std::atomic<i64> ticket_{0};
    Barrier first_, second_;
};

// grid.cpp:69-73 (degrid.cpp:35-39): the per-channel uv scales.
void uv_scales(const unsigned char* frequency_coord, i64 n_chan, double delta_l, double delta_m,
               i64 m_u64, i64 m_v64, double* scale_u, double* scale_v) {
    const int m_u = static_cast<int>(m_u64), m_v = static_cast<int>(m_v64);
    for (i64 i = 0; i < n_chan; ++i) {
        const double f = load<double>(frequency_coord, i);
        scale_u[i] = -(f * delta_l * m_u) / kLightSpeed;
        scale_v[i] = -(f * delta_m * m_v) / kLightSpeed;
    }
}

template <bool kSingle, Source kSource>
bool run_grid(const GridCall& c, const Kernels& kernels, const Plan& plan, Scratch& scratch,
              const Tuning& tuning, Stats& stats) {
    Gridder<kSingle, kSource> gridder(c, kernels, plan, scratch, stats);
    return run_team(plan.threads, tuning.fail_thread_start,
                    [&gridder](int w) { gridder.worker(w); });
}

// A gridder call of either entry: its plan and scratch, then its team for its
// grid and source element types.
Path run_gridder(const GridCall& call, Source source, const Tuning& tuning, Stats* stats) noexcept {
    Stats local;
    Stats& st = stats != nullptr ? *stats : local;
    st = Stats{};
    st.threads = 1;
    const i64 n = call.n_time * call.n_baseline * call.n_chan;
    if (n <= 0 || call.n_pol <= 0) return Path::fast;  // grid.cpp:201-203: nothing to add
    Plan plan;
    plan.threads = thread_count(call.threads, n, call.n_pol, call.support, tuning.work_cap);
    plan.block = tuning.block > 0 ? min64(n, tuning.block)
                                  : block_length(n, call.support, call.n_pol);
    plan.k = tuning.bands_per_thread;
    plan.bands = plan.threads == 1 ? 1 : plan.k * plan.threads;
    plan.bin = histogram_bin(call.m_u, plan.threads);
    plan.bins = (call.m_u + plan.bin - 1) / plan.bin;
    st.threads = plan.threads;
    st.block = plan.block;
    st.bands = plan.bands;
    Scratch scratch;
    if (!allocate(scratch, plan, call.support, call.n_pol, call.n_chan, call.m_u,
                  tuning.fail_alloc)) {
        st.decline = Decline::scratch;
        return Path::declined;
    }
    st.scratch_bytes = scratch.bytes;
    uv_scales(call.frequency_coord, call.n_chan, call.delta_l, call.delta_m, call.m_u, call.m_v,
              scratch.uv_scale_u, scratch.uv_scale_v);
    const Kernels& k = kernels();
    const bool single = call.grid_type == Element::complex64;
    bool ran = false;
    switch (source) {
        case Source::vis128:
            ran = single ? run_grid<true, Source::vis128>(call, k, plan, scratch, tuning, st)
                         : run_grid<false, Source::vis128>(call, k, plan, scratch, tuning, st);
            break;
        case Source::vis64:
            ran = single ? run_grid<true, Source::vis64>(call, k, plan, scratch, tuning, st)
                         : run_grid<false, Source::vis64>(call, k, plan, scratch, tuning, st);
            break;
        case Source::weight:
            ran = single ? run_grid<true, Source::weight>(call, k, plan, scratch, tuning, st)
                         : run_grid<false, Source::weight>(call, k, plan, scratch, tuning, st);
            break;
    }
    if (!ran) {
        st.decline = Decline::thread_start;
        return Path::declined;
    }
    return Path::fast;
}

// ------------------------------------------------------------------ degrid

// The scratch of a degrid call, one allocation of degrid_scratch_bytes: the
// per-channel uv scales, then for each worker a region of kDegridGroup slots
// (16 * support + n_pol + 64 bytes each) holding its group's fields, as
// structures of arrays, from the region's first 8-byte boundary (the region's
// unused 48 bytes per slot leave room for it).
struct Slots {
    ScratchMemory memory;
    i64 bytes = 0;
    i64 region = 0;                // bytes per worker
    double* uv_scale_u = nullptr;  // n_chan
    double* uv_scale_v = nullptr;  // n_chan
};

// A worker's group slots in its region.
struct Group {
    double* ku;          // kDegridGroup x support
    double* kv;          // kDegridGroup x support
    i64* first;          // kDegridGroup: the stencil's first cell in plane pol_map = 0
    i64* sample;         // kDegridGroup: the flat sample index
    std::uint8_t* live;  // kDegridGroup x n_pol: the reference's liveness
};

// Allocates the scratch of degrid_scratch_bytes for `workers` (ScratchMemory):
// false if it cannot (or `fail`).
bool allocate(Slots& s, int support, i64 n_pol, i64 n_chan, int workers, bool fail) {
    s.bytes = degrid_scratch_bytes(support, n_pol, n_chan, workers);
    s.region = kDegridGroup * (16 * static_cast<i64>(support) + n_pol + 64);
    if (fail) return false;
    if (!s.memory.allocate(static_cast<std::size_t>(s.bytes))) return false;
    s.uv_scale_u = reinterpret_cast<double*>(s.memory.get());
    s.uv_scale_v = s.uv_scale_u + n_chan;
    return true;
}

Group group_of(const Slots& s, int w, int support, i64 n_chan) {
    constexpr i64 G = kDegridGroup;
    const i64 offset = (16 * n_chan + w * s.region + 7) / 8 * 8;
    unsigned char* at = s.memory.get() + offset;
    auto take = [&at](i64 bytes) {
        unsigned char* here = at;
        at += bytes;
        return here;
    };
    Group g;
    g.ku = reinterpret_cast<double*>(take(8 * G * support));
    g.kv = reinterpret_cast<double*>(take(8 * G * support));
    g.first = reinterpret_cast<i64*>(take(8 * G));
    g.sample = reinterpret_cast<i64*>(take(8 * G));
    g.live = reinterpret_cast<std::uint8_t*>(at);  // G * n_pol bytes
    return g;
}

// One degrid call (degrid.cpp:64-160) on its team; kVisSingle: complex64
// visibilities. The workers claim chunks of kDegridChunk samples from one
// counter; in each chunk the samples are taken in key order: the centre test,
// each polarization's liveness from its current visibility, and for a sample
// with a live polarization its kernel values and cells in the next slot of
// the worker's group. A full group, and the chunk's last one, runs the ISA
// routine, which writes only the group's own visibilities.
template <bool kVisSingle>
bool run_degrid(const DegridCall& c, void (*kernel)(const DegridGroup&), const Slots& slots,
                int threads, int fail_start, Stats& stats) {
    const int S = c.support;
    const int support_center = S / 2;  // degrid.cpp:41-43
    const int m_u = static_cast<int>(c.m_u), m_v = static_cast<int>(c.m_v);
    const int uv_center_u = m_u / 2, uv_center_v = m_v / 2;
    const i64 n_pol = c.n_pol;
    const i64 plane = c.m_u * c.m_v;
    const i64 n = c.n_time * c.n_baseline * c.n_chan;
    const i64 chunks = (n + kDegridChunk - 1) / kDegridChunk;
    stats.block = kDegridChunk;
    stats.blocks = chunks;
    const auto* vis = static_cast<const unsigned char*>(c.vis);
    std::atomic<i64> next{0};
    const auto work = [&](int w) {
        const i64 t0 = now_ns();
        const Group slot = group_of(slots, w, S, c.n_chan);
        DegridGroup group;
        group.grid = static_cast<const unsigned char*>(c.grid);
        group.plane_cells = plane;
        group.row_cells = c.m_v;
        group.pol_map = c.pol_map;
        group.vis = static_cast<unsigned char*>(c.vis);
        group.n_pol = static_cast<int>(n_pol);
        group.support = S;
        group.ku = slot.ku;
        group.kv = slot.kv;
        group.first = slot.first;
        group.sample = slot.sample;
        group.live = slot.live;
        for (;;) {
            const i64 chunk = next.fetch_add(1, std::memory_order_relaxed);
            if (chunk >= chunks) break;
            const i64 s0 = chunk * kDegridChunk, s1 = min64(n, s0 + kDegridChunk);
            int count = 0;
            for (i64 s = s0; s < s1; ++s) {
                const i64 i_tb = s / c.n_chan, i_chan = s % c.n_chan;
                // degrid.cpp:78-102: the position, its centre and the bounds tests in double
                const double u = load<double>(c.uvw, i_tb * 3 + 0) * slots.uv_scale_u[i_chan];
                const double v = load<double>(c.uvw, i_tb * 3 + 1) * slots.uv_scale_v[i_chan];
                if (std::isnan(u) || std::isnan(v)) continue;
                const double u_pos = u + uv_center_u;
                const double v_pos = v + uv_center_v;
                const double u_center = std::floor(u_pos + 0.5);
                const double v_center = std::floor(v_pos + 0.5);
                if (u_center + support_center >= m_u) continue;
                if (v_center + support_center >= m_v) continue;
                if (u_center - support_center < 0) continue;
                if (v_center - support_center < 0) continue;
                // degrid.cpp:117-122: a polarization is live unless its current
                // visibility, widened to double, has a NaN part
                int live = 0;
                for (i64 p = 0; p < n_pol; ++p) {
                    const i64 at = 2 * (s * n_pol + p);
                    double re, im;
                    if constexpr (kVisSingle) {
                        re = static_cast<double>(load<float>(vis, at));
                        im = static_cast<double>(load<float>(vis, at + 1));
                    } else {
                        re = load<double>(vis, at);
                        im = load<double>(vis, at + 1);
                    }
                    const bool is_live = !(std::isnan(re) || std::isnan(im));
                    slot.live[count * n_pol + p] = is_live ? 1 : 0;
                    live += is_live ? 1 : 0;
                }
                if (live == 0) continue;
                // degrid.cpp:104-110: the reference's kernel values
                const int u_center_indx = static_cast<int>(u_center);
                const int v_center_indx = static_cast<int>(v_center);
                anti_alias::stencil_kernel_values(c.cgk_1D, S, c.oversampling, c.interpolation,
                                                  u_center_indx - u_pos, slot.ku + count * S);
                anti_alias::stencil_kernel_values(c.cgk_1D, S, c.oversampling, c.interpolation,
                                                  v_center_indx - v_pos, slot.kv + count * S);
                const i64 a_time = load<i64>(c.time_map, i_tb / c.n_baseline);
                const i64 tc = (a_time * c.m_chan + load<i64>(c.frequency_map, i_chan)) * c.m_pol;
                slot.first[count] = tc * plane +
                                    static_cast<i64>(u_center_indx - support_center) * c.m_v +
                                    (v_center_indx - support_center);
                slot.sample[count] = s;
                if (++count == kDegridGroup) {
                    group.count = count;
                    kernel(group);
                    count = 0;
                }
            }
            if (count > 0) {
                group.count = count;
                kernel(group);
            }
        }
        if (w == 0) stats.phase_b_ns += now_ns() - t0;
    };
    return run_team(threads, fail_start, work);
}

}  // namespace

i64 record_bytes(int support, i64 n_pol) {
    return 16 + 16 * static_cast<i64>(support) + 25 * n_pol;
}

i64 block_length(i64 n, int support, i64 n_pol) {
    const i64 fit = (i64{1} << 20) / record_bytes(support, n_pol);
    const i64 clamped = fit < 256 ? 256 : (fit > 65536 ? 65536 : fit);
    return min64(n, clamped);
}

int thread_count(int requested, i64 n, i64 n_pol, int support, bool work_cap) {
    i64 threads = requested;
    if (threads <= 0) {  // grid.cpp:205-209
        const unsigned hardware = std::thread::hardware_concurrency();
        threads = hardware > 0 ? static_cast<i64>(hardware) : 1;
    }
    threads = min64(threads, available_cpus());
    if (work_cap) {  // n * n_pol <= INT_MAX (the binding's rule 4), support <= 128
        const i64 updates = n * n_pol * support * support;
        threads = min64(threads, max64(1, updates >> 21));
    }
    return static_cast<int>(threads);
}

i64 histogram_bin(i64 m_u, int threads) {
    return max64(1, (static_cast<i64>(threads) * m_u + 65535) / 65536);
}

i64 grid_scratch_bytes(i64 block, int support, i64 n_pol, i64 n_chan, i64 m_u, int threads,
                       int bands_per_thread) {
    const i64 gb = histogram_bin(m_u, threads);
    const i64 bins = (m_u + gb - 1) / gb;
    const i64 T = threads;
    return 16 * n_chan + block * record_bytes(support, n_pol) + T * 4 * bins + 8 * (bins + 1) +
           16 * (bands_per_thread * T + 1);
}

Path grid_call(const GridCall& call, const Tuning& tuning, Stats* stats) noexcept {
    const Source source =
        call.vis_type == Element::complex64 ? Source::vis64 : Source::vis128;
    return run_gridder(call, source, tuning, stats);
}

Path uv_call(const GridCall& call, const Tuning& tuning, Stats* stats) noexcept {
    return run_gridder(call, Source::weight, tuning, stats);
}

i64 degrid_scratch_bytes(int support, i64 n_pol, i64 n_chan, int workers) {
    return 16 * n_chan +
           static_cast<i64>(workers) * kDegridGroup * (16 * static_cast<i64>(support) + n_pol + 64);
}

Path degrid_call(const DegridCall& call, const Tuning& tuning, Stats* stats) noexcept {
    Stats local;
    Stats& st = stats != nullptr ? *stats : local;
    st = Stats{};
    st.threads = 1;
    const i64 n = call.n_time * call.n_baseline * call.n_chan;
    if (n <= 0 || call.n_pol <= 0) return Path::fast;  // degrid.cpp:164-166: nothing to write
    const int threads = thread_count(call.threads, n, call.n_pol, call.support, tuning.work_cap);
    st.threads = threads;
    Slots slots;
    if (!allocate(slots, call.support, call.n_pol, call.n_chan, threads, tuning.fail_alloc)) {
        st.decline = Decline::scratch;
        return Path::declined;
    }
    st.scratch_bytes = slots.bytes;
    uv_scales(call.frequency_coord, call.n_chan, call.delta_l, call.delta_m, call.m_u, call.m_v,
              slots.uv_scale_u, slots.uv_scale_v);
    const Kernels& k = kernels();
    const bool grid_single = call.grid_type == Element::complex64;
    const bool ran =
        call.vis_type == Element::complex64
            ? run_degrid<true>(call, grid_single ? k.degrid_c64_c64 : k.degrid_c128_c64, slots,
                               threads, tuning.fail_thread_start, st)
            : run_degrid<false>(call, grid_single ? k.degrid_c64_c128 : k.degrid_c128_c128, slots,
                                threads, tuning.fail_thread_start, st);
    if (!ran) {
        st.decline = Decline::thread_start;
        return Path::declined;
    }
    return Path::fast;
}

const Kernels& kernels() {
    static const Kernels selected = [] {
        const bool avx2 = astroviper::fast::select_isa() == astroviper::fast::Isa::avx2;
#if defined(GRID_FAST_AVX2)
        if (avx2) return avx2_kernels();
#endif
        static_cast<void>(avx2);  // read in a build with the AVX2 routines only
        // The baseline routines: a CPU without AVX2, the generic override, or
        // a build without the AVX2 routines.
        return generic_kernels();
    }();
    return selected;
}

}  // namespace grid_fast
