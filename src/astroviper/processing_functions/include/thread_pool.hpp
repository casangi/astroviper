#pragma once

// Threads for passes that are too short for new ones (parallel_for.hpp starts new
// ones, about 30 us each): the pool of pocketfft, whose threads live as long as the
// process. The calling thread waits for them.

#include "fft.hpp"  // pocketfft, as cmake/AstroviperPybind.cmake configures it
#include "parallel_for.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>

#include <pthread.h>  // pthread_atfork

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>  // MXCSR
#else
#include <cfenv>
#endif

namespace astroviper::pool {

// The floating-point control of a thread: on x86-64 MXCSR with the rounding mode and
// the flush-to-zero and denormals-are-zero bits. A thread of the pool has the state of
// the thread that made the pool. Every task here runs in the state of the calling
// thread, so that the results do not depend on the number of threads where a library
// (one built with -ffast-math) has changed that state.
#if defined(__x86_64__) || defined(_M_X64)
using FpState = unsigned int;
inline FpState fp_state() { return _mm_getcsr(); }
inline void set_fp_state(const FpState& state) { _mm_setcsr(state); }
#else
using FpState = std::fenv_t;
inline FpState fp_state() {
    FpState state;
    std::fegetenv(&state);
    return state;
}
inline void set_fp_state(const FpState& state) { std::fesetenv(&state); }
#endif

// A pass that runs. A child of fork() would have no thread of the pool, so the handlers
// of pocketfft (POCKETFFT_PTHREADS) end the threads before a fork and start them again in
// both processes. A pass on another thread would not survive that: a fork waits for the
// passes that run, and a pass that begins during a fork waits for its end. So a task must
// not start a pass: the two would wait for each other.
class Pass {
public:
    Pass() {
        const std::lock_guard<std::mutex> lock(forks().gate);
        ++forks().passes;
    }
    ~Pass() { --forks().passes; }
    Pass(const Pass&) = delete;
    Pass& operator=(const Pass&) = delete;

private:
    struct Forks {
        std::mutex gate;             // locked during a fork
        std::atomic<int> passes{0};  // that run
        Forks() {
            // The handlers here come after those of pocketfft, which it sets with its pool:
            // they run first before a fork and last after it.
            pocketfft::detail::threading::get_pool();
            pthread_atfork(
                [] {
                    forks().gate.lock();
                    while (forks().passes > 0) std::this_thread::yield();
                },
                [] { forks().gate.unlock(); }, [] { forks().gate.unlock(); });
        }
    };
    static Forks& forks() {
        static Forks state;
        return state;
    }
};

// f(t) for t in [0, n_threads) on the pool, on the calling thread for n_threads <= 1.
// When all have ended, it throws the exception of one that threw.
template <typename F>
void run(int n_threads, F f) {
    if (n_threads <= 1) {
        f(0);
        return;
    }
    const Pass pass;
    namespace threading = pocketfft::detail::threading;
    const FpState caller = fp_state();
    threading::thread_map(static_cast<std::size_t>(n_threads), [&] {
        struct Restore {
            FpState own = fp_state();
            ~Restore() { set_fp_state(own); }
        } restore;
        set_fp_state(caller);
        const int t = static_cast<int>(threading::thread_id());
        // A transform that f runs on one thread transforms the lines of the share
        // that these two give: all of them.
        threading::thread_id() = 0;
        threading::num_threads() = 1;
        f(t);
    });
}

// Threads for `work` units: at most n_threads, and `grain` units for each or more.
inline int threads_for(int n_threads, double work, double grain) {
    const double threads = work / grain;
    return threads < static_cast<double>(n_threads) ? std::max(1, static_cast<int>(threads)) : std::max(1, n_threads);
}

// body(begin, end) on contiguous parts of [0, n_items), one for each thread.
template <typename Index, typename Body>
void parallel_for(int n_threads, Index n_items, Body body) {
    if (n_items <= 0) return;
    const int parts = astroviper::thread_count(n_threads, static_cast<std::int64_t>(n_items));
    run(parts, [&](int t) {
        const Index part = static_cast<Index>(t), n_parts = static_cast<Index>(parts);
        body(n_items * part / n_parts, n_items * (part + 1) / n_parts);
    });
}

// make(b, work) for the blocks b in [0, n_blocks) on n_threads threads, several at once,
// then use(b, work) for one block at a time in the order of b, on the thread that made
// it: for sums whose order sets their rounding. work = scratch() is each thread's own.
// Once a call has thrown, no further block is used.
template <typename Scratch, typename Make, typename Use>
void make_then_use(int n_threads, int n_blocks, Scratch scratch, Make make, Use use) {
    if (n_blocks <= 0) return;
    std::atomic<int> next(0);
    std::mutex mutex;
    std::condition_variable turned;
    int turn = 0;  // the block that is used next; -1 once a thread threw
    run(astroviper::thread_count(n_threads, n_blocks), [&](int) {
        try {
            auto work = scratch();
            for (int b; (b = next.fetch_add(1)) < n_blocks;) {
                make(b, work);
                std::unique_lock<std::mutex> lock(mutex);
                turned.wait(lock, [&] { return turn == b || turn < 0; });
                if (turn < 0) return;
                use(b, work);
                ++turn;
                turned.notify_all();
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                turn = -1;
            }
            turned.notify_all();
            throw;
        }
    });
}

}  // namespace astroviper::pool
