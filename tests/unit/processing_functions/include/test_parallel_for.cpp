// parallel_for.hpp, the parallel loops of the C++ kernels: thread_count's
// bounds, run_threads' workers (worker 0 on the calling thread, each other
// worker on a thread of its own) and parallel_for's chunks (every item once,
// the documented bounds, chunk t on worker t, nothing for no items). An
// exception of a worker, or of a thread that cannot be started, reaches the
// caller once every started worker has ended; the same for RowThreadPool, the
// pool of the many-threads Hogbom (hclean.cpp).

#include "hclean.cpp"
#include "parallel_for.hpp"

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <vector>

// Where the C library allows it, pthread_create refuses a thread, as when the
// system has no resources for one, once launches_left (>= 0) have started.
#if defined(__GLIBC__)
#if __GLIBC_PREREQ(2, 34)
#define REFUSES_LAUNCHES
#include <cerrno>
#include <dlfcn.h>
#include <pthread.h>
static int launches_left = -1;
extern "C" int pthread_create(pthread_t* thread, const pthread_attr_t* attributes,
                              void* (*start)(void*), void* argument) noexcept {
    if (launches_left == 0) return EAGAIN;
    if (launches_left > 0) --launches_left;
    static const auto create =
        reinterpret_cast<decltype(&pthread_create)>(dlsym(RTLD_NEXT, "pthread_create"));
    return create(thread, attributes, start, argument);
}
#endif
#endif

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void check_thread_count() {
    using astroviper::thread_count;
    const std::tuple<int, std::int64_t, int> cases[] = {
        {1, 10, 1},  {4, 10, 4},       {4, 4, 4},         {4, 3, 3},  {0, 10, 1},
        {-5, 10, 1}, {4, 0, 1},        {4, -2, 1},        {0, 0, 1},  {INT_MAX, 7, 7},
        {8, std::int64_t{1} << 40, 8}, {INT_MAX, std::int64_t{1} << 40, INT_MAX},
    };
    for (const auto& [threads, n_items, expected] : cases)
        require(thread_count(threads, n_items) == expected,
                "thread_count(" + std::to_string(threads) + ", " + std::to_string(n_items) +
                    ") != " + std::to_string(expected));
}

void check_run_threads(int n_threads) {
    const std::thread::id caller = std::this_thread::get_id();
    std::mutex mutex;
    std::vector<int> calls(static_cast<std::size_t>(std::max(n_threads, 1)), 0);
    std::set<std::thread::id> others;
    astroviper::run_threads(n_threads, [&](int t) {
        std::lock_guard<std::mutex> lock(mutex);
        ++calls.at(static_cast<std::size_t>(t));
        const bool on_caller = std::this_thread::get_id() == caller;
        require(on_caller == (t == 0), "worker " + std::to_string(t) + " on the wrong thread");
        if (!on_caller) others.insert(std::this_thread::get_id());
    });
    for (int t = 0; t < static_cast<int>(calls.size()); ++t)
        require(calls[static_cast<std::size_t>(t)] == 1,
                "worker " + std::to_string(t) + " not called once");
    require(static_cast<int>(others.size()) == static_cast<int>(calls.size()) - 1,
            "workers 1 .. n_threads - 1 must run on threads of their own");
}

void check_parallel_for(int threads, std::int64_t n_items) {
    const std::thread::id caller = std::this_thread::get_id();
    std::mutex mutex;
    std::vector<std::tuple<std::int64_t, std::int64_t, std::thread::id>> chunks;
    std::vector<std::atomic<int>> visits(static_cast<std::size_t>(std::max<std::int64_t>(n_items, 0)));
    astroviper::parallel_for(threads, n_items, [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) ++visits.at(static_cast<std::size_t>(i));
        std::lock_guard<std::mutex> lock(mutex);
        chunks.emplace_back(begin, end, std::this_thread::get_id());
    });
    const std::string name = "parallel_for(" + std::to_string(threads) + ", " + std::to_string(n_items) + ")";
    if (n_items <= 0) {
        require(chunks.empty(), name + " must not run its body");
        return;
    }
    for (const auto& visit : visits) require(visit == 1, name + ": an item not visited once");
    const int n_threads = astroviper::thread_count(threads, n_items);
    const std::int64_t chunk = (n_items + n_threads - 1) / n_threads;
    std::set<std::tuple<std::int64_t, std::int64_t>> expected, found;
    for (std::int64_t begin = 0; begin < n_items; begin += chunk)
        expected.emplace(begin, std::min(n_items, begin + chunk));
    std::set<std::thread::id> thread_ids;
    for (const auto& [begin, end, id] : chunks) {
        found.emplace(begin, end);
        thread_ids.insert(id);
        require((id == caller) == (begin == 0), name + ": only chunk 0 runs on the calling thread");
    }
    require(found == expected && chunks.size() == expected.size(),
            name + ": chunks are not [t c, min(n, (t + 1) c)) with c = ceil(n / threads)");
    require(thread_ids.size() == chunks.size(), name + ": two chunks on one thread");
    require(static_cast<int>(chunks.size()) <= n_threads, name + ": more chunks than threads");
}

// The message of the exception of type Error that call throws.
template <typename Error, typename Call>
std::string thrown(const Call& call) {
    try {
        call();
    } catch (const Error& error) {
        return error.what();
    }
    throw std::runtime_error("no exception reached the caller");
}

// The workers of [first, last] throw, worker first after the others: its
// exception is the one rethrown, once the workers that do not throw, which
// take a while, have ended.
void check_throwing_workers(int n_threads, int first, int last) {
    std::atomic<int> started{0}, ended{0};
    const std::string message = thrown<std::runtime_error>([&] {
        astroviper::run_threads(n_threads, [&](int t) {
            ++started;
            if (t < first || t > last) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                ++ended;
                return;
            }
            while (t == first && started < n_threads) std::this_thread::yield();
            throw std::runtime_error("worker " + std::to_string(t));
        });
    });
    const std::string name = "run_threads(" + std::to_string(n_threads) + "), workers " +
                             std::to_string(first) + " to " + std::to_string(last) + " throwing";
    require(message == "worker " + std::to_string(first), name + ": rethrew " + message);
    require(started == n_threads && ended == n_threads - (last - first + 1),
            name + ": a worker did not run to its end");
}

void check_throwing_chunk(int threads) {
    std::vector<std::atomic<int>> visits(100);
    const std::string message = thrown<std::runtime_error>([&] {
        astroviper::parallel_for(threads, 100, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) ++visits[static_cast<std::size_t>(i)];
            if (begin <= 50 && 50 < end) throw std::runtime_error("item 50");
        });
    });
    require(message == "item 50", "parallel_for rethrew " + message);
    for (const auto& visit : visits) require(visit == 1, "a throwing chunk stopped another");
}

// Workers over the rows [0, 4), [4, 8) and [8, 10).
void check_row_thread_pool() {
    hclean::RowThreadPool pool(3, 10);
    for (const long throwing : {0L, 4L, 8L, -1L}) {
        std::vector<std::atomic<int>> visits(10);
        const auto body = [&](long begin, long end) {
            if (begin == throwing) throw std::runtime_error("row " + std::to_string(begin));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            for (long row = begin; row < end; ++row) ++visits[static_cast<std::size_t>(row)];
        };
        if (throwing < 0) {
            pool.run(body);
        } else {
            const std::string message = thrown<std::runtime_error>([&] { pool.run(body); });
            require(message == "row " + std::to_string(throwing), "the pool rethrew " + message);
        }
        for (long row = 0; row < 10; ++row)
            require(visits[static_cast<std::size_t>(row)] == (throwing < 0 || row / 4 != throwing / 4),
                    "the pool returned before every worker had finished the round");
    }
}

#ifdef REFUSES_LAUNCHES
void check_refused_launches(int allowed) {
    std::atomic<int> ended{0};
    launches_left = allowed;
    thrown<std::system_error>([&] {
        astroviper::run_threads(8, [&](int t) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            ended += t > 0 ? 1 : 100;
        });
    });
    require(ended == allowed, "run_threads must join the started threads and not run worker 0");
    launches_left = allowed;
    thrown<std::system_error>([] { hclean::RowThreadPool pool(8, 10); });
    launches_left = -1;
}
#endif

}  // namespace

int main() {
    try {
        check_thread_count();
        for (int n_threads : {-1, 0, 1, 2, 3, 8}) check_run_threads(n_threads);
        for (int threads : {-3, 0, 1, 2, 3, 4, 7, 64})
            for (std::int64_t n_items : {-1, 0, 1, 2, 5, 7, 8, 9, 100, 1001})
                check_parallel_for(threads, n_items);
        check_throwing_workers(1, 0, 0);
        for (int n_threads : {2, 3, 8}) {
            check_throwing_workers(n_threads, 0, 0);
            check_throwing_workers(n_threads, n_threads - 1, n_threads - 1);
            check_throwing_workers(n_threads, 0, n_threads - 1);
        }
        for (int threads : {1, 4}) check_throwing_chunk(threads);
        check_row_thread_pool();
#ifdef REFUSES_LAUNCHES
        for (int allowed : {0, 3}) check_refused_launches(allowed);
#endif
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
