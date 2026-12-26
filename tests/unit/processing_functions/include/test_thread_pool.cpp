// thread_pool.hpp, the kernels' passes on the threads of pocketfft's pool:
// parallel_for's parts (every item once, contiguous), make_then_use's blocks (made
// at once, used in their order), the caller's floating-point state in every task,
// which leaves the state of the pool's threads as it was, the exception of a task, and
// passes beside fork().

#include "thread_pool.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cfenv>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace pool = astroviper::pool;

namespace {

void require(bool holds, const std::string& what) {
    if (!holds) throw std::runtime_error(what);
}

// What f throws, or "".
template <typename F>
std::string thrown(F f) {
    try {
        f();
    } catch (const std::domain_error& error) {
        return error.what();
    }
    return "";
}

void check_parallel_for(int threads, int n_items) {
    std::vector<std::atomic<int>> visits(static_cast<std::size_t>(std::max(n_items, 0)));
    std::atomic<int> parts{0};
    pool::parallel_for(threads, n_items, [&](int begin, int end) {
        ++parts;
        for (int k = begin; k < end; ++k) ++visits[static_cast<std::size_t>(k)];
    });
    const std::string name = "parallel_for(" + std::to_string(threads) + ", " + std::to_string(n_items) + ")";
    for (const auto& count : visits) require(count == 1, name + ": an item not visited once");
    require(parts == (n_items > 0 ? astroviper::thread_count(threads, n_items) : 0), name + ": not one part for each thread");
}

// Every block is made and then used on one thread, with that thread's scratch, and the
// blocks are used in their order. Where making or using a block throws, no later one is used.
void check_make_then_use(int threads, int n_blocks, int make_throws, int use_throws) {
    std::vector<std::atomic<int>> made(static_cast<std::size_t>(std::max(n_blocks, 0)));
    std::atomic<int> scratches{0};
    std::vector<int> used;  // use runs for one block at a time
    const std::string error = thrown([&] {
        pool::make_then_use(
            threads, n_blocks,
            [&] {
                ++scratches;
                return std::tuple<int, std::thread::id>();
            },
            [&](int b, auto& scratch) {
                if (b == make_throws) throw std::domain_error("make " + std::to_string(b));
                if (b % 3 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                ++made[static_cast<std::size_t>(b)];
                scratch = {b, std::this_thread::get_id()};
            },
            [&](int b, auto& scratch) {
                require(scratch == std::tuple(b, std::this_thread::get_id()), "a block used with another scratch");
                if (b == use_throws) throw std::domain_error("use " + std::to_string(b));
                used.push_back(b);
            });
    });
    const std::string name = "make_then_use(" + std::to_string(threads) + ", " + std::to_string(n_blocks) + ")";
    if (make_throws < 0 && use_throws < 0) {
        require(static_cast<int>(used.size()) == std::max(n_blocks, 0), name + ": a block was not used");
        for (const auto& count : made) require(count == 1, name + ": a block not made once");
        require(scratches == (n_blocks > 0 ? astroviper::thread_count(threads, n_blocks) : 0),
                name + ": not one scratch for each thread");
    } else {
        require(error == (make_throws < 0 ? "use " + std::to_string(use_throws) : "make " + std::to_string(make_throws)),
                name + ": rethrew another exception");
        require(static_cast<int>(used.size()) <= std::max(make_throws, use_throws), name + ": used a block after the exception");
    }
    for (std::size_t b = 0; b < used.size(); ++b)
        require(used[b] == static_cast<int>(b), name + ": blocks used out of their order");
}

// 1 + 2^-60 rounded up is above 1, on every thread, only in the caller's state.
void check_floating_point_state() {
    const auto rounded_up = [] {
        volatile double one = 1.0, tiny = 0x1p-60;
        return one + tiny > 1.0;
    };
    const auto tasks_that_round_up = [&] {
        std::atomic<int> count{0};
        pool::run(4, [&](int) { count += rounded_up(); });
        return count.load();
    };
    require(tasks_that_round_up() == 0, "a task rounds up without the caller");
    std::fesetround(FE_UPWARD);
    const int up = tasks_that_round_up();
    const std::string error = thrown([] { pool::run(4, [](int t) { if (t == 2) throw std::domain_error("task 2"); }); });
    std::fesetround(FE_TONEAREST);
    require(up == 4, "a task does not run in the caller's floating-point state");
    require(error == "task 2", "the exception of a task did not reach the caller");
    require(tasks_that_round_up() == 0, "a task changed the state of a thread of the pool");
}

// Passes in children of fork(), while another thread of the parent runs passes too.
void check_forks() {
    const auto pass = [] {
        std::atomic<int> sum{0};
        pool::run(4, [&](int t) { sum += t + 1; });
        return sum == 10;
    };
    std::atomic<bool> stop{false}, passed{true};
    std::thread other([&] {
        while (!stop)
            if (!pass()) passed = false;
    });
    int failed = 0;
    for (int k = 0; k < 20; ++k) {
        const pid_t child = fork();
        if (child == 0) {
            alarm(10);  // ends a child whose pass never does
            std::exit(pass() ? 0 : 1);
        }
        int status = 1;
        waitpid(child, &status, 0);
        failed += status != 0;
    }
    stop = true;
    other.join();
    require(failed == 0, "a pass failed in " + std::to_string(failed) + " of 20 children of fork()");
    require(passed, "a pass failed in the parent of fork()");
}

}  // namespace

int main() {
    try {
        for (int threads : {-1, 1, 2, 5, 64}) {
            for (int n : {-1, 0, 1, 2, 40}) {
                check_parallel_for(threads, n);
                check_make_then_use(threads, n, -1, -1);
            }
            check_make_then_use(threads, 40, 17, -1);
            check_make_then_use(threads, 40, -1, 17);
        }
        check_floating_point_state();
        check_forks();
        require(pool::threads_for(4, 10.0, 100.0) == 1 && pool::threads_for(4, 250.0, 100.0) == 2 &&
                    pool::threads_for(4, 1e300, 1.0) == 4 && pool::threads_for(0, 1e300, 1.0) == 1,
                "threads_for");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
