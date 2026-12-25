// Compile probe of the fast visibility kernel (cmake/AstroviperKernels.cmake): the language and
// library features its sources use, and the floating-point semantics they need (strict_fp.hpp).
#include <atomic>
#include <cmath>
#include <cstdint>
#include <new>
#include <thread>
#include <vector>

#include "strict_fp.hpp"

typedef double Vec __attribute__((vector_size(16), may_alias));

template <typename Real>
double sum_of_lanes(const Real* values) {
    typedef Real Lanes __attribute__((vector_size(32), may_alias));
    const Lanes twice = *reinterpret_cast<const Lanes*>(values) * Real(2);
    double sum = 0.0;
    for (std::size_t i = 0; i < sizeof(Lanes) / sizeof(Real); ++i) sum += twice[i];
    return sum;
}

int main() {
    std::atomic<std::int64_t> done{0};
    std::vector<std::thread> team;
    team.emplace_back([&] {
        done.store(1, std::memory_order_release);
        done.notify_all();
    });
    done.wait(0, std::memory_order_acquire);
    for (std::thread& thread : team) thread.join();
    alignas(64) const float values[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    const Vec x = {0.5, 1.5}, y = 2.0 * x;
    const Vec shuffled = __builtin_shufflevector(x, y, 0, 2);
    const Vec chosen = x > 1.0 ? shuffled : y;
    ::operator delete(::operator new(64, std::align_val_t{64}), std::align_val_t{64});
    return sum_of_lanes(values) == 72.0 && chosen[1] == std::sqrt(1.0) && done.load() == 1 ? 0 : 1;
}
