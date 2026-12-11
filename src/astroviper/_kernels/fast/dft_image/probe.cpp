// Compile probe of the fast DFT imager module (cmake/AstroviperKernels.cmake):
// the language and library features its sources use, GCC's vectors of 4
// doubles and their bit casts, and the floating-point semantics they need
// (strict_fp.hpp, which they include).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <new>
#include <optional>
#include <system_error>
#include <thread>
#include <vector>

#include "strict_fp.hpp"

typedef double Vec __attribute__((vector_size(32)));
typedef long long Bits __attribute__((vector_size(32)));

int main() {
    std::atomic<std::int64_t> next{0};
    std::exception_ptr error;
    std::thread worker([&] {
        try {
            next.fetch_add(1, std::memory_order_relaxed);
        } catch (...) {
            error = std::current_exception();
        }
    });
    worker.join();
    auto* aligned = static_cast<double*>(::operator new[](64, std::align_val_t{64}));
    ::operator delete[](aligned, std::align_val_t{64});
    const Vec x = {-1.5, 2.0, -0.0, 0.25};
    const Bits magnitude = {0x7fffffffffffffffLL, 0x7fffffffffffffffLL, 0x7fffffffffffffffLL,
                            0x7fffffffffffffffLL};
    const Vec y = __builtin_bit_cast(Vec, __builtin_bit_cast(Bits, x) & magnitude) * x + x;
    std::vector<std::int64_t> order = {2, 0, 1};
    std::sort(order.begin(), order.end());
    const std::optional<double> value = y[1];
    float part = 0.0f;
    std::memcpy(&part, &y, sizeof(part));
    return next.load() == 1 && !error && order[0] == 0 && std::isfinite(*value) ? 0 : 1;
}
