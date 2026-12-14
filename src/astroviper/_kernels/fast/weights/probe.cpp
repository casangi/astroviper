// Compile probe of the fast imaging-weight module
// (cmake/AstroviperKernels.cmake): the language and library features its
// sources use, among them std::atomic wait and notify (C++20; macOS 11 or
// later) and std::thread, and the floating-point semantics they need
// (strict_fp.hpp, which they include).
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <thread>
#include <type_traits>

#include "strict_fp.hpp"

int main() {
    std::atomic<std::uint32_t> generation{0};
    std::exception_ptr error;
    std::thread worker([&] {
        try {
            generation.fetch_add(1, std::memory_order_seq_cst);
            generation.notify_all();
        } catch (...) {
            error = std::current_exception();
        }
    });
    generation.wait(0, std::memory_order_seq_cst);
    worker.join();
    const auto start = std::chrono::steady_clock::now();
    std::unique_ptr<unsigned char[]> scratch(new (std::nothrow) unsigned char[64]);
    double value = 2.5;
    float narrow;
    std::memcpy(&narrow, &value, sizeof(narrow));
    using Grid = std::conditional_t<true, float, double>;
    const Grid sum = static_cast<Grid>(static_cast<double>(1.0f) + std::trunc(value));
    return generation.load() == 1 && !error && scratch && std::chrono::steady_clock::now() >= start &&
                   std::floor(value + 0.5) == 3.0 && sum == 3.0f
               ? 0
               : 1;
}
