// Compile probe of the fast gridder module (cmake/AstroviperKernels.cmake):
// the language and library features its sources use, among them std::atomic
// wait and notify (C++20; macOS 11 or later), std::thread, POSIX mmap (the
// calls' larger scratch buffers), the GCC/Clang vector extensions of
// src/grid_fast_kernels.inc (vector_size of 8, 16 and 32 bytes,
// __builtin_convertvector, __builtin_shufflevector, __builtin_memcpy) and the
// reference's kernel_lookup.hpp, which src/grid_fast.cpp includes (read
// only), and the floating-point semantics they need (strict_fp.hpp, which
// they include).
#include <sys/mman.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <thread>

#include "kernel_lookup.hpp"
#include "strict_fp.hpp"

typedef double v4d __attribute__((vector_size(32)));
typedef double v2d __attribute__((vector_size(16)));
typedef float v4f __attribute__((vector_size(16)));
typedef float v2f __attribute__((vector_size(8)));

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
    void* mapped =
        mmap(nullptr, 1 << 17, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    const bool unmapped = mapped != MAP_FAILED && munmap(mapped, 1 << 17) == 0;
    const double table[3] = {1.0, 0.5, 0.0};
    double values[3];
    anti_alias::stencil_kernel_values(table, 3, 1, anti_alias::KERNEL_LINEAR, 0.25, values);
    const v4d a = {1.0, 2.0, 3.0, 4.0};
    const v4d b = (a * a) + a;
    const v4f narrow = __builtin_convertvector(b, v4f);
    const v2f half = __builtin_convertvector(v2d{b[0], b[1]}, v2f);
    const v4d blended = __builtin_shufflevector(a, b, 4, 1, 6, 3);
    float lanes[4];
    __builtin_memcpy(lanes, &narrow, sizeof(lanes));
    return generation.load() == 1 && !error && scratch && unmapped &&
                   std::chrono::steady_clock::now() >= start && std::isfinite(values[0]) &&
                   lanes[1] == 6.0f && half[1] == 6.0f && blended[0] == 2.0 && blended[1] == 2.0
               ? 0
               : 1;
}
