// Compile probe of asp=gpu's host module, _aspclean_dev_ext
// (cmake/AstroviperKernels.cmake): the features of the fast Asp module's
// probe (probe.cpp), whose sources it compiles again, and what its device
// sites add: the dynamic loader's API (<dlfcn.h>: dlopen with RTLD_NOLOAD
// reaches the CUDA driver only if CuPy has loaded it, and dlsym resolves its
// entry points), thread-local state and the calling thread's floating-point state (x86-64
// MXCSR, AArch64 FPCR), read once per call (the device runs only in the default floating-point state). The
// check links the probe without the module's ${CMAKE_DL_LIBS}, which C
// libraries before glibc 2.34 need for dlopen, so the loader's functions are
// named here only where they are not called (decltype), never called: a C
// library with <dlfcn.h> builds the module. The reference's include directory
// is on the probe's path. The probe is compiled and linked, never run: the
// value main returns only states what the calls are for.
#include <dlfcn.h>
#include <sys/mman.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <list>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#include "pocketfft_hdronly.h"
#include "strict_fp.hpp"

#ifdef POCKETFFT_NO_VECTORS
#error "pocketfft has no SIMD lanes with this compiler"
#endif

using Open = decltype(&::dlopen);
using Symbol = decltype(&::dlsym);
using Error = decltype(&::dlerror);
static_assert(std::is_same_v<Open, void* (*)(const char*, int) noexcept> ||
              std::is_same_v<Open, void* (*)(const char*, int)>);
static_assert(std::is_same_v<Symbol, void* (*)(void*, const char*) noexcept> ||
              std::is_same_v<Symbol, void* (*)(void*, const char*)>);
static_assert(std::is_same_v<Error, char* (*)() noexcept> || std::is_same_v<Error, char* (*)()>);
constexpr int kNoLoad = RTLD_NOW | RTLD_NOLOAD;

int main() {
    namespace pd = pocketfft::detail;
    thread_local std::vector<pd::vtype_t<double>> lanes;
    thread_local std::uint64_t steps = 0;
    std::atomic<int> calls{0};
    std::thread worker([&] {
        lanes.resize(4);
        ++steps;
        calls.fetch_add(1);
    });
    worker.join();
    pd::threading::thread_map(2, [&] { calls.fetch_add(1); });
    auto plan = pd::get_plan<pd::pocketfft_r<double>>(8);
    std::vector<double> line(8, 1.0);
    plan->exec(line.data(), 1.0, true);
    void* buffer = std::aligned_alloc(64, 128);
    std::free(buffer);
    void* mapped = mmap(nullptr, 1 << 22, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    const bool unmapped = mapped != MAP_FAILED && munmap(mapped, 1 << 22) == 0;
    std::deque<std::list<int>> cache(1);
#if defined(__x86_64__) || defined(_M_X64)
    const unsigned int csr = _mm_getcsr();  // FTZ (bit 15), DAZ (bit 6), RC (bits 13-14)
    const bool fp_default = (csr & 0xE040u) == 0;
#elif defined(__aarch64__)
    std::uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));  // FZ (24), RMode (22-23), DN (25), AH (1), FIZ (0)
    const bool fp_default = (fpcr & 0x03C00003u) == 0;
#else
#error "asp=gpu's host module reads the floating-point state of x86-64 or AArch64"
#endif
    return buffer != nullptr && unmapped && calls.load() == 3 && line[0] == 8.0 && cache.size() == 1 &&
                   steps == 0 && kNoLoad != 0 && fp_default
               ? 0
               : 1;
}
