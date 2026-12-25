// Compile probe of the fast Asp module (cmake/AstroviperKernels.cmake): the
// library features its sources use, POSIX mmap (its large buffers) and
// pocketfft's thread pool and vectors (asp_lanes.hpp; pocketfft turns them off
// for compilers it does not know), and the floating-point semantics they need
// (strict_fp.hpp, which they include). The reference's include directory is on
// the probe's path. The probe is compiled and linked, never run: the value main
// returns only states what the calls are for.
#include <sys/mman.h>

#include <atomic>
#include <cstdlib>

#include "pocketfft_hdronly.h"
#include "strict_fp.hpp"

#ifdef POCKETFFT_NO_VECTORS
#error "pocketfft has no vectors with this compiler"
#endif

int main() {
    std::atomic<int> calls{0};
    pocketfft::detail::threading::thread_map(2, [&] { calls.fetch_add(1); });
    void* buffer = std::aligned_alloc(64, 128);
    std::free(buffer);
    void* mapped = mmap(nullptr, 1 << 22, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    const bool unmapped = mapped != MAP_FAILED && munmap(mapped, 1 << 22) == 0;
    return buffer != nullptr && unmapped && calls.load() == 2 ? 0 : 1;
}
