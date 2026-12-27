#pragma once

// The instruction set of a fast module's routines, shared by the fast modules
// (cmake/AstroviperKernels.cmake puts this directory on their include path).
// For generic units only: an *_avx2.cpp unit must not include it, as its
// inline functions would be weak symbols of that unit.

#include <stdexcept>
#include <string>
#include <string_view>

namespace astroviper::fast {

enum class Isa { generic, avx2 };

// The best instruction set of the module's routines: AVX2 when the module has
// AVX2 routines (it is built with AV_HAVE_AVX2, on x86-64 only) and the CPU
// supports AVX2, else the baseline. Both give the same bits.
inline Isa best_isa() {
#if defined(AV_HAVE_AVX2)
    if (__builtin_cpu_supports("avx2")) return Isa::avx2;
#endif
    return Isa::generic;
}

// The instruction set that the isa option of a fast entry names, per call:
// "best" (best_isa()) or "generic" (the baseline routines). Throws
// std::invalid_argument for any other value.
inline Isa parse_isa(std::string_view isa) {
    if (isa == "best") return best_isa();
    if (isa == "generic") return Isa::generic;
    throw std::invalid_argument("isa='" + std::string(isa) +
                                "': expected 'best' (the best instruction set of the CPU) or "
                                "'generic' (the baseline routines)");
}

}  // namespace astroviper::fast
