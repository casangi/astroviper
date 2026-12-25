// The fast visibility kernel for AVX2 (vis_kernels.hpp), compiled with -mavx2 and without LTO, and
// used only when the CPU has AVX2. -mavx2 does not enable FMA, so the operations are those of the
// baseline version. Everything is internal to this unit except the table that it exports.

#if defined(__x86_64__) || defined(_M_X64)

#include <cmath>

#include "strict_fp.hpp"
#include "vis_kernels.hpp"

namespace {
#include "vis_kernels.inc"
}  // namespace

vis_fast::Kernels vis_fast::avx2_kernels() {
    return {add_block<float>, add_block<double>};
}

#endif  // defined(__x86_64__) || defined(_M_X64)
