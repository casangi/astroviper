// The fast gridder with beams for AVX2 (aw_kernels.hpp), compiled with -mavx2 and without LTO, and
// used only when the CPU has AVX2. -mavx2 does not enable FMA, so the operations are those of the
// baseline version. Everything is internal to this unit except the table that it exports.

#if defined(__x86_64__) || defined(_M_X64)

#include <cmath>

#include "aw_kernels.hpp"
#include "strict_fp.hpp"

namespace {
#include "aw_kernels.inc"
}  // namespace

aw_fast::Kernels aw_fast::avx2_kernels() {
    return {grid_samples<float>, grid_samples<double>, degrid_samples<float>, degrid_samples<double>};
}

#endif  // defined(__x86_64__) || defined(_M_X64)
