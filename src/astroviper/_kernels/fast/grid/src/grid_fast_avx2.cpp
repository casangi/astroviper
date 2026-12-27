// The fast gridder's routines for AVX2 (grid_fast_kernels.hpp), compiled with
// -mavx2 and without LTO, and used only when the CPU has AVX2: the code of
// grid_fast_kernels.inc, whose 4-double vectors are then one ymm register.
// -mavx2 does not enable FMA, so every term stays a rounded product of a
// rounded product and every sum a rounded add, as in the generic build. It
// includes neither kernel_lookup.hpp nor isa.hpp, whose inline functions would
// be weak symbols of this unit; everything is internal to it except the table
// it exports.

#include <cstdint>

#include "grid_fast_kernels.hpp"
#include "strict_fp.hpp"

#if defined(GRID_FAST_AVX2)  // the build's AVX2 unit, on an x86-64 target

namespace {

#include "grid_fast_kernels.inc"

}  // namespace

grid_fast::Kernels grid_fast::avx2_kernels() {
    return {"avx2",           stencil_sums16,  rows_c128,       rows_c64,      rows_uv_c128,
            rows_uv_c64,      degrid_c128_c128, degrid_c128_c64, degrid_c64_c128, degrid_c64_c64};
}

#endif  // defined(GRID_FAST_AVX2)
