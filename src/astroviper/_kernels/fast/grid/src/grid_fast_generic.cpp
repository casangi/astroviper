// The fast gridder's routines for the baseline instruction set
// (grid_fast_kernels.hpp): the vector-extension code of grid_fast_kernels.inc,
// which the compiler splits into SSE2 halves (or scalar code off x86-64). It is
// the only build on platforms other than x86-64 and the
// ASTROVIPER_KERNELS_ISA=generic override, and gives the AVX2 routines' bits
// (NaN payloads aside).

#include <cstdint>

#include "grid_fast_kernels.hpp"
#include "strict_fp.hpp"

namespace {

#include "grid_fast_kernels.inc"

}  // namespace

grid_fast::Kernels grid_fast::generic_kernels() {
    return {"generic",        stencil_sums16,  rows_c128,       rows_c64,      rows_uv_c128,
            rows_uv_c64,      degrid_c128_c128, degrid_c128_c64, degrid_c64_c128, degrid_c64_c64};
}
