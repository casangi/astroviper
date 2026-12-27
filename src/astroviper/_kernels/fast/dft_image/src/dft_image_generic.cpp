// Engine IR's and engine XA's routines for the baseline instruction set
// (dft_image_fast.hpp): the vectors of 4 doubles are pairs of SSE2 registers
// on x86-64. It is the only build on platforms other than x86-64 and the
// isa="generic" routines, and gives the AVX2 routines' bits.

#include <cmath>

#include "../../dft/include/dft_s_kernels.hpp"
#include "dft_image_fast.hpp"
#include "strict_fp.hpp"

// The vectors never cross a function boundary that is not inlined (every
// function taking or returning one is always_inline and internal), so GCC's
// note that their ABI differs without AVX does not apply.
#pragma GCC diagnostic ignored "-Wpsabi"

namespace {

// The reference's constants and cos_sin_of_turns, and path S's splitter (the
// fast dft's verbatim, text-tested copy; its path S routines are unused here).
#include "../../dft/src/dft_s_kernels.inc"

#include "dft_image_ir.inc"
#include "dft_image_xa.inc"

}  // namespace

dft_image_fast::Kernels dft_image_fast::generic_kernels() {
    return {"generic", cos_sin_turns_lanes, core_turns_lanes, ir_block, direction_n_rows,
            xa_z_block, xa_n_block, xa_z_gemm, xa_z_table};
}
