// Engine IR's and engine XA's routines for AVX2 (dft_image_fast.hpp),
// compiled with -mavx2 and without LTO, and used only when the CPU has AVX2
// and the call asks for the best routines. -mavx2 does not enable FMA, so
// every operation is the rounded one of the generic build, and each lane of a
// vector the scalar result. Everything is internal to this unit except the
// table it exports.

#include <cmath>

#include "../../dft/include/dft_s_kernels.hpp"
#include "dft_image_fast.hpp"
#include "strict_fp.hpp"

#if defined(DFT_IMAGE_FAST_AVX2)  // the build's AVX2 unit, on an x86-64 target

namespace {

// The reference's constants and cos_sin_of_turns, and path S's splitter (the
// fast dft's verbatim, text-tested copy; its path S routines are unused here).
#include "../../dft/src/dft_s_kernels.inc"

#include "dft_image_ir.inc"
#include "dft_image_xa.inc"

}  // namespace

dft_image_fast::Kernels dft_image_fast::avx2_kernels() {
    return {"avx2", cos_sin_turns_lanes, core_turns_lanes, ir_block, direction_n_rows,
            xa_z_block, xa_n_block, xa_z_gemm, xa_z_table};
}

#endif  // defined(DFT_IMAGE_FAST_AVX2)
