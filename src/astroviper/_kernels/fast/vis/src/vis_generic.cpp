// The fast visibility kernel for the baseline instruction set (vis_kernels.hpp).

#include <cmath>

#include "strict_fp.hpp"
#include "vis_kernels.hpp"

namespace {
#include "vis_kernels.inc"
}  // namespace

vis_fast::Kernels vis_fast::generic_kernels() {
    return {add_block<float>, add_block<double>};
}
