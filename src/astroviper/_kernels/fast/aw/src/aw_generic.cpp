// The fast gridder with beams for the baseline instruction set (aw_kernels.hpp).

#include <cmath>

#include "aw_kernels.hpp"
#include "strict_fp.hpp"

namespace {
#include "aw_kernels.inc"
}  // namespace

aw_fast::Kernels aw_fast::generic_kernels() {
    return {grid_samples<float>, grid_samples<double>, degrid_samples<float>, degrid_samples<double>};
}
