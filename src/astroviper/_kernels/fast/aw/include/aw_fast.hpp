#pragma once

// The fast gridder and degridder with beams, for the binding (python/bindings.cpp).

#include <complex>

#include "../../../../processing_functions/imaging/gridders/aw_projection/aw_projection_grid_cpp/include/aw_projection_grid.hpp"
#include "isa.hpp"

namespace aw_fast {

// As aw_projection::aw_projection_grid and aw_projection_degrid, with the routines of an
// instruction set. The grid shares no memory with the other arrays, and so does the visibility of
// the degridder.
template <typename Real>
void aw_projection_grid(std::complex<Real>* grid, double* normalization,
                        const astroviper::ComplexSamples& visibility,
                        const astroviper::RealSamples& weight, const aw_projection::Inputs& in,
                        int processing_function_threads, astroviper::fast::Isa isa);
template <typename Real, typename VisibilityReal>
void aw_projection_degrid(std::complex<VisibilityReal>* visibility, const std::complex<Real>* grid,
                          const aw_projection::Inputs& in, int processing_function_threads,
                          astroviper::fast::Isa isa);

}  // namespace aw_fast
