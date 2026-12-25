#pragma once

// Small image reductions used by the MTMFS kernel.
//
// Port of CASA's casacore-free `stdcleaner/StdImageMath.{h,cc}`, which replaces
// the casacore ArrayMath sum()/max(abs()) helpers. All functions operate on flat,
// contiguous row-major (ny, nx) storage, never allocate, and hold no state.

#include <cstddef>

#include "../../include/clean_mask.hpp"

namespace mtmfs {

// Sum of all n elements of `a` (casacore sum(Array): accumulate in storage
// order with an accumulator of the array's own type).
template <typename T>
T sum_array(const T* a, std::size_t n);

// max over i of |a[i]|.
template <typename T>
T peak_abs(const T* a, std::size_t n);

// max over i of |a[i] * mask[i]|  ==  casacore max(abs(residual * mask)).
template <typename T>
T peak_abs_masked(const T* a, const deconvolvers::CleanMask<T>& mask, std::size_t n);

extern template float sum_array<float>(const float*, std::size_t);
extern template double sum_array<double>(const double*, std::size_t);
extern template float peak_abs<float>(const float*, std::size_t);
extern template double peak_abs<double>(const double*, std::size_t);
extern template float peak_abs_masked<float>(const float*, const deconvolvers::CleanMask<float>&, std::size_t);
extern template double peak_abs_masked<double>(const double*, const deconvolvers::CleanMask<double>&, std::size_t);

}  // namespace mtmfs
