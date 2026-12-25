// Port of CASA stdcleaner/StdImageMath.cc.

#include "../include/mt_image_math.hpp"
#include "scalar_buffer.hpp"

#include <cmath>

namespace mtmfs {

template <typename T>
T sum_array(const T* a, std::size_t n) {
    T total = static_cast<T>(0);
    for (std::size_t i = 0; i < n; ++i) total += astroviper::scalar_load(a, i);
    return total;
}

template <typename T>
T peak_abs(const T* a, std::size_t n) {
    T peak = static_cast<T>(0);
    for (std::size_t i = 0; i < n; ++i) {
        const T w = std::abs(astroviper::scalar_load(a, i));
        if (w > peak) peak = w;
    }
    return peak;
}

template <typename T>
T peak_abs_masked(const T* a, const deconvolvers::CleanMask<T>& mask, std::size_t n) {
    T peak = static_cast<T>(0);
    for (std::size_t i = 0; i < n; ++i) {
        const T w = std::abs(astroviper::scalar_load(a, i) * static_cast<T>(mask.at(i)));
        if (w > peak) peak = w;
    }
    return peak;
}

template float sum_array<float>(const float*, std::size_t);
template double sum_array<double>(const double*, std::size_t);
template float peak_abs<float>(const float*, std::size_t);
template double peak_abs<double>(const double*, std::size_t);
template float peak_abs_masked<float>(const float*, const deconvolvers::CleanMask<float>&, std::size_t);
template double peak_abs_masked<double>(const double*, const deconvolvers::CleanMask<double>&, std::size_t);

}  // namespace mtmfs
