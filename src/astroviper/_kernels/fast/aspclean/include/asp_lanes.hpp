#pragma once

// Passes over the columns of half spectra in the lanes of pocketfft's vectors (two columns
// at a time with the baseline instruction sets), for the passes that need several products
// and transforms of the same columns: the searches at the initial scales and the fits. A
// column is read once for all of them, and nothing is stored between a product and its
// transform. Each lane has the operations of the column passes of fft_passes.hpp on one
// column, on the same values, so the bits are theirs.

#include "fft_passes.hpp"
#include "thread_pool.hpp"
#include "work_buffer.hpp"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>

#ifdef POCKETFFT_NO_VECTORS
#error "the column passes of the fast Asp kernel need pocketfft's vectors (GCC, or Clang 5 and later)"
#endif

namespace aspclean_fast::lanes {

constexpr int kLanes = static_cast<int>(pocketfft::detail::VLEN<double>::val);
// A complex value of each of kLanes columns. A product is
// (a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r), without the NaN recovery of std::complex.
using Lanes = pocketfft::detail::cmplx<pocketfft::detail::vtype_t<double>>;

// The first `count` lanes from z[0], z[1], ..., the others 0.
inline Lanes load(const std::complex<double>* z, int count) {
    Lanes v;
    for (int l = 0; l < kLanes; ++l) {
        v.r[l] = l < count ? z[l].real() : 0.0;
        v.i[l] = l < count ? z[l].imag() : 0.0;
    }
    return v;
}
inline void store(const Lanes& v, std::complex<double>* z, int count) {
    for (int l = 0; l < count; ++l) z[l] = std::complex<double>(v.r[l], v.i[l]);
}
inline Lanes broadcast(const std::complex<double>& z) {
    Lanes v;
    for (int l = 0; l < kLanes; ++l) {
        v.r[l] = z.real();
        v.i[l] = z.imag();
    }
    return v;
}

// `rows` values of each of `count` columns of a half spectrum, hx values apart from z on.
inline void load_column(const std::complex<double>* z, int hx, int rows, int count, Lanes* column) {
    for (int k = 0; k < rows; ++k, z += hx) column[k] = load(z, count);
}
inline void store_column(const Lanes* column, int rows, int count, std::complex<double>* z, int hx) {
    for (int k = 0; k < rows; ++k, z += hx) store(column[k], z, count);
}

// body(k0, count, buffers, plan) for the columns [k0, k0 + count) of half spectra with hx
// columns and ny rows, count <= kLanes, on any thread. buffers holds n_buffers columns of ny
// values, uninitialised; plan->exec(column, 1.0, forward) transforms one, unnormalized.
template <typename Body>
void column_pass(int hx, int ny, int n_buffers, int threads, Body body) {
    const auto plan = pocketfft::detail::get_plan<pocketfft::detail::pocketfft_c<double>>(static_cast<std::size_t>(ny));
    astroviper::pool::parallel_for(astroviper::fft::pass_threads(threads, static_cast<std::int64_t>(hx) * ny),
                                   (hx + kLanes - 1) / kLanes, [&](int begin, int end) {
                                       astroviper::Buf<Lanes> buffers(static_cast<std::size_t>(n_buffers) * ny);
                                       for (int b = begin; b < end; ++b) {
                                           const int k0 = b * kLanes;
                                           body(k0, std::min(kLanes, hx - k0), buffers.data(), *plan);
                                       }
                                   });
}

}  // namespace aspclean_fast::lanes
