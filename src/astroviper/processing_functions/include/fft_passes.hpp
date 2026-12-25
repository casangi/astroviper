#pragma once

// The passes by rows and by columns of the 2-D real transforms of fft.hpp, for a
// kernel that does not hold an image beside its spectrum: the caller makes the rows
// as they are transformed and takes them as they come out, and rows it never reads
// are not computed. Every line is transformed on its own, so rfft_rows with a forward
// column pass gives the bits of rfft2_half, and an inverse column pass with irfft_rows
// (factor 1 / (nx ny)) those of irfft2_half. The threads are those of thread_pool.hpp.

#include "fft.hpp"
#include "thread_pool.hpp"
#include "work_buffer.hpp"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>

namespace astroviper::fft {

constexpr int kFftBlock = 16;  // columns, and least rows, transformed together

// Threads for a pass over n_values values: below 4096 for each, waking a
// thread takes longer than it saves.
inline int pass_threads(int threads, std::int64_t n_values) {
    return astroviper::thread_count(threads, n_values >> 12);
}

// Copies n_rows rows of `count` values; the rows are from_stride and to_stride
// values apart.
template <typename T>
inline void copy_rows(const T* from, std::size_t from_stride, T* to, std::size_t to_stride, int n_rows, int count) {
    for (int r = 0; r < n_rows; ++r) std::copy_n(from + r * from_stride, count, to + r * to_stride);
}

// Half-spectrum rows, nx / 2 + 1 values each, of n_rows real rows of nx values:
// load(r, row) writes all values of row r, on any thread.
template <typename T, typename Load>
void rfft_rows(int nx, int n_rows, std::complex<T>* spec, int threads, Load load) {
    const std::size_t hx = nx / 2 + 1;
    astroviper::pool::parallel_for(
        pass_threads(threads, static_cast<std::int64_t>(nx) * n_rows), (n_rows + kFftBlock - 1) / kFftBlock,
        [&](int begin, int end) {
            Buf<T> rows(static_cast<std::size_t>(kFftBlock) * nx);
            for (int b = begin; b < end; ++b) {
                const int first = b * kFftBlock, count = std::min(kFftBlock, n_rows - first);
                for (int r = 0; r < count; ++r) load(first + r, rows.data() + static_cast<std::size_t>(r) * nx);
                pocketfft::r2c(pocketfft::shape_t{static_cast<std::size_t>(count), static_cast<std::size_t>(nx)},
                               pocketfft::stride_t{static_cast<std::ptrdiff_t>(nx * sizeof(T)),
                                                   static_cast<std::ptrdiff_t>(sizeof(T))},
                               pocketfft::stride_t{static_cast<std::ptrdiff_t>(hx * sizeof(std::complex<T>)),
                                                   static_cast<std::ptrdiff_t>(sizeof(std::complex<T>))},
                               std::size_t{1}, pocketfft::FORWARD, rows.data(), spec + first * hx, T(1), 1);
            }
        });
}

namespace detail {

// The real rows of nx values, times fct, of `count` half-spectrum rows, into rows [count][nx].
template <typename T>
inline void irfft_block(const std::complex<T>* spec, int nx, int count, T fct, T* rows) {
    const std::size_t hx = nx / 2 + 1;
    pocketfft::c2r(pocketfft::shape_t{static_cast<std::size_t>(count), static_cast<std::size_t>(nx)},
                   pocketfft::stride_t{static_cast<std::ptrdiff_t>(hx * sizeof(std::complex<T>)),
                                       static_cast<std::ptrdiff_t>(sizeof(std::complex<T>))},
                   pocketfft::stride_t{static_cast<std::ptrdiff_t>(nx * sizeof(T)),
                                       static_cast<std::ptrdiff_t>(sizeof(T))},
                   std::size_t{1}, pocketfft::BACKWARD, spec, rows, fct, 1);
}

}  // namespace detail

// The real rows of nx values, times fct, of n_rows half-spectrum rows: use(r, row)
// gets each row on the thread that made it, several rows at once, and may change it.
template <typename T, typename Use>
void irfft_rows(const std::complex<T>* spec, int nx, int n_rows, T fct, int threads, Use use) {
    const std::size_t hx = nx / 2 + 1;
    astroviper::pool::parallel_for(
        pass_threads(threads, static_cast<std::int64_t>(nx) * n_rows), (n_rows + kFftBlock - 1) / kFftBlock,
        [&](int begin, int end) {
            Buf<T> rows(static_cast<std::size_t>(kFftBlock) * nx);
            for (int b = begin; b < end; ++b) {
                const int first = b * kFftBlock, count = std::min(kFftBlock, n_rows - first);
                detail::irfft_block(spec + first * hx, nx, count, fct, rows.data());
                for (int r = 0; r < count; ++r) use(first + r, rows.data() + static_cast<std::size_t>(r) * nx);
            }
        });
}

// irfft_rows for sums over the rows in their order: make(r, row) gets each row, several
// at once, then use(r, row) one row at a time in the order of r, not always on the
// calling thread.
template <typename T, typename Make, typename Use>
void irfft_rows_in_order(const std::complex<T>* spec, int nx, int n_rows, T fct, int threads, Make make, Use use) {
    const std::size_t hx = nx / 2 + 1;
    threads = pass_threads(threads, static_cast<std::int64_t>(nx) * n_rows);
    // The threads wait for each other once a block: at least 8192 values.
    const int block = threads > 1 ? std::max(kFftBlock, 8192 / nx) : kFftBlock;
    auto rows_of = [&](int b, const Buf<T>& rows, auto each) {
        const int first = b * block;
        for (int r = 0; r < std::min(block, n_rows - first); ++r)
            each(first + r, rows.data() + static_cast<std::size_t>(r) * nx);
    };
    astroviper::pool::make_then_use(
        threads, (n_rows + block - 1) / block,
        [&] { return Buf<T>(static_cast<std::size_t>(std::min(block, n_rows)) * nx); },
        [&](int b, Buf<T>& rows) {
            const int first = b * block;
            detail::irfft_block(spec + first * hx, nx, std::min(block, n_rows - first), fct, rows.data());
            rows_of(b, rows, make);
        },
        [&](int b, Buf<T>& rows) { rows_of(b, rows, use); });
}

template <typename T, typename Use>
void irfft_rows_in_order(const std::complex<T>* spec, int nx, int n_rows, T fct, int threads, Use use) {
    irfft_rows_in_order(spec, nx, n_rows, fct, threads, [](int, const T*) {}, use);
}

// body(k0, count, block) for the columns [k0, k0 + count) of a half spectrum with
// hx columns and ny rows, on any thread; block is [ny][count], uninitialised.
template <typename T, typename Body>
void column_blocks(int hx, int ny, int threads, Body body) {
    astroviper::pool::parallel_for(pass_threads(threads, static_cast<std::int64_t>(hx) * ny),
                                   (hx + kFftBlock - 1) / kFftBlock, [&](int begin, int end) {
                                       Buf<std::complex<T>> block(static_cast<std::size_t>(ny) * kFftBlock);
                                       for (int b = begin; b < end; ++b) {
                                           const int k0 = b * kFftBlock;
                                           body(k0, std::min(kFftBlock, hx - k0), block.data());
                                       }
                                   });
}

// The transforms along y of a block [ny][count] of columns, in place and
// unnormalized in both directions.
template <typename T>
void fft_columns(std::complex<T>* block, int ny, int count, bool forward) {
    const pocketfft::stride_t stride{static_cast<std::ptrdiff_t>(count * sizeof(std::complex<T>)),
                                     static_cast<std::ptrdiff_t>(sizeof(std::complex<T>))};
    pocketfft::c2c(pocketfft::shape_t{static_cast<std::size_t>(ny), static_cast<std::size_t>(count)}, stride, stride,
                   pocketfft::shape_t{0}, forward, block, block, T(1), 1);
}

// Forward column pass, in place on spec [ny][hx].
template <typename T>
void rfft_columns(std::complex<T>* spec, int hx, int ny, int threads) {
    column_blocks<T>(hx, ny, threads, [&](int k0, int count, std::complex<T>* block) {
        copy_rows<std::complex<T>>(spec + k0, hx, block, count, ny, count);
        fft_columns(block, ny, count, pocketfft::FORWARD);
        copy_rows<std::complex<T>>(block, count, spec + k0, hx, ny, count);
    });
}

// Inverse column pass of the half spectrum value(kx, ky) with hx columns and ny
// rows: its rows [first, first + n_rows) go to spec [n_rows][hx].
template <typename T, typename Value>
void irfft_columns(int hx, int ny, int first, int n_rows, std::complex<T>* spec, int threads, Value value) {
    if (n_rows <= 0) return;
    column_blocks<T>(hx, ny, threads, [&](int k0, int count, std::complex<T>* block) {
        for (int ky = 0; ky < ny; ++ky)
            for (int k = 0; k < count; ++k) block[static_cast<std::size_t>(ky) * count + k] = value(k0 + k, ky);
        fft_columns(block, ny, count, pocketfft::BACKWARD);
        copy_rows<std::complex<T>>(block + static_cast<std::size_t>(first) * count, count, spec + k0, hx, n_rows, count);
    });
}

}  // namespace astroviper::fft
