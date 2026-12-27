#pragma once

// The convolutions of MT-MFS on the periodic grid of an image: a few spectra, many products of
// them, and of each result only the rows that are read.
//
// pocketfft transforms several lines together, each in one lane of the vectors of the
// processor. The half spectra lie in this form here, so that their products and the transforms
// along y need no copy: [group][ky] of the real and the imaginary parts of kLanes columns.
// Every line is transformed on its own. So the values have the bits of rfft2_half and
// irfft2_half (fft.hpp), with any number of threads.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

#include "fft_passes.hpp"
#include "work_buffer.hpp"

namespace mtmfs {

// The numbers that one instruction works on: 16 bytes, which every processor here has.
template <typename T>
struct VectorOf {
    static constexpr int kLanes = 16 / sizeof(T);
    typedef T type __attribute__((vector_size(16)));
};
template <typename T>
using Vector = typename VectorOf<T>::type;

// A V, a vector or one number, from and to memory of any alignment.
template <typename V, typename T>
inline V load(const T* from) {
    V v;
    std::memcpy(&v, from, sizeof(V));
    return v;
}
template <typename V, typename T>
inline void store(T* to, V v) {
    std::memcpy(to, &v, sizeof(V));
}

// Makes room for n values. Where the system can, it gives large pages for a large array: small ones are so
// many that their first use takes as long as the transforms that fill them.
template <typename T>
void make_room(astroviper::Buf<T>& array, std::size_t n) {
    [[maybe_unused]] const T* const before = array.data();
    array.resize(n);
#ifdef MADV_HUGEPAGE
    if (array.data() != before && n * sizeof(T) >= astroviper::kMappedBytes)
        madvise(array.data(), n * sizeof(T), MADV_HUGEPAGE);
#endif
}

// Makes the rows of a square of numbers its columns.
inline void transpose(std::array<Vector<float>, 4>& v) {
    const Vector<float> a = __builtin_shufflevector(v[0], v[1], 0, 4, 1, 5);
    const Vector<float> b = __builtin_shufflevector(v[2], v[3], 0, 4, 1, 5);
    const Vector<float> c = __builtin_shufflevector(v[0], v[1], 2, 6, 3, 7);
    const Vector<float> d = __builtin_shufflevector(v[2], v[3], 2, 6, 3, 7);
    v = {__builtin_shufflevector(a, b, 0, 1, 4, 5), __builtin_shufflevector(a, b, 2, 3, 6, 7),
         __builtin_shufflevector(c, d, 0, 1, 4, 5), __builtin_shufflevector(c, d, 2, 3, 6, 7)};
}
inline void transpose(std::array<Vector<double>, 2>& v) {
    v = {__builtin_shufflevector(v[0], v[1], 0, 2), __builtin_shufflevector(v[0], v[1], 1, 3)};
}

template <typename T>
class SpectrumGrid {
public:
    static constexpr int kLanes = VectorOf<T>::kLanes;
    static constexpr int kGroups = 2;  // groups of columns that a thread takes at a time: 64 bytes of a row
    using Columns = pocketfft::detail::cmplx<Vector<T>>;

    SpectrumGrid(int nx, int ny)
        : nx_(nx), ny_(ny), n_groups_(nx / 2 / kLanes + 1),
          along_x_(pocketfft::detail::get_plan<pocketfft::detail::pocketfft_r<T>>(nx)),
          along_y_(pocketfft::detail::get_plan<pocketfft::detail::pocketfft_c<T>>(ny)) {}

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    int n_groups() const { return n_groups_; }
    std::size_t size() const { return static_cast<std::size_t>(n_groups_) * ny_; }  // of a spectrum
    // The distance of the rows of a half spectrum [row][group]: each begins where 64 bytes do.
    std::size_t row_size() const { return (n_groups_ + kGroups - 1) / kGroups * kGroups; }

    // The convolution with a kernel whose centre is the pixel n / 2 of an axis with n pixels moves
    // the image by as much. After n_kernels of them its pixel 0 is this one of the grid.
    static int origin(int n, int n_kernels) { return n_kernels * (n / 2) % n; }

    // The half spectrum of an image: row(iy, buffer) returns the nx pixels of a row, on any thread,
    // in its own memory or in the buffer. The rows outside of [first, last] are 0.
    template <typename Row>
    void forward(Columns* spectrum, int first, int last, int threads, Row row) const {
        astroviper::Buf<T> zeros(nx_);
        std::fill_n(zeros.data(), nx_, static_cast<T>(0));
        astroviper::Buf<Vector<T>> of_zeros(line_size());  // these have both signs
        transform_rows(filled(zeros.data()), of_zeros.data());
        astroviper::pool::parallel_for(
            astroviper::fft::pass_threads(threads, static_cast<std::int64_t>(nx_) * ny_), (ny_ + kLanes - 1) / kLanes,
            [&](int begin, int end) {
                astroviper::Buf<T> buffer(static_cast<std::size_t>(kLanes) * nx_);
                astroviper::Buf<Vector<T>> line(line_size());
                for (int part = begin; part < end; ++part) {
                    const int j0 = part * kLanes, count = std::min(kLanes, ny_ - j0);
                    const bool is_zero = j0 > last || j0 + count <= first;
                    if (!is_zero) {
                        Rows rows = filled(zeros.data());
                        for (int l = std::max(0, first - j0); l < std::min(count, last + 1 - j0); ++l)
                            rows[l] = row(j0 + l, buffer.data() + static_cast<std::size_t>(l) * nx_);
                        transform_rows(rows, line.data());
                    }
                    const Vector<T>* half = is_zero ? of_zeros.data() : line.data();
                    for (int group = 0; group < n_groups_; ++group, half += 2 * kLanes) {
                        std::array<Vector<T>, kLanes> real, imaginary;
                        for (int l = 0; l < kLanes; ++l) {
                            real[l] = half[2 * l];
                            imaginary[l] = half[2 * l + 1];
                        }
                        transpose(real);
                        transpose(imaginary);
                        Columns* const to = spectrum + static_cast<std::size_t>(group) * ny_ + j0;
                        for (int l = 0; l < count; ++l) {
                            to[l].r = real[l];
                            to[l].i = imaginary[l];
                        }
                    }
                }
            });
        for_groups(threads, 1, 0, [&](int group, int count, Columns*) {
            for (int g = group; g < group + count; ++g)
                along_y_->exec(spectrum + static_cast<std::size_t>(g) * ny_, static_cast<T>(1), true);
        });
    }

    // body(group, count, scratch) for the groups [group, group + count) of the columns, at most
    // kGroups, on any thread. It makes n_transforms of each column, and scratch has room for
    // n_scratch times kGroups of the groups.
    template <typename Body>
    void for_groups(int threads, int n_transforms, int n_scratch, Body body) const {
        const std::int64_t n_values = static_cast<std::int64_t>(n_transforms) * (nx_ / 2 + 1) * ny_;
        astroviper::pool::parallel_for(
            astroviper::fft::pass_threads(threads, n_values), (n_groups_ + kGroups - 1) / kGroups,
            [&](int begin, int end) {
                astroviper::Buf<Columns> scratch(static_cast<std::size_t>(n_scratch) * kGroups * ny_);
                for (int part = begin; part < end; ++part)
                    body(part * kGroups, std::min(kGroups, n_groups_ - part * kGroups), scratch.data());
            });
    }

    // to = a * b for `count` groups of columns, with the bits of std::complex for finite products.
    void multiply(const Columns* a, const Columns* b, Columns* to, int count) const {
        const std::size_t n = static_cast<std::size_t>(count) * ny_;
        for (std::size_t k = 0; k < n; ++k) {
            const Vector<T> real = a[k].r * b[k].r - a[k].i * b[k].i;
            to[k].i = a[k].r * b[k].i + a[k].i * b[k].r;
            to[k].r = real;
        }
    }

    // The transforms along y of `count` groups of columns of a product, in place.
    void backward_columns(Columns* columns, int count) const {
        for (int g = 0; g < count; ++g)
            along_y_->exec(columns + static_cast<std::size_t>(g) * ny_, static_cast<T>(1), false);
    }

    // The last transforms, along x: from(i) has the n_groups() groups of the row i of a half
    // spectrum after those along y, and to(i, row) gets its nx pixels, from the pixel `first` of
    // the grid on, both on any thread. `to` may write where `from` was read.
    template <typename From, typename To>
    void backward_rows(std::int64_t n_rows, int first, int threads, From from, To to) const {
        const T factor = static_cast<T>(1) / (static_cast<T>(nx_) * static_cast<T>(ny_));
        astroviper::pool::parallel_for(
            astroviper::fft::pass_threads(threads, nx_ * n_rows), (n_rows + kLanes - 1) / kLanes,
            [&](std::int64_t begin, std::int64_t end) {
                astroviper::Buf<T> rows(static_cast<std::size_t>(kLanes) * nx_);
                astroviper::Buf<Vector<T>> line(line_size());
                for (std::int64_t i0 = begin * kLanes; i0 < std::min(end * kLanes, n_rows); i0 += kLanes) {
                    const int count = static_cast<int>(std::min<std::int64_t>(kLanes, n_rows - i0));
                    std::array<const Columns*, kLanes> spectra;
                    for (int l = 0; l < kLanes; ++l) spectra[l] = from(i0 + std::min(l, count - 1));
                    Vector<T>* half = line.data();
                    for (int group = 0; group < n_groups_; ++group, half += 2 * kLanes) {
                        std::array<Vector<T>, kLanes> real, imaginary;
                        for (int l = 0; l < kLanes; ++l) {
                            real[l] = spectra[l][group].r;
                            imaginary[l] = spectra[l][group].i;
                        }
                        transpose(real);
                        transpose(imaginary);
                        for (int l = 0; l < kLanes; ++l) {
                            half[2 * l] = real[l];
                            half[2 * l + 1] = imaginary[l];
                        }
                    }
                    line[1] = line[0];  // see transform_rows()
                    along_x_->exec(line.data() + 1, factor, false);
                    to_rows(line.data() + 1 + first, nx_ - first, rows.data());
                    to_rows(line.data() + 1, first, rows.data() + nx_ - first);
                    for (int l = 0; l < count; ++l)
                        to(i0 + l, static_cast<const T*>(rows.data() + static_cast<std::size_t>(l) * nx_));
                }
            });
    }

private:
    using Rows = std::array<const T*, kLanes>;

    static Rows filled(const T* row) {
        Rows rows;
        rows.fill(row);
        return rows;
    }
    // The real and imaginary parts of all groups, and one number more.
    std::size_t line_size() const { return 2 * static_cast<std::size_t>(kLanes) * n_groups_ + 1; }

    // The real and imaginary parts of the half spectra of kLanes rows, one after the other. pocketfft
    // leaves out the imaginary part of the column 0, which is 0: its numbers begin at the place 1.
    void transform_rows(const Rows& rows, Vector<T>* half) const {
        int i = 0;
        for (; i + kLanes <= nx_; i += kLanes) {
            std::array<Vector<T>, kLanes> v;
            for (int l = 0; l < kLanes; ++l) v[l] = load<Vector<T>>(rows[l] + i);
            transpose(v);
            for (int l = 0; l < kLanes; ++l) half[1 + i + l] = v[l];
        }
        for (; i < nx_; ++i)
            for (int l = 0; l < kLanes; ++l) half[1 + i][l] = load<T>(rows[l] + i);
        along_x_->exec(half + 1, static_cast<T>(1), true);
        half[0] = half[1];
        half[1] = Vector<T>{};
        std::fill(half + 1 + nx_, half + line_size(), Vector<T>{});
    }

    // n pixels of kLanes rows, which are nx values apart.
    void to_rows(const Vector<T>* line, int n, T* rows) const {
        int i = 0;
        for (; i + kLanes <= n; i += kLanes) {
            std::array<Vector<T>, kLanes> v;
            for (int l = 0; l < kLanes; ++l) v[l] = line[i + l];
            transpose(v);
            for (int l = 0; l < kLanes; ++l) store(rows + static_cast<std::size_t>(l) * nx_ + i, v[l]);
        }
        for (; i < n; ++i)
            for (int l = 0; l < kLanes; ++l) rows[static_cast<std::size_t>(l) * nx_ + i] = line[i][l];
    }

    int nx_, ny_, n_groups_;
    std::shared_ptr<pocketfft::detail::pocketfft_r<T>> along_x_;
    std::shared_ptr<pocketfft::detail::pocketfft_c<T>> along_y_;
};

}  // namespace mtmfs
