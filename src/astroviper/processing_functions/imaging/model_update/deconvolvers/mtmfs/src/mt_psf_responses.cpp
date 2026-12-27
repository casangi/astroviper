#include "../include/mt_psf_responses.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "../include/mt_scales.hpp"
#include "scalar_buffer.hpp"

namespace mtmfs {

namespace {

// The even sides of the patch of the PSF that belongs to a scale: 20 times the width of a beam of
// 4 pixels and the scale, at most the image on each axis. The long axis of an image that is not
// square keeps its sidelobes.
std::array<int, 2> patch_shape(float scale, int nx, int ny) {
    constexpr float kBeam = 4.0f, kBeams = 20.0f;
    int extent = static_cast<int>(std::sqrt(kBeam * kBeam + scale * scale) * kBeams);
    if (extent < kBeam * kBeams) extent = static_cast<int>(kBeam * kBeams);
    extent -= extent % 2;
    std::array<int, 2> shape{std::min(extent, nx), std::min(extent, ny)};
    for (int& side : shape) side -= side % 2;
    return shape;
}

struct HessianFailure {
    int pivot_index = -1;
    double pivot = 0.0;
    double diagonal = 0.0;
    double minimum_pivot = 0.0;
};

// The inverse of a symmetric matrix [n][n] with positive eigenvalues, by its Cholesky factors.
bool invert_spd(const double* A, int n, double* Ainv, double rel_tol, HessianFailure& failure) {
    std::vector<double> L(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            double sum = A[static_cast<std::size_t>(i) * n + j];
            for (int k = 0; k < j; ++k)
                sum -= L[static_cast<std::size_t>(i) * n + k] * L[static_cast<std::size_t>(j) * n + k];
            if (i == j) {
                // Relative to the diagonal: a singular Hessian built in finite precision
                // leaves a round-off pivot of either sign. NaN fails the test too.
                const double diagonal = A[static_cast<std::size_t>(i) * n + i];
                const double minimum_pivot = rel_tol * diagonal;
                if (!(diagonal > 0.0) || !(sum > minimum_pivot)) {
                    failure = {i, sum, diagonal, minimum_pivot};
                    return false;
                }
                L[static_cast<std::size_t>(i) * n + i] = std::sqrt(sum);
            } else {
                L[static_cast<std::size_t>(i) * n + j] = sum / L[static_cast<std::size_t>(j) * n + j];
            }
        }
    std::vector<double> y(n), x(n);
    for (int col = 0; col < n; ++col) {
        for (int i = 0; i < n; ++i) {
            double s = (i == col) ? 1.0 : 0.0;
            for (int k = 0; k < i; ++k) s -= L[static_cast<std::size_t>(i) * n + k] * y[k];
            y[i] = s / L[static_cast<std::size_t>(i) * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            double s = y[i];
            for (int k = i + 1; k < n; ++k) s -= L[static_cast<std::size_t>(k) * n + i] * x[k];
            x[i] = s / L[static_cast<std::size_t>(i) * n + i];
        }
        for (int i = 0; i < n; ++i) Ainv[static_cast<std::size_t>(i) * n + col] = x[i];
    }
    return true;
}

double matrix_infinity_norm(const double* matrix, int n) {
    double norm = 0.0;
    for (int row = 0; row < n; ++row) {
        double row_sum = 0.0;
        for (int col = 0; col < n; ++col)
            row_sum += std::abs(matrix[static_cast<std::size_t>(row) * n + col]);
        norm = std::max(norm, row_sum);
    }
    return norm;
}

std::string hessian_context(int scale_index, float scale) {
    std::ostringstream message;
    message << " at scale index " << scale_index << " (scale=" << scale << " pixels)";
    return message.str();
}

// Whether n values are finite: 0 times any other value is not a number.
template <typename T>
bool all_finite(const T* a, int n) {
    Vector<T> zeros{};
    int k = 0;
    for (; k + VectorOf<T>::kLanes <= n; k += VectorOf<T>::kLanes) zeros += load<Vector<T>>(a + k) * static_cast<T>(0);
    T zero = static_cast<T>(0);
    for (int lane = 0; lane < VectorOf<T>::kLanes; ++lane) zero += zeros[lane];
    for (; k < n; ++k) zero += load<T>(a + k) * static_cast<T>(0);
    return zero == static_cast<T>(0);
}

}  // namespace

template <typename T>
bool all_finite(const T* planes, int n_planes, int nx, int ny, std::ptrdiff_t stride, int threads) {
    std::atomic<bool> is_finite{true};
    const std::int64_t n_rows = static_cast<std::int64_t>(n_planes) * ny;
    astroviper::pool::parallel_for(astroviper::pool::threads_for(threads, static_cast<double>(n_rows) * nx, 1 << 18),
                                   n_rows, [&](std::int64_t begin, std::int64_t end) {
                                       for (std::int64_t row = begin; row < end && is_finite; ++row)
                                           if (!all_finite(planes + row / ny * stride + row % ny * nx, nx))
                                               is_finite = false;
                                   });
    return is_finite;
}

template <typename T>
PsfResponses<T>::PsfResponses(int n_terms, int nx, int ny, std::vector<float> scales, int threads)
    : n_terms_(n_terms), scales_(std::move(scales)), grid_(nx, ny), shapes_(scales_.size()), spectra_(scales_.size()),
      support_(patch_shape(scales_.back(), nx, ny)), responses_(index(n_scales(), 0)) {
    astroviper::give_back_free_memory(grid_.size() * sizeof(Columns));  // of the steps before, for the spectra
    for (int s = 0; s < n_scales(); ++s) {
        // The numbers do not depend on the size of the image: the scale is made without the pixels
        // around it, which are 0.
        const int side = 2 * reach(s) + 1, i0 = nx / 2 - reach(s), j0 = ny / 2 - reach(s);
        shapes_[s].resize(static_cast<std::size_t>(side) * side);
        make_scale<T>(shapes_[s].data(), side, side, scales_[s]);
        make_room(spectra_[s], grid_.size());
        grid_.forward(spectra_[s].data(), j0, j0 + side - 1, threads, [&](int iy, T* row) {
            std::fill_n(row, nx, static_cast<T>(0));
            std::copy_n(shapes_[s].data() + static_cast<std::size_t>(iy - j0) * side, std::min(side, nx - i0), row + i0);
            return static_cast<const T*>(row);
        });
    }
}

template <typename T>
void PsfResponses<T>::take(const T* psf, std::ptrdiff_t stride, int threads) {
    std::vector<Pair> pairs;
    for (int s = 0; s < n_scales(); ++s) pairs.push_back({s, s});
    take_pairs(psf, stride, pairs, support_, true, threads);
}

template <typename T>
void PsfResponses<T>::take(const T* psf, std::ptrdiff_t stride, const std::vector<bool>& is_searched,
                           std::array<int, 2> reach, int threads) {
    std::vector<Pair> pairs;
    for (int larger = 0; larger < n_scales(); ++larger)
        for (int smaller = 0; smaller <= larger; ++smaller)
            if (larger == smaller || (is_searched[larger] && is_searched[smaller])) pairs.push_back({larger, smaller});
    take_pairs(psf, stride, pairs, reach, false, threads);
}

template <typename T>
void PsfResponses<T>::take_pairs(const T* psf, std::ptrdiff_t stride, const std::vector<Pair>& pairs,
                                 std::array<int, 2> reach, bool keeps_spectra, int threads) {
    const int nx = grid_.nx(), ny = grid_.ny();
    hessians_.clear();
    if (!all_finite(psf, n_orders(), nx, ny, stride, threads)) throw std::invalid_argument("psf must be finite");
    find_peak(psf);

    const int centre_x = support_[0] / 2, centre_y = support_[1] / 2;
    kept_ = Box{0, 0, support_[0] - 1, support_[1] - 1}.overlap(
        {centre_x - reach[0], centre_y - reach[1], centre_x + reach[0], centre_y + reach[1]});
    const std::size_t half_row = 2 * SpectrumGrid<T>::kLanes * grid_.row_size();
    holds_half_rows_ = 10 * half_row <= 11 * static_cast<std::size_t>(kept_.width());
    row_stride_ = holds_half_rows_ ? half_row : static_cast<std::size_t>(kept_.width());
    for (Response& response : responses_) response.is_made = false;
    begin(pairs);

    std::vector<Product> products;
    psf_spectra_.resize(keeps_spectra ? n_orders() : 1);
    for (int order = 0; order < n_orders(); ++order) {
        astroviper::Buf<Columns>& spectrum = psf_spectra_[keeps_spectra ? order : 0];
        make_room(spectrum, grid_.size());
        const T* const plane = psf + order * stride;
        grid_.forward(spectrum.data(), 0, ny - 1, threads,
                      [&](int iy, T*) { return plane + static_cast<std::size_t>(iy) * nx; });
        for (const Pair& pair : pairs) products.push_back({order, pair});
        if (keeps_spectra && order + 1 < n_orders()) continue;
        multiply(products, threads);
        products.clear();
    }
    if (!keeps_spectra) psf_spectra_.clear();
    make_hessians(threads);
}

// The pixel of the largest magnitude of the Taylor order 0 near the centre of the image.
template <typename T>
void PsfResponses<T>::find_peak(const T* psf) {
    const int nx = grid_.nx(), ny = grid_.ny();
    const std::array<int, 2> size = patch_shape(0.0f, nx, ny);
    const int i0 = nx / 2 - size[0] / 2, j0 = ny / 2 - size[1] / 2;
    T largest = static_cast<T>(0);
    for (int j = j0; j < j0 + size[1]; ++j)
        for (int i = i0; i < i0 + size[0]; ++i) {
            const T value = std::abs(astroviper::scalar_load(psf, static_cast<std::size_t>(j) * nx + i));
            if (value > largest) {
                largest = value;
                peak_ = {i, j};
            }
        }
    if (!(largest > static_cast<T>(0)))
        throw std::invalid_argument("Taylor-zero PSF must have a non-zero absolute peak");
}

template <typename T>
void PsfResponses<T>::make(int m, const std::vector<bool>& is_searched, int threads) {
    std::vector<Pair> pairs;
    for (int s = 0; s < n_scales(); ++s)
        if (is_searched[s] && !response(s, m).is_made) pairs.push_back({std::max(s, m), std::min(s, m)});
    if (pairs.empty()) return;
    begin(pairs);
    std::vector<Product> products;
    for (int order = 0; order < n_orders(); ++order)
        for (const Pair& pair : pairs) products.push_back({order, pair});
    multiply(products, threads);
}

// The storage of the responses of pairs of scales, whose orders are made next. A row outside of the image is 0.
template <typename T>
void PsfResponses<T>::begin(const std::vector<Pair>& pairs) {
    const int first = peak_[1] - support_[1] / 2 + kept_.j0;  // the image row of the row 0
    const std::size_t size = n_orders() * row_stride_;
    for (const Pair& pair : pairs) {
        Response& response = responses_[index(pair[0], pair[1])];
        make_room(response.values, kept_.height() * size);
        response.has_row.assign(kept_.height(), !holds_half_rows_);
        response.is_made = true;
        for (int row = 0; row < kept_.height(); ++row)
            if (first + row < 0 || first + row >= grid_.ny()) {
                response.has_row[row] = 1;
                std::fill_n(response.values.data() + row * size, size, static_cast<T>(0));
            }
    }
}

// The rows of the responses, or first their half spectra. Products of one order and larger scale follow each other.
template <typename T>
void PsfResponses<T>::multiply(const std::vector<Product>& products, int threads) {
    const int nx = grid_.nx(), ny = grid_.ny();
    // The rows inside of the image, and the row of the grid that has the first of them.
    const int first = peak_[1] - support_[1] / 2 + kept_.j0;
    const int begin = std::clamp(-first, 0, kept_.height()), end = std::clamp(ny - first, begin, kept_.height());
    const std::size_t n_rows = end - begin;
    if (n_rows == 0) return;
    const int first_on_grid = (first + begin + grid_.origin(ny, 2)) % ny;
    const auto values = [&](const Product& product, int row) {
        return response(product.scales[0], product.scales[1]).values.data() +
               (static_cast<std::size_t>(row) * n_orders() + product.order) * row_stride_;
    };

    // Half spectra that do not lie in the responses are made for two products at a time: so they need
    // not more memory than other parts of a clean.
    const std::size_t at_once = holds_half_rows_ ? products.size() : 2, row_size = grid_.row_size();
    astroviper::Buf<Columns> half_rows;
    for (std::size_t p0 = 0; p0 < products.size(); p0 += at_once) {
        const std::size_t n_products = std::min(at_once, products.size() - p0);
        const Product* const some = products.data() + p0;
        if (!holds_half_rows_) make_room(half_rows, n_products * n_rows * row_size);
        const auto half_row = [&](std::size_t p, int row) {
            return holds_half_rows_ ? reinterpret_cast<Columns*>(values(some[p], row))
                                    : half_rows.data() + (p * n_rows + (row - begin)) * row_size;
        };
        grid_.for_groups(threads, static_cast<int>(n_products), 2, [&](int group, int count, Columns* scratch) {
            const std::size_t at = static_cast<std::size_t>(group) * ny;
            Columns* const product = scratch + static_cast<std::size_t>(count) * ny;
            for (std::size_t p = 0; p < n_products; ++p) {
                const auto& [order, scales] = some[p];
                if (p == 0 || order != some[p - 1].order || scales[0] != some[p - 1].scales[0])
                    grid_.multiply(psf_spectra_[psf_spectra_.size() == 1 ? 0 : order].data() + at,
                                   spectrum(scales[0]) + at, scratch, count);
                grid_.multiply(scratch, spectrum(scales[1]) + at, product, count);
                grid_.backward_columns(product, count);
                for (int row = begin, from = first_on_grid; row < end; ++row) {
                    Columns* const to = half_row(p, row) + group;
                    for (int g = 0; g < count; ++g) to[g] = product[static_cast<std::size_t>(g) * ny + from];
                    if (++from == ny) from = 0;
                }
            }
        });
        if (holds_half_rows_) continue;
        grid_.backward_rows(
            static_cast<std::int64_t>(n_products * n_rows), grid_.origin(nx, 2), threads,
            [&](std::int64_t i) { return half_rows.data() + i * row_size; },
            [&](std::int64_t i, const T* row) { cut(row, values(some[i / n_rows], begin + static_cast<int>(i % n_rows))); });
    }
}

// The part of an image row that a response has. It is 0 outside of the image.
template <typename T>
void PsfResponses<T>::cut(const T* image_row, T* values) const {
    const int first = peak_[0] - support_[0] / 2 + kept_.i0, n = kept_.width();
    const int begin = std::clamp(-first, 0, n), end = std::clamp(grid_.nx() - first, begin, n);
    std::fill(values, values + begin, static_cast<T>(0));
    std::copy(image_row + first + begin, image_row + first + end, values + begin);
    std::fill(values + end, values + n, static_cast<T>(0));
}

template <typename T>
void PsfResponses<T>::make_rows(int threads) {
    if (missing_.empty()) return;
    grid_.backward_rows(
        static_cast<std::int64_t>(missing_.size()), grid_.origin(grid_.nx(), 2), threads,
        [&](std::int64_t i) { return reinterpret_cast<const Columns*>(missing_[i]); },
        [&](std::int64_t i, const T* row) { cut(row, missing_[i]); });
    missing_.clear();
}

template <typename T>
void PsfResponses<T>::make_hessians(int threads) {
    const int nt = n_terms_;
    const std::size_t size = static_cast<std::size_t>(nt) * nt;
    for (int s = 0; s < n_scales(); ++s) ask_for_row(response(s, s), 0);
    make_rows(threads);
    std::vector<double> hessians(n_scales() * size), inverses(n_scales() * size), condition_numbers(n_scales());
    for (int s = 0; s < n_scales(); ++s) {
        double* const hessian = hessians.data() + s * size;
        double* const inverse = inverses.data() + s * size;
        for (int t1 = 0; t1 < nt; ++t1)
            for (int t2 = 0; t2 < nt; ++t2)
                hessian[t1 * nt + t2] = static_cast<double>(row(response(s, s), 0)[(t1 + t2) * row_stride_]);
        if (!(hessian[0] > 0.0)) {
            std::ostringstream message;
            message << "Invalid Taylor Hessian" << hessian_context(s, scales_[s]) << ": H[0,0]=" << hessian[0]
                    << " must be finite and greater than zero";
            throw std::runtime_error(message.str());
        }
        HessianFailure failure;
        if (!invert_spd(hessian, nt, inverse, 100 * std::numeric_limits<T>::epsilon(), failure)) {
            std::ostringstream message;
            message << "Non-invertible Hessian" << hessian_context(s, scales_[s]) << ": Taylor pivot "
                    << failure.pivot_index << " is " << failure.pivot << "; required > " << failure.minimum_pivot
                    << " (diagonal=" << failure.diagonal << ")";
            throw std::runtime_error(message.str());
        }
        condition_numbers[s] = matrix_infinity_norm(hessian, nt) * matrix_infinity_norm(inverse, nt);
        if (!std::isfinite(condition_numbers[s]))
            throw std::runtime_error("Invalid inverse Taylor Hessian" + hessian_context(s, scales_[s]) +
                                     ": condition number is non-finite");
    }
    hessians_ = std::move(hessians);
    inverse_hessians_ = std::move(inverses);
    condition_numbers_ = std::move(condition_numbers);
}

template bool all_finite<float>(const float*, int, int, int, std::ptrdiff_t, int);
template bool all_finite<double>(const double*, int, int, int, std::ptrdiff_t, int);
template class PsfResponses<float>;
template class PsfResponses<double>;

}  // namespace mtmfs
