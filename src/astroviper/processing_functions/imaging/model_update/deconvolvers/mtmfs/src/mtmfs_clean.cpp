// Stateless MTMFS CLEAN: one-shot free functions. Working state is owned by the
// call and freed on return. Port of
// CASA stdcleaner/StdMultiTermCleaner.cc (casacore-free MultiTermMatrixCleaner)
// with caller-owned residual/model (no copies) and a per-call delta model
// instead of the casacore initial-model snapshot.

#include "../include/mtmfs_clean.hpp"
#include "scalar_buffer.hpp"
#include "fft_passes.hpp"
#include "work_buffer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "../include/mt_image_math.hpp"
#include "../include/mt_scales.hpp"

namespace mtmfs {

namespace {

using astroviper::Buf;

// Inclusive pixel box [i0, i1] x [j0, j1]; empty when i1 < i0. An array on the
// box holds its pixels row by row.
struct Box {
    int i0 = 0, j0 = 0, i1 = -1, j1 = -1;

    bool empty() const { return i1 < i0 || j1 < j0; }
    int width() const { return i1 - i0 + 1; }
    std::size_t size() const { return empty() ? 0 : static_cast<std::size_t>(width()) * (j1 - j0 + 1); }
    bool holds(int i, int j) const { return i >= i0 && i <= i1 && j >= j0 && j <= j1; }
    std::size_t at(int i, int j) const { return static_cast<std::size_t>(j - j0) * width() + (i - i0); }
    Box overlap(const Box& o) const {
        return {std::max(i0, o.i0), std::max(j0, o.j0), std::min(i1, o.i1), std::min(j1, o.j1)};
    }
};

// Signed value and pixel of the element of the largest magnitude.
template <typename T>
struct PeakResult {
    T value = static_cast<T>(0);
    int ix = 0;
    int iy = 0;
};

// The largest magnitude of a * w, of which both are arrays on `box`, in an
// image of nx x ny whose other pixels have the weight 0, and its first position
// in storage order (0 at (0, 0) without one). It is casacore's
// findMaxAbsMask(): the extrema start at the image's first pixel. With `Sum`,
// sum_squares gets the sum of the squares of a * w.
template <bool Sum, typename T, typename W>
PeakResult<T> find_max_abs_mask(const T* a, const W* w, int nx, int ny, const Box& box, double& sum_squares) {
    T mn = 0, mx = 0;
    int mnI = 0, mnJ = 0, mxI = 0, mxJ = 0;
    if (box.i0 == 0 && box.j0 == 0 && box.i1 == nx - 1 && box.j1 == ny - 1) mn = mx = a[0] * static_cast<T>(w[0]);
    double sum = 0.0;
    for (int j = box.j0; j <= box.j1; ++j) {
        const std::size_t row = box.at(box.i0, j);
        for (int i = box.i0; i <= box.i1; ++i) {
            const std::size_t k = row + (i - box.i0);
            const T v = a[k] * static_cast<T>(w[k]);
            if constexpr (Sum) sum += static_cast<double>(v) * static_cast<double>(v);
            if (v > mx) { mx = v; mxI = i; mxJ = j; }
            if (v < mn) { mn = v; mnI = i; mnJ = j; }
        }
    }
    if constexpr (Sum) sum_squares = sum;
    PeakResult<T> result{mx, mxI, mxJ};
    if (std::abs(mn) > std::abs(mx)) result = {mn, mnI, mnJ};
    return result;
}

int beam_patch_extent(float max_scale_size, float psf_beam, float nbeams) {
    int psupport = static_cast<int>(std::sqrt(psf_beam * psf_beam + max_scale_size * max_scale_size) * nbeams);
    if (psupport < psf_beam * nbeams) psupport = static_cast<int>(psf_beam * nbeams);
    if (psupport % 2 != 0) psupport -= 1;
    return psupport;
}

std::array<int, 2> beam_patch_shape(float max_scale_size, int nx, int ny, float psf_beam, float nbeams) {
    const int extent = beam_patch_extent(max_scale_size, psf_beam, nbeams);
    std::array<int, 2> shape{std::min(extent, nx), std::min(extent, ny)};
    // Preserve the existing even-sized centring convention independently on
    // each axis. Do not clamp both axes to min(nx, ny): on a rectangular image
    // that discards valid PSF sidelobes along the long axis.
    for (int& size : shape)
        if (size % 2 != 0) --size;
    return shape;
}

inline int clampi(int v, int lo, int hi) { return std::max(lo, std::min(v, hi)); }

void verify_box(std::array<int, 2>& blc, std::array<int, 2>& trc, const std::array<int, 2>& shape) {
    for (int i = 0; i < 2; ++i) {
        blc[i] = clampi(blc[i], 0, shape[i] - 1);
        trc[i] = clampi(trc[i], 0, shape[i] - 1);
        if (trc[i] < blc[i]) trc[i] = blc[i];
    }
}

void make_boxes_same_size(std::array<int, 2>& blc1, std::array<int, 2>& trc1, std::array<int, 2>& blc2,
                          std::array<int, 2>& trc2) {
    for (int i = 0; i < 2; ++i) {
        const int shape1 = trc1[i] - blc1[i];
        const int shape2 = trc2[i] - blc2[i];
        if (shape1 == shape2) continue;
        const int min_length = std::min(shape1, shape2);
        const int inc1 = shape1 - min_length;
        const int inc2 = shape2 - min_length;
        blc1[i] += inc1 / 2;
        trc1[i] -= inc1 / 2 + (inc1 % 2 != 0 ? 1 : 0);
        blc2[i] += inc2 / 2;
        trc2[i] -= inc2 / 2 + (inc2 % 2 != 0 ? 1 : 0);
    }
}

struct HessianFailure {
    int pivot_index = -1;
    double pivot = 0.0;
    double diagonal = 0.0;
    double minimum_pivot = 0.0;
};

bool invert_spd(const std::vector<double>& A, int n, std::vector<double>& Ainv, double rel_tol,
                HessianFailure& failure) {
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
    Ainv.assign(static_cast<std::size_t>(n) * n, 0.0);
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

double matrix_infinity_norm(const std::vector<double>& matrix, int n) {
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

template <typename T>
bool all_finite(const T* a, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) if (!std::isfinite(astroviper::scalar_load(a, i))) return false;
    return true;
}

template <typename T>
bool all_finite_stack(const T* stack, int n_planes, std::size_t nimg, std::ptrdiff_t stride) {
    for (int plane = 0; plane < n_planes; ++plane)
        if (!all_finite(stack + plane * stride, nimg)) return false;
    return true;
}

void check_geometry(int nterms, int nx, int ny) {
    if (nterms < 1 || nterms > kMaxTaylorTerms)
        throw std::invalid_argument("nterms must be in [1, " + std::to_string(kMaxTaylorTerms) + "]");
    if (nx < 2 || ny < 2) throw std::invalid_argument("image dimensions must be >= 2 pixels");
}

// The largest size sqrt(R^T H^-1 R) of the residual R of all Taylor terms at one pixel,
// inside the mask. H^-1 is that of scale 0.
template <typename T>
T largest_size(const T* residual, std::ptrdiff_t term_stride, const deconvolvers::CleanMask<T>& mask,
               const std::vector<double>& inverse_hessian, int nterms, std::size_t nimg) {
    double largest = 0.0;
    for (std::size_t k = 0; k < nimg; ++k) {
        if (mask.given() && mask.at(k) == static_cast<T>(0)) continue;
        std::array<double, kMaxTaylorTerms> r{};
        for (int t = 0; t < nterms; ++t) r[t] = astroviper::scalar_load(residual + t * term_stride, k);
        double size = 0.0;
        for (int t1 = 0; t1 < nterms; ++t1)
            for (int t2 = 0; t2 < nterms; ++t2)
                size += r[t1] * inverse_hessian[static_cast<std::size_t>(t1) * nterms + t2] * r[t2];
        largest = std::max(largest, size);
    }
    return static_cast<T>(std::sqrt(largest));
}

// Per-call working state. Constructed, used, destroyed inside one free function.
template <typename T>
struct Work {
    using complex_t = std::complex<T>;

    int nx = 0, ny = 0, ncx = 0, nterms = 0, npsf = 0, nscales = 0, threads = 1;
    TermStrides strides;
    int psf_peak_x = 0, psf_peak_y = 0, psf_support = 0, psf_support_x = 0, psf_support_y = 0;
    float small_scale_bias = 0.0f;

    std::vector<float> scales;
    std::vector<T> scale_bias;
    std::vector<Buf<complex_t>> scale_ft;     // the spectrum of each scale, until the search arrays are made
    Buf<T> vec_scales;                        // the patch of each scale (scale_patch)
    std::vector<std::vector<double>> mat_a;
    std::vector<std::vector<double>> inv_mat_a;
    std::vector<double> hessian_condition_number;
    Buf<T> cube_a;  // the PSF convolved with two scales: patches (psf_patch)
    Box kept;       // the pixels of a patch of the PSF that cube_a holds

    std::size_t nimg() const { return static_cast<std::size_t>(nx) * ny; }
    std::size_t nspec() const { return static_cast<std::size_t>(ny) * ncx; }
    std::size_t patch_size() const { return static_cast<std::size_t>(psf_support_x) * psf_support_y; }
    T* scale_patch(int scale) { return vec_scales.data() + static_cast<std::size_t>(scale) * patch_size(); }
    // The patch of the PSF Taylor order t1 + t2 convolved with the scales s1 and s2, an array on `kept`.
    T* psf_patch(int t1, int t2, int s1, int s2) {
        const int S1 = std::max(s1, s2), S2 = std::min(s1, s2);
        const int index = (t1 + t2) * (nscales * (nscales + 1) / 2) + (S1 * (S1 + 1) / 2 + S2);
        return cube_a.data() + static_cast<std::size_t>(index) * kept.size();
    }

    void init(int nt, int inx, int iny, const std::vector<float>& user_scales, float bias,
              int processing_function_threads, TermStrides term_strides) {
        check_geometry(nt, inx, iny);
        nterms = nt;
        npsf = 2 * nt - 1;
        nx = inx;
        ny = iny;
        ncx = nx / 2 + 1;
        threads = processing_function_threads;
        scales = effective_scales(user_scales, nx, ny);
        nscales = static_cast<int>(scales.size());
        small_scale_bias = clamp_small_scale_bias(bias);
        const std::ptrdiff_t plane = static_cast<std::ptrdiff_t>(nimg());
        for (std::ptrdiff_t* stride : {&term_strides.residual, &term_strides.model, &term_strides.psf}) {
            if (*stride == 0) *stride = plane;
            if (*stride < plane)
                throw std::invalid_argument("the Taylor-term stride of a stack must be at least ny*nx elements");
        }
        strides = term_strides;
    }

    // The half spectrum of an image whose rows load(iy, row) writes, on any thread.
    template <typename Load>
    void forward(Buf<complex_t>& spec, Load load) const {
        spec.resize(nspec());
        astroviper::fft::rfft_rows<T>(nx, ny, spec.data(), threads, load);
        astroviper::fft::rfft_columns<T>(spec.data(), ncx, ny, threads);
    }
    void forward_image(Buf<complex_t>& spec, const T* image) const {
        forward(spec, [&](int iy, T* row) {
            std::memcpy(row, reinterpret_cast<const unsigned char*>(image) + static_cast<std::size_t>(iy) * nx * sizeof(T),
                        nx * sizeof(T));
        });
    }
    // The rows [j0, j1] of the convolution with the half spectrum value(kx, ky): use(iy, row) gets each, on any
    // thread. A centered kernel in the product moves the image by floor(n / 2) pixels on an axis of length n, which
    // is undone here for `centered_kernels` of them (1 for image * kernel, 2 for PSF * scale * scale, which stays
    // centered), independently for each axis: for one kernel this is ifftshift, not fftshift, and they differ on odd
    // axes. `spec` is scratch.
    template <typename Value, typename Use>
    void inverse(Buf<complex_t>& spec, int centered_kernels, int j0, int j1, Value value, Use use) const {
        if (j1 < j0) return;
        const int hx = (nx - (centered_kernels * (nx / 2)) % nx) % nx;
        const int hy = (ny - (centered_kernels * (ny / 2)) % ny) % ny;
        spec.resize(nspec());
        astroviper::fft::irfft_columns<T>(ncx, ny, 0, ny, spec.data(), threads, value);
        for (int iy = j0, r = (j0 - hy + ny) % ny; iy <= j1; r = 0) {  // the grid's rows from r on, then from 0 on
            const int count = std::min(j1 - iy + 1, ny - r);
            astroviper::fft::irfft_rows<T>(
                spec.data() + static_cast<std::size_t>(r) * ncx, nx, count,
                T(1) / (static_cast<T>(nx) * static_cast<T>(ny)), threads, [&](int k, T* row) {
                    std::rotate(row, row + (nx - hx), row + nx);
                    use(iy + k, static_cast<const T*>(row));
                });
            iy += count;
        }
    }

    // The scales, their patches and spectra, and the place of the PSF's peak.
    void setup_scales(const T* psf) {
        if (!all_finite_stack(psf, npsf, nimg(), strides.psf)) throw std::invalid_argument("psf must be finite");
        // The check of the Taylor Hessian leaves arrays as large as the spectra here.
        astroviper::give_back_free_memory(nspec() * sizeof(complex_t));
        {
            const T* p0 = psf;
            const std::array<int, 2> support = beam_patch_shape(0.0f, nx, ny, 4.0f, 20.0f);
            const int blc0 = nx / 2 - support[0] / 2;
            const int blc1 = ny / 2 - support[1] / 2;
            const int trc0 = blc0 + support[0];
            const int trc1 = blc1 + support[1];
            T max_val = static_cast<T>(0);
            psf_peak_x = nx / 2;
            psf_peak_y = ny / 2;
            for (int j = blc1; j < trc1; ++j)
                for (int i = blc0; i < trc0; ++i) {
                    const T a = std::abs(astroviper::scalar_load(p0, static_cast<std::size_t>(j) * nx + i));
                    if (a > max_val) {
                        max_val = a;
                        psf_peak_x = i;
                        psf_peak_y = j;
                    }
                }
            if (!(max_val > static_cast<T>(0)))
                throw std::invalid_argument("Taylor-zero PSF must have a non-zero absolute peak");
        }

        const std::array<int, 2> support =
            beam_patch_shape(scales[static_cast<std::size_t>(nscales - 1)], nx, ny, 4.0f, 20.0f);
        psf_support_x = support[0];
        psf_support_y = support[1];
        psf_support = std::max(psf_support_x, psf_support_y);
        scale_bias.assign(nscales, static_cast<T>(1));
        if (nscales > 1)
            for (int s = 0; s < nscales; ++s)
                scale_bias[s] = static_cast<T>(1 - small_scale_bias * scales[s] / scales[static_cast<std::size_t>(nscales - 1)]);

        scale_ft.resize(nscales);
        vec_scales.resize(static_cast<std::size_t>(nscales) * patch_size());
        std::fill_n(vec_scales.data(), vec_scales.size(), static_cast<T>(0));
        {
            Buf<T> scale_img(nimg());
            for (int s = 0; s < nscales; ++s) {
                make_scale<T>(scale_img.data(), nx, ny, scales[static_cast<std::size_t>(s)]);
                forward_image(scale_ft[static_cast<std::size_t>(s)], scale_img.data());
                for (int fy = 0; fy < ny; ++fy)
                    patch_row(scale_patch(s), patch_box(), nx / 2, ny / 2, fy,
                              scale_img.data() + static_cast<std::size_t>(fy) * nx);
            }
        }
    }

    // The pixels of a patch.
    Box patch_box() const { return {0, 0, psf_support_x - 1, psf_support_y - 1}; }
    // Row fy of an image into the pixels `box` of its patch around (cx, cy), which is 0 outside the image.
    void patch_row(T* patch, const Box& box, int cx, int cy, int fy, const T* row) const {
        const int j = fy - (cy - psf_support_y / 2);
        if (j < box.j0 || j > box.j1) return;
        const int first = cx - psf_support_x / 2;
        const int i0 = std::max(box.i0, -first), i1 = std::min(box.i1, nx - 1 - first);
        if (i1 >= i0) std::copy(row + first + i0, row + first + i1 + 1, patch + box.at(i0, j));
    }

    // The patches of the PSF and the Hessians. A pixel of the patches is kept where it is at most `reach` pixels
    // from the centre along x and y.
    void setup_psf(const T* psf, std::array<int, 2> reach) {
        const int centre_x = psf_support_x / 2, centre_y = psf_support_y / 2;
        kept = patch_box().overlap(
            {centre_x - reach[0], centre_y - reach[1], centre_x + reach[0], centre_y + reach[1]});
        const int nt = nterms;
        const int ns = nscales;
        const std::size_t peak_local = kept.at(centre_x, centre_y);
        cube_a.resize(static_cast<std::size_t>(npsf) * (ns * (ns + 1) / 2) * kept.size());
        std::fill_n(cube_a.data(), cube_a.size(), static_cast<T>(0));
        mat_a.assign(ns, std::vector<double>(static_cast<std::size_t>(nt) * nt, 0.0));
        inv_mat_a.assign(ns, std::vector<double>(static_cast<std::size_t>(nt) * nt, 0.0));
        hessian_condition_number.assign(ns, 0.0);

        {
            const int first = std::max(0, psf_peak_y - centre_y + kept.j0);
            const int last = std::min(ny - 1, psf_peak_y - centre_y + kept.j1);
            Buf<complex_t> psf_ft, spec;
            for (int order = 0; order < npsf; ++order) {
                forward_image(psf_ft, psf + order * strides.psf);
                for (int s1 = 0; s1 < ns; ++s1)
                    for (int s2 = 0; s2 <= s1; ++s2) {
                        T* patch = psf_patch(order, 0, s1, s2);
                        const complex_t* pf = psf_ft.data();
                        const complex_t* x1 = scale_ft[static_cast<std::size_t>(s1)].data();
                        const complex_t* x2 = scale_ft[static_cast<std::size_t>(s2)].data();
                        inverse(spec, 2, first, last, [&](int kx, int ky) {
                            const std::size_t k = static_cast<std::size_t>(ky) * ncx + kx;
                            return pf[k] * x1[k] * x2[k];
                        }, [&](int fy, const T* row) { patch_row(patch, kept, psf_peak_x, psf_peak_y, fy, row); });
                    }
            }
        }

        for (int scale = 0; scale < ns; ++scale) {
            for (int t1 = 0; t1 < nt; ++t1)
                for (int t2 = 0; t2 < nt; ++t2)
                    mat_a[static_cast<std::size_t>(scale)][static_cast<std::size_t>(t1) * nt + t2] =
                        static_cast<double>(psf_patch(t1, t2, scale, scale)[peak_local]);
            const double normalization = mat_a[static_cast<std::size_t>(scale)][0];
            if (!(normalization > 0.0)) {
                std::ostringstream message;
                message << "Invalid Taylor Hessian" << hessian_context(scale, scales[static_cast<std::size_t>(scale)])
                        << ": H[0,0]=" << normalization << " must be finite and greater than zero";
                throw std::runtime_error(message.str());
            }
            HessianFailure failure;
            if (!invert_spd(mat_a[static_cast<std::size_t>(scale)], nt, inv_mat_a[static_cast<std::size_t>(scale)],
                            100 * std::numeric_limits<T>::epsilon(), failure)) {
                std::ostringstream message;
                message << "Non-invertible Hessian"
                        << hessian_context(scale, scales[static_cast<std::size_t>(scale)]) << ": Taylor pivot "
                        << failure.pivot_index << " is " << failure.pivot << "; required > "
                        << failure.minimum_pivot << " (diagonal=" << failure.diagonal << ")";
                throw std::runtime_error(message.str());
            }
            const double condition_number =
                matrix_infinity_norm(mat_a[static_cast<std::size_t>(scale)], nt) *
                matrix_infinity_norm(inv_mat_a[static_cast<std::size_t>(scale)], nt);
            if (!std::isfinite(condition_number)) {
                throw std::runtime_error("Invalid inverse Taylor Hessian" +
                                         hessian_context(scale, scales[static_cast<std::size_t>(scale)]) +
                                         ": condition number is non-finite");
            }
            hessian_condition_number[static_cast<std::size_t>(scale)] = condition_number;
        }
    }

    void pack_hessians(std::vector<double>& hessian, std::vector<double>& inverse) const {
        const std::size_t block = static_cast<std::size_t>(nterms) * nterms;
        hessian.resize(static_cast<std::size_t>(nscales) * block);
        inverse.resize(static_cast<std::size_t>(nscales) * block);
        for (int s = 0; s < nscales; ++s) {
            std::copy(mat_a[static_cast<std::size_t>(s)].begin(), mat_a[static_cast<std::size_t>(s)].end(),
                      hessian.begin() + static_cast<std::size_t>(s) * block);
            std::copy(inv_mat_a[static_cast<std::size_t>(s)].begin(), inv_mat_a[static_cast<std::size_t>(s)].end(),
                      inverse.begin() + static_cast<std::size_t>(s) * block);
        }
    }
};

// The search arrays of one scale, on the bounding box of its mask's pixels that
// are not zero: outside it no pixel is ever chosen, so none is kept. The box
// does not depend on the moving update patch: candidates outside the previous
// component's patch remain valid. The weights W are those of the mask convolved
// with the scale: its values T, or 0 and 1 as bytes.
template <typename T, typename W>
struct ScaleSearch {
    Box box;
    Buf<W> weight;
    std::vector<Buf<T>> rhs;  // of each Taylor term: the residual convolved with the scale
    Buf<T> score;
};

// The boxes and weights of the scales' searches: the mask (*) scale, set to 1
// above 0.1 and to 0 elsewhere for bytes, without a border of 1.5 scale sizes.
template <typename T, typename W>
std::vector<ScaleSearch<T, W>> make_searches(const Work<T>& w, const deconvolvers::CleanMask<T>& mask) {
    using complex_t = typename Work<T>::complex_t;
    const int nx = w.nx, ny = w.ny;
    std::vector<ScaleSearch<T, W>> searches(static_cast<std::size_t>(w.nscales));
    Buf<complex_t> mask_ft, spec;
    if (mask.given())
        w.forward(mask_ft, [&](int iy, T* row) {
            for (int ix = 0; ix < nx; ++ix) row[ix] = static_cast<T>(mask.at(static_cast<std::size_t>(iy) * nx + ix));
        });
    Buf<W> image(w.nimg());
    for (int s = 0; s < w.nscales; ++s) {
        if (mask.given()) {
            const complex_t* mf = mask_ft.data();
            const complex_t* xs = w.scale_ft[static_cast<std::size_t>(s)].data();
            w.inverse(spec, 1, 0, ny - 1, [&](int kx, int ky) {
                const std::size_t k = static_cast<std::size_t>(ky) * w.ncx + kx;
                return mf[k] * xs[k];
            }, [&](int iy, const T* row) {
                W* out = image.data() + static_cast<std::size_t>(iy) * nx;
                if constexpr (std::is_same_v<W, T>)
                    std::copy(row, row + nx, out);
                else
                    for (int ix = 0; ix < nx; ++ix) out[ix] = row[ix] > static_cast<T>(0.1);
            });
        } else {
            std::fill_n(image.data(), w.nimg(), static_cast<W>(1));
        }
        // The pixels inside the border, which scale 0 does not have.
        const int border = s == 0 ? -1 : static_cast<int>(w.scales[static_cast<std::size_t>(s)] * 1.5f);
        Box box{nx, ny, -1, -1};
        for (int j = border + 1; j < ny - border - 1; ++j)
            for (int i = border + 1; i < nx - border - 1; ++i)
                if (image[static_cast<std::size_t>(j) * nx + i] != static_cast<W>(0)) {
                    box.i0 = std::min(box.i0, i); box.j0 = std::min(box.j0, j);
                    box.i1 = std::max(box.i1, i); box.j1 = std::max(box.j1, j);
                }
        ScaleSearch<T, W>& search = searches[static_cast<std::size_t>(s)];
        search.box = box;
        search.weight.resize(box.size());
        for (int j = box.j0; j <= box.j1; ++j)
            std::copy_n(image.data() + static_cast<std::size_t>(j) * nx + box.i0, box.width(),
                        search.weight.data() + box.at(box.i0, j));
    }
    return searches;
}

// The right-hand sides of the scales' searches, the residual's Taylor terms (*)
// each scale, and their scores' storage. The spectrum of a scale is freed after
// its use.
template <typename T, typename W>
void make_right_hand_sides(Work<T>& w, const T* residual, std::vector<ScaleSearch<T, W>>& searches) {
    using complex_t = typename Work<T>::complex_t;
    std::vector<Buf<complex_t>> dirty_ft(static_cast<std::size_t>(w.nterms));
    for (int t = 0; t < w.nterms; ++t)
        w.forward_image(dirty_ft[static_cast<std::size_t>(t)], residual + t * w.strides.residual);
    Buf<complex_t> spec;
    for (int s = 0; s < w.nscales; ++s) {
        ScaleSearch<T, W>& search = searches[static_cast<std::size_t>(s)];
        const Box box = search.box;
        search.rhs.resize(static_cast<std::size_t>(w.nterms));
        for (int t = 0; t < w.nterms; ++t) {
            Buf<T>& rhs = search.rhs[static_cast<std::size_t>(t)];
            rhs.resize(box.size());
            const complex_t* df = dirty_ft[static_cast<std::size_t>(t)].data();
            const complex_t* xs = w.scale_ft[static_cast<std::size_t>(s)].data();
            w.inverse(spec, 1, box.j0, box.j1, [&](int kx, int ky) {
                const std::size_t k = static_cast<std::size_t>(ky) * w.ncx + kx;
                return df[k] * xs[k];
            }, [&](int iy, const T* row) { std::copy_n(row + box.i0, box.width(), rhs.data() + box.at(box.i0, iy)); });
        }
        w.scale_ft[static_cast<std::size_t>(s)].release();
    }
    dirty_ft.clear();
    spec.release();
    for (ScaleSearch<T, W>& search : searches) search.score.resize(search.box.size());
}

// Subtracts from each Taylor term t1 of the residual the convolutions of the terms t2 of
// `components` [nterms][ny][nx] with the PSF Taylor orders t1 + t2, and frees `components`.
// The PSF is 0 beyond its end. On a grid of the size of the image, which is periodic, a
// component near one edge would also change the opposite edge. So the grid is larger, by as
// much as the components are away from the centre: up to half of the image on each axis. In
// memory only the rows have this length. The columns are filled up with zeros a few at a
// time, so that these arrays are not larger than those of the search.
template <typename T>
void subtract_components(const Work<T>& w, T* residual, const T* psf, std::vector<Buf<T>>& components) {
    using complex_t = typename Work<T>::complex_t;
    const int nx = w.nx, ny = w.ny, nt = w.nterms;
    Box box{nx, ny, -1, -1};  // the pixels with a component
    for (const Buf<T>& of_term : components)
        for (int j = 0; j < ny; ++j) {
            const T* row = of_term.data() + static_cast<std::size_t>(j) * nx;
            for (int i = 0; i < nx; ++i)
                if (row[i] != static_cast<T>(0))
                    box = {std::min(box.i0, i), std::min(box.j0, j), std::max(box.i1, i), std::max(box.j1, j)};
        }
    if (box.empty()) return;
    // The component at the pixel p changes the pixel x by the PSF at x - p + n / 2. On a grid
    // of this size no other product reaches the image.
    const auto grid_size = [](int n, int first, int last) {
        const int size = std::max(last + n - n / 2, n + n / 2 - first);
        return static_cast<int>(pocketfft::detail::util::good_size_cmplx(static_cast<std::size_t>(size)));
    };
    const int gx = grid_size(nx, box.i0, box.i1), gy = grid_size(ny, box.j0, box.j1);
    const std::size_t hx = gx / 2 + 1;
    const int n_rows = box.j1 - box.j0 + 1;
    std::vector<Buf<complex_t>> component_rows(static_cast<std::size_t>(nt));
    for (int t = 0; t < nt; ++t) {
        Buf<T>& of_term = components[static_cast<std::size_t>(t)];
        component_rows[static_cast<std::size_t>(t)].resize(n_rows * hx);
        astroviper::fft::rfft_rows<T>(
            gx, n_rows, component_rows[static_cast<std::size_t>(t)].data(), w.threads, [&](int r, T* row) {
                std::copy_n(of_term.data() + static_cast<std::size_t>(box.j0 + r) * nx + box.i0, box.width(), row);
                std::fill(row + box.width(), row + gx, static_cast<T>(0));
            });
        of_term.release();
    }
    Buf<complex_t> psf_rows(ny * hx), product(ny * hx);
    for (int order = 0; order < w.npsf; ++order) {
        const T* of_order = psf + order * w.strides.psf;
        astroviper::fft::rfft_rows<T>(gx, ny, psf_rows.data(), w.threads, [&](int iy, T* row) {
            std::memcpy(row,
                        reinterpret_cast<const unsigned char*>(of_order) + static_cast<std::size_t>(iy) * nx * sizeof(T),
                        nx * sizeof(T));
            std::fill(row + nx, row + gx, static_cast<T>(0));
        });
        for (int t2 = std::max(0, order - (nt - 1)); t2 <= std::min(order, nt - 1); ++t2) {
            const complex_t* rows = component_rows[static_cast<std::size_t>(t2)].data();
            // Each block has the columns of the PSF and behind them those of the components.
            astroviper::fft::column_blocks<T>(
                static_cast<int>(hx), 2 * gy, w.threads, [&](int k0, int count, complex_t* columns) {
                    const std::size_t size = static_cast<std::size_t>(gy) * count;
                    complex_t* others = columns + size;
                    const auto transform = [&](const complex_t* from, int n, complex_t* to) {
                        astroviper::fft::copy_rows<complex_t>(from + k0, hx, to, count, n, count);
                        std::fill(to + static_cast<std::size_t>(n) * count, to + size, complex_t(0));
                        astroviper::fft::fft_columns(to, gy, count, pocketfft::FORWARD);
                    };
                    transform(psf_rows.data(), ny, columns);
                    transform(rows, n_rows, others);
                    for (std::size_t k = 0; k < size; ++k) columns[k] = columns[k] * others[k];
                    astroviper::fft::fft_columns(columns, gy, count, pocketfft::BACKWARD);
                    for (int iy = 0; iy < ny; ++iy)
                        std::copy_n(columns + static_cast<std::size_t>((iy + ny / 2 - box.j0 + gy) % gy) * count, count,
                                    product.data() + iy * hx + k0);
                });
            T* of_term = residual + (order - t2) * w.strides.residual;
            const int first = (nx / 2 - box.i0 + gx) % gx;
            astroviper::fft::irfft_rows<T>(
                product.data(), gx, ny, T(1) / (static_cast<T>(gx) * static_cast<T>(gy)), w.threads,
                [&](int iy, const T* row) {
                    const std::size_t begin = static_cast<std::size_t>(iy) * nx;
                    for (int ix = 0, k = first; ix < nx; ++ix) {
                        astroviper::scalar_sub(of_term, begin + ix, row[k]);
                        if (++k == gx) k = 0;
                    }
                });
        }
    }
}

}  // namespace

std::vector<float> effective_scales(const std::vector<float>& scales, int nx, int ny) {
    std::vector<float> requested = scales;
    if (requested.empty()) requested.push_back(0.0f);
    std::vector<float> kept;
    kept.reserve(requested.size());
    for (float s : requested) {
        if (!std::isfinite(s) || s < 0.0f) throw std::invalid_argument("scale sizes must be finite and non-negative");
        if (s > nx / 2 || s > ny / 2) continue;
        kept.push_back(s);
    }
    if (kept.empty()) throw std::invalid_argument("all scale sizes are larger than half the image size");
    std::sort(kept.begin(), kept.end());
    kept.erase(std::unique(kept.begin(), kept.end()), kept.end());
    if (kept.front() != 0.0f)
        throw std::invalid_argument("effective scale sizes must include 0 as the smallest scale");
    return kept;
}

float clamp_small_scale_bias(float bias) {
    if (!std::isfinite(bias)) throw std::invalid_argument("small_scale_bias must be finite");
    return std::max(-1.0f, std::min(1.0f, bias));
}

template <typename T>
int taylor_hessian(const T* psf, int nterms, int nx, int ny, std::vector<float>& scales, float small_scale_bias,
                   std::vector<double>& hessian, std::vector<double>& inverse_hessian,
                   std::vector<double>& hessian_condition_number, int& psf_support,
                   std::ptrdiff_t psf_term_stride) {
    Work<T> w;
    w.init(nterms, nx, ny, scales, small_scale_bias, 1, {.psf = psf_term_stride});
    w.setup_scales(psf);
    w.setup_psf(psf, {0, 0});
    scales = w.scales;
    psf_support = w.psf_support;
    w.pack_hessians(hessian, inverse_hessian);
    hessian_condition_number = w.hessian_condition_number;
    return 0;
}

namespace {

template <typename T, typename W>
void clean_scales(Work<T>& w, T* residual, T* model, const T* psf, const deconvolvers::CleanMask<T>& mask,
                  int max_iter_per_cycle_updated, T gain, T threshold_per_cycle,
                  const deconvolvers::DivergenceControl<T>& divergence, bool record_iteration_history,
                  bool all_terms, bool update_residual, CleanResult<T>& out);

}  // namespace

template <typename T>
CleanResult<T> clean(T* residual, T* model, const T* psf, const deconvolvers::CleanMask<T>& mask, int nterms, int nx,
                     int ny, const std::vector<float>& scales, float small_scale_bias, int max_iter_per_cycle_updated,
                     T gain, T threshold_per_cycle, T mask_threshold,
                     const deconvolvers::DivergenceControl<T>& divergence, TermStrides strides,
                     bool record_iteration_history, int processing_function_threads, bool all_terms,
                     bool update_residual) {
    if (max_iter_per_cycle_updated < 0) throw std::invalid_argument("max_iter_per_cycle_updated must be >= 0");
    if (!std::isfinite(static_cast<double>(gain)) ||
        !std::isfinite(static_cast<double>(threshold_per_cycle)) ||
        !std::isfinite(static_cast<double>(mask_threshold)))
        throw std::invalid_argument("gain, threshold_per_cycle and mask_threshold must be finite");
    if (threshold_per_cycle < static_cast<T>(0))
        throw std::invalid_argument("threshold_per_cycle must be >= 0");
    if (gain > static_cast<T>(1))
        throw std::invalid_argument("fixed gain must be <= 1; gain <= 0 selects adaptive gain");

    Work<T> w;
    w.init(nterms, nx, ny, scales, small_scale_bias, processing_function_threads, strides);
    // A non-finite pixel spreads through every FFT convolution and ends the search as converged.
    if (!all_finite_stack(residual, nterms, w.nimg(), w.strides.residual) ||
        !all_finite_stack(model, nterms, w.nimg(), w.strides.model) ||
        (mask.values != nullptr && !all_finite(mask.values, w.nimg())))
        throw std::invalid_argument("residual, model and mask must be finite");
    w.setup_scales(psf);

    CleanResult<T> out;
    out.scales = w.scales;
    out.small_scale_bias = w.small_scale_bias;
    out.psf_support = w.psf_support;

    // Without a threshold the convolved mask weighs the search with its own values.
    if (mask.given() && !(mask_threshold > static_cast<T>(0)))
        clean_scales<T, T>(w, residual, model, psf, mask, max_iter_per_cycle_updated, gain, threshold_per_cycle,
                           divergence, record_iteration_history, all_terms, update_residual, out);
    else
        clean_scales<T, unsigned char>(w, residual, model, psf, mask, max_iter_per_cycle_updated, gain,
                                       threshold_per_cycle, divergence, record_iteration_history, all_terms,
                                       update_residual, out);

    if (all_terms)
        out.peak_residual = largest_size<T>(residual, w.strides.residual, mask, w.inv_mat_a[0], nterms, w.nimg());
    else if (mask.given())
        out.peak_residual = peak_abs_masked<T>(residual, mask, w.nimg());
    else
        out.peak_residual = peak_abs<T>(residual, w.nimg());
    out.model_flux = sum_array<T>(model, w.nimg());
    return out;
}

namespace {

// The model update of clean() after its checks and the setup `w`, with the
// weights W of the searches: the components, the residual after them, and their
// records in `out`.
template <typename T, typename W>
void clean_scales(Work<T>& w, T* residual, T* model, const T* psf, const deconvolvers::CleanMask<T>& mask,
                  int max_iter_per_cycle_updated, T gain, T threshold_per_cycle,
                  const deconvolvers::DivergenceControl<T>& divergence, bool record_iteration_history,
                  bool all_terms, bool update_residual, CleanResult<T>& out) {
    const int ns = w.nscales;
    const int nt = w.nterms;
    const int nx = w.nx, ny = w.ny;
    const std::size_t nimg = w.nimg();

    std::vector<ScaleSearch<T, W>> searches = make_searches<T, W>(w, mask);
    // A component changes the right-hand sides in the searched boxes, at the offsets between two of their pixels.
    Box all{nx, ny, -1, -1};
    for (const ScaleSearch<T, W>& search : searches)
        if (!search.box.empty())
            all = {std::min(all.i0, search.box.i0), std::min(all.j0, search.box.j0), std::max(all.i1, search.box.i1),
                   std::max(all.j1, search.box.j1)};
    w.setup_psf(psf, all.empty() ? std::array<int, 2>{0, 0} : std::array<int, 2>{all.i1 - all.i0, all.j1 - all.j0});
    w.pack_hessians(out.hessian, out.inverse_hessian);
    out.hessian_condition_number = w.hessian_condition_number;
    make_right_hand_sides(w, residual, searches);

    T loopgain = (gain > static_cast<T>(0)) ? gain : static_cast<T>(0.5);
    T prev_max = static_cast<T>(0);
    T min_max = static_cast<T>(0);
    T global_max_val = static_cast<T>(0);
    std::array<int, 2> global_max_pos{0, 0};
    int max_scale_index = 0;
    std::array<int, 2> blc{0, 0}, trc{nx - 1, ny - 1}, blc_psf{0, 0}, trc_psf{0, 0};
    std::vector<T> max_scale_val(ns, static_cast<T>(0));
    std::vector<std::array<int, 2>> max_scale_pos(ns, {0, 0});
    deconvolvers::PlaneStopTest<T> stop_test;
    // The coefficient of the Taylor term t1 at the pixel k of a scale's box.
    auto coeff_at = [&](int scale, int t1, std::size_t k) -> T {
        T c = static_cast<T>(0);
        for (int t2 = 0; t2 < nt; ++t2)
            c += static_cast<T>(w.inv_mat_a[static_cast<std::size_t>(scale)][static_cast<std::size_t>(t1) * nt + t2]) *
                 searches[static_cast<std::size_t>(scale)].rhs[static_cast<std::size_t>(t2)][k];
        return c;
    };

    // The signed peak and the RMS of the Taylor-0 residual in the mask at the
    // last test (record_iteration_history); with all_terms those of the size.
    double last_peak = 0.0, last_rms = 0.0;
    const double n_masked =
        record_iteration_history
            ? static_cast<double>(std::count_if(searches[0].weight.data(),
                                                searches[0].weight.data() + searches[0].box.size(),
                                                [](W v) { return v != static_cast<W>(0); }))
            : 0.0;
    // With all_terms: the sum of the squares of the sizes, the scores of scale 0, in the
    // mask. Only the patch of the last component changes it.
    double sum_scores = 0.0;
    auto sum_in_patch = [&]() -> double {
        const ScaleSearch<T, W>& search = searches[0];
        const Box patch = search.box.overlap({blc[0], blc[1], trc[0], trc[1]});
        double sum = 0.0;
        for (int iy = patch.j0; iy <= patch.j1; ++iy)
            for (int ix = patch.i0; ix <= patch.i1; ++ix) {
                const std::size_t k = search.box.at(ix, iy);
                sum += static_cast<double>(search.score[k]) * search.weight[k];
            }
        return sum;
    };
    auto check_convergence = [&](int itercount, bool component_selected) -> int {
        double sum_squares = 0.0;
        T peak = static_cast<T>(0), norma = static_cast<T>(1);
        if (all_terms) {
            peak = std::sqrt(std::max(max_scale_val[0], static_cast<T>(0)));
            sum_squares = std::max(sum_scores, 0.0);
        } else {
            const PeakResult<T> pr = find_max_abs_mask<true>(searches[0].rhs[0].data(), searches[0].weight.data(), nx,
                                                             ny, searches[0].box, sum_squares);
            norma = static_cast<T>(1.0 / w.mat_a[0][0]);
            peak = pr.value * norma;
        }
        const T rmaxval = std::abs(peak);
        if (record_iteration_history) {
            last_peak = static_cast<double>(peak);
            last_rms = n_masked > 0 ? std::sqrt(sum_squares / n_masked) * std::abs(static_cast<double>(norma)) : 0.0;
        }
        int flag = 0;
        if (std::abs(rmaxval) < threshold_per_cycle)
            flag = kStopThreshold;
        // Divergence test shared with the other deconvolvers, on the image and
        // pixels of the threshold test.
        else if (stop_test.check_divergence(rmaxval, sum_squares, divergence) != deconvolvers::STOP_NONE)
            flag = kStopDiverged;
        if (component_selected && itercount > 1 && gain <= static_cast<T>(0)) {
            loopgain = (global_max_val < prev_max) ? loopgain * static_cast<T>(1.5) : loopgain / static_cast<T>(1.5);
            loopgain = std::min(static_cast<T>(0.6), loopgain);
            if (loopgain < static_cast<T>(0.01)) flag = kStopDiverged;
            // Selected scores are positive. A >200% increase means current >3*minimum;
            // compare directly so a zero minimum can never cause division by zero.
            if (global_max_val > static_cast<T>(3) * min_max) flag = kStopDiverged;
        }
        // The preliminary threshold check has no component score yet. Seed
        // history from the first real selection, not global_max_val's placeholder.
        if (component_selected) {
            prev_max = global_max_val;
            min_max = (itercount == 0) ? global_max_val : std::min(min_max, global_max_val);
        }
        return flag;
    };

    // With all_terms the test needs the scores. It comes after them, at the start of each
    // iteration, and once more after the last component.
    int stop = all_terms ? kStopNone : check_convergence(0, false);
    int iterdone = 0;
    if (stop != 0) {
        out.iterations = 0;
        out.stop_code = stop;
    } else {
        std::vector<Buf<T>> delta_model(static_cast<std::size_t>(nt));  // the new components, for the residual
        if (update_residual)
            for (Buf<T>& delta : delta_model) {
                delta.resize(nimg);
                std::fill_n(delta.data(), nimg, static_cast<T>(0));
            }
        for (int itercount = 0; all_terms || itercount < max_iter_per_cycle_updated; ++itercount) {
            if (itercount == 0) {
                blc = {0, 0};
                trc = {nx - 1, ny - 1};
            }
            if (all_terms && itercount > 0) sum_scores -= sum_in_patch();
            for (int scale = 0; scale < ns; ++scale) {
                // Score sum_t1 c[t1] * R[t1], with c = H^-1 R evaluated per pixel (coeff_at).
                ScaleSearch<T, W>& search = searches[static_cast<std::size_t>(scale)];
                const Box patch = search.box.overlap({blc[0], blc[1], trc[0], trc[1]});
                for (int iy = patch.j0; iy <= patch.j1; ++iy)
                    for (int ix = patch.i0; ix <= patch.i1; ++ix) {
                        const std::size_t k = search.box.at(ix, iy);
                        T acc = static_cast<T>(0);
                        for (int t1 = 0; t1 < nt; ++t1)
                            acc += coeff_at(scale, t1, k) * search.rhs[static_cast<std::size_t>(t1)][k];
                        search.score[k] = acc;
                    }
                double unused;
                const PeakResult<T> pr = find_max_abs_mask<false>(search.score.data(), search.weight.data(), nx, ny,
                                                                  search.box, unused);
                max_scale_val[static_cast<std::size_t>(scale)] = pr.value;
                max_scale_pos[static_cast<std::size_t>(scale)] = {pr.ix, pr.iy};
            }
            if (all_terms) {
                sum_scores += sum_in_patch();
                stop = check_convergence(itercount - 1, itercount > 0);
                if (record_iteration_history && itercount > 0) out.history_rms.push_back(last_rms);
                if (stop != kStopNone || itercount == max_iter_per_cycle_updated) break;
            }
            global_max_val = static_cast<T>(-1e10);
            for (int scale = 0; scale < ns; ++scale)
                if (max_scale_val[static_cast<std::size_t>(scale)] * w.scale_bias[static_cast<std::size_t>(scale)] >
                    global_max_val) {
                    global_max_val = max_scale_val[static_cast<std::size_t>(scale)] *
                                     w.scale_bias[static_cast<std::size_t>(scale)];
                    global_max_pos = max_scale_pos[static_cast<std::size_t>(scale)];
                    max_scale_index = scale;
                }

            const ScaleSearch<T, W>& found = searches[static_cast<std::size_t>(max_scale_index)];
            if (global_max_val <= static_cast<T>(0) || !found.box.holds(global_max_pos[0], global_max_pos[1]) ||
                found.weight[found.box.at(global_max_pos[0], global_max_pos[1])] == static_cast<W>(0)) {
                stop = kStopThreshold;  // nothing left to clean
                break;
            }

            const std::array<int, 2> shape{nx, ny};
            const std::array<int, 2> psf_shape{w.psf_support_x, w.psf_support_y};
            const std::array<int, 2> psf_peak_local{w.psf_support_x / 2, w.psf_support_y / 2};
            blc = {global_max_pos[0] - psf_peak_local[0], global_max_pos[1] - psf_peak_local[1]};
            trc = {blc[0] + w.psf_support_x - 1, blc[1] + w.psf_support_y - 1};
            verify_box(blc, trc, shape);
            blc_psf = {blc[0] + psf_peak_local[0] - global_max_pos[0], blc[1] + psf_peak_local[1] - global_max_pos[1]};
            trc_psf = {trc[0] + psf_peak_local[0] - global_max_pos[0], trc[1] + psf_peak_local[1] - global_max_pos[1]};
            verify_box(blc_psf, trc_psf, psf_shape);
            make_boxes_same_size(blc, trc, blc_psf, trc_psf);

            const T* scale_sub = w.scale_patch(max_scale_index);
            const int bw = trc[0] - blc[0];
            const int bh = trc[1] - blc[1];
            std::array<T, kMaxTaylorTerms> coeffs{};
            for (int t = 0; t < nt; ++t)
                coeffs[t] = coeff_at(max_scale_index, t, found.box.at(global_max_pos[0], global_max_pos[1]));
            const double peak_before = last_peak;
            double flux = 0.0;
            for (int t = 0; t < nt; ++t) {
                const T coeff = coeffs[t];
                T* mdl = model + t * w.strides.model;
                T* dlt = update_residual ? delta_model[static_cast<std::size_t>(t)].data() : nullptr;
                for (int dy = 0; dy <= bh; ++dy)
                    for (int dx = 0; dx <= bw; ++dx) {
                        const std::size_t km = static_cast<std::size_t>(blc[1] + dy) * nx + (blc[0] + dx);
                        const std::size_t kp =
                            static_cast<std::size_t>(blc_psf[1] + dy) * w.psf_support_x + (blc_psf[0] + dx);
                        const T add = scale_sub[kp] * loopgain * coeff;
                        astroviper::scalar_add(mdl, km, add);
                        if (dlt != nullptr) dlt[km] += add;
                        if (t == 0) flux += add;
                    }
            }
            for (int scale = 0; scale < ns; ++scale) {
                ScaleSearch<T, W>& search = searches[static_cast<std::size_t>(scale)];
                const Box patch = search.box.overlap({blc[0], blc[1], trc[0], trc[1]});
                if (patch.empty()) continue;
                for (int t1 = 0; t1 < nt; ++t1) {
                    T* resid = search.rhs[static_cast<std::size_t>(t1)].data();
                    for (int t2 = 0; t2 < nt; ++t2) {
                        const T* smooth = w.psf_patch(t1, t2, scale, max_scale_index);
                        const T g = loopgain * coeffs[t2];
                        for (int iy = patch.j0; iy <= patch.j1; ++iy) {
                            T* to = resid + search.box.at(patch.i0, iy);
                            const T* from =
                                smooth + w.kept.at(blc_psf[0] + (patch.i0 - blc[0]), blc_psf[1] + (iy - blc[1]));
                            for (int i = 0; i < patch.width(); ++i) to[i] -= from[i] * g;
                        }
                    }
                }
            }

            ++iterdone;
            const double scale_size = w.scales[static_cast<std::size_t>(max_scale_index)];
            ++(scale_size == 0.0 ? out.n_point_components : out.n_scale_components);
            if (!all_terms) stop = check_convergence(itercount, true);
            if (record_iteration_history) {
                out.history_peak.push_back(peak_before);
                if (!all_terms) out.history_rms.push_back(last_rms);
                out.history_l.push_back(global_max_pos[1]);
                out.history_m.push_back(global_max_pos[0]);
                out.history_scale.push_back(scale_size);
                out.history_flux.push_back(flux);
            }
            if (stop) break;
        }
        if (stop == kStopNone && max_iter_per_cycle_updated > 0) stop = kStopMaxIter;
        out.iterations = iterdone;
        out.stop_code = stop;

        // The residual after the components.
        searches.clear();
        w.cube_a.release();
        if (update_residual) subtract_components(w, residual, psf, delta_model);
    }
}

}  // namespace

template <typename T>
void principal_solution(T* residual, const double* inverse_hessian, int nterms, int nx, int ny) {
    check_geometry(nterms, nx, ny);
    const std::size_t n = static_cast<std::size_t>(nx) * ny;
    if (!all_finite(residual, static_cast<std::size_t>(nterms) * n))
        throw std::invalid_argument("residual must be finite");
    if (!all_finite(inverse_hessian, static_cast<std::size_t>(nterms) * nterms))
        throw std::invalid_argument("inverse_hessian must be finite");
    std::vector<T> in(nterms);
    for (std::size_t k = 0; k < n; ++k) {
        for (int t = 0; t < nterms; ++t) in[t] = astroviper::scalar_load(residual, static_cast<std::size_t>(t) * n + k);
        for (int t1 = 0; t1 < nterms; ++t1) {
            T acc = static_cast<T>(0);
            for (int t2 = 0; t2 < nterms; ++t2)
                acc += static_cast<T>(astroviper::scalar_load(inverse_hessian, static_cast<std::size_t>(t1) * nterms + t2)) * in[t2];
            astroviper::scalar_store(residual, static_cast<std::size_t>(t1) * n + k, acc);
        }
    }
}

template int taylor_hessian<float>(const float*, int, int, int, std::vector<float>&, float, std::vector<double>&,
                                   std::vector<double>&, std::vector<double>&, int&, std::ptrdiff_t);
template int taylor_hessian<double>(const double*, int, int, int, std::vector<float>&, float, std::vector<double>&,
                                    std::vector<double>&, std::vector<double>&, int&, std::ptrdiff_t);
template CleanResult<float> clean<float>(float*, float*, const float*, const deconvolvers::CleanMask<float>&, int, int, int,
                                         const std::vector<float>&, float, int, float, float, float,
                                         const deconvolvers::DivergenceControl<float>&, TermStrides, bool, int,
                                         bool, bool);
template CleanResult<double> clean<double>(double*, double*, const double*, const deconvolvers::CleanMask<double>&, int, int, int,
                                           const std::vector<float>&, float, int, double, double, double,
                                           const deconvolvers::DivergenceControl<double>&, TermStrides, bool, int,
                                           bool, bool);
template void principal_solution<float>(float*, const double*, int, int, int);
template void principal_solution<double>(double*, const double*, int, int, int);

}  // namespace mtmfs
