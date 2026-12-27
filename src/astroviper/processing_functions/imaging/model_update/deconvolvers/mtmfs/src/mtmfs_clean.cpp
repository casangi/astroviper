// Stateless MTMFS CLEAN: one-shot free functions. Working state is owned by the
// call and freed on return, but for what prepare_psf() returns. Port of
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
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "../include/mt_image_math.hpp"
#include "../include/mt_psf_responses.hpp"
#include "../include/mt_search.hpp"

namespace mtmfs {

namespace {

using astroviper::Buf;

void check_geometry(int nterms, int nx, int ny) {
    if (nterms < 1 || nterms > kMaxTaylorTerms)
        throw std::invalid_argument("nterms must be in [1, " + std::to_string(kMaxTaylorTerms) + "]");
    if (nx < 2 || ny < 2) throw std::invalid_argument("image dimensions must be >= 2 pixels");
}

// The images of a call: stacks of nterms Taylor terms, or 2 nterms - 1 orders of the PSF, with ny x nx pixels.
struct Images {
    int nterms, nx, ny, threads;
    TermStrides strides;

    Images(int nterms, int nx, int ny, int threads, TermStrides term_strides)
        : nterms(nterms), nx(nx), ny(ny), threads(threads), strides(term_strides) {
        check_geometry(nterms, nx, ny);
        const std::ptrdiff_t plane = static_cast<std::ptrdiff_t>(n_pixels());
        for (std::ptrdiff_t* stride : {&strides.residual, &strides.model, &strides.psf}) {
            if (*stride == 0) *stride = plane;
            if (*stride < plane)
                throw std::invalid_argument("the Taylor-term stride of a stack must be at least ny*nx elements");
        }
    }
    std::size_t n_pixels() const { return static_cast<std::size_t>(nx) * ny; }
};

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

// use(i, row) gets the row rows[i] of an image convolved with a scale, on any thread. `image` is its spectrum.
template <typename T, typename Use>
void convolve(const PsfResponses<T>& responses, const typename PsfResponses<T>::Columns* image, int scale,
              const std::vector<int>& rows, int threads, Use use) {
    using Columns = typename PsfResponses<T>::Columns;
    const SpectrumGrid<T>& grid = responses.grid();
    const int ny = grid.ny(), n_groups = grid.n_groups(), origin = grid.origin(ny, 1);
    Buf<Columns> half_rows(rows.size() * n_groups);
    grid.for_groups(threads, 1, 1, [&](int group, int count, Columns* product) {
        const std::size_t at = static_cast<std::size_t>(group) * ny;
        grid.multiply(image + at, responses.spectrum(scale) + at, product, count);
        grid.backward_columns(product, count);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const int row = rows[i] + origin - (rows[i] + origin < ny ? 0 : ny);
            for (int g = 0; g < count; ++g)
                half_rows[i * n_groups + group + g] = product[static_cast<std::size_t>(g) * ny + row];
        }
    });
    grid.backward_rows(static_cast<std::int64_t>(rows.size()), grid.origin(grid.nx(), 1), threads,
                       [&](std::int64_t i) { return half_rows.data() + i * n_groups; }, use);
}

// The pixels of the searches of the scales: those at which the mask (*) scale is above 0.1, or, without a
// threshold, is not 0: then it is their weight. There are none in a border of 1.5 scale sizes. No other
// pixel is ever chosen, so no array of a search has one.
template <typename T>
std::vector<Search<T>> make_searches(const PsfResponses<T>& responses, const deconvolvers::CleanMask<T>& mask,
                                     bool has_threshold, int threads) {
    const SpectrumGrid<T>& grid = responses.grid();
    const int nx = grid.nx(), ny = grid.ny();
    std::vector<Search<T>> searches(static_cast<std::size_t>(responses.n_scales()));
    // Scale 0 is one pixel and leaves the mask as it is. A larger one is positive and has the sum 1: with a mask
    // of 0 and 1 the convolution stays far below 0.1 where the scale does not reach a pixel of the mask.
    const bool is_short = has_threshold && mask.flags != nullptr;
    Box near{0, 0, nx - 1, ny - 1};
    if (is_short) {
        const auto* const flags = reinterpret_cast<const unsigned char*>(mask.flags);
        for (int j = 0; j < ny; ++j) searches[0].add_runs(j, 0, flags + static_cast<std::size_t>(j) * nx, nx);
        if (searches[0].empty()) return searches;
        near = searches[0].box();
    }
    const int first_scale = is_short ? 1 : 0;
    Buf<typename PsfResponses<T>::Columns> spectrum;
    if (mask.given() && first_scale < responses.n_scales()) {
        make_room(spectrum, grid.size());
        grid.forward(spectrum.data(), near.j0, near.j1, threads, [&](int iy, T* row) {
            for (int ix = 0; ix < nx; ++ix) row[ix] = static_cast<T>(mask.at(static_cast<std::size_t>(iy) * nx + ix));
            return static_cast<const T*>(row);
        });
    }
    for (int s = first_scale; s < responses.n_scales(); ++s) {
        Search<T>& search = searches[static_cast<std::size_t>(s)];
        const int border = s == 0 ? 0 : static_cast<int>(responses.scales()[static_cast<std::size_t>(s)] * 1.5f) + 1;
        Box box{border, border, nx - 1 - border, ny - 1 - border};
        if (is_short) {
            const int reach = responses.reach(s);
            box = box.overlap({near.i0 - reach, near.j0 - reach, near.i1 + reach, near.j1 + reach});
        }
        if (box.empty()) continue;
        if (!mask.given()) {
            for (int j = box.j0; j <= box.j1; ++j) search.add_run(j, box.i0, box.i1 + 1);
            continue;
        }
        std::vector<int> rows(static_cast<std::size_t>(box.height()));
        std::iota(rows.begin(), rows.end(), box.j0);
        const std::size_t width = static_cast<std::size_t>(box.width());
        if (has_threshold) {
            Buf<unsigned char> is_weighted(rows.size() * width);
            convolve(responses, spectrum.data(), s, rows, threads, [&](std::int64_t i, const T* row) {
                unsigned char* const to = is_weighted.data() + i * width;
                for (std::size_t k = 0; k < width; ++k) to[k] = row[box.i0 + k] > static_cast<T>(0.1);
            });
            for (std::size_t i = 0; i < rows.size(); ++i)
                search.add_runs(rows[i], box.i0, is_weighted.data() + i * width, box.width());
        } else {
            Buf<T> weights(rows.size() * width);
            convolve(responses, spectrum.data(), s, rows, threads, [&](std::int64_t i, const T* row) {
                std::copy_n(row + box.i0, width, weights.data() + i * width);
            });
            for (std::size_t i = 0; i < rows.size(); ++i)
                search.add_runs(rows[i], box.i0, weights.data() + i * width, box.width());
            search.weights.resize(search.n_pixels());
            for (std::size_t r = 0; r < search.n_runs(); ++r)
                std::copy_n(weights.data() + (search.run(r).row - box.j0) * width + (search.run(r).column - box.i0),
                            search.length(r), search.weights.data() + search.run(r).place);
        }
    }
    return searches;
}

// The right-hand sides of the searches, the residual's Taylor terms (*) each scale. With frees_spectra the
// spectrum of a scale is freed after its use.
template <typename T>
void make_right_hand_sides(const Images& images, const T* residual, PsfResponses<T>& responses,
                           std::vector<Search<T>>& searches, bool frees_spectra) {
    std::vector<Buf<typename PsfResponses<T>::Columns>> spectra(static_cast<std::size_t>(images.nterms));
    for (int t = 0; t < images.nterms; ++t) {
        const T* const of_term = residual + t * images.strides.residual;
        make_room(spectra[static_cast<std::size_t>(t)], responses.grid().size());
        responses.grid().forward(spectra[static_cast<std::size_t>(t)].data(), 0, images.ny - 1, images.threads,
                                 [&](int iy, T*) { return of_term + static_cast<std::size_t>(iy) * images.nx; });
    }
    for (int s = 0; s < responses.n_scales(); ++s) {
        Search<T>& search = searches[static_cast<std::size_t>(s)];
        search.begin(images.nterms);
        std::vector<int> rows;                // with a run
        std::vector<std::size_t> first_runs;  // of each row, and the end of the last one
        for (std::size_t r = 0; r < search.n_runs(); ++r)
            if (rows.empty() || rows.back() != search.run(r).row) {
                rows.push_back(search.run(r).row);
                first_runs.push_back(r);
            }
        first_runs.push_back(search.n_runs());
        for (int t = 0; t < images.nterms && !search.empty(); ++t)
            convolve(responses, spectra[static_cast<std::size_t>(t)].data(), s, rows, images.threads,
                     [&](std::int64_t i, const T* row) {
                         for (std::size_t r = first_runs[i]; r < first_runs[i + 1]; ++r)
                             std::copy_n(row + search.run(r).column, search.length(r),
                                         search.right_hand_side(t) + search.run(r).place);
                     });
        if (frees_spectra) responses.release_spectrum(s);
    }
}

// Subtracts from each Taylor term t1 of the residual the convolutions of the terms t2 of
// `components` [nterms][ny][nx] with the PSF Taylor orders t1 + t2, and frees `components`.
// The PSF is 0 beyond its end. On a grid of the size of the image, which is periodic, a
// component near one edge would also change the opposite edge. So the grid is larger, by as
// much as the components are away from the centre: up to half of the image on each axis. In
// memory only the rows have this length. The columns are filled up with zeros a few at a
// time, so that these arrays are not larger than those of the search.
template <typename T>
void subtract_components(const Images& images, T* residual, const T* psf, std::vector<Buf<T>>& components) {
    using complex_t = std::complex<T>;
    const int nx = images.nx, ny = images.ny, nt = images.nterms, threads = images.threads;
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
            gx, n_rows, component_rows[static_cast<std::size_t>(t)].data(), threads, [&](int r, T* row) {
                std::copy_n(of_term.data() + static_cast<std::size_t>(box.j0 + r) * nx + box.i0, box.width(), row);
                std::fill(row + box.width(), row + gx, static_cast<T>(0));
            });
        of_term.release();
    }
    Buf<complex_t> psf_rows(ny * hx), product(ny * hx);
    for (int order = 0; order < 2 * nt - 1; ++order) {
        const T* of_order = psf + order * images.strides.psf;
        astroviper::fft::rfft_rows<T>(gx, ny, psf_rows.data(), threads, [&](int iy, T* row) {
            std::memcpy(row,
                        reinterpret_cast<const unsigned char*>(of_order) + static_cast<std::size_t>(iy) * nx * sizeof(T),
                        nx * sizeof(T));
            std::fill(row + nx, row + gx, static_cast<T>(0));
        });
        for (int t2 = std::max(0, order - (nt - 1)); t2 <= std::min(order, nt - 1); ++t2) {
            const complex_t* rows = component_rows[static_cast<std::size_t>(t2)].data();
            // Each block has the columns of the PSF and behind them those of the components.
            astroviper::fft::column_blocks<T>(
                static_cast<int>(hx), 2 * gy, threads, [&](int k0, int count, complex_t* columns) {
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
            T* of_term = residual + (order - t2) * images.strides.residual;
            const int first = (nx / 2 - box.i0 + gx) % gx;
            astroviper::fft::irfft_rows<T>(
                product.data(), gx, ny, T(1) / (static_cast<T>(gx) * static_cast<T>(gy)), threads,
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
    const Images images(nterms, nx, ny, 1, {.psf = psf_term_stride});
    scales = effective_scales(scales, nx, ny);
    clamp_small_scale_bias(small_scale_bias);
    PsfResponses<T> responses(nterms, nx, ny, scales, 1);
    responses.take(psf, images.strides.psf, std::vector<bool>(scales.size(), false), {0, 0}, 1);
    psf_support = std::max(responses.support()[0], responses.support()[1]);
    hessian = responses.hessians();
    inverse_hessian = responses.inverse_hessians();
    hessian_condition_number = responses.condition_numbers();
    return 0;
}

namespace {

// Whether one of n values is -0.0, which has only the bit of its sign.
template <typename T>
bool has_negative_zero(const T* a, int n) {
    using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    unsigned found = 0;
    for (int k = 0; k < n; ++k) {
        Bits bits;
        std::memcpy(&bits, a + k, sizeof(T));
        found |= bits == Bits(1) << (8 * sizeof(T) - 1);
    }
    return found != 0;
}

// The model of a call, to which its components are added.
template <typename T>
class Model {
public:
    // With keeps_components their sum is also kept by itself, for the residual after the call.
    Model(const Images& images, T* model, bool keeps_components)
        : images_(images), model_(model), components_(keeps_components ? static_cast<std::size_t>(images.nterms) : 0) {
        for (Buf<T>& of_term : components_) {
            of_term.resize(images.n_pixels());
            std::fill_n(of_term.data(), of_term.size(), static_cast<T>(0));
        }
        for (int t = 0; t < images.nterms; ++t)
            for (int j = 0; j < images.ny && !has_negative_zero_; ++j)
                has_negative_zero_ = has_negative_zero(plane(t) + static_cast<std::size_t>(j) * images.nx, images.nx);
    }

    std::vector<Buf<T>>& components() { return components_; }  // of each Taylor term, or none

    // Adds a component, which is not 0 up to `reach` pixels from its centre. Returns its flux in Taylor order 0.
    double add(const Component<T>& component, const T* shape, int reach, T gain, const Box& patch) {
        const int nx = images_.nx, side = 2 * reach + 1, x = component.x, y = component.y;
        const Box box = patch.overlap({x - reach, y - reach, x + reach, y + reach});
        double flux = 0.0;
        for (int t = 0; t < images_.nterms; ++t) {
            const T coefficient = component.coefficients[t];
            for (int j = box.j0; j <= box.j1; ++j) {
                const T* const from = shape + static_cast<std::size_t>(j - y + reach) * side + (box.i0 - x + reach);
                const std::size_t begin = static_cast<std::size_t>(j) * nx + box.i0;
                for (int i = 0; i < box.width(); ++i)
                    astroviper::scalar_add(plane(t), begin + i, from[i] * gain * coefficient);
                if (!components_.empty())
                    for (int i = 0; i < box.width(); ++i) components_[t][begin + i] += from[i] * gain * coefficient;
                for (int i = 0; t == 0 && i < box.width(); ++i) flux += from[i] * gain * coefficient;
            }
            // Around it the scale is 0 in the whole patch. This changes a pixel only if it is -0.0.
            if (has_negative_zero_)
                for (int j = patch.j0; j <= patch.j1; ++j)
                    for (int i = patch.i0; i <= patch.i1; ++i)
                        astroviper::scalar_add(plane(t), static_cast<std::size_t>(j) * nx + i,
                                               static_cast<T>(0) * gain * coefficient);
        }
        return flux;
    }

private:
    T* plane(int t) { return model_ + t * images_.strides.model; }

    const Images& images_;
    T* model_;
    std::vector<Buf<T>> components_;
    bool has_negative_zero_ = false;
};

// Finds the components of a call one after the other, adds them to the model and takes them from the right-hand
// sides of the searches. Their records go to `out`.
template <typename T>
void find_components(const Images& images, PsfResponses<T>& responses, std::vector<Search<T>>& searches,
                     Model<T>& model, int max_iter_per_cycle_updated, T gain, T threshold_per_cycle,
                     const deconvolvers::DivergenceControl<T>& divergence, bool record_iteration_history, bool all_terms,
                     CleanResult<T>& out) {
    using Block = typename Search<T>::Block;
    constexpr std::array update_blocks{update_block<1, T>, update_block<2, T>, update_block<3, T>, update_block<4, T>};
    const int ns = responses.n_scales(), nt = images.nterms;
    const auto update_block_of_terms = update_blocks[static_cast<std::size_t>(nt - 1)];
    const auto inverse_hessian = [&](int scale) { return responses.inverse_hessians().data() + scale * nt * nt; };

    std::vector<T> scale_bias(static_cast<std::size_t>(ns), static_cast<T>(1));
    if (ns > 1)
        for (int s = 0; s < ns; ++s)
            scale_bias[s] = static_cast<T>(1 - out.small_scale_bias * out.scales[s] / out.scales[ns - 1]);
    std::vector<bool> is_searched;
    std::vector<std::pair<int, Block*>> blocks;  // of all scales
    for (int s = 0; s < ns; ++s) {
        is_searched.push_back(!searches[s].empty());
        for (Block& block : searches[s].blocks()) blocks.emplace_back(s, &block);
    }

    // The scores of all pixels, or after a component of those that it changes. A thread needs some thousand pixels:
    // the pool takes as long to start its threads as one of them takes for 6000.
    constexpr int kPixels = 4096;
    std::size_t n_pixels = 0;
    for (const Search<T>& search : searches) n_pixels += search.n_pixels();
    const int threads = astroviper::pool::threads_for(images.threads, static_cast<double>(n_pixels), kPixels);
    const auto update_scores = [&](const Component<T>& component, bool is_first) {
        astroviper::pool::run(threads, [&](int thread) {
            for (std::size_t b = static_cast<std::size_t>(thread); b < blocks.size(); b += static_cast<std::size_t>(threads)) {
                const auto& [s, block] = blocks[b];
                update_block_of_terms(searches[s], *block, inverse_hessian(s), responses,
                                      is_first ? nullptr : &responses.response(s, component.scale), component);
            }
        });
    };
    // Of 0 and the values of a search, whose extremes are given, that of the largest magnitude. The first pixel of the
    // image comes first where every pixel can be chosen: no other one replaces it if it is not a number (casacore's
    // findMaxAbsMask).
    const auto peak_of = [&](const Search<T>& search, const T* values, T smallest, T largest) -> T {
        if (search.box() == Box{0, 0, images.nx - 1, images.ny - 1} && search.run(0).column == 0 && std::isnan(values[0]))
            return values[0];
        return std::abs(smallest) > std::abs(largest) ? smallest : largest;
    };
    const auto largest_score = [&](Search<T>& search) -> T {
        T smallest = static_cast<T>(0), largest = static_cast<T>(0);
        for (const Block& block : search.blocks()) {
            smallest = std::min(smallest, block.smallest);
            largest = std::max(largest, block.largest);
        }
        return peak_of(search, search.scores(), smallest, largest);
    };
    // The sum of the squares of the sizes, the scores of scale 0 times their weights, in a part of the image.
    const auto sum_of_scores = [&](const Box& part) -> double {
        Search<T>& search = searches[0];
        const T* const scores = search.scores();
        const T* const weight = search.weight();
        double sum = 0.0;
        for (std::size_t r = 0; r < search.n_runs(); ++r) {
            const auto& run = search.run(r);
            const int i0 = std::max(run.column, part.i0), i1 = std::min(run.column + search.length(r) - 1, part.i1);
            if (run.row < part.j0 || run.row > part.j1) continue;
            for (std::size_t k = run.place + (i0 - run.column), n = k + (i1 - i0 + 1); i0 <= i1 && k < n; ++k)
                sum += weight == nullptr ? static_cast<double>(scores[k]) : static_cast<double>(scores[k]) * weight[k];
        }
        return sum;
    };

    T loopgain = (gain > static_cast<T>(0)) ? gain : static_cast<T>(0.5);
    T prev_max = static_cast<T>(0);
    T min_max = static_cast<T>(0);
    T global_max_val = static_cast<T>(0);
    std::vector<T> max_scale_val(static_cast<std::size_t>(ns), static_cast<T>(0));
    deconvolvers::PlaneStopTest<T> stop_test;
    // The signed peak and the RMS of the Taylor-0 residual in the mask at the
    // last test (record_iteration_history); with all_terms those of the size.
    double last_peak = 0.0, last_rms = 0.0;
    const double n_masked = static_cast<double>(searches[0].n_pixels());
    // With all_terms: the sum of the squares of the sizes in the mask, and the part of it that the
    // patch of the last component has. Only this part changes with a component.
    double sum_scores = 0.0, sum_in_patch = 0.0;
    Box last_patch;
    auto check_convergence = [&](int itercount, bool component_selected) -> int {
        double sum_squares = 0.0;
        T peak = static_cast<T>(0), norma = static_cast<T>(1);
        if (all_terms) {
            peak = std::sqrt(std::max(max_scale_val[0], static_cast<T>(0)));
            sum_squares = std::max(sum_scores, 0.0);
        } else {
            Search<T>& search = searches[0];
            const T* const values = search.right_hand_side(0);
            const T* const weight = search.weight();
            const auto [smallest, largest] = extremes(values, weight, search.n_pixels());
            for (std::size_t k = 0; k < search.n_pixels(); ++k) {
                const double value = static_cast<double>(weight == nullptr ? values[k] : values[k] * weight[k]);
                sum_squares += value * value;
            }
            norma = static_cast<T>(1.0 / responses.hessians()[0]);
            peak = peak_of(search, values, smallest, largest) * norma;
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
    if (stop != kStopNone) {
        out.stop_code = stop;
        return;
    }
    Component<T> component;
    update_scores(component, true);
    if (all_terms) {
        last_patch = searches[0].box();
        sum_scores = sum_in_patch = sum_of_scores(last_patch);
    }
    for (int itercount = 0; all_terms || itercount < max_iter_per_cycle_updated; ++itercount) {
        for (int s = 0; s < ns; ++s)
            if (is_searched[s]) max_scale_val[s] = largest_score(searches[s]);
        if (all_terms) {
            stop = check_convergence(itercount - 1, itercount > 0);
            if (record_iteration_history && itercount > 0) out.history_rms.push_back(last_rms);
            if (stop != kStopNone || itercount == max_iter_per_cycle_updated) break;
        }
        global_max_val = static_cast<T>(-1e10);
        for (int s = 0; s < ns; ++s)
            if (max_scale_val[s] * scale_bias[s] > global_max_val) {
                global_max_val = max_scale_val[s] * scale_bias[s];
                component.scale = s;
            }
        if (!(global_max_val > static_cast<T>(0))) {
            stop = kStopThreshold;  // nothing left to clean
            break;
        }

        // The component: at the first pixel, in the order of the image, that has the largest score.
        Search<T>& found = searches[component.scale];
        const std::size_t place = found.place_of(max_scale_val[component.scale]);
        std::tie(component.x, component.y) = found.pixel(place);
        const double* const inverse = inverse_hessian(component.scale);
        for (int t1 = 0; t1 < nt; ++t1) {
            T c = static_cast<T>(0);
            for (int t2 = 0; t2 < nt; ++t2) c += static_cast<T>(inverse[t1 * nt + t2]) * found.right_hand_side(t2)[place];
            component.coefficients[t1] = c;
            component.gains[t1] = loopgain * c;
        }
        const double peak_before = last_peak;
        const Box patch = responses.patch(component.x, component.y);
        const double flux =
            model.add(component, responses.shape(component.scale), responses.reach(component.scale), loopgain, patch);

        // What it takes from the right-hand sides, and the scores after it.
        responses.make(component.scale, is_searched, images.threads);
        for (int s = 0; s < ns; ++s)
            for (std::size_t r = 0; r < searches[s].n_runs(); ++r) {
                const int row = searches[s].run(r).row;
                if (row >= patch.j0 && row <= patch.j1)
                    responses.ask_for_row(responses.response(s, component.scale), row - component.y);
            }
        responses.make_rows(images.threads);
        if (all_terms) {
            const Box in_mask = searches[0].box().overlap(patch);
            sum_scores -= in_mask == last_patch ? sum_in_patch : sum_of_scores(in_mask);
            last_patch = in_mask;
        }
        update_scores(component, false);
        if (all_terms) sum_scores += sum_in_patch = sum_of_scores(last_patch);

        ++out.iterations;
        const double scale_size = out.scales[component.scale];
        ++(scale_size == 0.0 ? out.n_point_components : out.n_scale_components);
        if (!all_terms) stop = check_convergence(itercount, true);
        if (record_iteration_history) {
            out.history_peak.push_back(peak_before);
            if (!all_terms) out.history_rms.push_back(last_rms);
            out.history_l.push_back(component.y);
            out.history_m.push_back(component.x);
            out.history_scale.push_back(scale_size);
            out.history_flux.push_back(flux);
        }
        if (stop) break;
    }
    if (stop == kStopNone && max_iter_per_cycle_updated > 0) stop = kStopMaxIter;
    out.stop_code = stop;
}

}  // namespace

template <typename T>
std::shared_ptr<PsfResponses<T>> prepare_psf(const T* psf, int nterms, int nx, int ny, const std::vector<float>& scales,
                                             int processing_function_threads, std::ptrdiff_t psf_term_stride,
                                             std::shared_ptr<PsfResponses<T>> earlier) {
    const Images images(nterms, nx, ny, processing_function_threads, {.psf = psf_term_stride});
    std::vector<float> effective = effective_scales(scales, nx, ny);
    if (earlier == nullptr || !earlier->is_for(nterms, nx, ny, effective)) {
        earlier.reset();
        earlier = std::make_shared<PsfResponses<T>>(nterms, nx, ny, std::move(effective), images.threads);
    }
    earlier->take(psf, images.strides.psf, images.threads);
    return earlier;
}

template <typename T>
CleanResult<T> clean(T* residual, T* model, const T* psf, const deconvolvers::CleanMask<T>& mask, int nterms, int nx,
                     int ny, const std::vector<float>& scales, float small_scale_bias, int max_iter_per_cycle_updated,
                     T gain, T threshold_per_cycle, T mask_threshold,
                     const deconvolvers::DivergenceControl<T>& divergence, TermStrides strides,
                     bool record_iteration_history, int processing_function_threads, bool all_terms,
                     bool update_residual, PsfResponses<T>* prepared) {
    if (max_iter_per_cycle_updated < 0) throw std::invalid_argument("max_iter_per_cycle_updated must be >= 0");
    if (!std::isfinite(static_cast<double>(gain)) ||
        !std::isfinite(static_cast<double>(threshold_per_cycle)) ||
        !std::isfinite(static_cast<double>(mask_threshold)))
        throw std::invalid_argument("gain, threshold_per_cycle and mask_threshold must be finite");
    if (threshold_per_cycle < static_cast<T>(0))
        throw std::invalid_argument("threshold_per_cycle must be >= 0");
    if (gain > static_cast<T>(1))
        throw std::invalid_argument("fixed gain must be <= 1; gain <= 0 selects adaptive gain");

    const Images images(nterms, nx, ny, processing_function_threads, strides);
    CleanResult<T> out;
    out.scales = effective_scales(scales, nx, ny);
    out.small_scale_bias = clamp_small_scale_bias(small_scale_bias);
    // A non-finite pixel spreads through every FFT convolution and ends the search as converged.
    if (!all_finite(residual, nterms, nx, ny, images.strides.residual, images.threads) ||
        !all_finite(model, nterms, nx, ny, images.strides.model, images.threads) ||
        (mask.values != nullptr && !all_finite(mask.values, 1, nx, ny, 0, images.threads)))
        throw std::invalid_argument("residual, model and mask must be finite");

    if (prepared != nullptr && update_residual)
        throw std::invalid_argument("the update of the residual needs the psf itself, not what was prepared of it");
    if (prepared != nullptr && !(prepared->is_for(nterms, nx, ny, out.scales) && !prepared->hessians().empty()))
        throw std::invalid_argument("the psf was prepared for other images or scales");
    // Of the steps before, for the largest arrays, those of a search.
    astroviper::give_back_free_memory((nterms + 1) * images.n_pixels() * sizeof(T));
    std::optional<PsfResponses<T>> of_call;
    PsfResponses<T>& responses = prepared != nullptr ? *prepared : of_call.emplace(nterms, nx, ny, out.scales, images.threads);

    // Without a threshold the convolved mask weighs the search with its own values.
    std::vector<Search<T>> searches =
        make_searches(responses, mask, mask_threshold > static_cast<T>(0), images.threads);
    if (prepared == nullptr) {
        // A component changes the right-hand sides at the offsets between two pixels of the searches.
        Box all;
        std::vector<bool> is_searched;
        for (const Search<T>& search : searches) {
            const Box& box = search.box();
            is_searched.push_back(!search.empty());
            if (search.empty()) continue;
            all = all.empty() ? box
                              : Box{std::min(all.i0, box.i0), std::min(all.j0, box.j0), std::max(all.i1, box.i1),
                                    std::max(all.j1, box.j1)};
        }
        responses.take(psf, images.strides.psf, is_searched,
                       {std::max(0, all.width() - 1), std::max(0, all.height() - 1)}, images.threads);
    }
    out.psf_support = std::max(responses.support()[0], responses.support()[1]);
    out.hessian = responses.hessians();
    out.inverse_hessian = responses.inverse_hessians();
    out.hessian_condition_number = responses.condition_numbers();
    make_right_hand_sides(images, residual, responses, searches, prepared == nullptr);

    Model<T> model_of_call(images, model, update_residual);
    try {
        find_components(images, responses, searches, model_of_call, max_iter_per_cycle_updated, gain,
                        threshold_per_cycle, divergence, record_iteration_history, all_terms, out);
    } catch (...) {
        responses.forget_responses();  // a prepared PSF can be used again
        throw;
    }
    // The residual after the components.
    searches.clear();
    of_call.reset();
    if (update_residual && out.iterations > 0) subtract_components(images, residual, psf, model_of_call.components());

    if (all_terms)
        out.peak_residual = largest_size<T>(residual, images.strides.residual, mask, out.inverse_hessian, nterms, images.n_pixels());
    else if (mask.given())
        out.peak_residual = peak_abs_masked<T>(residual, mask, images.n_pixels());
    else
        out.peak_residual = peak_abs<T>(residual, images.n_pixels());
    out.model_flux = sum_array<T>(model, images.n_pixels());
    return out;
}

template <typename T>
void principal_solution(T* residual, const double* inverse_hessian, int nterms, int nx, int ny) {
    check_geometry(nterms, nx, ny);
    const std::size_t n = static_cast<std::size_t>(nx) * ny;
    if (!all_finite(residual, nterms, nx, ny, static_cast<std::ptrdiff_t>(n), 1))
        throw std::invalid_argument("residual must be finite");
    if (!all_finite(inverse_hessian, 1, nterms, nterms, 0, 1))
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
                                         bool, bool, PsfResponses<float>*);
template CleanResult<double> clean<double>(double*, double*, const double*, const deconvolvers::CleanMask<double>&, int, int, int,
                                           const std::vector<float>&, float, int, double, double, double,
                                           const deconvolvers::DivergenceControl<double>&, TermStrides, bool, int,
                                           bool, bool, PsfResponses<double>*);
template std::shared_ptr<PsfResponses<float>> prepare_psf<float>(const float*, int, int, int, const std::vector<float>&, int,
                                                                 std::ptrdiff_t, std::shared_ptr<PsfResponses<float>>);
template std::shared_ptr<PsfResponses<double>> prepare_psf<double>(const double*, int, int, int, const std::vector<float>&,
                                                                   int, std::ptrdiff_t, std::shared_ptr<PsfResponses<double>>);
template void principal_solution<float>(float*, const double*, int, int, int);
template void principal_solution<double>(double*, const double*, int, int, int);

}  // namespace mtmfs
