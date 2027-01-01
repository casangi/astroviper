#pragma once

// What a component takes from the residual that is convolved with a scale: the response, the
// point spread function (PSF) convolved with this scale and with that of the component. There
// is one for each pair of scales. Their centres give the Hessians of the Taylor terms.

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

#include "mt_spectra.hpp"
#include "work_buffer.hpp"

namespace mtmfs {

// Inclusive pixel box [i0, i1] x [j0, j1]; empty when i1 < i0.
struct Box {
    int i0 = 0, j0 = 0, i1 = -1, j1 = -1;

    bool empty() const { return i1 < i0 || j1 < j0; }
    int width() const { return i1 - i0 + 1; }
    int height() const { return j1 - j0 + 1; }
    Box overlap(const Box& o) const {
        return {std::max(i0, o.i0), std::max(j0, o.j0), std::min(i1, o.i1), std::min(j1, o.j1)};
    }
    bool operator==(const Box&) const = default;
};

// Whether planes of ny rows of nx values, which are `stride` values apart, are finite.
template <typename T>
bool all_finite(const T* planes, int n_planes, int nx, int ny, std::ptrdiff_t stride, int threads);

template <typename T>
class PsfResponses {
public:
    using Columns = typename SpectrumGrid<T>::Columns;

    // For images of nx x ny pixels. `scales` are those of effective_scales(): the sorted sizes in
    // pixels, the first is 0.
    PsfResponses(int n_terms, int nx, int ny, std::vector<float> scales, int threads);

    // Takes a PSF [2 n_terms - 1][ny][nx], whose orders are `stride` values apart, and makes the
    // Hessians. The array is not needed after the call. What was made of the PSF before is lost.
    // The responses are made when a component needs them, from the spectra of the PSF.
    void take(const T* psf, std::ptrdiff_t stride, int threads);
    // The same for one clean with components of the scales for which is_searched is true: it makes
    // all of their responses, and keeps of them only what is at most `reach` pixels away from the
    // centre along x and y, and no spectrum of the PSF.
    void take(const T* psf, std::ptrdiff_t stride, const std::vector<bool>& is_searched, std::array<int, 2> reach,
              int threads);

    bool is_for(int n_terms, int nx, int ny, const std::vector<float>& scales) const {
        return n_terms == n_terms_ && nx == grid_.nx() && ny == grid_.ny() && scales == scales_;
    }
    int n_scales() const { return static_cast<int>(scales_.size()); }
    const std::vector<float>& scales() const { return scales_; }
    const SpectrumGrid<T>& grid() const { return grid_; }

    // A scale on the (2 reach + 1)^2 pixels around its centre, and its spectrum.
    int reach(int scale) const { return static_cast<int>(scales_[scale]); }
    const T* shape(int scale) const { return shapes_[scale].data(); }
    const Columns* spectrum(int scale) const { return spectra_[scale].data(); }
    void release_spectrum(int scale) { spectra_[scale].release(); }

    // [scale][t1][t2] and [scale]; empty without a PSF.
    const std::vector<double>& hessians() const { return hessians_; }
    const std::vector<double>& inverse_hessians() const { return inverse_hessians_; }
    const std::vector<double>& condition_numbers() const { return condition_numbers_; }

    // The sides of the patch around a component in which it changes the residual, and its pixels in
    // the image for a component at (x, y).
    std::array<int, 2> support() const { return support_; }
    Box patch(int x, int y) const {
        const int i0 = x - support_[0] / 2, j0 = y - support_[1] / 2;
        return Box{i0, j0, i0 + support_[0] - 1, j0 + support_[1] - 1}.overlap({0, 0, grid_.nx() - 1, grid_.ny() - 1});
    }

    struct Response {
        astroviper::Buf<T> values;           // [row][order][row_stride()]
        std::vector<unsigned char> has_row;  // whether a row has its values, not only their half spectrum
        bool is_made = false;
    };
    // That of the scale s to a component of the scale m.
    Response& response(int s, int m) { return responses_[index(s, m)]; }
    // Makes those of the scales for which is_searched is true to components of the scale m.
    void make(int m, const std::vector<bool>& is_searched, int threads);
    // Forgets all of them: make() makes those that are needed again. After an exception one can be unfinished.
    void forget_responses() {
        for (Response& response : responses_) response.is_made = false;
        missing_.clear();
    }

    // The values of the Taylor order 0 in the row dy from the centre on: that at (dx, dy) from the
    // component is [dx], and those of the next orders follow after row_stride() values each.
    const T* row(const Response& response, int dy) const {
        return response.values.data() + row_index(dy) * n_orders() * row_stride_ + (support_[0] / 2 - kept_.i0);
    }
    std::size_t row_stride() const { return row_stride_; }
    // A row must be asked for before it is read. make_rows() makes those that were asked for.
    void ask_for_row(Response& response, int dy) {
        unsigned char& has_row = response.has_row[row_index(dy)];
        if (has_row) return;
        has_row = 1;
        T* const values = response.values.data() + row_index(dy) * n_orders() * row_stride_;
        for (int order = 0; order < n_orders(); ++order) missing_.push_back(values + order * row_stride_);
    }
    void make_rows(int threads);

private:
    using Pair = std::array<int, 2>;  // of scales, the larger one first
    struct Product {                  // of a Taylor order of the PSF and two scales
        int order;
        Pair scales;
    };

    int n_orders() const { return 2 * n_terms_ - 1; }
    std::size_t row_index(int dy) const { return static_cast<std::size_t>(dy + support_[1] / 2 - kept_.j0); }
    static std::size_t index(int s1, int s2) {
        const std::size_t larger = std::max(s1, s2);
        return larger * (larger + 1) / 2 + std::min(s1, s2);
    }
    void take_pairs(const T* psf, std::ptrdiff_t stride, const std::vector<Pair>& pairs, std::array<int, 2> reach,
                    bool keeps_spectra, int threads);
    void find_peak(const T* psf);
    void begin(const std::vector<Pair>& pairs);
    void multiply(const std::vector<Product>& products, int threads);
    void cut(const T* image_row, T* values) const;
    void make_hessians(int threads);

    int n_terms_;
    std::vector<float> scales_;
    SpectrumGrid<T> grid_;
    std::vector<astroviper::Buf<T>> shapes_;
    std::vector<astroviper::Buf<Columns>> spectra_;
    std::array<int, 2> support_;

    std::array<int, 2> peak_{};                         // the pixel of the PSF that is its centre
    std::vector<astroviper::Buf<Columns>> psf_spectra_;  // of each order, or of one after the other
    std::vector<double> hessians_, inverse_hessians_, condition_numbers_;

    Box kept_;                      // the pixels of the patches that the responses have
    bool holds_half_rows_ = false;  // whether a row is made in two steps, the second one when it is asked for
    std::size_t row_stride_ = 0;
    std::vector<Response> responses_;
    std::vector<T*> missing_;
};

extern template bool all_finite<float>(const float*, int, int, int, std::ptrdiff_t, int);
extern template bool all_finite<double>(const double*, int, int, int, std::ptrdiff_t, int);
extern template class PsfResponses<float>;
extern template class PsfResponses<double>;

}  // namespace mtmfs
