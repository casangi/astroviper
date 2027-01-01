#pragma once

// The pixels at which a component of one scale may be found, and what the search needs there:
// the right-hand sides R_t, the residual of each Taylor term convolved with the scale, and the
// score sum_t1 c_t1 R_t1 with the coefficients c = H^-1 R, which is what a component takes from
// the squares of the residual.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <utility>
#include <vector>

#include "mt_psf_responses.hpp"
#include "mt_spectra.hpp"
#include "mtmfs_clean.hpp"
#include "work_buffer.hpp"

namespace mtmfs {

// The smallest and the largest of 0 and the n values a[k], times w[k] if there are weights w. Values
// that are not a number are left out.
template <typename T>
std::pair<T, T> extremes(const T* a, const T* w, std::size_t n) {
    using V = Vector<T>;
    constexpr std::size_t kVectors = 4, kLanes = VectorOf<T>::kLanes;
    std::array<V, kVectors> smallest{}, largest{};
    std::size_t k = 0;
    for (; k + kVectors * kLanes <= n; k += kVectors * kLanes)
        for (std::size_t v = 0; v < kVectors; ++v) {
            V value = load<V>(a + k + v * kLanes);
            if (w != nullptr) value *= load<V>(w + k + v * kLanes);
            smallest[v] = value < smallest[v] ? value : smallest[v];
            largest[v] = value > largest[v] ? value : largest[v];
        }
    std::pair<T, T> result(static_cast<T>(0), static_cast<T>(0));
    const auto take = [&](T value) {
        if (value < result.first) result.first = value;
        if (value > result.second) result.second = value;
    };
    for (std::size_t v = 0; v < kVectors; ++v)
        for (std::size_t lane = 0; lane < kLanes; ++lane) {
            take(smallest[v][lane]);
            take(largest[v][lane]);
        }
    for (; k < n; ++k) take(w != nullptr ? a[k] * w[k] : a[k]);
    return result;
}

template <typename T>
class Search {
public:
    // A run of pixels beside each other in a row of the image: its first pixel, and the place of its
    // values in the arrays. The next run begins where it ends.
    struct Run {
        int row, column;
        std::size_t place;
    };
    // Whole rows of runs, for which one thread makes the scores, and the extremes of these.
    struct Block {
        std::size_t first_run, last_run;  // [first_run, last_run)
        T smallest, largest;              // of 0 and the scores times the weights
    };

    // A mask of isolated pixels can have a run for every second pixel.
    // Count the starts before adding them, so the vector never has to double.
    void reserve_mask_runs(const unsigned char* flags, int nx, int ny) {
        std::size_t count = 0;
        for (int row = 0; row < ny; ++row, flags += nx) {
            count += flags[0] != 0;
            for (int i = 1; i < nx; ++i)
                count += flags[i] != 0 && flags[i - 1] == 0;
        }
        if (count) runs_.reserve(count + 1);  // with the end of the last run
    }

    // Adds the pixels [begin, end) of a row. The rows, and the pixels of each, come in their order.
    void add_run(int row, int begin, int end) {
        if (runs_.empty()) {
            box_ = {begin, row, end - 1, row};
            runs_.push_back({0, 0, 0});  // the end of the last run
        }
        box_ = {std::min(box_.i0, begin), box_.j0, std::max(box_.i1, end - 1), row};
        runs_.back() = {row, begin, n_pixels_};
        n_pixels_ += end - begin;
        runs_.push_back({0, 0, n_pixels_});
    }
    // The same for n pixels from a column on, without those whose values are 0.
    template <typename W>
    void add_runs(int row, int column, const W* values, int n) {
        for (int i = next(values, 0, n); i < n; i = next(values, i, n)) {
            const int first = i;
            while (i < n && values[i] != static_cast<W>(0)) ++i;
            add_run(row, column + first, column + i);
        }
    }

    bool empty() const { return n_pixels_ == 0; }
    const Box& box() const { return box_; }  // around all pixels
    std::size_t n_pixels() const { return n_pixels_; }
    std::size_t n_runs() const { return runs_.empty() ? 0 : runs_.size() - 1; }
    const Run& run(std::size_t r) const { return runs_[r]; }
    int length(std::size_t r) const { return static_cast<int>(runs_[r + 1].place - runs_[r].place); }
    // The pixel (column, row) of a place in the arrays.
    std::array<int, 2> pixel(std::size_t place) const {
        const auto next = std::upper_bound(runs_.begin(), runs_.end(), place,
                                           [](std::size_t at, const Run& run) { return at < run.place; });
        const Run& run = *(next - 1);
        return {run.column + static_cast<int>(place - run.place), run.row};
    }

    // The place of the first pixel whose score times its weight is this one, the largest of a block.
    std::size_t place_of(T score) {
        for (const Block& block : blocks_)
            for (std::size_t k = runs_[block.first_run].place; block.largest == score && k < runs_[block.last_run].place; ++k)
                if (score == (weights.size() == 0 ? scores()[k] : scores()[k] * weights[k])) return k;
        return 0;
    }

    // The weights of the pixels, or none: then all are 1.
    astroviper::Buf<T> weights;
    const T* weight() const { return weights.data(); }

    // Makes room for the right-hand sides and the scores.
    void begin(int n_terms) {
        constexpr std::size_t kPixels = 1024;  // of a block
        n_terms_ = n_terms;
        values_.resize((n_terms + 1) * n_pixels_);
        blocks_.clear();
        for (std::size_t r = 0; r < n_runs(); ++r) {
            const bool is_new_row = r == 0 || runs_[r].row != runs_[r - 1].row;
            if (r == 0 || (is_new_row && runs_[r].place - runs_[blocks_.back().first_run].place >= kPixels))
                blocks_.push_back({r, r, static_cast<T>(0), static_cast<T>(0)});
            blocks_.back().last_run = r + 1;
        }
    }
    T* right_hand_side(int term) { return values_.data() + term * n_pixels_; }
    T* scores() { return right_hand_side(n_terms_); }
    std::vector<Block>& blocks() { return blocks_; }

private:
    static int next(const T* values, int i, int end) {
        while (i < end && values[i] == static_cast<T>(0)) ++i;
        return i;
    }
    static int next(const unsigned char* values, int i, int end) {
        for (std::uint64_t eight = 0; i + 8 <= end; i += 8) {
            std::memcpy(&eight, values + i, 8);
            if (eight != 0) break;
        }
        while (i < end && values[i] == 0) ++i;
        return i;
    }

    Box box_;
    std::vector<Run> runs_;
    std::size_t n_pixels_ = 0;
    int n_terms_ = 0;
    astroviper::Buf<T> values_;  // [n_terms + 1][n_pixels]
    std::vector<Block> blocks_;
};

// A component of the scale `scale` at the pixel (x, y): the coefficient of each Taylor term, and this times the gain.
template <typename T>
struct Component {
    int scale = 0, x = 0, y = 0;
    std::array<T, kMaxTaylorTerms> coefficients{}, gains{};
};

// The factors of make_scores() in all lanes: the gains of a component, and the inverse Hessian [t1][t2].
template <int N, typename T>
struct Factors {
    std::array<Vector<T>, N> gains;
    std::array<Vector<T>, N * N> inverse;

    Factors(const Component<T>& component, const double* inverse_hessian) {
        for (int lane = 0; lane < VectorOf<T>::kLanes; ++lane) {
            for (int t = 0; t < N; ++t) gains[t][lane] = component.gains[t];
            for (int t = 0; t < N * N; ++t) inverse[t][lane] = static_cast<T>(inverse_hessian[t]);
        }
    }
};

// The scores of n pixels, which follow their right-hand sides: [N + 1][stride]. With kIsChanged a component is
// subtracted from the right-hand sides first. Its response in the Taylor orders lies response_stride values apart.
template <int N, bool kIsChanged, typename T>
inline void make_scores(T* __restrict values, std::size_t stride, const T* response, std::size_t response_stride,
                        const Factors<N, T>& factors, std::size_t n) {
    // V is a vector, or T for the pixels that do not fill one.
    const auto at = [&]<typename V>(std::size_t k, auto factor) {
        std::array<V, N> r;
        for (int t = 0; t < N; ++t) r[t] = load<V>(values + t * stride + k);
        if constexpr (kIsChanged) {
            std::array<V, 2 * N - 1> of_order;
            for (int order = 0; order < 2 * N - 1; ++order) of_order[order] = load<V>(response + order * response_stride + k);
            for (int t1 = 0; t1 < N; ++t1) {
                for (int t2 = 0; t2 < N; ++t2) r[t1] -= of_order[t1 + t2] * factor(factors.gains[t2]);
                store(values + t1 * stride + k, r[t1]);
            }
        }
        V score{};
        for (int t1 = 0; t1 < N; ++t1) {
            V coefficient = factor(factors.inverse[t1 * N]) * r[0];
            for (int t2 = 1; t2 < N; ++t2) coefficient += factor(factors.inverse[t1 * N + t2]) * r[t2];
            score += coefficient * r[t1];
        }
        store(values + N * stride + k, score);
    };
    std::size_t k = 0;
    for (; k + VectorOf<T>::kLanes <= n; k += VectorOf<T>::kLanes)
        at.template operator()<Vector<T>>(k, [](const Vector<T>& v) { return v; });
    for (; k < n; ++k) at.template operator()<T>(k, [](const Vector<T>& v) { return v[0]; });
}

// The scores of a block of pixels and their extremes, after a component if there is one: `response` is what it
// takes from the residual that is convolved with the scale of the search.
template <int N, typename T>
void update_block(Search<T>& search, typename Search<T>::Block& block, const double* inverse_hessian,
                  const PsfResponses<T>& responses, const typename PsfResponses<T>::Response* response,
                  const Component<T>& component) {
    const Factors<N, T> factors(component, inverse_hessian);
    const std::size_t stride = search.n_pixels(), begin = search.run(block.first_run).place,
                      end = search.run(block.last_run).place;
    T* const values = search.right_hand_side(0);
    if (response == nullptr) {
        make_scores<N, false>(values + begin, stride, static_cast<const T*>(nullptr), 0, factors, end - begin);
    } else {
        const Box patch = responses.patch(component.x, component.y);
        if (search.run(block.first_run).row > patch.j1 || search.run(block.last_run - 1).row < patch.j0) return;
        // The part of a run in the patch: its place in the arrays, its pixels, and what the component takes from them.
        struct Part {
            std::size_t place = 0, n = 0;
            const T* response = nullptr;
        };
        const auto part_of = [&](std::size_t r) {
            const typename Search<T>::Run& run = search.run(r);
            const int i0 = std::max(run.column, patch.i0), i1 = std::min(run.column + search.length(r) - 1, patch.i1);
            if (run.row < patch.j0 || run.row > patch.j1 || i1 < i0) return Part{};
            return Part{run.place + (i0 - run.column), static_cast<std::size_t>(i1 - i0 + 1),
                        responses.row(*response, run.row - component.y) + (i0 - component.x)};
        };
        // The parts of the response lie far from each other in the main memory: so that of a later run is asked for now.
        constexpr std::size_t kAhead = 3;
        for (std::size_t r = block.first_run; r < block.last_run; ++r) {
            const Part part = part_of(r), later = r + kAhead < block.last_run ? part_of(r + kAhead) : Part{};
            for (int order = 0; order < 2 * N - 1 && later.n > 0; ++order)
                __builtin_prefetch(later.response + order * responses.row_stride());
            make_scores<N, true>(values + part.place, stride, part.response, responses.row_stride(), factors, part.n);
        }
    }
    const T* const weight = search.weight();
    std::tie(block.smallest, block.largest) =
        extremes(search.scores() + begin, weight == nullptr ? nullptr : weight + begin, end - begin);
}

}  // namespace mtmfs
