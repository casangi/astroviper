// The fast gridder with beams: the places of the samples, their order and the threads. The cells of
// the samples are calculated in aw_kernels.inc.
//
// The places and the matrices of a sample are those of the reference, by its code, which this file
// includes (read only).

#include "../../../../processing_functions/imaging/gridders/aw_projection/aw_projection_grid_cpp/src/aw_projection_grid.cpp"

#include <atomic>
#include <memory>
#include <new>
#include <numeric>

#include "aw_fast.hpp"
#include "aw_kernels.hpp"
#include "strict_fp.hpp"

namespace aw_fast {
namespace {

using aw_projection::adjoint;
using aw_projection::Inputs;
using aw_projection::multiply;
using astroviper::scalar_load;
using Matrix = aw_projection::Matrix<double>;

// The samples are placed, sorted and calculated in batches of at most this number, which bounds the
// memory.
constexpr i64 kBatch = 1 << 14;
// Samples with their places in the same tile of this number of cells follow each other, so that
// their cells of the grid are still in the cache.
constexpr i64 kTile = 32;
// With a table of Jones matrices, at most this number of samples is calculated together, and fewer
// if they have together more than kGroupColumns columns, which bounds the scratch memory.
constexpr i64 kGroup = 256, kGroupColumns = kGroup * 64;
// The threads of the degridder take this number of samples at a time.
constexpr i64 kShare = kGroup;
// The gridder has this number of strips of the grid for each thread: enough for threads that end
// together, and few enough for large groups of samples in a strip.
constexpr i64 kStrips = 4;

struct PlacedSample {
    Sample sample;
    // The order of the calculation: by the nodes of w' in the table of Jones matrices, the plane of
    // the grid, the tile along u and v, and the number of the visibility.
    std::array<i64, 5> order;
    i64 number;  // of the visibility, along time, baseline and frequency
    double weight;
    // Of the degridder: what turns the sums into the matrix of the visibility.
    Matrix left, right;
    bool exchanged;
};

void store(const Matrix& matrix, double* numbers) {
    for (int k = 0; k < 4; ++k) {
        numbers[2 * k] = matrix[k].real();
        numbers[2 * k + 1] = matrix[k].imag();
    }
}
Matrix load(const double* numbers) {
    Matrix matrix;
    for (int k = 0; k < 4; ++k) matrix[k] = {numbers[2 * k], numbers[2 * k + 1]};
    return matrix;
}

// Places a sample, or returns false for one that is left out. `data` is the matrix of the visibility
// for the gridder, and null for the degridder.
bool place(const Inputs& in, i64 number, const Matrix* data, double weight, PlacedSample& out) {
    const i64 i_frequency = number % in.n_frequency, i_row = number / in.n_frequency;
    const i64 i_time = i_row / in.n_baseline;
    aw_projection::Sample s;
    if (!aw_projection::place_sample(in, i_time, i_row % in.n_baseline, i_frequency, s)) return false;
    out.number = number;
    out.weight = weight;
    out.exchanged = s.exchanged;

    Sample& sample = out.sample;
    for (int axis = 0; axis < 2; ++axis) {
        sample.first[axis] = s.first[axis];
        sample.size[axis] = s.last[axis] - s.first[axis] + 1;
        sample.middle[axis] = s.middle[axis];
    }
    sample.nu_x[0] = s.nu_x.per_u, sample.nu_x[1] = s.nu_x.per_v;
    sample.nu_y[0] = s.nu_y.per_u, sample.nu_y[1] = s.nu_y.per_v;
    for (int axis = 0; axis < 2; ++axis) {
        sample.x[axis] = sample.nu_x[axis] * s.per_step_x;
        sample.y[axis] = sample.nu_y[axis] * (in.round_beam ? s.per_step_x : s.per_step_y);
    }
    sample.support_squared = s.support_squared;
    sample.w[0] = s.w_fraction.constant, sample.w[1] = s.w_fraction.per_u, sample.w[2] = s.w_fraction.per_v;
    const double sign = s.other_half ? -1.0 : 1.0;
    sample.turns[0] = sign * s.turns.constant, sample.turns[1] = sign * s.turns.per_u;
    sample.turns[2] = sign * s.turns.per_v;
    sample.table = s.table;
    sample.next_w = s.next_w;
    sample.plane = aw_projection::first_plane(in, i_time, i_frequency);
    sample.adjoint = s.other_half;
    const i64 node = in.round_beam ? 0
                                   : (s.table - reinterpret_cast<const float*>(in.table)) /
                                         (2 * in.n_x * in.n_y * in.n_element);
    out.order = {node, sample.plane, static_cast<i64>(s.middle[0]) / kTile, static_cast<i64>(s.middle[1]) / kTile,
                 number};

    // For the gridder, matrix = P1 V P2^H and sky = F1^H (K matrix) F2 with the table K. For the
    // degridder, V = P1^H (K^H (F1 sky F2^H)) P2. A round beam is one number, so that F is a factor
    // of the data, too.
    Matrix matrix{}, left = s.receptors1, right = adjoint(s.receptors2);
    if (data != nullptr) {
        left = adjoint(left);
        right = adjoint(right);
        matrix = s.exchanged ? adjoint(*data) : *data;
        matrix = multiply(multiply(s.corrected1, matrix), adjoint(s.corrected2));
        if (in.round_beam) matrix = multiply(multiply(left, matrix), right);
        for (std::complex<double>& value : matrix) value *= weight * s.scale;
    } else {
        out.left = adjoint(s.corrected1);
        out.right = s.corrected2;
        if (in.round_beam) {
            out.left = multiply(out.left, left);
            out.right = multiply(right, out.right);
        }
        for (std::complex<double>& value : out.left) value *= s.scale;
    }
    if (in.round_beam) {
        store(matrix, sample.data);
        return true;
    }
    if (s.other_half) {
        matrix = adjoint(matrix);
        const Matrix former_left = left;
        left = adjoint(right);
        right = adjoint(former_left);
    }
    store(matrix, sample.data);
    if (in.circular_receptors) {
        store({left[0] * right[0], left[0] * right[3], left[3] * right[0], left[3] * right[3]}, sample.receptors);
    } else {
        for (int k = 0; k < 4; ++k) {
            sample.receptors[k] = left[k].real();
            sample.receptors[4 + k] = right[k].real();
        }
    }
    return true;
}

struct FreeAligned {
    void operator()(void* memory) const { ::operator delete(memory, std::align_val_t{64}); }
};

// The samples of a call, one batch after the other.
class Batches {
    const int n_threads_;
    const i64 n_visibility_;
    i64 next_ = 0;
    std::vector<std::vector<PlacedSample>> parts_;  // of the threads
    std::vector<i64> element_;
    std::vector<Sample*> order_;

public:
    std::vector<PlacedSample*> samples;  // in the order of the calculation
    Work work;                           // all of them, and all rows of the grid

    Batches(const Inputs& in, int processing_function_threads)
        : n_threads_(astroviper::thread_count(processing_function_threads, kBatch)),
          n_visibility_(in.n_time * in.n_baseline * in.n_frequency),
          parts_(static_cast<std::size_t>(n_threads_)) {
        for (i64 e = 0; e < in.n_element && !in.round_beam; ++e)
            element_.push_back(scalar_load(in.mueller_element, e));
        work.n_u = in.n_u, work.n_v = in.n_v, work.n_polarization = in.n_polarization;
        for (int axis = 0; axis < 2; ++axis) work.cell[axis] = scalar_load(in.cell_uv, axis);
        const auto correlation = aw_projection::correlations_of_planes(in);
        std::copy(correlation.begin(), correlation.end(), work.plane_correlation);
        work.row_begin = 0, work.row_end = in.n_u;
        work.n_x = in.n_x, work.n_y = in.n_y;
        work.n_element = static_cast<i64>(element_.size());
        work.element = element_.data();
        work.circular_receptors = in.circular_receptors;
    }

    i64 n_sample() const { return static_cast<i64>(samples.size()); }

    // Makes the next batch, or returns false after the last one. place_one(number, sample) places the
    // sample of a visibility, or returns false.
    template <typename Function>
    bool next(Function place_one) {
        for (auto& part : parts_) part.clear();
        // Until the batch is nearly full: a call has the samples of one w layer only.
        for (i64 n_sample = 0; next_ < n_visibility_ && n_sample <= kBatch * 3 / 4;) {
            const i64 n = std::min(kBatch - n_sample, n_visibility_ - next_);
            astroviper::run_threads(n_threads_, [&](int t) {
                auto& part = parts_[static_cast<std::size_t>(t)];
                for (i64 i = next_ + n * t / n_threads_; i < next_ + n * (t + 1) / n_threads_; ++i)
                    if (!place_one(i, part.emplace_back())) part.pop_back();
            });
            next_ += n;
            n_sample = 0;
            for (const auto& part : parts_) n_sample += static_cast<i64>(part.size());
        }
        samples.clear();
        order_.clear();
        i64 size = 0;
        for (auto& part : parts_)
            for (PlacedSample& placed : part) {
                samples.push_back(&placed);
                size = std::max({size, placed.sample.size[0], placed.sample.size[1]});
            }
        std::sort(samples.begin(), samples.end(),
                  [](const PlacedSample* a, const PlacedSample* b) { return a->order < b->order; });
        for (PlacedSample* placed : samples) order_.push_back(&placed->sample);
        work.sample = order_.data();
        work.n_column = (size + 2 * kCells - 2) / kCells * kCells;
        work.n_group = work.n_element == 0 ? 1 : std::clamp<i64>(kGroupColumns / work.n_column, 1, kGroup);
        number_groups();
        return !samples.empty();
    }

    // A group has samples that follow each other and have the same nodes of w'. The order in which a
    // cell of the grid gets its samples depends on the groups. So they are those of the whole batch,
    // whatever part of it a thread takes.
    void number_groups() {
        i64 group = 0, first = 0;
        for (i64 i = 0; i < n_sample(); ++i) {
            if (i - first == work.n_group || work.sample[i]->table != work.sample[first]->table) {
                ++group;
                first = i;
            }
            work.sample[i]->group = group;
        }
    }

    // function(work) on each thread, with the scratch memory of the thread.
    template <typename Function>
    void run(int n_threads, Function function) const {
        const i64 for_group = work.n_element == 0 ? 0 : work.n_group;
        const i64 n_bytes = kScratch + kScratchPerColumn * work.n_column +
                            (kScratchPerSample + kScratchPerSampleColumn * work.n_column) * for_group;
        astroviper::run_threads(n_threads, [&](int) {
            const std::unique_ptr<void, FreeAligned> scratch(
                ::operator new(static_cast<std::size_t>(n_bytes), std::align_val_t{64}));
            Work of_thread = work;
            of_thread.scratch = scratch.get();
            function(of_thread);
        });
    }
};

Kernels kernels_of(astroviper::fast::Isa isa) {
#if defined(AV_HAVE_AVX2)
    if (isa == astroviper::fast::Isa::avx2) return avx2_kernels();
#endif
    static_cast<void>(isa);
    return generic_kernels();
}

}  // namespace

template <typename Real>
void aw_projection_grid(std::complex<Real>* grid, double* normalization,
                        const astroviper::ComplexSamples& visibility, const astroviper::RealSamples& weight,
                        const Inputs& in, int processing_function_threads, astroviper::fast::Isa isa) {
    const Kernels kernels = kernels_of(isa);
    const auto grid_samples = std::is_same_v<Real, float> ? kernels.grid_single : kernels.grid_double;
    const auto place_one = [&](i64 number, PlacedSample& sample) {
        const i64 i_frequency = number % in.n_frequency, i_row = number / in.n_frequency;
        const i64 i_time = i_row / in.n_baseline, i_baseline = i_row % in.n_baseline;
        Matrix data{};
        for (i64 c = 0; c < in.n_correlation; ++c) {
            const double one_weight = weight(i_time, i_baseline, i_frequency, c);
            const std::complex<double> value = visibility(i_time, i_baseline, i_frequency, c);
            if (!std::isfinite(one_weight) || one_weight == 0.0 || !std::isfinite(value.real()) ||
                !std::isfinite(value.imag()))
                return false;
            data[scalar_load(in.correlation_index, c)] = value;
        }
        return place(in, number, &data, weight(i_time, i_baseline, i_frequency, 0), sample);
    };

    // The threads take one strip of rows of the grid after the other, and add to it all samples with
    // cells there, in the same order and groups. So the sums do not depend on the number of threads.
    const int n_threads = astroviper::thread_count(processing_function_threads, in.n_u);
    const i64 n_row = n_threads == 1 ? in.n_u : (in.n_u + kStrips * n_threads - 1) / (kStrips * n_threads);
    const auto n_strip = static_cast<std::size_t>((in.n_u + n_row - 1) / n_row);
    std::vector<std::vector<Sample*>> samples_of(n_strip);
    std::vector<std::size_t> strips(n_strip);
    Batches batches(in, processing_function_threads);
    while (batches.next(place_one)) {
        for (auto& samples : samples_of) samples.clear();
        for (PlacedSample* const placed : batches.samples) {
            Sample& sample = placed->sample;
            for (i64 p = 0; p < in.n_polarization; ++p)
                astroviper::scalar_add(normalization, sample.plane + p, placed->weight);
            for (i64 cell = sample.first[0], end = cell + sample.size[0]; cell < end;) {
                const i64 row = (cell + in.n_u) % in.n_u;
                auto& samples = samples_of[static_cast<std::size_t>(row / n_row)];
                // Around the edge of the grid a sample can come back to its first strip.
                if (samples.empty() || samples.back() != &sample) samples.push_back(&sample);
                cell += std::min(n_row - row % n_row, in.n_u - row);
            }
        }
        // The strips with the most samples first, so that the threads end together.
        std::iota(strips.begin(), strips.end(), std::size_t{0});
        std::sort(strips.begin(), strips.end(),
                  [&](std::size_t a, std::size_t b) { return samples_of[a].size() > samples_of[b].size(); });
        std::atomic<std::size_t> next{0};
        batches.run(n_threads, [&](Work& work) {
            for (std::size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n_strip;) {
                const auto& samples = samples_of[strips[i]];
                work.sample = samples.data();
                work.row_begin = static_cast<i64>(strips[i]) * n_row;
                work.row_end = std::min(work.row_begin + n_row, in.n_u);
                grid_samples(work, 0, static_cast<i64>(samples.size()), grid);
            }
        });
    }
}

template <typename Real, typename VisibilityReal>
void aw_projection_degrid(std::complex<VisibilityReal>* visibility, const std::complex<Real>* grid, const Inputs& in,
                          int processing_function_threads, astroviper::fast::Isa isa) {
    const Kernels kernels = kernels_of(isa);
    const auto degrid_samples = std::is_same_v<Real, float> ? kernels.degrid_single : kernels.degrid_double;
    const auto add_to_visibility = [&](const PlacedSample& placed) {
        Matrix data = load(placed.sample.data);
        if (placed.sample.adjoint && !in.round_beam) data = adjoint(data);
        data = multiply(multiply(placed.left, data), placed.right);
        if (placed.exchanged) data = adjoint(data);
        for (i64 c = 0; c < in.n_correlation; ++c)
            astroviper::scalar_add(visibility, placed.number * in.n_correlation + c,
                                   std::complex<VisibilityReal>(data[scalar_load(in.correlation_index, c)]));
    };
    Batches batches(in, processing_function_threads);
    while (batches.next([&](i64 number, PlacedSample& sample) { return place(in, number, nullptr, 0.0, sample); })) {
        const i64 n_sample = batches.n_sample(), n_share = (n_sample + kShare - 1) / kShare;
        std::atomic<i64> next{0};
        batches.run(astroviper::thread_count(processing_function_threads, n_share), [&](const Work& work) {
            for (i64 share; (share = next.fetch_add(1, std::memory_order_relaxed)) < n_share;) {
                const i64 begin = share * kShare, end = std::min(n_sample, begin + kShare);
                degrid_samples(work, begin, end, grid);
                for (i64 i = begin; i < end; ++i) add_to_visibility(*batches.samples[static_cast<std::size_t>(i)]);
            }
        });
    }
}

template void aw_projection_grid<float>(std::complex<float>*, double*, const astroviper::ComplexSamples&,
                                        const astroviper::RealSamples&, const Inputs&, int, astroviper::fast::Isa);
template void aw_projection_grid<double>(std::complex<double>*, double*, const astroviper::ComplexSamples&,
                                         const astroviper::RealSamples&, const Inputs&, int, astroviper::fast::Isa);
template void aw_projection_degrid<float, float>(std::complex<float>*, const std::complex<float>*, const Inputs&, int,
                                                 astroviper::fast::Isa);
template void aw_projection_degrid<double, float>(std::complex<float>*, const std::complex<double>*, const Inputs&,
                                                  int, astroviper::fast::Isa);
template void aw_projection_degrid<float, double>(std::complex<double>*, const std::complex<float>*, const Inputs&,
                                                  int, astroviper::fast::Isa);
template void aw_projection_degrid<double, double>(std::complex<double>*, const std::complex<double>*, const Inputs&,
                                                   int, astroviper::fast::Isa);

}  // namespace aw_fast
