#include "../include/aw_projection_grid.hpp"
#include "cos_sin_of_turns.hpp"
#include "parallel_for.hpp"
#include "scalar_buffer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

// The equations and the names of their terms are in the docstring of the Python module
// aw_projection_grid.

namespace aw_projection {

using astroviper::cos_sin_of_turns;
using astroviper::scalar_add;
using astroviper::scalar_load;
using Index = std::int64_t;

namespace {

constexpr double kSpeedOfLight = 299792458.0;

// Two cells of a sample have no node of the table in common, and two rows are far from each
// other in the memory. So the kernel asks early for what it reads next.
constexpr Index kCellsAhead = 3;
constexpr Index kCacheLine = 64;

using Vector = std::array<double, 2>;
template <typename Real>
using Matrix = std::array<std::complex<Real>, 4>;  // 2x2, row by row
constexpr std::array<Index, 4> kTransposed = {0, 2, 1, 3};

// The plain products: std::complex would also test every result for NaN.
template <typename Real>
inline std::complex<Real> multiply(std::complex<Real> a, std::complex<Real> b) {
    return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}
template <typename Real>
inline Matrix<Real> multiply(const Matrix<Real>& a, const Matrix<Real>& b) {
    return {multiply(a[0], b[0]) + multiply(a[1], b[2]), multiply(a[0], b[1]) + multiply(a[1], b[3]),
            multiply(a[2], b[0]) + multiply(a[3], b[2]), multiply(a[2], b[1]) + multiply(a[3], b[3])};
}
template <typename Real>
inline Matrix<Real> adjoint(const Matrix<Real>& a) {
    return {std::conj(a[0]), std::conj(a[2]), std::conj(a[1]), std::conj(a[3])};
}
template <typename Real>
inline Matrix<Real> converted(const Matrix<double>& a) {
    return {std::complex<Real>(a[0]), std::complex<Real>(a[1]), std::complex<Real>(a[2]), std::complex<Real>(a[3])};
}

inline double dot(const Vector& a, const Vector& b) {
    return a[0] * b[0] + a[1] * b[1];
}
inline Vector load_vector(const double* values, Index i) {
    return {scalar_load(values, 2 * i), scalar_load(values, 2 * i + 1)};
}

// receptor_rotation() of the Python module jones_beams.
inline Matrix<double> receptor_rotation(double angle, bool circular) {
    const double cosine = std::cos(angle), sine = std::sin(angle);
    if (circular) return {std::complex<double>(cosine, -sine), 0.0, 0.0, std::complex<double>(cosine, sine)};
    return {cosine, sine, -sine, cosine};
}

// The lower one of the two nodes around a position on an axis with n nodes. It is a node of
// the axis for any position, also for NaN.
inline Index lower_node(double position, Index n) {
    return static_cast<Index>(std::min(std::max(0.0, position), static_cast<double>(std::max<Index>(n - 2, 0))));
}

template <typename T>
inline void prefetch(const T* values, Index n) {
    const char* const begin = reinterpret_cast<const char*>(values);
    const char* const end = reinterpret_cast<const char*>(values + n);
    for (const char* line = begin; line < end; line += kCacheLine) __builtin_prefetch(line);
    __builtin_prefetch(end - 1);
}

// Calls function(cell, index, has_next) for the cells first..last of an axis whose index in
// the grid belongs to a thread. The cells -n..-1 and n..2n-1 are those at the other edge of a
// grid with n cells. has_next tells if the next cell of the thread is at index + n_threads.
template <typename Function>
void for_cells_of_thread(Index first, Index last, Index n, int thread, int n_threads, Function function) {
    for (const Index start : {-n, Index(0), n}) {
        const Index begin = std::max<Index>(first - start, 0), end = std::min(last - start, n - 1);
        const Index skip = ((thread - begin) % n_threads + n_threads) % n_threads;
        for (Index index = begin + skip; index <= end; index += n_threads)
            function(start + index, index, index + n_threads <= end);
    }
}

// A number that changes linearly with the offset (u, v) - uv_pointing of a cell.
struct Linear {
    double constant, per_u, per_v;
    double of_row(double offset_u) const { return constant + per_u * offset_u; }
};

// One sample, after its exchange if w < 0.
struct Sample {
    bool exchanged;
    std::array<Index, 2> first, last;  // cells along u and v. They go on beyond the edges of the grid
    Vector middle;                     // uv_pointing in cells, moved into the grid
    Linear nu_x, nu_y;                 // as the table has it, in wavelengths
    double support_squared;
    Linear w_fraction;                 // between the two nodes of w'
    Linear turns;
    double scale;
    // The table for w' < 0 is that of the exchanged models. Its values are at -nu, conjugate
    // and transposed.
    bool other_half;
    const float* table;                // real and imaginary parts, at the lower node of w'
    Index next_w, next_x, next_y;      // from a node to the next one, in numbers
    double per_step_x, per_step_y;
    Matrix<double> corrected1, corrected2, receptors1, receptors2;  // P and F of both antennas
};

// False for a sample that is left out: its baseline is not finite, it belongs to another w
// layer, or one of its antennas has no direction.
bool place_sample(const Inputs& in, Index i_time, Index i_baseline, Index i_frequency, Sample& s) {
    const double frequency = scalar_load(in.frequency, i_frequency);
    std::array<double, 3> uvw;
    for (int axis = 0; axis < 3; ++axis) {
        uvw[axis] =
            scalar_load(in.uvw, (i_time * in.n_baseline + i_baseline) * 3 + axis) * frequency / kSpeedOfLight;
        if (!std::isfinite(uvw[axis])) return false;
    }
    Index antenna1 = scalar_load(in.antenna1, i_baseline), antenna2 = scalar_load(in.antenna2, i_baseline);
    s.exchanged = uvw[2] < 0.0;
    if (s.exchanged) {
        for (double& value : uvw) value = -value;
        std::swap(antenna1, antenna2);
    }
    // From the role uvw to the axes of the tangent point.
    const Vector center = load_vector(in.phase_center_lm, i_time);
    const double n_center = std::sqrt(1.0 - dot(center, center));
    const double w = uvw[2] * n_center;
    if (std::floor(w / in.w_layer_width) != std::floor(in.w_layer / in.w_layer_width)) return false;

    const Index row1 = i_time * in.n_antenna + antenna1, row2 = i_time * in.n_antenna + antenna2;
    for (const Index row : {row1, row2})
        if (!std::isfinite(scalar_load(in.receptor_angle, row)) || !std::isfinite(scalar_load(in.corrected_angle, row)))
            return false;
    const Vector pointing1 = load_vector(in.pointing_lm, row1), pointing2 = load_vector(in.pointing_lm, row2);
    const Vector pointing = {0.5 * (pointing1[0] + pointing2[0]), 0.5 * (pointing1[1] + pointing2[1])};
    const double n_pointing = std::sqrt(1.0 - dot(pointing, pointing));
    std::array<double, 4> axes;  // 2x2, row by row
    for (Index i = 0; i < 4; ++i)
        axes[i] = 0.5 * (scalar_load(in.antenna_axes, 4 * row1 + i) + scalar_load(in.antenna_axes, 4 * row2 + i));
    // The mean of axes that are turned against each other is too short. The determinant of
    // the axes at one pointing is 1 / n.
    const double length = std::sqrt(std::abs(axes[0] * axes[3] - axes[1] * axes[2]) * n_pointing);
    for (double& value : axes) value /= length;
    const double delta_w = w - in.w_layer;
    const double w_rest = delta_w / n_pointing;
    Vector uv_pointing;
    for (int axis = 0; axis < 2; ++axis)
        uv_pointing[axis] = uvw[axis] + uvw[2] * center[axis] - w_rest * pointing[axis];

    // The table has w' >= 0. The other half is in the table of the exchanged models.
    s.other_half = in.w_term && w_rest < 0.0;
    Index model1 = scalar_load(in.beam_model_map, antenna1), model2 = scalar_load(in.beam_model_map, antenna2);
    if (s.other_half) std::swap(model1, model2);
    const Index table_time = in.n_table_time > 1 ? i_time : 0;
    const Index table_frequency = table_time * in.n_frequency_image + scalar_load(in.frequency_map, i_frequency);
    const Index i_table = scalar_load(in.table_index, (table_frequency * in.n_model + model1) * in.n_model + model2);
    // The beam is wider at lower frequencies.
    const double ratio = scalar_load(in.table_frequency, i_table) / frequency;
    const double per_step_w = in.w_term ? ratio * ratio / scalar_load(in.table_step, 3 * i_table + 2) : 0.0;
    const double w_position = std::abs(w_rest) * per_step_w;
    const Index w_node = lower_node(w_position, in.n_w);
    const Index next_w_node = std::min(w_node + 1, in.n_w - 1);
    const double support = std::max(scalar_load(in.table_support, i_table * in.n_w + w_node),
                                    scalar_load(in.table_support, i_table * in.n_w + next_w_node));

    // A circle in the table is an ellipse in the grid.
    const Vector cell_uv = load_vector(in.cell_uv, 0);
    const std::array<Index, 2> n_cells = {in.n_u, in.n_v};
    for (int axis = 0; axis < 2; ++axis) {
        const double n = static_cast<double>(n_cells[axis]);
        const double half_width =
            support / ratio * std::hypot(axes[axis], axes[2 + axis]) / std::abs(cell_uv[axis]);
        double middle = std::fmod(uv_pointing[axis] / cell_uv[axis] + static_cast<double>(n_cells[axis] / 2), n);
        if (middle < 0.0) middle += n;
        if (!std::isfinite(middle) || !std::isfinite(half_width)) return false;
        s.middle[axis] = middle;
        // Never more cells than the grid has: the buffers of a row have this size.
        s.first[axis] = static_cast<Index>(std::ceil(middle - std::min(half_width, n)));
        s.last[axis] = std::min(static_cast<Index>(std::floor(middle + std::min(half_width, n))),
                                s.first[axis] + n_cells[axis] - 1);
    }

    const double sign = s.other_half ? -1.0 : 1.0;
    const double inverse = sign * ratio / (axes[0] * axes[3] - axes[1] * axes[2]);
    s.nu_x = {0.0, axes[3] * inverse, -axes[2] * inverse};
    s.nu_y = {0.0, -axes[1] * inverse, axes[0] * inverse};
    s.support_squared = support * support;
    s.per_step_x = 1.0 / scalar_load(in.table_step, 3 * i_table);
    s.per_step_y = 1.0 / scalar_load(in.table_step, 3 * i_table + 1);
    // Over the cells w' changes a little: to first order in the same interval.
    s.w_fraction = {w_position - static_cast<double>(w_node), -sign * pointing[0] * per_step_w,
                    -sign * pointing[1] * per_step_w};
    const Vector image_center = load_vector(in.image_center_lm, 0);
    s.turns = {-dot(uv_pointing, image_center) + (uvw[0] * center[0] + uvw[1] * center[1]) +
                   uvw[2] * (1.0 - n_center) - w_rest + delta_w,
               pointing[0] - image_center[0], pointing[1] - image_center[1]};
    s.scale = std::abs(cell_uv[0] * cell_uv[1]) * ratio * ratio;

    const Index per_node = 2 * in.n_element, per_plane = in.n_x * in.n_y * per_node;
    s.table = reinterpret_cast<const float*>(in.table) + (i_table * in.n_w + w_node) * per_plane;
    s.next_w = (next_w_node - w_node) * per_plane;
    s.next_x = in.n_x > 1 ? in.n_y * per_node : 0;
    s.next_y = in.n_y > 1 ? per_node : 0;

    s.corrected1 = s.corrected2 = s.receptors1 = s.receptors2 = {1.0, 0.0, 0.0, 1.0};
    // XX and YY alone cannot be turned.
    if (in.circular_receptors || in.n_correlation == 4 || !in.round_beam) {
        s.corrected1 = receptor_rotation(scalar_load(in.corrected_angle, row1), in.circular_receptors);
        s.corrected2 = receptor_rotation(scalar_load(in.corrected_angle, row2), in.circular_receptors);
        s.receptors1 = receptor_rotation(scalar_load(in.receptor_angle, row1), in.circular_receptors);
        s.receptors2 = receptor_rotation(scalar_load(in.receptor_angle, row2), in.circular_receptors);
    }
    return true;
}

// The cells of a row of the grid that are in the support of a sample.
template <typename Real>
class Row {
    const Inputs& in_;
    // From the cell first[1] of the sample on.
    std::vector<double> offset_v_, cos_v_, sin_v_;
    std::vector<Index> column_;

public:
    Index n = 0;                        // number of the cells
    const Index* column = nullptr;      // their places along v in the grid
    std::vector<Index> x_node, y_node;  // lower nodes in the table
    std::vector<Real> x, y, w;          // fractions between the nodes
    std::vector<Real> cosine, sine;     // phase, times the scale of the sample

    explicit Row(const Inputs& in)
        : in_(in), offset_v_(in.n_v), cos_v_(in.n_v), sin_v_(in.n_v), column_(in.n_v), x_node(in.n_v), y_node(in.n_v),
          x(in.n_v), y(in.n_v), w(in.n_v), cosine(in.n_v), sine(in.n_v) {}

    // Before the first row of a sample: what depends on v alone.
    void start(const Sample& s) {
        const double cell = scalar_load(in_.cell_uv, 1);
        for_cells_of_thread(s.first[1], s.last[1], in_.n_v, 0, 1, [&](Index v, Index index, bool) {
            const Index i = v - s.first[1];
            column_[i] = index;
            offset_v_[i] = (static_cast<double>(v) - s.middle[1]) * cell;
            cos_sin_of_turns<true>(s.turns.per_v * offset_v_[i], cos_v_[i], sin_v_[i]);
        });
    }

    void find(const Sample& s, Index u) {
        const double offset_u = (static_cast<double>(u) - s.middle[0]) * scalar_load(in_.cell_uv, 0);
        const double x_of_row = s.nu_x.of_row(offset_u), y_of_row = s.nu_y.of_row(offset_u);
        const auto outside = [&](Index i) {
            const double nu_x = x_of_row + s.nu_x.per_v * offset_v_[i], nu_y = y_of_row + s.nu_y.per_v * offset_v_[i];
            return nu_x * nu_x + nu_y * nu_y > s.support_squared;
        };
        Index begin = 0, end = s.last[1] - s.first[1] + 1;
        while (begin < end && outside(begin)) ++begin;
        while (begin < end && outside(end - 1)) --end;
        column = column_.data() + begin;
        n = end - begin;

        double cos_u, sin_u;
        cos_sin_of_turns<true>(s.turns.of_row(offset_u), cos_u, sin_u);
        const double w_of_row = s.w_fraction.of_row(offset_u);
        const double *offset = offset_v_.data() + begin, *cos_v = cos_v_.data() + begin, *sin_v = sin_v_.data() + begin;
        for (Index i = 0; i < n; ++i) {
            cosine[i] = static_cast<Real>(s.scale * (cos_u * cos_v[i] - sin_u * sin_v[i]));
            sine[i] = static_cast<Real>(s.scale * (cos_u * sin_v[i] + sin_u * cos_v[i]));
            w[i] = static_cast<Real>(w_of_row + s.w_fraction.per_v * offset[i]);
        }
        const auto between_nodes = [](double position, Index n_node, Index& node, Real& fraction) {
            node = lower_node(position, n_node);
            fraction = static_cast<Real>(position - static_cast<double>(node));
        };
        for (Index i = 0; i < n; ++i) {
            const double nu_x = x_of_row + s.nu_x.per_v * offset[i], nu_y = y_of_row + s.nu_y.per_v * offset[i];
            if (in_.round_beam) {
                between_nodes(std::sqrt(nu_x * nu_x + nu_y * nu_y) * s.per_step_x, in_.n_x, x_node[i], x[i]);
            } else {
                between_nodes(nu_x * s.per_step_x + static_cast<double>(in_.n_x / 2), in_.n_x, x_node[i], x[i]);
                between_nodes(nu_y * s.per_step_y + static_cast<double>(in_.n_y / 2), in_.n_y, y_node[i], y[i]);
            }
        }
    }

    // Asks for the cells of the next row of the thread in all planes. `cells` is this row.
    void prefetch_next(const std::complex<Real>* cells, Index step) const {
        // A row that goes on at the other edge of the grid is rare.
        if (n == 0 || column[0] > column[n - 1]) return;
        for (Index p = 0; p < in_.n_polarization; ++p)
            prefetch(cells + (p * in_.n_u + step) * in_.n_v + column[0], n);
    }
};

// The table of a round beam in a cell: one number, without the phase.
template <typename Real>
inline std::complex<Real> round_kernel(const Sample& s, const Row<Real>& row, Index i) {
    const float* const lower = s.table + 2 * row.x_node[i];
    const Real x = row.x[i], w = row.w[i];
    const auto part = [&](Index k) {
        const auto along_x = [&](const float* node) {
            return (Real(1) - x) * static_cast<Real>(scalar_load(node, k)) +
                   x * static_cast<Real>(scalar_load(node + s.next_x, k));
        };
        return (Real(1) - w) * along_x(lower) + w * along_x(lower + s.next_w);
    };
    return {part(0), s.other_half ? -part(1) : part(1)};
}

// The table of Jones matrices for one sample. Element e of the table belongs to the
// correlations data[e] of the data and sky[e] of the sky.
template <typename Real>
class JonesTable {
    const Sample& s_;
    Index n_y_, n_number_;

    const float* lowest_node(const Row<Real>& row, Index i) const {
        return s_.table + (row.x_node[i] * n_y_ + row.y_node[i]) * n_number_;
    }

public:
    std::array<Index, 16> data{}, sky{};

    JonesTable(const Inputs& in, const Sample& s) : s_(s), n_y_(in.n_y), n_number_(2 * in.n_element) {
        if (in.round_beam) return;
        for (Index e = 0; e < in.n_element; ++e) {
            const Index element = scalar_load(in.mueller_element, e);
            data[e] = s.other_half ? kTransposed[element / 4] : element / 4;
            sky[e] = s.other_half ? kTransposed[element % 4] : element % 4;
        }
    }

    // Asks for the nodes of a later cell.
    void prefetch_nodes(const Row<Real>& row, Index i) const {
        if (i >= row.n) return;
        const float* const lowest = lowest_node(row, i);
        for (const Index next : {Index(0), s_.next_x, s_.next_w, s_.next_w + s_.next_x})
            prefetch(lowest + next, s_.next_y + n_number_);
    }

    // kernel[n_element]: the elements in a cell, without the phase.
    void look_up(const Row<Real>& row, Index i, std::complex<Real>* kernel) const {
        const Real x1 = row.x[i], y1 = row.y[i], w1 = row.w[i];
        const Real x0 = Real(1) - x1, y0 = Real(1) - y1, w0 = Real(1) - w1;
        const float *const n0 = lowest_node(row, i), *const n1 = n0 + s_.next_x;
        const float *const n2 = n0 + s_.next_w, *const n3 = n1 + s_.next_w;
        const Real a0 = w0 * x0 * y0, a1 = w0 * x1 * y0, a2 = w1 * x0 * y0, a3 = w1 * x1 * y0;
        const Real b0 = w0 * x0 * y1, b1 = w0 * x1 * y1, b2 = w1 * x0 * y1, b3 = w1 * x1 * y1;
        std::array<Real, 32> values;
        for (Index k = 0; k < n_number_; ++k) {
            const auto along_y = [&](const float* node, Real a, Real b) {
                return a * static_cast<Real>(scalar_load(node, k)) +
                       b * static_cast<Real>(scalar_load(node + s_.next_y, k));
            };
            values[k] = along_y(n0, a0, b0) + along_y(n1, a1, b1) + along_y(n2, a2, b2) + along_y(n3, a3, b3);
        }
        const Real sign = s_.other_half ? Real(-1) : Real(1);
        for (Index k = 0; k < n_number_; k += 2) kernel[k / 2] = {values[k], sign * values[k + 1]};
    }
};

// The first plane of the grid of a sample.
inline Index first_plane(const Inputs& in, Index i_time, Index i_frequency) {
    return (scalar_load(in.time_map, i_time) * in.n_frequency_image + scalar_load(in.frequency_map, i_frequency)) *
           in.n_polarization;
}

// Where the planes of the grid are in a 2x2 matrix.
std::array<Index, 4> correlations_of_planes(const Inputs& in) {
    std::array<Index, 4> correlation{};
    for (Index p = 0; p < in.n_polarization; ++p) correlation[p] = scalar_load(in.plane_correlation_index, p);
    return correlation;
}

// Adds a sample to the rows of the grid that belong to a thread. `planes` is the first plane
// of the sample.
template <typename Real>
void add_to_rows(const Inputs& in, const Sample& s, const Matrix<double>& data, int thread, int n_threads,
                 std::complex<Real>* planes, Row<Real>& row) {
    using Value = std::complex<Real>;
    const std::array<Index, 4> correlation = correlations_of_planes(in);
    const Matrix<double> left = adjoint(s.receptors1);
    const Matrix<Real> sample = converted<Real>(data), sky_left = converted<Real>(left),
                       sky_right = converted<Real>(s.receptors2);
    // A round beam is one number, so that the matrix of the sample is the same in all cells.
    const Matrix<Real> of_round_beam = converted<Real>(multiply(multiply(left, data), s.receptors2));
    const JonesTable<Real> table(in, s);
    const Index plane_size = in.n_u * in.n_v;
    row.start(s);
    for_cells_of_thread(s.first[0], s.last[0], in.n_u, thread, n_threads, [&](Index u, Index index, bool has_next) {
        row.find(s, u);
        Value* const cells = planes + index * in.n_v;
        if (has_next) row.prefetch_next(cells, n_threads);
        for (Index i = 0; i < row.n; ++i) {
            const Value phase(row.cosine[i], row.sine[i]);
            Matrix<Real> sky{};
            Value kernel_and_phase = phase;
            if (in.round_beam) {
                kernel_and_phase = multiply(round_kernel(s, row, i), phase);
                sky = of_round_beam;
            } else {
                table.prefetch_nodes(row, i + kCellsAhead);
                std::array<Value, 16> kernel;
                table.look_up(row, i, kernel.data());
                for (Index e = 0; e < in.n_element; ++e)
                    sky[table.sky[e]] += multiply(kernel[e], sample[table.data[e]]);
                sky = multiply(multiply(sky_left, sky), sky_right);
            }
            for (Index p = 0; p < in.n_polarization; ++p)
                scalar_add(cells + p * plane_size, row.column[i], multiply(sky[correlation[p]], kernel_and_phase));
        }
    });
}

// The adjoint: the sum over all cells of a sample, before the correction of the data.
template <typename Real>
Matrix<double> sum_over_cells(const Inputs& in, const Sample& s, const std::complex<Real>* planes, Row<Real>& row) {
    using Value = std::complex<Real>;
    const std::array<Index, 4> correlation = correlations_of_planes(in);
    const Matrix<Real> sky_left = converted<Real>(s.receptors1), sky_right = converted<Real>(adjoint(s.receptors2));
    const JonesTable<Real> table(in, s);
    const Index plane_size = in.n_u * in.n_v;
    Matrix<double> data{};
    row.start(s);
    for_cells_of_thread(s.first[0], s.last[0], in.n_u, 0, 1, [&](Index u, Index index, bool has_next) {
        row.find(s, u);
        const Value* const cells = planes + index * in.n_v;
        if (has_next) row.prefetch_next(cells, 1);
        for (Index i = 0; i < row.n; ++i) {
            const Value phase(row.cosine[i], row.sine[i]);
            Matrix<Real> sky{}, of_cell{};
            for (Index p = 0; p < in.n_polarization; ++p)
                sky[correlation[p]] = scalar_load(cells + p * plane_size, row.column[i]);
            Value kernel_and_phase = phase;
            if (in.round_beam) {
                kernel_and_phase = multiply(round_kernel(s, row, i), phase);
                of_cell = sky;
            } else {
                table.prefetch_nodes(row, i + kCellsAhead);
                std::array<Value, 16> kernel;
                table.look_up(row, i, kernel.data());
                sky = multiply(multiply(sky_left, sky), sky_right);
                for (Index e = 0; e < in.n_element; ++e)
                    of_cell[table.data[e]] += multiply(std::conj(kernel[e]), sky[table.sky[e]]);
            }
            for (int k = 0; k < 4; ++k)
                data[k] += std::complex<double>(multiply(std::conj(kernel_and_phase), of_cell[k]));
        }
    });
    // A round beam is one number, so that the sky can be turned after the sum.
    return in.round_beam ? multiply(multiply(s.receptors1, data), adjoint(s.receptors2)) : data;
}

}  // namespace

template <typename Real>
void aw_projection_grid(std::complex<Real>* grid, double* normalization, const astroviper::ComplexSamples& visibility,
                        const astroviper::RealSamples& weight, const Inputs& in, int processing_function_threads) {
    // The matrix of a sample, or false if the sample cannot be used.
    const auto read_sample = [&](Index i_time, Index i_baseline, Index i_frequency, Matrix<double>& data) {
        data = {};
        for (Index c = 0; c < in.n_correlation; ++c) {
            const double one_weight = weight(i_time, i_baseline, i_frequency, c);
            const std::complex<double> value = visibility(i_time, i_baseline, i_frequency, c);
            if (!std::isfinite(one_weight) || one_weight == 0.0 || !std::isfinite(value.real()) ||
                !std::isfinite(value.imag()))
                return false;
            data[scalar_load(in.correlation_index, c)] = value;
        }
        return true;
    };
    // Each thread adds all samples, in the same order, to its own rows of the grid. So the
    // sums do not depend on the number of threads.
    const int n_threads = astroviper::thread_count(processing_function_threads, in.n_u);
    astroviper::run_threads(n_threads, [&](int thread) {
        Row<Real> row(in);
        Matrix<double> data;
        Sample s;
        for (Index i_time = 0; i_time < in.n_time; ++i_time)
            for (Index i_baseline = 0; i_baseline < in.n_baseline; ++i_baseline)
                for (Index i_frequency = 0; i_frequency < in.n_frequency; ++i_frequency) {
                    if (!read_sample(i_time, i_baseline, i_frequency, data) ||
                        !place_sample(in, i_time, i_baseline, i_frequency, s))
                        continue;
                    const double sample_weight = weight(i_time, i_baseline, i_frequency, 0);
                    const Index plane = first_plane(in, i_time, i_frequency);
                    if (thread == 0)
                        for (Index p = 0; p < in.n_polarization; ++p)
                            scalar_add(normalization, plane + p, sample_weight);
                    if (s.exchanged) data = adjoint(data);
                    data = multiply(multiply(s.corrected1, data), adjoint(s.corrected2));
                    for (std::complex<double>& value : data) value *= sample_weight;
                    add_to_rows(in, s, data, thread, n_threads, grid + plane * in.n_u * in.n_v, row);
                }
    });
}

template <typename Real, typename VisibilityReal>
void aw_projection_degrid(std::complex<VisibilityReal>* visibility, const std::complex<Real>* grid, const Inputs& in,
                          int processing_function_threads) {
    // Each sample belongs to one thread. Neighbours go to different threads, because the
    // samples of a w layer are not spread evenly over the times.
    const Index n_row = in.n_time * in.n_baseline;
    const int n_threads = astroviper::thread_count(processing_function_threads, n_row);
    astroviper::run_threads(n_threads, [&](int thread) {
        Row<Real> row(in);
        Sample s;
        for (Index i_row = thread; i_row < n_row; i_row += n_threads)
            for (Index i_frequency = 0; i_frequency < in.n_frequency; ++i_frequency) {
                const Index i_time = i_row / in.n_baseline;
                if (!place_sample(in, i_time, i_row % in.n_baseline, i_frequency, s)) continue;
                Matrix<double> data =
                    sum_over_cells(in, s, grid + first_plane(in, i_time, i_frequency) * in.n_u * in.n_v, row);
                data = multiply(multiply(adjoint(s.corrected1), data), s.corrected2);
                if (s.exchanged) data = adjoint(data);
                for (Index c = 0; c < in.n_correlation; ++c)
                    scalar_add(visibility, (i_row * in.n_frequency + i_frequency) * in.n_correlation + c,
                               std::complex<VisibilityReal>(data[scalar_load(in.correlation_index, c)]));
            }
    });
}

template void aw_projection_grid<float>(std::complex<float>*, double*, const astroviper::ComplexSamples&,
                                        const astroviper::RealSamples&, const Inputs&, int);
template void aw_projection_grid<double>(std::complex<double>*, double*, const astroviper::ComplexSamples&,
                                         const astroviper::RealSamples&, const Inputs&, int);
template void aw_projection_degrid<float, float>(std::complex<float>*, const std::complex<float>*, const Inputs&, int);
template void aw_projection_degrid<double, float>(std::complex<float>*, const std::complex<double>*, const Inputs&,
                                                  int);
template void aw_projection_degrid<float, double>(std::complex<double>*, const std::complex<float>*, const Inputs&,
                                                  int);
template void aw_projection_degrid<double, double>(std::complex<double>*, const std::complex<double>*, const Inputs&,
                                                   int);

}  // namespace aw_projection
