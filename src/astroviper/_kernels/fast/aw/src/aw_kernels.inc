// The code of the fast gridder with beams that is built for each instruction set
// (aw_kernels.hpp). aw_generic.cpp and aw_avx2.cpp include it inside an anonymous namespace, after
// <cmath> and aw_kernels.hpp, so that all of it is internal to the unit and the AVX2 unit defines
// no weak symbol. This includes the reference's cos_sin_of_turns: the <cmath> of its header is
// already there.
//
// The places of the cells are calculated in double precision, and the table, the phases and the
// sums over a block of cells in the precision of the grid. The operations and their order do not
// depend on the size of a register, and no product is contracted with a sum, so every version gives
// the same bits.

#include "cos_sin_of_turns.hpp"

using aw_fast::i64;
using aw_fast::kCells;
using aw_fast::kElements;
using aw_fast::Sample;
using aw_fast::Work;

#include "eight_numbers.inc"

constexpr double kCount[kCells] = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0};

inline i64 smaller(i64 a, i64 b) {
    return b < a ? b : a;
}
inline i64 larger(i64 a, i64 b) {
    return a < b ? b : a;
}

// Arrays in the scratch memory of the thread. Each begins at a multiple of 64 bytes.
class Scratch {
    char* next_;

public:
    explicit Scratch(const Work& work) : next_(static_cast<char*>(work.scratch)) {}

    template <typename T>
    T* take(i64 n) {
        T* const array = reinterpret_cast<T*>(next_);
        next_ += (n * static_cast<i64>(sizeof(T)) + 63) / 64 * 64;
        return array;
    }
};

// --- The cells of a sample.

// The offsets of n cells of an axis from the place of a sample, from cell `first` on, and
// exp(2 pi i turns) there. Whole blocks are written.
template <typename Real>
inline void find_phases(i64 first, i64 n, double middle, double cell, double turns, double turns_per_offset,
                        double* offset, Real* cosine, Real* sine) {
    alignas(64) double at[kCells], c[kCells], s[kCells];
    const auto find_block = [&](i64 begin) {
#pragma GCC unroll 1
        for (i64 i = 0; i < kCells; ++i) {
            at[i] = (static_cast<double>(first + begin) + kCount[i] - middle) * cell;
            astroviper::cos_sin_of_turns<true>(turns + turns_per_offset * at[i], c[i], s[i]);
        }
    };
    if constexpr (sizeof(Real) == sizeof(double)) {
        // The angles of the reference: their rounding is larger than that of the sums.
        for (i64 begin = 0; begin < n; begin += kCells) {
            find_block(begin);
            Eight<double>::load(at).store(offset + begin);
            Eight<double>::load(c).store(cosine + begin);
            Eight<double>::load(s).store(sine + begin);
        }
    } else {
        // From one block to the next by a product.
        double step_cosine, step_sine;
        astroviper::cos_sin_of_turns<true>(turns_per_offset * cell * static_cast<double>(kCells), step_cosine,
                                           step_sine);
        find_block(0);
        const Eight<double> count = Eight<double>::load(kCount);
        Eight<double> cosines = Eight<double>::load(c), sines = Eight<double>::load(s);
        for (i64 begin = 0; begin < n; begin += kCells) {
            ((count + static_cast<double>(first + begin) - middle) * cell).store(offset + begin);
            converted<Real>(cosines).store(cosine + begin);
            converted<Real>(sines).store(sine + begin);
            const Eight<double> next = cosines * step_cosine - sines * step_sine;
            sines = sines * step_cosine + cosines * step_sine;
            cosines = next;
        }
    }
}

// The cells begin..end-1 in the support of the table, for n rows with the offsets offset_u. Whole
// blocks of rows are calculated.
inline void find_cells(const Work& work, const Sample& s, i64 n, const double* offset_u, int* begin, int* end) {
    const double x_v = s.nu_x[1], y_v = s.nu_y[1], first = static_cast<double>(s.first[1]);
    const double square = x_v * x_v + y_v * y_v, last_cell = static_cast<double>(s.size[1] - 1);
    const double per_nu = 1.0 / (square * work.cell[1]);  // cells
    for (i64 i = 0; i < n; i += kCells) {
        const Eight<double> offset = Eight<double>::load(offset_u + i);
        const Eight<double> x = offset * s.nu_x[0], y = offset * s.nu_y[0];
        // The test of the reference: 1 for a cell outside of the support.
        const auto outside = [&](const Eight<double>& cell) {
            const Eight<double> offset_v = (cell + first - s.middle[1]) * work.cell[1];
            const Eight<double> nu_x = x + offset_v * x_v, nu_y = y + offset_v * y_v;
            return is_larger(nu_x * nu_x + nu_y * nu_y, s.support_squared);
        };
        // The cells nearest to the two places where a row crosses the edge of the support, which are
        // known to a small part of a cell. Such a cell is the last one inside or the first one outside.
        const Eight<double> across = x * y_v - y * x_v;
        const Eight<double> half =
            square_root(larger(across * across * -1.0 + s.support_squared * square, 0.0)) *
            (per_nu < 0.0 ? -per_nu : per_nu);
        const Eight<double> middle = (x * x_v + y * y_v) * -per_nu + (s.middle[1] - first);
        const Eight<double> low = larger(rounded(middle - half), 0.0);
        const Eight<double> high = smaller(rounded(middle + half), last_cell);
        converted<int>(low + outside(low)).store(begin + i);
        converted<int>(high - outside(high) + 1.0).store(end + i);
    }
}

// The cells -n..-1 and n..2n-1 are those at the other edge of a grid with n cells.
inline i64 in_grid(i64 cell, i64 n) {
    return cell < 0 ? cell + n : cell >= n ? cell - n : cell;
}

// Calls function(column, i, n) for the parts of a row of n cells, from cell `first` of the grid on,
// that are together in the memory: the cells i..i+n-1 of the row are the columns column..column+n-1.
template <typename Function>
[[gnu::always_inline]] inline void for_parts_of_row(const Work& work, i64 first, i64 n, Function function) {
    const i64 column = in_grid(first, work.n_v), n_first = smaller(n, work.n_v - column);
    function(column, i64{0}, n_first);
    if (n_first < n) function(i64{0}, n_first, n - n_first);
}

// --- A round beam: one number for all elements of the matrix of a sample.

// Where n cells of a row are in the table: the number of the lower node, and the fractions between
// the nodes.
template <typename Real>
inline void find_nodes(const Work& work, const Sample& s, double offset_u, i64 n, const double* offset_v, int* place,
                       Real* x_fraction, Real* w_fraction) {
    const double x_of_row = s.x[0] * offset_u, y_of_row = s.y[0] * offset_u, w_of_row = s.w[0] + s.w[1] * offset_u;
    const double last = static_cast<double>(work.n_x - 2);
    for (i64 i = 0; i < n; i += kCells) {
        const Eight<double> offset = Eight<double>::load(offset_v + i);
        const Eight<double> x = offset * s.x[1] + x_of_row, y = offset * s.y[1] + y_of_row;
        const Eight<double> position = square_root(x * x + y * y);
        const Eight<int> node = converted<int>(smaller(position, last));
        (node + node).store(place + i);
        converted<Real>(position - converted<double>(node)).store(x_fraction + i);
        converted<Real>(offset * s.w[2] + w_of_row).store(w_fraction + i);
    }
}

// The table times the phase for a block of cells: real and imaginary parts.
template <typename Real>
[[gnu::always_inline]] inline void round_beam_block(const Sample& s, const int* place, const Real* x_fraction,
                                                    const Real* w_fraction, Real cos_u, Real sin_u, const Real* cos_v,
                                                    const Real* sin_v, Eight<Real>& re, Eight<Real>& im) {
    Eight<float> lower[4], upper[4];  // real and imaginary parts at two nodes, for both nodes of w'
    load_four(s.table, place, lower);
    load_four(s.table + s.next_w, place, upper);
    const Eight<Real> x = Eight<Real>::load(x_fraction), w = Eight<Real>::load(w_fraction);
    const auto look_up = [&](int part) {
        const Eight<Real> lower0 = converted<Real>(lower[part]), lower1 = converted<Real>(lower[part + 2]);
        const Eight<Real> upper0 = converted<Real>(upper[part]), upper1 = converted<Real>(upper[part + 2]);
        const Eight<Real> at_lower = lower0 + x * (lower1 - lower0), at_upper = upper0 + x * (upper1 - upper0);
        return at_lower + w * (at_upper - at_lower);
    };
    const Eight<Real> table_re = look_up(0), table_im = look_up(1);
    const Eight<Real> cosines = Eight<Real>::load(cos_v), sines = Eight<Real>::load(sin_v);
    const Eight<Real> cosine = cosines * cos_u - sines * sin_u, sine = sines * cos_u + cosines * sin_u;
    re = table_re * cosine - table_im * sine;
    im = (table_re * sine + table_im * cosine) * (s.adjoint ? Real(-1) : Real(1));
}

// Calls function(row, first, n, kernel) for the rows of a sample: n cells of a row of the grid, from
// cell `first` on, with the table times the phase in kernel[2 n]. It is calculated in passes over
// the row, because one pass over so many operations would wait for its own results.
template <typename Real, typename Function>
[[gnu::always_inline]] inline void for_rows_of_round_beam(const Work& work, const Sample& s, Function function) {
    const i64 n_column = work.n_column;
    Scratch scratch(work);
    double *const offset_u = scratch.take<double>(n_column), *const offset_v = scratch.take<double>(n_column);
    Real *const cos_u = scratch.take<Real>(n_column), *const sin_u = scratch.take<Real>(n_column);
    Real *const cos_v = scratch.take<Real>(n_column), *const sin_v = scratch.take<Real>(n_column);
    int *const begin = scratch.take<int>(n_column), *const end = scratch.take<int>(n_column);
    int* const place = scratch.take<int>(n_column);
    Real *const x_fraction = scratch.take<Real>(n_column), *const w_fraction = scratch.take<Real>(n_column);
    Real* const kernel = scratch.take<Real>(2 * n_column);

    // Up to a block beyond the last cell, because the blocks begin at any cell.
    find_phases(s.first[0], s.size[0] + kCells - 1, s.middle[0], work.cell[0], s.turns[0], s.turns[1], offset_u, cos_u,
                sin_u);
    find_phases(s.first[1], s.size[1] + kCells - 1, s.middle[1], work.cell[1], 0.0, s.turns[2], offset_v, cos_v,
                sin_v);
    for (i64 start = -work.n_u; start <= work.n_u; start += work.n_u) {
        const i64 first_row = larger(start + work.row_begin - s.first[0], 0);
        const i64 end_row = smaller(start + work.row_end - s.first[0], s.size[0]);
        if (first_row >= end_row) continue;
        find_cells(work, s, end_row - first_row, offset_u + first_row, begin, end);
        for (i64 row = first_row; row < end_row; ++row) {
            const i64 first = begin[row - first_row], n = end[row - first_row] - first;
            if (n <= 0) continue;
            find_nodes(work, s, offset_u[row], n, offset_v + first, place, x_fraction, w_fraction);
            for (i64 i = 0; i < n; i += kCells) {
                Eight<Real> re, im, low, high;
                round_beam_block(s, place + i, x_fraction + i, w_fraction + i, cos_u[row], sin_u[row],
                                 cos_v + first + i, sin_v + first + i, re, im);
                interleave(re, im, low, high);
                low.store(kernel + 2 * i);
                high.store(kernel + 2 * i + kCells);
            }
            function(s.first[0] + row - start, s.first[1] + first, n, kernel);
        }
    }
}

template <typename Real>
void grid_round_beam(const Work& work, const Sample& s, void* grid) {
    using Number = typename Anywhere<Real>::Number;
    const i64 plane_size = work.n_u * work.n_v;
    for_rows_of_round_beam<Real>(work, s, [&](i64 row, i64 first, i64 n, const Real* kernel) {
        for (i64 p = 0; p < work.n_polarization; ++p) {
            Number* const cells = static_cast<Number*>(grid) + 2 * ((s.plane + p) * plane_size + row * work.n_v);
            const Real re = static_cast<Real>(s.data[2 * work.plane_correlation[p]]);
            const Real im = static_cast<Real>(s.data[2 * work.plane_correlation[p] + 1]);
            const Real signed_im[kCells] = {-im, im, -im, im, -im, im, -im, im};
            const Eight<Real> crossed = Eight<Real>::load(signed_im);
            for_parts_of_row(work, first, n, [&](i64 column, i64 begin, i64 n_part) {
                Number* const out = cells + 2 * column;
                const Real* const k = kernel + 2 * begin;
                i64 i = 0;
                for (; i + kCells <= 2 * n_part; i += kCells) {
                    const Eight<Real> values = Eight<Real>::load(k + i);
                    (Eight<Real>::load(out + i) + (values * re + exchanged_parts(values) * crossed)).store(out + i);
                }
                for (; i < 2 * n_part; i += 2) {
                    out[i] += k[i] * re - k[i + 1] * im;
                    out[i + 1] += k[i + 1] * re + k[i] * im;
                }
            });
        }
    });
}

template <typename Real>
void degrid_round_beam(const Work& work, Sample& s, const void* grid) {
    using Number = typename Anywhere<Real>::Number;
    const i64 plane_size = work.n_u * work.n_v;
    for_rows_of_round_beam<Real>(work, s, [&](i64 row, i64 first, i64 n, const Real* kernel) {
        for (i64 p = 0; p < work.n_polarization; ++p) {
            const Number* const cells =
                static_cast<const Number*>(grid) + 2 * ((s.plane + p) * plane_size + row * work.n_v);
            double* const sum = s.data + 2 * work.plane_correlation[p];
            for_parts_of_row(work, first, n, [&](i64 column, i64 begin, i64 n_part) {
                const Number* const in = cells + 2 * column;
                const Real* const k = kernel + 2 * begin;
                Eight<Real> straight = {}, crossed = {};
                i64 i = 0;
                for (; i + kCells <= 2 * n_part; i += kCells) {
                    const Eight<Real> values = Eight<Real>::load(in + i), factors = Eight<Real>::load(k + i);
                    straight = straight + values * factors;
                    crossed = crossed + values * exchanged_parts(factors);
                }
                alignas(64) Real of_straight[kCells], of_crossed[kCells];
                straight.store(of_straight);
                crossed.store(of_crossed);
                for (i64 lane = 0; i < 2 * n_part; i += 2, lane += 2) {
                    of_straight[lane] += in[i] * k[i];
                    of_straight[lane + 1] += in[i + 1] * k[i + 1];
                    of_crossed[lane] += in[i] * k[i + 1];
                    of_crossed[lane + 1] += in[i + 1] * k[i];
                }
                for (i64 lane = 0; lane < kCells; lane += 2) {
                    sum[0] += static_cast<double>(of_straight[lane]) + static_cast<double>(of_straight[lane + 1]);
                    sum[1] += static_cast<double>(of_crossed[lane + 1]) - static_cast<double>(of_crossed[lane]);
                }
            });
        }
    });
}

// --- A table of Jones matrices: 4 x 4 elements, from the matrix of the sky to that of the data.
//
// Neighbours in the grid are several nodes of the table apart, and a cell reads 1 kB of it. So the
// samples with the same nodes of w' are calculated together, one block of cells after the other:
// the same block of all these samples is in a small part of the table, which stays in the cache.

// The numbers of a sample in the precision of the grid.
template <typename Real>
struct Factors {
    Real data[8];
    // To turn a matrix. Circular receptors: the real parts of the four factors, each twice, and
    // their imaginary parts, first with the sign -1. Linear receptors: the elements that the matrix
    // from the left and that from the right multiply with an element, and with the one in the other
    // row or column.
    Real receptors[4][8];
    Real conjugate[8];  // 1, -1, 1, ... for an adjoint sample, else 1
    i64 element[4];     // of the matrix of a cell, for each plane

    void set(const Work& work, const Sample& s) {
        constexpr i64 kTransposed[4] = {0, 2, 1, 3};
        for (int i = 0; i < 8; ++i) {
            const int row = i / 4, column = i / 2 % 2, imaginary = i % 2;
            data[i] = static_cast<Real>(s.data[i]);
            conjugate[i] = s.adjoint && imaginary ? Real(-1) : Real(1);
            const double* const r = s.receptors;
            const double circular[4] = {r[i - imaginary], imaginary ? r[i] : -r[i + 1], 0.0, 0.0};
            const double linear[4] = {r[3 * row], r[1 + row], r[4 + 3 * column], r[6 - column]};
            for (int k = 0; k < 4; ++k)
                receptors[k][i] = static_cast<Real>(work.circular_receptors ? circular[k] : linear[k]);
        }
        for (i64 p = 0; p < work.n_polarization; ++p)
            element[p] = s.adjoint ? kTransposed[work.plane_correlation[p]] : work.plane_correlation[p];
    }
};

// A matrix of the sky as one of the receptors, or back.
template <bool kCircular, typename Real>
[[gnu::always_inline]] inline Eight<Real> turned(const Eight<Real>& matrix, const Factors<Real>& factors) {
    const auto factor = [&](int k) { return Eight<Real>::load(factors.receptors[k]); };
    if constexpr (kCircular) return matrix * factor(0) + exchanged_parts(matrix) * factor(1);
    const Eight<Real> from_left = matrix * factor(0) + exchanged_rows(matrix) * factor(1);
    return from_left * factor(2) + exchanged_columns(from_left) * factor(3);
}

// A row of a sample with cells in the support.
template <typename Real>
struct Row {
    const Sample* sample;
    const Factors<Real>* factors;
    double* sums;               // of the degridder: [4 elements, real and imaginary part, 8]
    const Real *cos_v, *sin_v;  // the phases of the columns
    double offset_u;
    Real cos_u, sin_u;
    i64 index;       // in the grid
    int begin, end;  // the cells in the support
};

// The cells j..j+7 of a row: where they are in the table, and their phases.
template <typename Real>
struct Block {
    int place[kCells];       // of the lowest node, in numbers
    Real weight[8][kCells];  // of the nodes around a cell, along w', x and y
    Real cosine[kCells], sine[kCells];

    [[gnu::always_inline]] Block(const Work& work, const Row<Real>& row, i64 j) {
        const Sample& s = *row.sample;
        const Eight<double> count = Eight<double>::load(kCount);
        const Eight<double> offset = (count + static_cast<double>(s.first[1] + j) - s.middle[1]) * work.cell[1];
        const auto find_node = [&](const double (&per_offset)[2], i64 n, Eight<Real>& fraction) {
            const Eight<double> position =
                offset * per_offset[1] + (per_offset[0] * row.offset_u + static_cast<double>(n / 2));
            const Eight<int> node = converted<int>(smaller(larger(position, 0.0), static_cast<double>(n - 2)));
            fraction = converted<Real>(position - converted<double>(node));
            return node;
        };
        Eight<Real> x1, y1;
        const Eight<int> x_node = find_node(s.x, work.n_x, x1), y_node = find_node(s.y, work.n_y, y1);
        ((x_node * static_cast<int>(work.n_y) + y_node) * static_cast<int>(2 * work.n_element)).store(place);
        const Eight<Real> w1 = converted<Real>(offset * s.w[2] + (s.w[0] + s.w[1] * row.offset_u));
        const auto lower = [](const Eight<Real>& fraction) { return fraction * Real(-1) + Real(1); };
        const Eight<Real> x0 = lower(x1), y0 = lower(y1), w0 = lower(w1);
        const Eight<Real> of_w_and_x[4] = {w0 * x0, w0 * x1, w1 * x0, w1 * x1};
#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            (of_w_and_x[k] * y0).store(weight[2 * k]);
            (of_w_and_x[k] * y1).store(weight[2 * k + 1]);
        }
        const Eight<Real> cosines = Eight<Real>::load(row.cos_v + j), sines = Eight<Real>::load(row.sin_v + j);
        (cosines * row.cos_u - sines * row.sin_u).store(cosine);
        (sines * row.cos_u + cosines * row.sin_u).store(sine);
    }

    // The table in cell i: for each element of the data, the four elements of the sky.
    [[gnu::always_inline]] void look_up(const Work& work, const Sample& s, i64 i, Eight<Real> (&elements)[4]) const {
        using Number = Anywhere<float>::Number;
        const i64 per_node = 2 * work.n_element, next_x = work.n_y * per_node;
        const Number* const lowest = s.table + place[i];
        const Number* const node[4] = {lowest, lowest + next_x, lowest + s.next_w, lowest + s.next_w + next_x};
        if (work.n_element == kElements) {
#pragma GCC unroll 4
            for (int k = 0; k < 4; ++k) {
                const auto along_y = [&](int n) {
                    const Eight<float> y0 = Eight<float>::load(node[n] + 8 * k);
                    const Eight<float> y1 = Eight<float>::load(node[n] + 2 * kElements + 8 * k);
                    return converted<Real>(y0) * weight[2 * n][i] + converted<Real>(y1) * weight[2 * n + 1][i];
                };
                elements[k] = (along_y(0) + along_y(1)) + (along_y(2) + along_y(3));
            }
            return;
        }
        Real all[2 * kElements] = {};
        for (i64 e = 0; e < work.n_element; ++e)
            for (i64 k = 0; k < 2; ++k) {
                const auto along_y = [&](int n) {
                    return static_cast<Real>(node[n][2 * e + k]) * weight[2 * n][i] +
                           static_cast<Real>(node[n][per_node + 2 * e + k]) * weight[2 * n + 1][i];
                };
                all[2 * work.element[e] + k] = (along_y(0) + along_y(1)) + (along_y(2) + along_y(3));
            }
        for (int k = 0; k < 4; ++k) elements[k] = Eight<Real>::load(all + 8 * k);
    }
};

// Calls function(plane, column, i, n) for the planes and the cells of a block, which are together in
// the memory: the cells i..i+n-1 of the block are the columns column..column+n-1. A block that is
// inside of the grid comes as a whole, also with cells outside of the support.
template <typename Real, typename Function>
[[gnu::always_inline]] inline void for_cells_of_block(const Work& work, const Row<Real>& row, i64 j, i64 begin,
                                                      i64 end, Function function) {
    const i64 first = in_grid(row.sample->first[1] + j, work.n_v);
    for (i64 p = 0; p < work.n_polarization; ++p) {
        if (first + kCells <= work.n_v)
            function(p, first, i64{0}, kCells);
        else
            for_parts_of_row(work, row.sample->first[1] + j + begin, end - begin,
                             [&](i64 column, i64 i, i64 n) { function(p, column, begin + i, n); });
    }
}

template <bool kCircular, typename Real>
[[gnu::always_inline]] inline void grid_block(const Work& work, const Row<Real>& row, i64 j, void* grid) {
    using Number = typename Anywhere<Real>::Number;
    const Sample& s = *row.sample;
    const Factors<Real>& factors = *row.factors;
    const Block<Real> block(work, row, j);
    const i64 begin = larger(row.begin - j, 0), end = smaller(row.end - j, kCells);
    constexpr Real kTimesI[8] = {-1, 1, -1, 1, -1, 1, -1, 1};
    const Eight<Real> times_i = Eight<Real>::load(kTimesI), conjugate = Eight<Real>::load(factors.conjugate);
    Eight<Real> of_cell[kCells] = {};
    for (i64 i = begin; i < end; ++i) {
        Eight<Real> k[4];
        block.look_up(work, s, i, k);
        // The sum over the elements of the data, for their real and their imaginary parts.
        const Real* const d = factors.data;
        const Eight<Real> of_re = (k[0] * d[0] + k[1] * d[2]) + (k[2] * d[4] + k[3] * d[6]);
        const Eight<Real> of_im = (k[0] * d[1] + k[1] * d[3]) + (k[2] * d[5] + k[3] * d[7]);
        const Eight<Real> sky = turned<kCircular>(of_re + exchanged_parts(of_im) * times_i, factors);
        of_cell[i] = (sky * block.cosine[i] + exchanged_parts(sky) * times_i * block.sine[i]) * conjugate;
    }
    Real of_element[4][2 * kCells];
#pragma GCC unroll 2
    for (int half = 0; half < 2; ++half) {
        const Eight<Real> cells[4] = {of_cell[4 * half], of_cell[4 * half + 1], of_cell[4 * half + 2],
                                      of_cell[4 * half + 3]};
        Eight<Real> elements[4];
        transpose(cells, elements);
#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) elements[k].store(of_element[k] + kCells * half);
    }
    for_cells_of_block(work, row, j, begin, end, [&](i64 p, i64 column, i64 i, i64 n) {
        Number* const out =
            static_cast<Number*>(grid) + 2 * (((s.plane + p) * work.n_u + row.index) * work.n_v + column);
        const Real* const in = of_element[factors.element[p]] + 2 * i;
        if (n == kCells) {
            (Eight<Real>::load(out) + Eight<Real>::load(in)).store(out);
            (Eight<Real>::load(out + kCells) + Eight<Real>::load(in + kCells)).store(out + kCells);
        } else {
            for (i64 k = 0; k < 2 * n; ++k) out[k] += in[k];
        }
    });
}

template <bool kCircular, typename Real>
[[gnu::always_inline]] inline void degrid_block(const Work& work, const Row<Real>& row, i64 j, const void* grid) {
    using Number = typename Anywhere<Real>::Number;
    const Sample& s = *row.sample;
    const Factors<Real>& factors = *row.factors;
    const Block<Real> block(work, row, j);
    const i64 begin = larger(row.begin - j, 0), end = smaller(row.end - j, kCells);
    Real of_element[4][2 * kCells] = {};
    for_cells_of_block(work, row, j, begin, end, [&](i64 p, i64 column, i64 i, i64 n) {
        const Number* const in =
            static_cast<const Number*>(grid) + 2 * (((s.plane + p) * work.n_u + row.index) * work.n_v + column);
        Real* const out = of_element[factors.element[p]] + 2 * i;
        if (n == kCells) {
            Eight<Real>::load(in).store(out);
            Eight<Real>::load(in + kCells).store(out + kCells);
        } else {
            for (i64 k = 0; k < 2 * n; ++k) out[k] = in[k];
        }
    });
    Eight<Real> of_cell[kCells];
#pragma GCC unroll 2
    for (int half = 0; half < 2; ++half) {
        Eight<Real> elements[4], cells[4];
#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) elements[k] = Eight<Real>::load(of_element[k] + kCells * half);
        transpose(elements, cells);
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) of_cell[4 * half + i] = cells[i];
    }
    constexpr Real kDividedByI[8] = {1, -1, 1, -1, 1, -1, 1, -1};
    const Eight<Real> divided_by_i = Eight<Real>::load(kDividedByI), conjugate = Eight<Real>::load(factors.conjugate);
    // The products of the conjugate table: what adds to the real and to the imaginary parts.
    Eight<Real> re[4] = {}, im[4] = {};
    for (i64 i = begin; i < end; ++i) {
        Eight<Real> k[4];
        block.look_up(work, s, i, k);
        const Eight<Real> sky = turned<kCircular>(of_cell[i] * conjugate, factors);
        const Eight<Real> value = sky * block.cosine[i] + exchanged_parts(sky) * divided_by_i * block.sine[i];
        const Eight<Real> value_by_i = exchanged_parts(value) * divided_by_i;
#pragma GCC unroll 4
        for (int e = 0; e < 4; ++e) {
            re[e] = re[e] + k[e] * value;
            im[e] = im[e] + k[e] * value_by_i;
        }
    }
#pragma GCC unroll 4
    for (int e = 0; e < 4; ++e) {
        double* const sums = row.sums + 16 * e;
        (Eight<double>::load(sums) + converted<double>(re[e])).store(sums);
        (Eight<double>::load(sums + 8) + converted<double>(im[e])).store(sums + 8);
    }
}

constexpr i64 kSums = 64;  // of a sample

static_assert(sizeof(Factors<double>) + sizeof(Row<double>) + kSums * sizeof(double) <= aw_fast::kScratchPerSample);

// Calls function(row, j) for the blocks of cells j..j+7 of the samples begin..end-1, a group that is
// calculated together. The scratch memory begins with the sums of the group.
template <typename Real, typename Function>
[[gnu::always_inline]] inline void for_blocks_of_group(const Work& work, i64 begin, i64 end, Function function) {
    const i64 n_column = work.n_column, n_sample = end - begin, n = n_sample * n_column;
    Scratch scratch(work);
    double* const sums = scratch.take<double>(kSums * n_sample);
    Factors<Real>* const factors = scratch.take<Factors<Real>>(n_sample);
    Row<Real>* const rows = scratch.take<Row<Real>>(n_sample);
    double *const offset_u = scratch.take<double>(n), *const offset_v = scratch.take<double>(n_column);
    Real *const cos_u = scratch.take<Real>(n), *const sin_u = scratch.take<Real>(n);
    Real *const cos_v = scratch.take<Real>(n), *const sin_v = scratch.take<Real>(n);
    int *const first_cell = scratch.take<int>(n), *const end_cell = scratch.take<int>(n);

    i64 n_row = 0, n_cell = 0;
    for (i64 g = 0; g < n_sample; ++g) {
        const Sample& s = *work.sample[begin + g];
        const i64 at = g * n_column;
        find_phases(s.first[0], s.size[0], s.middle[0], work.cell[0], s.turns[0], s.turns[1], offset_u + at, cos_u + at,
                    sin_u + at);
        find_phases(s.first[1], s.size[1], s.middle[1], work.cell[1], 0.0, s.turns[2], offset_v, cos_v + at,
                    sin_v + at);
        find_cells(work, s, s.size[0], offset_u + at, first_cell + at, end_cell + at);
        factors[g].set(work, s);
        for (i64 k = 0; k < kSums; ++k) sums[kSums * g + k] = 0.0;
        n_row = larger(n_row, s.size[0]);
        n_cell = larger(n_cell, s.size[1]);
    }
    for (i64 i = 0; i < n_row; ++i) {
        i64 n_in_grid = 0;
        for (i64 g = 0; g < n_sample; ++g) {
            const Sample& s = *work.sample[begin + g];
            const i64 at = g * n_column, index = in_grid(s.first[0] + i, work.n_u);
            if (i >= s.size[0] || end_cell[at + i] <= first_cell[at + i] || index < work.row_begin ||
                index >= work.row_end)
                continue;
            rows[n_in_grid++] = {&s,        factors + g,      sums + kSums * g, cos_v + at, sin_v + at,
                                 offset_u[at + i], cos_u[at + i], sin_u[at + i], index,
                                 first_cell[at + i], end_cell[at + i]};
        }
        for (i64 j = 0; j < n_cell; j += kCells)
            for (i64 row = 0; row < n_in_grid; ++row)
                if (j < rows[row].end && j + kCells > rows[row].begin) function(rows[row], j);
    }
}

template <bool kCircular, typename Real>
void grid_group(const Work& work, i64 begin, i64 end, void* grid) {
    for_blocks_of_group<Real>(
        work, begin, end, [&](const Row<Real>& row, i64 j) { grid_block<kCircular>(work, row, j, grid); });
}

template <bool kCircular, typename Real>
void degrid_group(const Work& work, i64 begin, i64 end, const void* grid) {
    for_blocks_of_group<Real>(
        work, begin, end, [&](const Row<Real>& row, i64 j) { degrid_block<kCircular>(work, row, j, grid); });
    const double* sums = static_cast<const double*>(work.scratch);
    for (i64 i = begin; i < end; ++i)
        for (int k = 0; k < 8; ++k)
            for (int lane = 0; lane < 8; ++lane) work.sample[i]->data[k] += *sums++;
}

// Calls function(begin, end) for the groups of samples.
template <typename Function>
inline void for_groups(const Work& work, i64 begin, i64 end, Function function) {
    while (begin < end) {
        i64 next = begin + 1;
        while (next < end && work.sample[next]->group == work.sample[begin]->group) ++next;
        function(begin, next);
        begin = next;
    }
}

// --- What aw_kernels.hpp declares.

template <typename Real>
void grid_samples(const Work& work, i64 begin, i64 end, void* grid) {
    if (work.n_element == 0) {
        for (i64 i = begin; i < end; ++i) grid_round_beam<Real>(work, *work.sample[i], grid);
        return;
    }
    const auto grid_one_group = work.circular_receptors ? grid_group<true, Real> : grid_group<false, Real>;
    for_groups(work, begin, end, [&](i64 first, i64 next) { grid_one_group(work, first, next, grid); });
}

template <typename Real>
void degrid_samples(const Work& work, i64 begin, i64 end, const void* grid) {
    if (work.n_element == 0) {
        for (i64 i = begin; i < end; ++i) degrid_round_beam<Real>(work, *work.sample[i], grid);
        return;
    }
    const auto degrid_one_group = work.circular_receptors ? degrid_group<true, Real> : degrid_group<false, Real>;
    for_groups(work, begin, end, [&](i64 first, i64 next) { degrid_one_group(work, first, next, grid); });
}
