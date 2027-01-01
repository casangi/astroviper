// aw_image=gpu and w_image=gpu: images and visibilities through uv grids with layers in w. CuPy raw kernels for
// astroviper._kernels.gpu.aw_image and w_image, whose common module _layers has the same names for the arrays and the
// structs. The names of what belongs to one of the two gridders end with _aw or _w.
//
// One plane with the uv grid or the image of one layer is on the device at a time. An image takes these launches:
//   place       what the cells of a sample have in common;
//   list_tiles  the tiles of the uv grid with cells of each sample: pairs of a tile and a sample, then sorted;
//   begin_tiles where the pairs of each tile begin;
//   grid        for each cell the sum over the samples of its tile, in the order of the data;
//   add_layer   the FFT of the grid times the factor of the pixels, added to the image;
// and a prediction these:
//   set_layer   the image times the factor of the pixels, before the FFT;
//   place;
//   degrid      for each sample the sum over its cells.
//
// The planes have the order of the FFT: the cell of u = v = 0 and the pixel in the middle of the image come first, so
// that there are no shifts and no signs.
//
// The sums over samples and over cells are in double precision and always in the same order, so that every run gives
// the same bits. The compiler neither contracts nor reorders operations (_runtime.OPTIONS): the fused ones are written
// out.

typedef long long i64;
typedef unsigned long long u64;

constexpr double kSpeedOfLight = 299792458.0;
constexpr int kTile = 16;            // cells of a tile along u and along v (TILE of gpu/_layers.py)
constexpr int kPlanes = 8;           // the most planes of a launch of degrid_aw() (_PLANES of gpu/aw_image.py)
constexpr int kDegridThreads = 128;  // of a block of degrid_aw() (_DEGRID_THREADS of gpu/aw_image.py)
constexpr int kElements = 16;        // the most elements of a Mueller matrix
constexpr int kSupport = 15;         // the most cells of a gridding kernel along an axis (_SUPPORT of gpu/w_image.py)

// ----------------------------------------------------------------------------------------------- numbers
template <typename Real>
struct Types;
template <>
struct Types<float> {
    typedef float2 Complex;
    typedef unsigned int Turns;  // a phase: 2^32 is a turn
};
template <>
struct Types<double> {
    typedef double2 Complex;
    typedef u64 Turns;  // 2^64 is a turn
};
template <typename Real>
using Complex = typename Types<Real>::Complex;
template <typename Real>
using Turns = typename Types<Real>::Turns;

__device__ __forceinline__ float2 complex(float re, float im) { return make_float2(re, im); }
__device__ __forceinline__ double2 complex(double re, double im) { return make_double2(re, im); }

template <typename C>
__device__ __forceinline__ C conjugate(C a) {
    return complex(a.x, -a.y);
}
template <typename C>
__device__ __forceinline__ C multiply(C a, C b) {
    return complex(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}
// sum + a b
template <typename C>
__device__ __forceinline__ C add_product(C sum, C a, C b) {
    return complex(fma(a.x, b.x, fma(-a.y, b.y, sum.x)), fma(a.x, b.y, fma(a.y, b.x, sum.y)));
}
template <typename C, typename R>
__device__ __forceinline__ C scaled(C a, R factor) {
    return complex(a.x * factor, a.y * factor);
}

__device__ __forceinline__ void to_turns(double turns, unsigned int& result) {
    result = (unsigned int)(i64)rint((turns - floor(turns)) * 0x1p32);
}
__device__ __forceinline__ void to_turns(double turns, u64& result) {
    result = (u64)((turns - floor(turns)) * 0x1p64);
}
// exp(2 pi i turns)
__device__ __forceinline__ float2 cis(unsigned int turns) {
    float2 z;
    sincospif((float)(int)turns * 0x1p-31f, &z.y, &z.x);
    return z;
}
__device__ __forceinline__ double2 cis(u64 turns) {
    double2 z;
    sincospi((double)(i64)turns * 0x1p-63, &z.y, &z.x);
    return z;
}

// ----------------------------------------------------------------------------------------------- tiles
// The cells of a sample along u and v. They go on beyond the edges of the grid, where the cells are those at the other
// edge: the cell c + copy n of the sample, with copy = -1, 0 or 1, is the cell c of the grid.
struct Cells {
    int first[2], last[2];
    int node;  // the part of a table that the sample needs

    __device__ __forceinline__ void leave_out() {
        first[0] = first[1] = node = 0;
        last[0] = last[1] = -1;
    }
    __device__ __forceinline__ bool left_out() const { return last[0] < first[0]; }
};

// The tiles with the cells first..last along an axis of n cells.
struct TilesOfAxis {
    int first[3], n_tile[3];  // for each copy

    __device__ __forceinline__ TilesOfAxis(int first_cell, int last_cell, int n) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int begin = max(first_cell - (i - 1) * n, 0), end = min(last_cell - (i - 1) * n, n - 1);
            first[i] = begin / kTile;
            n_tile[i] = begin <= end ? end / kTile - first[i] + 1 : 0;
        }
    }
    __device__ __forceinline__ int size() const { return n_tile[0] + n_tile[1] + n_tile[2]; }
    // The tile with a number below size(), and its copy + 1.
    __device__ __forceinline__ void find(int number, int& tile, int& copy) const {
        copy = 0;
        while (copy < 2 && number >= n_tile[copy]) number -= n_tile[copy++];
        tile = first[copy] + number;
    }
};
__device__ __forceinline__ int count_tiles(const Cells& cells, i64 n_u, i64 n_v) {
    return TilesOfAxis(cells.first[0], cells.last[0], (int)n_u).size() *
           TilesOfAxis(cells.first[1], cells.last[1], (int)n_v).size();
}

// A pair is a number: from the highest bit on the node (18 bits), the tile (24), the sample (18) and copy + 1 along u
// and v (2 and 2). So the sorted pairs of a node are together, and the part of the table for them stays in the cache of
// the device. Those of a tile are in the order of the data.
constexpr int kNodeShift = 46, kTileShift = 22, kSampleShift = 4;  // _NODE_SHIFT of gpu/_layers.py
struct Pair {
    int tile, sample, copy_u, copy_v;

    __device__ __forceinline__ explicit Pair(u64 pair)
        : tile((int)(pair >> kTileShift) & (1 << (kNodeShift - kTileShift)) - 1),
          sample((int)(pair >> kSampleShift) & (1 << (kTileShift - kSampleShift)) - 1),
          copy_u((int)(pair >> 2 & 3) - 1),
          copy_v((int)(pair & 3) - 1) {}
    // The first cell of the tile, as a cell of the sample.
    __device__ __forceinline__ i64 first_u(i64 n_u, i64 n_v) const {
        return tile / n_tiles(n_v) * kTile + copy_u * n_u;
    }
    __device__ __forceinline__ i64 first_v(i64 n_v) const { return tile % n_tiles(n_v) * kTile + copy_v * n_v; }
    __device__ static __forceinline__ int n_tiles(i64 n) { return ((int)n + kTile - 1) / kTile; }
};

// pairs[last_pair[n - 1]]: the tiles of all samples. last_pair[i] is the number of pairs of the samples 0..i.
template <typename Sample>
__global__ void list_tiles(const Sample* __restrict__ samples, const i64* __restrict__ last_pair, i64 n, i64 n_u,
                           i64 n_v, u64* __restrict__ pairs) {
    const i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 begin = i == 0 ? 0 : last_pair[i - 1];
    if (last_pair[i] == begin) return;
    const Cells& cells = samples[i];
    const TilesOfAxis along_u(cells.first[0], cells.last[0], (int)n_u);
    const TilesOfAxis along_v(cells.first[1], cells.last[1], (int)n_v);
    const int n_along_v = along_v.size();
    const u64 of_sample = (u64)cells.node << kNodeShift | (u64)i << kSampleShift;
    for (int k = 0; k < last_pair[i] - begin; ++k) {
        int tile_u, tile_v, copy_u, copy_v;
        along_u.find(k / n_along_v, tile_u, copy_u);
        along_v.find(k % n_along_v, tile_v, copy_v);
        const u64 tile = (u64)tile_u * Pair::n_tiles(n_v) + tile_v;
        pairs[begin + k] = of_sample | tile << kTileShift | copy_u << 2 | copy_v;
    }
}

// A cell of a sample as a cell of the grid.
__device__ __forceinline__ i64 in_grid(i64 cell, i64 n) { return cell < 0 ? cell + n : cell >= n ? cell - n : cell; }
template <typename C>
__device__ __forceinline__ void add_to_cell(C& cell, double2 sum) {
    cell = {(decltype(cell.x))((double)cell.x + sum.x), (decltype(cell.x))((double)cell.y + sum.y)};
}

// is_first[n]: whether a pair is the first one of its node and tile.
__global__ void begin_tiles(const u64* __restrict__ pairs, i64 n, unsigned char* __restrict__ is_first) {
    for (i64 p = blockIdx.x * (i64)blockDim.x + threadIdx.x; p < n; p += gridDim.x * (i64)blockDim.x)
        is_first[p] = p == 0 || pairs[p - 1] >> kTileShift != pairs[p] >> kTileShift;
}

// ----------------------------------------------------------------------------------------------- images
// The factor n exp(-2 pi i w (n - 1)) of a pixel for the layer w (_FACTOR of gpu/aw_image.py). A prediction has -w.
struct Factor_aw {
    double w;

    template <typename Real>
    __device__ __forceinline__ Complex<Real> at(double square, i64, i64) const {
        const double n = sqrt(1.0 - square);
        Turns<Real> turns;
        to_turns(w * (square / (1.0 + n)), turns);
        return scaled(cis(turns), (Real)n);
    }
};

// The factor of the gridder with a kernel along w (_FACTOR of gpu/w_image.py): n for an image or 1 / n for a
// prediction, divided by the corrections of the kernel along l, m and w, times exp(sign 2 pi i layer x).
struct Factor_w {
    const double *correction_l, *correction_m;
    const double* spline;     // [4, n_interval], the correction along w for |x|, a cubic polynomial in each interval
    i64 n_interval;           // 0 for a single layer without a kernel along w
    double intervals_per_unit;
    double x_per_n, x_at_one;  // x = x_per_n (n - 1) + x_at_one
    double sign, layer;

    template <typename Real>
    __device__ __forceinline__ Complex<Real> at(double square, i64 row, i64 column) const {
        const double n = sqrt(1.0 - square);
        double amplitude = (sign < 0.0 ? n : 1.0 / n) / (correction_l[row] * correction_m[column]);
        Turns<Real> turns = 0;
        if (n_interval) {
            const double x = fma(n - 1.0, x_per_n, x_at_one), place = fabs(x) * intervals_per_unit;
            const i64 interval = min((i64)place, n_interval - 1);
            const double rest = (place - (double)interval) / intervals_per_unit;
            const double* const c = spline + interval;
            const i64 next = n_interval;
            amplitude /= fma(fma(fma(c[0], rest, c[next]), rest, c[2 * next]), rest, c[3 * next]);
            to_turns(sign * layer * x, turns);
        }
        return scaled(cis(turns), (Real)amplitude);
    }
};

__device__ __forceinline__ void add_to(float2& pixel, float2 value) { pixel = {pixel.x + value.x, pixel.y + value.y}; }
__device__ __forceinline__ void add_to(double2& pixel, double2 value) {
    pixel = {pixel.x + value.x, pixel.y + value.y};
}
__device__ __forceinline__ void add_to(float& pixel, float2 value) { pixel += value.x; }
__device__ __forceinline__ void add_to(double& pixel, double2 value) { pixel += value.x; }
template <typename R, typename C>
__device__ __forceinline__ C times(R pixel, C factor) {
    return scaled(factor, (decltype(factor.x))pixel);
}
template <typename C>
__device__ __forceinline__ C times(float2 pixel, C factor) {
    return multiply(C{(decltype(factor.x))pixel.x, (decltype(factor.x))pixel.y}, factor);
}
template <typename C>
__device__ __forceinline__ C times(double2 pixel, C factor) {
    return multiply(C{(decltype(factor.x))pixel.x, (decltype(factor.x))pixel.y}, factor);
}

// The sizes of an image and of the plane of a layer (_PIXELS of gpu/_layers.py). The place of a pixel in the plane is
// its distance from the middle of the image, modulo the size of the plane.
struct Pixels {
    i64 n_l, n_m, n_u, n_v;
    const double *square_l, *square_m;  // l^2 and m^2
};
// Calls function(place in the image, place in the plane, l^2 + m^2, row, column) for the pixels of a thread that are on
// the celestial sphere.
template <typename Function>
__device__ __forceinline__ void for_pixels(const Pixels& pixels, Function function) {
    for (i64 row = blockIdx.y; row < pixels.n_l; row += gridDim.y) {
        const i64 x = row - pixels.n_l / 2, u = x < 0 ? x + pixels.n_u : x;
        for (i64 column = blockIdx.x * (i64)blockDim.x + threadIdx.x; column < pixels.n_m;
             column += gridDim.x * (i64)blockDim.x) {
            const i64 y = column - pixels.n_m / 2, v = y < 0 ? y + pixels.n_v : y;
            const double square = pixels.square_l[row] + pixels.square_m[column];
            if (square < 1.0) function(row * pixels.n_m + column, u * pixels.n_v + v, square, row, column);
        }
    }
}

// image += plane times the factors of the pixels, after the FFT. A real image gets the real part.
template <typename Real, typename Pixel, typename Factor>
__global__ void add_layer(const Complex<Real>* __restrict__ plane, Pixels pixels, Factor factor,
                          Pixel* __restrict__ image) {
    for_pixels(pixels, [&](i64 in_image, i64 in_plane, double square, i64 row, i64 column) {
        add_to(image[in_image], multiply(plane[in_plane], factor.template at<Real>(square, row, column)));
    });
}

// plane = image times the factors of the pixels, before the FFT. The plane is zero in all other cells. A pixel outside
// of the celestial sphere, which can be NaN, leaves it so.
template <typename Real, typename Pixel, typename Factor>
__global__ void set_layer(const Pixel* __restrict__ image, Pixels pixels, Factor factor,
                          Complex<Real>* __restrict__ plane) {
    for_pixels(pixels, [&](i64 in_image, i64 in_plane, double square, i64 row, i64 column) {
        plane[in_plane] = times(image[in_image], factor.template at<Real>(square, row, column));
    });
}

// ------------------------------------------------------------------------ samples with the beams of the antennas (_aw)
// The equations and the names of their terms are in the docstring of the Python module aw_projection_grid.
//
// Real is float for a grid of complex64 and double for complex128. The numbers of a sample in one of its cells are
// calculated in double precision. From there they are linear over at most some ten cells, in Real. The phase is an
// integer, a fraction of a turn: its steps are exact, and whole turns drop out. The products are in Real.

struct Matrix {  // 2x2, row by row
    double2 element[4];
};
__device__ __forceinline__ Matrix multiply(const Matrix& a, const Matrix& b) {
    Matrix c;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        c.element[i] = add_product(multiply(a.element[i & 2], b.element[i & 1]), a.element[(i & 2) + 1],
                                   b.element[(i & 1) + 2]);
    return c;
}
__device__ __forceinline__ Matrix adjoint(const Matrix& a) {
    return {{conjugate(a.element[0]), conjugate(a.element[2]), conjugate(a.element[1]), conjugate(a.element[3])}};
}
// receptor_rotation() of the Python module jones_beams.
__device__ __forceinline__ Matrix receptor_rotation(double angle, bool circular) {
    double sine, cosine;
    sincos(angle, &sine, &cosine);
    const double2 zero = {0.0, 0.0};
    if (circular) return {{{cosine, -sine}, zero, zero, {cosine, sine}}};
    return {{{cosine, 0.0}, {sine, 0.0}, {-sine, 0.0}, {cosine, 0.0}}};
}
// The place of (q, p) in a 2x2 matrix, for that of (p, q).
__device__ __forceinline__ int transposed(int i) { return i == 1 ? 2 : i == 2 ? 1 : i; }

// The samples of a Measurement Set and the table: the arguments of the reference with these names (_INPUTS of
// gpu/aw_image.py). The elements of the table for one correlation of the sky, a group, are together, in the order of
// the correlation of the data: table[n_table][group][n_w, n_x, n_y, elements of the group].
struct Inputs_aw {
    const double *uvw, *frequency;
    const i64 *antenna1, *antenna2;
    const double *phase_center_lm, *pointing_lm, *antenna_axes, *receptor_angle, *corrected_angle;
    const i64 *beam_model_map, *table_index;
    const double *table_frequency, *table_support, *table_step;
    const float2* table;
    i64 n_baseline, n_frequency, n_correlation, n_antenna, n_table_time, n_model;
    i64 n_w, n_x, n_y, n_element, n_u, n_v;
    i64 w_term, circular_receptors, turns_receptors, round_beam;
    double image_center_lm[2], cell_uv[2];
    i64 correlation_index[4];
    i64 mueller_element[kElements];
    i64 first_element[5];  // of each group, and the number of all elements
};
static_assert(sizeof(Inputs_aw) == 480, "_INPUTS of gpu/aw_image.py has the same members");

// The numbers of a sample in a cell: its place in the table (wavelengths), between two nodes of w', and its phase.
template <typename Real>
struct __align__(4 * sizeof(Real)) Start {
    Real nu_x, nu_y, w;
    Turns<Real> turns;
};

// A sample, after the exchange of its antennas if w < 0.
template <typename Real>
struct __align__(16) Sample_aw : Cells {
    int table, w_node, next_w_node;  // node = table n_w + w_node, or 0 for a round beam, which has a small table
    int first_group, last_group;
    unsigned int data;  // the correlation of the data of each element, in two bits each
    // The table has w' >= 0. The other half is that of the exchanged models, at -nu, conjugate and transposed.
    Real sign;  // of the imaginary parts of the table
    Real support_squared, per_step_x, per_step_y;
    // The change of the numbers from a cell to the next one along u and v.
    Real nu_x[2], nu_y[2], w[2];
    Turns<Real> turns[2];
    Complex<Real> factor[kElements];
    Start<Real> start;  // in the first cell
    double middle[2];   // in cells, from 0 to the size of the grid
    double turns_at_middle, turns_per_cell[2], w_at_middle;

    // The numbers in any cell.
    __device__ __forceinline__ Start<Real> start_at(i64 u, i64 v) const {
        const double along_u = (double)u - middle[0], along_v = (double)v - middle[1];
        Start<Real> result;
        result.nu_x = (Real)fma(along_u, (double)nu_x[0], along_v * (double)nu_x[1]);
        result.nu_y = (Real)fma(along_u, (double)nu_y[0], along_v * (double)nu_y[1]);
        result.w = (Real)fma(along_u, (double)w[0], fma(along_v, (double)w[1], w_at_middle));
        to_turns(fma(along_u, turns_per_cell[0], fma(along_v, turns_per_cell[1], turns_at_middle)), result.turns);
        return result;
    }
};
static_assert(sizeof(Sample_aw<float>) == 288 && sizeof(Sample_aw<double>) == 496, "_SAMPLE_BYTES of gpu/aw_image.py");

// What a prediction does with the 2x2 sum over the cells of a sample: left sum right, its adjoint if the antennas are
// exchanged, and the factor of the channel.
struct Receptors {
    Matrix left, right;
    double factor;
    i64 exchanged;
};
static_assert(sizeof(Receptors) == 144, "_RECEPTOR_BYTES of gpu/aw_image.py");

// The lower one of the two nodes around a position on an axis with n nodes.
template <typename Real>
__device__ __forceinline__ int lower_node(Real position, i64 n) {
    return max(min((int)position, (int)n - 2), 0);
}

// Calculates a sample, without the visibility in its factors. False for a sample that is left out: one of its antennas
// has no direction.
template <typename Real>
__device__ bool place_sample(const Inputs_aw& in, double w_layer, i64 correlation, i64 index, Sample_aw<Real>& s,
                             Receptors& receptors) {
    const i64 channel = index % in.n_frequency, row = index / in.n_frequency;
    const i64 baseline = row % in.n_baseline, time = row / in.n_baseline;
    const double frequency = in.frequency[channel];
    double uvw[3];
    for (int axis = 0; axis < 3; ++axis) uvw[axis] = in.uvw[3 * row + axis] * frequency / kSpeedOfLight;
    i64 antenna1 = in.antenna1[baseline], antenna2 = in.antenna2[baseline];
    receptors.exchanged = uvw[2] < 0.0;
    if (receptors.exchanged) {
        for (double& value : uvw) value = -value;
        const i64 first = antenna1;
        antenna1 = antenna2;
        antenna2 = first;
    }
    // From the role uvw to the axes of the tangent point.
    const double* const center = in.phase_center_lm + 2 * time;
    const double n_center = sqrt(1.0 - (center[0] * center[0] + center[1] * center[1]));
    const double w = uvw[2] * n_center;

    const i64 row1 = time * in.n_antenna + antenna1, row2 = time * in.n_antenna + antenna2;
    double pointing[2], axes[4];
    for (int i = 0; i < 2; ++i) pointing[i] = 0.5 * (in.pointing_lm[2 * row1 + i] + in.pointing_lm[2 * row2 + i]);
    for (int i = 0; i < 4; ++i) axes[i] = 0.5 * (in.antenna_axes[4 * row1 + i] + in.antenna_axes[4 * row2 + i]);
    const double n_pointing = sqrt(1.0 - (pointing[0] * pointing[0] + pointing[1] * pointing[1]));
    // The mean of axes that are turned against each other is too short. The determinant of the axes at one pointing is
    // 1 / n.
    const double length = sqrt(fabs(axes[0] * axes[3] - axes[1] * axes[2]) * n_pointing);
    for (double& value : axes) value /= length;
    const double delta_w = w - w_layer, w_rest = delta_w / n_pointing;
    double uv_pointing[2];
    for (int i = 0; i < 2; ++i) uv_pointing[i] = uvw[i] + uvw[2] * center[i] - w_rest * pointing[i];

    const bool other_half = in.w_term && w_rest < 0.0;
    i64 model1 = in.beam_model_map[antenna1], model2 = in.beam_model_map[antenna2];
    if (other_half) {
        const i64 first = model1;
        model1 = model2;
        model2 = first;
    }
    const i64 i_table = in.table_index[((in.n_table_time > 1 ? time : 0) * in.n_model + model1) * in.n_model + model2];
    // The beam is wider at lower frequencies.
    const double ratio = in.table_frequency[i_table] / frequency;
    const double* const step = in.table_step + 3 * i_table;
    const double per_step_w = in.w_term ? ratio * ratio / step[2] : 0.0;
    const double w_position = fabs(w_rest) * per_step_w;
    s.table = (int)i_table;
    s.w_node = lower_node(w_position, in.n_w);
    s.next_w_node = min(s.w_node + 1, (int)in.n_w - 1);
    s.node = in.round_beam ? 0 : (int)(i_table * in.n_w) + s.w_node;
    const double* const supports = in.table_support + i_table * in.n_w;
    const double support = fmax(supports[s.w_node], supports[s.next_w_node]);

    // A circle in the table is an ellipse in the grid.
    const i64 n_cells[2] = {in.n_u, in.n_v};
    for (int axis = 0; axis < 2; ++axis) {
        const double n = (double)n_cells[axis];
        double half_width = support / ratio * hypot(axes[axis], axes[2 + axis]) / fabs(in.cell_uv[axis]);
        double middle = fmod(uv_pointing[axis] / in.cell_uv[axis], n);
        if (middle < 0.0) middle += n;
        if (!isfinite(middle) || !isfinite(half_width)) return false;
        half_width = fmin(half_width, n);
        s.middle[axis] = middle;
        s.first[axis] = (int)ceil(middle - half_width);
        s.last[axis] = min((int)floor(middle + half_width), s.first[axis] + (int)n_cells[axis] - 1);
    }

    const double half_sign = other_half ? -1.0 : 1.0;
    const double inverse = half_sign * ratio / (axes[0] * axes[3] - axes[1] * axes[2]);
    const double *const center_lm = in.image_center_lm, *const cell = in.cell_uv;
    s.nu_x[0] = (Real)(axes[3] * inverse * cell[0]);
    s.nu_x[1] = (Real)(-axes[2] * inverse * cell[1]);
    s.nu_y[0] = (Real)(-axes[1] * inverse * cell[0]);
    s.nu_y[1] = (Real)(axes[0] * inverse * cell[1]);
    s.support_squared = (Real)(support * support);
    s.per_step_x = (Real)(1.0 / step[0]);
    s.per_step_y = (Real)(1.0 / step[1]);
    // Over the cells w' changes a little: to first order in the same interval.
    s.w_at_middle = w_position - (double)s.w_node;
    s.turns_at_middle = -(uv_pointing[0] * center_lm[0] + uv_pointing[1] * center_lm[1]) +
                        (uvw[0] * center[0] + uvw[1] * center[1]) + uvw[2] * (1.0 - n_center) - w_rest + delta_w;
    for (int axis = 0; axis < 2; ++axis) {
        s.w[axis] = (Real)(-half_sign * pointing[axis] * per_step_w * cell[axis]);
        s.turns_per_cell[axis] = (pointing[axis] - center_lm[axis]) * cell[axis];
        to_turns(s.turns_per_cell[axis], s.turns[axis]);
    }
    s.start = s.start_at(s.first[0], s.first[1]);

    const double angle1 = in.receptor_angle[row1], angle2 = in.receptor_angle[row2];
    const double corrected1 = in.corrected_angle[row1], corrected2 = in.corrected_angle[row2];
    if (!isfinite(angle1 + angle2 + corrected1 + corrected2)) return false;
    const Matrix identity = {{{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}}};
    Matrix of_sky1 = identity, of_sky2 = identity;  // F of both antennas
    receptors.left = receptors.right = identity;    // P^H of the first one and P of the second one
    if (in.turns_receptors) {
        of_sky1 = receptor_rotation(angle1, in.circular_receptors);
        of_sky2 = receptor_rotation(angle2, in.circular_receptors);
        receptors.left = adjoint(receptor_rotation(corrected1, in.circular_receptors));
        receptors.right = receptor_rotation(corrected2, in.circular_receptors);
    }

    // The elements of the table for this correlation of the sky, and what each of them is multiplied by. F is diagonal
    // for circular receptors: then these are the elements of one correlation.
    const double scale = fabs(cell[0] * cell[1]) * ratio * ratio;
    s.sign = other_half ? Real(-1) : Real(1);
    s.data = 0;
    s.first_group = s.last_group = 0;
    if (in.round_beam) {
        // A round beam is one number, so that the sky can be turned before the sum of a gridder, and after that of a
        // degridder.
        receptors.left = multiply(receptors.left, of_sky1);
        receptors.right = multiply(adjoint(of_sky2), receptors.right);
        s.factor[0] = complex((Real)scale, (Real)0);
        return true;
    }
    if (in.circular_receptors)
        s.first_group = s.last_group = other_half ? transposed((int)correlation) : (int)correlation;
    else
        s.last_group = 3;
    const int first = (int)in.first_element[s.first_group], last = (int)in.first_element[s.last_group + 1];
    for (int k = 0; k < last - first; ++k) {
        const int element = (int)in.mueller_element[first + k];
        const int data = other_half ? transposed(element / 4) : element / 4;
        const int sky = other_half ? transposed(element % 4) : element % 4;
        const double2 factor = multiply(conjugate(of_sky1.element[(sky & 2) + correlation / 2]),
                                        of_sky2.element[2 * (sky & 1) + correlation % 2]);
        s.data |= (unsigned int)data << 2 * k;
        s.factor[k] = complex((Real)(scale * factor.x), (Real)(scale * factor.y));
    }
    return true;
}

// samples[n]: the samples with the numbers index[n] among those of the Measurement Set, [time, baseline, frequency].
// channel_factor[n_frequency] is what the channels count in the image. For an image, with visibility[n, n_correlation]
// and weight[n], a sample with the weight 0 or a visibility that is not finite is left out. The factors of the others
// have their visibility times their weight, and count[n] is the number of their tiles. For a prediction, without both,
// receptors[n] are what a sample needs after the sum over its cells, and count[n] is its node.
template <typename Real>
__global__ void place_aw(Inputs_aw in, double w_layer, i64 correlation, const double* __restrict__ channel_factor,
                         const i64* __restrict__ index, const Complex<Real>* __restrict__ visibility,
                         const double* __restrict__ weight, i64 n, Sample_aw<Real>* __restrict__ samples,
                         int* __restrict__ count, Receptors* __restrict__ of_samples) {
    const i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (i >= n) return;
    double factor = channel_factor[index[i] % in.n_frequency];
    Matrix data = {};
    if (visibility != nullptr) {
        factor *= weight[i];
        for (int c = 0; c < in.n_correlation; ++c) {
            const Complex<Real> value = visibility[i * in.n_correlation + c];
            if (!isfinite(value.x) || !isfinite(value.y)) factor = 0.0;
            data.element[in.correlation_index[c]] = {(double)value.x, (double)value.y};
        }
    }
    Sample_aw<Real> s;
    Receptors receptors;
    if (factor == 0.0 || !place_sample(in, w_layer, correlation, index[i], s, receptors)) s.leave_out();
    if (visibility == nullptr) {
        receptors.factor = factor;
        of_samples[i] = receptors;
        // The samples of a node follow each other by their places in the grid, in squares of 1/128 and 1/64 of it.
        const int u = (int)(in_grid(s.first[0], in.n_u) * 128 / in.n_u), v = (int)(in_grid(s.first[1], in.n_v) * 64 / in.n_v);
        count[i] = s.left_out() ? 0 : s.node << 13 | u << 6 | v;
    } else if ((count[i] = count_tiles(s, in.n_u, in.n_v)) != 0) {
        if (receptors.exchanged) data = adjoint(data);
        data = multiply(multiply(adjoint(receptors.left), data), adjoint(receptors.right));
        for (int k = 0; k < in.first_element[s.last_group + 1] - in.first_element[s.first_group]; ++k) {
            const double2 of_data = data.element[in.round_beam ? correlation : s.data >> 2 * k & 3];
            const double2 of_element = {(double)s.factor[k].x, (double)s.factor[k].y};
            const double2 product = scaled(multiply(of_data, of_element), factor);
            s.factor[k] = complex((Real)product.x, (Real)product.y);
        }
    }
    samples[i] = s;
}

// starts[n]: the numbers of the sample of each pair in the first cell of its tile.
template <typename Real>
__global__ void start_aw(const Sample_aw<Real>* __restrict__ samples, const u64* __restrict__ pairs, i64 n, i64 n_u,
                         i64 n_v, Start<Real>* __restrict__ starts) {
    for (i64 p = blockIdx.x * (i64)blockDim.x + threadIdx.x; p < n; p += gridDim.x * (i64)blockDim.x) {
        const Pair pair(pairs[p]);
        starts[p] = samples[pair.sample].start_at(pair.first_u(n_u, n_v), pair.first_v(n_v));
    }
}

// The gridding kernel of a sample in a cell: the elements of the table, interpolated linearly between two nodes of w'
// and of x and y, or of the radius for a round beam.
template <typename Real, bool Round>
class Kernel_aw {
    int node_;  // the lowest one of x and y
    Real weight_[Round ? 4 : 8];

public:
    Complex<Real> phase;

    // False in a cell outside of the support. The cell is i and j cells from that of `start` along u and v.
    __device__ __forceinline__ bool find(const Inputs_aw& in, const Sample_aw<Real>& s, const Start<Real>& start, int i,
                                         int j) {
        const Real nu_x = fma((Real)i, s.nu_x[0], fma((Real)j, s.nu_x[1], start.nu_x));
        const Real nu_y = fma((Real)i, s.nu_y[0], fma((Real)j, s.nu_y[1], start.nu_y));
        const Real square = fma(nu_x, nu_x, nu_y * nu_y);
        if (square > s.support_squared) return false;
        phase = cis(start.turns + (Turns<Real>)i * s.turns[0] + (Turns<Real>)j * s.turns[1]);
        const Real w1 = fma((Real)i, s.w[0], fma((Real)j, s.w[1], start.w)), w0 = Real(1) - w1;
        const int n_x = (int)in.n_x, n_y = (int)in.n_y;
        const Real x = Round ? sqrt(square) * s.per_step_x : fma(nu_x, s.per_step_x, (Real)(n_x / 2));
        const int x_node = lower_node(x, n_x);
        const Real x1 = x - (Real)x_node, x0 = Real(1) - x1;
        const Real of_x[4] = {w0 * x0, w0 * x1, w1 * x0, w1 * x1};
        if (Round) {
            node_ = x_node;
#pragma unroll
            for (int n = 0; n < 4; ++n) weight_[n] = of_x[n];
        } else {
            const Real y = fma(nu_y, s.per_step_y, (Real)(n_y / 2));
            const int y_node = lower_node(y, n_y);
            const Real y1 = y - (Real)y_node, y0 = Real(1) - y1;
            node_ = x_node * n_y + y_node;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                weight_[2 * n] = of_x[n] * y0;
                weight_[2 * n + 1] = of_x[n] * y1;
            }
        }
        return true;
    }

    // Calls function(k, value) for the elements that the sample needs, without the phase.
    template <typename Function>
    __device__ __forceinline__ void for_elements(const Inputs_aw& in, const Sample_aw<Real>& s,
                                                 Function function) const {
        const i64 per_w = in.n_x * in.n_y;
        int k = 0;
        for (int group = s.first_group; group <= s.last_group; ++group) {
            const i64 first = in.first_element[group], n = Round ? 1 : in.first_element[group + 1] - first;
            const float2* const lower = in.table + (s.table * in.n_element + first) * in.n_w * per_w + node_ * n;
            const float2* const at_w[2] = {lower + s.w_node * per_w * n, lower + s.next_w_node * per_w * n};
            const i64 next_x = in.n_x > 1 ? in.n_y * n : 0, next_y = in.n_y > 1 ? n : 0;
            for (int e = 0; e < n; ++e, ++k) {
                Complex<Real> sum = complex(Real(0), Real(0));
                const auto add = [&](int number, const float2* node) {
                    const float2 value = node[e];
                    const Real weight = weight_[number];
                    sum = complex(fma(weight, (Real)value.x, sum.x), fma(weight, (Real)value.y, sum.y));
                };
#pragma unroll
                for (int number = 0; number < 4; ++number) {
                    const float2* const node = at_w[number / 2] + (number % 2 ? next_x : 0);
                    if (Round) {
                        add(number, node);
                    } else {
                        add(2 * number, node);
                        add(2 * number + 1, node + next_y);
                    }
                }
                function(k, complex(sum.x, s.sign * sum.y));
            }
        }
    }
};

// cells[n_u, n_v] += the samples of the pairs. A block calculates a tile, and a thread adds the samples of this tile to
// one cell, in the order of the data. first_pair[n_tile + 1] has the first pair of each tile.
template <typename Real, bool Round>
__global__ __launch_bounds__(kTile* kTile) void grid_aw(Inputs_aw in, const Sample_aw<Real>* __restrict__ samples,
                                                        const u64* __restrict__ pairs,
                                                        const Start<Real>* __restrict__ starts,
                                                        const i64* __restrict__ first_pair,
                                                        Complex<Real>* __restrict__ cells) {
    const i64 begin = first_pair[blockIdx.x], end = first_pair[blockIdx.x + 1];
    const int tile = Pair(pairs[begin]).tile, n_tile_v = Pair::n_tiles(in.n_v);
    const int i = threadIdx.x / kTile, j = threadIdx.x % kTile;
    const i64 u = (i64)(tile / n_tile_v) * kTile + i, v = (i64)(tile % n_tile_v) * kTile + j;
    if (u >= in.n_u || v >= in.n_v) return;
    double2 sum = {0.0, 0.0};
    Kernel_aw<Real, Round> kernel;
    for (i64 p = begin; p < end; ++p) {
        const Sample_aw<Real>& s = samples[Pair(pairs[p]).sample];
        if (!kernel.find(in, s, starts[p], i, j)) continue;
        Complex<Real> value = complex(Real(0), Real(0));
        kernel.for_elements(
            in, s, [&](int k, Complex<Real> element) { value = add_product(value, element, s.factor[k]); });
        value = multiply(value, kernel.phase);
        sum.x += (double)value.x;
        sum.y += (double)value.y;
    }
    add_to_cell(cells[u * in.n_v + v], sum);
}

// visibility[n, n_correlation] += the sums over the cells of each sample, the adjoint of grid_aw(). A block calculates
// a sample. order[n] has the samples in the order of their nodes, for the cache of the device as in a pair.
// With Together the cells are [n_plane, n_u, n_v], and a cell is the sum over the planes, each times what it counts in the
// channel of the sample, plane_factor[n_plane, n_frequency]. index[n] is as for place_aw(). So the planes share the
// kernels of the samples.
template <typename Real, bool Round, bool Together>
__global__ __launch_bounds__(kDegridThreads) void degrid_aw(Inputs_aw in, i64 correlation,
                                                            const Sample_aw<Real>* __restrict__ samples,
                                                            const Receptors* __restrict__ of_samples,
                                                            const i64* __restrict__ order,
                                                            const Complex<Real>* __restrict__ cells,
                                                            double2* __restrict__ visibility, i64 n_plane,
                                                            const double* __restrict__ plane_factor,
                                                            const i64* __restrict__ index) {
    constexpr int kSum = Round ? 1 : 4;
    __shared__ double2 shared[kDegridThreads][kSum];
    const i64 number = order[blockIdx.x];
    const Sample_aw<Real>& s = samples[number];
    if (s.left_out()) return;
    const int first_u = s.first[0], first_v = s.first[1], n_column = s.last[1] - first_v + 1;
    const int n_cell = (s.last[0] - first_u + 1) * n_column, t = threadIdx.x;
    double2 sum[kSum] = {};
    Real of_plane[Together ? kPlanes : 1];
    if (Together)
        for (int p = 0; p < n_plane; ++p)
            of_plane[p] = (Real)plane_factor[p * in.n_frequency + index[number] % in.n_frequency];
    Kernel_aw<Real, Round> kernel;
    for (int cell = t; cell < n_cell; cell += kDegridThreads) {
        const int i = cell / n_column, j = cell % n_column;
        if (!kernel.find(in, s, s.start, i, j)) continue;
        const i64 place = in_grid(first_u + i, in.n_u) * in.n_v + in_grid(first_v + j, in.n_v);
        Complex<Real> cell_value = cells[place];
        if (Together) {
            cell_value = complex(of_plane[0] * cell_value.x, of_plane[0] * cell_value.y);
            for (int p = 1; p < n_plane; ++p) {
                const Complex<Real> of_cell = cells[p * in.n_u * in.n_v + place];
                cell_value = complex(fma(of_plane[p], of_cell.x, cell_value.x), fma(of_plane[p], of_cell.y, cell_value.y));
            }
        }
        const Complex<Real> value = multiply(cell_value, conjugate(kernel.phase));
        Complex<Real> of_data[kSum] = {};
        kernel.for_elements(in, s, [&](int k, Complex<Real> element) {
            Complex<Real>& sum_of_data = of_data[Round ? 0 : s.data >> 2 * k & 3];
            sum_of_data = add_product(sum_of_data, element, s.factor[k]);
        });
#pragma unroll
        for (int d = 0; d < kSum; ++d) {
            const Complex<Real> product = multiply(conjugate(of_data[d]), value);
            sum[d].x += (double)product.x;
            sum[d].y += (double)product.y;
        }
    }
    for (int d = 0; d < kSum; ++d) shared[t][d] = sum[d];
    for (int half = kDegridThreads / 2; half > 0; half /= 2) {
        __syncthreads();
        if (t < half)
            for (int d = 0; d < kSum; ++d) {
                shared[t][d].x += shared[t + half][d].x;
                shared[t][d].y += shared[t + half][d].y;
            }
    }
    if (t != 0) return;
    Matrix data = {};
    for (int d = 0; d < kSum; ++d) data.element[Round ? correlation : d] = shared[0][d];
    const Receptors& receptors = of_samples[number];
    data = multiply(multiply(receptors.left, data), receptors.right);
    if (receptors.exchanged) data = adjoint(data);
    for (int c = 0; c < in.n_correlation; ++c) {
        const double2 value = data.element[in.correlation_index[c]];
        double2& result = visibility[number * in.n_correlation + c];
        result = {result.x + receptors.factor * value.x, result.y + receptors.factor * value.y};
    }
}

// ---------------------------------------------------------------- samples with a gridding kernel along u, v and w (_w)
// The equations are in the docstring of the Python module gridder_w_projection, and the lookups in the table of the
// kernel in that of kernel_lookup. All is in double precision.

// The samples of a Measurement Set and the kernel (_INPUTS of gpu/w_image.py).
struct Inputs_w {
    const double* uvw;                   // [n_row, 3]
    const double *u_scale, *v_scale;     // [n_frequency], from m to cells
    const double* w_scale;               // [n_frequency], from m to distances of the layers
    const double *along_uv, *along_w;    // the tables of half a kernel, `oversampling` values for a cell
    i64 n_frequency, n_correlation, n_u, n_v;
    i64 support, oversampling, linear;
    i64 oversampling_w, n_along_w;       // 1 and 1 for a single layer without a kernel along w
    double phase;                        // of a sample over its w in distances of the layers, turns
};
static_assert(sizeof(Inputs_w) == 128, "_INPUTS of gpu/w_image.py has the same members");

struct Sample_w : Cells {
    double2 value;  // the weighted visibility, or the factor of a prediction
    double along_u[kSupport], along_v[kSupport];
};
static_assert(sizeof(Sample_w) == 288, "_SAMPLE_BYTES of gpu/w_image.py");

// The value of a half kernel at a position in the table, or beyond it that of its end.
__device__ __forceinline__ double interpolated(const double* table, i64 n, double position) {
    const i64 k = min((i64)position, n - 1), next = min(k + 1, n - 1);
    const double fraction = position - (double)k;
    return fma(table[k], 1.0 - fraction, table[next] * fraction);
}

// The cells of a sample along an axis of n cells, from its place in cells, and the values of the kernel there. False
// for a kernel that leaves the grid.
__device__ __forceinline__ bool place_along(const Inputs_w& in, double place, i64 n, int& first, int& last,
                                            double* values) {
    const double centred = place + (double)(n / 2), nearest = floor(centred + 0.5);
    const int half = (int)in.support / 2;
    if (!(nearest - half >= 0.0 && nearest + half < (double)n)) return false;
    first = (int)nearest - half - (int)(n / 2);
    last = first + (int)in.support - 1;
    const double position = (nearest - centred) * (double)in.oversampling;
    const int nearest_entry = (int)floor(position + 0.5);
    for (int i = 0; i < in.support; ++i) {
        const int from_nearest = (int)in.oversampling * (i - half);
        values[i] = in.linear ? interpolated(in.along_uv, in.oversampling * (half + 1), fabs(from_nearest + position))
                              : in.along_uv[abs(from_nearest + nearest_entry)];
    }
    return true;
}

// samples[n]: the samples with the numbers index[n] among those of the Measurement Set, [row, frequency], on a layer.
// channel_factor[n_frequency] is what the channels count in the image. For an image, with weight[n, n_correlation], a
// sample with the weight 0 or NaN or a visibility that is NaN is left out, count[n] is the number of the tiles of a
// sample, and normalization[n] what it adds to the normalization. No visibility stands for 1. For a prediction, without
// weight, the samples only have their factors.
template <typename Value>
__global__ void place_w(Inputs_w in, double layer, i64 correlation, const double* __restrict__ channel_factor,
                        const i64* __restrict__ index, const Value* __restrict__ visibility,
                        const double* __restrict__ weight, i64 n, Sample_w* __restrict__ samples,
                        int* __restrict__ count, double* __restrict__ normalization) {
    const i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const i64 channel = index[i] % in.n_frequency;
    const double* const uvw = in.uvw + 3 * (index[i] / in.n_frequency);
    const double w = uvw[2] * in.w_scale[channel];
    Sample_w s;
    s.node = 0;
    double factor = channel_factor[channel];
    if (in.n_along_w > 1) {
        const double position = (layer - w) * (double)in.oversampling_w;
        factor *= in.linear ? interpolated(in.along_w, in.n_along_w, fabs(position))
                            : in.along_w[abs((int)floor(position + 0.5))];
    }
    const double turns = w * in.phase;
    double2 phase;
    sincospi(2.0 * (turns - rint(turns)), &phase.y, &phase.x);
    if (weight != nullptr) {
        factor *= weight[i * in.n_correlation + correlation];
        if (visibility != nullptr) {
            const Value value = visibility[i * in.n_correlation + correlation];
            phase = multiply(double2{(double)value.x, (double)value.y}, phase);
        }
    }
    s.value = scaled(phase, factor);
    if (factor == 0.0 || isnan(s.value.x) || isnan(s.value.y) ||
        !place_along(in, uvw[0] * in.u_scale[channel], in.n_u, s.first[0], s.last[0], s.along_u) ||
        !place_along(in, uvw[1] * in.v_scale[channel], in.n_v, s.first[1], s.last[1], s.along_v))
        s.leave_out();
    if (weight != nullptr) {
        double sum_u = 0.0, sum_v = 0.0;
        for (int k = 0; k < in.support && !s.left_out(); ++k) {
            sum_u += s.along_u[k];
            sum_v += s.along_v[k];
        }
        count[i] = count_tiles(s, in.n_u, in.n_v);
        normalization[i] = s.left_out() ? 0.0 : factor * sum_u * sum_v;
    }
    samples[i] = s;
}

// cells[n_u, n_v] += the samples of the pairs, as grid_aw().
__global__ __launch_bounds__(kTile* kTile) void grid_w(const Sample_w* __restrict__ samples,
                                                       const u64* __restrict__ pairs,
                                                       const i64* __restrict__ first_pair, i64 n_u, i64 n_v,
                                                       double2* __restrict__ cells) {
    const i64 begin = first_pair[blockIdx.x], end = first_pair[blockIdx.x + 1];
    const int tile = Pair(pairs[begin]).tile, n_tile_v = Pair::n_tiles(n_v);
    const int i = threadIdx.x / kTile, j = threadIdx.x % kTile;
    const i64 u = (i64)(tile / n_tile_v) * kTile + i, v = (i64)(tile % n_tile_v) * kTile + j;
    if (u >= n_u || v >= n_v) return;
    double2 sum = {0.0, 0.0};
    for (i64 p = begin; p < end; ++p) {
        const Pair pair(pairs[p]);
        const Sample_w& s = samples[pair.sample];
        const i64 along_u = pair.first_u(n_u, n_v) + i, along_v = pair.first_v(n_v) + j;
        if (along_u < s.first[0] || along_u > s.last[0] || along_v < s.first[1] || along_v > s.last[1]) continue;
        const double value = s.along_u[along_u - s.first[0]] * s.along_v[along_v - s.first[1]];
        sum = {fma(value, s.value.x, sum.x), fma(value, s.value.y, sum.y)};
    }
    add_to_cell(cells[u * n_v + v], sum);
}

// visibility[n, n_correlation] += the means over the cells of each sample, with the values of the kernel as weights,
// times the factors of the samples. A thread calculates a sample.
__global__ void degrid_w(Inputs_w in, i64 correlation, const Sample_w* __restrict__ samples, i64 n,
                         const double2* __restrict__ cells, double2* __restrict__ visibility) {
    const i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (i >= n || samples[i].left_out()) return;
    const Sample_w s = samples[i];
    double2 sum = {0.0, 0.0};
    double weights = 0.0;
    for (int a = 0; a < in.support; ++a) {
        const double2* const row = cells + in_grid(s.first[0] + a, in.n_u) * in.n_v;
        for (int b = 0; b < in.support; ++b) {
            const double weight = s.along_u[a] * s.along_v[b];
            const double2 cell = row[in_grid(s.first[1] + b, in.n_v)];
            sum = {fma(weight, cell.x, sum.x), fma(weight, cell.y, sum.y)};
            weights += weight;
        }
    }
    if (!(weights > 0.0)) return;
    double2& result = visibility[i * in.n_correlation + correlation];
    result = add_product(result, s.value, scaled(sum, 1.0 / weights));
}
