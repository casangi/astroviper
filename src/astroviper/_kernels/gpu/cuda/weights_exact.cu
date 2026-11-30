// The kernels of weights=gpu (astroviper._kernels.gpu.weights), compiled after cuda/exact_fp.cuh: the reference's
// imaging-weight gridder and degridder (imaging_weighting/grid_imaging_weights_cpp/src/grid_imaging_weights.cpp,
// weights.cpp below) with its operations on its operands, each rounded to nearest and never flushed (the host
// routes a call to its CPU path unless its own floating-point state is the default one), and NaNs as SSE2 makes them
// (sse_nan, mul_rn, add_rn).
//
// A chunk is `count` samples s = first + i (i < 2^20) of whole rows (time x baseline): sample i of the chunk lies in
// its row i / n_vis_chan (uvw holds the chunk's rows only), `weights` the call's data weights from sample
// `weights_first` on (n_pol per sample, polarization 0 read; float64, or float32 widened exactly as read,
// weight_f64), the per-channel uv scales and grid planes are the host's (the reference's expressions).
//
// NaNs are x86's (SSE2's default NaN has its sign set): the host routes every call to its CPU path on any other
// architecture.
//
// Gridder: weights_extents places every sample and widens each plane's box (the first and last u and v of the cells
// that receive a weight: atomicMin/atomicMax) and writes its flags (bit 0: the direct cell receives its weight, bit 1:
// the conjugate cell), from which the host adds the sum_weight terms in sample order. weights_keys writes one key per
// (sample, cell), box cell << 21 | 2 i + conjugate (~0 for none), which a sort puts in (cell, sample, direct before
// conjugate) order: the reference's order of each cell's additions. weights_walk then gives each run of equal cells
// to its first key's thread, which adds the run's weights in order, g = (GridT)((double)g + w).
//
// Degridder: degrid_extents widens each grid plane's box (the cells that a sample on the grid reads, weights.cpp
// :220-248), and weights_degrid writes each sample's elements (:250-278) in `out`, the chunk's imaging weights (the
// chunk's data weights in data_weight), as the reference ends with them; the elements it does not write keep theirs.

#define NONE_KEY 0xffffffffffffffffull

__device__ __forceinline__ bool is_nan(double a) { return nan_bits(bits_of(a)); }
// -a by its sign bit (exact; no float neg, whose NaN result PTX does not fix).
__device__ __forceinline__ double negated(double a) { return of_bits(bits_of(a) ^ 0x8000000000000000ull); }

// The reference's cells of a sample at (u, v) (weights.cpp:78-114): `direct` and `conj` whether each receives the
// weight (nearest: both or neither), and the cells' u and v.
template <bool TRUNC>
__device__ __forceinline__ void cells(double u, double v, int m_u, int m_v, bool& direct, bool& conj, int& ud,
                                      int& vd, int& uc, int& vc) {
    const double cu = (double)(m_u / 2), cv = (double)(m_v / 2);
    const double u_pos = add_rn(u, cu), v_pos = add_rn(v, cv);
    const double u_pos_conj = add_rn(negated(u), cu), v_pos_conj = add_rn(negated(v), cv);
    double u_center, v_center, u_center_conj, v_center_conj;
    if (TRUNC) {
        u_center = trunc(u_pos);
        v_center = trunc(v_pos);
        u_center_conj = trunc(u_pos_conj);
        v_center_conj = trunc(v_pos_conj);
        direct = u_center > 0 && u_center < m_u && v_center > 0 && v_center < m_v;
        conj = u_center_conj > 0 && u_center_conj < m_u && v_center_conj > 0 && v_center_conj < m_v;
    } else {
        u_center = floor(add_rn(u_pos, 0.5));
        v_center = floor(add_rn(v_pos, 0.5));
        u_center_conj = floor(add_rn(u_pos_conj, 0.5));
        v_center_conj = floor(add_rn(v_pos_conj, 0.5));
        direct = u_center >= 0 && u_center < m_u && v_center >= 0 && v_center < m_v;
        conj = u_center_conj >= 0 && u_center_conj < m_u && v_center_conj >= 0 && v_center_conj < m_v;
        if (!(direct && conj)) direct = conj = false;
    }
    ud = direct ? (int)u_center : 0;
    vd = direct ? (int)v_center : 0;
    uc = conj ? (int)u_center_conj : 0;
    vc = conj ? (int)v_center_conj : 0;
}

// Sample i's position (weights.cpp:73-76): false when u or v is a NaN.
__device__ __forceinline__ bool position(const double* uvw, const double* scale_u, const double* scale_v, long long i,
                                         int n_vis_chan, double& u, double& v, int& ch) {
    const long long row = i / n_vis_chan;
    ch = (int)(i - row * n_vis_chan);
    u = mul_rn(uvw[row * 3 + 0], scale_u[ch]);
    v = mul_rn(uvw[row * 3 + 1], scale_v[ch]);
    return !(is_nan(u) || is_nan(v));
}

// A data weight as a double: a float64 as it is; a float32 widened exactly as x86's cvtss2sd (NumPy's cast of the
// reference's float64 copy) widens it, a NaN quieted with its sign and fraction kept.
__device__ __forceinline__ double weight_f64(double a) { return a; }
__device__ __forceinline__ double weight_f64(float a) {
    const unsigned int u = bits_of(a);
    if (nan_bits(u))
        return of_bits(((u64)(u & 0x80000000u) << 32) | 0x7ff8000000000000ull | ((u64)(u & 0x007fffffu) << 29));
    return to_f64(a);
}

__device__ __forceinline__ void widen(int* box, long long plane, int u, int v) {
    atomicMin(box + 4 * plane + 0, u);
    atomicMax(box + 4 * plane + 1, u);
    atomicMin(box + 4 * plane + 2, v);
    atomicMax(box + 4 * plane + 3, v);
}

template <bool TRUNC, typename W>
__global__ void __launch_bounds__(128)
    weights_extents(const double* __restrict__ uvw, const W* __restrict__ weights,
                    const double* __restrict__ scale_u, const double* __restrict__ scale_v,
                    const long long* __restrict__ plane, unsigned char* __restrict__ flags, int* __restrict__ box,
                    long long count, long long weights_first, long long first, int n_vis_chan, int n_pol, int m_u,
                    int m_v) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < count;
         i += (long long)gridDim.x * blockDim.x) {
        double u, v;
        int ch;
        unsigned char flag = 0;
        if (position(uvw, scale_u, scale_v, i, n_vis_chan, u, v, ch)) {
            bool direct, conj;
            int ud, vd, uc, vc;
            cells<TRUNC>(u, v, m_u, m_v, direct, conj, ud, vd, uc, vc);
            // :118-119: polarization 0's weight, unless NaN
            if ((direct || conj) && !is_nan(weight_f64(weights[(first + i - weights_first) * n_pol]))) {
                const long long p = plane[ch];
                if (direct) widen(box, p, ud, vd);
                if (conj) widen(box, p, uc, vc);
                flag = (direct ? 1 : 0) | (conj ? 2 : 0);
            }
        }
        flags[i] = flag;
    }
}

// The key of a cell of box `p` (base, first u, first v, columns: boxes[4 p ...]).
__device__ __forceinline__ unsigned long long key_of(const long long* boxes, long long p, int u, int v, long long i,
                                                     int conj) {
    const long long* b = boxes + 4 * p;
    const long long cell = b[0] + (u - b[1]) * b[3] + (v - b[2]);
    return ((unsigned long long)cell << 21) | (unsigned long long)(2 * i + conj);
}

template <bool TRUNC>
__global__ void __launch_bounds__(128)
    weights_keys(const double* __restrict__ uvw, const double* __restrict__ scale_u,
                 const double* __restrict__ scale_v, const long long* __restrict__ plane,
                 const unsigned char* __restrict__ flags, const long long* __restrict__ boxes,
                 unsigned long long* __restrict__ keys, long long count, int n_vis_chan, int m_u, int m_v) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < count;
         i += (long long)gridDim.x * blockDim.x) {
        unsigned long long kd = NONE_KEY, kc = NONE_KEY;
        const unsigned char flag = flags[i];
        if (flag) {
            double u, v;
            int ch;
            position(uvw, scale_u, scale_v, i, n_vis_chan, u, v, ch);
            bool direct, conj;
            int ud, vd, uc, vc;
            cells<TRUNC>(u, v, m_u, m_v, direct, conj, ud, vd, uc, vc);
            const long long p = plane[ch];
            if (flag & 1) kd = key_of(boxes, p, ud, vd, i, 0);
            if (flag & 2) kc = key_of(boxes, p, uc, vc, i, 1);
        }
        keys[2 * i] = kd;
        keys[2 * i + 1] = kc;
    }
}

// g + w of the reference for a float64 grid: (double)g + w, SSE2's NaN (w is never a NaN).
__device__ __forceinline__ double grid_add(double g, double w) { return add_rn(g, w); }

// For a float32 grid: (float)((double)g + w), with x86's NaN conversions: a NaN g stays g quieted (cvtss2sd and
// cvtsd2ss keep a quiet NaN's sign and leading fraction bits), the default NaN of inf - inf narrows to 0xffc00000.
__device__ __forceinline__ float grid_add(float g, double w) {
    const unsigned int gb = bits_of(g);
    if (nan_bits(gb)) return of_bits(gb | 0x00400000u);
    const double sum = add_rn(to_f64(g), w);
    if (is_nan(sum)) {
        const u64 sb = bits_of(sum);
        return of_bits((unsigned int)(sb >> 32) & 0x80000000u | 0x7fc00000u |
                       (unsigned int)((sb & 0x000fffffffffffffull) >> 29));
    }
    return from_f64<float>(sum);
}

template <typename GridT, typename W>
__global__ void __launch_bounds__(128)
    weights_walk(const unsigned long long* __restrict__ keys, const W* __restrict__ weights, GridT* box,
                 long long n_keys, long long weights_first, long long first, int n_pol) {
    for (long long k = blockIdx.x * (long long)blockDim.x + threadIdx.x; k < n_keys;
         k += (long long)gridDim.x * blockDim.x) {
        const unsigned long long key = keys[k];
        if (key == NONE_KEY) continue;
        const unsigned long long cell = key >> 21;
        if (k > 0 && (keys[k - 1] >> 21) == cell) continue;  // not the first of its run
        GridT g = box[cell];
        for (long long j = k; j < n_keys && keys[j] != NONE_KEY && (keys[j] >> 21) == cell; ++j) {
            const long long i = (long long)((keys[j] & 0x1fffffull) >> 1);
            g = grid_add(g, weight_f64(weights[(first + i - weights_first) * n_pol]));
        }
        box[cell] = g;
    }
}

template <bool TRUNC>
__global__ void __launch_bounds__(128)
    degrid_extents(const double* __restrict__ uvw, const double* __restrict__ scale_u,
                   const double* __restrict__ scale_v, const long long* __restrict__ plane, int* __restrict__ box,
                   long long count, int n_vis_chan, int m_u, int m_v) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < count;
         i += (long long)gridDim.x * blockDim.x) {
        double u, v;
        int ch, ui, vi;
        if (!position(uvw, scale_u, scale_v, i, n_vis_chan, u, v, ch)) continue;
        bool on;
        if (TRUNC) {
            bool direct, conj;
            int uc, vc;
            cells<true>(u, v, m_u, m_v, direct, conj, ui, vi, uc, vc);
            on = direct;
        } else {
            bool direct, conj;
            int uc, vc;
            cells<false>(u, v, m_u, m_v, direct, conj, ui, vi, uc, vc);
            on = direct;  // :236-243: both cells on the grid
        }
        if (on) widen(box, plane[ch], ui, vi);
    }
}

// The density of (plane a, polarization a_pol) at (u, v): boxes[4 (a n_pol_g + a_pol) ...] = base, first u, first v,
// columns.
template <typename GridT>
__device__ __forceinline__ double density(const GridT* box, const long long* boxes, long long b, int u, int v) {
    const long long* d = boxes + 4 * b;
    return to_f64(box[d[0] + (u - d[1]) * d[3] + (v - d[2])]);
}

__device__ __forceinline__ double div_rn(double a, double b) { return sse_nan(a, b, __ddiv_rn(a, b)); }

template <typename GridT, bool TRUNC, typename W>
__global__ void __launch_bounds__(128)
    weights_degrid(const double* __restrict__ uvw, const double* __restrict__ scale_u,
                   const double* __restrict__ scale_v, const long long* __restrict__ plane,
                   const long long* __restrict__ pol, const double* __restrict__ briggs,
                   const GridT* __restrict__ box, const long long* __restrict__ boxes,
                   const W* __restrict__ data_weight, double* __restrict__ out, long long count, int n_vis_chan,
                   int n_pol, int n_pol_out, int n_chan_g, int n_pol_g, int m_u, int m_v) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < count;
         i += (long long)gridDim.x * blockDim.x) {
        double u, v;
        int ch, ui, vi;
        if (!position(uvw, scale_u, scale_v, i, n_vis_chan, u, v, ch)) continue;
        bool direct, conj;
        int uc, vc;
        cells<TRUNC>(u, v, m_u, m_v, direct, conj, ui, vi, uc, vc);
        if (!direct) continue;
        const long long a_chan = plane[ch];
        const long long briggs_plane = (long long)n_chan_g * n_pol_g;
        for (int p = 0; p < n_pol_out; ++p) {
            const long long a_pol = pol[p];
            const long long at = i * n_pol + p;
            const double natural = weight_f64(data_weight[at]);
            double value = natural;
            if (!(is_nan(natural) || natural == 0.0)) {
                const double gij = density(box, boxes, a_chan * n_pol_g + a_pol, ui, vi);
                if (!(is_nan(gij) || gij == 0.0)) {
                    const double a = briggs[a_chan * n_pol_g + a_pol];
                    const double b = briggs[briggs_plane + a_chan * n_pol_g + a_pol];
                    value = div_rn(natural, add_rn(mul_rn(a, gij), b));
                }
            }
            out[at] = value;
        }
    }
}
