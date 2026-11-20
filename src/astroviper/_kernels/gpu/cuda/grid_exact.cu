// grid=gpu (astroviper._kernels.gpu.grid): the exact kernels of the GPU gridder and degridder, compiled after the
// prelude cuda/exact_fp.cuh (Device.module("grid_exact", names, prelude="exact_fp.cuh")), whose helpers they use.
//
// Every float operation is the reference's own, on its operands and in its order (gridders/anti_alias_grid_cpp:
// anti_alias_degrid.cpp:78-159 and include/kernel_lookup.hpp:40-65): double arithmetic by the __d*_rn intrinsics
// (compiled with --fmad=false, so nothing is contracted), float conversions by the prelude's PTX without .ftz (CuPy
// compiles with -ftz=true), |x| and the NaN tests on the bits. So every value written is the reference's, bit for bit,
// except a NaN's bits: a kernel that would write a NaN raises a flag instead, and the host has the CPU path write it.
//
// Kernels, per call signature (S the support, NP the polarizations, G and V the grid's and the visibilities'
// component types, INTERP 1 for the linear lookup and 0 for the nearest one):
//   extents<S>                 the box of grid cells each (time plane, channel plane) group of samples reaches
//   degrid<G,V,INTERP,S,NP>    one thread per sample: its correlations sampled from the box into the visibilities

typedef long long i64;

// The flags a kernel raises (unsigned ints, 0 while clear).
#define FLAG_NAN 0    // a value it would write is NaN
#define FLAG_TABLE 1  // a nearest lookup would read past the end of the kernel table

// a >= b and a < b for doubles, by PTX that NVVM cannot see into: NVRTC 13 merges the bound tests of place() (u - sc
// < 0, v - sc < 0) into a float min (min.f64 of the two) for compute_100 and later.
__device__ __forceinline__ bool ge_f64(double a, double b) {
    unsigned int p;
    asm("{ .reg .pred q; setp.ge.f64 q, %1, %2; selp.u32 %0, 1, 0, q; }" : "=r"(p) : "d"(a), "d"(b));
    return p != 0;
}
__device__ __forceinline__ bool lt_f64(double a, double b) {
    unsigned int p;
    asm("{ .reg .pred q; setp.lt.f64 q, %1, %2; selp.u32 %0, 1, 0, q; }" : "=r"(p) : "d"(a), "d"(b));
    return p != 0;
}

// ------------------------------------------------------------------------------------- the reference's geometry
// The grid point nearest to a sample (uc, vc) and the offsets of that point from the sample (ou, ov), in cells, as
// anti_alias_degrid.cpp:78-110 computes them, or false where the reference skips the sample: u or v NaN, or a stencil
// that leaves the grid (tested in double, before the cast to int, so that the cast is always defined).
template <int S>
__device__ __forceinline__ bool place(double uvw_u, double uvw_v, double scale_u, double scale_v, int m_u, int m_v,
                                      int& uc, int& vc, double& ou, double& ov) {
    constexpr int sc = S / 2;
    const double u = __dmul_rn(uvw_u, scale_u);
    const double v = __dmul_rn(uvw_v, scale_v);
    if (nan_bits(bits_of(u)) || nan_bits(bits_of(v))) return false;
    const double up = __dadd_rn(u, (double)(m_u / 2));
    const double vp = __dadd_rn(v, (double)(m_v / 2));
    const double ucd = floor(__dadd_rn(up, 0.5));
    const double vcd = floor(__dadd_rn(vp, 0.5));
    if (ge_f64(__dadd_rn(ucd, (double)sc), (double)m_u)) return false;
    if (ge_f64(__dadd_rn(vcd, (double)sc), (double)m_v)) return false;
    if (lt_f64(__dsub_rn(ucd, (double)sc), 0.0)) return false;
    if (lt_f64(__dsub_rn(vcd, (double)sc), 0.0)) return false;
    uc = (int)ucd;
    vc = (int)vcd;
    ou = __dsub_rn((double)uc, up);
    ov = __dsub_rn((double)vc, vp);
    return true;
}

// The kernel values of the S stencil points along one axis (kernel_lookup.hpp:40-65, stencil_kernel_values). The
// linear lookup clamps its indices below os * (S / 2 + 1), which the host checks the table holds. The nearest one has
// an index guard: an index at or past the end of the table (n_table values, only possible for offsets beyond half a
// cell) reads nothing and raises FLAG_TABLE.
template <int INTERP, int S>
__device__ __forceinline__ void stencil(const double* __restrict__ table, int n_table, int os, double offset,
                                        double* out, unsigned int* flags) {
    constexpr int sc = S / 2;
    if (INTERP == 1) {
        const int last = os * (sc + 1) - 1;
        const double center = __dmul_rn(offset, (double)os);
#pragma unroll
        for (int i = 0; i < S; ++i) {
            const double pos = abs_t(__dadd_rn((double)(os * (i - sc)), center));
            const int k = min((int)pos, last);
            const int k1 = min(k + 1, last);
            const double w = __dsub_rn(pos, (double)k);
            out[i] = __dadd_rn(__dmul_rn(table[k], __dsub_rn(1.0, w)), __dmul_rn(table[k1], w));
        }
    } else {
        const int c = (int)floor(__dadd_rn(__dmul_rn(offset, (double)os), 0.5));
#pragma unroll
        for (int i = 0; i < S; ++i) {
            const int k = abs(os * (i - sc) + c);
            if (k < n_table) {
                out[i] = table[k];
            } else {
                out[i] = 0.0;
                flags[FLAG_TABLE] = 1u;
            }
        }
    }
}

// A sample's row in a chunk and its channel: sample s = (row - row0) * n_chan + channel.
__device__ __forceinline__ void row_and_channel(i64 s, int n_chan, i64& r, int& ch) {
    r = s / n_chan;
    ch = (int)(s - r * n_chan);
}

// ------------------------------------------------------------------------------------- extents
// The first and last grid rows (u) and columns (v) of the centres of the placed samples of each group g = (the dense
// index of the sample's time plane) * n_cgroups + (that of its channel plane): ext[4 g .. 4 g + 3] = (u min, u max,
// v min, v max), which the host sets to (INT_MAX, -1, INT_MAX, -1) first. One chunk of rows from row0 (uvw holds the
// chunk's rows); each thread folds its samples per group and adds each run of one group with integer atomics.
__device__ __forceinline__ void add_extent(int* ext, int g, int u0, int u1, int v0, int v1) {
    atomicMin(ext + 4 * g, u0);
    atomicMax(ext + 4 * g + 1, u1);
    atomicMin(ext + 4 * g + 2, v0);
    atomicMax(ext + 4 * g + 3, v1);
}

template <int S>
__global__ void __launch_bounds__(128) extents(const double* __restrict__ uvw, const double* __restrict__ scale_u,
                                               const double* __restrict__ scale_v, int n_chan, int n_baseline,
                                               i64 row0, i64 n_samples, int m_u, int m_v,
                                               const int* __restrict__ t_group, const int* __restrict__ c_group,
                                               int n_cgroups, int* __restrict__ ext) {
    int g = -1, u0 = 0, u1 = 0, v0 = 0, v1 = 0;
    for (i64 s = blockIdx.x * (i64)blockDim.x + threadIdx.x; s < n_samples; s += (i64)gridDim.x * blockDim.x) {
        i64 r;
        int ch, uc, vc;
        double ou, ov;
        row_and_channel(s, n_chan, r, ch);
        if (!place<S>(uvw[3 * r], uvw[3 * r + 1], scale_u[ch], scale_v[ch], m_u, m_v, uc, vc, ou, ov)) continue;
        const int h = t_group[(row0 + r) / n_baseline] * n_cgroups + c_group[ch];
        if (h != g) {
            if (g >= 0) add_extent(ext, g, u0, u1, v0, v1);
            g = h;
            u0 = u1 = uc;
            v0 = v1 = vc;
        } else {
            u0 = min(u0, uc);
            u1 = max(u1, uc);
            v0 = min(v0, vc);
            v1 = max(v1, vc);
        }
    }
    if (g >= 0) add_extent(ext, g, u0, u1, v0, v1);
}

// ------------------------------------------------------------------------------------- degrid
// anti_alias_degrid.cpp:114-159 for one chunk of rows from row0: one thread per sample, all its correlations. The
// box holds, per group g, its NP planes of the grid cells its samples reach: groups[5 g .. 5 g + 4] = (the element
// offset of plane 0, the elements per plane, the first row u0, the first column v0, the columns per row); cell
// (p, u, v) of group g is box element base + p * plane + (u - u0) * cols + (v - v0), as (re, im) of G. vis holds the
// chunk's visibilities, (re, im) of V per correlation. A correlation whose current value has a NaN part is left as it
// is; the others get the reference's sums, sum(conv * cell) / sum(conv), when the kernel sum is positive. A NaN
// result is not the reference's to the bit (its sign and payload), so it raises FLAG_NAN instead, and the host leaves
// the chunk to the CPU path.
template <typename G, typename V, int INTERP, int S, int NP>
__global__ void __launch_bounds__(128) degrid(const G* __restrict__ box, const i64* __restrict__ groups,
                                              V* __restrict__ vis, const double* __restrict__ uvw,
                                              const double* __restrict__ scale_u, const double* __restrict__ scale_v,
                                              int n_chan, int n_baseline, i64 row0, i64 n_samples, int m_u, int m_v,
                                              const int* __restrict__ t_group, const int* __restrict__ c_group,
                                              int n_cgroups, const double* __restrict__ table, int n_table, int os,
                                              unsigned int* __restrict__ flags) {
    constexpr int sc = S / 2;
    const i64 s = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (s >= n_samples) return;
    i64 r;
    int ch, uc, vc;
    double ou, ov;
    row_and_channel(s, n_chan, r, ch);
    if (!place<S>(uvw[3 * r], uvw[3 * r + 1], scale_u[ch], scale_v[ch], m_u, m_v, uc, vc, ou, ov)) return;
    double ku[S], kv[S];
    stencil<INTERP, S>(table, n_table, os, ou, ku, flags);
    stencil<INTERP, S>(table, n_table, os, ov, kv, flags);
    const i64* group = groups + 5 * (t_group[(row0 + r) / n_baseline] * n_cgroups + c_group[ch]);
    const i64 plane = group[1], cols = group[4];
    const G* origin = box + 2 * (group[0] + (uc - sc - group[2]) * cols + (vc - sc - group[3]));
    V* out = vis + 2 * NP * s;
    bool live[NP];
    double ar[NP], ai[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        live[p] = !(nan_bits(bits_of(out[2 * p])) || nan_bits(bits_of(out[2 * p + 1])));
        ar[p] = 0.0;
        ai[p] = 0.0;
    }
    double norm = 0.0;
#pragma unroll (S <= 16 ? S : 1)
    for (int a = 0; a < S; ++a) {
        const G* row = origin + 2 * a * cols;
#pragma unroll
        for (int b = 0; b < S; ++b) {
            const double conv = __dmul_rn(ku[a], kv[b]);
#pragma unroll
            for (int p = 0; p < NP; ++p) {
                const G* cell = row + 2 * (p * plane + b);
                ar[p] = __dadd_rn(ar[p], __dmul_rn(conv, to_f64(cell[0])));
                ai[p] = __dadd_rn(ai[p], __dmul_rn(conv, to_f64(cell[1])));
            }
            norm = __dadd_rn(norm, conv);
        }
    }
    if (!(norm > 0.0)) return;
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        if (!live[p]) continue;
        const V re = from_f64<V>(__ddiv_rn(ar[p], norm));
        const V im = from_f64<V>(__ddiv_rn(ai[p], norm));
        if (nan_bits(bits_of(re)) || nan_bits(bits_of(im))) flags[FLAG_NAN] = 1u;
        out[2 * p] = re;
        out[2 * p + 1] = im;
    }
}
