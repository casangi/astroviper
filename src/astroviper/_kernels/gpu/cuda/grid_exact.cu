// grid=gpu (astroviper._kernels.gpu.grid): the exact kernels of the GPU gridder and degridder, compiled after the
// prelude cuda/exact_fp.cuh (Device.module("grid_exact", names, prelude="exact_fp.cuh")), whose helpers they use.
//
// Every float operation is the reference's own, on its operands and in its order
// (gridders/anti_alias/anti_alias_grid_cpp: anti_alias_grid.cpp:108-197 and :290-381, anti_alias_degrid.cpp:78-159
// and include/kernel_lookup.hpp:40-65): double
// arithmetic by the __d*_rn intrinsics (compiled with --fmad=false, so nothing is contracted), float arithmetic and
// conversions by PTX without .ftz (CuPy compiles with -ftz=true), |x| and the NaN and zero tests on the bits. So every
// value written is the reference's, bit for bit, except a NaN's bits: a kernel that would write a NaN raises a flag
// instead, and the host has the CPU path write it.
//
// Kernels, per call signature (S the support, NP the polarizations, G and V the grid's and the visibilities'
// component types, INTERP 1 for the linear lookup and 0 for the nearest one, PSF true for uv sampling, TU x TV the
// tile, PB the polarization planes of a block):
//   extents<S>                 the box of grid cells each (time plane, channel plane) group of samples reaches
//   degrid<G,V,INTERP,S,NP>    one thread per sample: its correlations sampled from the box into the visibilities
//   geometry<V,INTERP,S,NP,PSF>  one thread per sample: its stencil, kernel values, data and normalization terms
//   tile_keys<TU,TV,S>         one thread per sample: a sort key per box tile its stencil touches
//   tile_starts, tile_of       the first key of each tile in the sorted keys, and its tile
//   grid_tiles<G,TU,TV,S,PB,PSF,BATCH,U>  one warp per work item (a tile's words, a range of its keys): the sums

typedef long long i64;

// The flags a kernel raises (unsigned ints, 0 while clear).
#define FLAG_NAN 0    // a value it would write is NaN
#define FLAG_TABLE 1  // a nearest lookup would read past the end of the kernel table
// A tile key is (tile << SAMPLE_BITS) | the sample's index in its chunk, ~0 for an unused slot.
#define SAMPLE_BITS 20
#define NO_KEY 0xffffffffffffffffull
// The gridder's group table: per group g, GT i64 values at gt[GT * g]: the element offset of its first plane in the
// box, the elements per plane, its first grid row u0 and column v0, its columns and rows, the index of its first
// tile, and its tile columns.
#define GT 8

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

// ------------------------------------------------------------------------------------- the gridder
// A grid word plus a product narrowed to the grid's type, the word first, as atomic_add_complex adds them
// (anti_alias_grid.cpp:21-42: current + (GridT)value).
__device__ __forceinline__ double add_word(double word, double value) { return __dadd_rn(word, value); }
__device__ __forceinline__ float add_word(float word, double value) {
    const float narrow = from_f64<float>(value);
    float c;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(c) : "f"(word), "f"(narrow));
    return c;
}

// anti_alias_grid.cpp:119-197 (and :301-381 for PSF, uv sampling) up to the grid's adds, for one chunk of rows from
// row0: one thread per sample s (row r, channel ch). Its stencil's origin in its group's box goes to centre[2 s ..]
// (-1 where the reference skips the sample) and its kernel values to kern[2 S s ..] (u, then v). Per correlation p,
// the datum the reference adds (vis * weight, or the weight for PSF) replaces the inputs in datum[D (s NP + p) ..];
// one the reference skips (a NaN part, both parts +-0; a NaN or +-0 weight; or the sample) becomes a NaN, which no
// datum it adds is. datum may be vis's memory (complex128) or weight's (PSF): a thread reads its own entries first.
// A complex64 datum is widened exactly (cvt.f64.f32), as the binding's copy into complex128 is. The normalization
// term weight * sum(conv), or -0.0 where the reference adds none (x + -0.0 is x for every x but a NaN), goes to its
// word's run of terms: term[term_base[g NP + p] + the sample's rank among the chunk's samples of its group, in the
// reference's order], the rank (row_base[t - t0] + r) * n_cplane[its channel plane] + chan_rank[ch]. A NaN term
// raises FLAG_NAN.
template <typename V, int INTERP, int S, int NP, bool PSF>
__global__ void __launch_bounds__(128) geometry(
    const double* __restrict__ uvw, const double* __restrict__ scale_u, const double* __restrict__ scale_v,
    int n_chan, int n_baseline, i64 row0, i64 n_samples, int m_u, int m_v, const int* __restrict__ t_group,
    const int* __restrict__ c_group, int n_cgroups, const i64* __restrict__ gt, const double* __restrict__ table,
    int n_table, int os, const V* vis, const double* weight, double* datum, const i64* __restrict__ row_base, i64 t0,
    const int* __restrict__ chan_rank, const int* __restrict__ n_cplane, const i64* __restrict__ term_base,
    int* __restrict__ centre, double* __restrict__ kern, double* __restrict__ term, unsigned int* __restrict__ flags) {
    constexpr int sc = S / 2;
    constexpr int D = PSF ? 1 : 2;
    const i64 s = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (s >= n_samples) return;
    i64 r;
    int ch, uc, vc;
    double ou, ov;
    row_and_channel(s, n_chan, r, ch);
    const i64 t = (row0 + r) / n_baseline;
    const int cg = c_group[ch];
    const int g = t_group[t] * n_cgroups + cg;
    const i64 rank = (row_base[t - t0] + r) * n_cplane[cg] + chan_rank[ch];
    double w[NP], x[NP], y[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        w[p] = weight[s * NP + p];
        x[p] = y[p] = 0.0;
        if constexpr (!PSF) {
            x[p] = to_f64(vis[2 * (s * NP + p)]);
            y[p] = to_f64(vis[2 * (s * NP + p) + 1]);
        }
    }
    const bool placed = place<S>(uvw[3 * r], uvw[3 * r + 1], scale_u[ch], scale_v[ch], m_u, m_v, uc, vc, ou, ov);
    double norm = 0.0;
    if (placed) {
        double ku[S], kv[S];
        stencil<INTERP, S>(table, n_table, os, ou, ku, flags);
        stencil<INTERP, S>(table, n_table, os, ov, kv, flags);
#pragma unroll (S <= 16 ? S : 1)
        for (int a = 0; a < S; ++a) {
#pragma unroll
            for (int b = 0; b < S; ++b) norm = __dadd_rn(norm, __dmul_rn(ku[a], kv[b]));
        }
        double* k = kern + s * 2 * S;
#pragma unroll
        for (int i = 0; i < S; ++i) {
            k[i] = ku[i];
            k[S + i] = kv[i];
        }
        centre[2 * s] = uc - sc - (int)gt[GT * g + 2];
        centre[2 * s + 1] = vc - sc - (int)gt[GT * g + 3];
    } else {
        centre[2 * s] = -1;
        centre[2 * s + 1] = -1;
    }
    const double skipped = of_bits(0x7ff8000000000000ull);
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        double dx, dy = 0.0;
        bool in;
        if constexpr (PSF) {
            dx = w[p];
            in = placed && !nan_bits(bits_of(dx)) && nonzero_t(dx);
        } else {
            dx = __dmul_rn(x[p], w[p]);
            dy = __dmul_rn(y[p], w[p]);
            in = placed && nonzero_t(w[p]) && !nan_bits(bits_of(dx)) && !nan_bits(bits_of(dy));
        }
        double* d = datum + (s * NP + p) * D;
        // A zero residual emits a normalization term, but no tile update.
        d[0] = in && (PSF || nonzero_t(dx) || nonzero_t(dy)) ? dx : skipped;
        if constexpr (!PSF) d[1] = dy;
        const double value = in ? __dmul_rn(w[p], norm) : -0.0;
        if (nan_bits(bits_of(value))) flags[FLAG_NAN] = 1u;
        term[term_base[g * NP + p] + rank] = value;
    }
}

// The keys of one chunk's samples: NTU x NTV slots per sample, one key (tile << SAMPLE_BITS) | s per tile of TU x TV
// box cells its stencil touches (the tiles of group g are numbered from gt[GT g + 6], row by row), NO_KEY in the
// slots left over. Each (sample, tile) pair has one key, so sorting the keys orders each tile's samples as the
// reference visits them.
template <int TU, int TV, int S>
__global__ void __launch_bounds__(128) tile_keys(const int* __restrict__ centre, int n_chan, int n_baseline,
                                                 i64 row0, i64 n_samples, const int* __restrict__ t_group,
                                                 const int* __restrict__ c_group, int n_cgroups,
                                                 const i64* __restrict__ gt, unsigned long long* __restrict__ keys) {
    constexpr int NTU = (S - 1 + TU - 1) / TU + 1, NTV = (S - 1 + TV - 1) / TV + 1;
    const i64 s = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (s >= n_samples) return;
    unsigned long long* out = keys + s * (NTU * NTV);
    const int ou = centre[2 * s], ov = centre[2 * s + 1];
    int k = 0;
    if (ou >= 0) {
        i64 r;
        int ch;
        row_and_channel(s, n_chan, r, ch);
        const int g = t_group[(row0 + r) / n_baseline] * n_cgroups + c_group[ch];
        const i64 first = gt[GT * g + 6], columns = gt[GT * g + 7];
        for (int tu = ou / TU; tu <= (ou + S - 1) / TU; ++tu)
            for (int tv = ov / TV; tv <= (ov + S - 1) / TV; ++tv)
                out[k++] = ((unsigned long long)(first + tu * columns + tv) << SAMPLE_BITS) | (unsigned long long)s;
    }
    for (; k < NTU * NTV; ++k) out[k] = NO_KEY;
}

// The index of each tile's first key in the sorted keys, and one past its last key (where NO_KEY starts, or n_keys):
// starts[0 .. *count), unordered (an atomic slot each; the host sorts them).
__global__ void __launch_bounds__(128) tile_starts(const unsigned long long* __restrict__ keys, i64 n_keys,
                                                   int* __restrict__ starts, unsigned int* __restrict__ count) {
    const i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (i >= n_keys) return;
    const unsigned long long key = keys[i];
    const bool first = key == NO_KEY ? i == 0 || keys[i - 1] != NO_KEY
                                     : i == 0 || (keys[i - 1] >> SAMPLE_BITS) != (key >> SAMPLE_BITS);
    if (first) starts[atomicAdd(count, 1u)] = (int)i;
    if (key != NO_KEY && i == n_keys - 1) starts[atomicAdd(count, 1u)] = (int)n_keys;
}

// The tile of each run of keys: tiles[i] for the run from the sorted starts[i], i < *count - 1.
__global__ void __launch_bounds__(128) tile_of(const unsigned long long* __restrict__ keys,
                                               const int* __restrict__ starts, const unsigned int* __restrict__ count,
                                               int* __restrict__ tiles) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i + 1 >= (int)*count) return;
    tiles[i] = (int)(keys[starts[i]] >> SAMPLE_BITS);
}

// The grid's adds (anti_alias_grid.cpp:180-194, :358-378 for PSF) into the box, one block of TU x TV x PB = 32 threads
// per work item and plane group (blockIdx.y): item = (first key, end key, tile, group << 2 | words), words bit 0 the
// real parts, bit 1 the imaginary ones (PSF: only the real). Thread = (plane pl of the PB planes from blockIdx.y * PB,
// cell (r, q) of the tile) owns that cell's word(s) of its plane. It walks the item's keys, its tile's samples in the
// reference's order, BATCH at a time staged in shared memory (the sample, the tile's offsets in its stencil, its data,
// and only the TU + TV kernel values the tile needs, 0 outside the stencil), and for each sample whose stencil covers
// the cell and whose datum is not the NaN of a skipped one, adds conv * datum as the reference does: a select keeps
// the word's bits for the others (nothing is added, not even +0.0). The entry loop is unrolled by U, so that later
// products overlap earlier adds. A word is NaN at the end only if the reference's is: then FLAG_NAN.
template <typename G, int TU, int TV, int S, int PB, bool PSF, int BATCH, int U>
__global__ void __launch_bounds__(TU * TV * PB) grid_tiles(
    G* __restrict__ box, const i64* __restrict__ gt, const unsigned long long* __restrict__ keys,
    const int4* __restrict__ items, const int* __restrict__ centre, const double* __restrict__ kern,
    const double* __restrict__ datum, int n_pol, unsigned int* __restrict__ flags) {
    constexpr int CELLS = TU * TV;
    constexpr int THREADS = CELLS * PB;
    constexpr int D = PSF ? 1 : 2;
    static_assert(BATCH % THREADS == 0 && (BATCH * (TU + TV)) % THREADS == 0 && BATCH % U == 0, "batch shape");
    __shared__ int sh_s[BATCH], sh_du[BATCH], sh_dv[BATCH];
    __shared__ double sh_ku[BATCH][TU], sh_kv[BATCH][TV];
    __shared__ double sh_d[BATCH][PB][D];
    const int4 item = items[blockIdx.x];
    const int e0 = item.x, e1 = item.y, g = item.w >> 2;
    const bool do_re = (item.w & 1) != 0, do_im = !PSF && (item.w & 2) != 0;
    const i64* group = gt + GT * g;
    const i64 base = group[0], plane = group[1], cols = group[4], rows = group[5];
    const int local = item.z - (int)group[6], columns = (int)group[7];
    const int tu = local / columns, tv = local - tu * columns;
    const int pl = threadIdx.x / CELLS, c = threadIdx.x - pl * CELLS;
    const int r = c / TV, q = c - r * TV;
    const int bu = tu * TU + r, bv = tv * TV + q;
    const bool in = bu < rows && bv < cols;
    const i64 word = 2 * (base + (blockIdx.y * PB + pl) * plane + bu * cols + bv);
    G re = in ? box[word] : G(0), im = in ? box[word + 1] : G(0);
    for (int first = e0; first < e1; first += BATCH) {
        const int n = min(BATCH, e1 - first);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BATCH / THREADS; ++k) {
            const int i = threadIdx.x + k * THREADS;
            if (i < n) {
                const int s = (int)(__ldg(keys + first + i) & ((1ull << SAMPLE_BITS) - 1));
                sh_s[i] = s;
                sh_du[i] = tu * TU - __ldg(centre + 2 * s);
                sh_dv[i] = tv * TV - __ldg(centre + 2 * s + 1);
#pragma unroll
                for (int b = 0; b < PB; ++b)
#pragma unroll
                    for (int j = 0; j < D; ++j)
                        sh_d[i][b][j] = __ldg(datum + ((i64)s * n_pol + blockIdx.y * PB + b) * D + j);
            } else {
                sh_s[i] = 0;
                sh_du[i] = S;  // covers no cell: du = S + r >= S (-S would cover r >= S when S < TU)
                sh_dv[i] = S;
#pragma unroll
                for (int b = 0; b < PB; ++b)
#pragma unroll
                    for (int j = 0; j < D; ++j) sh_d[i][b][j] = 0.0;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BATCH * (TU + TV) / THREADS; ++k) {
            const int i = threadIdx.x + k * THREADS;
            const int e = i / (TU + TV), j = i - e * (TU + TV);
            double value = 0.0;
            if (e < n) {
                const int d = j < TU ? sh_du[e] + j : sh_dv[e] + (j - TU);
                if ((unsigned)d < (unsigned)S) value = __ldg(kern + (i64)sh_s[e] * 2 * S + (j < TU ? 0 : S) + d);
            }
            if (j < TU) sh_ku[e][j] = value;
            else sh_kv[e][j - TU] = value;
        }
        __syncthreads();
        const int padded = (n + U - 1) / U * U;  // the padding entries cover nothing
        for (int e = 0; e < padded; e += U) {
#pragma unroll
            for (int x = 0; x < U; ++x) {
                const int du = sh_du[e + x] + r, dv = sh_dv[e + x] + q;
                const double dre = sh_d[e + x][pl][0];
                const bool ok = (unsigned)du < (unsigned)S && (unsigned)dv < (unsigned)S && !nan_bits(bits_of(dre));
                const double conv = __dmul_rn(sh_ku[e + x][r], sh_kv[e + x][q]);
                if (do_re) {
                    const G a = add_word(re, __dmul_rn(conv, dre));
                    re = ok ? a : re;
                }
                if (!PSF && do_im) {
                    const G b = add_word(im, __dmul_rn(conv, sh_d[e + x][pl][D - 1]));
                    im = ok ? b : im;
                }
            }
        }
    }
    if (in) {
        if (do_re) {
            box[word] = re;
            if (nan_bits(bits_of(re))) flags[FLAG_NAN] = 1u;
        }
        if (do_im) {
            box[word + 1] = im;
            if (nan_bits(bits_of(im))) flags[FLAG_NAN] = 1u;
        }
    }
}
