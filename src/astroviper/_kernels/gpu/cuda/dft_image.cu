// dft_image=gpu: the direct Fourier transform imager (dft_image, dft_image_uv_sampling) on the GPU, with the exact w
// term. Compiled after the preludes cuda/exact_fp.cuh and cuda/dft_phasor.cuh (prelude=("exact_fp.cuh",
// "dft_phasor.cuh")), so that every operation below is one IEEE binary64 operation rounded to nearest even
// (__dmul_rn, __dadd_rn, __dsub_rn, or dft_phasor::dmul_emu, which is __dmul_rn bit for bit), never contracted
// (_runtime.OPTIONS adds --fmad=false), and the bits of a number move only through bits_of/of_bits (|x| is abs_t).
// There is no float32 operation, no shared memory, no atomic and no communication between threads, so the bits do not
// depend on the launch sizes (tests/unit/kernels/test_ptx_audit.py audits the PTX at compute_75, 86, 100 and 120).
//
// The arithmetic is that of the reference imager (gridders/direct_fourier_transform/direct_fourier_transform_cpp,
// direct_fourier_transform.cpp:322-458, built with -ffp-contract=off, no fast-math, SSE2 only), its small-angle tiles
// evaluated in the one mode this
// build has, "core" (BUILT_MODE "P" of astroviper._kernels.gpu.dft_image, the small-angle mode P of dft_image=fast's
// engine IR): for each (pixel, chain, part) one sequential sum from +0 over the plane's stored samples in stored order,
// each term evaluated by the path that the reference's own test gives its (sample, reference tile):
//   path 0 (w == 0):     c = ca cv - sa sv, s = ca sv + sa cv, the product of the row and column phasors
//                        cos_sin_of_turns(u l_i) and cos_sin_of_turns(v m_j) (cpp:384-401);
//   path 1 (fl(|fl(2 pi w)| max|n - 1|) <= 2^-7 over the tile, the reference's small-angle tile): path 0's c and s
//                        rotated by (cw, sw) = cos_sin_of_turns(fl(w (n - 1))), by the reduction-free core of
//                        cos_sin_of_turns, which is that function bit for bit on |t| <= 1/8 turn (|t| < 2^-7 / (2 pi)
//                        here): c' = c cw - s sw, s' = c sw + s cw (the reference's rotation, cpp:405-412). This is
//                        the reference's arithmetic with its truncated series replaced by the reference's own
//                        cos_sin_of_turns of the w term: no expansion in w anywhere;
//   path 2 (otherwise):  (c, s) = cos_sin_of_turns(((u l_i) + (v m_j)) + (w (n - 1))) (cpp:414-424);
// then per chain, with the chain's stored value (re, im): acc_re += (re c) + (im s), acc_im += (im c) - (re s) for a
// complex image, acc_re += re c for the uv sampling (accumulate_sample, cpp:104-133). The host forms the samples, n and
// n - 1 per pixel, the tiles and their max |n - 1|, and the write (image += narrow(n acc) per visibility polarization
// in order).
//
// Templates: NC (1-4) chains a launch; CPLX (a complex image: the imaginary sums too); NCOMP (2: dft_image's weighted
// visibilities, 1: the uv sampling's weights); VAR (the cos/sin of turns: 1 = G1, the reference's sequence; 2 = G2,
// the same bits in fewer operations, cuda/dft_phasor.cuh); EMU, a mask of the products that dmul_emu forms on the
// integer pipe (1: the row x column product, 2: the real part's accumulation products, 4: the imaginary part's, 8:
// the w term's core and rotation), a speed choice for devices whose FP64 rate is a small fraction of their FP32 rate.
// No template changes a bit.

typedef long long i64;

namespace dft_image {

using dft_phasor::add;
using dft_phasor::mul;
using dft_phasor::mulx;
using dft_phasor::sub;

// The reference's tile test (cpp:378-382, its kSmallAngle = 2^-7): which of its three evaluations the w term of a
// sample takes over a tile, given the tile's max |n - 1|. It selects bits, so it is the reference's predicate on the
// reference's operands: w == 0 (-0 too) -> 0; fl(|fl(2 pi w)| max) <= 2^-7 -> 1; else 2.
constexpr double kTileTest = 0.0078125;

__device__ __forceinline__ unsigned char w_path(double w, double tile_max) {
    if (w == 0.0) return 0;
    return le(mul(abs_t(mul(dft_phasor::kTwoPi, w)), tile_max), kTileTest) ? 1 : 2;
}

// cos(2 pi t) and sin(2 pi t) for |t| <= 1/8 turn: dft_phasor::cos_sin_g1 (the reference's cos_sin_of_turns) without
// its reductions, which are exact no-ops there (round_to_integer(t) = +0, so the reduced angle is t; the quarter is +0,
// so the rotation multiplies by 1 and +0, which keeps cos_x, and sin_x, never -0 here). The Cephes polynomials are
// cos_sin_g1's, operation for operation; E: the products by dmul_emu.
template <bool E>
__device__ __forceinline__ void core_cos_sin(double t, double& c, double& s) {
    using namespace dft_phasor;
    const double x = mulx<E>(kTwoPi, t);
    const double z = mulx<E>(x, x);
    double ps = add(mulx<E>(kSin0, z), kSin1);
    ps = add(mulx<E>(ps, z), kSin2);
    ps = add(mulx<E>(ps, z), kSin3);
    ps = add(mulx<E>(ps, z), kSin4);
    ps = add(mulx<E>(ps, z), kSin5);
    double pc = add(mulx<E>(kCos0, z), kCos1);
    pc = add(mulx<E>(pc, z), kCos2);
    pc = add(mulx<E>(pc, z), kCos3);
    pc = add(mulx<E>(pc, z), kCos4);
    pc = add(mulx<E>(pc, z), kCos5);
    s = add(x, mulx<E>(mulx<E>(x, z), ps));
    c = add(sub(1.0, mulx<E>(0.5, z)), mulx<E>(mulx<E>(z, z), pc));
}

// One term of one sample k at one pixel, added to the NC chains of the pixel.
template <int NC, bool CPLX, int NCOMP, int VAR, int EMU>
__device__ __forceinline__ void image_term(i64 k, int il, int j, int tile, double li, double mj, double nm1, int n_lb,
                                           int n_m, int n_tb, const unsigned char* __restrict__ paths,
                                           const double* __restrict__ smp, const double* __restrict__ val,
                                           const double* __restrict__ ru, const double* __restrict__ rv, double* are,
                                           double* aim) {
    constexpr bool E1 = (EMU & 1) != 0, E2 = (EMU & 2) != 0, E4 = (EMU & 4) != 0, E8 = (EMU & 8) != 0;
    const int path = __ldg(paths + k * n_tb + tile);
    double c, s;
    if (path != 2) {
        const double ca = __ldg(ru + (k * n_lb + il) * 2), sa = __ldg(ru + (k * n_lb + il) * 2 + 1);
        const double cv = __ldg(rv + (k * n_m + j) * 2), sv = __ldg(rv + (k * n_m + j) * 2 + 1);
        c = sub(mulx<E1>(ca, cv), mulx<E1>(sa, sv));
        s = (NCOMP == 2 || path == 1) ? add(mulx<E1>(ca, sv), mulx<E1>(sa, cv)) : 0.0;
        if (path == 1) {
            double cw, sw;
            core_cos_sin<E8>(mulx<E8>(__ldg(smp + 3 * k + 2), nm1), cw, sw);
            const double c1 = sub(mulx<E8>(c, cw), mulx<E8>(s, sw));
            const double s1 = add(mulx<E8>(c, sw), mulx<E8>(s, cw));
            c = c1;
            s = s1;
        }
    } else {
        const double u = __ldg(smp + 3 * k), v = __ldg(smp + 3 * k + 1), w = __ldg(smp + 3 * k + 2);
        dft_phasor::cos_sin<VAR>(add(add(mul(u, li), mul(v, mj)), mul(w, nm1)), c, s);
    }
    const double* vk = val + k * (NC * NCOMP);
#pragma unroll
    for (int h = 0; h < NC; ++h) {
        if (NCOMP == 2) {
            const double re = __ldg(vk + 2 * h), im = __ldg(vk + 2 * h + 1);
            are[h] = add(are[h], add(mulx<E2>(re, c), mulx<E2>(im, s)));
            if (CPLX) aim[h] = add(aim[h], sub(mulx<E4>(im, c), mulx<E4>(re, s)));
        } else {
            are[h] = add(are[h], mulx<E2>(__ldg(vk + h), c));
        }
    }
}

}  // namespace dft_image

// The row (a = u, x = l of the band's rows) or column (a = v, x = m) phasors of a block of samples:
// out[k][i] = cos_sin_of_turns(a[k * stride] x[i]) as (cos, sin), for k < n_s and i < n_x.
template <int VAR>
__global__ void dft_image_axis(const double* __restrict__ a, int stride, i64 n_s, const double* __restrict__ x, int n_x,
                               double* __restrict__ out) {
    const i64 t = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (t >= n_s * n_x) return;
    const i64 k = t / n_x;
    const int i = (int)(t - k * n_x);
    double c, s;
    dft_phasor::cos_sin<VAR>(dft_phasor::mul(a[k * stride], x[i]), c, s);
    out[2 * t] = c;
    out[2 * t + 1] = s;
}

// The path of each (sample, tile of the band) of a block of samples: out[k][t] = w_path(w_k, tile_max[t]), with smp
// the samples as (u, v, w) triples.
__global__ void dft_image_paths(const double* __restrict__ smp, i64 n_s, const double* __restrict__ tile_max, int n_tb,
                                unsigned char* __restrict__ out) {
    const i64 t = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (t >= n_s * n_tb) return;
    const i64 k = t / n_tb;
    out[t] = dft_image::w_path(smp[3 * k + 2], tile_max[t - k * n_tb]);
}

// One launch over a block of n_s samples: one thread per pixel of the band's pixel list (tile-major: the band's
// reference tiles in the reference's order, each tile's pixels row by row), whose NC chains are loaded from
// acc[q][NC][P] (P = 2 parts, re and im, for a complex image; P = 1, re, for a real image and the uv sampling, which
// have no imaginary sums), take the block's samples in stored order (four straight-line terms a step, so that the next
// samples' loads issue early; each chain still adds in stored order) and are stored back. pix_i, pix_j: the pixel's
// image row and column; pix_t: its tile in the band; r0: the band's first row (ru holds its n_lb rows).
template <int NC, bool CPLX, int NCOMP, int VAR, int EMU>
__global__ void __launch_bounds__(64)
    dft_image_px(const int* __restrict__ pix_i, const int* __restrict__ pix_j, const int* __restrict__ pix_t, i64 n_px,
                 const double* __restrict__ nm1_px, const double* __restrict__ l, const double* __restrict__ m, int r0,
                 int n_lb, int n_m, const unsigned char* __restrict__ paths, int n_tb, const double* __restrict__ smp,
                 const double* __restrict__ val, const double* __restrict__ ru, const double* __restrict__ rv, i64 n_s,
                 double* __restrict__ acc) {
    const i64 q = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (q >= n_px) return;
    const int i = pix_i[q], j = pix_j[q], tile = pix_t[q], il = i - r0;
    const double li = l[i], mj = m[j], nm1 = nm1_px[q];
    constexpr int P = CPLX ? 2 : 1;
    double are[NC], aim[NC];
#pragma unroll
    for (int h = 0; h < NC; ++h) {
        are[h] = acc[(q * NC + h) * P];
        aim[h] = CPLX ? acc[(q * NC + h) * P + 1] : 0.0;  // unused without CPLX
    }
    i64 k = 0;
    for (; k + 4 <= n_s; k += 4) {
#pragma unroll
        for (int d = 0; d < 4; ++d)
            dft_image::image_term<NC, CPLX, NCOMP, VAR, EMU>(k + d, il, j, tile, li, mj, nm1, n_lb, n_m, n_tb, paths,
                                                             smp, val, ru, rv, are, aim);
    }
    for (; k < n_s; ++k)
        dft_image::image_term<NC, CPLX, NCOMP, VAR, EMU>(k, il, j, tile, li, mj, nm1, n_lb, n_m, n_tb, paths, smp, val,
                                                         ru, rv, are, aim);
#pragma unroll
    for (int h = 0; h < NC; ++h) {
        acc[(q * NC + h) * P] = are[h];
        if (CPLX) acc[(q * NC + h) * P + 1] = aim[h];
    }
}

// Test kernels: out[2i], out[2i + 1] = the cosine and sine of the turns t[i] by cos_sin<VAR> (dft_image_cos_sin), or
// by the core of path 1 (dft_image_core, for |t| <= 1/8; E: by dmul_emu).
template <int VAR>
__global__ void dft_image_cos_sin(const double* __restrict__ t, i64 n, double* __restrict__ out) {
    const i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (i < n) dft_phasor::cos_sin<VAR>(t[i], out[2 * i], out[2 * i + 1]);
}

template <bool E>
__global__ void dft_image_core(const double* __restrict__ t, i64 n, double* __restrict__ out) {
    const i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (i < n) dft_image::core_cos_sin<E>(t[i], out[2 * i], out[2 * i + 1]);
}
