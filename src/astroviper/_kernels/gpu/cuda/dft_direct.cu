// The direct prediction of dft=gpu (astroviper._kernels.gpu.dft): for each sample (u, v, w), the sums over the kept
// pixels of model/n exp(2 pi i turns), turns = (u l + v m) + w (n - 1), with the reference's operations in its order
// (gridders/direct_fourier_transform_cpp/src/direct_fourier_transform.cpp: block_cos_sin, cos_sin_of_turns,
// sum_pixels and dft_predict's loop over the pixels). It is the direct sum: no NUFFT, gridding, w-stacking,
// w-projection or truncated expansion.
//
// It is compiled after the preludes ("exact_fp.cuh", "dft_phasor.cuh"):
// _runtime.Device.module("dft_direct", names, prelude=("exact_fp.cuh", "dft_phasor.cuh")).
// * Each operation is one dft_phasor::mul, add or sub: one IEEE binary64 operation rounded to nearest even, never
//   contracted (_runtime.OPTIONS has --fmad=false), as the reference's build rounds each of its operations once.
// * There is no single-precision operation anywhere, so CuPy's -ftz=true cannot matter.
// * The bits of a number move only through exact_fp.cuh's helpers (bits_of, of_bits, abs_t), which only
//   dft_phasor::cos_sin uses; this file moves none.
// * The constants come only from dft_phasor:: (the reference's literals); this file has none of its own.
//
// dft_direct<NC, CPLX, VAR, W0>: one thread per sample, 32-thread blocks (one warp: the imbalance is at most a warp
// per multiprocessor). The thread loads its NC chains' sums (re, im) from sums[k][h][0..1], walks the kept pixels
// p_begin .. p_end - 1 of the band in order, two pixels a step (their phasors first, then their terms, pixel p's
// before pixel p + 1's), and stores the sums: a launch over a part of the pixels continues the chains exactly (the
// sums are stored and reloaded unchanged). Pixels and values are read by __ldg (every thread of a warp reads the same
// pixel: a broadcast); there is no shared memory and no atomic operation.
// * smp: n x 3, the scaled u, v, w of the samples (scale = RN(f / c), u = RN(uvw0 scale): the host's).
// * px: P x 3, l, m and n - 1 of the band's kept pixels (n - 1 = RN(RN(-r2) / RN(1 + n)): the host's).
// * val: P x NC x (1 + CPLX), model / n of each chain (re, then im when CPLX).
// * sums: n x NC x 2.
// * CPLX false: every referenced imaginary part is +-0 (a real model, or a complex one without imaginary parts).
// * VAR: the cos/sin routine, dft_phasor::cos_sin<VAR> (1: G1, the reference's sequence; 2: G2, its bits).
// * W0: every sample of the launch has w = +-0, so the term w (n - 1), +-0, is left out of the turns (below).
//
// dft_cos_sin_turns<VAR>: the test kernel, out[2 i] and out[2 i + 1] = dft_phasor::cos_sin<VAR>(t[i]).

namespace dft_direct_ops {

using dft_phasor::add;
using dft_phasor::mul;
using dft_phasor::sub;

// A sample's turns at a pixel, as block_cos_sin forms them (u * l + v * m + w * (n - 1), left to right): each
// product and each sum rounded once. With W0 the last product is +-0 (w = +-0, n - 1 finite), which changes the sum
// at most in the sign of a zero, and both zero signs give the phasor (1, +0) (GD4 section 3.3.6): it is left out.
template <bool W0>
__device__ __forceinline__ double turns_at(double u, double v, double w, const double* __restrict__ p) {
    const double l = __ldg(p), m = __ldg(p + 1);
    if (W0) return add(mul(u, l), mul(v, m));
    const double n_minus_one = __ldg(p + 2);
    return add(add(mul(u, l), mul(v, m)), mul(w, n_minus_one));
}

// One pixel's terms added to each chain h in order, as sum_pixels adds them (re[p] += model_re * cos - model_im *
// sin; im[p] += model_re * sin + model_im * cos). Without CPLX the imaginary parts are +-0: the products by them and
// the differences and sums with them are +-0 or leave the other operand unchanged, and a chain that starts at +0.0 is
// never -0, so adding +-0 changes nothing (GD4 section 3.4): re += mr cos, im += mr sin.
template <int NC, bool CPLX>
__device__ __forceinline__ void add_pixel(const double* __restrict__ value, double c, double s, double (&re)[NC],
                                          double (&im)[NC]) {
#pragma unroll
    for (int h = 0; h < NC; ++h) {
        if (CPLX) {
            const double mr = __ldg(value + 2 * h), mi = __ldg(value + 2 * h + 1);
            re[h] = add(re[h], sub(mul(mr, c), mul(mi, s)));
            im[h] = add(im[h], add(mul(mr, s), mul(mi, c)));
        } else {
            const double mr = __ldg(value + h);
            re[h] = add(re[h], mul(mr, c));
            im[h] = add(im[h], mul(mr, s));
        }
    }
}

}  // namespace dft_direct_ops

template <int NC, bool CPLX, int VAR, bool W0>
__global__ void __launch_bounds__(32) dft_direct(const double* __restrict__ smp, long long n,
                                                 const double* __restrict__ px, const double* __restrict__ val,
                                                 long long p_begin, long long p_end, double* __restrict__ sums) {
    const long long k = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (k >= n) return;
    const int width = NC * (CPLX ? 2 : 1);  // values per pixel
    const double u = smp[3 * k], v = smp[3 * k + 1], w = smp[3 * k + 2];
    double re[NC], im[NC];
#pragma unroll
    for (int h = 0; h < NC; ++h) {
        re[h] = sums[(k * NC + h) * 2];
        im[h] = sums[(k * NC + h) * 2 + 1];
    }
    long long p = p_begin;
    for (; p + 1 < p_end; p += 2) {
        double c0, s0, c1, s1;
        dft_phasor::cos_sin<VAR>(dft_direct_ops::turns_at<W0>(u, v, w, px + 3 * p), c0, s0);
        dft_phasor::cos_sin<VAR>(dft_direct_ops::turns_at<W0>(u, v, w, px + 3 * (p + 1)), c1, s1);
        dft_direct_ops::add_pixel<NC, CPLX>(val + p * width, c0, s0, re, im);
        dft_direct_ops::add_pixel<NC, CPLX>(val + (p + 1) * width, c1, s1, re, im);
    }
    if (p < p_end) {
        double c0, s0;
        dft_phasor::cos_sin<VAR>(dft_direct_ops::turns_at<W0>(u, v, w, px + 3 * p), c0, s0);
        dft_direct_ops::add_pixel<NC, CPLX>(val + p * width, c0, s0, re, im);
    }
#pragma unroll
    for (int h = 0; h < NC; ++h) {
        sums[(k * NC + h) * 2] = re[h];
        sums[(k * NC + h) * 2 + 1] = im[h];
    }
}

template <int VAR>
__global__ void dft_cos_sin_turns(const double* t, long long n, double* out) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < n) dft_phasor::cos_sin<VAR>(t[i], out[2 * i], out[2 * i + 1]);
}
