// The direct prediction of dft=gpu (astroviper._kernels.gpu.dft): for each sample (u, v, w), the sums over the kept
// pixels of model/n exp(2 pi i turns), turns = (u l + v m) + w (n - 1), with the reference's operations in its order
// (gridders/direct_fourier_transform/direct_fourier_transform_cpp/src/direct_fourier_transform.cpp: block_cos_sin,
// sum_pixels and dft_predict's loop over the pixels; cos_sin_of_turns of processing_functions/include). It is the
// direct sum: no NUFFT, gridding, w-stacking, w-projection or truncated expansion.
//
// It is compiled after the preludes ("exact_fp.cuh", "dft_phasor.cuh"):
// _runtime.Device.module("dft_direct", names, prelude=("exact_fp.cuh", "dft_phasor.cuh")).
// * Each operation is one dft_phasor::mul, add or sub: one IEEE binary64 operation rounded to nearest even, never
//   contracted (_runtime.OPTIONS has --fmad=false), as the reference's build rounds each of its operations once; or,
//   for the cos/sin's products of the classes that the mask EMU names, dft_phasor::mulx<true>, which is __dmul_rn
//   bit for bit.
// * There is no single-precision operation anywhere, so CuPy's -ftz=true cannot matter.
// * The bits of a number move only through exact_fp.cuh's helpers (bits_of, of_bits, abs_t), which only
//   dft_phasor::cos_sin and its copy below (cos_sin_g1x, cos_sin_g2x) use.
// * The constants come only from dft_phasor:: (the reference's literals), by name; the copy's literals are the
//   prelude's own (4.0, 0.25, 1.0, 2.0, 0.5 and the bit masks), and the rest of this file has none.
//
// dft_direct<NC, CPLX, VAR, W0, EMU>: one thread per sample, 32-thread blocks (one warp: the imbalance is at most a
// warp per multiprocessor). The thread loads its NC chains' sums (re, im) from sums[k][h][0..1], walks the kept pixels
// p_begin .. p_end - 1 of the band in order, two pixels a step (their phasors first, then their terms, pixel p's
// before pixel p + 1's), and stores the sums: a launch over a part of the pixels continues the chains exactly (the
// sums are stored and reloaded unchanged). Pixels and values are read by __ldg (every thread of a warp reads the same
// pixel: a broadcast); there is no shared memory and no atomic operation.
// * smp: n x 3, the scaled u, v, w of the samples (scale = RN(f / c), u = RN(uvw0 scale): the host's).
// * px: P x 3, l, m and n - 1 of the band's kept pixels (n - 1 = RN(RN(-r2) / RN(1 + n)): the host's).
// * val: P x NC x (1 + CPLX), model / n of each chain (re, then im when CPLX).
// * sums: n x NC x 2.
// * CPLX false: every referenced imaginary part is +-0 (a real model, or a complex one without imaginary parts).
// * VAR: the cos/sin routine (1: G1, the reference's sequence; 2: G2, its bits).
// * W0: every sample of the launch has w = +-0, so the term w (n - 1), +-0, is left out of the turns (below).
// * EMU (0-15): the mask of the cos/sin's products formed on the integer pipe (GD4 section 5), a speed choice for
//   devices whose FP64 rate is a small fraction of their FP32 rate: bit 1 the sine's Horner products (kSin0 z, ps z),
//   bit 2 the cosine's (kCos0 z, pc z), bit 4 x z, (x z) ps, z z and (z z) pc, bit 8 2 pi y (G1: kTwoPi (r - 0.25 q))
//   and x x. EMU 0 is dft_phasor::cos_sin<VAR> itself.
//
// dft_cos_sin_turns<VAR, EMU>: the test kernel, out[2 i] and out[2 i + 1] = the cos/sin of t[i] (cos_sin_x<VAR, EMU>).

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

// The cos/sin of the EMU masks: dft_phasor::cos_sin_g1 and cos_sin_g2 line for line, each product of the mask's
// class k (E1, E2, E4, E8: bit k of EMU) formed by mulx<E_k>, which is __dmul_rn bit for bit, so that the bits are
// G1's (the reference's) for every double. These stay mul: the exact products by powers of two (4 r, 0.25 q, G2's
// fallback 0.5 z) and G1's quarter rotation; the turns and the chains are mul too (above). G2's sequence for |t| >=
// 2^48, inf and NaN is the prelude's cos_sin_g1, as in the prelude's G2. tests/unit/kernels/test_dft_gpu.py checks
// the copy against the prelude's text, and its bits against the reference's.
using dft_phasor::cos_sin_g1;
using dft_phasor::kCos0;
using dft_phasor::kCos1;
using dft_phasor::kCos2;
using dft_phasor::kCos3;
using dft_phasor::kCos4;
using dft_phasor::kCos5;
using dft_phasor::kQuarterMagic;
using dft_phasor::kSin0;
using dft_phasor::kSin1;
using dft_phasor::kSin2;
using dft_phasor::kSin3;
using dft_phasor::kSin4;
using dft_phasor::kSin5;
using dft_phasor::kTwoPi;
using dft_phasor::mulx;
using dft_phasor::reduce_turns;
using dft_phasor::round_to_integer;

template <bool E1, bool E2, bool E4, bool E8>
__device__ __forceinline__ void cos_sin_g1x(double turns, double& c, double& s) {
    const double reduced = reduce_turns(turns);
    const double quarter = round_to_integer(mul(4.0, reduced));
    const double x = mulx<E8>(kTwoPi, sub(reduced, mul(0.25, quarter)));
    const double z = mulx<E8>(x, x);
    double ps = add(mulx<E1>(kSin0, z), kSin1);
    ps = add(mulx<E1>(ps, z), kSin2);
    ps = add(mulx<E1>(ps, z), kSin3);
    ps = add(mulx<E1>(ps, z), kSin4);
    ps = add(mulx<E1>(ps, z), kSin5);
    const double sin_x = add(x, mulx<E4>(mulx<E4>(x, z), ps));
    double pc = add(mulx<E2>(kCos0, z), kCos1);
    pc = add(mulx<E2>(pc, z), kCos2);
    pc = add(mulx<E2>(pc, z), kCos3);
    pc = add(mulx<E2>(pc, z), kCos4);
    pc = add(mulx<E2>(pc, z), kCos5);
    const double cos_x = add(sub(1.0, mul(0.5, z)), mulx<E4>(mulx<E4>(z, z), pc));
    const double abs_quarter = abs_t(quarter);
    const double cos_quarter = sub(1.0, abs_quarter);
    const double sin_quarter = mul(quarter, sub(2.0, abs_quarter));
    c = sub(mul(cos_quarter, cos_x), mul(sin_quarter, sin_x));
    s = add(mul(sin_quarter, cos_x), mul(cos_quarter, sin_x));
}

template <bool E1, bool E2, bool E4, bool E8>
__device__ __forceinline__ void cos_sin_g2x(double t, double& c, double& s) {
    const unsigned th = (unsigned)(bits_of(t) >> 32);
    if (((th >> 20) & 0x7ffu) >= 1023u + 48u) {
        cos_sin_g1(t, c, s);
        return;
    }
    const double d = add(t, kQuarterMagic);
    const double y = sub(t, sub(d, kQuarterMagic));
    const unsigned lo = (unsigned)bits_of(d);
    const unsigned q4 = lo & 3u, k_odd = (lo >> 2) & 1u;
    const double x = mulx<E8>(kTwoPi, y);
    const double z = mulx<E8>(x, x);
    double ps = add(mulx<E1>(kSin0, z), kSin1);
    ps = add(mulx<E1>(ps, z), kSin2);
    ps = add(mulx<E1>(ps, z), kSin3);
    ps = add(mulx<E1>(ps, z), kSin4);
    ps = add(mulx<E1>(ps, z), kSin5);
    const double sin_x = add(x, mulx<E4>(mulx<E4>(x, z), ps));
    double pc = add(mulx<E2>(kCos0, z), kCos1);
    pc = add(mulx<E2>(pc, z), kCos2);
    pc = add(mulx<E2>(pc, z), kCos3);
    pc = add(mulx<E2>(pc, z), kCos4);
    pc = add(mulx<E2>(pc, z), kCos5);
    const u64 zb = bits_of(z);
    const double half_z = (zb >> 52) >= 2ull ? of_bits(zb - (1ull << 52)) : mul(0.5, z);
    const double cos_x = add(sub(1.0, half_z), mulx<E4>(mulx<E4>(z, z), pc));
    const u64 SIGN = 0x8000000000000000ull;
    const u64 cb = bits_of(cos_x), sb = bits_of(sin_x);
    const u64 ncb = cb ^ SIGN, nsb = sb ^ SIGN, zsb = sb == 0ull ? 0ull : nsb;
    u64 cr, sr;
    if (q4 == 0u) { cr = cb; sr = sb; }
    else if (q4 == 1u) { cr = zsb; sr = cb; }
    else if (q4 == 3u) { cr = sb; sr = ncb; }
    else { cr = ncb; sr = k_odd ? nsb : zsb; }
    c = of_bits(cr);
    s = of_bits(sr);
}

// The cos/sin of 2 pi t by the variant VAR (1: G1, 2: G2) with the products of the mask EMU on the integer pipe:
// dft_phasor::cos_sin<VAR> itself at EMU 0, else the copy. Every one gives G1's bits.
template <int VAR, int EMU>
__device__ __forceinline__ void cos_sin_x(double t, double& c, double& s) {
    constexpr bool E1 = (EMU & 1) != 0, E2 = (EMU & 2) != 0, E4 = (EMU & 4) != 0, E8 = (EMU & 8) != 0;
    if (EMU == 0) dft_phasor::cos_sin<VAR>(t, c, s);
    else if (VAR == 1) cos_sin_g1x<E1, E2, E4, E8>(t, c, s);
    else cos_sin_g2x<E1, E2, E4, E8>(t, c, s);
}

}  // namespace dft_direct_ops

template <int NC, bool CPLX, int VAR, bool W0, int EMU>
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
        dft_direct_ops::cos_sin_x<VAR, EMU>(dft_direct_ops::turns_at<W0>(u, v, w, px + 3 * p), c0, s0);
        dft_direct_ops::cos_sin_x<VAR, EMU>(dft_direct_ops::turns_at<W0>(u, v, w, px + 3 * (p + 1)), c1, s1);
        dft_direct_ops::add_pixel<NC, CPLX>(val + p * width, c0, s0, re, im);
        dft_direct_ops::add_pixel<NC, CPLX>(val + (p + 1) * width, c1, s1, re, im);
    }
    if (p < p_end) {
        double c0, s0;
        dft_direct_ops::cos_sin_x<VAR, EMU>(dft_direct_ops::turns_at<W0>(u, v, w, px + 3 * p), c0, s0);
        dft_direct_ops::add_pixel<NC, CPLX>(val + p * width, c0, s0, re, im);
    }
#pragma unroll
    for (int h = 0; h < NC; ++h) {
        sums[(k * NC + h) * 2] = re[h];
        sums[(k * NC + h) * 2 + 1] = im[h];
    }
}

template <int VAR, int EMU>
__global__ void dft_cos_sin_turns(const double* t, long long n, double* out) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < n) dft_direct_ops::cos_sin_x<VAR, EMU>(t[i], out[2 * i], out[2 * i + 1]);
}
