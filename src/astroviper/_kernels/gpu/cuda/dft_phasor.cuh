// The phasors of the exact direct Fourier transform kernels (dft=gpu's prediction, dft_image=gpu's imager), in one
// copy: the second prelude, which astroviper._kernels.gpu._runtime.Device.module(..., prelude=("exact_fp.cuh",
// "dft_phasor.cuh")) puts after cuda/exact_fp.cuh and before a kernel source (CuPy's cache is keyed by the whole text).
//
// The reference (gridders/direct_fourier_transform_cpp/src/direct_fourier_transform.cpp, built with -ffp-contract=off,
// no fast-math, SSE2 only) rounds each of its operations once. Here each operation is one __dmul_rn, __dadd_rn or
// __dsub_rn, never contracted (_runtime.OPTIONS adds --fmad=false); the bits of a number move only through the
// prelude's bits_of and of_bits, and |x| is its abs_t, so that the PTX has no abs.f64 or neg.f64 and nothing that
// NVVM can turn into a float operation (tests/unit/kernels/test_ptx_audit.py audits a probe of every routine here at
// compute_75, 86, 100 and 120; tests/unit/kernels/test_dft_phasor.py compares their bits with the reference's).
//
// In namespace dft_phasor:
// * the reference's constants (kTwoPi, kRoundMagic, the Cephes coefficients kSin0-5 and kCos0-5, the same decimal
//   literals) and kQuarterMagic = 1.5 2^50;
// * mul, add, sub: one IEEE binary64 operation rounded to nearest even;
// * reduce_turns(t): the reference's reduce_turns (main #480), t minus its nearest integer, exactly, for every double:
//   the shift kRoundMagic below 2^51, +-2^52 from 2^51 to 2^52, 0 from 2^52 on, selected on the exponent bits;
// * cos_sin_g1(t, c, s): c = cos(2 pi t), s = sin(2 pi t) by the reference's cos_sin_turns (its cos_sin_of_turns with
//   reduce_turns), its operations in source order (G1); below 2^51 turns that is the default form's 47 operations;
// * cos_sin_g2(t, c, s): G1's bits for every double in 41 operations (G2): one rounding of t to a multiple of 1/4
//   replaces the two reductions, and the quarter-turn rotation selects signs on the bits; |t| >= 2^48, inf and NaN
//   run G1's sequence;
// * cos_sin<VAR>(t, c, s): G1 for VAR 1, G2 for VAR 2;
// * dmul_emu(a, b): __dmul_rn(a, b) bit for bit, the product formed on the integer pipe (four 32 x 32-bit products,
//   rounded to nearest even) for normal operands whose product is normal and finite, and __dmul_rn itself otherwise
//   (a zero, subnormal, infinite or NaN operand, or a product outside the normal range): a speed choice only, for
//   devices whose FP64 rate is a small fraction of their FP32 rate;
// * mulx<E>(a, b): dmul_emu when E, else __dmul_rn;
// * both take an optional third argument, a bool* (nullptr by default, which compiles the stores out): where it
//   points, the routine stores whether the integer pipe formed the product (true only on that branch's return), so
//   that tests/unit/kernels/test_dft_phasor.py sees which branch each call took.
#ifndef ASTROVIPER_DFT_PHASOR_CUH
#define ASTROVIPER_DFT_PHASOR_CUH

#ifndef ASTROVIPER_EXACT_FP_CUH
#error "cuda/dft_phasor.cuh needs cuda/exact_fp.cuh before it: prelude=(\"exact_fp.cuh\", \"dft_phasor.cuh\")"
#endif

namespace dft_phasor {

constexpr double kTwoPi = 6.28318530717958647692528676655900577;
// 1.5 2^52: (x + kRoundMagic) - kRoundMagic is x rounded to the nearest integer (ties to even) for |x| < 2^51.
constexpr double kRoundMagic = 6755399441055744.0;
// 1.5 2^50: (t + kQuarterMagic) - kQuarterMagic is t rounded to a multiple of 1/4 (ties to an even count of quarters)
// for |t| < 2^48, and the low bits of t + kQuarterMagic count the quarters.
constexpr double kQuarterMagic = 1688849860263936.0;
// Cephes sin.c coefficients of sin(x) and cos(x) for |x| <= pi / 4.
constexpr double kSin0 = 1.58962301576546568060E-10;
constexpr double kSin1 = -2.50507477628578072866E-8;
constexpr double kSin2 = 2.75573136213857245213E-6;
constexpr double kSin3 = -1.98412698295895385996E-4;
constexpr double kSin4 = 8.33333333332211858878E-3;
constexpr double kSin5 = -1.66666666666666307295E-1;
constexpr double kCos0 = -1.13585365213876817300E-11;
constexpr double kCos1 = 2.08757008419747316778E-9;
constexpr double kCos2 = -2.75573141792967388112E-7;
constexpr double kCos3 = 2.48015872888517045348E-5;
constexpr double kCos4 = -1.38888888888730564116E-3;
constexpr double kCos5 = 4.16666666666665929218E-2;

__device__ __forceinline__ double mul(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ double add(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ double sub(double a, double b) { return __dsub_rn(a, b); }

__device__ __forceinline__ double round_to_integer(double x) { return sub(add(x, kRoundMagic), kRoundMagic); }

// 2^52: from 2^51 to 2^52 a double is a multiple of 1/2, from 2^52 on an integer.
constexpr double kTwoTo52 = 4503599627370496.0;

// The reference's reduce_turns (main #480): shift = kRoundMagic for |t| < 2^51 (round_to_integer's reduction, the same
// operations), copysign(2^52, t) for 2^51 <= |t| < 2^52, 0 from 2^52 on and for inf and NaN (whose shift the
// reference's comparisons also make 0), then t - ((t + shift) - shift). The magnitude tests are on the exponent bits
// (no float comparison, no abs) and the sign is copied on the bits.
__device__ __forceinline__ double reduce_turns(double turns) {
    const u64 tb = bits_of(turns);
    const unsigned exponent = (unsigned)(tb >> 52) & 0x7ffu;
    const double shift = exponent < 1023u + 51u   ? kRoundMagic
                         : exponent < 1023u + 52u ? of_bits((tb & 0x8000000000000000ull) | bits_of(kTwoTo52))
                                                  : 0.0;
    return sub(turns, sub(add(turns, shift), shift));
}

// G1: the reference's cos_sin_turns (cos_sin_of_turns with reduce_turns), operation for operation.
__device__ __forceinline__ void cos_sin_g1(double turns, double& c, double& s) {
    const double reduced = reduce_turns(turns);
    const double quarter = round_to_integer(mul(4.0, reduced));
    const double x = mul(kTwoPi, sub(reduced, mul(0.25, quarter)));
    const double z = mul(x, x);
    double ps = add(mul(kSin0, z), kSin1);
    ps = add(mul(ps, z), kSin2);
    ps = add(mul(ps, z), kSin3);
    ps = add(mul(ps, z), kSin4);
    ps = add(mul(ps, z), kSin5);
    const double sin_x = add(x, mul(mul(x, z), ps));
    double pc = add(mul(kCos0, z), kCos1);
    pc = add(mul(pc, z), kCos2);
    pc = add(mul(pc, z), kCos3);
    pc = add(mul(pc, z), kCos4);
    pc = add(mul(pc, z), kCos5);
    const double cos_x = add(sub(1.0, mul(0.5, z)), mul(mul(z, z), pc));
    const double abs_quarter = abs_t(quarter);
    const double cos_quarter = sub(1.0, abs_quarter);
    const double sin_quarter = mul(quarter, sub(2.0, abs_quarter));
    c = sub(mul(cos_quarter, cos_x), mul(sin_quarter, sin_x));
    s = add(mul(sin_quarter, cos_x), mul(cos_quarter, sin_x));
}

// G2: G1's bits. For |t| < 2^48, d = RN(t + 1.5 2^50) has an ulp of 1/4, so y = t - (d - 1.5 2^50) is exact and
// equals G1's reduced angle, with the same zero sign; the low bits of d are the quarter count Q = RNE(4 t), whose
// residue mod 4 is G1's quarter q and whose next bit gives G1's zero sign of the sine at a half turn. 0.5 z is the
// exponent decrement of z where that is exact.
__device__ __forceinline__ void cos_sin_g2(double t, double& c, double& s) {
    const unsigned th = (unsigned)(bits_of(t) >> 32);
    if (((th >> 20) & 0x7ffu) >= 1023u + 48u) {
        cos_sin_g1(t, c, s);
        return;
    }
    const double d = add(t, kQuarterMagic);
    const double y = sub(t, sub(d, kQuarterMagic));
    const unsigned lo = (unsigned)bits_of(d);
    const unsigned q4 = lo & 3u, k_odd = (lo >> 2) & 1u;
    const double x = mul(kTwoPi, y);
    const double z = mul(x, x);
    double ps = add(mul(kSin0, z), kSin1);
    ps = add(mul(ps, z), kSin2);
    ps = add(mul(ps, z), kSin3);
    ps = add(mul(ps, z), kSin4);
    ps = add(mul(ps, z), kSin5);
    const double sin_x = add(x, mul(mul(x, z), ps));
    double pc = add(mul(kCos0, z), kCos1);
    pc = add(mul(pc, z), kCos2);
    pc = add(mul(pc, z), kCos3);
    pc = add(mul(pc, z), kCos4);
    pc = add(mul(pc, z), kCos5);
    const u64 zb = bits_of(z);
    const double half_z = (zb >> 52) >= 2ull ? of_bits(zb - (1ull << 52)) : mul(0.5, z);
    const double cos_x = add(sub(1.0, half_z), mul(mul(z, z), pc));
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

template <int VAR>
__device__ __forceinline__ void cos_sin(double t, double& c, double& s) {
    if (VAR == 1) cos_sin_g1(t, c, s);
    else cos_sin_g2(t, c, s);
}

// __dmul_rn on the integer pipe. With e = ea + eb - 1023 in [1, 2044] (normal operands), the 106-bit product of the
// significands comes from four 32 x 32-bit products; it is normalised by its top bit (s = 52 or 53 keeps the
// remainder inside the low word), rounded to nearest even against half, and packed with the sign and the exponent
// (a round-up to 2^53 carries into the exponent by itself), so the result is normal and finite.
__device__ __forceinline__ double dmul_emu(double a, double b, bool* emulated = nullptr) {
    const u64 ua = bits_of(a), ub = bits_of(b);
    const unsigned ha = (unsigned)(ua >> 32), hb = (unsigned)(ub >> 32);
    const int ea = (int)((ha >> 20) & 0x7ffu), eb = (int)((hb >> 20) & 0x7ffu);
    const int e = ea + eb - 1023;
    if ((unsigned)(ea - 1) >= 2046u || (unsigned)(eb - 1) >= 2046u || (unsigned)(e - 1) >= 2044u) {
        if (emulated) *emulated = false;
        return __dmul_rn(a, b);
    }
    const unsigned a1 = (ha & 0xfffffu) | 0x100000u, a0 = (unsigned)ua;
    const unsigned b1 = (hb & 0xfffffu) | 0x100000u, b0 = (unsigned)ub;
    const u64 p00 = (u64)a0 * b0;
    const u64 mid = (u64)a0 * b1 + (u64)a1 * b0;
    const u64 p11 = (u64)a1 * b1;
    const u64 lo = p00 + (mid << 32);
    const u64 hi = p11 + (mid >> 32) + (lo < p00 ? 1ull : 0ull);
    const unsigned top = (unsigned)(hi >> 41);
    const unsigned s = 52u + top;
    u64 m = (hi << (64u - s)) | (lo >> s);
    const u64 rest = lo & ((1ull << s) - 1ull), half = 1ull << (s - 1u);
    m += (rest > half || (rest == half && (m & 1ull))) ? 1ull : 0ull;
    const u64 bits = ((ua ^ ub) & 0x8000000000000000ull) + ((u64)(e + (int)top - 1) << 52) + m;
    if (emulated) *emulated = true;
    return of_bits(bits);
}

template <bool E>
__device__ __forceinline__ double mulx(double a, double b, bool* emulated = nullptr) {
    if (E) return dmul_emu(a, b, emulated);
    if (emulated) *emulated = false;
    return __dmul_rn(a, b);
}

}  // namespace dft_phasor

#endif  // ASTROVIPER_DFT_PHASOR_CUH
