// The exact port of pocketfft on the GPU (asp=gpu stage 2): pocketfft's own FFTPACK passes on pocketfft's own plans,
// so that a transform gives the bits of the header the reference transforms with (pocketfft_hdronly.h of
// deconvolvers/aspclean, read through its asp_fft.hpp). The plans, the twiddle tables and the launch schedules are
// made on the host from that header (fast/aspclean/include/pocketfft_plans.hpp). Compiled after the prelude
// cuda/exact_fp.cuh (Device.module(..., prelude="exact_fp.cuh")): CuPy package data, compiled by NVRTC at first use.
//
// Exactness. Every butterfly is the header's sequence of double operations: each +, - and * of the header is one
// __dadd_rn, __dsub_rn or __dmul_rn (rounded to nearest, never fused; NVRTC also gets --fmad=false), with the header's
// order and association; a unary minus of the header is a flip of the sign bit (flip(), on the bits the prelude moves
// by PTX, so never a neg.f64); the pass constants are the doubles that GCC makes of the header's long-double literals
// (as hex literals, which pocketfft_constants writes out for the test against the host's), and the header's forward
// sign flips of the constants are made here at compile time; the twiddles are the host plan's tables. Each pass keeps
// the header's i = 0 branch (no twiddle) apart from the i > 0 one: a (1, 0) twiddle would turn -0 into +0. A NaN's
// bits are not the header's (the GPU's default NaN is not SSE2's); asp=gpu never carries a non-finite value forward.
//
// Part 1, the complex column engine (cfftp::pass_all). The passes pass2/3/4/5/7/8/11, forward and backward, are
// __device__ templates on three functors, so that a caller can fuse its own loads and stores into a pass:
//  * in(j)       the input CC(i, j, k) of the butterfly (i, k), j < ip;
//  * out(j, v)   stores v as its output CH(i, k, j);
//  * wa(x)       its twiddle WA(x, i) (read only when i > 0).
// The thin __global__ kernel pocketfft_col_pass<ip, fwd> runs one pass over the m columns of a C-ordered [n][m]
// complex128 array (element e of column c at e * m + c): one thread per (column, k, i), the column fastest, so that
// adjacent threads read and write adjacent elements. pocketfft_col_final is pass_all's last step: c[i] = ch[i] * fct
// (or the copy when fct is 1), and the length-1 case c[0] *= fct. The schedule (pocketfft_plans::column_schedule) lists
// the launches: the passes in pass_all's order, then the final step, or pass_all's final multiply fused into the last
// pass's stores (the product of the same stored value, so the same bits).

namespace pocketfft_exact {

struct __align__(16) cplx {
    double r, i;
};

__device__ __forceinline__ double add(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ double sub(double a, double b) { return __dsub_rn(a, b); }
__device__ __forceinline__ double mul(double a, double b) { return __dmul_rn(a, b); }
// The header's unary minus: the sign bit flipped (exact for every value; PTX xor.b64, not neg.f64).
__device__ __forceinline__ double flip(double a) { return of_bits(bits_of(a) ^ 0x8000000000000000ull); }
// a + b (S = +1) or a - b (S = -1): the header's "y1*u y2*v" with y2 written +tw or -tw.
template <int S>
__device__ __forceinline__ double pm(double a, double b) {
    return S > 0 ? add(a, b) : sub(a, b);
}

// cmplx<double>: operator+, operator- and operator*(T0) (a product by a real: {r*f, i*f}), as the header's.
__device__ __forceinline__ cplx operator+(cplx a, cplx b) { return {add(a.r, b.r), add(a.i, b.i)}; }
__device__ __forceinline__ cplx operator-(cplx a, cplx b) { return {sub(a.r, b.r), sub(a.i, b.i)}; }
__device__ __forceinline__ cplx times(cplx a, double f) { return {mul(a.r, f), mul(a.i, f)}; }

// PM, PMINPLACE (pocketfft_hdronly.h:309-312).
__device__ __forceinline__ void PM(cplx& a, cplx& b, cplx c, cplx d) {
    a = c + d;
    b = c - d;
}
__device__ __forceinline__ void PMINPLACE(cplx& a, cplx& b) {
    const cplx t = a;
    a = a + b;
    b = t - b;
}
// special_mul<fwd>(v1, v2, res) (:315): v1 times the twiddle v2, conjugated forward.
template <bool FWD>
__device__ __forceinline__ cplx special_mul(cplx v1, cplx v2) {
    return FWD ? cplx{add(mul(v1.r, v2.r), mul(v1.i, v2.i)), sub(mul(v1.i, v2.r), mul(v1.r, v2.i))}
               : cplx{sub(mul(v1.r, v2.r), mul(v1.i, v2.i)), add(mul(v1.r, v2.i), mul(v1.i, v2.r))};
}
// ROTX90<fwd> (:323): forward (r, i) -> (i, -r), backward (r, i) -> (-i, r).
template <bool FWD>
__device__ __forceinline__ void ROTX90(cplx& a) {
    a = FWD ? cplx{a.i, flip(a.r)} : cplx{flip(a.i), a.r};
}

// --------------------------------------------------------------------------------------------- the pass constants
// The doubles GCC makes of the header's T0(...L) literals (pocketfft_plans::pass_constants, by name in comments).
constexpr double kHalf = -0.5;                    // pass3.tw1r
constexpr double kRoot3h = 0x1.bb67ae8584caap-1;  // pass3.tw1i
constexpr double kP5tw1r = 0x1.3c6ef372fe950p-2;
constexpr double kP5tw1i = 0x1.e6f0e134454ffp-1;
constexpr double kP5tw2r = -0x1.9e3779b97f4a8p-1;
constexpr double kP5tw2i = 0x1.2cf2304755a5ep-1;
constexpr double kP7tw1r = 0x1.3f3a0e28bedd1p-1;
constexpr double kP7tw1i = 0x1.904c37505de4bp-1;
constexpr double kP7tw2r = -0x1.c7b90e3024582p-3;
constexpr double kP7tw2i = 0x1.f329c0558e969p-1;
constexpr double kP7tw3r = -0x1.cd4bca9cb5c71p-1;
constexpr double kP7tw3i = 0x1.bc4c04d71abc1p-2;
constexpr double kHsqt2 = 0x1.6a09e667f3bcdp-1;  // pass8.hsqt2 (ROTX45, ROTX135)
constexpr double kP11tw1r = 0x1.aeb8c8764f0bap-1;
constexpr double kP11tw1i = 0x1.14cedf8bb580bp-1;
constexpr double kP11tw2r = 0x1.a9628d9c712b6p-2;
constexpr double kP11tw2i = 0x1.d1bb48eee2c13p-1;
constexpr double kP11tw3r = -0x1.2375f640f44dbp-3;
constexpr double kP11tw3i = 0x1.fac9e043842efp-1;
constexpr double kP11tw4r = -0x1.4f49e7f775887p-1;
constexpr double kP11tw4i = 0x1.82f19bb3a28a1p-1;
constexpr double kP11tw5r = -0x1.eb42a9bcd5057p-1;
constexpr double kP11tw5i = 0x1.207e7fd768dbfp-2;

// The header's (fwd ? -1 : 1) * T0(...): an exact sign flip, made at compile time.
template <bool FWD>
__device__ __forceinline__ constexpr double signed_i(double c) {
    return FWD ? -c : c;
}

// ROTX45<fwd>, ROTX135<fwd> (:1307, :1315).
template <bool FWD>
__device__ __forceinline__ void ROTX45(cplx& a) {
    const double t = a.r;
    if (FWD)
        a = {mul(kHsqt2, add(a.r, a.i)), mul(kHsqt2, sub(a.i, t))};
    else
        a = {mul(kHsqt2, sub(a.r, a.i)), mul(kHsqt2, add(a.i, t))};
}
template <bool FWD>
__device__ __forceinline__ void ROTX135(cplx& a) {
    const double t = a.r;
    if (FWD)
        a = {mul(kHsqt2, sub(a.i, a.r)), mul(kHsqt2, sub(flip(t), a.i))};
    else
        a = {mul(kHsqt2, sub(flip(a.r), a.i)), mul(kHsqt2, sub(t, a.i))};
}

// ------------------------------------------------------------------------------------------- the complex passes
// One butterfly (i, k) of cfftp::passN<fwd> (pocketfft_hdronly.h:1026-1488): first is i == 0, the header's ido == 1
// loop and the first statement block of its ido > 1 loop, which take no twiddle.

// pass2 (:1026)
template <bool FWD, class In, class Out, class Wa>
__device__ __forceinline__ void pass2(bool first, const In& in, const Out& out, const Wa& wa) {
    const cplx c0 = in(0), c1 = in(1);
    out(0, c0 + c1);
    if (first)
        out(1, c0 - c1);
    else
        out(1, special_mul<FWD>(c0 - c1, wa(0)));
}

// pass3 (:1056-1106: POCKETFFT_PREP3, POCKETFFT_PARTSTEP3a/b)
template <bool FWD, class In, class Out, class Wa>
__device__ __forceinline__ void pass3(bool first, const In& in, const Out& out, const Wa& wa) {
    constexpr double tw1r = kHalf, tw1i = signed_i<FWD>(kRoot3h);
    const cplx t0 = in(0);
    cplx t1, t2;
    PM(t1, t2, in(1), in(2));
    out(0, t0 + t1);
    const cplx ca = t0 + times(t1, tw1r);
    const cplx cb = {mul(flip(t2.i), tw1i), mul(t2.r, tw1i)};  // T cb{-t2.i*twi, t2.r*twi}
    if (first) {
        out(1, ca + cb);
        out(2, ca - cb);
    } else {
        out(1, special_mul<FWD>(ca + cb, wa(0)));
        out(2, special_mul<FWD>(ca - cb, wa(1)));
    }
}

// pass4 (:1112)
template <bool FWD, class In, class Out, class Wa>
__device__ __forceinline__ void pass4(bool first, const In& in, const Out& out, const Wa& wa) {
    cplx t1, t2, t3, t4;
    PM(t2, t1, in(0), in(2));
    PM(t3, t4, in(1), in(3));
    ROTX90<FWD>(t4);
    if (first) {
        out(0, t2 + t3);  // PM(CH(0,k,0), CH(0,k,2), t2, t3)
        out(2, t2 - t3);
        out(1, t1 + t4);  // PM(CH(0,k,1), CH(0,k,3), t1, t4)
        out(3, t1 - t4);
    } else {
        out(0, t2 + t3);
        out(1, special_mul<FWD>(t1 + t4, wa(0)));
        out(2, special_mul<FWD>(t2 - t3, wa(1)));
        out(3, special_mul<FWD>(t1 - t4, wa(2)));
    }
}

// POCKETFFT_PARTSTEP5a/b(u1, u2, twar, twbr, +twai, twbi), twbi = +tw (SB = +1) or -tw (SB = -1): cb.i = twai*t4.r
// twbi*t3.r; cb.r = -(twai*t4.i twbi*t3.i).
template <bool FWD, int SB, class Out, class Wa>
__device__ __forceinline__ void step5(bool first, const Out& out, const Wa& wa, int u1, int u2, double twar,
                                      double twbr, double twai, double twbi, cplx t0, cplx t1, cplx t2, cplx t3,
                                      cplx t4) {
    cplx ca, cb;
    ca.r = add(add(t0.r, mul(twar, t1.r)), mul(twbr, t2.r));
    ca.i = add(add(t0.i, mul(twar, t1.i)), mul(twbr, t2.i));
    cb.i = pm<SB>(mul(twai, t4.r), mul(twbi, t3.r));
    cb.r = flip(pm<SB>(mul(twai, t4.i), mul(twbi, t3.i)));
    if (first) {
        out(u1, ca + cb);  // PM(CH(0,k,u1), CH(0,k,u2), ca, cb)
        out(u2, ca - cb);
    } else {
        out(u1, special_mul<FWD>(ca + cb, wa(u1 - 1)));
        out(u2, special_mul<FWD>(ca - cb, wa(u2 - 1)));
    }
}

// pass5 (:1159-1224)
template <bool FWD, class In, class Out, class Wa>
__device__ __forceinline__ void pass5(bool first, const In& in, const Out& out, const Wa& wa) {
    constexpr double tw1r = kP5tw1r, tw1i = signed_i<FWD>(kP5tw1i);
    constexpr double tw2r = kP5tw2r, tw2i = signed_i<FWD>(kP5tw2i);
    const cplx t0 = in(0);
    cplx t1, t2, t3, t4;
    PM(t1, t4, in(1), in(4));
    PM(t2, t3, in(2), in(3));
    out(0, {add(add(t0.r, t1.r), t2.r), add(add(t0.i, t1.i), t2.i)});
    step5<FWD, +1>(first, out, wa, 1, 4, tw1r, tw2r, tw1i, tw2i, t0, t1, t2, t3, t4);  // +tw1i, +tw2i
    step5<FWD, -1>(first, out, wa, 2, 3, tw2r, tw1r, tw2i, tw1i, t0, t1, t2, t3, t4);  // +tw2i, -tw1i
}

// POCKETFFT_PARTSTEP7a0/7(u1, u2, x1, x2, x3, +y1, y2, y3), y2 and y3 of signs S2 and S3.
template <bool FWD, int S2, int S3, class Out, class Wa>
__device__ __forceinline__ void step7(bool first, const Out& out, const Wa& wa, int u1, int u2, double x1, double x2,
                                      double x3, double y1, double y2, double y3, cplx t1, cplx t2, cplx t3, cplx t4,
                                      cplx t5, cplx t6, cplx t7) {
    cplx ca, cb;
    ca.r = add(add(add(t1.r, mul(x1, t2.r)), mul(x2, t3.r)), mul(x3, t4.r));
    ca.i = add(add(add(t1.i, mul(x1, t2.i)), mul(x2, t3.i)), mul(x3, t4.i));
    cb.i = pm<S3>(pm<S2>(mul(y1, t7.r), mul(y2, t6.r)), mul(y3, t5.r));
    cb.r = flip(pm<S3>(pm<S2>(mul(y1, t7.i), mul(y2, t6.i)), mul(y3, t5.i)));
    if (first) {
        out(u1, ca + cb);
        out(u2, ca - cb);
    } else {
        const cplx da = ca + cb, db = ca - cb;  // PM(da, db, ca, cb)
        out(u1, special_mul<FWD>(da, wa(u1 - 1)));
        out(u2, special_mul<FWD>(db, wa(u2 - 1)));
    }
}

// pass7 (:1230-1300)
template <bool FWD, class In, class Out, class Wa>
__device__ __forceinline__ void pass7(bool first, const In& in, const Out& out, const Wa& wa) {
    constexpr double tw1r = kP7tw1r, tw1i = signed_i<FWD>(kP7tw1i);
    constexpr double tw2r = kP7tw2r, tw2i = signed_i<FWD>(kP7tw2i);
    constexpr double tw3r = kP7tw3r, tw3i = signed_i<FWD>(kP7tw3i);
    const cplx t1 = in(0);
    cplx t2, t3, t4, t5, t6, t7;
    PM(t2, t7, in(1), in(6));
    PM(t3, t6, in(2), in(5));
    PM(t4, t5, in(3), in(4));
    out(0, {add(add(add(t1.r, t2.r), t3.r), t4.r), add(add(add(t1.i, t2.i), t3.i), t4.i)});
    // (1,6, tw1r,tw2r,tw3r, +tw1i,+tw2i,+tw3i), (2,5, tw2r,tw3r,tw1r, +tw2i,-tw3i,-tw1i),
    // (3,4, tw3r,tw1r,tw2r, +tw3i,-tw1i,+tw2i)
    step7<FWD, +1, +1>(first, out, wa, 1, 6, tw1r, tw2r, tw3r, tw1i, tw2i, tw3i, t1, t2, t3, t4, t5, t6, t7);
    step7<FWD, -1, -1>(first, out, wa, 2, 5, tw2r, tw3r, tw1r, tw2i, tw3i, tw1i, t1, t2, t3, t4, t5, t6, t7);
    step7<FWD, -1, +1>(first, out, wa, 3, 4, tw3r, tw1r, tw2r, tw3i, tw1i, tw2i, t1, t2, t3, t4, t5, t6, t7);
}

// pass8 (:1324-1406)
template <bool FWD, class In, class Out, class Wa>
__device__ __forceinline__ void pass8(bool first, const In& in, const Out& out, const Wa& wa) {
    cplx a0, a1, a2, a3, a4, a5, a6, a7;
    if (first) {
        PM(a1, a5, in(1), in(5));
        PM(a3, a7, in(3), in(7));
        PMINPLACE(a1, a3);
        ROTX90<FWD>(a3);

        ROTX90<FWD>(a7);
        PMINPLACE(a5, a7);
        ROTX45<FWD>(a5);
        ROTX135<FWD>(a7);

        PM(a0, a4, in(0), in(4));
        PM(a2, a6, in(2), in(6));
        const cplx s02 = a0 + a2, d02 = a0 - a2;
        out(0, s02 + a1);  // PM(CH(0,k,0), CH(0,k,4), a0+a2, a1)
        out(4, s02 - a1);
        out(2, d02 + a3);  // PM(CH(0,k,2), CH(0,k,6), a0-a2, a3)
        out(6, d02 - a3);
        ROTX90<FWD>(a6);
        const cplx s46 = a4 + a6, d46 = a4 - a6;
        out(1, s46 + a5);  // PM(CH(0,k,1), CH(0,k,5), a4+a6, a5)
        out(5, s46 - a5);
        out(3, d46 + a7);  // PM(CH(0,k,3), CH(0,k,7), a4-a6, a7)
        out(7, d46 - a7);
    } else {
        PM(a1, a5, in(1), in(5));
        PM(a3, a7, in(3), in(7));
        ROTX90<FWD>(a7);
        PMINPLACE(a1, a3);
        ROTX90<FWD>(a3);
        PMINPLACE(a5, a7);
        ROTX45<FWD>(a5);
        ROTX135<FWD>(a7);
        PM(a0, a4, in(0), in(4));
        PM(a2, a6, in(2), in(6));
        PMINPLACE(a0, a2);
        out(0, a0 + a1);
        out(4, special_mul<FWD>(a0 - a1, wa(3)));
        out(2, special_mul<FWD>(a2 + a3, wa(1)));
        out(6, special_mul<FWD>(a2 - a3, wa(5)));
        ROTX90<FWD>(a6);
        PMINPLACE(a4, a6);
        out(1, special_mul<FWD>(a4 + a5, wa(0)));
        out(5, special_mul<FWD>(a4 - a5, wa(4)));
        out(3, special_mul<FWD>(a6 + a7, wa(2)));
        out(7, special_mul<FWD>(a6 - a7, wa(6)));
    }
}

// POCKETFFT_PARTSTEP11a0/11(u1, u2, x1..x5, +y1, y2..y5), y2..y5 of signs S2..S5: ca = t1 + t2*x1 + t3*x2 + t4*x3
// + t5*x4 + t6*x5 (complex, left to right); cb.i = y1*t11.r y2*t10.r y3*t9.r y4*t8.r y5*t7.r; cb.r = -(... .i).
template <bool FWD, int S2, int S3, int S4, int S5, class Out, class Wa>
__device__ __forceinline__ void step11(bool first, const Out& out, const Wa& wa, int u1, int u2, double x1, double x2,
                                       double x3, double x4, double x5, double y1, double y2, double y3, double y4,
                                       double y5, const cplx (&t)[12]) {
    cplx ca, cb;
    ca.r = add(add(add(add(add(t[1].r, mul(t[2].r, x1)), mul(t[3].r, x2)), mul(t[4].r, x3)), mul(t[5].r, x4)),
               mul(t[6].r, x5));
    ca.i = add(add(add(add(add(t[1].i, mul(t[2].i, x1)), mul(t[3].i, x2)), mul(t[4].i, x3)), mul(t[5].i, x4)),
               mul(t[6].i, x5));
    cb.i = pm<S5>(pm<S4>(pm<S3>(pm<S2>(mul(y1, t[11].r), mul(y2, t[10].r)), mul(y3, t[9].r)), mul(y4, t[8].r)),
                  mul(y5, t[7].r));
    cb.r = flip(pm<S5>(pm<S4>(pm<S3>(pm<S2>(mul(y1, t[11].i), mul(y2, t[10].i)), mul(y3, t[9].i)), mul(y4, t[8].i)),
                       mul(y5, t[7].i)));
    if (first) {
        out(u1, ca + cb);
        out(u2, ca - cb);
    } else {
        const cplx da = ca + cb, db = ca - cb;
        out(u1, special_mul<FWD>(da, wa(u1 - 1)));
        out(u2, special_mul<FWD>(db, wa(u2 - 1)));
    }
}

// pass11 (:1409-1488); t[1..11] are the header's t1..t11.
template <bool FWD, class In, class Out, class Wa>
__device__ __forceinline__ void pass11(bool first, const In& in, const Out& out, const Wa& wa) {
    constexpr double tw1r = kP11tw1r, tw1i = signed_i<FWD>(kP11tw1i);
    constexpr double tw2r = kP11tw2r, tw2i = signed_i<FWD>(kP11tw2i);
    constexpr double tw3r = kP11tw3r, tw3i = signed_i<FWD>(kP11tw3i);
    constexpr double tw4r = kP11tw4r, tw4i = signed_i<FWD>(kP11tw4i);
    constexpr double tw5r = kP11tw5r, tw5i = signed_i<FWD>(kP11tw5i);
    cplx t[12];  // t[0] is not used
    t[1] = in(0);
    PM(t[2], t[11], in(1), in(10));
    PM(t[3], t[10], in(2), in(9));
    PM(t[4], t[9], in(3), in(8));
    PM(t[5], t[8], in(4), in(7));
    PM(t[6], t[7], in(5), in(6));
    out(0, {add(add(add(add(add(t[1].r, t[2].r), t[3].r), t[4].r), t[5].r), t[6].r),
            add(add(add(add(add(t[1].i, t[2].i), t[3].i), t[4].i), t[5].i), t[6].i)});
    // (1,10, tw1r,tw2r,tw3r,tw4r,tw5r, +tw1i,+tw2i,+tw3i,+tw4i,+tw5i)
    step11<FWD, +1, +1, +1, +1>(first, out, wa, 1, 10, tw1r, tw2r, tw3r, tw4r, tw5r, tw1i, tw2i, tw3i, tw4i, tw5i, t);
    // (2, 9, tw2r,tw4r,tw5r,tw3r,tw1r, +tw2i,+tw4i,-tw5i,-tw3i,-tw1i)
    step11<FWD, +1, -1, -1, -1>(first, out, wa, 2, 9, tw2r, tw4r, tw5r, tw3r, tw1r, tw2i, tw4i, tw5i, tw3i, tw1i, t);
    // (3, 8, tw3r,tw5r,tw2r,tw1r,tw4r, +tw3i,-tw5i,-tw2i,+tw1i,+tw4i)
    step11<FWD, -1, -1, +1, +1>(first, out, wa, 3, 8, tw3r, tw5r, tw2r, tw1r, tw4r, tw3i, tw5i, tw2i, tw1i, tw4i, t);
    // (4, 7, tw4r,tw3r,tw1r,tw5r,tw2r, +tw4i,-tw3i,+tw1i,+tw5i,-tw2i)
    step11<FWD, -1, +1, +1, -1>(first, out, wa, 4, 7, tw4r, tw3r, tw1r, tw5r, tw2r, tw4i, tw3i, tw1i, tw5i, tw2i, t);
    // (5, 6, tw5r,tw1r,tw4r,tw2r,tw3r, +tw5i,-tw1i,+tw4i,-tw2i,+tw3i)
    step11<FWD, -1, +1, -1, +1>(first, out, wa, 5, 6, tw5r, tw1r, tw4r, tw2r, tw3r, tw5i, tw1i, tw4i, tw2i, tw3i, t);
}

// The butterfly of a radix-IP pass (cfftp::pass_all's dispatch on ip; no passg: a factor above 11 stays on the host).
template <int IP, bool FWD, class In, class Out, class Wa>
__device__ __forceinline__ void pass(bool first, const In& in, const Out& out, const Wa& wa) {
    static_assert(IP == 2 || IP == 3 || IP == 4 || IP == 5 || IP == 7 || IP == 8 || IP == 11, "no such pass");
    if constexpr (IP == 2) pass2<FWD>(first, in, out, wa);
    if constexpr (IP == 3) pass3<FWD>(first, in, out, wa);
    if constexpr (IP == 4) pass4<FWD>(first, in, out, wa);
    if constexpr (IP == 5) pass5<FWD>(first, in, out, wa);
    if constexpr (IP == 7) pass7<FWD>(first, in, out, wa);
    if constexpr (IP == 8) pass8<FWD>(first, in, out, wa);
    if constexpr (IP == 11) pass11<FWD>(first, in, out, wa);
}

// ------------------------------------------------------------------------------------------- column functors
__device__ __forceinline__ cplx load_nc(const cplx* p) {
    const double2 v = __ldg(reinterpret_cast<const double2*>(p));
    return {v.x, v.y};
}
__device__ __forceinline__ void store(cplx* p, cplx v) { *reinterpret_cast<double2*>(p) = make_double2(v.r, v.i); }

// CC(i, j, k) = cc[i + ido*(j + ip*k)] of a column: at + j*step, step = ido*m.
struct ColumnIn {
    const cplx* __restrict__ at;
    size_t step;
    __device__ __forceinline__ cplx operator()(int j) const { return load_nc(at + j * step); }
};
// CH(i, k, j) = ch[i + ido*(k + l1*j)] of a column: at + j*step, step = ido*l1*m; scale: the stores are multiplied by
// fct (pass_all's final ch[i]*fct or c[i] *= fct, fused).
struct ColumnOut {
    cplx* __restrict__ at;
    size_t step;
    double fct;
    bool scale;
    __device__ __forceinline__ void operator()(int j, cplx v) const { store(at + j * step, scale ? times(v, fct) : v); }
};
// WA(x, i) = wa[i - 1 + x*(ido - 1)], for i > 0.
struct Twiddles {
    const cplx* __restrict__ at;  // wa + i - 1
    int stride;                   // ido - 1
    __device__ __forceinline__ cplx operator()(int x) const { return load_nc(at + x * stride); }
};

}  // namespace pocketfft_exact

// ------------------------------------------------------------------------------------------- the column kernels
// One pass of radix IP over the m columns of a C-ordered [n][m] complex128 array: cc the pass's input (the header's
// p1), ch its output (p2), wa the factor's twiddles (the plan's complex table at the factor's offset), ido and l1 the
// factor's; thread t is the butterfly (i, k) = ((t / m) % ido, t / m / ido) of column t % m. scale != 0: the stores are
// multiplied by fct (pass_all's final multiply, fused into the last pass when fct != 1).
template <int IP, bool FWD>
__global__ void pocketfft_col_pass(const pocketfft_exact::cplx* __restrict__ cc, pocketfft_exact::cplx* __restrict__ ch,
                                   const pocketfft_exact::cplx* __restrict__ wa, int ido, int l1, int m, double fct,
                                   int scale) {
    using namespace pocketfft_exact;
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)m * l1 * ido) return;
    const int col = (int)(t % m);
    const long long r = t / m;
    const int i = (int)(r % ido), k = (int)(r / ido);
    const size_t mm = (size_t)m;
    const ColumnIn in{cc + ((size_t)i + (size_t)ido * IP * k) * mm + col, (size_t)ido * mm};
    const ColumnOut out{ch + ((size_t)i + (size_t)ido * k) * mm + col, (size_t)ido * l1 * mm, fct, scale != 0};
    const Twiddles tw{i > 0 ? wa + (i - 1) : wa, ido - 1};
    pass<IP, FWD>(i == 0, in, out, tw);
}

// pass_all's last step on count elements: dst[e] = src[e] * fct when scale != 0 (c[i] = ch[i]*fct; the length-1 case
// c[0] *= fct), else the copy. dst may be src.
__global__ void pocketfft_col_final(const pocketfft_exact::cplx* src, pocketfft_exact::cplx* dst, long long count,
                                    double fct, int scale) {
    using namespace pocketfft_exact;
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= count) return;
    const double2 v = *reinterpret_cast<const double2*>(src + e);
    store(dst + e, scale ? times(cplx{v.x, v.y}, fct) : cplx{v.x, v.y});
}

// The pass constants of this file, for the test that they are the host's (pocketfft_plans::kPassConstants): out[0..23)
// = pass3.tw1r, pass3.tw1i, pass5.tw1r, pass5.tw1i, pass5.tw2r, pass5.tw2i, pass7.tw1r, pass7.tw1i, pass7.tw2r,
// pass7.tw2i, pass7.tw3r, pass7.tw3i, pass8.hsqt2, pass11.tw1r, pass11.tw1i, ..., pass11.tw5r, pass11.tw5i.
__global__ void pocketfft_constants(double* out) {
    using namespace pocketfft_exact;
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const double c[] = {kHalf,    kRoot3h,  kP5tw1r,  kP5tw1i,  kP5tw2r,  kP5tw2i,  kP7tw1r,  kP7tw1i,
                        kP7tw2r,  kP7tw2i,  kP7tw3r,  kP7tw3i,  kHsqt2,   kP11tw1r, kP11tw1i, kP11tw2r,
                        kP11tw2i, kP11tw3r, kP11tw3i, kP11tw4r, kP11tw4i, kP11tw5r, kP11tw5i};
    for (int j = 0; j < 23; ++j) out[j] = c[j];
}
