// Derived from pocketfft (pocketfft_hdronly.h of processing_functions/include, the header that the reference
// transforms with), whose copyright and licence notice follows:
/*
This file is part of pocketfft.

Copyright (C) 2010-2024 Max-Planck-Society
Copyright (C) 2019-2020 Peter Bell

For the odd-sized DCT-IV transforms:
  Copyright (C) 2003, 2007-14 Matteo Frigo
  Copyright (C) 2003, 2007-14 Massachusetts Institute of Technology

For the prev_good_size search:
  Copyright (C) 2024 Tan Ping Liang, Peter Bell

For the safeguards against integer overflow in good_size search:
  Copyright (C) 2024 Cris Luengo

Authors: Martin Reinecke, Peter Bell

All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.
* Neither the name of the copyright holder nor the names of its contributors may
  be used to endorse or promote products derived from this software without
  specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

// The exact port of pocketfft on the GPU (asp=gpu stage 2): pocketfft's own FFTPACK passes on pocketfft's own plans,
// so that a transform gives the bits of the header the reference transforms with (pocketfft_hdronly.h of
// processing_functions/include, read through fast/aspclean/include/asp_fft.hpp). The plans, the twiddle tables and
// the launch schedules are made on the host from that header (fast/aspclean/include/pocketfft_plans.hpp). Compiled
// after the prelude cuda/exact_fp.cuh (Device.module(..., prelude="exact_fp.cuh")): CuPy package data, compiled by
// NVRTC at first use.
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
//
// Part 2, the real row engine (pocketfft::r2c and pocketfft::c2r of a line: general_r2c / general_c2r around
// rfftp::exec). The passes radf2/3/4/5 (r2hc) and radb2/3/4/5 (hc2r) are the header's, one work item at a time: its
// i = 0 butterfly of a k, its i = ido - 1 one (an even ido), or its pair (i - 1, i) of a k. The generic passes radfg
// and radbg (an odd factor above 5: 7 and 11) are the header's loops, run by the block phase after phase with the
// factor's tws, each sum over j serial in one thread in the header's order; radfg's result stays in the buffer it
// reads (rfftp::exec's extra swap, in the schedule). One block transforms one line (row_r2c, row_c2r: __device__
// templates on a load and a store functor, so that a caller can fuse its own input and consumer): it loads the line
// into the header's line buffer c (copy_input; general_c2r's unpacking in the load), runs the schedule's passes
// between c and the scratch ch with a barrier after each, and stores copy_and_norm's c[i] = fct*p1[i] (or the value
// when fct is 1; c[0] *= fct for a line of length 1) from the result's buffer (general_r2c's packing in the store).
// The kernels pocketfft_row_r2c<shared> and pocketfft_row_c2r<shared> keep the line and its scratch in the block's
// shared memory (16 n bytes), or, the same code, in a global work array of 2 n doubles per block (a ping-pong for
// lines longer than the shared memory holds); a block loops over the lines b + k gridDim.x, so the global layout's
// work is 16 n bytes per block of the grid, not per line. The schedule (pocketfft_plans::row_schedule) gives the
// passes, the result's buffer and the layout.
//
// Part 3, the 2-D transforms of the reference's asp_fft.hpp: rfft2_half (r2c of the rows with fct 1, then the columns
// forward with fct 1) and irfft2_half (the columns backward with fct 1, then c2r of the rows with fct 1/(nx ny)). The
// schedule (pocketfft_plans::grid_schedule) runs a grid as the launches of parts 1 and 2 on three buffers (the
// default), or, only when the caller opts in (allow_block; off by default, slower than the launches on the RTX 3090),
// for a grid whose half spectrum takes at most 48 KiB, in one block (pocketfft_grid_r2c, pocketfft_grid_c2r: the
// spectrum and a work area in shared memory, the same passes by block_columns and the row bodies; no test catches a
// missing barrier of these two kernels on the RTX 3090, so a caller that opts in needs a compute-sanitizer racecheck
// run of them first). Pruning: r2c rows
// whose bits are all +0 (pocketfft_zero_rows' flags, or the caller's) get the zero-row spectrum instead of a transform;
// the c2r rows are limited to the rows the caller reads.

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
// The real passes' constants: the same literals as the complex passes' where the header writes the same decimal.
constexpr double kTaur = kHalf;                     // radf3.taur, radb3.taur
constexpr double kTaui = kRoot3h;                   // radf3.taui, radb3.taui
constexpr double kTaui2 = 2 * kTaui;                // radb3's 2*taui (an exact doubling), radb3.2taui
constexpr double kSqrt2 = 0x1.6a09e667f3bcdp+0;     // radb4.sqrt2
constexpr double kTr11 = kP5tw1r, kTi11 = kP5tw1i;  // radf5/radb5 tr11, ti11
constexpr double kTr12 = kP5tw2r, kTi12 = kP5tw2i;  // radf5/radb5 tr12, ti12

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
// A load through the read-only path (NC: global memory that no thread writes during the kernel), else a plain one
// (shared memory, or what the block itself wrote).
template <bool NC>
__device__ __forceinline__ cplx load_cplx(const cplx* p) {
    if constexpr (NC) return load_nc(p);
    const double2 v = *reinterpret_cast<const double2*>(p);
    return {v.x, v.y};
}

// CC(i, j, k) = cc[i + ido*(j + ip*k)] of a column: at + j*step, step = ido*m.
template <bool NC>
struct ColumnIn {
    const cplx* __restrict__ at;
    size_t step;
    __device__ __forceinline__ cplx operator()(int j) const { return load_cplx<NC>(at + j * step); }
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

// Butterfly t of one pass of radix IP over the m columns of a C-ordered [n][m] array: (i, k) = ((t / m) % ido,
// t / m / ido) of column t % m, from cc (the pass's input, loaded through the read-only path when NC) to ch, with the
// factor's twiddles wa; the stores multiplied by fct when scale.
template <int IP, bool FWD, bool NC>
__device__ __forceinline__ void column_butterfly(long long t, const cplx* cc, cplx* ch, const cplx* wa, int ido,
                                                 int l1, int m, double fct, bool scale) {
    const int col = (int)(t % m);
    const long long r = t / m;
    const int i = (int)(r % ido), k = (int)(r / ido);
    const size_t mm = (size_t)m;
    const ColumnIn<NC> in{cc + ((size_t)i + (size_t)ido * IP * k) * mm + col, (size_t)ido * mm};
    const ColumnOut out{ch + ((size_t)i + (size_t)ido * k) * mm + col, (size_t)ido * l1 * mm, fct, scale};
    const Twiddles tw{i > 0 ? wa + (i - 1) : wa, ido - 1};
    pass<IP, FWD>(i == 0, in, out, tw);
}

// A column schedule (pocketfft_plans::column_schedule, in place) run by the block on m columns in its shared memory:
// the data in `line` (the schedule's buffer 1), the scratch in `scratch` (2); steps its int32 table (kColumnFields per
// launch: ip (0 for the final step), l1, ido, tw, src, dst, scale, items), tw the plan's complex table, a barrier after
// each launch. A launch multiplies by fct when its scale is 2 (always) or 1 and unless_one (the host's fct != 1.).
constexpr int kColumnFields = 8;
template <bool FWD>
__device__ __forceinline__ void block_columns(cplx* line, cplx* scratch, const cplx* tw, const int* steps, int nsteps,
                                              int m, double fct, bool unless_one) {
    for (int s = 0; s < nsteps; ++s) {
        const int* st = steps + kColumnFields * s;
        const int ip = __ldg(st), l1 = __ldg(st + 1), ido = __ldg(st + 2), scale = __ldg(st + 6);
        const cplx* wa = tw + __ldg(st + 3);
        cplx* cc = __ldg(st + 4) == 1 ? line : scratch;
        cplx* ch = __ldg(st + 5) == 1 ? line : scratch;
        const bool flag = scale == 2 || (scale == 1 && unless_one);
        const long long total = (long long)m * __ldg(st + 7);
        for (long long t = threadIdx.x; t < total; t += blockDim.x) {
            if (ip == 0) {  // pass_all's final step: c[i] = ch[i]*fct or the copy; c[0] *= fct (cc may be ch)
                const cplx v = load_cplx<false>(cc + t);
                store(ch + t, flag ? times(v, fct) : v);
            }
            if (ip == 2) column_butterfly<2, FWD, false>(t, cc, ch, wa, ido, l1, m, fct, flag);
            if (ip == 3) column_butterfly<3, FWD, false>(t, cc, ch, wa, ido, l1, m, fct, flag);
            if (ip == 4) column_butterfly<4, FWD, false>(t, cc, ch, wa, ido, l1, m, fct, flag);
            if (ip == 5) column_butterfly<5, FWD, false>(t, cc, ch, wa, ido, l1, m, fct, flag);
            if (ip == 7) column_butterfly<7, FWD, false>(t, cc, ch, wa, ido, l1, m, fct, flag);
            if (ip == 8) column_butterfly<8, FWD, false>(t, cc, ch, wa, ido, l1, m, fct, flag);
            if (ip == 11) column_butterfly<11, FWD, false>(t, cc, ch, wa, ido, l1, m, fct, flag);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------- the real passes
// rfftp's radf2/3/4/5 and radb2/3/4/5 (pocketfft_hdronly.h:1757-2258) on the line buffers cc (read) and ch
// (written), which are never the same; wa the factor's twiddles. Item: one work item of a pass, in the order of the
// schedule's count l1 + (ido even ? l1 : 0) + l1 (ido - 1)/2: part 0 the header's i = 0 statements of k, part 1 its
// i = ido - 1 statements of k (an even ido: radix 2 and 4 only, an odd factor always has an odd ido), part 2 its
// statements of the pair (i - 1, i), i = 2, 4, ..., ido - 1, of k. An item writes only its own elements of ch.
struct Item {
    int part, k, i;
};
__device__ __forceinline__ Item item_of(int w, int ido, int l1) {
    const int last = (ido & 1) == 0 ? l1 : 0;
    if (w < l1) return {0, w, 0};
    if (w < l1 + last) return {1, w - l1, ido - 1};
    const int q = w - l1 - last, per = (ido - 1) >> 1;
    return {2, q / per, 2 + 2 * (q % per)};
}

// PM of reals (:307): a = c + d, b = c - d. MULPM (:1753): a = c*e + d*f, b = c*f - d*e.
__device__ __forceinline__ void PM(double& a, double& b, double c, double d) {
    a = add(c, d);
    b = sub(c, d);
}
__device__ __forceinline__ void MULPM(double& a, double& b, double c, double d, double e, double f) {
    a = add(mul(c, e), mul(d, f));
    b = sub(mul(c, f), mul(d, e));
}
// POCKETFFT_REARRANGE(rx, ix, ry, iy) (:1788).
__device__ __forceinline__ void REARRANGE(double& rx, double& ix, double& ry, double& iy) {
    const double t1 = add(rx, ry), t2 = sub(ry, rx), t3 = add(ix, iy), t4 = sub(ix, iy);
    rx = t1;
    ix = t3;
    ry = t4;
    iy = t2;
}

// The header's accessors: radfN reads CC(a, b, c) = cc[a + ido*(b + l1*c)] and writes CH(a, b, c) = ch[a + ido*(b +
// N*c)]; radbN reads CC(a, b, c) = cc[a + ido*(b + N*c)] and writes CH(a, b, c) = ch[a + ido*(b + l1*c)]; WA(x, i) =
// wa[i + x*(ido - 1)]. The line buffers are plain loads and stores: an earlier pass of the block wrote them.
#define POCKETFFT_EXACT_ACCESSORS(CCB, CHB)                                                          \
    const auto CC = [=](int a, int b, int c) -> double { return cc[a + ido * (b + (CCB) * c)]; };    \
    const auto CH = [=](int a, int b, int c) -> double& { return ch[a + ido * (b + (CHB) * c)]; };   \
    const auto WA = [=](int x, int i) -> double { return __ldg(wa + i + x * (ido - 1)); };           \
    const int k = t.k

// radf2 (:1757)
__device__ __forceinline__ void radf2(const Item& t, int ido, int l1, const double* cc, double* ch, const double* wa) {
    POCKETFFT_EXACT_ACCESSORS(l1, 2);
    if (t.part == 0) {
        PM(CH(0, 0, k), CH(ido - 1, 1, k), CC(0, k, 0), CC(0, k, 1));
    } else if (t.part == 1) {
        CH(0, 1, k) = flip(CC(ido - 1, k, 1));
        CH(ido - 1, 0, k) = CC(ido - 1, k, 0);
    } else {
        const int i = t.i, ic = ido - i;
        double tr2, ti2;
        MULPM(tr2, ti2, WA(0, i - 2), WA(0, i - 1), CC(i - 1, k, 1), CC(i, k, 1));
        PM(CH(i - 1, 0, k), CH(ic - 1, 1, k), CC(i - 1, k, 0), tr2);
        PM(CH(i, 0, k), CH(ic, 1, k), ti2, CC(i, k, 0));
    }
}

// radf3 (:1794)
__device__ __forceinline__ void radf3(const Item& t, int ido, int l1, const double* cc, double* ch, const double* wa) {
    POCKETFFT_EXACT_ACCESSORS(l1, 3);
    constexpr double taur = kTaur, taui = kTaui;
    if (t.part == 0) {
        const double cr2 = add(CC(0, k, 1), CC(0, k, 2));
        CH(0, 0, k) = add(CC(0, k, 0), cr2);
        CH(0, 2, k) = mul(taui, sub(CC(0, k, 2), CC(0, k, 1)));
        CH(ido - 1, 1, k) = add(CC(0, k, 0), mul(taur, cr2));
    } else {
        const int i = t.i, ic = ido - i;
        double di2, di3, dr2, dr3;
        MULPM(dr2, di2, WA(0, i - 2), WA(0, i - 1), CC(i - 1, k, 1), CC(i, k, 1));  // d2=conj(WA0)*CC1
        MULPM(dr3, di3, WA(1, i - 2), WA(1, i - 1), CC(i - 1, k, 2), CC(i, k, 2));  // d3=conj(WA1)*CC2
        REARRANGE(dr2, di2, dr3, di3);
        CH(i - 1, 0, k) = add(CC(i - 1, k, 0), dr2);
        CH(i, 0, k) = add(CC(i, k, 0), di2);
        const double tr2 = add(CC(i - 1, k, 0), mul(taur, dr2));
        const double ti2 = add(CC(i, k, 0), mul(taur, di2));
        const double tr3 = mul(taui, dr3);
        const double ti3 = mul(taui, di3);
        PM(CH(i - 1, 2, k), CH(ic - 1, 1, k), tr2, tr3);
        PM(CH(i, 2, k), CH(ic, 1, k), ti3, ti2);
    }
}

// radf4 (:1833)
__device__ __forceinline__ void radf4(const Item& t, int ido, int l1, const double* cc, double* ch, const double* wa) {
    POCKETFFT_EXACT_ACCESSORS(l1, 4);
    constexpr double hsqt2 = kHsqt2;
    if (t.part == 0) {
        double tr1, tr2;
        PM(tr1, CH(0, 2, k), CC(0, k, 3), CC(0, k, 1));
        PM(tr2, CH(ido - 1, 1, k), CC(0, k, 0), CC(0, k, 2));
        PM(CH(0, 0, k), CH(ido - 1, 3, k), tr2, tr1);
    } else if (t.part == 1) {
        const double ti1 = mul(-hsqt2, add(CC(ido - 1, k, 1), CC(ido - 1, k, 3)));  // -hsqt2*(...)
        const double tr1 = mul(hsqt2, sub(CC(ido - 1, k, 1), CC(ido - 1, k, 3)));
        PM(CH(ido - 1, 0, k), CH(ido - 1, 2, k), CC(ido - 1, k, 0), tr1);
        PM(CH(0, 3, k), CH(0, 1, k), ti1, CC(ido - 1, k, 2));
    } else {
        const int i = t.i, ic = ido - i;
        double ci2, ci3, ci4, cr2, cr3, cr4, ti1, ti2, ti3, ti4, tr1, tr2, tr3, tr4;
        MULPM(cr2, ci2, WA(0, i - 2), WA(0, i - 1), CC(i - 1, k, 1), CC(i, k, 1));
        MULPM(cr3, ci3, WA(1, i - 2), WA(1, i - 1), CC(i - 1, k, 2), CC(i, k, 2));
        MULPM(cr4, ci4, WA(2, i - 2), WA(2, i - 1), CC(i - 1, k, 3), CC(i, k, 3));
        PM(tr1, tr4, cr4, cr2);
        PM(ti1, ti4, ci2, ci4);
        PM(tr2, tr3, CC(i - 1, k, 0), cr3);
        PM(ti2, ti3, CC(i, k, 0), ci3);
        PM(CH(i - 1, 0, k), CH(ic - 1, 3, k), tr2, tr1);
        PM(CH(i, 0, k), CH(ic, 3, k), ti1, ti2);
        PM(CH(i - 1, 2, k), CH(ic - 1, 1, k), tr3, ti4);
        PM(CH(i, 2, k), CH(ic, 1, k), tr4, ti3);
    }
}

// radf5 (:1880)
__device__ __forceinline__ void radf5(const Item& t, int ido, int l1, const double* cc, double* ch, const double* wa) {
    POCKETFFT_EXACT_ACCESSORS(l1, 5);
    constexpr double tr11 = kTr11, ti11 = kTi11, tr12 = kTr12, ti12 = kTi12;
    if (t.part == 0) {
        double cr2, cr3, ci4, ci5;
        PM(cr2, ci5, CC(0, k, 4), CC(0, k, 1));
        PM(cr3, ci4, CC(0, k, 3), CC(0, k, 2));
        CH(0, 0, k) = add(add(CC(0, k, 0), cr2), cr3);
        CH(ido - 1, 1, k) = add(add(CC(0, k, 0), mul(tr11, cr2)), mul(tr12, cr3));
        CH(0, 2, k) = add(mul(ti11, ci5), mul(ti12, ci4));
        CH(ido - 1, 3, k) = add(add(CC(0, k, 0), mul(tr12, cr2)), mul(tr11, cr3));
        CH(0, 4, k) = sub(mul(ti12, ci5), mul(ti11, ci4));
    } else {
        const int i = t.i, ic = ido - i;
        double di2, di3, di4, di5, dr2, dr3, dr4, dr5;
        MULPM(dr2, di2, WA(0, i - 2), WA(0, i - 1), CC(i - 1, k, 1), CC(i, k, 1));
        MULPM(dr3, di3, WA(1, i - 2), WA(1, i - 1), CC(i - 1, k, 2), CC(i, k, 2));
        MULPM(dr4, di4, WA(2, i - 2), WA(2, i - 1), CC(i - 1, k, 3), CC(i, k, 3));
        MULPM(dr5, di5, WA(3, i - 2), WA(3, i - 1), CC(i - 1, k, 4), CC(i, k, 4));
        REARRANGE(dr2, di2, dr5, di5);
        REARRANGE(dr3, di3, dr4, di4);
        CH(i - 1, 0, k) = add(add(CC(i - 1, k, 0), dr2), dr3);
        CH(i, 0, k) = add(add(CC(i, k, 0), di2), di3);
        const double tr2 = add(add(CC(i - 1, k, 0), mul(tr11, dr2)), mul(tr12, dr3));
        const double ti2 = add(add(CC(i, k, 0), mul(tr11, di2)), mul(tr12, di3));
        const double tr3 = add(add(CC(i - 1, k, 0), mul(tr12, dr2)), mul(tr11, dr3));
        const double ti3 = add(add(CC(i, k, 0), mul(tr12, di2)), mul(tr11, di3));
        const double tr5 = add(mul(ti11, dr5), mul(ti12, dr4));
        const double ti5 = add(mul(ti11, di5), mul(ti12, di4));
        const double tr4 = sub(mul(ti12, dr5), mul(ti11, dr4));
        const double ti4 = sub(mul(ti12, di5), mul(ti11, di4));
        PM(CH(i - 1, 2, k), CH(ic - 1, 1, k), tr2, tr5);
        PM(CH(i, 2, k), CH(ic, 1, k), ti5, ti2);
        PM(CH(i - 1, 4, k), CH(ic - 1, 3, k), tr3, tr4);
        PM(CH(i, 4, k), CH(ic, 3, k), ti4, ti3);
    }
}

// radb2 (:2078)
__device__ __forceinline__ void radb2(const Item& t, int ido, int l1, const double* cc, double* ch, const double* wa) {
    POCKETFFT_EXACT_ACCESSORS(2, l1);
    if (t.part == 0) {
        PM(CH(0, k, 0), CH(0, k, 1), CC(0, 0, k), CC(ido - 1, 1, k));
    } else if (t.part == 1) {
        CH(ido - 1, k, 0) = mul(2.0, CC(ido - 1, 0, k));
        CH(ido - 1, k, 1) = mul(-2.0, CC(0, 1, k));
    } else {
        const int i = t.i, ic = ido - i;
        double ti2, tr2;
        PM(CH(i - 1, k, 0), tr2, CC(i - 1, 0, k), CC(ic - 1, 1, k));
        PM(ti2, CH(i, k, 0), CC(i, 0, k), CC(ic, 1, k));
        MULPM(CH(i, k, 1), CH(i - 1, k, 1), WA(0, i - 2), WA(0, i - 1), ti2, tr2);
    }
}

// radb3 (:2108)
__device__ __forceinline__ void radb3(const Item& t, int ido, int l1, const double* cc, double* ch, const double* wa) {
    POCKETFFT_EXACT_ACCESSORS(3, l1);
    constexpr double taur = kTaur, taui = kTaui;
    if (t.part == 0) {
        const double tr2 = mul(2.0, CC(ido - 1, 1, k));
        const double cr2 = add(CC(0, 0, k), mul(taur, tr2));
        CH(0, k, 0) = add(CC(0, 0, k), tr2);
        const double ci3 = mul(kTaui2, CC(0, 2, k));  // 2*taui*CC(0,2,k)
        PM(CH(0, k, 2), CH(0, k, 1), cr2, ci3);
    } else {
        const int i = t.i, ic = ido - i;
        const double tr2 = add(CC(i - 1, 2, k), CC(ic - 1, 1, k));  // t2=CC(I) + conj(CC(ic))
        const double ti2 = sub(CC(i, 2, k), CC(ic, 1, k));
        const double cr2 = add(CC(i - 1, 0, k), mul(taur, tr2));  // c2=CC +taur*t2
        const double ci2 = add(CC(i, 0, k), mul(taur, ti2));
        CH(i - 1, k, 0) = add(CC(i - 1, 0, k), tr2);  // CH=CC+t2
        CH(i, k, 0) = add(CC(i, 0, k), ti2);
        const double cr3 = mul(taui, sub(CC(i - 1, 2, k), CC(ic - 1, 1, k)));  // c3=taui*(CC(i)-conj(CC(ic)))
        const double ci3 = mul(taui, add(CC(i, 2, k), CC(ic, 1, k)));
        double di2, di3, dr2, dr3;
        PM(dr3, dr2, cr2, ci3);  // d2= (cr2-ci3, ci2+cr3) = c2+i*c3
        PM(di2, di3, ci2, cr3);  // d3= (cr2+ci3, ci2-cr3) = c2-i*c3
        MULPM(CH(i, k, 1), CH(i - 1, k, 1), WA(0, i - 2), WA(0, i - 1), di2, dr2);  // ch = WA*d2
        MULPM(CH(i, k, 2), CH(i - 1, k, 2), WA(1, i - 2), WA(1, i - 1), di3, dr3);
    }
}

// radb4 (:2148)
__device__ __forceinline__ void radb4(const Item& t, int ido, int l1, const double* cc, double* ch, const double* wa) {
    POCKETFFT_EXACT_ACCESSORS(4, l1);
    constexpr double sqrt2 = kSqrt2;
    if (t.part == 0) {
        double tr1, tr2;
        PM(tr2, tr1, CC(0, 0, k), CC(ido - 1, 3, k));
        const double tr3 = mul(2.0, CC(ido - 1, 1, k));
        const double tr4 = mul(2.0, CC(0, 2, k));
        PM(CH(0, k, 0), CH(0, k, 2), tr2, tr3);
        PM(CH(0, k, 3), CH(0, k, 1), tr1, tr4);
    } else if (t.part == 1) {
        double tr1, tr2, ti1, ti2;
        PM(ti1, ti2, CC(0, 3, k), CC(0, 1, k));
        PM(tr2, tr1, CC(ido - 1, 0, k), CC(ido - 1, 2, k));
        CH(ido - 1, k, 0) = add(tr2, tr2);
        CH(ido - 1, k, 1) = mul(sqrt2, sub(tr1, ti1));
        CH(ido - 1, k, 2) = add(ti2, ti2);
        CH(ido - 1, k, 3) = mul(-sqrt2, add(tr1, ti1));  // -sqrt2*(...)
    } else {
        const int i = t.i, ic = ido - i;
        double ci2, ci3, ci4, cr2, cr3, cr4, ti1, ti2, ti3, ti4, tr1, tr2, tr3, tr4;
        PM(tr2, tr1, CC(i - 1, 0, k), CC(ic - 1, 3, k));
        PM(ti1, ti2, CC(i, 0, k), CC(ic, 3, k));
        PM(tr4, ti3, CC(i, 2, k), CC(ic, 1, k));
        PM(tr3, ti4, CC(i - 1, 2, k), CC(ic - 1, 1, k));
        PM(CH(i - 1, k, 0), cr3, tr2, tr3);
        PM(CH(i, k, 0), ci3, ti2, ti3);
        PM(cr4, cr2, tr1, tr4);
        PM(ci2, ci4, ti1, ti4);
        MULPM(CH(i, k, 1), CH(i - 1, k, 1), WA(0, i - 2), WA(0, i - 1), ci2, cr2);
        MULPM(CH(i, k, 2), CH(i - 1, k, 2), WA(1, i - 2), WA(1, i - 1), ci3, cr3);
        MULPM(CH(i, k, 3), CH(i - 1, k, 3), WA(2, i - 2), WA(2, i - 1), ci4, cr4);
    }
}

// radb5 (:2200)
__device__ __forceinline__ void radb5(const Item& t, int ido, int l1, const double* cc, double* ch, const double* wa) {
    POCKETFFT_EXACT_ACCESSORS(5, l1);
    constexpr double tr11 = kTr11, ti11 = kTi11, tr12 = kTr12, ti12 = kTi12;
    if (t.part == 0) {
        const double ti5 = add(CC(0, 2, k), CC(0, 2, k));
        const double ti4 = add(CC(0, 4, k), CC(0, 4, k));
        const double tr2 = add(CC(ido - 1, 1, k), CC(ido - 1, 1, k));
        const double tr3 = add(CC(ido - 1, 3, k), CC(ido - 1, 3, k));
        CH(0, k, 0) = add(add(CC(0, 0, k), tr2), tr3);
        const double cr2 = add(add(CC(0, 0, k), mul(tr11, tr2)), mul(tr12, tr3));
        const double cr3 = add(add(CC(0, 0, k), mul(tr12, tr2)), mul(tr11, tr3));
        double ci4, ci5;
        MULPM(ci5, ci4, ti5, ti4, ti11, ti12);
        PM(CH(0, k, 4), CH(0, k, 1), cr2, ci5);
        PM(CH(0, k, 3), CH(0, k, 2), cr3, ci4);
    } else {
        const int i = t.i, ic = ido - i;
        double tr2, tr3, tr4, tr5, ti2, ti3, ti4, ti5;
        PM(tr2, tr5, CC(i - 1, 2, k), CC(ic - 1, 1, k));
        PM(ti5, ti2, CC(i, 2, k), CC(ic, 1, k));
        PM(tr3, tr4, CC(i - 1, 4, k), CC(ic - 1, 3, k));
        PM(ti4, ti3, CC(i, 4, k), CC(ic, 3, k));
        CH(i - 1, k, 0) = add(add(CC(i - 1, 0, k), tr2), tr3);
        CH(i, k, 0) = add(add(CC(i, 0, k), ti2), ti3);
        const double cr2 = add(add(CC(i - 1, 0, k), mul(tr11, tr2)), mul(tr12, tr3));
        const double ci2 = add(add(CC(i, 0, k), mul(tr11, ti2)), mul(tr12, ti3));
        const double cr3 = add(add(CC(i - 1, 0, k), mul(tr12, tr2)), mul(tr11, tr3));
        const double ci3 = add(add(CC(i, 0, k), mul(tr12, ti2)), mul(tr11, ti3));
        double ci4, ci5, cr5, cr4;
        MULPM(cr5, cr4, tr5, tr4, ti11, ti12);
        MULPM(ci5, ci4, ti5, ti4, ti11, ti12);
        double dr2, dr3, dr4, dr5, di2, di3, di4, di5;
        PM(dr4, dr3, cr3, ci4);
        PM(di3, di4, ci3, cr4);
        PM(dr5, dr2, cr2, ci5);
        PM(di2, di5, ci2, cr5);
        MULPM(CH(i, k, 1), CH(i - 1, k, 1), WA(0, i - 2), WA(0, i - 1), di2, dr2);
        MULPM(CH(i, k, 2), CH(i - 1, k, 2), WA(1, i - 2), WA(1, i - 1), di3, dr3);
        MULPM(CH(i, k, 3), CH(i - 1, k, 3), WA(2, i - 2), WA(2, i - 1), di4, dr4);
        MULPM(CH(i, k, 4), CH(i - 1, k, 4), WA(3, i - 2), WA(3, i - 1), di5, dr5);
    }
}

#undef POCKETFFT_EXACT_ACCESSORS

// ------------------------------------------------------------------------------------- the generic real passes
// rfftp's radfg (r2hc) and radbg (hc2r) (pocketfft_hdronly.h:1936-2077, 2259-2392) of an odd factor ip > 5 (7 and 11
// on the device), run by the whole block: the header's loops, phase after phase with a barrier between two phases
// that share an element, each phase's statements spread over the block's threads by work item: one (j, k) of the
// i = 0 statements, one (j, k, pair i, i + 1) of the i > 0 ones (j in [1, ipph), jc = ip - j), one (i, k) of a copy,
// one (ik, l) of the sums over j. Every sum over j is one thread's, serial, in the header's order and grouping. csarr
// is the factor's tws (2 ip doubles: csarr[2m], csarr[2m + 1] = the cosine and sine of 2 pi m / ip), wa its
// twiddles; ido is odd. radfg reads cc, uses ch as its scratch and leaves its result in cc (rfftp::exec's extra
// swap); radbg reads cc, overwrites it as its scratch and leaves its result in ch.

// MPINPLACE (:311): a = a - b, b = a + b (with the old a).
__device__ __forceinline__ void MPINPLACE(double& a, double& b) {
    const double t = a;
    a = sub(a, b);
    b = add(t, b);
}

// The sums over j of radfg's (:1990-2045) and radbg's (:2305-2352) loop over l for one ik: a, b = radfg's
// CH2(ik, l), CH2(ik, lc), or radbg's C2(ik, l), C2(ik, lc), with x(j) the element (ik, j) of the buffer read (radfg's
// C2, radbg's CH2): the first three (two) terms, then the header's steps of four, two and one terms in its order, each
// step's products summed left to right before they are added (CH2(ik,l) += ar1*C2(ik,j) + ar2*C2(ik,j+1) + ...).
// FWD: radfg's angle test iang >= ip, else radbg's iang > ip.
template <bool FWD, class X>
__device__ __forceinline__ void generic_sums(int ip, int l, const double* csarr, const X& x, double& a, double& b) {
    const int ipph = (ip + 1) / 2;
    a = add(add(x(0), mul(__ldg(csarr + 2 * l), x(1))), mul(__ldg(csarr + 4 * l), x(2)));
    b = add(mul(__ldg(csarr + 2 * l + 1), x(ip - 1)), mul(__ldg(csarr + 4 * l + 1), x(ip - 2)));
    int iang = 2 * l;
    const auto angle = [&](double& ar, double& ai) {
        iang += l;
        if (FWD ? iang >= ip : iang > ip) iang -= ip;
        ar = __ldg(csarr + 2 * iang);
        ai = __ldg(csarr + 2 * iang + 1);
    };
    int j = 3, jc = ip - 3;
    for (; j < ipph - 3; j += 4, jc -= 4) {
        double ar1, ai1, ar2, ai2, ar3, ai3, ar4, ai4;
        angle(ar1, ai1);
        angle(ar2, ai2);
        angle(ar3, ai3);
        angle(ar4, ai4);
        a = add(a, add(add(add(mul(ar1, x(j)), mul(ar2, x(j + 1))), mul(ar3, x(j + 2))), mul(ar4, x(j + 3))));
        b = add(b, add(add(add(mul(ai1, x(jc)), mul(ai2, x(jc - 1))), mul(ai3, x(jc - 2))), mul(ai4, x(jc - 3))));
    }
    for (; j < ipph - 1; j += 2, jc -= 2) {
        double ar1, ai1, ar2, ai2;
        angle(ar1, ai1);
        angle(ar2, ai2);
        a = add(a, add(mul(ar1, x(j)), mul(ar2, x(j + 1))));
        b = add(b, add(mul(ai1, x(jc)), mul(ai2, x(jc - 1))));
    }
    for (; j < ipph; ++j, --jc) {
        double ar, ai;
        angle(ar, ai);
        a = add(a, mul(ar, x(j)));
        b = add(b, mul(ai, x(jc)));
    }
}

// The (j, k, p) of a pair item w: p = 0 the i = 0 statements, p > 0 the pair i = 2p - 1, i + 1; per = 1 + (ido-1)/2.
struct PairItem {
    int j, k, p;
};
__device__ __forceinline__ PairItem pair_item(int w, int per, int l1) {
    const int q = w / per;
    return {1 + q / l1, q % l1, w % per};
}

// radfg (:1936)
__device__ __forceinline__ void radfg(int ido, int ip, int l1, double* cc, double* ch, const double* wa,
                                      const double* csarr) {
    const int cdim = ip, ipph = (ip + 1) / 2, idl1 = ido * l1, per = 1 + (ido - 1) / 2, pairs = (ipph - 1) * l1 * per;
    const auto CC = [=](int a, int b, int c) -> double& { return cc[a + ido * (b + cdim * c)]; };
    const auto CH = [=](int a, int b, int c) -> double { return ch[a + ido * (b + l1 * c)]; };
    const auto C1 = [=](int a, int b, int c) -> double& { return cc[a + ido * (b + l1 * c)]; };
    // :1955-1984, in place in cc: the twiddled pairs (ido > 1), and MPINPLACE(C1(0,k,jc), C1(0,k,j)) at i = 0
    for (int w = threadIdx.x; w < pairs; w += blockDim.x) {
        const PairItem t = pair_item(w, per, l1);
        const int j = t.j, jc = ip - j, k = t.k;
        if (t.p == 0) {
            MPINPLACE(C1(0, k, jc), C1(0, k, j));
        } else {
            const int i = 2 * t.p - 1;
            const double* wj = wa + (j - 1) * (ido - 1) + (i - 1);    // wa[idij], idij = is + i - 1
            const double* wjc = wa + (jc - 1) * (ido - 1) + (i - 1);  // wa[idij2]
            const double t1 = C1(i, k, j), t2 = C1(i + 1, k, j), t3 = C1(i, k, jc), t4 = C1(i + 1, k, jc);
            const double x1 = add(mul(__ldg(wj), t1), mul(__ldg(wj + 1), t2));
            const double x2 = sub(mul(__ldg(wj), t2), mul(__ldg(wj + 1), t1));
            const double x3 = add(mul(__ldg(wjc), t3), mul(__ldg(wjc + 1), t4));
            const double x4 = sub(mul(__ldg(wjc), t4), mul(__ldg(wjc + 1), t3));
            PM(C1(i, k, j), C1(i + 1, k, jc), x3, x1);
            PM(C1(i + 1, k, j), C1(i, k, jc), x2, x4);
        }
    }
    __syncthreads();
    // :1990-2051, cc to ch: CH2(ik, l) and CH2(ik, lc) for l in [1, ipph); CH2(ik, 0) = C2(ik, 0) + C2(ik, 1) + ...
    for (int w = threadIdx.x; w < ipph * idl1; w += blockDim.x) {
        const int ik = w % idl1, l = w / idl1;
        const auto x = [=](int j) -> double { return cc[ik + idl1 * j]; };  // C2(ik, j)
        if (l == 0) {
            double v = x(0);
            for (int j = 1; j < ipph; ++j) v = add(v, x(j));
            ch[ik] = v;
        } else {
            double a, b;
            generic_sums<true>(ip, l, csarr, x, a, b);
            ch[ik + idl1 * l] = a;
            ch[ik + idl1 * (ip - l)] = b;
        }
    }
    __syncthreads();
    // :2056-2077, ch to cc: CC(i, 0, k) = CH(i, k, 0); per (j, k) the i = 0 copies, per pair the sums and differences
    for (int w = threadIdx.x; w < idl1 + pairs; w += blockDim.x) {
        if (w < idl1) {
            const int i = w % ido, k = w / ido;
            CC(i, 0, k) = CH(i, k, 0);
            continue;
        }
        const PairItem t = pair_item(w - idl1, per, l1);
        const int j = t.j, jc = ip - j, k = t.k, j2 = 2 * j - 1;
        if (t.p == 0) {
            CC(ido - 1, j2, k) = CH(0, k, j);
            CC(0, j2 + 1, k) = CH(0, k, jc);
        } else {
            const int i = 2 * t.p - 1, ic = ido - i - 2;
            CC(i, j2 + 1, k) = add(CH(i, k, j), CH(i, k, jc));
            CC(ic, j2, k) = sub(CH(i, k, j), CH(i, k, jc));
            CC(i + 1, j2 + 1, k) = add(CH(i + 1, k, j), CH(i + 1, k, jc));
            CC(ic + 1, j2, k) = sub(CH(i + 1, k, jc), CH(i + 1, k, j));
        }
    }
}

// radbg (:2259)
__device__ __forceinline__ void radbg(int ido, int ip, int l1, double* cc, double* ch, const double* wa,
                                      const double* csarr) {
    const int cdim = ip, ipph = (ip + 1) / 2, idl1 = ido * l1, per = 1 + (ido - 1) / 2, pairs = (ipph - 1) * l1 * per;
    const auto CC = [=](int a, int b, int c) -> double { return cc[a + ido * (b + cdim * c)]; };
    const auto CH = [=](int a, int b, int c) -> double& { return ch[a + ido * (b + l1 * c)]; };
    const auto C1 = [=](int a, int b, int c) -> double { return cc[a + ido * (b + l1 * c)]; };
    // :2278-2304, cc to ch: CH(i, k, 0) = CC(i, 0, k); per (j, k) the doubled i = 0 values, per pair its sums
    for (int w = threadIdx.x; w < idl1 + pairs; w += blockDim.x) {
        if (w < idl1) {
            const int i = w % ido, k = w / ido;
            CH(i, k, 0) = CC(i, 0, k);
            continue;
        }
        const PairItem t = pair_item(w - idl1, per, l1);
        const int j = t.j, jc = ip - j, k = t.k, j2 = 2 * j - 1;
        if (t.p == 0) {
            CH(0, k, j) = mul(2.0, CC(ido - 1, j2, k));  // 2*CC(ido-1,j2,k)
            CH(0, k, jc) = mul(2.0, CC(0, j2 + 1, k));
        } else {
            const int i = 2 * t.p - 1, ic = ido - i - 2;
            CH(i, k, j) = add(CC(i, j2 + 1, k), CC(ic, j2, k));
            CH(i, k, jc) = sub(CC(i, j2 + 1, k), CC(ic, j2, k));
            CH(i + 1, k, j) = sub(CC(i + 1, j2 + 1, k), CC(ic + 1, j2, k));
            CH(i + 1, k, jc) = add(CC(i + 1, j2 + 1, k), CC(ic + 1, j2, k));
        }
    }
    __syncthreads();
    // :2305-2352, ch to cc: C2(ik, l) and C2(ik, lc) for l in [1, ipph)
    for (int w = threadIdx.x; w < (ipph - 1) * idl1; w += blockDim.x) {
        const int ik = w % idl1, l = 1 + w / idl1;
        const auto x = [=](int j) -> double { return ch[ik + idl1 * j]; };  // CH2(ik, j)
        double a, b;
        generic_sums<false>(ip, l, csarr, x, a, b);
        cc[ik + idl1 * l] = a;
        cc[ik + idl1 * (ip - l)] = b;
    }
    __syncthreads();
    // :2353-2355, in ch: CH2(ik, 0) += CH2(ik, j) for j in [1, ipph)
    for (int ik = threadIdx.x; ik < idl1; ik += blockDim.x) {
        double v = ch[ik];
        for (int j = 1; j < ipph; ++j) v = add(v, ch[ik + idl1 * j]);
        ch[ik] = v;
    }
    __syncthreads();
    // :2356-2391, cc to ch: per (j, k) PM(CH(0,k,jc), CH(0,k,j), C1(0,k,j), C1(0,k,jc)); per pair its four values,
    // then their twiddles (the header's last loop, over j in [1, ip), multiplies the values the loop before stored:
    // the same products of the same doubles)
    for (int w = threadIdx.x; w < pairs; w += blockDim.x) {
        const PairItem t = pair_item(w, per, l1);
        const int j = t.j, jc = ip - j, k = t.k;
        if (t.p == 0) {
            PM(CH(0, k, jc), CH(0, k, j), C1(0, k, j), C1(0, k, jc));
            continue;
        }
        const int i = 2 * t.p - 1;
        const double rj = sub(C1(i, k, j), C1(i + 1, k, jc));    // CH(i, k, j)
        const double rjc = add(C1(i, k, j), C1(i + 1, k, jc));   // CH(i, k, jc)
        const double ij = add(C1(i + 1, k, j), C1(i, k, jc));    // CH(i + 1, k, j)
        const double ijc = sub(C1(i + 1, k, j), C1(i, k, jc));   // CH(i + 1, k, jc)
        const auto twiddle = [&](int jj, double t1, double t2) {  // t1 = CH(i, k, jj), t2 = CH(i + 1, k, jj)
            const double* wq = wa + (jj - 1) * (ido - 1) + (i - 1);  // wa[idij], idij = is + i - 1
            CH(i, k, jj) = sub(mul(__ldg(wq), t1), mul(__ldg(wq + 1), t2));
            CH(i + 1, k, jj) = add(mul(__ldg(wq), t2), mul(__ldg(wq + 1), t1));
        };
        twiddle(j, rj, ij);
        twiddle(jc, rjc, ijc);
    }
}

// One real pass of radix IP (rfftp::exec's dispatch on ip, radix 2 to 5): the block's threads take its items in turn.
template <int IP, bool FWD>
__device__ __forceinline__ void real_pass(int items, int ido, int l1, const double* cc, double* ch, const double* wa) {
    static_assert(IP == 2 || IP == 3 || IP == 4 || IP == 5, "no such real pass");
    for (int w = threadIdx.x; w < items; w += blockDim.x) {
        const Item t = item_of(w, ido, l1);
        if constexpr (FWD && IP == 2) radf2(t, ido, l1, cc, ch, wa);
        if constexpr (FWD && IP == 3) radf3(t, ido, l1, cc, ch, wa);
        if constexpr (FWD && IP == 4) radf4(t, ido, l1, cc, ch, wa);
        if constexpr (FWD && IP == 5) radf5(t, ido, l1, cc, ch, wa);
        if constexpr (!FWD && IP == 2) radb2(t, ido, l1, cc, ch, wa);
        if constexpr (!FWD && IP == 3) radb3(t, ido, l1, cc, ch, wa);
        if constexpr (!FWD && IP == 4) radb4(t, ido, l1, cc, ch, wa);
        if constexpr (!FWD && IP == 5) radb5(t, ido, l1, cc, ch, wa);
    }
}

// ------------------------------------------------------------------------------------------------- the row bodies
// A row schedule (pocketfft_plans::row_schedule) as a block runs it: tw the plan's real table, steps its step table
// (kRowFields int32 per step: ip, l1, ido, tw, tws, src, dst, items; src and dst the header's cc and ch, 0 the line,
// 1 its scratch; tw and tws offsets in tw; items the work items of a radix 2-5 pass), result the buffer copy_and_norm
// reads, scale whether it multiplies by fct.
constexpr int kRowFields = 8;
struct RowPlan {
    const double* tw;
    const int* steps;
    int nsteps, n, result;
    double fct;
    bool scale;
};

// The passes of rfftp::exec (r2hc: FWD) between the line and its scratch, a barrier after each: radf/radb 2-5 by
// work item, radfg/radbg (ip > 5) by the block in its phases (the step's ip is the same for every thread).
template <bool FWD>
__device__ __forceinline__ void row_passes(double* line, double* scratch, const RowPlan& r) {
    for (int s = 0; s < r.nsteps; ++s) {
        const int* st = r.steps + kRowFields * s;
        const int ip = __ldg(st), l1 = __ldg(st + 1), ido = __ldg(st + 2), items = __ldg(st + 7);
        const double* wa = r.tw + __ldg(st + 3);
        double* cc = __ldg(st + 5) == 0 ? line : scratch;
        double* ch = __ldg(st + 6) == 0 ? line : scratch;
        if (ip == 2) real_pass<2, FWD>(items, ido, l1, cc, ch, wa);
        if (ip == 3) real_pass<3, FWD>(items, ido, l1, cc, ch, wa);
        if (ip == 4) real_pass<4, FWD>(items, ido, l1, cc, ch, wa);
        if (ip == 5) real_pass<5, FWD>(items, ido, l1, cc, ch, wa);
        if (ip > 5) {
            const double* csarr = r.tw + __ldg(st + 4);
            if (FWD)
                radfg(ido, ip, l1, cc, ch, wa, csarr);
            else
                radbg(ido, ip, l1, cc, ch, wa, csarr);
        }
        __syncthreads();
    }
}

// copy_and_norm's value of element e (:2394): fct*p1[e] when scaling, else p1[e] (c[i] *= fct is the same product).
struct Normed {
    const double* p1;
    double fct;
    bool scale;
    __device__ __forceinline__ double operator()(int e) const { return scale ? mul(fct, p1[e]) : p1[e]; }
};

// pocketfft::r2c of one line (general_r2c, forward, around rfftp::exec(r2hc)) by the block: load(e) is element e of
// the input line, store(ii, v) receives element ii of the half spectrum.
template <class Load, class Store>
__device__ __forceinline__ void row_r2c(const Load& load, const Store& store, double* line, double* scratch,
                                        const RowPlan& r) {
    for (int e = threadIdx.x; e < r.n; e += blockDim.x) line[e] = load(e);  // copy_input
    __syncthreads();
    row_passes<true>(line, scratch, r);
    // copy_and_norm, then general_r2c's packing (forward): out[0] = (c[0], 0), out[ii] = (c[2ii - 1], c[2ii]) for
    // 2ii < n, and out[n/2] = (c[n - 1], 0) for an even n.
    const Normed c{r.result == 0 ? line : scratch, r.fct, r.scale};
    const int half = r.n / 2 + 1;
    for (int ii = threadIdx.x; ii < half; ii += blockDim.x) {
        if (ii == 0)
            store(ii, cplx{c(0), 0.0});
        else if (2 * ii < r.n)
            store(ii, cplx{c(2 * ii - 1), c(2 * ii)});
        else
            store(ii, cplx{c(r.n - 1), 0.0});
    }
}

// pocketfft::c2r of one line (general_c2r, backward, around rfftp::exec(hc2r)) by the block: load(ii) is element ii of
// the half spectrum, store(e, v) receives element e of the output line.
template <class Load, class Store>
__device__ __forceinline__ void row_c2r(const Load& load, const Store& store, double* line, double* scratch,
                                        const RowPlan& r) {
    // general_c2r's unpacking (backward): c[0] = in[0].r, (c[2ii - 1], c[2ii]) = in[ii] for 2ii < n, and c[n - 1] =
    // in[n/2].r for an even n.
    const int half = r.n / 2 + 1;
    for (int ii = threadIdx.x; ii < half; ii += blockDim.x) {
        const cplx v = load(ii);
        if (ii == 0) {
            line[0] = v.r;
        } else if (2 * ii < r.n) {
            line[2 * ii - 1] = v.r;
            line[2 * ii] = v.i;
        } else {
            line[r.n - 1] = v.r;
        }
    }
    __syncthreads();
    row_passes<false>(line, scratch, r);
    const Normed c{r.result == 0 ? line : scratch, r.fct, r.scale};  // copy_and_norm, then copy_output
    for (int e = threadIdx.x; e < r.n; e += blockDim.x) store(e, c(e));
}

// The row kernels' functors on C-ordered lines.
struct RealIn {
    const double* __restrict__ at;
    __device__ __forceinline__ double operator()(int e) const { return __ldg(at + e); }
};
struct RealOut {
    double* __restrict__ at;
    __device__ __forceinline__ void operator()(int e, double v) const { at[e] = v; }
};
struct HalfIn {
    const cplx* __restrict__ at;
    __device__ __forceinline__ cplx operator()(int ii) const { return load_nc(at + ii); }
};
struct HalfOut {
    cplx* __restrict__ at;
    __device__ __forceinline__ void operator()(int ii, cplx v) const { store(at + ii, v); }
};
// A half spectrum in the block's shared memory.
struct BlockHalfIn {
    const cplx* at;
    __device__ __forceinline__ cplx operator()(int ii) const { return load_cplx<false>(at + ii); }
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
    column_butterfly<IP, FWD, true>(t, cc, ch, wa, ido, l1, m, fct, scale != 0);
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

// ---------------------------------------------------------------------------------------------- the row kernels
// pocketfft::r2c (forward) of the L = lines lines of a C-ordered [L][n] float64 array into [L][n/2+1] complex128, and
// pocketfft::c2r (backward) of [L][n/2+1] complex128 into [L][n] float64; tw, steps (nsteps of them), result and scale
// from the row schedule, fct the factor. Block b transforms the lines b, b + gridDim.x, b + 2 gridDim.x, ... < L, one
// after another (any grid of at least one block; each line is one block's whole transform, so the bits do not depend
// on the grid), with a barrier between two lines (the next line's loads overwrite the buffers the last one's stores
// read). That barrier is not test-covered: on the RTX 3090 the tests give the same bits with it removed from both
// kernels, so an edit that moves or drops it needs a compute-sanitizer racecheck run of these kernels (with more
// lines than blocks) first. SHARED: the line and its scratch in 16 n bytes of dynamic shared memory; else in work,
// 2 n doubles per block of the grid (block b's line, then its scratch, at 2 n b), which the caller allocates: 16 n
// gridDim.x bytes, so a grid of at most the blocks the device holds at once bounds the work by the device, not by L.
// r2c prunes zero rows: when skip is not null and skip[line] is not 0 (the row's bits are all +0, the caller's flag
// or pocketfft_zero_rows'), the block stores the zero-row spectrum zero (n/2 + 1 values: the r2c of one zero row
// with the same fct, which the caller made with this kernel) instead of transforming the row.
extern __shared__ __align__(16) double pocketfft_row_shared[];

template <bool SHARED>
__global__ void pocketfft_row_r2c(const double* __restrict__ in, pocketfft_exact::cplx* __restrict__ out,
                                  const double* __restrict__ tw, const int* __restrict__ steps, int nsteps, int n,
                                  int lines, int result, double fct, int scale, double* work,
                                  const unsigned char* __restrict__ skip,
                                  const pocketfft_exact::cplx* __restrict__ zero) {
    using namespace pocketfft_exact;
    double* c = SHARED ? pocketfft_row_shared : work + 2 * (size_t)n * blockIdx.x;
    const RowPlan r{tw, steps, nsteps, n, result, fct, scale != 0};
    for (size_t line = blockIdx.x; line < (size_t)lines; line += gridDim.x) {
        if (line != blockIdx.x) __syncthreads();  // the last line's stores have read c
        if (skip != nullptr && __ldg(skip + line) != 0) {
            cplx* o = out + (size_t)(n / 2 + 1) * line;
            for (int ii = threadIdx.x; ii < n / 2 + 1; ii += blockDim.x) store(o + ii, load_nc(zero + ii));
            continue;
        }
        row_r2c(RealIn{in + (size_t)n * line}, HalfOut{out + (size_t)(n / 2 + 1) * line}, c, c + n, r);
    }
}

template <bool SHARED>
__global__ void pocketfft_row_c2r(const pocketfft_exact::cplx* __restrict__ in, double* __restrict__ out,
                                  const double* __restrict__ tw, const int* __restrict__ steps, int nsteps, int n,
                                  int lines, int result, double fct, int scale, double* work) {
    using namespace pocketfft_exact;
    double* c = SHARED ? pocketfft_row_shared : work + 2 * (size_t)n * blockIdx.x;
    const RowPlan r{tw, steps, nsteps, n, result, fct, scale != 0};
    for (size_t line = blockIdx.x; line < (size_t)lines; line += gridDim.x) {
        if (line != blockIdx.x) __syncthreads();  // the last line's stores have read c
        row_c2r(HalfIn{in + (size_t)(n / 2 + 1) * line}, RealOut{out + (size_t)n * line}, c, c + n, r);
    }
}

// ------------------------------------------------------------------------------------------------ the 2-D kernels
// The zero-row test of rfft2_half's pruning: flags[row] = 1 when the bits of every element of the row (of the L =
// gridDim.x rows of a C-ordered [L][n] float64 array) are those of +0, else 0. Integer operations only (a -0 or a
// subnormal is not +0). One block per row.
__global__ void pocketfft_zero_rows(const double* __restrict__ x, int n, unsigned char* __restrict__ flags) {
    const unsigned long long* row = reinterpret_cast<const unsigned long long*>(x) + (size_t)n * blockIdx.x;
    unsigned long long bits = 0;
    for (int e = threadIdx.x; e < n; e += blockDim.x) bits |= __ldg(row + e);
    const int nonzero = __syncthreads_or(bits != 0);
    if (threadIdx.x == 0) flags[blockIdx.x] = nonzero ? 0 : 1;
}

// One block transforms a whole grid in its shared memory (pocketfft_plans::grid_schedule's kGridBlock): the half
// spectrum G ([ny][hx] complex128, hx = nx/2 + 1) and after it a work area W of work doubles (max(2 ny hx, 2 nx)):
// the columns' scratch, and one row's line and scratch at a time.
//  * pocketfft_grid_r2c (aspfft::rfft2_half): each row j in turn r2c'd (the row schedule: rtw, rsteps, rresult, rfct,
//    rscale) from in into G's row j, or, when skip is not null and skip[j] is not 0, G's row j = zero (the zero-row
//    spectrum); then the columns forward in place on G (the column schedule: ctw, csteps, cfct, cunless_one); then G
//    to out.
//  * pocketfft_grid_c2r (aspfft::irfft2_half): in to G, the columns backward in place, then the rows j in [r0, r1)
//    c2r'd from G's row j into out's row j - r0 (the rows' fct 1/(double(nx)*double(ny)) as rfct).
// Opt-in only (allow_block). Their barriers are not test-covered: on the RTX 3090 the tests give the same bits with
// either barrier of pocketfft_grid_c2r (after the spectrum's load, after each row) or the forward's between-rows one
// removed, so a caller that opts in needs a compute-sanitizer racecheck run of these kernels first.
template <bool FWD>
__device__ __forceinline__ void grid_columns(pocketfft_exact::cplx* G, double* W, const pocketfft_exact::cplx* ctw,
                                             const int* csteps, int ncsteps, int hx, double cfct, int cunless_one) {
    pocketfft_exact::block_columns<FWD>(G, reinterpret_cast<pocketfft_exact::cplx*>(W), ctw, csteps, ncsteps, hx, cfct,
                                        cunless_one != 0);
}

__global__ void pocketfft_grid_r2c(const double* __restrict__ in, pocketfft_exact::cplx* __restrict__ out, int nx,
                                   int ny, const double* __restrict__ rtw, const int* __restrict__ rsteps, int nrsteps,
                                   int rresult, double rfct, int rscale, const pocketfft_exact::cplx* __restrict__ ctw,
                                   const int* __restrict__ csteps, int ncsteps, double cfct, int cunless_one,
                                   const unsigned char* __restrict__ skip,
                                   const pocketfft_exact::cplx* __restrict__ zero) {
    using namespace pocketfft_exact;
    const int hx = nx / 2 + 1;
    cplx* G = reinterpret_cast<cplx*>(pocketfft_row_shared);
    double* W = pocketfft_row_shared + 2 * (size_t)ny * hx;
    const RowPlan r{rtw, rsteps, nrsteps, nx, rresult, rfct, rscale != 0};
    for (int j = 0; j < ny; ++j) {
        if (skip != nullptr && __ldg(skip + j) != 0) {
            for (int ii = threadIdx.x; ii < hx; ii += blockDim.x) store(G + (size_t)hx * j + ii, load_nc(zero + ii));
        } else {
            row_r2c(RealIn{in + (size_t)nx * j}, HalfOut{G + (size_t)hx * j}, W, W + nx, r);
        }
        __syncthreads();
    }
    grid_columns<true>(G, W, ctw, csteps, ncsteps, hx, cfct, cunless_one);
    for (int e = threadIdx.x; e < ny * hx; e += blockDim.x) store(out + e, load_cplx<false>(G + e));
}

__global__ void pocketfft_grid_c2r(const pocketfft_exact::cplx* __restrict__ in, double* __restrict__ out, int nx,
                                   int ny, int r0, int r1, const double* __restrict__ rtw,
                                   const int* __restrict__ rsteps, int nrsteps, int rresult, double rfct, int rscale,
                                   const pocketfft_exact::cplx* __restrict__ ctw, const int* __restrict__ csteps,
                                   int ncsteps, double cfct, int cunless_one) {
    using namespace pocketfft_exact;
    const int hx = nx / 2 + 1;
    cplx* G = reinterpret_cast<cplx*>(pocketfft_row_shared);
    double* W = pocketfft_row_shared + 2 * (size_t)ny * hx;
    for (int e = threadIdx.x; e < ny * hx; e += blockDim.x) store(G + e, load_nc(in + e));
    __syncthreads();
    grid_columns<false>(G, W, ctw, csteps, ncsteps, hx, cfct, cunless_one);
    const RowPlan r{rtw, rsteps, nrsteps, nx, rresult, rfct, rscale != 0};
    for (int j = r0; j < r1; ++j) {
        row_c2r(BlockHalfIn{G + (size_t)hx * j}, RealOut{out + (size_t)nx * (j - r0)}, W, W + nx, r);
        __syncthreads();
    }
}

// The pass constants of this file, for the test that they are the host's (pocketfft_plans::kPassConstants), in its
// order: out[0..38) = pass3.tw1r, pass3.tw1i, pass5.tw1r, ..., pass11.tw5i, radf3.taur, radf3.taui, radf4.hsqt2,
// radf5.tr11, radf5.ti11, radf5.tr12, radf5.ti12, radb3.taur, radb3.taui, radb3.2taui, radb4.sqrt2, radb5.tr11,
// radb5.ti11, radb5.tr12, radb5.ti12.
__global__ void pocketfft_constants(double* out) {
    using namespace pocketfft_exact;
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const double c[] = {kHalf,    kRoot3h,  kP5tw1r,  kP5tw1i,  kP5tw2r,  kP5tw2i,  kP7tw1r,  kP7tw1i,
                        kP7tw2r,  kP7tw2i,  kP7tw3r,  kP7tw3i,  kHsqt2,   kP11tw1r, kP11tw1i, kP11tw2r,
                        kP11tw2i, kP11tw3r, kP11tw3i, kP11tw4r, kP11tw4i, kP11tw5r, kP11tw5i, kTaur,
                        kTaui,    kHsqt2,   kTr11,    kTi11,    kTr12,    kTi12,    kTaur,    kTaui,
                        kTaui2,   kSqrt2,   kTr11,    kTi11,    kTr12,    kTi12};
    for (int j = 0; j < 38; ++j) out[j] = c[j];
}
