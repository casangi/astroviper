#pragma once

// Derived from pocketfft (pocketfft_hdronly.h of deconvolvers/aspclean, the
// header that the reference transforms with), whose copyright and licence
// notice follows:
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

// pocketfft's 1-D plans, made on the host for the exact port of pocketfft on
// the GPU (asp=gpu stage 2, gpu/cuda/pocketfft_exact.cu): everything the
// header computes before it transforms a line, so that a device pass can run
// the header's expressions on the header's values. The header is the one the
// reference transforms with, pocketfft_hdronly.h of deconvolvers/aspclean,
// read through the reference's asp_fft.hpp (so with its POCKETFFT_CACHE_SIZE,
// as every other unit of the module sees it). Only its public parts are used;
// nothing private is read (no '#define private public'), and each rule below
// is the header's own, with its line:
//  * the choice of pocketfft_c (2655) and pocketfft_r (2692): FFTPACK (cfftp,
//    rfftp) or Bluestein, with util::largest_prime_factor, util::cost_guess
//    and util::good_size_cmplx (405-479);
//  * the factors of cfftp::factorize (1659: 8s, 4s, a 2 swapped to the front,
//    then the odd factors) and rfftp::factorize (2460: 4s, a 2 to the front,
//    the odd factors), in the header's order, with each factor's l1 and ido;
//  * the twiddle tables of cfftp::comp_twiddle (1696) and rfftp::comp_twiddle
//    (2494) index for index, from sincos_2pibyn<double> (329), so from the
//    same libm calls, products and roundings: per factor (ip - 1)(ido - 1)
//    twiddles (a real plan's last factor has none), and the tws of passg
//    (complex factors above 11: ip values) and of radfg/radbg (real factors
//    above 5: 2 ip values); table sizes as twsize() (1682, 2481). A real
//    factor with an even ido leaves the last of its ido - 1 slots per j
//    unset in the header (never read by radf/radb); it is +0 here;
//  * the pass constants: the header's literals, its long-double ones
//    converted to double by this compiler as T0(...L) in the header (GCC
//    rounds the decimal to long double, then to double; hsqt2 =
//    0x1.6a09e667f3bcdp-1);
//  * the order of execution of cfftp::pass_all (1606) and rfftp::exec (2411):
//    complex factors in order (both directions); real forward (r2hc) factors
//    in reverse, real backward (hc2r) in order; with the buffer each pass
//    reads and the one its result is in (0 the line, the header's c; 1 its
//    scratch, ch). passg and radfg leave their result in the buffer they read
//    (exec's extra swap); radbg does not. The result's buffer is the one the
//    final copy reads: pass_all's c[i] = ch[i]*fct (or a copy when fct is 1),
//    rfftp's copy_and_norm c[i] = fct*p1[i]; a result already in the line is
//    multiplied in place when fct is not 1; a line of length 1 is c[0]*=fct
//    whatever fct;
//  * supported: the plan runs on the device, it is FFTPACK with every factor
//    at most 11 (passes 2, 3, 4, 5, 7, 8, 11; radf/radb 2, 3, 4, 5 and
//    radfg/radbg for 7 and 11): the 11-smooth lengths, none of which takes
//    Bluestein. Other lines stay on the host;
//  * the launch schedules of the device's complex column engine
//    (column_schedule), of its real row engine (row_schedule) and of its 2-D
//    transforms (grid_schedule), at the end.
// The device transforms are tested bit for bit against the header's own
// (tests/unit/kernels/test_pocketfft_gpu.py, T14-T15), which proves these
// tables bit for bit.

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "asp_fft.hpp"

namespace pocketfft_plans {

namespace pd = pocketfft::detail;

// ---------------------------------------------------------------------------
// The pass constants, as the header writes them. A complex pass's imaginary
// constants (tw*i) are multiplied by (fwd ? -1 : 1) in the header, an exact
// sign flip; radb3 multiplies by 2*taui, which the header's expression
// 2*taui*CC(...) forms first (an exact doubling).
// ---------------------------------------------------------------------------
namespace pass_constants {
// pass3 (1077)
inline constexpr double pass3_tw1r = -0.5;
inline constexpr double pass3_tw1i = double(0.8660254037844386467637231707529362L);
// pass5 (1190)
inline constexpr double pass5_tw1r = double(0.3090169943749474241022934171828191L);
inline constexpr double pass5_tw1i = double(0.9510565162951535721164393333793821L);
inline constexpr double pass5_tw2r = double(-0.8090169943749474241022934171828191L);
inline constexpr double pass5_tw2i = double(0.5877852522924731291687059546390728L);
// pass7 (1261)
inline constexpr double pass7_tw1r = double(0.6234898018587335305250048840042398L);
inline constexpr double pass7_tw1i = double(0.7818314824680298087084445266740578L);
inline constexpr double pass7_tw2r = double(-0.2225209339563144042889025644967948L);
inline constexpr double pass7_tw2i = double(0.9749279121818236070181316829939312L);
inline constexpr double pass7_tw3r = double(-0.9009688679024191262361023195074451L);
inline constexpr double pass7_tw3i = double(0.433883739117558120475768332848359L);
// pass8's ROTX45 and ROTX135 (1307, 1315)
inline constexpr double pass8_hsqt2 = double(0.707106781186547524400844362104849L);
// pass11 (1441)
inline constexpr double pass11_tw1r = double(0.8412535328311811688618116489193677L);
inline constexpr double pass11_tw1i = double(0.5406408174555975821076359543186917L);
inline constexpr double pass11_tw2r = double(0.4154150130018864255292741492296232L);
inline constexpr double pass11_tw2i = double(0.9096319953545183714117153830790285L);
inline constexpr double pass11_tw3r = double(-0.1423148382732851404437926686163697L);
inline constexpr double pass11_tw3i = double(0.9898214418809327323760920377767188L);
inline constexpr double pass11_tw4r = double(-0.6548607339452850640569250724662936L);
inline constexpr double pass11_tw4i = double(0.7557495743542582837740358439723444L);
inline constexpr double pass11_tw5r = double(-0.9594929736144973898903680570663277L);
inline constexpr double pass11_tw5i = double(0.2817325568414296977114179153466169L);
// radf3 (1798)
inline constexpr double radf3_taur = -0.5;
inline constexpr double radf3_taui = double(0.8660254037844386467637231707529362L);
// radf4 (1837)
inline constexpr double radf4_hsqt2 = double(0.707106781186547524400844362104849L);
// radf5 (1884)
inline constexpr double radf5_tr11 = double(0.3090169943749474241022934171828191L);
inline constexpr double radf5_ti11 = double(0.9510565162951535721164393333793821L);
inline constexpr double radf5_tr12 = double(-0.8090169943749474241022934171828191L);
inline constexpr double radf5_ti12 = double(0.5877852522924731291687059546390728L);
// radb3 (2112); 2*taui as its ci3 = 2*taui*CC(0,2,k) forms it
inline constexpr double radb3_taur = -0.5;
inline constexpr double radb3_taui = double(0.8660254037844386467637231707529362L);
inline constexpr double radb3_2taui = 2 * radb3_taui;
// radb4 (2152)
inline constexpr double radb4_sqrt2 = double(1.414213562373095048801688724209698L);
// radb5 (2204)
inline constexpr double radb5_tr11 = double(0.3090169943749474241022934171828191L);
inline constexpr double radb5_ti11 = double(0.9510565162951535721164393333793821L);
inline constexpr double radb5_tr12 = double(-0.8090169943749474241022934171828191L);
inline constexpr double radb5_ti12 = double(0.5877852522924731291687059546390728L);
}  // namespace pass_constants

struct PassConstant {
    const char* name;
    double value;
};

// Every pass constant by name ("<pass>.<constant>").
inline constexpr PassConstant kPassConstants[] = {
    {"pass3.tw1r", pass_constants::pass3_tw1r},
    {"pass3.tw1i", pass_constants::pass3_tw1i},
    {"pass5.tw1r", pass_constants::pass5_tw1r},
    {"pass5.tw1i", pass_constants::pass5_tw1i},
    {"pass5.tw2r", pass_constants::pass5_tw2r},
    {"pass5.tw2i", pass_constants::pass5_tw2i},
    {"pass7.tw1r", pass_constants::pass7_tw1r},
    {"pass7.tw1i", pass_constants::pass7_tw1i},
    {"pass7.tw2r", pass_constants::pass7_tw2r},
    {"pass7.tw2i", pass_constants::pass7_tw2i},
    {"pass7.tw3r", pass_constants::pass7_tw3r},
    {"pass7.tw3i", pass_constants::pass7_tw3i},
    {"pass8.hsqt2", pass_constants::pass8_hsqt2},
    {"pass11.tw1r", pass_constants::pass11_tw1r},
    {"pass11.tw1i", pass_constants::pass11_tw1i},
    {"pass11.tw2r", pass_constants::pass11_tw2r},
    {"pass11.tw2i", pass_constants::pass11_tw2i},
    {"pass11.tw3r", pass_constants::pass11_tw3r},
    {"pass11.tw3i", pass_constants::pass11_tw3i},
    {"pass11.tw4r", pass_constants::pass11_tw4r},
    {"pass11.tw4i", pass_constants::pass11_tw4i},
    {"pass11.tw5r", pass_constants::pass11_tw5r},
    {"pass11.tw5i", pass_constants::pass11_tw5i},
    {"radf3.taur", pass_constants::radf3_taur},
    {"radf3.taui", pass_constants::radf3_taui},
    {"radf4.hsqt2", pass_constants::radf4_hsqt2},
    {"radf5.tr11", pass_constants::radf5_tr11},
    {"radf5.ti11", pass_constants::radf5_ti11},
    {"radf5.tr12", pass_constants::radf5_tr12},
    {"radf5.ti12", pass_constants::radf5_ti12},
    {"radb3.taur", pass_constants::radb3_taur},
    {"radb3.taui", pass_constants::radb3_taui},
    {"radb3.2taui", pass_constants::radb3_2taui},
    {"radb4.sqrt2", pass_constants::radb4_sqrt2},
    {"radb5.tr11", pass_constants::radb5_tr11},
    {"radb5.ti11", pass_constants::radb5_ti11},
    {"radb5.tr12", pass_constants::radb5_tr12},
    {"radb5.ti12", pass_constants::radb5_ti12},
};

// ---------------------------------------------------------------------------
// Plans
// ---------------------------------------------------------------------------

// One factor of an FFTPACK plan, in the header's fact[] order. Offsets and
// counts are in items of the plan's table (complex twiddles for cfftp, doubles
// for rfftp). A factor without twiddles or tws has count 0.
struct Factor {
    std::size_t ip = 0, l1 = 0, ido = 0;
    std::size_t tw = 0, tw_count = 0;
    std::size_t tws = 0, tws_count = 0;
};

// Buffers of an execution: the line itself (the header's c) and its scratch
// (ch, the header's arr<T> ch(length)).
inline constexpr int kLine = 0;
inline constexpr int kScratch = 1;

// One pass: factor `factor` of the plan reads buffer `in`; its result is in
// buffer `out` (the other buffer, but `in` itself for passg and radfg).
struct Step {
    std::size_t factor = 0;
    int in = kLine, out = kLine;
};

// The passes of one direction in the order they run, and the buffer the
// result is in before the final copy and scaling.
struct Execution {
    std::vector<Step> steps;
    int result = kLine;
};

struct Plan {
    std::size_t n = 0;
    bool real = false;
    bool bluestein = false;        // pocketfft_c/pocketfft_r take fftblue
    std::size_t bluestein_n2 = 0;  // its length, good_size_cmplx(2n - 1)
    std::vector<Factor> factors;   // FFTPACK plans (none for n = 1)
    std::size_t twsize = 0;        // the header's twsize(), in table items
    // The twiddle table: rfftp's mem (doubles), or cfftp's mem as (re, im)
    // pairs (2 twsize doubles).
    std::vector<double> table;
    Execution forward, backward;  // complex: both pass_all; real: r2hc, hc2r
    bool supported = false;
};

// Whether a factor has a pass of its own in the header: cfftp passes 2, 3, 4,
// 5, 7, 8 and 11 (passg otherwise); rfftp radf/radb 2, 3, 4 and 5 (radfg and
// radbg otherwise).
inline bool hardcoded(std::size_t ip, bool real) {
    if (real) return ip == 2 || ip == 3 || ip == 4 || ip == 5;
    return ip == 2 || ip == 3 || ip == 4 || ip == 5 || ip == 7 || ip == 8 || ip == 11;
}

// pocketfft_c / pocketfft_r: whether a line of length n takes Bluestein.
inline bool takes_bluestein(std::size_t n, bool real) {
    if (n == 0) throw std::runtime_error("zero-length FFT requested");
    std::size_t tmp = (n < 50) ? 0 : pd::util::largest_prime_factor(n);
    if (tmp * tmp <= n) return false;
    double comp1 = real ? 0.5 * pd::util::cost_guess(n) : pd::util::cost_guess(n);
    double comp2 = 2 * pd::util::cost_guess(pd::util::good_size_cmplx(2 * n - 1));
    comp2 *= 1.5; /* the header's fudge factor */
    return comp2 < comp1;
}

// cfftp::factorize / rfftp::factorize (none for n = 1: the constructors return
// before factorizing).
inline std::vector<std::size_t> factorize(std::size_t n, bool real) {
    std::vector<std::size_t> fact;
    if (n <= 1) return fact;
    std::size_t len = n;
    if (!real)
        while ((len & 7) == 0) {
            fact.push_back(8);
            len >>= 3;
        }
    while ((len & 3) == 0) {
        fact.push_back(4);
        len >>= 2;
    }
    if ((len & 1) == 0) {
        len >>= 1;
        // factor 2 should be at the front of the factor list
        fact.push_back(2);
        std::swap(fact[0], fact.back());
    }
    for (std::size_t divisor = 3; divisor * divisor <= len; divisor += 2)
        while ((len % divisor) == 0) {
            fact.push_back(divisor);
            len /= divisor;
        }
    if (len > 1) fact.push_back(len);
    return fact;
}

namespace detail {

// cfftp::comp_twiddle, index for index; table = (re, im) pairs.
inline void complex_twiddles(Plan& p) {
    pd::sincos_2pibyn<double> twiddle(p.n);
    std::size_t l1 = 1, memofs = 0;
    for (Factor& f : p.factors) {
        const std::size_t ip = f.ip, ido = f.ido;
        f.tw = memofs;
        f.tw_count = (ip - 1) * (ido - 1);
        memofs += f.tw_count;
        for (std::size_t j = 1; j < ip; ++j)
            for (std::size_t i = 1; i < ido; ++i) {
                const pd::cmplx<double> w = twiddle[j * l1 * i];
                const std::size_t at = f.tw + (j - 1) * (ido - 1) + i - 1;
                p.table[2 * at] = w.r;
                p.table[2 * at + 1] = w.i;
            }
        f.tws = memofs;
        if (ip > 11) {
            f.tws_count = ip;
            memofs += ip;
            for (std::size_t j = 0; j < ip; ++j) {
                const pd::cmplx<double> w = twiddle[j * l1 * ido];
                p.table[2 * (f.tws + j)] = w.r;
                p.table[2 * (f.tws + j) + 1] = w.i;
            }
        }
        l1 *= ip;
    }
}

// rfftp::comp_twiddle, index for index.
inline void real_twiddles(Plan& p) {
    pd::sincos_2pibyn<double> twid(p.n);
    const std::size_t length = p.n;
    std::size_t l1 = 1, ptr = 0;
    for (std::size_t k = 0; k < p.factors.size(); ++k) {
        Factor& f = p.factors[k];
        const std::size_t ip = f.ip, ido = f.ido;
        f.tw = ptr;
        if (k < p.factors.size() - 1) {  // last factor doesn't need twiddles
            f.tw_count = (ip - 1) * (ido - 1);
            ptr += f.tw_count;
            double* tw = p.table.data() + f.tw;
            for (std::size_t j = 1; j < ip; ++j)
                for (std::size_t i = 1; i <= (ido - 1) / 2; ++i) {
                    tw[(j - 1) * (ido - 1) + 2 * i - 2] = twid[j * l1 * i].r;
                    tw[(j - 1) * (ido - 1) + 2 * i - 1] = twid[j * l1 * i].i;
                }
        }
        f.tws = ptr;
        if (ip > 5) {  // special factors required by *g functions
            f.tws_count = 2 * ip;
            double* tws = p.table.data() + ptr;
            ptr += 2 * ip;
            tws[0] = 1.;
            tws[1] = 0.;
            for (std::size_t i = 2, ic = 2 * ip - 2; i <= ic; i += 2, ic -= 2) {
                tws[i] = twid[i / 2 * (length / ip)].r;
                tws[i + 1] = twid[i / 2 * (length / ip)].i;
                tws[ic] = twid[i / 2 * (length / ip)].r;
                tws[ic + 1] = -twid[i / 2 * (length / ip)].i;
            }
        }
        l1 *= ip;
    }
}

// The buffer logic of cfftp::pass_all (forward = true or false alike) and of
// rfftp::exec (forward = r2hc).
inline Execution execution(const Plan& p, bool forward) {
    Execution e;
    const std::size_t nf = p.factors.size();
    int p1 = kLine, p2 = kScratch;
    for (std::size_t k1 = 0; k1 < nf; ++k1) {
        const std::size_t k = (p.real && forward) ? nf - k1 - 1 : k1;
        Step s;
        s.factor = k;
        s.in = p1;
        // passg (complex) and radfg (real forward) swap p1 and p2 once more:
        // their result is in the buffer they read.
        const bool extra_swap = !hardcoded(p.factors[k].ip, p.real) && (!p.real || forward);
        if (!extra_swap) std::swap(p1, p2);
        s.out = p1;
        e.steps.push_back(s);
    }
    e.result = p1;
    return e;
}

}  // namespace detail

// The plan pocketfft makes for a line of length n (real: pocketfft_r, else
// pocketfft_c).
inline Plan make_plan(std::size_t n, bool real) {
    Plan p;
    p.n = n;
    p.real = real;
    p.bluestein = takes_bluestein(n, real);
    if (p.bluestein) {
        p.bluestein_n2 = pd::util::good_size_cmplx(n * 2 - 1);
        return p;
    }
    std::size_t l1 = 1;
    for (std::size_t ip : factorize(n, real)) {
        Factor f;
        f.ip = ip;
        f.l1 = l1;
        f.ido = n / (l1 * ip);
        p.factors.push_back(f);
        l1 *= ip;
    }
    // twsize()
    for (const Factor& f : p.factors) {
        p.twsize += (f.ip - 1) * (f.ido - 1);
        if (real ? f.ip > 5 : f.ip > 11) p.twsize += real ? 2 * f.ip : f.ip;
    }
    p.table.assign(real ? p.twsize : 2 * p.twsize, 0.0);
    if (!p.factors.empty()) {  // n = 1: the constructors make no table
        if (real)
            detail::real_twiddles(p);
        else
            detail::complex_twiddles(p);
    }
    p.forward = detail::execution(p, true);
    p.backward = detail::execution(p, false);
    p.supported = true;
    for (const Factor& f : p.factors)
        if (f.ip > 11) p.supported = false;
    return p;
}

// ---------------------------------------------------------------------------
// The column schedule of the complex engine (gpu/cuda/pocketfft_exact.cu,
// part 1): the kernel launches that transform the m columns of a C-ordered
// [n][m] complex128 array (element e of column c at e * m + c) as
// cfftp::pass_all transforms a line (forward or backward, with a factor fct),
// the same launches for every m. The test executor
// (tests/unit/kernels/pocketfft_exact_driver.py) and asp=gpu's C++ executor
// run them as listed, each launch over m * items threads.
//  * A pass: pocketfft_col_pass<ip, fwd> reads the buffer src and writes the
//    buffer dst (never src), with the factor's ip, l1, ido and twiddles (at
//    offset tw of the plan's complex table).
//  * The final step: pocketfft_col_final, dst = src * fct, or the copy.
//  * scale: whether a launch multiplies what it stores by fct. kScaleUnlessOne
//    is pass_all's final ch[i]*fct and c[i] *= fct, done when fct != 1 (the
//    executor tests fct != 1. as the header does); kScaleAlways is the length-1
//    case, c[0] *= fct whatever fct. On the last pass it multiplies the value
//    that the pass would store, which is the value pass_all multiplies: the
//    same bits.
// Out of place (in_place false), the input buffer kColumnsIn is read, never
// written: the passes alternate between kColumnsOut and kColumnsScratch so that
// the last one writes kColumnsOut, and the final multiply is fused into it; a
// length-1 line is one final step from kColumnsIn to kColumnsOut. In place,
// the data are in kColumnsOut and the passes use the header's own buffers (the
// line kColumnsOut, its scratch kColumnsScratch, Plan::forward/backward); a
// result left in the scratch is copied back by the final step (c[i] =
// ch[i]*fct or the copy), one in the line gets the multiply fused into the
// last pass; a length-1 line is the final step in place.
// Only supported plans have a schedule (std::invalid_argument otherwise: the
// line stays on the host).
// ---------------------------------------------------------------------------

inline constexpr int kColumnsIn = 0;
inline constexpr int kColumnsOut = 1;
inline constexpr int kColumnsScratch = 2;

inline constexpr int kScaleNever = 0;
inline constexpr int kScaleUnlessOne = 1;
inline constexpr int kScaleAlways = 2;

inline constexpr std::size_t kComplexPasses[] = {2, 3, 4, 5, 7, 8, 11};
inline constexpr const char* kColumnFinalKernel = "pocketfft_col_final";

// The name expression of a pass kernel of pocketfft_exact.cu.
inline std::string column_pass_kernel(std::size_t ip, bool forward) {
    return "pocketfft_col_pass<" + std::to_string(ip) + ", " + (forward ? "true" : "false") + ">";
}

// Every kernel of the column engine: the passes forward, then backward, then
// the final step.
inline std::vector<std::string> column_kernels() {
    std::vector<std::string> names;
    for (bool forward : {true, false})
        for (std::size_t ip : kComplexPasses) names.push_back(column_pass_kernel(ip, forward));
    names.push_back(kColumnFinalKernel);
    return names;
}

struct ColumnLaunch {
    std::string kernel;      // the name expression
    std::size_t factor = 0;  // a pass: its factor in Plan::factors; the final step: factors.size()
    std::size_t ip = 0, l1 = 0, ido = 0, tw = 0;  // a pass's factor (0 for the final step)
    int src = kColumnsIn, dst = kColumnsOut;
    int scale = kScaleNever;
    std::size_t items = 0;  // threads per column: l1 * ido for a pass, n for the final step
};

struct ColumnSchedule {
    std::size_t n = 0;
    bool forward = true, in_place = false;
    bool uses_scratch = false;
    std::vector<ColumnLaunch> launches;
};

inline ColumnSchedule column_schedule(const Plan& p, bool forward, bool in_place) {
    if (p.real) throw std::invalid_argument("a column schedule needs a complex (cfftp) plan");
    if (!p.supported)
        throw std::invalid_argument("no column schedule for length " + std::to_string(p.n) +
                                    ": its plan is not FFTPACK with factors of at most 11 (host only)");
    ColumnSchedule s;
    s.n = p.n;
    s.forward = forward;
    s.in_place = in_place;
    const Execution& e = forward ? p.forward : p.backward;
    const std::size_t count = e.steps.size();
    auto pass = [&](std::size_t k, int src, int dst, int scale) {
        const Factor& f = p.factors[e.steps[k].factor];
        ColumnLaunch l;
        l.kernel = column_pass_kernel(f.ip, forward);
        l.factor = e.steps[k].factor;
        l.ip = f.ip;
        l.l1 = f.l1;
        l.ido = f.ido;
        l.tw = f.tw;
        l.src = src;
        l.dst = dst;
        l.scale = scale;
        l.items = f.l1 * f.ido;
        s.launches.push_back(l);
    };
    auto final_step = [&](int src, int scale) {
        ColumnLaunch l;
        l.kernel = kColumnFinalKernel;
        l.factor = p.factors.size();
        l.src = src;
        l.dst = kColumnsOut;
        l.scale = scale;
        l.items = p.n;
        s.launches.push_back(l);
    };
    if (count == 0) {  // length 1: c[0] *= fct
        final_step(in_place ? kColumnsOut : kColumnsIn, kScaleAlways);
    } else if (!in_place) {
        int src = kColumnsIn;
        for (std::size_t k = 0; k < count; ++k) {
            const int dst = (count - 1 - k) % 2 == 0 ? kColumnsOut : kColumnsScratch;
            pass(k, src, dst, k + 1 == count ? kScaleUnlessOne : kScaleNever);
            src = dst;
        }
    } else {
        auto buffer = [](int b) { return b == kLine ? kColumnsOut : kColumnsScratch; };
        for (std::size_t k = 0; k < count; ++k) {
            const Step& step = e.steps[k];
            const bool fused = k + 1 == count && e.result == kLine;
            pass(k, buffer(step.in), buffer(step.out), fused ? kScaleUnlessOne : kScaleNever);
        }
        if (e.result == kScratch) final_step(kColumnsScratch, kScaleUnlessOne);
    }
    for (const ColumnLaunch& l : s.launches) {
        if (l.src == kColumnsScratch || l.dst == kColumnsScratch) s.uses_scratch = true;
        if (l.factor < p.factors.size() && l.src == l.dst)
            throw std::logic_error("a column pass would read and write one buffer");
    }
    return s;
}

// ---------------------------------------------------------------------------
// The row schedule of the real engine (gpu/cuda/pocketfft_exact.cu, part 2):
// each line is one block's, as pocketfft::r2c (forward) and pocketfft::c2r
// (backward) transform the L lines of a C-ordered array with a factor fct
// (block b of a launch of B blocks takes the lines b, b + B, b + 2 B, ...).
//  * r2c: a [L][n] float64 array to its [L][n/2+1] complex128 half spectra:
//    the line loaded into the header's line buffer (copy_input), the passes
//    of rfftp::exec(r2hc) (Plan::forward), copy_and_norm and general_r2c's
//    packing (forward) fused into the stores.
//  * c2r: [L][n/2+1] complex128 to [L][n] float64: general_c2r's unpacking
//    (backward) fused into the loads, the passes of rfftp::exec(hc2r)
//    (Plan::backward), copy_and_norm fused into the stores.
// The passes run between the line (kLine, the header's c) and its scratch
// (kScratch, ch) as the header's swaps place them, each followed by a barrier
// of the block; copy_and_norm stores c[i] = fct*p1[i] from the result's buffer
// p1, or the value itself when fct is 1 (scale kScaleUnlessOne), and a line
// of length 1 is c[0] *= fct whatever fct (kScaleAlways).
//  * A step: radfN (r2c) or radbN (c2r) of the factor's ip, l1 and ido with
//    its twiddles at offset tw of the plan's real table, reading buffer src
//    (the header's cc) and writing dst (its ch, the other buffer), over
//    `items` work items: the header's i = 0 butterflies (l1 of them), its
//    i = ido - 1 ones when ido is even (l1; radix 2 and 4: an odd factor
//    always has an odd ido), and its pairs i = 2, 4, ..., ido - 1
//    (l1 (ido - 1)/2), in that order of the item. Its result is in out = dst.
//  * A generic step (an odd factor ip > 5: 7 and 11 on the device): radfg
//    (r2c) or radbg (c2r), with the factor's tws (2 ip doubles at offset tws)
//    as well, run by the block in the header's phases with a barrier between
//    them (pocketfft_exact.cu). Both write the other buffer dst; radfg's
//    result is in out = src, the buffer it read (rfftp::exec's extra swap),
//    radbg's in out = dst. items is the widest phase's count of work items
//    (generic_pass_items); the device counts each phase's itself.
//  * The layout. kRowShared: the line and its scratch in the block's dynamic
//    shared memory, 16 n bytes, when that fits shared_bytes, the device's
//    opt-in shared memory per block (by default kRowSharedBytes = 101,376
//    bytes, the RTX 3090's 99 KiB: n <= 6336, the design's limit).
//    kRowGlobal: the same code on a global-memory ping-pong, a work array of
//    2 n doubles (work_doubles) per block of the launch (the block's line,
//    then its scratch) that the executor allocates; for longer lines, or for
//    every line when force_global. The executor launches B = min(L, the
//    blocks of the kernel the device holds at once at `threads`) blocks, so
//    the work is 16 n B bytes, bounded by the device and not by L (on the
//    RTX 3090 at 256 threads, 82 SMs: B = 410 for r2c and 328 for c2r, so
//    16 n 410 bytes: 43 MB for n = 6534, where one per line took 401 MB at
//    L = 3840).
//    kRowShared launches one block per line (no work array).
//  * threads: the block size, the smallest multiple of 32 that is at least
//    the largest item count and n/2 + 1, at most 256 (the bits do not depend
//    on it: each item and each element is one thread's).
// The device reads a step as kRowFields int32 (row_step_table): ip, l1, ido,
// tw, tws, src, dst, items. Only supported plans have a row schedule
// (std::invalid_argument otherwise: the line stays on the host).
// ---------------------------------------------------------------------------

inline constexpr int kRowShared = 0;
inline constexpr int kRowGlobal = 1;
inline constexpr std::size_t kRowSharedBytes = 101376;  // 99 KiB = 16 * 6336
inline constexpr std::size_t kRowFields = 8;
inline constexpr std::size_t kRowMaxThreads = 256;

// The name expression of a row kernel of pocketfft_exact.cu.
inline std::string row_kernel(bool forward, int layout) {
    return std::string(forward ? "pocketfft_row_r2c<" : "pocketfft_row_c2r<") +
           (layout == kRowShared ? "true" : "false") + ">";
}

// Every kernel of the row engine: r2c shared, r2c global, c2r shared, c2r
// global.
inline std::vector<std::string> row_kernels() {
    std::vector<std::string> names;
    for (bool forward : {true, false})
        for (int layout : {kRowShared, kRowGlobal}) names.push_back(row_kernel(forward, layout));
    return names;
}

// The work items of a radf/radb pass (see above).
inline std::size_t real_pass_items(std::size_t ido, std::size_t l1) {
    return l1 + ((ido & 1) == 0 ? l1 : 0) + l1 * ((ido - 1) / 2);
}

// The work items of the widest phase of radfg (forward) or radbg, as the
// device splits them (ipph = (ip + 1)/2, idl1 = ido l1, an odd ido; pairs:
// one item per (j, k) for i = 0 and per (j, k, pair i, i + 1) for i > 0, j in
// [1, ipph)). radfg: the twiddled pairs in place, the sums (ipph idl1: one per
// (ik, l), l in [0, ipph)), the copy back (idl1 + pairs). radbg: the copy in
// (idl1 + pairs), the sums ((ipph - 1) idl1), CH2(ik, 0)'s sum (idl1), the
// pairs and their twiddles.
inline std::size_t generic_pass_items(std::size_t ip, std::size_t ido, std::size_t l1, bool forward) {
    const std::size_t ipph = (ip + 1) / 2, idl1 = ido * l1;
    const std::size_t pairs = (ipph - 1) * l1 * (1 + (ido - 1) / 2);
    if (forward) return std::max({pairs, ipph * idl1, idl1 + pairs});
    return std::max({idl1 + pairs, (ipph - 1) * idl1, idl1, pairs});
}

struct RowStep {
    std::size_t factor = 0;  // in Plan::factors
    std::size_t ip = 0, l1 = 0, ido = 0, tw = 0, tws = 0;
    int src = kLine, dst = kScratch;  // the header's cc and ch
    int out = kScratch;               // the buffer the pass's result is in
    std::size_t items = 0;
};

struct RowSchedule {
    std::size_t n = 0;
    bool forward = true;  // r2c, else c2r
    int layout = kRowShared;
    std::string kernel;
    std::size_t shared_bytes = 0;  // dynamic shared memory per block (kRowShared)
    std::size_t work_doubles = 0;  // global work per block of the launch (kRowGlobal)
    std::size_t threads = 0;
    int result = kLine;  // the buffer copy_and_norm reads
    int scale = kScaleUnlessOne;
    std::vector<RowStep> steps;
};

inline RowSchedule row_schedule(const Plan& p, bool forward, std::size_t shared_bytes = kRowSharedBytes,
                                bool force_global = false) {
    if (!p.real) throw std::invalid_argument("a row schedule needs a real (rfftp) plan");
    if (!p.supported)
        throw std::invalid_argument("no row schedule for length " + std::to_string(p.n) +
                                    ": its plan is not FFTPACK with factors of at most 11 (host only)");
    if (p.n > static_cast<std::size_t>(INT_MAX / 2))
        throw std::invalid_argument("a row of length " + std::to_string(p.n) + " is too long for the row engine");
    RowSchedule s;
    s.n = p.n;
    s.forward = forward;
    const std::size_t line_bytes = 2 * p.n * sizeof(double);
    s.layout = (force_global || line_bytes > shared_bytes) ? kRowGlobal : kRowShared;
    s.kernel = row_kernel(forward, s.layout);
    s.shared_bytes = s.layout == kRowShared ? line_bytes : 0;
    s.work_doubles = s.layout == kRowGlobal ? 2 * p.n : 0;
    const Execution& e = forward ? p.forward : p.backward;
    s.result = e.result;
    s.scale = e.steps.empty() ? kScaleAlways : kScaleUnlessOne;
    std::size_t widest = p.n / 2 + 1;
    for (const Step& step : e.steps) {
        const Factor& f = p.factors[step.factor];
        if ((f.ip & 1) == 1 && (f.ido & 1) == 0)
            throw std::logic_error("an odd real factor with an even ido");  // the header relies on it
        const bool generic = !hardcoded(f.ip, true);
        RowStep r;
        r.factor = step.factor;
        r.ip = f.ip;
        r.l1 = f.l1;
        r.ido = f.ido;
        r.tw = f.tw;
        r.tws = f.tws;
        r.src = step.in;
        r.dst = step.in == kLine ? kScratch : kLine;
        r.out = step.out;
        r.items = generic ? generic_pass_items(f.ip, f.ido, f.l1, forward) : real_pass_items(f.ido, f.l1);
        // radfg keeps its result in the buffer it reads; every other pass leaves it in the one it writes
        if (r.out != ((generic && forward) ? r.src : r.dst))
            throw std::logic_error("a row pass's result is not where rfftp::exec leaves it");
        widest = std::max(widest, r.items);
        s.steps.push_back(r);
    }
    s.threads = std::min(kRowMaxThreads, (widest + 31) / 32 * 32);
    return s;
}

// The device's step table of a row schedule: kRowFields int32 per step.
inline std::vector<std::int32_t> row_step_table(const RowSchedule& s) {
    std::vector<std::int32_t> t;
    for (const RowStep& r : s.steps)
        for (std::size_t v : {r.ip, r.l1, r.ido, r.tw, r.tws, std::size_t(r.src), std::size_t(r.dst), r.items})
            t.push_back(static_cast<std::int32_t>(v));
    return t;
}

// The device's step table of a column schedule, for a block that runs it
// (pocketfft_grid_r2c/c2r): kColumnFields int32 per launch: ip (0 for the
// final step), l1, ido, tw, src, dst, scale, items.
inline constexpr std::size_t kColumnFields = 8;

inline std::vector<std::int32_t> column_step_table(const ColumnSchedule& s) {
    std::vector<std::int32_t> t;
    for (const ColumnLaunch& l : s.launches)
        for (std::size_t v : {l.ip, l.l1, l.ido, l.tw, std::size_t(l.src), std::size_t(l.dst), std::size_t(l.scale),
                              l.items})
            t.push_back(static_cast<std::int32_t>(v));
    return t;
}

// ---------------------------------------------------------------------------
// The 2-D transforms of the reference's asp_fft.hpp on the device: the
// schedule of aspfft::rfft2_half (forward) and aspfft::irfft2_half (backward)
// of a C-ordered [ny][nx] float64 image and its [ny][hx] complex128 half
// spectrum, hx = nx/2 + 1.
//  * rfft2_half is pocketfft::r2c over the axes {0, 1}: r2c of the rows
//    (pocketfft_r(nx)) with fct 1, then c2c of the columns forward
//    (pocketfft_c(ny)) with fct 1. irfft2_half: c2c of the columns backward
//    with fct 1, then c2r of the rows with fct = 1/(double(nx)*double(ny))
//    (row_fct, as the reference computes it). Each line is the 1-D engine's
//    (row_schedule, column_schedule), so the bits are the header's.
//  * The path. kGridHost when the row or the column length is not supported
//    (Bluestein, or a factor above 11: such grids stay on the host, reason
//    in host_reason); kGridBlock only when the caller opts in (allow_block,
//    false by default) and the half spectrum takes at most kGridBlockBytes
//    (48 KiB, e.g. 72^2: 42,624 bytes) and it and its work area fit the
//    device's shared memory per block (shared_bytes): one block of
//    kGridBlockThreads transforms the whole grid in shared memory (the
//    spectrum, then a work area of max(2 ny hx, 2 nx) doubles: the columns'
//    scratch and, before or after the columns, one row's line and scratch at
//    a time; the columns in place on the spectrum, the header's buffers);
//    otherwise kGridLaunches: one launch of the row engine (the row
//    schedule's layout and grid) and the column engine's launches. The one
//    block is opt-in because it is slower than the launches on every grid
//    measured above 2 x 2 (RTX 3090, the design's benchmark B4, DESIGN §15:
//    72^2 0.30 ms against 0.04-0.05 ms), so a placement table must not pick
//    it by default. Its barriers are not test-covered: on the RTX 3090 the
//    tests give the same bits with any one of three of them removed (the
//    inverse's after the spectrum's load and after each row, the forward's
//    after each row; the others were not tried), so a caller that sets
//    allow_block needs a compute-sanitizer racecheck run of
//    pocketfft_grid_r2c and pocketfft_grid_c2r first.
//  * The buffers of kGridLaunches: kGridImage (the image: the forward's
//    input, read only; the backward's output), kGridSpectrum (the forward's
//    output; the backward's input, which it clobbers: for an even number of
//    column passes it ends holding the column-transformed spectrum, as the
//    reference's in-place c2c leaves it, for an odd number an intermediate
//    pass's result; callers must not read it after the inverse; kGridBlock
//    does not write its input) and kGridWork (a second half spectrum). The column
//    schedule is chosen by the parity of the number of column passes so that
//    no final copy is needed: odd, the out-of-place schedule with its input
//    and scratch on one buffer ("first") and its output on the other
//    ("second"), which is safe since the first pass, the only one that reads
//    the input, writes the output; even (or no pass, n = 1), the in-place
//    schedule on "first" with its scratch on "second". The forward's rows
//    write "first" = kGridWork for an odd count, else kGridSpectrum, so the
//    columns end in kGridSpectrum; the backward's columns start in "first" =
//    kGridSpectrum and end in `result` (kGridWork for an odd count), which
//    the rows read. column_src/column_dst are each launch's buffers.
//  * Pruning (the driver's, on these launches): a forward row whose bits are
//    all +0 is not transformed; it gets the zero-row spectrum, the row
//    engine's r2c of one zero row (computed once per length on the device);
//    the backward's rows can be limited to [r0, r1) (rows nobody reads are
//    not computed).
// ---------------------------------------------------------------------------

inline constexpr int kGridHost = 0;
inline constexpr int kGridLaunches = 1;
inline constexpr int kGridBlock = 2;
inline constexpr int kGridImage = 0;
inline constexpr int kGridSpectrum = 1;
inline constexpr int kGridWork = 2;
inline constexpr std::size_t kGridBlockBytes = 48 * 1024;
inline constexpr std::size_t kGridBlockThreads = 256;
inline constexpr const char* kZeroRowsKernel = "pocketfft_zero_rows";

// The name expression of a one-block grid kernel of pocketfft_exact.cu.
inline std::string grid_kernel(bool forward) { return forward ? "pocketfft_grid_r2c" : "pocketfft_grid_c2r"; }

// The 2-D kernels: the device's zero-row test, the one-block r2c and c2r.
inline std::vector<std::string> grid_kernels() { return {kZeroRowsKernel, grid_kernel(true), grid_kernel(false)}; }

struct GridSchedule {
    std::size_t nx = 0, ny = 0, hx = 0;
    bool forward = true;
    int path = kGridHost;
    std::string host_reason;  // why the grid stays on the host (kGridHost)
    double row_fct = 1.0;     // the rows' fct: 1 forward, 1/(double(nx)*double(ny)) backward
    std::size_t grid_bytes = 0;  // 16 ny hx, the half spectrum
    RowSchedule rows;            // the rows (not kGridHost)
    ColumnSchedule columns;      // the columns (not kGridHost; in place for kGridBlock)
    // kGridLaunches: the buffers
    int rows_src = kGridImage, rows_dst = kGridSpectrum;
    std::vector<int> column_src, column_dst;  // per launch of `columns`
    int result = kGridSpectrum;               // the columns' result
    bool uses_work = false;
    // kGridBlock: the launch
    std::size_t block_threads = 0, block_shared_bytes = 0, block_work_doubles = 0;
};

// Why a line of length n stays on the host ("" when its plan is supported).
inline std::string host_reason(const Plan& p) {
    if (p.supported) return "";
    std::string what = p.real ? "row" : "column";
    if (p.bluestein) return what + " length " + std::to_string(p.n) + " takes Bluestein";
    std::size_t big = 0;
    for (const Factor& f : p.factors) big = std::max(big, f.ip);
    return what + " length " + std::to_string(p.n) + " has the factor " + std::to_string(big) + " (above 11)";
}

inline GridSchedule grid_schedule(const Plan& row_plan, const Plan& column_plan, bool forward,
                                  std::size_t shared_bytes = kRowSharedBytes, bool allow_block = false,
                                  bool force_global = false) {
    if (!row_plan.real || column_plan.real)
        throw std::invalid_argument("a grid schedule needs a real row plan and a complex column plan");
    GridSchedule g;
    g.nx = row_plan.n;
    g.ny = column_plan.n;
    g.hx = g.nx / 2 + 1;
    g.forward = forward;
    g.row_fct = forward ? 1.0 : 1.0 / (static_cast<double>(g.nx) * static_cast<double>(g.ny));
    g.grid_bytes = 16 * g.ny * g.hx;
    if (!row_plan.supported || !column_plan.supported) {
        g.path = kGridHost;
        g.host_reason = row_plan.supported ? host_reason(column_plan) : host_reason(row_plan);
        if (!row_plan.supported && !column_plan.supported) g.host_reason += "; " + host_reason(column_plan);
        return g;
    }
    if (g.ny > static_cast<std::size_t>(INT_MAX) / g.hx)
        throw std::invalid_argument("a grid of " + std::to_string(g.ny) + " x " + std::to_string(g.nx) +
                                    " is too large for the engine");
    g.rows = row_schedule(row_plan, forward, shared_bytes, force_global);
    const std::size_t work = std::max(2 * g.ny * g.hx, 2 * g.nx);  // doubles
    if (allow_block && g.grid_bytes <= kGridBlockBytes && g.grid_bytes + 8 * work <= shared_bytes) {
        g.path = kGridBlock;
        g.columns = column_schedule(column_plan, forward, true);
        g.block_threads = kGridBlockThreads;
        g.block_work_doubles = work;
        g.block_shared_bytes = g.grid_bytes + 8 * work;
        return g;
    }
    g.path = kGridLaunches;
    const bool odd = column_plan.factors.size() % 2 == 1;
    g.columns = column_schedule(column_plan, forward, !odd);
    const int first = (forward && odd) ? kGridWork : kGridSpectrum;
    const int second = first == kGridWork ? kGridSpectrum : kGridWork;
    // odd: out of place, its input and scratch on first, its output on second; else in place on first (the line)
    const auto physical = [&](int b) { return (b == kColumnsOut) == odd ? second : first; };
    for (const ColumnLaunch& l : g.columns.launches) {
        const int src = physical(l.src), dst = physical(l.dst);
        if (src == dst && l.factor < column_plan.factors.size())
            throw std::logic_error("a column pass of a grid would read and write one buffer");
        g.column_src.push_back(src);
        g.column_dst.push_back(dst);
    }
    g.result = odd ? second : first;
    if (g.column_dst.empty() || g.column_dst.back() != g.result)
        throw std::logic_error("the columns of a grid do not end in their result");
    if (forward) {
        if (g.result != kGridSpectrum) throw std::logic_error("the forward columns do not end in the spectrum");
        g.rows_src = kGridImage;
        g.rows_dst = first;
    } else {
        g.rows_src = g.result;
        g.rows_dst = kGridImage;
    }
    g.uses_work = g.rows_src == kGridWork || g.rows_dst == kGridWork;
    for (std::size_t k = 0; k < g.column_src.size(); ++k)
        if (g.column_src[k] == kGridWork || g.column_dst[k] == kGridWork) g.uses_work = true;
    return g;
}

}  // namespace pocketfft_plans
