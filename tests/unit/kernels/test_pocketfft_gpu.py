"""Tests of the exact pocketfft port on the GPU (asp=gpu stage 2).

The port (``gpu/cuda/pocketfft_exact.cu``) runs pocketfft's own plans, made on the
host from the header the reference transforms with
(``fast/aspclean/include/pocketfft_plans.hpp``: ``pocketfft_hdronly.h`` of
``deconvolvers/aspclean``, read through the reference's ``asp_fft.hpp``), and is
tested bit for bit against that header's public transforms. The plans and the
oracles are private entries of asp=gpu's second module (inside its ``#if
ASP_DEVICE`` blocks): ``_aspclean_dev_ext._pocketfft_plan``,
``_pocketfft_constants``, ``_pocketfft_lines``, ``_pocketfft_rfft2_half``,
``_pocketfft_irfft2_half`` and the schedules; the fast Asp module
(``_aspclean_fast_ext``) does not have them.

Host part (no GPU):

* the plan rule: for every length 1 to 8192, 9000 and larger ones, the plan pocketfft
  takes (FFTPACK or Bluestein, and Bluestein's length) and its factors with their l1
  and ido, real and complex, equal an independent transcription of the header's rule
  (``pocketfft_c``, ``pocketfft_r``, ``cfftp::factorize``, ``rfftp::factorize``,
  ``util::largest_prime_factor``, ``cost_guess`` and ``good_size_cmplx``), with the
  counts of the design's scan;
* the supported lengths are the 483 11-smooth lengths up to 8192: none takes
  Bluestein, 316 have a real factor 7 or 11 (radfg/radbg), none a complex factor
  above 11 (passg), and the other 167 are the 5-smooth lengths;
* the factors of the design's named lengths (the design's scan of named lengths: the
  image, padded-grid, box and objective-grid lengths of HL Tau and Cygnus A);
* the twiddle tables: their sizes are the header's ``twsize()`` and each factor's
  offsets and counts follow ``comp_twiddle()``; every value is, bit for bit, the
  value of ``sincos_2pibyn<double>`` (transcribed here: the long-double angle, libm's
  cos and sin, the double products) that ``comp_twiddle()`` puts at its place, and
  is within two units in the last place of 1 (2^-51) of the exact cos or sin. One
  unit (2^-52) does not bound pocketfft's own values, products of two rounded
  values: at most 1.17 * 2^-52 on the lengths tested here, 343 of 3,630,432 above
  2^-52 (measured). A real factor's slots that ``comp_twiddle()`` leaves unset
  (even ido) are +0;
* the order of execution: complex factors in order, real forward (r2hc) in reverse,
  real backward (hc2r) in order, with the buffer each pass reads and the one its
  result is in as the header's swaps give them (radfg and passg keep their result
  in the buffer they read, radbg does not), the tables' l1 and ido, and the
  result's buffer;
* the pass constants: the header's literals as GCC converts them (to long double,
  then to double), by their hex values, each equal to the decimal rounded first to
  64 then to 53 bits;
* the oracles: ``_pocketfft_lines`` is pocketfft's r2c, c2r and c2c (close to
  NumPy's FFTs), and the oracles agree bit for bit: ``rfft2_half`` is the forward
  c2c of the columns of the r2c rows and ``irfft2_half`` the c2r rows (factor
  1/(nx ny)) of the backward c2c columns, at 1 and 4 threads, on shapes with
  Bluestein, passg and radfg lengths and values with signed zeros, subnormals and
  +-2^1000; the entries check their arguments and do not write their inputs;
* the column schedule of the complex engine (``_pocketfft_column_schedule``): for
  every supported length, both directions, out of place and in place, the launches
  are ``pass_all``'s passes in order (kernel, factor, l1, ido, twiddle offset) with
  the buffers and the final multiply of an independent transcription of the rule
  (out of place: the input is never written, the last pass writes the output and
  multiplies; in place: the header's buffers, the final copy when the result is in
  the scratch); no pass reads the buffer it writes; other lengths raise;
* the row schedule of the real engine (``_pocketfft_row_schedule``): for every
  supported length up to 8192 (6400 among them) and 9000, r2c and c2r, with the
  default and other shared-memory limits and forced to the global layout, the
  steps are ``rfftp::exec``'s passes (r2hc in reverse, hc2r in order) with the header's
  buffers (radfg keeps its result in the buffer it reads), l1, ido, twiddle and tws
  offsets, the item counts (radfg/radbg: their widest phase), the result's buffer,
  the scaling, the layout (shared when 16 n bytes fit), the kernel, the block size
  and the device's step table of an independent transcription; the named lengths
  567, 1323 and 6534 (factors 7, 7 7, 11 11) in full; lengths off the device raise;
* the 2-D schedule (``_pocketfft_grid_schedule``, rfft2_half and irfft2_half) of
  every pair of 19 lengths (1 to 9000, on and off the device), both directions,
  with and without the one-block path and the global rows, and with the defaults:
  the path (the host when a length is off the device; one block, only when the
  caller opts in, for a half spectrum of at most 48 KiB that fits the shared memory
  with its work area; else the launches, the default), the rows' factor
  1/(nx ny), the row and column schedules, and for the launches the buffer of each
  launch by the parity of the column passes, of an independent transcription; no
  pass reads the buffer it writes, the forward never writes the image and ends in
  the spectrum, the backward's rows read the columns' result; T15's placement:
  1023 x 1536 and 1536 x 1023 (31 | 1023) and other grids off the device go to the
  host with the reason, and for every length up to 8192, as a row and as a column,
  the grid is on the device exactly when the length is 11-smooth, the host's reason
  naming Bluestein exactly for pocketfft's Bluestein lengths (its rule,
  transcribed).

Device part (T14 and T15; skipped without a GPU, the PTX audit without NVRTC):

* the device's pass constants are the host's, bit for bit;
* T14, c2c forward and backward: every supported length 1-8192 (483, 6400 among
  them) and 9000, on 8 columns (random, a +-0 pattern, subnormals, +-2^1000,
  impulses at 0 and at a random index, a constant, values of exponents -300 to
  300), with fct 1 and 1/(n m), out of place and in place, against
  ``_pocketfft_lines`` (the reference header's c2c at one thread): 0 differing
  uint64 words (the counts are recorded as junit properties); out of place the
  input is not written; other column counts (1, 3, 37) bitwise too, and 4096
  columns of parts -1, -0, +0 and +1 (exact cancellations: zeros of both signs)
  on lengths of one to four passes;
* T14, r2c and c2r rows: every supported length 1-8192 (483: radf/radb 2-5 and
  radfg/radbg 7 and 11; 6400 among them) and 9000, on 8 lines of the same kinds,
  with fct 1 and 1/(n m), in the layout the schedule picks (shared memory up to
  the device's limit, global beyond) and forced to the global layout, against
  ``_pocketfft_lines`` (the reference header's r2c and c2r at one thread): 0
  differing uint64 words (counts recorded); the input is not written; other line
  counts (1, 3, 37) and block sizes (32, 96) bitwise too, and lines of parts -1,
  -0, +0 and +1 on lengths of one to four passes (radix 2-5, 7 and 11, and two
  generic passes, twiddled); the named lengths 567, 1323 and 6534 on 64 lines,
  both layouts; the row kernels' loop over their lines (fewer blocks than lines,
  1, 3 and 5 blocks, both layouts, r2c with pruned rows, and the 2-D transforms on
  such grids) bitwise; the global layout's work is 2 n doubles per block of the
  launch, the launch at most the blocks the device holds at once (the memory
  pool's requests of a 2-D forward and inverse, by a memory hook: rows of 64 on
  more rows than the device's blocks, and rows of 6534, 9000 and 6000 with the
  launch held to 8 blocks; no large allocation);
* T15, rfft2_half and irfft2_half: 1 x n and n x 1 (n up to 9000), 2 x 2, 77 x
  121, 121 x 77, 72^2, 567^2, 1024 x 1536 and 1536 x 1024, each with the one block
  allowed (the opt-in path, taken by 72^2, 2 x 2 and the small 1 x n and n x 1),
  on the launches (the default) and on the launches with global rows, against
  ``_pocketfft_rfft2_half`` and ``_pocketfft_irfft2_half`` (the reference's
  ``asp_fft.hpp``): 0 differing words (counts recorded); the forward without
  pruning, with the device's zero-row test and with the caller's flags (+0 rows
  skipped, -0 rows transformed), the inverse on all rows and on row ranges; the
  host inputs are not written, nor the forward's device input, nor the inverse's
  on the one-block path (the launches clobber it, by contract); a 1440^2
  row-pruned grid (a box of rows, a -0 row and a
  subnormal outside it; the inverse of the rows below the box's top edge); the
  one-block path with zero rows, zero images and row ranges; the pruned r2c rows
  on their own (+0 rows pruned next to -0, subnormal and mixed-zero rows, both
  layouts, fct 1 and 0.375) against the header's r2c; the zero-row spectra
  (computed once per length) are the header's r2c of a zero row, with signed
  zeros; the device's zero-row test; the test driver falls back to the host for
  grids off the device (path and reason; its result is the oracle's own); the 2-D
  driver checks its arguments; only the dev module has the private entries;
* the PTX audit (``ptx_audit``) of every kernel of ``pocketfft_exact.cu`` (the
  column, row and 2-D kernels) at compute 75, 86, 100 and 120: no ``.ftz``, no fma,
  mad, neg, abs, min, max, div or rcp, every add, sub and mul ``.rn``, no float
  conversion; NVRTC's time is recorded.
"""

import functools
import math
import re
import time
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from astroviper._kernels.gpu import _runtime
from tests.unit.kernels import pocketfft_exact_driver as driver
from tests.unit.kernels import ptx_audit

ext = pytest.importorskip(
    "astroviper._kernels.fast.aspclean._aspclean_dev_ext",
    reason="asp=gpu's dev module not built (Linux x86-64 only)",
    exc_type=ModuleNotFoundError,
)

#: Lengths of the plan-rule scan beyond 1-8192: 9000 (a global-memory row of the
#: port), primes (Bluestein), passg factors, powers of two, large factors.
LARGER = (
    9000, 10007, 12289, 15015, 16384, 20000, 28561, 32768, 65536, 65537, 99991,
    100000, 131072, 131074,
)  # fmt: skip

#: The design's scan of named lengths: n -> (rfftp factors, cfftp factors).
NAMED = {
    2048: ([2, 4, 4, 4, 4, 4], [8, 8, 8, 4]),  # HL Tau image
    3072: ([4, 4, 4, 4, 4, 3], [2, 8, 8, 8, 3]),  # HL Tau padded grid
    4000: ([2, 4, 4, 5, 5, 5], [8, 4, 5, 5, 5]),  # Cygnus image
    6000: ([4, 4, 3, 5, 5, 5], [2, 8, 3, 5, 5, 5]),  # Cygnus padded grid
    1440: ([2, 4, 4, 3, 3, 5], [8, 4, 3, 3, 5]),  # HL Tau residual-component box
    1024: ([4, 4, 4, 4, 4], [2, 8, 8, 8]),  # HL Tau real mask box 511
    1000: ([2, 4, 5, 5, 5], [8, 5, 5, 5]),  # HL Tau real mask box 499
    3840: ([4, 4, 4, 4, 3, 5], [8, 8, 4, 3, 5]),  # Cygnus residual-component box x
    6534: ([2, 3, 3, 3, 11, 11], [2, 3, 3, 3, 11, 11]),  # Cygnus box y
    72: ([2, 4, 3, 3], [8, 3, 3]),  # objective grid, sigma 7
    144: ([4, 4, 3, 3], [2, 8, 3, 3]),  # objective grid, sigma 14
    288: ([2, 4, 4, 3, 3], [8, 4, 3, 3]),  # objective grid, sigma 28
    567: ([3, 3, 3, 3, 7], [3, 3, 3, 3, 7]),  # objective grid, sigma 56
    672: ([2, 4, 4, 3, 7], [8, 4, 3, 7]),  # objective grid, sigma 66
    1323: ([3, 3, 3, 7, 7], [3, 3, 3, 7, 7]),  # objective grid, sigma 132
}

_ROOT3 = "0.8660254037844386467637231707529362"
_COS72 = "0.3090169943749474241022934171828191"
_SIN72 = "0.9510565162951535721164393333793821"
_COS144 = "-0.8090169943749474241022934171828191"
_SIN144 = "0.5877852522924731291687059546390728"
_HSQT2 = "0.707106781186547524400844362104849"

#: The pass constants: name -> (the header's literal, the double GCC makes of it).
CONSTANTS = {
    "pass3.tw1r": ("-0.5", "-0x1.0000000000000p-1"),
    "pass3.tw1i": (_ROOT3, "0x1.bb67ae8584caap-1"),
    "pass5.tw1r": (_COS72, "0x1.3c6ef372fe950p-2"),
    "pass5.tw1i": (_SIN72, "0x1.e6f0e134454ffp-1"),
    "pass5.tw2r": (_COS144, "-0x1.9e3779b97f4a8p-1"),
    "pass5.tw2i": (_SIN144, "0x1.2cf2304755a5ep-1"),
    "pass7.tw1r": ("0.6234898018587335305250048840042398", "0x1.3f3a0e28bedd1p-1"),
    "pass7.tw1i": ("0.7818314824680298087084445266740578", "0x1.904c37505de4bp-1"),
    "pass7.tw2r": ("-0.2225209339563144042889025644967948", "-0x1.c7b90e3024582p-3"),
    "pass7.tw2i": ("0.9749279121818236070181316829939312", "0x1.f329c0558e969p-1"),
    "pass7.tw3r": ("-0.9009688679024191262361023195074451", "-0x1.cd4bca9cb5c71p-1"),
    "pass7.tw3i": ("0.433883739117558120475768332848359", "0x1.bc4c04d71abc1p-2"),
    "pass8.hsqt2": (_HSQT2, "0x1.6a09e667f3bcdp-1"),
    "pass11.tw1r": ("0.8412535328311811688618116489193677", "0x1.aeb8c8764f0bap-1"),
    "pass11.tw1i": ("0.5406408174555975821076359543186917", "0x1.14cedf8bb580bp-1"),
    "pass11.tw2r": ("0.4154150130018864255292741492296232", "0x1.a9628d9c712b6p-2"),
    "pass11.tw2i": ("0.9096319953545183714117153830790285", "0x1.d1bb48eee2c13p-1"),
    "pass11.tw3r": ("-0.1423148382732851404437926686163697", "-0x1.2375f640f44dbp-3"),
    "pass11.tw3i": ("0.9898214418809327323760920377767188", "0x1.fac9e043842efp-1"),
    "pass11.tw4r": ("-0.6548607339452850640569250724662936", "-0x1.4f49e7f775887p-1"),
    "pass11.tw4i": ("0.7557495743542582837740358439723444", "0x1.82f19bb3a28a1p-1"),
    "pass11.tw5r": ("-0.9594929736144973898903680570663277", "-0x1.eb42a9bcd5057p-1"),
    "pass11.tw5i": ("0.2817325568414296977114179153466169", "0x1.207e7fd768dbfp-2"),
    "radf3.taur": ("-0.5", "-0x1.0000000000000p-1"),
    "radf3.taui": (_ROOT3, "0x1.bb67ae8584caap-1"),
    "radf4.hsqt2": (_HSQT2, "0x1.6a09e667f3bcdp-1"),
    "radf5.tr11": (_COS72, "0x1.3c6ef372fe950p-2"),
    "radf5.ti11": (_SIN72, "0x1.e6f0e134454ffp-1"),
    "radf5.tr12": (_COS144, "-0x1.9e3779b97f4a8p-1"),
    "radf5.ti12": (_SIN144, "0x1.2cf2304755a5ep-1"),
    "radb3.taur": ("-0.5", "-0x1.0000000000000p-1"),
    "radb3.taui": (_ROOT3, "0x1.bb67ae8584caap-1"),
    "radb3.2taui": (None, "0x1.bb67ae8584caap+0"),  # 2 * taui, an exact doubling
    "radb4.sqrt2": ("1.414213562373095048801688724209698", "0x1.6a09e667f3bcdp+0"),
    "radb5.tr11": (_COS72, "0x1.3c6ef372fe950p-2"),
    "radb5.ti11": (_SIN72, "0x1.e6f0e134454ffp-1"),
    "radb5.tr12": (_COS144, "-0x1.9e3779b97f4a8p-1"),
    "radb5.ti12": (_SIN144, "0x1.2cf2304755a5ep-1"),
}

COMPLEX_PASSES = (2, 3, 4, 5, 7, 8, 11)
REAL_PASSES = (2, 3, 4, 5)
KINDS = ("r2c", "c2r", "c2c_forward", "c2c_backward")


# ---------------------------------------------------------------------------
# An independent transcription of pocketfft's plan rule (pocketfft_hdronly.h)
# ---------------------------------------------------------------------------


def largest_prime_factor(n):
    res = 1
    while n % 2 == 0:
        res, n = 2, n // 2
    x = 3
    while x * x <= n:
        while n % x == 0:
            res, n = x, n // x
        x += 2
    return n if n > 1 else res


def cost_guess(n):
    ni, result = n, 0.0
    while n % 2 == 0:
        result += 2
        n //= 2
    x = 3
    while x * x <= n:
        while n % x == 0:
            result += float(x) if x <= 5 else 1.1 * float(x)
            n //= x
        x += 2
    if n > 1:
        result += float(n) if n <= 5 else 1.1 * float(n)
    return result * float(ni)


def good_size_cmplx(n):
    if n <= 12:
        return n
    best = 2 * n
    f11 = 1
    while f11 < best:
        f117 = f11
        while f117 < best:
            f1175 = f117
            while f1175 < best:
                x = f1175
                while x < n:
                    x *= 2
                while True:
                    if x < n:
                        x *= 3
                    elif x > n:
                        best = min(best, x)
                        if x & 1:
                            break
                        x >>= 1
                    else:
                        return n
                f1175 *= 5
            f117 *= 7
        f11 *= 11
    return best


def takes_bluestein(n, real):
    tmp = 0 if n < 50 else largest_prime_factor(n)
    if tmp * tmp <= n:
        return False
    comp1 = 0.5 * cost_guess(n) if real else cost_guess(n)
    comp2 = 2 * cost_guess(good_size_cmplx(2 * n - 1))
    comp2 *= 1.5
    return comp2 < comp1


def factorize(n, real):
    fact, rest = [], n
    if n == 1:
        return fact
    if not real:
        while rest % 8 == 0:
            fact.append(8)
            rest //= 8
    while rest % 4 == 0:
        fact.append(4)
        rest //= 4
    if rest % 2 == 0:
        rest //= 2
        fact.append(2)
        fact[0], fact[-1] = fact[-1], fact[0]
    d = 3
    while d * d <= rest:
        while rest % d == 0:
            fact.append(d)
            rest //= d
        d += 2
    if rest > 1:
        fact.append(rest)
    return fact


def smooth(n, primes=(2, 3, 5, 7, 11)):
    for p in primes:
        while n % p == 0:
            n //= p
    return n == 1


SMOOTH = [n for n in range(1, 8193) if smooth(n)]


def plan(n, real):
    return ext._pocketfft_plan(n, real)


@functools.cache
def summary(n, real):
    """(kind, factors, supported) of a plan, without its tables."""
    p = plan(n, real)
    return p["kind"], tuple(p["factors"].tolist()), p["supported"]


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------


def test_the_plan_rule_is_pocketffts():
    mismatches = []
    for n in [*range(1, 8193), *LARGER]:
        for real in (False, True):
            p = plan(n, real)
            blue = takes_bluestein(n, real)
            kind = "bluestein" if blue else ("rfftp" if real else "cfftp")
            fact = [] if blue else factorize(n, real)
            l1 = [math.prod(fact[:k]) for k in range(len(fact))]
            ido = [n // (l1[k] * fact[k]) for k in range(len(fact))]
            got = (
                p["n"],
                p["real"],
                p["kind"],
                p["bluestein_n2"],
                p["factors"].tolist(),
                p["l1"].tolist(),
                p["ido"].tolist(),
            )
            n2 = good_size_cmplx(2 * n - 1) if blue else 0
            want = (n, real, kind, n2, fact, l1, ido)
            if got != want:
                mismatches.append((got, want))
    assert mismatches == []


def test_the_counts_of_the_scan():
    """The design's scan of the plans: Bluestein plans in 1-8192."""
    lengths = range(1, 8193)
    blue = {
        r: [n for n in lengths if summary(n, r)[0] == "bluestein"]
        for r in (False, True)
    }
    assert (len(blue[False]), len(blue[True])) == (4294, 3189)
    assert (blue[False][0], blue[True][0]) == (89, 191)
    sizes = (1000, 1024, 1250, 2000, 2017, 3000, 4001, 4096, 5000, 8191)
    blue_sizes = [n for n in sizes if summary(n, True)[0] == "bluestein"]
    assert blue_sizes == [2017, 4001, 8191]


def test_the_supported_lengths_are_the_11_smooth_ones():
    assert len(SMOOTH) == 483
    for real in (False, True):
        assert [n for n in range(1, 8193) if summary(n, real)[2]] == SMOOTH
        kind = "rfftp" if real else "cfftp"
        assert all(summary(n, real)[0] == kind for n in SMOOTH)
    generic = [n for n in SMOOTH if max(summary(n, True)[1], default=1) > 5]
    assert len(generic) == 316
    five_smooth = [n for n in range(1, 8193) if smooth(n, (2, 3, 5))]
    assert [n for n in SMOOTH if n not in generic] == five_smooth
    assert len(five_smooth) == 167
    assert all(set(summary(n, False)[1]) <= set(COMPLEX_PASSES) for n in SMOOTH)
    assert all(set(summary(n, True)[1]) <= {2, 3, 4, 5, 7, 11} for n in SMOOTH)
    for n in (6400, 9000):
        assert summary(n, True)[2] and summary(n, False)[2]
    # passg, radfg of 13 and above, Bluestein: on the host
    host = ((13, 0), (13, 1), (26, 0), (169, 1), (15015, 0), (2017, 1), (8191, 0))
    for n, real in host:
        assert not summary(n, bool(real))[2], (n, real)


@pytest.mark.parametrize("n", sorted(NAMED))
def test_the_named_lengths(n):
    real, cplx = NAMED[n]
    assert summary(n, True) == ("rfftp", tuple(real), True)
    assert summary(n, False) == ("cfftp", tuple(cplx), True)


def test_a_zero_length_is_refused():
    for real in (False, True):
        with pytest.raises(RuntimeError, match="zero-length FFT requested"):
            plan(0, real)


def tws_count(ip, real):
    if real:
        return 2 * ip if ip > 5 else 0
    return ip if ip > 11 else 0


def expected_layout(p):
    """Offsets and counts of each factor's twiddles and tws as comp_twiddle() lays
    them out, and twsize()."""
    fact, real = p["factors"].tolist(), p["real"]
    ido = p["ido"].tolist()
    ofs, layout = 0, ([], [], [], [])
    for k, ip in enumerate(fact):
        count = (ip - 1) * (ido[k] - 1) if (not real or k < len(fact) - 1) else 0
        tws = tws_count(ip, real)
        for column, value in zip(layout, (ofs, count, ofs + count, tws), strict=True):
            column.append(value)
        ofs += count + tws
    twsize = sum(
        (ip - 1) * (d - 1) + tws_count(ip, real)
        for ip, d in zip(fact, ido, strict=True)
    )
    assert ofs == twsize
    return layout, twsize


def layout_lengths():
    return [*SMOOTH, 9000, 13, 26, 169, 2197, 15015, 28561]


def test_the_twiddle_tables_have_the_headers_layout():
    for n in layout_lengths():
        for real in (False, True):
            p = plan(n, real)
            layout, twsize = expected_layout(p)
            assert p["twsize"] == twsize, (n, real)
            assert p["twiddles"].dtype == (np.float64 if real else np.complex128)
            assert p["twiddles"].shape == (twsize,)
            keys = ("tw_offset", "tw_count", "tws_offset", "tws_count")
            assert tuple(p[key].tolist() for key in keys) == layout, (n, real)


PI = np.longdouble("3.14159265358979323846264338327950288")


def exact_cos_sin(m, n):
    """cos and sin of 2 pi m / n as long doubles, for integers 0 <= m < n: the angle
    is reduced to an octant in integers, so the multiples of pi/2 are exact."""
    assert np.finfo(np.longdouble).nmant >= 63, "needs an extended long double"
    m = np.asarray(m, dtype=np.int64)
    q = (4 * m) // n
    s = 4 * m - q * n
    swap = 2 * s > n
    psi = (PI * np.where(swap, n - s, s).astype(np.longdouble)) / np.longdouble(2 * n)
    c, sn = np.cos(psi), np.sin(psi)
    c, sn = np.where(swap, sn, c), np.where(swap, c, sn)
    quadrant = [q == 0, q == 1, q == 2, q == 3]
    return np.select(quadrant, [c, -sn, -c, sn]), np.select(quadrant, [sn, c, -sn, -c])


def table_items(p):
    """Where comp_twiddle() puts sincos_2pibyn's values: (position, m, component,
    sign) arrays, the value at a position being sign * cos (component 0) or sign *
    sin (1) of 2 pi m / n; and the positions of the real tws[0] = 1 and tws[1] = 0."""
    n, real = p["n"], p["real"]
    items, fixed = [], []
    for k, ip in enumerate(p["factors"].tolist()):
        l1, ido = int(p["l1"][k]), int(p["ido"][k])
        tw, tws = int(p["tw_offset"][k]), int(p["tws_offset"][k])
        if not real:
            j, i = np.meshgrid(np.arange(1, ip), np.arange(1, ido), indexing="ij")
            items.append((tw + (j - 1) * (ido - 1) + i - 1, j * l1 * i, 0, 1))
            if ip > 11:
                items.append((tws + np.arange(ip), np.arange(ip) * l1 * ido, 0, 1))
            continue
        if p["tw_count"][k]:
            j, i = np.meshgrid(
                np.arange(1, ip), np.arange(1, (ido - 1) // 2 + 1), indexing="ij"
            )
            at = tw + (j - 1) * (ido - 1) + 2 * i - 2
            items += [(at, j * l1 * i, 0, 1), (at + 1, j * l1 * i, 1, 1)]
        if ip > 5:
            fixed.append(tws)
            i = np.arange(2, ip + 1, 2)
            ic, m = 2 * ip - i, i // 2 * (n // ip)
            items += [(tws + i, m, 0, 1), (tws + i + 1, m, 1, 1)]
            items += [(tws + ic, m, 0, 1), (tws + ic + 1, m, 1, -1)]
    columns = [[], [], [], []]
    for at, m, comp, sign in items:
        at = np.ravel(at)
        for column, value in zip(columns, (at, np.ravel(m), comp, sign), strict=True):
            column.append(np.broadcast_to(value, at.shape))
    if not items:
        return [np.zeros(0, np.int64)] * 4, fixed
    return [np.concatenate(column) for column in columns], fixed


#: pocketfft's pi (sincos_2pibyn's constructor), a long double.
PI_HEADER = np.longdouble("3.141592653589793238462643383279502884197")


def _calc(x, n, ang):
    """sincos_2pibyn::calc: one value from libm's cos and sin of its octant."""
    x <<= 3
    if x < 4 * n:  # first half
        if x < 2 * n:  # first quadrant
            if x < n:
                return math.cos(x * ang), math.sin(x * ang)
            return math.sin((2 * n - x) * ang), math.cos((2 * n - x) * ang)
        x -= 2 * n  # second quadrant
        if x < n:
            return -math.sin(x * ang), math.cos(x * ang)
        return -math.cos((2 * n - x) * ang), math.sin((2 * n - x) * ang)
    x = 8 * n - x
    if x < 2 * n:  # third quadrant
        if x < n:
            return math.cos(x * ang), -math.sin(x * ang)
        return math.sin((2 * n - x) * ang), -math.cos((2 * n - x) * ang)
    x -= 2 * n  # fourth quadrant
    if x < n:
        return -math.sin(x * ang), -math.cos(x * ang)
    return -math.cos((2 * n - x) * ang), -math.sin((2 * n - x) * ang)


def sincos_2pibyn(n, idx):
    """sincos_2pibyn<double>(n)[idx] (pocketfft_hdronly.h:329) for an integer array
    idx, as (re, im) float64 arrays: the angle 0.25 pi / n in long double rounded to
    double, two tables of libm values (``math.cos`` and ``math.sin`` call the C
    library, as ``std::cos`` and ``std::sin`` do) and their double products."""
    assert np.finfo(np.longdouble).nmant >= 63, "needs the x87 long double"
    ang = float((np.longdouble(0.25) * PI_HEADER) / np.longdouble(n))
    nval = (n + 2) // 2
    shift = 1
    while (1 << shift) * (1 << shift) < nval:
        shift += 1
    mask = (1 << shift) - 1
    v1 = [(1.0, 0.0)] + [_calc(i, n, ang) for i in range(1, mask + 1)]
    count = (nval + mask) // (mask + 1)
    v2 = [(1.0, 0.0)] + [_calc(i * (mask + 1), n, ang) for i in range(1, count)]
    v1, v2 = np.array(v1), np.array(v2)
    idx = np.asarray(idx, dtype=np.int64)
    first = 2 * idx <= n
    idx = np.where(first, idx, n - idx)
    x1, x2 = v1[idx & mask], v2[idx >> shift]
    re = x1[:, 0] * x2[:, 0] - x1[:, 1] * x2[:, 1]
    im = x1[:, 0] * x2[:, 1] + x1[:, 1] * x2[:, 0]
    return re, np.where(first, im, -im)


def complex_of(re, im):
    """The complex128 array of (re, im), signed zeros kept."""
    z = np.empty(re.shape, np.complex128)
    z.real, z.imag = re, im
    return z


def test_every_twiddle_is_comp_twiddles_value():
    ulp1 = np.longdouble(2.0**-52)
    for n in layout_lengths():
        for real in (False, True):
            p = plan(n, real)
            table = p["twiddles"]
            (at, m, comp, sign), fixed = table_items(p)
            cos, sin = exact_cos_sin(m, n)
            re, im = sincos_2pibyn(n, m)
            if real:
                # bit for bit the header's values, and close to the exact ones
                header = np.where(comp == 0, re, im) * sign
                assert differing_words(table[at], header) == 0, n
                values = table[at].astype(np.longdouble)
                exact = np.where(comp == 0, cos, sin) * sign
                fixed = np.array(fixed, dtype=np.int64)
                assert (table[fixed] == 1.0).all()
                assert (table[fixed + 1].view(np.uint64) == 0).all()  # +0
                # the slots comp_twiddle() leaves unset (even ido) are +0
                taken = np.concatenate([at, fixed, fixed + 1])
                unset = np.setdiff1d(np.arange(len(table)), taken)
                assert (table[unset].view(np.uint64) == 0).all(), n
                assert len(np.unique(taken)) == len(taken), n
            else:
                assert sorted(at.tolist()) == list(range(len(table))), n
                assert differing_words(table[at], complex_of(re, im)) == 0, n
                values = np.concatenate([table[at].real, table[at].imag])
                values = values.astype(np.longdouble)
                exact = np.concatenate([cos, sin])
            err = np.abs(values - exact)
            assert (err <= 2 * ulp1).all(), (n, real, float(err.max() / ulp1))


# ---------------------------------------------------------------------------
# Execution order
# ---------------------------------------------------------------------------


def expected_execution(p, forward):
    """cfftp::pass_all and rfftp::exec: the passes in order, each (factor, in, out,
    l1, ido), and the result's buffer (0 the line, 1 the scratch)."""
    fact, n, real = p["factors"].tolist(), p["n"], p["real"]
    p1, p2, steps = 0, 1, []
    if real and forward:  # r2hc: factors in reverse, l1 from n down
        l1 = n
        for k in reversed(range(len(fact))):
            ip = fact[k]
            ido = n // l1
            l1 //= ip
            src = p1
            p1, p2 = p2, p1
            if ip not in REAL_PASSES:  # radfg; std::swap (p1,p2); std::swap (p1,p2)
                p1, p2 = p2, p1
            steps.append((k, src, p1, l1, ido))
        return steps, p1
    l1 = 1
    for k, ip in enumerate(fact):
        ido = n // (ip * l1)
        src = p1
        p1, p2 = p2, p1
        if not real and ip not in COMPLEX_PASSES:  # passg: the extra swap
            p1, p2 = p2, p1
        steps.append((k, src, p1, l1, ido))
        l1 *= ip
    return steps, p1


def test_the_order_of_execution_is_the_headers():
    for n in layout_lengths():
        for real in (False, True):
            p = plan(n, real)
            for direction, forward in (("forward", True), ("backward", False)):
                e = p[direction]
                steps, result = expected_execution(p, forward)
                columns = (e["factor"].tolist(), e["in"].tolist(), e["out"].tolist())
                got = [
                    (k, i, o, int(p["l1"][k]), int(p["ido"][k]))
                    for k, i, o in zip(*columns, strict=True)
                ]
                assert got == steps, (n, real, direction)
                assert e["result"] == result, (n, real, direction)


def test_the_execution_of_a_few_plans():
    # 567 real: forward radfg (7) first, in place, then radf3 x 4; backward radb3 x 4
    # then radbg
    p = plan(567, True)
    assert p["forward"]["factor"].tolist() == [4, 3, 2, 1, 0]
    assert p["forward"]["in"].tolist() == [0, 0, 1, 0, 1]
    assert p["forward"]["out"].tolist() == [0, 1, 0, 1, 0]
    assert p["forward"]["result"] == 0
    assert p["backward"]["out"].tolist() == [1, 0, 1, 0, 1]
    assert p["backward"]["result"] == 1
    # 13 complex: passg keeps its result in the line
    p = plan(13, False)
    assert p["forward"]["out"].tolist() == [0] and p["forward"]["result"] == 0
    # length 1: no pass
    for real in (False, True):
        p = plan(1, real)
        assert p["factors"].size == 0 and p["forward"]["factor"].size == 0
        assert p["forward"]["result"] == 0 and p["twsize"] == 0


# ---------------------------------------------------------------------------
# Pass constants
# ---------------------------------------------------------------------------


def rounded(x, bits):
    """The Fraction x rounded to nearest, ties to even, to a `bits`-bit significand."""
    if x == 0:
        return x
    e = abs(x).numerator.bit_length() - abs(x).denominator.bit_length()
    if Fraction(2) ** e > abs(x):
        e -= 1
    scale = Fraction(2) ** (bits - 1 - e)
    return Fraction(round(x * scale)) / scale


def test_the_pass_constants():
    got = ext._pocketfft_constants()
    assert set(got) == set(CONSTANTS)
    for name, (literal, hexvalue) in CONSTANTS.items():
        assert float.hex(got[name]) == hexvalue, name
        if literal is not None:  # x86-64 long double: 64 bits, then double
            gcc = float(rounded(rounded(Fraction(Decimal(literal)), 64), 53))
            assert float.hex(gcc) == hexvalue, name
    assert got["pass8.hsqt2"].hex() == "0x1.6a09e667f3bcdp-1"
    assert got["radb3.2taui"] == 2 * got["radb3.taui"]


# ---------------------------------------------------------------------------
# Oracles
# ---------------------------------------------------------------------------


def words(a):
    return np.ascontiguousarray(a).reshape(-1).view(np.uint64)


def differing_words(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    return int((words(a) != words(b)).sum())


def image(rng, ny, nx):
    """Random normal values with rows of +0, -0, subnormals and +-2^1000."""
    x = rng.standard_normal((ny, nx))
    if ny > 4:
        x[1] = 0.0
        x[2] = -0.0
        x[3] = rng.integers(-1000, 1000, nx) * 5e-324
        x[4] = np.where(rng.random(nx) < 0.5, -1.0, 1.0) * 2.0**1000
    return x


def spectrum(rng, ny, nx):
    """A random half spectrum with rows of (-0, +0), subnormals and +-2^1000."""
    hx = nx // 2 + 1
    s = rng.standard_normal((ny, hx)) + 1j * rng.standard_normal((ny, hx))
    if ny > 3:
        s[1] = complex(-0.0, 0.0)
        tiny = rng.integers(-1000, 1000, (2, hx)) * 5e-324
        s[2] = tiny[0] + 1j * tiny[1]
        s[3] = 2.0**1000 * (np.where(rng.random(hx) < 0.5, -1.0, 1.0) + 1j)
    return s


#: (ny, nx): degenerate shapes, odd and even rows, Bluestein (89 and 101 complex,
#: 191 real), passg and radfg (13, 17), radfg/radbg 7 and 11, the port's
#: single-block grid 72^2.
SHAPES = [
    (1, 1), (1, 2), (2, 1), (1, 7), (6, 1), (2, 2), (3, 5), (8, 9), (13, 17),
    (16, 16), (72, 72), (77, 121), (101, 64), (5, 191), (89, 30),
]  # fmt: skip


@pytest.mark.parametrize("nthreads", [1, 4])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_rfft2_half_is_the_columns_of_the_rows(shape, nthreads):
    ny, nx = shape
    x = image(np.random.default_rng(ny * 1000 + nx), ny, nx)
    before = x.copy()
    rows = ext._pocketfft_lines("r2c", x, 1.0)
    columns = ext._pocketfft_lines("c2c_forward", np.ascontiguousarray(rows.T), 1.0)
    got = ext._pocketfft_rfft2_half(x, nthreads)
    assert got.shape == (ny, nx // 2 + 1) and got.dtype == np.complex128
    assert differing_words(got, columns.T) == 0
    assert differing_words(x, before) == 0


@pytest.mark.parametrize("nthreads", [1, 4])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_irfft2_half_is_the_rows_of_the_columns(shape, nthreads):
    ny, nx = shape
    spec = spectrum(np.random.default_rng(ny * 1000 + nx + 1), ny, nx)
    before = spec.copy()
    columns = ext._pocketfft_lines("c2c_backward", np.ascontiguousarray(spec.T), 1.0)
    fct = 1.0 / (float(nx) * float(ny))
    rows = ext._pocketfft_lines("c2r", np.ascontiguousarray(columns.T), fct, nx)
    got = ext._pocketfft_irfft2_half(spec, nx, ny, nthreads)
    assert got.shape == (ny, nx) and got.dtype == np.float64
    assert differing_words(got, rows) == 0
    assert differing_words(spec, before) == 0


@pytest.mark.parametrize("n", [1, 2, 3, 8, 13, 72, 89, 191, 567, 1000])
def test_the_lines_are_pocketffts_transforms(n):
    rng = np.random.default_rng(n)
    x = rng.standard_normal((3, n))
    z = rng.standard_normal((3, n)) + 1j * rng.standard_normal((3, n))
    h = rng.standard_normal((3, n // 2 + 1)) + 1j * rng.standard_normal((3, n // 2 + 1))
    fct, lines = 0.375, ext._pocketfft_lines
    close = functools.partial(np.testing.assert_allclose, rtol=1e-12, atol=1e-12 * n)
    close(lines("r2c", x, fct), np.fft.rfft(x) * fct)
    close(lines("c2r", h, fct, n), np.fft.irfft(h, n) * n * fct)
    close(lines("c2c_forward", z, fct), np.fft.fft(z) * fct)
    close(lines("c2c_backward", z, fct), np.fft.ifft(z) * n * fct)
    assert lines("r2c", x, fct, n).shape == (3, n // 2 + 1)
    img = rng.standard_normal((5, n))
    spec = np.fft.rfft2(img)
    close(ext._pocketfft_rfft2_half(img), spec)
    close(ext._pocketfft_irfft2_half(spec, n, 5), np.fft.irfft2(spec, s=(5, n)))


def test_the_entries_check_their_arguments():
    lines, x = ext._pocketfft_lines, np.zeros((2, 8))
    z = np.zeros((2, 8), np.complex128)
    z5 = z[:, :5].copy()
    with pytest.raises(ValueError, match="kind must be"):
        lines("rfft", x, 1.0)
    with pytest.raises(TypeError, match="float64"):
        lines("r2c", z, 1.0)
    with pytest.raises(TypeError, match="complex128"):
        lines("c2c_forward", x, 1.0)
    with pytest.raises(TypeError, match="float64"):
        lines("r2c", x.astype(np.float32), 1.0)
    with pytest.raises(ValueError, match="2-D"):
        lines("r2c", np.zeros(8), 1.0)
    with pytest.raises(ValueError, match="C-contiguous"):
        lines("r2c", np.zeros((8, 4)).T, 1.0)
    with pytest.raises(ValueError, match="c2r needs n"):
        lines("c2r", z5, 1.0)
    with pytest.raises(ValueError, match="c2r needs n"):
        lines("c2r", z5, 1.0, 10)
    with pytest.raises(ValueError, match="n must be 0"):
        lines("c2c_backward", z, 1.0, 7)
    assert lines("c2r", z5, 1.0, 9).shape == (2, 9)
    assert lines("c2r", z5, 1.0, 8).shape == (2, 8)
    with pytest.raises(TypeError, match="float64"):
        ext._pocketfft_rfft2_half(z)
    with pytest.raises(TypeError, match="complex128"):
        ext._pocketfft_irfft2_half(x, 8, 2)
    with pytest.raises(ValueError, match="shape"):
        ext._pocketfft_irfft2_half(z5, 10, 2)
    with pytest.raises(ValueError, match="nx must be"):
        ext._pocketfft_irfft2_half(z5, -1, 2)
    for kind in KINDS:  # no line, nothing to transform
        empty = np.zeros((0, 8), np.float64 if kind == "r2c" else np.complex128)
        assert lines(kind, empty, 1.0, 14 if kind == "c2r" else 0).shape[0] == 0
    # lines of length 0: the header's r2c would leave its [L][1] output unwritten
    for count in (0, 3):
        with pytest.raises(ValueError, match="r2c needs lines of length n >= 1"):
            lines("r2c", np.zeros((count, 0)), 1.0)
    assert lines("c2c_forward", np.zeros((3, 0), np.complex128), 1.0).shape == (3, 0)


def test_only_the_dev_module_has_the_entries():
    # the entries are inside bindings.cpp's #if ASP_DEVICE blocks: the fast module
    # is built from its base bytes, without them (DESIGN §4 P1, §6.1)
    fast = pytest.importorskip(
        "astroviper._kernels.fast.aspclean._aspclean_fast_ext",
        reason="fast Asp module not built",
        exc_type=ModuleNotFoundError,
    )
    names = {
        "_pocketfft_plan", "_pocketfft_constants", "_pocketfft_column_schedule",
        "_pocketfft_column_kernels", "_pocketfft_row_schedule", "_pocketfft_row_kernels",
        "_pocketfft_grid_schedule", "_pocketfft_grid_kernels", "_pocketfft_lines",
        "_pocketfft_rfft2_half", "_pocketfft_irfft2_half",
    }  # fmt: skip
    assert {name for name in dir(ext) if name.startswith("_pocketfft")} == names
    assert not [name for name in dir(fast) if "pocketfft" in name]
    assert ext.__name__.rsplit(".", 1)[-1] == "_aspclean_dev_ext"


# ---------------------------------------------------------------------------
# The column schedule (host)
# ---------------------------------------------------------------------------

#: The lengths of the complex engine's tests: the 483 supported lengths up to 8192
#: (6400 among them, a global-memory row on an RTX 3090) and 9000, 484 distinct.
COLUMN_LENGTHS = [*SMOOTH, 9000]
IN, OUT, SCRATCH = driver.IN, driver.OUT, driver.SCRATCH


def test_the_column_kernels():
    names = ext._pocketfft_column_kernels()
    passes = [
        f"pocketfft_col_pass<{ip}, {fwd}>"
        for fwd in ("true", "false")
        for ip in COMPLEX_PASSES
    ]
    assert names == [*passes, "pocketfft_col_final"]
    assert len(set(COLUMN_LENGTHS)) == len(COLUMN_LENGTHS) == 484


def test_every_kernel_of_the_source_is_named():
    # every __global__ of pocketfft_exact.cu has a name expression (the driver's,
    # from the host's lists), and every name expression is one of them; the PTX
    # audit's .entry count then checks that each name compiles to one kernel
    source = _runtime.module_source(driver.SOURCE)
    defined = re.findall(r"__global__\s+void\s+(\w+)\s*\(", source)
    assert len(defined) == len(set(defined))
    named = {name.split("<", 1)[0] for name in driver.kernel_names(ext)}
    assert named == set(defined)


def expected_column_launches(p, forward, in_place):
    """The rule of ``column_schedule``, transcribed: (kernel, factor, ip, l1, ido,
    tw, src, dst, scale, items) per launch, from the plan's execution order."""
    n, e = p["n"], p["forward" if forward else "backward"]
    columns = (e["factor"].tolist(), e["in"].tolist(), e["out"].tolist())
    steps = list(zip(*columns, strict=True))
    final = "pocketfft_col_final"
    if not steps:  # c[0] *= fct
        src = OUT if in_place else IN
        return [(final, 0, 0, 0, 0, 0, src, OUT, driver.SCALE_ALWAYS, n)]
    count = len(steps)
    if in_place:  # the header's buffers: the line is OUT, its scratch SCRATCH
        srcs = [OUT if i == 0 else SCRATCH for _, i, _ in steps]
        dsts = [OUT if o == 0 else SCRATCH for _, _, o in steps]
        fused = e["result"] == 0
    else:  # the last pass writes OUT
        dsts = [OUT if (count - 1 - j) % 2 == 0 else SCRATCH for j in range(count)]
        srcs = [IN, *dsts[:-1]]
        fused = True
    scales = [driver.SCALE_NEVER] * count
    if fused:
        scales[-1] = driver.SCALE_UNLESS_ONE
    launches = []
    for (k, _, _), src, dst, scale in zip(steps, srcs, dsts, scales, strict=True):
        ip, l1, ido = (int(p[key][k]) for key in ("factors", "l1", "ido"))
        kernel = f"pocketfft_col_pass<{ip}, {'true' if forward else 'false'}>"
        tw = int(p["tw_offset"][k])
        launches.append((kernel, k, ip, l1, ido, tw, src, dst, scale, l1 * ido))
    if not fused:  # c[i] = ch[i]*fct, or the copy
        launches.append(
            (final, count, 0, 0, 0, 0, SCRATCH, OUT, driver.SCALE_UNLESS_ONE, n)
        )
    return launches


def test_the_column_schedule():
    keys = ("factor", "ip", "l1", "ido", "tw", "src", "dst", "scale", "items")
    for n in COLUMN_LENGTHS:
        p = plan(n, False)
        for forward in (True, False):
            for in_place in (False, True):
                s = ext._pocketfft_column_schedule(n, forward, in_place)
                assert (s["n"], s["forward"], s["in_place"]) == (n, forward, in_place)
                columns = [s["kernel"], *(s[key].tolist() for key in keys)]
                got = list(zip(*columns, strict=True))
                assert got == expected_column_launches(p, forward, in_place), n
                buffers = {b for launch in got for b in launch[6:8]}
                assert s["uses_scratch"] == (SCRATCH in buffers)
                assert differing_words(s["twiddles"], p["twiddles"]) == 0
                for launch in got:
                    if launch[2]:  # a pass reads one buffer and writes another
                        assert launch[6] != launch[7], (n, launch)
                    assert launch[7] != IN, (n, launch)  # the input is not written
                    assert IN not in launch[6:8] or not in_place
                    assert launch[0] in driver.kernel_names(ext)
                assert got[-1][7] == OUT


def test_the_column_schedule_of_a_few_lengths():
    # 1: the length-1 case, c[0] *= fct whatever fct
    s = ext._pocketfft_column_schedule(1, True)
    assert s["kernel"] == ["pocketfft_col_final"] and s["scale"].tolist() == [2]
    assert not s["uses_scratch"]
    # 8: one pass, from the input straight to the output, with the multiply
    s = ext._pocketfft_column_schedule(8, False)
    assert s["kernel"] == ["pocketfft_col_pass<8, false>"]
    buffers = (s["src"].tolist(), s["dst"].tolist(), s["scale"].tolist())
    assert buffers == ([0], [1], [1])
    # 8 in place: the pass leaves its result in the scratch; the final copy
    s = ext._pocketfft_column_schedule(8, True, True)
    assert s["kernel"] == ["pocketfft_col_pass<8, true>", "pocketfft_col_final"]
    assert s["src"].tolist() == [1, 2] and s["dst"].tolist() == [2, 1]
    # 2048 = 8 8 8 4: out of place the passes write SCRATCH, OUT, SCRATCH, OUT
    s = ext._pocketfft_column_schedule(2048, True)
    assert s["ip"].tolist() == [8, 8, 8, 4] and s["dst"].tolist() == [2, 1, 2, 1]
    assert s["src"].tolist() == [0, 2, 1, 2] and s["scale"].tolist() == [0, 0, 0, 1]


@pytest.mark.parametrize("n", [13, 26, 89, 2017, 8191, 15015])
def test_lengths_off_the_device_have_no_column_schedule(n):
    with pytest.raises(ValueError, match="host only"):
        ext._pocketfft_column_schedule(n, True)


# ---------------------------------------------------------------------------
# The row schedule (host)
# ---------------------------------------------------------------------------

FIVE_SMOOTH = [n for n in SMOOTH if smooth(n, (2, 3, 5))]
#: The lengths of the row engine's tests: the supported lengths 1-8192 (483: the
#: 167 5-smooth ones, radf/radb 2-5 only, and 316 with radfg/radbg 7 or 11; 6400
#: among them) and 9000; beyond 6336 the global layout on an RTX 3090.
ROW_LENGTHS = COLUMN_LENGTHS
#: The row schedule's default limit of the shared layout: 99 KiB, 16 * 6336 bytes.
ROW_SHARED_BYTES = 101376
ROW_KEYS = ("factor", "ip", "l1", "ido", "tw", "tws", "src", "dst", "out", "items")
#: The named lengths of the generic real passes: factors 7, 7 7 and 11 11.
GENERIC_NAMED = (567, 1323, 6534)


def row_kernel(forward, layout):
    return f"pocketfft_row_{'r2c' if forward else 'c2r'}<{str(layout == 'shared').lower()}>"


def generic_items(ip, l1, ido, forward):
    """The work items of radfg's (forward) or radbg's phases as the device splits
    them (pairs: one per (j, k) at i = 0 and per (j, k, i, i + 1) at i > 0, j in
    [1, ipph)); a step's count is its widest phase's."""
    ipph, idl1 = (ip + 1) // 2, ido * l1
    pairs = (ipph - 1) * l1 * (ido + 1) // 2
    if forward:  # the twiddled pairs in place, the sums (l in [0, ipph)), the copy back
        phases = (pairs, ipph * idl1, idl1 + pairs)
    else:  # the copy in, the sums (l in [1, ipph)), CH2(ik, 0)'s sum, the pairs
        phases = (idl1 + pairs, (ipph - 1) * idl1, idl1, pairs)
    return max(phases)


def expected_row_schedule(p, forward, shared_bytes=ROW_SHARED_BYTES, force=False):
    """The rule of ``row_schedule``, transcribed: the steps (factor, ip, l1, ido,
    tw, tws, src, dst, out, items) of rfftp::exec's order with the header's buffers
    (the pass reads src and writes dst, the other buffer; its result is in out),
    and the launch: layout, kernel, shared bytes, work per block, threads, result,
    scale."""
    n, e = p["n"], p["forward" if forward else "backward"]
    steps = []
    columns = (e["factor"].tolist(), e["in"].tolist(), e["out"].tolist())
    for k, src, out in zip(*columns, strict=True):
        ip, l1, ido = (int(p[key][k]) for key in ("factors", "l1", "ido"))
        if ip in REAL_PASSES:
            items = l1 + (l1 if ido % 2 == 0 else 0) + l1 * ((ido - 1) // 2)
        else:
            items = generic_items(ip, l1, ido, forward)
        tw, tws = int(p["tw_offset"][k]), int(p["tws_offset"][k])
        steps.append((k, ip, l1, ido, tw, tws, src, 1 - src, out, items))
    layout = "global" if force or 16 * n > shared_bytes else "shared"
    widest = max([n // 2 + 1, *(s[-1] for s in steps)])
    return {
        "layout": layout,
        "kernel": row_kernel(forward, layout),
        "shared_bytes": 16 * n if layout == "shared" else 0,
        "work_doubles": 2 * n if layout == "global" else 0,
        "threads": min(256, -(-widest // 32) * 32),
        "result": e["result"],
        "scale": driver.SCALE_UNLESS_ONE if steps else driver.SCALE_ALWAYS,
        "steps": steps,
    }


def row_schedule_of(s):
    """The fields of an exported row schedule that ``expected_row_schedule``
    gives."""
    got = {key: s[key] for key in ("layout", "kernel", "shared_bytes", "work_doubles")}
    got.update({key: s[key] for key in ("threads", "result", "scale")})
    got["steps"] = list(zip(*(s[key].tolist() for key in ROW_KEYS), strict=True))
    return got


def test_the_row_kernels():
    names = ext._pocketfft_row_kernels()
    assert names == [
        "pocketfft_row_r2c<true>",
        "pocketfft_row_r2c<false>",
        "pocketfft_row_c2r<true>",
        "pocketfft_row_c2r<false>",
    ]


def test_the_row_schedule():
    assert len(FIVE_SMOOTH) == 167 and 6400 in FIVE_SMOOTH and len(ROW_LENGTHS) == 484
    generic = 0
    for n in ROW_LENGTHS:
        p = plan(n, True)
        for forward in (True, False):
            for shared_bytes, force in (
                (ROW_SHARED_BYTES, False),
                (48 * 1024, False),
                (ROW_SHARED_BYTES, True),
            ):
                s = ext._pocketfft_row_schedule(n, forward, shared_bytes, force)
                assert (s["n"], s["forward"]) == (n, forward)
                want = expected_row_schedule(p, forward, shared_bytes, force)
                assert row_schedule_of(s) == want, (n, forward, shared_bytes, force)
                # the device's step table: ip, l1, ido, tw, tws, src, dst, items
                table = [(*step[1:8], step[9]) for step in want["steps"]]
                assert s["steps"].dtype == np.int32 and s["steps"].shape == (
                    len(table),
                    8,
                )
                assert s["steps"].tolist() == [list(row) for row in table]
                assert differing_words(s["twiddles"], p["twiddles"]) == 0
                # the passes chain from the line, each writing the other buffer;
                # radfg's result stays in the buffer it reads (exec's extra swap)
                src = driver.LINE
                for step in want["steps"]:
                    assert step[6] == src and step[7] != step[6], (n, step)
                    radfg = forward and step[1] not in REAL_PASSES
                    assert step[8] == (step[6] if radfg else step[7]), (n, step)
                    src = step[8]
                    generic += step[1] not in REAL_PASSES
                    assert (
                        step[1] % 2 == 0 or step[3] % 2 == 1
                    )  # an odd factor's ido is odd
                assert s["result"] == src
    assert generic == 6 * 516  # the factors 7 and 11 of the 316 radfg/radbg lengths
    # the default limit: 16 n bytes up to 99 KiB (n <= 6336)
    assert (
        ext._pocketfft_row_schedule(6250, True)["layout"] == "shared"
    )  # 100,000 bytes
    assert (
        ext._pocketfft_row_schedule(6400, True)["layout"] == "global"
    )  # 102,400 bytes
    assert ext._pocketfft_row_schedule(3000, False, 48000)["layout"] == "shared"
    assert ext._pocketfft_row_schedule(3000, False, 47999)["layout"] == "global"


def test_the_row_schedule_of_a_few_lengths():
    # 1: no pass, c[0] *= fct whatever fct, in the line
    s = ext._pocketfft_row_schedule(1, True)
    assert s["ip"].size == 0 and s["steps"].shape == (0, 8)
    assert (s["result"], s["scale"], s["threads"]) == (0, driver.SCALE_ALWAYS, 32)
    assert (s["kernel"], s["shared_bytes"]) == ("pocketfft_row_r2c<true>", 16)
    # 2048 = rfftp 2 4 4 4 4 4: r2hc from the last factor, the result in the line
    s = ext._pocketfft_row_schedule(2048, True)
    assert s["ip"].tolist() == [4, 4, 4, 4, 4, 2] and s["l1"].tolist()[0] == 512
    assert s["src"].tolist() == [0, 1, 0, 1, 0, 1] and s["result"] == 0
    assert s["threads"] == 256 and s["shared_bytes"] == 32768
    # hc2r in order
    s = ext._pocketfft_row_schedule(2048, False, force_global=True)
    assert s["ip"].tolist() == [2, 4, 4, 4, 4, 4] and s["l1"].tolist()[0] == 1
    assert s["kernel"] == "pocketfft_row_c2r<false>"
    assert (s["shared_bytes"], s["work_doubles"]) == (0, 4096)
    # 9000 = rfftp 2 4 3 3 5 5 5: the global layout by default
    s = ext._pocketfft_row_schedule(9000, False)
    assert s["ip"].tolist() == [2, 4, 3, 3, 5, 5, 5] and s["layout"] == "global"


def test_the_row_schedule_of_the_named_generic_lengths():
    assert set(GENERIC_NAMED) <= set(NAMED)
    # (rfftp factors, twsize, tws offset per factor 7 or 11, layout)
    named = {
        567: ([3, 3, 3, 3, 7], 566, {4: 552}, "shared"),
        1323: ([3, 3, 3, 7, 7], 1332, {3: 1304, 4: 1318}, "shared"),
        6534: ([2, 3, 3, 3, 11, 11], 6550, {4: 6506, 5: 6528}, "global"),
    }
    for n, (fact, twsize, tws, layout) in named.items():
        p = plan(n, True)
        assert p["factors"].tolist() == fact and p["twsize"] == twsize
        for k, offset in tws.items():
            assert int(p["tws_offset"][k]) == offset
            assert int(p["tws_count"][k]) == 2 * fact[k]
        nf = len(fact)
        for forward in (True, False):
            s = ext._pocketfft_row_schedule(n, forward)
            order = list(reversed(range(nf))) if forward else list(range(nf))
            assert s["factor"].tolist() == order and s["layout"] == layout
            assert s["ip"].tolist() == [fact[k] for k in order]
            for j, k in enumerate(order):
                if k in tws:
                    assert s["tws"][j] == tws[k] and s["steps"][j][4] == tws[k]
            assert s["threads"] == 256
    # 567 r2hc: radfg (l1 81, ido 1) first, its result in the line; then radf3 x 4
    s = ext._pocketfft_row_schedule(567, True)
    assert s["src"].tolist() == [0, 0, 1, 0, 1] and s["dst"].tolist() == [1, 1, 0, 1, 0]
    assert s["out"].tolist() == [0, 1, 0, 1, 0] and s["result"] == 0
    assert (s["l1"][0], s["ido"][0], s["items"][0]) == (81, 1, 324)  # 4 x 81 sums
    # hc2r: radb3 x 4, then radbg into the scratch
    s = ext._pocketfft_row_schedule(567, False)
    assert s["src"].tolist() == [0, 1, 0, 1, 0] and s["out"].tolist() == [1, 0, 1, 0, 1]
    assert s["result"] == 1 and s["items"][4] == 324  # the copy in: 81 + 3 x 81
    # 1323 r2hc: two radfg in the line (the second twiddled, ido 7), then radf3 x 3
    s = ext._pocketfft_row_schedule(1323, True)
    assert s["src"].tolist() == [0, 0, 0, 1, 0] and s["out"].tolist() == [0, 0, 1, 0, 1]
    assert s["result"] == 1 and s["ido"].tolist()[:2] == [1, 7]
    assert s["items"].tolist()[:2] == [756, 756]  # 4 x 189 sums
    s = ext._pocketfft_row_schedule(1323, False)
    assert s["out"].tolist() == [1, 0, 1, 0, 1] and s["result"] == 1
    # 6534 (16 n bytes beyond 99 KiB): global; r2hc radfg 11 x 2 in the line
    s = ext._pocketfft_row_schedule(6534, True)
    assert s["src"].tolist() == [0, 0, 0, 1, 0, 1] and s["result"] == 0
    assert s["work_doubles"] == 2 * 6534 and s["shared_bytes"] == 0
    assert s["items"].tolist()[:2] == [6 * 594, 6 * 594]  # ipph x idl1


@pytest.mark.parametrize("n", [13, 26, 89, 2017, 8191, 15015])
def test_lengths_off_the_device_have_no_row_schedule(n):
    with pytest.raises(ValueError, match="host only"):
        ext._pocketfft_row_schedule(n, True)


# ---------------------------------------------------------------------------
# The 2-D schedule (host)
# ---------------------------------------------------------------------------

GRID_IMAGE, GRID_SPECTRUM, GRID_WORK = (
    driver.GRID_IMAGE,
    driver.GRID_SPECTRUM,
    driver.GRID_WORK,
)
#: The half spectra of the grids that one block transforms: at most 48 KiB.
GRID_BLOCK_BYTES = 48 * 1024
GRID_KERNELS = ["pocketfft_zero_rows", "pocketfft_grid_r2c", "pocketfft_grid_c2r"]
#: Lengths of the 2-D schedule's test: 1, one pass and several, odd and even
#: numbers of column passes, factors 7 and 11, the global rows (6534, 9000), and
#: lengths off the device (13: passg / radfg; 1023 = 3 11 31; 2017: Bluestein).
GRID_LENGTHS = (
    1, 2, 3, 4, 7, 8, 13, 16, 64, 72, 77, 121, 567, 1023, 1024, 1536, 2017, 6534,
    9000,
)  # fmt: skip


def test_the_grid_kernels():
    assert ext._pocketfft_grid_kernels() == GRID_KERNELS
    assert driver.ZERO_ROWS_KERNEL == GRID_KERNELS[0]


def expected_grid_schedule(nx, ny, forward, shared_bytes, allow_block, force):
    """The rule of ``grid_schedule``, transcribed: the path, the rows' factor,
    and for the launches the column schedule's mode and each launch's buffers."""
    hx = nx // 2 + 1
    rp, cp = plan(nx, True), plan(ny, False)
    fct = 1.0 if forward else 1.0 / (float(nx) * float(ny))
    want = {"hx": hx, "grid_bytes": 16 * ny * hx, "row_fct": fct.hex()}
    if not (rp["supported"] and cp["supported"]):
        return {**want, "path": "host"}
    want["rows"] = expected_row_schedule(rp, forward, shared_bytes, force)
    work = max(2 * ny * hx, 2 * nx)
    block_bytes = 16 * ny * hx + 8 * work
    if allow_block and 16 * ny * hx <= GRID_BLOCK_BYTES and block_bytes <= shared_bytes:
        want["columns"] = expected_column_launches(cp, forward, True)
        want.update(path="block", block_bytes=block_bytes, block_work=work)
        return want
    odd = len(cp["factors"]) % 2 == 1
    first = GRID_WORK if forward and odd else GRID_SPECTRUM
    second = GRID_SPECTRUM if first == GRID_WORK else GRID_WORK
    if odd:  # out of place: the input and the scratch on first, the output on second
        physical = {IN: first, SCRATCH: first, OUT: second}
    else:  # in place on first (the header's line), the scratch on second
        physical = {OUT: first, SCRATCH: second}
    want["columns"] = expected_column_launches(cp, forward, not odd)
    want["column_src"] = [physical[launch[6]] for launch in want["columns"]]
    want["column_dst"] = [physical[launch[7]] for launch in want["columns"]]
    want["result"] = second if odd else first
    rows = (GRID_IMAGE, first) if forward else (want["result"], GRID_IMAGE)
    want["rows_src"], want["rows_dst"] = rows
    used = {*want["column_src"], *want["column_dst"], *rows}
    want.update(path="launches", uses_work=GRID_WORK in used)
    return want


def grid_schedule_of(s):
    """The fields of an exported 2-D schedule that ``expected_grid_schedule``
    gives."""
    got = {key: s[key] for key in ("hx", "grid_bytes", "path")}
    got["row_fct"] = float.hex(s["row_fct"])
    if s["path"] == "host":
        return got
    got["rows"] = row_schedule_of(s["rows"])
    keys = ("factor", "ip", "l1", "ido", "tw", "src", "dst", "scale", "items")
    columns = [s["columns"]["kernel"], *(s["columns"][key].tolist() for key in keys)]
    got["columns"] = list(zip(*columns, strict=True))
    if s["path"] == "block":
        got["block_bytes"] = s["block_shared_bytes"]
        got["block_work"] = s["block_work_doubles"]
        assert s["block_threads"] == 256
        assert s["kernel"] == GRID_KERNELS[1 if s["forward"] else 2]
        return got
    got["column_src"] = s["column_src"].tolist()
    got["column_dst"] = s["column_dst"].tolist()
    got.update({key: s[key] for key in ("result", "rows_src", "rows_dst", "uses_work")})
    return got


def test_the_grid_schedule():
    paths = {"host": 0, "launches": 0, "block": 0}
    for ny in GRID_LENGTHS:
        for nx in GRID_LENGTHS:
            for forward in (True, False):
                for shared_bytes, allow_block, force in (
                    (None, False, False),  # the defaults: the one block is opt-in
                    (ROW_SHARED_BYTES, True, False),
                    (ROW_SHARED_BYTES, False, True),
                    (48 * 1024, True, False),
                ):
                    if shared_bytes is None:
                        s = ext._pocketfft_grid_schedule(nx, ny, forward)
                        args = (nx, ny, forward, ROW_SHARED_BYTES, False, False)
                    else:
                        args = (nx, ny, forward, shared_bytes, allow_block, force)
                        s = ext._pocketfft_grid_schedule(*args)
                    assert (s["nx"], s["ny"], s["forward"]) == (nx, ny, forward)
                    want = expected_grid_schedule(*args)
                    assert grid_schedule_of(s) == want, args
                    paths[s["path"]] += 1
                    assert (s["reason"] == "") == (s["path"] != "host")
                    if s["path"] != "launches":
                        continue
                    # the forward never writes the image and ends in the spectrum; no
                    # pass reads the buffer it writes; the rows meet the columns
                    src, dst = s["column_src"].tolist(), s["column_dst"].tolist()
                    for k, ip in enumerate(s["columns"]["ip"].tolist()):
                        assert ip == 0 or src[k] != dst[k], (args, k)
                        assert GRID_IMAGE not in (src[k], dst[k])
                    assert dst[-1] == s["result"]
                    if forward:
                        assert s["result"] == GRID_SPECTRUM
                        assert s["rows_dst"] == src[0] != GRID_IMAGE
                    else:
                        assert src[0] == GRID_SPECTRUM and s["rows_src"] == s["result"]
    assert min(paths.values()) > 0, paths


def test_the_grid_schedule_of_a_few_grids():
    # 72^2: 42,624 bytes of half spectrum: the launches by default; one block (+ the
    # columns' scratch) only when the caller opts in
    assert ext._pocketfft_grid_schedule(72, 72, True)["path"] == "launches"
    assert ext._pocketfft_grid_schedule(72, 72, False)["path"] == "launches"
    s = ext._pocketfft_grid_schedule(72, 72, True, allow_block=True)
    assert s["path"] == "block" and s["grid_bytes"] == 42624
    assert s["block_shared_bytes"] == 2 * 42624 and s["columns"]["in_place"]
    assert ext._pocketfft_grid_schedule(72, 72, True, 85247, True)["path"] == "launches"
    # 1 x 1000: the row's line and scratch (16,000 bytes) set the work area
    s = ext._pocketfft_grid_schedule(1000, 1, False, allow_block=True)
    assert s["path"] == "block" and s["block_work_doubles"] == 2000
    # 2048^2: columns 8 8 8 4 (even), in place on the spectrum, no final copy
    s = ext._pocketfft_grid_schedule(2048, 2048, True)
    assert s["path"] == "launches" and s["columns"]["ip"].tolist() == [8, 8, 8, 4]
    assert s["rows_dst"] == GRID_SPECTRUM and s["column_dst"].tolist() == [2, 1, 2, 1]
    # 4000 rows: columns 8 4 5 5 5 (odd): the rows write the work spectrum, the
    # first pass the spectrum
    s = ext._pocketfft_grid_schedule(4000, 4000, True)
    assert s["columns"]["ip"].tolist() == [8, 4, 5, 5, 5] and s["rows_dst"] == GRID_WORK
    assert s["column_src"].tolist() == [2, 1, 2, 1, 2]
    assert s["column_dst"].tolist() == [1, 2, 1, 2, 1]
    # backward, odd: the columns end in the work spectrum, which the rows read
    s = ext._pocketfft_grid_schedule(4000, 4000, False)
    assert s["result"] == GRID_WORK == s["rows_src"]
    assert s["row_fct"] == 1.0 / (4000.0 * 4000.0)
    # one column (ny = 1): c[0] *= 1 in place, no work spectrum
    s = ext._pocketfft_grid_schedule(6534, 1, True)
    assert s["path"] == "launches" and s["columns"]["kernel"] == ["pocketfft_col_final"]
    assert not s["uses_work"] and s["rows"]["layout"] == "global"
    with pytest.raises(ValueError, match="nx >= 1"):
        ext._pocketfft_grid_schedule(0, 4, True)


@pytest.mark.parametrize(
    "shape, reason",
    [
        ((1023, 1536), "column length 1023 has the factor 31 (above 11)"),
        ((1536, 1023), "row length 1023 has the factor 31 (above 11)"),
        ((2017, 2017), "row length 2017 takes Bluestein; column length 2017 takes"),
        ((16, 13), "row length 13 has the factor 13 (above 11)"),
    ],
    ids=["1023x1536", "1536x1023", "2017x2017", "16x13"],
)
def test_t15_grids_off_the_device_are_placed_on_the_host(shape, reason):
    ny, nx = shape
    for forward in (True, False):
        s = ext._pocketfft_grid_schedule(nx, ny, forward)
        assert s["path"] == "host" and s["reason"].startswith(reason)
        assert "rows" not in s and "columns" not in s


def test_t15_the_placement_follows_pocketffts_plan_rule():
    # every length up to 8192 as a row (rfftp or Bluestein) and as a column (cfftp
    # or Bluestein): on the device exactly when 11-smooth; Bluestein's (pocketfft's
    # rule, transcribed) and other plans with a factor above 11 on the host
    counts = {"device": 0, "bluestein": 0, "factor": 0}
    for n in range(1, 8193):
        for real in (True, False):
            nx, ny = (n, 1) if real else (1, n)
            s = ext._pocketfft_grid_schedule(nx, ny, True)
            assert (s["path"] != "host") == smooth(n), (n, real)
            bluestein = takes_bluestein(n, real)
            assert ("takes Bluestein" in s["reason"]) == bluestein, (n, real)
            if s["path"] != "host":
                counts["device"] += 1
            else:
                counts["bluestein" if bluestein else "factor"] += 1
    assert counts == {
        "device": 966,
        "bluestein": 4294 + 3189,
        "factor": 16384 - 966 - 7483,
    }


# ---------------------------------------------------------------------------
# The device engine (GPU): T14 for c2c
# ---------------------------------------------------------------------------


@pytest.fixture
def record(request, record_testsuite_property):
    """record(key, value): a measured value of this test, as the junit property
    ``<test name>.<key>`` of the test suite (pytest's per-test properties are not
    kept by the xunit2 format)."""
    return lambda key, value: record_testsuite_property(
        f"{request.node.name}.{key}", value
    )


@pytest.fixture(scope="module")
def engine():
    try:
        device = _runtime.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")
    engine = driver.Engine(device, ext)
    yield engine
    # the driver's cache of schedules and zero-row spectra (not registered with
    # _runtime.register_cache): freed with the module's tests
    with device.lock:
        engine.clear()


def test_the_device_constants_are_the_hosts(engine, record):
    # the module compile (NVRTC, or CuPy's cache) of the engine fixture
    record("module_s", round(engine.compile_s, 3))
    host = ext._pocketfft_constants()
    got = engine.constants()
    assert set(got) == set(host)
    assert list(got) == list(CONSTANTS)  # the device writes them in the host's order
    assert {name: float.hex(v) for name, v in got.items()} == {
        name: float.hex(host[name]) for name in got
    }


def t14_columns(rng, n):
    """T14's 8 columns of length n, a [n][8] complex128 array: random normal, a
    pattern of +0 and -0, subnormals, +-2^1000, an impulse at 0, one at a random
    index, a constant, and random values of exponents -300 to 300."""
    x = np.zeros((n, 8), np.complex128)
    x[:, 0] = complex_of(rng.standard_normal(n), rng.standard_normal(n))
    signs = rng.random((2, n)) < 0.5
    x[:, 1] = complex_of(np.where(signs[0], -0.0, 0.0), np.where(signs[1], -0.0, 0.0))
    tiny = rng.integers(-1000, 1001, (2, n)) * 5e-324
    x[:, 2] = complex_of(tiny[0], tiny[1])
    big = np.where(rng.random((2, n)) < 0.5, -1.0, 1.0) * 2.0**1000
    x[:, 3] = complex_of(big[0], rng.permutation(big[1]))
    x[0, 4] = complex(1.5, -0.25)
    x[rng.integers(n), 5] = complex(-0.75, 2.0)
    x[:, 6] = complex(0.3, -1.1)
    scale = 2.0 ** rng.integers(-300, 301, (2, n)).astype(np.float64)
    wide = rng.standard_normal((2, n)) * scale
    x[:, 7] = complex_of(wide[0], wide[1])
    return x


FACTORS = {
    "fct_1": lambda n, m: 1.0,
    "fct_1_over_nm": lambda n, m: 1.0 / (float(n) * float(m)),
}


@pytest.mark.parametrize("in_place", [False, True], ids=["out_of_place", "in_place"])
@pytest.mark.parametrize("factor", sorted(FACTORS))
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_t14_c2c_columns_are_pocketffts(engine, direction, factor, in_place, record):
    forward = direction == "forward"
    words = differing = 0
    bad = []
    for n in COLUMN_LENGTHS:
        x = t14_columns(np.random.default_rng([n, forward]), n)
        fct = FACTORS[factor](n, x.shape[1])
        want = ext._pocketfft_lines(f"c2c_{direction}", np.ascontiguousarray(x.T), fct)
        keep = []
        got = engine.c2c_columns(x, forward, fct, in_place, keep=keep)
        d = differing_words(np.ascontiguousarray(got.T), want)
        if not in_place:
            assert differing_words(keep[0], x) == 0, n  # the input is not written
        words += 2 * got.size
        differing += d
        if d:
            bad.append((n, d))
    record("lengths", len(COLUMN_LENGTHS))
    record("words", words)
    record("differing_words", differing)
    assert bad == []
    assert differing == 0


@pytest.mark.parametrize("m", [1, 3, 37])
def test_any_column_count_is_pocketffts(engine, m, record):
    words = differing = 0
    for n in (1, 2, 3, 7, 64, 77, 1323, 6534, 8192):
        rng = np.random.default_rng([n, m])
        x = complex_of(rng.standard_normal((n, m)), rng.standard_normal((n, m)))
        x[rng.random((n, m)) < 0.1] = complex(-0.0, 0.0)
        for direction in ("forward", "backward"):
            for fct in (1.0, 0.375):
                want = ext._pocketfft_lines(
                    f"c2c_{direction}", np.ascontiguousarray(x.T), fct
                )
                got = engine.c2c_columns(x, direction == "forward", fct)
                words += 2 * got.size
                differing += differing_words(np.ascontiguousarray(got.T), want)
    record("words", words)
    record("differing_words", differing)
    assert differing == 0


def zero_sign_columns(rng, n, m):
    """m columns of length n whose parts are -1, -0, +0 or +1: sums cancel exactly
    and give zeros of both signs, which only the header's own operations (sign
    flips on the bits, its order of operands) give the same signs."""
    parts = np.array([-1.0, -0.0, 0.0, 1.0])
    return complex_of(
        parts[rng.integers(4, size=(n, m))], parts[rng.integers(4, size=(n, m))]
    )


#: Lengths of one pass of each radix (the i = 0 butterflies), and of two to four
#: passes (i > 0, the twiddled butterflies, and the order of the passes).
ZERO_SIGN_LENGTHS = (2, 3, 4, 5, 7, 8, 11, 16, 24, 40, 56, 64, 77, 88, 121, 1000)


@pytest.mark.parametrize("n", ZERO_SIGN_LENGTHS)
def test_zeros_get_the_headers_signs(engine, n, record):
    x = zero_sign_columns(np.random.default_rng([n, 0]), n, 4096 if n <= 121 else 256)
    lines = np.ascontiguousarray(x.T)
    words = differing = 0
    for direction in ("forward", "backward"):
        for fct, in_place in ((1.0, False), (0.5, True)):
            want = ext._pocketfft_lines(f"c2c_{direction}", lines, fct)
            got = engine.c2c_columns(x, direction == "forward", fct, in_place)
            words += 2 * got.size
            differing += differing_words(np.ascontiguousarray(got.T), want)
    record("words", words)
    record("differing_words", differing)
    assert differing == 0


def test_the_engine_checks_its_input(engine):
    with pytest.raises(ValueError, match="complex128"):
        engine.c2c_columns(np.zeros((8, 2)), True, 1.0)
    with pytest.raises(ValueError, match="C-ordered"):
        engine.c2c_columns(np.zeros((2, 8), np.complex128).T, True, 1.0)
    with pytest.raises(ValueError, match="host only"):
        engine.c2c_columns(np.zeros((13, 2), np.complex128), True, 1.0)
    empty = np.zeros((16, 0), np.complex128)
    assert engine.c2c_columns(empty, True, 1.0).shape == (16, 0)


# ---------------------------------------------------------------------------
# The device engine (GPU): T14 for r2c and c2r (radix 2-5, radfg/radbg 7 and 11)
# ---------------------------------------------------------------------------


def t14_lines(rng, n):
    """T14's 8 real lines of length n, a [8][n] float64 array: random normal, a
    pattern of +0 and -0, subnormals, +-2^1000, an impulse at 0, one at a random
    index, a constant, and random values of exponents -300 to 300."""
    x = np.zeros((8, n))
    x[0] = rng.standard_normal(n)
    x[1] = np.where(rng.random(n) < 0.5, -0.0, 0.0)
    x[2] = rng.integers(-1000, 1001, n) * 5e-324
    x[3] = np.where(rng.random(n) < 0.5, -1.0, 1.0) * 2.0**1000
    x[4, 0] = 1.5
    x[5, rng.integers(n)] = -0.75
    x[6] = 0.3
    x[7] = rng.standard_normal(n) * 2.0 ** rng.integers(-300, 301, n).astype(np.float64)
    return x


def t14_half_lines(rng, n):
    """T14's 8 half spectra of lines of length n, a [8][n/2+1] complex128 array of
    the kinds of ``t14_columns``."""
    return np.ascontiguousarray(t14_columns(rng, n // 2 + 1).T)


def row_transform(engine, kind, x, n, fct, force_global=False, keep=None, threads=None):
    """The device's r2c or c2r of the lines x, and the oracle's."""
    if kind == "r2c":
        want = ext._pocketfft_lines("r2c", x, fct)
        got = engine.r2c_rows(x, fct, force_global, keep, threads)
    else:
        want = ext._pocketfft_lines("c2r", x, fct, n)
        got = engine.c2r_rows(x, n, fct, force_global, keep, threads)
    return got, want


def output_words(a):
    return a.size * (2 if a.dtype == np.complex128 else 1)


#: The row layouts of T14: the schedule's (shared memory when 16 n bytes fit the
#: device's limit, else global) and the global layout forced.
ROW_LAYOUTS = {"scheduled": False, "global": True}


@pytest.mark.parametrize("factor", sorted(FACTORS))
@pytest.mark.parametrize("layout", sorted(ROW_LAYOUTS))
@pytest.mark.parametrize("kind", ["r2c", "c2r"])
def test_t14_rows_are_pocketffts(engine, kind, layout, factor, record):
    force = ROW_LAYOUTS[layout]
    words = differing = 0
    bad, layouts, generic = [], {"shared": 0, "global": 0}, 0
    for n in ROW_LENGTHS:
        rng = np.random.default_rng([n, kind == "r2c", 3])
        x = t14_lines(rng, n) if kind == "r2c" else t14_half_lines(rng, n)
        fct = FACTORS[factor](n, x.shape[0])
        keep = []
        got, want = row_transform(engine, kind, x, n, fct, force, keep)
        assert differing_words(keep[0], x) == 0, n  # the input is not written
        d = differing_words(got, want)
        words += output_words(got)
        differing += d
        if d:
            bad.append((n, d))
        s = ext._pocketfft_row_schedule(n, kind == "r2c", engine.shared_bytes, force)
        layouts[s["layout"]] += 1
        generic += max(s["ip"].tolist(), default=1) > 5
    shared = sum(16 * n <= engine.shared_bytes for n in ROW_LENGTHS)
    assert layouts == (
        {"shared": 0, "global": len(ROW_LENGTHS)}
        if force
        else {"shared": shared, "global": len(ROW_LENGTHS) - shared}
    )
    record("shared_limit_bytes", engine.shared_bytes)
    assert generic == 316  # lengths with radfg/radbg (7 or 11)
    record("lengths", len(ROW_LENGTHS))
    record("generic_lengths", generic)
    record("shared_lengths", layouts["shared"])
    record("global_lengths", layouts["global"])
    record("words", words)
    record("differing_words", differing)
    assert bad == []
    assert differing == 0


@pytest.mark.parametrize("n", GENERIC_NAMED)
def test_the_named_generic_lengths_are_pocketffts(engine, n, record):
    # 567 = 3^4 7, 1323 = 3^3 7^2, 6534 = 2 3^3 11^2 (global by default): radfg and
    # radbg of ido 1 and, for 7^2 and 11^2, twiddled ones; 64 lines of T14's kinds
    words = differing = 0
    for kind in ("r2c", "c2r"):
        rng = np.random.default_rng([n, kind == "r2c", 4])
        lines = t14_lines if kind == "r2c" else t14_half_lines
        x = np.concatenate([lines(rng, n) for _ in range(8)])
        for force in (False, True):
            for fct in (1.0, 1.0 / (float(n) * 64.0)):
                keep = []
                got, want = row_transform(engine, kind, x, n, fct, force, keep)
                assert differing_words(keep[0], x) == 0
                words += output_words(got)
                differing += differing_words(got, want)
    record("words", words)
    record("differing_words", differing)
    assert differing == 0


#: Lengths of the row engine's other tests: one pass of each radix, several
#: passes, an even ido > 2 (radix 2 and 4's i = ido - 1 items), one and two
#: generic passes (7, 11; 49, 77, 1323: the second twiddled), the largest lengths
#: of either layout (6534: radfg/radbg 11 x 2 on the global layout).
ROW_CHECK_LENGTHS = (
    1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 15, 16, 49, 64, 77, 96, 1000, 1323, 4096,
    6250, 6534, 8192,
)  # fmt: skip


@pytest.mark.parametrize("lines", [1, 3, 37])
def test_any_line_count_and_block_size_is_pocketffts(engine, lines, record):
    words = differing = 0
    for n in ROW_CHECK_LENGTHS:
        rng = np.random.default_rng([n, lines])
        x = rng.standard_normal((lines, n))
        x[rng.random((lines, n)) < 0.1] = -0.0
        h = n // 2 + 1
        z = complex_of(rng.standard_normal((lines, h)), rng.standard_normal((lines, h)))
        for kind, data in (("r2c", x), ("c2r", z)):
            for force in (False, True):
                for threads in (None, 32, 96):
                    for fct in (1.0, 0.375):
                        got, want = row_transform(
                            engine, kind, data, n, fct, force, None, threads
                        )
                        words += output_words(got)
                        differing += differing_words(got, want)
    record("words", words)
    record("differing_words", differing)
    assert differing == 0


#: Lengths of one real pass of each radix (2, 3, 4, 5, 7, 11), and of two to four
#: passes (twiddles, odd and even ido; radfg/radbg after or before radix 2-5, and
#: two generic passes: 49, 77, 121, 154, twiddled).
ROW_ZERO_SIGN_LENGTHS = (
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    14,
    15,
    16,
    20,
    21,
    22,
    25,
    30,
    32,
    48,
    49,
    60,
    64,
    77,
    100,
    121,
    154,
    1000,
)


@pytest.mark.parametrize("n", ROW_ZERO_SIGN_LENGTHS)
def test_row_zeros_get_the_headers_signs(engine, n, record):
    rng = np.random.default_rng([n, 1])
    lines = 4096 if n <= 100 else 256
    parts = np.array([-1.0, -0.0, 0.0, 1.0])
    x = parts[rng.integers(4, size=(lines, n))]
    z = np.ascontiguousarray(zero_sign_columns(rng, n // 2 + 1, lines).T)
    words = differing = 0
    for kind, data in (("r2c", x), ("c2r", z)):
        for force, fct in ((False, 1.0), (True, 0.5)):
            got, want = row_transform(engine, kind, data, n, fct, force)
            words += output_words(got)
            differing += differing_words(got, want)
    record("words", words)
    record("differing_words", differing)
    assert differing == 0


def test_the_row_engine_checks_its_input(engine):
    with pytest.raises(ValueError, match="float64"):
        engine.r2c_rows(np.zeros((2, 8), np.complex128), 1.0)
    with pytest.raises(ValueError, match="C-ordered"):
        engine.r2c_rows(np.zeros((8, 2)).T, 1.0)
    with pytest.raises(ValueError, match="complex128"):
        engine.c2r_rows(np.zeros((2, 5)), 8, 1.0)
    with pytest.raises(ValueError, match="n/2 \\+ 1"):
        engine.c2r_rows(np.zeros((2, 5), np.complex128), 10, 1.0)
    with pytest.raises(ValueError, match="host only"):
        engine.r2c_rows(np.zeros((2, 13)), 1.0)
    assert engine.c2r_rows(np.zeros((2, 4), np.complex128), 7, 1.0).shape == (2, 7)
    assert engine.r2c_rows(np.zeros((0, 16)), 1.0).shape == (0, 9)
    assert engine.c2r_rows(np.zeros((0, 9), np.complex128), 16, 1.0).shape == (0, 16)
    device = engine.device
    with device.lock, device.cp.cuda.Device(device.id), device.stream:
        s = engine.row_schedule(1024, True, force_global=True)
        with pytest.raises(ValueError, match="work array"):
            engine.run_rows(s, None, None, 1, 1.0)
        # the global layout's work: 2 n doubles per block of the launch
        blocks = engine.row_blocks(s, 3)
        short = device.cp.empty(blocks * 2 * 1024 - 1, np.float64)
        with pytest.raises(ValueError, match="work array of 2 n per block"):
            engine.run_rows(s, None, None, 3, 1.0, short)


# ---------------------------------------------------------------------------
# The device engine (GPU): T15, the 2-D transforms
# ---------------------------------------------------------------------------

#: T15's shapes (ny, nx): 1 x n and n x 1 (one block when allowed, the launches,
#: the global rows: 6534, 9000), 2 x 2, 77 x 121 and 121 x 77 (7 11, 11^2), 72^2
#: (one block when allowed), 567^2 (3^4 7), 1024 x 1536 and 1536 x 1024.
T15_SHAPES = [
    *((1, n) for n in (1, 2, 7, 64, 77, 1000, 6534, 9000)),
    *((n, 1) for n in (2, 7, 64, 77, 1000, 6534, 9000)),
    (2, 2), (77, 121), (121, 77), (72, 72), (567, 567), (1024, 1536), (1536, 1024),
]  # fmt: skip
#: The 2-D paths of T15 (allow_block, force_global): one block allowed (opted in:
#: the schedule takes it where the grid fits), the launches (the default), the
#: launches with global rows.
T15_PATHS = {
    "block": (True, False),
    "launches": (False, False),
    "global": (False, True),
}


def zero_row_flags(x):
    """The rows of x whose bits are all +0."""
    return ~(words(x).reshape(x.shape) != 0).any(axis=1)


def expected_path(nx, ny, allow_block, shared_bytes):
    return ext._pocketfft_grid_schedule(nx, ny, True, shared_bytes, allow_block)["path"]


@pytest.mark.parametrize("path", sorted(T15_PATHS))
@pytest.mark.parametrize("shape", T15_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_t15_rfft2_half_is_the_headers(engine, shape, path, record):
    ny, nx = shape
    allow_block, force = T15_PATHS[path]
    x = image(np.random.default_rng([ny, nx, 15]), ny, nx)
    want = ext._pocketfft_rfft2_half(x)
    flags = zero_row_flags(x)
    total = differing = 0
    for zero_rows in (None, "detect", flags):
        info, keep = {}, []
        got = engine.rfft2_half(x, zero_rows, allow_block, force, info, keep)
        assert differing_words(keep[0], x) == 0  # the input is not written
        assert info["path"] == expected_path(nx, ny, allow_block, engine.shared_bytes)
        assert info["skipped"] == (0 if zero_rows is None else flags.sum())
        total += output_words(got)
        differing += differing_words(got, want)
    record("path", info["path"])
    record("skipped_rows", int(flags.sum()))
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


@pytest.mark.parametrize("path", sorted(T15_PATHS))
@pytest.mark.parametrize("shape", T15_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_t15_irfft2_half_is_the_headers(engine, shape, path, record):
    ny, nx = shape
    allow_block, force = T15_PATHS[path]
    spec = spectrum(np.random.default_rng([ny, nx, 16]), ny, nx)
    want = ext._pocketfft_irfft2_half(spec, nx, ny)
    before = spec.copy()
    total = differing = 0
    # all rows, the rows below a box edge, a middle range, the last row and none
    ranges = {
        (0, ny),
        (0, ny // 2 + 1),
        (ny // 3, ny - ny // 4),
        (ny - 1, ny),
        (ny, ny),
    }
    for rows in (None, *sorted(ranges)):
        info, keep = {}, []
        got = engine.irfft2_half(spec, nx, rows, allow_block, force, info, keep)
        assert differing_words(spec, before) == 0  # the host input is not written
        if info["path"] == "block":  # nor the device copy (the launches clobber it)
            assert differing_words(keep[0], spec) == 0
        assert info["path"] == expected_path(nx, ny, allow_block, engine.shared_bytes)
        r0, r1 = (0, ny) if rows is None else rows
        assert got.shape == (r1 - r0, nx)
        total += output_words(got)
        differing += differing_words(got, np.ascontiguousarray(want[r0:r1]))
    record("path", info["path"])
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


@pytest.mark.parametrize("path", sorted(T15_PATHS))
def test_t15_the_row_pruned_1440_grid(engine, path, record):
    # HL Tau's residual-component box grid: the forward of an image that is +0
    # outside the box rows [300, 1100), but for a row of -0 and one with a
    # subnormal, with the zero rows found by the device or given by the caller
    # (all of them, or only those below the box); the inverse of the rows below the
    # box's top edge, by = 1100
    n, by = 1440, 1100
    allow_block, force = T15_PATHS[path]
    rng = np.random.default_rng([n, 17])
    x = np.zeros((n, n))
    x[300:by, 200:1240] = rng.standard_normal((by - 300, 1040))
    x[1200] = -0.0
    x[1300, 7] = 5e-324
    flags = zero_row_flags(x)
    assert flags.sum() == n - (by - 300) - 2
    want = ext._pocketfft_rfft2_half(x)
    total = differing = 0
    for zero_rows, skipped in (
        ("detect", flags.sum()),
        (flags, flags.sum()),
        (np.arange(n) < 300, 300),
    ):
        info = {}
        got = engine.rfft2_half(x, zero_rows, allow_block, force, info)
        assert info["path"] == "launches" and info["skipped"] == skipped
        total += output_words(got)
        differing += differing_words(got, want)
    back = ext._pocketfft_irfft2_half(want, n, n)
    got = engine.irfft2_half(want, n, (0, by), allow_block, force)
    total += output_words(got)
    differing += differing_words(got, np.ascontiguousarray(back[:by]))
    record("skipped_rows", int(flags.sum()))
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


#: Grids of the one-block path: rows whose zero-row spectrum has a -0 (8, 72,
#: 1000), radix 2 to 11, a single column.
BLOCK_SHAPES = [(72, 72), (2, 2), (16, 16), (40, 77), (30, 8), (6, 1000), (64, 1)]


@pytest.mark.parametrize("shape", BLOCK_SHAPES, ids=str)
def test_t15_one_block_prunes_and_limits_rows(engine, shape, record):
    # the one-block path (opted in) with zero rows (+0 rows skipped; a -0 row
    # transformed) and row ranges, on an image and on a zero image (every row
    # pruned: the zero-row spectrum's signed zeros survive the columns), against
    # the header; without the opt-in these grids take the launches
    ny, nx = shape
    rng = np.random.default_rng([ny, nx, 18])
    x = rng.standard_normal((ny, nx))
    x[rng.random(ny) < 0.5] = 0.0
    x[0] = -0.0
    info = {}
    engine.rfft2_half(x, info=info)
    assert info["path"] == "launches"
    engine.irfft2_half(ext._pocketfft_rfft2_half(x), nx, info=info)
    assert info["path"] == "launches"
    total = differing = 0
    for picture in (x, np.zeros((ny, nx))):
        want = ext._pocketfft_rfft2_half(picture)
        for zero_rows in (None, "detect", zero_row_flags(picture)):
            info = {}
            got = engine.rfft2_half(picture, zero_rows, allow_block=True, info=info)
            assert info["path"] == "block"
            total += output_words(got)
            differing += differing_words(got, want)
        back = ext._pocketfft_irfft2_half(want, nx, ny)
        for r0, r1 in ((0, ny), (1, ny // 2 + 1), (ny // 2, ny // 2)):
            info = {}
            got = engine.irfft2_half(want, nx, (r0, r1), allow_block=True, info=info)
            assert info["path"] == "block"
            total += output_words(got)
            differing += differing_words(got, np.ascontiguousarray(back[r0:r1]))
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


#: Row lengths of the zero-row spectra: radix 2-5, 7, 11 and generic passes, both
#: layouts.
ZERO_SPECTRUM_LENGTHS = (
    1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 14, 22, 72, 77, 121, 567, 1000, 1323, 6534, 9000,
)  # fmt: skip


def test_t15_the_zero_row_spectra_are_the_headers(engine, record):
    differing, negative = 0, []
    device = engine.device
    for n in ZERO_SPECTRUM_LENGTHS:
        with device.lock, device.cp.cuda.Device(device.id), device.stream:
            first = engine.zero_spectrum(n)
            assert engine.zero_spectrum(n) is first  # computed once per length
            got = first.get()
            device.stream.synchronize()
        want = ext._pocketfft_lines("r2c", np.zeros((1, n)), 1.0)[0]
        differing += differing_words(got, want)
        if np.signbit(got.view(np.float64)).any():
            negative.append(n)
    record("lengths_with_negative_zeros", " ".join(map(str, negative)))
    record("differing_words", differing)
    assert differing == 0
    assert negative  # signed zeros: a zero row's spectrum is not all +0


def test_t15_the_device_finds_the_zero_rows(engine):
    rng = np.random.default_rng(19)
    x = rng.standard_normal((40, 333))
    x[[1, 5, 6, 39]] = 0.0
    x[7] = -0.0  # not +0
    x[8] = 0.0
    x[8, 100] = 5e-324  # not +0
    x[9] = 0.0
    x[9, 332] = -0.0
    device, cp = engine.device, engine.device.cp
    with device.lock, cp.cuda.Device(device.id), device.stream:
        flags = engine.zero_rows(cp.asarray(x)).get()
        assert engine.zero_rows(cp.zeros((0, 8))).size == 0
        device.stream.synchronize()
    assert flags.dtype == np.uint8 and np.flatnonzero(flags).tolist() == [1, 5, 6, 39]


#: Row lengths of the pruned r2c rows: radix 2-5, 7 and 11, both layouts.
PRUNED_ROW_LENGTHS = (1, 2, 7, 8, 64, 72, 77, 121, 567, 1000, 6534, 9000)


@pytest.mark.parametrize("layout", sorted(ROW_LAYOUTS))
def test_t15_pruned_rows_are_the_headers_r2c(engine, layout, record):
    # the r2c rows of rfft2_half's pruning on their own (in the 2-D result the
    # column sums absorb most signed zeros): rows of +0 (pruned) next to rows of
    # -0, of a subnormal, of +0 and -0 and random rows (transformed), with the
    # device's test and the caller's flags, fct 1 and 0.375 (the zero-row spectrum
    # of that fct), against the header's r2c of every row
    force = ROW_LAYOUTS[layout]
    total = differing = skipped = 0
    for n in PRUNED_ROW_LENGTHS:
        rng = np.random.default_rng([n, 21])
        x = rng.standard_normal((12, n))
        x[[0, 3, 4, 11]] = 0.0
        x[5] = -0.0
        x[6] = 0.0
        x[6, n - 1] = 5e-324
        x[7] = np.where(rng.random(n) < 0.5, -0.0, 0.0)
        flags = zero_row_flags(x)
        for fct in (1.0, 0.375):
            want = ext._pocketfft_lines("r2c", x, fct)
            for zero_rows in ("detect", flags):
                got = engine.r2c_rows(x, fct, force, zero_rows=zero_rows)
                total += output_words(got)
                differing += differing_words(got, want)
        skipped += int(flags.sum())
    record("skipped_rows", skipped)
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


#: Row lengths of the loop tests: radix 2-5, 7 and 11, the shared layout (up to
#: 1000) and the global one (6534, 9000: beyond 6336 on an RTX 3090).
ROW_LOOP_LENGTHS = (1, 2, 7, 64, 77, 1000, 6534, 9000)


def hold_row_blocks(monkeypatch, blocks):
    """Launch the row kernels with at most ``blocks`` blocks (both layouts), so
    that each block loops over several lines."""
    monkeypatch.setattr(
        driver.Engine,
        "row_blocks",
        lambda self, s, lines, threads=None: min(lines, blocks),
    )


@pytest.mark.parametrize("blocks", [1, 3, 5])
def test_the_row_kernels_loop_over_their_lines(engine, monkeypatch, blocks, record):
    # a launch of fewer blocks than lines (as the global layout's grid when the
    # lines outnumber the blocks the device holds at once): block b transforms the
    # lines b, b + blocks, ...; 13 lines, both layouts, r2c without pruning, with
    # the device's zero-row test and with the caller's flags (pruned rows inside a
    # block's loop, next to transformed ones), c2r, fct 1 and 0.375, against the
    # header (the driver's outputs start as driver.UNWRITTEN, so a line that no
    # block writes differs); the work array is 2 n doubles per block
    hold_row_blocks(monkeypatch, blocks)
    lines = 13
    total = differing = 0
    layouts = set()
    device, cp = engine.device, engine.device.cp
    for n in ROW_LOOP_LENGTHS:
        rng = np.random.default_rng([n, blocks, 22])
        x = rng.standard_normal((lines, n))
        x[[0, 4, 5, 12]] = 0.0
        x[6] = -0.0
        flags = zero_row_flags(x)
        h = n // 2 + 1
        z = complex_of(rng.standard_normal((lines, h)), rng.standard_normal((lines, h)))
        for force in (False, True):
            with device.lock, cp.cuda.Device(device.id), device.stream:
                for forward in (True, False):
                    s = engine.row_schedule(n, forward, force)
                    work = engine.row_work(s, lines)
                    if s["layout"] == "global":
                        assert work.size == blocks * 2 * n
                    else:
                        assert work is None
                    layouts.add(s["layout"])
                del work
            for fct in (1.0, 0.375):
                want = ext._pocketfft_lines("r2c", x, fct)
                for zero_rows in (None, "detect", flags):
                    got = engine.r2c_rows(x, fct, force, zero_rows=zero_rows)
                    total += output_words(got)
                    differing += differing_words(got, want)
                got, want = row_transform(engine, "c2r", z, n, fct, force)
                total += output_words(got)
                differing += differing_words(got, want)
    assert layouts == {"shared", "global"}
    record("blocks", blocks)
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


#: Grids of the 2-D loop test (ny, nx): rows of the shared layout and of the
#: global one (6534, 9000), radix 7 and 11, more rows than blocks; every column
#: length on the device (11-smooth).
LOOP_GRIDS = [(14, 9000), (33, 6534), (40, 77), (64, 1000), (121, 77)]


@pytest.mark.parametrize("path", ["launches", "global"])
@pytest.mark.parametrize("shape", LOOP_GRIDS, ids=lambda s: f"{s[0]}x{s[1]}")
def test_t15_on_fewer_row_blocks_than_rows(engine, monkeypatch, shape, path, record):
    # rfft2_half (unpruned, pruned by the device's test) and irfft2_half (all rows,
    # a row range) with the row launches held to 3 blocks, against the header
    hold_row_blocks(monkeypatch, 3)
    ny, nx = shape
    allow_block, force = T15_PATHS[path]
    rng = np.random.default_rng([ny, nx, 23])
    x = image(rng, ny, nx)
    x[[0, ny - 1]] = 0.0
    want = ext._pocketfft_rfft2_half(x)
    total = differing = 0
    for zero_rows in (None, "detect"):
        info = {}
        got = engine.rfft2_half(x, zero_rows, allow_block, force, info)
        assert info["path"] == "launches"
        total += output_words(got)
        differing += differing_words(got, want)
    spec = spectrum(rng, ny, nx)
    back = ext._pocketfft_irfft2_half(spec, nx, ny)
    for r0, r1 in ((0, ny), (1, ny - 2)):
        got = engine.irfft2_half(spec, nx, (r0, r1), allow_block, force)
        total += output_words(got)
        differing += differing_words(got, np.ascontiguousarray(back[r0:r1]))
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


#: Grids of the work test (ny, nx) with the row launches held to 8 blocks: rows of
#: the global layout (6534 and 9000, beyond 6336 on an RTX 3090) and of the shared
#: one (6000).
WORK_GRIDS = [(64, 6534), (48, 9000), (64, 6000)]


def pool_requests(cp, stream, call, *args):
    """The bytes of each request to CuPy's memory pool (``cp.empty`` and the
    like) that ``call(*args)`` makes, in order, recorded by a memory hook
    whether the pool serves it from a cached block or a new one. The caller
    holds the device lock, on its stream."""
    sizes = []

    class Requests(cp.cuda.MemoryHook):
        name = "pocketfft_exact_requests"

        def malloc_preprocess(self, device_id, size, mem_size):
            sizes.append(int(size))

    with Requests():
        call(*args)
    stream.synchronize()
    return sizes


def grid_requests(engine, ny, nx, force_global):
    """A 2-D forward and inverse of a ``[ny][nx]`` grid on the launches: the
    rows' layout, the row launches' blocks (forward, inverse), the pool
    requests of each call (their image, spectra and work spectrum are the
    caller's), and the output words and differing words against the header."""
    device, cp, stream = engine.device, engine.device.cp, engine.device.stream
    x = image(np.random.default_rng([ny, nx, 24]), ny, nx)
    want = ext._pocketfft_rfft2_half(x)
    back = ext._pocketfft_irfft2_half(want, nx, ny)
    with device.lock, cp.cuda.Device(device.id), stream:
        sf = engine.grid_schedule(nx, ny, True, False, force_global)
        sb = engine.grid_schedule(nx, ny, False, False, force_global)
        assert sf["path"] == sb["path"] == "launches"
        blocks = tuple(engine.row_blocks(s["rows"], ny) for s in (sf, sb))
        d_x, d_spec = cp.asarray(x), cp.asarray(want)
        out, work = engine.grid_buffers(sf)
        _, work_b = engine.grid_buffers(sb)
        img = cp.empty((ny, nx), np.float64)
        run_f, run_b = engine.rfft2_half_device, engine.irfft2_half_device
        requests = (
            pool_requests(cp, stream, run_f, sf, d_x, out, work),
            pool_requests(cp, stream, run_b, sb, d_spec, img, work_b),
        )
        got_f, got_b = out.get(), img.get()
        stream.synchronize()
        del d_x, d_spec, out, work, work_b, img
    words = output_words(got_f) + output_words(got_b)
    differing = differing_words(got_f, want) + differing_words(got_b, back)
    return sf["rows"]["layout"], blocks, requests, words, differing


def test_t15_the_global_rows_work_is_per_block(engine, monkeypatch, record):
    # The global row layout's work array is 2 n doubles per block of the launch,
    # and the launch takes at most the blocks the device holds at once (B), so the
    # row work of a grid is 16 n min(ny, B) bytes, not 16 n ny. The pool requests
    # of a 2-D forward and inverse (a memory hook) are that work array and nothing
    # else, none in the shared layout; outputs bitwise. (1) B of the global row
    # kernels of 6534 (256 threads; forced, since 16 n bytes fit the opt-in shared
    # memory of a GPU with more than the RTX 3090's 99 KiB): any number of lines
    # takes min(lines, B) blocks, B within the threads a multiprocessor runs (no
    # allocation). (2) The device's
    # own B: rows of 64 forced to the global layout, on more rows than B (1320 x
    # 64 on an RTX 3090). (3) B held to 8, so that small grids of long rows have
    # more rows than blocks.
    device, cp = engine.device, engine.device.cp
    properties = cp.cuda.runtime.getDeviceProperties(device.id)
    per_sm = int(properties["maxThreadsPerMultiProcessor"])
    resident = {}
    with device.lock, cp.cuda.Device(device.id), device.stream:
        for forward in (True, False):
            s = engine.row_schedule(6534, forward, True)
            assert s["layout"] == "global" and s["threads"] == 256
            blocks = engine.row_blocks(s, 10**6)
            assert 1 <= blocks <= device.sm_count * (per_sm // 256)
            assert engine.row_blocks(s, blocks + 1) == blocks
            assert engine.row_blocks(s, blocks - 1) == blocks - 1
            resident[s["kernel"]] = blocks
        # (2): the device's B of the forced global rows of 64, both ways
        nx = 64
        own = tuple(
            engine.row_blocks(engine.row_schedule(nx, f, True), 10**6)
            for f in (True, False)
        )
    record("resident_blocks", " ".join(f"{k}={v}" for k, v in resident.items()))
    record("multiprocessors", device.sm_count)
    total = differing = 0
    ny = next(m for m in SMOOTH if m > max(own))
    layout, blocks, requests, words, bad = grid_requests(engine, ny, nx, True)
    assert layout == "global" and blocks == own
    assert requests == ([16 * nx * own[0]], [16 * nx * own[1]]), (ny, own)
    record(f"{ny}x{nx}_global_row_blocks", " ".join(map(str, blocks)))
    record(f"{ny}x{nx}_row_work_bytes", " ".join(str(r[0]) for r in requests))
    total, differing = total + words, differing + bad
    # (3)
    held = 8
    monkeypatch.setattr(_runtime.Device, "max_blocks", lambda self, k, t: held)
    for ny, nx in WORK_GRIDS:
        layout, blocks, requests, words, bad = grid_requests(engine, ny, nx, False)
        assert layout == ("global" if 16 * nx > engine.shared_bytes else "shared")
        if layout == "global":
            assert blocks == (held, held) and 16 * nx * held < 16 * nx * ny
            assert requests == ([16 * nx * held], [16 * nx * held]), (ny, nx)
        else:
            assert blocks == (ny, ny) and requests == ([], []), (ny, nx)
        work_bytes = " ".join(map(str, sum(requests, []))) or "0"
        record(f"{ny}x{nx}_row_work_bytes", work_bytes)
        total, differing = total + words, differing + bad
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


@pytest.mark.parametrize(
    "shape", [(1023, 1536), (1536, 1023), (89, 64), (13, 13)], ids=str
)
def test_t15_the_driver_falls_back_to_the_host_off_the_device(engine, shape):
    # the test driver's fallback: a grid off the device is not run on it (the path
    # and the schedule's reason; the result is then the oracle's own, so it is not
    # compared with the oracle here), with the requested rows
    ny, nx = shape
    rng = np.random.default_rng([ny, nx, 20])
    x = rng.standard_normal((ny, nx))
    for forward in (True, False):
        reason = ext._pocketfft_grid_schedule(nx, ny, forward)["reason"]
        info = {}
        if forward:
            got = engine.rfft2_half(x, "detect", allow_block=True, info=info)
            assert got.shape == (ny, nx // 2 + 1) and got.dtype == np.complex128
        else:
            spec = np.zeros((ny, nx // 2 + 1), np.complex128)
            got = engine.irfft2_half(spec, nx, (1, ny - 1), True, info=info)
            assert got.shape == (ny - 2, nx) and got.dtype == np.float64
        assert info["path"] == "host" and info["reason"] == reason != ""


def test_the_2d_engine_checks_its_input(engine):
    with pytest.raises(ValueError, match="float64"):
        engine.rfft2_half(np.zeros((4, 4), np.complex128))
    with pytest.raises(ValueError, match="C-ordered"):
        engine.rfft2_half(np.zeros((8, 4)).T)
    with pytest.raises(ValueError, match="one flag per row"):
        engine.rfft2_half(np.zeros((4, 4)), np.zeros(3, bool))
    with pytest.raises(ValueError, match="detect"):
        engine.rfft2_half(np.zeros((4, 4)), "all")
    with pytest.raises(ValueError, match="complex128"):
        engine.irfft2_half(np.zeros((4, 3)), 4)
    with pytest.raises(ValueError, match="nx/2 \\+ 1"):
        engine.irfft2_half(np.zeros((4, 3), np.complex128), 6)
    for rows in ((3, 2), (0, 5), (-1, 2)):
        with pytest.raises(ValueError, match="r0 <= r1"):
            engine.irfft2_half(np.zeros((4, 3), np.complex128), 4, rows)
    # empty grids: nothing to transform, the host's (the oracle's) empty spectra
    for empty in (np.zeros((0, 8)), np.zeros((3, 0))):
        info = {}
        got = engine.rfft2_half(empty, info=info)
        assert got.shape == (empty.shape[0], empty.shape[1] // 2 + 1)
        assert got.dtype == np.complex128 and info["reason"] == "an empty grid"
    info = {}
    got = engine.irfft2_half(np.zeros((0, 5), np.complex128), 8, info=info)
    assert got.shape == (0, 8) and info["reason"] == "an empty grid"
    device = engine.device
    with device.lock, device.cp.cuda.Device(device.id), device.stream:
        s = engine.grid_schedule(4000, 4000, True)
        with pytest.raises(ValueError, match="work spectrum"):
            engine.rfft2_half_device(s, None, None)
        s = engine.grid_schedule(13, 16, True)
        with pytest.raises(ValueError, match="host"):
            engine.rfft2_half_device(s, None, None)


# ---------------------------------------------------------------------------
# The PTX audit (NVRTC, no device)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_engine_ptx_is_exact(arch, record):
    names = driver.kernel_names(ext)
    t0 = time.perf_counter()
    ptx = ptx_audit.module_ptx(driver.SOURCE, names, arch, prelude=driver.PRELUDE)
    record("nvrtc_s", round(time.perf_counter() - t0, 3))
    assert ptx.count(".entry ") == len(names)
    assert ptx_audit.violations(ptx, cvt=()) == []
    ops = {".".join(op) for op in ptx_audit.float_ops(ptx)}
    assert {"add.rn.f64", "sub.rn.f64", "mul.rn.f64"} <= ops
    record("float_ops", " ".join(sorted(ops)))
