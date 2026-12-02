"""Tests of the fast ``dft_predict`` (``kernels="dft=fast"``).

The implementation is called directly (``astroviper._kernels.impl``), so these
tests run in any session; the path of a call is read from the extension's
entry, which returns it. Small inputs only.

* The phasors are the reference's: the copied source text, and the bits (for
  finite turns), also of path B's staged evaluation through each chain count
  it stages.
* Path S is accurate: the oracle bounds (``oracles.py``) in the output dtype,
  per sample, on random and adversarial coherent inputs, against the exact
  sum and against the exact sum of the weights path S shares with the
  reference (at any phase, its phases being exact), and against the
  reference's error there (the plan's bound (2), which holds on the accuracy
  inputs, though path S's summation order breaks it on others, as on the
  folded-order strip); a slightly perturbed, a non-finite or a largest-float
  result fails the bounds, and a right finite one at the float32 overflow
  edge passes them.
* Path S is invariant: bitwise across thread counts, splits of the rows into
  calls, concurrent calls, and the generic and AVX2 routines (``isa="generic"``
  and ``"best"``, in process), also through the depth-blocked GEMM of wide
  images; an unknown ``isa`` raises ``ValueError``. The suite's option
  ``--kernels-isa`` sets the ``isa`` of the fast calls that the other tests
  compare.
* Coverage: every dtype pair, 1 to 4 polarizations, permuted and duplicated
  pol_map, several model planes, complex models, NaN outputs, skipped rows,
  misaligned arrays (read through aligned copies), the GIL released, and
  concurrent calls on disjoint rows of one vis_data (only the samples that
  the reference writes are written).
* Path B's engine R is the reference bit for bit, every word it writes or
  keeps: the prototype's 33 cases and an all-zero model (``B_CASES``,
  importable) at every thread count with ``_engine="R"`` (the default engine
  rule gives the dense mirror-symmetric planes of most of them engine O,
  which test_dft_fast_o.py checks against the oracle bounds), with the
  generic and the AVX2 routines (the entry's ``isa``, in process; and with
  the default engine, generic against AVX2), misaligned arrays, and the
  sparse w = 0 model that path S's cost rule leaves to it (D-B2, engine R by
  default).
* Path B is invariant and behaves as path S: bitwise across splits of the
  rows and of the channels into calls, concurrent calls on disjoint rows of
  one vis_data, the GIL released, misaligned arrays, pickled arrays and
  keyword calls, and the trace of the entry that ``resolve`` gives naming it;
  each with engine R and the reference's bits (forced, or on planes that the
  rule gives engine R), and with the default engine as an invariance check.
* The path of a call: w != 0 in a used row (a single 5e-324 included) takes
  path B, -0.0 is 0 and rows that are not used do not count; a scaled |w| of
  2^51, a NaN frequency or a NaN referenced model value declines.
* Declined calls are the reference's, bit for bit and exception for exception.
  (No test hands the reference a misaligned array: its binding reads one in
  place, which is undefined behaviour that UBSan reports.)
* Pickled arrays and keyword calls take path S, and the trace of the entry
  that ``resolve`` gives names each call's path.
* ``decide()`` gives the path that the call then takes on every case of this
  file whose path is known (paths S and B, routing and declined), by position
  and by name, with the engine of each model plane (path B's by the NumPy
  rule of test_dft_fast_o.py, engine R for D-B2), and writes nothing.
"""

import functools
import json
import pickle
import re
import socket
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels import impl
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform_cpp import (
    cos_sin_turns as reference_cos_sin_turns,
)
from tests.unit.kernels import oracles
from tests.unit.kernels.conftest import OPTIONS

ext = pytest.importorskip(
    "astroviper._kernels.fast.dft._dft_fast_ext",
    reason="fast DFT module not built",
    exc_type=ModuleNotFoundError,
)
fast_dft = pytest.importorskip(
    "astroviper._kernels.fast.dft", exc_type=ModuleNotFoundError
)
#: The isa of the fast calls that the tests compare (--kernels-isa).
ISA = OPTIONS["isa"]
fast = fast_dft.bind("dft_predict", isa=ISA)
reference = impl("dft", "dft_predict", "ref")
#: The fast entry with engine R on every plane of path B (the reference's
#: bits; by default the engine rule gives dense mirror-symmetric planes
#: engine O).
fast_r = impl("dft", "dft_predict", "fast", isa=ISA, _engine="R")

C = 299792458.0
EPS = 2.0**-53
REPO = Path(__file__).parents[3]
PARAMETERS = ("model", "vis_data", "uvw", "frequency_coord", "frequency_map")
PARAMETERS += ("time_map", "pol_map", "l", "m")
needs_oracle = pytest.mark.skipif(
    not oracles.AVAILABLE, reason="long double is double precision here"
)


# ---------------------------------------------------------------- inputs
def _axes(n_l, n_m, cell, offset=0.0):
    """l, m as xradio makes them (bitwise mirror pairs), m optionally shifted."""
    l = np.array([(i - n_l // 2) * (-1) * cell for i in range(n_l)])
    m = np.array([(j - n_m // 2 + offset) * cell for j in range(n_m)])
    return l, m


def _call(
    model,
    seed=0,
    n_time=2,
    n_baseline=24,
    frequency=(1.0e11,),
    cell=3e-5,
    uv_m=1.5e3,
    frequency_map=None,
    time_map=None,
    pol_map=None,
    m_offset=0.0,
):
    """The arguments of a w = 0 call (no vis_data) for a 5-D model."""
    rng = np.random.default_rng(seed)
    n_l, n_m = model.shape[3:]
    l, m = _axes(n_l, n_m, cell, m_offset)
    uvw = rng.uniform(-uv_m, uv_m, (n_time, n_baseline, 3))
    uvw[..., 2] = 0.0
    frequency = np.asarray(frequency, np.float64)
    maps = {
        "frequency_map": np.zeros(frequency.size)
        if frequency_map is None
        else frequency_map,
        "time_map": np.zeros(n_time) if time_map is None else time_map,
        "pol_map": np.arange(model.shape[2]) if pol_map is None else pol_map,
    }
    return {
        "model": model,
        "uvw": uvw,
        "frequency_coord": frequency,
        "l": l,
        "m": m,
    } | {k: np.asarray(v, np.int64) for k, v in maps.items()}


def _sky(seed, shape, complex_values=False):
    rng = np.random.default_rng(seed)
    sky = rng.uniform(0.0, 1e-3, shape)
    if complex_values:
        sky = sky + 1j * rng.uniform(-1e-4, 1e-4, shape)
    return sky


def _stokes_i(seed, n_l=24, n_m=24):
    """XX = YY bitwise (a Stokes I sky)."""
    plane = _sky(seed, (n_l, n_m))
    return np.stack([plane, plane])[None, None]


def _vis(call, dtype=np.complex128):
    shape = call["uvw"].shape[:2] + (len(call["frequency_coord"]), len(call["pol_map"]))
    return np.zeros(shape, dtype)


def _args(call, vis):
    return [call["model"], vis] + [call[k] for k in PARAMETERS[2:]]


def _run(function, call, dtype=np.complex128, threads=4, vis=None):
    vis = _vis(call, dtype) if vis is None else vis
    function(*_args(call, vis), processing_function_threads=threads)
    return vis


def _path(call, dtype=np.complex128, threads=4, vis=None, **options):
    """(path, vis) of the extension's call; options: isa (by default the
    suite's, ``ISA``), _core, _engine."""
    vis = _vis(call, dtype) if vis is None else vis
    options = {"isa": ISA} | options
    path = ext.dft_predict(
        *_args(call, vis), processing_function_threads=threads, **options
    )
    return path, vis


# ---------------------------------------------------------------- the oracle bounds
def _plane_terms(call):
    """``(..., 3)``: per model plane (time, channel) of the call, path S's
    terms of the bounds:

    * L, its longest summation chain: kept rows + folded columns, a kept
      column of m > 0 folded with a kept one of -m (bitwise), once per value,
      as dft_pack.cpp folds them;
    * kappa, the largest r^2 / (1 - r^2) over its non-zero pixels, the
      condition of n = sqrt(1 - l^2 - m^2) (a relative error of n, shared by
      both kernels, up to about (kappa + 1) eps);
    * its products and quotients per sample and pass (the weights M / n of the
      kept pixels, kept rows x folded columns in the GEMM, kept rows in the
      row sums), each of which rounds by up to 2^-1075 absolute when its
      result is subnormal (a sum of subnormal values is exact): with the two
      passes (cos and sin), an underflow allowance of their number x 2^-1074.
    """
    model = np.asarray(call["model"])
    referenced = sorted(set(call["pol_map"].tolist()))
    l, m = call["l"], call["m"]
    r2 = l[:, None] ** 2 + m[None, :] ** 2
    terms = np.zeros(model.shape[:2] + (3,))
    for plane in np.ndindex(model.shape[:2]):
        nonzero = (model[plane][referenced] != 0).any(axis=0)
        rows = int(nonzero.any(axis=1).sum())
        kept = m[nonzero.any(axis=0)]
        pairs = len(set(kept[kept > 0].tolist()) & set((-kept[kept < 0]).tolist()))
        columns = kept.size - pairs
        kappa = (r2[nonzero] / (1 - r2[nonzero])).max(initial=0.0)
        terms[plane] = rows + columns, kappa, nonzero.sum() + rows * columns + rows
    return terms


def _ulp(x, dtype):
    """The spacing of the output dtype's numbers at |x|, as long double: that
    of its last binade from its largest number up (where np.spacing gives inf,
    or NaN past it), so that a bound neither waives a wrong result there nor
    fails a right one; NaN only for a NaN x."""
    info = np.finfo(np.dtype(dtype))
    top = float(np.nextafter(info.max, info.dtype.type(0)))
    with np.errstate(over="ignore", invalid="ignore"):
        y = np.minimum(np.abs(x).astype(np.float64), top).astype(info.dtype)
        return np.spacing(y).astype(oracles.LONG)


def _violations(call, v_fast, v_ref, v_ref128=None, keep=True):
    """Where the per-sample bounds fail, per real component:

    (1) |V_fast - V_or| <= (L + 2 pi T + 8 + kappa) eps sum|M/n| + U
        + 1/2 ulp_out: the bound of plan_v2 (dft_design) against the exact
        sum V_or, with L the chain length of the sample's plane and T the
        sample's largest |u l| + |v m| + |w (n - 1)|, made valid for all
        inputs by two terms that vanish elsewhere (``_plane_terms``): kappa
        for n near the horizon, and the underflow allowance U = (products and
        quotients) x 2^-1074 for subnormal values;
    (2) |V_fast - V_or| <= |V_ref - V_or| + (16 + kappa) eps sum|M/n| + U
        + 1 ulp_out: the plan's bound (2), path S at least as close to the
        exact sum as the reference, with the same two terms (the weights'
        error, which both kernels share bit for bit, can exceed 16 eps
        sum|M/n| only through kappa or U, and the reference's other errors
        can cancel part of it at a sample). It is checked on the inputs
        here, but it is not a per-sample bound: path S's own rounding error
        is bounded by its chain length only, as in (1t), and its folded order
        (mirror pairs, then unpaired columns) can sum a bright pixel before
        faint ones that the reference sums first, where the reference is the
        closer (``test_folded_order_keeps_the_chain_bounds``);
    (1t) |V_fast - V_kw| <= (L + 8) eps sum|W| + U + 1/2 ulp_out against
        V_kw, the exact sum of the weights W that path S shares with the
        reference (``oracles.predict(kernel_weights=True)``): path S's own
        arithmetic, with no 2 pi T term, so that a non-exact path S shows at
        any phase (its own error is a few eps sum|W| where the roundings of
        its sums do not line up, up to about L eps sum|W| where they do, and
        up to U where its values are subnormal);
    (c64) complex64 outputs: |V_fast - V_ref| <= 1 ulp32 + the bound (1) + the
        error of the reference's complex128 result ``v_ref128``, where the
        reference's complex64 result is finite (where it overflowed, (2) is
        void too, and (1) and (1t) judge path S).

    Path S's phases are exact (``dft_s_kernels.inc``), so its error does not
    grow with T, while the reference's does (it rounds u l, v m and their sum,
    up to about 2 pi T eps sum|M/n|). The weights' error, which both kernels
    share bit for bit, reaches about kappa eps sum|M/n| near the horizon (and
    U for subnormal values) and stands on both sides of (2); where the
    roundings of path S's sums do not line up, as on the accuracy inputs
    here, its own error is a few eps sum|W| beyond U, and (2) holds.

    ulp_out is that of the largest of |V_oracle| and |V_fast| (and |V_ref| for
    bound (2)) in the output dtype (``_ulp``). Only the predicted samples
    count (``keep`` excludes others, such as NaN outputs); a NaN or infinite
    output there fails (1) and (1t), and (2) and (c64) as well where the
    reference's output is finite. Returns ``{criterion: number of failing
    components}``.
    """
    exact, norm, turns = oracles.predict(**call)
    weighted, norm_weighted, _ = oracles.predict(**call, kernel_weights=True)
    used = np.isfinite(norm) & keep
    terms = _plane_terms(call)[
        call["time_map"][:, None, None, None],
        call["frequency_map"][None, None, :, None],
    ]
    chain, kappa, products = (
        np.broadcast_to(terms[..., k], norm.shape)[used] for k in range(3)
    )
    underflow = products * 2.0**-1074
    phase = 2 * np.pi * turns[used]
    budgets = (
        (chain + phase + 8 + kappa) * EPS * norm[used] + underflow,
        (16 + kappa) * EPS * norm[used] + underflow,
        (chain + 8) * EPS * norm_weighted[used] + underflow,
    )
    budget, budget2, budget_weighted = (b.astype(oracles.LONG) for b in budgets)
    failed = {"bound1": 0, "bound2": 0, "bound1t": 0, "complex64": 0}
    for part in (np.real, np.imag):
        x_or, x_kw = part(exact[used]), part(weighted[used])
        x_fast = part(v_fast[used]).astype(oracles.LONG)
        x_ref = part(v_ref[used]).astype(oracles.LONG)
        dtype = v_fast.real.dtype
        ulp = _ulp(np.maximum(np.abs(x_or), np.abs(x_fast)), dtype)
        ulp2 = _ulp(
            np.maximum(np.maximum(np.abs(x_or), np.abs(x_fast)), np.abs(x_ref)), dtype
        )
        ulp_weighted = _ulp(np.maximum(np.abs(x_kw), np.abs(x_fast)), dtype)
        # Each bound counts the components it cannot confirm (not error <=
        # budget), so that a NaN, which compares false, fails it.
        error = np.abs(x_fast - x_or)
        failed["bound1"] += int(np.sum(~(error <= budget + ulp / 2)))
        failed["bound2"] += int(
            np.sum(~(error <= np.abs(x_ref - x_or) + budget2 + ulp2))
        )
        failed["bound1t"] += int(
            np.sum(~(np.abs(x_fast - x_kw) <= budget_weighted + ulp_weighted / 2))
        )
        if v_fast.dtype == np.complex64:
            ref128 = np.abs(part(v_ref128[used]).astype(oracles.LONG) - x_or)
            ulp32 = _ulp(np.maximum(np.abs(x_fast), np.abs(x_ref)), np.float32)
            with np.errstate(invalid="ignore"):  # inf - inf where both are
                close = np.abs(x_fast - x_ref) <= ulp32 + budget + ref128
            failed["complex64"] += int(np.sum(~close & np.isfinite(x_ref)))
    return failed


ACCURATE = {"bound1": 0, "bound2": 0, "bound1t": 0, "complex64": 0}


def _assert_accurate(call, dtype=np.complex128, threads=4):
    """Path S is taken, and its result is within the oracle bounds."""
    path, v_fast = _path(call, dtype, threads)
    assert path == "S"
    v_ref = _run(reference, call, dtype, threads)
    v_ref128 = (
        _run(reference, call, np.complex128, threads) if dtype == np.complex64 else None
    )
    assert _violations(call, v_fast, v_ref, v_ref128) == ACCURATE


# ---------------------------------------------------------------- the phasors
def _definitions(text):
    constants = dict(re.findall(r"constexpr double (k\w+) = ([^;]+);", text))
    functions = re.findall(
        r"^(?:template <[^>\n]*>\n)?inline \w+ "
        r"(?:round_to_integer|reduce_turns|cos_sin_of_turns)\(.*?^\}",
        text,
        re.M | re.S,
    )
    names = ["kTwoPi", "kRoundMagic", "kTwoTo51", "kTwoTo52"]
    names += [f"kSin{i}" for i in range(6)] + [f"kCos{i}" for i in range(6)]
    return {k: constants[k] for k in names}, functions


def test_phasors_are_a_verbatim_copy_of_the_reference():
    gridders = "src/astroviper/processing_functions/imaging/gridders"
    ref_text = (
        REPO
        / gridders
        / "direct_fourier_transform_cpp/src/direct_fourier_transform.cpp"
    ).read_text()
    fast_text = (
        REPO / "src/astroviper/_kernels/fast/dft/src/dft_s_kernels.inc"
    ).read_text()
    ref_constants, ref_functions = _definitions(ref_text)
    fast_constants, fast_functions = _definitions(fast_text)
    assert fast_constants == ref_constants
    assert len(ref_functions) == 3 and fast_functions == ref_functions


def test_phasors_are_bitwise_the_reference():
    """For finite turns below 2^51 in magnitude, the range that path S's guard
    keeps (|u l|, |v m| < 2^51), as the turns here are; at 2^51 and above the
    reference's cos_sin_turns reduces the turns otherwise (its
    cos_sin_of_turns<true>, since #480), and path S declines such calls. For a
    NaN or infinite turn both give NaN, with another sign bit or payload."""
    rng = np.random.default_rng(1)
    edges = [
        0.0,
        -0.0,
        5e-324,
        -5e-324,
        1e-300,
        2.0**-60,
        0.125,
        0.25,
        0.375,
        0.5,
        2.0**51 - 0.5,
    ]
    edges += [np.nextafter(x, s) for x in (0.125, 0.25, 0.5, 1.0) for s in (0.0, 2.0)]
    turns = np.concatenate(
        [
            edges,
            np.negative(edges),
            np.arange(-64, 65) / 8,
            rng.uniform(-0.6, 0.6, 20000),
            rng.uniform(-1e9, 1e9, 20000),
            rng.standard_normal(2000) * 2.0 ** rng.integers(-60, 50, 2000),
        ]
    )
    for got, expected in zip(
        ext.cos_sin_turns(turns, isa=ISA), reference_cos_sin_turns(turns), strict=True
    ):
        assert got.tobytes() == expected.tobytes()


def _staged_turns():
    """1e5 finite turns, the edges first: +-0, subnormals, the ends of
    2^50 .. 2^51 - 1 and 1e15, then k/8 and k/4 and their neighbours 1 ulp
    away, subnormals, 2^50 .. 2^51 - 1, around 1e15 and uniform values."""
    rng = np.random.default_rng(3)
    tiny = np.finfo(np.float64).smallest_normal
    edges = [0.0, 5e-324, tiny - 5e-324, tiny, 2.0**50, 2.0**51 - 1, 1e15]
    edges += [np.nextafter(1e15, 0.0), np.nextafter(1e15, 2e15)]
    multiples = np.concatenate([np.arange(-64, 65) / 8, np.arange(-64, 65) / 4])
    below, above = np.nextafter(multiples, -np.inf), np.nextafter(multiples, np.inf)
    subnormals = rng.integers(1, 2**52, 2000, dtype=np.uint64).view(np.float64)
    large = rng.integers(4 * 2**50, 4 * (2**51 - 1), 5000) / 4  # quarters
    parts = [edges, np.negative(edges), below, multiples, above]
    parts += [subnormals, np.negative(subnormals)]
    parts += [large, np.negative(large), 1e15 + rng.uniform(-1e3, 1e3, 1000)]
    parts.append(rng.uniform(-1e6, 1e6, 20000))
    turns = np.concatenate(parts)
    return np.concatenate([turns, rng.uniform(-0.6, 0.6, 100_000 - turns.size)])


def test_staged_phasors_are_bitwise_the_reference():
    """Path B's phasors (engine R, design test 3): the reference's
    cos_sin_of_turns evaluated node by node across lanes and pixels gives its
    bits on 1e5 finite turns and on every count from 1 to 70, which take each
    chain count that it stages (16, 12, 8 and 4 vectors, then 1 to 4 vectors
    with a padded last one), the edges included."""
    turns = _staged_turns()
    assert turns.size == 100_000 and np.isfinite(turns).all()
    calls = [turns] + [turns[:count] for count in range(1, 71)]
    for part in calls:
        staged = ext.cos_sin_turns_staged(part, isa=ISA)
        for got, expected in zip(staged, reference_cos_sin_turns(part), strict=True):
            np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))


# ---------------------------------------------------------------- accuracy
def _depth_blocked_call():
    """3 x 2048 pixels: 1025 folded columns, three depth steps of the GEMM's
    micro-kernel (kDepth = 344), the last one partial, as for HL Tau."""
    return _call(_sky(19, (1, 1, 2, 3, 2048)), n_time=1, n_baseline=20, cell=3e-6)


@needs_oracle
@pytest.mark.parametrize(
    "case",
    [
        "stokes_i",
        "uv_zero_rows",
        "constant_model",
        "strip_1xn",
        "opposite_large_phases",
        "wide_field",
        "m_without_mirrors",
        "near_mirrors_large_phases",
        "near_horizon",
        "subnormal_model",
        "depth_blocked",
        "cancelling_phase_roundings",
        "huge_phases",
    ],
)
def test_path_s_is_within_the_oracle_bounds(case):
    if case == "stokes_i":
        call = _call(_stokes_i(2), n_baseline=40)
    elif case == "uv_zero_rows":  # every phase 0: the coherent sum of all weights
        call = _call(_stokes_i(3))
        call["uvw"][:, :8] = 0.0
    elif case == "constant_model":
        call = _call(np.full((1, 1, 1, 24, 24), 0.37), uv_m=30.0)
    elif case == "strip_1xn":
        call = _call(_sky(4, (1, 1, 1, 1, 96)), uv_m=50.0)
    elif case == "opposite_large_phases":  # |u l| up to ~1e5 turns, of both signs
        model = np.zeros((1, 1, 1, 24, 24))
        model[0, 0, 0, [1, 23, 2, 22], [1, 23, 22, 2]] = [1.0, 0.8, 0.6, 0.4]
        model[0, 0, 0, 10:14, 10:14] = 1e-3
        call = _call(model, cell=1e-3, uv_m=3e4, n_baseline=60)
    elif case == "wide_field":  # |l|, |m| up to 0.3: n down to 0.9
        call = _call(_stokes_i(5, 21, 21), cell=0.03, uv_m=1e3, frequency=(1.4e9,))
    elif case == "m_without_mirrors":  # a 0.3-pixel shift: no pairs, unfolded
        call = _call(_stokes_i(6), m_offset=0.3)
    elif case == "near_mirrors_large_phases":  # m_b = -m_a + 1 ulp: not folded
        call = _call(_stokes_i(16), uv_m=8e4)  # T up to about 2e4 turns
        half = np.flatnonzero(call["m"] > 0)[::2]
        call["m"][half] = np.nextafter(call["m"][half], 1.0)
    elif case == "near_horizon":  # n down to 4.5e-6 at the corners: kappa 5e10
        call = _call(_stokes_i(17, 6, 6), uv_m=1.0)
        call["l"] = np.array([-0.6, -0.36, -0.12, 0.12, 0.36, 0.6])
        edge = 0.8 - 1.25e-11
        call["m"] = np.array([-edge, -0.48, -0.16, 0.16, 0.48, edge])
    elif case == "subnormal_model":  # every weight and sum below 2^-1022
        call = _call(_stokes_i(18) * 1e-310)
    elif case == "cancelling_phase_roundings":
        # One pixel, u and v of 2e4 to 9e4 turns (f = c): at about 5 % of these
        # samples the reference's rounding of u l + v m cancels much of its
        # roundings of u l and v m, so that a path S with those two roundings
        # alone fails bound (2) (the first sample is the WP3 verification's
        # worst: 2.4e4 eps sum|M/n| off, the reference 1.2e3).
        call = _call(
            np.ones((1, 1, 1, 1, 1)), n_time=1, n_baseline=2000, frequency=(C,)
        )
        call["l"], call["m"] = np.array([0.0371]), np.array([-0.0613])
        uv = np.random.default_rng(2026).uniform(2e4, 9e4, (2000, 2))
        uv[0] = 22579.416710392346, 84623.62315537463
        call["uvw"][0, :, :2] = uv
    elif case == "huge_phases":  # |u l| + |v m| up to about 7e9 turns
        call = _call(_stokes_i(24, 8, 8), cell=1e-3, uv_m=3e9)
    else:
        call = _depth_blocked_call()
    _assert_accurate(call)


@needs_oracle
def test_the_bounds_detect_a_perturbed_result():
    """At the sample of the largest phase (T about 6000 turns), bound (1t)
    detects an error of (L + 16) eps sum|W| beyond path S's own, which bounds
    (1) and (2) cannot see there (the reference is farther off); an error of
    1e-11 sum|W| fails all three."""
    call = _call(_stokes_i(7), uv_m=3e4)
    path, v_fast = _path(call)
    v_ref = _run(reference, call)
    assert path == "S" and _violations(call, v_fast, v_ref) == ACCURATE
    weighted, norm, turns = oracles.predict(**call, kernel_weights=True)
    k = np.unravel_index(np.nanargmax(turns), turns.shape)
    chain = _plane_terms(call)[0, 0, 0]
    sign = 1.0 if v_fast[k].real >= weighted[k].real else -1.0
    for error, failed in (
        ((chain + 16) * EPS * norm[k], {"bound1t": 1}),
        (1e-11 * norm[k], {"bound1": 1, "bound2": 1, "bound1t": 1}),
    ):
        perturbed = v_fast.copy()
        perturbed[k] += sign * error
        assert _violations(call, perturbed, v_ref) == ACCURATE | failed


@needs_oracle
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, "largest"])
@pytest.mark.parametrize("imaginary", [False, True])
def test_the_bounds_detect_a_non_finite_or_largest_result(dtype, bad, imaginary):
    """A NaN, infinite or largest-float part of a predicted sample fails every
    bound (np.spacing of the largest float is inf, which _ulp avoids)."""
    call = _call(_stokes_i(7, 12, 12))
    path, v_fast = _path(call, dtype)
    v_ref = _run(reference, call, dtype)
    v_ref128 = _run(reference, call) if dtype == np.complex64 else None
    assert path == "S" and _violations(call, v_fast, v_ref, v_ref128) == ACCURATE
    value = np.finfo(dtype).max if bad == "largest" else bad
    (v_fast.imag if imaginary else v_fast.real)[0, 0, 0, 0] = value
    failed = {"bound1": 1, "bound2": 1, "bound1t": 1}
    failed |= {"complex64": 1} if dtype == np.complex64 else {}
    assert _violations(call, v_fast, v_ref, v_ref128) == ACCURATE | failed


@needs_oracle
@pytest.mark.parametrize(
    "m_cells, values, v_ref_real",
    [  # T = 2^128 - 2^103, from which float32 rounds to inf
        # exact T + 2^75: both kernels sum T - 2^75, the largest float32
        (
            [-1, 2, 3, 4, 5, 6, 7, 8, 9],
            [2.0**128 - 2.0**103 - 2.0**75] + [2.0**73] * 8,
            None,
        ),
        # exact T - 2^75, the largest float32 in path S; the reference sums T
        (
            [-3, -2, -1, 1, 2],
            [2.0**128 - 2.0**103 - 2.0**77] + [3 * 2.0**73] * 4,
            np.inf,
        ),
    ],
)
def test_the_bounds_pass_at_the_float32_overflow_edge(m_cells, values, v_ref_real):
    """complex64 sums at the threshold where float32 rounds to inf (1 x n
    strips at u = v = 0): path S gives the largest float32 in both, the
    reference too in the first and inf in the second; neither fails path S."""
    largest = float(np.finfo(np.float32).max)
    model = np.array(values).reshape(1, 1, 1, 1, len(values))
    call = _call(model, n_time=1, n_baseline=1, frequency=(C,))
    call["uvw"][...] = 0.0
    call["l"] = np.array([0.0])
    call["m"] = np.array(m_cells) * 1e-12
    path, v_fast = _path(call, np.complex64)
    v_ref = _run(reference, call, np.complex64)
    v_ref128 = _run(reference, call)
    assert path == "S" and v_fast.item() == largest
    assert v_ref.item() == (largest if v_ref_real is None else v_ref_real)
    assert _violations(call, v_fast, v_ref, v_ref128) == ACCURATE


@needs_oracle
def test_folded_order_keeps_the_chain_bounds():
    """Bound (2) is not a per-sample bound. A 1 x 65 strip at u = v = 0: 1.0 at
    the one positive m and 64 pixels of 2^-53 at m < 0. The reference sums the
    faint pixels first and gets the exact 1 + 2^-47; path S sums the bright
    pixel's mirror pair first, and adds each faint pixel to 1.0 in vain (64 eps
    sum|M/n| off). Bounds (1) and (1t), which allow path S its chain length
    (65), hold; bound (2), with the reference exact, fails."""
    delta = 1e-12
    model = np.array([2.0**-53] * 64 + [1.0]).reshape(1, 1, 1, 1, 65)
    call = _call(model, n_time=1, n_baseline=1, frequency=(C,))
    call["uvw"][...] = 0.0
    call["l"] = np.array([0.0])
    call["m"] = np.array([-k * delta for k in range(64, 0, -1)] + [delta])
    path, v_fast = _path(call)
    v_ref = _run(reference, call)
    assert path == "S" and v_fast.item() == 1.0 and v_ref.item() == 1.0 + 2.0**-47
    assert _violations(call, v_fast, v_ref) == ACCURATE | {"bound2": 1}


@needs_oracle
@pytest.mark.parametrize(
    "model_dtype", [np.float32, np.float64, np.complex64, np.complex128]
)
@pytest.mark.parametrize("vis_dtype", [np.complex64, np.complex128])
def test_every_dtype_pair(model_dtype, vis_dtype):
    model = _sky(8, (1, 1, 2, 20, 16), np.dtype(model_dtype).kind == "c").astype(
        model_dtype
    )
    _assert_accurate(_call(model), vis_dtype)


@needs_oracle
@pytest.mark.parametrize(
    "m_pol, pol_map, complex_values",
    [
        (1, None, False),
        (2, None, True),
        (3, None, False),
        (4, None, True),
        (4, [3, 1, 0, 2], True),
        (2, [0, 0, 1], True),
        (4, [1, 1, 1, 1], False),
    ],
)
def test_polarizations_and_pol_maps(m_pol, pol_map, complex_values):
    _assert_accurate(
        _call(_sky(9, (1, 1, m_pol, 16, 18), complex_values), pol_map=pol_map)
    )


@needs_oracle
def test_linear_correlations_of_a_polarized_sky():
    """XX XY YX YY of I Q U V: equal-or-negated parts are summed once."""
    i, q, u, v = (_sky(10 + k, (16, 16)) - (0 if k == 0 else 5e-4) for k in range(4))
    correlations = np.stack([i + q, u + 1j * v, u - 1j * v, i - q])
    _assert_accurate(_call(correlations[None, None]))


@needs_oracle
def test_model_planes_and_maps():
    model = _sky(11, (2, 3, 2, 16, 14))
    model[:, :, :, :3] = 0.0  # zero rows
    model[:, :, :, :, 11:] = 0.0  # zero columns
    model[1, 2] = 0.0  # a plane without components
    call = _call(
        model,
        n_time=4,
        frequency=(1e11, 1.1e11, 2.3e11, 3.4e11),
        frequency_map=[2, 0, 1, 2],
        time_map=[0, 0, 1, 1],
    )
    _assert_accurate(call)


@needs_oracle
def test_unreferenced_polarizations_may_be_non_finite():
    model = _sky(12, (1, 1, 4, 16, 16))
    model[0, 0, 1] = np.nan
    model[0, 0, 3, 2, 2] = np.inf
    _assert_accurate(_call(model, pol_map=[0, 2]))


@needs_oracle
def test_nan_outputs_and_skipped_rows_are_kept():
    call = _call(_stokes_i(13), n_baseline=30)
    call["uvw"][0, 3, 0] = np.nan
    call["uvw"][1, 4, 1] = np.inf
    call["uvw"][1, 5, 2] = -np.inf
    call["uvw"][0, 6, 0], call["uvw"][0, 6, 2] = np.nan, 0.25  # w != 0 in a skipped row
    initial = _vis(call) + (3.0 - 2.0j)  # overwritten, not accumulated
    initial[0, 9, 0, 1] = np.nan
    initial[1, 11, 0, 0] = complex(1.0, np.nan)
    path, v_fast = _path(call, vis=initial.copy())
    v_ref = _run(reference, call, vis=initial.copy())
    assert path == "S"
    assert np.array_equal(np.isnan(v_fast), np.isnan(v_ref))
    skipped = ~np.isfinite(call["uvw"]).all(axis=2)
    assert v_fast[skipped].tobytes() == initial[skipped].tobytes()
    assert not any(_violations(call, v_fast, v_ref, keep=~np.isnan(v_ref)).values())


# ---------------------------------------------------------------- invariance
def _invariance_call():
    """Two model planes, several sample blocks, odd sizes, a complex part."""
    model = _sky(14, (1, 2, 3, 30, 26), complex_values=True)
    return _call(
        model, n_time=3, n_baseline=230, frequency=(1e11, 1.3e11), frequency_map=[0, 1]
    )


def test_bitwise_across_thread_counts():
    call = _invariance_call()
    path, expected = _path(call, threads=1)
    assert path == "S"
    for threads in (0, -1, 2, 6, 12, 24):
        assert _run(fast, call, threads=threads).tobytes() == expected.tobytes(), (
            threads
        )


def test_bitwise_across_splits_of_the_rows():
    call = _invariance_call()
    expected = _run(fast, call)
    for times, baselines in [
        (slice(0, 1), slice(None)),
        (slice(1, 3), slice(0, 37)),
        (slice(0, 3), slice(37, 150)),
        (slice(2, 3), slice(150, 230)),
    ]:
        part = dict(
            call,
            uvw=np.ascontiguousarray(call["uvw"][times, baselines]),
            time_map=call["time_map"][times],
        )
        assert _run(fast, part).tobytes() == expected[times, baselines].tobytes()


def test_concurrent_calls_give_the_bits_of_serial_calls():
    """Python threads calling path S at once, on shared inputs."""
    calls = [_invariance_call(), _call(_stokes_i(23), n_baseline=50)]
    expected = [_run(fast, call, threads=2).tobytes() for call in calls]

    def bits(i):
        return _run(fast, calls[i % 2], threads=2).tobytes() == expected[i % 2]

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert all(pool.map(bits, range(24)))


def test_concurrent_calls_on_disjoint_rows_keep_each_others_samples():
    """Two calls at once on one vis_data, each predicting the rows that the
    other skips (a NaN u): path S writes only the samples that the reference
    writes, so the slow call cannot undo the quick one's (as a copy of
    vis_data taken before and written back after would)."""
    frequency = np.linspace(1e11, 1.1e11, 8)
    slow = _call(
        _stokes_i(26, 512, 512), n_time=1, n_baseline=2000, frequency=frequency
    )
    quick = dict(slow, model=_stokes_i(27, 4, 4), uvw=slow["uvw"].copy())
    quick |= {"l": slow["l"][254:258].copy(), "m": slow["m"][254:258].copy()}
    slow["uvw"][0, 1000:, 0] = np.nan
    quick["uvw"][0, :1000, 0] = np.nan
    expected = {
        "slow": _run(fast, slow, threads=1)[0, :1000].tobytes(),
        "quick": _run(fast, quick, threads=1)[0, 1000:].tobytes(),
    }
    vis = np.full(_vis(slow).shape, 7.0 + 7.0j)
    started = threading.Event()

    def predict_slow():  # about 0.1 s
        started.set()
        _run(fast, slow, threads=1, vis=vis)

    worker = threading.Thread(target=predict_slow)
    worker.start()
    started.wait()
    time.sleep(0.01)
    _run(fast, quick, threads=1, vis=vis)
    worker.join()
    assert vis[0, :1000].tobytes() == expected["slow"]
    assert vis[0, 1000:].tobytes() == expected["quick"]


def test_the_gil_is_released_during_path_s():
    """Another Python thread runs while a call computes: with a switch
    interval longer than the call, it could not if the call held the GIL."""
    call = _call(_stokes_i(22, 512, 512), n_time=4, n_baseline=2000)
    started, done = threading.Event(), threading.Event()

    def predict():
        started.set()
        _run(fast, call, threads=1)  # about 0.07 s
        done.set()

    interval = sys.getswitchinterval()
    sys.setswitchinterval(30.0)
    try:
        worker = threading.Thread(target=predict)
        worker.start()
        started.wait()
        during = not done.is_set()
        worker.join()
    finally:
        sys.setswitchinterval(interval)
    assert during and done.is_set()


def test_generic_and_avx2_routines_give_the_same_bits():
    """Also through the GEMM's depth steps of a wide image."""
    if ext.ISA != "avx2":
        pytest.skip("no AVX2 routines on this machine or build")
    best, generic = (fast_dft.bind("dft_predict", isa=i) for i in ("best", "generic"))
    for call in (_invariance_call(), _depth_blocked_call()):
        expected = _run(best, call, threads=3).tobytes()
        assert _run(generic, call, threads=3).tobytes() == expected


ISA_ERROR = (
    r"^isa='avx512': expected 'best' \(the best instruction set of the CPU\) "
    r"or 'generic' \(the baseline routines\)$"
)


def test_an_unknown_isa_is_refused():
    """By bind() and by the extension's entries, before they look at the call."""
    with pytest.raises(ValueError, match=ISA_ERROR):
        fast_dft.bind("dft_predict", isa="avx512")
    with pytest.raises(ValueError, match=ISA_ERROR):
        ext.dft_predict(isa="avx512")
    with pytest.raises(ValueError, match=ISA_ERROR):
        ext.cos_sin_turns(np.zeros(1), isa="avx512")
    assert ext.dft_predict(isa="generic") == "declined"  # no arguments
    assert fast_dft.bind("dft_predict") is fast_dft.dft_predict


def test_an_isa_keyword_is_the_references():
    """``isa`` is not a parameter of the reference: a call of the entry that
    names it is declined, and the reference raises its own error."""
    make = _declined(isa=lambda c: "generic")
    expected = _outcome(reference, make)
    assert expected[1][0] is TypeError
    for isa in ("best", "generic"):
        assert _outcome(fast_dft.bind("dft_predict", isa=isa), make) == expected


# ---------------------------------------------------------------- path B
def _b_call(
    seed,
    model_dtype=np.float64,
    vis_dtype=np.complex128,
    n_l=24,
    n_m=20,
    m_pol=2,
    pol_map=(0, 1),
    m_time=1,
    m_chan=1,
    n_time=2,
    n_baseline=24,
    n_chan=1,
    cell=3e-5,
    uv=1.5e3,
    w_scale=1.0,
    sparsity=0.0,
    relation="equal",
    nan_out=False,
    nan_rows=False,
    w_zero_rows=False,
    l_offset=0.0,
    unreferenced_nan=False,
    negative_zero=False,
    frequency=1e11,
    vis_fill=0.0,
):
    """The arguments of a call with w != 0, its initial vis_data included (the
    builder of the prototype's bitwise check, phase4 dft-fast-w
    exact/check_bitwise.py): a random sky of m_pol polarizations, the second
    one the first (``relation="equal"``), its negation, zero or independent
    (``"none"``), a fraction ``sparsity`` of its pixels zero; uvw uniform in
    +-``uv`` metres, w times ``w_scale``; the maps at random. Options: NaN
    initial outputs, rows with a non-finite u or w, rows with w = 0, -0.0
    pixels, a NaN in an unreferenced polarization, the l axis shifted by
    ``l_offset`` cells, vis_data's other initial values ``vis_fill``."""
    rng = np.random.default_rng(seed)
    shape = (m_time, m_chan, m_pol, n_l, n_m)
    sky = rng.uniform(-1e-3, 1e-3, shape)
    if np.dtype(model_dtype).kind == "c":
        sky = sky + 1j * rng.uniform(-1e-4, 1e-4, shape)
    if m_pol >= 2 and relation == "equal":
        sky[:, :, 1] = sky[:, :, 0]
    elif m_pol >= 2 and relation == "negated":
        sky[:, :, 1] = -sky[:, :, 0]
    elif m_pol >= 2 and relation == "zero":
        sky[:, :, 1] = 0.0
    if sparsity > 0:
        sky = sky * (rng.uniform(size=(m_time, m_chan, 1, n_l, n_m)) >= sparsity)
    if negative_zero:
        sky[..., ::3, ::2] = -0.0
    model = np.ascontiguousarray(sky.astype(model_dtype))
    if unreferenced_nan:
        model[:, :, -1, 3, 4] = np.nan
    l = np.array([(i - n_l // 2 + l_offset) * (-1) * cell for i in range(n_l)])
    m = np.array([(j - n_m // 2) * cell for j in range(n_m)])
    uvw = rng.uniform(-uv, uv, (n_time, n_baseline, 3))
    uvw[..., 2] *= w_scale
    if w_zero_rows:
        uvw[0, ::2, 2] = 0.0
    if nan_rows:
        uvw[1, 3, 0] = np.nan
        uvw[0, 5, 2] = np.inf
    vis = np.full((n_time, n_baseline, n_chan, len(pol_map)), vis_fill, vis_dtype)
    if nan_out:
        vis[0, 1, 0, 0] = np.nan
        vis[1, 2, -1, -1] = complex(1.0, np.nan)
    return {
        "model": model,
        "vis_data": vis,
        "uvw": uvw,
        "frequency_coord": frequency * (1 + 0.1 * np.arange(n_chan)),
        "frequency_map": rng.integers(0, m_chan, n_chan).astype(np.int64),
        "time_map": rng.integers(0, m_time, n_time).astype(np.int64),
        "pol_map": np.asarray(pol_map, np.int64),
        "l": l,
        "m": m,
    }


_B_OPTIONS = {
    f"dtype_{np.dtype(model).name}_{np.dtype(vis).name}": {
        "model_dtype": model,
        "vis_dtype": vis,
    }
    for model in (np.float32, np.float64, np.complex64, np.complex128)
    for vis in (np.complex64, np.complex128)
} | {
    "pol1": {"m_pol": 1, "pol_map": (0,)},
    "pol3_permuted": {"m_pol": 3, "pol_map": (2, 0, 1), "relation": "none"},
    "pol4_duplicated": {"m_pol": 4, "pol_map": (0, 3, 3, 1), "relation": "none"},
    "pol6_of_4": {"m_pol": 4, "pol_map": (0, 1, 2, 3, 1, 0), "relation": "none"},
    "xx_eq_yy": {"relation": "equal"},
    "xx_neg_yy": {"relation": "negated"},
    "yy_zero": {"relation": "zero"},
    "complex_negated": {"model_dtype": np.complex128, "relation": "negated"},
    "complex_zero_imag": {
        "model_dtype": np.complex128,
        "relation": "none",
        "w_scale": 3.0,
    },
    "planes_and_maps": {"m_time": 2, "m_chan": 3, "n_chan": 4, "relation": "none"},
    "sparse_30": {"sparsity": 0.3},
    "sparse_95": {"sparsity": 0.95},
    "sparse_99_9": {"sparsity": 0.999},
    "nan_outputs": {"nan_out": True, "n_chan": 2},
    "skipped_rows": {"nan_rows": True},
    "w_zero_rows_mixed": {"w_zero_rows": True},
    "negative_zero_pixels": {"negative_zero": True},
    "unreferenced_nan": {"m_pol": 3, "pol_map": (0, 1), "unreferenced_nan": True},
    "odd_image_7x131": {"n_l": 7, "n_m": 131},
    "off_centre_l": {"l_offset": 0.000244},
    "large_phase": {"uv": 5e6, "cell": 2e-4, "n_l": 16, "n_m": 16},
    "wide_field_large_w": {
        "cell": 8e-3,
        "n_l": 48,
        "n_m": 40,
        "uv": 2e4,
        "w_scale": 5.0,
    },
    "one_row": {"n_time": 1, "n_baseline": 1},
    "ragged_lanes_23": {"n_time": 1, "n_baseline": 23},
    "many_rows_96x2ch": {"n_time": 2, "n_baseline": 48, "n_chan": 2},
    # every pixel +0 or -0 (the sign of the value it replaces), written over
    # non-zero initial values (NaN ones kept)
    "all_zero_model": {
        "sparsity": 1.0,
        "nan_out": True,
        "n_chan": 2,
        "vis_fill": 0.25 - 0.5j,
    },
}
#: The cases of path B (design test 1): the prototype's 33 and an all-zero
#: model, each a builder of fresh arguments: a dict of the reference's array
#: parameters, vis_data's initial value included (the seeds are the
#: prototype's, the CRC-32 of the name).
B_CASES = {
    name: functools.partial(_b_call, zlib.crc32(name.encode()), **options)
    for name, options in _B_OPTIONS.items()
}


def _words(vis):
    """vis_data's real and imaginary parts as unsigned integers."""
    return vis.view(np.uint32 if vis.dtype == np.complex64 else np.uint64)


@pytest.mark.parametrize("threads", [1, 3, 6, 0, -1, 24])
@pytest.mark.parametrize("name", B_CASES)
def test_path_b_is_bitwise_the_reference(name, threads):
    """Design test 1: every word of vis_data after path B's engine R
    (``_engine="R"``), written or kept (NaN outputs, skipped rows), is the
    reference binding's for the same arguments and initial vis_data, at any
    thread count (0 and -1: the hardware's). The default engine on these
    cases: test_dft_fast_o.py."""
    call = B_CASES[name]()
    path, vis = _path(call, threads=threads, vis=call["vis_data"].copy(), _engine="R")
    expected = _run(reference, call, threads=threads, vis=call["vis_data"].copy())
    assert path == "B"
    np.testing.assert_array_equal(_words(vis), _words(expected))


def test_path_b_gives_the_same_bits_with_either_instruction_set():
    """Design test 2: path B's engine R results on B_CASES with the generic
    routines, and with the best ones the CPU supports (AVX2 where it has
    it), in process (the entry's isa option), are the reference's, bit for
    bit; and the default engine (engine O where the rule chooses it) gives
    the same bits with isa='generic' as with isa='best'."""
    for name, make in B_CASES.items():
        call = make()
        expected = _run(reference, call, threads=3, vis=call["vis_data"].copy())
        for isa in ("generic", "best"):
            path, vis = _path(
                call, threads=3, vis=call["vis_data"].copy(), isa=isa, _engine="R"
            )
            assert path == "B", (name, isa)
            np.testing.assert_array_equal(_words(vis), _words(expected), err_msg=name)
        best = _path(call, threads=3, vis=call["vis_data"].copy(), isa="best")
        generic = _path(call, threads=3, vis=call["vis_data"].copy(), isa="generic")
        assert best[0] == generic[0] == "B"
        assert best[1].tobytes() == generic[1].tobytes(), name


# ---------------------------------------------------------------- path B: invariance
def _b_split_call():
    """2 x 3 model planes (maps at random), 4 channels, 3 x 40 rows with w = 0
    among rows with w != 0, NaN outputs and skipped rows."""
    return _b_call(
        31,
        m_time=2,
        m_chan=3,
        n_time=3,
        n_baseline=40,
        n_chan=4,
        relation="none",
        nan_out=True,
        nan_rows=True,
        w_zero_rows=True,
    )


def _same_engines(part, whole):
    """A part's engines are the whole call's on every plane where it has
    samples (a plane's engine depends on the plane alone)."""
    return len(part) == len(whole) and all(
        p is None or p == w for p, w in zip(part, whole, strict=True)
    )


@pytest.mark.parametrize("engine", ["R", None], ids=["engine_R", "default"])
def test_path_b_is_bitwise_across_splits_of_the_rows_and_channels(engine):
    """Design test 5: a call split into 3 calls by rows, or into 3 by
    channels, writes the single call's bits, which are the reference's with
    engine R (``_engine="R"``); each part takes path B, as decide() says
    beforehand, with the call's engine on each of its planes (also by
    default, where the rule gives these planes engine O). A part whose used
    rows all have w = 0 takes path S instead, and decide() says so too."""
    call = _b_split_call()
    initial = call["vis_data"]
    options = {"_engine": engine} if engine else {}
    path, expected = _path(call, threads=3, vis=initial.copy(), **options)
    assert path == "B"
    whole = ext.decide(*_args(call, initial), **options)[1]
    if engine == "R":
        reference_vis = _run(reference, call, threads=3, vis=initial.copy())
        np.testing.assert_array_equal(_words(expected), _words(reference_vis))
        assert set(whole) - {None} == {"R"}
    else:
        assert "O" in whole
    by_rows = initial.copy()
    for times, baselines in [
        (slice(0, 1), slice(None)),
        (slice(1, 3), slice(0, 17)),
        (slice(1, 3), slice(17, 40)),
    ]:
        part = dict(
            call,
            uvw=np.ascontiguousarray(call["uvw"][times, baselines]),
            time_map=call["time_map"][times],
        )
        vis = np.ascontiguousarray(initial[times, baselines])
        decision = ext.decide(*_args(part, vis), **options)
        assert decision[0] == "B" and _same_engines(decision[1], whole)
        assert _path(part, threads=2, vis=vis, **options)[0] == "B"
        by_rows[times, baselines] = vis
    assert by_rows.tobytes() == expected.tobytes()
    by_channels = initial.copy()
    for channels in ([0], [1, 2], [3]):
        part = dict(
            call,
            frequency_coord=call["frequency_coord"][channels],
            frequency_map=call["frequency_map"][channels],
        )
        vis = np.ascontiguousarray(initial[:, :, channels])
        decision = ext.decide(*_args(part, vis), **options)
        assert decision[0] == "B" and _same_engines(decision[1], whole)
        assert _path(part, threads=2, vis=vis, **options)[0] == "B"
        by_channels[:, :, channels] = vis
    assert by_channels.tobytes() == expected.tobytes()
    w_zero = dict(
        call,
        uvw=np.ascontiguousarray(call["uvw"][:1, ::2]),
        time_map=call["time_map"][:1],
    )
    assert not w_zero["uvw"][..., 2].any()
    assert ext.decide(*_args(w_zero, _vis(w_zero)), **options)[0] == "S"


def test_concurrent_path_b_calls_on_disjoint_rows_keep_each_others_samples():
    """Design test 5, as for path S: two calls at once on one vis_data, each
    predicting the rows that the other skips (a NaN u); each writes only the
    samples that the reference writes."""
    slow = _b_call(32, n_l=128, n_m=128, n_time=1, n_baseline=2000, n_chan=8)
    quick = dict(
        slow,
        model=np.ascontiguousarray(slow["model"][..., 62:66, 62:66]),
        uvw=slow["uvw"].copy(),
        l=slow["l"][62:66].copy(),
        m=slow["m"][62:66].copy(),
    )
    slow["uvw"][0, 1000:, 0] = np.nan
    quick["uvw"][0, :1000, 0] = np.nan
    expected = {
        "slow": _path(slow, threads=1, vis=_vis(slow))[1][0, :1000].tobytes(),
        "quick": _path(quick, threads=1, vis=_vis(quick))[1][0, 1000:].tobytes(),
    }
    vis = np.full(_vis(slow).shape, 7.0 + 7.0j)
    started, paths = threading.Event(), {}

    def predict_slow():  # about 0.2 s
        started.set()
        paths["slow"] = _path(slow, threads=1, vis=vis)[0]

    worker = threading.Thread(target=predict_slow)
    worker.start()
    started.wait()
    time.sleep(0.01)
    paths["quick"] = _path(quick, threads=1, vis=vis)[0]
    worker.join()
    assert paths == {"slow": "B", "quick": "B"}
    assert vis[0, :1000].tobytes() == expected["slow"]
    assert vis[0, 1000:].tobytes() == expected["quick"]


def test_the_gil_is_released_during_path_b():
    """Design test 5, as for path S: another Python thread runs while a path B
    call computes, with a switch interval longer than the call."""
    call = _b_call(33, n_l=128, n_m=128, n_time=4, n_baseline=500, n_chan=4)
    started, done, paths = threading.Event(), threading.Event(), []

    def predict():
        started.set()
        paths.append(_path(call, threads=1, vis=_vis(call))[0])  # about 0.2 s
        done.set()

    interval = sys.getswitchinterval()
    sys.setswitchinterval(30.0)
    try:
        worker = threading.Thread(target=predict)
        worker.start()
        started.wait()
        during = not done.is_set()
        worker.join()
    finally:
        sys.setswitchinterval(interval)
    assert during and done.is_set() and paths == ["B"]


@pytest.mark.parametrize("engine", ["R", None], ids=["engine_R", "default"])
@pytest.mark.parametrize(
    "name",
    [
        "dtype_float32_complex64",
        "dtype_complex64_complex64",
        "dtype_complex128_complex128",
        "planes_and_maps",
        "nan_outputs",
        "skipped_rows",
    ],
)
def test_misaligned_arrays_take_path_b_with_the_aligned_bits(name, engine):
    """Design test 5: the model, uvw, vis_data and every other array one byte
    off their alignment (offset-1 buffers) decide as the aligned call does and
    give its bits, which test 1 compares with the reference's for engine R
    (``_engine="R"``); with the default engine (engine O on these planes) the
    same, as an invariance check."""
    call = B_CASES[name]()
    options = {"_engine": engine} if engine else {}
    path, expected = _path(call, threads=3, vis=call["vis_data"].copy(), **options)
    assert path == "B"
    misaligned = {k: _misaligned(v) for k, v in call.items()}
    args = [misaligned[k] for k in PARAMETERS]
    decision = ext.decide(*[call[k] for k in PARAMETERS], **options)
    assert decision[0] == "B" and ext.decide(*args, **options) == decision
    assert set(decision[1]) - {None} == ({"R"} if engine else {"O"})
    assert ext.dft_predict(*args, processing_function_threads=3, **options) == "B"
    assert misaligned["vis_data"].tobytes() == expected.tobytes()


@pytest.mark.parametrize("engine", ["R", None], ids=["engine_R", "default"])
def test_pickled_arrays_and_keyword_calls_take_path_b(engine):
    """Design test 5, as for path S: with engine R (``_engine="R"``) the
    reference's bits; with the default engine (engine O on these planes) the
    bits of the plain positional call."""
    call = B_CASES["planes_and_maps"]()
    initial = call["vis_data"]
    options = {"_engine": engine} if engine else {}
    if engine == "R":
        expected = _run(reference, call, vis=initial.copy())
    else:
        expected = _path(call, vis=initial.copy())[1]
        assert "O" in ext.decide(*_args(call, initial))[1]
    pickled = pickle.loads(pickle.dumps(_args(call, initial.copy())))
    assert ext.decide(*pickled, **options)[0] == "B"
    assert ext.dft_predict(*pickled, **options) == "B"
    assert pickled[1].tobytes() == expected.tobytes()
    arguments = dict(zip(PARAMETERS, _args(call, initial.copy()), strict=True))
    named = dict(reversed(arguments.items())) | {"processing_function_threads": 3}
    assert ext.decide(**named, **options)[0] == "B"
    assert ext.dft_predict(**named, **options) == "B"
    assert arguments["vis_data"].tobytes() == expected.tobytes()
    vis = initial.copy()
    mixed = (call["model"], vis, call["uvw"])
    rest = {k: call[k] for k in PARAMETERS[3:7]} | options
    assert ext.decide(*mixed, m=call["m"], l=call["l"], **rest)[0] == "B"
    assert ext.dft_predict(*mixed, m=call["m"], l=call["l"], **rest) == "B"
    assert vis.tobytes() == expected.tobytes()


TRACED_B = """
import json, sys
import numpy as np
from astroviper._kernels import resolve

# the entry that the call sites resolve for this kernels value
dft_predict = resolve(json.loads(sys.argv[1]), "dft", "dft_predict")
names = ("model", "vis_data", "uvw", "frequency_coord", "frequency_map", "time_map", "pol_map", "l", "m")
for source, target in zip(sys.argv[2::2], sys.argv[3::2]):
    arrays = np.load(source)
    arguments = [arrays[k] for k in names]
    dft_predict(*arguments, processing_function_threads=2)
    np.save(target, arguments[1])
"""
#: The selected entry's calls (with the default engine): name -> (factory, the
#: engines that decide names, whether their bits are the reference's).
SHIM_CALLS = {
    "sparse_95": (B_CASES["sparse_95"], {"R"}, True),
    "sparse_99_9": (B_CASES["sparse_99_9"], {"R"}, True),
    "d_b2": (lambda: _d_b2_call() | {"vis_data": _vis(_d_b2_call())}, {"R"}, True),
    "planes_and_maps": (B_CASES["planes_and_maps"], {"O"}, False),
    "nan_outputs": (B_CASES["nan_outputs"], {"O"}, False),
}


def test_a_selected_call_runs_path_b_with_the_reference_bits(run_python, tmp_path):
    """Design test 5: the entry that ``resolve`` gives for
    ``{"selection": "dft=fast", "trace": ...}`` (a call site's), in a fresh
    process with the value in its arguments: its calls with w != 0 and its
    D-B2 call (w = 0, a sparse model) each leave a trace line naming path B;
    those whose planes the engine rule gives engine R (sparse models, D-B2)
    write the reference's bits, and those whose planes it gives engine O
    write the extension's bits of the same call (an invariance check across
    processes)."""
    calls = {name: make() for name, (make, _, _) in SHIM_CALLS.items()}
    files = []
    for name, call in calls.items():
        engines = set(ext.decide(*_args(call, call["vis_data"].copy()))[1]) - {None}
        assert engines == SHIM_CALLS[name][1], name
        np.savez(tmp_path / f"{name}.npz", **call)
        files += [str(tmp_path / f"{name}.npz"), str(tmp_path / f"{name}.npy")]
    trace = tmp_path / "trace"
    kernels = {"selection": "dft=fast", "trace": str(trace)}
    run_python("-c", TRACED_B, json.dumps(kernels), *files)
    (path,) = trace.glob(f"kernels-{socket.gethostname()}-*.jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["kernel"], r["impl"], r["path"], r["error"]) for r in records] == [
        ("dft", "fast", "B", None)
    ] * len(calls)
    for name, call in calls.items():
        initial = call["vis_data"].copy()
        if SHIM_CALLS[name][2]:
            expected = _run(reference, call, threads=2, vis=initial)
        else:
            expected = _path(call, threads=2, vis=initial)[1]
        assert np.load(tmp_path / f"{name}.npy").tobytes() == expected.tobytes(), name


# ---------------------------------------------------------------- paths
def _outcome(function, make):
    """The bytes of every array argument after a call, and its exception."""
    args, kwargs = make()
    try:
        function(*args, **kwargs)
        error = None
    except Exception as e:  # compared with the reference's exception
        error = (type(e), str(e))
    arrays = [a for a in [*args, *kwargs.values()] if isinstance(a, np.ndarray)]
    return [a.tobytes() for a in arrays], error


def _declined(changes=None, vis=None, extra=(), drop=0, **kwargs):
    """A factory of fresh ``(args, kwargs)`` of a variant of a small w = 0
    call (path S) that declines (``DECLINED``) or takes another path
    (``ROUTING``): ``changes`` and ``vis`` (functions of the base call)
    replace arguments, ``extra`` positional arguments are appended, the last
    ``drop`` dropped and ``kwargs`` (functions of the base call) passed by
    name."""

    def make():
        call = _call(_stokes_i(15, 16, 16), n_baseline=12)
        call |= changes(call) if changes else {}
        args = _args(call, vis(call) if vis else _vis(call))
        named = {k: v(call) for k, v in kwargs.items()}
        return args[: len(args) - drop] + list(extra), named

    return make


def _uvw_with(index, value):
    def changes(call):
        uvw = call["uvw"].copy()
        uvw[index] = value
        return {"uvw": uvw}

    return changes


def _late_nan(call):
    model = np.ascontiguousarray(np.repeat(call["model"], 3, axis=1))
    model[0, 2, 1, 4, 5] = np.nan
    return {
        "model": model,
        "frequency_coord": np.array([1e11, 1.1e11, 1.2e11]),
        "frequency_map": np.arange(3),
    }


def _read_only(call):
    vis = _vis(call)
    vis.setflags(write=False)
    return vis


def _shared_with_the_model(call):
    """vis_data and the model in one buffer."""
    vis = _vis(call)
    buffer = np.zeros(vis.size + call["model"].size, np.complex128)
    model = buffer[vis.size :].real.reshape(call["model"].shape)
    model[...] = call["model"]
    call["model"] = model
    return buffer[: vis.size].reshape(vis.shape)


DECLINED = {
    "nan_model_in_a_late_plane": _declined(_late_nan),
    "infinite_scaled_u": _declined(_uvw_with((0, 2, 0), 1e306)),
    "beyond_the_horizon": _declined(lambda c: {"l": c["l"] * 3e4}),
    "nan_l": _declined(lambda c: {"l": np.where(np.arange(16) == 3, np.nan, c["l"])}),
    "2d_map": _declined(lambda c: {"time_map": c["time_map"][:, None]}),
    "pol_map_out_of_range": _declined(lambda c: {"pol_map": np.array([0, 2])}),
    "float32_uvw": _declined(lambda c: {"uvw": c["uvw"].astype(np.float32)}),
    "fortran_uvw": _declined(lambda c: {"uvw": np.asfortranarray(c["uvw"])}),
    "int32_maps": _declined(
        lambda c: {k: c[k].astype(np.int32) for k in ("time_map", "pol_map")}
    ),
    "list_maps": _declined(lambda c: {"pol_map": [0, 1], "frequency_map": [0]}),
    "float32_l": _declined(lambda c: {"l": c["l"].astype(np.float32)}),
    "big_endian_model": _declined(lambda c: {"model": c["model"].astype(">f8")}),
    "int_model": _declined(lambda c: {"model": c["model"].astype(np.int32)}),
    "fortran_model": _declined(lambda c: {"model": np.asfortranarray(c["model"])}),
    "read_only_vis": _declined(vis=_read_only),
    "float_vis": _declined(vis=lambda c: np.zeros(_vis(c).shape)),
    "vis_sharing_memory_with_the_model": _declined(vis=_shared_with_the_model),
    "bad_keyword": _declined(threads=lambda c: 2),
    "threads_not_an_int": _declined(processing_function_threads=lambda c: 2.0),
    "too_many_arguments": _declined(extra=(2, 3)),
    "missing_argument": _declined(drop=1),
    "positional_and_keyword": _declined(m=lambda c: c["m"]),
}


@pytest.mark.parametrize("name", DECLINED)
def test_declined_calls_are_the_reference(name):
    args, kwargs = DECLINED[name]()
    before = [a.tobytes() for a in args if isinstance(a, np.ndarray)]
    assert ext.dft_predict(*args, **kwargs) == "declined"
    assert [a.tobytes() for a in args if isinstance(a, np.ndarray)] == before
    assert _outcome(fast, DECLINED[name]) == _outcome(reference, DECLINED[name])


def _w_term(call):
    return {"uvw": call["uvw"] + [0.0, 0.0, 30.0]}


def _w_in_a_skipped_row(call):
    uvw = call["uvw"].copy()
    uvw[0, 3, 0], uvw[0, 3, 2] = np.nan, 0.5
    return {"uvw": uvw}


def _scaled_w(w):
    """w = 30 m in every row but one, where it is w turns (at the frequency c,
    a scale of 1)."""

    def changes(call):
        uvw = call["uvw"] + [0.0, 0.0, 30.0]
        uvw[0, 3, 2] = w
        return {"uvw": uvw, "frequency_coord": np.array([C])}

    return changes


def _nan_model_with_w(call):
    model = call["model"].copy()
    model[0, 0, 1, 4, 5] = np.nan
    return _w_term(call) | {"model": model}


def _no_channels_with_w(call):
    channels = {"frequency_coord": np.zeros(0), "frequency_map": np.zeros(0, np.int64)}
    return _w_term(call) | channels


ROUTING = {  # name: (factory, path)
    "w_term": (_declined(_w_term), "B"),
    "w_5e-324_in_one_row": (_declined(_uvw_with((1, 7, 2), 5e-324)), "B"),
    "w_minus_zero_everywhere": (
        _declined(lambda c: {"uvw": c["uvw"] * [1.0, 1.0, -1.0]}),
        "S",
    ),
    "w_only_in_a_skipped_row": (_declined(_w_in_a_skipped_row), "S"),
    "scaled_w_2^51": (_declined(_scaled_w(2.0**51)), "declined"),
    "scaled_w_below_2^51": (
        _declined(_scaled_w(np.nextafter(2.0**51, 0.0))),
        "declined",
    ),
    "scaled_uvw_sum_2^50": (_declined(_scaled_w(2.0**50)), "declined"),
    "scaled_uvw_sum_below_2^50": (_declined(_scaled_w(2.0**50 - 2.0**22)), "B"),
    "nan_frequency": (
        _declined(lambda c: _w_term(c) | {"frequency_coord": np.array([np.nan])}),
        "declined",
    ),
    "nan_referenced_model_value": (_declined(_nan_model_with_w), "declined"),
    "no_channels_with_w": (_declined(_no_channels_with_w), "B"),
}


@pytest.mark.parametrize("name", ROUTING)
def test_the_path_of_a_call(name):
    """Design test 4 (its D-B2 case is
    test_the_cost_rule_sends_a_sparse_model_to_path_b): a w != 0 in a used row,
    a single 5e-324 included, takes path B, which writes the reference's bits
    with engine R (nothing, without channels; the default engine rule gives
    this dense centred plane engine O); -0.0 is 0, and a w != 0 in a row
    that is not used (a NaN u) does not count; a scaled |w| of 2^51, a sample
    whose |u| + |v| + |w| reaches 2^50 turns (the reference's large_phases,
    main #480; not one below it), a NaN frequency and a NaN referenced model
    value decline with nothing written, so that the reference runs."""
    make, expected = ROUTING[name]
    args, kwargs = make()
    before = [a.tobytes() for a in args if isinstance(a, np.ndarray)]
    assert ext.dft_predict(*args, **kwargs) == expected
    if expected == "declined":  # nothing written; the reference's outcome
        assert [a.tobytes() for a in args if isinstance(a, np.ndarray)] == before
        assert _outcome(fast, make) == _outcome(reference, make)
    if expected != "S":  # path B's engine R gives the reference's outcome too
        assert _outcome(fast_r, make) == _outcome(reference, make)


def test_an_unencodable_keyword_is_the_reference(run_python):
    """A keyword name that UTF-8 cannot encode declines (names are compared in
    place, by no conversion that could raise), and the call is then the
    reference's. The reference binding aborts on it (pybind11 converting the
    name), so each outcome is that of a fresh interpreter, and the outcomes
    are compared whole: exit status and standard error."""
    code = (
        "import sys\n"
        "import numpy as np\n"
        "from astroviper._kernels import impl\n"
        "from astroviper._kernels.fast.dft import _dft_fast_ext as ext\n"
        "args = [np.ones((1, 1, 1, 1, 1)), np.zeros((1, 1, 1, 1), complex),\n"
        "        np.zeros((1, 1, 3)), np.array([1e9]), *[np.zeros(1, np.int64)] * 3,\n"
        "        np.zeros(1), np.zeros(1)]\n"
        "if sys.argv[1] == 'fast':\n"
        "    print(ext.dft_predict(*args, **{'\\udcff': 2}), flush=True)\n"
        "impl('dft', 'dft_predict', sys.argv[1])(*args, **{'\\udcff': 2})\n"
    )
    quiet = {"PYTHONFAULTHANDLER": "", "PYTHONDEVMODE": ""}  # its frames differ
    fast_run, ref_run = (
        run_python("-c", code, name, check=False, **quiet) for name in ("fast", "ref")
    )
    assert fast_run.stdout == "declined\n" and ref_run.returncode != 0
    assert (fast_run.returncode, fast_run.stderr) == (
        ref_run.returncode,
        ref_run.stderr,
    )


TRIVIAL = {  # name: the changes of a small w = 0 call
    "no_polarization": {"pol_map": np.zeros(0, np.int64)},
    "no_rows": {"uvw": np.zeros((0, 12, 3)), "time_map": np.zeros(0, np.int64)},
    "no_channels": {
        "frequency_coord": np.zeros(0),
        "frequency_map": np.zeros(0, np.int64),
    },
    "empty_image": {"model": np.zeros((1, 1, 2, 0, 16)), "l": np.zeros(0)},
    "zero_model": {"model": np.zeros((1, 1, 2, 16, 16))},
    "minus_zero_model": {"model": np.full((1, 1, 2, 16, 16), -0.0)},
}


def _trivial_call(name):
    return _call(_stokes_i(17, 16, 16), n_baseline=12) | TRIVIAL[name]


@pytest.mark.parametrize("name", TRIVIAL)
def test_trivial_calls_take_path_s_bitwise_equal_to_the_reference(name):
    call = _trivial_call(name)
    initial = _vis(call) + (5.0 - 1.0j)
    path, v_fast = _path(call, vis=initial.copy())
    assert path == "S"
    assert v_fast.tobytes() == _run(reference, call, vis=initial.copy()).tobytes()


def test_pickled_arrays_and_keyword_calls_take_path_s():
    call = _call(_stokes_i(18), n_baseline=20)
    expected = _run(fast, call)
    pickled = pickle.loads(pickle.dumps(_args(call, _vis(call))))
    assert ext.dft_predict(*pickled) == "S"
    assert pickled[1].tobytes() == expected.tobytes()
    arguments = dict(zip(PARAMETERS, _args(call, _vis(call)), strict=True))
    assert (
        ext.dft_predict(
            **dict(reversed(arguments.items())), processing_function_threads=3
        )
        == "S"
    )
    assert arguments["vis_data"].tobytes() == expected.tobytes()
    vis = _vis(call)
    assert (
        ext.dft_predict(
            call["model"],
            vis,
            call["uvw"],
            m=call["m"],
            l=call["l"],
            **{k: call[k] for k in PARAMETERS[3:7]},
        )
        == "S"
    )
    assert vis.tobytes() == expected.tobytes()


def _misaligned(array):
    """A copy of ``array`` one byte off the alignment that NumPy requires, as
    Dask hands its workers arrays at arbitrary offsets of the frames it
    received."""
    buffer = np.zeros(array.nbytes + 1, np.uint8)
    copy = buffer[1:].view(array.dtype).reshape(array.shape)
    copy[...] = array
    assert not copy.flags.aligned
    return copy


def test_misaligned_arrays_take_paths_s_and_b_through_aligned_copies():
    """Every array of the call misaligned: path S reads aligned copies and
    writes vis_data in place, with the bits of the aligned call (NaN values
    kept); with a w != 0, path B does the same, with engine R (``_engine="R"``)
    and with the default engine, and the aligned call's bits with engine R are
    the reference's. (The reference reads a misaligned array in place, which
    is undefined behaviour: it is called on the aligned arrays only.)"""
    call = _invariance_call()
    initial = _vis(call) + (3.0 - 2.0j)
    initial[0, 9, 1, 2] = np.nan
    path, expected = _path(call, vis=initial.copy())
    assert path == "S"
    misaligned = {k: _misaligned(v) for k, v in call.items()}
    vis = _misaligned(initial)
    assert (
        ext.dft_predict(*_args(misaligned, vis), processing_function_threads=3) == "S"
    )
    assert vis.tobytes() == expected.tobytes()
    call["uvw"][0, 3, 2] = misaligned["uvw"][0, 3, 2] = 0.5
    reference_vis = _run(reference, call, vis=initial.copy())
    for options in ({"_engine": "R"}, {}):
        path, expected = _path(call, vis=initial.copy(), **options)
        assert path == "B"
        if options:
            assert expected.tobytes() == reference_vis.tobytes()
        vis = _misaligned(initial)
        assert ext.dft_predict(*_args(misaligned, vis), **options) == "B"
        assert vis.tobytes() == expected.tobytes()


def test_w_minus_zero_counts_as_zero():
    call = _call(_stokes_i(19))
    expected = _run(fast, call)
    call["uvw"][..., 2] = -0.0
    path, vis = _path(call)
    assert path == "S" and vis.tobytes() == expected.tobytes()


def _d_b2_call(m_chan=1, crop=False):
    """200 sources in 256 x 256 pixels at w = 0, in m_chan model channels (the
    others twice the first), one channel each; or its 40 x 40 pixels at the
    centre (``crop``)."""
    rng = np.random.default_rng(20)
    sparse = np.zeros((1, m_chan, 2, 256, 256))
    sparse[0, 0].reshape(2, -1)[:, rng.choice(256 * 256, 200, replace=False)] = 1e-3
    sparse[0, 1:] = 2 * sparse[0, 0]
    frequency = 1e11 * (1 + 0.1 * np.arange(m_chan))
    call = _call(
        sparse,
        n_baseline=10,
        cell=1e-6,
        frequency=frequency,
        frequency_map=np.arange(m_chan),
    )
    if crop:
        call["model"] = np.ascontiguousarray(sparse[:, :, :, 100:140, 100:140])
        call["l"], call["m"] = call["l"][100:140], call["m"][100:140]
    return call


def test_the_cost_rule_sends_a_sparse_model_to_path_b():
    """D-B2: a w = 0 call whose path S would cost more than kAlpha times the
    reference's terms (200 sources in 256 x 256 pixels) takes path B, whose
    engine R writes the reference's bits (those of the decline it replaces);
    in 40 x 40 pixels, the few sources there make path S the cheaper."""
    call = _d_b2_call()
    path, vis = _path(call)
    assert path == "B"
    assert vis.tobytes() == _run(reference, call).tobytes()
    assert _path(_d_b2_call(crop=True))[0] == "S"  # the few sources: S is cheaper


TRACED = """
import json, sys
import numpy as np
from astroviper._kernels import resolve

# the entry that the call sites resolve for this kernels value
dft_predict = resolve(json.loads(sys.argv[1]), "dft", "dft_predict")

n = 16
l = np.array([(i - n // 2) * -2e-5 for i in range(n)])
model = np.full((1, 1, 2, n, n), 1e-3)
uvw = np.random.default_rng(0).uniform(-1e3, 1e3, (2, 9, 3))
uvw[..., 2] = 0.0
rest = (np.array([1e11]), np.zeros(1, np.int64), np.zeros(2, np.int64))
vis = np.zeros((2, 9, 1, 2), np.complex128)
dft_predict(model, vis, uvw, *rest, np.arange(2), l, -l)
uvw[1, 3, 2] = 0.5
dft_predict(model, vis, uvw, *rest, np.arange(2), l, -l)
try:
    dft_predict(model, vis, uvw, *rest, np.array([0, 5]), l, -l)
except RuntimeError:
    pass
"""


def test_the_trace_names_each_calls_path(run_python, tmp_path):
    trace = tmp_path / "trace"
    kernels = {"selection": "dft=fast", "trace": str(trace)}
    run_python("-c", TRACED, json.dumps(kernels))
    (path,) = trace.glob(f"kernels-{socket.gethostname()}-*.jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["kernel"], r["impl"], r["path"], r["error"]) for r in records] == [
        ("dft", "fast", "S", None),
        ("dft", "fast", "B", None),
        ("dft", "fast", "declined", "RuntimeError"),
    ]


# ---------------------------------------------------------------- decide()
def _given(build, threads=3):
    """A factory of fresh ``(args, kwargs)`` of the call that ``build`` makes
    (the array parameters by name, vis_data included), all by position."""

    def make():
        call = build()
        return [call[k] for k in PARAMETERS] + [threads], {}

    return make


def _with_vis(build, dtype=np.complex128):
    """``build`` (a call without vis_data) with a zero vis_data of ``dtype``."""

    def make():
        call = build()
        return call | {"vis_data": _vis(call, dtype)}

    return make


def _dtype_pair_call(model_dtype):
    complex_values = np.dtype(model_dtype).kind == "c"
    return _call(_sky(8, (1, 1, 2, 20, 16), complex_values).astype(model_dtype))


def _w_minus_zero_call():
    call = _call(_stokes_i(19))
    call["uvw"][..., 2] = -0.0
    return call


#: Calls of path S of this file's tests, as builders of fresh arguments,
#: vis_data included.
S_CASES = (
    {
        f"dtype_{np.dtype(model).name}_{np.dtype(vis).name}": _with_vis(
            functools.partial(_dtype_pair_call, model), vis
        )
        for model in (np.float32, np.float64, np.complex64, np.complex128)
        for vis in (np.complex64, np.complex128)
    }
    | {
        "pol_map_permuted": _with_vis(
            lambda: _call(_sky(9, (1, 1, 4, 16, 18), True), pol_map=[3, 1, 0, 2])
        ),
        "pol_map_duplicated": _with_vis(
            lambda: _call(_sky(9, (1, 1, 2, 16, 18), True), pol_map=[0, 0, 1])
        ),
        "invariance": _with_vis(_invariance_call),
        "depth_blocked": _with_vis(_depth_blocked_call),
        "w_minus_zero": _with_vis(_w_minus_zero_call),
        "sparse_crop_40x40": _with_vis(functools.partial(_d_b2_call, crop=True)),
    }
    | {
        f"trivial_{name}": _with_vis(functools.partial(_trivial_call, name))
        for name in TRIVIAL
    }
)
#: Every case of this file with a known path: name -> (factory of fresh
#: ``(args, kwargs)``, the path).
DECIDE_CASES = (
    {f"B-{name}": (_given(make), "B") for name, make in B_CASES.items()}
    | {f"S-{name}": (_given(make), "S") for name, make in S_CASES.items()}
    | {f"routing-{name}": (make, path) for name, (make, path) in ROUTING.items()}
    | {f"declined-{name}": (make, "declined") for name, make in DECLINED.items()}
    | {"D-B2_2_planes": (_given(_with_vis(functools.partial(_d_b2_call, 2))), "B")}
)


def _by_name(args, kwargs):
    """A call's arguments by parameter name, or None where it has no such
    form (more positional arguments than parameters, or one given both by
    position and by name)."""
    names = (*PARAMETERS, "processing_function_threads")
    if len(args) > len(names) or set(names[: len(args)]) & set(kwargs):
        return None
    return dict(zip(names, args, strict=False)) | kwargs


def _engines(arguments, path):
    """The engines of a call (its arguments by name) that takes ``path``: per
    model plane, a_time * m_chan + a_chan, None where the plane has no samples
    (no used row of its model time or no channel of its model channel), else
    "S" (path S) or, for path B, the engine of the NumPy rule of
    test_dft_fast_o.py (its ``_route``: engine R for every plane of a D-B2
    call, else the rule's engine of the plane); () for a declined call."""
    if path == "declined":
        return ()
    if path == "B":
        from tests.unit.kernels.test_dft_fast_o import _route

        return _route(arguments)
    m_time, m_chan = arguments["model"].shape[:2]
    used = np.isfinite(arguments["uvw"]).all(axis=2).any(axis=1)
    times = set(arguments["time_map"][used].tolist())
    channels = set(arguments["frequency_map"].tolist())
    return tuple(
        "S" if t in times and c in channels else None
        for t in range(m_time)
        for c in range(m_chan)
    )


@pytest.mark.parametrize("name", DECIDE_CASES)
def test_decide_gives_the_path_that_the_call_takes(name):
    """P1: decide() gives the path that dft_predict then takes for the same
    arguments, by position and by name, with the engine of each model plane,
    and writes nothing (every array argument keeps its bytes; a read-only
    vis_data declines, as every case of DECLINED)."""
    make, expected = DECIDE_CASES[name]
    for by_name in (False, True):
        args, kwargs = make()
        if by_name:
            named = _by_name(args, kwargs)
            if named is None:  # too many arguments, or one given both ways
                continue
            args, kwargs = [], dict(reversed(named.items()))
        arrays = [a for a in [*args, *kwargs.values()] if isinstance(a, np.ndarray)]
        before = [a.tobytes() for a in arrays]
        decision = ext.decide(*args, **kwargs)
        assert [a.tobytes() for a in arrays] == before
        assert decision == (expected, _engines(_by_name(args, kwargs), expected))
        assert ext.dft_predict(*args, **kwargs) == expected


def test_decide_names_the_engine_of_each_model_plane():
    """engines[a_time * m_chan + a_chan] of a 2 x 3 model: model time 1 has
    only rows that are not used (a NaN u) and model channel 1 no channel, so
    their planes have no samples (None); the others are path S's, and path
    B's once a used row has w != 0, with the NumPy rule's engine of each
    (engine R on these small planes). A read-only vis_data declines."""
    call = _call(
        _sky(30, (2, 3, 2, 12, 10)),
        n_time=3,
        frequency=(1e11, 1.2e11),
        frequency_map=[2, 0],
        time_map=[0, 1, 0],
    )
    call["uvw"][1, :, 0] = np.nan
    vis = _vis(call)
    assert ext.decide(*_args(call, vis)) == ("S", ("S", None, "S", None, None, None))
    call["uvw"][2, 5, 2] = 0.25
    assert ext.decide(*_args(call, vis)) == ("B", ("R", None, "R", None, None, None))
    assert _engines(call, "B") == ("R", None, "R", None, None, None)
    call["uvw"][1, 0] = [0.0, 0.0, 1.0]  # a used row of model time 1
    assert ext.decide(*_args(call, vis)) == ("B", ("R", None, "R", "R", None, "R"))
    assert _engines(call, "B") == ("R", None, "R", "R", None, "R")
    assert not vis.any()
    vis.setflags(write=False)
    assert ext.decide(*_args(call, vis)) == ("declined", ())


def test_decide_names_engine_r_for_every_plane_of_a_d_b2_call():
    """D-B2 (w = 0, path S too costly) in two model planes: path B, engine R
    on both, and the reference's bits."""
    call = _d_b2_call(m_chan=2)
    vis = _vis(call)
    assert ext.decide(*_args(call, vis)) == ("B", ("R", "R"))
    assert ext.dft_predict(*_args(call, vis)) == "B"
    np.testing.assert_array_equal(_words(vis), _words(_run(reference, call)))


def test_decide_is_reexported_for_the_other_kernels():
    from astroviper._kernels.fast import dft

    assert dft.decide is ext.decide and "decide" in dft.__all__
