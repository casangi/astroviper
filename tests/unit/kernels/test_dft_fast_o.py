"""Tests of ``dft=fast``'s stage 2 (path B's engine O) and of the private
entries ``_analyse`` and ``_pack``, path S's layout of a model plane, which
``dft=gpu``'s path S packs with.

This file is the home of every stage-2 test; ``test_dft_fast.py`` (stage 1)
runs its path B tests with engine R (``_engine="R"``) and the default engine,
and its input helpers are imported from it. Small inputs only: planes of at
most 64 x 64 pixels, and one of 7 x 131.

* ``_analyse`` is path S's analysis: its kept rows, folded columns, ``m_a``
  and non-zero pixels are those of an independent NumPy reconstruction on
  every model dtype, Stokes I, ``YY = -XX``, complex and zero polarizations,
  permuted and duplicated ``pol_map``, sparse planes with zero rows and
  columns, negative zeros, shifted ``m`` (no pairs), an all-zero plane and a
  7 x 131 plane; its components and correlations are the hand-written ones;
  a NaN, infinite or too large referenced value gives ``None``, and an
  unreferenced one changes nothing. Path S's cost rule over its layouts gives
  ``decide()``'s path (it is the analysis that ``decide`` runs).
* ``_pack`` is path S's packing: P and Q are bitwise NumPy's (W = M / n per
  pixel in float64, P = W_a + W_b and Q = W_a - W_b, P = Q = W_a for an
  unpaired column, zero padding rows) in the micro-panel order
  ``[r // 6, f, r % 6]``.
* Both are invariant: identical layouts and bitwise P and Q at every thread
  count and with both values of ``isa`` (the packing's workers are the kept
  rows; a plane this small is analysed by one worker).
* Both refuse bad arguments with ``TypeError`` or ``ValueError`` naming them,
  tampered layouts included, and an unknown ``isa`` with the rework's text.

Engine choice (FW test 8, the test entry ``plane_engines``: the rule by which
path B's calls with w != 0 route): every field of its tuple per plane,
``(engine, n4, n8, F_O, F_R, M_O, M_R)``, equals an independent NumPy
classifier of the plane's orbits
(``_orbits``: axis classes, quads, octant merges, tiles) and of the engine
rule (``_engine_rule``), on the named grids of the design (centred dense with
O8 records, centred with different cells and O4 only, a zero annulus, 5 %
sparse, off-centre axes) and on random masks of mirrored and unmirrored axes
with real, complex and 4-polarization models. The entry also packs every plane
and checks the packing against the counting pass; its negative controls
(``_miscount``) must raise. The tuples do not depend on the threads, on scaling
the values or on their float32 or float64 storage; the planes come in the
order ``a_time * m_chan + a_chan``.

Engine O, where the engine rule chooses it (the default) and forced with
``_engine="O"``:

* Its core (FW test 7): ``cos_sin_turns_core`` is bitwise the reference's
  ``cos_sin_turns`` on 1e6 uniform turns in [-1/8, 1/8], log-uniform ones
  down to 2^-60, the edges and every count from 1 to 17, with both values of
  ``isa``, and refuses anything beyond 1/8 or not finite; its staged nodes are
  the reference's expression trees of x, z, sin_x and cos_x (a text test with
  negative controls).
* Invariance (FW test 11) on test 8's O grids and one asymmetric R grid (and
  two of two tile rows or columns): bitwise across thread counts, ``isa``,
  ``_core`` (where every tile takes the core and where some do not), splits
  of the rows and channels, sample counts around the lane groups and items,
  concurrent calls on disjoint rows, misaligned arrays and the two vis
  dtypes; the GIL is released. Each of these with ``_engine="O"`` and again
  with the default engine (the rule's, NumPy's as decide names it).
* The oracle bounds (FW test 9, ``_violations_o``; FW section 2.3 as its
  erratum E1 of 2026-11-28 corrects it), per sample, polarization and real
  component: (1_O) against the long-double oracle, (1t_O) against V_sh, the
  exact sum with every rounding that engine O shares with the reference (its
  W, n - 1 and fl(w (n - 1)): ``oracles.predict``'s ``kernel_weights``,
  ``kernel_n_minus_one`` and ``kernel_w_product``), (2'_O) engine O's error
  against V_sh at most the reference's, and (c64) for complex64 outputs;
  with ``C_O`` measured on these cases. On test 8's O grids, a wide centred
  field (the full function, |w (n - 1)| up to about 380 turns), full Stokes
  (4 components), a complex 4-polarization model (8: chunks), u = v = 0,
  near-horizon pixels, a subnormal model, the float32 overflow edge (two 1 x
  n strips, forced), every dtype pair, and two R grids forced to engine O.
  The (2_O) first stated, against the long-double oracle, fails on correct
  output at large |w (n - 1)|, where (2'_O) holds (the erratum's reason).
* Negative controls (FW test 10): a slot weight perturbed by 64 sample
  budgets, two slots swapped, an oracle with a record's n - 1 moved by
  2^-30, NaN, infinite and largest values, and an error of (L_O + 16) eps
  sum|W| at the largest |w| fail (1t_O) (the last (1t_O) only); a w phase
  off by one relative rounding at one pixel fails (1t_O), where the first
  statement's 2 pi T_w slack passed it; an error of twice (2'_O)'s allowance
  at one component fails (2'_O), where (1_O) passes it.
* Path B's cases of test 1 (``B_CASES``) on the default engine: the planes
  that decide names R are the reference's bits; those it names O are within
  test 9's bounds, and the call is bitwise invariant across threads.
* Routing and options: ``decide`` names ``"O"`` or ``"R"`` as forced on every
  plane of path B (D-B2 included), the NumPy rule's by default (engine R on
  every plane of a D-B2 call), ``"S"`` for path S;
  ``bind``'s identity and closures, and ``impl()``'s options (``bind``'s;
  ``_keep`` and ``_decision`` are the extension's per-call options, not
  ``bind``'s); bad values raise ``ValueError`` naming the option; a public
  keyword ``isa``, ``_core``, ``_engine`` or ``_decision`` is declined to the
  reference's ``TypeError``, through the module and through the entry that
  ``resolve`` gives.
* A router's decision (review r1, R3): ``decide(..., _keep=True)``'s decision
  makes ``dft_predict(..., _decision=...)`` take its path, engines and
  counting passes with the bits of the call without it (O, R, mixed, forced,
  D-B2 and S calls); a decision of other arguments is refused with
  ``ValueError`` naming what differs, before anything is written; a plane
  changed under the decision's keys fails the packing's check (no second
  counting pass); bad ``_keep`` and ``_decision`` values raise ``TypeError``.
"""

import ast
import collections
import json
import re
import sys
import threading
import time

import numpy as np
import pytest

from astroviper._kernels import impl
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp import (
    _direct_fourier_transform_ext as reference_ext,
)
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp import (
    cos_sin_turns as reference_cos_sin_turns,
)
from tests.unit.kernels import oracles
from tests.unit.kernels.test_dft_fast import (
    B_CASES,
    EPS,
    ISA,
    PARAMETERS,
    REPO,
    _axes,
    _b_call,
    _call,
    _d_b2_call,
    _misaligned,
    _plane_terms,
    _sky,
    _stokes_i,
    _ulp,
    _words,
)

ext = pytest.importorskip(
    "astroviper._kernels.fast.dft._dft_fast_ext",
    reason="fast DFT module not built",
    exc_type=ModuleNotFoundError,
)

KEYS = ("components", "correlations", "rows", "column_a", "column_b", "m_a")
KEYS += ("nonzero_pixels",)
ISA_ERROR = (
    "isa='avx512': expected 'best' (the best instruction set of the CPU) or "
    "'generic' (the baseline routines)"
)


# ---------------------------------------------------------------- the planes
def _plane(model, pol_map=None, cell=3e-5, m_offset=0.0):
    """(plane, pol_map, l, m) for a model plane (m_pol, n_l, n_m)."""
    plane = np.ascontiguousarray(model)
    l, m = _axes(plane.shape[1], plane.shape[2], cell, m_offset)
    pol_map = np.arange(plane.shape[0]) if pol_map is None else pol_map
    return plane, np.asarray(pol_map, np.int64), l, m


def _yy_minus_xx():
    xx = _sky(2, (24, 24))
    return _plane(np.stack([xx, -xx]))


def _zero_pol(complex_values):
    plane = _sky(4, (2, 16, 20), complex_values)
    plane[1] = 0.0
    return _plane(plane)


def _sparse():
    """30 % of the pixels non-zero in each polarization, rows 2 and 9 and
    columns 4, 13 and 20 zero in both: the pair (20, 4) goes, and 11, the
    mirror of 13, is unpaired."""
    rng = np.random.default_rng(8)
    plane = _sky(8, (2, 24, 24)) * (rng.random((2, 24, 24)) < 0.3)
    plane[:, [2, 9]] = 0.0
    plane[:, :, [4, 13, 20]] = 0.0
    return _plane(plane)


def _negative_zeros():
    plane = _sky(13, (2, 16, 16))
    plane[:, 3] = -0.0
    plane[:, :, 5] = -0.0
    return _plane(plane)


CASES = {
    "stokes_i": lambda: _plane(_stokes_i(1)[0, 0]),
    "yy_minus_xx": _yy_minus_xx,
    "complex_2pol": lambda: _plane(_sky(3, (2, 20, 18), True)),
    "zero_pol": lambda: _zero_pol(False),
    "zero_pol_complex": lambda: _zero_pol(True),
    "pol_map_3102": lambda: _plane(_sky(6, (4, 16, 18), True), [3, 1, 0, 2]),
    "pol_map_001": lambda: _plane(_sky(7, (2, 18, 16), True), [0, 0, 1]),
    "sparse_30_percent": _sparse,
    "negative_zeros": _negative_zeros,
    "m_offset_0.3": lambda: _plane(_sky(9, (2, 20, 20)), m_offset=0.3),
    "all_zero": lambda: _plane(np.zeros((2, 8, 8))),
    "plane_7x131": lambda: _plane(_sky(11, (2, 7, 131)), cell=1e-5),
    "dense_64x64_4pol": lambda: _plane(_sky(12, (4, 64, 64), True), cell=1e-5),
}
for _dtype in (np.float32, np.float64, np.complex64, np.complex128):
    CASES[f"dtype_{np.dtype(_dtype).name}"] = lambda dtype=_dtype: _plane(
        _sky(10, (2, 20, 16), np.dtype(dtype).kind == "c").astype(dtype)
    )

#: name -> (components, correlations), written out by hand.
EXPECTED = {
    "stokes_i": (((0, 0),), ((0, -1, 1.0, 1.0), (0, -1, 1.0, 1.0))),
    "yy_minus_xx": (((0, 0),), ((0, -1, 1.0, 1.0), (0, -1, -1.0, 1.0))),
    "complex_2pol": (
        ((0, 0), (0, 1), (1, 0), (1, 1)),
        ((0, 1, 1.0, 1.0), (2, 3, 1.0, 1.0)),
    ),
    "zero_pol": (((0, 0),), ((0, -1, 1.0, 1.0), (-1, -1, 1.0, 1.0))),
    "zero_pol_complex": (((0, 0), (0, 1)), ((0, 1, 1.0, 1.0), (-1, -1, 1.0, 1.0))),
    "pol_map_3102": (
        ((3, 0), (3, 1), (1, 0), (1, 1), (0, 0), (0, 1), (2, 0), (2, 1)),
        ((0, 1, 1.0, 1.0), (2, 3, 1.0, 1.0), (4, 5, 1.0, 1.0), (6, 7, 1.0, 1.0)),
    ),
    "pol_map_001": (
        ((0, 0), (0, 1), (1, 0), (1, 1)),
        ((0, 1, 1.0, 1.0), (0, 1, 1.0, 1.0), (2, 3, 1.0, 1.0)),
    ),
    "sparse_30_percent": (((0, 0), (1, 0)), ((0, -1, 1.0, 1.0), (1, -1, 1.0, 1.0))),
    "m_offset_0.3": (((0, 0), (1, 0)), ((0, -1, 1.0, 1.0), (1, -1, 1.0, 1.0))),
    "all_zero": ((), ((-1, -1, 1.0, 1.0), (-1, -1, 1.0, 1.0))),
    "dtype_complex64": (
        ((0, 0), (0, 1), (1, 0), (1, 1)),
        ((0, 1, 1.0, 1.0), (2, 3, 1.0, 1.0)),
    ),
}

#: name -> folded pairs (m > 0 with a kept -m), from the axes by hand.
PAIRS = {
    "stokes_i": 11,  # 24 columns: -12 and 0 have no mirror
    "sparse_30_percent": 9,  # 11, less +-8 (columns 20 and 4) and +-1 (13)
    "m_offset_0.3": 0,
    "all_zero": 0,
    "plane_7x131": 65,  # 131 columns: only 0 has no mirror
    "dense_64x64_4pol": 31,
}


# ---------------------------------------------------------------- NumPy's layout and weights
def _parts(plane, pol):
    """The real planes of model polarization pol, in float64: (re, im) or (re,)."""
    values = plane[pol]
    if np.iscomplexobj(values):
        return values.real.astype(np.float64), values.imag.astype(np.float64)
    return (values.astype(np.float64),)


def _numpy_layout(plane, pol_map, m):
    """Path S's analysis reconstructed: the rows and columns non-zero in a
    part of a referenced polarization; the kept columns folded, each m > 0
    with the first kept column of bitwise -m unless that one is paired
    already, in the column order of the m > 0 member, then the unpaired kept
    columns in column order."""
    nonzero = np.zeros(plane.shape[1:], bool)
    for pol in set(pol_map.tolist()):
        for part in _parts(plane, pol):
            nonzero |= part != 0.0
    kept = np.flatnonzero(nonzero.any(axis=0)).tolist()
    bits = m.view(np.uint64)
    first_negative = {}
    for j in kept:
        if m[j] < 0.0:
            first_negative.setdefault(int(bits[j]), j)
    pairs, paired = [], set()
    for j in kept:
        partner = first_negative.get(int(bits[j] ^ np.uint64(1 << 63)))
        if m[j] > 0.0 and partner is not None and partner not in paired:
            paired |= {j, partner}
            pairs.append((j, partner))
    columns = pairs + [(j, -1) for j in kept if j not in paired]
    column_a = np.array([a for a, _ in columns], np.int64)
    return {
        "rows": np.flatnonzero(nonzero.any(axis=1)).astype(np.int64),
        "column_a": column_a,
        "column_b": np.array([b for _, b in columns], np.int64),
        "m_a": m[column_a],
        "nonzero_pixels": int(nonzero.sum()),
    }


def _numpy_pack(plane, layout, l, m):
    """P and Q of the layout's rows, components and folded columns, from W =
    part / sqrt(1 - (l^2 + m^2)) per pixel, as [r // 6, f, r % 6]."""
    n = np.sqrt(1.0 - (l[:, None] * l[:, None] + m[None, :] * m[None, :]))
    components, rows = layout["components"], layout["rows"]
    column_a, column_b = layout["column_a"], layout["column_b"]
    paired = column_b >= 0
    n_columns = column_a.size
    padded = -(-rows.size * len(components) // 6) * 6
    p, q = np.zeros((padded, n_columns)), np.zeros((padded, n_columns))
    for k, i in enumerate(rows):
        for c, (pol, part) in enumerate(components):
            w = _parts(plane, pol)[part][i] / n[i]
            w_a, w_b = w[column_a], w[np.where(paired, column_b, 0)]
            r = k * len(components) + c
            p[r] = np.where(paired, w_a + w_b, w_a)
            q[r] = np.where(paired, w_a - w_b, w_a)
    return tuple(
        np.ascontiguousarray(x.reshape(padded // 6, 6, n_columns).transpose(0, 2, 1))
        for x in (p, q)
    )


def _bits(array):
    return np.ascontiguousarray(array).view(np.uint64)


def _assert_same_layout(layout, expected):
    assert set(layout) == set(KEYS)
    assert layout["components"] == expected["components"]
    assert layout["correlations"] == expected["correlations"]
    assert layout["nonzero_pixels"] == expected["nonzero_pixels"]
    for key in ("rows", "column_a", "column_b", "m_a"):
        assert layout[key].dtype == expected[key].dtype, key
        assert layout[key].shape == expected[key].shape, key
        assert np.array_equal(_bits(layout[key]), _bits(expected[key])), key


# ---------------------------------------------------------------- _analyse
@pytest.mark.parametrize("name", CASES)
def test_analyse_gives_numpy_s_rows_columns_and_pixels(name):
    """Rows, the folded columns, m_a and the non-zero pixels equal the NumPy
    reconstruction's (m_a bitwise), with the dtypes and the keys of the
    contract; the reconstruction pairs the columns that the axes mirror."""
    plane, pol_map, _, m = CASES[name]()
    layout = ext._analyse(plane, pol_map, m)
    expected = _numpy_layout(plane, pol_map, m)
    assert set(layout) == set(KEYS)
    assert type(layout["nonzero_pixels"]) is int
    for key in ("rows", "column_a", "column_b", "m_a"):
        dtype = np.float64 if key == "m_a" else np.int64
        assert layout[key].dtype == dtype and layout[key].ndim == 1, key
        assert np.array_equal(_bits(layout[key]), _bits(expected[key])), key
    assert layout["nonzero_pixels"] == expected["nonzero_pixels"]
    if name in PAIRS:
        assert np.count_nonzero(layout["column_b"] >= 0) == PAIRS[name]


@pytest.mark.parametrize("name", EXPECTED)
def test_analyse_gives_the_hand_written_components_and_correlations(name):
    """Stokes I is one component, (0, -1, 1.0, 1.0) twice; YY = -XX has
    re_sign -1.0 for YY; a complex polarization is (pol, 0) and (pol, 1); a
    zero one is (-1, -1); components follow pol_map's first references."""
    plane, pol_map, _, m = CASES[name]()
    layout = ext._analyse(plane, pol_map, m)
    assert (layout["components"], layout["correlations"]) == EXPECTED[name]
    assert all(type(x) is int for c in layout["components"] for x in c)
    for re_part, im_part, re_sign, im_sign in layout["correlations"]:
        assert type(re_part) is int and type(im_part) is int
        assert type(re_sign) is float and type(im_sign) is float


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 2.0**1000])
@pytest.mark.parametrize("complex_values", [False, True], ids=["real", "complex"])
def test_a_non_finite_or_too_large_referenced_value_gives_none(value, complex_values):
    """In a referenced polarization (the imaginary part of a complex one) the
    analysis fails; in an unreferenced one the layout is the others'."""
    plane, _, _, m = _plane(_sky(20, (3, 16, 16), complex_values))
    if complex_values:
        plane.imag[1, 5, 7] = value
    else:
        plane[1, 5, 7] = value
    assert ext._analyse(plane, np.array([0, 1]), m) is None
    assert ext._analyse(plane, np.array([1]), m) is None
    unreferenced = np.array([2, 0])
    layout = ext._analyse(plane, unreferenced, m)
    assert isinstance(layout, dict)
    expected = _numpy_layout(plane, unreferenced, m)
    for key in ("rows", "column_a", "column_b", "m_a"):
        assert np.array_equal(_bits(layout[key]), _bits(expected[key])), key


def test_the_layouts_give_decide_s_cost_rule():
    """decide() runs this analysis: path S's cost (components x kept rows x
    folded columns) against 64 times the non-zero pixels of _analyse's layout
    gives decide's path, S for a dense complex plane and B (D-B2) for a complex
    plane of one pixel per row and column without mirror pairs."""
    dense = _sky(30, (1, 1, 2, 32, 32), True)
    sparse = np.zeros((1, 1, 1, 64, 64), np.complex128)
    sparse[0, 0, 0, np.arange(64), np.random.default_rng(31).permutation(64)] = (
        1e-3 + 1e-4j
    )
    order = ("uvw", "frequency_coord", "frequency_map", "time_map", "pol_map", "l", "m")
    for model, m_offset, path in ((dense, 0.0, "S"), (sparse, 0.3, "B")):
        call = _call(model, m_offset=m_offset)
        layout = ext._analyse(model[0, 0], call["pol_map"], call["m"])
        cost = len(layout["components"]) * layout["rows"].size * layout["column_a"].size
        assert (cost <= 64 * layout["nonzero_pixels"]) == (path == "S")
        vis = np.zeros(call["uvw"].shape[:2] + (1, call["pol_map"].size), np.complex128)
        assert ext.decide(model, vis, *(call[k] for k in order)) == (
            path,
            (path.replace("B", "R"),),
        )


# ---------------------------------------------------------------- _pack
@pytest.mark.parametrize("name", CASES)
def test_pack_gives_numpy_s_weights_bitwise(name):
    """P and Q are NumPy's bit for bit in the micro-panel order, the padding
    rows +0.0, for the layout of the same plane, pol_map and m."""
    plane, pol_map, l, m = CASES[name]()
    layout = ext._analyse(plane, pol_map, m)
    p, q = ext._pack(plane, layout, l, m)
    rows = layout["rows"].size * len(layout["components"])
    shape = (-(-rows // 6), layout["column_a"].size, 6)
    expected_p, expected_q = _numpy_pack(plane, layout, l, m)
    for array, expected in ((p, expected_p), (q, expected_q)):
        assert array.dtype == np.float64 and array.shape == shape
        assert array.flags.c_contiguous
        assert np.array_equal(_bits(array), _bits(expected))
        padding = array.transpose(0, 2, 1).reshape(shape[0] * 6, shape[1])[rows:]
        assert not _bits(padding).any()


@pytest.mark.parametrize(
    "name", ["dense_64x64_4pol", "sparse_30_percent", "plane_7x131"]
)
@pytest.mark.parametrize("threads", [1, 3, 0, -1])
@pytest.mark.parametrize("isa", ["best", "generic"])
def test_threads_and_isa_give_the_same_layout_and_weights(name, threads, isa):
    """Every thread count and both values of isa give the layout and the
    bits of P and Q of one thread with isa='best'."""
    plane, pol_map, l, m = CASES[name]()
    base = ext._analyse(plane, pol_map, m)
    base_p, base_q = ext._pack(plane, base, l, m)
    layout = ext._analyse(plane, pol_map, m, threads, isa=isa)
    _assert_same_layout(layout, base)
    p, q = ext._pack(plane, layout, l, m, threads=threads, isa=isa)
    assert np.array_equal(_bits(p), _bits(base_p))
    assert np.array_equal(_bits(q), _bits(base_q))


def test_strided_and_misaligned_vectors_are_read_through_copies():
    """pol_map, m and l as strided views or at a misaligned address give the
    contiguous arguments' layout and weights."""
    plane, pol_map, l, m = CASES["pol_map_3102"]()

    def strided(array):
        twice = np.repeat(array, 2)
        assert not twice[::2].flags.c_contiguous
        return twice[::2]

    def misaligned(array):
        copy = np.zeros(array.nbytes + 1, np.uint8)[1:].view(array.dtype)
        copy[...] = array
        assert not copy.flags.aligned
        return copy

    base = ext._analyse(plane, pol_map, m)
    base_p, _ = ext._pack(plane, base, l, m)
    for view in (strided, misaligned):
        layout = ext._analyse(plane, view(pol_map), view(m))
        _assert_same_layout(layout, base)
        p, _ = ext._pack(plane, layout, view(l), view(m))
        assert np.array_equal(_bits(p), _bits(base_p))


def test_the_package_re_exports_the_private_entries():
    """``fast.dft`` re-exports both, as it does ``decide``, outside __all__."""
    from astroviper._kernels.fast import dft

    assert dft._analyse is ext._analyse and dft._pack is ext._pack
    assert "_analyse" not in dft.__all__ and "_pack" not in dft.__all__


# ---------------------------------------------------------------- bad arguments
def _misaligned_plane(plane):
    copy = (
        np.zeros(plane.nbytes + 1, np.uint8)[1:].view(plane.dtype).reshape(plane.shape)
    )
    copy[...] = plane
    assert copy.flags.c_contiguous and not copy.flags.aligned
    return copy


@pytest.mark.parametrize("entry", ["_analyse", "_pack"])
def test_bad_planes_raise_naming_the_plane(entry):
    plane, pol_map, l, m = CASES["complex_2pol"]()
    layout = ext._analyse(plane, pol_map, m)

    def call(bad, bad_m=m):
        if entry == "_analyse":
            return ext._analyse(bad, pol_map, bad_m)
        return ext._pack(bad, layout, l, bad_m)

    with pytest.raises(TypeError, match="plane: expected a numpy.ndarray, not list"):
        call(plane.tolist())
    with pytest.raises(
        TypeError, match="plane: dtype int64, expected float32, float64"
    ):
        call(plane.real.astype(np.int64))
    with pytest.raises(TypeError, match="plane: dtype float16"):
        call(plane.real.astype(np.float16))
    with pytest.raises(
        ValueError, match=r"plane: expected 3 dimensions \(m_pol, n_l, n_m\), not 2"
    ):
        call(plane[0])
    with pytest.raises(ValueError, match="plane: expected 3 dimensions .*, not 5"):
        call(plane[None, None])
    with pytest.raises(ValueError, match="plane: expected a C-contiguous array"):
        call(plane[:, :, ::2], m[::2])
    with pytest.raises(ValueError, match="plane: expected an aligned array"):
        call(_misaligned_plane(plane))


def test_bad_vectors_raise_naming_them():
    plane, pol_map, l, m = CASES["complex_2pol"]()
    layout = ext._analyse(plane, pol_map, m)
    cases = [
        (
            (plane, np.array([0, 2]), m),
            ValueError,
            r"pol_map: value 2 at index 1 is outside \[0, m_pol = 2\)",
        ),
        ((plane, np.array([-1]), m), ValueError, "pol_map: value -1 at index 0"),
        (
            (plane, pol_map.astype(np.int32), m),
            TypeError,
            "pol_map: dtype int32, expected int64",
        ),
        ((plane, pol_map[None], m), ValueError, "pol_map: expected 1 dimension, not 2"),
        (
            (plane, [0, 1], m),
            TypeError,
            "pol_map: expected a numpy.ndarray of int64, not list",
        ),
        (
            (plane, pol_map, m[:-1]),
            ValueError,
            r"m: expected 18 values \(n_m\), not 17",
        ),
        (
            (plane, pol_map, m.astype(np.float32)),
            TypeError,
            "m: dtype float32, expected float64",
        ),
    ]
    for args, error, message in cases:
        with pytest.raises(error, match=message):
            ext._analyse(*args)
    with pytest.raises(ValueError, match=r"l: expected 20 values \(n_l\), not 19"):
        ext._pack(plane, layout, l[1:], m)
    with pytest.raises(ValueError, match=r"m: expected 18 values \(n_m\), not 19"):
        ext._pack(plane, layout, l, np.append(m, 0.5))
    with pytest.raises(TypeError, match="l: dtype float32"):
        ext._pack(plane, layout, l.astype(np.float32), m)


def _tampered(layout, key, change):
    copy = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in layout.items()}
    copy[key] = change(copy[key])
    return copy


def _set(index, value):
    def change(array):
        array[index] = value
        return array

    return change


def test_tampered_layouts_raise_naming_the_key():
    """Every key that the packing reads is checked before it runs."""
    plane, pol_map, l, m = CASES["sparse_30_percent"]()  # 24 x 24, two real pols
    layout = ext._analyse(plane, pol_map, m)
    rows = layout["rows"]
    cases = [
        (
            _tampered(layout, "rows", _set(-1, 24)),
            r"layout\['rows'\]: row 24 at index \d+ is outside \[0, n_l = 24\)",
        ),
        (
            _tampered(layout, "rows", _set(0, -1)),
            r"layout\['rows'\]: row -1 at index 0",
        ),
        (
            _tampered(layout, "rows", lambda r: r[::-1].copy()),
            r"layout\['rows'\]: not strictly increasing at index 1",
        ),
        (
            _tampered(layout, "rows", _set(1, rows[0])),
            r"layout\['rows'\]: not strictly increasing at index 1",
        ),
        (
            _tampered(layout, "column_a", _set(0, 24)),
            r"layout\['column_a'\]: column 24 at index 0 is outside \[0, n_m = 24\)",
        ),
        (
            _tampered(layout, "column_a", _set(0, -1)),
            r"layout\['column_a'\]: column -1 at index 0",
        ),
        (
            _tampered(layout, "column_b", _set(0, 24)),
            r"layout\['column_b'\]: column 24 at index 0 is neither -1",
        ),
        (
            _tampered(layout, "column_b", _set(0, -2)),
            r"layout\['column_b'\]: column -2 at index 0",
        ),
        (
            _tampered(layout, "column_b", lambda b: b[:-1].copy()),
            r"layout: column_a, column_b and m_a have lengths 12, 11 and 12 \(expected equal lengths\)",
        ),
        (
            _tampered(layout, "m_a", lambda a: a[1:].copy()),
            r"layout: column_a, column_b and m_a have lengths 12, 12 and 11",
        ),
        (
            _tampered(layout, "m_a", _set(0, np.nextafter(layout["m_a"][0], 1.0))),
            r"layout\['m_a'\]: not m\[column_a\] bit for bit at index 0",
        ),
        (
            _tampered(layout, "components", lambda c: ((2, 0),) + c[1:]),
            r"layout\['components'\]\[0\]: pol 2 is outside \[0, m_pol = 2\)",
        ),
        (
            _tampered(layout, "components", lambda c: ((0, 1),) + c[1:]),
            r"layout\['components'\]\[0\]: part 1, expected 0, or 1 for a complex model",
        ),
    ]
    # 9 pairs and 3 unpaired kept columns (m = -12, 0 and -1 cells); 22 kept rows
    assert layout["column_a"].size == 12 and rows.size == 22
    for bad, message in cases:
        with pytest.raises(ValueError, match=message):
            ext._pack(plane, bad, l, m)
    types = [
        ([layout], "layout: expected the dict that _analyse returns, not list"),
        (
            _tampered(layout, "rows", lambda r: r.astype(np.int32)),
            r"layout\['rows'\]: dtype int32, expected int64",
        ),
        (
            _tampered(layout, "m_a", lambda a: a.tolist()),
            r"layout\['m_a'\]: expected a numpy.ndarray of float64, not list",
        ),
        (
            _tampered(layout, "components", lambda c: 0),
            r"layout\['components'\]: expected a tuple of \(pol, part\) pairs, not int",
        ),
        (
            _tampered(layout, "components", lambda c: ((0, 0, 0),)),
            r"layout\['components'\]\[0\]: expected a \(pol, part\) pair",
        ),
        (
            _tampered(layout, "components", lambda c: ((0.0, 0),)),
            r"layout\['components'\]\[0\]: expected a pair of ints",
        ),
    ]
    for bad, message in types:
        with pytest.raises(TypeError, match=message):
            ext._pack(plane, bad, l, m)
    for key in ("components", "rows", "column_a", "column_b", "m_a"):
        missing = {k: v for k, v in layout.items() if k != key}
        with pytest.raises(ValueError, match=f"layout: no key '{key}'"):
            ext._pack(plane, missing, l, m)


def test_a_complex_part_of_a_real_plane_and_another_plane_s_pols_are_refused():
    """The layout of a complex plane of four polarizations packs neither a
    plane of two of them (its pol 3) nor a real plane (its part 1)."""
    complex_plane, pol_map, l, m = CASES["pol_map_3102"]()
    layout = ext._analyse(complex_plane, pol_map, m)
    with pytest.raises(
        ValueError, match=r"layout\['components'\]\[0\]: pol 3 is outside"
    ):
        ext._pack(np.ascontiguousarray(complex_plane[:2]), layout, l, m)
    with pytest.raises(
        ValueError, match=r"layout\['components'\]\[1\]: part 1, expected 0"
    ):
        ext._pack(np.ascontiguousarray(complex_plane.real), layout, l, m)


@pytest.mark.parametrize("entry", ["_analyse", "_pack"])
def test_isa_is_a_keyword_of_best_or_generic(entry):
    """isa='avx512' raises ValueError with the rework's parse_isa text; isa is
    keyword-only."""
    plane, pol_map, l, m = CASES["stokes_i"]()
    layout = ext._analyse(plane, pol_map, m)
    args = (plane, pol_map, m) if entry == "_analyse" else (plane, layout, l, m)
    function = getattr(ext, entry)
    with pytest.raises(ValueError, match=f"^{re.escape(ISA_ERROR)}$"):
        function(*args, isa="avx512")
    with pytest.raises(TypeError):
        function(*args, 1, "best")
    with pytest.raises(TypeError):
        function(*args, 1.5)


# ---------------------------------------------------------------- engine choice (FW test 8)
SIGN_BIT = 1 << 63
TILE = 64  # kOTileCells
ENGINES_ERROR = r"engine O's packed .* differ from its counting pass"


def _axis_classes(x, kept):
    """The kept classes of an axis in rank order, (representative, partner or
    -1): i pairs with i' where x[i'] is bitwise -x[i], x[i] is not +-0 and
    both bit patterns occur once; the representative is the member > 0, else
    the only one; a class is kept when a member is."""
    bits = x.view(np.uint64).tolist()
    count = collections.Counter(bits)
    index = {b: i for i, b in enumerate(bits)}
    classes = []
    for i, b in enumerate(bits):
        mirror = b ^ SIGN_BIT
        paired = x[i] != 0.0 and count[b] == 1 and count[mirror] == 1
        partner = index[mirror] if paired else -1
        if (partner < 0 or x[i] > 0.0) and (
            kept[i] or (partner >= 0 and kept[partner])
        ):
            classes.append((i, partner))
    return classes


def _orbits(nonzero, l, m):
    """Engine O's records by the definitions: (n4, n8, tiles), tiles mapping
    each non-empty (tile row, tile column) to (rows_t, cols_t, has_O8)."""
    _, _, records = _records(nonzero, l, m)
    cells = collections.defaultdict(list)
    for (r, c), kind in records.items():
        cells[r // TILE, c // TILE].append((r, c, kind))
    tiles = {
        tile: (
            len({r for r, _, _ in v}),
            len({c for _, c, _ in v}),
            8 in {k for *_, k in v},
        )
        for tile, v in cells.items()
    }
    kinds = list(records.values())
    return kinds.count(4), kinds.count(8), tiles


def _records(nonzero, l, m):
    """(rows, columns, records): the kept axis classes and engine O's records
    by the definitions, {(row rank, column rank): 4 or 8}."""
    rows = _axis_classes(l, nonzero.any(axis=1))
    columns = _axis_classes(m, nonzero.any(axis=0))

    def members(cls):
        return [cls[0]] if cls[1] < 0 else list(cls)

    full = np.zeros((len(rows), len(columns)), bool)  # the non-empty quads
    for r, a in enumerate(rows):
        for c, b in enumerate(columns):
            full[r, c] = nonzero[np.ix_(members(a), members(b))].any()
    l_size = [int(np.abs(l[[a]]).view(np.uint64)[0]) for a, _ in rows]
    m_size = [int(np.abs(m[[b]]).view(np.uint64)[0]) for b, _ in columns]
    row_count, column_count = collections.Counter(l_size), collections.Counter(m_size)

    def eligible(size):
        return row_count[size] == 1 and column_count[size] == 1

    row_star = [m_size.index(x) if eligible(x) else -1 for x in l_size]
    column_star = [l_size.index(x) if eligible(x) else -1 for x in m_size]
    records = {}
    for r, c in np.argwhere(full).tolist():
        r_star, c_star = column_star[c], row_star[r]
        if r_star >= 0 and c_star >= 0 and r_star != r and full[r_star, c_star]:
            if (r, c) < (r_star, c_star):
                records[r, c] = 8  # the canonical quad of the pair
        else:
            records[r, c] = 4
    return rows, columns, records


def _engine_rule(
    n4, n8, tiles, pixels, kept_rows, n_components, chains, parts, n_l, n_m
):
    """(E, F_O, F_R, M_O, M_R) of FW section 3.4."""
    f_o = n4 * (34 + 16 * n_components) + n8 * (36 + 28 * n_components)
    f_o += sum(65 * (1 + has_o8) * (r + c) for r, c, has_o8 in tiles.values())
    f_r = pixels * (53 + 4 * chains * parts)
    m_r = 8 * pixels * (2 + chains * parts) + 8 * (kept_rows + 1)
    m_o = n4 * (12 + 32 * n_components) + n8 * (12 + 64 * n_components)
    m_o += 32 * len(tiles) + 4 * sum(r for r, _, _ in tiles.values()) + 24 * (n_l + n_m)
    return ("O" if 2 * f_o <= f_r and m_o <= m_r else "R"), f_o, f_r, m_o, m_r


def _chains(correlations):
    """Engine R's chains: the distinct (re, im, re_sign, im_sign) keys of the
    non-zero polarizations, a sign compared only where its part exists."""
    keys = {
        (re_, im_, re_sign if re_ >= 0 else None, im_sign if im_ >= 0 else None)
        for re_, im_, re_sign, im_sign in correlations
        if re_ >= 0 or im_ >= 0
    }
    return len(keys)


def _nonzero(plane, pol_map):
    nonzero = np.zeros(plane.shape[1:], bool)
    for pol in set(pol_map.tolist()):
        for part in _parts(plane, pol):
            nonzero |= part != 0.0
    return nonzero


def _expected_engines(plane, pol_map, l, m):
    """The tuple of plane_engines by the NumPy classifier (N_c and C from the
    analysis's components and correlations, checked by the tests above)."""
    nonzero = _nonzero(plane, pol_map)
    layout = ext._analyse(plane, pol_map, m)
    n4, n8, tiles = _orbits(nonzero, l, m)
    engine, f_o, f_r, m_o, m_r = _engine_rule(
        n4,
        n8,
        tiles,
        int(nonzero.sum()),
        int(nonzero.any(axis=1).sum()),
        len(layout["components"]),
        _chains(layout["correlations"]),
        2 if np.iscomplexobj(plane) else 1,
        *plane.shape[1:],
    )
    return (engine, n4, n8, f_o, f_r, m_o, m_r)


def _engines(plane, pol_map, l, m, **options):
    """plane_engines of one plane (m_pol, n_l, n_m): its tuple."""
    (result,) = ext.plane_engines(plane[None, None], l, m, pol_map, **options)
    return result


def _route(call):
    """The engines that decide names by default for a call of path B (its
    arguments by name), by the NumPy rule: per model plane, a_time * m_chan +
    a_chan, None without samples, else "R" for a D-B2 call (no used row with
    w != 0), else the rule's engine of the plane (_expected_engines)."""
    model = np.asarray(call["model"])
    uvw = np.asarray(call["uvw"])
    used = np.isfinite(uvw).all(axis=2)
    has_w = bool((used & (uvw[..., 2] != 0.0)).any())
    times = set(np.asarray(call["time_map"])[used.any(axis=1)].tolist())
    channels = set(np.asarray(call["frequency_map"]).tolist())
    pol_map = np.asarray(call["pol_map"], np.int64)
    l, m = np.asarray(call["l"], np.float64), np.asarray(call["m"], np.float64)
    engines = []
    for a_time, a_chan in np.ndindex(model.shape[:2]):
        if a_time not in times or a_chan not in channels:
            engines.append(None)
        elif not has_w:
            engines.append("R")
        else:
            plane = np.ascontiguousarray(model[a_time, a_chan])
            engines.append(_expected_engines(plane, pol_map, l, m)[0])
    return tuple(engines)


def _lm(n_l, n_m, cell=3e-5, m_cell=None, l_offset=0.0, m_offset=0.0):
    """l and m as _axes makes them, each optionally shifted (in cells)."""
    m_cell = cell if m_cell is None else m_cell
    l = np.array([((n_l // 2 - i) + l_offset) * cell for i in range(n_l)])
    m = np.array([(j - n_m // 2 + m_offset) * m_cell for j in range(n_m)])
    return l, m


def _annulus(seed):
    plane = _sky(seed, (1, 64, 64))
    i, j = np.indices((64, 64)) - 32
    plane[:, (i * i + j * j >= 100) & (i * i + j * j < 400)] = 0.0
    return plane


def _sparse_plane(seed, shape, fill):
    rng = np.random.default_rng(seed)
    return _sky(seed, shape) * (rng.random(shape) < fill)


#: name -> (plane, l, m, expected engine, n8 > 0 or None for either).
GRIDS = {
    "centred_64x64_dense": lambda: (_sky(40, (1, 64, 64)), *_lm(64, 64), "O", True),
    "centred_48x64_other_cells": lambda: (
        _sky(41, (1, 48, 64)),
        *_lm(48, 64, 3e-5, 3e-5 * np.sqrt(2.0)),
        "O",
        False,
    ),
    "centred_zero_annulus": lambda: (_annulus(42), *_lm(64, 64), "O", True),
    "sparse_5_percent": lambda: (
        _sparse_plane(43, (1, 64, 64), 0.05),
        *_lm(64, 64),
        "R",
        None,
    ),
    "both_axes_off_centre": lambda: (
        _sky(44, (1, 64, 64)),
        *_lm(64, 64, l_offset=0.2, m_offset=0.2),
        "R",
        True,  # no mirror pair, but |l| and |m| coincide (by hand below)
    ),
    "l_off_centre_stokes_i": lambda: (
        _stokes_i(45, 64, 64)[0, 0],
        *_lm(64, 64, l_offset=0.2),
        "O",
        False,
    ),
}


@pytest.mark.parametrize("name", GRIDS)
def test_engine_choice_on_the_design_s_grids(name):
    """The design's grids get the expected engine (O8 records where the cells
    are equal), and every field is the NumPy classifier's."""
    plane, l, m, engine, has_o8 = GRIDS[name]()
    pol_map = np.arange(plane.shape[0])
    result = _engines(plane, pol_map, l, m)
    assert result == _expected_engines(plane, pol_map, l, m)
    assert all(type(x) is int for x in result[1:])
    assert result[0] == engine
    if has_o8 is not None:
        assert (result[2] > 0) == has_o8
    if engine == "O":
        assert result[5] <= result[6] and 2 * result[3] <= result[4]


def test_the_rule_s_values_by_hand():
    """Centred dense 64 x 64 of equal cells: 33 x 33 classes, the 33 diagonal
    quads O4 and the other 1056 merged into 528 O8 records. Only l off-centre
    by 0.2 px (dense Stokes I, N_c = C = 1): 64 x 33 O4 records in one tile,
    F_O = 2112 x 50 + 65 x 97 = 111,905 against F_R = 4096 x 57 = 233,472
    (0.479) and M_O = 2112 x 44 + 32 + 4 x 64 + 24 x 128 = 96,288 against M_R
    = 8 x 4096 x 3 + 8 x 65 = 98,824: 'O' by the rule (FW section 3.4), where
    FW's test list (section 7, item 8) says 'R' (an erratum of the list). Both
    axes off-centre by 0.2 px: 64 x 64 singleton classes, but 63 magnitudes
    (0.2 .. 31.2 and 0.8 .. 30.8 cells) are on both axes, bitwise: the 63
    diagonal quads and the 127 of the row of 32.2 or the column of 31.8 cells
    are O4, the other 63 x 63 - 63 merge into 1953 O8 records; F_O = 190 x 50
    + 1953 x 64 + 65 x 2 x 128 = 151,132 > F_R / 2: 'R'."""
    plane, l, m, _, _ = GRIDS["centred_64x64_dense"]()
    result = _engines(plane, np.array([0]), l, m)
    assert result[:3] == ("O", 33, 528)
    plane, l, m, _, _ = GRIDS["l_off_centre_stokes_i"]()
    result = _engines(plane, np.array([0, 1]), l, m)
    assert result == ("O", 2112, 0, 111905, 233472, 96288, 98824)
    plane, l, m, _, _ = GRIDS["both_axes_off_centre"]()
    result = _engines(plane, np.array([0]), l, m)
    assert result[:5] == ("R", 190, 1953, 151132, 233472)


def _mixed(x):
    """An axis with some mirror pairs broken: a value moved by one ulp, a
    duplicated value, and a -0.0 beside the +0.0."""
    x = x.copy()
    x[3] = np.nextafter(x[3], np.inf)
    x[10] = x[11]
    x[5] = -0.0
    return x


def _random_case(seed, shape, fill, complex_values=False, cell=3e-5, **axes):
    """A plane of independent random masks per polarization (fill of each),
    on axes optionally shifted (l_offset, m_offset) or mixed (mix_l, mix_m)."""
    rng = np.random.default_rng(seed)
    plane = _sky(seed, shape, complex_values) * (rng.random(shape) < fill)
    l, m = _lm(
        *shape[1:],
        cell,
        l_offset=axes.get("l_offset", 0.0),
        m_offset=axes.get("m_offset", 0.0),
    )
    l = _mixed(l) if axes.get("mix_l") else l
    m = _mixed(m) if axes.get("mix_m") else m
    return plane, np.arange(shape[0]), l, m


def _yy_minus_xx_random():
    plane, pol_map, l, m = _random_case(56, (1, 64, 64), 0.4)
    return np.concatenate([plane, -plane]), np.array([0, 1]), l, m


RANDOM = {
    "fill_10_real_centred": lambda: _random_case(50, (1, 64, 64), 0.1),
    "fill_50_complex_2pol_m_shifted": lambda: _random_case(
        51, (2, 40, 56), 0.5, True, m_offset=0.25
    ),
    "fill_70_complex_4pol_7x131": lambda: _random_case(
        52, (4, 7, 131), 0.7, True, 1e-5
    ),
    "fill_90_real_4pol_mixed_l": lambda: _random_case(53, (4, 64, 48), 0.9, mix_l=True),
    "fill_60_real_2pol_mixed_m": lambda: _random_case(54, (2, 64, 64), 0.6, mix_m=True),
    "fill_30_complex_mixed_both": lambda: _random_case(
        55, (1, 48, 64), 0.3, True, mix_l=True, mix_m=True
    ),
    "fill_40_yy_minus_xx": _yy_minus_xx_random,
    # 66 row classes: two tile rows (the transpose of the 7 x 131, as small)
    "fill_50_real_2pol_131x7": lambda: _random_case(57, (2, 131, 7), 0.5, cell=1e-5),
}


@pytest.mark.parametrize("name", RANDOM)
def test_engine_choice_on_random_masks_is_numpy_s(name):
    """Random masks (10-90 % fill) on mirrored, shifted and mixed axes, real,
    complex and 4-polarization models (N_c 1 to 8, C 1 to 4): every field is
    the NumPy classifier's, and an 'O' plane has M_O <= M_R."""
    plane, pol_map, l, m = RANDOM[name]()
    result = _engines(plane, pol_map, l, m)
    assert result == _expected_engines(plane, pol_map, l, m)
    if result[0] == "O":
        assert result[5] <= result[6]


def _case(name):
    """(plane, pol_map, l, m) of a grid or a random case."""
    if name in GRIDS:
        plane, l, m, _, _ = GRIDS[name]()
        return plane, np.arange(plane.shape[0]), l, m
    return RANDOM[name]()


@pytest.mark.parametrize(
    "name",
    [
        "centred_64x64_dense",
        "sparse_5_percent",
        "fill_70_complex_4pol_7x131",
        "fill_50_real_2pol_131x7",
    ],
)
@pytest.mark.parametrize("threads", [3, 0, -1])
def test_engine_choice_does_not_depend_on_the_threads(name, threads):
    """The counting pass and the packing on several workers (one or two tile
    rows and columns) give one worker's tuple, and the packing's check passes."""
    plane, pol_map, l, m = _case(name)
    assert _engines(plane, pol_map, l, m, _threads=threads) == _engines(
        plane, pol_map, l, m
    )


def test_engine_choice_does_not_depend_on_scale_or_storage():
    """Scaling the values (the same non-zero map) and float32 against float64
    (complex64 against complex128) storage of the same values give the same
    tuple."""
    plane, pol_map, l, m = RANDOM["fill_60_real_2pol_mixed_m"]()
    base = _engines(plane, pol_map, l, m)
    for factor in (0.25, 3.0, 1e6):
        assert _engines(plane * factor, pol_map, l, m) == base
    single = plane.astype(np.float32)
    assert _engines(single, pol_map, l, m) == _engines(
        single.astype(np.float64), pol_map, l, m
    )
    plane, pol_map, l, m = RANDOM["fill_50_complex_2pol_m_shifted"]()
    single = plane.astype(np.complex64)
    assert _engines(single, pol_map, l, m) == _engines(
        single.astype(np.complex128), pol_map, l, m
    )


def test_an_all_zero_plane_gives_r_and_a_nan_gives_none():
    """An all-zero plane has no record: 'R' (M_O = 24 (n_l + n_m) > M_R = 8).
    NaN in a referenced polarization: None; in an unreferenced one, the tuple
    of the referenced ones."""
    l, m = _lm(16, 20)
    assert _engines(np.zeros((2, 16, 20)), np.array([0, 1]), l, m) == (
        "R",
        0,
        0,
        0,
        0,
        24 * 36,
        8,
    )
    plane = _sky(60, (3, 16, 20))
    plane[2, 4, 5] = np.nan
    assert _engines(plane, np.array([0, 2]), l, m) is None
    referenced = np.array([1, 0])
    assert _engines(plane, referenced, l, m) == _expected_engines(
        plane, referenced, l, m
    )


def test_the_planes_come_in_a_time_and_channel_order():
    """m_time 2 x m_chan 3: item a_time * 3 + a_chan is that plane's tuple
    (None for the plane with a NaN)."""
    l, m = _lm(24, 32)
    model = np.stack(
        [
            np.stack(
                [
                    _sparse_plane(
                        70 + 3 * t + c, (2, 24, 32), 0.15 + 0.3 * (3 * t + c) / 5
                    )
                    for c in range(3)
                ]
            )
            for t in range(2)
        ]
    )
    model[1, 0, 1, 3, 3] = np.nan
    pol_map = np.array([0, 1])
    results = ext.plane_engines(model, l, m, pol_map)
    assert isinstance(results, tuple) and len(results) == 6
    for t in range(2):
        for c in range(3):
            plane = np.ascontiguousarray(model[t, c])
            if (t, c) == (1, 0):
                assert results[3 * t + c] is None
            else:
                assert results[3 * t + c] == _expected_engines(plane, pol_map, l, m)
                assert results[3 * t + c] == _engines(plane, pol_map, l, m)
    assert len({r for r in results if r is not None}) == 5


@pytest.mark.parametrize("what", ["o4", "o8", "rows", "columns", "tiles"])
@pytest.mark.parametrize(
    "name",
    ["centred_64x64_dense", "centred_48x64_other_cells", "fill_50_real_2pol_131x7"],
)
def test_the_packing_s_check_fails_on_miscounted_tiles(what, name):
    """Negative controls: each perturbation of the counts before the packing
    (a tile's O4 records, its O8/O4 split, its rows or columns, or a tile
    dropped) raises RuntimeError, with and without O8 records, on one tile and
    on two tile rows."""
    plane, pol_map, l, m = _case(name)
    with pytest.raises(RuntimeError, match=ENGINES_ERROR):
        _engines(plane, pol_map, l, m, _miscount=what)
    assert _engines(plane, pol_map, l, m, _miscount=None) == _engines(
        plane, pol_map, l, m
    )


def test_plane_engines_refuses_bad_arguments():
    plane, l, m, _, _ = GRIDS["centred_48x64_other_cells"]()
    model, pol_map = plane[None, None], np.array([0])
    with pytest.raises(TypeError, match="model: expected a numpy.ndarray, not list"):
        ext.plane_engines(model.tolist(), l, m, pol_map)
    with pytest.raises(TypeError, match="model: dtype int64, expected float32"):
        ext.plane_engines(model.astype(np.int64), l, m, pol_map)
    with pytest.raises(
        ValueError,
        match=r"model: expected 5 dimensions \(m_time, m_chan, m_pol, n_l, n_m\), not 3",
    ):
        ext.plane_engines(plane, l, m, pol_map)
    with pytest.raises(ValueError, match=r"l: expected 48 values \(n_l\), not 47"):
        ext.plane_engines(model, l[1:], m, pol_map)
    with pytest.raises(ValueError, match=r"m: expected 64 values \(n_m\), not 63"):
        ext.plane_engines(model, l, m[1:], pol_map)
    with pytest.raises(TypeError, match="l: dtype float32, expected float64"):
        ext.plane_engines(model, l.astype(np.float32), m, pol_map)
    with pytest.raises(TypeError, match="pol_map: dtype int32, expected int64"):
        ext.plane_engines(model, l, m, pol_map.astype(np.int32))
    with pytest.raises(
        ValueError, match=r"pol_map: value 1 at index 0 is outside \[0, m_pol = 1\)"
    ):
        ext.plane_engines(model, l, m, np.array([1]))
    with pytest.raises(ValueError, match="pol_map: expected 1 dimension, not 2"):
        ext.plane_engines(model, l, m, pol_map[None])
    for bad_l, bad_m in ((np.where(l == l[0], np.nan, l), m), (l, m + 1.0)):
        with pytest.raises(
            ValueError, match=r"l, m: expected finite values with max\(l\^2\)"
        ):
            ext.plane_engines(model, bad_l, bad_m, pol_map)
    with pytest.raises(ValueError, match="_miscount: 'n4', expected None, 'o4'"):
        ext.plane_engines(model, l, m, pol_map, _miscount="n4")
    with pytest.raises(TypeError):
        ext.plane_engines(model, l, m, pol_map, 1)
    with pytest.raises(TypeError):
        ext.plane_engines(model, l, m, pol_map, _threads=1.5)


def test_a_non_contiguous_model_is_read_through_a_copy():
    """A strided or misaligned model gives the contiguous one's tuples."""
    plane, pol_map, l, m = RANDOM["fill_50_complex_2pol_m_shifted"]()
    model = plane[None, None]
    twice = np.repeat(model, 2, axis=4)[..., ::2]
    assert not twice.flags.c_contiguous
    misaligned = (
        np.zeros(model.nbytes + 1, np.uint8)[1:].view(model.dtype).reshape(model.shape)
    )
    misaligned[...] = model
    assert not misaligned.flags.aligned
    base = ext.plane_engines(model, l, m, pol_map)
    assert ext.plane_engines(twice, l, m, pol_map) == base
    assert ext.plane_engines(misaligned, l, m, pol_map) == base


# ---------------------------------------------------------------- engine O's core (FW test 7)
C_LIGHT = 299792458.0
CORE_ERROR = (
    r"^turns: .* at index \d+ is outside the core's domain, finite turns with "
    r"\|t\| <= 1/8$"
)
REFERENCE_SOURCE = (
    REPO / "src/astroviper/processing_functions/include/cos_sin_of_turns.hpp"
)
CORE_SOURCE = REPO / "src/astroviper/_kernels/fast/dft/src/dft_o_kernels.inc"


def _core_turns():
    """The edges (+-0, +-1/8, the largest below 1/8, +-5e-324, the smallest
    normal), then log-uniform turns from 2^-60 to 1/8 of both signs, then 1e6
    uniform turns in [-1/8, 1/8]."""
    rng = np.random.default_rng(7)
    below = np.nextafter(0.125, 0.0)
    tiny = np.finfo(np.float64).smallest_normal
    edges = np.array([0.0, -0.0, 0.125, -0.125, below, -below, 5e-324, -5e-324])
    edges = np.concatenate([edges, [tiny, -tiny]])
    magnitudes = 2.0 ** rng.uniform(-60.0, -3.0, 20_000)
    signs = rng.choice([-1.0, 1.0], magnitudes.size)
    return np.concatenate(
        [edges, signs * magnitudes, rng.uniform(-0.125, 0.125, 10**6)]
    )


@pytest.mark.parametrize("isa", ["best", "generic"])
def test_the_core_is_bitwise_the_reference(isa):
    """FW test 7: the core (o_core_staged, no reduction) is bitwise the
    reference's cos_sin_turns for |t| <= 1/8, through both chain counts that
    o_tile stages, and on every count from 1 to 17 (the edges first: 1 to 8
    lanes of one record, 16 of two, and a tail of 1 lane)."""
    turns = _core_turns()
    assert np.abs(turns).max() == 0.125
    assert np.abs(turns[turns != 0]).min() == 5e-324
    for part in [turns] + [turns[:count] for count in range(1, 18)]:
        got = ext.cos_sin_turns_core(part, isa=isa)
        for values, expected in zip(got, reference_cos_sin_turns(part), strict=True):
            np.testing.assert_array_equal(
                values.view(np.uint64), expected.view(np.uint64)
            )


@pytest.mark.parametrize("bad", [np.nextafter(0.125, 1.0), 0.2, -0.2, np.nan, np.inf])
def test_the_core_refuses_turns_outside_its_domain(bad):
    with pytest.raises(ValueError, match=CORE_ERROR):
        ext.cos_sin_turns_core(np.array([0.0, 0.1, bad]))
    with pytest.raises(ValueError, match=f"^{re.escape(ISA_ERROR)}$"):
        ext.cos_sin_turns_core(np.array([0.0]), isa="avx512")
    with pytest.raises(TypeError):
        ext.cos_sin_turns_core(np.array([0.0]), "best")


def _tree(node, env):
    """An expression of Python's ast as nested tuples (operator name, operand,
    ...), its names replaced by their trees in env (else kept as leaves) and
    its numbers as ("const", value); operands stay in their order."""
    if isinstance(node, ast.BinOp):
        return (type(node.op).__name__, _tree(node.left, env), _tree(node.right, env))
    if isinstance(node, ast.Name):
        return env.get(node.id, node.id)
    if isinstance(node, ast.Constant) and type(node.value) is float:
        return ("const", node.value)
    raise AssertionError(f"not an arithmetic node: {ast.dump(node)}")


def _expression(text, env):
    return _tree(ast.parse(" ".join(text.split()), mode="eval").body, env)


def _substitute(tree, old, new):
    if tree == old:
        return new
    if isinstance(tree, tuple) and tree[0] != "const":
        return (tree[0], *(_substitute(t, old, new) for t in tree[1:]))
    return tree


def _reference_core():
    """The trees of the reference's x, z, sin_x and cos_x in its
    cos_sin_of_turns, as main's #480 writes it (the template whose first
    reduction is reduce_turns' with AnyTurns, the form of the binding's
    cos_sin_turns, else round_to_integer's; its reduced and quarter lines are
    checked as text), with its reduced angle, ``reduced - 0.25 * quarter``,
    as the leaf t: for |t| <= 1/8, the core's domain, both reductions give
    reduced = t exactly and quarter = 0, so the core is the rest of the
    function on t."""
    text = REFERENCE_SOURCE.read_text()
    (function,) = re.findall(
        r"^template <bool AnyTurns = false>\ninline void cos_sin_of_turns\(.*?^\}",
        text,
        re.M | re.S,
    )
    lines = dict(re.findall(r"const double (\w+) =\s*([^;]+);", function))
    assert " ".join(lines["reduced"].split()) == (
        "AnyTurns ? reduce_turns(turns) : turns - round_to_integer(turns)"
    )
    assert lines["quarter"] == "round_to_integer(4.0 * reduced)"
    reduced = _expression("reduced - 0.25 * quarter", {})
    x = _expression(lines["x"], {})
    assert x == ("Mult", "kTwoPi", reduced)  # x = kTwoPi * (the reduced angle)
    env = {"x": _substitute(x, reduced, "t")}
    for name in ("z", "sin_x", "cos_x"):
        env[name] = _expression(lines[name], env)
    return env


def _core_nodes(text):
    """The trees of o_core_staged's variables after its statements, each
    ``v[i] = expression;`` evaluated in order with the trees of the earlier
    ones (the lane index [i] dropped)."""
    (body,) = re.findall(r"inline void o_core_staged\(.*?#undef DFT_O_EACH", text, re.S)
    env = {}
    for name, expression in re.findall(r"(\w+)\[i\] = ([^;{}]+);", body):
        env[name] = _expression(expression.replace("[i]", ""), env)
    return env


def _core_matches(text, reference):
    nodes = _core_nodes(text)
    return (nodes["x"], nodes["z"], nodes["s"], nodes["c"]) == (
        reference["x"],
        reference["z"],
        reference["sin_x"],
        reference["cos_x"],
    )


def test_the_core_is_the_reference_s_expression_node_for_node():
    """FW test 7's text test. Method: the right-hand sides of the reference's
    x, z, sin_x and cos_x lines (direct_fourier_transform.cpp, its
    cos_sin_of_turns template since main's #480, whose reduced and quarter
    lines are checked as text) and the statements of the core (o_core_staged in
    dft_o_kernels.inc) are parsed into expression trees by Python's ast (whose
    precedence and left associativity of +, - and * are C's), the reference's
    reduced angle replaced by the core's unreduced t and the core's statements
    evaluated in order, each variable bound to the tree of its last
    assignment. Trees keep every operand in its place (no commutation, no
    regrouping), so they are equal only if each node, operand and grouping is
    the reference's; cos is cos_x and sin is sin_x. Six copies of the core
    with one change each (a product's operands swapped, a coefficient, an
    operator, a sum's operands swapped, an extra node, a dropped step) must
    not match."""
    reference = _reference_core()
    text = CORE_SOURCE.read_text()
    assert _core_matches(text, reference)
    (body,) = re.findall(r"inline void o_core_staged\(.*?#undef DFT_O_EACH", text, re.S)
    # 2 for x and z, 2 x 10 for the two polynomials, 8 for sin_x and cos_x
    assert len(re.findall(r"(\w+)\[i\] = ([^;{}]+);", body)) == 30
    mutations = [
        ("a[i] = x[i] * z[i];", "a[i] = z[i] * x[i];"),
        ("sp[i] = sp[i] + kSin3;", "sp[i] = sp[i] + kSin2;"),
        ("b[i] = 1.0 - b[i];", "b[i] = 1.0 + b[i];"),
        ("c[i] = b[i] + a[i];", "c[i] = a[i] + b[i];"),
        ("x[i] = kTwoPi * t[i];", "x[i] = kTwoPi * t[i] * 1.0;"),
    ]
    for old, new in mutations:
        assert text.count(old) == 1, old
        assert not _core_matches(text.replace(old, new), reference), new
    assert not _core_matches(text.replace("cp[i] = cp[i] * z[i];", "", 1), reference)


# ---------------------------------------------------------------- engine O's calls
#: Test 8's O grids, its asymmetric R grid (no mirror pair: O4 records with
#: zero slots, and O8 records of magnitudes on both axes), and two random
#: cases of two tile rows (131 x 7) or two tile columns and 8 components
#: (7 x 131, complex 4-polarization).
O_GRIDS = (
    "centred_64x64_dense",
    "centred_48x64_other_cells",
    "centred_zero_annulus",
    "l_off_centre_stokes_i",
    "both_axes_off_centre",
    "fill_50_real_2pol_131x7",
    "fill_70_complex_4pol_7x131",
)


def _o_call(
    case,
    seed=0,
    n_time=3,
    n_baseline=100,
    n_chan=3,
    uv=1.5e3,
    w_scale=1.0,
    model_dtype=None,
    vis_dtype=np.complex128,
):
    """The arguments of a call with w != 0 (vis_data zero) of one model plane:
    a grid or random case (its name) or (plane, pol_map, l, m); uvw uniform in
    +-uv metres, w times w_scale; model_dtype adds imaginary parts where the
    plane is real and non-zero."""
    plane, pol_map, l, m = _case(case) if isinstance(case, str) else case
    rng = np.random.default_rng(seed)
    model = plane[None, None]
    if model_dtype is not None:
        if np.dtype(model_dtype).kind == "c" and not np.iscomplexobj(model):
            model = model + 1j * rng.uniform(-1e-4, 1e-4, model.shape) * (model != 0)
        model = model.astype(model_dtype)
    uvw = rng.uniform(-uv, uv, (n_time, n_baseline, 3))
    uvw[..., 2] *= w_scale
    return {
        "model": np.ascontiguousarray(model),
        "vis_data": np.zeros((n_time, n_baseline, n_chan, pol_map.size), vis_dtype),
        "uvw": uvw,
        "frequency_coord": 1e11 * (1 + 0.1 * np.arange(n_chan)),
        "frequency_map": np.zeros(n_chan, np.int64),
        "time_map": np.zeros(n_time, np.int64),
        "pol_map": pol_map,
        "l": l,
        "m": m,
    }


def _o_args(call, vis):
    return [vis if k == "vis_data" else call[k] for k in PARAMETERS]


def _o_run(call, threads=3, vis=None, **options):
    """(path, vis) of the extension's call, engine O forced unless options
    give another _engine, with the suite's isa (``ISA``, --kernels-isa)
    unless options give another (options: isa, _core, _engine; an option None
    is not passed, so that _engine=None runs the default engine)."""
    vis = call["vis_data"].copy() if vis is None else vis
    options = {"isa": ISA, "_engine": "O"} | options
    options = {k: v for k, v in options.items() if v is not None}
    args = _o_args(call, vis)
    return ext.dft_predict(*args, processing_function_threads=threads, **options), vis


#: The engine options of FW test 11: engine O forced, and the default engine
#: (the rule's: test 11 again on the default engine).
ENGINES = pytest.mark.parametrize("engine", ["O", None], ids=["forced_O", "default"])


def _decided(call, engine):
    """The engines that decide must name for a call under the option engine:
    "O" on every plane with samples where it is forced, else the NumPy rule's
    (_route)."""
    route = _route(call)
    return route if engine is None else tuple(e and engine for e in route)


def _ref_run(call, threads=3):
    vis = call["vis_data"].copy()
    reference_ext.dft_predict(*_o_args(call, vis), processing_function_threads=threads)
    return vis


# ---------------------------------------------------------------- invariance (FW test 11)
@ENGINES
@pytest.mark.parametrize("name", O_GRIDS)
def test_engine_o_is_bitwise_across_thread_counts(name, engine):
    """900 samples at threads 0, -1, 2, 3, 7 and 24 (items of 232, the last
    partial, at 1 thread, of 152 at 3, 136 at 7 and 40 at 24 threads: review
    r1, R1) give one thread's bits; decide names engine O (forced), or the
    rule's engine (by default: O on test 8's O grids)."""
    call = _o_call(name)
    options = {"_engine": engine} if engine else {}
    decision = ext.decide(*_o_args(call, call["vis_data"]), **options)
    assert decision == ("B", _decided(call, engine))
    path, expected = _o_run(call, threads=1, _engine=engine)
    assert path == "B"
    for threads in (0, -1, 2, 3, 7, 24):
        got = _o_run(call, threads=threads, _engine=engine)[1]
        assert got.tobytes() == expected.tobytes(), threads


@pytest.mark.skipif(ext.ISA != "avx2", reason="ISA is not 'avx2' in this session")
@ENGINES
@pytest.mark.parametrize("name", O_GRIDS)
def test_engine_o_gives_the_same_bits_with_either_instruction_set(name, engine):
    """In process: isa='generic' (with the core and with the full function)
    gives the bits of isa='best', the AVX2 routines."""
    call = _o_call(name)
    expected = _o_run(call, isa="best", _engine=engine)[1]
    for core in ("auto", "full"):
        got = _o_run(call, isa="generic", _core=core, _engine=engine)[1]
        assert got.tobytes() == expected.tobytes(), core


def _core_tests(call):
    """The core's test of every (lane group, tile) of a call of one model
    plane and one model time and channel: fl(max |w| of the group x the
    tile's max |nu|) <= 1/8, nu = -r2 / (1 + n) at each record's
    representatives as the packing forms it (NumPy's float64 operations are
    the same IEEE operations)."""
    plane = np.asarray(call["model"][0, 0])
    l, m = call["l"], call["m"]
    rows, columns, records = _records(_nonzero(plane, call["pol_map"]), l, m)
    largest = collections.defaultdict(float)
    for r, c in records:
        a, b = rows[r][0], columns[c][0]
        r2 = l[a] * l[a] + m[b] * m[b]
        nu = -r2 / (1.0 + np.sqrt(1.0 - r2))
        largest[r // TILE, c // TILE] = max(largest[r // TILE, c // TILE], abs(nu))
    scale = call["frequency_coord"] / C_LIGHT
    w = (call["uvw"][..., 2].reshape(-1)[:, None] * scale[None, :]).reshape(-1)
    lanes = np.zeros(-(-w.size // 8) * 8)
    lanes[: w.size] = np.abs(w)  # sample s: row s // n_chan, channel s % n_chan
    groups = lanes.reshape(-1, 8).max(axis=1)
    return {bool(g * nu <= 0.125) for g in groups for nu in largest.values()}


@ENGINES
def test_the_core_and_the_full_function_give_the_same_bits(engine):
    """_core='full' against the default 'auto', end to end, through the
    extension and through the entry that ``impl("dft", "dft_predict", "fast",
    _core=...)`` gives (FW test 11's _core arm in the parameter form):
    on a centred small field where every (group, tile) takes the core, and on
    a wide field of two tile rows (dense, one polarization) where some (group,
    tile) do not (|w (n - 1)| up to about 2 turns) and others do; by default,
    the rule gives both engine O."""
    small = _o_call("centred_64x64_dense", w_scale=0.1)
    wide = _o_call(
        (_sky(58, (1, 131, 7)), np.arange(1), *_lm(131, 7, 1e-3)), w_scale=0.002
    )
    assert _core_tests(small) == {True}
    assert _core_tests(wide) == {True, False}
    options = {"isa": ISA} | ({"_engine": engine} if engine else {})
    for call in (small, wide):
        assert _decided(call, engine) == ("O",)
        path, auto = _o_run(call, _engine=engine)
        assert path == "B"
        np.testing.assert_array_equal(
            _words(_o_run(call, _core="full", _engine=engine)[1]), _words(auto)
        )
        for core in ("auto", "full"):
            vis = call["vis_data"].copy()
            entry = impl("dft", "dft_predict", "fast", _core=core, **options)
            entry(*_o_args(call, vis), processing_function_threads=3)
            np.testing.assert_array_equal(_words(vis), _words(auto), err_msg=core)


def _o_split_call():
    """2 x 2 model planes of 40 x 48 centred pixels (O8 records), 2
    polarizations, 4 channels and 3 x 60 rows at random maps, with w = 0 rows
    among w != 0 ones, NaN outputs and skipped rows."""
    return _b_call(
        41,
        n_l=40,
        n_m=48,
        m_time=2,
        m_chan=2,
        n_time=3,
        n_baseline=60,
        n_chan=4,
        relation="none",
        nan_out=True,
        nan_rows=True,
        w_zero_rows=True,
    )


@ENGINES
def test_engine_o_is_bitwise_across_splits_of_the_rows_and_channels(engine):
    """A call split into 3 calls by rows, or into 3 by channels, writes the
    single call's bits (NaN outputs and skipped rows kept); each part takes
    path B with engine O (forced) or with the rule's engines, the call's (a
    plane's engine depends on the plane alone), as decide() says beforehand."""
    call = _o_split_call()
    initial = call["vis_data"]
    options = {"_engine": engine} if engine else {}
    path, expected = _o_run(call, vis=initial.copy(), _engine=engine)
    assert path == "B"
    assert np.isnan(expected[0, 1, 0, 0]) and np.isnan(expected[1, 2, -1, -1].imag)
    decision = ext.decide(*_o_args(call, initial), **options)
    assert decision == ("B", _decided(call, engine)) and "O" in decision[1]
    by_rows = initial.copy()
    for times, baselines in [
        (slice(0, 1), slice(None)),
        (slice(1, 3), slice(0, 23)),
        (slice(1, 3), slice(23, 60)),
    ]:
        part = dict(
            call,
            uvw=np.ascontiguousarray(call["uvw"][times, baselines]),
            time_map=call["time_map"][times],
        )
        vis = np.ascontiguousarray(initial[times, baselines])
        assert ext.decide(*_o_args(part, vis), **options) == (
            "B",
            _decided(part, engine),
        )
        assert _o_run(part, threads=2, vis=vis, _engine=engine)[0] == "B"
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
        assert ext.decide(*_o_args(part, vis), **options) == (
            "B",
            _decided(part, engine),
        )
        assert _o_run(part, threads=2, vis=vis, _engine=engine)[0] == "B"
        by_channels[:, :, channels] = vis
    assert by_channels.tobytes() == expected.tobytes()


@ENGINES
def test_engine_o_is_bitwise_across_sample_counts(engine):
    """Calls of 1, 7, 9, 255, 257 and 263 samples (one channel), from the
    first row and from the fourth (other lanes, groups and items), at 3 and
    24 threads (other item sizes: review r1, R1), give those samples' bits of
    one call of 270 at 3 threads."""
    call = _o_call("centred_64x64_dense", n_time=1, n_baseline=270, n_chan=1)
    assert _decided(call, engine) == ("O",)
    path, expected = _o_run(call, _engine=engine)
    assert path == "B"
    for start in (0, 3):
        for count in (1, 7, 9, 255, 257, 263):
            rows = slice(start, start + count)
            part = dict(
                call,
                uvw=np.ascontiguousarray(call["uvw"][:, rows]),
                vis_data=np.ascontiguousarray(call["vis_data"][:, rows]),
            )
            for threads in (3, 24):
                path, vis = _o_run(part, threads=threads, _engine=engine)
                assert path == "B"
                assert vis.tobytes() == expected[:, rows].tobytes(), (start, count)


@ENGINES
def test_concurrent_engine_o_calls_on_disjoint_rows_keep_each_others_samples(engine):
    """Two calls at once on one vis_data, each predicting the rows that the
    other skips (a NaN u): each writes only the samples that the reference
    writes (the slow call has 40 channels, about 5 times engine R's test
    call, engine O being about that much faster; by default, the rule gives
    the slow call engine O)."""
    slow = _b_call(32, n_l=128, n_m=128, n_time=1, n_baseline=2000, n_chan=40)
    quick = dict(
        slow,
        model=np.ascontiguousarray(slow["model"][..., 62:66, 62:66]),
        uvw=slow["uvw"].copy(),
        l=slow["l"][62:66].copy(),
        m=slow["m"][62:66].copy(),
    )
    slow["uvw"][0, 1000:, 0] = np.nan
    quick["uvw"][0, :1000, 0] = np.nan
    if engine is None:
        assert ext.decide(*_o_args(slow, slow["vis_data"]))[1] == ("O",)
    expected = {
        "slow": _o_run(slow, threads=1, _engine=engine)[1][0, :1000].tobytes(),
        "quick": _o_run(quick, threads=1, _engine=engine)[1][0, 1000:].tobytes(),
    }
    vis = np.full(slow["vis_data"].shape, 7.0 + 7.0j)
    started, paths = threading.Event(), {}

    def predict_slow():
        started.set()
        paths["slow"] = _o_run(slow, threads=1, vis=vis, _engine=engine)[0]

    worker = threading.Thread(target=predict_slow)
    worker.start()
    started.wait()
    time.sleep(0.01)
    paths["quick"] = _o_run(quick, threads=1, vis=vis, _engine=engine)[0]
    worker.join()
    assert paths == {"slow": "B", "quick": "B"}
    assert vis[0, :1000].tobytes() == expected["slow"]
    assert vis[0, 1000:].tobytes() == expected["quick"]


@ENGINES
@pytest.mark.parametrize(
    "name, model_dtype, vis_dtype",
    [
        ("centred_64x64_dense", np.float32, np.complex64),
        ("fill_70_complex_4pol_7x131", np.complex128, np.complex128),
    ],
)
def test_misaligned_arrays_give_engine_o_the_aligned_bits(
    name, model_dtype, vis_dtype, engine
):
    """The model, uvw, vis_data and every other array one byte off their
    alignment (offset-1 buffers) decide as the aligned call does and give its
    bits."""
    call = _o_call(name, model_dtype=model_dtype, vis_dtype=vis_dtype)
    options = {"_engine": engine} if engine else {}
    path, expected = _o_run(call, _engine=engine)
    assert path == "B"
    misaligned = {k: _misaligned(v) for k, v in call.items()}
    args = [misaligned[k] for k in PARAMETERS]
    assert ext.decide(*args, **options) == ("B", _decided(call, engine))
    assert ext.dft_predict(*args, processing_function_threads=3, **options) == "B"
    assert misaligned["vis_data"].tobytes() == expected.tobytes()


@ENGINES
@pytest.mark.parametrize("name", O_GRIDS)
def test_complex64_samples_are_the_complex128_sums_narrowed(name, engine):
    """A sample's double sums do not depend on the vis dtype: complex64
    vis_data gets the complex128 values, each part rounded to float32."""
    call = _o_call(name)
    wide = _o_run(call, _engine=engine)[1]
    narrow_call = dict(call, vis_data=np.zeros(call["vis_data"].shape, np.complex64))
    narrow = _o_run(narrow_call, _engine=engine)[1]
    np.testing.assert_array_equal(_words(narrow), _words(wide.astype(np.complex64)))


@ENGINES
def test_the_gil_is_released_during_an_engine_o_call(engine):
    """Another Python thread runs while an engine O call computes, with a
    switch interval longer than the call (by default, the rule's engine O)."""
    call = _b_call(33, n_l=128, n_m=128, n_time=4, n_baseline=500, n_chan=4)
    if engine is None:
        assert ext.decide(*_o_args(call, call["vis_data"]))[1] == ("O",)
    started, done, paths = threading.Event(), threading.Event(), []

    def predict():
        started.set()
        paths.append(_o_run(call, threads=1, _engine=engine)[0])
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


# ---------------------------------------------------------------- the oracle bounds (FW test 9)
needs_oracle = pytest.mark.skipif(
    not oracles.AVAILABLE, reason="long double is double precision here"
)
#: c_O of the bounds (1_O) and (1t_O) (16 in FW section 2.3): the smallest
#: integer >= 0 covering the largest value that any component of test 9's
#: cases needs, as path S's 8 was measured (M, lane l3b step 4, dev_s4_1:
#: at most -128.3 for (1_O) and (1t_O), the components within their L_O = 129
#: + n_tiles with that much to spare; NOTES_l3b.md). Again with (1t_O)
#: against V_sh and without its 2 pi T_w term (erratum E1; M, fix round 1,
#: dev_f1_1, over test 9's cases, LARGE_W and the B cases): at most -129.0
#: for (1_O) and -126.7 for (1t_O) (near_horizon).
C_O = 0
#: The most oracle terms of one check (FW section 7): the non-zero pixels of
#: every used sample's plane and polarization, both oracles together.
ORACLE_TERMS = 10**6
#: Engine O's products and quotients per sample, each of which rounds by up
#: to 2^-1075 absolute where its result is subnormal (the underflow allowance
#: U = their number x 2^-1074): per record, w nu, e(w nu) (the full function's
#: 25 products, counted 32) and the quad products (2 per O4, 4 per O8 record);
#: per record and component, its slots' quotients W = M / n (4 or 8), their
#: folded weights' products with the quad products (4 or 8) and the 4 products
#: with e(w nu); per table entry (rows_t + cols_t per tile, twice where it has
#: O8 records), S's reduced turns (8) and the full function (32).
O4_PRODUCTS, O4_COMPONENT_PRODUCTS = 35, 12
O8_PRODUCTS, O8_COMPONENT_PRODUCTS = 37, 20
TABLE_PRODUCTS = 40
#: No component fails a bound.
ACCURATE_O = {"bound1_O": 0, "bound1t_O": 0, "bound2_O": 0, "complex64": 0}


def _oracle_call(call):
    """The oracle's arguments: the call's, without vis_data."""
    return {k: call[k] for k in PARAMETERS if k != "vis_data"}


def _oracle_terms(call):
    """The terms of both oracles of a call: per used sample and polarization,
    the non-zero pixels of its model plane and polarization."""
    model = np.asarray(call["model"])
    used = np.isfinite(call["uvw"]).all(axis=2).sum(axis=1)
    terms = 0
    for rows, a_time in zip(used.tolist(), call["time_map"].tolist(), strict=True):
        for a_chan in call["frequency_map"].tolist():
            for pol in call["pol_map"].tolist():
                terms += rows * int(np.count_nonzero(model[a_time, a_chan, pol]))
    return 2 * terms


def _o_plane_terms(call):
    """(m_time, m_chan, 2): per model plane, engine O's chain length L_O =
    129 + n_tiles (FW section 3.3.6) and its products and quotients per
    sample (above), from the NumPy classifier (_orbits) and N_c of the
    analysis."""
    model = np.asarray(call["model"])
    pol_map, l, m = call["pol_map"], call["l"], call["m"]
    terms = np.zeros(model.shape[:2] + (2,))
    for index in np.ndindex(model.shape[:2]):
        plane = np.ascontiguousarray(model[index])
        n4, n8, tiles = _orbits(_nonzero(plane, pol_map), l, m)
        layout = ext._analyse(plane, pol_map, m)
        n_c = len(layout["components"]) if layout is not None else 0
        tables = sum((1 + has_o8) * (r + c) for r, c, has_o8 in tiles.values())
        products = n4 * (O4_PRODUCTS + O4_COMPONENT_PRODUCTS * n_c)
        products += n8 * (O8_PRODUCTS + O8_COMPONENT_PRODUCTS * n_c)
        terms[index] = 129 + len(tiles), products + TABLE_PRODUCTS * tables
    return terms


def _per_sample(call, per_plane, shape):
    """A (m_time, m_chan) array of per-plane values at every sample."""
    index = (
        call["time_map"][:, None, None, None],
        call["frequency_map"][None, None, :, None],
    )
    return np.broadcast_to(per_plane[index], shape)


def _violations_o(
    call,
    v,
    v_ref,
    v_ref128=None,
    keep=True,
    c_o=C_O,
    shift=None,
    needs=None,
    details=None,
    original=None,
):
    """Where engine O's per-sample bounds fail (FW section 2.3, as corrected by
    its erratum E1 of 2026-11-28: review r1 X1 and X2), per polarization and
    real component:

    (1_O) |V - V_or| <= (L_O + 2 pi (6 + kappa) T_w + c_O + kappa) eps
        sum|M/n| + U + 1/2 ulp_out against the long-double oracle V_or: no 2 pi
        T term (u l and v m are reduced exactly), the w phase's error that of
        n - 1 (shared with the reference, kappa near the horizon) and of the
        product w (n - 1);
    (1t_O) |V - V_sh| <= (L_O + c_O) eps sum|W| + U + 1/2 ulp_out against V_sh,
        the exact sum with every rounding that engine O shares with the
        reference, bit for bit: its weights W = fl(M / n), n - 1 = fl(n - 1)
        and the product t = fl(w (n - 1)) (``oracles.predict(kernel_weights=
        True, kernel_n_minus_one=True, kernel_w_product=True)``), so that an
        inexact u, v or w phase, a wrong orbit or slot fails it at any phase
        (the bound first stated against the long-double w (n - 1) allowed 2 pi
        T_w more for the rounding of fl(w (n - 1)), which V_sh reproduces);
    (2'_O) (key ``"bound2_O"``) |V - V_sh| <= |V_ref - V_sh| + (16 + kappa) eps
        sum|M/n| + U + 1 ulp_out: engine O's own error at most the reference's,
        up to the weights' (the (2_O) first stated, against V_or, has no term
        for the roundings that both share, which grow with T_w, and fails on
        correct output where the reference's own error cancels part of them:
        ``original`` counts it);
    (c64) complex64 outputs: |V - V_ref| <= 1 ulp32 + (1_O) + |V_ref,128 -
        V_or| where the reference's complex64 result is finite.

    L_O = 129 + n_tiles bounds engine O's longest chain (records per row,
    rows per tile, tiles); T_w is the sample's largest |w (n - 1)| over its
    plane's non-zero pixels (``return_w_turns``); kappa and ulp_out as in
    test_dft_fast's ``_plane_terms`` and ``_ulp``; U = engine O's products and
    quotients per sample (``_o_plane_terms``) x 2^-1074. Only the predicted
    samples count (``keep``); a NaN or infinite output there fails (1_O),
    (1t_O) and (2'_O), and (c64) where the reference's output is finite.
    ``shift`` is added to V_sh (a perturbed oracle, test 10). ``needs``
    collects, per bound, the largest c_O that a component needs and the
    largest error over its budget; ``details`` receives (1t_O)'s failures and
    allowances (budget + 1/2 ulp_out) and (2'_O)'s allowances (|V_ref - V_sh|
    + budget + 1 ulp_out) per real part, over the used samples; ``original``
    receives the number of components that (2_O) as first stated fails.
    Returns ``{criterion: number of failing components}``.
    """
    arguments = _oracle_call(call)
    assert _oracle_terms(call) <= ORACLE_TERMS
    exact, norm, _, t_w = oracles.predict(**arguments, return_w_turns=True)
    shared, norm_kernel = oracles.predict(
        **arguments, kernel_weights=True, kernel_n_minus_one=True, kernel_w_product=True
    )[:2]
    if shift is not None:
        shared = shared + shift
    used = np.isfinite(norm) & keep
    kappa = _per_sample(call, _plane_terms(call)[..., 1], norm.shape)[used]
    o_terms = _o_plane_terms(call)
    chain = _per_sample(call, o_terms[..., 0], norm.shape)[used]
    underflow = _per_sample(call, o_terms[..., 1], norm.shape)[used] * 2.0**-1074
    t_w = t_w[used]
    scale, scale_kernel = EPS * norm[used], EPS * norm_kernel[used]
    other1 = chain + 2 * np.pi * (6 + kappa) * t_w + kappa
    other1t = chain
    budgets = (
        (other1 + c_o) * scale + underflow,
        (other1t + c_o) * scale_kernel + underflow,
        (16 + kappa) * scale + underflow,
    )
    budget1, budget1t, budget2 = (b.astype(oracles.LONG) for b in budgets)
    failed = dict.fromkeys(ACCURATE_O, 0)
    if details is not None:
        details.update(fail1t=[], allowance1t=[], allowance2=[], used=used)
    if original is not None:
        original.setdefault("bound2_O", 0)
    for part in (np.real, np.imag):
        x_or, x_sh = part(exact[used]), part(shared[used])
        x = part(v[used]).astype(oracles.LONG)
        x_ref = part(v_ref[used]).astype(oracles.LONG)
        dtype = v.real.dtype
        ulp1 = _ulp(np.maximum(np.abs(x_or), np.abs(x)), dtype)
        ulp1t = _ulp(np.maximum(np.abs(x_sh), np.abs(x)), dtype)
        ulp2 = _ulp(
            np.maximum(np.maximum(np.abs(x_sh), np.abs(x)), np.abs(x_ref)), dtype
        )
        # Each bound counts the components it cannot confirm (not error <=
        # budget), so that a NaN, which compares false, fails it.
        error, error_sh = np.abs(x - x_or), np.abs(x - x_sh)
        fail1t = ~(error_sh <= budget1t + ulp1t / 2)
        allowance2 = np.abs(x_ref - x_sh) + budget2 + ulp2
        failed["bound1_O"] += int(np.sum(~(error <= budget1 + ulp1 / 2)))
        failed["bound1t_O"] += int(np.sum(fail1t))
        failed["bound2_O"] += int(np.sum(~(error_sh <= allowance2)))
        if original is not None:
            ulp2_or = _ulp(
                np.maximum(np.maximum(np.abs(x_or), np.abs(x)), np.abs(x_ref)), dtype
            )
            first = np.abs(x_ref - x_or) + budget2 + ulp2_or
            original["bound2_O"] += int(np.sum(~(error <= first)))
        if v.dtype == np.complex64:
            ref128 = np.abs(part(v_ref128[used]).astype(oracles.LONG) - x_or)
            ulp32 = _ulp(np.maximum(np.abs(x), np.abs(x_ref)), np.float32)
            with np.errstate(invalid="ignore"):  # inf - inf where both are
                close = np.abs(x - x_ref) <= ulp32 + budget1 + ulp1 / 2 + ref128
            failed["complex64"] += int(np.sum(~close & np.isfinite(x_ref)))
        if details is not None:
            details["fail1t"].append(fail1t)
            details["allowance1t"].append(budget1t + ulp1t / 2)
            details["allowance2"].append(allowance2)
        if needs is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                for key, err, ulp, other, s, budget in (
                    ("bound1_O", error, ulp1, other1, scale, budget1 + ulp1 / 2),
                    (
                        "bound1t_O",
                        error_sh,
                        ulp1t,
                        other1t,
                        scale_kernel,
                        budget1t + ulp1t / 2,
                    ),
                ):
                    need = (err - underflow - ulp / 2) / s - other
                    need = need[np.isfinite(need) & (s > 0)]
                    ratio = float(np.max(err / budget, initial=0.0))
                    best = needs.get(key, (-np.inf, 0.0))
                    needs[key] = (
                        max(best[0], float(np.max(need, initial=-np.inf))),
                        max(best[1], ratio),
                    )
                ratio2 = float(np.max(error_sh / allowance2, initial=0.0))
                needs["bound2_O"] = max(needs.get("bound2_O", 0.0), ratio2)
    return failed


def _strip_call(m_cells, values):
    """A 1 x n strip of real values at m = m_cells x 1e-12 and l = 0, one
    sample at u = v = 0 and w = 1e-6 turns (f = c; n = 1 and e(w (n - 1)) = 1
    in float64), complex64 vis_data."""
    return {
        "model": np.array(values).reshape(1, 1, 1, 1, len(values)),
        "vis_data": np.zeros((1, 1, 1, 1), np.complex64),
        "uvw": np.array([[[0.0, 0.0, 1e-6]]]),
        "frequency_coord": np.array([C_LIGHT]),
        "frequency_map": np.zeros(1, np.int64),
        "time_map": np.zeros(1, np.int64),
        "pol_map": np.zeros(1, np.int64),
        "l": np.array([0.0]),
        "m": np.array(m_cells) * 1e-12,
    }


def _wide_centred(uv=10.0):
    """|l|, |m| up to 0.3 (21 x 21 cells of 0.03, Stokes I): |w (n - 1)| up to
    about 380 turns (uv = 10 m; ``uv``), so that no lane group takes the core
    (the wide field of FW test 9, again at uv = 10 m since erratum E1: at 0.1
    m from lane l3b step 4 to the fix round, while (2_O) failed there)."""
    plane = _stokes_i(61, 21, 21)[0, 0]
    case = (plane, np.arange(2), *_lm(21, 21, 0.03))
    return _o_call(case, n_time=1, n_baseline=120, uv=uv)


def _full_stokes():
    """XX = I + Q, XY = U + iV, YX = U - iV, YY = I - Q (complex128, 24 x 24):
    N_c = 4, XY's parts serving YX (its imaginary part negated)."""
    rng = np.random.default_rng(62)
    i, q, u, v = (rng.uniform(-1e-3, 1e-3, (24, 24)) for _ in range(4))
    i = np.abs(i)
    plane = np.stack([i + q + 0j, u + 1j * v, u - 1j * v, i - q + 0j])
    return _o_call((plane, np.arange(4), *_lm(24, 24)), n_time=1, n_baseline=60)


def _uv_zero():
    """u = v = 0 in every row, w != 0: e(0) = (1, 0) in every table."""
    call = _o_call("centred_48x64_other_cells", n_time=1, n_baseline=40)
    call["uvw"][..., :2] = 0.0
    return call


def _near_horizon():
    """n down to 4.5e-6 at the corners (kappa about 5e10, path S's case),
    Stokes I, w up to about 3 turns."""
    plane = _stokes_i(64, 6, 6)[0, 0]
    l = np.array([-0.6, -0.36, -0.12, 0.12, 0.36, 0.6])
    edge = 0.8 - 1.25e-11
    m = np.array([-edge, -0.48, -0.16, 0.16, 0.48, edge])
    return _o_call((plane, np.arange(2), l, m), n_time=1, n_baseline=200, uv=0.01)


def _two_pols(model_dtype, vis_dtype):
    case = (_sky(66, (2, 32, 32)), np.arange(2), *_lm(32, 32))
    return _o_call(
        case, n_time=1, n_baseline=60, model_dtype=model_dtype, vis_dtype=vis_dtype
    )


#: The float32 overflow edge: 1 x n strips whose sums are near T = 2^128 -
#: 2^103, where float32 rounds to inf (path S's strips; engine O forced, the
#: rule giving a strip engine R). Without mirror pairs engine O sums the
#: columns in their order, as the reference: both T - 2^75, the largest
#: float32, the exact sum being T + 2^75; with pairs it adds each pair's sum
#: of 5 2^72 + 5 2^72 to T - 3 2^75 and gets T - 2^75 (the largest float32),
#: where the reference, adding the four in turn, gets T + 2^75 (inf), the
#: exact sum being T - 2^74.
F32_EDGE = {
    "f32_edge_unpaired": (
        [-1, 2, 3, 4, 5, 6, 7, 8, 9],
        [2.0**128 - 2.0**103 - 2.0**75] + [2.0**73] * 8,
        float(np.finfo(np.float32).max),
    ),
    "f32_edge_paired": (
        [-3, -2, -1, 1, 2],
        [2.0**128 - 2.0**103 - 3 * 2.0**75] + [5 * 2.0**72] * 4,
        np.inf,
    ),
}
#: Test 9's cases: name -> (call, the _engine option: None for the default,
#: which must give every plane engine O, or "O" where the rule gives R).
BOUND_CASES = {
    **{
        name: lambda name=name, rows=rows: (
            _o_call(name, n_time=1, n_baseline=rows),
            None,
        )
        for name, rows in (
            ("centred_64x64_dense", 40),
            ("centred_48x64_other_cells", 40),
            ("centred_zero_annulus", 40),
            ("l_off_centre_stokes_i", 20),
        )
    },
    "wide_centred": lambda: (_wide_centred(), None),
    "full_stokes": lambda: (_full_stokes(), None),
    "complex_4pol": lambda: (
        _o_call(
            (_sky(63, (4, 48, 48), True), np.arange(4), *_lm(48, 48)),
            n_time=1,
            n_baseline=16,
        ),
        None,
    ),
    "uv_zero": lambda: (_uv_zero(), None),
    "near_horizon": lambda: (_near_horizon(), None),
    "subnormal_model": lambda: (
        _o_call(
            (_stokes_i(65)[0, 0] * 1e-310, np.arange(2), *_lm(24, 24)),
            n_time=1,
            n_baseline=100,
        ),
        None,
    ),
    **{
        name: lambda cells=cells, values=values: (_strip_call(cells, values), "O")
        for name, (cells, values, _) in F32_EDGE.items()
    },
    **{
        f"dtype_{np.dtype(model).name}_{np.dtype(vis).name}": lambda model=model, vis=vis: (
            _two_pols(model, vis),
            None,
        )
        for model in (np.float32, np.float64, np.complex64, np.complex128)
        for vis in (np.complex64, np.complex128)
    },
    "sparse_5_percent_forced": lambda: (
        _o_call("sparse_5_percent", n_time=1, n_baseline=200),
        "O",
    ),
    "both_axes_off_centre_forced": lambda: (
        _o_call("both_axes_off_centre", n_time=1, n_baseline=40),
        "O",
    ),
}


def _bound_run(name):
    """(call, V_O, V_ref, V_ref,128 or None) of a test 9 case, after checking
    the engines that decide names (all O by default, R where forced)."""
    call, engine = BOUND_CASES[name]()
    route = set(ext.decide(*_o_args(call, call["vis_data"]))[1]) - {None}
    assert route == ({"O"} if engine is None else {"R"})
    path, v = _o_run(call, _engine=engine)
    assert path == "B"
    v_ref = _ref_run(call)
    v_ref128 = None
    if v.dtype == np.complex64:
        wide = dict(call, vis_data=np.zeros(call["vis_data"].shape, np.complex128))
        v_ref128 = _ref_run(wide)
    return call, v, v_ref, v_ref128


@needs_oracle
@pytest.mark.parametrize("name", BOUND_CASES)
def test_engine_o_is_within_the_oracle_bounds(name):
    """FW test 9: (1_O), (1t_O), (2'_O) and (c64) hold on every component (the
    oracle terms within ORACLE_TERMS). The wide field (|w (n - 1)| up to about
    380 turns) runs the full function in every lane group; the strips give
    the expected float32 values."""
    call, v, v_ref, v_ref128 = _bound_run(name)
    if name == "wide_centred":
        assert _core_tests(call) == {False}
    if name in F32_EDGE:
        largest = float(np.finfo(np.float32).max)
        assert v.item().real == largest and v_ref.item().real == F32_EDGE[name][2]
    if name in ("full_stokes", "complex_4pol"):
        layout = ext._analyse(call["model"][0, 0], call["pol_map"], call["m"])
        assert len(layout["components"]) == {"full_stokes": 4, "complex_4pol": 8}[name]
    assert _violations_o(call, v, v_ref, v_ref128) == ACCURATE_O


#: The cases of large |w (n - 1)| of erratum E1 (FW section 2.3): test 9's
#: wide centred field (T_w up to about 380 turns) and B_CASES' wide field of
#: T_w up to about 1e6 turns; name -> the call (engine O by the rule).
LARGE_W = {
    "wide_centred": _wide_centred,
    "wide_field_large_w": B_CASES["wide_field_large_w"],
}


def _large_w_run(name):
    """(call, V_O, V_ref) of a LARGE_W case, engine O by the rule (its full
    function in every lane group)."""
    call = LARGE_W[name]()
    assert ext.decide(*_o_args(call, call["vis_data"])) == ("B", ("O",))
    assert _core_tests(call) == {False}
    path, v = _o_run(call, _engine=None)
    assert path == "B"
    return call, v, _ref_run(call)


@needs_oracle
@pytest.mark.parametrize("name", LARGE_W)
def test_the_first_2_o_fails_on_correct_output_where_2_o_prime_holds(name):
    """FW section 2.3, erratum E1 (review r1 X1): engine O and the reference
    share the roundings of W = fl(M / n), n - 1 and fl(w (n - 1)) (up to about
    2 pi (5.75 + kappa / 2) T_w eps sum|M/n|), and where the reference's own
    roundings of u l, v m and their sum cancel part of them it is closer to
    the long-double oracle than (2_O) as first stated allows: (2_O) against
    V_or fails on these correct results, while (2'_O) against V_sh, (1_O) and
    (1t_O) hold on every component."""
    call, v, v_ref = _large_w_run(name)
    original = {}
    assert _violations_o(call, v, v_ref, original=original) == ACCURATE_O
    assert original["bound2_O"] > 0


@needs_oracle
@pytest.mark.parametrize("name", LARGE_W)
def test_an_error_beyond_the_reference_s_own_fails_2_o_prime(name):
    """Erratum E1's negative control of (2'_O): engine O's result moved, at
    one component, away from V_sh by twice that component's (2'_O) allowance
    (|V_ref - V_sh| + (16 + kappa) eps sum|M/n| + U + 1 ulp_out) fails (2'_O)
    there and nowhere else. On the wide centred field, at the component of
    the least allowance, (1_O) and (1t_O) pass it (they allow more there:
    (2'_O) is the tightest); on the wide field of T_w up to 1e6 turns, at
    the component of the largest |w|, (1_O) passes it too (its 2 pi (6 +
    kappa) T_w term is far larger), (1t_O) fails it."""
    call, v, v_ref = _large_w_run(name)
    details = {}
    assert _violations_o(call, v, v_ref, details=details) == ACCURATE_O
    used = details["used"]
    allowances = np.stack(details["allowance2"])  # (part, used component)
    if name == "wide_centred":
        part, k = np.unravel_index(np.argmin(allowances), allowances.shape)
        expected = {"bound2_O": 1}
    else:
        w = np.abs(call["uvw"][..., 2])[:, :, None] * call["frequency_coord"]
        part, k = 0, int(np.argmax(np.broadcast_to(w[..., None], used.shape)[used]))
        expected = {"bound2_O": 1, "bound1t_O": 1}
    shared = oracles.predict(
        **_oracle_call(call),
        kernel_weights=True,
        kernel_n_minus_one=True,
        kernel_w_product=True,
    )[0]
    index = tuple(np.argwhere(used)[k])
    x, x_sh = ((z.real, z.imag)[part] for z in (v[index], shared[index]))
    step = 2 * float(allowances[part, k]) * (1.0 if x >= x_sh else -1.0)
    moved = v.copy()
    moved[index] += step if part == 0 else 1j * step
    assert _violations_o(call, moved, v_ref) == ACCURATE_O | expected


# ---------------------------------------------------------------- negative controls (FW test 10)
def _control_call(uv=3e4, w_scale=1.0, n_baseline=100):
    """One real polarization of 24 x 24 centred pixels (O8 records), 100 rows,
    one channel; |u|, |v| and |w| up to about 1e7 turns (T about 7000 turns,
    T_w about 1.3 at the largest |w|)."""
    case = (_sky(70, (1, 24, 24)), np.arange(1), *_lm(24, 24))
    return _o_call(
        case, n_time=1, n_baseline=n_baseline, n_chan=1, uv=uv, w_scale=w_scale
    )


def _o8_slots(call):
    """The slots' pixels (i, j) of one O8 record of the call's one plane (FW
    section 3.3.1): its quad's W1 .. W4, then its partner quad's, every slot
    present; the record of the largest r2."""
    plane = np.asarray(call["model"][0, 0])
    l, m = call["l"], call["m"]
    rows, columns, records = _records(_nonzero(plane, call["pol_map"]), l, m)

    def size(x, i):
        return int(np.abs(x[[i]]).view(np.uint64)[0])

    def slots(row_class, column_class):
        (a, a2), (b, b2) = row_class, column_class
        return [(a, b), (a, b2), (a2, b), (a2, b2)]

    found = []
    for (r, c), kind in records.items():
        if kind != 8:
            continue
        (a, _), (b, _) = rows[r], columns[c]
        r_star = [k for k, (x, _) in enumerate(rows) if size(l, x) == size(m, b)]
        c_star = [k for k, (y, _) in enumerate(columns) if size(m, y) == size(l, a)]
        quads = slots(rows[r], columns[c]) + slots(rows[r_star[0]], columns[c_star[0]])
        if all(i >= 0 and j >= 0 for i, j in quads):
            found.append((l[a] * l[a] + m[b] * m[b], quads))
    return max(found)[1]


def _delta_oracle(call, deltas):
    """V_sh's sum (test 9's shared-rounding oracle) of a model with only the
    given pixel values {(i, j): value} (the change of a linear sum)."""
    model = np.zeros_like(call["model"])
    for (i, j), value in deltas.items():
        model[0, 0, 0, i, j] = value
    arguments = _oracle_call(dict(call, model=model))
    return oracles.predict(
        **arguments, kernel_weights=True, kernel_n_minus_one=True, kernel_w_product=True
    )[0]


def _assert_fails_where_moved(moved, details, factor=2.0):
    """(1t_O) fails at every component that the change ``moved`` (of the
    oracle, at the used samples) takes more than ``factor`` allowances away,
    and there is at least one."""
    used = details["used"]
    count = 0
    for part, fail, allowance in zip(
        (np.real, np.imag), details["fail1t"], details["allowance1t"], strict=True
    ):
        far = np.abs(part(moved[used])) > factor * allowance
        assert np.all(fail[far])
        count += int(far.sum())
    assert count > 0
    return count


@needs_oracle
def test_a_perturbed_slot_weight_fails_the_kernel_bound():
    """FW test 10 (a): engine O on the model with one non-representative pixel
    of an O8 orbit (the partner quad's W4) changed by 64 sample budgets of
    (1t_O), against the unperturbed oracle, fails (1t_O) wherever the change
    shows (more than two allowances)."""
    call = _control_call()
    path, v = _o_run(call, _engine=None)
    assert path == "B" and ext.decide(*_o_args(call, v))[1] == ("O",)
    details = {}
    assert _violations_o(call, v, _ref_run(call), details=details) == ACCURATE_O
    i, j = _o8_slots(call)[7]
    n = np.sqrt(1.0 - (call["l"][i] ** 2 + call["m"][j] ** 2))
    delta = 64 * float(np.max(details["allowance1t"])) * n
    perturbed = dict(call, model=call["model"].copy())
    perturbed["model"][0, 0, 0, i, j] += delta
    path, v_bad = _o_run(perturbed, _engine=None)
    assert path == "B" and ext.decide(*_o_args(perturbed, v_bad))[1] == ("O",)
    moved = _delta_oracle(call, {(i, j): delta})
    found = {}
    failed = _violations_o(call, v_bad, v_bad, details=found)
    assert failed["bound1t_O"] > 0
    _assert_fails_where_moved(moved, found)


@needs_oracle
def test_swapped_slots_fail_the_kernel_bound():
    """FW test 10 (a): engine O on the model with the W2 and W3 pixels of one
    O8 record's quad swapped, against the unswapped oracle, fails (1t_O)
    wherever the swap shows (u a - v b not an integer: u v != 0 here), and
    passes at the samples of u = v = 0, where the swap is invisible."""
    call = _control_call()
    call["uvw"][0, :4, :2] = 0.0  # 4 rows at u = v = 0
    slots = _o8_slots(call)
    (i2, j2), (i3, j3) = slots[1], slots[2]
    w2, w3 = call["model"][0, 0, 0, i2, j2], call["model"][0, 0, 0, i3, j3]
    swapped = dict(call, model=call["model"].copy())
    swapped["model"][0, 0, 0, i2, j2], swapped["model"][0, 0, 0, i3, j3] = w3, w2
    path, v_bad = _o_run(swapped, _engine=None)
    assert path == "B" and ext.decide(*_o_args(swapped, v_bad))[1] == ("O",)
    moved = _delta_oracle(call, {(i2, j2): w3 - w2, (i3, j3): w2 - w3})
    details = {}
    _violations_o(call, v_bad, v_bad, details=details)
    _assert_fails_where_moved(moved, details)
    zero = np.zeros(call["vis_data"].shape, bool)
    zero[0, :4] = True
    for fail in details["fail1t"]:
        assert not fail[zero[details["used"]]].any()
    assert (np.asarray(details["fail1t"])[:, ~zero[details["used"]]]).any()


def _phase_shift(call, pixels, moved_turns):
    """The change of V_sh (the shared-rounding oracle of test 9) when the w
    phase t = fl(w nu) of the given pixels of the call's one model plane moves
    by moved_turns(t) turns (t in long double, nu the reference's n - 1, formed
    as direction_n forms it): per polarization, the sum over the pixels of W
    (e(phase + moved) - e(phase)), in long double at V_sh's phases."""
    long = oracles.LONG
    scale = call["frequency_coord"] / C_LIGHT
    uvw = call["uvw"][:, :, None, :] * scale[None, None, :, None]
    u, v, w = (uvw[..., k] for k in range(3))
    shift = np.zeros(call["vis_data"].shape, np.clongdouble)
    for i, j in pixels:
        l, m = call["l"][i], call["m"][j]
        r2 = l * l + m * m
        n = np.sqrt(1.0 - r2)
        t = w * (-r2 / (1.0 + n))  # fl(w nu), engine O's and the reference's
        phase = oracles.reduced_turns(u, l) + oracles.reduced_turns(v, m)
        phase = phase + (t - np.rint(t)).astype(long)
        moved = phase + moved_turns(t.astype(long))
        change = np.exp(1j * oracles.TWO_PI * moved) - np.exp(
            1j * oracles.TWO_PI * phase
        )
        for p, pol in enumerate(call["pol_map"].tolist()):
            shift[..., p] += long(call["model"][0, 0, pol, i, j] / n) * change
    return shift


def _nu_shift(call, pixels):
    """The change of V_sh when n - 1 at the given pixels is nu (1 + 2^-30):
    their w phase t moved by t 2^-30 (_phase_shift)."""
    return _phase_shift(call, pixels, lambda t: t * oracles.LONG(2.0**-30))


@needs_oracle
def test_an_oracle_with_a_moved_n_minus_one_fails_the_kernel_bound():
    """FW test 10 (b): engine O's correct result against an oracle whose n - 1
    at one O8 record's 8 pixels is nu (1 + 2^-30) fails (1t_O) wherever that
    moves the oracle by more than two allowances; |w| makes the move at least
    64 allowances at some samples."""
    call = _control_call()
    path, v = _o_run(call, _engine=None)
    assert path == "B"
    shift = _nu_shift(call, _o8_slots(call))
    details = {}
    _violations_o(call, v, v, shift=shift, details=details)
    assert _assert_fails_where_moved(shift, details, factor=64.0) > 0
    _assert_fails_where_moved(shift, details)


def _first_kernel_bound_failures(call, v, shift):
    """The components of V that (1t_O) as first stated fails (FW section 2.3
    before erratum E1): against V_kw, the exact sum of engine O's W and n - 1
    with the long-double w (n - 1) (``kernel_n_minus_one`` without
    ``kernel_w_product``), with 2 pi T_w eps sum|W| for the rounding of fl(w
    (n - 1)); ``shift`` is added to V_kw."""
    kernel, norm, _, t_w = oracles.predict(
        **_oracle_call(call),
        kernel_weights=True,
        kernel_n_minus_one=True,
        return_w_turns=True,
    )
    kernel = kernel + shift
    used = np.isfinite(norm)
    o_terms = _o_plane_terms(call)
    chain = _per_sample(call, o_terms[..., 0], norm.shape)[used]
    underflow = _per_sample(call, o_terms[..., 1], norm.shape)[used] * 2.0**-1074
    budget = (chain + 2 * np.pi * t_w[used] + C_O) * EPS * norm[used] + underflow
    failed = 0
    for part in (np.real, np.imag):
        x = part(v[used]).astype(oracles.LONG)
        x_kw = part(kernel[used])
        ulp = _ulp(np.maximum(np.abs(x_kw), np.abs(x)), v.real.dtype)
        failed += int(
            np.sum(~(np.abs(x - x_kw) <= budget.astype(oracles.LONG) + ulp / 2))
        )
    return failed


@needs_oracle
def test_an_error_of_the_w_phase_that_the_first_slack_hid_fails_the_kernel_bound():
    """Review r1 X2 (FW section 2.3, erratum E1): engine O's correct result on
    the wide centred field at uv = 3 km (|w (n - 1)| up to about 1e5 turns)
    against V_sh with the w phase t = fl(w nu) of one pixel (that of the
    largest |W nu|) moved to t (1 + eps), one relative rounding of engine O's
    e(w nu), fails (1t_O) wherever that moves V_sh by more than two
    allowances (at the larger |w|), while (1t_O) as first stated, against
    V_kw with its 2 pi T_w eps sum|W| for the rounding of fl(w nu), passes
    every component, also with the move: that slack hid an error of engine
    O's own w phase."""
    call = _wide_centred(uv=3e3)
    assert ext.decide(*_o_args(call, call["vis_data"])) == ("B", ("O",))
    path, v = _o_run(call, _engine=None)
    assert path == "B"
    l, m = call["l"], call["m"]
    r2 = l[:, None] * l[:, None] + m[None, :] * m[None, :]
    n = np.sqrt(1.0 - r2)
    plane = call["model"][0, 0, 0]
    pixel = np.unravel_index(np.argmax(np.abs(plane / n * (r2 / (1.0 + n)))), n.shape)
    shift = _phase_shift(call, [pixel], lambda t: t * oracles.LONG(EPS))
    assert _first_kernel_bound_failures(call, v, 0) == 0
    assert _first_kernel_bound_failures(call, v, shift) == 0
    assert _violations_o(call, v, _ref_run(call)) == ACCURATE_O
    details = {}
    failed = _violations_o(call, v, v, shift=shift, details=details)
    assert failed["bound1t_O"] > 0
    _assert_fails_where_moved(shift, details)


@needs_oracle
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, "largest"])
@pytest.mark.parametrize("imaginary", [False, True])
def test_a_non_finite_or_largest_result_fails_every_bound(dtype, bad, imaginary):
    """FW test 10 (c): a NaN, infinite or largest-float part of one predicted
    sample of engine O fails (1_O), (1t_O), (2_O) and, for complex64, (c64)."""
    call = _control_call(uv=1.5e3, n_baseline=12)
    call["vis_data"] = call["vis_data"].astype(dtype)
    path, v = _o_run(call, _engine=None)
    v_ref = _ref_run(call)
    wide = dict(call, vis_data=np.zeros(call["vis_data"].shape, np.complex128))
    v_ref128 = _ref_run(wide) if dtype == np.complex64 else None
    assert path == "B" and _violations_o(call, v, v_ref, v_ref128) == ACCURATE_O
    value = np.finfo(dtype).max if bad == "largest" else bad
    (v.imag if imaginary else v.real)[0, 0, 0, 0] = value
    failed = {"bound1_O": 1, "bound1t_O": 1, "bound2_O": 1}
    failed |= {"complex64": 1} if dtype == np.complex64 else {}
    assert _violations_o(call, v, v_ref, v_ref128) == ACCURATE_O | failed


@needs_oracle
def test_the_bounds_detect_an_error_of_the_chain_length_at_the_largest_w():
    """FW test 10 (d), as path S's perturbed test: at the sample of the largest
    |w| (T_w about 1.3 turns; u and v 20 times w, up to about 2e8 turns, T
    about 7e4 turns there), an error of (L_O + 16) eps sum|W| beyond engine O's
    own fails (1t_O), which (1_O) and (2'_O) cannot see there ((1_O)'s budget
    has 2 pi (6 + kappa) T_w, and the reference's own error is larger)."""
    call = _control_call(uv=6e5, w_scale=0.05)
    path, v = _o_run(call, _engine=None)
    v_ref = _ref_run(call)
    assert path == "B" and _violations_o(call, v, v_ref) == ACCURATE_O
    kernel, norm = oracles.predict(
        **_oracle_call(call),
        kernel_weights=True,
        kernel_n_minus_one=True,
        kernel_w_product=True,
    )[:2]
    w = np.abs(call["uvw"][..., 2])[:, :, None] * call["frequency_coord"] / C_LIGHT
    k = (*np.unravel_index(np.argmax(w), w.shape), 0)
    chain = _o_plane_terms(call)[0, 0, 0]
    sign = 1.0 if v[k].real >= kernel[k].real else -1.0
    perturbed = v.copy()
    perturbed[k] += sign * (chain + 16) * EPS * norm[k]
    assert _violations_o(call, perturbed, v_ref) == ACCURATE_O | {"bound1t_O": 1}


# ---------------------------------------------------------------- path B's cases on the default engine
def _triangle_violations(call, v, v_r, keep=True, c_o=C_O, chunk=64):
    """Where |V - V_R| exceeds (1_O) plus engine R's bound (FW section 2.2:
    (L + 2 pi (3 T + (5 + kappa / 2) T_w) + 8 + kappa) eps sum|M/n| + U_R + 1/2
    ulp_out, L the plane's non-zero pixels), the triangle around engine R's
    result V_R (the reference's bits) for engine O's V, computed in NumPy
    without the oracle: per sample and polarization, sum|M/n|, T and T_w over
    its plane's non-zero pixels (float64), kappa, L_O and U of engine O
    (_o_plane_terms) and of engine R (32 products and quotients per pixel).
    Returns the number of failing components (a NaN fails)."""
    model = np.asarray(call["model"])
    l, m = call["l"], call["m"]
    r2 = l[:, None] * l[:, None] + m[None, :] * m[None, :]
    n = np.sqrt(1.0 - r2)
    nu = -r2 / (1.0 + n)
    kappa_plane = _plane_terms(call)[..., 1]
    o_terms = _o_plane_terms(call)
    scale = call["frequency_coord"] / C_LIGHT
    referenced = sorted(set(call["pol_map"].tolist()))
    keep = np.broadcast_to(keep, v.shape)
    failed = 0
    for t, a_time in enumerate(call["time_map"].tolist()):
        for c, a_chan in enumerate(call["frequency_map"].tolist()):
            plane = model[a_time, a_chan]
            union = (plane[referenced] != 0).any(axis=0)
            kappa, (chain_o, products_o) = (
                kappa_plane[a_time, a_chan],
                o_terms[a_time, a_chan],
            )
            for p, pol in enumerate(call["pol_map"].tolist()):
                i, j = np.nonzero(plane[pol])
                flux = float(np.sum(np.abs(plane[pol][i, j]) / n[i, j]))
                for b0 in range(0, call["uvw"].shape[1], chunk):
                    rows = call["uvw"][t, b0 : b0 + chunk]
                    ok = np.isfinite(rows).all(axis=1) & keep[t, b0 : b0 + chunk, c, p]
                    if not ok.any():
                        continue
                    u, vv, w = (rows[ok, k, None] * scale[c] for k in range(3))
                    w_turns = np.abs(w * nu[i, j][None, :])
                    span = (
                        np.abs(u * l[i][None, :]) + np.abs(vv * m[j][None, :]) + w_turns
                    )
                    big_t = span.max(axis=1, initial=0.0)
                    big_tw = w_turns.max(axis=1, initial=0.0)
                    budget = chain_o + 2 * np.pi * (6 + kappa) * big_tw + c_o + kappa
                    budget = (
                        budget
                        + union.sum()
                        + 2 * np.pi * (3 * big_t + (5 + kappa / 2) * big_tw)
                    )
                    budget = (budget + 8 + kappa) * EPS * flux
                    budget = budget + (products_o + 32 * union.sum()) * 2.0**-1074
                    for part in (np.real, np.imag):
                        x = part(v[t, b0 : b0 + chunk, c, p][ok]).astype(np.float64)
                        y = part(v_r[t, b0 : b0 + chunk, c, p][ok]).astype(np.float64)
                        ulp = _ulp(np.maximum(np.abs(x), np.abs(y)), v.real.dtype)
                        allowed = budget + ulp.astype(np.float64)
                        failed += int(np.sum(~(np.abs(x - y) <= allowed)))
    return failed


def _plane_samples(call, shape):
    """Per sample (n_time, n_baseline, n_vis_chan, n_pol): its plane's index
    a_time * m_chan + a_chan."""
    m_chan = np.asarray(call["model"]).shape[1]
    index = call["time_map"][:, None, None, None] * m_chan
    return np.broadcast_to(index + call["frequency_map"][None, None, :, None], shape)


@needs_oracle
@pytest.mark.parametrize("name", B_CASES)
def test_path_b_s_cases_on_the_default_engine(name):
    """Test 1's cases (B_CASES) on the default engine: decide names the NumPy
    rule's engines; every word of the planes it names R, written or kept, is
    the reference's; on those it names O every kept word (NaN outputs,
    skipped rows) is the reference's and every written sample is within test
    9's bounds and within the triangle of (1_O) and engine R's bound around
    the reference's result (only the triangle where the oracle would not
    fit); and the call has the same bits at 1, 0 and 7 threads. Every case
    holds every bound, the wide field of |w (n - 1)| up to about 1e6 turns
    included ((2'_O) and (1t_O) against V_sh: FW section 2.3, erratum E1)."""
    call = B_CASES[name]()
    initial = call["vis_data"]
    path, engines = ext.decide(*_o_args(call, initial))
    assert path == "B" and engines == _route(call)
    path, vis = _o_run(call, _engine=None)
    assert path == "B"
    expected = _ref_run(call)
    expected128 = None
    if vis.dtype == np.complex64:
        wide = dict(call, vis_data=initial.astype(np.complex128))
        expected128 = _ref_run(wide)
    plane = _plane_samples(call, vis.shape)
    on_o = np.isin(plane, [k for k, e in enumerate(engines) if e == "O"])
    skipped = ~np.isfinite(call["uvw"]).all(axis=2)[:, :, None, None]
    kept = np.isnan(initial.real) | np.isnan(initial.imag) | skipped
    same = np.repeat(~on_o | kept, 2, axis=-1)
    assert np.array_equal(_words(vis)[same], _words(expected)[same])
    if on_o.any():
        written = on_o & ~kept
        if _oracle_terms(call) <= ORACLE_TERMS:
            failed = _violations_o(call, vis, expected, expected128, keep=written)
            assert failed == ACCURATE_O
        assert _triangle_violations(call, vis, expected, keep=written) == 0
    for threads in (1, 0, 7):
        again = _o_run(call, threads=threads, _engine=None)[1]
        assert again.tobytes() == vis.tobytes(), threads


# ---------------------------------------------------------------- routing and options
def test_decide_names_the_forced_engine_on_every_plane_of_path_b():
    """engines[a_time * m_chan + a_chan] of a 2 x 3 model (model time 1 and
    model channel 1 without samples): 'O' on every plane with samples under
    _engine='O', 'R' under 'R', and by default ('auto') the NumPy rule's
    engine of each (engine R on these small planes, whose tables cost more
    than half of engine R's operations); dft_predict then takes path B."""
    call = _call(
        _sky(30, (2, 3, 2, 12, 10)),
        n_time=3,
        frequency=(1e11, 1.2e11),
        frequency_map=[2, 0],
        time_map=[0, 1, 0],
    )
    call["uvw"][1, :, 0] = np.nan
    call["uvw"][2, 5, 2] = 0.25
    call["uvw"][1, 0] = [0.0, 0.0, 1.0]  # a used row of model time 1
    shape = call["uvw"].shape[:2] + (2, 2)
    args = _o_args(call, np.zeros(shape, np.complex128))
    pattern = (True, False, True, True, False, True)
    for engine, name in (("O", "O"), ("R", "R")):
        engines = tuple(name if used else None for used in pattern)
        assert ext.decide(*args, _engine=engine) == ("B", engines)
    rule = _route(call)
    assert tuple(e is not None for e in rule) == pattern and set(rule) == {"R", None}
    assert ext.decide(*args, _engine="auto") == ("B", rule)
    assert ext.decide(*args) == ext.decide(*args, _engine="auto")
    vis = np.zeros(shape, np.complex128)
    assert ext.dft_predict(*_o_args(call, vis), _engine="O") == "B" and vis.any()


@needs_oracle
def test_engine_o_runs_the_d_b2_calls_it_is_forced_on():
    """D-B2 (w = 0, path S too costly): engine R on every plane by default
    (the reference's bits), engine O on every plane under _engine='O', within
    test 9's bounds."""
    call = _d_b2_call(m_chan=2)
    shape = call["uvw"].shape[:2] + (2, 2)  # 2 channels, 2 polarizations
    args = _o_args(call, np.zeros(shape, complex))
    assert ext.decide(*args) == ("B", ("R", "R"))
    assert ext.decide(*args, _engine="O") == ("B", ("O", "O"))
    call = _d_b2_call()
    call["vis_data"] = np.zeros(call["uvw"].shape[:2] + (1, 2), np.complex128)
    path, v_o = _o_run(call)
    assert path == "B"
    assert _violations_o(call, v_o, _ref_run(call)) == ACCURATE_O


def test_a_path_s_call_stays_s_under_every_engine():
    """w = 0 everywhere and path S's cost rule holding: 'S' whatever _engine
    says, with the default call's bits."""
    call = _call(_stokes_i(19))
    call["vis_data"] = np.zeros(call["uvw"].shape[:2] + (1, 2), np.complex128)
    path, expected = _o_run(call, _engine="auto")
    assert path == "S"
    for engine in ("R", "O"):
        assert ext.decide(*_o_args(call, call["vis_data"]), _engine=engine) == (
            "S",
            ("S",),
        )
        path, vis = _o_run(call, _engine=engine)
        assert path == "S" and vis.tobytes() == expected.tobytes()


# ---------------------------------------------------------------- a router's decision (review r1, R3)
def _mixed_call():
    """One image, two model channels: the centred dense 64 x 64 plane (engine
    O by the rule) and a 5 % sparse copy of it (engine R)."""
    dense, pol_map, l, m = _case("centred_64x64_dense")
    keep = np.random.default_rng(71).uniform(size=dense.shape[1:]) < 0.05
    call = _o_call((dense, pol_map, l, m), n_time=1, n_baseline=60, n_chan=2)
    call["model"] = np.ascontiguousarray(np.stack([dense, dense * keep])[None])
    call["frequency_map"] = np.arange(2, dtype=np.int64)
    return call


def _with_vis(call, shape_tail):
    return dict(call, vis_data=np.zeros(call["uvw"].shape[:2] + shape_tail, complex))


#: A router's calls: name -> (call, options of decide and dft_predict).
ROUTER_CASES = {
    "o_plane": lambda: (_o_call("centred_64x64_dense", n_time=1, n_baseline=40), {}),
    "r_plane": lambda: (_o_call("sparse_5_percent", n_time=1, n_baseline=40), {}),
    "o_and_r_planes": lambda: (_mixed_call(), {}),
    "forced_o": lambda: (
        _o_call("sparse_5_percent", n_time=1, n_baseline=40),
        {"_engine": "O"},
    ),
    "forced_r": lambda: (
        _o_call("centred_64x64_dense", n_time=1, n_baseline=40),
        {"_engine": "R"},
    ),
    "d_b2": lambda: (_with_vis(_d_b2_call(), (1, 2)), {}),
    "path_s": lambda: (_with_vis(_call(_stokes_i(19)), (1, 2)), {}),
}


@pytest.mark.parametrize("name", ROUTER_CASES)
def test_dft_predict_takes_the_decision_that_decide_kept(name):
    """Review r1, R3: decide(..., _keep=True) gives decide's (path, engines)
    and a decision; dft_predict with it takes that path and gives the bits of
    the call without it, at 1 and 7 threads and with isa='generic' (none of
    which the decision depends on), and the decision serves again (it is not
    consumed)."""
    call, options = ROUTER_CASES[name]()
    args = _o_args(call, call["vis_data"])
    path, engines, decision = ext.decide(*args, _keep=True, **options)
    assert (path, engines) == ext.decide(*args, **options)
    assert type(decision) is ext._Decision
    if name == "o_and_r_planes":
        assert engines == ("O", "R") == _route(call)
    for threads, isa in ((1, "best"), (7, "best"), (1, "generic"), (1, "best")):
        expected = call["vis_data"].copy()
        assert (
            ext.dft_predict(
                *_o_args(call, expected),
                processing_function_threads=threads,
                isa=isa,
                **options,
            )
            == path
        )
        vis = call["vis_data"].copy()
        got = ext.dft_predict(
            *_o_args(call, vis),
            processing_function_threads=threads,
            isa=isa,
            _decision=decision,
            **options,
        )
        assert got == path and vis.tobytes() == expected.tobytes(), (threads, isa)


def _refused(name):
    """(call, options, decision): a decision that decide kept for other
    arguments than the call's (``name`` says which differ)."""
    base = _o_call("centred_64x64_dense", n_time=1, n_baseline=40)

    def kept(call, **options):
        return ext.decide(*_o_args(call, call["vis_data"]), _keep=True, **options)[2]

    if name == "l":
        l = base["l"].copy()
        l[1] = np.nextafter(l[1], np.inf)
        return dict(base, l=l), {}, kept(base)
    if name == "m":
        m = base["m"].copy()
        m[-1] = np.nextafter(m[-1], -np.inf)
        return dict(base, m=m), {}, kept(base)
    if name == "pol_map":
        two = _o_call((_stokes_i(46, 64, 64)[0, 0], np.arange(2), *_lm(64, 64)))
        return dict(two, pol_map=np.array([1, 0])), {}, kept(two)
    if name == "model":
        return dict(base, model=base["model"].astype(np.float32)), {}, kept(base)
    if name == "path":
        flat = dict(base, uvw=base["uvw"].copy())
        flat["uvw"][..., 2] = 0.0  # path S
        return flat, {}, kept(base)
    if name == "w":
        d_b2 = _with_vis(_d_b2_call(), (1, 2))  # path B at w = 0
        with_w = dict(d_b2, uvw=d_b2["uvw"].copy())
        with_w["uvw"][0, 0, 2] = 0.5  # path B with w
        return with_w, {}, kept(d_b2)
    if name == "_engine":
        return base, {}, kept(base, _engine="O")
    if name == "kept pixels":
        model = base["model"].copy()
        model[0, 0, 0, 5, 7] = 0.0
        return dict(base, model=model), {}, kept(base)
    if name == "planes":
        mixed = _mixed_call()
        one = dict(mixed, frequency_map=np.array([1, 1], np.int64))
        return one, {}, kept(mixed)
    raise AssertionError(name)


@pytest.mark.parametrize(
    "name, what",
    [
        ("l", "l or m"),
        ("m", "l or m"),
        ("pol_map", "pol_map"),
        ("model", "model dtype or shape"),
        ("path", "path"),
        ("w", "w: w = 0 in every used row, or not"),
        ("_engine", "_engine option"),
        ("kept pixels", "planes, or kept pixels of a plane"),
        ("planes", "planes, or kept pixels of a plane"),
    ],
)
def test_a_decision_kept_for_other_arguments_is_refused(name, what):
    """Review r1, R3: dft_predict refuses, with ValueError naming what
    differs and before anything is written, a decision that decide kept for
    other arguments; without it, the call runs."""
    call, options, decision = _refused(name)
    vis = call["vis_data"].copy()
    message = "^_decision: decide\\(\\) kept it for other arguments \\(another "
    with pytest.raises(ValueError, match=message + re.escape(what) + "\\)"):
        ext.dft_predict(*_o_args(call, vis), _decision=decision, **options)
    assert not vis.any()
    assert ext.dft_predict(*_o_args(call, vis), **options) in ("S", "B")


def test_dft_predict_with_a_decision_does_not_count_again():
    """Review r1, R3: the decision's counting pass is the one path B packs
    by. A plane whose pixels changed after decide, its kept pixels, kept rows
    and components (the decision's keys) the same, but one O8 record fewer
    (a quad emptied, a pixel of a full quad restored), raises the packing
    check's RuntimeError with that decision before writing (dft_predict did
    not count again); without it, dft_predict predicts the plane."""
    call = _o_call("centred_64x64_dense", n_time=1, n_baseline=40)
    rows, columns = (10, 54), (20, 44)  # l = +-22 cells, m = -+12 cells
    decided = call["model"].copy()
    predicted = call["model"].copy()
    for i in rows:
        for j in columns:
            decided[0, 0, 0, i, j] = predicted[0, 0, 0, i, j] = 0.0
    decided[0, 0, 0, 10, 20] = call["model"][0, 0, 0, 10, 20]  # one slot left
    decided[0, 0, 0, 12, 25] = 0.0  # a slot of another, full quad
    for model in (decided, predicted):
        assert np.count_nonzero(model) == 64 * 64 - 4
    l, m = call["l"], call["m"]
    pol_map = np.arange(1)
    assert _engines(decided[0, 0], pol_map, l, m)[:3] == ("O", 33, 528)
    assert _engines(predicted[0, 0], pol_map, l, m)[:3] == ("O", 34, 527)
    first = dict(call, model=decided)
    path, engines, decision = ext.decide(*_o_args(first, call["vis_data"]), _keep=True)
    assert (path, engines) == ("B", ("O",))
    second = dict(call, model=predicted)
    vis = call["vis_data"].copy()
    with pytest.raises(RuntimeError, match=ENGINES_ERROR):
        ext.dft_predict(*_o_args(second, vis), _decision=decision)
    assert not vis.any()
    assert ext.dft_predict(*_o_args(second, vis)) == "B" and vis.any()


def test_decide_keeps_a_decision_only_when_asked():
    """Review r1, R3: decide returns (path, engines) by default and (path,
    engines, decision) with _keep=True (None where the call declines); _keep
    takes True or False only; dft_predict's _decision takes None or a
    decision (TypeError naming it otherwise, nothing written); a decision is
    not made from Python."""
    call = _o_call("centred_64x64_dense", n_time=1, n_baseline=8)
    args = _o_args(call, call["vis_data"])
    assert len(ext.decide(*args)) == 2 and len(ext.decide(*args, _keep=False)) == 2
    read_only = call["vis_data"].copy()
    read_only.setflags(write=False)
    assert ext.decide(*_o_args(call, read_only), _keep=True) == ("declined", (), None)
    with pytest.raises(TypeError):
        ext.decide(*args, _keep=1)
    for bad in ("decision", ext.decide(*args), 0):
        vis = call["vis_data"].copy()
        with pytest.raises(
            TypeError, match="^_decision: expected None or the decision"
        ):
            ext.dft_predict(*_o_args(call, vis), _decision=bad)
        assert not vis.any()
    vis = call["vis_data"].copy()
    assert ext.dft_predict(*_o_args(call, vis), _decision=None) == "B" and vis.any()
    with pytest.raises(TypeError):
        ext._Decision()


def test_bind_returns_the_entry_or_a_wrapper_with_its_options():
    """bind's defaults give dft_predict itself; other values a functools.wraps
    wrapper of it that runs the extension with them (engine R's bits under
    _engine='R', which are not engine O's, the rule's engine of this plane
    and the default's)."""
    from astroviper._kernels.fast import dft

    assert {"bind", "dft_predict"} <= set(dft.__all__)
    assert dft.bind("dft_predict") is dft.dft_predict
    defaults = {"isa": "best", "_core": "auto", "_engine": "auto"}
    assert dft.bind("dft_predict", **defaults) is dft.dft_predict
    call = _o_call("centred_48x64_other_cells", n_baseline=20)
    assert ext.decide(*_o_args(call, call["vis_data"])) == ("B", ("O",))
    default_bits = _o_run(call, _engine="auto")[1].tobytes()
    for options in (
        {"isa": "generic"},
        {"_core": "full"},
        {"_engine": "R"},
        {"_engine": "O"},
        {"isa": "generic", "_core": "full", "_engine": "O"},
    ):
        bound = dft.bind("dft_predict", **options)
        assert bound is not dft.dft_predict and bound.__wrapped__ is dft.dft_predict
        assert (
            bound.__name__ == "dft_predict" and bound.__doc__ == dft.dft_predict.__doc__
        )
        vis = call["vis_data"].copy()
        assert bound(*_o_args(call, vis), processing_function_threads=2) is None
        expected = _o_run(call, threads=2, **(defaults | options))[1]
        assert vis.tobytes() == expected.tobytes(), options
        assert (vis.tobytes() == default_bits) == (options.get("_engine") != "R")
    with pytest.raises(ValueError, match="'dft_image' is not an entry of"):
        dft.bind("dft_image")
    with pytest.raises(TypeError):
        dft.bind("dft_predict", "generic")


def test_impl_reaches_bind_s_options():
    """The parameter form (D-D1): ``impl("dft", "dft_predict", "fast", ...)``
    passes isa, _core and _engine to bind (the defaults give dft_predict
    itself, other values bind's wrapper with the extension's bits for them)
    and refuses _keep and _decision, the extension's per-call options for a
    router (decide, then dft_predict), which bind does not take, as it does
    every other option."""
    from astroviper._kernels.fast import dft

    defaults = {"isa": "best", "_core": "auto", "_engine": "auto"}
    assert impl("dft", "dft_predict", "fast", **defaults) is dft.dft_predict
    call = _o_call("centred_48x64_other_cells", n_baseline=20)
    for options in (
        {"_engine": "R"},
        {"isa": "generic", "_core": "full", "_engine": "O"},
    ):
        entry = impl("dft", "dft_predict", "fast", **options)
        assert entry.__wrapped__ is dft.dft_predict
        vis = call["vis_data"].copy()
        assert entry(*_o_args(call, vis), processing_function_threads=2) is None
        expected = _o_run(call, threads=2, **(defaults | options))[1]
        assert vis.tobytes() == expected.tobytes(), options
    for option, value in (("_keep", True), ("_decision", None), ("gpu_min_size", 0)):
        message = f"^dft=fast has no option '{option}'; its options: "
        with pytest.raises(TypeError, match=message) as raised:
            impl("dft", "dft_predict", "fast", **{option: value})
        assert all(name in str(raised.value) for name in ("isa", "_core", "_engine"))


CORE_OPTION_ERROR = (
    "_core='fast': expected 'auto' (the core where |w (n - 1)| <= 1/8 in a tile) "
    "or 'full' (the full function everywhere)"
)
ENGINE_OPTION_ERROR = (
    "_engine='S': expected 'auto' (the engine rule), 'R' (engine R on every plane "
    "of path B) or 'O' (engine O on every plane of path B)"
)


@pytest.mark.parametrize(
    "option, value, message",
    [
        ("isa", "avx512", ISA_ERROR),
        ("_core", "fast", CORE_OPTION_ERROR),
        ("_engine", "S", ENGINE_OPTION_ERROR),
    ],
)
def test_bad_option_values_raise_value_error_naming_the_option(option, value, message):
    """From bind (also for a value of another type) and from the extension's
    dft_predict and decide, before anything is written, also where the call
    itself would decline (a read-only vis_data)."""
    from astroviper._kernels.fast import dft

    pattern = f"^{re.escape(message)}$"
    with pytest.raises(ValueError, match=pattern):
        dft.bind("dft_predict", **{option: value})
    with pytest.raises(ValueError, match=f"^{re.escape(option)}=1: expected "):
        dft.bind("dft_predict", **{option: 1})
    call = _o_call("centred_48x64_other_cells", n_baseline=4, n_chan=1)
    read_only = call["vis_data"].copy()
    read_only.setflags(write=False)
    for function in (ext.dft_predict, ext.decide):
        for vis in (call["vis_data"].copy(), read_only):
            with pytest.raises(ValueError, match=pattern):
                function(*_o_args(call, vis), **{option: value})
            assert not vis.any()


@pytest.mark.parametrize("option", ["isa", "_core", "_engine"])
@pytest.mark.parametrize("value", [1, None, 2.5])
def test_a_non_string_option_value_raises_type_error_from_the_extension(option, value):
    """Review r1 H3, the documented behaviour: the extension's dft_predict and
    decide take isa, _core and _engine as strings, so a value that is not one
    fails pybind11's conversion with TypeError before anything is written;
    bind checks the type itself and raises ValueError (as tested above)."""
    from astroviper._kernels.fast import dft

    call = _o_call("centred_48x64_other_cells", n_baseline=4, n_chan=1)
    for function in (ext.dft_predict, ext.decide):
        vis = call["vis_data"].copy()
        with pytest.raises(TypeError, match="incompatible function arguments"):
            function(*_o_args(call, vis), **{option: value})
        assert not vis.any()
    with pytest.raises(ValueError, match=f"^{re.escape(option)}={value!r}: expected "):
        dft.bind("dft_predict", **{option: value})


OPTION_KEYWORDS = [
    ("isa", "best"),
    ("_core", "auto"),
    ("_engine", "O"),
    ("_decision", None),
]


@pytest.mark.parametrize("keyword, value", OPTION_KEYWORDS)
def test_a_public_option_keyword_is_declined_to_the_reference_s_type_error(
    keyword, value
):
    """PP section 2.4 rule 3: the module's dft_predict (and a bound one) with a
    keyword isa, _core, _engine or _decision declines, and the reference
    raises its TypeError (it has no such parameter), nothing written."""
    from astroviper._kernels.fast import dft

    call = _o_call("centred_48x64_other_cells", n_baseline=4, n_chan=1)
    args = _o_args(call, call["vis_data"])
    errors = []
    for function in (
        dft.dft_predict,
        dft.bind("dft_predict", _engine="O"),
        reference_ext.dft_predict,
    ):
        with pytest.raises(TypeError) as raised:
            function(*args, **{keyword: value})
        errors.append(str(raised.value))
    assert errors[0] == errors[1] == errors[2]
    assert not call["vis_data"].any()


SELECTED_OPTIONS = """
import json
import sys
import numpy as np
from astroviper._kernels import resolve
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp import _direct_fourier_transform_ext as ref

# the entry that the call sites resolve for this kernels value
entry = resolve(json.loads(sys.argv[1]), "dft", "dft_predict")
names = ("model", "vis_data", "uvw", "frequency_coord", "frequency_map", "time_map", "pol_map", "l", "m")
arrays = np.load(sys.argv[2])
arguments = [arrays[k] for k in names]
rows = []
for keyword, value in json.loads(sys.argv[3]):
    row = []
    for function in (entry, ref.dft_predict):
        try:
            function(*arguments, **{keyword: value})
            row.append(None)
        except Exception as error:
            row.append([type(error).__name__, str(error)])
    rows.append(row)
fast = getattr(entry, "__wrapped__", entry).__module__ == "astroviper._kernels.fast.dft"
print(json.dumps({"fast": fast, "rows": rows, "written": bool(arguments[1].any())}))
"""


def test_a_public_option_keyword_through_a_selected_entry_is_the_reference_s(
    run_python, tmp_path
):
    """The same through the entry that ``resolve`` gives for
    ``{"selection": "dft=fast"}`` (a call site's), in a fresh interpreter with
    the value and the keywords in its arguments: the reference's TypeError,
    nothing written."""
    call = _o_call("centred_48x64_other_cells", n_baseline=4, n_chan=1)
    np.savez(tmp_path / "call.npz", **call)
    out = run_python(
        "-c",
        SELECTED_OPTIONS,
        json.dumps({"selection": "dft=fast"}),
        str(tmp_path / "call.npz"),
        json.dumps(OPTION_KEYWORDS),
    )
    result = json.loads(out.strip().splitlines()[-1])
    assert result["fast"] and not result["written"]
    assert len(result["rows"]) == len(OPTION_KEYWORDS)
    for fast_error, reference_error in result["rows"]:
        assert fast_error == reference_error and fast_error[0] == "TypeError"
