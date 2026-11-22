"""Tests of ``dft=fast``'s stage 2 (path B's engine O) and of the private
entries ``_analyse`` and ``_pack``, path S's layout of a model plane, which
``dft=gpu``'s path S packs with.

This file is the home of every stage-2 test; ``test_dft_fast.py`` (stage 1)
is unchanged, and its input helpers are imported from it. Small inputs only:
planes of at most 64 x 64 pixels, and one of 7 x 131.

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

Engine choice (FW test 8, the test entry ``plane_engines``; engine O is not
routed yet): every field of its tuple per plane, ``(engine, n4, n8, F_O, F_R,
M_O, M_R)``, equals an independent NumPy classifier of the plane's orbits
(``_orbits``: axis classes, quads, octant merges, tiles) and of the engine
rule (``_engine_rule``), on the named grids of the design (centred dense with
O8 records, centred with different cells and O4 only, a zero annulus, 5 %
sparse, off-centre axes) and on random masks of mirrored and unmirrored axes
with real, complex and 4-polarization models. The entry also packs every plane
and checks the packing against the counting pass; its negative controls
(``_miscount``) must raise. The tuples do not depend on the threads, on scaling
the values or on their float32 or float64 storage; the planes come in the
order ``a_time * m_chan + a_chan``.
"""

import collections
import re

import numpy as np
import pytest

from tests.unit.kernels.test_dft_fast import _axes, _call, _sky, _stokes_i

ext = pytest.importorskip(
    "astroviper._kernels.fast.dft._dft_fast_ext", reason="fast DFT module not built"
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
