"""Tests of engine XA of the fast DFT imager (``dft_image=fast``, stage 2).

Engine XA (dft-image-fast DESIGN 2.3, 3.3) folds an image grid into classes
of mirror pixels and evaluates a plane's w = 0 samples as one real GEMM and
its w != 0 samples by slots that share the exact w term of a quad of mirror
pixels. Its bits are those of ``dft_image_twin.xa_twin`` (C-X3), its accuracy
the bounds (1_X) and (1t_X) of ``oracles_image.xa_bound``. The reference is
the extension module's entry, never the shim (which a routing plugin may
rebind). Small inputs only (``dft_image_cases``).

The twin and its corpus (test-only):

* The folding corpus (``dft_image_cases.FOLD_CASES``) is in the domain,
  within the size rules, deterministic, apart from the corpus, and has the
  grids, sample counts and w terms its names say; the classes pair bitwise
  opposite entries, the k-th positive with the k-th negative; the fold
  factor and the routing rule restated (``fold_factor``, ``expected_path``)
  are those of the module's own decision (``decide``'s ``"F"``).
* ``xa_twin`` is a second restatement of the frozen order bit for bit, on
  every folding case: terms vectorised over the samples, the classes paired
  greedily in index order (P's prototype), block sums by a sequential
  accumulation from +0, the combination by sign arrays over the pixels.
* ``xa_twin`` meets (1_X) and (1t_X) on every folding case (w zero, small,
  large and mixed, w (n - 1) up to 30 turns, pixels near the horizon,
  subnormal values, the four image dtypes, prior images), and each of its
  negative controls (one slot's sign, two mirror rows swapped, a singleton
  treated as a pair, n - 1 moved by 10^6 ulps) fails (1t_X) where the twin
  passes it.
* ``xa_twin`` is within the reference suites' tolerance of the reference
  (1e-13 sum |W V| for double images, 1e-6 for single,
  ``test_direct_fourier_transform_cpp.py``), with the reference's
  normalization, bit for bit, and untouched elements kept.

The engine (``astroviper._kernels.fast.dft_image``: its Z part, w = 0
samples, and its N part, w != 0 samples):

* Engine XA is ``xa_twin`` bit for bit (uint views of the image and the
  normalization; DESIGN 9.2 item 1) on every folding case, as it is and with
  its w zeroed (w times 0, so a negative w is -0, a Z-part sample): w zero,
  small, large (up to 30 turns) and mixed, both entries (the uv sampling
  with w != 0: its four slots), through ``_image(engine="X")``, at the
  thread counts 0, -1, 1, 2, 3, 7 and 24, C tiles of 1, 6 and 64 classes
  and the production rule, the w term by the core where it may and by the
  full function (``core`` "auto" and "full"), both instruction sets (in
  process), with chains shared or not, and with the Z part's tables shared
  by the units (``tables="shared"``, one block a round) or each unit's own,
  and their units per worker; and on every centred grid from 1 x 1 to
  7 x 9, w zero and mixed. A call runs one worker per 2^17 terms (kept
  samples x pixels), so the folding cases run on 1 or 2 workers whatever
  the threads; three wide calls at the size rule's top (600 samples on
  64 x 64 and 48 x 48 pixels) run the same rows at the thread counts 0, -1,
  1, 3, 6 and 24 on up to 19 workers, which the native threads of their
  teams confirm.
* Engine XA meets (1_X) and (1t_X) on every folding case (item 2 on the
  engine: both bounds per pixel, near-horizon pixels, subnormal values, the
  four image dtypes, prior images), and on a plane of 100,000 samples whose
  N part's terms the w rotation makes as large as it can (sqrt(2) times
  their values: DESIGN 2.3's erratum E1), where the bounds also cover the
  first-order worst case of the N part's sums.
* Routing (DESIGN 9.2 item 4): ``decide()`` and the entry give engine XA
  where the grid folds (F >= 3) and the call has at least its entry's sample
  floor (``XA_MIN_SAMPLES``: 128 kept samples per plane with one for
  ``dft_image``, 256 for the uv sampling), else engine IR (a grid shifted by
  0.3 pixels, one folding axis, none, the corpus's 12 x 10, and a folding
  call below the floor), with that engine's twin's bits; the floor's
  boundary (K_min - 1 samples: engine IR, K_min: engine XA, the mean over
  the planes with a sample deciding, at any thread count); ``engine="I"``
  gives engine IR's bits (the reference's at w = 0) on every folding call;
  the public entries write engine XA's bits on folding calls at the floor;
  the trace names ``"X"``.
* ``_image_part`` (item 5): any partition of the rows into parts starting on
  a multiple of 4 rows, which cuts row classes (a pair's rows lie in two
  parts), is the whole call; a part writes only its rows.
"""

import json
import os
import threading
import time
import zlib
from functools import cache

import numpy as np
import pytest

from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp import (
    _direct_fourier_transform_ext as reference,
)
from tests.unit.kernels import dft_image_cases as cases
from tests.unit.kernels import dft_image_twin as twin
from tests.unit.kernels import oracles, oracles_image
from tests.unit.kernels.grid_cases import same_bits

needs_oracle = pytest.mark.skipif(
    not oracles.AVAILABLE, reason="long double is double precision here"
)
FOLD = sorted(cases.FOLD_CASES)
#: The folding cases whose grid does not fold enough: engine IR's.
ENGINE_I = {"one_axis_m_shifted", "l_shifted_0_3_px", "no_fold", "grid_12x10"}
#: The image shapes larger than 64 x 64 that a corpus may hold.
LARGE_SHAPES = {(7, 131), (81, 79), (17, 200)}
#: Engine XA's block sizes, as the design freezes them (restated here, so
#: that a change of the twin's constants fails the restatement).
BLOCK_Z, BLOCK_N = 256, 128


# ----------------------------------------------------------------- helpers
def _words(array):
    array = np.ascontiguousarray(array)
    parts = (array.real, array.imag) if array.dtype.kind == "c" else (array,)
    return [np.ascontiguousarray(p).view(f"u{p.dtype.itemsize}") for p in parts]


def _differs(a, b):
    """Per element, whether any part of ``a`` and ``b`` differs in its bits."""
    return np.logical_or.reduce(
        [x != y for x, y in zip(_words(a), _words(b), strict=True)]
    )


def _outputs(call):
    return call.values["image"].copy(), call.values["normalization"].copy()


@cache
def _xa(name, control=None):
    """``(image, normalization)`` of ``xa_twin`` (with ``control``) on the
    folding case ``name``."""
    call = cases.fold_case(name)
    with np.errstate(all="ignore"):
        twin.xa_twin(call.entry, *call.args, control=control, **call.kwargs)
    return _outputs(call)


@cache
def _reference(name):
    call = cases.fold_case(name)
    with np.errstate(all="ignore"):
        call.run(getattr(reference, call.entry))
    return _outputs(call)


@cache
def _oracle(name, kernel_n_minus_one):
    call = cases.fold_case(name)
    return oracles_image.image(
        call.entry, *call.args, kernel_n_minus_one=kernel_n_minus_one, **call.kwargs
    )


def _counts(call):
    return oracles_image.xa_counts(call.entry, *call.args, **call.kwargs)


def _excess(name, image, kernel_n_minus_one):
    """max |I - I_oracle| / bound over the elements and parts of the folding
    case ``name``'s result ``image``, for (1_X) or, with
    ``kernel_n_minus_one``, (1t_X) (> 1: it fails). Elements the call does
    not write must keep the prior image."""
    call = cases.fold_case(name)
    return _excess_of(
        call, image, _oracle(name, kernel_n_minus_one), kernel_n_minus_one
    )


def _excess_of(call, image, oracle, kernel_n_minus_one):
    """:func:`_excess` of a call before it runs (its prior image) and its
    result ``image``, with ``oracle`` (``oracles_image.image`` of the call,
    with the same ``kernel_n_minus_one``)."""
    prior, pol_map = call.values["image"], call.values["pol_map"]
    want = oracles_image.expected(oracle, prior, pol_map)
    bound = oracles_image.xa_bound(
        oracle, prior, pol_map, prior.dtype, _counts(call), kernel_n_minus_one
    )
    parts = (image.real, image.imag) if image.dtype.kind == "c" else (image,)
    worst = 0.0
    for got, exact, limit in zip(parts, want, bound, strict=False):
        error = np.abs(got.astype(oracles.LONG) - exact).astype(np.float64)
        assert np.all(error[limit == 0] == 0)  # not written: the prior kept
        written = limit > 0
        if written.any():
            worst = max(worst, float(np.max(error[written] / limit[written])))
    return worst


# ---------------------------------------------------------- the restatement
def _greedy_classes(x):
    """Per entry of an axis, ``(representative, sign)``: in index order, an
    entry not yet taken pairs with the first later one of the opposite
    non-zero value (P's prototype, ``perf/proto.cpp``'s ``classes``), the
    positive one representing both; sign -1 for the negative member."""
    x = np.asarray(x, np.float64)
    representative = np.arange(x.size)
    sign = np.ones(x.size)
    taken = np.zeros(x.size, bool)
    for i in range(x.size):
        if taken[i]:
            continue
        taken[i] = True
        if x[i] == 0.0:
            continue
        for j in range(i + 1, x.size):
            if not taken[j] and x[j] == -x[i]:
                taken[j] = True
                positive, negative = (i, j) if x[i] > 0.0 else (j, i)
                representative[negative] = positive
                sign[negative] = -1.0
                break
    return representative, sign


def _turns(a, x):
    """(p - round(p)) + e, a x = p + e exactly (``oracles.two_prod``)."""
    p, e = oracles.two_prod(a[:, None], x[None, :])
    return (p - twin.round_to_integer(p)) + e


def _blocked(terms, size):
    """The sum over the first axis of ``terms`` in blocks of ``size``: each
    block a sequential sum from +0, the block sums added in order."""
    total = np.zeros(terms.shape[1:])
    zero = np.zeros((1, *terms.shape[1:]))
    for begin in range(0, terms.shape[0], size):
        block = np.concatenate([zero, terms[begin : begin + size]])
        total = total + np.add.accumulate(block, axis=0)[-1]
    return total


def _restated(call):
    """Engine XA's arithmetic (dft-image-fast DESIGN 3.3.1-3.3.6) restated
    on the whole pixel grid, written into the call's outputs."""
    v = cases.named(call.entry, call.args, call.kwargs)
    image, normalization = v["image"], v["normalization"]
    m_time, m_chan, _, n_l, n_m = image.shape
    samples = twin.collect_samples(call.entry, v, normalization)
    l, m = np.asarray(v["l"], np.float64), np.asarray(v["m"], np.float64)
    n, n_minus_one = cases.direction_n(l, m)
    rows, sigma = _greedy_classes(l)
    columns, tau = _greedy_classes(m)
    sigma, tau = sigma[:, None], tau[None, :]
    nu = n_minus_one[np.ix_(rows, columns)]
    image_entry = call.entry == cases.IMAGE
    for plane in range(m_time * m_chan):
        ks = np.arange(samples.plane_start[plane], samples.plane_start[plane + 1])
        if ks.size == 0:
            continue
        slots = {}
        for part, size, ks_part in (
            ("Z", BLOCK_Z, ks[samples.w[ks] == 0.0]),
            ("N", BLOCK_N, ks[samples.w[ks] != 0.0]),
        ):
            if ks_part.size == 0:
                continue
            ca, sa = twin.cos_sin_of_turns(_turns(samples.u[ks_part], l[rows]))
            cb, sb = twin.cos_sin_of_turns(_turns(samples.v[ks_part], m[columns]))
            ca, sa = ca[:, None, :, None], sa[:, None, :, None]  # (k, pol, l, m)
            cb, sb = cb[:, None, None, :], sb[:, None, None, :]
            x = samples.values[ks_part, :, 0][:, :, None, None]
            y = samples.values[ks_part, :, -1][:, :, None, None]
            if part == "Z" and image_entry:  # (value trig_a) trig_b
                terms = {
                    "S1c": (x * ca) * cb,
                    "S2c": (y * sa) * cb,
                    "S3s": (y * ca) * sb,
                    "S4s": (x * sa) * sb,
                    "S3c": (y * ca) * cb,
                    "S4c": (x * sa) * cb,
                    "S1s": (x * ca) * sb,
                    "S2s": (y * sa) * sb,
                }
            elif part == "Z":
                terms = {"U1": (x * ca) * cb, "U2": (x * sa) * sb}
            else:  # value e^{-2 pi i t} times a product of the axes' phasors
                t = samples.w[ks_part][:, None, None] * nu[None]
                ce, se = (c[:, None] for c in twin.cos_sin_of_turns(t))
                p1, p2, p3, p4 = ca * cb, sa * sb, sa * cb, ca * sb
                if image_entry:
                    zx, zy = x * ce + y * se, y * ce - x * se
                    terms = {
                        "S1c": zx * p1,
                        "S2c": zy * p3,
                        "S3s": zy * p4,
                        "S4s": zx * p2,
                        "S3c": zy * p1,
                        "S4c": zx * p3,
                        "S1s": zx * p4,
                        "S2s": zy * p2,
                    }
                else:
                    zx, zy = x * ce, -(x * se)
                    terms = {"U1": zx * p1, "U2": zx * p2, "U3": zy * p3, "U4": zy * p4}
            for key, value in terms.items():
                total = _blocked(value, size)
                slots[key] = slots[key] + total if key in slots else total
        s = slots
        if image_entry:
            re = (s["S1c"] + sigma * s["S2c"]) + tau * (s["S3s"] - sigma * s["S4s"])
            im = (s["S3c"] - sigma * s["S4c"]) - tau * (s["S1s"] + sigma * s["S2s"])
        else:
            re = s["U1"] - sigma * tau * s["U2"]
            if "U3" in s:
                re = re + (sigma * s["U3"] + tau * s["U4"])
            im = np.zeros_like(re)
        a_time, a_chan = divmod(plane, m_chan)
        for p, q in enumerate(v["pol_map"]):
            twin._add(image[a_time, a_chan, q], n * re[p], n * im[p])


# --------------------------------------------------------- the folding corpus
@pytest.mark.parametrize("name", FOLD)
def test_the_folding_corpus_is_in_the_domain_small_and_deterministic(name):
    call = cases.fold_case(name)
    assert call.reason() is None
    image, weight = call.values["image"], call.values["weight"]
    samples = np.prod(weight.shape[:3])
    assert samples <= 600
    assert image.shape[3] * image.shape[4] <= 64 * 64 or image.shape[3:] in LARGE_SHAPES
    assert samples * image.shape[3] * image.shape[4] <= 1e7  # oracle terms
    again = cases.fold_case(name)
    assert (
        len(again.args) == len(call.args) and again.kwargs.keys() == call.kwargs.keys()
    )
    for key, value in call.values.items():
        if isinstance(value, np.ndarray):
            assert same_bits(value, again.values[key]), key
        else:
            assert value == again.values[key], key


def test_the_folding_corpus_is_apart_from_the_corpus():
    assert not set(cases.FOLD_CASES) & set(cases.CORPUS)
    assert ENGINE_I <= set(cases.FOLD_CASES)


@pytest.mark.parametrize("name", FOLD)
def test_each_folding_case_has_what_its_name_says(name):
    call = cases.fold_case(name)
    k_z, k_n = _counts(call)
    path = cases.expected_path(call)
    l, m = call.values["l"], call.values["m"]
    factor = cases.fold_factor(l, m)
    assert (factor >= cases.FOLD_MIN) == (name not in ENGINE_I)
    v = cases.named(call.entry, call.args, call.kwargs)
    samples, planes = cases.kept_counts(call.entry, v)
    assert samples == k_z.sum() + k_n.sum()
    above = samples >= cases.XA_MIN_SAMPLES[call.entry] * planes
    assert path == ("X" if name not in ENGINE_I and above else "I")
    if name == "fold_exactly_3_12x7":
        assert factor == 3.0
    if name in ("one_axis_m_shifted", "l_shifted_0_3_px"):
        assert 1.5 < factor < 2.0
    if name == "no_fold":
        assert factor == 1.0
    kind = cases.FOLD_CASES[name].get("w", "small")
    if name.startswith(("count_", "uv_count_")):
        count = int(name.split("_")[-2])
        assert k_z.sum() + k_n.sum() == count
    if kind == "zero" and name != "w_minus_zero_subnormal":
        assert k_n.sum() == 0
    elif kind in ("small", "large", "true"):
        assert k_z.sum() == 0 and k_n.sum() > 0
    else:  # mixed, and w = -0 with subnormal w: both parts
        assert k_z.sum() > 0 and k_n.sum() > 0
    oracle = _oracle(name, True)
    if name == "wide_field_30_turns":
        assert 20.0 < oracle.T_w.max() <= 31.0
    if name.startswith("horizon_33x33"):
        r2 = l[:, None] ** 2 + m[None, :] ** 2
        assert abs(r2.max() - (0.99999 if name.endswith("deep") else 0.999)) < 1e-12


def test_axis_classes_pair_opposite_values_in_index_order():
    x = np.array(
        [3.0, -3.0, 0.0, -0.0, 1.0, 2.0, -2.0, -2.0, 2.0, 2.0, 5e-324, -5e-324, -1.5]
    )
    representative, mirror = cases.axis_classes(x)
    pairs = {int(r): int(i) for r, i in zip(representative, mirror, strict=True)}
    # 3 with -3; 2.0 at 5, 8, 9 with -2.0 at 6, 7: the first two of each;
    # the subnormals pair; 0, -0, 1, the third 2.0 and -1.5 stay alone
    assert pairs == {0: 1, 2: -1, 3: -1, 4: -1, 5: 6, 8: 7, 9: -1, 10: 11, 12: -1}
    assert list(representative) == sorted(representative)
    for r, i in pairs.items():
        assert i < 0 or (x[r] > 0 and x[i] == -x[r])
    assert cases.fold_factor(x, x) == 169 / 81
    assert cases.fold_factor(np.zeros(0), x) is None
    for n in (1, 2, 5, 12, 33, 64):  # the builder's centred grids
        grid = (np.arange(n) - n // 2) * 2.0e-3
        representative, mirror = cases.axis_classes(grid)
        assert representative.size == n - (n - 1) // 2
        assert np.all(grid[representative[mirror >= 0]] > 0)
        assert same_bits(grid[mirror[mirror >= 0]], -grid[representative[mirror >= 0]])
    rows, sign = _greedy_classes(x)  # the restatement's rule pairs alike
    representative, mirror = cases.axis_classes(x)
    assert np.array_equal(rows[mirror[mirror >= 0]], representative[mirror >= 0])
    assert np.flatnonzero(sign < 0).tolist() == sorted(mirror[mirror >= 0].tolist())


def test_the_fold_factor_and_the_path_are_the_modules_decision():
    """``fold_factor`` is ``decide``'s ``"F"`` bit for bit, ``kept_counts``
    its ``"samples"`` and ``"planes_with_samples"``, and ``expected_path``
    its path, on every case of both corpora; the restated sample floors are
    the module's (DESIGN 2.4 (3), M: L9b S2.5's crossover of engines XA and
    IR); ``expected_path`` declines exactly the declines."""
    pytest.importorskip(
        "astroviper._kernels.fast.dft_image._dft_image_fast_ext",
        reason="fast DFT imager module not built",
        exc_type=ModuleNotFoundError,
    )
    from astroviper._kernels.fast import dft_image as fast

    floors = {cases.IMAGE: 128, cases.UV: 256}
    assert fast.XA_MIN_SAMPLES == cases.XA_MIN_SAMPLES == floors
    calls = [cases.fold_case(n) for n in FOLD] + [cases.case(n) for n in cases.CORPUS]
    for call in calls:
        path, info = fast.decide(call.entry, *call.args, **call.kwargs)
        assert info["F"] == cases.fold_factor(call.values["l"], call.values["m"])
        v = cases.named(call.entry, call.args, call.kwargs)
        assert cases.kept_counts(call.entry, v) == (
            info["samples"],
            info["planes_with_samples"],
        )
        assert path == cases.expected_path(call)
    for name in cases.DECLINES:
        call, _ = cases.decline(name)
        assert cases.expected_path(call) == "declined", name


# ------------------------------------------------------------------ the twin
def test_the_twin_has_the_frozen_constants():
    assert (twin.K_B, twin.K_BN) == (BLOCK_Z, BLOCK_N)
    assert twin.CONTROLS == ("slot_sign", "mirror_swap", "singleton_pair", "nu_shift")
    call = cases.fold_case("pols_1")
    with pytest.raises(ValueError, match="control='none'"):
        twin.xa_twin(call.entry, *call.args, control="none", **call.kwargs)


@pytest.mark.parametrize("name", FOLD)
def test_the_twin_is_a_second_restatement_bit_for_bit(name):
    image, normalization = _xa(name)
    call = cases.fold_case(name)
    with np.errstate(all="ignore"):
        _restated(call)
    expected_image, expected_normalization = _outputs(call)
    differ = _differs(image, expected_image)
    assert not differ.any(), f"{differ.sum()} of {differ.size} image elements differ"
    assert same_bits(normalization, expected_normalization)


def test_the_twin_reduced_turns_is_exact_before_one_rounding():
    """``reduced_turns`` against long double: the reduced turns of the exact
    product within 2^-54 turns (and the restatement's form, bit for bit)."""
    rng = np.random.default_rng(zlib.crc32(b"xa reduced turns"))
    a = rng.uniform(-1.0e6, 1.0e6, 2000) * 10.0 ** rng.integers(-6, 6, 2000)
    b = rng.uniform(-1.0, 1.0, 2000)
    got = twin.reduced_turns(a, b)
    p, e = oracles.two_prod(a, b)
    assert same_bits(got, (p - twin.round_to_integer(p)) + e)
    exact = oracles.reduced_turns(a, b)
    error = np.abs(got.astype(oracles.LONG) - exact)
    error = np.minimum(error, np.abs(1 - error))  # a whole turn apart
    if oracles.AVAILABLE:
        assert float(error.max()) <= 2.0**-54


# -------------------------------------------------------------- the bounds
@needs_oracle
@pytest.mark.parametrize("kernel_n_minus_one", [False, True])
@pytest.mark.parametrize("name", FOLD)
def test_the_twin_meets_both_bounds(name, kernel_n_minus_one):
    image, _ = _xa(name)
    excess = _excess(name, image, kernel_n_minus_one)
    assert excess <= 1.0, f"{excess:.3g} of the bound"


#: The negative controls (``xa_twin``'s ``control``) and the folding cases
#: each must fail (1t_X) on (n - 1 shifted: double images with w != 0;
#: a singleton as a pair: even grids, whose l has two singletons).
NEGATIVE = {
    "slot_sign": ["even_16x16_mixed", "uv_f32_mixed", "c64_zero"],
    "mirror_swap": ["even_16x16_mixed", "odd_15x15_mixed", "uv_small"],
    "singleton_pair": ["even_16x16_mixed", "uv_zero_equal", "count_257_zero"],
    "nu_shift": ["wide_field_30_turns", "odd_even_17x12_large", "uv_large_pol1"],
}


@needs_oracle
@pytest.mark.parametrize(
    ("control", "name"), [(c, n) for c, names in NEGATIVE.items() for n in names]
)
def test_each_negative_control_fails_the_bound(control, name):
    assert _excess(name, _xa(name)[0], True) <= 1.0
    excess = _excess(name, _xa(name, control)[0], True)
    assert excess > 1.0, f"{control} on {name}: {excess:.3g} of (1t_X)"


# ------------------------------------------------------------ the reference
#: Folding cases outside the reference suites' inputs: subnormal values (an
#: absolute error of a few 2^-1074 per product) and phases of 450 turns.
OUTSIDE_SUITES = {"subnormal_values", "wide_field_30_turns"}


@pytest.mark.parametrize("name", FOLD)
def test_the_twin_is_within_the_reference_suites_tolerance(name):
    """|xa_twin - reference| < rtol sum |W V| (1e-13 for double images, 1e-6
    for single, as ``test_direct_fourier_transform_cpp.py``), the
    reference's normalization bit for bit, and the elements the reference
    leaves untouched kept bit for bit."""
    image, normalization = _xa(name)
    expected_image, expected_normalization = _reference(name)
    assert same_bits(normalization, expected_normalization)
    call = cases.fold_case(name)
    prior = call.values["image"]
    k_z, k_n = _counts(call)
    written = np.zeros(prior.shape, bool)
    for plane in np.flatnonzero(k_z + k_n):  # its planes x pol_map's targets
        a_time, a_chan = divmod(int(plane), prior.shape[1])
        written[a_time, a_chan, call.values["pol_map"]] = True
    assert not _differs(expected_image, prior)[~written].any()
    assert not _differs(image, prior)[~written].any()
    if name in OUTSIDE_SUITES:
        return
    v = cases.named(call.entry, call.args, call.kwargs)
    samples = twin.collect_samples(call.entry, v, v["normalization"].copy())
    scale = float(np.sum(np.hypot(samples.values[..., 0], samples.values[..., -1])))
    if call.entry == cases.UV:
        scale = float(np.sum(np.abs(samples.values[..., 0])))
    double = image.real.dtype == np.float64
    rtol = 1e-13 if double else 1e-6
    error = np.abs(image.astype(np.complex128) - expected_image.astype(np.complex128))
    assert float(error.max()) < rtol * scale


# ------------------------------------------------- engine XA (the module)
@pytest.fixture(scope="module")
def fast():
    pytest.importorskip(
        "astroviper._kernels.fast.dft_image._dft_image_fast_ext",
        reason="fast DFT imager module not built",
        exc_type=ModuleNotFoundError,
    )
    from astroviper._kernels.fast import dft_image

    return dft_image


#: The instruction sets of the bitwise rows, in process: "generic" is run
#: only where "best" selects other routines.
ISAS = ["best", "generic"]
THREADS = (0, -1, 1, 2, 3, 7, 24)


def _skip_generic(fast, isa):
    if isa == "generic" and fast.ISA != "avx2":
        pytest.skip("the best routines are the generic ones here")


def _samples(call):
    v = cases.named(call.entry, call.args, call.kwargs)
    return twin.collect_samples(call.entry, v, v["normalization"].copy())


def _without_w(name):
    """Whether the folding case ``name`` has no kept sample with w != 0."""
    return not np.any(_samples(cases.fold_case(name)).w != 0.0)


#: Engine XA's w = 0 calls (its Z part alone): the folding cases without a
#: kept sample with w != 0 under their names, every other one with its w
#: zeroed (w times 0, so that a negative w is -0, a w = 0 sample) as
#: "<name>~w0".
XA_ZERO = sorted(n if _without_w(n) else f"{n}~w0" for n in FOLD)
#: Its calls with a kept sample with w != 0 (its N part, and its Z part where
#: a plane also has w = 0 samples): the other folding cases as they are.
XA_W = sorted(n for n in FOLD if not _without_w(n))
#: Engine XA's calls at the size rule's top (DESIGN 9: 600 samples, 64 x 64
#: pixels), so that its parallel loops run on many workers: a call takes one
#: worker per 2^17 terms (kept samples x pixels, ``call_workers``), which
#: gives the folding cases 1 or 2 (review r1, H1), these 19, 19 and 11 at as
#: many threads (:data:`WIDE_THREADS`; seen by
#: ``test_the_wide_calls_run_many_workers``). Not in ``FOLD_CASES``.
XA_WIDE = {
    "wide_c128_64x64_mixed": dict(
        dtype="complex128",
        n_l=64,
        n_m=64,
        w="mixed",
        n_time=60,
        n_baseline=10,
        prior="random",
    ),
    "wide_uv_f32_64x64_mixed": dict(
        entry=cases.UV,
        dtype="float32",
        n_l=64,
        n_m=64,
        w="mixed",
        n_time=60,
        n_baseline=10,
        n_pol=2,
    ),
    "wide_c64_48x48_zero_2_planes": dict(
        dtype="complex64",
        n_l=48,
        n_m=48,
        w="zero",
        n_time=60,
        n_baseline=10,
        m_time=2,
    ),
}
#: The thread counts of the wide calls' bitwise rows: 0 and -1 (the hardware
#: concurrency), 1, and 3, 6 and 24 (3, 6 and 19 or 11 workers).
WIDE_THREADS = (0, -1, 1, 3, 6, 24)
#: Every engine XA call of the tests.
XA_CALLS = sorted(XA_ZERO + XA_W + list(XA_WIDE))


def _has_w(name):
    """Whether the :data:`XA_CALLS` call ``name`` has a kept sample with w != 0."""
    return name in XA_W or XA_WIDE.get(name, {}).get("w", "zero") != "zero"


#: The values of ``core`` for each call: both where the N part runs.
XA_CORES = [
    (n, c) for n in XA_CALLS for c in (("auto", "full") if _has_w(n) else ("auto",))
]


def _xa_call(name):
    """The call of an :data:`XA_CALLS` name, on fresh arrays (its w zeroed
    for a "~w0" name)."""
    if name in XA_WIDE:
        return cases.synth(**XA_WIDE[name], seed=zlib.crc32(name.encode()))
    base, _, zeroed = name.partition("~")
    call = cases.fold_case(base)
    if zeroed:
        call.values["uvw"][..., 2] *= 0.0
    return call


@cache
def _xa_bits(name):
    """``(image, normalization)`` of ``xa_twin`` on :data:`XA_CALLS`' ``name``."""
    call = _xa_call(name)
    with np.errstate(all="ignore"):
        twin.xa_twin(call.entry, *call.args, **call.kwargs)
    return _outputs(call)


@cache
def _ir(name):
    """``(image, normalization)`` of ``ir_twin("P")`` (engine IR's bits) on
    :data:`XA_CALLS`' or the folding corpus's ``name``."""
    call = _xa_call(name)
    with np.errstate(all="ignore"):
        twin.ir_twin(call.entry, *call.args, small_angle="P", **call.kwargs)
    return _outputs(call)


def _assert_bits(call, expected, label):
    image, normalization = expected
    differ = _differs(call.values["image"], image)
    assert not differ.any(), (label, f"{differ.sum()} of {differ.size} elements differ")
    assert same_bits(call.values["normalization"], normalization), label


def _w_turns(call):
    """Per kept sample with w != 0 and class pair of representatives (a, b),
    t = fl(w (n - 1)) of engine XA's N part (a list of arrays, one per
    plane)."""
    v = cases.named(call.entry, call.args, call.kwargs)
    samples = _samples(call)
    l, m = np.asarray(v["l"], np.float64), np.asarray(v["m"], np.float64)
    _, n_minus_one = cases.direction_n(l, m)
    rows, columns = cases.axis_classes(l)[0], cases.axis_classes(m)[0]
    nu = n_minus_one[np.ix_(rows, columns)]
    w = samples.w[samples.w != 0.0]
    return w[:, None, None] * nu[None]


def test_the_engine_xa_calls_split_by_w():
    """:data:`XA_ZERO` has no w term; :data:`XA_W` has the N part's inputs
    DESIGN 9.2 items 1-2 name: both entries (the uv sampling's four slots),
    w small (every t within the core's 1/8 turn), large (beyond it) and
    mixed (with w = 0 samples, so both parts in a plane), up to 30 turns."""
    assert len(XA_ZERO) == len(FOLD) and set(XA_W) <= set(FOLD)
    for name in XA_ZERO:
        call = _xa_call(name)
        assert call.reason() is None, name
        w = _samples(call).w
        assert w.size > 0 and not np.any(w != 0.0), name
    zeroed = [n for n in XA_ZERO if n.endswith("~w0")]
    assert any(np.signbit(_samples(_xa_call(n)).w).any() for n in zeroed)  # -0
    kinds = {cases.FOLD_CASES[n].get("w", "small") for n in XA_W}
    assert kinds == {"small", "large", "mixed", "true", "zero"}  # zero: +-subnormal w
    assert {cases.fold_case(n).entry for n in XA_W} == {cases.IMAGE, cases.UV}
    turns = {n: np.abs(_w_turns(cases.fold_case(n))) for n in XA_W}
    assert turns["even_odd_20x15_small"].max() <= 0.125  # every quad on the core
    assert 20.0 < turns["wide_field_30_turns"].max() <= 31.0
    # quads of 4 column classes (as a tile from class 0 has them) with lanes
    # on both sides of 1/8 turn: the full function for the quad
    t = turns["wide_field_30_turns"]
    t = t[..., : t.shape[-1] // 4 * 4].reshape(*t.shape[:-1], -1, 4)
    within = t <= 0.125
    assert np.any(within.any(axis=-1) & ~within.all(axis=-1))
    for name in XA_W:
        k_z, k_n = _counts(cases.fold_case(name))
        assert k_n.sum() > 0, name
        if cases.FOLD_CASES[name].get("w") == "mixed":
            assert np.any((k_z > 0) & (k_n > 0)), name


@pytest.mark.parametrize("isa", ISAS)
@pytest.mark.parametrize("c_tile", [0, 1, 6, 64])
@pytest.mark.parametrize(("name", "core"), XA_CORES)
def test_engine_xa_is_the_twin_bit_for_bit(fast, name, core, c_tile, isa):
    """DESIGN 9.2 item 1: engine XA (``_image(engine="X")``, on any grid) is
    ``xa_twin`` at every thread count, C tile, w evaluation (the core where
    every lane of a quad may take it, or the full function) and instruction
    set; the wide calls (:data:`XA_WIDE`) on up to 19 workers."""
    _skip_generic(fast, isa)
    expected = _xa_bits(name)
    for threads in WIDE_THREADS if name in XA_WIDE else THREADS:
        call = _xa_call(name).replace(processing_function_threads=threads)
        with np.errstate(all="ignore"):
            path = fast._image(
                call.entry,
                *call.args,
                engine="X",
                c_tile=c_tile,
                core=core,
                isa=isa,
                **call.kwargs,
            )
        assert path == "X", threads
        _assert_bits(call, expected, (threads, c_tile, core, isa))


@pytest.mark.parametrize("isa", ISAS)
@pytest.mark.parametrize("name", XA_CALLS)
def test_engine_xa_keeps_its_bits_without_shared_chains_and_with_ir_knobs(
    fast, name, isa
):
    """A chain per polarization (``share_chains=False``), and engine IR's
    own knobs (band rows, sample block), change no bit of engine XA's."""
    _skip_generic(fast, isa)
    expected = _xa_bits(name)
    for threads, options in (
        (1, dict(share_chains=False)),
        (3, dict(share_chains=False, c_tile=6, core="full")),
        (2, dict(band_rows=8, block=7)),
    ):
        call = _xa_call(name).replace(processing_function_threads=threads)
        with np.errstate(all="ignore"):
            path = fast._image(
                call.entry, *call.args, engine="X", isa=isa, **options, **call.kwargs
            )
        assert path == "X"
        _assert_bits(call, expected, options)


#: Engine XA's tables (``_image``'s ``tables``) at thread counts, C tiles and
#: units per worker (``units``, where the tables are shared): shared, one
#: block a round (every round's boundary, the C tiles kept between the rounds,
#: bands narrowed first), each unit its own, forced, and the production rule.
TABLE_RUNS = (
    (1, 0, "shared", 0),
    (3, 6, "shared", 0),
    (7, 1, "shared", 0),
    (24, 0, "shared", 0),
    (2, 64, "shared", 0),
    (24, 0, "unit", 0),
    (6, 0, "unit", 0),
    (6, 0, "shared", 8),
    (3, 0, "shared", 1),
    (7, 0, "auto", 64),
    (24, 0, "auto", 16),
)
#: The same for the wide calls (:data:`XA_WIDE`, up to 19 workers): every
#: thread count of :data:`WIDE_THREADS` with the production rule, and the
#: tables and units forced at 1 to 24 threads.
WIDE_TABLE_RUNS = (
    (0, 0, "auto", 0),
    (-1, 0, "auto", 0),
    (1, 0, "shared", 0),
    (3, 6, "shared", 3),
    (6, 0, "shared", 1),
    (6, 0, "unit", 0),
    (6, 0, "auto", 7),
    (24, 0, "auto", 0),
    (24, 0, "shared", 64),
    (24, 1, "shared", 0),
    (24, 0, "unit", 0),
)


@pytest.mark.parametrize("isa", ISAS)
@pytest.mark.parametrize("name", XA_CALLS)
def test_engine_xa_keeps_its_bits_with_shared_tables(fast, name, isa):
    """FD 3.3.7's tuning: the Z part's tables once per (plane, block) for
    every class in a first parallel loop, read by the units' GEMMs in a
    second (``tables="shared"``), or each unit's own (``"unit"``), and the
    units per worker of shared tables (``units``) change no bit of engine
    XA's, the wide calls' (:data:`XA_WIDE`) on up to 19 workers."""
    _skip_generic(fast, isa)
    expected = _xa_bits(name)
    runs = WIDE_TABLE_RUNS if name in XA_WIDE else TABLE_RUNS
    for threads, c_tile, tables, units in runs:
        call = _xa_call(name).replace(processing_function_threads=threads)
        with np.errstate(all="ignore"):
            path = fast._image(
                call.entry,
                *call.args,
                engine="X",
                c_tile=c_tile,
                tables=tables,
                units=units,
                isa=isa,
                **call.kwargs,
            )
        assert path == "X"
        _assert_bits(call, expected, (threads, c_tile, tables, units))


#: The terms (kept samples x pixels) per worker of engine XA's calls
#: (``kTermsPerWorker`` of ``src/dft_image.cpp``, restated: the wide calls
#: are sized by it).
TERMS_PER_WORKER = 2**17


def _team_threads(fast, call, want, seconds=10.0):
    """The most threads of this process that run at once, beyond those it
    had before and the Python thread that runs ``call`` by
    ``_image(engine="X")`` in a loop (the call releases the GIL): the
    workers of the call's team but the calling one. Sampled from
    /proc/self/task until ``want`` are seen or ``seconds`` pass."""
    before = set(os.listdir("/proc/self/task"))
    started, stop = threading.Event(), threading.Event()
    caller = []

    def loop():
        caller.append(str(threading.get_native_id()))
        started.set()
        deadline = time.monotonic() + seconds
        while not stop.is_set() and time.monotonic() < deadline:
            with np.errstate(all="ignore"):
                fast._image(call.entry, *call.args, engine="X", **call.kwargs)

    runner = threading.Thread(target=loop)
    runner.start()
    started.wait()
    seen = 0
    while runner.is_alive():
        now = set(os.listdir("/proc/self/task")) - before - set(caller)
        seen = max(seen, len(now))
        if seen >= want:
            stop.set()
    runner.join()
    return seen


@pytest.mark.skipif(
    not os.path.isdir("/proc/self/task"), reason="no /proc/self/task here"
)
@pytest.mark.parametrize("threads", [3, 6, 24])
@pytest.mark.parametrize("name", sorted(XA_WIDE))
def test_the_wide_calls_run_many_workers(fast, name, threads):
    """The wide calls (:data:`XA_WIDE`) of the bitwise rows above run on as
    many workers as the thread count asks, up to one per 2^17 terms: more
    than 2 (3, 6 and 19 or 11), the native threads of the call's team seen
    while it runs (review r1, H1: the folding cases run on 1 or 2)."""
    call = _xa_call(name).replace(processing_function_threads=threads)
    v = cases.named(call.entry, call.args, call.kwargs)
    samples, _ = cases.kept_counts(call.entry, v)
    pixels = v["image"].shape[3] * v["image"].shape[4]
    workers = min(threads, -(-samples * pixels // TERMS_PER_WORKER))
    assert samples <= 600 and pixels <= 64 * 64 and workers > 2
    assert _team_threads(fast, call, workers - 1) == workers - 1


@needs_oracle
@pytest.mark.parametrize("kernel_n_minus_one", [False, True])
@pytest.mark.parametrize("name", FOLD)
def test_engine_xa_meets_both_bounds(fast, name, kernel_n_minus_one):
    """DESIGN 9.2 item 2 on the engine: (1_X) and (1t_X) per pixel on every
    folding case (w zero, small, large up to 30 turns and mixed; pixels near
    the horizon; subnormal values; c64 and f32 outputs; prior images)."""
    call = cases.fold_case(name)
    with np.errstate(all="ignore"):
        assert fast._image(call.entry, *call.args, engine="X", **call.kwargs) == "X"
    excess = _excess(name, call.values["image"], kernel_n_minus_one)
    assert excess <= 1.0, f"{excess:.3g} of the bound"


# ------------------------------------ the bounds under the w rotation (C1)
#: The kept samples, all with w != 0, of :func:`_rotated_call`'s one plane:
#: past about 70,000 the bounds as they were before DESIGN 2.3's erratum E1
#: (the N part's summation length not multiplied by g) no longer covered
#: the N part's sums where the w rotation makes its terms largest (review r1,
#: C1). Above DESIGN 9's 600 samples by the coordinator's decision (fix
#: round 1); 9 x 9 pixels keep the oracle at 8.1e6 terms, the arrays at a few
#: MB.
ROTATED_SAMPLES = 100_000


def _rotated_call(entry):
    """A call of ``entry`` whose N part's terms are as large as the w
    rotation makes them (DESIGN 2.3, erratum E1): :data:`ROTATED_SAMPLES`
    kept samples on one plane of a centred 9 x 9 grid (F = 81 / 25), one
    polarization, every sample with the same uvw and its value on the real
    axis (x = Re V w, y = +0; the uv sampling's weights), where u l = v m =
    1/8 turn and w (n - 1) = -1/8 turn at the pixel (2 cells, 2 cells) and
    its mirrors: there |zx| + |zy| = sqrt(2) |x| and every sum of two P
    products is 1, so each part's slot terms sum to sqrt(2) A_p. T_w reaches
    1/2 turn at the corners."""
    image_entry = entry == cases.IMAGE
    call = cases.synth(
        entry=entry,
        dtype="complex128" if image_entry else "float64",
        n_l=9,
        n_m=9,
        n_time=1,
        n_baseline=ROTATED_SAMPLES,
        n_pol=1,
        w="zero",
        seed=zlib.crc32(f"{entry} rotated".encode()),
    )
    v = call.values
    l, m = v["l"], v["m"]
    _, n_minus_one = cases.direction_n(l, m)
    scale = v["frequency_coord"][0] / cases.C  # wavelengths per metre
    v["uvw"][...] = np.array([0.125 / l[2], 0.125 / m[6], -0.125 / n_minus_one[2, 6]])
    v["uvw"][...] /= scale
    if image_entry:
        v["vis_data"].imag[...] = 0.0
    return call


@cache
def _rotated_oracle(entry, kernel_n_minus_one):
    call = _rotated_call(entry)
    return oracles_image.image(
        entry, *call.args, kernel_n_minus_one=kernel_n_minus_one, **call.kwargs
    )


def _slot_magnitudes(call):
    """``(totals, rows, columns)``: per part (Re, then Im) and pair of
    representatives (row class, column class), the sum over the call's kept
    samples (one plane, one polarization, all with w != 0) of the
    magnitudes of the terms that engine XA's N part adds into the part's
    four slots (DESIGN 3.3.4), in the twin's arithmetic: |zx| (|P1| + |P2|) +
    |zy| (|P3| + |P4|) for Re, |zy| (|P1| + |P2|) + |zx| (|P3| + |P4|) for Im
    (the uv sampling: Re alone, zx = W cos e, zy = -(W sin e))."""
    v = cases.named(call.entry, call.args, call.kwargs)
    samples = _samples(call)
    l, m = np.asarray(v["l"], np.float64), np.asarray(v["m"], np.float64)
    rows, columns = cases.axis_classes(l)[0], cases.axis_classes(m)[0]
    _, n_minus_one = cases.direction_n(l, m)
    nu = n_minus_one[np.ix_(rows, columns)]
    totals = np.zeros((2, rows.size, columns.size))
    for begin in range(0, samples.u.size, 8192):
        ks = slice(begin, begin + 8192)
        cos_a, sin_a = twin.cos_sin_of_turns(
            twin.reduced_turns(samples.u[ks, None], l[rows][None, :])
        )
        cos_b, sin_b = twin.cos_sin_of_turns(
            twin.reduced_turns(samples.v[ks, None], m[columns][None, :])
        )
        cos_a, sin_a = cos_a[:, :, None], sin_a[:, :, None]
        cos_b, sin_b = cos_b[:, None, :], sin_b[:, None, :]
        cos_e, sin_e = twin.cos_sin_of_turns(samples.w[ks, None, None] * nu[None])
        even = np.abs(cos_a * cos_b) + np.abs(sin_a * sin_b)  # |P1| + |P2|
        odd = np.abs(sin_a * cos_b) + np.abs(cos_a * sin_b)  # |P3| + |P4|
        x = samples.values[ks, 0, 0][:, None, None]
        if call.entry == cases.IMAGE:
            y = samples.values[ks, 0, 1][:, None, None]
            zx, zy = x * cos_e + y * sin_e, y * cos_e - x * sin_e
        else:
            zx, zy = x * cos_e, -(x * sin_e)
        totals[0] += np.sum(np.abs(zx) * even + np.abs(zy) * odd, axis=0)
        totals[1] += np.sum(np.abs(zy) * even + np.abs(zx) * odd, axis=0)
    return totals, rows, columns


@needs_oracle
@pytest.mark.parametrize("kernel_n_minus_one", [False, True])
@pytest.mark.parametrize("entry", cases.ENTRIES)
def test_the_bounds_cover_the_n_parts_rotated_terms(entry, kernel_n_minus_one):
    """C1 (review r1; DESIGN 2.3, erratum E1): on :func:`_rotated_call`, the
    first-order worst case of engine XA's N-part sums, (K_BN - 1 +
    ceil(K_N / K_BN)) eps n times the magnitudes its slots sum
    (:func:`_slot_magnitudes`), is within (1_X) and (1t_X) at every pixel
    and part. Those magnitudes reach sqrt(2) A_p there (values on an axis
    rotated by 1/8 turn, every P sum 1), which the bounds normalized by A_p
    alone, as before E1, did not cover past about 70,000 samples a plane."""
    call = _rotated_call(entry)
    k_z, k_n = _counts(call)
    assert (k_z.sum(), k_n.sum()) == (0, ROTATED_SAMPLES)
    assert ROTATED_SAMPLES * 81 <= 1e7  # oracle terms
    oracle = _rotated_oracle(entry, kernel_n_minus_one)
    assert oracle.T_w[0].max() > 0.07
    prior, pol_map = call.values["image"], call.values["pol_map"]
    bound = oracles_image.xa_bound(
        oracle, prior, pol_map, prior.dtype, (k_z, k_n), kernel_n_minus_one
    )
    totals, rows, columns = _slot_magnitudes(call)
    assert totals.max() >= np.sqrt(2.0) * (1 - 1e-9) * oracle.A[0, 0]  # the growth
    length = twin.K_BN - 1 + -(-ROTATED_SAMPLES // twin.K_BN)
    n = oracle.n[np.ix_(rows, columns)]
    parts = 2 if entry == cases.IMAGE else 1
    for part, limit in enumerate(bound[:parts]):
        need = length * oracles_image.EPS * n * totals[part]
        have = limit[0, 0, 0][np.ix_(rows, columns)]
        assert np.all(need <= have), (
            f"part {part}: {(need / have).max():.4g} of the bound"
        )


@needs_oracle
@pytest.mark.parametrize("kernel_n_minus_one", [False, True])
@pytest.mark.parametrize("entry", cases.ENTRIES)
def test_engine_xa_meets_both_bounds_on_a_rotated_plane(
    fast, entry, kernel_n_minus_one
):
    """(1_X) and (1t_X) per pixel on :func:`_rotated_call` (C1's regime:
    100,000 kept samples with w != 0 on a plane, T_w up to 1/2 turn), which
    the routing rule gives engine XA (the grid folds, F = 81 / 25 >= 3, and
    the plane is above the floor)."""
    call = _rotated_call(entry)
    assert cases.expected_path(call) == "X"
    with np.errstate(all="ignore"):
        assert call.run(lambda *a, **k: getattr(fast._ext, entry)(*a, **k)) == "X"
    oracle = _rotated_oracle(entry, kernel_n_minus_one)
    excess = _excess_of(
        _rotated_call(entry), call.values["image"], oracle, kernel_n_minus_one
    )
    assert excess <= 1.0, f"{excess:.3g} of the bound"


#: Small centred grids of every shape from 1 x 1 to 7 x 9 (classes of one
#: entry, pairs, both), w = 0 and mixed, for configurations of chains and
#: entries.
SMALL_GRIDS = {
    "complex_4_chains": dict(dtype="complex128"),
    "complex_1_chain": dict(dtype="complex64", edits=("pols_all_equal",)),
    "complex_3_chains": dict(dtype="complex128", edits=("pols_three_chains",)),
    "real_2_chains": dict(dtype="float32", n_pol=2),
    "uv_1_chain": dict(entry=cases.UV, dtype="float64", edits=("pols_all_equal",)),
    "uv_2_chains": dict(entry=cases.UV, dtype="float32", n_pol=2),
    "complex_6_pols": dict(
        dtype="complex128", n_pol=6, m_pol=4, pol_map=(0, 1, 1, 3, 0, 2)
    ),
}


@pytest.mark.parametrize("w", ["zero", "mixed"])
@pytest.mark.parametrize("config", sorted(SMALL_GRIDS))
def test_engine_xa_on_small_grids_is_the_twin(fast, config, w):
    """Every grid of 1-7 rows by 1-9 columns: the micro-kernel's padded rows
    (groups of a panel past the last) and columns (classes of a B panel past
    the tile's last), the N part's padded lanes (quads past the tile's last
    class), units of one class, the bands and tiles of the production
    rule."""
    options = SMALL_GRIDS[config] | dict(n_time=2, n_baseline=5, w=w, prior="random")
    isas = ISAS if fast.ISA == "avx2" else ISAS[:1]
    for n_l in range(1, 8):
        for n_m in range(1, 10):
            shape = dict(n_l=n_l, n_m=n_m, seed=89 * n_l + n_m)
            expected = cases.synth(**options, **shape)
            with np.errstate(all="ignore"):
                twin.xa_twin(expected.entry, *expected.args, **expected.kwargs)
            for isa in isas:
                for c_tile, threads in ((0, 1), (1, 3), (64, 2)):
                    call = cases.synth(**options, **shape)
                    call = call.replace(processing_function_threads=threads)
                    with np.errstate(all="ignore"):
                        path = fast._image(
                            call.entry,
                            *call.args,
                            engine="X",
                            c_tile=c_tile,
                            isa=isa,
                            **call.kwargs,
                        )
                    assert path == "X"
                    _assert_bits(call, _outputs(expected), (n_l, n_m, isa, c_tile))


# ----------------------------------------------------------- the routing
@pytest.mark.parametrize("name", FOLD + [n for n in XA_ZERO if n.endswith("~w0")])
def test_the_routing_rule_takes_engine_xa_where_the_grid_folds(fast, name):
    """DESIGN 9.2 item 4: ``decide()``, its ``engine="I"`` form (engine IR,
    the GPU imager's) and the entry, with the routed engine's twin's bits,
    on calls with and without w terms; F is the module's own."""
    call = _xa_call(name)
    expected = cases.expected_path(call)
    path, info = fast.decide(call.entry, *call.args, **call.kwargs)
    assert (path, info["engine"], info["reason"]) == (expected, expected, None)
    assert info["F"] == cases.fold_factor(call.values["l"], call.values["m"])
    assert (info["F"] >= cases.FOLD_MIN) == (name.partition("~")[0] not in ENGINE_I)
    ir_path, ir_info = fast.decide(call.entry, *call.args, engine="I", **call.kwargs)
    assert (ir_path, ir_info) == ("I", info | {"engine": "I"})
    with np.errstate(all="ignore"):
        got = call.run(lambda *a, **k: getattr(fast._ext, call.entry)(*a, **k))
    assert got == path
    if path == "X":
        _assert_bits(call, _xa_bits(name), name)
    else:
        _assert_bits(call, _ir(name), name)


@pytest.mark.parametrize("isa", ISAS)
@pytest.mark.parametrize("name", XA_CALLS)
def test_engine_ir_gives_its_bits_on_folding_calls(fast, name, isa):
    """U-I2 (b), A P18 and P21: on every call engine XA takes, with and
    without w terms, ``engine="I"`` (``_image`` and the GPU imager's
    whole-call route ``_image_part(rows=(0, n_l), write_normalization=True,
    engine="I")``) writes engine IR's bits, which at w = 0 are the
    reference's."""
    _skip_generic(fast, isa)
    expected = _ir(name)
    call = _xa_call(name)
    with np.errstate(all="ignore"):
        assert (
            fast._image(call.entry, *call.args, engine="I", isa=isa, **call.kwargs)
            == "I"
        )
    _assert_bits(call, expected, "_image")
    call = _xa_call(name)
    n_l = call.values["image"].shape[3]
    route = dict(rows=(0, n_l), write_normalization=True, engine="I", isa=isa)
    with np.errstate(all="ignore"):
        assert fast._image_part(call.entry, *call.args, **route, **call.kwargs) == "I"
    _assert_bits(call, expected, "_image_part")
    if _has_w(name):  # mode P's w term: the reference's bits only at w = 0
        return
    reference_call = _xa_call(name)
    with np.errstate(all="ignore"):
        reference_call.run(getattr(reference, reference_call.entry))
    _assert_bits(call, _outputs(reference_call), "the reference")


def _at_floor(name):
    """The folding case ``name`` (its w zeroed for a "~w0" name) with as
    many kept samples as its entry's sample floor on one image plane (one
    time of that many baselines), so that the routing rule takes engine XA
    at the floor."""
    base, _, zeroed = name.partition("~")
    spec = cases.FOLD_CASES[base]
    floor = cases.XA_MIN_SAMPLES[spec.get("entry", cases.IMAGE)]
    spec = spec | dict(n_time=1, n_baseline=floor)
    call = cases.synth(**spec, seed=zlib.crc32(f"{name} at the floor".encode()))
    if zeroed:
        call.values["uvw"][..., 2] *= 0.0
    return call


@cache
def _at_floor_bits(name):
    """``(image, normalization)`` of ``xa_twin`` on ``_at_floor(name)``."""
    call = _at_floor(name)
    with np.errstate(all="ignore"):
        twin.xa_twin(call.entry, *call.args, **call.kwargs)
    return _outputs(call)


#: Folding cases whose public calls at their entry's sample floor take engine
#: XA: both entries, the four image dtypes, w zero, mixed and true.
PUBLIC_XA = (
    "even_64x64_zero",
    "uv_zero_equal",
    "c64_zero",
    "pols_1~w0",
    "even_16x16_mixed",
    "uv_f32_mixed",
    "odd_33x33_true",
)


@pytest.mark.parametrize("isa", ISAS)
def test_the_public_entries_write_engine_xas_bits(fast, isa):
    """The public entries (``bind(entry, isa=isa)``) write engine XA's bits
    (its twin's) on folding calls at their entry's sample floor."""
    _skip_generic(fast, isa)
    for name in PUBLIC_XA:
        call = _at_floor(name)
        assert cases.expected_path(call) == "X", name
        with np.errstate(all="ignore"):
            assert call.run(fast.bind(call.entry, isa=isa)) is None
        _assert_bits(call, _at_floor_bits(name), name)


#: (samples per plane, whether the grid folds, the routing rule's path), as
#: functions of the entry's floor K_min (DESIGN 2.4 (3)): K_min - 1 samples
#: take engine IR and K_min engine XA; a plane without a kept sample does
#: not count; on two planes the mean decides, however the samples split; a
#: grid that does not fold takes engine IR whatever its samples; a call
#: without a kept sample takes the engine of its grid (P_s = 0: engine XA
#: on a folding grid) and writes nothing.
FLOOR_ROWS = (
    lambda k: ((k - 1,), True, "I"),
    lambda k: ((k,), True, "X"),
    lambda k: ((k - 1, 0), True, "I"),
    lambda k: ((k, 0), True, "X"),
    lambda k: ((k, k - 1), True, "I"),
    lambda k: ((k, k), True, "X"),
    lambda k: ((1, 2 * k - 1), True, "X"),
    lambda k: ((2 * k,), False, "I"),
    lambda k: ((0,), True, "X"),
)


def _floor_call(entry, per_plane, folds, w, threads):
    """A call of ``entry`` on a centred 16 x 16 grid (F = 256 / 81; with
    ``folds`` false, l shifted by 0.3 pixels: F = 16 / 9) whose image planes
    hold ``per_plane`` kept samples, a time a sample; a call without a kept
    sample has 3 times whose every weight is NaN or 0 and a prior image of
    -0 in both parts (which any write, even of +0, would change)."""
    per_plane = np.asarray(per_plane, np.int64)
    rows = dict(
        n_time=int(per_plane.sum()),
        time_map=np.repeat(np.arange(per_plane.size), per_plane),
    )
    if not per_plane.any():
        rows = dict(
            n_time=3, time_map=np.zeros(3, np.int64), edits=("no_valid_sample",)
        )
    call = cases.synth(
        entry=entry,
        dtype="complex128" if entry == cases.IMAGE else "float64",
        n_l=16,
        n_m=16,
        l_shift=0.0 if folds else 0.3,
        n_baseline=1,
        m_time=per_plane.size,
        w=w,
        threads=threads,
        seed=zlib.crc32(f"{entry} {per_plane.tolist()} {folds} {w}".encode()),
        **rows,
    )
    if not per_plane.any():
        image = call.values["image"]
        image.real[...] = -0.0
        if image.dtype.kind == "c":
            image.imag[...] = -0.0
    return call


@pytest.mark.parametrize("w", ["zero", "mixed"])
@pytest.mark.parametrize("row", range(len(FLOOR_ROWS)))
@pytest.mark.parametrize("entry", cases.ENTRIES)
def test_the_sample_floor_takes_engine_xa_from_its_value(fast, entry, row, w):
    """The routing rule's sample floor (DESIGN 2.4 (3)) at its boundary: the
    restated rule, ``decide()`` at 1 and 7 threads and the entry agree on
    :data:`FLOOR_ROWS`' path, and the entry writes that engine's bits
    (``_image`` with the engine named): nothing, image or normalization, for
    a call without a kept sample (review r1, H5)."""
    per_plane, folds, expected = FLOOR_ROWS[row](fast.XA_MIN_SAMPLES[entry])
    call = _floor_call(entry, per_plane, folds, w, 1)
    v = cases.named(call.entry, call.args, call.kwargs)
    planes = int(np.count_nonzero(per_plane))
    assert cases.kept_counts(entry, v) == (sum(per_plane), planes)
    assert (cases.fold_factor(v["l"], v["m"]) >= cases.FOLD_MIN) == folds
    assert cases.expected_path(call) == expected
    for threads in (1, 7):
        again = _floor_call(entry, per_plane, folds, w, threads)
        path, info = fast.decide(entry, *again.args, **again.kwargs)
        assert (path, info["samples"], info["planes_with_samples"]) == (
            expected,
            sum(per_plane),
            planes,
        )
    twin_call = _floor_call(entry, per_plane, folds, w, 1)
    with np.errstate(all="ignore"):
        assert (
            fast._image(entry, *twin_call.args, engine=expected, **twin_call.kwargs)
            == expected
        )
        assert call.run(lambda *a, **k: getattr(fast._ext, entry)(*a, **k)) == expected
    _assert_bits(call, _outputs(twin_call), (entry, per_plane, folds, w))
    if not any(per_plane):  # nothing written: the prior's bytes
        prior = _floor_call(entry, per_plane, folds, w, 1)
        _assert_bits(call, _outputs(prior), (entry, per_plane, "nothing written"))


@pytest.mark.parametrize("name", ["c64_zero", "odd_33x33_true"])
def test_the_trace_names_engine_xa(fast, tmp_path, name):
    """A call that ``resolve`` gives for ``dft_image=fast`` with a trace (as
    a call site resolves it) writes engine XA's path and the small-angle
    mode."""
    from astroviper._kernels import resolve

    call = _at_floor(name)
    kernels = {"selection": "dft_image=fast", "trace": str(tmp_path)}
    with np.errstate(all="ignore"):
        resolve(kernels, "dft_image", call.entry)(*call.args, **call.kwargs)
    (trace,) = tmp_path.glob("kernels-*.jsonl")
    record = json.loads(trace.read_text().splitlines()[-1])
    assert (record["path"], record["small_angle"], record["error"]) == ("X", "P", None)


# ------------------------------------------------------------- _image_part
def _partitions(n_l, rng):
    """Partitions of [0, n_l) into parts that start on a multiple of 4 rows:
    the whole, every 4 rows alone, empty parts beside the whole, and random
    cuts (each cutting row classes: a pair's two rows lie apart)."""
    starts = list(range(0, n_l, 4)) + [n_l]
    yield [(0, n_l)]
    yield list(zip(starts[:-1], starts[1:], strict=True))
    yield [(0, 0), (0, n_l), (starts[-2], starts[-2])]
    for _ in range(3):
        inner = starts[1:-1]
        cuts = sorted(rng.choice(inner, min(2, len(inner)), replace=False))
        bounds = [0, *cuts, n_l]
        yield list(zip(bounds[:-1], bounds[1:], strict=True))


PART_CASES = [
    "even_64x64_zero",
    "c64_zero",
    "uv_zero_equal",
    "count_257_zero",
    "odd_15x15_mixed~w0",
    "shape_7x131_c64_mixed~w0",
    "planes_six~w0",
    "pols_collapse_prior~w0",
    "odd_15x15_mixed",
    "shape_7x131_c64_mixed",
    "planes_six",
    "uv_f32_mixed",
    "odd_33x33_true",
]


def _part_call(name):
    """The :data:`XA_CALLS` call ``name``, its baselines multiplied (if need
    be) so that its kept samples per plane with one reach its entry's sample
    floor: ``_image_part``'s engine is the routing rule's, engine XA then."""
    base, _, zeroed = name.partition("~")
    call = cases.fold_case(base)
    v = cases.named(call.entry, call.args, call.kwargs)
    samples, planes = cases.kept_counts(call.entry, v)
    factor = -(-cases.XA_MIN_SAMPLES[call.entry] * planes // samples)
    if factor > 1:
        spec = cases.FOLD_CASES[base] | {"n_baseline": v["uvw"].shape[1] * factor}
        call = cases.synth(**spec, seed=zlib.crc32(f"{base} x{factor}".encode()))
    if zeroed:
        call.values["uvw"][..., 2] *= 0.0
    return call


@cache
def _part_bits(name):
    """``(image, normalization)`` of ``xa_twin`` on ``_part_call(name)``."""
    call = _part_call(name)
    with np.errstate(all="ignore"):
        twin.xa_twin(call.entry, *call.args, **call.kwargs)
    return _outputs(call)


@pytest.mark.parametrize("name", PART_CASES)
def test_image_parts_cutting_row_classes_are_the_whole_call(fast, name):
    """DESIGN 9.2 item 5: ``_image_part`` by rows (the routing rule's engine
    XA on the folding cases at their sample floor, its classes those of the
    whole grid), the part at row 0 writing the normalization and the
    instruction set alternating, is the whole call."""
    expected = _part_bits(name)
    n_l = expected[0].shape[3]
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    call = _part_call(name)
    v = cases.named(call.entry, call.args, call.kwargs)
    assert cases.expected_path(call) == "X"
    assert cases.kept_counts(call.entry, v)[0] <= 600  # the corpus's size rule
    for partition in _partitions(n_l, rng):
        call = _part_call(name)
        for i, (r0, r1) in enumerate(partition):
            isa = ISAS[i % 2] if fast.ISA == "avx2" else "best"
            part = call.replace(processing_function_threads=1 + i % 3)
            with np.errstate(all="ignore"):
                path = fast._image_part(
                    part.entry,
                    *part.args,
                    rows=(r0, r1),
                    write_normalization=i == 0,
                    isa=isa,
                    **part.kwargs,
                )
            assert path == "X", (partition, i)
        _assert_bits(call, expected, partition)


@pytest.mark.parametrize("name", ["even_64x64_zero", "odd_33x33_true"])
def test_an_engine_xa_part_writes_only_its_rows(fast, name):
    image, _ = _part_bits(name)
    call = _part_call(name)
    prior = call.values["image"].copy()
    normalization = call.values["normalization"].copy()
    with np.errstate(all="ignore"):
        path = fast._image_part(call.entry, *call.args, rows=(8, 18), **call.kwargs)
    assert path == "X"
    got = call.values["image"]
    assert same_bits(call.values["normalization"], normalization)
    assert same_bits(got[..., 8:18, :], image[..., 8:18, :])
    assert same_bits(got[..., :8, :], prior[..., :8, :])
    assert same_bits(got[..., 18:, :], prior[..., 18:, :])
