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
"""

import zlib
from functools import cache

import numpy as np
import pytest

from astroviper.processing_functions.imaging.gridders.direct_fourier_transform_cpp import (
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
    prior, pol_map = call.values["image"], call.values["pol_map"]
    oracle = _oracle(name, kernel_n_minus_one)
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
    assert path == ("I" if name in ENGINE_I else "X")
    l, m = call.values["l"], call.values["m"]
    factor = cases.fold_factor(l, m)
    assert (factor >= cases.FOLD_MIN) == (path == "X")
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
    """``fold_factor`` is ``decide``'s ``"F"`` bit for bit on every case of
    both corpora, and ``expected_path`` declines exactly the declines."""
    pytest.importorskip(
        "astroviper._kernels.fast.dft_image._dft_image_fast_ext",
        reason="fast DFT imager module not built",
    )
    from astroviper._kernels.fast import dft_image as fast

    calls = [cases.fold_case(n) for n in FOLD] + [cases.case(n) for n in cases.CORPUS]
    for call in calls:
        _, info = fast.decide(call.entry, *call.args, **call.kwargs)
        assert info["F"] == cases.fold_factor(call.values["l"], call.values["m"])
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
