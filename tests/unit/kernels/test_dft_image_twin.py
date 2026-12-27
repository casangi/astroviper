"""Tests of the shared DFT imager corpus, twin and oracle (tests only).

The reference is the extension module's entry, never the shim (which a
routing plugin may rebind). Small inputs only (``dft_image_cases``).

* Twin fidelity: ``ir_twin(small_angle="R")`` is the reference binding, bit
  for bit (uint views of the image and the normalization), on every corpus
  case. Every bitwise test of ``dft_image=fast`` and ``dft_image=gpu``
  against the twin rests on it.
* ``ir_twin("P")`` and ``ir_twin("full")`` are the reference on every element
  that no small-angle term reached: the whole image of every call without a
  w != 0 sample (w = 0, as the memo images), and every full-phase term.
* The corpus is what it claims: in the shared domain, within the size
  rules, deterministic, and each w kind on the reference's paths it names.
* The decline corpus: the predicate's reason for each call, and what the
  reference does with it (raises the type and message, converts to the
  values' result, runs); the range predicate is the rounded sum; the subset
  rule.
* The oracle: the reference and both twins meet the bound C-I4 against it,
  with exact and with the kernel's n - 1, and a twin whose small-angle
  series is cut to first order, or one perturbed element, does not.
"""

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
#: The image shapes larger than 64 x 64 that the corpus may hold.
LARGE_SHAPES = {(7, 131), (81, 79), (17, 200)}
ERRORS = {"RuntimeError": RuntimeError, "TypeError": TypeError}


def _run(call, function):
    with np.errstate(all="ignore"):
        call.run(function)
    return call.values["image"], call.values["normalization"]


def _reference(call):
    return _run(call, getattr(reference, call.entry))


def _twin(call, small_angle):
    with np.errstate(all="ignore"):
        mask = twin.ir_twin(
            call.entry, *call.args, small_angle=small_angle, **call.kwargs
        )
    return call.values["image"], call.values["normalization"], mask


def _words(array):
    array = np.ascontiguousarray(array)
    parts = (array.real, array.imag) if array.dtype.kind == "c" else (array,)
    return [np.ascontiguousarray(p).view(f"u{p.dtype.itemsize}") for p in parts]


def _differs(a, b):
    """Per element, whether any part of ``a`` and ``b`` differs in its bits."""
    return np.logical_or.reduce(
        [x != y for x, y in zip(_words(a), _words(b), strict=True)]
    )


def _paths(call):
    return twin.w_paths(call.entry, *call.args, **call.kwargs)


# ------------------------------------------------------------------ corpus
@pytest.mark.parametrize("name", sorted(cases.CORPUS))
def test_the_corpus_is_in_the_domain_small_and_deterministic(name):
    call = cases.case(name)
    assert call.reason() is None
    image, weight = call.values["image"], call.values["weight"]
    samples = np.prod(weight.shape[:3])
    assert samples <= 600
    assert image.shape[3] * image.shape[4] <= 64 * 64 or image.shape[3:] in LARGE_SHAPES
    assert samples * image.shape[3] * image.shape[4] <= 1e7  # oracle terms
    again = cases.case(name)
    assert (
        len(again.args) == len(call.args) and again.kwargs.keys() == call.kwargs.keys()
    )
    for key, value in call.values.items():
        if isinstance(value, np.ndarray):
            assert same_bits(value, again.values[key]), key
        else:
            assert value == again.values[key], key


#: Cases whose edits change the paths their w kind gives.
PATH_KINDS = {"no_valid_sample": "none", "w_signed_zero_subnormal": "zero_and_small"}


@pytest.mark.parametrize("name", sorted(cases.CORPUS))
def test_each_w_kind_takes_the_reference_paths_it_names(name):
    call = cases.case(name)
    (zero, small, full), mixed = _paths(call)
    kind = PATH_KINDS.get(name, cases.CORPUS[name].get("w", "small"))
    if kind == "none":
        assert zero == small == full == 0
    elif kind == "zero":
        assert small == full == 0
    elif kind == "zero_and_small":
        assert zero > 0 and small > 0 and full == 0
    elif kind == "small":
        assert small > 0 and full == 0
    elif kind == "large":
        assert full > 0 and small == 0
    elif kind == "mixed":
        assert zero > 0 and small > 0 and full > 0
        l, m = call.values["l"], call.values["m"]
        if np.ptp(cases.tile_max(cases.direction_n(l, m)[1])) > 0:
            assert mixed > 0  # a sample whose tiles take both branches
    else:
        assert kind == "true"


# ----------------------------------------------------------------- the twin
@pytest.mark.parametrize("name", sorted(cases.CORPUS))
def test_the_twin_is_the_reference_bit_for_bit(name):
    expected_image, expected_normalization = _reference(cases.case(name))
    image, normalization, mask = _twin(cases.case(name), "R")
    differ = _differs(image, expected_image)
    assert not differ.any(), f"{differ.sum()} of {differ.size} image elements differ"
    assert same_bits(normalization, expected_normalization)
    assert mask.any() == (_paths(cases.case(name))[0][1] > 0)


@pytest.mark.parametrize("mode", ["P", "full"])
@pytest.mark.parametrize("name", sorted(cases.CORPUS))
def test_the_modes_are_the_reference_where_no_small_angle_term_reached(name, mode):
    expected_image, expected_normalization = _reference(cases.case(name))
    image, normalization, mask = _twin(cases.case(name), mode)
    assert same_bits(normalization, expected_normalization)
    (_, small, _), _ = _paths(cases.case(name))
    assert mask.any() == (small > 0)  # none at all when no kept sample has w != 0
    differ = _differs(image, expected_image) & ~mask
    assert not differ.any(), f"{differ.sum()} elements off the small-angle tiles differ"


# ----------------------------------------------------------------- declines
@pytest.mark.parametrize("name", sorted(cases.DECLINES))
def test_each_decline_has_its_reason_and_the_reference_does_what_its_label_says(name):
    call, d = cases.decline(name)
    assert d.reason in cases.REASONS and d.label in cases.LABELS
    assert call.reason() == d.reason
    function = getattr(reference, call.entry)
    if d.label == cases.CRASHES:  # none since main's #479 (n_m = 0 runs): never run
        assert d.reason == cases.EMPTY and call.values["image"].shape[4] == 0
    elif d.label == cases.RAISES:
        error, message = d.error
        with pytest.raises(ERRORS[error], match=message):
            call.run(function)
    elif d.label == cases.CONVERTS:
        image, normalization = _run(call, function)
        expected_image, expected_normalization = _reference(cases.decline_base(d.entry))
        assert same_bits(image, expected_image) and same_bits(
            normalization, expected_normalization
        )
    else:  # it runs: outside the domain, or with an output aliasing an argument
        before = call.values["normalization"].copy()
        _run(call, function)
        if d.reason == cases.EMPTY:  # n_l or n_m = 0: the normalization alone
            assert not same_bits(call.values["normalization"], before)


def test_the_range_predicate_is_the_rounded_sum_of_the_scaled_coordinates():
    """(|u| + |v|) + |w| < 2^50 in double precision: the boundary, the
    largest double below it, and a sum that only its rounding takes to it."""
    base = cases.decline_base()

    def reason(u, v, w):
        uvw = base.values["uvw"].copy()
        uvw[0, 0] = (u, v, w)
        return base.replace(uvw=uvw, frequency_coord=np.full(2, cases.C)).reason()

    assert reason(2.0**49, 2.0**48, 2.0**48) == cases.RANGE
    assert reason(-(2.0**50), 0.0, 0.0) == cases.RANGE
    assert reason(2.0**50 - 2.0**-3, 0.0, 0.0) is None
    assert reason(2.0**49, 2.0**48, 2.0**48 - 2.0**-4) == cases.RANGE  # rounds to 2^50
    assert reason(2.0**50 - 2.0**-3, 2.0**-5, 2.0**-5) is None  # added left to right
    assert reason(2.0**49, 2.0**48, 2.0**47) is None
    assert reason(np.nan, 0.0, 0.0) is None  # a row with a NaN is not kept
    uvw = base.values["uvw"].copy()
    uvw[0, 0, 2] = np.nan
    assert base.replace(uvw=uvw).reason() is None
    assert cases.RANGE_LIMIT == 2.0**50 and cases.SUM_LIMIT == 2.0**1000


def test_collect_samples_stores_the_componentwise_products():
    """(re w, im w) as ``std::complex<double> * double`` forms them, not
    NumPy's complex product (which promotes w to w + 0i): the signs of zero
    and the NaN of 0 * inf (a skipped polarization) are the reference's."""
    call = cases.decline_base()
    vis, weight = call.values["vis_data"], call.values["weight"]
    vis[0, 0, 0, :2] = complex(1.0, -0.0), complex(-0.0, 2.0)
    weight[0, 0, 0, :2] = 2.0, 0.5
    vis[0, 1, 0, :] = complex(0.0, 1.0)
    weight[0, 1, 0, :] = np.inf, 1.0, 1.0, 1.0
    v = cases.named(call.entry, call.args, call.kwargs)
    samples = twin.collect_samples(call.entry, v, v["normalization"].copy())
    assert np.array_equal(
        samples.values[0, :2].view(np.uint64),
        np.array([[2.0, -0.0], [-0.0, 1.0]]).view(np.uint64),
    )
    assert samples.values[2, 0].tolist() == [0.0, 0.0]  # 0 * inf: not valid, +0 stored
    assert samples.values[2, 1].tolist() == [0.0, 1.0]


def test_check_subset():
    taken = cases.case("complex128_small")
    for fast, gpu in [("I", "gpu"), ("X", "gpu"), ("I", "routed"), ("I", None)]:
        cases.check_subset(taken, fast=fast, gpu=gpu)
    cases.check_subset(taken, fast="declined", gpu="declined")  # an allocation decline
    with pytest.raises(AssertionError, match="fast declined"):
        cases.check_subset(taken, fast="declined", gpu="gpu")
    outside, _ = cases.decline("weight_inf")
    cases.check_subset(outside, fast="declined", gpu="declined")
    cases.check_subset(outside, fast="declined", gpu="routed")
    for fast, gpu in [("I", None), (None, "gpu"), ("X", "declined")]:
        with pytest.raises(AssertionError, match="outside the domain"):
            cases.check_subset(outside, fast=fast, gpu=gpu)


# ------------------------------------------------------------------ oracle
ORACLE_CASES = [
    "complex128_small",
    "complex128_large",
    "complex128_mixed",
    "complex64_mixed",
    "float32_large",
    "float64_zero",
    "uv_float64_mixed",
    "uv_float32_true",
    "pol6_repeated",
    "pol_partial",
    "planes_2x3",
    "values_subnormal",
    "turns_6e6",
    "wide_field",
    "near_horizon",
    "shape_33x17",
]


def _excess(name, image, kernel_n_minus_one=False):
    """max |I - I_oracle| / bound over the elements and parts of the corpus
    case ``name``'s result ``image`` (> 1: it fails C-I4)."""
    c = cases.case(name)
    prior = c.values["image"].copy()
    oracle = oracles_image.image(
        c.entry, *c.args, kernel_n_minus_one=kernel_n_minus_one, **c.kwargs
    )
    pol_map = c.values["pol_map"]
    want = oracles_image.expected(oracle, prior, pol_map)
    bound = oracles_image.ir_bound(oracle, prior, pol_map, prior.dtype)
    parts = (image.real, image.imag) if image.dtype.kind == "c" else (image,)
    worst = 0.0
    for got, exact, limit in zip(parts, want, bound, strict=False):
        error = np.abs(got.astype(oracles.LONG) - exact).astype(np.float64)
        assert np.all(error[limit == 0] == 0)  # untouched elements keep the prior
        written = limit > 0
        if written.any():
            worst = max(worst, float(np.max(error[written] / limit[written])))
    return worst


@needs_oracle
@pytest.mark.parametrize("kernel_n_minus_one", [False, True])
@pytest.mark.parametrize("name", ORACLE_CASES)
def test_the_reference_and_the_twins_meet_the_bound(name, kernel_n_minus_one):
    for label, run in [
        ("reference", _reference),
        ("R", lambda c: _twin(c, "R")[:2]),
        ("P", lambda c: _twin(c, "P")[:2]),
        ("full", lambda c: _twin(c, "full")[:2]),
    ]:
        image, _ = run(cases.case(name))
        excess = _excess(name, image, kernel_n_minus_one)
        assert excess <= 1.0, f"{label}: {excess:.3g} of the bound"


@needs_oracle
def test_the_bound_catches_a_cut_series_and_a_perturbed_element(monkeypatch):
    image, _ = _reference(cases.case("complex128_small"))
    assert _excess("complex128_small", image) <= 1.0
    perturbed = image.copy()
    perturbed[0, 0, 1, 3, 4] += 1.0e-9 * np.abs(image).max()
    assert _excess("complex128_small", perturbed) > 1.0

    def first_order(x):  # cos x = 1, sin x = x: the series cut after its first term
        return np.ones_like(x), x

    monkeypatch.setattr(twin, "cos_sin_of_small_angle", first_order)
    image, _, mask = _twin(cases.case("complex128_small"), "R")
    assert mask.all()
    assert _excess("complex128_small", image) > 1.0
