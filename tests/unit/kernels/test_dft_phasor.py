"""Tests of ``cuda/dft_phasor.cuh``, the phasors of the exact direct Fourier
transform kernels (``dft=gpu``, ``dft_image=gpu``) in one copy.

* Its text keeps the rules of the exact kernels: the reference's constants as
  the same decimal literals; the bits of a number only through the prelude's
  ``bits_of``/``of_bits``, ``|x|`` as its ``abs_t``; it needs
  ``cuda/exact_fp.cuh`` before it. (``test_ptx_audit`` audits its PTX.)
* On a device, ``Device.module`` compiles a probe of every routine
  (``ptx_audit.DFT_PHASOR_PROBE``) after the tuple of preludes
  ``("exact_fp.cuh", "dft_phasor.cuh")`` and keeps it under that tuple's key.
* G1 and G2 give the reference's ``cos_sin_turns`` bit for bit (as uint64) on
  2^18 finite turns of eight classes (wide and tiny magnitudes, G2's fallback
  edge at 2^48 and the round-to-integer limit at 2^51, from which the
  reference reduces with reduce_turns (main #480), multiples of 1/8 that
  are ties of both roundings, the neighbours of quarter turns, subnormals,
  signed zeros); infinite and NaN turns give NaN in both.
* ``dmul_emu`` (and ``mulx<true>``) is ``__dmul_rn`` (``mulx<false>``) bit for
  bit on 2^20 operand pairs of each of seven classes (random wide and unit
  ranges, short significands whose products are ties, products near underflow
  and overflow) and on every pair of 15 special values, and NumPy's product
  wherever that is not NaN. Each call reports the branch it took: the integer
  pipe exactly where the operands are normal and the product's exponent is
  normal (:func:`_emulated`), which every class has some pairs of.

Without CuPy or a device the device tests skip.
"""

import importlib.resources
import re
from pathlib import Path

import numpy as np
import pytest
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform_cpp._direct_fourier_transform_ext import (
    cos_sin_turns,
)

from astroviper._kernels.gpu import _runtime
from tests.unit.kernels import ptx_audit

CUDA = importlib.resources.files("astroviper._kernels.gpu").joinpath("cuda")
REFERENCE = (
    Path(__file__).parents[3] / "src/astroviper/processing_functions/imaging"
    "/gridders/direct_fourier_transform_cpp/src/direct_fourier_transform.cpp"
)
NAMES = ("dft_phasor_probe",)
TURNS = 1 << 18
PAIRS = 1 << 20


def _code(text):
    """``text`` without its ``//`` comments."""
    return re.sub(r"//[^\n]*", "", text)


def test_the_header_keeps_the_rules_of_the_exact_kernels():
    text = CUDA.joinpath("dft_phasor.cuh").read_text(encoding="utf-8")
    code = _code(text)
    for name in (
        "fabs",
        "__double_as_longlong",
        "__longlong_as_double",
        "__double2hiint",
        "__double2loint",
        "__hiloint2double",
        "fma",
        "getenv",
    ):
        assert name not in code, name
    assert "bits_of(" in code and "of_bits(" in code and "abs_t(" in code
    assert "#ifndef ASTROVIPER_EXACT_FP_CUH\n#error " in text
    assert code.count("namespace dft_phasor {") == 1


def test_the_constants_are_the_references_literals():
    if not REFERENCE.is_file():
        pytest.skip(f"no reference source at {REFERENCE}")
    pattern = re.compile(
        r"^constexpr double k(?:TwoPi|RoundMagic|Sin\d|Cos\d) = .*;$", re.M
    )
    lines = pattern.findall(REFERENCE.read_text(encoding="utf-8"))
    header = CUDA.joinpath("dft_phasor.cuh").read_text(encoding="utf-8")
    assert len(lines) == 14
    for line in lines:
        assert header.count(f"\n{line}\n") == 1, line


@pytest.fixture(scope="module")
def device():
    try:
        return _runtime.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


@pytest.fixture(scope="module")
def probe(device):
    """The probe kernel, served as a source of ``cuda/`` composed by
    ``module_source``'s rule and compiled by ``Device.module`` after the tuple
    of preludes."""
    real = _runtime.module_source

    def source(name, prelude=None):
        if name != "dft_phasor_probe":
            return real(name, prelude)
        assert prelude == ptx_audit.DFT_PRELUDES
        return ptx_audit.with_prelude(
            ptx_audit.DFT_PHASOR_PROBE, "dft_phasor_probe.cu", prelude
        )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_runtime, "module_source", source)
        functions = device.module(NAMES[0], NAMES, prelude=ptx_audit.DFT_PRELUDES)
    return functions[NAMES[0]]


def _run(device, probe, t=None, a=None, b=None):
    """``(cs, p, emulated)`` of the probe: the (n_t, 4) G1 and G2 cosines and
    sines of the turns ``t``, the (n_p, 3) products of ``a`` and ``b``, and
    the (n_p,) branches of the first two products (bit 0 ``dmul_emu``'s, bit
    1 ``mulx<true>``'s: set where the integer pipe formed it)."""
    one = np.zeros(1)
    t = one[:0] if t is None else t
    a, b = (one[:0], one[:0]) if a is None else (a, b)
    n_t, n_p = t.size, a.size
    n = max(n_t, n_p)
    cp = device.cp
    with cp.cuda.Device(device.id):
        d_t, d_a, d_b = (cp.asarray(x if x.size else one) for x in (t, a, b))
        cs = cp.zeros((max(n_t, 1), 4))
        p = cp.zeros((max(n_p, 1), 3))
        emulated = cp.full(max(n_p, 1), 4, dtype=cp.uint32)  # bit 2: not written
        args = (d_t, np.int64(n_t), cs, d_a, d_b, np.int64(n_p), p, emulated)
        probe(((n + 255) // 256,), (256,), args)
        return cs.get()[:n_t], p.get()[:n_p], emulated.get()[:n_p]


def test_device_module_keys_the_tuple_of_preludes(device, probe):
    key = (NAMES[0], NAMES, False)
    assert key + (ptx_audit.DFT_PRELUDES,) in device._modules
    assert key not in device._modules
    assert key + ("exact_fp.cuh",) not in device._modules
    # kept: a second request compiles nothing (the source it would read is
    # not a file of cuda/)
    again = device.module(NAMES[0], NAMES, prelude=ptx_audit.DFT_PRELUDES)
    assert again[NAMES[0]] is probe


def _turn_classes():
    """Eight classes of 2^15 finite turns each (2^18 in all)."""
    rng = np.random.default_rng(20261119)
    n = TURNS // 8
    quarters = rng.integers(-4000, 4000, n).astype(np.float64) / 4.0
    up = rng.random(n) < 0.5
    classes = {
        "unit": rng.uniform(-4.0, 4.0, n),
        "wide": rng.uniform(-1e7, 1e7, n),
        "magnitudes": np.ldexp(rng.uniform(-1.0, 1.0, n), rng.integers(-60, 48, n)),
        # G2's fallback at 2^48, round_to_integer's limit at 2^51, integers
        "large": np.ldexp(rng.uniform(-1.0, 1.0, n), rng.integers(47, 54, n)),
        # multiples of 1/8: ties of the rounding to an integer and to a quarter
        "eighths": rng.integers(-(1 << 40), 1 << 40, n).astype(np.float64) / 8.0,
        "small_eighths": rng.integers(-1000, 1000, n).astype(np.float64) / 8.0,
        "next_to_quarters": np.where(
            up, np.nextafter(quarters, np.inf), np.nextafter(quarters, -np.inf)
        ),
        "tiny": np.ldexp(rng.uniform(-1.0, 1.0, n), rng.integers(-1074, -1000, n)),
    }
    big = np.finfo(np.float64).max
    specials = [0.0, -0.0, 0.125, -0.125, 0.25, -0.25, 0.375, -0.375, 0.5, -0.5]
    specials += [0.75, -0.75, 1.5, -1.5, 2.5, -2.5, 2.0**48, -(2.0**48)]
    specials += [np.nextafter(2.0**48, 0.0), 2.0**48 - 0.25, 2.0**48 + 0.5]
    specials += [2.0**51, -(2.0**51), 2.0**52 + 1.0, 2.0**53, 1e300, -1e300]
    specials += [big, -big, 5e-324, -5e-324, 2.2250738585072014e-308]
    classes["tiny"][: len(specials)] = specials
    return classes


def test_g1_and_g2_are_the_references_cos_sin_turns(device, probe):
    classes = _turn_classes()
    t = np.concatenate(list(classes.values()))
    assert t.size == TURNS and np.isfinite(t).all()
    cs, _, _ = _run(device, probe, t=t)
    want_c, want_s = cos_sin_turns(t)
    want = np.stack([want_c, want_s], axis=1).view(np.uint64)
    g1, g2 = cs[:, :2].copy().view(np.uint64), cs[:, 2:].copy().view(np.uint64)
    differ = {}
    start = 0
    for name, part in classes.items():
        rows = slice(start, start + part.size)
        start += part.size
        differ[name] = (
            int((g1[rows] != want[rows]).any(axis=1).sum()),
            int((g2[rows] != want[rows]).any(axis=1).sum()),
        )
    assert differ == dict.fromkeys(classes, (0, 0))


def test_non_finite_turns_give_nan(device, probe):
    t = np.array([np.inf, -np.inf, np.nan])
    cs, _, _ = _run(device, probe, t=t)
    want_c, want_s = cos_sin_turns(t)
    assert np.isnan(cs).all() and np.isnan(want_c).all() and np.isnan(want_s).all()


def _random(rng, n, low, high):
    """``n`` doubles with random significands and signs, exponents in
    [low, high)."""
    exponents = rng.integers(low, high, n)
    return np.ldexp(1.0 + rng.random(n), exponents) * rng.choice([-1.0, 1.0], n)


def _short(rng, n, bits, low, high):
    """``n`` doubles of ``bits``-bit significands: the product of two needs
    2 ``bits`` bits, so its rounding is often a tie (or exact)."""
    significands = rng.integers(1 << (bits - 1), 1 << bits, n).astype(np.float64)
    exponents = rng.integers(low, high, n) - bits
    return np.ldexp(significands, exponents) * rng.choice([-1.0, 1.0], n)


SPECIALS = [0.0, -0.0, 5e-324, -3e-310, np.inf, -np.inf, np.nan, 1.0, -1.0]
SPECIALS += [2.0**1023, 2.0**-1022, float(np.finfo(np.float64).max)]
SPECIALS += [2.2250738585072014e-308, 0.5, 3.0]


def _operands(name):
    """``(a, b)``: the operand pairs of the class ``name``."""
    rng = np.random.default_rng(list(PRODUCT_CLASSES).index(name) + 20261120)
    n = PAIRS
    if name == "random_wide":
        return _random(rng, n, -500, 500), _random(rng, n, -500, 500)
    if name == "random_unit":
        return _random(rng, n, -3, 3), _random(rng, n, -60, 2)
    if name == "ties_27bit":
        return _short(rng, n, 27, -20, 20), _short(rng, n, 27, -20, 20)
    if name == "ties_26_28bit":
        return _short(rng, n, 26, -20, 20), _short(rng, n, 28, -20, 20)
    if name == "ties_53_1bit":
        last = np.ldexp(rng.integers(1, 8, n).astype(np.float64), -52)
        return _random(rng, n, -5, 5), 1.0 + last
    if name == "near_underflow":
        return _random(rng, n, -1022, -1000), _random(rng, n, -60, 10)
    if name == "near_overflow":
        return _random(rng, n, 1000, 1023), _random(rng, n, -10, 40)
    a, b = np.meshgrid(np.array(SPECIALS), np.array(SPECIALS))
    return a.ravel(), b.ravel()


PRODUCT_CLASSES = (
    "random_wide",
    "random_unit",
    "ties_27bit",
    "ties_26_28bit",
    "ties_53_1bit",
    "near_underflow",
    "near_overflow",
    "specials",
)


def _emulated(a, b):
    """Where ``dmul_emu`` forms the product itself: normal operands whose
    product's exponent is normal (its other operands go to ``__dmul_rn``)."""
    ea = (a.view(np.uint64) >> np.uint64(52)).astype(np.int64) & 0x7FF
    eb = (b.view(np.uint64) >> np.uint64(52)).astype(np.int64) & 0x7FF
    e = ea + eb - 1023
    return (ea >= 1) & (ea <= 2046) & (eb >= 1) & (eb <= 2046) & (e >= 1) & (e <= 2044)


@pytest.mark.parametrize("name", PRODUCT_CLASSES)
def test_dmul_emu_is_dmul_rn(device, probe, name):
    a, b = _operands(name)
    assert a.size == (PAIRS if name != "specials" else len(SPECIALS) ** 2)
    emulated = _emulated(a, b)
    assert emulated.any()
    if name in ("near_underflow", "near_overflow", "specials"):
        assert not emulated.all()
    _, p, took = _run(device, probe, a=a, b=b)
    assert int((took > 3).sum()) == 0  # every pair written
    # the branch each call took: the integer pipe exactly where expected
    by_emu, by_mulx = (took & 1) == 1, (took & 2) == 2
    assert int((by_emu != emulated).sum()) == 0  # dmul_emu
    assert int((by_mulx != emulated).sum()) == 0  # mulx<true>
    bits = p.copy().view(np.uint64)
    rn = bits[:, 2]
    assert int((bits[:, 0] != rn).sum()) == 0  # dmul_emu
    assert int((bits[:, 1] != rn).sum()) == 0  # mulx<true>
    with np.errstate(all="ignore"):
        numpy = (a * b).view(np.uint64)
    number = ~np.isnan(p[:, 2])
    assert int((numpy[number] != rn[number]).sum()) == 0
