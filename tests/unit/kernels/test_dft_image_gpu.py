"""Tests of ``dft_image=gpu`` (``astroviper._kernels.gpu.dft_image``).

Its contract: ``image`` and ``normalization`` byte for byte as the fast
imager's engine IR leaves them, which is ``dft_image_twin.ir_twin(...,
small_angle="P")`` (C-I3 of the fast imager), and the reference's results and
exceptions for every call that the shared predicate
(``dft_image_cases.decline_reason``) declines.

* **Phasors** (on a device). ``_cos_sin_turns(t, "g1")`` and ``(t, "g2")``
  (the pixel kernel's cos/sin of turns) give the reference's
  ``cos_sin_turns`` bit for bit on 2^18 finite turns of eight classes
  (``test_dft_phasor``'s); the core of path 1 (``_core_turns``, with and
  without dmul_emu) gives it on 2^18 turns of |t| <= 1/8, signed zeros,
  subnormals and the bounds included. The device's tile test (``_paths``) is
  the reference's on the corpus cases of mixed w and odd shapes; the host's
  pixel list is tile-major in the reference's tiles, and its n, n - 1 and
  tile maxima are the reference's bits.
* **Source.** No truncated expansion in ``cuda/dft_image.cu`` or
  ``cuda/dft_phasor.cuh``: no series constant (1/6, 1/24, 1/120, 1/720, -0.5,
  in any spelling), no small-angle function; the only polynomials are the
  Cephes trees of ``cos_sin_of_turns``, and the core's are ``cos_sin_g1``'s
  line for line; the tile test's 2^-7 is the reference's ``kSmallAngle``;
  bits only through the prelude; no environment read anywhere in the new
  files; ``--fmad=false``. The PTX of every kernel the module compiles
  passes the audit at compute_75, 86, 100 and 120.
* **Bitwise grid** (on a device): every case of the shared corpus
  (``dft_image_cases.CORPUS``) through ``bind(entry, gpu_min_size=0)`` equals
  ``ir_twin(small_angle="P")`` in the bytes of both outputs at G1 and G2 with
  the products on the FP64 pipe (EMU 0), on the integer pipe (EMU 15) and as
  "auto" chooses; a case of every kernel kind (complex, real and uv images,
  one to four chains, every path) at every EMU mask; launches of one, five
  and 4096 samples, bands of 4 and 8 rows.
* **A memo-shaped medium case**: 80 x 80 pixels, 4 polarizations, true w,
  the default launch plan (600 rows, the test limit, for the memo's 13,500).
* **Without the fast imager** (a subprocess that blocks it):
  ``available()`` is false, and ``check_environment()``, ``prewarm_call()``
  and the first call raise ``RuntimeError`` naming ``_dft_image_fast_ext``,
  having written nothing.
* **Options and routes**: invalid options raise from ``bind``, naming them;
  a call below the floor's shape bound runs IR without asking ``decide``; a
  call below it by its kept samples runs IR; a keyword that is not the
  reference's is declined, and the reference raises its ``TypeError``.

Until the fast imager is built (lane L9 S1), :class:`TwinFast` stands in for
it: its ``decide`` is the shared predicate, its ``_pack`` the twin's
``collect_samples`` and its ``_image_part`` the twin in mode P, so that the
GPU's own arithmetic is checked against IR's oracle. Once
``astroviper._kernels.fast.dft_image`` is importable, the fixture uses it.
"""

import importlib
import importlib.resources
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform_cpp._direct_fourier_transform_ext import (
    cos_sin_turns,
)

from astroviper._kernels.gpu import _runtime
from astroviper._kernels.gpu import dft_image as gpu
from tests.unit.kernels import dft_image_cases as cases
from tests.unit.kernels import dft_image_twin as twin
from tests.unit.kernels import ptx_audit
from tests.unit.kernels import test_dft_phasor as phasor_tests

CUDA = importlib.resources.files("astroviper._kernels.gpu").joinpath("cuda")
REFERENCE = (
    Path(__file__).parents[3] / "src/astroviper/processing_functions/imaging"
    "/gridders/direct_fourier_transform_cpp/src/direct_fourier_transform.cpp"
)


# ---------------------------------------------------------------------------------------------- fixtures
class TwinFast:
    """A stand-in for ``astroviper._kernels.fast.dft_image`` (its private
    entries that ``dft_image=gpu`` calls) until that module is built: the
    shared predicate, the twin's ``collect_samples`` and the twin in mode P.
    It records the entries called."""

    DECLINED = "declined"
    SMALL_ANGLE = "P"
    ISA = "generic"

    def __init__(self):
        self.calls = []

    def decide(self, entry, *args, engine="auto", **kwargs):
        self.calls.append(("decide", entry, engine))
        reason = cases.decline_reason(entry, *args, **kwargs)
        if reason is not None:
            return self.DECLINED, {"reason": reason}
        v = cases.named(entry, args, kwargs)
        samples = twin.collect_samples(entry, v, v["normalization"].copy())
        return "I", {"engine": "I", "samples": int(samples.plane_start[-1])}

    def _pack(self, entry, *args, write_normalization=True, **kwargs):
        self.calls.append(("_pack", entry, write_normalization))
        v = cases.named(entry, args, kwargs)
        normalization = v["normalization"]
        if not write_normalization:
            normalization = normalization.copy()
        return tuple(twin.collect_samples(entry, v, normalization))

    def _image_part(
        self,
        entry,
        *args,
        rows,
        write_normalization=False,
        engine="auto",
        isa="best",
        **kwargs,
    ):
        self.calls.append(
            ("_image_part", entry, rows, write_normalization, engine, isa)
        )
        if cases.decline_reason(entry, *args, **kwargs) is not None:
            return self.DECLINED
        r0, r1 = rows
        assert r0 % 4 == 0
        v = cases.named(entry, args, kwargs)
        work = v | {
            "image": v["image"].copy(),
            "normalization": v["normalization"].copy(),
        }
        twin.ir_twin(entry, small_angle="P", **work)
        np.copyto(v["image"][..., r0:r1, :], work["image"][..., r0:r1, :])
        if write_normalization:
            np.copyto(v["normalization"], work["normalization"])
        return "I"


def _real_fast():
    try:
        return importlib.import_module(gpu._FAST)
    except ImportError:
        return None


@pytest.fixture
def fast(monkeypatch):
    """The fast imager that ``dft_image=gpu`` calls: the built one, else
    :class:`TwinFast`."""
    module = _real_fast() or TwinFast()
    monkeypatch.setattr(gpu, "_fast", lambda: module)
    return module


@pytest.fixture(scope="module")
def device():
    try:
        return _runtime.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


def _bits(array):
    return np.ascontiguousarray(array).reshape(-1).view(np.uint8)


def _differing(actual, expected):
    """The number of elements whose bytes differ."""
    item = expected.dtype.itemsize
    a = _bits(actual).reshape(-1, item)
    b = _bits(expected).reshape(-1, item)
    return int((a != b).any(axis=1).sum())


def _expected(call):
    """``ir_twin(small_angle="P")``'s image and normalization of ``call``,
    on copies."""
    copies = call.replace(
        image=call.values["image"].copy(),
        normalization=call.values["normalization"].copy(),
    )
    copies.run(lambda *a, **k: twin.ir_twin(call.entry, *a, small_angle="P", **k))
    return copies.values["image"], copies.values["normalization"]


def _check(call, **options):
    """Run ``call`` by ``bind(entry, gpu_min_size=0, **options)`` and compare
    both outputs' bytes with the twin's (mode P)."""
    image, normalization = _expected(call)
    call.run(gpu.bind(call.entry, gpu_min_size=0, **options))
    differ = (
        _differing(call.values["image"], image),
        _differing(call.values["normalization"], normalization),
    )
    assert differ == (0, 0), f"differing (image, normalization) elements: {differ}"


# ---------------------------------------------------------------------------------------------- phasors
@pytest.mark.parametrize("variant", ("g1", "g2"))
def test_cos_sin_turns_is_the_references(device, variant):
    classes = phasor_tests._turn_classes()
    t = np.concatenate(list(classes.values()))
    c, s = gpu._cos_sin_turns(t, variant)
    want_c, want_s = cos_sin_turns(t)
    got = np.stack([c, s], axis=1).view(np.uint64)
    want = np.stack([want_c, want_s], axis=1).view(np.uint64)
    differ, start = {}, 0
    for name, part in classes.items():
        rows = slice(start, start + part.size)
        start += part.size
        differ[name] = int((got[rows] != want[rows]).any(axis=1).sum())
    assert differ == dict.fromkeys(classes, 0)


def _small_turns():
    """2^18 turns with |t| <= 1/8: uniform at several scales, the path-1
    range |t| < 2^-7 / (2 pi), subnormals, signed zeros and the bounds."""
    rng = np.random.default_rng(20261120)
    n = 1 << 16
    t = np.concatenate(
        [
            rng.uniform(-0.125, 0.125, n),
            rng.uniform(-1.0, 1.0, n) * (2.0**-7 / (2 * np.pi)),
            np.ldexp(rng.uniform(-1.0, 1.0, n), rng.integers(-1074, -3, n)),
            np.ldexp(rng.uniform(-1.0, 1.0, n), rng.integers(-40, -10, n)),
        ]
    )
    specials = [0.0, -0.0, 5e-324, -5e-324, 2.2250738585072014e-308, 0.125, -0.125]
    specials += [np.nextafter(0.125, 0.0), 2.0**-7 / (2 * np.pi), -(2.0**-7)]
    t[: len(specials)] = specials
    return t


@pytest.mark.parametrize("emu", (False, True), ids=("fp64", "emu"))
def test_the_core_is_cos_sin_of_turns_on_small_turns(device, emu):
    t = _small_turns()
    c, s = gpu._core_turns(t, emu)
    want_c, want_s = cos_sin_turns(t)
    got = np.stack([c, s], axis=1).view(np.uint64)
    want = np.stack([want_c, want_s], axis=1).view(np.uint64)
    assert int((got != want).any(axis=1).sum()) == 0


def _reference_paths(call):
    """Per (kept sample, reference tile) the reference's w path (``cpp:378-382``)."""
    v = cases.named(call.entry, call.args, call.kwargs)
    samples = twin.collect_samples(call.entry, v, v["normalization"].copy())
    n_minus_one = cases.direction_n(v["l"], v["m"])[1]
    tiles = cases.reference_tiles(*n_minus_one.shape)
    tile_max = np.array([np.max(np.abs(n_minus_one[r, c])) for r, c in tiles])
    w = samples.w[:, None]
    small = np.abs(twin.TWO_PI * w) * tile_max[None, :] <= twin.SMALL_ANGLE
    return np.where(w == 0.0, 0, np.where(small, 1, 2)).astype(np.uint8)


@pytest.mark.parametrize(
    "name", [n for n in cases.CORPUS if "mixed" in n or "shape" in n]
)
def test_the_device_tile_test_is_the_references(device, fast, name):
    call = cases.case(name)
    got = gpu._paths(call.entry, *call.args, **call.kwargs)
    want = _reference_paths(call)
    assert got.shape == want.shape and np.array_equal(got, want)


@pytest.mark.parametrize(
    "r0, r1, n_m", [(0, 12, 10), (4, 13, 131), (8, 16, 200), (0, 1, 1), (0, 33, 65)]
)
def test_the_pixel_list_is_tile_major_in_the_references_tiles(r0, r1, n_m):
    i, j, tile = gpu._pixels(r0, r1, n_m)
    assert i.dtype == j.dtype == tile.dtype == np.int32
    assert sorted(zip(i.tolist(), j.tolist(), strict=True)) == [
        (a, b) for a in range(r0, r1) for b in range(n_m)
    ]
    band = [
        (rows, columns)
        for rows, columns in cases.reference_tiles(r1, n_m)
        if rows.start >= r0
    ]
    start = 0
    for index, (rows, columns) in enumerate(band):  # in the reference's unit order
        want = [
            (a, b)
            for a in range(rows.start, rows.stop)
            for b in range(columns.start, columns.stop)
        ]
        stop = start + len(want)
        assert (
            list(zip(i[start:stop].tolist(), j[start:stop].tolist(), strict=True))
            == want
        )
        assert (tile[start:stop] == index).all()
        start = stop
    assert start == i.size


@pytest.mark.parametrize(
    "name", ("shape_7x131", "shape_17x200", "near_horizon", "shape_1x1")
)
def test_the_geometry_is_the_references(name):
    l, m = (cases.case(name).values[k] for k in ("l", "m"))
    n, n_minus_one, tile_max = gpu._geometry(l, m)
    want_n, want_nm1 = cases.direction_n(l, m)
    assert np.array_equal(n.view(np.uint64), want_n.view(np.uint64))
    assert np.array_equal(n_minus_one.view(np.uint64), want_nm1.view(np.uint64))
    per_tile = [
        np.max(np.abs(want_nm1[r, c])) for r, c in cases.reference_tiles(*n.shape)
    ]
    assert np.array_equal(tile_max.reshape(-1), np.array(per_tile))


# ---------------------------------------------------------------------------------------------- source
def _code(text):
    """``text`` without its comments."""
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


def _sources():
    return {
        name: CUDA.joinpath(name).read_text(encoding="utf-8")
        for name in ("dft_image.cu", "dft_phasor.cuh")
    }


#: The coefficients of the reference's truncated small-angle series
#: (``cos_sin_of_small_angle``, ``cpp:84-88``), which no GPU source may hold.
SERIES = {-1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0, -0.5}


def _literals(code):
    """Every floating literal of ``code`` (decimal and hex), as doubles."""
    decimal = re.findall(r"(?<![\w.])(\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)", code)
    hexa = re.findall(r"0[xX][0-9a-fA-F.]+[pP][-+]?\d+", code)
    return [float(x) for x in decimal] + [float.fromhex(x) for x in hexa]


def test_no_truncated_expansion_in_the_cuda_sources():
    for name, text in _sources().items():
        code = _code(text)
        assert not re.search(r"small_angle|SmallAngle|K_M6|K_120|K_24|K_720", code), (
            name
        )
        for pattern in (r"\b720\b", r"\b120(\.0*)?\b", r"\b24(\.0*)?\b", r"/\s*6"):
            assert not re.search(pattern, code), (name, pattern)
        # cos_sin_of_turns' own "1 - 0.5 z" is G1's; the series' "-0.5 + z (...)" is not
        assert not re.search(r"-\s*0?\.5\b", code), name
        magnitudes = {abs(x) for x in _literals(code)}
        for value in SERIES - {-0.5}:
            assert abs(value) not in magnitudes, (name, value)


def _polynomial_lines(text, start, final):
    """The lines of the Cephes trees (``ps``, ``pc``) and the lines matching
    ``final`` (sin x, cos x) of the function that begins at ``start``, the
    products written ``mul(a, b)`` and the declarations dropped."""
    body = text[text.index(start) :]
    body = body[: body.index("\n}\n")]
    lines = []
    for line in body.splitlines():
        line = re.sub(
            r"^(const )?double ", "", re.sub(r"mulx<E>\(", "mul(", line.strip())
        )
        if re.match(r"p[sc] = ", line) or re.match(final, line):
            lines.append(line)
    return lines


def test_the_core_is_cos_sin_g1s_polynomial():
    sources = _sources()
    g1 = _polynomial_lines(
        sources["dft_phasor.cuh"], "void cos_sin_g1(", r"(sin|cos)_x = "
    )
    core = _polynomial_lines(
        sources["dft_image.cu"], "void core_cos_sin(", r"[sc] = add\("
    )
    renamed = [
        line.replace("sin_x = ", "s = ").replace("cos_x = ", "c = ") for line in g1
    ]
    assert len(core) == 12 and sorted(core) == sorted(renamed)
    assert "using namespace dft_phasor;" in sources["dft_image.cu"]


def test_the_tile_test_is_the_references():
    if not REFERENCE.is_file():
        pytest.skip(f"no reference source at {REFERENCE}")
    reference = REFERENCE.read_text(encoding="utf-8")
    (value,) = re.findall(r"constexpr double kSmallAngle = ([0-9.]+);", reference)
    code = _code(_sources()["dft_image.cu"])
    assert f"constexpr double kTileTest = {value};" in code
    assert code.count("kTileTest") == 2  # defined, and used by w_path only
    assert "if (w == 0.0) return 0;" in code
    assert "le(mul(abs_t(mul(dft_phasor::kTwoPi, w)), tile_max), kTileTest)" in code
    assert "std::abs(two_pi_w) * max_abs_n_minus_one <= kSmallAngle" in reference


def test_the_kernel_source_keeps_the_rules_of_the_exact_kernels():
    code = _code(_sources()["dft_image.cu"])
    for name in (
        "fabs",
        "__double_as_longlong",
        "__longlong_as_double",
        "__double2hiint",
        "__double2loint",
        "fma",
        "float",
        "__shared__",
        "atomic",
    ):
        assert name not in code, name
    assert "--fmad=false" in _runtime.OPTIONS
    assert gpu._PRELUDE == ptx_audit.DFT_PRELUDES


def test_no_environment_read_in_the_new_files():
    banned = ("os." + "environ", "get" + "env", "set" + "env", "put" + "env")
    files = [
        Path(gpu.__file__),
        Path(str(CUDA.joinpath("dft_image.cu"))),
        Path(__file__),
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        for name in banned:
            assert name not in text, (path.name, name)


def _audited():
    """Every kernel the module compiles for a call (each image kind, 1-4
    chains, G1 and G2, the EMU masks "auto" chooses and all of them at once)
    and its test kernels."""
    names = []
    for cplx, ncomp in ((True, 2), (False, 2), (False, 1)):
        for var in (1, 2):
            for emu in (0, 3, 6, 7, 15):
                names += gpu._image_names(cplx, ncomp, var, emu)
    names += [f"dft_image_axis<{v}>" for v in (1, 2)] + ["dft_image_paths"]
    names += [f"dft_image_cos_sin<{v}>" for v in (1, 2)]
    names += ["dft_image_core<false>", "dft_image_core<true>"]
    return tuple(dict.fromkeys(names))


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_kernels_pass_the_ptx_audit(arch):
    ptx = ptx_audit.module_ptx("dft_image", _audited(), arch, ptx_audit.DFT_PRELUDES)
    assert ptx_audit.violations(ptx, cvt=()) == []


# ---------------------------------------------------------------------------------------------- bitwise
#: The variants every corpus case runs at.
VARIANTS = ("g1,emu0", "g2,emu0", "g1,emu15", "g2,emu15", "auto")


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("name", list(cases.CORPUS))
def test_the_corpus_is_ir_bit_for_bit(device, fast, name, variant):
    _check(cases.case(name), _variant=variant)


#: A case of every kernel kind, each path among its terms.
KINDS = ("complex128_mixed", "float32_mixed", "uv_float64_mixed", "pol3", "pol2")


@pytest.mark.parametrize("emu", range(16))
@pytest.mark.parametrize("var", (1, 2))
@pytest.mark.parametrize("name", KINDS)
def test_every_emu_mask_is_ir_bit_for_bit(device, fast, name, var, emu):
    _check(cases.case(name), _variant=f"g{var},emu{emu}")


@pytest.mark.parametrize(
    "plan",
    [
        {"_block": 1},
        {"_block": 5},
        {"_block": 4096},
        {"_band_rows": 4},
        {"_band_rows": 8, "_block": 7},
    ],
    ids=lambda p: ",".join(f"{k}={v}" for k, v in p.items()),
)
@pytest.mark.parametrize(
    "name", ("planes_2x3", "shape_33x17", "uv_planes", "pol6_repeated")
)
def test_launch_plans_are_ir_bit_for_bit(device, fast, name, plan):
    _check(cases.case(name), **plan)


def test_a_memo_shaped_call_is_ir_bit_for_bit(device, fast):
    call = cases.synth(
        dtype="complex64",
        n_l=80,
        n_m=80,
        cell=1.0e-4,
        n_time=60,
        n_baseline=10,
        w="true",
        turns=40.0,
        seed=20261120,
    )
    stats = {}
    real = gpu.report_path

    def keep(kernel, path, **fields):
        stats.update(fields, path=path)
        real(kernel, path, **fields)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gpu, "report_path", keep)
        _check(call)
    assert stats["path"] == gpu.GPU and stats["samples"] == 600
    assert stats["pixels"] == 6400 and stats["planes"] == 1 and stats["bands"] == 1
    paths = twin.w_paths(call.entry, *call.args, **call.kwargs)[0]
    assert (paths[1:] > 0).all()  # small-angle and full-phase terms


@pytest.mark.parametrize("share", ("rows_4", 0.0, 0.3, 0.5, 1.0))
@pytest.mark.parametrize("name", ("shape_33x17", "pol_collapse", "planes_2x3"))
def test_a_shared_call_is_ir_bit_for_bit(device, fast, monkeypatch, name, share):
    call = cases.case(name)
    n_l = call.values["image"].shape[3]
    fraction = 4 / n_l if share == "rows_4" else share
    reports = []
    monkeypatch.setattr(gpu, "report_path", lambda k, p, **f: reports.append((p, f)))
    _check(call, _share=fraction, _cpu_isa="generic")
    ((path, fields),) = reports
    want = min(n_l, 4 * round(fraction * -(-n_l // 4)))
    assert path == gpu.GPU and fields["cpu_rows"] == n_l - want
    if isinstance(fast, TwinFast):
        parts = [c for c in fast.calls if c[0] == "_image_part"]
        if want < n_l:
            assert parts == [
                ("_image_part", call.entry, (want, n_l), False, "I", "generic")
            ]
        else:
            assert parts == []


# ---------------------------------------------------------------------------------------------- without fast
NO_FAST = r"""
import importlib.abc
import sys

import numpy as np


class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "astroviper._kernels.fast.dft_image" or name.startswith(
            "astroviper._kernels.fast.dft_image."
        ):
            raise ImportError(f"blocked: {name}")
        return None


sys.meta_path.insert(0, Block())
from astroviper._kernels.gpu import dft_image as gpu
from astroviper._kernels.gpu import prewarm

print("available", gpu.available())
# a prewarm row for the module (R2) is skipped by the default set
print("prewarm skips", not prewarm._available(gpu))
image = np.full((1, 1, 1, 4, 4), 7.0)
normalization = np.full((1, 1, 1), 3.0)
calls = {
    "check_environment": gpu.check_environment,
    "prewarm_call": gpu.prewarm_call,
    "call": lambda: gpu.dft_image_uv_sampling(
        image, normalization, np.zeros((1, 1, 3)), np.ones(1), np.zeros(1, np.int64),
        np.zeros(1, np.int64), np.zeros(1, np.int64), np.ones((1, 1, 1, 1)),
        np.zeros(4), np.zeros(4),
    ),
}
for name, function in calls.items():
    try:
        function()
        print(name, "returned")
    except RuntimeError as e:
        print(name, "RuntimeError", "_dft_image_fast_ext" in str(e))
print("unchanged", bool((image == 7.0).all() and (normalization == 3.0).all()))
print("cupy", "cupy" in sys.modules)
"""


def test_without_the_fast_imager_nothing_runs():
    run = subprocess.run(
        [sys.executable, "-c", NO_FAST], capture_output=True, text=True, timeout=300
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.split("\n") == [
        "available False",
        "prewarm skips True",
        "check_environment RuntimeError True",
        "prewarm_call RuntimeError True",
        "call RuntimeError True",
        "unchanged True",
        "cupy False",
        "",
    ]


# ---------------------------------------------------------------------------------------------- options and routes
@pytest.mark.parametrize(
    "options, error, text",
    [
        (
            {"gpu_min_size": -1},
            ValueError,
            "gpu_min_size=-1: expected a term count >= 0",
        ),
        ({"gpu_min_size": True}, TypeError, "gpu_min_size=True"),
        ({"gpu_min_size": 1.5}, TypeError, "gpu_min_size=1.5"),
        (
            {"gpu_memory_limit": 0},
            ValueError,
            "gpu_memory_limit=0: expected a byte count",
        ),
        ({"gpu_memory_limit": "4GiB"}, ValueError, "gpu_memory_limit='4GiB'"),
        ({"gpu_memory_limit": "0%"}, ValueError, "gpu_memory_limit='0%'"),
        ({"gpu_memory_limit": 1.0}, TypeError, "gpu_memory_limit must be"),
        ({"_variant": "g3"}, ValueError, "_variant='g3'"),
        ({"_variant": "g2,emu16"}, ValueError, "_variant='g2,emu16'"),
        ({"_share": 1.5}, ValueError, "_share=1.5"),
        ({"_share": True}, ValueError, "_share=True"),
        ({"_fail_plane": 0}, ValueError, "_fail_plane=0"),
        ({"_cpu_isa": "avx2"}, ValueError, "_cpu_isa='avx2'"),
        ({"_block": 0}, ValueError, "_block=0"),
        ({"_band_rows": 6}, ValueError, "_band_rows=6"),
    ],
)
def test_bind_refuses_invalid_options(options, error, text):
    with pytest.raises(error, match=re.escape(text)):
        gpu.bind("dft_image", **options)


def test_bind_names_its_entries():
    with pytest.raises(ValueError, match="'dft_predict' is not an entry"):
        gpu.bind("dft_predict")
    assert gpu.bind("dft_image") is gpu.dft_image
    assert gpu.bind("dft_image_uv_sampling") is gpu.dft_image_uv_sampling
    bound = gpu.bind("dft_image", gpu_min_size=0, gpu_memory_limit="50%")
    assert bound is not gpu.dft_image and bound.__wrapped__ is gpu.dft_image


def _traced(monkeypatch):
    reports = []
    monkeypatch.setattr(gpu, "report_path", lambda k, p, **f: reports.append((p, f)))
    return reports


def test_a_call_below_the_shape_bound_runs_ir_without_decide(fast, monkeypatch):
    if not isinstance(fast, TwinFast):
        pytest.skip("checks the calls of the stand-in")
    reports = _traced(monkeypatch)
    call = cases.case("complex128_mixed")
    image, normalization = _expected(call)
    bound = 5 * 8 * 1 * 12 * 10  # n_time n_baseline n_chan n_l n_m
    call.run(gpu.bind(call.entry, gpu_min_size=bound + 1))
    assert [c[0] for c in fast.calls] == ["_image_part"]
    assert fast.calls[0][2:] == ((0, 12), True, "I", "best")
    assert reports == [("routed", {"reason": "floor", "cpu_path": "I"})]
    assert _differing(call.values["image"], image) == 0
    assert _differing(call.values["normalization"], normalization) == 0


def test_a_call_below_the_floor_by_its_kept_samples_runs_ir(fast, monkeypatch):
    if not isinstance(fast, TwinFast):
        pytest.skip("checks the calls of the stand-in")
    reports = _traced(monkeypatch)
    call = cases.case("weights_nan_zero")
    kept = fast.decide(call.entry, *call.args, **call.kwargs)[1]["samples"]
    fast.calls.clear()
    assert kept < 40
    call.run(gpu.bind(call.entry, gpu_min_size=kept * 120 + 1, _cpu_isa="generic"))
    assert [c[0] for c in fast.calls] == ["decide", "_image_part"]
    assert fast.calls[0][2] == "I" and fast.calls[1][5] == "generic"
    assert reports == [("routed", {"reason": "floor", "cpu_path": "I"})]


@pytest.mark.parametrize("keyword", ("isa", "engine", "_share"))
def test_a_keyword_that_is_not_the_references_is_declined(fast, monkeypatch, keyword):
    reports = _traced(monkeypatch)
    call = cases.case("complex128_zero")
    before = (
        _bits(call.values["image"]).copy(),
        _bits(call.values["normalization"]).copy(),
    )
    with pytest.raises(TypeError):
        gpu.bind(call.entry, gpu_min_size=0)(
            *call.args, **call.kwargs, **{keyword: "I"}
        )
    assert reports == [("declined", {"reason": "args"})]
    assert np.array_equal(_bits(call.values["image"]), before[0])
    assert np.array_equal(_bits(call.values["normalization"]), before[1])


@pytest.mark.parametrize(
    "name", ["l_list", "n_l_zero", "weight_inf", "image_read_only"]
)
def test_a_declined_call_runs_the_reference(fast, monkeypatch, name):
    reports = _traced(monkeypatch)
    call, decline = cases.decline(name)
    reference = importlib.import_module(gpu._REFERENCE)
    if decline.label == cases.RAISES:  # it raises before it writes anything
        with pytest.raises(RuntimeError) as want:
            call.run(getattr(reference, call.entry))
        with pytest.raises(RuntimeError) as got:
            call.run(gpu.bind(call.entry, gpu_min_size=0))
        assert str(got.value) == str(want.value)
    else:
        copies = call.replace(
            image=call.values["image"].copy(),
            normalization=call.values["normalization"].copy(),
        )
        copies.run(getattr(reference, call.entry))
        call.run(gpu.bind(call.entry, gpu_min_size=0))
        assert _differing(call.values["image"], copies.values["image"]) == 0
        assert (
            _differing(call.values["normalization"], copies.values["normalization"])
            == 0
        )
    assert reports == [("declined", {"reason": decline.reason})]
