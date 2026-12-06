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
  passes the audit at compute_75, 86, 100 and 120, and so does every
  instance that ``prewarm_call()`` asks of the device.
* **C1** (GD 8, required where the fast imager is built: a build without
  it, where ``dft_image=gpu`` cannot run at all (P22, the subprocess test
  below), skips these tests as #461's tests skip a module that is not built
  (a ``ModuleNotFoundError`` naming its extension, which the package raises
  since L9's ``f149eb43``; a fresh interpreter that blocks the extension
  checks the skip and the stand-in); any other import error fails them, and
  ``test_binary_isa`` fails a build without the module where fast kernels
  are expected, as in the lane gate). The oracle of every bitwise
  comparison below (tests 3, 4, 6 and 7) is the fast imager's engine IR,
  the GPU's CPU route ``cases.engine_i`` in its ``_image`` form,
  ``_image(entry, engine="I", isa=...)`` (the bits of the GPU's own
  ``_image_part`` form, which C1's test 5 runs; engine IR whatever the
  grid's fold, as ``bind(entry, isa=...)`` runs the call with engine IR:
  ``bind`` takes engine XA on folding grids above its sample floor, and the
  GPU writes IR's bytes on every call, U-I2 (b)) at ``"best"`` and, where
  that is AVX2, ``"generic"``, both checked equal to
  ``ir_twin(small_angle="P")``; on the shared corpus and every decline
  (test 5, n_m = 0 among them since #479) ``decide(engine="I")``'s path is
  the path of fast's engine IR (of its own call, for a decline), the public
  call ``bind(entry)`` takes the routing rule's path (``"I"`` or ``"X"``,
  ``cases.expected_path``), the GPU's call has engine IR's outcome (bytes,
  or the reference's exception), and the subset rule holds (gpu takes =>
  fast takes => the reference runs the call as given). Either side of the
  fast imager's sample floor (``XA_MIN_SAMPLES``; K_min - 1 and K_min kept
  samples on a folding grid, both entries): the GPU's call writes engine
  IR's bytes; below the floor they are the public fast call's (engine IR),
  at the floor the public call takes engine XA (``xa_twin``'s bytes). The
  interface as L9 S1 built it: ``info["samples"]``, ``_pack``'s arrays (the twin's
  ``collect_samples``, bit for bit) and None for a declined call, IR's
  ``RATES`` taken over by the route.
* **Bitwise grid** (on a device): every case of the shared corpus
  (``dft_image_cases.CORPUS``) through ``bind(entry, gpu_min_size=0)`` equals
  IR (C1's oracle) in the bytes of both outputs at G1 and G2 with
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
* **Declines** (GD 5): each of the 57 calls of the decline corpus (the 13
  of the reference's ``test_binding_validation`` among them; n_m = 0 too,
  which the reference runs since main's #479, the fix of #473, and which
  killed it with SIGFPE before) is traced ``declined`` with the predicate's
  reason and gives the reference's exception (type and message) or bytes,
  without a device claim or ``_pack``; by default n_m = 0 routes below the
  floor to IR, which declines it, and the reference runs it.
* **Routes** (GD 6): the thread counts {1, 3, 0, -1, True, numpy 3} change
  no byte; the floors of the shape bound and of the terms and the fill rule
  at their boundaries +-1; ``fit`` by a tiny ``gpu_memory_limit`` (bytes and
  percent) and by ``_DoesNotFit`` (the process's first such call logged
  once, with its bytes); ``device_busy`` with the device claimed
  by another thread; ``resources`` when ``_pack`` returns None (then IR, or
  the reference when IR declines too); a stub ``decide`` that declines runs
  the reference and never touches the device. Each routed call has IR's
  bytes; there is no ``cpu_engine`` route.
* **Rates and sharing** (GD 7, v1.1): IR's one-thread rates are the fast
  imager's ``RATES`` value by value (else the module's table), times the
  call's threads (at most the logical CPUs of the process's affinity set),
  in the fill rule and the share; forced GPU fractions {one tile,
  0, 0.3, 0.5, all but the last tile, 1} on four cases (33 rows, a
  non-injective map, planes, 13 rows: a band of only the last row) run the
  CPU band through ``_image_part(rows=(r_s, n_l), write_normalization=False,
  engine="I")`` and equal the unshared call and IR bit for bit, also at
  ``_cpu_isa="generic"`` and threads {1, 6, 0}; ``"auto"`` shares by the
  rates (patched) and their calibration; the rule's bounds (f at the ends
  of ``_SHARE_BOUNDS``, parts of 0.2 s, whole tiles with one on each side;
  the fill rule at ``_FILL_FACTOR``) and the calibration by
  a shared call's walls; a CPU band that declines or raises gives
  ``RuntimeError`` after the GPU part, with ``planes_written`` and the note.
* **No CUDA below the floor** (GD 10): in a fresh interpreter, floor-routed
  calls import no CuPy from AstroVIPER code and open no device.
* **Errors and memory** (GD 11): an injected launch failure in plane 2 of 3,
  with and without a CPU band (``planes_written``, the note, the planes
  written and untouched); a process forked during a GPU call raises; for a
  2 x 256 x 256 call of 3,000 samples the pool's high-water mark is within
  ``_Run.need()``, which is within GD §6, and the host's tracemalloc peak is
  within GD §6 as amended + 512 B.
* **Concurrency** (GD 12): two threads at once give the serial bytes; the
  GIL is released while the host waits for the device.
* **Trace** (GD 13): one call per path through ``_switch._call_traced``, each
  line with GD §7.6's fields as amended.

The ``fast`` fixture is the built ``astroviper._kernels.fast.dft_image``
(lane L9 S1), and the fresh interpreters use it too. Where it is missing,
:class:`TwinFast` stands in for it (its ``decide`` the shared predicate, its
``_pack`` the twin's ``collect_samples``, its ``_image_part`` the twin in
mode P; the fresh interpreters register it under the module's name), and
every C1 comparison skips; two tests of the stand-in's own call records run
only then, against the twin's bytes (C-I3). A fresh interpreter whose finder
blocks the extension runs those two, a C1 test and a Dask test, and checks
that the first pass and the others skip.
"""

import contextlib
import gc
import importlib
import importlib.resources
import inspect
import json
import logging
import math
import os
import re
import subprocess
import sys
import threading
import time
import tracemalloc
import types
import weakref
from pathlib import Path

import numpy as np
import pytest
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp._direct_fourier_transform_ext import (
    cos_sin_turns,
)

from astroviper._kernels import _switch
from astroviper._kernels.gpu import _runtime
from astroviper._kernels.gpu import dft_image as gpu
from tests.unit.kernels import dft_image_cases as cases
from tests.unit.kernels import dft_image_twin as twin
from tests.unit.kernels import ptx_audit
from tests.unit.kernels import test_dft_phasor as phasor_tests
from tests.unit.kernels.conftest import OPTIONS

CUDA = importlib.resources.files("astroviper._kernels.gpu").joinpath("cuda")
REPO = Path(__file__).parents[3]
REFERENCE = (
    REPO / "src/astroviper/processing_functions/imaging"
    "/gridders/direct_fourier_transform/direct_fourier_transform_cpp/src/direct_fourier_transform.cpp"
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


def _not_built(error):
    """Whether ``error``, raised by importing the fast imager, says that it is
    not built: a ``ModuleNotFoundError`` naming its extension (which the
    package's import raises since L9's ``f149eb43``) or the package itself.
    Any other import error, a dependency's of a built package included, is a
    failure."""
    return isinstance(error, ModuleNotFoundError) and error.name in (
        gpu._FAST,
        gpu._FAST_EXT,
    )


def _real_fast():
    """The built fast imager, or None where it is not built (:func:`_not_built`);
    under ``--kernels-expect-fast`` (``OPTIONS["expect_fast"]``) a build
    without it raises the import's error, so that the ``fast`` fixture and C1
    fail there instead of falling back or skipping."""
    try:
        return importlib.import_module(gpu._FAST)
    except ModuleNotFoundError as e:
        if not _not_built(e) or OPTIONS["expect_fast"]:
            raise
        return None


@pytest.fixture
def fast(monkeypatch):
    """The fast imager that ``dft_image=gpu`` calls: the built one, else
    :class:`TwinFast`."""
    module = _real_fast() or TwinFast()
    monkeypatch.setattr(gpu, "_fast", lambda: module)
    return module


@pytest.fixture(autouse=True)
def calibration(monkeypatch):
    """A fresh calibration of the "auto" share for each test (process state
    that only timing reads)."""
    fresh = gpu._Calibration()
    monkeypatch.setattr(gpu, "_calibration", fresh)
    return fresh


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


def _copies(call):
    """``call`` writing into copies of its image and normalization."""
    return call.replace(
        image=call.values["image"].copy(),
        normalization=call.values["normalization"].copy(),
    )


#: The skip of C1 in a build without the fast imager.
NOT_BUILT = f"C1 needs the fast DFT imager, {gpu._FAST_EXT}: not built"


def _built_fast():
    """The built fast imager, which C1 needs. A build without it (no fast
    kernels: ``dft_image=gpu`` cannot run there, P22) skips the test, as
    #461's tests skip a module that is not built (a ``ModuleNotFoundError``
    naming it, :func:`_not_built`); any other import error fails it, and so
    does a build without it under ``--kernels-expect-fast`` (where
    ``test_binary_isa`` fails it too). The fresh interpreters of
    ``test_without_the_fast_imager_c1_skips_and_the_stand_in_runs`` check the
    skip and the failure."""
    fast = _real_fast()
    if fast is None:
        pytest.skip(NOT_BUILT)
    return fast


def _c1_isas(fast):
    """The ISAs of C1: ``"best"``, and ``"generic"`` where ``"best"`` is AVX2
    (elsewhere they are the same routines)."""
    return ("best", "generic") if fast.ISA == "avx2" else ("best",)


def _fast_run(call, isa):
    """The image and normalization of ``call`` by the fast imager's engine
    IR at ``isa`` whatever the grid's fold (``bind`` takes engine XA on
    folding grids; the GPU writes IR's bytes, U-I2 (b)), the GPU's CPU route
    in its ``_image`` form (``cases.engine_i(form="image")``, on copies: the
    same bits as the GPU's own ``_image_part`` form, which the tests that
    watch the GPU's calls of ``_image_part`` must not see), and the paths it
    returned."""
    fast = _built_fast()
    copies = _copies(call)
    paths = []
    route = cases.engine_i(fast, call.entry, isa, report=paths.append, form="image")
    copies.run(route)
    return copies.values["image"], copies.values["normalization"], paths


def _twin(call):
    """The image and normalization of ``call`` by ``ir_twin(small_angle="P")``,
    on copies: IR's bytes (C-I3), the oracle of the stand-in's tests."""
    copies = _copies(call)
    copies.run(lambda *a, **k: twin.ir_twin(call.entry, *a, small_angle="P", **k))
    return copies.values["image"], copies.values["normalization"]


def _expected(call):
    """The oracle of ``call``, on copies: **C1** (GD 8), the image and
    normalization of the built fast imager's engine IR (:func:`_fast_run`,
    the GPU's CPU route ``cases.engine_i``), the same bytes at each ISA of
    :func:`_c1_isas` and the same as ``ir_twin(small_angle="P")``'s
    (C-I3)."""
    want = _twin(call)
    isas = _c1_isas(_built_fast())
    runs = [_fast_run(call, isa) for isa in isas]
    for isa, (image, normalization, paths) in zip(isas, runs, strict=True):
        differ = (_differing(image, want[0]), _differing(normalization, want[1]))
        assert differ == (0, 0), (
            f"fast at isa={isa!r} against ir_twin, differing (image, "
            f"normalization) elements: {differ} (paths {paths})"
        )
    return runs[0][:2]


def _check(call, **options):
    """Run ``call`` by ``bind(entry, gpu_min_size=0, **options)`` (an option
    ``gpu_min_size`` replaces the 0) and compare both outputs' bytes with the
    fast imager's engine IR at each ISA (C1), which are the twin's (mode P)."""
    image, normalization = _expected(call)
    call.run(gpu.bind(call.entry, **({"gpu_min_size": 0} | options)))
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


#: PP §2.4 rule 1's reads of the environment in any spelling: the os
#: module's mapping by any name (its attribute, or the bare name that
#: ``from os import`` binds, with ``.get`` or ``[...]``), its bytes twin, and
#: the get, set (monkeypatch's included), unset and put functions; the
#: pattern is split so that this file names none of them.
BANNED = re.compile(
    r"\b" + "env" + r"ironb?\b|" + "get" + "env|" + "set" + "env|put" + "env"
)


def test_no_environment_read_in_the_new_files():
    forms = ("os.", "from os import ", "", "monkeypatch.set", "os.get", "os.put")
    names = (
        "env" + "iron",
        "env" + "iron",
        "env" + "iron.get('X')",
        "env",
        "env",
        "env",
    )
    for form, name in zip(forms, names, strict=True):
        assert BANNED.search(form + name), form + name
    assert not BANNED.search("check_environment(), no environment read")
    files = [
        Path(gpu.__file__),
        Path(str(CUDA.joinpath("dft_image.cu"))),
        Path(__file__),
        Path(__file__).with_name("test_dft_image_gpu_dask.py"),
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert BANNED.findall(text) == [], path.name


def _audited():
    """Every kernel the module compiles for a call (each image kind, 1-4
    chains, G1 and G2, the EMU masks "auto" chooses and all of them at once)
    and its test kernels."""
    names = []
    auto = {mask for masks in gpu._AUTO_EMU.values() for mask in masks}
    for cplx, ncomp in ((True, 2), (False, 2), (False, 1)):
        for var in (1, 2):
            for emu in sorted({0, 15} | auto):
                names += gpu._image_names(cplx, ncomp, var, emu)
    names += [f"dft_image_axis<{v}>" for v in (1, 2)] + ["dft_image_paths"]
    names += [f"dft_image_cos_sin<{v}>" for v in (1, 2)]
    names += ["dft_image_core<false>", "dft_image_core<true>"]
    return tuple(dict.fromkeys(names))


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_kernels_pass_the_ptx_audit(arch):
    ptx = ptx_audit.module_ptx("dft_image", _audited(), arch, ptx_audit.DFT_PRELUDES)
    assert ptx_audit.violations(ptx, cvt=()) == []


def _recorded(patch, device, recorded):
    """Patch the device's ``module`` with ``recorded`` on the instance, which
    the calls reach whatever an earlier test left there: a monkeypatch of a
    method on the shared device instance (another module's test) leaves the
    bound method as an instance attribute when it is undone, which a patch of
    the class no longer reaches."""
    patch.setattr(device, "module", recorded)


@pytest.fixture(scope="module")
def prewarm_instances(device):
    """Every ``(source, kernels, prelude)`` that ``prewarm_call()`` asks of
    the device (through the built fast imager, as a process prewarms)."""
    _built_fast()
    asked = []
    module = type(device).module  # the class's: _recorded patches the instance

    def recorded(name, name_expressions, *args, **kwargs):
        asked.append((name, tuple(name_expressions), kwargs.get("prelude")))
        return module(device, name, name_expressions, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        _recorded(patch, device, recorded)
        gpu.prewarm_call()
    return asked


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_every_prewarm_call_instance_passes_the_ptx_audit(prewarm_instances, arch):
    names = {}
    for name, expressions, prelude in prewarm_instances:
        assert (name, prelude) == ("dft_image", gpu._PRELUDE)
        names.update(dict.fromkeys(expressions))
    pixel = [n for n in names if n.startswith("dft_image_px<")]
    # complex and real images and the uv sampling, 1 to 4 chains each
    kinds = {tuple(n[len("dft_image_px<") : -1].split(", ")[1:3]) for n in pixel}
    assert kinds == {("true", "2"), ("false", "2"), ("false", "1")}
    assert len(pixel) >= 12
    assert set(names) <= set(_audited())
    ptx = ptx_audit.module_ptx("dft_image", tuple(names), arch, ptx_audit.DFT_PRELUDES)
    assert ptx_audit.violations(ptx, cvt=()) == []


def test_the_prewarm_runs_on_the_gpu_within_its_limit_or_raises(device):
    """``prewarm_call(limit)`` (``gpu/prewarm.py``'s ``dft_image`` branch,
    with the prewarm's ``gpu_memory_limit``) raises ``RuntimeError`` when its
    call would not run on the GPU (here: it does not fit within 4096 bytes),
    as the prewarm of ``python -m astroviper._kernels.gpu.prewarm
    --kernels`` does then; without a limit it runs on the GPU."""
    _built_fast()
    from astroviper._kernels.gpu import prewarm

    message = (
        "dft_image=gpu: the prewarm's dft_image call (complex64) did not run on "
        "the GPU (fit)"
    )
    with pytest.raises(RuntimeError) as raised:
        gpu.prewarm_call(limit=("bytes", 4096))
    assert str(raised.value) == message
    with pytest.raises(RuntimeError, match=re.escape(message)):
        prewarm.prewarm({"selection": "dft_image=gpu", "gpu_memory_limit": 4096})
    timings = prewarm.prewarm({"selection": "dft_image=gpu"})
    assert timings["kernels"] == ["dft_image"]


#: Calls of the memo's size (160 x 160 pixels, one band) of each image kind
#: and dominant path: ``name -> (entry, dtype, w kind)``.
MEMO_SIZE = {
    f"{kind}_{w}": (entry, dtype, w)
    for kind, entry, dtype in (
        ("complex64", "dft_image", "complex64"),
        ("float32", "dft_image", "float32"),
        ("uv_float32", "dft_image_uv_sampling", "float32"),
    )
    for w in ("zero", "small", "large")
}


@pytest.mark.parametrize("name", list(MEMO_SIZE))
def test_prewarm_compiled_the_kernels_of_a_memo_size_call(
    device, fast, prewarm_instances, monkeypatch, name
):
    """A 160 x 160 call (the memo's cell: G2 where its band has two warps a
    multiprocessor, and "auto"'s EMU mask of its dominant path) of each
    image kind and dominant path asks the device for no kernel that
    ``prewarm_call()`` did not compile (review round 2, R3: it compiled the
    64 x 64 calls' kernels only, G1 there)."""
    entry, dtype, w = MEMO_SIZE[name]
    call = cases.synth(
        entry=entry,
        dtype=dtype,
        n_l=160,
        n_m=160,
        cell=1.0e-5,
        n_time=2,
        n_baseline=5,
        n_pol=1,
        w=w,
        seed=20261128,
    )
    prewarmed = {e for _, expressions, _ in prewarm_instances for e in expressions}
    asked, runs = [], []
    module, prepare = type(device).module, gpu._Run.prepare

    def recorded(source, expressions, *args, **kwargs):
        asked.extend(expressions)
        return module(device, source, expressions, *args, **kwargs)

    def keep(self):
        runs.append(self)
        return prepare(self)

    _recorded(monkeypatch, device, recorded)
    monkeypatch.setattr(gpu._Run, "prepare", keep)
    call.run(gpu.bind(entry, gpu_min_size=0))
    (run,) = runs
    assert run.code == {"zero": 0, "small": 1, "large": 2}[w]
    assert run.bands == [(0, 160)]
    assert asked and set(asked) <= prewarmed, sorted(set(asked) - prewarmed)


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


# ---------------------------------------------------------------------------------------------- host arithmetic (NumPy)
def _write_inputs(dtype):
    """A target of 3 polarizations x 6 x 5 pixels of ``dtype`` with special
    priors, a non-injective map with a polarization without a chain, and
    sums whose n acc overflows, underflows and is subnormal in float32."""
    rng = np.random.default_rng(20261122)
    target = rng.standard_normal((3, 6, 5)).astype(dtype)
    if target.dtype.kind == "c":
        target += 1j * rng.standard_normal((3, 6, 5)).astype(dtype)
    flat = target.reshape(-1)
    flat[:6] = [np.nan, np.inf, -np.inf, -0.0, 1e-40, 3e38]
    sums = rng.standard_normal((2, 2, 6, 5))
    sums[0, 0, 0] = [1e300, -1e300, 1e-300, 5e-324, -0.0]
    sums[1, 1, 1] = [3.5e38, 1e-46, -1e-45, 1e-39, 1e-310]
    n = np.sqrt(1.0 - rng.uniform(0.0, 0.5, (6, 5)))
    return target, [0, 2, 0, 1], [0, 1, -1, 0], sums, n


def _host_inputs():
    """Inputs of the GPU path's host part that raise under
    ``np.errstate(all="raise")``: ``_geometry``'s subnormal squares,
    ``_dominant_code``'s subnormal products and, at every image dtype,
    ``_write``'s overflow, underflow and subnormals of the narrowing."""
    l = np.array([1e-170, 0.25, -0.5, 5e-324])
    m = np.array([-1e-170, 0.125, 0.0])
    uvw = np.zeros((2, 3, 3))
    uvw[..., 2] = 5e-324
    call = gpu._Call("dft_image", {"uvw": uvw, "frequency_coord": np.array([1e9])})
    writes = [
        _write_inputs(t) for t in (np.complex64, np.complex128, np.float32, np.float64)
    ]
    return l, m, call, writes


def _host_parts(inputs):
    """The host part's results on :func:`_host_inputs` (copies of the targets)."""
    l, m, call, writes = inputs
    geometry = gpu._geometry(l, m)
    code = gpu._dominant_code(call, geometry[2])
    written = []
    for target, pol_map, chain_of, sums, n in writes:
        target = target.copy()
        gpu._write(target, pol_map, chain_of, sums, n, 4)
        written.append(target)
    return (*geometry, np.array(code), *written)


def test_the_host_part_ignores_the_callers_numpy_error_state():
    """IR's C++ reads no NumPy error state, so neither does the GPU's host
    part: under the caller's ``np.errstate(all="raise")`` it raises nothing
    and gives the bytes it gives under ``all="ignore"``."""
    inputs = _host_inputs()
    with np.errstate(all="ignore"):
        want = _host_parts(inputs)
    with np.errstate(all="raise"):
        got = _host_parts(inputs)
    assert len(got) == len(want) == 8
    for g, w in zip(got, want, strict=True):
        assert g.dtype == w.dtype and np.array_equal(_bits(g), _bits(w))


@pytest.mark.parametrize("gpu_min_size", (0, 1))
def test_a_call_under_the_callers_errstate_raise_is_ir(
    device, fast, monkeypatch, gpu_min_size
):
    """The corpus's subnormal values (whose terms underflow) under
    ``np.errstate(all="raise")``: on the GPU (``gpu_min_size=0``, and 1, the
    fill rule's estimates first, with no fill route) the call raises nothing
    and has IR's bytes, IR's run outside the error state."""
    call = cases.case("values_subnormal")
    image, normalization = _expected(call)
    if gpu_min_size:
        _no_fill(monkeypatch)
    reports = _traced(monkeypatch)
    with np.errstate(all="raise"):
        call.run(gpu.bind(call.entry, gpu_min_size=gpu_min_size))
    assert [path for path, _ in reports] == ["gpu"]
    assert _differing(call.values["image"], image) == 0
    assert _differing(call.values["normalization"], normalization) == 0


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


#: Run in a fresh interpreter whose finder blocks the fast imager's extension
#: as a build without it lacks it (``test_hogbom_fast``'s ``NotBuilt``):
#: argv[1] the repository, argv[2] the source of :class:`TwinFast`, argv[3]
#: :data:`FAST_SETUP`, argv[4] a scratch directory, argv[5:] pytest node ids
#: of this file and the Dask file, run by ``pytest.main`` in the interpreter,
#: and its options (``--kernels-expect-fast``), which :data:`FAST_SETUP` gets too.
WITHOUT_FAST = r"""
import importlib.abc
import json
import sys

import pytest

EXT = "astroviper._kernels.fast.dft_image._dft_image_fast_ext"


class NotBuilt(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == EXT:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


class Outcomes:
    def __init__(self):
        self.reports = {}

    def pytest_runtest_logreport(self, report):
        name = report.nodeid.rpartition("::")[2]
        self.reports.setdefault(name, []).append([report.when, report.outcome])


sys.meta_path.insert(0, NotBuilt())
repository, twin_source, setup, scratch, *nodes = sys.argv[1:]
outcomes = Outcomes()
code = pytest.main(
    ["-p", "no:cacheprovider", "-q", f"--basetemp={scratch}", "--rootdir", repository, *nodes],
    plugins=[outcomes],
)
sys.argv = [sys.argv[0], repository, twin_source, *(a for a in nodes if a[:2] == "--")]
namespace = {}
try:
    exec(setup, namespace)
    setup = namespace["FAST"]
except ModuleNotFoundError as e:
    setup = f"ModuleNotFoundError {e.name}"
result = {"code": int(code), "reports": outcomes.reports, "setup": setup}
print("RESULT", json.dumps(result))
"""

#: The tests that :data:`WITHOUT_FAST` runs, and their outcomes there: the
#: stand-in's two call-record tests run, C1 and the Dask tests skip; under
#: ``--kernels-expect-fast`` every one of them fails.
WITHOUT_FAST_TESTS = {
    "test_a_call_below_the_shape_bound_runs_ir_without_decide": "passed",
    "test_a_call_below_the_floor_by_its_kept_samples_runs_ir": "passed",
    "test_c1_gpu_and_fast_take_each_call_alike[complex64_mixed]": "skipped",
    "test_the_fast_imagers_interface_as_built[planes_2x3]": "skipped",
    "test_two_workers_of_two_threads_start_with_the_references_entries[threads]": (
        "skipped"
    ),
}


@pytest.mark.parametrize("expect_fast", [False, True], ids=["optional", "expected"])
def test_without_the_fast_imager_c1_skips_and_the_stand_in_runs(
    run_python, tmp_path, expect_fast
):
    """A build without the fast imager (H1 of review round 2): in a fresh
    interpreter whose finder blocks its extension, ``_built_fast()`` skips
    C1 (and the Dask file's fixture its tests) and the ``fast`` fixture falls
    back to :class:`TwinFast`, whose two call-record tests run and pass;
    :data:`FAST_SETUP` registers the stand-in. Before L9's ``f149eb43`` the
    package raised a plain ``ImportError`` there, and these tests errored.
    Under ``--kernels-expect-fast`` (H2) every one of them fails instead, and
    :data:`FAST_SETUP` raises the import's error."""
    here = Path(__file__)
    dask = here.with_name("test_dft_image_gpu_dask.py")
    nodes = [f"{dask if 'workers' in t else here}::{t}" for t in WITHOUT_FAST_TESTS]
    flags = ["--kernels-expect-fast"] if expect_fast else []
    out = run_python(
        "-W",
        "ignore::DeprecationWarning",
        "-c",
        WITHOUT_FAST,
        str(REPO),
        inspect.getsource(TwinFast),
        FAST_SETUP,
        str(tmp_path / "inner"),
        *nodes,
        *flags,
    )
    result = json.loads(out.rpartition("RESULT ")[2])
    outcomes = {}
    for name, reports in result["reports"].items():
        bad = [outcome for _, outcome in reports if outcome != "passed"]
        outcomes[name] = bad[0] if bad else "passed"
    if expect_fast:
        assert outcomes == dict.fromkeys(WITHOUT_FAST_TESTS, "failed"), result
        assert result["code"] == 1
        assert result["setup"] == f"ModuleNotFoundError {gpu._FAST_EXT}"
    else:
        assert outcomes == WITHOUT_FAST_TESTS, result
        assert result["code"] == 0 and result["setup"] == "stand-in"


# ---------------------------------------------------------------------------------------------- options and routes
@pytest.mark.parametrize(
    "options, error, text",
    [
        (
            {"gpu_min_size": -1},
            ValueError,
            "gpu_min_size=-1: expected an integer >= 0",
        ),
        (
            {"gpu_min_size": True},
            TypeError,
            "gpu_min_size=True: expected an integer >= 0, not bool",
        ),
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
    image, normalization = _twin(call)  # the stand-in runs only without fast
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


def _wrap(calls, name, function):
    """``function``, recording ``name`` in ``calls`` at each call."""

    def wrapper(*args, **kwargs):
        calls.append(name)
        return function(*args, **kwargs)

    return wrapper


def _spy(monkeypatch, fast):
    """The names of the fast imager's private entries as they are called (the
    stand-in's or the built module's)."""
    calls = []
    for name in ("decide", "_pack", "_image_part"):
        monkeypatch.setattr(fast, name, _wrap(calls, name, getattr(fast, name)))
    return calls


def _untouched_device(monkeypatch):
    """Fail the test at any use of the device (``require_device``, ``claim``)."""

    def touched(*args, **kwargs):
        raise AssertionError("the call used the device")

    monkeypatch.setattr(_runtime, "require_device", touched)
    monkeypatch.setattr(_runtime, "claim", touched)


def _plane_start(call):
    """The starts of each plane's kept samples (the reference's ``collect_samples``)."""
    v = cases.named(call.entry, call.args, call.kwargs)
    return twin.collect_samples(call.entry, v, v["normalization"].copy()).plane_start


def _kept(call):
    """The kept samples of ``call``."""
    return int(_plane_start(call)[-1])


def _outputs(call):
    return call.values["image"].copy(), call.values["normalization"].copy()


def _ir(call):
    """IR's outputs of ``call`` (the fast imager's engine IR, which are the
    twin's in mode P), on copies."""
    return _expected(call)


def _same(call, expected):
    """Whether both outputs of ``call`` have the bytes of ``expected``."""
    image, normalization = expected
    return (
        _differing(call.values["image"], image) == 0
        and _differing(call.values["normalization"], normalization) == 0
    )


# ---------------------------------------------------------------------------------------------- declines (GD 5)
ERRORS = {"RuntimeError": RuntimeError, "TypeError": TypeError}
#: The declines run in process: every one (n_m = 0, which killed the reference
#: before main's #479, the fix of #473, among them since).
RUN_DECLINES = sorted(k for k, d in cases.DECLINES.items() if d.label != cases.CRASHES)
#: The imager calls of the reference's ``test_binding_validation``
#: (``test_direct_fourier_transform_cpp.py:427-470``), in its order.
BINDING_VALIDATION = (
    "image_4d",
    "normalization_shape",
    "normalization_float32",
    "image_int64",
    "image_read_only",
    "image_not_c_contiguous",
    "frequency_map_outside",
    "pol_map_length",
    "weight_shape",
    "l_hemisphere",
    "m_length",
    "vis_complex64",
    "uv_image_complex",
)


def _outcome(call, function):
    """``("raises", type name, message)`` or ``("runs", image, normalization)``."""
    try:
        with np.errstate(all="ignore"):
            call.run(function)
    except (RuntimeError, TypeError) as error:
        return ("raises", type(error).__name__, str(error))
    return ("runs", *_outputs(call))


def test_the_decline_corpus_has_the_designs_calls():
    assert len(cases.DECLINES) == len(RUN_DECLINES) == 57
    assert set(BINDING_VALIDATION) <= set(RUN_DECLINES)
    assert {cases.DECLINES[n].label for n in BINDING_VALIDATION} == {cases.RAISES}
    assert {cases.DECLINES[n].reason for n in RUN_DECLINES} == set(cases.REASONS)
    labels = {cases.DECLINES[n].label for n in RUN_DECLINES}
    assert labels == set(cases.LABELS) - {cases.CRASHES}


@pytest.mark.parametrize("name", RUN_DECLINES)
def test_a_declined_call_is_the_reference(fast, monkeypatch, name):
    """Declined with the predicate's reason, then the reference's exception
    (type and message) or bytes; no device claim, no ``_pack``."""
    call, d = cases.decline(name)
    reference = importlib.import_module(gpu._REFERENCE)
    expected = _outcome(call, getattr(reference, call.entry))
    call, _ = cases.decline(name)  # fresh arrays
    reports = _traced(monkeypatch)
    calls = _spy(monkeypatch, fast)
    _untouched_device(monkeypatch)
    got = _outcome(call, gpu.bind(call.entry, gpu_min_size=0))
    assert reports == [("declined", {"reason": d.reason})]
    assert set(calls) <= {"decide"}
    assert got[0] == expected[0] == ("raises" if d.label == cases.RAISES else "runs")
    if got[0] == "raises":
        assert got[1:] == expected[1:]
        error, pattern = d.error
        assert got[1] == error and (pattern is None or re.search(pattern, got[2]))
    else:
        assert _differing(got[1], expected[1]) == 0
        assert _differing(got[2], expected[2]) == 0


#: Run in a fresh interpreter: argv[1] the repository (for ``tests``),
#: argv[2] the source of :class:`TwinFast`, ``--kernels-expect-fast`` last
#: when the session has it (:func:`_fresh`). The built fast imager when it
#: imports, else the stand-in registered in ``sys.modules`` under its name;
#: with ``--kernels-expect-fast`` a build without it raises the import's error.
FAST_SETUP = r"""
import importlib
import sys
import types
import weakref

sys.path.insert(0, sys.argv[1])
import numpy as np

from astroviper._kernels.gpu import dft_image as gpu
from tests.unit.kernels import dft_image_cases as cases
from tests.unit.kernels import dft_image_twin as twin

EXPECT_FAST = sys.argv[-1] == "--kernels-expect-fast"
try:
    importlib.import_module(gpu._FAST)
    FAST = "built"
except ModuleNotFoundError as e:  # not built (another import error fails the test)
    if e.name not in (gpu._FAST, gpu._FAST_EXT) or EXPECT_FAST:
        raise
    namespace = {"cases": cases, "twin": twin, "np": np}
    exec(sys.argv[2], namespace)
    standin = namespace["TwinFast"]()
    module = types.ModuleType(gpu._FAST)
    for name in ("DECLINED", "SMALL_ANGLE", "ISA", "decide", "_pack", "_image_part"):
        setattr(module, name, getattr(standin, name))
    sys.modules[gpu._FAST] = module
    FAST = "stand-in"
"""


def _fresh(run_python, script, *argv):
    """The ``RESULT`` of ``script`` in a fresh interpreter (argv only; the
    session's ``--kernels-expect-fast`` last, for :data:`FAST_SETUP`)."""
    out = run_python(
        "-W",
        "ignore::DeprecationWarning",
        "-c",
        script,
        str(REPO),
        inspect.getsource(TwinFast),
        *argv,
        *(["--kernels-expect-fast"] if OPTIONS["expect_fast"] else []),
    )
    return json.loads(out.rpartition("RESULT ")[2])


def test_n_m_zero_runs_the_reference_by_default(fast, monkeypatch):
    """n_m = 0 (no pixel: since main's #479, the fix of #473, the reference
    returns after summing the normalization; before it, it died of SIGFPE),
    by default: its shape bound (0) is below the floor, so IR takes it,
    declines it, and the reference runs it, with the reference's bytes, no
    ``decide``, ``_pack`` or device. At ``gpu_min_size=0`` it is declined as
    every decline above, and C1 runs it too (``RUN_DECLINES``)."""
    call, d = cases.decline("n_m_zero")
    assert d.label == cases.RUNS and d.reason == "empty"
    reference = importlib.import_module(gpu._REFERENCE)
    expected = _outcome(call, getattr(reference, call.entry))
    call, _ = cases.decline("n_m_zero")  # fresh arrays
    reports = _traced(monkeypatch)
    calls = _spy(monkeypatch, fast)
    _untouched_device(monkeypatch)
    got = _outcome(call, gpu.bind(call.entry))
    assert reports == [
        ("routed", {"reason": "floor", "cpu_path": "I"}),
        ("routed", {"reason": "floor", "cpu_path": "ref"}),
    ]
    assert calls == ["_image_part"]
    assert got[0] == expected[0] == "runs" and call.values["image"].shape[4] == 0
    assert _differing(got[1], expected[1]) == 0
    assert _differing(got[2], expected[2]) == 0
    cases.check_subset(cases.decline("n_m_zero")[0], fast="declined", gpu="declined")


# ---------------------------------------------------------------------------------------------- C1 (GD 8)
def _c1_call(name):
    """A fresh call of the shared corpus or of the decline corpus."""
    return cases.case(name) if name in cases.CORPUS else cases.decline(name)[0]


def _reports(monkeypatch, module):
    """The paths that ``module`` reports (its ``report_path``), in order."""
    paths = []
    monkeypatch.setattr(module, "report_path", lambda k, path, **f: paths.append(path))
    return paths


def _same_outcome(got, want):
    """Whether two :func:`_outcome`\\ s are the same: the exception's type
    and message, or both outputs' bytes."""
    if got[0] != want[0]:
        return False
    if got[0] == "raises":
        return got[1:] == want[1:]
    return _differing(got[1], want[1]) == 0 and _differing(got[2], want[2]) == 0


@pytest.mark.parametrize("name", [*cases.CORPUS, *RUN_DECLINES])
def test_c1_gpu_and_fast_take_each_call_alike(request, monkeypatch, name):
    """C1 (GD 8) on the shared corpus and every decline run in process (n_m =
    0 above): ``decide(engine="I")``'s path is the path of the fast imager's
    engine IR (the GPU's CPU route, ``cases.engine_i``) at each ISA for a
    call it takes, and of its
    own call ``bind(entry, isa=...)`` for a decline, ``info["samples"]`` its
    kept samples; the public call ``bind(entry)`` of a call it takes reports
    the routing rule's path (``cases.expected_path``: engine XA on folding
    grids, else engine IR); the GPU's call ``bind(entry, gpu_min_size=0)``
    has the same outcome as engine IR (bytes, or the exception's type and
    message: the reference's for a decline); and the subset rule holds: gpu
    takes => fast takes => the reference runs the call as given
    (``cases.check_subset``)."""
    fast = _built_fast()
    taken = name in cases.CORPUS
    if taken:
        request.getfixturevalue("device")
    call = _c1_call(name)
    if "engine" in call.kwargs:  # decide's own keyword: the extension entry it wraps
        path, info = fast._ext.decide(call.entry, call.args, call.kwargs, "I")
    else:
        path, info = fast.decide(call.entry, *call.args, engine="I", **call.kwargs)
    assert path == ("I" if taken else fast.DECLINED)
    assert info["reason"] == call.reason()
    assert info["samples"] == (_kept(call) if taken else None)
    fast_paths = _reports(monkeypatch, fast)
    if taken:  # engine IR (U-I2 (b)); the public call takes the routing rule's path
        returned = []
        outcomes = [
            _outcome(
                _c1_call(name),
                cases.engine_i(fast, call.entry, isa, report=returned.append),
            )
            for isa in _c1_isas(fast)
        ]
        assert returned == [path] * len(outcomes) and fast_paths == []
        public = _c1_call(name)
        assert _outcome(public, fast.bind(call.entry))[0] == "runs"
        assert fast_paths == [cases.expected_path(public)]
    else:
        outcomes = [
            _outcome(_c1_call(name), fast.bind(call.entry, isa=isa))
            for isa in _c1_isas(fast)
        ]
        assert fast_paths == [path] * len(outcomes)
    assert all(_same_outcome(o, outcomes[0]) for o in outcomes)
    gpu_paths = _reports(monkeypatch, gpu)
    got = _outcome(_c1_call(name), gpu.bind(call.entry, gpu_min_size=0))
    assert gpu_paths == [gpu.GPU if taken else gpu.DECLINED]
    assert _same_outcome(got, outcomes[0])
    cases.check_subset(call, fast=path, gpu=gpu_paths[0])


def _floor_call(entry, samples):
    """A call of ``entry`` on a centred 16 x 16 grid (it folds: F = 256 / 81)
    with ``samples`` kept samples on one plane (a time a sample), w mixed."""
    return cases.synth(
        entry=entry,
        dtype="complex128" if entry == cases.IMAGE else "float64",
        n_l=16,
        n_m=16,
        n_time=samples,
        n_baseline=1,
        w="mixed",
        seed=4000 + samples,
    )


@pytest.mark.parametrize("side", ("below", "at"))
@pytest.mark.parametrize("entry", cases.ENTRIES)
def test_c1_on_either_side_of_the_fast_imagers_sample_floor(
    device, monkeypatch, entry, side
):
    """C1 at the fast imager's sample floor (``XA_MIN_SAMPLES``: 128 kept
    samples per plane for ``dft_image``, 256 for the uv sampling), on a
    folding grid: K_min - 1 samples (the routing rule's engine IR) and K_min
    (engine XA). On both sides the GPU's call ``bind(entry, gpu_min_size=0)``
    writes the bytes of the fast imager's engine IR at each ISA (C1's
    oracle, which are ``ir_twin``'s in mode P). Below the floor they are
    also the bytes of the public fast call ``bind(entry, isa=...)`` at each
    ISA, which reports "I". At the floor the public call reports "X" and
    writes engine XA's bytes (``xa_twin``'s), which the GPU's are not: the
    GPU imager writes IR's bytes on every call (U-I2 (b))."""
    fast = _built_fast()
    samples = fast.XA_MIN_SAMPLES[entry] - (side == "below")
    routed = "I" if side == "below" else "X"
    call = _floor_call(entry, samples)
    v = cases.named(call.entry, call.args, call.kwargs)
    assert cases.kept_counts(entry, v) == (samples, 1)
    assert cases.fold_factor(v["l"], v["m"]) >= cases.FOLD_MIN
    assert cases.expected_path(call) == routed
    path, info = fast.decide(entry, *call.args, **call.kwargs)
    assert (path, info["samples"]) == (routed, samples)
    ir_image, ir_normalization = _expected(_floor_call(entry, samples))
    gpu_paths = _reports(monkeypatch, gpu)
    on_gpu = _floor_call(entry, samples)
    with np.errstate(all="ignore"):
        on_gpu.run(gpu.bind(entry, gpu_min_size=0))
    assert gpu_paths == [gpu.GPU]
    assert _differing(on_gpu.values["image"], ir_image) == 0
    assert _differing(on_gpu.values["normalization"], ir_normalization) == 0
    if side == "at":
        xa = _floor_call(entry, samples)
        with np.errstate(all="ignore"):
            xa.run(lambda *a, **k: twin.xa_twin(entry, *a, **k))
    fast_paths = _reports(monkeypatch, fast)
    for isa in _c1_isas(fast):
        public = _floor_call(entry, samples)
        with np.errstate(all="ignore"):
            public.run(fast.bind(entry, isa=isa))
        want = on_gpu if side == "below" else xa
        for part in ("image", "normalization"):
            assert _differing(public.values[part], want.values[part]) == 0, (isa, part)
    assert fast_paths == [routed] * len(_c1_isas(fast))


@pytest.mark.parametrize("name", ("weights_nan_zero", "planes_2x3", "uv_planes"))
def test_the_fast_imagers_interface_as_built(name):
    """The interface ``dft_image=gpu`` uses (NOTES_l10's gaps 1-3, as L9 S1
    built them): ``info["samples"]``, the kept samples (the terms floor);
    ``_pack``'s arrays, the reference's ``collect_samples`` bit for bit (the
    twin's), and None for a call it declines, which it leaves unwritten; IR's
    ``RATES`` of one thread, ``{"I": {entry: (path 0, path 1, path 2)}}``,
    which ``_cpu_rates`` takes over value by value."""
    fast = _built_fast()
    for entry in gpu._PARAMETERS:
        rates = fast.RATES["I"][entry]
        assert len(rates) == 3 and gpu._cpu_rates(fast, entry) == tuple(rates)
    call = cases.case(name)
    path, info = fast.decide(call.entry, *call.args, engine="I", **call.kwargs)
    assert path == "I" and info["samples"] == _kept(call)
    v = cases.named(call.entry, call.args, call.kwargs)
    want = twin.collect_samples(call.entry, v, v["normalization"].copy())
    got = fast._pack(call.entry, *call.args, write_normalization=False, **call.kwargs)
    assert len(got) == len(want) == 5
    for g, w in zip(got, want, strict=True):
        assert g.dtype == w.dtype and g.shape == w.shape
        assert np.array_equal(_bits(g), _bits(w))
    call, _ = cases.decline("uv_weight_inf" if "uv" in name else "weight_inf")
    before = _outputs(call)
    assert fast._pack(call.entry, *call.args, **call.kwargs) is None
    assert _same(call, before)


# ---------------------------------------------------------------------------------------------- routes (GD 6)
#: The thread counts of GD test 6 (and NumPy's int).
THREADS = (1, 3, 0, -1, True, np.int64(3))


@pytest.mark.parametrize("route", ("gpu", "floor"))
@pytest.mark.parametrize("threads", THREADS, ids=lambda t: f"{type(t).__name__}{t}")
def test_the_thread_count_changes_no_byte(request, fast, monkeypatch, threads, route):
    if route == "gpu":
        request.getfixturevalue("device")
    reports = _traced(monkeypatch)
    call = cases.case("planes_2x3")
    call = call.replace(processing_function_threads=threads)
    _check(call, gpu_min_size=0 if route == "gpu" else 10**12)
    ((path, fields),) = reports
    assert (path, fields.get("reason")) == (
        ("gpu", None) if route == "gpu" else ("routed", "floor")
    )


def _no_fill(monkeypatch):
    """Estimates under which the GPU is always faster (no ``fill`` route)."""
    monkeypatch.setattr(gpu, "_seconds", lambda call, samples, rates: (0.0, 1.0))


@pytest.mark.parametrize("delta", (1, 0))
def test_the_floor_of_the_shape_bound(request, fast, monkeypatch, delta):
    """n_time n_baseline n_chan n_l n_m < gpu_min_size: IR, without ``decide``."""
    call = cases.case("complex128_mixed")
    bound = 5 * 8 * 1 * 12 * 10
    assert gpu._shape_bound(call.entry, call.args, call.kwargs) == bound
    assert _kept(call) * 12 * 10 == bound  # every sample kept: terms = bound
    if not delta:
        request.getfixturevalue("device")
    _no_fill(monkeypatch)
    reports = _traced(monkeypatch)
    calls = _spy(monkeypatch, fast)
    _check(call, gpu_min_size=bound + delta)
    if delta:
        assert calls == ["_image_part"]
        assert reports == [("routed", {"reason": "floor", "cpu_path": "I"})]
    else:
        assert calls == ["decide", "_pack"] and reports[0][0] == "gpu"


@pytest.mark.parametrize("delta", (1, 0))
def test_the_floor_of_the_terms(request, fast, monkeypatch, delta):
    """kept samples x n_l n_m < gpu_min_size: IR after ``decide``."""
    call = cases.case("weights_nan_zero")
    terms = _kept(call) * 12 * 10
    assert terms + 1 < gpu._shape_bound(call.entry, call.args, call.kwargs)
    if not delta:
        request.getfixturevalue("device")
    _no_fill(monkeypatch)
    reports = _traced(monkeypatch)
    calls = _spy(monkeypatch, fast)
    _check(call, gpu_min_size=terms + delta)
    if delta:
        assert calls == ["decide", "_image_part"]
        assert reports == [("routed", {"reason": "floor", "cpu_path": "I"})]
    else:
        assert calls == ["decide", "_pack"] and reports[0][0] == "gpu"


@pytest.mark.parametrize(
    "t_gpu, path",
    [
        (np.nextafter(gpu._FILL_FACTOR, 0.0), "gpu"),
        (gpu._FILL_FACTOR, "gpu"),
        (np.nextafter(gpu._FILL_FACTOR, np.inf), "fill"),
    ],
)
def test_the_fill_rule_at_its_factor_of_the_cpu_time(
    request, fast, monkeypatch, t_gpu, path
):
    """t_gpu > _FILL_FACTOR t_cpu: IR (``fill``), with the floor above 0 (here
    1) and t_cpu = 1."""
    if path == "gpu":
        request.getfixturevalue("device")
    estimates = []

    def seconds(call, samples, rates):
        estimates.append(samples)
        return float(t_gpu), 1.0

    monkeypatch.setattr(gpu, "_seconds", seconds)
    reports = _traced(monkeypatch)
    call = cases.case("complex64_mixed")
    _check(call, gpu_min_size=1)
    assert estimates == [_kept(call)]
    if path == "fill":
        assert reports == [("routed", {"reason": "fill", "cpu_path": "I"})]
    else:
        assert reports[0][0] == "gpu"


def test_the_fill_rule_routes_a_tiny_call_by_its_estimates(fast, monkeypatch):
    reports = _traced(monkeypatch)
    _check(cases.case("complex64_mixed"), gpu_min_size=1)
    assert reports == [("routed", {"reason": "fill", "cpu_path": "I"})]


def _does_not_fit(self):
    raise gpu._DoesNotFit("by the test")


@pytest.mark.parametrize(
    "options, patch",
    [
        ({"gpu_memory_limit": 1}, None),
        ({"gpu_memory_limit": "0.00001%"}, None),  # about 2.6 kB of 24 GB
        ({}, _does_not_fit),
    ],
    ids=("bytes", "percent", "_DoesNotFit"),
)
def test_a_call_that_does_not_fit_runs_on_ir(device, fast, monkeypatch, options, patch):
    if patch is not None:
        monkeypatch.setattr(gpu._Run, "prepare", patch)
    reports = _traced(monkeypatch)
    calls = _spy(monkeypatch, fast)
    _check(cases.case("planes_2x3"), **options)
    assert reports == [("routed", {"reason": "fit", "cpu_path": "I"})]
    assert calls == ["decide", "_image_part"]


def test_the_first_call_that_does_not_fit_is_logged(device, fast, monkeypatch, caplog):
    """The process's first call that does not fit is logged once, with the
    text of its ``_DoesNotFit``: the bytes it needs, those available and the
    limit (B-L4)."""
    monkeypatch.setattr(gpu, "_warned", set())
    reports = _traced(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="astroviper.kernels"):
        for _ in range(2):
            _check(cases.case("planes_2x3"), gpu_memory_limit=1)
    assert reports == [("routed", {"reason": "fit", "cpu_path": "I"})] * 2
    messages = [r.getMessage() for r in caplog.records]
    (warning,) = (m for m in messages if m.startswith("dft_image=gpu"))
    assert "(it needs " in warning and "a limit of 1 bytes" in warning


class _Held:
    """The device claimed by another thread within the ``with`` block."""

    def __init__(self, device):
        self.device = device
        self.held, self.release = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._hold)

    def _hold(self):
        with _runtime.claim(self.device, gpu.KERNEL) as held:
            assert held
            self.held.set()
            self.release.wait(60)

    def __enter__(self):
        self.thread.start()
        assert self.held.wait(60)
        return self

    def __exit__(self, *exc):
        self.release.set()
        self.thread.join()


def test_a_busy_device_routes_the_call_to_ir(device, fast, monkeypatch):
    reports = _traced(monkeypatch)
    calls = _spy(monkeypatch, fast)
    with _Held(device):
        _check(cases.case("pol6_repeated"))
    assert reports == [("routed", {"reason": "device_busy", "cpu_path": "I"})]
    assert calls == ["decide", "_image_part"]


def test_a_stub_decide_that_declines_runs_the_reference_and_no_device(
    fast, monkeypatch
):
    """P20: no GPU branch for a call fast declines; here one that it takes."""
    name = "complex128_mixed"
    reference = importlib.import_module(gpu._REFERENCE)
    expected = _outcome(cases.case(name), reference.dft_image)
    assert _differing(expected[1], _ir(cases.case(name))[0]) > 0  # mode P is not R

    def decide(entry, *args, engine="auto", **kwargs):
        return fast.DECLINED, {"reason": "values"}

    monkeypatch.setattr(fast, "decide", decide)
    calls = _spy(monkeypatch, fast)
    _untouched_device(monkeypatch)
    reports = _traced(monkeypatch)
    call = cases.case(name)
    got = _outcome(call, gpu.bind(call.entry, gpu_min_size=0))
    assert reports == [("declined", {"reason": "values"})] and calls == ["decide"]
    assert got[0] == "runs" and _same(call, expected[1:])


@pytest.mark.parametrize("ir_declines", (False, True), ids=("ir", "ir_declines"))
def test_a_call_whose_pack_declines_runs_on_the_cpu(
    device, fast, monkeypatch, ir_declines
):
    """``_pack`` returns None (fast's allocation decline after ``decide``
    took the call): nothing written, then IR, or the reference when IR
    declines too; traced ``routed``, ``resources``."""
    name = "planes_2x3"
    reference = importlib.import_module(gpu._REFERENCE)
    if ir_declines:
        expected = _outcome(cases.case(name), reference.dft_image)[1:]
    else:
        expected = _ir(cases.case(name))
    calls = []
    monkeypatch.setattr(fast, "_pack", _wrap(calls, "_pack", lambda *a, **k: None))
    image_part = (lambda *a, **k: fast.DECLINED) if ir_declines else fast._image_part
    monkeypatch.setattr(fast, "_image_part", _wrap(calls, "_image_part", image_part))
    reports = _traced(monkeypatch)
    call = cases.case(name)
    call.run(gpu.bind(call.entry, gpu_min_size=0))
    assert calls == ["_pack", "_image_part"]
    want = [("routed", {"reason": "resources", "cpu_path": "I"})]
    if ir_declines:
        want.append(("routed", {"reason": "resources", "cpu_path": "ref"}))
    assert reports == want
    assert _same(call, expected)  # the normalization written once


#: Each CPU route: its case, the bind options that take it, whether it needs
#: the device, and a setup (monkeypatch, fast, call) of the route.
CPU_ROUTES = {
    "floor_shape": ("complex128_mixed", {"gpu_min_size": 5 * 8 * 12 * 10 + 1}, False),
    "floor_terms": ("weights_nan_zero", {"gpu_min_size": "terms"}, False),
    "fill": ("complex64_mixed", {"gpu_min_size": 1}, False),
    "fit": ("planes_2x3", {"gpu_memory_limit": 1}, True),
    "device_busy": ("pol6_repeated", {}, True),
    "resources": ("planes_2x3", {}, True),
}


@pytest.mark.parametrize("isa", ("generic", "best"))
@pytest.mark.parametrize("route", list(CPU_ROUTES))
def test_every_cpu_route_runs_at_the_cpu_isa(request, fast, monkeypatch, route, isa):
    """PP §2.2: ``_cpu_isa`` is the instruction set of the CPU routes as of
    the share: each route's ``_image_part`` takes it, and the call has IR's
    bytes (both ISAs give the same bits, so only the argument can tell)."""
    name, options, needs_device = CPU_ROUTES[route]
    call = cases.case(name)
    if options.get("gpu_min_size") == "terms":
        options = {"gpu_min_size": _kept(call) * 12 * 10 + 1}
    held = contextlib.nullcontext()
    if needs_device:
        device = request.getfixturevalue("device")
        held = _Held(device) if route == "device_busy" else held
    expected = _expected(call)
    if route == "resources":
        monkeypatch.setattr(fast, "_pack", lambda *a, **k: None)
    isas = []
    image_part = fast._image_part

    def spy(*args, **kwargs):
        isas.append(kwargs.get("isa"))
        return image_part(*args, **kwargs)

    monkeypatch.setattr(fast, "_image_part", spy)
    reports = _traced(monkeypatch)
    with held:
        call.run(gpu.bind(call.entry, **({"gpu_min_size": 0} | options), _cpu_isa=isa))
    reason = {"floor_shape": "floor", "floor_terms": "floor"}.get(route, route)
    assert reports == [("routed", {"reason": reason, "cpu_path": "I"})]
    assert isas == [isa]
    assert _same(call, expected)


def test_the_routes_are_the_designs():
    """U-I2 (b): the CPU routes and the decision run engine IR; there is no
    ``cpu_engine`` route."""
    reasons = (gpu.FLOOR, gpu.FILL, gpu.FIT, _runtime.DEVICE_BUSY, gpu.RESOURCES)
    assert reasons == ("floor", "fill", "fit", "device_busy", "resources")
    source = Path(gpu.__file__).read_text(encoding="utf-8")
    assert "cpu_engine" not in source
    # decide, _cpu's _image_part, and the prewarm's decide (_prewarm_run)
    assert re.findall(r"\bengine=(\w+)", source) == ["_IR"] * 4
    assert gpu._IR == "I"


# ---------------------------------------------------------------------------------------------- rates and sharing (GD 7)
class _Rated:
    """A fast imager with only ``RATES`` (for ``_cpu_rates`` and ``_rates``)."""

    def __init__(self, rates):
        self.RATES = rates


_IR_RATE = gpu._CPU_RATE["dft_image"]


@pytest.mark.parametrize(
    "rates, want",
    [
        (None, _IR_RATE),  # no RATES at all (the stand-in)
        ({"I": None}, _IR_RATE),  # the fast imager's until its benchmarks
        ({"I": {"dft_image": (2.0e9, 1.0e9, 0.5e9)}}, (2.0e9, 1.0e9, 0.5e9)),
        ({"I": {"dft_image": [2.0e9, None, 5]}}, (2.0e9, _IR_RATE[1], 5.0)),
        ({"I": {"dft_image": (True, -1.0, math.nan)}}, _IR_RATE),
        ({"I": {"dft_image": (math.inf, 0.0, "1e9")}}, _IR_RATE),
        ({"I": {"dft_image": (2.0e9, 1.0e9)}}, _IR_RATE),  # not one per path
        ({"I": {"dft_image_uv_sampling": (2.0e9, 1.0e9, 0.5e9)}}, _IR_RATE),
        ({"X": {"dft_image": (2.0e9, 1.0e9, 0.5e9)}}, _IR_RATE),  # another engine
    ],
)
def test_irs_rates_are_the_fast_imagers_where_it_has_them(rates, want):
    """``RATES = {"I": {entry: (path 0, path 1, path 2)}}`` in terms/s of one
    thread, value by value; the module's table for every missing or invalid one."""
    fast = object() if rates is None else _Rated(rates)
    got = gpu._cpu_rates(fast, "dft_image")
    assert got == want and all(type(r) is float for r in got)


#: (T, the threads of IR's estimate) in a process whose CPU affinity set has 4
#: of the machine's 24 logical CPUs (a Dask worker's or a container's set).
AFFINITY_THREADS = ((1, 1), (2, 2), (4, 4), (6, 4), (24, 4), (0, 4), (-1, 4))


@pytest.mark.parametrize("threads, used", AFFINITY_THREADS)
def test_the_estimates_take_irs_rates_at_the_calls_threads(monkeypatch, threads, used):
    """IR's one-thread rates times min(T, the process's logical CPUs), its CPU
    affinity set (T <= 0: all of them), not ``os.cpu_count()`` (review round
    2, R2)."""
    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: {0, 5, 6, 11}, raising=False
    )
    monkeypatch.setattr(os, "cpu_count", lambda: 24)
    fast = _Rated({"I": {"dft_image": (4.0e9, 2.0e9, 1.0e9)}})
    case = cases.case("planes_2x3").replace(processing_function_threads=threads)
    call = gpu._named(case.entry, case.args, case.kwargs)
    assert gpu._cpus() == 4
    for code in (0, 1, 2):
        assert gpu._rates(fast, call, code) == (
            gpu._gpu_rate("dft_image", code, 12 * 10),
            (4.0e9, 2.0e9, 1.0e9)[code] * used,
        )
    rows = case.values["uvw"].shape[0] * case.values["uvw"].shape[1]
    host, per_row = gpu._GPU_HOST_S
    assert gpu._seconds(call, 50, (1.0e6, 2.0e6)) == (
        host + per_row * rows + 50 * 120 / 1.0e6,
        50 * 120 / 2.0e6,
    )


def test_without_affinity_sets_the_cpus_are_the_machines(monkeypatch):
    """A platform without ``os.sched_getaffinity``: ``os.cpu_count()``, at
    least 1."""
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert gpu._cpus() == 6
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert gpu._cpus() == 1


def test_the_fill_rule_reads_the_fast_imagers_rates(device, fast, monkeypatch):
    """The tiny call that the estimates route ``fill`` (above) runs on the GPU
    when IR's one-thread rates are 1 term/s."""
    rates = {"I": {e: (1.0, 1.0, 1.0) for e in gpu._PARAMETERS}}
    monkeypatch.setattr(fast, "RATES", rates, raising=False)
    reports = _traced(monkeypatch)
    _check(cases.case("complex64_mixed"), gpu_min_size=1)
    ((path, fields),) = reports
    assert path == "gpu" and fields["cpu_rows"] == 0


def _auto(n_l, terms, rates, factors=(1.0, 1.0)):
    return gpu._share_rows("auto", n_l, terms, rates, factors)


def _f(rates):
    """The CPU's fraction R_cpu / (R_cpu + R_gpu) of ``(R_gpu, R_cpu)``."""
    return rates[1] / (rates[1] + rates[0])


def _step(rates, side, predicate):
    """``rates`` with the rate of ``side`` (0 the GPU's, 1 the CPU's) moved up
    by ulps until ``predicate(f)``."""
    rates = list(rates)
    for _ in range(64):
        rates[side] = float(np.nextafter(rates[side], np.inf))
        if predicate(_f(rates)):
            return tuple(rates)
    raise AssertionError("no such rates")


def _at(f):
    """``(R_gpu, R_cpu)`` whose CPU fraction is ``f`` exactly."""
    rates = (1.0 - f, f)
    assert _f(rates) == f
    return rates


def test_auto_shares_within_its_bounds_on_the_cpu():
    """f in ``_SHARE_BOUNDS`` (low, high), both bounds included (40 rows: 10
    tiles; parts of 1,000 s); the GPU takes its 1 - f in whole tiles."""
    b0, b1 = gpu._SHARE_BOUNDS
    assert 0.0 < b0 < 0.5 < b1 < 1.0
    low, high = _at(b0), _at(b1)
    assert _auto(40, 1e3, low) == gpu._tile_rows(1.0 - b0, 40) > 4
    assert _auto(40, 1e3, high) == gpu._tile_rows(1.0 - b1, 40) == 4  # 1 tile
    below = _step(low, 0, lambda f: f < b0)
    above = _step(high, 1, lambda f: f > b1)
    assert _auto(40, 1e3, below) == 40 and _auto(40, 1e3, above) == 40
    assert _auto(40, 1e3, (1.0, 1.0)) == 20


@pytest.mark.parametrize(
    "rates, r_s, short",
    [
        ((1.0, 1.0), 8, "both"),  # f = 1/2: 2 of 4 tiles, both parts terms / 2
        ((1.0, 2.0), 4, "gpu"),  # f = 2/3: 1 tile, the GPU's part terms / 4
        ((2.0, 1.0), 12, "cpu"),  # f = 1/3: 3 tiles, the CPU's part terms / 4
    ],
)
def test_auto_needs_parts_of_at_least_a_fifth_of_a_second(rates, r_s, short):
    """16 rows (4 tiles), at the terms that make the shorter part exactly
    0.2 s, and at one ulp fewer terms."""
    terms = 0.4 if short == "both" else 0.8
    parts = (terms * r_s / 16 / rates[0], terms * (16 - r_s) / 16 / rates[1])
    assert min(parts) == 0.2
    assert _auto(16, terms, rates) == r_s
    assert _auto(16, float(np.nextafter(terms, 0.0)), rates) == 16


@pytest.mark.parametrize(
    "n_l, rates, r_s",
    [
        (40, (2.0, 1.0), 28),  # the GPU's 2/3 of 10 tiles: 6.67 -> 7
        (40, (1.0, 2.0), 12),  # its 1/3 of 10 tiles: 3.33 -> 3
        (40, (7.0, 3.0), 28),  # its 0.7 of 10 tiles: 7
        (12, (1.0, 1.0), 8),  # 1/2 of 3 tiles: 1.5 -> 2 (ties to even)
        (20, (1.0, 1.0), 8),  # 1/2 of 5 tiles: 2.5 -> 2 (ties to even)
        (13, (3.0, 1.0), 12),  # 3/4 of 4 tiles: the CPU has the last row only
        (5, (1.0, 1.0), 4),  # 1/2 of 2 tiles: the CPU has row 4 only
        (8, (4.0, 1.0), 8),  # 0.8 of 2 tiles: 1.6 -> 2, none left to the CPU
        (8, (1.0, 9.0), 8),  # 0.1 of 2 tiles: 0.2 -> 0, none to the GPU
        (4, (1.0, 1.0), 4),  # one tile: never shared
    ],
)
def test_auto_rounds_to_whole_tiles_with_one_on_each_side(monkeypatch, n_l, rates, r_s):
    assert _auto(n_l, 1e6, rates) == r_s
    # also without the parts' minimum (which a tile-less side never reaches)
    monkeypatch.setattr(gpu, "_SHARE_MIN_S", 0.0)
    assert _auto(n_l, 1e6, rates) == r_s


def test_auto_takes_the_rates_times_their_calibration():
    assert _auto(16, 1e6, (1.0, 1.0)) == 8
    assert _auto(16, 1e6, (1.0, 1.0), (1.0, 3.0)) == 4  # f = 3/4
    assert _auto(16, 1e6, (1.0, 1.0), (3.0, 1.0)) == 12  # f = 1/4
    assert _auto(16, 1e6, (1.0, 1.0), (1.0, 0.0)) == 16  # no CPU rate
    assert _auto(16, 1e6, (math.nan, 1.0)) == 16
    assert _auto(16, 1e6, (1.0, math.inf)) == 16


@pytest.mark.parametrize(
    "share, n_l, r_s",
    [
        ("off", 13, 13),
        (0.0, 13, 0),
        (4 / 13, 13, 4),
        (0.3, 13, 4),  # 1.2 tiles
        (0.5, 13, 8),
        (0.75, 13, 12),
        (1.0, 13, 13),
        (0.3, 33, 12),  # 2.7 tiles
        (0.5, 33, 16),  # 4.5 tiles: 4 (ties to even)
    ],
)
def test_a_forced_share_is_its_whole_tiles(share, n_l, r_s):
    """A GPU fraction (or ``"off"``) whatever the rates and the terms."""
    for terms, rates in ((1e-9, (1.0, 1.0)), (1e9, (1.0, 0.0))):
        assert gpu._share_rows(share, n_l, terms, rates) == r_s


def test_the_calibration_of_a_shared_calls_walls():
    """Measured terms/s over the estimate, for each part; no measure from a
    wall below the parts' minimum."""
    assert gpu._calibrated((2.0, 4.0), 10.0, 0.5, 3.0, 0.25) == (10.0, 3.0)
    assert gpu._calibrated((2.0, 4.0), 10.0, 0.2, 3.0, 0.2) == pytest.approx(
        (25.0, 3.75), rel=1e-15
    )
    short = float(np.nextafter(0.2, 0.0))
    assert gpu._calibrated((2.0, 4.0), 10.0, short, 3.0, 0.5) is None
    assert gpu._calibrated((2.0, 4.0), 10.0, 0.5, 3.0, short) is None


def test_a_shared_call_sets_the_calibration_of_its_entry_and_path(calibration):
    def run(code, r_gpu):
        return types.SimpleNamespace(
            call=types.SimpleNamespace(entry="dft_image"),
            code=code,
            samples=10,
            n_l=12,
            n_m=5,
            r_gpu=r_gpu,
            rates=(100.0, 50.0),
        )

    # the GPU: 10 x 5 x 8 = 400 terms in 0.5 s, estimated 100 terms/s; the
    # CPU: 10 x 5 x 4 = 200 terms in 0.25 s, estimated 50
    gpu._calibrate(run(1, 8), {"device_s": 0.5, "cpu_s": 0.25})
    assert calibration.factors == {("dft_image", 1): (8.0, 16.0)}
    assert calibration.get(("dft_image", 1)) == (8.0, 16.0)
    assert calibration.get(("dft_image", 0)) == (1.0, 1.0)
    # no CPU band, no GPU rows, a short wall: no measure
    for r_gpu, walls in ((12, (0.5, 0.25)), (0, (0.5, 0.25)), (8, (0.1, 0.25))):
        gpu._calibrate(run(2, r_gpu), {"device_s": walls[0], "cpu_s": walls[1]})
    assert set(calibration.factors) == {("dft_image", 1)}


def _parts(monkeypatch, fast):
    """The fast imager's ``_image_part`` calls (the stand-in's or the built
    module's) as ``(rows, write_normalization, engine, isa)``."""
    parts = []
    image_part = fast._image_part

    def spy(entry, *args, rows, write_normalization=False, engine="auto", **kwargs):
        parts.append((rows, write_normalization, engine, kwargs.get("isa", "best")))
        return image_part(
            entry,
            *args,
            rows=rows,
            write_normalization=write_normalization,
            engine=engine,
            **kwargs,
        )

    monkeypatch.setattr(fast, "_image_part", spy)
    return parts


def _assert_same(call, expected, what):
    image, normalization = expected
    differ = (
        _differing(call.values["image"], image),
        _differing(call.values["normalization"], normalization),
    )
    assert differ == (0, 0), (
        f"differing (image, normalization) elements, {what}: {differ}"
    )


def _shared(call, monkeypatch, fast, **options):
    """Run ``call`` by ``bind(entry, gpu_min_size=0, **options)`` and check
    both outputs' bytes against the unshared call's (``_share="off"``, on
    copies) and IR's; the trace line's fields and the ``_image_part`` calls of
    the shared call."""
    ir = _expected(call)
    unshared = call.replace(
        image=call.values["image"].copy(),
        normalization=call.values["normalization"].copy(),
    )
    unshared.run(gpu.bind(call.entry, gpu_min_size=0, _share="off"))
    _assert_same(unshared, ir, "unshared against IR")
    parts = _parts(monkeypatch, fast)
    reports = _traced(monkeypatch)
    call.run(gpu.bind(call.entry, **({"gpu_min_size": 0} | options)))
    _assert_same(call, ir, "against IR")
    _assert_same(
        call,
        (unshared.values["image"], unshared.values["normalization"]),
        "against the unshared call",
    )
    ((path, fields),) = reports
    assert path == gpu.GPU
    return fields, parts


#: Forced GPU fractions (GD 7): one tile (the GPU's first 4 rows), none (a
#: band from row 0), 0.3, 0.5, all but the last tile (the CPU has 1 row of 13
#: or 33, 4 of 12) and every row.
FORCED = ("rows_4", 0.0, 0.3, 0.5, "last_tile", 1.0)
#: An odd shape (33 rows), a non-injective map, planes, and 13 rows.
SHARED = ("shape_33x17", "pol_collapse", "planes_2x3", "rows_13")
ROWS_13 = dict(w="mixed", n_l=13, n_m=9, m_time=2, n_time=6, prior="random", seed=13)


def _shared_case(name):
    return cases.synth(**ROWS_13) if name == "rows_13" else cases.case(name)


def _fraction(share, n_l):
    tiles = -(-n_l // 4)
    if share == "rows_4":
        return 4 / n_l
    if share == "last_tile":
        return (tiles - 1) / tiles
    return share


@pytest.mark.parametrize("share", FORCED, ids=str)
@pytest.mark.parametrize("name", SHARED)
def test_a_forced_share_is_the_unshared_call_and_ir(
    device, fast, monkeypatch, name, share
):
    """Through ``_image_part(rows=(r_s, n_l), write_normalization=False,
    engine="I")`` (P21), traced ``cpu_rows``, ``cpu_path`` and ``cpu_s``."""
    call = _shared_case(name)
    n_l = call.values["image"].shape[3]
    fraction = _fraction(share, n_l)
    r_s = min(n_l, 4 * round(fraction * -(-n_l // 4)))
    fields, parts = _shared(call, monkeypatch, fast, _share=fraction)
    assert fields["cpu_rows"] == n_l - r_s
    if r_s < n_l:
        assert parts == [((r_s, n_l), False, "I", "best")]
        assert fields["cpu_path"] == "I" and fields["cpu_s"] > 0.0
    else:
        assert parts == [] and fields["cpu_path"] is None and fields["cpu_s"] == 0.0
    if share == "last_tile":
        assert n_l - r_s == (n_l - 1) % 4 + 1
    if share == 0.0:
        assert r_s == 0 and fields["bands"] == 0


def test_a_shared_band_runs_at_the_cpu_isa(device, fast, monkeypatch):
    call = cases.case("pol_collapse")
    fields, parts = _shared(call, monkeypatch, fast, _share=0.5, _cpu_isa="generic")
    assert parts == [((8, 12), False, "I", "generic")] and fields["cpu_rows"] == 4


@pytest.mark.parametrize("threads", (1, 6, 0))
def test_a_shared_call_at_any_thread_count(device, fast, monkeypatch, threads):
    call = cases.case("planes_2x3").replace(processing_function_threads=threads)
    fields, parts = _shared(call, monkeypatch, fast, _share=0.5)
    assert parts == [((8, 12), False, "I", "best")] and fields["cpu_rows"] == 4


def _rated(monkeypatch, fast, gpu_rate, cpu_rate):
    """IR's one-thread rate (every entry and path) in the fast imager's
    ``RATES``, and the GPU's estimate, for the "auto" share."""
    rates = {"I": {e: (cpu_rate,) * 3 for e in gpu._PARAMETERS}}
    monkeypatch.setattr(fast, "RATES", rates, raising=False)
    monkeypatch.setattr(gpu, "_gpu_rate", lambda entry, code, pixels: gpu_rate)


@pytest.mark.parametrize("cpu_rate, cpu_rows", [(1.0e3, 4), (1.0e2, 0), (1.0e5, 0)])
def test_auto_shares_a_call_by_the_rates(
    device, fast, monkeypatch, calibration, cpu_rate, cpu_rows
):
    """The default ``_share="auto"`` with the GPU's estimate at 3e3 terms/s
    and IR's ``RATES`` at 1e3 (f = 1/4: the last of 3 tiles on the CPU), 1e2
    (f = 1/31) and 1e5 (f = 0.97): every part takes seconds at these rates.
    The walls of these tiny parts calibrate nothing."""
    _rated(monkeypatch, fast, 3.0e3, cpu_rate)
    fields, parts = _shared(cases.case("planes_2x3"), monkeypatch, fast)
    assert fields["cpu_rows"] == cpu_rows
    assert parts == ([((8, 12), False, "I", "best")] if cpu_rows else [])
    assert fields["cpu_path"] == ("I" if cpu_rows else None)
    assert calibration.factors == {}


def test_auto_takes_the_calibrated_rates(device, fast, monkeypatch, calibration):
    """f = 1/31 by the estimates (no share, above); the calibration of the
    entry's dominant path, 10 times IR's estimate, makes it 1/4."""
    _rated(monkeypatch, fast, 3.0e3, 1.0e2)
    call = cases.case("planes_2x3")
    named = gpu._named(call.entry, call.args, call.kwargs)
    code = gpu._dominant_code(named, named.geometry[2])
    calibration.set((call.entry, code), (1.0, 10.0))
    fields, parts = _shared(call, monkeypatch, fast)
    assert fields["cpu_rows"] == 4 and parts == [((8, 12), False, "I", "best")]


def test_a_shared_call_calibrates_the_next_auto_share(
    device, fast, monkeypatch, calibration
):
    """With the walls' minimum at 0 s, a forced share's ``device_s`` and
    ``cpu_s`` set the factors of its entry and dominant path."""
    monkeypatch.setattr(gpu, "_SHARE_MIN_S", 0.0)
    call = cases.case("planes_2x3")
    named = gpu._named(call.entry, call.args, call.kwargs)
    code = gpu._dominant_code(named, named.geometry[2])
    rates = gpu._rates(fast, named, code)
    fields, parts = _shared(call, monkeypatch, fast, _share=0.5)
    per_row = fields["samples"] * 10
    want = (
        per_row * 8 / fields["device_s"] / rates[0],
        per_row * 4 / fields["cpu_s"] / rates[1],
    )
    assert set(calibration.factors) == {(call.entry, code)}
    assert calibration.factors[(call.entry, code)] == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("failure", ("declined", "raises", "after_a_gpu_failure"))
def test_a_failed_cpu_band_raises_after_the_gpu_part(
    device, fast, monkeypatch, failure
):
    """A band whose ``_image_part`` declines or raises (a stub that writes
    nothing): ``RuntimeError`` once the GPU has written its rows of every
    plane (``planes_written``), the note, the band's rows unchanged; a GPU
    failure (``_fail_plane=2``) wins over a band that raised."""
    call = _three_planes()
    prior = call.values["image"].copy()
    image, normalization = _ir(call)

    def band(entry, *args, rows, **kwargs):
        if failure == "declined":
            return fast.DECLINED
        raise ValueError("a stub band")

    monkeypatch.setattr(fast, "_image_part", band)
    reports = _traced(monkeypatch)
    options = {"_fail_plane": 2} if failure == "after_a_gpu_failure" else {}
    message = {
        "declined": "the CPU band (rows 8 to 11) returned 'declined', not 'I'",
        "raises": "the CPU band (rows 8 to 11) raised ValueError: a stub band",
        "after_a_gpu_failure": "injected launch failure at plane 2",
    }[failure]
    with pytest.raises(RuntimeError, match=re.escape(message)) as e:
        call.run(gpu.bind(call.entry, gpu_min_size=0, _share=0.5, **options))
    written = 1 if failure == "after_a_gpu_failure" else 3
    band_clause = (
        "which its CPU band, which returned 'declined', left unchanged"
        if failure == "declined"
        else "which its CPU band, which raised, may have written in part"
    )
    assert e.value.planes_written == written
    assert e.value.__notes__ == [
        "dft_image=gpu: the call wrote the normalization and the image of "
        f"{written} of its planes with samples (in order), the later ones "
        f"unchanged (but for the rows 8 to 11, {band_clause})"
    ]
    if failure == "raises":
        assert isinstance(e.value.__cause__, ValueError)
    got = call.values["image"]
    assert _differing(call.values["normalization"], normalization) == 0
    assert _differing(got[:written, ..., :8, :], image[:written, ..., :8, :]) == 0
    assert _differing(got[written:], prior[written:]) == 0
    assert _differing(got[..., 8:, :], prior[..., 8:, :]) == 0
    ((path, fields),) = reports
    assert path == "gpu" and fields["planes"] == written and fields["cpu_rows"] == 4
    assert fields["cpu_path"] == ("declined" if failure == "declined" else None)


# ---------------------------------------------------------------------------------------------- no CUDA below the floor (GD 10)
#: Every import of a ``cupy*`` package whose importing frame is AstroVIPER's
#: is recorded (a meta-path finder for first imports; ``__import__`` and
#: ``importlib.import_module`` for the cached ones, as zarr imports CuPy
#: itself when the reference's package is imported).
WATCH = r"""
import builtins, importlib, importlib.abc, importlib.util, os, sys

PACKAGE = os.path.dirname(importlib.util.find_spec("astroviper").origin) + os.sep
MACHINERY = ("<frozen importlib", importlib.__file__)
imported = []


def is_cupy(name, level=0):
    return level == 0 and isinstance(name, str) and name.partition(".")[0].startswith("cupy")


def record(name, frame):
    while frame and frame.f_code.co_filename.startswith(MACHINERY):
        frame = frame.f_back
    if frame and frame.f_code.co_filename.startswith(PACKAGE):
        imported.append(f"{name} from {frame.f_code.co_filename}:{frame.f_lineno}")


class Watch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if is_cupy(name):
            record(name, sys._getframe(1))
        return None


original_import, original_import_module = builtins.__import__, importlib.import_module


def watched_import(name, globals=None, locals=None, fromlist=(), level=0):
    if is_cupy(name, level):
        record(name, sys._getframe(1))
    return original_import(name, globals, locals, fromlist, level)


def watched_import_module(name, package=None):
    if is_cupy(name):
        record(name, sys._getframe(1))
    return original_import_module(name, package)


sys.meta_path.insert(0, Watch())
builtins.__import__ = watched_import
importlib.import_module = watched_import_module
"""

NO_CUPY = (
    WATCH
    + FAST_SETUP
    + r"""
import json

from astroviper._kernels.gpu import _runtime

reports = []
gpu.report_path = lambda kernel, path, **fields: reports.append([path, fields])
same = []
for name, extra in (("complex128_mixed", 1), ("weights_nan_zero", 0)):
    call = cases.case(name)
    bound = gpu._shape_bound(call.entry, call.args, call.kwargs)
    copies = call.replace(
        image=call.values["image"].copy(),
        normalization=call.values["normalization"].copy(),
    )
    twin.ir_twin(call.entry, *copies.args, small_angle="P", **copies.kwargs)
    # above the shape bound: the floor before decide; at it: by the kept terms
    gpu.bind(call.entry, gpu_min_size=bound + extra)(*call.args, **call.kwargs)
    same.append(
        all(
            np.array_equal(
                np.ascontiguousarray(call.values[k]).view(np.uint8),
                np.ascontiguousarray(copies.values[k]).view(np.uint8),
            )
            for k in ("image", "normalization")
        )
    )
print("RESULT", json.dumps({
    "fast": FAST,
    "reports": reports,
    "same": same,
    "imported": imported,
    "device": _runtime._device is not None,
    "cupy": "cupy" in sys.modules,
}))
"""
)


def test_a_call_below_the_floor_imports_no_cupy(run_python):
    result = _fresh(run_python, NO_CUPY)
    routed = ["routed", {"reason": "floor", "cpu_path": "I"}]
    assert result["reports"] == [routed, routed] and result["same"] == [True, True]
    assert result["imported"] == [] and result["device"] is False
    if result["fast"] == "stand-in":  # else the reference's package imports zarr
        assert result["cupy"] is False


# ---------------------------------------------------------------------------------------------- errors and memory (GD 11)
def _three_planes():
    """Three planes with samples, 12 x 10 pixels, a random prior image."""
    return cases.synth(w="mixed", m_time=3, n_time=6, prior="random", seed=20261121)


@pytest.mark.parametrize("share", ("off", 0.5))
def test_a_launch_failure_in_plane_2_of_3(device, fast, monkeypatch, share):
    call = _three_planes()
    prior = call.values["image"].copy()
    image, normalization = _ir(call)
    reports = _traced(monkeypatch)
    with pytest.raises(RuntimeError, match="injected launch failure at plane 2") as e:
        call.run(gpu.bind(call.entry, gpu_min_size=0, _fail_plane=2, _share=share))
    assert e.value.planes_written == 1
    rows = 12 if share == "off" else 8  # the GPU's rows: [0, r_s)
    note = (
        "dft_image=gpu: the call wrote the normalization and the image of 1 of its "
        "planes with samples (in order), the later ones unchanged"
    )
    if share != "off":
        note += " (but for the rows 8 to 11, which its CPU band wrote in every plane)"
    assert e.value.__notes__ == [note]
    got = call.values["image"]
    assert _differing(call.values["normalization"], normalization) == 0
    assert _differing(got[0], image[0]) == 0
    assert _differing(got[1:, ..., :rows, :], prior[1:, ..., :rows, :]) == 0
    assert _differing(got[1:, ..., rows:, :], image[1:, ..., rows:, :]) == 0
    assert _differing(got[1:], prior[1:]) > 0 or rows == 12
    ((path, fields),) = reports
    assert path == "gpu" and fields["planes"] == 1 and fields["cpu_rows"] == 12 - rows


def test_a_kept_exception_keeps_no_buffer_of_the_call(device, fast, monkeypatch):
    """After a GPU call fails (a launch failure in plane 2), its exception,
    kept (pytest's ``excinfo``, or a Dask worker's failed task), holds neither
    the run (its device ``l`` and ``m``), the stored samples nor the call's
    geometry: they are collected, and the pool's blocks in use are those
    before the call (review round 2, R6)."""
    refs = {}
    init, pack = gpu._Run.__init__, fast._pack

    def keep_run(self, *args, **kwargs):
        init(self, *args, **kwargs)
        refs["run"], refs["geometry"] = weakref.ref(self), weakref.ref(self.n)

    def keep_pack(*args, **kwargs):
        packed = pack(*args, **kwargs)
        refs["samples"] = weakref.ref(packed[4])
        return packed

    monkeypatch.setattr(gpu._Run, "__init__", keep_run)
    monkeypatch.setattr(fast, "_pack", keep_pack)
    call = _three_planes()
    gc.collect()
    used = device.pool.used_bytes()
    with pytest.raises(RuntimeError, match="injected launch failure") as kept:
        call.run(gpu.bind(call.entry, gpu_min_size=0, _fail_plane=2, _share="off"))
    gc.collect()
    assert kept.value.planes_written == 1 and len(refs) == 3
    assert {name: ref() is None for name, ref in refs.items()} == dict.fromkeys(
        refs, True
    )
    assert device.pool.used_bytes() == used


FORKED = (
    FAST_SETUP
    + r"""
import json, os, signal, threading

from astroviper._kernels.gpu import _runtime


def bits(a):
    return np.ascontiguousarray(a).reshape(-1).view(np.uint8)


def right():
    call = cases.case("complex128_mixed")
    copies = call.replace(
        image=call.values["image"].copy(),
        normalization=call.values["normalization"].copy(),
    )
    twin.ir_twin(call.entry, *copies.args, small_angle="P", **copies.kwargs)
    call.run(gpu.bind(call.entry, gpu_min_size=0))
    return all(
        np.array_equal(bits(call.values[k]), bits(copies.values[k]))
        for k in ("image", "normalization")
    )


first = right()
device = _runtime.require_device()
held, release = threading.Event(), threading.Event()


def gpu_call():  # in flight at the fork: holds the device
    with device.lock:
        held.set()
        release.wait()


thread = threading.Thread(target=gpu_call)
thread.start()
held.wait()
read, write = os.pipe()
pid = os.fork()
if pid == 0:
    signal.alarm(30)
    call = cases.case("complex128_mixed")
    before = [bits(call.values[k]).copy() for k in ("image", "normalization")]
    try:
        call.run(gpu.bind(call.entry, gpu_min_size=0))
        message = "ran"
    except RuntimeError as e:
        message = str(e)
    unchanged = all(
        np.array_equal(bits(call.values[k]), b)
        for k, b in zip(("image", "normalization"), before)
    )
    os.write(write, json.dumps([message, unchanged]).encode())
    os._exit(0)
os.close(write)
release.set()
thread.join()
status = os.waitpid(pid, 0)[1]
child = json.loads(os.read(read, 9999).decode())
print("RESULT", json.dumps(
    {"fast": FAST, "first": first, "status": status, "child": child, "after": right()}
))
"""
)


def test_a_process_forked_during_a_gpu_call_raises(device, run_python):
    """The child of a process that opened the device raises at once and
    writes nothing; the parent's calls before and after are IR's bytes."""
    result = _fresh(run_python, FORKED)
    assert result["first"] is True and result["after"] is True
    assert result["status"] == 0
    message, unchanged = result["child"]
    assert message.startswith("the CUDA device was opened before this process")
    assert unchanged is True


def _high_water():
    """A CuPy memory hook: the high-water mark of the pool memory that the
    hooked thread's allocations hold (bytes, rounded as the pool rounds)."""
    from cupy.cuda import memory_hook

    class HighWater(memory_hook.MemoryHook):
        name = "dft_image_gpu_high_water"

        def __init__(self):
            self.live, self.used, self.high = {}, 0, 0

        def malloc_postprocess(self, **kwargs):
            self.live[kwargs["mem_ptr"]] = kwargs["mem_size"]
            self.used += kwargs["mem_size"]
            self.high = max(self.high, self.used)

        def free_postprocess(self, **kwargs):
            self.used -= self.live.pop(kwargs["mem_ptr"], 0)

    return HighWater()


def _memory_case():
    """GD 11's size: 2 planes of 256 x 256 pixels, 3,000 samples (one
    polarization, complex128, true w)."""
    return cases.synth(
        n_l=256,
        n_m=256,
        cell=1.0e-4,
        n_time=30,
        n_baseline=100,
        n_pol=1,
        m_time=2,
        w="true",
        turns=40.0,
        seed=20261122,
    )


def _gd_device_bytes(run, c, nc, n_plane):
    """GD §6's device memory of a call: the pixel list 20 P_b and sums
    16 NC P_b of its largest band, the tile maxima 8 n_tiles, a plane's
    samples once (32 + 8 c NC) N_plane (they fit), and per sample block,
    twice, the phasors 16 (n_lb + n_m) S_B and the path bytes n_t S_B, with
    GD's S_B the plan's samples per launch (``_block``)."""
    r0, r1 = max(run.bands, key=lambda b: b[1] - b[0])
    n_lb, n_ct = r1 - r0, gpu._column_tiles(run.n_m)[0]
    p_b, n_t = n_lb * run.n_m, -(-n_lb // 4) * n_ct
    n_tiles = -(-run.n_l // 4) * n_ct
    s_b = run._block(r0, r1)
    return (
        (20 + 16 * nc) * p_b
        + 8 * n_tiles
        + (32 + 8 * c * nc) * n_plane
        + 2 * (16 * (n_lb + run.n_m) + n_t) * s_b
    )


def _gd_host_bytes(run, c, nc, n_s, n_rows, n_vis_chan, n_pol):
    """GD §6's host memory of a call, as amended by step 1 (one plane's sums,
    16 B a chain and pixel): the stored samples (32 + 8 c NC_tot) N_s, the
    collect temporaries 50 B x rows x n_vis_chan x n_pol (a row block <=
    2^16), the normalization staging 16 B a valid entry, the pixel arrays
    36 P, the write buffers 24 P_b, two pinned sample blocks 2 (32 + 16 NC)
    S_B, and the plane's sums 16 NC_tot P."""
    r0, r1 = max(run.bands, key=lambda b: b[1] - b[0])
    p, p_b = run.n_l * run.n_m, (r1 - r0) * run.n_m
    rows = min(n_rows, 1 << 16)
    s_b = run._block(r0, r1)
    return (
        (32 + 8 * c * nc) * n_s
        + 50 * rows * n_vis_chan * n_pol
        + 16 * rows * n_vis_chan * n_pol
        + 36 * p
        + 24 * p_b
        + 2 * (32 + 16 * nc) * s_b
        + 16 * nc * p
    )


#: The launch plans of the memory test: the default (one band), 16 bands of
#: 16 rows (a band's buffers are released before the next band's), and a
#: block longer than any plane's samples (the launch buffers stay within them).
MEMORY_PLANS = {
    "default": {},
    "bands_16": {"_band_rows": 16, "_block": 512},
    "block_4096": {"_block": 4096},
}


@pytest.mark.parametrize("plan", list(MEMORY_PLANS))
def test_the_memory_of_a_call_is_within_the_design(
    device, fast, monkeypatch, request, plan
):
    """The pool's high-water mark <= ``_Run.need()`` <= GD §6's device
    bytes, and the host's tracemalloc peak <= GD §6's host bytes (as
    amended) + 512 B, for one 2 x 256 x 256 call of 3,000 samples (no
    oracle at this size)."""
    runs = []
    prepare = gpu._Run.prepare

    def keep(self):
        runs.append(self)
        return prepare(self)

    monkeypatch.setattr(gpu._Run, "prepare", keep)
    reports = _traced(monkeypatch)
    function = gpu.bind("dft_image", gpu_min_size=0, **MEMORY_PLANS[plan])
    _memory_case().run(function)  # compiles the kernels, outside the measurement
    runs.clear()
    reports.clear()
    call = _memory_case()
    hook = _high_water()
    tracemalloc.start()
    try:
        with hook:
            call.run(function)
        host_peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    (run,) = runs
    ((path, fields),) = reports
    assert path == "gpu" and fields["samples"] == 3000 and fields["planes"] == 2
    assert fields["chains"] == [1, 1]
    assert fields["bands"] == (16 if plan == "bands_16" else 1)
    need = run.need()
    device_bound = _gd_device_bytes(run, c=2, nc=1, n_plane=1500)
    host_bound = _gd_host_bytes(
        run, c=2, nc=1, n_s=3000, n_rows=3000, n_vis_chan=1, n_pol=1
    )
    measured = dict(
        device_high_water=hook.high,
        device_need=need,
        device_gd6=device_bound,
        host_peak=host_peak,
        host_gd6=host_bound,
    )
    for key, value in measured.items():
        request.node.user_properties.append((key, value))  # in a junit XML
    assert fields["device_bytes"] == need
    assert 0 < hook.high <= need <= device_bound, measured
    assert host_peak <= host_bound + 512, measured


def _measured(call, function, monkeypatch):
    """Run ``call`` by ``function`` under :func:`_high_water`: its
    :class:`_Run` and the pool's high-water mark."""
    runs = []
    prepare = gpu._Run.prepare

    def keep(self):
        runs.append(self)
        return prepare(self)

    monkeypatch.setattr(gpu._Run, "prepare", keep)
    hook = _high_water()
    with hook:
        call.run(function)
    (run,) = runs
    return run, hook.high


#: The default launch plan (no ``_block``: each band its own block) with the
#: upload chunk and the band shrunk (review round 2, H6): ``(_CHUNK,
#: _BAND_PIXELS)``, so that a plane takes several chunks and an image several
#: bands of 4 rows or more (e.g. 33 x 17 pixels: 8 of 4 rows and one of 1; of
#: 12, 12 and 9 rows; 7 x 131: 4 and 3 rows).
SHRUNK = {"chunk_7,band_64": (7, 64), "chunk_7,band_256": (7, 256)}
SHRUNK_CASES = (
    "shape_33x17",
    "shape_7x131",
    "uv_shape_7x131",
    "planes_2x3",
    "uv_planes",
    "pol6_repeated",
    "float32_mixed",
)


@pytest.mark.parametrize("plan", list(SHRUNK))
@pytest.mark.parametrize("name", SHRUNK_CASES)
def test_shrunk_chunks_and_bands_are_ir_bit_for_bit(
    request, device, fast, monkeypatch, name, plan
):
    """Planes of several upload chunks (``_CHUNK`` 7: the transitions
    between chunks) in several bands, the last one short, by the default
    rule's blocks: IR's bytes, and the pool's high-water mark within
    ``_Run.need()``, the trace's ``device_bytes``."""
    chunk, band = SHRUNK[plan]
    call = cases.case(name)
    image, normalization = _expected(call)
    monkeypatch.setattr(gpu, "_CHUNK", chunk)
    monkeypatch.setattr(gpu, "_BAND_PIXELS", band)
    reports = _traced(monkeypatch)
    run, high = _measured(call, gpu.bind(call.entry, gpu_min_size=0), monkeypatch)
    request.node.user_properties += [("bands", run.bands), ("high", high)]
    assert _differing(call.values["image"], image) == 0
    assert _differing(call.values["normalization"], normalization) == 0
    ((path, fields),) = reports
    assert path == "gpu" and fields["bands"] == len(run.bands)
    assert max(np.diff(_plane_start(call))) > chunk  # a plane of several chunks
    assert 0 < high <= run.need() == fields["device_bytes"]


@pytest.mark.parametrize("entry", ("dft_image", "dft_image_uv_sampling"))
def test_a_short_last_band_with_a_longer_block_is_within_need(
    request, device, fast, monkeypatch, entry
):
    """R1 of review round 2: each band has its own launch block (about
    ``TARGET_MS`` of work: the fewer its pixels, the more samples), so a short
    last band can hold more device memory than the largest band, which
    ``need()`` counted alone. 68 x 16 pixels in bands of 64 and 4 rows
    (``_BAND_PIXELS`` 1024), one polarization, 700 samples in chunks of 300,
    and ``TARGET_MS`` such that the long band's block is 16 samples and the
    short band's 256: the pool's high-water mark is within ``need()``, the
    short band holds more than the long one, and the bytes are IR's."""
    dtype = "complex128" if entry == "dft_image" else "float64"
    call = cases.synth(
        entry=entry,
        dtype=dtype,
        n_l=68,
        n_m=16,
        n_time=35,
        n_baseline=20,
        n_pol=1,
        w="zero",
        seed=20261128,
    )
    image, normalization = _expected(call)
    monkeypatch.setattr(gpu, "_BAND_PIXELS", 1024)
    monkeypatch.setattr(gpu, "_CHUNK", 300)
    target = 16.0 * 1024 / (1.0e-3 * gpu._gpu_rate(entry, 0, 1024))
    monkeypatch.setattr(gpu, "TARGET_MS", target)
    run, high = _measured(call, gpu.bind(entry, gpu_min_size=0), monkeypatch)
    request.node.user_properties += [("high", high), ("need", run.need())]
    assert 0 < high <= run.need(), (high, run.need())
    assert run.bands == [(0, 64), (64, 68)] and run.samples == 700 and run.code == 0
    assert (run._block(0, 64), run._block(64, 68)) == (16, 256)
    assert run._band_need(64, 68) > run._band_need(0, 64)
    assert run.need() == run._band_need(64, 68)
    assert _differing(call.values["image"], image) == 0
    assert _differing(call.values["normalization"], normalization) == 0


@pytest.mark.parametrize(
    "name, parts",
    [
        ("complex64_mixed", 2),
        ("float32_mixed", 1),
        ("uv_float64_mixed", 1),
        ("pol3", 2),
    ],
)
def test_real_images_and_the_uv_sampling_hold_one_part_of_the_sums(
    device, fast, monkeypatch, name, parts
):
    """A real image and the uv sampling have no imaginary sums: the host's
    plane sums and the device's (``need()``) hold one part of a chain and
    pixel, a complex image two (review round 2, R4); IR's bytes, and the
    pool's high-water mark within ``need()``."""
    shapes, plane = [], gpu._Run._plane

    def keep(self, *args):
        sums = plane(self, *args)
        shapes.append(sums.shape[1])
        return sums

    monkeypatch.setattr(gpu._Run, "_plane", keep)
    call = cases.case(name)
    image, normalization = _expected(call)
    run, high = _measured(call, gpu.bind(call.entry, gpu_min_size=0), monkeypatch)
    assert shapes and set(shapes) == {parts} and run.parts == parts
    assert 0 < high <= run.need()
    assert _differing(call.values["image"], image) == 0
    assert _differing(call.values["normalization"], normalization) == 0


# ---------------------------------------------------------------------------------------------- concurrency (GD 12)
def test_two_threads_at_once_give_the_serial_bytes(device, fast, monkeypatch):
    names = ("planes_2x3", "pol6_repeated")
    expected = {name: _ir(cases.case(name)) for name in names}
    serial = {}
    for name in names:
        call = cases.case(name)
        call.run(gpu.bind(call.entry, gpu_min_size=0))
        serial[name] = _outputs(call)
        assert _same(call, expected[name])
    reports = _traced(monkeypatch)
    barrier = threading.Barrier(len(names))
    calls = {name: cases.case(name) for name in names}
    errors = []

    def work(call):
        try:
            barrier.wait(60)
            call.run(gpu.bind(call.entry, gpu_min_size=0))
        except BaseException as e:  # reported below
            errors.append(e)

    threads = [threading.Thread(target=work, args=(calls[n],)) for n in names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    for name in names:
        assert _same(calls[name], serial[name])
    paths = sorted(p if p == "gpu" else f["reason"] for p, f in reports)
    assert len(paths) == 2 and "gpu" in paths and set(paths) <= {"gpu", "device_busy"}


def test_the_gil_is_released_while_the_host_waits(device, fast, monkeypatch):
    """With a switch interval far longer than the call, the main thread runs
    Python code while the calling thread waits for the device (its polls)."""
    call = cases.synth(
        n_l=128,
        n_m=128,
        cell=1.0e-4,
        n_time=30,
        n_baseline=100,
        w="true",
        turns=40.0,
        seed=20261123,
    )
    function = gpu.bind(call.entry, gpu_min_size=0)
    call.run(function)  # compiles the kernels
    inside, done = threading.Event(), threading.Event()
    sleep = time.sleep

    def polled(seconds):
        inside.set()
        try:
            sleep(seconds)
        finally:
            inside.clear()

    monkeypatch.setattr(
        gpu, "time", types.SimpleNamespace(perf_counter=time.perf_counter, sleep=polled)
    )
    errors = []

    def work():
        try:
            call.run(function)
        except BaseException as e:  # reported below
            errors.append(e)
        finally:
            done.set()

    seen = 0
    interval = sys.getswitchinterval()
    sys.setswitchinterval(30.0)
    try:
        worker = threading.Thread(target=work)
        worker.start()
        while not done.is_set():
            seen += inside.is_set()
            sleep(0.0005)
        worker.join()
    finally:
        sys.setswitchinterval(interval)
    assert errors == [] and seen > 0


def test_a_gpu_call_forms_its_dominant_path_once(device, fast, monkeypatch):
    """The fill rule's estimate (above the floor) and the run share the
    call's dominant path: one pass over uvw a call (review round 2, R5)."""
    passes = []
    dominant = gpu._dominant_code

    def counted(call, tile_max):
        passes.append(call.entry)
        return dominant(call, tile_max)

    monkeypatch.setattr(gpu, "_dominant_code", counted)
    _no_fill(monkeypatch)
    reports = _traced(monkeypatch)
    _check(cases.case("complex64_mixed"), gpu_min_size=1)
    assert [path for path, _ in reports] == ["gpu"]
    assert passes == ["dft_image"]


@pytest.mark.parametrize(
    "name, chains, view",
    [("complex128_mixed", 4, True), ("chains_stokes_i", 1, False), ("pol2", 2, True)],
)
def test_a_plane_whose_polarizations_are_its_chains_is_not_copied(
    device, fast, monkeypatch, name, chains, view
):
    """When every polarization is its own chain, in order, the plane's values
    reach the device from the stored samples without a copy of the plane
    (each upload chunk is still one); otherwise the chains' values are taken
    first (review round 2, R5). The bytes are IR's either way."""
    stored, planes = [], []
    pack, plane = fast._pack, gpu._Run._plane

    def keep_pack(*args, **kwargs):
        packed = pack(*args, **kwargs)
        stored.append(packed[4])
        return packed

    def keep_plane(self, position, smp, values):
        planes.append((values.shape[1], np.shares_memory(values, stored[0])))
        return plane(self, position, smp, values)

    monkeypatch.setattr(fast, "_pack", keep_pack)
    monkeypatch.setattr(gpu._Run, "_plane", keep_plane)
    _check(cases.case(name))
    assert planes == [(chains, view)]


# ---------------------------------------------------------------------------------------------- trace (GD 13)
#: GD §7.6's fields of a "gpu" line as amended (``mode`` for ``w1``, step 1's list).
GPU_FIELDS = {
    "mode",
    "variant",
    "samples",
    "pixels",
    "planes",
    "chains",
    "bands",
    "launches",
    "init_s",
    "device_s",
    "host_s",
    "cpu_rows",
    "cpu_s",
    "cpu_path",
    "device_bytes",
}

#: path or reason -> (case, options, with a device)
TRACE = {
    "gpu": ("planes_2x3", {"gpu_min_size": 0}, True),
    "gpu_shared": ("planes_2x3", {"gpu_min_size": 0, "_share": 0.5}, True),
    "floor": ("planes_2x3", {"gpu_min_size": 10**12}, False),
    "fill": ("planes_2x3", {"gpu_min_size": 1}, False),
    "fit": ("planes_2x3", {"gpu_min_size": 0, "gpu_memory_limit": 1}, True),
    "device_busy": ("planes_2x3", {"gpu_min_size": 0}, True),
    "resources": ("planes_2x3", {"gpu_min_size": 0}, True),
    "args": ("l_list", {"gpu_min_size": 0}, False),
    "overlap": ("image_aliases_weight", {"gpu_min_size": 0}, False),
    "empty": ("n_l_zero", {"gpu_min_size": 0}, False),
    "range": ("range_at", {"gpu_min_size": 0}, False),
    "values": ("weight_inf", {"gpu_min_size": 0}, False),
}


@pytest.mark.parametrize("kind", list(TRACE))
def test_the_trace_line_of_each_path(request, fast, monkeypatch, tmp_path, kind):
    name, options, needs_device = TRACE[kind]
    device = request.getfixturevalue("device") if needs_device else None
    call = cases.case(name) if name in cases.CORPUS else cases.decline(name)[0]
    if kind == "resources":
        monkeypatch.setattr(fast, "_pack", lambda *a, **k: None)
    target = gpu.bind(call.entry, **options)
    with contextlib.ExitStack() as stack:
        if kind == "device_busy":
            stack.enter_context(_Held(device))
        with np.errstate(all="ignore"):
            _switch._call_traced(
                str(tmp_path),
                "dft_image",
                call.entry,
                "gpu",
                target,
                call.args,
                call.kwargs,
            )
    (trace,) = tmp_path.glob("kernels-*.jsonl")
    (line,) = trace.read_text().splitlines()
    record = json.loads(line)
    assert record["kernel"] == "dft_image" and record["entry"] == call.entry
    assert record["impl"] == "gpu" and record["error"] is None
    assert "w1" not in record and "cpu_engine" not in json.dumps(record)
    if kind.startswith("gpu"):
        assert record["path"] == "gpu" and GPU_FIELDS <= set(record)
        assert "reason" not in record and record["mode"] == gpu.BUILT_MODE
        planes = int(np.count_nonzero(np.diff(_plane_start(call))))
        assert record["samples"] == _kept(call) and record["planes"] == planes == 4
        assert record["pixels"] == 120 and record["device_bytes"] > 0
        assert record["launches"] > 0 and record["device_s"] > 0
        shared = kind == "gpu_shared"
        assert record["cpu_rows"] == (4 if shared else 0)
        assert record["cpu_path"] == ("I" if shared else None)
        assert (record["cpu_s"] > 0) == shared
    elif kind in cases.REASONS:
        assert record["path"] == "declined" and record["reason"] == kind
        assert not GPU_FIELDS & set(record)
    else:
        assert record["path"] == "routed" and record["reason"] == kind
        assert record["cpu_path"] == "I"
        assert not (GPU_FIELDS - {"cpu_path"}) & set(record)


def test_init_s_is_the_calls_own_first_use(device, fast, monkeypatch):
    """A "gpu" line's ``init_s`` is the seconds the call itself spent on first
    use, opening the device and its kernels' compile or load, as hogbom=gpu
    and fft=gpu report it, not the process's CUDA start on every line (review
    round 2, H3): the device's ``init_s`` (set to 1e6 s here) is in no line,
    and a slow open is in its call's."""
    monkeypatch.setattr(device, "init_s", 1.0e6)
    reports = _traced(monkeypatch)
    cases.case("complex64_mixed").run(gpu.bind("dft_image", gpu_min_size=0))
    opened = _runtime.require_device

    def slow():
        time.sleep(0.05)
        return opened()

    monkeypatch.setattr(_runtime, "require_device", slow)
    cases.case("complex64_mixed").run(gpu.bind("dft_image", gpu_min_size=0))
    first, second = (fields["init_s"] for path, fields in reports)
    assert [path for path, _ in reports] == ["gpu", "gpu"]
    assert 0.0 <= first < 1.0e6 and 0.05 <= second < 1.0e6
