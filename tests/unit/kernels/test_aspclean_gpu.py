"""Tests of asp=gpu's host module, ``_aspclean_dev_ext`` (asp-gpu DESIGN §11).

asp=gpu runs the fast Asp model update's own control flow with the residual on
the GPU during Hogbom runs. Its host side is the fast module's sources compiled
again with their ``#if ASP_DEVICE`` blocks (``_kernels/fast/aspclean``). The
tests of the host side need no GPU:

* T1: stripping the device blocks gives the fast module's sources at a base
  revision byte for byte (``tools/check_device_blocks.py``), and the strip
  refuses blocks it could read otherwise than the preprocessor;
* T2: ``CertifiedStopTest`` (``include/asp_device.hpp``) on exact sums is the
  reference's ``PlaneStopTest<double>`` on 10^4 random sequences: the same
  return codes and, after every call, the same counter, start peak and lowest
  sum (the reference's read by probes, see ``_stop_test_trace``);
* T3: sums with a radius that straddle the divergence limit (the current sum
  or the lowest one) throw ``Uncertain``; those on either side decide as the
  reference does on every exact sum inside the radii (random sequences checked
  on three realisations each); unusable radii throw; the test knobs
  (``bind``'s ``_force``) parse as the device table reads them, and invalid
  ones raise naming ``_force``;
* the dev module with no device attached is the fast module and the
  reference, bit for bit, on the fast suite's scenes (``test_aspclean_fast``'s
  builders and comparison): planes and cubes, both dtypes, the production
  options and the ones that reach the device sites (the divergence test, the
  runlong tests, the stop after a Hogbom run), declined calls, misaligned
  arrays and the reference's errors, at 1 and 7 threads.

The device step (``gpu/aspclean.py``, ``cuda/asp_exact.cu``, ``DeviceLink``)
needs a GPU (those tests skip without CuPy or a device), except the PTX audit,
which needs NVRTC only, and the module's own checks:

* T4: the device's sum of squares of a box (``_device_sum_check``) on random,
  wide-range, subnormal-heavy, 90 %-zero and all-zero vectors of 1, 2, 31,
  1,000 and 2^20 terms, as rows, columns and boxes inside a plane: the
  reference's serial sum lies within the certified ends, and an all-zero box
  gives +0 with radius 0;
* T5: device steps against the host step (``_device_step_check``, the
  reference's lines, themselves checked against NumPy) on planes of 257 x 193
  and 64 x 512, float32 and float64: components at the centre, the corners and
  the edges, boxes of the whole plane, its interior, one pixel and each edge,
  masks with holes, signed zeros, repeated maxima, |max| = |min| and
  subnormal results, the plane leaving and entering again: the residuals and
  every value derived from the extrema bitwise (unsigned views), the serial
  sum inside the radius; values that are not finite are flagged; masks that
  are not exactly 0.0 and 1.0, and planes the slot does not hold, stay on the
  host;
* the PTX audit (``ptx_audit``) of both signatures at every architecture: no
  ``.ftz``, no fused or approximate operation, only ``.rn`` arithmetic and the
  prelude's conversions;
* the module imports neither CuPy nor a compiled module; its options
  (``bind``) and checks; the device table (``_set_device``) and the first-call self-test.

asp=gpu's entries (``clean``, ``clean_cube``: the fast cleaner with its planes'
Hogbom runs on the device), with the floor at 0:

* T6: on point skies of 128^2 to 384^2 whose Hogbom runs are long (the fused
  threshold above the peak, the no-change switch), the residual, the model and
  every value of the result (the components and residual-shaped fits among
  them; the wall times excepted) are the reference's and asp=fast's, byte for
  byte, at 1, 2 and 6 threads, with every call running device steps: the
  kernel's options and production's, masks none, all ones, a disk and a box at
  the edges, both dtypes; stops inside runs (threshold, budget, divergence
  with f = 1.0001, stop point mode, significance exit); cubes with one PSF
  plane (one shared PSF buffer) and a PSF per plane, several planes holding
  slots at once, three planes one after the other in one slot, and planes the
  device never takes beside ones it does; misaligned arrays;
* T7: the test knobs (``_force``'s ``radius_scale``, ``nonfinite_at``,
  ``fail_at``, ``poison``) force each fallback, the bits stay the reference's,
  and the replays are counted by reason; after a device failure the later
  planes of the call stay on the host;
* T11 and P5: the trace line of a call through the switch (path ``"gpu"`` and
  the device fields; ``"routed"`` with ``reason="no_device_run"`` for a call
  that had a table but no device step) and the routes of this step
  (arguments, the floor, a busy device, a declined call);
* the bound parameters are the binding's; the slots are D1 (DESIGN §10), cut to
  the device memory;
* T8: the routes of DESIGN §9, each with the reference's outcome: the history,
  the stop after a Hogbom run, a negative fused threshold, argument forms
  production does not pass (the model being the residual among them), the
  floor, a thread with flush-to-zero or directed rounding (a subprocess), no
  slot and a device the table cannot use (one warning each), a device failure
  that routes the later calls; declines by the shared binding (a PSF or a
  searched residual that is not finite, an entangled model); the reference's
  errors (dtype, shape, layout, missing arrays, scalars, refused controls),
  type and message, with nothing written;
* T9, in subprocesses: no CuPy gives RuntimeError with the arrays unchanged; a
  ``gpu_memory_limit`` of 16 MiB holds the slot of a 512^2 plane but not that
  of a 1024^2 plane, which is routed with one warning; a lock held by another
  thread routes the call (``"device_busy"``);
* T12, in a subprocess: on 1024^2 planes (a plane, a cube of two planes in
  two slots sharing one PSF buffer, and that cube in one slot) the host
  memory asp=gpu adds at its peak is at most asp=fast's for one plane + 2 b N,
  + 5 %, for each slot, and the pool's high-water is W D1 (DESIGN §10);
* T13: ``--check`` and the prewarm with asp=gpu, their failures naming the
  cause (also on a build without the fast kernels, in a subprocess whose
  import finder hides them), the prewarm's default set (P8) and its cube on
  the device (the
  unset identity and the absence of a CuPy import are in
  ``test_unset_identity`` and ``test_no_cupy_import``);
* stage 2 (DESIGN §6, T16-T17): the D2 slot sizes of every placed pass,
  both dtypes; the residency of the residual; whole calls, cubes and two
  planes in two slots at each ``_place`` (the placement table, host, each pass
  alone, all) give the reference's bytes, and the passes placed that a scene
  runs ran on the device, only they; T7's forced replays at each place;
  whole calls whose switch tests read the bounding-box sum while a device
  search keeps the residual on the device make it exact from the device's
  rows (``lazy_sums``). The pass differentials are in
  ``test_aspclean_gpu_passes.py``.

T10, a node task in a spawned Dask worker, is ``test_aspclean_gpu_dask.py``.
"""

import importlib.util
import io
import json
import logging
import math
import platform
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels import resolve
from astroviper._kernels.gpu import aspclean as gpu_asp
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_bytes import (
    deconvolver_bytes,
)
from tests.unit.kernels import ptx_audit
from tests.unit.kernels import test_aspclean_fast as fast_suite
from tests.unit.kernels.conftest import patch_device

dev = pytest.importorskip(
    "astroviper._kernels.fast.aspclean._aspclean_dev_ext",
    reason="asp=gpu's host module not built",
)

REPO = Path(__file__).parents[3]
TOOL = REPO / "src/astroviper/_kernels/fast/aspclean/tools/check_device_blocks.py"
#: The base of T1: the last revision that changed the fast Asp sources (it
#: moves with each change of them). Its device-only files (the tool's
#: DEVICE_ONLY) are listed, not compared.
BASE = "92b3903c6"
ENTRIES = fast_suite.ENTRIES
DEV = {entry: getattr(dev, entry) for entry in ENTRIES}


# ---------------------------------------------------------------- T1
def _tool():
    spec = importlib.util.spec_from_file_location("check_device_blocks", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STRIPPED = [
    pytest.param("a\n#if ASP_DEVICE\nb\n#endif\nc\n", "a\nc\n", id="device_only"),
    pytest.param(
        "a\n#if ASP_DEVICE\nb\n#else\nc\n#endif\nd\n", "a\nc\nd\n", id="with_else"
    ),
    pytest.param(
        "#if defined(X)\na\n#elif Y\nb\n#else\nc\n#endif\n#if ASP_DEVICE\nd\n#endif\n",
        "#if defined(X)\na\n#elif Y\nb\n#else\nc\n#endif\n",
        id="other_conditionals_kept",
    ),
    pytest.param(
        "#if ASP_DEVICE\n#include <x>\n#else\n// c\n#endif\n#if ASP_DEVICE\ny\n#endif",
        "// c\n",
        id="two_blocks_no_final_newline",
    ),
    pytest.param(
        "// ASP_DEVICE in a comment\n", "// ASP_DEVICE in a comment\n", id="comment"
    ),
    pytest.param("a\r\n#if ASP_DEVICE\r\nb\r\n#endif\r\n", "a\r\n", id="crlf"),
]
MALFORMED = [
    pytest.param(
        "#if ASP_DEVICE\n#if ASP_DEVICE\n#endif\n#endif\n",
        ":2: #if ASP_DEVICE inside a device",
        id="nested",
    ),
    pytest.param(
        "#ifdef X\n#if ASP_DEVICE\n#endif\n#endif\n",
        ":2: #if ASP_DEVICE inside another",
        id="in_other",
    ),
    pytest.param(
        "#if ASP_DEVICE\n#ifdef X\n#endif\n#endif\n",
        ":2: a conditional inside",
        id="conditional",
    ),
    pytest.param(
        "#if ASP_DEVICE\na\n#elif X\n#endif\n", ":3: #elif in a device block", id="elif"
    ),
    pytest.param(
        "#if ASP_DEVICE\n#else\n#else\n#endif\n", ":3: a second #else", id="two_else"
    ),
    pytest.param(
        "a\n#if ASP_DEVICE\nb\n", ":2: #if ASP_DEVICE is not closed", id="unclosed"
    ),
    pytest.param(
        "#ifdef ASP_DEVICE\n#endif\n", ":1: ASP_DEVICE in a directive", id="ifdef"
    ),
    pytest.param(
        "#if !ASP_DEVICE\n#endif\n", ":1: ASP_DEVICE in a directive", id="negated"
    ),
    pytest.param(
        "#if ASP_DEVICE\n#endif // ASP_DEVICE\n",
        ":2: ASP_DEVICE in a directive",
        id="endif_comment",
    ),
    pytest.param(
        "#if ASP_DEVICE && X\n#endif\n", ":1: ASP_DEVICE in a directive", id="and"
    ),
    pytest.param(
        "  #  if   ASP_DEVICE\n#endif\n", ":1: ASP_DEVICE in a directive", id="spaced"
    ),
]


@pytest.mark.parametrize("text, expected", STRIPPED)
def test_the_strip_keeps_what_the_fast_module_compiles(text, expected):
    assert _tool().strip(text) == expected


@pytest.mark.parametrize("text, message", MALFORMED)
def test_the_strip_refuses_malformed_blocks(text, message):
    tool = _tool()
    with pytest.raises(tool.MalformedBlock, match=f"^<text>{message}"):
        tool.strip(text)


def _git_base():
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    found = subprocess.run(
        ["git", "-C", str(REPO), "cat-file", "-e", f"{BASE}^{{commit}}"],
        capture_output=True,
    )
    if found.returncode != 0:
        pytest.skip(f"not a git checkout with revision {BASE}")


def test_the_device_blocks_strip_to_the_fast_sources():
    """T1: every C++ source of the base's ``fast/aspclean`` stripped is the
    base file, every other file is unchanged (CMakeLists.txt only grows), by
    the function and by the command line; the two sources with device sites
    do have blocks."""
    _git_base()
    tool = _tool()
    report = io.StringIO()
    assert tool.compare(REPO, BASE, show_diff=True, out=report) == 0, report.getvalue()
    lines = report.getvalue().splitlines()
    for path in ("src/asp_clean_fast.cpp", "python/bindings.cpp", "CMakeLists.txt"):
        assert f"ok {tool.DIRECTORY}/{path}" in lines
    for path in tool.DEVICE_ONLY:  # new since a base before asp=gpu, device-only after
        listed = (f"new {tool.DIRECTORY}/{path}", f"device {tool.DIRECTORY}/{path}")
        assert any(line in lines for line in listed), path
    for path in ("src/asp_clean_fast.cpp", "python/bindings.cpp"):
        text = (REPO / tool.DIRECTORY / path).read_text()
        assert "#if ASP_DEVICE" in text
        assert "ASP_DEVICE" not in tool.strip(text)
    run = subprocess.run(
        [sys.executable, str(TOOL), "--base", BASE], capture_output=True, text=True
    )
    assert (run.returncode, run.stdout.splitlines()[-1]) == (0, "PASS"), run.stderr


def test_a_change_outside_the_blocks_fails_the_check():
    """The comparison is of bytes: the cleaner's source with one character
    changed outside a block no longer strips to the base, and a block left
    open at its end is refused."""
    _git_base()
    tool = _tool()
    path = f"{tool.DIRECTORY}/src/asp_clean_fast.cpp"
    base = tool.strip(tool._git(REPO, "show", f"{BASE}:{path}").decode())
    text = (REPO / path).read_bytes().decode()
    edited = text.replace("kElemGrain = 32768.0", "kElemGrain = 32769.0", 1)
    assert edited != text
    assert tool.strip(text) == base
    assert tool.strip(edited) != base
    lines = text.count("\n")
    with pytest.raises(tool.MalformedBlock, match=f":{lines + 1}: .* is not closed"):
        tool.strip(text + "#if ASP_DEVICE\nint x;\n", path)


def test_a_base_with_device_blocks_compares_stripped(monkeypatch):
    """The base moves with each merge, so it may have device blocks itself:
    both sides are stripped. This checkout's ``fast/aspclean``, served as the
    base, matches itself file for file; with one character changed outside a
    block of the base's cleaner, that file differs."""
    tool = _tool()
    root = REPO / tool.DIRECTORY
    files = sorted(
        p.relative_to(REPO).as_posix()
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
    cleaner = f"{tool.DIRECTORY}/src/asp_clean_fast.cpp"
    edits = {}

    def git(_, *args):  # the base: this checkout's files, with ``edits``
        if args[0] == "ls-tree":
            return "".join(f"{f}\n" for f in files).encode()
        path = args[1].partition(":")[2]
        return edits.get(path, (REPO / path).read_bytes())

    monkeypatch.setattr(tool, "_git", git)
    report = io.StringIO()
    assert tool.compare(REPO, "base", out=report) == 0, report.getvalue()
    lines = report.getvalue().splitlines()
    for path in ("src/asp_clean_fast.cpp", "python/bindings.cpp"):
        assert "#if ASP_DEVICE" in (root / path).read_text()
        assert f"ok {tool.DIRECTORY}/{path}" in lines
    text = (REPO / cleaner).read_bytes()
    edits[cleaner] = text.replace(b"kElemGrain = 32768.0", b"kElemGrain = 32769.0", 1)
    assert edits[cleaner] != text
    report = io.StringIO()
    assert tool.compare(REPO, "base", out=report) == 1, report.getvalue()
    assert f"DIFFERS {cleaner}" in report.getvalue().splitlines()


# ---------------------------------------------------------------- T2
STOP_NONE, STOP_DIVERGED = 0, 4
RMS_FACTORS = (0.0, 1.0, 1.3, math.inf, math.nan)
MAX_ITER = (-1, 0, 1, 3)
PEAK_FACTORS = (1.0, 1.3, math.inf, math.nan)
SPECIAL = np.array([math.nan, 0.0, -0.0, math.inf, -math.inf, 5e-324, 1e308])


def _peaks(rng, n):
    """Peaks that drift around 1 and rise past the peak limit at times, with
    special values."""
    peaks = np.exp(np.cumsum(rng.normal(0.0, 0.15, n)))
    special = rng.random(n) < 0.08
    peaks[special] = rng.choice(SPECIAL, special.sum())
    peaks[rng.random(n) < 0.04] *= -1.0
    return peaks


def _sums(rng, n, factor):
    """Sums of squares near the divergence limit: each a ratio of the one
    before, the limit itself (factor^2 x the lowest so far) exactly, or a
    special value."""
    sums = np.empty(n)
    low = math.nan
    value = float(np.exp(rng.normal(0.0, 3.0)))
    for k in range(n):
        pick = rng.random()
        if pick < 0.15 and not math.isnan(low):
            value = factor * factor * low  # the reference's rounding of the limit
        elif pick < 0.25:
            value = float(rng.choice(SPECIAL))
        elif pick < 0.3:
            value = float(
                np.nextafter(factor * factor * low, rng.choice([-np.inf, np.inf]))
            )
        else:
            base = value if math.isfinite(value) and value > 0 else 1.0
            value = base * float(np.exp(rng.normal(0.0, 0.4)))
        sums[k] = value
        if k == 0 or value < low:
            low = value
    return sums


def _trace(peaks, values, radii=None, exact=None, *, max_iter, factor, peak_factor):
    radii = np.zeros_like(values) if radii is None else radii
    exact = values if exact is None else exact
    return dev._stop_test_trace(
        peaks, values, radii, exact, max_iter, factor, peak_factor
    )


def _same_values(a, b):
    """Equal as numbers (-0 = +0), NaN equal to NaN."""
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def _assert_states_agree(t, upto, exact):
    """The certified test's state after each of the first ``upto`` calls holds
    the reference's (probed) state; equals it when ``exact``."""
    k = slice(0, upto)
    assert np.array_equal(t["code"][k], t["ref_code"][k])
    assert np.array_equal(t["started"][k], t["ref_started"][k])
    on = t["ref_started"][k].astype(bool)
    assert _same_values(t["start_peak"][k][on], t["ref_start_peak"][k][on])
    seen = t["ref_n_above"][k] >= 0
    assert np.array_equal(t["n_above"][k][seen], t["ref_n_above"][k][seen])
    lo, hi, ref = t["min_lo"][k][on], t["min_hi"][k][on], t["ref_min"][k][on]
    if exact:
        assert np.array_equal(lo.view(np.uint64), hi.view(np.uint64))
        assert _same_values(lo, ref)
    else:
        nan = np.isnan(ref)
        assert np.array_equal(np.isnan(lo), nan) and np.array_equal(np.isnan(hi), nan)
        assert np.all(lo[~nan] <= ref[~nan]) and np.all(ref[~nan] <= hi[~nan])


def test_the_certified_test_on_exact_sums_is_the_references():
    """T2: 10^4 random sequences of (peak, sum) with special values, every
    rms factor of the design's list, every max_iter_divergence and peak
    factor: never uncertain, and the same codes and states as the reference
    after every call; the sequences reach every branch."""
    rng = np.random.default_rng(20261119)
    seen = {"above": 0, "below": 0, "peak": 0, "rms": 0, "nonfinite": 0}
    for _ in range(10_000):
        n = int(rng.integers(1, 26))
        factor = float(rng.choice(RMS_FACTORS))
        max_iter = int(rng.choice(MAX_ITER))
        peak_factor = float(rng.choice(PEAK_FACTORS))
        peaks = _peaks(rng, n)
        sums = _sums(rng, n, factor)
        t = _trace(
            peaks, sums, max_iter=max_iter, factor=factor, peak_factor=peak_factor
        )
        assert np.all(t["code"] >= 0)
        _assert_states_agree(t, n, exact=True)
        seen["above"] += int(np.sum(t["above"] == 1))
        seen["below"] += int(np.sum((t["above"] == 0) & (max_iter >= 0)))
        diverged = t["code"] == STOP_DIVERGED
        finite = np.isfinite(peaks)
        seen["nonfinite"] += int(np.sum(diverged & ~finite))
        seen["rms"] += int(np.sum(diverged & finite & (t["above"] == 1)))
        seen["peak"] += int(np.sum(diverged & finite & (t["above"] == 0)))
    assert min(seen.values()) > 500, seen


def test_the_probes_read_the_references_state():
    """The probes of ``_stop_test_trace`` on hand-made sequences: the start
    peak, the lowest sum (NaN, +inf, -0 too) and the counter."""
    nan, inf = math.nan, math.inf
    cases = [
        # peaks, sums, max_iter, factor -> start, lowest, counter after the last call
        ([2.0, 1.0, 1.0], [5.0, 7.0, 9.0], 9, 1.0, 2.0, 5.0, 2),
        ([nan, 3.0], [1.0, 4.0], 9, 1.0, 3.0, 4.0, 0),
        ([1.0, 1.0], [nan, 0.5], 9, 1.0, 1.0, nan, -1),
        ([1.0, 1.0], [inf, inf], 9, 1.0, 1.0, inf, -1),
        ([1.0, 1.0], [-0.0, 1.0], 9, 1.0, 1.0, 0.0, 1),
        ([-0.0, 5.0], [1.0, 0.25], -1, 1.0, 0.0, 0.25, 0),
    ]
    for peaks, sums, max_iter, factor, start, lowest, count in cases:
        t = _trace(
            np.array(peaks),
            np.array(sums),
            max_iter=max_iter,
            factor=factor,
            peak_factor=inf,
        )
        assert _same_values(t["ref_start_peak"][-1], start)
        assert _same_values(t["ref_min"][-1], lowest)
        assert t["ref_n_above"][-1] == count
        _assert_states_agree(t, len(peaks), exact=True)


# ---------------------------------------------------------------- T3
def _straddle(values, radii, *, factor=1.3, max_iter=3):
    peaks = np.ones(len(values))
    return _trace(
        peaks,
        np.array(values),
        np.array(radii),
        max_iter=max_iter,
        factor=factor,
        peak_factor=math.inf,
    )


def test_sums_that_straddle_the_limit_are_uncertain():
    """T3: with factor 1.3 the limit is 1.69 x the lowest sum. A current sum
    whose radius covers the limit, or a lowest sum known only as an interval
    that puts the limit around an exact current sum, throws Uncertain; just
    above or below the interval decides as the reference on its ends."""
    limit = 1.3 * 1.3 * 1.0
    up, down = limit * (1 + 1e-6), limit * (1 - 1e-6)
    cases = [
        ([1.0, limit], [0.0, 1e-9], [0, -1]),  # the current sum straddles
        ([1.0, up], [0.0, 1e-9], [0, 0]),  # above: counted
        ([1.0, down], [0.0, 1e-9], [0, 0]),  # below
        ([1.0, limit], [1e-9, 0.0], [0, -1]),  # the lowest sum straddles
        ([1.0, up], [1e-9, 0.0], [0, 0]),
        ([1.0, down], [1e-9, 0.0], [0, 0]),
        ([1.0, limit, 2.0], [1e-12, 1e-12, 0.0], [0, -1, -2]),  # nothing after
    ]
    for values, radii, codes in cases:
        t = _straddle(values, radii)
        assert t["code"].tolist() == codes, (values, radii)
        decided = (
            int(np.argmin(t["code"] >= 0)) if (t["code"] < 0).any() else len(values)
        )
        for ends in (np.subtract, np.add):
            exact = ends(np.array(values), np.array(radii))
            r = _trace(
                np.ones(len(values)),
                np.array(values),
                np.array(radii),
                exact,
                max_iter=3,
                factor=1.3,
                peak_factor=math.inf,
            )
            _assert_states_agree(r, decided, exact=False)
    assert _straddle([1.0, up], [0.0, 1e-9])["above"].tolist() == [0, 1]
    assert _straddle([1.0, down], [0.0, 1e-9])["above"].tolist() == [0, 0]


@pytest.mark.parametrize(
    "value, radius",
    [
        (math.nan, 1.0),
        (1.0, math.inf),
        (1.0, math.nan),
        (1.0, -1e-9),
        (-1.0, 1e-9),
        (math.inf, 1.0),
        (1e308, 1e308),  # hi is not finite
    ],
)
@pytest.mark.parametrize("max_iter", [-1, 3])
def test_unusable_radii_are_uncertain(value, radius, max_iter):
    """A sum with a radius must have a finite value >= 0, a finite positive
    radius and a finite upper end, or it decides nothing, even where no
    decision reads it (it would become the lowest sum)."""
    t = _straddle([1.0, value], [0.0, radius], max_iter=max_iter)
    assert t["code"].tolist() == [0, -1]


def test_radii_decide_nothing_without_the_rms_test():
    """max_iter_divergence < 0: no decision reads a sum, so none is uncertain."""
    t = _straddle([1.0, 1.69, 1.0, 5.0], [0.5, 0.9, 0.5, 4.0], max_iter=-1)
    assert t["code"].tolist() == [0, 0, 0, 0]


def test_certified_decisions_hold_for_every_exact_sum_inside_the_radii():
    """T3: 2,000 random sequences of sums with radii from 0 to 1e-6 of their
    value, near the limit: up to the first Uncertain the codes, counters and
    start peaks are the reference's on three exact realisations (the lower
    ends, the upper ends, a random sum inside), and its lowest sum lies in the
    certified interval. Both outcomes occur."""
    rng = np.random.default_rng(1913)
    outcomes = {"uncertain": 0, "decided": 0}
    for _ in range(2_000):
        n = int(rng.integers(2, 20))
        factor = float(rng.choice((1.0, 1.0001, 1.3, 2.0)))
        max_iter = int(rng.choice((0, 1, 3)))
        values = np.abs(_sums(rng, n, factor))
        values[~np.isfinite(values) | (values > 1e300)] = 1.0  # a finite upper end
        relative = rng.choice([0.0, 1e-15, 1e-12, 1e-9, 1e-6], n)
        radii = values * relative
        radii[values == 0] = 0.0
        peaks = _peaks(rng, n)
        lo, hi = values - radii, values + radii
        inside = lo + (hi - lo) * rng.random(n)
        for exact in (lo, hi, np.clip(inside, lo, hi)):
            exact = np.where(radii == 0, values, exact)
            t = _trace(
                peaks,
                values,
                radii,
                exact,
                max_iter=max_iter,
                factor=factor,
                peak_factor=math.inf,
            )
            stop = np.flatnonzero(t["code"] < 0)
            upto = int(stop[0]) if stop.size else n
            _assert_states_agree(t, upto, exact=False)
        outcomes["uncertain" if stop.size else "decided"] += 1
    assert min(outcomes.values()) > 100, outcomes


def test_force_parses_as_the_device_table_reads_it():
    """The test knobs are ``bind``'s ``_force``: None or a dict of
    ``TestKnobs``'s fields, a missing one off; another key, type or value
    raises (ValueError, or TypeError for a type) naming ``_force``; ``bind``
    parses it as the device table does."""
    off = {"radius_scale": 1.0, "nonfinite_at": 0, "fail_at": 0, "poison": False}
    assert dev._parse_test_knobs(None) == off
    assert dev._parse_test_knobs({}) == off
    assert dev._parse_test_knobs(dict(off)) == off
    on = {"radius_scale": 1e12, "nonfinite_at": 7, "fail_at": 12, "poison": True}
    assert dev._parse_test_knobs(on) == on
    assert dev._parse_test_knobs({"radius_scale": 3}) == off | {"radius_scale": 3.0}
    for force, error, message in [
        ({"fail": 3}, ValueError, "_force: unknown key 'fail'; keys: fail_at, "),
        ({1: 3}, ValueError, "_force: unknown key 1; keys: fail_at, "),
        ({"radius_scale": 0.5}, ValueError, "_force['radius_scale']=0.5: expected a number >= 1"),
        ({"radius_scale": math.inf}, ValueError, "_force['radius_scale']=inf: expected a number >= 1"),
        ({"radius_scale": 10**400}, ValueError, "_force['radius_scale']=1000"),
        ({"radius_scale": "2"}, TypeError, "_force['radius_scale']='2': expected a number >= 1, not str"),
        ({"fail_at": -1}, ValueError, "_force['fail_at']=-1: expected a device step count >= 0"),
        ({"nonfinite_at": 2**64}, ValueError, "_force['nonfinite_at']=18446744073709551616: expected"),
        ({"nonfinite_at": 3.0}, TypeError, "_force['nonfinite_at']=3.0: expected a device step count >= 0, not float"),
        ({"fail_at": True}, TypeError, "_force['fail_at']=True: expected a device step count >= 0, not bool"),
        ({"poison": 1}, TypeError, "_force['poison']=1: expected a bool, not int"),
        ([("fail_at", 3)], TypeError, "_force must be None or a dict, not list"),
    ]:  # fmt: skip
        with pytest.raises(error) as raised:
            dev._parse_test_knobs(force)
        assert type(raised.value) is error and str(raised.value).startswith(message)
        with pytest.raises(error):
            gpu_asp.bind("clean", _force=force)


# ---------------------------------------------------------------- the dev module, no device
def _check_dev(inputs, threads=(1, 7), entry="clean", same_counts=False, **options):
    """The dev entry with no device attached gives the reference's outcome and
    the fast module's, at each thread count (a declined call: the
    reference's at the same count)."""
    expected = None
    if not same_counts:
        expected = fast_suite._call(
            fast_suite.REFERENCE[entry], inputs, fast_suite.REFERENCE_THREADS, options
        )
    for n in threads:
        if same_counts:
            expected = fast_suite._call(fast_suite.REFERENCE[entry], inputs, n, options)
        fast = fast_suite._call(fast_suite.FAST[entry], inputs, n, options)
        got = fast_suite._call(DEV[entry], inputs, n, options)
        fast_suite._assert_same(fast, expected, f"fast {entry} at {n} threads")
        fast_suite._assert_same(got, expected, f"dev {entry} at {n} threads")
        fast_suite._assert_same(got, fast, f"dev {entry} against fast at {n} threads")
    return expected


def test_the_dev_entries_are_the_fast_ones():
    for entry in ENTRIES:
        assert DEV[entry].__name__ == entry
        assert DEV[entry].__doc__ == fast_suite.FAST[entry].__doc__
    assert dev.ISA == "generic"


@pytest.mark.parametrize("base", ["kernel", "coral"])
@pytest.mark.parametrize("scene", list(fast_suite.SCENES))
def test_scenes(scene, base):
    _check_dev(fast_suite._scene(scene), **fast_suite.BASES[base], **fast_suite.RECORD)


@pytest.mark.parametrize(
    "options",
    [
        {"asp_fused_threshold": 2e-3},
        {"asp_fused_threshold": 1.0},
        {"asp_fused_threshold": -1.0},
        {"asp_stop_after_hogbom_run": True, "asp_fused_threshold": 2e-3},
        {"asp_stop_after_hogbom_run": True, "asp_fused_threshold": 1.0},
        {"max_iter_divergence": 1, "divergence_rms_factor": 1.01},
        {"max_iter_divergence": 0, "divergence_rms_factor": 1.0001},
        {"max_iter_divergence": 3, "divergence_rms_factor": 1.0},
        {"divergence_peak_factor": 1.0},
        {"asp_stop_point_mode": 2},
        {"asp_no_change_tolerance": 0.05},
        {"asp_residual_components": False},
        {"record_components": False, "record_iteration_history": False},
    ],
    ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()),
)
@pytest.mark.parametrize("scene", ["tight", "point_patch", "two_boxes"])
def test_options_at_the_device_sites(scene, options):
    """The divergence test (the certified one), the runlong tests and the stop
    after a Hogbom run, which the dev module compiles otherwise."""
    _check_dev(
        fast_suite._scene(scene), **(fast_suite.CORAL | fast_suite.RECORD | options)
    )


@pytest.mark.parametrize("scene", ["tight", "holes", "soft_box_30", "point_patch"])
def test_float32(scene):
    _check_dev(
        fast_suite._float32(fast_suite._scene(scene)),
        **fast_suite.CORAL,
        **fast_suite.RECORD,
    )


@pytest.mark.parametrize(
    "scene, base, dtype",
    [("tight", "kernel", np.float64), ("soft_box_30", "coral", np.float32)],
)
def test_models_that_are_not_zero_on_input(scene, base, dtype):
    psf, dirty, mask, threshold, max_iter = fast_suite.SCENES[scene]()
    model = fast_suite._mixed_model(np.shape(dirty), dtype, len(scene))
    inputs = fast_suite._plane(
        psf, dirty, mask, threshold, max_iter, dtype, model=model
    )
    _check_dev(inputs, **fast_suite.BASES[base], **fast_suite.RECORD)


@pytest.mark.parametrize("masked", [True, False], ids=["ones", "no_mask"])
def test_exact_ties_of_the_peak_search(masked):
    n = 256
    dirty = np.zeros((n, n))
    dirty[0, 0] = dirty[100, 100] = 1.0
    dirty[75, 75], dirty[125, 125] = 1.0, -1.0
    psf = fast_suite._gauss(n, n, n // 2, n // 2, 1.5)
    inputs = fast_suite._plane(psf, dirty, np.ones((n, n)) if masked else None, 1e-3, 6)
    _check_dev(inputs, threads=(1, 2, 7), **fast_suite.KERNEL, **fast_suite.RECORD)


@pytest.mark.parametrize("base", ["kernel", "coral"])
def test_cube(base):
    _check_dev(
        fast_suite._cube(),
        threads=(1, 2, 7),
        entry="clean_cube",
        **fast_suite.BASES[base],
        record_iteration_history=True,
    )


@pytest.mark.parametrize(
    "broadcast", [False, True], ids=["psf_per_plane", "broadcast_psf"]
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cube_dtypes_and_psfs(dtype, broadcast):
    _check_dev(
        fast_suite._cube(dtype, broadcast), entry="clean_cube", **fast_suite.CORAL
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", list(fast_suite.DECLINED))
def test_declined_calls_are_the_references(name, dtype):
    inputs = fast_suite._edited(name, (61, 67), dtype)
    _check_dev(inputs, same_counts=True, **fast_suite.KERNEL, **fast_suite.RECORD)


def test_a_cube_with_one_declined_plane():
    cube = fast_suite._edited_cube(psf=[((0, 2, 0, 60, 60), np.inf)])
    _check_dev(
        cube, threads=(1, 7), entry="clean_cube", same_counts=True, **fast_suite.KERNEL
    )


@pytest.mark.parametrize("entry", ENTRIES)
def test_misaligned_arrays(entry):
    inputs = fast_suite._scene("holes") if entry == "clean" else fast_suite._cube()
    options = fast_suite.CORAL | {"record_iteration_history": True}
    expected = fast_suite._call(fast_suite.REFERENCE[entry], inputs, 2, options)
    shifted = {
        k: fast_suite._misaligned(v) if isinstance(v, np.ndarray) else v
        for k, v in inputs.items()
    }
    result = DEV[entry](**shifted, processing_function_threads=7, **options)
    fast_suite._assert_same(
        (shifted["residual"], shifted["model"], result), expected, entry
    )


@pytest.mark.parametrize(
    "change",
    [
        {"residual": np.zeros((128, 128), np.int64)},
        {"psf": np.zeros((128, 64))},
        {"mask": np.zeros((128, 128), np.float32)},
        {"threshold_per_cycle": "1e-3"},
        {"asp_min_mask_coverage": 1.5},
        {"asp_psf_width": 0.0},
        {"asp_stop_point_mode": 0},
    ],
    ids=fast_suite._change_id,
)
def test_errors_are_the_references(change):
    inputs = fast_suite._broken(fast_suite._scene("cut_back_1"), **change)
    outcome = _check_dev(inputs, threads=(fast_suite.REFERENCE_THREADS,))
    assert outcome[0] in (ValueError, TypeError, RuntimeError)


# ---------------------------------------------------------------- the module (P8), its checks
DTYPES = (np.float32, np.float64)
UINT = {np.dtype(np.float32): np.uint32, np.dtype(np.float64): np.uint64}


def _bits(a):
    a = np.asarray(a)
    return a.view(UINT[a.dtype]) if a.dtype in UINT else a


def test_the_module_imports_neither_cupy_nor_a_compiled_module():
    """P8: importing gpu/aspclean.py (and asking whether the host module is
    built) imports neither CuPy, nor the host module, nor the fast module."""
    code = (
        "import json, sys\n"
        "import astroviper._kernels.gpu.aspclean as a\n"
        "built = a.available()\n"
        "names = ('cupy', a.DEV_MODULE, 'astroviper._kernels.fast.aspclean')\n"
        "print(json.dumps([built, [n for n in names if n in sys.modules]]))\n"
    )
    run = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=REPO
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout.splitlines()[-1]) == [True, []]


def test_the_options_and_the_checks(monkeypatch):
    """``bind``'s options (``gpu_min_size``, default 128^2 pixels per plane;
    ``gpu_memory_limit``; ``_force``; stage 2's ``_place`` and
    ``_table_failures``), each refused as ``_runtime.bind_options``
    refuses it, and the host module's absence as ImportError from the checks
    (and False from ``available``)."""
    assert gpu_asp.bind.__kwdefaults__ == {
        "gpu_min_size": None,
        "gpu_memory_limit": None,
        "_force": None,
        "_place": "auto",
        "_table_failures": 0,
    }
    assert gpu_asp.DEFAULT_MIN_SIZE == 128 * 128
    assert gpu_asp.bind("clean") is gpu_asp.clean
    assert gpu_asp.bind("clean_cube") is gpu_asp.clean_cube
    bound = gpu_asp.bind("clean", gpu_min_size=0, gpu_memory_limit="25%")
    assert bound is not gpu_asp.clean and bound.__name__ == "clean"
    for options, error, message in [
        ({"gpu_min_size": -1}, ValueError, "gpu_min_size=-1: expected an integer >= 0"),
        (
            {"gpu_min_size": 1.5},
            TypeError,
            "gpu_min_size=1.5: expected an integer >= 0",
        ),
        (
            {"gpu_memory_limit": 0},
            ValueError,
            "gpu_memory_limit=0: expected a byte count",
        ),
    ]:
        with pytest.raises(error) as raised:
            gpu_asp.bind("clean", **options)
        assert type(raised.value) is error and str(raised.value).startswith(message)
    with pytest.raises(ValueError, match="'hogbom' is not an entry of"):
        gpu_asp.bind("hogbom")
    assert gpu_asp.available()
    assert gpu_asp.dev() is dev
    missing = "astroviper._kernels.fast.aspclean._no_such_ext"
    monkeypatch.setattr(gpu_asp, "DEV_MODULE", missing)
    assert not gpu_asp.available()
    with pytest.raises(ImportError):
        gpu_asp.dev()
    with pytest.raises(ImportError):  # the host module parses _force
        gpu_asp.bind("clean", _force={})


def test_the_slot_sizes_are_d1():
    """DESIGN §10: D1 = b N + 8 N + nb + 48 bh + 64 bytes."""
    sizes = gpu_asp.slot_sizes(np.float32, 100, 70, box_pixels=900, box_rows=30)
    assert sizes == {
        "residual": 4 * 7000,
        "psf": 8 * 7000,
        "mask": 900,
        "rows": 48 * 30,
        "result": 64,
    }
    assert gpu_asp.slot_sizes(np.float64, 3, 5)["rows"] == 48 * 3
    assert dev._DEVICE_LAYOUT == {
        "row_bytes": 48,
        "result_bytes": 64,
        "step_threads": 256,
        "finish_threads": 1024,
    }


#: The arena's alignment of each buffer a pass takes (asp_gpu_exec.cpp: Layout).
ALIGN = 256


def _take(n):
    return -(-max(int(n), 1) // ALIGN) * ALIGN


def _grid_arena(nx, ny, forward, backward, lines, blocks, shared):
    """A grid's tables, zero-row spectrum and global rows' work in the arena:
    the row and column twiddles, the step tables, a zero row and its spectrum
    (forward), and 16 n B for B = min(lines, blocks) when a direction's rows are
    global (L6's S2b requirement); with whether it takes a work spectrum."""
    f = dev._pocketfft_grid_schedule(nx, ny, True, shared)
    b = dev._pocketfft_grid_schedule(nx, ny, False, shared)
    total = _take(8 * f["rows"]["twiddles"].size) + _take(
        16 * f["columns"]["twiddles"].size
    )
    work_blocks = 0
    for schedule, used in ((f, forward), (b, backward)):
        if not used:
            continue
        total += _take(4 * schedule["rows"]["steps"].size)
        if schedule["rows"]["layout"] == "global":
            work_blocks = max(work_blocks, min(lines, blocks))
    if forward:
        total += _take(8 * nx) + _take(16 * (nx // 2 + 1))
    if work_blocks:
        total += _take(16 * nx * work_blocks)
    uses_work = (forward and f["uses_work"]) or (backward and b["uses_work"])
    return total, uses_work


def _d2(ny, nx, passes, blocks, shared, itemsize=8, box=None):
    """DESIGN §10's D2 terms of the placed passes, as this step lays them out:
    psf: the PSF's padded half spectrum 16 hp py, and an arena of the PSF
    (8 N), the padded grid (8 px py), the work spectrum (the FFT ping-pong's
    second half, 16 hp py, when the column passes are odd), the zero-row
    flags and the grid's tables and row work; masks: the scale masks as bytes
    (kMaxScales - 1 = 4 of N: the boxes are not known before the masks), and an
    arena of the mask's rows (8 N, then the inverse's rows), the search
    spectrum F and the product P (16 hx ny each), the work spectrum, the
    scale-0 bytes N, the flags, the 1-D spectra of 4 scales, the borders and
    the boxes, the tables and row work. The arena is the larger pass's."""
    n = ny * nx
    sizes, arena = {}, 0
    if "psf" in passes:
        px, py = gpu_asp.dev()._stage2_sizes(np.float64, ny, nx)["grids"]["psf"][::-1]
        hp = px // 2 + 1
        grid, uses_work = _grid_arena(px, py, True, False, py, blocks, shared)
        psf = grid + _take(8 * n) + _take(8 * px * py) + _take(py)
        psf += _take(16 * hp * py) if uses_work else 0
        sizes["psf_xfr"] = 16 * hp * py
        arena = max(arena, psf)
    if "masks" in passes:
        hx = nx // 2 + 1
        grid, uses_work = _grid_arena(nx, ny, True, True, ny, blocks, shared)
        masks = grid + _take(8 * n) + 2 * _take(16 * hx * ny) + _take(n) + _take(ny)
        masks += _take(16 * hx * ny) if uses_work else 0
        masks += (
            _take(16 * hx * 4)
            + _take(16 * ny * 4)
            + _take(4 * 4 * 4 * 4)
            + _take(4 * 4 * 4)
        )
        sizes["scale_masks"] = 4 * n
        arena = max(arena, masks)
    for p in ("search", "noise"):
        if p not in passes:
            continue
        # the residual's convolutions with the scales: double(residual) for float32 (8 N), F and P, the work
        # spectrum, the inverse's rows (8 N), the 1-D spectra of 4 scales; the search's row extrema (48 bytes for
        # each of the 4 scales' ny rows: it reads the scale masks, 4 N bytes, too), the noise's sample values (8
        # bytes for each of 4 scales' samples, at most ceil(N / stride) with estimateScaleNoise's stride max(1, N //
        # 400000)) and their indices in the slot's noise_idx buffer (8 bytes each, kept per plane: R4)
        hx = nx // 2 + 1
        grid, uses_work = _grid_arena(nx, ny, True, True, ny, blocks, shared)
        scales = grid + (_take(8 * n) if itemsize == 4 else 0) + 2 * _take(16 * hx * ny)
        scales += _take(16 * hx * ny) if uses_work else 0
        scales += _take(8 * n) + _take(16 * hx * 4) + _take(16 * ny * 4)
        if p == "search":
            scales += _take(48 * 4 * ny)
            sizes["scale_masks"] = 4 * n
        else:
            samples = 4 * -(-n // max(1, n // 400000))
            scales += _take(8 * samples)
            sizes["noise_idx"] = 8 * samples
        arena = max(arena, scales)
    if "scale_update" in passes:
        # the padded grid's backward (the rows j < ny): P, the work spectrum, the inverse's rows (8 px ny), the
        # component's 1-D inputs X (16 hp), ay (16 py), gy (8 ny), rx (8 nx); the model's device copy (b N) and the
        # padded PSF spectrum it reads (16 hp py)
        px, py = gpu_asp.dev()._stage2_sizes(np.float64, ny, nx)["grids"][
            "scale_update"
        ][::-1]
        hp = px // 2 + 1
        grid, uses_work = _grid_arena(px, py, False, True, ny, blocks, shared)
        update = grid + _take(16 * hp * py) + (_take(16 * hp * py) if uses_work else 0)
        update += (
            _take(8 * px * ny)
            + _take(16 * hp)
            + _take(16 * py)
            + _take(8 * ny)
            + _take(8 * nx)
        )
        sizes["model"] = itemsize * n
        sizes["psf_xfr"] = 16 * hp * py
        arena = max(arena, update)
    if "residual_phase" in passes:
        # the residual phase's box convolution on the grid of the scale-0 box (bh x bw, default the plane: its
        # grid ly x lx = good_fft_size(2 bh - 1) x good_fft_size(2 bw - 1)): the cutout spectrum, the grid image (bh
        # rows), F, the work spectrum, the inverse's rows (bh of lx), the flags, the input and output boxes
        bh, bw = box or (ny, nx)
        grids = gpu_asp.dev()._stage2_sizes(
            np.float64, ny, nx, box_rows=bh, box_cols=bw
        )
        ly, lx = grids["grids"]["residual_phase"]
        hx = lx // 2 + 1
        grid, uses_work = _grid_arena(lx, ly, True, True, ly, blocks, shared)
        phase = grid + 2 * _take(16 * hx * ly) + 2 * _take(8 * lx * bh) + _take(ly)
        phase += (_take(16 * hx * ly) if uses_work else 0) + 2 * _take(8 * bh * bw)
        arena = max(arena, phase)
    if "padded_convolve" in passes or "objective" in passes:
        px, py = gpu_asp.dev()._stage2_sizes(np.float64, ny, nx)["grids"]["psf"][::-1]
        hp = px // 2 + 1
        sizes["psf_xfr"] = 16 * hp * py
    if "padded_convolve" in passes:
        # the write-back: the padded grid's both directions, the grid image (ny rows of px), F, the work spectrum,
        # the inverse's rows (ny of px), the flags, acc (the box's pixels)
        bh, bw = box or (ny, nx)
        grid, uses_work = _grid_arena(px, py, True, True, py, blocks, shared)
        padded = grid + 2 * _take(8 * px * ny) + _take(16 * hp * py) + _take(py)
        padded += (_take(16 * hp * py) if uses_work else 0) + _take(8 * bh * bw)
        arena = max(arena, padded)
    if "objective" in passes:
        # the padded branch's evaluation, the largest: the backward plans (c2r ny lines), SA and SD, the work
        # spectrum, the inverse's rows (ny of px), Gx, Hx, Gy, Hy, CA and CD (the image's ny x nx at most); and the
        # cutout spectra's cache 16 hp py
        grid, uses_work = _grid_arena(px, py, False, True, ny, blocks, shared)
        objective = grid + 2 * _take(16 * hp * py) + _take(8 * px * ny)
        objective += (_take(16 * hp * py) if uses_work else 0) + 2 * _take(16 * hp)
        objective += 2 * _take(16 * py) + 2 * _take(8 * ny * nx)
        sizes["cutouts"] = 16 * hp * py
        arena = max(arena, objective)
    if arena:
        sizes["arena"] = arena
    return sizes


@pytest.mark.parametrize(
    "shape", [(100, 70), (16, 6534), (77, 121)], ids=["100x70", "16x6534", "77x121"]
)
def test_the_slot_sizes_are_d2(shape):
    """DESIGN §10's D2: D1 (unchanged) plus the placed passes' buffers, with
    L6's global row work 16 n B (rows of 6534 are longer than the shared
    memory: B = min(lines, the resident blocks)); none without a pass."""
    ny, nx = shape
    blocks, shared = 410, 101376
    d1 = gpu_asp.slot_sizes(np.float64, ny, nx)
    assert gpu_asp.slot_sizes(np.float64, ny, nx, passes=()) == d1
    combinations = [(p,) for p in gpu_asp.PASSES]
    combinations += [("psf", "masks"), ("search", "scale_update"), gpu_asp.PASSES]
    for dtype in (np.float64, np.float32):
        d1 = gpu_asp.slot_sizes(dtype, ny, nx)
        for passes in combinations:
            sizes = gpu_asp.slot_sizes(
                dtype, ny, nx, passes=passes, row_blocks=blocks, shared_bytes=shared
            )
            expected = _d2(ny, nx, passes, blocks, shared, np.dtype(dtype).itemsize)
            assert sizes == d1 | expected, (dtype, passes)
    both = gpu_asp.slot_sizes(
        np.float32, ny, nx, passes=gpu_asp.PASSES, row_blocks=blocks
    )
    assert both["psf_xfr"] == _d2(ny, nx, ("psf",), blocks, shared)["psf_xfr"]
    # the residual phase sized by a smaller scale-0 box (rows, columns)
    box = (max(1, ny // 2), max(1, nx // 3))
    small = gpu_asp.slot_sizes(
        np.float64,
        ny,
        nx,
        box_rows=box[0],
        passes=("residual_phase",),
        row_blocks=blocks,
        shared_bytes=shared,
        box_cols=box[1],
    )
    assert (
        small["arena"]
        == _d2(ny, nx, ("residual_phase",), blocks, shared, box=box)["arena"]
    )
    assert small["arena"] < _d2(ny, nx, ("residual_phase",), blocks, shared)["arena"]
    if nx == 6534:  # the rows' work is in it: 16 n B with B = min(rows, 410)
        work = 16 * nx * min(ny, blocks)
        assert (
            both["arena"] >= work
            and _d2(ny, nx, ("masks",), 1, shared)["arena"] < both["arena"]
        )


# ---------------------------------------------------------------- the PTX audit (G8 part)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_device_step_kernels_are_exact(arch, dtype):
    """The step and the finish of each residual dtype, compiled as CuPy
    compiles them (after the prelude): no ``.ftz``, no fused or approximate
    float operation, add, sub and mul only ``.rn``, and no conversion but the
    prelude's; the kernels' arithmetic is there to be checked."""
    ptx = ptx_audit.module_ptx(
        gpu_asp.SOURCE, gpu_asp.names(dtype), arch, prelude=gpu_asp.PRELUDE
    )
    assert ptx_audit.violations(ptx, cvt=ptx_audit.PRELUDE_PROBE_CVT) == []
    ops = {".".join(op) for op in ptx_audit.float_ops(ptx)}
    assert {"mul.rn.f64", "add.rn.f64", "sub.rn.f64"} <= ops
    converts = {op for op in ops if op.startswith("cvt")}
    assert converts == (
        set(ptx_audit.PRELUDE_PROBE_CVT) if dtype is np.float32 else set()
    )


# ---------------------------------------------------------------- the device
@pytest.fixture(scope="module")
def device():
    try:
        return gpu_asp.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


#: The plane and box capacity of the tests' slot: 2^20 + 2^14 pixels, and a
#: box of up to 2^20 + 64 rows (a column of 2^20 pixels).
_CAPACITY, _ROWS = (1 << 20) + (1 << 14), (1 << 20) + 64


@pytest.fixture(scope="module")
def table(device):
    """One slot that holds every plane of these tests, both dtypes compiled."""
    kernels = [gpu_asp.kernels(device, d) for d in DTYPES]
    sizes = gpu_asp.slot_sizes(np.float64, 1, _CAPACITY, box_rows=_ROWS)
    made = gpu_asp.Table(device, kernels, [sizes])
    yield made
    made.close()
    device.pool.free_all_blocks()


@pytest.fixture
def attached(table):
    """The table set on this thread for one test."""
    with table:
        yield table


# ---------------------------------------------------------------- T4
SUM_LENGTHS = (1, 2, 31, 1000, 1 << 20)
SUM_KINDS = ("random", "wide", "subnormal", "zeros_90", "zero")


def _sum_values(kind, n, rng):
    """n values v whose squares v * v are of the kind: normal draws; squares
    from 1e-300 to 1e150; squares mostly subnormal (or 0); 90 % signed
    zeros; only signed zeros."""
    sign = rng.choice([-1.0, 1.0], n)
    if kind == "random":
        return rng.standard_normal(n)
    if kind == "wide":
        return sign * 10.0 ** rng.uniform(-150.0, 75.0, n)
    if kind == "subnormal":
        return sign * 10.0 ** rng.uniform(-162.0, -153.0, n)
    if kind == "zeros_90":
        v = rng.standard_normal(n)
        v[rng.random(n) < 0.9] = 0.0
        return np.where(v == 0.0, sign * 0.0, v)
    return sign * 0.0


def _near_square(n):
    rows = max(r for r in range(1, math.isqrt(n) + 1) if n % r == 0)
    return rows, n // rows


def _sum_layouts(n):
    """(plane shape, box) layouts of n terms: a row, a near-square box that is
    the whole plane, a column, and the near-square box inside a larger plane
    (whose other pixels the sum must leave out)."""
    rows, cols = _near_square(n)
    return [
        ((1, n), (0, 0, n - 1, 0)),
        ((rows, cols), (0, 0, cols - 1, rows - 1)),
        ((n, 1), (0, 0, 0, n - 1)),
        ((rows + 5, cols + 7), (3, 2, cols + 2, rows + 1)),
    ]


#: Every kind in float64; in float32 the kinds it holds (its range has neither
#: the wide nor the subnormal squares).
SUM_CASES = [(kind, np.float64) for kind in SUM_KINDS]
SUM_CASES += [(kind, np.float32) for kind in ("random", "zeros_90", "zero")]


@pytest.mark.parametrize(
    "kind, dtype", SUM_CASES, ids=[f"{k}-{np.dtype(d).name}" for k, d in SUM_CASES]
)
@pytest.mark.parametrize("n", SUM_LENGTHS)
def test_the_device_sum_certifies_the_serial_sum(attached, n, kind, dtype):
    """T4: the reference's serial sum of the squares (from +0, row-major order
    over the box) lies in [value - radius, value + radius], as the certified
    test forms the ends; an all-zero box gives +0 with radius 0; the step that
    measured the box changed nothing (a zero PSF). The box's largest and
    smallest value come with the lowest index that holds them (signed zeros
    equal, many ties in the zero kinds), up to 2^20 rows of the finish's
    serial merge."""
    rng = np.random.default_rng([n, SUM_KINDS.index(kind), DTYPES.index(dtype)])
    for shape, (i0, j0, i1, j1) in _sum_layouts(n):
        plane = rng.standard_normal(shape) * 1e10  # outside the box: not summed
        values = _sum_values(kind, n, rng).astype(dtype)
        plane = plane.astype(dtype)
        plane[j0 : j1 + 1, i0 : i1 + 1] = values.reshape(j1 - j0 + 1, i1 - i0 + 1)
        r = dev._device_sum_check(plane, (i0, j0, i1, j1))
        assert r["entered"] and not r["nonfinite"] and r["unchanged"], (shape, r)
        box = plane[j0 : j1 + 1, i0 : i1 + 1].astype(np.float64)
        v = box.ravel()
        serial = np.add.accumulate(v * v)[-1]
        assert r["n"] == n
        assert r["lo"] <= serial <= r["hi"], (shape, serial, r)
        if not np.any(v):
            assert _bits(r["value"]) == 0 and _bits(r["radius"]) == 0, r
        for value, index, pick in (("mx", "kmx", np.argmax), ("mn", "kmn", np.argmin)):
            j, i = np.unravel_index(pick(box), box.shape)
            assert r[index] == (j0 + j) * shape[1] + (i0 + i), (shape, value)
            assert _bits(r[value]) == _bits(box[j, i]), (shape, value)


# ---------------------------------------------------------------- T5
STEP_SHAPES = ((257, 193), (64, 512))  # (ny, nx)
STEP_KINDS = ("random", "zeros", "ties", "symmetric", "subnormal")


def _boxes(ny, nx):
    return {
        "whole": (0, 0, nx - 1, ny - 1),
        "interior": (nx // 4, ny // 4, 3 * nx // 4, 3 * ny // 4),
        "pixel": (nx // 3, ny // 5, nx // 3, ny // 5),
        "left": (0, 3, 9, ny - 4),
        "right": (nx - 10, 3, nx - 1, ny - 4),
        "top": (3, 0, nx - 4, 7),
        "bottom": (3, ny - 8, nx - 4, ny - 1),
    }


def _corners(ny, nx):
    return [(0, 0), (nx - 1, 0), (0, ny - 1), (nx - 1, ny - 1)]


def _positions(ny, nx, rng):
    """The centre, the corners and the middle of each edge (partial overlaps),
    then random pixels."""
    fixed = [(nx // 2, ny // 2), *_corners(ny, nx)]
    fixed += [(nx // 2, 0), (0, ny // 2), (nx - 1, ny // 2), (nx // 2, ny - 1)]
    drawn = zip(
        rng.integers(0, nx, 3).tolist(), rng.integers(0, ny, 3).tolist(), strict=True
    )
    return np.array(fixed + list(drawn), np.int64)


def _step_case(kind, shape, dtype, box, rng):
    """(residual, psf, mask, positions, factors) of a T5 case."""
    ny, nx = shape
    i0, j0, i1, j1 = box
    mask = np.zeros(shape)
    mask[j0 : j1 + 1, i0 : i1 + 1] = 1.0
    inside = mask[j0 : j1 + 1, i0 : i1 + 1]
    if inside.size > 4:
        inside[rng.random(inside.shape) < 0.15] = 0.0  # holes inside the box
    positions = _positions(ny, nx, rng)
    psf = rng.standard_normal(shape)
    if kind == "random":
        residual = rng.standard_normal(shape)
        zero = rng.random(shape) < 0.05
        residual[zero] = rng.choice([0.0, -0.0], int(zero.sum()))
        factors = rng.uniform(-0.5, 0.5, len(positions))
    elif kind == "zeros":
        residual = rng.choice([0.0, -0.0], shape)
        # -0 - sf * p is +0 where sf * p is -0
        psf = rng.choice([0.0, -0.0], shape)
        factors = np.resize([0.5, -0.5, 0.0, -0.0, 1.0, -2.0], len(positions))
    elif kind in ("ties", "symmetric"):
        # A compact PSF at the corners leaves the box's extremes alone: equal
        # maxima in one row and in two (ties), or +1 and -1 (|max| = |min|).
        # In a box wide enough, the two columns are one thread's (256 apart).
        residual = 0.01 * rng.standard_normal(shape)
        psf = np.zeros(shape)
        psf[ny // 2 - 2 : ny // 2 + 3, nx // 2 - 2 : nx // 2 + 3] = 0.01 * (
            rng.standard_normal((5, 5))
        )
        cols = (i0 + (i1 - i0) // 3, i0 + 2 * (i1 - i0) // 3)
        if i1 - i0 > 262:
            cols = (i0 + 3, i0 + 3 + 256)
        rows = (j0 + (j1 - j0) // 3, j0 + 2 * (j1 - j0) // 3)
        for j in rows:
            mask[j, list(cols)] = 1.0
        if kind == "ties":
            residual[rows[0], cols[0]] = residual[rows[0], cols[1]] = 1.0
            residual[rows[1], cols[0]] = residual[rows[1], cols[1]] = 1.0
        else:
            residual[rows[0], cols[0]], residual[rows[1], cols[1]] = -1.0, 1.0
        positions = np.array(_corners(ny, nx) * 2, np.int64)
        factors = rng.uniform(-0.5, 0.5, len(positions))
    else:  # subnormal: results below the smallest normal number of the dtype
        tiny = 1e-39 if dtype is np.float32 else 1e-310
        residual = tiny * rng.uniform(-1.0, 1.0, shape)
        factors = tiny * rng.uniform(-1.0, 1.0, len(positions))
    return residual.astype(dtype), psf.astype(dtype), mask, positions, factors


def _numpy_steps(residual, psf, positions, factors):
    """The point updates in NumPy: a rounded product, then a rounded difference,
    then the residual's dtype."""
    r = residual.copy()
    ny, nx = r.shape
    p = psf.astype(np.float64)
    for (pi, pj), sf in zip(positions.tolist(), factors.tolist(), strict=True):
        di, dj = nx // 2 - pi, ny // 2 - pj
        i0, i1, j0, j1 = max(0, -di), min(nx, nx - di), max(0, -dj), min(ny, ny - dj)
        if i1 > i0 and j1 > j0:
            window = p[j0 + dj : j1 + dj, i0 + di : i1 + di]
            with np.errstate(all="ignore"):
                r[j0:j1, i0:i1] = (
                    r[j0:j1, i0:i1].astype(np.float64) - sf * window
                ).astype(r.dtype)
    return r


def _assert_step_bitwise(r, residual, psf, positions, factors, whole):
    steps = len(factors)
    assert r["entered"] and r["steps"] == steps and r["nonfinite_at"] == -1, r
    assert r["whole_image"] == whole
    expected = _numpy_steps(residual, psf, positions, factors)
    assert np.array_equal(_bits(r["host_residual"]), _bits(expected))
    assert np.array_equal(_bits(r["device_residual"]), _bits(r["host_residual"]))
    for name in ("peak", "peak_signed", "max_abs", "pos_i", "pos_j"):
        assert np.array_equal(_bits(r[name]), _bits(r[f"host_{name}"])), name
    lo, hi = r["sum"] - r["radius"], r["sum"] + r["radius"]
    assert np.all((lo <= r["host_sum"]) & (r["host_sum"] <= hi))


@pytest.mark.parametrize("kind", STEP_KINDS)
@pytest.mark.parametrize("box", list(_boxes(64, 64)))
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("shape", STEP_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_the_device_step_is_the_host_step(attached, shape, dtype, box, kind):
    """T5: steps at the centre, the corners, the edges and random pixels, each
    on the residual the step before left on the device: the residual, the
    peak and its sign, and the search's value and pixel are the host's bits
    after every step, and the host's serial sum lies in the device sum's
    radius."""
    ny, nx = shape
    seed = [
        ny,
        nx,
        DTYPES.index(dtype),
        list(_boxes(ny, nx)).index(box),
        STEP_KINDS.index(kind),
    ]
    rng = np.random.default_rng(seed)
    limits = _boxes(ny, nx)[box]
    residual, psf, mask, positions, factors = _step_case(
        kind, shape, dtype, limits, rng
    )
    r = dev._device_step_check(residual, psf, mask, limits, positions, factors)
    _assert_step_bitwise(r, residual, psf, positions, factors, box == "whole")
    if kind == "subnormal":
        small = np.abs(r["host_residual"]) < np.finfo(dtype).tiny
        assert np.any(small & (r["host_residual"] != 0)), "no subnormal result"
    if kind in ("ties", "symmetric") and box != "pixel":
        assert np.all(np.abs(r["host_max_abs"]) == 1.0)


@pytest.mark.parametrize("box", ["whole", "interior", "top"])
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
def test_a_plane_that_leaves_and_enters_again(attached, dtype, box):
    """After a leave the residual comes back with the steps' bits, and the next
    entry uploads the residual only: the bits stay the host's."""
    ny, nx = STEP_SHAPES[0]
    rng = np.random.default_rng([7, DTYPES.index(dtype), len(box)])
    limits = _boxes(ny, nx)[box]
    residual, psf, mask, positions, factors = _step_case(
        "random", (ny, nx), dtype, limits, rng
    )
    r = dev._device_step_check(
        residual, psf, mask, limits, positions, factors, reenter=True
    )
    _assert_step_bitwise(r, residual, psf, positions, factors, box == "whole")


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
def test_a_plane_that_enters_again_uploads_its_residual_once(attached, dtype):
    """Residency (DESIGN §6.2): a plane that leaves the device and enters again
    with no host write between uploads its residual once (the device's copy
    stays valid); each leave after a step downloads it (the host's copy was
    stale), and the bits are the host's."""
    ny, nx = STEP_SHAPES[1]
    rng = np.random.default_rng([8, DTYPES.index(dtype)])
    limits = _boxes(ny, nx)["interior"]
    residual, psf, mask, positions, factors = _step_case(
        "random", (ny, nx), dtype, limits, rng
    )
    n, b, k = ny * nx, np.dtype(dtype).itemsize, len(factors)
    nb = (limits[2] - limits[0] + 1) * (limits[3] - limits[1] + 1)
    for reenter, entries, leaves in ((False, 1, 1), (True, k, k)):
        r = dev._device_step_check(
            residual, psf, mask, limits, positions, factors, reenter=reenter
        )
        _assert_step_bitwise(r, residual, psf, positions, factors, False)
        assert r["residual_uploads"] == 1
        # the PSF as doubles and the box mask once, the residual once, a zero
        # result per entry; a result per step, the residual per leave
        assert r["upload_bytes"] == 8 * n + nb + b * n + 64 * entries
        assert r["download_bytes"] == 64 * k + b * n * leaves


def test_the_bounding_box_does_not_change_the_box_values(attached):
    """peakResidualMasked runs over the mask's bounding box; the box lies in
    it, so the host's values on a larger bounding box are the same."""
    ny, nx = STEP_SHAPES[1]
    rng = np.random.default_rng(11)
    box = _boxes(ny, nx)["interior"]
    residual, psf, mask, positions, factors = _step_case(
        "random", (ny, nx), np.float64, box, rng
    )
    bbox = (box[0] - 5, box[1] - 3, box[2] + 7, box[3] + 2)
    r = dev._device_step_check(residual, psf, mask, box, positions, factors, bbox=bbox)
    _assert_step_bitwise(r, residual, psf, positions, factors, False)


FLAGGED = [
    # the update overflows float32, in the box and outside it
    (np.float32, 3e38, -1e38, (32, 20), (0, 0, 63, 47)),
    (np.float32, 3e38, -1e38, (32, 20), (0, 0, 9, 9)),
    (np.float64, 1e200, 0.0, (40, 30), (0, 0, 63, 47)),  # its square overflows
    (np.float64, -1e200, 0.0, (40, 30), (30, 25, 45, 35)),
]


@pytest.mark.parametrize("dtype, value, factor, pixel, box", FLAGGED)
def test_values_that_are_not_finite_are_flagged(
    attached, dtype, value, factor, pixel, box
):
    """A step that makes a value that is not finite, an updated pixel inside
    the box or outside it or a square, reports it (NonFinite): the plane would
    replay on the host."""
    ny, nx = 48, 64
    residual = np.zeros((ny, nx), dtype)
    residual[pixel[1], pixel[0]] = value
    psf = np.zeros((ny, nx), dtype)
    psf[ny // 2, nx // 2] = 1.0
    mask = np.ones((ny, nx))
    positions = np.array([pixel], np.int64)
    r = dev._device_step_check(residual, psf, mask, box, positions, np.array([factor]))
    assert r["entered"] and r["nonfinite_at"] == 0 and r["steps"] == 0


def test_a_sum_that_overflows_is_not_finite(attached):
    """Finite squares whose sum overflows: the sum is not a Sum."""
    plane = np.full((2, 3), 1.2e154)
    r = dev._device_sum_check(plane, (0, 0, 2, 1))
    assert r["entered"] and r["nonfinite"]


@pytest.mark.parametrize(
    "box",
    [(5, 4, 4, 19), (5, 4, 29, 3), (-1, 0, 3, 3), (0, 0, 40, 3), (0, 0, 3, 32)],
    ids=["no_columns", "no_rows", "left_of_plane", "right_of_plane", "below_plane"],
)
def test_a_box_that_is_empty_or_outside_stays_on_the_host(attached, box):
    ny, nx = 32, 40
    residual = np.ones((ny, nx))
    r = dev._device_sum_check(residual, box)
    assert not r["entered"]


@pytest.mark.parametrize("short", ["residual", "psf", "mask", "rows"])
def test_a_plane_the_slot_does_not_hold_stays_on_the_host(device, short):
    """Each of the slot's buffers must hold the plane (D1), or the plane stays
    on the host; a plane that fits runs."""
    ny, nx = 16, 24
    sizes = gpu_asp.slot_sizes(np.float64, ny, nx)
    k = gpu_asp.kernels(device, np.float64)
    plane = np.ones((ny, nx))
    whole = (0, 0, nx - 1, ny - 1)
    small = dict(sizes, **{short: sizes[short] - 1})
    for slot, fits in ((sizes, True), (small, False)):
        table = gpu_asp.Table(device, [k], [slot])
        try:
            with table:
                assert dev._device_sum_check(plane, whole)["entered"] is fits
        finally:
            table.close()


# ---------------------------------------------------------------- the table and the self-test
def test_no_table_no_device(device):
    """Without a table on this thread a device entry raises RuntimeError, and
    a step kernel of another dtype is refused."""
    dev._set_device(None)
    with pytest.raises(RuntimeError, match="no table is set"):
        dev._device_sum_check(np.ones((2, 2)), (0, 0, 1, 1))
    k = gpu_asp.kernels(device, np.float64)
    table = gpu_asp.Table(device, [k], [gpu_asp.slot_sizes(np.float32, 2, 2)])
    try:
        with table:
            with pytest.raises(RuntimeError, match="no step kernel"):
                dev._device_sum_check(np.ones((2, 2), np.float32), (0, 0, 1, 1))
        with pytest.raises(RuntimeError, match="no table is set"):
            dev._device_sum_check(np.ones((2, 2)), (0, 0, 1, 1))
    finally:
        table.close()


def test_the_table_is_checked(device):
    """_set_device refuses a table without slots, a step kernel or a context,
    a negative floor or a short result buffer (ValueError), a missing key
    (KeyError) and invalid test knobs ("knobs", bind's ``_force``: ValueError
    or TypeError, with ``_force``'s message);
    a refused table leaves none set."""
    k = gpu_asp.kernels(device, np.float64)
    table = gpu_asp.Table(device, [k], [gpu_asp.slot_sizes(np.float64, 2, 2)])
    try:
        good = table.table
        slot = good["slots"][0]
        bad = [
            (dict(good, slots=[]), ValueError, "no slot"),
            (dict(good, step_float32=0, step_float64=0), ValueError, "no step kernel"),
            (dict(good, context=0), ValueError, "context is 0"),
            (dict(good, floor=-1), ValueError, "floor is negative"),
            (dict(good, slots=[dict(slot, result_bytes=63)]), ValueError, "kResult"),
            (dict(good, slots=[dict(slot, mask=0)]), ValueError, "mask is 0"),
            ({k: v for k, v in good.items() if k != "finish"}, KeyError, "finish"),
        ]
        for value, error, message in bad:
            with pytest.raises(error, match=message):
                dev._set_device(value)
            with pytest.raises(RuntimeError, match="no table is set"):
                dev._device_sum_check(np.ones((2, 2)), (0, 0, 1, 1))
        for knobs, error, expected in [
            ({"fail_at": -1}, ValueError, "_force['fail_at']=-1: expected a device step count >= 0"),
            ({"fail_at": "soon"}, TypeError, "_force['fail_at']='soon': expected a device step count >= 0, not str"),
            ("fail_at=3", TypeError, "_force must be None or a dict, not str"),
        ]:  # fmt: skip
            with pytest.raises(error) as raised:
                dev._set_device(dict(good, knobs=knobs))
            assert type(raised.value) is error and str(raised.value) == expected
            with pytest.raises(RuntimeError, match="no table is set"):
                dev._device_sum_check(np.ones((2, 2)), (0, 0, 1, 1))
        dev._set_device(dict(good, knobs=None))
        assert dev._device_sum_check(np.ones((2, 2)), (0, 0, 1, 1))["entered"]
        dev._set_device(good)
        assert dev._device_sum_check(np.ones((2, 2)), (0, 0, 1, 1))["entered"]
    finally:
        dev._set_device(None)
        table.close()


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
def test_the_self_test_passes(device, dtype):
    assert gpu_asp.self_test(device, dtype) is None
    k = gpu_asp.prepare(device, dtype)
    assert isinstance(k, gpu_asp.Kernels) and k.dtype == np.dtype(dtype)
    assert k.step_ptr != 0 and k.finish_ptr != 0


def test_a_failed_self_test_routes_with_one_warning(device, monkeypatch, caplog):
    """A self-test that finds a difference (forced here) makes ``prepare``
    return None and logs one warning per process and dtype."""
    monkeypatch.setattr(gpu_asp, "_self_tests", {})
    monkeypatch.setattr(gpu_asp, "_step_mismatch", lambda r: "forced difference")
    with caplog.at_level(logging.WARNING, logger="astroviper.kernels"):
        assert gpu_asp.prepare(device, np.float32) is None
        assert gpu_asp.prepare(device, np.float32) is None
    warnings = [r for r in caplog.records if "self-test failed" in r.getMessage()]
    assert len(warnings) == 1 and "forced difference" in warnings[0].getMessage()
    monkeypatch.setattr(gpu_asp, "_self_tests", {})
    monkeypatch.setattr(gpu_asp.dev(), "_device_step_check", _raise_cuda_error)
    assert "RuntimeError: asp device: a launch failed" in gpu_asp.self_test(
        device, np.float64
    )


def _raise_cuda_error(*args, **kwargs):
    raise RuntimeError("asp device: a launch failed")


# ---------------------------------------------------------------- the entries: T6, T7, T11, P5
#: asp=gpu's entries with the floor at 0 and no test knob.
GPU = {entry: gpu_asp.bind(entry, gpu_min_size=0) for entry in ("clean", "clean_cube")}


def _entry(entry, floor=0, force=None, place="auto"):
    """asp=gpu's ``entry`` with ``gpu_min_size=floor`` (None: the default), the
    test knobs ``force`` (``_force``) and the stage-2 placement ``place``
    (``_place``)."""
    if (floor, force, place) == (0, None, "auto"):
        return GPU[entry]
    return gpu_asp.bind(entry, gpu_min_size=floor, _force=force, _place=place)


@pytest.fixture
def gpu(device, monkeypatch):
    """The list of the reports (path and trace fields) of asp=gpu's calls.
    It also keeps the process-wide state a test may change: a device failure,
    the warnings."""
    monkeypatch.setattr(gpu_asp, "_failure", None)
    monkeypatch.setattr(gpu_asp, "_warned", set())
    reports = []

    def record(kernel, path, **fields):
        assert kernel == "asp"
        reports.append(dict(fields, path=path))

    monkeypatch.setattr(gpu_asp, "report_path", record)
    return reports


def _check_gpu(
    reports,
    inputs,
    threads=(1, 2, 6),
    entry="clean",
    device_run=True,
    floor=0,
    force=None,
    place="auto",
    **options,
):
    """asp=gpu (with ``gpu_min_size=floor`` and the test knobs ``force``, see
    :func:`_entry`) gives the reference's outcome and asp=fast's, byte for byte
    (the residual, the model and every value of the result, the wall times
    excepted: the digests), at each thread count; with ``device_run`` every
    call ran device steps (path "gpu") and no replay. The entry is
    _entry(entry, floor, force, place) (the module's at the defaults, else
    bind's; place: _place). Each call runs as the first of a process would (a
    forced device failure of one routes none of the others). Returns the
    reference's outcome and the calls' reports."""
    function = _entry(entry, floor, force, place)
    expected = fast_suite._call(
        fast_suite.REFERENCE[entry], inputs, fast_suite.REFERENCE_THREADS, options
    )
    assert not isinstance(expected[0], type), expected  # the reference ran the call
    runs = []
    for n in threads:
        fast = fast_suite._call(fast_suite.FAST[entry], inputs, n, options)
        reports.clear()
        gpu_asp._failure = None  # the gpu fixture restores it
        got = fast_suite._call(function, inputs, n, options)
        fast_suite._assert_same(fast, expected, f"fast {entry} at {n} threads")
        fast_suite._assert_same(got, expected, f"gpu {entry} at {n} threads")
        assert len(reports) == 1, reports
        runs.append(reports[0])
        if device_run:
            assert reports[0]["path"] == "gpu", reports[0]
            assert reports[0]["device_iterations"] > 0 and reports[0]["replays"] == 0
    return expected, runs


def _points(n, seed=0, count=24):
    """A point-dominated sky (``count`` points of 2e-3 to 1e-2 away from the
    edges) convolved with the PSF, with PSF-smoothed noise of rms 2e-5."""
    rng = np.random.default_rng(1000 * n + seed)
    psf = fast_suite._psf(n, n)
    sky = np.zeros((n, n))
    margin = n // 10
    ys = rng.integers(margin, n - margin, count)
    xs = rng.integers(margin, n - margin, count)
    np.add.at(sky, (ys, xs), rng.uniform(2e-3, 1e-2, count))
    if seed % 2:
        sky += fast_suite._gauss(n, n, n // 2, n // 3, n / 16, 4e-3)  # some extent
    dirty = fast_suite._noisy(sky, psf, 4000 + seed, np.ones((n, n), bool), 2e-5)
    return psf, dirty


def _edge_box(n):
    mask = np.zeros((n, n))
    mask[: n // 3, n // 2 :] = 1.0  # touches the top and right edges
    return mask


MASKS = {
    "none": lambda n: None,
    "ones": lambda n: np.ones((n, n)),
    "disk": lambda n: fast_suite._disk(n, n, n // 2, n // 2, 0.4 * n),
    "edge_box": _edge_box,
}


def _peak(dirty, mask):
    region = dirty if mask is None else dirty[mask > 0.99]
    return float(np.abs(region).max())


def _scene(n, mask, max_iter, seed=0, dtype=np.float64, threshold=1e-7):
    """A ``clean`` call on a point sky of n x n pixels under ``mask``, and the
    fused threshold above its peak (every Asp iteration then switches to a
    Hogbom run)."""
    psf, dirty = _points(n, seed)
    m = MASKS[mask](n)
    inputs = fast_suite._plane(psf, dirty, m, threshold, max_iter, dtype)
    return inputs, 2.0 * _peak(dirty, m)


#: Production's options (deconvolve.asp_clean: residual components, scale
#: significance, positive only, significance gain 0.3, divergence (1, 1.3,
#: inf)) with the components and residual fits returned.
PRODUCTION = fast_suite.CORAL | {"record_components": True}
#: The kernel's own (gain 0.3, no residual components, no significance).
KERNEL = fast_suite.KERNEL | {"record_components": True}
#: The same for clean_cube, which returns no components.
KERNEL_CUBE, PRODUCTION_CUBE = fast_suite.KERNEL, fast_suite.CORAL


@pytest.mark.parametrize(
    "n, mask, base, long_runs, dtype",
    [
        (128, "none", "kernel", "fused", np.float64),
        (128, "edge_box", "kernel", "fused", np.float64),
        (256, "ones", "kernel", "fused", np.float64),
        (320, "none", "kernel", "no_change", np.float32),
        (384, "disk", "kernel", "fused", np.float64),
        (384, "edge_box", "kernel", "no_change", np.float64),
        (128, "disk", "production", "fused", np.float64),
        (192, "edge_box", "production", "fused", np.float64),
        (256, "disk", "production", "fused", np.float32),
        (128, "ones", "production", "no_change", np.float64),
        (160, "none", "production", "no_change", np.float64),
    ],
    ids=lambda v: np.dtype(v).name if isinstance(v, type) else str(v),
)
def test_long_hogbom_runs(gpu, n, mask, base, long_runs, dtype):
    """T6: scenes of 128^2 to 384^2 whose Hogbom runs are long (the fused
    threshold above the peak, or the no-change switch), with masks none, all
    ones, a disk and a box at the edges, at 1, 2 and 6 threads. One plane: one
    slot, entered at the second point update of each run; with the kernel's
    options (no residual-shaped phase) most iterations run on the device."""
    inputs, fused = _scene(
        n, mask, 200 if base == "kernel" else 120, seed=n % 3, dtype=dtype
    )
    options = (KERNEL if base == "kernel" else PRODUCTION) | (
        {"asp_fused_threshold": fused}
        if long_runs == "fused"
        else {"asp_no_change_tolerance": 0.5}
    )
    expected, runs = _check_gpu(gpu, inputs, **options)
    iterations = expected[2]["iterations_performed"]
    for r in runs:
        assert r["slots"] == 1 and r["device_planes"] == 1 and r["device_runs"] >= 1
        if base == "kernel":
            assert r["device_iterations"] >= iterations // 2, (r, iterations)


#: stop -> (threshold share of the peak, options, budget, stop code, seed of
#: the sky, spike): the spike, a pixel of that share of the peak added to the
#: dirty image unconvolved, raises the masked sum of squares when a Hogbom step
#: subtracts the PSF at it (g |psf|^2 = 0.3 x 4 pi > 2), so that the divergence
#: test with f = 1.0001 stops the plane at the next iteration; the significance
#: exit with an explicit limit of 10 (the default limit, threshold / noise,
#: finds no significant scale in these scenes).
STOPS = {
    "threshold": (0.25, {}, 400, 2, 1, 0.0),
    "budget": (0.0, {}, 120, 1, 1, 0.0),
    "divergence": (
        0.0,
        {
            "max_iter_divergence": 1,
            "divergence_rms_factor": 1.0001,
            "divergence_peak_factor": np.inf,
        },
        300,
        4,
        0,
        0.5,
    ),
    "stop_point_mode": (0.0, {"asp_stop_point_mode": 40}, 300, 5, 1, 0.0),
    "significance": (
        0.3,
        {
            "asp_scale_significance": True,
            "asp_significance": 10.0,
            "asp_significance_gain": 0.3,
        },
        300,
        2,
        0,
        0.0,
    ),
}


@pytest.mark.parametrize("stop", list(STOPS))
def test_stops_inside_runs(gpu, stop):
    """T6: the threshold, the budget, the divergence test (f = 1.0001, the
    certified test on device sums), the stop point mode and the significance
    exit end the model update inside a Hogbom run (stop codes 2, 1, 4, 5, 2).
    The divergence and the significance exit are each decided right after a
    device step: every point update ran on the device, the last component
    before the divergence stop and the one before the first significance
    component (a scale) among them."""
    share, options, max_iter, code, seed, spike = STOPS[stop]
    inputs, fused = _scene(192, "disk", max_iter, seed=seed)
    if spike:
        dirty = inputs["residual"].copy()
        dirty[116, 66] += spike * fused / 2.0
        dirty.flags.writeable = False
        mask = MASKS["disk"](192)
        inputs, fused = inputs | {"residual": dirty}, 2.0 * _peak(dirty, mask)
    if share:  # a threshold at this share of the peak, reached in the first runs
        inputs = inputs | {"threshold_per_cycle": share * fused / 2.0}
    expected, runs = _check_gpu(
        gpu, inputs, **(KERNEL | {"asp_fused_threshold": fused} | options)
    )
    result = expected[2]
    assert result["stop_code"] == code
    scales = result["components"][:, 2]
    points = result["timing"]["n_point_components"]
    if stop == "divergence":
        assert scales[-1] == 0.0 and result["timing"]["n_hogbom_runs"] == 1
    if stop == "significance":
        assert result["timing"]["n_significance_components"] > 0
        # the first scale component after the start, and the update before it
        first = int(np.flatnonzero(scales[1:] > 0)[0]) + 1
        assert scales[first - 1] == 0.0
    if stop in ("divergence", "significance"):
        assert all(r["device_iterations"] == points for r in runs), (runs, points)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
def test_float32_and_float64_planes(gpu, dtype):
    inputs, fused = _scene(160, "ones", 150, seed=2, dtype=dtype)
    _check_gpu(gpu, inputs, threads=(1, 6), **(KERNEL | {"asp_fused_threshold": fused}))


def _point_cube(
    n=128,
    planes=3,
    broadcast=False,
    dtype=np.float64,
    masks=("disk", "ones", "edge_box"),
    max_iter=(150, 120, 90),
):
    """A 1 x 1 x planes cube of point skies, each with its mask, budget and PSF
    (or one broadcast PSF), and the fused threshold above every peak."""
    skies = [_points(n, seed) for seed in range(planes)]
    stack = [MASKS[masks[p % len(masks)]](n) for p in range(planes)]
    stack = [np.ones((n, n)) if m is None else m for m in stack]
    psf = (
        skies[0][0][None, None, None]
        if broadcast
        else np.stack([s[0] for s in skies]).reshape(1, 1, planes, n, n)
    )
    inputs = {
        "residual": np.stack([s[1] for s in skies])
        .reshape(1, 1, planes, n, n)
        .astype(dtype),
        "psf": np.ascontiguousarray(psf, dtype),
        "mask": np.stack(stack).reshape(1, 1, planes, n, n).astype(dtype),
        "threshold_per_cycle": np.full((1, 1, planes), 1e-7),
        "max_iter_per_cycle_updated": np.array(
            [max_iter[p % len(max_iter)] for p in range(planes)], np.int32
        ).reshape(1, 1, planes),
    }
    inputs["model"] = np.zeros_like(inputs["residual"])
    for value in inputs.values():
        value.flags.writeable = False
    fused = 2.0 * max(_peak(s[1], m) for s, m in zip(skies, stack, strict=True))
    return inputs, fused


@pytest.mark.parametrize("broadcast", [False, True], ids=["np_img_psfs", "np_psf_1"])
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
def test_cubes(gpu, dtype, broadcast):
    """T6: cubes with a PSF per plane and with one broadcast PSF (the slots
    then share one PSF buffer); at 2 and 6 threads several planes hold a
    slot at once, but no more than n_planes_at_once."""
    inputs, fused = _point_cube(dtype=dtype, broadcast=broadcast)
    options = KERNEL_CUBE | {"asp_fused_threshold": fused}
    _, runs = _check_gpu(gpu, inputs, entry="clean_cube", **options)
    assert [r["slots"] for r in runs] == [1, 2, 3]
    options["n_planes_at_once"] = 2
    _, two = _check_gpu(gpu, inputs, threads=(6,), entry="clean_cube", **options)
    assert [r["slots"] for r in two] == [2]
    assert all(r["device_planes"] == 3 for r in (*runs, *two))


def test_two_planes_with_slots_at_once(gpu):
    """T6: production's options on a two-plane cube with one PSF plane."""
    inputs, fused = _point_cube(planes=2, broadcast=True, max_iter=(200,))
    _, runs = _check_gpu(
        gpu,
        inputs,
        threads=(2,),
        entry="clean_cube",
        **(PRODUCTION_CUBE | {"asp_fused_threshold": fused}),
    )
    assert runs[0]["slots"] == 2 and runs[0]["device_planes"] == 2


@pytest.mark.parametrize("broadcast", [False, True], ids=["np_img_psfs", "np_psf_1"])
def test_a_caller_knows_the_slots_before_the_call(gpu, device, monkeypatch, broadcast):
    """T6: ``n_slots`` gives the slots of a call, for the limits of the device memory
    that hold three, two and one of them. It gives 0 where a slot does not hold every
    placed pass (the call then runs one on the host), for planes under the floor, for
    empty masks, and while another call holds the device."""
    n, planes = 128, 3
    inputs, fused = _point_cube(n, planes, broadcast, masks=["edge_box"], max_iter=[20])
    options = KERNEL_CUBE | {"asp_fused_threshold": fused}
    written = {k: inputs[k].copy() for k in ("residual", "model")}
    threads = {"processing_function_threads": planes}
    call = gpu_asp._bind("clean_cube", (), inputs | written | options | threads)
    boxes = gpu_asp._boxes(call)
    placed = gpu_asp._placed(call, gpu_asp._placement("auto"), boxes)
    assert gpu_asp.prepare(device, np.float64) is not None
    sizes = gpu_asp._sizes(call, boxes, placed, gpu_asp.stage2_kernels(device))
    slot = sum(sizes.values())
    next_slot = slot - sizes["psf"] if broadcast else slot  # one PSF buffer for all

    def told(limit=None, floor=0, mask_box=boxes[0][::2]):
        return gpu_asp.n_slots(
            np.float64,
            (planes, n, n),
            mask_box=mask_box,
            one_psf=broadcast,
            gpu_min_size=floor,
            gpu_memory_limit=limit,
        )

    run, layouts = gpu_asp._run, []
    monkeypatch.setattr(gpu_asp, "_run", lambda *a: (layouts.append(a[2]), run(*a))[1])
    used = device.pool.used_bytes()  # the module's table fixture
    for slots, memory in {
        3: slot + 2 * next_slot,
        2: slot + 2 * next_slot - 1,
        1: slot + next_slot - 1,
        0: slot - 1,
    }.items():
        assert told(used + memory) == slots
        function = gpu_asp.bind(
            "clean_cube", gpu_min_size=0, gpu_memory_limit=used + memory
        )
        fast_suite._call(function, inputs, planes, options)
        layout = layouts.pop()
        assert (layout.slots, layout.passes) == (slots, placed) or slots == 0, layout
        assert (layout.passes == placed) == (slots > 0), layout
        assert gpu.pop()["device_planes"] == planes
    assert told() == planes
    assert told(floor=n * n + 1) == told(mask_box=(0, 0)) == 0
    with device.lock:  # another call holds the device
        assert told() == 0


def test_planes_with_and_without_slots(gpu, monkeypatch):
    """T6: one slot for three planes and more threads (they are cleaned one after
    the other, each in the slot, so that none needs the host's arrays), and planes
    the device never takes in the same cube: one without a budget, one whose mask
    is below the search threshold, one declined (a PSF that is not finite,
    which the reference cleans)."""
    real = gpu_asp._layouts
    monkeypatch.setattr(
        gpu_asp,
        "_layouts",
        lambda *a: (x._replace(slots=1, shared_psf=False) for x in real(*a)),
    )
    inputs, fused = _point_cube(planes=3)
    options = KERNEL_CUBE | {"asp_fused_threshold": fused}
    _, runs = _check_gpu(gpu, inputs, threads=(3, 6), entry="clean_cube", **options)
    assert all(r["slots"] == 1 for r in runs)
    assert all(r["device_planes"] == r["snapshots"] == 3 for r in runs), runs
    monkeypatch.setattr(gpu_asp, "_layouts", real)
    inputs, fused = _point_cube(planes=6, max_iter=(150, 0, 120, 100, 90, 80))
    edited = dict(inputs)
    for name in ("mask", "psf"):
        edited[name] = inputs[name].copy()
    edited["mask"][0, 0, 4] = 0.5  # no search region
    edited["psf"][0, 0, 5, 64, 64] = np.nan  # declined
    for value in edited.values():
        value.flags.writeable = False
    options = KERNEL_CUBE | {"asp_fused_threshold": fused}
    _, runs = _check_gpu(gpu, edited, threads=(1, 6), entry="clean_cube", **options)
    assert all(r["device_planes"] == 3 for r in runs)  # planes 0, 2 and 3


@pytest.mark.parametrize("entry", ENTRIES)
def test_misaligned_arrays_on_the_device(gpu, entry):
    """T6: every array at an address that is not a multiple of its item size
    (Dask): the binding's aligned copies go to the device and come back."""
    if entry == "clean":
        inputs, fused = _scene(128, "disk", 150)
    else:
        inputs, fused = _point_cube()
    options = (KERNEL if entry == "clean" else KERNEL_CUBE) | {
        "asp_fused_threshold": fused
    }
    expected = fast_suite._call(fast_suite.REFERENCE[entry], inputs, 2, options)
    shifted = {
        k: fast_suite._misaligned(v) if isinstance(v, np.ndarray) else v
        for k, v in inputs.items()
    }
    gpu.clear()
    result = GPU[entry](**shifted, processing_function_threads=6, **options)
    fast_suite._assert_same(
        (shifted["residual"], shifted["model"], result), expected, entry
    )
    assert gpu[-1]["path"] == "gpu" and gpu[-1]["device_iterations"] > 0


# ---------------------------------------------------------------- stage 2: the passes at each place
#: The places of stage 2's passes (bind's _place) and the passes each puts on
#: the device; "auto" (the placement table, PLACEMENT) puts those of
#: :func:`_table_passes`, which depend on the call's grids (None here).
PLACES = {
    "auto": None,
    "host": set(),
    "psf": {"psf"},
    "masks": {"masks"},
    "noise": {"noise"},
    "search": {"search"},
    "scale_update": {"scale_update"},
    "residual_phase": {"residual_phase"},
    "padded_convolve": {"padded_convolve"},
    "objective": {"objective"},
    "all": set(gpu_asp.PASSES),
}


def _fast_scene(name, base, dtype=np.float64):
    """A scene of the fast suite (its builder, mask and budget) with a base's
    options."""
    inputs = fast_suite._scene(name)
    if dtype is np.float32:
        inputs = fast_suite._float32(inputs)
    return inputs, fast_suite.BASES[base] | {"record_components": True}


def _t6_scene(n, mask, base, long_runs, dtype, max_iter):
    inputs, fused = _scene(n, mask, max_iter, seed=n % 3, dtype=dtype)
    options = (KERNEL if base == "kernel" else PRODUCTION) | (
        {"asp_fused_threshold": fused}
        if long_runs == "fused"
        else {"asp_no_change_tolerance": 0.5}
    )
    return inputs, options


def _without_significance(scene):
    inputs, options = scene
    return inputs, options | {"asp_scale_significance": False}


def _lazy_scene(n, base):
    inputs, _ = _scene(n, "edge_box", 150, seed=1)
    options = (KERNEL if base == "kernel" else PRODUCTION) | {
        "asp_no_change_tolerance": 0.5
    }
    return inputs, options


#: The passes of each kind of scene (measured: dev probes scene_passes.py and
#: cube_passes.py at "all"): every plane runs the setup passes, searches of
#: every scale and the fits' objective; the residual components estimate the
#: noise, run the residual-shaped phase's box convolutions and its write-back;
#: a call with a scale component updates on the padded grid.
SETUP = frozenset({"psf", "masks", "search", "objective"})
SCALE = SETUP | {"scale_update"}
#: The residual components (production's and coral's): the noise, the box
#: convolutions of the residual-shaped phase and its write-back.
RESIDUAL = frozenset({"noise", "residual_phase", "padded_convolve"})
#: name -> (the call's inputs and options, its thread counts, whether its
#: planes run device steps, the passes its planes run): L5's T6 scenes (point
#: skies with long Hogbom runs) and the fast suite's (two boxes, a taper, holes
#: in a tight mask), 128^2 to 384^2, the kernel's options and production's,
#: both dtypes.
PLACE_SCENES = {
    "t6_128_edge_box_kernel": (
        lambda: _t6_scene(128, "edge_box", "kernel", "fused", np.float64, 200),
        (1, 2, 6),
        True,
        SCALE,
    ),
    "t6_256_disk_production_f32": (
        lambda: _t6_scene(256, "disk", "production", "fused", np.float32, 120),
        (1, 6),
        True,
        SCALE | RESIDUAL,
    ),
    # the residual components without the significance (L6b review r1 H4 (b)): after the write-back on the device
    # nothing re-estimates the noise, so the search finds the residual on the device with no measure taken since
    # (deviceSearch's device-held fallback: the residual comes back for the host's scale-0 search)
    "t6_160_none_residual_no_significance": (
        lambda: _without_significance(
            _t6_scene(160, "none", "production", "no_change", np.float64, 120)
        ),
        (1, 6),
        True,
        SCALE | RESIDUAL,
    ),
    "t6_384_disk_kernel": (
        lambda: _t6_scene(384, "disk", "kernel", "fused", np.float64, 200),
        (2,),
        True,
        SCALE,
    ),
    "t6_160_none_production_no_change": (
        lambda: _t6_scene(160, "none", "production", "no_change", np.float64, 120),
        (1, 6),
        True,
        SCALE | RESIDUAL,
    ),
    "fast_two_boxes_coral": (
        lambda: _fast_scene("two_boxes", "coral"),
        (1, 6),
        False,
        SETUP | RESIDUAL,
    ),
    "fast_taper_coral": (
        lambda: _fast_scene("taper", "coral"),
        (2,),
        False,
        SCALE | RESIDUAL,
    ),
    "fast_holes_kernel_f32": (
        lambda: _fast_scene("holes", "kernel", np.float32),
        (1, 6),
        False,
        SCALE,
    ),
    # a search on the device after a Hogbom run (the residual stays there), then the no-change switch's runlong
    # test: the bounding-box sum is made from the device's rows (dev probe lazy_scan.py)
    "lazy_128_edge_box_kernel": (
        lambda: _t6_scene(128, "edge_box", "kernel", "no_change", np.float64, 150),
        (1, 6),
        True,
        SCALE,
    ),
    "lazy_192_edge_box_production": (
        lambda: _lazy_scene(192, "production"),
        (1, 2),
        True,
        SCALE | RESIDUAL,
    ),
}
#: The scenes whose call at "all" makes a bounding-box sum exact from the
#: device's rows (lazy_sums > 0).
LAZY_SCENES = ("lazy_128_edge_box_kernel", "lazy_192_edge_box_production")


def _table_passes(entry, inputs, options):
    """The passes that the placement table (``_place="auto"``, PLACEMENT) puts
    on the device for a call of ``entry`` on ``inputs`` with ``options``: those
    of the table whose grid, for the call's planes, the engine supports and
    reaches the table's least pixel count (the module's own rule, ``_placed``),
    as a set."""
    # the arrays the call writes, writeable copies (as _check_gpu's calls pass them)
    written = {k: inputs[k].copy() for k in ("residual", "model")}
    call = gpu_asp._bind(entry, (), inputs | written | options)
    assert call is not None and call.route is None, call
    boxes = gpu_asp._boxes(call)
    placement = gpu_asp._placement("auto")
    return set(gpu_asp._placed(call, placement, boxes)) if boxes else set()


#: The pass whose grid changes within a call (each evaluation's): the table may
#: place it for a call whose evaluations all stay under its least pixel count.
PER_EVALUATION = frozenset({"objective"})


def _assert_passes(runs, place, exercises=frozenset(gpu_asp.PASSES), table=None):
    """Each call's trace: the passes the place puts on the device that the
    call's planes run (``exercises``: a call without the residual components or
    the significance has no noise, one without a scale component no scale
    update) ran there, and only they (at "auto" those of the placement table,
    ``table``: :func:`_table_passes`, but for an objective whose evaluations
    stay under the table's size); its path is "gpu" when a pass or a step
    ran; bounding-box sums are made exact from the device's rows only where a
    device search keeps the residual there (after device steps or a device
    scale update)."""
    if place == "auto":
        assert table is not None, "auto needs the table's passes"
        want = set(table) & set(exercises)
    else:
        want = PLACES[place] & set(exercises)
    for r in runs:
        passes = r["device_passes"]
        if place == "auto":
            assert set(passes) <= want and want - set(passes) <= PER_EVALUATION, (
                place,
                want,
                r,
            )
        else:
            assert set(passes) == want, (place, r)
        assert all(count > 0 for count in passes.values()), r
        ran = bool(passes) or r["device_iterations"] > 0
        assert r["path"] == ("gpu" if ran else "routed"), r
        assert r["upload_bytes"] >= 0 and r["download_bytes"] >= 0
        assert r["pass_s"] >= 0.0 and (r["pass_s"] > 0.0) == bool(passes)
        assert r["lazy_sums"] == 0 or "search" in passes, r
        # no replay (L6b review r1 H1): a residency bug (Uncertain), a pass that did not run where it was
        # placed (DeviceFailure) or a value that is not finite would replay bitwise, unseen by the digests
        assert r["replays"] == 0 and set(r["replay_reasons"].values()) == {0}, r


@pytest.mark.parametrize("place", list(PLACES))
@pytest.mark.parametrize("scene", list(PLACE_SCENES))
def test_whole_calls_at_each_place(gpu, scene, place):
    """T16-T17 (steps 1-4): asp=gpu's whole call at each place of the
    stage-2 passes gives the reference's and asp=fast's bytes (the digests of
    the residual, the model and every value of the result), at 1 to 6
    threads; the passes placed that the scene runs ran on the device
    (device_passes > 0), and only they; none at "host" ({}); at "auto" those
    the placement table puts there for the scene's grids (T17)."""
    build, threads, device_run, exercises = PLACE_SCENES[scene]
    inputs, options = build()
    _, runs = _check_gpu(
        gpu, inputs, threads=threads, device_run=device_run, place=place, **options
    )
    _assert_passes(runs, place, exercises, _table_passes("clean", inputs, options))


@pytest.mark.parametrize("scene", LAZY_SCENES)
def test_lazy_sums_in_whole_calls(gpu, scene):
    """DESIGN §6.2's lazy exact sum in a whole call: with every pass on the
    device, a search keeps the residual on the device after a Hogbom run, and
    the next switch's runlong test reads the bounding-box sum, made exact from
    the device's rows; the call gives the reference's and asp=fast's bytes at
    every thread count. At "host" the stage-1 residual comes back for that
    search instead, and no sum is made from the device's rows."""
    build, threads, _, _ = PLACE_SCENES[scene]
    inputs, options = build()
    for place, lazy in (("all", True), ("host", False)):
        _, runs = _check_gpu(gpu, inputs, threads=threads, place=place, **options)
        for r in runs:
            assert (r["lazy_sums"] > 0) == lazy, (place, r)


def test_a_runs_first_point_update_is_a_device_step_with_a_pass_placed(gpu):
    """L6b review r1 R6: with a pass placed (the search, which leaves a valid
    copy of the residual on the device), a Hogbom run's first point update
    (that of the switch's iteration, when the Asp search's optimum there is
    scale 0: here one run, measured) is a device step too when that copy is
    valid: more device iterations than with no pass placed, at most one more
    per run; with no pass placed ("host" and the placement table, "auto":
    stage 1's rule) the runs, iterations and bytes moved are the same. Every
    call has the reference's bytes."""
    build, _, _, _ = PLACE_SCENES["lazy_128_edge_box_kernel"]
    inputs, options = build()
    counts = {}
    for place in ("auto", "host", "search"):
        _, (r,) = _check_gpu(gpu, inputs, threads=(1,), place=place, **options)
        counts[place] = tuple(
            r[k]
            for k in (
                "device_runs",
                "device_iterations",
                "upload_bytes",
                "download_bytes",
            )
        )
    assert counts["auto"] == counts["host"], counts
    runs, iterations = counts["search"][:2]
    assert counts["host"][1] < iterations <= counts["host"][1] + runs, counts


@pytest.mark.parametrize("place", list(PLACES))
@pytest.mark.parametrize("broadcast", [False, True], ids=["np_img_psfs", "np_psf_1"])
def test_cubes_at_each_place(gpu, broadcast, place):
    """The cubes of T6 (a PSF per plane, one broadcast PSF) at each place:
    every plane's passes on its slot, the reference's bytes."""
    inputs, fused = _point_cube(broadcast=broadcast)
    options = KERNEL_CUBE | {"asp_fused_threshold": fused}
    _, runs = _check_gpu(
        gpu, inputs, threads=(1, 6), entry="clean_cube", place=place, **options
    )
    table = _table_passes("clean_cube", inputs, options)
    _assert_passes(runs, place, SCALE, table)  # measured: cube_passes.py
    for r in runs:
        setup = {p: c for p, c in r["device_passes"].items() if p in ("psf", "masks")}
        assert all(count == 3 for count in setup.values()), r  # once per plane


@pytest.mark.parametrize("place", list(PLACES))
def test_two_planes_with_slots_at_each_place(gpu, place):
    """T6's two planes holding slots at once, production's options, at each
    place: each plane runs its passes on its own slot."""
    inputs, fused = _point_cube(planes=2, broadcast=True, max_iter=(200,))
    options = PRODUCTION_CUBE | {"asp_fused_threshold": fused}
    _, runs = _check_gpu(
        gpu, inputs, threads=(2,), entry="clean_cube", place=place, **options
    )
    table = _table_passes("clean_cube", inputs, options)
    _assert_passes(runs, place, SCALE | RESIDUAL, table)  # measured: cube_passes.py
    assert runs[0]["slots"] == 2 and runs[0]["device_planes"] == 2
    setup = {p: c for p, c in runs[0]["device_passes"].items() if p in ("psf", "masks")}
    assert all(count == 2 for count in setup.values())


def test_a_plane_without_a_budget_runs_no_pass(gpu):
    """A plane that never writes (no budget) takes no slot, not even for a
    setup pass: a cube of planes with and without a budget at "all" runs the
    passes of the budgeted ones only."""
    inputs, fused = _point_cube(planes=3, max_iter=(150, 0, 90))
    _, runs = _check_gpu(
        gpu,
        inputs,
        threads=(1, 3),
        entry="clean_cube",
        place="all",
        **(KERNEL_CUBE | {"asp_fused_threshold": fused}),
    )
    for r in runs:
        passes = r["device_passes"]
        assert set(passes) == SCALE and (passes["psf"], passes["masks"]) == (2, 2), r


# ---------------------------------------------------------------- stage 2: L6b review r1's fixes in whole calls
@pytest.fixture
def raw_stats(monkeypatch):
    """The host module's counts of each asp=gpu call (_take_device_stats, with
    the counts that the trace leaves out), last call last."""
    taken, ext = [], gpu_asp.dev()
    real = ext._take_device_stats

    def take():
        stats = real()
        if stats is not None:
            taken.append(stats)
        return stats

    monkeypatch.setattr(ext, "_take_device_stats", take)
    return taken


def test_the_executor_keeps_each_planes_data_once_in_whole_calls(gpu, raw_stats):
    """L6b review r1 R4, R5, R7 in a whole call (the coral options: the noise at
    the setup and after the residual phase): the noise indices go up once per
    plane and slot, the searches take the spectra of the noise passes just
    before them, and the PSF and the box mask go up only for a device step (a
    measure for the box mask); the reference's bytes."""
    build, _, _, _ = PLACE_SCENES["fast_two_boxes_coral"]
    inputs, options = build()
    for place in ("noise", "all"):
        raw_stats.clear()
        _, (r,) = _check_gpu(
            gpu, inputs, threads=(1,), device_run=False, place=place, **options
        )
        s = raw_stats[-1]
        assert s["passes"]["noise"] == 2 and s["index_uploads"] == 1, s
        assert (
            (s["spectra_reused"] >= 2) if place == "all" else (s["spectra_reused"] == 0)
        ), s
        stepped = s["iterations"] > 0
        assert s["psf_uploads"] == int(stepped), s
        measured = (
            stepped or "scale_update" in s["passes"] or "padded_convolve" in s["passes"]
        )
        assert s["mask_uploads"] == int(measured), s


@pytest.mark.parametrize("place", ["noise", "all"])
def test_planes_on_one_slot_take_no_other_planes_cached_data(gpu, raw_stats, place):
    """L6b review r1 R4 and R7: three planes (each with its mask, so its own
    noise indices) cleaned one after the other on one slot (one worker),
    production's options: each plane uploads its own indices (no other
    plane's taken from the slot's cache), and a search takes only its own
    residual's spectrum; every plane has the reference's bytes."""
    # each mask has noise samples off it
    inputs, fused = _point_cube(planes=3, masks=("disk", "edge_box", "disk"))
    raw_stats.clear()
    _, (r,) = _check_gpu(
        gpu,
        inputs,
        threads=(1,),
        entry="clean_cube",
        place=place,
        **(PRODUCTION_CUBE | {"asp_fused_threshold": fused}),
    )
    s = raw_stats[-1]
    # each plane's noise: at the setup and after its phase
    assert r["slots"] == 1 and s["passes"]["noise"] == 6, s
    assert s["index_uploads"] == 3, s
    assert (
        (s["spectra_reused"] >= 3) if place == "all" else (s["spectra_reused"] == 0)
    ), s


# ---------------------------------------------------------------- T7: forced replays
#: The plane of T7 (no mask: a box of 256^2 pixels, so that radius_scale's
#: radius x 1e12 always straddles the divergence limit) with the divergence
#: test on, as production has it.
def _replay_case():
    inputs, fused = _scene(256, "none", 150, seed=1)
    options = KERNEL | {
        "asp_fused_threshold": fused,
        "max_iter_divergence": 1,
        "divergence_rms_factor": 1.3,
        "divergence_peak_factor": np.inf,
    }
    return inputs, options


@pytest.mark.parametrize("place", list(PLACES))
@pytest.mark.parametrize(
    "knob, value, reason",
    [
        ("radius_scale", 1e12, "uncertain"),
        ("nonfinite_at", 3, "nonfinite"),
        ("nonfinite_at", 40, "nonfinite"),
        ("fail_at", 1, "device_failure"),
        ("fail_at", 25, "device_failure"),
        ("poison", True, None),
    ],
)
def test_forced_replays_are_the_references(gpu, knob, value, reason, place):
    """T7, and T17 at every place of the stage-2 passes (``_place``): each
    test knob (``_force``) forces its fallback, and the plane's bits are still
    the reference's: radius_scale=1e12 (every device sum's radius x 1e12),
    nonfinite_at=k (the k-th device step reports a value that is not finite),
    fail_at=k (a device failure at the k-th step) replay the plane from its
    snapshot; poison (the host residual NaN while the device holds it) needs
    none, as no device site misses the residual, wherever the passes hold it.
    Only passes the place puts on the device ran there. With the scale update
    on the device, radius_scale may replay the plane at the measure after its
    first device scale update, before any point step. A failure at the first
    step leaves no device step done: the call is then "routed" (P5), with its
    replay, unless a device pass ran before it (path "gpu", D-L6b-2)."""
    inputs, options = _replay_case()
    placed = (
        _table_passes("clean", inputs, options) if place == "auto" else PLACES[place]
    )
    _, runs = _check_gpu(
        gpu,
        inputs,
        threads=(1, 6),
        device_run=False,
        force={knob: value},
        place=place,
        **options,
    )
    for r in runs:
        passes = r["device_passes"]
        assert set(passes) <= placed, (place, r)
        if (knob, value) == ("fail_at", 1):
            assert r["device_iterations"] == 0 and r["device_runs"] == 1, r
            if passes:
                assert r["path"] == "gpu" and "reason" not in r, r
            else:
                assert (r["path"], r["reason"]) == ("routed", "no_device_run"), r
        elif knob == "radius_scale" and "scale_update" in passes:
            # the measure after a device scale update gives a certified sum too (D-L6b-8): its radius x 1e12 may
            # replay the plane before its first point step
            assert r["path"] == "gpu", r
        else:
            assert r["path"] == "gpu" and r["device_iterations"] > 0, r
        reasons = r["replay_reasons"]
        if reason is None:
            assert r["replays"] == 0 and set(reasons.values()) == {0}
        else:
            assert r["replays"] == 1 and reasons[reason] == 1
            assert sum(reasons.values()) == 1


@pytest.mark.parametrize("place", list(PLACES))
def test_a_device_failure_keeps_the_later_planes_on_the_host(gpu, place):
    """T7, and T17 at every place: after a device failure in a cube's plane,
    that plane replays and the later planes of the call stay on the host (one
    worker: in order), their passes too (each setup pass once, for the first
    plane); a nonfinite_at=k replays each plane at its own k-th step, and
    every plane runs its placed passes."""
    inputs, fused = _point_cube(planes=3)
    options = KERNEL_CUBE | {"asp_fused_threshold": fused}
    placed = (
        _table_passes("clean_cube", inputs, options)
        if place == "auto"
        else PLACES[place]
    )
    _, (r,) = _check_gpu(
        gpu,
        inputs,
        threads=(1,),
        entry="clean_cube",
        device_run=False,
        force={"fail_at": 5},
        place=place,
        **options,
    )
    assert r["replays"] == 1 and r["replay_reasons"]["device_failure"] == 1
    assert r["device_planes"] == 1 and r["device_iterations"] == 4
    assert set(r["device_passes"]) <= placed, (place, r)
    setup = {p: c for p, c in r["device_passes"].items() if p in ("psf", "masks")}
    assert all(count == 1 for count in setup.values()), r
    _, runs = _check_gpu(
        gpu,
        inputs,
        threads=(1, 3),
        entry="clean_cube",
        device_run=False,
        force={"nonfinite_at": 7},
        place=place,
        **options,
    )
    for r in runs:
        assert r["replays"] == 3 and r["replay_reasons"]["nonfinite"] == 3
        assert r["device_planes"] == 3 and r["device_iterations"] == 21
        assert set(r["device_passes"]) <= placed, (place, r)
        setup = {p: c for p, c in r["device_passes"].items() if p in ("psf", "masks")}
        assert all(count == 3 for count in setup.values()), r


# ---------------------------------------------------------------- T11 and P5: the trace
def _switch_trace(tmp_path, entry, inputs, threads=2, floor=0, **options):
    """The trace line of one call through the kernel switch with asp=gpu and
    ``gpu_min_size=floor`` (None: the default)."""
    return _trace_of(
        tmp_path,
        entry,
        lambda function: fast_suite._call(function, inputs, threads, options),
        floor,
    )


def _trace_of(tmp_path, entry, call, floor=0):
    """``call(function)``'s outcome and the trace line of its call of
    ``function``, the entry that the kernel switch resolves for asp=gpu (with
    ``gpu_min_size=floor``, None: the default) with a trace."""
    trace = tmp_path / "trace"
    kernels = {"selection": "asp=gpu", "trace": str(trace)}
    if floor is not None:
        kernels["gpu_min_size"] = {"asp": floor}
    outcome = call(resolve(kernels, "asp", entry))
    (path,) = trace.iterdir()
    lines = path.read_text().splitlines()
    path.unlink()
    return outcome, json.loads(lines[-1])


GPU_FIELDS = {
    "init_s": float,
    "device_s": float,
    "versions": dict,
    "slots": int,
    "device_planes": int,
    "device_runs": int,
    "device_iterations": int,
    "snapshots": int,
    "replays": int,
    "replay_reasons": dict,
    "upload_s": float,
    "step_s": float,
    "download_s": float,
}


def test_the_trace_of_a_device_call(device, tmp_path):
    """T11: a call through the switch is traced with path "gpu" and the device
    fields; its outcome is the reference's."""
    inputs, fused = _point_cube(planes=2, broadcast=True)
    options = KERNEL_CUBE | {"asp_fused_threshold": fused}
    outcome, line = _switch_trace(tmp_path, "clean_cube", inputs, **options)
    expected = fast_suite._call(fast_suite.REFERENCE["clean_cube"], inputs, 2, options)
    fast_suite._assert_same(outcome, expected, "traced clean_cube")
    assert (line["kernel"], line["impl"], line["path"], line["error"]) == (
        "asp",
        "gpu",
        "gpu",
        None,
    )
    for name, kind in GPU_FIELDS.items():
        assert type(line[name]) is kind, name
    assert "reason" not in line
    assert set(line["versions"]) == {"driver", "runtime", "nvrtc"}
    assert line["slots"] == 2 and line["device_planes"] == 2
    # a slot each, taken with the snapshot at the plane's first write
    assert line["snapshots"] == 2
    assert line["device_runs"] >= 2 and line["device_iterations"] > 0
    assert line["replays"] == 0
    assert line["replay_reasons"] == {
        "uncertain": 0,
        "nonfinite": 0,
        "device_failure": 0,
    }
    assert (
        line["device_s"] >= line["upload_s"] + line["step_s"] + line["download_s"] > 0
    )
    assert line["init_s"] >= 0


def test_a_call_without_a_device_run_is_routed(device, tmp_path):
    """P5 (INTEGRATION): a call that had a table but never reached a Hogbom
    run's second point update (here a budget of one iteration, which switches
    to a run at once) is traced "routed", reason "no_device_run", with the
    device fields; so is a call with no plane the device could take (no
    budget). Its bits are the reference's."""
    inputs, fused = _scene(128, "disk", 1)
    options = KERNEL | {"asp_fused_threshold": fused}
    outcome, line = _switch_trace(tmp_path, "clean", inputs, **options)
    expected = fast_suite._call(fast_suite.REFERENCE["clean"], inputs, 2, options)
    fast_suite._assert_same(outcome, expected, "one iteration")
    assert (line["impl"], line["path"], line["reason"]) == (
        "gpu",
        "routed",
        "no_device_run",
    )
    assert (
        line["slots"] == 1
        and line["device_iterations"] == 0
        and line["device_runs"] == 0
    )
    for name, kind in GPU_FIELDS.items():
        assert type(line[name]) is kind, name
    inputs = inputs | {"max_iter_per_cycle_updated": 0}
    outcome, line = _switch_trace(tmp_path, "clean", inputs, **options)
    fast_suite._assert_same(
        outcome,
        fast_suite._call(fast_suite.REFERENCE["clean"], inputs, 2, options),
        "no budget",
    )
    assert (line["path"], line["reason"]) == ("routed", "no_device_run")
    assert "slots" not in line


class _Sub(np.ndarray):
    pass


def test_routed_calls_name_their_reason(device, tmp_path):
    """The routes of this step, each with the reference's outcome: an argument
    form production does not pass (an array subclass), planes under the floor
    (the default 128^2), the device lock held by another call (P6: a call does
    not wait for it), and a call that the fast module declines."""
    inputs, fused = _scene(96, "disk", 60)
    options = KERNEL | {"asp_fused_threshold": fused}
    expected = fast_suite._call(fast_suite.REFERENCE["clean"], inputs, 2, options)
    outcome, line = _switch_trace(tmp_path, "clean", inputs, floor=None, **options)
    fast_suite._assert_same(outcome, expected, "under the floor")
    assert (line["path"], line["reason"]) == ("routed", "min_pixels")
    sub = inputs | {"psf": inputs["psf"].view(_Sub)}
    outcome, line = _switch_trace(tmp_path, "clean", sub, **options)
    fast_suite._assert_same(outcome, expected, "a subclass")
    assert (line["path"], line["reason"]) == ("routed", "arguments")
    with device.lock:  # another call holds the device
        outcome, line = _switch_trace(tmp_path, "clean", inputs, **options)
    fast_suite._assert_same(outcome, expected, "device busy")
    assert (line["path"], line["reason"]) == ("routed", "device_busy")
    declined = fast_suite._edited("psf_nan_and_minus_inf", (64, 64))
    outcome, line = _switch_trace(tmp_path, "clean", declined, **KERNEL)
    fast_suite._assert_same(
        outcome,
        fast_suite._call(fast_suite.REFERENCE["clean"], declined, 2, KERNEL),
        "declined",
    )
    assert (line["impl"], line["path"]) == ("gpu", "declined")


# ---------------------------------------------------------------- the binding and the slots
def _signature(function):
    """``(name, default)`` of each parameter in a pybind11 entry's docstring
    signature (the default as the docstring prints it, None when required)."""
    head = function.__doc__.split("\n", 1)[0]
    inner = head[head.index("(") + 1 : head.rindex(") ->")]
    parameters = []
    for part in re.split(r", (?=\w+: )", inner):
        name, _, rest = part.partition(": ")
        default = rest.partition(" = ")[2] or None
        parameters.append((name, default))
    return parameters


def _printed(default):
    if default == ():
        return "array([], dtype=float64)"
    return repr(default)


@pytest.mark.parametrize("entry", ENTRIES)
def test_the_bound_parameters_are_the_bindings(entry):
    """asp=gpu binds the arguments by the binding's own parameters, in order,
    with its defaults."""
    expected = [
        (name, None if (kind, default) == ("array", None) else _printed(default))
        for name, (kind, default) in gpu_asp._PARAMETERS[entry].items()
    ]
    assert _signature(DEV[entry]) == expected
    assert _signature(fast_suite.REFERENCE[entry]) == expected


class _FakeDevice:
    """``available(limit)`` and ``reclaim()`` of a device with ``free`` bytes."""

    def __init__(self, free, after_reclaim=None):
        self.free, self.after, self.reclaimed = free, after_reclaim, 0

    def available(self, limit=None):
        return self.free, 0

    def reclaim(self):
        self.reclaimed += 1
        if self.after is not None:
            self.free = self.after
        return False


def test_the_slots_are_d1_and_cut_to_the_memory():
    """W = min(the planes cleaned at once: at most the threads and
    n_planes_at_once; the planes that may use the device) slots of D1 (DESIGN
    §10), with one PSF buffer for a cube with one PSF
    plane; cut to what the memory holds, after a reclaim when it does not
    hold them all; None when none fits."""
    n = 64
    inputs, _ = _point_cube(n=n, planes=4, broadcast=True, max_iter=(10, 0, 10, 10))
    inputs = inputs | {k: inputs[k].copy() for k in ("residual", "model")}  # writeable
    call = gpu_asp._bind("clean_cube", (), inputs | {"processing_function_threads": 6})
    boxes = gpu_asp._boxes(call)
    assert call.workers == 4 and call.one_psf

    def box(mask):  # (rows, pixels, columns) of the bounding box of mask > 0.99
        rows, columns = np.nonzero(mask > 0.99)
        height = rows.max() - rows.min() + 1
        width = columns.max() - columns.min() + 1
        return int(height), int(height * width), int(width)

    masks = inputs["mask"][0, 0]
    assert boxes == [
        box(masks[0]),
        box(masks[2]),
        box(masks[3]),
    ]  # plane 1 has no budget
    rows, pixels = max(b[0] for b in boxes), max(b[1] for b in boxes)
    d1 = 8 * n * n + 8 * n * n + pixels + 48 * rows + 64
    layout = gpu_asp._layout(_FakeDevice(1 << 30), call, boxes)
    assert (layout.slots, layout.shared_psf) == (3, True)
    assert sum(layout.sizes.values()) == d1
    fits_two = 2 * d1 - 8 * n * n
    fake = _FakeDevice(fits_two + 100)
    assert gpu_asp._layout(fake, call, boxes)[:1] == (2,) and fake.reclaimed == 1
    fake = _FakeDevice(10, after_reclaim=3 * d1)
    assert gpu_asp._layout(fake, call, boxes).slots == 3
    assert gpu_asp._layout(_FakeDevice(d1 - 1), call, boxes) is None
    single = gpu_asp._layout(_FakeDevice(d1), call, boxes)
    assert (single.slots, single.shared_psf) == (1, False)
    cube = _point_cube(n=n)[0]
    cube = cube | {k: cube[k].copy() for k in ("residual", "model")}
    per_plane = gpu_asp._bind("clean_cube", (), cube)
    assert not per_plane.one_psf and per_plane.workers == 1
    counts = {"processing_function_threads": 6, "n_planes_at_once": 2}
    call = gpu_asp._bind("clean_cube", (), inputs | counts)
    assert call.workers == 2
    assert gpu_asp._layout(_FakeDevice(1 << 30), call, boxes).slots == 2
    assert gpu_asp._bind("clean_cube", (), inputs | {"n_planes_at_once": 0}) is None
    assert (
        gpu_asp._bind("clean_cube", (), _point_cube(n=n)[0]) is None
    )  # read-only residual


def test_d2_drops_the_passes_of_the_largest_arenas_before_d1():
    """L6b review r1 R8, from the sizes alone (no device memory: a stand-in device
    with 6 GiB free): at 6000^2 float32 with every pass placed, a slot needs
    the review's 7,316,364,608 bytes (6,977 MiB; the residual phase's arena
    5,263,788,544 the largest) and the noise indices' 12,800,000 (R4), above 6
    GiB; without the residual phase it needs the review's 5,064,696,896 (4,830
    MiB; the objective's arena 3,012,120,832 the largest then) and the indices':
    the call keeps the other seven passes on the device. The sets drop the
    passes by their own arena, D1 last."""
    call = types.SimpleNamespace(
        dtype=np.dtype(np.float32), shape=(1, 6000, 6000), workers=1, one_psf=False
    )
    boxes = [(6000, 6000 * 6000, 6000)]
    blocks = {"pocketfft_row_r2c<false>": 410, "pocketfft_row_c2r<false>": 328}
    stage2 = gpu_asp.Stage2({}, blocks, 101376)
    passes = gpu_asp.PASSES
    indices = 8 * 4 * 400000  # 4 scales of ceil(36e6 / 90) samples
    full = gpu_asp._sizes(call, boxes, passes, stage2)
    assert full["noise_idx"] == indices and full["arena"] == 5263788544
    assert sum(full.values()) - indices == 7316364608 > (6 << 30) - indices
    sets = list(gpu_asp._pass_sets(call, boxes, passes, stage2))
    assert sets[0] == passes and sets[-1] == () and len(sets) == len(passes) + 1
    dropped = [
        next(p for p in a if p not in b) for a, b in zip(sets, sets[1:], strict=False)
    ]
    assert dropped[:3] == ["residual_phase", "objective", "padded_convolve"], dropped
    assert dropped[-1] == "masks"
    layout = gpu_asp._layout(_FakeDevice(6 << 30), call, boxes, passes, stage2)
    assert layout.passes == tuple(p for p in passes if p != "residual_phase")
    assert layout.slots == 1 and layout.sizes["arena"] == 3012120832
    assert sum(layout.sizes.values()) - indices == 5064696896


# ---------------------------------------------------------------- T8: routes, declines, errors
#: The options that route a call before the device (DESIGN §9), by reason.
ROUTES = {
    "history": {"record_iteration_history": True},
    "stop_after_hogbom": {"asp_stop_after_hogbom_run": True},
    "fused_threshold": {"asp_fused_threshold": -1.0},
}


@pytest.mark.parametrize("reason", list(ROUTES))
@pytest.mark.parametrize("entry", ENTRIES)
def test_options_that_route_the_call(gpu, entry, reason):
    """T8: the iteration history and the stop after a Hogbom run (they read
    exact sums at every iteration or at the end of each run) and a negative
    fused threshold (no Hogbom runs) route the call before the device, with
    the reference's outcome."""
    if entry == "clean":
        inputs, fused = _scene(128, "disk", 80)
        base = KERNEL
    else:
        inputs, fused = _point_cube(planes=2, broadcast=True, max_iter=(80,))
        base = KERNEL_CUBE
    options = base | {"asp_fused_threshold": fused} | ROUTES[reason]
    _, runs = _check_gpu(
        gpu, inputs, threads=(1, 6), entry=entry, device_run=False, **options
    )
    assert runs == [{"path": "routed", "reason": reason}] * 2


def _aliased(function, inputs, threads, options):
    """``function`` with one array as the residual and the model."""
    array = inputs["residual"].copy()
    arguments = inputs | {"residual": array, "model": array}
    result = function(**arguments, processing_function_threads=threads, **options)
    return np.array(array), np.array(array), result


def test_argument_forms_production_does_not_pass_are_routed(gpu):
    """T8: an array subclass and the model being the residual (arrays that
    share memory) run on asp=fast, routed ``"arguments"``, with the
    reference's outcome; NumPy scalars, which production passes, do not."""
    inputs, fused = _scene(128, "disk", 60)
    options = KERNEL | {"asp_fused_threshold": fused}
    sub = inputs | {"mask": inputs["mask"].view(_Sub)}
    _, runs = _check_gpu(gpu, sub, threads=(2,), device_run=False, **options)
    assert runs == [{"path": "routed", "reason": "arguments"}]
    expected = _aliased(fast_suite.REFERENCE["clean"], inputs, 4, options)
    gpu.clear()
    fast_suite._assert_same(
        _aliased(GPU["clean"], inputs, 2, options), expected, "model is residual"
    )
    assert gpu == [{"path": "routed", "reason": "arguments"}]
    numpy = inputs | {
        "threshold_per_cycle": np.float32(inputs["threshold_per_cycle"]),
        "max_iter_per_cycle_updated": np.int64(60),
    }
    _check_gpu(gpu, numpy, threads=(2,), **options | {"gain": np.float64(0.3)})


def test_the_floor_counts_the_plane_pixels(gpu):
    """T8: a plane of exactly ``gpu_min_size`` pixels may use the device; one
    pixel fewer is routed ``"min_pixels"``."""
    inputs, fused = _scene(128, "disk", 60)
    options = KERNEL | {"asp_fused_threshold": fused}
    _check_gpu(gpu, inputs, threads=(2,), floor=128 * 128, **options)
    _, runs = _check_gpu(
        gpu, inputs, threads=(2,), device_run=False, floor=128 * 128 + 1, **options
    )
    assert runs == [{"path": "routed", "reason": "min_pixels"}]


@pytest.mark.parametrize("name", ["psf_nan_and_minus_inf", "residual_nan_searched"])
def test_declined_calls_are_traced_declined(device, tmp_path, name):
    """T8: a PSF or a searched residual with values that are not finite is
    declined by the binding shared with asp=fast: the reference runs it, at
    the call's thread count, and the trace says ``"declined"``."""
    inputs = fast_suite._edited(name, (64, 64))
    for threads in (1, 3):
        outcome, line = _switch_trace(
            tmp_path, "clean", inputs, threads=threads, **KERNEL
        )
        expected = fast_suite._call(
            fast_suite.REFERENCE["clean"], inputs, threads, KERNEL
        )
        fast_suite._assert_same(outcome, expected, f"{name} at {threads}")
        assert (line["impl"], line["path"], line["error"]) == ("gpu", "declined", None)


def test_an_entangled_model_is_declined(device, tmp_path):
    """T8: a model one row into the residual's buffer (it shares memory with
    the residual without being it): routed, then declined by the shared
    binding, so the reference runs it (it updates the two in one order)."""
    inputs = fast_suite._scene("holes")

    def run(function, threads=4):
        n = inputs["residual"].shape[1]
        buffer = np.zeros(inputs["residual"].size + n)
        residual = buffer[: inputs["residual"].size].reshape(inputs["residual"].shape)
        residual[...] = inputs["residual"]
        model = buffer[n:].reshape(residual.shape)
        arguments = inputs | {"residual": residual, "model": model}
        result = function(**arguments, processing_function_threads=threads, **KERNEL)
        return np.array(residual), np.array(model), result

    expected = run(fast_suite.REFERENCE["clean"], 1)
    outcome, line = _trace_of(tmp_path, "clean", run)
    fast_suite._assert_same(outcome, expected, "entangled model")
    assert (line["impl"], line["path"]) == ("gpu", "declined")


def _raised(function, arguments, threads):
    """The type and message of the exception ``function`` raises on
    ``arguments``, and whether it left the residual and the model as they
    were."""
    before = {
        k: np.array(v, copy=True)
        for k, v in arguments.items()
        if k in ("residual", "model") and isinstance(v, np.ndarray)
    }
    with pytest.raises(Exception) as raised:
        function(**arguments, processing_function_threads=threads)
    unchanged = all(
        np.asarray(arguments[k]).tobytes() == v.tobytes() for k, v in before.items()
    )
    return raised.type, str(raised.value), unchanged


def _arguments(inputs, change, layout):
    """Fresh arguments: ``inputs`` with ``change`` (None removes one) and the
    array ``layout[0]`` laid out as ``layout[1]`` (``fast_suite._relaid``)."""
    arguments = fast_suite._broken(inputs, **change)
    for k in ("residual", "model"):
        if isinstance(arguments.get(k), np.ndarray):
            arguments[k] = arguments[k].copy()
    if layout is not None:
        name, how = layout
        arguments[name] = fast_suite._relaid(arguments[name], how)
    return arguments


#: Calls the reference refuses (entry, change, layout): dtypes, shapes, missing
#: arrays, layouts, scalars of another type, an unknown keyword and refused
#: controls. Those the binding refuses after asp=gpu took them (the controls)
#: raise on the device path, before anything is written.
ERRORS = {
    "residual_int64": ("clean", {"residual": np.zeros((64, 64), np.int64)}, None),
    "psf_float32": ("clean", {"psf": np.zeros((64, 64), np.float32)}, None),
    "psf_shape": ("clean", {"psf": np.zeros((64, 32))}, None),
    "mask_shape": ("clean", {"mask": np.zeros((32, 64))}, None),
    "psf_missing": ("clean", {"psf": None}, None),
    "threshold_string": ("clean", {"threshold_per_cycle": "1e-3"}, None),
    "gain_list": ("clean", {"gain": [0.3]}, None),
    "unknown_keyword": ("clean", {"no_such_option": 1}, None),
    "residual_fortran": ("clean", {}, ("residual", "fortran")),
    "model_read_only": ("clean", {}, ("model", "read_only")),
    "psf_strided": ("clean", {}, ("psf", "strided")),
    "mask_fortran": ("clean", {}, ("mask", "fortran")),
    "psf_width_0": ("clean", {"asp_psf_width": 0.0}, None),
    "largest_scale_-2": ("clean", {"asp_largest_scale": -2}, None),
    "stop_point_mode_0": ("clean", {"asp_stop_point_mode": 0}, None),
    "normalization_3": ("clean", {"asp_scale_normalization_method": 3}, None),
    "coverage_1.5": ("clean", {"asp_min_mask_coverage": 1.5}, None),
    "cube_psf_planes": ("clean_cube", {"psf": np.zeros((1, 1, 3, 64, 64))}, None),
    "cube_threshold_shape": (
        "clean_cube",
        {"threshold_per_cycle": np.zeros((1, 1, 1))},
        None,
    ),
    "cube_max_iter_int64": (
        "clean_cube",
        {"max_iter_per_cycle_updated": np.zeros((1, 1, 2), np.int64)},
        None,
    ),
    "cube_max_iter_missing": ("clean_cube", {"max_iter_per_cycle_updated": None}, None),
    "cube_psf_width_nan": ("clean_cube", {"asp_psf_width": np.nan}, None),
    "cube_residual_fortran": ("clean_cube", {}, ("residual", "fortran")),
}


@pytest.mark.parametrize("name", list(ERRORS))
def test_gpu_errors_are_the_references(gpu, name):
    """T8: the reference's exception, type and message, and nothing written."""
    entry, change, layout = ERRORS[name]
    if entry == "clean":
        inputs, _ = _scene(64, "disk", 20)
    else:
        inputs, _ = _point_cube(n=64, planes=2, broadcast=False, max_iter=(20,))
    expected = _raised(
        fast_suite.REFERENCE[entry], _arguments(inputs, change, layout), 4
    )
    got = _raised(GPU[entry], _arguments(inputs, change, layout), 4)
    assert got[:2] == expected[:2]
    assert got[2] is True and expected[2] is True
    assert len(gpu) == 1 and gpu[0]["path"] == "routed", gpu


def test_a_device_failure_routes_the_later_calls(gpu, caplog):
    """T8 and DESIGN §3: a device failure (forced: fail_at=25) replays its
    plane and completes the call with the reference's bits; one warning names
    it, and the process's later calls are routed ``"device_failed"``."""
    inputs, options = _replay_case()
    expected = fast_suite._call(fast_suite.REFERENCE["clean"], inputs, 4, options)
    failing = _entry("clean", force={"fail_at": 25})
    with caplog.at_level(logging.WARNING, logger="astroviper.kernels"):
        outcomes = [fast_suite._call(failing, inputs, 2, options)]
        outcomes += [fast_suite._call(GPU["clean"], inputs, n, options) for n in (1, 6)]
    for k, outcome in enumerate(outcomes):
        fast_suite._assert_same(outcome, expected, f"call {k}")
    assert gpu[0]["path"] == "gpu" and gpu[0]["replay_reasons"]["device_failure"] == 1
    assert gpu[1:] == [{"path": "routed", "reason": "device_failed"}] * 2
    warnings = [
        r.getMessage() for r in caplog.records if "device failed" in r.getMessage()
    ]
    assert len(warnings) == 1 and "_force['fail_at']" in warnings[0], warnings


def test_no_slot_and_a_table_the_device_refuses(gpu, device, monkeypatch, caplog):
    """No slot fits (after a reclaim) or the pool refuses the table: routed
    ``"no_slot"``, with one warning in the process; a CUDA error at the
    table: the device failed (one warning), and later calls are routed."""
    inputs, fused = _scene(128, "disk", 60)
    options = KERNEL | {"asp_fused_threshold": fused}
    with caplog.at_level(logging.WARNING, logger="astroviper.kernels"):
        with monkeypatch.context() as patch:
            patch_device(patch, device, "available", lambda limit=None: (1000, 2000))
            _, runs = _check_gpu(
                gpu, inputs, threads=(1, 2), device_run=False, **options
            )

        def oom(*args, **kwargs):
            raise device.cp.cuda.memory.OutOfMemoryError(1 << 40, 0, 0)

        monkeypatch.setattr(gpu_asp, "Table", oom)
        _, more = _check_gpu(gpu, inputs, threads=(2,), device_run=False, **options)
        assert runs + more == [{"path": "routed", "reason": "no_slot"}] * 3
        no_slot = [r.getMessage() for r in caplog.records]
        no_slot = [m for m in no_slot if m.startswith("asp=gpu")]
        assert len(no_slot) == 1 and "does not fit" in no_slot[0], no_slot

        def cuda_error(*args, **kwargs):
            raise device.cp.cuda.runtime.CUDARuntimeError(700)

        monkeypatch.setattr(gpu_asp, "Table", cuda_error)
        expected = fast_suite._call(fast_suite.REFERENCE["clean"], inputs, 4, options)
        gpu.clear()
        for n in (2, 3):
            got = fast_suite._call(GPU["clean"], inputs, n, options)
            fast_suite._assert_same(got, expected, f"after a CUDA error, at {n}")
    assert gpu == [{"path": "routed", "reason": "device_failed"}] * 2
    failed = [
        r.getMessage() for r in caplog.records if "device failed" in r.getMessage()
    ]
    assert len(failed) == 1 and "CUDARuntimeError" in failed[0], failed


def test_a_table_that_fails_halfway_leaves_no_block_in_the_pool(
    gpu, device, monkeypatch
):
    """The pool refuses the second slot's first buffer (``"no_slot"``) or its
    stream raises a CUDA error (``"device_failed"``): the buffers the table
    had made are freed, not kept in CuPy's pool, and the call has the
    reference's bits. Stage 1's D1 slots (every stage-2 pass on the host: the
    placement table would place the objective's, whose D2 slots hold more
    buffers, and a refused D2 table tries D1 next)."""
    inputs, fused = _point_cube(planes=2)  # a PSF per plane: 5 buffers per slot
    function = _entry("clean_cube", place="host")
    options = KERNEL_CUBE | {"asp_fused_threshold": fused}
    expected = fast_suite._call(fast_suite.REFERENCE["clean_cube"], inputs, 2, options)
    cp, pool = device.cp, device.pool
    # the self-test (its own table) first
    assert gpu_asp.prepare(device, np.float64) is not None
    cases = {
        "no_slot": (cp, "empty", 6, lambda: cp.cuda.memory.OutOfMemoryError(1, 0, 0)),
        "device_failed": (
            cp.cuda,
            "Stream",
            2,
            lambda: cp.cuda.runtime.CUDARuntimeError(700),
        ),
    }
    for reason, (owner, name, at, error) in cases.items():
        real, made = getattr(owner, name), []

        def failing(*args, real=real, made=made, at=at, error=error, **kwargs):
            made.append(None)
            if len(made) == at:
                raise error()
            return real(*args, **kwargs)

        pool.free_all_blocks()
        held = pool.total_bytes()  # in use: the module's table fixture
        gpu.clear()
        gpu_asp._failure = None  # the gpu fixture restores it
        with monkeypatch.context() as patched:
            patched.setattr(owner, name, failing)
            got = fast_suite._call(function, inputs, 2, options)
        fast_suite._assert_same(got, expected, reason)
        assert gpu == [{"path": "routed", "reason": reason}], gpu
        assert len(made) == at and pool.total_bytes() == held, (reason, held)


def test_a_d2_table_that_fails_halfway_leaves_no_block_in_the_pool(
    gpu, device, monkeypatch
):
    """The same at the placement table (the default), whose slots are D2 (the
    objective's buffers placed on these 128^2 planes): the pool refuses the
    second slot's first buffer, and the call's next layout (L6b review r1
    R8/NC2: the pass set without the objective, D1) runs it on the device; or
    the second slot's stream raises a CUDA error (``"device_failed"``). The
    buffers each failing table had made are freed, not kept in CuPy's pool, and
    the call has the reference's bits."""
    inputs, fused = _point_cube(planes=2)  # a PSF per plane
    options = KERNEL_CUBE | {"asp_fused_threshold": fused}
    expected = fast_suite._call(fast_suite.REFERENCE["clean_cube"], inputs, 2, options)
    cp, pool = device.cp, device.pool
    assert gpu_asp.prepare(device, np.float64) is not None
    written = {k: inputs[k].copy() for k in ("residual", "model")}
    call = gpu_asp._bind("clean_cube", (), inputs | written | options)
    boxes = gpu_asp._boxes(call)
    placed = gpu_asp._placed(call, gpu_asp._placement("auto"), boxes)
    assert placed == ("objective",), placed
    sizes = gpu_asp._sizes(call, boxes, placed, gpu_asp.stage2_kernels(device))
    # a D2 slot's buffers: D1's five, then its stage-2 buffers of a size above 0
    per_slot = 5 + sum(int(sizes.get(name, 0)) > 0 for name in gpu_asp.STAGE2_BUFFERS)
    cases = {
        "no_slot": (
            cp,
            "empty",
            per_slot + 1,
            lambda: cp.cuda.memory.OutOfMemoryError(1, 0, 0),
        ),
        "device_failed": (
            cp.cuda,
            "Stream",
            2,
            lambda: cp.cuda.runtime.CUDARuntimeError(700),
        ),
    }
    for reason, (owner, name, at, error) in cases.items():
        real, made = getattr(owner, name), []

        def failing(*args, real=real, made=made, at=at, error=error, **kwargs):
            made.append(None)
            if len(made) == at:
                raise error()
            return real(*args, **kwargs)

        pool.free_all_blocks()
        held = pool.total_bytes()  # in use: the module's table fixture
        gpu.clear()
        gpu_asp._failure = None  # the gpu fixture restores it
        with monkeypatch.context() as patched:
            patched.setattr(owner, name, failing)
            got = fast_suite._call(GPU["clean_cube"], inputs, 2, options)
        fast_suite._assert_same(got, expected, reason)
        (r,) = gpu
        if reason == "no_slot":  # the next layout ran the call
            assert (r["path"], r["slots"], r["replays"]) == ("gpu", 2, 0), r
            assert "objective" not in r["device_passes"], r
            assert len(made) > at, (reason, len(made))
        else:
            assert r == {"path": "routed", "reason": reason}, r
            assert len(made) == at, (reason, len(made))
        assert pool.total_bytes() == held, (reason, held)


@pytest.mark.parametrize(
    "value, kind",
    [("1", TypeError), (True, TypeError), (1.0, TypeError), (-1, ValueError)],
    ids=["str", "bool", "float", "negative"],
)
def test_table_failures_must_be_a_count(value, kind):
    with pytest.raises(kind, match="_table_failures"):
        gpu_asp.bind("clean", _table_failures=value)
    assert gpu_asp.bind("clean", _table_failures=0) is gpu_asp.clean


def test_a_table_the_pool_cannot_hold_is_retried_with_the_next_layout(
    gpu, device, caplog
):
    """L6b review r1, not confirmed #2: a table that the layout's estimate
    admitted but CuPy's pool cannot hold (bind's _table_failures simulates
    it) is followed by the next layout: the pass set without the pass of the
    largest arena, ..., D1; only when every one fails is the call routed
    "no_slot", and the warning quotes the size of the last slot tried, D1's.
    Every call has the reference's bytes."""
    build, _, _, exercises = PLACE_SCENES["t6_128_edge_box_kernel"]
    inputs, options = build()
    writeable = inputs | {k: inputs[k].copy() for k in ("residual", "model")}
    call = gpu_asp._bind("clean", (), writeable | options)
    boxes = gpu_asp._boxes(call)
    sets = list(
        gpu_asp._pass_sets(call, boxes, gpu_asp.PASSES, gpu_asp.stage2_kernels(device))
    )
    expected = fast_suite._call(fast_suite.REFERENCE["clean"], inputs, 1, options)
    with caplog.at_level(logging.WARNING, logger="astroviper.kernels"):
        for failures in (1, len(sets) - 1, len(sets)):
            gpu.clear()
            entry = gpu_asp.bind(
                "clean", gpu_min_size=0, _place="all", _table_failures=failures
            )
            got = fast_suite._call(entry, inputs, 1, options)
            fast_suite._assert_same(got, expected, f"{failures} failed tables")
            (r,) = gpu
            if failures < len(sets):
                ran = exercises & set(sets[failures])
                assert r["path"] == "gpu" and set(r["device_passes"]) == ran, (
                    failures,
                    r,
                )
                assert r["replays"] == 0
            else:
                assert (r["path"], r["reason"]) == ("routed", "no_slot"), r
    warnings = [
        m.getMessage() for m in caplog.records if "does not fit" in m.getMessage()
    ]
    d1 = sum(gpu_asp._sizes(call, boxes).values())
    assert len(warnings) == 1 and f"a device slot of {d1} bytes" in warnings[0], (
        warnings
    )


#: The floating-point state of the calling thread through glibc's femode_t
#: (x86-64: the x87 control word, then MXCSR at byte 4), as test_aspclean_fast
#: sets it, and asp=gpu's reports.
FP_ROUTE = """
import ctypes, hashlib, json
import numpy as np
from astroviper._kernels import impl
from astroviper._kernels.gpu import aspclean

libm = ctypes.CDLL("libm.so.6")
mode = ctypes.create_string_buffer(8)


def mxcsr(value=None):
    libm.fegetmode(mode)
    if value is not None:
        mode[4:8] = value.to_bytes(4, "little")
        libm.fesetmode(mode)
    return int.from_bytes(mode.raw[4:8], "little")


reports = []
aspclean.report_path = lambda kernel, path, **f: reports.append([path, f.get("reason")])
n = 128
yy, xx = np.mgrid[0:n, 0:n]
psf = np.exp(-((xx - n // 2) ** 2 + (yy - n // 2) ** 2) / 8.0)
# the point near a corner: its components' products reach the subnormal range
dirty = 0.01 * np.roll(psf, (40, -45), (0, 1)) + 0.004 * np.roll(psf, (-20, 13), (0, 1))
functions = {k: impl("asp", "clean", k) for k in ("fast", "ref")}
functions["gpu"] = aspclean.bind("clean", gpu_min_size=0)


def run(kernel, threads, state):
    r, m = dirty.copy(), np.zeros_like(dirty)
    reports.clear()
    mxcsr(state)
    try:
        functions[kernel](r, psf, m, threshold_per_cycle=1e-9, max_iter_per_cycle_updated=80,
                          gain=0.3, asp_fused_threshold=1.0, processing_function_threads=threads)
    finally:
        mxcsr(default)
    return hashlib.sha256(r.tobytes() + m.tobytes()).hexdigest(), list(reports)


default = mxcsr()
for kernel in ("fast", "ref"):  # the pools start in the default state
    run(kernel, 4, default)
states = {"default": default, "ftz_daz": default | 0x8040, "toward_zero": default | 0x6000}
print("RESULT", json.dumps({f"{s} {k} {t}": run(k, t, v) for s, v in states.items()
                           for k in ("gpu", "fast", "ref") for t in (1, 4)}))
"""


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"),
    reason="sets x86-64 MXCSR through glibc's femode_t",
)
def test_a_thread_with_flush_to_zero_or_directed_rounding_is_routed(device, run_python):
    """T8 (DESIGN §5): the calling thread's MXCSR with flush-to-zero and
    denormals-are-zero, or rounding toward zero: routed ``"fp_state"``, with
    asp=fast's bits in that state (the reference's at 1 thread); in the
    default state the call runs on the device, with the reference's bits."""
    r = json.loads(run_python("-c", FP_ROUTE).rpartition("RESULT ")[2])
    for t in (1, 4):
        assert r[f"default gpu {t}"][1] == [["gpu", None]]
        assert r[f"default gpu {t}"][0] == r[f"default ref {t}"][0]
        for state in ("ftz_daz", "toward_zero"):
            assert r[f"{state} gpu {t}"][1] == [["routed", "fp_state"]], state
            assert r[f"{state} gpu {t}"][0] == r[f"{state} fast {t}"][0], state
    assert r["ftz_daz gpu 1"][0] == r["ftz_daz ref 1"][0]


# ---------------------------------------------------------------- T9: the environment, in subprocesses
#: ``scene(n)``: a point sky of n x n pixels under a Gaussian PSF, the fused
#: threshold above its peak, and a ``clean`` call's arguments; ``digest`` of a
#: call's residual, model and result (the wall times excepted); asp=gpu's
#: reports and its warnings recorded. asp=gpu's ``clean`` runs with the floor
#: at 0 and the ``gpu_memory_limit`` of the first argument (JSON; none: None).
SUBPROCESS = """
import hashlib, json, logging, sys
import numpy as np
from astroviper._kernels import impl
from astroviper._kernels.gpu import aspclean

LIMIT = json.loads(sys.argv[1]) if len(sys.argv) > 1 else None
gpu_clean = aspclean.bind("clean", gpu_min_size=0, gpu_memory_limit=LIMIT)
reports, warnings = [], []
aspclean.report_path = lambda kernel, path, **f: reports.append([path, f.get("reason")])


class Keep(logging.Handler):
    def emit(self, record):
        warnings.append(record.getMessage())


logging.getLogger("astroviper.kernels").addHandler(Keep(logging.WARNING))
reference = impl("asp", "clean", "ref")


def scene(n):
    y, x = np.mgrid[0:n, 0:n] - n // 2
    psf = np.exp(-0.5 * (x**2 + y**2) / 4.0)
    rng = np.random.default_rng(n)
    dirty = np.zeros((n, n))
    for dy, dx, flux in zip(rng.integers(-n // 3, n // 3, 8), rng.integers(-n // 3, n // 3, 8),
                            rng.uniform(2e-3, 1e-2, 8)):
        dirty += flux * np.roll(psf, (dy, dx), (0, 1))
    options = {"threshold_per_cycle": 1e-7, "max_iter_per_cycle_updated": 40, "gain": 0.3,
               "asp_fused_threshold": 2.0 * float(np.abs(dirty).max()),
               "processing_function_threads": 2}
    return dirty, psf, options


def digest(function, n):
    dirty, psf, options = scene(n)
    r, m = dirty.copy(), np.zeros_like(dirty)
    result = function(r, psf, m, **options)
    result.pop("timing", None)
    return hashlib.sha256(r.tobytes() + m.tobytes() + repr(sorted(result.items())).encode()).hexdigest()


def same(n):
    reports.clear()
    gpu = digest(gpu_clean, n)
    return {"same": gpu == digest(reference, n), "reports": list(reports)}
"""

NO_CUPY = (
    """
import sys
sys.modules["cupy"] = None  # CuPy is not installed, as far as this process can tell
"""
    + SUBPROCESS
    + """
out = {}
for entry in ("clean", "clean_cube"):
    dirty, psf, options = scene(64)
    r, m = dirty.copy(), np.zeros_like(dirty)
    if entry == "clean_cube":
        r, m, psf = r[None, None, None], m[None, None, None], psf[None, None, None]
        options |= {"threshold_per_cycle": np.full((1, 1, 1), 1e-7),
                    "max_iter_per_cycle_updated": np.full((1, 1, 1), 40, np.intc)}
    try:
        aspclean.bind(entry, gpu_min_size=0)(r, psf, m, **options)
        out[entry] = "ran"
    except RuntimeError as e:
        out[entry] = [str(e), r.tobytes() == dirty.tobytes() and not m.any()]
print("RESULT", json.dumps(out | {"cupy": sys.modules["cupy"] is None}))
"""
)


def test_without_cupy_a_call_raises_before_writing(run_python):
    """T9: no CuPy (in this process) gives RuntimeError at a call that would
    use the GPU, with the residual and the model unchanged."""
    out = run_python("-c", NO_CUPY)
    result = json.loads(out.rpartition("RESULT ")[2])
    for entry in ENTRIES:
        message, unchanged = result[entry]
        assert message.startswith("CuPy is not available"), message
        assert unchanged is True
    assert result["cupy"] is True


LIMITED = (
    SUBPROCESS
    + """
print("RESULT", json.dumps({"512": same(512), "1024": same(1024), "1024 again": same(1024),
                            "warnings": [w for w in warnings if w.startswith("asp=gpu")]}))
"""
)


def test_a_slot_that_does_not_fit_the_limit_is_routed_with_a_warning(
    device, run_python
):
    """T9: with ``gpu_memory_limit=16 MiB`` a slot of a 512^2 float64 plane
    (D1 = 8 N + 8 N + N + 48 * 512 + 64 bytes, about 4.3 MiB) fits and runs on
    the device; one of a 1024^2 plane (about 17.0 MiB) does not: routed
    ``"no_slot"``, with one warning in the process. Every call has the
    reference's bits."""
    out = run_python("-c", LIMITED, "16777216")
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result["512"] == {"same": True, "reports": [["gpu", None]]}
    for key in ("1024", "1024 again"):
        assert result[key] == {"same": True, "reports": [["routed", "no_slot"]]}, key
    (warning,) = result["warnings"]
    assert "does not fit" in warning and "a limit of 16777216 bytes" in warning


BUSY = (
    SUBPROCESS
    + """
import threading
from astroviper._kernels.gpu import _runtime

device = _runtime.require_device()
held, release = threading.Event(), threading.Event()


def other_call():  # another thread's GPU call holds the device
    with device.lock:
        held.set()
        release.wait()


thread = threading.Thread(target=other_call)
thread.start()
held.wait()
busy = same(256)
release.set()
thread.join()
print("RESULT", json.dumps({"busy": busy, "after": same(256)}))
"""
)


def test_a_call_while_another_thread_holds_the_device_is_routed(device, run_python):
    """T9 (P6): a call made while another thread holds the device lock does
    not wait: routed ``"device_busy"``, the reference's bits; once the lock is
    free the next call runs on the device."""
    out = run_python("-c", BUSY)
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result["busy"] == {"same": True, "reports": [["routed", "device_busy"]]}
    assert result["after"] == {"same": True, "reports": [["gpu", None]]}


# ---------------------------------------------------------------- T12: memory, in a subprocess
#: A 1024^2 float64 point sky under a Gaussian PSF and a disk mask, cleaned
#: with production's options but the residual components and the fused
#: threshold above its peak (long Hogbom runs): ``clean``, and ``clean_cube``
#: of two such planes (two polarizations) with one PSF plane at 2 threads
#: (W = 2 slots sharing one PSF buffer). The residual components are off:
#: their residual-shaped phase is host work (14.0 s of a 14.3 s call at one
#: thread) whose scratch sets the host peak, where asp=gpu's then equals
#: asp=fast's and the snapshot's term goes untested; B5 measures production's
#: call on the Cygnus plane. After a warm-up of both (the device's first use,
#: the kernels, the FFT plans), each call of asp=fast and asp=gpu is measured
#: twice: the host memory it adds at its peak (malloc_trim(0), so that pages
#: the allocator kept from earlier calls do not absorb the call's, then
#: 5 > /proc/self/clear_refs and VmHWM - VmRSS; the residual and model copies
#: are made before), the high-water of CuPy's pool (a MemoryHook at every pool
#: malloc and free), the wall, the digest of its outcome and asp=gpu's report.
#: Last, asp=gpu's cube twice more with its layout cut to one slot.
MEMORY = """
import ctypes, hashlib, json, time
import numpy as np
from astroviper._kernels import impl
from astroviper._kernels.gpu import aspclean

N = 1024
OPTIONS = {"gain": 0.3, "max_iter_divergence": 1, "divergence_rms_factor": 1.3,
           "divergence_peak_factor": float("inf"), "asp_scale_significance": True,
           "asp_residual_components": False, "asp_residual_component_positive_only": True,
           "asp_significance_gain": 0.3}


def status_kib(key):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(key + ":"):
                return int(line.split()[1])
    raise KeyError(key)


def reset_peak():
    ctypes.CDLL(None).malloc_trim(0)
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    return status_kib("VmRSS")


device = aspclean.require_device()
pool = device.pool


class PoolPeak(device.cp.cuda.memory_hook.MemoryHook):
    name = "PoolPeak"

    def __init__(self):
        self.peak = pool.total_bytes()

    def malloc_postprocess(self, **kwargs):
        self.peak = max(self.peak, pool.total_bytes())

    def free_postprocess(self, **kwargs):
        self.peak = max(self.peak, pool.total_bytes())


def scene(seed):
    y, x = np.mgrid[0:N, 0:N] - N // 2
    psf = np.exp(-0.5 * (x**2 + y**2) / 4.0)
    rng = np.random.default_rng(seed)
    sky = np.zeros((N, N))
    ys, xs = rng.integers(N // 5, N - N // 5, (2, 24))
    np.add.at(sky, (ys, xs), rng.uniform(2e-3, 1e-2, 24))
    kernel = np.fft.rfft2(np.fft.ifftshift(psf))
    noise = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((N, N))) * kernel, (N, N))
    return psf, np.fft.irfft2(np.fft.rfft2(sky) * kernel, (N, N)) + 2e-5 * noise / noise.std()


psf, dirty = scene(0)
_, dirty2 = scene(1)
mask = (np.hypot(*(np.mgrid[0:N, 0:N] - N // 2)) < 0.4 * N).astype(np.float64)
fused = 2.0 * max(float(np.abs(d[mask > 0.99]).max()) for d in (dirty, dirty2))
CALLS = {
    "clean": dict(residual=dirty, psf=psf, model=np.zeros_like(dirty), mask=mask,
                  threshold_per_cycle=1e-7, max_iter_per_cycle_updated=200,
                  processing_function_threads=1),
    "clean_cube": dict(residual=np.stack([dirty, dirty2]).reshape(1, 1, 2, N, N),
                       psf=psf.reshape(1, 1, 1, N, N), model=np.zeros((1, 1, 2, N, N)),
                       mask=np.stack([mask, mask]).reshape(1, 1, 2, N, N),
                       threshold_per_cycle=np.full((1, 1, 2), 1e-7),
                       max_iter_per_cycle_updated=np.full((1, 1, 2), 200, np.intc),
                       processing_function_threads=2),
}
functions = {(e, k): impl("asp", e, k) for e in CALLS for k in ("fast", "ref")}
functions |= {(e, "gpu"): aspclean.bind(e, gpu_min_size=0) for e in CALLS}  # the placement table's passes
functions |= {(e, "gpu_host"): aspclean.bind(e, gpu_min_size=0, _place="host") for e in CALLS}  # stage 1's
stage2 = aspclean.stage2_kernels(device)
ROWS = {"row_blocks": max(stage2.row_blocks.values(), default=0), "shared_bytes": stage2.shared_bytes}


def slot_bytes(entry):
    # A slot of the call: D1 (slot_sizes, no pass) and, at the placement table, D2 (slot_sizes with the passes the
    # table puts on this call's grids, for its largest scale-0 box): their bytes, and D2's PSF buffer's
    arguments = dict(CALLS[entry], asp_fused_threshold=fused, **OPTIONS)
    arguments["residual"], arguments["model"] = arguments["residual"].copy(), arguments["model"].copy()
    call = aspclean._bind(entry, (), arguments)
    boxes = aspclean._boxes(call)
    placed = aspclean._placed(call, aspclean._placement("auto"), boxes)
    box = {"box_pixels": max(b[1] for b in boxes), "box_rows": max(b[0] for b in boxes),
           "box_cols": max(b[2] for b in boxes)}
    d1 = aspclean.slot_sizes(np.float64, N, N, **box)
    d2 = aspclean.slot_sizes(np.float64, N, N, passes=placed, **box, **ROWS)
    return {"passes": list(placed), "d1": sum(d1.values()), "d2": sum(d2.values()), "d2_psf": d2["psf"],
            "d2_sizes": d2}


def call(entry, kernel, measure=True):
    arguments = dict(CALLS[entry])
    arguments["residual"], arguments["model"] = arguments["residual"].copy(), arguments["model"].copy()
    aspclean._reports.value = None
    hook = PoolPeak()
    rss = reset_peak() if measure else 0
    t0 = time.perf_counter()
    with hook:
        result = functions[entry, kernel](**arguments, asp_fused_threshold=fused, **OPTIONS)
    wall = time.perf_counter() - t0
    added = (status_kib("VmHWM") - rss) * 1024 if measure else 0
    timing = result.pop("timing", {})  # clean's: its wall times out, its counts kept
    result["counts"] = repr(sorted((k, v) for k, v in timing.items() if k.startswith("n_")))
    outcome = [arguments["residual"], arguments["model"], *(result[k] for k in sorted(result))]
    digest = hashlib.sha256(b"".join(np.asarray(a).tobytes() for a in outcome)).hexdigest()
    path, fields = aspclean._reports.value or (kernel, {})
    keys = ("reason", "slots", "device_planes", "device_iterations", "snapshots", "replays")
    report = {k: fields.get(k) for k in keys}
    return {"added": added, "pool_peak": hook.peak, "wall": wall, "digest": digest, "path": path, **report}


out = {"layout": aspclean.dev()._DEVICE_LAYOUT, "slots": {entry: slot_bytes(entry) for entry in CALLS}}
for entry in CALLS:
    reference = call(entry, "ref", measure=False)["digest"]
    for kernel in ("gpu", "gpu_host", "fast"):  # the warm-up
        call(entry, kernel, measure=False)
    out[entry] = {"reference": reference, "fast": [], "gpu": [], "gpu_host": []}
    for _ in range(2):
        for kernel in ("fast", "gpu", "gpu_host"):
            out[entry][kernel].append(call(entry, kernel))
# The cube with one slot for its two planes (W cut below the planes cleaned at once).
layouts = aspclean._layouts
aspclean._layouts = lambda *a: (x._replace(slots=1, shared_psf=False) for x in layouts(*a))
out["one_slot"] = {k: [call("clean_cube", k) for _ in range(2)] for k in ("gpu", "gpu_host")}
aspclean._layouts = layouts
print("RESULT", json.dumps(out))
"""


def _check_memory(c, reference, entry, planes, slots):
    """A T12 asp=gpu call: device steps on every plane, one snapshot each, no
    replay, the reference's bits."""
    assert (c["path"], c["reason"], c["replays"]) == ("gpu", None, 0), c
    assert (c["slots"], c["device_planes"]) == (slots, planes), c
    assert c["snapshots"] == planes, c
    assert c["device_iterations"] > 0, c
    assert c["digest"] == reference, entry


def test_the_memory_of_a_1024_plane_is_within_design_10(device, run_python):
    """T12 (DESIGN §10): on 1024^2 float64 planes asp=gpu adds, for each slot, at
    most asp=fast's host memory for one plane + 2 b N (its replay snapshot), + 5 %,
    and the pool's high-water is W D1 (+ 5 % at most; the 8 N PSF counted
    once in the cube of one PSF plane); every call ran device steps without a
    replay, with the reference's bits. The cube also runs with one slot for its
    two planes: they are cleaned one after the other, with the memory of one and
    one D1. D1 is stage 1's slot: the calls with
    every stage-2 pass on the host (``_place="host"``) have it (and
    ``slot_sizes`` without a pass gives this D1). The calls at the placement
    table (the default) place the residual phase's and the objective's passes
    on these planes: the same bounds, but the pool's high-water is W D2 (+ 5 %
    at most; the PSF buffer counted once in the cube of one PSF plane), D2 =
    ``slot_sizes`` with those passes for the call's grids and largest scale-0
    box (DESIGN §10, D1 + the placed passes' buffers).

    asp=fast's host memory is per plane, that of ``clean`` at one thread (the
    same within 0.1 MB in every call); the cube's two planes, one thread each,
    peak together in some of asp=fast's calls and not in others (about 290 or
    252 MB), so its asp=fast memory is two planes' (and each of its asp=fast
    calls within that + 5 %)."""
    out = run_python("-c", MEMORY)
    result = json.loads(out.rpartition("RESULT ")[2])
    n, b = 1024 * 1024, 8
    disk = np.hypot(*(np.mgrid[0:1024, 0:1024] - 512)) < 0.4 * 1024
    rows, columns = np.flatnonzero(disk.any(axis=1)), np.flatnonzero(disk.any(axis=0))
    height, width = int(rows[-1] - rows[0] + 1), int(columns[-1] - columns[0] + 1)
    layout = result["layout"]
    d1 = b * n + 8 * n + height * width
    d1 += layout["row_bytes"] * height + layout["result_bytes"]
    plane = max(c["added"] for c in result["clean"]["fast"])
    result["one_slot"]["reference"] = result["clean_cube"]["reference"]
    # entry: (planes, slots); a slot for each plane but in "one_slot"
    for entry, (planes, slots) in {
        "clean": (1, 1),
        "clean_cube": (2, 2),
        "one_slot": (2, 1),
    }.items():
        calls = result[entry]
        fast_added = planes * plane
        pool = slots * d1 - (slots - 1) * 8 * n  # one PSF buffer for every slot
        for kernel in ("gpu_host", "gpu"):
            for c in calls[kernel]:
                _check_memory(c, calls["reference"], entry, planes, slots)
                bound = 1.05 * slots * (plane + 2 * b * n)
                assert c["added"] <= bound, (entry, c["added"], plane, bound)
        for c in calls["gpu_host"]:
            assert pool <= c["pool_peak"] <= 1.05 * pool, (entry, c["pool_peak"], pool)
        # the slots at the placement table: D2 (slot_sizes with its passes), one PSF buffer for every slot
        slot = result["slots"]["clean_cube" if entry == "one_slot" else entry]
        assert slot["d1"] == d1, (entry, slot, d1)
        assert slot["passes"] == ["residual_phase", "objective"], slot
        pool2 = slots * slot["d2"] - (slots - 1) * slot["d2_psf"]
        for c in calls["gpu"]:
            assert pool2 <= c["pool_peak"] <= 1.05 * pool2, (
                entry,
                c["pool_peak"],
                pool2,
            )
        for c in calls.get("fast", []):
            assert c["digest"] == calls["reference"], entry
            assert c["pool_peak"] == 0, c
            assert c["added"] <= 1.05 * fast_added, (entry, c["added"], fast_added)

    # The estimate that a caller of the model update gets, with the slots of the call.
    for entry, slots in (("clean", 1), ("clean_cube", 2), ("one_slot", 1)):
        estimate = deconvolver_bytes(
            "asp",
            (1, 1, 2, 1024, 1024),
            np.float64,
            {"asp_residual_components": False},
            mask_box=(height, width),
            processing_function_threads=2,
            n_planes_at_once=slots,
            kernels="asp=gpu",
        )
        for c in result[entry]["gpu"]:
            assert c["added"] <= estimate, (entry, c["added"], estimate)


# ---------------------------------------------------------------- T13: --check and the prewarm
#: CuPy is installed (where it is not, the checks stop at it: those cases skip).
CUPY = pytest.mark.skipif(importlib.util.find_spec("cupy") is None, reason="no CuPy")


@CUPY
def test_the_check_of_asp_gpu(run_python):
    """T13: ``--check`` with asp=gpu imports its module and checks CuPy, NVRTC
    and the host module, touching no device."""
    out = run_python("-m", "astroviper._kernels", "--check", "asp=gpu")
    assert out.startswith("kernels='asp=gpu': ") and "asp=gpu" in out.split(": ", 1)[1]


@pytest.mark.parametrize(
    "case, message",
    [
        ("floor", "kernels['gpu_min_size']['asp']=-3: expected an integer >= 0"),
        ("limit", "kernels['gpu_memory_limit']='4GiB': expected a byte count"),
        ("no_cupy", "CuPy is not available"),
        pytest.param(
            "no_host_module",
            "asp=gpu needs astroviper._kernels.fast.aspclean._no_such",
            marks=CUPY,
        ),
    ],
)
def test_the_check_and_the_prewarm_name_what_asp_gpu_lacks(
    monkeypatch, capsys, case, message
):
    """T13: ``--check`` and the prewarm fail with status 1, naming the cause:
    an invalid floor or memory limit, no CuPy, no host module."""
    from astroviper._kernels.__main__ import main as check_main
    from astroviper._kernels.gpu import prewarm

    kernels = {"selection": "asp=gpu"}
    if case == "floor":
        kernels["gpu_min_size"] = {"asp": -3}
    elif case == "limit":
        kernels["gpu_memory_limit"] = "4GiB"
    elif case == "no_cupy":
        find_spec = importlib.util.find_spec
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, *args: None if name == "cupy" else find_spec(name, *args),
        )
    else:
        monkeypatch.setattr(
            gpu_asp, "DEV_MODULE", "astroviper._kernels.fast.aspclean._no_such"
        )
    text = json.dumps(kernels)
    assert check_main(["--check", text]) == 1
    assert prewarm.main(["--kernels", text]) == 1
    prefixes = ("kernels check failed: ", "GPU prewarm failed: ")
    lines = capsys.readouterr().err.splitlines()
    errors = [line for line in lines if line.startswith(prefixes)]
    assert len(errors) == 2 and all(map(str.startswith, errors, prefixes)), lines
    assert all(message in line for line in errors), errors


#: A build without the fast kernels, as an import finder makes it look (neither
#: the fast Asp module nor the host module is found): ``dev()``'s outcome and,
#: with CuPy, ``--check "asp=gpu"``'s status and standard error.
NOT_BUILT = r"""
import contextlib, importlib.abc, importlib.util, io, json, sys

BLOCKED = (
    "astroviper._kernels.fast.aspclean._aspclean_fast_ext",
    "astroviper._kernels.fast.aspclean._aspclean_dev_ext",
)


class NotBuilt(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name in BLOCKED:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


sys.meta_path.insert(0, NotBuilt())
from astroviper._kernels.gpu import aspclean

try:
    aspclean.dev()
    dev = None
except ImportError as e:
    dev = [type(e).__name__, str(e), type(e.__cause__).__name__, str(e.__cause__)]
check = None
if importlib.util.find_spec("cupy") is not None:
    from astroviper._kernels.__main__ import main

    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        status = main(["--check", "asp=gpu"])
    check = [status, err.getvalue()]
print("RESULT", json.dumps({"dev": dev, "check": check}))
"""


def test_without_the_fast_build_asp_gpu_names_its_host_module(run_python):
    """T13 (D-M77): without the fast kernels the fast Asp package fails first,
    with the ModuleNotFoundError of its fast module (which it imports by its
    module path); ``dev()`` and ``--check "asp=gpu"`` refuse with the missing
    host module's text instead."""
    result = json.loads(run_python("-c", NOT_BUILT).rpartition("RESULT ")[2])
    kind, message, cause, cause_message = result["dev"]
    needs = f"asp=gpu needs {gpu_asp.DEV_MODULE}, "
    fast = "astroviper._kernels.fast.aspclean._aspclean_fast_ext"
    assert kind == "ImportError" and message.startswith(needs), message
    assert cause == "ModuleNotFoundError" and fast in cause_message
    if result["check"] is not None:
        status, err = result["check"]
        failed = [x for x in err.splitlines() if x.startswith("kernels check failed")]
        assert status == 1 and len(failed) == 1 and needs in failed[0], err
        assert fast not in err, err


def test_the_default_prewarm_set_has_asp_where_its_module_is_built(monkeypatch):
    """T13 (P8): with no gpu selection the prewarm takes every GPU kernel whose
    module is available, asp's only where its host module is built; an
    explicit asp=gpu selection takes it whatever (and fails loudly)."""
    from astroviper._kernels.gpu import prewarm

    assert prewarm.MODULES["asp"] is gpu_asp
    dft = ["dft"] if prewarm.MODULES["dft"].available() else []  # CuPy
    fast = ["weights"] if prewarm.MODULES["weights"].available() else []  # weights=fast
    # CuPy and the fast imager
    image = ["dft_image"] if prewarm.MODULES["dft_image"].available() else []
    vis = ["vis"] if prewarm.MODULES["vis"].available() else []  # vis=fast
    others = [*dft, *fast, *image, *vis, "aw_image", "w_image"]
    assert prewarm.prewarm_kernels() == ["hogbom", "fft", "asp", "grid", *others]
    monkeypatch.setattr(gpu_asp, "available", lambda: False)
    assert prewarm.prewarm_kernels() == ["hogbom", "fft", "grid", *others]
    assert prewarm.prewarm_kernels("asp=gpu") == ["asp"]


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
def test_the_prewarm_cube_runs_on_the_device(gpu, dtype):
    """T13: the prewarm's cube (two planes of 64^2, one PSF plane, the fused
    threshold above the peak) runs on the device in two slots with its floor
    at 0 (its planes are below the default ``gpu_min_size``), with the
    reference's bits; the prewarm's call fails loudly when it does not run on
    the GPU."""
    from astroviper._kernels.gpu import prewarm

    kwargs = prewarm._asp_cube(dtype)
    fields = gpu_asp._prewarm(prewarm._asp_cube(dtype))
    assert fields["slots"] == 2 and fields["device_planes"] == 2
    assert fields["device_iterations"] > 0 and fields["replays"] == 0
    threads = kwargs.pop("processing_function_threads")
    options = {k: kwargs.pop(k) for k in ("gain", "asp_fused_threshold")}
    _check_gpu(gpu, kwargs, threads=(threads,), entry="clean_cube", **options)
    gpu_asp._failure = "a forced failure"  # the gpu fixture restores it
    with pytest.raises(
        RuntimeError, match=r"did not run on the GPU \(routed, device_failed\)"
    ):
        gpu_asp._prewarm(prewarm._asp_cube(dtype))


def test_the_prewarm_of_asp_gpu(device, run_python):
    """T13: ``python -m astroviper._kernels.gpu.prewarm`` with asp=gpu compiles
    (or loads) and self-tests both dtypes' kernels and runs the cube on the
    device: status 0 and one JSON line."""
    out = run_python("-m", "astroviper._kernels.gpu.prewarm", "--kernels", "asp=gpu")
    timings = json.loads(out.strip().splitlines()[-1])
    assert timings["kernels"] == ["asp"]
    assert timings["run_s"] > 0 and timings["total_s"] >= timings["run_s"]


def test_no_fast_module_source_includes_a_device_only_file():
    """The tool's DEVICE_ONLY files are not compiled into the fast module: no
    fast-module source, stripped of its device blocks, includes one of the
    headers among them."""
    tool = _tool()
    root = REPO / tool.DIRECTORY
    headers = [Path(p).name for p in tool.DEVICE_ONLY if p.endswith((".hpp", ".h"))]
    assert "asp_device.hpp" in headers and "cuda_driver.hpp" in headers
    sources = [p for p in root.rglob("*") if p.suffix in tool.SOURCES]
    sources = [
        p for p in sources if p.relative_to(root).as_posix() not in tool.DEVICE_ONLY
    ]
    assert any(p.name == "asp_clean_fast.cpp" for p in sources)
    for path in sources:
        text = tool.strip(path.read_text(), path.name)
        for header in headers:
            assert f'#include "{header}"' not in text, (path, header)
