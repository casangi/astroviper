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
  on three realisations each); unusable radii throw; the test-only overrides
  ``ASTROVIPER_KERNELS_TEST_ASP_<KNOB>`` parse as ``_knobs.override_name``
  names them;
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
* the module imports neither CuPy nor a compiled module; its floor and
  checks; the device table (``_set_device``) and the first-call self-test.
"""

import importlib.util
import io
import json
import logging
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels import _knobs
from astroviper._kernels.gpu import aspclean as gpu_asp
from tests.unit.kernels import ptx_audit
from tests.unit.kernels import test_aspclean_fast as fast_suite

dev = pytest.importorskip(
    "astroviper._kernels.fast.aspclean._aspclean_dev_ext",
    reason="asp=gpu's host module not built",
)

REPO = Path(__file__).parents[3]
TOOL = REPO / "src/astroviper/_kernels/fast/aspclean/tools/check_device_blocks.py"
#: The last revision whose fast Asp sources have no device block (the base
#: moves with each merge of a lane that changes them).
BASE = "8179c08b"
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
    new = ("include/asp_device.hpp", "include/cuda_driver.hpp", "probe_dev.cpp")
    for path in (*new, "dev_exports.map"):
        assert f"new {tool.DIRECTORY}/{path}" in lines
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
    base = tool._git(REPO, "show", f"{BASE}:{path}").decode()
    text = (REPO / path).read_bytes().decode()
    edited = text.replace("kElemGrain = 32768.0", "kElemGrain = 32769.0", 1)
    assert edited != text
    assert tool.strip(text) == base
    assert tool.strip(edited) != base
    lines = text.count("\n")
    with pytest.raises(tool.MalformedBlock, match=f":{lines + 1}: .* is not closed"):
        tool.strip(text + "#if ASP_DEVICE\nint x;\n", path)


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


def test_test_knobs_follow_the_naming_scheme():
    """The overrides are ``_knobs.override_name("asp", knob)``; unset, empty
    or 0 is off; other values raise ValueError naming the variable."""
    name = {
        k: _knobs.override_name("asp", k)
        for k in ("uncertain", "nonfinite", "fail", "poison")
    }
    assert all(n.startswith("ASTROVIPER_KERNELS_TEST_ASP_") for n in name.values())
    off = {"radius_scale": 1.0, "nonfinite_at": 0, "fail_at": 0, "poison": False}
    assert dev._parse_test_knobs({}) == off
    assert dev._parse_test_knobs({n: "" for n in name.values()}) == off
    assert dev._parse_test_knobs({n: "0" for n in name.values()}) == off
    on = {
        name["uncertain"]: "1",
        name["nonfinite"]: "7",
        name["fail"]: "12",
        name["poison"]: "1",
    }
    assert dev._parse_test_knobs(on) == {
        "radius_scale": 1e12,
        "nonfinite_at": 7,
        "fail_at": 12,
        "poison": True,
    }
    assert dev._parse_test_knobs({"ASTROVIPER_KERNELS_ASP_GPU_TEST": "fail@3"}) == off
    for knob, value, expected in [
        ("uncertain", "2", "0 or 1"),
        ("poison", "yes", "0 or 1"),
        ("fail", "-1", "a device step count >= 0"),
        ("nonfinite", "3.0", "a device step count >= 0"),
        ("nonfinite", " 3", "a device step count >= 0"),
        ("fail", "1" * 19, "a device step count >= 0"),
    ]:
        message = f"{name[knob]}='{value}': expected {expected}"
        with pytest.raises(ValueError, match=f"^{message}$"):
            dev._parse_test_knobs({name[knob]: value})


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


def test_the_floor_and_the_checks(monkeypatch):
    """The floor ``ASTROVIPER_KERNELS_GPU_ASP_MIN_PIXELS`` (default 512^2), and
    the host module's absence as ImportError from the checks (and False from
    ``available``)."""
    assert gpu_asp.MIN_PIXELS_ENV == "ASTROVIPER_KERNELS_GPU_ASP_MIN_PIXELS"
    monkeypatch.delenv(gpu_asp.MIN_PIXELS_ENV, raising=False)
    assert gpu_asp.min_pixels() == gpu_asp.DEFAULT_MIN_PIXELS == 512 * 512
    monkeypatch.setenv(gpu_asp.MIN_PIXELS_ENV, "0")
    assert gpu_asp.min_pixels() == 0
    monkeypatch.setenv(gpu_asp.MIN_PIXELS_ENV, "4k")
    message = "ASTROVIPER_KERNELS_GPU_ASP_MIN_PIXELS='4k': expected a pixel count >= 0"
    with pytest.raises(ValueError, match=f"^{message}$"):
        gpu_asp.check_environment()
    monkeypatch.delenv(gpu_asp.MIN_PIXELS_ENV)
    assert gpu_asp.available()
    assert gpu_asp.dev() is dev
    missing = "astroviper._kernels.fast.aspclean._no_such_ext"
    monkeypatch.setattr(gpu_asp, "DEV_MODULE", missing)
    assert not gpu_asp.available()
    with pytest.raises(ImportError):
        gpu_asp.dev()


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
    "bad",
    [0.5, -0.0, float(np.nextafter(1.0, 2.0)), 2.0, math.nan],
    ids=["half", "minus_zero", "one_ulp_up", "two", "nan"],
)
def test_a_box_mask_that_is_not_zero_and_one_stays_on_the_host(attached, bad):
    """The box mask goes to the device as bytes only when every value in the
    box is +0.0 or 1.0 bit for bit; otherwise nothing is uploaded."""
    ny, nx = 32, 40
    residual = np.random.default_rng(3).standard_normal((ny, nx))
    mask = np.zeros((ny, nx))
    mask[4:20, 5:30] = 1.0
    mask[10, 17] = bad
    r = dev._device_step_check(
        residual,
        residual,
        mask,
        (5, 4, 29, 19),
        np.array([[20, 16]], np.int64),
        np.array([0.1]),
    )
    assert not r["entered"] and r["steps"] == 0
    assert np.array_equal(_bits(r["device_residual"]), _bits(residual))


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


def test_the_table_is_checked(device, monkeypatch):
    """_set_device refuses a table without slots, a step kernel or a context,
    a negative floor or a short result buffer (ValueError), a missing key
    (KeyError) and an invalid test knob (ValueError, with the knob's message);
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
        name = _knobs.override_name("asp", "fail")
        monkeypatch.setenv(name, "soon")
        expected = f"{name}='soon': expected a device step count >= 0"
        with pytest.raises(ValueError, match=f"^{expected}$"):
            dev._set_device(good)
        monkeypatch.delenv(name)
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
