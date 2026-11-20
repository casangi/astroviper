"""Tests of asp=gpu's host module, ``_aspclean_dev_ext`` (asp-gpu DESIGN §11).

asp=gpu runs the fast Asp model update's own control flow with the residual on
the GPU during Hogbom runs. Its host side is the fast module's sources compiled
again with their ``#if ASP_DEVICE`` blocks (``_kernels/fast/aspclean``). These
tests need no GPU:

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
"""

import importlib.util
import io
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels import _knobs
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
    for path in ("include/asp_device.hpp", "probe_dev.cpp", "dev_exports.map"):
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
