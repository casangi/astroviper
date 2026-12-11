"""Tests of asp=fast's box pass and certified divergence test (lane U1).

In a Hogbom-mode point iteration of an eligible plane, the fast module runs
one threaded pass over the scale-0 box (the box pass) instead of the serial
bookkeeping (``peakResidualMasked``) and the next scale-0 search. It gives the
masked extrema and the search's result exactly, and the sum of squares with a
radius, which the divergence test (``aspdev::CertifiedStopTest``,
``include/asp_certified.hpp``) decides on only when every sum within the
radius decides alike. Otherwise the serial sum of the unchanged residual
decides, and if even that cannot (the lowest sum so far is known only within
a radius), the plane runs again from a snapshot of its inputs without the box
pass. The outputs stay the reference's bits at every thread count.

* T5u: the box pass on given values against the reference's serial lines
  (``_aspclean_fast_ext._pass_check``) and NumPy: peak, signed peak, the
  search's extreme and position bit for bit, the serial sum within the radius,
  every output the same at threads 1, 3, 6, 0 and -1.
* T6u: whole ``clean`` and ``clean_cube`` calls with long Hogbom runs give the
  reference's residual, model and result (wall times aside) at threads 1, 3, 6,
  0 and -1, and the call's counts (``_with_force({}, ...)``) show the box pass,
  its cached searches and its restores at run ends, the same at every thread
  count; stops inside runs, the divergence test on box-pass sums included.
* T7u: the forced fallbacks (bind's test option ``_force``: ``radius_scale``,
  ``replay_at``), the double mask rows (``byte_mask``), and the refused knobs,
  by ``impl("asp", entry, "fast", _force=...)`` and by ``_with_force``.
* T8u: planes that keep the serial bookkeeping (the history, the stop after a
  Hogbom run, no Hogbom runs, the model as the residual, no budget, no search
  region, another floating-point state, a snapshot that cannot be allocated)
  and the divergence test off (no snapshot).
* T12u: the snapshot's memory, one per plane cleaned at once.
* T1u: the lane changed no device code (the ``#if ASP_DEVICE`` branches and
  the device-only files are those of asp=gpu's head that it merged, L6b's).

Every whole call runs through ``_with_force`` (the counts) at each thread count,
and through ``impl("asp", entry, "fast", isa=<--kernels-isa>, _force=...)`` at
the first: the same bits. Small planes (at most 384^2), but T12u's 1024^2.
"""

import json
import re
import shutil
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels import impl
from tests.unit.kernels import fp_env
from tests.unit.kernels import test_aspclean_fast as fast_suite
from tests.unit.kernels.conftest import OPTIONS

ext = fast_suite.ext
FAST, REFERENCE = fast_suite.FAST, fast_suite.REFERENCE
#: The thread counts every whole-call test runs at (0 and -1 are one thread).
THREADS = (1, 3, 6, 0, -1)
REPO = Path(__file__).parents[3]
DIRECTORY = REPO / "src/astroviper/_kernels/fast/aspclean"
#: The device code this lane must leave as it is: that of asp=gpu's last head it
#: merged (L6b's handed-off head, c8d5d30a; L5's gated 48dc46c9 before that
#: merge), then #499's AArch64 floating-point state (b5084819). It moves with
#: each merge of a lane that changes device code.
DEVICE_BASE = "b5084819"
#: The device-only files (check_device_blocks.py's DEVICE_ONLY, but
#: asp_device.hpp, compared below, and the tool itself), byte for byte.
DEVICE_FILES = (
    "include/cuda_driver.hpp",
    "probe_dev.cpp",
    "dev_exports.map",
    "include/asp_gpu_exec.hpp",
    "src/asp_gpu_exec.cpp",
    "include/pocketfft_plans.hpp",
    "python/pocketfft_entries.hpp",
)
#: The first line of the pocketfft licence notice in two of ``DEVICE_FILES``.
NOTICE_START = "// Derived from pocketfft"
STATS = (
    "planes",
    "certified_planes",
    "byte_mask_planes",
    "snapshots",
    "box_passes",
    "cached_searches",
    "restores",
    "inexact_decisions",
    "resolved",
    "resolve_restores",
    "replays",
)


# ---------------------------------------------------------------- scenes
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
    "none": lambda n: None,  # the scale-0 box is the whole image
    "ones": lambda n: np.ones((n, n)),
    "disk": lambda n: fast_suite._disk(n, n, n // 2, n // 2, 0.4 * n),
    "edge_box": _edge_box,
}


def _peak(dirty, mask):
    region = dirty if mask is None else dirty[mask > 0.99]
    return float(np.abs(region).max())


def _scene(n, mask, max_iter, seed=0, dtype=np.float64, threshold=1e-7):
    """A ``clean`` call on a point sky under ``mask``, and a fused threshold
    above its peak (every Asp iteration then starts a Hogbom run)."""
    psf, dirty = _points(n, seed)
    m = MASKS[mask](n)
    return fast_suite._plane(psf, dirty, m, threshold, max_iter, dtype), 2.0 * _peak(
        dirty, m
    )


def _cube(n=128, planes=3, np_psf=1, dtype=np.float64, max_iter=120):
    """A ``clean_cube`` call on ``planes`` point skies (a disk mask each) with
    one PSF plane or one per plane, and a fused threshold above every peak."""
    skies = [_points(n, seed) for seed in range(planes)]
    mask = MASKS["disk"](n)
    residual = np.stack([d for _, d in skies])[None, None].astype(dtype)
    psfs = [p for p, _ in skies][:np_psf]
    inputs = {
        "residual": residual,
        "psf": np.stack(psfs)[None, None].astype(dtype),
        "model": np.zeros_like(residual),
        "mask": np.stack([mask] * planes)[None, None].astype(dtype),
        "threshold_per_cycle": np.full((1, 1, planes), 1e-7),
        "max_iter_per_cycle_updated": np.full((1, 1, planes), max_iter, np.intc),
    }
    return inputs, 2.0 * max(_peak(d, mask) for _, d in skies)


#: Production's options (deconvolution.asp_clean) and the kernel's own.
PRODUCTION = fast_suite.CORAL | {"record_components": True}
KERNEL = fast_suite.KERNEL | {"record_components": True}


# ---------------------------------------------------------------- calls
def _forced(force, entry, inputs, threads, options):
    """``entry`` through ``_with_force`` on fresh copies of the residual and
    the model: ``((residual, model, result) or (exception, message), stats)``.
    The counts are only the private entry's (bind's ``_force`` wrapper returns
    the result alone)."""
    arguments = inputs | {k: inputs[k].copy() for k in ("residual", "model")}
    try:
        result, stats = ext._with_force(
            force, entry, **arguments, processing_function_threads=threads, **options
        )
    except Exception as e:  # the reference's exception is the expected outcome
        return (type(e), str(e)), None
    return (arguments["residual"], arguments["model"], result), stats


def _bound(entry, force=None):
    """``entry`` of asp=fast by the kernel switch's direct API, in process at
    the session's ``--kernels-isa``, with ``force`` as bind's test option
    ``_force`` (None: the module's entry itself)."""
    options = {} if force is None else {"_force": force}
    return impl("asp", entry, "fast", isa=OPTIONS["isa"], **options)


def _check(inputs, entry="clean", force=None, threads=THREADS, **options):
    """The forced or unforced fast entry gives the reference's outcome at each
    thread count, with the same counts at each, and so does the entry that
    ``impl(..., _force=force)`` binds, at the first; returns (reference,
    counts)."""
    expected = fast_suite._call(
        REFERENCE[entry], inputs, fast_suite.REFERENCE_THREADS, options
    )
    counts = None
    for n in threads:
        got, stats = _forced(force or {}, entry, inputs, n, options)
        fast_suite._assert_same(got, expected, f"{entry} at {n} threads")
        assert counts is None or stats == counts, (n, stats, counts)
        counts = stats
    got = fast_suite._call(_bound(entry, force), inputs, threads[0], options)
    fast_suite._assert_same(got, expected, f"{entry} bound at {threads[0]} threads")
    return expected, counts


# ---------------------------------------------------------------- T5u
def _box_cases(ny, nx):
    """Scale-0 boxes {i0, j0, i1, j1} and their bounding boxes: the whole image
    (the search's v(0, 0) start), an interior box, one pixel, the empty box,
    and a box touching each edge."""
    whole = (0, 0, nx - 1, ny - 1)
    inner = (nx // 5, ny // 4, nx - nx // 3, ny - ny // 5)
    cases = {
        "whole": (whole, whole),
        "interior": (inner, (inner[0] - 3, inner[1] - 2, inner[2] + 4, inner[3] + 1)),
        "pixel": ((nx // 2, ny // 3, nx // 2, ny // 3), (0, 0, nx - 1, ny - 1)),
        "empty": ((nx, ny, -1, -1), (0, 0, nx - 1, ny - 1)),
        "left": ((0, 5, nx // 3, ny - 6), (0, 2, nx // 2, ny - 1)),
        "right": ((nx // 2, 1, nx - 1, ny // 2), (nx // 3, 0, nx - 1, ny - 1)),
        "top": ((3, 0, nx - 4, ny // 4), (0, 0, nx - 1, ny // 2)),
        "bottom": ((2, ny - ny // 3, nx - 3, ny - 1), (0, ny // 2, nx - 1, ny - 1)),
    }
    return cases


def _values(kind, shape, dtype, rng):
    """Residual values of ``kind`` (finite: the searched region of a plane
    that is not declined)."""
    if kind == "random":
        r = rng.standard_normal(shape)
        r[rng.random(shape) < 0.05] = 0.0
        r[rng.random(shape) < 0.05] = -0.0
    elif kind == "zeros":  # every value a signed zero
        r = np.where(rng.random(shape) < 0.5, 0.0, -0.0)
    elif kind == "ties":  # repeated extremes in one row, in two rows, far apart
        r = 0.1 * rng.standard_normal(shape)
        r[shape[0] // 2, 3 :: shape[1] // 4] = 7.0
        r[shape[0] // 3, 5] = 7.0
        r[shape[0] - 2, 1 :: shape[1] // 3] = -7.0
    elif kind == "equal_abs":  # |max| = |min|
        r = 0.1 * rng.standard_normal(shape)
        r[shape[0] // 2, shape[1] // 2] = 3.0
        r[shape[0] // 4, shape[1] // 3] = -3.0
    elif kind == "subnormal":  # results near the float32 subnormal range
        r = 1e-39 * rng.standard_normal(shape)
    return np.ascontiguousarray(r, dtype)


def _serial_squares(values):
    """The sum of the squares of ``values`` (float64) in row-major order, left
    to right from +0: the reference's serial loop."""
    flat = values.astype(np.float64).ravel()
    return np.add.accumulate(flat * flat)[-1] if flat.size else 0.0


def _oracle(residual, mask0, box):
    """The reference's serial lines in NumPy: (peak, signed peak, (maxAbs, i,
    j) of the search, the box's serial sum of squares)."""
    ny, nx = residual.shape
    i0, j0, i1, j1 = box
    if i1 < i0:
        return 0.0, 0.0, (0.0, 0, 0), 0.0
    v = (
        residual[j0 : j1 + 1, i0 : i1 + 1].astype(np.float64)
        * mask0[j0 : j1 + 1, i0 : i1 + 1]
    )
    flat = v.ravel()
    serial = _serial_squares(v)
    top, low = flat.max(), flat.min()
    max_val = top if top > 0.0 else 0.0  # strict, from +0
    min_val = low if low < 0.0 else 0.0
    peak = max(abs(max_val), abs(min_val))
    signed = max_val if abs(max_val) >= abs(min_val) else min_val
    whole = box == (0, 0, nx - 1, ny - 1)
    start = float(residual[0, 0]) * mask0[0, 0] if whole else 0.0

    def first(k):
        return (
            float(flat[k]),
            i0 + int(k) % (i1 - i0 + 1),
            j0 + int(k) // (i1 - i0 + 1),
        )

    mx = first(np.argmax(flat)) if top > start else (start, 0, 0)
    mn = first(np.argmin(flat)) if low < start else (start, 0, 0)
    return peak, signed, (mn if abs(mn[0]) > abs(mx[0]) else mx), serial


def _bits(x):
    return np.float64(x).tobytes()


@pytest.mark.parametrize("kind", ["random", "zeros", "ties", "equal_abs", "subnormal"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("shape", [(193, 257), (512, 64)], ids=["193x257", "512x64"])
def test_the_box_pass_is_the_serial_scans(shape, dtype, kind):
    """T5u: on every box, the box pass's peak, signed peak and search (value,
    column, row) are the bits of the reference's serial lines (the fast's
    copy of them and NumPy), the serial sum of squares lies within the radius
    of the box pass's sum, and every output is the same at threads 1, 3, 6, 0
    and -1, with the mask read as doubles or as bytes (U1.2)."""
    rng = np.random.default_rng(
        zlib.crc32(f"{shape} {np.dtype(dtype).name} {kind}".encode())
    )
    residual = _values(kind, shape, dtype, rng)
    mask0 = (rng.random(shape) < 0.85).astype(np.float64)
    for name, (box, bbox) in _box_cases(*shape).items():
        mask0_box = mask0.copy()
        if name == "whole":
            mask0_box[0, 0] = 1.0
        # the mask as doubles, and as bytes (U1.2: the mask holds only 1.0 and +0.0)
        runs = [(t, byte_mask) for byte_mask in (False, True) for t in THREADS]
        outs = [
            ext._pass_check(
                residual, mask0_box, list(box), list(bbox), threads=t, byte_mask=b
            )
            for t, b in runs
        ]
        first = outs[0]
        for t, out in zip(runs, outs, strict=True):
            assert json.dumps(out, default=repr) == json.dumps(first, default=repr), (
                name,
                t,
            )
            for key in ("peak", "peak_signed", "sum", "radius"):
                assert _bits(out[key]) == _bits(first[key]), (name, t, key)
        where = f"{name} {shape} {np.dtype(dtype).name} {kind}"
        assert _bits(first["peak"]) == _bits(first["serial_peak"]), where
        assert _bits(first["peak_signed"]) == _bits(first["serial_peak_signed"]), where
        value, i, j = first["search"]
        s_value, s_i, s_j = first["serial_search"]
        assert (_bits(value), i, j) == (_bits(s_value), s_i, s_j), where
        lo, hi = first["sum"] - first["radius"], first["sum"] + first["radius"]
        assert lo <= first["serial_sum"] <= hi, (where, first)
        assert first["terms"] == max(0, box[2] - box[0] + 1) * max(
            0, box[3] - box[1] + 1
        )
        peak, signed, search, serial = _oracle(residual, mask0_box, box)
        assert _bits(first["serial_peak"]) == _bits(peak), where
        assert _bits(first["serial_peak_signed"]) == _bits(signed), where
        assert (_bits(s_value), s_i, s_j) == (_bits(search[0]), search[1], search[2]), (
            where
        )
        assert _bits(first["serial_sum"]) == _bits(serial), where
        # the serial loop's other sum (U1.0 keeps it in a local): the bounding box's
        bi0, bj0, bi1, bj1 = bbox
        in_bbox = _serial_squares(residual[bj0 : bj1 + 1, bi0 : bi1 + 1])
        assert _bits(first["serial_bbox_sum"]) == _bits(in_bbox), where
        if first["sum"] == 0.0:
            assert first["radius"] == 0.0 and first["serial_sum"] == 0.0, where


def test_the_pass_check_refuses_bad_boxes():
    residual = np.zeros((8, 9))
    mask0 = np.ones((8, 9))
    with pytest.raises(ValueError, match="box in bbox"):
        ext._pass_check(residual, mask0, [0, 0, 9, 7], [0, 0, 8, 7])
    with pytest.raises(ValueError, match="mask0 must be"):
        ext._pass_check(residual, mask0.astype(np.float32), [0, 0, 8, 7], [0, 0, 8, 7])
    with pytest.raises(ValueError, match="byte_mask=True needs a mask of 1.0 and"):
        ext._pass_check(
            residual, 0.5 * mask0, [0, 0, 8, 7], [0, 0, 8, 7], byte_mask=True
        )
    with pytest.raises(ValueError, match="byte_mask=True needs a mask of 1.0 and"):
        ext._pass_check(
            residual, -0.0 * mask0, [0, 0, 8, 7], [0, 0, 8, 7], byte_mask=True
        )


# ---------------------------------------------------------------- T6u
#: n, mask, options, long runs, dtype, budget, then the reference's Hogbom runs
#: and the restores they cause: a run that ends into Asp mode restores the sums
#: once (every scene's budget ends inside its last run, so restores = runs - 1).
#: In the production fused 128 disk scene the second run is long (runlong) only
#: because the restore at the first run's end made the bounding-box sum that its
#: runlong test reads; a NaN sum would end it at main-loop iteration 104, inside
#: this budget of 200 (a third run, other bits).
LONG_RUNS = [
    (128, "none", "kernel", "fused", np.float64, 200, 4, 3),
    (128, "edge_box", "kernel", "fused", np.float64, 200, 4, 3),
    (256, "ones", "kernel", "fused", np.float64, 200, 4, 3),
    (192, "none", "kernel", "no_change", np.float32, 200, 1, 0),
    (256, "disk", "kernel", "no_change", np.float64, 200, 4, 3),
    (384, "disk", "kernel", "fused", np.float64, 200, 4, 3),
    (128, "disk", "production", "fused", np.float64, 200, 2, 1),
    (192, "edge_box", "production", "fused", np.float32, 120, 2, 1),
    (128, "ones", "production", "no_change", np.float64, 120, 1, 0),
    (160, "none", "production", "no_change", np.float64, 120, 1, 0),
]


@pytest.mark.parametrize(
    "n, mask, base, long_runs, dtype, budget, runs, restores",
    LONG_RUNS,
    ids=lambda v: np.dtype(v).name if isinstance(v, type) else str(v),
)
def test_long_hogbom_runs_are_the_references(
    n, mask, base, long_runs, dtype, budget, runs, restores
):
    """T6u: scenes whose Hogbom runs are long (the fused threshold above the
    peak, or the no-change switch), masks none (the whole-image box), all
    ones, a disk and a box at the edges, the kernel's and production's
    options: the reference's bits at threads 1, 3, 6, 0 and -1. The plane is
    certified, its Hogbom-mode point iterations take the box pass, whose
    searches serve the next one, each run that ends into Asp mode restores the
    sums once (exact counts), no decision is left open, no plane replays, and
    the counts are the same at every thread count."""
    inputs, fused = _scene(n, mask, budget, seed=n % 3, dtype=dtype)
    options = (KERNEL if base == "kernel" else PRODUCTION) | (
        {"asp_fused_threshold": fused}
        if long_runs == "fused"
        else {"asp_no_change_tolerance": 0.5}
    )
    expected, counts = _check(inputs, **options)
    timing = expected[2]["timing"]
    assert counts["planes"] == counts["certified_planes"] == 1, counts
    assert counts["box_passes"] > 0 and counts["cached_searches"] > 0, counts
    assert counts["replays"] == counts["resolved"] == 0, counts
    if base == "kernel":
        assert counts["box_passes"] >= timing["n_point_components"] // 2, (
            counts,
            timing,
        )
    assert timing["n_hogbom_runs"] == runs, (counts, timing)
    assert counts["restores"] == restores == runs - 1, (counts, timing)


#: stop -> (threshold share of the peak, options, budget, stop code, seed,
#: spike), as L5's T6 (test_aspclean_gpu.py STOPS): the spike, a pixel added
#: unconvolved, raises the masked sum of squares when a Hogbom step subtracts
#: the PSF at it, so that the divergence test with f = 1.0001, deciding on box
#: pass sums, stops the plane at the next iteration.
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
#: stop -> the restores at run ends into Asp mode: the significance exit turns runs
#: off before their first box pass (14 runs, one with pending sums).
STOP_RESTORES = {
    "threshold": 1,
    "budget": 2,
    "divergence": 0,
    "stop_point_mode": 0,
    "significance": 1,
}


@pytest.mark.parametrize("stop", list(STOPS))
def test_stops_inside_runs_are_the_references(stop):
    """T6u: the threshold, the budget, the divergence test (f = 1.0001 on the
    box pass's sums), the stop point mode and the significance exit end the
    model update inside a Hogbom run, as the reference's."""
    share, options, max_iter, code, seed, spike = STOPS[stop]
    inputs, fused = _scene(192, "disk", max_iter, seed=seed)
    if spike:
        dirty = inputs["residual"].copy()
        dirty[116, 66] += spike * fused / 2.0
        dirty.flags.writeable = False
        inputs, fused = (
            inputs | {"residual": dirty},
            2.0 * _peak(dirty, MASKS["disk"](192)),
        )
    if share:
        inputs = inputs | {"threshold_per_cycle": share * fused / 2.0}
    expected, counts = _check(
        inputs, **(KERNEL | {"asp_fused_threshold": fused} | options)
    )
    assert expected[2]["stop_code"] == code
    assert counts["certified_planes"] == 1 and counts["box_passes"] > 0, counts
    assert counts["restores"] == STOP_RESTORES[stop], counts
    assert counts["resolved"] == counts["replays"] == 0, counts
    if stop == "divergence":
        assert counts["inexact_decisions"] > 0 and counts["replays"] == 0, counts


@pytest.mark.parametrize("np_psf", [1, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("base", ["kernel", "production"])
def test_cubes_are_the_references(base, dtype, np_psf):
    """T6u: cubes of three point planes, one PSF plane or one per plane, at
    threads 1, 3, 6, 0 and -1 (one to three planes cleaned at once): every
    plane certified and on the box pass, the reference's bits."""
    inputs, fused = _cube(np_psf=np_psf, dtype=dtype)
    options = (fast_suite.KERNEL if base == "kernel" else fast_suite.CORAL) | {
        "asp_fused_threshold": fused
    }
    _, counts = _check(inputs, "clean_cube", **options)
    assert counts["planes"] == counts["certified_planes"] == 3, counts
    assert counts["box_passes"] > 0 and counts["replays"] == 0, counts
    # each plane: the restores of its run ends into Asp mode (pinned)
    assert counts["restores"] == {"kernel": 6, "production": 3}[base], counts
    assert counts["resolved"] == 0, counts


@pytest.mark.parametrize("np_psf", [1, 3])
@pytest.mark.parametrize("base", ["kernel", "production"])
def test_a_cube_with_a_plane_without_budget_is_the_references(base, np_psf):
    """T6u: a cube whose middle plane has no budget (that plane keeps the
    serial bookkeeping, the two others take the box pass), at threads 1, 3,
    6, 0 and -1: the reference's bits."""
    inputs, fused = _cube(np_psf=np_psf)
    inputs = inputs | {
        "max_iter_per_cycle_updated": np.array([[[120, 0, 120]]], np.intc)
    }
    options = (fast_suite.KERNEL if base == "kernel" else fast_suite.CORAL) | {
        "asp_fused_threshold": fused
    }
    _, counts = _check(inputs, "clean_cube", **options)
    assert counts["planes"] == 3 and counts["certified_planes"] == 2, counts
    assert counts["box_passes"] > 0 and counts["replays"] == 0, counts
    assert counts["restores"] == {"kernel": 4, "production": 2}[base], counts
    assert counts["resolved"] == 0, counts


@pytest.mark.parametrize("base", ["kernel", "production"])
def test_a_cube_of_one_plane_is_the_references(base):
    """T6u: a cube of one plane (one worker), at threads 1, 3, 6, 0 and -1:
    certified, on the box pass, the reference's bits."""
    inputs, fused = _cube(planes=1)
    options = (fast_suite.KERNEL if base == "kernel" else fast_suite.CORAL) | {
        "asp_fused_threshold": fused
    }
    _, counts = _check(inputs, "clean_cube", **options)
    assert counts["planes"] == counts["certified_planes"] == 1, counts
    assert counts["box_passes"] > 0 and counts["replays"] == 0, counts
    assert counts["restores"] == {"kernel": 2, "production": 1}[base], counts
    assert counts["resolved"] == 0, counts


def test_misaligned_arrays_are_the_references():
    """T6u: a residual and model at odd addresses (the binding's aligned
    copies) and a PSF and mask read in place."""
    inputs, fused = _scene(128, "disk", 150, seed=1)

    def shifted(a):
        raw = np.empty(a.nbytes + 1, np.uint8)
        out = raw[1:].view(a.dtype).reshape(a.shape)
        out[...] = a
        return out

    odd = {k: shifted(v) if np.ndim(v) == 2 else v for k, v in inputs.items()}
    assert not odd["residual"].flags.aligned
    _check(odd, **(KERNEL | {"asp_fused_threshold": fused}))


# ---------------------------------------------------------------- T7u
def test_every_open_decision_takes_the_serial_sum():
    """T7u: with every radius x 1e12 each decision on a box pass's sum is
    open; the serial loop runs again on the unchanged residual (one restore
    each, counted apart from the restores at run ends) and its sum decides,
    so the lowest sum stays exact and no plane replays (production's
    divergence test). A decision that took the box pass's sum as exact would
    decide alike here, so only the counts show the restore."""
    inputs, fused = _scene(128, "disk", 120, seed=0)
    _, counts = _check(
        inputs,
        force={"radius_scale": 1e12},
        **(PRODUCTION | {"asp_fused_threshold": fused}),
    )
    assert counts["inexact_decisions"] > 0, counts
    assert (
        counts["resolve_restores"] == counts["resolved"] == counts["inexact_decisions"]
    ), counts
    assert counts["restores"] >= counts["resolve_restores"], counts
    assert counts["replays"] == 0, counts


@pytest.mark.parametrize("k", [1, 7, 60])
def test_a_forced_replay_is_the_references(k):
    """T7u: the k-th decision on a box pass's sum replays the plane from its
    snapshot (first, early and late in the update): one replay, the
    reference's bits."""
    inputs, fused = _scene(160, "ones", 200, seed=2)
    _, counts = _check(
        inputs, force={"replay_at": k}, **(PRODUCTION | {"asp_fused_threshold": fused})
    )
    assert counts["snapshots"] == 1 and counts["replays"] == 1, counts
    assert counts["resolve_restores"] == counts["resolved"] == 1, counts


def test_a_replay_after_a_run_end_and_with_the_test_off():
    """T7u: a replay after the first run has ended into Asp mode, and one with
    the divergence test off (the forced replay still takes its snapshot)."""
    inputs, fused = _scene(128, "ones", 200, seed=1)
    options = KERNEL | {"asp_no_change_tolerance": 0.5}
    _, counts = _check(inputs, force={}, threads=(1,), **options)
    late = counts["inexact_decisions"]
    assert counts["restores"] >= 1 and late > 60, counts
    _, counts = _check(inputs, force={"replay_at": late - 3}, **options)
    assert counts["replays"] == 1, counts
    assert counts["resolve_restores"] == counts["resolved"] == 1, counts
    off = KERNEL | {"asp_fused_threshold": fused, "max_iter_divergence": -1}
    _, counts = _check(inputs, force={"replay_at": 5}, **off)
    assert counts["snapshots"] == 1 and counts["replays"] == 1, counts
    assert counts["resolve_restores"] == counts["resolved"] == 1, counts


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_replays_in_a_cube_are_the_references(dtype):
    """T7u: a forced replay in every plane of a cube, in the workers' threads
    (one to three planes at once)."""
    inputs, fused = _cube(dtype=dtype)
    _, counts = _check(
        inputs,
        "clean_cube",
        force={"replay_at": 4},
        **(fast_suite.CORAL | {"asp_fused_threshold": fused}),
    )
    assert counts["replays"] == 3 and counts["snapshots"] == 3, counts
    assert counts["resolve_restores"] == counts["resolved"] == 3, counts


@pytest.mark.parametrize("scale, replays", [(1e4, 0), (1e6, 0), (1e8, 1)])
def test_wide_radii_with_a_factor_of_one_are_the_references(scale, replays):
    """T7u: f = 1 (the divergence test compares the sum with the lowest one
    itself) and radii x scale: decisions certain on wide intervals leave the
    lowest sum inexact, later ones open; the serial sum or a replay decides,
    with the reference's bits."""
    inputs, fused = _scene(128, "disk", 200, seed=0)
    options = KERNEL | {
        "asp_fused_threshold": fused,
        "max_iter_divergence": 3,
        "divergence_rms_factor": 1.0,
        "divergence_peak_factor": np.inf,
    }
    _, counts = _check(inputs, force={"radius_scale": scale}, **options)
    assert counts["inexact_decisions"] > 0, counts
    # 1e8: a decision open on the exact current sum too (the lowest sum known within a
    # radius): the natural path to a replay, which production never takes (NOTES_u1)
    assert counts["replays"] == replays, counts
    assert (counts["resolved"] > 0) == (replays > 0), counts
    assert counts["resolve_restores"] == counts["resolved"], counts


@pytest.mark.parametrize(
    "force, message",
    [
        ({"fail_at": 3}, "fail_at is a device knob of asp=gpu"),
        ({"poison": 1}, "poison is a device knob"),
        ({"nonfinite_at": 1}, "nonfinite_at is a device knob"),
        ({"radius": 2.0}, "unknown knob 'radius'"),
        ({"radius_scale": 0.5}, "radius_scale=0.5: expected a finite number >= 1"),
        ({"radius_scale": np.inf}, "radius_scale=inf"),
        ({"radius_scale": True}, "radius_scale=True"),
        ({"replay_at": -1}, "replay_at=-1: expected an int >= 0"),
        ({"replay_at": 2.0}, "replay_at=2.0"),
        # beyond the C++ types (pybind11's cast fails): refused alike, naming the key
        ({"replay_at": 2**70}, f"replay_at={2**70}: expected an int >= 0 and < 2"),
        ({"replay_at": 2**63}, f"replay_at={2**63}: expected an int >= 0"),
        ({"radius_scale": 10**400}, "radius_scale=10{400}: expected a finite number"),
        ({"snapshot_fails": 1}, "snapshot_fails=1: expected True or False"),
        ({"byte_mask": 0}, "byte_mask=0: expected True or False"),
        ({"byte_mask": None}, "byte_mask=None: expected True or False"),
        ({1: 2}, "keys are knob names"),
    ],
)
def test_the_forced_values_are_checked(force, message):
    """T7u: a knob that asp=fast does not take, or a value it refuses, raises
    a ValueError naming it: from bind (``impl``'s ``_force``, before any
    call), from ``_parse_force`` and from ``_with_force``."""
    inputs, _ = _scene(64, "ones", 10)
    for entry in ("clean", "clean_cube"):
        with pytest.raises(ValueError, match=message):
            impl("asp", entry, "fast", isa=OPTIONS["isa"], _force=force)
    with pytest.raises(ValueError, match=message):
        ext._parse_force(force)
    with pytest.raises(ValueError, match=message):
        ext._with_force(force, "clean", **inputs)
    with pytest.raises(ValueError, match="expected 'clean' or 'clean_cube'"):
        ext._with_force({}, "dispatch", **inputs)


def test_bind_takes_force_as_its_test_option(monkeypatch):
    """T7u: ``bind(entry, *, isa="best", _force=None)``: without ``_force`` the
    module's entry; with a dict a function with the entry's name and
    docstring that runs ``_with_force`` with the knobs as ``_parse_force``
    reads them (every one, defaults included) and returns the result alone;
    another ``_force`` type is a TypeError, another entry or ``isa`` a
    ValueError, both from bind."""
    fast_aspclean = fast_suite.fast_aspclean
    defaults = {
        "radius_scale": 1.0,
        "replay_at": 0,
        "snapshot_fails": False,
        "byte_mask": True,
    }
    assert ext._parse_force({}) == defaults
    knobs = {"radius_scale": 4, "replay_at": 3, "byte_mask": False}
    parsed = ext._parse_force(knobs)
    assert parsed == defaults | knobs and type(parsed["radius_scale"]) is float
    calls = []

    def spy(force, entry, *args, **kwargs):
        calls.append((force, entry, args, kwargs))
        return "result", {"planes": 0}

    for entry in ("clean", "clean_cube"):
        plain = getattr(ext, entry)
        assert fast_aspclean.bind(entry) is plain
        for isa in ("best", "generic"):
            assert impl("asp", entry, "fast", isa=isa, _force=None) is plain
            forced = impl("asp", entry, "fast", isa=isa, _force=knobs)
            assert forced is not plain and forced.__wrapped__ is plain
            assert (forced.__name__, forced.__doc__) == (plain.__name__, plain.__doc__)
            with monkeypatch.context() as m:
                m.setattr(ext, "_with_force", spy)
                assert forced(1, psf=2) == "result"
            assert calls.pop() == (parsed, entry, (1,), {"psf": 2})
        for bad in ([("replay_at", 1)], "replay_at=1", 3):
            with pytest.raises(TypeError) as raised:
                fast_aspclean.bind(entry, _force=bad)
            assert str(raised.value) == (
                f"_force must be a dict or None, not {type(bad).__name__}"
            )
        with pytest.raises(ValueError, match="^isa='avx2': expected 'best'"):
            fast_aspclean.bind(entry, isa="avx2", _force={})
    with pytest.raises(ValueError, match="'dispatch' is not an entry of"):
        fast_aspclean.bind("dispatch", _force={})
    assert not calls


@pytest.mark.parametrize("entry", ["clean", "clean_cube"])
def test_the_double_mask_rows_are_the_references(entry):
    """T7u: ``byte_mask=False`` keeps every box pass on the scale-0 mask's
    double rows, which no production plane reads (its scale-0 mask holds only
    1.0 and +0.0, so the box pass reads it as bytes, U1.2): the reference's
    bits at threads 1, 3, 6, 0 and -1, no certified plane on the bytes; by
    default every one, with the same other counts."""
    if entry == "clean":
        inputs, fused = _scene(128, "disk", 120, seed=1)
        options, planes = PRODUCTION | {"asp_fused_threshold": fused}, 1
    else:
        inputs, fused = _cube()
        options, planes = fast_suite.CORAL | {"asp_fused_threshold": fused}, 3
    _, doubles = _check(inputs, entry, force={"byte_mask": False}, **options)
    assert doubles["certified_planes"] == planes and doubles["box_passes"] > 0, doubles
    assert doubles["byte_mask_planes"] == 0, doubles
    _, default = _check(inputs, entry, threads=(1,), **options)
    assert default == doubles | {"byte_mask_planes": planes}, (default, doubles)


# ---------------------------------------------------------------- T8u
@pytest.mark.parametrize(
    "change",
    [
        "history",
        "stop_after_hogbom",
        "fused_below_zero",
        "no_budget",
        "no_region",
        "model_is_residual",
    ],
)
def test_planes_off_the_box_pass_are_the_references(change):
    """T8u: the history and the stop after a Hogbom run (which read the sums
    of squares otherwise), a negative fused threshold (no Hogbom run), no
    budget, no search region (the mask below 0.99 everywhere) and a model
    that is the residual keep the serial bookkeeping."""
    inputs, fused = _scene(128, "disk", 120, seed=1)
    options = PRODUCTION | {"asp_fused_threshold": fused}
    if change == "history":
        options |= {"record_iteration_history": True}
    elif change == "stop_after_hogbom":
        options |= {"asp_stop_after_hogbom_run": True}
    elif change == "fused_below_zero":
        options |= {"asp_fused_threshold": -1.0}
    elif change == "no_budget":
        inputs = inputs | {"max_iter_per_cycle_updated": 0}
    elif change == "no_region":
        inputs = inputs | {"mask": 0.5 * inputs["mask"]}
    if change == "model_is_residual":
        for n in THREADS:
            residual = inputs["residual"].copy()
            arguments = inputs | {"residual": residual, "model": residual}
            result, stats = ext._with_force(
                {}, "clean", **arguments, processing_function_threads=n, **options
            )
            reference = inputs["residual"].copy()
            want = REFERENCE["clean"](
                **(inputs | {"residual": reference, "model": reference}),
                processing_function_threads=fast_suite.REFERENCE_THREADS,
                **options,
            )
            fast_suite._assert_same((residual, result), (reference, want), str(n))
            assert stats["certified_planes"] == 0, stats
        return
    _, counts = _check(inputs, **options)
    assert counts["certified_planes"] == 0 and counts["box_passes"] == 0, counts


def test_the_divergence_test_off_takes_no_snapshot():
    """T8u: with max_iter_divergence < 0 no decision reads a sum: the box pass
    runs and no snapshot is taken."""
    inputs, fused = _scene(128, "disk", 120, seed=0)
    _, counts = _check(
        inputs, **(KERNEL | {"asp_fused_threshold": fused, "max_iter_divergence": -1})
    )
    assert counts["certified_planes"] == 1 and counts["box_passes"] > 0, counts
    assert counts["snapshots"] == 0, counts


def test_a_failed_snapshot_runs_the_plane_off_the_box_pass():
    """T8u: a plane whose replay snapshot cannot be allocated (``_force``'s
    ``snapshot_fails``, as when memory runs out; nothing large is allocated)
    runs today's code, without raising: not certified, no box pass and no
    replay (a forced one included), the reference's bits; so does each plane
    of a cube. With the divergence test off no snapshot is needed, and the
    plane is certified."""
    inputs, fused = _scene(128, "disk", 120, seed=0)
    options = PRODUCTION | {"asp_fused_threshold": fused}
    for force in ({"snapshot_fails": True}, {"snapshot_fails": True, "replay_at": 3}):
        _, counts = _check(inputs, force=force, **options)
        assert counts["planes"] == 1 and counts["certified_planes"] == 0, counts
        assert counts["snapshots"] == counts["box_passes"] == 0, counts
        assert counts["inexact_decisions"] == counts["replays"] == 0, counts
    off = options | {"max_iter_divergence": -1}
    _, counts = _check(inputs, force={"snapshot_fails": True}, **off)
    assert counts["certified_planes"] == 1 and counts["box_passes"] > 0, counts
    assert counts["snapshots"] == 0, counts
    cube, fused = _cube()
    _, counts = _check(
        cube,
        "clean_cube",
        force={"snapshot_fails": True},
        **(fast_suite.CORAL | {"asp_fused_threshold": fused}),
    )
    assert counts["planes"] == 3 and counts["certified_planes"] == 0, counts
    assert counts["snapshots"] == counts["box_passes"] == 0, counts


FP_STATE = (
    """
import ctypes, hashlib, json
import numpy as np
from astroviper._kernels import impl
from astroviper._kernels.fast.aspclean import _aspclean_fast_ext as ext

"""
    + fp_env.SOURCE
    + """


n = 128
yy, xx = np.mgrid[0:n, 0:n]
psf = np.exp(-((xx - n // 2) ** 2 + (yy - n // 2) ** 2) / 8.0)
rng = np.random.default_rng(3)
sky = np.zeros((n, n))
sky[rng.integers(20, 108, 12), rng.integers(20, 108, 12)] = rng.uniform(2e-3, 1e-2, 12)
dirty = np.real(np.fft.ifft2(np.fft.fft2(sky) * np.fft.fft2(np.fft.ifftshift(psf))))
dirty += 1e-5 * np.cos(0.7 * xx) * np.sin(0.3 * yy)
options = dict(gain=0.3, asp_fused_threshold=2 * float(np.abs(dirty).max()), max_iter_per_cycle_updated=80,
               max_iter_divergence=1, divergence_rms_factor=1.3, divergence_peak_factor=float("inf"))
reference = impl("asp", "clean", "ref")


def run(threads, state, kernel):
    r, m = dirty.copy(), np.zeros_like(dirty)
    mxcsr(state)
    try:
        if kernel == "fast":
            _, stats = ext._with_force({}, "clean", r, psf, m, processing_function_threads=threads, **options)
        else:
            reference(r, psf, m, processing_function_threads=threads, **options)
            stats = {}
    finally:
        mxcsr(default)
    return hashlib.sha256(r.tobytes() + m.tobytes()).hexdigest(), stats.get("certified_planes")


default = mxcsr()
run(4, default, "fast"), run(4, default, "ref")  # both pools start in the default state
states = {"default": default, "ftz_daz": default | FLUSH, "toward_zero": default | TOWARD_ZERO}
if settable(with_overflow_trap(default)):  # AArch64 cores without trapping keep the enables clear
    states["overflow_trap"] = with_overflow_trap(default)
print("RESULT", json.dumps({f"{s} {k} {t}": run(t, v, k) for s, v in states.items()
                           for k in ("fast", "ref") for t in (1, 4)}))
"""
)


@pytest.mark.skipif(not fp_env.SUPPORTED, reason=fp_env.SKIP_REASON)
def test_another_floating_point_state_keeps_the_serial_bookkeeping(run_python):
    """T8u: with flush-to-zero and denormals-are-zero, or rounding toward
    zero, on the calling thread the box pass's radius is not proved: the
    plane keeps the serial bookkeeping (today's bits, the same at 1 and 4
    threads); so it does with an exception unmasked (overflow, which this
    scene never raises: the box pass would add arithmetic that could trap);
    in the default state it is certified and the reference's."""
    r = json.loads(run_python("-c", FP_STATE).rpartition("RESULT ")[2])
    assert r["default fast 1"] == [r["default ref 4"][0], 1]
    assert r["default fast 4"] == [r["default ref 4"][0], 1]
    for state in ("ftz_daz", "toward_zero", "overflow_trap"):
        if f"{state} fast 1" not in r:
            continue
        assert r[f"{state} fast 1"][1] == r[f"{state} fast 4"][1] == 0, state
        assert r[f"{state} fast 1"][0] == r[f"{state} fast 4"][0], state
    assert r["ftz_daz fast 1"][0] == r["ftz_daz ref 1"][0]
    # The overflow-trap state runs only where the core keeps FPCR.OFE set
    # (FP_STATE's settable()): AArch64 makes FP exception trapping optional,
    # and a core without it reads its trap-enable bits as 0, as the arm64 CI
    # runner's did (the state was left out).
    if "overflow_trap fast 1" in r:
        # no exception is raised, so the bits are the default state's
        assert r["overflow_trap fast 1"][0] == r["default ref 4"][0]
        assert r["overflow_trap ref 1"][0] == r["default ref 4"][0]


def test_the_floating_point_control_bits_are_the_device_routes():
    """The control bits that must be clear for the box pass (asp_clean_fast.cpp's
    kFpControlBits: flush-to-zero, rounding, denormals-are-zero; on AArch64
    kFpcrControlBits) are asp=gpu's aspdev::kFpStateBits and kFpcrStateBits
    (asp_device.hpp, which the fast module cannot include): one definition of
    the default state for the two modules."""
    fast = (DIRECTORY / "src/asp_clean_fast.cpp").read_text()
    device = (DIRECTORY / "include/asp_device.hpp").read_text()
    ours = re.findall(r"constexpr unsigned int kFpControlBits = (0x[0-9A-F]+)u;", fast)
    theirs = re.findall(
        r"constexpr unsigned int kFpStateBits = (0x[0-9A-F]+)u;", device
    )
    assert len(ours) == len(theirs) == 1, (ours, theirs)
    assert int(ours[0], 16) == int(theirs[0], 16) == 0xE040
    # AArch64 FPCR: FZ, RMode, DN, AH and FIZ (kFpcrControlBits / aspdev::kFpcrStateBits)
    ours = re.findall(
        r"constexpr std::uint64_t kFpcrControlBits = (0x[0-9A-F]+)u;", fast
    )
    theirs = re.findall(
        r"constexpr std::uint64_t kFpcrStateBits = (0x[0-9A-F]+)u;", device
    )
    assert len(ours) == len(theirs) == 1, (ours, theirs)
    assert int(ours[0], 16) == int(theirs[0], 16) == 0x03C00003


# ---------------------------------------------------------------- T12u
MEMORY = """
import ctypes, json
# glibc: every block of 128 KiB or more is a mapping of its own, from its malloc to its
# free (M_MMAP_THRESHOLD = -3, set: no dynamic raise of the threshold); 1 = done
MALLOPT = ctypes.CDLL(None).mallopt(-3, 128 * 1024)
import numpy as np
from astroviper._kernels.fast.aspclean import _aspclean_fast_ext as ext

N = 1024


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


y, x = np.mgrid[0:N, 0:N] - N // 2
psf = np.exp(-0.5 * (x**2 + y**2) / 4.0)
kernel = np.fft.rfft2(np.fft.ifftshift(psf))
planes = []
for seed in range(3):
    rng = np.random.default_rng(seed)
    sky = np.zeros((N, N))
    ys, xs = rng.integers(N // 5, N - N // 5, (2, 24))
    np.add.at(sky, (ys, xs), rng.uniform(2e-3, 1e-2, 24))
    noise = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((N, N))) * kernel, (N, N))
    planes.append(np.fft.irfft2(np.fft.rfft2(sky) * kernel, (N, N)) + 2e-5 * noise / noise.std())
mask = (np.hypot(x, y) < 0.4 * N).astype(np.float64)
fused = 2.0 * max(float(np.abs(p[mask > 0.99]).max()) for p in planes)
cube = dict(residual=np.stack(planes).reshape(1, 1, 3, N, N), psf=psf.reshape(1, 1, 1, N, N),
            model=np.zeros((1, 1, 3, N, N)), mask=np.stack([mask] * 3).reshape(1, 1, 3, N, N),
            threshold_per_cycle=np.full((1, 1, 3), 1e-7), max_iter_per_cycle_updated=np.full((1, 1, 3), 30, np.intc))


def call(threads, divergence):
    arguments = dict(cube, residual=cube["residual"].copy(), model=cube["model"].copy())
    rss = reset_peak()
    _, stats = ext._with_force({}, "clean_cube", **arguments, processing_function_threads=threads, gain=0.3,
                               asp_fused_threshold=fused, max_iter_divergence=divergence,
                               divergence_rms_factor=1.3, divergence_peak_factor=float("inf"))
    return (status_kib("VmHWM") - rss) * 1024, stats


for t in (1, 6):  # warm-up: the pools, the plans
    call(t, 1), call(t, -1)
out = {"mallopt": MALLOPT}
for t in (1, 3, 6, 0, -1):
    rows = [call(t, d) for d in (1, -1, 1, -1)]
    out[t] = {"on": [r[0] for r in rows[0::2]], "off": [r[0] for r in rows[1::2]],
              "snapshots": rows[0][1]["snapshots"], "certified": rows[0][1]["certified_planes"],
              "snapshots_off": rows[1][1]["snapshots"]}
print("RESULT", json.dumps(out))
"""


@pytest.mark.skipif(
    not Path("/proc/self/clear_refs").exists(), reason="Linux /proc/self/clear_refs"
)
def test_the_snapshots_are_one_per_plane_cleaned_at_once(run_python):
    """T12u: a cube of three 1024^2 float64 planes at threads 1, 3, 6, 0 and
    -1 (one, three, three, one and one planes cleaned at once): the host peak
    with the divergence test on (a snapshot of residual and model per
    certified plane, 2 b N = 16 MiB) exceeds the peak with it off (no
    snapshot) by at least one snapshot and at most one per plane cleaned at
    once, within 10 %: never more snapshots than running workers.

    The bounds, derived. The child fixes glibc's mmap threshold at 128 KiB
    (``mallopt``), so every large block is a mapping of its own, resident from
    its first write to its free, and the resident memory is at each instant
    the live large blocks plus the small heap; the peak reset trims the heap.
    The two calls run the same code, but for the snapshot. Every large block
    of the call is a plane's (the cube driver's own are per-plane scalars),
    so the call without the test peaks while some plane runs; in the call
    with it, that plane holds its snapshot from its start to its end, so its
    peak is at least one snapshot higher. At no instant are more snapshots
    live than planes cleaned at once. So one snapshot <= extra <= at_once
    snapshots, within the small heap (the 10 %). Without the fixed threshold
    the lower bound does not follow: glibc raises its threshold at each free
    of a mapped block, and a later 8 MiB block (b N, half a snapshot) then
    lands in a new mapping or in heap memory freed earlier in the call; the
    peak without the test moved by one such block from run to run (131.6 or
    140.0 MB against 148.4 MB with it, so extra was 16.8 or 8.4 MB:
    eval/phase4/impl/u1/fixr1_t12u_*.log, NOTES_u1 "§1.5 conversion")."""
    out = json.loads(run_python("-c", MEMORY, timeout=600).rpartition("RESULT ")[2])
    assert out.pop("mallopt") == 1, "glibc's mallopt(M_MMAP_THRESHOLD) refused"
    plane = 2 * 8 * 1024 * 1024
    for t, at_once in (("1", 1), ("3", 3), ("6", 3), ("0", 1), ("-1", 1)):
        row = out[t]
        assert row["certified"] == 3 and row["snapshots"] == 3, (t, row)
        assert row["snapshots_off"] == 0, (t, row)
        extra = min(row["on"]) - min(row["off"])
        assert 0.9 * plane <= extra <= 1.1 * at_once * plane, (t, row, extra)


# ---------------------------------------------------------------- T1u
def _git(*args):
    return subprocess.run(
        ["git", "-C", str(REPO), "-c", "core.fileMode=false", *args],
        check=True,
        capture_output=True,
    ).stdout.decode()


def _device_base():
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    found = subprocess.run(
        ["git", "-C", str(REPO), "cat-file", "-e", f"{DEVICE_BASE}^{{commit}}"],
        capture_output=True,
    )
    if found.returncode != 0:
        pytest.skip(f"not a git checkout with revision {DEVICE_BASE}")


def _device_branches(text):
    """The bodies of the ``#if ASP_DEVICE`` branches of ``text``, in order."""
    bodies, body = [], None
    for line in text.splitlines(keepends=True):
        word = line.strip()
        if word == "#if ASP_DEVICE":
            body = []
        elif body is not None and word in ("#else", "#endif"):
            bodies.append("".join(body))
            body = None
        elif body is not None:
            body.append(line)
    return bodies


def _without_pocketfft_notice(text):
    """``text`` without pocketfft's copyright and licence notice, which was
    added after ``DEVICE_BASE`` to pocketfft_plans.hpp and pocketfft_entries.hpp
    (comments only; the built modules did not change). Removed: the ``//``
    lines from ``NOTICE_START``, the ``/*`` ... ``*/`` block and the one blank
    line after it. Nothing else is removed, so every other byte is still
    compared; a text without the notice is returned as it is."""
    lines = text.splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines) if line.startswith(NOTICE_START)]
    if not starts:
        return text
    assert len(starts) == 1, starts
    first = last = starts[0]
    while lines[last].startswith("// "):
        last += 1
    assert lines[last] == "/*\n", lines[last]
    end = lines.index("*/\n", last)
    assert not any("*/" in line for line in lines[last + 1 : end])
    assert lines[end + 1] == "\n"
    return "".join(lines[:first] + lines[end + 2 :])


def test_the_lane_changed_no_device_code():
    """T1u: the device branches of the two sources with device sites, in
    order, and the device-only files are ``DEVICE_BASE``'s byte for byte (but
    for pocketfft's notice), and so are asp_device.hpp and asp_certified.hpp.
    (Up to c8d5d30a the base had part 1 of asp_device.hpp, which 29b41c33 moved
    verbatim into asp_certified.hpp; since #499's b5084819 the base has the
    moved form, so both headers are compared as they are.)"""
    _device_base()
    where = DIRECTORY.relative_to(REPO)
    for path in ("src/asp_clean_fast.cpp", "python/bindings.cpp"):
        base = _git("show", f"{DEVICE_BASE}:{where}/{path}")
        now = (DIRECTORY / path).read_text()
        assert _device_branches(now) == _device_branches(base), path
        assert _device_branches(base), path
    for path in DEVICE_FILES:
        base = _git("show", f"{DEVICE_BASE}:{where}/{path}")
        now = (DIRECTORY / path).read_text()
        assert _without_pocketfft_notice(now) == _without_pocketfft_notice(base), path
    for path in ("include/asp_device.hpp", "include/asp_certified.hpp"):
        base = _git("show", f"{DEVICE_BASE}:{where}/{path}")
        assert (DIRECTORY / path).read_text() == base, path


def test_only_the_fast_module_has_the_test_entries():
    """The private entries are the fast module's, and ``_with_force``'s counts
    are ``STATS``; the dev module (asp=gpu's host side, where the box pass
    never runs) has none of them: its ``_pass_check`` is asp=gpu's own (L6b's
    T16 setup passes), not the box pass's."""
    assert callable(ext._with_force) and callable(ext._parse_force)
    assert "Tests (lane U1): the box pass on residual" in ext._pass_check.__doc__
    inputs, _ = _scene(64, "ones", 10)
    _, stats = _forced({}, "clean", inputs, 1, KERNEL)
    assert tuple(stats) == STATS, stats
    try:
        from astroviper._kernels.fast.aspclean import _aspclean_dev_ext as dev
    except ImportError:
        return
    assert not hasattr(dev, "_with_force") and not hasattr(dev, "_parse_force")
    if hasattr(dev, "_pass_check"):
        assert "lane U1" not in dev._pass_check.__doc__
        assert "the box pass" not in dev._pass_check.__doc__
