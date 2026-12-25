"""Tests of the GPU Hogbom model update (``kernels="hogbom=gpu"``).

The implementation is called directly (``astroviper._kernels.impl``), so these
tests run in any session; those that need the GPU skip without CuPy or a CUDA
device. Planes of at most 1024 x 1024 pixels (the larger ones are checked on
the DATA side). The oracle is the reference binding, compared as in
``test_hogbom_fast`` (whose cases and comparison are reused): bitwise on
unsigned-integer views of everything a call returns or changes, NaN bits
included, except where an operation on two NaNs keeps the one that the
reference compiler's operand order picks and its build is not the same in
both entries and both dtypes (the NaN-payload tests).

* Both entries against their own reference entries on the GPU (the pixel
  floor set to 0): WP4's random cubes and edge cases (masks, NaN and
  infinities, ties, -0.0, subnormal and huge values, float32 and float64, PSFs
  of one and of two image sizes, clamped clean boxes, edge gains, thresholds,
  speedups, budgets and divergence controls, accumulated models), NaNs of
  both signs in the residual and the model, two NaNs of other bits in one
  operation, the sum of |model| over its gathers, planes of up to 1024 x 1024,
  and grids of fewer blocks than a plane's strips.
* Multi-plane cubes: per-plane budgets, thresholds and masks, a broadcast PSF,
  Stokes I active with V idle; the bits do not depend on the thread count.
* Paths: calls whose planes search fewer pixels than the floor run
  ``hogbom=fast`` (``routed``), and so do planes whose iterations the GPU
  cannot keep short, whatever the floor; arguments of forms the GPU entries do
  not take run on the CPU, the calls that the reference rejects or that share
  memory are the reference's (``declined``), misaligned arrays run on the GPU;
  the trace names each call's path, and a GPU call's first-use and device
  times and versions.
* Failures: a forced watchdog abort and a failing launch raise RuntimeError,
  leave the plane they hit and the later ones unchanged, say how many planes
  they wrote, hold no device memory while the exception is kept, and the next
  call is right; a call that does not fit in its ``gpu_memory_limit``, or
  whose buffers the free device memory does not hold, runs on the CPU
  (``hogbom=fast``, path ``routed``) having written nothing on the GPU, after
  dropping the cuFFT plans that ``fft=gpu`` keeps (a call that fits once they
  are dropped runs on the GPU); without a device the
  first GPU call raises RuntimeError and routed calls still run; in a process
  forked during a GPU call the GPU call raises RuntimeError at once; a missing
  kernel source raises RuntimeError; ``--check`` and the prewarm validate the
  ``kernels`` value and find NVRTC and the CUDA headers (the subprocesses
  import this module from the repository root).
* The generated code: the PTX of the module, compiled as CuPy compiles it, has
  no fused or flushed operation, and the host's constants mirror the source's.
* Resources: launches stay short, and host memory within the inputs + 10 %.
"""

import collections
import importlib.resources
import importlib.util
import json
import logging
import os
import re
import socket
import traceback
import warnings
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels import _switch, impl, resolve
from astroviper._kernels.__main__ import main as check_main
from astroviper._kernels.gpu import _runtime, fft, hogbom, prewarm
from tests.unit.kernels.test_hogbom_fast import (
    DECLINED,
    EDGE_CASES,
    HISTORY,
    MASKS,
    NAN_PAYLOADS,
    SCALARS,
    SPLIT_EDGE_CASES,
    _arguments,
    _assert_same,
    _bits,
    _case,
    _mask,
    _misaligned,
    _outcome,
    _psf,
    _random_case,
    _run,
)

#: The subprocesses import this module's helpers from the repository root,
#: whatever the directory the session runs in.
ROOT = str(Path(__file__).resolve().parents[3])
PYTHONPATH = os.pathsep.join(filter(None, [ROOT, os.environ.get("PYTHONPATH")]))

ENTRIES = ("clean_cube", "clean_cube_many_threads")
#: The GPU entries with a pixel floor of 0: every plane they can clean in short
#: launches runs on the GPU.
GPU = {entry: impl("hogbom", entry, "gpu", gpu_min_size=0) for entry in ENTRIES}
REFERENCE = {entry: impl("hogbom", entry, "ref") for entry in ENTRIES}


@pytest.fixture(scope="module")
def device():
    try:
        return _runtime.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


@pytest.fixture
def gpu(device, monkeypatch):
    """The list of the entries of the calls that the GPU ran (``GPU``'s
    entries put every plane on it)."""
    runs, run = [], hogbom._run

    def counted(call, stats=None, limit=None):
        runs.append(call.entry)
        return run(call, stats, limit)

    monkeypatch.setattr(hogbom, "_run", counted)
    return runs


def _same_outcome(a, b):
    """The same exception, array bytes and results (keys, dtypes, bits, the
    history included)."""
    assert a[1:] == b[1:]
    if a[1] is None:
        assert list(a[0]) == list(b[0])
        for key in SCALARS:
            x, y = np.asarray(a[0][key]), np.asarray(b[0][key])
            assert x.dtype == y.dtype and np.array_equal(_bits(x), _bits(y)), key
        for key in HISTORY:
            if key in a[0]:
                for t, f, p in np.ndindex(np.asarray(a[0]["stop_code"]).shape):
                    x, y = a[0][key][t][f][p], b[0][key][t][f][p]
                    assert x.dtype == y.dtype and np.array_equal(_bits(x), _bits(y))


def _check(gpu, entry, case, threads=(1, 7), nan_bits=True):
    """The GPU's results at each thread count are the reference's."""
    expected = _run(REFERENCE[entry], case)
    for count in threads:
        runs = len(gpu)
        actual = _run(GPU[entry], case, count)
        assert len(gpu) == runs + 1, "the call did not run on the GPU"
        _assert_same(expected, actual, nan_bits=nan_bits)
    return expected


# ---------------------------------------------------------------- the reference's bits
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("seed", range(40))
def test_random_cubes_are_the_reference(gpu, entry, seed):
    _check(gpu, entry, _random_case(seed)[0])


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("seed", range(20))
def test_random_large_cubes_are_the_reference(gpu, entry, seed):
    _check(gpu, entry, _random_case(1000 + seed, large=True)[0])


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("name", list(EDGE_CASES))
def test_edge_cases_are_the_reference(gpu, entry, name):
    _check(gpu, entry, EDGE_CASES[name], threads=(1,))


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("name", list(SPLIT_EDGE_CASES))
def test_split_edge_cases_are_the_reference(gpu, entry, name):
    """The edge cases on planes of 96 x 104 pixels: three strips of rows."""
    _check(gpu, entry, SPLIT_EDGE_CASES[name], threads=(1,))


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "dtype, mask, twice",
    [
        (np.float64, "disk", False),
        (np.float32, None, False),
        (np.float64, "boxes", True),
    ],
)
def test_large_planes_are_the_reference(gpu, entry, dtype, mask, twice):
    """1024 x 1024 planes (512 x 512 with a PSF of twice their size), with
    the history, 300 iterations: launches of several iterations (one strip a
    block on a GPU whose grid exceeds the plane's 32 strips)."""
    n = 512 if twice else 1024
    case = _case(
        n, n, dtype, planes=(1, 1, 2), mask=mask, niter=300, twice=twice, seed=50
    )
    case["residual"][0, 0, 1] *= 1e-3
    case["kwargs"]["threshold_per_cycle"][0, 0, 1] = 1.0  # V stops at once
    _check(gpu, entry, case, threads=(6,))


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("dtype, mask", [(np.float64, "disk"), (np.float32, None)])
def test_grids_of_fewer_blocks_than_strips_are_the_reference(
    gpu, monkeypatch, entry, dtype, mask
):
    """Grids of 1, 2 and 7 blocks for planes of 10 strips of rows (the last
    one partial), as on a GPU of fewer multiprocessors: blocks clean several
    strips one after another, with the history."""
    case = _case(300, 200, dtype, mask=mask, niter=120, seed=94)
    for blocks in (1, 2, 7):
        monkeypatch.setattr(_runtime.Device, "max_blocks", lambda *_, b=blocks: b)
        _check(gpu, entry, case, threads=(1,))


def test_per_plane_budgets_thresholds_and_masks(gpu):
    """2 x 3 x 4 planes, each with its own mask kind, budget (0 and -1
    included) and threshold, and a broadcast PSF."""
    for dtype in (np.float64, np.float32):
        case = _case(40, 44, dtype, planes=(2, 3, 4), np_psf=1, niter=50, seed=18)
        rng = np.random.default_rng(18)
        case["kwargs"]["mask_cube"] = np.stack(
            [_mask(MASKS[i % len(MASKS)], 40, 44, rng) for i in range(24)]
        ).reshape(2, 3, 4, 40, 44)
        case["kwargs"]["max_iter_per_cycle_updated"] = np.array(
            [0, -1, 5, 100, 1, 37] * 4, np.int32
        ).reshape(2, 3, 4)
        case["kwargs"]["threshold_per_cycle"] = np.array(
            [0.0, 1e-4, -1.0, np.nan, 0.0, 2e-3] * 4, dtype
        ).reshape(2, 3, 4)
        for entry in ENTRIES:
            _check(gpu, entry, case, threads=(1, 24))
            # as in the reference, every record of the planes of budget 0 and -1
            # is an array of its own
            result = _run(GPU[entry], case)[0]
            records = [result[key][0][0][p] for key in HISTORY for p in (0, 1)]
            assert len({id(r) for r in records}) == len(records)


@pytest.mark.parametrize("entry", ENTRIES)
def test_stokes_i_active_and_v_idle(gpu, entry):
    case = _case(
        96, 96, np.float64, planes=(1, 1, 2), niter=400, threshold=[1e-5, 1.0], seed=31
    )
    case["residual"][0, 0, 1] *= 1e-3
    expected = _check(gpu, entry, case, threads=(0, -1, 1, 2, 6, 12, 24))
    assert expected[0]["stop_code"].tolist() == [[[1, 2]]]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("gain", [0.1, float("nan")])
def test_nan_payloads_are_nan_where_the_reference_has_nan(gpu, entry, dtype, gain):
    case = _case(
        48, 52, dtype, planes=(1, 1, 2), mask=None, niter=40, gain=gain, seed=70
    )
    for plane in range(2):
        _bits(case["residual"])[0, 0, plane, 20, [7, 20, 33]] = NAN_PAYLOADS[dtype]
        _bits(case["psf"])[0, 0, plane, 30, 21] = NAN_PAYLOADS[dtype][2]
    expected = _check(gpu, entry, case, threads=(1,), nan_bits=False)
    assert np.isnan(expected[1]).any()


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nan_bits_are_the_references(gpu, entry, dtype):
    """NaNs of one sign a plane: +NaN in searched pixels and a blanked border
    under the footprints, -NaN in searched pixels of the other plane, and NaN
    in the model at each plane's first component. Every NaN result keeps its
    operand's bits, as in the reference (a float32 operation on the GPU makes
    0x7fffffff, which the kernel replaces by them)."""
    case = _case(64, 64, dtype, planes=(1, 1, 2), mask=None, niter=30, seed=70)
    for plane, nan in enumerate(NAN_PAYLOADS[dtype][:2]):
        _bits(case["residual"])[0, 0, plane, 20, [7, 20, 33]] = nan
    case["residual"][0, 0, 0, :, :3] = np.nan
    once = case["kwargs"] | {"max_iter_per_cycle_updated": np.ones((1, 1, 2), np.int32)}
    first = _run(REFERENCE[entry], case | {"kwargs": once})[0]
    for plane in range(2):
        py, px = (
            int(first[key][0][0][plane][0])
            for key in ("iteration_component_l", "iteration_component_m")
        )
        case["model"][0, 0, plane, py, px] = np.nan
    expected = _check(gpu, entry, case, threads=(1,))
    assert np.isnan(expected[1]).any()
    assert np.isnan(expected[2][0, 0]).any(axis=(1, 2)).all()  # each plane's model


#: Two NaNs of other bits than each other: a signalling +A and a quiet -B.
TWO_NANS = {
    np.float32: (0x7FA0000A, 0xFFC0000B),
    np.float64: (0x7FF400000000000A, 0xFFF800000000000B),
}


def _two_nan_cases(dtype):
    """(name, case, site): the NaNs A and B meet in one operation of a plane
    of 48 x 48, whose first component is at (27, 19); site(outcome) is the
    operation's result. (33, 14) is in that component's footprint, outside the
    box searched around it, and PSF pixel (30, 19) falls on it."""
    a, b = TWO_NANS[dtype]
    gain_a = np.uint64(TWO_NANS[np.float64][0]).view(np.float64)  # pv: A, quieted
    psf = _psf(48, 48, seed=3)
    box, far = np.zeros((48, 48), bool), np.zeros((48, 48), bool)
    box[24:31, 16:23], far[36:44, 36:44] = True, True  # far: no peak, (0, 0) is it

    def case(mask=box, niter=1, gain=0.1, peak=True):
        data = 2.0 * np.roll(psf, (3, -5), (0, 1)) if peak else np.zeros((48, 48))
        c = _case(48, 48, dtype, mask=mask, niter=niter, threshold=0.0 if peak else -1.0,
                  gain=gain, divergence=False, data=data, psf=psf)  # fmt: skip
        return c | {"psf": c["psf"].copy()}  # a plane's PSF cube is a read-only view

    def residual(outcome):
        return outcome[1][0, 0, 0, 33, 14]

    def model(outcome):
        return outcome[2][0, 0, 0, 0, 0]

    def rms(outcome):
        return outcome[0]["iteration_residual_rms"][0][0][0]

    c = case()
    _bits(c["residual"])[0, 0, 0, 33, 14], _bits(c["psf"])[0, 0, 0, 30, 19] = a, b
    yield "v - pv w", c, residual
    c = case(gain=gain_a)
    _bits(c["psf"])[0, 0, 0, 30, 19] = b
    yield "pv w", c, residual
    c = case(gain=gain_a)
    _bits(c["residual"])[0, 0, 0, 33, 14] = b
    yield "v - pv w, pv NaN", c, residual
    c = case(mask=far, peak=False)
    _bits(c["residual"])[0, 0, 0, 0, 0], _bits(c["model"])[0, 0, 0, 0, 0] = b, a
    yield "model + pv", c, model
    c = case(mask=far, gain=gain_a, peak=False)
    _bits(c["residual"])[0, 0, 0, 0, 0] = b
    yield "gain x peak", c, model
    for pair in ((a, b), (b, a)):
        c = case(mask=None, niter=2)
        _bits(c["residual"])[0, 0, 0, 27, [20, 21]] = pair
        yield "a row", c, rms
        c = case(mask=None, niter=2)
        _bits(c["residual"])[0, 0, 0, [28, 29], 19] = pair
        yield "rows", c, rms
        c = case()
        _bits(c["model"])[0, 0, 0, [1, 46], [1, 46]] = pair
        yield "|model|", c, lambda outcome: outcome[0]["total_flux_cleaned"]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_two_nans_make_a_nan_where_the_reference_has_one(gpu, entry, dtype):
    """Two NaNs of other bits meet in the subtraction of a component, its
    product with the PSF, the model update, gain x peak, a row's sum of
    squares, the sum over rows and the sum of |model|. Every result is the
    reference's, a NaN where it has one (which of the two it keeps is its
    compiler's pick: see hogbom.py), and the bits of the NaNs that the kernel
    picks as the reference's build does are its: the model update's, the
    float32 subtraction's and product's, and the float64 sum of |model|."""
    exact = {"model + pv"} | (
        {"v - pv w", "pv w", "v - pv w, pv NaN"} if dtype == np.float32 else {"|model|"}
    )
    for name, case, site in _two_nan_cases(dtype):
        expected, actual = _run(REFERENCE[entry], case), _run(GPU[entry], case)
        assert np.isnan(site(expected)).all(), name
        _assert_same(expected, actual, nan_bits=name in exact)


@pytest.mark.parametrize("entry", ENTRIES)
def test_the_sum_of_the_model_adds_its_rounds_in_order(gpu, monkeypatch, entry):
    """The |model| values gathered in rounds of 4096 (the least buffer) add up
    as one sum in plane order, silently as the reference does: a signalling
    NaN in the first round and a NaN at the start of the second included (the
    reference's float64 build keeps the first)."""
    monkeypatch.setattr(hogbom, "_GATHER_MAX", 1)
    case = _case(128, 128, np.float64, mask="disk", niter=20, seed=95)
    case["model"] = np.random.default_rng(95).normal(0.0, 1.0, case["model"].shape)
    _check(gpu, entry, case, threads=(1,))
    _bits(case["model"])[0, 0, 0, [0, 32], [100, 0]] = TWO_NANS[np.float64]
    expected = _run(REFERENCE[entry], case)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _assert_same(expected, _run(GPU[entry], case))
    assert gpu == [entry] * 2 and np.isnan(expected[0]["total_flux_cleaned"]).all()


@pytest.mark.parametrize("entry", ENTRIES)
def test_mask_bytes_other_than_one_change_only_the_history_rms(gpu, entry):
    """As for hogbom=fast: the GPU searches the pixels whose byte is not 0 and
    divides the RMS by their count, the reference by the sum of the bytes."""
    rng = np.random.default_rng(72)
    raw = rng.choice(np.array([0, 1, 2, 128, 255], np.uint8), size=(1, 1, 2, 40, 44))
    case = _case(40, 44, np.float64, planes=(1, 1, 2), niter=60, seed=72)
    case["kwargs"]["mask_cube"] = raw.view(bool)
    plain = case | {"kwargs": case["kwargs"] | {"mask_cube": raw != 0}}
    _assert_same(_run(GPU[entry], plain), _run(GPU[entry], case))
    expected = _run(REFERENCE[entry], case)
    _assert_same(expected, _run(GPU[entry], case), skip=("iteration_residual_rms",))


@pytest.mark.parametrize("entry", ENTRIES)
def test_misaligned_arrays_run_on_the_gpu(gpu, entry):
    case = _case(48, 52, np.float64, planes=(1, 1, 2), niter=80, seed=61)
    expected = _run(REFERENCE[entry], case)
    residual, model = _misaligned(case["residual"]), _misaligned(case["model"])
    kwargs = case["kwargs"] | {
        "max_iter_per_cycle_updated": _misaligned(
            case["kwargs"]["max_iter_per_cycle_updated"]
        ),
        "threshold_per_cycle": _misaligned(case["kwargs"]["threshold_per_cycle"]),
    }
    result = GPU[entry](
        residual_cube=residual,
        psf_cube=_misaligned(case["psf"]),
        model_cube=model,
        **kwargs,
    )
    assert gpu == [entry]
    _assert_same(expected, (result, residual, model))


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_each_unaligned_array_runs_on_the_gpu(gpu, entry, dtype, unaligned_array):
    """Each array of a masked call (the residual, PSF and model cubes, the
    thresholds and the budgets; the mask, a bool, cannot be misaligned) at
    every offset below its dtype's alignment, one array at a time, as Dask
    hands a worker its frames: the GPU runs the call and gives the
    reference's bits, and the bytes around the array (0xA5) are untouched."""
    case = _case(40, 44, dtype, planes=(1, 2, 1), niter=30, seed=66)
    assert case["kwargs"]["mask_cube"] is not None
    expected = _run(REFERENCE[entry], case)
    arrays = {
        "residual_cube": case["residual"],
        "psf_cube": case["psf"],
        "model_cube": case["model"],
        "threshold_per_cycle": case["kwargs"]["threshold_per_cycle"],
        "max_iter_per_cycle_updated": case["kwargs"]["max_iter_per_cycle_updated"],
    }
    for name, value in arrays.items():
        for offset in range(1, value.dtype.alignment):
            trial = {k: v.copy() for k, v in arrays.items()}
            trial[name] = unaligned_array(value, offset)
            assert not trial[name].flags.aligned
            runs = len(gpu)
            result = GPU[entry](**(case["kwargs"] | trial))
            assert len(gpu) == runs + 1, (name, offset)
            _assert_same(
                expected, (result, trial["residual_cube"], trial["model_cube"])
            )
            backing = trial[name].base
            assert backing[:offset] == bytearray([0xA5]) * offset, (name, offset)
            assert backing[-1] == 0xA5, (name, offset)


@pytest.mark.parametrize(
    "changes",
    [
        {"clean_box": (2, 10, 3)},  # not 4 items: the full extent
        {"gain": np.float32(0.3), "processing_function_threads": np.int64(3)},
        {
            "processing_function_threads": True,
            "record_iteration_history": np.bool_(True),
        },
        {
            "speedup": 9,
            "record_iteration_history": None,
        },  # None: False, as pybind11 casts
        {"mask_cube": np.zeros(0, np.int8)},  # empty: no mask
        {"clean_box": (np.int16(3), 12, True, -1), "divergence_peak_factor": 2},
    ],
)
def test_converted_arguments_run_on_the_gpu(gpu, changes):
    for entry in ENTRIES:
        runs = len(gpu)
        result = _outcome(GPU[entry], lambda: ((), _arguments(**changes)))
        assert len(gpu) == runs + 1
        expected = _outcome(REFERENCE[entry], lambda: ((), _arguments(**changes)))
        assert expected[1] is None
        _same_outcome(expected, result)


# ---------------------------------------------------------------- paths
def _trace(tmp_path):
    """``traced(entry, floor=None)``, the entry that ``resolve`` gives for
    hogbom=gpu with that ``gpu_min_size`` (None: the default) and a trace into
    tmp_path, and a function that returns the records of the traced calls."""

    def traced(entry, floor=None):
        value = {"selection": "hogbom=gpu", "trace": str(tmp_path)}
        if floor is not None:
            value["gpu_min_size"] = {"hogbom": floor}
        return resolve(value, "hogbom", entry)

    def records():
        (path,) = tmp_path.glob(f"kernels-{socket.gethostname()}-*.jsonl")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert {r["impl"] for r in records} == {"gpu"}
        return records

    return traced, records


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("name", list(DECLINED))
def test_declined_calls_are_the_reference(monkeypatch, entry, name):
    """Calls that the reference rejects, or that share memory: its outcome
    (result or exception, and every array's bytes), and the GPU does not run."""
    monkeypatch.setattr(hogbom, "_run", None)  # the GPU must not run
    make = DECLINED[name]
    _same_outcome(_outcome(REFERENCE[entry], make), _outcome(GPU[entry], make))


def test_the_trace_names_each_calls_path(device, tmp_path):
    """The paths, and the GPU call's first-use and device times and versions;
    the floor counts the pixels a plane searches, those of its mask."""
    traced, records = _trace(tmp_path)
    small = _case(40, 44, np.float64, planes=(1, 1, 2), niter=30, seed=62)
    searched = int(np.count_nonzero(small["kwargs"]["mask_cube"][0, 0, 0]))
    assert searched < 40 * 44
    expected = _run(REFERENCE["clean_cube"], small)
    _assert_same(expected, _run(traced("clean_cube"), small))  # the default: on the CPU
    _assert_same(
        expected, _run(traced("clean_cube", searched + 1), small)
    )  # on the CPU
    at_floor = traced("clean_cube", searched)
    _assert_same(expected, _run(at_floor, small))  # at the floor: on the GPU
    subclass = small | {"residual": small["residual"].view(np.memmap)}  # on the CPU
    _assert_same(expected, _run(at_floor, subclass))
    gain = small | {
        "kwargs": small["kwargs"] | {"gain": np.float128(0.1)}
    }  # on the CPU
    _assert_same(_run(REFERENCE["clean_cube"], gain), _run(at_floor, gain))
    args, kwargs = DECLINED["float32 psf, float64 residual"]()
    with pytest.raises(RuntimeError, match="psf_cube has wrong dtype"):
        traced("clean_cube_many_threads", searched)(*args, **kwargs)
    traced = records()
    assert [(r["entry"], r["path"], r["error"]) for r in traced] == [
        ("clean_cube", "routed", None),
        ("clean_cube", "routed", None),
        ("clean_cube", "gpu", None),
        ("clean_cube", "routed", None),
        ("clean_cube", "routed", None),
        ("clean_cube_many_threads", "declined", "RuntimeError"),
    ]
    record = traced[2]
    assert record["init_s"] >= 0 and record["device_s"] > 0
    assert record["versions"] == json.loads(json.dumps(device.versions))
    assert not any("device_s" in r for r in traced[:2] + traced[3:])


def test_the_floor_counts_what_the_planes_with_a_budget_search():
    """The pixels of the clean box inside the mask, of the planes with a
    budget: here 100 of plane 1 (and none of plane 0, whose budget is 0)."""
    case = _case(40, 44, np.float64, planes=(1, 1, 2), clean_box=(4, 30, 6, 36))
    mask = np.zeros((1, 1, 2, 40, 44), bool)
    mask[0, 0, 0] = True
    mask[0, 0, 1, 10:20, 5:15] = True
    mask[0, 0, 1, :3, :3] = True  # outside the clean box
    kwargs = case["kwargs"] | {
        "mask_cube": mask,
        "max_iter_per_cycle_updated": np.array([[[0, 10]]], np.int32),
    }
    arrays = (case["residual"], case["psf"], case["model"])
    call = hogbom._bind("clean_cube", arrays, kwargs)
    assert hogbom._searched(call, 10**9) == 100
    on_gpu = [hogbom._on_gpu(call, floor) for floor in (0, 100, 101)]
    assert on_gpu == [True, True, False]
    call = hogbom._bind("clean_cube", arrays, kwargs | {"mask_cube": np.array([])})
    assert hogbom._searched(call, 10**9) == 26 * 30  # the clean box


# ---------------------------------------------------------------- options of a call
def _counting(monkeypatch):
    """The entries of the calls that the GPU runs (``hogbom._run`` spied)."""
    runs, run = [], hogbom._run

    def counted(call, stats=None, limit=None):
        runs.append(call.entry)
        return run(call, stats, limit)

    monkeypatch.setattr(hogbom, "_run", counted)
    return runs


def test_the_options_of_bind_are_validated():
    for entry in ENTRIES:
        assert hogbom.bind(entry) is getattr(hogbom, entry)
    with pytest.raises(ValueError, match="'clean' is not an entry of"):
        hogbom.bind("clean")
    for options, error, message in [
        (
            {"gpu_min_size": -1},
            ValueError,
            "gpu_min_size=-1: expected an integer >= 0",
        ),
        (
            {"gpu_min_size": "0"},
            TypeError,
            "gpu_min_size='0': expected an integer >= 0, not str",
        ),
        (
            {"gpu_memory_limit": -1},
            ValueError,
            "gpu_memory_limit=-1: expected a byte count > 0",
        ),
        ({"gpu_memory_limit": "4GiB"}, ValueError, "gpu_memory_limit='4GiB': expected"),
        (
            {"gpu_memory_limit": True},
            TypeError,
            "gpu_memory_limit must be None, an int or a str, not bool",
        ),
    ]:
        with pytest.raises(error, match=re.escape(message)):
            hogbom.bind("clean_cube", **options)


@pytest.mark.parametrize("entry", ENTRIES)
def test_gpu_min_size_sets_the_floor_of_a_call(device, monkeypatch, entry):
    """``impl(..., "gpu", gpu_min_size=n)`` and ``kernels["gpu_min_size"]``:
    a floor above the pixels the planes search runs the call on the CPU, one
    at them or 0 on the GPU, whatever the module's default (which runs these
    planes on the CPU); the results are the reference's."""
    runs = _counting(monkeypatch)
    case = _case(40, 44, np.float64, planes=(1, 1, 2), niter=30, seed=62)
    searched = int(np.count_nonzero(case["kwargs"]["mask_cube"][0, 0, 0]))
    expected = _run(REFERENCE[entry], case)
    floors = [(None, False), (searched + 1, False), (searched, True), (0, True)]
    for floor, on_gpu in floors:
        options = {} if floor is None else {"gpu_min_size": floor}
        count = len(runs)
        _assert_same(expected, _run(impl("hogbom", entry, "gpu", **options), case))
        assert len(runs) == count + on_gpu, floor
    value = {"selection": "fast,hogbom=gpu", "gpu_min_size": {"hogbom": 0}}
    count = len(runs)
    _assert_same(expected, _run(resolve(value, "hogbom", entry), case))
    assert len(runs) == count + 1


def test_the_call_limit_caps_what_the_pool_may_hold(device):
    """``Device.available(limit)``: the smaller of the pool's own limit and
    the call's, which is only read; a percentage is at least one byte."""
    pool = device.pool
    pool_limit = pool.get_limit()
    _, total = device.cp.cuda.runtime.memGetInfo()
    assert device.available()[1] == (pool_limit or None)
    assert device.available(("bytes", 4096))[1] == 4096
    assert device.available(("bytes", total))[1] == min(pool_limit or total, total)
    half = int(0.5 * total)
    assert device.available(("fraction", 0.5))[1] == min(pool_limit or half, half)
    available, cap = device.available(("bytes", 1))
    assert cap == 1 and available == max(0, 1 - pool.used_bytes())
    assert device.available(("fraction", 1e-15))[1] == 1
    assert pool.get_limit() == pool_limit


class _StubPool:
    def __init__(self, limit, used=0, free=0):
        self.limit, self.used, self.free = limit, used, free

    def get_limit(self):
        return self.limit

    def used_bytes(self):
        return self.used

    def free_bytes(self):
        return self.free


def _stub_device(pool_limit, used=0, free=24 * 2**30, total=24 * 2**30):
    """A stand-in for ``Device`` with ``available`` alone: a device of
    ``total`` bytes, ``free`` of them free, and a pool (no GPU needed)."""
    stub = type("StubDevice", (), {"available": _runtime.Device.available})()
    runtime = type("Runtime", (), {"memGetInfo": staticmethod(lambda: (free, total))})
    stub.cp = type("CuPy", (), {"cuda": type("Cuda", (), {"runtime": runtime})})
    stub.pool = _StubPool(pool_limit, used)
    return stub


@pytest.mark.parametrize("pool_limit", [0, 6 * 2**30], ids=["no pool limit", "6 GiB"])
def test_a_percentage_below_one_byte_is_the_strictest_limit(pool_limit):
    """A ``gpu_memory_limit`` percentage whose bytes round down to 0 caps the
    call at one byte, never lifts the cap (``None`` alone means no limit),
    and keeps the pool's own limit in the decision."""
    device = _stub_device(pool_limit)
    total = 24 * 2**30
    limit = _switch.memory_limit("0.000000001%", "gpu_memory_limit")
    assert limit[0] == "fraction" and int(limit[1] * total) == 0
    assert device.available(limit) == (1, 1)
    assert device.available(("fraction", 0.01)) == (int(0.01 * total),) * 2
    assert device.available(None) == (
        (total, None) if pool_limit == 0 else (pool_limit, pool_limit)
    )
    assert _runtime.limit_text(None).startswith("no limit set by gpu_memory_limit")
    assert _runtime.limit_text(1).startswith("a limit of 1 bytes")


def _reported(monkeypatch):
    """The paths ``hogbom=gpu`` reports, as (path, fields) in call order."""
    reported = []
    monkeypatch.setattr(
        hogbom, "report_path", lambda kernel, path, **f: reported.append((path, f))
    )
    return reported


def test_gpu_memory_limit_caps_a_call(device, monkeypatch, caplog):
    """A call whose device buffers do not fit in its ``gpu_memory_limit`` runs
    on the CPU (``hogbom=fast``, the reference's bits), decided before the GPU
    writes anything, with path ``routed`` and the reason, logged once: 1 MiB,
    as a byte count and as a percentage of the device's memory, holds the call
    of 32 x 32 planes but not that of 256 x 256 planes. Without the option it
    runs on the GPU; the pool's own limit never changes."""
    monkeypatch.setattr(hogbom, "_warned_fit", False, raising=False)
    reported, runs = _reported(monkeypatch), _counting(monkeypatch)
    pool_limit = device.pool.get_limit()
    _, total = device.cp.cuda.runtime.memGetInfo()
    small = _case(32, 32, np.float64, planes=(1, 1, 2), niter=20, seed=63)
    large = _case(256, 256, np.float64, planes=(1, 1, 2), niter=20, seed=63)
    limited = [
        hogbom.bind("clean_cube", gpu_min_size=0, gpu_memory_limit=2**20),
        hogbom.bind(
            "clean_cube", gpu_min_size=0, gpu_memory_limit=f"{100 * 2**20 / total:.6f}%"
        ),
        resolve(
            {
                "selection": "hogbom=gpu",
                "gpu_min_size": {"hogbom": 0},
                "gpu_memory_limit": 2**20,
            },
            "hogbom",
            "clean_cube",
        ),
    ]
    expected = {"small": _run(REFERENCE["clean_cube"], small)}
    expected["large"] = _run(REFERENCE["clean_cube"], large)
    with caplog.at_level(logging.WARNING, logger="astroviper.kernels"):
        for bound in limited:
            count = len(runs)
            _assert_same(expected["small"], _run(bound, small))
            assert reported[-1][0] == "gpu"
            _assert_same(expected["large"], _run(bound, large))
            path, fields = reported[-1]
            assert path == "routed", reported
            assert fields["reason"].startswith("hogbom=gpu: the call needs ")
            assert (
                "the smaller of gpu_memory_limit and CuPy's pool limit"
                in (fields["reason"])
            )
            assert len(runs) == count + 2  # both tried the GPU's fit
            assert device.pool.get_limit() == pool_limit
    logged = [r for r in caplog.records if "the CPU runs such calls" in r.getMessage()]
    assert len(logged) == 1
    unlimited = impl("hogbom", "clean_cube", "gpu", gpu_min_size=0)
    _assert_same(expected["large"], _run(unlimited, large))
    assert reported[-1][0] == "gpu" and device.pool.get_limit() == pool_limit


def _out_of_memory(cp):
    """CuPy's ``OutOfMemoryError`` of an allocation."""
    for args in ((512, 0, 0), (512, 0)):
        try:
            return cp.cuda.memory.OutOfMemoryError(*args)
        except TypeError:
            continue
    pytest.skip("cannot make CuPy's OutOfMemoryError")


def test_buffers_that_the_free_device_memory_does_not_hold_run_on_the_cpu(
    device, monkeypatch
):
    """An allocation that runs out of device memory after the fit check (CuPy's
    ``OutOfMemoryError`` at a buffer) is a call that does not fit: the kept
    cuFFT plans are dropped and the buffers tried again, and when that fails
    too ``hogbom=fast`` runs the call (path ``routed``), which the GPU has not
    changed: the reference's bits."""
    reported = _reported(monkeypatch)
    case = _case(32, 32, np.float64, planes=(1, 1, 2), niter=20, seed=64)
    expected = _run(REFERENCE["clean_cube"], case)
    plans = collections.OrderedDict(kept=None)  # one kept cuFFT plan, to drop
    monkeypatch.setattr(fft, "_plans", plans)
    cp, attempts = device.cp, []

    def failing(*args, **kwargs):
        attempts.append(args)
        raise _out_of_memory(cp)

    monkeypatch.setattr(cp, "empty", failing)
    actual = _run(GPU["clean_cube"], case)
    monkeypatch.undo()
    _assert_same(expected, actual)
    assert len(attempts) == 2 and not plans  # before and after dropping the plan
    path, fields = reported[-1]
    assert path == "routed" and "hogbom=gpu: the call needs" in fields["reason"]


def test_the_prewarm_takes_a_kernels_value(device, capsys):
    """``prewarm(kernels)`` and ``--kernels``: the GPU kernels the value
    selects (all of them when it selects none), within its
    ``gpu_memory_limit``; an invalid value fails it."""
    assert prewarm.prewarm({"selection": "hogbom=gpu"})["kernels"] == ["hogbom"]
    # asp's host module; dft's CuPy; weights=fast; dft_image's CuPy and fast imager; vis=fast
    asp = ["asp"] if prewarm.MODULES["asp"].available() else []
    dft = ["dft"] if prewarm.MODULES["dft"].available() else []
    fast = ["weights"] if prewarm.MODULES["weights"].available() else []
    image = ["dft_image"] if prewarm.MODULES["dft_image"].available() else []
    vis = ["vis"] if prewarm.MODULES["vis"].available() else []
    expected = ["hogbom", "fft", *asp, "grid", *dft, *fast, *image, *vis]
    expected += ["aw_image", "w_image"]
    assert prewarm.prewarm("ref")["kernels"] == expected
    with pytest.raises(RuntimeError, match="hogbom=gpu: the call needs"):
        prewarm.prewarm({"selection": "hogbom=gpu", "gpu_memory_limit": 4096})
    assert prewarm.main(["--kernels", "asp=ref1"]) == 1
    assert capsys.readouterr().err.startswith(
        "GPU prewarm failed: kernels='asp=ref1', token 'asp=ref1': 'asp' has no "
    )
    assert prewarm.main(["--kernels", '{"selection": "hogbom=gpu"}']) == 0
    out = capsys.readouterr().out.splitlines()[-1]
    assert json.loads(out)["kernels"] == ["hogbom"]


@pytest.mark.parametrize(
    "shape", [(1, 1 << 20), (1 << 20, 1), (8, 1 << 17), (1 << 17, 8)]
)
def test_planes_of_long_iterations_run_in_short_launches_or_on_the_cpu(gpu, shape):
    """An iteration scans each row in one lane and adds up the rows in one
    lane: planes whose iterations would take more than TARGET_MS run on the
    CPU whatever the floor, and the others start with fewer iterations a
    launch, so that no launch takes much longer than TARGET_MS."""
    ny, nx = shape
    case = _case(ny, nx, np.float64, mask=None, niter=6, seed=53)
    expected = _run(REFERENCE["clean_cube"], case)
    short = hogbom._iteration_ms(ny, nx) <= hogbom.TARGET_MS
    runs = len(gpu)
    _assert_same(expected, _run(GPU["clean_cube"], case))
    assert len(gpu) == runs + short
    if short:
        arrays = (case["residual"].copy(), case["psf"], case["model"].copy())
        stats = {}
        hogbom._run(hogbom._bind("clean_cube", arrays, case["kwargs"]), stats)
        first = max(1, int(hogbom.TARGET_MS / hogbom._iteration_ms(ny, nx)))
        assert stats["launches"][0][2] <= first
        assert max(ms for *_, ms in stats["launches"]) <= 100.0


# ---------------------------------------------------------------- failures
def _plane_unchanged(before, after, plane):
    return np.array_equal(_bits(before[0, 0, plane]), _bits(after[0, 0, plane]))


def test_a_forced_abort_raises_and_the_next_call_is_right(gpu, device, monkeypatch):
    """The watchdog's limit set to 0 spins for the second plane (three strips:
    blocks wait at the first barrier): RuntimeError; the first plane is cleaned
    and written, the second unchanged, and the exception says so and holds no
    device memory while it is kept; then the same call is right."""
    case = _case(96, 104, np.float64, planes=(1, 1, 2), niter=50, seed=40)
    expected = _run(REFERENCE["clean_cube"], case)
    summary = hogbom._Cleaner._summary

    def abort_the_next_plane(self, has_mask):
        monkeypatch.setattr(hogbom, "SPIN_LIMIT", 0)
        return summary(self, has_mask)

    monkeypatch.setattr(hogbom._Cleaner, "_summary", abort_the_next_plane)
    residual, model = case["residual"].copy(), case["model"].copy()
    used = device.pool.used_bytes()
    with pytest.raises(RuntimeError, match="aborted plane 1") as raised:
        GPU["clean_cube"](residual, case["psf"], model, **case["kwargs"])
    assert device.pool.used_bytes() == used, "the kept exception holds device memory"
    assert raised.value.planes_written == 1
    text = "".join(traceback.format_exception(raised.value))
    assert "cleaned and wrote back 1 of its 2 planes" in text and "_clean" in text
    assert _plane_unchanged(expected[1], residual, 0) and _plane_unchanged(
        expected[2], model, 0
    )
    assert _plane_unchanged(case["residual"], residual, 1) and _plane_unchanged(
        case["model"], model, 1
    )
    monkeypatch.undo()
    _assert_same(expected, _run(GPU["clean_cube"], case))


def test_a_failing_launch_raises_and_the_next_call_is_right(gpu, device, monkeypatch):
    case = _case(64, 70, np.float32, planes=(1, 1, 2), niter=40, seed=41)
    launch = hogbom._launch

    def failing(kernel, grid, args):
        raise device.cp.cuda.driver.CUDADriverError(720)  # any error of a launch

    monkeypatch.setattr(hogbom, "_launch", failing)
    residual, model = case["residual"].copy(), case["model"].copy()
    used = device.pool.used_bytes()
    with pytest.raises(RuntimeError, match="CUDA error") as raised:
        GPU["clean_cube_many_threads"](residual, case["psf"], model, **case["kwargs"])
    assert device.pool.used_bytes() == used and raised.value.planes_written == 0
    assert np.array_equal(_bits(residual), _bits(case["residual"]))
    assert np.array_equal(_bits(model), _bits(case["model"]))
    monkeypatch.setattr(hogbom, "_launch", launch)
    _check(gpu, "clean_cube_many_threads", case, threads=(1,))


EVICTS = """
import json, numpy as np
from astroviper._kernels.gpu import _runtime, fft, hogbom
from tests.unit.kernels.test_hogbom_fast import _case, _run, _bits

device = _runtime.require_device()
# cuFFT 12 gives the plans of the first two a work area, not those of the primes.
for shape in ((500, 500), (1000, 1000), (199, 211), (181, 191)):
    fft.bind("ifft_uv_to_lm", gpu_min_size=0)(np.ones(shape, np.complex128), fft_backend="scipy")
kept = device.pool.used_bytes()  # the work areas of the kept cuFFT plans
areas = sum(p.work_area.mem.size for p in fft._plans.values() if p.work_area is not None)
case = _case(64, 64, np.float64, planes=(1, 1, 2), niter=20, seed=65)
reference = _run(hogbom.impl("hogbom", "clean_cube", "ref"), case)
args = (case["residual"].copy(), case["psf"], case["model"].copy())
stats = {}
hogbom._run(hogbom._bind("clean_cube", args, dict(case["kwargs"])), stats)
needed = stats["device_bytes"]
# Fits once the plans are dropped, not beside them.
device.pool.set_limit(size=needed + kept // 2)
runs, run = [], hogbom._run
hogbom._run = lambda call, *args: runs.append(call.entry) or run(call, *args)
out = {"kept": kept, "areas": areas, "needed": needed, "plans": len(fft._plans)}
residual, model = case["residual"].copy(), case["model"].copy()
try:
    hogbom.bind("clean_cube", gpu_min_size=0)(residual, case["psf"], model, **case["kwargs"])
    out["same"] = all(
        np.array_equal(_bits(a), _bits(b)) for a, b in zip(reference[1:], (residual, model))
    )
except RuntimeError as e:
    out["error"] = str(e)
out |= {"runs": len(runs), "plans_after": len(fft._plans), "used": device.pool.used_bytes()}
print("RESULT", json.dumps(out))
"""


def test_a_call_that_fits_once_the_fft_plans_are_dropped_runs(device, run_python):
    """The cuFFT plans that ``fft=gpu`` keeps (their work areas: device memory
    of the pool) give way to a Hogbom call that would not fit beside them,
    which then runs on the GPU and gives the reference's results."""
    out = run_python("-c", EVICTS, PYTHONPATH=PYTHONPATH)
    result = json.loads(out.rpartition("RESULT ")[2])
    if result["areas"] == 0:
        pytest.skip("this cuFFT gives the plans of these planes no work area")
    assert result["plans"] == fft.PLAN_CACHE, result
    # The work areas of the kept plans are device memory of the pool.
    assert result["kept"] >= result["areas"] > 0, result
    assert result.get("error") is None and result["same"] is True, result
    assert result["runs"] == 1 and result["plans_after"] == 0 and result["used"] == 0


WITHOUT_DEVICE = """
import json, numpy as np
from astroviper._kernels.gpu import hogbom
from tests.unit.kernels.test_hogbom_fast import _case, _run, _bits

case = _case(40, 44, np.float64, planes=(1, 1, 2), niter=20, seed=64)
reference = _run(hogbom.impl("hogbom", "clean_cube", "ref"), case)
routed = _run(hogbom.clean_cube, case)  # below the floor: on the CPU
out = {"routed": all(np.array_equal(_bits(a), _bits(b)) for a, b in zip(reference[1:], routed[1:]))}
on_gpu = hogbom.bind("clean_cube", gpu_min_size=0)
residual = case["residual"].copy()
try:
    on_gpu(residual, case["psf"], case["model"].copy(), **case["kwargs"])
except RuntimeError as e:
    out["error"] = str(e)
out["unchanged"] = bool(np.array_equal(_bits(residual), _bits(case["residual"])))
print("RESULT", json.dumps(out))
"""


def test_without_a_device_the_first_gpu_call_raises(device, run_python):
    out = run_python(
        "-c", WITHOUT_DEVICE, CUDA_VISIBLE_DEVICES="", PYTHONPATH=PYTHONPATH
    )
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result["routed"] is True and result["unchanged"] is True
    assert result["error"].startswith("no usable CUDA device")


FORKED = """
import json, os, signal, threading, numpy as np
from astroviper._kernels.gpu import _runtime, hogbom
from tests.unit.kernels.test_hogbom_fast import _case, _run, _bits

on_gpu = hogbom.bind("clean_cube", gpu_min_size=0)
case = _case(40, 44, np.float64, niter=10, seed=65)
expected = _run(hogbom.impl("hogbom", "clean_cube", "ref"), case)


def right():
    run = _run(on_gpu, case)
    return all(np.array_equal(_bits(a), _bits(b)) for a, b in zip(expected[1:], run[1:]))


first = right()
device = _runtime.require_device()
held, release = threading.Event(), threading.Event()


def gpu_call():  # in flight at the fork: holds the device lock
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
    try:
        right()
        message = "ran"
    except RuntimeError as e:
        message = str(e)
    os.write(write, message.encode())
    os._exit(0)
os.close(write)
release.set()
thread.join()
status = os.waitpid(pid, 0)[1]
print("RESULT", json.dumps({"first": first, "status": status, "child": os.read(read, 999).decode(), "after": right()}))
"""


def test_a_process_forked_during_a_gpu_call_raises_at_its_first(device, run_python):
    """The child does not wait for the device lock that a thread of its parent
    held at the fork, nor use the parent's context: RuntimeError at once."""
    out = run_python(
        "-W", "ignore::DeprecationWarning", "-c", FORKED, PYTHONPATH=PYTHONPATH
    )
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result["first"] is True and result["after"] is True and result["status"] == 0
    assert result["child"].startswith("the CUDA device was opened before this process")


@pytest.mark.parametrize(
    "value, message",
    [
        (
            {"selection": "hogbom=gpu", "gpu_min_size": {"hogbom": -1}},
            "kernels['gpu_min_size']['hogbom']=-1: expected an integer >= 0",
        ),
        (
            {"selection": "hogbom=gpu", "gpu_memory_limit": "4GiB"},
            "kernels['gpu_memory_limit']='4GiB': expected a byte count",
        ),
        ("hogbom=gpu", "kernels: hogbom=gpu: CuPy is not available"),
    ],
)
def test_the_check_and_the_prewarm_validate_the_value_and_cupy(
    monkeypatch, capsys, value, message
):
    """``--check`` (which touches no device) and the prewarm fail, naming the
    cause, on an invalid floor or memory limit and without CuPy."""
    if value == "hogbom=gpu":
        find_spec = importlib.util.find_spec
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, *args: None if name == "cupy" else find_spec(name, *args),
        )
    text = value if isinstance(value, str) else json.dumps(value)
    assert check_main(["--check", text]) == 1
    assert prewarm.main(["--kernels", text]) == 1
    prefixes = ("kernels check failed: ", "GPU prewarm failed: ")
    lines = capsys.readouterr().err.splitlines()
    errors = [line for line in lines if line.startswith(prefixes)]
    assert len(errors) == 2 and all(map(str.startswith, errors, prefixes))
    assert all(message in line for line in errors)


@pytest.mark.skipif(importlib.util.find_spec("cupy") is None, reason="no CuPy")
def test_the_check_and_the_prewarm_need_nvrtc_and_the_cuda_headers(monkeypatch, capsys):
    """Where cuda.pathfinder finds no NVRTC, or no CUDA headers (as in an
    environment that sees CuPy through a .pth file, without CUDA_PATH), CuPy
    could compile no kernel: ``--check`` and the prewarm fail at once."""
    pathfinder = pytest.importorskip("cuda.pathfinder")

    def no_library(name):
        raise pathfinder.DynamicLibNotFoundError(f"no {name}")

    for name, patch in [
        ("load_nvidia_dynamic_lib", no_library),
        ("find_nvidia_header_directory", lambda name: None),
    ]:
        with monkeypatch.context() as patched:
            patched.setattr(pathfinder, name, patch)
            assert check_main(["--check", "hogbom=gpu"]) == 1
            assert prewarm.main(["--kernels", "hogbom=gpu"]) == 1
        lines = capsys.readouterr().err.splitlines()
        message = "CuPy cannot find NVRTC and the CUDA headers"
        assert len([line for line in lines if message in line]) == 2, lines


def test_the_dask_preload_hook_prewarms(device):
    """Dask calls the click command's callback with the worker and the
    options its preload argv gives (``--kernels``)."""
    context = prewarm.dask_setup.make_context(
        "dask_setup", ["--kernels", "hogbom=gpu"], allow_extra_args=False
    )
    assert context.params == {"kernels": "hogbom=gpu"}
    prewarm.dask_setup.callback(None, **context.params)  # the worker is not used
    assert ("hogbom_exact", hogbom._CHUNK_KERNELS, True) in device._modules
    prewarm.dask_setup.callback(None, kernels=None)


def test_a_missing_kernel_source_raises_runtime_error(device):
    message = r"cannot compile or load cuda/missing\.cu: .*such file"
    with pytest.raises(RuntimeError, match=message):
        device.module("missing", ("kernel",))


# ---------------------------------------------------------------- resources
def test_launches_are_short_and_grow_to_the_target(gpu):
    """A 1024 x 1024 plane of 2,000 iterations: a few iterations at first,
    then launches of about TARGET_MS, none of more than 100 ms."""
    case = _case(
        1024,
        1024,
        np.float64,
        mask=None,
        niter=2000,
        threshold=-1.0,
        divergence=False,
        seed=51,
    )
    call = hogbom._bind(
        "clean_cube", (case["residual"], case["psf"], case["model"]), case["kwargs"]
    )
    stats = {}
    hogbom._run(call, stats)
    launches = stats["launches"]
    assert launches[0][2] == 4 and sum(s for _, _, s, _ in launches) == 2001
    assert max(ms for *_, ms in launches) <= 100.0
    assert max(ms for *_, ms in launches) >= 0.4 * hogbom.TARGET_MS


MEMORY = """
import json, numpy as np
from astroviper._kernels.gpu import hogbom, prewarm
from tests.unit.kernels.test_hogbom_fast import _case

prewarm.prewarm()


def status(field):
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) * 1024 for line in f if line.startswith(field))


case = _case(1024, 1024, np.float64, planes=(1, 1, 2), mask="disk", niter=200, seed=52)
arrays = [case["residual"], case["psf"], case["model"], *[a for a in case["kwargs"].values() if isinstance(a, np.ndarray)]]
call = hogbom._bind("clean_cube", (case["residual"].copy(), case["psf"], case["model"].copy()), case["kwargs"])
hogbom._run(call)  # the first call of this shape
call = hogbom._bind("clean_cube", (case["residual"], case["psf"], case["model"]), case["kwargs"])
with open("/proc/self/clear_refs", "w") as f:
    f.write("5")  # the peak resident set is now the current one
base = status("VmRSS:")
hogbom._run(call)
print("RESULT", json.dumps({"inputs": sum(a.nbytes for a in arrays), "growth": status("VmHWM:") - base}))
"""


def test_host_memory_stays_within_the_inputs(device, run_python):
    """The planes go to and from the caller's arrays without host copies: the
    peak resident set of a call grows by less than 10 % of its inputs."""
    out = run_python("-c", MEMORY, PYTHONPATH=PYTHONPATH)
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result["growth"] <= 0.1 * result["inputs"], result


# ---------------------------------------------------------------- the generated code
def _source():
    files = importlib.resources.files("astroviper._kernels.gpu")
    return files.joinpath("cuda", "hogbom_exact.cu").read_text(encoding="utf-8")


def _ptx(arch):
    """The PTX of the module for compute_<arch>, compiled by NVRTC with the
    options CuPy gives it (ours, its -ftz=true and execution space); no device
    is needed."""
    cp = pytest.importorskip("cupy", reason="no CuPy")
    try:
        cp.cuda.nvrtc.getVersion()
    except Exception as e:  # cuda.pathfinder's DynamicLibNotFoundError
        pytest.skip(f"no NVRTC: {e}")
    nvrtc = cp.cuda.nvrtc
    cupy_options = ("-ftz=true", "--device-as-default-execution-space")
    program = nvrtc.createProgram(_source(), "hogbom_exact.cu", [], [])
    try:
        for name in hogbom._CHUNK_KERNELS + hogbom._SUMMARY_KERNELS:
            nvrtc.addNameExpression(program, name)
        arch_option = f"-arch=compute_{arch}"
        nvrtc.compileProgram(program, (*_runtime.OPTIONS, *cupy_options, arch_option))
        ptx = nvrtc.getPTX(program)
    finally:
        nvrtc.destroyProgram(program)
    return ptx.decode() if isinstance(ptx, bytes) else ptx


#: NVRTC 13's oldest architecture, an RTX 3090's, and two of the newest
#: (whose back end turns integer tests of a number's bits into float ones).
ARCHS = (75, 86, 100, 120)
#: Float operations that are fused or approximate, or whose NaN or subnormal
#: results PTX does not fix (the source does abs and the like on the bits).
NOT_EXACT = ("fma", "mad", "div", "rcp", "sqrt", "rsqrt", "ex2", "lg2", "sin", "cos")
NOT_EXACT += ("abs", "neg", "min", "max")


@pytest.mark.parametrize("arch", ARCHS)
def test_the_kernels_compile_without_fused_or_flushed_operations(arch):
    """Exactness depends on code that CuPy's -ftz=true and contraction would
    change if the source used plain float expressions: no float operation
    flushes subnormals, none is fused, approximate or of unfixed NaN, and
    every float add, subtract and multiply rounds to nearest (.rn)."""
    ptx = _ptx(arch)
    ops = re.findall(r"^\s*(?:@!?%p\d+\s+)?([a-z][\w.]*)\s", ptx, re.M)
    floats = [op.split(".") for op in ops if re.search(r"\.f(16|32|64)\b", op)]
    assert ".ftz" not in ptx
    assert not [".".join(op) for op in floats if op[0] in NOT_EXACT]
    arithmetic = [op for op in floats if op[0] in ("add", "sub", "mul")]
    assert {op[-1] for op in arithmetic} == {"f32", "f64"}
    assert all("rn" in op for op in arithmetic), "an add, sub or mul without .rn"


def test_the_host_mirrors_the_kernel_source():
    """The block size, the summary's tile and the control words that the host
    reads by number are the source's."""
    source = _source()
    defines = dict(
        re.findall(r"^#define (SUM_THREADS|SUM_PER_THREAD) (\d+)$", source, re.M)
    )
    threads, per_thread = int(defines["SUM_THREADS"]), int(defines["SUM_PER_THREAD"])
    assert threads == hogbom._THREADS and threads * per_thread == hogbom._SUM_TILE
    chunk = re.findall(r"__launch_bounds__\((\d+)\) hogbom_exact_chunk", source)
    assert chunk == [str(hogbom._THREADS)]
    words = re.search(r"enum \{ (S_SUB = 0,[^}]*) \};", source)[1].split(", ")
    words = [w.removesuffix(" = 0") for w in words]
    assert len(words) <= hogbom._BARRIER
    assert [words.index(f"S_{w}") for w in ("STOP", "COMPONENTS", "REASON")] == [
        hogbom._S_STOP,
        hogbom._S_COMPONENTS,
        hogbom._S_REASON,
    ]
    assert "abort_flag = bar + 2;" in source and hogbom._ABORT == hogbom._BARRIER + 2


def test_off_x86_a_call_with_non_finite_inputs_runs_on_the_cpu(monkeypatch):
    """On a host other than x86-64 a call whose inputs are not all finite runs on
    ``hogbom=fast`` (path ``routed``, reason ``"fp_environment"``), whose bits are
    the reference's there: the device's exact arithmetic makes x86's default NaN
    for an invalid operation, which an AArch64 reference does not. The decision
    needs no device. With finite inputs the call is not routed for that reason."""
    pytest.importorskip(
        "astroviper._kernels.fast.hogbom._hogbom_fast_ext",
        reason="fast kernels not built",
    )
    monkeypatch.setattr(hogbom, "_X86_64", False)
    reported = _reported(monkeypatch)
    from tests.unit.kernels.test_hogbom_fast import _dirty, _psf

    data = _dirty(32, 32, _psf(32, 32, seed=66), 67)
    data[5, 7] = np.nan
    case = _case(32, 32, np.float64, planes=(1, 1, 1), niter=20, seed=66, data=data)
    expected = _run(REFERENCE["clean_cube"], case)
    actual = _run(GPU["clean_cube"], case)
    _assert_same(expected, actual)
    path, fields = reported[-1]
    assert path == "routed" and fields.get("reason") == "fp_environment"
    call = hogbom._bind("clean_cube", (), _arguments())
    assert call is not None and hogbom._all_finite(call)
