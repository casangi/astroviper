"""
GPU Asp (Coral) model update, ``ASTROVIPER_KERNELS=asp=gpu`` (stage 1): the
Hogbom-mode iterations of the fast Asp model update (``asp=fast``) run on the
GPU, bit for bit the reference (``deconvolvers.aspclean``).

The host side is ``_aspclean_dev_ext``: the fast module's C++ sources compiled
again with their device sites (``_kernels/fast/aspclean``, ``ASP_DEVICE``), so
that the fast kernel's own control flow drives every iteration. While a plane
is in a Hogbom run, the residual stays on the GPU: each iteration's point
update, the masked extrema of the scale-0 box and its sum of squares are one
device step (``cuda/asp_exact.cu``, launched from C++ through the CUDA driver
that CuPy has loaded), and only 64 bytes come back. The extrema are exact;
the sum is a tree sum with a certified radius, read only by the divergence
test, which decides as the reference does or replays the plane on the host
(see ``include/asp_device.hpp``).

This module holds what the device side needs: the environment checks
(:func:`check_environment`, :func:`require_device`), the kernels of each
residual dtype, compiled at their first use and self-tested once
(:func:`prepare`), and the device table of a call, its slots and their
buffers (:class:`Table`, :func:`slot_sizes`), which ``_set_device`` hands to
the host module.

Importing it imports neither CuPy nor a compiled module: CuPy at the first
call that needs the device (``_runtime.require_device``), ``_aspclean_dev_ext``
at the first call that needs it (``ImportError`` when it is not built, as
``asp=fast``'s module; :func:`available` says whether it is, without
importing it).

``ASTROVIPER_KERNELS_GPU_ASP_MIN_PIXELS``
    Planes of fewer pixels stay on the CPU (default :data:`DEFAULT_MIN_PIXELS`;
    0 lets every plane use the GPU).
"""

import importlib
import importlib.machinery
import importlib.util
import logging
import threading
from pathlib import Path
from typing import NamedTuple

import numpy as np

from astroviper._kernels import _knobs
from astroviper._kernels.gpu import _runtime

__all__ = [
    "DEFAULT_MIN_PIXELS",
    "DEV_MODULE",
    "MIN_PIXELS_ENV",
    "Kernels",
    "Table",
    "available",
    "check_environment",
    "kernels",
    "min_pixels",
    "prepare",
    "require_device",
    "self_test",
    "slot_sizes",
]

#: The host module of asp=gpu.
DEV_MODULE = "astroviper._kernels.fast.aspclean._aspclean_dev_ext"
#: Planes of fewer pixels stay on the CPU (``_knobs.GPU_FLOORS["asp"]``).
MIN_PIXELS_ENV = _knobs.GPU_FLOORS["asp"]
#: The default floor, 512 x 512 pixels (DESIGN §9; calibrated in step 5).
DEFAULT_MIN_PIXELS = 512 * 512
#: The kernel source (``cuda/asp_exact.cu``) and its prelude.
SOURCE, PRELUDE = "asp_exact", "exact_fp.cuh"
_FLOATS = {np.dtype(np.float32): "float", np.dtype(np.float64): "double"}
_logger = logging.getLogger("astroviper.kernels")
_lock = threading.Lock()
_self_tests = {}  # (device id, dtype) -> None (passed) or the reason it failed


def available():
    """Whether ``_aspclean_dev_ext`` is built (Linux x86-64 builds with the
    fast kernels), found without importing it or the fast module."""
    spec = importlib.util.find_spec("astroviper._kernels.fast")
    if spec is None or not spec.submodule_search_locations:
        return False
    stem = DEV_MODULE.rpartition(".")[2]
    return any(
        (Path(location) / "aspclean" / f"{stem}{suffix}").is_file()
        for location in spec.submodule_search_locations
        for suffix in importlib.machinery.EXTENSION_SUFFIXES
    )


def dev():
    """The host module ``_aspclean_dev_ext``, imported at the first use
    (``ImportError`` when it is not built)."""
    return importlib.import_module(DEV_MODULE)


def min_pixels():
    """``ASTROVIPER_KERNELS_GPU_ASP_MIN_PIXELS``: planes of fewer pixels stay on
    the CPU (default :data:`DEFAULT_MIN_PIXELS`; ``ValueError`` for anything
    but a count >= 0)."""
    return _knobs.floor("asp", DEFAULT_MIN_PIXELS, "pixel")


def check_environment():
    """The checks of ``python -m astroviper._kernels --check``, which touch no
    device: the floor and ``CUPY_GPU_MEMORY_LIMIT`` (``ValueError``), CuPy with
    NVRTC and the CUDA headers (``RuntimeError``), and the host module
    (``ImportError`` when it is not built)."""
    min_pixels()
    _runtime.check_environment()
    dev()


def require_device():
    """The :class:`_runtime.Device` of this process, for asp=gpu: the checks of
    :func:`check_environment`, then the device (``RuntimeError`` when CuPy or a
    CUDA device is missing or the process was forked after its parent opened
    the device)."""
    check_environment()
    return _runtime.require_device()


class Kernels(NamedTuple):
    """The device step's kernels for one residual dtype: CuPy's ``RawKernel``
    objects and their ``CUfunction`` handles (``step_ptr``, ``finish_ptr``)."""

    dtype: np.dtype
    step: object
    finish: object

    @property
    def step_ptr(self):
        return int(self.step.kernel.ptr)

    @property
    def finish_ptr(self):
        return int(self.finish.kernel.ptr)


def names(dtype):
    """The kernels of ``cuda/asp_exact.cu`` for a residual dtype (float32 or
    float64): the step and the finish."""
    return (f"asp_point_step<{_FLOATS[np.dtype(dtype)]}>", "asp_point_finish")


def kernels(device, dtype):
    """The :class:`Kernels` of ``dtype``, compiled by NVRTC after the prelude
    (or loaded from CuPy's cache) at their first use in the process; only the
    dtypes a call needs are compiled (``RuntimeError`` when the source cannot
    be compiled or loaded)."""
    dtype = np.dtype(dtype)
    step, finish = names(dtype)
    functions = device.module(SOURCE, (step, finish), prelude=PRELUDE)
    return Kernels(dtype, functions[step], functions[finish])


def slot_sizes(dtype, ny, nx, box_pixels=None, box_rows=None):
    """The device buffers of one slot (DESIGN §10, D1), in bytes, for planes of
    ``ny`` x ``nx`` pixels of ``dtype`` whose scale-0 box has at most
    ``box_pixels`` pixels (default: the plane's) in at most ``box_rows`` rows
    (default ``ny``): the residual b N, the PSF as doubles 8 N, the box mask
    as bytes, the row partials and the step result."""
    layout = dev()._DEVICE_LAYOUT
    n = int(ny) * int(nx)
    box_pixels = n if box_pixels is None else int(box_pixels)
    box_rows = int(ny) if box_rows is None else int(box_rows)
    return {
        "residual": np.dtype(dtype).itemsize * n,
        "psf": 8 * n,
        "mask": box_pixels,
        "rows": layout["row_bytes"] * box_rows,
        "result": layout["result_bytes"],
    }


class Table:
    """The device table of a call (``aspdev::DeviceTable``): the context, the
    kernels' handles, the floor and the slots, each with a stream, page-locked
    memory for its result and its device buffers from CuPy's pool (sizes from
    :func:`slot_sizes`). As a context manager it is the calling thread's table
    of ``_aspclean_dev_ext`` (``_set_device``) within the block, and the table
    is cleared at its end; :meth:`close` drops the buffers (CuPy's pool keeps
    the blocks until ``pool.free_all_blocks()``).

    ``kernels`` holds the :class:`Kernels` of the dtypes the call needs.
    Raises CuPy's ``OutOfMemoryError`` when a buffer does not fit.
    """

    def __init__(self, device, kernels, sizes, floor=0):
        cp = device.cp
        self.device = device
        self._arrays, self._pinned, self._streams = [], [], []
        handles = {np.dtype(k.dtype): k for k in kernels}
        if not handles or not sizes:
            raise ValueError("a device table needs the kernels of a dtype and a slot")
        with cp.cuda.Device(device.id):
            slots = []
            for size in sizes:
                slot = {}
                for name in ("residual", "psf", "mask", "rows", "result"):
                    buffer = cp.empty(max(int(size[name]), 1), dtype=cp.uint8)
                    self._arrays.append(buffer)
                    slot[name] = int(buffer.data.ptr)
                    slot[f"{name}_bytes"] = int(size[name])
                pinned = cp.cuda.alloc_pinned_memory(int(size["result"]))
                stream = cp.cuda.Stream(non_blocking=True)
                self._pinned.append(pinned)
                self._streams.append(stream)
                slot["pinned"] = int(pinned.ptr)
                slot["stream"] = int(stream.ptr)
                slots.append(slot)
            cp.cuda.runtime.deviceSynchronize()  # the pool's blocks are free of earlier work
            context = int(cp.cuda.driver.ctxGetCurrent())
        any_kernels = next(iter(handles.values()))
        self.table = {
            "context": context,
            "step_float32": _step_ptr(handles, np.float32),
            "step_float64": _step_ptr(handles, np.float64),
            "finish": any_kernels.finish_ptr,
            "floor": int(floor),
            "slots": slots,
        }

    def __enter__(self):
        dev()._set_device(self.table)
        return self

    def __exit__(self, *exc):
        dev()._set_device(None)
        return False

    def close(self):
        """Drop the slots' buffers, streams and page-locked memory."""
        self._arrays, self._pinned, self._streams = [], [], []


def _step_ptr(handles, dtype):
    k = handles.get(np.dtype(dtype))
    return 0 if k is None else k.step_ptr


def _self_test_case(dtype):
    """A plane of 24 x 40 for the self-test: a residual, a PSF, the scale-0
    mask of a box with holes, and two steps that overlap the box partly."""
    rng = np.random.default_rng(461)
    ny, nx = 24, 40
    residual = rng.standard_normal((ny, nx)).astype(dtype)
    psf = rng.standard_normal((ny, nx)).astype(dtype)
    mask = np.zeros((ny, nx))
    box = (3, 2, 30, 20)  # i0, j0, i1, j1
    mask[box[1] : box[3] + 1, box[0] : box[2] + 1] = 1.0
    mask[5:9, 7:12] = 0.0
    positions = np.array([[17, 9], [1, 22]], np.int64)
    factors = np.array([0.37, -1.25])
    return residual, psf, mask, box, positions, factors


def _step_mismatch(r):
    """What differs between the device and the host in a ``_device_step_check``
    result (None: nothing)."""
    if not r["entered"] or r["steps"] != len(r["peak"]) or r["nonfinite_at"] >= 0:
        return f"the plane did not run on the device: {r['entered']=}, {r['steps']=}"
    device, host = r["device_residual"], r["host_residual"]
    if device.tobytes() != host.tobytes():
        return "the residuals differ"
    for name in ("peak", "peak_signed", "max_abs", "pos_i", "pos_j"):
        if r[name].tobytes() != r[f"host_{name}"].tobytes():
            return f"{name} differs"
    lo, hi = r["sum"] - r["radius"], r["sum"] + r["radius"]
    if not np.all((lo <= r["host_sum"]) & (r["host_sum"] <= hi)):
        return "the host's sum of squares is outside the device sum's radius"
    return None


def self_test(device, dtype):
    """None when one call of two device steps of ``dtype`` on a small plane
    (the driver's entry points, the context, two launches per step and the
    copy of the result) gives the host step's bits; else the reason, logged
    once as a warning: asp=gpu then runs that dtype's calls on the CPU. Done
    once per process and dtype."""
    dtype = np.dtype(dtype)
    key = (device.id, dtype)
    with _lock:
        if key in _self_tests:
            return _self_tests[key]
        reason = _run_self_test(device, dtype)
        _self_tests[key] = reason
    if reason is not None:
        _logger.warning(
            "asp=gpu: the device self-test failed for %s (%s): these calls run on the CPU",
            dtype,
            reason,
        )
    return reason


def _run_self_test(device, dtype):
    residual, psf, mask, box, positions, factors = _self_test_case(dtype)
    table = None
    try:
        k = kernels(device, dtype)
        ny, nx = residual.shape
        table = Table(device, [k], [slot_sizes(dtype, ny, nx)])
        with table:
            r = dev()._device_step_check(residual, psf, mask, box, positions, factors)
        return _step_mismatch(r)
    except (RuntimeError, *device.errors) as e:  # the driver, a launch or a copy failed
        return f"{type(e).__name__}: {e}"
    finally:
        if table is not None:
            table.close()


def prepare(device, dtype):
    """The :class:`Kernels` of ``dtype`` (:func:`kernels`), or None when their
    self-test failed (:func:`self_test`)."""
    k = kernels(device, dtype)
    return None if self_test(device, dtype) is not None else k
