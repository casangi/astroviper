"""
GPU Asp (Coral) model update, ``ASTROVIPER_KERNELS=asp=gpu`` (stage 1): the
Hogbom-mode iterations of the fast Asp model update (``asp=fast``) run on the
GPU, bit for bit the reference (``deconvolvers.aspclean``).

``clean`` and ``clean_cube`` take the reference's arguments and give its
results: the residual and the model, updated in place, and every value of the
returned dict (the counts, components, residual-shaped fits and the per-plane
arrays) have the reference's bits, and so ``asp=fast``'s, at any thread count;
only the wall times in ``timing`` differ.

The host side is ``_aspclean_dev_ext``: the fast module's C++ sources compiled
again with their device sites (``_kernels/fast/aspclean``, ``ASP_DEVICE``), so
that the fast kernel's own control flow drives every iteration. While a plane
is in a Hogbom run, from the run's second point update on, its residual stays
on the GPU: each iteration's point update, the masked extrema of the scale-0
box and its sum of squares are one device step (``cuda/asp_exact.cu``,
launched from C++ through the CUDA driver that CuPy has loaded), and only 64
bytes come back. The extrema are exact; the sum is a tree sum with a
certified radius, read only by the divergence test, which decides as the
reference does or replays the plane on the host from a copy of its residual
and model taken at its first write (see ``include/asp_device.hpp``). Any
other access to the residual (a search of more scales, a scale update, the
end of the model update) brings it back to the host first.

A call holds the device for its whole run (``_runtime.claim``: a call made
while another holds it runs on the CPU, ``reason="device_busy"``). It gives
the host module a device table (:class:`Table`): W slots, W = the planes a
call cleans at once that may use the device (one for ``clean``; for
``clean_cube`` its workers, min(processing_function_threads, planes), and no
more than the planes that have at least the floor of pixels, a budget and a
search box), each of D1 = b N + 8 N + nb + 48 bh + 64 bytes of CuPy's pool
(:func:`slot_sizes`; one PSF buffer for all when the planes share one PSF
plane), cut to what fits, a stream each. A plane takes a free slot at its
first entry and returns it at its end; a plane that finds none stays on the
host. The call frees its buffers and the pool's cached blocks at its end.

Each call takes one path, reported to the kernel switch for its trace line:

``"gpu"``
    A plane of the call ran device steps (``device_iterations > 0``).
``"routed"``
    ``asp=fast`` ran the call (bit for bit the same), with ``reason``:
    ``"arguments"`` (an argument of another form than production passes: an
    array subclass, a scalar that is not a Python or NumPy number, an unknown
    keyword, arrays that share memory, or a call the binding rejects),
    ``"min_pixels"`` (planes under the floor), ``"device_busy"``,
    ``"self_test"`` (the first-call self-test of the dtype failed),
    ``"no_slot"`` (no slot fits the device memory), or ``"no_device_run"``:
    the call had a table, but no plane reached a Hogbom run's second point
    update (INTEGRATION P5).
``"declined"``
    The reference ran it, by the fast module's decline rule.

The trace line of a call that had a table also has ``init_s`` (the first use
of CUDA, the kernels' compile or load and their self-test; about 0 later),
``device_s`` (the table's buffers, the uploads, device steps and downloads,
the steps summed over the planes), ``versions``, ``slots`` (W),
``device_planes``, ``device_runs`` (entries), ``device_iterations``,
``replays`` and ``replay_reasons`` (``uncertain``, ``nonfinite``,
``device_failure``), and ``upload_s``, ``step_s``, ``download_s``.

This module also holds what the device side needs: the environment checks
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
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from astroviper._kernels import _knobs
from astroviper._kernels._switch import impl, report_path
from astroviper._kernels.gpu import _runtime
from astroviper._kernels.gpu.hogbom import _bool, _float, _int

__all__ = [
    "DECLINED",
    "DEFAULT_MIN_PIXELS",
    "DEV_MODULE",
    "GPU",
    "MIN_PIXELS_ENV",
    "ROUTED",
    "Kernels",
    "Table",
    "available",
    "check_environment",
    "clean",
    "clean_cube",
    "kernels",
    "min_pixels",
    "prepare",
    "require_device",
    "self_test",
    "slot_sizes",
]

#: The paths of a call (see the module docstring).
GPU, ROUTED, DECLINED = "gpu", "routed", "declined"
#: The reasons of a routed call (the trace's ``reason``).
ARGUMENTS, MIN_PIXELS, NO_SLOT, SELF_TEST = (
    "arguments",
    "min_pixels",
    "no_slot",
    "self_test",
)
NO_DEVICE_RUN, DEVICE_BUSY = "no_device_run", _runtime.DEVICE_BUSY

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
    :func:`slot_sizes`; with ``shared_psf`` the slots share one PSF buffer,
    for a call whose planes share one PSF plane). As a context manager it is
    the calling thread's table of ``_aspclean_dev_ext`` (``_set_device``)
    within the block, and the table is cleared at its end; :meth:`close`
    drops the buffers (CuPy's pool keeps the blocks until
    ``pool.free_all_blocks()``).

    ``kernels`` holds the :class:`Kernels` of the dtypes the call needs.
    Raises CuPy's ``OutOfMemoryError`` when a buffer does not fit.
    """

    def __init__(self, device, kernels, sizes, floor=0, shared_psf=False):
        cp = device.cp
        self.device = device
        self._arrays, self._pinned, self._streams = [], [], []
        handles = {np.dtype(k.dtype): k for k in kernels}
        if not handles or not sizes:
            raise ValueError("a device table needs the kernels of a dtype and a slot")
        if shared_psf and len({int(size["psf"]) for size in sizes}) != 1:
            raise ValueError("a shared PSF needs one PSF size in every slot")
        with cp.cuda.Device(device.id):
            slots = []
            shared = None  # the shared PSF buffer's address
            for size in sizes:
                slot = {}
                for name in ("residual", "psf", "mask", "rows", "result"):
                    if name == "psf" and shared is not None:
                        slot[name] = shared
                    else:
                        buffer = cp.empty(max(int(size[name]), 1), dtype=cp.uint8)
                        self._arrays.append(buffer)
                        slot[name] = int(buffer.data.ptr)
                        if name == "psf" and shared_psf:
                            shared = slot[name]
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
            "shared_psf": bool(shared_psf),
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


# ---------------------------------------------------------------------------------------------- the entries
def clean(*args, **kwargs):
    """``clean`` of the reference, with the same arguments and results.

    Cleans the plane in place, its Hogbom runs on the GPU (see the module
    docstring), bit for bit the reference; the binding raises the reference's
    exceptions."""
    return _call("clean", args, kwargs)


def clean_cube(*args, **kwargs):
    """``clean_cube`` of the reference, with the same arguments and results;
    see :func:`clean`."""
    return _call("clean_cube", args, kwargs)


_INT_MAX = 2**31 - 1
_INT32 = np.dtype(np.intc)
_ARRAY = "array"
_CONVERT = {int: _int, float: _float, bool: _bool}
#: The reference binding's parameters of each entry, in order, with their
#: kind (a C++ scalar type, or an array) and default (None: required).
_PARAMETERS = {
    "clean": {
        "residual": (_ARRAY, None),
        "psf": (_ARRAY, None),
        "model": (_ARRAY, None),
        "mask": (_ARRAY, ()),
        "gain": (float, 0.1),
        "threshold_per_cycle": (float, 0.0),
        "max_iter_per_cycle_updated": (int, 100),
        "asp_fused_threshold": (float, 0.0),
        "asp_psf_width": (float, -1.0),
        "asp_largest_scale": (int, -1),
        "asp_stop_point_mode": (int, -1),
        "asp_scale_normalization_method": (int, 1),
        "verbose": (bool, False),
        "max_iter_divergence": (int, -1),
        "divergence_rms_factor": (float, 1.0),
        "divergence_peak_factor": (float, 1.0),
        "processing_function_threads": (int, 1),
        "asp_stop_after_hogbom_run": (bool, False),
        "asp_scale_significance": (bool, False),
        "asp_significance": (float, 0.0),
        "record_components": (bool, False),
        "asp_residual_components": (bool, False),
        "asp_residual_component_noise_floor": (float, 2.0),
        "asp_residual_component_min_fraction": (float, 0.3),
        "asp_residual_component_max_epsilon_fraction": (float, 10.0),
        "asp_residual_component_switch_factor": (float, 1.0),
        "asp_residual_component_floor_at_threshold": (bool, True),
        "asp_residual_component_positive_only": (bool, False),
        "asp_significance_gain": (float, 0.0),
        "asp_no_change_tolerance": (float, 0.0),
        "record_iteration_history": (bool, False),
        "asp_min_mask_coverage": (float, 0.995),
    },
    "clean_cube": {
        "residual": (_ARRAY, None),
        "psf": (_ARRAY, None),
        "model": (_ARRAY, None),
        "mask": (_ARRAY, ()),
        "gain": (float, 0.1),
        "threshold_per_cycle": (_ARRAY, ()),
        "max_iter_per_cycle_updated": (_ARRAY, ()),
        "asp_fused_threshold": (float, 0.0),
        "asp_psf_width": (float, -1.0),
        "asp_largest_scale": (int, -1),
        "asp_stop_point_mode": (int, -1),
        "asp_scale_normalization_method": (int, 1),
        "processing_function_threads": (int, 1),
        "max_iter_divergence": (int, -1),
        "divergence_rms_factor": (float, 1.0),
        "divergence_peak_factor": (float, 1.0),
        "asp_stop_after_hogbom_run": (bool, False),
        "asp_scale_significance": (bool, False),
        "asp_significance": (float, 0.0),
        "asp_residual_components": (bool, False),
        "asp_residual_component_noise_floor": (float, 2.0),
        "asp_residual_component_min_fraction": (float, 0.3),
        "asp_residual_component_max_epsilon_fraction": (float, 10.0),
        "asp_residual_component_switch_factor": (float, 1.0),
        "asp_residual_component_floor_at_threshold": (bool, True),
        "asp_residual_component_positive_only": (bool, False),
        "asp_significance_gain": (float, 0.0),
        "asp_no_change_tolerance": (float, 0.0),
        "record_iteration_history": (bool, False),
        "asp_min_mask_coverage": (float, 0.995),
    },
}


class _Call(NamedTuple):
    """A call's arguments, as far as the device side needs them."""

    entry: str
    dtype: np.dtype
    shape: tuple  # (planes, ny, nx)
    mask: np.ndarray | None  # (planes, ny, nx), or None (no mask)
    max_iter: np.ndarray  # per plane
    workers: int  # the planes cleaned at once (the cube driver's threads)
    one_psf: bool  # every plane has the same PSF plane


def _array(a, dtype, shape, writeable):
    """The binding's check_array, as a predicate (any address: the binding
    copies a misaligned residual or model)."""
    return (
        a.dtype == dtype
        and a.flags.c_contiguous
        and (a.flags.writeable or not writeable)
        and a.shape == shape
    )


def _bind(entry, args, kwargs):
    """The call as the device side sees it, or None for every call that the
    binding would not run exactly as given or that is not in the forms
    production passes (see the module docstring): those run on ``asp=fast``,
    which converts and checks them as the reference does."""
    parameters = _PARAMETERS[entry]
    names = tuple(parameters)
    if len(args) > len(names):
        return None
    bound = dict(zip(names, args, strict=False))
    for name, value in kwargs.items():
        if name not in parameters or name in bound:
            return None
        bound[name] = value
    if any(name not in bound for name in names[:3]):
        return None
    values = {}
    for name, (kind, default) in parameters.items():
        value = bound.get(name, default)
        if kind is _ARRAY:
            if name in bound and type(value) is not np.ndarray:
                return None
        else:
            values[name] = _CONVERT[kind](value)
            if values[name] is None:
                return None
    residual, psf, model = bound["residual"], bound["psf"], bound["model"]
    dtype = residual.dtype
    if dtype not in _FLOATS or residual.ndim != (2 if entry == "clean" else 5):
        return None
    shape = residual.shape
    if 0 in shape or max(shape) > _INT_MAX:
        return None  # no plane, or planes without pixels: nothing for the device
    if not (_array(residual, dtype, shape, True) and _array(model, dtype, shape, True)):
        return None
    ny, nx = shape[-2:]
    planes = int(np.prod(shape[:-2]))
    if planes > _INT_MAX or psf.dtype != dtype or psf.ndim != residual.ndim:
        return None
    if entry == "clean":
        psf_planes = 1
        if psf.shape != shape or not psf.flags.c_contiguous:
            return None
        max_iter = np.array([values["max_iter_per_cycle_updated"]])
        arrays = [residual, model, psf]
    else:
        if psf.shape[:2] != shape[:2] or psf.shape[2] not in (shape[2], 1):
            return None
        if psf.shape[3:] != shape[3:] or not psf.flags.c_contiguous:
            return None
        psf_planes = int(np.prod(psf.shape[:3]))
        threshold = bound.get("threshold_per_cycle")
        limits = bound.get("max_iter_per_cycle_updated")
        if threshold is None or limits is None:
            return None
        if not (
            _array(threshold, np.dtype(np.float64), shape[:3], False)
            and _array(limits, _INT32, shape[:3], False)
        ):
            return None
        max_iter = limits.ravel()
        arrays = [residual, model, psf, threshold, limits]
    mask = bound.get("mask")
    if mask is not None:
        if mask.size == 0:
            mask = None
        elif not _array(mask, dtype, shape, False):
            return None
        else:
            arrays.append(mask)
    # Arrays the call writes may share no memory with another argument.
    for i in (0, 1):
        if any(
            j != i and np.may_share_memory(arrays[i], a) for j, a in enumerate(arrays)
        ):
            return None
    threads = values["processing_function_threads"]
    workers = 1 if entry == "clean" else max(1, min(threads, planes))
    return _Call(
        entry,
        dtype,
        (planes, ny, nx),
        None if mask is None else mask.reshape(planes, ny, nx),
        max_iter,
        workers,
        psf_planes == 1,
    )


def _boxes(call):
    """``(rows, pixels)`` of the scale-0 search box of each plane that may use
    the device: one with a budget and a box. The box is the bounding box of
    the mask above 0.99 (compared as doubles, as the kernel compares it), the
    whole plane without a mask."""
    planes, ny, nx = call.shape
    boxes = []
    for p in range(planes):
        if call.max_iter[p] <= 0:
            continue
        if call.mask is None:
            boxes.append((ny, ny * nx))
            continue
        search = np.greater(call.mask[p], np.float64(0.99))
        rows = np.flatnonzero(search.any(axis=1))
        if rows.size == 0:
            continue
        columns = np.flatnonzero(search.any(axis=0))
        height, width = int(rows[-1] - rows[0] + 1), int(columns[-1] - columns[0] + 1)
        boxes.append((height, height * width))
    return boxes


class _Layout(NamedTuple):
    """The slots of a call: their number (W), the sizes of each one's buffers
    and whether they share one PSF buffer."""

    slots: int
    sizes: dict
    shared_psf: bool


def _layout(device, call, boxes):
    """The call's :class:`_Layout`: W = min(the planes cleaned at once, the
    planes that may use the device) slots of D1 bytes (:func:`slot_sizes`, for
    the largest box), cut to what the device memory holds (after
    :meth:`_runtime.Device.reclaim` when it does not hold them all); None when
    not one fits."""
    _, ny, nx = call.shape
    wanted = min(call.workers, len(boxes))
    sizes = slot_sizes(
        call.dtype,
        ny,
        nx,
        box_pixels=max(b[1] for b in boxes),
        box_rows=max(b[0] for b in boxes),
    )
    total = sum(sizes.values())

    def needed(w):
        shared = call.one_psf and w > 1
        return w * total - (w - 1) * sizes["psf"] if shared else w * total

    available, _ = device.available()
    if needed(wanted) > available:
        device.reclaim()
        available, _ = device.available()
    w = wanted
    while w > 0 and needed(w) > available:
        w -= 1
    if w == 0:
        return None
    return _Layout(w, sizes, call.one_psf and w > 1)


def _routed(entry, args, kwargs, reason):
    """The call run by ``asp=fast`` (which declines what it declines)."""
    report_path("asp", ROUTED, reason=reason)
    return impl("asp", entry, "fast")(*args, **kwargs)


def _call(entry, args, kwargs):
    floor = min_pixels()
    call = _bind(entry, args, kwargs)
    if call is None:
        return _routed(entry, args, kwargs, ARGUMENTS)
    _, ny, nx = call.shape
    if ny * nx < floor:
        return _routed(entry, args, kwargs, MIN_PIXELS)
    boxes = _boxes(call)
    if not boxes:
        return _routed(entry, args, kwargs, NO_DEVICE_RUN)
    t0 = time.perf_counter()
    device = require_device()
    with _runtime.claim(device, "asp") as held:
        if not held:
            reason = DEVICE_BUSY
        else:
            k = prepare(
                device, call.dtype
            )  # before the call's table: the self-test sets its own
            init_s = time.perf_counter() - t0
            layout = None if k is None else _layout(device, call, boxes)
            if k is None:
                reason = SELF_TEST
            elif layout is None:
                reason = NO_SLOT
            else:
                t1 = time.perf_counter()
                try:
                    table = Table(
                        device,
                        [k],
                        [layout.sizes] * layout.slots,
                        floor,
                        layout.shared_psf,
                    )
                except device.cp.cuda.memory.OutOfMemoryError:
                    device.pool.free_all_blocks()
                    reason = NO_SLOT
                else:
                    setup_s = time.perf_counter() - t1
                    return _run(
                        device, table, layout, init_s, setup_s, entry, args, kwargs
                    )
    return _routed(entry, args, kwargs, reason)


def _run(device, table, layout, init_s, setup_s, entry, args, kwargs):
    """The call on the host module with ``table`` set, then the table's
    buffers and the pool's cached blocks freed, and the trace reported (the
    path by INTEGRATION P5: ``"gpu"`` when a plane ran device steps)."""
    stats = None
    try:
        with table:
            try:
                return getattr(dev(), entry)(*args, **kwargs)
            finally:
                stats = dev()._take_device_stats()
    finally:
        t0 = time.perf_counter()
        table.close()
        device.pool.free_all_blocks()
        free_s = time.perf_counter() - t0
        if stats is not None and not stats["declined"]:
            moved = stats["upload_s"] + stats["step_s"] + stats["download_s"]
            fields = {
                "init_s": init_s,
                "device_s": setup_s + moved + free_s,
                "versions": device.versions,
                "slots": layout.slots,
                "device_planes": stats["planes"],
                "device_runs": stats["runs"],
                "device_iterations": stats["iterations"],
                "replays": stats["replays"],
                "replay_reasons": stats["replay_reasons"],
                "upload_s": stats["upload_s"],
                "step_s": stats["step_s"],
                "download_s": stats["download_s"],
            }
            if stats["iterations"] > 0:
                report_path("asp", GPU, **fields)
            else:
                report_path("asp", ROUTED, reason=NO_DEVICE_RUN, **fields)
