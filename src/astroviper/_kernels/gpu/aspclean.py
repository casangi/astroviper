"""
GPU Asp (Coral) model update, ``kernels="asp=gpu"``: the Hogbom-mode
iterations of the fast Asp model update (``asp=fast``) and, by its placement
table, FFT passes of the model update (stage 2, below) run on the GPU, bit
for bit the reference (``model_update.deconvolvers.aspclean``).

The contract. ``clean`` and ``clean_cube`` take the reference's arguments,
with its defaults, checks and exceptions (type and message), and give its
results: the residual and the model, updated in place, and every value of the
returned dict (the counts, stop codes, components, residual-shaped fits, the
iteration history and the per-plane arrays) have the reference's bits, and so
``asp=fast``'s, at any ``processing_function_threads``, slot assignment and
launch configuration; only the wall times in ``timing`` differ. Every path
below keeps it: a call the GPU does not run, or runs only in part, runs on the
CPU with the same bits. The only exceptions that are not the reference's are
those of an environment that cannot run a call on the GPU (see Errors).

The host side is ``_aspclean_dev_ext``: the fast module's C++ sources compiled
again with their device sites (``_kernels/fast/aspclean``, ``ASP_DEVICE``), so
that the fast kernel's own control flow drives every iteration. While a plane
is in a Hogbom run, from the run's second point update on (from its first,
with a stage-2 pass placed, when the GPU already holds a valid copy of the
residual), its residual stays on the GPU: each iteration's point update, the
masked extrema of the scale-0 box and its sum of squares are one device step
(``cuda/asp_exact.cu``, launched from C++ through the CUDA driver that CuPy
has loaded), and only 64 bytes come back. The extrema are exact; the sum is a tree sum with a
certified radius, read only by the divergence test, which decides as the
reference does or replays the plane on the host from a copy of its residual
and model taken at its first write (see ``include/asp_device.hpp``). Any
other access to the residual (a search of more scales, a scale update, the
end of the model update) brings it back to the host first.

Stage 2 (DESIGN §6): the FFT passes of the fast cleaner
can run on the GPU too, through the exact pocketfft port (``cuda/pocketfft_exact.cu``,
pocketfft's own plans: the bits of the header the reference transforms with)
driven from C++ (``src/asp_gpu_exec.cpp``) on the plane's slot:

``"psf"``
    The padded PSF spectrum of the setup (rfft2_half of the padded grid,
    good_fft_size((3 n + 1) / 2) a side, that holds the PSF at its origin),
    kept in the slot; the host's copy is made only when a host pass reads it
    (a scale update, the residual phase's write-back, the objective's padded
    branch).
``"masks"``
    The scale masks s >= 1 of the setup (the convolution of the mask with each
    initial scale on the mask's rows, its threshold, the borders and each
    scale's box), kept in the slot as bytes; the host makes the scale-0 mask
    (their mask test), and those of the other scales only when its search of
    the scales reads them.

and the passes on the residual, which run on the residual's device copy in the
slot (uploaded when that copy is stale; the PSF goes up at the plane's first
device step and the box mask at its first device step or measure, so that a
plane whose passes only read the residual moves neither):

``"noise"``
    The noise samples of the residual's convolutions with the initial scales
    (``estimateScaleNoise``: the same pixels in the same order), downloaded;
    the host keeps the scale-0 samples and takes the medians.
``"search"``
    The search of the scales s >= 1 (``searchScales``: each convolution's rows
    on its box, with each row's extrema on its scale mask, merged by the host
    in row order); the scale masks are the ``"masks"`` pass's, or the host's
    uploaded once. The scale-0 search is the device's last measure or step
    (the same values: the box's extrema) when the device holds the residual and
    peakResidualMasked took that measure; else the host's, the residual brought
    back first.
``"scale_update"``
    A scale component's update (``scaleUpdate``: its spectrum times the padded
    PSF spectrum, the c2r of the image rows, then the residual and model
    updates) on the residual and the model in the slot, whose host copies are
    then stale; the PSF spectrum is the ``"psf"`` pass's, or the host's
    uploaded once. A measure follows (the step kernel without a point update:
    the box's extrema and its sum of squares with its radius, the stage-1
    contract), and the bounding-box sum of squares, which only the switch
    tests read, is made exact when they read it (the device's rows of the
    mask's bounding box come down for the serial sum: ``lazy_sums``). Any host
    access to the residual or the model (a fit's objective, a point update on
    the host, the residual-shaped phase, the end of the model update) brings
    its copy back first.
``"residual_phase"``
    The box convolutions of the residual-shaped components
    (residualComponentPhase's convolve: a component or a derivative of it on
    the scale-0 box's grid, good_fft_size(2 b - 1) a side, times the PSF
    cutout's spectrum, which goes up once per phase); every other line of the phase
    (the components with their tanh, the misfits, the Jacobian's scaling,
    every sum and the fit) stays the host's.
``"padded_convolve"``
    The residual-shaped phase's write-back (its components' sum on the padded
    grid times the padded PSF spectrum, the c2r of the image rows, the residual
    update) on the residual in the slot, whose host copy is then stale; a
    measure follows, as after a device scale update. The model's write-back
    stays the host's.
``"objective"``
    The transforms of each evaluation of a fit's objective (the products of the
    Gaussian's 1-D spectra with the PSF spectrum of its grid, the c2r of the
    rows and columns the sum reads), whose two outputs come down for the
    host's sum; the cutout spectra (the host's) go up once per grid into the
    slot's cache (``cutouts``), the padded one is the ``"psf"`` pass's or the
    host's.

Each pass is placed per call (:data:`PLACEMENT`, the placement table: per pass
the least grid pixel count from which it runs on the device, None for the host
at any size; set from the stage-2 benchmarks, B4),
and a pass whose grid the engine does not support (Bluestein or a factor above
11), whose slot buffers are missing or too small, or whose plane has no slot,
runs on the host: never an error, the same bits. A plane takes its slot at its
first device pass or its first write, whichever comes first. The residual (and
the model, from the later stage-2 passes on) has a host and a device copy,
each valid or stale; a copy moves only to a side whose copy is stale.

:func:`bind` gives the entries with test options (``_place``, the placement of
a call: ``"auto"`` the table, ``"host"`` every pass on the host, ``"all"``
every pass on the device, or one pass on the device; ``_table_failures``, the
tables a call tries that fail as an exhausted pool fails); the module's own
entries are ``bind``'s defaults.

A call holds the device for its whole run (``_runtime.claim``: a call made
while another holds it runs on the CPU, ``reason="device_busy"``). It gives
the host module a device table (:class:`Table`): W slots, W = the planes a
call cleans at once that may use the device (one for ``clean``; for
``clean_cube`` its workers, min(processing_function_threads, n_planes_at_once,
planes), and no more than the planes that have at least ``gpu_min_size``
pixels, a budget and a search box; :func:`n_slots` tells them before a call),
each of
D1 = b N + 8 N + nb + 48 bh + 64 bytes of CuPy's pool
(:func:`slot_sizes`; one PSF buffer for all when the planes share one PSF
plane), cut to what fits, a stream each; with passes placed, each slot has
D2 = D1 + the placed passes' buffers too (:func:`slot_sizes`: the model b N,
the padded PSF spectrum 16 hp py, the scale masks' bytes, the noise samples'
indices (8 bytes each), the cutout spectra, and an arena for the passes' image
and spectrum buffers, their inputs and outputs, tables and the global rows'
work 16 n B), cut first by D2 and, when not one D2 slot fits, by the D2 of
the placed passes but those of the largest arenas, dropped one at a time (the
residual phase's first at a whole-plane box), down to D1 with every pass on
the host. ``clean_cube`` then cleans at most W planes at once, so each of them
has a slot: a plane without one needs the host memory of ``asp=fast``, and
more time than its turn on the device takes. A plane takes its slot at its
first device pass or its first write (with its replay snapshot, 2 b N bytes of
host memory, at its first write) and returns it at its end. The call frees its
buffers and the pool's cached blocks at its end.

Each call takes one path, reported to the kernel switch for its trace line:

``"gpu"``
    A plane of the call ran device steps (``device_iterations > 0``) or a
    device pass (``device_passes``).
``"routed"``
    ``asp=fast`` ran the call (bit for bit the same), with ``reason``, in the
    order they are tested:

    ``"arguments"``
        An argument of another form than production passes (an array
        subclass, a scalar that is not a Python or NumPy number, an unknown or
        repeated keyword, a missing array, arrays that share memory, the model
        being the residual among them) or a call the binding would reject
        (another dtype, shape or layout): ``asp=fast`` converts, checks and
        raises as the reference does.
    ``"history"``, ``"stop_after_hogbom"``, ``"fused_threshold"``
        ``record_iteration_history=True`` and ``asp_stop_after_hogbom_run=True``
        read an exact sum of squares at every iteration or at the end of each
        Hogbom run, and a negative ``asp_fused_threshold`` has no Hogbom runs.
    ``"min_pixels"``
        The planes have fewer pixels than ``gpu_min_size``.
    ``"no_device_run"``
        No plane has a budget and a search region; or the call had a device
        table, but no plane reached a Hogbom run's second point update
        (INTEGRATION P5: most small scenes).
    ``"device_failed"``
        A device failure in an earlier call of the process (see Errors).
    ``"fp_state"``
        The calling thread's floating-point state is not the default one
        (MXCSR flush-to-zero, denormals-are-zero or directed rounding), which
        the device does not have and ``asp=fast`` takes over
        (see ``astroviper._kernels.fast.aspclean``).
    ``"device_busy"``
        Another call holds the device (``_runtime.claim``: a call does not wait).
    ``"self_test"``
        The first-call self-test of the dtype failed (logged once).
    ``"no_slot"``
        Not one slot fits in the device memory that is free and allowed
        (``gpu_memory_limit``), even after ``_runtime.Device.reclaim``, or
        CuPy's pool cannot hold the table of any layout the call tries (each
        pass set in its order, down to D1; logged once, with the size of the
        last slot tried).
``"declined"``
    The reference ran it, by the fast module's decline rule (a value that is
    not finite or of magnitude 2^64 or more in the PSF, the model or the
    searched residual, or a model that overlaps the residual), which the
    binding shared with ``asp=fast`` applies and reports.

The trace line of a call that had a table also has ``init_s`` (the first use
of CUDA, the kernels' compile or load and their self-test; about 0 later),
``device_s`` (the table's buffers, the uploads, device steps, downloads and
device passes, summed over the planes, each second once), ``versions``, ``slots`` (W),
``device_planes``, ``device_runs`` (entries), ``device_iterations``,
``snapshots`` (the planes that took a slot and their replay snapshot),
``replays`` and ``replay_reasons`` (``uncertain``, ``nonfinite``,
``device_failure``), and ``upload_s``, ``step_s``, ``download_s``; and stage
2's ``device_passes`` (the passes run on the device, by pass, counted over the
planes; ``{}`` for none), ``pass_s`` (their seconds, but for the uploads,
measures and downloads inside them, which ``upload_s``, ``step_s`` and
``download_s`` count), ``upload_bytes``,
``download_bytes`` (every copy to and from the device) and ``lazy_sums`` (the
bounding-box sums made exact from the device's rows).

Errors. A call that would run on the GPU (one that none of the routes above
takes before the device is needed) raises, before it writes anything:
``RuntimeError`` when CuPy, NVRTC and the CUDA headers, or a CUDA device are
missing, when the process was forked after its parent had opened the device,
when the CUDA driver is not loaded or the kernels do not compile;
``ImportError`` when ``_aspclean_dev_ext`` is not built. An invalid option
raises ``TypeError`` or ``ValueError`` from :func:`bind`. A
device failure during a call (a CUDA call that fails) replays that plane on
the CPU from its snapshot, the call's later planes stay on the host and the
call completes with the reference's bits; a warning is logged once, and the
process's later calls are routed (``"device_failed"``). Any other exception
is the reference's, raised by the binding with its message (a dtype, shape or
layout the binding refuses, a refused control).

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

The options are those of :func:`bind`, which ``kernels`` gives
(``kernels["gpu_min_size"]["asp"]``, ``kernels["gpu_memory_limit"]``):
``gpu_min_size``, the pixels of a plane below which a call runs with
``asp=fast`` (default :data:`DEFAULT_MIN_SIZE`; 0 lets every plane use the
GPU), and ``gpu_memory_limit``. ``_force``, for tests only, forces the
fallbacks of the device mode (``include/asp_device.hpp``'s ``TestKnobs``).
"""

import functools
import importlib
import importlib.machinery
import importlib.util
import logging
import threading
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from astroviper._kernels._switch import impl, report_path
from astroviper._kernels.gpu import _runtime
from astroviper._kernels.gpu.hogbom import _bool, _count, _float, _int

__all__ = [
    "DECLINED",
    "DEFAULT_MIN_SIZE",
    "DEV_MODULE",
    "GPU",
    "PASSES",
    "PLACEMENT",
    "ROUTED",
    "Kernels",
    "Stage2",
    "Table",
    "available",
    "bind",
    "check_environment",
    "clean",
    "clean_cube",
    "kernels",
    "n_slots",
    "prepare",
    "require_device",
    "self_test",
    "slot_sizes",
    "stage2_kernels",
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
HISTORY, STOP_AFTER_HOGBOM, FUSED_THRESHOLD = (
    "history",
    "stop_after_hogbom",
    "fused_threshold",
)
DEVICE_FAILED, FP_STATE = "device_failed", "fp_state"

#: The host module of asp=gpu.
DEV_MODULE = "astroviper._kernels.fast.aspclean._aspclean_dev_ext"
#: The default of ``gpu_min_size``, in pixels per plane (calls whose planes have
#: fewer run on the CPU): 128 x 128 pixels, the smallest of the central cuts of
#: the Cygnus A plane (128^2 to 2048^2) measured, on every one of which asp=gpu
#: was faster than asp=fast (x1.2 at 128^2, x6.5 at 512^2; DESIGN §9 estimated
#: 512^2).
DEFAULT_MIN_SIZE = 128 * 128
#: The kernel source (``cuda/asp_exact.cu``) and its prelude.
SOURCE, PRELUDE = "asp_exact", "exact_fp.cuh"
#: Stage 2's device passes, in the order a plane meets them (DESIGN §6.2: the
#: setup passes, then the passes on the residual).
PASSES = (
    "psf",
    "masks",
    "noise",
    "search",
    "scale_update",
    "residual_phase",
    "padded_convolve",
    "objective",
)
#: The placement table: per pass, the least grid pixel count from which a call
#: places it on the device (the padded grid of "psf", "scale_update" and
#: "padded_convolve", the scale-0 box's grid of "residual_phase", each
#: evaluation's grid of "objective", the image of the others), or None for the
#: host at any size. Set from the stage-2 benchmarks (B4: each pass on the
#: device against the host, alone and within this table, on the production
#: scenes: Cygnus A 4000^2 and its 256^2-2048^2 cuts, HL Tau 2048^2; a pass
#: stays on the host below the least grid at which it measured a gain of at
#: least x1.1, DESIGN §6.2; the setup passes, whose output only device
#: passes read, from the grids of those that read it).
PLACEMENT = {
    "psf": 3072 * 3072,
    "masks": 2048 * 2048,
    "noise": 2048 * 2048,
    "search": 2048 * 2048,
    "scale_update": 3072 * 3072,
    "residual_phase": 512 * 512,
    "padded_convolve": 3072 * 3072,
    "objective": 128 * 128,
}
#: The exact pocketfft port (stage 2's engine), its zero-row test, and the
#: global row layout's block size (pocketfft_exact_driver's launches).
FFT_SOURCE, ZERO_ROWS_KERNEL, ROW_THREADS = (
    "pocketfft_exact",
    "pocketfft_zero_rows",
    256,
)
#: The row engine's shared-layout limit without a device (pocketfft_plans'
#: kRowSharedBytes, the RTX 3090's 99 KiB).
ROW_SHARED_BYTES = 101376
#: The places of a call (``bind``'s ``_place``): the table, none, every pass
#: on the device, or one pass.
_PLACES = ("auto", "host", "all", *PASSES)
_FLOATS = {np.dtype(np.float32): "float", np.dtype(np.float64): "double"}
_logger = logging.getLogger("astroviper.kernels")
_lock = threading.Lock()
_self_tests = {}  # (device id, dtype) -> None (passed) or the reason it failed
_failure = (
    None  # an earlier call's device failure (its message): later calls are routed
)
_warned = set()  # the warnings logged once (their keys)
_reports = threading.local()  # .value = (path, fields): this thread's last report


def available():
    """Whether ``_aspclean_dev_ext`` is built (Linux x86-64 and aarch64 builds
    with the fast kernels), found without importing it or the fast module."""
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
    try:
        return importlib.import_module(DEV_MODULE)
    except ModuleNotFoundError as e:
        # Not built: the module is missing, or the fast build is and the
        # package that holds the module fails first, on its fast module.
        package = DEV_MODULE.rpartition(".")[0]
        if e.name not in (DEV_MODULE, f"{package}._aspclean_fast_ext"):
            raise
        raise ImportError(
            f"asp=gpu needs {DEV_MODULE}, which is built with the fast kernels "
            "on Linux x86-64 and aarch64 (not in this installation)",
            name=DEV_MODULE,
        ) from e


def check_environment():
    """The checks of ``python -m astroviper._kernels --check``, which touch no
    device: CuPy with NVRTC and the CUDA headers (``RuntimeError``), and the
    host module (``ImportError`` when it is not built)."""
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


class Stage2(NamedTuple):
    """Stage 2's kernels (:func:`stage2_kernels`): CuPy's ``RawKernel`` objects
    by name expression, the global row kernels' resident blocks at
    :data:`ROW_THREADS` threads, and the device's opt-in shared memory per
    block (the shared row layout's limit)."""

    functions: dict
    row_blocks: dict
    shared_bytes: int


def stage2_names():
    """The kernels of stage 2: the exact pocketfft port's column and row
    engines and its zero-row test (never the one-block grid kernels), and the
    pass kernels of ``cuda/asp_exact.cu``."""
    ext = dev()
    zero = [n for n in ext._pocketfft_grid_kernels() if n == ZERO_ROWS_KERNEL]
    fft = (*ext._pocketfft_column_kernels(), *ext._pocketfft_row_kernels(), *zero)
    return fft, tuple(ext._pass_kernels())


def stage2_kernels(device):
    """Stage 2's :class:`Stage2`, compiled by NVRTC after the prelude (or loaded
    from CuPy's cache) at their first use in the process (``RuntimeError`` when
    a source cannot be compiled or loaded). The shared row kernels get the
    opt-in shared memory as their ``max_dynamic_shared_size_bytes``, as the
    test driver sets it. Only a call that places a pass compiles them."""
    fft_names, pass_names = stage2_names()
    functions = dict(device.module(FFT_SOURCE, fft_names, prelude=PRELUDE))
    functions.update(device.module(SOURCE, pass_names, prelude=PRELUDE))
    cp = device.cp
    with cp.cuda.Device(device.id):
        properties = cp.cuda.runtime.getDeviceProperties(device.id)
        shared = int(properties["sharedMemPerBlockOptin"])
        rows = dev()._pocketfft_row_kernels()
        for name in rows:
            if name.endswith("<true>"):
                functions[name].max_dynamic_shared_size_bytes = shared
        blocks = {
            name: device.max_blocks(functions[name], ROW_THREADS)
            for name in rows
            if name.endswith("<false>")
        }
    return Stage2(functions, blocks, shared)


def slot_sizes(
    dtype,
    ny,
    nx,
    box_pixels=None,
    box_rows=None,
    passes=(),
    *,
    row_blocks=0,
    shared_bytes=ROW_SHARED_BYTES,
    box_cols=None,
):
    """The device buffers of one slot (DESIGN §10, D1), in bytes, for planes of
    ``ny`` x ``nx`` pixels of ``dtype`` whose scale-0 box has at most
    ``box_pixels`` pixels (default: the plane's) in at most ``box_rows`` rows
    (default ``ny``): the residual b N, the PSF as doubles 8 N, the box mask
    as bytes, the row partials and the step result; with ``passes`` placed on
    the device, D2: those passes' buffers too (``_stage2_sizes``: the model
    ``model`` (scale_update), the padded PSF
    spectrum ``psf_xfr``, the scale masks' bytes ``scale_masks``, the noise
    samples' indices ``noise_idx``, the objective's cutout spectra ``cutouts``
    and the ``arena`` of the passes' scratch, with the global rows' work 16 n B for
    ``row_blocks`` resident blocks B; ``shared_bytes`` the shared row layout's
    limit; ``box_rows`` x ``box_cols`` the largest scale-0 box, whose grid the
    residual phase's box convolutions take, default the plane's)."""
    layout = dev()._DEVICE_LAYOUT
    n = int(ny) * int(nx)
    box_pixels = n if box_pixels is None else int(box_pixels)
    box_rows = int(ny) if box_rows is None else int(box_rows)
    sizes = {
        "residual": np.dtype(dtype).itemsize * n,
        "psf": 8 * n,
        "mask": box_pixels,
        "rows": layout["row_bytes"] * box_rows,
        "result": layout["result_bytes"],
    }
    if passes:
        stage2 = dev()._stage2_sizes(
            np.dtype(dtype),
            int(ny),
            int(nx),
            list(passes),
            int(row_blocks),
            int(shared_bytes),
            0 if box_rows is None else int(box_rows),
            0 if box_cols is None else int(box_cols),
        )
        sizes.update(stage2["buffers"])
    return sizes


#: The stage-2 buffers of a slot (``aspdev::Stage2Buffers``), allocated only
#: when a size asks for them.
STAGE2_BUFFERS = ("model", "psf_xfr", "scale_masks", "arena", "cutouts", "noise_idx")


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

    ``kernels`` holds the :class:`Kernels` of the dtypes the call needs; with
    ``stage2`` (a :class:`Stage2`) the table holds stage 2's kernels, the row
    kernels' resident blocks and the shared memory limit, and ``placement``
    ({pass: the least grid pixel count}, the passes the call places), and a
    slot holds each stage-2 buffer (:data:`STAGE2_BUFFERS`) its size asks for;
    ``knobs``, the test knobs of :func:`bind`'s ``_force`` (None: none).
    Raises CuPy's ``OutOfMemoryError`` when a buffer does not fit.
    """

    def __init__(
        self,
        device,
        kernels,
        sizes,
        floor=0,
        shared_psf=False,
        stage2=None,
        placement=None,
        knobs=None,
    ):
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
                for name in STAGE2_BUFFERS:
                    if int(size.get(name, 0)) > 0:
                        buffer = cp.empty(int(size[name]), dtype=cp.uint8)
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
            "shared_psf": bool(shared_psf),
            "slots": slots,
        }
        if stage2 is not None:
            self.table["pass_kernels"] = {
                name: int(f.kernel.ptr) for name, f in stage2.functions.items()
            }
            self.table["row_blocks"] = dict(stage2.row_blocks)
            self.table["row_shared_bytes"] = int(stage2.shared_bytes)
            self.table["placement"] = dict(placement or {})
        if knobs is not None:
            self.table["knobs"] = knobs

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
    return _call("clean", None, None, None, args, kwargs)


def clean_cube(*args, **kwargs):
    """``clean_cube`` of the reference, with the same arguments and results;
    see :func:`clean`."""
    return _call("clean_cube", None, None, None, args, kwargs)


def bind(
    entry,
    *,
    gpu_min_size=None,
    gpu_memory_limit=None,
    _force=None,
    _place="auto",
    _table_failures=0,
):
    """Entry ``entry`` of this module with its options.

    Parameters
    ----------
    entry : str
        ``"clean"`` or ``"clean_cube"``.
    gpu_min_size : int or None
        The calls whose planes have fewer pixels run on the CPU
        (``asp=fast``, bit for bit the same); 0 lets every plane use the GPU.
        None: ``DEFAULT_MIN_SIZE``.
    gpu_memory_limit : int, str or None
        The most device memory a call may use, as
        ``kernels["gpu_memory_limit"]`` gives it (a byte count > 0 or
        ``"<p>%"`` of the device's memory); a call whose slots do not fit is
        cut to the slots that do, and runs on the CPU when not one fits
        (``"no_slot"``). None: no limit but CuPy's.
    _force : dict or None
        Tests only: the test knobs of the device mode (``TestKnobs`` of
        ``include/asp_device.hpp``), keys ``radius_scale`` (a number >= 1:
        every device sum's radius times it), ``nonfinite_at`` and ``fail_at``
        (a device step count >= 0, 0 off: that step of each plane reports a
        value that is not finite, or fails), ``poison`` (a bool: the host
        residual is NaN while the device holds the plane). None: none.
    _place : str
        Tests and benchmarks only (T16-T17, B4): where the call's stage-2
        passes run: ``"auto"`` by the placement table (:data:`PLACEMENT`),
        ``"host"`` every pass on the host, ``"all"`` every pass on the device
        from any size, or the name of one pass (:data:`PASSES`) on the device,
        the others on the host. The bits are the same at every place.
    _table_failures : int
        Tests only: the first that many device tables each call tries fail as
        CuPy's pool does when it cannot hold one (``OutOfMemoryError``), so
        that the call tries its next layout (a smaller pass set, then D1)
        before ``"no_slot"``. 0: none.

    Returns
    -------
    callable
        The entry, with the reference's arguments and results (the module's
        own entry when every option is at its default).

    Raises
    ------
    TypeError, ValueError
        For another entry (``ValueError``) or an invalid option.
    ImportError
        ``_force`` without ``_aspclean_dev_ext``, which parses it.
    """
    function = {"clean": clean, "clean_cube": clean_cube}.get(entry)
    if function is None:
        raise ValueError(f"{entry!r} is not an entry of {__name__}: clean, clean_cube")
    if not isinstance(_place, str):
        raise TypeError(f"_place must be a str, not {type(_place).__name__}")
    if _place not in _PLACES:
        raise ValueError(
            f"_place={_place!r}: expected 'auto' (the placement table), 'host', 'all' "
            f"or a pass: {', '.join(PASSES)}"
        )
    if isinstance(_table_failures, bool) or not isinstance(_table_failures, int):
        raise TypeError(
            f"_table_failures must be an int, not {type(_table_failures).__name__}"
        )
    if _table_failures < 0:
        raise ValueError(f"_table_failures={_table_failures}: expected 0 or more")
    floor, limit = _runtime.bind_options(gpu_min_size, gpu_memory_limit)
    knobs = None if _force is None else dev()._parse_test_knobs(_force)
    defaults = (_place, _table_failures) == ("auto", 0)
    if floor is None and limit is None and knobs is None and defaults:
        return function

    @functools.wraps(function)
    def bound(*args, **kwargs):
        return _call(entry, floor, limit, knobs, args, kwargs, _place, _table_failures)

    return bound


_ENTRIES = {"clean": clean, "clean_cube": clean_cube}


def _placement(place):
    """The placement of a call at ``place`` (``bind``'s ``_place``): {pass: the
    least grid pixel count from which it runs on the device}, the passes on
    the host left out."""
    if place == "auto":
        table = PLACEMENT
    elif place == "host":
        table = {}
    elif place == "all":
        table = dict.fromkeys(PASSES, 0)
    else:
        table = {place: 0}
    return {p: int(v) for p, v in table.items() if v is not None}


_INT_MAX = 2**31 - 1
_INT32 = np.dtype(np.intc)
_BOOL = np.dtype(bool)
_ARRAY = "array"
_COUNT = "count"
_CONVERT = {int: _int, float: _float, bool: _bool, _COUNT: _count}
#: The reference binding's parameters of each entry, in order, with their
#: kind (a C++ scalar type, an optional count, or an array) and default (None:
#: a required array, or no limit).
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
        "threshold_reached": (bool, False),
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
        "n_planes_at_once": (_COUNT, None),
        "threshold_reached": (_ARRAY, ()),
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
    route: str | None  # the reason its options route the call (None: none)


def _options_route(values):
    """The reason a call's options keep it off the device (DESIGN §9), or None:
    the history and the stop after a Hogbom run read an exact sum of squares
    at every iteration or at the end of each run, and a negative fused
    threshold has no Hogbom runs."""
    if values["record_iteration_history"]:
        return HISTORY
    if values["asp_stop_after_hogbom_run"]:
        return STOP_AFTER_HOGBOM
    if values["asp_fused_threshold"] < 0:
        return FUSED_THRESHOLD
    return None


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
        reached = bound.get("threshold_reached")
        if reached is not None and reached.size > 0:
            if not _array(reached, _BOOL, shape[:3], False):
                return None
            arrays.append(reached)
    mask = bound.get("mask")
    if mask is not None:
        if mask.size == 0:
            mask = None
        elif mask.dtype not in (dtype, _BOOL) or not _array(
            mask, mask.dtype, shape, False
        ):
            return None
        else:
            arrays.append(mask)
    # Arrays the call writes may share no memory with another argument.
    for i in (0, 1):
        if any(
            j != i and np.may_share_memory(arrays[i], a) for j, a in enumerate(arrays)
        ):
            return None
    workers = 1
    if entry == "clean_cube":
        threads, at_once = (
            values["processing_function_threads"],
            values["n_planes_at_once"],
        )
        workers = max(1, min(threads, at_once, planes))
    return _Call(
        entry,
        dtype,
        (planes, ny, nx),
        None if mask is None else mask.reshape(planes, ny, nx),
        max_iter,
        workers,
        psf_planes == 1,
        _options_route(values),
    )


def _boxes(call):
    """``(rows, pixels, columns)`` of the scale-0 search box of each plane that may
    the device: one with a budget and a box. The box is the bounding box of
    the mask above 0.99 (compared as doubles, as the kernel compares it), the
    whole plane without a mask."""
    planes, ny, nx = call.shape
    boxes = []
    for p in range(planes):
        if call.max_iter[p] <= 0:
            continue
        if call.mask is None:
            boxes.append((ny, ny * nx, nx))
            continue
        search = call.mask[p]
        if search.dtype != _BOOL:
            search = np.greater(search, np.float64(0.99))
        rows = np.flatnonzero(search.any(axis=1))
        if rows.size == 0:
            continue
        columns = np.flatnonzero(search.any(axis=0))
        height, width = int(rows[-1] - rows[0] + 1), int(columns[-1] - columns[0] + 1)
        boxes.append((height, height * width, width))
    return boxes


def _sizes(call, boxes, passes=(), stage2=None):
    """The buffers of one slot of the call (:func:`slot_sizes`, for its largest
    box), with those of the placed ``passes`` (D2)."""
    _, ny, nx = call.shape
    rows = (
        {}
        if stage2 is None
        else {
            "row_blocks": max(stage2.row_blocks.values(), default=0),
            "shared_bytes": stage2.shared_bytes,
        }
    )
    return slot_sizes(
        call.dtype,
        ny,
        nx,
        box_pixels=max(b[1] for b in boxes),
        box_rows=max(b[0] for b in boxes),
        box_cols=max(b[2] for b in boxes),
        passes=passes,
        **rows,
    )


def _placed(call, placement, boxes):
    """The passes of ``placement`` whose grid, for the call's planes, the engine
    supports and the placement puts on the device (at least its least pixel
    count; the residual phase's grid is that of the largest scale-0 box)."""
    if not placement:
        return ()
    _, ny, nx = call.shape
    rows, columns = max(b[0] for b in boxes), max(b[2] for b in boxes)
    grids = dev()._stage2_sizes(call.dtype, ny, nx, box_rows=rows, box_cols=columns)
    return tuple(
        p
        for p in PASSES
        if p in placement
        and grids["supported"][p]
        and int(np.prod(grids["grids"][p])) >= placement[p]
    )


class _Layout(NamedTuple):
    """The slots of a call: their number (W), the sizes of each one's buffers,
    whether they share one PSF buffer and the passes their buffers hold."""

    slots: int
    sizes: dict
    shared_psf: bool
    passes: tuple = ()


def _pass_sets(call, boxes, passes=(), stage2=None):
    """The pass sets whose slots a call tries, in order (R8): every placed pass,
    then without the passes of the largest arenas, one at a time (each pass's
    own D2 arena, :func:`slot_sizes` with it alone, for the call's largest
    box: the residual phase's first at a whole-plane box), down to none (D1,
    every pass on the host). The arenas are sized only when the first set is
    passed over."""
    passes = tuple(passes)
    yield passes
    if not passes:
        return
    arena = {p: _sizes(call, boxes, (p,), stage2).get("arena", 0) for p in passes}
    kept = list(passes)
    for p in sorted(passes, key=lambda q: (-arena[q], PASSES.index(q))):
        kept.remove(p)
        yield tuple(kept)


def _layouts(device, call, boxes, passes=(), stage2=None, limit=None):
    """The call's :class:`_Layout` candidates, in the order it tries them: for
    each set of :func:`_pass_sets`, W = min(the planes cleaned at once, the
    planes that may use the device) slots of its D2 bytes (:func:`slot_sizes`,
    for the largest box), cut to what the device memory holds within ``limit``
    (:meth:`_runtime.Device.available`; after one
    :meth:`_runtime.Device.reclaim` in the call, when it does not hold them
    all); a set of which not one slot fits is passed over. :func:`_call` tries
    the next one when the pool cannot hold a table (not-confirmed #2 of L6b's
    review r1)."""
    wanted = min(call.workers, len(boxes))
    reclaimed = False
    for placed in _pass_sets(call, boxes, passes, stage2):
        sizes = _sizes(call, boxes, placed, stage2 if placed else None)
        total = sum(sizes.values())

        def needed(w, sizes=sizes, total=total):
            shared = call.one_psf and w > 1
            return w * total - (w - 1) * sizes["psf"] if shared else w * total

        available, _ = device.available(limit)
        if needed(wanted) > available and not reclaimed:
            device.reclaim()
            reclaimed = True
            available, _ = device.available(limit)
        w = wanted
        while w > 0 and needed(w) > available:
            w -= 1
        if w > 0:
            yield _Layout(w, sizes, call.one_psf and w > 1, placed)


def _layout(device, call, boxes, passes=(), stage2=None, limit=None):
    """The call's first :class:`_Layout` (:func:`_layouts`), or None when not
    one slot fits."""
    return next(_layouts(device, call, boxes, passes, stage2, limit), None)


def n_slots(
    dtype,
    shape,
    *,
    mask_box=None,
    one_psf=False,
    gpu_min_size=None,
    gpu_memory_limit=None,
):
    """How many planes a call of ``clean_cube`` can clean at once on the device now.

    A call cleans no more planes at once than it has slots, so a caller that plans
    its memory gives ``deconvolver_bytes`` the smaller of this number and its own
    ``n_planes_at_once``. Where it is 0 the memory is up to that of ``asp=fast``. The
    first use in a process opens the device and compiles the kernels.

    Parameters
    ----------
    dtype : numpy.dtype or type
        Type of the images, single or double precision.
    shape : sequence of int
        ``(planes, ny, nx)``: the most planes of interest and their pixels.
    mask_box : sequence of int or None
        Rows and columns of the largest box around the pixels of a plane's mask. None:
        the whole plane.
    one_psf : bool
        Whether the call has one PSF plane, which its slots share.
    gpu_min_size, gpu_memory_limit : int, int or str, or None
        The options of :func:`bind`.

    Returns
    -------
    int
        The slots, at most ``planes``, that hold every pass which the placement table
        gives the device. 0 where such a slot does not fit, where the planes are
        smaller than ``gpu_min_size``, and where the device is busy or has failed.
    """
    planes, ny, nx = (int(n) for n in shape)
    rows, columns = (ny, nx) if mask_box is None else (int(n) for n in mask_box)
    floor, limit = _runtime.bind_options(gpu_min_size, gpu_memory_limit)
    floor = DEFAULT_MIN_SIZE if floor is None else floor
    if ny * nx < floor or planes * rows * columns == 0:
        return 0
    boxes = [(rows, rows * columns, columns)] * planes
    call = _Call(
        "clean_cube",
        np.dtype(dtype),
        (planes, ny, nx),
        mask=None,
        max_iter=None,
        workers=planes,
        one_psf=one_psf,
        route=None,
    )
    device = require_device()
    with _runtime.claim(device, "asp") as held:
        if not held or _failure is not None or prepare(device, call.dtype) is None:
            return 0
        passes = _placed(call, _placement("auto"), boxes)
        stage2 = stage2_kernels(device) if passes else None
        layout = _layout(device, call, boxes, passes, stage2, limit)
    return layout.slots if layout is not None and layout.passes == passes else 0


def _report(path, **fields):
    """The call's path (and trace fields) for the kernel switch, kept as this
    thread's last report too (for :func:`_prewarm`)."""
    report_path("asp", path, **fields)
    _reports.value = (path, fields)


def _warn_once(key, message, *args):
    """Log ``message`` as a warning, once per process for ``key``."""
    with _lock:
        first = key not in _warned
        _warned.add(key)
    if first:
        _logger.warning(message, *args)


def _fail(message):
    """A device failure (``message``): this call has completed on the host,
    and the process's later calls are routed (``"device_failed"``), with one
    warning."""
    global _failure
    with _lock:
        first = _failure is None
        if first:
            _failure = message
    if first:
        _logger.warning(
            "asp=gpu: the device failed (%s); this process's later asp=gpu calls "
            "run on the CPU (bit for bit the same)",
            message,
        )


def _free_blocks(device):
    """CuPy's pool frees its cached blocks; a CUDA error there is a device
    failure (:func:`_fail`; the call's results stand)."""
    try:
        device.pool.free_all_blocks()
    except device.errors as e:
        _fail(f"{type(e).__name__}: {e}")


def _routed(entry, args, kwargs, reason):
    """The call run by ``asp=fast`` (which declines what it declines)."""
    _report(ROUTED, reason=reason)
    return impl("asp", entry, "fast")(*args, **kwargs)


def _call(entry, floor, limit, knobs, args, kwargs, place="auto", table_failures=0):
    """The call by the routes of the module docstring, in their order, with
    the options of :func:`bind`: the floor (None: ``DEFAULT_MIN_SIZE``), the
    device memory limit and the test knobs; the stage-2 passes placed by
    ``place`` (``_place``), and the first ``table_failures`` tables the call
    tries failing as the pool does when it cannot hold them
    (``_table_failures``). Stage 2's kernels are compiled only when the
    placement puts a pass of the call's grids on the device."""
    floor = DEFAULT_MIN_SIZE if floor is None else floor
    placement = _placement(place)
    call = _bind(entry, args, kwargs)
    if call is None:
        return _routed(entry, args, kwargs, ARGUMENTS)
    if call.route is not None:
        return _routed(entry, args, kwargs, call.route)
    _, ny, nx = call.shape
    if ny * nx < floor:
        return _routed(entry, args, kwargs, MIN_PIXELS)
    boxes = _boxes(call)
    if not boxes:
        return _routed(entry, args, kwargs, NO_DEVICE_RUN)
    if _failure is not None:
        return _routed(entry, args, kwargs, DEVICE_FAILED)
    if not dev()._fp_state_default():
        return _routed(entry, args, kwargs, FP_STATE)
    t0 = time.perf_counter()
    device = require_device()
    with _runtime.claim(device, "asp") as held:
        if not held:
            reason = DEVICE_BUSY
        else:
            k = prepare(
                device, call.dtype
            )  # before the call's table: the self-test sets its own
            placed = () if k is None else _placed(call, placement, boxes)
            stage2 = stage2_kernels(device) if placed else None
            init_s = time.perf_counter() - t0
            if k is None:
                reason = SELF_TEST
            else:
                # the layouts in their order (R8); when the pool cannot hold a table that the estimate admitted
                # (fragmentation), the next one (not-confirmed #2 of L6b's review r1), then "no_slot"
                reason, tried = None, None
                for layout in _layouts(device, call, boxes, placed, stage2, limit):
                    tried = layout
                    t1 = time.perf_counter()
                    try:
                        if table_failures > 0:  # bind's _table_failures (a test option)
                            table_failures -= 1
                            raise device.cp.cuda.memory.OutOfMemoryError(
                                layout.slots * sum(layout.sizes.values()), 0, 0
                            )
                        table = Table(
                            device,
                            [k],
                            [layout.sizes] * layout.slots,
                            floor,
                            layout.shared_psf,
                            stage2 if layout.passes else None,
                            {p: placement[p] for p in layout.passes},
                            knobs,
                        )
                    except device.cp.cuda.memory.OutOfMemoryError as e:
                        # Table's frame holds the buffers it made
                        _runtime.clear_frames(e)
                        _free_blocks(device)
                    except device.errors as e:  # the device cannot hold a table
                        _runtime.clear_frames(e)
                        _fail(f"{type(e).__name__}: {e}")
                        _free_blocks(device)
                        reason = DEVICE_FAILED
                        break
                    else:
                        setup_s = time.perf_counter() - t1
                        return _run(
                            device, table, layout, init_s, setup_s, entry, args, kwargs
                        )
                if reason is None:
                    reason = _no_slot(device, call, boxes, tried, limit)
    return _routed(entry, args, kwargs, reason)


def _no_slot(device, call, boxes, tried=None, limit=None):
    """``"no_slot"``, with a warning once per process: not one slot of the call
    fits in the device memory that is free and allowed (``limit``), or the pool could not
    hold the table of the last layout the call ``tried`` (its slot's size is
    the one the warning quotes; without one, D1's)."""
    available, cap = device.available(limit)
    size = sum((tried.sizes if tried is not None else _sizes(call, boxes)).values())
    _warn_once(
        NO_SLOT,
        "asp=gpu: a device slot of %d bytes does not fit in the %d bytes of device "
        "memory that are free and allowed (%s), even after a reclaim: such calls "
        "run on the CPU (bit for bit the same)",
        size,
        available,
        _runtime.limit_text(cap),
    )
    return NO_SLOT


def _prewarm(kwargs, limit=None):
    """The prewarm's call (``gpu/prewarm.py``): ``clean_cube`` on ``kwargs`` with
    the floor at 0 and the device memory limit ``limit`` (as
    :meth:`_runtime.Device.available` takes it). Returns its trace fields;
    ``RuntimeError`` unless it ran device steps (path ``"gpu"``)."""
    _reports.value = None
    _call("clean_cube", 0, limit, None, (), kwargs)
    path, fields = getattr(_reports, "value", None) or (DECLINED, {})
    if path != GPU:
        reason = f", {fields['reason']}" if "reason" in fields else ""
        raise RuntimeError(
            f"asp=gpu: the prewarm's clean_cube call did not run on the GPU ({path}{reason})"
        )
    return fields


def _run(device, table, layout, init_s, setup_s, entry, args, kwargs):
    """The call on the host module with ``table`` set, then the table's
    buffers and the pool's cached blocks freed, and the trace reported (the
    path by INTEGRATION P5, extended to stage 2 (D-L6b-2): ``"gpu"`` when a
    plane ran device steps or a device pass). A device failure during the call
    (the host module completed it) routes the process's later calls. A cube has
    no more planes at once than slots."""
    if entry == "clean_cube":
        if len(args) == len(_PARAMETERS[entry]):  # with n_planes_at_once, the last one
            args = args[:-1]
        kwargs = {**kwargs, "n_planes_at_once": layout.slots}
    stats = None
    try:
        with table:
            try:
                return getattr(dev(), entry)(*args, **kwargs)
            finally:
                stats = dev()._take_device_stats()
    finally:
        t0 = time.perf_counter()
        if stats is not None and stats["failed"]:
            _fail(stats["failure"] or "a CUDA call failed")
        table.close()
        _free_blocks(device)
        free_s = time.perf_counter() - t0
        if stats is not None and not stats["declined"]:
            # each second once: pass_s excludes the transfers and measures inside the passes (R2)
            moved = stats["upload_s"] + stats["step_s"] + stats["download_s"]
            moved += stats["pass_s"]
            fields = {
                "init_s": init_s,
                "device_s": setup_s + moved + free_s,
                "versions": device.versions,
                "slots": layout.slots,
                "device_planes": stats["planes"],
                "device_runs": stats["runs"],
                "device_iterations": stats["iterations"],
                "snapshots": stats["snapshots"],
                "replays": stats["replays"],
                "replay_reasons": stats["replay_reasons"],
                "upload_s": stats["upload_s"],
                "step_s": stats["step_s"],
                "download_s": stats["download_s"],
                "device_passes": stats["passes"],
                "pass_s": stats["pass_s"],
                "upload_bytes": stats["upload_bytes"],
                "download_bytes": stats["download_bytes"],
                "lazy_sums": stats["lazy_sums"],
            }
            if stats["iterations"] > 0 or stats["passes"]:
                _report(GPU, **fields)
            else:  # P5 (C++ checks each plane's thread state too: "fp_state")
                reason = FP_STATE if stats["fp_state"] else NO_DEVICE_RUN
                _report(ROUTED, reason=reason, **fields)
