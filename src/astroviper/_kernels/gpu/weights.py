"""
GPU imaging-weight gridder and degridder, selected by ``kernels="weights=gpu"``.

``grid_imaging_weights`` and ``degrid_imaging_weights`` take the arguments of
the reference binding (``imaging_setup/imaging_weighting/grid_imaging_weights_cpp``) and
change its arrays as it does. For every call that the GPU runs, every word of
``grid`` and ``sum_weight`` (``imaging_weight``) after the call is bit for bit
the reference's, NaNs included, whatever ``processing_function_threads`` is;
so are they for every call that runs on the CPU path, which is
``weights=fast`` (the reference's bits at any thread count) or, for the calls
it declines, the reference as given. The words that the reference does not
change keep their bytes. The GPU runs calls on x86-64 hosts only: it makes
the NaNs of x86's SSE2 arithmetic (the default NaN of an invalid operation
has its sign set), which an AArch64 host's reference does not, so on any
other host every call runs on the CPU path (routed ``"fp_environment"``).

They are the reference's because the GPU makes, for each word, the
reference's operations on the reference's operands in its order
(``cuda/weights_exact.cu``): each sample's position and cells with its IEEE
operations rounded to nearest, never flushed, NaNs as SSE2 makes them; each
grid cell its samples' weights in (time, baseline, channel) order, the direct
cell's before the conjugate cell's, as ``(GridT)((double)g + w)``, through a
sort of one key per (sample, cell) and one thread per cell that adds them in
order; each imaging weight its own expression. The ``sum_weight`` terms are
added on the host, by ``weights=fast``'s chain over the cells that the GPU
found (its private entry ``_fold_sums``), in the reference's order. The
device rounds to nearest and keeps subnormals, so a call runs on the GPU only
when the calling thread does too (the default floating-point environment);
otherwise it runs on the CPU path, which takes the caller's.

A float32 ``data_weights`` (``data_weight``), which the reference binding
converts into a float64 copy, is taken as ``weights=fast`` takes it
(decision D-L7-11, as ``grid=fast`` takes a complex64 ``vis_data``, user
decision U3): copied to the device as it is, and each value widened exactly
as it is read, the values of the reference's copy.

The GPU needs ``weights=fast``'s extension (``_weights_fast_ext``): its
checks decide which calls the GPU takes (the same rules as ``weights=fast``'s,
so a call that ``weights=fast`` declines is never the GPU's), and it adds the
``sum_weight`` terms. Without it (logged once), every call runs on the
reference, as given.

Each call takes one path, reported to the kernel switch for its trace line:

``"gpu"``
    The GPU ran the call. Its trace line also has ``init_s`` (the seconds the
    call spent on the first use of CUDA and on compiling or loading its
    kernels), ``device_s`` (its work on the device and the copies),
    ``versions`` (the CUDA driver, runtime and NVRTC), ``chunks``,
    ``box_bytes`` (the grid cells the call reaches: the boxes of the planes)
    and ``device_bytes`` (its device memory at the peak, by its own count).
``"routed"``
    The GPU's checks take the call, but the CPU path runs it, for the trace
    line's ``reason``: ``"empty"`` (no sample, or the degrid has no output
    polarization), ``"floor"`` (fewer samples, n_time x n_baseline x
    n_vis_chan, than ``gpu_min_size``, the option of :func:`bind`,
    ``kernels["gpu_min_size"]["weights"]``; default ``DEFAULT_MIN_SIZE``),
    ``"fp_environment"`` (the calling thread does not round to nearest, or
    flushes subnormals, or the host is not x86-64: see above), ``"shape"``
    (more channels than a chunk holds,
    ``CHUNK_SAMPLES``, or more grid cells than a key holds), ``"device_busy"``
    (another call holds the device, when the GPU runtime routes a busy
    ``weights`` call instead of waiting), ``"does not fit"`` (in the device
    memory that is free and that its ``gpu_memory_limit`` and CuPy's pool
    limit allow, every buffer of the call counted, or, before anything is
    written, the host could not allocate the flags or the ``sum_weight``
    copy, or start the thread of the sums) or ``"no weights=fast"``. Its
    ``cpu_path`` says what ran it: ``"fast"`` or ``"ref"``.
``"declined"``
    ``weights=fast``'s checks decline the call (``reason``: the rule, as
    ``weights=fast`` names it): every call that the reference binding would
    not run exactly as given or to its end (it raises, as on a NaN Briggs
    factor that it reads, or converts an argument other than a float32
    ``data_weights`` into a copy), a written array that shares memory
    with another argument, floating-point exceptions unmasked; and, among
    the calls that the GPU would run, a float32 ``data_weights`` holding a
    signalling NaN (``weights=fast``'s rule 4, scanned on the host's
    threads), whose float64 copy NumPy reports. The reference runs it as
    given (``cpu_path`` ``"ref"``).

The floor, ``gpu_min_size`` (default ``DEFAULT_MIN_SIZE``, 6,000,000 samples:
1.2 times the degrid's break-even with ``weights=fast`` at 6 threads on one
machine, the gridder's being about 1.6 M; see ``DEFAULT_MIN_SIZE``): calls
of fewer samples run on the CPU path; 0 sends every call that the GPU can
take to the GPU. :func:`bind` validates it. The kernels plugin
(``tests/kernels_plugin.py``) sets it to 0 for a ``weights=gpu`` session, so
that the tests' small calls run on the GPU.

``processing_function_threads`` does not change the GPU's work or bits; it
keeps its meaning on the CPU path. Errors are not retried on the CPU:
without CuPy or a CUDA device the first call that runs on the GPU raises
``RuntimeError``, and so does a failing CUDA call, having written nothing,
unless it failed while the results were copied back (the exception's note
says so). The frames of such an exception are cleared of their variables
(``_runtime.clear_frames``), so that a kept exception holds no device memory.
Importing this module imports neither CuPy (the GPU runtime imports it at the
first call that runs on the GPU) nor a fast module (the first call imports
``weights=fast``'s extension).

Memory. The gridder keeps uvw, the data weights, a flag byte per sample and
the boxes of the grid's planes (the cells between the first and the last u
and v that receive a weight, per plane) on the device for the whole call,
and per chunk of ``CHUNK_SAMPLES`` samples two keys per sample and their
sort's buffers; the degrid keeps uvw, the boxes of the density planes that
it reads, and per chunk the chunk's data weights and imaging weights. Before
the boxes are allocated, a call checks that they and the per-chunk buffers
still to come fit (``"does not fit"`` otherwise), so its device memory
stays within ``gpu_memory_limit``; its trace line's ``device_bytes`` counts
the sort's buffers too. The boxes are copied into the caller's grid whole
(the cells inside a box that no sample reaches are written with the bytes
they had), so a fresh ``np.zeros`` grid commits the pages of the boxes, a
file-backed grid's are dirtied, and a word that another thread writes during
the call inside a box is set back; the degrid copies each chunk of
``imaging_weight`` up and back whole, likewise. Left so, as measured (review
round 1, R2 and R3; ``eval/phase4/impl/l7/r1``): a copy back of only the
changed words needs a host pass over each box (Cygnus A's 7.3 MB box: 1.07
against 0.74 ms); uploading only what the kernels read costs a host gather
that is slower than the upload it saves (uvw's u and v: 3.6 against 0.77 ms
for Cygnus A's 15 MB; polarization 0 of two: 44 against 11 ms for 160 MB);
the degrid's chunks go through pageable memory one after the other (pinned,
overlapped chunks are a later speed step). On the host the gridder copies
``sum_weight`` (into which the terms are added, then written back where they
changed) and the flags (a byte per sample).
"""

import functools
import importlib
import importlib.machinery
import importlib.util
import itertools
import logging
import platform
import threading
import time
from pathlib import Path

import numpy as np

from astroviper._kernels._switch import impl, report_path
from astroviper._kernels.gpu import _runtime

__all__ = [
    "CHUNK_SAMPLES",
    "DECLINED",
    "DEFAULT_MIN_SIZE",
    "GPU",
    "ROUTED",
    "available",
    "bind",
    "check_environment",
    "degrid_imaging_weights",
    "grid_imaging_weights",
]

#: The paths of a call (see the module docstring).
GPU, ROUTED, DECLINED = "gpu", "routed", "declined"
#: The default of ``gpu_min_size``, in samples (n_time x n_baseline x
#: n_vis_chan): calls of fewer run on the CPU path. B2 (RTX 3090 against
#: weights=fast at 6 threads, warm grids, float64 data weights, best of 5;
#: eval/phase4/impl/l7/bench/b2_d5.json): the GPU's break-even is about
#: 1.6 M samples for the gridder (16.7 against 14.9 ms at 1.28 M, 35.7
#: against 55.5 ms at 5.12 M) and 5.0 M for the degrid (9.5 against 6.3 ms
#: at 1.28 M, 24.9 against 25.0 ms at 5.12 M; 82.7 against 100.0 ms at
#: 20.5 M); one floor for both, 1.2 x the degrid's: no measured call above it
#: is slower on the GPU. (Against 12 threads the degrid never breaks even.)
DEFAULT_MIN_SIZE = 6_000_000
#: The most samples of a chunk (whole rows): a key's sample field has 20 bits.
CHUNK_SAMPLES = 2**20
#: What ran a call on the CPU path (its ``cpu_path``).
FAST, REF = "fast", "ref"
#: weights=fast's extension: its checks, its entries (each returns the path it
#: took, "fast" or "declined", having run nothing) and its sum chain.
FAST_EXTENSION = "astroviper._kernels.fast.weights._weights_fast_ext"

_logger = logging.getLogger("astroviper.kernels")
_ENTRIES = ("grid_imaging_weights", "degrid_imaging_weights")
_SPEED_OF_LIGHT = 299792458.0  # the reference's c (grid_imaging_weights.cpp:12)
_PRELUDE = "exact_fp.cuh"
_THREADS = 128  # per block of the kernels (their __launch_bounds__)
_BLOCKS_PER_SM = 8
_KEY_CELLS = (
    2**43 - 1
)  # box cells a key holds (21 bits for the sample and the cell's side)
_F32, _F64 = np.dtype(np.float32), np.dtype(np.float64)
_TYPE = {_F32: "float", _F64: "double"}
#: Whether the host is x86-64, whose NaN results (SSE2's) the device makes.
_X86_64 = platform.machine().lower() in ("x86_64", "amd64")
#: weights=fast's rule 4 for a float32 data-weight array with a signalling NaN.
_SIGNALLING_NAN = "rule 4: signalling NaN weights"


def grid_imaging_weights(*args, **kwargs):
    """``grid_imaging_weights`` of the reference, with the same arguments and
    results: adds to ``grid`` and ``sum_weight`` in place, on the GPU or on
    the CPU path (see the module docstring), which also raises the
    reference's exceptions."""
    return _call("grid_imaging_weights", None, None, args, kwargs)


def degrid_imaging_weights(*args, **kwargs):
    """``degrid_imaging_weights`` of the reference, with the same arguments
    and results: writes ``imaging_weight`` in place; see
    :func:`grid_imaging_weights`."""
    return _call("degrid_imaging_weights", None, None, args, kwargs)


def bind(entry, *, gpu_min_size=None, gpu_memory_limit=None):
    """Entry ``entry`` of this module with its options.

    Parameters
    ----------
    entry : str
        ``"grid_imaging_weights"`` or ``"degrid_imaging_weights"``.
    gpu_min_size : int or None
        The calls of fewer samples (n_time x n_baseline x n_vis_chan) run on
        the CPU path; 0 sends every call that the GPU can take to the GPU.
        None: ``DEFAULT_MIN_SIZE``.
    gpu_memory_limit : int, str or None
        The most device memory a call may use, as
        ``kernels["gpu_memory_limit"]`` gives it (a byte count > 0 or
        ``"<p>%"`` of the device's memory); a call whose buffers do not fit
        runs on the CPU path. None: no limit but CuPy's.

    Returns
    -------
    callable
        The entry, with the reference's arguments and results (the module's
        own entry when both options are None).

    Raises
    ------
    TypeError, ValueError
        For another entry (``ValueError``) or an invalid option.
    """
    function = {
        "grid_imaging_weights": grid_imaging_weights,
        "degrid_imaging_weights": degrid_imaging_weights,
    }.get(entry)
    if function is None:
        raise ValueError(
            f"{entry!r} is not an entry of {__name__}: grid_imaging_weights, "
            "degrid_imaging_weights"
        )
    floor, limit = _runtime.bind_options(gpu_min_size, gpu_memory_limit)
    if floor is None and limit is None:
        return function

    @functools.wraps(function)
    def bound(*args, **kwargs):
        return _call(entry, floor, limit, args, kwargs)

    return bound


def check_environment():
    """The checks of ``python -m astroviper._kernels --check``, which touch no
    device: that CuPy is installed and can find NVRTC and the CUDA headers
    (``RuntimeError``)."""
    _runtime.check_environment()


def available():
    """Whether the GPU path can run: the host is x86-64 and ``weights=fast``'s
    extension is installed (its file, found without importing it or the fast
    module). The default prewarm prewarms this module only then."""
    if not _X86_64:
        return False
    spec = importlib.util.find_spec("astroviper._kernels.fast")
    if spec is None or not spec.submodule_search_locations:
        return False
    stem = FAST_EXTENSION.rpartition(".")[2]
    return any(
        (Path(location) / "weights" / f"{stem}{suffix}").is_file()
        for location in spec.submodule_search_locations
        for suffix in importlib.machinery.EXTENSION_SUFFIXES
    )


def _call(entry, floor, limit, args, kwargs):
    """A call of ``entry`` with the floor (None: ``DEFAULT_MIN_SIZE``) and the
    device memory limit of :func:`bind`."""
    floor = DEFAULT_MIN_SIZE if floor is None else floor
    fast = _fast_entries()
    if fast is None:
        return _on_cpu(entry, args, kwargs, ROUTED, "no weights=fast")
    try:
        reason, call = fast._accept(entry, *args, **kwargs)
    except (
        TypeError
    ):  # arguments that the private entry cannot bind (a keyword "entry")
        reason, call = "rule 1: arguments", None
    if reason is not None:
        return _on_cpu(entry, args, kwargs, DECLINED, reason)
    reason = _routing(entry, call, floor, fast)
    if reason is not None:
        return _on_cpu(entry, args, kwargs, ROUTED, reason)
    reason = _declines(entry, call, fast)
    if reason is not None:
        return _on_cpu(entry, args, kwargs, DECLINED, reason)
    _run(entry, call, args, kwargs, limit)
    return None


def _declines(entry, call, fast):
    """Rule 4's row that ``_accept`` leaves to weights=fast's drivers, for a
    call that the GPU would run: a float32 data-weight array holding a
    signalling NaN (scanned on the host's threads), or None. (A call that
    ``_routing`` sends to weights=fast is declined there.)"""
    weights = call["data_weights" if entry == "grid_imaging_weights" else "data_weight"]
    if weights.dtype == _F32 and fast._signalling_nan(weights):
        return _SIGNALLING_NAN
    return None


def _shape(entry, call):
    """``(samples, n_vis_chan, output polarizations)`` of an accepted call."""
    uvw = call["uvw"]
    n_vis_chan = call["frequency_coord"].shape[0]
    pols = call["pol_map"].shape[0] if entry == "degrid_imaging_weights" else 1
    return uvw.shape[0] * uvw.shape[1] * n_vis_chan, n_vis_chan, pols


def _routing(entry, call, floor, fast):
    """The reason to run an accepted call on the CPU path, or None (the GPU
    runs it): the rules that need no device, in this order."""
    samples, n_vis_chan, pols = _shape(entry, call)
    if samples == 0 or pols == 0:
        return "empty"
    if samples < floor:
        return "floor"
    if not (_X86_64 and fast._fp_default()):
        return "fp_environment"
    grid = call["grid" if entry == "grid_imaging_weights" else "grid_imaging_weight"]
    if (
        n_vis_chan > CHUNK_SAMPLES
        or grid.shape[0] * grid.shape[1] * grid.shape[2] * grid.shape[3] > _KEY_CELLS
    ):
        return "shape"
    return None


# ---------------------------------------------------------------------------------------------- the CPU path
_fast_lock = threading.Lock()
_fast = None  # weights=fast's extension; False once its import failed


def _fast_entries():
    """weights=fast's extension (``FAST_EXTENSION``), or None when it is not
    built: imported at the first call. A failed import is logged once and not
    retried."""
    global _fast
    if _fast is None:
        with _fast_lock:
            if _fast is None:
                try:
                    _fast = importlib.import_module(FAST_EXTENSION)
                except ImportError as e:
                    _logger.warning(
                        "weights=gpu: weights=fast is not available (%s); every "
                        "call runs on the reference",
                        e,
                    )
                    _fast = False
    return _fast or None


def _on_cpu(entry, args, kwargs, path, reason, **fields):
    """Run the call on the CPU path as given: weights=fast's entry, unless the
    call is declined (or weights=fast is not built, or declines it on its
    resources), then the reference. The call's ``path``, ``reason`` and
    ``cpu_path`` are reported before each stage that may raise."""
    fast = _fast_entries()
    if fast is not None and path != DECLINED:
        report_path("weights", path, reason=reason, cpu_path=FAST, **fields)
        if getattr(fast, entry)(*args, **kwargs) != fast.DECLINED:
            return None
    report_path("weights", path, reason=reason, cpu_path=REF, **fields)
    return impl("weights", entry, "ref")(*args, **kwargs)


# ---------------------------------------------------------------------------------------------- the GPU
def _launch(kernel, count, device, args):
    """One launch of ``kernel`` over ``count`` items (its loops stride over
    the grid), on the current stream."""
    blocks = max(1, min(-(-count // _THREADS), device.sm_count * _BLOCKS_PER_SM))
    kernel((blocks,), (_THREADS,), args)


def _scales(call, m_u, m_v):
    """The per-channel uv scales, the reference's expressions
    (``grid_imaging_weights.cpp:68-71``) in NumPy's IEEE operations, and each
    channel's grid plane."""
    frequency = np.asarray(call["frequency_coord"], dtype=_F64)
    delta = np.asarray(call["delta_lm"], dtype=_F64)
    dl, dm = float(delta[0]), float(delta[1])
    scale_u = -(frequency * dl * m_u) / _SPEED_OF_LIGHT
    scale_v = -(frequency * dm * m_v) / _SPEED_OF_LIGHT
    plane = np.array(call["chan_map"], dtype=np.int64, copy=True)
    return scale_u, scale_v, plane


def _fields(stats):
    fields = {"init_s": stats.get("open_s", 0.0) + stats.get("module_s", 0.0)}
    for key in ("device_s", "versions", "chunks", "box_bytes", "device_bytes"):
        if key in stats:
            fields[key] = stats[key]
    return fields


class _DoesNotFit(Exception):
    """A call's buffers do not fit in the device memory it may use."""


_warned = set()  # the keys of the warnings logged (once per process each)


def _log_once(key, message, *args):
    """Log ``message`` as a warning, once per process for ``key``."""
    if key not in _warned:
        _warned.add(key)
        _logger.warning(message, *args)


def _run(entry, call, args, kwargs, limit=None):
    """Run on the GPU a call that the checks took and ``_routing`` kept there,
    within the device memory limit ``limit`` (``Device.available``'s; None:
    CuPy's pool limit only). Returns the call's path and reason:
    ``("gpu", None)`` when the GPU ran it, else those with which the CPU path
    ran it (``"device_busy"``, ``"does not fit"``)."""
    worker = _Grid if entry == "grid_imaging_weights" else _Degrid
    stats = {}
    t0 = time.perf_counter()
    try:
        device = _runtime.require_device()
    finally:
        stats["open_s"] = time.perf_counter() - t0
    stats["versions"] = device.versions
    with _runtime.claim(device, "weights") as held:
        if held:
            report_path("weights", GPU, **_fields(stats))
            try:
                with device.cp.cuda.Device(device.id), device.stream:
                    reason = worker(device, entry, call, stats, limit).run()
            finally:
                report_path("weights", GPU, **_fields(stats))
    if not held:
        _on_cpu(entry, args, kwargs, ROUTED, _runtime.DEVICE_BUSY)
        return ROUTED, _runtime.DEVICE_BUSY
    if reason is not None:
        _on_cpu(entry, args, kwargs, ROUTED, reason)
        return ROUTED, reason
    return GPU, None


class _Worker:
    """A call on the device: the uploads, the launches, the copies back."""

    def __init__(self, device, entry, call, stats, limit):
        self.device, self.cp, self.entry, self.call = device, device.cp, entry, call
        self.stats, self.limit = stats, limit
        self.runtime = device.cp.cuda.runtime
        self.stream = device.stream
        self.buffers = []
        self.allocated = 0
        self.writing = False
        uvw = call["uvw"]
        self.rows = uvw.shape[0] * uvw.shape[1]
        self.n_vis_chan = call["frequency_coord"].shape[0]
        self.samples = self.rows * self.n_vis_chan
        self.chunk_rows = max(1, CHUNK_SAMPLES // self.n_vis_chan)

    def names(self):
        raise NotImplementedError

    def empty(self, shape, dtype):
        """A device array of the call (kept until the call ends)."""
        array = self.cp.empty(shape, dtype)
        self.buffers.append(array)
        self.allocated += _runtime.pool_bytes(array.nbytes)
        self.stats["device_bytes"] = max(
            self.stats.get("device_bytes", 0), self.allocated
        )
        return array

    def up(self, device_array, host, offset=0, nbytes=None):
        """Copy ``nbytes`` of the host array ``host`` from byte ``offset`` (its
        whole bytes by default) into ``device_array``, on the stream."""
        nbytes = host.nbytes - offset if nbytes is None else nbytes
        if nbytes:
            self.runtime.memcpyAsync(
                device_array.data.ptr,
                host.ctypes.data + offset,
                nbytes,
                self.runtime.memcpyHostToDevice,
                self.stream.ptr,
            )

    def down(self, host, device_array, offset=0, nbytes=None):
        nbytes = device_array.nbytes if nbytes is None else nbytes
        if nbytes:
            self.runtime.memcpyAsync(
                host.ctypes.data + offset,
                device_array.data.ptr,
                nbytes,
                self.runtime.memcpyDeviceToHost,
                self.stream.ptr,
            )

    def fit(self, nbytes):
        """Raise ``_DoesNotFit`` unless ``nbytes`` more fit in the device
        memory that the call may still take, once the GPU kernels' caches are
        dropped (``Device.reclaim``)."""
        free, _ = self.device.available(self.limit)
        if nbytes > free:
            self.device.reclaim()
            free, cap = self.device.available(self.limit)
            if nbytes > free:
                raise _DoesNotFit(
                    f"needs {nbytes} more bytes, {free} available "
                    f"({_runtime.limit_text(cap)})"
                )

    def boxes(self, extents, planes):
        """The boxes of the planes with a cell (``extents``: first u, last u,
        first v, last v per plane, last u -1 for none): an int64 array of
        ``(base, u0, v0, columns)`` per entry of ``planes`` (the plane of each
        box, -1 for none) and their total cells."""
        table = np.full((len(planes), 4), -1, np.int64)
        total = 0
        for b, p in enumerate(planes):
            if p < 0 or extents[p, 1] < 0:
                continue
            u0, u1, v0, v1 = (int(x) for x in extents[p])
            table[b] = (total, u0, v0, v1 - v0 + 1)
            total += (u1 - u0 + 1) * (v1 - v0 + 1)
        return table, total

    def copy_boxes(self, table, box, grid, planes, extents, kind):
        """Copy each box between the caller's ``grid`` (its plane ``planes[b]``
        polarization ``pols[b]``) and the device's ``box`` (``kind``)."""
        item = grid.dtype.itemsize
        m_u, m_v = grid.shape[2], grid.shape[3]
        for b, (plane, pol) in enumerate(planes):
            base, u0, v0, cols = (int(x) for x in table[b])
            if base < 0:
                continue
            rows = int(extents[plane, 1]) - u0 + 1
            host = (
                grid.ctypes.data
                + (((plane * grid.shape[1] + pol) * m_u + u0) * m_v + v0) * item
            )
            dev = box.data.ptr + base * item
            if kind == "up":
                self.runtime.memcpy2DAsync(
                    dev,
                    cols * item,
                    host,
                    m_v * item,
                    cols * item,
                    rows,
                    self.runtime.memcpyHostToDevice,
                    self.stream.ptr,
                )
            else:
                self.runtime.memcpy2DAsync(
                    host,
                    m_v * item,
                    dev,
                    cols * item,
                    cols * item,
                    rows,
                    self.runtime.memcpyDeviceToHost,
                    self.stream.ptr,
                )

    def run(self):
        """None: the GPU wrote the call's results; else the reason the CPU
        path runs it (``"does not fit"``: the device's memory, or before
        anything is written a host ``MemoryError`` or a thread that cannot
        start; the process's first such call is logged as a warning). A CUDA
        error raises ``RuntimeError`` having written nothing, unless it failed
        while the results were copied back (its note says so)."""
        names = self.names()
        t0 = time.perf_counter()
        functions = self.device.module("weights_exact", names, prelude=_PRELUDE)
        self.stats["module_s"] = time.perf_counter() - t0
        oom = self.cp.cuda.memory.OutOfMemoryError
        try:
            self._run(functions)
            return None
        except (_DoesNotFit, oom, MemoryError) as e:
            if not self.writing:  # nothing written: the CPU path runs it whole
                _log_once(
                    "does not fit",
                    "weights=gpu: a call does not fit in the device memory that "
                    "is free and allowed, or the host ran short before it wrote "
                    "anything (%s): such calls run on the CPU path (logged once)",
                    str(e) or repr(e.__cause__ or e),  # text: e keeps the frames
                )
                return "does not fit"
            _runtime.clear_frames(e)
            raise RuntimeError(
                f"weights=gpu: {self.entry} ran out of memory while it wrote its "
                "results: part of its outputs may be written"
            ) from e
        except BaseException as e:
            _runtime.clear_frames(e)  # a kept exception must not keep the buffers
            error = e
            if isinstance(e, self.device.errors):
                error = RuntimeError(f"weights=gpu: CUDA error: {e}")
            note = (
                "failed while it copied its results back: part of its outputs may be written"
                if self.writing
                else "wrote nothing"
            )
            error.add_note(f"weights=gpu: {self.entry} {note}")
            if error is e:
                raise
            raise error from e
        finally:
            try:
                self.stream.synchronize()
            except self.device.errors:
                pass
            self.buffers.clear()
            self.device.pool.free_all_blocks()
            self.stats["call_s"] = time.perf_counter() - t0
            self.stats["device_s"] = self.stats["call_s"] - self.stats["module_s"]


def _sort_bytes(n):
    """The device memory that ``ndarray.sort`` of ``n`` uint64 keys takes from
    the pool beside them (thrust's second buffer and scratch; gpu/grid.py's
    measured estimate)."""
    return _runtime.pool_bytes(8 * n) + n * 5 // 16 + 2**17


class _Grid(_Worker):
    """One ``grid_imaging_weights`` call on the GPU: uvw, the data weights and
    the flags on the device for the call; ``weights_extents`` over every
    chunk (the flags, the planes' boxes); the flags down, and on the host, in
    a thread, ``_fold_sums`` into a copy of ``sum_weight``; the boxes up from
    the caller's grid; per chunk ``weights_keys``, the keys' sort and
    ``weights_walk``; the boxes back into the caller's grid, then
    ``sum_weight`` where it changed."""

    def names(self):
        trunc = "true" if self.call["truncate_uv_cells"] else "false"
        g = _TYPE[np.dtype(self.call["grid"].dtype.type)]
        w = _TYPE[np.dtype(self.call["data_weights"].dtype.type)]
        return (
            f"weights_extents<{trunc}, {w}>",
            f"weights_keys<{trunc}>",
            f"weights_walk<{g}, {w}>",
        )

    def _run(self, functions):
        call = self.call
        extents_kernel, keys_kernel, walk = (functions[n] for n in self.names())
        grid, data_weights = call["grid"], call["data_weights"]
        n_chan_g, n_pol_g, m_u, m_v = grid.shape
        n_pol = data_weights.shape[3]
        n, C = self.samples, self.n_vis_chan
        chunk = self.chunk_rows * C
        m = min(chunk, n)  # a chunk's samples at most
        per_chunk = 16 * m + _sort_bytes(2 * m)  # its keys and their sort's buffers
        scale_u, scale_v, plane = _scales(call, m_u, m_v)
        self.fit(
            self.rows * 24
            + data_weights.nbytes
            + n
            + 24 * C
            + 48 * n_chan_g
            + per_chunk
            + 8 * _runtime.POOL_UNIT
        )
        uvw_d = self.empty((self.rows, 3), _F64)
        weights_d = self.empty(n * n_pol, np.dtype(data_weights.dtype.type))
        flags_d = self.empty(n, np.uint8)
        su_d, sv_d, plane_d = (
            self.empty(C, _F64),
            self.empty(C, _F64),
            self.empty(C, np.int64),
        )
        extents = np.empty((n_chan_g, 4), np.int32)
        extents[:, 0::2], extents[:, 1::2] = np.iinfo(np.int32).max, -1
        extents_d = self.empty((n_chan_g, 4), np.int32)
        for d, h in (
            (uvw_d, call["uvw"]),
            (weights_d, data_weights),
            (su_d, scale_u),
            (sv_d, scale_v),
            (plane_d, plane),
            (extents_d, extents),
        ):
            self.up(d, h)
        trunc_args = (np.int32(C), np.int32(n_pol), np.int32(m_u), np.int32(m_v))
        chunks = 0
        for r0 in range(0, self.rows, self.chunk_rows):
            r1 = min(self.rows, r0 + self.chunk_rows)
            s0, count = r0 * C, (r1 - r0) * C
            _launch(
                extents_kernel,
                count,
                self.device,
                (
                    uvw_d[r0:r1],
                    weights_d,
                    su_d,
                    sv_d,
                    plane_d,
                    flags_d[s0:],
                    extents_d,
                    np.int64(count),
                    np.int64(0),
                    np.int64(s0),
                    *trunc_args,
                ),
            )
            chunks += 1
        self.stats["chunks"] = chunks
        flags = np.empty(n, np.uint8)
        self.down(flags, flags_d)
        self.down(extents, extents_d)
        self.stream.synchronize()
        # the sum_weight chain on the host, while the device grids
        sums = _Sums(call)
        sums.start(flags)
        try:
            planes = [(p, 0) for p in range(n_chan_g)]
            table, total = self.boxes(extents, [p for p, _ in planes])
            item = grid.dtype.itemsize
            self.stats["box_bytes"] = total * item
            # the boxes, their table and the per-chunk buffers still to come
            self.fit(total * item + 32 * n_chan_g + per_chunk + 3 * _runtime.POOL_UNIT)
            box_d = self.empty(max(total, 1), np.dtype(grid.dtype.type))
            table_d = self.empty(table.shape, np.int64)
            self.up(table_d, table)
            self.copy_boxes(table, box_d, grid, planes, extents, "up")
            keys_d = self.empty(2 * m, np.uint64)
            for r0 in range(0, self.rows, self.chunk_rows):
                r1 = min(self.rows, r0 + self.chunk_rows)
                s0, count = r0 * C, (r1 - r0) * C
                keys = keys_d[: 2 * count]
                _launch(
                    keys_kernel,
                    count,
                    self.device,
                    (
                        uvw_d[r0:r1],
                        su_d,
                        sv_d,
                        plane_d,
                        flags_d[s0:],
                        table_d,
                        keys,
                        np.int64(count),
                        np.int32(C),
                        np.int32(m_u),
                        np.int32(m_v),
                    ),
                )
                self._sort(keys)
                _launch(
                    walk,
                    2 * count,
                    self.device,
                    (
                        keys,
                        weights_d,
                        box_d,
                        np.int64(2 * count),
                        np.int64(0),
                        np.int64(s0),
                        np.int32(n_pol),
                    ),
                )
            self.stream.synchronize()
            total_sums = sums.join()
            self.writing = True
            self.copy_boxes(table, box_d, grid, planes, extents, "down")
            self.stream.synchronize()
            sums.commit(total_sums)
        finally:
            sums.join(quiet=True)

    def _sort(self, keys):
        """``keys.sort()`` on the device (a method, so that tests can make a
        sort fail). CuPy's thrust allocator throws ``std::bad_alloc`` when the
        pool cannot give the sort its buffers, which reaches Python as a plain
        ``MemoryError``: the call is then routed ``"does not fit"``. The
        call's own count of its device memory includes the sort's buffers
        (``_sort_bytes``)."""
        self.stats["device_bytes"] = max(
            self.stats.get("device_bytes", 0), self.allocated + _sort_bytes(keys.size)
        )
        try:
            keys.sort()
        except self.cp.cuda.memory.OutOfMemoryError:
            raise
        except MemoryError as e:
            raise _DoesNotFit() from e


class _Sums:
    """The sum_weight terms of a grid call from the GPU's flags, added by
    ``_fold_sums`` (C++, without the GIL) in a thread into a copy of
    ``sum_weight``; ``commit`` writes the words that changed into the
    caller's."""

    def __init__(self, call):
        self.call = call
        self.thread = None
        self.error = None
        self.copy = np.array(call["sum_weight"], dtype=_F64, order="C", copy=True)

    def start(self, flags):
        args = dict(self.call)
        args["sum_weight"] = self.copy
        fast = _fast_entries()

        def work():
            try:
                fast._fold_sums(flags, 0, **args)
            except BaseException as e:  # re-raised by join
                self.error = e

        thread = threading.Thread(target=work, name="weights=gpu sums", daemon=True)
        try:
            thread.start()
        except RuntimeError as e:  # "can't start new thread": nothing written yet
            raise _DoesNotFit() from e
        self.thread = thread

    def join(self, quiet=False):
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        if self.error is not None and not quiet:
            error, self.error = self.error, None
            raise error
        return self.copy

    def commit(self, sums):
        target = self.call["sum_weight"]
        changed = sums.view(np.uint64) != np.ascontiguousarray(target).view(np.uint64)
        np.copyto(target, sums, where=changed)


class _Degrid(_Worker):
    """One ``degrid_imaging_weights`` call on the GPU: uvw on the device for
    the call; ``degrid_extents`` over every chunk (the boxes of the density
    planes); the boxes of the (plane, polarization) pairs that the call reads
    up; per chunk the data weights and the imaging weights up,
    ``weights_degrid``, the imaging weights back."""

    def names(self):
        trunc = "true" if self.call["truncate_uv_cells"] else "false"
        g = _TYPE[np.dtype(self.call["grid_imaging_weight"].dtype.type)]
        w = _TYPE[np.dtype(self.call["data_weight"].dtype.type)]
        return (f"degrid_extents<{trunc}>", f"weights_degrid<{g}, {trunc}, {w}>")

    def _run(self, functions):
        call = self.call
        extents_kernel, degrid = (functions[n] for n in self.names())
        grid, data_weight, out = (
            call["grid_imaging_weight"],
            call["data_weight"],
            call["imaging_weight"],
        )
        n_chan_g, n_pol_g, m_u, m_v = grid.shape
        n_pol = data_weight.shape[3]
        pol = np.array(call["pol_map"], dtype=np.int64, copy=True)
        n, C = self.samples, self.n_vis_chan
        chunk = min(self.chunk_rows * C, n)
        scale_u, scale_v, plane = _scales(call, m_u, m_v)
        briggs = np.array(call["briggs_factors"], dtype=_F64, copy=True)
        self.fit(
            self.rows * 24
            + 24 * C
            + 16 * n_chan_g
            + briggs.nbytes
            + 8 * pol.size
            + chunk * n_pol * (8 + data_weight.itemsize)
            + 8 * _runtime.POOL_UNIT
        )
        uvw_d = self.empty((self.rows, 3), _F64)
        su_d, sv_d, plane_d = (
            self.empty(C, _F64),
            self.empty(C, _F64),
            self.empty(C, np.int64),
        )
        pol_d, briggs_d = (
            self.empty(max(pol.size, 1), np.int64),
            self.empty(briggs.size, _F64),
        )
        extents = np.empty((n_chan_g, 4), np.int32)
        extents[:, 0::2], extents[:, 1::2] = np.iinfo(np.int32).max, -1
        extents_d = self.empty((n_chan_g, 4), np.int32)
        for d, h in (
            (uvw_d, call["uvw"]),
            (su_d, scale_u),
            (sv_d, scale_v),
            (plane_d, plane),
            (pol_d, pol),
            (briggs_d, briggs),
            (extents_d, extents),
        ):
            self.up(d, h)
        for r0 in range(0, self.rows, self.chunk_rows):
            r1 = min(self.rows, r0 + self.chunk_rows)
            _launch(
                extents_kernel,
                (r1 - r0) * C,
                self.device,
                (
                    uvw_d[r0:r1],
                    su_d,
                    sv_d,
                    plane_d,
                    extents_d,
                    np.int64((r1 - r0) * C),
                    np.int32(C),
                    np.int32(m_u),
                    np.int32(m_v),
                ),
            )
        self.down(extents, extents_d)
        self.stream.synchronize()
        read = sorted(set(pol.tolist()))
        pairs = [(a, p) for a in range(n_chan_g) for p in range(n_pol_g)]
        planes = [a if p in read else -1 for a, p in pairs]
        table, total = self.boxes(extents, planes)
        item = grid.dtype.itemsize
        self.stats["box_bytes"] = total * item
        # the boxes, their table and the chunk buffers still to come
        self.fit(
            total * item
            + table.nbytes
            + chunk * n_pol * (data_weight.itemsize + 8)
            + 4 * _runtime.POOL_UNIT
        )
        box_d = self.empty(max(total, 1), np.dtype(grid.dtype.type))
        table_d = self.empty(table.shape, np.int64)
        self.up(table_d, table)
        self.copy_boxes(table, box_d, grid, pairs, extents, "up")
        dw_d = self.empty(chunk * n_pol, np.dtype(data_weight.dtype.type))
        out_d = self.empty(chunk * n_pol, _F64)
        row_bytes = C * n_pol * 8  # imaging_weight's bytes per row
        w_row_bytes = C * n_pol * data_weight.itemsize
        chunks = 0
        for r0 in range(0, self.rows, self.chunk_rows):
            r1 = min(self.rows, r0 + self.chunk_rows)
            count = (r1 - r0) * C
            offset, nbytes = r0 * row_bytes, (r1 - r0) * row_bytes
            self.up(dw_d, data_weight, r0 * w_row_bytes, (r1 - r0) * w_row_bytes)
            self.up(out_d, out, offset, nbytes)
            _launch(
                degrid,
                count,
                self.device,
                (
                    uvw_d[r0:r1],
                    su_d,
                    sv_d,
                    plane_d,
                    pol_d,
                    briggs_d,
                    box_d,
                    table_d,
                    dw_d,
                    out_d,
                    np.int64(count),
                    np.int32(C),
                    np.int32(n_pol),
                    np.int32(pol.size),
                    np.int32(n_chan_g),
                    np.int32(n_pol_g),
                    np.int32(m_u),
                    np.int32(m_v),
                ),
            )
            self.writing = True  # from the first copy back on, part of imaging_weight may be written
            self.down(out, out_d, offset, nbytes)
            self.stream.synchronize()
            chunks += 1
        self.stats["chunks"] = chunks


# ---------------------------------------------------------------------------------------------- the prewarm
def _prewarm_calls():
    """The calls that ``python -m astroviper._kernels.gpu.prewarm`` runs on the
    GPU: each entry for each density-grid dtype (float32, float64), each cell
    rule (nearest, truncation) and each data-weight dtype (float32, float64),
    on a 64 x 64 grid of 2,000 samples (2 times x 100 baselines x 10
    channels), as ``(entry, kwargs)``."""
    rng = np.random.default_rng(0)
    n_time, n_baseline, n_chan, m = 2, 100, 10, 64
    frequency = np.linspace(0.95e9, 1.05e9, n_chan)
    delta_lm = np.array([-1.0e-4, 1.0e-4])
    # |u| up to 0.4 m cells: uvw * f * dl * m / c
    uvw = rng.uniform(-1.0, 1.0, (n_time, n_baseline, 3))
    uvw *= 0.4 * _SPEED_OF_LIGHT / (frequency.max() * 1.0e-4)
    shape = (n_time, n_baseline, n_chan, 1)
    weights = rng.uniform(0.5, 2.0, shape)
    chan_map = np.zeros(n_chan, np.int64)
    calls = []
    for dtype, truncate, wdtype in itertools.product(
        (_F32, _F64), (False, True), (_F32, _F64)
    ):
        common = dict(
            uvw=uvw,
            frequency_coord=frequency,
            chan_map=chan_map,
            n_uv=np.array([m, m]),
            delta_lm=delta_lm,
            truncate_uv_cells=truncate,
        )
        calls.append(
            (
                "grid_imaging_weights",
                dict(
                    common,
                    grid=np.zeros((1, 1, m, m), dtype),
                    sum_weight=np.zeros((1, 1)),
                    data_weights=weights.astype(wdtype),
                ),
            )
        )
        calls.append(
            (
                "degrid_imaging_weights",
                dict(
                    common,
                    imaging_weight=np.zeros(shape),
                    grid_imaging_weight=rng.uniform(0.0, 4.0, (1, 1, m, m)).astype(
                        dtype
                    ),
                    briggs_factors=np.stack([np.full((1, 1), 0.5), np.ones((1, 1))]),
                    pol_map=np.zeros(1, np.int64),
                    data_weight=weights.astype(wdtype),
                ),
            )
        )
    return calls


def _prewarm(limit=None):
    """Run :func:`_prewarm_calls` on the GPU (at a floor of 0), within the
    device memory limit ``limit``; ``RuntimeError`` when the GPU does not run
    one of them (``weights=fast`` not built, a call that does not fit)."""
    fast = _fast_entries()
    if fast is None:
        raise RuntimeError(
            "weights=gpu: weights=fast is not built, so the GPU runs no call"
        )
    for entry, kwargs in _prewarm_calls():
        reason, call = fast._accept(entry, **kwargs)
        if reason is None:
            reason = _routing(entry, call, 0, fast) or _declines(entry, call, fast)
        if reason is None:
            path, reason = _run(entry, call, (), kwargs, limit)
        if reason is not None:
            raise RuntimeError(
                f"weights=gpu: the GPU did not run the prewarm's {entry} call ({reason})"
            )
