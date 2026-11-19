"""
GPU gridder and degridder, selected by ``ASTROVIPER_KERNELS=grid=gpu``.

``anti_alias_grid``, ``anti_alias_grid_uv_sampling`` and ``anti_alias_degrid``
take the arguments of the reference binding (``gridders/anti_alias_grid_cpp``)
and change its arrays as it does. Let ref1 be the same call made to the
reference binding with ``processing_function_threads=1`` (``grid=ref1``), on
the calling thread's default floating-point environment (round to nearest,
subnormals kept). For every call that the GPU runs:

* ``anti_alias_grid`` and ``anti_alias_grid_uv_sampling``: every word of
  ``grid`` and ``normalization`` after the call is bit for bit ref1's, for any
  initial values (a grid that accumulates, a Taylor-term view such as
  ``grid[:, t:t + 1]``) and whatever thread count is passed. The words that
  ref1 does not touch keep their bytes.
* ``anti_alias_degrid``: every word of ``vis_data`` is bit for bit the
  reference's at any thread count (its samples are independent, so it is
  deterministic), the words it leaves alone included (a NaN on entry, a
  stencil whose kernel sum is not positive, a sample off the grid).
* NaNs are where ref1 has them, and they come from the CPU path. A grid or uv
  call in which the GPU would make a NaN (a grid word or a normalization
  term), or read past the kernel table, writes nothing and runs whole on the
  CPU path; a degrid chunk in which it would write a NaN is not written, and
  the CPU path runs the rows from that chunk on (``cpu_from_row``); a call
  whose initial normalization holds a NaN runs on the CPU path before the GPU
  starts. A NaN's sign and payload are then ref1's when the CPU path is ref1
  or the reference, and unspecified under ``grid=fast``.
* Signed zeros, subnormals and infinities are ref1's: each operation is the
  reference's own, rounded to nearest, and nothing is flushed.
* The results do not depend on the thread count, on how a call is split into
  chunks and launches, nor on the order in which the GPU's blocks run.

They are ref1's because the GPU makes, for each word, the reference's
operations on the reference's operands in the order of the reference at one
thread: the samples that add to a grid word in increasing (time, baseline,
channel) order, each with one add of the narrowed product of its kernel
values and datum (a sample that adds nothing to a word leaves its bits, -0.0
included), and each normalization word the chain of its terms, added on the
host in the same order.

Complex64 ``vis_data`` of ``anti_alias_grid``, which the reference binding
widens into a complex128 copy, is taken and widened exactly as it is read:
the one exception to "a conversion stays the reference's" (user decision U3).
The bits are those of ref1 given the same complex64 visibilities, without the
copy.

The CPU path is ``grid=fast`` when it is built: its raw entries
(``astroviper._kernels.fast.grid._grid_fast_ext``) give ref1's bits at every
thread count, and the calls they decline (those the reference would not run
as given) run on the reference as given. Without it (logged once), a routed
``anti_alias_grid`` or ``anti_alias_grid_uv_sampling`` call runs ref1, a routed
``anti_alias_degrid`` call runs the reference as given (it is deterministic),
and a declined call runs the reference as given.

Each call takes one path, reported to the kernel switch for its trace line:

``"gpu"``
    The GPU ran the call. Its trace line also has ``init_s`` (the seconds the
    call spent on the first use of CUDA and on compiling or loading its
    kernels), ``device_s`` (its work on the device), ``versions`` (the CUDA
    driver, runtime and NVRTC), ``chunks``, ``box_bytes``, ``device_bytes``,
    ``items``, ``launches`` and ``busiest_entries``, and for a degrid that
    finished on the CPU path, ``cpu_from_row``.
``"routed"``
    The GPU entries take the call as given, but the CPU path runs it, for the
    trace line's ``reason``: ``"empty"`` (no visibility), ``"floor"`` (fewer
    stencil updates, visibilities x support**2, than
    ``ASTROVIPER_KERNELS_GPU_GRID_MIN_UPDATES``), ``"pol_map"`` (``pol_map``
    is not ``arange(n_pol)`` with ``n_pol`` 1, 2 or 4), ``"support"`` (more
    than ``S_MAX``), ``"shape"`` (more channels than a chunk holds,
    ``CHUNK_SAMPLES``), ``"nan"`` (a NaN in the initial normalization, or one
    that the GPU would make), ``"device_busy"`` (another call holds the
    device), ``"does not fit"`` (in the device memory that is free and that
    ``CUPY_GPU_MEMORY_LIMIT`` allows, once the GPU kernels' caches are
    dropped) or ``"transfer"`` (moving the grid cells that the call reaches
    would cost more than the GPU saves). Its ``cpu_path`` says what ran it:
    ``"fast"``, ``"ref1"`` or ``"ref"`` (the reference as given).
``"declined"``
    The GPU entries do not take the call as given: every call that the
    reference binding would not run exactly as given (it raises, converts an
    argument into a copy or casts one with its own caster, or runs the call as
    undefined behaviour: an access out of bounds, an ``int`` overflow, an
    atomic add on a misaligned grid or normalization), a written array that
    shares memory with another argument, an array argument that is not
    exactly a ``numpy.ndarray`` (``n_uv`` and ``delta_lm`` included), and the
    calls that ``grid=fast`` declines (``frequency_coord`` and the maps
    one-dimensional of exactly their lengths, a ``support`` of 1 or more, an
    ``oversampling`` from 1 to 2**20, a kernel table long enough for any
    offset). ``reason`` names the argument, or is ``"arguments"`` (they do not
    bind to the reference's parameters), ``"int"`` (an extent, stride or index
    beyond C ``int``), ``"aliased"`` or ``"table"`` (the GPU found a kernel
    table index past its end); ``cpu_path`` is ``"fast"`` (``grid=fast`` took
    the call) or ``"ref"``.

What the GPU takes, ``grid=fast`` takes, and the reference runs as given: a
call that ``grid=fast`` declines is never the GPU's (the subset rule of
``tests/unit/kernels/grid_cases.py``).

Bit reproducibility (the same bits at any thread count and from run to run)
holds for the calls that the GPU runs or routes to ``grid=fast`` or ref1, not
for those that run the reference as given: the declined calls, and the routed
ones that ``grid=fast`` declines, which the reference grids with the threads
it is given, in whatever order they take the samples. The main such case of
real data, complex64 visibilities into ``anti_alias_grid`` (the first cycle
of a measurement set's data), is taken (U3), so a session whose calls bind
as given grids reproducibly from end to end.

``ASTROVIPER_KERNELS_GPU_GRID_MIN_UPDATES``
    The floor (default ``DEFAULT_MIN_UPDATES``, provisional until it is
    calibrated against ``grid=fast``): calls of fewer stencil updates run on
    the CPU path; 0 sends every call that the GPU can take to the GPU. Any
    other value than a count >= 0 raises ``ValueError`` at every call. The
    kernels plugin (``tests/kernels_plugin.py``) sets it to 0 for a
    ``grid=gpu`` session, so that the tests' small calls run on the GPU.

``processing_function_threads`` does not change the GPU's work or bits; it
keeps its meaning on the CPU path. Errors are not retried on the CPU: without
CuPy or a CUDA device the first call that runs on the GPU raises
``RuntimeError`` (an invalid ``CUPY_GPU_MEMORY_LIMIT`` raises ``ValueError``),
and so does a failing CUDA call, having written nothing (grid and uv) or
with ``rows_written`` (degrid); a failure while a grid or uv call copies its
result back may leave part of it written, and the exception's note says so.
The frames of such an exception are cleared of their variables
(``_runtime.clear_frames``), so that a kept exception holds no device memory.
Importing this module imports neither CuPy (the GPU runtime imports it at the
first call that runs on the GPU) nor a fast module (the CPU path imports
``grid=fast`` at its first call).
"""

import importlib
import logging
import operator
import threading
from typing import NamedTuple

import numpy as np

from astroviper._kernels import _knobs
from astroviper._kernels._switch import impl, report_path
from astroviper._kernels.gpu import _runtime

__all__ = [
    "CHUNK_SAMPLES",
    "DECLINED",
    "DEFAULT_MIN_UPDATES",
    "GPU",
    "MIN_UPDATES_ENV",
    "ROUTED",
    "S_MAX",
    "anti_alias_degrid",
    "anti_alias_grid",
    "anti_alias_grid_uv_sampling",
    "check_environment",
    "min_updates",
]

#: The paths of a call (see the module docstring).
GPU, ROUTED, DECLINED = "gpu", "routed", "declined"
#: Calls of fewer stencil updates run on the CPU path.
MIN_UPDATES_ENV = _knobs.GPU_FLOORS["grid"]
#: Provisional (about 200,000 visibilities at support 13), until the floor is
#: calibrated against grid=fast's per-call times.
DEFAULT_MIN_UPDATES = 2**25
#: The largest support that the GPU runs; larger ones are routed.
S_MAX = 32
#: The most samples (rows x channels) of a chunk: the sample field of a tile
#: key has 20 bits, so a call whose rows have more channels is routed.
CHUNK_SAMPLES = 2**20
#: grid=fast's static limit of the oversampling, which the GPU keeps (P3).
OVERSAMPLING_MAX = 2**20

#: What ran a call on the CPU path (its ``cpu_path``): grid=fast's raw
#: entries, the reference at one thread (``grid=ref1``), or the reference as
#: given.
FAST, REF1, REF = "fast", "ref1", "ref"
#: grid=fast's raw entries: each returns the path it took ("fast" or its
#: ``DECLINED``, having run nothing) and reports nothing to the switch.
FAST_EXTENSION = "astroviper._kernels.fast.grid._grid_fast_ext"

_logger = logging.getLogger("astroviper.kernels")
_INT_MAX = 2**31 - 1
_C64, _C128 = np.dtype(np.complex64), np.dtype(np.complex128)
_F32, _F64, _I64 = np.dtype(np.float32), np.dtype(np.float64), np.dtype(np.int64)
_GRID_ENTRIES = ("anti_alias_grid", "anti_alias_grid_uv_sampling")
_COMMON = ("uvw", "frequency_coord", "frequency_map", "time_map", "pol_map")
_SCALARS = ("support", "oversampling", "interpolation", "processing_function_threads")
_TAIL = ("cgk_1D", "n_uv", "delta_lm", *_SCALARS)
_WRITES = ("grid", "normalization")
#: The reference binding's parameters of each entry, in order (bindings.cpp).
_PARAMETERS = {
    "anti_alias_grid": (*_WRITES, "vis_data", *_COMMON, "weight", *_TAIL),
    "anti_alias_grid_uv_sampling": (*_WRITES, *_COMMON, "weight", *_TAIL),
    "anti_alias_degrid": ("grid", "vis_data", *_COMMON, *_TAIL),
}
#: The binding's defaults; the other parameters have none.
_DEFAULTS = {"interpolation": 0, "processing_function_threads": 1}
#: The arguments that each entry writes.
_WRITTEN = {
    "anti_alias_grid": _WRITES,
    "anti_alias_grid_uv_sampling": _WRITES,
    "anti_alias_degrid": ("vis_data",),
}
_LINEAR = 1  # KERNEL_LINEAR of kernel_lookup.hpp; any other value is nearest


def anti_alias_grid(*args, **kwargs):
    """``anti_alias_grid`` of the reference, with the same arguments and
    results: grids the visibilities into ``grid`` and ``normalization`` in
    place, on the GPU or on the CPU path (see the module docstring), which
    also raises the reference's exceptions."""
    return _call("anti_alias_grid", args, kwargs)


def anti_alias_grid_uv_sampling(*args, **kwargs):
    """``anti_alias_grid_uv_sampling`` of the reference, with the same
    arguments and results; see :func:`anti_alias_grid`."""
    return _call("anti_alias_grid_uv_sampling", args, kwargs)


def anti_alias_degrid(*args, **kwargs):
    """``anti_alias_degrid`` of the reference, with the same arguments and
    results: samples ``grid`` into ``vis_data`` in place; see
    :func:`anti_alias_grid`."""
    return _call("anti_alias_degrid", args, kwargs)


def min_updates():
    """``ASTROVIPER_KERNELS_GPU_GRID_MIN_UPDATES``: calls of fewer stencil
    updates (visibilities x support**2) run on the CPU path (default
    ``DEFAULT_MIN_UPDATES``; 0 sends every call that the GPU can take to the
    GPU). ``ValueError`` for a value that is not a count >= 0."""
    return _knobs.floor("grid", DEFAULT_MIN_UPDATES, "stencil update")


def check_environment():
    """The checks of ``python -m astroviper._kernels --check``, which touch no
    device: the floor and ``CUPY_GPU_MEMORY_LIMIT`` (``ValueError``), and that
    CuPy is installed and can find NVRTC and the CUDA headers
    (``RuntimeError``). ``grid=fast`` is not needed: without it the CPU path
    is the reference."""
    min_updates()
    _runtime.check_environment()


def _call(entry, args, kwargs):
    floor = min_updates()
    try:
        call = _bind(entry, args, kwargs)
    except _Declined as declined:
        return _on_cpu(entry, args, kwargs, DECLINED, declined.reason)
    reason = _routing(call, floor)
    if reason is not None:
        return _on_cpu(entry, args, kwargs, ROUTED, reason)
    return _run(call)


# ---------------------------------------------------------------------------------------------- binding
class _Declined(Exception):
    """The GPU entries do not take a call as given (``_bind``): ``reason``
    names the argument, or the rule, for the trace line."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class _Call(NamedTuple):
    """A call's arguments, as the reference binding takes them: the arrays
    are the caller's own (none is converted or copied)."""

    entry: str
    grid: np.ndarray  # complex64 or complex128 (m_time, m_chan, m_pol, m_u, m_v)
    normalization: np.ndarray | None  # float64 (m_time, m_chan, m_pol): grid, uv
    vis: np.ndarray | None  # complex (n_time, n_baseline, n_chan, n_pol): grid, degrid
    weight: np.ndarray | None  # float64, the visibilities' shape: grid, uv
    uvw: np.ndarray  # float64 (n_time, n_baseline, 3)
    frequency_coord: np.ndarray  # float64 (n_chan,)
    frequency_map: np.ndarray  # int64 (n_chan,), values in [0, m_chan)
    time_map: np.ndarray  # int64 (n_time,), values in [0, m_time)
    pol_map: np.ndarray  # int64 (n_pol,), values in [0, m_pol)
    cgk_1D: np.ndarray  # float64, at least _table_length values
    dl: float  # delta_lm[0] and delta_lm[1], as the binding reads them
    dm: float
    support: int
    oversampling: int
    interpolation: int
    threads: int  # processing_function_threads, for the CPU path

    @property
    def shape(self):
        """``(n_time, n_baseline, n_chan, n_pol)``."""
        return (*self.uvw.shape[:2], self.frequency_map.size, self.pol_map.size)

    @property
    def visibilities(self):
        n_time, n_baseline, n_chan, n_pol = self.shape
        return n_time * n_baseline * n_chan * n_pol

    @property
    def updates(self):
        """The stencil updates: visibilities x support**2."""
        return self.visibilities * self.support**2


def _int(value):
    """pybind11's conversion of ``value`` to a C int, or None where the GPU
    entries do not take ``value`` (another type than an integer, or out of
    range)."""
    if type(value) in (int, bool) or isinstance(value, np.integer):
        value = operator.index(value)
        return value if -_INT_MAX - 1 <= value <= _INT_MAX else None
    return None


def _typed(array, dtype):
    """Whether ``array_t<T, c_style>`` takes ``array`` without a copy: its
    dtype equivalent to ``dtype`` (NumPy's ``==``, as PyArray_EquivTypes) and
    C-contiguous."""
    return array.dtype == dtype and array.flags.c_contiguous


def _exceeds_int(grid_shape, vis_shape, uvw_shape):
    """Whether the reference's C ``int`` extents, strides or indices
    overflow: an extent, or a trailing product of the grid's shape, the
    normalization's (the grid's first three axes), the visibilities' or
    uvw's, above ``INT_MAX`` (grid-fast's rule; shapes only)."""
    sizes = [*grid_shape, *vis_shape, *uvw_shape]
    for shape in (grid_shape, grid_shape[:3], vis_shape, uvw_shape):
        product = 1
        for extent in reversed(shape):
            product *= extent
            sizes.append(product)
    return max(sizes, default=0) > _INT_MAX


def _table_length(support, oversampling, interpolation):
    """The kernel table values that the reference may read, for any offset:
    the linear lookup clamps its indices below ``os * (S // 2 + 1)``; the
    nearest one reads up to ``os * (S // 2) + ceil(os / 2)``, since an offset
    is at most half a cell plus an ulp of the position (grid-fast's rule)."""
    half = support // 2
    if interpolation == _LINEAR:
        return oversampling * (half + 1)
    return oversampling * half + (oversampling + 1) // 2 + 1


def _bind(entry, args, kwargs):
    """The call as the GPU runs it: its arguments as the reference binding
    takes them, or ``_Declined`` for every call that the binding would not run
    exactly as given and for those that grid=fast declines (see the module
    docstring). Reads the arguments only."""
    names = _PARAMETERS[entry]
    if len(args) > len(names):
        raise _Declined("arguments")
    bound = dict(zip(names, args, strict=False))
    for name, value in kwargs.items():
        if name not in names or name in bound:
            raise _Declined("arguments")
        bound[name] = value
    for name in names:
        if name not in bound:
            if name not in _DEFAULTS:
                raise _Declined("arguments")
            bound[name] = _DEFAULTS[name]
    arrays = {name: bound[name] for name in names if name not in _SCALARS}
    for name, array in arrays.items():
        if type(array) is not np.ndarray:
            raise _Declined(name)
    scalars = {name: _int(bound[name]) for name in _SCALARS}
    for name, value in scalars.items():
        if value is None:
            raise _Declined(name)

    grid, writes = arrays["grid"], entry in _GRID_ENTRIES
    if not (
        grid.ndim == 5
        and grid.flags.c_contiguous
        and (grid.dtype is _C64 or grid.dtype is _C128)  # the binding's .is()
        and (not writes or (grid.flags.writeable and grid.flags.aligned))
    ):
        raise _Declined("grid")
    uvw = arrays["uvw"]
    if not (_typed(uvw, _F64) and uvw.ndim == 3 and uvw.shape[2] == 3):
        raise _Declined("uvw")
    for name in ("frequency_map", "time_map", "pol_map"):
        if not (_typed(arrays[name], _I64) and arrays[name].ndim == 1):
            raise _Declined(name)
    n_time, n_baseline = uvw.shape[:2]
    shape = (n_time, n_baseline, arrays["frequency_map"].size, arrays["pol_map"].size)
    if arrays["time_map"].size != n_time:
        raise _Declined("time_map")
    if _exceeds_int(grid.shape, shape, uvw.shape):
        raise _Declined("int")
    if writes:
        normalization = arrays["normalization"]
        if not (
            _typed(normalization, _F64)
            and normalization.flags.writeable
            and normalization.flags.aligned
            and normalization.shape == grid.shape[:3]
        ):
            raise _Declined("normalization")
        if not (_typed(arrays["weight"], _F64) and arrays["weight"].shape == shape):
            raise _Declined("weight")
    if "vis_data" in arrays:
        vis = arrays["vis_data"]
        if entry == "anti_alias_grid":  # complex128, or complex64 (U3)
            taken = vis.dtype in (_C128, _C64)
        else:  # the binding's .is(), and written in place
            taken = (vis.dtype is _C64 or vis.dtype is _C128) and vis.flags.writeable
        if not (taken and vis.flags.c_contiguous and vis.shape == shape):
            raise _Declined("vis_data")
    frequency_coord = arrays["frequency_coord"]
    if not (
        _typed(frequency_coord, _F64)
        and frequency_coord.ndim == 1
        and frequency_coord.size == shape[2]
    ):
        raise _Declined("frequency_coord")
    m_time, m_chan, m_pol = grid.shape[:3]
    for name, planes in (
        ("frequency_map", m_chan),
        ("time_map", m_time),
        ("pol_map", m_pol),
    ):
        values = arrays[name]
        if values.size and not (0 <= values.min() and values.max() < planes):
            raise _Declined(name)

    support, oversampling = scalars["support"], scalars["oversampling"]
    interpolation = scalars["interpolation"]
    if support < 1:
        raise _Declined("support")
    if not 1 <= oversampling <= OVERSAMPLING_MAX:
        raise _Declined("oversampling")
    if oversampling * (support // 2 + 1) > _INT_MAX:
        raise _Declined("support")
    cgk_1D = arrays["cgk_1D"]
    if not (
        _typed(cgk_1D, _F64)
        and cgk_1D.ndim == 1
        and cgk_1D.size >= _table_length(support, oversampling, interpolation)
    ):
        raise _Declined("cgk_1D")
    if arrays["n_uv"].dtype.kind not in ("i", "u"):  # unused; its forcecast is exact
        raise _Declined("n_uv")
    delta_lm = arrays["delta_lm"]
    if not (
        delta_lm.dtype in (_F64, _F32) and delta_lm.ndim == 1 and delta_lm.size >= 2
    ):
        raise _Declined("delta_lm")
    # The arrays the call writes may share no memory with another argument.
    for name in _WRITTEN[entry]:
        for other, array in arrays.items():
            if other != name and np.may_share_memory(arrays[name], array):
                raise _Declined("aliased")

    return _Call(
        entry,
        grid,
        arrays.get("normalization"),
        arrays.get("vis_data"),
        arrays.get("weight"),
        uvw,
        frequency_coord,
        arrays["frequency_map"],
        arrays["time_map"],
        arrays["pol_map"],
        cgk_1D,
        float(delta_lm[0]),  # the forcecast to float64 is exact
        float(delta_lm[1]),
        support,
        oversampling,
        interpolation,
        scalars["processing_function_threads"],
    )


def _routing(call, floor):
    """The reason to run a call that ``_bind`` took on the CPU path, or None
    (the GPU runs it): the rules that need no device, in this order."""
    if call.visibilities == 0:
        return "empty"
    if call.updates < floor:
        return "floor"
    n_pol = call.pol_map.size
    if n_pol not in (1, 2, 4) or not np.array_equal(call.pol_map, np.arange(n_pol)):
        return "pol_map"
    if call.support > S_MAX:
        return "support"
    if call.frequency_map.size > CHUNK_SAMPLES:
        return "shape"
    if call.normalization is not None and np.isnan(call.normalization).any():
        return "nan"
    return None


# ---------------------------------------------------------------------------------------------- the CPU path
_fast_lock = threading.Lock()
_fast = None  # grid=fast's raw entries; False once their import failed


def _fast_entries():
    """grid=fast's raw entries (``FAST_EXTENSION``), or None when they are not
    built: imported at the first call that runs on the CPU path. A failed
    import is logged once and not retried."""
    global _fast
    if _fast is None:
        with _fast_lock:
            if _fast is None:
                try:
                    _fast = importlib.import_module(FAST_EXTENSION)
                except ImportError as e:
                    _logger.warning(
                        "grid=gpu: grid=fast is not available (%s); the calls "
                        "that the GPU does not run run on the reference, "
                        "anti_alias_grid and anti_alias_grid_uv_sampling at one "
                        "thread when they are routed",
                        e,
                    )
                    _fast = False
    return _fast or None


def _on_cpu(entry, args, kwargs, path, reason):
    """Run the call on the CPU path (see the module docstring) as given.

    The call's ``path``, ``reason`` and ``cpu_path`` are reported before each
    stage that may raise, so that its trace line names them whatever happens,
    and again once grid=fast's raw entry has returned the path it took (P4).
    """
    fast = _fast_entries()
    if fast is not None:
        report_path("grid", path, reason=reason, cpu_path=FAST)
        if getattr(fast, entry)(*args, **kwargs) != fast.DECLINED:
            report_path("grid", path, reason=reason, cpu_path=FAST)
            return None
        cpu_path = REF
    elif path == ROUTED and entry in _GRID_ENTRIES:
        cpu_path = REF1
    else:
        cpu_path = REF
    report_path("grid", path, reason=reason, cpu_path=cpu_path)
    return impl("grid", entry, cpu_path)(*args, **kwargs)


# ---------------------------------------------------------------------------------------------- the GPU
def _run(call):
    """Run on the GPU a call that ``_bind`` took and ``_routing`` kept there.

    The seam of the device run (the extents pass, the box of grid cells that
    the call reaches, the kernels of ``cuda/grid_exact.cu`` and the
    write-back), which the lane's next steps fill in. No registry row selects
    this module until then, and a direct call that the GPU would run raises
    ``NotImplementedError`` before it touches an array.
    """
    raise NotImplementedError(
        f"grid=gpu: {call.entry} has no device run yet (cuda/grid_exact.cu)"
    )
