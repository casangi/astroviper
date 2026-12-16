"""
GPU gridder and degridder, selected by ``kernels="grid=gpu"``.

``anti_alias_grid``, ``anti_alias_grid_uv_sampling`` and ``anti_alias_degrid``
take the arguments of the reference binding (``gridders/anti_alias/anti_alias_grid_cpp``)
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
as given) run on the reference as given, as does a call with a keyword
``isa`` (their own option, which the reference refuses). Without it (logged
once), a routed ``anti_alias_grid`` or ``anti_alias_grid_uv_sampling`` call
runs ref1, a routed ``anti_alias_degrid`` call runs the reference as given
(it is deterministic), and a declined call runs the reference as given.

Each call takes one path, reported to the kernel switch for its trace line:

``"gpu"``
    The GPU ran the call. Its trace line also has ``init_s`` (the seconds the
    call spent on the first use of CUDA and on compiling or loading its
    kernels), ``device_s`` (its work on the device), ``versions`` (the CUDA
    driver, runtime and NVRTC), ``chunks`` (those the GPU ran), ``box_bytes``
    (the grid cells the call reaches), ``device_bytes`` (its device memory
    at the peak; the grid entries count the buffers of their sorts as
    ``_sort_bytes`` estimates them), and for the grid entries ``items``,
    ``launches`` and ``busiest_entries``. A degrid that
    finished on the CPU path also has ``cpu_from_row`` (the first row, time
    x baseline in C order, that the CPU path ran), its ``reason`` (``"nan"``,
    ``"table"`` or ``"does not fit"``) and ``cpu_path``.
``"routed"``
    The GPU entries take the call as given, but the CPU path runs it, for the
    trace line's ``reason``: ``"empty"`` (no visibility), ``"floor"`` (fewer
    stencil updates, visibilities (n_time x n_baseline x n_chan x n_pol,
    polarizations counted) x support**2, than ``gpu_min_size``, the
    option of :func:`bind`, ``kernels["gpu_min_size"]["grid"]``; default
    ``DEFAULT_MIN_SIZE``), ``"pol_map"`` (``pol_map``
    is not ``arange(n_pol)`` with ``n_pol`` 1, 2 or 4), ``"support"`` (more
    than ``S_MAX``), ``"shape"`` (more channels than a chunk holds,
    ``CHUNK_SAMPLES``), ``"nan"`` (a NaN in the initial normalization, or one
    that the GPU would make), ``"device_busy"`` (another call holds the
    device), ``"does not fit"`` (in the device memory that is free and that
    its ``gpu_memory_limit`` (and CuPy's pool limit) allows, once the GPU
    kernels' caches are dropped) or ``"transfer"`` (moving the grid cells
    that the call reaches would cost more than the GPU saves). Its
    ``cpu_path`` says what ran it:
    ``"fast"``, ``"ref1"`` or ``"ref"`` (the reference as given).
``"declined"``
    The GPU entries do not take the call as given: every call that the
    reference binding would not run exactly as given (it raises, converts an
    argument into a copy or casts one with its own caster, or runs the call as
    undefined behaviour: an access out of bounds, an ``int`` overflow), a
    misaligned grid or normalization (the reference serialises its adds to
    those through a lock), a written array that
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

The floor, ``gpu_min_size`` (default ``DEFAULT_MIN_SIZE``, 156,000,000
stencil updates: about 920,000 visibilities at support 13, where the GPU
becomes faster than ``grid=fast`` at 6 threads, plus 20 %; set from
``grid=fast``'s measured times at Cygnus A's shape, so provisional until it
is measured against a built ``grid=fast``): calls of fewer stencil updates
run on the CPU path; 0 sends every call that the GPU can take to the GPU (the
transfer rule too is then off). :func:`bind` validates it. The kernels plugin
(``tests/kernels_plugin.py``) sets it to 0 for a ``grid=gpu`` session, so
that the tests' small calls run on the GPU.

``python -m astroviper._kernels.gpu.prewarm`` runs one small call of each
production signature on the GPU (``_prewarm_calls``), which compiles their
kernels (or loads them from CuPy's cache) ahead of the first timed call.

``processing_function_threads`` does not change the GPU's work or bits; it
keeps its meaning on the CPU path. Errors are not retried on the CPU: without
CuPy or a CUDA device the first call that runs on the GPU raises
``RuntimeError``, and so does a failing CUDA call, having written nothing (grid and uv) or
with ``rows_written`` (degrid); a failure while a grid or uv call copies its
result back may leave part of it written, and the exception's note says so.
The frames of such an exception are cleared of their variables
(``_runtime.clear_frames``), so that a kept exception holds no device memory.
Importing this module imports neither CuPy (the GPU runtime imports it at the
first call that runs on the GPU) nor a fast module (the CPU path imports
``grid=fast`` at its first call).
"""

import functools
import importlib
import logging
import operator
import threading
import time
from typing import NamedTuple

import numpy as np

from astroviper._kernels._switch import impl, report_path
from astroviper._kernels.gpu import _runtime

__all__ = [
    "BAND",
    "BATCH",
    "CHUNK_SAMPLES",
    "DECLINED",
    "DEFAULT_MIN_SIZE",
    "FOLD_PIECE",
    "GPU",
    "MIN_CHUNK_SAMPLES",
    "PREWARM_KERNELS",
    "ROUTED",
    "SPLIT_ENTRIES",
    "S_MAX",
    "U",
    "WINDOW_ENTRIES",
    "anti_alias_degrid",
    "anti_alias_grid",
    "anti_alias_grid_uv_sampling",
    "bind",
    "check_environment",
]

#: The paths of a call (see the module docstring).
GPU, ROUTED, DECLINED = "gpu", "routed", "declined"
#: The default of ``gpu_min_size``, in stencil updates (calls of fewer run on
#: the CPU path): 1.2 x the crossover with grid=fast at 6 threads, 130 M
#: stencil updates
#: (RTX 3090 and 6 CPU threads, warm grids, anti_alias_grid of complex128):
#: grid=gpu's measured time per call over prefixes of 2,000 to 1,262,520
#: visibilities of a simulated Cygnus A observation at support 13 on a
#: 4800 x 4800 grid (17.6 ms at 9.5 M updates, 26.3 ms at 75.9 M, 33.3 ms
#: at 142.2 M, 42.3 ms at 213.4 M), against a linear model of grid=fast,
#: 0.35 ms + 0.243 ns per update (its measured median of 52.3 ms at 213.4 M
#: and its fixed cost per call), until it is measured against a built
#: grid=fast. About 920,000 visibilities at support 13; the degrid's own
#: crossover is lower (67 M).
DEFAULT_MIN_SIZE = 156_000_000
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
    return _call("anti_alias_grid", None, None, args, kwargs)


def anti_alias_grid_uv_sampling(*args, **kwargs):
    """``anti_alias_grid_uv_sampling`` of the reference, with the same
    arguments and results; see :func:`anti_alias_grid`."""
    return _call("anti_alias_grid_uv_sampling", None, None, args, kwargs)


def anti_alias_degrid(*args, **kwargs):
    """``anti_alias_degrid`` of the reference, with the same arguments and
    results: samples ``grid`` into ``vis_data`` in place; see
    :func:`anti_alias_grid`."""
    return _call("anti_alias_degrid", None, None, args, kwargs)


def bind(entry, *, gpu_min_size=None, gpu_memory_limit=None):
    """Entry ``entry`` of this module with its options.

    Parameters
    ----------
    entry : str
        ``"anti_alias_grid"``, ``"anti_alias_grid_uv_sampling"`` or
        ``"anti_alias_degrid"``.
    gpu_min_size : int or None
        The calls of fewer stencil updates (visibilities, n_time x n_baseline
        x n_chan x n_pol with the polarizations counted, x support**2) run on
        the CPU path; 0 sends every call that the GPU can take to the GPU (and
        turns the transfer rule off). None: ``DEFAULT_MIN_SIZE``.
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
        "anti_alias_grid": anti_alias_grid,
        "anti_alias_grid_uv_sampling": anti_alias_grid_uv_sampling,
        "anti_alias_degrid": anti_alias_degrid,
    }.get(entry)
    if function is None:
        raise ValueError(
            f"{entry!r} is not an entry of {__name__}: anti_alias_grid, "
            "anti_alias_grid_uv_sampling, anti_alias_degrid"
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
    (``RuntimeError``). ``grid=fast`` is not needed: without it the CPU path
    is the reference."""
    _runtime.check_environment()


def _call(entry, floor, limit, args, kwargs):
    """A call of ``entry`` with the floor (None: ``DEFAULT_MIN_SIZE``) and the
    device memory limit of :func:`bind`."""
    floor = DEFAULT_MIN_SIZE if floor is None else floor
    try:
        call = _bind(entry, args, kwargs)
    except _Declined as declined:
        return _on_cpu(entry, args, kwargs, DECLINED, declined.reason)
    reason = _routing(call, floor)
    if reason is not None:
        return _on_cpu(entry, args, kwargs, ROUTED, reason)
    _run(call, floor, limit)
    return None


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
    n_uv: np.ndarray  # the caller's, for the CPU path (unused by the reference)
    delta_lm: np.ndarray  # the caller's, for the CPU path
    args: tuple  # the call as given, for the CPU path
    kwargs: dict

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
        delta_lm.dtype in (_F64, _F32) and delta_lm.ndim == 1 and delta_lm.size == 2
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
        arrays["n_uv"],
        delta_lm,
        args,
        kwargs,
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


def _on_cpu(entry, args, kwargs, path, reason, **fields):
    """Run the call on the CPU path (see the module docstring) as given.

    The call's ``path``, ``reason`` and ``cpu_path`` (and ``fields``) are
    reported before each stage that may raise, so that its trace line names
    them whatever happens, and again once grid=fast's raw entry has returned
    the path it took (P4).
    """
    fast = _fast_entries()
    # A keyword named isa is not one of the reference's, which refuses it;
    # grid=fast's raw entries would take it as their own option.
    if fast is not None and "isa" not in kwargs:
        report_path("grid", path, reason=reason, cpu_path=FAST, **fields)
        if getattr(fast, entry)(*args, **kwargs) != fast.DECLINED:
            report_path("grid", path, reason=reason, cpu_path=FAST, **fields)
            return None
        cpu_path = REF
    elif path == ROUTED and entry in _GRID_ENTRIES:
        cpu_path = REF1
    else:
        cpu_path = REF
    report_path("grid", path, reason=reason, cpu_path=cpu_path, **fields)
    return impl("grid", entry, cpu_path)(*args, **kwargs)


def _rest_on_cpu(call, row, reason, fields):
    """Run the rows ``[row, n_time * n_baseline)`` of a degrid call on the CPU
    path, on the caller's arrays: as at most two calls of whole slices, the
    rest of ``row``'s time from its baseline on, then the later times (each
    sample of the degrid is independent of the others). Each is reported as
    the call's path ``"gpu"``, with ``reason``, ``cpu_from_row`` and
    ``fields``."""
    n_time, n_baseline = call.uvw.shape[:2]
    t, b = divmod(row, n_baseline)
    pieces = []
    if b:
        pieces.append((slice(t, t + 1), slice(b, None)))
        t += 1
    if t < n_time:
        pieces.append((slice(t, None), slice(None)))
    for times, baselines in pieces:
        args = (
            call.grid,
            call.vis[times, baselines],
            call.uvw[times, baselines],
            call.frequency_coord,
            call.frequency_map,
            call.time_map[times],
            call.pol_map,
            call.cgk_1D,
            call.n_uv,
            call.delta_lm,
            call.support,
            call.oversampling,
            call.interpolation,
            call.threads,
        )
        _on_cpu(call.entry, args, {}, GPU, reason, cpu_from_row=row, **fields)


# ---------------------------------------------------------------------------------------------- the GPU
#: The fewest samples that a chunk is shrunk to (or ``CHUNK_SAMPLES``, when
#: smaller) before a call that does not fit in the device memory is routed.
MIN_CHUNK_SAMPLES = 2**16
#: A group's box of grid cells spans whole bands of ``BAND`` grid rows (u)
#: and whole tile columns of ``TILE_V`` grid columns (v); the gridder's
#: write-back copies the runs of non-empty tile columns of each band.
BAND, TILE_V = 8, 4
#: The gridder's tiles: ``TILE_U`` grid rows by 4 columns (2 or 4
#: polarizations, two planes per block) or by 8 (one polarization).
TILE_U = 4
#: A tile of at least ``SPLIT_ENTRIES`` keys (samples whose stencils touch
#: it) is two work items, its real and its imaginary words, which run on two
#: multiprocessors (anti_alias_grid; the uv sampling grid has real words only).
SPLIT_ENTRIES = 4096
#: A work item's keys run in launch windows of at most ``WINDOW_ENTRIES``
#: (window k of every item in launch k), which bounds a launch's time.
WINDOW_ENTRIES = 2**16
#: The tile kernel stages ``BATCH`` keys at a time in shared memory and
#: unrolls its loop over them by ``U``.
BATCH, U = 128, 4
#: The normalization terms are copied to the host and added there in pieces
#: of at most ``FOLD_PIECE`` terms (one reused buffer of 8 * FOLD_PIECE bytes).
FOLD_PIECE = 2**16
#: The transfer rule: a call runs on the CPU path when moving its box (up,
#: and its runs back) costs more than the GPU saves, ``box_bytes *
#: _NS_PER_BOX_BYTE > updates * (_NS_PER_UPDATE_CPU - _NS_PER_UPDATE_GPU)``
#: nanoseconds (not at a floor of 0). On the machine and calls of
#: ``DEFAULT_MIN_SIZE``: a least-squares fit of grid=gpu's measured time
#: per anti_alias_grid call over 16 Cygnus A calls (prefixes, rows thinned
#: to the outer spiral, coverage scaled x2 and x3: 0.34 M to 213 M updates,
#: boxes of 13.8 to 248 MB) is 7.2 ms + 0.128 ns per update + 0.297 ns per
#: box byte (the box's upload alone is 0.086 ns per byte warm, 0.240
#: fresh); grid=fast at 6 threads takes 0.243 ns per update (its model
#: above) until it is measured. The degrid applies the same rule with these
#: gridder constants, which are not fitted to it: it copies no box back and
#: saves less per update (measured 0.050 ns per update on the GPU, against
#: 0.101 in grid=fast's model), so its decisions are provisional too.
_NS_PER_BOX_BYTE = 0.30
_NS_PER_UPDATE_GPU = 0.13
_NS_PER_UPDATE_CPU = 0.24

_THREADS = 128  # per block of the kernels (their __launch_bounds__)
_WARP = 32  # threads per block of the tile kernel (TILE_U x 4 x 2 or x 8 x 1)
_SAMPLE_BITS = 20  # the sample field of a tile key (cuda/grid_exact.cu)
_BLOCKS_PER_SM = 8  # of the extents pass, whose threads loop over their samples
_PRELUDE = "exact_fp.cuh"
_FLAG_NAN, _FLAG_TABLE = 0, 1  # the flags of cuda/grid_exact.cu
_SPEED_OF_LIGHT = 299792458.0  # the reference's c (anti_alias_degrid.cpp:29)
_POOL_ALIGNMENT = 512  # CuPy's memory pool rounds every allocation up to it
_PART = {_C64: _F32, _C128: _F64}  # the type of a complex dtype's parts
_TYPE = {_F32: "float", _F64: "double"}
_logged = set()


def _aligned(nbytes):
    return -(-nbytes // _POOL_ALIGNMENT) * _POOL_ALIGNMENT


def _sort_bytes(n, itemsize):
    """The device memory that ``ndarray.sort`` of ``n`` keys of ``itemsize``
    bytes takes from the pool beside them: thrust's second buffer of the keys
    and its scratch (M, CuPy 14: 8.27 bytes a key for 2**22 uint64 keys and
    4.27 for int32 ones; 51,712 bytes for 4,096 uint64 keys)."""
    return _aligned(n * itemsize) + n * 5 // 16 + 2**17


def _log_once(key, message, *args):
    if key not in _logged:
        _logged.add(key)
        _logger.warning(message, *args)


def _launch(kernel, blocks, args, threads=_THREADS):
    """One launch of ``kernel`` on the current stream, ``blocks`` an int or a
    tuple (a module function, so that tests can make a launch fail)."""
    kernel(blocks if isinstance(blocks, tuple) else (blocks,), (threads,), args)


def _item_order(cost):
    """The order in which the gridder's work items run: heaviest first (by
    ``cost``, keys x words), ties in tile order (a module function, so that
    tests can reorder the items, which changes no bit)."""
    return np.argsort(-cost, kind="stable")


_TRACED = ("device_s", "versions", "chunks", "box_bytes", "device_bytes")
_TRACED += ("items", "launches", "busiest_entries")


def _fields(stats):
    """The trace fields of a call that the GPU ran, from its ``stats``."""
    fields = {"init_s": stats.get("open_s", 0.0) + stats.get("module_s", 0.0)}
    for key in _TRACED:
        if key in stats:
            fields[key] = stats[key]
    return fields


def _run(call, floor, limit=None):
    """Run on the GPU a call that ``_bind`` took and ``_routing`` kept there
    at the floor ``floor`` (whose 0 also turns the transfer rule off), within
    the device memory limit ``limit`` (``Device.available``'s; None: CuPy's
    pool limit only).

    The call holds the device lock while it runs; when another call holds it,
    it runs on the CPU path instead (``"routed"``, reason ``"device_busy"``:
    the CPU path gives the GPU's bits). The device's part may end early (see
    the module docstring): then, with the lock released, the CPU path runs
    the whole call (``"transfer"``, ``"does not fit"``, ``"nan"``,
    ``"table"``), or the rows that the GPU has not written (``cpu_from_row``,
    the degrid only). Returns the call's path and reason: ``("gpu", None)``
    when the GPU ran all of it, ``("gpu", reason)`` when the CPU path ran its
    later rows, else the path and reason with which the CPU path ran it.
    """
    worker = _Degridder if call.entry == "anti_alias_degrid" else _Gridder
    stats = {}
    t0 = time.perf_counter()
    try:
        device = _runtime.require_device()
    finally:
        stats["open_s"] = time.perf_counter() - t0
    with _runtime.claim(device, "grid") as held:
        if held:
            report_path("grid", GPU, **_fields(stats))
            try:
                with device.cp.cuda.Device(device.id), device.stream:
                    rest = worker(device, call, stats, floor, limit).run()
            finally:
                report_path("grid", GPU, **_fields(stats))
    if not held:
        _on_cpu(call.entry, call.args, call.kwargs, ROUTED, _runtime.DEVICE_BUSY)
        return ROUTED, _runtime.DEVICE_BUSY
    if rest is None:
        return GPU, None
    path, reason, row = rest
    if row is None:
        _on_cpu(call.entry, call.args, call.kwargs, path, reason)
        return path, reason
    _rest_on_cpu(call, row, reason, _fields(stats))
    return GPU, reason


class _Device:
    """What the GPU runs of a call that it takes: the device's work on the
    call's arrays, shared by the gridder and the degridder.

    The extents pass places every sample as the reference does and finds,
    per group (a time plane and a channel plane of the grid that the call's
    samples reach, dense-indexed), the first and last grid rows and columns
    of its stencil centres. Each group's box is its polarization planes of
    the grid cells that its stencils reach, widened to whole bands
    (``BAND``) and tile columns (``TILE_V``); the boxes are copied up from
    the caller's grid plane by plane (``memcpy2DAsync``), reading it only.
    Host and device memory are copied by the CUDA runtime on the device's
    stream, the device's into CuPy arrays, the host's from and into the
    caller's arrays (as their bytes: misaligned arrays need no copy).

    Once the boxes are known, the call runs on the CPU path when they cost
    more to copy up than the GPU saves (``transfers``), or when they and the
    smallest chunk do not fit in the device memory that a call may still
    take (``plan``); otherwise its chunks are the largest that fit.
    """

    def __init__(self, device, call, stats, floor, limit=None):
        self.device, self.cp, self.call, self.stats = device, device.cp, call, stats
        self.floor, self.limit = floor, limit
        self.runtime = device.cp.cuda.runtime
        self.stream = device.stream
        stats.update(versions=device.versions, chunks=0, box_bytes=0, device_bytes=0)
        n_time, n_baseline, self.n_chan, self.n_pol = call.shape
        self.rows = n_time * n_baseline  # (time, baseline) rows, in C order
        self.m_u, self.m_v = call.grid.shape[3:]
        self.buffers = {}  # the call's device arrays, freed at its end
        t_planes, t_group = np.unique(call.time_map, return_inverse=True)
        c_planes, c_group = np.unique(call.frequency_map, return_inverse=True)
        self.t_planes, self.c_planes = t_planes, c_planes
        self.n_groups = t_planes.size * c_planes.size
        self.host = {
            "t_group": t_group.astype(np.int32),
            "c_group": c_group.astype(np.int32),
            # The reference's uv scales (anti_alias_degrid.cpp:35-39), the
            # same operations in the same order.
            "scale_u": -(call.frequency_coord * call.dl * self.m_u) / _SPEED_OF_LIGHT,
            "scale_v": -(call.frequency_coord * call.dm * self.m_v) / _SPEED_OF_LIGHT,
            "table": call.cgk_1D,
        }
        self.uvw_rows = call.uvw.reshape(self.rows, 3, copy=False)

    def chunk_rows(self, samples):
        """The rows of a chunk of at most ``samples`` samples (one at least)."""
        return min(self.rows, max(1, samples // self.n_chan))

    def empty(self, name, shape, dtype):
        """A new device array of the call, kept as ``buffers[name]``."""
        array = self.buffers[name] = self.cp.empty(shape, dtype)
        return array

    def up(self, device_array, host):
        """Copy the C-contiguous host array ``host`` into ``device_array``."""
        self.runtime.memcpyAsync(
            device_array.data.ptr,
            host.ctypes.data,
            host.nbytes,
            self.runtime.memcpyHostToDevice,
            self.stream.ptr,
        )

    def down(self, host, device_array):
        """Copy ``device_array`` into the C-contiguous host array ``host``,
        and wait for it."""
        self.runtime.memcpyAsync(
            host.ctypes.data,
            device_array.data.ptr,
            host.nbytes,
            self.runtime.memcpyDeviceToHost,
            self.stream.ptr,
        )
        self.stream.synchronize()

    def upload(self, name, host):
        """A device copy of ``host``, kept as ``buffers[name]``."""
        array = self.empty(name, host.shape, host.dtype)
        self.up(array, host)
        return array

    def tables(self):
        """The call's small tables on the device (``O(n_time + n_chan)``)."""
        for name, host in self.host.items():
            self.upload(name, host)

    def extents(self, kernel, rows):
        """``(u min, u max, v min, v max)`` of the stencil centres of each
        group, ``(n_groups, 4)`` int32 (``u max`` -1 for a group without a
        placed sample), from the extents pass in chunks of ``rows`` rows.
        With one chunk, the call's uvw stays on the device
        (``buffers["uvw"]``)."""
        b, i32, i64 = self.buffers, np.int32, np.int64
        initial = np.array([_INT_MAX, -1, _INT_MAX, -1], np.int32)
        ext = self.upload("ext", np.tile(initial, self.n_groups))
        n_chan, n_baseline = self.n_chan, self.call.uvw.shape[1]
        for r0 in range(0, self.rows, rows):
            r1 = min(self.rows, r0 + rows)
            uvw = self.upload("uvw", self.uvw_rows[r0:r1])
            samples = (r1 - r0) * n_chan
            blocks = min(-(-samples // _THREADS), _BLOCKS_PER_SM * self.device.sm_count)
            _launch(
                kernel,
                blocks,
                (
                    uvw,
                    b["scale_u"],
                    b["scale_v"],
                    i32(n_chan),
                    i32(n_baseline),
                    i64(r0),
                    i64(samples),
                    i32(self.m_u),
                    i32(self.m_v),
                    b["t_group"],
                    b["c_group"],
                    i32(self.c_planes.size),
                    ext,
                ),
            )
        if r1 - r0 < self.rows:
            del b["uvw"]
        host = np.empty(4 * self.n_groups, np.int32)
        self.down(host, ext)
        return host.reshape(self.n_groups, 4)

    def boxes(self, ext):
        """The groups' boxes: ``(groups, box_bytes)``, where ``groups`` is
        ``(n_groups, 5)`` int64, per group the element offset of its first
        plane in the box, the elements per plane, its first grid row and
        column, and its columns (zeros for a group without a placed
        sample)."""
        support, sc = self.call.support, self.call.support // 2
        umin, umax, vmin, vmax = ext.astype(np.int64).T
        live = umax >= 0
        u0 = np.where(live, (umin - sc) // BAND * BAND, 0)
        u1 = np.where(
            live, np.minimum(self.m_u, -(-(umax - sc + support) // BAND) * BAND), 0
        )
        v0 = np.where(live, (vmin - sc) // TILE_V * TILE_V, 0)
        v1 = np.where(
            live, np.minimum(self.m_v, -(-(vmax - sc + support) // TILE_V) * TILE_V), 0
        )
        cols = v1 - v0
        plane = (u1 - u0) * cols
        sizes = self.n_pol * plane
        base = np.cumsum(sizes) - sizes
        groups = np.ascontiguousarray(np.stack([base, plane, u0, v0, cols], axis=1))
        return groups, int(sizes.sum()) * self.call.grid.itemsize

    def upload_box(self, box, groups, stream=None):
        """Copy each group's box up from the caller's grid, plane by plane, on
        ``stream`` (default the device's)."""
        stream = self.stream if stream is None else stream
        grid = self.call.grid
        item, (m_chan, m_pol, m_u, m_v) = grid.itemsize, grid.shape[1:]
        n_cplanes, source = self.c_planes.size, grid.ctypes.data
        for g, (base, plane, u0, v0, cols) in enumerate(groups.tolist()):
            if plane == 0:
                continue
            t_plane = int(self.t_planes[g // n_cplanes])
            c_plane = int(self.c_planes[g % n_cplanes])
            for p in range(self.n_pol):
                first = (
                    ((t_plane * m_chan + c_plane) * m_pol + p) * m_u + u0
                ) * m_v + v0
                self.runtime.memcpy2DAsync(
                    box.data.ptr + (base + p * plane) * item,
                    cols * item,
                    source + first * item,
                    m_v * item,
                    cols * item,
                    plane // cols,
                    self.runtime.memcpyHostToDevice,
                    stream.ptr,
                )

    def transfers(self, box_bytes):
        """Whether copying ``box_bytes`` up costs more than the GPU saves on
        the call's stencil updates (the transfer rule; off at a floor of
        0, which sends every call that the GPU takes to it)."""
        if self.floor == 0:
            return False
        saved = self.call.updates * (_NS_PER_UPDATE_CPU - _NS_PER_UPDATE_GPU)
        return box_bytes * _NS_PER_BOX_BYTE > saved

    def plan(self, call_bytes):
        """The rows of a chunk (grid-gpu 6.1): the most of ``CHUNK_SAMPLES``
        samples, halved down to ``MIN_CHUNK_SAMPLES`` (or ``CHUNK_SAMPLES``,
        when smaller; the whole call, when it has fewer samples), whose
        buffers (``_chunk_bytes``) fit beside the ``call_bytes`` that the call
        still allocates, in ``Device.available(limit)``, once the call's resident
        uvw (when one chunk does not fit) and then the GPU kernels' caches
        (``Device.reclaim``, once) are given up; None if none fits."""
        device = self.device
        largest = self.chunk_rows(CHUNK_SAMPLES)

        def fits(rows):
            return call_bytes + self._chunk_bytes(rows) <= available

        available, _ = device.available(self.limit)
        if not fits(largest) and "uvw" in self.buffers:
            del self.buffers["uvw"]
            available, _ = device.available(self.limit)
        if not fits(largest) and device.reclaim():
            available, _ = device.available(self.limit)
        samples, least = CHUNK_SAMPLES, min(MIN_CHUNK_SAMPLES, CHUNK_SAMPLES)
        while not fits(self.chunk_rows(samples)):
            if samples <= least:
                return None
            samples = max(samples // 2, least)
        return self.chunk_rows(samples)

    def does_not_fit(self, row):
        """The end of a call whose next chunk does not fit: ``"routed"`` before
        any row is written (``row`` None), else the rows from ``row`` on to
        the CPU path."""
        _log_once(
            "does not fit",
            "grid=gpu: a call does not fit in the device memory that is free and "
            "that its gpu_memory_limit (and CuPy's pool limit) allows; it runs on "
            "the CPU path (logged once)",
        )
        if row is None:
            return ROUTED, "does not fit", None
        return GPU, "does not fit", row


class _Degridder(_Device):
    """One ``anti_alias_degrid`` call on the GPU: the extents pass, the box,
    then the rows in chunks, each one's uvw and visibilities up, the kernel,
    its flags and the visibilities down. A flag (a NaN result, a kernel
    table index past the end) leaves its chunk unwritten, and the CPU path
    runs the rows from it on; so does an allocation that fails in a later
    chunk, while one before the first chunk routes the call."""

    def __init__(self, device, call, stats, floor, limit=None):
        super().__init__(device, call, stats, floor, limit)
        self.vis_part = _PART[call.vis.dtype]
        self.vis_rows = call.vis.reshape(
            self.rows, self.n_chan * self.n_pol, copy=False
        )
        self.rows_written = 0  # rows whose visibilities are written back
        self.copying = None  # the rows (first, end) being copied back

    def names(self):
        """The kernels of the call's signature (``cuda/grid_exact.cu``)."""
        call = self.call
        interpolation = 1 if call.interpolation == _LINEAR else 0
        g, v = _TYPE[_PART[call.grid.dtype]], _TYPE[self.vis_part]
        return (
            f"extents<{call.support}>",
            f"degrid<{g}, {v}, {interpolation}, {call.support}, {self.n_pol}>",
        )

    def run(self):
        """None: the GPU wrote every row; else ``(path, reason, row)``: the
        CPU path runs the call as given (``row`` None; ``path`` ``"routed"``
        or ``"declined"``), or the rows from ``row`` on (``path`` ``"gpu"``).
        A CUDA error raises ``RuntimeError`` with ``rows_written``."""
        names = self.names()
        t0 = time.perf_counter()
        functions = self.device.module("grid_exact", names, prelude=_PRELUDE)
        self.stats["module_s"] = time.perf_counter() - t0
        try:
            return self._run(functions[names[0]], functions[names[1]])
        except BaseException as e:
            _runtime.clear_frames(e)  # a kept exception must not keep the buffers
            error = e
            if isinstance(e, self.device.errors):
                error = RuntimeError(f"grid=gpu: CUDA error: {e}")
            error.rows_written = self.rows_written
            note = (
                f"grid=gpu: anti_alias_degrid wrote the visibilities of its first "
                f"{self.rows_written} of {self.rows} rows (time x baseline, in C "
                "order); the later rows are unchanged"
            )
            if self.copying is not None:
                first, end = self.copying
                note += (
                    f", except rows {first} to {end - 1}, which may be written in part"
                )
            error.add_note(note)
            if error is e:
                raise
            raise error from e
        finally:
            self.buffers.clear()
            self.device.pool.free_all_blocks()
            self.stats["call_s"] = time.perf_counter() - t0
            self.stats["device_s"] = self.stats["call_s"] - self.stats["module_s"]

    def _run(self, extents, degrid):
        oom = self.cp.cuda.memory.OutOfMemoryError
        try:
            self.tables()
            ext = self.extents(extents, self.chunk_rows(CHUNK_SAMPLES))
            groups, box_bytes = self.boxes(ext)
            self.stats["box_bytes"] = box_bytes
            if box_bytes == 0:
                return None  # no sample is placed: nothing is written
            if self.transfers(box_bytes):
                return ROUTED, "transfer", None
            # the box, the group table and the flags, then a chunk's buffers
            rows = self.plan(
                _aligned(box_bytes) + _aligned(40 * self.n_groups) + _aligned(8)
            )
            if rows is None:
                return self.does_not_fit(None)
            self.upload("groups", groups)
            part = _PART[self.call.grid.dtype]
            box = self.empty("box", box_bytes // part.itemsize, part)  # (re, im)
            self.upload_box(box, groups)
            self.empty("flags", 2, np.uint32)
        except oom:
            return self.does_not_fit(None)
        held = sum(_aligned(a.nbytes) for a in self.buffers.values())
        self.stats["device_bytes"] = held + self._chunk_bytes(rows)
        return self._chunks(degrid, rows)

    def _chunk_bytes(self, rows):
        """The device bytes of a chunk's buffers."""
        uvw = 0 if "uvw" in self.buffers else _aligned(24 * rows)
        vis = rows * self.n_chan * self.n_pol * 2 * self.vis_part.itemsize
        return uvw + _aligned(vis)

    def _chunk_buffers(self, first, end):
        """The device uvw and visibilities of the rows ``[first, end)``: the
        resident uvw's rows, or new arrays (a method, so that tests can make
        an allocation fail)."""
        if "uvw" in self.buffers and end - first == self.rows:
            uvw = self.buffers["uvw"]
        else:
            uvw = self.cp.empty((end - first, 3), np.float64)
            self.up(uvw, self.uvw_rows[first:end])
        vis = self.cp.empty(
            ((end - first) * self.n_chan * self.n_pol * 2,), self.vis_part
        )
        return uvw, vis

    def _chunks(self, degrid, rows):
        """Each chunk of ``rows`` rows on the GPU, in order (see the class)."""
        call, b = self.call, self.buffers
        i32, i64 = np.int32, np.int64
        flags, raised = b["flags"], np.zeros(2, np.uint32)
        oom = self.cp.cuda.memory.OutOfMemoryError
        n_table = min(call.cgk_1D.size, _INT_MAX)
        for k, first in enumerate(range(0, self.rows, rows)):
            end = min(self.rows, first + rows)
            try:
                uvw, vis = self._chunk_buffers(first, end)
            except oom:
                return self.does_not_fit(first if k else None)
            self.up(vis, self.vis_rows[first:end])
            self.runtime.memsetAsync(flags.data.ptr, 0, flags.nbytes, self.stream.ptr)
            samples = (end - first) * self.n_chan
            _launch(
                degrid,
                -(-samples // _THREADS),
                (
                    b["box"],
                    b["groups"],
                    vis,
                    uvw,
                    b["scale_u"],
                    b["scale_v"],
                    i32(self.n_chan),
                    i32(call.uvw.shape[1]),
                    i64(first),
                    i64(samples),
                    i32(self.m_u),
                    i32(self.m_v),
                    b["t_group"],
                    b["c_group"],
                    i32(self.c_planes.size),
                    b["table"],
                    i32(n_table),
                    i32(call.oversampling),
                    flags,
                ),
            )
            self.down(raised, flags)
            self.stats["chunks"] = k + 1
            if raised.any():
                if raised[_FLAG_TABLE]:
                    path, reason = DECLINED, "table"
                else:
                    path, reason = ROUTED, "nan"
                if k == 0:
                    return path, reason, None
                return GPU, reason, first
            self.copying = (first, end)
            self.down(self.vis_rows[first:end], vis)
            self.copying = None
            self.rows_written = end
            del uvw, vis
        return None


_side_streams = {}  # device id -> the gridder's second stream


def _side_stream(device):
    """The gridder's second stream on ``device``, for the box upload and the
    normalization terms' copies to the host (made at its first call)."""
    stream = _side_streams.get(device.id)
    if stream is None:
        with device.cp.cuda.Device(device.id):
            stream = device.cp.cuda.Stream(non_blocking=True)
        _side_streams[device.id] = stream
    return stream


def _ranks(group, n_groups, counts=None):
    """``(rank, totals)``: for each element ``i`` the sum of ``counts`` (1
    each by default) over the earlier elements of its group ``group[i]``, and
    each of the ``n_groups`` groups' sum (int64)."""
    if counts is None:
        counts = np.ones(group.size, np.int64)
    order = np.argsort(group, kind="stable")
    ordered, sizes = group[order], counts[order]
    before = np.cumsum(sizes) - sizes
    first = np.ones(group.size, bool)
    first[1:] = ordered[1:] != ordered[:-1]
    rank = np.empty(group.size, np.int64)
    rank[order] = before - np.maximum.accumulate(np.where(first, before, 0))
    totals = np.zeros(n_groups, np.int64)
    np.add.at(totals, group, counts)
    return rank, totals


class _Gridder(_Device):
    """One ``anti_alias_grid`` or ``anti_alias_grid_uv_sampling`` call on the
    GPU.

    The extents pass and the groups' boxes are the degrid's. One box stays
    on the device for the whole call (copied up on the side stream, behind
    the first chunk's work), and every chunk adds into it, in order. Per
    chunk of rows: uvw, the weights and the visibilities up; ``geometry``
    (stencils, kernel values, data, normalization terms); ``tile_keys``,
    their sort (``ndarray.sort``), ``tile_starts``, their sort and
    ``tile_of``; on the host, the work items (heaviest first by
    ``_item_order``, a tile of ``SPLIT_ENTRIES`` keys or more as two items,
    its real and its imaginary words; windows of ``WINDOW_ENTRIES`` keys,
    window k of every item in launch k); the tile kernel's launches; and,
    while they run, the host adds the chunk's normalization terms into a
    copy of the normalization (``FOLD_PIECE`` at a time, each word's terms
    in the reference's order). A flag (a NaN the GPU would make, a kernel
    table index past its end), or a NaN in the normalization's sums, ends
    the call with nothing written, and the CPU path runs it whole. Otherwise
    the box's runs (``BAND``-row bands x runs of tile columns with a
    non-empty tile in the band) are copied into the caller's grid, and the
    normalization last."""

    def __init__(self, device, call, stats, floor, limit=None):
        super().__init__(device, call, stats, floor, limit)
        self.psf = call.entry == "anti_alias_grid_uv_sampling"
        self.planes_per_block = min(self.n_pol, 2)
        self.tile = (TILE_U, _WARP // (TILE_U * self.planes_per_block))
        self.vis_part = _F64 if self.psf else _PART[call.vis.dtype]
        self.weight_rows = call.weight.reshape(self.rows, -1, copy=False)
        if not self.psf:
            self.vis_rows = call.vis.reshape(self.rows, -1, copy=False)
        chan_rank, n_cplane = _ranks(self.host["c_group"], self.c_planes.size)
        self.host["chan_rank"] = chan_rank.astype(np.int32)
        self.host["n_cplane"] = n_cplane.astype(np.int32)
        self.n_cplane = n_cplane
        # the normalization word (its flat index) of each (group, polarization)
        m_chan, m_pol = call.grid.shape[1:3]
        t, c = np.divmod(np.arange(self.n_groups), self.c_planes.size)
        planes = (self.t_planes[t] * m_chan + self.c_planes[c]) * m_pol
        self.words = (planes[:, None] + np.arange(self.n_pol)).reshape(-1)
        self.side = _side_stream(device)
        self.writing = False  # copying the results into the caller's arrays
        stats.update(items=0, launches=0, busiest_entries=0)

    def names(self):
        """The kernels of the call's signature (``cuda/grid_exact.cu``)."""
        call, (tu, tv) = self.call, self.tile
        support, n_pol = call.support, self.n_pol
        lookup = 1 if call.interpolation == _LINEAR else 0
        g, v = _TYPE[_PART[call.grid.dtype]], _TYPE[self.vis_part]
        psf = "true" if self.psf else "false"
        pb = self.planes_per_block
        return (
            f"extents<{support}>",
            f"geometry<{v}, {lookup}, {support}, {n_pol}, {psf}>",
            f"tile_keys<{tu}, {tv}, {support}>",
            "tile_starts",
            "tile_of",
            f"grid_tiles<{g}, {tu}, {tv}, {support}, {pb}, {psf}, {BATCH}, {U}>",
        )

    def run(self):
        """None: the GPU wrote the call's results; else ``(path, reason,
        None)``: the CPU path runs the call as given (``"routed"`` or
        ``"declined"``). A CUDA error raises ``RuntimeError`` having written
        nothing, unless it failed while the results were copied back (its
        note says so)."""
        names = self.names()
        t0 = time.perf_counter()
        functions = self.device.module("grid_exact", names, prelude=_PRELUDE)
        self.stats["module_s"] = time.perf_counter() - t0
        try:
            return self._run([functions[name] for name in names])
        except BaseException as e:
            _runtime.clear_frames(e)  # a kept exception must not keep the buffers
            error = e
            if isinstance(e, self.device.errors):
                error = RuntimeError(f"grid=gpu: CUDA error: {e}")
            if self.writing:
                note = (
                    "failed while it copied its results back: part of grid may be "
                    "written, normalization is unchanged"
                )
            else:
                note = "wrote nothing: grid and normalization are unchanged"
            error.add_note(f"grid=gpu: {self.call.entry} {note}")
            if error is e:
                raise
            raise error from e
        finally:
            try:
                self.side.synchronize()  # its copies end before the buffers are freed
            except self.device.errors:
                pass
            self.buffers.clear()
            self.device.pool.free_all_blocks()
            self.stats["call_s"] = time.perf_counter() - t0
            self.stats["device_s"] = self.stats["call_s"] - self.stats["module_s"]

    def _run(self, kernels):
        call = self.call
        oom = self.cp.cuda.memory.OutOfMemoryError
        try:
            self.tables()
            ext = self.extents(kernels[0], self.chunk_rows(CHUNK_SAMPLES))
            groups, box_bytes = self.boxes(ext)
            self.stats["box_bytes"] = box_bytes
            if box_bytes == 0:
                return None  # no sample is placed: the reference writes nothing
            if self.transfers(box_bytes):
                return ROUTED, "transfer", None
            self.gt = self._tile_table(groups)
            # the box, the group table and the flags, then a chunk's buffers
            rows = self.plan(
                _aligned(box_bytes) + _aligned(self.gt.nbytes) + _aligned(8)
            )
            if rows is None:
                return self.does_not_fit(None)
            self.upload("gt", self.gt)
            part = _PART[call.grid.dtype]
            box = self.empty("box", box_bytes // part.itemsize, part)  # (re, im)
            flags = self.empty("flags", 2, np.uint32)
            self.runtime.memsetAsync(flags.data.ptr, 0, flags.nbytes, self.stream.ptr)
            allocated = self.cp.cuda.Event(disable_timing=True)
            allocated.record(self.stream)
            normalization = call.normalization.copy()  # its sums, committed last
            touched = np.zeros(self.n_tiles, bool)  # the call's non-empty tiles
            self.fold_buffer = np.empty(
                min(FOLD_PIECE, rows * self.n_chan * self.n_pol)
            )
            for k, first in enumerate(range(0, self.rows, rows)):
                box_upload = (groups, allocated) if k == 0 else None
                self._chunk(
                    kernels[1:],
                    first,
                    min(self.rows, first + rows),
                    box,
                    flags,
                    box_upload,
                    normalization,
                    touched,
                )
                self.stats["chunks"] = k + 1
            raised = np.zeros(2, np.uint32)
            self.down(raised, flags)
        except oom:
            return self.does_not_fit(None)
        if raised[_FLAG_TABLE]:
            return DECLINED, "table", None
        if raised[_FLAG_NAN] or np.isnan(normalization).any():
            return ROUTED, "nan", None
        self.writing = True
        self._write_back(box, touched)
        np.copyto(call.normalization, normalization)
        self.writing = False
        return None

    def _tile_table(self, groups):
        """The gridder's group table (``GT`` of ``cuda/grid_exact.cu``): the
        degrid's ``groups`` and the rows, the first tile and the tile columns
        of each group's box; sets ``n_tiles`` and ``tile_first``."""
        base, plane, u0, v0, cols = groups.T
        rows = np.where(cols > 0, plane // np.maximum(cols, 1), 0)
        tu, tv = self.tile
        tile_cols = -(-cols // tv)
        tiles = -(-rows // tu) * tile_cols
        self.tile_first = np.cumsum(tiles) - tiles
        self.n_tiles = int(tiles.sum())
        table = [base, plane, u0, v0, cols, rows, self.tile_first, tile_cols]
        return np.ascontiguousarray(np.stack(table, axis=1), dtype=np.int64)

    def _chunk_bytes(self, rows):
        """The device bytes of a chunk of ``rows`` rows (grid-gpu 6.1, once
        the boxes' tiles are known): its inputs, the geometry's outputs (the
        widened data of complex64 visibilities, the terms, the stencils and
        their kernel values), the tile keys and their sort, the tiles'
        starts, their sort and ``tile_of``, and the work items."""
        call, samples, n_pol = self.call, rows * self.n_chan, self.n_pol
        support, (tu, tv) = call.support, self.tile
        n_keys = samples * (-(-(support - 1) // tu) + 1) * (-(-(support - 1) // tv) + 1)
        bound = min(n_keys, self.n_tiles) + 1
        n_time, n_baseline = call.uvw.shape[:2]
        sizes = [
            8 * samples * n_pol,  # the weights (uv sampling: the data, in place)
            8 * min(rows // n_baseline + 2, n_time),  # row_base
            8 * self.n_groups * n_pol,  # the words' first terms
            8 * samples * n_pol,  # the normalization terms
            8 * samples,  # the stencils' origins
            16 * support * samples,  # their kernel values
            8 * n_keys,  # the tile keys
            4 * bound,  # the tiles' starts
            4,  # their count
            4 * bound,  # tile_of
            16 * (2 * bound + 2 * n_keys // WINDOW_ENTRIES + 1),  # the work items
        ]
        if "uvw" not in self.buffers or rows < self.rows:
            sizes.append(24 * rows)
        if not self.psf:
            sizes.append(2 * samples * n_pol * self.vis_part.itemsize)
            if self.vis_part is not _F64:
                sizes.append(16 * samples * n_pol)  # the data, widened
        sorts = _sort_bytes(n_keys, 8) + _sort_bytes(bound, 4)
        return sum(_aligned(size) for size in sizes) + sorts

    def _runs(self, first, end):
        """``(row_base, runs)`` of the chunk of rows ``[first, end)``:
        ``row_base`` per time from ``first // n_baseline``, the rows of the
        chunk before that time's first row in its time plane less that row's
        index in the chunk; ``runs`` per (group, polarization), its
        normalization terms' first index (``term_base``), their number and
        its word of the normalization (flat)."""
        n_baseline = self.call.uvw.shape[1]
        t0, t1 = first // n_baseline, (end - 1) // n_baseline + 1
        times = np.arange(t0, t1, dtype=np.int64)
        row0 = np.maximum(times * n_baseline, first) - first
        rows = np.minimum((times + 1) * n_baseline, end) - first - row0
        t_group = self.host["t_group"][t0:t1]
        before, per_plane = _ranks(t_group, self.t_planes.size, rows)
        lengths = np.repeat(
            (per_plane[:, None] * self.n_cplane).reshape(-1), self.n_pol
        )
        return before - row0, (np.cumsum(lengths) - lengths, lengths, self.words)

    def _sort(self, array):
        """``array.sort()`` on the device (a method, so that tests can make a
        sort fail). CuPy's thrust allocator throws ``std::bad_alloc`` when
        the pool cannot give the sort its buffers, which reaches Python as a
        plain ``MemoryError``: it is raised as CuPy's ``OutOfMemoryError``,
        so that the call is routed ``"does not fit"`` as for any other
        allocation that fails before the write-back."""
        oom = self.cp.cuda.memory.OutOfMemoryError
        try:
            array.sort()
        except oom:
            raise
        except MemoryError as e:
            size = _sort_bytes(array.size, array.itemsize)
            raise oom(size, self.device.pool.total_bytes()) from e

    def _chunk(self, kernels, first, end, box, flags, box_upload, sums, touched):
        """Chunk ``[first, end)`` of rows on the GPU (see the class), the box
        copied up first when ``box_upload`` is ``(groups, allocated)``."""
        geometry, tile_keys, tile_starts, tile_of, grid_tiles = kernels
        cp, call, b = self.cp, self.call, self.buffers
        i32, i64 = np.int32, np.int64
        n_chan, n_pol, support = self.n_chan, self.n_pol, call.support
        n_baseline, n_cgroups = call.uvw.shape[1], i32(self.c_planes.size)
        samples, chunk = (end - first) * n_chan, []

        def array(shape, dtype, host=None):
            chunk.append(cp.empty(shape, dtype))
            if host is not None:
                self.up(chunk[-1], host)
            return chunk[-1]

        def held():  # the device bytes of the call's and the chunk's arrays
            return sum(_aligned(a.nbytes) for a in [*b.values(), *chunk])

        if "uvw" in b and end - first == self.rows:
            uvw = b["uvw"]
        else:
            uvw = array((end - first, 3), np.float64, self.uvw_rows[first:end])
        weight = array(samples * n_pol, np.float64, self.weight_rows[first:end])
        if self.psf:
            vis = datum = weight  # the weights are the data, replaced in place
        else:
            vis = array(2 * samples * n_pol, self.vis_part, self.vis_rows[first:end])
            datum = vis if self.vis_part is _F64 else array(vis.size, np.float64)
        row_base, runs = self._runs(first, end)
        term = array(samples * n_pol, np.float64)
        centre = array(2 * samples, np.int32)
        kern = array(2 * support * samples, np.float64)
        blocks = -(-samples // _THREADS)
        _launch(
            geometry,
            blocks,
            (
                uvw,
                b["scale_u"],
                b["scale_v"],
                i32(n_chan),
                i32(n_baseline),
                i64(first),
                i64(samples),
                i32(self.m_u),
                i32(self.m_v),
                b["t_group"],
                b["c_group"],
                n_cgroups,
                b["gt"],
                b["table"],
                i32(min(call.cgk_1D.size, _INT_MAX)),
                i32(call.oversampling),
                vis,
                weight,
                datum,
                array(row_base.size, np.int64, row_base),
                i64(first // n_baseline),
                b["chan_rank"],
                b["n_cplane"],
                array(runs[0].size, np.int64, runs[0]),
                centre,
                kern,
                term,
                flags,
            ),
        )
        terms_ready = cp.cuda.Event(disable_timing=True)
        terms_ready.record(self.stream)
        tu, tv = self.tile
        n_keys = samples * (-(-(support - 1) // tu) + 1) * (-(-(support - 1) // tv) + 1)
        keys = array(n_keys, np.uint64)
        _launch(
            tile_keys,
            blocks,
            (
                centre,
                i32(n_chan),
                i32(n_baseline),
                i64(first),
                i64(samples),
                b["t_group"],
                b["c_group"],
                n_cgroups,
                b["gt"],
                keys,
            ),
        )
        peak = held() + _sort_bytes(n_keys, 8)  # with thrust's buffers
        self._sort(keys)
        bound = min(n_keys, self.n_tiles) + 1  # the tiles' starts and the end
        starts, count = array(bound, np.int32), array(1, np.uint32)
        self.runtime.memsetAsync(starts.data.ptr, 0x7F, starts.nbytes, self.stream.ptr)
        self.runtime.memsetAsync(count.data.ptr, 0, count.nbytes, self.stream.ptr)
        _launch(tile_starts, -(-n_keys // _THREADS), (keys, i64(n_keys), starts, count))
        peak = max(peak, held() + _sort_bytes(bound, 4))
        self._sort(starts)  # the unused slots (0x7f7f7f7f) last
        tiles = array(bound, np.int32)
        _launch(tile_of, -(-bound // _THREADS), (keys, starts, count, tiles))
        if box_upload is not None:
            groups, allocated = box_upload
            self.side.wait_event(allocated)
            self.upload_box(box, groups, self.side)
            box_ready = cp.cuda.Event(disable_timing=True)
            box_ready.record(self.side)
        n = np.zeros(1, np.uint32)
        self.down(n, count)
        n_tiles = int(n[0]) - 1
        if n_tiles > 0:
            host_starts, host_tiles = (
                np.empty(n_tiles + 1, np.int32),
                np.empty(n_tiles, np.int32),
            )
            self.down(host_starts, starts)
            self.down(host_tiles, tiles)
            touched[host_tiles] = True
            items, launches = self._items(host_starts, host_tiles)
            items = array(items.shape, np.int32, items)
        if box_upload is not None:
            self.stream.wait_event(box_ready)
        self.stats["device_bytes"] = max(self.stats["device_bytes"], held(), peak)
        if n_tiles > 0:
            offset, plane_groups = 0, n_pol // self.planes_per_block
            for n_items in launches.tolist():
                _launch(
                    grid_tiles,
                    (n_items, plane_groups),
                    (
                        box,
                        b["gt"],
                        keys,
                        items[offset:],
                        centre,
                        kern,
                        datum,
                        i32(n_pol),
                        flags,
                    ),
                    _WARP,
                )
                offset += n_items
        self._fold(term, runs, terms_ready, sums)

    def _items(self, starts, tiles):
        """The chunk's work items, ``(items, launches)``: ``items`` an
        ``(n, 4)`` int32 array of (first key, end key, tile, group << 2 |
        words), words 1 the real parts, 2 the imaginary, 3 both, in launch
        order; ``launches`` the number of items of each launch. Built in
        int32 with few temporaries (about 45 bytes a tile at the peak: the
        host scratch of grid-gpu 6.2)."""
        entries = np.diff(starts)  # int32, as the starts
        tag = np.searchsorted(self.tile_first, tiles, side="right").astype(np.int32)
        tag -= 1
        tag *= 4  # group << 2
        if self.psf:
            which, words = np.arange(tiles.size, dtype=np.int32), None
            cost = entries.copy()
        else:
            whole = np.flatnonzero(entries < SPLIT_ENTRIES).astype(np.int32)
            hot = np.flatnonzero(entries >= SPLIT_ENTRIES).astype(np.int32)
            which = np.concatenate([whole, hot, hot])
            sizes = [whole.size, hot.size, hot.size]
            words = np.repeat(np.array([3, 1, 2], np.int8), sizes)
            del whole, hot
            cost = entries[which]
            cost[: sizes[0]] *= 2  # the items of both words
        order = _item_order(cost)
        del cost
        which = which[order]
        if words is not None:
            words = words[order]
        del order
        busiest = int(entries.max())
        n, n_windows = which.size, -(-busiest // WINDOW_ENTRIES)
        if n_windows > 1:  # window k of every item of more than k windows
            windows = -(-entries[which].astype(np.int64) // WINDOW_ENTRIES)
            rows = np.empty((int(windows.sum()), 4), np.int32)
        else:
            rows = np.empty((n, 4), np.int32)
        counts, offset = [], 0
        for k in range(n_windows):
            if k == 0:
                sel, w = slice(None), which
            else:
                sel = np.flatnonzero(windows > k)
                w = which[sel]
            block = rows[offset : offset + w.size]
            block[:, 0] = starts[w]
            if n_windows > 1:
                block[:, 0] += np.int32(k * WINDOW_ENTRIES)
                block[:, 1] = np.minimum(
                    starts[w + 1], block[:, 0] + np.int32(WINDOW_ENTRIES)
                )
            else:
                block[:, 1] = starts[w + 1]
            block[:, 2] = tiles[w]
            block[:, 3] = tag[w]
            block[:, 3] += 1 if words is None else words[sel]
            counts.append(w.size)
            offset += w.size
        stats = self.stats
        stats["items"] += int(n)
        stats["launches"] += n_windows
        stats["busiest_entries"] = max(stats["busiest_entries"], busiest)
        return rows, np.array(counts, np.int64)

    def _fold(self, term, runs, ready, sums):
        """Add the chunk's normalization terms (``term``, on the device) into
        ``sums``, each word's run in order: copied to the host on the side
        stream, once ``ready``, ``FOLD_PIECE`` at a time, then per run of a
        piece ``h[0] = sum + h[0]; np.add.accumulate(h, out=h)``, whose adds
        are sequential, the running sum first (as ``gpu/hogbom.py`` relies
        on): the reference's adds in its order. NumPy's warnings of an
        overflow or of inf - inf are not raised (the reference raises none;
        a NaN sum makes the call the CPU path's)."""
        starts, lengths, words = runs
        live = lengths > 0
        starts, ends, words = starts[live], (starts + lengths)[live], words[live]
        flat = sums.reshape(-1)
        piece_size = self.fold_buffer.size
        self.side.wait_event(ready)
        run = 0
        for a in range(0, term.size, piece_size):
            b = min(term.size, a + piece_size)
            piece = self.fold_buffer[: b - a]
            self.runtime.memcpyAsync(
                piece.ctypes.data,
                term.data.ptr + a * term.itemsize,
                piece.nbytes,
                self.runtime.memcpyDeviceToHost,
                self.side.ptr,
            )
            self.side.synchronize()
            with np.errstate(over="ignore", invalid="ignore"):
                while run < starts.size and starts[run] < b:
                    part = piece[max(a, starts[run]) - a : min(b, ends[run]) - a]
                    part[0] = flat[words[run]] + part[0]
                    np.add.accumulate(part, out=part)
                    flat[words[run]] = part[-1]
                    if ends[run] > b:
                        break
                    run += 1

    def _write_back(self, box, touched):
        """Copy the box's runs into the caller's grid: per group, plane, band
        of ``BAND`` rows, and run of consecutive tile columns with a tile in
        the band that a sample touched, one ``memcpy2DAsync``; then wait."""
        grid, (tu, tv) = self.call.grid, self.tile
        item, (m_chan, m_pol, m_u, m_v) = grid.itemsize, grid.shape[1:]
        per_band, n_cplanes = BAND // tu, self.c_planes.size
        for g, row in enumerate(self.gt.tolist()):
            base, plane, u0, v0, cols, rows, tile0, tile_cols = row
            if plane == 0:
                continue
            tile_rows = -(-rows // tu)
            bands = -(-tile_rows // per_band)
            mask = np.zeros((bands * per_band, tile_cols), bool)
            mask[:tile_rows] = touched[tile0 : tile0 + tile_rows * tile_cols].reshape(
                tile_rows, tile_cols
            )
            band = mask.reshape(bands, per_band, tile_cols).any(axis=1)
            edges = np.diff(np.pad(band.view(np.int8), ((0, 0), (1, 1))), axis=1)
            band_of, run_first = np.nonzero(edges == 1)
            run_end = np.nonzero(edges == -1)[1]
            plane0 = int(self.t_planes[g // n_cplanes]) * m_chan
            plane0 = (plane0 + int(self.c_planes[g % n_cplanes])) * m_pol
            for k, c0, c1 in zip(
                band_of.tolist(), run_first.tolist(), run_end.tolist(), strict=True
            ):
                r0, r1 = k * BAND, min(rows, (k + 1) * BAND)
                v_0, v_1 = c0 * tv, min(cols, c1 * tv)
                for p in range(self.n_pol):
                    cell = ((plane0 + p) * m_u + u0 + r0) * m_v + v0 + v_0
                    self.runtime.memcpy2DAsync(
                        grid.ctypes.data + cell * item,
                        m_v * item,
                        box.data.ptr + (base + p * plane + r0 * cols + v_0) * item,
                        cols * item,
                        (v_1 - v_0) * item,
                        r1 - r0,
                        self.runtime.memcpyDeviceToHost,
                        self.stream.ptr,
                    )
        self.stream.synchronize()


# ---------------------------------------------------------------------------------------------- the prewarm
#: The kernel signatures of the prewarm, ``(support, oversampling)`` at the
#: linear lookup: the benchmark's (13 at 10000) and the default gridding
#: kernel's (9 at 300, ``DEFAULT_GRIDDING_KERNEL_PARAMS``).
PREWARM_KERNELS = ((13, 10000), (9, 300))


def _prewarm_calls():
    """The calls that ``python -m astroviper._kernels.gpu.prewarm`` runs on
    the GPU, bound by ``_bind``: for each kernel of ``PREWARM_KERNELS`` and
    each grid type (complex64 and complex128), ``anti_alias_grid`` with
    complex128 visibilities and with complex64 ones (U3),
    ``anti_alias_grid_uv_sampling``, and ``anti_alias_degrid`` with
    complex128 visibilities: one call of each production signature, on a
    128 x 128 grid of 2 polarizations and 2,000 samples (4 times x 50
    baselines x 10 channels) whose stencils are all on the grid."""
    rng = np.random.default_rng(0)
    n_time, n_baseline, n_chan, n_pol, m = 4, 50, 10, 2, 128
    frequency = np.linspace(0.95e9, 1.05e9, n_chan)
    # u = uvw_u * f / c cells from the grid's centre, at most 0.4 m
    uvw = rng.uniform(-0.4, 0.4, (n_time, n_baseline, 3))
    uvw *= m * _SPEED_OF_LIGHT / frequency.max()
    shape = (n_time, n_baseline, n_chan, n_pol)
    vis = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    weight = rng.uniform(0.5, 2.0, shape)
    maps = (np.zeros(n_chan, np.int64), np.zeros(n_time, np.int64))
    axes = (uvw, frequency, *maps, np.arange(n_pol, dtype=np.int64))
    plane = (np.array([m, m], np.int64), np.array([-1.0 / m, 1.0 / m]))
    planes = (1, 1, n_pol, m, m)
    model = rng.standard_normal(planes) + 1j * rng.standard_normal(planes)
    calls = []
    for support, oversampling in PREWARM_KERNELS:
        half = oversampling * (support // 2 + 1)
        table = np.cos(np.linspace(0.0, 1.5, half)) ** 2
        tail = (table, *plane, support, oversampling, _LINEAR, 1)
        for dtype in (_C64, _C128):
            for data in (vis, vis.astype(_C64)):
                grid, normalization = np.zeros(planes, dtype), np.zeros(planes[:3])
                args = (grid, normalization, data, *axes, weight, *tail)
                calls.append(_bind("anti_alias_grid", args, {}))
            grid, normalization = np.zeros(planes, dtype), np.zeros(planes[:3])
            args = (grid, normalization, *axes, weight, *tail)
            calls.append(_bind("anti_alias_grid_uv_sampling", args, {}))
            args = (model.astype(dtype), np.zeros(shape, _C128), *axes, *tail)
            calls.append(_bind("anti_alias_degrid", args, {}))
    return calls
