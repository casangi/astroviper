"""
GPU ``dft_predict`` with the exact w term, ``dft=gpu``.

The entry takes the reference's arguments (``gridders/direct_fourier_transform_cpp``)
and its contract, and returns None.

C1
    ``dft=gpu`` leaves ``vis_data`` byte for byte as ``dft=fast`` leaves it
    (``astroviper._kernels.fast.dft``), and it raises what the reference
    raises (which ``dft=fast`` raises by running the reference).
C2
    Every call on the path ``"gpu"`` writes the reference binding's bytes
    (``_direct_fourier_transform_ext.dft_predict``), whatever its
    ``processing_function_threads``: the reference's operations in its order,
    each one IEEE binary64 operation rounded to nearest even, on the device
    (``cuda/dft_direct.cu``, after the preludes ``exact_fp.cuh`` and
    ``dft_phasor.cuh``). It is the direct sum; there is no NUFFT, gridding,
    w-stacking, w-projection or truncated expansion anywhere.
C3
    Every call on the path ``"gpu_s"`` writes ``dft=fast``'s path S bytes
    (``fast/dft/src/dft_separable.cpp``), whatever its
    ``processing_function_threads``: path S's layout and packed weights from
    ``dft=fast``'s own analysis and packing on the host (``_analyse``,
    ``_pack``), then path S's operations in its order, each one IEEE binary64
    operation rounded to nearest even, on the device (``_dft_s``). It is the
    exact separable sum, with the same exclusions as C2.
C4
    Only the samples that the reference writes are written: the used rows
    (all three uvw finite) x every channel x every polarization whose current
    value has no NaN part.

Each call takes one route, by the fast extension's ``decide()`` (the decision
of ``dft=fast``'s own ``dft_predict``, made without writing anything):

* path S (w = 0 in every used row, separable sum): ``gpu_s``, path S's
  operations on the GPU, its bytes (C3), unless the call is routed to the
  CPU below;
* path B with every model plane on engine R (the reference's arithmetic on
  the CPU; the w = 0 calls whose path S would cost too much, D-B2, included):
  the GPU, whose bytes are engine R's (C2), unless the call is routed to the
  CPU below;
* path B with any plane on another engine: ``dft=fast`` runs it;
* declined: the reference runs it, as ``dft=fast`` would.

Routing a call to the CPU never changes a byte: every CPU route runs
``dft=fast``'s extension, which writes ``dft=fast``'s bytes (the reference
runs the calls it declines). Without the fast extension (not built), every
call writes the reference's bytes: the calls the GPU takes run on the GPU
(w = 0 ones too), the others on the reference, and a warning is logged once.

Paths (the trace line of each call, ``report_path("dft", path, ...)``)
-------------------------------------------------------------------------
``"gpu"``
    The GPU ran the call.
``"S"``, ``"B"``
    ``dft=fast`` ran it, on its own path, as ``dft=fast`` would.
``"gpu_s"``
    The GPU ran a path S call (C3). (A path S call is reported as
    ``"gpu_s"``, or ``"routed"`` with ``cpu_path`` ``"S"``.) Its fields:
    ``planes``, ``samples``, ``mac`` (the multiply-adds of path S), ``n_b``
    (the smallest block size), ``band_rows``, ``var`` (the cos/sin variant
    of the most samples), ``emu``, ``host_s`` (the analysis and the packing),
    ``device_s``, ``init_s``, ``compile_s``, ``samples_written`` (with a CPU
    share's samples once it has written them), ``cpu_share`` (the CPU's
    fraction of the used rows), ``gpu_rows``, ``cpu_rows`` (the used rows that
    each side computed), ``cpu_s``, ``share_rule`` (``"off"``, ``"forced"``,
    ``"auto"``, or why the call was not shared: ``"times"``, ``"memory"``,
    ``"decide"``), ``cpu_share_declined``, ``zero_tiles`` (the fraction of the
    GEMM's tile-steps skipped as all +-0) and ``skipped_mac``.
``"routed"``
    ``dft=fast``'s extension ran it on the CPU (``cpu_path``: the path that
    the extension took, or ``"ref"`` when it declined the call and the
    reference ran it, or always without the extension), for ``reason``:

    ``"floor"``
        fewer terms than ``gpu_min_size`` (the shape bound first, then the
        samples);
    ``"fill"``
        too few samples per model plane for the GPU to be faster than the
        CPU's threads (path S: too few multiply-adds, below about 0.3 s of
        the CPU's threads);
    ``"layout"``
        path S: ``dft=fast``'s analysis gave a plane no layout (it cannot
        follow ``decide()``'s S, which runs the same analysis);
    ``"fit"``
        path S: a plane's device buffers do not fit the device memory that
        the call may use, even in blocks of 8 samples;
    ``"share"``
        path S: the ``"auto"`` share found the CPU's threads faster (more
        than 0.9 of the two rates);
    ``"empty"``
        nothing to compute: no sample, no pixel or no polarization;
    ``"range"``
        a used sample's scaled u, v or w not finite, or
        (|u| + |v|) + |w| >= 2^50 turns;
    ``"values"``
        a referenced model value of a plane with samples not finite, or so
        large that a sum could overflow (32 A n_l n_m > 2^1000 n_min);
    ``"chains"``
        a plane with samples with more than four distinct chains (its
        referenced polarizations, bitwise-equal planes merged);
    ``"device_busy"``
        another call held the device (path S's calls too);
    ``"arguments"``, ``"types"``, ``"shapes"``, ``"overlap"``, ``"maps"``, ``"lm"``
        the call is one that ``dft=fast`` takes but this module's mirror of
        its binding does not (an array subclass, a threads value of another
        type than int or a NumPy integer).
``"declined"``
    The reference ran it, its conversions, results and exceptions the
    reference's; ``reason`` is the mirror's (``"arguments"``, ``"types"``,
    ``"shapes"``, ``"overlap"``, ``"maps"``, ``"lm"``), ``"fast"`` when the
    fast extension declined a call that the mirror takes (its values),
    ``"resources"`` when it declined at run time a call that it had decided
    to take, and without the extension ``"range"``, ``"values"`` or
    ``"chains"``.

Options (:func:`bind`)
----------------------
``gpu_min_size``
    The calls with fewer terms (samples x n_l n_m) run on the CPU. ``None``:
    :data:`DEFAULT_MIN_SIZE`; 0 sends every call the GPU can take to the GPU
    (no floor and no fill rule). The shape bound n_time n_baseline n_chan
    n_l n_m is tested first, so that small calls cost no pass over their
    samples (nor ``decide()``).
``gpu_memory_limit``
    The most device memory a call may use: a byte count > 0 or ``"<p>%"``
    (0 < p <= 100) of the device's memory. ``None``: no limit beyond CuPy's
    pool limit.

Private options, for tests and benchmarks only (no byte depends on them):
``_variant`` (``"auto"``, ``"g1"`` or ``"g2"`` with an optional
``",emu<mask>"``; only mask 0 is built yet: the cos/sin variant and the
products formed on the integer pipe), ``_share`` (``"auto"``, ``"off"`` or the
GPU's fraction of the rows in [0, 1]: in a path S call whose used rows map to
one model time, the last flat rows run on the CPU meanwhile, by ``dft=fast``'s
extension; ``"auto"`` shares by the two rates, see ``_dft_s``) and
``_cpu_isa`` (``"best"`` or ``"generic"``: the instruction set of the CPU
routes).
"""

import functools
import importlib
import importlib.util
import logging
import math
import operator
import os
import re
from typing import NamedTuple

import numpy as np

from astroviper._kernels._switch import report_path
from astroviper._kernels.gpu import _dft_s, _runtime

__all__ = [
    "DECLINED",
    "DEFAULT_MIN_SIZE",
    "GPU",
    "GPU_S",
    "ROUTED",
    "available",
    "bind",
    "check_environment",
    "dft_predict",
]

KERNEL = "dft"
#: The paths of a call (see the module docstring), beside dft=fast's own.
GPU, ROUTED, DECLINED = "gpu", "routed", "declined"
#: The path of a path S call that the GPU ran (C3).
GPU_S = "gpu_s"
#: The reasons of a routed call (and ``_runtime.DEVICE_BUSY``, and the
#: mirror's reasons of a call that dft=fast takes and the mirror does not).
FLOOR, FILL, EMPTY, RANGE, VALUES, CHAINS = (
    "floor",
    "fill",
    "empty",
    "range",
    "values",
    "chains",
)
#: The reasons of a declined call beside the mirror's: the fast extension
#: declined the call (at its decision, or at run time for lack of resources).
FAST, RESOURCES = "fast", "resources"
#: The default of ``gpu_min_size``, in terms (samples x n_l n_m).
DEFAULT_MIN_SIZE = 10**9

#: The samples per model plane per CPU thread below which the CPU is faster
#: (``"fast"``: engine R, ``"ref"``: the reference): GD4 J's 128 per reference
#: thread, times engine R's x4.15-4.50 per thread (L3 G9, M). Performance
#: only (G9 recalibrates it in step 5).
_FILL_PER_THREAD = {"fast": 512, "ref": 128}
#: Distinct chains per plane at most; the bound of the scaled (|u| + |v|) + |w|
#: (turns), below which every phase is below 2^51 turns; the overflow bound
#: of the values (GD4 §2.3).
_MAX_CHAINS = 4
_RANGE = 2.0**50
_OVERFLOW = 2.0**1000
_SPEED_OF_LIGHT = 299792458.0
#: The reference's parameters, in order (bindings.cpp:86-88); the last one has
#: a default (1).
_PARAMETERS = (
    "model",
    "vis_data",
    "uvw",
    "frequency_coord",
    "frequency_map",
    "time_map",
    "pol_map",
    "l",
    "m",
    "processing_function_threads",
)
_INT_MAX = 2**31 - 1
_REFERENCE = (
    "astroviper.processing_functions.imaging.gridders.direct_fourier_transform_cpp"
    "._direct_fourier_transform_ext"
)
_FAST_EXT = "astroviper._kernels.fast.dft._dft_fast_ext"
_PRELUDE = ("exact_fp.cuh", "dft_phasor.cuh")
#: Values per chunk of a pass over the model or the rows.
_CHUNK = 1 << 20
_MODEL_DTYPES = tuple(np.dtype(t) for t in ("f4", "f8", "c8", "c16"))
_VIS_DTYPES = (np.dtype("c8"), np.dtype("c16"))
_F8, _I8 = np.dtype(np.float64), np.dtype(np.int64)
# In steps 1-3; step 4 widens it to L10's grammar (masks 0 to 15).
_VARIANT = re.compile(r"g([12])(?:,emu([0-9]|1[0-5]))?")

_logger = logging.getLogger("astroviper.kernels")


# ---------------------------------------------------------------------------------------------- options
class _Options(NamedTuple):
    """A bound entry's options (see :func:`bind`)."""

    min_size: int
    limit: tuple | None  # None, ("bytes", n) or ("fraction", f)
    var: int | None  # the cos/sin variant forced (1, 2), or None: auto
    emu: int | None  # the EMU mask forced, or None: auto
    share: object  # "auto", "off" or the GPU's fraction of the rows
    cpu_isa: str


def _limit(value):
    """The device memory limit that ``gpu_memory_limit`` sets: ``None``,
    ``("bytes", n)`` or ``("fraction", f)``."""
    if value is None:
        return None
    if type(value) is bool or not isinstance(value, int | str):
        raise TypeError(
            f"gpu_memory_limit must be None, an int or a str, not {type(value).__name__}"
        )
    if isinstance(value, int):
        if value > 0:
            return ("bytes", int(value))
    elif (
        re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?%", value)
        and 0.0 < float(value[:-1]) <= 100.0
    ):
        return ("fraction", float(value[:-1]) / 100.0)
    raise ValueError(
        f"gpu_memory_limit={value!r}: expected a byte count > 0 (such as 6442450944) "
        "or a percentage of the device memory (such as '25%')"
    )


def _count(name, value, minimum, what):
    """``value``, an int >= ``minimum`` (bool refused), or ``None``."""
    if value is None:
        return None
    expected = f"{name}={value!r}: expected {what}"
    if type(value) is bool or not isinstance(value, int):
        raise TypeError(f"{expected}, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(expected)
    return int(value)


def _share_option(share):
    """``share``: ``"auto"``, ``"off"``, or the GPU's fraction of the rows as
    a float in [0, 1] (an int or a float; bool refused)."""
    if isinstance(share, str) and share in ("auto", "off"):
        return share
    if (
        type(share) is bool
        or not isinstance(share, int | float)
        or not 0.0 <= share <= 1.0  # NaN fails too
    ):
        raise ValueError(
            f"_share={share!r}: expected 'auto', 'off' or the GPU's fraction of "
            "the rows, in [0, 1]"
        )
    return float(share)


def _options(gpu_min_size, gpu_memory_limit, variant, share, cpu_isa):
    # params: _runtime.bind_options(...) with unit="term count" (D-D4) and _switch.memory_limit at the merge
    min_size = _count("gpu_min_size", gpu_min_size, 0, "a term count >= 0")
    limit = _limit(gpu_memory_limit)
    match = _VARIANT.fullmatch(variant) if isinstance(variant, str) else None
    auto = isinstance(variant, str) and variant == "auto"
    if not auto and (match is None or match.group(2) not in (None, "0")):
        raise ValueError(
            f"_variant={variant!r}: expected 'auto', or 'g1' or 'g2' with an optional "
            "',emu<mask>' (mask 0 to 15) (only mask 0 is built yet)"
        )
    var = emu = None
    if match:
        var = int(match.group(1))
        emu = None if match.group(2) is None else int(match.group(2))
    if not (isinstance(cpu_isa, str) and cpu_isa in ("best", "generic")):
        raise ValueError(
            f"_cpu_isa={cpu_isa!r}: expected 'best' (the best instruction set of the "
            "CPU) or 'generic' (the baseline routines)"
        )
    return _Options(
        DEFAULT_MIN_SIZE if min_size is None else min_size,
        limit,
        var,
        emu,
        _share_option(share),
        cpu_isa,
    )


_DEFAULT = _options(None, None, "auto", "auto", "best")


def dft_predict(*args, **kwargs):
    """``dft_predict`` of the reference, with the same arguments and contract.

    Writes the predicted visibilities into ``vis_data`` in place, on the GPU
    or on the CPU (see the module docstring): byte for byte as ``dft=fast``
    writes them; the reference runs the calls it would convert or reject, and
    raises its exceptions.
    """
    _call(_DEFAULT, args, kwargs)


def bind(
    entry,
    *,
    gpu_min_size=None,
    gpu_memory_limit=None,
    _variant="auto",
    _share="auto",
    _cpu_isa="best",
):
    """Entry ``entry`` of this module with its options.

    Parameters
    ----------
    entry : str
        ``"dft_predict"``.
    gpu_min_size : int or None
        The calls with fewer terms (samples x n_l n_m) run on the CPU; 0
        sends every call the GPU can take to the GPU. None:
        ``DEFAULT_MIN_SIZE``.
    gpu_memory_limit : int, str or None
        The most device memory a call may use (a byte count > 0 or ``"<p>%"``
        of the device's memory). None: no limit but CuPy's.
    _variant, _share, _cpu_isa
        Private options for tests and benchmarks (see the module docstring).

    Returns
    -------
    callable
        The entry, with the reference's arguments and contract (the module's
        own entry when every option has its default).

    Raises
    ------
    TypeError, ValueError
        For another entry (``ValueError``) or an invalid option, which the
        message names.
    """
    if entry != "dft_predict":
        raise ValueError(f"{entry!r} is not an entry of {__name__}: dft_predict")
    options = _options(gpu_min_size, gpu_memory_limit, _variant, _share, _cpu_isa)
    if options.cpu_isa == "generic":
        # params: pass isa=_cpu_isa to _dft_fast_ext.dft_predict and decide at the merge (WAVE2 §1.5 #4) and drop this check
        fast = _fast_ext()
        if fast is not None and fast.ISA != "generic":
            raise ValueError(
                "_cpu_isa='generic': this build's dft=fast selects its instruction "
                f"set at its import ({fast.ISA!r} here); per call it is selected "
                "with the kernels parameter"
            )
    if options == _DEFAULT:
        return dft_predict

    @functools.wraps(dft_predict)
    def bound(*args, **kwargs):
        _call(options, args, kwargs)

    return bound


# ---------------------------------------------------------------------------------------------- environment
_UNSET = object()
_fast_module = _UNSET


def _fast_ext():
    """The fast extension (``_dft_fast_ext``), imported at the first call, or
    None when it is not available (logged once: every call then writes the
    reference's bytes)."""
    global _fast_module
    if _fast_module is _UNSET:
        try:
            module = importlib.import_module(_FAST_EXT)
        except ImportError as e:
            _logger.warning("dft=gpu: %s; every call writes the reference's bytes", e)
            module = None
        _fast_module = module
    return _fast_module


def _reference():
    return importlib.import_module(_REFERENCE)


def available():
    """Whether CuPy is installed (imports no CuPy)."""
    return importlib.util.find_spec("cupy") is not None


def check_environment():
    """The checks that touch no device (``_runtime.check_environment``):
    ``CUPY_GPU_MEMORY_LIMIT`` (``ValueError``), and CuPy with NVRTC and the
    CUDA headers (``RuntimeError``)."""
    _runtime.check_environment()


# ---------------------------------------------------------------------------------------------- binding
class _Call(NamedTuple):
    """A call that the mirror of the fast binding takes, its arrays as given."""

    model: np.ndarray
    vis: np.ndarray
    uvw: np.ndarray
    frequency: np.ndarray
    frequency_map: np.ndarray
    time_map: np.ndarray
    pol_map: np.ndarray
    l: np.ndarray
    m: np.ndarray
    threads: int


def _argument(name, args, kwargs):
    """The argument ``name`` of a call, or None when it is not given."""
    index = _PARAMETERS.index(name)
    return args[index] if index < len(args) else kwargs.get(name)


def _shape_bound(args, kwargs):
    """n_time n_baseline n_chan n_l n_m, from the shapes alone, or None when
    they cannot be read."""
    shapes = (
        getattr(_argument("vis_data", args, kwargs), "shape", None),
        getattr(_argument("model", args, kwargs), "shape", None),
    )
    if not all(isinstance(s, tuple) for s in shapes):
        return None
    if len(shapes[0]) != 4 or len(shapes[1]) != 5:
        return None
    return math.prod(shapes[0][:3]) * shapes[1][3] * shapes[1][4]


def _int(value):
    """pybind11's conversion of ``value`` to a C int, or None where the mirror
    does not take ``value`` (another type, or out of range)."""
    if type(value) in (int, bool) or isinstance(value, np.integer):
        value = operator.index(value)
        return value if -_INT_MAX - 1 <= value <= _INT_MAX else None
    return None


def _typed(array, dtype):
    """An argument that the reference reads as given: an ndarray (no
    subclass) of ``dtype`` in native byte order, C-contiguous."""
    return (
        type(array) is np.ndarray
        and array.dtype == dtype
        and array.dtype.isnative
        and array.flags.c_contiguous
    )


def _overlaps(a, b):
    """The binding's overlaps(): the two arrays' byte ranges intersect."""
    a0, b0 = a.__array_interface__["data"][0], b.__array_interface__["data"][0]
    return a.nbytes > 0 and b.nbytes > 0 and a0 < b0 + b.nbytes and b0 < a0 + a.nbytes


def _valid_map(values, length, limit):
    """The binding's valid_map (the reference's require_map)."""
    if values.ndim != 1 or values.shape[0] != length:
        return False
    return length == 0 or (int(values.min()) >= 0 and int(values.max()) < limit)


def _r2_max(l, m):
    """max l^2 + max m^2, as the binding sums them (float64)."""
    return float(np.max(l * l, initial=0.0)) + float(np.max(m * m, initial=0.0))


def _bind(args, kwargs):
    """``(call, None)`` for a call that the fast binding's ``accept()``
    (``fast/dft/python/bindings.cpp``) takes, or ``(None, reason)``: its Python
    mirror, checked in its order. It is conservative: it may decline what
    ``accept()`` takes (an array subclass, a threads value that is not an int,
    a bool or a NumPy integer), never the reverse. Misaligned arrays are
    taken."""
    if len(args) > len(_PARAMETERS):
        return None, "arguments"
    bound = dict(zip(_PARAMETERS, args, strict=False))
    for name, value in kwargs.items():
        if name not in _PARAMETERS or name in bound:
            return None, "arguments"
        bound[name] = value
    if any(name not in bound for name in _PARAMETERS[:9]):
        return None, "arguments"
    model, vis, uvw, frequency, frequency_map, time_map, pol_map, l, m = (
        bound[name] for name in _PARAMETERS[:9]
    )
    # Types: model and vis_data of the reference's dtypes, the others typed.
    if type(model) is not np.ndarray or type(vis) is not np.ndarray:
        return None, "types"
    if model.dtype not in _MODEL_DTYPES or not model.dtype.isnative:
        return None, "types"
    if vis.dtype not in _VIS_DTYPES or not vis.dtype.isnative:
        return None, "types"
    for array, dtype in (
        (uvw, _F8),
        (frequency, _F8),
        (frequency_map, _I8),
        (time_map, _I8),
        (pol_map, _I8),
        (l, _F8),
        (m, _F8),
    ):
        if not _typed(array, dtype):
            return None, "types"
    threads = _int(bound.get("processing_function_threads", 1))
    if threads is None:
        return None, "types"
    # The checks of dft_predict_bind on the shapes and layouts, in its order.
    if model.ndim != 5 or not model.flags.c_contiguous:
        return None, "shapes"
    if uvw.ndim != 3 or uvw.shape[2] != 3 or vis.ndim != 4:
        return None, "shapes"
    if vis.shape[:2] != uvw.shape[:2]:
        return None, "shapes"
    if not vis.flags.c_contiguous or not vis.flags.writeable:
        return None, "shapes"
    n_time, _, n_vis_chan, n_pol = vis.shape
    m_time, m_chan, m_pol, n_l, n_m = model.shape
    if frequency.ndim != 1 or frequency.shape[0] != n_vis_chan:
        return None, "shapes"
    inputs = (model, uvw, frequency, frequency_map, time_map, pol_map, l, m)
    if any(_overlaps(vis, a) for a in inputs):
        return None, "overlap"
    if not (
        _valid_map(frequency_map, n_vis_chan, m_chan)
        and _valid_map(time_map, n_time, m_time)
        and _valid_map(pol_map, n_pol, m_pol)
    ):
        return None, "maps"
    if l.ndim != 1 or l.shape[0] != n_l or m.ndim != 1 or m.shape[0] != n_m:
        return None, "lm"
    if not (np.isfinite(l).all() and np.isfinite(m).all()) or not _r2_max(l, m) < 1.0:
        return None, "lm"
    return _Call(*inputs[:1], vis, *inputs[1:], threads), None


# ---------------------------------------------------------------------------------------------- routing
class _Plan(NamedTuple):
    """A call's samples: per model plane (index a_time * m_chan + a_chan, as
    ``decide()`` numbers them) its used rows, channels and samples."""

    used: np.ndarray  # (n_time, n_baseline): the used rows (all three uvw finite)
    used_rows: int
    rows: tuple  # per plane
    channels: tuple  # per plane
    samples: tuple  # per plane: rows x channels
    total: int  # samples of the call: used rows x n_vis_chan
    terms: int  # total x n_l n_m
    planes: tuple  # the planes with samples, in order
    threads: int  # the threads (<= 0: the cores), at most the used rows


class _Chains(NamedTuple):
    """A plane's chains: its referenced model polarizations with
    bitwise-equal planes merged (one each), the chain of each visibility
    polarization, and whether a referenced imaginary part is not +-0."""

    chains: tuple
    chain_of: tuple
    cplx: bool


def _plan(call):
    m_time, m_chan, _, n_l, n_m = call.model.shape
    used = np.isfinite(call.uvw).all(axis=2)
    rows_of_time = np.zeros(m_time, np.int64)
    np.add.at(rows_of_time, call.time_map, used.sum(axis=1))
    channels_of = np.bincount(call.frequency_map, minlength=m_chan)
    rows = tuple(int(rows_of_time[p // m_chan]) for p in range(m_time * m_chan))
    channels = tuple(int(channels_of[p % m_chan]) for p in range(m_time * m_chan))
    samples = tuple(r * c for r, c in zip(rows, channels, strict=True))
    used_rows = int(np.count_nonzero(used))
    total = used_rows * call.vis.shape[2]
    threads = call.threads if call.threads > 0 else (os.cpu_count() or 1)
    return _Plan(
        used,
        used_rows,
        rows,
        channels,
        samples,
        total,
        total * n_l * n_m,
        tuple(p for p, s in enumerate(samples) if s),
        min(threads, max(used_rows, 1)),
    )


def _route(call, options, per_thread):
    """``(reason, plan)``: the reason the CPU runs a call by its samples
    (``"empty"``, ``"floor"``, ``"fill"``), or None. Performance only."""
    plan = _plan(call)
    if plan.terms == 0 or call.vis.shape[3] == 0:
        return EMPTY, plan
    if options.min_size:
        if plan.terms < options.min_size:
            return FLOOR, plan
        if plan.total < per_thread * plan.threads * len(plan.planes):
            return FILL, plan
    return None, plan


def _chunks(values):
    """``values`` (1-D) in chunks of at most :data:`_CHUNK` values."""
    for start in range(0, values.shape[0], _CHUNK):
        yield values[start : start + _CHUNK]


def _in_range(call, plan):
    """Every used sample's scaled u, v and w finite with (|u| + |v|) + |w| <
    2^50 turns, as the host scales them: scale = RN(f / 299792458.0),
    u = RN(uvw0 scale). |RN(x s)| grows with |s| and the sum with its terms,
    so each used row is tested at the largest |scale| (a non-finite scale
    gives a non-finite product)."""
    scale = np.max(np.abs(call.frequency / _SPEED_OF_LIGHT), initial=0.0)
    rows = call.uvw.reshape(-1, 3)
    used = plan.used.reshape(-1)
    step = _CHUNK // 4
    for start in range(0, rows.shape[0], step):
        part = np.abs(rows[start : start + step][used[start : start + step]])
        with np.errstate(invalid="ignore", over="ignore"):
            part *= scale
            turns = (part[:, 0] + part[:, 1]) + part[:, 2]
        if not np.all(turns < _RANGE):  # NaN fails too
            return False
    return True


def _plane_values(call, p, referenced):
    """``(finite, A, cplx)`` of plane ``p``'s referenced values: all finite,
    the largest |re| or |im|, and whether an imaginary part is not +-0."""
    m_chan = call.model.shape[1]
    complex_model = call.model.dtype.kind == "c"
    largest, cplx = 0.0, False
    for pol in referenced:
        plane = call.model[p // m_chan, p % m_chan, pol].reshape(-1)
        for part in _chunks(plane):
            if not np.isfinite(part).all():
                return False, largest, cplx
            if complex_model:
                largest = max(
                    largest,
                    float(np.max(np.abs(part.real), initial=0.0)),
                    float(np.max(np.abs(part.imag), initial=0.0)),
                )
                cplx = cplx or bool(np.any(part.imag != 0))
            else:
                largest = max(largest, float(np.max(np.abs(part), initial=0.0)))
    return True, largest, cplx


def _same_plane(a, b):
    """Whether two model planes (1-D views) are bitwise equal."""
    word = np.dtype(f"u{a.dtype.itemsize // (2 if a.dtype.kind == 'c' else 1)}")
    return all(
        np.array_equal(x.view(word), y.view(word))
        for x, y in zip(_chunks(a), _chunks(b), strict=True)
    )


def _plane_chains(call, p, pol_map):
    """``(chains, chain_of)`` of plane ``p``, or None beyond
    :data:`_MAX_CHAINS` chains."""
    m_chan = call.model.shape[1]
    plane = call.model[p // m_chan, p % m_chan]
    chains, chain = [], {}
    for pol in pol_map:
        if pol in chain:
            continue
        values = plane[pol].ravel()
        h = next(
            (h for h, q in enumerate(chains) if _same_plane(values, plane[q].ravel())),
            None,
        )
        if h is None:
            if len(chains) == _MAX_CHAINS:
                return None
            chains.append(pol)
            h = len(chains) - 1
        chain[pol] = h
    return tuple(chains), tuple(chain[pol] for pol in pol_map)


def _domain(call, plan):
    """``(None, chains)`` for a call within the GPU direct path's domain (GD4
    §2.3, with the stricter range), ``chains`` a :class:`_Chains` per plane
    with samples in ``plan.planes``'s order; else ``(reason, None)``: the
    cheapest test first (the rows, then the values, then the chains)."""
    if not _in_range(call, plan):
        return RANGE, None
    pol_map = [int(p) for p in call.pol_map.tolist()]
    referenced = sorted(set(pol_map))
    n_l, n_m = call.model.shape[3:]
    n_min = math.sqrt(1.0 - _r2_max(call.l, call.m))
    cplx = []
    for p in plan.planes:
        finite, largest, plane_cplx = _plane_values(call, p, referenced)
        if not finite or 32.0 * largest * n_l * n_m > _OVERFLOW * n_min:
            return VALUES, None
        cplx.append(plane_cplx)
    chains = []
    for p, plane_cplx in zip(plan.planes, cplx, strict=True):
        found = _plane_chains(call, p, pol_map)
        if found is None:
            return CHAINS, None
        chains.append(_Chains(*found, plane_cplx))
    return None, tuple(chains)


def _call(options, args, kwargs):
    fast = _fast_ext()
    if fast is None:
        return _call_without_fast(options, args, kwargs)
    if options.min_size:
        bound = _shape_bound(args, kwargs)
        if bound is not None and bound < options.min_size:
            return _cpu(fast, FLOOR, args, kwargs)
    path, engines = fast.decide(*args, **kwargs)
    if path == fast.DECLINED:
        # A keyword isa or _variant lands here: the reference raises its TypeError.
        call, reason = _bind(args, kwargs)
        return _declined(FAST if call is not None else reason, args, kwargs)
    if path == "S":
        return _call_s(fast, options, args, kwargs)
    if path != "B" or any(e not in ("R", None) for e in engines):
        return _fast(fast, args, kwargs)
    call, reason = _bind(args, kwargs)
    if call is None:
        return _cpu(fast, reason, args, kwargs)
    reason, plan = _route(call, options, _FILL_PER_THREAD["fast"])
    chains = None
    if reason is None:
        reason, chains = _domain(call, plan)
    if reason is None:
        reason = _on_gpu(fast, call, plan, chains, options, args, kwargs)
    if reason is not None:
        return _cpu(fast, reason, args, kwargs)
    return None


def _call_s(fast, options, args, kwargs):
    """A call that ``decide()`` sends to path S: ``gpu_s`` (C3), or the CPU
    route (``dft=fast``'s path S) for the mirror's reason, ``"empty"``,
    ``"floor"``, ``"layout"``, ``"fill"``, ``"fit"`` or ``"device_busy"``."""
    call, reason = _bind(args, kwargs)
    if call is None:
        return _cpu(fast, reason, args, kwargs)
    reason, plan = _route(call, options, 0)  # the fill rule is path S's (_dft_s)
    planes = None
    if reason is None:
        reason, planes = _dft_s.plan(fast, call, plan, options)
    if reason is None:
        reason = _on_gpu_s(fast, call, plan, planes, options, args, kwargs)
    if reason is not None:
        return _cpu(fast, reason, args, kwargs)
    return None


def _on_gpu_s(fast, call, plan, planes, options, args, kwargs):
    """Run a path S call on the GPU (``gpu_s``: ``_dft_s.run`` on its
    ``planes``) and return None, its trace line ``"gpu_s"`` with the run's
    statistics; or return the reason the CPU runs it, with nothing written
    (``"fit"``, ``"share"``, or ``_runtime.DEVICE_BUSY``: another call holds
    the device).
    The cos/sin variant is ``_variant``'s, else per block G1 below 64
    samples per multiprocessor and G2 from there (GD4 §4.4's rule)."""
    device = _runtime.require_device()
    with _runtime.claim(device, KERNEL) as held:
        if not held:
            return _runtime.DEVICE_BUSY
        stats, reason = {}, None
        try:
            reason = _dft_s.run(
                _dft_s.executor(device), fast, call, planes, options, stats
            )
        finally:
            if reason is None:
                report_path(KERNEL, GPU_S, **stats)
        return reason


def _call_without_fast(options, args, kwargs):
    """A call without the fast extension: the GPU or the reference."""
    call, reason = _bind(args, kwargs)
    if call is None:
        return _declined(reason, args, kwargs)
    if options.min_size and _shape_bound(args, kwargs) < options.min_size:
        return _cpu(None, FLOOR, args, kwargs)
    reason, plan = _route(call, options, _FILL_PER_THREAD["ref"])
    if reason is not None:
        return _cpu(None, reason, args, kwargs)
    reason, chains = _domain(call, plan)
    if reason is not None:
        return _declined(reason, args, kwargs)
    reason = _on_gpu(None, call, plan, chains, options, args, kwargs)
    if reason is not None:
        return _cpu(None, reason, args, kwargs)
    return None


def _cpu(fast, reason, args, kwargs):
    """The call run on the CPU by the fast extension, whose bytes the GPU
    writes (by the reference when it declines it, or without it)."""
    if fast is not None:
        path = fast.dft_predict(*args, **kwargs)
        report_path(KERNEL, ROUTED, reason=reason, cpu_path=path)
        if path != fast.DECLINED:
            return None
    report_path(KERNEL, ROUTED, reason=reason, cpu_path="ref")
    _reference().dft_predict(*args, **kwargs)
    return None


def _declined(reason, args, kwargs):
    report_path(KERNEL, DECLINED, reason=reason)
    _reference().dft_predict(*args, **kwargs)
    return None


def _fast(fast, args, kwargs):
    """The call run by dft=fast on its own path (the reference when it
    declines it at run time, for lack of resources)."""
    path = fast.dft_predict(*args, **kwargs)
    if path == fast.DECLINED:
        return _declined(RESOURCES, args, kwargs)
    report_path(KERNEL, path)
    return None


# ---------------------------------------------------------------------------------------------- the GPU
def _on_gpu(fast, call, plan, chains, options, args, kwargs):
    """Run the call on the GPU and return None, or return the reason the CPU
    runs it (``_runtime.DEVICE_BUSY``: another call holds the device)."""
    device = _runtime.require_device()
    with _runtime.claim(device, KERNEL) as held:
        if not held:
            return _runtime.DEVICE_BUSY
        return _gpu(device, fast, call, plan, chains, options, args, kwargs)


def _gpu(device, fast, call, plan, chains, options, args, kwargs):
    raise NotImplementedError("dft=gpu: the device path is written in step 2")
