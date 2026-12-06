"""
GPU DFT imager, ``dft_image=gpu``: ``dft_image`` and ``dft_image_uv_sampling``
with the exact w term.

The entries take the reference's arguments (``gridders/direct_fourier_transform/direct_fourier_transform_cpp``)
and leave ``image`` and ``normalization`` byte for byte as the fast CPU imager's
engine IR leaves them (``astroviper._kernels.fast.dft_image``, its private
``engine="I"``), and they raise what the reference raises: a call that the
fast imager's shared predicate declines runs the reference as given. IR is the
reference's arithmetic with the reference's small-angle tiles evaluated in the
small-angle mode the build has (:data:`BUILT_MODE`, ``"P"``, which must be the
fast imager's ``SMALL_ANGLE``): the reference's truncated series replaced by
the reference's own ``cos_sin_of_turns`` of fl(w (n - 1)), so there is no
expansion, recurrence, gridding or w-stacking anywhere and the w term is the
reference's exact phase. Every element that no small-angle term reaches (every
element of a call whose kept samples all have w = 0, and every full-phase term)
is the reference's bytes. Routing a call, or a band of its rows, to the CPU
therefore never changes a byte; neither do the device, the cos/sin variant, the
launch sizes, the thread count or the instruction set.

On the GPU (``cuda/dft_image.cu``, after the preludes ``exact_fp.cuh`` and
``dft_phasor.cuh``) each pixel's chains are the reference's sequential sums
from +0 over the plane's stored samples in stored order, every operation one
IEEE binary64 operation rounded to nearest even. The host takes the stored
samples and the normalization from the fast imager (``_pack``: its bits, and
the normalization written first, as the reference writes it), forms n and
n - 1 per pixel and the reference's tiles in NumPy (one ufunc per operation),
and writes each plane after its last launch: for each visibility polarization
in order, ``image += narrow(n acc)`` in the image's arithmetic.

The entries need the fast imager (``_dft_image_fast_ext``): without it
:func:`available` is false, and :func:`check_environment` and every call
raise ``RuntimeError`` naming it.

Options (:func:`bind`)
----------------------
``gpu_min_size``
    The calls with fewer terms (kept samples x image pixels; polarizations are
    not counted) run on the CPU (IR). ``None``: :data:`DEFAULT_MIN_SIZE`; 0
    sends every call the GPU can take to the GPU. Above it a call runs on the
    CPU when the GPU would not be faster (``"fill"``). The shape bound
    n_time n_baseline n_chan n_l n_m is tested first, so that small calls cost
    no pass over their samples.
``gpu_memory_limit``
    The most device memory a call may use, counting what CuPy's memory pool of
    the process already holds: a byte count > 0 or ``"<p>%"`` (0 < p <= 100)
    of the device's memory; a call that does not fit runs on the CPU
    (``"fit"``; the process's first such call is logged as a warning, with
    its bytes). ``None``: no limit beyond CuPy's pool limit.

Private options, for tests and benchmarks only (no byte depends on them):
``_variant`` (``"auto"``, or ``"g1"``/``"g2"`` with an optional
``",emu<mask>"``, mask 0 to 15: the cos/sin variant and the products formed on
the integer pipe), ``_share`` (``"auto"``, ``"off"`` or the GPU's fraction of
the rows in [0, 1]: the last rows, in whole 4-row tiles, run on the CPU
meanwhile, by IR with the whole call's tiling; ``"auto"`` shares when the
CPU's fraction of the two rates, R_cpu(T) / (R_cpu(T) + R_gpu), lies in
[0.2, 0.9] and each part takes at least 0.2 s, the rates being the GPU's
estimate and the fast imager's one-thread ``RATES`` times min(T, the
process's logical CPUs), both scaled by the walls of the last shared call),
``_fail_plane`` (k: the k-th plane with samples, 1 the first,
fails at its first launch), ``_cpu_isa`` (``"best"`` or ``"generic"``: the
instruction set of the CPU routes and share), ``_block`` (samples per launch)
and ``_band_rows`` (image rows per pixel band, a multiple of 4).

Paths (the trace line of each call, ``report_path("dft_image", path, ...)``)
-------------------------------------------------------------------------
``"gpu"``
    The GPU ran the call (with ``mode``, ``variant``, ``samples``, ``pixels``,
    ``planes``, ``chains``, ``bands``, ``launches``, ``init_s``: the seconds
    the call spent on first use, opening the device (CuPy's import and the
    CUDA context, the process's first GPU call) and compiling or loading its
    kernels, about 0 for a later call, ``device_s``, ``host_s``,
    ``cpu_rows``, ``cpu_s``, ``cpu_path``: the path of its CPU band, or None
    without one, and ``device_bytes``).
``"routed"``
    IR ran it on the CPU, ``reason`` ``"floor"``, ``"fill"``, ``"fit"``,
    ``"device_busy"`` (another call held the device: ``_runtime.claim``) or
    ``"resources"`` (the fast imager could not store the call's samples
    after it had taken the call; nothing was written); ``cpu_path`` ``"I"``,
    or ``"ref"`` when IR declined it.
``"declined"``
    The reference ran it: the fast imager's predicate declined it (every call
    the reference binding would convert or reject, outputs that overlap an
    argument, an empty image, kept samples beyond the range in which the
    reference's phases are exact, or values that are not finite or could
    overflow a sum), and its conversions, results and exceptions are the
    reference's.

Memory. Host: the plane's sums (8 bytes a chain and pixel per part: 16 for a
complex image, 8 for a real one and the uv sampling), the geometry
(n and n - 1, 16 bytes a pixel, formed with 24 at most), the fast imager's
stored samples, and per pixel band its pixel list and the write's
temporaries (12 bytes a band pixel). Device (``_Run.need``, checked before
anything is written): per pixel band (at most 2^20 pixels) its pixel list
and sums, and per launch the samples' phasors (``_PHASOR_BYTES`` at most);
a band's buffers are released before the next band's, and the pool's cached
blocks are freed at the end of every call.

Errors are not retried on the CPU: ``RuntimeError`` when CuPy, a device or
NVRTC is missing, the process was forked after its parent opened the device,
or a compile, an allocation or a launch fails, and, after the GPU part, when
the CPU band raised or returned another path than IR's. A failure before the
normalization's write leaves both outputs untouched; a later one carries
``planes_written``, the planes with samples whose image was written (in order;
the later ones are untouched), and a note.
"""

import functools
import importlib
import importlib.util
import logging
import math
import os
import re
import threading
import time
from typing import NamedTuple

import numpy as np

from astroviper._kernels._switch import report_path
from astroviper._kernels.gpu import _runtime

__all__ = [
    "BUILT_MODE",
    "DECLINED",
    "DEFAULT_MIN_SIZE",
    "GPU",
    "ROUTED",
    "available",
    "bind",
    "check_environment",
    "dft_image",
    "dft_image_uv_sampling",
    "prewarm_call",
]

KERNEL = "dft_image"
#: The paths of a call (see the module docstring).
GPU, ROUTED, DECLINED = "gpu", "routed", "declined"
#: The small-angle mode this build evaluates, as the fast imager names it.
BUILT_MODE = "P"
#: The default of ``gpu_min_size``, in terms (kept samples x image pixels).
#: Kept by B2 (M, RTX 3090, eval/phase4/impl/l10/bench_b2_1.json): at one
#: thread the GPU wins from about 4e6 terms (64^2 and up, small-angle and
#: full-phase terms), by 1 to 30 ms a call below 2e7, less than its first use
#: costs a process (CUDA, the kernels' load); at 32^2 it loses up to 4e8.
DEFAULT_MIN_SIZE = 20_000_000
#: The reasons of a routed call (and ``_runtime.DEVICE_BUSY``): below the
#: floor, not faster on the GPU, beyond the device memory it may use, and the
#: fast imager's decline of ``_pack`` for lack of resources.
FLOOR, FILL, FIT, RESOURCES = "floor", "fill", "fit", "resources"
#: The time a launch aims at, in ms (as hogbom=gpu: no launch holds the display).
TARGET_MS = 25.0

_REFERENCE = (
    "astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp"
    "._direct_fourier_transform_ext"
)
_FAST = "astroviper._kernels.fast.dft_image"
_FAST_EXT = f"{_FAST}._dft_image_fast_ext"
#: The fast imager's engine that the GPU reproduces, and that its CPU routes run.
_IR = "I"
_PRELUDE = ("exact_fp.cuh", "dft_phasor.cuh")
_PARAMETERS = {
    "dft_image": (
        "image",
        "normalization",
        "vis_data",
        "uvw",
        "frequency_coord",
        "frequency_map",
        "time_map",
        "pol_map",
        "weight",
        "l",
        "m",
        "processing_function_threads",
    ),
}
_PARAMETERS["dft_image_uv_sampling"] = tuple(
    p for p in _PARAMETERS["dft_image"] if p != "vis_data"
)
_INT_MAX = 2**31 - 1
_SPEED_OF_LIGHT = 299792458.0
_TWO_PI = 6.28318530717958647692528676655900577
_TILE_TEST = 0.0078125  # the reference's kSmallAngle: its tile test (cpp:378-382)
_logger = logging.getLogger("astroviper.kernels")
_warned = set()  # the keys of the warnings logged (once per process each)

#: Pixels of a band at most; samples per upload; samples per launch at most;
#: the phasors of a launch at most (bytes). None changes a bit.
_BAND_PIXELS = 1 << 20
_CHUNK = 1 << 17
_BLOCK_MAX = 8192
_PHASOR_BYTES = 1 << 26
_THREADS = 64  # per block of the pixel kernel (its __launch_bounds__)
_THREADS_AUX = 256

#: The GPU's rate (terms/s) with w = 0 by band pixels, and the factors of the
#: paths 1 (core) and 2 (full phase): performance only. Measured by B2 (M,
#: RTX 3090, eval/phase4/impl/l10/bench_b2_1.json, fits bench_fit_b2_1.json):
#: the memo A2 store's first times (up to 400,029 rows, at most 3e10 terms)
#: on 32^2 to 512^2 images, variant "auto"; each rate the largest call's terms
#: over its device seconds, dft_image with 4 chains (one chain runs x1.3 to
#: x2.7 faster), the uv sampling with 1; each factor the median over the six
#: sizes of the path's rate over path 0's.
_GPU_FILL = {
    "dft_image": ((1024, 0.446e9), (4096, 1.77e9), (16384, 6.02e9), (25600, 7.96e9), (65536, 8.04e9), (262144, 10.03e9)),
    "dft_image_uv_sampling": ((1024, 1.96e9), (4096, 6.88e9), (16384, 24.3e9), (25600, 38.5e9), (65536, 40.3e9), (262144, 50.1e9)),
}  # fmt: skip
_GPU_PATH_FACTOR = {
    "dft_image": (1.0, 0.52, 0.55),
    "dft_image_uv_sampling": (1.0, 0.18, 0.19),
}
#: The GPU's estimated time of a call beyond its terms at the rates above:
#: seconds per call and per row of uvw (the fast imager's passes, the host's
#: geometry and write, the launches' fixed costs); and the fill rule's
#: factor: above the floor, IR runs a call whose GPU estimate exceeds this
#: factor times IR's. Performance only; B2 (M, as above): wall - terms / rate
#: = 6.5 ms + 0.161 us a row (least squares, 69 dft_image calls; 5.1 ms +
#: 0.024 us for the uv sampling); IR's estimate at T = 6 is x0.80 its wall
#: (the threads scale less than T); on the 156 calls of at least 2e7 terms
#: at T = 1 and 6 (38.3 s at the faster arm of each) the rule loses 2.66 s
#: at a factor of 0.8, 1.04 s at 1.25 and 0.67 s at 1.5 (two 32^2 calls).
_GPU_HOST_S = (0.006, 0.16e-6)
_FILL_FACTOR = 1.25
#: IR's rate per CPU thread (terms/s) by path, for each value that the fast
#: imager's measured ``RATES`` lacks (``{"I": {entry: (path 0, path 1, path
#: 2)}}``, one thread's terms/s; L9 S1 measured all six, so this table is
#: the fallback of a fast imager without them).
_CPU_RATE = {
    "dft_image": (1.03e9, 0.37e9, 0.39e9),
    "dft_image_uv_sampling": (1.82e9, 0.4e9, 0.37e9),
}
#: The "auto" share (GD §5.3): the CPU's fraction of the call's rates within
#: these bounds, and each part at least this many seconds at its rate. B2
#: (M, as above, memo A2 160^2): at T = 1 (f 0.11-0.13) a band gains 0.3-0.6 %,
#: so the lower bound is 0.2; at T = 6 "auto" gains 23 % (w zeroed) and 26 %
#: (true w), within 1 % of the best forced fraction.
_SHARE_BOUNDS = (0.2, 0.9)
_SHARE_MIN_S = 0.2
#: The EMU mask of the "auto" variant by the call's dominant path (GD §7.5):
#: dft_image, below and from 2^16 band pixels; the uv sampling uses none. B2
#: (M, as above): path 0 best 3 at 160^2 and 6 at 512^2; path 1 (core) 7 at
#: 160^2 (3 at 128^2, 0 at 64^2) and 8 at 256^2 and 512^2 (7 there x1.08,
#: x1.02); path 2 6 or 7 (within 1 %).
_AUTO_EMU = {0: (3, 6), 1: (7, 8), 2: (6, 6)}
#: Compute capabilities with a full-rate FP64 unit (no integer-pipe products).
_FULL_RATE_FP64 = {"60", "70", "80", "90", "100"}
_VARIANT = re.compile(r"g([12])(?:,emu([0-9]|1[0-5]))?")


class _Options(NamedTuple):
    """A bound entry's options (see :func:`bind`)."""

    min_size: int
    limit: tuple | None  # None, ("bytes", n) or ("fraction", f)
    var: int | None  # the cos/sin variant forced (1, 2), or None: auto
    emu: int | None  # the EMU mask forced, or None: auto
    share: object  # "auto", "off" or the GPU's fraction of the rows
    fail_plane: int | None
    cpu_isa: str
    block: int | None
    band_rows: int | None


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


def _options(
    gpu_min_size,
    gpu_memory_limit,
    variant,
    share,
    fail_plane,
    cpu_isa,
    block,
    band_rows,
):
    # the two public options as every GPU module validates them
    min_size, limit = _runtime.bind_options(gpu_min_size, gpu_memory_limit)
    match = _VARIANT.fullmatch(variant) if isinstance(variant, str) else None
    if variant != "auto" and match is None:
        raise ValueError(
            f"_variant={variant!r}: expected 'auto', or 'g1' or 'g2' with an optional "
            "',emu<mask>' (mask 0 to 15)"
        )
    var = emu = None
    if match:
        var = int(match.group(1))
        emu = None if match.group(2) is None else int(match.group(2))
    if share not in ("auto", "off"):
        if (
            type(share) is bool
            or not isinstance(share, int | float)
            or not 0.0 <= share <= 1.0
        ):
            raise ValueError(
                f"_share={share!r}: expected 'auto', 'off' or the GPU's fraction of "
                "the rows, in [0, 1]"
            )
        share = float(share)
    if cpu_isa not in ("best", "generic"):
        raise ValueError(
            f"_cpu_isa={cpu_isa!r}: expected 'best' (the best instruction set of the "
            "CPU) or 'generic' (the baseline routines)"
        )
    band_rows = _count("_band_rows", band_rows, 4, "a row count >= 4, a multiple of 4")
    if band_rows is not None and band_rows % 4:
        raise ValueError(f"_band_rows={band_rows!r}: expected a multiple of 4")
    return _Options(
        DEFAULT_MIN_SIZE if min_size is None else min_size,
        limit,
        var,
        emu,
        share,
        _count("_fail_plane", fail_plane, 1, "a plane position >= 1"),
        cpu_isa,
        _count("_block", block, 1, "a sample count >= 1"),
        band_rows,
    )


_DEFAULT = _options(None, None, "auto", "auto", None, "best", None, None)


def dft_image(*args, **kwargs):
    """``dft_image`` of the reference, with the same arguments and contract.

    Adds the call's samples into ``image`` and their weights into
    ``normalization``, in place, on the GPU or on the CPU (see the module
    docstring); the reference runs the calls it would convert or reject, and
    raises its exceptions.
    """
    _call("dft_image", _DEFAULT, args, kwargs)


def dft_image_uv_sampling(*args, **kwargs):
    """``dft_image_uv_sampling`` of the reference, with the same arguments and
    contract; see :func:`dft_image`."""
    _call("dft_image_uv_sampling", _DEFAULT, args, kwargs)


_ENTRY_FUNCTIONS = {
    "dft_image": dft_image,
    "dft_image_uv_sampling": dft_image_uv_sampling,
}


def bind(
    entry,
    *,
    gpu_min_size=None,
    gpu_memory_limit=None,
    _variant="auto",
    _share="auto",
    _fail_plane=None,
    _cpu_isa="best",
    _block=None,
    _band_rows=None,
):
    """Entry ``entry`` of this module with its options.

    Parameters
    ----------
    entry : str
        ``"dft_image"`` or ``"dft_image_uv_sampling"``.
    gpu_min_size : int or None
        The calls with fewer terms (kept samples x image pixels) run on the
        CPU; 0 sends every call the GPU can take to the GPU. None:
        ``DEFAULT_MIN_SIZE``.
    gpu_memory_limit : int, str or None
        The most device memory a call may use (a byte count > 0 or ``"<p>%"``
        of the device's memory); a call that does not fit runs on the CPU.
        None: no limit but CuPy's.
    _variant, _share, _fail_plane, _cpu_isa, _block, _band_rows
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
    function = _ENTRY_FUNCTIONS.get(entry)
    if function is None:
        raise ValueError(
            f"{entry!r} is not an entry of {__name__}: dft_image, dft_image_uv_sampling"
        )
    options = _options(
        gpu_min_size,
        gpu_memory_limit,
        _variant,
        _share,
        _fail_plane,
        _cpu_isa,
        _block,
        _band_rows,
    )
    if options == _DEFAULT:
        return function

    @functools.wraps(function)
    def bound(*args, **kwargs):
        _call(entry, options, args, kwargs)

    return bound


# ---------------------------------------------------------------------------------------------- environment
def _fast():
    """The fast imager (``astroviper._kernels.fast.dft_image``), whose
    ``decide``, ``_pack`` and ``_image_part`` this module calls; ``RuntimeError``
    naming ``_dft_image_fast_ext`` when it is not available."""
    try:
        return importlib.import_module(_FAST)
    except ImportError as e:
        raise RuntimeError(
            f"dft_image=gpu needs the fast DFT imager, {_FAST_EXT}, which is not "
            "available (not built, or skipped at configure time; the gpu extra is "
            f"for Linux x86-64, where it is built by default): {e}"
        ) from e


def _reference():
    return importlib.import_module(_REFERENCE)


def _check_mode(fast):
    if fast.SMALL_ANGLE != BUILT_MODE:
        raise RuntimeError(
            f"dft_image=gpu evaluates the small-angle mode {BUILT_MODE!r}, the fast "
            f"imager {fast.SMALL_ANGLE!r}: they must be the same"
        )


def available():
    """Whether the GPU entries can run here: CuPy is installed and the fast
    imager is built in the small-angle mode of this build (imports no CuPy)."""
    if importlib.util.find_spec("cupy") is None:
        return False
    try:
        _check_mode(_fast())
    except RuntimeError:
        return False
    return True


def check_environment():
    """The checks that touch no device: the fast imager is built
    (``RuntimeError`` naming ``_dft_image_fast_ext``) in this build's
    small-angle mode (:data:`BUILT_MODE`), and CuPy with NVRTC and the CUDA
    headers (``RuntimeError``, ``_runtime.check_environment``)."""
    _check_mode(_fast())
    _runtime.check_environment()


# ---------------------------------------------------------------------------------------------- routing
def _argument(entry, name, args, kwargs):
    """The argument ``name`` of a call, or None when it is not given."""
    index = _PARAMETERS[entry].index(name)
    return args[index] if index < len(args) else kwargs.get(name)


def _shape_bound(entry, args, kwargs):
    """n_time n_baseline n_chan n_l n_m, from the shapes alone, or None when
    they cannot be read (the call is then declined)."""
    data = _argument(
        entry, "vis_data" if entry == "dft_image" else "weight", args, kwargs
    )
    image = _argument(entry, "image", args, kwargs)
    shapes = getattr(data, "shape", None), getattr(image, "shape", None)
    if not all(isinstance(s, tuple) for s in shapes):
        return None
    if len(shapes[0]) != 4 or len(shapes[1]) != 5:
        return None
    return math.prod(shapes[0][:3]) * shapes[1][3] * shapes[1][4]


class _Call:
    """A call that the fast imager takes: its arguments by name, the
    reference's geometry of its image (:func:`_geometry`) and its dominant w
    path (:func:`_dominant_code`), each formed once."""

    def __init__(self, entry, values):
        self.entry, self.values = entry, values

    def __getitem__(self, name):
        return self.values[name]

    @property
    def uv(self):
        return self.entry == "dft_image_uv_sampling"

    @property
    def shape(self):
        return self.values["image"].shape

    @property
    def threads(self):
        """The call's thread count; T <= 0 (the reference's
        ``hardware_concurrency()``) counts as :func:`_cpus`."""
        value = self.values["processing_function_threads"]
        threads = int(value) if isinstance(value, bool) else int(_index(value))
        return threads if threads > 0 else _cpus()

    @functools.cached_property
    def geometry(self):
        return _geometry(self.values["l"], self.values["m"])

    @functools.cached_property
    def code(self):
        return _dominant_code(self, self.geometry[2])


def _index(value):
    """pybind11's int of a value the fast imager took."""
    try:
        return value.__index__()
    except AttributeError:
        return int(value)


def _named(entry, args, kwargs):
    values = dict(zip(_PARAMETERS[entry], args, strict=False)) | kwargs
    values.setdefault("processing_function_threads", 1)
    return _Call(entry, values)


def _interpolate(table, x):
    """``table``'s rate at ``x``, linear in log(x) between its points and
    constant beyond them."""
    xs = [math.log(p) for p, _ in table]
    ys = [r for _, r in table]
    t = math.log(max(x, 1))
    if t <= xs[0]:
        return ys[0]
    for k in range(1, len(xs)):
        if t <= xs[k]:
            return ys[k - 1] + (ys[k] - ys[k - 1]) * (t - xs[k - 1]) / (
                xs[k] - xs[k - 1]
            )
    return ys[-1]


def _gpu_rate(entry, code, pixels):
    return _interpolate(_GPU_FILL[entry], pixels) * _GPU_PATH_FACTOR[entry][code]


def _dominant_code(call, tile_max):
    """The w path most of the call's rows take (0: w = 0, 1: every tile on
    the reference's small-angle branch, 2: otherwise), from the raw uvw: a
    speed choice only."""
    w = np.asarray(call["uvw"])[..., 2].reshape(-1)
    if w.size == 0:
        return 0
    zero = int(np.count_nonzero(w == 0.0))
    if 2 * zero >= w.size:
        return 0
    frequency = np.asarray(call["frequency_coord"])
    scale = float(np.max(np.abs(frequency), initial=0.0)) / _SPEED_OF_LIGHT
    largest = float(np.max(tile_max, initial=0.0))
    with np.errstate(all="ignore"):  # the caller's error state is not IR's
        small = np.abs(_TWO_PI * w * scale) * largest <= _TILE_TEST
    return 1 if 2 * int(np.count_nonzero(small & (w != 0.0))) >= w.size - zero else 2


def _positive(value):
    """``value`` as a float when it is a finite rate > 0, else None."""
    if type(value) is bool or not isinstance(value, int | float):
        return None
    value = float(value)
    return value if math.isfinite(value) and value > 0.0 else None


def _cpus():
    """The logical CPUs this process may run on: its CPU affinity set (a Dask
    worker's or a container's CPU set, not the machine's), at least 1."""
    try:
        return max(len(os.sched_getaffinity(0)), 1)
    except (AttributeError, OSError):  # a platform without affinity sets
        return max(os.cpu_count() or 1, 1)


def _cpu_rates(fast, entry):
    """IR's rates of one thread (terms/s) of ``entry`` by path (0, 1, 2): the
    fast imager's ``RATES["I"][entry]`` where it has a finite value > 0, else
    :data:`_CPU_RATE`'s, value by value."""
    rates = getattr(fast, "RATES", None)
    rates = rates.get(_IR) if isinstance(rates, dict) else None
    rates = rates.get(entry) if isinstance(rates, dict) else None
    fallback = _CPU_RATE[entry]
    if not isinstance(rates, tuple | list) or len(rates) != len(fallback):
        return fallback
    return tuple(_positive(r) or f for r, f in zip(rates, fallback, strict=True))


def _rates(fast, call, code):
    """``(R_gpu, R_cpu(T))``, terms/s: the GPU's estimated rate on the call's
    pixels and dominant path, and IR's one-thread rate times min(T, the
    process's logical CPUs, :func:`_cpus`): a linear model, whose bias at
    many threads (they scale less than T) :data:`_FILL_FACTOR` absorbs."""
    pixels = call.shape[3] * call.shape[4]
    threads = min(call.threads, _cpus())
    return (
        _gpu_rate(call.entry, code, pixels),
        _cpu_rates(fast, call.entry)[code] * threads,
    )


def _seconds(call, samples, rates):
    """The estimated seconds of the call on the GPU and on the CPU (IR at the
    call's threads) at ``rates`` (:func:`_rates`): routing only."""
    terms = samples * call.shape[3] * call.shape[4]
    rows = math.prod(call["uvw"].shape[:2])
    host, per_row = _GPU_HOST_S
    return host + per_row * rows + terms / rates[0], terms / rates[1]


def _route(fast, call, info, options):
    """The reason the CPU runs a call that the fast imager takes (``"floor"``,
    ``"fill"``, ``"fit"`` for shapes beyond the device's indices), or None:
    performance only, never bytes."""
    samples = int(info["samples"])
    m_time, m_chan, m_pol, n_l, n_m = call.shape
    if options.min_size and samples * n_l * n_m < options.min_size:
        return FLOOR
    if max(n_l, n_m) > _INT_MAX:
        return FIT
    if options.min_size:
        gpu, cpu = _seconds(call, samples, _rates(fast, call, call.code))
        if gpu > _FILL_FACTOR * cpu:
            return FILL
    return None


# ---------------------------------------------------------------------------------------------- sharing (v1.1)
def _tile_rows(fraction, n_l):
    """The first rows [0, r_s) of a GPU fraction of the rows, in whole 4-row
    tiles: r_s = min(n_l, 4 round(fraction ceil(n_l / 4))), the nearest tile
    count (ties to even)."""
    return min(n_l, 4 * round(fraction * -(-n_l // 4)))


def _share_rows(share, n_l, terms, rates, factors=(1.0, 1.0)):
    """r_s, the rows [0, r_s) that the GPU computes of a call of ``n_l`` rows
    and ``terms`` terms; the CPU band has the rows [r_s, n_l) (none at n_l).

    ``share`` ``"off"``: no band; a GPU fraction in [0, 1]: its whole tiles
    (:func:`_tile_rows`); ``"auto"`` (GD §5.3): with the rates ``(R_gpu,
    R_cpu(T))`` times their calibration ``factors``, the CPU's fraction
    f = R_cpu / (R_cpu + R_gpu) must lie in :data:`_SHARE_BOUNDS`; then r_s
    is the GPU's 1 - f in whole tiles, with at least one tile on each side,
    and each part must take at least :data:`_SHARE_MIN_S` seconds at its
    rate; else no band. Timing only: no byte depends on r_s."""
    if share == "off":
        return n_l
    if share != "auto":
        return _tile_rows(share, n_l)
    r_gpu, r_cpu = rates[0] * factors[0], rates[1] * factors[1]
    if not (r_gpu > 0.0 and r_cpu > 0.0):
        return n_l
    f = r_cpu / (r_cpu + r_gpu)
    low, high = _SHARE_BOUNDS
    if not low <= f <= high:
        return n_l
    r_s = _tile_rows(1.0 - f, n_l)
    if r_s < 4 or r_s >= n_l:  # at least one tile on each side
        return n_l
    gpu_s = terms * r_s / n_l / r_gpu
    cpu_s = terms * (n_l - r_s) / n_l / r_cpu
    if min(gpu_s, cpu_s) < _SHARE_MIN_S:
        return n_l
    return r_s


def _calibrated(rates, gpu_terms, device_s, cpu_terms, cpu_s):
    """The calibration factors ``(GPU, CPU)`` of a shared call's walls: each
    part's measured rate (its terms over ``device_s``, the CPU band's over
    ``cpu_s``) over its estimate in ``rates`` (:func:`_rates`); None when a
    wall is shorter than :data:`_SHARE_MIN_S` (no measure of a rate)."""
    if not (device_s >= _SHARE_MIN_S and cpu_s >= _SHARE_MIN_S):
        return None
    return gpu_terms / device_s / rates[0], cpu_terms / cpu_s / rates[1]


class _Calibration:
    """The factors of the "auto" share's rates by (entry, dominant path), from
    the last shared call's walls: process state under a lock (timing only)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.factors = {}

    def get(self, key):
        with self.lock:
            return self.factors.get(key, (1.0, 1.0))

    def set(self, key, factors):
        with self.lock:
            self.factors[key] = factors


_calibration = _Calibration()


def _calibrate(run, stats):
    """After a shared call whose two parts both ran: its walls' factors
    (:func:`_calibrated`) for the next "auto" share of its entry and path."""
    if not 0 < run.r_gpu < run.n_l:
        return
    per_row = run.samples * run.n_m
    factors = _calibrated(
        run.rates,
        per_row * run.r_gpu,
        stats["device_s"],
        per_row * (run.n_l - run.r_gpu),
        stats["cpu_s"],
    )
    if factors is not None:
        _calibration.set((run.call.entry, run.code), factors)


def _call(entry, options, args, kwargs):
    fast = _fast()
    names = _PARAMETERS[entry]
    if len(args) > len(names) or not set(kwargs) <= set(names):
        # Not a call of the reference (an isa or a private option among the
        # keywords): the reference raises its TypeError.
        return _declined(entry, "args", args, kwargs)
    bound = _shape_bound(entry, args, kwargs)
    if options.min_size and bound is not None and bound < options.min_size:
        return _cpu(fast, entry, options, FLOOR, args, kwargs)
    path, info = fast.decide(entry, *args, engine=_IR, **kwargs)
    if path == fast.DECLINED:
        return _declined(entry, info.get("reason"), args, kwargs)
    call = _named(entry, args, kwargs)
    reason = _route(fast, call, info, options)
    if reason is None:
        t0 = time.perf_counter()
        device = _runtime.require_device()
        open_s = time.perf_counter() - t0  # the process's first call opens it
        try:
            with _runtime.claim(device, KERNEL) as held:
                reason = (
                    _gpu(device, fast, call, info, options, args, kwargs, open_s)
                    if held
                    else _runtime.DEVICE_BUSY
                )
        except BaseException as e:
            # A kept exception must not keep the call's buffers: the frames
            # below this one, _gpu's included (its run, with the device's l
            # and m, the stored samples and the CPU band), which _gpu cannot
            # clear while it runs, and this frame's call (its geometry).
            _runtime.clear_frames(e)
            call = None
            raise
    if reason is not None:
        return _cpu(fast, entry, options, reason, args, kwargs)
    return None


def _declined(entry, reason, args, kwargs):
    report_path(KERNEL, DECLINED, reason=reason)
    getattr(_reference(), entry)(*args, **kwargs)


def _cpu(fast, entry, options, reason, args, kwargs):
    """The call run on the CPU by IR, whose bytes the GPU writes (the
    reference when IR declines it)."""
    report_path(KERNEL, ROUTED, reason=reason, cpu_path=_IR)
    shape = getattr(_argument(entry, "image", args, kwargs), "shape", ())
    n_l = shape[3] if isinstance(shape, tuple) and len(shape) == 5 else 0
    path = fast._image_part(
        entry,
        *args,
        rows=(0, n_l),
        write_normalization=True,
        engine=_IR,
        isa=options.cpu_isa,
        **kwargs,
    )
    if path == fast.DECLINED:
        report_path(KERNEL, ROUTED, reason=reason, cpu_path="ref")
        getattr(_reference(), entry)(*args, **kwargs)


# ---------------------------------------------------------------------------------------------- geometry
def _geometry(l, m):
    """``(n, n - 1, tile_max)`` as the reference forms them: per pixel
    r2 = l l + m m, n = sqrt(1 - r2), n - 1 = -r2 / (1 + n) (``direction_n``),
    and per reference tile (4 rows x ceil(n_m / ceil(n_m / 64)) columns, in
    row-tile, column-tile order) the max |n - 1| (exact in any order). Under
    no NumPy error state but its own (IEEE's results, as IR's C++ forms
    them, whatever the caller's ``np.errstate``)."""
    l = np.array(l, np.float64)
    m = np.array(m, np.float64)
    with np.errstate(all="ignore"):
        r2 = (l * l)[:, None] + (m * m)[None, :]
        n = np.subtract(1.0, r2)
        np.sqrt(n, out=n)
        one_plus_n = np.add(1.0, n)
        nm1 = np.negative(r2, out=r2)  # in place: 3 arrays of 8 bytes a pixel at most
        np.divide(nm1, one_plus_n, out=nm1)
        del one_plus_n
    n_ct, tc = _column_tiles(m.size)
    n_rt = -(-l.size // 4)
    padded = np.zeros((4 * n_rt, n_ct * tc))
    np.abs(nm1, out=padded[: l.size, : m.size])
    tile_max = padded.reshape(n_rt, 4, n_ct, tc).max(axis=(1, 3))
    return n, nm1, tile_max


def _column_tiles(n_m):
    """The reference's column tiles: their count and width (``cpp:337-342``)."""
    n_ct = -(-n_m // 64)
    return n_ct, -(-n_m // n_ct)


def _pixels(r0, r1, n_m):
    """The pixels of rows [r0, r1) (r0 a multiple of 4) in tile-major order:
    ``(i, j, tile)``, int32, tile counted in the band."""
    n_ct, tc = _column_tiles(n_m)
    n_rt = -(-(r1 - r0) // 4)
    # (row tile, column tile, row in the tile, column in the tile), in C order
    rt = np.arange(n_rt, dtype=np.int32)[:, None, None, None]
    ct = np.arange(n_ct, dtype=np.int32)[None, :, None, None]
    i = r0 + 4 * rt + np.arange(4, dtype=np.int32)[None, None, :, None]
    j = tc * ct + np.arange(tc, dtype=np.int32)[None, None, None, :]
    shape = (n_rt, n_ct, 4, tc)
    inside = (i < r1) & (j < n_m)  # one byte a pixel of the padded tiles
    return tuple(np.broadcast_to(a, shape)[inside] for a in (i, j, n_ct * rt + ct))


def _chains(values):
    """The chains of a plane's stored values (n_s, n_pol, n_comp): the first
    polarization of each set of bitwise-equal value sequences, and per
    polarization its chain, or -1 for one whose values are all +-0 (its sums
    are +0: a chain from +0 absorbs +-0 terms)."""
    bits = np.ascontiguousarray(values).view(np.uint64)
    chains, chain_of = [], []
    for p in range(values.shape[1]):
        b = bits[:, p]
        if not np.any(b & np.uint64(0x7FFFFFFFFFFFFFFF)):
            chain_of.append(-1)
            continue
        h = next(
            (h for h, q in enumerate(chains) if np.array_equal(bits[:, q], b)), None
        )
        if h is None:
            chains.append(p)
            h = len(chains) - 1
        chain_of.append(h)
    return chains, chain_of


# ---------------------------------------------------------------------------------------------- the GPU
def _kinds(call):
    """``(CPLX, NCOMP)`` of the pixel kernel for the call's entry and image."""
    if call.uv:
        return False, 1
    return np.dtype(call["image"].dtype).kind == "c", 2


def _image_names(cplx, ncomp, var, emu, chains=(1, 2, 3, 4)):
    if not cplx:
        emu &= ~4  # no imaginary sums
    return tuple(
        f"dft_image_px<{nc}, {'true' if cplx else 'false'}, {ncomp}, {var}, {emu}>"
        for nc in chains
    )


def _names(cplx, ncomp, var, emu):
    """The kernels of a call: the pixel kernel for 1-4 chains, the axis
    phasors and the paths."""
    return _image_names(cplx, ncomp, var, emu) + (
        f"dft_image_axis<{var}>",
        "dft_image_paths",
    )


def _capability(device):
    return str(device.cp.cuda.Device(device.id).compute_capability)


def _auto_variant(device, uv, code, band_pixels):
    """The ``(VAR, EMU)`` of the "auto" variant for a call of the uv sampling
    (``uv``) or an image whose dominant path is ``code`` and whose bands have
    ``band_pixels`` pixels: G2 (G1 below two warps a multiprocessor) and the
    EMU mask of the dominant path on devices whose FP64 rate is a small
    fraction of their FP32 rate (:data:`_AUTO_EMU`)."""
    var = 1 if band_pixels < 64 * device.sm_count else 2
    emu = 0
    if not uv and _capability(device) not in _FULL_RATE_FP64:
        emu = _AUTO_EMU[code][band_pixels >= 1 << 16]
    return var, emu


def _variant(device, call, options, code, band_pixels):
    """``(VAR, EMU)``: each forced by ``_variant``, else "auto"'s
    (:func:`_auto_variant`)."""
    var, emu = _auto_variant(device, call.uv, code, band_pixels)
    return (
        var if options.var is None else options.var,
        emu if options.emu is None else options.emu,
    )


class _DoesNotFit(Exception):
    """The call needs more device memory than it may use (nothing written)."""


def _log_once(key, message, *args):
    """Log ``message`` as a warning, once per process for ``key``."""
    if key not in _warned:
        _warned.add(key)
        _logger.warning(message, *args)


def _rounded(*sizes):
    return sum(-(-int(s) // 512) * 512 for s in sizes)


class _Run:
    """One call on the GPU: its plan, device buffers and planes in order."""

    def __init__(self, device, fast, call, info, options, stats):
        self.device, self.cp, self.call, self.options = device, device.cp, call, options
        self.stats = stats
        m_time, m_chan, self.m_pol, self.n_l, self.n_m = call.shape
        self.cplx, self.ncomp = _kinds(call)
        self.parts = 2 if self.cplx else 1  # the sums' parts: (re, im), or re
        self.samples = int(info["samples"])
        self.n_pol = call["weight"].shape[3]
        self.n, self.nm1, self.tile_max = call.geometry
        self.code = call.code
        self.rates = _rates(fast, call, self.code)  # the estimates, uncalibrated
        self.r_gpu = _share_rows(
            options.share,
            self.n_l,
            self.samples * self.n_l * self.n_m,
            self.rates,
            _calibration.get((call.entry, self.code)),
        )
        rows = options.band_rows or max(4, _BAND_PIXELS // max(self.n_m, 1) // 4 * 4)
        self.bands = [
            (r, min(r + rows, self.r_gpu)) for r in range(0, self.r_gpu, rows)
        ]
        band_pixels = (
            (self.bands[0][1] - self.bands[0][0]) * self.n_m if self.bands else 0
        )
        self.var, self.emu = _variant(device, call, options, self.code, band_pixels)
        if not self.cplx:
            self.emu &= ~4
        self.written = 0
        self.packed = False  # whether the normalization was written
        self.band_failure = None  # how the CPU band failed: "raised" or its path
        stats.update(
            mode=BUILT_MODE,
            variant=f"g{self.var},emu{self.emu}",
            samples=self.samples,
            pixels=self.n_l * self.n_m,
            planes=0,
            chains=[],
            bands=len(self.bands),
            launches=0,
            init_s=0.0,  # _gpu's: the call's own first use of the device
            device_s=0.0,
            host_s=0.0,
            cpu_rows=self.n_l - self.r_gpu,
            cpu_s=0.0,
            cpu_path=None,
            device_bytes=0,
        )

    def _block(self, r0, r1):
        """Samples per launch: about TARGET_MS of work, and phasors within
        _PHASOR_BYTES."""
        if self.options.block is not None:
            return self.options.block
        pixels = (r1 - r0) * self.n_m
        rate = _gpu_rate(self.call.entry, self.code, pixels)
        target = round(TARGET_MS * 1e-3 * rate / max(pixels, 1))
        phasors = _PHASOR_BYTES // (16 * (r1 - r0 + self.n_m))
        return max(1, min(_BLOCK_MAX, target, phasors))

    def need(self):
        """The device bytes of the call: the most that one of its bands
        holds (:meth:`_band_need`; a band's buffers are released before the
        next band's). Each band has its own launch block (:meth:`_block`:
        the fewer its pixels, the more samples), so a short last band can
        hold more than the largest band."""
        if not self.bands:
            return 0
        sizes = {r1 - r0: (r0, r1) for r0, r1 in self.bands}  # every band size once
        return max(self._band_need(r0, r1) for r0, r1 in sizes.values())

    def _band_need(self, r0, r1):
        """The device bytes while the band of rows [r0, r1) runs: its pixel
        list, the sums of every chain and its tiles, ``l`` and ``m``, the
        sample chunk and the phasors and path bytes of the band's block."""
        pixels, rows = (r1 - r0) * self.n_m, r1 - r0
        tiles = -(-rows // 4) * _column_tiles(self.n_m)[0]
        chunk = min(self.samples, _CHUNK)
        block = min(self._block(r0, r1), chunk) or 1
        chains, part_bytes = self.n_pol, 8 * self.parts  # a chain's sums: per pixel
        return _rounded(
            *(4 * pixels,) * 3,
            8 * pixels,
            *(part_bytes * min(chains - g, 4) * pixels for g in range(0, chains, 4)),
            8 * tiles,
            8 * self.n_l,
            8 * self.n_m,
            24 * chunk,
            *(8 * self.ncomp * min(chains - g, 4) * chunk for g in range(0, chains, 4)),
            16 * block * rows,
            16 * block * self.n_m,
            block * tiles,
        )

    def prepare(self):
        """Compile the call's kernels and check that it fits the device memory
        it may use (``_DoesNotFit``); nothing is written."""
        t0 = time.perf_counter()
        self.functions = self.device.module(
            "dft_image",
            _names(self.cplx, self.ncomp, self.var, self.emu),
            prelude=_PRELUDE,
        )
        self.stats["module_s"] = time.perf_counter() - t0
        needed = self.need()
        available, cap = self.device.available(self.options.limit)
        if needed > available and self.device.reclaim():
            available, cap = self.device.available(self.options.limit)
        self.stats["device_bytes"] = needed
        if needed > available:
            raise _DoesNotFit(
                f"needs {needed} bytes, {available} available "
                f"({_runtime.limit_text(cap)})"
            )
        cp = self.cp
        self.d_l = cp.asarray(np.array(self.call["l"], np.float64))
        self.d_m = cp.asarray(np.array(self.call["m"], np.float64))

    def run(self, packed):
        """Image the rows [0, r_gpu) of the planes with the stored samples
        ``packed`` (``_pack``'s plane_start, u, v, w, values), each plane
        written after its last launch."""
        plane_start, u, v, w, values = packed
        n_planes = len(plane_start) - 1
        values = np.asarray(values).reshape(len(u), self.n_pol, self.ncomp)
        smp = np.empty((len(u), 3))
        smp[:, 0], smp[:, 1], smp[:, 2] = u, v, w
        image = np.asarray(self.call["image"])
        pol_map = np.asarray(self.call["pol_map"])
        m_chan = self.call.shape[1]
        position = 0
        for plane in range(n_planes):
            k0, k1 = int(plane_start[plane]), int(plane_start[plane + 1])
            if k0 == k1:
                continue
            position += 1
            chains, chain_of = _chains(values[k0:k1])
            self.stats["chains"].append(len(chains))
            if self.bands:  # else the CPU band has every row
                sums = None
                if chains:
                    plane_values = values[k0:k1]  # a view of the stored values
                    if chains != list(range(self.n_pol)):
                        plane_values = plane_values[:, chains]  # the chains' only
                    sums = self._plane(position, smp[k0:k1], plane_values)
                t0 = time.perf_counter()
                a_time, a_chan = divmod(plane, m_chan)
                _write(
                    image[a_time, a_chan],
                    pol_map,
                    chain_of,
                    sums,
                    self.n[: self.r_gpu],
                    self.bands[0][1] - self.bands[0][0],  # the bands' rows
                )
                self.stats["host_s"] += time.perf_counter() - t0
            self.written = position
            self.stats["planes"] = position

    def _plane(self, position, smp, values):
        """The sums (n_chains, parts, r_gpu, n_m) of one plane on the device:
        (re, im) for a complex image, re for a real one and the uv sampling.

        A band's buffers are released before the next band's are allocated,
        and an upload chunk's before the next chunk's, so that the pool holds
        at most what :meth:`need` counts (the pool orders a reuse on the
        stream after the launches that used a block)."""
        cp, f = self.cp, self.functions
        n_chains, n_s = values.shape[1], smp.shape[0]
        groups = [list(range(g, min(g + 4, n_chains))) for g in range(0, n_chains, 4)]
        sums = np.zeros((n_chains, self.parts, self.r_gpu, self.n_m))
        axis, paths = f[f"dft_image_axis<{self.var}>"], f["dft_image_paths"]
        image_names = _image_names(self.cplx, self.ncomp, self.var, self.emu)
        n_ct = _column_tiles(self.n_m)[0]
        i64, i32 = np.int64, np.int32
        for r0, r1 in self.bands:
            t0 = time.perf_counter()
            n_lb = r1 - r0
            pix = _pixels(r0, r1, self.n_m)
            n_px = pix[0].size
            n_tb = -(-n_lb // 4) * n_ct
            d_pix = [cp.asarray(a) for a in pix]
            d_nm1 = cp.asarray(np.ascontiguousarray(self.nm1[pix[0], pix[1]]))
            d_tiles = cp.asarray(
                np.ascontiguousarray(self.tile_max[r0 // 4 : -(-r1 // 4)])
            )
            accs = [cp.zeros((n_px, len(g), self.parts)) for g in groups]
            # no launch has more samples than an upload chunk of the plane
            block = min(self._block(r0, r1), n_s, _CHUNK)
            d_ru = cp.empty((block, n_lb, 2))
            d_rv = cp.empty((block, self.n_m, 2))
            d_paths = cp.empty((block, n_tb), np.uint8)
            px_grid = (-(-n_px // _THREADS),)
            d_smp = d_vals = d_s = None
            for c0 in range(0, n_s, _CHUNK):
                c1 = min(n_s, c0 + _CHUNK)
                d_smp = d_vals = d_s = d_v = None  # the previous chunk's, first
                d_smp = cp.asarray(smp[c0:c1])
                d_vals = [
                    cp.asarray(np.ascontiguousarray(values[c0:c1, g])) for g in groups
                ]
                for s0 in range(0, c1 - c0, block):
                    s1 = min(c1 - c0, s0 + block)
                    count = s1 - s0
                    if position == self.options.fail_plane:
                        raise RuntimeError(
                            f"dft_image=gpu: injected launch failure at plane {position} "
                            "(_fail_plane)"
                        )
                    d_s = d_smp[s0:s1]
                    _launch(
                        axis,
                        -(-count * n_lb // _THREADS_AUX),
                        _THREADS_AUX,
                        (d_s, i32(3), i64(count), self.d_l[r0:r1], i32(n_lb), d_ru),
                    )
                    _launch(
                        axis,
                        -(-count * self.n_m // _THREADS_AUX),
                        _THREADS_AUX,
                        (d_s[:, 1:], i32(3), i64(count), self.d_m, i32(self.n_m), d_rv),
                    )
                    _launch(
                        paths,
                        -(-count * n_tb // _THREADS_AUX),
                        _THREADS_AUX,
                        (d_s, i64(count), d_tiles, i32(n_tb), d_paths),
                    )
                    for g, acc, d_v in zip(groups, accs, d_vals, strict=True):
                        _launch(f[image_names[len(g) - 1]], px_grid[0], _THREADS,
                                (*d_pix[:2], d_pix[2], i64(n_px), d_nm1, self.d_l, self.d_m,
                                 i32(r0), i32(n_lb), i32(self.n_m), d_paths, i32(n_tb), d_s,
                                 d_v[s0:s1], d_ru, d_rv, i64(count), acc))  # fmt: skip
                    self.stats["launches"] += 1
            done = cp.cuda.Event(disable_timing=True)
            done.record()
            while not done.done:
                time.sleep(0.002)  # a blocking synchronize would spin a core
            for g, acc in zip(groups, accs, strict=True):
                host = acc.get()  # (n_px, len(g), parts)
                for h, chain in enumerate(g):
                    for part in range(self.parts):
                        sums[chain, part, pix[0], pix[1]] = host[:, h, part]
                del host
            # every reference to the band's buffers, the loop variables included
            del d_pix, d_nm1, d_tiles, accs, acc, d_ru, d_rv, d_paths
            del d_smp, d_vals, d_v, d_s
            self.stats["device_s"] += time.perf_counter() - t0
        return sums


def _launch(kernel, grid, threads, args):
    """One launch of ``kernel`` on the current stream (a module function, so
    that tests can make a launch fail)."""
    kernel((grid,), (threads,), args)


def _write(target, pol_map, chain_of, sums, n, band_rows):
    """The plane's write (``cpp:443-454``, ``add_to_pixel``): for each
    visibility polarization p in order, every pixel of rows [0, r_gpu) of
    ``target[pol_map[p]]`` += narrow(n acc), the narrowing IEEE's (overflow to
    inf), the addition one IEEE operation per component in the image's
    arithmetic with the pixel first; acc = +0 for a polarization without a
    chain (n +0 = +0). Band by band of ``band_rows`` rows, so that its
    temporaries are 12 bytes a band pixel; each pixel still takes the
    polarizations in order. Under no NumPy error state but its own (IR's C++
    reads none: the caller's ``np.errstate`` raises nothing here)."""
    rows = n.shape[0]
    with np.errstate(all="ignore"):
        for r0 in range(0, rows, band_rows):
            r1 = min(rows, r0 + band_rows)
            for p, q in enumerate(pol_map):
                h = chain_of[p]
                out = target[q, r0:r1]
                parts = (out.real, out.imag) if out.dtype.kind == "c" else (out,)
                for k, part in enumerate(parts):
                    if h < 0:
                        part += part.dtype.type(0.0)
                    else:
                        term = n[r0:r1] * sums[h, k, r0:r1]
                        part += term.astype(part.dtype, copy=False)


def _gpu(device, fast, call, info, options, args, kwargs, open_s=0.0):
    """Run the call on the GPU, holding the device: None, or the reason the
    CPU runs it, nothing written: ``"fit"`` when it does not fit the device
    memory it may use, ``"resources"`` when the fast imager declines to store
    its samples (``_pack`` returns None: an allocation failed after
    ``decide`` took the call). ``open_s``: the seconds the call took to open
    the device (:func:`_runtime.require_device`; about 0 but for the
    process's first GPU call), its trace's ``init_s`` with its kernels'
    compile or load."""
    stats = {}
    cp = device.cp
    run = None
    report = False
    try:
        with cp.cuda.Device(device.id), device.stream:
            run = _Run(device, fast, call, info, options, stats)
            try:
                run.prepare()
            except _DoesNotFit as e:
                _log_once(
                    FIT,
                    "dft_image=gpu: a call does not fit in the device memory "
                    "that is free and allowed (it %s): such calls run on the "
                    "CPU (logged once)",
                    str(e),  # its text only: the error would keep the frames
                )
                return FIT
            # The first write: the normalization, as the reference writes it.
            packed = fast._pack(call.entry, *args, write_normalization=True, **kwargs)
            if packed is None:  # declined: nothing written
                return RESOURCES
            report = True
            run.packed = True
            share = _start_share(fast, call, options, run, args, kwargs)
            try:
                run.run(packed)
            except BaseException:
                _join_share(share, stats, run, check=False)  # the GPU's error wins
                raise
            _join_share(share, stats, run)  # a failed band raises here
            _calibrate(run, stats)
    except BaseException as e:
        _runtime.clear_frames(e)  # a kept exception must not keep the buffers
        error = e
        if isinstance(e, cp.cuda.memory.OutOfMemoryError):
            error = RuntimeError(f"dft_image=gpu: out of device memory: {e}")
        elif isinstance(e, device.errors):
            error = RuntimeError(f"dft_image=gpu: CUDA error: {e}")
        written = run.written if run is not None else 0
        error.planes_written = written
        error.add_note(_note(run))
        if error is e:
            raise
        raise error from e
    finally:
        device.pool.free_all_blocks()
        if report:
            stats["init_s"] = open_s + stats.pop("module_s", 0.0)
            report_path(KERNEL, GPU, **stats)
    return None


def _start_share(fast, call, options, run, args, kwargs):
    """The CPU band [r_s, n_l) of a shared call, run by IR in a thread
    (with the whole call's tiling; it writes only those rows), or None."""
    if run.r_gpu >= run.n_l:
        return None
    result = {}

    def band():
        t0 = time.perf_counter()
        try:
            result["path"] = fast._image_part(
                call.entry,
                *args,
                rows=(run.r_gpu, run.n_l),
                write_normalization=False,
                engine=_IR,
                isa=options.cpu_isa,
                **kwargs,
            )
        except BaseException as e:  # raised after the GPU part
            result["error"] = e
        result["seconds"] = time.perf_counter() - t0

    thread = threading.Thread(target=band, name="dft_image=gpu CPU band")
    thread.result = result
    thread.start()
    return thread


def _join_share(share, stats, run, check=True):
    """Wait for the CPU band and trace it; with ``check``, a band that raised
    or returned another path than IR's raises ``RuntimeError`` (after the
    GPU part: the GPU's rows are written)."""
    if share is None:
        return
    share.join()
    result = share.result
    stats["cpu_s"] = result.get("seconds", 0.0)
    stats["cpu_path"] = result.get("path")
    rows = f"the CPU band (rows {run.r_gpu} to {run.n_l - 1})"
    if "error" in result:
        run.band_failure = "raised"
        if check:
            e = result["error"]
            raise RuntimeError(
                f"dft_image=gpu: {rows} raised {type(e).__name__}: {e}"
            ) from e
    elif result.get("path") != _IR:
        run.band_failure = result.get("path")
        if check:
            raise RuntimeError(
                f"dft_image=gpu: {rows} returned {result.get('path')!r}, not {_IR!r}"
            )


def _note(run):
    """The note of an error raised once the call had started: what it wrote."""
    if run is None or not run.packed:
        return "dft_image=gpu: the call wrote nothing"
    note = (
        f"dft_image=gpu: the call wrote the normalization and the image of "
        f"{run.written} of its planes with samples (in order), the later ones "
        "unchanged"
    )
    if run.r_gpu >= run.n_l:
        return note
    rows = f"the rows {run.r_gpu} to {run.n_l - 1}"
    if run.band_failure is None:
        band = "which its CPU band wrote in every plane"
    elif run.band_failure == "raised":
        band = "which its CPU band, which raised, may have written in part"
    else:
        band = (
            f"which its CPU band, which returned {run.band_failure!r}, left unchanged"
        )
    return f"{note} (but for {rows}, {band})"


# ---------------------------------------------------------------------------------------------- tests
def _device():
    return _runtime.require_device()


def _cos_sin_turns(turns, variant="g2"):
    """Test entry: the device's (cos, sin) of 2 pi ``turns`` by the cos/sin
    variant ``"g1"`` or ``"g2"`` of the pixel kernel."""
    var = {"g1": 1, "g2": 2}[variant]
    return _elementwise(f"dft_image_cos_sin<{var}>", turns)


def _core_turns(turns, emu=False):
    """Test entry: the device's (cos, sin) of 2 pi ``turns`` (|turns| <= 1/8)
    by the core of path 1, its products by dmul_emu when ``emu``."""
    return _elementwise(f"dft_image_core<{'true' if emu else 'false'}>", turns)


def _elementwise(name, turns):
    device = _device()
    cp = device.cp
    t = np.ascontiguousarray(turns, np.float64).reshape(-1)
    with device.lock, cp.cuda.Device(device.id):
        kernel = device.module("dft_image", (name,), prelude=_PRELUDE)[name]
        d_t = cp.asarray(t if t.size else np.zeros(1))
        out = cp.empty((max(t.size, 1), 2))
        kernel(
            (-(-max(t.size, 1) // _THREADS_AUX),),
            (_THREADS_AUX,),
            (d_t, np.int64(t.size), out),
        )
        host = out.get()[: t.size]
    return host[:, 0].reshape(np.shape(turns)), host[:, 1].reshape(np.shape(turns))


def _paths(entry, *args, **kwargs):
    """Test entry: the device's path (0, 1, 2) of every (kept sample,
    reference tile) of a call the fast imager takes, as (n_samples, n_tiles)
    uint8; writes nothing."""
    fast = _fast()
    packed = fast._pack(entry, *args, write_normalization=False, **kwargs)
    call = _named(entry, args, kwargs)
    tile_max = _geometry(call["l"], call["m"])[2].reshape(-1)
    w = np.asarray(packed[3], np.float64)
    smp = np.zeros((w.size, 3))
    smp[:, 2] = w
    device = _device()
    cp = device.cp
    with device.lock, cp.cuda.Device(device.id):
        kernel = device.module("dft_image", ("dft_image_paths",), prelude=_PRELUDE)
        out = cp.empty((max(w.size, 1), tile_max.size), np.uint8)
        n = w.size * tile_max.size
        kernel["dft_image_paths"](
            (-(-max(n, 1) // _THREADS_AUX),),
            (_THREADS_AUX,),
            (
                cp.asarray(smp),
                np.int64(w.size),
                cp.asarray(tile_max),
                np.int32(tile_max.size),
                out,
            ),
        )
        return out.get()[: w.size]


#: The band pixels of the calls whose kernels :func:`prewarm_call` compiles
#: without running one: the memo's 160 x 160 cell (one band).
_PREWARM_PIXELS = 160 * 160


def _prewarm_run(fast, entry, options, values):
    """Run one prewarm call (``values`` by name) as :func:`_call` runs it, but
    never on the CPU: None when the GPU ran it, else why it would not have
    (nothing written then)."""
    path, info = fast.decide(entry, engine=_IR, **values)
    if path == fast.DECLINED:
        return f"declined: {info.get('reason')}"
    call = _named(entry, (), values)
    reason = _route(fast, call, info, options)
    if reason is None:
        device = _runtime.require_device()
        with _runtime.claim(device, KERNEL) as held:
            if not held:
                return _runtime.DEVICE_BUSY
            reason = _gpu(device, fast, call, info, options, (), values)
    return reason


def prewarm_call(limit=None):
    """Compile and run the GPU path once (``gpu/prewarm.py``'s ``dft_image``
    branch): a 64 x 64, two-plane, true-w call of each entry, for every image
    dtype, on the GPU (no floor, the default share) within ``limit`` (the
    prewarm's ``gpu_memory_limit`` as ``_runtime.Device.available`` takes it:
    None, ``("bytes", n)`` or ``("fraction", f)``); then compile, without
    running them, the kernels that "auto" chooses (:func:`_auto_variant`) for
    a call of the memo's size (``_PREWARM_PIXELS``) of each image kind
    (complex, real, the uv sampling) and dominant path (w = 0, small-angle,
    full phase), which the 64 x 64 calls (G1 below two warps a
    multiprocessor) do not ask for. Needs the fast imager. ``RuntimeError``
    when a call does not run on the GPU (it does not fit within ``limit``, or
    another call holds the device)."""
    fast = _fast()
    _check_mode(fast)
    options = _DEFAULT._replace(min_size=0, limit=limit)
    rng = np.random.default_rng(0)
    n, rows = 64, 64
    l = (np.arange(n) - n // 2) * -1.0e-3
    m = (np.arange(n) - n // 2) * 1.0e-3
    uvw = rng.uniform(-2000.0, 2000.0, (2, rows, 3))
    uvw[..., 2] *= 0.1
    vis = rng.standard_normal((2, rows, 1, 4)) + 1j * rng.standard_normal(
        (2, rows, 1, 4)
    )
    weight = rng.uniform(0.5, 1.5, (2, rows, 1, 4))
    maps = dict(
        frequency_coord=np.array([1.0e9]),
        frequency_map=np.zeros(1, np.int64),
        time_map=np.arange(2, dtype=np.int64),
        pol_map=np.arange(4, dtype=np.int64),
    )
    for entry, dtypes in (
        ("dft_image", (np.complex64, np.complex128, np.float32, np.float64)),
        ("dft_image_uv_sampling", (np.float32, np.float64)),
    ):
        for dtype in dtypes:
            values = dict(
                image=np.zeros((2, 1, 4, n, n), dtype),
                normalization=np.zeros((2, 1, 4)),
                vis_data=vis,
                uvw=uvw,
                weight=weight,
                l=l,
                m=m,
                **maps,
            )
            if entry != "dft_image":
                del values["vis_data"]
            reason = _prewarm_run(fast, entry, options, values)
            if reason is not None:
                raise RuntimeError(
                    f"dft_image=gpu: the prewarm's {entry} call "
                    f"({np.dtype(dtype).name}) did not run on the GPU ({reason})"
                )
    device = _runtime.require_device()
    with device.lock, device.cp.cuda.Device(device.id):
        for cplx, ncomp in ((True, 2), (False, 2), (False, 1)):
            for code in (0, 1, 2):
                var, emu = _auto_variant(device, ncomp == 1, code, _PREWARM_PIXELS)
                device.module(
                    "dft_image", _names(cplx, ncomp, var, emu), prelude=_PRELUDE
                )
