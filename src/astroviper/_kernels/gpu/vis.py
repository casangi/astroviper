"""
Visibilities of point sources on the GPU, selected by ``kernels="vis=gpu"``.

``calculate_visibilities`` takes the arguments of the reference
(``processing_functions/visibility_prediction/visibility_kernel_cpp``) and adds to
``visibility`` the same direct sum over the sources: a beam, a pointing and angles
of their own for each antenna, any selection of Mueller elements, and the effects of a
measurement (the velocity of the array, the mean over a channel or the smoothing of
channels, and the mean over an integration).
The sum is calculated by ``cuda/vis.cu``.

Precision. The GPU takes the calls with a complex64 ``visibility``, which the
reference refuses. Out to 10 degrees from the phase centre the visibilities of a source
of 1 Jy have an error of at most 1e-6 Jy, and of 2e-7 Jy rms over the times and
baselines (measured: 5e-7 and 1.2e-7, for smoothed channels 9e-7 and 1.2e-7). This is for
a phase that turns by at most 4 over the width of a channel and over an integration. How
far it turns there is calculated in single precision, so more turns give larger errors:
10 of them up to 9e-7 Jy in the mean over a channel and 2e-6 Jy in a smoothed one, and 42
(a source at 10 degrees, baselines of 36 km and channels of 2 MHz) up to 4e-6 and 6e-6 Jy.

The errors of many sources add up like independent ones, so they grow like the square root
of the number of sources. At most they are 1e-6 of the sum of the absolute fluxes, as for
one source (measured: 4.9e-7, for equal sources at one place, whose errors are the same).
The bits do not depend on the device memory that a call may use. For the symmetric beam
models a NaN in a parallactic angle does not reach the same visibilities as in the
reference.

As for ``vis=fast``, ``direction_offset`` can also be the phase centres,
``[n_time | 1, 2]`` in rad, and with an ``array_velocity`` it must be. Then the offsets of
the sources are made on the device.

How it works:

* The Jones matrices and the phases are calculated for antennas; what remains for a
  baseline are products and sums. As in ``vis=fast``, the uvw of the antennas come from
  those of the baselines, and at a time at which these are not differences between
  antennas each baseline has its own phases.
* The functions J_(n+1)(k) / k of the aperture and Airy models come from the table of
  ``vis=fast``, which stays on the device between the calls (0.3 MB). For an Airy disk
  the arguments beyond it, at high frequencies and without a cut, have a series.
* The kernel ``changes`` finds from the mean antennas how the beams change within a channel
  and an integration. It moves the offsets of the sources, so that the phases are for the
  mean place in both, and has what the changes add to the Jones matrices of the antennas and
  to the visibilities. Each baseline then has two factors, for how much weaker the two
  means make a fringe.
* The times, the channels and the sources come in tiles. The fields of the antennas
  and the sums of a tile take at most ``TILE_BYTES``, and less where the device memory
  that is free, or that ``gpu_memory_limit`` allows, is too small for that.

A call takes one of three paths, which its trace line has as ``path``:

``"gpu"``
    The GPU ran it. The line also has ``init_s``, the seconds for the first use of
    CUDA and for compiling or loading the kernels, ``device_s``, those from the first
    copy to the device to the end, and ``versions`` of the CUDA driver, runtime and
    NVRTC.
``"routed"``
    ``vis=fast`` ran it, for the ``reason``: ``"empty"`` (no source or no visibility),
    ``"complex128"`` (as all calls of the simulator and of the weight matrix),
    ``"floor"`` (fewer sources x times x baselines x channels than ``gpu_min_size``),
    ``"beam model"`` (an aperture model beyond the table, with a radial order above 15 or
    an argument k of 256 or more at a source of the call, or with an odd n - m), or
    ``"does not fit"`` (into the device memory; logged once).
``"declined"``
    The reference ran it, because ``vis=fast`` does not take it either: a call that the
    reference refuses, or a ``visibility`` that shares memory with an input.

``vis=fast`` must be built: without it every call raises ``ImportError``. An error of
the device is not repeated on the CPU: it raises ``RuntimeError``, with a note whether
part of the visibilities are written.

Speed (RTX 3090): 10,000 sources with an aperture model of 66 terms, 351 baselines, 864
times and four correlations with all 16 Mueller elements take 0.14 s, and 8 ms with 36
times. All effects of a measurement take 1.9 times as long. The first call of a process
takes 0.15 s more, or 0.6 s if the kernels must be compiled, and 1.3 s for beams that
change within a channel or an integration.
"""

import functools
import importlib
import itertools
import logging
import time
from types import SimpleNamespace

import numpy as np

from astroviper._kernels._switch import impl, report_path
from astroviper._kernels.gpu import _runtime

__all__ = [
    "DEFAULT_MIN_SIZE",
    "GPU",
    "ROUTED",
    "TILE_BYTES",
    "available",
    "bind",
    "calculate_visibilities",
    "check_environment",
]

#: The paths of a call that ``vis=fast`` takes (see the module docstring).
GPU, ROUTED = "gpu", "routed"
#: The default of ``gpu_min_size``: sources x times x baselines x channels. An RTX 3090 is as
#: fast as ``vis=fast`` with 4 threads at 0.5 to 2 million (351 baselines, 36 to 200 times).
DEFAULT_MIN_SIZE = 2_000_000
#: The most device memory for the fields and the sums of a tile. Twice as much makes a call
#: with 864 times 7 % faster, and one with 36 times no faster.
TILE_BYTES = 2**27

_logger = logging.getLogger("astroviper.kernels")
_ENTRY = "calculate_visibilities"
_PARAMETERS = (
    "visibility",
    "uvw",
    "antenna1",
    "antenna2",
    "frequency",
    "correlation_index",
    "point_source_flux",
    "direction_offset",
    "point_source_ra_dec",
    "pointing_ra_dec",
    "beam_model_map",
    "beam_models",
    "parallactic_angle",
    "elevation",
    "receptor_position_angle",
    "corrected_angle",
    "circular_receptors",
    "mueller_selection",
    "processing_function_threads",
)
# How far the places at which the beams of a channel and of an integration are needed are from
# the middle, in units of the width: kMeanPoint of cuda/vis.cu, or 1 in a smoothed channel.
_MEAN_POINT = 0.5 * 0.6**0.5
_SPEED_OF_LIGHT = 299792458.0
# The scale and the number of radii of the Airy disk of CASA (beam_model.cpp).
_CASA_AIRY_TWIDDLE = (180 * 7.016 * _SPEED_OF_LIGHT) / (np.pi**2 * 1e9 * 1.566 * 24.5)
_CASA_AIRY_N_SAMPLE = 10000

# The sources of a sum on the device, the threads of a block of fields(), and the most of
# sums(): kPart, kFieldThreads and kSumThreads of cuda/vis.cu.
_PART, _FIELD_THREADS, _SUM_THREADS = 256, 64, 512
_THREADS = 256  # of a block of the two short kernels
_MAX_GRID = 65535  # blocks along the second and the third axis of a launch
# Of the powers of t in the table of the radial functions of vis=fast, which are enough in
# single precision.
_TABLE_POWERS = 8

# struct AntennaFrame, struct Model and struct Launch of cuda/vis.cu
_ANTENNA_FRAME = np.dtype(
    [(name, "f8", 3) for name in ("toward", "x", "y", "east", "north")]
    + [("motion", "f8", 2), ("corrected", "f8", 2), ("uvw", "f8", 3), ("weight", "f8")]
    + [("elevation", "i8", 2), ("model", "i8"), ("mean", "i8")]
)
_MODEL = np.dtype([(name, "i8") for name in ("kind", "first", "n_value", "n_order")])
_LAUNCH = np.dtype(
    [(name, "i8") for name in ("n_antenna", "n_baseline", "n_source", "n_channel")]
    + [(name, "i8") for name in ("first_channel", "n_frequency")]
    + [(name, "i8") for name in ("n_frame_time", "n_offset_time", "n_offset_channel")]
    + [(name, "i8") for name in ("n_flux_time", "n_flux_channel")]
    + [("n_interval", "i8"), ("n_order", "i8"), ("intervals_per_unit", "f8")]
    + [("circular", "i8"), ("selection", "i8")]
    + [("n_mean", "i8"), ("channel_width", "f8"), ("hanning_smoothing", "i8")]
)
_KINDS = {"aperture": 0, "analytic": 1, "polynomial": 2}  # of struct Model

_table = None  # the table of the radial functions on the device
_warned = False  # whether a call that does not fit was logged


def calculate_visibilities(*args, **kwargs):
    """``calculate_visibilities`` of the reference, with the same arguments: adds
    the visibilities of the sources to ``visibility``, which may be complex64."""
    _call(None, None, args, kwargs)


def bind(entry, *, gpu_min_size=None, gpu_memory_limit=None):
    """Entry ``entry`` of this module with its options.

    Parameters
    ----------
    entry : str
        ``"calculate_visibilities"``.
    gpu_min_size : int or None
        ``vis=fast`` runs the calls with fewer sources x times x baselines x channels.
        None: ``DEFAULT_MIN_SIZE``.
    gpu_memory_limit : int, str or None
        The most device memory that a call may use, as ``kernels["gpu_memory_limit"]``
        gives it: a number of bytes, or ``"<p>%"`` of the device's memory. None: no
        limit but that of CuPy.

    Returns
    -------
    callable
        The entry, with the reference's arguments.

    Raises
    ------
    TypeError, ValueError
        For another entry (``ValueError``) or an invalid option.
    """
    if entry != _ENTRY:
        raise ValueError(f"{entry!r} is not an entry of {__name__}: {_ENTRY}")
    floor, limit = _runtime.bind_options(gpu_min_size, gpu_memory_limit)
    if floor is None and limit is None:
        return calculate_visibilities

    @functools.wraps(calculate_visibilities)
    def bound(*args, **kwargs):
        _call(floor, limit, args, kwargs)

    return bound


def available():
    """Whether ``vis=fast``, which this module needs, is built. Imports no CuPy."""
    try:
        _fast()
    except ImportError:
        return False
    return True


def check_environment():
    """The checks that touch no device: ``vis=fast`` is built (``ImportError``), and
    CuPy is installed and finds NVRTC and the CUDA headers (``RuntimeError``)."""
    _fast()
    _runtime.check_environment()


def _fast():
    """The extension of ``vis=fast``: it judges the calls, and has the uvw of the
    antennas and the table of the radial functions."""
    try:
        impl("vis", _ENTRY, "fast")
    except ImportError as error:
        raise ImportError(f"vis=gpu needs {error}", name=error.name) from error
    return importlib.import_module("astroviper._kernels.fast.vis._vis_fast_ext")


class _Routed(Exception):
    """``vis=fast`` shall run the call, for the reason in the text. Nothing is written."""


def _call(floor, limit, args, kwargs):
    """One call, with the options of :func:`bind`."""
    fast = _fast()
    try:
        taken = fast.calculate_visibilities(None, *args, **kwargs) != fast.DECLINED
    except TypeError:  # not the arguments of the reference
        taken = False
    if taken:
        call = dict(zip(_PARAMETERS, args, strict=False)) | kwargs
        try:
            _run(call, DEFAULT_MIN_SIZE if floor is None else floor, limit)
            return
        except _Routed as reason:
            report_path("vis", ROUTED, reason=str(reason))
    # A call that vis=fast does not take goes to the reference from there.
    impl("vis", _ENTRY, "fast")(*args, **kwargs)


def _run(call, floor, limit):
    """Runs a call, the reference's arguments by name, on the GPU, or raises ``_Routed``."""
    size = call["point_source_ra_dec"].shape[1] * call["visibility"][..., :1].size
    if size == 0:
        raise _Routed("empty")
    if call["visibility"].dtype == np.complex128:
        raise _Routed("complex128")
    if size < floor:
        raise _Routed("floor")
    prediction = _Prediction(call)

    start = time.perf_counter()
    device = _runtime.require_device()
    stats = {"init_s": time.perf_counter() - start, "versions": device.versions}
    out_of_memory = device.cp.cuda.memory.OutOfMemoryError
    with device.lock, device.cp.cuda.Device(device.id), device.stream:
        try:
            prediction.run(device, limit, stats)
        except BaseException as error:
            _runtime.clear_frames(error)  # a kept exception must not keep the buffers
            if isinstance(error, _Routed):
                raise
            if isinstance(error, out_of_memory) and not prediction.writes:
                raise _does_not_fit(str(error)) from None
            failed = error
            if isinstance(error, (out_of_memory, *device.errors)):
                failed = RuntimeError(f"vis=gpu: CUDA error: {error}")
            written = (
                "part of the visibilities may be" if prediction.writes else "nothing is"
            )
            failed.add_note(f"vis=gpu: {written} written")
            if failed is error:
                raise
            raise failed from error
        finally:
            device.pool.free_all_blocks()
            report_path("vis", GPU, **stats)


def _does_not_fit(why):
    """The ``_Routed`` of a call for which the device memory does not suffice."""
    global _warned
    if not _warned:
        _warned = True
        _logger.warning("vis=gpu: %s; vis=fast runs such calls (logged once)", why)
    return _Routed("does not fit")


# ------------------------------------------------------------------- the arrays of a call
def _first_sums(correlation_index, mueller_selection):
    """Which sums F_pj = sum over i of E_pi S_ij a call needs.

    Returns their codes for ``selection`` of ``struct Launch`` (see ``fields()`` in
    ``cuda/vis.cu``), and for each correlation (p, q) its place among the sums over the
    sources, which are those with q = 0 and 1 of each F.
    """
    selected = np.zeros(16, bool)
    selected[mueller_selection] = True
    codes, places = [], []
    for correlation in correlation_index.tolist():
        p, q = divmod(correlation, 2)
        elements = selected[4 * correlation : 4 * correlation + 4]  # by 2 i + j
        code = p + sum(2 << i for i in range(4) if elements[i])
        if code not in codes:
            codes.append(code)
        places.append(2 * codes.index(code) + q)
    return codes, places


def _antenna_uvw(call):
    """The uvw ``[n_time, n_antenna, 3]`` of the antennas, zero at the times at which
    those of the baselines are not their differences, and for these times the uvw
    ``[n_time, n_baseline, 3]`` of the baselines (None if there is no such time)."""
    fast = _fast()
    of_antennas, difference = fast.antenna_uvw(
        call["uvw"], call["antenna1"], call["antenna2"], call["beam_model_map"].size
    )
    turns = difference * np.abs(call["frequency"]).max() / _SPEED_OF_LIGHT
    differ = ~(turns <= fast.UVW_TOLERANCE)  # true for a NaN
    of_antennas[differ] = 0.0
    if not differ.any():
        return of_antennas, None
    return of_antennas, np.where(differ[:, None, None], call["uvw"], 0.0)


def _sky_frames(ra_dec, velocity=None):
    """The unit vectors ``[..., 3]`` to directions ``[..., 2]`` and to the east and the north
    there, as an array with the velocity ``[..., 3]`` sees them."""
    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        sky_frames,
    )

    return np.moveaxis(sky_frames(ra_dec, velocity), -2, 0)


def _antenna_frames(call, antenna_uvw):
    """The antennas at each time: ``_ANTENNA_FRAME[n_time, n_antenna]``."""

    def turned(angle):
        cosine, sine = np.cos(angle)[..., None], np.sin(angle)[..., None]
        return cosine * east - sine * north, sine * east + cosine * north

    velocity = call.get("array_velocity")
    toward, east, north = _sky_frames(
        call["pointing_ra_dec"], None if velocity is None else velocity[:, None]
    )
    antennas = np.zeros(call["elevation"].shape, _ANTENNA_FRAME)
    antennas["toward"] = toward
    against_x, antennas["y"] = turned(call["parallactic_angle"])
    antennas["x"] = -against_x
    if call.get("pointing_motion") is not None:
        to_east, to_north = np.moveaxis(call["pointing_motion"][:, None], -1, 0)
        angle = call["parallactic_angle"]
        cosine, sine = np.cos(angle), np.sin(angle)
        motion = sine * to_north - cosine * to_east, sine * to_east + cosine * to_north
        antennas["motion"] = np.stack(motion, -1)
    if call.get("frequency_factor") is not None:
        # The response at another frequency is that at a scale of the offsets.
        for name in ("x", "y", "motion"):
            antennas[name] *= call["frequency_factor"][:, None, None]
    antennas["east"], antennas["north"] = turned(call["receptor_position_angle"])
    corrected = call["corrected_angle"]
    antennas["corrected"] = np.stack([np.cos(corrected), np.sin(corrected)], -1)
    antennas["uvw"] = antenna_uvw
    antennas["model"] = call["beam_model_map"]
    if call.get("mean_antenna_map") is not None:
        of_antennas = call["mean_antenna_map"]
        antennas["mean"][:, : of_antennas.size] = of_antennas
    for index, model in enumerate(call["beam_models"]):
        if model["kind"] != "aperture" or model["elevation"].size == 1:
            continue
        # The elevations of the model around that of the antenna, and the weight of the
        # upper one; beyond the last one both are the last one.
        its = np.flatnonzero(call["beam_model_map"] == index)
        of_model, elevation = model["elevation"], call["elevation"][:, its]
        lower = np.sum(of_model[1:] <= elevation[..., None], axis=-1)
        upper = np.minimum(lower + 1, of_model.size - 1)
        weight = (elevation - of_model[lower]) / (of_model[upper] - of_model[lower])
        weight = np.where(upper > lower, np.clip(weight, 0.0, 1.0), 0.0)
        antennas["weight"][:, its] = weight
        antennas["elevation"][:, its] = np.stack([lower, upper], -1)
    return antennas


def _change_of_radii(call):
    """Upper bounds of what the effects of a measurement do to a radius: a factor, for the
    aberration and the frequencies of the beams, and before it an addend, for the motion."""
    factor, addend = 1.0, 0.0
    if call.get("array_velocity") is not None:
        speed = np.linalg.norm(call["array_velocity"], axis=-1).max()
        factor *= np.sqrt((1 + speed) / (1 - speed))
    if call.get("frequency_factor") is not None:
        factor *= np.abs(call["frequency_factor"]).max()
    if call.get("mean_antenna_weight") is not None:
        width = np.abs(call.get("channel_width", 0.0) / call["frequency"]).max()
        factor *= 1 + (1.0 if call.get("hanning_smoothing") else _MEAN_POINT) * width
    if call.get("pointing_motion") is not None:
        way = np.linalg.norm(call["pointing_motion"], axis=-1).max()
        addend = _MEAN_POINT * way
    return factor, addend


def _largest_radius(call):
    """An upper bound of the radii (the sines of angles) at which a call needs the beams: the way
    from a pointing to a source is not longer than that by way of the mean of the pointings.
    Directions that are NaN do not count."""

    def finite(ra_dec):
        return _sky_frames(ra_dec[np.isfinite(ra_dec).all(-1)])[0]

    def farthest(vectors):
        return np.linalg.norm(vectors - mean, axis=-1).max(initial=0.0)

    pointing = finite(call["pointing_ra_dec"])
    mean = pointing.sum(0) / max(len(pointing), 1)
    # Time by time: there can be many sources, and they can move.
    sources = max(farthest(finite(at_time)) for at_time in call["point_source_ra_dec"])
    factor, addend = _change_of_radii(call)
    return factor * (farthest(pointing) + sources + addend)


def _beams(call):
    """The beam models for the device: ``_MODEL[n_model]`` and the tables of all models (see
    ``struct Model``). Raises ``_Routed`` for a model that the device does not take."""
    fast, beam_models, frequency = _fast(), call["beam_models"], call["frequency"]
    largest_radius = functools.cache(functools.partial(_largest_radius, call))
    models, tables, first = np.zeros(len(beam_models), _MODEL), [], 0
    wave_number = 2 * np.pi * frequency / _SPEED_OF_LIGHT
    none = np.zeros((1, frequency.size, 0))
    for index, model in enumerate(beam_models):
        kind, n_order = model["kind"], 0
        cut = model["max_rad_1GHz"] / (frequency / 1e9)
        step = np.zeros_like(cut)
        if kind == "aperture":
            n, m = model["radial_order"], model["azimuthal_frequency"]
            n_order = int(n.max(initial=0)) + 1
            k_x, ratio = wave_number * model["radius"], model["axis_ratio"]
            # The largest argument k: the radius is the sine of an angle, at most 1.
            k_per_radius = np.abs(k_x).max(0) * np.maximum(1.0, np.abs(ratio).max(0))
            factor, addend = _change_of_radii(call)
            k_max = k_per_radius * np.minimum(np.abs(cut), factor * (1.0 + addend))
            if np.any(k_max >= fast.RADIAL_END):  # as for a beam without an end
                k_max = np.minimum(k_max, k_per_radius * largest_radius())
            in_table = n_order <= fast.RADIAL_ORDERS and np.all(k_max < fast.RADIAL_END)
            if not in_table or np.any((n - m) % 2):
                raise _Routed("beam model")
            coefficients = model["coefficients"].view(float)
            of_terms = np.zeros((*k_x.shape, (n_order + 1) ** 2 // 4, 2, 8))
            term, is_sine = (n + 1) ** 2 // 4 + np.abs(m) // 2, (m < 0).astype(int)
            np.add.at(of_terms, (slice(None), slice(None), term, is_sine), coefficients)
            values, more = [k_x, ratio], of_terms.reshape(*k_x.shape, -1)
        elif kind == "analytic":
            dish, blockage = model["dish_diameter"], model["blockage_diameter"]
            a, b = 2.0, 0.0
            k = blocked = np.zeros_like(cut)
            if model["func"] != "none":
                is_casa = model["func"] == "casa_airy"
                if is_casa:
                    step = cut / (_CASA_AIRY_N_SAMPLE - 1)
                k = wave_number * dish / 2 * (_CASA_AIRY_TWIDDLE if is_casa else 1.0)
                if blockage != 0.0:
                    e = np.float64(blockage) / dish
                    a, b = 2 / (1 - e**2), -2 * e**2 / (1 - e**2)
                    # CASA has the inverse of the ratio here.
                    blocked = k / e if is_casa else k * e
            # J_1(k) / k is even.
            values, more = [a, b, np.abs(k), np.abs(blocked)], none
        else:
            if model["n_sample"] > 0:
                step = cut / (model["n_sample"] - 1)
            values, more = [(frequency / 1e9) ** 2], model["coefficients"][None]
        values = [cut * np.abs(cut), step, *values]
        table = np.empty((*more.shape[:2], len(values) + more.shape[2]))
        for i, value in enumerate(values):
            table[..., i] = value
        table[..., len(values) :] = more
        models[index] = _KINDS[kind], first, table.shape[2], n_order
        first += table.size
        tables.append(table.ravel())
    return models, np.concatenate(tables)


# --------------------------------------------------------------------------- the device
def _evict_table():
    """Drops the table of the radial functions; returns whether there was one."""
    global _table
    held, _table = _table is not None, None
    return held


_runtime.register_cache("vis", _evict_table)


def _radial_table(cp):
    """The table of the radial functions, ``[n_interval, n_order, 8]`` (see ``struct
    Radial`` in ``cuda/vis.cu``), which stays on the device. Under the device lock."""
    global _table
    if _table is None:
        table = _fast().radial_table()[:, :_TABLE_POWERS].transpose(0, 2, 1)
        _table = cp.asarray(np.ascontiguousarray(table, np.float32))
    return _table


def _chunks(n, size):
    return [slice(begin, min(begin + size, n)) for begin in range(0, n, size)]


class _Prediction:
    """A call: its arrays for the device, and its run there."""

    def __init__(self, call):
        self.call = call
        self.writes = False  # whether the visibilities may have changed
        self.n_time, self.n_baseline, self.n_frequency = call["visibility"].shape[:3]
        weights = call.get("mean_antenna_weight")
        self.n_mean = 0 if weights is None else weights.size  # the last antennas
        self.n_antenna = call["beam_model_map"].size - self.n_mean
        self.n_source = call["point_source_ra_dec"].shape[1]
        self.codes, self.places = _first_sums(
            call["correlation_index"], call["mueller_selection"]
        )
        self.selection = sum(code << 5 * i for i, code in enumerate(self.codes))
        # The bytes of fields() for a time, a channel and a source, with those of changes().
        self.field_bytes = 16 * (len(self.codes) + 2) * self.n_antenna
        if self.n_mean:
            self.field_bytes += 8 * self.n_antenna + 32 * self.n_mean + 24
            self.field_bytes += 16 * len(self.codes) * self.n_mean**2
        with np.errstate(all="ignore"):  # a NaN or infinity goes on to the visibilities
            models, tables = _beams(call)
            antenna_uvw, uvw = _antenna_uvw(call)
            antennas = _antenna_frames(call, antenna_uvw)
        self.n_order = int(models["n_order"].max())

        def of_antennas(part):
            return np.ascontiguousarray(antennas[:, part]).view(np.uint8)

        # What the device has for the whole call, a struct as a row of bytes.
        self.arrays = {
            "antennas": of_antennas(slice(self.n_antenna)),
            "models": models.view(np.uint8),
            "tables": tables,
            "scale": call["frequency"] / _SPEED_OF_LIGHT,
            "antenna1": call["antenna1"].astype(np.int32),
            "antenna2": call["antenna2"].astype(np.int32),
        }
        if uvw is not None:
            self.arrays["uvw"] = uvw
        for name in ("array_velocity", "uvw_rotation", "mean_antenna_weight"):
            if call.get(name) is not None:
                self.arrays[name] = call[name]
        if self.n_mean:
            self.arrays["means"] = of_antennas(slice(self.n_antenna, None))
        # Whether the visibilities are means over a channel or an integration.
        self.are_means = (
            bool(self.n_mean)
            or call.get("channel_width", 0.0) != 0.0
            or "uvw_rotation" in self.arrays
        )

    def _tile(self, nbytes):
        """The times, channels and sources of a tile with fields and sums of about
        ``nbytes``: at least one time, one channel and one part of the sources."""
        fields = self.field_bytes * min(_PART, self.n_source)
        sums = 32 * len(self.codes) * self.n_baseline  # of a part, or in total
        n_pair = min(max(nbytes // (fields + 2 * sums), 1), _MAX_GRID)
        n_frequency = min(self.n_frequency, n_pair)
        n_time = min(self.n_time, n_pair // n_frequency)
        n_part = (nbytes // (n_time * n_frequency) - sums) // (fields + sums)
        return n_time, n_frequency, min(max(n_part, 1) * _PART, self.n_source)

    def _bytes(self, n_time, n_frequency, n_source):
        """The device memory of the call with such tiles, at most."""
        ra_dec, offset, flux = (
            self.call[name].shape
            for name in ("point_source_ra_dec", "direction_offset", "point_source_flux")
        )
        # The sums of the parts, their total, and this once more in single precision, twice.
        n_pair, n_sum = n_time * n_frequency, 2 - (-n_source // _PART)
        moves = (
            "array_velocity" in self.arrays
        )  # then all directions change with the time
        n_direction, n_frame = (
            min(n, n_time) for n in (ra_dec[0], n_time if moves else ra_dec[0])
        )
        n_offset, n_center, n_center_frame = min(offset[0], n_time), 0, 0
        if len(offset) == 2:  # the phase centres
            n_center, n_center_frame = n_offset, n_time if moves else n_offset
            n_offset = max(n_center_frame, n_frame)
        fast = _fast()
        n_interval = int(fast.RADIAL_END * fast.RADIAL_INTERVALS_PER_UNIT)
        return (
            sum(array.nbytes for array in self.arrays.values())
            + 4 * _TABLE_POWERS * fast.RADIAL_ORDERS * n_interval
            + self.field_bytes * n_pair * n_source
            + 32 * len(self.codes) * self.n_baseline * n_pair * n_sum
            + (16 * n_direction + 72 * n_frame) * n_source  # with the frames
            + (24 + 16 * self.are_means) * n_offset * n_source
            + 16 * n_center
            + 72 * n_center_frame
            + 32 * min(flux[1], n_time) * min(flux[2], n_frequency) * n_source
            + 24 * _runtime.POOL_UNIT  # as the pool rounds the arrays up
        )

    def _fit(self, device, limit):
        """The largest tile, from ``TILE_BYTES`` down, with which the call fits into the
        device memory that it may use."""
        smallest = self._tile(1)
        while True:
            free, cap = device.available(limit)
            nbytes, tile = TILE_BYTES, self._tile(TILE_BYTES)
            while (needed := self._bytes(*tile)) > free and tile != smallest:
                nbytes //= 2
                tile = self._tile(nbytes)
            if needed <= free:
                return tile
            if not device.reclaim():
                raise _does_not_fit(
                    f"a call needs at least {needed} bytes of device memory, {free} are "
                    f"available ({_runtime.limit_text(cap)})"
                )

    def run(self, device, limit, stats):
        """Adds the visibilities of the sources to those of the call. Under the device
        lock. ``stats`` receives the times for the trace line."""
        cp, n_code = device.cp, len(self.codes)
        start = time.perf_counter()
        names = ("source_frames", "direction_offsets", f"fields<{n_code}>")
        names += (f"sums<{n_code}, {str(self.are_means).lower()}>", "add_parts")
        names += (f"changes<{n_code}, {self.n_mean}>",) * bool(self.n_mean)
        kernels = device.module("vis", names)
        kernels = [kernels[name] for name in names]
        begin = time.perf_counter()
        stats["init_s"] += begin - start

        n_time, n_frequency, n_source = self._fit(device, limit)
        there = SimpleNamespace(**{k: cp.asarray(a) for k, a in self.arrays.items()})
        there.radial_table = _radial_table(cp)
        n_pair, n_sum = n_time * n_frequency, 2 * n_code
        n_field, n_total = (
            n_pair * n_source * self.n_antenna,
            n_pair * self.n_baseline * n_sum,
        )
        there.first = cp.empty((n_field, n_code, 4), np.float32)
        there.second = cp.empty((n_field, 2, 4), np.float32)
        there.phases = cp.empty((n_field, 2), np.float32) if self.n_mean else None
        there.part_sums = cp.empty((-(-n_source // _PART), n_total), np.complex128)
        there.total = cp.empty(n_total, np.complex128)

        places = slice(None) if self.places == list(range(n_sum)) else self.places
        for channels, times in itertools.product(
            _chunks(self.n_frequency, n_frequency), _chunks(self.n_time, n_time)
        ):
            shape = (times.stop - times.start, channels.stop - channels.start)
            shape += (self.n_baseline, n_sum)
            total = there.total[: int(np.prod(shape))]
            total.fill(0)
            for sources in _chunks(self.n_source, n_source):
                self._add_sources(cp, kernels, there, times, channels, sources, total)
            # In main memory, in one thread, this order of the axes and the rounding would
            # take as long as the sums.
            visibility = total.reshape(shape).transpose(0, 2, 1, 3)
            visibility = visibility.astype(np.complex64, order="C")[..., places].get()
            self.writes = True
            self.call["visibility"][times, :, channels] += visibility
        stats["device_s"] = time.perf_counter() - begin

    def _add_sources(self, cp, kernels, there, times, channels, sources, total):
        """Adds the visibilities of the sources of a tile to its ``total``. ``there`` has
        the arrays on the device for the whole call."""

        def upload(name, dtype, *tile):
            """An argument of the call for the tile, along the axes that are not 1."""
            array = self.call[name]
            axes = zip(tile, array.shape, strict=False)
            array = array[tuple(chunk if n > 1 else slice(None) for chunk, n in axes)]
            return cp.asarray(np.ascontiguousarray(array, dtype))

        def cover(kernel, n, *args):
            """Launches a short kernel over n items."""
            kernel((-(-n // _THREADS),), (_THREADS,), args)

        def of_times(name):
            """The part of an array for the times of the tile, None without the array."""
            return getattr(there, name)[times] if name in self.arrays else None

        def frames_of(ra_dec):
            """The frames ``[n_time | 1, n, 9]`` of directions ``[n_time | 1, n, 2]``, as the
            array sees them."""
            velocity, n_row = of_times("array_velocity"), len(ra_dec)
            shape = (n_row if velocity is None else n_time, ra_dec.shape[1])
            frames = cp.empty((*shape, 9))
            cover(
                source_frames, shape[0] * shape[1],
                ra_dec, np.int64(n_row), velocity, *map(np.int64, shape), frames,
            )  # fmt: skip
            return frames

        def launch_with(offset, flux):
            """``struct Launch`` with ``offset[n_time | 1, n_channel | 1, n_source, 3]`` and
            ``flux[n_source, n_time | 1, n_channel | 1, 4]``."""
            return np.array(
                (self.n_antenna, self.n_baseline, n_source, n_channel)
                + (channels.start, self.n_frequency, len(frames), *offset.shape[:2])
                + (*flux.shape[1:3], *there.radial_table.shape[:2])
                + (_fast().RADIAL_INTERVALS_PER_UNIT,)
                + (self.call["circular_receptors"], self.selection, self.n_mean)
                + (self.call.get("channel_width", 0.0) / _SPEED_OF_LIGHT,)
                + (self.call.get("hanning_smoothing", False),),
                _LAUNCH,
            )

        source_frames, direction_offsets, fields, sums, add_parts, *changes = kernels
        n_time, n_channel = times.stop - times.start, channels.stop - channels.start
        ra_dec = upload("point_source_ra_dec", np.float64, times, sources)
        frames = frames_of(ra_dec)
        flux = upload("point_source_flux", np.complex64, sources, times, channels)
        n_source = ra_dec.shape[1]
        if self.call["direction_offset"].ndim == 3:
            offset = upload("direction_offset", np.float64, times, sources)
        else:
            centers = frames_of(upload("direction_offset", np.float64, times)[:, None])
            shape = (max(len(centers), len(frames)), n_source)
            offset = cp.empty((*shape, 3))
            sizes = [np.int64(n) for n in (len(frames), len(centers), *shape)]
            cover(
                direction_offsets, shape[0] * n_source,
                frames, sizes[0], centers, *sizes[1:], offset,
            )  # fmt: skip
        n_part, n_pair = -(-n_source // _PART), n_time * n_channel
        of_beams = (there.models, there.tables, there.radial_table, there.scale, frames)
        shared_mem = 64 * ((self.n_order + 1) ** 2 // 4)  # the coefficients of a beam
        directions = None
        if self.are_means:
            directions = cp.zeros((*offset.shape[:2], 4), np.float32)
            directions[..., :3] = offset
        n_direction_time, offset = np.int64(len(offset)), offset[:, None]
        rotation = of_times("uvw_rotation")
        mean_change = of_all = None
        if self.n_mean:
            pairs, n_code = (n_time, n_channel, n_source), len(self.codes)
            mean_change = cp.empty((*pairs, self.n_mean, 2, 4), np.float32)
            of_all = cp.empty((*pairs, self.n_mean**2, n_code, 4), np.float32)
            changed_offset = cp.empty((*pairs, 3))
            changes[0](
                (n_part, n_pair),
                (_PART,),
                (there.means[times], there.mean_antenna_weight, *of_beams, rotation)
                + (offset, flux, launch_with(offset, flux))
                + (mean_change, of_all, changed_offset),
                shared_mem=shared_mem,
            )
            offset = changed_offset
        launch = launch_with(offset, flux)
        fields(
            (n_part, self.n_antenna, n_pair),
            (_FIELD_THREADS,),
            (there.antennas[times], *of_beams, offset, flux, mean_change)
            + (launch, there.first, there.second, there.phases),
            shared_mem=shared_mem,
        )
        threads = min(-(-self.n_baseline // 32) * 32, _SUM_THREADS)
        sums(
            (-(-self.n_baseline // threads), n_pair, n_part),
            (threads,),
            (there.first, there.second, there.antenna1, there.antenna2)
            + (of_times("uvw"), there.scale, offset, there.antennas[times])
            + (directions, n_direction_time, rotation, of_all, there.phases)
            + (launch, there.part_sums),
        )
        n = 2 * total.size
        cover(add_parts, n, there.part_sums, np.int64(n_part), np.int64(n), total)


# -------------------------------------------------------------------------- the prewarm
def _prewarm(limit=None):
    """Compiles the kernels and runs them on a small call, with all Mueller elements and
    with those of the diagonal, with offsets of the sources and with a phase centre, and
    without and with the means over the channels, for one mean antenna; ``RuntimeError`` if
    the GPU does not run it."""
    n_time, n_antenna, n_source = 2, 4, 300
    antenna1, antenna2 = np.triu_indices(n_antenna - 1, 1)
    angles = np.zeros((n_time, n_antenna))
    beam = {"kind": "analytic", "func": "airy", "max_rad_1GHz": 0.8 * np.pi / 180}
    beam |= {"dish_diameter": 25.0, "blockage_diameter": 0.0}
    # The last antenna has no baselines, or is the mean one.
    means = {"channel_width": 1e6, "mean_antenna_weight": np.ones(1)}
    means["mean_antenna_map"] = np.zeros(n_antenna - 1, int)
    for (mueller_selection, direction_offset), effects in itertools.product(
        (
            (np.arange(16), np.zeros((1, n_source, 3))),
            (np.array([0, 5, 10, 15]), np.zeros((1, 2))),
        ),
        ({}, means),
    ):
        call = {
            "visibility": np.zeros((n_time, antenna1.size, 1, 4), np.complex64),
            "uvw": np.zeros((n_time, antenna1.size, 3)),
            "antenna1": antenna1,
            "antenna2": antenna2,
            "frequency": np.array([3e9]),
            "correlation_index": np.arange(4),
            "point_source_flux": np.ones((n_source, 1, 1, 4), complex),
            "direction_offset": direction_offset,
            "point_source_ra_dec": np.zeros((1, n_source, 2)),
            "pointing_ra_dec": np.zeros((1, 1, 2)),
            "beam_model_map": np.zeros(n_antenna, int),
            "beam_models": [beam],
            "parallactic_angle": angles,
            "elevation": angles,
            "receptor_position_angle": angles,
            "corrected_angle": angles,
            "circular_receptors": True,
            "mueller_selection": mueller_selection,
            **effects,
        }
        try:
            _run(call, 0, limit)
        except _Routed as reason:
            message = f"vis=gpu: the GPU did not run the prewarm's call ({reason})"
            raise RuntimeError(message) from None
