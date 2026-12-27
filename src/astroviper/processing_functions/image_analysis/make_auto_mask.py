"""Automatic CLEAN masks from the residual image (CASA ``auto-multithresh``).

The algorithm of Kepley et al. 2020, PASP 132, 024505, as ``tclean`` runs it
before every model update.
"""

import math

import numpy as np
import scipy.ndimage
import toolviper.utils.logger as logger

from astroviper.processing_functions import fft
from astroviper.processing_functions.image_analysis.make_mask import (
    primary_beam_support,
)
from astroviper.processing_functions.image_analysis.statistics.chauvenet import (
    chauvenet_sample,
)
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)
from astroviper.utils.param_docs import shares_param_docs

AUTO_MASK_DEFAULTS = {
    "sidelobe_threshold": 3.0,
    "noise_threshold": 5.0,
    "low_noise_threshold": 1.5,
    "negative_threshold": 0.0,
    "smooth_factor": 1.0,
    "min_beam_fraction": 0.3,
    "cut_threshold": 0.01,
    "grow_iterations": 75,
    "grow_prune": True,
    "min_percent_change": -1.0,
    "fast_noise": True,
}
# Defaults with beam models: the level of the mask follows from the sidelobes of the image,
# and Q, U and V have sources of both signs.
WIDE_FIELD_AUTO_MASK = {"sidelobe_threshold": None, "negative_threshold": None}
# In place of a ``sidelobe_threshold`` of None: the default of ``psf_sidelobe_factor``. A
# model update looks for new sources down to this times the largest sidelobe times the peak, or
# less deep. A higher level of the mask would hide sources from it.
SIDELOBE_THRESHOLD = 2.0
# Without pruning a pixel must be above the level, too.
_SMALLEST_BEAM_FRACTION = 0.1

MAD_TO_SIGMA = 1.4826
# Half width of the smoothing kernel in units of its major axis FWHM.
KERNEL_HALF_WIDTH = 3.0
# Rows or columns that the smoothing transforms at a time.
LINES_AT_ONCE = 32
# glibc's malloc can keep the memory of freed arrays, but not of those from this size on.
SMALLEST_RETURNED_ARRAY = 32 << 20
# The threads and plans of the transforms, and other small things.
FIXED_BYTES = 1_000_000


def complete_auto_mask_params(auto_mask_params, wide_field=False):
    """The parameters of an automatic mask with the defaults of those that are left out.

    Parameters
    ----------
    auto_mask_params : dict
        As the imagers take them.
    wide_field : bool, optional
        The run has beam models: the defaults of :data:`WIDE_FIELD_AUTO_MASK` come before
        those of :data:`AUTO_MASK_DEFAULTS`.

    Returns
    -------
    dict
        A new one, with each key of :data:`AUTO_MASK_DEFAULTS`.
    """
    of_wide_field = WIDE_FIELD_AUTO_MASK if wide_field else {}
    return {**AUTO_MASK_DEFAULTS, **of_wide_field, **auto_mask_params}


def auto_mask_bytes(
    residual_shape,
    dtype,
    auto_mask_params=None,
    *,
    beam_major_pixels=10.0,
    fft_backend="scipy",
):
    """Largest memory that :func:`make_auto_mask` takes above its image.

    The number is an upper limit for the resident memory of the process: 1.1 to 1.6 times
    the measured peak of the first masks of an image, 1.1 to 1.2 times for planes of
    about 2000 x 2000 pixels, except with pyFFTW and features of both signs. The planes
    get their masks one after the other, so one plane decides it, except for the masks
    themselves: a byte for each pixel of the image.

    Parameters
    ----------
    residual_shape : sequence of int
        ``(time, frequency, polarization, l, m)``.
    dtype : numpy.dtype or type
        Type of the residual.
    auto_mask_params : dict, optional
        As :func:`make_auto_mask` takes them. ``fast_noise`` and ``smooth_factor`` have an
        effect here, with ``"pyfftw"`` also ``negative_threshold``.
    beam_major_pixels : float, optional
        Major axis (FWHM) of the clean beam in pixels, on which the padding of the
        smoothing depends.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library of the smoothing.

    Returns
    -------
    int
        Bytes.
    """
    params = complete_auto_mask_params(auto_mask_params or {})
    plane = tuple(residual_shape[-2:])
    pixels = math.prod(plane)
    masks = 5 * pixels + math.prod(residual_shape)  # up to five of the plane at a time
    # The noise takes a copy of the pixels, or two to leave out the outliers.
    sample = np.dtype(dtype).itemsize * pixels
    noise = sample if params["fast_noise"] else 2 * sample
    # The smoothing has its spectrum and three blocks of the columns. The plans of pyFFTW
    # keep the blocks of all transforms for a moment, up to 12 more for a smoothing.
    # Features of both signs are smoothed one after the other. malloc can still have arrays
    # that are free since the steps before: the labels of the regions, and one from the
    # search for outliers.
    kernel_size = _kernel_size(params["smooth_factor"] * beam_major_pixels)
    rows, columns = _padded_shape(plane, kernel_size)
    n_blocks = 3
    if fft_backend == "pyfftw":
        n_blocks += 12 * (1 if params["negative_threshold"] == 0 else 2)
    smoothing = 16 * rows * (columns // 2 + 1 + n_blocks * LINES_AT_ONCE)
    freed = (4 * pixels, noise - sample)
    smoothing += sum(size for size in freed if size < SMALLEST_RETURNED_ARRAY)
    return FIXED_BYTES + masks + max(noise, smoothing)


def _sidelobe_fraction(sidelobe, params):
    """The sidelobe level of a plane as a fraction of its peak.

    With a ``sidelobe_threshold`` of None the strongest unresolved source always passes
    pruning (:func:`_warn_when_unresolved_sources_are_pruned`): at least twice the area that
    pruning asks for is above the level.
    """
    if params["sidelobe_threshold"] is not None:
        return params["sidelobe_threshold"] * sidelobe
    beam_fraction = max(params["min_beam_fraction"], _SMALLEST_BEAM_FRACTION)
    return min(SIDELOBE_THRESHOLD * sidelobe, math.exp(-2.0 * beam_fraction))


def _warn_when_unresolved_sources_are_pruned(sidelobe, params):
    """Warn when a ``sidelobe_threshold`` alone prunes every unresolved source.

    A Gaussian holds ln(1 / f) beam areas above the fraction f of its peak, so
    an unresolved source passes pruning only for f below
    exp(-``min_beam_fraction``), whatever its signal to noise. Left out of the
    mask it stays the peak, and the sidelobe level stays above everything else.

    Parameters
    ----------
    sidelobe : numpy.ndarray
        Largest PSF sidelobe of every plane.
    params : dict
        Complete ``auto_mask_params``.
    """
    if params["sidelobe_threshold"] is None:
        return
    limit = math.exp(-params["min_beam_fraction"])
    fraction = params["sidelobe_threshold"] * sidelobe
    n_planes = np.count_nonzero(fraction > limit)
    if params["min_beam_fraction"] > 0 and n_planes:
        logger.warning(
            f"auto_mask_params: sidelobe_threshold times the largest PSF sidelobe "
            f"is up to {np.nanmax(fraction):.2f} in {n_planes} of {fraction.size} "
            f"planes, above exp(-min_beam_fraction) = {limit:.2f}. Pruning then "
            "removes every unresolved source, whatever its signal to noise. Lower "
            f"sidelobe_threshold below {limit / np.nanmax(sidelobe):.2f} or "
            f"min_beam_fraction below {-math.log(np.nanmax(fraction)):.2f}."
        )


def _bounding_box(mask, margin=0):
    """Slices around the pixels of ``mask``, ``margin`` wider, inside the plane."""
    box = []
    for axis, size in enumerate(mask.shape):
        pixels = np.flatnonzero(mask.any(axis=1 - axis))
        box.append(
            slice(max(pixels[0] - margin, 0), min(pixels[-1] + margin + 1, size))
        )
    return tuple(box)


def _location_and_noise(plane, support, previous_mask, fast_noise):
    """Median and MAD based noise of a residual plane.

    ``fast_noise`` takes every pixel of ``support``; otherwise those outside
    ``previous_mask`` or, when no such pixels or no mask exist, those Chauvenet's
    criterion leaves.
    """
    if fast_noise:
        sample = plane[support]
    else:
        outside = support & ~previous_mask
        if previous_mask.any() and outside.any():
            sample = plane[outside]
        else:
            sample = chauvenet_sample(plane[support])
    location = float(np.median(sample, overwrite_input=True))
    sample -= location
    np.abs(sample, out=sample)
    noise = MAD_TO_SIGMA * float(np.median(sample, overwrite_input=True))
    return location, noise


def _peak_of_the_sidelobes(plane, support, params, stokes):
    """The peak from which the sidelobe level of a plane follows.

    With a ``sidelobe_threshold`` of None it is the largest value of the signs that the mask
    takes. The mask of Stokes I takes only positive ones, and there a negative peak is no
    source. It is, for example, the bowl around extended emission that no baseline measures
    completely: a level from it would keep the rest of this emission out of the mask, and so
    the bowl would stay.
    """
    peak = float(plane.max(where=support, initial=-np.inf))
    takes_negative = params["negative_threshold"] or (
        params["negative_threshold"] is None and stokes in ("Q", "U", "V")
    )
    if takes_negative or params["sidelobe_threshold"] is not None:
        peak = max(peak, -float(plane.min(where=support, initial=np.inf)))
    return peak


def _plane_levels(peak, sidelobe, noise, params, stokes):
    """How far from the median of a plane the mask starts and grows, and how far below it
    a negative feature starts.

    Returns
    -------
    tuple
        The levels of the mask, of its growth and of the negative features, as floats, and
        a bool: the noise sets the level of the mask. The level of the negative features is
        ``None`` in a plane whose mask treats them as the positive ones, and inf if it takes
        none.
    """
    sidelobe_level = _sidelobe_fraction(sidelobe, params) * peak
    noise_level = params["noise_threshold"] * noise
    negative_threshold = params["negative_threshold"]
    if negative_threshold is None and stokes in ("Q", "U", "V"):
        negative_level = None
    elif negative_threshold:
        negative_level = max(sidelobe_level, negative_threshold * noise)
    else:
        negative_level = math.inf
    return (
        max(sidelobe_level, noise_level),
        max(sidelobe_level, params["low_noise_threshold"] * noise),
        negative_level,
        noise_level > sidelobe_level,
    )


def prune(mask, min_pixels):
    """``mask`` without its 4-connected regions of fewer than ``min_pixels``.

    Parameters
    ----------
    mask : numpy.ndarray
        2-D bool.
    min_pixels : float
        Regions of fewer pixels are removed.

    Returns
    -------
    numpy.ndarray
        Bool, shaped as ``mask``; ``mask`` itself, not a copy, when no pixel is
        set.
    """
    if not mask.any():
        return mask
    box = _bounding_box(mask)
    labels, n_regions = scipy.ndimage.label(mask[box])
    n_pixels = np.zeros(n_regions + 1, int)
    for some in _blocks(labels.shape[0]):  # numpy counts in a copy of the labels
        n_pixels += np.bincount(labels[some].ravel(), minlength=n_regions + 1)
    keep = n_pixels >= min_pixels
    keep[0] = False
    pruned = np.zeros_like(mask)
    pruned[box] = keep[labels]
    return pruned


def _convolve(box, kernel, fft_backend="scipy"):
    """Convolution of a bool ``box`` with ``kernel``, padded to the FFT size.

    One half spectrum holds all steps, so that this needs little more than the memory of
    the result: the transforms of the rows of the box, then the columns of its product
    with the transform of the kernel, and then the rows of the convolution.
    """
    rows, columns = _padded_shape(box.shape, kernel.shape[0])
    spectrum = np.zeros((rows, columns // 2 + 1), dtype=np.complex128)
    for some in _blocks(box.shape[0]):
        spectrum[some] = fft.rfft(
            box[some].astype(np.float64), columns, fft_backend=fft_backend
        )
    kernel_rows = fft.rfft(kernel, columns, fft_backend=fft_backend)
    for some in _blocks(spectrum.shape[1]):
        product = fft.fft(spectrum[:, some], axis=0, fft_backend=fft_backend)
        product *= fft.fft(kernel_rows[:, some], rows, axis=0, fft_backend=fft_backend)
        spectrum[:, some] = fft.ifft(
            product, axis=0, norm="forward", fft_backend=fft_backend
        )
    convolution = spectrum.view(np.float64)[:, :columns]
    for some in _blocks(rows):
        convolution[some] = fft.irfft(
            spectrum[some], columns, norm="forward", fft_backend=fft_backend
        )
        convolution[some] *= 1.0 / (rows * columns)
    return convolution


def _padded_shape(shape, kernel_size):
    """Rows and columns of the transforms that convolve a plane without wrapping."""
    return [fft.next_fast_len(size + kernel_size - 1, real=True) for size in shape]


def _kernel_size(major_pixels):
    """Rows and columns of a smoothing kernel with this major axis (FWHM)."""
    return 2 * math.ceil(KERNEL_HALF_WIDTH * major_pixels) + 1


def _blocks(n_lines):
    """Slices of up to ``LINES_AT_ONCE`` of ``n_lines`` rows or columns."""
    return [
        slice(start, min(start + LINES_AT_ONCE, n_lines))
        for start in range(0, n_lines, LINES_AT_ONCE)
    ]


def _smooth_and_cut(mask, kernel, cut_threshold, fft_backend="scipy"):
    """``mask`` smoothed with ``kernel`` and cut at a fraction of its peak."""
    if not mask.any():
        return mask
    # Beyond the reach of the kernel the smoothed mask is 0, so only the box of
    # the mask is transformed.
    half_width = kernel.shape[0] // 2
    box = _bounding_box(mask)
    reach = _bounding_box(mask, half_width)
    smoothed = _convolve(mask[box], kernel, fft_backend)[
        tuple(
            slice(
                wide.start - narrow.start + half_width,
                wide.stop - narrow.start + half_width,
            )
            for wide, narrow in zip(reach, box, strict=True)
        )
    ]
    cut = np.zeros_like(mask)
    cut[reach] = smoothed > cut_threshold * smoothed.max()
    return cut


def _grow(mask, constraint, iterations):
    """``mask`` inside ``constraint``, dilated through ``constraint``, 4-connected."""
    grown = mask & constraint
    if grown.any():
        # A dilation stays within ``iterations`` pixels of where it starts.
        box = _bounding_box(grown, iterations)
        grown[box] = scipy.ndimage.binary_dilation(
            grown[box], iterations=iterations, mask=constraint[box]
        )
    return grown


def _update_plane_mask(
    plane,
    support,
    previous_mask,
    sidelobe,
    beam,
    delta,
    threshold_reached,
    params,
    stokes,
    fft_backend="scipy",
):
    """The mask of one plane after one residual update.

    Parameters
    ----------
    plane : numpy.ndarray
        ``(l, m)`` residual.
    support : numpy.ndarray
        ``(l, m)`` bool: the finite pixels the mask may hold.
    previous_mask : numpy.ndarray
        ``(l, m)`` bool mask of the preceding residual update.
    sidelobe : float
        Largest PSF sidelobe.
    beam : numpy.ndarray
        ``[major, minor, pa]`` of the clean beam, radians.
    delta : float
        Pixel size, radians.
    threshold_reached : bool
        The preceding ``threshold_per_cycle`` of this plane was the absolute
        ``threshold``; only then does ``min_percent_change`` stop its mask.
    params : dict
        Complete ``auto_mask_params``.
    stokes : str
        Stokes parameter of the plane.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library of the smoothing.

    Returns
    -------
    mask : numpy.ndarray
        ``(l, m)`` bool: ``previous_mask`` with what this update adds.
    stop : bool
        Do not update the mask of this plane again.
    """
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        elliptical_gaussian_kernel,
    )

    major, minor, position_angle = (float(value) for value in beam)
    if (
        not np.isfinite([major, minor, position_angle]).all()
        or min(major, minor) <= 0
        or not support.any()
    ):
        return previous_mask, False

    location, noise = _location_and_noise(
        plane, support, previous_mask, params["fast_noise"]
    )
    mask_level, grow_level, negative_level, noise_sets_level = _plane_levels(
        _peak_of_the_sidelobes(plane, support, params, stokes),
        sidelobe,
        noise,
        params,
        stokes,
    )

    major_pixels = params["smooth_factor"] * major / delta
    kernel_size = _kernel_size(major_pixels)
    kernel = elliptical_gaussian_kernel(
        kernel_size,
        kernel_size,
        major_pixels,
        params["smooth_factor"] * minor / delta,
        position_angle,
        np.float64,
    )
    prune_pixels = (
        params["min_beam_fraction"]
        * math.pi
        * major
        * minor
        / (4.0 * math.log(2.0) * delta**2)
    )

    def features(beyond):
        """What the mask takes on one side of the median. ``beyond(level)`` are the pixels
        on this side that are farther from it than ``level``."""
        found = beyond(mask_level)
        if params["min_beam_fraction"] > 0:
            found = prune(found & support, prune_pixels)
        found = _smooth_and_cut(found, kernel, params["cut_threshold"], fft_backend)
        if params["grow_iterations"] > 0 and previous_mask.any():
            grown = _grow(previous_mask, beyond(grow_level), params["grow_iterations"])
            if params["min_beam_fraction"] > 0 and params["grow_prune"]:
                grown = prune(grown, prune_pixels)
            found |= _smooth_and_cut(
                grown, kernel, params["cut_threshold"], fft_backend
            )
        return found

    mask = features(lambda level: plane > location + level)
    mask |= previous_mask
    if negative_level is None:
        mask |= features(lambda level: plane < location - level)
    elif math.isfinite(negative_level):
        mask |= _smooth_and_cut(
            plane < location - negative_level,
            kernel,
            params["cut_threshold"],
            fft_backend,
        )

    mask &= support
    n_pixels = int(np.count_nonzero(mask))
    n_previous = int(np.count_nonzero(previous_mask))
    change = abs(n_pixels - n_previous)
    fraction = params["min_percent_change"] / 100.0
    stop = noise_sets_level and (
        n_pixels == 0
        or (
            fraction >= 0
            and threshold_reached
            and (change == 0 or change < fraction * n_previous)
        )
    )
    return mask, stop


@shares_param_docs
def make_auto_mask(
    img_xds,
    auto_mask_params,
    primary_beam_limit=0.0,
    planes_stopped=None,
    threshold_reached=None,
    processing_function_threads=1,
    image_data_group_in_name="residual",
    image_data_group_out_name="residual",
    image_data_group_out_modified=None,
    fft_backend="scipy",
    *,
    planes_without_model=None,
    input_checked: bool = False,
):
    """Update the automatic CLEAN mask from the residual of every plane.

    Every plane gets the pixels above the larger of ``sidelobe_threshold`` times
    the largest PSF sidelobe times the peak residual (the sidelobe level) and
    ``noise_threshold`` times the noise, without the regions smaller than
    ``min_beam_fraction`` clean beams, smoothed with ``smooth_factor`` clean
    beams and cut at ``cut_threshold`` of the peak of the smoothed mask. A mask
    of the preceding residual update also grows through the pixels above the
    larger of the sidelobe level and ``low_noise_threshold`` times the noise.
    With a ``sidelobe_threshold`` of ``None`` the sidelobe level is 2 times the
    largest PSF sidelobe times the peak, but low enough that pruning keeps the
    strongest unresolved source: at most exp(-2 ``min_beam_fraction``) of the
    peak. This peak is that of the signs which the mask takes, so a negative bowl
    around extended emission keeps nothing out of the mask of Stokes I. With
    ``negative_threshold`` above 0 the mask takes the negative features too,
    smoothed only. With ``None`` the planes Q, U and V treat them exactly as the
    positive ones. A mask never loses pixels, except in ``planes_without_model``.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image with the ``sky``, ``beam_fit_params_point_spread_function`` and
        ``max_sidelobe_point_spread_function`` roles in the data group and
        optionally ``primary_beam`` and ``mask``, the mask of the preceding
        residual update. The mask is written to it as the ``mask`` of the
        output group.
    auto_mask_params : dict
        Keys of :data:`~astroviper.processing_functions.image_analysis.make_auto_mask.AUTO_MASK_DEFAULTS`; those left out take these defaults.
    primary_beam_limit : float, optional
        The pixels whose primary beam is below it and where the primary beam
        is 0 stay outside the statistics and the mask.
    planes_stopped : numpy.ndarray, optional
        ``(time, frequency, polarization)`` bool, the planes whose masks no
        longer change, as this function returned it after the preceding
        residual update.
    threshold_reached : numpy.ndarray, optional
        ``(time, frequency, polarization)`` bool, the planes whose preceding
        ``threshold_per_cycle`` was the absolute ``threshold``. Only then does
        ``min_percent_change`` stop a mask.
    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels. A distributed application resolves ``0`` (auto) once, before
        its checks, to the CPUs per Dask worker thread of the host with the
        fewest, at least 1 (1 where these are not known, as under MPI), and
        warns when a host's worker threads times the count exceed its CPUs
        (see
        :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).
        Node tasks and processing functions do not resolve ``0``; those that
        check the count refuse it. Given a count below 1, a C++ kernel and the
        PSF fit run one thread, and the Python FFTs pass the count to scipy.fft
        and pyfftw, whose scipy interfaces refuse ``0`` and read a negative
        ``n`` (down to ``-os.cpu_count()``) as ``os.cpu_count() + 1 + n``.
        numpy.fft takes no count: under ``"numpy"`` the Python FFTs run one
        thread.
    image_data_group_in_name : str, optional
        Data group of the residual. Default ``"residual"``.
    image_data_group_out_name : str, optional
        Data group that gets the mask. Default ``"residual"``.
    image_data_group_out_modified : dict, optional
        Role to data-variable name of the output group. Default
        ``{"mask": "MASK"}``.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    planes_without_model : numpy.ndarray, optional
        ``(time, frequency, polarization)`` bool, planes that wait with an empty model
        until a brighter polarization plane is cleaned further. The response of the
        beams to that plane is still in their residual, and the next residual updates
        take it away. So such a plane gets a new mask each time, without that of the
        preceding residual update, and goes on when its mask is empty.
    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    Returns
    -------
    numpy.ndarray
        ``(time, frequency, polarization)`` bool ``planes_stopped``, updated: a
        plane stops when the noise sets its threshold and its mask is empty or,
        with ``min_percent_change`` at or above 0 and ``threshold_reached``,
        did not change or changed by less than that percentage.
    """
    from astroviper.processing_functions.imaging.config_check.predicates import (
        check_auto_mask_params,
        check_primary_beam_limit,
        require_square_pixels,
    )

    if not input_checked:
        check_auto_mask_params(auto_mask_params)
        check_primary_beam_limit(primary_beam_limit)
        fft.check_fft_backend(fft_backend)

    params = complete_auto_mask_params(auto_mask_params)
    if image_data_group_out_modified is None:
        image_data_group_out_modified = {"mask": "MASK"}
    group, image_data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified=image_data_group_out_modified,
        overwrite=True,
    )
    plane_dims = ("time", "frequency", "polarization")
    sky = img_xds[group["sky"]]
    residual = sky.values
    planes_shape = residual.shape[:3]

    primary_beam = None
    primary_beam_name = group.get("primary_beam")
    if primary_beam_name is not None and primary_beam_name in img_xds:
        primary_beam = img_xds[primary_beam_name].values

    mask_name = group.get("mask")
    if mask_name is None or mask_name not in img_xds:
        mask = np.zeros(residual.shape, dtype=bool)
    else:
        previous = img_xds[mask_name].values
        in_place = (
            mask_name == image_data_group_out["mask"] and previous.flags.writeable
        )
        mask = previous.astype(bool, copy=not in_place)

    beam = img_xds[group["beam_fit_params_point_spread_function"]]
    beam = beam.transpose(*plane_dims, ...).values
    sidelobe = img_xds[group["max_sidelobe_point_spread_function"]]
    sidelobe = sidelobe.transpose(*plane_dims).values
    delta = require_square_pixels(
        [img_xds[axis].values[1] - img_xds[axis].values[0] for axis in ("l", "m")]
    )
    stokes = img_xds.polarization.values

    if planes_stopped is None:
        _warn_when_unresolved_sources_are_pruned(sidelobe, params)
        planes_stopped = np.zeros(planes_shape, dtype=bool)
    else:
        planes_stopped = np.array(planes_stopped, dtype=bool)
    if threshold_reached is None:
        threshold_reached = np.zeros(planes_shape, dtype=bool)
    if planes_without_model is None:
        planes_without_model = np.zeros(planes_shape, dtype=bool)

    with fft.set_workers(processing_function_threads, fft_backend=fft_backend):
        for index in np.ndindex(planes_shape):
            if planes_stopped[index]:
                continue
            support = np.isfinite(residual[index])
            if primary_beam is not None:
                support &= primary_beam_support(primary_beam[index], primary_beam_limit)
            if planes_without_model[index]:
                mask[index] = False
            mask[index], stop = _update_plane_mask(
                residual[index],
                support,
                mask[index],
                float(sidelobe[index]),
                beam[index],
                delta,
                bool(threshold_reached[index]),
                params,
                stokes[index[2]],
                fft_backend,
            )
            planes_stopped[index] = stop and not planes_without_model[index]

    img_xds[image_data_group_out["mask"]] = (
        sky.dims,
        mask,
        {"description": "Automatic deconvolution mask.", "type": "mask"},
    )
    modify_data_groups_xds(
        img_xds,
        image_data_group_out_name,
        image_data_group_out,
        description="Automatic deconvolution mask updated.",
    )
    return planes_stopped
