"""The restored image of a simulated observation against the sky that was simulated.

The known sky (Jy/pixel) is brought to the form of the restored image: times the primary
beam where the image has it, and convolved with the restoring beam. This is the image of
a perfect deconvolution of data without noise. The error of the image is

    F = (restored image - known sky with the beam) / peak

with ``peak``, the largest absolute value of the known sky with the beam in Stokes I (in
all Stokes planes for an image without I). One peak for all Stokes planes makes their
errors comparable: a false Q of a source that has none is a part of its total intensity.

A point source lies between the pixels, and a pixel of the known sky holds its flux up to
half a pixel beside its place: with the beam this looks like an error of up to a third of
its brightness. The known sky of the simulator therefore has a list of its point sources
(:mod:`~astroviper.processing_functions.visibility_prediction.point_source_list`). They are
taken out of their pixels, and each gets the restoring beam at its exact place.

``IMAGE_QUALITY_METRICS.md`` at the repository root lists the numbers.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import numpy as np
import xarray as xr

from astroviper.processing_functions import fft
from astroviper.processing_functions.image_analysis.bright_sources import pixels_near
from astroviper.processing_functions.image_analysis.gaussian_math import (
    gaussian_2d,
    sigma_from_fwhm,
)
from astroviper.processing_functions.image_analysis.image_values_at import (
    image_values_at,
)
from astroviper.utils.param_docs import shares_param_docs

#: The name of the linear polarization beside those of the Stokes planes.
LINEAR_POLARIZATION = "linear polarization"

_PLANE = ("polarization", "l", "m")
# Half the width of a restored source, in widths (FWHM) of the restoring beam: the beam is
# below 1e-16 of its peak from there on.
_BEAM_REACH = 3.7


# --------------------------------------------------------------------------------------
# The known sky on the pixels of the image
# --------------------------------------------------------------------------------------


def shared_pixels(places, other_places, tolerance=1e-3):
    """The pixels that two images have at the same places along one axis.

    Parameters
    ----------
    places, other_places : array_like
        The coordinate ``l`` (or ``m``) of the pixels of two images, in equal steps.
    tolerance : float, optional
        Largest distance of two pixels at the same place, as a part of a step.

    Returns
    -------
    pixels, other_pixels : slice
        The shared pixels in the first and in the second image.

    Raises
    ------
    ValueError
        If the images have other steps, pixels beside each other, or none in common. The
        text describes the second image, in steps of the first one.
    """
    places = np.asarray(places, dtype=np.float64)
    other_places = np.asarray(other_places, dtype=np.float64)
    if min(places.size, other_places.size) < 2:
        raise ValueError("An image needs at least two pixels along each axis.")
    step, other_step = (
        (axis[-1] - axis[0]) / (axis.size - 1) for axis in (places, other_places)
    )
    first = (other_places[0] - places[0]) / step
    offset = int(np.round(first))
    start, stop = max(offset, 0), min(offset + other_places.size, places.size)
    ratio = other_step / step
    if abs(ratio - 1.0) * other_places.size > tolerance:
        raise ValueError(f"its cells are {ratio:.6g} times as large")
    if stop <= start:
        raise ValueError("it has no pixel in common with the image")
    pixels, other_pixels = slice(start, stop), slice(start - offset, stop - offset)
    distance = np.max(np.abs(other_places[other_pixels] - places[pixels])) / abs(step)
    if distance > tolerance:
        raise ValueError(f"its pixels lie {distance:.3g} of a cell beside those")
    return pixels, other_pixels


def check_known_sky_grid(known_sky_xds, img_xds, tolerance=1e-3):
    """Check that the pixels of a known sky lie on those of an image.

    The two may have different numbers of pixels.

    Parameters
    ----------
    known_sky_xds, img_xds : xarray.Dataset
        With the coordinates ``l`` and ``m``. The directions of ``l = m = 0`` are compared
        if both have ``coordinate_system_info``.
    tolerance : float, optional
        As for :func:`shared_pixels`, also for the distance of the two directions.

    Returns
    -------
    str
        ``""``, or the frames of the two directions if these have the same numbers in ICRS
        and in FK5. Such a pair is accepted: the image of a run has the numbers of the
        phase centre, and FK5 unless ``image_params`` has another
        ``"direction_reference"``, also for data in ICRS.

    Raises
    ------
    ValueError
        If the images have other cells, other places of the pixels or another direction.
        The text tells which.
    """
    from astropy.coordinates import SkyCoord

    from astroviper.processing_functions.visibility_prediction.image_point_sources import (
        image_reference_direction,
    )

    for axis in ("l", "m"):
        try:
            shared_pixels(img_xds[axis].values, known_sky_xds[axis].values, tolerance)
        except ValueError as error:
            raise ValueError(f"along {axis} {error}") from None
    known, image = map(image_reference_direction, (known_sky_xds, img_xds))
    if known is None or image is None:
        return ""
    directions = [
        SkyCoord(*direction, unit="rad", frame=frame).transform_to(image[1])
        for direction, frame in (known, image)
    ]
    cell = abs(float(img_xds["l"].values[1] - img_xds["l"].values[0]))
    distance = float(directions[0].separation(directions[1]).rad) / cell
    if distance <= tolerance:
        return ""
    frames = (
        ""
        if known[1] == image[1]
        else f"its directions are in {known[1]}, those of the image in {image[1]}"
    )
    same_numbers = np.allclose(known[0], image[0], rtol=0.0, atol=tolerance * cell)
    if same_numbers and {known[1], image[1]} == {"icrs", "fk5"}:
        return frames
    raise ValueError(
        f"its centre lies {distance:.3g} cells beside that"
        + (f" ({frames})" if frames else "")
    )


def known_sky_on_image(known_sky, img_xds, tolerance=1e-3, margin=None):
    """A known sky at the pixels and in the Stokes planes of an image.

    Parameters
    ----------
    known_sky : xarray.DataArray
        Dims ``(..., polarization, l, m)``, in Jy/pixel. Of a lazily opened array only the
        shared pixels are read.
    img_xds : xarray.Dataset
        With the coordinates ``polarization``, ``l`` and ``m``.
    tolerance : float, optional
        As for :func:`shared_pixels`.
    margin : float, optional
        Pixels, for example the width of the restoring beam. A pixel that is at most so far
        away from one that is not finite is not compared: with the beam it holds a part of
        a flux that is not known. ``None`` (default): only the pixel itself.

    Returns
    -------
    xarray.DataArray
        Dims ``(..., polarization, l, m)`` with the coordinates of ``img_xds``. A pixel
        that the known sky does not have is NaN, a Stokes plane that it does not have is
        0, as in :func:`~astroviper.distributed_applications.simulation.simulate_processing_set.simulate_processing_set`.
        The coordinate ``is_known`` ``(..., l, m)`` is false at the pixels that are not
        compared, those within the ``margin``, too: their own flux is known, and with the
        beam a part of it lies in pixels that are compared. The attributes are
        ``n_shared_pixels``, the number of the pixels that the two have in common, and
        ``n_unknown_pixels``, how many of these are not finite in a plane of the known sky.
    """
    known_sky = known_sky.transpose(..., *_PLANE)
    pixels = {
        axis: shared_pixels(img_xds[axis].values, known_sky[axis].values, tolerance)
        for axis in ("l", "m")
    }
    stokes = [str(label) for label in img_xds["polarization"].values]
    known_stokes = [str(label) for label in known_sky["polarization"].values]
    shape = (len(stokes), img_xds.sizes["l"], img_xds.sizes["m"])
    planes = np.full(
        (*known_sky.shape[:-3], *shape),
        np.nan,
        np.result_type(known_sky.dtype, np.float32),
    )
    on_image = (..., pixels["l"][0], pixels["m"][0])
    planes[on_image] = 0
    is_known = np.zeros((*known_sky.shape[:-3], *shape[1:]), dtype=bool)
    is_known[on_image] = True
    shared = [label for label in stokes if label in known_stokes]
    n_unknown = 0
    if shared:
        values = known_sky.isel(
            polarization=[known_stokes.index(label) for label in shared],
            l=pixels["l"][1],
            m=pixels["m"][1],
        ).values
        for index, label in enumerate(shared):
            planes[(..., stokes.index(label), *on_image[1:])] = values[..., index, :, :]
        unknown = ~np.isfinite(values).all(axis=-3)
        n_unknown = int(unknown.sum(axis=(-2, -1)).max())
        if n_unknown and margin is not None:
            for index in np.ndindex(unknown.shape[:-2]):
                unknown[index] = pixels_near(unknown[index], margin)
        is_known[on_image] = ~unknown
    n_shared = np.prod([axis[0].stop - axis[0].start for axis in pixels.values()])
    return xr.DataArray(
        planes,
        dims=known_sky.dims,
        coords={
            **{axis: img_xds[axis].values for axis in _PLANE},
            "is_known": ((*known_sky.dims[:-3], "l", "m"), is_known),
        },
        attrs={"n_shared_pixels": int(n_shared), "n_unknown_pixels": n_unknown},
    )


class KnownPointSources(NamedTuple):
    """The point sources of a known sky that lie on an image, at their exact places."""

    #: ``[..., n_stokes, n_source]``, Jy, in the Stokes planes of the image.
    flux: np.ndarray
    #: ``[..., n_source, 2]``, ``l`` and ``m``.
    places: np.ndarray
    #: ``[..., n_source, 2]`` of int, the pixels of the image that are nearest to them.
    pixels: np.ndarray

    def of_channel(self, index):
        """Those at an ``index`` of the leading dimensions, a tuple."""
        return KnownPointSources(*(values[index] for values in self))


def known_point_sources(
    known_sky_xds, channel, image_data_group_name, img_xds, tolerance=1e-3
):
    """The listed point sources of a channel of a known sky that lie on an image.

    Parameters
    ----------
    known_sky_xds : xarray.Dataset
        With a list of point sources
        (:mod:`~astroviper.processing_functions.visibility_prediction.point_source_list`).
    channel : tuple of int
        The numbers of its time and of its frequency.
    image_data_group_name : str
        Data group of the known sky that has the list.
    img_xds : xarray.Dataset
        The image, with the coordinates ``polarization``, ``l`` and ``m``.
    tolerance : float, optional
        As for :func:`shared_pixels`.

    Returns
    -------
    KnownPointSources
        Without leading dimensions. Those whose nearest pixel is one of the pixels that the
        two images share.
    """
    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        sin_project,
    )
    from astroviper.processing_functions.visibility_prediction.image_point_sources import (
        STOKES,
        image_reference_direction,
        stokes_labels,
    )
    from astroviper.processing_functions.visibility_prediction.point_source_list import (
        nearest_pixels,
        point_sources_of_channel,
    )

    sources = point_sources_of_channel(known_sky_xds, channel, image_data_group_name)
    direction, _ = image_reference_direction(known_sky_xds)
    places = sin_project(direction, sources.ra_dec)
    known = [known_sky_xds[axis].values for axis in ("l", "m")]
    pixels, is_shared = nearest_pixels(*known, places)
    for k, axis in enumerate(("l", "m")):
        of_image, of_known = shared_pixels(img_xds[axis].values, known[k], tolerance)
        is_shared &= (pixels[:, k] >= of_known.start) & (pixels[:, k] < of_known.stop)
        pixels[:, k] += of_image.start - of_known.start
    planes = [
        STOKES.index(label) for label in stokes_labels(img_xds["polarization"].values)
    ]
    return KnownPointSources(
        sources.flux[is_shared][:, planes].T, places[is_shared], pixels[is_shared]
    )


def add_to_pixels(planes, point_sources, factor=1.0):
    """Add the flux of point sources to the pixels that are nearest to them.

    Parameters
    ----------
    planes : numpy.ndarray, [n_stokes, n_l, n_m]
        In Jy/pixel. Changed in place.
    point_sources : KnownPointSources
        Without leading dimensions.
    factor : float, optional
        Of the flux: -1 takes the sources out of pixels that hold them.
    """
    pixels = (slice(None), *point_sources.pixels.T)
    np.add.at(planes, pixels, factor * point_sources.flux)


def values_at_places(planes, places, l, m):  # noqa: E741
    """The values of images between their pixels.

    Parameters
    ----------
    planes : numpy.ndarray, [..., n_l, n_m]
    places : numpy.ndarray, [n_place, 2]
        ``l`` and ``m`` of the places, at most half a pixel outside of the centres of the
        pixels.
    l, m : numpy.ndarray, [n_l], [n_m]
        Coordinates of the pixels.

    Returns
    -------
    numpy.ndarray, [..., n_place] float64
        Those of
        :func:`~astroviper.processing_functions.image_analysis.image_values_at.image_values_at`,
        and where a pixel around the place is not finite the value of the nearest pixel.
    """
    from astroviper.processing_functions.visibility_prediction.point_source_list import (
        nearest_pixels,
    )

    pixels, _ = nearest_pixels(l, m, places)
    values = np.moveaxis(image_values_at(planes, l, m, places), 0, -1)
    return np.where(np.isfinite(values), values, planes[(..., *pixels.T)])


# --------------------------------------------------------------------------------------
# The comparison
# --------------------------------------------------------------------------------------


@shares_param_docs
def convolve_with_restoring_beam(
    sky, beam, cell_size, *, fft_backend, processing_function_threads
):
    """The Stokes planes of a sky in Jy/pixel convolved with the restoring beam.

    The beam of a source near an edge does not come back at the opposite one, as in the
    restored image.

    Parameters
    ----------
    sky : numpy.ndarray, [n_stokes, n_l, n_m]
        In Jy/pixel. Changed in place: the result in Jy/beam takes its memory.
    beam : array_like, [3]
        ``[major, minor, position angle]`` in radians.
    cell_size : float
        Side of a pixel in radians; the pixels are square, as for the restored image.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    processing_function_threads : int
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

    Returns
    -------
    numpy.ndarray, [n_stokes, n_l, n_m]
        ``sky``.
    """
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        clean_beam_grid,
        clean_beam_kernel_ft,
        convolve_with_clean_beam,
    )

    kernel_ft = clean_beam_kernel_ft(
        beam,
        *clean_beam_grid(beam, sky.shape[-2:], cell_size),
        cell_size,
        sky.dtype,
        processing_function_threads,
        fft_backend,
    )
    if kernel_ft is None:
        raise ValueError(f"There is no restoring beam: got {np.asarray(beam)}.")
    for plane in sky:
        if plane.any():
            plane[:] = convolve_with_clean_beam(
                plane, kernel_ft, processing_function_threads, fft_backend
            )
    return sky


def _add_with_beam(planes, point_sources, beam, l, m, factor=1.0):  # noqa: E741
    """Add point sources with the restoring beam at their exact places to an image.

    What goes over one side of the image is lost, as in the convolution of the restore.

    Parameters
    ----------
    planes : numpy.ndarray, [n_stokes, n_l, n_m]
        In Jy/beam. Changed in place.
    point_sources : KnownPointSources
        Without leading dimensions.
    beam : array_like, [3]
        ``[major, minor, position angle]`` in radians.
    l, m : numpy.ndarray, [n_l], [n_m]
        Coordinates of the pixels, which are square.
    factor : float, optional
        Of the flux.
    """
    axes = l, m
    steps = [axis[1] - axis[0] for axis in axes]
    major, minor, angle = np.asarray(beam, dtype=np.float64)
    sigma = sigma_from_fwhm(np.array([major, minor]) / abs(steps[0]))
    reach = int(np.ceil(_BEAM_REACH * major / abs(steps[0])))
    for flux, place, pixel in zip(
        point_sources.flux.T, point_sources.places, point_sources.pixels, strict=True
    ):
        near = tuple(slice(max(at - reach, 0), at + reach + 1) for at in pixel)
        # The distances of the pixels from the source along both axes, in pixels.
        along_l, along_m = (
            (axis[part] - center) / step
            for axis, part, center, step in zip(axes, near, place, steps, strict=True)
        )
        # The major axis of the restoring beam lies along (sin(angle), -cos(angle)) there.
        with_beam = gaussian_2d(
            along_l[:, None], along_m, 1.0, 0.0, 0.0, *sigma, angle - 0.5 * np.pi
        )
        planes[:, *near] += factor * flux[:, None, None] * with_beam


@shares_param_docs
def compare_with_known_sky(
    img_xds,
    known_sky,
    point_sources=None,
    restored="SKY_RESTORED",
    model="SKY_MODEL",
    residual="SKY_RESIDUAL",
    primary_beam="PRIMARY_BEAM",
    beam_fit_params="BEAM_FIT_PARAMS_SKY_RESTORED",
    primary_beam_corrected=False,
    primary_beam_limit=0.0,
    peak=None,
    turned_to_north=False,
    apply_primary_beam=True,
    *,
    fft_backend,
    processing_function_threads,
):
    """Compare a restored image with the known sky.

    Parameters
    ----------
    img_xds : xarray.Dataset
        In-memory images with the dimensions ``(..., polarization, l, m)``, for example
        ``(time, frequency, polarization, l, m)``; not modified.
    known_sky : xarray.DataArray
        The known sky in Jy/pixel at the pixels of the images
        (:func:`known_sky_on_image`), with the same dimensions. A pixel that is NaN
        belongs to no part of the known sky and is not compared, nor is one where the
        coordinate ``is_known`` is false.
    point_sources : KnownPointSources, optional
        Point sources of the known sky that the pixels of ``known_sky`` do not hold, with
        the leading dimensions of ``known_sky``. Each gets the primary beam and the
        restoring beam at its exact place. Those that the pixels hold are taken out of them
        before (:func:`add_to_pixels`).
    restored, model, residual, primary_beam, beam_fit_params : str, optional
        Names of the variables: the restored image, the model (Jy/pixel) and the residual
        (both times the primary beam), the primary beam, and the restoring beams with the
        dimensions ``(..., polarization, beam_params_label)``. Without a restored image it
        is the model with the beam plus the residual. Without a model the error of the
        model is left out, and without a primary beam the known sky is taken as it is.
    primary_beam_corrected : bool, optional
        The restored image is corrected for the primary beam.
    primary_beam_limit : float, optional
        Compare the image only where the primary beam is not below this level.
    peak : float or xarray.DataArray, optional
        In Jy/beam, for all planes or with the dimensions before ``polarization``. By
        default the largest absolute value of the known sky with the beam in Stokes I, or
        in all Stokes planes if I is missing, among the compared pixels.
    turned_to_north : bool, optional
        The imager restored Q and U relative to the axis ``m`` of the image and then turned
        them to north at each pixel, as it does with beam models
        (:func:`~astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north.turn_polarization_to_north`).
        Q and U of the known sky, which refer to north, then get the restoring beam in the
        same way. This needs the ``coordinate_system_info`` of ``img_xds``. Without U the
        known sky stays as it is: that turn is an error of such an image.
    apply_primary_beam : bool, optional
        Multiply the known sky by the primary beam, or divide the model by it for a
        corrected image. False if the known sky and the model already are those of the
        restored image: the primary beam then only tells which pixels are compared.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    processing_function_threads : int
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

    Returns
    -------
    xarray.Dataset
        ``KNOWN_SKY`` (Jy/beam), the known sky with the beam, for an apparent image times
        the primary beam before the convolution; ``RESTORED`` (Jy/beam), the image that is
        compared with it; ``ERROR``, ``F`` of the module's text; ``MODEL_ERROR``, the
        same for the model alone, ``(model - known sky) * beam / peak``; ``COMPARED``,
        true at the compared pixels, without the dimension ``polarization``; ``PEAK``, with
        the dimensions before it. ``ERROR`` and ``MODEL_ERROR`` are NaN at pixels that are
        not compared.

    Raises
    ------
    ValueError
        If a plane has no restoring beam, if no pixel can be compared, or if the known sky
        is 0 at all of them.
    """
    from astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north import (
        turn_linear_polarization,
    )
    from astroviper.processing_functions.visibility_prediction.image_point_sources import (
        image_reference_direction,
    )

    known_sky = known_sky.transpose(..., *_PLANE)
    leading = known_sky.dims[:-3]
    has = {
        name: name in img_xds.data_vars
        for name in (restored, model, residual, primary_beam)
    }
    if not has[restored] and not (has[model] and has[residual]):
        raise ValueError(
            f"The image has neither {restored} nor {model} and {residual}: nothing can "
            "be compared with the known sky."
        )

    def planes(name, dtype=None):
        values = img_xds[name].transpose(*leading, *_PLANE).values
        return values if dtype is None else values.astype(dtype)

    l, m = (known_sky[axis].values for axis in ("l", "m"))  # noqa: E741
    dtype = np.result_type(img_xds[restored if has[restored] else residual], np.float32)
    beams = img_xds[beam_fit_params].transpose(..., "polarization", "beam_params_label")
    stokes = [str(label) for label in known_sky["polarization"].values]
    convolution = {
        "cell_size": abs(float(l[1] - l[0])),
        "fft_backend": fft_backend,
        "processing_function_threads": processing_function_threads,
    }

    known = np.isfinite(known_sky.values)
    compared = known.all(axis=-3)
    if "is_known" in known_sky.coords:
        compared &= known_sky["is_known"].transpose(*leading, "l", "m").values
    sky = np.where(known, known_sky.values, 0.0).astype(dtype)
    del known
    sky_model = planes(model, dtype) if has[model] else None
    if has[primary_beam]:
        level = planes(primary_beam)
        beam_reaches = np.isfinite(level) & (level > 0) & (level >= primary_beam_limit)
        compared &= beam_reaches.all(axis=-3)
        if not apply_primary_beam:
            pass
        elif not primary_beam_corrected:
            sky *= np.where(np.isfinite(level), level, 0)
            if point_sources is not None:
                point_sources = _times_the_primary_beam(point_sources, level, l, m)
        elif sky_model is not None:
            # As the restore corrects it: 0 where the primary beam is below its limit.
            sky_model = np.divide(
                sky_model, level, out=np.zeros_like(sky_model), where=beam_reaches
            )
        del level, beam_reaches
    # The error of the model is convolved as a difference: it keeps its digits.
    parts = [sky]
    if sky_model is not None:
        sky_model -= sky
        parts.append(sky_model)
    turn = None
    if turned_to_north and {"Q", "U"} <= set(stokes):
        reference_direction, _ = image_reference_direction(img_xds)
        turn = functools.partial(
            turn_linear_polarization,
            parts,
            stokes,
            l,
            m,
            reference_direction,
            processing_function_threads=processing_function_threads,
        )
        turn(to_north=False)
        if point_sources is not None:
            point_sources = _turned_to_the_axis_m(
                point_sources, stokes, reference_direction
            )
    for index in np.ndindex(sky.shape[:-3]):
        beam = beams.values[index][0]
        for part in parts:
            convolve_with_restoring_beam(part[index], beam, **convolution)
        if point_sources is not None:
            sources = point_sources.of_channel(index)
            # The model has the sources in its pixels: they are a part of its error.
            for part, factor in zip(parts, (1.0, -1.0), strict=False):
                _add_with_beam(part[index], sources, beam, l, m, factor)
    if turn is not None:
        turn()
    image = (
        planes(restored) if has[restored] else sky + sky_model + planes(residual, dtype)
    )
    compared &= np.isfinite(image).all(axis=-3)
    if peak is None:
        peak = _peak(sky, compared, stokes)
    peak = np.broadcast_to(np.asarray(peak, dtype=np.float64), sky.shape[:-3])
    if not np.all(peak > 0):
        raise ValueError(
            "The known sky is 0 wherever the image is compared with it."
            if compared.any()
            else "No pixel of the image can be compared with the known sky."
        )

    def as_part_of_the_peak(difference):
        difference /= peak[..., None, None, None].astype(dtype)
        np.copyto(difference, np.nan, where=~compared[..., None, :, :])
        return difference

    dims = known_sky.dims
    variables = {
        "KNOWN_SKY": (dims, sky),
        "RESTORED": (dims, image),
        "ERROR": (dims, as_part_of_the_peak(image - sky)),
        "COMPARED": ((*leading, "l", "m"), compared),
        "PEAK": (leading, peak),
    }
    if sky_model is not None:
        variables["MODEL_ERROR"] = (dims, as_part_of_the_peak(sky_model))
    return xr.Dataset(variables, coords={axis: known_sky[axis] for axis in _PLANE})


def _times_the_primary_beam(point_sources, level, l, m):  # noqa: E741
    """Point sources times the primary beam (..., polarization, l, m) at their places, 0
    where it is not known."""
    flux = np.empty_like(point_sources.flux)
    for index in np.ndindex(level.shape[:-3]):
        sources = point_sources.of_channel(index)
        # Each Stokes plane has a primary beam of its own.
        at_places = values_at_places(level[index], sources.places, l, m)
        flux[index] = sources.flux * np.nan_to_num(at_places)
    return point_sources._replace(flux=flux)


def _turned_to_the_axis_m(point_sources, stokes, reference_direction):
    """Point sources with their Q and U, relative to north at their exact places, relative to
    the axis ``m`` of the image."""
    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        inverse_sin_project,
        meridian_convergence,
    )

    q, u = (stokes.index(label) for label in ("Q", "U"))
    turn = meridian_convergence(
        reference_direction,
        inverse_sin_project(reference_direction, point_sources.places),
    )
    flux = point_sources.flux.copy()
    turned = (flux[..., q, :] + 1j * flux[..., u, :]) * np.exp(-2j * turn)
    flux[..., q, :], flux[..., u, :] = turned.real, turned.imag
    return point_sources._replace(flux=flux)


def _peak(known_sky, compared, stokes):
    """The largest absolute value of ``known_sky`` (..., polarization, l, m) in Stokes I,
    or in all Stokes planes without I, among the ``compared`` pixels (..., l, m)."""
    chosen = [stokes.index("I")] if "I" in stokes else range(len(stokes))
    return np.max(
        np.abs(known_sky[..., chosen, :, :]),
        axis=(-3, -2, -1),
        where=compared[..., None, :, :],
        initial=0.0,
    )


def comparison_of_region(comparison_xds, region, peak=None):
    """A part of a comparison, with its errors as parts of the peak in this part.

    In an image with many sources the error at one of them says more as a part of its own
    peak than as a part of the peak of the brightest source of the image.

    Parameters
    ----------
    comparison_xds : xarray.Dataset
        From :func:`compare_with_known_sky`.
    region : dict of slice
        The pixels of the part along ``l`` and ``m``.
    peak : float, optional
        In Jy/beam. By default that of the known sky in the part, as for
        :func:`compare_with_known_sky`.

    Returns
    -------
    xarray.Dataset
        The variables of ``comparison_xds``. If the known sky is 0 in the part, the peak
        and the errors stay as they are.
    """
    part = comparison_xds.isel(region)
    stokes = [str(label) for label in part["polarization"].values]
    if peak is None:
        peak = _peak(part["KNOWN_SKY"].values, part["COMPARED"].values, stokes)
    peak = xr.full_like(part["PEAK"], 0.0) + peak
    peak = peak.where(peak > 0, part["PEAK"])
    ratio = part["PEAK"] / peak
    errors = {
        name: part[name] * ratio.astype(part[name].dtype)
        for name in ("ERROR", "MODEL_ERROR")
        if name in part
    }
    return part.assign(PEAK=peak, **errors)


def linear_polarization(planes):
    """Add the linear polarization to the Stokes planes of an image.

    Parameters
    ----------
    planes : xarray.DataArray
        With the dimension ``polarization``.

    Returns
    -------
    xarray.DataArray
        ``planes`` and, if Q and U are among them, one more plane with the name
        :data:`LINEAR_POLARIZATION`, the length ``sqrt(Q**2 + U**2)`` of the vector
        (Q, U). For the error of an image it is the length of the difference of the two
        vectors.
    """
    stokes = [str(label) for label in planes["polarization"].values]
    if not {"Q", "U"} <= set(stokes):
        return planes
    length = np.hypot(
        *(planes.sel(polarization=label, drop=True) for label in ("Q", "U"))
    ).expand_dims(polarization=[LINEAR_POLARIZATION])
    return xr.concat([planes, length], "polarization").transpose(*planes.dims)


def known_sky_error_statistics(comparison_xds, noise=None):
    """The numbers of a comparison with the known sky for each plane.

    The largest error of a plane is the one that is the largest multiple of the noise at
    its place. The largest ``|F|`` of an image that is corrected for the primary beam is
    nearly always a peak of the noise at the edge of this beam, and hides the errors.

    Parameters
    ----------
    comparison_xds : xarray.Dataset
        From :func:`compare_with_known_sky`.
    noise : callable, optional
        ``noise(stokes)`` gives the noise of the image in Jy/beam, the rms over the planes
        in the list ``stokes``: a number, or an image with the dimensions ``l`` and ``m``.
        NaN if it is not known. Without a noise the largest error is the largest ``|F|``.

    Returns
    -------
    xarray.Dataset
        With the dimensions before ``l`` and ``m``, and beside the Stokes planes the
        linear polarization (:func:`linear_polarization`). All numbers are taken over the
        compared pixels, those without a noise are NaN:

        - ``PEAK_KNOWN_SKY`` and ``PEAK_RESTORED``, the largest absolute values in Jy/beam;
        - ``KNOWN_SKY_TIMES_NOISE``, the largest multiple of the noise at its place that
          the known sky with the beam reaches;
        - ``LARGEST_ERROR``, the absolute value of the largest error as a part of the peak,
          ``LARGEST_ERROR_TIMES_NOISE``, the same as a multiple of the noise at its place,
          and ``LARGEST_ERROR_PLACE``, this place, with the dimension ``axis`` for ``l`` and
          ``m`` in radians;
        - ``RMS_ERROR``, a part of the peak;
        - ``NOISE``, the rms error in Jy/beam that the noise alone gives: the rms of the
          noise, for the linear polarization, a vector of two, times the root of 2;
        - with a model, ``LARGEST_MODEL_ERROR`` and ``RMS_MODEL_ERROR``, the largest
          absolute value and the rms of its error, parts of the peak.
    """
    stokes = [str(label) for label in comparison_xds["polarization"].values]
    planes = [[label] for label in stokes]
    if {"Q", "U"} <= set(stokes):
        planes.append(["Q", "U"])

    def rms(plane):
        return np.sqrt((plane.astype(np.float64) ** 2).mean(("l", "m")))

    def of_plane(labels):
        """The numbers of one plane, or of the length of the vector of two."""

        def size_of(name):
            plane = comparison_xds[name].sel(polarization=labels)
            if len(labels) > 1:
                plane = linear_polarization(plane).isel(polarization=[-1])
            return np.abs(plane).where(comparison_xds["COMPARED"])

        level = xr.DataArray(np.nan if noise is None else noise(labels))
        level = level.where(level > 0).reset_coords(drop=True)
        known_sky, error = size_of("KNOWN_SKY"), size_of("ERROR")
        in_noise = error * (comparison_xds["PEAK"] / level).astype(error.dtype)
        # Without a noise the error itself tells where it is the largest.
        measure = in_noise if in_noise.notnull().any() else error
        pixel = measure.fillna(-1.0).argmax(("l", "m"))
        largest = error.isel(pixel)
        numbers = {
            "PEAK_KNOWN_SKY": known_sky.max(("l", "m")),
            "PEAK_RESTORED": size_of("RESTORED").max(("l", "m")),
            "KNOWN_SKY_TIMES_NOISE": (known_sky / level).max(("l", "m")),
            "LARGEST_ERROR": largest.drop_vars(["l", "m"]),
            "LARGEST_ERROR_TIMES_NOISE": in_noise.isel(pixel).drop_vars(["l", "m"]),
            "LARGEST_ERROR_PLACE": xr.concat(
                [largest[axis].drop_vars(["l", "m"]) for axis in ("l", "m")],
                xr.DataArray(["l", "m"], dims="axis", name="axis"),
            ),
            "RMS_ERROR": rms(error),
        }
        if level.dims:
            level = rms(level.where(comparison_xds["COMPARED"]))
        numbers["NOISE"] = np.sqrt(len(labels)) * level
        if "MODEL_ERROR" in comparison_xds:
            error = size_of("MODEL_ERROR")
            numbers["LARGEST_MODEL_ERROR"] = error.max(("l", "m"))
            numbers["RMS_MODEL_ERROR"] = rms(error)
        return xr.Dataset(numbers)

    # One plane after the other: copies of all of them would take several times the memory
    # of the comparison.
    return xr.concat(map(of_plane, planes), "polarization", data_vars="all")


def invented_flux(comparison_xds, model, noise, *, times_noise=5.0):
    """The flux that a model holds in sources that the known sky does not have.

    Such a source is where the model with the beam is above ``times_noise`` times the noise
    of the image although the known sky with the beam is fainter than this noise. The peaks
    of the noise that a deep deconvolution takes are fainter.

    Parameters
    ----------
    comparison_xds : xarray.Dataset
        From :func:`compare_with_known_sky`, with the ``MODEL_ERROR``.
    model : xarray.DataArray
        ``(polarization, l, m)`` in Jy/pixel.
    noise : callable
        As for :func:`known_sky_error_statistics`.
    times_noise : float, optional

    Returns
    -------
    xarray.Dataset
        With the dimension ``polarization``: ``INVENTED_FLUX`` in Jy, the sum of the
        absolute values of the model in these sources, and ``INVENTED_FLUX_PLACE``, the
        place of the largest one, with the dimension ``axis`` for ``l`` and ``m`` in
        radians, NaN without one.
    """
    fluxes, places = [], []
    labels = [str(label) for label in comparison_xds["polarization"].values]
    peak = float(comparison_xds["PEAK"])
    images = (comparison_xds["KNOWN_SKY"], comparison_xds["MODEL_ERROR"], model)
    for label in labels:
        known_sky, error, plane = (
            np.abs(image.sel(polarization=label).transpose("l", "m").values)
            for image in images
        )
        level = np.broadcast_to(noise([label]), plane.shape)
        # A comparison with NaN, a noise that is not known, is false.
        is_false = (known_sky < level) & (error * peak > times_noise * level)
        is_false &= comparison_xds["COMPARED"].transpose("l", "m").values
        plane = np.where(is_false, np.nan_to_num(plane), 0.0)
        fluxes.append(float(plane.sum(dtype=np.float64)))
        l_pixel, m_pixel = np.unravel_index(int(plane.argmax()), plane.shape)
        places.append(
            [
                float(comparison_xds["l"].values[l_pixel]),
                float(comparison_xds["m"].values[m_pixel]),
            ]
            if fluxes[-1] > 0
            else [np.nan, np.nan]
        )
    return xr.Dataset(
        {
            "INVENTED_FLUX": ("polarization", fluxes),
            "INVENTED_FLUX_PLACE": (("polarization", "axis"), places),
        },
        coords={"polarization": labels, "axis": ["l", "m"]},
    )


def polarization_angle_error(comparison_xds, noise, times_noise=10.0):
    """Rms error of the angle of the linear polarization where it is bright.

    Parameters
    ----------
    comparison_xds : xarray.Dataset
        From :func:`compare_with_known_sky`, with Stokes Q and U.
    noise : float or xarray.DataArray
        Noise of Q and U in Jy/beam, a number or an image.
    times_noise : float, optional
        The angle is compared where the known linear polarization is above ``times_noise``
        times the noise.

    Returns
    -------
    error : xarray.DataArray
        In radians, with the dimensions before ``polarization``; NaN without a pixel.
    n_pixels : xarray.DataArray
        Number of the pixels.
    """
    vectors = [
        comparison_xds[name].sel(polarization="Q", drop=True)
        + 1j * comparison_xds[name].sel(polarization="U", drop=True)
        for name in ("KNOWN_SKY", "RESTORED")
    ]
    bright = comparison_xds["COMPARED"] & (np.abs(vectors[0]) > times_noise * noise)
    # The angle of the electric field is half of that of the vector (Q, U).
    turned = 0.5 * xr.apply_ufunc(np.angle, vectors[1] * np.conj(vectors[0]))
    error = np.sqrt((turned.where(bright).astype(np.float64) ** 2).mean(("l", "m")))
    return error, bright.sum(("l", "m"))


# --------------------------------------------------------------------------------------
# Regions, angular scales and sources
# --------------------------------------------------------------------------------------


def region_of_emission(
    brightness, beam_width, level=0.01, whole_above=0.5, smallest_beams=16.0
):
    """The part of an image that holds its emission.

    A rectangle about the pixels above ``level`` times the largest value, with a margin of
    three beams or 15 % on each side. Its longer side is at most 1.6 times its shorter
    one, as far as the image is large enough.

    Parameters
    ----------
    brightness : numpy.ndarray, [..., n_l, n_m]
        The emission of any plane counts. NaN is no emission.
    beam_width : float
        Full width at half maximum of the beam in pixels.
    level : float, optional
        As a part of the largest absolute value of all planes.
    whole_above : float, optional
        The whole image is taken if the rectangle is more than this part of it.
    smallest_beams : float, optional
        Smallest side of the rectangle in beams.

    Returns
    -------
    l_pixels, m_pixels : slice
    """
    magnitude = np.abs(np.nan_to_num(np.asarray(brightness), nan=0.0))
    shape = magnitude.shape[-2:]
    whole = (slice(0, shape[0]), slice(0, shape[1]))
    bright = magnitude > level * magnitude.max(initial=0.0)
    bright = bright.any(axis=tuple(range(bright.ndim - 2)))
    if not bright.any():
        return whole
    rows, columns = (np.flatnonzero(bright.any(axis=axis)) for axis in (1, 0))
    first = np.array([rows[0], columns[0]])
    last = np.array([rows[-1], columns[-1]])
    length = last - first + 1.0
    length += 2.0 * np.maximum(3.0 * beam_width, 0.15 * length)
    length = np.maximum(length, max(smallest_beams * beam_width, 16.0))
    length = np.maximum(length, length.max() / 1.6)
    length = np.minimum(np.ceil(length), shape)
    if np.prod(length) > whole_above * np.prod(shape):
        return whole
    start = np.round(0.5 * (first + last + 1.0) - 0.5 * length)
    start = np.clip(start, 0, np.array(shape) - length).astype(int)
    return tuple(slice(int(a), int(a + n)) for a, n in zip(start, length, strict=True))


@shares_param_docs
def rms_at_angular_scales(
    plane,
    cell_size,
    smallest_scale,
    rings_per_octave=3,
    *,
    fft_backend,
    processing_function_threads,
):
    """What the structures of each angular scale add to the rms of an image.

    The image is Fourier transformed, and its power is summed in rings of the uv plane. A
    ring at the uv distance ``u`` (in wavelengths) holds the structures of the angular
    scale ``1 / u``. The rms of the error of an image divided by that of the known sky
    tells how large the error is at each scale: missing short baselines give errors at the
    large scales, and a wrong correction of the primary beam gives errors at the small
    ones, too.

    Parameters
    ----------
    plane : numpy.ndarray, [n_l, n_m]
        NaN counts as 0.
    cell_size : float
        Side of a pixel in radians.
    smallest_scale : float
        Of the rings in radians, for example the width of the restoring beam: the known
        sky with the beam has nothing at smaller scales.
    rings_per_octave : int, optional
        Rings for a factor of 2 in the angular scale.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    processing_function_threads : int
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

    Returns
    -------
    angular_scale : numpy.ndarray, [n_rings], rad
        One over the mean uv distance of the ring, from the largest scale on.
    rms : numpy.ndarray, [n_rings]
        In the unit of the ``plane``. The squares of all rings of an image add up to the
        square of its rms, but for its mean value and the scales below the smallest one.
    """
    n_l, n_m = plane.shape
    u = fft.fftfreq(n_l, cell_size)[:, None]
    v = fft.rfftfreq(n_m, cell_size)[None, :]
    distance = np.hypot(u, v)
    lowest = 1.0 / (max(n_l, n_m) * cell_size)
    n_rings = max(
        1, int(np.ceil(rings_per_octave * np.log2(1.0 / (smallest_scale * lowest))))
    )
    edges = lowest * 2.0 ** ((np.arange(n_rings + 1) - 0.5) / rings_per_octave)
    ring = np.digitize(distance, edges).ravel()
    # The half spectrum holds a column for its mirror image, except the first and, for an
    # even number of pixels, the last one.
    weight = np.full(distance.shape[1], 2.0)
    weight[0] = 1.0
    if n_m % 2 == 0:
        weight[-1] = 1.0
    weight = np.broadcast_to(weight, distance.shape)

    def in_rings(values):
        sums = np.bincount(ring, (weight * values).ravel(), minlength=n_rings + 2)
        return sums[1:-1]

    spectrum = fft.rfft2(
        np.nan_to_num(np.asarray(plane), nan=0.0),
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
    )
    power = in_rings(np.abs(spectrum).astype(np.float64) ** 2)
    n_samples = in_rings(1.0)
    filled = n_samples > 0
    mean_distance = in_rings(distance)[filled] / n_samples[filled]
    return 1.0 / mean_distance, np.sqrt(power[filled]) / (n_l * n_m)


def _compact_flux(known_sky, primary_beam):
    """The flux of the compact sources of a known sky, at their brightest pixels.

    A compact source is a square of 3 by 3 pixels that stands out of its surroundings.

    Parameters
    ----------
    known_sky : numpy.ndarray, [n_l, n_m]
        In Jy/pixel; NaN counts as 0.
    primary_beam : numpy.ndarray, [n_l, n_m] or None
        A factor of ``known_sky``.

    Returns
    -------
    sky : numpy.ndarray, [n_l, n_m]
        ``known_sky`` times ``primary_beam``, without NaN.
    flux : numpy.ndarray, [n_l, n_m]
        In Jy: at each pixel that is the brightest of the 3 by 3 pixels about it the flux
        of these pixels above the level of the ring around them, else 0.
    """
    from scipy.ndimage import maximum_filter, uniform_filter

    sky = np.nan_to_num(np.asarray(known_sky, dtype=np.float32), nan=0.0)
    if primary_beam is not None:
        sky *= np.nan_to_num(np.asarray(primary_beam, dtype=np.float32), nan=0.0)
    inner, outer = (n**2 * uniform_filter(sky, n, mode="constant") for n in (3, 5))
    flux = inner - (outer - inner) * (9.0 / 16.0)
    is_source = (sky > 0) & (sky == maximum_filter(sky, 3, mode="constant"))
    flux[~is_source] = 0.0
    return sky, np.maximum(flux, 0.0, out=flux)


def brightest_compact_sources(
    known_sky,
    known_sky_beam,
    compared,
    beam_width,
    faintest,
    primary_beam=None,
    n_sources=50,
):
    """Pixels of the brightest compact sources of a known sky.

    A source is compact if at least half of its brightness with the restoring beam comes
    from a square of 3 by 3 pixels that stands out of its surroundings. The sources are at
    least one beam apart: the brighter one of two is taken.

    Parameters
    ----------
    known_sky : numpy.ndarray, [n_l, n_m]
        In Jy/pixel; NaN counts as 0.
    known_sky_beam : numpy.ndarray, [n_l, n_m]
        The same sky with the restoring beam in Jy/beam.
    compared : numpy.ndarray of bool, [n_l, n_m]
        Where a source may be.
    beam_width : float
        Full width at half maximum of the beam in pixels.
    faintest : float or numpy.ndarray, [n_l, n_m]
        The brightness of the faintest source in Jy/beam, for the whole image or for each
        pixel.
    primary_beam : numpy.ndarray, [n_l, n_m], optional
        The factor of ``known_sky`` that ``known_sky_beam`` holds, for an apparent image.
    n_sources : int, optional
        At most this many.

    Returns
    -------
    numpy.ndarray of int, [n, 2]
        Pixels along ``l`` and ``m``, from the brightest source on.
    """
    _, flux = _compact_flux(known_sky, primary_beam)
    bright = np.where(compared, known_sky_beam, 0.0)
    places = np.argwhere((flux > 0) & (flux >= 0.5 * bright) & (bright > faintest))
    order = np.argsort(-bright[tuple(places.T)], kind="stable")
    chosen = np.empty((0, 2), dtype=int)
    for place in places[order]:
        if len(chosen) == n_sources:
            break
        if not np.any(np.hypot(*(chosen - place).T) < beam_width):
            chosen = np.vstack([chosen, place])
    return chosen


def without_compact_sources(known_sky, known_sky_beam, faintest, primary_beam=None):
    """A known sky without its compact sources, in which an extended source can be found
    that lies around a bright one or beside it.

    A square of 3 by 3 pixels that stands out of its surroundings gets the smallest value
    of the 5 by 5 pixels about its middle if it holds more than ``faintest`` above their
    level, and more than a fifth of the brightness with the restoring beam. The top of a
    bright extended source holds less, and stays.

    Parameters
    ----------
    known_sky, known_sky_beam, primary_beam
        As for :func:`brightest_compact_sources`.
    faintest : float
        In Jy.

    Returns
    -------
    numpy.ndarray of float32, [n_l, n_m], or None
        ``None`` if the sky has no such source.
    """
    from scipy.ndimage import maximum_filter, minimum_filter

    sky, flux = _compact_flux(known_sky, primary_beam)
    is_source = (flux > faintest) & (flux > 0.2 * known_sky_beam)
    if not is_source.any():
        return None
    around = np.where(is_source, minimum_filter(sky, 5, mode="nearest"), 0.0)
    return np.where(maximum_filter(is_source, 3), maximum_filter(around, 3), sky)


def brightest_extended_source(known_sky_beam, compared, beam_width, faintest):
    """The region of the extended source of a known sky that has the most flux.

    The sources are the connected regions of the sky with the restoring beam above
    ``faintest``; a gap below one beam does not part them. A source is extended if it is at
    least three beams longer than a point source with the same peak would be.

    Parameters
    ----------
    known_sky_beam : numpy.ndarray, [n_l, n_m]
        The known sky without its compact sources (:func:`without_compact_sources`), so
        that a group of these is no extended source, with the restoring beam in Jy/beam.
    compared : numpy.ndarray of bool, [n_l, n_m]
        Where a source may be.
    beam_width : float
        Full width at half maximum of the beam in pixels.
    faintest : float
        The brightness at the edge of a source in Jy/beam.

    Returns
    -------
    l_pixels, m_pixels : slice
        The pixels of the source with a margin (:func:`region_of_emission`). A sky without
        an extended source gives ``None`` in the place of the three values.
    peak : float
        The largest value of ``known_sky_beam`` in the source, without its sign.
    """
    from scipy.ndimage import (
        binary_dilation,
        find_objects,
        label,
        maximum,
        sum_labels,
    )

    bright = np.where(compared, np.abs(known_sky_beam), 0.0)
    shape = np.array(bright.shape)
    # Blocks of about one beam tell the sources as well, and take less time.
    block = max(1, int(beam_width))
    starts = [np.arange(0, n, block) for n in shape]

    def of_blocks(combine, values):
        return combine.reduceat(
            combine.reduceat(values, starts[0], axis=0), starts[1], axis=1
        )

    blocks = of_blocks(np.maximum, bright)
    sources, n_sources = label(blocks > faintest, np.ones((3, 3)))
    if n_sources == 0:
        return None
    numbers = np.arange(1, n_sources + 1)
    places = find_objects(sources)
    length = np.array(
        [max(axis.stop - axis.start for axis in place) for place in places]
    )
    # A Gaussian with the peak p is above f over sqrt(log2(p / f)) times its full width at
    # half maximum.
    peaks = maximum(blocks, sources, numbers)
    point = np.sqrt(np.log2(peaks / faintest))
    flux = sum_labels(of_blocks(np.add, bright), sources, numbers)
    extended = length * block > (point + 3.0) * beam_width
    if not extended.any():
        return None
    chosen = np.argmax(np.where(extended, flux, -np.inf))
    place = places[chosen]
    margin = int(np.ceil(8.0 * beam_width))
    around = [
        slice(
            max(0, axis.start * block - margin), min(int(n), axis.stop * block + margin)
        )
        for axis, n in zip(place, shape, strict=True)
    ]
    # The other sources with their wings do not count for the region.
    others = binary_dilation(
        (sources > 0) & (sources != numbers[chosen]), np.ones((3, 3))
    )
    others &= sources != numbers[chosen]
    is_other = others[np.ix_(*(np.arange(a.start, a.stop) // block for a in around))]
    region = region_of_emission(
        np.where(is_other, 0.0, bright[tuple(around)]), beam_width
    )
    region = (
        slice(outer.start + inner.start, outer.start + inner.stop)
        for outer, inner in zip(around, region, strict=True)
    )
    return *region, float(peaks[chosen])
