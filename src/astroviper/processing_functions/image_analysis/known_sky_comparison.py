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

A pixel of this sky holds the integral of the brightness of an extended component. The
transform of such an image is that of the sky times ``sinc(u dl) sinc(v dm)``, the
transform of a pixel: a source that is as wide as a beam of 4 pixels would be 1.4 % too
faint. The attribute ``pixels_hold_integrals`` of the sky tells it, and the restoring beam
is divided by the transform of a pixel. The pixels of other images, such as those of a
model, are point sources at their centres.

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
# A value between the pixels takes those at most so many pixels away.
_AROUND_A_PLACE = 10
# The sky is empty where the known sky with the beam is below this part of the noise.
_EMPTY_SKY = 0.2
# What is calculated for each pixel is calculated for so many rows of an image at a time: this
# needs no copies of a whole plane.
_ROWS_OF_A_BLOCK = 64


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


def with_pixels_around(img_xds, known_sky_xds, beam_major):
    """The pixels of an image and those around it whose flux the restoring beam brings into
    it, for a known sky that has pixels beyond the edge of the image.

    Parameters
    ----------
    img_xds : xarray.Dataset
        With the coordinates ``polarization``, ``l`` and ``m``.
    known_sky_xds : xarray.Dataset
        With the coordinates ``l`` and ``m``, on the same grid (:func:`check_known_sky_grid`).
    beam_major : float
        Major axis (FWHM) of the restoring beam in radians.

    Returns
    -------
    xarray.Dataset
        ``img_xds`` itself if the known sky does not go beyond the image. Else the
        coordinates only, with so many more pixels on each side as the restoring beam
        reaches.
    """
    is_larger, coords = False, {"polarization": img_xds["polarization"].values}
    for axis in ("l", "m"):
        places, known = img_xds[axis].values, known_sky_xds[axis].values
        step = places[1] - places[0]
        beyond = (places[0] - known[0]) / step, (known[-1] - places[-1]) / step
        is_larger |= max(beyond) > 0.5
        # Without a beam nothing is compared.
        n_around = int(np.ceil(_BEAM_REACH * np.nan_to_num(beam_major) / abs(step)))
        around = step * np.arange(1, n_around + 1)
        coords[axis] = np.concatenate(
            [places[0] - around[::-1], places, places[-1] + around]
        )
    return xr.Dataset(coords=coords) if is_larger else img_xds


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


def mean_of_the_point_sources(lists):
    """The point sources of the mean of some planes of a known sky.

    Parameters
    ----------
    lists : list of KnownPointSources
        Those of each plane, without leading dimensions.

    Returns
    -------
    KnownPointSources
        With the mean fluxes, if all planes have the same places. Else each source of each
        plane is one of its own, with its part of the mean.
    """
    first, *others = lists
    if all(np.array_equal(first.places, sources.places) for sources in others):
        return first._replace(flux=np.mean([sources.flux for sources in lists], axis=0))
    flux, places, pixels = zip(*lists, strict=True)
    return KnownPointSources(
        np.concatenate(flux, axis=1) / len(lists),
        np.concatenate(places),
        np.concatenate(pixels),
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


def values_at_places(planes, places, l, m, beam=None):  # noqa: E741
    """The values of images between their pixels, or the fluxes of point sources there.

    Parameters
    ----------
    planes : numpy.ndarray, [..., n_l, n_m]
    places : numpy.ndarray, [n_place, 2]
        ``l`` and ``m`` of the places, at most half a pixel outside of the centres of the
        pixels.
    l, m : numpy.ndarray, [n_l], [n_m]
        Coordinates of the pixels.
    beam : array_like, [..., 3], optional
        ``[major, minor, position angle]`` of the restoring beam of each image in radians.
        With it the values are the fluxes of point sources at these places in Jy. Between
        the pixels of an image with a narrow beam the interpolation finds less than the
        brightness of such a source: 0.3 % less for a beam of 3 pixels, and 5 % less for one
        of 2. What it finds for a source of 1 Jy is calculated, and the values are divided by
        it.

    Returns
    -------
    numpy.ndarray, [..., n_place] float64
        Those of
        :func:`~astroviper.processing_functions.image_analysis.image_values_at.image_values_at`.
        Where one of the pixels that it takes is not finite, as near the edge of a primary
        beam, the value is interpolated linearly between the four pixels around the place.
        Where one of these is not finite, too, it is that of the nearest pixel.
    """
    from astroviper.processing_functions.visibility_prediction.point_source_list import (
        nearest_pixels,
    )

    pixels, _ = nearest_pixels(l, m, places)
    values = np.moveaxis(image_values_at(planes, l, m, places), 0, -1)
    for others in (
        _values_between_four_pixels(planes, places, l, m),
        planes[(..., *pixels.T)],
    ):
        values = np.where(np.isfinite(values), values, others)
    if beam is None:
        return values
    of_one_jansky = np.empty_like(values)
    for number, (place, pixel) in enumerate(zip(places, pixels, strict=True)):
        rows, columns = (
            slice(max(0, at - _AROUND_A_PLACE), at + _AROUND_A_PLACE + 1)
            for at in pixel
        )
        alone = _beam_about(place, np.asarray(beam), l[rows], m[columns])
        # Without the pixels that the image does not have.
        alone = np.where(np.isfinite(planes[..., rows, columns]), alone, np.nan)
        of_one_jansky[..., number] = values_at_places(
            alone, place[None], l[rows], m[columns]
        )[..., 0]
    return values / of_one_jansky


def _beam_about(place, beam, l, m):  # noqa: E741
    """The restoring beams [..., 3] of images about a place (l, m), with the height 1: a new
    array [..., n_l, n_m]."""
    steps = np.array([l[1] - l[0], m[1] - m[0]])
    # In pixels; the major axis lies along (sin(angle), -cos(angle)).
    along_l = (l[:, None] - place[0]) / steps[0]
    along_m = (m - place[1]) / steps[1]
    major, minor, angle = np.moveaxis(beam[..., None, None], -3, 0)
    along_major = np.sin(angle) * along_l - np.cos(angle) * along_m
    along_minor = np.cos(angle) * along_l + np.sin(angle) * along_m
    widths = (along_major / major) ** 2 + (along_minor / minor) ** 2
    return np.exp(-4.0 * np.log(2.0) * abs(steps[0]) ** 2 * widths)


def _values_between_four_pixels(planes, places, l, m):  # noqa: E741
    """The linear interpolation of images [..., n_l, n_m] at places [n_place, 2], a new array
    [..., n_place]: NaN where one of the four pixels is."""
    first = np.array([l[0], m[0]])
    position = (places - first) / ([l[1], m[1]] - first)
    corner = np.clip(np.floor(position).astype(int), 0, [len(l) - 2, len(m) - 2])
    part = position - corner
    values = np.zeros((*planes.shape[:-2], len(places)))
    for step in np.ndindex(2, 2):
        weight = np.where(step, part, 1.0 - part).prod(axis=1)
        values += weight * planes[(..., *(corner + step).T)]
    return values


# --------------------------------------------------------------------------------------
# The comparison
# --------------------------------------------------------------------------------------


@shares_param_docs
def convolve_with_restoring_beam(
    sky,
    beam,
    cell_size,
    pixels_hold_integrals=False,
    *,
    fft_backend,
    processing_function_threads,
):
    """The planes of a sky in Jy/pixel convolved with the restoring beam.

    The beam of a source near an edge does not come back at the opposite one, as in the
    restored image.

    Parameters
    ----------
    sky : sequence of numpy.ndarray, [n_l, n_m]
        In Jy/pixel, for example an image ``[n_stokes, n_l, n_m]``. Changed in place: the
        result in Jy/beam takes their memory.
    beam : array_like, [3]
        ``[major, minor, position angle]`` in radians.
    cell_size : float
        Side of a pixel in radians; the pixels are square, as for the restored image.
    pixels_hold_integrals : bool, optional
        Each value is the integral of the brightness over the pixel, as in the image of a
        simulated sky, and not a point source at its centre (default).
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
    sequence of numpy.ndarray, [n_l, n_m]
        ``sky``.
    """
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        clean_beam_grid,
        clean_beam_kernel_ft,
        convolve_with_clean_beam,
    )

    n_l, n_m = clean_beam_grid(beam, sky[0].shape, cell_size)
    kernel_ft = clean_beam_kernel_ft(
        beam,
        n_l,
        n_m,
        cell_size,
        sky[0].dtype,
        processing_function_threads,
        fft_backend,
    )
    if kernel_ft is None:
        raise ValueError(f"There is no restoring beam: got {np.asarray(beam)}.")
    if pixels_hold_integrals:
        for of_a_pixel in (
            np.sinc(fft.fftfreq(n_l))[:, None],
            np.sinc(fft.rfftfreq(n_m)),
        ):
            kernel_ft /= of_a_pixel.astype(kernel_ft.real.dtype)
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
    pixels=None,
    pixels_hold_integrals=False,
    model_point_sources=None,
    *,
    fft_backend,
    processing_function_threads,
):
    """Compare a restored image with the known sky.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Images with the dimensions ``(..., polarization, l, m)``, for example ``(time,
        frequency, polarization, l, m)``; not modified. Lazily opened ones are read one after
        the other, each when it is needed.
    known_sky : xarray.DataArray
        The known sky in Jy/pixel at the pixels of the images
        (:func:`known_sky_on_image`), with the same dimensions. A pixel that is NaN
        belongs to no part of the known sky and is not compared, nor is one where the
        coordinate ``is_known`` is false. It can have more pixels on all sides
        (:func:`with_pixels_around`), which are not compared: the restoring beam brings a
        part of their flux into the image. Their primary beam is that at the edge.
    point_sources : KnownPointSources, optional
        Point sources of the known sky that the pixels of ``known_sky`` do not hold, with
        the leading dimensions of ``known_sky``, whose pixels they count. Each gets the
        primary beam and the restoring beam at its exact place. One where the primary beam
        is 0 or not known is left out. Those that the pixels hold are taken out of them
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
    pixels : numpy.ndarray of bool, [..., n_l, n_m], optional
        Compare only these pixels of the image. All by default.
    pixels_hold_integrals : bool, optional
        As for :func:`convolve_with_restoring_beam`, for the pixels of ``known_sky``. Those
        of the ``model`` are always point sources.
    model_point_sources : KnownPointSources, optional
        As ``point_sources``: those that the sky model lists beside the pixels of ``model``,
        with their flux on the sky, and Q and U relative to north.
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

    def planes(name):
        return _read(img_xds[name].transpose(*leading, *_PLANE))

    l, m = (known_sky[axis].values for axis in ("l", "m"))  # noqa: E741
    # The pixels of the image among those of the known sky.
    inside = tuple(
        shared_pixels(img_xds[axis].values, known_sky[axis].values)[1]
        for axis in ("l", "m")
    )
    dims = known_sky.dims
    coords = {axis: known_sky[axis] for axis in _PLANE}
    coords |= {axis: coords[axis][at] for axis, at in zip("lm", inside, strict=True)}
    dtype = np.result_type(img_xds[restored if has[restored] else residual], np.float32)
    beams = img_xds[beam_fit_params].transpose(..., "polarization", "beam_params_label")
    stokes = [str(label) for label in known_sky["polarization"].values]

    sky, compared = _without_unknown_pixels(known_sky, dtype)
    # A caller that needs the known sky no more gets its memory back.
    del known_sky
    in_image = (..., *inside)
    compared = compared[in_image]
    if pixels is not None:
        compared &= pixels
    level = planes(primary_beam) if has[primary_beam] else None
    is_applied = apply_primary_beam and level is not None
    if level is not None:
        is_multiplied = is_applied and not primary_beam_corrected
        factor_of = sky[in_image] if is_multiplied else None
        _compare_inside(level, primary_beam_limit, compared, factor_of)
        if is_multiplied:
            _times_the_beam_at_the_edge(sky, level, inside)
        point_sources, model_point_sources = (
            _seen_by_the_beam(sources, level, l[inside[0]], m[inside[1]], is_multiplied)
            for sources in (point_sources, model_point_sources)
        )
    if not (is_applied and primary_beam_corrected):
        level = None  # its memory is needed for the other images
    sky_model = None
    if has[model]:
        # The error of the model is convolved as a difference: it keeps its digits. If the
        # pixels of the sky are no point sources, as those of the model are, it is made of
        # the two with their beams.
        subtracted = sky
        if pixels_hold_integrals:
            subtracted = np.broadcast_to(np.zeros((), sky.dtype), sky.shape)
        sky_model = _model_minus_sky(
            planes(model), subtracted[in_image], level, primary_beam_limit
        )
        if sky_model.shape != sky.shape:
            # Beyond the edge of the image there is no model.
            of_the_image, sky_model = sky_model, -subtracted
            sky_model[in_image] = of_the_image
    del level
    parts = [sky] if sky_model is None else [sky, sky_model]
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
        point_sources, model_point_sources = (
            _turned_to_the_axis_m(sources, stokes, reference_direction)
            for sources in (point_sources, model_point_sources)
        )
    convolve = functools.partial(
        convolve_with_restoring_beam,
        cell_size=abs(float(l[1] - l[0])),
        fft_backend=fft_backend,
        processing_function_threads=processing_function_threads,
    )
    for index in np.ndindex(sky.shape[:-3]):
        beam = beams.values[index][0]
        of_model = [] if sky_model is None else [*sky_model[index]]
        if pixels_hold_integrals:
            convolve(sky[index], beam, pixels_hold_integrals=True)
            if of_model:
                convolve(of_model, beam)
                sky_model[index] -= sky[index]
        else:
            convolve([*sky[index], *of_model], beam)
        if point_sources is not None:
            sources = point_sources.of_channel(index)
            # The model has the sources in its pixels: they are a part of its error.
            for part, factor in zip(parts, (1.0, -1.0), strict=False):
                _add_with_beam(part[index], sources, beam, l, m, factor)
        if model_point_sources is not None and sky_model is not None:
            sources = model_point_sources.of_channel(index)
            _add_with_beam(sky_model[index], sources, beam, l, m)
    if turn is not None:
        turn()
    sky = sky[in_image]
    if sky_model is not None:
        sky_model = sky_model[in_image]
    if has[restored]:
        image = planes(restored)
    else:
        image = sky + sky_model
        image += planes(residual)
    return _comparison(image, sky, compared, dims, coords, peak, sky_model)


def compare_with_image(restored, reference, peak=None, pixels=None):
    """Compare a restored image with another one, such as that of another run of the same
    data, which takes the place of the known sky with the beam.

    Parameters
    ----------
    restored, reference : xarray.DataArray
        In Jy/beam at the same pixels, with the same dimensions ``(..., polarization, l,
        m)``; not modified.
    peak : float or xarray.DataArray, optional
        As for :func:`compare_with_known_sky`, of the ``reference``.
    pixels : numpy.ndarray of bool, [..., n_l, n_m], optional
        Compare only these pixels. All by default.

    Returns
    -------
    xarray.Dataset
        As that of :func:`compare_with_known_sky`, without ``MODEL_ERROR``: ``KNOWN_SKY`` is
        the ``reference``, and ``ERROR`` the difference ``restored - reference`` divided by
        the peak. Pixels are compared where all planes of both images are finite.

    Raises
    ------
    ValueError
        If the images have other shapes, if no pixel can be compared, or if the reference is
        0 at all of them.
    """
    reference = reference.transpose(..., *_PLANE)
    restored = restored.transpose(*reference.dims)
    if restored.shape != reference.shape:
        raise ValueError(
            f"The images have the shapes {restored.shape} and {reference.shape}."
        )
    expected = _read(reference)
    compared = np.ones((*expected.shape[:-3], *expected.shape[-2:]), dtype=bool)
    for block, of_block in _blocks_of_planes(expected.shape):
        compared[of_block] &= np.isfinite(expected[block])
    if pixels is not None:
        compared &= pixels
    # Without those of the channel, such as its frequency.
    coords = {axis: reference[axis].variable for axis in _PLANE}
    return _comparison(
        _read(restored),
        expected,
        compared,
        reference.dims,
        coords,
        peak,
        sky_name="reference",
    )


def _comparison(
    image,
    known_sky,
    compared,
    dims,
    coords,
    peak=None,
    model_error=None,
    sky_name="known sky",
):
    """The dataset of :func:`compare_with_known_sky`.

    Parameters
    ----------
    image, known_sky : numpy.ndarray, [..., n_stokes, n_l, n_m]
        In Jy/beam, the known sky with the beam.
    compared : numpy.ndarray of bool, [..., n_l, n_m]
        The pixels where the known sky is known. Changed in place: those where the image has
        no value are left out.
    dims : tuple of str
        Of the images.
    coords : dict
        ``polarization``, ``l`` and ``m``.
    peak : array_like, [...], optional
        In Jy/beam.
    model_error : numpy.ndarray, [..., n_stokes, n_l, n_m], optional
        In Jy/beam. Changed in place to a part of the peak.
    sky_name : str, optional
        What the errors call the known sky.
    """
    for block, pixels in _blocks_of_planes(image.shape):
        compared[pixels] &= np.isfinite(image[block])
    if peak is None:
        stokes = [str(label) for label in coords["polarization"].values]
        peak = _peak(known_sky, compared, stokes)
    peak = np.broadcast_to(np.asarray(peak, dtype=np.float64), known_sky.shape[:-3])
    if not np.all(peak > 0):
        raise ValueError(
            f"The {sky_name} is 0 wherever the image is compared with it."
            if compared.any()
            else f"No pixel of the image can be compared with the {sky_name}."
        )
    dtype = np.result_type(image, np.float32)
    error = np.empty(known_sky.shape, dtype)
    for block, pixels in _blocks_of_planes(known_sky.shape):
        of_peak = dtype.type(peak[block[:-2]])
        is_left_out = ~compared[pixels]
        error[block] = (image[block] - known_sky[block]) / of_peak
        error[block][is_left_out] = np.nan
        if model_error is not None:
            model_error[block] /= of_peak
            model_error[block][is_left_out] = np.nan
    leading = dims[:-3]
    variables = {
        "KNOWN_SKY": (dims, known_sky),
        "RESTORED": (dims, image),
        "ERROR": (dims, error),
        "COMPARED": ((*leading, "l", "m"), compared),
        "PEAK": (leading, peak),
    }
    if model_error is not None:
        variables["MODEL_ERROR"] = (dims, model_error)
    return xr.Dataset(variables, coords=coords)


def _read(image):
    """The values of an image ``(..., polarization, l, m)``. A lazily opened one is read in
    the parts that its file has along ``polarization``: all of them at once need twice the
    memory of the image."""
    sizes = image.variable.chunksizes.get("polarization", ())
    if len(sizes) < 2:
        return image.values
    values = np.empty(image.shape, image.dtype)
    for stop, size in zip(np.cumsum(sizes), sizes, strict=True):
        part = slice(stop - size, stop)
        values[..., part, :, :] = image.isel(polarization=part).values
    return values


def _without_unknown_pixels(known_sky, dtype):
    """A copy of a known sky (..., polarization, l, m) of a ``dtype``, with 0 where it is not
    known, and the pixels (..., l, m) where it can be compared."""
    known = known_sky.values
    sky = np.empty(known.shape, dtype)
    compared = np.ones((*known.shape[:-3], *known.shape[-2:]), dtype=bool)
    if "is_known" in known_sky.coords:
        compared &= (
            known_sky["is_known"].transpose(*known_sky.dims[:-3], "l", "m").values
        )
    for block, pixels in _blocks_of_planes(known.shape):
        is_known = np.isfinite(known[block])
        sky[block] = np.where(is_known, known[block], 0.0)
        compared[pixels] &= is_known
    return sky, compared


def _is_reached(level, primary_beam_limit):
    """Where a primary beam is known and not below its limit."""
    return np.isfinite(level) & (level > 0) & (level >= primary_beam_limit)


def _compare_inside(level, primary_beam_limit, compared, sky=None):
    """Compare no pixel where a primary beam (..., polarization, l, m) is below its limit,
    and multiply a ``sky`` by it, by 0 where it is not known. ``compared`` and ``sky`` are
    changed in place."""
    for block, pixels in _blocks_of_planes(level.shape):
        values = level[block]
        compared[pixels] &= _is_reached(values, primary_beam_limit)
        if sky is not None:
            sky[block] *= np.where(np.isfinite(values), values, 0.0)


def _times_the_beam_at_the_edge(sky, level, inside):
    """Multiply the pixels of a ``sky`` (..., polarization, l, m) beyond the edge of an
    image, whose pixels are the slices ``inside``, by the primary beam of the image at the
    nearest pixel, by 0 where it is not known. Changed in place."""
    if sky.shape == level.shape:
        return
    beyond = [
        (at.start, size - at.stop)
        for at, size in zip(inside, sky.shape[-2:], strict=True)
    ]
    for index in np.ndindex(sky.shape[:-2]):
        factor = np.pad(np.nan_to_num(level[index]), beyond, mode="edge")
        factor[inside] = 1.0
        sky[index] *= factor


def _model_minus_sky(model, sky, level, primary_beam_limit):
    """The difference of a model and a known sky, a new array. Without a ``level`` of
    ``None`` the model is divided by this primary beam, as the restore corrects it: 0 where
    the beam is below its limit."""
    difference = np.empty(sky.shape, sky.dtype)
    for block, _ in _blocks_of_planes(sky.shape):
        values = model[block]
        if level is not None:
            is_reached = _is_reached(level[block], primary_beam_limit)
            divided = np.zeros(values.shape, sky.dtype)
            values = np.divide(values, level[block], out=divided, where=is_reached)
        difference[block] = values - sky[block]
    return difference


def _seen_by_the_beam(point_sources, level, l, m, is_multiplied):  # noqa: E741
    """Point sources times the primary beam (..., polarization, l, m) at their places if it
    ``is_multiplied``. One where it is 0 or not known has no flux then, in either case. For
    one beyond the edge of the image, that at the edge counts. ``None`` stays ``None``."""
    if point_sources is None:
        return None
    flux = np.empty_like(point_sources.flux)
    ends = np.sort([[axis[0], axis[-1]] for axis in (l, m)])
    for index in np.ndindex(level.shape[:-2]):
        sources = point_sources.of_channel(index[:-1])
        plane = level[index]
        if not plane.all():
            # The beam does not go to 0 where the image ends: no value between a pixel with
            # and one without a beam is right.
            plane = np.where(plane == 0, np.nan, plane)
        places = np.clip(sources.places, *ends.T)
        # Each Stokes plane has a primary beam of its own.
        at_places = values_at_places(plane, places, l, m)
        factor = at_places if is_multiplied else np.isfinite(at_places)
        flux[index] = sources.flux[index[-1]] * np.nan_to_num(factor)
    return point_sources._replace(flux=flux)


def _turned_to_the_axis_m(point_sources, stokes, reference_direction):
    """Point sources with their Q and U, relative to north at their exact places, relative to
    the axis ``m`` of the image. ``None`` stays ``None``."""
    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        inverse_sin_project,
        meridian_convergence,
    )

    if point_sources is None:
        return None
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
    peak = np.zeros(known_sky.shape[:-3])
    for index in np.ndindex(peak.shape):
        for plane in (known_sky[(*index, k)] for k in chosen):
            for rows in blocks_of_rows(len(plane)):
                size = np.abs(plane[rows]).max(where=compared[index][rows], initial=0.0)
                peak[index] = max(peak[index], size)
    return peak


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
        The variables of ``comparison_xds``, whose memory it uses: only errors that are
        parts of another peak are new arrays. If the known sky is 0 in the part, the peak
        and the errors stay as they are.
    """
    part = comparison_xds.isel(region)
    stokes = [str(label) for label in part["polarization"].values]
    if peak is None:
        peak = _peak(part["KNOWN_SKY"].values, part["COMPARED"].values, stokes)
    peak = xr.full_like(part["PEAK"], 0.0) + peak
    peak = peak.where(peak > 0, part["PEAK"])
    if bool((peak == part["PEAK"]).all()):
        return part  # such as the whole of a large image
    ratio = part["PEAK"] / peak
    errors = {
        name: part[name] * ratio.astype(part[name].dtype)
        for name in ("ERROR", "MODEL_ERROR")
        if name in part
    }
    return part.assign(PEAK=peak, **errors)


def known_sky_error_statistics(comparison_xds, noise=None, clear_from=None):
    """The numbers of a comparison with the known sky for each plane.

    The largest ``|F|`` of an image that is corrected for the primary beam is nearly always a
    peak of the noise at the edge of this beam, and hides the errors. The largest error of a
    plane is therefore sought among those that are no peaks of the noise at their place.

    Parameters
    ----------
    comparison_xds : xarray.Dataset
        From :func:`compare_with_known_sky`.
    noise : callable, optional
        ``noise(stokes)`` gives the noise of the image in Jy/beam, the rms over the planes
        in the list ``stokes``: a number, or an image with the dimensions ``l`` and ``m``,
        for all planes or with those before ``polarization``. NaN if it is not known.
        Without a noise the largest error is the largest ``|F|``.
    clear_from : dict, optional
        ``{plane: multiple}``, the multiple of the noise above which an error of a plane is
        no peak of the noise
        (:func:`~astroviper.processing_functions.image_analysis.noise_peaks.limit_of_noise`).

    Returns
    -------
    xarray.Dataset
        With the dimensions before ``l`` and ``m``, and beside the Stokes planes the
        linear polarization, the plane :data:`LINEAR_POLARIZATION`: its brightness is the
        length of the vector ``(Q, U)``, and its error the length of the difference of the
        two vectors, not the difference of the lengths. All numbers are taken over the
        compared pixels, those without a noise are NaN:

        - ``N_COMPARED``, the number of the compared pixels;
        - ``PEAK_KNOWN_SKY`` and ``PEAK_RESTORED``, the largest absolute values in Jy/beam;
        - ``KNOWN_SKY_TIMES_NOISE``, the largest multiple of the noise at its place that
          the known sky with the beam reaches;
        - ``CLEAREST_ERROR``, the absolute value of the error that is the largest multiple of
          the noise at its place, as a part of the peak, ``CLEAREST_ERROR_TIMES_NOISE``, this
          multiple, for the linear polarization of the noise of Q and U, and
          ``CLEAREST_ERROR_PLACE``, its place, with the dimension ``axis`` for ``l`` and ``m``
          in radians;
        - ``LARGEST_ERROR``, ``LARGEST_ERROR_TIMES_NOISE`` and ``LARGEST_ERROR_PLACE``, the
          same for the largest ``|F|`` among the errors above ``clear_from``; without one,
          they are those of the clearest error;
        - ``RMS_ERROR``, a part of the peak;
        - ``NOISE``, the rms error in Jy/beam that the noise alone gives: the rms of the
          noise, for the linear polarization, a vector of two, times the root of 2;
        - with a model, ``LARGEST_MODEL_ERROR`` and ``RMS_MODEL_ERROR``, the largest
          absolute value and the rms of its error, parts of the peak.
    """
    stokes = [str(label) for label in comparison_xds["polarization"].values]
    groups = [[label] for label in stokes]
    if {"Q", "U"} <= set(stokes):
        groups.append(["Q", "U"])
    peak = comparison_xds["PEAK"]
    images = {
        name: comparison_xds[name].transpose(*peak.dims, *_PLANE).values
        for name in ("KNOWN_SKY", "RESTORED", "ERROR", "MODEL_ERROR")
        if name in comparison_xds
    }
    pixels = comparison_xds["COMPARED"].transpose(*peak.dims, "l", "m")
    compared = pixels.values
    axes = [comparison_xds[axis].values for axis in ("l", "m")]
    names = [*stokes, LINEAR_POLARIZATION][: len(groups)]
    found = {}
    for row, labels in enumerate(groups):
        level = np.nan if noise is None else _at_the_pixels(noise(labels), pixels)
        limit = None if clear_from is None else clear_from[names[row]]
        for index in np.ndindex(peak.shape):
            numbers = _numbers_of_a_plane(
                {
                    name: [image[(*index, stokes.index(label))] for label in labels]
                    for name, image in images.items()
                },
                compared[index],
                float(peak.values[index]),
                level[index] if np.ndim(level) else level,
                axes,
                limit,
            )
            for name, value in numbers.items():
                values = found.setdefault(
                    name, np.empty((len(groups), *peak.shape, *np.shape(value)))
                )
                values[(row, *index)] = value
    dims = ("polarization", *peak.dims, "axis")
    return xr.Dataset(
        {name: (dims[: values.ndim], values) for name, values in found.items()},
        coords={**peak.coords, "polarization": names, "axis": ["l", "m"]},
    )


def blocks_of_rows(n_rows):
    """The rows of an image as slices of a few rows, for what is calculated without a copy of
    the image.

    Parameters
    ----------
    n_rows : int

    Returns
    -------
    list of slice
    """
    starts = range(0, n_rows, _ROWS_OF_A_BLOCK)
    return [slice(start, start + _ROWS_OF_A_BLOCK) for start in starts]


def _blocks_with_a_margin(n_rows, margin):
    """The rows of an image in blocks for filters that look ``margin`` pixels away: for each
    block its rows, these with the rows around them, and where it lies in the latter."""
    for rows in blocks_of_rows(n_rows):
        first = max(0, rows.start - margin)
        around = slice(first, rows.stop + margin)
        yield rows, around, slice(rows.start - first, rows.stop - first)


def _at_the_pixels(noise, pixels):
    """A noise as an array ``[..., n_l, n_m]`` at the pixels of an ``xarray.DataArray`` ``(...,
    l, m)``, NaN where it is not known; a number stays one."""
    if not np.ndim(noise):
        return float(noise)
    level = noise.reindex_like(pixels, copy=False).broadcast_like(pixels)
    return level.transpose(*pixels.dims).values


def _blocks_of_planes(shape):
    """The blocks of rows of all planes of an image ``(..., polarization, l, m)`` of a
    ``shape``: a list of the index ``(..., polarization, rows)`` of a block in the image and
    ``(..., rows)`` in what all planes have in common."""
    return [
        ((*plane, rows), (*plane[:-1], rows))
        for plane in np.ndindex(shape[:-2])
        for rows in blocks_of_rows(shape[-2])
    ]


def _numbers_of_a_plane(images, compared, peak, level, axes, clear_from):
    """The numbers of :func:`known_sky_error_statistics` for one plane.

    Parameters
    ----------
    images : dict
        ``{name: planes}`` for the images of the comparison, each a list of ``[n_l, n_m]``:
        a Stokes plane, or two of them, the length of whose vector is taken.
    compared : numpy.ndarray of bool, [n_l, n_m]
    peak : float
        In Jy/beam.
    level : float or numpy.ndarray, [n_l, n_m]
        The noise in Jy/beam.
    axes : list of numpy.ndarray
        ``l`` and ``m`` of the pixels.
    clear_from : float or None
        The multiple of the noise above which an error is no peak of the noise.

    Returns
    -------
    dict
        ``{name: number}``, NaN without a compared pixel.
    """
    largest, squares = (dict.fromkeys(images, 0.0) for _ in range(2))
    n_compared = n_with_noise = 0
    known_in_noise, noise_squares = np.nan, 0.0
    # The largest error as a multiple of the noise, the largest one, and the largest one
    # above the limit: what is compared, the error, its multiple of the noise and its pixel.
    errors = [(-1.0, np.nan, np.nan, 0)] * 3
    for rows in blocks_of_rows(len(compared)):
        inside = compared[rows]
        n_inside = np.count_nonzero(inside)
        if not n_inside:
            continue
        n_compared += n_inside
        sizes = {}
        for name, planes in images.items():
            size = _size_of([plane[rows][inside] for plane in planes])
            sizes[name] = size
            largest[name] = np.maximum(largest[name], size.max())
            size = size.astype(np.float64)
            squares[name] += np.dot(size, size)
        noise = level[rows][inside] if np.ndim(level) else level
        noise = np.where(noise > 0, noise, np.nan)
        known_in_noise = np.fmax(
            known_in_noise, np.fmax.reduce(sizes["KNOWN_SKY"] / noise)
        )
        error = sizes["ERROR"]
        times_noise = error * (peak / noise).astype(error.dtype)
        times_noise[np.isnan(times_noise)] = -1.0
        measures = [times_noise, error]
        if clear_from is not None and times_noise.max() > clear_from:
            measures.append(np.where(times_noise > clear_from, error, -1.0))
        for index, measure in enumerate(measures):
            first = np.argmax(measure)
            if measure[first] > errors[index][0]:
                pixel = np.flatnonzero(inside)[first] + rows.start * inside.shape[1]
                errors[index] = measure[first], error[first], times_noise[first], pixel
        if noise.ndim:
            noise = noise[np.isfinite(noise)].astype(np.float64)
            noise_squares += np.dot(noise, noise)
            n_with_noise += len(noise)
    if not np.ndim(level):
        rms_noise = level if level > 0 else np.nan
    else:
        rms_noise = np.sqrt(noise_squares / n_with_noise) if n_with_noise else np.nan
    if not n_compared:
        largest = dict.fromkeys(images, np.nan)
    rms = {
        name: np.sqrt(total / n_compared) if n_compared else np.nan
        for name, total in squares.items()
    }
    in_noise, alone, clear = errors
    numbers = {
        "N_COMPARED": n_compared,
        "PEAK_KNOWN_SKY": largest["KNOWN_SKY"],
        "PEAK_RESTORED": largest["RESTORED"],
        "KNOWN_SKY_TIMES_NOISE": known_in_noise,
        "RMS_ERROR": rms["ERROR"],
        "NOISE": np.sqrt(len(images["ERROR"])) * rms_noise,
    }
    # Without a noise the error itself tells where it is the largest.
    clearest = in_noise if in_noise[0] >= 0 else alone
    for name, error in (
        ("CLEAREST_ERROR", clearest),
        ("LARGEST_ERROR", clear if clear[0] >= 0 else clearest),
    ):
        _, part, times_noise, pixel = error
        place = np.unravel_index(pixel, compared.shape)
        numbers[name] = part
        numbers[f"{name}_TIMES_NOISE"] = times_noise if times_noise >= 0 else np.nan
        numbers[f"{name}_PLACE"] = [
            axis[k] for axis, k in zip(axes, place, strict=True)
        ]
    if "MODEL_ERROR" in images:
        numbers["LARGEST_MODEL_ERROR"] = largest["MODEL_ERROR"]
        numbers["RMS_MODEL_ERROR"] = rms["MODEL_ERROR"]
    return numbers


def _size_of(values):
    """The absolute values of one array, or the lengths of the vectors of two."""
    return np.abs(values[0]) if len(values) == 1 else np.hypot(*values)


def invented_flux(comparison_xds, model, noise, *, times_noise=5.0):
    """The flux that a model holds in sources that the known sky does not have.

    Such a source is where the model with the beam is above ``times_noise`` times the noise
    of the image although the known sky with the beam is fainter than this noise. The peaks
    of the noise that a deep deconvolution takes are fainter. The model of a plane with such a
    source often holds much more flux in the empty sky than these peaks: its sidelobes, and
    components of both signs that make them.

    Parameters
    ----------
    comparison_xds : xarray.Dataset
        From :func:`compare_with_known_sky`, with the ``MODEL_ERROR``.
    model : xarray.DataArray
        ``(polarization, l, m)`` in Jy/pixel. Of a lazily opened one only the planes with
        such a source are read.
    noise : callable
        As for :func:`known_sky_error_statistics`.
    times_noise : float, optional

    Returns
    -------
    xarray.Dataset
        With the dimension ``polarization``: ``INVENTED_FLUX`` in Jy, the sum of the
        absolute values of the model in these sources; ``INVENTED_FLUX_PLACE``, the place of
        the largest one, with the dimension ``axis`` for ``l`` and ``m`` in radians, NaN
        without one; and ``FLUX_IN_THE_EMPTY_SKY`` in Jy, for a plane with such a source: the
        sum of the absolute values of the model at all compared pixels where the known sky
        with the beam is below a fifth of the noise, which no source reaches there.
    """
    fluxes, places, in_all = [], [], []
    labels = [str(label) for label in comparison_xds["polarization"].values]
    peak = float(comparison_xds["PEAK"])
    compared = comparison_xds["COMPARED"].transpose("l", "m").values
    axes = [comparison_xds[axis].values for axis in ("l", "m")]
    for label in labels:
        known_sky, error = (
            comparison_xds[name].sel(polarization=label).transpose("l", "m").values
            for name in ("KNOWN_SKY", "MODEL_ERROR")
        )
        level = _at_the_pixels(noise([label]), comparison_xds["COMPARED"])
        plane, flux, largest, place = None, 0.0, 0.0, [np.nan, np.nan]
        for rows in blocks_of_rows(len(compared)):
            limit = level[rows] if np.ndim(level) else level
            # A comparison with NaN, a noise that is not known, is false.
            is_false = np.abs(error[rows]) * peak > times_noise * limit
            is_false &= compared[rows] & (np.abs(known_sky[rows]) < limit)
            pixels = np.flatnonzero(is_false)
            if not len(pixels):
                continue
            if plane is None:
                # Most planes have no such source, and need not be read.
                plane = model.sel(polarization=label).transpose("l", "m").values
            values = np.nan_to_num(np.abs(plane[rows][is_false]))
            flux += float(values.sum(dtype=np.float64))
            if values.max() > largest:
                first = np.argmax(values)
                largest = values[first]
                pixel = np.unravel_index(pixels[first], is_false.shape)
                pixel = (rows.start + pixel[0], pixel[1])
                place = [axis[k] for axis, k in zip(axes, pixel, strict=True)]
        fluxes.append(flux)
        places.append(place)
        in_all.append(0.0)
        for rows in blocks_of_rows(len(compared) if plane is not None else 0):
            limit = level[rows] if np.ndim(level) else level
            is_empty = compared[rows] & (np.abs(known_sky[rows]) < _EMPTY_SKY * limit)
            values = np.nan_to_num(np.abs(plane[rows]))
            in_all[-1] += float(values.sum(where=is_empty, dtype=np.float64))
    return xr.Dataset(
        {
            "INVENTED_FLUX": ("polarization", fluxes),
            "INVENTED_FLUX_PLACE": (("polarization", "axis"), places),
            "FLUX_IN_THE_EMPTY_SKY": ("polarization", in_all),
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
        Noise of Q and U in Jy/beam, a number or an image as for
        :func:`known_sky_error_statistics`.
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
    compared = comparison_xds["COMPARED"].transpose(..., "l", "m")
    leading = compared.dims[:-2]
    planes = [
        comparison_xds[name]
        .sel(polarization=label)
        .transpose(*leading, "l", "m")
        .values
        for name in ("KNOWN_SKY", "RESTORED")
        for label in ("Q", "U")
    ]
    level = _at_the_pixels(noise, compared)
    squares = np.zeros(compared.shape[:-2])
    n_pixels = np.zeros(compared.shape[:-2], dtype=int)
    for index in np.ndindex(squares.shape):
        for rows in blocks_of_rows(compared.shape[-2]):
            known_q, known_u, *restored = (plane[index][rows] for plane in planes)
            limit = level[index][rows] if np.ndim(level) else level
            bright = np.hypot(known_q, known_u) > times_noise * limit
            bright &= compared.values[index][rows]
            known = known_q[bright] + 1j * known_u[bright]
            vector = restored[0][bright] + 1j * restored[1][bright]
            # The angle of the electric field is half of that of the vector (Q, U).
            turned = 0.5 * np.angle(vector * np.conj(known)).astype(np.float64)
            squares[index] += np.dot(turned, turned)
            n_pixels[index] += len(turned)
    mean = np.full(squares.shape, np.nan)
    np.divide(squares, n_pixels, out=mean, where=n_pixels > 0)
    coords = comparison_xds["PEAK"].coords
    return (
        xr.DataArray(np.sqrt(mean), dims=leading, coords=coords),
        xr.DataArray(n_pixels, dims=leading, coords=coords),
    )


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


def _compact_flux(known_sky, primary_beam, rows):
    """The flux of the compact sources of a known sky, at their brightest pixels.

    A compact source is a square of 3 by 3 pixels that stands out of its surroundings.

    Parameters
    ----------
    known_sky : numpy.ndarray, [n_l, n_m]
        In Jy/pixel; NaN counts as 0.
    primary_beam : numpy.ndarray, [n_l, n_m] or None
        A factor of ``known_sky``.
    rows : slice
        The rows of the image that are looked at.

    Returns
    -------
    sky : numpy.ndarray, [n_rows, n_m]
        ``known_sky`` times ``primary_beam``, without NaN.
    flux : numpy.ndarray, [n_rows, n_m]
        In Jy: at each pixel that is the brightest of the 3 by 3 pixels about it the flux
        of these pixels above the level of the ring around them, else 0. What lies outside
        of the ``rows`` counts as 0: the first and the last two are right only at the side
        of the image.
    """
    from scipy.ndimage import maximum_filter, uniform_filter

    sky = np.nan_to_num(np.asarray(known_sky[rows], dtype=np.float32), nan=0.0)
    if primary_beam is not None:
        sky *= np.nan_to_num(np.asarray(primary_beam[rows], dtype=np.float32), nan=0.0)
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
    places, brightness = [], []
    for rows, around, inside in _blocks_with_a_margin(len(known_sky), 2):
        _, flux = _compact_flux(known_sky, primary_beam, around)
        flux = flux[inside]
        bright = np.where(compared[rows], known_sky_beam[rows], 0.0)
        least = faintest[rows] if np.ndim(faintest) else faintest
        found = np.argwhere((flux > 0) & (flux >= 0.5 * bright) & (bright > least))
        places.append(found + [rows.start, 0])
        brightness.append(bright[tuple(found.T)])
    places = np.concatenate(places)
    order = np.argsort(-np.concatenate(brightness), kind="stable")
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

    cleaned, has_source = np.empty(known_sky.shape, np.float32), False
    for rows, around, inside in _blocks_with_a_margin(len(known_sky), 3):
        sky, flux = _compact_flux(known_sky, primary_beam, around)
        is_source = (flux > faintest) & (flux > 0.2 * known_sky_beam[around])
        if is_source.any():
            has_source |= is_source[inside].any()
            level = np.where(is_source, minimum_filter(sky, 5, mode="nearest"), 0.0)
            sky = np.where(maximum_filter(is_source, 3), maximum_filter(level, 3), sky)
        cleaned[rows] = sky[inside]
    return cleaned if has_source else None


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

    shape = np.array(compared.shape)
    # Blocks of about one beam tell the sources as well, and take less time.
    block = max(1, int(beam_width))
    starts = [np.arange(0, n, block) for n in shape]

    def brightness_of(pixels):
        return np.where(compared[pixels], np.abs(known_sky_beam[pixels]), 0.0)

    def of_blocks(combine):
        return np.stack(
            [
                combine.reduceat(
                    combine.reduce(brightness_of(slice(k, k + block)), axis=0),
                    starts[1],
                )
                for k in starts[0]
            ]
        )

    blocks = of_blocks(np.maximum)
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
    flux = sum_labels(of_blocks(np.add), sources, numbers)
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
        np.where(is_other, 0.0, brightness_of(tuple(around))), beam_width
    )
    region = (
        slice(outer.start + inner.start, outer.start + inner.stop)
        for outer, inner in zip(around, region, strict=True)
    )
    return *region, float(peaks[chosen])
