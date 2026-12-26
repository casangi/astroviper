"""The list of the point sources of a sky model that do not lie on its pixels.

A source between the pixels needs hundreds of components of both signs in an image. In the
list it is one source at its exact place. The sky model of an image can have such a list for
each channel, beside its pixels, which do not hold these sources:

- ``POINT_SOURCE_FLUX`` ``[time, frequency, polarization, point_source]``, Jy: the flux
  densities of the sky itself, not times the primary beam as in the pixels, in Stokes
  parameters with Q and U relative to north at the source;
- ``POINT_SOURCE_RA_DEC`` ``[time, frequency, point_source, sky_dir_label]``, rad: right
  ascension and declination in the frame of the image.

Both are float64. An unused place of the list is NaN in both. Their roles in the data group
of the sky model are ``point_source_flux`` and ``point_source_ra_dec``.

A listed flux density is what was subtracted from the data. It is 0 in Q, U or V if nothing
above the level of this plane was there. The measured one is the listed one plus the residual
image at the place, divided by the primary beam. The restored image has both together:
:func:`~astroviper.processing_functions.image_analysis.image_values_at.image_values_at` reads
it between the pixels.

The image of a simulated sky has a list, too, but its pixels hold the sources as well, each
in the nearest pixel (:func:`nearest_pixels`): a program that does not know the list finds
the whole sky in the pixels. The attribute ``pixels_hold_sources`` of ``POINT_SOURCE_FLUX``
is true then, and a program that takes the exact places has to take the sources out of
their pixels.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import xarray as xr

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    meridian_convergence,
    sin_project,
)
from astroviper.processing_functions.image_analysis.image_values_at import (
    image_values_at,
)
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    STOKES,
    image_reference_direction,
    stokes_labels,
)
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
    set_data_group_roles_xds,
)
from astroviper.utils.io.image_store import (
    imaging_data_variables_and_dims_double_precision,
)

_ROLES = ("point_source_flux", "point_source_ra_dec")
# Of a cell. The rounding of the directions of a source is far smaller: it does not choose
# between two pixels, on any computer.
_MIDDLE_OF_TWO_PIXELS = 1e-6


class PointSources(NamedTuple):
    """The listed point sources of one channel."""

    #: ``[n_source, 4]``, Jy, the Stokes parameters I, Q, U and V of the sky, Q and U
    #: relative to north at the source. One that the image does not have is 0, as on its
    #: pixels: Q or U without the other one is 0 relative to the axis ``m`` of the image, or
    #: relative to north in a simulated sky, whose pixels refer to north.
    flux: np.ndarray
    #: ``[n_source, 2]``, rad.
    ra_dec: np.ndarray


def make_point_source_list(
    img_xds: xr.Dataset,
    max_point_sources: int,
    image_data_group_in_name: str = "residual",
    image_data_group_out_name: str = "model",
) -> None:
    """Give the sky model of an image an empty list of point sources.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Flat noise image of the imager with beam models. Changed in place: it gets both
        variables of the list, for each of its channels, and a sky model of zeros if it has
        none. A list that is there already is replaced.
    max_point_sources : int
        Length of the list.
    image_data_group_in_name, image_data_group_out_name : str, optional
        Data groups of the residual image and of the sky model.

    Raises
    ------
    ValueError
        If ``max_point_sources`` is below 1, or if the residual image is not the sky times
        the primary beam: without beam models nothing would predict the listed sources. Also
        without Stokes I, where the sources are found, or if another sky model of the image
        has a list: an image holds one.
    """
    if max_point_sources < 1:
        raise ValueError(
            f"max_point_sources must be at least 1 for a list, got {max_point_sources}."
        )
    data_groups = img_xds.attrs["data_groups"]
    residual_name = data_groups[image_data_group_in_name]["sky"]
    convention = img_xds[residual_name].attrs.get("sky_convention")
    if convention != "flat_noise":
        raise ValueError(
            "A list of point sources needs beam_models: the attribute sky_convention of "
            f"{residual_name} must be 'flat_noise', got {convention!r}."
        )
    labels = stokes_labels(img_xds.polarization.values)
    if "I" not in labels:
        raise ValueError(f"A list of point sources needs Stokes I, got {labels}.")
    for name in data_groups:
        if name != image_data_group_out_name and has_point_source_list(img_xds, name):
            raise ValueError(
                f"The sky model {image_data_group_out_name!r} can have no list of point "
                f"sources, because that of {name!r} is in the image."
            )
    if "sky" not in data_groups.get(image_data_group_out_name, {}):
        _, model_group = create_data_groups_in_and_out(
            img_xds,
            data_group_in_name=image_data_group_in_name,
            data_group_out_name=image_data_group_out_name,
            data_group_out_modified={"sky": "SKY_MODEL"},
            overwrite=True,
        )
        img_xds[model_group["sky"]] = xr.zeros_like(img_xds[residual_name])
        modify_data_groups_xds(
            img_xds,
            image_data_group_out_name,
            model_group,
            description="Created model.",
        )
    n_time, n_frequency = (img_xds.sizes[dim] for dim in ("time", "frequency"))
    _put_list_into_image(
        img_xds,
        image_data_group_out_name,
        np.full((n_time, n_frequency, len(labels), max_point_sources), np.nan),
        np.full((n_time, n_frequency, max_point_sources, 2), np.nan),
    )


def add_simulated_point_sources(
    img_xds: xr.Dataset,
    flux: np.ndarray,
    ra_dec: np.ndarray,
    image_data_group_name: str = "base",
) -> None:
    """Give the image of a simulated sky the list of the point sources that its pixels hold.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image in Stokes parameters. Changed in place: it gets both variables of the list.
    flux : numpy.ndarray, [n_frequency, n_stokes, n_source], Jy
        In the Stokes planes of the image.
    ra_dec : numpy.ndarray, [n_source, 2], rad
        Right ascension and declination in the frame of the image, for all channels.
    image_data_group_name : str, optional
        Data group of the sky.
    """
    ra_dec = np.broadcast_to(ra_dec, (len(flux), *ra_dec.shape))
    _put_list_into_image(
        img_xds,
        image_data_group_name,
        np.array(flux[None], dtype=np.float64),
        np.array(ra_dec[None], dtype=np.float64),
        pixels_hold_sources=True,
    )


def has_point_source_list(
    img_xds: xr.Dataset, image_data_group_name: str = "model"
) -> bool:
    """Whether the sky model of an image has a list of point sources."""
    data_group = img_xds.attrs["data_groups"].get(image_data_group_name, {})
    return "point_source_flux" in data_group


def data_group_of_point_sources(img_xds: xr.Dataset, sky: str = "SKY") -> str | None:
    """The data group of a sky that has a list of point sources, ``None`` without one.

    Parameters
    ----------
    img_xds : xarray.Dataset
    sky : str, optional
        The variable of the sky, the role ``sky`` of the data group.
    """
    for name, data_group in img_xds.attrs.get("data_groups", {}).items():
        if data_group.get("sky") == sky and has_point_source_list(img_xds, name):
            return name
    return None


def pixels_hold_point_sources(
    img_xds: xr.Dataset, image_data_group_name: str = "model"
) -> bool:
    """Whether the pixels of a sky model hold its listed point sources, too, as those of a
    simulated sky."""
    if not has_point_source_list(img_xds, image_data_group_name):
        return False
    name = img_xds.attrs["data_groups"][image_data_group_name]["point_source_flux"]
    return bool(img_xds[name].attrs.get("pixels_hold_sources", False))


def point_sources_of_channel(
    img_xds: xr.Dataset,
    channel: tuple[int, int],
    image_data_group_name: str = "model",
) -> PointSources:
    """The listed point sources of a channel.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image in Stokes parameters.
    channel : tuple of int
        The numbers of its time and of its frequency.
    image_data_group_name : str, optional
        Data group of the sky model.

    Returns
    -------
    PointSources
        New arrays, without the unused places. They are empty if the image has no list.

    Raises
    ------
    ValueError
        If the flux or the place of a source is not finite, or if the image has planes that
        are not Stokes parameters.
    """
    if not has_point_source_list(img_xds, image_data_group_name):
        return PointSources(np.empty((0, 4)), np.empty((0, 2)))
    of_planes, ra_dec = _views_of_channel(img_xds, channel, image_data_group_name)
    values = np.concatenate([of_planes, ra_dec], axis=1)
    is_used = ~np.isnan(values).all(axis=1)
    not_finite = np.flatnonzero(is_used & ~np.isfinite(values).all(axis=1))
    if not_finite.size:
        raise ValueError(
            "The flux or the place of a listed point source is not finite in channel "
            f"{channel} (time, frequency), at the places {not_finite.tolist()} of the list."
        )
    flux, ra_dec = np.zeros((np.count_nonzero(is_used), len(STOKES))), ra_dec[is_used]
    planes = _planes_of_image(img_xds)
    flux[:, planes] = of_planes[is_used]
    q, u = STOKES.index("Q"), STOKES.index("U")
    has_one = (q in planes) != (u in planes)
    if has_one and not pixels_hold_point_sources(img_xds, image_data_group_name):
        # The other one is 0 relative to the axis m, and so not 0 relative to north.
        center, _ = image_reference_direction(img_xds)
        ratio = np.tan(2.0 * meridian_convergence(center, ra_dec))
        if q in planes:
            flux[:, u] = flux[:, q] * ratio
        else:
            flux[:, q] = -flux[:, u] * ratio
    return PointSources(flux, ra_dec)


def set_point_sources_of_channel(
    img_xds: xr.Dataset,
    channel: tuple[int, int],
    point_sources: PointSources,
    image_data_group_name: str = "model",
) -> None:
    """Write the point sources of a channel into the list of an image.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image in Stokes parameters with a list (:func:`make_point_source_list`). Changed in
        place: the list of the channel holds these sources, in their order, and no others.
        A Stokes parameter that the image does not have is not kept.
    channel : tuple of int
        The numbers of its time and of its frequency.
    point_sources : PointSources
    image_data_group_name : str, optional
        Data group of the sky model.

    Raises
    ------
    ValueError
        For more sources than the list has places.
    """
    n_source, length = len(point_sources.flux), img_xds.sizes["point_source"]
    if n_source > length:
        raise ValueError(
            f"The list has places for {length} point sources, got {n_source}."
        )
    of_planes, ra_dec = _views_of_channel(img_xds, channel, image_data_group_name)
    of_planes[:n_source] = point_sources.flux[:, _planes_of_image(img_xds)]
    ra_dec[:n_source] = point_sources.ra_dec
    of_planes[n_source:], ra_dec[n_source:] = np.nan, np.nan


def point_sources_in_image(
    point_sources: PointSources,
    img_xds: xr.Dataset,
    channel: tuple[int, int],
    image_data_group_name: str = "residual",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where point sources lie in an image, and what its planes have of them.

    Parameters
    ----------
    point_sources : PointSources
    img_xds : xarray.Dataset
        Image in Stokes parameters, with Q and U relative to its axis ``m``.
    channel : tuple of int
        The numbers of its time and of its frequency.
    image_data_group_name : str, optional
        Data group with the primary beam.

    Returns
    -------
    places : numpy.ndarray, [n_source, 2], rad
        Direction cosines ``l`` and ``m``.
    flux : numpy.ndarray, [n_source, n_polarization], Jy
        Flux density in each plane of the image, with Q and U relative to its axis ``m``. It
        is that of the sky, not times the primary beam.
    primary_beam : numpy.ndarray, [n_source]
        The primary beam at the exact place, not at the next pixel. NaN outside of the image.
    """
    center, _ = image_reference_direction(img_xds)
    places = sin_project(center, point_sources.ra_dec)
    flux = turn_point_source_flux(point_sources, center, to_north=False)
    name = img_xds.attrs["data_groups"][image_data_group_name]["primary_beam"]
    # It is the same in all polarization planes.
    where = dict(zip(("time", "frequency"), channel, strict=True), polarization=0)
    primary_beam = img_xds[name].isel(where).transpose("l", "m").values
    of_sources = image_values_at(
        primary_beam, img_xds.l.values, img_xds.m.values, places
    )
    return places, flux[:, _planes_of_image(img_xds)], of_sources


def point_source_flux_by_sign(
    img_xds: xr.Dataset,
    image_data_group_in_name: str = "residual",
    image_data_group_out_name: str = "model",
) -> tuple[np.ndarray, np.ndarray]:
    """The flux of the listed point sources in the units of the pixels of the sky model.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Flat noise image of the imager with beam models.
    image_data_group_in_name, image_data_group_out_name : str, optional
        Data groups of the residual image, with the primary beam, and of the sky model.

    Returns
    -------
    positive, negative : numpy.ndarray, [time, frequency, polarization], Jy
        In each plane the sums of the positive and of the negative flux densities, times the
        primary beam at the exact places. They are 0 without a list.
    """
    sizes = [img_xds.sizes[dim] for dim in ("time", "frequency", "polarization")]
    positive, negative = np.zeros((2, *sizes))
    if has_point_source_list(img_xds, image_data_group_out_name):
        for channel in np.ndindex(*sizes[:2]):
            listed = point_sources_of_channel(
                img_xds, channel, image_data_group_out_name
            )
            _, flux, primary_beam = point_sources_in_image(
                listed, img_xds, channel, image_data_group_in_name
            )
            flux *= np.nan_to_num(primary_beam)[:, None]
            positive[channel] = np.maximum(flux, 0.0).sum(axis=0)
            negative[channel] = np.minimum(flux, 0.0).sum(axis=0)
    return positive, negative


def turn_point_source_flux(
    point_sources: PointSources, reference_direction: np.ndarray, to_north: bool
) -> np.ndarray:
    """Turn Q and U of point sources between north and the axis ``m`` of an image.

    During the imaging cycles Q and U of an image refer to its axis ``m``, carried from the
    tangent point along the great circle to the source
    (:mod:`~astroviper.processing_functions.visibility_prediction.image_point_sources`).

    Parameters
    ----------
    point_sources : PointSources
        Q and U of ``flux`` refer to the axis ``m`` with ``to_north``, else to north.
    reference_direction : numpy.ndarray, [2], rad
        Right ascension and declination of the tangent point.
    to_north : bool

    Returns
    -------
    numpy.ndarray, [n_source, 4], Jy
        A new array, with Q and U relative to north with ``to_north``, else to the axis.
    """
    flux = point_sources.flux.copy()
    turn = 2.0 * meridian_convergence(reference_direction, point_sources.ra_dec)
    linear = (flux[:, 1] + 1j * flux[:, 2]) * np.exp(
        1j * turn if to_north else -1j * turn
    )
    flux[:, 1], flux[:, 2] = linear.real, linear.imag
    return flux


def nearest_pixels(
    l: np.ndarray,  # noqa: E741
    m: np.ndarray,
    places: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The pixels of an image that are nearest to some places.

    Parameters
    ----------
    l, m : numpy.ndarray, [n_l], [n_m]
        Coordinates of the pixels, evenly spaced, at least two.
    places : numpy.ndarray, [n_place, 2]
        ``l`` and ``m`` of the places.

    Returns
    -------
    pixels : numpy.ndarray of int, [n_place, 2]
        The numbers along ``l`` and ``m``. A place in the middle of two pixels has the
        first one.
    is_inside : numpy.ndarray of bool, [n_place]
        False for a place that is more than half a pixel outside of the centres of the
        first and the last pixels. Its pixel is the nearest one, too.
    """
    pixels = np.empty(np.shape(places), dtype=np.int64)
    is_inside = np.ones(len(places), dtype=bool)
    for axis, (centers, place) in enumerate(
        zip((l, m), np.transpose(places), strict=True)
    ):
        step = centers[1] - centers[0]
        before = np.floor((place - centers[0]) / step)
        both = np.clip([before, before + 1.0], 0, len(centers) - 1).astype(np.int64)
        distance = np.abs(centers[both] - place) / abs(step)
        is_first = distance[0] <= distance[1] + _MIDDLE_OF_TWO_PIXELS
        pixels[:, axis] = np.where(is_first, *both)
        first, last = np.sort(centers[[0, -1]])
        half = 0.5 * abs(step)
        is_inside &= (place >= first - half) & (place <= last + half)
    return pixels, is_inside


def _put_list_into_image(img_xds, image_data_group_name, flux, ra_dec, **of_flux):
    """Put both variables of a list into an image, in the place of an older list, and their
    roles into a data group. ``of_flux`` are more attributes of the flux densities."""
    _, frame = image_reference_direction(img_xds)
    names = {}
    of_list = {}
    for role, values, more in zip(
        _ROLES, (flux, ra_dec), (of_flux, {"frame": frame}), strict=True
    ):
        definition = imaging_data_variables_and_dims_double_precision[role]
        names[role] = definition["name"]
        of_list[names[role]] = xr.DataArray(
            values, dims=definition["dims"], attrs={**definition["attrs"], **more}
        )
    # A list of another length cannot take its place while one of the two is there.
    for name in set(of_list) & set(img_xds.data_vars):
        del img_xds[name]
    for name, values in of_list.items():
        img_xds[name] = values
    img_xds.coords["sky_dir_label"] = ["ra", "dec"]
    set_data_group_roles_xds(img_xds, image_data_group_name, names)


def _planes_of_image(img_xds):
    """For each polarization plane of an image the column of its Stokes parameter."""
    return [STOKES.index(label) for label in stokes_labels(img_xds.polarization.values)]


def _views_of_channel(img_xds, channel, image_data_group_name):
    """The list of a channel as it is in the image: ``[point_source, polarization]`` and
    ``[point_source, sky_dir_label]``."""
    data_group = img_xds.attrs["data_groups"][image_data_group_name]
    return tuple(
        img_xds[data_group[role]]
        .isel(dict(zip(("time", "frequency"), channel, strict=True)))
        .transpose("point_source", ...)
        .values
        for role in _ROLES
    )
