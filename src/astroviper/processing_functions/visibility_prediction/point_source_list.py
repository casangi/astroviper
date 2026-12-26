"""The list of the point sources of a sky model that do not lie on its pixels.

A source between the pixels needs hundreds of components of both signs in an image. In the
list it is one source at its exact place. The sky model of an image can have such a list for
each channel, beside its pixels:

- ``POINT_SOURCE_FLUX`` ``[time, frequency, polarization, point_source]``, Jy: the flux
  densities of the sky itself, not times the primary beam, in Stokes parameters with Q and U
  relative to north at the source;
- ``POINT_SOURCE_RA_DEC`` ``[time, frequency, point_source, sky_dir_label]``, rad: right
  ascension and declination in the frame of the image.

Both are float64. An unused place of the list is NaN in both. Their roles in the data group
of the sky model are ``point_source_flux`` and ``point_source_ra_dec``.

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

from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    STOKES,
    image_reference_direction,
    stokes_labels,
)
from astroviper.utils.data_group_tools import set_data_group_roles_xds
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
    #: relative to north at the source. One that the image does not have is 0.
    flux: np.ndarray
    #: ``[n_source, 2]``, rad.
    ra_dec: np.ndarray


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
    _, frame = image_reference_direction(img_xds)
    values = {
        "point_source_flux": flux,
        "point_source_ra_dec": np.broadcast_to(ra_dec, (len(flux), *ra_dec.shape)),
    }
    more = {
        "point_source_flux": {"pixels_hold_sources": True},
        "point_source_ra_dec": {"frame": frame},
    }
    names = {}
    for role in _ROLES:
        definition = imaging_data_variables_and_dims_double_precision[role]
        names[role] = definition["name"]
        img_xds[names[role]] = xr.DataArray(
            np.array(values[role][None], dtype=np.float64),
            dims=definition["dims"],
            attrs={**definition["attrs"], **more[role]},
        )
    img_xds.coords["sky_dir_label"] = ["ra", "dec"]
    set_data_group_roles_xds(img_xds, image_data_group_name, names)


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
    flux = np.zeros((np.count_nonzero(is_used), len(STOKES)))
    flux[:, _planes_of_image(img_xds)] = of_planes[is_used]
    return PointSources(flux, ra_dec[is_used])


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
