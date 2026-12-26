"""How much of the last change of the sky model is taken.

A model update works with a few point spread functions, but with ``beam_models`` each source
has its own. So its change of the sky model can be too long, most of all where the emission
is extended, and with whole changes the residual can grow from cycle to cycle. The residual
images before and after the change tell which part of it is the best.

The sky model is its pixels and its listed point sources
(:mod:`~astroviper.processing_functions.visibility_prediction.point_source_list`).
"""

import numpy as np

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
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
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    PointSources,
    point_sources_of_channel,
    set_point_sources_of_channel,
    turn_point_source_flux,
)

_PLANE_DIMS = ("time", "frequency", "polarization", "l", "m")

# From this best part on a change stays whole. It then lowers the weighted sum of the squared
# residual visibilities by at least 89 % of what the best part would.
_SMALLEST_BEST_PART_OF_A_WHOLE_CHANGE = 0.75


def remember_model_step(
    img_xds,
    image_data_group_model_name="model",
    image_data_group_residual_name="residual",
):
    """Keep what :func:`take_model_step` needs of the images before a model update.

    The model update changes both images in place, and the residual update that follows it
    makes a new residual image.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image with a flat noise residual image and, after the first model update, a sky
        model.
    image_data_group_model_name, image_data_group_residual_name : str, optional
        Data groups whose ``sky`` is the sky model and the residual image.

    Returns
    -------
    dict
        ``"residual"``, a copy of the residual image, ``[n_time, n_frequency,
        n_polarization, n_l, n_m]``; ``"model"``, for the index of each plane the pixels
        of the sky model that are not zero, as indices into the flat plane, and their values;
        and ``"point_sources"``, for each channel ``(time, frequency)`` its listed point
        sources.
    """
    data_groups = img_xds.attrs["data_groups"]
    residual = image_planes(img_xds, data_groups[image_data_group_residual_name])
    pixels_and_values = {}
    for plane in np.ndindex(residual.shape[:3]):
        pixels, values = np.empty(0, dtype=int), np.empty(0)
        if image_data_group_model_name in data_groups:
            model = image_planes(img_xds, data_groups[image_data_group_model_name])[
                plane
            ]
            pixels = np.flatnonzero(model)
            values = model.flat[pixels]
        pixels_and_values[plane] = pixels, values
    return {
        "residual": residual.copy(),
        "model": pixels_and_values,
        "point_sources": {
            channel: point_sources_of_channel(
                img_xds, channel, image_data_group_model_name
            )
            for channel in np.ndindex(residual.shape[:2])
        },
    }


def find_changed_planes(img_xds, previous, image_data_group_model_name="model"):
    """Which planes of the sky model a model update has changed.

    A deconvolver can find components and change nothing: a component that is smaller than
    the rounding of its pixel is lost.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image directly after the model update.
    previous : dict
        From :func:`remember_model_step`, before it.
    image_data_group_model_name : str, optional
        Data group whose ``sky`` is the sky model.

    Returns
    -------
    numpy.ndarray of bool, [n_time, n_frequency, n_polarization]
    """
    data_group = img_xds.attrs["data_groups"][image_data_group_model_name]
    models = image_planes(img_xds, data_group)
    has_changed = np.ones(models.shape[:3], dtype=bool)
    for plane, (old_pixels, old_values) in previous["model"].items():
        pixels = np.flatnonzero(models[plane])
        has_changed[plane] = not (
            np.array_equal(pixels, old_pixels)
            and np.array_equal(models[plane].flat[pixels], old_values)
        )
    return has_changed


def take_model_step(
    img_xds,
    previous,
    image_data_group_model_name="model",
    image_data_group_residual_name="residual",
):
    """Shorten the last change of the sky model where it was too long.

    Along a change ``d`` of the sky model, the weighted sum of the squared residual
    visibilities is a parabola. The flat noise residual image ``r`` is its negative slope for
    the values of the sky model, up to one factor. So ``b_0 = sum d r`` over the pixels tells
    the slope before the change, and ``b_1``, with the residual image after it, the slope
    there. The best part of the change is ``b_0 / (b_0 - b_1)``. A listed point source adds
    its flux behind the primary beam times the residual, both at its exact place: the new
    list counts with the sign ``+`` and the old one with ``-``.

    Each plane (time, frequency, polarization) is judged alone:

    - A change of which at least 0.75 is useful stays as it is, without any rounding. No
      change is made longer.
    - Of another one the best part stays. The sky model and the residual image become the ones
      from before and after the change, mixed in this proportion: the residual image is linear
      in the sky model, so nothing is predicted or gridded again. A listed source that is in
      both lists, less than a pixel apart, stays one source: its flux and its place are
      between the old and the new ones. Another one has this part of its new flux, or the
      rest of its old one.
    - If no part is useful (``b_0 <= 0``), the plane gets its old sky model and residual image
      back. The next model update would propose the same change, so the caller must stop the
      plane.

    The mixture is exact if all polarization planes keep the same part. Else it lacks the
    leakage between the planes that goes with the difference of their parts. In tests this
    was less than 1 per cent of the largest value of the mixed image in Stokes I, but up to
    half of it in Q, U and V, where the leakage comes from a brighter I. The next residual
    update is right again. Each plane keeps its own part all the same: one part for all of
    them would hide a plane that grows behind Stokes I. The model and the residual
    visibilities stay those of the whole change.

    A listed source that has moved by ``x`` beam widths is mixed with an error, too: below
    ``x ** 2`` of its flux and, in planes that keep another part than the brightest one of
    the source, below ``1.5 x`` of their flux.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image after a model update and the residual update that followed it. Changed in place:
        the sky model and the residual image of the planes whose change was too long. If the
        listed sources of both lists do not fit into the list, the faintest are left out:
        the next residual image shows them again.
    previous : dict
        From :func:`remember_model_step`, before the model update.
    image_data_group_model_name, image_data_group_residual_name : str, optional
        Data groups whose ``sky`` is the sky model and the residual image.

    Returns
    -------
    part : numpy.ndarray, [n_time, n_frequency, n_polarization]
        The part of the change that each plane has kept: 1 for the whole change, also where
        there was none, and 0 where no part of it was useful.
    excess : numpy.ndarray, [n_time, n_frequency, n_polarization]
        How much larger the weighted sum of the squared residual visibilities is with the
        whole change than with this part, times the square of the noise (Jy/beam) that the
        weights give the plane: 0 for a whole change.
    """
    data_groups = img_xds.attrs["data_groups"]
    models = image_planes(img_xds, data_groups[image_data_group_model_name])
    residuals = image_planes(img_xds, data_groups[image_data_group_residual_name])
    part, excess = np.ones(models.shape[:3]), np.zeros(models.shape[:3])
    b_0_of_list, b_1_of_list = _slopes_of_point_sources(
        img_xds,
        previous,
        image_data_group_model_name,
        image_data_group_residual_name,
    )
    for plane in np.ndindex(part.shape):
        model, residual = models[plane], residuals[plane]
        old_residual = previous["residual"][plane]
        old_pixels, old_values = previous["model"][plane]
        # The pixels with flux before or after the change, sorted.
        pixels = np.union1d(old_pixels, np.flatnonzero(model))
        old_model = np.zeros(pixels.size)
        old_model[np.searchsorted(pixels, old_pixels)] = old_values
        change = model.flat[pixels] - old_model
        b_0 = np.sum(change * old_residual.flat[pixels]) + b_0_of_list[plane]
        b_1 = np.sum(change * residual.flat[pixels]) + b_1_of_list[plane]
        kept = _part_to_keep(b_0, b_1)
        if kept == 0.0:
            model.flat[pixels] = old_model
            residual[...] = old_residual
        elif kept < 1.0:
            model.flat[pixels] = old_model + kept * change
            residual *= kept
            residual += (1.0 - kept) * old_residual
        if kept < 1.0:
            # The integral of the slope from the part to the whole change.
            excess[plane] = (kept - 1.0) * ((1.0 - kept) * b_0 + (1.0 + kept) * b_1)
        part[plane] = kept
    for channel, old in previous["point_sources"].items():
        new = point_sources_of_channel(img_xds, channel, image_data_group_model_name)
        if np.any(part[channel] < 1.0) and not _are_equal(old, new):
            mixed = (
                _mix_point_sources(old, new, part[channel], img_xds)
                if np.any(part[channel] > 0.0)
                else old
            )
            set_point_sources_of_channel(
                img_xds, channel, mixed, image_data_group_model_name
            )
    return part, excess


def _part_to_keep(b_0, b_1):
    """The part of a change to keep, from ``b_0`` before and ``b_1`` after it."""
    if not np.isfinite(b_0 + b_1):
        return 0.0
    if b_1 >= 0.0:
        return 1.0
    if b_0 <= 0.0:
        return 0.0
    best = float(b_0 / (b_0 - b_1))
    return best if best < _SMALLEST_BEST_PART_OF_A_WHOLE_CHANGE else 1.0


def _are_equal(old, new):
    """Whether two lists of point sources have the same values, in the same order."""
    return all(map(np.array_equal, old, new))


def _slopes_of_point_sources(
    img_xds, previous, image_data_group_model_name, image_data_group_residual_name
):
    """What the change of the listed point sources adds to ``b_0`` and ``b_1`` of each plane,
    ``[2, n_time, n_frequency, n_polarization]``. A source outside of the image adds
    nothing."""
    residual_group = img_xds.attrs["data_groups"][image_data_group_residual_name]
    residuals = previous["residual"], image_planes(img_xds, residual_group)
    slopes = np.zeros((2, *residuals[0].shape[:3]))
    for channel, old in previous["point_sources"].items():
        new = point_sources_of_channel(img_xds, channel, image_data_group_model_name)
        if _are_equal(old, new):
            continue
        l, m = img_xds.l.values, img_xds.m.values  # noqa: E741
        center, _ = image_reference_direction(img_xds)
        stokes = [
            STOKES.index(label) for label in stokes_labels(img_xds.polarization.values)
        ]
        # The primary beam is the same in all polarization planes.
        primary_beam = image_planes(img_xds, {"sky": residual_group["primary_beam"]})[
            channel
        ][0]
        for sign, sources in ((-1.0, old), (1.0, new)):
            places = sin_project(center, sources.ra_dec)
            beam = image_values_at(primary_beam, l, m, places)
            in_image = ~np.isnan(beam)
            # The residual refers to the axes of the image.
            flux = turn_point_source_flux(sources, center, to_north=False)[:, stokes]
            flux = sign * beam[in_image, None] * flux[in_image]
            for slope, residual in zip(slopes, residuals, strict=True):
                values = image_values_at(residual[channel], l, m, places[in_image])
                slope[channel] += np.sum(flux * values, axis=0)
    return slopes


def _mix_point_sources(old, new, part, img_xds):
    """The listed point sources of a channel with a part of their change.

    Parameters
    ----------
    old, new : PointSources
        The lists before and after the change.
    part : numpy.ndarray, [n_polarization]
        Of each plane of ``img_xds``, whose planes refer to its axes.

    Returns
    -------
    PointSources
        The brightest first, and not more than the list has places.
    """
    center, _ = image_reference_direction(img_xds)
    part_of = dict(zip(stokes_labels(img_xds.polarization.values), part, strict=True))
    # Q and U turn into each other: if the image has one of them, both keep its part.
    part_of_linear = part_of.get("Q", part_of.get("U", 1.0))
    part = np.array([part_of.get(name, part_of_linear) for name in STOKES])
    flux = turn_point_source_flux(new, center, to_north=False) * part
    old_flux = turn_point_source_flux(old, center, to_north=False) * (1.0 - part)
    ra_dec = new.ra_dec.copy()
    place, old_place = (sin_project(center, values.ra_dec) for values in (new, old))
    pixel = abs(img_xds.l.values[1] - img_xds.l.values[0])
    only_old = np.ones(len(old_flux), dtype=bool)
    distance = np.linalg.norm(place[:, None] - old_place, axis=-1)
    while distance.size and distance.min() < pixel:
        i, j = np.unravel_index(distance.argmin(), distance.shape)
        # The mean of both places, weighted with their brightest flux, has the first moment
        # of the two sources.
        plane = np.argmax(np.abs(flux[i]) + np.abs(old_flux[j]))
        weight, old_weight = abs(flux[i, plane]), abs(old_flux[j, plane])
        if old_weight > 0.0 and distance[i, j] > 0.0:
            shift = old_weight / (weight + old_weight) * (old_place[j] - place[i])
            ra_dec[i] = inverse_sin_project(center, place[i] + shift)
        flux[i] += old_flux[j]
        only_old[j] = False
        distance[i], distance[:, j] = np.inf, np.inf
    mixed = PointSources(
        np.concatenate([flux, old_flux[only_old]]),
        np.concatenate([ra_dec, old.ra_dec[only_old]]),
    )
    brightness = np.abs(mixed.flux).max(axis=1)
    order = np.argsort(-brightness, kind="stable")[: img_xds.sizes["point_source"]]
    order = order[brightness[order] > 0.0]
    flux = turn_point_source_flux(mixed, center, to_north=True)
    return PointSources(flux[order], mixed.ra_dec[order])


def image_planes(img_xds, data_group):
    """The ``sky`` of a data group as an array with the dimensions of the planes first."""
    return img_xds[data_group["sky"]].transpose(*_PLANE_DIMS).values
