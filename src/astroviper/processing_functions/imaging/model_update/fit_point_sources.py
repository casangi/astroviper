"""Fit the point sources that a sky model has between its pixels.

Components on pixels describe a source between them only with many places and both signs, and
the restored image keeps an error of up to some per cent of its flux. So the sky model of an
imager with ``beam_models`` has a list of point sources beside its image
(:mod:`~astroviper.processing_functions.visibility_prediction.point_source_list`). Each model
update fits them to the residual image first, and the deconvolver gets what is left:

1. Flux and place of all listed sources of a channel are fitted together to Stokes I, because
   each of them lies in the sidelobes of the others.
2. An even emission around a source is not a part of its flux. It is taken from a ring around
   the source.
3. The brightest peaks of what is left that look like a point source are new sources. So are
   components on the pixels that stand alone, if they and what is left there look like one.
   Then all sources are fitted again, until there is no new one.
4. The flux in the other Stokes planes is fitted at the places from Stokes I.

The unknowns of a source are the change of its flux ``f`` and the moment ``f s``, with the
step ``s`` of its place. The residual image and its two derivatives at the place of a source
are then sums over the sources of the PSF and its derivatives there, times these unknowns.

After the model update the residual image is made anew from the visibilities, with the exact
places and the primary beam of each antenna there. So an error of the fit costs a part of the
next model update, and a source that was listed by mistake loses its flux again.

The PSF of a source is not quite that of its image or region, most of all where the beams of
some antennas have ended. The fit then leaves false peaks all over the image, which go away
with the next model updates. The deconvolver must not take them for emission, because false
components beside a source hold up its fit. How large they can be is seen in the listed
sources: with the right PSF the last model update has left nothing to correct in their flux
and in their places.
"""

from threading import Lock
from typing import NamedTuple

import numpy as np
from scipy.ndimage import convolve1d

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
)
from astroviper.processing_functions.image_analysis.image_statistics import (
    SCAN_BLOCK_ELEMENTS,
    plane_extrema,
)
from astroviper.processing_functions.image_analysis.image_values_at import (
    image_derivatives_at,
    image_values_at,
    pixels_of_place,
)
from astroviper.processing_functions.imaging.model_update.model_update_levels import (
    look_for_point_sources,
    make_ring,
    pixels_to_widths,
    smallest_fall,
)
from astroviper.processing_functions.imaging.model_update.subtract_response import (
    slices,
)
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    STOKES,
    image_reference_direction,
    stokes_labels,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    PointSources,
    has_point_source_list,
    make_point_source_list,
    point_sources_in_image,
    point_sources_of_channel,
    set_point_sources_of_channel,
    turn_point_source_flux,
)

# A new source is at least this far from the listed ones, in widths of the clean beam. What
# the sky model has on pixels within this distance of a new source becomes a part of it.
_SMALLEST_DISTANCE = 0.7
# A new source is brighter than this number of times the most negative residual. The sidelobes
# of what the fit cannot describe, like extended emission, have both signs and are not sources.
_SMALLEST_PEAK = 1.5
# The false peaks that the fit leaves are at most this number of times as high as the most
# negative residual. If one source is 10^4 times as bright as the others, it is up to 2.2 times.
_LARGEST_FALSE_PEAK = 2.5
# A component on the pixels can be a source of its own if it stands alone: if the sky model
# has hardly any flux from _SMALLEST_DISTANCE to this distance around it, in widths of the
# clean beam. That is as far as the rings reach which tell extended emission (_WIDE_RING).
_FARTHEST_NEIGHBOUR = 1.5
# This part of the flux within _SMALLEST_DISTANCE is hardly any. After eight model updates the
# components of point sources between the pixels have up to 0.2, those of a source as wide as
# the clean beam 0.3 and more.
_LARGEST_NEIGHBOURS = 0.2
# Of two listed sources that came closer to each other than this, the fainter one leaves the
# list: the residual image hardly tells them apart.
_SMALLEST_DISTANCE_OF_LISTED = 0.5
# Largest distance of a source from its place before the model update, in pixels. The
# equations of the fit are those of a small step.
_LARGEST_STEP = 0.5
# Largest distance of a source from the centres of the outer pixels to the outside, in pixels.
# Half a pixel beyond them is the end of the image (image_values_at).
_LARGEST_OVERHANG = 0.499
# Largest number of rounds of the fit of flux and place. It ends before, once the response of
# no source changes by more than this part of threshold_per_cycle.
_N_ROUND = 8
_SMALLEST_CHANGE = 1e-3
# A new source must keep this part of threshold_per_cycle as its flux in the fit with all the
# others, and a listed one this part of the threshold. Else it was a sidelobe.
_SMALLEST_FLUX = 0.5
# A change of a source is subtracted from the residual image where the sidelobes of its PSF
# make more of it than this part of threshold_per_cycle.
_LEFT_OUT = 0.03
# A thread subtracts a source from so many rows and columns of the image at a time.
_N_ROW, _N_COLUMN = 128, 1024
# The second ring around a source, in widths of the clean beam: outside of a source that is
# narrower than the beam. The even emission in the first ring (make_ring) may exceed that in
# the second one by these parts of the fitted flux and of threshold_per_cycle.
_WIDE_RING = (0.9, 1.5)
_LARGEST_EXTENT = 0.05
_LARGEST_EXTENT_OF_LEVEL = 0.15
# A candidate for a new source is brighter than all pixels up to so many beside it.
_BESIDE = 2
# The quick test of all candidates is weaker by this part than that of one, more than the
# rounding.
_WEAKER = 1e-6
# The list has made progress in a plane if a source changed by more than this part of
# threshold_per_cycle.
_SMALLEST_PROGRESS = 0.01
# The steepest slope of a clean beam with the peak 1 and the width 1.
_STEEPEST_SLOPE = 1.43
# OpenBLAS built with OpenMP returns wrong results when threads of one process call it at
# once (node tasks of a threaded scheduler): one call at a time.
_LINEAR_ALGEBRA_LOCK = Lock()


class _Sources(NamedTuple):
    """Point sources of a channel in the units of its residual image."""

    #: ``[n_source, 2]``, places along ``l`` and ``m`` in pixels.
    place: np.ndarray
    #: ``[n_source, n_plane]``, Jy: the flux behind the primary beam.
    flux: np.ndarray


class _Channel(NamedTuple):
    """What all steps of the fit need to know about a channel."""

    #: ``[region, l, m]``, the PSF of each region with its peak of 1 at the pixel ``n // 2``.
    psfs: np.ndarray
    #: ``[square, 4]``, the first pixel of each square and the one after its last along ``l``,
    #: and the same along ``m``.
    squares: np.ndarray
    #: ``[square]``, the region of each square.
    region_of_square: np.ndarray
    #: From the number of a region to the result of :func:`_sidelobes`, as far as it is known.
    sidelobes: dict
    #: The two rings around a source, from :func:`make_ring`.
    ring: tuple
    wide_ring: tuple
    #: From :func:`pixels_to_widths`.
    to_widths: np.ndarray
    #: ``[n, 2]``, the steps from a pixel to all pixels within ``_FARTHEST_NEIGHBOUR``.
    around: np.ndarray
    n_thread: int


def fit_point_sources(
    img_xds,
    residual_cube,
    psf_cube,
    mask_cube,
    threshold_per_cycle,
    is_active,
    deconvolve_params,
    processing_function_threads=1,
    image_data_group_in_name="residual",
    image_data_group_out_name="model",
):
    """Fit the listed point sources of a sky model to the residual image, and find new ones.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Flat noise image in Stokes parameters with Stokes I. Changed in place: the list of
        the sky model, which is made if there is none, and the pixels of the sky model where
        a new source takes the place of components.
    residual_cube : numpy.ndarray, [time, frequency, polarization, l, m]
        The residual image. Changed in place: without what the sources have gained.
    psf_cube : numpy.ndarray, [time, frequency, polarization or 1, l, m]
        PSF with its peak of 1 at the pixel ``n // 2`` of each axis. Not used with
        ``region_psf_xds`` in ``deconvolve_params``.
    mask_cube : numpy.ndarray or None, [time, frequency, polarization, l, m]
        New sources lie in the clean mask of Stokes I; ``None`` for the whole image.
    threshold_per_cycle : numpy.ndarray, [time, frequency, polarization]
        New sources are peaks of Stokes I above this level (Jy/beam).
    is_active : numpy.ndarray of bool, [time, frequency, polarization]
        A plane that has stopped keeps its components and the flux that its sources have
        behind the primary beam. If this is Stokes I, the sources of the channel and their
        places stay the same. A source that leaves the list, because Stokes I has no flux
        there, leaves the stopped planes, too: their residual image gets its flux back.
    deconvolve_params : dict
        Parameters of the model update: ``max_point_sources``, the length of the list,
        ``threshold``, and for a mosaic ``region_psf_xds``.
    processing_function_threads : int, optional
        So many threads subtract the sources from the residual image.
    image_data_group_in_name, image_data_group_out_name : str, optional
        Data groups of the residual image, with the primary beam and the clean beam, and of
        the sky model.

    Returns
    -------
    dict of str to numpy.ndarray, [time, frequency, polarization]
        ``n_listed_point_sources``, the length of the list after the fit;
        ``n_fitted_point_sources``, how many sources the fit has changed in the plane; and
        ``threshold_per_cycle``, the level for the deconvolver: the given one, or a higher
        one that is above the false peaks that the fit has left.

    Raises
    ------
    ValueError
        If the sky model has a list of another length, or can have none
        (:func:`~astroviper.processing_functions.visibility_prediction.point_source_list.make_point_source_list`).

    Notes
    -----
    Of a source in a mosaic the PSF of its region is used, and that of the image otherwise.

    The fit has the PSF between its pixels from splines
    (:func:`~astroviper.processing_functions.image_analysis.image_values_at.image_derivatives_at`).
    With 5 pixels across the narrow axis of the clean beam their errors are below 1e-4 of the
    peak, and with 3 pixels 1e-3. The next model update makes up for them.

    The list of a channel is full when it has ``max_point_sources``. As the level of the model
    updates falls, these are the brightest ones. The others stay on the pixels.

    A source lies in the image, whose end is half a pixel beyond the centres of the outer
    pixels. One that is farther outside stays in the list at the end of the image, with
    errors around it. Strong sources outside of the image belong in ``sky_components``.
    """
    max_point_sources = deconvolve_params["max_point_sources"]
    if not has_point_source_list(img_xds, image_data_group_out_name):
        make_point_source_list(
            img_xds,
            max_point_sources,
            image_data_group_in_name,
            image_data_group_out_name,
        )
    elif img_xds.sizes["point_source"] != max_point_sources:
        raise ValueError(
            f"max_point_sources={max_point_sources} must stay the length of the list of the "
            f"sky model, {img_xds.sizes['point_source']}."
        )
    data_groups = img_xds.attrs["data_groups"]
    group = data_groups[image_data_group_in_name]
    model = img_xds[data_groups[image_data_group_out_name]["sky"]].values
    beams = img_xds[group["beam_fit_params_point_spread_function"]].values
    labels = stokes_labels(img_xds.polarization.values)
    # Stokes I comes first.
    order = sorted(range(len(labels)), key=lambda plane: labels[plane] != "I")
    threshold = np.broadcast_to(deconvolve_params["threshold"], residual_cube.shape[:3])
    n_listed, n_fitted = np.zeros((2, *residual_cube.shape[:3]), dtype=int)
    levels = np.broadcast_to(threshold_per_cycle, residual_cube.shape[:3]).astype(float)
    for channel in np.ndindex(residual_cube.shape[:2]):
        listed = point_sources_of_channel(img_xds, channel, image_data_group_out_name)
        n_listed[channel] = len(listed.flux)
        beam = beams[channel][order[0] % beams.shape[2]]
        if not (is_active[channel].any() and np.min(beam[:2]) > 0):
            continue
        lm, flux, primary_beam = point_sources_in_image(
            listed, img_xds, channel, image_data_group_in_name
        )
        # The fit does not see a source outside of the image.
        in_image = primary_beam > 0.0
        flux *= primary_beam[:, None]
        found, n_changed, level = _fit_channel(
            [residual_cube[channel][plane] for plane in order],
            [model[channel][plane] for plane in order],
            None if mask_cube is None else mask_cube[channel][order[0]],
            _Sources(_to_pixels(img_xds, lm[in_image]), flux[in_image][:, order]),
            levels[channel][order],
            is_active[channel][order],
            _SMALLEST_FLUX * float(threshold[channel][order[0]]),
            img_xds.sizes["point_source"] - np.count_nonzero(~in_image),
            _describe_channel(
                img_xds,
                channel,
                psf_cube,
                beam,
                deconvolve_params.get("region_psf_xds"),
                processing_function_threads,
            ),
        )
        flux = np.zeros((len(found.place), len(labels)))
        flux[:, order] = found.flux
        fitted = _to_sky(
            img_xds, channel, _Sources(found.place, flux), image_data_group_in_name
        )
        if not is_active[channel][order[0]]:
            # Not even their last digits change.
            fitted.flux[:, 0] = listed.flux[in_image, 0]
            fitted.ra_dec[:] = listed.ra_dec[in_image]
        flux, ra_dec = (
            np.concatenate([of_fitted, of_listed[~in_image]])
            for of_fitted, of_listed in zip(fitted, listed, strict=True)
        )
        brightest_first = np.argsort(-np.abs(flux).max(axis=1), kind="stable")
        set_point_sources_of_channel(
            img_xds,
            channel,
            PointSources(flux[brightest_first], ra_dec[brightest_first]),
            image_data_group_out_name,
        )
        n_listed[channel] = len(flux)
        n_fitted[channel][order], levels[channel][order] = n_changed, level
    return {
        "n_listed_point_sources": n_listed,
        "n_fitted_point_sources": n_fitted,
        "threshold_per_cycle": levels,
    }


def _cell_of(img_xds):
    """The step of ``l`` and ``m`` from one pixel to the next, with its sign."""
    return np.array([np.diff(img_xds[axis].values[:2]).item() for axis in ("l", "m")])


def _to_pixels(img_xds, lm):
    """Places ``[n, 2]`` in the direction cosines of an image as pixels from its first one."""
    axes = [img_xds[axis].values for axis in ("l", "m")]
    return (lm - [axis[0] for axis in axes]) / [axis[1] - axis[0] for axis in axes]


def _to_sky(img_xds, channel, sources, image_data_group_name):
    """Sources of a channel with the flux of the true sky: divided by the primary beam at
    their exact place, and with Q and U relative to north."""
    axes = [img_xds[axis].values for axis in ("l", "m")]
    lm = [axis[0] for axis in axes] + sources.place * [
        axis[1] - axis[0] for axis in axes
    ]
    group = img_xds.attrs["data_groups"][image_data_group_name]
    # The primary beam is the same in all polarization planes.
    beam = image_values_at(img_xds[group["primary_beam"]].values[channel][0], *axes, lm)
    is_seen = beam > 0.0
    columns = [
        STOKES.index(label) for label in stokes_labels(img_xds.polarization.values)
    ]
    flux = np.zeros((np.count_nonzero(is_seen), len(STOKES)))
    flux[:, columns] = sources.flux[is_seen] / beam[is_seen, None]
    center, _ = image_reference_direction(img_xds)
    of_axes = PointSources(flux, inverse_sin_project(center, lm[is_seen]))
    return PointSources(
        turn_point_source_flux(of_axes, center, to_north=True), of_axes.ra_dec
    )


def _describe_channel(
    img_xds, channel, psf_cube, beam, region_psf_xds, processing_function_threads
):
    """The :class:`_Channel` of a time and frequency."""
    cell = _cell_of(img_xds)
    if region_psf_xds is None:
        psfs = psf_cube[channel][:1]
        squares = np.array([[0, img_xds.sizes["l"], 0, img_xds.sizes["m"]]])
        region_of_square = np.zeros(1, dtype=int)
    else:
        psfs = region_psf_xds.POINT_SPREAD_FUNCTION.values[channel]
        squares = region_psf_xds.SQUARE_PIXELS.values
        region_of_square = region_psf_xds.REGION_OF_SQUARE.values[channel[1]]
    to_widths = pixels_to_widths(beam, cell)
    n_l, n_m = np.ceil(_FARTHEST_NEIGHBOUR * max(beam[:2]) / np.abs(cell)).astype(int)
    around = np.mgrid[-n_l : n_l + 1, -n_m : n_m + 1].reshape(2, -1).T
    return _Channel(
        psfs,
        squares,
        region_of_square,
        {},
        make_ring(beam, cell),
        make_ring(beam, cell, _WIDE_RING),
        to_widths,
        around[_in_widths(around, to_widths) <= _FARTHEST_NEIGHBOUR],
        max(1, processing_function_threads),
    )


def _fit_channel(
    residual, model, mask, listed, levels, is_active, smallest_flux, length, channel
):
    """Fit the point sources of one time and frequency.

    Parameters
    ----------
    residual, model : list of numpy.ndarray, [l, m]
        The planes of the residual image and of the sky model, Stokes I first. Changed in
        place.
    mask : numpy.ndarray or None, [l, m]
    listed : _Sources
        The sources so far.
    levels : numpy.ndarray, [n_plane]
        ``threshold_per_cycle``.
    is_active : numpy.ndarray of bool, [n_plane]
    smallest_flux : float
        A source with less flux leaves the list.
    length : int
        Largest number of sources.
    channel : _Channel

    Returns
    -------
    _Sources
        The new list.
    n_changed : numpy.ndarray of int, [n_plane]
        The sources that are new, gone or changed.
    levels : numpy.ndarray, [n_plane]
        The levels for the deconvolver: above the false peaks that the fit has left.
    """
    at_listed = image_derivatives_at(residual[0], listed.place)[:, 0, 0]
    # A source keeps its row to the end. Without flux in Stokes I it is not in the new list.
    place_before = listed.place
    now = _Sources(listed.place, listed.flux[:, :1])
    smallest = np.full(len(listed.place), smallest_flux)
    while is_active[0]:
        if len(now.place):
            now = _fit_intensity(
                residual[:1], now, place_before, smallest, levels[:1], channel
            )
            # Its place in the list is free for a new one.
            smallest[now.flux[:, 0] == 0.0] = np.inf
        n_free = length - np.count_nonzero(now.flux)
        new = _new_places(
            residual, model, mask, now.place, levels, is_active, n_free, channel
        )
        if not len(new):
            break
        place_before = np.concatenate([place_before, new])
        now = _Sources(
            np.concatenate([now.place, new]),
            np.concatenate([now.flux, np.zeros((len(new), 1))]),
        )
        of_new = max(smallest_flux, _SMALLEST_FLUX * levels[0])
        smallest = np.concatenate([smallest, np.full(len(new), of_new)])

    is_there = now.flux[:, 0] > 0.0 if is_active[0] else np.ones(len(now.place), bool)
    old_flux = np.zeros((len(now.place), len(residual)))
    old_flux[: len(listed.place)] = listed.flux
    flux = np.where(is_there[:, None], old_flux, 0.0)
    flux[:, 0] = now.flux[:, 0]
    fitted = np.flatnonzero(is_active[1:]) + 1
    if len(fitted) and is_there.any():
        flux[np.ix_(is_there, fitted)] = _fit_flux(
            [residual[plane] for plane in fitted],
            _Sources(place_before, old_flux[:, fitted]),
            now.place,
            is_there,
            place_before,
            channel,
        )
    _exchange(
        residual[1:],
        _Sources(place_before, old_flux[:, 1:]),
        _Sources(now.place, flux[:, 1:]),
        place_before,
        levels[1:],
        channel,
    )
    if len(fitted):
        planes = [residual[plane] for plane in fitted]
        whole = _Sources(now.place, flux[:, fitted])
        background = _background(planes, whole, levels[fitted], channel)
        flux[:, fitted] -= is_there[:, None] * background
        corrected = _Sources(now.place, flux[:, fitted])
        _exchange(planes, whole, corrected, place_before, levels[fitted], channel)
    change = _size_of_change(
        _Sources(place_before, old_flux), _Sources(now.place, flux)
    )
    # A pixel of the image could not hold a change that is smaller than the rounding of the
    # flux. Such a source keeps its values, so that a run without a threshold can end. The
    # correlations hold the sum of two Stokes planes, so the brightest plane counts for all.
    # The residual image stays without the change: the deconvolver must not put it on the
    # pixels.
    brightest = np.abs(flux).max(axis=1, initial=0.0, keepdims=True)
    rounding = np.finfo(residual[0].dtype).eps * brightest
    is_same = np.all(change <= rounding, axis=1)
    now.place[is_same], flux[is_same] = place_before[is_same], old_flux[is_same]
    progress = np.maximum(_SMALLEST_PROGRESS * levels, rounding)
    n_changed = np.sum(change > progress, axis=0) * is_active
    # A flux that was wrong was seen at the source, and the fit has corrected it. Emission
    # around a source gives only one of the two. A source at a wrong place left a peak on one
    # side of it and a hole on the other one.
    n_before = len(listed.place)
    correction = np.abs(flux - old_flux)[:n_before, 0]
    step = _in_widths(now.place[:n_before] - listed.place, channel.to_widths)
    error = np.maximum(
        np.minimum(np.abs(at_listed), correction),
        _STEEPEST_SLOPE * step * flux[:n_before, 0],
    ).max(initial=0.0)
    if is_active[0]:
        levels = _levels_above_false_peaks(residual[0], mask, error, levels)
    return _Sources(now.place[is_there], flux[is_there]), n_changed, levels


def _levels_above_false_peaks(residual, mask, error, levels):
    """The levels of the deconvolver, ``[n_plane]``: ``levels``, or higher ones if the fit has
    left false peaks above that of Stokes I.

    ``residual`` is Stokes I, and ``error`` the largest one that the fit has corrected in a
    listed source, in Jy per beam: no false peak is higher.
    """
    if not error > levels[0] > 0.0:
        return levels
    smallest, _ = plane_extrema(residual, mask)
    false_peak = min(error, -_LARGEST_FALSE_PEAK * smallest)
    # As cycle control does, the other planes follow Stokes I.
    return levels * max(1.0, false_peak / levels[0])


def _fit_intensity(residual, lacks, place_before, smallest, level, channel):
    """Fit flux and place of all sources to Stokes I, without the even emission around them.

    Parameters
    ----------
    residual : list of one numpy.ndarray, [l, m]
        Changed in place: without the sources.
    lacks : _Sources
        The sources that the residual image lacks so far.
    place_before : numpy.ndarray, [n_source, 2]
        The places before the model update.
    smallest : numpy.ndarray, [n_source]
        A source with less flux is not there. Infinite for one that has left the list.
    level : numpy.ndarray, [1]
    channel : _Channel

    Returns
    -------
    _Sources
        Those that are not there have the flux 0.
    """
    place, flux = _fit_place(
        residual[0], lacks, place_before, smallest, level[0], channel
    )
    fitted = _Sources(place, flux[:, None])
    _exchange(residual, lacks, fitted, place_before, level, channel)
    flux = fitted.flux - _background(residual, fitted, level, channel)
    flux[(flux[:, 0] <= smallest) | (fitted.flux[:, 0] == 0.0)] = 0.0
    corrected = _Sources(place, flux)
    _exchange(residual, fitted, corrected, place_before, level, channel)
    return corrected


def _fit_place(residual, lacks, place_before, smallest, level, channel):
    """Flux ``[n_source]`` and place of each source in Stokes I. The parameters are those of
    :func:`_fit_intensity`, but ``residual`` is an image and stays as it is."""
    place, flux = lacks.place.copy(), lacks.flux[:, 0].copy()
    nearest = np.round(place_before).astype(int)
    last = np.array(residual.shape) - 1
    is_there = np.isfinite(smallest) & _are_apart(place, flux, channel.to_widths)
    for _ in range(_N_ROUND):
        here = place[is_there]
        if not len(here):
            break
        change, moment = _change_and_moment(
            residual, lacks, here, flux[is_there], nearest, is_there, channel
        )
        new_flux = flux[is_there] + change
        has_flux = new_flux > smallest[is_there]
        step = here - place_before[is_there]
        step[has_flux] += moment[has_flux] / new_flux[has_flux, None]
        length = np.linalg.norm(step, axis=1)
        step *= np.minimum(1.0, _LARGEST_STEP / np.maximum(length, _LARGEST_STEP))[
            :, None
        ]
        new_place = np.clip(
            place_before[is_there] + step, -_LARGEST_OVERHANG, last + _LARGEST_OVERHANG
        )
        size = _size_of_change(
            _Sources(here, flux[is_there, None]), _Sources(new_place, new_flux[:, None])
        )
        place[is_there], flux[is_there] = new_place, new_flux
        is_there[is_there] = has_flux
        if has_flux.all() and size.max() < _SMALLEST_CHANGE * level:
            break
    place[~is_there], flux[:] = place_before[~is_there], 0.0
    flux[is_there] = _fit_flux(
        [residual], lacks, place, is_there, place_before, channel
    )[:, 0]
    return place, flux


def _change_and_moment(residual, lacks, here, flux, nearest, is_there, channel):
    """The unknowns of the sources that are there, for the places ``here [n_there, 2]`` and
    the ``flux [n_there]``: the change of the flux, ``[n_there]``, and its moments along ``l``
    and ``m``, ``[n_there, 2]``."""
    pixels = nearest[is_there]
    found = image_derivatives_at(residual, here, 1, pixels)
    found += np.einsum(
        "ijab,j->iab",
        _responses(here, pixels, lacks.place, nearest, channel, 1),
        lacks.flux[:, 0],
    )
    psf = _responses(here, pixels, here, pixels, channel, 2)
    found -= np.einsum("ijab,j->iab", psf[..., :2, :2], flux)
    value, slope_l, slope_m = psf[..., 0, 0], psf[..., 1, 0], psf[..., 0, 1]
    # The rows are the image and its slopes along l and m; the columns the change of the flux
    # and its moments along l and m. A step to larger l lowers the image at the old place by
    # the slope there.
    matrix = np.block(
        [
            [value, -slope_l, -slope_m],
            [slope_l, -psf[..., 2, 0], -psf[..., 1, 1]],
            [slope_m, -psf[..., 1, 1], -psf[..., 0, 2]],
        ]
    )
    right = np.concatenate([found[:, 0, 0], found[:, 1, 0], found[:, 0, 1]])
    with _LINEAR_ALGEBRA_LOCK:
        solution = np.linalg.solve(matrix, right)
    change, of_l, of_m = np.split(solution, 3)
    return change, np.stack([of_l, of_m], axis=1)


def _are_apart(place, flux, to_widths):
    """Which of the listed sources have no brighter one too close to them."""
    is_apart = np.ones(len(place), dtype=bool)
    order = np.argsort(-flux, kind="stable")
    for number, source in enumerate(order):
        brighter = order[:number][is_apart[order[:number]]]
        distance = _in_widths(place[brighter] - place[source], to_widths)
        is_apart[source] = np.all(distance >= _SMALLEST_DISTANCE_OF_LISTED)
    return is_apart


def _in_widths(steps, to_widths):
    """The lengths of distances ``[..., 2]`` in pixels, in widths of the clean beam."""
    return np.linalg.norm(np.einsum("...j,ij->...i", steps, to_widths), axis=-1)


def _fit_flux(residual, lacks, place, is_there, place_before, channel):
    """The flux of the sources that are there, ``[n_there, n_plane]``, at fixed places."""
    nearest = np.round(place_before).astype(int)
    here, pixels = place[is_there], nearest[is_there]
    if not len(here):
        return np.zeros((0, len(residual)))
    values = np.stack(
        [image_derivatives_at(image, here, 0, pixels)[:, 0, 0] for image in residual],
        axis=1,
    )
    response = _responses(here, pixels, lacks.place, nearest, channel, 0)[..., 0, 0]
    values += np.einsum("ij,jp->ip", response, lacks.flux)
    psf = _responses(here, pixels, here, pixels, channel, 0)[..., 0, 0]
    with _LINEAR_ALGEBRA_LOCK:
        return np.linalg.solve(psf, values)


def _responses(places, pixels, sources, nearest, channel, n_derivative):
    """The PSF of each source at each place, with its derivatives.

    Beyond the pixels of the PSF there are zeros, as in :func:`_exchange`. So the slopes at a
    place near the end of the PSF are those of the image, which has a step there.

    Parameters
    ----------
    places, sources : numpy.ndarray, [n_place, 2] and [n_source, 2]
        In pixels.
    pixels, nearest : numpy.ndarray of int, [n_place, 2] and [n_source, 2]
        The pixels of the places and of the sources before the model update. That of a source
        gives its region, and :func:`_exchange` has it in the middle of the splines, too. All
        are the same in each round of the fit. If they followed the places, the response of a
        source at the distance of the edge of its PSF would jump between a sidelobe and 0,
        and the rounds would not come to an end.
    channel : _Channel
    n_derivative : int

    Returns
    -------
    numpy.ndarray, [n_place, n_source, n_derivative + 1, n_derivative + 1]
    """
    middle = np.array(channel.psfs.shape[1:]) // 2
    found = np.zeros((len(places), len(sources), n_derivative + 1, n_derivative + 1))
    region = _regions_of(nearest, channel)
    for number in np.unique(region):
        of_region = region == number
        offset = places[:, None] - sources[of_region] + middle
        window = pixels[:, None] - nearest[of_region] + middle
        values = image_derivatives_at(
            channel.psfs[number],
            offset.reshape(-1, 2),
            n_derivative,
            window.reshape(-1, 2),
            is_zero_outside=True,
        )
        found[:, of_region] = values.reshape(*offset.shape[:2], *found.shape[2:])
    return found


def _regions_of(pixels, channel):
    """The region of each pixel ``[n, 2]``."""
    first, last = channel.squares[:, ::2], channel.squares[:, 1::2]
    is_there = np.all((pixels[:, None] >= first) & (pixels[:, None] < last), axis=2)
    return channel.region_of_square[is_there.argmax(axis=1)]


def _size_of_change(old, new):
    """How much the response of each source changes at most in each plane, ``[n_source,
    n_plane]``: by its flux, and by its step in pixels, over which the PSF changes by less
    than its peak."""
    step = np.minimum(np.linalg.norm(new.place - old.place, axis=1), 1.0)
    return np.abs(new.flux - old.flux) + np.abs(new.flux) * step[:, None]


def _exchange(residual, old, new, place_before, levels, channel):
    """Add the response of the ``old`` sources to the residual image, and subtract that of
    the ``new`` ones.

    A source between the pixels has the response of the 17 x 17 pixels around it with the
    weights of :func:`pixels_of_place`. So it is the PSF, convolved along ``l`` and along
    ``m``. Beyond its last pixels there are zeros. It is taken from the residual image in a
    window: outside of it the sidelobes change the image by less than 0.03 of the level.

    Parameters
    ----------
    residual : list of numpy.ndarray, [l, m]
        Changed in place.
    old, new : _Sources
        The same sources in the same order.
    place_before : numpy.ndarray, [n_source, 2]
    levels : numpy.ndarray, [n_plane]
    channel : _Channel
    """
    change = _size_of_change(old, new)
    allowed = np.full(change.shape, np.inf)
    # Far from its middle a component of Asp can be so small that the quotient is infinite: it
    # changes nothing.
    with np.errstate(over="ignore"):
        np.divide(_LEFT_OUT * levels, change, out=allowed, where=change > 0.0)
    allowed = allowed.min(axis=1, initial=np.inf)
    changed = np.flatnonzero(np.isfinite(allowed))
    if not len(changed):
        return
    nearest = np.round(place_before).astype(int)
    region = _regions_of(nearest, channel)
    for number in np.unique(region[changed]):
        if number not in channel.sidelobes:
            channel.sidelobes[number] = _sidelobes(channel.psfs[number])
    weights = [pixels_of_place(of_list.place, nearest)[1:] for of_list in (old, new)]
    reach = weights[0][0].shape[1] // 2
    shape_of_psf = np.array(channel.psfs.shape[1:])
    middle = shape_of_psf // 2
    windows = []
    for source in changed:
        sidelobes = channel.sidelobes[region[source]]
        half = reach + np.argmax(sidelobes <= allowed[source])
        first = nearest[source] - np.minimum(half, middle + reach)
        last = nearest[source] + np.minimum(half + 1, shape_of_psf - middle + reach)
        windows.append((np.maximum(first, 0), np.minimum(last, residual[0].shape)))

    def exchange(source, first, last):
        """The change of the pixels from ``first`` to ``last`` by one source."""
        # The same pixels in the PSF, and those that the convolution needs around them.
        start, stop = (edge - nearest[source] + middle for edge in (first, last))
        wide_start = np.maximum(start - reach, -reach)
        wide = _cut_out(
            channel.psfs[region[source]],
            wide_start,
            np.minimum(stop + reach, shape_of_psf + reach),
        )
        responses = []
        for of_list, of_axes in zip((old, new), weights, strict=True):
            response = wide
            if np.any(of_list.place[source] != nearest[source]):
                for axis, of_axis in enumerate(of_axes):
                    response = convolve1d(
                        response, of_axis[source], axis=axis, mode="constant"
                    )
            responses.append(response[slices(start - wide_start, stop - wide_start)])
        before, after = responses
        for plane, image in enumerate(residual):
            gain, loss = old.flux[source, plane], new.flux[source, plane]
            if gain or loss:
                image[slices(first, last)] += float(gain) * before - float(loss) * after

    def exchange_rows(rows):
        for source, (first, last) in zip(changed, windows, strict=True):
            row, end = max(first[0], rows.start), min(last[0], rows.stop)
            if row < end:
                for column in range(first[1], last[1], _N_COLUMN):
                    exchange(
                        source,
                        np.array([row, column]),
                        np.array([end, min(column + _N_COLUMN, last[1])]),
                    )

    # The result does not depend on the number of threads.
    shape = residual[0].shape
    for_row_blocks(exchange_rows, shape, channel.n_thread, _N_ROW * shape[1])


def _cut_out(image, first, last):
    """The pixels of an image from ``first`` to ``last``, with zeros beyond its ends."""
    inside = np.maximum(first, 0), np.minimum(last, image.shape)
    cut = image[slices(*inside)]
    beyond = np.stack([inside[0] - first, last - inside[1]], axis=1)
    return np.pad(cut, beyond) if beyond.any() else cut


def _sidelobes(psf):
    """The largest absolute value of a PSF at more than 0, 1, 2 ... pixels from its middle
    along one of the axes. The last one is 0."""
    largest = np.zeros(max(psf.shape) // 2 + 1)
    for axis in (0, 1):
        of_line = np.maximum(psf.max(axis=axis), -psf.min(axis=axis))
        distance = np.abs(np.arange(len(of_line)) - len(of_line) // 2)
        at_distance = np.zeros(len(largest))
        np.maximum.at(at_distance, distance, of_line)
        from_distance = np.maximum.accumulate(at_distance[::-1])[::-1]
        largest[:-1] = np.maximum(largest[:-1], from_distance[1:])
    return largest


def _background(residual, sources, levels, channel):
    """The even emission around each source, ``[n_source, n_plane]``.

    In an image without the source the fit has made this emission 0 at the place of the
    source. So the mean over a ring is the emission times one minus the mean of a point
    source there. Below the level of the plane it is left to the deconvolver, because the
    sidelobes of what is not yet in the sky model look the same.
    """
    steps, mean_of_point_source, _ = channel.ring
    found = np.zeros(sources.flux.shape)
    for source, place in enumerate(np.round(sources.place).astype(int)):
        for plane, image in enumerate(residual):
            found[source, plane] = _mean_at(image, place + steps)
    found /= 1.0 - mean_of_point_source
    found[np.abs(found) <= levels] = 0.0
    return found


def _mean_at(image, pixels):
    """Mean of those of the ``pixels``, ``[n, 2]``, that are in the image."""
    pixels = pixels[np.all((pixels >= 0) & (pixels < image.shape), axis=1)]
    return image[tuple(pixels.T)].mean(dtype=float) if len(pixels) else 0.0


def _new_places(residual, model, mask, known, levels, is_active, n_free, channel):
    """The places of new point sources, ``[n, 2]`` in pixels, the brightest first.

    A peak of Stokes I above the level is a new source if it looks like one, together with
    what the sky model has on the pixels there already. These components go back to the
    residual image, so that the fit gives their flux to the source. A source whose flux is on
    the pixels has no peak in the residual image, so its components are looked at, too.

    The parameters are those of :func:`_fit_channel`, with the places of the ``known``
    sources and the number ``n_free`` of the sources that the list still takes.
    """
    ring, _, _ = channel.ring
    places = []
    if not len(ring) or n_free <= 0:
        return np.zeros((0, 2))
    shape = np.array(residual[0].shape)
    reach = np.abs(channel.wide_ring[0]).max() + 3
    active = np.flatnonzero(is_active)

    def is_known(place):
        others = np.array([*known, *places]).reshape(-1, 2)
        distance = _in_widths(others - place, channel.to_widths)
        return np.any(distance < _SMALLEST_DISTANCE)

    smallest, largest = plane_extrema(residual[0], mask)
    level = max(levels[0], -_SMALLEST_PEAK * smallest)
    candidates = [_lone_components(model[0], mask, level, n_free, channel)]
    if largest > level:
        candidates.append(_peaks(residual[0], mask, level))
    pixels = np.unique(np.concatenate(candidates))
    of_residual, of_model = residual[0].reshape(-1), model[0].reshape(-1)
    brightness = of_residual[pixels] + of_model[pixels]
    left = pixels[np.argsort(-brightness, kind="stable")]
    n_together = max(1, SCAN_BLOCK_ELEMENTS // len(channel.around))
    while len(left) and len(places) < n_free:
        some, left = left[:n_together], left[n_together:]
        can_be = _can_be_new(residual[0], model[0], some, level, channel)
        for number in np.flatnonzero(can_be):
            at = np.array(np.divmod(some[number], shape[1]))
            first, last = np.maximum(at - reach, 0), np.minimum(at + reach + 1, shape)
            window = slices(first, last)
            psf = channel.psfs[_regions_of(at[None], channel)[0]]
            has_component = np.any(
                [model[plane][window] != 0 for plane in active], axis=0
            )
            components = np.argwhere(has_component) + first
            distance = _in_widths(components - at, channel.to_widths)
            components = components[distance <= _SMALLEST_DISTANCE]
            whole = residual[0][window] + _on_pixels(
                components, model[0][tuple(components.T)], psf, first, last
            )
            # A component beside the peak can be brighter than what is left there.
            corner = np.maximum(at - first - _BESIDE, 0)
            beside = whole[slices(corner, at - first + _BESIDE + 1)]
            top = corner + np.unravel_index(beside.argmax(), beside.shape)
            if not whole[tuple(top)] > level:
                continue
            found, _, offset = look_for_point_sources(
                whole[None],
                np.zeros((1, *whole.shape)),
                np.ravel_multi_index(top[:, None], whole.shape),
                channel.ring,
            )
            if not len(found):
                continue
            place = top + np.clip(offset[:, 0], -1.0, 1.0)
            if is_known(first + place) or _is_extended(
                whole, place, psf, levels[0], channel
            ):
                continue
            places.append(first + place)
            if len(components):
                flux = np.stack(
                    [model[plane][tuple(components.T)] for plane in active], 1
                )
                taken = _Sources(components.astype(float), flux.astype(float))
                nothing = _Sources(taken.place, np.zeros(flux.shape))
                planes = [residual[plane] for plane in active]
                _exchange(planes, taken, nothing, taken.place, levels[active], channel)
                for plane in active:
                    model[plane][tuple(components.T)] = 0.0
                # Both images have changed, so the quick test of the others is made again.
                left = np.concatenate([some[number + 1 :], left])
                break
            if len(places) == n_free:
                break
    return np.array(places).reshape(-1, 2)


def _can_be_new(residual, model, pixels, level, channel):
    """Which of the candidates of :func:`_new_places` can be a new source: a quick test of
    all of them at once.

    It is the part of the test there that rules most of them out. The image with the
    components near a candidate has a peak above the level beside it, from which it falls off
    like a point source. The sums run in another order here, so what fails by no more than
    the rounding passes.

    Parameters
    ----------
    residual, model : numpy.ndarray, [l, m]
        Stokes I.
    pixels : numpy.ndarray of int, [n]
        Indices into the flat plane.
    level : float
    channel : _Channel

    Returns
    -------
    numpy.ndarray of bool, [n]
    """
    at = np.stack(np.divmod(pixels, residual.shape[1]), axis=1)
    is_near = _in_widths(channel.around, channel.to_widths) <= _SMALLEST_DISTANCE
    near = channel.around[is_near]
    components, _ = _values_around(model, at, near)
    region = _regions_of(at, channel)
    middle = np.array(channel.psfs.shape[1:]) // 2

    def with_components(some, steps):
        """The image with the components at these ``steps [n_step, 2]`` from ``some``
        candidates, ``[n_some, n_step]``, and which of these pixels it has."""
        image, is_inside = _values_around(residual, at[some], steps)
        has_component = components[some].any(axis=1)
        for number in np.unique(region[some][has_component]):
            of_region = has_component & (region[some] == number)
            psf, _ = _values_around(channel.psfs[number], middle - near, steps)
            image[of_region] += np.einsum("nk,ks->ns", components[some][of_region], psf)
        return image, is_inside

    beside = np.mgrid[-_BESIDE : _BESIDE + 1, -_BESIDE : _BESIDE + 1].reshape(2, -1).T
    image, is_inside = with_components(slice(None), beside)
    image[~is_inside] = -np.inf
    top, value = image.argmax(axis=1), image.max(axis=1)
    can_be = value > (1.0 - _WEAKER) * level
    # Of two pixels with the same value the test of one candidate may take the other one.
    has_two = np.sum(image >= (1.0 - _WEAKER) * value[:, None], axis=1) > 1
    ring = channel.ring[0]
    for number in np.unique(top[can_be]):
        some = np.flatnonzero(can_be & ~has_two & (top == number))
        around, is_inside = with_components(some, beside[number] + ring)
        # As in look_for_point_sources: a pixel whose opposite one lies outside of the image
        # counts twice.
        weight = is_inside * (2.0 - is_inside[:, ::-1])
        mean = np.sum(around * weight, axis=1) / np.maximum(weight.sum(axis=1), 1)
        fall = 1.0 - mean / value[some]
        can_be[some] = fall >= (1.0 - _WEAKER) * smallest_fall(channel.ring)
    return can_be


def _values_around(image, places, steps):
    """The values of an image at the ``steps [n_step, 2]`` from each of the ``places [n, 2]``
    in pixels, ``[n, n_step]``, with 0 outside of the image, and which of these pixels it
    has."""
    pixels = places[:, None] + steps
    is_inside = np.all((pixels >= 0) & (pixels < image.shape), axis=2)
    pixels = np.where(is_inside[..., None], pixels, 0)
    values = image[pixels[..., 0], pixels[..., 1]].astype(float)
    return np.where(is_inside, values, 0.0), is_inside


def _on_pixels(components, flux, psf, first, last):
    """The response of components on pixels in the window of an image from its pixel ``first``
    to the one before ``last``."""
    image = np.zeros(last - first)
    for component, of_component in zip(components, flux, strict=True):
        start = first - component + np.array(psf.shape) // 2
        image += of_component * _cut_out(psf, start, start + image.shape)
    return image


def _is_extended(image, place, psf, level, channel):
    """Whether a source is wider than a point.

    Without a point source the image of a point source on even emission has the same emission
    in both rings around the place. That of a wider source has more in the inner ring.

    Parameters
    ----------
    image : numpy.ndarray, [l, m]
        A small part of the image of Stokes I.
    place : numpy.ndarray, [2]
        In its pixels.
    psf : numpy.ndarray, [l, m]
    level : float
    channel : _Channel
    """
    n_l, n_m = image.shape
    alone = channel._replace(
        psfs=psf[None],
        squares=np.array([[0, n_l, 0, n_m]]),
        region_of_square=np.zeros(1, dtype=int),
    )
    nothing = _Sources(place[None], np.zeros((1, 1)))
    fitted, flux = _fit_place(image, nothing, place[None], np.zeros(1), level, alone)
    nearest = np.round(place).astype(int)
    emission = []
    for steps, mean_of_point_source, _ in (channel.ring, channel.wide_ring):
        pixels = nearest + steps
        pixels = pixels[np.all((pixels >= 0) & (pixels < image.shape), axis=1)]
        of_source = _responses(pixels, pixels, fitted, nearest[None], alone, 0)
        left = image[tuple(pixels.T)] - flux * of_source[:, 0, 0, 0]
        emission.append(
            left.mean() / (1.0 - mean_of_point_source) if len(left) else 0.0
        )
    limit = max(_LARGEST_EXTENT * flux[0], _LARGEST_EXTENT_OF_LEVEL * level)
    return emission[0] - emission[1] > limit


def _lone_components(model, mask, level, n_most, channel):
    """The components of Stokes I above the level that stand alone, as indices into the flat
    plane, the brightest first and not more than ``n_most``: they are the peaks of the sky
    model with hardly any flux around them."""
    peaks, of_model = _peaks(model, mask, level), model.reshape(-1)
    is_far = _in_widths(channel.around, channel.to_widths) > _SMALLEST_DISTANCE
    # Beyond the end of a row they lead to the other end of the image. A component that is
    # taken or left out for this reason does no harm: the tests of a new source follow.
    steps = channel.around[:, 0] * model.shape[1] + channel.around[:, 1]
    lone = peaks[:0]
    n_together = max(1, SCAN_BLOCK_ELEMENTS // len(steps))
    for first in range(0, len(peaks), n_together):
        some = peaks[first : first + n_together]
        flux = of_model.take(some[:, None] + steps, mode="clip")
        neighbours = np.abs(flux[:, is_far]).sum(axis=1)
        is_lone = neighbours <= _LARGEST_NEIGHBOURS * flux[:, ~is_far].sum(axis=1)
        lone = np.concatenate([lone, some[is_lone]])
        if len(lone) >= n_most:
            break
    return lone[:n_most]


def _peaks(image, mask, level):
    """The pixels of the mask above the level that none of their neighbours exceeds, as
    indices into the flat plane, the brightest first."""
    n_l, n_m = image.shape
    n_row = max(1, SCAN_BLOCK_ELEMENTS // n_m)
    peaks = []
    for first in range(0, n_l, n_row):
        rows = slice(first, first + n_row)
        is_above = image[rows] > level
        if mask is not None:
            is_above &= mask[rows] != 0
        l, m = np.nonzero(is_above)  # noqa: E741
        l += first  # noqa: E741
        size = image[l, m]
        is_peak = np.ones(len(size), dtype=bool)
        for step_l, step_m in np.ndindex(3, 3):
            beside_l = np.clip(l + step_l - 1, 0, n_l - 1)
            beside_m = np.clip(m + step_m - 1, 0, n_m - 1)
            is_peak &= size >= image[beside_l, beside_m]
        peaks.append(l[is_peak] * n_m + m[is_peak])
    peaks = np.concatenate(peaks)
    return peaks[np.argsort(-image.reshape(-1)[peaks], kind="stable")]
