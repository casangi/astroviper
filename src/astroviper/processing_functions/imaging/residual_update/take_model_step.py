"""How much of the last change of the sky model is taken.

A model update works with a few point spread functions, but with ``beam_models`` each source
has its own. So its change of the sky model can be too long, most of all where the emission
is extended, and with whole changes the residual can grow from cycle to cycle. The residual
images before and after the change tell which part of it is the best.

The sky model is its pixels and its listed point sources
(:mod:`~astroviper.processing_functions.visibility_prediction.point_source_list`).
:func:`take_model_step` is for a cube, with a pixel image and optional point sources,
and
:func:`take_taylor_model_step` for a continuum image, whose sky model is a list of pixels.
"""

import functools

import numpy as np

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
    sin_project,
)
from astroviper.processing_functions.image_analysis.image_statistics import for_planes
from astroviper.processing_functions.image_analysis.image_values_at import (
    image_derivatives_at,
)
from astroviper.processing_functions.imaging.residual_update.sky_model_pixels import (
    NO_FLUX,
    PLANE_DIMS,
    find_pixels_with_flux,
    has_these_pixels,
)
from astroviper.processing_functions.imaging.utils.row_blocks import (
    copy_planes,
    for_row_blocks,
)
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    STOKES,
    image_reference_direction,
    stokes_labels,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    PointSources,
    point_sources_in_image,
    point_sources_of_channel,
    set_point_sources_of_channel,
    turn_point_source_flux,
)
from astroviper.utils.pairwise_sum import PairwiseSum

# From this best part on a change stays whole. It then lowers the weighted sum of the squared
# residual visibilities by at least 89 % of what the best part would.
_SMALLEST_BEST_PART_OF_A_WHOLE_CHANGE = 0.75

# Most pixels that the rule takes at once: 2 MB for each array in double precision.
_BLOCK_PIXELS = 1 << 18

# The residual image of before is read in blocks of about so many pixels: 34 MB for two Taylor
# terms, four Stokes parameters and float32.
_PIXELS_AT_ONCE = 1 << 20


def remember_model_step(
    img_xds,
    model_pixels,
    copy_residual=True,
    processing_function_threads=1,
    image_data_group_model_name="model",
    image_data_group_residual_name="residual",
):
    """Keep what :func:`take_model_step` needs of the images before a model update.

    The model update changes the sky model in place, and the residual update that follows it
    makes a new residual image.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image with a flat noise residual image.
    model_pixels : dict
        The sky model, from
        :func:`~astroviper.processing_functions.imaging.residual_update.sky_model_pixels.find_model_pixels`;
        empty before the first model update.
    copy_residual : bool, optional
        ``False`` if the model update leaves the residual image as it is
        (``keep_residual`` of
        :func:`~astroviper.processing_functions.imaging.model_update.deconvolve.validate_deconvolve_params`).
        Then it is not copied.
    processing_function_threads : int, optional
    image_data_group_model_name, image_data_group_residual_name : str, optional
        Data groups of the sky model, for its listed point sources, and of the residual
        image.

    Returns
    -------
    dict
        ``"residual"``, the residual image, ``[n_time, n_frequency, n_polarization, n_l,
        n_m]``; ``"model"``, the pixels with flux of each plane; and ``"point_sources"``,
        for each channel ``(time, frequency)`` its listed point sources.
    """
    data_group = img_xds.attrs["data_groups"][image_data_group_residual_name]
    residual = image_planes(img_xds, data_group)
    model = {
        plane: model_pixels.get(plane, NO_FLUX)
        for plane in np.ndindex(residual.shape[:3])
    }
    if copy_residual:
        copied = np.empty_like(residual)
        copy_planes(copied, residual, processing_function_threads)
        residual = copied
    point_sources = {
        channel: point_sources_of_channel(img_xds, channel, image_data_group_model_name)
        for channel in np.ndindex(residual.shape[:2])
    }
    return {"residual": residual, "model": model, "point_sources": point_sources}


def find_changed_planes(
    img_xds,
    previous,
    processing_function_threads=1,
    image_data_group_model_name="model",
):
    """Which planes of the sky model have other pixels after a model update.

    A deconvolver can find components and change nothing: a component that is smaller than
    the rounding of its pixel is lost. The listed point sources do not count here: their fit
    tells how many of them it changed (``n_fitted_point_sources``).

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image directly after the model update.
    previous : dict
        From :func:`remember_model_step`, before it.
    processing_function_threads : int, optional
    image_data_group_model_name : str, optional
        Data group whose ``sky`` is the sky model.

    Returns
    -------
    numpy.ndarray of bool, [n_time, n_frequency, n_polarization]
    """
    data_group = img_xds.attrs["data_groups"][image_data_group_model_name]
    models = image_planes(img_xds, data_group)
    has_changed = np.ones(models.shape[:3], dtype=bool)
    for plane, pixels in previous["model"].items():
        has_changed[plane] = not has_these_pixels(
            models[plane], pixels, processing_function_threads
        )
    return has_changed


def take_model_step(
    img_xds,
    previous,
    model_pixels,
    processing_function_threads=1,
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

    Each plane (time, frequency, polarization) is judged alone, with one exception:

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
      plane, or with a list after the second time: Stokes I moves the sources of all planes.
    - If the listed sources have changed in Stokes I, but no pixel in one of the other planes,
      that plane keeps the part of Stokes I. Its own ``b_0`` tells little: most of its
      residual image before the change can be the leakage of what Stokes I has just gained.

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
    model_pixels : dict
        The sky model after the residual update, from
        :func:`~astroviper.processing_functions.imaging.residual_update.sky_model_pixels.find_model_pixels`.
        Changed in place where the sky model changes.
    processing_function_threads : int, optional
        Number of planes at a time.
    image_data_group_model_name, image_data_group_residual_name : str, optional
        Data groups whose ``sky`` is the sky model and the residual image.

    Returns
    -------
    part : numpy.ndarray, [n_time, n_frequency, n_polarization]
        The part of the change that each plane has kept: 1 for the whole change, also where
        there was none, and 0 where no part of it was useful.
    slopes : numpy.ndarray, [2, n_time, n_frequency, n_polarization]
        ``b_0`` and ``b_1``, for :func:`squares_after_part`.
    """
    data_groups = img_xds.attrs["data_groups"]
    models = image_planes(img_xds, data_groups[image_data_group_model_name])
    residuals = image_planes(img_xds, data_groups[image_data_group_residual_name])
    slopes = _slopes_of_point_sources(
        img_xds,
        previous,
        image_data_group_model_name,
        image_data_group_residual_name,
    )
    part, has_new_pixels = np.ones(models.shape[:3]), np.zeros(models.shape[:3], bool)

    def add_slopes_of_pixels(plane):
        old, new, size = (
            previous["model"][plane],
            model_pixels[plane],
            models[plane].size,
        )
        n_pixel = sum(len(pixels) for pixels, _, _ in _changes(old, new, size))
        sums = PairwiseSum(n_pixel), PairwiseSum(n_pixel)
        images = previous["residual"][plane], residuals[plane]
        for pixels, _, change in _changes(old, new, size):
            has_new_pixels[plane] |= np.any(change)
            for total, image in zip(sums, images, strict=True):
                total.add(change * image.flat[pixels])
        slopes[:, *plane] += [total.result() for total in sums]

    for_planes(add_slopes_of_pixels, residuals, processing_function_threads)

    is_intensity = np.array([str(x) == "I" for x in img_xds.polarization.values])
    has_moved = {
        channel: is_intensity.any()
        and _has_changed_in_intensity(
            old, point_sources_of_channel(img_xds, channel, image_data_group_model_name)
        )
        for channel, old in previous["point_sources"].items()
    }
    # The parts as they are: a number out of the array ``part`` is in double precision, and the
    # images are then mixed in it.
    parts = {}
    # Stokes I comes first: the other planes may have to follow it.
    for plane in sorted(np.ndindex(part.shape), key=lambda at: not is_intensity[at[2]]):
        channel = plane[:2]
        kept = _part_to_keep(*slopes[:, *plane])
        if (
            has_moved[channel]
            and not is_intensity[plane[2]]
            and not has_new_pixels[plane]
        ):
            kept = part[channel][is_intensity][0]
        part[plane] = parts[plane] = kept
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

    def shorten(plane):
        kept = parts[plane]
        if kept == 1.0:
            return
        model, residual = models[plane], residuals[plane]
        old, old_residual = previous["model"][plane], previous["residual"][plane]
        for pixels, old_model, change in _changes(old, model_pixels[plane], model.size):
            model.flat[pixels] = old_model + kept * change if kept else old_model

        def mix(rows):
            if kept:
                residual[rows] *= kept
                residual[rows] += (1.0 - kept) * old_residual[rows]
            else:
                residual[rows] = old_residual[rows]

        for_row_blocks(mix, residual.shape)
        model_pixels[plane] = find_pixels_with_flux(model) if kept else old

    for_planes(shorten, residuals, processing_function_threads)
    return part, slopes


def _changes(old, new, n_pixel):
    """The change of a plane of the sky model with ``n_pixel`` pixels, part by part: the
    pixels that have flux before or after it, as ascending indices into the flat plane, their
    old values and what was added to them, both in double precision."""
    has_lists = old.pixels is not None and new.pixels is not None
    if has_lists and len(old.pixels) + len(new.pixels) <= _BLOCK_PIXELS:
        pixels = np.union1d(old.pixels, new.pixels)
        before, after = np.zeros((2, len(pixels)))
        before[np.searchsorted(pixels, old.pixels)] = old.values
        after[np.searchsorted(pixels, new.pixels)] = new.values
        yield pixels, before, after - before
        return
    for start in range(0, n_pixel, _BLOCK_PIXELS):
        stop = min(start + _BLOCK_PIXELS, n_pixel)
        before, after = (
            of_plane.between(start, stop).astype(np.float64) for of_plane in (old, new)
        )
        pixels = np.flatnonzero((before != 0) | (after != 0))
        before = before[pixels]
        yield start + pixels, before, after[pixels] - before


def squares_after_part(before, after, part, slopes):
    """The weighted sum of the squared residual visibilities after a part of a change.

    It is known before the change and after the whole change, and estimated in between: along
    the change of each plane it is a parabola, whose slopes at both ends are those of the
    residual images. They are right to a few per cent, because each sample sees a source with
    its own beam.

    - If the whole change has made the sum smaller, the part is more than about half of it.
      The estimate is the sum after the whole change, minus the integral of the slope from the
      part to there.
    - If it has made the sum larger, this integral can be many times the sum that is left, and
      so can its error. The parabola then goes through the sums at both ends, with the slope
      at the start. The error of this slope counts less than twice then, relative to the
      decrease of the sum, however long the change was.

    If the planes keep other parts, the leakage between them that goes with the difference is
    missing. After a change that is many times too long the estimate can be below 0 for this
    reason. It says nothing then, and the sum from before the change stands for it.

    Parameters
    ----------
    before, after : float
        The sum before the change and after the whole change.
    part : numpy.ndarray, [n_polarization]
        The part of the change that each plane of the channel has kept.
    slopes : numpy.ndarray, [2, n_polarization]
        ``b_0`` and ``b_1`` of :func:`take_model_step`, times the factor that makes them
        slopes of half this sum.

    Returns
    -------
    float
        ``after`` itself if all planes have kept the whole change.
    """
    if np.all(part == 1.0):
        return after
    b_0, b_1 = slopes
    if after <= before:
        squares = after + np.sum(
            (1.0 - part) * ((1.0 - part) * b_0 + (1.0 + part) * b_1)
        )
    else:
        # What the visibilities of the whole change alone add to the sum, and the part of it
        # that stays: it goes with the square of the part of a plane.
        of_change = after - before + 2.0 * np.sum(b_0)
        with np.errstate(divide="ignore", invalid="ignore"):
            stays = np.sum(part**2 * (b_0 - b_1)) / np.sum(b_0 - b_1)
            squares = before - 2.0 * np.sum(part * b_0) + stays * of_change
    return squares if squares > 0.0 else before


def take_taylor_model_step(
    img_xds,
    sky_xds,
    read_previous_residual,
    image_data_group_residual_name="residual",
    processing_function_threads=1,
):
    """Shorten the last change of the sky model of a continuum image where it was too long.

    The rule is that of :func:`take_model_step`. With the change ``z`` of the sky model and the
    residual ``c`` in orthonormal terms
    (:mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization`) the
    slope along the change is ``sum z c`` over the pixels and the Taylor terms, because all
    these terms have the same noise. So the Taylor terms of a Stokes parameter keep one part
    together, and each Stokes parameter has its own.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image with one time, after a model update and the residual update that
        followed it. The ``sky`` of the data group is ``SKY_RESIDUAL_ORTHONORMAL``. Changed in
        place: the residual of the Stokes parameters whose change was too long.
    sky_xds : xarray.Dataset
        The sky model that the model update has returned
        (:func:`~astroviper.processing_functions.imaging.model_update.update_taylor_sky.update_taylor_sky`),
        with its change ``ORTHONORMAL_STEP`` and the sky model of before, ``PREVIOUS_SKY``.
    read_previous_residual : callable
        Takes a slice of rows and returns ``SKY_RESIDUAL_ORTHONORMAL`` from before the model
        update there, ``[n_time, n_taylor_terms, n_polarization, n_rows, n_m]``. It is called
        from one thread, for one block of rows after the other: first for those with a
        component, and then for all of them if a change was too long.
    image_data_group_residual_name : str, optional
        Data group whose ``sky`` is the residual image.
    processing_function_threads : int, optional
        Number of threads that mix the residual images. A count below 1 runs one thread.

    Returns
    -------
    sky_xds : xarray.Dataset
        A new dataset, the sky model with the part of the change that each Stokes parameter
        has kept. It has no ``ORTHONORMAL_STEP`` and no ``PREVIOUS_SKY``, as nothing is left to
        judge, and no pixel without flux if a change was too long.
    part, slopes : numpy.ndarray, [n_time, 1, n_polarization] and [2, n_time, 1, n_polarization]
        As those of :func:`take_model_step`.
    """
    data_group = img_xds.attrs["data_groups"][image_data_group_residual_name]
    dims = ("time", "taylor_term", "polarization", "l", "m")
    terms = img_xds[data_group["sky"]].transpose(*dims).values
    of_pixels = ("pixel", "taylor_term", "polarization")
    step = sky_xds.ORTHONORMAL_STEP.transpose(*of_pixels).values
    l_index, m_index = sky_xds.L_INDEX.values, sky_xds.M_INDEX.values
    n_l, n_m = terms.shape[-2:]
    n_rows = max(1, _PIXELS_AT_ONCE // n_m)
    blocks = [slice(row, min(row + n_rows, n_l)) for row in range(0, n_l, n_rows)]

    def previous_terms(rows):
        values = read_previous_residual(rows)
        expected = terms[..., rows, :].shape
        if values.shape != expected:
            raise ValueError(
                f"read_previous_residual({rows}) must return an array of the shape "
                f"{expected}, got {values.shape}."
            )
        return values[0]

    # No name keeps a block: only one of them is in memory at a time.
    new = terms[0][:, :, l_index, m_index]
    old = np.empty_like(new)
    for rows in blocks:
        here = np.flatnonzero((l_index >= rows.start) & (l_index < rows.stop))
        if here.size:
            of_block = l_index[here] - rows.start, m_index[here]
            old[:, :, here] = previous_terms(rows)[:, :, *of_block]
    b_0, b_1 = (np.einsum("ptu,tup->u", step, values) for values in (old, new))
    part = np.array([_part_to_keep(*slopes) for slopes in zip(b_0, b_1, strict=True)])
    shortened = {i: kept for i, kept in enumerate(part) if kept < 1.0}
    judged = part[None, None], np.stack([b_0, b_1])[:, None, None]
    judged_xds = sky_xds.drop_vars(["ORTHONORMAL_STEP", "PREVIOUS_SKY"])
    if not shortened:
        return judged_xds, *judged

    for rows in blocks:
        for_row_blocks(
            functools.partial(
                _mix_rows, shortened, previous_terms(rows), terms[0][:, :, rows]
            ),
            (rows.stop - rows.start, n_m),
            processing_function_threads,
        )
    old_sky = sky_xds.PREVIOUS_SKY.transpose(*of_pixels).values
    sky = sky_xds.SKY.transpose(*of_pixels).values.copy()
    for polarization, kept in shortened.items():
        change = sky[..., polarization] - old_sky[..., polarization]
        sky[..., polarization] = _mixture(kept, old_sky[..., polarization], change)
    judged_xds["SKY"] = (of_pixels, sky)
    return judged_xds.isel(pixel=(sky != 0).any(axis=(1, 2))), *judged


def find_changed_taylor_planes(sky_xds):
    """:func:`find_changed_planes` for the sky model of a continuum image.

    Parameters
    ----------
    sky_xds : xarray.Dataset
        As the model update has returned it, with ``PREVIOUS_SKY``.

    Returns
    -------
    numpy.ndarray of bool, [1, 1, n_polarization]
    """
    has_changed = sky_xds.SKY != sky_xds.PREVIOUS_SKY
    return has_changed.any(("pixel", "taylor_term")).values[None, None]


def _mixture(kept, old_model, change):
    """The sky model with a part of its change, exactly the old one without any."""
    return old_model + kept * change if kept > 0.0 else old_model


def _mix_residual(kept, old_residual, residual):
    """Make the residual after a change that of a part of it, in place: exactly the old one
    if nothing of it is left, also where the new one is not finite."""
    if kept == 0.0:
        residual[...] = old_residual
    else:
        residual *= kept
        residual += (1.0 - kept) * old_residual


def _mix_rows(shortened, old_terms, terms, rows):
    """:func:`_mix_residual` for some rows of ``[taylor_term, polarization, l, m]``.
    ``shortened`` has the part of each Stokes parameter that has not kept its whole change."""
    for polarization, kept in shortened.items():
        plane = (slice(None), polarization, rows)
        _mix_residual(kept, old_terms[plane], terms[plane])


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


def _has_changed_in_intensity(old, new):
    """Whether two lists of point sources differ in Stokes I or in the places."""
    return not (
        np.array_equal(old.ra_dec, new.ra_dec)
        and np.array_equal(old.flux[:, 0], new.flux[:, 0])
    )


def _are_equal(old, new):
    """Whether two lists of point sources have the same values, in the same order."""
    return all(map(np.array_equal, old, new))


def _slopes_of_point_sources(
    img_xds, previous, image_data_group_model_name, image_data_group_residual_name
):
    """What the change of the listed point sources adds to ``b_0`` and ``b_1`` of each plane,
    ``[2, n_time, n_frequency, n_polarization]``. A source outside of the image adds
    nothing.

    Between two pixels, where the window of the splines changes, the values of an image jump
    a little. For a source that makes a small step across this line the jump would be larger
    than what the step changes. So the old place gets the window of the new one.
    """
    residual_group = img_xds.attrs["data_groups"][image_data_group_residual_name]
    residuals = previous["residual"], image_planes(img_xds, residual_group)
    slopes = np.zeros((2, *residuals[0].shape[:3]))
    axes = [img_xds[axis].values for axis in ("l", "m")]
    first, second = np.transpose([axis[:2] for axis in axes])
    last = [axis.size - 1 for axis in axes]
    for channel, old in previous["point_sources"].items():
        new = point_sources_of_channel(img_xds, channel, image_data_group_model_name)
        if _are_equal(old, new):
            continue
        n_new = len(new.flux)
        both = PointSources(*map(np.concatenate, zip(new, old, strict=True)))
        places, flux, beam = point_sources_in_image(
            both, img_xds, channel, image_data_group_residual_name
        )
        flux *= np.nan_to_num(beam)[:, None]
        places = (places - first) / (second - first)
        nearest = np.round(places).clip(0, last).astype(int)
        to_new = np.linalg.norm(places[:, None] - places[:n_new], axis=2)
        for source in np.flatnonzero(to_new.min(axis=1, initial=1.0) < 1.0):
            nearest[source] = nearest[to_new[source].argmin()]
        for slope, residual in zip(slopes, residuals, strict=True):
            for plane, image in enumerate(residual[channel]):
                values = image_derivatives_at(image, places, 0, nearest)[:, 0, 0]
                of_new, of_old = np.split(flux[:, plane] * values, [n_new])
                slope[(*channel, plane)] = of_new.sum() - of_old.sum()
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
    return img_xds[data_group["sky"]].transpose(*PLANE_DIMS).values
