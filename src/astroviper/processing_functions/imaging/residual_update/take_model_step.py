"""How much of the last change of the sky model is taken.

A model update works with a few point spread functions, but with ``beam_models`` each source
has its own. So its change of the sky model can be too long, most of all where the emission
is extended, and with whole changes the residual can grow from cycle to cycle. The residual
images before and after the change tell which part of it is the best.

:func:`take_model_step` is for a cube, whose sky model is an image, and
:func:`take_taylor_model_step` for a continuum image, whose sky model is a list of pixels.
"""

import functools

import numpy as np

from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks

_PLANE_DIMS = ("time", "frequency", "polarization", "l", "m")

# From this best part on a change stays whole. It then lowers the weighted sum of the squared
# residual visibilities by at least 89 % of what the best part would.
_SMALLEST_BEST_PART_OF_A_WHOLE_CHANGE = 0.75

# The residual image of before is read in blocks of about so many pixels: 34 MB for two Taylor
# terms, four Stokes parameters and float32.
_PIXELS_AT_ONCE = 1 << 20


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
        n_polarization, n_l, n_m]``, and ``"model"``, for the index of each plane the pixels
        of the sky model that are not zero, as indices into the flat plane, and their values.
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
    return {"residual": residual.copy(), "model": pixels_and_values}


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
    there. The best part of the change is ``b_0 / (b_0 - b_1)``.

    Each plane (time, frequency, polarization) is judged alone:

    - A change of which at least 0.75 is useful stays as it is, without any rounding. No
      change is made longer.
    - Of another one the best part stays. The sky model and the residual image become the ones
      from before and after the change, mixed in this proportion: the residual image is linear
      in the sky model, so nothing is predicted or gridded again.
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

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image after a model update and the residual update that followed it. Changed in place:
        the sky model and the residual image of the planes whose change was too long.
    previous : dict
        From :func:`remember_model_step`, before the model update.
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
    part, slopes = np.ones(models.shape[:3]), np.zeros((2, *models.shape[:3]))
    for plane in np.ndindex(part.shape):
        model, residual = models[plane], residuals[plane]
        old_residual = previous["residual"][plane]
        old_pixels, old_values = previous["model"][plane]
        # The pixels with flux before or after the change, sorted.
        pixels = np.union1d(old_pixels, np.flatnonzero(model))
        old_model = np.zeros(pixels.size)
        old_model[np.searchsorted(pixels, old_pixels)] = old_values
        change = model.flat[pixels] - old_model
        b_0 = np.sum(change * old_residual.flat[pixels])
        b_1 = np.sum(change * residual.flat[pixels])
        kept = _part_to_keep(b_0, b_1)
        if kept < 1.0:
            model.flat[pixels] = _mixture(kept, old_model, change)
            _mix_residual(kept, old_residual, residual)
        part[plane] = kept
        slopes[:, *plane] = b_0, b_1
    return part, slopes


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


def image_planes(img_xds, data_group):
    """The ``sky`` of a data group as an array with the dimensions of the planes first."""
    return img_xds[data_group["sky"]].transpose(*_PLANE_DIMS).values
