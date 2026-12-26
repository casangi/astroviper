"""How much of the last change of the sky model is taken.

A model update works with a few point spread functions, but with ``beam_models`` each source
has its own. So its change of the sky model can be too long, most of all where the emission
is extended, and with whole changes the residual can grow from cycle to cycle. The residual
images before and after the change tell which part of it is the best.
"""

import numpy as np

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
    excess : numpy.ndarray, [n_time, n_frequency, n_polarization]
        How much larger the weighted sum of the squared residual visibilities is with the
        whole change than with this part, times the square of the noise (Jy/beam) that the
        weights give the plane: 0 for a whole change.
    """
    data_groups = img_xds.attrs["data_groups"]
    models = image_planes(img_xds, data_groups[image_data_group_model_name])
    residuals = image_planes(img_xds, data_groups[image_data_group_residual_name])
    part, excess = np.ones(models.shape[:3]), np.zeros(models.shape[:3])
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


def image_planes(img_xds, data_group):
    """The ``sky`` of a data group as an array with the dimensions of the planes first."""
    return img_xds[data_group["sky"]].transpose(*_PLANE_DIMS).values
