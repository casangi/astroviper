"""One round power beam for all antennas of an array.

This is the simplest beam for a gridder that applies a beam to each visibility: it does
not turn with the antennas, has no leakage, and is the same for all of them. It does not
have to be exact. The beam of the gridder only sets the weight of a pointing at each
place of the sky, and the normalization of the image takes it out again
(:mod:`~astroviper.processing_functions.imaging.normalization.weight_matrix`).
"""

from __future__ import annotations

import numpy as np
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.jones_beams import (
    aperture_diameters,
    beam_without_end,
)
from astroviper.processing_functions.antenna_beams.jones_beams_cpp import (
    sample_jones_cpp,
)

# Steps of the radius in wavelength / diameter of the largest dish: with linear
# interpolation the beam has an error of 2e-5. The beam has no finer structure in the
# position angle than 1 / 16 of a turn.
_STEPS_PER_RESOLUTION = 200
_N_POSITION_ANGLE = 32
# The first minimum is searched up to here, in wavelength / diameter of the smallest dish.
_SEARCH_RADIUS = 2.0
# Steps of the autocorrelation in one radius of the beam.
_OVERLAP_STEPS = 100


def make_round_beam(
    packed_beam_models: list[dict],
    beam_model_map: np.ndarray,
    frequency: np.ndarray,
    elevation: float | None = None,
    processing_function_threads: int = 1,
    *,
    antenna_weight: np.ndarray | None = None,
    lowest_frequency: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The mean power beam of the antennas, made round and cut at its first minimum.

    The power beam of a receptor is what it gets from unpolarized radiation. The mean is
    over the antennas, their two receptors and the position angle. The beam ends at its
    first minimum. A beam model that ends earlier goes on to there
    (:func:`~astroviper.processing_functions.antenna_beams.jones_beams.beam_without_end`):
    an end where the beam has power would be too sharp for the splines of the
    normalization, which has the end of a model at the pixels
    (:func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.cut_primary_beam`).

    There it falls to zero without a step and without a slope: the value at the end is
    subtracted, and the beam is multiplied by ``1 - (r / r_end)**4``. The noise of an
    image has the square of this beam, which the normalization interpolates with splines.
    Behind an end with a slope, which the beam polynomials have at their first zero, the
    splines would swing far below zero.

    An image with Taylor terms needs more (``lowest_frequency``). At its edge only the low
    frequencies have a source in their main beam. The data of the high ones have it in their
    sidelobes: a beam that ends before would leave the errors of the sky model there out of
    the image of this place. The terms of the source could then take any value that fits the
    low frequencies, and the wrong visibilities at the high ones disturb all other sources.

    Parameters
    ----------
    packed_beam_models : list of dict
        From :func:`~astroviper.processing_functions.antenna_beams.jones_beams.pack_beam_models`,
        for the same ``frequency``.
    beam_model_map : np.ndarray, [n_antenna] int
        Index into ``packed_beam_models`` for each antenna.
    frequency : np.ndarray, [n_frequency], Hz
    elevation : float, rad, optional
        Elevation of the antennas, for example the mean of the data. Needed for an
        aperture model that depends on it.
    processing_function_threads : int, optional
        Threads that sample the beam models. The result does not depend on it.
    antenna_weight : np.ndarray, [n_frequency, n_antenna], optional
        The part of each antenna in the mean at each frequency, not negative and with a
        sum above 0. An antenna without any weight does not count at all. All are equal by
        default.
    lowest_frequency : float, optional, Hz
        The lowest frequency of an image with Taylor terms. The beams of all its frequencies
        then end near the first minimum at this one: at ``r_end``, the radius of their own
        first minimum times ``frequency / lowest_frequency``, if the models go on until
        there. A beam that gets longer keeps its sidelobes, times
        ``(1 - (r / r_end)**4)**2``. ``None`` (default): each beam ends at its own first
        minimum.

    Returns
    -------
    radius : np.ndarray, [n_radius], rad
        Distance from the pointing, in direction cosines, with equal steps from 0.
    power_beam : np.ndarray, [n_frequency, n_radius]
        1 at the radius 0, and 0 from its end on. Between the radii the beam is
        interpolated linearly, and beyond the last one it is 0.

    Raises
    ------
    ValueError
        If a model needs the elevation, if the beam does not fall from its centre, or if
        ``lowest_frequency`` is above one of ``frequency``.
    """
    frequency = np.atleast_1d(np.asarray(frequency, dtype=np.float64))
    if lowest_frequency is None:
        longest_wavelength = SPEED_OF_LIGHT / frequency.min()
    elif 0.0 < lowest_frequency <= frequency.min():
        longest_wavelength = SPEED_OF_LIGHT / lowest_frequency
    else:
        raise ValueError(
            "lowest_frequency must be above 0 and at most the lowest frequency of the "
            f"beam, {frequency.min()} Hz, got {lowest_frequency!r}."
        )
    beam_model_map = np.asarray(beam_model_map)
    if antenna_weight is None:
        antenna_weight = np.ones((frequency.size, beam_model_map.size))
    antenna_weight = np.asarray(antenna_weight)
    used = np.unique(beam_model_map[antenna_weight.any(axis=0)])
    models = [beam_without_end(packed_beam_models[i_model]) for i_model in used]
    model_weight = np.array(
        [antenna_weight[:, beam_model_map == i].sum(axis=1) for i in used]
    )
    if elevation is None:
        if any(np.size(model.get("elevation", 0.0)) > 1 for model in models):
            raise ValueError(
                "elevation must be given: an aperture model depends on the elevation."
            )
        elevation = np.pi / 2
    diameter = [aperture_diameters(model)[0] for model in models]
    wavelength = SPEED_OF_LIGHT / frequency
    step = wavelength.min() / max(diameter) / _STEPS_PER_RESOLUTION
    n_radius = int(_SEARCH_RADIUS * longest_wavelength / min(diameter) / step) + 1
    radius = step * np.arange(n_radius)
    angle = 2.0 * np.pi * np.arange(_N_POSITION_ANGLE) / _N_POSITION_ANGLE
    lm = np.stack([np.outer(radius, f(angle)) for f in (np.cos, np.sin)], axis=-1)

    power = np.zeros((frequency.size, n_radius))
    for model, weight in zip(models, model_weight, strict=True):
        jones = sample_jones_cpp(
            model,
            lm.reshape(-1, 2),
            frequency,
            elevation,
            processing_function_threads,
        )
        of_direction = np.sum(np.abs(jones) ** 2, axis=-1)
        of_radius = of_direction.reshape(*lm.shape[:2], -1).mean(axis=1).T
        power += weight[:, None] * of_radius
    power /= power[:, :1]
    max_rad_1ghz = np.array([model["max_rad_1GHz"] for model in models])
    max_rad_1ghz = np.where(model_weight > 0, max_rad_1ghz[:, None], np.inf)
    valid_radius = max_rad_1ghz.min(axis=0) / (frequency / 1e9)
    falls = (np.diff(power) < 0) & (radius[1:] < valid_radius[:, None])
    end = np.where(falls.all(axis=1), n_radius - 1, np.argmin(falls, axis=1))
    if not end.all():
        raise ValueError(
            f"The beam of the models {used.tolist()} does not fall from its centre at "
            f"{frequency[end == 0]} Hz. A gridder without a beam does not need this: "
            "'w_projection' or 'anti_alias'."
        )
    minimum = np.take_along_axis(power, end[:, None], axis=1)
    power_beam = (power - minimum) / (1.0 - minimum)
    power_beam *= 1.0 - (radius / radius[end][:, None]) ** 4
    if lowest_frequency is not None:
        # The models that go on farthest have an end, too.
        farthest = np.where(model_weight > 0, max_rad_1ghz, 0.0).max(axis=0)
        farthest = np.floor(farthest / (frequency / 1e9) / step)
        common_end = np.round(end * frequency / lowest_frequency)
        common_end = np.minimum(common_end, farthest).clip(max=n_radius - 1).astype(int)
        for i in np.flatnonzero(common_end > end):
            cut = np.maximum(1.0 - (radius / radius[common_end[i]]) ** 4, 0.0)
            power_beam[i] = power[i] * cut**2
            end[i] = common_end[i]
    power_beam[np.arange(n_radius) >= end[:, None]] = 0.0
    return radius[: end.max() + 1], power_beam[:, : end.max() + 1]


def round_beam_overlap(
    radius: np.ndarray, power_beam: np.ndarray, distance: np.ndarray
) -> np.ndarray:
    """Overlap of two equal round beams with a distance between their centres.

    In a mosaic with many pointings this is the factor by which the side lobes of a source
    get weaker with the distance from it: only pointings that see both places contribute.

    Parameters
    ----------
    radius : np.ndarray, [n_radius], rad
    power_beam : np.ndarray, [n_radius]
        The beam of one frequency, from :func:`make_round_beam`.
    distance : np.ndarray, rad

    Returns
    -------
    np.ndarray, with the shape of ``distance``
        The integral over the product of the two beams, 1 at the distance 0 and 0 beyond
        two radii of the beam.
    """
    from scipy.interpolate import CubicSpline

    n = _OVERLAP_STEPS
    x = radius[-1] / n * np.arange(-n, n + 1)
    beam = np.interp(np.hypot(x[:, None], x), radius, power_beam, right=0.0)
    shift = np.arange(2 * n + 1)
    overlap = np.array([np.vdot(beam[: 2 * n + 1 - k], beam[k:]) for k in shift])
    spline = CubicSpline(radius[-1] / n * shift, overlap / overlap[0])
    distance = np.asarray(distance, dtype=np.float64)
    return np.where(distance < 2.0 * radius[-1], spline(distance), 0.0)
