"""Visibilities as an array measures them, for the simulator.

:func:`~astroviper.processing_functions.simulation.calculate_visibilities.calculate_visibilities`
gives the visibility at one frequency and at one moment. A measured one is the mean over an
integration, in which the Earth turns and the antennas may move while the correlator stops the
fringes at the phase centre, and in averaged channels also the mean over the channel. Here this
mean is a weighted sum of exact visibilities at the points of Gauss and Legendre in the channel
and in the integration (:func:`make_samples`). There are so many of them that the sum is right to
1e-10 of the flux of each source (:func:`resolve_data_effects_params`), as long as the beams
change smoothly. They do not where a beam model ends, at the frequencies of an aperture model,
between which it is interpolated, and closer to the zenith than the sky moves in an integration.

In channels that were smoothed the sum over the channel has three visibilities: those at the
middle of the channel and of its two neighbours, which the first and the last channel have here,
too. The correlator measured each of them at one frequency, from delays up to half of the
inverse of the channel width. A source with a longer delay on a baseline is not in its data.

So the simulated data do not have the approximations of the imagers, which calculate the same
effects (:mod:`~astroviper.processing_functions.visibility_prediction.data_effects`) in one call
of the kernel. What this leaves out: the flux of a source is that of the middle of the channel, all
antennas move by the same way in an integration, the velocity of the array is that of its middle,
and an aperture model has its coefficients at the frequencies of the data, also where the array
measures others.
"""

from __future__ import annotations

from collections.abc import Callable
from math import lgamma, log

import numpy as np
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.jones_beams import (
    aperture_diameters,
)
from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    EARTH_ROTATION_RATE,
    calculate_zenith_directions,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
    sky_frames,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    calculate_pointing_motion,
    check_frequency_observer,
)
from astroviper.processing_functions.simulation.calculate_visibilities import (
    calculate_visibilities,
)
from astroviper.processing_functions.simulation.sky_components import component_radius
from astroviper.processing_functions.visibility_prediction.data_effects import (
    resolve_data_effects,
)
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    image_reference_direction,
)

# Of the mean over a channel or an integration, relative to the flux of a source.
_LARGEST_ERROR = 1e-10
# The beams change on the way, too.
_FEWEST_POINTS = 3
# The weights of the channels in a smoothed one, and their places in units of the width.
_SMOOTHED_CHANNEL = ((0.25, -1.0), (0.5, 0.0), (0.25, 1.0))


def resolve_data_effects_params(
    data_effects: list[str] | None,
    time: np.ndarray,
    frequency: np.ndarray,
    channel_width: float | None,
    integration_time: float | None,
    frequency_observer: str,
    antenna_position: np.ndarray,
    azimuth_axis_position: np.ndarray,
    packed_beam_models: list[dict],
    phase_center_ra_dec: np.ndarray,
    pointing_ra_dec: np.ndarray | None,
    direction_frame: str,
    sky_components: list,
    sky_image: xr.Dataset | None = None,
    w_term: bool = True,
) -> dict | None:
    """The parameter ``data_effects_params`` of :func:`simulate_processing_set`.

    Parameters
    ----------
    data_effects : list of str or None
        Names of :data:`~astroviper.processing_functions.visibility_prediction.data_effects.DATA_EFFECTS`.
    time : np.ndarray, [n_time], s
        The middle of all integrations, unix seconds (UTC), in increasing order.
    frequency : np.ndarray, [n_frequency], Hz
        The middle of all channels.
    channel_width : float, Hz, or None
    integration_time : float, s, or None
        ``None`` if it is not known, which is right without an effect that needs it.
    frequency_observer : str
        The attribute ``observer`` of ``frequency``.
    antenna_position : np.ndarray, [n_antenna, 3], m
    azimuth_axis_position : np.ndarray, [n_antenna, 3], m
        From :func:`~astroviper.processing_functions.coordinates.calculate_parallactic_angles.azimuth_axis_positions`.
    packed_beam_models : list of dict
        From :func:`~astroviper.processing_functions.antenna_beams.jones_beams.pack_beam_models`.
    phase_center_ra_dec : np.ndarray, [n_time | 1, 2], rad
    pointing_ra_dec : np.ndarray, [n_time | 1, n_antenna | 1, 2], rad, or None
    direction_frame : {"icrs", "fk5"}
    sky_components : list of dict
        From :func:`~astroviper.processing_functions.simulation.sky_components.normalize_sky_components`,
        with the bulk sources among them.
    sky_image : xarray.Dataset, optional
        The sky model image.
    w_term : bool
        ``uvw_params["w_term"]``.

    Returns
    -------
    dict or None
        ``None`` without effects. ``data_effects``, the names; ``frequency_observer``;
        ``pointing_motion``, ``[n_time, 2]``, the way (rad) of the antennas to the east and to
        the north in each integration, 0 where it is not known, or ``None`` without
        ``"beam_motion"``; and ``n_point``, the numbers of the frequencies and of the moments
        that the sum has.

    Raises
    ------
    TypeError, ValueError
        For an unknown effect, and for one without the data that it needs.
    """
    data_effects = resolve_data_effects(data_effects)
    if not data_effects:
        return None
    reasons = []
    if not w_term:
        reasons.append('it needs uvw_params["w_term"], which is False')
    if "aberration" in data_effects:
        try:
            check_frequency_observer(frequency_observer)
        except ValueError as error:
            reasons.append(str(error).rstrip("."))
    for name, width, parameter in (
        ("channel_width", channel_width, 'frequency_params["channel_width"]'),
        ("hanning_smoothing", channel_width, 'frequency_params["channel_width"]'),
        ("integration_time", integration_time, 'time_params["time_delta"]'),
        ("beam_motion", integration_time, 'time_params["time_delta"]'),
    ):
        if name in data_effects and not (width is not None and width > 0.0):
            reasons.append(f"{name!r} needs {parameter} above 0, got {width}")
    motion = None
    if "beam_motion" in data_effects and not reasons:
        if pointing_ra_dec is None or len(pointing_ra_dec) != len(time):
            reasons.append(
                "'beam_motion' needs pointing_ra_dec with the directions at each time"
            )
        else:
            motion = calculate_pointing_motion(time, pointing_ra_dec, integration_time)
            if np.isnan(motion).all():
                reasons.append(
                    "'beam_motion' needs integrations that follow each other without a gap"
                )
            motion = np.nan_to_num(motion)
    if reasons:
        raise ValueError(f"data_effects = {data_effects}: {'; '.join(reasons)}.")

    phase_center = _unit_vectors(np.reshape(phase_center_ra_dec, (-1, 1, 2)))
    pointing = phase_center
    if pointing_ra_dec is not None:
        pointing = _unit_vectors(pointing_ra_dec)
    beam_radius = max(model["max_rad_1GHz"] for model in packed_beam_models)
    offset = _largest_offset(
        phase_center,
        pointing,
        beam_radius / (np.min(frequency) / 1e9),
        sky_components,
        sky_image,
    )
    # A visibility is a sum over the paths from two antennas, and from all places in their
    # apertures, to a source. These are the largest changes of their difference in m, and in a
    # channel in m Hz.
    baseline = np.linalg.norm(
        antenna_position[:, None] - antenna_position, axis=-1
    ).max()
    dish = max(aperture_diameters(model)[1] for model in packed_beam_models)
    in_channel = in_time = 0.0
    if "channel_width" in data_effects:
        in_channel = channel_width * offset * (baseline + dish)
    if "integration_time" in data_effects:
        # The parallactic angle turns faster than the baselines near the zenith.
        zenith = calculate_zenith_directions(
            time, azimuth_axis_position, direction_frame
        )
        sine = np.linalg.norm(np.cross(zenith, pointing), axis=-1).min()
        turn = EARTH_ROTATION_RATE * integration_time
        turn_of_beam = turn / max(sine, turn / np.pi)
        in_time += offset * (baseline * turn + dish * turn_of_beam)
    if motion is not None:
        in_time += dish * np.linalg.norm(motion, axis=-1).max()
    return {
        "data_effects": data_effects,
        "frequency_observer": frequency_observer,
        "pointing_motion": motion,
        "n_point": [
            len(_SMOOTHED_CHANNEL)
            if "hanning_smoothing" in data_effects
            else _number_of_points(2.0 * np.pi * in_channel / SPEED_OF_LIGHT),
            _number_of_points(
                2.0 * np.pi * in_time * np.max(frequency) / SPEED_OF_LIGHT
            ),
        ],
    }


def _unit_vectors(ra_dec):
    """``[..., 3]``, along the axes of the zenith directions."""
    return sky_frames(ra_dec)[..., 0, :]


def _largest_offset(phase_center, pointing, beam_radius, sky_components, sky_image):
    """An upper bound of the distance between a source that an antenna sees and the phase
    centre, or the direction of an antenna. Directions are unit vectors ``[n_time | 1,
    n_antenna | 1, 3]``."""

    def farthest(directions, origin):
        return np.linalg.norm(directions - origin, axis=-1).max()

    middle = phase_center.mean(axis=0)
    middle /= np.linalg.norm(middle)
    distance = extent = 0.0
    if sky_components:
        ra_dec = [np.reshape(source["ra_dec"], (-1, 2)) for source in sky_components]
        distance = farthest(_unit_vectors(np.concatenate(ra_dec)), middle)
        extent = max(component_radius(source) for source in sky_components)
    if sky_image is not None:
        reference = image_reference_direction(sky_image)
        center = middle if reference is None else _unit_vectors(reference[0])
        corner = np.hypot(*(np.abs(sky_image[axis]).max() for axis in ("l", "m")))
        # The chord to the corner.
        chord = np.sqrt(2.0 - 2.0 * np.sqrt(max(0.0, 1.0 - float(corner) ** 2)))
        distance = max(distance, farthest(center, middle) + chord)
    distance += max(farthest(phase_center, middle), farthest(pointing, middle))
    # The beam of an extended component is that at its centre.
    return extent + min(distance, beam_radius + farthest(pointing, phase_center))


def _number_of_points(phase):
    """The smallest number of points of Gauss and Legendre that gives the mean of
    ``exp(i phase x)``, ``x`` from -1/2 to 1/2, with an error below :data:`_LARGEST_ERROR`.
    One without a ``phase``."""
    if phase == 0.0:
        return 1
    n = _FEWEST_POINTS
    # phase^(2n) (n!)^4 / ((2n + 1) (2n)!^3)
    while (
        2 * n * log(phase) + 4 * lgamma(n + 1) - log(2 * n + 1) - 3 * lgamma(2 * n + 1)
    ) > log(_LARGEST_ERROR):
        n += 1
    return n


def sum_of_samples(
    samples: list[tuple[float, dict]],
    *,
    kernels: str | dict | None = None,
    **arguments,
) -> np.ndarray:
    """The visibilities that an array measures.

    Parameters
    ----------
    samples : list of (float, dict)
        From :func:`make_samples`.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    **arguments
        The other arguments of
        :func:`~astroviper.processing_functions.simulation.calculate_visibilities.calculate_visibilities`.

    Returns
    -------
    np.ndarray, [n_time, n_baseline, n_frequency, n_polarization] complex128
    """
    visibility = 0.0
    for weight, sample in samples:
        visibility += weight * calculate_visibilities(
            **sample, **arguments, kernels=kernels
        )
    return visibility


def make_samples(
    time: np.ndarray,
    frequency: np.ndarray,
    pointing_ra_dec: np.ndarray | None,
    channel_width: float | None,
    integration_time: float | None,
    data_effects_params: dict,
    uvw_at: Callable,
    zenith_at: Callable,
    beams_at: Callable,
) -> list[tuple[float, dict]]:
    """The exact visibilities whose weighted sum is a measured one.

    Parameters
    ----------
    time : np.ndarray, [n_time], s
    frequency : np.ndarray, [n_frequency], Hz
        The middle of the integrations and of the channels.
    pointing_ra_dec : np.ndarray, [n_time | 1, n_antenna | 1, 2], rad, or None
    channel_width : float, Hz, or None
    integration_time : float, s, or None
        Only the effects of the same names need them.
    data_effects_params : dict
        From :func:`resolve_data_effects_params`, with the ``pointing_motion`` of ``time``.
    uvw_at, zenith_at, beams_at : callable
        The baselines and the zeniths at given times, and the packed beam models at given
        frequencies.

    Returns
    -------
    list of (float, dict)
        A weight, and the arguments of
        :func:`~astroviper.processing_functions.simulation.calculate_visibilities.calculate_visibilities`
        that belong to one place in the channels and to one moment in the integrations.
    """
    data_effects = data_effects_params["data_effects"]
    motion = data_effects_params["pointing_motion"]
    in_channel, in_time = (
        [(0.5 * weight, 0.5 * place) for place, weight in zip(*points, strict=True)]
        for points in map(
            np.polynomial.legendre.leggauss, data_effects_params["n_point"]
        )
    )
    largest_delay = np.inf
    if "hanning_smoothing" in data_effects:
        in_channel, largest_delay = _SMOOTHED_CHANNEL, 0.5 / channel_width
    of_channel, of_time = [], []
    for weight, place in in_channel:
        at = frequency
        if len(in_channel) > 1:  # else the width may be unknown
            at = frequency + place * channel_width
        of_channel.append(
            (
                weight,
                {
                    "frequency": at,
                    "packed_beam_models": beams_at(at),
                    "largest_delay": largest_delay,
                },
            )
        )
    for weight, place in in_time:
        at = time
        if "integration_time" in data_effects:
            at = time + place * integration_time
        pointing = pointing_ra_dec
        if motion is not None:
            pointing = inverse_sin_project(pointing, place * motion[:, None])
        of_time.append(
            (
                weight,
                {
                    "uvw": uvw_at(at),
                    "zenith_direction": zenith_at(at),
                    "pointing_ra_dec": pointing,
                },
            )
        )
    return [
        (weight * part, {**at_frequency, **at_time})
        for weight, at_frequency in of_channel
        for part, at_time in of_time
    ]
