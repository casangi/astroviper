"""Beams, pointings and angles of the antennas, as the direct sum over point sources takes them."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.jones_beams import (
    aperture_diameters,
    beam_without_end,
    check_beam_model_map,
    check_receptors,
    mueller_elements,
    packed_model_at_channels,
)
from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    calculate_elevations,
    calculate_parallactic_angles,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    directional_cosines,
)
from astroviper.utils.polarization_labels import (
    polarization_basis,
    polarization_index,
)
from astroviper.utils.value_checks import require_shape

# Of the antenna response, each [n_time, n_antenna] in rad.
ANTENNA_ANGLES = (
    "parallactic_angle",
    "elevation",
    "receptor_position_angle",
    "corrected_angle",
)

# What the kernels need for the effects of measured data (data_effects.py), if the response has
# them: with a row for each time, and what tells how a channel was made.
EFFECTS_IN_TIME = (
    "array_velocity",
    "frequency_factor",
    "uvw_rotation",
    "pointing_motion",
)
_MEASUREMENT_EFFECTS = (*EFFECTS_IN_TIME, "channel_width", "hanning_smoothing")

# So many beam models have a mean antenna each (with_mean_antennas), which costs the prediction as
# much as five antennas. With more of them, dishes whose diameters differ by less than this have one.
_MOST_BEAM_MODELS = 4
_SAME_DIAMETER = 1.1

# An antenna that points farther than this from the others, in units of wavelength / diameter, is
# not in their mean: it is on its way to the field, and has no data that count.
_NEAR_THE_OTHERS = 0.1


def make_antenna_response(
    polarization: Sequence[str],
    phase_center_ra_dec: np.ndarray,
    pointing_ra_dec: np.ndarray | None,
    zenith_direction: np.ndarray,
    beam_model_map: np.ndarray,
    packed_beam_models: list[dict],
    mueller_selection: Sequence[int],
    antenna_receptor_angle: np.ndarray | None = None,
    measurement_effects: dict | None = None,
) -> dict:
    """What :func:`~astroviper.processing_functions.visibility_prediction.point_source_visibilities.add_point_source_visibilities` needs of the antennas.

    Parameters
    ----------
    polarization : sequence of str
        Correlations of the data, from ``RR, RL, LR, LL`` or ``XX, XY, YX, YY``.
    phase_center_ra_dec : np.ndarray, [n_time | 1, 2], rad
    pointing_ra_dec : np.ndarray, [n_time | 1, n_antenna | 1, 2], rad, or None
        Directions in which the antennas point; ``None``: to the phase centre.
    zenith_direction : np.ndarray, [n_time, n_antenna, 3]
        Unit vector to the zenith of each antenna, the direction of its azimuth
        axis, from
        :func:`~astroviper.processing_functions.coordinates.calculate_parallactic_angles.calculate_zenith_directions`.
    beam_model_map : np.ndarray, [n_antenna] int
        Index into ``packed_beam_models`` for each antenna.
    packed_beam_models : list of dict
        From :func:`~astroviper.processing_functions.antenna_beams.jones_beams.pack_beam_models`,
        for the channels of the data.
    mueller_selection : sequence of int
        Numbers (0 to 15) of the Mueller elements to apply.
    antenna_receptor_angle : np.ndarray, [n_antenna], rad, optional
        Angle of receptor X, or of the reference direction of the receptors R
        and L, on each antenna: from the direction of increasing elevation
        towards decreasing azimuth. ``None``: 0.
    measurement_effects : dict, optional
        What the visibilities shall have of the effects of measured data, from
        :func:`~astroviper.processing_functions.visibility_prediction.data_effects.measurement_effects`:
        ``array_velocity`` (``[n_time, 3]``, in units of the speed of light),
        ``frequency_factor`` (``[n_time]``, the frequency that the array measures over that
        of the data), ``channel_width`` (Hz: a visibility is the mean over its channel),
        ``hanning_smoothing`` (bool: it is not this mean, but the channels of this width were
        smoothed), ``uvw_rotation`` (``[n_time, 3]``, rad: the turn of the baselines in an
        integration, as a vector along the axes of u, v and w) and ``pointing_motion``
        (``[n_time, 2]``, rad: the way of the antennas to the east and to the north in an
        integration). ``None``: none.

    Returns
    -------
    dict
        ``phase_center_ra_dec``, with one row if it is the same at all times, and the
        arguments of the kernel that describe the antennas: ``correlation_index`` (0 to
        3, of each correlation), ``pointing_ra_dec``, ``beam_model_map``,
        ``beam_models``, the ``parallactic_angle`` and the ``elevation`` in the
        direction in which an antenna points, the position angle of its receptors there
        (``receptor_position_angle``) and at the phase centre (``corrected_angle``),
        each ``[n_time, n_antenna]`` in rad, ``circular_receptors`` (R and L, otherwise
        X and Y), ``mueller_selection`` and the ``measurement_effects``. With an
        ``array_velocity`` the angles are those that the antennas see.

    Raises
    ------
    ValueError
        For correlations of two kinds of receptors or other ones than those of an
        aperture model, an unknown beam model, Mueller element or effect, or a wrong shape.
    """
    basis = polarization_basis(polarization)
    correlation_index = polarization_index(polarization)
    n_antenna = np.size(beam_model_map)
    beam_model_map = check_beam_model_map(
        beam_model_map, len(packed_beam_models), n_antenna
    )
    mueller_selection = np.unique(mueller_elements(mueller_selection))
    for i_model in np.unique(beam_model_map):
        check_receptors(packed_beam_models[i_model], basis)
    phase_center = np.asarray(phase_center_ra_dec, dtype=np.float64).reshape(-1, 2)
    pointing = (
        phase_center[:, None]
        if pointing_ra_dec is None
        else np.asarray(pointing_ra_dec, dtype=np.float64)
    )
    if antenna_receptor_angle is None:
        antenna_receptor_angle = np.zeros(n_antenna)
    effects = {
        name: np.asarray(value, dtype=bool if name == "hanning_smoothing" else float)
        for name, value in (measurement_effects or {}).items()
    }
    unknown = set(effects) - set(_MEASUREMENT_EFFECTS)
    if unknown:
        raise ValueError(
            f"measurement_effects has {sorted(unknown)}; allowed are {_MEASUREMENT_EFFECTS}."
        )
    axes_of_effects = {
        "array_velocity": "n_time, 3",
        "frequency_factor": "n_time",
        "uvw_rotation": "n_time, 3",
        "pointing_motion": "n_time, 2",
    }
    for name, values, axes in (
        ("zenith_direction", zenith_direction, "n_time, n_antenna, 3"),
        ("phase_center_ra_dec", phase_center, "n_time | 1, 2"),
        ("pointing_ra_dec", pointing, "n_time | 1, n_antenna | 1, 2"),
        ("antenna_receptor_angle", antenna_receptor_angle, "n_antenna"),
        *(
            (name, effects[name], axes)
            for name, axes in axes_of_effects.items()
            if name in effects
        ),
    ):
        require_shape(
            name, values, axes, n_time=len(zenith_direction), n_antenna=n_antenna
        )
    # The direction of every source from each row takes memory: 72 bytes.
    if len(phase_center) > 1 and np.all(phase_center == phase_center[0]):
        phase_center = phase_center[:1]
    velocity = effects.get("array_velocity")
    parallactic_angle = calculate_parallactic_angles(
        zenith_direction, pointing, velocity
    )
    return {
        "phase_center_ra_dec": phase_center,
        "correlation_index": correlation_index,
        "pointing_ra_dec": pointing,
        "beam_model_map": beam_model_map,
        "beam_models": packed_beam_models,
        "parallactic_angle": parallactic_angle,
        "elevation": calculate_elevations(zenith_direction, pointing, velocity),
        "receptor_position_angle": parallactic_angle + antenna_receptor_angle,
        "corrected_angle": calculate_parallactic_angles(
            zenith_direction, phase_center[:, None], velocity
        )
        + antenna_receptor_angle,
        "circular_receptors": basis == ("R", "L"),
        "mueller_selection": mueller_selection,
        **effects,
    }


def mean_antenna_response(
    antenna_response: dict,
    weight: np.ndarray | None = None,
    integration_group: np.ndarray | None = None,
) -> dict:
    """The antennas of a beam model as one antenna, with their mean pointing and angles.

    Directions and angles are averaged as unit vectors. Where the antennas are not
    equal, the beam of the mean antenna has an error of second order: pointing errors
    of ``s`` rms along each axis, in units of wavelength / diameter, make the power at
    the centre of the beam too large by about ``5 s**2``. The error is of first order in
    a channel or correlation where the antennas have other parts of the weight than in
    ``weight``, for example because of flags: up to 1.5 times the shift of the mean
    pointing that this makes. Antennas with very different angles, as in VLBI, need a
    beam model for each.

    Parameters
    ----------
    antenna_response : dict
        From :func:`make_antenna_response`.
    weight : np.ndarray, [n_time, n_antenna], optional
        Weight of each antenna, for example of its data. ``None``: all are equal. The
        direction and the angles of an antenna without weight may be NaN.
    integration_group : np.ndarray, [n_time] int, optional
        Number of the group of each integration, from 0 and in increasing order. The
        mean is over the integrations of a group, too. ``None``: each integration is
        a group.

    Returns
    -------
    dict
        As from :func:`make_antenna_response`, with one time for each group and one
        antenna for each beam model that an antenna has, in the order of
        ``beam_models``. Without any weight the direction and the angles are those of
        the vector 0: finite, without a meaning. The velocity of the array and the factor of
        its frequencies are means over a group. The width of a channel and what happens within
        an integration are left out.

    Raises
    ------
    ValueError
        If ``weight`` or ``integration_group`` has a wrong shape.
    """
    n_time, n_antenna = antenna_response["parallactic_angle"].shape
    if weight is None:
        weight = np.ones((n_time, n_antenna))
    if integration_group is None:
        integration_group = np.arange(n_time)
    for name, values, axes in (
        ("weight", weight, "n_time, n_antenna"),
        ("integration_group", integration_group, "n_time"),
    ):
        require_shape(name, values, axes, n_time=n_time, n_antenna=n_antenna)
    models, model = np.unique(antenna_response["beam_model_map"], return_inverse=True)

    def add_up(vectors, weight, column):
        shape = (integration_group[-1] + 1, np.max(column) + 1, vectors.shape[-1])
        total = np.zeros(shape, vectors.dtype)
        place = (integration_group[:, None], column)
        weight = weight[..., None]
        np.add.at(total, place, np.where(weight > 0, weight * vectors, 0.0))
        return total

    def mean_direction(ra_dec, weight, column):
        x, y, z = np.moveaxis(
            add_up(directional_cosines(ra_dec), weight, column), -1, 0
        )
        return np.stack([np.arctan2(x, -y), np.arctan2(z, np.hypot(x, y))], axis=-1)

    angles = np.stack([antenna_response[name] for name in ANTENNA_ANGLES], axis=-1)
    mean_angles = np.angle(add_up(np.exp(1j * angles), weight, model))
    phase_center = antenna_response["phase_center_ra_dec"][:, None]
    n_in_group = np.bincount(integration_group)
    effects = {}
    for name in ("array_velocity", "frequency_factor"):
        if name in antenna_response:
            values = antenna_response[name]
            total = np.zeros((n_in_group.size, *values.shape[1:]))
            np.add.at(total, integration_group, values)
            effects[name] = (total.T / n_in_group).T
    return {
        **{
            name: value
            for name, value in antenna_response.items()
            if name not in _MEASUREMENT_EFFECTS
        },
        **effects,
        "phase_center_ra_dec": mean_direction(
            phase_center, weight.sum(axis=1, keepdims=True), 0
        )[:, 0],
        "pointing_ra_dec": mean_direction(
            antenna_response["pointing_ra_dec"], weight, model
        ),
        "beam_model_map": np.arange(len(models)),
        "beam_models": [antenna_response["beam_models"][i] for i in models],
        **dict(zip(ANTENNA_ANGLES, np.moveaxis(mean_angles, -1, 0), strict=True)),
    }


def with_mean_antennas(
    antenna_response: dict, observing: np.ndarray, frequency: np.ndarray
) -> dict:
    """An antenna response with the mean antennas that tell how the beams change.

    The kernels take the change of the beams within a channel and within an integration from
    one mean antenna for each beam model, or for each size of the dishes if there are more than
    four models. The change of an antenna with another pointing is not exactly this one. In
    a scan with 1.5 arcmin in an integration at 2 to 4 GHz, antennas of the VLA with pointing
    errors of 20 arcsec (rms) keep an error of 4e-5 rms of a source in a visibility, and
    of 2e-6 at its place in an image. Without the change it is 7e-4 and 1.4e-3.

    Parameters
    ----------
    antenna_response : dict
        From :func:`make_antenna_response`.
    observing : np.ndarray of int
        Numbers of the antennas that have data.
    frequency : np.ndarray, [n_frequency], Hz
        Of the channels.

    Returns
    -------
    dict
        ``antenna_response`` with further antennas after the others: the mean pointing and
        angles (:func:`mean_antenna_response`) of the observing antennas with one beam model, or
        with one size and with the most frequent model of that size. At each time those are left
        out that point farther than a tenth of wavelength / diameter, at the highest frequency,
        from the median of the directions. The pointing is NaN if that of none is known.
        ``mean_antenna_weight`` (``[n_mean]``) is the part of the observing antennas that each
        one stands for, and ``mean_antenna_map`` (``[n_antenna]``, without the mean antennas)
        the number of the one that stands for an antenna, 0 without data.
    """
    beam_models = antenna_response["beam_models"]
    model = antenna_response["beam_model_map"][observing]
    kind = np.unique(model, return_inverse=True)[1]
    if kind.max() >= _MOST_BEAM_MODELS:
        # By the size of the dishes: the next kind where the diameters make a step.
        diameters = np.array([aperture_diameters(model)[1] for model in beam_models])
        diameter = np.log(diameters[model])
        order = np.argsort(diameter)
        kind[order] = np.cumsum(
            np.diff(diameter[order], prepend=diameter.min()) > np.log(_SAME_DIAMETER)
        )
    n_of_kind = np.bincount(kind)
    of_kind = [
        beam_models[np.bincount(model[kind == number]).argmax()]
        for number in range(n_of_kind.size)
    ]
    # A sampled beam polynomial has steps, and no slope between them.
    of_kind = [
        {**model, "n_sample": None} if model["kind"] == "polynomial" else model
        for model in of_kind
    ]

    n_time, n_antenna = antenna_response["parallactic_angle"].shape
    pointing = np.broadcast_to(
        antenna_response["pointing_ra_dec"], (n_time, n_antenna, 2)
    )
    angles = np.stack([antenna_response[name] for name in ANTENNA_ANGLES], axis=-1)
    is_known = np.isfinite(pointing).all(axis=-1) & np.isfinite(angles).all(axis=-1)
    has_direction = np.empty((n_time, len(of_kind)), dtype=bool)
    shortest = SPEED_OF_LIGHT / np.max(frequency)
    for number, of_model in enumerate(of_kind):
        its = observing[kind == number]
        distance = _NEAR_THE_OTHERS * shortest / aperture_diameters(of_model)[1]
        has_direction[:, number] = is_known[:, its].any(axis=1)
        is_known[:, its] = _near_the_others(
            pointing[:, its], is_known[:, its], distance
        )
    mean = mean_antenna_response(
        {
            **select_antenna_response(antenna_response, antennas=observing),
            "pointing_ra_dec": pointing[:, observing],
            "beam_models": of_kind,
            "beam_model_map": kind,
        },
        is_known[:, observing].astype(np.float64),
    )
    mean["pointing_ra_dec"][~has_direction] = np.nan
    together = {
        "pointing_ra_dec": np.concatenate([pointing, mean["pointing_ra_dec"]], axis=1),
        "beam_model_map": np.concatenate(
            [
                antenna_response["beam_model_map"],
                len(beam_models) + mean["beam_model_map"],
            ]
        ),
        "beam_models": [*beam_models, *of_kind],
    }
    for name in ANTENNA_ANGLES:
        together[name] = np.concatenate([antenna_response[name], mean[name]], axis=1)
    mean_antenna_map = np.zeros(n_antenna, dtype=np.int64)
    mean_antenna_map[observing] = kind
    return {
        **antenna_response,
        **together,
        "mean_antenna_weight": n_of_kind / model.size,
        "mean_antenna_map": mean_antenna_map,
    }


def _near_the_others(ra_dec, is_known, distance):
    """Which of the known directions ``ra_dec`` (``[n_time, n_antenna, 2]``, rad) are not farther
    than ``distance`` (rad) from their median at the time. All of them if none is."""
    direction = directional_cosines(ra_dec)
    unknown = np.broadcast_to(~is_known[..., None], direction.shape)
    median = np.ma.median(np.ma.masked_array(direction, unknown), axis=1)
    away = np.linalg.norm(direction - median.filled(np.nan)[:, None], axis=-1)
    is_near = is_known & (away <= distance)
    return np.where(is_near.any(axis=1, keepdims=True), is_near, is_known)


def antenna_response_without_ends(antenna_response: dict) -> dict:
    """An antenna response with beams that go on beyond their ends, for an image.

    The beam that a gridder gives the data, and the sums of the weight matrix, are smooth
    functions of the direction. The step at the end of a beam model is put into the primary
    beam at the pixels
    (:func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.cut_primary_beam`).

    Parameters
    ----------
    antenna_response : dict
        From :func:`make_antenna_response`.

    Returns
    -------
    dict
        The response with the beam models of
        :func:`~astroviper.processing_functions.antenna_beams.jones_beams.beam_without_end`.
        The other parts are those of ``antenna_response``.
    """
    beam_models = [beam_without_end(model) for model in antenna_response["beam_models"]]
    return {**antenna_response, "beam_models": beam_models}


def select_antenna_response(
    antenna_response: dict,
    times: np.ndarray | None = None,
    antennas: np.ndarray | None = None,
    channels: np.ndarray | None = None,
) -> dict:
    """The antenna response of some of the integrations, antennas and channels.

    Parameters
    ----------
    antenna_response : dict
        From :func:`make_antenna_response`.
    times, antennas, channels : np.ndarray of int, optional
        Numbers of the integrations, of the antennas, and of the channels for which the
        beam models were packed. ``None``: all.

    Returns
    -------
    dict
        As from :func:`make_antenna_response`, with the antennas in the order of
        ``antennas``. An axis with one row for all integrations or antennas keeps it.
    """
    n_time, n_antenna = antenna_response["parallactic_angle"].shape
    times = np.arange(n_time) if times is None else times
    antennas = np.arange(n_antenna) if antennas is None else antennas
    beam_models = antenna_response["beam_models"]
    if channels is not None:
        beam_models = [
            packed_model_at_channels(model, channels) for model in beam_models
        ]
    phase_center, pointing = (
        antenna_response[name] for name in ("phase_center_ra_dec", "pointing_ra_dec")
    )
    if len(phase_center) > 1:
        phase_center = phase_center[times]
    if len(pointing) > 1:
        pointing = pointing[times]
    if pointing.shape[1] > 1:
        pointing = pointing[:, antennas]
    return {
        **antenna_response,
        "phase_center_ra_dec": phase_center,
        "pointing_ra_dec": pointing,
        "beam_model_map": antenna_response["beam_model_map"][antennas],
        "beam_models": beam_models,
        **{
            name: antenna_response[name][np.ix_(times, antennas)]
            for name in ANTENNA_ANGLES
        },
        **{
            name: antenna_response[name][times]
            for name in EFFECTS_IN_TIME
            if name in antenna_response
        },
    }
