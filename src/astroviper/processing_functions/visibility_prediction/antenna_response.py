"""Beams, pointings and angles of the antennas, as the direct sum over point sources takes them."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from astroviper.processing_functions.antenna_beams.jones_beams import (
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


def make_antenna_response(
    polarization: Sequence[str],
    phase_center_ra_dec: np.ndarray,
    pointing_ra_dec: np.ndarray | None,
    zenith_direction: np.ndarray,
    beam_model_map: np.ndarray,
    packed_beam_models: list[dict],
    mueller_selection: Sequence[int],
    antenna_receptor_angle: np.ndarray | None = None,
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
        X and Y) and ``mueller_selection``.

    Raises
    ------
    ValueError
        For correlations of two kinds of receptors or other ones than those of an
        aperture model, an unknown beam model or Mueller element, or a wrong shape.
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
    for name, values, axes in (
        ("zenith_direction", zenith_direction, "n_time, n_antenna, 3"),
        ("phase_center_ra_dec", phase_center, "n_time | 1, 2"),
        ("pointing_ra_dec", pointing, "n_time | 1, n_antenna | 1, 2"),
        ("antenna_receptor_angle", antenna_receptor_angle, "n_antenna"),
    ):
        require_shape(
            name, values, axes, n_time=len(zenith_direction), n_antenna=n_antenna
        )
    # The direction of every source from each row takes memory: 72 bytes.
    if len(phase_center) > 1 and np.all(phase_center == phase_center[0]):
        phase_center = phase_center[:1]
    parallactic_angle = calculate_parallactic_angles(zenith_direction, pointing)
    return {
        "phase_center_ra_dec": phase_center,
        "correlation_index": correlation_index,
        "pointing_ra_dec": pointing,
        "beam_model_map": beam_model_map,
        "beam_models": packed_beam_models,
        "parallactic_angle": parallactic_angle,
        "elevation": calculate_elevations(zenith_direction, pointing),
        "receptor_position_angle": parallactic_angle + antenna_receptor_angle,
        "corrected_angle": calculate_parallactic_angles(
            zenith_direction, phase_center[:, None]
        )
        + antenna_receptor_angle,
        "circular_receptors": basis == ("R", "L"),
        "mueller_selection": mueller_selection,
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
        the vector 0: finite, without a meaning.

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
    return {
        **antenna_response,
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
    }
