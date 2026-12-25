"""Beams, pointings and angles of the antennas, as the direct sum over point sources takes them."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from astroviper.processing_functions.antenna_beams.jones_beams import (
    check_beam_model_map,
    check_receptors,
    mueller_elements,
)
from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    calculate_elevations,
    calculate_parallactic_angles,
)
from astroviper.utils.polarization_labels import (
    polarization_basis,
    polarization_index,
)
from astroviper.utils.value_checks import require_shape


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
