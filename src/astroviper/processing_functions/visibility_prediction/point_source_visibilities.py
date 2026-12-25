"""Point-source visibilities with direction-dependent antenna beams (DFT).

For every time ``t``, baseline ``b = (a1, a2)``, channel ``nu`` and point source
``s``::

    V[t, b, nu] += M(K_a1, K_a2) @ S_s(t, nu) * exp(i 2 pi k_s(t) . uvw[t, b] nu / c)
    K_a = P_a^-1 J_a F_a

``S`` is the flux of the source in the four instrumental correlations of
receptors at the position angle zero **at the source**: Q and U refer to north
and east there, as the IAU defines them. The Jones matrices of an antenna are

* ``F_a``, which turns this polarization into the basis of the receptors
  (:func:`~astroviper.processing_functions.antenna_beams.jones_beams.receptor_rotation`).
  Its angle is the parallactic angle of the antenna in the direction in which it
  points, plus the angle of the receptors on the antenna, plus the turn of north
  on the way to the source
  (:func:`~astroviper.processing_functions.coordinates.coordinate_transforms.meridian_convergence`);
* ``J_a``, the antenna beam in the basis of the receptors
  (:func:`~astroviper.processing_functions.antenna_beams.jones_beams.sample_jones`),
  at the direction of the source in the frame of the antenna, which turns on the
  sky with the parallactic angle
  (:func:`~astroviper.processing_functions.coordinates.coordinate_transforms.antenna_frame_coordinates`).
  It is zero more than 90 degrees from the direction in which the antenna points;
* ``P_a``, the correction for the parallactic angle at the phase centre that the
  data have received: ``F_a`` of a source and a pointing there. A source at the
  phase centre seen with perfect pointing has the visibility ``S``. Pointing
  offsets do not change ``P_a``.

``M`` is the Mueller matrix of the two antennas restricted to
``mueller_selection``
(:func:`~astroviper.processing_functions.antenna_beams.jones_beams.apply_mueller`);
with all its elements ``M @ S`` is ``K_a1 S K_a2^H``. ``k_s`` is
``(l, m, n - 1)`` of the source from the phase centre
(:func:`~astroviper.processing_functions.coordinates.coordinate_transforms.direction_offset`).
``S`` is a flux density, the integral of the brightness over the solid angle, so
its visibility has no factor ``1 / n``: that factor belongs to a brightness per
``dl dm``. All directions are directions at rest: the aberration of light, which
scales the offsets from the phase centre that an antenna sees by up to 1e-4, is
left out, as it is in imaging.

This module holds the vectorised NumPy implementation, the reference of the tests.
:mod:`~astroviper.processing_functions.visibility_prediction.calculate_visibilities_cpp`
calls the multithreaded C++ kernel.
"""

from __future__ import annotations

import numpy as np
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.jones_beams import (
    apply_mueller,
    receptor_rotation,
    sample_jones,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    antenna_frame_coordinates,
    direction_offset,
    directional_cosines,
    meridian_convergence,
    sin_project,
)


def _broadcast_index(n: int, size: int) -> int:
    """Divisor mapping an index ``0..n-1`` onto a singleton (size 1) or full axis."""
    return n if size == 1 else 1


def calculate_visibilities_numpy(
    uvw,
    antenna1,
    antenna2,
    frequency,
    correlation_index,
    point_source_flux,
    point_source_ra_dec,
    phase_center,
    pointing,
    beam_model_map,
    packed_beam_models,
    parallactic_angle,
    elevation,
    receptor_position_angle,
    corrected_angle,
    basis,
    mueller_selection,
):
    """The equation of the module docstring for point sources.

    The arguments are those of
    :func:`~astroviper.processing_functions.simulation.calculate_visibilities.calculate_visibilities`,
    with the index (0..3) of each correlation, the pointing
    ``[n_time | 1, n_antenna | 1, 2]`` and, for each time and antenna, the
    parallactic angle and the elevation in the direction in which the antenna
    points and the position angle of its receptors there and at the phase centre.
    """
    antenna1 = np.asarray(antenna1, dtype=np.int64)
    antenna2 = np.asarray(antenna2, dtype=np.int64)
    flux = np.asarray(point_source_flux, dtype=np.complex128)
    source_ra_dec = np.asarray(point_source_ra_dec, dtype=np.float64)
    mueller_selection = np.asarray(mueller_selection, dtype=np.int64)

    n_time, n_baseline, _ = uvw.shape
    n_chan = frequency.shape[0]
    n_antenna = beam_model_map.shape[0]
    n_source = source_ra_dec.shape[1]
    if flux.shape[0] != n_source or flux.shape[3] != 4:
        raise ValueError(
            "point_source_flux must have shape [n_source, n_time | 1, n_frequency | 1, 4]."
        )

    f_src_time = _broadcast_index(n_time, source_ra_dec.shape[0])
    f_flux_time = _broadcast_index(n_time, flux.shape[1])
    f_flux_chan = _broadcast_index(n_chan, flux.shape[2])
    f_pt_time = _broadcast_index(n_time, pointing.shape[0])

    chan_index = np.arange(n_chan) // f_flux_chan
    visibility = np.zeros(
        (n_time, n_baseline, n_chan, correlation_index.size), dtype=np.complex128
    )
    jones = np.empty((n_antenna, n_chan, 4), dtype=np.complex128)
    k = direction_offset(phase_center[:, None], source_ra_dec)
    k = np.broadcast_to(k, (n_time, n_source, 3))
    antennas_of_model = [
        (packed_beam_models[i_model], np.flatnonzero(beam_model_map == i_model))
        for i_model in np.unique(beam_model_map)
    ]

    for i_time in range(n_time):
        pointing_t = np.broadcast_to(pointing[i_time // f_pt_time], (n_antenna, 2))
        correction = receptor_rotation(-corrected_angle[i_time], basis)
        for i_source in range(n_source):
            ra_dec = source_ra_dec[i_time // f_src_time, i_source]
            phase = 2 * np.pi * (uvw[i_time] @ k[i_time, i_source])  # [n_baseline]
            fringe = np.exp(1j * phase[:, None] * frequency[None, :] / SPEED_OF_LIGHT)

            lm = np.stack(
                antenna_frame_coordinates(
                    *sin_project(pointing_t, ra_dec).T, parallactic_angle[i_time]
                ),
                axis=-1,
            )  # [n_antenna, 2]
            for model, antennas in antennas_of_model:
                jones[antennas] = sample_jones(
                    model, lm[antennas], frequency, elevation[i_time, antennas]
                )
            behind = directional_cosines(pointing_t) @ directional_cosines(ra_dec) <= 0
            jones[behind] = 0.0
            rotation = receptor_rotation(
                receptor_position_angle[i_time]
                + meridian_convergence(pointing_t, ra_dec),
                basis,
            )
            jones_sky = (
                correction[:, None]
                @ jones.reshape(n_antenna, n_chan, 2, 2)
                @ rotation[:, None]
            ).reshape(n_antenna, n_chan, 4)

            source_flux = flux[i_source, i_time // f_flux_time][
                chan_index
            ]  # [n_chan, 4]
            flux_scaled = apply_mueller(
                jones_sky[antenna1],
                jones_sky[antenna2],
                source_flux[None, :, :],
                mueller_selection,
            )  # [n_baseline, n_chan, 4]
            visibility[i_time] += (
                flux_scaled[:, :, correlation_index] * fringe[:, :, None]
            )
    return visibility
