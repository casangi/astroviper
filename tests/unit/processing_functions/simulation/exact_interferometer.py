"""Visibilities from vectors and integrals: the known truth of the simulator tests.

This module shares no code and no formula with AstroVIPER. Directions are unit
vectors in three dimensions (x to right ascension 0, z to the pole). The axes of
an antenna follow from its zenith with cross products, and a rotation matrix
carries them along the great circle to a source. The polarization is that of
field vectors, and the voltage pattern of an aperture is the numerical integral
of its illumination. There is no parallactic angle, no spherical trigonometry and
no Bessel function. It is slow, and good to about 1e-13.

An array that moves sees all directions displaced: the wave vector of the light goes through
a Lorentz transformation. The mean over a channel and over an integration is a sum over
frequencies and times, between which the baselines and the antennas turn with the Earth and
the antennas can point to other places. A smoothed channel is the sum of three.
"""

from __future__ import annotations

from functools import cache
from math import factorial, isqrt

import numpy as np

SPEED_OF_LIGHT = 299792458.0
TURN_OF_THE_EARTH = 7.292115e-5  # rad/s
LINEAR_TO_CIRCULAR = np.array([[1, 1j], [1, -1j]]) / np.sqrt(2)


# ----------------------------------------------------------------------------
# directions and receptors
# ----------------------------------------------------------------------------
def unit_vector(ra_dec):
    """``[..., 3]`` unit vector of a right ascension and a declination."""
    ra, dec = np.moveaxis(np.asarray(ra_dec, dtype=np.float64), -1, 0)
    return np.stack(
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1
    )


def _normalized(vector):
    return vector / np.linalg.norm(vector)


def north_and_east(direction):
    """Unit vectors to the pole and to increasing right ascension at a direction."""
    east = _normalized(np.cross([0.0, 0.0, 1.0], direction))
    return np.cross(direction, east), east


def azimuth_and_elevation(direction, zenith):
    """Unit vectors to increasing azimuth and to increasing elevation at a direction.

    On the ground east, north and up form a right-handed system. The product of
    the direction ``cos(el) (cos(az) north + sin(az) east) + sin(el) up`` with
    ``up`` is ``cos(el) (cos(az) east - sin(az) north)``, its derivative with
    respect to the azimuth.
    """
    azimuth = _normalized(np.cross(direction, zenith))
    return azimuth, np.cross(azimuth, direction)


def carried(vector, start, end):
    """A vector carried from one direction to another along their great circle."""
    axis = np.cross(start, end)
    cross = np.cross(np.eye(3), axis)  # cross @ v is axis x v
    return vector + cross @ vector + cross @ cross @ vector / (1.0 + start @ end)


def apparent(direction, velocity):
    """The direction in which an observer sees a source.

    ``velocity`` is that of the observer, in units of the speed of light, for an observer at
    rest who sees the source in ``direction``. The wave vector of its light, with the
    frequency 1, gets a Lorentz transformation.
    """
    gamma = 1.0 / np.sqrt(1.0 - velocity @ velocity)
    along = -direction @ velocity
    wave = -direction + (gamma**2 / (1.0 + gamma) * along - gamma) * velocity
    return -wave / (gamma * (1.0 - along))


def seen(direction, velocity):
    """The apparent direction, and the vectors to north and east at the true direction,
    carried there. The field of a wave keeps its angle to them."""
    there = apparent(direction, velocity)
    return there, [
        carried(axis, direction, there) for axis in north_and_east(direction)
    ]


def turned(vector, time, pole=(0.0, 0.0, 1.0)):
    """Vectors ``[..., 3]`` that turn with the Earth about its axis ``pole``, some time (s)
    later."""
    angle = TURN_OF_THE_EARTH * time
    along = np.multiply.outer(vector @ np.asarray(pole), pole)
    across = np.cross(pole, vector)
    return along + np.cos(angle) * (vector - along) + np.sin(angle) * across


def receptor_vectors(direction, zenith, receptor_angle):
    """Unit vectors of the receptors X and Y of an antenna that points to a direction.

    X points to increasing elevation at the angle 0 and turns towards decreasing
    azimuth; Y is 90 degrees further.
    """
    azimuth, elevation = azimuth_and_elevation(direction, zenith)
    c, s = np.cos(receptor_angle), np.sin(receptor_angle)
    return c * elevation - s * azimuth, -s * elevation - c * azimuth


def field_to_receptors(receptors, direction, circular, axes=None):
    """``[2, 2]`` from the field towards north and east at a direction to the receptors.

    ``axes`` are the vectors to north and east if they are not those of the direction.
    """
    axes = np.stack(axes or north_and_east(direction), axis=-1)
    matrix = np.stack(receptors) @ axes
    return LINEAR_TO_CIRCULAR @ matrix if circular else matrix


# ----------------------------------------------------------------------------
# voltage patterns
# ----------------------------------------------------------------------------
def disc_points(n_radius=40, n_angle=96, inner_radius=0.0):
    """``rho``, ``theta`` and the weights of an integral over the unit disc or a ring."""
    node, weight = np.polynomial.legendre.leggauss(n_radius)
    rho = inner_radius + (1.0 - inner_radius) * (node + 1.0) / 2.0
    theta = 2.0 * np.pi * np.arange(n_angle) / n_angle
    weight = weight * (1.0 - inner_radius) / 2.0 * rho * 2.0 * np.pi / n_angle
    rho, theta = np.meshgrid(rho, theta, indexing="ij")
    return rho, theta, np.broadcast_to(weight[:, None], rho.shape)


def zernike_polynomial(j, rho, theta):
    """The OSA/ANSI polynomial ``j`` with unit mean square over the disc, from factorials."""
    n = (isqrt(8 * j + 1) - 1) // 2
    m = 2 * j - n * (n + 2)
    a = abs(m)
    radial = sum(
        (-1) ** s
        * factorial(n - s)
        / (factorial(s) * factorial((n + a) // 2 - s) * factorial((n - a) // 2 - s))
        * rho ** (n - 2 * s)
        for s in range((n - a) // 2 + 1)
    )
    norm = np.sqrt((n + 1) * (1 if m == 0 else 2))
    return norm * radial * (np.cos(a * theta) if m >= 0 else np.sin(a * theta))


@cache
def zernike_basis(index):
    """The points of :func:`disc_points` and the polynomials ``index`` (a tuple) there."""
    points = disc_points()
    return points, np.stack([zernike_polynomial(j, *points[:2]) for j in index])


def aperture_transform(illumination, points, k_x, k_y):
    """``integral of illumination(x, y) exp(i (k_x x + k_y y)) dx dy`` over the points."""
    rho, theta, weight = points
    phase = k_x * rho * np.cos(theta) + k_y * rho * np.sin(theta)
    return np.sum(illumination * weight * np.exp(1j * phase), axis=(-2, -1))


def _linear_weights(grid, value):
    """Weight of each row of a grid in a linear interpolation, the end rows outside."""
    return np.array([np.interp(value, grid, row) for row in np.eye(len(grid))])


def jones_matrix(model, l, m, frequency, elevation):  # noqa: E741
    """``[2, 2]`` Jones matrix of a model in the basis of its receptors.

    A model is a dict of an obscured disc (``dish_diameter``,
    ``blockage_diameter``) or of Zernike coefficients (``elevation[n_elevation]``,
    ``frequency[n_frequency]``, ``index[n]``,
    ``coefficients[n_elevation, n_frequency, 2, 2, n]``, ``radius`` and
    ``axis_ratio[n_elevation, n_frequency]``), both with ``max_radius_1ghz``.
    """
    if np.hypot(l, m) >= model["max_radius_1ghz"] * 1e9 / frequency:
        return np.zeros((2, 2), complex)
    k = 2.0 * np.pi * frequency / SPEED_OF_LIGHT
    if "dish_diameter" in model:
        hole = model["blockage_diameter"] / model["dish_diameter"]
        points = disc_points(inner_radius=hole)
        radius = model["dish_diameter"] / 2.0
        uniform = np.ones(points[0].shape) / (np.pi * (1.0 - hole**2))
        return aperture_transform(uniform, points, k * radius * l, k * radius * m) * (
            np.eye(2)
        )
    at_elevation = _linear_weights(model["elevation"], elevation)
    at_frequency = _linear_weights(model["frequency"], frequency)
    # The matrix on the axis is the integral of the illumination, pi times term 0.
    on_axis = np.pi * model["coefficients"][..., list(model["index"]).index(0)]
    relative = np.einsum("efab,efbcj->efacj", np.linalg.inv(on_axis), model["coefficients"])  # fmt: skip
    coefficients = np.einsum("e,f,efacj->acj", at_elevation, at_frequency, relative)
    radius = at_elevation @ model["radius"] @ at_frequency
    axis_ratio = at_elevation @ model["axis_ratio"] @ at_frequency
    points, basis = zernike_basis(tuple(int(j) for j in model["index"]))
    illumination = np.tensordot(coefficients, basis, axes=1)
    return aperture_transform(
        illumination, points, k * radius * l, k * radius * axis_ratio * m
    )


# ----------------------------------------------------------------------------
# visibilities
# ----------------------------------------------------------------------------
def antenna_matrix(
    model, pointing, zenith, receptor_angle, source, axes, frequency, circular
):
    """``[2, 2]`` from the field of a source to the receptors of an antenna.

    The product of the voltage pattern and the orientation of the receptors at the source.
    All directions are vectors, those that the antenna sees. ``axes`` are the vectors to
    which the field refers.
    """
    azimuth, elevation = azimuth_and_elevation(pointing, zenith)
    pattern = jones_matrix(
        model,
        source @ azimuth,
        source @ elevation,
        frequency,
        np.arcsin(pointing @ zenith),
    )
    receptors = receptor_vectors(pointing, zenith, receptor_angle)
    receptors = [carried(vector, pointing, source) for vector in receptors]
    return pattern @ field_to_receptors(receptors, source, circular, axes)


def mean_over(width, n_point):
    """Offsets from the middle of an interval and weights, for the mean over it. With 6
    points the error is 1e-11 if a phase changes by 0.4 turns in the interval."""
    if width == 0.0:
        return [(0.0, 1.0)]
    node, weight = np.polynomial.legendre.leggauss(n_point)
    return list(zip(width * node / 2.0, weight / 2.0, strict=True))


def mueller_terms(
    uvw,
    antenna1,
    antenna2,
    frequency,
    circular,
    flux,
    source_ra_dec,
    phase_center_ra_dec,
    pointing_ra_dec,
    zenith,
    receptor_angle,
    models,
    beam_model_map,
    *,
    velocity=None,
    channel_width=0.0,
    hanning_smoothing=False,
    integration_time=0.0,
    pointing_rate=None,
    pole=(0.0, 0.0, 1.0),
    n_point=6,
):
    """The part of each Mueller element in the visibilities of point sources.

    Parameters
    ----------
    uvw : [n_time, n_baseline, 3], m
        In the middle of each integration.
    flux : [n_source, 4], Jy
        In the four correlations of receptors at position angle 0.
    source_ra_dec, phase_center_ra_dec, pointing_ra_dec :
        ``[n_source, 2]``, ``[n_time, 2]`` and ``[n_time, n_antenna, 2]``, rad.
    zenith : [n_time, n_antenna, 3]
    receptor_angle, beam_model_map : [n_antenna]
    models : list of dict
        See :func:`jones_matrix`.
    velocity : [n_time, 3], optional
        Velocity of the array in units of the speed of light. All directions above are those
        of an observer at rest; the array sees them displaced (:func:`apparent`) and measures
        ``frequency``. ``uvw`` are along the axes east, north and to the source of the phase
        centre after they are carried to its apparent place.
    channel_width : float, Hz
        The visibilities are the mean over a channel of this width.
    hanning_smoothing : bool
        They are not this mean, but 1/4, 1/2 and 1/4 of those at the middle of the channel
        before, of the channel itself and of the one after it. The correlator measures delays
        up to half a turn over a channel: a source with a longer one has no signal in any.
    integration_time : float or [n_time], s
        They are the mean over this time, in which the baselines and the antennas turn with
        the Earth. The fringes are stopped at the phase centre at all times. The correction
        for the parallactic angle is that of the middle.
    pointing_rate : [n_time, n_antenna, 2], rad/s, optional
        Change of the right ascension and declination of the pointings in an integration.
    pole : [3]
        Unit vector along the axis of the Earth, by default the pole of the catalogue.
    n_point : int
        Number of the frequencies and of the times in the two means (:func:`mean_over`).

    Returns
    -------
    [n_time, n_baseline, n_frequency, 4, 4]
        Element ``[p, q]``: the correlation ``p`` that comes from the flux ``q``.
        The sum over ``q`` is the visibility.
    """
    n_time, n_baseline, _ = uvw.shape
    antennas = range(len(beam_model_map))
    out = np.zeros((n_time, n_baseline, len(frequency), 4, 4), complex)
    at_zero = LINEAR_TO_CIRCULAR if circular else np.eye(2)
    if velocity is None:
        velocity = np.zeros((n_time, 3))
    if pointing_rate is None:
        pointing_rate = np.zeros(np.shape(pointing_ra_dec))
    integration_time = np.broadcast_to(integration_time, n_time)
    in_channel, largest_path = mean_over(channel_width, n_point), np.inf
    if hanning_smoothing:
        in_channel = [(-channel_width, 0.25), (0.0, 0.5), (channel_width, 0.25)]
        largest_path = SPEED_OF_LIGHT / (2.0 * channel_width)
    for t in range(n_time):
        center, (north, east) = seen(unit_vector(phase_center_ra_dec[t]), velocity[t])
        frame = np.stack([east, north, center])
        vertical = np.stack([apparent(zenith[t, a], velocity[t]) for a in antennas])
        corrections = [
            np.linalg.inv(
                field_to_receptors(
                    receptor_vectors(center, vertical[a], receptor_angle[a]),
                    center,
                    circular,
                    [north, east],
                )
            )
            for a in antennas
        ]
        sources = [seen(source, velocity[t]) for source in unit_vector(source_ra_dec)]
        for later, part_of_time in mean_over(integration_time[t], n_point):
            uvw_now = turned(uvw[t] @ frame, later, pole) @ frame.T
            up = turned(vertical, later, pole)
            pointing = [
                apparent(
                    unit_vector(pointing_ra_dec[t, a] + later * pointing_rate[t, a]),
                    velocity[t],
                )
                for a in antennas
            ]
            for s, (source, axes) in enumerate(sources):
                offset = np.array(
                    [source @ east, source @ north, -((source - center) @ (source - center)) / 2]
                )  # fmt: skip
                for f, middle in enumerate(frequency):
                    for above, part_of_channel in in_channel:
                        nu = middle + above
                        matrices = [
                            at_zero
                            @ corrections[a]
                            @ antenna_matrix(
                                models[beam_model_map[a]],
                                pointing[a],
                                up[a],
                                receptor_angle[a],
                                source,
                                axes,
                                nu,
                                circular,
                            )
                            @ at_zero.conj().T
                            for a in antennas
                        ]
                        for b, (a1, a2) in enumerate(
                            zip(antenna1, antenna2, strict=True)
                        ):
                            path = uvw_now[b] @ offset
                            if abs(path) >= largest_path:
                                continue
                            # K1 S K2^H as a matrix that acts on the four elements of S
                            mueller = np.kron(matrices[a1], matrices[a2].conj())
                            turns = path * nu / SPEED_OF_LIGHT
                            fringe = np.exp(2j * np.pi * turns)
                            part = part_of_time * part_of_channel
                            out[t, b, f] += mueller * flux[s] * (part * fringe)
    return out
