"""Visibilities from vectors and integrals: the known truth of the simulator tests.

This module shares no code and no formula with AstroVIPER. Directions are unit
vectors in three dimensions (x to right ascension 0, z to the pole). The axes of
an antenna follow from its zenith with cross products, and a rotation matrix
carries them along the great circle to a source. The polarization is that of
field vectors, and the voltage pattern of an aperture is the numerical integral
of its illumination. There is no parallactic angle, no spherical trigonometry and
no Bessel function. It is slow, and good to about 1e-13.
"""

from __future__ import annotations

from functools import cache
from math import factorial, isqrt

import numpy as np

SPEED_OF_LIGHT = 299792458.0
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


def receptor_vectors(direction, zenith, receptor_angle):
    """Unit vectors of the receptors X and Y of an antenna that points to a direction.

    X points to increasing elevation at the angle 0 and turns towards decreasing
    azimuth; Y is 90 degrees further.
    """
    azimuth, elevation = azimuth_and_elevation(direction, zenith)
    c, s = np.cos(receptor_angle), np.sin(receptor_angle)
    return c * elevation - s * azimuth, -s * elevation - c * azimuth


def field_to_receptors(receptors, direction, circular):
    """``[2, 2]`` from the field towards north and east at a direction to the receptors."""
    axes = np.stack(north_and_east(direction), axis=-1)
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
    model, pointing, zenith, receptor_angle, phase_center, source, frequency, circular
):
    """``[2, 2]`` from the polarization of a source to the corrected data of an antenna.

    The product of the correction at the phase centre, the voltage pattern and
    the orientation of the receptors at the source. All directions are vectors.
    The polarization is in the basis of receptors at position angle 0.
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
    at_source = field_to_receptors(
        [carried(vector, pointing, source) for vector in receptors], source, circular
    )
    at_center = field_to_receptors(
        receptor_vectors(phase_center, zenith, receptor_angle), phase_center, circular
    )
    at_zero = LINEAR_TO_CIRCULAR if circular else np.eye(2)
    return at_zero @ np.linalg.inv(at_center) @ pattern @ at_source @ at_zero.conj().T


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
):
    """The part of each Mueller element in the visibilities of point sources.

    Parameters
    ----------
    uvw : [n_time, n_baseline, 3], m
    flux : [n_source, 4], Jy
        In the four correlations of receptors at position angle 0.
    source_ra_dec, phase_center_ra_dec, pointing_ra_dec :
        ``[n_source, 2]``, ``[n_time, 2]`` and ``[n_time, n_antenna, 2]``, rad.
    zenith : [n_time, n_antenna, 3]
    receptor_angle, beam_model_map : [n_antenna]
    models : list of dict
        See :func:`jones_matrix`.

    Returns
    -------
    [n_time, n_baseline, n_frequency, 4, 4]
        Element ``[p, q]``: the correlation ``p`` that comes from the flux ``q``.
        The sum over ``q`` is the visibility.
    """
    n_time, n_baseline, _ = uvw.shape
    out = np.zeros((n_time, n_baseline, len(frequency), 4, 4), complex)
    sources = unit_vector(source_ra_dec)
    for t in range(n_time):
        center = unit_vector(phase_center_ra_dec[t])
        north, east = north_and_east(center)
        for s, source in enumerate(sources):
            offset = np.array(
                [source @ east, source @ north, -((source - center) @ (source - center)) / 2]
            )  # fmt: skip
            for f, nu in enumerate(frequency):
                matrices = [
                    antenna_matrix(
                        models[beam_model_map[a]],
                        unit_vector(pointing_ra_dec[t, a]),
                        zenith[t, a],
                        receptor_angle[a],
                        center,
                        source,
                        nu,
                        circular,
                    )
                    for a in range(len(beam_model_map))
                ]
                for b, (a1, a2) in enumerate(zip(antenna1, antenna2, strict=True)):
                    # K1 S K2^H as a matrix that acts on the four elements of S
                    mueller = np.kron(matrices[a1], matrices[a2].conj())
                    turns = uvw[t, b] @ offset * nu / SPEED_OF_LIGHT
                    fringe = np.exp(2j * np.pi * turns)
                    out[t, b, f] += mueller * flux[s] * fringe
    return out
