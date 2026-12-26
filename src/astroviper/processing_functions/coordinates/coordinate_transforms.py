"""Celestial-sphere / image-plane coordinate transforms.

All angles are in radians and all functions are vectorised NumPy.  The coordinate convention is
the one of the Measurement Set v2/v3 definition (casacore note 264, p. 12): the
``Z`` axis points to the north celestial pole, ``X`` to the east (``ra = pi/2,
dec = 0``) and ``-Y`` to the vernal equinox; ``uvw`` is aligned with ``XYZ`` when
the source is at ``ra = 0, dec = pi/2``.
"""

from __future__ import annotations

import numpy as np


def rotation_matrix_x(theta: float) -> np.ndarray:
    """Right-handed rotation matrix about the ``x`` axis by ``theta`` radians."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rotation_matrix_y(psi: float) -> np.ndarray:
    """Right-handed rotation matrix about the ``y`` axis by ``psi`` radians."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rotation_matrix_z(phi: float) -> np.ndarray:
    """Right-handed rotation matrix about the ``z`` axis by ``phi`` radians."""
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def directional_cosines(ra_dec: np.ndarray) -> np.ndarray:
    """Direction cosines ``(l, m, n)`` of sky positions.

    Parameters
    ----------
    ra_dec : np.ndarray, [..., 2], radians
        Right ascension and declination.

    Returns
    -------
    np.ndarray, [..., 3]
        ``l = sin(ra) cos(dec)``, ``m = -cos(ra) cos(dec)``, ``n = sin(dec)``.
    """
    ra_dec = np.asarray(ra_dec, dtype=np.float64)
    ra, dec = ra_dec[..., 0], ra_dec[..., 1]
    cos_dec = np.cos(dec)
    return np.stack([np.sin(ra) * cos_dec, -np.cos(ra) * cos_dec, np.sin(dec)], axis=-1)


def sin_project(ra_dec_center: np.ndarray, ra_dec: np.ndarray) -> np.ndarray:
    """Orthographic (SIN) projection of sky positions onto the tangent plane.

    See equation 10 of AIPS memo 27 (http://tdc-www.harvard.edu/wcstools/aips27.pdf).

    Parameters
    ----------
    ra_dec_center : np.ndarray, [..., 2], radians
        Right ascension and declination of the projection (image) centre, one or,
        for example, one per antenna.
    ra_dec : np.ndarray, [..., 2], radians
        Positions on the celestial sphere; the leading dimensions broadcast with
        those of ``ra_dec_center``.

    Returns
    -------
    np.ndarray, [..., 2]
        Direction cosines ``(l, m)`` on the image plane.
    """
    ra_dec = np.asarray(ra_dec, dtype=np.float64)
    ra_dec_center = np.asarray(ra_dec_center, dtype=np.float64)
    ra_o, dec_o = ra_dec_center[..., 0], ra_dec_center[..., 1]
    ra, dec = ra_dec[..., 0], ra_dec[..., 1]
    d_ra = ra - ra_o
    l = np.cos(dec) * np.sin(d_ra)  # noqa: E741
    m = np.sin(dec) * np.cos(dec_o) - np.cos(dec) * np.sin(dec_o) * np.cos(d_ra)
    return np.stack([l, m], axis=-1)


def inverse_sin_project(ra_dec_center: np.ndarray, lm: np.ndarray) -> np.ndarray:
    """Inverse orthographic (SIN) projection from the tangent plane to the sphere.

    See section 3.2.2 of AIPS memo 27.

    Parameters
    ----------
    ra_dec_center : np.ndarray, [..., 2], radians
        Right ascension and declination of the projection (image) centre, one or,
        for example, one per antenna.
    lm : np.ndarray, [..., 2]
        Direction cosines ``(l, m)`` on the image plane; the leading dimensions broadcast
        with those of ``ra_dec_center``.

    Returns
    -------
    np.ndarray, [..., 2], radians
        Right ascension and declination.
    """
    lm = np.asarray(lm, dtype=np.float64)
    ra_dec_center = np.asarray(ra_dec_center, dtype=np.float64)
    ra_o, dec_o = ra_dec_center[..., 0], ra_dec_center[..., 1]
    l, m = lm[..., 0], lm[..., 1]  # noqa: E741
    n = np.sqrt(1.0 - l**2 - m**2)
    # Components of the direction at right angles to the axis of the poles, and along it.
    from_axis = n * np.cos(dec_o) - m * np.sin(dec_o)
    along_axis = m * np.cos(dec_o) + n * np.sin(dec_o)
    ra = ra_o + np.arctan2(l, from_axis)
    dec = np.arctan2(along_axis, np.hypot(l, from_axis))
    return np.stack([ra, dec], axis=-1)


def tan_project(ra_dec_center: np.ndarray, ra_dec: np.ndarray) -> np.ndarray:
    """Gnomonic (TAN) projection of sky positions onto the tangent plane.

    See equation 9 of AIPS memo 27.

    Parameters
    ----------
    ra_dec_center : np.ndarray, [2], radians
        Right ascension and declination of the projection centre.
    ra_dec : np.ndarray, [..., 2], radians
        Positions on the celestial sphere.

    Returns
    -------
    np.ndarray, [..., 2]
        Tangent-plane coordinates ``(l, m)``.
    """
    ra_dec = np.asarray(ra_dec, dtype=np.float64)
    ra_o, dec_o = float(ra_dec_center[0]), float(ra_dec_center[1])
    ra, dec = ra_dec[..., 0], ra_dec[..., 1]
    d_ra = ra - ra_o
    div = np.sin(dec) * np.sin(dec_o) + np.cos(dec) * np.cos(dec_o) * np.cos(d_ra)
    l = np.cos(dec) * np.sin(d_ra) / div  # noqa: E741
    m = (np.sin(dec) * np.cos(dec_o) - np.cos(dec) * np.sin(dec_o) * np.cos(d_ra)) / div
    return np.stack([l, m], axis=-1)


def sin_pixel_to_celestial_coord(
    ra_dec_center: np.ndarray,
    image_size: np.ndarray,
    cell_size: np.ndarray,
    pixel: np.ndarray,
) -> np.ndarray:
    """Convert (fractional) pixel coordinates of a SIN-projected image to sky positions.

    The reference pixel is ``image_size // 2``.

    Parameters
    ----------
    ra_dec_center : np.ndarray, [2], radians
        Right ascension and declination of the image centre.
    image_size : np.ndarray, [2]
        Number of pixels along ``l`` and ``m``.
    cell_size : np.ndarray, [2], radians
        Pixel size along ``l`` and ``m`` (``cell_size[0]`` is normally negative
        because right ascension increases to the left).
    pixel : np.ndarray, [..., 2]
        Pixel coordinates.

    Returns
    -------
    np.ndarray, [..., 2], radians
        Right ascension and declination.
    """
    image_center = np.asarray(image_size) // 2
    lm = (np.asarray(pixel, dtype=np.float64) - image_center) * np.asarray(cell_size)
    return inverse_sin_project(ra_dec_center, lm)


def celestial_coord_to_sin_pixel(
    ra_dec_center: np.ndarray,
    image_size: np.ndarray,
    cell_size: np.ndarray,
    ra_dec: np.ndarray,
) -> np.ndarray:
    """Convert sky positions to (fractional) pixel coordinates of a SIN-projected image.

    Inverse of :func:`sin_pixel_to_celestial_coord`.
    """
    image_center = np.asarray(image_size) // 2
    lm = sin_project(ra_dec_center, ra_dec)
    return lm / np.asarray(cell_size) + image_center


def calculate_uvw_rotation(
    ra_dec_center: np.ndarray, ra_dec: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rotation matrix and rotated direction vector for a source offset from the phase centre.

    Used to evaluate the interferometer phase of a point source at ``ra_dec``
    for baselines whose ``uvw`` are defined relative to ``ra_dec_center``::

        phase = 2 pi * lmn_rot . (uvw @ uvw_rotation_matrix) * frequency / c

    Parameters
    ----------
    ra_dec_center : np.ndarray, [2], radians
        Phase centre.
    ra_dec : np.ndarray, [2], radians
        Source position.

    Returns
    -------
    uvw_rotation_matrix : np.ndarray, [3, 3]
    lmn_rot : np.ndarray, [3]
        The direction of the source minus that of the phase centre, along the
        axes of ``u``, ``v`` and ``w`` at the source: ``(-l, -m, 1 - n)`` with
        ``(l, m, n)`` the direction cosines of the phase centre at the source.
    """
    ra_dec_center = np.asarray(ra_dec_center, dtype=np.float64)
    ra_dec = np.asarray(ra_dec, dtype=np.float64)
    uvw_rotation_matrix = (
        rotation_matrix_x(-(np.pi / 2 - ra_dec_center[1]))
        @ rotation_matrix_z(ra_dec[0] - ra_dec_center[0])
        @ rotation_matrix_x(np.pi / 2 - ra_dec[1])
    )
    out_rotation_matrix = rotation_matrix_x(
        -(np.pi / 2 - ra_dec[1])
    ) @ rotation_matrix_z(-ra_dec[0])
    lmn_out = directional_cosines(ra_dec)
    lmn_in = directional_cosines(ra_dec_center)
    lmn_rot = out_rotation_matrix @ (lmn_out - lmn_in)
    return uvw_rotation_matrix, lmn_rot


def direction_offset(ra_dec_center: np.ndarray, ra_dec: np.ndarray) -> np.ndarray:
    """``(l, m, n - 1)`` of sky positions from a reference direction.

    The interferometer phase of a source at ``ra_dec`` for a baseline whose
    ``uvw`` (m) belongs to ``ra_dec_center`` is ``2 pi`` times the product of
    ``uvw`` and this vector times ``frequency / c``. The error of each component
    is a few units in the last place, also close to the reference direction.

    Parameters
    ----------
    ra_dec_center : np.ndarray, [..., 2], radians
        Right ascension and declination of the reference direction.
    ra_dec : np.ndarray, [..., 2], radians
        Positions on the celestial sphere; the leading dimensions broadcast with
        those of ``ra_dec_center``.

    Returns
    -------
    np.ndarray, [..., 3]
        Direction cosines towards east and north, and the one towards the
        reference direction minus 1.
    """
    ra_dec = np.asarray(ra_dec, dtype=np.float64)
    ra_dec_center = np.asarray(ra_dec_center, dtype=np.float64)
    dec_o, dec = ra_dec_center[..., 1], ra_dec[..., 1]
    d_ra, d_dec = ra_dec[..., 0] - ra_dec_center[..., 0], dec - dec_o
    haversine_ra = np.cos(dec) * np.sin(d_ra / 2) ** 2
    return np.stack(
        np.broadcast_arrays(
            np.cos(dec) * np.sin(d_ra),
            np.sin(d_dec) + 2 * np.sin(dec_o) * haversine_ra,
            -2 * (np.sin(d_dec / 2) ** 2 + np.cos(dec_o) * haversine_ra),
        ),
        axis=-1,
    )


def sky_frames(ra_dec: np.ndarray, velocity: np.ndarray | None = None) -> np.ndarray:
    """Directions on the sky, and the directions of the east and the north there.

    Parameters
    ----------
    ra_dec : np.ndarray, [..., 2], radians
        Right ascension and declination, as an observer at rest sees them.
    velocity : np.ndarray, [..., 3], optional
        Velocity of an observer in units of the speed of light, along the axes of the
        result. ``None``: at rest.

    Returns
    -------
    np.ndarray, [..., 3, 3]
        Unit vectors as rows: towards the direction, to the east and to the north. x points
        to right ascension 0 and declination 0, z to the pole.

    Notes
    -----
    An observer who moves sees every direction displaced (:func:`seen_directions`) on its
    great circle to the direction of the velocity. The east and the north are carried along
    this circle, as the polarization of the light is. So they are those of the catalogue, and
    not those of the pole at the displaced place.
    """
    ra_dec = np.asarray(ra_dec, dtype=np.float64)
    ra, dec = ra_dec[..., 0], ra_dec[..., 1]
    cos_ra, sin_ra, cos_dec, sin_dec = np.cos(ra), np.sin(ra), np.cos(dec), np.sin(dec)
    toward = np.stack([cos_ra * cos_dec, sin_ra * cos_dec, sin_dec], axis=-1)
    axes = np.stack(
        [
            np.stack([-sin_ra, cos_ra, np.zeros_like(ra)], axis=-1),
            np.stack([-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec], axis=-1),
        ],
        axis=-2,
    )
    if velocity is not None:
        seen = seen_directions(toward, velocity)
        # An axis x at s, carried to s' on the great circle: x - x . s' (s + s') / (1 + s . s').
        between = 1.0 + np.sum(toward * seen, axis=-1, keepdims=True)
        along = np.einsum("...ij,...j->...i", axes, seen) / between
        both = (toward + seen)[..., None, :]
        axes = axes - along[..., None] * both
        toward = seen
    return np.concatenate([toward[..., None, :], axes], axis=-2)


def seen_directions(toward: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """The directions in which an observer who moves sees sources (aberration of light).

    Parameters
    ----------
    toward : np.ndarray, [..., 3]
        Unit vectors to the sources, for an observer at rest.
    velocity : np.ndarray, [..., 3]
        Velocity ``b`` of the observer in units of the speed of light, along the same axes.

    Returns
    -------
    np.ndarray, [..., 3]
        The unit vectors ``(s / gamma + (1 + gamma b . s / (1 + gamma)) b) / (1 + b . s)``, with
        ``gamma = 1 / sqrt(1 - b^2)``.
    """
    velocity = np.asarray(velocity, dtype=np.float64)
    inverse_gamma = np.sqrt(1.0 - np.sum(velocity**2, axis=-1, keepdims=True))
    along = np.sum(toward * velocity, axis=-1, keepdims=True)
    of_velocity = 1.0 + along / (1.0 + inverse_gamma)
    return (inverse_gamma * toward + of_velocity * velocity) / (1.0 + along)


def antenna_frame_coordinates(
    l: np.ndarray,  # noqa: E741
    m: np.ndarray,
    parallactic_angle: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Direction cosines on the sky as an antenna with an altitude azimuth mount sees them.

    Both pairs are measured from the direction in which the antenna points. In
    the frame of the antenna ``l`` points to increasing azimuth and ``m`` to
    increasing elevation. This frame is the mirror image of the sky with east to
    the left, so the transformation is a rotation and a reflection, and it is
    its own inverse.

    Parameters
    ----------
    l, m : np.ndarray
        Direction cosines towards east and north.
    parallactic_angle : np.ndarray (broadcastable), rad
        Position angle, from north through east, of the direction to the zenith.

    Returns
    -------
    l, m : np.ndarray
        Direction cosines towards increasing azimuth and increasing elevation.
    """
    c, s = np.cos(parallactic_angle), np.sin(parallactic_angle)
    return -c * l + s * m, s * l + c * m


def meridian_convergence(ra_dec_center: np.ndarray, ra_dec: np.ndarray) -> np.ndarray:
    """Turn of north between a reference direction and other directions.

    An axis with the position angle ``p`` at ``ra_dec_center``, carried along
    the great circle to ``ra_dec``, has there the position angle ``p`` plus
    this angle: the great circle itself does not turn, but north does. Near
    the reference direction the angle is ``(ra - ra_center) sin(dec)``.

    Parameters
    ----------
    ra_dec_center : np.ndarray, [..., 2], rad
        Right ascension and declination of the reference direction.
    ra_dec : np.ndarray, [..., 2], rad
        Right ascension and declination; the leading dimensions broadcast with
        those of ``ra_dec_center``.

    Returns
    -------
    np.ndarray, [...], rad
    """
    ra_o, dec_o = np.moveaxis(np.asarray(ra_dec_center, dtype=np.float64), -1, 0)
    ra, dec = np.moveaxis(np.asarray(ra_dec, dtype=np.float64), -1, 0)
    half_ra = 0.5 * (ra - ra_o)
    return 2.0 * np.arctan2(
        np.sin(half_ra) * np.sin(0.5 * (dec_o + dec)),
        np.cos(half_ra) * np.cos(0.5 * (dec_o - dec)),
    )


def tangent_plane_uvw(
    uvw: np.ndarray, phase_center_ra_dec: np.ndarray, tangent_point_ra_dec: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Baselines of several phase centres for an image that all of them share.

    With ``(l_0, m_0, n_0)`` the direction cosines of the phase centre at the tangent
    point, and ``(u_1, v_1, w_1)`` a baseline in the axes of the tangent point, the result
    is ``(u_1 - w_1 l_0 / n_0, v_1 - w_1 m_0 / n_0, w_1 / n_0)``. The phase of a source at
    ``(l, m)`` and at the angle ``theta`` from the phase centre is then exactly::

        2 pi (u (l - l_0) + v (m - m_0) + w (cos(theta) - 1)) frequency / c

    so that near its phase centre a field has no term with ``w``.

    Parameters
    ----------
    uvw : np.ndarray, [n_time, n_baseline, 3], m
        About the phase centre of its time.
    phase_center_ra_dec : np.ndarray, [n_time, 2], rad
    tangent_point_ra_dec : np.ndarray, [2], rad
        Right ascension and declination of ``l = m = 0`` of the image.

    Returns
    -------
    uvw_tangent_plane : np.ndarray, [n_time, n_baseline, 3] float64, m
    phase_center_lm : np.ndarray, [n_time, 2]
        ``(l_0, m_0)`` of each time.
    """
    centers, center_of_time = np.unique(
        phase_center_ra_dec, axis=0, return_inverse=True
    )
    rotations = [
        calculate_uvw_rotation(center, tangent_point_ra_dec) for center in centers
    ]
    uvw_rotation, direction = (
        np.stack(values)[center_of_time] for values in zip(*rotations, strict=True)
    )
    # direction is (-l_0, -m_0, 1 - n_0)
    n = 1.0 - direction[:, None, 2:]
    uvw_tangent_plane = uvw @ uvw_rotation
    uvw_tangent_plane[..., :2] += (
        uvw_tangent_plane[..., 2:] * direction[:, None, :2] / n
    )
    uvw_tangent_plane[..., 2:] /= n
    return uvw_tangent_plane, -direction[:, :2]
