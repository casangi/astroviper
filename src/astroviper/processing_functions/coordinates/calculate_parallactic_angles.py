"""Orientation of the antennas: zenith, parallactic angle, elevation and receptors, and
their velocity."""

from __future__ import annotations

import functools
from collections.abc import Sequence

import numpy as np
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    seen_directions,
    sky_frames,
)
from astroviper.utils.polarization_labels import polarization_basis

EARTH_ROTATION_RATE = 7.292115e-5  # rad/s
NORTH_POLE = (0.0, 0.0, 6356752.3142)  # ITRF, on the WGS84 ellipsoid (m)
# Frames of a right ascension and declination, the values of a direction_frame.
DIRECTION_FRAMES = ("icrs", "fk5")


def azimuth_axis_positions(
    antenna_position: np.ndarray,
    site_position: np.ndarray,
    parallactic_angle_site: str,
    mount: str | np.ndarray = "ALT-AZ",
) -> np.ndarray:
    """Position whose vertical is the azimuth axis of each antenna.

    The hour axis of an equatorial mount is parallel to the axis of the Earth, so
    this mount is an altitude azimuth mount at the north pole.

    Parameters
    ----------
    antenna_position : np.ndarray, [n_antenna, 3], m
        ITRF geocentric antenna positions.
    site_position : np.ndarray, [3], m
        ITRF geocentric reference position of the array.
    parallactic_angle_site : {"antenna", "array"}
        ``"antenna"``: each antenna stands on its own horizon. ``"array"``: the
        mounts are parallel, on foundations that follow the horizon at
        ``site_position``, so that all antennas have one parallactic angle.
    mount : str or np.ndarray of str, [n_antenna]
        MSv4 name of the mount of each antenna. ``"EQUATORIAL"`` gives the north
        pole; every other mount stands on the horizon.

    Returns
    -------
    np.ndarray, [n_antenna, 3], m
        The positions for :func:`calculate_zenith_directions`.

    Raises
    ------
    ValueError
        If ``parallactic_angle_site`` is not one of the two.
    """
    antenna_position = np.asarray(antenna_position, dtype=np.float64)
    if parallactic_angle_site not in ("antenna", "array"):
        raise ValueError(
            "parallactic_angle_site must be 'antenna' or 'array', got "
            f"{parallactic_angle_site!r}."
        )
    position = (
        antenna_position if parallactic_angle_site == "antenna" else site_position
    )
    equatorial = np.broadcast_to(mount, antenna_position.shape[:1]) == "EQUATORIAL"
    return np.where(equatorial[:, None], NORTH_POLE, position)


def calculate_zenith_directions(
    time: np.ndarray,
    antenna_position: np.ndarray,
    direction_frame: str = "icrs",
) -> np.ndarray:
    """Direction to the zenith of every antenna in the frame of the sky directions.

    The zenith is the direction of the azimuth axis: the normal of the WGS84
    ellipsoid at the antenna, or at the place that
    :func:`azimuth_axis_positions` gives for parallel and equatorial mounts. The
    direction in ``direction_frame`` is that of a source that appears there:
    precession, nutation, Earth rotation, polar motion and the aberration of
    light are included, refraction is not.

    Parameters
    ----------
    time : np.ndarray, [n_time]
        UTC times (ISO strings ``YYYY-MM-DDTHH:MM:SS.SSS`` or unix seconds).
    antenna_position : np.ndarray, [n_antenna, 3], m
        ITRF geocentric antenna positions, or :func:`azimuth_axis_positions`.
    direction_frame : str
        Astropy frame of the result (``"icrs"`` or ``"fk5"``).

    Returns
    -------
    np.ndarray, [n_time, n_antenna, 3]
        Unit vectors: x to right ascension 0 and declination 0, z to the pole.

    Notes
    -----
    The nutation series is evaluated once for each time. Astropy's own
    transformation from the horizontal frame evaluates it for each time and
    antenna. It gives the same directions to 1e-7 rad when the zenith is more than
    25 degrees from the Sun, whose deflection of light (up to 1e-5 rad) is left
    out here.
    """
    import astropy.coordinates as coord
    import astropy.units as u

    antenna_position = np.asarray(antenna_position, dtype=np.float64)
    location = coord.EarthLocation.from_geocentric(*(antenna_position.T * u.m))
    vertical = _unit_vector(location.lon.rad, location.lat.rad)  # ITRF
    obstime, rotation = _rotation_of_the_earth(time)
    apparent = np.einsum("tij,aj->tai", rotation, vertical)
    velocity = _velocities(obstime, rotation, antenna_position)
    zenith = _remove_aberration(apparent, velocity)

    if direction_frame != "icrs":
        zenith = coord.SkyCoord(
            coord.CartesianRepresentation(np.moveaxis(zenith, -1, 0)), frame="icrs"
        ).transform_to(direction_frame)
        zenith = np.moveaxis(zenith.cartesian.xyz.value, 0, -1)
    return zenith


def calculate_antenna_velocities(
    time: np.ndarray, antenna_position: np.ndarray
) -> np.ndarray:
    """Velocity of every antenna against the barycentre of the solar system.

    It is that of the Earth, up to 1.01e-4 of the speed of light, and that of its rotation,
    up to 1.6e-6.

    Parameters
    ----------
    time, antenna_position : np.ndarray
        As for :func:`calculate_zenith_directions`.

    Returns
    -------
    np.ndarray, [n_time, n_antenna, 3]
        In units of the speed of light, along the axes of ICRS: x to right ascension 0 and
        declination 0, z to the pole.
    """
    return _velocities(
        *_rotation_of_the_earth(time), np.asarray(antenna_position, dtype=np.float64)
    )


def calculate_earth_rotation(time: np.ndarray) -> np.ndarray:
    """The rotation of the Earth, as a vector along its axis.

    Parameters
    ----------
    time : np.ndarray, [n_time]
        As for :func:`calculate_zenith_directions`.

    Returns
    -------
    np.ndarray, [n_time, 3], rad / s
        Along the axes of ICRS. The axis is that of the date, 2.6e-3 rad from the pole of ICRS
        in the year 2027.
    """
    _, rotation = _rotation_of_the_earth(time)
    return EARTH_ROTATION_RATE * rotation[:, :, 2]


def aberration_scale(velocity: np.ndarray, ra_dec: np.ndarray) -> np.ndarray:
    """Scale of the sky around a direction for an observer who moves.

    Parameters
    ----------
    velocity : np.ndarray, [..., 3]
        In units of the speed of light, along the axes of the frame of ``ra_dec``.
    ra_dec : np.ndarray, [..., 2], rad
        Right ascension and declination of the direction.

    Returns
    -------
    np.ndarray, [...]
        Small distances on the sky that the observer sees, over those that an observer at
        rest sees: ``1 / (gamma (1 + velocity . s))``, with ``s`` the unit vector of the
        direction and ``gamma = 1 / sqrt(1 - velocity^2)``. It is also the ratio of the
        frequencies that an observer at rest and this one measure, below 1 if this one
        moves towards the source.
    """
    velocity = np.asarray(velocity, dtype=np.float64)
    ra, dec = np.moveaxis(np.asarray(ra_dec, dtype=np.float64), -1, 0)
    inverse_gamma = np.sqrt(1.0 - np.sum(velocity**2, axis=-1))
    return inverse_gamma / (1.0 + np.sum(velocity * _unit_vector(ra, dec), axis=-1))


def _rotation_of_the_earth(time):
    """The astropy times of ``time`` ([n_time], ISO strings or unix seconds, UTC) and
    ``[n_time, 3, 3]`` the rotation from ITRF to GCRS at each of them, which cannot be
    changed."""
    time = np.asarray(time)
    time = time.astype(np.float64 if np.issubdtype(time.dtype, np.number) else str)
    return _astropy_times(time), _rotation_at(time.tobytes(), time.dtype.str)


def _astropy_times(time):
    """The astropy times of unix seconds or ISO strings, UTC."""
    from astropy.time import Time

    is_unix = np.issubdtype(time.dtype, np.number)
    return Time(time, format="unix" if is_unix else None, scale="utc")


# The zenith, the velocity and the turn of the baselines need it for the same times, and
# often several Measurement Sets have these. It takes 0.2 ms for each time.
@functools.lru_cache(maxsize=16)
def _rotation_at(time, dtype):
    """The rotation of :func:`_rotation_of_the_earth` for the bytes of times of a ``dtype``."""
    import astropy.coordinates as coord

    obstime = _astropy_times(np.frombuffer(time, dtype))[:, None]
    # From the images of the axes.
    axes = coord.ITRS(
        coord.CartesianRepresentation(np.eye(3)[:, None, :]), obstime=obstime
    )
    rotation = axes.transform_to(coord.GCRS(obstime=obstime)).cartesian.xyz.value
    rotation.flags.writeable = False
    return np.moveaxis(rotation, 0, 1)


def _velocities(obstime, rotation, antenna_position):
    """The velocities of :func:`calculate_antenna_velocities` at the times and with the
    rotation from :func:`_rotation_of_the_earth`."""
    import astropy.coordinates as coord
    import astropy.units as u

    _, earth = coord.get_body_barycentric_posvel("earth", obstime)
    earth = np.moveaxis(earth.xyz.to_value(u.m / u.s), 0, -1)
    rotational = EARTH_ROTATION_RATE * np.stack(
        [
            -antenna_position[:, 1],
            antenna_position[:, 0],
            np.zeros(antenna_position.shape[0]),
        ],
        axis=-1,
    )
    return (
        earth[:, None] + np.einsum("tij,aj->tai", rotation, rotational)
    ) / SPEED_OF_LIGHT


def _unit_vector(longitude, latitude):
    """``[..., 3]`` unit vector of a direction on the sphere."""
    return np.stack(
        [
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        ],
        axis=-1,
    )


def _remove_aberration(apparent, velocity):
    """Direction at rest of a source that an observer with ``velocity`` (in units
    of the speed of light) sees in the direction ``apparent``."""
    inverse_gamma = np.sqrt(1.0 - np.sum(velocity**2, axis=-1, keepdims=True))
    projection = np.sum(apparent * velocity, axis=-1, keepdims=True)
    return (
        inverse_gamma * apparent - (1.0 - projection / (1.0 + inverse_gamma)) * velocity
    ) / (1.0 - projection)


def calculate_parallactic_angles(
    zenith_direction: np.ndarray,
    direction_ra_dec: np.ndarray,
    velocity: np.ndarray | None = None,
) -> np.ndarray:
    """Parallactic angle of each antenna at the direction in which it points.

    The position angle, from north through east at ``direction_ra_dec``, of the
    great circle to the zenith of the antenna. North is the pole of the frame
    of the directions. A structure that is fixed to an antenna with an altitude
    azimuth mount turns by this angle on the sky. For an equatorial mount
    (:func:`azimuth_axis_positions`) it is the small angle from that pole to the
    pole of date.

    Parameters
    ----------
    zenith_direction : np.ndarray, [n_time, n_antenna, 3]
        From :func:`calculate_zenith_directions`.
    direction_ra_dec : np.ndarray, [n_time | 1, n_antenna | 1, 2], rad
        Right ascension and declination, in the frame of ``zenith_direction``.
    velocity : np.ndarray, [n_time | 1, 3], optional
        Velocity of the array in units of the speed of light, along the axes of
        ``zenith_direction``. The angles are then those that the antennas see, from the
        north that :func:`~astroviper.processing_functions.coordinates.coordinate_transforms.sky_frames`
        carries to the apparent direction. ``None``: the angles of the directions at rest,
        which differ by less than 1e-4 rad above the horizon.

    Returns
    -------
    np.ndarray, [n_time, n_antenna], rad
        In ``[-pi, pi]``.

    Notes
    -----
    The parallactic angles of casacore (``mscal.pa1`` in TaQL, CASA's A-projection)
    differ by up to 0.2 degrees: they are for the geocentric vertical, not for the azimuth
    axis, and relative to the pole of date.
    """
    if velocity is not None:
        _, east, north = _seen_zenith(zenith_direction, direction_ra_dec, velocity)
        return np.arctan2(east, north)
    ra, dec = np.moveaxis(np.asarray(direction_ra_dec, dtype=np.float64), -1, 0)
    x, y, z = np.moveaxis(np.asarray(zenith_direction, dtype=np.float64), -1, 0)
    east = -np.sin(ra) * x + np.cos(ra) * y
    north = np.cos(dec) * z - np.sin(dec) * (np.cos(ra) * x + np.sin(ra) * y)
    return np.arctan2(east, north)


def calculate_elevations(
    zenith_direction: np.ndarray,
    direction_ra_dec: np.ndarray,
    velocity: np.ndarray | None = None,
) -> np.ndarray:
    """Elevation of each antenna at the direction in which it points.

    Parameters
    ----------
    zenith_direction, direction_ra_dec, velocity : np.ndarray
        As for :func:`calculate_parallactic_angles`. Without the velocity the elevations are
        within 1.5e-4 rad of the apparent ones: the aberration of light is not the same at
        the zenith.

    Returns
    -------
    np.ndarray, [n_time, n_antenna], rad
        Without refraction, negative below the horizon.
    """
    if velocity is not None:
        cosine, _, _ = _seen_zenith(zenith_direction, direction_ra_dec, velocity)
    else:
        ra, dec = np.moveaxis(np.asarray(direction_ra_dec, dtype=np.float64), -1, 0)
        cosine = np.sum(np.asarray(zenith_direction) * _unit_vector(ra, dec), axis=-1)
    return np.arcsin(np.clip(cosine, -1.0, 1.0))


def _seen_zenith(zenith_direction, ra_dec, velocity):
    """The components of the zenith along the direction, the east and the north, each
    ``[n_time, n_antenna]``, as an observer with ``velocity`` sees all of them."""
    velocity = np.asarray(velocity)[:, None]
    zenith = seen_directions(np.asarray(zenith_direction, dtype=np.float64), velocity)
    components = sky_frames(ra_dec, velocity) @ zenith[..., None]
    return np.moveaxis(components[..., 0], -1, 0)


def antenna_receptor_angles(
    antenna_xds: xr.Dataset, polarization: Sequence[str]
) -> np.ndarray:
    """Angle of the receptors on each antenna for the correlations of the data.

    Parameters
    ----------
    antenna_xds : xr.Dataset
        MSv4 antenna dataset; without ``ANTENNA_RECEPTOR_ANGLE`` the angles are 0.
    polarization : sequence of str
        Correlations of the data, from ``RR, RL, LR, LL`` or ``XX, XY, YX, YY``.

    Returns
    -------
    np.ndarray, [n_antenna], radians
        Angle of receptor X, or of the reference direction of the receptors R
        and L: from the direction of increasing elevation towards decreasing
        azimuth, the sense of the position angle on the sky.

    Raises
    ------
    ValueError
        If an antenna does not have the receptors of the correlations, if its
        receptor Y is not a right angle further than X, or if R and L do not
        have the same angle.
    """
    basis = polarization_basis(polarization)
    receptors = antenna_xds["polarization_type"].transpose("antenna_name", ...).values
    first, second = (receptors == receptor for receptor in basis)
    if not np.all((first.sum(axis=1) == 1) & (second.sum(axis=1) == 1)):
        raise ValueError(
            f"The correlations {list(polarization)} need antennas with the receptors "
            f"{basis}; antenna_xds.polarization_type has "
            f"{np.unique(receptors, axis=0).tolist()}."
        )
    if "ANTENNA_RECEPTOR_ANGLE" not in antenna_xds:
        return np.zeros(receptors.shape[0])
    angle = np.asarray(
        antenna_xds.ANTENNA_RECEPTOR_ANGLE.transpose("antenna_name", ...).values,
        dtype=np.float64,
    )
    expected = np.pi / 2 if basis == ("X", "Y") else 0.0
    error = np.exp(1j * (angle[second] - angle[first] - expected)) - 1.0
    if not np.all(np.abs(error) <= 1e-6):
        raise ValueError(
            f"antenna_xds.ANTENNA_RECEPTOR_ANGLE: receptor {basis[1]} must be "
            f"{expected:.6g} rad further than receptor {basis[0]}, got the angles "
            f"{np.unique(angle, axis=0).tolist()}."
        )
    return angle[first]
