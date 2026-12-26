"""Zenith, parallactic angle, elevation and velocity of the antennas, against astropy, and
the angles of their receptors."""

import astropy.units as u
import erfa
import numpy as np
import pytest
from astropy.coordinates import (
    ITRS,
    AltAz,
    EarthLocation,
    SkyCoord,
    get_body_barycentric_posvel,
)
from astropy.time import Time

from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    aberration_scale,
    antenna_receptor_angles,
    azimuth_axis_positions,
    calculate_antenna_velocities,
    calculate_earth_rotation,
    calculate_elevations,
    calculate_parallactic_angles,
    calculate_zenith_directions,
)
from astroviper.processing_functions.simulation.telescope_layout import (
    make_antenna_xds,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact

# VLA, ALMA and Effelsberg (m)
ANTENNA_POSITION = np.array(
    [
        [-1601185.4, -5041977.5, 3554875.9],
        [2225142.2, -5440307.4, -2481029.9],
        [4033947.5, 486990.5, 4900430.8],
    ]
)
TIME = Time(["2026-03-01T14:00:00.000", "2026-09-10T03:20:00.000"], scale="utc")


def _horizontal():
    """The horizontal frame of each antenna at each time, without refraction."""
    location = EarthLocation.from_geocentric(*(ANTENNA_POSITION.T * u.m))
    return AltAz(location=location[None], obstime=TIME[:, None])


def test_the_rotation_of_the_earth_is_calculated_once(monkeypatch):
    """For the same times, whoever asks. A caller cannot change it."""
    calls = []
    original = ITRS.transform_to
    monkeypatch.setattr(
        ITRS,
        "transform_to",
        lambda self, frame: calls.append(self.shape) or original(self, frame),
    )
    time = TIME.unix + 12345.0
    calculate_zenith_directions(time, ANTENNA_POSITION)
    before = calculate_earth_rotation(time)
    before *= 2.0
    calculate_antenna_velocities(time.copy(), ANTENNA_POSITION)
    np.testing.assert_array_equal(2.0 * calculate_earth_rotation(time), before)
    assert len(calls) == 1
    calculate_earth_rotation(time + 1.0)
    assert len(calls) == 2


@pytest.mark.parametrize("frame", ["icrs", "fk5"])
def test_zenith_directions_are_those_of_astropy(frame):
    altitude = np.full((2, 3), 90.0) * u.deg
    zenith = SkyCoord(alt=altitude, az=0 * altitude, frame=_horizontal())
    expected = np.moveaxis(zenith.transform_to(frame).cartesian.xyz.value, 0, -1)
    ours = calculate_zenith_directions(TIME.unix, ANTENNA_POSITION, frame)
    np.testing.assert_allclose(np.linalg.norm(ours, axis=-1), 1.0, rtol=1e-14)
    np.testing.assert_allclose(ours, expected, rtol=0, atol=1e-6)
    # the two frames differ by 1e-7 rad
    icrs = np.moveaxis(calculate_zenith_directions(TIME.unix, ANTENNA_POSITION), -1, 0)
    icrs = SkyCoord(*icrs, representation_type="cartesian", frame="icrs")
    np.testing.assert_allclose(
        ours, np.moveaxis(icrs.transform_to(frame).data.xyz.value, 0, -1), atol=1e-14
    )
    np.testing.assert_allclose(
        calculate_zenith_directions(TIME.isot, ANTENNA_POSITION, frame),
        ours,
        atol=1e-10,
    )


def test_the_velocities_are_those_of_the_earth_and_of_its_rotation():
    velocity = calculate_antenna_velocities(TIME.unix, ANTENNA_POSITION)
    _, earth = get_body_barycentric_posvel("earth", TIME)
    location = EarthLocation.from_geocentric(*(ANTENNA_POSITION.T * u.m))
    _, rotation = location[None].get_gcrs_posvel(TIME[:, None])
    expected = earth.xyz[..., None] + rotation.xyz
    expected = np.moveaxis(expected.to_value("m/s"), 0, -1) / exact.SPEED_OF_LIGHT
    assert np.abs(rotation.xyz.to_value("m/s")).max() > 300
    np.testing.assert_allclose(velocity, expected, rtol=0, atol=1e-11)


def test_the_zenith_turns_about_the_axis_of_the_earth():
    """In 20 s, about an axis that is 2.6e-3 rad from the pole of the catalogue. The zenith
    has the aberration of light taken out: this changes its rate by up to 1e-4."""
    rotation = calculate_earth_rotation(TIME.unix)
    before, after = (
        calculate_zenith_directions(TIME.unix + step, ANTENNA_POSITION)
        for step in (-10.0, 10.0)
    )
    middle = calculate_zenith_directions(TIME.unix, ANTENNA_POSITION)
    np.testing.assert_allclose(
        (after - before) / 20.0,
        np.cross(rotation[:, None], middle),
        rtol=0,
        atol=1.5e-4 * exact.TURN_OF_THE_EARTH,
    )
    tilt = np.arccos(rotation[:, 2] / np.linalg.norm(rotation, axis=1))
    np.testing.assert_allclose(tilt, 2.6e-3, atol=1e-4)


def test_the_sky_is_smaller_where_the_observer_goes():
    """With 0.6 times the speed of light: towards the source, across, and away from it."""
    there = np.array([0.7, -0.4])
    north, _ = exact.north_and_east(exact.unit_vector(there))
    velocity = 0.6 * np.stack(
        [exact.unit_vector(there), north, -exact.unit_vector(there)]
    )
    np.testing.assert_allclose(
        aberration_scale(velocity, there), [0.5, 0.8, 2.0], rtol=1e-14
    )


def test_parallactic_angles_and_elevations_are_those_of_astropy():
    """An own pointing for each antenna and time."""
    ra_dec = np.random.default_rng(2).uniform([-3.0, -1.4], [3.0, 1.4], (2, 3, 2))
    pointing = SkyCoord(ra_dec[..., 0], ra_dec[..., 1], unit="rad", frame="icrs")
    zenith_direction = calculate_zenith_directions(TIME.unix, ANTENNA_POSITION)
    x, y, z = np.moveaxis(zenith_direction, -1, 0)
    zenith = SkyCoord(np.arctan2(y, x), np.arcsin(z), unit="rad", frame="icrs")
    angle = calculate_parallactic_angles(zenith_direction, ra_dec)
    difference = angle - pointing.position_angle(zenith).rad
    np.testing.assert_allclose(np.exp(1j * difference), 1.0, atol=1e-13)
    altitude = pointing.transform_to(_horizontal()).alt.rad
    # the apparent altitude has the aberration, 1e-4 rad, of both directions
    np.testing.assert_allclose(
        calculate_elevations(zenith_direction, ra_dec), altitude, atol=2e-4
    )
    # one direction for all antennas and times
    np.testing.assert_allclose(
        calculate_parallactic_angles(zenith_direction, ra_dec[:1, :1])[0, 0],
        angle[0, 0],
    )


def test_angles_that_antennas_in_motion_see():
    """At a hundredth of the speed of light, from the apparent vectors. The angle is that of
    increasing elevation from the north that is carried to the apparent pointing."""
    rng = np.random.default_rng(6)
    ra_dec = rng.uniform([-3.0, -1.2], [3.0, 1.2], (2, 3, 2))
    zenith = exact.unit_vector(ra_dec + rng.uniform(-0.6, 0.6, (2, 3, 2)))
    velocity = 0.01 * exact.unit_vector(rng.uniform(-1.0, 1.0, (2, 2)))
    angle = calculate_parallactic_angles(zenith, ra_dec, velocity)
    elevation = calculate_elevations(zenith, ra_dec, velocity)
    at_rest = calculate_parallactic_angles(zenith, ra_dec)
    assert np.abs(np.exp(1j * (angle - at_rest)) - 1.0).max() > 2e-3
    for t, a in np.ndindex(2, 3):
        pointing, (north, east) = exact.seen(
            exact.unit_vector(ra_dec[t, a]), velocity[t]
        )
        vertical = exact.apparent(zenith[t, a], velocity[t])
        _, up = exact.azimuth_and_elevation(pointing, vertical)
        found = np.cos(angle[t, a]) * north + np.sin(angle[t, a]) * east
        np.testing.assert_allclose(found, up, atol=1e-13)
        assert np.sin(elevation[t, a]) == pytest.approx(pointing @ vertical, abs=1e-14)


@pytest.mark.parametrize(
    "ra_dec, angle",
    [
        ((1.0, 0.2), 0.0),  # on the meridian, south of the zenith
        ((1.0, 0.9), np.pi),  # on the meridian, north of it
        ((1.1, 0.2), -0.28741),  # in the east, so that the zenith is to the west
        ((0.9, 0.2), 0.28741),
        ((1.3, np.pi / 2), np.pi + 0.3),  # the pole, where north is along the meridian
    ],
)
def test_sense_of_the_parallactic_angle(ra_dec, angle):
    """For a zenith at right ascension 1 and declination 0.5, with the angles of
    ``tan q = sin H / (tan(latitude) cos(dec) - sin(dec) cos H)``."""
    zenith_direction = exact.unit_vector([[[1.0, 0.5]]])
    ours = calculate_parallactic_angles(zenith_direction, [[ra_dec]])
    np.testing.assert_allclose(np.exp(1j * (ours - angle)), 1.0, atol=1e-5)


def test_azimuth_axes_of_the_array_or_of_each_antenna():
    site = ANTENNA_POSITION[1]
    np.testing.assert_array_equal(
        azimuth_axis_positions(ANTENNA_POSITION, site, "antenna"), ANTENNA_POSITION
    )
    np.testing.assert_array_equal(
        azimuth_axis_positions(ANTENNA_POSITION, site, "array"), [site, site, site]
    )
    with pytest.raises(ValueError, match="parallactic_angle_site.*'station'"):
        azimuth_axis_positions(ANTENNA_POSITION, site, "station")


@pytest.mark.parametrize("parallactic_angle_site", ["antenna", "array"])
def test_an_equatorial_mount_turns_about_the_axis_of_the_earth(parallactic_angle_site):
    """That is the pole of date, 2.6e-3 rad from the pole of the frame. It has the
    aberration of light, 1e-4 rad."""
    mount = np.array(["ALT-AZ", "EQUATORIAL", "X-Y"])
    position = azimuth_axis_positions(
        ANTENNA_POSITION, ANTENNA_POSITION[0], parallactic_angle_site, mount
    )
    others = azimuth_axis_positions(
        ANTENNA_POSITION, ANTENNA_POSITION[0], parallactic_angle_site
    )
    np.testing.assert_array_equal(position[[0, 2]], others[[0, 2]])
    axis = calculate_zenith_directions(TIME.unix, position)[:, 1]
    pole_of_date = erfa.pnm06a(TIME.tt.jd1, TIME.tt.jd2)[:, 2]
    np.testing.assert_allclose(axis, pole_of_date, rtol=0, atol=1.1e-4)


@pytest.mark.parametrize(
    "receptors, polarization, other",
    [
        (("X", "Y"), ["XX", "YY"], ["LL"]),
        (("Y", "X"), ["XY"], ["LL"]),
        (("R", "L"), ["RL"], ["XX"]),
    ],
)
def test_receptor_angles(receptors, polarization, other):
    """Y is 90 degrees further than X, R and L have one reference direction."""
    angle = np.array([0.3, -1.2])
    antenna_xds = make_antenna_xds(
        ["a", "b"], np.eye(2, 3), 12.0, "ALMA",
        polarization_type=receptors, antenna_receptor_angle=angle,
    )  # fmt: skip
    np.testing.assert_array_equal(
        antenna_receptor_angles(antenna_xds, polarization), angle
    )
    without = antenna_xds.drop_vars("ANTENNA_RECEPTOR_ANGLE")
    np.testing.assert_array_equal(
        antenna_receptor_angles(without, polarization), [0.0, 0.0]
    )
    # The difference of the two receptors counts up to whole turns.
    antenna_xds.ANTENNA_RECEPTOR_ANGLE[1] += [0.0, 2.0 * np.pi]
    antenna_receptor_angles(antenna_xds, polarization)
    # receptors that are not at right angles, a mirrored antenna, no value
    for change in (0.01, np.pi, np.nan):
        antenna_xds.ANTENNA_RECEPTOR_ANGLE[1, 1] += change
        with pytest.raises(ValueError, match="ANTENNA_RECEPTOR_ANGLE"):
            antenna_receptor_angles(antenna_xds, polarization)
    for antennas, labels in [
        (antenna_xds, other),
        (antenna_xds.isel(receptor_label=[0]), polarization),
    ]:
        with pytest.raises(ValueError, match="need antennas with the receptors"):
            antenna_receptor_angles(antennas, labels)
