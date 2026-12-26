"""Tests for astroviper.processing_functions.coordinates.coordinate_transforms (ported from SIRIUS)."""

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    antenna_frame_coordinates,
    calculate_uvw_rotation,
    celestial_coord_to_sin_pixel,
    direction_offset,
    directional_cosines,
    inverse_sin_project,
    meridian_convergence,
    rotation_matrix_x,
    rotation_matrix_y,
    rotation_matrix_z,
    seen_directions,
    sin_pixel_to_celestial_coord,
    sin_project,
    sky_frames,
    tan_project,
    tangent_plane_uvw,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact

ARCSEC_TO_RAD = np.pi / 180 / 3600
DEG_TO_RAD = np.pi / 180


def _sin_pixel_to_celestial_coord_astropy(ra_dec_center, image_size, cell_size, pixel):
    rad_to_deg = 180 / np.pi
    w = WCS(naxis=2)
    w.wcs.crpix = np.array(image_size) // 2
    w.wcs.cdelt = np.array(cell_size) * rad_to_deg
    w.wcs.crval = np.array(ra_dec_center) * rad_to_deg
    w.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    ra, dec = w.wcs_pix2world(pixel[:, 0], pixel[:, 1], 1)
    return np.vstack([ra / rad_to_deg, dec / rad_to_deg]).T


def test_sin_pixel_to_celestial_coord_matches_astropy_wcs():
    """Legacy SIRIUS test: analytic SIN de-projection vs astropy WCS (dec=90 excluded)."""
    image_size = np.array([24000, 24000])
    cell_size = np.array([-0.0005, 0.0005]) * ARCSEC_TO_RAD
    centers = (
        np.array(
            [
                [0.0, 0.0],
                [0.0, 8.0],
                [0.0, 22.5],
                [0.0, 45.0],
                [0.0, 67.5],
                [0.0, 81.0],
                [0.0, 89],
            ]
        )
        * DEG_TO_RAD
    )
    pixels = np.array(
        [
            [12000, 12000],
            [7000, 12000],
            [17000, 12000],
            [12000, 17000],
            [12000, 7000],
            [8464, 8464],
            [15536, 15536],
            [8464, 15536],
            [15536, 8464],
            [2000, 12000],
            [22000, 12000],
            [12000, 22000],
            [12000, 2000],
            [4929, 4929],
            [19071, 19071],
            [4929, 19071],
            [19071, 4929],
        ]
    )
    for ra_dec in centers:
        ours = sin_pixel_to_celestial_coord(ra_dec, image_size, cell_size, pixels)
        theirs = _sin_pixel_to_celestial_coord_astropy(
            ra_dec, image_size, cell_size, pixels
        )
        assert np.abs(np.exp(1j * (ours - theirs)) - 1).max() < 1e-14
        # and back
        back = celestial_coord_to_sin_pixel(ra_dec, image_size, cell_size, ours)
        np.testing.assert_allclose(back, pixels, atol=1e-6)


@pytest.fixture()
def phase_center_and_source():
    pc = SkyCoord(ra="19h59m28.5s", dec="+40d44m01.5s", frame="fk5")
    src = SkyCoord(ra="19h59m50.51793355s", dec="+40d48m11.3694551s", frame="fk5")
    return np.array([pc.ra.rad, pc.dec.rad]), np.array([src.ra.rad, src.dec.rad])


def test_sin_project_broadcasts_over_the_centres():
    """One centre per antenna gives the projection from each of them."""
    centres = np.array([[0.1, 0.2], [0.11, 0.19], [0.09, 0.21]])
    source = np.array([0.105, 0.205])
    np.testing.assert_array_equal(
        sin_project(centres, source),
        np.stack([sin_project(centre, source) for centre in centres]),
    )
    offset = np.array([3e-3, -2e-3])
    np.testing.assert_array_equal(
        inverse_sin_project(centres, offset),
        np.stack([inverse_sin_project(centre, offset) for centre in centres]),
    )


def test_sin_project_legacy_value(phase_center_and_source):
    pc, src = phase_center_and_source
    lm = sin_project(pc, src[None, :])[0]
    np.testing.assert_allclose(lm, [0.00121203, 0.00121203], atol=1e-8)
    # vectorised over several positions and round trip
    srcs = np.stack([src, pc, src + 1e-3])
    lm = sin_project(pc, srcs)
    assert lm.shape == (3, 2)
    np.testing.assert_allclose(lm[1], [0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(inverse_sin_project(pc, lm), srcs, atol=1e-12)


def test_inverse_sin_project_close_to_the_pole():
    """The distance from the pole keeps all its digits, which an arcsine would lose."""
    lm = np.array([[3e-8, 4e-8], [-6e-10, 0.0], [0.0, 0.0]])
    ra_dec = inverse_sin_project(np.array([0.3, np.pi / 2]), lm)
    np.testing.assert_allclose(
        np.pi / 2 - ra_dec[:, 1], [5e-8, 6e-10, 0.0], rtol=1e-6, atol=3e-16
    )
    np.testing.assert_allclose(
        ra_dec[:2, 0] - 0.3, [np.pi - np.arctan(0.75), -np.pi / 2], rtol=1e-7
    )


def test_tan_project_close_to_sin_for_small_offsets(phase_center_and_source):
    pc, src = phase_center_and_source
    np.testing.assert_allclose(tan_project(pc, src), sin_project(pc, src), rtol=1e-5)


def test_rotation_matrices_are_orthonormal():
    for mat in (
        rotation_matrix_x(0.3),
        rotation_matrix_y(-1.1),
        rotation_matrix_z(2.0),
    ):
        np.testing.assert_allclose(mat @ mat.T, np.eye(3), atol=1e-15)
        assert np.isclose(np.linalg.det(mat), 1.0)


def test_directional_cosines_unit_vectors():
    ra_dec = np.array([[0.0, 0.0], [np.pi / 2, 0.0], [0.0, np.pi / 2], [1.0, -0.3]])
    lmn = directional_cosines(ra_dec)
    np.testing.assert_allclose(np.linalg.norm(lmn, axis=1), 1.0)
    np.testing.assert_allclose(lmn[1], [1, 0, 0], atol=1e-15)
    np.testing.assert_allclose(lmn[2], [0, 0, 1], atol=1e-15)


def test_calculate_uvw_rotation_source_at_phase_center(phase_center_and_source):
    pc, src = phase_center_and_source
    rot, lmn_rot = calculate_uvw_rotation(pc, pc)
    np.testing.assert_allclose(rot, np.eye(3), atol=1e-15)
    np.testing.assert_allclose(lmn_rot, 0.0, atol=1e-15)
    rot, lmn_rot = calculate_uvw_rotation(pc, src)
    # small offset: |(l, m)| of lmn_rot equals the angular separation; lmn_rot[2] = 1 - n
    lm = sin_project(pc, src)
    np.testing.assert_allclose(
        np.linalg.norm(lmn_rot[:2]), np.linalg.norm(lm), rtol=1e-6
    )
    np.testing.assert_allclose(lmn_rot[2], 1 - np.sqrt(1 - np.sum(lm**2)), rtol=1e-6)


def test_direction_offset_is_that_of_the_vectors():
    """``(l, m, n - 1)`` over the whole sphere, one centre for each direction."""
    rng = np.random.default_rng(11)
    center, ra_dec = rng.uniform([-3, -1.5], [3, 1.5], (2, 50, 2))
    start, end = exact.unit_vector(center), exact.unit_vector(ra_dec)
    axes = [np.stack([*exact.north_and_east(c)[::-1], c]) for c in start]
    expected = np.einsum("nij,nj->ni", axes, end) - [0.0, 0.0, 1.0]
    np.testing.assert_allclose(direction_offset(center, ra_dec), expected, atol=1e-15)


def test_direction_offset_keeps_its_digits_near_the_centre():
    """The terms of the series at an offset of 1e-9 rad, where ``n - 1`` is 1e-18."""
    dec, step = 0.7, 2.0**-30
    c, s = np.cos(dec), np.sin(dec)
    np.testing.assert_allclose(
        direction_offset([0.5, dec], [0.5 + step, dec]),
        [c * step, s * c * step**2 / 2, -((c * step) ** 2) / 2],
        rtol=1e-15,
    )
    np.testing.assert_allclose(
        direction_offset([0.5, 0.5], [0.5, 0.5 + step]),
        [0.0, step, -(step**2) / 2],
        rtol=1e-15,
    )


@pytest.mark.parametrize("speed", [None, 0.0, 1e-4, 0.6])
def test_an_observer_who_moves_sees_other_directions_and_the_same_polarization(speed):
    """The frames are those of the wave vectors, with the axes carried on the great circle. The
    directions are over the whole sphere, each with its own velocity."""
    rng = np.random.default_rng(14)
    ra_dec = rng.uniform([-3, -1.5], [3, 1.5], (20, 2))
    velocity = rng.normal(size=(20, 3))
    velocity *= (speed or 0.0) / np.linalg.norm(velocity, axis=1, keepdims=True)
    expected = []
    for direction, b in zip(exact.unit_vector(ra_dec), velocity, strict=True):
        toward, (north, east) = exact.seen(direction, b)
        expected.append([toward, east, north])
    if speed:
        assert np.abs(expected - sky_frames(ra_dec)).max() > 0.5 * speed
    frames = sky_frames(ra_dec, None if speed is None else velocity)
    np.testing.assert_allclose(frames, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        seen_directions(exact.unit_vector(ra_dec), velocity), frames[:, 0], atol=1e-15
    )


def test_antenna_frame_is_the_mirrored_sky():
    """At the parallactic angle 0 the antenna looks south of the zenith: east is at a
    lower azimuth, north higher. At 90 degrees the zenith is in the east."""
    np.testing.assert_allclose(antenna_frame_coordinates(1.0, 0.0, 0.0), [-1.0, 0.0])
    np.testing.assert_allclose(antenna_frame_coordinates(0.0, 1.0, 0.0), [0.0, 1.0])
    np.testing.assert_allclose(
        antenna_frame_coordinates(1.0, 0.0, np.pi / 2), [0.0, 1.0], atol=1e-15
    )
    l, m, angle = np.random.default_rng(12).normal(size=(3, 20))  # noqa: E741
    twice = antenna_frame_coordinates(*antenna_frame_coordinates(l, m, angle), angle)
    np.testing.assert_allclose(twice, [l, m], atol=1e-15)


def test_antenna_frame_coordinates_are_those_of_the_vectors():
    pointing, zenith, source = exact.unit_vector([[1.0, 0.3], [0.2, 0.6], [1.02, 0.31]])
    axes = exact.azimuth_and_elevation(pointing, zenith)
    north, east = exact.north_and_east(pointing)
    angle = np.arctan2(axes[1] @ east, axes[1] @ north)
    np.testing.assert_allclose(
        antenna_frame_coordinates(source @ east, source @ north, angle),
        [source @ axis for axis in axes],
        atol=1e-15,
    )


def test_meridian_convergence_is_the_turn_of_north():
    """North at the centre, carried along the great circle, against north at the source."""
    rng = np.random.default_rng(13)
    center = np.array([0.4, 1.1])
    ra_dec = center + rng.uniform(-0.3, 0.3, (30, 2))
    start = exact.unit_vector(center)
    expected = []
    for end in exact.unit_vector(ra_dec):
        axis = exact.carried(exact.north_and_east(start)[0], start, end)
        north, east = exact.north_and_east(end)
        expected.append(np.arctan2(axis @ east, axis @ north))
    np.testing.assert_allclose(
        meridian_convergence(center, ra_dec), expected, atol=1e-14
    )
    np.testing.assert_allclose(meridian_convergence(center, center), 0.0)
    step = np.array([1e-6, 0.0])
    np.testing.assert_allclose(
        meridian_convergence(center, center + step), 1e-6 * np.sin(1.1), rtol=1e-6
    )


def test_tangent_plane_uvw_keeps_the_phases_of_the_exact_interferometer():
    """Sources around a tangent point that is 0.4 and 0.6 degrees from the phase centres,
    with baselines up to 10 km at 3 GHz: 6e5 rad for each radian on the sky. The beam of
    the antennas is much wider."""
    tangent_point = np.array([0.02, 1.3])
    degree = np.pi / 180
    ra_dec = {
        "phase_center": tangent_point + np.array([[2.0, 0.1], [-1.5, -0.4]]) * degree,
        "source": tangent_point
        + np.array([[1.8, 0.0], [0.1, -0.5], [0.0, 0.0]]) * degree,
    }
    uvw = np.random.default_rng(3).uniform(-1e4, 1e4, (2, 5, 3))
    dish = {"dish_diameter": 0.1, "blockage_diameter": 0.0, "max_radius_1ghz": 9.0}
    frequency = 3e9
    result, phase_center_lm = tangent_plane_uvw(
        uvw, ra_dec["phase_center"], tangent_point
    )
    assert uvw.shape == result.shape and phase_center_lm.shape == (2, 2)

    start = exact.unit_vector(tangent_point)
    north, east = exact.north_and_east(start)
    for source_ra_dec in ra_dec["source"]:
        arguments = {
            "antenna1": np.zeros(5, int),
            "antenna2": np.zeros(5, int),
            "frequency": [frequency],
            "circular": False,
            "flux": np.array([[1.0, 0.0, 0.0, 0.0]]),
            "source_ra_dec": source_ra_dec[None],
            "phase_center_ra_dec": ra_dec["phase_center"],
            "pointing_ra_dec": ra_dec["phase_center"][:, None],
            "zenith": np.tile(exact.unit_vector([0.4, 0.6]), (2, 1, 1)),
            "receptor_angle": [0.0],
            "models": [dish],
            "beam_model_map": [0],
        }
        with_phase, without = (
            exact.mueller_terms(baselines, **arguments)[:, :, 0, 0, 0]
            for baselines in (uvw, np.zeros_like(uvw))
        )
        source = exact.unit_vector(source_ra_dec)
        l_and_m = np.array([source @ east, source @ north])
        chord = source - exact.unit_vector(ra_dec["phase_center"])
        cos_minus_one = -np.sum(chord**2, axis=1) / 2
        path = np.einsum("tbi,ti->tb", result[..., :2], l_and_m - phase_center_lm)
        path += result[..., 2] * cos_minus_one[:, None]
        phase = 2 * np.pi * path * frequency / exact.SPEED_OF_LIGHT
        error = np.angle(with_phase / without * np.exp(-1j * phase))
        np.testing.assert_allclose(error, 0.0, atol=1e-8)
