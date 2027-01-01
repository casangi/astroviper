"""The pixels of an image as point sources against the sources given one by one."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.visibility_prediction import (
    image_point_sources as module,
)
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    brightest_pixels,
    image_point_sources,
    image_reference_direction,
    pixels_with_flux,
    taylor_point_sources,
    turn_of_north,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact

CENTER = np.array([1.2, 1.1])
L, M = 0.02 * np.arange(3, -3, -1), 0.03 * np.arange(-2, 3)  # 6 and 5 pixels
STOKES = ["V", "I", "U", "Q"]


@pytest.fixture(autouse=True)
def few_pixels_at_a_time(monkeypatch):
    """The flux of the pixels of these images is checked in several blocks."""
    monkeypatch.setattr(module, "_CHECKED_PIXELS", 7)


def _image():
    """Two channels with own values in each plane, and pixels that are 0."""
    rng = np.random.default_rng(6)
    planes = rng.normal(size=(2, 4, L.size, M.size))
    planes[:, :, rng.random((L.size, M.size)) < 0.4] = 0.0
    i_l, i_m = np.nonzero(planes[0, 0])
    planes[0, :, i_l[1], i_m[1]] = 0.0  # flux in the second channel only
    planes[1, :, i_l[3], i_m[3]] = 0.0  # flux in the first channel only
    planes[:, :3, i_l[2], i_m[2]] = 0.0  # flux in the last plane only
    return planes


ARGUMENTS = {
    "planes": _image(),
    "stokes": STOKES,
    "l": L,
    "m": M,
    "reference_direction": CENTER,
    "polarization": ["XX"],
    "image_channel": [0, 1],
}
THIRD_COLUMN = np.arange(M.size) == 2
NOT_FINITE = _image()
NOT_FINITE[1, 3, :, THIRD_COLUMN] = np.nan  # in one plane of one channel


def _primary_beam(*of_channels):
    """1, but in the third column of the pixels a value for each channel."""
    beam = np.ones((2, L.size, M.size))
    beam[:, :, 2] = np.reshape(of_channels, (2, 1))
    return beam


def _one_by_one(planes, image_channel, circular, primary_beam=None, selection=None):
    """Flux ``[n_pixel, n_frequency, 4]`` and unit vector of each pixel."""
    center = exact.unit_vector(CENTER)
    north, east = exact.north_and_east(center)
    fluxes, directions = [], []
    for i in range(L.size):
        for k in range(M.size):
            if not planes[image_channel, :, i, k].any():
                continue
            if selection is not None and not selection[i, k]:
                continue
            flux = []
            for channel in image_channel:
                values = planes[channel, :, i, k]
                if primary_beam is not None and values.any():
                    values = values / primary_beam[channel, i, k]
                v, stokes_i, u, q = values
                flux.append(
                    [stokes_i + v, q + 1j * u, q - 1j * u, stokes_i - v]
                    if circular
                    else [stokes_i + q, u + 1j * v, u - 1j * v, stokes_i - q]
                )
            n = np.sqrt(1.0 - L[i] ** 2 - M[k] ** 2)
            fluxes.append(flux)
            directions.append(L[i] * east + M[k] * north + n * center)
    return np.array(fluxes), np.array(directions)


@pytest.mark.parametrize("block_bytes", [1, 3 * 800, 32 << 20])
@pytest.mark.parametrize("given", ["image", "primary beam", "selection", "both"])
@pytest.mark.parametrize("polarization", [["RR", "LL"], ["YX"]])
def test_pixels_are_the_sources_given_one_by_one(polarization, given, block_bytes):
    """In blocks of any size. The data have three channels, two of them in the first
    one of the image."""
    rng = np.random.default_rng(9)
    planes, image_channel = _image(), np.array([1, 0, 0])
    options = {}
    if given in ("primary beam", "both"):
        options["primary_beam"] = rng.uniform(0.1, 1.0, (2, L.size, M.size))
        # No beam in a channel without flux, also if the other channel has flux.
        options["primary_beam"][~planes.any(axis=1)] = 0.0
    if given in ("selection", "both"):
        options["selection"] = rng.random((L.size, M.size)) < 0.5
    expected, directions = _one_by_one(
        planes, image_channel, polarization == ["RR", "LL"], **options
    )
    blocks = list(
        image_point_sources(
            planes, STOKES, L, M, CENTER, polarization, image_channel, **options,
            block_bytes=block_bytes,
        )
    )  # fmt: skip
    assert len(expected) >= 5
    if block_bytes < 32 << 20:
        assert len(blocks) == np.ceil(len(expected) / (1 if block_bytes == 1 else 3))
    flux = np.concatenate([flux for flux, _ in blocks])
    ra_dec = np.concatenate([ra_dec for _, ra_dec in blocks], axis=1)
    np.testing.assert_allclose(flux[:, 0], expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        exact.unit_vector(ra_dec[0]), directions, rtol=0, atol=1e-15
    )


def test_planes_that_are_not_there_and_one_or_no_channel():
    """The fluxes of single precision are divided in double precision."""
    planes = _image()[:, 1:3].astype(np.float32)  # I and U
    beam = np.linspace(0.1, 1.0, 60, dtype=np.float32).reshape(2, L.size, M.size)
    ((flux, _),) = image_point_sources(
        planes, ["I", "U"], L, M, CENTER, ["RR", "LL"], [1, 1], primary_beam=beam
    )
    assert flux.shape[1:] == (1, 1, 4)
    i_l, i_m = np.nonzero(planes[1].any(axis=0))
    stokes_i, u = planes[1][:, i_l, i_m].astype(float) / beam[1, i_l, i_m]
    np.testing.assert_allclose(
        flux[:, 0, 0], np.stack([stokes_i, 1j * u, -1j * u, stokes_i], axis=-1), 1e-15
    )
    assert not list(image_point_sources(**{**ARGUMENTS, "image_channel": []}))


@pytest.mark.parametrize("frame", ["icrs", "fk5"])
@pytest.mark.parametrize("stokes", [STOKES, ["I", "Q"]])
def test_q_and_u_relative_to_the_axis_m(stokes, frame):
    """The same sources as from planes that refer to north, which turns by up to 9 degrees
    here. A Q alone has a U relative to north. The turn is that in the frame of the image."""
    planes = _image()
    planes[:, [i for i, label in enumerate(STOKES) if label not in stokes]] = 0.0
    turn = turn_of_north(L, M, CENTER)
    assert np.abs(turn).max() > 0.1
    linear = (planes[:, 3] + 1j * planes[:, 2]) * np.exp(2j * turn)
    north = planes.copy()
    north[:, 3], north[:, 2] = linear.real, linear.imag
    axes = (L, M, CENTER, ["RR", "LL"], [1, 0])
    ((expected, expected_ra_dec),) = image_point_sources(
        north, STOKES, *axes, frame=frame
    )
    ((flux, ra_dec),) = image_point_sources(
        planes[:, [STOKES.index(label) for label in stokes]],
        stokes,
        *axes,
        frame=frame,
        polarization_frame="image_axes",
    )
    np.testing.assert_allclose(flux, expected, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(ra_dec, expected_ra_dec)


def test_image_in_the_other_frame():
    """An fk5 image for icrs data: its pixels are converted, 0.02 arcsec here."""
    from astropy.coordinates import SkyCoord

    arguments = (_image(), STOKES, L, M, CENTER, ["XX"], [0])
    ((flux, fk5),) = image_point_sources(*arguments, frame="fk5", direction_frame="fk5")
    ((same_flux, converted),) = image_point_sources(*arguments, frame="fk5")
    np.testing.assert_array_equal(same_flux, flux)
    icrs = SkyCoord(*fk5[0].T, unit="rad", frame="fk5").icrs
    np.testing.assert_allclose(
        converted[0], np.stack([icrs.ra.rad, icrs.dec.rad], axis=-1), atol=1e-15
    )
    assert np.abs(converted - fk5).max() > 1e-8


@pytest.mark.parametrize(
    "changed, message",
    [
        ({"primary_beam": np.ones((1, 6, 5))}, "primary_beam must have shape"),
        ({"selection": np.ones((5, 6), bool)}, "selection must have shape"),
        ({"stokes": ["I", "Q", "U", "I"]}, "must have planes of"),
        ({"stokes": ["I", "Q"]}, "planes must have shape"),
        ({"l": L[:, None]}, "l must have shape"),
        ({"reference_direction": CENTER[:1]}, "reference_direction must have shape"),
        ({"image_channel": [[0, 1]]}, "image_channel must have shape"),
        ({"image_channel": [0, -1]}, r"must hold numbers 0 \.\. 1 of the channels"),
        ({"polarization_frame": "south"}, "polarization_frame must be one of"),
    ],
)  # fmt: skip
def test_unusable_images_are_refused(changed, message):
    with pytest.raises(ValueError, match=message):
        next(image_point_sources(**{**ARGUMENTS, **changed}))


@pytest.mark.parametrize(
    "changed, message",
    [
        ({"planes": NOT_FINITE}, "planes is not finite at 6 of the 21 pixels"),
        # One of the four pixels has no flux in the first channel.
        ({"primary_beam": _primary_beam(0.0, 1.0)}, "0 or not finite at 3 of the 19 pixels"),
        ({"primary_beam": _primary_beam(1.0, np.nan)}, "0 or not finite at 4 of the 19 pixels"),
        ({"m": np.where(THIRD_COLUMN, 1.0, M)}, "outside of the celestial sphere, at 4 of the 19 pixels"),
    ],
)  # fmt: skip
def test_pixels_without_a_flux_density_or_a_direction_are_refused(changed, message):
    """They are in the third column. Without it the image is taken."""
    arguments = {**ARGUMENTS, **changed}
    with pytest.raises(ValueError, match=message):
        next(image_point_sources(**arguments))
    selection = np.tile(~THIRD_COLUMN, (L.size, 1))
    ((flux, _),) = image_point_sources(**arguments, selection=selection)
    assert len(flux) == 15 and np.isfinite(flux).all()


def _taylor_terms(n_taylor_terms):
    """The Taylor terms of 9 pixels, their direction cosines and the Taylor variable of
    three channels, and the image of these channels."""
    rng = np.random.default_rng(8)
    pixel = np.sort(rng.choice(L.size * M.size, 9, replace=False))
    i_l, i_m = np.unravel_index(pixel, (L.size, M.size))
    flux, x = rng.normal(size=(9, n_taylor_terms, 4)), np.array([-0.3, 0.1, 0.4])
    planes = np.zeros((3, 4, L.size, M.size))
    order = ["IQUV".index(label) for label in STOKES]
    for channel in range(3):
        for t in range(n_taylor_terms):
            planes[channel, :, i_l, i_m] += x[channel] ** t * flux[:, t, order]
    return flux, np.stack([L[i_l], M[i_m]], axis=-1), x, planes


@pytest.mark.parametrize("block_bytes", [1, 4 * 800, 32 << 20])
@pytest.mark.parametrize("n_taylor_terms", [1, 3])
@pytest.mark.parametrize("polarization", [["RR", "LL"], ["YX"]])
def test_taylor_terms_are_the_sources_given_one_by_one(
    polarization, n_taylor_terms, block_bytes
):
    *arguments, planes = _taylor_terms(n_taylor_terms)
    expected, directions = _one_by_one(planes, range(3), polarization == ["RR", "LL"])
    blocks = list(
        taylor_point_sources(*arguments, CENTER, polarization, block_bytes=block_bytes)
    )
    # The flux of one term is the same in all channels.
    n_channel = 1 if n_taylor_terms == 1 else 3
    assert all(flux.shape[1:] == (1, n_channel, 4) for flux, _ in blocks)
    assert len(blocks) > 1 or block_bytes == 32 << 20
    flux = np.concatenate([flux for flux, _ in blocks])
    ra_dec = np.concatenate([ra_dec for _, ra_dec in blocks], axis=1)
    np.testing.assert_allclose(flux[:, 0], expected[:, :n_channel], rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        exact.unit_vector(ra_dec[0]), directions, rtol=0, atol=1e-15
    )


@pytest.mark.parametrize("frame, direction_frame", [("icrs", "icrs"), ("fk5", "icrs")])
def test_taylor_terms_relative_to_the_axis_m(frame, direction_frame):
    """The same as the image of the channels."""
    *arguments, planes = _taylor_terms(3)
    options = {
        "frame": frame,
        "direction_frame": direction_frame,
        "polarization_frame": "image_axes",
    }
    ((flux, ra_dec),) = taylor_point_sources(*arguments, CENTER, ["XX"], **options)
    ((expected, expected_ra_dec),) = image_point_sources(
        planes, STOKES, L, M, CENTER, ["XX"], range(3), **options
    )
    np.testing.assert_allclose(flux, expected, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(ra_dec, expected_ra_dec)


@pytest.mark.parametrize(
    "position, value, message",
    [
        (0, np.ones((9, 4)), "flux must have shape"),
        (0, np.ones((9, 3, 3)), "flux must have shape"),
        (0, np.full((9, 3, 4), np.nan), "flux is not finite at 9 of the 9 pixels"),
        (1, np.zeros((8, 2)), "lm must have shape"),
        (1, np.full((9, 2), 0.8), "not in the celestial sphere at 9 of the 9 pixels"),
        (2, np.ones((3, 1)), "x must have shape"),
        (3, CENTER[:1], "reference_direction must have shape"),
    ],
)
def test_unusable_taylor_terms_are_refused(position, value, message):
    arguments = [*_taylor_terms(3)[:3], CENTER, ["XX"]]
    assert list(taylor_point_sources(*arguments))
    arguments[position] = value
    with pytest.raises(ValueError, match=message):
        next(taylor_point_sources(*arguments))


def test_turn_of_north_is_that_of_spherical_trigonometry():
    """At declination 80 degrees, where north turns by up to 41 degrees on the image.

    The great circle from the reference direction to a pixel has the position angles
    ``start`` and ``end`` at the two. It carries the axis ``m``, which is north at the
    reference direction."""
    reference = np.array([0.7, np.radians(80.0)])
    l, m = np.linspace(0.1, -0.1, 5), np.linspace(-0.08, 0.08, 4)  # noqa: E741
    turn = turn_of_north(np.append(l, 1.0), m, reference)
    assert turn.shape == (6, 4)
    np.testing.assert_array_equal(turn[-1], 0.0)  # outside of the celestial sphere
    center = exact.unit_vector(reference)
    north, east = exact.north_and_east(center)
    for i in range(5):
        for k in range(4):
            n = np.sqrt(1.0 - l[i] ** 2 - m[k] ** 2)
            x, y, z = l[i] * east + m[k] * north + n * center
            d_ra, dec, dec_0 = np.arctan2(y, x) - 0.7, np.arcsin(z), reference[1]
            start = np.arctan2(
                np.cos(dec) * np.sin(d_ra),
                np.sin(dec) * np.cos(dec_0)
                - np.cos(dec) * np.sin(dec_0) * np.cos(d_ra),
            )
            end = np.arctan2(
                np.cos(dec_0) * np.sin(d_ra),
                np.cos(dec_0) * np.sin(dec) * np.cos(d_ra)
                - np.sin(dec_0) * np.cos(dec),
            )
            assert abs(np.exp(1j * (turn[i, k] - end + start)) - 1.0) < 1e-13
    assert np.abs(turn).max() > np.radians(40.0)


def test_turn_of_north_at_the_edge_of_the_sphere_in_single_precision():
    """Pixels on the edge, some of which are outside of it by the rounding only."""
    angle = np.linspace(0.1, 1.5, 200)
    l, m = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)  # noqa: E741
    assert np.isfinite(turn_of_north(l, m, CENTER)).all()


def test_brightest_pixels():
    planes = np.zeros((2, 3, 4))
    planes[0, 0, 1], planes[1, 0, 1] = 0.5, -7.0
    planes[0, 2, 3] = 3.0
    planes[1, 1, 0] = planes[0, 1, 2] = -2.0  # equal: the first one is first
    order = [(0, 1), (2, 3), (1, 0), (1, 2)]
    for n_pixels in (0, 1, 2, 3, 4, 12):
        selected = brightest_pixels(planes, n_pixels)
        assert selected.shape == (3, 4) and selected.dtype == bool
        assert sorted(zip(*np.nonzero(selected), strict=True)) == sorted(
            order[:n_pixels]
        )
    with pytest.raises(ValueError, match="at least 0, got -1"):
        brightest_pixels(planes, -1)
    planes[1, 2, 2] = np.nan
    with pytest.raises(ValueError, match="not finite at 1 pixels"):
        brightest_pixels(planes, 1)


@pytest.mark.parametrize("pixels_at_once", [1, 1000, 10**9])
def test_the_brightest_pixels_are_found_in_parts_of_the_rows(
    pixels_at_once, monkeypatch
):
    """With many equal values, against a sort of all pixels that keeps the order of equal
    ones."""
    monkeypatch.setattr(module, "_CHECKED_PIXELS", pixels_at_once)
    rng = np.random.default_rng(12)
    planes = rng.integers(-9, 10, (3, 90, 70)).astype(np.float32)
    planes *= rng.random((90, 70)) < 0.4
    order = np.argsort(-np.abs(planes).max(axis=0).ravel(), kind="stable")
    n_with_flux = np.count_nonzero(planes.any(axis=0))
    for n_pixels in (0, 1, 700, 1500, n_with_flux, 90 * 70):
        selected = brightest_pixels(planes, n_pixels)
        expected = np.zeros(90 * 70, dtype=bool)
        expected[order[: min(n_pixels, n_with_flux)]] = True
        np.testing.assert_array_equal(selected.ravel(), expected)


def test_pixels_with_flux():
    """In one of the given channels, inside of the selection."""
    planes = np.zeros((3, 2, 3, 4))
    planes[0, 0, 0, 1] = 0.5
    planes[1, 1, 2, 3] = -1e-9
    planes[2, 0, 1, 0] = 2.0
    l, m = np.linspace(0.1, -0.1, 3), np.linspace(-0.1, 0.2, 4)  # noqa: E741
    selection = np.ones((3, 4), dtype=bool)
    selection[0, 1] = False
    for options, expected in [
        ({"image_channels": [0, 1, 2]}, [(0, 1), (1, 0), (2, 3)]),
        ({"image_channels": [1]}, [(2, 3)]),
        ({"image_channels": [0, 2], "selection": selection}, [(1, 0)]),
    ]:
        found = pixels_with_flux(planes, l, m, **options)
        assert found.shape == (3, 4) and found.dtype == bool
        assert list(zip(*np.nonzero(found), strict=True)) == expected


def test_reference_direction_of_an_image():
    image = xr.Dataset()
    assert image_reference_direction(image) is None
    image.attrs["coordinate_system_info"] = {
        "reference_direction": {"data": [1.2, 1.1], "attrs": {"frame": "FK5"}},
    }
    ra_dec, frame = image_reference_direction(image)
    np.testing.assert_array_equal(ra_dec, CENTER)
    assert frame == "fk5"
