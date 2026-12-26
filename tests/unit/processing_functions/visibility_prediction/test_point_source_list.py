"""The list of the point sources of a sky model that are between the pixels."""

import numpy as np
import pytest

from astroviper.processing_functions.visibility_prediction.point_source_list import (
    PointSources,
    add_simulated_point_sources,
    data_group_of_point_sources,
    has_point_source_list,
    make_point_source_list,
    nearest_pixels,
    pixels_hold_point_sources,
    point_sources_of_channel,
    set_point_sources_of_channel,
    turn_point_source_flux,
)
from tests.unit.processing_functions.imaging import exact_small_field as field

DIMS = ("time", "frequency", "polarization", "l", "m")


@pytest.fixture
def img_xds():
    """An image of two channels without U, in another order than the Stokes parameters."""
    img_xds = field.empty_image(
        ["I", "Q", "V"], frequency=(3.0e9, 3.1e9), direction_reference="fk5"
    ).isel(polarization=[2, 0, 1])
    shape = [img_xds.sizes[name] for name in DIMS]
    residual = np.ones(shape, np.float32)
    img_xds["SKY_RESIDUAL"] = (DIMS, residual, {"sky_convention": "flat_noise"})
    img_xds.attrs["data_groups"] = {
        "residual": {"sky": "SKY_RESIDUAL", "primary_beam": "PRIMARY_BEAM"}
    }
    return img_xds


def _sources(n_source, seed):
    rng = np.random.default_rng(seed)
    return PointSources(rng.normal(size=(n_source, 4)), rng.normal(size=(n_source, 2)))


def test_each_channel_has_its_own_list(img_xds):
    assert not has_point_source_list(img_xds)
    assert [x.shape for x in point_sources_of_channel(img_xds, (0, 1))] == [
        (0, 4),
        (0, 2),
    ]
    make_point_source_list(img_xds, 3)

    assert has_point_source_list(img_xds)
    group = img_xds.attrs["data_groups"]["model"]
    # The group of a model update.
    assert group["sky"] == "SKY_MODEL" and group["primary_beam"] == "PRIMARY_BEAM"
    assert img_xds.SKY_MODEL.dtype == np.float32 and not img_xds.SKY_MODEL.any()
    flux, ra_dec = (
        img_xds[group[role]] for role in ("point_source_flux", "point_source_ra_dec")
    )
    assert flux.dims == ("time", "frequency", "polarization", "point_source")
    assert ra_dec.dims == ("time", "frequency", "point_source", "sky_dir_label")
    assert flux.shape == (1, 2, 3, 3) and ra_dec.shape == (1, 2, 3, 2)
    assert flux.attrs == {"type": "point_source_flux", "units": "Jy"}
    assert ra_dec.attrs == {"type": "sky_coord", "units": "rad", "frame": "fk5"}
    assert ra_dec.sky_dir_label.values.tolist() == ["ra", "dec"]
    for of_list in (flux, ra_dec):
        assert of_list.dtype == np.float64 and np.isnan(of_list).all()
    assert len(point_sources_of_channel(img_xds, (0, 0)).flux) == 0

    first, second = _sources(3, 1), _sources(1, 2)
    set_point_sources_of_channel(img_xds, (0, 0), _sources(2, 3))
    set_point_sources_of_channel(img_xds, (0, 1), first)
    set_point_sources_of_channel(img_xds, (0, 0), second)
    v, i, q = flux.values[0, 1]
    np.testing.assert_array_equal(np.stack([i, q, v], axis=1), first.flux[:, [0, 1, 3]])
    np.testing.assert_array_equal(ra_dec.values[0, 1], first.ra_dec)
    assert np.isnan(flux.values[0, 0, :, 1:]).all()
    assert np.isnan(ra_dec.values[0, 0, 1:]).all()
    for channel, given in enumerate((second, first)):
        found = point_sources_of_channel(img_xds, (0, channel))
        i_q_v = [0, 1, 3]
        np.testing.assert_array_equal(found.flux[:, i_q_v], given.flux[:, i_q_v])
        np.testing.assert_array_equal(found.ra_dec, given.ra_dec)
        # The image has no U. It is 0 relative to its axis m, not relative to north.
        of_axes = turn_point_source_flux(found, field.CENTER, to_north=False)
        np.testing.assert_allclose(of_axes[:, 2], 0.0, atol=1e-12)
        assert np.abs(found.flux[:, 2]).min() > 0.01

    # A list for a sky model that is there already.
    img_xds.SKY_MODEL.values[..., 3, 4] = 2.0
    make_point_source_list(img_xds, 5)
    assert np.all(img_xds.SKY_MODEL.values[..., 3, 4] == 2.0)
    assert img_xds.sizes["point_source"] == 5
    assert np.isnan(img_xds.POINT_SOURCE_FLUX).all()


def test_what_a_list_does_not_take(img_xds):
    with pytest.raises(ValueError, match="must be at least 1 for a list, got 0"):
        make_point_source_list(img_xds, 0)
    without_beam_models = img_xds.copy()
    without_beam_models["SKY_RESIDUAL"] = img_xds.SKY_RESIDUAL.drop_attrs()
    with pytest.raises(ValueError, match="needs beam_models.* got None"):
        make_point_source_list(without_beam_models, 3)
    without_intensity = img_xds.isel(polarization=[0, 2])
    with pytest.raises(ValueError, match=r"needs Stokes I, got \['V', 'Q'\]"):
        make_point_source_list(without_intensity, 3)
    for image in (without_beam_models, without_intensity):
        assert "SKY_MODEL" not in image

    make_point_source_list(img_xds, 3)
    set_point_sources_of_channel(img_xds, (0, 1), _sources(3, 1))
    before = img_xds.copy(deep=True)
    with pytest.raises(ValueError, match="'other' can have no list .* of 'model' is"):
        make_point_source_list(img_xds, 3, image_data_group_out_name="other")
    with pytest.raises(ValueError, match="places for 3 point sources, got 4"):
        set_point_sources_of_channel(img_xds, (0, 1), _sources(4, 1))
    assert img_xds.equals(before)
    for name, place in (("POINT_SOURCE_FLUX", (0, 1, 2, 1)), ("POINT_SOURCE_RA_DEC", (0, 1, 1, 0))):  # fmt: skip
        for value in (np.nan, np.inf):
            wrong = before.copy(deep=True)
            wrong[name].values[place] = value
            with pytest.raises(ValueError, match=r"channel \(0, 1\).* places \[1\]"):
                point_sources_of_channel(wrong, (0, 1))


def test_the_turn_between_north_and_the_axis_of_an_image():
    """The pole is among the sources."""
    center = (1.0, np.pi / 2 - 1.6 * field.ARCMIN)
    pixels = [(4.3, 7.8), (24.5, 36.2), (23.1, 37.4), (45.0, 60.0)]
    sources = PointSources(
        _sources(4, 5).flux,
        np.array([field.source_ra_dec(center, pixel) for pixel in pixels]),
    )
    given = sources.flux.copy()
    on_axis = turn_point_source_flux(sources, np.array(center), to_north=False)
    angle = np.array([field.angle_of_axis_m_at(center, pixel) for pixel in pixels])
    assert np.ptp(angle) > np.pi / 2
    # An angle from north is larger than that from the axis by the angle of the axis.
    linear = (given[:, 1] + 1j * given[:, 2]) * np.exp(-2j * angle)
    np.testing.assert_allclose(on_axis[:, 1], linear.real, rtol=0, atol=1e-10)
    np.testing.assert_allclose(on_axis[:, 2], linear.imag, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(on_axis[:, [0, 3]], given[:, [0, 3]])
    np.testing.assert_array_equal(sources.flux, given)
    back = turn_point_source_flux(
        PointSources(on_axis, sources.ra_dec), np.array(center), to_north=True
    )
    np.testing.assert_allclose(back, given, rtol=0, atol=1e-14)


def test_the_list_of_a_simulated_sky(img_xds):
    img_xds.attrs["data_groups"]["base"] = {"sky": "SKY"}
    assert data_group_of_point_sources(img_xds) is None
    assert not pixels_hold_point_sources(img_xds, "base")
    assert [len(x) for x in point_sources_of_channel(img_xds, (0, 1), "base")] == [0, 0]
    rng = np.random.default_rng(1)
    flux, places = rng.normal(size=(2, 3, 5)), rng.normal(size=(5, 2))
    add_simulated_point_sources(img_xds, flux, places)

    assert has_point_source_list(img_xds, "base") and not has_point_source_list(img_xds)
    assert data_group_of_point_sources(img_xds) == "base"
    assert data_group_of_point_sources(img_xds, "SKY_MODEL") is None
    assert pixels_hold_point_sources(img_xds, "base")
    group = img_xds.attrs["data_groups"]["base"]
    of_list = [img_xds[group[f"point_source_{name}"]] for name in ("flux", "ra_dec")]
    assert [x.dims[2:] for x in of_list] == [
        ("polarization", "point_source"),
        ("point_source", "sky_dir_label"),
    ]
    assert of_list[0].attrs["units"] == "Jy" and of_list[1].attrs["units"] == "rad"
    assert of_list[1].attrs["frame"] == "fk5"
    # A place that one channel does not use.
    for values in of_list:
        values[0, 1, ..., 3 if values is of_list[0] else slice(None)] = np.nan
    of_list[1][0, 1] = places
    of_list[1][0, 1, 3] = np.nan
    for channel, used in enumerate(([0, 1, 2, 3, 4], [0, 1, 2, 4])):
        found = point_sources_of_channel(img_xds, (0, channel), "base")
        v, i, q = flux[channel][:, used]
        expected = np.stack([i, q, np.zeros(len(used)), v], axis=1)
        np.testing.assert_array_equal(found.flux, expected)
        np.testing.assert_array_equal(found.ra_dec, places[used])
    of_list[1][0, 1, 1, 0] = np.inf
    with pytest.raises(ValueError, match=r"channel \(0, 1\).* places \[1\]"):
        point_sources_of_channel(img_xds, (0, 1), "base")


def test_the_nearest_pixel_of_a_place():
    """It is the same one in a part of the image, and the first one in the middle of two
    pixels, whatever the rounding of the place is."""
    l = -field.CELL * (np.arange(50) - 25)  # noqa: E741
    m = field.CELL * (np.arange(41) - 20)
    rng = np.random.default_rng(2)
    pixel = rng.uniform([-0.5, -0.5], [49.5, 40.5], (300, 2))
    pixel[:100] = rng.integers(0, [50, 41], (100, 2))
    pixel[:100] += rng.choice([-0.5, 0.0, 0.5], (100, 2))
    places = np.stack(
        [l[0] - field.CELL * pixel[:, 0], m[0] + field.CELL * pixel[:, 1]], axis=1
    )
    found, is_inside = nearest_pixels(l, m, places)
    distance = np.abs(np.stack([l[found[:, 0]], m[found[:, 1]]], axis=1) - places).max(
        axis=1
    )
    # At the sides of the image the rounding tells whether a place is inside.
    at_the_side = np.any((pixel < -0.49) | (pixel > [49.49, 40.49]), axis=1)
    assert is_inside[~at_the_side].all() and at_the_side.any()
    assert distance[is_inside].max() < 0.5 * field.CELL * (1 + 1e-9)
    in_middle = is_inside & (distance > 0.499 * field.CELL)
    assert np.count_nonzero(in_middle) > 30
    inner = np.all((pixel > 0) & (pixel < [49, 40]), axis=1)
    np.testing.assert_array_equal(found[inner], np.ceil(pixel[inner] - 0.5))
    for shift in (-1e-9, 1e-9):
        moved, _ = nearest_pixels(l, m, places[inner] + shift * field.CELL)
        np.testing.assert_array_equal(moved, found[inner])
    # The part has the places that lie well inside of it.
    part, is_there = nearest_pixels(l[7:43], m[5:38], places)
    well_inside = np.all((pixel > [7, 5]) & (pixel < [42, 37]), axis=1)
    assert np.count_nonzero(well_inside & in_middle) > 20
    assert is_there[well_inside].all()
    np.testing.assert_array_equal(part[well_inside] + [7, 5], found[well_inside])
    outside = [
        [l[0] + 0.51 * field.CELL, 0.0],
        [0.0, m[-1] + 0.51 * field.CELL],
        [9.0, 0.0],
    ]
    assert not nearest_pixels(l, m, np.array(outside))[1].any()
