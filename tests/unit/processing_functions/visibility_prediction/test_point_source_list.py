"""The list of the point sources of a sky that are between the pixels."""

import numpy as np
import pytest
from xradio.image import make_empty_sky_image

from astroviper.processing_functions.visibility_prediction.point_source_list import (
    add_simulated_point_sources,
    data_group_of_point_sources,
    has_point_source_list,
    nearest_pixels,
    pixels_hold_point_sources,
    point_sources_of_channel,
)

CELL = 1e-5


@pytest.fixture
def img_xds():
    """An image of two channels without U, in another order than the Stokes parameters."""
    xds = make_empty_sky_image(
        phase_center=[1.0, 0.2],
        image_size=[10, 8],
        cell_size=np.array([-CELL, CELL]),
        frequency_coords=np.array([3.0e9, 3.1e9]),
        pol_coords=["I", "Q", "V"],
        time_coords=[0],
        direction_reference="fk5",
        do_sky_coords=False,
    ).isel(polarization=[2, 0, 1])
    xds.attrs["data_groups"] = {"other": {}, "base": {"sky": "SKY"}}
    return xds


def test_the_list_of_a_simulated_sky(img_xds):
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
    l = -CELL * (np.arange(50) - 25)  # noqa: E741
    m = CELL * (np.arange(41) - 20)
    rng = np.random.default_rng(2)
    pixel = rng.uniform([-0.5, -0.5], [49.5, 40.5], (300, 2))
    pixel[:100] = rng.integers(0, [50, 41], (100, 2))
    pixel[:100] += rng.choice([-0.5, 0.0, 0.5], (100, 2))
    places = np.stack([l[0] - CELL * pixel[:, 0], m[0] + CELL * pixel[:, 1]], axis=1)
    found, is_inside = nearest_pixels(l, m, places)
    distance = np.abs(np.stack([l[found[:, 0]], m[found[:, 1]]], axis=1) - places).max(
        axis=1
    )
    # At the sides of the image the rounding tells whether a place is inside.
    at_the_side = np.any((pixel < -0.49) | (pixel > [49.49, 40.49]), axis=1)
    assert is_inside[~at_the_side].all() and at_the_side.any()
    assert distance[is_inside].max() < 0.5 * CELL * (1 + 1e-9)
    in_middle = is_inside & (distance > 0.499 * CELL)
    assert np.count_nonzero(in_middle) > 30
    inner = np.all((pixel > 0) & (pixel < [49, 40]), axis=1)
    np.testing.assert_array_equal(found[inner], np.ceil(pixel[inner] - 0.5))
    for shift in (-1e-9, 1e-9):
        moved, _ = nearest_pixels(l, m, places[inner] + shift * CELL)
        np.testing.assert_array_equal(moved, found[inner])
    # The part has the places that lie well inside of it.
    part, is_there = nearest_pixels(l[7:43], m[5:38], places)
    well_inside = np.all((pixel > [7, 5]) & (pixel < [42, 37]), axis=1)
    assert np.count_nonzero(well_inside & in_middle) > 20
    assert is_there[well_inside].all()
    np.testing.assert_array_equal(part[well_inside] + [7, 5], found[well_inside])
    outside = [[l[0] + 0.51 * CELL, 0.0], [0.0, m[-1] + 0.51 * CELL], [9.0, 0.0]]
    assert not nearest_pixels(l, m, np.array(outside))[1].any()
