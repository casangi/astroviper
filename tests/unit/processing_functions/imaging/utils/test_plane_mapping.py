"""The maps of the visibility axes onto the planes of a grid."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.utils.plane_mapping import (
    checked_plane_map,
    checked_plane_maps,
    get_polarization_map,
    get_time_map,
)


def _coordinates(**sizes):
    return xr.Dataset(coords={name: np.arange(n) for name, n in sizes.items()})


MS = _coordinates(time=3, frequency=2, polarization=2)


def _with_correlations(*labels):
    return xr.Dataset(coords={"polarization": list(labels)})


def test_every_visibility_time_maps_onto_the_one_image_time():
    time_map = get_time_map(_coordinates(time=1), MS)
    np.testing.assert_array_equal(time_map, [0, 0, 0])
    assert time_map.dtype == np.int64


def test_an_image_of_several_times_is_refused():
    with pytest.raises(ValueError, match="one image time plane; received 2"):
        get_time_map(_coordinates(time=2), MS)


@pytest.mark.parametrize(
    "image, data, expected",
    [
        (("XX", "XY", "YX", "YY"), ("XX", "XY", "YX", "YY"), [0, 1, 2, 3]),
        (("RR", "RL", "LR", "LL"), ("RR", "LL", "LR", "RL"), [0, 3, 2, 1]),
        (("RL", "RR", "LL", "LR"), ("RR", "RL", "LR", "LL"), [1, 0, 3, 2]),
        # The grids of a Stokes image have the correlations RR, LL or XX, XY, YX, YY.
        (("I", "V"), ("RR", "LL"), [0, 1]),
        (("I", "V"), ("LL", "RR"), [1, 0]),
        (("I", "Q", "U", "V"), ("YY", "XX", "YX", "XY"), [3, 0, 2, 1]),
    ],
)
def test_each_correlation_maps_onto_the_plane_with_its_label(image, data, expected):
    polarization_map = get_polarization_map(
        _with_correlations(*image), _with_correlations(*data)
    )
    np.testing.assert_array_equal(polarization_map, expected)
    assert polarization_map.dtype == np.int64


@pytest.mark.parametrize(
    "image, message",
    [
        (
            ("XX", "XY", "YX", "YY"),
            "the image polarization axis must match the measurement set: 4 image "
            "polarizations for 2 visibility polarizations.",
        ),
        (("XX", "YY"), r"correlations \['XX', 'YY'\] and .* \['RR', 'LL'\]"),
    ],
)
def test_an_image_of_other_polarizations_is_refused(image, message):
    with pytest.raises(ValueError, match=message):
        get_polarization_map(_with_correlations(*image), _with_correlations("RR", "LL"))


def test_checked_maps_are_contiguous_int64():
    maps = checked_plane_maps(
        MS, (1, 3, 2), [0, 0, 0], np.array([2, 9, 0])[::2], np.array([0, 1], np.int32)
    )
    for plane_map, expected in zip(maps, ([0, 0, 0], [2, 0], [0, 1]), strict=True):
        np.testing.assert_array_equal(plane_map, expected)
        assert plane_map.dtype == np.int64 and plane_map.flags.c_contiguous


@pytest.mark.parametrize(
    "axis, samples",
    [
        ("time", "times"),
        ("frequency", "channels"),
        ("polarization", "correlations"),
    ],
)
def test_a_map_outside_the_grid_is_refused(axis, samples):
    message = (
        rf"{axis}_map must give each of the 2 visibility {samples} a {axis} plane "
        r"of the grid \(0 to 0\)"
    )
    for plane_map in ([0, 1], [-1, 0], [0]):
        with pytest.raises(ValueError, match=message):
            checked_plane_map(axis, plane_map, 2, 1)
    with pytest.raises(ValueError, match=f"{axis}_map must have an integer dtype"):
        checked_plane_map(axis, [0.0, 0.0], 2, 1)
