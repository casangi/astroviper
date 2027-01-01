"""Geometry of a mosaic on its tangent plane, against vectors in three dimensions."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    tangent_plane_uvw,
)
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    add_mosaic_data_group,
    add_tangent_plane_data_group,
    add_tangent_plane_geometry,
    has_several_phase_centers,
    is_on_tangent_plane,
)
from tests.unit.processing_functions.imaging.mosaic_test_data import (
    make_image,
    make_mosaic,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact


@pytest.mark.parametrize("basis, declination", [("linear", -0.35), ("circular", 1.31)])
def test_the_geometry_is_that_of_the_vectors(basis, declination):
    """One phase centre is 0.2 rad from the tangent point, where the projection makes the
    beams narrower by 2 % along one direction."""
    tangent_point = np.array([1.0, declination])
    mosaic = make_mosaic(
        basis,
        tangent_point,
        [[0.01, -0.02], [-0.18, 0.1]],
        (0, 1, 1),
        n_time=2,
        pointing_error=5e-3,
    )
    truth, ms_xdt = mosaic.truth, mosaic.ms_xdt
    image = make_image(tangent_point, 6, 8, 1e-3)
    ps_xdt = {"a": ms_xdt}
    # The second call replaces the result of the first one.
    add_tangent_plane_geometry(
        ps_xdt, make_image([0.9, 0.0], 6, 8, 1e-3), {"a": mosaic.response}
    )
    add_tangent_plane_geometry(ps_xdt, image, {"a": mosaic.response})
    xds = ms_xdt["tangent_plane_geometry_xds"]

    start = exact.unit_vector(tangent_point)
    m_axis, l_axis = exact.north_and_east(start)
    for time, antenna in np.ndindex(4, 3):
        center = exact.unit_vector(truth["phase_center_ra_dec"][time])
        pointing = exact.unit_vector(truth["pointing_ra_dec"][time, antenna])
        zenith = truth["zenith"][time, antenna]
        # A step along l or m changes n, too, because the direction stays a unit vector.
        steps = [
            axis - (axis @ pointing) / (start @ pointing) * start
            for axis in (l_axis, m_axis)
        ]
        antenna_axes = [
            [axis @ step for step in steps]
            for axis in exact.azimuth_and_elevation(pointing, zenith)
        ]
        receptor = {
            name: exact.receptor_vectors(
                direction, zenith, truth["receptor_angle"][antenna]
            )[0]
            for name, direction in (("center", center), ("pointing", pointing))
        }
        north, east = exact.north_and_east(center)
        m_carried, l_carried = (
            exact.carried(axis, start, pointing) for axis in (m_axis, l_axis)
        )
        expected = {
            "PHASE_CENTER_LM": [center @ l_axis, center @ m_axis],
            "POINTING_LM": [pointing @ l_axis, pointing @ m_axis],
            "ANTENNA_AXES": antenna_axes,
            "RECEPTOR_ANGLE": np.exp(
                1j
                * np.arctan2(
                    receptor["pointing"] @ l_carried, receptor["pointing"] @ m_carried
                )
            ),
            "CORRECTED_ANGLE": np.exp(
                1j * np.arctan2(receptor["center"] @ east, receptor["center"] @ north)
            ),
        }
        for name, values in expected.items():
            found = xds[name].isel(time=time)
            if "antenna_name" in found.dims:
                found = found.isel(antenna_name=antenna)
            found = found.values
            if name.endswith("ANGLE"):  # without the turns by 360 degrees
                found = np.exp(1j * found)
            np.testing.assert_allclose(found, values, rtol=0, atol=1e-12, err_msg=name)
    np.testing.assert_array_equal(xds.BEAM_MODEL_MAP, truth["beam_model_map"])
    assert xds.attrs == {"circular_receptors": basis == "circular"}
    assert xds.ANTENNA_AXES.dims == ("time", "antenna_name", "antenna_axis", "lm")
    assert xds.antenna_name.values.tolist() == ["ea00", "ea01", "ea02"]


def test_the_data_group_of_the_tangent_plane():
    tangent_point = np.array([1.0, 0.7])
    centers = {"a": [[0.01, -0.02], [-0.02, 0.01]], "b": [[0.0, 0.0]]}
    ps_xdt = {
        name: make_mosaic("linear", tangent_point, lm, seed=len(lm)).ms_xdt
        for name, lm in centers.items()
    }
    uvw = {name: ms_xdt.UVW.values.copy() for name, ms_xdt in ps_xdt.items()}
    before = dict(ps_xdt["a"].attrs["data_groups"]["corrected"])
    # The second call replaces the result of the first one.
    add_tangent_plane_data_group(ps_xdt, make_image([0.9, 0.7], 6, 8, 1e-3))
    add_tangent_plane_data_group(ps_xdt, make_image(tangent_point, 6, 8, 1e-3))
    for name, ms_xdt in ps_xdt.items():
        groups = ms_xdt.attrs["data_groups"]
        roles = {role: groups["tangent_plane"][role] for role in groups["corrected"]}
        assert groups["corrected"] == before
        assert roles == {**before, "uvw": "UVW_TANGENT_PLANE"}
        assert groups["tangent_plane"]["uvw_phase_center"] == "UVW"
        expected, _ = tangent_plane_uvw(
            uvw[name],
            ms_xdt["observation_geometry_xds"].PHASE_CENTER_RA_DEC.values,
            tangent_point,
        )
        np.testing.assert_array_equal(ms_xdt.UVW_TANGENT_PLANE, expected)
        np.testing.assert_array_equal(ms_xdt.UVW, uvw[name])
        assert ms_xdt.UVW_TANGENT_PLANE.dims == ms_xdt.UVW.dims
    # At the tangent point nothing changes.
    np.testing.assert_allclose(ps_xdt["b"].UVW_TANGENT_PLANE, uvw["b"], rtol=1e-12)


def test_the_data_group_of_a_mosaic():
    """Integrations that do not reach an image channel have no weight in its data channels,
    also in the group that the new one is made from."""
    tangent_point = np.array([1.0, 0.7])
    ps_xdt = {
        name: make_mosaic(
            "linear", tangent_point, lm, n_time=1, frequency=frequency
        ).ms_xdt
        for name, lm, frequency in (
            ("a", [[0.01, -0.02], [-0.02, 0.01]], (1.0e9, 1.1e9, 1.2e9)),
            ("b", [[0.01, -0.02]], (1.2e9,)),
        )
    }
    assert has_several_phase_centers(ps_xdt)
    assert not has_several_phase_centers({"b": ps_xdt["b"]})
    weight = {name: ms_xdt.WEIGHT.copy(deep=True) for name, ms_xdt in ps_xdt.items()}
    img_xds = make_image(tangent_point, 6, 8, 1e-3, (1.05e9, 1.2e9))
    reaches_image = {
        "a": xr.DataArray([[True, False], [False, True]]),
        "b": xr.DataArray([[False, True]]),
    }
    add_mosaic_data_group(ps_xdt, img_xds, reaches_image)
    assert is_on_tangent_plane(ps_xdt, "tangent_plane")
    assert not is_on_tangent_plane(ps_xdt, "corrected")
    is_used = np.array([[True, True, False], [False, False, True]])[:, None, :, None]
    np.testing.assert_array_equal(
        ps_xdt["a"].WEIGHT, np.where(is_used, weight["a"], np.nan)
    )
    np.testing.assert_array_equal(ps_xdt["b"].WEIGHT, weight["b"])


def _without_direction(image):
    del image.attrs["coordinate_system_info"]


def _in_another_frame(image):
    reference = image.attrs["coordinate_system_info"]["reference_direction"]
    reference["attrs"]["frame"] = "fk5"


def _on_the_other_side(image):
    reference = image.attrs["coordinate_system_info"]["reference_direction"]
    reference["data"] = [1.0 + np.pi, 0.0]


@pytest.mark.parametrize(
    "function, change, error, message",
    [
        ("group", _without_direction, ValueError, "must have a reference direction"),
        ("group", _in_another_frame, ValueError, "'fk5'.*'b' in 'icrs'"),
        ("geometry", _without_direction, ValueError, "must have a reference direction"),
        ("geometry", _on_the_other_side, ValueError, "phase centre .*'a'.*90 degrees"),
    ],
)
def test_an_image_that_does_not_fit_changes_nothing(function, change, error, message):
    mosaics = {
        name: make_mosaic("linear", [1.0, 0.7], [[0.0, 0.0]], (0, 1), 2)
        for name in "ab"
    }
    ps_xdt = {name: mosaic.ms_xdt for name, mosaic in mosaics.items()}
    ps_xdt["a"]["observation_geometry_xds"].attrs["frame"] = (
        "fk5" if change is _in_another_frame else "icrs"
    )
    before = {name: ms_xdt.copy(deep=True) for name, ms_xdt in ps_xdt.items()}
    image = make_image([1.0, 0.7], 6, 8, 1e-3)
    change(image)
    with pytest.raises(error, match=message):
        if function == "group":
            add_tangent_plane_data_group(ps_xdt, image)
        else:
            responses = {name: mosaic.response for name, mosaic in mosaics.items()}
            add_tangent_plane_geometry(ps_xdt, image, responses)
    for name, ms_xdt in ps_xdt.items():
        xr.testing.assert_identical(ms_xdt, before[name])


def test_a_measurement_set_without_its_geometry_or_response_changes_nothing():
    mosaics = {
        name: make_mosaic("linear", [1.0, 0.7], [[0.0, 0.0]], (0, 1), 2)
        for name in "ab"
    }
    ps_xdt = {name: mosaic.ms_xdt for name, mosaic in mosaics.items()}
    image = make_image([1.0, 0.7], 6, 8, 1e-3)
    del ps_xdt["b"]["observation_geometry_xds"]
    before = {name: ms_xdt.copy(deep=True) for name, ms_xdt in ps_xdt.items()}
    with pytest.raises(KeyError, match="'b' has no observation_geometry_xds"):
        add_tangent_plane_data_group(ps_xdt, image)
    with pytest.raises(KeyError, match=r"has no \['b'\]; it has \['a'\]"):
        add_tangent_plane_geometry(ps_xdt, image, {"a": mosaics["a"].response})
    for name, ms_xdt in ps_xdt.items():
        xr.testing.assert_identical(ms_xdt, before[name])


def test_only_antennas_with_data_need_a_direction_near_the_image():
    """An antenna is parked on the other side of the sky at one time, without data."""
    mosaic = make_mosaic("linear", [1.0, 0.7], [[0.01, 0.0]], (0, 1, 1, 0), 2)
    ms_xdt, response = mosaic.ms_xdt, mosaic.response
    image = make_image([1.0, 0.7], 6, 8, 1e-3)
    add_tangent_plane_geometry({"a": ms_xdt}, image, {"a": response}, "corrected")
    expected = ms_xdt["tangent_plane_geometry_xds"].dataset
    assert np.isfinite(expected.POINTING_LM).all()

    response["pointing_ra_dec"][1, 2] = [1.0 + np.pi, 0.0]
    before = ms_xdt.copy(deep=True)
    message = r"pointing of the antenna ea02 .*'a' at time 1, \[4.14.*90 degrees"
    for group in ("corrected", None):
        with pytest.raises(ValueError, match=message):
            add_tangent_plane_geometry({"a": ms_xdt}, image, {"a": response}, group)
    xr.testing.assert_identical(ms_xdt, before)

    has_antenna = (ms_xdt.baseline_antenna1_name == "ea02") | (
        ms_xdt.baseline_antenna2_name == "ea02"
    )
    for name, value in (("FLAG", True), ("WEIGHT_IMAGING", 0.0), ("WEIGHT", np.nan)):
        copy = before.copy(deep=True)
        copy[name][1, has_antenna.values] = value
        add_tangent_plane_geometry({"a": copy}, image, {"a": response}, "corrected")
        found = copy["tangent_plane_geometry_xds"].dataset
        for variable in ("POINTING_LM", "ANTENNA_AXES", "RECEPTOR_ANGLE"):
            wanted = expected[variable].copy(deep=True)
            wanted[1, 2] = np.nan
            xr.testing.assert_identical(found[variable], wanted)
        xr.testing.assert_identical(found.CORRECTED_ANGLE, expected.CORRECTED_ANGLE)
