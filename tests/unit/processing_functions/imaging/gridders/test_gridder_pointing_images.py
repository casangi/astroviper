"""The reference gridder of the tests against a calculation by hand, with vectors."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    add_tangent_plane_data_group,
    add_tangent_plane_geometry,
)
from tests.unit.processing_functions.imaging.gridders.gridder_pointing_images import (
    GridderPointingImages,
)
from tests.unit.processing_functions.imaging.mosaic_test_data import (
    CORRELATIONS,
    direction_at,
    make_image,
    make_mosaic,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact


def _turn_to_the_axes(truth, tangent_point, antenna):
    """``[2, 2]`` from the corrected data of an antenna at time 0 to correlations relative to
    the axis ``m`` of the image, carried to the pointing: through its receptors, as vectors."""
    pointing = exact.unit_vector(truth["pointing_ra_dec"][0, antenna])
    center = exact.unit_vector(truth["phase_center_ra_dec"][0])
    zenith, angle = truth["zenith"][0, antenna], truth["receptor_angle"][antenna]
    start = exact.unit_vector(tangent_point)
    axes = [exact.carried(v, start, pointing) for v in exact.north_and_east(start)]
    to_circular = exact.LINEAR_TO_CIRCULAR if truth["circular"] else np.eye(2)
    of_data = exact.field_to_receptors(
        exact.receptor_vectors(center, zenith, angle), center, truth["circular"]
    )
    of_axes = to_circular @ (
        np.stack(exact.receptor_vectors(pointing, zenith, angle)) @ np.stack(axes, -1)
    )
    return to_circular @ np.linalg.inv(of_axes) @ of_data @ np.linalg.inv(to_circular)


@pytest.mark.parametrize("basis", ["circular", "linear"])
def test_the_image_of_one_visibility(basis):
    """The beam has a radius of 2e-3 rad and is 0.3 rad from the tangent point, where the
    projection makes it narrower by 5 %. The data are at 1.05 times the frequency of the
    image, where the beam is narrower by this factor, too."""
    tangent_point = np.array([0.4, 1.1])
    phase_center_lm = np.array([-0.25, 0.16])
    mosaic = make_mosaic(
        basis,
        tangent_point,
        [phase_center_lm],
        (0, 1),
        1,
        (1.155e9,),
        pointing_error=2e-5,
    )
    truth, ps_xdt = mosaic.truth, {"a": mosaic.ms_xdt}
    img_xds = make_image(
        tangent_point, 5, 4, 8e-4, (1.1e9,), CORRELATIONS[basis], phase_center_lm + 1e-4
    )
    rng = np.random.default_rng(5)
    visibility = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    ps_xdt["a"].VISIBILITY[:] = visibility.ravel()
    add_tangent_plane_data_group(ps_xdt, img_xds)
    add_tangent_plane_geometry(ps_xdt, img_xds, {"a": mosaic.response})
    radius = np.linspace(0.0, 2e-3, 4001)
    round_beam = (1.0 - (radius / 2e-3) ** 2) ** 2
    gcf_xds = xr.Dataset(
        {"ROUND_BEAM": (("frequency", "radius"), round_beam[None])},
        coords={"radius": radius},
    )
    grid, normalization = np.zeros((1, 1, 4, 5, 4), complex), np.ones((1, 1, 4))
    weight = ps_xdt["a"].WEIGHT_IMAGING.values
    GridderPointingImages.grid(
        ps_xdt["a"], img_xds, gcf_xds, weight, [0], [0], [0, 1, 2, 3], grid, normalization,
        "tangent_plane", None, 1,
    )  # fmt: skip

    turn = [_turn_to_the_axes(truth, tangent_point, antenna) for antenna in (0, 1)]
    turned = (turn[0] @ visibility @ turn[1].conj().T).ravel()
    center = exact.unit_vector(truth["phase_center_ra_dec"][0])
    pointing = exact.unit_vector(truth["pointing_ra_dec"][0]).sum(axis=0)
    pointing /= np.linalg.norm(pointing)
    north, east = exact.north_and_east(center)
    baseline = truth["uvw"][0, 0] @ [east, north, center]
    expected = np.zeros((4, 5, 4), complex)
    for i, j in np.ndindex(5, 4):
        pixel = direction_at(tangent_point, (img_xds.l.values[i], img_xds.m.values[j]))
        distance = np.linalg.norm(np.cross(pixel, pointing)) * 1.05
        beam = max(1.0 - (distance / 2e-3) ** 2, 0.0) ** 2
        turns = baseline @ (pixel - center) * 1.155e9 / exact.SPEED_OF_LIGHT
        expected[:, i, j] = beam * np.exp(-2j * np.pi * turns) * turned
    assert np.count_nonzero(expected[0]) == 16  # the other 4 pixels are beyond the beam
    # The distance is exact to first order in the angle from the pointing: 4e-4.
    np.testing.assert_allclose(
        grid[0, 0] / weight[0, 0, 0, 0], expected, rtol=0, atol=1e-3
    )
    np.testing.assert_allclose(normalization[0, 0], 1.0 + weight[0, 0, 0])
