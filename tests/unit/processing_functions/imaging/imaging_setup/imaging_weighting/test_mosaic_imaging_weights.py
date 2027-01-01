"""The uniform and Briggs weights of a mosaic, for data of the exact interferometer."""

import numpy as np
import pytest

from astroviper.processing_functions.imaging.config_check.mosaic import (
    find_times_that_reach_image,
)
from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights import (
    calculate_imaging_weights,
)
from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.mosaic_imaging_weights import (
    calculate_mosaic_imaging_weights,
    field_of_beam,
)
from astroviper.processing_functions.imaging.imaging_setup.mosaic_beam import (
    mean_round_beam,
)
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    MOSAIC_DATA_GROUP,
    add_mosaic_data_group,
)
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging import exact_small_mosaic as mosaic

FREQUENCY = (3.0e9, 3.1e9)
BRIGGS = {"weighting": "briggs", "robust": 0.0}
WHOLE_IMAGE = np.full(len(FREQUENCY), np.inf)
SMALL_FIELD = np.full(len(FREQUENCY), 30 * field.CELL)


@pytest.fixture(scope="module")
def observation():
    ms_xdt = mosaic.observe(frequency=FREQUENCY)
    ms_xdt.FLAG.values[3, 5] = True
    return ms_xdt


def _weights(
    measurement_sets,
    params=BRIGGS,
    field_size=SMALL_FIELD,
    image_size=mosaic.IMAGE_SIZE,
):
    """The weights ``[time, baseline_id, frequency]`` of each Measurement Set."""
    (ps_xdt, img_xds, *_), options = field.image_arguments(
        measurement_sets, frequency=FREQUENCY, image_size=image_size
    )
    reaches = find_times_that_reach_image(ps_xdt, img_xds, options["beam_models"], None)
    add_mosaic_data_group(ps_xdt, img_xds, reaches, "base")
    if field_size is None:
        calculate_imaging_weights(
            ps_xdt,
            img_xds,
            imaging_weights_params=params,
            ms_data_group_in_name=MOSAIC_DATA_GROUP,
            ms_data_group_out_name=MOSAIC_DATA_GROUP,
            ms_data_group_out_modified={"weight_imaging": "WEIGHT_IMAGING"},
            overwrite=True,
        )
    else:
        calculate_mosaic_imaging_weights(
            ps_xdt, img_xds, params, field_size, MOSAIC_DATA_GROUP
        )
    result = []
    for ms_xdt in ps_xdt.values():
        group = ms_xdt.attrs["data_groups"][MOSAIC_DATA_GROUP]
        weight = ms_xdt[group["weight_imaging"]]
        assert weight.dims == ms_xdt.WEIGHT.dims
        # All correlations have the same.
        of_first = np.broadcast_to(weight.values[..., :1], weight.shape)
        np.testing.assert_array_equal(weight.values, of_first)
        result.append(weight.values[..., 0])
    return result


def _times(ms_xdt, times):
    return ms_xdt.isel(time=times)


@pytest.mark.parametrize("weighting", ["uniform", "briggs", "briggs_abs"])
def test_a_field_as_large_as_the_image_gives_the_weights_of_one_field(
    observation, weighting
):
    params = {"weighting": weighting, "robust": 0.5, "briggs_abs_noise": 1.0}
    (ours,) = _weights([observation], params, WHOLE_IMAGE)
    (of_image,) = _weights([observation], params, None)
    np.testing.assert_array_equal(ours, of_image)
    assert np.isnan(ours[3, 5]).all() and np.isfinite(ours).sum() == ours.size - 2


def test_a_robust_means_the_same_in_an_image_of_any_size(observation):
    (small,) = _weights([observation])
    (large,) = _weights([observation], image_size=[160, 200])
    np.testing.assert_array_equal(small, large)
    # With cells of the inverse of the image the weights would be others.
    (small,) = _weights([observation], field_size=WHOLE_IMAGE)
    (large,) = _weights([observation], field_size=WHOLE_IMAGE, image_size=[160, 200])
    assert np.nanmax(np.abs(large / small - 1)) > 0.05


def test_a_density_for_each_phase_center(observation):
    """Each has the weights that it has alone, also if its times are in two Measurement Sets."""
    params = {**BRIGGS, "per_field_weighting": True}
    (together,) = _weights([observation], params)
    for center in range(9):
        times = np.arange(center, observation.sizes["time"], 9)
        (alone,) = _weights([_times(observation, times)])
        np.testing.assert_array_equal(together[times], alone)
    (shared,) = _weights([observation])
    assert np.nanmax(np.abs(together / shared - 1)) > 0.05

    parts = _weights(
        [_times(observation, slice(0, 13)), _times(observation, slice(13, None))],
        params,
    )
    np.testing.assert_allclose(np.concatenate(parts), together, rtol=1e-12)


def test_one_density_for_all_measurement_sets(observation):
    (together,) = _weights([observation])
    parts = _weights(
        [_times(observation, slice(0, 10)), _times(observation, slice(10, None))]
    )
    np.testing.assert_allclose(np.concatenate(parts), together, rtol=1e-12)


def test_autocorrelations_do_not_count(observation):
    """They would fill one cell of the density."""
    flagged, with_auto = observation.copy(deep=True), observation.copy(deep=True)
    flagged.FLAG.values[:, 0] = True
    with_auto.UVW.values[:, 0] = 0.0
    names = with_auto.baseline_antenna2_name.values.copy()
    names[0] = with_auto.baseline_antenna1_name.values[0]
    with_auto.dataset = with_auto.to_dataset(inherit=False).assign_coords(
        baseline_antenna2_name=("baseline_id", names)
    )
    (expected,), (weights,) = _weights([flagged]), _weights([with_auto])
    np.testing.assert_array_equal(weights, expected)
    assert np.isnan(weights[:, 0]).all() and np.isfinite(weights[0, 1:]).all()


def test_the_field_ends_where_the_power_beam_is_0_2(observation):
    (ps_xdt, *_), options = field.image_arguments([observation], frequency=FREQUENCY)
    models = options["beam_models"]
    width = field_of_beam(ps_xdt, models, None, FREQUENCY)
    radius, power_beam = mean_round_beam(ps_xdt, models, None, np.array(FREQUENCY))
    for beam, diameter in zip(power_beam, width, strict=True):
        assert np.interp(0.5 * diameter, radius, beam) == pytest.approx(0.2, abs=1e-12)
        assert (beam[radius < 0.5 * diameter] > 0.2).all()
