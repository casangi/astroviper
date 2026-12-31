"""Power and imaging weights of a single output channel."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.relative_error_weighting import (
    apply_channel_relative_error,
    apply_output_channel_weights,
)


@pytest.mark.parametrize("flux", [0.0, 12.0])
def test_channel_scale_uses_both_ms_and_preserves_raw_weights(flux):
    dims = ("time", "baseline_id", "frequency", "polarization")
    group = {"correlated_data": "V", "weight": "W", "flag": "F", "weight_imaging": "A"}
    inputs = {}
    for name, spatial in [("first", 0.5), ("second", 3.0)]:
        shape = (2, 2, 1, 2)
        ds = xr.Dataset(
            {
                "V": (dims, np.full(shape, complex(0, flux))),
                "W": (dims, np.broadcast_to([1.0, 3.0], shape).copy()),
                "F": (dims, np.zeros(shape, dtype=bool)),
                "A": (dims, np.full(shape, spatial)),
            },
            coords={
                "baseline_antenna1_name": ("baseline_id", ["a", "a"]),
                "baseline_antenna2_name": ("baseline_id", ["b", "a"]),
            },
            attrs={"data_groups": {"corrected": group}},
        )
        ds.V.values[:, 1] = 1e5  # autocorrelation
        ds.F.values[0, 0, :, 0] = True  # reject the pair
        inputs[name] = ds

    report = apply_channel_relative_error(inputs, "corrected")
    signal = 8 * flux**2 - 2 * 4
    floor = 6 * np.sqrt(max(signal, 0) + 4)
    scale = 8 / (7 * max(signal, floor))
    assert report["n_valid"] == 4
    assert report["imaging_weight_sum"] == 7
    assert report["corrected_power_jy2"] == pytest.approx(signal / 8)
    assert report["detected"] == (flux > 0)
    assert report["weight_scale"] == pytest.approx(scale)
    for name, spatial in [("first", 0.5), ("second", 3.0)]:
        ds = inputs[name]
        np.testing.assert_allclose(ds.A, scale * spatial)
        np.testing.assert_array_equal(ds.W, np.broadcast_to([1, 3], ds.W.shape))
        ds.F.values[:] = True
    empty = apply_channel_relative_error(inputs, "corrected")
    assert empty["weight_scale"] == 1
    assert empty["corrected_power_jy2"] is None
    assert empty["n_valid"] == 0


def test_output_channel_factors_pool_mapped_inputs_and_scale_original_arrays():
    dims = ("time", "baseline_id", "frequency", "polarization")
    roles = {"correlated_data": "V", "weight": "W", "flag": "F", "weight_imaging": "A"}

    def measurement(frequencies, flux, spatial):
        shape = (1, 1, len(frequencies), 2)
        return xr.Dataset(
            {
                "V": (
                    dims,
                    np.broadcast_to(
                        np.asarray(flux)[None, None, :, None], shape
                    ).astype(complex),
                ),
                "W": (dims, np.ones(shape)),
                "F": (dims, np.zeros(shape, dtype=bool)),
                "A": (dims, np.full(shape, spatial, dtype=float)),
            },
            coords={
                "frequency": frequencies,
                "baseline_antenna1_name": ("baseline_id", ["a"]),
                "baseline_antenna2_name": ("baseline_id", ["b"]),
            },
            attrs={"data_groups": {"base": roles}},
        )

    inputs = {
        "a": measurement([9.0, 11.0, 20.0], [6, 8, 0], 2),
        "b": measurement([10.5], [10], 3),
    }
    image = xr.Dataset(coords={"frequency": [10.0, 20.0, 30.0]})
    report = apply_output_channel_weights(inputs, image, "base")
    # The first plane pools three observed channels from the two MSes.
    signal = 2 * (6**2 + 8**2 + 10**2) - 2 * 6
    scale = 6 / (14 * signal)
    assert report["10.0"]["weight_scale"] == pytest.approx(scale)
    assert report["10.0"]["detected"]
    assert report["20.0"]["power_floor_jy2"] == pytest.approx(3 * np.sqrt(2))
    weak = 1 / (4 * 3 * np.sqrt(2))
    assert not report["20.0"]["detected"]
    assert report["30.0"]["n_valid"] == 0
    assert report["30.0"]["weight_scale"] == 1
    np.testing.assert_allclose(
        inputs["a"].A.values[0, 0, :, 0], [2 * scale, 2 * scale, 2 * weak]
    )
    np.testing.assert_allclose(inputs["b"].A.values, 3 * scale)
