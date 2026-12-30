"""Power and imaging weights of a single output channel."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.relative_error_weighting import (
    apply_channel_relative_error,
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
