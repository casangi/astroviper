"""Dropping the auto-correlations of a measurement set."""

import numpy as np
import xarray as xr

from astroviper.processing_functions.imaging.utils import drop_auto_correlations


def _measurement_set(antenna1, antenna2):
    n_baseline = len(antenna1)
    shape = (2, n_baseline, 3, 2)
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    samples = ("time", "baseline_id", "frequency", "polarization")
    dataset = xr.Dataset(
        {
            "VISIBILITY": (samples, values.astype(np.complex64), {"units": "Jy"}),
            "WEIGHT": (samples, values),
            "FLAG": (samples, values % 5 == 0),
            "EFFECTIVE_INTEGRATION_TIME": ("time", np.ones(2)),
        },
        coords={
            "baseline_id": np.arange(n_baseline),
            "baseline_antenna1_name": ("baseline_id", antenna1),
            "baseline_antenna2_name": ("baseline_id", antenna2),
        },
        attrs={"type": "visibility"},
    )
    return xr.DataTree(dataset=dataset)


def test_auto_correlations_are_dropped():
    ms_xdt = _measurement_set(["a", "a", "b", "b"], ["a", "b", "b", "c"])
    before = ms_xdt.to_dataset()
    assert drop_auto_correlations(ms_xdt) is None
    xr.testing.assert_identical(ms_xdt.to_dataset(), before.isel(baseline_id=[1, 3]))
    for name, variable in ms_xdt.data_vars.items():
        assert variable.dtype == before[name].dtype
        assert variable.values.flags.c_contiguous
    assert ms_xdt.EFFECTIVE_INTEGRATION_TIME.values is (
        before.EFFECTIVE_INTEGRATION_TIME.values
    )


def test_a_measurement_set_without_auto_correlations_is_not_touched():
    ms_xdt = _measurement_set(["a", "a"], ["b", "c"])
    before = {name: variable.values for name, variable in ms_xdt.data_vars.items()}
    drop_auto_correlations(ms_xdt)
    assert all(ms_xdt[name].values is values for name, values in before.items())
