"""Observed minus model visibilities, and the memory that they take."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.residual_update.calculate_residual_visibilities import (
    calculate_residual_visibilities,
    drop_visibilities,
)

DIMS = ("time", "baseline_id", "frequency", "polarization")


def processing_set(type_of_data=np.complex64, type_of_model=np.complex64):
    rng = np.random.default_rng(2)
    observed, model = rng.normal(size=(2, 3, 5, 2, 4)) + 1j * rng.normal(
        size=(2, 3, 5, 2, 4)
    )
    ms_xds = xr.Dataset(
        {
            "VISIBILITY": (DIMS, observed.astype(type_of_data)),
            "VISIBILITY_CYCLE_MODEL": (DIMS, model.astype(type_of_model)),
        },
        attrs={
            "data_groups": {
                "base": {"correlated_data": "VISIBILITY"},
                "cycle_model": {"correlated_data": "VISIBILITY_CYCLE_MODEL"},
            }
        },
    )
    return xr.DataTree.from_dict({"ms": ms_xds})


@pytest.mark.parametrize(
    "types, same_memory",
    [
        ((np.complex64, np.complex64), True),
        ((np.complex64, np.complex128), True),
        ((np.complex128, np.complex64), False),
    ],
)
def test_the_residual_takes_the_memory_of_a_model_that_goes(types, same_memory):
    ps_xdt, other = processing_set(*types), processing_set(*types)
    observed, model = (
        ps_xdt["ms"][n].values for n in ("VISIBILITY", "VISIBILITY_CYCLE_MODEL")
    )
    expected = observed - model
    calculate_residual_visibilities(ps_xdt, keep_model=False)

    ms_xdt = ps_xdt["ms"]
    residual = ms_xdt.VISIBILITY_CYCLE_RESIDUAL
    np.testing.assert_array_equal(residual, expected)
    assert residual.dims == DIMS and residual.dtype == max(types, key=np.dtype)
    assert np.shares_memory(residual, model) == same_memory
    assert set(ms_xdt.data_vars) == {"VISIBILITY", "VISIBILITY_CYCLE_RESIDUAL"}
    assert set(ms_xdt.attrs["data_groups"]) == {"base", "cycle_residual"}
    np.testing.assert_array_equal(observed, other["ms"].VISIBILITY)

    # The model stays without the option, and the next residual takes the memory of this one.
    calculate_residual_visibilities(other)
    first = other["ms"].VISIBILITY_CYCLE_RESIDUAL.values
    np.testing.assert_array_equal(first, expected)
    assert set(other["ms"].attrs["data_groups"]) == {
        "base",
        "cycle_model",
        "cycle_residual",
    }
    other["ms"].VISIBILITY_CYCLE_MODEL.values[:] = 0.0
    calculate_residual_visibilities(other)
    np.testing.assert_array_equal(other["ms"].VISIBILITY_CYCLE_RESIDUAL, observed)
    assert np.shares_memory(other["ms"].VISIBILITY_CYCLE_RESIDUAL, first)


def test_the_visibilities_of_a_data_group_can_go():
    ps_xdt = processing_set()
    drop_visibilities(ps_xdt, "cycle_residual")
    assert set(ps_xdt["ms"].data_vars) == {"VISIBILITY", "VISIBILITY_CYCLE_MODEL"}
    drop_visibilities(ps_xdt, "cycle_model")
    assert set(ps_xdt["ms"].data_vars) == {"VISIBILITY"}
    assert set(ps_xdt["ms"].attrs["data_groups"]) == {"base"}
