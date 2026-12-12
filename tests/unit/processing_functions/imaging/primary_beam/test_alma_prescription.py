"""Continuum ALMA/ACA beam selection and its agreement with the cube imager."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.imaging_setup_continuum_single_field import (
    _convert_primary_beam_to_reference_frequency,
)
from astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam import (
    iter_continuum_primary_beam_planes,
    make_continuum_primary_beam_single_field,
)
from astroviper.processing_functions.imaging.primary_beam.make_primary_beam import (
    make_primary_beam_single_field,
    resolve_primary_beam_params,
)


@pytest.mark.parametrize(
    "beam_params", [None, {"telescope": "alma"}, {"telescope": "aca"}]
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_airy_mfs_and_mvc_share_the_cube_beam(beam_params, dtype):
    """Compare actual image coordinates and verify time/polarization broadcasting."""
    geometry = {"image_size": [31, 32], "cell_size": [-1e-5, 2e-5]}
    image = xr.Dataset(
        coords={
            "time": [0],
            "frequency": [90e9, 100e9],
            "polarization": ["I", "Q"],
            "l": (np.arange(31) - 15) * geometry["cell_size"][0],
            "m": (np.arange(32) - 16) * geometry["cell_size"][1],
        },
        attrs={"data_groups": {"residual": {}}},
    )
    cube, _ = make_primary_beam_single_field(
        image.copy(deep=True),
        geometry,
        float_dtype=dtype,
        **resolve_primary_beam_params(beam_params),
    )
    mvc, _ = make_continuum_primary_beam_single_field(
        image.reindex(time=[0, 1]),
        primary_beam_params=beam_params,
        float_dtype=dtype,
    )
    mfs = _convert_primary_beam_to_reference_frequency(
        image,
        primary_beam_params=beam_params,
        reference_frequency=100e9,
        n_taylor_terms=1,
        float_dtype=dtype,
        make_primary_beam_taylor=False,
    )
    for time in range(2):
        np.testing.assert_array_equal(
            mvc.PRIMARY_BEAM.isel(time=time), cube.PRIMARY_BEAM.isel(time=0)
        )
    np.testing.assert_array_equal(
        mfs.PRIMARY_BEAM_REFERENCE, cube.PRIMARY_BEAM.isel(frequency=1)
    )
    assert mfs.PRIMARY_BEAM_REFERENCE.dtype == np.dtype(dtype)


def test_airy_at_phase_center_on_one_pixel():
    """A beam sampled only on axis needs no radial interpolation table."""
    plane = next(
        iter_continuum_primary_beam_planes(
            [100e9],
            resolve_primary_beam_params({})["beam_model"],
            np.zeros(1),
            np.zeros(1),
            np.float64,
        )
    )
    np.testing.assert_array_equal(plane, [[1.0]])
