"""Continuum VLA/EVLA uses the cube's per-channel polynomial prescription."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.imaging_setup_continuum_single_field import (
    _convert_primary_beam_to_reference_frequency,
)
from astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam import (
    make_continuum_primary_beam_single_field,
)
from astroviper.processing_functions.imaging.primary_beam.make_primary_beam import (
    make_primary_beam_single_field,
    resolve_primary_beam_params,
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cut", [None, 0.006])
def test_cube_mfs_and_partitioned_mvc_use_identical_evla_beams(dtype, cut):
    """Compare separated frequencies, their power/cut, and reordered MVC chunks."""
    geometry = {"image_size": [31, 28], "cell_size": [-8e-4, 9e-4]}
    image = xr.Dataset(
        coords={
            "time": [0],
            "frequency": [1.1e9, 1.8e9, 5e9],
            "polarization": ["I", "Q"],
            "l": (np.arange(31) - 15) * geometry["cell_size"][0],
            "m": (np.arange(28) - 14) * geometry["cell_size"][1],
        },
        attrs={"data_groups": {"residual": {}}},
    )
    cube_params = (
        {"telescope": "vla"}
        if cut is None
        else {"telescope": "vla", "max_rad_1GHz": cut}
    )
    cube, _ = make_primary_beam_single_field(
        image.copy(deep=True),
        geometry,
        float_dtype=dtype,
        **resolve_primary_beam_params(cube_params),
    )
    assert cube.PRIMARY_BEAM.isel(l=0, m=0).max() == 0
    assert not np.array_equal(
        cube.PRIMARY_BEAM.isel(frequency=0), cube.PRIMARY_BEAM.isel(frequency=2)
    )

    for indices in ([2, 0], [1]):
        mvc, _ = make_continuum_primary_beam_single_field(
            image.isel(frequency=indices).copy(deep=True),
            primary_beam_params=cube_params,
            float_dtype=dtype,
        )
        np.testing.assert_array_equal(
            mvc.PRIMARY_BEAM, cube.PRIMARY_BEAM.isel(frequency=indices)
        )
        assert mvc.PRIMARY_BEAM.attrs["method"] == "beam_polynomial"
        assert "dish_diameters_m" not in mvc.PRIMARY_BEAM.attrs

    for index, frequency in enumerate(image.frequency.values):
        mfs = _convert_primary_beam_to_reference_frequency(
            image,
            primary_beam_params=cube_params,
            reference_frequency=frequency,
            n_taylor_terms=1,
            float_dtype=dtype,
            make_primary_beam_taylor=False,
        )
        np.testing.assert_array_equal(
            mfs.PRIMARY_BEAM_REFERENCE, cube.PRIMARY_BEAM.isel(frequency=index)
        )
        assert mfs.PRIMARY_BEAM_REFERENCE.attrs["method"] == "beam_polynomial"
