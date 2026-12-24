"""Continuum VLA/EVLA uses the cube's per-channel polynomial prescription."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
from astroviper.processing_functions.antenna_beams.symmetric_beams import (
    symmetric_beam_image,
)
from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
    convert_primary_beam_to_reference_frequency,
)
from astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam import (
    make_continuum_primary_beam_single_field,
)
from astroviper.processing_functions.imaging.primary_beam.make_primary_beam import (
    make_primary_beam_single_field,
    resolve_primary_beam_model,
)

# CASA MFS image samples: l pixel, m pixel, power.
CASA_VLA_MFS_SAMPLES = np.array(
    [
        [100, 100, 1.0],
        [100, 125, 0.9640339016914368],
        [100, 150, 0.8078857064247131],
        [100, 175, 0.5965918302536011],
        [100, 199, 0.38711267709732056],
        [0, 0, 0.11041608452796936],
        [25, 150, 0.4628506600856781],
        [175, 25, 0.33019864559173584],
    ]
)

# Unclipped CASA MVC samples: l, m [rad], frequency [Hz], power.
CASA_VLA_MVC_SAMPLES = np.array(
    [
        [
            -0.00019392547244381441,
            0.00019392547244381441,
            999988830.2104049,
            0.9987678527832031,
        ],
        [
            -0.003975472185098195,
            -0.00484813681109536,
            999988830.2104049,
            0.5032012462615967,
        ],
        [
            0.00484813681109536,
            -0.00484813681109536,
            999988830.2104049,
            0.4352755546569824,
        ],
        [
            -0.00019392547244381441,
            0.00019392547244381441,
            1499984801.867004,
            0.9972193241119385,
        ],
        [
            0.0029573634547681695,
            -0.0029573634547681695,
            1499984801.867004,
            0.502850353717804,
        ],
        [
            0.00484813681109536,
            -0.00484813681109536,
            1499984801.867004,
            0.12125224620103836,
        ],
        [
            -0.00019392547244381441,
            0.00019392547244381441,
            1949981176.357943,
            0.9953176975250244,
        ],
        [
            -0.0027149566142134016,
            -0.001696847883883376,
            1949981176.357943,
            0.5063600540161133,
        ],
        [
            -0.0033452143996557985,
            -0.004217879025652963,
            1949981176.357943,
            0.10825737565755844,
        ],
        [0.00484813681109536, -0.00484813681109536, 1949981176.357943, 0.009361635],
    ]
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cut", [None, 0.006])
def test_cube_mfs_and_partitioned_mvc_use_identical_evla_beams(dtype, cut):
    """Compare separated frequencies, their power/cut, and reordered MVC chunks."""
    image = xr.Dataset(
        coords={
            "time": [0],
            "frequency": [1.1e9, 1.8e9, 5e9],
            "polarization": ["I", "Q"],
            "l": (np.arange(31) - 15) * -8e-4,
            "m": (np.arange(28) - 14) * 9e-4,
        },
        attrs={"data_groups": {"residual": {}}},
    )
    cube_params = (
        {"telescope": "vla"}
        if cut is None
        else {"telescope": "vla", "max_rad_1GHz": cut}
    )
    cube = image.copy(deep=True)
    model = resolve_primary_beam_model(cube_params)
    make_primary_beam_single_field(cube, model, float_dtype=dtype)
    assert cube.PRIMARY_BEAM.dtype == dtype
    radius = np.hypot(cube.l, cube.m)
    cutoff = np.deg2rad(58 / 60) if cut is None else cut
    for idx, frequency in enumerate(image.frequency.values):
        outside = radius >= cutoff / (frequency / 1e9)
        plane = cube.PRIMARY_BEAM.isel(time=0, frequency=idx, polarization=0)
        assert outside.any() and (~outside).any()
        assert (plane.values[outside.values] == 0).all()
        assert plane.isel(l=15, m=14).item() == pytest.approx(1.0)
    assert not np.array_equal(
        cube.PRIMARY_BEAM.isel(frequency=0), cube.PRIMARY_BEAM.isel(frequency=2)
    )

    for indices in ([2, 0], [1]):
        mvc = image.isel(frequency=indices).copy(deep=True)
        make_continuum_primary_beam_single_field(
            mvc,
            primary_beam_params=cube_params,
            float_dtype=dtype,
        )
        assert mvc.PRIMARY_BEAM.dtype == dtype
        np.testing.assert_array_equal(
            mvc.PRIMARY_BEAM, cube.PRIMARY_BEAM.isel(frequency=indices)
        )
        assert mvc.PRIMARY_BEAM.attrs["method"] == "beam_polynomial"
        assert "dish_diameters_m" not in mvc.PRIMARY_BEAM.attrs

    for index, frequency in enumerate(image.frequency.values):
        mfs = image.copy(deep=True)
        convert_primary_beam_to_reference_frequency(
            mfs,
            primary_beam_params=cube_params,
            reference_frequency=frequency,
            n_taylor_terms=1,
            float_dtype=dtype,
            make_primary_beam_taylor=False,
        )
        assert mfs.PRIMARY_BEAM_REFERENCE.dtype == dtype
        np.testing.assert_array_equal(
            mfs.PRIMARY_BEAM_REFERENCE, cube.PRIMARY_BEAM.isel(frequency=index)
        )
        assert mfs.PRIMARY_BEAM_REFERENCE.attrs["method"] == "beam_polynomial"


def test_explicit_vla_airy_models_match_casa_samples():
    """CASA reference images for the specified apertures at L band."""
    model = airy_disk_model("vla_nvss", func="casa_airy")
    axis = (np.arange(200) - 100) * np.deg2rad(10 / 3600)
    l_pixel, m_pixel, expected = CASA_VLA_MFS_SAMPLES.T
    power = symmetric_beam_image(
        {**model, "dish_diameter": 25.0, "blockage_diameter": 2.36},
        -axis,
        axis,
        [1.5e9],
        ipower=2,
    )[0]
    np.testing.assert_allclose(
        power[l_pixel.astype(int), m_pixel.astype(int)], expected, rtol=0, atol=2e-7
    )
    for l_rad, m_rad, frequency, expected in CASA_VLA_MVC_SAMPLES:
        power = symmetric_beam_image(model, [l_rad], [m_rad], [frequency], ipower=2)
        np.testing.assert_allclose(power.item(), expected, rtol=0, atol=2e-7)
