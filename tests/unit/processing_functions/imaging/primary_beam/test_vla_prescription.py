"""Legacy VLA beam selection and independent CASA image regression."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.antenna_beams.airy_disk import (
    casa_airy_beam_image_response,
)
from astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam import (
    continuum_primary_beam_image,
    resolve_continuum_primary_beam,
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


def antennas(telescope="VLA"):
    return xr.Dataset(
        {"ANTENNA_DISH_DIAMETER": ("antenna_name", [25.0])},
        coords={"telescope_name": ("antenna_name", [telescope])},
    )


@pytest.mark.parametrize("frequency", [0.074, 0.3, 1.5, 5, 8, 15, 22, 43])
def test_casa_vla_bands(frequency):
    params = {
        "reference_frequency": frequency * 1e9,
        "primary_beam_model": "casa_airy",
    }
    given = dict(params)
    resolved = resolve_continuum_primary_beam(params, antennas())
    assert resolved["list_dish_diameters"] == [25]
    assert resolved["list_blockage_diameters"] == [2.36]
    assert resolved["primary_beam_max_radius_1ghz"] == np.deg2rad(0.8564)
    assert params == given


@pytest.mark.parametrize("frequency", [0.1, 0.15, 0.4, 1, 2, 3, 7, 55, 90])
def test_casa_vla_band_gaps_select_nvss(frequency):
    params = {"reference_frequency": frequency * 1e9}
    resolved = resolve_continuum_primary_beam(
        {**params, "primary_beam_model": "casa_airy"}, antennas()
    )
    assert resolved["list_dish_diameters"] == [24.5]
    assert resolved["list_blockage_diameters"] == [0.0]
    # the exact Airy disk is that of the antenna at every frequency
    resolved = resolve_continuum_primary_beam(params, antennas())
    assert resolved["list_dish_diameters"] == [25.0]
    assert resolved["list_blockage_diameters"] == [2.36]


@pytest.mark.parametrize("telescope", ["VLA", "EVLA"])
def test_vla_and_evla_have_one_aperture(telescope):
    resolved = resolve_continuum_primary_beam(
        {"reference_frequency": 1.5e9}, antennas(telescope)
    )
    assert resolved["primary_beam_model"] == "airy"
    assert resolved["list_dish_diameters"] == [25.0]
    assert resolved["list_blockage_diameters"] == [2.36]


def test_casa_frequency_fallback_and_overrides():
    # without a reference frequency the band is that of the mean channel
    for frequencies, dish in (([1e9, 2e9], 25.0), ([2e9, 3e9], 24.5)):
        resolved = resolve_continuum_primary_beam(
            {"primary_beam_model": "casa_airy", "frequency_coords": frequencies},
            antennas(),
        )
        assert resolved["list_dish_diameters"] == [dish]
    params = {
        "primary_beam_model": "casa_airy",
        "reference_frequency": 1.5e9,
        "list_dish_diameters": [24.0],
        "list_blockage_diameters": [0.1],
        "primary_beam_max_radius_1ghz": 0.02,
    }
    resolved = resolve_continuum_primary_beam(params, antennas())
    assert resolved == params


def test_casa_vla_image():
    # Actual tclean output from the off-axis refim fixture, not our formula.
    axis = (np.arange(200) - 100) * np.deg2rad(10 / 3600)
    resolved = resolve_continuum_primary_beam(
        {"reference_frequency": 1.5e9, "primary_beam_model": "casa_airy"}, antennas()
    )
    actual = continuum_primary_beam_image(resolved, -axis, axis, [1.5e9])[0]
    pixels = CASA_VLA_MFS_SAMPLES[:, :2].astype(int)
    np.testing.assert_allclose(
        actual[pixels[:, 0], pixels[:, 1]],
        CASA_VLA_MFS_SAMPLES[:, 2],
        rtol=0,
        atol=2e-7,
    )


def test_casa_vla_mvc_unclipped_samples():
    """Compare directly with CASA values, including a response below its PB clip."""
    l, m, frequency, expected = CASA_VLA_MVC_SAMPLES.T
    actual = casa_airy_beam_image_response(
        l,
        m,
        frequency,
        24.5,
        0.0,
        np.deg2rad(0.8564),
        ipower=2,
    )
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-7)


def test_mvc_selects_reference_frequency_independent_of_channel_order():
    geometry = {
        "primary_beam_model": "casa_airy",
        "reference_frequency": 1.5e9,
        "frequency_coords": np.arange(20) * 5e7 + 1e9,
    }
    resolved = resolve_continuum_primary_beam(geometry, antennas())
    assert resolved["list_dish_diameters"] == [25]
    assert resolved["list_blockage_diameters"] == [2.36]

    reversed_geometry = {
        **geometry,
        "frequency_coords": geometry["frequency_coords"][::-1],
    }
    reversed_resolved = resolve_continuum_primary_beam(reversed_geometry, antennas())
    for key in (
        "primary_beam_model",
        "list_dish_diameters",
        "list_blockage_diameters",
        "primary_beam_max_radius_1ghz",
    ):
        assert reversed_resolved[key] == resolved[key]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_partitioned_mvc_reuses_resolved_vla_prescription(dtype):
    from astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam import (
        make_continuum_primary_beam_single_field,
    )

    axis = (np.arange(20) - 10) * np.deg2rad(10 / 3600)
    geometry = {
        "primary_beam_model": "casa_airy",
        "frequency_coords": [1e9, 1.5e9],
        "reference_frequency": 1.5e9,
    }
    resolved = resolve_continuum_primary_beam(geometry, antennas())
    assert resolved["list_dish_diameters"] == [25]
    # Every partition must retain the VLA L-band choice resolved from the
    # Taylor reference frequency, without re-selection from its own channels.
    image = xr.Dataset(
        coords={
            "time": [0],
            "frequency": [1.5e9],
            "polarization": ["I"],
            "l": -axis,
            "m": axis,
        },
        attrs={"data_groups": {"residual": {}}},
    )
    make_continuum_primary_beam_single_field(
        image,
        resolved,
        float_dtype=dtype,
    )
    full = continuum_primary_beam_image(
        resolved, -axis, axis, [1e9, 1.5e9], dtype=dtype
    )
    np.testing.assert_array_equal(image.PRIMARY_BEAM.values[0, 0, 0], full[1])
