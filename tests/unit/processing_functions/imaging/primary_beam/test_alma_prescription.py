"""ALMA prescription selection and independent CASA image reference tests."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.antenna_beams.airy_disk import (
    airy_disk_response,
    casa_airy_beam_image_response,
)
from astroviper.processing_functions.antenna_beams.symmetric_beams import (
    symmetric_beam_image,
)
from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
    convert_primary_beam_to_reference_frequency,
)
from astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam import (
    continuum_primary_beam_image,
    make_continuum_primary_beam_single_field,
    resolve_continuum_primary_beam,
)
from astroviper.processing_functions.imaging.primary_beam.make_primary_beam import (
    resolve_primary_beam_model,
)

# CASA 6.7.7.6 samples: l, m [rad], frequency [Hz], diameter [m], support [rad at 1 GHz], power.
CASA_ALMA_SAMPLES = np.array(
    [
        [
            1.2605155708847548e-05,
            1.2605155708847548e-05,
            40148937499.95,
            10.7,
            0.03113667385557884,
            0.9999157190322876,
        ],
        [
            0.0003592469377021551,
            -3.7815467126542643e-05,
            40148937499.95,
            10.7,
            0.03113667385557884,
            0.5006424188613892,
        ],
        [
            0.00032143147057561245,
            0.0004159701383919691,
            40148937499.95,
            10.7,
            0.03113667385557884,
            0.20062637329101562,
        ],
        [
            -4.217879025653196e-06,
            5.623838700870928e-06,
            95560388101.64,
            10.7,
            0.03113667385557884,
            0.9999343156814575,
        ],
        [
            -9.560525791480578e-05,
            -0.00011810061271828949,
            95560388101.64,
            10.7,
            0.03113667385557884,
            0.4998404383659363,
        ],
        [
            0.00022073566900918394,
            -1.1247677401741856e-05,
            95560388101.64,
            10.7,
            0.03113667385557884,
            0.20006176829338074,
        ],
        [
            5.817764173313849e-06,
            0.0,
            130451615958.6,
            6.25,
            0.06227334771115768,
            0.9999957084655762,
        ],
        [
            9.308422677302159e-05,
            0.00016871516102610163,
            130451615958.6,
            6.25,
            0.06227334771115768,
            0.500546932220459,
        ],
        [
            0.0002734349161457509,
            -5.2359877559824645e-05,
            130451615958.6,
            6.25,
            0.06227334771115768,
            0.20049455761909485,
        ],
        [
            5.817764173312977e-06,
            5.585053606380458e-06,
            131159397083.7,
            10.7,
            0.03113667385557884,
            0.9996080994606018,
        ],
        [
            9.936741208018565e-05,
            4.9101929622761524e-05,
            131159397083.7,
            10.7,
            0.03113667385557884,
            0.49887824058532715,
        ],
        [
            0.0001610357123173032,
            -1.1635528346625953e-06,
            131159397083.7,
            10.7,
            0.03113667385557884,
            0.20006176829338074,
        ],
        [
            -2.036217460660109e-06,
            5.429913228426958e-06,
            150521369319.3,
            10.7,
            0.03113667385557884,
            0.9998141527175903,
        ],
        [
            2.714956614213479e-06,
            9.638095980457852e-05,
            150521369319.3,
            10.7,
            0.03113667385557884,
            0.5001612305641174,
        ],
        [
            0.00013506909155712059,
            -3.800939259898871e-05,
            150521369319.3,
            10.7,
            0.03113667385557884,
            0.20006176829338074,
        ],
        [
            -0.0,
            5.623838700870229e-06,
            337437990700.3,
            6.25,
            0.06227334771115768,
            0.9998328685760498,
        ],
        [
            7.310990311131298e-05,
            1.4059596752175573e-05,
            337437990700.3,
            6.25,
            0.06227334771115768,
            0.501125693321228,
        ],
        [
            7.029798376087786e-05,
            8.154566116261833e-05,
            337437990700.3,
            6.25,
            0.06227334771115768,
            0.20022669434547424,
        ],
    ]
)


def antennas(telescope, diameter):
    return xr.Dataset(
        {"ANTENNA_DISH_DIAMETER": ("antenna_name", [diameter, diameter])},
        coords={
            "antenna_name": ["a", "b"],
            "telescope_name": ("antenna_name", [telescope, telescope]),
        },
    )


@pytest.mark.parametrize("model", [None, "airy", "casa_airy"])
@pytest.mark.parametrize(
    ("telescope", "diameter", "effective", "blockage", "support_degrees"),
    [
        ("ALMA", 12, 10.7, 0.75, 1.784),
        ("ALMA", 7, 6.25, 0.75, 3.568),
        ("ACA", 7, 6.25, 0.75, 3.568),
        ("VLA", 25, 25, 2.36, 0.8564),
        ("EVLA", 25, 25, 2.36, None),
        ("NGVLA", 18, 18, 0.0, None),
    ],
)
def test_the_aperture_depends_on_the_telescope_only(
    telescope, diameter, effective, blockage, support_degrees, model
):
    """The default is the exact Airy disk; CASA's has the same aperture and a cut."""
    source = antennas(telescope, diameter)
    original = source.copy(deep=True)
    params = {"reference_frequency": 1.5e9}
    if model is not None:
        params["primary_beam_model"] = model
    given = dict(params)
    actual = resolve_continuum_primary_beam(params, source)
    assert actual["primary_beam_model"] == (model or "airy")
    assert actual["list_dish_diameters"] == [effective]
    assert actual["list_blockage_diameters"] == [blockage]
    if model != "casa_airy":
        assert "primary_beam_max_radius_1ghz" not in actual
    elif support_degrees is not None:
        assert actual["primary_beam_max_radius_1ghz"] == np.deg2rad(support_degrees)
    assert params == given
    xr.testing.assert_identical(source, original)


@pytest.mark.parametrize("model", ["airy", "casa_airy"])
def test_explicit_parameters_take_precedence(model):
    params = {
        "primary_beam_model": model,
        "list_dish_diameters": [11.1],
        "list_blockage_diameters": [0.3],
        "primary_beam_max_radius_1ghz": 0.04,
    }
    assert resolve_continuum_primary_beam(params, antennas("ALMA", 12)) == params


@pytest.mark.parametrize(("telescope", "diameter"), [("alma", 12), ("aca", 7)])
def test_the_default_beam_is_the_default_beam_of_cube_imaging(telescope, diameter):
    """One field of ALMA has the same primary beam in a cube and in a continuum image."""
    axis = (np.arange(32) - 16) * 1e-5
    frequencies = np.array([90e9, 230e9])
    continuum = continuum_primary_beam_image(
        resolve_continuum_primary_beam({}, antennas(telescope, diameter)),
        -axis,
        axis,
        frequencies,
    )
    cube = symmetric_beam_image(
        resolve_primary_beam_model({"telescope": telescope}),
        -axis,
        axis,
        frequencies,
        2,
    )
    np.testing.assert_array_equal(continuum, cube)


def test_telescope_attribute_fallback():
    source = antennas("ACA", 7).drop_vars("telescope_name")
    source.attrs["overall_telescope_name"] = "ALMA"
    assert resolve_continuum_primary_beam({}, source)["list_dish_diameters"] == [6.25]


def test_mixed_apertures_require_explicit_selection():
    source = antennas("ALMA", 12)
    source.ANTENNA_DISH_DIAMETER.values[1] = 7
    with pytest.raises(ValueError, match="one kind of antenna"):
        resolve_continuum_primary_beam({}, source)
    params = {"list_dish_diameters": [10.7], "list_blockage_diameters": [0.75]}
    assert resolve_continuum_primary_beam(params, source) == {
        **params,
        "primary_beam_model": "airy",
    }


@pytest.mark.parametrize(
    ("params", "source", "error", "message"),
    [
        (
            {"primary_beam_model": "invalid"},
            antennas("ALMA", 12),
            ValueError,
            "primary_beam_model",
        ),
        ({}, xr.Dataset(), KeyError, "ANTENNA_DISH_DIAMETER"),
        ({}, antennas("ALMA", 10), ValueError, "10.0 m antennas of telescope 'ALMA'"),
        ({}, antennas("OTHER", 12), ValueError, "telescope 'OTHER'"),
        (
            {"list_blockage_diameters": [12.0]},
            antennas("ALMA", 12),
            ValueError,
            "0 <= blockage < dish",
        ),
    ],
)
def test_invalid_primary_beam_prescriptions_raise(params, source, error, message):
    """Reject invalid models and missing or unsupported apertures."""
    with pytest.raises(error, match=message):
        resolve_continuum_primary_beam(params, source)


def test_evaluation_refuses_an_unknown_model():
    params = resolve_continuum_primary_beam({}, antennas("ALMA", 12))
    with pytest.raises(ValueError, match="'airy' or 'casa_airy', not 'auto'"):
        continuum_primary_beam_image(
            {**params, "primary_beam_model": "auto"}, np.zeros(8), np.zeros(8), [100e9]
        )


@pytest.mark.parametrize("name", ["list_dish_diameters", "list_blockage_diameters"])
def test_evaluation_refuses_a_missing_diameter(name):
    params = resolve_continuum_primary_beam({}, antennas("ALMA", 12))
    del params[name]
    with pytest.raises(ValueError, match=name):
        continuum_primary_beam_image(params, np.zeros(8), np.zeros(8), [100e9])


def test_casa_reference_samples():
    """Independent CASA samples span six images and central/half-power/outer PB."""
    for l, m, frequency, diameter, max_radius, expected in CASA_ALMA_SAMPLES:
        actual = casa_airy_beam_image_response(
            l, m, frequency, diameter, 0.75, max_radius, ipower=2
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("diameter", [7, 12])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_channel_and_reference_paths_share_the_casa_prescription(diameter, dtype):
    axis = (np.arange(32) - 16) * 2.0 * np.pi / (180 * 3600)
    params = resolve_continuum_primary_beam(
        {"primary_beam_model": "casa_airy"}, antennas("ALMA", diameter)
    )
    image = xr.Dataset(
        coords={
            "time": [0],
            "frequency": [90e9, 100e9],
            "polarization": ["I", "Q"],
            "l": -axis,
            "m": axis,
        },
        attrs={"data_groups": {"residual": {}}},
    )
    make_continuum_primary_beam_single_field(
        image,
        params,
        float_dtype=dtype,
    )
    expected = image.PRIMARY_BEAM.isel(frequency=1).values.copy()
    convert_primary_beam_to_reference_frequency(
        image,
        image_params=params,
        reference_frequency=100e9,
        n_taylor_terms=1,
        float_dtype=dtype,
        make_primary_beam_taylor=False,
    )
    np.testing.assert_array_equal(image.PRIMARY_BEAM_REFERENCE.values, expected)
    assert image.PRIMARY_BEAM_REFERENCE.dtype == np.dtype(dtype)


def test_channel_beam_of_the_first_dish_in_every_time_and_polarization():
    """The first dish gives the beam; time and polarization share its memory."""
    axis = (np.arange(8) - 4) * 1e-5
    image = xr.Dataset(
        coords={
            "time": [0, 1],
            "frequency": [90e9, 100e9],
            "polarization": ["I", "Q"],
            "l": -axis,
            "m": axis,
        },
        attrs={"data_groups": {"residual": {}}},
    )
    make_continuum_primary_beam_single_field(
        image,
        {"list_dish_diameters": [12.0, 7.0], "list_blockage_diameters": [0.75, 0.5]},
    )

    assert image.PRIMARY_BEAM.shape == (2, 2, 2, 8, 8)
    expected = airy_disk_response(
        -axis[:, None], axis, np.array([90e9, 100e9])[:, None, None], 12.0, 0.75, 2
    )
    for time in range(2):
        for polarization in range(2):
            np.testing.assert_allclose(
                image.PRIMARY_BEAM.values[time, :, polarization],
                expected,
                rtol=0,
                atol=1e-9,
            )
    assert np.shares_memory(
        image.PRIMARY_BEAM.values[0, :, 0], image.PRIMARY_BEAM.values[1, :, 1]
    )
    assert image.PRIMARY_BEAM.attrs["dish_diameters_m"] == [12.0]
    assert image.PRIMARY_BEAM.attrs["blockage_diameters_m"] == [0.75]


@pytest.mark.parametrize("ipower", [1, 2])
def test_airy_beam_is_the_cube_beam(ipower):
    """Both imaging modes give one textbook Airy beam, whatever the channels of a call."""
    axis = (np.arange(32) - 16) * 1e-4
    params = resolve_continuum_primary_beam({}, antennas("EVLA", 25))
    params["primary_beam_ipower"] = ipower
    assert params["primary_beam_model"] == "airy"
    frequencies = np.array([1e9, 2e9])
    continuum = continuum_primary_beam_image(params, -axis, axis, frequencies)
    cube = symmetric_beam_image(
        {
            "func": "airy",
            "dish_diameter": 25.0,
            "blockage_diameter": 2.36,
            "max_rad_1GHz": None,
        },
        -axis,
        axis,
        frequencies,
        ipower,
    )
    np.testing.assert_array_equal(continuum, cube)
    np.testing.assert_array_equal(
        continuum_primary_beam_image(params, -axis, axis, frequencies[:1]),
        continuum[:1],
    )


def test_casa_lookup_support_and_voltage_power():
    l = np.array([0.0, 1e-5, 1.0])
    voltage = casa_airy_beam_image_response(
        l, 0.0, 100e9, 10.7, 0.75, np.deg2rad(1.784), ipower=1
    )
    power = casa_airy_beam_image_response(
        l, 0.0, 100e9, 10.7, 0.75, np.deg2rad(1.784), ipower=2
    )
    assert voltage[0] == power[0] == 1
    assert voltage[-1] == power[-1] == 0
    np.testing.assert_array_equal(power, voltage**2)
