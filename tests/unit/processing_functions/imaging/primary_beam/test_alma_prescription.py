"""Continuum ALMA/ACA beam selection and its agreement with the cube imager."""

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
    complete_primary_beam_params,
    make_primary_beam_single_field,
    resolve_primary_beam_model,
)
from tests.unit.processing_functions.imaging.primary_beam.test_make_primary_beam import (
    _processing_set,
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


@pytest.mark.parametrize("telescope,diameter", [("alma", 12.0), ("aca", 7.0)])
@pytest.mark.parametrize("prescription", ["antenna", "telescope", "casa_airy"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_airy_mfs_and_mvc_share_the_cube_beam(telescope, diameter, prescription, dtype):
    """Check the same power beam on the cube, channel, and reference-frequency grids."""
    if prescription == "antenna":
        beam_params = complete_primary_beam_params(
            None, _processing_set(telescope.upper(), diameter)
        )
    elif prescription == "telescope":
        beam_params = {"telescope": telescope}
    else:
        beam_params = {"beam_model": airy_disk_model(telescope, func="casa_airy")}
    image = xr.Dataset(
        coords={
            "time": [0],
            "frequency": [90e9, 100e9],
            "polarization": ["I", "Q"],
            "l": (np.arange(31) - 15) * -1e-5,
            "m": (np.arange(32) - 16) * 2e-5,
        },
        attrs={"data_groups": {"residual": {}}},
    )
    cube = image.copy(deep=True)
    make_primary_beam_single_field(
        cube, resolve_primary_beam_model(beam_params), float_dtype=dtype
    )
    mvc = image.reindex(time=[0, 1])
    make_continuum_primary_beam_single_field(
        mvc,
        primary_beam_params=beam_params,
        float_dtype=dtype,
    )
    convert_primary_beam_to_reference_frequency(
        image,
        primary_beam_params=beam_params,
        reference_frequency=100e9,
        n_taylor_terms=1,
        float_dtype=dtype,
        make_primary_beam_taylor=False,
    )
    assert cube.PRIMARY_BEAM.dtype == mvc.PRIMARY_BEAM.dtype == dtype
    for channel_image in (cube, mvc):
        assert (
            channel_image.attrs["data_groups"]["residual"]["primary_beam"]
            == "PRIMARY_BEAM"
        )
    assert (
        image.attrs["data_groups"]["residual"]["primary_beam_reference"]
        == "PRIMARY_BEAM_REFERENCE"
    )
    assert np.shares_memory(
        mvc.PRIMARY_BEAM.values[0, :, 0], mvc.PRIMARY_BEAM.values[1, :, 1]
    )
    for time in range(2):
        np.testing.assert_array_equal(
            mvc.PRIMARY_BEAM.isel(time=time), cube.PRIMARY_BEAM.isel(time=0)
        )
    np.testing.assert_array_equal(
        image.PRIMARY_BEAM_REFERENCE, cube.PRIMARY_BEAM.isel(frequency=1)
    )
    assert image.PRIMARY_BEAM_REFERENCE.dtype == np.dtype(dtype)


def test_airy_at_phase_center_on_one_pixel():
    """A beam sampled only on axis needs no radial interpolation table."""
    plane = symmetric_beam_image(
        airy_disk_model("alma"), [0.0], [0.0], [100e9], ipower=2
    )
    np.testing.assert_array_equal(plane, [[[1.0]]])


def test_explicit_casa_airy_power_matches_casa_samples():
    for l_rad, m_rad, frequency, diameter, max_radius, expected in CASA_ALMA_SAMPLES:
        model = airy_disk_model("alma" if diameter == 10.7 else "aca", func="casa_airy")
        assert model["max_rad_1GHz"] == pytest.approx(max_radius)
        power = symmetric_beam_image(model, [l_rad], [m_rad], [frequency], ipower=2)
        np.testing.assert_allclose(power.item(), expected, rtol=1e-6, atol=1e-7)
