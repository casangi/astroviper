"""Cube and continuum imaging find the primary beam of the antennas of the data.

One channel of a 1 Jy source far from the pointing centre is simulated for the
antennas of three telescopes and imaged without a beam parameter: only the beam of
these antennas gives the flux back.
"""

import dask
import numpy as np
import pytest
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT
from xradio.image import load_image
from xradio.measurement_set import open_processing_set

import astroviper.distributed_applications as distributed_applications
from astroviper.processing_functions.antenna_beams.symmetric_beams import (
    symmetric_beam_image,
)
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)

PHASE_CENTER = np.array([5.2336866, 0.1])
FREQUENCY = 40e9

# layout, dish diameter (m) and blockage diameter (m) of the beam
TELESCOPES = {
    "alma": ("alma.cycle8.1", 10.7, 0.75),
    "aca": ("aca.cycle8", 6.25, 0.75),
    "vla": ("vla.d", 25.0, 2.36),
}
IMAGE_SIZE = 128
# offset of the source from the image centre (pixels)
SOURCE = (-30, 40)


def _beam_model(dish, blockage):
    return {
        "func": "airy",
        "dish_diameter": dish,
        "blockage_diameter": blockage,
        "max_rad_1GHz": None,
    }


def _cell_size(dish):
    """Cell (radians) of an image that is as wide as the main lobe of the beam."""
    return 1.1 * SPEED_OF_LIGHT / FREQUENCY / dish / IMAGE_SIZE


def _direction(l, m):  # noqa: E741
    """Right ascension and declination of direction cosines (SIN projection)."""
    declination_0 = PHASE_CENTER[1]
    n = np.sqrt(1 - l**2 - m**2)
    declination = np.arcsin(m * np.cos(declination_0) + n * np.sin(declination_0))
    hour_angle = np.arctan2(l, n * np.cos(declination_0) - m * np.sin(declination_0))
    return np.array([PHASE_CENTER[0] + hour_angle, declination])


@pytest.fixture(scope="module", params=TELESCOPES)
def telescope(request, tmp_path_factory):
    """A processing set of a telescope with the diameters of its beam."""
    layout, dish, blockage = TELESCOPES[request.param]
    store = str(tmp_path_factory.mktemp(request.param) / "input.ps.zarr")
    antenna_xds = read_telescope_layout(
        layout, antenna_selection=range(8), polarization_type=["X", "Y"]
    )
    cell = _cell_size(dish)
    source = _direction(-SOURCE[0] * cell, SOURCE[1] * cell)
    with dask.config.set(scheduler="synchronous"):
        distributed_applications.simulation.simulate_processing_set(
            ps_store=store,
            antenna_xds=antenna_xds,
            time_params={
                "time_start": "2019-10-03T23:00:00.000",
                "time_delta": 600.0,
                "n_samples": 2,
            },
            frequency_params={
                "freq_start": FREQUENCY,
                "freq_delta": 1e8,
                "n_channels": 1,
                "channel_width": 1e8,
            },
            polarization=["XX", "YY"],
            sky_components=[{"kind": "point", "flux": 1.0, "ra_dec": source}],
            phase_center_ra_dec=PHASE_CENTER[None, :],
            beam_models=[_beam_model(dish, blockage)],
            beam_model_map=np.zeros(antenna_xds.sizes["antenna_name"], int),
            n_time_chunks=1,
            n_frequency_chunks=1,
            overwrite=True,
        )
    return store, dish, blockage


def _make_image(imager, ps_store, image_store, dish, **primary_beam):
    cell = _cell_size(dish)
    arguments = {
        "ps_store": ps_store,
        "image_store": str(image_store),
        "image_params": {
            "image_size": [IMAGE_SIZE, IMAGE_SIZE],
            "cell_size": np.array([-cell, cell]),
            "phase_direction": PHASE_CENTER,
            "frequency_coords": [FREQUENCY],
            "polarization_coords": ["I", "Q"],
            "time_coords": [0],
            "fft_padding": 1.2,
        },
        "imaging_weights_params": {"weighting": "natural"},
        "cycle_control_params": {
            "max_iter": 0,
            "max_cycles": 1,
            "max_iter_per_cycle": 1,
            "threshold": 0.0,
            "gain": 0.1,
            "psf_sidelobe_factor": 1.0,
            "min_psf_fraction": 0.05,
            "max_psf_fraction": 0.8,
        },
        "processing_set_data_group_name": "base",
        "image_data_variables_keep": ["sky_residual", "primary_beam"],
        "n_mapping_parallelism": {"frequency": 1},
        "processing_function_threads": 1,
        "overwrite": True,
    }
    with dask.config.set(scheduler="synchronous"):
        if imager == "cube":
            distributed_applications.imaging.image_cube_single_field(
                **arguments, **primary_beam
            )
        else:
            arguments["image_params"].update(
                n_taylor_terms=1, reference_frequency=FREQUENCY, **primary_beam
            )
            distributed_applications.imaging.image_continuum_single_field(**arguments)


@pytest.mark.parametrize("imager", ["cube", "continuum"])
def test_the_default_beam_is_that_of_the_antennas(telescope, imager, tmp_path):
    ps_store, dish, blockage = telescope
    store = tmp_path / "image.img.zarr"
    _make_image(imager, ps_store, store, dish)
    image = load_image(str(store)).sel(polarization="I")
    beam = image.PRIMARY_BEAM.values.squeeze()
    expected = symmetric_beam_image(
        _beam_model(dish, blockage),
        image.l.values,
        image.m.values,
        [FREQUENCY],
        2,
        beam.dtype,
    )[0]
    # the imagers blank the beam below 0.2
    inside = expected > 0.201
    np.testing.assert_allclose(beam[inside], expected[inside], rtol=0, atol=1e-6)

    dirty = image.SKY_RESIDUAL.values.squeeze()
    pixel = tuple(IMAGE_SIZE // 2 + offset for offset in SOURCE)
    assert 0.3 < beam[pixel] < 0.7
    np.testing.assert_allclose(dirty[pixel] / beam[pixel], 1.0, rtol=0, atol=1e-5)


@pytest.mark.parametrize("imager", ["cube", "continuum"])
def test_antennas_without_a_beam_leave_no_image(
    telescope, imager, tmp_path, monkeypatch
):
    """The error names the antennas, and the diameters as parameters avoid it."""
    from astroviper.processing_functions.antenna_beams import beam_models

    monkeypatch.setattr(beam_models, "AIRY_DISK_DIAMETERS", {})
    ps_store, dish, blockage = telescope
    store = tmp_path / "image.img.zarr"
    with pytest.raises(ValueError, match="There are no Airy disk diameters"):
        _make_image(imager, ps_store, store, dish)
    assert not store.exists()
    beam = (
        {
            "primary_beam_params": {
                "effective_dish_diameter": dish,
                "blockage_diameter": blockage,
            }
        }
        if imager == "cube"
        else {
            "list_dish_diameters": [dish],
            "list_blockage_diameters": [blockage],
        }
    )
    _make_image(imager, ps_store, store, dish, **beam)
    assert "PRIMARY_BEAM" in xr.open_zarr(store)


def test_the_antennas_of_the_data_name_the_telescope(telescope):
    """The simulated data have the metadata that the lookup reads."""
    antenna_xds = open_processing_set(telescope[0]).xr_ps.get_combined_antenna_xds()
    assert "telescope_name" in antenna_xds.coords
    assert "ANTENNA_DISH_DIAMETER" in antenna_xds
