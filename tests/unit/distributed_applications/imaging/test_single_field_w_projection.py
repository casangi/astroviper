"""The w-projection gridder in the cube and the continuum applications.

A simulated point source lies 0.2 rad from the phase centre of a field at 100 MHz:
the w term turns the phase of its visibilities by up to half a turn. The clean with
``gridder="w_projection"`` ends at its threshold with this source alone and with the
apparent flux density that the Airy pattern of the antennas gives. The anti-alias
gridder, which has no w term, ends at 2e-3 to 8e-3 of the source, with components at
other pixels (measured).
"""

import dask
import numpy as np
import pytest
from scipy.constants import speed_of_light
from scipy.special import j1
from xradio.image import load_image
from xradio.measurement_set import open_processing_set

import astroviper.distributed_applications as distributed_applications
from astroviper.processing_functions import fft
from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)
from tests.unit.processing_functions.imaging.dft_test_sources import (
    source_of_image_values,
)

PHASE_CENTER = np.array([4.267, np.deg2rad(20.0)])
CELL = 0.2 / 28
IMAGE_SIZE = [64, 72]
FREQUENCIES = np.array([100e6, 101e6])
# The Stokes I and Q (Jy) of the pixel of the source, without the primary beam.
STOKES = np.array([1.0, 0.1])
PIXEL = (6, 24)
SOURCE_LM = np.array([(32 - PIXEL[0]) * CELL, (PIXEL[1] - 36) * CELL])
# The disk of the dish and of the blockage of airy_disk_model("alma"), metres.
DISKS = (10.7, 0.75)
CYCLE_CONTROL_PARAMS = {
    "max_iter": 20000,
    "max_cycles": 30,
    "threshold": 1e-7,
    "gain": 0.2,
    "psf_sidelobe_factor": 1.5,
    "max_iter_per_cycle": 1000,
    "min_psf_fraction": 0.05,
    "max_psf_fraction": 0.8,
}


def _power_beam(frequency):
    """The Airy pattern of an antenna at the source."""
    x = np.pi * np.sqrt(np.sum(SOURCE_LM**2)) * frequency / speed_of_light
    dish, blockage = (d**2 * 2 * j1(x * d) / (x * d) for d in DISKS)
    return ((dish - blockage) / (DISKS[0] ** 2 - DISKS[1] ** 2)) ** 2


@pytest.fixture(scope="module")
def processing_set(tmp_path_factory):
    antenna_xds = read_telescope_layout(
        "alma.cycle8.1", antenna_selection=list(range(10))
    )
    with dask.config.set(scheduler="synchronous"):
        store = distributed_applications.simulation.simulate_processing_set(
            ps_store=str(tmp_path_factory.mktemp("ps") / "source.ps.zarr"),
            antenna_xds=antenna_xds,
            time_params={
                "time_start": "2019-10-03T19:00:00.000",
                "time_delta": 1800.0,
                "n_samples": 8,
            },
            frequency_params={
                "freq_start": FREQUENCIES[0],
                "freq_delta": FREQUENCIES[1] - FREQUENCIES[0],
                "n_channels": 2,
                "channel_width": 1e4,
            },
            polarization=["XX", "YY"],
            sky_components=[
                source_of_image_values([*STOKES, 0, 0], PHASE_CENTER, SOURCE_LM)
            ],
            phase_center_ra_dec=PHASE_CENTER[None, :],
            beam_models=[airy_disk_model("alma")],
            beam_model_map=np.zeros(antenna_xds.sizes["antenna_name"], int),
            n_time_chunks=1,
            n_frequency_chunks=1,
            overwrite=True,
        )["ps_store"]
    ((_, ms_xdt),) = open_processing_set(store).items()
    w = ms_xdt.UVW.values[..., 2] * FREQUENCIES.max() / speed_of_light
    turns = np.nanmax(np.abs(w)) * (1 - np.sqrt(1 - np.sum(SOURCE_LM**2)))
    assert 0.5 < turns < 0.7
    return store


@pytest.fixture
def fft_libraries(monkeypatch):
    """The ``fft_backend`` of every FFT that runs during the test."""
    libraries = []
    for name in ("fft2", "ifft2", "rfft2", "irfft2", "fft", "ifft", "rfft", "irfft"):
        transform = getattr(fft, name)

        def recorded(*args, transform=transform, **kwargs):
            libraries.append(kwargs["fft_backend"])
            return transform(*args, **kwargs)

        monkeypatch.setattr(fft, name, recorded)
    return libraries


def _image(application, processing_set, image_store, image_params, **kwargs):
    """The images of a run with the FFTs of NumPy."""
    with dask.config.set(scheduler="synchronous"):
        application(
            ps_store=processing_set,
            image_store=str(image_store),
            image_params={
                "image_size": IMAGE_SIZE,
                "cell_size": np.array([-CELL, CELL]),
                "phase_direction": PHASE_CENTER,
                "frequency_coords": FREQUENCIES,
                "polarization_coords": ["I", "Q"],
                "time_coords": [0],
                "fft_padding": 1.2,
                **image_params,
            },
            imaging_weights_params={"weighting": "natural"},
            image_data_variables_keep=["sky_residual", "sky_model", "primary_beam"],
            processing_set_data_group_name="base",
            n_mapping_parallelism={"frequency": 1},
            gridder="w_projection",
            processing_function_threads=2,
            fft_backend="numpy",
            **kwargs,
        )
    return load_image(str(image_store))


def _check(image, truth, tolerance):
    """The residual is below 1e-6 of the source and the model holds the source alone:
    ``truth[plane, polarization]``, to ``tolerance`` of its largest value."""
    peak = np.abs(truth[:, 0]).max()
    assert np.abs(image["SKY_RESIDUAL"].values).max() <= 1e-6 * peak
    model = image["SKY_MODEL"].isel(time=0).transpose(..., "polarization", "l", "m")
    expected = np.zeros(model.shape)
    expected[:, :, PIXEL[0], PIXEL[1]] = truth
    assert np.abs(model.values - expected).max() <= tolerance * peak


def test_the_cube_finds_a_source_with_half_a_turn_of_w_phase(
    tmp_path, processing_set, fft_libraries
):
    """Measured: a residual of 4.5e-7 of the source, the threshold of the clean, and
    a model that is right to 4.3e-7."""
    image = _image(
        distributed_applications.imaging.image_cube_single_field,
        processing_set,
        tmp_path / "cube.img.zarr",
        {},
        cycle_control_params={**CYCLE_CONTROL_PARAMS, "primary_beam_limit": 0.01},
    )
    _check(image, _power_beam(FREQUENCIES)[:, None] * STOKES, 2e-6)
    # The gridder makes its FFTs in the library of the run.
    assert set(fft_libraries) == {"numpy"}


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_the_continuum_finds_a_source_with_half_a_turn_of_w_phase(
    tmp_path, processing_set, fft_libraries, continuum_mode
):
    """Two channels and two Taylor terms. The MFS model has the spectrum of the
    source times the beam; the MVC model is the source times the mean beam, without
    a spectrum. Measured: residuals of 1.2e-7 and 4.6e-7 of the source and models
    that are right to 8e-6 and 2.5e-5."""
    image = _image(
        distributed_applications.imaging.image_continuum_single_field,
        processing_set,
        tmp_path / "continuum.img.zarr",
        {"n_taylor_terms": 2, "reference_frequency": FREQUENCIES.mean()},
        cycle_control_params=CYCLE_CONTROL_PARAMS,
        continuum_mode=continuum_mode,
        deconvolver="mtmfs",
        primary_beam_limit=0.01,
    )
    beams = _power_beam(FREQUENCIES)
    spectrum = np.array([beams.mean(), 0.0])
    if continuum_mode == "mfs":
        offsets = FREQUENCIES / FREQUENCIES.mean() - 1
        spectrum[1] = np.diff(beams)[0] / np.diff(offsets)[0]
    _check(image, spectrum[:, None] * STOKES, 5e-5)
    assert set(fft_libraries) == {"numpy"}
