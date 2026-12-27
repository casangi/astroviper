"""Known-truth continuum checks adapted from the external validation harness.

The harness's ``phase_center`` case is a point source with spectral index -1;
its ``off_axis`` case is a one-Jy, flat-spectrum point source away from the
pointing centre.  These compact generated equivalents exercise the same
scientific oracles without adding a stored Measurement Set or a CASA runtime
to the repository test suite.
"""

from __future__ import annotations

import dask
import numpy as np
import pytest
import xarray as xr

import astroviper.distributed_applications as distributed_applications
from astroviper.distributed_applications.imaging import (
    image_continuum_single_field,
    image_cube_single_field,
)
from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    celestial_coord_to_sin_pixel,
)
from astroviper.processing_functions.image_analysis import spectral_products
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)

ARCSEC = np.pi / (180.0 * 3600.0)
PHASE_CENTER = np.array([4.267, np.deg2rad(-23.0)])
FREQUENCIES = np.linspace(80.0e9, 120.0e9, 5)
REFERENCE_FREQUENCY = 100.0e9
IMAGE_SIZE = [64, 64]
CELL_SIZE = np.array([-2.0, 2.0]) * ARCSEC
SOURCE_OFFSET_ARCSEC = 36.0


@pytest.fixture(scope="module")
def known_truth_processing_sets(tmp_path_factory):
    """Generate the harness phase-centre and off-axis point-source cases."""
    work_dir = tmp_path_factory.mktemp("continuum_known_truth")
    off_axis = PHASE_CENTER + np.array(
        [SOURCE_OFFSET_ARCSEC * ARCSEC / np.cos(PHASE_CENTER[1]), 0.0]
    )
    cases = {
        "phase_center": {
            "position": PHASE_CENTER,
            "spectral_index": -1.0,
            "n_antennas": 6,
        },
        "off_axis": {"position": off_axis, "spectral_index": 0.0, "n_antennas": 6},
        # The PSF of one channel of 6 antennas has sidelobes of 0.8, which CLEAN
        # cannot tell from the source; those of 12 antennas are below 0.4.
        "off_axis_to_clean": {
            "position": off_axis,
            "spectral_index": 0.0,
            "n_antennas": 12,
        },
    }
    for name, case in cases.items():
        antenna_xds = read_telescope_layout(
            "alma.cycle8.1", antenna_selection=list(range(case["n_antennas"]))
        )
        spectrum = (FREQUENCIES / REFERENCE_FREQUENCY) ** case["spectral_index"]
        correlation_flux = np.stack(
            [spectrum, np.zeros_like(spectrum), np.zeros_like(spectrum), spectrum],
            axis=1,
        )
        case["store"] = str(work_dir / f"{name}.ps.zarr")
        with dask.config.set(scheduler="synchronous"):
            distributed_applications.simulation.simulate_processing_set(
                ps_store=case["store"],
                antenna_xds=antenna_xds,
                time_params={
                    "time_start": "2019-10-03T19:00:00.000",
                    "time_delta": 600.0,
                    "n_samples": 4,
                },
                frequency_params={
                    "freq_start": FREQUENCIES[0],
                    "freq_delta": FREQUENCIES[1] - FREQUENCIES[0],
                    "n_channels": len(FREQUENCIES),
                    "channel_width": 2.0e6,
                },
                polarization=["XX", "YY"],
                sky_components=[
                    {
                        "kind": "point",
                        "flux": correlation_flux,
                        "ra_dec": case["position"],
                    }
                ],
                phase_center_ra_dec=PHASE_CENTER[None, :],
                beam_models=[airy_disk_model("alma")],
                beam_model_map=np.zeros(antenna_xds.sizes["antenna_name"], int),
                n_time_chunks=1,
                n_frequency_chunks=1,
                overwrite=True,
            )
    return cases


@pytest.fixture(scope="module")
def sparse_wideband_off_axis_processing_set(tmp_path_factory):
    """Five-channel, sparse-uv off-axis case for the MVC runaway safeguard."""
    work_dir = tmp_path_factory.mktemp("continuum_mvc_runaway")
    store = str(work_dir / "sparse_wideband_off_axis.ps.zarr")
    frequencies = np.linspace(70.0e9, 130.0e9, 5)
    antenna_xds = read_telescope_layout(
        "alma.cycle8.1", antenna_selection=list(range(12))
    )
    source_offset_arcsec = 50.0
    source = PHASE_CENTER + np.array(
        [source_offset_arcsec * ARCSEC / np.cos(PHASE_CENTER[1]), 0.0]
    )
    correlation_flux = np.ones((len(frequencies), 4))
    correlation_flux[:, 1:3] = 0.0
    with dask.config.set(scheduler="synchronous"):
        distributed_applications.simulation.simulate_processing_set(
            ps_store=store,
            antenna_xds=antenna_xds,
            time_params={
                "time_start": "2019-10-03T19:00:00.000",
                "time_delta": 600.0,
                "n_samples": 4,
            },
            frequency_params={
                "freq_start": frequencies[0],
                "freq_delta": frequencies[1] - frequencies[0],
                "n_channels": len(frequencies),
                "channel_width": 2.0e6,
            },
            polarization=["XX", "YY"],
            sky_components=[
                {"kind": "point", "flux": correlation_flux, "ra_dec": source}
            ],
            phase_center_ra_dec=PHASE_CENTER[None, :],
            beam_models=[airy_disk_model("alma")],
            beam_model_map=np.zeros(antenna_xds.sizes["antenna_name"], int),
            n_time_chunks=1,
            n_frequency_chunks=1,
            overwrite=True,
        )
    return {"store": store, "frequencies": frequencies}


def _dirty_continuum_image(
    tmp_path,
    case,
    continuum_mode,
    mvc_model_update_approximation=None,
):
    """Run the harness case through the public two-term continuum application."""
    with dask.config.set(scheduler="synchronous"):
        result = image_continuum_single_field(
            ps_store=case["store"],
            image_store=str(tmp_path / f"{continuum_mode}.img.zarr"),
            image_params={
                "image_size": IMAGE_SIZE,
                "cell_size": CELL_SIZE,
                "phase_direction": PHASE_CENTER,
                "frequency_coords": FREQUENCIES,
                "polarization_coords": ["I", "Q"],
                "time_coords": [0],
                "fft_padding": 1.2,
                "n_taylor_terms": 2,
                "reference_frequency": REFERENCE_FREQUENCY,
            },
            imaging_weights_params={
                "weighting": "natural",
                "weighting_scope": "local",
            },
            cycle_control_params={
                "primary_beam_limit": 0.1,
                "max_iter": 0,
                "max_cycles": 0,
                "threshold": 0.0,
                "gain": 0.1,
                "psf_sidelobe_factor": 1.0,
                "max_iter_per_cycle": 1,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
            },
            deconvolver="mtmfs",
            continuum_mode=continuum_mode,
            **(
                {}
                if mvc_model_update_approximation is None
                else {
                    "mvc_model_update_approximation": mvc_model_update_approximation,
                }
            ),
            processing_set_data_group_name="base",
            image_data_variables_keep=[
                "sky_residual",
                "point_spread_function",
                "primary_beam",
            ],
            n_mapping_parallelism={"frequency": 1},
            overwrite=True,
        )
    return result["image"]


def _source_taylor_coefficients(image, position):
    """Read the flat-sky coefficients and beam at the injected source position."""
    # PB correction can amplify sidelobes, so the highest pixel need not be
    # the source. Public MT-MFS residuals are already in coefficient space.
    l_pixel, m_pixel = np.rint(
        celestial_coord_to_sin_pixel(PHASE_CENTER, IMAGE_SIZE, CELL_SIZE, position)
    ).astype(int)
    pixel = {"time": 0, "polarization": 0, "l": l_pixel, "m": m_pixel}
    coefficients = image.SKY_RESIDUAL.isel(pixel).transpose("frequency_polynomial")
    primary_beam = image.PRIMARY_BEAM.isel({**pixel, "frequency_polynomial": 0})
    return coefficients.values, primary_beam.values.item()


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_phase_center_spectral_index_matches_known_truth(
    tmp_path, known_truth_processing_sets, continuum_mode
):
    """MFS and MVC recover the harness source's flux and spectral index."""
    case = known_truth_processing_sets["phase_center"]
    image = _dirty_continuum_image(tmp_path, case, continuum_mode)
    coefficients, primary_beam = _source_taylor_coefficients(image, case["position"])
    spectral_index = coefficients[1] / coefficients[0]

    assert primary_beam == pytest.approx(1.0)
    assert coefficients[0] == pytest.approx(1.0, rel=0.03)
    assert spectral_index == pytest.approx(case["spectral_index"], abs=0.06)


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_off_axis_primary_beam_corrected_flux_matches_known_truth(
    tmp_path, known_truth_processing_sets, continuum_mode
):
    """The harness's single-field off-axis source recovers one Jy after PB correction."""
    case = known_truth_processing_sets["off_axis"]
    image = _dirty_continuum_image(tmp_path, case, continuum_mode)
    coefficients, primary_beam = _source_taylor_coefficients(image, case["position"])

    assert 0.1 < primary_beam < 0.95
    assert coefficients[0] == pytest.approx(1.0, rel=0.05)


def test_off_axis_mvc_default_local_beam_moments_recovers_known_spectral_index(
    tmp_path, known_truth_processing_sets
):
    """The default MVC local-beam operator recovers the off-axis flat spectrum."""
    case = known_truth_processing_sets["off_axis"]
    image = _dirty_continuum_image(tmp_path, case, "mvc")
    coefficients, primary_beam = _source_taylor_coefficients(image, case["position"])

    assert 0.1 < primary_beam < 0.95
    assert coefficients[0] == pytest.approx(1.0, rel=0.05)
    assert coefficients[1] / coefficients[0] == pytest.approx(
        case["spectral_index"], abs=0.03
    )


CLEAN_CONTROLS = {
    "max_iter": 2000,
    "max_cycles": 10,
    "threshold": 1e-3,
    "gain": 0.1,
    "psf_sidelobe_factor": 1.0,
    "max_iter_per_cycle": 400,
    "min_psf_fraction": 0.05,
    "max_psf_fraction": 0.8,
}


def _assert_corrected_source(corrected, apparent, primary_beam):
    """The corrected source has 1 Jy, which a division after the restore moves."""
    peak = np.unravel_index(np.nanargmax(corrected), corrected.shape)
    assert 0.2 < primary_beam[peak] < 0.6
    assert corrected[peak] == pytest.approx(1.0, abs=0.01)
    inside = np.isfinite(corrected)
    divided = apparent[inside] / primary_beam[inside]
    assert np.abs(divided - corrected[inside]).max() > 0.03
    return peak


@pytest.mark.parametrize("options", [{}, {"continuum_mode": "mfs"}])
def test_restored_off_axis_continuum_source_has_its_flux_and_spectral_index(
    tmp_path, known_truth_processing_sets, options
):
    """Clean, divide by the primary beam and restore: with the default mode,
    weights and beam, and with MFS."""
    with dask.config.set(scheduler="synchronous"):
        image = image_continuum_single_field(
            ps_store=known_truth_processing_sets["off_axis_to_clean"]["store"],
            image_store=str(tmp_path / "restored.img.zarr"),
            image_params={
                "image_size": IMAGE_SIZE,
                "cell_size": CELL_SIZE,
                "phase_direction": PHASE_CENTER,
                "frequency_coords": FREQUENCIES,
                "polarization_coords": ["I", "Q"],
                "time_coords": [0],
                "fft_padding": 1.2,
                "n_taylor_terms": 2,
                "reference_frequency": REFERENCE_FREQUENCY,
            },
            imaging_weights_params={"weighting": "briggs", "robust": 0.5},
            cycle_control_params=CLEAN_CONTROLS,
            deconvolver="mtmfs",
            restore=True,
            restoration_output="both",
            processing_set_data_group_name="base",
            n_mapping_parallelism={"frequency": 1},
            overwrite=True,
            **options,
        )["image"]
    alpha = spectral_products(
        image,
        image_data_group_in_name="primary_beam_corrected_restored",
        products=("ALPHA",),
    ).ALPHA.isel(time=0, frequency=0, polarization=0)
    image = image.isel(time=0, polarization=0)
    peak = _assert_corrected_source(
        image.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.isel(frequency_polynomial=0).values,
        image.SKY_RESTORED.isel(frequency_polynomial=0).values,
        image.PRIMARY_BEAM.isel(frequency_polynomial=0).values,
    )
    assert alpha.values[peak] == pytest.approx(0.0, abs=0.03)


def test_restored_off_axis_cube_source_has_its_flux(
    tmp_path, known_truth_processing_sets
):
    store = str(tmp_path / "restored_cube.img.zarr")
    with dask.config.set(scheduler="synchronous"):
        image_cube_single_field(
            ps_store=known_truth_processing_sets["off_axis_to_clean"]["store"],
            image_store=store,
            image_params={
                "image_size": IMAGE_SIZE,
                "cell_size": CELL_SIZE,
                "phase_direction": PHASE_CENTER,
                "frequency_coords": FREQUENCIES,
                "polarization_coords": ["I", "Q"],
                "time_coords": [0],
                "fft_padding": 1.2,
            },
            imaging_weights_params={"weighting": "briggs", "robust": 0.5},
            cycle_control_params=CLEAN_CONTROLS,
            restore=True,
            restoration_output="both",
            processing_set_data_group_name="base",
            overwrite=True,
        )
    image = xr.open_zarr(store).isel(time=0, polarization=0)
    for channel in range(len(FREQUENCIES)):
        _assert_corrected_source(
            image.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.values[channel],
            image.SKY_RESTORED.values[channel],
            image.PRIMARY_BEAM.values[channel],
        )


def test_channel_psf_runaway_stops_on_refreshed_taylor_zero_residual(
    tmp_path, sparse_wideband_off_axis_processing_set
):
    """The public MVC application stops a sparse, wideband off-axis runaway.

    This exercises the review case's controlling dimensions: five channels
    spanning +/-30 percent, twelve antennas with only four time samples, three
    Taylor terms, and a source near the primary-beam edge. Stop code 5 must
    come from consecutive exact Taylor-zero residuals, before the model can
    grow without bound.
    """
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_DIVERGENCE,
    )

    case = sparse_wideband_off_axis_processing_set
    with dask.config.set(scheduler="synchronous"):
        result = image_continuum_single_field(
            ps_store=case["store"],
            image_store=str(tmp_path / "channel_psf_runaway.img.zarr"),
            image_params={
                "image_size": IMAGE_SIZE,
                "cell_size": CELL_SIZE,
                "phase_direction": PHASE_CENTER,
                "frequency_coords": case["frequencies"],
                "polarization_coords": ["I", "Q"],
                "time_coords": [0],
                "fft_padding": 1.2,
                "n_taylor_terms": 3,
                "reference_frequency": REFERENCE_FREQUENCY,
            },
            imaging_weights_params={"weighting": "natural", "weighting_scope": "local"},
            cycle_control_params={
                "primary_beam_limit": 0.01,
                "max_iter": 3000,
                "max_cycles": 12,
                "threshold": 0.0,
                "gain": 1.0,
                "psf_sidelobe_factor": 1.0,
                "max_iter_per_cycle": 100,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
            },
            continuum_mode="mvc",
            deconvolver="mtmfs",
            mvc_model_update_approximation="channel_psf",
            processing_set_data_group_name="base",
            image_data_variables_keep=["sky_residual", "point_spread_function"],
            n_mapping_parallelism={"frequency": 1},
            overwrite=True,
        )

    assert result["stopcode"].imaging == IMAGING_DIVERGENCE
    assert result["cycle_control_state"]["refreshed_residual_divergence_stopped"].any()
