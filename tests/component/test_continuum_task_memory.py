"""A continuum map task stays within the memory that the application plans for it.

The application chooses the number of map tasks from an estimate of the memory
of one task. A task that needs more can exceed the memory of a worker.
"""

import tracemalloc
from importlib import import_module

import dask
import numpy as np
import pytest

from astroviper.distributed_applications.imaging import image_continuum_single_field
from astroviper.distributed_applications.simulation import simulate_processing_set
from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)

PHASE_CENTER = np.array([4.267, np.deg2rad(-23.0)])
FREQUENCIES = np.linspace(95e9, 105e9, 10)
IMAGE_SIZE = [512, 480]


@pytest.fixture(scope="module")
def ps_store(tmp_path_factory):
    store = str(tmp_path_factory.mktemp("continuum_task_memory") / "point.ps.zarr")
    antennas = read_telescope_layout("alma.cycle8.1", antenna_selection=list(range(8)))
    flux = np.tile([1.0, 0.0, 0.0, 1.0], (len(FREQUENCIES), 1))
    with dask.config.set(scheduler="synchronous"):
        simulate_processing_set(
            ps_store=store,
            antenna_xds=antennas,
            time_params={
                "time_start": "2019-10-03T19:00:00.000",
                "time_delta": 600.0,
                "n_samples": 3,
            },
            frequency_params={
                "freq_start": FREQUENCIES[0],
                "freq_delta": FREQUENCIES[1] - FREQUENCIES[0],
                "n_channels": len(FREQUENCIES),
                "channel_width": 2e6,
            },
            polarization=["XX", "YY"],
            sky_components=[{"kind": "point", "flux": flux, "ra_dec": PHASE_CENTER}],
            phase_center_ra_dec=PHASE_CENTER[None, :],
            beam_models=[airy_disk_model("alma")],
            beam_model_map=np.zeros(antennas.sizes["antenna_name"], int),
            n_time_chunks=1,
            n_frequency_chunks=1,
            overwrite=True,
        )
    return store


@pytest.mark.parametrize(
    ("gridder", "single_precision_image"),
    [("anti_alias", True), ("anti_alias", False), ("w_projection", True)],
)
@pytest.mark.parametrize("continuum_mode", ["mvc", "mfs"])
def test_a_map_task_stays_within_its_estimate(
    tmp_path, monkeypatch, ps_store, continuum_mode, gridder, single_precision_image
):
    estimate = []
    peaks = []

    def one_task(memory_per_frequency, sizes, thread_info, constant_memory, **kwargs):
        estimate.append(memory_per_frequency * sizes["frequency"] + constant_memory)
        return {"frequency": 1}

    monkeypatch.setattr(
        "astroviper.utils.data_partitioning.calculate_data_chunking", one_task
    )
    processing = import_module("astroviper.processing_functions.imaging")
    residual_update = processing.residual_update_continuum_single_field

    def measured(*args, **kwargs):
        tracemalloc.reset_peak()
        result = residual_update(*args, **kwargs)
        peaks.append(tracemalloc.get_traced_memory()[1] / 1024**3)
        return result

    monkeypatch.setattr(processing, "residual_update_continuum_single_field", measured)
    tracemalloc.start()
    try:
        with dask.config.set(scheduler="synchronous"):
            image_continuum_single_field(
                ps_store=ps_store,
                image_store=str(tmp_path / "image.img.zarr"),
                image_params={
                    "image_size": IMAGE_SIZE,
                    "cell_size": np.array([-0.4, 0.4]) * np.pi / 648000,
                    "phase_direction": PHASE_CENTER,
                    "frequency_coords": FREQUENCIES,
                    "polarization_coords": ["I", "Q"],
                    "time_coords": [0],
                    "fft_padding": 1.2,
                    "n_taylor_terms": 2,
                    "reference_frequency": 100e9,
                },
                imaging_weights_params={"weighting": "briggs", "robust": 0.5},
                cycle_control_params={
                    "max_iter": 20,
                    "max_cycles": 2,
                    "threshold": 0.0,
                    "gain": 0.1,
                    "psf_sidelobe_factor": 1.0,
                    "max_iter_per_cycle": 10,
                    "min_psf_fraction": 0.05,
                    "max_psf_fraction": 0.8,
                },
                gridder=gridder,
                deconvolver="mtmfs",
                continuum_mode=continuum_mode,
                single_precision_image=single_precision_image,
                processing_set_data_group_name="base",
                overwrite=True,
            )
    finally:
        tracemalloc.stop()

    # the first residual update and the one after each of the two model updates
    assert len(peaks) == 3
    assert 0 < max(peaks) < estimate[0]
