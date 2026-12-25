"""The model updates of a run with Coral stay within the estimate of their memory.

Coral (``asp`` with an automatic mask) cleans the four polarizations of a channel at the
same time. Their work arrays are the largest of a run, so a caller that plans the memory
of a run needs a true upper limit for them.
"""

from importlib import import_module
from pathlib import Path

import dask
import numpy as np
import pytest

from astroviper.distributed_applications.imaging import image_cube_single_field
from astroviper.distributed_applications.simulation import simulate_processing_set
from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_bytes import (
    deconvolver_bytes,
)
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)

PHASE_CENTER = np.array([4.267, np.deg2rad(-23.0)])
FREQUENCY = 100e9
IMAGE_SIZE = [800, 864]
THREADS = 4


@pytest.fixture(scope="module")
def ps_store(tmp_path_factory):
    """One channel of a source with I, Q, U and V in four correlations."""
    store = str(tmp_path_factory.mktemp("model_update_memory") / "point.ps.zarr")
    antennas = read_telescope_layout("alma.cycle8.1", antenna_selection=list(range(30)))
    flux = np.array([[1.3, 0.2 + 0.1j, 0.2 - 0.1j, 0.7]])  # XX, XY, YX, YY
    with dask.config.set(scheduler="synchronous"):
        simulate_processing_set(
            ps_store=store,
            antenna_xds=antennas,
            time_params={
                "time_start": "2019-10-03T19:00:00.000",
                "time_delta": 600.0,
                "n_samples": 8,
            },
            frequency_params={
                "freq_start": FREQUENCY,
                "freq_delta": 1e9,
                "n_channels": 1,
                "channel_width": 2e6,
            },
            polarization=["XX", "XY", "YX", "YY"],
            sky_components=[{"kind": "point", "flux": flux, "ra_dec": PHASE_CENTER}],
            phase_center_ra_dec=PHASE_CENTER[None, :],
            beam_models=[airy_disk_model("alma")],
            beam_model_map=np.zeros(antennas.sizes["antenna_name"], int),
            overwrite=True,
        )
    return store


@pytest.mark.skipif(
    not Path("/proc/self/clear_refs").exists(), reason="needs the peak of Linux's /proc"
)
def test_the_model_updates_of_coral_stay_within_their_estimate(
    tmp_path, monkeypatch, ps_store
):
    def status(key):
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(key):
                return 1024 * int(line.split()[1])

    module = import_module(
        "astroviper.processing_functions.imaging.model_update.model_update"
    )
    model_update = module.model_update_cube_single_field
    updates = []

    def measured(img_xds, deconvolver, deconvolve_params, **options):
        before = status("VmRSS")
        Path("/proc/self/clear_refs").write_text("5")  # the peak starts here
        result = model_update(img_xds, deconvolver, deconvolve_params, **options)
        peak = status("VmHWM") - before
        residual = img_xds[img_xds.attrs["data_groups"]["residual"]["sky"]]
        rows, columns = np.nonzero(img_xds.MASK.values.any(axis=(0, 1, 2)))
        estimate = deconvolver_bytes(
            deconvolver,
            residual.shape,
            residual.dtype,
            deconvolve_params,
            mask_box=(np.ptp(rows) + 1, np.ptp(columns) + 1),
            processing_function_threads=options["processing_function_threads"],
            n_planes_at_once=options.get("n_planes_at_once"),
            kernels=options.get("kernels"),
        )
        updates.append((residual.shape, peak, estimate))
        return result

    monkeypatch.setattr(module, "model_update_cube_single_field", measured)
    with dask.config.set(scheduler="synchronous"):
        image_cube_single_field(
            ps_store=ps_store,
            image_store=str(tmp_path / "image.img.zarr"),
            image_params={
                "image_size": IMAGE_SIZE,
                "cell_size": np.array([-0.7, 0.7]) * np.pi / 648000,
                "phase_direction": PHASE_CENTER,
                "frequency_coords": np.array([FREQUENCY]),
                "polarization_coords": ["I", "Q", "U", "V"],
                "time_coords": [0],
                "fft_padding": 1.2,
            },
            imaging_weights_params={"weighting": "natural"},
            cycle_control_params={
                "max_iter": 200,
                "max_cycles": 3,
                "max_iter_per_cycle": 20,
                "threshold": 0.0,
                "gain": 0.1,
                "psf_sidelobe_factor": 1.0,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
            },
            deconvolver="asp",
            auto_mask_params={},
            primary_beam_params={"beam_model": airy_disk_model("alma")},
            processing_set_data_group_name="base",
            processing_function_threads=THREADS,
            overwrite=True,
        )

    print([(f"{p / 1e6:.1f} MB", f"{e / 1e6:.1f} MB") for _, p, e in updates])
    assert len(updates) >= 2
    for shape, peak, estimate in updates:
        assert shape == (1, 1, 4, *IMAGE_SIZE)
        assert 0 < peak < estimate
