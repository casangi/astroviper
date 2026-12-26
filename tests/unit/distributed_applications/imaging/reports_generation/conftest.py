"""A small simulated processing set for the tests of the reports of the imaging
applications. Only pytest is imported at module level, as in ``tests/unit/conftest.py``."""

import pytest


@pytest.fixture(scope="package")
def processing_set(tmp_path_factory):
    """1 Jy unpolarised point source at the phase centre, 8 VLA antennas,
    6 channels, linear feeds (a FITS Stokes axis holds I and Q, not I and V)."""
    import numpy as np

    import astroviper.distributed_applications as distributed_applications
    from astroviper.processing_functions.antenna_beams.beam_models import (
        airy_disk_model,
    )
    from astroviper.processing_functions.simulation.telescope_layout import (
        read_telescope_layout,
    )
    from tests.utils.imaging_runs import FIELD_CENTRE, N_ANTENNA

    work_dir = tmp_path_factory.mktemp("report")
    result = distributed_applications.simulation.simulate_processing_set(
        ps_store=str(work_dir / "point.ps.zarr"),
        antenna_xds=read_telescope_layout(
            "vla.d",
            antenna_selection=list(range(N_ANTENNA)),
            polarization_type=["X", "Y"],
        ),
        time_params={
            "time_start": "2019-10-03T19:00:00.000",
            "time_delta": 1800.0,
            "n_samples": 4,
        },
        frequency_params={
            "freq_start": 3e9,
            "freq_delta": 0.4e9,
            "n_channels": 6,
            "channel_width": 1e7,
        },
        polarization=["XX", "YY"],
        point_source_flux=np.array([1.0, 0, 0, 1.0])[None, None, None, :],
        point_source_ra_dec=FIELD_CENTRE[None, None, :],
        phase_center_ra_dec=FIELD_CENTRE[None, :],
        beam_models=[airy_disk_model("vla_nvss")],
        beam_model_map=np.zeros(N_ANTENNA, int),
        n_time_chunks=1,
        n_frequency_chunks=2,
        overwrite=True,
    )
    return result["ps_store"]
