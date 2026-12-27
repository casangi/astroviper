"""MVC holds one channel of scratch, not weighted copies of the whole cube."""

import tracemalloc

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.residual_update.mvc_taylor_normal_equations import (
    make_mvc_taylor_normal_equation_contributions,
)
from astroviper.processing_functions.imaging.residual_update.prepare_continuum_model import (
    _taylor_model_cube,
    apply_mvc_primary_beam_convention,
)

N_L, N_M = 128, 96
PLANE = 2 * N_L * N_M * np.dtype(np.float64).itemsize
DIMS = ("time", "frequency", "polarization", "l", "m")


def _cube(n_channels, dtype):
    return xr.DataArray(
        np.ones((1, n_channels, 2, N_L, N_M), dtype),
        dims=DIMS,
        coords={
            "time": [0],
            "frequency": np.linspace(0.9e9, 1.1e9, n_channels),
            "polarization": ["I", "Q"],
            "l": np.arange(N_L),
            "m": np.arange(N_M),
        },
    )


def _peak(function, *args, **kwargs):
    """The result and the peak memory, in float64 planes of both polarizations."""
    function(*args, **kwargs)  # the imports of the first call are not counted
    tracemalloc.start()
    try:
        result = function(*args, **kwargs)
        return result, tracemalloc.get_traced_memory()[1] / PLANE
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("approximation", ["local_beam_moments", "channel_psf"])
def test_the_taylor_sums_need_no_more_memory_for_more_channels(dtype, approximation):
    peaks = []
    for n_channels in (4, 32):
        cube = _cube(n_channels, dtype)
        weight = cube.isel(l=0, m=0, drop=True)
        contributions, peak = _peak(
            make_mvc_taylor_normal_equation_contributions,
            cube,
            cube,
            cube,
            weight,
            weight,
            n_taylor_terms=2,
            reference_frequency=1e9,
            mvc_model_update_approximation=approximation,
        )
        peaks.append(peak - contributions.nbytes / PLANE)
    # the channel, its beam and masks, and one weighted product
    assert max(peaks) < 5
    assert peaks[1] - peaks[0] < 0.5


def test_the_channel_models_need_the_cube_and_two_planes():
    n_channels = 32
    beam = _cube(n_channels, np.float32)
    terms = (
        beam.isel(frequency=slice(2))
        .rename(frequency="taylor_term")
        .assign_coords(taylor_term=[0, 1])
    )

    def channel_models():
        model = beam.copy(
            data=_taylor_model_cube(terms, (beam.frequency.values - 1e9) / 1e9)
        )
        apply_mvc_primary_beam_convention(
            model, beam, beam.isel(frequency=0, drop=True)
        )
        return model

    model, peak = _peak(channel_models)
    x = (beam.frequency.values - 1e9) / 1e9
    np.testing.assert_allclose(model.values[0, :, 1, 3, 5], 1 + x, rtol=1e-15)
    assert peak < n_channels + 2
