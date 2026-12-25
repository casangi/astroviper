"""The visibility samples that the gridding kernels read in place.

``anti_alias_grid``, ``anti_alias_grid_uv_sampling``, ``grid_imaging_weights``
and ``degrid_imaging_weights`` read visibilities and weights of single or
double precision, with any strides, without a converted or contiguous copy
(``processing_functions/include/sample_view.hpp``). Each call must give the
bits of the call on contiguous double-precision arrays.
"""

import numpy as np
import pytest

from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (
    _anti_alias_grid_ext as gridder,
)
from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.grid_imaging_weights_cpp import (
    _grid_imaging_weights_ext as weighting,
)

N_TIME, N_BASELINE, N_CHANNEL, N_POLARIZATION, SIZE = 3, 7, 4, 2, 32
SAMPLES = (N_TIME, N_BASELINE, N_CHANNEL, N_POLARIZATION)
UV_SIZE = np.array([SIZE, SIZE])
CELL_SIZE = np.array([-1e-4, 1e-4])


def _inputs():
    rng = np.random.default_rng(5)
    parts = rng.standard_normal((2, *SAMPLES)).astype(np.float32)
    return {
        "vis_data": (parts[0] + 1j * parts[1]).astype(np.complex64),
        "weight": rng.uniform(0.5, 2.0, SAMPLES).astype(np.float32),
        "uvw": rng.uniform(-900.0, 900.0, (N_TIME, N_BASELINE, 3)),
        "frequency": np.linspace(1.0e9, 1.1e9, N_CHANNEL),
    }


def _grid(inputs):
    n_channel = inputs["frequency"].size
    grid = np.zeros((1, 1, N_POLARIZATION, SIZE, SIZE), np.complex128)
    normalization = np.zeros((1, 1, N_POLARIZATION))
    arguments = {
        "uvw": inputs["uvw"],
        "frequency_coord": inputs["frequency"],
        "frequency_map": np.zeros(n_channel, np.int64),
        "time_map": np.zeros(N_TIME, np.int64),
        "pol_map": np.arange(N_POLARIZATION),
        "weight": inputs["weight"],
        "cgk_1D": np.linspace(1.0, 0.1, 41),
        "n_uv": UV_SIZE,
        "delta_lm": CELL_SIZE,
        "support": 7,
        "oversampling": 10,
    }
    uv_sampling, uv_normalization = np.zeros_like(grid), np.zeros_like(normalization)
    gridder.anti_alias_grid(
        grid, normalization, vis_data=inputs["vis_data"], **arguments
    )
    gridder.anti_alias_grid_uv_sampling(uv_sampling, uv_normalization, **arguments)
    return grid, normalization, uv_sampling, uv_normalization


def _weights(inputs):
    n_channel = inputs["frequency"].size
    density, sum_weight = np.zeros((1, 1, SIZE, SIZE)), np.zeros((1, 1))
    imaging_weight = np.zeros((N_TIME, N_BASELINE, n_channel, N_POLARIZATION))
    channel_map = np.zeros(n_channel, np.int64)
    weighting.grid_imaging_weights(
        density,
        sum_weight,
        inputs["uvw"],
        inputs["frequency"],
        channel_map,
        inputs["weight"],
        UV_SIZE,
        CELL_SIZE,
    )
    weighting.degrid_imaging_weights(
        imaging_weight,
        density,
        np.ones((2, 1, 1)),
        inputs["uvw"],
        inputs["frequency"],
        channel_map,
        np.zeros(N_POLARIZATION, np.int64),
        inputs["weight"],
        UV_SIZE,
        CELL_SIZE,
    )
    return density, sum_weight, imaging_weight


def _one_channel(inputs):
    views = {name: inputs[name][:, :, 2:3] for name in ("vis_data", "weight")}
    assert not any(view.flags.c_contiguous for view in views.values())
    return {**inputs, **views, "frequency": inputs["frequency"][2:3]}


def _contiguous_double(inputs):
    return {
        **inputs,
        "vis_data": np.ascontiguousarray(inputs["vis_data"], np.complex128),
        "weight": np.ascontiguousarray(inputs["weight"], np.float64),
    }


@pytest.mark.parametrize("select", [dict, _one_channel], ids=["chunk", "one_channel"])
@pytest.mark.parametrize("run", [_grid, _weights])
def test_samples_are_read_in_place(run, select):
    inputs = select(_inputs())
    results = run(inputs)
    assert all(np.any(result) for result in results)
    for result, expected in zip(results, run(_contiguous_double(inputs)), strict=True):
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("run", [_grid, _weights])
@pytest.mark.parametrize(
    "change, message",
    [
        (lambda x: x.astype(np.int32), "has wrong dtype"),
        (lambda x: x.astype(x.dtype.newbyteorder()), "non-native byte order"),
        (lambda x: x[:, :-1], "along axis 1"),
    ],
    ids=["integer", "byte-swapped", "short"],
)
def test_other_types_and_shapes_are_refused(run, change, message):
    inputs = _inputs()
    inputs["weight"] = change(inputs["weight"])
    with pytest.raises(RuntimeError, match=message):
        run(inputs)


def test_visibilities_of_another_type_are_refused():
    inputs = _inputs()
    inputs["vis_data"] = inputs["vis_data"].real
    with pytest.raises(RuntimeError, match="vis_data has wrong dtype"):
        _grid(inputs)


def test_no_argument_is_converted():
    inputs = _inputs()
    inputs["uvw"] = inputs["uvw"].astype(np.float32)
    for run in (_grid, _weights):
        with pytest.raises(TypeError, match="incompatible function arguments"):
            run(inputs)
