"""The PSF node task on a tiny in-memory chunk: the properties of every image
channel on the labelled beam dimension, without the PSF image when nothing is
written, and an image channel no visibility channel maps onto, made from the
whole chunk."""

import numpy as np
import pytest
import xarray as xr

from astroviper.node_tasks.imaging.point_spread_function_cube_single_field import (
    point_spread_function_cube_single_field,
)

FREQUENCY = 1.4e9
UV_EXTENT = 150.0  # metres
IMAGE_PARAMS = {
    "image_size": [32, 32],
    "cell_size": np.array([-1.0e-4, 1.0e-4]),
    "phase_direction": np.array([1.0, 0.5]),
    "time_coords": [0],
    "polarization_coords": ["I", "Q"],
    "fft_padding": 1.2,
}


def _processing_set(n_time=8, n_antenna=4):
    """One MSv4 with a single channel and equal weights."""
    rng = np.random.default_rng(0)
    antennas = [f"a{i}" for i in range(n_antenna)]
    pairs = [(a, b) for i, a in enumerate(antennas) for b in antennas[i + 1 :]]
    n_baseline = len(pairs)
    shape = (n_time, n_baseline, 1, 2)
    uvw = np.zeros((n_time, n_baseline, 3))
    uvw[..., :2] = rng.uniform(-UV_EXTENT, UV_EXTENT, (n_time, n_baseline, 2))
    dims = ("time", "baseline_id", "frequency", "polarization")
    ms_xds = xr.Dataset(
        data_vars={
            "VISIBILITY": (dims, np.ones(shape, dtype=np.complex128)),
            "FLAG": (dims, np.zeros(shape, dtype=bool)),
            "WEIGHT": (dims, np.full(shape, 4.0)),
            "UVW": (("time", "baseline_id", "uvw_label"), uvw),
        },
        coords={
            "time": np.arange(n_time, dtype=float),
            "baseline_id": np.arange(n_baseline),
            "baseline_antenna1_name": ("baseline_id", [a for a, _ in pairs]),
            "baseline_antenna2_name": ("baseline_id", [b for _, b in pairs]),
            "frequency": [FREQUENCY],
            "polarization": ["XX", "YY"],
            "uvw_label": ["u", "v", "w"],
        },
        attrs={
            "data_groups": {
                "base": {
                    "correlated_data": "VISIBILITY",
                    "flag": "FLAG",
                    "weight": "WEIGHT",
                    "uvw": "UVW",
                }
            }
        },
    )
    return xr.DataTree.from_dict({"ms_0": ms_xds})


def test_channel_properties_and_whole_chunk_fallback():
    frequencies = np.array([FREQUENCY, 1.05 * FREQUENCY])
    result = point_spread_function_cube_single_field(
        IMAGE_PARAMS,
        {"weighting": "natural"},
        task_coords={"frequency": {"data": frequencies, "slice": slice(0, 2)}},
        data_selection={"ms_0": {"frequency": slice(0, 1)}},
        input_data_store="unused.ps.zarr",
        processing_set_data_group_name="base",
        single_precision_image=False,
        fft_backend="scipy",
        task_id=5,
        primary_beam_params={"telescope": "alma"},
        input_data=_processing_set(),
    )
    properties = result["point_spread_function_properties"]
    assert "POINT_SPREAD_FUNCTION" not in properties
    assert "frequency_boundaries" not in properties.frequency.attrs
    np.testing.assert_array_equal(properties.frequency.values, frequencies)
    assert list(properties.polarization.values) == ["I", "Q"]
    beam = properties.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION
    assert beam.dims == ("frequency", "polarization", "beam_params_label")
    assert list(beam.beam_params_label.values) == ["major", "minor", "pa"]
    assert np.all(beam.sel(beam_params_label=["major", "minor"]).values > 0)
    np.testing.assert_allclose(properties.SENSITIVITY.values, 1 / np.sqrt(2 * 48 * 4.0))
    # No visibility channel maps onto the second image channel: the whole
    # chunk is gridded onto it, the same samples, so the same properties.
    for name, variable in properties.data_vars.items():
        np.testing.assert_allclose(
            variable.isel(frequency=1),
            variable.isel(frequency=0),
            rtol=1e-12,
            err_msg=name,
        )
    timing = result["timing_node_tasks"]
    assert len(timing) == 1
    assert timing["task_id"].iloc[0] == 5
    assert timing["n_channels"].iloc[0] == 2
    assert timing["T_write"].iloc[0] >= 0.0


def test_every_channel_runs_the_cube_imager_setup_without_cycle_controls(
    monkeypatch,
):
    """The setup of each channel is the cube imager's, looked up in the
    registry, with ``cycle_control_params`` ``None``."""
    import inspect

    from astroviper.processing_functions.imaging.imager_cube_single_field import (
        ImagerCubeSingleField,
    )
    from astroviper.processing_functions.imaging.imager_registry import IMAGERS

    reached = []

    class _SpyImager(ImagerCubeSingleField):
        @staticmethod
        def imaging_setup(*args, **kwargs):
            arguments = (
                inspect.signature(ImagerCubeSingleField.imaging_setup)
                .bind(*args, **kwargs)
                .arguments
            )
            reached.append(arguments["cycle_control_params"])
            return ImagerCubeSingleField.imaging_setup(*args, **kwargs)

    monkeypatch.setitem(IMAGERS, "cube_single_field", _SpyImager)
    point_spread_function_cube_single_field(
        IMAGE_PARAMS,
        {"weighting": "natural"},
        task_coords={
            "frequency": {
                "data": np.array([FREQUENCY, 1.05 * FREQUENCY]),
                "slice": slice(0, 2),
            }
        },
        data_selection={"ms_0": {"frequency": slice(0, 1)}},
        input_data_store="unused.ps.zarr",
        processing_set_data_group_name="base",
        fft_backend="scipy",
        primary_beam_params={"telescope": "alma"},
        input_data=_processing_set(),
    )
    assert reached == [None, None]


def test_psf_node_checks_its_workflow_settings_before_loading():
    from astroviper.node_tasks.imaging.point_spread_function_cube_single_field import (
        point_spread_function_cube_single_field,
    )

    with pytest.raises(ValueError, match="io_engine"):
        point_spread_function_cube_single_field(
            {"image_size": [16, 16]},
            {"weighting": "natural"},
            None,
            None,
            "missing.ps.zarr",
            io_engine="bogus",
        )


@pytest.mark.parametrize("checked", [False, True])
def test_the_first_channel_setup_checks_an_unchecked_call(monkeypatch, checked):
    """The node leaves the imaging settings to the imager's setup, which checks
    them on the first channel of an unchecked call."""
    import importlib

    graph_map = importlib.import_module("graphviper.graph_tools.map")
    imaging_setup = importlib.import_module(
        "astroviper.processing_functions.imaging.imaging_setup.imaging_setup"
    )
    from astroviper.node_tasks.imaging.point_spread_function_cube_single_field import (
        point_spread_function_cube_single_field,
    )

    class SetupReached(Exception):
        pass

    def setup(*args, **kwargs):
        raise SetupReached(kwargs["input_checked"])

    monkeypatch.setattr(imaging_setup, "imaging_setup_single_field", setup)
    node_task = graph_map.make_graph_node_task(point_spread_function_cube_single_field)
    with pytest.raises(SetupReached) as reached:
        node_task(
            {
                "image_params": IMAGE_PARAMS,
                "imaging_weights_params": {"weighting": "natural"},
                "task_coords": {
                    "frequency": {"data": np.array([FREQUENCY]), "slice": slice(0, 1)}
                },
                "data_selection": {"ms_0": {"frequency": slice(0, 1)}},
                "input_data_store": "unused.ps.zarr",
                "processing_set_data_group_name": "base",
                "input_data": _processing_set(),
                "input_checked": checked,
            }
        )
    assert reached.value.args == (checked,)


def test_the_gridder_reaches_the_setup(monkeypatch):
    """GraphVIPER hands a node task only the keys of input_params it declares:
    the node task receives the gridder and hands it to the setup of the
    channel (one without it would grid with the anti-alias gridder)."""
    import importlib

    graph_map = importlib.import_module("graphviper.graph_tools.map")
    imaging_setup = importlib.import_module(
        "astroviper.processing_functions.imaging.imaging_setup.imaging_setup"
    )

    class SetupReached(Exception):
        pass

    def setup(*args, **kwargs):
        raise SetupReached(kwargs["gridder"])

    monkeypatch.setattr(imaging_setup, "imaging_setup_single_field", setup)
    node_task = graph_map.make_graph_node_task(point_spread_function_cube_single_field)
    with pytest.raises(SetupReached, match="^direct_fourier_transform$"):
        node_task(
            {
                "image_params": IMAGE_PARAMS,
                "imaging_weights_params": {"weighting": "natural"},
                "task_coords": {
                    "frequency": {"data": np.array([FREQUENCY]), "slice": slice(0, 1)}
                },
                "data_selection": {"ms_0": {"frequency": slice(0, 1)}},
                "input_data_store": "unused.ps.zarr",
                "processing_set_data_group_name": "base",
                "input_data": _processing_set(),
                "gridder": "direct_fourier_transform",
            }
        )
