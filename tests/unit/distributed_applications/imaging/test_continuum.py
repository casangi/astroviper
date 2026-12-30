"""Unit tests for continuum distributed orchestration and output.

The continuum graph reduces frequency chunks into Taylor products in memory.
These tests ensure the disk output uses those finalized dimensions and values,
rather than retaining the frequency-cube NaN placeholders created at startup.
"""

import inspect
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import dask
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from xradio.image import write_image
from xradio.measurement_set import open_processing_set

from astroviper.distributed_applications.imaging.driver_steps import (
    load_clean_mask,
)
from astroviper.distributed_applications.imaging.image_continuum_single_field import (
    _continuum_image_for_disk,
    _create_continuum_weight_cache_store,
    accumulate_graph_timings,
    calculate_number_of_chunks_for_continuum_imaging,
    combine_continuum_chunks,
    combine_continuum_imaging_weight_chunks,
    combine_continuum_weight_density_chunks,
    combine_graph_timing_frames,
    compute_continuum_imaging_weight_degrid_graph,
    graph_timing_record,
    image_continuum_single_field,
    prepare_continuum_imaging_weights_global,
)
from astroviper.distributed_applications.simulation import simulate_processing_set
from astroviper.processing_functions.antenna_beams.beam_models import (
    airy_disk_model,
    read_beam_polynomial_coefficients,
)
from astroviper.processing_functions.imaging.config_check import CONTINUUM_SINGLE_FIELD
from astroviper.processing_functions.imaging.imager_registry import imager_name
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)
from astroviper.utils.data_group_tools import (
    create_ps_xdt_data_groups_in_and_out,
    modify_data_groups_ps_xdt,
)
from astroviper.utils.io.continuum_cache import (
    MVC_LOCAL_BEAM_STATIC_VARIABLES,
    mapping_with_task_caches,
)
from tests.utils.recording_imager import record_imager_method

TW_HYDRA_STORE_NAME = "twhya_selfcal_lsrk_5chans.ps.zarr"
TW_HYDRA_RELATIVE_TOLERANCE = 1.0e-6


def test_mapping_with_task_weights_attaches_only_each_task_partition():
    """In-memory weights enter each map task without an all-task cache copy."""
    mappings = {
        0: {"data_selection": {"ms": {"frequency": slice(0, 1)}}},
        1: {"data_selection": {"ms": {"frequency": slice(1, 2)}}},
    }
    weights = {
        0: {"ms": xr.Dataset({"WEIGHT_IMAGING": ("frequency", [1.0])})},
        1: {"ms": xr.Dataset({"WEIGHT_IMAGING": ("frequency", [2.0])})},
    }

    actual = mapping_with_task_caches(mappings, weights, "imaging_weights")

    assert actual[0]["weight_datasets"] is weights[0]
    assert actual[1]["weight_datasets"] is weights[1]
    assert "weight_datasets" not in mappings[0]
    assert "weight_datasets" not in mappings[1]


def test_mapping_with_task_weights_requires_every_task_once():
    """A partial or foreign task cache is rejected before graph construction."""
    mappings = {0: {}, 1: {}}
    with pytest.raises(ValueError, match="does not match"):
        mapping_with_task_caches(mappings, {0: {}}, "imaging_weights")


def test_load_clean_mask_returns_contiguous_boolean_plane(tmp_path):
    """The public mask file is normalized to a C-contiguous Boolean plane."""
    mask_path = tmp_path / "clean_mask.npy"
    np.save(mask_path, np.array([[0.0, 1.0, 0.5], [0.6, -1.0, 2.0]]))

    actual = load_clean_mask(mask_path, [2, 3])

    assert actual.dtype == np.bool_
    assert actual.flags.c_contiguous
    np.testing.assert_array_equal(
        actual,
        [[False, True, False], [True, False, True]],
    )


@pytest.mark.parametrize(
    ("mask", "image_size", "message"),
    [
        (np.ones((2, 2)), [2, 3], "shape"),
        (np.array([[1.0, np.nan], [0.0, 0.0]]), [2, 2], "non-finite"),
        (np.zeros((2, 2)), [2, 2], "does not select any pixels"),
    ],
)
def test_load_clean_mask_rejects_invalid_input(
    tmp_path,
    mask,
    image_size,
    message,
):
    """Invalid mask geometry, values, and empty selections fail early."""
    mask_path = tmp_path / "invalid_clean_mask.npy"
    np.save(mask_path, mask)

    with pytest.raises(ValueError, match=message):
        load_clean_mask(mask_path, image_size)


@pytest.fixture(scope="module")
def tw_hydra_store(tmp_path_factory, tw_hydra_source_store):
    """Create a writable copy of the downloaded TW Hydra processing set."""
    with TemporaryDirectory(
        prefix="tw_hydra_continuum_", dir=tmp_path_factory.getbasetemp()
    ) as directory:
        fixture_directory = Path(directory)
        store = fixture_directory / TW_HYDRA_STORE_NAME
        shutil.copytree(tw_hydra_source_store, store)
        yield store


@pytest.fixture(scope="module")
def tw_hydra_corrected_store(tmp_path_factory, tw_hydra_store):
    """TW Hydra with a ``corrected`` group whose visibilities copy ``base``."""
    processing_set = open_processing_set(str(tw_hydra_store))
    _, corrected = create_ps_xdt_data_groups_in_and_out(
        processing_set,
        data_group_in_name="base",
        data_group_out_name="corrected",
        data_group_out_modified={"correlated_data": "VISIBILITY_CORRECTED"},
        overwrite=False,
    )
    for ms_xdt in processing_set.values():
        ms_xdt["VISIBILITY_CORRECTED"] = ms_xdt["VISIBILITY"]
    modify_data_groups_ps_xdt(
        processing_set,
        data_group_out_name="corrected",
        data_group_out=corrected,
        description="Copy of the base visibilities.",
    )
    store = tmp_path_factory.mktemp("tw_hydra_corrected") / TW_HYDRA_STORE_NAME
    processing_set.to_zarr(store, zarr_format=2)
    return store


def _final_continuum_image():
    """Create a small node-finalization-shaped continuum image."""
    coords = {
        "time": [0.0],
        "taylor_term": [0, 1],
        "psf_taylor_order": [0, 1, 2],
        "frequency": [100.0],
        "polarization": ["I"],
        "l": [-1.0, 1.0],
        "m": [-1.0, 0.0, 1.0],
    }
    sky_dims = ("time", "taylor_term", "polarization", "l", "m")
    psf_dims = ("time", "psf_taylor_order", "polarization", "l", "m")
    pb_dims = ("time", "frequency", "polarization", "l", "m")
    image = xr.Dataset(
        {
            "SKY_RESIDUAL": (sky_dims, np.arange(12.0).reshape(1, 2, 1, 2, 3)),
            "SKY_MODEL": (sky_dims, np.ones((1, 2, 1, 2, 3))),
            "POINT_SPREAD_FUNCTION": (psf_dims, np.ones((1, 3, 1, 2, 3))),
            "PRIMARY_BEAM": (pb_dims, np.full((1, 1, 1, 2, 3), 0.8)),
            "MASK": (sky_dims, np.ones((1, 2, 1, 2, 3), dtype=bool)),
            "SKY_PRIMARY_BEAM_CORRECTED_RESTORED": (
                sky_dims,
                np.full((1, 2, 1, 2, 3), 2.5),
            ),
        },
        coords=coords,
        attrs={
            "type": "image_dataset",
            "data_groups": {
                "residual": {
                    "sky": "SKY_RESIDUAL",
                    "point_spread_function": "POINT_SPREAD_FUNCTION",
                    "primary_beam": "PRIMARY_BEAM",
                    "mask": "MASK",
                },
                "model": {"sky": "SKY_MODEL"},
                "restored": {"sky_flat_sky": ("SKY_PRIMARY_BEAM_CORRECTED_RESTORED")},
            },
        },
    )
    return image


def test_continuum_public_api_matches_shared_imaging_names_and_defaults():
    """The continuum driver uses cube-style names and data/precision defaults."""
    parameters = inspect.signature(image_continuum_single_field).parameters

    assert parameters["processing_set_data_group_name"].default == "corrected"
    assert parameters["single_precision_image"].default is True
    assert parameters["n_mapping_parallelism"].default is None
    assert "n_chunks" not in parameters
    assert "primary_beam_correction" not in parameters
    assert "primary_beam_limit" not in parameters
    assert "continuum_mode" in parameters
    assert parameters["mvc_model_update_approximation"].default == "local_beam_moments"
    assert "wideband_primary_beam_memory_mode" in parameters
    assert parameters["weight_memory_mode"].default == "in_place"
    assert "write_imaging_weights_to_ps" not in parameters


def test_continuum_image_for_disk_keeps_requested_products_without_copying_data():
    """Filtering keeps requested Taylor products and leaves the input untouched."""
    image = _final_continuum_image()

    output = _continuum_image_for_disk(
        image,
        ["sky_residual", "point_spread_function"],
    )

    assert set(output.data_vars) == {
        "SKY_RESIDUAL",
        "SKY_MODEL",
        "POINT_SPREAD_FUNCTION",
    }
    assert output["SKY_RESIDUAL"].dims == (
        "time",
        "taylor_term",
        "polarization",
        "l",
        "m",
    )
    assert np.shares_memory(
        output["SKY_RESIDUAL"].values,
        image["SKY_RESIDUAL"].values,
    )
    assert "SKY_MODEL" in image
    assert image.attrs["data_groups"]["model"]["sky"] == "SKY_MODEL"


def test_final_continuum_image_round_trips_finite_taylor_data(tmp_path):
    """The finalized dataset replaces placeholders with finite Zarr values."""
    output = _continuum_image_for_disk(
        _final_continuum_image(),
        [
            "sky_model",
            "sky_residual",
            "point_spread_function",
            "primary_beam",
            "sky_primary_beam_corrected_restored",
        ],
    )
    store = tmp_path / "continuum.img.zarr"

    write_image(output, imagename=str(store), out_format="zarr", overwrite=True)
    persisted = xr.open_zarr(store)

    assert persisted["SKY_RESIDUAL"].dims == (
        "time",
        "taylor_term",
        "polarization",
        "l",
        "m",
    )
    np.testing.assert_array_equal(
        persisted["SKY_RESIDUAL"].values,
        output["SKY_RESIDUAL"].values,
    )
    assert np.isfinite(persisted["SKY_RESIDUAL"].values).all()
    assert np.isfinite(persisted["POINT_SPREAD_FUNCTION"].values).all()
    assert "SKY_PRIMARY_BEAM_CORRECTED_RESTORED" in persisted


def test_continuum_image_for_disk_keeps_registry_mask_and_role():
    """The canonical mask registry key retains MASK and its residual role."""
    output = _continuum_image_for_disk(_final_continuum_image(), ["mask"])

    assert set(output.data_vars) == {
        "MASK",
        "SKY_MODEL",
        "SKY_RESIDUAL",
    }
    assert output.attrs["data_groups"]["residual"]["mask"] == "MASK"


def test_continuum_image_for_disk_does_not_publish_spectral_products():
    """Keep the restored Taylor stack, not separately derived diagnostics."""
    image = _final_continuum_image()
    dims = ("time", "polarization", "l", "m")
    shape = (1, 1, 2, 3)
    image["ALPHA"] = (dims, np.full(shape, -0.7))
    image["ALPHA_ERROR"] = (dims, np.full(shape, 0.1))
    image["BETA"] = (dims, np.full(shape, 0.05))
    output = _continuum_image_for_disk(image, ["sky_primary_beam_corrected_restored"])

    assert set(output.data_vars) == {
        "SKY_MODEL",
        "SKY_RESIDUAL",
        "SKY_PRIMARY_BEAM_CORRECTED_RESTORED",
    }
    assert {"ALPHA", "ALPHA_ERROR", "BETA"} <= set(image.data_vars)


def _mfs_map_result(task_id, value=1.0):
    """Construct a minimal MFS reducer leaf."""
    image = xr.Dataset(
        {
            "PRIMARY_BEAM_REFERENCE": xr.DataArray(
                np.full((1, 1, 2, 2), value),
                dims=("time", "polarization", "l", "m"),
            )
        }
    )
    image.attrs["continuum_imaging"] = {
        "continuum_mode": "mfs",
        "n_taylor_terms": 2,
        "reference_frequency": 1.0e9,
    }
    return {
        "image": image,
        "timing_node_tasks": pd.DataFrame({"task_id": [task_id]}),
    }


def test_automatic_sensitivity_reduction_is_associative_and_requires_every_partition():
    leaves = [_mfs_map_result(index) for index in range(3)]
    for index, leaf in enumerate(leaves):
        leaf["auto_weight_sums"] = xr.Dataset(
            {"sum_weight_imaging": ("correlation", [1.0 + index, 2.0 + index])},
            coords={"correlation": ["XX", "YY"]},
        )
    params = {"imager": "continuum_single_field", "additive_variables": ()}
    flat = combine_continuum_chunks(leaves, params)
    partial = combine_continuum_chunks(leaves[:2], params)
    tree = combine_continuum_chunks([partial, leaves[2]], params)
    xr.testing.assert_identical(flat["auto_weight_sums"], tree["auto_weight_sums"])
    np.testing.assert_array_equal(
        flat["auto_weight_sums"].sum_weight_imaging, [6.0, 9.0]
    )
    leaves[2].pop("auto_weight_sums")
    with pytest.raises(ValueError, match="weight sums are missing"):
        combine_continuum_chunks(leaves, params)


def test_mfs_reducer_retains_one_identical_static_primary_beam():
    """MFS keeps a static PB once and validates duplicate copies."""
    result = combine_continuum_chunks(
        [_mfs_map_result(1, value=3.0), _mfs_map_result(2, value=3.0)],
        {"imager": "continuum_single_field", "additive_variables": ()},
    )
    np.testing.assert_allclose(result["image"]["PRIMARY_BEAM_REFERENCE"], 3.0)


def test_mfs_reducer_rejects_inconsistent_static_primary_beams():
    """MFS rejects numerically different copies of a static PB."""
    with pytest.raises(ValueError, match="Static variable.*differs"):
        combine_continuum_chunks(
            [_mfs_map_result(1, value=1.0), _mfs_map_result(2, value=2.0)],
            {"imager": "continuum_single_field", "additive_variables": ()},
        )


def _weight_density(frequencies, value=1.0, task_id=0):
    """Construct one valid global-weighting reducer leaf."""
    frequencies = np.asarray(frequencies, dtype=float)
    density = xr.Dataset(
        {
            "WEIGHT_DENSITY_GRID": (
                ("frequency", "weight_polarization", "u", "v"),
                np.full((frequencies.size, 1, 2, 2), value),
            ),
            "SUM_WEIGHT": (
                ("frequency", "weight_polarization"),
                np.full((frequencies.size, 1), value),
            ),
        },
        coords={
            "frequency": frequencies,
            "weight_polarization": [0],
            "u": [0, 1],
            "v": [0, 1],
        },
        attrs={
            "weighting": "briggs",
            "robust": 0.5,
            "n_processing_set_datasets_gridded": 1,
        },
    )
    return {
        "task_id": task_id,
        "weight_density": density,
        "timing_node_tasks": pd.DataFrame({"task_id": [task_id]}),
    }


@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize("frequencies", [[1.1e9], [1.0e9, 1.1e9]])
def test_weight_density_reducer_rejects_uncollapsed_inputs(position, frequencies):
    """Even a singleton requires the explicit continuum-collapse contract."""
    valid = _weight_density([1.2e9])
    valid["weight_density"].attrs["continuum_frequency_collapsed"] = True
    leaves = [valid, valid]
    leaves[position] = _weight_density(frequencies)
    with pytest.raises(ValueError, match="frequency-collapsed"):
        combine_continuum_weight_density_chunks(leaves, {})


def test_weight_density_reducer_is_associative_and_preserves_inputs():
    leaves = [
        _weight_density([frequency], value, i)
        for i, (frequency, value) in enumerate(
            [(1.0e9, 2.0), (1.2e9, 3.0), (1.4e9, 7.0)]
        )
    ]
    for leaf, count in zip(leaves, [2, 3, 5], strict=True):
        leaf["weight_density"].attrs.update(
            continuum_frequency_collapsed=True, n_input_frequency_channels=count
        )
    originals = [leaf["weight_density"].copy(deep=True) for leaf in leaves]
    flat = combine_continuum_weight_density_chunks(leaves, {})
    partial = combine_continuum_weight_density_chunks(leaves[:2], {})
    tree = combine_continuum_weight_density_chunks([partial, leaves[2]], {})
    xr.testing.assert_allclose(flat["weight_density"], tree["weight_density"])
    actual = tree["weight_density"]
    np.testing.assert_allclose(actual.WEIGHT_DENSITY_GRID, 12.0)
    np.testing.assert_allclose(actual.SUM_WEIGHT, 12.0)
    np.testing.assert_allclose(
        actual.frequency, [(1.0e9 * 2 + 1.2e9 * 3 + 1.4e9 * 5) / 10]
    )
    assert actual.attrs["n_input_frequency_channels"] == 10
    assert actual.attrs["n_processing_set_datasets_gridded"] == 3
    assert actual.attrs["n_weight_density_chunks_combined"] == 3
    assert len(tree["timing_node_tasks"]) == 3
    for leaf, original in zip(leaves, originals, strict=True):
        xr.testing.assert_identical(leaf["weight_density"], original)


def test_weight_density_reducer_keeps_collapsed_maps_single_plane():
    """Global continuum reduction adds singleton planes without frequency expansion."""
    first = _weight_density([1.0e9], 2.0, 0)
    second = _weight_density([1.2e9], 3.0, 1)
    for leaf, n_channels in ((first, 5), (second, 7)):
        leaf["weight_density"].attrs.update(
            continuum_frequency_collapsed=True,
            n_input_frequency_channels=n_channels,
        )

    result = combine_continuum_weight_density_chunks([first, second], {})
    density = result["weight_density"]

    assert density.sizes["frequency"] == 1
    np.testing.assert_allclose(density.WEIGHT_DENSITY_GRID, 5.0)
    np.testing.assert_allclose(density.SUM_WEIGHT, 5.0)
    np.testing.assert_allclose(density.frequency, (1.0e9 * 5 + 1.2e9 * 7) / 12)
    assert density.attrs["n_input_frequency_channels"] == 12


def test_weight_cache_reducer_combines_leaf_and_partial_results():
    """Weight cache reduction is associative across leaf and partial schemas."""
    result = combine_continuum_imaging_weight_chunks(
        [
            {
                "task_id": 0,
                "weight_datasets": {"a": 1},
                "timing_node_tasks": pd.DataFrame({"task_id": [0]}),
            },
            {
                "weight_cache_mapping": {1: {"b": 2}},
                "timing_node_tasks": pd.DataFrame({"task_id": [1]}),
            },
        ],
        {},
    )
    assert result["weight_cache_mapping"] == {0: {"a": 1}, 1: {"b": 2}}
    assert list(result["timing_node_tasks"].task_id) == [0, 1]


def test_weight_cache_reducer_retains_resource_monitor_series():
    """Weight-degridding graphs preserve GraphVIPER resource samples."""
    result = combine_continuum_imaging_weight_chunks(
        [
            {
                "task_id": 0,
                "weight_datasets": {"a": 1},
                "timing_node_tasks": pd.DataFrame(
                    {"task_id": [0], "T_imaging_weight_degrid_node": [2.0]}
                ),
                "resource_usage": {
                    "hostname": "worker-a",
                    "start_unixtime": 100.0,
                    "cpu_percent": [90.0, 100.0],
                },
            }
        ],
        {},
    )
    timing = result["timing_node_tasks"].iloc[0]
    assert timing.hostname == "worker-a"
    assert timing.start_unixtime == 100.0
    assert timing.cpu_percent == [90.0, 100.0]


def test_graph_timing_record_normalizes_weight_task_phases():
    """Weight graphs expose the common columns used by task-stream plots."""
    result = {
        "timing_node_tasks": pd.DataFrame(
            {
                "task_id": [0],
                "T_load": [1.0],
                "T_weight_density_node": [3.0],
                "hostname": ["worker-a"],
                "start_unixtime": [101.0],
            }
        )
    }
    record = graph_timing_record(
        "global weight density",
        result,
        {
            "compute_start_unixtime": 100.0,
            "compute_end_unixtime": 104.0,
            "T_compute_dask_graph": 4.0,
        },
        stage_kind="weighting",
    )
    assert record["stage"] == "global weight density"
    assert record["stage_kind"] == "weighting"
    assert record["T_compute"] == 4.0
    timing = record["timing_node_tasks"].iloc[0]
    assert timing.T_image_cube_task == 3.0
    assert timing.T_write == 0.0


def test_graph_timing_record_retains_model_update_timing():
    """All-graph records retain append-node model-update measurements."""
    model_timing = pd.DataFrame(
        {"T_model_update_node_task": [3.0], "T_model_update": [2.0]}
    )
    record = graph_timing_record(
        "imaging cycle 1",
        {
            "timing_node_tasks": pd.DataFrame({"T_image_cube_task": [4.0]}),
            "timing_model_update": model_timing,
        },
        {"T_compute_dask_graph": 5.0},
        stage_kind="imaging_cycle",
    )

    pd.testing.assert_frame_equal(record["timing_model_update"], model_timing)
    assert record["timing_model_update"] is not model_timing


def test_graph_timing_record_keeps_finalization_out_of_map_tasks():
    """The final node remains plottable without becoming a map-task row."""
    finalization = pd.DataFrame({"T_image_cube_task": [4.0]})
    record = graph_timing_record(
        "restoration",
        {"timing_finalization": finalization},
        {"T_compute_dask_graph": 5.0},
        stage_kind="final",
        includes_restoration=True,
        timing_key="timing_finalization",
    )

    assert "timing_node_tasks" not in record
    pd.testing.assert_frame_equal(
        record["timing_finalization"][["T_image_cube_task"]], finalization
    )


def test_combine_graph_timing_frames_includes_every_graph():
    """Summary input contains tasks from weighting and every imaging cycle."""
    records = [
        {"timing_node_tasks": pd.DataFrame({"stage_value": [1.0, 2.0]})},
        {"timing_node_tasks": pd.DataFrame({"stage_value": [3.0]})},
        {"timing_model_update": pd.DataFrame({"T_model_update": [4.0]})},
        {"timing_finalization": pd.DataFrame({"T_image_cube_task": [5.0]})},
    ]

    node_timing = combine_graph_timing_frames(records, "timing_node_tasks")
    model_timing = combine_graph_timing_frames(records, "timing_model_update")
    final_timing = combine_graph_timing_frames(records, "timing_finalization")

    assert node_timing.stage_value.tolist() == [1.0, 2.0, 3.0]
    assert model_timing.T_model_update.tolist() == [4.0]
    assert final_timing.T_image_cube_task.tolist() == [5.0]
    assert combine_graph_timing_frames([], "timing_node_tasks") is None


def test_graph_timing_accumulation_excludes_absolute_anchors():
    """Per-graph wall-clock anchors are not summed into driver durations."""
    destination = {"T_compute_dask_graph": 2.0}
    accumulate_graph_timings(
        destination,
        {
            "T_compute_dask_graph": 3.0,
            "compute_start_unixtime": 100.0,
            "compute_end_unixtime": 103.0,
        },
    )
    assert destination == {"T_compute_dask_graph": 5.0}


def test_weight_degrid_graph_normalizes_a_single_map_leaf(monkeypatch):
    """A one-partition graph returns the same task-indexed cache as reduction."""
    leaf = {
        "task_id": 0,
        "weight_datasets": {"partition": "weights"},
        "timing_node_tasks": pd.DataFrame({"task_id": [0]}),
    }
    monkeypatch.setattr("graphviper.graph_tools.map", lambda **kwargs: "map")
    monkeypatch.setattr(
        "graphviper.graph_tools.reduce", lambda *args, **kwargs: "reduce"
    )
    monkeypatch.setattr(
        "graphviper.graph_tools.generate_dask_workflow", lambda graph: graph
    )
    monkeypatch.setattr("dask.compute", lambda graph: (leaf,))

    result, timings = compute_continuum_imaging_weight_degrid_graph(
        ps_xdt={},
        node_task_data_mapping=[{}],
        input_params={"global_weighting_xds": xr.Dataset()},
        disk_chunk_sizes={},
        processing_set_data_group_name="base",
        monitor_resources_seconds=1,
        task_priorities={},
    )

    assert result["weight_cache_mapping"] == {0: {"partition": "weights"}}
    assert "T_compute_imaging_weight_degrid_graph" in timings


def test_global_weight_preparation_builds_factors_and_returns_all_tasks(monkeypatch):
    """Two global weighting graphs produce collapsed Briggs factors and caches."""
    import importlib

    module = importlib.import_module(
        "astroviper.distributed_applications.imaging.image_continuum_single_field"
    )
    leaf = _weight_density([1.05e9])
    leaf["weight_density"].attrs.update(
        continuum_frequency_collapsed=True,
        n_input_frequency_channels=2,
    )
    graph_result = {"weight_density": leaf["weight_density"]}
    monkeypatch.setattr("graphviper.graph_tools.map", lambda **kwargs: "map")
    monkeypatch.setattr(
        "graphviper.graph_tools.reduce", lambda *args, **kwargs: "reduce"
    )
    monkeypatch.setattr(
        "graphviper.graph_tools.generate_dask_workflow", lambda graph: graph
    )
    monkeypatch.setattr("dask.compute", lambda graph: (graph_result,))
    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.briggs_weighting.calculate_briggs_params",
        lambda density, weights, params: np.ones((2, 1, 1)),
    )
    degrid_calls = []

    def fake_degrid(**kwargs):
        degrid_calls.append(kwargs)
        return {"weight_cache_mapping": {0: {}, 1: {}}}, {"T_degrid": 1.0}

    monkeypatch.setattr(
        module,
        "compute_continuum_imaging_weight_degrid_graph",
        fake_degrid,
    )
    result, timings = prepare_continuum_imaging_weights_global(
        ps_xdt={},
        node_task_data_mapping=[{}, {}],
        input_params={"imaging_weights_params": {"weighting": "briggs", "robust": 0.5}},
        disk_chunk_sizes={},
        processing_set_data_group_name="base",
        monitor_resources_seconds=1,
        task_priorities={},
    )
    assert set(result["weight_cache_mapping"]) == {0, 1}
    assert timings["T_degrid"] == 1.0
    factors = degrid_calls[0]["input_params"]["global_weighting_xds"]["BRIGGS_FACTORS"]
    assert factors.shape == (2, 1, 1)


def _tw_hydra_image_params(processing_set, overrides=None):
    """Build a compact continuum image geometry from TW Hydra coordinates."""
    field_xds = processing_set.xr_ps.get_combined_field_and_source_xds()
    phase_direction = field_xds.FIELD_PHASE_CENTER_DIRECTION.sel(
        field_name=field_xds.attrs["center_field_name"]
    )
    frequency = np.asarray(processing_set.xr_ps.get_freq_axis().values)
    reference_frequency = float(np.mean(frequency))
    image_params = {
        "image_size": [64, 64],
        "cell_size": np.array([-0.2, 0.2]) * np.pi / (180 * 3600),
        "phase_direction": phase_direction.values,
        "frequency_coords": frequency,
        "polarization_coords": ["I", "Q"],
        "time_coords": [0],
        "fft_padding": 1.2,
        "n_taylor_terms": 2,
        "reference_frequency": reference_frequency,
    }
    image_params.update(overrides or {})
    return image_params


def _run_tw_hydra_continuum(
    store,
    output_store,
    processing_set,
    n_chunks,
    continuum_mode,
    weighting,
    *,
    deconvolver="mtmfs",
    resolve_options=None,
    exact_depth=False,
    mvc_model_update_approximation="local_beam_moments",
    cycle_control_params=None,
    image_param_overrides=None,
    image_params=None,
    restore=False,
    restoration_output="primary_beam_corrected",
    restoring_beam=None,
    primary_beam_params=None,
    single_precision_image=False,
    io_engine="xradio",
    output_image_format="zarr",
    disk_chunk_sizes=None,
    image_sharding=None,
    image_chunking=None,
    compressor=None,
    reduce_mode="tree",
    reduce_n_batch=2,
    cache_directory=None,
    weight_memory_mode="in_memory",
    visibility_memory_mode="recompute",
    wideband_primary_beam_memory_mode="recompute",
    write_visibility_model_to_ps=False,
    clear_cache=True,
    scheduler="synchronous",
    processing_set_data_group_name="base",
    fft_backend="pyfftw",
    image_data_variables_keep=(
        "sky_model",
        "sky_residual",
        "point_spread_function",
        "primary_beam",
        "beam_fit_params_point_spread_function",
    ),
):
    """Run one public distributed continuum configuration on TW Hydra."""
    if cycle_control_params is None:
        cycle_control_params = {
            "max_iter": 1,
            "max_cycles": 0,
            "threshold": 1.0e30,
            "gain": 0.1,
            "psf_sidelobe_factor": 1.5,
            "max_iter_per_cycle": 1,
            "min_psf_fraction": 0.05,
            "max_psf_fraction": 0.8,
        }
    with dask.config.set(scheduler=scheduler):
        result = image_continuum_single_field(
            ps_store=str(store),
            image_store=str(output_store),
            image_params=(
                _tw_hydra_image_params(processing_set, image_param_overrides)
                if image_params is None
                else image_params
            ),
            imaging_weights_params=weighting,
            cycle_control_params=cycle_control_params,
            gridder="anti_alias",
            deconvolver=deconvolver,
            resolve_deconvolver_params=resolve_options,
            exact_residual_stopping=exact_depth,
            restore=restore,
            restoration_output=restoration_output,
            restoring_beam=restoring_beam,
            primary_beam_params=primary_beam_params,
            continuum_mode=continuum_mode,
            mvc_model_update_approximation=mvc_model_update_approximation,
            scan_intents=["OBSERVE_TARGET#ON_SOURCE"],
            **(
                {}
                if image_data_variables_keep is None
                else {
                    "image_data_variables_keep": list(image_data_variables_keep),
                }
            ),
            processing_set_data_group_name=processing_set_data_group_name,
            single_precision_image=single_precision_image,
            processing_function_threads=1,
            fft_backend=fft_backend,
            n_mapping_parallelism={"frequency": n_chunks},
            overwrite=True,
            memory_mode="in_memory",
            **(
                {}
                if weight_memory_mode is None
                else {"weight_memory_mode": weight_memory_mode}
            ),
            visibility_memory_mode=visibility_memory_mode,
            wideband_primary_beam_memory_mode=wideband_primary_beam_memory_mode,
            cache_directory=cache_directory,
            write_visibility_model_to_ps=write_visibility_model_to_ps,
            clear_cache=clear_cache,
            io_engine=io_engine,
            output_image_format=output_image_format,
            disk_chunk_sizes=disk_chunk_sizes,
            image_sharding=image_sharding,
            image_chunking=image_chunking,
            compressor=compressor,
            vizualize_graph=False,
            compute_backend="dask",
            reduce_mode=reduce_mode,
            reduce_n_batch=reduce_n_batch,
        )
    if output_image_format == "fits":
        return result, None
    return result, xr.open_zarr(output_store)


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize("existing_output", [False, True])
@pytest.mark.parametrize("invalid_beam", ["vla_override", "unknown_aperture"])
def test_beam_configuration_rejection_precedes_weight_scan_and_output(
    tmp_path, wideband_store, monkeypatch, continuum_mode, existing_output, invalid_beam
):
    """Reject a cube-incompatible beam configuration before imaging preflight."""
    processing_set = open_processing_set(str(wideband_store))

    if invalid_beam == "vla_override":
        params = {"telescope": "vla", "effective_dish_diameter": 25.0}
        message = "do not accept dish/blockage overrides"
    else:
        params = None
        antenna = xr.Dataset(
            {"ANTENNA_DISH_DIAMETER": ("antenna_name", [15.0])},
            attrs={"overall_telescope_name": "ALMA"},
        )
        monkeypatch.setattr(
            type(processing_set.xr_ps), "get_combined_antenna_xds", lambda self: antenna
        )
        message = "15.0 m antennas of telescope 'ALMA'"

    def unexpected_weight_scan(*args, **kwargs):
        raise AssertionError("Weight preflight ran before the beam metadata check")

    monkeypatch.setattr(
        "astroviper.node_tasks.imaging.config_check.preflight_imaging_inputs",
        unexpected_weight_scan,
    )
    output = tmp_path / "unsupported_beam.img.zarr"
    if existing_output:
        output.mkdir()
        (output / "marker").write_text("keep existing output")
    with pytest.raises(ValueError, match=message):
        _run_tw_hydra_continuum(
            wideband_store,
            output,
            processing_set,
            1,
            continuum_mode,
            {"weighting": "natural"},
            primary_beam_params=params,
        )
    if existing_output:
        assert list(output.iterdir()) == [output / "marker"]
        assert (output / "marker").read_text() == "keep existing output"
    else:
        assert not output.exists()


def test_tw_hydra_mvc_local_beam_moments_are_frequency_partition_invariant(
    tmp_path,
    tw_hydra_store,
):
    """Reduced local-beam moments are partition invariant and reused in later cycles."""
    processing_set = open_processing_set(str(tw_hydra_store))
    images = []
    for n_chunks in (1, 2):
        result, image = _run_tw_hydra_continuum(
            tw_hydra_store,
            tmp_path / f"mvc_local_beam_moments_{n_chunks}_chunks.img.zarr",
            processing_set,
            n_chunks,
            "mvc",
            {"weighting": "natural", "weighting_scope": "local"},
            deconvolver="mtmfs",
            mvc_model_update_approximation="local_beam_moments",
            cycle_control_params={
                "max_iter": 2,
                "max_cycles": 2,
                "threshold": 0.0,
                "gain": 0.1,
                "psf_sidelobe_factor": 1.5,
                "max_iter_per_cycle": 1,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
            },
        )
        assert set(MVC_LOCAL_BEAM_STATIC_VARIABLES) <= set(result["static_xds"])
        assert not set(MVC_LOCAL_BEAM_STATIC_VARIABLES) & set(image.data_vars)
        images.append(image)

    for variable in (
        "SKY_RESIDUAL",
        "POINT_SPREAD_FUNCTION",
        "PRIMARY_BEAM",
    ):
        xr.testing.assert_allclose(images[0][variable], images[1][variable])


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize("exact_depth", [False, True])
def test_tw_hydra_resolve_posterior(
    tmp_path, tw_hydra_store, continuum_mode, exact_depth
):
    pytest.importorskip("jubik.instruments.resolve.fast_deconvolution")
    ps = open_processing_set(str(tw_hydra_store))
    result, disk = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / "resolve.img.zarr",
        ps,
        2,
        continuum_mode,
        {"weighting": "natural", "weighting_scope": "local"},
        deconvolver="resolve",
        exact_depth=exact_depth,
        resolve_options={
            "residual_tolerance": 1e6,
            "n_vi_iterations": 1,
            "maxiter": 2,
            "cg_maxiter": 2,
            "n_samples": 1,
        },
        image_param_overrides={"n_taylor_terms": 1},
        image_data_variables_keep=["sky_model"],
        cycle_control_params={
            "max_cycles": 2,
            "max_iter": 5,
            "threshold": 0.0,
            "gain": 0.1,
            "psf_sidelobe_factor": 1.5,
            "min_psf_fraction": 0.05,
            "max_psf_fraction": 0.8,
            "max_iter_per_cycle": 2,
        },
    )
    if exact_depth:
        assert result["deconvolver_state"].major_cycle == 2
        assert len(result["exact_residual_history"]) == 3
        assert result["image"].attrs["resolve_deconvolution"]["operator_cache_hit"]
    else:
        from astroviper.processing_functions.imaging.utils.cycle_control import (
            IMAGING_ALGORITHM,
        )

        assert result["stopcode"].imaging == IMAGING_ALGORITHM
        assert result["deconvolver_state"].major_cycle == 1
        assert result["cycle_control_state"]["max_iter_remaining"].min() > 0
    assert (
        disk.SKY_POSTERIOR_MEAN.dims
        == disk.SKY_POSTERIOR_STD.dims
        == disk.SKY_MODEL.dims
    )
    for product in (disk.SKY_POSTERIOR_MEAN, disk.SKY_POSTERIOR_STD):
        assert product.attrs["sky_convention"] == "flat_sky"
    np.testing.assert_allclose(
        disk.SKY_POSTERIOR_MEAN.sel(polarization="I").values.squeeze(),
        result["deconvolver_state"].previous_mean,
    )
    np.testing.assert_allclose(disk.SKY_MODEL, disk.SKY_POSTERIOR_MEAN)
    assert disk.SKY_POSTERIOR_STD.notnull().all()


def test_resolve_stops_on_dirty_image_at_requested_depth(tmp_path, tw_hydra_store):
    ps = open_processing_set(str(tw_hydra_store))
    result, disk = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / "dirty.img.zarr",
        ps,
        1,
        "mfs",
        {"weighting": "natural", "weighting_scope": "local"},
        deconvolver="resolve",
        resolve_options={},
        exact_depth=True,
        image_param_overrides={"n_taylor_terms": 1},
    )
    assert result["deconvolver_state"] is None
    assert result["exact_residual_stopping"]["threshold_reached"]
    assert not result["exact_residual_history"][0]["minor_cycle_executed"]
    assert not disk.SKY_MODEL.any()


@pytest.mark.parametrize("explicit_model", [False, True])
def test_mvc_approximations_share_primary_beam(
    tmp_path, wideband_store, explicit_model
):
    """Either cube-style spelling reaches both MVC paths, including recomputation."""
    processing_set = open_processing_set(str(wideband_store))
    beam_params = (
        {"beam_model": read_beam_polynomial_coefficients("EVLA_")}
        if explicit_model
        else {"telescope": "vla"}
    )
    images = []
    for approximation in ("channel_psf", "local_beam_moments"):
        _, image = _run_tw_hydra_continuum(
            wideband_store,
            tmp_path / f"{approximation}.img.zarr",
            processing_set,
            2,
            "mvc",
            {"weighting": "natural"},
            mvc_model_update_approximation=approximation,
            primary_beam_params=beam_params,
            image_param_overrides={
                "cell_size": np.deg2rad(np.array([-8.0, 8.0]) / 3600),
            },
            cycle_control_params={
                "max_iter": 2,
                "max_cycles": 2,
                "threshold": 0.0,
                "gain": 0.1,
                "psf_sidelobe_factor": 1.5,
                "max_iter_per_cycle": 1,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
            },
            restore=True,
        )
        images.append(image)

    np.testing.assert_array_equal(images[0].PRIMARY_BEAM, images[1].PRIMARY_BEAM)
    assert np.nanmax(images[0].PRIMARY_BEAM) > 0


def test_tw_hydra_default_output_keeps_nonzero_model(tmp_path, tw_hydra_store):
    """A default deconvolution run persists its accumulated sky model."""
    processing_set = open_processing_set(str(tw_hydra_store))
    _, image = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / "default_keep.img.zarr",
        processing_set,
        2,
        "mfs",
        {"weighting": "natural", "weighting_scope": "local"},
        cycle_control_params={
            "max_iter": 5,
            "max_cycles": 2,
            "threshold": 0.0,
            "gain": 0.1,
            "psf_sidelobe_factor": 1.5,
            "max_iter_per_cycle": 2,
            "min_psf_fraction": 0.05,
            "max_psf_fraction": 0.8,
        },
        image_data_variables_keep=None,
    )

    assert "SKY_MODEL" in image
    assert np.nanmax(np.abs(image.SKY_MODEL.values)) > 0.0


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_tw_hydra_primary_beam_keeps_reference_frequency_through_cycles(
    tmp_path,
    tw_hydra_store,
    continuum_mode,
):
    """Written MFS and MVC beams retain the Taylor reference frequency."""
    processing_set = open_processing_set(str(tw_hydra_store))
    image_params = _tw_hydra_image_params(processing_set)
    _, image = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / f"{continuum_mode}_primary_beam_frequency.img.zarr",
        processing_set,
        2,
        continuum_mode,
        {"weighting": "natural", "weighting_scope": "local"},
        image_params=image_params,
        cycle_control_params={
            "max_iter": 2,
            "max_cycles": 2,
            "threshold": 0.0,
            "gain": 0.1,
            "psf_sidelobe_factor": 1.5,
            "max_iter_per_cycle": 1,
            "min_psf_fraction": 0.05,
            "max_psf_fraction": 0.8,
        },
    )

    assert "frequency_polynomial" in image.PRIMARY_BEAM.coords
    assert (
        image.frequency_polynomial.attrs["reference_frequency"]["data"]
        == image_params["reference_frequency"]
    )


def test_task_primary_beam_mapping_contains_only_each_local_dataset():
    """In-memory MVC graph inputs contain one PB partition, not the full cache."""
    mapping = {
        0: {"task_coords": {"frequency": {"data": np.array([1.0])}}},
        1: {"task_coords": {"frequency": {"data": np.array([2.0])}}},
    }
    beams = {
        0: xr.Dataset({"PRIMARY_BEAM": ("frequency", [10.0])}),
        1: xr.Dataset({"PRIMARY_BEAM": ("frequency", [20.0])}),
    }

    actual = mapping_with_task_caches(mapping, beams, "wideband_primary_beam")

    assert actual[0]["primary_beam_xds"] is beams[0]
    assert actual[1]["primary_beam_xds"] is beams[1]
    assert "primary_beam_xds" not in mapping[0]
    assert "pb_cache_mapping" not in actual[0]


def test_task_primary_beam_mapping_rejects_incomplete_cache():
    """A missing task PB fails before constructing an invalid distributed graph."""
    with pytest.raises(ValueError, match="does not match the continuum tasks"):
        mapping_with_task_caches(
            {0: {}, 1: {}}, {0: xr.Dataset()}, "wideband_primary_beam"
        )


@pytest.mark.parametrize("wideband_primary_beam_memory_mode", ["in_place", "in_memory"])
def test_removed_primary_beam_cache_policies_are_rejected(
    wideband_primary_beam_memory_mode,
):
    from astroviper.processing_functions.imaging.config_check import (
        CONTINUUM_SINGLE_FIELD,
        check_driver_workflow,
    )

    with pytest.raises(ValueError, match="wideband_primary_beam_memory_mode"):
        check_driver_workflow(
            {"wideband_primary_beam_memory_mode": wideband_primary_beam_memory_mode},
            mode=CONTINUUM_SINGLE_FIELD,
        )


def test_mfs_also_rejects_removed_primary_beam_cache_policy():
    from astroviper.processing_functions.imaging.config_check import (
        CONTINUUM_SINGLE_FIELD,
        check_driver_workflow,
    )

    with pytest.raises(ValueError, match="wideband_primary_beam_memory_mode"):
        check_driver_workflow(
            {"continuum_mode": "mfs", "wideband_primary_beam_memory_mode": "in_place"},
            mode=CONTINUUM_SINGLE_FIELD,
        )


def _store_snapshot(store, parse_metadata=False):
    """Return every file of a Zarr v2 store, keyed by its relative path.

    With ``parse_metadata`` the metadata files are parsed, and consolidated
    metadata is reduced to the entries it lists: consolidating rewrites them
    in zarr's own JSON layout.
    """
    snapshot = {}
    for path in sorted(Path(store).rglob("*")):
        if not path.is_file():
            continue
        content = path.read_bytes()
        if parse_metadata and path.name in (".zattrs", ".zarray", ".zgroup"):
            content = json.loads(content)
        elif parse_metadata and path.name == ".zmetadata":
            content = sorted(json.loads(content)["metadata"])
        snapshot[str(path.relative_to(store))] = content
    return snapshot


@pytest.mark.parametrize(
    ("continuum_mode", "weighting"),
    [
        pytest.param(
            "mfs",
            {"weighting": "natural", "weighting_scope": "local"},
            id="mfs-local",
        ),
        pytest.param(
            "mfs",
            {
                "weighting": "briggs",
                "robust": 0.5,
                "weighting_scope": "global",
                "casa_weighting_implementation": True,
            },
            id="mfs-global",
        ),
        pytest.param(
            "mvc",
            {"weighting": "natural", "weighting_scope": "local"},
            id="mvc-local",
        ),
        pytest.param(
            "mvc",
            {
                "weighting": "briggs",
                "robust": 0.5,
                "weighting_scope": "global",
                "casa_weighting_implementation": True,
            },
            id="mvc-global",
        ),
    ],
)
def test_tw_hydra_in_place_weights_match_memory_and_are_cleaned(
    tmp_path, tw_hydra_store, continuum_mode, weighting
):
    """Task-local disk weights reproduce the default and are temporary.

    The default uses the output-store cache and leaves the input Processing Set
    byte for byte unchanged.
    """
    cycle_control_params = {
        "max_iter": 20,
        "max_cycles": 2,
        "threshold": 0.001,
        "gain": 0.1,
        "psf_sidelobe_factor": 1.5,
        "max_iter_per_cycle": 5,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    reference_store = tmp_path / "reference.ps.zarr"
    shutil.copytree(tw_hydra_store, reference_store)
    reference_files = _store_snapshot(reference_store)
    reference_processing_set = open_processing_set(str(reference_store))
    _, reference = _run_tw_hydra_continuum(
        reference_store,
        tmp_path / "reference.img.zarr",
        reference_processing_set,
        2,
        continuum_mode,
        weighting,
        cycle_control_params=cycle_control_params,
        weight_memory_mode="in_memory",
    )
    assert _store_snapshot(reference_store) == reference_files

    in_place_store = tmp_path / "in_place.ps.zarr"
    shutil.copytree(tw_hydra_store, in_place_store)
    in_place_processing_set = open_processing_set(str(in_place_store))
    _, actual = _run_tw_hydra_continuum(
        in_place_store,
        tmp_path / "in_place.img.zarr",
        in_place_processing_set,
        2,
        continuum_mode,
        weighting,
        cycle_control_params=cycle_control_params,
        weight_memory_mode=None,
    )

    assert np.nanmax(np.abs(reference.SKY_MODEL.values)) > 0.0
    for variable in (
        "SKY_MODEL",
        "SKY_RESIDUAL",
        "POINT_SPREAD_FUNCTION",
        "PRIMARY_BEAM",
    ):
        np.testing.assert_array_equal(actual[variable], reference[variable])

    reopened = open_processing_set(str(in_place_store))
    for _, ms_xdt in reopened.items():
        assert "WEIGHT_IMAGING_CONTINUUM_CACHE" not in ms_xdt.dataset
        assert "weight_imaging" not in ms_xdt.dataset.attrs["data_groups"]["base"]


@pytest.mark.usefixtures("requires_xradio_staged_weight_io")
def test_tw_hydra_processing_set_weights_can_be_retained(tmp_path, tw_hydra_store):
    """Processing Set storage explicitly retains usable weights in the input."""
    in_place_store = tmp_path / "retained.ps.zarr"
    shutil.copytree(tw_hydra_store, in_place_store)
    processing_set = open_processing_set(str(in_place_store))
    _run_tw_hydra_continuum(
        in_place_store,
        tmp_path / "retained.img.zarr",
        processing_set,
        2,
        "mfs",
        {"weighting": "natural", "weighting_scope": "local"},
        weight_memory_mode="in_processing_set",
    )

    reopened = open_processing_set(str(in_place_store))
    for _, ms_xdt in reopened.items():
        cache_name = ms_xdt.dataset.attrs["data_groups"]["base"]["weight_imaging"]
        assert cache_name == "WEIGHT_IMAGING"
        cached_weights = ms_xdt.dataset[cache_name].values
        # Flagged or absent samples may remain NaN, as they do in memory.  The
        # cache is valid when it contains finite, positive imaging weights.
        assert np.isfinite(cached_weights).any()
        assert np.nanmax(cached_weights) > 0.0

    # A later temporary run ignores and leaves explicitly retained weights.
    _run_tw_hydra_continuum(
        in_place_store,
        tmp_path / "rerun.img.zarr",
        reopened,
        2,
        "mfs",
        {"weighting": "natural", "weighting_scope": "local"},
        weight_memory_mode="in_place",
    )
    cleaned = open_processing_set(str(in_place_store))
    for _, ms_xdt in cleaned.items():
        assert "WEIGHT_IMAGING" in ms_xdt.dataset
        assert (
            ms_xdt.dataset.attrs["data_groups"]["base"]["weight_imaging"]
            == "WEIGHT_IMAGING"
        )


@pytest.mark.parametrize(
    ("deconvolver", "error", "message"),
    [
        ("hogbom_many_threads", AssertionError, None),
        ("asp", ValueError, "Continuum asp requires n_taylor_terms=1"),
    ],
)
def test_tw_hydra_refused_deconvolvers_write_nothing(
    tmp_path, tw_hydra_store, deconvolver, error, message
):
    """A deconvolver the continuum model update does not support, and Asp
    with the two Taylor terms of this configuration, are refused before the
    in-place imaging weights or the image store are written."""
    store = tmp_path / "input.ps.zarr"
    shutil.copytree(tw_hydra_store, store)
    files = _store_snapshot(store)
    output_store = tmp_path / "refused.img.zarr"
    with pytest.raises(error, match=message):
        _run_tw_hydra_continuum(
            store,
            output_store,
            open_processing_set(str(store)),
            2,
            "mfs",
            {"weighting": "briggs", "robust": 0.5, "weighting_scope": "global"},
            deconvolver=deconvolver,
            weight_memory_mode="in_place",
        )
    assert _store_snapshot(store) == files
    assert not output_store.exists()


@pytest.mark.parametrize(
    ("weighting", "options", "error", "message"),
    [
        pytest.param(
            {
                "weighting": "briggs_abs",
                "robust": 0.5,
                "briggs_abs_noise": 1.0,
                "weighting_scope": "global",
            },
            {"weight_memory_mode": "in_place"},
            ValueError,
            "briggs_abs requires weighting_scope='local'",
            id="briggs_abs-global",
        ),
        pytest.param(
            {"weighting": "natural", "weighting_scope": "local"},
            {"weight_memory_mode": "cache"},
            AssertionError,  # ToolVIPER rejects values outside the public enum.
            None,
            id="unsupported-weight-mode",
        ),
    ],
)
def test_tw_hydra_refused_weight_requests_write_nothing(
    tmp_path, tw_hydra_store, weighting, options, error, message
):
    """A refused request leaves the input Processing Set byte for byte unchanged."""
    store = tmp_path / "input.ps.zarr"
    shutil.copytree(tw_hydra_store, store)
    files = _store_snapshot(store)
    output_store = tmp_path / "refused.img.zarr"
    with pytest.raises(error, match=message):
        _run_tw_hydra_continuum(
            store,
            output_store,
            open_processing_set(str(store)),
            2,
            "mfs",
            weighting,
            **options,
        )
    assert _store_snapshot(store) == files
    assert not output_store.exists()


@pytest.mark.parametrize(
    "change,error,message",
    [
        pytest.param(
            lambda params: params.pop("reference_frequency"),
            KeyError,
            "'reference_frequency'",
            id="no-reference-frequency",
        ),
        pytest.param(
            lambda params: params.update(reference_frequency=0.0),
            ValueError,
            "strictly positive",
            id="zero-reference-frequency",
        ),
        pytest.param(
            lambda params: params.pop("n_taylor_terms"),
            AssertionError,
            None,
            id="no-n_taylor_terms",
        ),
        pytest.param(
            lambda params: params.update(n_taylor_terms=0),
            ValueError,
            "n_taylor_terms must be positive",
            id="zero-n_taylor_terms",
        ),
        pytest.param(
            lambda params: params.update(n_taylor_terms=2.0),
            TypeError,
            "must be an integer",
            id="non-integer-n_taylor_terms",
        ),
    ],
)
def test_tw_hydra_refused_image_params_write_nothing(
    tmp_path, tw_hydra_store, change, error, message
):
    """Invalid image parameters are refused before anything is written."""
    store = tmp_path / "input.ps.zarr"
    shutil.copytree(tw_hydra_store, store)
    files = _store_snapshot(store)
    output_store = tmp_path / "refused.img.zarr"
    processing_set = open_processing_set(str(store))
    image_params = _tw_hydra_image_params(processing_set)
    change(image_params)
    with pytest.raises(error, match=message):
        _run_tw_hydra_continuum(
            store,
            output_store,
            processing_set,
            2,
            "mfs",
            {"weighting": "natural", "weighting_scope": "local"},
            image_params=image_params,
            weight_memory_mode="in_place",
        )
    assert _store_snapshot(store) == files
    assert not output_store.exists()


def test_tw_hydra_frequency_subset_uses_shared_cube_selection(tmp_path, tw_hydra_store):
    """A continuum frequency subset is imaged through the shared cube mapping."""
    processing_set = open_processing_set(str(tw_hydra_store))
    image_params = _tw_hydra_image_params(processing_set)
    image_params["frequency_coords"] = image_params["frequency_coords"][:2]

    _, image = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / "frequency_subset.img.zarr",
        processing_set,
        2,
        "mfs",
        {"weighting": "natural", "weighting_scope": "local"},
        image_params=image_params,
        weight_memory_mode="in_place",
    )

    assert image.SKY_RESIDUAL.sizes["frequency_polynomial"] == 2
    assert np.isfinite(image.SKY_RESIDUAL.values).all()
    assert np.isfinite(image.POINT_SPREAD_FUNCTION.values).all()


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_tw_hydra_numpy_and_xarray_scalars_give_the_same_images(
    tmp_path, tw_hydra_store, continuum_mode
):
    """A NumPy integer ``n_taylor_terms`` and a NumPy or xarray scalar reference
    frequency are accepted and give the same images as Python numbers."""
    processing_set = open_processing_set(str(tw_hydra_store))
    # Rounded to float32 so that every variant holds the same value.
    reference_frequency = float(
        np.float32(_tw_hydra_image_params(processing_set)["reference_frequency"])
    )
    images = {}
    for name, keys in (
        ("python", {"n_taylor_terms": 2, "reference_frequency": reference_frequency}),
        (
            "numpy",
            {
                "n_taylor_terms": np.int64(2),
                "reference_frequency": np.float32(reference_frequency),
            },
        ),
        (
            "xarray",
            {
                "n_taylor_terms": np.int64(2),
                "reference_frequency": xr.DataArray(reference_frequency),
            },
        ),
    ):
        result, images[name] = _run_tw_hydra_continuum(
            tw_hydra_store,
            tmp_path / f"scalars_{continuum_mode}_{name}.img.zarr",
            processing_set,
            2,
            continuum_mode,
            {"weighting": "natural", "weighting_scope": "local"},
            image_param_overrides=keys,
            cycle_control_params={
                "max_iter": 20,
                "max_cycles": 2,
                "threshold": 0.001,
                "gain": 0.1,
                "psf_sidelobe_factor": 1.5,
                "max_iter_per_cycle": 5,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
            },
        )
        assert result["n_cycles"] == 2
        assert np.nanmax(np.abs(images[name].SKY_MODEL.values)) > 0.0

    for name in ("numpy", "xarray"):
        xr.testing.assert_equal(images[name], images["python"])


@pytest.mark.parametrize(
    "weighting",
    [
        pytest.param({"weighting": "natural", "weighting_scope": "local"}, id="local"),
        pytest.param(
            {"weighting": "briggs", "robust": 0.5, "weighting_scope": "global"},
            id="global",
        ),
    ],
)
def test_tw_hydra_failed_in_place_run_removes_its_weights(
    tmp_path, tw_hydra_store, monkeypatch, weighting
):
    """An error removes the output cache without modifying the input PS."""
    import importlib

    node_module = importlib.import_module(
        "astroviper.node_tasks.imaging.image_continuum_single_field"
    )
    store = tmp_path / "input.ps.zarr"
    shutil.copytree(tw_hydra_store, store)
    contents = _store_snapshot(store, parse_metadata=True)
    write_weights = node_module._write_continuum_weights_in_place

    def write_then_fail(ps_xdt, image_store, io_engine, persisted_imaging_weights=None):
        write_weights(ps_xdt, image_store, io_engine)
        raise RuntimeError("injected failure")

    monkeypatch.setattr(
        node_module,
        "_write_continuum_weights_in_place",
        write_then_fail,
    )
    image_store = tmp_path / "failed.img.zarr"
    with pytest.raises(RuntimeError, match="injected failure"):
        _run_tw_hydra_continuum(
            store,
            image_store,
            open_processing_set(str(store)),
            2,
            "mfs",
            weighting,
            weight_memory_mode="in_place",
        )
    assert _store_snapshot(store, parse_metadata=True) == contents
    image_root = zarr.open_group(str(image_store), mode="r", use_consolidated=False)
    assert "_CONTINUUM_WEIGHT_CACHE" not in image_root


def test_weight_cache_store_checks_every_child_before_writing(tmp_path, tw_hydra_store):
    """A child without the data group is refused before any cache array exists."""
    store = tmp_path / "input.ps.zarr"
    shutil.copytree(tw_hydra_store, store)
    files = _store_snapshot(store)
    processing_set = dict(open_processing_set(str(store)).items())
    processing_set["without_base"] = xr.DataTree(xr.Dataset(attrs={"data_groups": {}}))
    image_store = tmp_path / "image.zarr"
    zarr.open_group(str(image_store), mode="w")
    with pytest.raises(KeyError, match="does not contain data group"):
        _create_continuum_weight_cache_store(
            processing_set,
            str(store),
            str(image_store),
            "base",
            None,
        )
    assert _store_snapshot(store) == files
    assert "_CONTINUUM_WEIGHT_CACHE" not in zarr.open_group(str(image_store), mode="r")


def test_weight_cache_store_is_external_to_the_input(tmp_path, tw_hydra_store):
    """Creating the disk cache changes only the output image store."""
    store = tmp_path / "input.ps.zarr"
    shutil.copytree(tw_hydra_store, store)
    files = _store_snapshot(store, parse_metadata=True)
    processing_set = open_processing_set(str(store))
    image_store = tmp_path / "image.zarr"
    zarr.open_group(str(image_store), mode="w")
    _create_continuum_weight_cache_store(
        processing_set,
        str(store),
        str(image_store),
        "base",
        None,
    )
    assert _store_snapshot(store, parse_metadata=True) == files
    cache = zarr.open_group(str(image_store), mode="r")["_CONTINUUM_WEIGHT_CACHE"]
    assert set(cache.group_keys()) == set(processing_set.children)
    for ms_name in processing_set.children:
        assert "WEIGHT_IMAGING_CONTINUUM_CACHE" in cache[ms_name]


def _flag_one_hand(store):
    """Flag the first correlation of every fourth time in a Processing Set."""
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    for ms_name in list(root.group_keys()):
        flag = root[ms_name]["FLAG"]
        flag_values = np.asarray(flag[:])
        flag_values[::4, :, :, 0] = True
        flag[:] = flag_values


@pytest.mark.parametrize("weight_memory_mode", ["in_memory", "in_place"])
@pytest.mark.parametrize("earlier_run", ["retained", "foreign"])
def test_tw_hydra_rerun_calculates_its_own_weights(
    tmp_path, tw_hydra_store, monkeypatch, earlier_run, weight_memory_mode, request
):
    """Imaging weights registered by an earlier run or another tool are not used.

    The earlier run uses Briggs weighting and explicitly retains its weights,
    or another tool registers the input weights. A natural-weighting rerun over
    two imaging cycles equals the same run on a clean copy with the same flags.
    """
    import toolviper.utils.logger

    if earlier_run == "retained":
        request.getfixturevalue("requires_xradio_staged_weight_io")

    cycle_control_params = {
        "max_iter": 20,
        "max_cycles": 2,
        "threshold": 0.001,
        "gain": 0.1,
        "psf_sidelobe_factor": 1.5,
        "max_iter_per_cycle": 5,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    natural = {"weighting": "natural", "weighting_scope": "local"}
    briggs = {"weighting": "briggs", "robust": -2.0, "weighting_scope": "local"}
    registered_name = (
        "WEIGHT_IMAGING_FOREIGN" if earlier_run == "foreign" else "WEIGHT_IMAGING"
    )

    reference_store = tmp_path / "reference.ps.zarr"
    shutil.copytree(tw_hydra_store, reference_store)
    if earlier_run == "foreign":
        _flag_one_hand(reference_store)
    _, reference = _run_tw_hydra_continuum(
        reference_store,
        tmp_path / "reference.img.zarr",
        open_processing_set(str(reference_store)),
        2,
        "mfs",
        natural,
        cycle_control_params=cycle_control_params,
        weight_memory_mode=weight_memory_mode,
    )

    store = tmp_path / "input.ps.zarr"
    shutil.copytree(tw_hydra_store, store)
    if earlier_run == "retained":
        _, earlier = _run_tw_hydra_continuum(
            store,
            tmp_path / "earlier.img.zarr",
            open_processing_set(str(store)),
            2,
            "mfs",
            briggs,
            weight_memory_mode="in_processing_set",
        )
        assert not np.array_equal(
            earlier.POINT_SPREAD_FUNCTION.values,
            reference.POINT_SPREAD_FUNCTION.values,
            equal_nan=True,
        )
    else:
        _flag_one_hand(store)
        root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
        for ms_name in list(root.group_keys()):
            ms_group = zarr.open_group(
                root.store, path=ms_name, mode="r+", use_consolidated=False
            )
            ms_group.create_array(
                registered_name,
                data=np.where(ms_group["FLAG"][:], np.nan, ms_group["WEIGHT"][:]),
                attributes=dict(ms_group["WEIGHT"].attrs),
            )
            data_groups = ms_group.attrs["data_groups"]
            ms_group.attrs["data_groups"] = {
                **data_groups,
                "base": {**data_groups["base"], "weight_imaging": registered_name},
            }
            zarr.consolidate_metadata(str(store), path=ms_name)
        zarr.consolidate_metadata(str(store))
    for _, ms_xdt in open_processing_set(str(store)).items():
        data_group = ms_xdt.dataset.attrs["data_groups"]["base"]
        assert data_group["weight_imaging"] == registered_name
    files = _store_snapshot(store, parse_metadata=weight_memory_mode == "in_place")

    warnings = []
    monkeypatch.setattr(
        toolviper.utils.logger,
        "warning",
        lambda message, *args, **kwargs: warnings.append(message),
    )
    _, actual = _run_tw_hydra_continuum(
        store,
        tmp_path / "rerun.img.zarr",
        open_processing_set(str(store)),
        2,
        "mfs",
        natural,
        cycle_control_params=cycle_control_params,
        weight_memory_mode=weight_memory_mode,
    )

    assert np.nanmax(np.abs(reference.SKY_MODEL.values)) > 0.0
    for variable in (
        "SKY_MODEL",
        "SKY_RESIDUAL",
        "POINT_SPREAD_FUNCTION",
        "PRIMARY_BEAM",
    ):
        np.testing.assert_array_equal(actual[variable], reference[variable])
    assert any(registered_name in message for message in warnings)
    if weight_memory_mode == "in_memory":
        assert _store_snapshot(store) == files
    elif earlier_run == "foreign":
        # The foreign array and registration are untouched.
        assert _store_snapshot(store, parse_metadata=True) == files
    else:
        assert _store_snapshot(store, parse_metadata=True) == files


@pytest.mark.parametrize(
    ("continuum_mode", "weighting"),
    [
        pytest.param(
            "mfs",
            {"weighting": "natural", "weighting_scope": "local"},
            id="mfs-natural-local",
        ),
        pytest.param(
            "mvc",
            {"weighting": "natural", "weighting_scope": "local"},
            id="mvc-natural-local",
        ),
        pytest.param(
            "mfs",
            {
                "weighting": "briggs",
                "robust": 0.5,
                "weighting_scope": "global",
                "casa_weighting_implementation": True,
            },
            id="mfs-briggs-global-casa",
        ),
        pytest.param(
            "mfs",
            {
                "weighting": "briggs",
                "robust": 0.5,
                "weighting_scope": "global",
                "casa_weighting_implementation": False,
            },
            id="mfs-briggs-global-proper",
        ),
    ],
)
def test_tw_hydra_distributed_continuum_is_partition_invariant(
    tmp_path, tw_hydra_store, continuum_mode, weighting
):
    """Real TW Hydra data give equivalent products with one and five leaves."""
    processing_set = open_processing_set(str(tw_hydra_store))
    _, one_chunk = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / f"tw_hydra_{continuum_mode}_one.img.zarr",
        processing_set,
        1,
        continuum_mode,
        weighting,
    )
    _, five_chunks = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / f"tw_hydra_{continuum_mode}_five.img.zarr",
        processing_set,
        5,
        continuum_mode,
        weighting,
    )

    assert five_chunks.SKY_RESIDUAL.sizes["frequency_polynomial"] == 2
    assert five_chunks.POINT_SPREAD_FUNCTION.sizes["frequency_polynomial_moment"] == 3
    assert five_chunks.PRIMARY_BEAM.sizes["frequency_polynomial"] == 2
    variables = ["SKY_RESIDUAL", "POINT_SPREAD_FUNCTION", "PRIMARY_BEAM"]
    if continuum_mode == "mvc":
        assert five_chunks.PRIMARY_BEAM.dims == (
            "time",
            "frequency_polynomial",
            "polarization",
            "l",
            "m",
        )
        assert five_chunks.PRIMARY_BEAM.sizes["frequency_polynomial"] == 2
        variables.append("PRIMARY_BEAM")
    for variable in variables:
        actual = np.asarray(five_chunks[variable].values)
        reference = np.asarray(one_chunk[variable].values)
        assert actual.shape == reference.shape
        assert np.array_equal(np.isfinite(actual), np.isfinite(reference))
        denominator = np.nanmax(np.abs(reference))
        difference = np.nanmax(np.abs(actual - reference))
        relative_difference = difference / denominator if denominator else difference
        assert relative_difference < TW_HYDRA_RELATIVE_TOLERANCE


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_tw_hydra_cleaning_runs_later_imaging_cycles_and_builds_a_model(
    tmp_path, tw_hydra_store, continuum_mode
):
    """A per-cycle cap exercises prediction and cached later-cycle state."""
    processing_set = open_processing_set(str(tw_hydra_store))
    result, image = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / f"tw_hydra_{continuum_mode}_clean.img.zarr",
        processing_set,
        2,
        continuum_mode,
        {"weighting": "natural", "weighting_scope": "local"},
        cycle_control_params={
            "max_iter": 20,
            "max_cycles": 2,
            "threshold": 0.001,
            "gain": 0.1,
            "psf_sidelobe_factor": 1.5,
            "max_iter_per_cycle": 5,
            "min_psf_fraction": 0.05,
            "max_psf_fraction": 0.8,
        },
    )

    assert result["n_cycles"] == 2
    expected_final_graphs = 1
    assert (
        len(result["timing_graphs"]) == result["n_cycles"] + 1 + expected_final_graphs
    )
    assert result["timing_graphs"][0]["stage"].startswith("imaging cycle 1")
    assert result["timing_graphs"][-1 - expected_final_graphs]["stage"] == (
        "final residual"
    )
    assert result["timing_graphs"][-1]["stage"] == "finalization"
    assert result["timing_graphs"][-1]["stage_kind"] == "final"
    assert result["timing_graphs"][-1]["includes_restoration"] is False
    assert "timing_finalization" in result["timing_graphs"][-1]
    assert "timing_node_tasks" not in result["timing_graphs"][-1]
    assert result["timing_distributed_application"]["T_get_compute_resources"] >= 0
    assert result["compute_resources"]["compute_backend"] == "dask"
    assert result["compute_resources"]["scheduler"] == "synchronous"
    assert result["compute_resources"]["processing_function_threads"] == 1
    assert np.nanmax(np.abs(image.SKY_MODEL.values)) > 0.0
    assert np.isfinite(image.SKY_RESIDUAL.values).all()
    assert np.isfinite(image.SKY_MODEL.values).all()


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_tw_hydra_native_mtmfs_matches_reduction_and_visibility_cache_modes(
    tmp_path, tw_hydra_store, continuum_mode
):
    """Native MT-MFS survives later cycles across distributed execution modes."""
    processing_set = open_processing_set(str(tw_hydra_store))
    cycle_control_params = {
        "max_iter": 2,
        "max_cycles": 2,
        "threshold": 0.0,
        "gain": 0.1,
        "psf_sidelobe_factor": 1.5,
        "max_iter_per_cycle": 1,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
        "scales": [0.0],
        "small_scale_bias": 0.0,
        "mask_threshold": 0.9,
    }
    common = {
        "deconvolver": "mtmfs",
        "cycle_control_params": cycle_control_params,
    }
    reference_result, reference = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / f"native_mtmfs_{continuum_mode}_tree_recompute.img.zarr",
        processing_set,
        2,
        continuum_mode,
        {"weighting": "natural", "weighting_scope": "local"},
        reduce_mode="tree",
        visibility_memory_mode="recompute",
        **common,
    )
    cached_result, cached = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / f"native_mtmfs_{continuum_mode}_single_cached.img.zarr",
        processing_set,
        2,
        continuum_mode,
        {"weighting": "natural", "weighting_scope": "local"},
        reduce_mode="single_node",
        visibility_memory_mode="in_memory",
        **common,
    )

    for result, image in (
        (reference_result, reference),
        (cached_result, cached),
    ):
        assert result["n_cycles"] == 2
        assert result["cycle_control_state"]["cycles_done"] == 2
        assert result["cycle_control_state"]["total_iter_done"] > 0
        assert result["deconvolution"]
        assert image.SKY_MODEL.sizes["frequency_polynomial"] == 2
        assert np.nanmax(np.abs(image.SKY_MODEL.isel(frequency_polynomial=0))) > 0.0
        assert np.nanmax(np.abs(image.SKY_MODEL.isel(frequency_polynomial=1))) > 0.0
        for fields in result["deconvolution"].values():
            assert np.isfinite(fields["hessian_condition_number"]).all()
            np.testing.assert_array_equal(fields["scales"], [0.0])

    for variable in (
        "SKY_MODEL",
        "SKY_RESIDUAL",
        "POINT_SPREAD_FUNCTION",
        "PRIMARY_BEAM",
    ):
        np.testing.assert_allclose(
            cached[variable],
            reference[variable],
            rtol=TW_HYDRA_RELATIVE_TOLERANCE,
            atol=1.0e-12,
            equal_nan=True,
        )


@pytest.mark.parametrize("reduce_mode", ["tree", "tree_n"])
def test_tw_hydra_single_task_mvc_in_memory_cache_matches_recompute(
    tmp_path,
    tw_hydra_store,
    reduce_mode,
):
    """One-leaf MVC graphs retain their task-local observed visibility grid."""
    processing_set = open_processing_set(str(tw_hydra_store))
    cycle_control_params = {
        "max_iter": 2,
        "max_cycles": 2,
        "threshold": 0.0,
        "gain": 0.1,
        "psf_sidelobe_factor": 1.5,
        "max_iter_per_cycle": 1,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    common = {
        "cycle_control_params": cycle_control_params,
        "reduce_mode": reduce_mode,
    }
    reference_result, reference = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / f"mvc_single_{reduce_mode}_recompute.img.zarr",
        processing_set,
        1,
        "mvc",
        {"weighting": "natural", "weighting_scope": "local"},
        visibility_memory_mode="recompute",
        **common,
    )
    cached_result, cached = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / f"mvc_single_{reduce_mode}_in_memory.img.zarr",
        processing_set,
        1,
        "mvc",
        {"weighting": "natural", "weighting_scope": "local"},
        visibility_memory_mode="in_memory",
        **common,
    )

    assert cached_result["n_cycles"] == reference_result["n_cycles"]
    for variable in (
        "SKY_MODEL",
        "SKY_RESIDUAL",
        "POINT_SPREAD_FUNCTION",
        "PRIMARY_BEAM",
    ):
        np.testing.assert_allclose(
            cached[variable],
            reference[variable],
            rtol=TW_HYDRA_RELATIVE_TOLERANCE,
            atol=1.0e-12,
            equal_nan=True,
        )


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize(
    "weighting",
    [
        pytest.param(
            {"weighting": "natural", "weighting_scope": "local"},
            id="natural-local",
        ),
        pytest.param(
            {
                "weighting": "briggs",
                "robust": 0.5,
                "weighting_scope": "global",
                "casa_weighting_implementation": True,
            },
            id="briggs-global",
        ),
    ],
)
def test_tw_hydra_cached_visibility_grids_match_recomputed_residuals(
    tmp_path,
    tw_hydra_store,
    weighting,
    continuum_mode,
):
    """Cached GWVobs reproduces visibility-domain subtraction through CLEAN."""
    processing_set = open_processing_set(str(tw_hydra_store))
    cycle_control_params = {
        "max_iter": 20,
        "max_cycles": 2,
        "threshold": 0.001,
        "gain": 0.1,
        "psf_sidelobe_factor": 1.5,
        "max_iter_per_cycle": 5,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    reference_result, reference = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path
        / f"visibility_{continuum_mode}_{weighting['weighting']}_recompute.img.zarr",
        processing_set,
        2,
        continuum_mode,
        weighting,
        cycle_control_params=cycle_control_params,
        visibility_memory_mode="recompute",
    )
    for cache_mode in ("in_memory", "in_place"):
        output_store = (
            tmp_path
            / f"visibility_{continuum_mode}_{weighting['weighting']}_{cache_mode}.img.zarr"
        )
        cached_result, cached = _run_tw_hydra_continuum(
            tw_hydra_store,
            output_store,
            processing_set,
            2,
            continuum_mode,
            weighting,
            cycle_control_params=cycle_control_params,
            visibility_memory_mode=cache_mode,
        )

        assert cached_result["n_cycles"] == reference_result["n_cycles"]
        for variable in (
            "SKY_MODEL",
            "SKY_RESIDUAL",
            "POINT_SPREAD_FUNCTION",
            "PRIMARY_BEAM",
        ):
            np.testing.assert_allclose(
                cached[variable],
                reference[variable],
                rtol=TW_HYDRA_RELATIVE_TOLERANCE,
                atol=1.0e-12,
                equal_nan=True,
            )

        cache_group = (
            "_MFS_VISIBILITY_GRID_CACHE"
            if continuum_mode == "mfs"
            else "_MVC_VISIBILITY_GRID_CACHE"
        )
        assert cache_group not in zarr.open_group(output_store)


@pytest.mark.parametrize("visibility_memory_mode", ["recompute", "in_memory"])
@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_tw_hydra_corrected_data_group_matches_base(
    tmp_path, tw_hydra_corrected_store, continuum_mode, visibility_memory_mode
):
    """Imaging a copy of ``base`` as ``corrected`` gives bitwise equal products.

    Regression: model prediction degridded against the ``base`` group, which
    the loader drops when another group is imaged, so the first residual
    update after a model update failed with ``Data group base not found``.
    """
    processing_set = open_processing_set(str(tw_hydra_corrected_store))
    images = {}
    for data_group_name in ("base", "corrected"):
        result, images[data_group_name] = _run_tw_hydra_continuum(
            tw_hydra_corrected_store,
            tmp_path / f"{data_group_name}.img.zarr",
            processing_set,
            2,
            continuum_mode,
            {"weighting": "natural", "weighting_scope": "local"},
            cycle_control_params={
                "max_iter": 20,
                "max_cycles": 2,
                "threshold": 0.001,
                "gain": 0.1,
                "psf_sidelobe_factor": 1.5,
                "max_iter_per_cycle": 5,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
            },
            visibility_memory_mode=visibility_memory_mode,
            processing_set_data_group_name=data_group_name,
        )
        assert result["n_cycles"] == 2
        assert np.nanmax(np.abs(images[data_group_name].SKY_MODEL.values)) > 0.0

    for variable in (
        "SKY_MODEL",
        "SKY_RESIDUAL",
        "POINT_SPREAD_FUNCTION",
        "PRIMARY_BEAM",
    ):
        expected = images["base"][variable].values
        actual = images["corrected"][variable].values
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype
        assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("wideband_primary_beam_memory_mode", ["recompute"])
def test_tw_hydra_widebandpb_modes_preserve_later_mvc_imaging_cycles(
    tmp_path, tw_hydra_store, wideband_primary_beam_memory_mode
):
    """Both low-memory PB policies reproduce MVC prediction after real CLEAN."""
    processing_set = open_processing_set(str(tw_hydra_store))
    cycle_control_params = {
        "max_iter": 20,
        "max_cycles": 2,
        "threshold": 0.001,
        "gain": 0.1,
        "psf_sidelobe_factor": 1.5,
        "max_iter_per_cycle": -1,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    _, reference = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / "clean_reference.img.zarr",
        processing_set,
        2,
        "mvc",
        {"weighting": "natural", "weighting_scope": "local"},
        cycle_control_params=cycle_control_params,
    )
    _, actual = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / f"clean_{wideband_primary_beam_memory_mode}.img.zarr",
        processing_set,
        2,
        "mvc",
        {"weighting": "natural", "weighting_scope": "local"},
        cycle_control_params=cycle_control_params,
        wideband_primary_beam_memory_mode=wideband_primary_beam_memory_mode,
    )

    for variable in ("SKY_MODEL", "SKY_RESIDUAL"):
        np.testing.assert_allclose(
            actual[variable],
            reference[variable],
            rtol=TW_HYDRA_RELATIVE_TOLERANCE,
            atol=1.0e-12,
            equal_nan=True,
        )


def test_tw_hydra_restoration_and_pbcor_apply_the_primary_beam_limit(
    tmp_path, tw_hydra_store
):
    """Restoration is finite inside the PB and PB correction masks its edge."""
    processing_set = open_processing_set(str(tw_hydra_store))
    _, image = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / "tw_hydra_restored_pbcor.img.zarr",
        processing_set,
        2,
        "mfs",
        {"weighting": "natural", "weighting_scope": "local"},
        image_param_overrides={
            "image_size": [96, 96],
            "cell_size": np.array([-1.0, 1.0]) * np.pi / (180 * 3600),
        },
        restore=True,
    )

    assert "SKY_RESTORED" not in image
    assert "SKY_PRIMARY_BEAM_CORRECTED_RESTORED" in image
    assert image.attrs["data_groups"]["primary_beam_corrected_restored"]["sky"] == (
        "SKY_PRIMARY_BEAM_CORRECTED_RESTORED"
    )
    assert (
        "sky_flat_sky"
        not in image.attrs["data_groups"]["primary_beam_corrected_restored"]
    )
    pbcor_finite = np.isfinite(image.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.values)
    assert np.any(pbcor_finite)
    assert np.any(~pbcor_finite)
    primary_beam = np.asarray(image.PRIMARY_BEAM.isel(frequency_polynomial=0).values)
    primary_beam = np.broadcast_to(
        primary_beam[:, None, ...],
        pbcor_finite.shape,
    )
    assert primary_beam.shape == pbcor_finite.shape
    np.testing.assert_array_equal(
        pbcor_finite, np.isfinite(primary_beam) & (primary_beam > 0.2)
    )


@pytest.mark.parametrize(
    ("continuum_mode", "weighting"),
    [
        pytest.param(
            "mfs",
            {
                "weighting": "briggs",
                "robust": 0.5,
                "weighting_scope": "local",
                "casa_weighting_implementation": True,
            },
            id="mfs-briggs-local",
        ),
        pytest.param(
            "mvc",
            {
                "weighting": "briggs",
                "robust": 0.5,
                "weighting_scope": "global",
                "casa_weighting_implementation": True,
            },
            id="mvc-briggs-global",
        ),
    ],
)
def test_tw_hydra_additional_weighting_paths(
    tmp_path, tw_hydra_store, continuum_mode, weighting
):
    """Briggs-local MFS and Briggs-global MVC produce finite products."""
    processing_set = open_processing_set(str(tw_hydra_store))
    _, image = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / f"tw_hydra_{continuum_mode}_{weighting['weighting_scope']}.img.zarr",
        processing_set,
        2,
        continuum_mode,
        weighting,
    )

    assert np.isfinite(image.SKY_RESIDUAL.values).all()
    assert np.isfinite(image.POINT_SPREAD_FUNCTION.values).all()


def test_tw_hydra_auto_chunked_single_precision_chunk_engine(tmp_path, tw_hydra_store):
    """Automatic chunking and direct loading support float32 continuum imaging."""
    processing_set = open_processing_set(str(tw_hydra_store))
    _, image = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / "tw_hydra_auto_float32_chunk.img.zarr",
        processing_set,
        None,
        "mfs",
        {"weighting": "natural", "weighting_scope": "local"},
        single_precision_image=True,
        io_engine="chunk",
        disk_chunk_sizes="Auto",
    )

    assert image.SKY_RESIDUAL.dtype == np.dtype(np.float32)
    assert np.isfinite(image.SKY_RESIDUAL.values).all()


def test_tw_hydra_mvc_global_cleaning_restoration_and_pbcor(tmp_path, tw_hydra_store):
    """MVC restores only its intrinsic PB-corrected Taylor image by default."""
    processing_set = open_processing_set(str(tw_hydra_store))
    result, image = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / "tw_hydra_mvc_global_clean_restored.img.zarr",
        processing_set,
        2,
        "mvc",
        {
            "weighting": "briggs",
            "robust": 0.5,
            "weighting_scope": "global",
            "casa_weighting_implementation": True,
        },
        cycle_control_params={
            "max_iter": 20,
            "max_cycles": 2,
            "threshold": 0.001,
            "gain": 0.1,
            "psf_sidelobe_factor": 1.5,
            "max_iter_per_cycle": 5,
            "min_psf_fraction": 0.05,
            "max_psf_fraction": 0.8,
        },
        image_param_overrides={
            "image_size": [96, 96],
            "cell_size": np.array([-1.0, 1.0]) * np.pi / (180 * 3600),
        },
        restore=True,
        single_precision_image=True,
    )

    assert result["n_cycles"] == 2
    assert len(result["timing_graphs"]) == result["n_cycles"] + 4
    assert [record["stage"] for record in result["timing_graphs"][:2]] == [
        "global weight density",
        "global weight degridding",
    ]
    assert [record["stage_kind"] for record in result["timing_graphs"][:2]] == [
        "weighting",
        "weighting",
    ]
    assert result["timing_graphs"][-2]["stage"] == "final residual"
    assert result["timing_graphs"][-1]["stage"] == "restoration"
    assert result["timing_graphs"][-1]["stage_kind"] == "final"
    assert result["timing_graphs"][-1]["includes_restoration"] is True
    assert np.nanmax(np.abs(image.SKY_MODEL.values)) > 0.0
    assert image.SKY_RESIDUAL.dtype == np.dtype(np.float32)
    assert image.PRIMARY_BEAM.dims == (
        "time",
        "frequency_polynomial",
        "polarization",
        "l",
        "m",
    )
    assert image.PRIMARY_BEAM.dtype == np.dtype(np.float32)
    assert image.attrs["data_groups"]["primary_beam_corrected_restored"][
        "primary_beam"
    ] == ("PRIMARY_BEAM")
    assert "SKY_RESTORED" not in image
    assert image.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.dims == (
        "time",
        "frequency_polynomial",
        "polarization",
        "l",
        "m",
    )
    assert image.attrs["data_groups"]["primary_beam_corrected_restored"]["sky"] == (
        "SKY_PRIMARY_BEAM_CORRECTED_RESTORED"
    )
    assert (
        "sky_flat_sky"
        not in image.attrs["data_groups"]["primary_beam_corrected_restored"]
    )
    assert np.isfinite(image.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.values).any()
    assert not np.isfinite(image.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.values).all()


@pytest.mark.parametrize(
    ("continuum_mode", "weighting"),
    [
        pytest.param(
            "mvc",
            {
                "weighting": "briggs",
                "robust": 0.5,
                "weighting_scope": "local",
                "casa_weighting_implementation": True,
            },
            id="mvc-briggs-local",
        ),
        pytest.param(
            "mfs",
            {"weighting": "uniform", "weighting_scope": "global"},
            id="mfs-uniform-global",
        ),
        pytest.param(
            "mfs",
            {
                "weighting": "briggs_abs",
                "briggs_abs_noise": 0.1,
                "robust": 0.5,
                "weighting_scope": "local",
            },
            id="mfs-briggs-absolute-local",
        ),
    ],
)
def test_tw_hydra_remaining_weighting_schemes(
    tmp_path, tw_hydra_store, continuum_mode, weighting
):
    """Remaining supported weighting configurations produce finite products."""
    processing_set = open_processing_set(str(tw_hydra_store))
    _, image = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / f"tw_hydra_{continuum_mode}_{weighting['weighting']}.img.zarr",
        processing_set,
        2,
        continuum_mode,
        weighting,
    )

    assert np.isfinite(image.SKY_RESIDUAL.values).all()
    assert np.isfinite(image.POINT_SPREAD_FUNCTION.values).all()


@pytest.fixture(scope="module")
def wideband_store(tmp_path_factory):
    """A point source at the phase centre, without noise, seen by the VLA in
    D configuration at six times 30 minutes apart and at four channels from 1
    to 2 GHz. Over this octave the uv tracks of the channels overlap only in
    part."""
    store = tmp_path_factory.mktemp("wideband") / "wideband.ps.zarr"
    antenna_xds = read_telescope_layout("vla.d", polarization_type=["X", "Y"])
    phase_center = np.array([5.233686, 0.71094])
    with dask.config.set(scheduler="synchronous"):
        simulate_processing_set(
            ps_store=str(store),
            antenna_xds=antenna_xds,
            time_params={
                "time_start": "2019-10-03T19:00:00.000",
                "time_delta": 1800.0,
                "n_samples": 6,
            },
            frequency_params={
                "freq_start": 1.0e9,
                "freq_delta": 1.0e9 / 3.0,
                "n_channels": 4,
                "channel_width": 0.01e9,
            },
            polarization=["XX", "YY"],
            sky_components=[
                {
                    "kind": "point",
                    "flux": np.array([1.0, 0.0, 0.0, 1.0]),
                    "ra_dec": phase_center,
                }
            ],
            phase_center_ra_dec=phase_center[None, :],
            beam_models=[airy_disk_model("vla_nvss")],
            beam_model_map=np.zeros(antenna_xds.sizes["antenna_name"], int),
            n_time_chunks=1,
            n_frequency_chunks=1,
            overwrite=True,
        )
    return store


def _run_wideband_scopes(tmp_path, store, continuum_mode, weighting, scopes):
    """Image ``store`` with ``weighting`` and each ``weighting_scope`` of
    ``scopes``; ``"default"`` leaves the scope out."""
    processing_set = open_processing_set(str(store))
    images = {}
    for scope in scopes:
        scoped = dict(weighting)
        if scope != "default":
            scoped["weighting_scope"] = scope
        _, images[scope] = _run_tw_hydra_continuum(
            store,
            tmp_path / f"wideband_{continuum_mode}_{scope}.img.zarr",
            processing_set,
            2,
            continuum_mode,
            scoped,
            image_param_overrides={
                "cell_size": np.array([-8.0, 8.0]) * np.pi / (180 * 3600)
            },
        )
    return images


@pytest.mark.parametrize("fft_backend", ["numpy", "scipy", "pyfftw"])
def test_the_restore_takes_the_application_fft_backend(
    tmp_path, wideband_store, monkeypatch, fft_backend
):
    """The continuum application hands its fft_backend to the final restore."""
    received = []
    record_imager_method(
        monkeypatch,
        "continuum_single_field",
        "imaging_conclude",
        lambda *args, **kwargs: received.append(kwargs["fft_backend"]),
    )
    _run_tw_hydra_continuum(
        wideband_store,
        tmp_path / "restored.img.zarr",
        open_processing_set(str(wideband_store)),
        1,
        "mfs",
        {"weighting": "natural"},
        restore=True,
        fft_backend=fft_backend,
        image_param_overrides={
            "cell_size": np.array([-8.0, 8.0]) * np.pi / (180 * 3600)
        },
    )
    assert received == [fft_backend]


@pytest.mark.parametrize(
    ("continuum_mode", "weighting", "widening"),
    [
        pytest.param("mfs", {"weighting": "uniform"}, 1.2, id="mfs-uniform"),
        pytest.param("mvc", {"weighting": "uniform"}, 1.2, id="mvc-uniform"),
        pytest.param(
            "mfs", {"weighting": "briggs", "robust": 0.5}, 1.02, id="mfs-briggs"
        ),
    ],
)
def test_wideband_uniform_and_briggs_weights_default_to_the_local_density(
    tmp_path, wideband_store, continuum_mode, weighting, widening
):
    """Uniform and Briggs weights of a continuum image default to the weight
    density of each channel (``weighting_scope="local"``); the density of all
    channels (``"global"``) can be requested. With the local density the
    weights of a uv cell add up over the channels that sample it, which favours
    the inner uv plane, where the tracks of most channels overlap, so the PSF
    is wider (measured: major axis 1.32 times for uniform, 1.03 times for
    Briggs 0.5)."""
    images = _run_wideband_scopes(
        tmp_path,
        wideband_store,
        continuum_mode,
        weighting,
        ("default", "global", "local"),
    )

    xr.testing.assert_equal(images["default"], images["local"])
    major = {
        scope: float(
            images[scope].BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.isel(
                time=0, frequency=0, polarization=0, beam_params_label=0
            )
        )
        for scope in ("global", "local")
    }
    assert major["local"] > widening * major["global"]


@pytest.mark.parametrize(
    "weighting",
    [
        pytest.param({"weighting": "natural"}, id="natural"),
        pytest.param(
            {"weighting": "briggs_abs", "robust": 0.5, "briggs_abs_noise": 0.1},
            id="briggs_abs",
        ),
    ],
)
def test_wideband_natural_and_absolute_briggs_weights_default_to_the_local_density(
    tmp_path, wideband_store, weighting
):
    """Natural weights use no density. Absolute Briggs weights need the density
    of each channel: the global scope refuses them."""
    images = _run_wideband_scopes(
        tmp_path, wideband_store, "mfs", weighting, ("default", "local")
    )

    xr.testing.assert_equal(images["default"], images["local"])


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize("weight_memory_mode", ["in_memory", "in_place"])
@pytest.mark.parametrize("restore", [False, True])
def test_natural_weighting_scopes_are_equivalent_without_global_density_graphs(
    tmp_path, wideband_store, monkeypatch, continuum_mode, weight_memory_mode, restore
):
    from importlib import import_module

    driver = import_module(
        "astroviper.distributed_applications.imaging.image_continuum_single_field"
    )

    def forbidden_global_density(*args, **kwargs):
        raise AssertionError("Natural weighting must not prepare global weight density")

    monkeypatch.setattr(
        driver, "prepare_continuum_imaging_weights_global", forbidden_global_density
    )
    processing_set = open_processing_set(str(wideband_store))
    images = {}
    for scope in ("default", "local", "global"):
        params = {"weighting": "natural"}
        if scope != "default":
            params["weighting_scope"] = scope
        original = dict(params)
        _, image = _run_tw_hydra_continuum(
            wideband_store,
            tmp_path / f"natural_{scope}.img.zarr",
            processing_set,
            2,
            continuum_mode,
            params,
            restore=restore,
            weight_memory_mode=weight_memory_mode,
        )
        images[scope] = image.load()
        image.close()
        assert params == original
    xr.testing.assert_equal(images["default"], images["local"])
    xr.testing.assert_equal(images["global"], images["local"])


def test_tw_hydra_direct_max_iter_zero_dirty_image(tmp_path, tw_hydra_store):
    """The public continuum application accepts a genuine zero-iteration run."""
    processing_set = open_processing_set(str(tw_hydra_store))
    _, image = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / "tw_hydra_max_iter_zero.img.zarr",
        processing_set,
        2,
        "mfs",
        {"weighting": "natural", "weighting_scope": "local"},
        cycle_control_params={
            "max_iter": 0,
            "max_cycles": 0,
            "threshold": 0.0,
            "gain": 0.1,
            "psf_sidelobe_factor": 1.5,
            "max_iter_per_cycle": -1,
            "min_psf_fraction": 0.05,
            "max_psf_fraction": 0.8,
        },
    )

    assert np.isfinite(image.SKY_RESIDUAL.values).all()
    assert np.count_nonzero(image.SKY_MODEL.values) == 0


@pytest.mark.parametrize("n_taylor_terms", [1, 3])
def test_tw_hydra_supports_alternate_taylor_orders(
    tmp_path, tw_hydra_store, n_taylor_terms
):
    """Continuum dimensions follow one- and three-term Taylor expansions."""
    processing_set = open_processing_set(str(tw_hydra_store))
    _, image = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / f"tw_hydra_nterms_{n_taylor_terms}.img.zarr",
        processing_set,
        2,
        "mfs",
        {"weighting": "natural", "weighting_scope": "local"},
        image_param_overrides={"n_taylor_terms": n_taylor_terms},
        deconvolver="hogbom" if n_taylor_terms == 1 else "mtmfs",
    )

    assert image.SKY_RESIDUAL.sizes["frequency_polynomial"] == n_taylor_terms
    assert (
        image.POINT_SPREAD_FUNCTION.sizes["frequency_polynomial_moment"]
        == 2 * n_taylor_terms - 1
    )


@pytest.mark.parametrize(
    ("reduce_mode", "reduce_n_batch"),
    [("tree_n", 3), ("single_node", 2)],
)
def test_tw_hydra_alternate_reduction_and_direct_io(
    tmp_path, tw_hydra_store, reduce_mode, reduce_n_batch
):
    """Alternate reducers work with the direct Processing Set loading path."""
    processing_set = open_processing_set(str(tw_hydra_store))
    _, image = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / f"tw_hydra_{reduce_mode}_direct.img.zarr",
        processing_set,
        5,
        "mfs",
        {"weighting": "natural", "weighting_scope": "local"},
        io_engine="chunk",
        disk_chunk_sizes="Auto",
        reduce_mode=reduce_mode,
        reduce_n_batch=reduce_n_batch,
    )

    assert np.isfinite(image.SKY_RESIDUAL.values).all()


def test_chunk_count_respects_override_and_calculates_when_absent(monkeypatch):
    """Automatic chunking separates channel scratch from Taylor-grid memory."""
    image = xr.Dataset(
        coords={
            "time": [0],
            "frequency": [1, 2],
            "polarization": [0],
            "l": range(4),
            "m": range(4),
        }
    )
    assert calculate_number_of_chunks_for_continuum_imaging(image, True, 7, {}) == 7
    call = {}

    def chunking(memory_per_frequency, sizes, thread_info, **kwargs):
        call.update(
            memory_per_frequency=memory_per_frequency,
            sizes=sizes,
            thread_info=thread_info,
            **kwargs,
        )
        return {"frequency": 2}

    monkeypatch.setattr(
        "astroviper.utils.data_partitioning.calculate_data_chunking", chunking
    )
    assert (
        calculate_number_of_chunks_for_continuum_imaging(
            image,
            False,
            None,
            {"n_threads": 1, "memory_per_thread": 8.0},
            n_taylor_terms=3,
            n_correlations=4,
            fft_padding=1.2,
        )
        == 2
    )
    assert call["sizes"] == {"frequency": 2}
    assert call["memory_per_frequency"] > 0
    assert call["constant_memory"] > 0
    assert call["tasks_per_thread"] == 4


@pytest.mark.parametrize(
    "layout",
    [
        {"image_sharding": {"frequency": 2}},
        {"image_chunking": {"l": 32, "m": 32}},
    ],
)
def test_continuum_rejects_output_layout_options_until_final_node_writes(
    tmp_path, tw_hydra_store, layout
):
    """Continuum fails fast instead of discarding a requested output layout."""
    output = tmp_path / "unsupported_layout.img.zarr"
    processing_set = open_processing_set(str(tw_hydra_store))
    with pytest.raises(ValueError, match="not implemented"):
        _run_tw_hydra_continuum(
            tw_hydra_store,
            output,
            processing_set,
            5,
            "mfs",
            {"weighting": "natural", "weighting_scope": "local"},
            io_engine="chunk",
            **layout,
        )
    assert not output.exists()


def test_continuum_passes_compressor_to_the_final_image_write(
    monkeypatch, tmp_path, tw_hydra_store
):
    """The requested codec applies to the real Taylor products, not placeholders."""
    import xradio.image

    compressor = zarr.codecs.BloscCodec(cname="zstd", clevel=1)
    write_calls = []
    write_image = xradio.image.write_image

    def capture_write(*args, **kwargs):
        write_calls.append(kwargs.copy())
        return write_image(*args, **kwargs)

    monkeypatch.setattr(xradio.image, "write_image", capture_write)
    processing_set = open_processing_set(str(tw_hydra_store))
    _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / "compressed.img.zarr",
        processing_set,
        2,
        "mfs",
        {"weighting": "natural", "weighting_scope": "local"},
        compressor=compressor,
    )

    assert write_calls[-1]["compressor"] is compressor


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_tw_hydra_continuum_transfers_results_between_processes(
    tmp_path, tw_hydra_store, continuum_mode
):
    from distributed import Client, LocalCluster

    processing_set = open_processing_set(str(tw_hydra_store))
    params = {
        "max_iter": 20,
        "max_cycles": 2,
        "threshold": 0.001,
        "gain": 0.1,
        "psf_sidelobe_factor": 1.5,
        "max_iter_per_cycle": 5,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    kwargs = dict(
        cycle_control_params=params,
        visibility_memory_mode="in_memory",
        wideband_primary_beam_memory_mode="recompute",
    )
    _, reference = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / "serial.img.zarr",
        processing_set,
        3,
        continuum_mode,
        {
            "weighting": "briggs",
            "weighting_scope": "global",
            "robust": 0.5,
            "casa_weighting_implementation": True,
        },
        **kwargs,
    )
    missing_scheduler = object()
    original_scheduler = dask.config.get("scheduler", missing_scheduler)
    with (
        # Client and graph execution both enter scheduler configuration
        # contexts. Restore the caller's setting after every thread and
        # client has finished, including when execution raises or times out.
        dask.config.set(scheduler=dask.config.get("scheduler", None)),
        LocalCluster(
            n_workers=2,
            threads_per_worker=1,
            processes=True,
            memory_limit="2GB",
            dashboard_address=None,
        ) as cluster,
        Client(cluster) as client,
    ):
        import concurrent.futures

        # A broken transfer can leave Dask waiting instead of raising. Bound
        # this regression so it reports a failure rather than hanging CI.
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        pending = pool.submit(
            _run_tw_hydra_continuum,
            tw_hydra_store,
            tmp_path / "distributed.img.zarr",
            processing_set,
            3,
            continuum_mode,
            {
                "weighting": "briggs",
                "weighting_scope": "global",
                "robust": 0.5,
                "casa_weighting_implementation": True,
            },
            scheduler=client,
            **kwargs,
        )
        try:
            result, image = pending.result(timeout=90)
        finally:
            client.close()
            pool.shutdown(wait=True, cancel_futures=True)
    assert dask.config.get("scheduler", missing_scheduler) is original_scheduler
    # Do not override the scheduler here: later tests must be able to run
    # ordinary Dask computations without this test's now-closed client.
    assert dask.delayed(sum)([1, 2, 3]).compute() == 6
    assert result["n_cycles"] == 2
    assert result["compute_resources"]["scheduler"] == "distributed"
    assert result["compute_resources"]["n_workers"] == 2
    assert result["compute_resources"]["n_worker_slots"] == 2
    # The helper reopens the output store lazily; read it locally after the
    # distributed client has closed.
    with dask.config.set(scheduler="synchronous"):
        for name in (
            "SKY_MODEL",
            "SKY_RESIDUAL",
            "POINT_SPREAD_FUNCTION",
            "PRIMARY_BEAM",
        ):
            np.testing.assert_allclose(
                image[name], reference[name], rtol=1e-6, atol=1e-12
            )


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize(
    "visibility_memory_mode", ["recompute", "in_memory", "in_place"]
)
@pytest.mark.parametrize(("max_iter", "expected_updates"), [(100, 3), (1, 1)])
def test_refreshed_residual_resumes_after_provisional_threshold_without_restoring(
    tmp_path,
    tw_hydra_store,
    monkeypatch,
    continuum_mode,
    visibility_memory_mode,
    max_iter,
    expected_updates,
):
    """An optimistic model-update peak cannot terminate the distributed driver."""
    from astroviper.processing_functions.imaging.model_update import model_update
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_MAX_CYCLES,
        IMAGING_MAX_ITER,
    )

    original_update = model_update.model_update_continuum_single_field
    events = []

    def optimistic_update(*args, **kwargs):
        result, timings = original_update(*args, **kwargs)
        events.append("update")
        # Emulate an approximate model-update residual below threshold, while
        # keeping the actual model and visibility-based residual untouched.
        for fields in result.values():
            if isinstance(fields["peakres"], list):
                fields["peakres"][-1] = 0.0
            else:
                fields["peakres"] = 0.0
        return result, timings

    monkeypatch.setattr(
        model_update, "model_update_continuum_single_field", optimistic_update
    )
    record_imager_method(
        monkeypatch,
        imager_name(CONTINUUM_SINGLE_FIELD, continuum_mode),
        "imaging_conclude",
        lambda *args, **kwargs: events.append("restore"),
    )
    processing_set = open_processing_set(str(tw_hydra_store))
    result, image = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / "verified.img.zarr",
        processing_set,
        2,
        continuum_mode,
        {"weighting": "natural", "weighting_scope": "local"},
        deconvolver="hogbom",
        visibility_memory_mode=visibility_memory_mode,
        restore=True,
        image_param_overrides={"polarization_coords": ["I", "Q"], "n_taylor_terms": 1},
        cycle_control_params={
            "max_iter": max_iter,
            "max_cycles": 3,
            "threshold": 1e-8,
            "gain": 0.1,
            "psf_sidelobe_factor": 1.5,
            "max_iter_per_cycle": 1,
            "min_psf_fraction": 0.05,
            "max_psf_fraction": 0.8,
        },
    )
    assert events == ["update"] * expected_updates + ["restore"]
    assert "SKY_PRIMARY_BEAM_CORRECTED_RESTORED" in image
    assert result["stopcode"].imaging == (
        IMAGING_MAX_CYCLES if max_iter == 100 else IMAGING_MAX_ITER
    )
    assert (
        result["cycle_control_state"]["cycles_done"]
        == result["n_cycles"]
        == expected_updates
    )
    assert len(result["timing_graphs"]) == expected_updates + 2
    assert result["cycle_control_state"]["total_iter_done"] > 0
    assert np.nanmax(np.abs(image.SKY_RESIDUAL.values)) > 1e-8
    assert result["residual_statistics"]


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_tw_hydra_in_place_caches_equal_with_both_io_engines(
    tmp_path, tw_hydra_store, continuum_mode
):
    """With the in-place weight, visibility-grid and primary-beam caches, the
    chunk I/O engine gives the images of the xradio engine."""
    processing_set = open_processing_set(str(tw_hydra_store))
    images = {}
    for io_engine in ("chunk", "xradio"):
        _, images[io_engine] = _run_tw_hydra_continuum(
            tw_hydra_store,
            tmp_path / f"tw_hydra_in_place_{io_engine}.img.zarr",
            processing_set,
            None,
            continuum_mode,
            {"weighting": "briggs", "robust": 0.5, "weighting_scope": "global"},
            io_engine=io_engine,
            weight_memory_mode="in_place",
            visibility_memory_mode="in_place",
            wideband_primary_beam_memory_mode="recompute",
        )
    for name in ("SKY_RESIDUAL", "POINT_SPREAD_FUNCTION"):
        np.testing.assert_allclose(
            images["chunk"][name].values,
            images["xradio"][name].values,
            rtol=1e-6,
            atol=1e-9,
            err_msg=name,
        )


@pytest.mark.parametrize(
    "restoring_beam",
    [None, [3.0 * np.pi / (180 * 3600), 3.0 * np.pi / (180 * 3600), 0.0]],
    ids=["psf_beam", "restoring_beam"],
)
def test_tw_hydra_fits_output_of_a_restore(tmp_path, tw_hydra_store, restoring_beam):
    """FITS output of a restore follows the cube's: with a restoring_beam the
    restored images carry it as their header beam (degrees) and no BEAMS
    table; without one the flat-noise image carries the restored beam in its
    BEAMS table and the flat-sky image no beam. The residual carries the PSF
    beam."""
    from astropy.io import fits

    fits_store = tmp_path / "restored_fits"
    _run_tw_hydra_continuum(
        tw_hydra_store,
        fits_store,
        open_processing_set(str(tw_hydra_store)),
        None,
        "mfs",
        {"weighting": "natural", "weighting_scope": "local"},
        restore=True,
        restoration_output="both",
        restoring_beam=restoring_beam,
        io_engine="chunk",
        output_image_format="fits",
    )

    def beams(name):
        with fits.open(fits_store / name) as hdulist:
            header = hdulist[0].header
            header_beam = (
                [header[key] for key in ("BMAJ", "BMIN", "BPA")]
                if "BMAJ" in header
                else None
            )
            if "BEAMS" not in hdulist:
                return header_beam, None
            table = hdulist["BEAMS"].data
            rows = np.stack([table[key] for key in ("BMAJ", "BMIN", "BPA")], -1)
            return header_beam, rows

    _, psf_rows = beams("SKY_RESIDUAL.tt0.fits")
    assert psf_rows is not None and np.all(psf_rows[:, :2] > 0)
    noise_beam, noise_rows = beams("SKY_RESTORED.tt0.fits")
    sky_beam, sky_rows = beams("SKY_PRIMARY_BEAM_CORRECTED_RESTORED.tt0.fits")
    if restoring_beam is None:
        assert noise_beam is None and sky_beam is None and sky_rows is not None
        np.testing.assert_array_equal(sky_rows, noise_rows)
        # The restore applies the PSF beam of Stokes I to Stokes Q too.
        np.testing.assert_array_equal(noise_rows, psf_rows[[0, 0]])
    else:
        assert noise_rows is None and sky_rows is None
        np.testing.assert_allclose(noise_beam, np.degrees(restoring_beam), rtol=1e-15)
        np.testing.assert_allclose(sky_beam, np.degrees(restoring_beam), rtol=1e-15)


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_tw_hydra_fits_output_per_taylor_term(tmp_path, tw_hydra_store, continuum_mode):
    """FITS output: one file per variable and Taylor term, holding the planes
    of the Zarr image, with the PSF beam in the BEAMS tables."""
    from xradio.image import open_image

    processing_set = open_processing_set(str(tw_hydra_store))
    common = dict(io_engine="chunk")
    _, zarr_image = _run_tw_hydra_continuum(
        tw_hydra_store,
        tmp_path / f"{continuum_mode}.img.zarr",
        processing_set,
        None,
        continuum_mode,
        {"weighting": "natural", "weighting_scope": "local"},
        **common,
    )
    fits_store = tmp_path / f"{continuum_mode}_fits"
    _run_tw_hydra_continuum(
        tw_hydra_store,
        fits_store,
        processing_set,
        None,
        continuum_mode,
        {"weighting": "natural", "weighting_scope": "local"},
        output_image_format="fits",
        **common,
    )
    names = sorted(os.listdir(fits_store))
    assert "SKY_RESIDUAL.tt0.fits" in names and "SKY_RESIDUAL.tt1.fits" in names
    assert "PRIMARY_BEAM.tt0.fits" in names and "PRIMARY_BEAM.tt1.fits" in names
    for term in range(zarr_image.sizes["frequency_polynomial"]):
        fits = open_image({"sky": str(fits_store / f"SKY_RESIDUAL.tt{term}.fits")})
        np.testing.assert_allclose(
            fits.SKY.values[:, 0],
            zarr_image.SKY_RESIDUAL.isel(frequency_polynomial=term).values,
            rtol=1e-6,
            atol=1e-9,
        )


@pytest.mark.parametrize(
    "mode", ["cube", "cube_exact_psf", "psf_cube", "channel_psf", "local_beam_moments"]
)
@pytest.mark.parametrize("io_engine", ["chunk", "xradio"])
def test_broad_image_channels_are_independent_of_task_partition(
    tmp_path, mode, io_engine
):
    """Nine observed channels into three image planes, with prediction enabled."""
    from xradio.image import load_image

    from astroviper.distributed_applications.imaging import image_cube_single_field
    from tests.unit.distributed_applications.imaging.test_image_cube_single_field import (
        PC,
        _simulate_point_source,
    )

    store = _simulate_point_source(tmp_path, n_channels=9)
    import shutil
    from pathlib import Path

    from xradio.measurement_set import open_processing_set

    children = list(open_processing_set(store).children)
    assert len(children) == 1
    # A second observation reaches the same task after its output arrays exist.
    shutil.copytree(Path(store) / children[0], Path(store) / "second_observation")
    import zarr

    zarr.consolidate_metadata(store)
    assert len(open_processing_set(store).children) == 2
    products = []
    for tasks in (1, 3):
        path = str(tmp_path / f"{mode}_{tasks}.img.zarr")
        params = dict(
            ps_store=store,
            image_store=path,
            image_params={
                "image_size": [64, 64],
                "cell_size": np.deg2rad(np.array([-8.0, 8.0]) / 3600),
                "phase_direction": PC,
                "frequency_coords": np.array([3.4e9, 4.6e9, 5.8e9]),
                "polarization_coords": ["I", "V"],
                "time_coords": [0.0],
                "fft_padding": 1.2,
            },
            instrument_polarization_basis="circular",
            imaging_weights_params={"weighting": "briggs", "robust": 0.5},
            cycle_control_params={
                "max_iter": 2,
                "max_cycles": 2,
                "threshold": 0.0,
                "gain": 0.1,
                "psf_sidelobe_factor": 1.5,
                "max_iter_per_cycle": 1,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
            },
            processing_set_data_group_name="base",
            single_precision_image=False,
            n_mapping_parallelism={"frequency": tasks},
            io_engine=io_engine,
            processing_function_threads=1,
        )
        if mode == "psf_cube":
            from astroviper.distributed_applications.imaging.point_spread_function_cube_single_field import (
                point_spread_function_cube_single_field,
            )

            params.pop("cycle_control_params")
            point_spread_function_cube_single_field(**params)
        elif mode in ("cube", "cube_exact_psf"):
            if mode == "cube_exact_psf":
                params["cycle_control_params"]["exact_psf_subtraction"] = True
            params["image_data_variables_keep"] = [
                "sky_residual",
                "point_spread_function",
                "sky_model",
                "primary_beam",
            ]
            beam_limit = 0.2
            params["cycle_control_params"]["primary_beam_limit"] = beam_limit
            image_cube_single_field(**params)
        else:
            params["image_params"].update(reference_frequency=4.6e9, n_taylor_terms=2)
            params["imaging_weights_params"].update(
                weighting_scope="global", casa_weighting_implementation=True
            )
            image_continuum_single_field(
                **params,
                continuum_mode="mvc",
                mvc_model_update_approximation=mode,
                deconvolver="mtmfs",
                restore=False,
            )
        image = load_image(path)
        arrays = {
            name: image[name].values
            for name in (
                ("POINT_SPREAD_FUNCTION",)
                if mode == "psf_cube"
                else ("SKY_RESIDUAL", "POINT_SPREAD_FUNCTION", "SKY_MODEL")
            )
        }
        if mode in ("cube", "cube_exact_psf"):
            beam = image.PRIMARY_BEAM.transpose(*image.SKY_RESIDUAL.dims).values
            supported = np.isfinite(beam) & (beam > beam_limit)
            assert supported.any()
            residual = arrays["SKY_RESIDUAL"]
            assert np.isfinite(residual[supported]).all()
            assert np.isnan(residual[~supported]).all()
            assert (arrays["SKY_MODEL"][~supported] == 0).all()
            assert np.isfinite(arrays["SKY_MODEL"]).all()
            assert np.isfinite(arrays["POINT_SPREAD_FUNCTION"]).all()
        else:
            assert all(np.isfinite(values).all() for values in arrays.values())
        if mode != "psf_cube":
            assert np.max(np.abs(arrays["SKY_MODEL"])) > 0
        products.append(arrays)
    for name in products[0]:
        np.testing.assert_allclose(
            products[1][name], products[0][name], rtol=1e-6, atol=1e-9, err_msg=name
        )


@pytest.mark.parametrize(
    "mode,cache_mode",
    [
        ("cube", None),
        ("psf_cube", None),
        ("mfs", "recompute"),
        ("mfs", "in_memory"),
        ("mfs", "in_place"),
        ("mvc", "recompute"),
        ("mvc", "in_memory"),
        ("mvc", "in_place"),
    ],
)
@pytest.mark.parametrize("io_engine", ["chunk", "xradio"])
def test_single_image_channel_retains_each_observations_full_axis_tolerance(
    tmp_path, monkeypatch, mode, cache_mode, io_engine
):
    """The same selected channels require different tolerances for each child."""
    import shutil
    from pathlib import Path

    import graphviper.graph_tools as graph_tools
    import zarr
    from xradio.image import load_image

    from astroviper.distributed_applications.imaging import image_cube_single_field
    from astroviper.distributed_applications.imaging.point_spread_function_cube_single_field import (
        point_spread_function_cube_single_field,
    )
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        calculate_frequency_boundaries,
    )
    from tests.unit.distributed_applications.imaging.test_image_cube_single_field import (
        PC,
        _simulate_point_source,
    )

    store = _simulate_point_source(tmp_path, n_channels=4)
    original = next(iter(open_processing_set(store).children))
    shutil.copytree(Path(store) / original, Path(store) / "second_observation")
    axes = {
        original: np.array([1.0, 1.1, 1.2, 2.0]) * 1.0e9,
        "second_observation": np.array([1.35, 1.45, 1.55, 1.65]) * 1.0e9,
    }
    for name, axis in axes.items():
        zarr.open_array(str(Path(store) / name / "frequency"), mode="r+")[:] = axis
    zarr.consolidate_metadata(store)
    assert len(open_processing_set(store).children) == 2
    expected = {
        name: calculate_frequency_boundaries([1.5e9], axis)
        for name, axis in axes.items()
    }
    real_map = graph_tools.map
    recorded = []

    def check_task_context(**kwargs):
        for task in kwargs["node_task_data_mapping"].values():
            coordinate = task["task_coords"]["frequency"]
            assert coordinate["frequency_boundaries"] is None
            assert coordinate["observation_frequency_boundaries"] == expected
            assert len(coordinate["data"]) == 1
        recorded.append(True)
        return real_map(**kwargs)

    monkeypatch.setattr(graph_tools, "map", check_task_context)
    path = str(tmp_path / f"single_{mode}.img.zarr")
    params = dict(
        ps_store=store,
        image_store=path,
        image_params={
            "image_size": [64, 64],
            "cell_size": np.deg2rad(np.array([-8.0, 8.0]) / 3600),
            "phase_direction": PC,
            "frequency_coords": [1.5e9],
            "polarization_coords": ["I", "V"],
            "time_coords": [0.0],
            "fft_padding": 1.2,
        },
        imaging_weights_params={"weighting": "briggs", "robust": 0.5},
        instrument_polarization_basis="circular",
        processing_set_data_group_name="base",
        single_precision_image=False,
        n_mapping_parallelism={"frequency": 1},
        io_engine=io_engine,
        processing_function_threads=1,
    )
    if mode == "psf_cube":
        point_spread_function_cube_single_field(**params)
    else:
        params["cycle_control_params"] = {
            "max_iter": 2,
            "max_cycles": 2,
            "threshold": 0.0,
            "gain": 0.1,
            "psf_sidelobe_factor": 1.5,
            "max_iter_per_cycle": 1,
            "min_psf_fraction": 0.05,
            "max_psf_fraction": 0.8,
        }
        if mode == "cube":
            image_cube_single_field(**params)
        else:
            params["image_params"].update(reference_frequency=1.5e9, n_taylor_terms=1)
            params["imaging_weights_params"].update(
                weighting_scope="global", casa_weighting_implementation=True
            )
            image_continuum_single_field(
                **params,
                continuum_mode=mode,
                deconvolver="hogbom",
                restore=False,
                visibility_memory_mode=cache_mode,
                wideband_primary_beam_memory_mode="recompute",
            )
    assert recorded
    image = load_image(path)
    assert np.isfinite(image.POINT_SPREAD_FUNCTION.values).all()
    assert np.max(np.abs(image.POINT_SPREAD_FUNCTION.values)) > 0.9
    if mode != "psf_cube":
        assert np.isfinite(image.SKY_RESIDUAL.values).all()
        assert np.max(np.abs(image.SKY_RESIDUAL.values)) > 0.1
