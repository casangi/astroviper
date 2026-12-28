"""Weight persistence orchestration and the integration contract in casangi/xradio#661."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr
import zarr

from astroviper.node_tasks.imaging.image_continuum_single_field import (
    _load_continuum_weights_in_place,
    _write_continuum_weights_in_place,
)
from astroviper.utils.imaging_weight_persistence import (
    discard_imaging_weights,
    imaging_weight_provenance,
    prepare_imaging_weights,
    publish_imaging_weights,
    weight_region_selection,
)


@pytest.fixture(params=[2, 3])
def weight_store(tmp_path, request):
    store = str(tmp_path / "input.zarr")
    zarr.open_group(store, mode="w", zarr_format=request.param)
    ds = xr.Dataset(
        {
            "WEIGHT": (
                ("time", "baseline_id", "frequency", "polarization"),
                np.ones((2, 3, 4, 2)),
            )
        },
        coords={
            "time": [0.0, 1.0],
            "baseline_id": [0, 1, 2],
            "frequency": [1e9, 1.1e9, 1.2e9, 1.3e9],
            "polarization": ["XX", "YY"],
        },
        attrs={
            "data_groups": {
                "base": {
                    "weight": "WEIGHT",
                    "description": "Original weights",
                    "date": "original",
                }
            }
        },
    )
    ds.to_zarr(
        store, group="ms", mode="a", consolidated=False, zarr_format=request.param
    )
    return store, xr.DataTree.from_dict({"ms": ds})


def test_weight_region_selection_preserves_partition_order(weight_store):
    """Read real Zarr coordinates and keep sparse, reordered task selections."""
    store, tree = weight_store
    source = tree["ms"].dataset
    positions = {
        "time": [1],
        "baseline_id": [2, 0],
        "frequency": [2, 0, 3],
        "polarization": [1, 0],
    }
    transaction = {
        "store": store,
        "group_path": "ms",
        "dimensions": source.WEIGHT.dims,
    }
    actual = weight_region_selection(source.isel(positions), transaction)
    assert tuple(actual) == source.WEIGHT.dims
    for dim, expected in positions.items():
        np.testing.assert_array_equal(
            actual[dim], np.array(expected, dtype=np.int64), strict=True
        )


@pytest.mark.parametrize(
    "corrupt_store",
    [False, True],
    ids=["missing-task-label", "duplicate-stored-label"],
)
def test_weight_region_selection_rejects_ambiguous_or_missing_labels(
    weight_store, corrupt_store
):
    """Refuse to read or write the wrong region after coordinate mismatches."""
    store, tree = weight_store
    source = tree["ms"].dataset
    if corrupt_store:
        disk = zarr.open_group(store, path="ms", mode="r+", use_consolidated=False)
        disk["frequency"][1] = source.frequency.values[0]
        task = source.isel(frequency=[0])
        message = "Persisted coordinate 'frequency' must be unique"
    else:
        task = source.isel(frequency=[0]).assign_coords(frequency=[9e9])
        message = "Selected 'frequency' coordinate is absent from persisted weights"
    with pytest.raises(ValueError, match=message):
        weight_region_selection(
            task,
            {"store": store, "group_path": "ms", "dimensions": source.WEIGHT.dims},
        )


def test_imaging_weight_provenance_serializes_graph_selections():
    """Record geometry and selected regions in JSON without losing index order."""
    processing_set = xr.DataTree.from_dict(
        {"ms": xr.Dataset(coords={"frequency": [1e9, 1.1e9, 1.2e9, 1.3e9]})}
    )
    provenance = imaging_weight_provenance(
        {"weighting": "briggs", "robust": np.float32(-0.5)},
        {
            "image_size": (8, 16),
            "cell_size": np.array([-1e-5, 1e-5]),
            "frequency_coords": np.array([1e9, 1.2e9]),
            "reference_frequency": np.float64(1.1e9),
            "other": object(),  # Unrelated parameters are not persisted.
        },
        {
            4: {
                "data_selection": {
                    "ms": {
                        "frequency": np.array([2, 0], dtype=np.int32),
                        "time": slice(None, 5, 2),
                    },
                    "unselected": None,
                }
            },
            7: {},
        },
        processing_set,
    )
    assert json.loads(json.dumps(provenance, allow_nan=False)) == {
        "application": "image_continuum_single_field",
        "imaging_weights_params": {"weighting": "briggs", "robust": -0.5},
        "image_geometry": {
            "image_size": [8, 16],
            "cell_size": [-1e-5, 1e-5],
            "frequency_coords": [1e9, 1.2e9],
            "reference_frequency": 1.1e9,
        },
        "source_dimensions": {"ms": {"frequency": 4}},
        "data_selection": {
            "4": {
                "ms": {
                    "frequency": [2, 0],
                    "time": {"start": None, "stop": 5, "step": 2},
                },
                "unselected": None,
            },
            "7": {},
        },
    }


@pytest.fixture
def staged_xradio(monkeypatch):
    """Stub the unavailable XRADIO calls, not AstroVIPER or input-store I/O."""
    import xradio

    def descriptor(store, *, group_path, variable_name, dimensions, **kwargs):
        return {
            "store": store,
            "group_path": group_path,
            "variable_name": variable_name,
            "dimensions": dimensions,
        }

    operations = {
        "create_data_variable": Mock(side_effect=descriptor),
        "read_data_variable_region": Mock(
            side_effect=AssertionError("unexpected read")
        ),
        "write_data_variable_region": Mock(
            side_effect=AssertionError("unexpected write")
        ),
        "update_data_group": Mock(),
        "delete_data_variable": Mock(),
    }
    for name, mock in operations.items():
        monkeypatch.setattr(xradio, name, mock, raising=False)
    return SimpleNamespace(**operations)


def test_stages_only_selected_children_and_registers_completed_weights(
    weight_store, staged_xradio
):
    """Check unregistered allocation, metadata-only publication and safe cleanup."""
    store, tree = weight_store
    source = tree["ms"].dataset
    # This unselected child has no on-disk group and must not be opened.
    tree = xr.DataTree.from_dict({"ms": source, "unselected": source})
    mapping = {
        0: {"data_selection": {"ms": {"frequency": slice(1, 3)}, "unselected": None}}
    }
    handles = prepare_imaging_weights(tree, store, "base", mapping)
    assert set(handles) == {"ms"}

    staged_xradio.create_data_variable.assert_called_once()
    (location,), spec = staged_xradio.create_data_variable.call_args
    assert location == store
    assert spec["group_path"] == "ms"
    assert spec["variable_name"] == "WEIGHT_IMAGING"
    assert spec["dimensions"] == ("time", "baseline_id", "frequency", "polarization")
    assert spec["shape"] == (2, 3, 4, 2)
    assert np.dtype(spec["dtype"]) == np.dtype("<f8")
    original_chunks = zarr.open_group(store, path="ms", mode="r")["WEIGHT"].chunks
    assert tuple(spec["chunks"]) == (*original_chunks[:2], 1, original_chunks[3])
    assert spec["register"] is False
    for dim in source.WEIGHT.dims:
        np.testing.assert_array_equal(spec["coordinates"][dim], source[dim])
    staged_xradio.update_data_group.assert_not_called()

    provenance = {"imaging_weights_params": {"weighting": "natural"}}
    publish_imaging_weights(handles, "base", provenance)
    staged_xradio.update_data_group.assert_called_once()
    (location,), publication = staged_xradio.update_data_group.call_args
    assert location == store
    assert publication["group_path"] == "ms"
    assert publication["data_group_name"] == "base"
    assert publication["roles"] == {"weight_imaging": "WEIGHT_IMAGING"}
    assert publication["transaction"] is handles["ms"]
    assert publication["complete"] is True
    assert publication["provenance"] == provenance
    staged_xradio.read_data_variable_region.assert_not_called()
    staged_xradio.write_data_variable_region.assert_not_called()

    discard_imaging_weights(handles)
    staged_xradio.delete_data_variable.assert_called_once_with(
        store,
        group_path="ms",
        variable_name="WEIGHT_IMAGING",
        transaction=handles["ms"],
        require_unregistered=True,
    )


@pytest.mark.parametrize("existing", ["variable", "registered-role"])
def test_preflight_rejects_existing_weights_before_allocating_any_targets(
    weight_store, staged_xradio, existing
):
    """A conflict in a later child must not create staging in an earlier child."""
    store, tree = weight_store
    source = tree["ms"].dataset
    if existing == "variable":
        protected = source.assign(WEIGHT_IMAGING=2 * source.WEIGHT)
    else:
        protected = source.assign_attrs(
            data_groups={"base": {"weight": "WEIGHT", "weight_imaging": "EXISTING"}}
        )
    protected.to_zarr(store, group="protected", mode="a", consolidated=False)
    tree = xr.DataTree.from_dict({"ms": source, "protected": protected})
    with pytest.raises(
        FileExistsError, match="Imaging weights already exist in 'protected'"
    ):
        prepare_imaging_weights(tree, store, "base")
    staged_xradio.create_data_variable.assert_not_called()
    staged_xradio.delete_data_variable.assert_not_called()


def test_staging_failure_cleans_up_only_the_target_already_created(
    weight_store, staged_xradio
):
    """Re-raise a failed second allocation and discard only this run's first target."""
    store, tree = weight_store
    source = tree["ms"].dataset
    source.to_zarr(store, group="second", mode="a", consolidated=False)
    tree = xr.DataTree.from_dict({"ms": source, "second": source})
    first = {"store": store, "group_path": "ms", "variable_name": "WEIGHT_IMAGING"}
    error = OSError("second allocation failed")
    staged_xradio.create_data_variable.side_effect = [first, error]
    with pytest.raises(OSError) as caught:
        prepare_imaging_weights(tree, store, "base")
    assert caught.value is error
    assert [
        call.kwargs["group_path"]
        for call in staged_xradio.create_data_variable.call_args_list
    ] == ["ms", "second"]
    staged_xradio.delete_data_variable.assert_called_once_with(
        store,
        group_path="ms",
        variable_name="WEIGHT_IMAGING",
        transaction=first,
        require_unregistered=True,
    )
    staged_xradio.update_data_group.assert_not_called()


@pytest.mark.usefixtures("requires_xradio_staged_weight_io")
def test_disjoint_task_regions_are_read_before_registration_and_published_without_copy(
    weight_store, monkeypatch
):
    store, tree = weight_store
    handles = prepare_imaging_weights(tree, store, "base")
    disk = zarr.open_group(store, path="ms", mode="r", use_consolidated=False)
    assert "WEIGHT_IMAGING" not in disk
    assert "weight_imaging" not in disk.attrs["data_groups"]["base"]
    for channels in ([2, 0], [3, 1]):
        selected = (
            tree["ms"]
            .dataset.isel(frequency=channels, polarization=[1, 0])
            .copy(deep=True)
        )
        selected["WEIGHT_IMAGING"] = selected.WEIGHT * (selected.frequency / 1e9)
        selected.attrs = {
            "data_groups": {
                "base": {"weight": "WEIGHT", "weight_imaging": "WEIGHT_IMAGING"}
            }
        }
        task = xr.DataTree.from_dict({"ms": selected})
        _write_continuum_weights_in_place(task, "unused", "chunk", handles)
        actual = _load_continuum_weights_in_place(task, "unused", "base", handles)
        np.testing.assert_array_equal(
            actual["ms"].dataset.WEIGHT_IMAGING, selected.WEIGHT_IMAGING
        )
    # Publishing must never read a full source weight array or copy the cache.
    import xradio

    monkeypatch.setattr(
        xradio,
        "read_data_variable_region",
        lambda *a, **k: pytest.fail("publication read array data"),
    )
    publish_imaging_weights(handles, "base", {"weighting": "natural"})
    discard_imaging_weights(handles)  # Repeated cleanup must retain valid results.
    disk = zarr.open_group(store, path="ms", mode="r", use_consolidated=False)
    np.testing.assert_array_equal(
        disk["WEIGHT_IMAGING"][:],
        np.broadcast_to(np.arange(4)[None, None, :, None] * 0.1 + 1, (2, 3, 4, 2)),
    )
    assert disk.attrs["data_groups"]["base"]["weight_imaging"] == "WEIGHT_IMAGING"
    assert "Original weights" in disk.attrs["data_groups"]["base"]["description"]
    assert disk["WEIGHT_IMAGING"].attrs["provenance"] == {"weighting": "natural"}
    with pytest.raises(FileExistsError):
        prepare_imaging_weights(tree, store, "base")


@pytest.mark.usefixtures("requires_xradio_staged_weight_io")
def test_failed_run_cleans_own_staging_and_preserves_input(weight_store):
    store, tree = weight_store
    handles = prepare_imaging_weights(tree, store, "base")
    with pytest.raises(
        FileExistsError
    ):  # Second run cannot take the first run's target.
        prepare_imaging_weights(tree, store, "base")
    discard_imaging_weights(handles)
    discard_imaging_weights(handles)
    disk = zarr.open_group(store, path="ms", mode="r", use_consolidated=False)
    assert set(disk.array_keys()) == set(tree["ms"].dataset.variables)
    assert "weight_imaging" not in disk.attrs["data_groups"]["base"]
    np.testing.assert_array_equal(disk["WEIGHT"][:], 1)


@pytest.mark.usefixtures("requires_xradio_staged_weight_io")
def test_persistence_leaves_unselected_children_untouched(weight_store):
    store, tree = weight_store
    unrelated = tree["ms"].dataset.copy(deep=True)
    unrelated.attrs = {
        "data_groups": {"base": {"weight": "WEIGHT", "weight_imaging": "EXISTING"}}
    }
    tree = xr.DataTree.from_dict({"ms": tree["ms"].dataset, "unselected": unrelated})
    mapping = {
        0: {"data_selection": {"ms": {"frequency": slice(None)}, "unselected": None}}
    }
    # No unselected child is opened or changed, even when it registers a previous product.
    handles = prepare_imaging_weights(tree, store, "base", mapping)
    assert set(handles) == {"ms"}
    discard_imaging_weights(handles)


def test_prepare_refuses_partial_staged_weight_api_before_creating_targets(monkeypatch):
    """Creation alone is unsafe if the installed XRADIO cannot clean up staging."""
    import xradio

    def unexpected_creation(*args, **kwargs):
        pytest.fail("A partial XRADIO API must not create a staged target")

    monkeypatch.setattr(
        xradio, "create_data_variable", unexpected_creation, raising=False
    )
    for operation in (
        "write_data_variable_region",
        "read_data_variable_region",
        "update_data_group",
    ):
        monkeypatch.setattr(xradio, operation, lambda: None, raising=False)
    monkeypatch.delattr(xradio, "delete_data_variable", raising=False)

    store = object()  # The capability check must not read from a store.
    with pytest.raises(NotImplementedError, match=r"Missing: delete_data_variable\."):
        prepare_imaging_weights({}, store, "base")


@pytest.mark.parametrize(
    "node_name",
    [
        "residual_update_continuum_single_field",
        "degrid_imaging_weights_continuum_node",
    ],
)
@pytest.mark.parametrize(
    "mode,targets",
    [
        ("in_processing_set", None),
        ("in_processing_set", {}),
        ("in_memory", {"ms": {"target": "staged"}}),
        ("in_place", {"ms": {"target": "staged"}}),
    ],
)
def test_nodes_reject_inconsistent_storage_targets_before_io(node_name, mode, targets):
    import importlib
    import inspect

    module = importlib.import_module(
        "astroviper.node_tasks.imaging.image_continuum_single_field"
    )
    node = getattr(module, node_name)
    arguments = {
        name: None
        for name, parameter in inspect.signature(node).parameters.items()
        if parameter.default is inspect.Parameter.empty
    }
    with pytest.raises(ValueError, match="weight_memory_mode"):
        node(
            **arguments,
            input_checked=True,
            weight_memory_mode=mode,
            persisted_imaging_weights=targets,
        )


@pytest.mark.parametrize(
    "mode,targets",
    [
        ("in_memory", None),
        ("in_place", None),
        ("in_memory", {}),
        ("in_place", {}),
        ("in_processing_set", {"ms": {"target": "staged"}}),
    ],
)
def test_consistent_storage_targets(mode, targets):
    from astroviper.utils.imaging_weight_persistence import check_weight_storage_targets

    check_weight_storage_targets(mode, targets)
