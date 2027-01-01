"""Unit tests for the store and routing functions of :mod:`astroviper.utils.io.continuum_cache`."""

import numpy as np
import pytest
import xarray as xr
import zarr

from astroviper.utils.io import continuum_cache
from astroviper.utils.io.continuum_cache import (
    BEAM_MODEL_CACHES,
    CONTINUUM_CACHES,
    cache_array_dims,
    create_cache_arrays,
    kept_caches,
    mapping_with_task_caches,
    merge_task_caches,
    open_cache_group,
    read_cache_dataset,
    read_cache_planes,
    remove_cache_entry,
    remove_cache_group,
    replace_cache_group,
    single_leaf_cache_mapping,
    stored_coordinate_indexer,
    write_cache_dataset,
    write_cache_planes,
)


def test_stored_coordinate_indexer_supports_irregular_subsets():
    """An irregular selected coordinate maps to exact on-disk positions."""
    actual = stored_coordinate_indexer(
        np.array([100.0, 101.0, 102.0, 103.0]),
        np.array([103.0, 100.0, 102.0]),
        "frequency",
    )
    np.testing.assert_array_equal(actual, [3, 0, 2])


def test_stored_coordinate_indexer_rejects_missing_values():
    """An in-place write fails rather than placing an unmatched coordinate."""
    with pytest.raises(ValueError, match="absent from the in-place store"):
        stored_coordinate_indexer(
            np.array([100.0, 101.0]),
            np.array([102.0]),
            "frequency",
        )


def test_cache_coordinate_indexer_rejects_ambiguous_stored_channels():
    with pytest.raises(ValueError, match="duplicate"):
        stored_coordinate_indexer([1.0, 1.0, 2.0], [1.0], "frequency")


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_cache_arrays_name_their_dimensions_in_either_format(tmp_path, zarr_format):
    """Zarr 2 arrays get the compressor only where no data is given."""
    from numcodecs import Zlib

    store = str(tmp_path / "image.zarr")
    zarr.open_group(store, mode="w", zarr_format=zarr_format)
    cache = replace_cache_group(store, "mvc_visibility_grid")
    create_cache_arrays(
        cache,
        {
            "VISIBILITY": (("frequency", "u"), {"shape": (2, 3), "dtype": "<f8"}),
            "frequency": (("frequency",), {"data": np.array([1.0, 2.0])}),
        },
        zarr_format,
        Zlib(level=1),
    )
    assert cache_array_dims(cache["VISIBILITY"]) == ("frequency", "u")
    assert cache_array_dims(cache["frequency"]) == ("frequency",)
    if zarr_format == 2:
        assert cache["VISIBILITY"].metadata.compressor == Zlib(level=1)
        assert cache["frequency"].metadata.compressor != Zlib(level=1)


@pytest.mark.parametrize("mode", ["r", "r+"])
def test_open_cache_group_refuses_a_missing_cache_with_the_given_text(tmp_path, mode):
    store = str(tmp_path / "image.zarr")
    zarr.open_group(store, mode="w")
    with pytest.raises(KeyError, match="The test cache is missing."):
        open_cache_group(
            store, "wideband_primary_beam", mode, "The test cache is missing."
        )
    replace_cache_group(store, "wideband_primary_beam")
    group = open_cache_group(store, "wideband_primary_beam", mode, "unused")
    assert group.path == CONTINUUM_CACHES["wideband_primary_beam"]["group"]


def test_cache_group_replacement_and_repeated_removal_keep_the_store(tmp_path):
    store = str(tmp_path / "image.zarr")
    zarr.open_group(store, mode="w").create_array("PUBLIC", data=np.array([42.0]))
    replace_cache_group(store, "imaging_weights").create_group("child")
    assert list(replace_cache_group(store, "imaging_weights").keys()) == []
    remove_cache_group(store, "imaging_weights")
    remove_cache_group(store, "imaging_weights")
    root = zarr.open_group(store, mode="r", use_consolidated=False)
    assert CONTINUUM_CACHES["imaging_weights"]["group"] not in root
    np.testing.assert_array_equal(root["PUBLIC"][:], [42.0])


def test_kept_caches_lists_the_caches_not_recomputed_in_their_order():
    caches = (
        ("wideband_primary_beam", "wideband_primary_beam_memory_mode"),
        ("mvc_visibility_grid", "visibility_memory_mode"),
    )
    modes = {
        "visibility_memory_mode": "in_place",
        "wideband_primary_beam_memory_mode": "in_memory",
    }
    kept = kept_caches(caches, modes)
    assert list(kept.items()) == [
        ("wideband_primary_beam", "in_memory"),
        ("mvc_visibility_grid", "in_place"),
    ]
    modes["wideband_primary_beam_memory_mode"] = "recompute"
    assert kept_caches(caches, modes) == {"mvc_visibility_grid": "in_place"}
    assert kept_caches((), modes) == {}


def test_single_leaf_cache_mapping_keeps_a_mapping_and_normalizes_a_leaf():
    leaf, mapping = object(), {0: object()}
    cache = "wideband_primary_beam"
    reduced = {"pb_cache_mapping": mapping, "pb_xds": leaf, "task_id": 1}
    assert single_leaf_cache_mapping(reduced, cache) is mapping
    leaf_only = {"pb_xds": leaf, "task_id": "1"}
    assert single_leaf_cache_mapping(leaf_only, cache, fallback=mapping) is mapping
    assert single_leaf_cache_mapping(leaf_only, cache) == {1: leaf}
    assert single_leaf_cache_mapping({}, cache) is None
    with pytest.raises(KeyError, match="single-leaf 'pb_xds' result"):
        single_leaf_cache_mapping({"pb_xds": leaf}, cache)


def test_merge_task_caches_merges_the_leaf_then_the_mapping_by_integer_task():
    leaf, first, second = object(), object(), object()
    checked = []
    destination = {}
    merge_task_caches(
        destination,
        {"task_id": "5", "pb_xds": leaf, "pb_cache_mapping": {"3": first, 4: second}},
        "wideband_primary_beam",
        0,
        duplicate_message="unused",
        mapping_message="unused",
        check=lambda task_id, entry: checked.append((task_id, entry)),
    )
    assert list(destination.items()) == [(5, leaf), (3, first), (4, second)]
    assert checked == [(5, leaf), (3, first), (4, second)]
    with pytest.raises(KeyError) as caught:
        merge_task_caches(
            {},
            {"pb_xds": leaf},
            "wideband_primary_beam",
            0,
            duplicate_message="unused",
            mapping_message="unused",
        )
    assert caught.value.args == ("task_id",)


def _refuse_strings(task_id, entry):
    if isinstance(entry, str):
        raise TypeError(f"entry {task_id}")


@pytest.mark.parametrize(
    "result,error,text",
    [
        ({"weight_datasets": {}}, KeyError, "input[4] has no task_id"),
        ({"weight_cache_mapping": []}, TypeError, "input[4]: list"),
        ({"weight_cache_mapping": {"1": "x"}}, ValueError, "task 1 twice"),
        ({"weight_cache_mapping": {2: "x", 1: {}}}, TypeError, "entry 2"),
        (
            {"task_id": 1, "weight_datasets": "x", "weight_cache_mapping": []},
            ValueError,
            "task 1 twice",
        ),
    ],
    ids=[
        "leaf_without_task_id",
        "mapping_not_a_dictionary",
        "duplicate_before_its_check",
        "check_before_the_next_entry",
        "leaf_before_the_mapping",
    ],
)
def test_merge_task_caches_refuses_with_the_given_texts_in_order(result, error, text):
    destination = {1: {}}
    with pytest.raises(error) as caught:
        merge_task_caches(
            destination,
            result,
            "imaging_weights",
            4,
            duplicate_message="task {task_id} twice",
            mapping_message="input[{input_index}]: {type_name}",
            task_id_message="input[{input_index}] has no task_id",
            check=_refuse_strings,
        )
    assert caught.value.args == (text,)
    assert list(destination) == [1]


@pytest.fixture(params=["primary_beam", "weights", "observed_grid"])
def cache_attachment(request):
    return {
        "primary_beam": (
            "wideband_primary_beam",
            "primary_beam_xds",
            "MVC primary-beam",
        ),
        "weights": ("imaging_weights", "weight_datasets", "imaging-weight"),
        "observed_grid": (
            "mvc_visibility_grid",
            "observed_visibility_grid_xds",
            "MVC visibility-grid",
        ),
    }[request.param]


@pytest.mark.parametrize("task_ids", [[], [0], [0, 2]])
def test_task_caches_attach_by_identity_without_changing_inputs(
    cache_attachment, task_ids
):
    cache_name, product_key, _ = cache_attachment
    tasks = {task_id: {"task_id": task_id} for task_id in task_ids}
    # Reversed insertion order must not associate a product with another task.
    cache = {task_id: object() for task_id in reversed(task_ids)}
    original_tasks = {task_id: dict(task) for task_id, task in tasks.items()}
    result = mapping_with_task_caches(tasks, cache, cache_name)
    for task_id in task_ids:
        assert result[task_id][product_key] is cache[task_id]
        assert result[task_id]["task_id"] == task_id
        assert result[task_id] is not tasks[task_id]
    assert tasks == original_tasks
    assert set(result) == set(tasks) == set(cache)


@pytest.mark.parametrize("cache_ids", [[], [0], [0, 2, 3], [0, 3]])
def test_task_caches_reject_missing_and_foreign_ids(cache_attachment, cache_ids):
    cache_name, _, label = cache_attachment
    tasks = {0: {"task_id": 0}, 2: {"task_id": 2}}
    cache = {task_id: object() for task_id in cache_ids}
    with pytest.raises(ValueError, match=f"{label} cache does not match") as caught:
        mapping_with_task_caches(tasks, cache, cache_name)
    assert "expected=[0, 2]" in str(caught.value)
    assert f"received={sorted(cache_ids)}" in str(caught.value)
    assert tasks == {0: {"task_id": 0}, 2: {"task_id": 2}}
    assert set(cache) == set(cache_ids)


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("dtype", [np.float32, bool])
def test_planes_of_a_cache(tmp_path, monkeypatch, zarr_format, dtype):
    """Each Stokes plane and each block of rows comes back, whatever the chunks are, and
    another array with the same name takes the place of the first."""
    monkeypatch.setattr(continuum_cache, "_PIXELS_OF_CHUNK", 15)
    image_store = str(tmp_path / "image.zarr")
    zarr.open_group(image_store, mode="w", zarr_format=zarr_format)
    cache = replace_cache_group(image_store, "residual")
    planes = np.random.default_rng(1).normal(size=(1, 2, 3, 7, 5)).astype(dtype)
    planes[..., 2, :] = 0
    write_cache_planes(image_store, "residual", "1", np.ones_like(planes))
    write_cache_planes(image_store, "residual", "1", planes)
    write_cache_planes(
        image_store, "residual", "2", ~planes if dtype is bool else -planes
    )

    assert cache["1"].chunks == (1, 2, 1, 3, 5)
    assert cache["1"].compressors == () or dtype is bool
    found = read_cache_planes(image_store, "residual", "1")
    np.testing.assert_array_equal(found, planes)
    assert found.dtype == dtype
    np.testing.assert_array_equal(
        read_cache_planes(image_store, "residual", "1", slice(1, 3), slice(2, 7)),
        planes[..., 1:3, 2:7, :],
    )

    remove_cache_entry(image_store, "residual", "1")
    remove_cache_entry(image_store, "residual", "1")
    assert list(cache.array_keys()) == ["2"]
    with pytest.raises(KeyError, match="The image store has no cache 'clean_mask'"):
        read_cache_planes(image_store, "clean_mask", "1")


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_a_dataset_of_a_cache(tmp_path, zarr_format):
    """The datasets keep their variables, coordinates and attributes, also without pixels."""
    image_store = str(tmp_path / "image.zarr")
    zarr.open_group(image_store, mode="w", zarr_format=zarr_format)
    replace_cache_group(image_store, "sky_model")
    xds = xr.Dataset(
        {
            "SKY": (
                ("pixel", "polarization"),
                np.random.default_rng(1).normal(size=(9, 2)),
            ),
            "L_INDEX": ("pixel", np.arange(9, dtype=np.int32), {"units": "pixel"}),
        },
        coords={"polarization": ["I", "V"]},
        attrs={"coordinate_system_info": {"reference_direction": {"data": [1.0, 2.0]}}},
    )
    write_cache_dataset(image_store, "sky_model", "1", xds.isel(pixel=slice(3)))
    write_cache_dataset(image_store, "sky_model", "1", xds)
    write_cache_dataset(image_store, "sky_model", "0", xds.isel(pixel=slice(0)))
    for name, written in (("1", xds), ("0", xds.isel(pixel=slice(0)))):
        found = read_cache_dataset(image_store, "sky_model", name)
        xr.testing.assert_identical(found, written)
        assert found.L_INDEX.dtype == np.int32
        assert isinstance(found.SKY.data, np.ndarray)
    found = read_cache_dataset(image_store, "sky_model", "1", ("SKY", "STEP"))
    xr.testing.assert_identical(found, xds.drop_vars("SKY"))
    found = read_cache_dataset(image_store, "sky_model", "1", only=["SKY"])
    xr.testing.assert_identical(found, xds[["SKY"]])


def test_the_caches_with_beam_models():
    """Each has a group of its own in the image store."""
    groups = [cache["group"] for cache in CONTINUUM_CACHES.values()]
    assert len(set(groups)) == len(groups)
    assert set(BEAM_MODEL_CACHES) < set(CONTINUUM_CACHES)
