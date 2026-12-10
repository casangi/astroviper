"""Unit tests for the store functions of :mod:`astroviper.utils.continuum_cache`."""

import numpy as np
import pytest
import zarr

from astroviper.utils.continuum_cache import (
    CONTINUUM_CACHES,
    cache_array_dims,
    create_cache_arrays,
    open_cache_group,
    remove_cache_group,
    replace_cache_group,
    stored_coordinate_indexer,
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
