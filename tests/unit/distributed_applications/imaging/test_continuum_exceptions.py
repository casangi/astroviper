"""Malformed map results are rejected before continuum reduction."""

import pandas as pd
import pytest
import xarray as xr

from astroviper.distributed_applications.imaging.image_continuum_single_field import (
    combine_continuum_chunks,
)


def _leaf():
    return {"image": xr.Dataset(), "timing_node_tasks": pd.DataFrame({"task_id": [0]})}


@pytest.mark.parametrize(
    "fault,error,message",
    [
        ("type", TypeError, "dictionary"),
        ("timing", KeyError, "timing_node_tasks"),
        ("image", KeyError, "image"),
        ("image_type", TypeError, "Dataset"),
        ("weight_task", KeyError, "task_id"),
        ("weight_mapping", TypeError, "mapping"),
        ("weight_child", TypeError, "dictionary"),
        ("empty_weights", ValueError, "empty"),
        ("pb_mapping", TypeError, "pb_cache_mapping"),
        ("grid_mapping", TypeError, "observed_visibility_grid_mapping"),
    ],
)
def test_reducer_rejects_incomplete_or_malformed_results(fault, error, message):
    leaf = _leaf()
    if fault == "type":
        leaf = None
    elif fault == "timing":
        del leaf["timing_node_tasks"]
    elif fault == "image":
        del leaf["image"]
    elif fault == "image_type":
        leaf["image"] = None
    elif fault == "weight_task":
        leaf["weight_datasets"] = {}
    elif fault == "weight_mapping":
        leaf["weight_cache_mapping"] = []
    elif fault == "weight_child":
        leaf["weight_cache_mapping"] = {0: []}
    elif fault == "empty_weights":
        leaf["weight_cache_mapping"] = {0: {}}
    elif fault == "pb_mapping":
        leaf["pb_cache_mapping"] = []
    else:
        leaf["observed_visibility_grid_mapping"] = []
    with pytest.raises(error, match=message):
        combine_continuum_chunks(
            [leaf], {"imager": "continuum_single_field", "additive_variables": []}
        )


@pytest.mark.parametrize("kind", ["weight_cache_mapping", "pb_cache_mapping", "pb_xds"])
def test_reducer_rejects_duplicate_weight_and_beam_cache_ownership(kind):
    leaves = [_leaf(), _leaf()]
    for leaf in leaves:
        leaf["task_id"] = 0
        if kind == "weight_cache_mapping":
            leaf[kind] = {0: {"child": xr.Dataset()}}
        elif kind == "pb_cache_mapping":
            leaf[kind] = {0: xr.Dataset()}
        else:
            leaf[kind] = xr.Dataset()
    with pytest.raises(ValueError, match="Duplicate"):
        combine_continuum_chunks(
            leaves, {"imager": "continuum_mvc_single_field", "additive_variables": []}
        )
