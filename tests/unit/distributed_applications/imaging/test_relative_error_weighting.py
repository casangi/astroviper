"""Distributed band factors use only the samples selected for imaging."""

import dask
import numpy as np
import pytest
import xarray as xr

from astroviper.distributed_applications.imaging.image_continuum_single_field import (
    _relative_error_weights,
    combine_continuum_imaging_weight_chunks,
)
from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_SINGLE_FIELD,
    CUBE_SINGLE_FIELD,
    check_residual_update,
)
from astroviper.processing_functions.imaging.relative_error_weighting import (
    relative_error_factors,
    visibility_power_sums,
)


def test_grouped_weights_are_independent_of_partitioning(tmp_path):
    data_group = {"correlated_data": "V", "weight": "W", "flag": "F"}
    dims = ("time", "baseline_id", "frequency", "polarization")
    datasets = {}
    for name, signal in [("a", 4), ("b", 6), ("c", 20), ("weak", 0)]:
        shape = (2, 2, 3, 2)
        visibility = np.full(shape, complex(signal, 0))
        visibility[:, 1] = 500  # autocorrelations
        visibility[:, :, 2] = 900  # channel outside selection
        flags = np.zeros(shape, dtype=bool)
        flags[0, 0, 0, 1] = True  # drop both hands
        ds = xr.Dataset(
            {"V": (dims, visibility), "W": (dims, np.ones(shape)), "F": (dims, flags)},
            coords={
                "frequency": ("frequency", [1, 2, 3], {"spectral_window_name": name}),
                "baseline_antenna1_name": ("baseline_id", ["A", "A"]),
                "baseline_antenna2_name": ("baseline_id", ["B", "A"]),
            },
        )
        ds.to_zarr(tmp_path / name)
        datasets[name] = ds
    groups = {"a": "low", "b": "low"}
    for pieces in [[slice(0, 2)], [slice(0, 1), slice(1, 2)]]:
        tasks = {
            i: {"data_selection": {name: {"frequency": piece} for name in datasets}}
            for i, piece in enumerate(pieces)
        }
        with dask.config.set(scheduler="synchronous"):
            scales, report = _relative_error_weights(
                tmp_path, datasets, tasks, data_group, groups
            )
        low, high = 6 * (4**2 + 6**2 - 4), 6 * (20**2 - 2)
        norm = np.median([1 / low, 1 / high])
        assert scales == pytest.approx(
            {"a": 1 / low / norm, "b": 1 / low / norm, "c": 1 / high / norm, "weak": 1}
        )
        assert report["low"]["n_valid"] == 12
        assert not report["weak"]["detected"]


def test_missing_and_unequal_weights():
    assert relative_error_factors({"empty": (0, 0, 0)})["empty"]["weight_scale"] == 1
    with pytest.raises(ValueError, match="equal statistical weights"):
        visibility_power_sums(
            np.ones((1, 2)), np.array([[1, 2]]), np.zeros((1, 2), bool)
        )


@pytest.mark.parametrize(
    "mode,weights",
    [
        (CUBE_SINGLE_FIELD, {"spectral_weighting": "relative_error"}),
        (
            CONTINUUM_SINGLE_FIELD,
            {"weighting": "briggs", "spectral_weighting": "relative_error"},
        ),
        (CONTINUUM_SINGLE_FIELD, {"spectral_weighting": "unknown"}),
        (CONTINUUM_SINGLE_FIELD, {"spectral_groups": {"a": "low"}}),
    ],
)
def test_invalid_spectral_settings(mode, weights):
    with pytest.raises(ValueError, match="spectral_|imaging-weight"):
        check_residual_update({"imaging_weights_params": weights}, mode=mode)


@pytest.mark.parametrize("method", ["uniform", "briggs"])
def test_global_weights_and_reduced_power_sums(method):
    weights = {
        "weighting": method,
        "weighting_scope": "global",
        "spectral_weighting": "relative_error",
    }
    if method == "briggs":
        weights["robust"] = 0.0
    check_residual_update(
        {"imaging_weights_params": weights}, mode=CONTINUUM_SINGLE_FIELD
    )
    # a, b have the same measured signal power but distinct spatial weight sums.
    # Use a partial reduction as an input to catch dropped tree-level statistics.
    leaves = [
        {
            "task_id": i,
            "timing_node_tasks": None,
            "weight_datasets": {},
            "power_sums": {k: np.array([5, 10, 1010, A])},
        }
        for i, (k, A) in enumerate([("a", 1), ("b", 3), ("a", 1)])
    ]
    partial = combine_continuum_imaging_weight_chunks(leaves[:2], {})
    reduced = combine_continuum_imaging_weight_chunks([partial, leaves[2]], {})
    report = relative_error_factors(reduced["power_sums"])
    assert (
        report["a"]["corrected_power_jy2"] == report["b"]["corrected_power_jy2"] == 100
    )
    assert report["a"]["n_valid"] == 10
    assert report["a"]["weight_scale"] / report["b"]["weight_scale"] == pytest.approx(
        1.5
    )


def test_global_power_uses_raw_weights_and_paired_flags():
    vis = np.array([[3j, 2], [2, 9], [1, 4]])
    raw = np.array([[2, 3], [1, 2], [1, 5]])
    flags = np.array([[False, False], [True, False], [False, False]])
    imaging = np.array([[1.0, 1.0], [50.0, 50.0], [0.25, 0.25]])
    assert visibility_power_sums(vis, raw, flags, imaging) == (4, 11, 111, 2.5)


@pytest.mark.parametrize("method", ["natural", "briggs", "uniform"])
def test_channel_relative_error_supports_both_continuum_scopes(method):
    weights = {"weighting": method, "spectral_weighting": "relative_error_channel"}
    if method == "briggs":
        weights["robust"] = 0
    check_residual_update(
        {"imaging_weights_params": weights}, mode=CONTINUUM_SINGLE_FIELD
    )
    check_residual_update(
        {"imaging_weights_params": {**weights, "weighting_scope": "global"}},
        mode=CONTINUUM_SINGLE_FIELD,
    )
    with pytest.raises(ValueError, match="spectral_groups"):
        check_residual_update(
            {"imaging_weights_params": {**weights, "spectral_groups": {"a": "low"}}},
            mode=CONTINUUM_SINGLE_FIELD,
        )
    with pytest.raises(ValueError, match="imaging-weight"):
        check_residual_update(
            {"imaging_weights_params": weights}, mode=CUBE_SINGLE_FIELD
        )
