"""Read a selected MS partition for the continuum power estimate."""

import os

import numpy as np
import xarray as xr

from astroviper.processing_functions.imaging.relative_error_weighting import (
    visibility_power_sums,
)
from astroviper.processing_functions.imaging.weight_statistics import BLOCK_SAMPLES


def partition_power_sums(store, name, selection, group):
    """Reduce selected cross-correlations in bounded time blocks."""
    with xr.open_zarr(os.path.join(store, name), chunks=None) as source:
        return selected_power_sums(source.isel(selection or {}), group)


def selected_power_sums(ms, group, *, include_imaging_weights=False):
    """Accumulate selected cross-correlations from the already loaded partition."""
    roles = ["correlated_data", "weight", "flag"]
    if include_imaging_weights:
        roles.append("weight_imaging")
    totals = np.zeros(len(roles), dtype=np.float64)
    cross = ms.baseline_antenna1_name.values != ms.baseline_antenna2_name.values
    baselines = np.flatnonzero(cross)
    block = max(1, BLOCK_SAMPLES // max(1, cross.sum() * ms.sizes["frequency"] * 2))
    baselines = slice(None) if cross.all() else np.flatnonzero(cross)
    for start in range(0, ms.sizes["time"], block):
        part = ms.isel(time=slice(start, start + block), baseline_id=baselines)
        arrays = [
            part[group[role]]
            .transpose("time", "baseline_id", "frequency", "polarization")
            .values
            for role in roles
        ]
        totals += visibility_power_sums(*arrays)
    return totals
