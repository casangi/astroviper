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
    totals = np.zeros(3, dtype=np.float64)
    with xr.open_zarr(os.path.join(store, name), chunks=None) as source:
        ms = source.isel(selection or {})
        cross = ms.baseline_antenna1_name.values != ms.baseline_antenna2_name.values
        baselines = np.flatnonzero(cross)
        block = max(1, BLOCK_SAMPLES // max(1, cross.sum() * ms.sizes["frequency"] * 2))
        for start in range(0, ms.sizes["time"], block):
            part = ms.isel(
                time=slice(start, start + block), baseline_id=baselines
            )
            arrays = [
                part[group[role]]
                .transpose("time", "baseline_id", "frequency", "polarization")
                .values
                for role in ("correlated_data", "weight", "flag")
            ]
            totals += visibility_power_sums(*arrays)
    return totals
