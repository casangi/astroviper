"""Read a selected MS partition for the continuum power estimate."""

import os

import xarray as xr

from astroviper.processing_functions.imaging.relative_error_weighting import (
    selected_power_sums,
)


def partition_power_sums(store, name, selection, group):
    """Reduce selected cross-correlations in bounded time blocks."""
    with xr.open_zarr(os.path.join(store, name), chunks=None) as source:
        return selected_power_sums(source.isel(selection or {}), group)
