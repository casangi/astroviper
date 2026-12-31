"""Noise-debiased visibility power for relative-error continuum fitting."""

import numpy as np

from astroviper.processing_functions.imaging.weight_statistics import BLOCK_SAMPLES


def visibility_power_sums(visibility, weight, flag, imaging_weight):
    """Sum valid paired-hand counts, statistical weights, power and spatial weights."""
    valid = np.all(
        ~flag & np.isfinite(visibility) & np.isfinite(weight) & (weight > 0),
        axis=-1,
    )
    w = weight[valid].astype(np.float64, copy=False)
    v = visibility[valid].astype(np.complex128, copy=False)
    sums = (w.size, w.sum(), np.sum(w * (v.real**2 + v.imag**2)))
    effective = imaging_weight[valid]
    return (
        *sums,
        np.sum(
            effective, where=np.isfinite(effective) & (effective > 0), dtype=np.float64
        ),
    )


def _signal_and_detection_limit(count, observed):
    # Two units of weighted noise power per complex sample. The plug-in
    # standard error assumes independent circular Gaussian noise.
    signal = observed - 2 * count
    return signal, 6 * np.sqrt(max(signal, 0) + count)


def selected_power_sums(ms, group):
    """Accumulate selected cross-correlations from the already loaded partition."""
    roles = ("correlated_data", "weight", "flag", "weight_imaging")
    totals = np.zeros(len(roles), dtype=np.float64)
    cross = ms.baseline_antenna1_name.values != ms.baseline_antenna2_name.values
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


def apply_channel_relative_error(ps_xdt, group_name):
    """Scale the prepared imaging weights of one output channel in place.

    Sum all selected MS contributions before scaling. The three-sigma floor
    bounds the inverse power even when noise debiasing yields a negative value.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or mapping
        All selected partitions for one output channel. Their prepared imaging
        weights are changed in place before PSF and visibility gridding.
    group_name : str
        Data group registering the observed visibilities and imaging weights.

    Returns
    -------
    dict
        Noise-corrected power, detection limit, sample and weight sums, and
        the scale applied to this channel.
    """
    sums = np.zeros(4)
    for ms in ps_xdt.values():
        group = ms.attrs["data_groups"][group_name]
        sums += selected_power_sums(ms, group)

    count, weight, observed, spatial = sums
    signal, floor = _signal_and_detection_limit(count, observed)
    scale = (
        float((weight / spatial) / max(signal, floor)) if weight and spatial else 1.0
    )
    for ms in ps_xdt.values():
        role = ms.attrs["data_groups"][group_name]["weight_imaging"]
        ms[role].values[:] *= scale
    return {
        "corrected_power_jy2": float(signal / weight) if weight else None,
        "power_floor_jy2": float(floor / weight) if weight else None,
        "natural_weight": float(weight),
        "imaging_weight_sum": float(spatial),
        "n_valid": int(count),
        "detected": bool(count and signal >= floor),
        "weight_scale": scale,
    }


def apply_output_channel_weights(ps_xdt, img_xds, group_name):
    """Apply the relative-error scale of each output channel to its spatial weights.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or mapping
        The task's selected measurement sets. Imaging weights are changed in place.
    img_xds : xarray.Dataset
        Output frequencies and their channel-assignment boundaries.
    group_name : str
        Data group registering visibilities, flags, and statistical and imaging weights.

    Returns
    -------
    dict
        Power diagnostics and applied scale keyed by output frequency in Hz.
    """
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        get_frequency_map,
    )

    frequencies = img_xds.frequency.values
    if len(frequencies) == 1:
        return {
            str(float(frequencies[0])): apply_channel_relative_error(ps_xdt, group_name)
        }

    # Pool every MS and every input channel mapped to an output plane. Basic
    # slices keep the imaging weights writable through to the cached arrays.
    selections = [[] for _ in frequencies]
    for name, ms in ps_xdt.items():
        mapping = get_frequency_map(img_xds, ms)
        for source, output in enumerate(mapping):
            selections[output].append((name, source))
    diagnostics = {}
    for frequency, channels in zip(frequencies, selections, strict=True):
        views = {
            (name, i): ps_xdt[name].isel(frequency=slice(i, i + 1))
            for name, i in channels
        }
        diagnostics[str(float(frequency))] = apply_channel_relative_error(
            views, group_name
        )
    return diagnostics
