"""Noise-debiased visibility power for relative-error continuum fitting."""

import numpy as np

from astroviper.processing_functions.imaging.weight_statistics import BLOCK_SAMPLES


def visibility_power_sums(visibility, weight, flag, imaging_weight=None):
    """Sum valid paired-hand samples, optionally including prepared spatial weights.

    Power uses each hand's inverse noise variance. The global driver also
    supplies the actual (equalized and density-weighted) imaging weights.
    """
    valid = np.all(
        ~flag & np.isfinite(visibility) & np.isfinite(weight) & (weight > 0),
        axis=-1,
    )
    w = weight[valid].astype(np.float64, copy=False)
    if imaging_weight is None and not np.allclose(w[:, 0], w[:, 1], atol=0):
        raise ValueError(
            "relative_error requires equal statistical weights in both parallel hands."
        )
    v = visibility[valid].astype(np.complex128, copy=False)
    sums = (w.size, w.sum(), np.sum(w * (v.real**2 + v.imag**2)))
    if imaging_weight is None:
        return sums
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


def relative_error_factors(group_sums):
    """Normalize inverse debiased signal sums over groups detected at >= 3 sigma."""
    diagnostics = {}
    inverse = {}
    for group, sums in group_sums.items():
        count, weight, observed = sums[:3]
        imaging_weight = sums[3] if len(sums) == 4 else weight
        signal, limit = _signal_and_detection_limit(count, observed)
        detected = bool(count and signal >= limit)
        diagnostics[group] = {
            "corrected_power_jy2": float(signal / weight) if weight else None,
            "natural_weight": float(weight),
            "imaging_weight_sum": float(imaging_weight),
            "n_valid": int(count),
            "detected": detected,
            "weight_scale": 1.0,
        }
        if detected and imaging_weight > 0:
            inverse[group] = (weight / imaging_weight) / signal
    if inverse:
        median = np.median(list(inverse.values()))
        for group, value in inverse.items():
            diagnostics[group]["weight_scale"] = float(
                np.clip(value / median, 1e-3, 1e3)
            )
    return diagnostics


def selected_power_sums(ms, group, *, include_imaging_weights=False):
    """Accumulate selected cross-correlations from the already loaded partition."""
    roles = ["correlated_data", "weight", "flag"]
    if include_imaging_weights:
        roles.append("weight_imaging")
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
        sums += selected_power_sums(ms, group, include_imaging_weights=True)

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
