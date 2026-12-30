"""Noise-debiased visibility power for relative-error continuum fitting."""

import numpy as np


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


def relative_error_factors(group_sums):
    """Normalize inverse debiased signal sums over groups detected at >= 3 sigma."""
    diagnostics = {}
    inverse = {}
    for group, sums in group_sums.items():
        count, weight, observed = sums[:3]
        imaging_weight = sums[3] if len(sums) == 4 else weight
        # Each complex sample contributes two units of weighted noise power.
        signal = observed - 2 * count
        # Plug-in standard error for independent circular Gaussian noise.
        error = 2 * np.sqrt(max(signal, 0) + count)
        detected = bool(count and signal >= 3 * error)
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
