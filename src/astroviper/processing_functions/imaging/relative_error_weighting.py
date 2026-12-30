"""Noise-debiased visibility power for relative-error continuum fitting."""

import numpy as np


def visibility_power_sums(visibility, weight, flag):
    """Return additive count, weight and weighted complex power of valid pairs."""
    valid = np.all(
        ~flag & np.isfinite(visibility) & np.isfinite(weight) & (weight > 0),
        axis=-1,
    )
    w = weight[valid].astype(np.float64, copy=False)
    if not np.allclose(w[:, 0], w[:, 1], atol=0):
        raise ValueError(
            "relative_error requires equal statistical weights in both parallel hands."
        )
    v = visibility[valid].astype(np.complex128, copy=False)
    return w.size, w.sum(), np.sum(w * (v.real**2 + v.imag**2))


def relative_error_factors(group_sums):
    """Normalize inverse debiased signal sums over groups detected at >= 3 sigma."""
    diagnostics = {}
    inverse = {}
    for group, (count, weight, observed) in group_sums.items():
        # Each complex sample contributes two units of weighted noise power.
        signal = observed - 2 * count
        # Plug-in standard error for independent circular Gaussian noise.
        error = 2 * np.sqrt(max(signal, 0) + count)
        detected = bool(count and signal >= 3 * error)
        diagnostics[group] = {
            "corrected_power_jy2": float(signal / weight) if weight else None,
            "natural_weight": float(weight),
            "n_valid": int(count),
            "detected": detected,
            "weight_scale": 1.0,
        }
        if detected:
            inverse[group] = 1 / signal
    if inverse:
        median = np.median(list(inverse.values()))
        for group, value in inverse.items():
            diagnostics[group]["weight_scale"] = float(
                np.clip(value / median, 1e-3, 1e3)
            )
    return diagnostics
