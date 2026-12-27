"""Gaussian-tapered power-law sky component, with the w term.

The unit-flux profile ``r^(-gamma) exp(-r^2 / 2 r_c^2)`` (``0 <= gamma < 2``)
in its face-on frame, inclined by ``inclination`` (axis ratio ``q = cos i``)
with the major axis at position angle ``pa``: the cuspy cores of galaxies,
jets' unresolved bases, or any power law that must be tapered to keep its
flux finite.  ``gamma = 0`` is the circular Gaussian of width ``r_c``.

The profile is a *scale mixture of Gaussians*,

    r^-gamma = int_0^inf t^(gamma/2 - 1) e^{-t r^2} dt / Gamma(gamma/2),

i.e. Gaussians of variance ``sigma^2 = r_c^2 / (1 + tau)`` with the flux
``tau^(gamma/2 - 1) / (1 + tau) dtau / B(gamma/2, 1 - gamma/2)``, ``tau = 2
r_c^2 t``.  The response is the same mixture of the closed-form Gaussian
responses
(:func:`~astroviper.processing_functions.simulation.component_series.gaussian_mixture_response`).
In the tangent plane it is Kummer's function (Weber's integral) of the
deprojected baseline length ``rho``,

    T = 1F1(1 - gamma/2; 1; -2 pi^2 r_c^2 rho^2).
"""

from __future__ import annotations

import numpy as np

from astroviper.processing_functions.simulation.component_series import (
    deprojected_baseline,
    deprojected_sky,
    evaluate_in_blocks,
    gaussian_mixture_response,
)


def _check_power_law(cutoff_radius, index, inclination):
    if not 0.0 < cutoff_radius < np.inf:
        raise ValueError(
            f"tapered power law cutoff_radius must be finite and positive; got {cutoff_radius}."
        )
    if not (0.0 <= index < 2.0):
        raise ValueError(f"tapered power law index must be in [0, 2); got {index}.")
    if not (0.0 <= inclination < np.pi / 2):
        raise ValueError(
            f"tapered power law inclination must be in [0, pi/2) radians; got {inclination}."
        )


def _gaussian_mixture(cutoff_radius, index, log_scale):
    """Variances and logarithmic fluxes of the Gaussians that add up to the tapered power law.

    The trapezoidal rule in ``x = ln(tau)`` for the integral of the module
    docstring, with the step ``h = 0.3``.  For ``|Im x| < a < pi/2`` a Gaussian
    response is at most ``1 / cos(a)`` for every baseline, ``w`` and
    inclination, so the error is below ``2 sqrt(2) exp(-2 pi a / h) / cos(a)``:
    ``8e-13`` at the best ``a``.

    ``log_scale`` is at least ``ln(1 + 2 pi^2 r_c^2 |k|^2 + 2 pi r_c^2 |w|)``.
    Below ``x = -25`` the variance is ``r_c^2``, and above ``x = log_scale +
    25`` the response of the Gaussian is 1, both to 1.4e-11.  There the fluxes
    are geometric series; the end nodes carry their sums.
    """
    if index == 0.0:
        return np.array([cutoff_radius**2]), np.zeros(1)
    step = 0.3
    x = np.arange(-25.0, 25.0 + log_scale + step, step)
    log_flux = 0.5 * index * x - np.log1p(np.exp(x))
    log_flux[0] -= np.log(-np.expm1(-0.5 * index * step))
    log_flux[-1] -= np.log(-np.expm1((0.5 * index - 1.0) * step))
    log_flux -= np.log(np.sum(np.exp(log_flux)))  # unit flux
    return cutoff_radius**2 / (1.0 + np.exp(x)), log_flux


def tapered_power_law_uv_response(
    u, v, cutoff_radius, index, inclination=0.0, pa=0.0, w=0.0
) -> np.ndarray:
    """Normalised visibility of a unit-flux inclined Gaussian-tapered power law, with the w term.

    Parameters
    ----------
    u, v, w : numpy.ndarray (broadcastable), wavelengths
        Baseline coordinates in the frame of the component; ``w = 0``
        (default) is the tangent-plane approximation.
    cutoff_radius : float, radians
        Width ``r_c`` of the Gaussian taper.
    index : float
        Power-law index ``gamma`` in ``[0, 2)``.
    inclination : float, radians
        ``0`` face-on; the minor axis is ``cos(inclination)`` times the major axis.
    pa : float, radians
        Position angle of the major axis, from ``+m`` towards ``+l``.

    Returns
    -------
    numpy.ndarray
        Broadcast shape of ``u``, ``v`` and ``w``; real when ``w`` is
        identically zero, complex otherwise.
    """
    cutoff_radius = float(cutoff_radius)
    index = float(index)
    inclination = float(inclination)
    _check_power_law(cutoff_radius, index, inclination)
    q = float(np.cos(inclination))

    def response(u, v, w):
        k1, k2 = deprojected_baseline(u, v, pa, q)
        decay = 2.0 * np.pi**2 * cutoff_radius**2 * (k1**2 + k2**2)
        # Baselines with the same log_scale, rounded up to a multiple of 4, share the Gaussians.
        log_scale = np.log1p(decay + 2.0 * np.pi * cutoff_radius**2 * np.abs(w))
        log_scale = 4.0 * np.ceil(log_scale / 4.0)
        result = np.full(w.size, np.nan, dtype=np.complex128)
        for value in np.unique(log_scale[np.isfinite(log_scale)]):
            i = log_scale == value
            mixture = _gaussian_mixture(cutoff_radius, index, value)
            result[i] = gaussian_mixture_response(
                k1[i], k2[i], w[i], q * q * w[i], *mixture
            )
        return result

    result = evaluate_in_blocks(response, u, v, w)
    return result if np.any(w) else result.real


def tapered_power_law_image(l, m, cutoff_radius, index, inclination=0.0, pa=0.0):  # noqa: E741
    """Unit-total-flux surface brightness ``C r^-gamma exp(-r^2 / 2 r_c^2) / q`` (per steradian).

    ``C = 1 / (pi (2 r_c^2)^(1 - gamma/2) Gamma(1 - gamma/2))``.  For ``gamma > 0``
    the brightness is ``inf`` at the centre; its integral over a pixel is finite
    (:func:`~astroviper.processing_functions.simulation.sky_components.sky_model_image`).
    """
    from scipy.special import gamma as gamma_function

    cutoff_radius = float(cutoff_radius)
    index = float(index)
    inclination = float(inclination)
    _check_power_law(cutoff_radius, index, inclination)
    q = float(np.cos(inclination))
    x, y = deprojected_sky(l, m, pa, q)
    r = np.sqrt(x**2 + y**2)
    norm = (
        np.pi
        * (2.0 * cutoff_radius**2) ** (1.0 - index / 2.0)
        * gamma_function(1.0 - index / 2.0)
    )
    with np.errstate(divide="ignore"):
        radial = r ** (-index) if index > 0.0 else np.ones_like(r)
    return radial * np.exp(-0.5 * r**2 / cutoff_radius**2) / (norm * q)
