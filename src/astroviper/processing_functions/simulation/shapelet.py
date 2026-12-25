"""Cartesian (Gauss-Hermite) shapelet sky component, with the w term.

Shapelets (Refregier 2003) expand a compact source in the orthonormal basis

    phi_n(x; beta) = [2^n n! sqrt(pi) beta]^(-1/2) H_n(x / beta) exp(-x^2 / 2 beta^2)

(``H_n`` the physicists' Hermite polynomials), one factor per axis:
``b(x, y) = sum c_{n1 n2} phi_{n1}(x; beta_1) phi_{n2}(y; beta_2) / N_c`` with
``N_c`` the integral of the raw expansion, so that the component has unit
flux whatever the coefficients (the coefficients must not integrate to zero).
The first axis ``x`` is along position angle ``pa`` (``+m`` for ``pa = 0``),
the second axis ``y`` is perpendicular (``+l`` for ``pa = 0``).  This is the
generic "arbitrary compact morphology" component: a few coefficients describe
lopsided, boxy or multi-lobed sources that no other analytic component fits,
and image fits with shapelet codes can be imported directly.

The phase of the w term is a product of one factor per axis too, so the
response is the same sum with the integrals

    F_n(k) = int phi_n(x; beta) exp(2 pi i k x - i pi w x^2) dx

in the place of ``phi_n``.  ``F_0`` is the response of a Gaussian.  The integral
of the derivative of the integrand is zero, and ``x phi_n`` and ``phi_n'`` are
combinations of ``phi_(n-1)`` and ``phi_(n+1)``.  This gives the recurrence

    sqrt(n + 1) F_(n+1) = 2 pi i beta k sqrt(2) g F_n + (2 g - 1) sqrt(n) F_(n-1)

with ``g = 1 / (1 + 2 pi i w beta^2)``.  The w term is therefore exact.
"""

from __future__ import annotations

import numpy as np

from astroviper.processing_functions.simulation.component_series import (
    deprojected_baseline,
    deprojected_sky,
    evaluate_in_blocks,
    gaussian_width_factor,
)

MAX_ORDER = 40


def _check_shapelet(scale, coefficients):
    scale = np.atleast_1d(np.asarray(scale, dtype=np.float64)).ravel()
    if scale.size == 1:
        scale = np.repeat(scale, 2)
    if scale.size != 2 or not np.all((scale > 0.0) & (scale < np.inf)):
        raise ValueError(
            "shapelet scale must be a finite positive width or a pair [beta_1, beta_2]; "
            f"got {scale}."
        )
    coefficients = np.atleast_2d(np.asarray(coefficients, dtype=np.float64))
    if (
        coefficients.ndim != 2
        or coefficients.size == 0
        or not np.all(np.isfinite(coefficients))
    ):
        raise ValueError(
            "shapelet coefficients must be a finite 2-D array [n_1 + 1, n_2 + 1]; "
            f"got {coefficients}."
        )
    if max(coefficients.shape) - 1 > MAX_ORDER:
        raise ValueError(f"shapelet orders above {MAX_ORDER} are not supported.")
    return scale, coefficients


def _hermite_transform_1d(k, w, beta, n_max):
    """``F_n(k)`` of the module docstring for ``n = 0 .. n_max``: complex array ``[n_max + 1, *k.shape]``.

    ``|F_n(k)| = sqrt(2 pi beta |g|) |phi_n(2 pi beta |g| k; 1)|``: the size of
    ``F_n`` is that of a Hermite function of a real number.  So the recurrence is
    stable upwards for every ``k`` and ``w``, as it is for these functions.  For
    ``pi beta^2 |w|`` and ``2 pi beta |k|`` up to 1000 the error of the response
    of each ``phi_n`` is below 1e-12.
    """
    g = gaussian_width_factor(w, beta**2)
    y = 2.0 * np.pi * beta * k
    first, second = 1j * np.sqrt(2.0) * g * y, 2.0 * g - 1.0
    transforms = np.zeros((n_max + 1, *k.shape), dtype=np.complex128)
    transforms[0] = np.pi**0.25 * np.sqrt(2.0 * beta * g) * np.exp(-0.5 * g * y**2)
    for n in range(n_max):  # for n = 0 the last row, F_(-1), is still zero
        total = first * transforms[n] + np.sqrt(n) * second * transforms[n - 1]
        transforms[n + 1] = total / np.sqrt(n + 1.0)
    return transforms


def shapelet_uv_response(u, v, scale, coefficients, pa=0.0, w=0.0) -> np.ndarray:
    """Normalised visibility of a unit-flux Cartesian shapelet expansion, with the w term.

    Parameters
    ----------
    u, v, w : numpy.ndarray (broadcastable), wavelengths
        Baseline coordinates in the frame of the component; ``w = 0``
        (default) is the tangent-plane approximation.
    scale : float or [2] floats, radians
        Shapelet scale ``beta`` (one value for both axes, or ``[beta_1, beta_2]``).
    coefficients : array_like, [n_1 + 1, n_2 + 1]
        Real shapelet coefficients ``c_{n1 n2}``; the expansion is normalised
        to unit flux, so only their ratios matter.
    pa : float, radians
        Position angle of the first axis, from ``+m`` towards ``+l``.

    Returns
    -------
    numpy.ndarray of complex, broadcast shape of ``u``, ``v`` and ``w``.
    """
    scale, coefficients = _check_shapelet(scale, coefficients)
    weights = coefficients / _raw_flux(scale, coefficients)
    n_1, n_2 = weights.shape

    def response(u, v, w):
        k1, k2 = deprojected_baseline(u, v, pa, 1.0)
        f1 = _hermite_transform_1d(k1, w, scale[0], n_1 - 1)
        f2 = _hermite_transform_1d(k2, w, scale[1], n_2 - 1)
        return np.sum((weights.T @ f1) * f2, axis=0)

    return evaluate_in_blocks(response, u, v, w, n_node=max(n_1, n_2))


def _raw_flux(scale, coefficients):
    """Integral of the raw expansion (its response at the origin)."""
    zero = np.zeros(())
    f1 = _hermite_transform_1d(zero, zero, scale[0], coefficients.shape[0] - 1)
    f2 = _hermite_transform_1d(zero, zero, scale[1], coefficients.shape[1] - 1)
    fluxes = coefficients * np.outer(f1, f2).real
    flux = np.sum(fluxes)
    # below this limit the rounding errors of the sum are more than 1e-9 of the flux
    if abs(flux) <= 1e-7 * np.sum(np.abs(fluxes)):
        raise ValueError(
            "shapelet coefficients integrate to zero flux; the component cannot be normalised."
        )
    return flux


def _hermite_functions_1d(x, beta, n_max):
    """``phi_n(x; beta)`` for ``n = 0 .. n_max``: array ``[n_max + 1, *x.shape]``."""
    from math import factorial

    x = np.asarray(x, dtype=np.float64)
    t = x / beta
    hermite = np.empty((n_max + 1,) + x.shape, dtype=np.float64)
    hermite[0] = 1.0
    if n_max >= 1:
        hermite[1] = 2.0 * t
    for j in range(2, n_max + 1):
        hermite[j] = 2.0 * t * hermite[j - 1] - 2.0 * (j - 1) * hermite[j - 2]
    envelope = np.exp(-0.5 * t**2)
    out = np.empty_like(hermite)
    for n in range(n_max + 1):
        out[n] = (
            hermite[n]
            * envelope
            / np.sqrt(2.0**n * factorial(n) * np.sqrt(np.pi) * beta)
        )
    return out


def shapelet_image(l, m, scale, coefficients, pa=0.0) -> np.ndarray:  # noqa: E741
    """Unit-total-flux surface brightness of the shapelet expansion (per steradian)."""
    scale, coefficients = _check_shapelet(scale, coefficients)
    x, y = deprojected_sky(l, m, pa, 1.0)
    shape = np.broadcast(x, y).shape
    p1 = _hermite_functions_1d(
        np.broadcast_to(x, shape), scale[0], coefficients.shape[0] - 1
    )
    p2 = _hermite_functions_1d(
        np.broadcast_to(y, shape), scale[1], coefficients.shape[1] - 1
    )
    return np.einsum("ij,i...,j...->...", coefficients, p1, p2) / _raw_flux(
        scale, coefficients
    )
