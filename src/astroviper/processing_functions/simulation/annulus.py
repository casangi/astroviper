"""Uniform annulus sky component (a ring of finite width), with the w term.

A uniform ring between the radii ``inner_radius`` and ``radius`` in its
face-on frame, inclined by ``inclination`` (axis ratio ``q = cos i``) with the
major axis at position angle ``pa`` and optionally convolved with a circular
Gaussian of FWHM ``fwhm`` (in the face-on frame; the whole blurred image is
stretched, as for the Gaussian ring).  ``inner_radius = 0`` is the uniform
disk; a narrow annulus approaches the thin ring.  Shells of supernova
remnants and planetary nebulae, the "uniform annulus" black-hole models and
finite-width protoplanetary rings are the intended uses.

The annulus is the difference of two concentric uniform disks, so its w-term
response is ``[R^2 T_disk(R) - R_in^2 T_disk(R_in)] / (R^2 - R_in^2)`` with
both disks evaluated by
:func:`~astroviper.processing_functions.simulation.component_series.disk_response`.
In the tangent plane: ``[R^2 2J_1(2 pi R rho)/(2 pi R rho) - R_in^2 2J_1(2 pi
R_in rho)/(2 pi R_in rho)] / (R^2 - R_in^2)`` with ``rho`` the deprojected
baseline length.
"""

from __future__ import annotations

import numpy as np

from astroviper.processing_functions.simulation.component_pixel_flux import (
    blurred_disk_brightness,
)
from astroviper.processing_functions.simulation.component_series import (
    deprojected_baseline,
    deprojected_sky,
    disk_response,
    evaluate_in_blocks,
)
from astroviper.processing_functions.simulation.gaussian_source import FWHM_TO_SIGMA


def _check_annulus(radius, inner_radius, inclination, fwhm):
    if not 0.0 <= inner_radius < radius < np.inf:
        raise ValueError(
            "annulus needs finite 0 <= inner_radius < radius; "
            f"got radius={radius}, inner_radius={inner_radius}."
        )
    if not (0.0 <= inclination < np.pi / 2):
        raise ValueError(
            f"annulus inclination must be in [0, pi/2) radians; got {inclination}."
        )
    if not 0.0 <= fwhm < np.inf:
        raise ValueError(f"annulus fwhm must be finite and non-negative; got {fwhm}.")


def annulus_uv_response(
    u,
    v,
    radius,
    inner_radius,
    inclination=0.0,
    pa=0.0,
    fwhm=0.0,
    w=0.0,
) -> np.ndarray:
    """Normalised visibility of a unit-flux (blurred, inclined) uniform annulus, with the w term.

    Parameters
    ----------
    u, v, w : numpy.ndarray (broadcastable), wavelengths
        Baseline coordinates in the frame of the component; ``w = 0``
        (default) is the tangent-plane approximation.
    radius, inner_radius : float, radians
        Outer and inner radii in the face-on frame (``0 <= inner < outer``).
    inclination : float, radians
        ``0`` face-on; the minor axis is ``cos(inclination)`` times the major axis.
    pa : float, radians
        Position angle of the major axis, from ``+m`` towards ``+l``.
    fwhm : float, radians
        FWHM of the circular Gaussian the annulus is convolved with.

    Returns
    -------
    numpy.ndarray of complex, broadcast shape of ``u``, ``v`` and ``w``.

    Raises
    ------
    ValueError
        If ``radius - inner_radius`` is less than ``1e-5 radius``.  The error of
        the difference of the two disks grows with ``radius / (radius -
        inner_radius)``, to 6e-10 at this limit.  Use a ring
        (:mod:`~astroviper.processing_functions.simulation.gaussian_ring`).
    """
    radius = float(radius)
    inner_radius = float(inner_radius)
    inclination = float(inclination)
    fwhm = float(fwhm)
    _check_annulus(radius, inner_radius, inclination, fwhm)
    if radius - inner_radius < 1e-5 * radius:
        raise ValueError(
            "annulus response needs radius - inner_radius >= 1e-5 radius (use a ring); "
            f"got radius={radius}, inner_radius={inner_radius}."
        )
    q = float(np.cos(inclination))
    sigma2 = (fwhm * FWHM_TO_SIGMA) ** 2

    def response(u, v, w):
        k1, k2 = deprojected_baseline(u, v, pa, q)
        total = radius**2 * disk_response(k1, k2, w, q, radius, 1.0, sigma2)
        if inner_radius > 0.0:
            inner = disk_response(k1, k2, w, q, inner_radius, 1.0, sigma2)
            total -= inner_radius**2 * inner
        return total / (radius**2 - inner_radius**2)

    return evaluate_in_blocks(response, u, v, w)


def annulus_image(l, m, radius, inner_radius, inclination=0.0, pa=0.0, fwhm=0.0):  # noqa: E741
    """Unit-total-flux surface brightness of a (blurred, inclined) uniform annulus (per steradian)."""
    radius = float(radius)
    inner_radius = float(inner_radius)
    inclination = float(inclination)
    fwhm = float(fwhm)
    _check_annulus(radius, inner_radius, inclination, fwhm)
    q = float(np.cos(inclination))
    x, y = deprojected_sky(l, m, pa, q)
    r = np.sqrt(x**2 + y**2)
    if fwhm > 0.0:
        sigma = fwhm * FWHM_TO_SIGMA
        return blurred_disk_brightness(r, radius, inner_radius, 1.0, sigma) / q
    norm = np.pi * (radius**2 - inner_radius**2) * q
    return ((r >= inner_radius) & (r < radius)).astype(np.float64) / norm
