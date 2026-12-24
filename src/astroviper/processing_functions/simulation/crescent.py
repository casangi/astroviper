"""Crescent sky component (Kamruddin & Dexter 2013), with the w term.

A uniform disk of radius ``R`` from which a smaller uniform disk of radius
``R_in``, displaced by ``offset`` from the centre, is removed (or dimmed to a
``floor`` fraction of the crescent brightness), optionally convolved with a
circular Gaussian of FWHM ``fwhm``: the geometric model of the Event Horizon
Telescope's black-hole shadow images (EHT Collaboration 2019, Paper IV,
"crescent" / ``eht-imaging``'s ``crescent`` and ``blurred_crescent``).  The
brightness asymmetry points at position angle ``pa`` (the thick, bright side
of the crescent; the hole is displaced towards ``pa + 180 deg``).

Unit flux: ``b = [Theta(R - |r|) - (1 - f) Theta(R_in - |r - a|)] /
(pi (R^2 - (1 - f) R_in^2))`` with ``a`` the displacement vector.  Because
the displaced disk is a translate, its w-term response follows exactly from
the centred one,

    int b(r - a) e^{-i pi w r^2} e^{2 pi i k.r} dA
        = e^{2 pi i k.a - i pi w a^2} T_disk(k - w a; w),

so the crescent is two evaluations of the uniform disk
(:func:`~astroviper.processing_functions.simulation.component_series.disk_response`),
each with the blur.
In the tangent plane this reduces to the familiar difference of two Airy
patterns, ``[R^2 2J_1(x)/x - (1 - f) R_in^2 e^{2 pi i k.a} 2J_1(x_in)/x_in] /
(R^2 - (1 - f) R_in^2)``.
"""

from __future__ import annotations

import numpy as np

from astroviper.processing_functions.simulation.component_pixel_flux import (
    blurred_disk_brightness,
)
from astroviper.processing_functions.simulation.component_series import (
    direction,
    disk_response,
    evaluate_in_blocks,
)
from astroviper.processing_functions.simulation.gaussian_source import FWHM_TO_SIGMA


def _check_crescent(radius, inner_radius, offset, floor, fwhm):
    if not 0.0 <= inner_radius < radius < np.inf:
        raise ValueError(
            "crescent needs finite 0 <= inner_radius < radius; "
            f"got radius={radius}, inner_radius={inner_radius}."
        )
    # a hole that touches the rim is inside, also after the three numbers were rounded
    if not (offset >= 0.0 and inner_radius + offset <= radius * (1.0 + 1e-12)):
        raise ValueError(
            "crescent needs 0 <= offset <= radius - inner_radius (the hole stays inside the "
            f"disk); got radius={radius}, inner_radius={inner_radius}, offset={offset}."
        )
    if not (0.0 <= floor <= 1.0):
        raise ValueError(f"crescent floor must be in [0, 1]; got {floor}.")
    if not 0.0 <= fwhm < np.inf:
        raise ValueError(f"crescent fwhm must be finite and non-negative; got {fwhm}.")


def _displacement(offset, pa):
    """Displacement ``(a_l, a_m)`` of the hole: towards ``pa + pi`` (away from the bright side)."""
    sin_pa, cos_pa = direction(pa)
    return -offset * sin_pa, -offset * cos_pa


def crescent_uv_response(
    u,
    v,
    radius,
    inner_radius,
    offset,
    pa=0.0,
    floor=0.0,
    fwhm=0.0,
    w=0.0,
) -> np.ndarray:
    """Normalised visibility of a unit-flux (blurred) crescent, with the w term.

    Parameters
    ----------
    u, v, w : numpy.ndarray (broadcastable), wavelengths
        Baseline coordinates in the frame of the component; ``w = 0``
        (default) is the tangent-plane approximation.
    radius : float, radians
        Radius of the outer uniform disk.
    inner_radius : float, radians
        Radius of the removed (or dimmed) inner disk, ``< radius``.
    offset : float, radians
        Displacement of the inner disk from the centre,
        ``0 <= offset <= radius - inner_radius``.
    pa : float, radians
        Position angle of the bright (thick) side of the crescent, from ``+m``
        towards ``+l``.
    floor : float
        Brightness inside the inner disk as a fraction of the crescent
        brightness (``0``: empty hole, ``1``: a uniform disk).
    fwhm : float, radians
        FWHM of the circular Gaussian the crescent is convolved with.

    Returns
    -------
    numpy.ndarray of complex, broadcast shape of ``u``, ``v`` and ``w``.

    Raises
    ------
    ValueError
        If the inner disk removes all but ``2e-5`` of the flux of the outer
        disk.  The error of the difference of the two grows with the inverse of
        this fraction, to 6e-10 at this limit.
    """
    radius = float(radius)
    inner_radius = float(inner_radius)
    offset = float(offset)
    floor = float(floor)
    fwhm = float(fwhm)
    _check_crescent(radius, inner_radius, offset, floor, fwhm)
    sigma2 = (fwhm * FWHM_TO_SIGMA) ** 2
    weight_inner = (1.0 - floor) * inner_radius**2
    if radius**2 - weight_inner < 2e-5 * radius**2:
        raise ValueError(
            "crescent response needs radius^2 - (1 - floor) inner_radius^2 >= 2e-5 radius^2; "
            f"got radius={radius}, inner_radius={inner_radius}, floor={floor}."
        )
    a_l, a_m = _displacement(offset, pa)

    def response(u, v, w):
        total = radius**2 * disk_response(u, v, w, 1.0, radius, 1.0, sigma2)
        if weight_inner > 0.0:
            k1, k2 = u - w * a_l, v - w * a_m
            inner = disk_response(k1, k2, w, 1.0, inner_radius, 1.0, sigma2)
            shift = np.exp(1j * np.pi * (2.0 * (u * a_l + v * a_m) - w * offset**2))
            total -= weight_inner * shift * inner
        return total / (radius**2 - weight_inner)

    return evaluate_in_blocks(response, u, v, w)


def crescent_image(l, m, radius, inner_radius, offset, pa=0.0, floor=0.0, fwhm=0.0):  # noqa: E741
    """Unit-total-flux surface brightness of a (blurred) crescent (per steradian).

    Parameters as in :func:`crescent_uv_response`; ``l, m`` are sky offsets
    from the crescent centre (the centre of the outer disk).
    """
    radius = float(radius)
    inner_radius = float(inner_radius)
    offset = float(offset)
    floor = float(floor)
    fwhm = float(fwhm)
    _check_crescent(radius, inner_radius, offset, floor, fwhm)
    l = np.asarray(l, dtype=np.float64)  # noqa: E741
    m = np.asarray(m, dtype=np.float64)
    a_l, a_m = _displacement(offset, pa)
    r_outer = np.sqrt(l**2 + m**2)
    r_inner = np.sqrt((l - a_l) ** 2 + (m - a_m) ** 2)
    weight_inner = (1.0 - floor) * inner_radius**2

    def disk(r, radius):
        if fwhm > 0.0:
            return blurred_disk_brightness(r, radius, 0.0, 1.0, fwhm * FWHM_TO_SIGMA)
        return (r < radius) / (np.pi * radius**2)

    image = radius**2 * disk(r_outer, radius)
    if weight_inner > 0.0:
        image = image - weight_inner * disk(r_inner, inner_radius)
    return image / (radius**2 - weight_inner)
