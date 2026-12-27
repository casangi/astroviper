"""Gaussian-broadened ring ("Gaussian disk") sky component, with the w term.

The component of the simulation memo *Analytic visibility model for
Gaussian-broadened rings* (version 2): an infinitesimally thin circular ring of
radius ``R`` and total flux ``F``, convolved with a circular Gaussian of width
``sigma`` (``fwhm = 2 sqrt(2 ln 2) sigma``), inclined by ``i`` (``q = cos i``)
and rotated to position angle ``pa``.  ``R = 0`` is a circular Gaussian; a set
of nested rings with independent radii, widths, inclinations and position
angles models a protoplanetary disk.

Face-on and in the tangent plane (``w = 0``) the visibility is
``F J_0(2 pi R rho) exp(-2 pi^2 sigma^2 rho^2)``; inclination replaces ``rho``
by the deprojected ``rho_ell = sqrt(u_maj^2 + q^2 u_min^2)``.  With the w term
(paraxial expansion ``w (n - 1) ~ -w r^2 / 2`` in the component frame, the
``exp(+2 pi i)`` sign convention of ``calculate_visibilities``) the phase
``-pi w R^2`` is the same all around a face-on ring, and the response stays a
closed form::

    T = g exp(-i pi w R^2 g - 2 pi^2 sigma^2 g rho^2) J_0(2 pi R g rho),    g = 1 / (1 + 2 pi i w sigma^2)

The phase of an inclined ring is ``-pi (w_1 x^2 + w_2 y^2)`` in the face-on
frame, with ``w_1 = w`` and ``w_2 = q^2 w``.  Its response is that of a disk
with ``nu = 0``
(:func:`~astroviper.processing_functions.simulation.component_series.disk_response`).
"""

from __future__ import annotations

import numpy as np

from astroviper.processing_functions.simulation.component_pixel_flux import (
    blurred_ring_brightness,
)
from astroviper.processing_functions.simulation.component_series import (
    deprojected_baseline,
    deprojected_sky,
    disk_response,
    evaluate_in_blocks,
    gaussian_width_factor,
)
from astroviper.processing_functions.simulation.gaussian_source import FWHM_TO_SIGMA


def _check_ring_shape(radius, fwhm, inclination):
    if not (0.0 <= radius < np.inf and 0.0 <= fwhm < np.inf):
        raise ValueError(
            "ring radius and fwhm must be finite and non-negative; "
            f"got radius={radius}, fwhm={fwhm}."
        )
    if not (0.0 <= inclination < np.pi / 2):
        raise ValueError(
            f"ring inclination must be in [0, pi/2) radians (face-on to edge-on); got {inclination}."
        )


def gaussian_ring_uv_response(u, v, radius, fwhm, inclination, pa, w=0.0) -> np.ndarray:
    """Normalised visibility of a unit-flux Gaussian-broadened ring, with the w term.

    Multiplying the visibilities of a point source by this response turns the
    point source into the ring (the response is ``1`` at ``u = v = w = 0``).

    Parameters
    ----------
    u, v, w : numpy.ndarray (broadcastable), wavelengths
        Baseline coordinates in the frame of the component (see
        :func:`~astroviper.processing_functions.simulation.calculate_visibilities.source_frame_uvw`).
        ``w = 0`` (default) is the tangent-plane approximation.
    radius : float, radians
        Radius of the thin ring before broadening; ``0`` gives a circular Gaussian.
    fwhm : float, radians
        FWHM of the circular Gaussian the ring is convolved with (the FWHM of
        the radial cross-section of a narrow ring).
    inclination : float, radians
        Inclination, ``0`` face-on; the minor axis is ``cos(inclination)`` times
        the major axis.
    pa : float, radians
        Position angle of the major axis, measured from the ``+m`` axis towards
        the ``+l`` axis (the clean-beam / Gaussian-source convention).

    Returns
    -------
    numpy.ndarray
        Broadcast shape of ``u``, ``v`` and ``w``; real when ``w`` is
        identically zero, complex otherwise.

    Raises
    ------
    ValueError
        If a baseline of an inclined ring needs more nodes than
        :func:`~astroviper.processing_functions.simulation.component_series.disk_response`
        permits.  Its phase, ``pi radius (|k| + radius |w|)``, is then above
        2e5, and rounding errors approach 1e-9.

    See Also
    --------
    gaussian_ring_image : the image-plane form (unit total flux).
    """
    from scipy.special import j0, jve

    radius = float(radius)
    fwhm = float(fwhm)
    inclination = float(inclination)
    _check_ring_shape(radius, fwhm, inclination)
    sigma2 = (fwhm * FWHM_TO_SIGMA) ** 2
    q = float(np.cos(inclination))
    tangent_plane = not np.any(w)

    def response(u, v, w):
        k1, k2 = deprojected_baseline(u, v, pa, q)
        rho2 = k1**2 + k2**2
        if tangent_plane:
            blur = np.exp(-2.0 * np.pi**2 * sigma2 * rho2)
            return blur * j0(2.0 * np.pi * radius * np.sqrt(rho2))
        if inclination > 0.0:
            return disk_response(k1, k2, w, q, radius, nu=0.0, sigma2=sigma2)
        g = gaussian_width_factor(w, sigma2)
        argument = 2.0 * np.pi * radius * g * np.sqrt(rho2)
        exponent = -1j * np.pi * radius**2 * w * g - 2.0 * np.pi**2 * sigma2 * g * rho2
        # jve(0, z) = J_0(z) exp(-|Im z|) stays in the range of the numbers
        return g * np.exp(exponent + np.abs(argument.imag)) * jve(0, argument)

    return evaluate_in_blocks(response, u, v, w, float if tangent_plane else complex)


def gaussian_ring_image(l, m, radius, fwhm, inclination, pa) -> np.ndarray:
    """Unit-total-flux surface brightness of a Gaussian-broadened ring.

    Evaluates ``I(l, m)`` (per steradian) at sky offsets ``(l, m)`` from the
    ring centre: the memo's radial profile
    ``exp(-(r^2 + R^2) / (2 sigma^2)) I_0(r R / sigma^2) / (2 pi sigma^2)`` in
    the deprojected radius ``r = sqrt(l_maj^2 + (l_min / q)^2)``, divided by
    ``q = cos(inclination)`` so the projected component keeps unit flux.

    Parameters
    ----------
    l, m : numpy.ndarray (broadcastable), radians
        Direction cosines (sky offsets) relative to the ring centre.
    radius, fwhm, inclination, pa : float, radians
        As in :func:`gaussian_ring_uv_response` (``fwhm > 0``).

    Returns
    -------
    numpy.ndarray
        Broadcast shape of ``l`` and ``m``.
    """
    radius = float(radius)
    fwhm = float(fwhm)
    inclination = float(inclination)
    _check_ring_shape(radius, fwhm, inclination)
    if fwhm == 0.0:
        raise ValueError(
            "gaussian_ring_image needs fwhm > 0 (a thin ring has no finite surface brightness)."
        )
    q = float(np.cos(inclination))
    r = np.hypot(*deprojected_sky(l, m, pa, q))
    return blurred_ring_brightness(r, radius, fwhm * FWHM_TO_SIGMA) / q
