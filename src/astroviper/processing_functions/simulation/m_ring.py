"""m-ring sky component (a thin ring with azimuthal Fourier modes), with the w term.

The *m-ring* of the Event Horizon Telescope literature (Johnson et al. 2020;
EHT Collaboration 2019, Paper IV) is an infinitesimally thin ring of radius
``R`` whose brightness around the ring is a truncated Fourier series in the
azimuth ``phi`` (measured from ``+m``, north, towards ``+l``, east)::

    I(phi) = F / (2 pi R) * [1 + sum_{m=1}^{M} 2 Re(beta_m exp(i m phi))]

``beta_1`` sets the brightness asymmetry, ``beta_2`` an elliptical modulation,
and so on.  Since ``2 Re(beta_m exp(i m phi)) = 2 |beta_m| cos(m phi + arg
beta_m)``, the maximum of the ``m``-th mode lies at position angle
``-arg(beta_m) / m``; in particular the bright side of the ring is at ``phi =
-arg(beta_1)`` (from ``+m`` towards ``+l``, in the unstretched image).  This is
the convention of ``eht-imaging`` (its ``beta_list``), so published m-ring fits
can be used unchanged.  The ring
is optionally convolved with a circular Gaussian of FWHM ``fwhm`` (the
"thick m-ring") and inclined by ``inclination`` with the major axis at
position angle ``pa`` (the "stretched" m-ring; the whole blurred image is
stretched, as in ``eht-imaging``).  ``beta = []`` is the (thick) ring.

In the tangent plane and face on the visibility is the classic

    V = F exp(-2 pi^2 sigma^2 rho^2) sum_m beta_m i^m J_m(2 pi R rho) exp(i m phi_uv),

``beta_0 = 1``, ``beta_{-m} = conj(beta_m)`` and ``phi_uv`` the azimuth of
``(u, v)`` (from ``+v`` towards ``+u``).

With the w term and an inclination the response is the mean over the ring of
the response of its points.  With ``(k_1, k_2) = (u_maj, q u_min)``, ``w_1 = w``
and ``w_2 = q^2 w`` (complex numbers with a blur, see
:func:`~astroviper.processing_functions.simulation.component_series.blur_transform`),
``kappa_j = pi R k_j``, ``B = pi R^2 (w_1 + w_2) / 2`` and ``C = pi R^2 (w_1 -
w_2) / 2``, the point at the azimuth ``phi`` from the major axis has the
response ::

    exp(2 i (kappa_1 cos phi + kappa_2 sin phi) - i B - i C cos 2 phi)

The mean over ``phi`` is calculated in one of two ways:

* ``pi R^2 |w| <= |1 + 2 pi i w sigma^2|``, that is ``<= 1`` without a blur (most
  data): ``exp(-i C cos 2 phi) = sum_n (-i)^n J_n(C) exp(2 i n phi)``.  The w term
  thus adds ``2 n`` to the order of a mode, and each mode has the closed form
  above.  A few ``n`` are sufficient for every baseline; without ``w`` only ``n =
  0`` is left (:func:`_sum_over_modes`).
* All else: the mean over equally spaced points.  The integrand is periodic and
  analytic, so the error falls exponentially with the number of points
  (:func:`_mean_over_points`).
"""

from __future__ import annotations

import numpy as np

from astroviper.processing_functions.simulation.component_pixel_flux import (
    blurred_ring_brightness,
)
from astroviper.processing_functions.simulation.component_series import (
    SERIES_LIMITS,
    bessel_functions,
    blocks,
    blur_transform,
    deprojected_baseline,
    deprojected_sky,
    direction,
    evaluate_in_blocks,
    has_series_in_w,
    is_blurred_away,
)
from astroviper.processing_functions.simulation.gaussian_source import FWHM_TO_SIGMA

# Limit of the number of points around the ring: the rounding errors of the phases stay below 1e-9.
MAX_N_AZIMUTH = 1_000_000
# Half widths of the strip |Im phi| < eta for which _n_azimuth evaluates its bound.
STRIP_WIDTHS = 0.02 * 1.35 ** np.arange(20)


def _check_m_ring(radius, fwhm, inclination, beta):
    if not (0.0 <= radius < np.inf and 0.0 <= fwhm < np.inf):
        raise ValueError(
            "m-ring radius and fwhm must be finite and non-negative; "
            f"got radius={radius}, fwhm={fwhm}."
        )
    if not (0.0 <= inclination < np.pi / 2):
        raise ValueError(
            f"m-ring inclination must be in [0, pi/2) radians; got {inclination}."
        )
    beta = np.atleast_1d(np.asarray(beta, dtype=np.complex128)).ravel()
    if not np.all(np.isfinite(beta)):
        raise ValueError(f"m-ring beta coefficients must be finite; got {beta}.")
    return beta


def _block_response(k1, k2, w, axis_ratio, radius, modes, sigma2):
    """Response of a block of baselines ``[n_baseline]`` in the face-on frame.

    ``modes`` are the coefficients ``beta_m``, ``m = -M .. M``, of the
    brightness for the azimuth from the major axis.
    """
    w1, w2 = w, axis_ratio**2 * w
    kappa = np.pi * radius * np.hypot(k1, k2)
    highest_order = len(modes) // 2 + 2 * len(SERIES_LIMITS)
    zero = is_blurred_away(k1, k2, w1, w2, radius, sigma2)
    small_w = ~zero & has_series_in_w(kappa, w, radius, sigma2, highest_order)

    response = np.zeros(w.size, dtype=np.complex128)
    finite = np.isfinite(kappa + w)
    for method, select in (
        (_sum_over_modes, small_w),
        (_mean_over_points, ~(zero | small_w)),
    ):
        i = np.flatnonzero(select & finite)
        response[i] = method(k1[i], k2[i], w1[i], w2[i], radius, modes, sigma2)
    response[~finite] = np.nan
    return response


def _sum_over_modes(k1, k2, w1, w2, radius, modes, sigma2):
    """Response for a small phase of the w term, which adds ``2 n`` to the order of a mode (module docstring)."""
    k1, k2, w1, w2, log_factor = blur_transform(k1, k2, w1, w2, sigma2)
    kappa1, kappa2 = np.pi * radius * k1, np.pi * radius * k2
    half_c = 0.25 * np.pi * radius**2 * (w1 - w2)
    factor = np.exp(log_factor - 0.5j * np.pi * radius**2 * (w1 + w2))
    n_mode = len(modes) // 2
    n_max = np.searchsorted(SERIES_LIMITS, 2.0 * np.abs(half_c))
    response = np.empty(k1.size, dtype=np.complex128)
    for last in np.unique(n_max):
        members = np.flatnonzero(n_max == last)
        order = n_mode + 2 * int(last)
        for rows in blocks(members.size, 2 * order + 1):
            i = members[rows]
            means = _means_of_modes(kappa1[i], kappa2[i], order)
            total, power = 0.0, 1.0  # power = (-i C / 2)^n
            for n, phi in enumerate(bessel_functions(half_c[i] ** 2, 0.0, int(last))):
                shifted = modes @ means[order + 2 * n - n_mode :][: len(modes)]
                if n > 0:  # -n has the same factor (-i)^n J_n(C) = power phi
                    shifted += modes @ means[order - 2 * n - n_mode :][: len(modes)]
                total = total + power * phi * shifted
                power = power * (-1j * half_c[i])
            response[i] = factor[i] * total
    return response


def _means_of_modes(kappa1, kappa2, order):
    """Mean over the ring of ``exp(i m phi) exp(2 i (kappa_1 cos phi + kappa_2 sin phi))``, ``m = -order .. order``.

    With ``kappa^2 = kappa_1^2 + kappa_2^2`` it is ``[i (kappa_1 + i kappa_2)]^m
    J_m(2 kappa) / kappa^m``, and for ``-m`` the same with ``-kappa_2``.  This form
    is finite at ``kappa = 0``.
    """
    means = np.empty((2 * order + 1, kappa1.size), dtype=np.complex128)
    plus, minus = 1.0, 1.0
    for m, phi in enumerate(bessel_functions(kappa1**2 + kappa2**2, 0.0, order)):
        means[order + m] = plus * phi
        means[order - m] = minus * phi
        plus = plus * (1j * kappa1 - kappa2)
        minus = minus * (1j * kappa1 + kappa2)
    return means


def _n_azimuth(k, w1, w2, radius, sigma2, n_mode):
    """Number of equally spaced points around the ring for an error of 1e-16.

    If a periodic integrand is analytic and at most ``exp(P)`` in the strip
    ``|Im phi| < eta``, the mean over ``N`` points has an error below ``2
    exp(P) / (exp(eta N) - 1)`` (Trefethen and Weideman 2014, SIAM Review 56,
    385, section 3), so ``N = (37 + P) / eta``.  Here ``P`` is at most ::

        2 pi R |k| sinh(eta) + (pi / 2) R^2 |w_1 - w_2| sinh(2 eta) + 2 pi^2 sigma^2 (w R sinh(eta))^2

    and, for a blurred ring, also at most ``(R sinh(eta))^2 / (2 sigma^2)``.  A
    mode ``m`` adds ``m eta``.  Every ``eta`` gives a sufficient ``N``; the
    least ``N`` over :data:`STRIP_WIDTHS` is taken, and rounded up to a power of
    ``2^(1/4)`` so that baselines share the points.
    """
    shift = radius * np.sinh(STRIP_WIDTHS)
    growth = 2.0 * np.pi * k[:, None] * shift
    growth += 0.5 * np.pi * radius**2 * np.abs(w1 - w2)[:, None] * np.sinh(2.0 * STRIP_WIDTHS)  # fmt: skip
    if sigma2 > 0.0:
        growth += 2.0 * np.pi**2 * sigma2 * (w1[:, None] * shift) ** 2
        growth = np.minimum(growth, shift**2 / (2.0 * sigma2))
    n = n_mode + np.min((37.0 + growth) / STRIP_WIDTHS, axis=-1)
    return np.ceil(2.0 ** (np.ceil(4.0 * np.log2(n)) / 4.0))


def _mean_over_points(k1, k2, w1, w2, radius, modes, sigma2):
    """Response as the mean over equally spaced points around the ring (module docstring)."""
    n_mode = len(modes) // 2
    n_azimuth = np.empty(k1.size)
    for rows in blocks(k1.size, STRIP_WIDTHS.size):
        n_azimuth[rows] = _n_azimuth(
            np.hypot(k1[rows], k2[rows]), w1[rows], w2[rows], radius, sigma2, n_mode
        )
    if np.any(n_azimuth > MAX_N_AZIMUTH):
        i = np.argmax(n_azimuth)
        raise ValueError(
            f"the response needs {n_azimuth[i]:.0f} points around the ring, more than "
            f"{MAX_N_AZIMUTH}, for radius = {radius}, |k| = {np.hypot(k1[i], k2[i])}, w = {w1[i]}."
        )

    k1, k2, w1, w2, log_factor = blur_transform(k1, k2, w1, w2, sigma2)
    # exponent = coefficients . (x, y, x^2, y^2) + log_factor
    coefficients = 1j * np.pi * np.stack([2.0 * k1, 2.0 * k2, -w1, -w2], axis=-1)
    response = np.zeros(k1.size, dtype=np.complex128)
    for n in np.unique(n_azimuth):
        members = np.flatnonzero(n_azimuth == n)
        for points in blocks(int(n)):
            phi = 2.0 * np.pi * np.arange(points.start, points.stop) / n
            x, y = radius * np.cos(phi), radius * np.sin(phi)
            powers = np.stack([x, y, x**2, y**2])
            orders = np.arange(-n_mode, n_mode + 1)
            brightness = np.real(modes @ np.exp(1j * np.outer(orders, phi))) / n
            for rows in blocks(members.size, phi.size):
                i = members[rows]
                exponent = coefficients[i] @ powers + log_factor[i, None]
                response[i] += np.exp(exponent) @ brightness
    return response


def m_ring_uv_response(
    u,
    v,
    radius,
    beta,
    fwhm=0.0,
    inclination=0.0,
    pa=0.0,
    w=0.0,
) -> np.ndarray:
    """Normalised visibility of a unit-flux (thick, stretched) m-ring, with the w term.

    Parameters
    ----------
    u, v, w : numpy.ndarray (broadcastable), wavelengths
        Baseline coordinates in the frame of the component (see
        :func:`~astroviper.processing_functions.simulation.calculate_visibilities.source_frame_uvw`);
        ``w = 0`` (default) is the tangent-plane approximation.
    radius : float, radians
        Radius of the thin ring (in the face-on frame; the projected major
        axis has this radius).
    beta : array_like of complex, [M]
        Azimuthal Fourier coefficients ``beta_1 .. beta_M`` of the ring
        brightness ``1 + sum 2 Re(beta_m exp(i m phi))`` (the bright side is
        at position angle ``-arg(beta_1)``); ``[]`` is a plain ring.
        ``|beta_1| < 1/2`` keeps the ring brightness positive.
    fwhm : float, radians
        FWHM of the circular Gaussian the ring is convolved with (``0``: thin).
    inclination : float, radians
        ``0`` face-on; the minor axis is ``cos(inclination)`` times the major axis.
    pa : float, radians
        Position angle of the major axis, from ``+m`` towards ``+l``.

    Returns
    -------
    numpy.ndarray of complex, broadcast shape of ``u``, ``v`` and ``w``.  A
    baseline that is not finite gives NaN.

    Raises
    ------
    ValueError
        If a baseline needs more than ``MAX_N_AZIMUTH`` points around the ring.
    """
    radius = float(radius)
    fwhm = float(fwhm)
    inclination = float(inclination)
    beta = _check_m_ring(radius, fwhm, inclination, beta)
    axis_ratio = float(np.cos(inclination))
    sigma2 = (fwhm * FWHM_TO_SIGMA) ** 2
    # beta_m for m = -M .. M.  The azimuth from +m is pa + the azimuth from the major axis.
    sin_pa, cos_pa = direction(pa)
    modes = np.concatenate([np.conj(beta[::-1]), [1.0], beta])
    modes *= (cos_pa + 1j * sin_pa) ** np.arange(-len(beta), len(beta) + 1)

    def response(u, v, w):
        k1, k2 = deprojected_baseline(u, v, pa, axis_ratio)
        return _block_response(k1, k2, w, axis_ratio, radius, modes, sigma2)

    return evaluate_in_blocks(response, u, v, w)


def m_ring_image(l, m, radius, beta, fwhm, inclination=0.0, pa=0.0) -> np.ndarray:  # noqa: E741
    """Unit-total-flux surface brightness of a thick (stretched) m-ring.

    ``I = exp(-(r - R)^2 / 2 sigma^2) / (2 pi sigma^2 q) [ive(0, z) + sum_m 2
    Re(beta_m exp(i m phi)) ive(m, z)]`` with ``z = r R / sigma^2`` and
    ``(r, phi)`` the polar coordinates in the face-on frame (``phi`` from the
    ``+m`` axis towards ``+l`` when ``pa = 0``).  ``fwhm`` must be positive.
    """
    radius = float(radius)
    fwhm = float(fwhm)
    inclination = float(inclination)
    beta = _check_m_ring(radius, fwhm, inclination, beta)
    if fwhm == 0.0:
        raise ValueError(
            "m_ring_image needs fwhm > 0 (a thin ring has no finite surface brightness)."
        )
    q = float(np.cos(inclination))
    sigma = fwhm * FWHM_TO_SIGMA
    x, y = deprojected_sky(l, m, pa, q)  # x along the major axis (pa direction)
    r = np.sqrt(x**2 + y**2)
    # azimuth from the +m axis towards +l when pa = 0: pa rotates the frame, so
    # measure phi from the major axis (x) towards the direction of -y ... i.e.
    # phi = pa + atan2(y_sky, x_sky) with (x, y) = (l_maj, l_min): l = x sin pa + y cos pa,
    # m = x cos pa - y sin pa -> atan2(l, m) = pa + atan2(y, x)
    phi = float(pa) + np.arctan2(y, x)
    image = blurred_ring_brightness(r, radius, sigma)
    for order, coefficient in enumerate(beta, start=1):
        mode = 2.0 * np.real(coefficient * np.exp(1j * order * phi))
        image = image + mode * blurred_ring_brightness(r, radius, sigma, order)
    return image / q
