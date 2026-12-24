"""Shared calculations of the extended sky components.

The response of a component of unit flux with the brightness ``b(l, m)`` is, in
the frame of the component and to second order in the direction cosines,

.. math::

    T(u, v, w) = \\int b(l, m)\\, e^{-i \\pi w (l^2 + m^2)}\\,
                 e^{2 \\pi i (u l + v m)}\\, dl\\, dm

(the ``exp(+2 pi i)`` convention of ``calculate_visibilities``).  An inclined
component is circular in its face-on frame ``(x, y)``.  There the baseline is
``(k_1, k_2)`` (:func:`deprojected_baseline`) and the phase of the w term is
``-pi (w_1 x^2 + w_2 y^2)``, with ``w_1 = w``, ``w_2 = q^2 w`` and ``q`` the
axis ratio.

**A circular profile is a sum of Gaussians.**  The response of a Gaussian of
variance ``V`` has a closed form for every baseline and ``w``,

.. math::

    G(V) = \\frac{1}{\\sqrt{d_1}\\sqrt{d_2}} \\exp\\left[-2 \\pi^2 V
           \\left(\\frac{k_1^2}{d_1} + \\frac{k_2^2}{d_2}\\right)\\right],
    \\qquad d_j = 1 + 2 \\pi i w_j V,

and the response of a sum of Gaussians is the same sum of ``G``
(:func:`gaussian_mixture_response`).  A convolution with a Gaussian of variance
``sigma^2`` (the blur of a component) adds ``sigma^2`` to every ``V``.  The
smooth profiles (exponential disk, tapered power law) are sums over positive
``V``; a disk or a thin ring has an edge and is a sum over complex ``V``
(:func:`disk_response`).  For ``Re V > 0``, ``|G| <= 1 / cos(arg V)`` for every
baseline and ``w``: the terms of the sums are of order one, and no large terms
cancel.
"""

from __future__ import annotations

from math import factorial

import numpy as np

# Numbers in one block of a work array: 0.5 MB of complex numbers, which stay in the cache.
BLOCK_SIZE = 2**15
# Limit of the nodes of a contour: the rounding errors of the phases stay below 1e-9.
MAX_N_NODE = 500_000
# Largest x for which (x / 2)^m / m! stays below 1e-15, for m = 1 .. 14; the last one is above 1.
SERIES_LIMITS = [2.0 * (1e-15 * factorial(m)) ** (1.0 / m) for m in range(1, 15)]


def gaussian_width_factor(w, sigma2):
    """``g = 1 / (1 + 2 pi i w sigma^2)``: the complex-width factor of a Gaussian with the w term."""
    return 1.0 / (1.0 + 2j * np.pi * np.asarray(w) * sigma2)


def blocks(n_element, n_node=1):
    """Slices of ``n_element`` elements, so that ``n_node`` numbers per element fill one block."""
    step = max(1, BLOCK_SIZE // n_node)
    for first in range(0, n_element, step):
        yield slice(first, min(first + step, n_element))


def evaluate_in_blocks(response, u, v, w, dtype=np.complex128, n_node=1):
    """Evaluate a response block by block, so that its work arrays do not grow with the data.

    Parameters
    ----------
    response : callable
        ``response(u, v, w)`` of one block of baselines, three arrays
        ``[n_baseline]``.
    u, v, w : array_like (broadcastable), wavelengths
        Baseline coordinates in the frame of the component.
    dtype : numpy.dtype
        Type of the result.
    n_node : int
        Numbers per baseline in the largest work array of ``response``.

    Returns
    -------
    numpy.ndarray of ``dtype``, broadcast shape of ``u``, ``v`` and ``w``.
    """
    shape = np.broadcast_shapes(np.shape(u), np.shape(v), np.shape(w))
    # a view if the coordinate has this shape already, a copy if it must be repeated
    u, v, w = (
        np.broadcast_to(np.asarray(value, dtype=np.float64), shape).reshape(-1)
        for value in (u, v, w)
    )
    result = np.empty(w.size, dtype=dtype)
    for rows in blocks(w.size, n_node):
        result[rows] = response(u[rows], v[rows], w[rows])
    return result.reshape(shape)


def _gaussian_sum(k1, k2, w1, w2, variance, log_flux):
    """``sum_n exp(log_flux_n) G(variance_n)`` over the last axis of ``variance`` (module docstring)."""
    d1 = 1.0 + 2j * np.pi * w1[:, None] * variance
    d2 = 1.0 + 2j * np.pi * w2[:, None] * variance
    terms = k1[:, None] ** 2 / d1
    terms += k2[:, None] ** 2 / d2
    terms *= -2.0 * np.pi**2 * variance
    terms += log_flux  # the flux and G alone can leave the range of the numbers
    np.exp(terms, out=terms)
    terms /= np.sqrt(d1, out=d1)
    terms /= np.sqrt(d2, out=d2)
    return terms.sum(axis=-1)


def gaussian_mixture_response(k1, k2, w1, w2, variance, log_flux):
    """Response of a sum of circular Gaussians in the face-on frame.

    Parameters
    ----------
    k1, k2 : numpy.ndarray, [n_baseline], wavelengths
        Baseline in the face-on frame.
    w1, w2 : numpy.ndarray, [n_baseline], wavelengths
        ``w`` along the two axes: ``w`` and ``q^2 w`` for the axis ratio ``q``.
    variance : numpy.ndarray, [n_node], radians^2
        Variances of the Gaussians, real or complex.
    log_flux : numpy.ndarray, [n_node]
        Logarithms of their fluxes.

    Returns
    -------
    numpy.ndarray of complex, [n_baseline]
    """
    response = np.zeros(k1.size, dtype=np.complex128)
    for nodes in blocks(variance.size):
        for i in blocks(k1.size, variance[nodes].size):
            response[i] += _gaussian_sum(
                k1[i], k2[i], w1[i], w2[i], variance[nodes], log_flux[nodes]
            )
    return response


def blur_transform(k1, k2, w1, w2, sigma2):
    """Express the response of a blurred component by that of the sharp one.

    The blur is a convolution with a Gaussian of variance ``sigma2`` in the
    face-on frame.  With ``g_j = 1 / (1 + 2 pi i w_j sigma^2)`` the response is
    exactly ``exp(log_factor) T(g_1 k_1, g_2 k_2, g_1 w_1, g_2 w_2)``, where ``T``
    is the response of the sharp component and ``log_factor = (ln g_1 + ln g_2)
    / 2 - 2 pi^2 sigma^2 (g_1 k_1^2 + g_2 k_2^2)``.

    Returns
    -------
    k1, k2, w1, w2, log_factor : numpy.ndarray, [n_baseline]
        The arguments of ``T``, and ``log_factor``.  Complex, but real without
        a blur or without ``w``.
    """
    if sigma2 == 0.0:
        return k1, k2, w1, w2, np.zeros(k1.size)
    decay = 2.0 * np.pi**2 * sigma2
    if not np.any(w1):  # g_j = 1
        return k1, k2, w1, w2, -decay * (k1**2 + k2**2)
    g1, g2 = gaussian_width_factor(w1, sigma2), gaussian_width_factor(w2, sigma2)
    log_factor = 0.5 * (np.log(g1) + np.log(g2)) - decay * (g1 * k1**2 + g2 * k2**2)
    return g1 * k1, g2 * k2, g1 * w1, g2 * w2, log_factor


def is_blurred_away(k1, k2, w1, w2, radius, sigma2):
    """True where the blur leaves less than ``exp(-40) = 4e-18`` of the response of a component.

    The blur, of variance ``sigma2``, multiplies the response of a point at
    ``(x_1, x_2)`` by ``exp(-2 pi^2 sigma^2 sum_j (k_j - w_j x_j)^2 / (1 + (2 pi
    sigma^2 w_j)^2))``, and ``|x_j| <= radius``.
    """
    if sigma2 == 0.0:
        return np.zeros(k1.size, dtype=bool)
    decay = 0.0
    for k, w in ((k1, w1), (k2, w2)):
        shortest = np.maximum(np.abs(k) - radius * np.abs(w), 0.0)
        decay = decay + shortest**2 / (1.0 + (2.0 * np.pi * sigma2 * w) ** 2)
    return 2.0 * np.pi**2 * sigma2 * decay > 40.0


def _hyp0f1(c, z):
    """``0F1(c; z) = sum_j z^j / (j! c (c + 1) .. (c + j - 1))`` for ``c >= 1``, real or complex ``z``.

    The terms of the series are below ``1 / j!`` for ``|z| <= c``.  Beyond, the
    function of scipy is used.  For a small complex ``z`` that function has
    errors up to 4e-14, too much for the difference of two disks (an annulus).
    """
    from scipy.special import hyp0f1

    near = np.abs(z) <= c
    result = np.empty_like(z)
    result[~near] = hyp0f1(c, z[~near])
    z = z[near]
    total = term = np.ones_like(z)
    for j in range(1, 19):  # 1 / 19! = 8e-18
        term = term * z / (j * (c + j - 1.0))
        total = total + term
    result[near] = total
    return result


def bessel_functions(square, nu, order):
    """``phi_n = Gamma(nu + 1) J_(nu + n)(2 kappa) / kappa^(nu + n)`` for ``n = 0 .. order``.

    ``square = kappa^2`` is real or complex.  ``phi_n`` is finite at ``kappa =
    0``, where ``phi_0 = 1``.  The recurrence of the Bessel functions is stable
    downwards, so it starts from the two highest orders.
    """

    def phi(n):  # J_p(2 kappa) / kappa^p = 0F1(p + 1; -kappa^2) / Gamma(p + 1)
        return _hyp0f1(nu + n + 1.0, -square) / np.prod(nu + np.arange(1.0, n + 1.0))

    phis = [phi(order)]
    above = phi(order + 1) if order > 0 else None
    for n in range(order, 0, -1):
        phis.append((nu + n) * phis[-1] - square * above)
        above = phis[-2]
    return phis[::-1]


def has_series_in_w(kappa, w, radius, sigma2, order):
    """True where a response is calculated as a power series in ``w``, with Bessel functions up to ``order``.

    The phase of the w term at the rim must be at most 1: ``pi radius^2 |w| <=
    |1 + 2 pi i w sigma^2|``, with the blur (:func:`blur_transform`).  And the
    numbers must stay below 1e308: ``Gamma(p + 1)`` is larger for orders ``p``
    above 170, and ``kappa^p`` for very long baselines.
    """
    small_phase = (np.pi * radius**2 * w) ** 2 <= 1.0 + (2.0 * np.pi * sigma2 * w) ** 2
    return small_phase & (order <= 160.0) & (kappa <= 1e290 ** (1.0 / (order + 2.0)))


def disk_response(k1, k2, w, axis_ratio, radius, nu, sigma2=0.0):
    """Response of a disk of unit flux with the brightness ``(1 - r^2 / radius^2)^(nu - 1)``.

    ``nu = 1`` is the uniform disk and the limit ``nu = 0`` the thin ring.  With
    ``a = radius``, the inverse Laplace transform of ``s^-nu`` writes the disk
    as a sum of Gaussians ``N(r; V)`` of unit flux and complex variance ``V``::

        b(r) = Gamma(nu + 1) / (2 pi i) int exp(s) s^(-nu - 1) N(r; V) ds,    V = a^2 / (2 s) + sigma^2

    on a contour from ``-inf`` around the singular points and back.  The
    response is the same integral of ``G(V)`` (module docstring).  The integrand
    is analytic, so the trapezoidal rule converges exponentially.

    The calculation depends on ``beta = pi a^2 |w|``, the phase of the w term at
    the rim, on ``kappa = pi a |k|``, half the largest phase of the baseline,
    and on ``2 sigma^2 / a^2``:

    * ``beta <= |1 + 2 pi i w sigma^2|``, that is ``beta <= 1`` without a blur
      (most data): the integral as a power series in ``w`` (:func:`_disk_small_w`).
    * A sharp disk with ``kappa >= 1.5 beta + 20 + nu^2``: only the two points
      of the rim where the phase is stationary contribute
      (:func:`_disk_long_baseline`).
    * All else: one contour with about ``3 (kappa + beta) + 80`` nodes
      (:func:`_disk_contour`).

    The error is below 1e-11 for ``beta`` and ``kappa`` up to 1000.  Rounding
    makes it grow in proportion to ``beta + kappa``, to 6e-10 at ``MAX_N_NODE``.

    Parameters
    ----------
    k1, k2, w : numpy.ndarray, [n_baseline], wavelengths
        Baseline in the face-on frame, and ``w``.  A baseline that is not
        finite gives NaN.
    axis_ratio : float
        Minor axis divided by major axis, ``cos(inclination)``.
    radius : float, radians
        Radius in the face-on frame; ``0`` is a Gaussian of variance ``sigma2``.
    nu : float
        ``limb_darkening / 2 + 1``, not negative.
    sigma2 : float, radians^2
        Variance of the Gaussian with which the disk is convolved in the
        face-on frame.

    Returns
    -------
    numpy.ndarray of complex, [n_baseline]

    Raises
    ------
    ValueError
        If the contour of a baseline needs more than ``MAX_N_NODE`` nodes:
        ``beta + kappa`` is then above 2e5.
    """
    # The disk is symmetric about its centre: T(-w) is the complex conjugate of T(w).
    w1 = np.abs(w)
    w2 = axis_ratio**2 * w1
    beta = np.pi * radius**2 * np.maximum(w1, w2)
    kappa = np.pi * radius * np.hypot(k1, k2)
    highest_order = nu + 2 * len(SERIES_LIMITS)
    zero = is_blurred_away(k1, k2, w1, w2, radius, sigma2)
    small_w = ~zero & has_series_in_w(
        kappa, np.maximum(w1, w2), radius, sigma2, highest_order
    )
    long = ~small_w & (sigma2 == 0.0) & (kappa >= 1.5 * beta + 20.0 + nu**2)

    response = np.zeros(w.size, dtype=np.complex128)
    finite = np.isfinite(kappa + beta)
    for method, select in (
        (_disk_small_w, small_w),
        (_disk_long_baseline, long),
        (_disk_contour, ~(zero | small_w | long)),
    ):
        i = np.flatnonzero(select & finite)
        response[i] = method(k1[i], k2[i], w1[i], w2[i], radius, nu, sigma2)
    response[~finite] = np.nan
    return np.conjugate(response, out=response, where=w < 0.0)


def _disk_gaussians(s, ds, radius, nu, sigma2):
    """Variances and logarithmic fluxes of the Gaussians at the nodes ``s`` of a contour (:func:`disk_response`)."""
    from scipy.special import gammaln

    variance = radius**2 / (2.0 * s) + sigma2
    log_flux = s - (nu + 1.0) * np.log(s) + gammaln(nu + 1.0)
    return variance, log_flux + np.log(ds / (2j * np.pi))


def _disk_contour(k1, k2, w1, w2, radius, nu, sigma2):
    """:func:`disk_response` with one contour around all singular points.

    With ``beta_j = pi a^2 w_j`` the integrand is singular at ``s = 0`` and
    ``s = -i beta_j``.  The contour is a vertical line that turns to ``-inf``
    beyond ``|Im s| = height``, with a node at every integer ``t``::

        s = centre + i t - exp((t - height) / bend) - exp((-t - height) / bend)

    * ``centre = 5 + nu``: the distance ``5`` from the singular points gives the
      error of the trapezoidal rule, ``exp(-2 pi 5) = 2e-14``; ``nu`` is the
      minimum of ``exp(s) s^-nu``.
    * ``height = reach + centre``: to the left, the integrand falls only outside
      the circles ``|s + i beta_j| = kappa``, that is beyond ``reach = kappa +
      beta``.  With a blur the singular points lie within ``|Im s| <= a^2 /
      (4 sigma^2)``, and that is enough.
    * ``bend = 4 + sqrt(reach)``: a slow turn compared with the width
      ``sqrt(kappa)`` of the saddle points on the circles.
    * The last node has ``exp(s) < exp(-37) = 1e-16`` and ``-Re s > 8 bend``,
      because the integrand falls slowly close to the circles.

    ``reach`` is rounded up to a power of ``2^(1/4)``, at least 8, so that many
    baselines share a contour.
    """
    beta = np.pi * radius**2 * np.maximum(w1, w2)
    kappa = np.pi * radius * np.hypot(k1, k2)
    reach = kappa + beta
    if sigma2 > 0.0:
        reach = np.minimum(reach, radius**2 / (4.0 * sigma2))
    level = np.ceil(4.0 * np.log2(np.maximum(reach, 8.0)))
    response = np.empty(k1.size, dtype=np.complex128)
    for n in np.unique(level)[::-1]:  # the largest first: it may be refused
        i = np.flatnonzero(level == n)
        shared_reach = 2.0 ** (n / 4.0)
        centre = 5.0 + nu
        height = shared_reach + centre
        bend = 4.0 + np.sqrt(shared_reach)
        last = np.ceil(height + bend * np.log(centre + max(37.0, 8.0 * bend)))
        if 2.0 * last > MAX_N_NODE:
            raise ValueError(
                f"the response needs {2.0 * last:.0f} nodes, more than {MAX_N_NODE}, for "
                f"pi radius |k| = {kappa[i[0]]}, pi radius^2 |w| = {beta[i[0]]}."
            )
        t = np.arange(-last, last + 1.0)
        upper = np.exp((t - height) / bend)
        lower = np.exp((-t - height) / bend)
        s = centre + 1j * t - upper - lower
        ds = 1j - (upper - lower) / bend
        gaussians = _disk_gaussians(s, ds, radius, nu, sigma2)
        response[i] = gaussian_mixture_response(k1[i], k2[i], w1[i], w2[i], *gaussians)
    return response


def _disk_long_baseline(k1, k2, w1, w2, radius, nu, sigma2):
    """:func:`disk_response` with two short contours, for ``kappa >= 1.5 beta + 20 + nu^2`` and no blur.

    The two points of the rim where the phase is stationary are saddle points
    ``s = i tau`` of the integrand.  ``tau`` is the largest (``side = 1``) and
    the smallest (``side = -1``) root of ``sum_j kappa_j^2 / (tau + beta_j)^2 =
    1``, with ``kappa_j = pi a k_j`` and ``beta_j = pi a^2 w_j``.  Each contour is
    the path of steepest descent of a circular disk with the same curvature
    ``1 / R`` at the saddle point::

        s = i (tau - side R) + R E (1 + i side E) / (1 - i side E),    E = exp(y / sqrt(R))

    On it the integrand falls as ``exp(-2 y^2)``: a step of 0.36 and the range
    ``|y| < 4.4`` both leave an error of 1e-16.  The limit of ``kappa`` keeps the
    saddle points away from the singular points at ``s = 0`` and ``s = -i
    beta_j``, and makes ``s^-nu`` smooth over the width ``sqrt(kappa)`` of a
    saddle point.
    """
    step = 0.36
    y = step * np.arange(-12, 13)
    response = np.zeros(k1.size, dtype=np.complex128)
    for i in blocks(k1.size, y.size):
        beta1, beta2 = np.pi * radius**2 * w1[i], np.pi * radius**2 * w2[i]
        square1, square2 = (np.pi * radius * k1[i]) ** 2, (np.pi * radius * k2[i]) ** 2
        square = square1 + square2
        for side in (1.0, -1.0):
            tau = side * np.sqrt(square) - (beta1 * square1 + beta2 * square2) / square
            # Newton's method for sum^(-1/2) = 1, which is nearly linear in tau. An error of tau
            # moves the contour, not the integral, so two steps are enough. One is not: its
            # error is 7e-5 at beta = 1e5.
            for _ in range(2):
                distance1, distance2 = np.abs(tau + beta1), np.abs(tau + beta2)
                total = square1 / distance1**2 + square2 / distance2**2
                curvature = square1 / distance1**3 + square2 / distance2**3
                tau += side * total * (np.sqrt(total) - 1.0) / curvature
            width = 1.0 / curvature[:, None]  # R
            growth = np.exp(y / np.sqrt(width))  # E
            turn = 1j * side * growth
            s = width * growth * (1.0 + turn) / (1.0 - turn)
            s += 1j * (tau[:, None] - side * width)
            ds = side * step * np.sqrt(width) * growth
            ds = ds * (1.0 + 2.0 * turn + growth**2) / (1.0 - turn) ** 2
            gaussians = _disk_gaussians(s, ds, radius, nu, sigma2)
            response[i] += _gaussian_sum(k1[i], k2[i], w1[i], w2[i], *gaussians)
    return response


def _disk_small_w(k1, k2, w1, w2, radius, nu, sigma2):
    """:func:`disk_response` for a small phase of the w term: a power series in ``w``.

    With ``kappa_j = pi a k_j``, ``beta_j = pi a^2 w_j``, ``B = (beta_1 +
    beta_2) / 2`` and ``C = (beta_1 - beta_2) / 2``, the integrand of the sharp
    disk is expanded in powers of ``1 / s`` about ``s = -i B``::

        T = exp(-i B) sum_n c_n phi_n,    phi_n = Gamma(nu + 1) J_(nu + n)(2 kappa) / kappa^(nu + n)

        sum_n c_n z^n = (1 - i B z)^-nu (1 + C^2 z^2)^(-1/2)
                        exp(i C z^2 [kappa_1^2 / (1 + i C z) - kappa_2^2 / (1 - i C z)])

    ``phi_0`` (:func:`bessel_functions`) is the response at ``w = 0``, ``2
    J_1(x) / x`` with ``x = 2 kappa`` for the uniform disk.  ``C kappa^2`` comes
    with ``z^2``, so the powers of ``beta`` up to ``m`` need the terms up to ``n
    = 2 m``.

    :func:`blur_transform` adds the blur.
    """
    k1, k2, w1, w2, log_factor = blur_transform(k1, k2, w1, w2, sigma2)
    beta = np.pi * radius**2 * np.maximum(np.abs(w1), np.abs(w2))
    order = 2 * np.searchsorted(SERIES_LIMITS, beta)
    response = np.empty(k1.size, dtype=np.complex128)
    for n in np.unique(order):
        members = np.flatnonzero(order == n)
        for rows in blocks(members.size, 4):
            i = members[rows]
            sharp = _series_in_w(k1[i], k2[i], w1[i], w2[i], radius, nu, int(n))
            response[i] = np.exp(log_factor[i]) * sharp
    return response


def _series_in_w(k1, k2, w1, w2, radius, nu, order):
    """The series of :func:`_disk_small_w` up to the term ``order``."""
    square1, square2 = (np.pi * radius * k1) ** 2, (np.pi * radius * k2) ** 2
    phis = bessel_functions(square1 + square2, nu, order)
    i_b = 0.5j * np.pi * radius**2 * (w1 + w2)
    i_c = 0.5j * np.pi * radius**2 * (w1 - w2)

    # The derivative of the logarithm of sum_n c_n z^n is sum_m slope_m z^m,
    # and so n c_n = sum_m slope_m c_(n - 1 - m).
    slopes, power_b, power_c = [], 1.0, 1.0  # (i B)^m, (i C)^m
    for m in range(order):
        slope = -(m + 1) * power_c * ((-1) ** m * square1 + square2) if m else 0.0
        power_b, power_c = power_b * i_b, power_c * i_c
        slopes.append(slope + nu * power_b + (power_c if m % 2 else 0.0))
    coefficients = [1.0]
    total = phis[0]
    for n in range(1, order + 1):
        products = (slopes[m] * coefficients[n - 1 - m] for m in range(n))
        coefficients.append(sum(products) / n)
        total = total + coefficients[n] * phis[n]
    return np.exp(-i_b) * total


def direction(pa):
    """Unit vector ``(sin pa, cos pa)`` in ``(l, m)`` at the position angle ``pa``."""
    if not np.isfinite(pa):
        raise ValueError(f"position angle pa must be finite; got {pa}.")
    return float(np.sin(pa)), float(np.cos(pa))


def deprojected_baseline(u, v, pa, axis_ratio):
    """Face-on-frame baseline coordinates ``(k_1, k_2) = (u_maj, q u_min)`` of an inclined component.

    ``pa`` is the position angle of the major axis from ``+m`` towards ``+l``
    (the clean-beam convention); ``axis_ratio = cos(inclination)``.
    """
    sin_pa, cos_pa = direction(pa)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    return u * sin_pa + v * cos_pa, axis_ratio * (u * cos_pa - v * sin_pa)


def deprojected_sky(l, m, pa, axis_ratio):  # noqa: E741
    """Face-on-frame sky coordinates ``(x, y) = (l_maj, l_min / q)`` of an inclined component."""
    sin_pa, cos_pa = direction(pa)
    l = np.asarray(l, dtype=np.float64)  # noqa: E741
    m = np.asarray(m, dtype=np.float64)
    return l * sin_pa + m * cos_pa, (l * cos_pa - m * sin_pa) / axis_ratio
