"""Flux of the sky components in the pixels of a SIN image.

**Position and orientation.**  A direction has the components ``(l, m, n)``
along the east, the north and the direction of the image centre, and
``(l', m', n')`` along the same three vectors at the component.  A component
has the brightness ``b(l', m')`` per ``dl' dm'``: its position angle is
measured from the north at the component.  Its visibilities use the baselines
in this frame, ``uvw' = uvw @ R``
(:func:`~astroviper.processing_functions.coordinates.coordinate_transforms.calculate_uvw_rotation`),
and the same rotation gives its place in the image::

    (l', m', n') = (l, m, n) @ R,        dl' dm' / n' = dl dm / n.

At the centre of the component ``d(l, m) / d(l', m') = R[:2, :2]``: the east
and the north of the component, projected on the image.  This matrix turns the
component by the angle between the two norths and shortens it towards the image
centre (its determinant is ``n``).  For a component of the angular radius
``t`` at the distance ``t0`` from the image centre, this affine map is wrong by
about ``t0 t^2 / 2``, so the exact relation is used for every point.

**Pixel value.**  The value of a pixel is the integral of the brightness over
the pixel.  In the face-on frame ``(x, y)`` of a circular profile (``x`` along
the major axis, ``y`` along the minor axis and divided by the axis ratio), let
``C(r)`` be the flux within the radius ``r``.  Green's theorem changes the
integral into one along the four sides of the pixel::

    F = int C(r) dphi / 2 pi = [centre is inside] - int (1 - C(r)) dphi / 2 pi,
    dphi = (x dy - y dx) / r^2.

The first form is used for the pixels around the centre, the second one, which
is exact far from the centre, for the others.  Each side belongs to two pixels
with opposite signs, so the sum over an image that holds the component is its
flux for any size of the pixels.  ``C(r)`` is finite where the brightness is
not: at the centre of a power law, at the rim of a thin ring.  A shapelet is
the sum of a Gaussian that has its flux and of a part without flux, for which
the integral along the sides is :func:`shapelet_profile`.

**Accuracy.**  A side is integrated by the Gauss-Legendre rule.  It is cut in
halves until the profile is smooth in a region that is several times longer
than the side (``_RULES``).  The sides are curved in the face-on frame, the
more the closer they are to the horizon of the image, 90 degrees from its
centre: the size of the region includes this.  The error of a pixel is about
``1e-11`` of the flux of the component or less.  A line is drawn with a width of
``1e-6`` pixel: its error is about ``1e-8``, and some ``1e-7`` closer than 8
degrees to the horizon.  The flux that is left out at the border of the
component is below ``TRUNCATION``.  A component whose flux has an error above
``FLUX_TOLERANCE`` is refused.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from astroviper.processing_functions.simulation.component_series import blocks
from astroviper.processing_functions.simulation.gaussian_source import FWHM_TO_SIGMA

# Part of the flux of a component that can be outside the region that is drawn.
TRUNCATION = 1e-10
# Largest error of the flux of a component. It is above that of a line close to the horizon.
FLUX_TOLERANCE = 1e-6
# Narrowest blur, in units of the radius of a component: below it, the rounding of the
# radii has a larger effect than the blur.
_NARROWEST_BLUR = 1e-10
# (extension, nodes, weights): the Gauss-Legendre rule for a side if the profile is
# smooth in the region of the side extended `extension` times about its middle.
_RULES = tuple(
    (extension, *np.polynomial.legendre.leggauss(order))
    for extension, order in ((50, 3), (20, 4), (6, 6), (2, 12))
)
# A side of 1e-15 pixel cannot change the result, whatever the profile.
_MAX_BISECTIONS = 50
# The same for a tile of pixels whose flux is interpolated: the extension and the number
# of Chebyshev points along each axis.
_TILE_EXTENSION, _TILE_POINTS = 2, 24
# Largest number of pixels of a tile along each axis, which bounds the memory: for a
# tile whose pixels are integrated one by one, and for one that is interpolated.
_TILE, _SMOOTH_TILE = 128, 512
# Four corners of a box about its middle; the other four are opposite to them.
_CORNERS = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1]])
# Smallest tile that is worth an interpolation.
_LEAF = 40
# Number of sides along one axis that are integrated together, about.
_GROUP = 2**14


@dataclass(frozen=True)
class FluxProfile:
    """A brightness profile, described by the flux that it has within a radius.

    Attributes
    ----------
    integrand : callable
        ``(x, y, dx, dy, outside)``: the integrand on the side of a pixel. ``x, y``
        are positions in the face-on frame, ``dx, dy`` their derivatives along the
        side. ``outside`` selects the form with ``1 - C(r)`` (module docstring).
    bound : callable or None
        ``(r, outside)``: upper bound of ``C(r)`` or ``1 - C(r)``. None: a part without
        flux, whose only ``integrand`` vanishes outside the support.
    support : float, radians
        Radius in the face-on frame that holds the flux (:data:`TRUNCATION`).
    features : tuple of (radius, width, reach)
        The places where the profile changes. It is smooth on the scale ``width`` at
        distances below ``reach`` from ``radius``, and beyond on the scale of the
        distance. ``(radius, 0, 0)`` is a singular place.
    edges : tuple of float, radians
        Radii where the profile changes from one polynomial in ``x`` and ``y`` to
        another. They have an effect only on the sides that touch them.
    pa : float, radians
        Position angle of the ``x`` axis.
    axis_ratio : float
        Length of the minor axis divided by that of the major axis, at most 1.
    centre : tuple of float
        ``(l', m')`` of the centre of the profile in the frame of the component.
    share : float
        Factor of the profile in a component of unit flux.
    modes : int
        Number of azimuthal modes ``exp(i k phi)``.
    """

    integrand: Callable
    bound: Callable | None
    support: float
    features: tuple
    pa: float
    axis_ratio: float
    edges: tuple = ()
    centre: tuple = (0.0, 0.0)
    share: float = 1.0
    modes: int = 0


def _distance_to_circle(r, along, radius):
    """Distance along a straight line to the nearest point where it crosses a circle.

    ``r`` is the radius of a point of the line, ``along`` its distance from the point of the
    line that is nearest to the centre. For a line that passes outside, the crossing is a
    complex number, which limits a power series as much as a real one.
    """
    beyond = (r - radius) * (r + radius)
    half_chord2 = along * along - beyond
    far = np.abs(along) + np.sqrt(np.maximum(half_chord2, 0.0))
    far2 = far * far + np.maximum(-half_chord2, 0.0)
    return np.abs(beyond) / np.sqrt(np.maximum(far2, np.finfo(float).tiny))


def _smooth_scale(r, along, features):
    """Distance along a straight line (:func:`_distance_to_circle`) over which a profile is smooth."""
    scale = np.inf
    for radius, width, reach in features:
        if width > 0.0:
            distance = np.maximum(width, np.abs(r - radius) - reach)
        else:
            distance = _distance_to_circle(r, along, radius)
        scale = np.minimum(scale, distance)
    return scale


# ------------------------------------------------------------------------------
# Profiles of the component kinds. `smallest` is a length far below a pixel: a
# size below it has no effect on the image, and is drawn with it.
# ------------------------------------------------------------------------------


def _circular_profile(
    enclosed, support, features, pa, axis_ratio, smallest, **placement
):
    """:class:`FluxProfile` from ``enclosed(r, outside)``, which is ``C(r)`` or ``1 - C(r)``."""

    def integrand(x, y, dx, dy, outside):
        r2 = np.maximum(x * x + y * y, np.finfo(float).tiny)
        return enclosed(np.sqrt(r2), outside) * (x * dy - y * dx) / (2.0 * np.pi * r2)

    axis_ratio = max(axis_ratio, smallest / support)
    return FluxProfile(
        integrand, enclosed, support, features, pa, axis_ratio, **placement
    )


def _longer_axis(major, minor, pa, smallest):
    """The longer axis, at least ``smallest``, its position angle, and the axis ratio."""
    if minor > major:
        major, minor, pa = minor, major, pa + np.pi / 2.0
    return max(major, smallest), pa, (minor / major if major > 0.0 else 1.0)


def gaussian_profile(major, minor, pa, *, smallest) -> list[FluxProfile]:
    """``1 - C = exp(-r^2 / 2 sigma^2)``."""
    major, pa, axis_ratio = _longer_axis(major, minor, pa, smallest)
    sigma = major * FWHM_TO_SIGMA

    def enclosed(r, outside):
        exponent = -0.5 * (r / sigma) ** 2
        return np.exp(exponent) if outside else -np.expm1(exponent)

    support = sigma * np.sqrt(-2.0 * np.log(TRUNCATION))
    features = ((0.0, 3.0 * sigma, 9.0 * sigma),)
    return [_circular_profile(enclosed, support, features, pa, axis_ratio, smallest)]


def disk_profile(
    major, minor, pa, limb_darkening, fwhm, *, smallest
) -> list[FluxProfile]:
    """``1 - C = (1 - r^2 / a^2)^nu`` with ``nu = limb_darkening / 2 + 1``, and its convolution with a Gaussian."""
    if minor > major:  # fwhm is a length along the major axis
        fwhm = fwhm * minor / major
    major, pa, axis_ratio = _longer_axis(major, minor, pa, smallest)
    nu = limb_darkening / 2.0 + 1.0
    flux = _disk_flux(major / 2.0, 0.0, nu, fwhm * FWHM_TO_SIGMA, smallest)
    return [_circular_profile(**flux, pa=pa, axis_ratio=axis_ratio, smallest=smallest)]


def annulus_profile(
    radius, inner_radius, inclination, pa, fwhm, *, smallest
) -> list[FluxProfile]:
    """``1 - C = (R^2 - r^2) / (R^2 - R_in^2)`` between the radii, and its convolution with a Gaussian."""
    flux = _disk_flux(radius, inner_radius, 1.0, fwhm * FWHM_TO_SIGMA, smallest)
    axis_ratio = np.cos(inclination)
    return [_circular_profile(**flux, pa=pa, axis_ratio=axis_ratio, smallest=smallest)]


def crescent_profile(
    radius, inner_radius, offset, pa, floor, fwhm, *, smallest
) -> list[FluxProfile]:
    """A disk minus a displaced smaller disk."""
    from astroviper.processing_functions.simulation.crescent import _displacement

    def disk(disk_radius, share, centre):
        return _circular_profile(
            **_disk_flux(disk_radius, 0.0, 1.0, fwhm * FWHM_TO_SIGMA, smallest),
            pa=0.0,
            axis_ratio=1.0,
            smallest=smallest,
            share=share,
            centre=centre,
        )

    hole = (1.0 - floor) * inner_radius**2
    total = radius**2 - hole
    profiles = [disk(radius, radius**2 / total, (0.0, 0.0))]
    if hole > 0.0:
        profiles.append(disk(inner_radius, -hole / total, _displacement(offset, pa)))
    return profiles


def gaussian_ring_profile(
    radius, fwhm, inclination, pa, *, smallest
) -> list[FluxProfile]:
    """The m-ring without modes."""
    return m_ring_profile(radius, (), fwhm, inclination, pa, smallest=smallest)


def m_ring_profile(
    radius, beta, fwhm, inclination, pa, *, smallest
) -> list[FluxProfile]:
    """A ring with the brightness ``1 + sum 2 Re(beta_k exp(i k phi))``, and its convolution with a Gaussian.

    The mode ``k`` has its own ``C_k(r)`` and the factor ``exp(i k phi)``. The integral of
    ``C_k(inf) exp(i k phi) dphi`` around a pixel is zero, so the form with
    ``C_k(inf) - C_k(r)`` holds for the modes too.
    """
    radius = max(radius, smallest)
    sigma = fwhm * FWHM_TO_SIGMA
    orders = range(1 + len(beta))
    if sigma < max(smallest, _NARROWEST_BLUR * radius):
        support, features, edges = radius, (), (radius,)

        def enclosed(r, outside):
            step = (r < radius) if outside else (r >= radius)
            return np.repeat(step[..., None].astype(np.float64), len(orders), axis=-1)

    else:
        support = radius + 7.0 * sigma
        features, edges = ((radius, 3.0 * sigma, 9.0 * sigma),), ()
        enclosed = _enclosed_flux(
            lambda r: np.stack(
                [blurred_ring_brightness(r, radius, sigma, k) for k in orders], axis=-1
            ),
            support,
            features,
        )
    # the azimuth of a mode is measured from the north, that of the frame from the major axis
    amplitude = np.array([b * np.exp(1j * k * pa) for k, b in enumerate(beta, start=1)])

    def integrand(x, y, dx, dy, outside):
        r2 = np.maximum(x * x + y * y, np.finfo(float).tiny)
        r = np.sqrt(r2)
        flux = enclosed(r, outside)
        total = flux[..., 0]
        turn = 1.0
        for k, b in enumerate(amplitude, start=1):
            turn = turn * (x + 1j * y) / r
            total = total + 2.0 * np.real(b * turn) * flux[..., k]
        return total * (x * dy - y * dx) / (2.0 * np.pi * r2)

    def bound(r, outside):
        weights = np.concatenate([[1.0], 2.0 * np.abs(amplitude)])
        return np.abs(enclosed(r, outside)) @ weights

    axis_ratio = max(np.cos(inclination), smallest / support)
    return [
        FluxProfile(
            integrand, bound, support, features, pa, axis_ratio, edges,
            modes=len(amplitude),
        )
    ]  # fmt: skip


def exponential_disk_profile(
    scale_radius, inclination, pa, *, smallest
) -> list[FluxProfile]:
    """``1 - C = (1 + r / r_s) exp(-r / r_s)``."""
    from scipy.special import lambertw

    scale_radius = max(scale_radius, smallest)

    def enclosed(r, outside):
        s = r / scale_radius
        if outside:
            return (1.0 + s) * np.exp(-s)
        return -np.expm1(-s) - s * np.exp(-s)

    support = scale_radius * (-1.0 - lambertw(-TRUNCATION / np.e, -1).real)
    features = ((0.0, 0.0, 0.0), (0.0, 3.0 * scale_radius, support))
    return [
        _circular_profile(
            enclosed, support, features, pa, np.cos(inclination), smallest
        )
    ]


def tapered_power_law_profile(
    cutoff_radius, index, inclination, pa, *, smallest
) -> list[FluxProfile]:
    """``C = P(a, t)``, the regularised incomplete gamma function, with ``a = 1 - index / 2`` and ``t = r^2 / 2 r_c^2``.

    ``t^-a P(a, t)`` has a power series that converges everywhere, so polynomials
    replace it, which are faster.
    """
    from scipy.special import gammainc, gammainccinv

    cutoff_radius = max(cutoff_radius, smallest)
    a = 1.0 - index / 2.0
    largest = gammainccinv(a, TRUNCATION)
    series = _piecewise_polynomial(
        lambda t: gammainc(a, t) / t**a, np.linspace(0.0, largest, 24)
    )

    def enclosed(r, outside):
        t = np.minimum(0.5 * (r / cutoff_radius) ** 2, largest)
        flux = t**a * series(t)
        return 1.0 - flux if outside else flux

    support = cutoff_radius * np.sqrt(2.0 * largest)
    features = ((0.0, 0.0, 0.0), (0.0, 3.0 * cutoff_radius, 9.0 * cutoff_radius))
    return [
        _circular_profile(
            enclosed, support, features, pa, np.cos(inclination), smallest
        )
    ]


def shapelet_profile(scale, coefficients, pa, *, smallest) -> list[FluxProfile]:
    """A Gaussian with the flux of the shapelet, and the rest of the shapelet.

    With ``q_n = int phi_n / int phi_0`` and ``Psi_n(x)``, the integral of
    ``phi_n - q_n phi_0`` from ``-inf`` to ``x``, the terms are ::

        phi_i(x) phi_j(y) = d/dx [Psi_i(x) phi_j(y)] + d/dy [q_i phi_0(x) Psi_j(y)]
                            + q_i q_j phi_0(x) phi_0(y).

    The last term is the Gaussian. The brackets, ``X`` and ``Y``, vanish outside the
    component: ``int (X dy - Y dx)`` along the sides of a pixel is its flux in the rest. The
    derivative of ``phi_(n-1)`` gives, with ``f_n = sqrt((n - 1) / n)``, ::

        q_n = f_n q_(n-2),    Psi_n = f_n Psi_(n-2) - beta sqrt(2 / n) phi_(n-1).

    ``beta`` is the longer scale: the shorter one is the axis ratio of the face-on frame.
    """
    from astroviper.processing_functions.simulation.shapelet import (
        _check_shapelet,
        _hermite_functions_1d,
        _raw_flux,
    )

    scale, coefficients = _check_shapelet(scale, coefficients)
    if scale[1] > scale[0]:  # take the axes y and -x: phi_i(-x) = (-1)^i phi_i(x)
        sign = (-1.0) ** np.arange(len(coefficients))
        scale, coefficients = scale[::-1], coefficients.T * sign
        pa = pa + np.pi / 2.0
    beta, shorter = np.maximum(scale, smallest)
    n_x, n_y = (n - 1 for n in coefficients.shape)
    weights = coefficients / _raw_flux([beta, beta], coefficients)
    q = np.zeros(max(n_x, n_y) + 1)
    q[0] = 1.0
    for n in range(2, q.size, 2):
        q[n] = np.sqrt((n - 1) / n) * q[n - 2]

    def basis(x, n_max):
        phi = _hermite_functions_1d(x, beta, n_max)
        psi = np.zeros_like(phi)
        for n in range(1, n_max + 1):
            psi[n] = -beta * np.sqrt(2.0 / n) * phi[n - 1]
            if n > 1:
                psi[n] += np.sqrt((n - 1) / n) * psi[n - 2]
        return phi, psi

    def integrand(x, y, dx, dy, outside):
        phi_x, psi_x = basis(x, n_x)
        phi_y, psi_y = basis(y, n_y)
        big_x = np.einsum("i...,i...->...", psi_x, np.tensordot(weights, phi_y, 1))
        big_y = np.tensordot(q[: n_x + 1] @ weights, psi_y, 1) * phi_x[0]
        return big_x * dy - big_y * dx

    # phi_n oscillates with the wavenumber sqrt(2 n + 1) / beta up to x = beta sqrt(2 n + 1)
    # and falls as a Gaussian beyond
    turning_point = np.sqrt(2.0 * max(n_x, n_y) + 1.0)
    support = beta * (turning_point + 7.0)
    features = ((0.0, 4.0 * beta / turning_point, support),)
    major, minor = beta / FWHM_TO_SIGMA, shorter / FWHM_TO_SIGMA
    return [
        *gaussian_profile(major, minor, pa, smallest=smallest),
        FluxProfile(integrand, None, support, features, pa, shorter / beta),
    ]


def _disk_flux(radius, inner_radius, nu, sigma, smallest):
    """Arguments of :func:`_circular_profile` for ``(1 - r^2 / R^2)^(nu - 1)`` between two radii, convolved with a Gaussian.

    ``nu = 0`` is the thin ring. The inner radius needs ``nu = 1``. For a large ``nu`` the
    brightness is close to a Gaussian with ``sigma = R / sqrt(2 nu + 1)``, narrower than the disk.
    """
    radius = max(radius, smallest)
    rims = (radius, inner_radius) if inner_radius > 0.0 else (radius,)
    core = np.hypot(radius / np.sqrt(2.0 * nu + 1.0), sigma)
    features = ((0.0, 3.0 * core, 9.0 * core),) if nu > 4.0 else ()
    if sigma < max(smallest, _NARROWEST_BLUR * radius):
        area = radius**2 - inner_radius**2

        def enclosed(r, outside):
            part = np.clip((radius - r) * (radius + r) / area, 0.0, 1.0)
            beyond = np.where(r < radius, part**nu, 0.0)
            return beyond if outside else 1.0 - beyond

        support, edges = radius, rims
        if nu % 1.0 != 0.0:  # not a polynomial
            features, edges = features + ((radius, 0.0, 0.0),), ()
    else:
        support, edges = radius + 7.0 * sigma, ()
        features += tuple((rim, 3.0 * sigma, 9.0 * sigma) for rim in rims)
        table = _enclosed_flux(
            lambda r: blurred_disk_brightness(r, radius, inner_radius, nu, sigma)[
                ..., None
            ],
            support,
            features,
        )

        def enclosed(r, outside):
            return table(r, outside)[..., 0]

    return dict(enclosed=enclosed, support=support, features=features, edges=edges)


def _scaled_bessel_i(order, z):
    """``exp(-z) I_order(z)``; ``scipy.special.ive`` fails for ``z > 1e9``."""
    from scipy.special import ive

    far = np.maximum(z, 1e7)
    return np.where(
        z > 1e7,
        np.exp((0.25 - order**2) / (2.0 * far)) / np.sqrt(2.0 * np.pi * far),
        ive(order, np.minimum(z, 1e7)),
    )


def blurred_ring_brightness(r, radius, sigma, order=0):
    """Brightness of the mode ``exp(i order phi)`` of a thin ring of unit flux, convolved with a Gaussian."""
    return (
        np.exp(-0.5 * ((r - radius) / sigma) ** 2)
        * _scaled_bessel_i(order, r * radius / sigma**2)
        / (2.0 * np.pi * sigma**2)
    )


def blurred_disk_brightness(r, radius, inner_radius, nu, sigma, n_nodes=48):
    """Brightness of a disk of unit flux (:func:`_disk_flux`), convolved with a Gaussian.

    It is the sum over the thin rings of the sharp disk that are closer than ``9 sigma``.
    The factor ``(R - s)^(nu - 1)`` at the rim is the weight of the Gauss-Jacobi rule.
    """
    from scipy.special import roots_jacobi

    if nu == 0.0:
        return blurred_ring_brightness(r, radius, sigma)
    sigma = max(sigma, _NARROWEST_BLUR * radius)
    # farther out, the sharp disk has less than about exp(-40) of its central brightness
    bright = radius * min(1.0, math.sqrt(40.0 / nu))
    rim_nodes, rim_weights = roots_jacobi(n_nodes, min(nu, 40.0) - 1.0, 0.0)
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    r = np.asarray(r)
    brightness = np.zeros(r.size)
    near = np.flatnonzero(np.abs(r - np.clip(r, inner_radius, bright)) < 9.0 * sigma)
    for block in blocks(near.size, n_nodes):
        i = near[block]
        x = r.ravel()[i, None]
        low = np.maximum(inner_radius, x - 9.0 * sigma)
        high = np.minimum(bright, x + 9.0 * sigma)
        half = 0.5 * (high - low)
        at_rim = high == radius
        s = low + half * (np.where(at_rim, rim_nodes, nodes) + 1.0)
        # (1 - s^2 / R^2), at the rim without its factor (1 - t)
        fall = (1.0 + s / radius) * np.where(at_rim, half, radius - s) / radius
        ring_flux = 2.0 * nu * s * fall ** (nu - 1.0) / (radius**2 - inner_radius**2)
        ring_flux *= half * np.where(at_rim, rim_weights, weights)
        brightness[i] = np.sum(
            ring_flux * blurred_ring_brightness(x, s, sigma), axis=-1
        )
    return brightness.reshape(r.shape)


def _piecewise_polynomial(function, knots, n_nodes=12):
    """``scipy.interpolate.PPoly`` through ``function``, which returns ``[..., n_mode]`` or ``[...]``, at Gauss-Legendre points."""
    from scipy.interpolate import PPoly

    width = np.diff(knots)
    nodes = 0.5 * (np.polynomial.legendre.leggauss(n_nodes)[0] + 1.0)
    values = function(knots[:-1] + width * nodes[:, None])  # [n_nodes, n_interval, ...]
    coefficients = np.linalg.solve(np.vander(nodes), values.reshape(n_nodes, -1))
    power = np.arange(n_nodes - 1, -1, -1)
    coefficients = coefficients.reshape(n_nodes, width.size, -1)
    coefficients /= width[:, None] ** power[:, None, None]
    return PPoly(coefficients.reshape(values.shape), knots)


def _enclosed_flux(brightness, support, features):
    """``enclosed(r, outside)`` from a brightness: one polynomial for each interval of the radius.

    ``brightness(r)`` returns ``[..., n_mode]``. The first mode has unit flux. For a blur far
    below the radius, the rounding of ``r`` gives this flux a small error, which is divided out.
    """
    knots = np.array([0.0, 1.0])  # in units of the support
    while True:
        middle, half = 0.5 * (knots[1:] + knots[:-1]), 0.5 * np.diff(knots)
        r = middle * support
        long = half * support > _smooth_scale(r, r, features) / 6.0
        if not long.any():
            break
        knots = np.sort(np.concatenate([knots, middle[long]]))

    def density(t):
        return 2.0 * np.pi * support**2 * t[..., None] * brightness(support * t)

    inside = _piecewise_polynomial(density, knots).antiderivative()
    flux = inside(1.0)[0]
    if not abs(flux - 1.0) < FLUX_TOLERANCE:
        raise ValueError(
            f"the radial profile of a component has the flux {flux} instead of 1: "
            "its Gaussian blur is too narrow or too wide to be calculated."
        )
    inside.c /= flux
    total = inside(1.0)

    def enclosed(r, outside):
        flux = inside(np.minimum(r / support, 1.0))
        return total - flux if outside else flux

    return enclosed


# ------------------------------------------------------------------------------
# Integration over the pixels
# ------------------------------------------------------------------------------


class _FaceOnFrame:
    """The face-on frame of a profile in the image.

    ``(x, y)`` is linear in ``(l, m, n)``. The second derivative of ``n`` for a step ``(a, b)``
    is ``-(a^2 + b^2 + (l a + m b)^2 / n^2) / n``: a straight line of the image is bent, and
    more so towards the horizon ``n = 0``.

    Attributes
    ----------
    centre : numpy.ndarray, [3]
        ``(l, m, n)`` of the centre of the profile.
    matrix : numpy.ndarray, [2, 3]
        ``(x, y)`` from the offset ``(dl, dm, dn)`` from the centre.
    direction : numpy.ndarray, [3]
        ``n'`` of a direction is its product with this one, that of the component.
    least : float
        The profile has ``n'`` above ``least``. Below ``-least`` are the directions with the
        same ``(x, y)`` on the other side of the sphere.
    """

    def __init__(self, profile, rotation):
        l_c, m_c = profile.centre
        self.centre = rotation @ np.array([l_c, m_c, np.sqrt(1.0 - l_c**2 - m_c**2)])
        sin_pa, cos_pa = np.sin(profile.pa), np.cos(profile.pa)
        q = profile.axis_ratio
        axes = np.array([[sin_pa, cos_pa], [cos_pa / q, -sin_pa / q]])
        self.matrix = axes @ rotation[:, :2].T
        self._per_n = math.hypot(*self.matrix[:, 2])
        self.direction = rotation[:, 2]
        self.least = math.sqrt(1.0 - (math.hypot(l_c, m_c) + profile.support) ** 2)

    def position(self, dl, dm, axis):
        """``x, y`` at an offset and their derivatives along ``l`` (axis 0) or ``m`` (axis 1).

        Offsets, and not ``(l, m)``, keep the precision for a small component.
        """
        l_c, m_c, n_c = self.centre
        l, m = l_c + dl, m_c + dm
        n = np.sqrt(1.0 - l * l - m * m)
        dn = -(dl * (dl + 2.0 * l_c) + dm * (dm + 2.0 * m_c)) / (n + n_c)
        slope = -(l if axis == 0 else m) / n
        (x_l, x_m, x_n), (y_l, y_m, y_n) = self.matrix
        return (
            x_l * dl + x_m * dm + x_n * dn,
            y_l * dl + y_m * dm + y_n * dn,
            self.matrix[0, axis] + x_n * slope,
            self.matrix[1, axis] + y_n * slope,
        )

    def side_bend(self, middle, half, fixed, axis):
        """Largest distance of sides from their tangent in the middle, and the room between the middle and the horizon.

        ``middle`` and ``fixed`` are offsets from the centre, and ``half`` is half the length.
        """
        distance = np.abs(self.centre[axis] + middle)
        fixed = self.centre[1 - axis] + fixed
        longest2 = 1.0 - fixed * fixed
        n2 = longest2 - np.square(distance + half)  # at the end next to the horizon
        n2 = np.maximum(n2, np.finfo(float).eps ** 2)
        second = half * half * longest2 / (n2 * np.sqrt(n2))
        return 0.5 * self._per_n * second, np.sqrt(longest2) - distance


def _side_integrals(profile, frame, fixed, start, stop, axis, beyond):
    """Integrals of ``profile.integrand`` along sides of pixels, ``[n_side]``.

    Parameters
    ----------
    fixed, start, stop : numpy.ndarray, [n_side], radians
        A side goes from ``start`` to ``stop`` along ``l`` (axis 0) or ``m`` (axis 1); the
        other coordinate is ``fixed``. All are offsets from the centre of the profile.
    beyond : float or None, radians
        None: the form with ``C(r)`` (module docstring). A radius: the form with
        ``1 - C(r)``, for sides that do not come closer to the centre. The integral of a
        side that does is not complete.
    """
    outside = beyond is not None
    circular = profile.bound is not None
    tiny = np.finfo(float).tiny  # for a part of a side whose length is rounded to 0

    def position(along, fixed):
        return frame.position(*((along, fixed) if axis == 0 else (fixed, along)), axis)

    side = np.arange(fixed.size)
    total = np.zeros(fixed.size)
    for bisection in range(_MAX_BISECTIONS + 1):
        middle, half = 0.5 * (start + stop), 0.5 * (stop - start)
        x, y, dx, dy = position(middle, fixed)
        r = np.sqrt(x * x + y * y)
        speed = np.sqrt(dx * dx + dy * dy)
        along = (x * dx + y * dy) / speed
        half_length = np.abs(half)
        length = half_length * speed
        bend, room = frame.side_bend(middle, half_length, fixed, axis)
        holds = length + bend  # the side is within this distance of its middle

        scale = _smooth_scale(r, along, profile.features)
        if circular and (outside or profile.modes or profile.edges):
            # dphi and exp(i k phi) are singular at r = 0
            scale = np.minimum(scale, r / (1.0 + profile.modes / 4.0))
        for edge in profile.edges:
            touched = np.flatnonzero(np.abs(r - edge) <= holds)
            distance = _distance_to_circle(r[touched], along[touched], edge)
            scale[touched] = np.minimum(scale[touched], distance)
        # A side extended e times, but not over more than half of the room, bends at most
        # 2^1.5 e^2 as much. The largest e with e length + 2^1.5 e^2 bend <= scale:
        root = np.sqrt(length * length + 2.0**3.5 * bend * scale)
        extension = np.minimum(
            2.0 * scale / np.maximum(length + root, tiny),
            0.5 * room / np.maximum(half_length, tiny),
        )
        if bisection == _MAX_BISECTIONS:
            extension[:] = np.inf

        todo = np.ones(r.size, dtype=bool)
        if outside:
            todo &= r > beyond
        if outside or not circular:  # the integrand vanishes outside the support
            todo &= r - holds < profile.support
        if circular and bisection > 0:
            furthest = np.maximum(r - holds, 0.0) if outside else r + holds
            todo &= profile.bound(furthest, outside) * holds > 1e-14 * r
        for needed, nodes, weights in _RULES:
            chosen = todo & (extension >= needed)
            n_chosen = np.count_nonzero(chosen)
            if n_chosen == 0:
                continue
            todo &= ~chosen
            if n_chosen == chosen.size:
                chosen = slice(None)
            points = middle[chosen] + nodes[:, None] * half[chosen]
            values = profile.integrand(*position(points, fixed[chosen]), outside)
            values = (weights @ values) * half[chosen]
            total += np.bincount(side[chosen], values, minlength=total.size)
        if not todo.any():
            break
        side, fixed = np.repeat(side[todo], 2), np.repeat(fixed[todo], 2)
        ends = np.stack([start[todo], middle[todo], stop[todo]], axis=1)
        start, stop = ends[:, :2].ravel(), ends[:, 1:].ravel()
    return total


def pixel_sides(axis, name) -> np.ndarray:
    """Coordinates of the sides of the pixels, ``[n + 1]``, from those of their centres.

    Raises ``ValueError`` for an axis ``name`` with one pixel or with irregular steps.
    """
    axis = np.asarray(axis, dtype=np.float64)
    if axis.ndim != 1 or axis.size < 2:
        raise ValueError(
            f"{name} must have at least two pixels; got the shape {axis.shape}."
        )
    step = np.diff(axis)
    if step[0] == 0 or not np.ptp(step) <= 1e-4 * abs(step[0]):
        raise ValueError(
            f"{name} must be a regular axis; its steps are {step.min()} to {step.max()}."
        )
    middle = 0.5 * (axis[1:] + axis[:-1])
    ends = axis[[0, -1]] + 0.5 * step[[0, -1]] * [-1.0, 1.0]
    return np.concatenate([ends[:1], middle, ends[1:]])


def _covered_pixels(sides, centre, radius):
    """Pixels that a cap of the radius ``arcsin(radius)`` touches, and whether the axis holds the cap."""
    angle = np.arcsin(centre) + np.arcsin(radius) * np.array([-1.0, 1.0])
    low, high = np.sin(np.clip(angle, -np.pi / 2, np.pi / 2))
    lower = np.minimum(sides[1:], sides[:-1])
    upper = np.maximum(sides[1:], sides[:-1])
    touched = np.flatnonzero((upper > low) & (lower < high))
    if touched.size == 0:
        return range(0), False
    whole = bool(lower.min() <= low and upper.max() >= high)
    return range(touched[0], touched[-1] + 1), whole


@lru_cache(maxsize=32)
def _chebyshev_interpolation(n):
    """Chebyshev points of ``[-1, 1]`` and the matrix from the values there to those at ``n`` regular points."""
    from numpy.polynomial.chebyshev import chebvander

    order = _TILE_POINTS
    points = np.cos(np.pi * (np.arange(order) + 0.5) / order)
    coefficients = chebvander(points, order - 1).T * 2.0 / order
    coefficients[0] /= 2.0
    return points, chebvander(np.linspace(-1.0, 1.0, n), order - 1) @ coefficients


def pixel_flux(
    profiles, rotation, l_sides, m_sides
) -> Iterator[tuple[tuple[slice, slice], np.ndarray]]:
    """Flux of a component of unit flux in the pixels of a SIN image, tile by tile.

    Parameters
    ----------
    profiles : list of FluxProfile
        The profiles whose sum is the component.
    rotation : numpy.ndarray, [3, 3]
        ``R`` of the module docstring.
    l_sides, m_sides : numpy.ndarray, [n_l + 1], [n_m + 1], radians
        The sides of the pixels (:func:`pixel_sides`).

    Yields
    ------
    tile : tuple of slice
        A part of the image. Tiles overlap: add them.
    flux : numpy.ndarray
        Flux in the pixels of the tile. Pixels that belong to no tile have none.

    Raises
    ------
    ValueError
        A component that is, at least in part, in the image cannot be drawn: it is
        larger than a hemisphere, it reaches a pixel at the horizon of the image (90
        degrees from its centre), or the sum over the pixels is not its flux
        (:data:`FLUX_TOLERANCE`). The second and the third error can come after tiles.
    """
    drawn, whole = 0.0, True
    for profile in profiles:
        flux, held = yield from _profile_pixel_flux(profile, rotation, l_sides, m_sides)
        drawn += flux
        whole &= held
    if whole and not abs(drawn - 1.0) < FLUX_TOLERANCE:
        raise ValueError(
            f"a component of unit flux has the flux {drawn} in the image: its parameters "
            "are beyond the precision of the calculation."
        )


def _profile_pixel_flux(profile, rotation, l_sides, m_sides):
    """The tiles of one profile. Returns the sum, and whether the image holds the profile."""
    # the profile is in a cap about the direction of the component
    radius = np.hypot(*profile.centre) + profile.support
    if radius >= 1.0:
        raise ValueError(
            f"a component with the radius {radius} (radians, sine) does not fit on a "
            "hemisphere."
        )
    l_c, m_c, n_c = rotation[:, 2]
    rows, whole_l = _covered_pixels(l_sides, l_c, radius)
    columns, whole_m = _covered_pixels(m_sides, m_c, radius)
    if n_c <= -radius or len(rows) == 0 or len(columns) == 0:
        return 0.0, False  # behind the image plane or beside the image
    frame = _FaceOnFrame(profile, rotation)
    l_c, m_c, _ = frame.centre
    pixels = _Pixels(profile, frame, l_sides - l_c, m_sides - m_c)
    drawn = 0.0
    for tiles, inside, smooth in _grouped(pixels.tiles(rows, columns)):
        calculated = pixels.interpolated if smooth else pixels.integrated
        for tile, flux in zip(tiles, calculated(tiles, inside), strict=True):
            flux = profile.share * flux
            drawn += flux.sum()
            yield tile, flux
    return drawn, whole_l and whole_m and n_c > 0.0


def _grouped(tiles):
    """Lists of tiles that are calculated in the same way and together, ``(tiles, inside, smooth)``.

    One step is then made for many sides; :data:`_GROUP` bounds the memory. ``tiles`` is the
    output of :meth:`_Pixels.tiles`.
    """
    groups = {}
    for tile, inside, smooth in tiles:
        group, n_side = groups.pop((inside, smooth), ([], 0))
        group.append(tile)
        n_side += (
            2 * _TILE_POINTS**2 if smooth else math.prod(t.stop - t.start for t in tile)
        )
        if n_side < _GROUP:
            groups[inside, smooth] = group, n_side
        else:
            yield group, inside, smooth
    for (inside, smooth), (group, _) in groups.items():
        yield group, inside, smooth


class _Pixels:
    """Flux of a profile in tiles of pixels with the given sides (offsets from its centre)."""

    def __init__(self, profile, frame, l_sides, m_sides):
        self.profile, self.frame = profile, frame
        self.sides = (l_sides, m_sides)
        self.step = np.array([l_sides[1] - l_sides[0], m_sides[1] - m_sides[0]])
        # (x, y) is a mirror image of (l, m)
        self.orientation = np.sign(self.step.prod())
        # the form with 1 - C(r) is singular at the centre: not for the pixels around it
        self.beyond = 0.5 * np.abs(self.step).min()
        self.around_centre = [
            slice(i - 2, i + 2) for i in (np.abs(side).argmin() for side in self.sides)
        ]

    def tiles(self, rows, columns):
        """Tiles that cover the profile in a rectangle of pixels.

        Yields
        ------
        tile : tuple of slice
        inside : bool
            Whether to use the form with ``C(r)`` (module docstring).
        smooth : bool
            Whether to interpolate the flux.
        """
        profile = self.profile
        waiting = [(slice(rows.start, rows.stop), slice(columns.start, columns.stop))]
        while waiting:
            tile = waiting.pop()
            size = [t.stop - t.start for t in tile]
            # a little larger, because of the rounding
            closest, r, holds, visible = self._extent(tile, 1.01)
            if closest > profile.support:
                continue
            _, middle, extended, smooth = self._extent(tile, _TILE_EXTENSION)
            scale = _smooth_scale(middle, middle, profile.features)
            smooth = smooth and extended < scale
            smooth = smooth and all(abs(r - e) > holds for e in profile.edges)
            # the smooth scale changes by less than the distance: is it large anywhere in the tile?
            smooth_leaf = extended * _LEAF / max(size) <= scale + holds
            # the form with the smaller integrand
            inside = profile.bound is None or bool(profile.bound(r, False) < 0.5)
            if smooth and _LEAF <= max(size) <= _SMOOTH_TILE:
                yield tile, inside or closest <= self.beyond, True
            elif (
                not visible
                or max(size) > _TILE
                or (max(size) >= 2 * _LEAF and smooth_leaf)
            ):
                if max(size) == 1:
                    raise ValueError(
                        f"a component with the radius {profile.support} (radians, sine) at the "
                        f"direction cosines {self.frame.centre[:2]} reaches pixels beyond the "
                        "horizon of the image, 90 degrees from its centre, and cannot be drawn."
                    )
                axis = int(size[1] > size[0])
                start, stop = tile[axis].start, tile[axis].stop
                middle = (start + stop) // 2
                for part in (slice(start, middle), slice(middle, stop)):
                    waiting.append((part, tile[1]) if axis == 0 else (tile[0], part))
            else:
                yield tile, inside, False
                near = None if inside else self._near_centre(tile)
                if near is not None:
                    yield near, True, False

    def _extent(self, tile, extension):
        """The place of a tile, extended about its middle, in the face-on frame.

        Returns
        -------
        closest : float
            No point of the tile is closer to the centre of the profile.
        r, radius : float
            A circle with this distance from the centre of the profile, and this radius, holds
            the tile.
        visible : bool
            Whether the tile is in front of the horizon, and the directions in it that have
            the ``(x, y)`` of the profile belong to the profile.
        """
        centre = self.frame.centre
        ends = [
            side[[t.start, t.stop]] for side, t in zip(self.sides, tile, strict=True)
        ]
        low, high = np.sort(ends).T
        middle, half = 0.5 * (low + high), 0.5 * extension * (high - low)
        # the box of (l, m, n) that holds the tile: n is largest closest to the image centre
        distance = np.abs(centre[:2] + middle)
        closest, furthest = np.maximum(distance - half, 0.0), distance + half
        n2 = 1.0 - np.array([closest @ closest, furthest @ furthest])
        n = np.sqrt(np.maximum(n2, 0.0))
        middle = np.append(middle, 0.5 * (n[0] + n[1]) - centre[2])
        half = np.append(half, 0.5 * (n[0] - n[1]))
        direction = self.frame.direction
        towards, spread = direction @ (centre + middle), np.abs(direction) @ half
        if towards < -spread:  # on the other side of the sphere
            return np.inf, np.inf, 0.0, False
        middle, corners = (
            self.frame.matrix @ middle,
            self.frame.matrix @ (half[:, None] * _CORNERS),
        )
        closest = np.maximum(np.abs(middle) - np.abs(corners).max(axis=1), 0.0)
        alone = towards - spread > -self.frame.least
        visible = n2[1] > 0.0 and alone and centre[2] > 0.0
        return np.hypot(*closest), np.hypot(*middle), np.hypot(*corners).max(), visible

    def _near_centre(self, tile):
        """The part of a tile next to the centre of the profile, or None."""
        part = tuple(
            slice(max(t.start, near.start), min(t.stop, near.stop))
            for t, near in zip(tile, self.around_centre, strict=True)
        )
        return part if all(t.start < t.stop for t in part) else None

    def _side_integrals(self, sides, axis, inside):
        """The integrals for a list of arrays of sides ``(fixed, start, stop)``."""
        sides = [np.broadcast_arrays(*arrays) for arrays in sides]
        joined = (
            np.concatenate([a.ravel() for a in arrays])
            for arrays in zip(*sides, strict=True)
        )
        integrals = _side_integrals(
            self.profile, self.frame, *joined, axis, None if inside else self.beyond
        )
        integrals *= -self.orientation if inside else self.orientation
        ends = np.cumsum([fixed.size for fixed, _, _ in sides])
        return [
            part.reshape(fixed.shape)
            for part, (fixed, _, _) in zip(
                np.split(integrals, ends[:-1]), sides, strict=True
            )
        ]

    def integrated(self, tiles, inside):
        """Flux of each pixel of the tiles from the integrals along its sides.

        Without ``inside``, the pixels next to the centre are 0.
        """
        ends = [
            [
                side[t.start : t.stop + 1]
                for side, t in zip(self.sides, tile, strict=True)
            ]
            for tile in tiles
        ]
        along_m = self._side_integrals(
            [(l[:, None], m[:-1], m[1:]) for l, m in ends], 1, inside
        )
        along_l = self._side_integrals(
            [(m, l[:-1, None], l[1:, None]) for l, m in ends], 0, inside
        )
        for tile, of_l, of_m in zip(tiles, along_m, along_l, strict=True):
            flux = np.diff(of_l, axis=0) - np.diff(of_m, axis=1)
            near = None if inside else self._near_centre(tile)
            if near is not None:
                flux[
                    tuple(
                        slice(n.start - t.start, n.stop - t.start)
                        for n, t in zip(near, tile, strict=True)
                    )
                ] = 0.0
            yield flux

    def interpolated(self, tiles, inside):
        """Flux of each pixel from that of pixels at Chebyshev points, for tiles where the profile is smooth."""
        points, matrices = [], []  # of a tile and an axis; the two sides of the pixels
        for tile in tiles:
            for side, t, step in zip(self.sides, tile, self.step, strict=True):
                nodes, matrix = _chebyshev_interpolation(t.stop - t.start)
                low, high = side[t.start], side[t.stop]
                centre = 0.5 * (low + high) + 0.5 * (high - low - step) * nodes
                points.append(centre + 0.5 * step * np.array([[-1.0], [1.0]]))
                matrices.append(matrix)
        l, m = points[::2], points[1::2]
        along_m = self._side_integrals(
            [(l[:, :, None], m[0], m[1]) for l, m in zip(l, m, strict=True)], 1, inside
        )
        along_l = self._side_integrals(
            [
                (m[:, None, :], l[0][:, None], l[1][:, None])
                for l, m in zip(l, m, strict=True)
            ],
            0,
            inside,
        )
        for i, (of_l, of_m) in enumerate(zip(along_m, along_l, strict=True)):
            flux = (of_l[1] - of_l[0]) - (of_m[1] - of_m[0])
            yield matrices[2 * i] @ flux @ matrices[2 * i + 1].T
