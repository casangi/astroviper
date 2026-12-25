"""Flux of the sky components in the pixels of a SIN image.

The truth is the analytic visibility of a component, or is calculated here from the
brightness on the sky.
"""

import tracemalloc
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import betainc, erf, gamma

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    calculate_uvw_rotation,
)
from astroviper.processing_functions.simulation import (
    component_pixel_flux,
    component_uv_response,
    normalize_sky_components,
    sky_model_image,
)

ARCSEC = np.pi / (180 * 3600)
FWHM = np.sqrt(8 * np.log(2))  # in units of sigma
CENTER = np.array([2.0, np.radians(60.0)])
SIZES = {"major", "minor", "fwhm", "radius", "inner_radius", "offset",
         "scale_radius", "cutoff_radius", "scale"}  # fmt: skip
# The sines and cosines of the axes of a component are rounded by 1e-16. This moves the
# component by 2e-11 to 6e-11 of a pixel of one arcsecond.
ROUNDING = 1e-10


def in_radians(shape, cell):
    """The shape parameters of a component whose sizes are given in pixels."""
    return {k: np.multiply(v, cell) if k in SIZES else v for k, v in shape.items()}


def local_axes(ra_dec):
    """Unit vectors to the east, to the north and towards the direction itself, ``[3, xyz]``."""
    (sin_ra, sin_dec), (cos_ra, cos_dec) = np.sin(ra_dec), np.cos(ra_dec)
    return np.array(
        [
            [-sin_ra, cos_ra, 0.0],
            [-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec],
            [cos_dec * cos_ra, cos_dec * sin_ra, sin_dec],
        ]
    )


def direction_at(center, distance, position_angle):
    """Direction cosines and ``ra_dec`` of the point at a distance and position angle from ``center``."""
    lmn = np.array(
        [
            np.sin(distance) * np.sin(position_angle),
            np.sin(distance) * np.cos(position_angle),
            np.cos(distance),
        ]
    )
    x, y, z = lmn @ local_axes(center)
    return lmn, np.array([np.arctan2(y, x), np.arcsin(z)])


def axes_around(lmn, size, cell, shift=(0.0, 0.0)):
    """Axes with the source ``shift`` pixels from the centre of a pixel in the middle; ``l`` decreases."""
    pixel = [np.arange(n) - n // 2 + s for n, s in zip(size, shift, strict=True)]
    return lmn[0] - pixel[0] * cell, lmn[1] + pixel[1] * cell


@pytest.mark.parametrize("distance", [1.0, 3.0])
@pytest.mark.parametrize("declination", [0.0, 45.0, 80.0])
def test_axes_of_a_component_are_those_of_the_sky_at_its_position(
    declination, distance
):
    """The transform of the image of a Gaussian against a sum over directions on the sphere."""
    center = np.array([2.0, np.radians(declination)])
    lmn, source = direction_at(center, np.radians(distance), np.radians(65.0))
    major, minor, pa = 60 * ARCSEC, 28 * ARCSEC, np.radians(35.0)
    # Gauss-Hermite nodes along the two axes, as directions on the sphere
    nodes, weights = np.polynomial.hermite.hermgauss(40)
    along, across = np.meshgrid(nodes * major, nodes * minor, indexing="ij")
    along, across = along * np.sqrt(2) / FWHM, across * np.sqrt(2) / FWHM
    east = along * np.sin(pa) + across * np.cos(pa)
    north = along * np.cos(pa) - across * np.sin(pa)
    nodes_lmn = (
        np.stack([east, north, np.sqrt(1 - east**2 - north**2)], axis=-1)
        @ local_axes(source)
        @ local_axes(center).T
    )
    flux = np.outer(weights, weights) / np.pi

    cell = 8 * ARCSEC
    l_axis, m_axis = axes_around(lmn, (50, 46), cell, (0.2, -0.4))
    component = {"kind": "gaussian", "flux": 1.0, "ra_dec": source,
                 "major": major, "minor": minor, "pa": pa}  # fmt: skip
    image = sky_model_image([component], l_axis, m_axis, center)
    for u, v in [(0.0, 0.0), (1500.0, 900.0), (-1700.0, 1100.0), (300.0, -2500.0)]:
        truth = np.sum(
            flux * np.exp(2j * np.pi * (u * nodes_lmn[..., 0] + v * nodes_lmn[..., 1]))
        )
        transform = (
            np.exp(2j * np.pi * u * l_axis) @ image @ np.exp(2j * np.pi * v * m_axis)
        )
        pixel_window = np.sinc(u * cell) * np.sinc(v * cell)
        np.testing.assert_allclose(transform, truth * pixel_window, rtol=0, atol=1e-10)


SHAPES = {
    "gaussian": {"major": 9.0, "minor": 5.0, "pa": 0.6},
    "disk": {"major": 16.0, "minor": 11.0, "limb_darkening": 1.0, "fwhm": 4.0, "pa": 0.6},
    "disk with minor > major": {"kind": "disk", "major": 11.0, "minor": 16.0, "fwhm": 4.0, "pa": 0.6},
    "disk with a strong limb darkening": {"kind": "disk", "major": 200.0, "minor": 140.0, "limb_darkening": 2500.0, "fwhm": 4.0},
    "gaussian_ring": {"radius": 9.0, "fwhm": 5.0, "inclination": 0.8, "pa": 0.6},
    "m_ring": {"radius": 9.0, "fwhm": 5.0, "inclination": 0.5, "beta": [0.2 - 0.3j, 0.1j], "pa": 0.6},
    "crescent": {"radius": 9.0, "inner_radius": 5.0, "offset": 3.0, "floor": 0.2, "fwhm": 4.0, "pa": 0.6},
    "annulus": {"radius": 9.0, "inner_radius": 6.0, "inclination": 0.8, "fwhm": 4.0, "pa": 0.6},
    "exponential_disk": {"scale_radius": 3.0, "inclination": 0.8, "pa": 0.6},
    "tapered_power_law": {"cutoff_radius": 5.0, "index": 0.5, "inclination": 0.8, "pa": 0.6},
    "shapelet": {"scale": [5.0, 3.0], "coefficients": [[1.0, 0.3, 0.2], [0.4, 0.1, 0.0]], "pa": 0.6},
    "shapelet with a longer second scale": {"kind": "shapelet", "scale": [2.0, 5.0], "coefficients": [[1.0, 0.3, 0.2], [0.4, 0.1, 0.0]], "pa": 0.6},
}  # fmt: skip
# aliases that the test leaves out: the visibility of a cusp decreases slowly
ALIASES = {"exponential_disk": 1e-7, "tapered_power_law": 3e-5}


@pytest.mark.parametrize("kind", sorted(SHAPES))
def test_transform_of_the_image_is_the_visibility(kind):
    """By the sampling theorem it is the visibility times the transform of a pixel, summed over the aliases."""
    step, size = np.array([-0.5, 0.4]) * ARCSEC, (140, 170)
    _, source = direction_at(CENTER, np.radians(2.0), np.radians(200.0))
    component = {"kind": kind, "flux": 1.0, "ra_dec": source, **in_radians(SHAPES[kind], 0.5 * ARCSEC)}  # fmt: skip
    rotation, _ = calculate_uvw_rotation(CENTER, source)
    pixel = np.array([70.3, 84.6])  # of the source
    l, m = (s * (np.arange(n) - p) for n, s, p in zip(size, step, pixel, strict=True))
    image = sky_model_image([component], l + rotation[0, 2], m + rotation[1, 2], CENTER)

    cycles = np.array([[0, 0], [0.05, 0.02], [-0.03, 0.06], [0.11, 0.09], [0.3, -0.2]])
    alias = np.stack(np.meshgrid(*[np.arange(-5, 6)] * 2, indexing="ij"), axis=-1)
    uv = cycles[:, None, None] + alias  # in cycles per pixel
    uvw = (uv / step) @ rotation[:2]
    (visible,) = normalize_sky_components([component])
    truth = component_uv_response(visible, uvw[..., 0], uvw[..., 1], uvw[..., 2])
    truth = truth * np.sinc(uv).prod(-1) * np.exp(2j * np.pi * (alias @ pixel))
    waves = [
        np.exp(2j * np.pi * cycles[:, [i]] * x / step[i]) for i, x in enumerate((l, m))
    ]
    transform = np.einsum("ij,jk,ik->i", waves[0], image, waves[1])
    np.testing.assert_allclose(
        transform, truth.sum((1, 2)), rtol=0, atol=ALIASES.get(kind, 1e-10)
    )


@pytest.mark.parametrize("kind", sorted(SHAPES))
def test_interpolated_pixels(kind, monkeypatch):
    """The same image without the interpolation. The component is on the corner of four tiles."""
    component = {"kind": kind, "flux": 1.0, "ra_dec": CENTER, **in_radians(SHAPES[kind], 30 * ARCSEC)}  # fmt: skip
    axes = axes_around([0.0, 0.0], (320, 280), ARCSEC, (0.7, 0.2))
    image = sky_model_image([component], *axes, CENTER)
    monkeypatch.setattr(component_pixel_flux, "_SMOOTH_TILE", 0)
    truth = sky_model_image([component], *axes, CENTER)
    assert (image != truth).any()  # by the rounding
    np.testing.assert_allclose(image, truth, rtol=0, atol=1e-13)


def test_a_reversed_axis_gives_the_reversed_image():
    """The image shows a part of the component."""
    component = {"kind": "m_ring", "flux": 1.0, "ra_dec": CENTER, **in_radians(SHAPES["m_ring"], ARCSEC)}  # fmt: skip
    l_axis, m_axis = axes_around([4 * ARCSEC, 0.0], (20, 17), ARCSEC)
    image = sky_model_image([component], l_axis, m_axis, CENTER)
    assert 0.3 < image.sum() < 0.8
    for l_step, m_step in ((-1, 1), (1, -1), (-1, -1)):
        turned = sky_model_image([component], l_axis[::l_step], m_axis[::m_step], CENTER)  # fmt: skip
        np.testing.assert_allclose(
            turned, image[::l_step, ::m_step], rtol=0, atol=1e-14
        )


def test_memory_of_a_shapelet_with_unequal_scales():
    """It does not grow with the ratio of the scales."""
    axes = axes_around([0.0, 0.0], (120, 110), ARCSEC)
    peaks = []
    for shorter in (10.0, 0.1):
        component = {"kind": "shapelet", "flux": 1.0, "ra_dec": CENTER, "pa": 0.6,
                     "scale": [10.0 * ARCSEC, shorter * ARCSEC], "coefficients": np.eye(5)}  # fmt: skip
        tracemalloc.start()
        sky_model_image([component], *axes, CENTER)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert peaks[1] < 2 * peaks[0]


@pytest.mark.parametrize("radius", [450.0, 1e6])
@pytest.mark.parametrize("kind", ["gaussian_ring", "annulus", "disk"])
def test_a_very_narrow_blur_has_no_effect(kind, radius):
    """On the pixels at the rim. The blurs are below and above the width of a line."""
    cell = 0.01 * ARCSEC
    shape = {
        "gaussian_ring": {"radius": radius},
        "annulus": {"radius": radius, "inner_radius": 0.5 * radius},
        "disk": {"major": 2 * radius, "minor": 2 * radius},
    }[kind]
    rim = np.array([0.6, 0.8]) * radius * cell
    l_axis, m_axis = axes_around(rim, (30, 27), cell, (0.2, -0.4))
    component = {"kind": kind, "flux": 1.0, "ra_dec": CENTER, **in_radians(shape, cell)}
    sharp, *blurred = (
        sky_model_image([{**component, "fwhm": f * cell}], l_axis, m_axis, CENTER)
        for f in (0.0, 1e-7, 2.4e-6, 3e-6, 5e-6, 1e-5)
    )
    for image in blurred:
        np.testing.assert_allclose(image, sharp, rtol=0, atol=1e-6 * sharp.max())


@pytest.mark.parametrize("order", [0, 1, 20])
def test_brightness_of_a_mode_of_a_ring(order):
    """The sum over the points of the ring, for blurs down to ``1e-6`` of the radius."""
    for sigma in (0.1, 1e-3, 1e-4, 1e-6):
        r = 1.0 + sigma * np.array([-3.0, 0.0, 2.0])
        angle, step = np.linspace(-15 * sigma, 15 * sigma, 401, retstep=True)
        distance2 = (r[:, None] - 1) ** 2 + 4 * r[:, None] * np.sin(angle / 2) ** 2
        truth = np.exp(-0.5 * distance2 / sigma**2) @ np.cos(order * angle)
        truth *= step / (2 * np.pi * sigma) ** 2
        brightness = component_pixel_flux.blurred_ring_brightness(r, 1.0, sigma, order)
        np.testing.assert_allclose(brightness, truth, rtol=1e-9)


def test_flux_of_a_ring_with_a_very_narrow_blur():
    """The rounding of the radii changes the integral of the brightness, but not the flux."""
    axis = (np.arange(920) - 459.4) * ARCSEC
    component = {"kind": "gaussian_ring", "flux": 1.0, "ra_dec": CENTER,
                 "radius": 450 * ARCSEC, "fwhm": 2.4e-6 * ARCSEC}  # fmt: skip
    image = sky_model_image([component], axis, axis, CENTER)
    np.testing.assert_allclose(image.sum(), 1.0, rtol=0, atol=1e-11)


def test_pixels_of_a_thin_ring_with_many_modes():
    """A pixel has the flux between two crossings of its sides, at the position angles ``phi``."""
    radius, order = 3.0, np.arange(1, 41)
    beta = 0.3 * 1j**order / order
    l_axis, m_axis = axes_around([0.0, 0.0], (10, 9), 1.0, (0.2, -0.4))
    component = {"kind": "m_ring", "flux": 1.0, "ra_dec": CENTER, "radius": radius * ARCSEC,
                 "fwhm": 0.0, "beta": beta}  # fmt: skip
    image = sky_model_image([component], l_axis * ARCSEC, m_axis * ARCSEC, CENTER)

    sides = np.append(l_axis[::-1] - 0.5, l_axis[0] + 0.5), np.append(m_axis - 0.5, m_axis[-1] + 0.5)  # fmt: skip
    of_l, of_m = (np.arcsin(np.clip(s / radius, -1, 1)) for s in sides)
    phi = np.concatenate([of_l, np.pi - of_l, np.pi / 2 - of_m, of_m - np.pi / 2])
    phi = np.unique(np.append((phi + np.pi) % (2 * np.pi) - np.pi, np.pi))
    modes = np.exp(1j * np.outer(phi, order)) @ (beta / (1j * order))
    flux = np.diff(phi + 2 * modes.real) / (2 * np.pi)
    middle = 0.5 * (phi[1:] + phi[:-1])
    truth = np.histogram2d(
        radius * np.sin(middle), radius * np.cos(middle), sides, weights=flux
    )[0][::-1]
    np.testing.assert_allclose(image, truth, rtol=0, atol=ROUNDING)


@pytest.mark.parametrize("fwhm, size", [(0.4, 14), (1.0, 14), (3.0, 14), (150.0, 160)])
def test_pixels_of_a_gaussian_are_products_of_error_functions(fwhm, size):
    """The pixels of the largest one are interpolated."""
    step = np.array([-2.0, 1.5]) * ARCSEC
    l_axis = (np.arange(size) - 0.45 * size) * step[0]
    m_axis = (np.arange(size - 3) - 0.47 * size) * step[1]
    sigma = fwhm * 2.0 * ARCSEC / FWHM

    def share(axis, width):
        ends = (axis[:, None] + 0.5 * np.abs(width) * np.array([-1, 1])) / sigma
        return 0.5 * np.diff(erf(ends / np.sqrt(2)), axis=1)[:, 0]

    component = {"kind": "gaussian", "flux": 2.0, "ra_dec": CENTER,
                 "major": FWHM * sigma, "minor": FWHM * sigma}  # fmt: skip
    image = sky_model_image([component], l_axis, m_axis, CENTER)
    truth = 2.0 * np.outer(share(l_axis, step[0]), share(m_axis, step[1]))
    np.testing.assert_allclose(
        image, truth, rtol=0, atol=5 * ROUNDING * min(1.0, 10 * truth.max())
    )


@pytest.mark.parametrize(
    "limb_darkening, size", [(-1.0, 260), (0.0, 260), (1.0, 260), (1000.0, 1000)]
)
def test_rows_and_columns_of_a_disk(limb_darkening, size):
    """The sum of ``(1 - r^2)^(nu - 1)`` over ``y`` is ``(1 - x^2)^(nu - 1/2)``: its integral is a beta function."""
    cell, diameters = ARCSEC, np.array([1.0, 1.2]) * size * ARCSEC
    axes = -(np.arange(300) - 151.3) * cell, (np.arange(340) - 164.8) * cell
    component = {"kind": "disk", "flux": 1.0, "ra_dec": CENTER, "major": diameters[1],
                 "minor": diameters[0], "limb_darkening": limb_darkening}  # fmt: skip
    image = sky_model_image([component], *axes, CENTER)
    for i, (axis, diameter) in enumerate(zip(axes, diameters, strict=True)):
        ends = np.abs(axis[:, None] + 0.5 * cell * np.array([-1, 1])) / (0.5 * diameter)
        share = 0.5 * betainc(
            0.5, 0.5 * limb_darkening + 1.5, np.minimum(ends, 1.0) ** 2
        )
        side = np.sign(axis[:, None] + 0.5 * cell * np.array([-1, 1]))
        truth = np.diff(side * share, axis=1)[:, 0]
        np.testing.assert_allclose(
            image.sum(1 - i), truth, rtol=0, atol=1e-10 * truth.max()
        )


def test_pixel_with_the_infinite_centre_of_an_inclined_power_law():
    """In polar coordinates the brightness times ``r`` is smooth in ``t = r^(2 - index)``."""
    index, inclination, pa = 1.8, np.radians(80.0), 0.4
    cutoff, cell = 3.0 * ARCSEC, 2.0 * ARCSEC
    q = np.cos(inclination)
    x, weight_x = np.polynomial.legendre.leggauss(600)
    angle = np.pi / 4 * x + np.arange(4)[:, None] * np.pi / 2
    border = 0.5 * cell / np.cos(np.pi / 4 * x)
    stretch = np.sqrt(np.cos(angle - pa) ** 2 + (np.sin(angle - pa) / q) ** 2)
    x, weight_t = np.polynomial.legendre.leggauss(60)
    t = 0.5 * (x[:, None, None] + 1) * border ** (2 - index)
    radial = np.exp(-0.5 * (t ** (1 / (2 - index)) * stretch / cutoff) ** 2)
    radial = np.einsum("i,ijk->jk", weight_t, radial) * border ** (2 - index) / 2
    norm = np.pi * (2 * cutoff**2) ** (1 - index / 2) * gamma(1 - index / 2) * q
    truth = np.pi / 4 * np.sum(weight_x * radial * stretch**-index)
    truth /= (2 - index) * norm

    component = {"kind": "tapered_power_law", "flux": 1.0, "ra_dec": CENTER, "pa": pa,
                 "cutoff_radius": cutoff, "index": index, "inclination": inclination}  # fmt: skip
    l_axis, m_axis = axes_around([0.0, 0.0], (9, 6), cell)
    image = sky_model_image([component], l_axis, m_axis, CENTER)
    np.testing.assert_allclose(image[4, 3], truth, rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    "shape",
    [
        {"kind": "gaussian", "major": 2.0, "minor": 0.7, "pa": 0.5},
        {"kind": "disk", "major": 3.0, "minor": 0.0, "pa": 0.5},
        {"kind": "gaussian_ring", "radius": 1.5, "fwhm": 0.0, "inclination": 1.3, "pa": 0.5},
        {"kind": "m_ring", "radius": 1.5, "fwhm": 0.5, "beta": [0.2j, 0.1], "pa": 0.5},
        {"kind": "crescent", "radius": 2.0, "inner_radius": 1.2, "offset": 0.5, "floor": 0.2},
        {"kind": "annulus", "radius": 2.0, "inner_radius": 1.6, "fwhm": 0.01, "inclination": 1.0},
        {"kind": "exponential_disk", "scale_radius": 0.3, "inclination": 1.2, "pa": 0.5},
        {"kind": "tapered_power_law", "cutoff_radius": 0.9, "index": 1.8, "inclination": 1.3},
        {"kind": "shapelet", "scale": [0.8, 0.5], "coefficients": [[1.0, 0.3, 0.2], [0.4, 0, 0]]},
    ],
    ids=lambda shape: shape["kind"],
)  # fmt: skip
def test_a_component_below_a_pixel_has_its_flux(shape):
    """On the centre of a pixel and on the corner of four."""
    lmn, source = direction_at(CENTER, np.radians(2.0), np.radians(200.0))
    for cell in (2.5 * ARCSEC, 500 * ARCSEC):
        component = {"flux": 1.0, "ra_dec": source, **in_radians(shape, 0.5 * ARCSEC)}
        for shift in ((0.0, 0.0), (0.5, 0.5)):
            l_axis, m_axis = axes_around(lmn, (20, 17), cell, shift)
            image = sky_model_image([component], l_axis, m_axis, CENTER)
            np.testing.assert_allclose(image.sum(), 1.0, rtol=0, atol=1e-9)
            if shape["kind"] != "shapelet":
                assert image.min() > -1e-10


@pytest.mark.parametrize("size", [0.0, 2e-9])
def test_a_blurred_disk_without_a_size_is_a_gaussian(size):
    cell = ARCSEC
    l_axis, m_axis = axes_around([0.0, 0.0], (30, 27), cell, (0.2, -0.4))
    disk = {
        "kind": "disk",
        "major": size * cell,
        "minor": size * cell,
        "fwhm": 6 * cell,
    }
    gaussian = {"kind": "gaussian", "major": 6 * cell, "minor": 6 * cell}
    images = [
        sky_model_image([{**c, "flux": 1.0, "ra_dec": CENTER}], l_axis, m_axis, CENTER)
        for c in (disk, gaussian)
    ]
    np.testing.assert_allclose(*images, rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    "distance, pa, length, cell, error",
    [
        (45.0, 2.1, 20.0, 0.8, 1e-8),
        (65.0, 1.2, 10.0, 0.4, 1e-8),
        (89.0, 0.2, 0.006, 0.0004, 1e-7),
    ],
)
def test_pixels_of_a_line(distance, pa, length, cell, error):
    """A disk without a minor axis is a part of a great circle. A pixel has the flux between two crossings of its sides."""
    distance, length, cell = np.radians([distance, length, cell])
    lmn, source = direction_at(CENTER, distance, 2.0)
    l_axis, m_axis = axes_around(lmn, (30, 26), cell, (0.2, -0.4))
    component = {"kind": "disk", "flux": 1.0, "ra_dec": source, "major": length,
                 "minor": 0.0, "limb_darkening": 2.0, "pa": pa}  # fmt: skip
    image = sky_model_image([component], l_axis, m_axis, CENTER)

    along = [np.sin(pa), np.cos(pa), 0.0] @ local_axes(source) @ local_axes(CENTER).T
    sides = [np.append(a - 0.5 * s, a[-1] + 0.5 * s) for a, s in ((l_axis[::-1], cell), (m_axis, cell))]  # fmt: skip
    end = np.arcsin(0.5 * length)
    angles = [[-end, end]]  # from the source to the crossings
    for side, at_source, slope in zip(sides, lmn[:2], along[:2], strict=True):
        turn = np.arccos(np.clip(side / np.hypot(at_source, slope), -1.0, 1.0))
        for angle in np.arctan2(slope, at_source) + np.array([-turn, turn]):
            angles.append(np.clip((angle + np.pi) % (2 * np.pi) - np.pi, -end, end))
    angles = np.unique(np.concatenate(angles))
    x = np.clip(np.sin(angles) / (0.5 * length), -1.0, 1.0)
    flux = 0.5 * np.diff(np.sign(x) * betainc(0.5, 2.5, x**2))
    middle = 0.5 * (angles[1:] + angles[:-1])
    l, m, _ = np.outer(lmn, np.cos(middle)) + np.outer(along, np.sin(middle))
    truth = np.histogram2d(l, m, sides, weights=flux)[0][::-1]
    np.testing.assert_allclose(image, truth, rtol=0, atol=error)


def test_hole_of_a_wide_crescent_is_empty():
    """The pixels where the hole touches the rim, 12 degrees from the centre of the crescent."""
    radius, hole, cell, pa = np.radians(12.0), np.radians(6.0), np.radians(1 / 60), 1.5
    component = {"kind": "crescent", "flux": 1.0, "ra_dec": CENTER, "radius": radius,
                 "inner_radius": hole, "offset": radius - hole, "pa": pa}  # fmt: skip
    centre = -(radius - hole) * np.array([np.sin(pa), np.cos(pa)])  # of the hole
    l, m = axes_around(centre * radius / (radius - hole), (60, 50), cell)
    image = sky_model_image([component], l, m, CENTER)
    r = np.hypot(l[:, None], m)
    from_hole = np.hypot(l[:, None] - centre[0], m - centre[1])
    brightness = ((r < radius) & (from_hole > hole)) / (np.pi * (radius**2 - hole**2))
    not_cut = (np.abs(r - radius) > cell) & (np.abs(from_hole - hole) > cell)
    assert np.count_nonzero(not_cut & (from_hole < hole)) > 500
    np.testing.assert_allclose(
        image[not_cut], brightness[not_cut] * cell**2, rtol=0, atol=1e-12
    )


@pytest.mark.parametrize(
    "radius, distance, position_angle, size, order",
    [(5.0, 78.0, 0.0, 400, 6), (5.0, 78.0, 45.0, 400, 6), (55.0, 3.0, 50.0, 22, 40)],
)
def test_a_disk_in_an_image_of_the_whole_sky(
    radius, distance, position_angle, size, order
):
    """The brightness ``b`` per ``dl' dm' = n' / n dl dm``, integrated over the pixels in the disk."""
    radius, distance, position_angle = np.radians([radius, distance, position_angle])
    cell = 2 / size
    axis = (np.arange(size) - 0.5 * size + 0.8) * cell

    def draw(distance):
        lmn, source = direction_at(CENTER, distance, position_angle)
        component = {"kind": "annulus", "flux": 1.0, "ra_dec": source,
                     "radius": np.sin(radius), "inner_radius": 0.0}  # fmt: skip
        return sky_model_image([component], axis, axis, CENTER), lmn

    image, source = draw(distance)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes, weights = np.pad(nodes, 1, constant_values=(-1, 1)), np.pad(weights, 1)
    points = axis[:, None] + 0.5 * cell * nodes
    l, m = points[:, None, :, None], points[None, :, None, :]
    n2 = 1 - l**2 - m**2
    n = np.sqrt(np.where(n2 > 0, n2, np.nan))
    n_source = l * source[0] + m * source[1] + n * source[2]
    truth = np.einsum("ijkl,k,l->ij", n_source / n, weights, weights)
    truth *= cell**2 / 4 / (np.pi * np.sin(radius) ** 2)
    inside = (n_source > np.cos(radius)).all((2, 3))
    assert np.count_nonzero(inside) > 100
    np.testing.assert_allclose(image[inside], truth[inside], rtol=0, atol=1e-11)
    beside = ~(n_source > np.cos(1.2 * radius)).any((2, 3))
    np.testing.assert_allclose(image[beside], 0.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(image.sum(), 1.0, rtol=0, atol=1e-10)
    with pytest.raises(ValueError, match="horizon"):
        draw(np.radians(86.0))


@pytest.mark.parametrize("radius", [80.0, 85.0])
def test_pixels_90_degrees_from_a_wide_disk(radius):
    """No pixel of the image is near its horizon."""
    axis = (np.arange(40) - 19.5) / 40
    lmn, source = direction_at(CENTER, np.radians(60.0), np.radians(30.0))
    radius, edge = np.sin(np.radians(radius)), np.cos(np.radians(radius))
    component = {"kind": "annulus", "flux": 1.0, "ra_dec": source, "radius": radius, "inner_radius": 0.0}  # fmt: skip
    image = sky_model_image([component], axis, axis, CENTER)
    n = np.sqrt(1 - axis[:, None] ** 2 - axis**2)
    n_source = axis[:, None] * lmn[0] + axis * lmn[1] + n * lmn[2]
    truth = n_source / n / (np.pi * radius**2) / 40**2  # at the centre of the pixels
    inside, beside = n_source > edge + 0.03, n_source < edge - 0.03
    assert (n_source < -0.1).any()
    np.testing.assert_allclose(image[inside], truth[inside], rtol=0, atol=2e-3 * truth.max())  # fmt: skip
    np.testing.assert_allclose(image[beside], 0.0, rtol=0, atol=1e-14)


def test_a_component_that_cannot_be_drawn_is_refused():
    l_axis = -(np.arange(41) - 20) * 0.05  # to 90 degrees from the centre
    m_axis = (np.arange(39) - 19) * 0.0512

    def draw(kind, distance, l_axis=l_axis, m_axis=m_axis, angle=0.0, **shape):
        _, source = direction_at(CENTER, np.radians(distance), angle)
        component = {"kind": kind, "flux": 1.0, "ra_dec": source, **shape}
        return sky_model_image([component], l_axis, m_axis, CENTER)

    disk = {"major": np.radians(10.0), "minor": np.radians(6.0)}
    np.testing.assert_allclose(
        draw("disk", 40.0, **disk).sum(), 1.0, rtol=0, atol=1e-12
    )
    # behind the image: the direction cosines l and m are those of a source in front
    for distance in (140.0, 179.5):
        assert not draw("disk", distance, **disk).any()
        assert not draw("point", distance).any()
    line = {"major": np.radians(20.0), "minor": np.radians(0.1), "pa": np.pi / 2}
    # behind the horizon and parallel to it
    assert not draw("disk", 91.0, m_axis=l_axis, **line).any()
    # more than 85 degrees from the centre of a crescent that covers almost a hemisphere
    half = 0.65 * np.linspace(0, 1, 40)
    wide = {"radius": 0.97, "inner_radius": 0.3, "offset": 0.66}
    for pa in np.linspace(0, 2 * np.pi, 8):
        image = draw("crescent", 85.0, -half, -half, np.radians(45.0), pa=pa, **wide)
        np.testing.assert_allclose(image, 0.0, rtol=0, atol=1e-14)
    with pytest.raises(ValueError, match="horizon"):
        draw("disk", 88.0, **disk)
    with pytest.raises(ValueError, match="hemisphere"):
        draw("gaussian", 0.0, major=0.7, minor=0.5)
    for kind, shape in (("disk", disk), ("point", {})):
        with pytest.raises(ValueError, match="l_axis must have at least two"):
            draw(kind, 0.0, l_axis[:1], **shape)
        with pytest.raises(ValueError, match="l_axis must be a regular axis"):
            draw(kind, 0.0, l_axis**3, **shape)


def test_a_profile_with_a_wrong_flux_is_refused():
    (profile,) = component_pixel_flux.gaussian_profile(
        5 * ARCSEC, 3 * ARCSEC, 0.4, smallest=1e-6 * ARCSEC
    )
    sides = (np.arange(40) - 20) * ARCSEC
    for error in (0.0, 2e-6, -2e-6):
        tiles = component_pixel_flux.pixel_flux(
            [replace(profile, share=1.0 + error)], np.eye(3), sides, sides
        )
        if error:
            with pytest.raises(ValueError, match="in the image: its parameters"):
                list(tiles)
        else:
            np.testing.assert_allclose(
                sum(f.sum() for _, f in tiles), 1.0, rtol=0, atol=1e-10
            )
