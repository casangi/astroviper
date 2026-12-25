"""The six analytic components added on top of Gaussian / disk / Gaussian ring, and the blurred disk.

Every response ``T(u, v, w)`` is pinned to brute-force integration of its
image-plane twin with the paraxial quadratic phase (a 2-D grid oracle, or a
polar quadrature for the smooth circular profiles), to its tangent-plane
closed form at ``w = 0``, and to the neighbouring components in their common
limits.  Large ``w`` and long baselines are compared with a sum over the points
of the component.  A dense point-source grid pushed through the simulator checks
the wiring (rotation into the source frame plus the w term) for an m-ring.
"""

import tracemalloc

import numpy as np
import pytest
from scipy.special import erf, gamma, hyp1f1, j0, j1, jv

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
)
from astroviper.processing_functions.simulation import (
    annulus_image,
    annulus_uv_response,
    calculate_visibilities,
    component_series,
    crescent_image,
    crescent_uv_response,
    elliptical_gaussian_uv_response,
    exponential_disk_image,
    exponential_disk_uv_response,
    gaussian_ring_uv_response,
    limb_darkened_disk_image,
    limb_darkened_disk_uv_response,
    m_ring_image,
    m_ring_uv_response,
    shapelet_image,
    shapelet_uv_response,
    tapered_power_law_image,
    tapered_power_law_uv_response,
)
from astroviper.processing_functions.simulation.gaussian_source import FWHM_TO_SIGMA
from astroviper.processing_functions.simulation.sky_components import (
    component_uv_response,
    normalize_sky_component,
)
from astroviper.processing_functions.visibility_prediction.calculate_visibilities_cpp import (
    cpp_kernel_available,
)

# Baselines up to 100 wavelengths, w up to 3000 wavelengths; the components are
# ~1 degree so that the Fresnel parameter pi w theta^2 is of order unity.
RNG = np.random.default_rng(7)
U = RNG.uniform(-100, 100, 8)
V = RNG.uniform(-100, 100, 8)
W = RNG.uniform(-3000, 3000, 8)
U[0] = V[0] = W[0] = 0.0
U[1], V[1], W[1] = 60.0, -20.0, 0.0


def grid_oracle(image, extent, n, u, v, w):
    """sum b(l, m) exp(-i pi w (l^2 + m^2)) exp(2 pi i (u l + v m)) dl dm on a fine grid."""
    axis = (np.arange(n) - n // 2) * (2 * extent / n)
    l_grid, m_grid = np.meshgrid(axis, axis, indexing="ij")
    brightness = image(l_grid, m_grid)
    cell = axis[1] - axis[0]
    return np.array(
        [
            np.sum(brightness * np.exp(-1j * np.pi * ww * (l_grid**2 + m_grid**2) + 2j * np.pi * (uu * l_grid + vv * m_grid))) * cell**2
            for uu, vv, ww in zip(u, v, w, strict=True)
        ]
    )  # fmt: skip


def polar_oracle(radial, r_max, k1, k2, w1, w2, n_r=1000, n_phi=512, power=2.0):
    """The same integral for a circular profile in its face-on frame, with the anisotropic phase."""
    t_nodes, t_weights = np.polynomial.legendre.leggauss(n_r)
    t_max = r_max ** (1.0 / power)
    t = t_max * (t_nodes + 1) / 2
    r = t**power
    weight_r = radial(r) * r * power * t ** (power - 1) * t_weights * t_max / 2
    phi = np.arange(n_phi) * 2 * np.pi / n_phi
    x = r[:, None] * np.cos(phi)[None, :]
    y = r[:, None] * np.sin(phi)[None, :]
    weight = weight_r[:, None] * (2 * np.pi / n_phi)
    return np.array(
        [
            np.sum(weight * np.exp(-1j * np.pi * (b1 * x**2 + b2 * y**2) + 2j * np.pi * (a1 * x + a2 * y)))
            for a1, a2, b1, b2 in zip(k1, k2, w1, w2, strict=True)
        ]
    )  # fmt: skip


def deproject(u, v, pa, q):
    return u * np.sin(pa) + v * np.cos(pa), q * (u * np.cos(pa) - v * np.sin(pa))


def image_flux(image, extent=0.08, n=1024):
    axis = (np.arange(n) - n // 2) * (2 * extent / n)
    l_grid, m_grid = np.meshgrid(axis, axis, indexing="ij")
    cell = axis[1] - axis[0]
    return image(l_grid, m_grid).sum() * cell**2


class TestMRing:
    def test_thick_stretched_m_ring_matches_oracle_and_limits(self):
        radius, fwhm, inclination, pa = 0.02, 0.008, np.deg2rad(50), 0.7
        beta = [0.3 * np.exp(1j * 2.0), 0.1 * np.exp(-0.5j)]
        response = m_ring_uv_response(U, V, radius, beta, fwhm, inclination, pa, w=W)
        oracle = grid_oracle(
            lambda l_grid, m_grid: m_ring_image(l_grid, m_grid, radius, beta, fwhm, inclination, pa),
            0.08, 256, U, V, W,
        )  # fmt: skip
        np.testing.assert_allclose(response, oracle, atol=1e-11)
        assert abs(response[0] - 1.0) < 1e-14
        assert (
            np.abs(
                response - m_ring_uv_response(U, V, radius, beta, fwhm, inclination, pa)
            ).max()
            > 0.05
        )
        # no modes: the Gaussian ring
        np.testing.assert_allclose(
            m_ring_uv_response(U, V, radius, [], fwhm, inclination, pa, w=W),
            gaussian_ring_uv_response(U, V, radius, fwhm, inclination, pa, w=W),
            atol=1e-13,
        )
        # face on, tangent plane: the classic sum beta_m i^m J_m(2 pi R rho) e^{i m phi}
        thin = m_ring_uv_response(U, V, radius, beta)
        rho = np.hypot(U, V)
        phi = np.arctan2(U, V)  # from +v (north) towards +u (east)
        expected = j0(2 * np.pi * radius * rho).astype(complex)
        for order, coefficient in enumerate(beta, start=1):
            term = (
                coefficient
                * 1j**order
                * jv(order, 2 * np.pi * radius * rho)
                * np.exp(1j * order * phi)
            )
            expected += term + (-1) ** order * np.conj(
                term
            )  # beta_{-m} = conj(beta_m), J_{-m} = (-1)^m J_m
        np.testing.assert_allclose(thin, expected, atol=1e-14)
        assert np.abs(thin).max() > 1.0 - 1e-12 and np.abs(thin[2:]).min() < 0.9

    def test_m_ring_image_flux_and_asymmetry(self):
        radius, fwhm = 0.02, 0.006
        beta = [0.4]  # bright side at phi = 0, i.e. towards +m
        image = lambda l_grid, m_grid: m_ring_image(l_grid, m_grid, radius, beta, fwhm)  # noqa: E731
        np.testing.assert_allclose(image_flux(image), 1.0, atol=1e-6)
        north = m_ring_image(0.0, radius, radius, beta, fwhm)
        south = m_ring_image(0.0, -radius, radius, beta, fwhm)
        # the thin ring has I(0) / I(pi) = 1.8 / 0.2; the blur mixes in ive(1, z) / ive(0, z)
        from scipy.special import ive

        z = radius**2 / (fwhm * FWHM_TO_SIGMA) ** 2
        ratio = (ive(0, z) + 0.8 * ive(1, z)) / (ive(0, z) - 0.8 * ive(1, z))
        np.testing.assert_allclose(north / south, ratio, rtol=1e-10)
        assert 8 < ratio < 9
        # 2 Re(beta e^{i phi}) = 2 |beta| cos(phi + arg beta): a phase of +90 degrees puts the
        # bright side at position angle -90 degrees (west), the eht-imaging convention
        west = m_ring_image(-radius, 0.0, radius, [0.4j], fwhm)
        east = m_ring_image(radius, 0.0, radius, [0.4j], fwhm)
        np.testing.assert_allclose(west / east, ratio, rtol=1e-10)
        with pytest.raises(ValueError):
            m_ring_uv_response(U, V, radius, beta, fwhm, np.pi / 2, 0.0)
        with pytest.raises(ValueError):
            m_ring_image(0.0, 0.0, radius, beta, 0.0)


class TestCrescent:
    def test_blurred_crescent_matches_oracle(self):
        radius, inner, offset, pa, floor, fwhm = 0.02, 0.012, 0.005, 1.1, 0.1, 0.005
        response = crescent_uv_response(
            U, V, radius, inner, offset, pa, floor, fwhm, w=W
        )
        oracle = grid_oracle(
            lambda l_grid, m_grid: crescent_image(l_grid, m_grid, radius, inner, offset, pa, floor, fwhm),
            0.08, 256, U, V, W,
        )  # fmt: skip
        np.testing.assert_allclose(response, oracle, atol=1e-8)
        assert response[0] == 1.0
        assert (
            np.abs(
                response
                - crescent_uv_response(U, V, radius, inner, offset, pa, floor, fwhm)
            ).max()
            > 0.05
        )

    @pytest.mark.parametrize(
        ("radius", "inner", "offset"),
        # the second hole touches the rim: in double precision 0.025 + 0.005 is a little above 0.03
        [(0.02, 0.012, 0.006), (0.03, 0.025, 0.005)],
    )
    def test_sharp_crescent_closed_form_and_limits(self, radius, inner, offset):
        pa, floor = 0.4, 0.2
        response = crescent_uv_response(U, V, radius, inner, offset, pa, floor)
        # two Airy patterns; the hole is displaced away from the bright side
        rho = np.hypot(U, V)

        def airy(r):
            return np.where(
                rho > 0,
                2 * j1(2 * np.pi * r * rho) / np.where(rho > 0, 2 * np.pi * r * rho, 1),
                1.0,
            )  # noqa: E731

        a_l, a_m = -offset * np.sin(pa), -offset * np.cos(pa)
        weight = (1 - floor) * inner**2
        expected = (
            radius**2 * airy(radius)
            - weight * np.exp(2j * np.pi * (U * a_l + V * a_m)) * airy(inner)
        ) / (radius**2 - weight)
        np.testing.assert_allclose(response, expected, atol=1e-14)
        # oracle of the sharp image (rim-limited accuracy)
        oracle = grid_oracle(
            lambda l_grid, m_grid: crescent_image(l_grid, m_grid, radius, inner, offset, pa, floor),
            0.08, 1024, U, V, np.zeros_like(W),
        )  # fmt: skip
        np.testing.assert_allclose(response, oracle, atol=2e-3)
        # floor = 1 is the uniform disk; offset = 0 and floor = 0 the annulus
        np.testing.assert_allclose(
            crescent_uv_response(U, V, radius, inner, offset, pa, 1.0, w=W),
            limb_darkened_disk_uv_response(U, V, 2 * radius, 2 * radius, 0.0, 0.0, w=W),
            atol=1e-13,
        )
        np.testing.assert_allclose(
            crescent_uv_response(U, V, radius, inner, 0.0, pa, 0.0, fwhm=0.004, w=W),
            annulus_uv_response(U, V, radius, inner, fwhm=0.004, w=W),
            atol=1e-13,
        )
        # the bright side is where the crescent is thick; opposite to it, inside the
        # displaced hole, only the floor is left
        r = 0.85 * radius * np.array([1, -1])
        bright, dark = crescent_image(
            r * np.sin(pa), r * np.cos(pa), radius, inner, offset, pa, floor
        )
        assert bright > 0
        np.testing.assert_allclose(dark, floor * bright)
        with pytest.raises(ValueError, match="radius=.*inner_radius=.*offset="):
            # the hole passes the rim
            crescent_uv_response(U, V, radius, inner, 1.001 * (radius - inner), pa)


class TestAnnulus:
    def test_blurred_inclined_annulus_matches_oracle(self):
        radius, inner, inclination, pa, fwhm = 0.02, 0.014, np.deg2rad(45), 0.3, 0.004
        response = annulus_uv_response(U, V, radius, inner, inclination, pa, fwhm, w=W)
        oracle = grid_oracle(
            lambda l_grid, m_grid: annulus_image(l_grid, m_grid, radius, inner, inclination, pa, fwhm),
            0.08, 256, U, V, W,
        )  # fmt: skip
        np.testing.assert_allclose(response, oracle, atol=1e-8)
        assert response[0] == 1.0
        assert (
            np.abs(
                response
                - annulus_uv_response(U, V, radius, inner, inclination, pa, fwhm)
            ).max()
            > 0.05
        )

    def test_sharp_annulus_closed_form_and_disk_limit(self):
        radius, inner, inclination, pa = 0.02, 0.014, np.deg2rad(45), 0.3
        k1, k2 = deproject(U, V, pa, np.cos(inclination))
        rho = np.hypot(k1, k2)

        def airy(r):
            return np.where(
                rho > 0,
                2 * j1(2 * np.pi * r * rho) / np.where(rho > 0, 2 * np.pi * r * rho, 1),
                1.0,
            )  # noqa: E731

        expected = (radius**2 * airy(radius) - inner**2 * airy(inner)) / (
            radius**2 - inner**2
        )
        np.testing.assert_allclose(
            annulus_uv_response(U, V, radius, inner, inclination, pa),
            expected,
            atol=1e-14,
        )
        np.testing.assert_allclose(
            annulus_uv_response(U, V, radius, 0.0, inclination, pa, w=W),
            limb_darkened_disk_uv_response(
                U, V, 2 * radius, 2 * radius * np.cos(inclination), pa, 0.0, w=W
            ),
            atol=1e-13,
        )

        def image(l_grid, m_grid):
            return annulus_image(l_grid, m_grid, radius, inner, inclination, pa)  # noqa: E731

        np.testing.assert_allclose(image_flux(image), 1.0, atol=3e-3)
        with pytest.raises(ValueError):
            annulus_uv_response(U, V, radius, radius, inclination, pa)


class TestExponentialDisk:
    @pytest.mark.parametrize("inclination_deg", [0.0, 60.0])
    def test_matches_polar_oracle_and_closed_form(self, inclination_deg):
        scale, inclination, pa = 0.006, np.deg2rad(inclination_deg), 0.9
        q = np.cos(inclination)
        k1, k2 = deproject(U, V, pa, q)
        response = exponential_disk_uv_response(U, V, scale, inclination, pa, w=W)
        oracle = polar_oracle(
            lambda r: np.exp(-r / scale) / (2 * np.pi * scale**2),
            40 * scale,
            k1,
            k2,
            W,
            q * q * W,
        )
        np.testing.assert_allclose(response, oracle, atol=1e-10)
        tangent = exponential_disk_uv_response(U, V, scale, inclination, pa)
        np.testing.assert_allclose(
            tangent, (1 + 4 * np.pi**2 * scale**2 * (k1**2 + k2**2)) ** -1.5, atol=1e-14
        )
        assert tangent.dtype == np.float64 and abs(response[0] - 1.0) < 1e-14
        assert np.abs(response - tangent).max() > 0.02

        # the sky image integrates to one and is stretched along the major axis
        def image(l_grid, m_grid):
            return exponential_disk_image(l_grid, m_grid, scale, inclination, pa)  # noqa: E731

        np.testing.assert_allclose(image_flux(image, 0.16, 2048), 1.0, atol=1e-5)

    def test_strongly_resolved_baselines(self):
        scale = 0.006
        rho = np.array([2e3, 1e4, 5e4])
        response = exponential_disk_uv_response(
            rho, 0 * rho, scale, w=np.full(3, 2000.0)
        )
        tangent = (1 + 4 * np.pi**2 * scale**2 * rho**2) ** -1.5
        assert np.all(np.abs(response) < 3 * tangent) and np.all(np.isfinite(response))


class TestTaperedPowerLaw:
    @pytest.mark.parametrize(
        ("index", "inclination_deg"), [(0.5, 0.0), (1.0, 55.0), (1.5, 30.0)]
    )
    def test_matches_polar_oracle_and_kummer(self, index, inclination_deg):
        cutoff, inclination, pa = 0.008, np.deg2rad(inclination_deg), 0.4
        q = np.cos(inclination)
        k1, k2 = deproject(U, V, pa, q)
        norm = 1 / (np.pi * (2 * cutoff**2) ** (1 - index / 2) * gamma(1 - index / 2))
        response = tapered_power_law_uv_response(
            U, V, cutoff, index, inclination, pa, w=W
        )
        oracle = polar_oracle(
            lambda r: norm * r ** (-index) * np.exp(-0.5 * r**2 / cutoff**2),
            12 * cutoff,
            k1,
            k2,
            W,
            q * q * W,
            power=2.5,
        )
        np.testing.assert_allclose(response, oracle, atol=1e-10)
        tangent = tapered_power_law_uv_response(U, V, cutoff, index, inclination, pa)
        np.testing.assert_allclose(
            tangent,
            hyp1f1(1 - index / 2, 1.0, -2 * np.pi**2 * cutoff**2 * (k1**2 + k2**2)),
            atol=1e-10,
        )
        assert (
            abs(response[0] - 1.0) < 1e-14 and np.abs(response - tangent).max() > 0.01
        )

    def test_matches_kummers_function_without_w(self):
        cutoff = 0.008
        decay = np.geomspace(1e-3, 1e4, 300)  # 2 pi^2 cutoff^2 k^2
        k = np.sqrt(decay / 2) / (np.pi * cutoff)
        for index in (0.0, 0.1, 1.0, 1.5, 1.99):
            response = tapered_power_law_uv_response(k, 0.0, cutoff, index)
            assert response.dtype == np.float64
            expected = hyp1f1(1 - index / 2, 1.0, -decay)
            np.testing.assert_allclose(response, expected, rtol=0, atol=2e-11)
        # 1F1(0.025; 1; -1e12) by mpmath with 30 digits
        k = np.sqrt(1e12 / 2) / (np.pi * cutoff)
        response = tapered_power_law_uv_response(k, 0.0, cutoff, 1.95)
        np.testing.assert_allclose(response, 0.49374981873154819, rtol=0, atol=2e-11)

    def test_index_zero_is_a_gaussian_and_image_is_normalised(self):
        cutoff = 0.008
        fwhm = cutoff / FWHM_TO_SIGMA
        np.testing.assert_allclose(
            tapered_power_law_uv_response(U, V, cutoff, 0.0, 0.5, 0.2, w=W),
            elliptical_gaussian_uv_response(U, V, fwhm, fwhm * np.cos(0.5), 0.2, w=W),
            atol=1e-14,
        )
        # the same brightness along both axes, whose integral in t = r^(2 - index) is the flux
        index, inclination, pa = 1.2, np.deg2rad(40), 0.3
        q = np.cos(inclination)
        nodes, weights = np.polynomial.legendre.leggauss(100)
        t_max = (10 * cutoff) ** (2 - index)
        r = (t_max * (nodes + 1) / 2) ** (1 / (2 - index))
        along, across = (
            tapered_power_law_image(l, m, cutoff, index, inclination, pa)
            for l, m in ((r * np.sin(pa), r * np.cos(pa)), (q * r * np.cos(pa), -q * r * np.sin(pa)))
        )  # fmt: skip
        np.testing.assert_allclose(across, along, rtol=1e-12)
        area = 2 * np.pi * q * r**index / (2 - index) * t_max / 2  # 2 pi q r dr
        np.testing.assert_allclose(np.sum(along * area * weights), 1.0, atol=1e-10)
        assert np.isinf(tapered_power_law_image(0.0, 0.0, cutoff, index))
        with pytest.raises(ValueError):
            tapered_power_law_uv_response(U, V, cutoff, 2.0)


class TestShapelet:
    def test_matches_oracle_and_gaussian_limit(self):
        scale = [0.006, 0.004]
        coefficients = np.array(
            [[1.0, 0.3, 0.0, 0.1], [0.2, 0.0, -0.1, 0.0], [0.0, 0.15, 0.0, 0.0]]
        )
        pa = 0.8
        response = shapelet_uv_response(U, V, scale, coefficients, pa, w=W)
        oracle = grid_oracle(
            lambda l_grid, m_grid: shapelet_image(
                l_grid, m_grid, scale, coefficients, pa
            ),
            0.06,
            256,
            U,
            V,
            W,
        )
        np.testing.assert_allclose(response, oracle, atol=1e-11)
        assert response[0] == 1.0
        assert (
            np.abs(response - shapelet_uv_response(U, V, scale, coefficients, pa)).max()
            > 0.02
        )
        # the zeroth-order shapelet is a Gaussian of sigma = beta along each axis
        beta = 0.005
        np.testing.assert_allclose(
            shapelet_uv_response(U, V, beta, [[1.0]], 0.3, w=W),
            elliptical_gaussian_uv_response(
                U, V, beta / FWHM_TO_SIGMA, beta / FWHM_TO_SIGMA, 0.3, w=W
            ),
            atol=1e-14,
        )

        def image(l_grid, m_grid):
            return shapelet_image(l_grid, m_grid, scale, coefficients, pa)  # noqa: E731

        np.testing.assert_allclose(image_flux(image, 0.06, 1024), 1.0, atol=1e-10)
        # no flux: an odd order, and two orders with opposite fluxes
        for coefficients in ([[0.0, 1.0]], [[1.0, 0.0, -1.41421356]]):
            with pytest.raises(ValueError, match="zero flux"):
                shapelet_uv_response(U, V, scale, coefficients)

    def test_orders_up_to_40_match_a_sum_along_each_axis(self):
        """``b = pi beta^2 w`` and ``y = 2 pi beta k`` up to 1000.

        Near ``b = 3``, ``y = 30`` the terms of a sum over the powers of ``x`` cancel most.
        """
        scale, pa = np.array([0.006, 0.004]), 0.8
        coefficients = np.zeros((41, 41))
        coefficients[[0, 40, 0, 17, 39], [0, 0, 40, 22, 39]] = 1.0, 1.0, -0.5, 0.7, 0.3
        b, y1, y2 = np.array([
            [0, 0, 0], [2.8, 30, -5], [-6.3, 20, 30], [0, -7, 3], [1000, 0, 0], [-1000, 1000, -700], [50, -600, 300],
        ]).T  # fmt: skip

        def transform(y, b):
            """``int h_n(t) exp(i y t - i b t^2) dt`` of the Hermite functions ``h_n``, ``n = 0 .. 40``."""
            step = 2 * np.pi / (abs(y) + 34 * (abs(b) + 1))
            t = np.arange(-17, 17, step)
            phase = np.exp(1j * (y * t - b * t**2))
            below, h, integrals = 0.0, np.pi**-0.25 * np.exp(-(t**2) / 2), []
            for n in range(41):
                integrals.append(step * (h @ phase))
                above = np.sqrt(2 / (n + 1)) * t * h - np.sqrt(n / (n + 1)) * below
                below, h = h, above
            return np.array(integrals)

        b2 = b * (scale[1] / scale[0]) ** 2
        expected = np.array([
            transform(y1[i], b[i]) @ coefficients @ transform(y2[i], b2[i]) for i in range(b.size)
        ])  # fmt: skip
        k1, k2 = y1 / (2 * np.pi * scale[0]), y2 / (2 * np.pi * scale[1])
        u = k1 * np.sin(pa) + k2 * np.cos(pa)
        v = k1 * np.cos(pa) - k2 * np.sin(pa)
        w = b / (np.pi * scale[0] ** 2)
        response = shapelet_uv_response(u, v, scale, coefficients, pa, w=w)
        np.testing.assert_allclose(response, expected / expected[0], rtol=0, atol=1e-12)

    def test_memory_is_that_of_the_result_and_one_block(self):
        u, v, w = np.random.default_rng(3).uniform(-100, 100, (3, 100_000))
        tracemalloc.start()
        shapelet_uv_response(u, v, 0.005, np.eye(41), w=w)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 100 * u.size  # bytes; the result has 16 per baseline


class TestBlurredDisk:
    @pytest.mark.parametrize(
        ("alpha", "axis_ratio"), [(0.0, 1.0), (1.0, 0.6), (-0.5, 0.7)]
    )
    def test_blurred_limb_darkened_disk_matches_oracle(self, alpha, axis_ratio):
        major, minor, pa, fwhm = 0.04, 0.04 * axis_ratio, 0.5, 0.006
        response = limb_darkened_disk_uv_response(
            U, V, major, minor, pa, alpha, w=W, fwhm=fwhm
        )
        oracle = grid_oracle(
            lambda l_grid, m_grid: limb_darkened_disk_image(l_grid, m_grid, major, minor, pa, alpha, fwhm),
            0.08, 256, U, V, W,
        )  # fmt: skip
        np.testing.assert_allclose(response, oracle, atol=1e-8)
        assert response[0] == 1.0
        # blur at w = 0 is the sharp response times the Gaussian taper (circular disk)
        if axis_ratio == 1.0:
            sigma2 = (fwhm * FWHM_TO_SIGMA) ** 2
            np.testing.assert_allclose(
                limb_darkened_disk_uv_response(
                    U, V, major, minor, pa, alpha, fwhm=fwhm
                ),
                limb_darkened_disk_uv_response(U, V, major, minor, pa, alpha)
                * np.exp(-2 * np.pi**2 * sigma2 * (U**2 + V**2)),
                atol=1e-13,
            )

    @pytest.mark.parametrize("fwhm", [4e-3, 4e-4, 4e-5, 4e-7])
    def test_brightness_at_the_rim(self, fwhm):
        """The integral over ``x`` of a strip of the disk is a difference of error functions."""
        radius, axis_ratio, sigma = 0.02, 0.75, fwhm * FWHM_TO_SIGMA
        r = radius + sigma * np.linspace(-10, 10, 41)
        nodes, weights = np.polynomial.hermite_e.hermegauss(40)
        end = np.sqrt(radius**2 - (sigma * nodes) ** 2)  # of the strip y = sigma nodes
        strips = erf((end - r[:, None]) / (np.sqrt(2) * sigma))
        strips += erf((end + r[:, None]) / (np.sqrt(2) * sigma))
        truth = 0.5 * strips @ weights / np.sqrt(2 * np.pi)
        truth /= np.pi * radius**2 * axis_ratio
        shape = 2 * radius, 2 * radius * axis_ratio, 0.0  # along m
        image = limb_darkened_disk_image(0.0, r, *shape, fwhm=fwhm)
        np.testing.assert_allclose(image, truth, rtol=0, atol=1e-10 * truth.max())
        for alpha in (-1.0, 0.0, 1.0):
            image = limb_darkened_disk_image(0.0, [0.04, 1.0], *shape, alpha, fwhm)
            np.testing.assert_array_equal(image, 0.0)

    def test_a_blur_below_the_rounding_of_the_radius_has_no_effect(self):
        sharp, blurred = (
            limb_darkened_disk_image(0.0, [0.0, 0.007, 0.013], 0.04, 0.03, 0.0, 1.0, f)
            for f in (0.0, 1e-20)
        )
        np.testing.assert_allclose(blurred, sharp, rtol=1e-6)


def disk_points(radius, nu, n_r=300, n_phi=800):
    """Points ``x, y`` and weights of the brightness ``(1 - r^2 / radius^2)^(nu - 1)``; ``nu = 0``: a thin ring."""
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    if nu == 0:
        r, weight = np.array([radius]), np.ones(1)
    else:  # t = sqrt(1 - r^2 / radius^2)
        nodes, weight = np.polynomial.legendre.leggauss(n_r)
        t = (nodes + 1) / 2
        r, weight = radius * np.sqrt(1 - t**2), weight * nu * t ** (2 * nu - 1)
    return np.outer(r, np.cos(phi)), np.outer(r, np.sin(phi)), weight[:, None] / n_phi


def sum_over_points(points, sigma2, k1, k2, w1, w2):
    """Sum of the closed-form responses of the points, each blurred by a Gaussian of variance ``sigma2``."""
    x, y, weight = points
    total = []
    for a1, a2, b1, b2 in zip(k1, k2, w1, w2, strict=True):
        g1, g2 = 1 / (1 + 2j * np.pi * b1 * sigma2), 1 / (1 + 2j * np.pi * b2 * sigma2)
        exponent = 2j * np.pi * (g1 * a1 * x + g2 * a2 * y)
        exponent -= 1j * np.pi * (g1 * b1 * x**2 + g2 * b2 * y**2)
        exponent -= 2 * np.pi**2 * sigma2 * (g1 * a1**2 + g2 * a2**2)
        total.append(np.sqrt(g1) * np.sqrt(g2) * np.sum(weight * np.exp(exponent)))
    return np.array(total)


class TestLargeWAndLongBaselines:
    """Phases of the w term up to 200 rad at the rim, and of the baseline up to 400 rad."""

    radius, inner, inclination, pa = 0.02, 0.015, np.arccos(1 / 3), 0.7
    q = np.cos(inclination)
    # pi radius^2 w and pi radius |k|; the last five are close to the limits between the methods
    rim_phase = np.array(
        [150.0, -40.0, 200.0, -3.0, 0.5, -20.0, 28.0, 3.9, 0.9, 0.5, 0.95]
    )
    kappa = np.array([0.0, 30.0, 150.0, 200.0, 200.0, 3.0, 33.0, 15.5, 8.5, 25.0, 5.0])
    angle = np.array([0.0, 0.3, 1.2, 2.0, 4.0, 5.5, 3.1, 1.5, 4.8, 3.6, 0.8])
    k1 = kappa / (np.pi * radius) * np.cos(angle)
    k2 = kappa / (np.pi * radius) * np.sin(angle)
    w = rim_phase / (np.pi * radius**2)
    u = k1 * np.sin(pa) + k2 / q * np.cos(pa)
    v = k1 * np.cos(pa) - k2 / q * np.sin(pa)
    face_on = k1, k2, w, q**2 * w

    @pytest.mark.parametrize("fwhm", [0.0, 0.0015, 0.006])
    def test_disks_match_the_sum_over_their_points(self, fwhm):
        sigma2 = (fwhm * FWHM_TO_SIGMA) ** 2
        major, minor = 2 * self.radius, 2 * self.radius * self.q
        for limb_darkening in (0.0, 1.0, 300.0):
            points = disk_points(self.radius, limb_darkening / 2 + 1)
            expected = sum_over_points(points, sigma2, *self.face_on)
            for ellipse in (
                dict(major=major, minor=minor, pa=self.pa, fwhm=fwhm),
                # the same ellipse with its axes exchanged
                dict(major=minor, minor=major, pa=self.pa + np.pi / 2, fwhm=self.q * fwhm),
            ):  # fmt: skip
                response = limb_darkened_disk_uv_response(
                    self.u, self.v, **ellipse, limb_darkening=limb_darkening, w=self.w
                )
                np.testing.assert_allclose(response, expected, rtol=0, atol=1e-11)

        response = annulus_uv_response(
            self.u, self.v, self.radius, self.inner, self.inclination, self.pa, fwhm, self.w
        )  # fmt: skip
        expected = self.radius**2 * sum_over_points(
            disk_points(self.radius, 1), sigma2, *self.face_on
        ) - self.inner**2 * sum_over_points(
            disk_points(self.inner, 1), sigma2, *self.face_on
        )
        expected /= self.radius**2 - self.inner**2
        np.testing.assert_allclose(response, expected, rtol=0, atol=1e-11)

        # the crescent is face-on, and its hole is displaced away from the position angle
        offset, floor = 0.004, 0.2
        response = crescent_uv_response(
            self.k1, self.k2, self.radius, self.inner, offset, self.pa, floor, fwhm, self.w
        )  # fmt: skip
        x, y, weight = disk_points(self.inner, 1)
        hole = x - offset * np.sin(self.pa), y - offset * np.cos(self.pa), weight
        sky = self.k1, self.k2, self.w, self.w
        expected = self.radius**2 * sum_over_points(
            disk_points(self.radius, 1), sigma2, *sky
        ) - (1 - floor) * self.inner**2 * sum_over_points(hole, sigma2, *sky)
        expected /= self.radius**2 - (1 - floor) * self.inner**2
        np.testing.assert_allclose(response, expected, rtol=0, atol=1e-11)

    @pytest.mark.parametrize("fwhm", [0.0, 0.0015, 0.006])
    def test_rings_match_the_sum_over_their_points(self, fwhm):
        sigma2 = (fwhm * FWHM_TO_SIGMA) ** 2
        x, y, weight = disk_points(self.radius, 0)
        response = gaussian_ring_uv_response(
            self.u, self.v, self.radius, fwhm, self.inclination, self.pa, self.w
        )
        expected = sum_over_points((x, y, weight), sigma2, *self.face_on)
        np.testing.assert_allclose(response, expected, rtol=0, atol=1e-11)

        beta = [0.2 * np.exp(1j), 0.1]
        response = m_ring_uv_response(
            self.u, self.v, self.radius, beta, fwhm, self.inclination, self.pa, self.w
        )
        mode = np.exp(1j * (self.pa + np.arctan2(y, x)))
        weight = weight * (1 + 2 * np.real(beta[0] * mode + beta[1] * mode**2))
        expected = sum_over_points((x, y, weight), sigma2, *self.face_on)
        np.testing.assert_allclose(response, expected, rtol=0, atol=1e-11)

    def test_smooth_profiles_match_polar_oracle(self):
        """``pi |w| r^2`` is 2 to 10 at the scale radius, with ``|k| r`` of 0.4 to 3."""
        scale, q = 0.006, self.q
        k = np.array([2.0, 3.0, 0.4]) / scale
        w = np.array([2.0, -1.0, 10.0]) / (np.pi * scale**2)
        k1, k2 = k * np.cos(self.angle[1:4]), k * np.sin(self.angle[1:4])
        u = k1 * np.sin(self.pa) + k2 / q * np.cos(self.pa)
        v = k1 * np.cos(self.pa) - k2 / q * np.sin(self.pa)
        np.testing.assert_allclose(
            exponential_disk_uv_response(
                u[:2], v[:2], scale, self.inclination, self.pa, w=w[:2]
            ),
            polar_oracle(
                lambda r: np.exp(-r / scale) / (2 * np.pi * scale**2),
                24 * scale, k1[:2], k2[:2], w[:2], q**2 * w[:2], n_r=1600, n_phi=1400,
            ),
            rtol=0, atol=1e-9,
        )  # fmt: skip
        index = 1.2
        norm = 1 / (np.pi * (2 * scale**2) ** 0.4 * gamma(0.4))
        np.testing.assert_allclose(
            tapered_power_law_uv_response(
                u, v, scale, index, self.inclination, self.pa, w=w
            ),
            polar_oracle(
                lambda r: norm * r**-index * np.exp(-0.5 * r**2 / scale**2),
                7 * scale, k1, k2, w, q**2 * w, n_r=600, n_phi=800, power=2.5,
            ),
            rtol=0, atol=1e-10,
        )  # fmt: skip

    def test_power_law_matches_its_face_on_closed_form(self):
        """``(1 + i c)^-a 1F1(a; 1; -x / (1 + i c))``, and its asymptotic series for a large ``x``."""
        scale, index = 0.006, 1.9
        a = 1 - index / 2
        k = np.array([300.0, 0.0, 0.0]) / scale
        c = np.array([0.02, 1e6, 0.7])  # 2 pi w scale^2
        x = 2 * np.pi**2 * scale**2 * k[0] ** 2
        expected = (1 + 1j * c) ** -a
        expected[0] = x**-a / gamma(1 - a) * (1 + a**2 * (1 + 1j * c[0]) / x)
        w = c / (2 * np.pi * scale**2)
        response = tapered_power_law_uv_response(k, 0.0, scale, index, w=w)
        np.testing.assert_allclose(response, expected, rtol=0, atol=1e-11)

    def test_modes_average_to_zero_without_a_baseline(self):
        w = np.array([0.0, 0.5, 2.0]) / (np.pi * self.radius**2)
        response = m_ring_uv_response(0.0, 0.0, self.radius, np.full(12, 0.04), w=w)
        expected = np.exp([0, -0.5j, -2j])
        np.testing.assert_allclose(response, expected, rtol=0, atol=1e-14)

    def test_thinnest_annulus_and_crescent_match_a_ring(self):
        """The difference of two disks multiplies their errors by 5e4 at the smallest width."""
        rng = np.random.default_rng(5)
        k1, k2 = rng.uniform(0.004, 0.06, (2, 200)) / (np.pi * self.radius)
        w = rng.uniform(-1.2, 1.2, 200) / (np.pi * self.radius**2)
        inner, fwhm = self.radius * (1 - 1.01e-5), 1e-4 * self.radius
        ring = disk_points(np.sqrt((self.radius**2 + inner**2) / 2), 0)
        expected = sum_over_points(ring, (fwhm * FWHM_TO_SIGMA) ** 2, k1, k2, w, w)
        for response in (
            annulus_uv_response(k1, k2, self.radius, inner, fwhm=fwhm, w=w),
            crescent_uv_response(k1, k2, self.radius, inner, 0.0, fwhm=fwhm, w=w),
        ):
            np.testing.assert_allclose(response, expected, rtol=0, atol=5e-10)

    def test_strong_blur_removes_a_baseline_along_the_minor_axis(self):
        """Nearly edge-on, the w term weakens the blur along the major axis only."""
        inclination, fwhm = np.deg2rad(89.9), 1000 * self.radius
        q = np.cos(inclination)
        u, w = 2000 / (np.pi * self.radius * q), 1 / (np.pi * self.radius**2)
        shape = dict(fwhm=fwhm, pa=0.0, w=w)
        for response in (
            limb_darkened_disk_uv_response(u, 0.0, 2 * self.radius, 2 * self.radius * q, **shape),
            gaussian_ring_uv_response(u, 0.0, self.radius, inclination=inclination, **shape),
            m_ring_uv_response(u, 0.0, self.radius, [0.2], inclination=inclination, **shape),
        ):  # fmt: skip
            assert response == 0.0

    def test_ring_and_m_ring_agree_for_large_phases(self):
        """The two methods are independent for a large ``w``: a contour integral and a sum over the azimuth."""
        rng = np.random.default_rng(11)
        u, v = rng.uniform(-1000, 1000, (2, 300)) / (np.pi * self.radius)
        w = 1000 * rng.uniform(-1, 1, 300) ** 3 / (np.pi * self.radius**2)
        cases = [
            (u, v, w, fwhm, self.inclination, self.pa) for fwhm in (0.0, 1e-4, 0.1)
        ]
        # nearly edge-on, and the shortest baselines of the method for long baselines
        inclination, angle = np.deg2rad(85), np.array([0.3, 0.4, 0.5])
        k = (1.5e5 + 21) / (np.pi * self.radius)
        u, v = k * np.sin(angle) / np.cos(inclination), k * np.cos(angle)
        cases.append((u, v, 1e5 / (np.pi * self.radius**2), 0.0, inclination, 0.0))
        for u, v, w, fwhm, inclination, pa in cases:
            ring = gaussian_ring_uv_response(
                u, v, self.radius, fwhm, inclination, pa, w=w
            )
            m_ring = m_ring_uv_response(
                u, v, self.radius, [], fwhm, inclination, pa, w=w
            )
            np.testing.assert_allclose(ring, m_ring, rtol=0, atol=1e-10)
            assert np.abs(ring).max() <= 1.0

    def test_a_response_that_cannot_be_calculated_is_refused(self):
        with pytest.raises(ValueError, match="nodes"):
            limb_darkened_disk_uv_response(0.0, 0.0, 0.4, 0.4, 0.0, w=1e7)
        ring = dict(kind="gaussian_ring", radius=0.2, fwhm=0.0, inclination=0.5)
        ring = normalize_sky_component(
            dict(ring, name="gap 2", flux=1.0, ra_dec=[0, 0])
        )
        with pytest.raises(ValueError, match="gaussian_ring.*gap 2.*nodes.*blur"):
            component_uv_response(ring, 0.0, 0.0, w=1e7)
        with pytest.raises(ValueError, match="points"):
            m_ring_uv_response(1e8, 0.0, 0.2, [0.1], inclination=0.5, w=1e7)
        with pytest.raises(ValueError, match="inner_radius"):
            annulus_uv_response(U, V, 0.02, 0.02 * (1 - 1e-6), w=W)
        with pytest.raises(ValueError, match="inner_radius"):
            crescent_uv_response(U, V, 0.02, 0.02 * (1 - 1e-6), 0.0, w=W)


INCLINED = dict(inclination=0.5, pa=0.3)
COMPONENTS = (
    (limb_darkened_disk_uv_response, dict(major=0.02, minor=0.01, pa=0.3, limb_darkening=1.0, fwhm=0.001)),
    (gaussian_ring_uv_response, dict(radius=0.01, fwhm=0.001, **INCLINED)),
    (m_ring_uv_response, dict(radius=0.01, beta=0.1, fwhm=0.001, **INCLINED)),
    (crescent_uv_response, dict(radius=0.02, inner_radius=0.01, offset=0.002, pa=0.3, floor=0.1, fwhm=0.001)),
    (annulus_uv_response, dict(radius=0.02, inner_radius=0.01, fwhm=0.001, **INCLINED)),
    (exponential_disk_uv_response, dict(scale_radius=0.01, **INCLINED)),
    (tapered_power_law_uv_response, dict(cutoff_radius=0.01, index=1.2, **INCLINED)),
    (shapelet_uv_response, dict(scale=0.01, coefficients=[[1.0, 0.2], [0.3, 0.1]], pa=0.3)),
)  # fmt: skip


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_shape_that_is_not_finite_is_refused(bad):
    for response, shape in COMPONENTS:
        for name in shape:
            with pytest.raises(ValueError, match=f"{name.split('_')[0]}.*{bad}"):
                response(U, V, **{**shape, name: bad}, w=W)


@pytest.mark.parametrize("w", [(0.0, 0.0), (3000.0, -500.0)])
def test_responses_have_the_broadcast_shape_for_every_block_size(w, monkeypatch):
    """A baseline that is not finite gives NaN, and only for itself."""
    u = np.where(np.arange(8) == 3, np.nan, U)
    for response, shape in COMPONENTS:
        expected = np.stack([response(U, V, **shape, w=value) for value in w])
        expected[:, 3] = np.nan
        with monkeypatch.context() as small_blocks:
            small_blocks.setattr(component_series, "BLOCK_SIZE", 5)
            result = response(u, V, **shape, w=np.reshape(w, (2, 1)))
        assert result.shape == (2, 8)
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-13)


class TestSimulatorWiring:
    @pytest.mark.parametrize(
        "implementation", ["numpy"] + (["cpp"] if cpp_kernel_available() else [])
    )
    def test_offset_m_ring_matches_dense_point_source_grid(self, implementation):
        phase_center = np.array([[5.2337, 0.7109]])
        source = phase_center + np.array([[0.05, 0.02]])
        radius, fwhm, inclination, pa = 0.008, 0.004, 0.6, 0.4
        beta = [0.3 * np.exp(1j * 1.2)]
        uvw_wavelengths = np.array(
            [
                [
                    [30.0, 10.0, 3000.0],
                    [-60.0, 40.0, -2000.0],
                    [80.0, -30.0, 1000.0],
                    [0.0, 0.0, 0.0],
                ]
            ]
        )
        frequency = np.array([1.0e9])
        uvw = uvw_wavelengths * 299792458.0 / frequency[0]
        kwargs = dict(
            antenna1=np.array([0, 0, 0, 1]),
            antenna2=np.array([1, 2, 3, 2]),
            frequency=frequency,
            polarization=["RR"],
            phase_center_ra_dec=phase_center,
            pointing_ra_dec=None,
            beam_model_map=np.zeros(4, dtype=int),
            packed_beam_models=[
                {"kind": "analytic", "func": "none", "dish_diameter": 25.0, "blockage_diameter": 0.0, "max_rad_1GHz": 1.0}
            ],
            zenith_direction=np.broadcast_to([0.0, 0.0, 1.0], (1, 4, 3)),
            mueller_selection=np.array([0, 5, 10, 15]),
            implementation=implementation,
        )  # fmt: skip
        ring = calculate_visibilities(
            uvw,
            point_source_flux=None,
            point_source_ra_dec=None,
            sky_components=[
                {"kind": "m_ring", "flux": 1.0, "ra_dec": source[0], "radius": radius, "beta": beta,
                 "fwhm": fwhm, "inclination": inclination, "pa": pa}
            ],
            **kwargs,
        )  # fmt: skip
        n = 81
        axis = np.linspace(-radius - 4 * fwhm, radius + 4 * fwhm, n)
        l_grid, m_grid = np.meshgrid(axis, axis, indexing="ij")
        cell = axis[1] - axis[0]
        weights = (
            m_ring_image(l_grid, m_grid, radius, beta, fwhm, inclination, pa) * cell**2
        )
        weights /= weights.sum()
        positions = inverse_sin_project(
            source[0], np.stack([l_grid.ravel(), m_grid.ravel()], axis=-1)
        )
        point_flux = np.zeros((n * n, 1, 1, 4))
        point_flux[:, 0, 0, 0] = point_flux[:, 0, 0, 3] = weights.ravel()
        grid = calculate_visibilities(
            uvw,
            point_source_flux=point_flux,
            point_source_ra_dec=positions[None],
            **kwargs,
        )
        np.testing.assert_allclose(ring, grid, atol=3e-4)
        assert np.abs(ring[0, :3, 0, 0]).min() < 0.9  # resolved
