"""The response of a residual image to a change of the sky model: against sums over the
components."""

import numpy as np
import pytest

from astroviper.processing_functions import fft
from astroviper.processing_functions.imaging.model_update import (
    subtract_response as module,
)
from astroviper.processing_functions.imaging.model_update.subtract_response import (
    cut_psf,
    subtract_response,
    subtract_response_of_terms,
)

IMAGE = (17, 20)
PSF = (9, 12)
# The pixel of the image with the first component: a part of them lies beside the image.
FIRST = np.array([-2, 15])


def _response(components, psf, first):
    """The image of the components, one after the other."""
    beside = 40
    image = np.zeros(np.array(IMAGE) + 2 * beside)
    (n_l, n_m), peak = psf.shape, np.array(psf.shape) // 2
    for component in np.argwhere(components):
        l, m = first + component - peak + beside
        image[l : l + n_l, m : m + n_m] += components[tuple(component)] * psf
    return image[beside:-beside, beside:-beside]


def _planes(dtype=np.float64):
    """A residual, components and PSFs: many components, two, none and many again."""
    rng = np.random.default_rng(2)
    components = rng.normal(size=(4, 6, 7)).astype(dtype)
    components[1:3] = 0
    components[1, [0, 5], [1, 6]] = 2, -1
    psfs = rng.normal(size=(4, *PSF)).astype(dtype)
    return rng.normal(size=(4, *IMAGE)).astype(dtype), components, psfs


@pytest.mark.parametrize("dtype, atol", [(np.float64, 1e-12), (np.float32, 2e-5)])
@pytest.mark.parametrize("n_direct_per_pixel", [0, 0.5, 100])
@pytest.mark.parametrize("n_psf", [1, 4])
def test_every_plane_gets_its_response(
    n_psf, n_direct_per_pixel, dtype, atol, monkeypatch
):
    """At each corner of the image. With 0 it comes from FFTs, and with 100 the PSFs are
    subtracted one after the other, here in three rows of the image at a time."""
    monkeypatch.setattr(module, "_N_DIRECT_PER_PIXEL", n_direct_per_pixel)
    monkeypatch.setattr(module, "_BLOCK_PIXELS", 3 * PSF[1])
    residual, components, psfs = _planes(dtype)
    psfs = psfs[:n_psf]
    for first in np.array([(-2, -3), (-2, 15), (14, -3), (14, 15)]):
        expected = [
            plane - _response(of_plane, psfs[number % n_psf], first)
            for number, (plane, of_plane) in enumerate(
                zip(residual, components, strict=True)
            )
        ]
        subtract_response(
            residual, components, first, psfs, processing_function_threads=2
        )
        np.testing.assert_allclose(residual, expected, rtol=0, atol=atol)


@pytest.mark.parametrize("n_psf, n_transforms", [(1, 1 + 2), (4, 2 + 2)])
def test_one_psf_is_transformed_once_for_all_planes(n_psf, n_transforms, monkeypatch):
    """Two planes have so many components that their response comes from FFTs."""
    monkeypatch.setattr(module, "_N_DIRECT_PER_PIXEL", 0.5)
    rfft2, calls = fft.rfft2, []
    monkeypatch.setattr(
        fft, "rfft2", lambda *args, **kw: calls.append(1) or rfft2(*args, **kw)
    )
    residual, components, psfs = _planes()
    # The graphics card has other FFTs, so this names the reference: a session of the tests
    # can have another implementation by default.
    subtract_response(residual, components, FIRST, psfs[:n_psf], kernels="fft=ref")
    assert len(calls) == n_transforms


@pytest.mark.parametrize("first", [(-40, 3), (3, 60)])
@pytest.mark.parametrize("n_direct_per_pixel", [0, 100])
def test_components_far_beside_the_image_change_nothing(
    n_direct_per_pixel, first, monkeypatch
):
    monkeypatch.setattr(module, "_N_DIRECT_PER_PIXEL", n_direct_per_pixel)
    residual, components, psfs = _planes()
    before = residual.copy()
    subtract_response(residual, components, np.array(first), psfs)
    np.testing.assert_array_equal(residual, before)


@pytest.mark.parametrize("n_direct_per_pixel", [0, 100])
@pytest.mark.parametrize(
    "shape, places",
    [
        (PSF, [(0, 7, 16), (5, 19, 2)]),
        # Twice the image, of which only a part reaches it.
        ((34, 40), [(0, 2, 1), (19, 17, 16)]),
        ((34, 40), [(16, 13, 14), (0, 1, 4)]),
        ((9, 40), [(16, 13, 14), (8, 9, 10)]),
    ],
)
def test_the_response_of_taylor_terms(shape, places, n_direct_per_pixel, monkeypatch):
    """At the offset ``d`` from a component ``c`` it is ``L^-1 [Q_(t + q)(d)] L^-T c``. No FFT
    needs more pixels than those of the image and twice those of the box of the components."""
    monkeypatch.setattr(module, "_N_DIRECT_PER_PIXEL", n_direct_per_pixel)
    rfft2, sizes = fft.rfft2, []
    monkeypatch.setattr(
        fft, "rfft2", lambda *args, **kw: sizes.append(kw["s"]) or rfft2(*args, **kw)
    )
    rng = np.random.default_rng(3)
    functions, factor = rng.normal(size=(5, *shape)), np.tril(rng.uniform(1, 2, (3, 3)))
    places, components = np.array(places), rng.normal(size=(3, 3))
    residual = rng.normal(size=(3, *IMAGE))
    expected = residual.copy()
    for place, component in zip(places.T, components, strict=True):
        moments = np.linalg.solve(factor.T, component)
        for t, q in np.ndindex(3, 3):
            image = _response(np.ones((1, 1)), functions[t + q], place)
            expected -= np.linalg.inv(factor)[:, t, None, None] * image * moments[q]
    subtract_response_of_terms(
        residual, places, components, functions, factor, kernels="fft=ref"
    )
    np.testing.assert_allclose(residual, expected, rtol=0, atol=1e-12)
    assert bool(sizes) == (n_direct_per_pixel == 0)
    n_most = np.array(IMAGE) + 2 * np.ptp(places, axis=1) + 2
    assert np.all(np.reshape(sizes, (-1, 2)) <= n_most)


def test_a_psf_with_another_number_of_pixels():
    """Its peak stays at the pixel ``n // 2``, and it is 0 beyond its end."""
    l, m = np.mgrid[:9, :12]
    psf = np.float32(1000 - 10 * np.abs(l - 4) - np.abs(m - 6))
    for shape in ((9, 12), (6, 15), (15, 7), (12, 16)):
        cut = cut_psf(psf, shape)
        l, m = (np.abs(np.arange(n) - n // 2) for n in shape)
        # Before the peak there are n // 2 pixels, behind it one less for an even n.
        inside = np.ones(shape, bool)
        for axis, n in enumerate(psf.shape):
            offset = np.arange(shape[axis]) - shape[axis] // 2
            in_psf = (offset >= -(n // 2)) & (offset < n - n // 2)
            inside &= in_psf[:, None] if axis == 0 else in_psf
        expected = np.where(inside, 1000 - 10 * l[:, None] - m, 0)
        np.testing.assert_array_equal(cut, expected)
        assert cut.dtype == psf.dtype


@pytest.mark.parametrize("dtype, tolerance", [(np.float32, 1e-6), (np.float64, 1e-13)])
@pytest.mark.parametrize(
    "direct, shape, calls",
    [
        (True, PSF, 0),
        (False, PSF, 0),
        (False, (40, 62), 3),
        (False, (46, 66), 2),
        (False, (64, 80), 1),
    ],
)
def test_moments_of_three_terms_at_the_edges(
    monkeypatch, dtype, tolerance, direct, shape, calls
):
    """Sum contributions from the sky moments at each pixel with zero outside the PSFs."""
    rng = np.random.default_rng(654)
    psfs = rng.normal(size=(5, *shape)).astype(dtype)
    factor = np.tril(rng.uniform(1, 2, size=(3, 3)))
    inverse = np.linalg.inv(factor)
    places = np.array([[0, 1, 1, 16, 16], [2, 0, 1, 15, 19]])
    components = rng.normal(size=(places.shape[1], 3))
    moments = np.linalg.solve(factor.T, components.T)
    residual = rng.normal(size=(3, *IMAGE)).astype(dtype)
    original = residual.astype(float)
    expected = np.zeros_like(original)
    for index, (row, column) in enumerate(places.T):
        for l, m in np.ndindex(IMAGE):
            x, y = l - row + shape[0] // 2, m - column + shape[1] // 2
            if 0 <= x < shape[0] and 0 <= y < shape[1]:
                matrix = psfs[np.add.outer(np.arange(3), np.arange(3)), x, y]
                expected[:, l, m] += inverse @ matrix @ moments[:, index]
    monkeypatch.setattr(module, "_N_DIRECT_PER_PIXEL", 10 if direct else 0)
    from astroviper.processing_functions.imaging.normalization import fourier_transform

    original_subtract = fourier_transform.subtract_weighted_convolutions
    seen = []

    def subtract(*args):
        seen.append(args[2].shape)
        original_subtract(*args)

    monkeypatch.setattr(fourier_transform, "subtract_weighted_convolutions", subtract)
    # Force partial row blocks even in this small example.
    monkeypatch.setattr(module, "_BLOCK_PIXELS", 3 * IMAGE[1])
    subtract_response_of_terms(residual, places, components, psfs, factor, 2)
    np.testing.assert_allclose(
        original - residual, expected, rtol=0, atol=tolerance * np.abs(expected).max()
    )
    assert len(seen) == calls
