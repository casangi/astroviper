"""The response of a residual image to a change of the sky model: against sums over the
pixels."""

import numpy as np
import pytest

from astroviper.processing_functions.imaging.model_update import (
    subtract_response as module,
)
from astroviper.processing_functions.imaging.model_update.subtract_response import (
    cut_psf,
    subtract_response,
)

IMAGE = (17, 20)
PSF = (9, 12)
# The pixel of the image with the first component: a part of them lies beside the image.
FIRST = np.array([-2, 15])


def _response(components, psf):
    """The image of the components, one pixel after the other."""
    image = np.zeros(IMAGE)
    for component in np.argwhere(components):
        peak = FIRST + component
        for pixel in np.ndindex(IMAGE):
            of_psf = pixel - peak + np.array(PSF) // 2
            if np.all(of_psf >= 0) and np.all(of_psf < PSF):
                image[pixel] += components[tuple(component)] * psf[tuple(of_psf)]
    return image


def _planes(dtype=np.float64):
    """A residual, components and PSFs: many components, two, none and many again."""
    rng = np.random.default_rng(2)
    components = rng.normal(size=(4, 6, 7)).astype(dtype)
    components[1:3] = 0
    components[1, [0, 5], [1, 6]] = 2, -1
    psfs = rng.normal(size=(4, *PSF)).astype(dtype)
    return rng.normal(size=(4, *IMAGE)).astype(dtype), components, psfs


@pytest.mark.parametrize("dtype, atol", [(np.float64, 1e-12), (np.float32, 2e-5)])
@pytest.mark.parametrize("largest_n_direct", [0, 4, 100])
@pytest.mark.parametrize("n_psf", [1, 4])
def test_every_plane_gets_its_response(
    n_psf, largest_n_direct, dtype, atol, monkeypatch
):
    monkeypatch.setattr(module, "_LARGEST_N_DIRECT", largest_n_direct)
    residual, components, psfs = _planes(dtype)
    psfs = psfs[:n_psf]
    expected = [
        plane - _response(of_plane, psfs[number % n_psf])
        for number, (plane, of_plane) in enumerate(
            zip(residual, components, strict=True)
        )
    ]
    subtract_response(residual, components, FIRST, psfs, processing_function_threads=2)
    np.testing.assert_allclose(residual, expected, rtol=0, atol=atol)


@pytest.mark.parametrize("n_psf, n_transforms", [(1, 1 + 2), (4, 2 + 2)])
def test_one_psf_is_transformed_once_for_all_planes(n_psf, n_transforms, monkeypatch):
    """Two planes have so many components that their response comes from FFTs."""
    rfft2, calls = module.fft.rfft2, []
    monkeypatch.setattr(
        module.fft, "rfft2", lambda *args, **kw: calls.append(1) or rfft2(*args, **kw)
    )
    residual, components, psfs = _planes()
    subtract_response(residual, components, FIRST, psfs[:n_psf])
    assert len(calls) == n_transforms


@pytest.mark.parametrize("first", [(-40, 3), (3, 60)])
@pytest.mark.parametrize("largest_n_direct", [0, 100])
def test_components_far_beside_the_image_change_nothing(
    largest_n_direct, first, monkeypatch
):
    monkeypatch.setattr(module, "_LARGEST_N_DIRECT", largest_n_direct)
    residual, components, psfs = _planes()
    before = residual.copy()
    subtract_response(residual, components, np.array(first), psfs)
    np.testing.assert_array_equal(residual, before)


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
