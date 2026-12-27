"""The image and the packed form of azimuthally symmetric antenna beams."""

import tracemalloc

import numpy as np
import pytest

from astroviper.processing_functions.antenna_beams import symmetric_beams
from astroviper.processing_functions.antenna_beams.airy_disk import (
    airy_disk_response,
    airy_disk_response_from_table,
)
from astroviper.processing_functions.antenna_beams.beam_models import (
    airy_disk_model,
    read_beam_polynomial_coefficients,
)
from astroviper.processing_functions.antenna_beams.symmetric_beams import (
    pack_symmetric_beam_model,
    symmetric_beam_image,
    symmetric_beam_response,
)
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

FREQUENCY = np.array([1.0e11, 1.1e11, 2.3e11])


def _axes(n_l=33, n_m=24, cell=2e-5):
    return -(np.arange(n_l) - n_l // 2) * cell, (np.arange(n_m) - n_m // 2) * cell


@pytest.mark.parametrize("ipower", [1, 2])
@pytest.mark.parametrize("blockage_diameter", [0.0, 0.75])
def test_table_interpolates_the_exact_airy_disk(ipower, blockage_diameter):
    l, m = _axes(129, 97, 3e-5)  # noqa: E741
    radius = np.hypot(l[:, None], m)
    arguments = (2.3e11, 10.7, blockage_diameter, ipower)
    np.testing.assert_allclose(
        airy_disk_response_from_table(radius, *arguments),
        airy_disk_response(l[:, None], m, *arguments),
        rtol=0,
        atol=1e-9,
    )


def test_table_of_one_pixel_is_the_peak():
    np.testing.assert_array_equal(
        airy_disk_response_from_table(np.zeros((1, 1)), 1e11, 10.7, 0.75, 2), 1.0
    )


@pytest.mark.parametrize("ipower", [1, 2])
@pytest.mark.parametrize("func, atol", [("airy", 1e-9), ("casa_airy", 0), ("none", 0)])
def test_image_is_the_response_of_every_channel(func, atol, ipower):
    model = airy_disk_model("alma", func=func)
    model["max_rad_1GHz"] = 0.03
    l, m = _axes()  # noqa: E741
    image = symmetric_beam_image(model, l, m, FREQUENCY, ipower)
    expected = symmetric_beam_response(
        pack_symmetric_beam_model(model),
        l[None, :, None],
        m[None, None, :],
        FREQUENCY[:, None, None],
        ipower,
    )
    np.testing.assert_allclose(image, expected, rtol=0, atol=atol)
    outside = np.hypot(l[:, None], m) >= 0.03 / (FREQUENCY[:, None, None] / 1e9)
    assert outside.any() and np.all(image[outside] == 0)


def test_image_of_a_beam_polynomial_and_its_dtype():
    model = read_beam_polynomial_coefficients("EVLA_")
    frequency = np.array([33e9, 45e9])
    l, m = _axes()  # noqa: E741
    image = symmetric_beam_image(model, l, m, frequency, 2, np.float32)
    assert image.dtype == np.float32 and image.shape == (2, 33, 24)
    packed = pack_symmetric_beam_model(model, frequency)
    np.testing.assert_array_equal(packed["frequency"], frequency)
    for plane, channel_frequency in zip(image, frequency, strict=True):
        np.testing.assert_array_equal(
            plane,
            symmetric_beam_response(packed, l[:, None], m, channel_frequency, 2).astype(
                np.float32
            ),
        )


@pytest.mark.parametrize("func", ["airy", "casa_airy"])
def test_an_image_is_made_in_parts_of_its_rows(func, monkeypatch):
    """With the bits of the whole image, and without arrays in float64 of its size."""
    model = airy_disk_model("alma", func=func)
    l, m = _axes(613, 587, 3e-7)  # noqa: E741
    images = []
    for n_pixels in (10**7, 2**12):
        monkeypatch.setattr(symmetric_beams, "_PIXELS_AT_ONCE", n_pixels)
        tracemalloc.start()
        images.append(symmetric_beam_image(model, l, m, FREQUENCY[:1], 2, np.float32))
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    np.testing.assert_array_equal(*images)
    assert 0.1 < images[0].min() < 0.9 < images[0].max() == 1.0
    assert peak < 1.5 * images[0].nbytes


def test_an_aperture_model_is_refused():
    model = as_dataset(aperture_model(0), ["RR", "RL", "LR", "LL"])
    with pytest.raises(ValueError, match="not azimuthally symmetric"):
        symmetric_beam_image(model, *_axes(), FREQUENCY)
