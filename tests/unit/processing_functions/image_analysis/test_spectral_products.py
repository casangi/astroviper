"""Spectral analysis is explicit and uses the public flat-sky coefficient basis."""

import numpy as np
import pytest

from astroviper.processing_functions.image_analysis import spectral_products
from astroviper.processing_functions.imaging.imaging_conclude.finalize_image import (
    finalize_image_products,
    public_continuum_layout,
    restore_finalized_image,
)
from tests.unit.processing_functions.imaging.test_public_image_conventions import (
    PREPARE_SKY,
    image_case,
)
from tests.utils.continuum_images import expected_spectral_mask


def restored_image(output="primary_beam_corrected", *, mode="mfs", terms=2):
    image, _, _ = image_case(mode, n_taylor_terms=terms)
    image = finalize_image_products(
        image, prepare_sky=PREPARE_SKY[mode], deconvolver="mtmfs"
    )
    return public_continuum_layout(
        restore_finalized_image(image, restoration_output=output)[0]
    )


@pytest.mark.parametrize("output", ["primary_beam_corrected", "both"])
def test_spectral_products_are_explicit_and_use_reported_flat_sky_residual(output):
    image = restored_image(output)
    assert "ALPHA" not in image
    result = spectral_products(image)
    zero = image.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.isel(frequency_polynomial=0)
    one = image.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.isel(frequency_polynomial=1)
    rzero = image.SKY_RESIDUAL.isel(frequency_polynomial=0)
    rone = image.SKY_RESIDUAL.isel(frequency_polynomial=1)
    valid = expected_spectral_mask(
        zero, rzero, image.PRIMARY_BEAM.isel(frequency_polynomial=0)
    )
    assert valid.any() and not valid.all()
    expected = (one / zero).where(valid)
    np.testing.assert_allclose(result.ALPHA.isel(frequency=0), expected)
    np.testing.assert_allclose(
        result.ALPHA_ERROR.isel(frequency=0),
        np.sqrt(rone**2 + (expected * rzero) ** 2) / abs(zero),
    )
    assert result.ALPHA.dims == ("time", "frequency", "polarization", "l", "m")
    assert result.frequency.values.tolist() == [1e9]
    assert result.ALPHA.attrs["type"] == "alpha"
    assert result.ALPHA_ERROR.attrs["type"] == "alpha_error"
    assert result.attrs["data_groups"] == image.attrs["data_groups"]
    assert "BETA" not in result
    assert "ALPHA" not in image


def test_only_requested_diagnostic_is_added():
    result = spectral_products(restored_image(), products=("ALPHA_ERROR",))
    assert "ALPHA_ERROR" in result
    assert "ALPHA" not in result


def test_spectral_analysis_refuses_apparent_sky_and_insufficient_terms():
    image = restored_image()
    with pytest.raises(ValueError, match="3 coefficients"):
        spectral_products(image, products=("BETA",))
    image.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.attrs["sky_convention"] = "flat_noise"
    with pytest.raises(ValueError, match="flat-sky"):
        spectral_products(image)


@pytest.mark.parametrize("mode", ["mfs", "mvc"])
def test_flat_noise_detection_at_the_beam_edge(mode):
    image = restored_image(mode=mode, terms=3)
    beam = image.PRIMARY_BEAM.values[:, 0]
    beam[:] = 1
    beam[..., :4, :] = 0.25
    # Independent noise realizations with known RMS in each Stokes plane.
    rng = np.random.default_rng(572)
    scale = np.array([1.0, 4.0])[:, None, None]
    # Equal counts of magnitudes 1 and 7 have RMS 5 and mean magnitude 4.
    magnitudes = np.ones(beam.shape[-1])
    magnitudes[1::2] = 7
    rms = 5 * scale
    residual = rng.choice([-1.0, 1.0], size=beam.shape) * magnitudes * scale / beam
    image.SKY_RESIDUAL.values[:, 0] = residual
    image.SKY_RESIDUAL.values[..., -1, -2:] = np.nan
    restored = image.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.values
    restored[:, 0] = residual
    # An edge pixel and a central pixel of equal flat-sky brightness,
    # a detection exactly at the cutoff, and a negative edge detection.
    restored[:, 0, :, 0, 0] = 30
    restored[:, 0, :, 8, 8] = 30
    restored[:, 0, :, 1, 0] = 5 * rms[:, 0, 0] / 0.25
    restored[:, 0, :, 2, 0] = -6 * rms[:, 0, 0] / 0.25
    restored[:, 1] = -0.75 * restored[:, 0]
    restored[:, 2] = 0.2 * restored[:, 0]

    result = spectral_products(
        image.chunk({"l": 4}), products=("ALPHA", "ALPHA_ERROR", "BETA")
    ).compute()
    expected = np.zeros_like(beam, dtype=bool)
    expected[0, 0, 8, 8] = True
    expected[..., 2, 0] = True
    for name in ("ALPHA", "ALPHA_ERROR", "BETA"):
        np.testing.assert_array_equal(np.isfinite(result[name].values[:, 0]), expected)
    np.testing.assert_allclose(result.ALPHA.values[:, 0][expected], -0.75)
