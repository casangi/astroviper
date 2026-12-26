"""Unit tests for the primary beam correction of the restored sky: the model
divided by the primary beam and convolved with the clean beam, plus the residual
divided by the primary beam. It is made from the model and the residual, or from the
restored image of a run that did not keep the residual."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.imaging_conclude.primary_beam_correction import (
    correct_restored_image,
    correct_sky_by_primary_beam,
)
from astroviper.processing_functions.imaging.imaging_conclude.restore import (
    restore_image,
)

ARCSEC = np.pi / (180 * 3600)


def _make_restored_image(sky_value=1.0, dtype=np.float64):
    """Minimal image dataset with a restored data group (sky + primary beam)."""
    from xradio.image import make_empty_sky_image

    img_xds = make_empty_sky_image(
        phase_center=np.array([0.0, 0.5]),
        image_size=[32, 32],
        cell_size=np.array([-8.0, 8.0]) * ARCSEC,
        frequency_coords=np.array([1.0e11]),
        pol_coords=["I"],
        time_coords=[0],
        do_sky_coords=False,
    )
    img_xds.attrs["type"] = "image_dataset"
    shape = (1, 1, 1, 32, 32)
    # A radially declining fake power beam crossing the 0.2 cutoff.
    radius = np.hypot(*np.meshgrid(np.arange(32) - 16, np.arange(32) - 16))
    primary_beam = np.clip(1.0 - radius / 18.0, 0.0, None)[None, None, None]
    img_xds["SKY_RESTORED"] = xr.DataArray(
        np.full(shape, sky_value, dtype=dtype),
        dims=("time", "frequency", "polarization", "l", "m"),
    )
    img_xds["PRIMARY_BEAM"] = xr.DataArray(
        primary_beam.astype(dtype), dims=("time", "frequency", "polarization", "l", "m")
    )
    img_xds.xr_img.add_data_group(
        new_data_group_name="restored",
        new_data_group={
            "description": "test",
            "date": "2026",
            "sky": "SKY_RESTORED",
            "primary_beam": "PRIMARY_BEAM",
        },
    )
    return img_xds


def _add_model_and_residual(img_xds, flux=2.0, source=(20, 8)):
    """Model with one point source, zero residual and a clean beam fit, so that
    the default convention can be applied to the image."""
    shape = img_xds["SKY_RESTORED"].shape
    dims = img_xds["SKY_RESTORED"].dims
    dtype = img_xds["SKY_RESTORED"].dtype
    model = np.zeros(shape, dtype=dtype)
    model[0, 0, 0, source[0], source[1]] = flux
    img_xds["SKY_MODEL"] = xr.DataArray(model, dims=dims)
    img_xds["SKY_RESIDUAL"] = xr.DataArray(np.zeros(shape, dtype=dtype), dims=dims)
    cell = 8.0 * ARCSEC
    img_xds["BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"] = xr.DataArray(
        np.array([[[[6.0 * cell, 3.0 * cell, 0.4]]]]),
        dims=("time", "frequency", "polarization", "beam_params"),
    )
    img_xds.attrs["data_groups"]["model"] = {"sky": "SKY_MODEL"}
    img_xds.attrs["data_groups"]["residual"] = {
        "sky": "SKY_RESIDUAL",
        "primary_beam": "PRIMARY_BEAM",
        "beam_fit_params_point_spread_function": "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
    }
    return img_xds


def test_exact_for_a_point_source():
    img_xds = _add_model_and_residual(_make_restored_image())
    primary_beam = img_xds["PRIMARY_BEAM"].values
    return_df = correct_sky_by_primary_beam(img_xds)
    corrected = img_xds["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"].values
    inside = primary_beam >= 0.2
    # the true sky (flux / P at the source) convolved with the clean beam
    reference = _add_model_and_residual(
        _make_restored_image(), flux=2.0 / primary_beam[0, 0, 0, 20, 8]
    )
    restore_image(reference)
    expected = reference["SKY_RESTORED"].values
    np.testing.assert_allclose(
        corrected[inside], expected[inside], rtol=1e-9, atol=1e-12
    )
    assert np.isnan(corrected[~inside]).all()
    assert inside.any() and (~inside).any()
    # Registered on the data group under the corrected-sky role.
    assert (
        img_xds.attrs["data_groups"]["restored"]["sky_primary_beam_corrected"]
        == "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"
    )
    assert "T_correct_sky_by_primary_beam" in return_df.columns


def test_residual_is_divided_by_the_primary_beam():
    img_xds = _add_model_and_residual(_make_restored_image(), flux=0.0)
    img_xds["SKY_RESIDUAL"].values[...] = 0.5
    primary_beam = img_xds["PRIMARY_BEAM"].values
    correct_sky_by_primary_beam(img_xds)
    corrected = img_xds["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"].values
    inside = primary_beam >= 0.2
    np.testing.assert_array_equal(corrected[inside], 0.5 / primary_beam[inside])
    assert np.isnan(corrected[~inside]).all()


def test_limit_and_dtype():
    img_xds = _add_model_and_residual(_make_restored_image(dtype=np.float32))
    correct_sky_by_primary_beam(img_xds, primary_beam_limit=0.5)
    corrected = img_xds["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"]
    assert corrected.dtype == np.float32
    primary_beam = img_xds["PRIMARY_BEAM"].values
    assert np.isnan(corrected.values[primary_beam < 0.5]).all()
    assert np.isfinite(corrected.values[primary_beam >= 0.5]).all()


def test_requires_primary_beam_model_and_beam_fit():
    img_xds = _add_model_and_residual(_make_restored_image())
    del img_xds.attrs["data_groups"]["restored"]["primary_beam"]
    with pytest.raises(ValueError, match="primary_beam"):
        correct_sky_by_primary_beam(img_xds)
    img_xds = _add_model_and_residual(_make_restored_image())
    del img_xds.attrs["data_groups"]["model"]
    with pytest.raises(ValueError, match="model"):
        correct_sky_by_primary_beam(img_xds)
    img_xds = _add_model_and_residual(_make_restored_image())
    del img_xds.attrs["data_groups"]["residual"][
        "beam_fit_params_point_spread_function"
    ]
    with pytest.raises(ValueError, match="Beam-fit"):
        correct_sky_by_primary_beam(img_xds)


def _fft_backends_seen(monkeypatch):
    """(function, fft_backend) of every call of the FFT module's restore and mask
    forms, in call order."""
    from astroviper.processing_functions import fft

    seen = []
    for name in ("rfft2", "irfft2", "fft", "ifft", "rfft", "irfft", "set_workers"):
        real = getattr(fft, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            seen.append((_name, kwargs["fft_backend"]))
            return _real(*args, **kwargs)

        monkeypatch.setattr(fft, name, spy)
    return seen


@pytest.mark.parametrize("fft_backend", ["numpy", "pyfftw"])
def test_the_convolution_runs_in_its_fft_backend(fft_backend, monkeypatch):
    seen = _fft_backends_seen(monkeypatch)
    correct_sky_by_primary_beam(
        _add_model_and_residual(_make_restored_image()), fft_backend=fft_backend
    )
    assert seen and {value for _, value in seen} == {fft_backend}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("given_beam", [None, 7.0])
def test_a_kept_restored_image_gives_the_corrected_image(dtype, given_beam):
    """Without the residual: the restored image of a run, its model and its beam give the
    corrected image of the model alone plus the restored residual divided by the primary
    beam, also with a beam that is given to the run. The restored image divided by the
    primary beam is another image."""
    cell = 8.0 * ARCSEC
    if given_beam is not None:  # it contains the beam of the point spread function
        given_beam = [given_beam * cell, given_beam * cell, 0.0]

    def run(flux, noise):
        img_xds = _add_model_and_residual(_make_restored_image(dtype=dtype), flux)
        residual = np.random.default_rng(1).normal(size=(1, 1, 1, 32, 32))
        img_xds["SKY_RESIDUAL"].values[...] = noise * residual
        restore_image(img_xds, restoration_output="both", restoring_beam=given_beam)
        return img_xds

    img_xds = run(2.0, 1e-2)
    restored, level, model, beam = (
        img_xds[name].values
        for name in (
            "SKY_RESTORED",
            "PRIMARY_BEAM",
            "SKY_MODEL",
            "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
        )
    )
    if given_beam is not None:
        beam = np.broadcast_to(given_beam, beam.shape)
    options = {"fft_backend": "scipy", "processing_function_threads": 1}
    corrected = correct_restored_image(
        restored, level, 0.2, model, beam, cell, **options
    )

    inside = level >= 0.2
    assert corrected.dtype == dtype
    np.testing.assert_array_equal(np.isnan(corrected), ~inside)
    level = np.where(inside, level, np.nan)
    expected = run(2.0, 0.0)["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"].values
    expected = expected + run(0.0, 1e-2)["SKY_RESTORED"].values / level
    peak = np.nanmax(expected)
    rounding = (1e-6 if dtype == np.float32 else 1e-14) * peak
    np.testing.assert_allclose(corrected, expected, rtol=0, atol=rounding)
    if given_beam is None:
        # The run itself makes the same image.
        own = img_xds["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"].values
        np.testing.assert_allclose(corrected, own, rtol=0, atol=rounding)

    divided = correct_restored_image(restored, level, 0.2, **options)
    np.testing.assert_array_equal(divided, restored / level)
    assert np.nanmax(np.abs(divided - expected)) > 0.05 * peak


def test_a_plane_without_a_beam_keeps_its_residual():
    """A plane whose point spread function has no fit was restored without its model. A
    primary beam and a model without the dimension of the polarization serve all planes."""
    restored = np.random.default_rng(2).normal(size=(2, 16, 16))
    model = np.zeros((16, 16))
    model[8, 8] = 1.0
    level = np.full((16, 16), 0.5)
    beams = np.array([[np.nan] * 3, [3.0 * ARCSEC, 3.0 * ARCSEC, 0.0]])
    corrected = correct_restored_image(
        restored,
        level,
        0.2,
        model,
        beams,
        ARCSEC,
        fft_backend="numpy",
        processing_function_threads=1,
    )
    # With the same primary beam at all pixels the model has no part in it.
    np.testing.assert_allclose(corrected, restored / 0.5, rtol=1e-12, atol=1e-14)
