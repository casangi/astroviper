"""Actual mask values are checked even when configuration has been validated."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_SINGLE_FIELD,
    CUBE_SINGLE_FIELD,
)
from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
    check_model_products,
)
from astroviper.processing_functions.imaging.model_update.model_update import (
    model_update_continuum_single_field,
    model_update_cube_single_field,
)
from astroviper.processing_functions.imaging.utils.clean_mask import install_clean_mask


def image_with_mask(mode, value, dtype=np.float64):
    """One-term products keep the test independent of Taylor-Hessian safety."""
    continuum = mode == CONTINUUM_SINGLE_FIELD
    plane = "taylor_term" if continuum else "frequency"
    psf_plane = "psf_taylor_order" if continuum else "frequency"
    dims = ("time", plane, "polarization", "l", "m")
    psf_dims = ("time", psf_plane, "polarization", "l", "m")
    shape = (1, 1, 1, 2, 2)
    return xr.Dataset(
        {
            "SKY_RESIDUAL": (dims, np.ones(shape)),
            "SKY_MODEL": (dims, np.zeros(shape)),
            "POINT_SPREAD_FUNCTION": (psf_dims, np.ones(shape)),
            "MASK": (dims, np.full(shape, value, dtype=dtype)),
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": (("time", "polarization"), [[0.1]]),
        },
        coords={
            "time": [0],
            plane: [0] if continuum else [1e9],
            psf_plane: [0] if continuum else [1e9],
            "polarization": ["I"],
            "l": [-0.1, 0.1],
            "m": [-0.1, 0.1],
        },
        attrs={
            "data_groups": {
                "residual": {
                    "sky": "SKY_RESIDUAL",
                    "point_spread_function": "POINT_SPREAD_FUNCTION",
                    "mask": "MASK",
                },
                "model": {"sky": "SKY_MODEL"},
            }
        },
    )


@pytest.mark.parametrize("mode", [CONTINUUM_SINGLE_FIELD, CUBE_SINGLE_FIELD])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_product_masks_reject_before_modifying_images(mode, value):
    image = image_with_mask(mode, value)
    before = image.copy(deep=True)
    with pytest.raises(ValueError, match="Mask contains non-finite"):
        check_model_products(image, {"deconvolver": "hogbom"}, mode=mode)
    xr.testing.assert_identical(image, before)


@pytest.mark.parametrize("mode", [CONTINUUM_SINGLE_FIELD, CUBE_SINGLE_FIELD])
@pytest.mark.parametrize("checked", [False, True])
def test_direct_model_updates_always_reject_nonfinite_masks(mode, checked):
    image = image_with_mask(mode, np.nan)
    before = image.copy(deep=True)
    with pytest.raises(ValueError, match="Mask contains non-finite"):
        if mode == CONTINUUM_SINGLE_FIELD:
            model_update_continuum_single_field(
                image, "hogbom", {}, input_checked=checked
            )
        else:
            model_update_cube_single_field(
                image, "hogbom", {}, False, input_checked=checked
            )
    xr.testing.assert_identical(image, before)


@pytest.mark.parametrize("mode", [CONTINUUM_SINGLE_FIELD, CUBE_SINGLE_FIELD])
@pytest.mark.parametrize("dtype", [bool, np.float64])
def test_empty_finite_derived_support_is_valid(mode, dtype):
    image = image_with_mask(mode, 0, dtype)
    before = image.copy(deep=True)
    check_model_products(image, {"deconvolver": "hogbom"}, mode=mode)
    xr.testing.assert_identical(image, before)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_mask_installation_cannot_hide_nonfinite_values_by_casting(value):
    image = image_with_mask(CONTINUUM_SINGLE_FIELD, True, bool)
    before = image.copy(deep=True)
    with pytest.raises(ValueError, match="clean mask contains non-finite"):
        install_clean_mask(image, np.full((2, 2), value))
    xr.testing.assert_identical(image, before)


def test_autocorr_file_mask_retains_weights_through_model_update(tmp_path):
    from astroviper.distributed_applications.imaging.driver_steps import load_clean_mask
    from astroviper.processing_functions.imaging.model_update.continuum_clean_mask import (
        continuum_clean_support,
    )
    from astroviper.processing_functions.imaging.utils.clean_mask import (
        cube_clean_mask,
        positive_mask_for_stop_test,
    )

    weights = np.array([[0, 0.25], [0.95, 1.0]], dtype=np.float32)
    path = tmp_path / "weights.npy"
    np.save(path, weights)
    loaded = load_clean_mask(path, weights.shape, preserve_weights=True)
    for mode in (CUBE_SINGLE_FIELD, CONTINUUM_SINGLE_FIELD):
        image = image_with_mask(mode, True, bool)
        install_clean_mask(image, loaded, preserve_weights=True)
        beam = xr.ones_like(image.SKY_RESIDUAL)
        beam.values[..., 0, 1] = 0.1
        image["PB"] = beam
        image.attrs["data_groups"]["residual"]["primary_beam"] = "PB"
        if mode == CUBE_SINGLE_FIELD:
            effective = cube_clean_mask(image, "residual", 0.2).values
        else:
            effective = continuum_clean_support(
                image, "residual", {"primary_beam_limit": 0.2}, preserve_weights=True
            )
        np.testing.assert_array_equal(effective.squeeze(), [[0, 0], [weights[1, 0], 1]])
        np.testing.assert_array_equal(
            positive_mask_for_stop_test(image, "residual").MASK.values.squeeze(),
            weights > 0,
        )
        np.testing.assert_array_equal(image.MASK.values.squeeze(), weights)
