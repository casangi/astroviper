"""The visibilities of a sky model in an image against the exact interferometer."""

import numpy as np
import pytest
import xarray as xr
from xradio.image import make_empty_sky_image

from astroviper.processing_functions.imaging.imaging_setup.wide_field_products import (
    make_wide_field_products,
)
from astroviper.processing_functions.imaging.residual_update.predict_sky_model import (
    predict_sky_model_visibilities,
)
from tests.unit.processing_functions.imaging import exact_small_field as field

DIMS = ("time", "frequency", "polarization", "l", "m")


@pytest.fixture(scope="module")
def observation():
    """Two integrations of linear receptors at a declination of 80 degrees, with its
    imaging weights, the image and the products of the setup."""
    center = (1.0, 1.4)
    ms_xdt = field.observe("linear", center=center, n_time=2)
    ms_xdt["WEIGHT_IMAGING"] = ms_xdt.WEIGHT.copy()
    ms_xdt.attrs["data_groups"]["base"]["weight_imaging"] = "WEIGHT_IMAGING"
    img_xds = make_empty_sky_image(
        phase_center=np.array(center),
        image_size=field.IMAGE_SIZE,
        cell_size=np.array([-field.CELL, field.CELL]),
        frequency_coords=np.array([field.FREQUENCY]),
        pol_coords=["I", "Q", "U", "V"],
        time_coords=[0],
        direction_reference="icrs",
    )
    img_xds.attrs["data_groups"] = {"residual": {}}
    products = make_wide_field_products(
        {"ms_0": ms_xdt},
        img_xds.assign_coords(polarization=field.CORRELATIONS["linear"]),
        [field.beam_dataset(model, "linear") for model in field.BEAM_MODELS],
        None,
        "base",
    )
    primary_beam = np.linspace(0.2, 1.0, 48 * 64).reshape(1, 1, 1, 48, 64)
    img_xds["PRIMARY_BEAM"] = (DIMS, np.repeat(primary_beam, 4, axis=2))
    sky = np.zeros((1, 1, 4, *field.IMAGE_SIZE))
    axis_m = field.angle_of_axis_m(center)
    for pixel, (i, q, u, v) in field.SOURCES:
        # The model refers to the axis m of the image, and the sources to north.
        linear = (q + 1j * u) * np.exp(-2j * axis_m[pixel])
        sky[(0, 0, slice(None), *pixel)] = i, linear.real, linear.imag, v
    img_xds["SKY_MODEL"] = (DIMS, sky * primary_beam, {"type": "sky"})
    img_xds.attrs["data_groups"]["model"] = {
        "sky": "SKY_MODEL",
        "primary_beam": "PRIMARY_BEAM",
    }
    return ms_xdt, img_xds, products


@pytest.mark.parametrize(
    "complex_dtype, tolerance", [(np.complex64, 2e-7), (np.complex128, 1e-11)]
)
def test_the_prediction_is_that_of_the_exact_interferometer(
    observation, complex_dtype, tolerance
):
    ms_xdt, img_xds, products = (part.copy() for part in observation)
    # The prediction of the last cycle.
    ms_xdt["VISIBILITY_MODEL"] = xr.full_like(ms_xdt.VISIBILITY, np.nan)
    before = img_xds.SKY_MODEL.copy(deep=True)
    model, T_transform_pol, T_degrid = predict_sky_model_visibilities(
        {"ms_0": ms_xdt},
        img_xds,
        products,
        "base",
        instrument_polarization_basis="linear",
        complex_dtype=complex_dtype,
    )
    predicted = ms_xdt.VISIBILITY_MODEL
    assert predicted.dtype == complex_dtype and predicted.dims == field.DIMS
    np.testing.assert_allclose(
        predicted, ms_xdt.VISIBILITY, rtol=0.0, atol=tolerance * 1.2
    )
    group = ms_xdt.attrs["data_groups"]["model"]
    assert group["correlated_data"] == "VISIBILITY_MODEL" and group["uvw"] == "UVW"
    # The model waits outside of the image, which is ready for the gridder.
    assert model.identical(before) and "SKY_MODEL" not in img_xds
    assert img_xds.polarization.values.tolist() == field.CORRELATIONS["linear"]
    assert T_transform_pol >= 0.0 and T_degrid > 0.0


def test_the_model_loses_flux_where_no_antenna_sees_the_sky(observation):
    """An extended component can reach beyond the ends of the beams."""
    ms_xdt, img_xds, products = (part.copy() for part in observation)
    img_xds = img_xds.copy(deep=True)
    beyond = np.zeros(field.IMAGE_SIZE, dtype=bool)
    beyond[:4] = True
    img_xds.PRIMARY_BEAM.values[..., beyond] = 0.0
    img_xds.SKY_MODEL.values[..., beyond] = 7.0
    model, _, _ = predict_sky_model_visibilities(
        {"ms_0": ms_xdt},
        img_xds,
        products,
        "base",
        instrument_polarization_basis="linear",
        complex_dtype=np.complex128,
    )
    np.testing.assert_allclose(
        ms_xdt.VISIBILITY_MODEL, ms_xdt.VISIBILITY, rtol=0.0, atol=1e-11
    )
    assert not model.values[..., beyond].any() and model.any()
