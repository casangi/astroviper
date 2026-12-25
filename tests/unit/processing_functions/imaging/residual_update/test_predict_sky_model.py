"""The visibilities of a sky model in an image against the exact interferometer."""

import numpy as np
import pytest
import xarray as xr
from xradio.image import make_empty_sky_image

from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    add_tangent_plane_data_group,
)
from astroviper.processing_functions.imaging.imaging_setup.wide_field_products import (
    make_wide_field_products,
)
from astroviper.processing_functions.imaging.residual_update.predict_sky_model import (
    predict_sky_model_visibilities,
)
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging import mosaic_test_data as data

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


def test_the_phases_of_a_mosaic_are_those_about_the_phase_centre_of_each_time():
    """The data group has the baselines of the tangent plane for the grid."""
    tangent_point = (1.0, 0.9)
    mosaic = data.make_mosaic("circular", tangent_point, [(0.015, 0.0), (-0.01, 0.015)])
    ps_xdt = {"ms_0": mosaic.ms_xdt}
    img_xds = data.make_image(tangent_point, 24, 30, 5e-3)
    img_xds["PRIMARY_BEAM"] = (DIMS, np.full((1, 1, 4, 24, 30), 0.5))
    img_xds["SKY_MODEL"] = (DIMS, np.zeros((1, 1, 4, 24, 30)), {"type": "sky"})
    img_xds.attrs["data_groups"]["model"] = {
        "sky": "SKY_MODEL",
        "primary_beam": "PRIMARY_BEAM",
    }
    pixels = [(9, 16), (14, 20)]
    stokes = np.array([(1.0, 0.1, -0.06, 0.02), (0.5, -0.04, 0.1, -0.03)])
    for (i_l, i_m), flux in zip(pixels, stokes, strict=True):
        img_xds.SKY_MODEL[0, 0, :, i_l, i_m] = 0.5 * flux
    lm = [(img_xds.l.values[i_l], img_xds.m.values[i_m]) for i_l, i_m in pixels]

    add_tangent_plane_data_group(ps_xdt, img_xds)
    predict_sky_model_visibilities(
        ps_xdt,
        img_xds,
        {"antenna_responses": {"ms_0": mosaic.response}},
        "tangent_plane",
        instrument_polarization_basis="circular",
        complex_dtype=np.complex128,
    )
    response = data.exact_responses(mosaic, tangent_point, lm)
    exact = np.einsum("...sd,ds", response, stokes)
    predicted = mosaic.ms_xdt.VISIBILITY_MODEL
    # Each phase centre has a source in the main lobe of the beams.
    assert np.abs(exact[..., 0]).min() > 0.1
    np.testing.assert_allclose(predicted, exact, rtol=0.0, atol=1e-11)
    # The gridder of the residual visibilities needs the other baselines.
    group = mosaic.ms_xdt.attrs["data_groups"]["model"]
    assert group["uvw"] == "UVW_TANGENT_PLANE" and group["uvw_phase_center"] == "UVW"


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
