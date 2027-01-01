"""The visibilities of a sky with Taylor terms against the exact interferometer."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.imaging_setup.wide_field_products import (
    make_wide_field_products,
)
from astroviper.processing_functions.imaging.residual_update.predict_taylor_sky import (
    install_taylor_sky,
    make_sky_xds,
    predict_taylor_sky,
)
from tests.unit.processing_functions.imaging import exact_small_field as field

# The channels of two Measurement Sets, and the two channels of the image.
FREQUENCY = {"first": (2.6e9, 2.9e9, 3.3e9), "second": (2.75e9, 3.45e9)}
IMAGE_FREQUENCY = (2.75e9, 3.3e9)
REFERENCE_FREQUENCY = 2.8e9
N_PIXEL, N_TAYLOR_TERMS = 20, 3


def _sky(img_xds):
    """The Taylor terms of some pixels, with Q and U relative to the axis ``m``."""
    rng = np.random.default_rng(5)
    pixels = rng.choice(np.prod(field.IMAGE_SIZE), N_PIXEL, replace=False)
    i_l, i_m = np.unravel_index(pixels, field.IMAGE_SIZE)
    terms = rng.normal(size=(N_PIXEL, N_TAYLOR_TERMS, 4)) * [1.0, 0.2, 0.2, 0.1]
    return xr.Dataset(
        {
            "L_INDEX": ("pixel", i_l.astype(np.int32)),
            "M_INDEX": ("pixel", i_m.astype(np.int32)),
            "SKY": (("pixel", "taylor_term", "polarization"), terms),
        },
        coords={"l": img_xds.l, "m": img_xds.m, "polarization": list("IQUV")},
        attrs={"coordinate_system_info": img_xds.attrs["coordinate_system_info"]},
    )


def _measurement_set(name, basis, center, sky_xds, taylor_variable):
    """The exact visibilities of the sky, channel by channel."""

    def observe(frequency, sources):
        return field.observe(
            basis,
            beam_model_map=(0, 1, 0, 0, 1),
            center=center,
            frequency=frequency,
            n_time=2,
            sources=sources,
            seed=list(FREQUENCY).index(name),
        )

    pixels = list(zip(sky_xds.L_INDEX.values, sky_xds.M_INDEX.values, strict=True))
    axis_m = field.angle_of_axis_m(center)
    ms_xdt = observe(FREQUENCY[name], field.SOURCES[:1])
    for channel, frequency in enumerate(FREQUENCY[name]):
        x = frequency / REFERENCE_FREQUENCY
        x = np.log(x) if taylor_variable == "log_frequency" else x - 1.0
        sources = []
        for pixel, terms in zip(pixels, sky_xds.SKY.values, strict=True):
            i, q, u, v = terms[0] + x * terms[1] + x**2 * terms[2]
            linear = (q + 1j * u) * np.exp(2j * axis_m[pixel])
            sources.append((pixel, (i, linear.real, linear.imag, v)))
        of_channel = observe((frequency,), sources)
        np.testing.assert_array_equal(of_channel.UVW, ms_xdt.UVW)
        ms_xdt.VISIBILITY.values[:, :, channel] = of_channel.VISIBILITY.values[:, :, 0]
    ms_xdt["WEIGHT_IMAGING"] = ms_xdt.WEIGHT.copy()
    ms_xdt.attrs["data_groups"]["base"]["weight_imaging"] = "WEIGHT_IMAGING"
    return ms_xdt


@pytest.mark.parametrize(
    "basis, center, taylor_variable",
    [
        ("circular", field.CENTER, "frequency"),
        # The pole is in the image, 2 arcmin from its centre.
        ("linear", (1.0, np.pi / 2 - 2 * field.ARCMIN), "log_frequency"),
    ],
)
def test_the_prediction_is_that_of_the_exact_interferometer(
    basis, center, taylor_variable
):
    """Two Measurement Sets with different channels. Those that go into the same channel of
    the image have their own flux and beams."""
    img_xds = field.empty_image(field.CORRELATIONS[basis], center, IMAGE_FREQUENCY)
    img_xds.attrs["data_groups"] = {"residual": {}}
    sky_xds = _sky(img_xds)
    ps_xdt = {
        name: _measurement_set(name, basis, center, sky_xds, taylor_variable)
        for name in FREQUENCY
    }
    products = make_wide_field_products(
        ps_xdt,
        img_xds,
        [field.beam_dataset(model, basis) for model in field.BEAM_MODELS],
        None,
        "base",
    )

    def predict(sky_xds, **options):
        timing = predict_taylor_sky(
            ps_xdt,
            sky_xds,
            products,
            REFERENCE_FREQUENCY,
            "base",
            taylor_variable=taylor_variable,
            **options,
        )
        assert timing["T_degrid"] >= timing["T_direct_sum"] > 0.0
        return [ms_xdt.VISIBILITY_CYCLE_MODEL for ms_xdt in ps_xdt.values()]

    for predicted, ms_xdt in zip(
        predict(sky_xds, complex_dtype=np.complex128), ps_xdt.values(), strict=True
    ):
        assert predicted.dims == field.DIMS and np.abs(predicted).max() > 1.0
        np.testing.assert_allclose(predicted, ms_xdt.VISIBILITY, rtol=0.0, atol=1e-10)
        group = ms_xdt.attrs["data_groups"]["cycle_model"]
        assert (
            group["correlated_data"] == "VISIBILITY_CYCLE_MODEL"
            and group["uvw"] == "UVW"
        )

    # The next model takes the place of this one. A plane that is not there is 0.
    without_linear = sky_xds.copy(deep=True)
    without_linear.SKY.loc[{"polarization": ["Q", "U"]}] = 0.0
    expected = predict(without_linear)
    assert expected[0].dtype == np.complex64
    for some, all_planes in zip(
        predict(sky_xds.sel(polarization=["I", "V"])), expected, strict=True
    ):
        np.testing.assert_array_equal(some, all_planes)
    assert not any(model.any() for model in predict(sky_xds.isel(pixel=slice(0))))
    # A sky that cannot be predicted changes nothing.
    without_linear.SKY[3, 1, 0] = np.nan
    before = [ms_xdt.VISIBILITY_CYCLE_MODEL for ms_xdt in ps_xdt.values()]
    with pytest.raises(ValueError, match="flux is not finite at 1 of the 20 pixels"):
        predict(without_linear)
    for ms_xdt, model in zip(ps_xdt.values(), before, strict=True):
        assert ms_xdt.VISIBILITY_CYCLE_MODEL.identical(model)


def test_a_list_of_pixels_as_the_model_of_an_image():
    """The image has the sky times the primary beam."""
    img_xds = field.empty_image(list("IQUV"))
    n_l, n_m = field.IMAGE_SIZE
    primary_beam = np.linspace(0.0, 1.0, n_m) * np.ones((1, 1, 4, n_l, 1))
    img_xds["PRIMARY_BEAM"] = (
        ("time", "frequency", "polarization", "l", "m"),
        primary_beam,
    )
    img_xds["SKY_RESIDUAL"] = (
        ("time", "taylor_term", "polarization", "l", "m"),
        np.zeros((1, 3, 4, n_l, n_m), dtype=np.float32),
    )
    img_xds.attrs["data_groups"] = {"residual": {"sky": "SKY_RESIDUAL"}}
    l_index, m_index = np.array([4, 4, 17]), np.array([9, 30, 2])
    flux = np.random.default_rng(3).normal(size=(3, 3, 4))
    sky_xds = make_sky_xds(img_xds, l_index, m_index, flux)

    install_taylor_sky(img_xds, sky_xds)
    assert img_xds.attrs["data_groups"]["model"]["sky"] == "SKY_MODEL"
    assert img_xds.SKY_MODEL.dtype == np.float32
    model = img_xds.SKY_MODEL.values[0]
    np.testing.assert_allclose(
        model[:, :, l_index, m_index],
        np.moveaxis(flux, 0, -1) * m_index / (n_m - 1),
        rtol=1e-6,
    )
    assert np.count_nonzero(model) == flux.size
    # An image with a part of the Stokes parameters gets these.
    part = img_xds.sel(polarization=["V"]).drop_vars("SKY_MODEL")
    install_taylor_sky(part, sky_xds)
    np.testing.assert_array_equal(part.SKY_MODEL.values[0], model[:, [3]])

    install_taylor_sky(img_xds, None)
    assert not img_xds.SKY_MODEL.values.any()
