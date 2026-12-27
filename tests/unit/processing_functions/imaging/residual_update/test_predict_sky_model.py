"""The visibilities of a sky model in an image against the exact interferometer."""

import numpy as np
import pytest
import toolviper.utils.logger as logger
import xarray as xr
from xradio.image import make_empty_sky_image

from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
    make_aw_term,
)
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    add_tangent_plane_data_group,
)
from astroviper.processing_functions.imaging.imaging_setup.wide_field_products import (
    make_wide_field_products,
)
from astroviper.processing_functions.imaging.residual_update import (
    degrid_sky_model,
    predict_sky_model,
)
from astroviper.processing_functions.imaging.residual_update.predict_sky_model import (
    add_direct_sum,
    predict_sky_model_visibilities,
)
from astroviper.processing_functions.visibility_prediction.data_effects import (
    add_data_effects,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    PointSources,
    make_point_source_list,
    set_point_sources_of_channel,
)
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging import mosaic_test_data as data
from tests.unit.processing_functions.visibility_prediction.test_data_effects import (
    OF_AVERAGED_CHANNELS,
    OF_SMOOTHED_CHANNELS,
)

DIMS = ("time", "frequency", "polarization", "l", "m")
ARCMIN = np.pi / 180 / 60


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
    ms_xdt["VISIBILITY_CYCLE_MODEL"] = xr.full_like(ms_xdt.VISIBILITY, np.nan)
    before = img_xds.SKY_MODEL.copy(deep=True)
    model, timing = predict_sky_model_visibilities(
        {"ms_0": ms_xdt},
        img_xds,
        products,
        "base",
        instrument_polarization_basis="linear",
        complex_dtype=complex_dtype,
    )
    predicted = ms_xdt.VISIBILITY_CYCLE_MODEL
    assert predicted.dtype == complex_dtype and predicted.dims == field.DIMS
    np.testing.assert_allclose(
        predicted, ms_xdt.VISIBILITY, rtol=0.0, atol=tolerance * 1.2
    )
    group = ms_xdt.attrs["data_groups"]["cycle_model"]
    assert group["correlated_data"] == "VISIBILITY_CYCLE_MODEL"
    assert group["uvw"] == "UVW"
    # The model waits outside of the image, which is ready for the gridder.
    assert model.identical(before) and "SKY_MODEL" not in img_xds
    assert img_xds.polarization.values.tolist() == field.CORRELATIONS["linear"]
    assert timing["T_transform_pol"] >= 0.0
    assert 0.0 < timing["T_direct_sum"] < timing["T_degrid"]
    assert not any(timing[f"T_degridder{part}"] for part in ("", "_table", "_error"))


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
    predicted = mosaic.ms_xdt.VISIBILITY_CYCLE_MODEL
    # Each phase centre has a source in the main lobe of the beams.
    assert np.abs(exact[..., 0]).min() > 0.1
    np.testing.assert_allclose(predicted, exact, rtol=0.0, atol=1e-11)
    # The gridder of the residual visibilities needs the other baselines.
    group = mosaic.ms_xdt.attrs["data_groups"]["cycle_model"]
    assert group["uvw"] == "UVW_TANGENT_PLANE" and group["uvw_phase_center"] == "UVW"


def image_with_lists(ps_xdt, basis, center, lists, on_pixels):
    """An image with two channels, which have ``lists`` of point sources and the same sources
    ``on_pixels``, behind a primary beam of 0.5, and the products of the setup."""
    for ms_xdt in ps_xdt.values():
        ms_xdt["WEIGHT_IMAGING"] = ms_xdt.WEIGHT.copy()
        ms_xdt.attrs["data_groups"]["base"]["weight_imaging"] = "WEIGHT_IMAGING"
    img_xds = field.empty_image(["I", "Q", "U", "V"], center, (3.0e9, 3.1e9))
    sky = np.zeros((1, 2, 4, *field.IMAGE_SIZE))
    img_xds["SKY_RESIDUAL"] = (DIMS, sky, {"sky_convention": "flat_noise"})
    img_xds.attrs["data_groups"] = {"residual": {"sky": "SKY_RESIDUAL"}}
    add_tangent_plane_data_group(ps_xdt, img_xds, "base")
    products = make_wide_field_products(
        ps_xdt,
        img_xds.copy().assign_coords(polarization=field.CORRELATIONS[basis]),
        [field.beam_dataset(model, basis) for model in field.BEAM_MODELS],
        None,
        "tangent_plane",
    )
    img_xds["PRIMARY_BEAM"] = (DIMS, np.full(sky.shape, 0.5))
    img_xds.attrs["data_groups"]["residual"]["primary_beam"] = "PRIMARY_BEAM"
    make_point_source_list(img_xds, 3)
    for pixel, (i, q, u, v) in on_pixels:
        linear = (q + 1j * u) * np.exp(-2j * field.angle_of_axis_m_at(center, pixel))
        img_xds.SKY_MODEL.values[(0, slice(None), slice(None), *pixel)] = np.multiply(
            0.5, (i, linear.real, linear.imag, v)
        )
    for channel, listed in enumerate(lists):
        places, flux = zip(*listed, strict=True)
        ra_dec = [field.source_ra_dec(center, place) for place in places]
        set_point_sources_of_channel(
            img_xds, (0, channel), PointSources(np.array(flux), np.array(ra_dec))
        )
    return img_xds, products


def predict_from_tangent_plane(ps_xdt, img_xds, products, basis):
    predict_sky_model_visibilities(
        ps_xdt,
        img_xds,
        products,
        "tangent_plane",
        instrument_polarization_basis=basis,
        complex_dtype=np.complex128,
    )
    return ps_xdt["ms_0"].VISIBILITY_CYCLE_MODEL.values


@pytest.mark.parametrize("basis", ["circular", "linear"])
def test_listed_point_sources_are_those_of_the_exact_interferometer(basis):
    """Beside a source on a pixel. The pole is inside of the image, each time has its own
    phase centre, and each channel of the image its own list, two channels of the data the
    first one. One source is a degree away from the image."""
    center = (1.0, np.pi / 2 - 1.6 * ARCMIN)
    lists = [
        [
            ((25.4, 37.3), (2.0, -0.15, 0.1, -0.05)),
            ((204.3, 31.6), (90.0, 5.0, -8.0, 2.0)),
        ],
        [((25.6, 36.9), (1.7, 0.2, 0.1, -0.04))],
    ]
    geometry = {
        "basis": basis,
        "center": center,
        "frequency": (2.97e9, 3.02e9, 3.1e9),
        "n_time": 3,
        "phase_center": [
            field.source_ra_dec(center, place)
            for place in ((24, 32), (40, 20), (9, 50))
        ],
    }
    exact = [
        field.observe(sources=[field.SOURCES[0], *listed], **geometry).VISIBILITY.values
        for listed in lists
    ]
    exact = np.concatenate([exact[0][:, :, :2], exact[1][:, :, 2:]], axis=2)

    ps_xdt = {"ms_0": field.observe(**geometry)}
    img_xds, products = image_with_lists(
        ps_xdt, basis, center, lists, field.SOURCES[:1]
    )
    not_finite = img_xds.copy(deep=True)
    not_finite.POINT_SOURCE_RA_DEC.values[0, 1, 0, 1] = np.nan
    before = not_finite.copy(deep=True)
    with pytest.raises(ValueError, match="listed point source is not finite"):
        predict_from_tangent_plane(ps_xdt, not_finite, products, basis)
    assert not_finite.identical(before)
    assert "VISIBILITY_CYCLE_MODEL" not in ps_xdt["ms_0"]

    list_before = img_xds[["POINT_SOURCE_FLUX", "POINT_SOURCE_RA_DEC"]].copy(deep=True)
    found = predict_from_tangent_plane(ps_xdt, img_xds, products, basis)
    # The distant source alone is brighter than this in all channels of its list.
    assert np.abs(exact[:, :, :2] - exact[:, :, 2:]).max() > 0.1
    np.testing.assert_allclose(found, exact, rtol=0.0, atol=1e-10)
    assert img_xds.polarization.values.tolist() == field.CORRELATIONS[basis]
    for name, of_list in list_before.data_vars.items():
        np.testing.assert_array_equal(img_xds[name], of_list)


@pytest.mark.parametrize("basis", ["circular", "linear"])
@pytest.mark.parametrize(
    "effects, channel_width",
    [(OF_AVERAGED_CHANNELS, 1e7), (OF_SMOOTHED_CHANNELS, 4e6)],
    ids=["averaged channels", "smoothed channels"],
)
def test_a_listed_source_and_its_pixel_have_the_same_effects_of_measured_data(
    basis, effects, channel_width
):
    """In March, with averaged channels of 10 MHz or smoothed ones of 4 MHz, and integrations
    of 10 s, in each of which the equal antennas move by 1 arcmin. Two channels of the data
    belong to the first one of the image. The beam models have a frequency at 3.1 GHz, where
    their slope makes a step: no channel of the data has it inside."""
    source = field.SOURCES[0]
    observed = field.observe(
        basis,
        beam_model_map=(1,) * 9,
        frequency=(2.97e9, 3.02e9, 3.08e9),
        n_time=3,
        time=1772323200.0 + 10.0 * np.arange(3),
        sources=[source],
        pointing_error=0.0,
        vertical_spread=0.0,
        channel_width=channel_width,
        hanning_smoothing="hanning_smoothing" in effects,
        integration_time=10.0,
        scan_rate=[0.08 * ARCMIN, 0.06 * ARCMIN],
    )

    def largest_error(data_effects):
        """The error of the listed source, after a comparison with that on the pixel."""
        found = []
        for lists, on_pixels in (([[source]] * 2, []), ([], [source])):
            ps_xdt = {"ms_0": observed.copy(deep=True)}
            add_data_effects(ps_xdt, "base", data_effects)
            image = image_with_lists(ps_xdt, basis, field.CENTER, lists, on_pixels)
            found.append(predict_from_tangent_plane(ps_xdt, *image, basis))
        np.testing.assert_allclose(*found, rtol=0.0, atol=1e-12)
        return np.abs(found[0] - observed.VISIBILITY.values).max()

    with_effects, without = largest_error(effects), largest_error(None)
    assert with_effects < 1e-5 and without > 1e-3, (with_effects, without)


def test_many_phase_centres_and_pixels_do_not_take_much_memory(monkeypatch):
    """The direct sum holds the direction of each pixel from each phase centre, three
    numbers of 8 bytes. With 600 phase centres and 5000 pixels that would be 72 MB."""
    centers = np.random.default_rng(1).uniform(-0.01, 0.01, (300, 2))
    mosaic = data.make_mosaic("circular", (1.0, 0.9), centers, n_time=2)
    img_xds = data.make_image((1.0, 0.9), 50, 100, 1e-4)
    for name in ("PRIMARY_BEAM", "SKY_MODEL"):
        img_xds[name] = (DIMS, np.ones((1, 1, 4, 50, 100)), {"type": "sky"})
    img_xds.attrs["data_groups"]["model"] = {
        "sky": "SKY_MODEL",
        "primary_beam": "PRIMARY_BEAM",
    }
    n_pixel = []
    monkeypatch.setattr(
        predict_sky_model,
        "add_point_source_visibilities",
        lambda visibility, uvw, antenna1, antenna2, frequency, flux, *_, kernels: (
            n_pixel.append(len(flux))
        ),
    )
    predict_sky_model_visibilities(
        {"ms_0": mosaic.ms_xdt},
        img_xds,
        {"antenna_responses": {"ms_0": mosaic.response}},
        "corrected",
        instrument_polarization_basis="circular",
    )
    assert sum(n_pixel) == 5000
    assert 24 * 600 * max(n_pixel) < 10e6


def test_flux_where_no_antenna_sees_the_sky(observation, monkeypatch):
    """The model becomes 0 there. Faint tails over the whole image are left out."""
    ms_xdt, img_xds, products = (part.copy() for part in observation)
    n_pixels = []

    def direct_sum(visibility, data, sky_model, pixels, threads, *, kernels=None):
        n_pixels.append(np.count_nonzero(pixels))
        add_direct_sum(visibility, data, sky_model, pixels, threads, kernels=kernels)

    monkeypatch.setattr(predict_sky_model, "add_direct_sum", direct_sum)

    def predict(sky):
        image = img_xds.copy()
        image["SKY_MODEL"] = sky.copy(deep=True)
        model, _ = predict_sky_model_visibilities(
            {"ms_0": ms_xdt}, image, products, "base", complex_dtype=np.complex128
        )
        return model, ms_xdt.VISIBILITY_CYCLE_MODEL.values

    (i_l, i_m), _ = field.SOURCES[0]
    img_xds["PRIMARY_BEAM"] = img_xds.PRIMARY_BEAM.copy(deep=True)
    img_xds.PRIMARY_BEAM.values[..., i_l, i_m] = 0.0
    without_source = img_xds.SKY_MODEL.copy(deep=True)
    without_source[..., i_l, i_m] = 0.0
    _, exact = predict(without_source)
    model, predicted = predict(img_xds.SKY_MODEL)
    assert model.identical(without_source)
    np.testing.assert_array_equal(predicted, exact)

    flux = np.abs(without_source.values[0, 0]).max(axis=0).sum()
    n_image, tails = (
        np.prod(field.IMAGE_SIZE),
        without_source.sel(polarization="I") == 0,
    )
    for part_of_flux in (0.9e-9, 2e-9):
        sky = without_source.copy(deep=True)
        sky.values[:, :, 0][tails.values] = part_of_flux * flux / n_image
        model, predicted = predict(sky)
        # The pixel without a beam is 0 in the model.
        assert np.count_nonzero(model[0, 0, 0]) == n_image - 1
        np.testing.assert_allclose(predicted, exact, rtol=0.0, atol=2e-8 * flux)
    assert n_pixels == [3, 3, 3, n_image - 1]


@pytest.fixture(scope="module", params=["circular", "linear"])
def mosaic_of_extended_emission(request):
    """Four phase centres up to 35 arcmin from the tangent point, near a pole, and an image of
    80 arcmin full of polarized emission. The antennas have no pointing errors. One baseline
    has no coordinates at one time."""
    basis = request.param
    tangent_point = np.array([0.4, np.radians(71.0 if basis == "circular" else -64.0)])
    centers = np.array([[0, 0], [28, 20], [-35, 0], [10, -33]]) * ARCMIN
    mosaic = data.make_mosaic(
        basis,
        tangent_point,
        centers,
        beam_model_map=(0, 1, 1, 0),
        frequency=(field.FREQUENCY,),
        pointing_error=0.0,
        baseline_length=np.array([300.0, 300.0, 100.0]),
        models=field.FIXED_BEAM_MODELS,
        zenith_step=0.0,
    )
    mosaic.ms_xdt.UVW[1, 3] = np.nan
    n_l, n_m = 240, 256
    img_xds = data.make_image(tangent_point, n_l, n_m, ARCMIN / 3, (field.FREQUENCY,))
    l, m = np.meshgrid(img_xds.l, img_xds.m, indexing="ij")
    rng = np.random.default_rng(3)
    sky = np.zeros((4, n_l, n_m))
    for _ in range(40):
        center = rng.uniform(-40, 40, 2) * ARCMIN
        width = rng.uniform(0.7, 3.0) * ARCMIN
        distance = np.hypot(l - center[0], m - center[1])
        flux = rng.uniform(-0.3, 0.3, 4)
        flux[0] = rng.uniform(0.3, 1.0)
        sky += flux[:, None, None] * np.exp(-0.5 * (distance / width) ** 2)
    img_xds["PRIMARY_BEAM"] = (DIMS, np.full((1, 1, 4, n_l, n_m), 0.5))
    img_xds["SKY_MODEL"] = (DIMS, 0.5 * sky[None, None], {"type": "sky"})
    img_xds.attrs["data_groups"]["model"] = {
        "sky": "SKY_MODEL",
        "primary_beam": "PRIMARY_BEAM",
    }
    ps_xdt = {"ms_0": mosaic.ms_xdt}
    add_tangent_plane_data_group(ps_xdt, img_xds)
    return basis, ps_xdt, img_xds, {"antenna_responses": {"ms_0": mosaic.response}}


def predict(observation, products, **params):
    """The predicted visibilities of each Measurement Set."""
    basis, ps_xdt, img_xds, _ = observation
    predict_sky_model_visibilities(
        ps_xdt,
        img_xds.copy(),
        products,
        "tangent_plane",
        instrument_polarization_basis=basis,
        processing_function_threads=4,
        complex_dtype=np.complex128,
        visibility_prediction_params=params,
    )
    return [ms_xdt.VISIBILITY_CYCLE_MODEL.values for ms_xdt in ps_xdt.values()]


def relative_error(found, exact, axis=(0, 1, 2)):
    """Rms of the difference over the rms of the exact values, without NaN."""
    squares = [np.nanmean(np.abs(x) ** 2, axis=axis) for x in (found - exact, exact)]
    return np.sqrt(np.divide(*squares))


def test_the_degridder_predicts_polarized_emission_far_from_the_tangent_point(
    mosaic_of_extended_emission,
):
    """In each correlation, alone and together with the direct sum."""
    *_, img_xds, antenna_responses = mosaic_of_extended_emission
    products = dict(antenna_responses)
    (exact,) = predict(mosaic_of_extended_emission, products, predict="dft")
    assert np.count_nonzero(np.isnan(exact)) == 4 and np.isnan(exact[1, 3]).all()

    model = np.sort(np.abs(img_xds.SKY_MODEL.values[0, 0]).max(axis=0), axis=None)
    for n_dft_pixels, tolerance in ((0, 1e-4), (5000, 1e-3)):
        (found,) = predict(
            mosaic_of_extended_emission,
            products,
            n_dft_pixels=n_dft_pixels,
            convolution_function_tolerance=tolerance,
        )
        np.testing.assert_array_equal(np.isnan(found), np.isnan(exact))
        error = relative_error(found, exact)
        assert error.max() < 2 * tolerance, error
        # Stokes I is the brightest polarization everywhere.
        np.testing.assert_allclose(
            products["gridded_model_flux"][0, 0],
            model[: model.size - n_dft_pixels].sum(),
            rtol=1e-9,
        )


def test_listed_point_sources_do_not_go_through_the_degridder(
    mosaic_of_extended_emission,
):
    basis, ps_xdt, img_xds, antenna_responses = mosaic_of_extended_emission
    with_list = img_xds.copy()
    with_list["SKY_MODEL"] = img_xds.SKY_MODEL.copy(deep=True)
    with_list.attrs["data_groups"]["residual"] = {"sky": "SKY_MODEL"}
    with_list.SKY_MODEL.attrs["sky_convention"] = "flat_noise"
    make_point_source_list(with_list, 4)
    sources = PointSources(
        np.array([(3.0, 0.2, -0.3, 0.1), (0.5, -0.1, 0.0, -0.1)]),
        np.array([[0.4, 1.241], [0.42, 1.236]])
        * [1, 1 if basis == "circular" else -0.9],
    )
    set_point_sources_of_channel(with_list, (0, 0), sources)
    only_the_list = with_list.copy()
    only_the_list["SKY_MODEL"] = 0.0 * img_xds.SKY_MODEL
    visibilities, records = [], []
    with_degridder = {"n_dft_pixels": 0, "convolution_function_tolerance": 1e-2}
    for image, params in (
        (img_xds, with_degridder),
        (with_list, with_degridder),
        (only_the_list, {"predict": "dft"}),
    ):
        products = dict(antenna_responses)
        visibilities += predict((basis, ps_xdt, image, None), products, **params)
        records.append(products.get("gridded_model_flux"))
    without, both, listed = visibilities
    assert np.nanmax(np.abs(listed)) > 1.0
    np.testing.assert_allclose(both - without, listed, rtol=0.0, atol=1e-10)
    np.testing.assert_array_equal(records[0], records[1])


def test_an_error_of_the_table_is_measured_and_gives_one_warning(
    mosaic_of_extended_emission, monkeypatch
):
    """The measurement takes 5 of the 12 times."""
    warnings = []
    monkeypatch.setattr(logger, "warning", warnings.append)
    products = dict(mosaic_of_extended_emission[-1])
    (exact,) = predict(mosaic_of_extended_emission, products, predict="dft")

    def error_of_prediction(factor):
        (found,) = predict(
            mosaic_of_extended_emission,
            products,
            n_dft_pixels=0,
            convolution_function_tolerance=1e-3,
        )
        error = relative_error(found, exact, axis=None)
        measured = products["gridded_prediction_error"].item()
        assert error / factor < measured < factor * error
        return error

    # The interpolation of a table has another error on each uv grid.
    assert error_of_prediction(2.0) < 1e-3 and not warnings

    def make_wrong_table(*args, **kwargs):
        gcf_xds = make_aw_term(*args, **kwargs)
        gcf_xds.A_TERM.values[:] = np.roll(gcf_xds.A_TERM.values, 1, axis=3)
        return gcf_xds

    monkeypatch.setattr(degrid_sky_model, "make_aw_term", make_wrong_table)
    assert error_of_prediction(1.5) > 1e-2
    error_of_prediction(1.5)
    assert len(warnings) == 1
    assert "tables of the beam models" in warnings[0]
    assert "0 arcsec and 0 degrees" in warnings[0] and "n_dft_pixels" in warnings[0]


@pytest.mark.parametrize(
    "beam, primary_beam, message",
    [
        ({}, np.nan, "primary_beam is not finite at 1 of the 61440 pixels with flux"),
        # The beam ends with an edge, whose transform is too wide for a table.
        (
            {"max_rad_1GHz": 0.02},
            0.5,
            "beam model 0 .airy., which ends at 0.006667 rad.*predict='dft'",
        ),
    ],
)
def test_a_refused_call_changes_nothing(
    mosaic_of_extended_emission, beam, primary_beam, message
):
    basis, ps_xdt, img_xds, antenna_responses = mosaic_of_extended_emission
    models = pack_beam_models(
        2 * [{"func": "airy", "dish_diameter": 13.0, "max_rad_1GHz": None, **beam}],
        [field.FREQUENCY],
    )
    response = {**antenna_responses["antenna_responses"]["ms_0"], "beam_models": models}
    products = {"antenna_responses": {"ms_0": response}}
    ps_xdt, img_xds = {"ms_0": ps_xdt["ms_0"].copy(deep=True)}, img_xds.copy(deep=True)
    img_xds.PRIMARY_BEAM.values[..., 100, 100] = primary_beam
    before = ps_xdt["ms_0"].copy(deep=True), img_xds.copy(deep=True)
    observation = basis, ps_xdt, img_xds, None
    with pytest.raises(ValueError, match=message):
        predict(observation, products, predict="gridded", n_dft_pixels=5)
    assert ps_xdt["ms_0"].identical(before[0]) and img_xds.identical(before[1])
    assert list(products) == ["antenna_responses"]


def test_channels_and_correlations_of_several_measurement_sets():
    """The model has other values in each channel of the image, and the third one has no data.
    The second Measurement Set has another order of the correlations, and data in the second
    channel only."""
    tangent_point = (1.0, 0.9)
    mosaics = [
        data.make_mosaic(
            "circular",
            tangent_point,
            [(0.004, 0.0), (-0.003, 0.004)],
            pointing_error=0.0,
            zenith_step=0.0,
            models=field.FIXED_BEAM_MODELS,
            **options,
        )
        for options in (
            {"frequency": (0.98e9, 1.02e9, 1.21e9)},
            {"frequency": (1.19e9,), "order": (3, 1, 0, 2), "seed": 2},
        )
    ]
    ps_xdt = {f"ms_{i}": mosaic.ms_xdt for i, mosaic in enumerate(mosaics)}
    n_l, n_m = 64, 80
    img_xds = data.make_image(tangent_point, n_l, n_m, 2.5e-4, (1.0e9, 1.2e9, 1.4e9))
    img_xds["PRIMARY_BEAM"] = (DIMS, np.full((1, 3, 4, n_l, n_m), 0.5))
    img_xds["SKY_MODEL"] = (DIMS, np.zeros((1, 3, 4, n_l, n_m)), {"type": "sky"})
    img_xds.attrs["data_groups"]["model"] = {
        "sky": "SKY_MODEL",
        "primary_beam": "PRIMARY_BEAM",
    }
    stokes = np.array([1.0, 0.8, 0.9, 0.3, 0.2])[:, None] * [1.0, 0.2, -0.3, 0.1]
    stokes = np.stack([stokes, 0.7 * stokes[[1, 2, 0, 4, 3]]])
    pixels = [(10, 12), (30, 60), (45, 33), (50, 70), (33, 41)]
    for i, (i_l, i_m) in enumerate(pixels):
        img_xds.SKY_MODEL[0, :2, :, i_l, i_m] = 0.5 * stokes[:, i]
    lm = [(img_xds.l.values[i_l], img_xds.m.values[i_m]) for i_l, i_m in pixels]
    img_xds.SKY_MODEL[0, 2, :, 5, 5] = 9.0
    add_tangent_plane_data_group(ps_xdt, img_xds)
    products = {
        "antenna_responses": {
            f"ms_{i}": mosaic.response for i, mosaic in enumerate(mosaics)
        }
    }
    observation = ("circular", ps_xdt, img_xds, products)

    predicted = predict(
        observation, products, n_dft_pixels=3, convolution_function_tolerance=1e-3
    )
    # The second channel of the image has the third of the first Measurement Set.
    for mosaic, found, channels in zip(
        mosaics, predicted, ([0, 0, 1], [1]), strict=True
    ):
        response = data.exact_responses(mosaic, tangent_point, lm)
        of_channel = [np.einsum("...sd,ds", response, x) for x in stokes]
        exact = np.stack([of_channel[c][:, :, f] for f, c in enumerate(channels)], 2)
        error = relative_error(found, exact, axis=(0, 1))
        assert error.max() < 5e-4, error
    # The two faintest pixels.
    flux = np.concatenate([0.5 * stokes[:, 3:].sum(axis=1), np.zeros((1, 4))])
    np.testing.assert_allclose(products["gridded_model_flux"], flux, rtol=1e-12)
    error = products["gridded_prediction_error"]
    assert 0.0 < error[:2].min() and error[:2].max() < 1e-3, error
    # Nothing was measured in the channel without data.
    assert np.isnan(error[2])

    # The direct sum takes all pixels if there are no more than n_dft_pixels.
    assert not products.pop("degridder_had_warning")
    del products["degridder_tables"], products["gridded_prediction_error"]
    exact = predict(observation, products, predict="dft")
    for found, of_ms in zip(
        predict(observation, products, n_dft_pixels=5), exact, strict=True
    ):
        np.testing.assert_array_equal(found, of_ms)
    assert not products.pop("gridded_model_flux").any()
    assert set(products) == {"antenna_responses"}
