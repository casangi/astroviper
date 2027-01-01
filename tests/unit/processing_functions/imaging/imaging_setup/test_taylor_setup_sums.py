"""The products of the setup that the cycles do not change, against direct sums, exact
visibilities and the products of a cube."""

import functools

import numpy as np
import pytest
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
from astroviper.processing_functions.imaging.imaging_setup import wide_field_products
from astroviper.processing_functions.imaging.imaging_setup.taylor_setup_sums import (
    WEIGHT_SUMS,
    add_taylor_setup_sums,
    make_taylor_setup_sums,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    count_taylor_terms,
    make_taylor_normalization,
    make_taylor_residual,
    principal_taylor_residual,
)
from astroviper.processing_functions.imaging.normalization.weight_matrix import (
    make_weight_sums,
)
from tests.unit.processing_functions.imaging import exact_small_continuum as continuum
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging.exact_small_continuum import (
    DATA_FREQUENCY,
    IMAGE_FREQUENCY,
)
from tests.unit.processing_functions.imaging.normalization.test_taylor_normalization import (
    BAND,
    REFERENCE_FREQUENCY,
    _normalization,
    _sums,
)


def test_the_point_spread_function_of_each_order_is_a_direct_sum():
    """``sum_j x_j^k W_j B_j / sum_j W_j``, times ``n`` for this gridder."""
    ms_xdt = continuum.observe(DATA_FREQUENCY, continuum.SOURCES[:1], n_time=3)
    img_xds, prepared = continuum.prepare(
        [ms_xdt], continuum.image_params(2, IMAGE_FREQUENCY)
    )
    l, m = np.meshgrid(img_xds.l, img_xds.m, indexing="ij")  # noqa: E741
    n = np.sqrt(1.0 - l**2 - m**2)
    total, expected = 0.0, np.zeros((3, *l.shape))
    for ps_xdt, _ in prepared["channels"]:
        (ms_xdt,) = ps_xdt.values()
        weight = ms_xdt.WEIGHT_IMAGING.values[..., 0]
        frequency = ms_xdt.frequency.values
        u, v, w = np.moveaxis(ms_xdt.UVW.values[:, :, None], -1, 0) * (
            frequency / SPEED_OF_LIGHT
        )
        phase = np.multiply.outer(u, l) + np.multiply.outer(v, m)
        phase += np.multiply.outer(w, n - 1.0)
        image = np.tensordot(weight, np.cos(2 * np.pi * phase), axes=3) * n
        x = continuum.taylor_variable(np.average(frequency, weights=weight.sum((0, 1))))
        expected += x ** np.arange(3)[:, None, None] * image
        total += weight.sum()
    found = img_xds.POINT_SPREAD_FUNCTION
    assert found.dims == ("time", "psf_taylor_order", "polarization", "l", "m")
    of_channel = field.empty_image("IQUV")
    for axis in ("time", "l", "m"):
        assert of_channel[axis].attrs
        assert found[axis].attrs == of_channel[axis].attrs
    for of_polarization in np.moveaxis(found.values[0], 1, 0):
        np.testing.assert_allclose(of_polarization, expected / total, atol=1e-13)


def test_the_primary_beam_is_the_part_of_a_source_in_its_residual():
    """The beams end at 5 arcmin at 3 GHz, at a smaller radius in the last image channel. The
    sources without polarization are alone in the field. In the first residual a source is
    seen with the primary beam, up to its leakage into the other Stokes parameters."""
    end = 5 * field.ARCMIN
    exact_models = [field.beam_model(seed, end) for seed in (1, 2)]
    beam_models = [field.beam_dataset(model, "circular") for model in field.BEAM_MODELS]
    params = continuum.image_params(1, IMAGE_FREQUENCY)
    # At 2.4, 4.2 and 5.7 arcmin: in all, two and one of the image channels.
    for pixel in ((21, 25), (34, 40), (41, 32)):
        source = ((pixel, ((1.0, 0.0, 0.0, 0.0),)),)
        ms_xdt = continuum.observe(
            DATA_FREQUENCY, source, n_time=3, models=exact_models
        )
        img_xds, prepared = continuum.prepare(
            [ms_xdt],
            params,
            beam_models=beam_models,
            beam_params={"beyond_valid_radius": "zero"},
            n_tasks=2,
        )
        sums = continuum.update_residual(prepared)
        make_taylor_residual(
            sums, prepared["config"]["setup_products"]["taylor_normalization_xds"]
        )
        found = sums.SKY_RESIDUAL.values[0, 0, 0][pixel]
        primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
        assert abs(found - primary_beam[pixel]) < 5e-3
    # No image channel sees the corner.
    assert np.all(img_xds.PRIMARY_BEAM.values[..., 0, 0] == 0.0)
    assert np.all(img_xds.N_TAYLOR_TERMS.values == (primary_beam >= 0.05))


@pytest.mark.parametrize(
    "gridder, kernel_params",
    [
        ("w_projection", None),
        ("aw_projection", None),
        ("aw_projection", {"mueller_selection": list(range(16))}),
    ],
)
def test_one_image_channel_has_the_primary_beam_of_a_cube(
    gridder, kernel_params, monkeypatch
):
    """The beams end at 5 arcmin. A cube takes the raster that its frequency needs, a
    continuum image the one of its whole band: the first comparison has the same raster, the
    second one shows what the rasters change."""
    ms_xdt = field.observe(n_time=3, sources=field.SOURCES[:1])
    beam_models = [
        field.beam_dataset(model, "circular", 5 * field.ARCMIN)
        for model in continuum.FIXED_BEAM_MODELS
    ]
    img_xds, prepared = continuum.prepare(
        [ms_xdt],
        continuum.image_params(1, [field.FREQUENCY]),
        beam_models=beam_models,
        beam_params={"beyond_valid_radius": "zero"},
        gridder=gridder,
        gridding_kernel_params=kernel_params,
    )
    ((ps_xdt, _),) = prepared["channels"]
    primary_beam = img_xds.PRIMARY_BEAM
    assert np.count_nonzero(primary_beam == 0.0) > 100
    for raster, limit in (({"raster_frequency": field.FREQUENCY}, 2e-7), ({}, 3e-6)):
        monkeypatch.setattr(
            wide_field_products,
            "make_weight_sums",
            functools.partial(make_weight_sums, **raster),
        )
        cube_xds = field.empty_image(ms_xdt.polarization.values)
        cube_xds.attrs["data_groups"] = {"residual": {}}
        wide_field_products.make_wide_field_products(
            ps_xdt,
            cube_xds,
            beam_models,
            {"beyond_valid_radius": "zero"},
            "base",
            gridder=gridder,
            gridding_kernel_params=kernel_params,
            fft_padding=1.2,
        )
        np.testing.assert_allclose(
            primary_beam.values, cube_xds.PRIMARY_BEAM.values, rtol=0, atol=limit
        )
    assert primary_beam.attrs == cube_xds.PRIMARY_BEAM.attrs


def _terms_by_noise(img_xds, prepared):
    """The number of good Taylor terms without a rule for the ends of the beams."""
    normalization = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    return count_taylor_terms(
        normalization, img_xds, img_xds.PRIMARY_BEAM.values[0, 0, 0], 0.05
    )


@pytest.mark.parametrize("pixel, n_good", [((3, 9), 2), ((11, 40), 1), ((4, 2), 0)])
def test_terms_that_the_ends_of_the_beams_make_wrong_do_not_count(
    pixel, n_good, caplog
):
    """A source that is not cleaned. The beams of a part of the antennas end at 9 per cent of
    their power, so that in the last image channel few baselines see the outer part of the
    image. By the noise both terms are good at all three places."""
    geometry = {"image_size": (16, 44), "cell": 0.6 * field.ARCMIN}
    first, second = continuum.SCALING_BEAM_MODELS
    beams = {**first, "max_radius_1ghz": 36 * field.ARCMIN}, second
    flux = np.array([1.0, -0.7])
    source = pixel, flux[:, None] * [1.0, 0.0, 0.0, 0.0]
    ms_xdt = continuum.observe(
        IMAGE_FREQUENCY, [source], n_time=2, models=beams, **geometry
    )
    img_xds, prepared = continuum.prepare(
        [ms_xdt],
        continuum.image_params(2, IMAGE_FREQUENCY, **geometry),
        beam_models=[
            field.beam_dataset(first, "circular", 12 * field.ARCMIN),
            field.beam_dataset(second, "circular", np.inf),
        ],
        beam_params={"beyond_valid_radius": "zero"},
    )
    continuum.add_residual(img_xds, prepared)
    terms = principal_taylor_residual(
        img_xds.SKY_RESIDUAL.values[0].copy(),
        img_xds.l.values,
        img_xds.m.values,
        prepared["config"]["setup_products"]["taylor_normalization_xds"],
        from_moments=True,
    )
    terms = (
        terms[(slice(None), 0, *pixel)] / img_xds.PRIMARY_BEAM[0, 0, 0].values[pixel]
    )
    assert ((abs(terms - flux) < 0.05) == (np.arange(2) < n_good)).all()
    n_terms = img_xds.N_TAYLOR_TERMS.values[0]
    assert n_terms[(slice(None), *pixel)].tolist() == [n_good] * 4
    by_noise = _terms_by_noise(img_xds, prepared)
    assert by_noise[pixel] == 2

    (warning,) = img_xds.attrs["taylor_terms"]["warnings"]
    n_pixel = np.count_nonzero(n_terms[0] < by_noise)
    assert warning.startswith(
        f"In {n_pixel} pixels not all channels see the sky, because beam models end: "
        "number 0 at 9.35 arcmin from the pointing at 3.85 GHz."
    )
    assert warning in caplog.text
    assert "beam_ends" not in img_xds.attrs


def test_the_ends_of_a_default_beam_change_no_number_of_terms():
    """The antennas hardly see anything there."""
    geometry = {"image_size": (16, 44), "cell": 0.9 * field.ARCMIN}
    ms_xdt = continuum.observe(IMAGE_FREQUENCY, (), n_time=1, **geometry)
    img_xds, prepared = continuum.prepare(
        [ms_xdt],
        continuum.image_params(2, IMAGE_FREQUENCY, **geometry),
        beam_models=[airy_disk_model("vla_nvss", func="casa_airy")] * 2,
    )
    by_noise = _terms_by_noise(img_xds, prepared)
    assert np.unique(by_noise).tolist() == [0, 1, 2]
    assert (img_xds.N_TAYLOR_TERMS == by_noise).all()
    assert img_xds.attrs["taylor_terms"]["warnings"] == []


def test_flags_on_one_side_of_the_image_channels():
    """The Taylor variable, the matrices and the images are those of data that do not have
    these channels: they belong to the mean frequency of the data, not to the centre of the
    image channel."""
    ms_xdt = continuum.observe(DATA_FREQUENCY, continuum.SOURCES[:1], n_time=2)
    is_used = np.isin(DATA_FREQUENCY, (2.16e9, 3.0e9, 3.9e9))
    of_channels = ms_xdt.isel(frequency=is_used)
    ms_xdt.FLAG.values[:, :, ~is_used] = True
    params = continuum.image_params(2, IMAGE_FREQUENCY)
    (img_xds, prepared), (expected_xds, expected) = (
        continuum.prepare([data], params) for data in (ms_xdt, of_channels)
    )
    normalization, of_used = (
        products["config"]["setup_products"]["taylor_normalization_xds"]
        for products in (prepared, expected)
    )
    np.testing.assert_allclose(normalization.MEAN_FREQUENCY, [2.16e9, 3.0e9, 3.9e9])
    for found_xds, reference in ((normalization, of_used), (img_xds, expected_xds)):
        for name, values in reference.data_vars.items():
            scale = np.abs(values).max().item()
            np.testing.assert_allclose(
                found_xds[name], values, rtol=0, atol=1e-12 * scale, err_msg=name
            )


def test_one_density_for_the_band_needs_imaging_weights_in_the_data():
    """The setup sees one image channel at a time and cannot make them. It takes those that
    are there as they are."""
    params = continuum.image_params(1, IMAGE_FREQUENCY)
    weighting = {"weighting": "uniform", "weighting_scope": "global"}
    ms_xdt = continuum.observe(DATA_FREQUENCY, continuum.SOURCES[:1], n_time=1)
    with pytest.raises(ValueError, match="must have imaging weights before the setup"):
        continuum.prepare([ms_xdt], params, weighting=weighting)
    of_samples = np.random.default_rng(3).uniform(1, 2, ms_xdt.WEIGHT.shape[:3])
    ms_xdt["WEIGHT_IMAGING"] = (0 * ms_xdt.WEIGHT) + of_samples[..., None]
    ms_xdt.attrs["data_groups"]["base"]["weight_imaging"] = "WEIGHT_IMAGING"
    _, prepared = continuum.prepare([ms_xdt], params, weighting=weighting)
    normalization = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    np.testing.assert_allclose(
        normalization.SUM_OF_WEIGHTS.values, of_samples.sum(), rtol=1e-12
    )


@pytest.mark.parametrize(
    "has_imaging_weights, message",
    [
        # A sample without one of its correlations gets no imaging weight.
        (False, "no selected channel has positive effective imaging weight"),
        (True, "Each correlation must have data in the band"),
    ],
)
def test_a_correlation_without_data_is_refused(has_imaging_weights, message):
    ms_xdt = continuum.observe(DATA_FREQUENCY[3:], continuum.SOURCES[:1], n_time=1)
    ms_xdt.FLAG.values[..., 1] = True
    if has_imaging_weights:
        ms_xdt["WEIGHT_IMAGING"] = ms_xdt.WEIGHT.copy()
        ms_xdt.attrs["data_groups"]["base"]["weight_imaging"] = "WEIGHT_IMAGING"
    with pytest.raises(ValueError, match=message):
        continuum.prepare([ms_xdt], continuum.image_params(2, IMAGE_FREQUENCY[1:]))


def _empty_setup_sums():
    """The sums before the first image channel, the weights of all channels and an image."""
    weight_sums_xds = _sums()
    img_xds = field.empty_image("IQUV", frequency=(BAND[1],))
    sums_xds = make_taylor_setup_sums(
        weight_sums_xds,
        img_xds,
        BAND,
        2,
        REFERENCE_FREQUENCY,
        n_power=1,
        applies_beam=True,
        taylor_variable="log_frequency",
    )
    return sums_xds, weight_sums_xds, img_xds


def test_the_sums_tell_the_taylor_terms_of_the_setup():
    """Another variable or reference frequency would give the residual of another sky, and a
    gridder that applies the beams needs another normalization."""
    sums_xds, weight_sums_xds, _ = _empty_setup_sums()
    for name in WEIGHT_SUMS:
        sums_xds[name].values[:] = weight_sums_xds[name].values
    expected = _normalization(
        weight_sums_xds,
        REFERENCE_FREQUENCY,
        2,
        n_power=1,
        applies_beam=True,
        taylor_variable="log_frequency",
    )
    xr.testing.assert_identical(make_taylor_normalization(sums_xds), expected)


@pytest.mark.parametrize("name", ["frequency", "l_raster"])
def test_an_image_channel_that_does_not_fit_is_refused(name):
    """A channel that the image does not have, or another raster."""
    sums_xds, weight_sums_xds, img_xds = _empty_setup_sums()
    of_channel = weight_sums_xds.isel(frequency=[1])
    if name == "frequency":
        img_xds = img_xds.assign_coords(frequency=[1.01 * BAND[1]])
    else:
        of_channel = of_channel.assign_coords(l_raster=1.01 * of_channel.l_raster)
    with pytest.raises(ValueError, match="must have the image channel and the raster"):
        add_taylor_setup_sums(sums_xds, of_channel, {}, img_xds, {}, "base")
