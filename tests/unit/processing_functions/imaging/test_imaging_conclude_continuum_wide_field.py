"""The images of a continuum with beam models after its last residual update, against the sky
of exact visibilities.

The celestial pole is in the image, so north has every angle from the axis ``m``. The images are
judged relative to north, and the spectral index by the spectra of the sources.
"""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.imaging_conclude.restore import (
    peaks_at_restoring_beam,
)
from astroviper.processing_functions.imaging.imaging_conclude.spectral_index import (
    spectral_index_from_taylor_terms,
)
from astroviper.processing_functions.imaging.imaging_conclude_continuum_wide_field import (
    imaging_conclude_continuum_wide_field,
)
from astroviper.processing_functions.imaging.imaging_setup.fit_point_spread_function_continuum import (
    point_spread_function_gaussian_fit_continuum,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    normalization_at_restoring_beam,
    taylor_factor,
    taylor_term_noise,
    turn_taylor_residual,
)
from astroviper.processing_functions.imaging.normalization.taylor_terms_of_sky import (
    taylor_terms_of_sky,
)
from astroviper.processing_functions.imaging.normalization.weight_matrix import (
    values_at_points,
)
from tests.unit.processing_functions.imaging import exact_small_continuum as continuum
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging.test_model_update_continuum_wide_field import (
    SOURCES,
    boxes,
)

CENTER = (1.0, np.pi / 2 - 1.6 * field.ARCMIN)  # rad
FREQUENCY = np.array(continuum.WIDE_BAND)
RATIO = FREQUENCY / continuum.REFERENCE_FREQUENCY
# Of the five sources, whose spectra are power laws: the first three are where the image has a
# spectral index.
ALPHA = np.array([-0.7, -0.4, 0.6, -0.9, 0.3])
RESTORED = {"SKY_RESTORED_FLAT_NOISE": True, "SKY_RESTORED_FLAT_SKY": False}


def image_of(sources, n_terms=3, n_time=6, array=None, weighting=None, **geometry):
    """The image of these sources after the setup and the fit of the beam. ``array`` are other
    arguments of :func:`.exact_small_field.observe`."""
    geometry = {"center": CENTER, **(geometry or continuum.WIDE_FIELD)}
    ms_xdt = continuum.observe(
        FREQUENCY,
        sources,
        models=continuum.SCALING_BEAM_MODELS,
        n_time=n_time,
        **(array or {}),
        **geometry,
    )
    img_xds, prepared = continuum.prepare(
        [ms_xdt],
        continuum.image_params(n_terms, FREQUENCY, **geometry),
        beam_models=[
            field.beam_dataset(model, "circular", np.inf)
            for model in continuum.SCALING_BEAM_MODELS
        ],
        weighting=weighting,
    )
    point_spread_function_gaussian_fit_continuum(img_xds)
    return img_xds, prepared


def as_taylor_terms(flux):
    """The coefficients ``[taylor_term, ...]`` of the polynomial through ``flux``
    ``[channel, ...]``."""
    vandermonde = np.vander(RATIO - 1.0, len(RATIO), increasing=True)
    return np.linalg.solve(vandermonde, flux.reshape(len(RATIO), -1)).reshape(
        flux.shape
    )


def places(img_xds, prepared, sources):
    """The pixels of the sources, their ``l`` and ``m``, the factor ``L`` and the weights of
    the channels there."""
    normalization = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    pixels = tuple(np.array([pixel for pixel, _ in sources]).T)
    axes = img_xds.l.values[pixels[0]], img_xds.m.values[pixels[1]]
    weight = values_at_points(normalization.TAYLOR_FIT_WEIGHT, *axes)
    return pixels, axes, taylor_factor(normalization, *axes)[0], weight


def errors(img_xds, sources, where):
    """The largest error of each restored term ``[taylor_term]`` in all Stokes parameters, in
    parts of the brightest source, for both restored images. ``where`` is the image of the
    pixels that are judged, or one for each term. NaN is not judged."""
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    where = np.broadcast_to(where, img_xds.SKY_MODEL.values[0, :, 0].shape)[:, None]
    result = {}
    for name, with_primary_beam in RESTORED.items():
        truth = continuum.true_restored_terms(img_xds, sources, with_primary_beam)
        error = np.where(where, np.abs(img_xds[name].values[0] - truth), 0.0)
        result[name] = np.nanmax(error, axis=(1, 2, 3))
        result[name] /= continuum.brightest_source(primary_beam, sources)
    return result


def test_polynomials_in_frequency_with_the_pole_inside():
    """The spectra have as many Taylor terms as the image, so the restored terms are right to
    the last digits of the imaging cycles, in both restored images."""
    img_xds, prepared = image_of(SOURCES)
    sky_xds, _ = continuum.clean(img_xds, prepared, clean_mask=boxes())
    assert len(sky_xds.pixel) == len(SOURCES)
    products = prepared["config"]["setup_products"]
    timing_df = imaging_conclude_continuum_wide_field(
        img_xds, products, sky_xds, restoration_output="both"
    )
    assert timing_df.shape[0] == 1 and (timing_df.values >= 0).all()
    assert set(timing_df) == {
        "T_restore",
        "T_correct_sky_by_primary_beam",
        "T_spectral_index",
        "T_install_model",
        "T_polarization_to_north",
    }
    assert img_xds.attrs["imager"] == "continuum_mvc_wide_field"
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    for error in errors(img_xds, SOURCES, primary_beam > 0.1).values():
        assert (error < [1e-6, 1e-5, 3e-5]).all()

    # The model has the primary beam, and north at its own pixel.
    model = np.zeros(img_xds.SKY_MODEL.shape[1:])
    for pixel, terms in SOURCES:
        image = continuum.true_restored_terms(img_xds, [(pixel, terms)])
        model[(..., *pixel)] = image[(..., *pixel)]
    error = np.abs(img_xds.SKY_MODEL.values[0] - model).max(axis=(1, 2, 3))
    assert (error < [1e-6, 1e-5, 3e-5]).all()

    # Only the first three sources have three good terms, and an index.
    pixels, _, factor, weight = places(img_xds, prepared, SOURCES)
    count = img_xds.N_TAYLOR_TERMS.values[0, 0][pixels]
    assert count.tolist() == [3, 3, 3, 1, 0]
    true = np.array([terms for _, terms in SOURCES])[:, :, 0].T
    alpha, _, beta = spectral_index_from_taylor_terms(
        true,
        factor,
        weight,
        None,
        FREQUENCY,
        continuum.REFERENCE_FREQUENCY,
        "frequency",
    )
    for name, expected, least in (("ALPHA", alpha, 2), ("BETA", beta, 3)):
        expected = np.where(count >= least, expected, np.nan)
        found = img_xds[name].values[0, :, *pixels].T
        np.testing.assert_allclose(found[0], expected, atol=1e-4)
        assert np.isnan(found[1:]).all()
    flat_sky = img_xds.SKY_RESTORED_FLAT_SKY.values[0, :, 0][(slice(None), *pixels)]
    good = np.arange(3)[:, None] < count
    np.testing.assert_array_equal(np.isfinite(flat_sky), good)


def test_power_laws_in_whole_imaging_cycles():
    """What three terms cannot describe of a spectrum stays in the residual image, with its
    sidelobes. The restored terms are nevertheless those of the known sky, as good as with a
    sky model that has these terms. Where a term does not count, both are much worse."""
    powers = np.log(RATIO)[:, None] * ALPHA
    flux = np.array([terms[0] for _, terms in SOURCES]) * np.exp(powers)[..., None]
    terms = np.moveaxis(as_taylor_terms(flux), 1, 0)
    pixels = [pixel for pixel, _ in SOURCES]
    img_xds, prepared = image_of(list(zip(pixels, terms, strict=True)))
    products = prepared["config"]["setup_products"]
    where, axes, _, _ = places(img_xds, prepared, SOURCES)
    true = taylor_terms_of_sky(
        np.moveaxis(flux, 1, 0),
        *axes,
        prepared["weight_sums_xds"],
        products["taylor_normalization_xds"],
    )
    sources = list(zip(pixels, true, strict=True))
    perfect_xds = img_xds.copy()
    perfect_xds.attrs = {**img_xds.attrs}
    known_sky_xds = continuum.sky(img_xds, sources)
    continuum.add_residual(perfect_xds, prepared, known_sky_xds)

    # Real spectra need a threshold above what the terms cannot describe.
    sky_xds, result = continuum.clean(
        img_xds, prepared, {"threshold": 3e-4}, clean_mask=boxes()
    )
    assert "threshold" in result["stopdesc"]
    for image_xds, of_image in ((img_xds, sky_xds), (perfect_xds, known_sky_xds)):
        imaging_conclude_continuum_wide_field(
            image_xds, products, of_image, restoration_output="both"
        )
    count = img_xds.N_TAYLOR_TERMS.values[0, 0]
    name = "SKY_RESTORED_FLAT_NOISE"
    term_counts = count > np.arange(3)[:, None, None]
    error = errors(img_xds, sources, term_counts)[name]
    assert (error < [1e-3, 6e-3, 3e-2]).all()
    in_the_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0] > 0.1
    error, of_perfect_model = (
        errors(image_xds, sources, in_the_beam)[name]
        for image_xds in (img_xds, perfect_xds)
    )
    assert (error < 1.2 * of_perfect_model).all()

    has_index = count[where] >= 2
    assert has_index.tolist() == [True, True, True, False, False]
    alpha, beta = (img_xds[name].values[0, 0][where] for name in ("ALPHA", "BETA"))
    np.testing.assert_allclose(alpha, np.where(has_index, ALPHA, np.nan), atol=0.003)
    np.testing.assert_allclose(beta[:2], 0.0, atol=0.005)


@pytest.mark.parametrize(
    "ground, robust", [(field.spiral(), None), (field.three_arms(), 0.0)]
)
def test_flux_in_the_residual_with_a_larger_beam(ground, robust):
    """A source that the sky model does not have. The convolution takes more of its peak in the
    high channels, whose point spread functions are small, but its Taylor terms and its index
    stay. The baselines are three times as long as in the other tests, so that the primary beam
    is nearly the same in the restoring beam."""
    geometry = continuum.WIDE_FIELD | {"cell": continuum.WIDE_FIELD["cell"] / 3.0}
    pixel, index = (58, 44), -0.7
    flux = RATIO[:, None] ** index * np.array([1.0, 0.1, -0.05, 0.0])
    beam_model_map = np.arange(len(ground)) % len(continuum.SCALING_BEAM_MODELS)
    img_xds, prepared = image_of(
        [(pixel, as_taylor_terms(flux))],
        array={"ground": 3.0 * ground, "beam_model_map": beam_model_map},
        weighting=robust is not None and {"weighting": "briggs", "robust": robust},
        **geometry,
    )
    continuum.add_residual(img_xds, prepared)
    beam = img_xds.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values.reshape(-1, 3)[0]
    without, *found = (img_xds.copy(deep=True) for _ in range(4))
    for image, larger in zip((without, *found), (None, 1.0, 1.3, 2.2), strict=True):
        imaging_conclude_continuum_wide_field(
            image,
            prepared["config"]["setup_products"],
            None,
            restoring_beam=larger and beam * [larger, larger, 1.0],
            restoration_output="both",
        )
    xr.testing.assert_equal(found[0], without)
    for image in found:
        assert image.ALPHA.values[(0, 0, *pixel)] == pytest.approx(index, abs=0.005)
        for name in RESTORED:
            terms, expected = (
                one[name].values[(0, 0, slice(None), *pixel)]
                for one in (image, without)
            )
            np.testing.assert_allclose(terms, expected, atol=2e-3)


def test_noise_alone():
    """Four times other noise in the visibilities: the restored terms have the noise that the
    normalization says, also with a larger beam, and no pixel gets a spectral index."""
    img_xds, prepared = image_of([((50, 43), np.zeros((1, 4)))])
    products = prepared["config"]["setup_products"]
    normalization = products["taylor_normalization_xds"]
    beam = img_xds.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values.reshape(-1, 3)[0]
    larger = beam * [1.6, 1.6, 1.0]
    peaks = peaks_at_restoring_beam(
        img_xds.POINT_SPREAD_FUNCTION[0, :, 0],
        beam,
        larger,
        continuum.WIDE_FIELD["cell"],
    )
    restored_at = (
        (None, normalization),
        (larger, normalization_at_restoring_beam(normalization, peaks)),
    )
    axes = np.meshgrid(img_xds.l.values, img_xds.m.values, indexing="ij")
    term_counts = img_xds.N_TAYLOR_TERMS.values[0, 0] > np.arange(3)[:, None, None]
    rng = np.random.default_rng(11)
    draws = []
    for _ in range(4):
        for ps_xdt, _ in prepared["channels"]:
            for ms_xdt in ps_xdt.values():
                real, imaginary = rng.normal(size=(2, *ms_xdt.VISIBILITY.shape))
                ms_xdt.VISIBILITY.values[...] = real + 1j * imaginary
                ms_xdt.VISIBILITY.values[...] *= ms_xdt.WEIGHT.values**-0.5
        draw_xds = img_xds.copy()
        continuum.add_residual(draw_xds, prepared)
        for restoring_beam, of_beam in restored_at:
            image = draw_xds.copy(deep=True)
            imaging_conclude_continuum_wide_field(
                image, products, None, restoring_beam=restoring_beam
            )
            for name in ("ALPHA", "ALPHA_ERROR", "BETA"):
                assert np.isnan(image[name]).all()
            noise = taylor_term_noise(of_beam, *(axis.ravel() for axis in axes))
            restored = image.SKY_RESTORED_FLAT_NOISE.values[0, :, 0]
            draws.append(restored / noise.reshape(restored.shape))
    draws = np.reshape(draws, (4, 2, *restored.shape))
    for of_term, counts in zip(np.moveaxis(draws, 2, 0), term_counts, strict=True):
        assert counts.sum() > 1000
        np.testing.assert_allclose(of_term[..., counts].std(axis=(0, 2)), 1.0, atol=0.1)


@pytest.fixture(scope="module")
def small():
    """A small field with a source beside the pole, after a residual update of a sky model that
    has only a part of it."""
    geometry = {"image_size": tuple(field.IMAGE_SIZE), "cell": field.CELL}
    img_xds, prepared = image_of(continuum.SOURCES[:1], 2, 3, **geometry)
    sky_xds = continuum.sky(img_xds, continuum.SOURCES[:1])
    sky_xds["SKY"] = 0.7 * sky_xds.SKY
    continuum.add_residual(img_xds, prepared, sky_xds)
    return img_xds, prepared["config"]["setup_products"], sky_xds


@pytest.mark.parametrize("has_model", [True, False])
@pytest.mark.parametrize("orthonormal", [True, False])
def test_images_without_restoration(small, has_model, orthonormal):
    """The residual gets its moments back, and Q and U of the residual and of the model are
    turned to north once. A run without a model update has no sky model."""
    img_xds, products, sky_xds = small
    img_xds = img_xds.copy(deep=True)
    moments = img_xds.SKY_RESIDUAL.values[0].copy()
    if orthonormal:
        turn_taylor_residual(img_xds, products["taylor_normalization_xds"], True)
    names = set(img_xds.data_vars) - {"SKY_RESIDUAL_ORTHONORMAL"}
    timing_df = imaging_conclude_continuum_wide_field(
        img_xds, products, sky_xds if has_model else None, restore=False
    )
    assert set(timing_df) == {"T_install_model", "T_polarization_to_north"}
    assert set(img_xds.data_vars) == names | {"SKY_RESIDUAL", "SKY_MODEL"}
    assert img_xds.attrs["imager"] == "continuum_mvc_wide_field"

    model = np.zeros_like(moments)
    if has_model:
        pixel = continuum.SOURCES[0][0]
        primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0][pixel]
        model[(..., *pixel)] = sky_xds.SKY.values[0] * primary_beam
    turn = np.exp(2j * field.angle_of_axis_m(CENTER))
    for name, expected in (("SKY_RESIDUAL", moments), ("SKY_MODEL", model)):
        linear = (expected[:, 1] + 1j * expected[:, 2]) * turn
        expected[:, 1], expected[:, 2] = linear.real, linear.imag
        np.testing.assert_allclose(img_xds[name].values[0], expected, atol=1e-13)


@pytest.mark.parametrize("larger", [None, 1.5])
def test_stokes_parameters_one_after_the_other(small, larger):
    """I, then V, then Q with U, as it needs less memory: every bit is that of one call, and
    the image that they are parts of stays as it is."""
    img_xds, products, sky_xds = small
    beam = img_xds.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values.reshape(-1, 3)[0]
    restoring_beam = larger and beam * [larger, larger, 1.0]
    whole_xds = img_xds.copy(deep=True)
    parts = [whole_xds.sel(polarization=list(stokes)) for stokes in ("I", "V", "QU")]
    for part_xds in (*parts, whole_xds):
        assert whole_xds.identical(img_xds)
        imaging_conclude_continuum_wide_field(
            part_xds,
            products,
            sky_xds,
            restoration_output="both",
            restoring_beam=restoring_beam,
        )
    images = [
        name
        for name, variable in whole_xds.data_vars.items()
        if {"polarization", "l", "m"} <= set(variable.dims)
    ]
    assert {"SKY_RESTORED_FLAT_SKY", "SKY_MODEL", "ALPHA"} < set(images)
    for part_xds in parts:
        for name in images:
            expected = whole_xds[name].sel(polarization=part_xds.polarization)
            np.testing.assert_array_equal(part_xds[name], expected, strict=True)


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"imager": "continuum_mvc_single_field"}, ValueError, "has no beam models"),
        ({"imager": "continuum_mvc"}, ValueError, "continuum_mvc"),
        ({"restoration_output": "flat"}, ValueError, "restoration_output"),
        ({"fft_backend": "fftw"}, ValueError, "fftw"),
        ({"primary_beam_limit": 1.5}, ValueError, "primary_beam_limit"),
        (
            {"restore": False, "restoring_beam": [1e-3, 1e-3, 0.0]},
            ValueError,
            "restore",
        ),
        ({"setup_products": {}}, KeyError, "taylor_normalization_xds"),
    ],
)
def test_refused_calls_change_nothing(small, options, error, message):
    img_xds, products, sky_xds = small
    before = img_xds.copy(deep=True)
    arguments = {"setup_products": products, "sky_xds": sky_xds, **options}
    with pytest.raises(error, match=message):
        imaging_conclude_continuum_wide_field(img_xds, **arguments)
    assert img_xds.identical(before)


def test_q_and_u_are_concluded_together(small):
    """The turn to north needs both. Only an image of data without U can have Q alone."""
    img_xds, products, sky_xds = small
    for stokes in (["Q"], ["I", "U"]):
        part_xds = img_xds.sel(polarization=stokes)
        before = part_xds.copy(deep=True)
        with pytest.raises(ValueError, match="needs both of them in one image"):
            imaging_conclude_continuum_wide_field(part_xds, products, sky_xds)
        assert part_xds.identical(before)

    stokes = ["I", "Q"]
    normalization = products["taylor_normalization_xds"].sel(polarization=stokes)
    part_xds = img_xds.sel(polarization=stokes)
    imaging_conclude_continuum_wide_field(
        part_xds, {"taylor_normalization_xds": normalization}, sky_xds
    )
    assert part_xds.SKY_RESTORED_FLAT_NOISE.polarization.values.tolist() == stokes


def test_a_second_call_is_refused(small):
    """It would turn Q and U again. An image store has the data groups of all its images from
    the start, so the group of the model alone is no sign of an earlier call."""
    img_xds, products, sky_xds = small
    img_xds = img_xds.copy()
    img_xds.attrs["data_groups"] = {
        **img_xds.attrs["data_groups"],
        "model": {"sky": "SKY_MODEL"},
    }
    imaging_conclude_continuum_wide_field(img_xds, products, sky_xds, restore=False)
    before = img_xds.copy(deep=True)
    with pytest.raises(ValueError, match="turn Q and U to north again"):
        imaging_conclude_continuum_wide_field(img_xds, products, sky_xds)
    assert img_xds.identical(before)


def test_an_image_without_a_product_of_the_setup_is_refused(small):
    """Only a larger beam needs the point spread functions, and then all their orders."""
    img_xds, products, sky_xds = small
    larger_beam = {"restoring_beam": [1e-3, 1e-3, 0.0]}
    for role, options in (
        ("n_taylor_terms", {}),
        ("beam_fit_params_point_spread_function", {}),
        ("point_spread_function", larger_beam),
    ):
        other_xds = img_xds.copy(deep=True)
        del other_xds.attrs["data_groups"]["residual"][role]
        before = other_xds.copy(deep=True)
        with pytest.raises(KeyError, match=role):
            imaging_conclude_continuum_wide_field(
                other_xds, products, sky_xds, **options
            )
        assert other_xds.identical(before)
    imaging_conclude_continuum_wide_field(other_xds, products, sky_xds)

    other_xds = img_xds.isel(psf_taylor_order=[0, 1])
    before = other_xds.copy(deep=True)
    with pytest.raises(ValueError, match="needs all 3 Taylor orders .* got 2"):
        imaging_conclude_continuum_wide_field(
            other_xds, products, sky_xds, **larger_beam
        )
    assert other_xds.identical(before)
