"""The stop test and the model update of a continuum image with beam models, in whole imaging
cycles on exact visibilities.

The skies are polynomials in frequency, so nothing keeps the residual from going to zero, and
an image is judged by the restored terms of the known sky and by its component pixels.
"""

import copy

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging import imager_continuum_mvc_wide_field
from astroviper.processing_functions.imaging.imaging_setup import (
    make_region_point_spread_functions,
)
from astroviper.processing_functions.imaging.imaging_setup.fit_point_spread_function_continuum import (
    point_spread_function_gaussian_fit_continuum,
)
from astroviper.processing_functions.imaging.model_update.continuum_clean_mask import (
    make_auto_mask_taylor_terms,
)
from astroviper.processing_functions.imaging.model_update_continuum_wide_field import (
    model_update_continuum_wide_field,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    size_of_terms,
    turn_taylor_residual,
)
from astroviper.processing_functions.imaging.utils.cycle_control_heuristics import (
    EXTRA_CYCLES,
)
from astroviper.processing_functions.imaging.utils.imaging_dict import Key
from tests.unit.processing_functions.imaging import exact_small_continuum as continuum
from tests.unit.processing_functions.imaging import exact_small_field as field

# At 0.97, 0.60, 0.36, 0.14 and 0.08 of the primary beam. The third one has a mean of zero in
# Stokes Q over the band.
SOURCES = (
    ((50, 43), ((1.0, 0.03, -0.045, -0.045), (0.2, 0.002, -0.01, -0.045), (-0.08, -0.02, -0.01, 0.05))),
    ((36, 30), ((0.6, -0.016, 0.025, 0.0), (-0.01, -0.004, 0.02, 0.01), (0.006, 0.03, -0.006, -0.027))),
    ((64, 56), ((0.4, -0.000686, 0.007, 0.016), (-0.06, 0.04, 0.015, 0.015), (0.04, 0.016, -0.01, -0.02))),
    ((59, 9), ((0.3, -0.015, -0.01, -0.005), (0.02, 0.0, -0.005, -0.01), (-0.01, -0.002, 0.01, 0.006))),
    ((11, 47), ((3.0, 0.09, 0.09, -0.08), (-1.0, -0.08, 0.002, -0.14), (0.65, -0.05, 0.002, 0.13))),
)  # fmt: skip
N_TERMS = 3


def observe_and_prepare(sources, n_terms=N_TERMS, psf_region_size=None, n_time=6):
    """The image of the sources after the setup and the fit of the beam."""
    ms_xdt = continuum.observe(
        continuum.WIDE_BAND,
        sources,
        models=continuum.SCALING_BEAM_MODELS,
        n_time=n_time,
        **continuum.WIDE_FIELD,
    )
    img_xds, prepared = continuum.prepare(
        [ms_xdt],
        continuum.image_params(
            n_terms, np.array(continuum.WIDE_BAND), **continuum.WIDE_FIELD
        ),
        beam_models=[
            field.beam_dataset(model, "circular", np.inf)
            for model in continuum.SCALING_BEAM_MODELS
        ],
        psf_region_size=psf_region_size,
    )
    if psf_region_size is None:
        point_spread_function_gaussian_fit_continuum(img_xds)
    return img_xds, prepared


@pytest.fixture(scope="module")
def observed():
    return observe_and_prepare(SOURCES)


@pytest.fixture
def prepared(observed):
    img_xds, prepared = observed
    return img_xds.copy(deep=True), prepared


def boxes(sources=SOURCES):
    """7 x 7 pixels about each source."""
    mask = np.zeros(continuum.WIDE_FIELD["image_size"], dtype=bool)
    for (i_l, i_m), _ in sources:
        mask[max(i_l - 3, 0) : i_l + 4, max(i_m - 3, 0) : i_m + 4] = True
    return mask


def test_five_sources(prepared):
    """In twelve model updates the residual of all terms and Stokes parameters falls below
    1e-6 of the brightest source, with one component pixel for each source.

    In nine other skies of five sources the residual ended at 5e-9 to 1e-7. This depends on
    the places of the sources, because the model update has the point spread functions of the
    centre only: with 20 sources it ended at 1e-6 to 8e-6."""
    img_xds, prepared = prepared
    sky_xds, result = continuum.clean(img_xds, prepared, clean_mask=boxes())
    assert result["stopdesc"] == "Reached max_cycles"
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    brightest = continuum.brightest_source(primary_beam, SOURCES)
    residual = np.abs(img_xds.SKY_RESIDUAL.values[0][..., primary_beam > 0.1])
    assert residual.max() < 2e-7 * brightest
    pixels = list(zip(sky_xds.L_INDEX.values, sky_xds.M_INDEX.values, strict=True))
    assert pixels == sorted(pixel for pixel, _ in SOURCES)
    errors = continuum.errors_of_terms(img_xds, prepared, sky_xds, SOURCES)
    assert (errors.max(axis=1) < [4e-7, 4e-6, 8e-6]).all()

    flux = np.array([terms for _, terms in SOURCES])
    first_level = []
    for polarization in range(4):
        record = result["imaging_dict"][Key(0, polarization, 0)]
        error = record["model_flux"][-1] - flux[..., polarization].sum(axis=0)
        assert (abs(error) < [5e-5, 5e-4, 1e-3]).all()
        assert record["n_component_pixels"][-1] == 5
        assert record["peakres_taylor_terms"][-1].shape == (N_TERMS,)
        of_terms = np.array(record["start_peakres_taylor_terms"])
        assert of_terms.shape == (12, N_TERMS)
        # The largest size of all terms is at least the largest value of each term, and at
        # most the root of the sum of their squares. The factor is for rounding.
        size = np.array(record["start_peakres"])
        assert (of_terms.max(axis=1) <= 1.000001 * size).all()
        assert (size <= 1.000001 * np.linalg.norm(of_terms, axis=1)).all()
        # The levels are 0.1 and 0.5 of the same peak.
        np.testing.assert_allclose(
            record["refinement_threshold_per_cycle"],
            0.2 * np.array(record["threshold_per_cycle"]),
        )
        assert len(record["iter_done"]) == 12
        first_level.append(record["threshold_per_cycle"][0])
    # Fainter than I, the other planes stop at the part polarization_threshold_fraction.
    np.testing.assert_allclose(
        first_level, first_level[0] * np.array([1, 0.5, 0.5, 0.5])
    )


def ten_sources(can_have_a_source, n_terms, apart, seed):
    """10 sources of 0.02 to 1 Jy, two clean beams apart in pixels. I is a power law, and Q,
    U and V are at most 5 per cent of it."""
    rng = np.random.default_rng(seed)
    places, pixels = np.argwhere(can_have_a_source), []
    while len(pixels) < 10:
        pixel = places[rng.integers(len(places))]
        if all(np.hypot(*(pixel - other)) >= apart for other in pixels):
            pixels.append(pixel)
    flux = 0.02 * 50 ** rng.uniform(0.0, 1.0, 10)
    flux[0] = 1.0
    sources = []
    for pixel, of_source in zip(pixels, flux, strict=True):
        alpha = rng.uniform(-1.0, 0.5)
        of_i = np.array([1.0, alpha, alpha * (alpha - 1.0) / 2.0])[:n_terms]
        others = 0.05 * rng.uniform(-1.0, 1.0, (3, n_terms))
        sources.append(
            (tuple(pixel.tolist()), of_source * np.column_stack([of_i, *others]))
        )
    return sources


@pytest.mark.parametrize(
    "case, n_terms, with_boxes, n_updates",
    [
        ("whole functions", 3, True, 12),
        ("windows", 2, False, 13),
        ("fine pixels", 2, True, 12),
    ],
)
def test_ten_sources_in_regions(
    observed, monkeypatch, case, n_terms, with_boxes, n_updates
):
    """With point spread functions of their own in each region, the residual of many sources
    falls below 1e-6, too, and each source has one component pixel. With those of the centre
    the first of these skies ends at 2e-6.

    A larger image has the functions in windows. With fine pixels the clean beam is 8 x 6
    pixels wide, and the side lobes of two integrations move the peaks of the sources to the
    pixels beside them. If the components stay there the residual ends at 6e-4, with 106 pixels.
    """
    # All pixels of the smaller field with fine pixels are above this part of the primary beam.
    can_have_a_source = observed[0].PRIMARY_BEAM.values[0, 0, 0] >= 0.055
    apart, seed, n_time = 6.8, 1, 4
    if case == "windows":
        monkeypatch.setattr(
            make_region_point_spread_functions, "_WHOLE_FUNCTIONS_BYTES", 0
        )
    elif case == "fine pixels":
        monkeypatch.setitem(continuum.WIDE_FIELD, "cell", 0.2 * field.ARCMIN)
        can_have_a_source[:], apart, seed, n_time = True, 13.5, 8, 2
    sources = ten_sources(can_have_a_source, n_terms, apart, seed)
    # Half of the width of the beams at the highest frequency: 8 x 7 squares, or 4 x 4.
    img_xds, prepared = observe_and_prepare(
        sources, n_terms, 5.3 * field.ARCMIN, n_time=n_time
    )
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    sky_xds, result = continuum.clean(
        img_xds,
        prepared,
        {"max_cycles": n_updates},
        clean_mask=boxes(sources) if with_boxes else None,
        auto_mask_params=None if with_boxes else {},
    )
    assert result["stopdesc"] == "Reached max_cycles"
    brightest = continuum.brightest_source(primary_beam, sources)
    residual = np.abs(img_xds.SKY_RESIDUAL.values[0][..., primary_beam > 0.1])
    assert residual.max() < 1e-6 * brightest
    sky_xds = sky_xds.isel(pixel=sky_xds.SKY.any(("taylor_term", "polarization")))
    pixels = list(zip(sky_xds.L_INDEX.values, sky_xds.M_INDEX.values, strict=True))
    assert pixels == sorted(pixel for pixel, _ in sources)
    errors = continuum.errors_of_terms(img_xds, prepared, sky_xds, sources)
    assert (errors.max(axis=1) < np.array([1e-6, 1e-5, 3e-5])[:n_terms]).all()
    record = result["imaging_dict"][Key(0, 0, 0)]
    assert record["n_diverged_windows"] == n_updates * [0]
    side_lobes = img_xds.attrs["taylor_terms"]["regions"]["max_sidelobe"]
    assert record["max_psf_sidelobe"] == pytest.approx(max(side_lobes))


def residual_of(img_xds, prepared, sky_xds=None):
    """The residual update as a caller of the model update makes it."""
    normalization = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    continuum.add_residual(img_xds, prepared, sky_xds)
    turn_taylor_residual(img_xds, normalization, True)
    return prepared["config"]["setup_products"]


def test_the_caller_keeps_the_state_of_before(prepared):
    """After a step that was too long the residual update and the model update are made once
    more from the same state."""
    img_xds, prepared = prepared
    products = residual_of(img_xds, prepared)
    controls = {**continuum.CYCLE_CONTROLS, "max_cycles": 2}
    options = {"auto_mask_params": {}}
    first = model_update_continuum_wide_field(
        img_xds, products, None, controls, **options
    )
    residual_of(img_xds, prepared, first["sky_xds"])
    given, image = copy.deepcopy(first), img_xds.copy(deep=True)
    arguments = [
        first[name] for name in ("sky_xds", "cycle_control_state", "imaging_dict")
    ]
    second, again = (
        model_update_continuum_wide_field(
            one_xds,
            products,
            arguments[0],
            controls,
            *arguments[1:],
            auto_mask_state=first["auto_mask_state"],
            **options,
        )
        for one_xds in (img_xds, image)
    )
    for result, expected in ((first, given), (again, second)):
        xr.testing.assert_identical(result["sky_xds"], expected["sky_xds"])
        for name in ("auto_mask_state", "cycle_control_state"):
            np.testing.assert_equal(result[name], expected[name])
    assert (
        first["imaging_dict"][Key(0, 0, 0)]["iter_done"]
        == (second["imaging_dict"][Key(0, 0, 0)]["iter_done"][:1])
    )
    assert second["stopcode"].imaging == 0
    assert (second["sky_xds"].ORTHONORMAL_STEP != 0).any()
    third = model_update_continuum_wide_field(
        img_xds,
        products,
        second["sky_xds"],
        controls,
        second["cycle_control_state"],
        second["imaging_dict"],
        auto_mask_state=second["auto_mask_state"],
        **options,
    )
    assert third["stopdesc"] == "Reached max_cycles"
    assert third["sky_xds"] is second["sky_xds"]


def test_a_residual_below_the_threshold(prepared):
    img_xds, prepared = prepared
    products = residual_of(img_xds, prepared)
    residual = img_xds.SKY_RESIDUAL_ORTHONORMAL.values.copy()
    result = model_update_continuum_wide_field(
        img_xds, products, None, {**continuum.CYCLE_CONTROLS, "threshold": 5.0}
    )
    assert result["stopcode"].imaging == 2
    assert result["sky_xds"] is None
    assert result["imaging_dict"] == {}
    np.testing.assert_array_equal(img_xds.SKY_RESIDUAL_ORTHONORMAL.values, residual)
    size = size_of_terms(residual[0, :, 0])
    support = img_xds.PRIMARY_BEAM.values[0, 0, 0] >= 0.05
    peak = result["residual_statistics"][Key(0, 0, 0)]["peakres"]
    assert peak == [pytest.approx(size[support].max(), rel=1e-6)]


def test_the_number_of_cycles_down_to_the_noise(prepared):
    """``max_cycles="auto"`` counts the halves from the peak of a plane down to its noise,
    which is that of one image of all data, and adds the same few cycles as for a threshold:
    where the noise is reached, more cycles do not make the sky better. A plane that waits
    until a brighter one is at half its level needs three halves more, down to 0.1 of it."""
    img_xds, prepared = prepared
    products = residual_of(img_xds, prepared)
    result = model_update_continuum_wide_field(
        img_xds, products, None, {**continuum.CYCLE_CONTROLS, "max_cycles": "auto"}
    )
    weight = sum(
        ps_xdt["ms_0"].WEIGHT.sel(polarization=["RR", "LL"]).sum().item()
        for ps_xdt, _ in prepared["channels"]
    )
    peak = result["residual_statistics"][Key(0, 0, 0)]["peakres"][0]
    n_halves = np.ceil(np.log2(peak * np.sqrt(weight)))
    limits = result["cycle_control_state"]["max_cycles_auto"]
    assert n_halves > EXTRA_CYCLES
    assert limits[(0, 0, 0)] == n_halves + EXTRA_CYCLES + 3


def test_the_automatic_mask_of_planes_without_a_model(prepared, monkeypatch):
    """The first model update finds I only. Then the masks of Q, U and V can still wait for
    the sidelobes of I to go. V has reached its threshold in this update."""
    img_xds, prepared = prepared
    products = residual_of(img_xds, prepared)
    controls = {**continuum.CYCLE_CONTROLS, "threshold": [1e-6, 1e-6, 1e-6, 0.5]}
    asked = []

    def spy(*args, **kwargs):
        asked.append((kwargs["planes_without_model"], kwargs["threshold_reached"]))
        return make_auto_mask_taylor_terms(*args, **kwargs)

    monkeypatch.setattr(
        imager_continuum_mvc_wide_field, "make_auto_mask_taylor_terms", spy
    )
    result = dict.fromkeys(["sky_xds", "cycle_control_state", "imaging_dict"])
    for _ in range(2):
        result = model_update_continuum_wide_field(
            img_xds,
            products,
            result["sky_xds"],
            controls,
            result["cycle_control_state"],
            result["imaging_dict"],
            auto_mask_params={},
            auto_mask_state=result.get("auto_mask_state"),
        )
    first, second = [True] * 4, [False] * 4
    np.testing.assert_array_equal(asked[0], [[[first]], [[second]]])
    first, second = [False, True, True, True], [False, False, False, True]
    np.testing.assert_array_equal(asked[1], [[[first]], [[second]]])
    assert result["auto_mask_state"]["mask"].shape == (1, 3, 4, 96, 80)
    mask = img_xds.MASK.values[0, 0]
    for pixel, _ in SOURCES[:3]:
        assert mask[(0, *pixel)]
    sky_xds = result["sky_xds"]
    for polarization in range(4):
        has_flux = (sky_xds.SKY.values[:, :, polarization] != 0).any(axis=1)
        assert mask[
            polarization, sky_xds.L_INDEX[has_flux], sky_xds.M_INDEX[has_flux]
        ].all()


@pytest.mark.parametrize(
    "options, error, message",
    [
        (
            {"imager": "continuum_mvc_single_field"},
            ValueError,
            "'continuum_mvc_single_field' has no beam models",
        ),
        ({"imager": "cube_single_field"}, ValueError, "imager"),
        ({"deconvolver": "hogbom"}, ValueError, "hogbom"),
        ({"fft_backend": "fftw"}, ValueError, "fftw"),
        ({"cycle_control_params": {"gain": 0.1}}, KeyError, "max_iter"),
        (
            {
                "cycle_control_params": {
                    **continuum.CYCLE_CONTROLS,
                    "refinement_fraction": 1.5,
                }
            },
            ValueError,
            "refinement_fraction.*1.5",
        ),
        (
            {
                "cycle_control_params": {
                    **continuum.CYCLE_CONTROLS,
                    "record_iteration_history": True,
                },
                "setup_products": {"regions_xds": xr.Dataset()},
            },
            ValueError,
            "record_iteration_history = True works with one PSF for the whole image",
        ),
    ],
)
def test_refused_arguments(options, error, message):
    """Before anything is read."""
    img_xds = xr.Dataset(coords={"taylor_term": range(3)})
    arguments = {
        "setup_products": None,
        "sky_xds": None,
        "cycle_control_params": continuum.CYCLE_CONTROLS,
        **options,
    }
    with pytest.raises(error, match=message):
        model_update_continuum_wide_field(img_xds, **arguments)
