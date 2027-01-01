"""The decision after a residual update of a continuum image with beam models and its model
update, in whole imaging cycles on exact visibilities.

The skies are polynomials in frequency, so nothing keeps the residual from going to zero, and
an image is judged by the restored terms of the known sky and by its component pixels.
"""

import copy
import functools
from itertools import pairwise

import numpy as np
import pytest
import toolviper.utils.logger as logger
import xarray as xr

from astroviper.processing_functions.imaging import imager_continuum_mvc_wide_field
from astroviper.processing_functions.imaging.imaging_setup import (
    make_region_point_spread_functions,
)
from astroviper.processing_functions.imaging.imaging_setup.fit_point_spread_function_continuum import (
    point_spread_function_gaussian_fit_continuum,
)
from astroviper.processing_functions.imaging.model_update import update_taylor_sky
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
from astroviper.processing_functions.imaging.residual_update import (
    chi_squared,
    take_model_step,
)
from astroviper.processing_functions.imaging.utils.clean_mask import (
    install_clean_mask,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    IMAGING_DIVERGENCE,
    IMAGING_MAX_CYCLES,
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
# For a call without a model update.
NO_FILES = {"read_previous_residual": None, "write_previous_residual": None}


def observe_and_prepare(
    sources, n_terms=N_TERMS, psf_region_size=None, n_time=6, robust=None
):
    """The image of the sources after the setup and the fit of the beam."""
    ms_xdt = continuum.observe(
        continuum.WIDE_BAND,
        sources,
        models=continuum.SCALING_BEAM_MODELS,
        n_time=n_time,
        **continuum.WIDE_FIELD,
    )
    weighting = None
    if robust is not None:
        ms_xdt = field.with_spread_weights(ms_xdt)
        weighting = {"weighting": "briggs", "robust": robust}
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
        weighting=weighting,
    )
    if psf_region_size is None:
        point_spread_function_gaussian_fit_continuum(img_xds)
    return img_xds, prepared


@pytest.fixture(scope="module")
def observed():
    @functools.cache
    def after_setup(robust):
        return observe_and_prepare(SOURCES, robust=robust)

    def image(robust=None):
        img_xds, prepared = after_setup(robust)
        return img_xds.copy(deep=True), prepared

    return image


@pytest.fixture
def prepared(observed):
    return observed()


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
    can_have_a_source = observed()[0].PRIMARY_BEAM.values[0, 0, 0] >= 0.055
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


def lengthen(monkeypatch, factors):
    """Make the change of the sky model in each model update so many times longer. ``factors``
    is a number, or one for each Stokes parameter."""
    update = update_taylor_sky.update_taylor_sky

    def update_with_long_change(*args, **kwargs):
        sky_xds, *others = update(*args, **kwargs)
        change = sky_xds.SKY - sky_xds.PREVIOUS_SKY
        sky_xds["SKY"] = sky_xds.PREVIOUS_SKY + factors * change
        sky_xds["ORTHONORMAL_STEP"] = factors * sky_xds.ORTHONORMAL_STEP
        return sky_xds, *others

    monkeypatch.setattr(update_taylor_sky, "update_taylor_sky", update_with_long_change)


def fields_of(result, name, position=-1):
    """The last value of a field of the residual statistics, for I, Q, U and V."""
    statistics = result["residual_statistics"]
    values = [statistics[Key(0, polarization, 0)][name] for polarization in range(4)]
    return [value[position] if isinstance(value, list) else value for value in values]


@pytest.mark.parametrize(
    "robust, factors",
    [(None, (3, 2, 5, 1)), (0.0, (3, 2, 5, 1)), (None, (1, 1, 40, 1))],
)
def test_a_change_that_is_too_long(observed, monkeypatch, robust, factors):
    """The first changes of some Stokes parameters are ``factors`` times as long as they should
    be. What is left is the best length of the change itself, one part for all Taylor terms. If
    the run ends there, the residual update of this sky model comes first."""
    img_xds, prepared = observed(robust)
    factors = np.array(factors, dtype=float)
    # Q and U do not wait for the brighter I.
    controls = {"max_cycles": 1, "polarization_threshold_fraction": 0.0}
    results = []
    for of_run in (np.ones(4), factors):
        files = continuum.keep_in_memory()
        image = img_xds.copy(deep=True)
        with monkeypatch.context() as patch:
            lengthen(patch, of_run)
            first = continuum.imaging_cycle(
                image, prepared, None, controls, boxes(), **files
            )
        before = files["read_previous_residual"](slice(None))
        second = continuum.imaging_cycle(
            image, prepared, first, controls, boxes(), **files
        )
        results.append((image, files, before, first, second))
    (plain_xds, _, before, plain, plain_end), (image, files, _, first, second) = results

    # The lowest point of the parabola along the change, from its slopes at both ends.
    where = plain["sky_xds"].L_INDEX.values, plain["sky_xds"].M_INDEX.values
    step = plain["sky_xds"].ORTHONORMAL_STEP.values
    after = plain_xds.SKY_RESIDUAL_ORTHONORMAL.values
    slopes = [
        np.einsum("ptu,tup->u", step, terms[0][:, :, *where])
        for terms in (before, after)
    ]
    best = slopes[0] / (slopes[0] - slopes[1])
    assert plain_end["outcome"] == "converged"
    assert fields_of(plain_end, "model_step") == [1.0] * 4

    part, is_long = np.array(fields_of(second, "model_step")), factors > 1.0
    np.testing.assert_allclose(part[is_long], (best / factors)[is_long], rtol=0.05)
    assert (part[~is_long] == 1.0).all()
    sky = part * factors * plain["sky_xds"].SKY.values
    np.testing.assert_allclose(second["sky_xds"].SKY.values, sky, rtol=1e-12)

    # The run goes on as if nothing had been decided, with the residual of this sky model.
    assert second["outcome"] == "repeat"
    assert second["stopcode"].imaging == 0
    assert second["cycle_control_state"]["cycles_done"] == 1
    assert second["imaging_dict"].keys() == first["imaging_dict"].keys()
    mixed = image.SKY_RESIDUAL_ORTHONORMAL.values.copy()
    third = continuum.imaging_cycle(image, prepared, second, controls, boxes(), **files)
    assert third["outcome"] == "converged"
    assert third["stopdesc"] == "Reached max_cycles"
    assert fields_of(third, "model_step") == part.tolist()
    xr.testing.assert_identical(third["sky_xds"], second["sky_xds"])
    residual = image.SKY_RESIDUAL_ORTHONORMAL.values
    other = img_xds.copy(deep=True)
    continuum.add_residual(other, prepared, third["sky_xds"])
    normalization_xds = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    turn_taylor_residual(other, normalization_xds, True)
    np.testing.assert_allclose(residual, other.SKY_RESIDUAL_ORTHONORMAL, atol=1e-7)
    # The mixture of the two images is near it, and tells its chi squared.
    assert 1e-5 < abs(mixed - residual).max() < 0.03
    exact = image.CHI_SQUARED_IMAGING.sum().item()
    kept = second["model_history"]["best_models"][0, 0]["last"]
    assert kept == pytest.approx(exact, rel=0.05)
    exact = fields_of(third, "chi_squared")[0].sum()
    if robust is None:
        kept = fields_of(second, "chi_squared_kept")[0]
        assert kept == pytest.approx(exact, rel=0.05)
    assert fields_of(third, "chi_squared_kept") == [exact] * 4


@pytest.mark.parametrize("robust", [0.0, -2.0])
def test_a_run_with_long_changes_and_briggs_weights(observed, monkeypatch, robust):
    """The first changes are 6, 40 and 40 times too long. The part of the third one that stays
    makes the fit worse, because the Stokes parameters keep other parts. The run goes on, and
    ends with the sky model of all its model updates."""
    img_xds, prepared = observed(robust)
    files, result = continuum.keep_in_memory(), None
    controls = {"max_cycles": 7, "refinement_fraction": None}
    lengths, sums, parts = [6.0, 40.0, 40.0], [], []
    while result is None or result["outcome"] != "converged":
        with monkeypatch.context() as patch:
            lengthen(patch, lengths.pop(0) if lengths else 1.0)
            result = continuum.imaging_cycle(
                img_xds, prepared, result, controls, boxes(), **files
            )
        sums.append(result["model_history"]["best_models"][0, 0]["last"])
        parts.append(fields_of(result, "model_step"))
    assert result["stopdesc"] == "Reached max_cycles"
    assert "n_model_updates_kept" not in result["residual_statistics"][Key(0, 0, 0)]
    assert len(sums) == 8 and sums[-1] == min(sums) < 0.02 * sums[0]
    # The record has the part of each change, and not only of the last one.
    fields = result["imaging_dict"].values()
    recorded = np.transpose([of_plane["model_step"] for of_plane in fields])
    np.testing.assert_array_equal(recorded, parts[:7])
    assert (recorded.min(axis=1)[1:4] < 0.4).all()


def test_a_change_in_the_wrong_direction(prepared, monkeypatch):
    """The first change of Q makes its residual larger. Q gets its old sky model and residual
    back and stops, and the other planes go on."""
    img_xds, prepared = prepared
    files = continuum.keep_in_memory()
    controls = {"max_cycles": 3, "polarization_threshold_fraction": 0.0}
    with monkeypatch.context() as patch:
        lengthen(patch, np.array([1.0, -1.0, 1.0, 1.0]))
        result = continuum.imaging_cycle(
            img_xds, prepared, None, controls, boxes(), **files
        )
    assert result["sky_xds"].SKY.values[..., 1].any()
    before = files["read_previous_residual"](slice(None))
    outcomes = []
    while result["outcome"] != "converged":
        result = continuum.imaging_cycle(
            img_xds, prepared, result, controls, boxes(), **files
        )
        outcomes.append(result["outcome"])
        assert fields_of(result, "model_step")[1] == 0.0
        assert not result["sky_xds"].SKY.values[..., 1].any()
        codes = result["cycle_control_state"]["stop_code_imaging"][0, 0]
        assert codes[1] == IMAGING_DIVERGENCE
        if len(outcomes) == 1:
            # The residual of before, and nothing cleaned in it.
            residual = files["read_previous_residual"](slice(None))
            np.testing.assert_array_equal(residual[:, :, 1], before[:, :, 1])
    assert codes.tolist() == [IMAGING_MAX_CYCLES, IMAGING_DIVERGENCE] + 2 * [
        IMAGING_MAX_CYCLES
    ]
    record = result["imaging_dict"]
    iterations = np.array([record[Key(0, p, 0)]["iter_done"] for p in range(4)])
    assert not iterations[1, 1:].any()
    assert (iterations[[0, 2, 3]] > 0).all()
    # Nearly half of the residual of the others goes in each model update.
    largest = size_of_terms(before[0])[:, boxes()].max(axis=1)
    left = np.array(fields_of(result, "peakres")) / largest
    assert (left[[0, 2, 3]] < 0.2).all()


def test_a_run_ends_with_an_old_sky_model_and_its_residual(prepared, monkeypatch):
    """All changes go in the wrong direction."""
    img_xds, prepared = prepared
    files = continuum.keep_in_memory()
    controls = {"polarization_threshold_fraction": 0.0}
    lengthen(monkeypatch, -np.ones(4))
    result, outcomes = None, []
    while outcomes[-1:] != ["converged"]:
        result = continuum.imaging_cycle(
            img_xds, prepared, result, controls, boxes(), **files
        )
        outcomes.append(result["outcome"])
    assert outcomes == ["continue", "repeat", "converged"]
    assert result["stopdesc"] == "Imaging cycles diverged"
    assert not result["sky_xds"].sizes["pixel"]
    # It is still that of no model update.
    assert result["model_history"]["best_models"][0, 0]["n_last"] == 0
    np.testing.assert_array_equal(
        img_xds.SKY_RESIDUAL_ORTHONORMAL.values,
        files["read_previous_residual"](slice(None)),
    )


# A model update down to 0.1 of the peak, and one that does this for known sources only.
DEEP = {"min_psf_fraction": 0.1, "psf_sidelobe_factor": 0.1}
ONE_LEVEL = {"refinement_fraction": None}


@pytest.mark.parametrize(
    "n_right, controls, updates, one_level_after, stop",
    [
        # After two model updates one after the other the best sky model comes back,
        (2, DEEP | ONE_LEVEL, [0, 1, 2, 3, 4, 2], None, "diverged"),
        # after one if a limit ends the cycles there.
        (2, DEEP | ONE_LEVEL | {"max_cycles": 3}, [0, 1, 2, 3, 2], None, "max_cycles"),
        # The cycles end just as the best model comes back for the second level.
        (0, {"max_cycles": 2}, [0, 1, 2, 0], 2, "max_cycles"),
        # Only the lower level of the known sources is too deep: one level converges.
        (0, {"max_cycles": 4}, [0, 1, 2, 0, 3, 4], 2, "max_cycles"),
        # One level is too deep, too.
        (0, DEEP, [0, 1, 2, 0, 3, 4, 0], 2, "diverged"),
    ],
)
def test_a_sky_model_that_gets_worse(
    prepared, monkeypatch, n_right, controls, updates, one_level_after, stop
):
    """After the first ``n_right`` residual updates the residual image is three times too large.
    So are the changes from then on, which stay whole here, and a source of the flux 1 that is
    cleaned down to 0.1 becomes -1.7. ``updates`` has the number of model updates in the sky
    model of each residual update: a smaller one after a larger one has come back."""
    img_xds, prepared = prepared
    products = prepared["config"]["setup_products"]
    right_xds = products["taylor_normalization_xds"]
    wrong_xds = right_xds.assign(FLAT_NOISE_MATRIX=3.0 * right_xds.FLAT_NOISE_MATRIX)
    monkeypatch.setattr(take_model_step, "_part_to_keep", lambda b_0, b_1: 1.0)
    warnings = []
    monkeypatch.setattr(logger, "warning", warnings.append)
    files, results, values = continuum.keep_in_memory(), [None], []
    imaging_values = []
    while not values or results[-1]["outcome"] != "converged":
        normalization_xds = right_xds if len(values) < n_right else wrong_xds
        of_call = products | {"taylor_normalization_xds": normalization_xds}
        config = prepared["config"] | {"setup_products": of_call}
        results.append(
            continuum.imaging_cycle(
                img_xds,
                prepared | {"config": config},
                results[-1],
                controls,
                boxes(),
                **files,
            )
        )
        values.append(float(img_xds.CHI_SQUARED.sum()))
        imaging_values.append(float(img_xds.CHI_SQUARED_IMAGING.sum()))

    outcomes = [
        "continue" if after > before else "repeat"
        for before, after in pairwise(updates)
    ]
    assert [r["outcome"] for r in results[1:]] == [*outcomes, "converged"]
    # The sky model at the end is the best one, which one of the model updates has made.
    n_kept, best, result = updates[-1], min(values), results[-1]
    assert [value == best for value in values] == [n == n_kept for n in updates]
    if n_kept:
        sky = results[updates.index(n_kept)]["sky_xds"].SKY
        xr.testing.assert_identical(result["sky_xds"].SKY, sky)
    else:
        assert result["sky_xds"] is None
    assert stop in result["stopdesc"]
    assert result["cycle_control_state"]["cycles_done"] == max(updates)
    statistics = result["residual_statistics"][Key(0, 2, 0)]
    assert statistics["chi_squared_kept"] == [pytest.approx(best, rel=1e-12)]
    assert statistics.get("one_level_after") == one_level_after
    if n_kept == max(updates):
        assert "n_model_updates_kept" not in statistics and warnings == []
    else:
        assert statistics["n_model_updates_kept"] == n_kept
        (warning,) = warnings
        assert f"with the sky model of {n_kept} model updates" in warning
        if one_level_after == max(updates):
            assert warning.endswith(
                f"{imaging_values[-2]:.6g} after {one_level_after}."
            )


def test_a_run_that_converges_keeps_every_bit(prepared, monkeypatch):
    """As without the two rules for a sky model that gets worse."""
    img_xds, prepared = prepared
    plain_xds, controls = img_xds.copy(deep=True), {"max_cycles": 4}
    sky_xds, result = continuum.clean(img_xds, prepared, controls, boxes())
    whole_change = np.ones((1, 1, 4)), np.zeros((2, 1, 1, 4))
    names = ["ORTHONORMAL_STEP", "PREVIOUS_SKY"]
    monkeypatch.setattr(
        take_model_step,
        "take_taylor_model_step",
        lambda img_xds, sky_xds, *args: (sky_xds.drop_vars(names), *whole_change),
    )
    monkeypatch.setattr(
        chi_squared,
        "return_to_best_taylor_sky",
        lambda sky_xds, *args, **kwargs: (sky_xds, False),
    )
    plain_sky_xds, _ = continuum.clean(plain_xds, prepared, controls, boxes())
    assert result["cycle_control_state"]["cycles_done"] == 4
    xr.testing.assert_identical(sky_xds, plain_sky_xds)
    xr.testing.assert_identical(img_xds.SKY_RESIDUAL, plain_xds.SKY_RESIDUAL)


def without_sky(result):
    """The states for the next call without the two sky models, which have another test."""
    history = copy.deepcopy(result["model_history"])
    history["best_models"][0, 0].pop("model")
    names = ("outcome", "cycle_control_state", "auto_mask_state")
    return {"model_history": history, **{name: result[name] for name in names}}


def test_the_caller_keeps_what_it_gave(prepared, monkeypatch):
    """A task that failed runs again with the same arguments. Here the change that it judges is
    too long, and it has already kept the residual image of the next one."""
    img_xds, prepared = prepared
    controls, options = {"max_cycles": 2}, {"auto_mask_params": {}}
    files, new_files = continuum.keep_in_memory(), continuum.keep_in_memory()
    with monkeypatch.context() as patch:
        lengthen(patch, np.full(4, 3.0))
        first = continuum.imaging_cycle(
            img_xds, prepared, None, controls, **files, **options
        )
    given = copy.deepcopy(first)
    options |= files | {"write_previous_residual": new_files["write_previous_residual"]}
    second, again = (
        continuum.imaging_cycle(img_xds, prepared, first, controls, **options)
        for _ in range(2)
    )
    assert fields_of(second, "model_step")[0] < 0.5
    for result, expected in ((first, given), (again, second)):
        assert expected["outcome"] == "continue"
        np.testing.assert_equal(without_sky(result), without_sky(expected))
        xr.testing.assert_identical(result["sky_xds"], expected["sky_xds"])
        n_iter, n_expected = (
            of_call["imaging_dict"][Key(0, 0, 0)]["iter_done"]
            for of_call in (result, expected)
        )
        assert n_iter == n_expected


def test_a_residual_below_the_threshold(prepared):
    img_xds, prepared = prepared
    result = continuum.imaging_cycle(
        img_xds, prepared, cycle_controls={"threshold": 5.0}, **NO_FILES
    )
    assert result["outcome"] == "converged"
    assert result["stopcode"].imaging == 2
    assert result["sky_xds"] is None
    assert result["imaging_dict"] == {}
    size = size_of_terms(img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0, :, 0])
    support = img_xds.PRIMARY_BEAM.values[0, 0, 0] >= 0.05
    peak = result["residual_statistics"][Key(0, 0, 0)]["peakres"]
    assert peak == [pytest.approx(size[support].max(), rel=1e-6)]


def test_the_number_of_cycles_down_to_the_noise(prepared):
    """``max_cycles="auto"`` counts the halves from the peak of a plane down to its noise,
    which is that of one image of all data, and adds the same few cycles as for a threshold:
    where the noise is reached, more cycles do not make the sky better. A plane that waits
    until a brighter one is at half its level needs three halves more, down to 0.1 of it."""
    img_xds, prepared = prepared
    result = continuum.imaging_cycle(
        img_xds,
        prepared,
        cycle_controls={"max_cycles": "auto"},
        **continuum.keep_in_memory(),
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
    asked = []

    def spy(*args, **kwargs):
        asked.append((kwargs["planes_without_model"], kwargs["threshold_reached"]))
        return make_auto_mask_taylor_terms(*args, **kwargs)

    monkeypatch.setattr(
        imager_continuum_mvc_wide_field, "make_auto_mask_taylor_terms", spy
    )
    files, result = continuum.keep_in_memory(), None
    for _ in range(2):
        result = continuum.imaging_cycle(
            img_xds,
            prepared,
            result,
            {"threshold": [1e-6, 1e-6, 1e-6, 0.5]},
            auto_mask_params={},
            **files,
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


def test_a_plane_with_an_empty_mask(prepared):
    """No model update takes the emission of Stokes I out of the residual of Q, U and V then.
    So these are not cleaned below its level, which is above all they have."""
    img_xds, prepared = prepared
    setup_products = prepared["config"]["setup_products"]
    normalization = setup_products["taylor_normalization_xds"]
    continuum.add_residual(img_xds, prepared)
    install_clean_mask(img_xds, boxes())
    img_xds.MASK.values[:, :, 0] = False
    turn_taylor_residual(img_xds, normalization, True)
    result = model_update_continuum_wide_field(
        img_xds,
        setup_products,
        None,
        {**continuum.CYCLE_CONTROLS, "primary_beam_limit": 0.05},
        model_history=None,
        **NO_FILES,
    )
    assert result["outcome"] == "converged"
    assert result["sky_xds"] is None
    size = size_of_terms(img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0, :, 0])
    support = img_xds.PRIMARY_BEAM.values[0, 0, 0] >= 0.05
    statistics = result["residual_statistics"]
    peak = statistics[Key(0, 0, 0)]["peakres_empty_mask"]
    assert peak == size[support].max()
    for polarization in range(1, 4):
        fields = statistics[Key(0, polarization, 0)]
        assert "peakres_empty_mask" not in fields
        assert 0 < fields["peakres"][-1] < 0.25 * peak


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
        model_update_continuum_wide_field(
            img_xds, model_history=None, **NO_FILES, **arguments
        )
