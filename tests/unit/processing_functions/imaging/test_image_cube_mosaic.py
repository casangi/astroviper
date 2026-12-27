"""``image_cube_mosaic`` against the true sky, and the images of its imager.

The data come from the exact interferometer. The errors are parts of the brightest source.
"""

import inspect
from functools import cache

import numpy as np
import pytest

from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
    drop_times_outside_image,
)
from astroviper.processing_functions.imaging.config_check.mosaic import (
    find_times_that_reach_image,
)
from astroviper.processing_functions.imaging.image_cube_mosaic import image_cube_mosaic
from astroviper.processing_functions.imaging.image_cube_single_field import (
    image_cube_single_field,
)
from astroviper.processing_functions.imaging.imager_registry import IMAGERS
from astroviper.processing_functions.imaging.imaging_setup import (
    make_region_point_spread_functions as region_psfs,
)
from astroviper.processing_functions.imaging.imaging_setup import wide_field_products
from astroviper.processing_functions.imaging.imaging_setup.mosaic_beam import (
    mean_round_beam,
)
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    add_tangent_plane_data_group,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
    samples_on_uv_grid,
    uv_grid_of_image,
)
from astroviper.processing_functions.simulation.subtract_sky_components import (
    subtract_sky_components,
)
from astroviper.processing_functions.visibility_manipulation import (
    join_measurement_sets,
)
from astroviper.processing_functions.visibility_prediction.data_effects import (
    add_data_effects,
)
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging import exact_small_mosaic as mosaic
from tests.unit.processing_functions.visibility_prediction.test_data_effects import (
    OF_AVERAGED_CHANNELS,
    OF_SMOOTHED_CHANNELS,
)

CENTERS = {"circular": (1.0, np.radians(-20.0)), "linear": (1.0, np.radians(75.0))}
# The default is half the width of the beam, 7 arcmin: 4 x 4 regions of 18 x 20 pixels.
TWO_BY_TWO_REGIONS = {"psf_region_size": 13.5 * field.ARCMIN}


@cache
def _observation(basis):
    return mosaic.observe(basis, center=CENTERS[basis])


@pytest.fixture(scope="module")
def made_region_psfs():
    return []


@pytest.fixture
def region_psfs_made_once(made_region_psfs, monkeypatch):
    """The first test makes the PSFs of the regions for all tests that image
    ``_observation("circular")``, or other sources with the same baselines and weights."""
    make = region_psfs.make_region_point_spread_functions

    def make_once(*args, **kwargs):
        if not made_region_psfs:
            made_region_psfs.append(make(*args, **kwargs))
        return made_region_psfs[0]

    monkeypatch.setattr(region_psfs, "make_region_point_spread_functions", make_once)


def _largest(errors):
    return {name: values.max() for name, values in errors.items()}


@pytest.mark.parametrize(
    "gridder, mueller_selection, basis, controls, n_region",
    [
        ("aw_projection", None, "circular", {}, 16),
        ("aw_projection", range(16), "linear", TWO_BY_TWO_REGIONS, 4),
        ("a_projection", None, "linear", {"psf_region_size": None}, None),
    ],
)
def test_the_model_and_the_images_are_the_true_sky(
    gridder, mueller_selection, basis, controls, n_region, request, monkeypatch
):
    ms_xdt, models = _observation(basis), field.BEAM_MODELS
    options = {}
    if mueller_selection is None:
        # Its regions are those of the other tests.
        request.getfixturevalue("region_psfs_made_once")
    else:
        models = field.FIXED_BEAM_MODELS
        ms_xdt = mosaic.observe(basis, center=CENTERS[basis], models=models)
        options["gridding_kernel_params"] = {
            "mueller_selection": list(mueller_selection)
        }
        # The PSFs are cut as in a large mosaic.
        monkeypatch.setattr(region_psfs, "_WHOLE_PSF_PIXELS", 0)
    img_xds, timing_df, _ = mosaic.image(
        [ms_xdt],
        basis,
        CENTERS[basis],
        cycle_controls=controls,
        gridder=gridder,
        beam_models=[field.beam_dataset(model, basis) for model in models],
        **options,
    )
    error = _largest(field.errors(img_xds, mosaic.SOURCES))
    assert max(error.values()) < 1e-6, error
    assert timing_df.n_cycles.item() <= 14
    record = img_xds.attrs["measurement_equation"]
    assert record["tangent_point_ra_dec"] == pytest.approx(CENTERS[basis], abs=1e-15)
    assert record["n_phase_center"] == 9 and record["n_time_outside_image"] == 0
    assert record.get("n_psf_region") == n_region
    if n_region is not None:
        size = controls.get("psf_region_size", 7.0 * field.ARCMIN)
        assert record["psf_region_size"] == pytest.approx(size, rel=0.1)


def test_point_sources_between_the_pixels(region_psfs_made_once):
    """Beside sources on pixels. Two of them are 1.2 clean beams apart, and one is where the
    primary beam is 0.3. Without a list 20 imaging cycles leave errors of 2e-3 in the
    restored image."""
    between = [
        ((25.4, 30.3), (2.0, -0.15, 0.1, -0.05)),
        ((56.7, 47.5), (0.5, -0.1, 0.1, 0.06)),
        ((58.2, 52.1), (0.1, 0.01, 0.02, -0.01)),
        ((3.4, 2.7), (0.3, -0.02, 0.03, 0.01)),
    ]
    sources = [*mosaic.SOURCES, *between]
    img_xds, timing_df, record = mosaic.image(
        [mosaic.observe(center=CENTERS["circular"], sources=sources)],
        center=CENTERS["circular"],
    )
    error = _largest(field.errors(img_xds, sources))
    assert max(error.values()) < 1e-6, error
    assert field.errors_of_places(img_xds, sources).max() < 1e-5
    assert timing_df.n_cycles.item() <= 12
    for fields in record.values():
        assert fields["n_listed_point_sources"][-1] == len(sources)


def test_extended_emission_at_the_corner_of_four_regions(region_psfs_made_once):
    """The errors are parts of the peak of the restored image. The restored image has a
    larger one than the residual: the 36 baselines hardly see some patterns of the blob. In
    the last model updates the residual is between 1e-5 and 4e-5, and each small change of
    the run leads to another value."""
    sources = mosaic.blob((36, 40))
    ms_xdt = mosaic.observe(center=CENTERS["circular"], sources=sources)
    img_xds, _, _ = mosaic.image(
        [ms_xdt],
        center=CENTERS["circular"],
        cycle_controls={
            "max_cycles": 23,
            "min_psf_fraction": 0.25,
            "max_psf_fraction": 0.25,
        },
    )
    planes = img_xds.isel(time=0, frequency=0)
    peak = planes.SKY_RESTORED_PRIMARY_BEAM_CORRECTED.max().item()
    brightest = max(stokes[0] for _, stokes in sources)
    error = _largest(field.errors(img_xds, sources))
    assert error["residual"] * brightest / peak < 5e-5, error
    assert error["restored"] * brightest / peak < 1e-2, error
    found = (planes.SKY_MODEL / planes.PRIMARY_BEAM).sum(["l", "m"])
    found += planes.POINT_SOURCE_FLUX.sum("point_source")
    flux = np.sum([stokes for _, stokes in sources], axis=0)
    np.testing.assert_allclose(found, flux, rtol=0, atol=1e-3 * flux[0])


def test_the_images_do_not_depend_on_the_division_of_the_data():
    """Four parts, each with times of all phase centres, against the joined set. One part
    has only data of the antennas with the first beam model: in the joined set the others
    have flags there. A part with flags only does not count. The model update cleans inside
    of a mask, and it lists one source."""
    mask = np.zeros(mosaic.IMAGE_SIZE, dtype=bool)
    mask[20:55, 15:60] = True
    ms_xdt = _observation("circular")
    parts = [
        ms_xdt.isel(time=slice(start, None, 4)).copy(deep=True)
        for start in (2, 0, 3, 1)
    ]
    is_first_model = ms_xdt["observation_geometry_xds"].BEAM_MODEL_MAP.values == 0
    has_first_model = np.all(
        is_first_model[np.array(baseline_antennas(ms_xdt))], axis=0
    )
    assert 0 < has_first_model.sum() < has_first_model.size
    parts[0].FLAG[:, ~has_first_model] = True
    (joined,) = join_measurement_sets(dict(zip("abcd", parts, strict=True))).values()
    parts[0].dataset = parts[0].dataset.isel(baseline_id=has_first_model)
    parts.append(parts[0].copy(deep=True))
    parts[-1].FLAG[:] = True
    of_parts, of_joined = (
        mosaic.image(
            measurement_sets,
            center=CENTERS["circular"],
            cycle_controls={
                "max_cycles": 1,
                "max_point_sources": 1,
                "psf_region_size": None,
            },
            clean_mask=mask,
            image_data_variables_keep=[
                "point_spread_function",
                "sky_residual",
                "sky_model",
            ],
            # More threads add their sums in the order in which they end, which changes the
            # last digits from run to run.
            processing_function_threads=1,
        )[0]
        for measurement_sets in (parts, [joined])
    )
    is_cleaned = of_joined.SKY_MODEL.values[0, 0].any(axis=0)
    assert is_cleaned[50, 20] and not is_cleaned[~mask].any()
    assert of_joined.POINT_SOURCE_FLUX.values[0, 0, 0, 0] == pytest.approx(1.0, abs=0.1)
    assert set(of_parts.data_vars) == set(of_joined.data_vars)
    for name, image in of_joined.data_vars.items():
        # The fit of a beam to the PSF stops within a tolerance of its own. The restored
        # images have this beam, and the largest side lobe is outside of it. The others have
        # the rounding of the PSF, about 1e-12 of its peak: its sums go over the data in
        # another order, and the threads change it from run to run.
        of_fit = name.startswith(("BEAM_FIT", "MAX_SIDELOBE", "SKY_RESTORED"))
        limit = 1e-8 if of_fit else 1e-11
        tolerance = limit * np.abs(image).max().item()
        np.testing.assert_allclose(
            of_parts[name], image, rtol=0, atol=tolerance, err_msg=name
        )


def test_an_image_of_the_residual_visibilities():
    """The residual visibilities that a run leaves have baselines about the tangent point
    and about the phase centres. Imaged again they give the residual image of the run."""
    ms_xdt, center = _observation("circular"), CENTERS["circular"]
    arguments, options = field.image_arguments(
        [ms_xdt],
        center=center,
        cycle_controls={"max_cycles": 1, "psf_region_size": None},
        image_size=mosaic.IMAGE_SIZE,
        gridder="aw_projection",
        processing_function_threads=4,
    )
    ps_xdt, img_xds, *parameters, controls = arguments
    image_cube_mosaic(*arguments, **options)
    residual = img_xds.SKY_RESIDUAL.values.copy()
    after_the_run = ps_xdt["ms_0"]
    after_the_run.dataset = after_the_run.dataset.drop_vars("WEIGHT_IMAGING")
    options["processing_set_data_group_name"] = "cycle_residual"
    again_xds = field.empty_image(
        ms_xdt.polarization.values, center, image_size=mosaic.IMAGE_SIZE
    )
    controls["max_cycles"] = 0
    image_cube_mosaic(ps_xdt, again_xds, *parameters, controls, **options)
    assert np.abs(residual).max() > 0.1
    np.testing.assert_allclose(again_xds.SKY_RESIDUAL, residual, rtol=0, atol=1e-10)
    # The cycles of a second run would write into their own input.
    controls["max_cycles"] = 1
    with pytest.raises(ValueError, match="'cycle_residual'.*another name"):
        image_cube_mosaic(ps_xdt, again_xds, *parameters, controls, **options)


def test_the_functions_that_prepare_the_data():
    """One Measurement Set for each phase centre, a strong source outside of the image,
    and an image that the beams of the first pointing do not reach."""
    beam_models = [field.beam_dataset(model, "circular") for model in field.BEAM_MODELS]
    ms_xdt, center, image_size = _observation("circular"), CENTERS["circular"], [40, 48]
    pixel, flux = (-30, 60), (4.0, 0.2, -0.3, 0.1)
    of_the_source = mosaic.observe(center=center, sources=[(pixel, flux)]).VISIBILITY
    ps_xdt = {}
    for i in range(9):
        part = ms_xdt.isel(time=slice(i, None, 9)).copy(deep=True)
        part.VISIBILITY.values += of_the_source.values[i::9]
        ps_xdt[f"field_{i}"] = part
    image_center = field.source_ra_dec(center, (88, 82), mosaic.IMAGE_SIZE)

    img_xds = field.empty_image(
        ms_xdt.polarization.values, image_center, image_size=image_size
    )
    n_dropped = drop_times_outside_image(
        ps_xdt, find_times_that_reach_image(ps_xdt, img_xds, beam_models, None)
    )
    assert n_dropped == 3 and "field_0" not in ps_xdt
    source = {
        "kind": "point",
        "ra_dec": field.source_ra_dec(center, pixel, mosaic.IMAGE_SIZE),
        "stokes": flux,
    }
    # This group has the same visibilities, and other baselines beside those of the data.
    add_tangent_plane_data_group(ps_xdt, img_xds, "base", "tangent_plane")
    subtract_sky_components(
        ps_xdt, img_xds, [source], beam_models, None, "tangent_plane"
    )
    (joined,) = join_measurement_sets(ps_xdt).values()

    without_the_source = ms_xdt.isel(time=np.arange(27) % 9 != 0)
    found, expected = (
        mosaic.image(
            [measurement_set],
            center=image_center,
            image_size=image_size,
            cycle_controls={"max_cycles": 0},
        )[0]
        for measurement_set in (joined, without_the_source)
    )
    assert np.abs(expected.SKY_RESIDUAL).max() > 0.05
    for name in ("SKY_RESIDUAL", "PRIMARY_BEAM"):
        np.testing.assert_allclose(found[name], expected[name], rtol=0, atol=1e-10)


def _errors_with(ms_xdt, data_effects):
    """The largest errors of the images with ``data_effects``. The model is in the pixels of the
    sources, so that an error of the prediction stays in the residual."""
    ms_xdt = ms_xdt.copy(deep=True)
    add_data_effects({"ms_0": ms_xdt}, "base", data_effects)
    img_xds, _, _ = mosaic.image(
        [ms_xdt],
        center=CENTERS["circular"],
        data_effects=data_effects,
        clean_mask=field.mask_of(mosaic.SOURCES, mosaic.IMAGE_SIZE),
        cycle_controls={"max_point_sources": 0},
    )
    return _largest(field.errors(img_xds, mosaic.SOURCES))


def test_three_epochs_of_an_array_that_moves_with_the_earth():
    """The velocities along the line of sight are -0.7e-4, 0.2e-4 and 0.7e-4 of that of light."""
    minutes = np.repeat([0.0, 90.0, 180.0], 9) * 24 * 60 + np.tile(np.arange(9), 3)
    ms_xdt = mosaic.observe(
        center=CENTERS["circular"], time=1772323200.0 + 60.0 * minutes
    )
    assert _errors_with(ms_xdt, None)["residual"] > 5e-5
    error = _errors_with(ms_xdt, ["aberration"])
    assert max(error.values()) < 1e-6, error


@pytest.mark.parametrize(
    "data_effects, channel_width",
    [(OF_AVERAGED_CHANNELS, 2e7), (OF_SMOOTHED_CHANNELS, 8e6)],
    ids=["averaged channel", "smoothed channel"],
)
def test_the_effects_of_a_scan(data_effects, channel_width):
    """The antennas move over the fields, by 7/3 arcmin in each integration of 100 s. The mean
    over 20 MHz and the smoothing of channels of 8 MHz take the same from a source. The two
    beam models have very different changes."""
    length = 100.0
    time = np.repeat([0.0, 90.0, 180.0], 9) * 86400 + np.tile(np.arange(9), 3) * length
    ms_xdt = mosaic.observe(
        center=CENTERS["circular"],
        n_integration=3,
        time=1772323200.0 + time,
        channel_width=channel_width,
        hanning_smoothing="hanning_smoothing" in data_effects,
        integration_time=length,
        scan_rate=field.ARCMIN / length * np.array([-7.0 / 3.0, 0.0]),
        n_point=4,
    )
    error = _errors_with(ms_xdt, None)
    assert error["residual"] > 5e-4 and error["model"] > 3e-3, error
    error = _errors_with(ms_xdt, data_effects)
    assert error["residual"] < 1.8e-4 and error["model"] < 7e-5, error


def test_flags_a_dead_antenna_and_a_channel_without_data():
    """Samples without a use hold wrong visibilities."""
    ms_xdt = _observation("circular").copy(deep=True)
    ms_xdt.dataset = (
        ms_xdt.dataset.isel(frequency=[0, 0])
        .assign_coords(frequency=[3.0e9, 3.1e9])
        .copy(deep=True)
    )
    visibility, weight, flag, uvw = (
        ms_xdt[name].values for name in ("VISIBILITY", "WEIGHT", "FLAG", "UVW")
    )
    # In each correlation, 1 % of the samples has a flag and 1 % no weight.
    chance = np.random.default_rng(3).random(flag.shape)
    for name in ("baseline_antenna1_name", "baseline_antenna2_name"):
        chance[:, ms_xdt[name].values == "ea04"] = 0.0
    visibility[chance < 0.02] = 1e3
    flag[chance < 0.01] = True
    weight[(chance > 0.01) & (chance < 0.02)] = 0.0
    # Baselines that are missing in one integration.
    for values in (visibility, weight, uvw):
        values[2, 3:6] = np.nan
    flag[:, :, 1] = True
    img_xds, _, record = mosaic.image(
        [ms_xdt],
        center=CENTERS["circular"],
        frequency=(3.0e9, 3.1e9),
        cycle_controls=TWO_BY_TWO_REGIONS,
    )
    error = _largest(field.errors(img_xds.isel(frequency=[0]), mosaic.SOURCES))
    assert error["residual"] < 1e-6 and error["model"] < 1e-6, error
    empty = img_xds.isel(frequency=1)
    fitted_beam = "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
    for name in ("SKY_RESIDUAL", "SKY_MODEL", "PRIMARY_BEAM", "MASK", fitted_beam):
        assert not empty[name].any(), name
    assert np.isnan(empty.SKY_RESTORED_PRIMARY_BEAM_CORRECTED).all()
    for plane, fields in record.items():
        description = np.ravel(fields["stop_description"])[-1]
        assert description.startswith(("Reached", "Zero mask")[plane.chan])


def test_options_lead_to_the_same_sky():
    """The number of cycles follows from the noise of the flat noise image."""
    beam = [2.0 * field.ARCMIN, 1.6 * field.ARCMIN, 0.3]
    img_xds, _, record = mosaic.image(
        [_observation("circular")],
        center=CENTERS["circular"],
        cycle_controls={
            "max_cycles": "auto",
            "threshold": 0.0,
            # These two need one PSF for the whole image.
            "psf_region_size": None,
            "clean_box": (16, 72, 10, 65),
            "record_iteration_history": True,
        },
        auto_mask_params={"negative_threshold": 5.0},
        restoring_beam=beam,
    )
    error = _largest(field.errors(img_xds, mosaic.SOURCES))
    assert max(error.values()) < 1e-5, error
    np.testing.assert_allclose(img_xds.BEAM_FIT_PARAMS_SKY_RESTORED[0, 0, 0], beam)
    assert 0.01 < img_xds.MASK.mean() < 0.5
    for fields in record.values():
        history = fields["iteration_peak_residual"]
        assert [len(cycle) for cycle in history] == list(fields["iter_done"])


@pytest.mark.parametrize("deconvolver", ["hogbom", "asp"])
def test_the_divergence_limit_of_the_deconvolver(
    deconvolver, region_psfs_made_once, monkeypatch
):
    """The default of the beam models, and the value of a user."""
    limits = []

    class Deconvolver(DECONVOLVERS[deconvolver]):
        @staticmethod
        def deconvolve(deconvolve_params, **_):
            limits.append(deconvolve_params["max_iter_divergence"])
            raise InterruptedError

    monkeypatch.setitem(DECONVOLVERS, deconvolver, Deconvolver)
    for controls in ({}, {"max_iter_divergence": 2}):
        with pytest.raises(InterruptedError):
            mosaic.image(
                [_observation("circular")],
                center=CENTERS["circular"],
                cycle_controls=controls,
                deconvolver=deconvolver,
            )
    assert limits == [10, 2]


def test_the_automatic_mask_of_an_image_with_regions(region_psfs_made_once):
    """The mask needs the side lobe of the PSF of the image, 0.11. With that of all regions,
    0.25, which cycle control has, it would leave out sources."""
    img_xds, _, record = mosaic.image(
        [_observation("circular")], center=CENTERS["circular"], auto_mask_params={}
    )
    mask = img_xds.MASK.values[0, 0, 0]
    assert all(mask[pixel] for pixel, _ in mosaic.SOURCES) and mask.mean() < 0.5
    assert field.errors(img_xds, mosaic.SOURCES)["restored"][0, 0] < 2e-3
    level = img_xds.MAX_SIDELOBE_ALL_REGIONS.values[0, 0]
    assert np.all(level > 2 * img_xds.MAX_SIDELOBE_POINT_SPREAD_FUNCTION.values[0, 0])
    for plane, fields in record.items():
        assert fields["max_psf_sidelobe"] == level[plane.pol]


def test_the_automatic_mask_of_a_snapshot():
    """The largest side lobe of the image is 0.34. With the level of ``tclean``, three times
    as much, the mask of every plane would be empty."""
    center = CENTERS["circular"]
    img_xds, _, _ = mosaic.image(
        [mosaic.observe(center=center, n_time=9, longest_hour_angle=0.05)],
        center=center,
        auto_mask_params={},
    )
    assert img_xds.MAX_SIDELOBE_POINT_SPREAD_FUNCTION.values.min() > 0.3
    mask = img_xds.MASK.values[0, 0, 0]
    assert all(mask[pixel] for pixel, _ in mosaic.SOURCES) and mask.mean() < 0.5
    error = _largest(field.errors(img_xds, mosaic.SOURCES))
    assert error["residual"] < 1e-3 and error["restored"] < 2e-3, error


def test_an_image_with_regions_goes_on_with_one_level_when_its_fit_gets_worse():
    """Few baselines, and antennas whose beams differ very much: the second model update with
    two levels makes the fit worse. From its best sky model one level gets further."""
    center, models = (1.0, 0.6), field.models_that_differ_much(5.0)
    ms_xdt = mosaic.observe(
        center=center,
        n_time=14,
        models=models,
        beam_model_map=(0, 1, 0, 1),
        pointing_error=0.0,
    )
    img_xds, _, record = mosaic.image(
        [ms_xdt],
        center=center,
        cycle_controls={
            **TWO_BY_TWO_REGIONS,
            "min_psf_fraction": 0.5,
            "max_psf_fraction": 0.8,
            "max_cycles": 16,
        },
        beam_models=[field.beam_dataset(model, "circular") for model in models],
        auto_mask_params={},
        restore=False,
    )
    assert img_xds.attrs["measurement_equation"]["n_psf_region"] == 4
    for fields in record.values():
        n_two, values = fields["one_level_after"], fields["chi_squared_kept"]
        assert min(values[n_two:]) < 0.8 * min(values[:n_two])
        upper, lower = (
            np.array(fields[name])
            for name in ("threshold_per_cycle", "refinement_threshold_per_cycle")
        )
        assert np.all(lower[:n_two] < upper[:n_two])
        np.testing.assert_array_equal(lower[n_two:], upper[n_two:])


def _setup(imager, measurement_sets, *args, gridder="aw_projection", **kwargs):
    """The setup of an imager, with the arguments of :func:`field.image_arguments`.

    Returns the Measurement Sets, the image, the ``normalization_xds``, and a function
    that makes the residual image of the data, ``[frequency, polarization, l, m]``.
    """
    arguments, options = field.image_arguments(measurement_sets, *args, **kwargs)
    ps_xdt, img_xds, image_params, weighting, _ = arguments
    shared = {
        "processing_set_data_group_name": "base",
        "single_precision_image": False,
        "gridder": gridder,
    }
    _, products = IMAGERS[imager].imaging_setup(
        ps_xdt,
        img_xds,
        image_params,
        weighting,
        None,
        psf_fitting_method="casa",
        beam_models=options["beam_models"],
        **shared,
    )

    def residual_image():
        IMAGERS[imager].residual_update(
            ps_xdt,
            img_xds,
            image_params,
            model_exists=False,
            instrument_polarization_basis=options["instrument_polarization_basis"],
            setup_products=products,
            **shared,
        )
        return img_xds.SKY_RESIDUAL.values[0]

    return ps_xdt, img_xds, products["normalization_xds"], residual_image


def test_one_pointing_gives_the_images_of_the_imager_of_one_field():
    found = []
    ms_xdt = field.observe(n_time=6)
    for imager in ("cube_single_field", "cube_mosaic"):
        ps_xdt, img_xds, normalization_xds, residual_image = _setup(imager, [ms_xdt])
        weights = ps_xdt["ms_0"].WEIGHT_IMAGING.values
        psf, primary_beam = img_xds.POINT_SPREAD_FUNCTION, img_xds.PRIMARY_BEAM
        sensitivity = normalization_xds.SENSITIVITY
        found.append([weights, psf, primary_beam, sensitivity, residual_image()])
    for of_one_field, of_mosaic in zip(*found, strict=True):
        np.testing.assert_allclose(of_mosaic, of_one_field, rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    "imager, gridder",
    [("cube_single_field", "w_projection"), ("cube_mosaic", "aw_projection")],
)
def test_a_sample_beyond_the_uv_grid_counts_nowhere(imager, gridder):
    """The PSF does not have it, so nothing else can. A flag gives the same images."""
    cell, image_size = 5 * field.CELL, [64, 64]
    ms_xdt = field.observe(n_time=6)
    params = field.image_params(image_size=image_size, cell=cell)
    grid = uv_grid_of_image(params, gridder, None)
    beyond = ~samples_on_uv_grid(ms_xdt.UVW.values, ms_xdt.frequency.values, **grid)
    assert 0.2 < beyond.mean() < 0.8
    found = []
    for flags in (False, True):
        ms_xdt.FLAG.values[beyond] = flags
        ps_xdt, img_xds, normalization_xds, residual_image = _setup(
            imager, [ms_xdt], image_size=image_size, cell=cell, gridder=gridder
        )
        found.append(
            {
                "residual": residual_image(),
                "noise": normalization_xds.SENSITIVITY.values,
                "primary beam": img_xds.PRIMARY_BEAM.values,
                "PSF": img_xds.POINT_SPREAD_FUNCTION.values,
                "weights": ps_xdt["ms_0"].WEIGHT_IMAGING.values,
            }
        )
    for name, of_all in found[0].items():
        np.testing.assert_array_equal(of_all, found[1][name], err_msg=name)


@pytest.mark.parametrize(
    "image_function, gridder",
    [(image_cube_single_field, "w_projection"), (image_cube_mosaic, "aw_projection")],
)
def test_an_antenna_without_a_direction_counts_as_flagged(image_function, gridder):
    """Two antennas have none in some integrations, and wrong visibilities. The beams do not
    depend on the elevation: the mean of the round beam is over the known directions."""
    models = field.FIXED_BEAM_MODELS
    observed = field.observe(n_time=6, models=models)
    is_unknown = np.zeros((6, 9), dtype=bool)
    is_unknown[1:3, 4] = is_unknown[5, 0] = True
    antenna1, antenna2 = baseline_antennas(observed)
    is_lost = is_unknown[:, antenna1] | is_unknown[:, antenna2]
    observed.VISIBILITY.values[is_lost] = 1e3
    found = []
    for of_data in ("direction", "flag"):
        ms_xdt = observed.copy(deep=True)
        if of_data == "direction":
            pointing = ms_xdt["observation_geometry_xds"].POINTING_RA_DEC
            pointing.values[is_unknown] = np.nan
        else:
            ms_xdt.FLAG.values[is_lost] = True
        arguments, options = field.image_arguments(
            [ms_xdt],
            cycle_controls={"max_cycles": 3},
            beam_models=[field.beam_dataset(model, "circular") for model in models],
            gridder=gridder,
        )
        _, record = image_function(*arguments, **options)
        fields = [
            {name: values for name, values in plane.items() if name[:2] != "t_"}
            for plane in record.values()
        ]
        found.append((arguments[1], repr(fields)))
    (image, fields), (of_flags, fields_of_flags) = found
    assert field.errors(image)["residual"].max() < 0.1
    for name, values in of_flags.data_vars.items():
        np.testing.assert_array_equal(image[name], values, err_msg=name)
    assert fields == fields_of_flags


def test_the_round_beam_needs_a_direction():
    ms_xdt = field.observe(n_time=2)
    ms_xdt["observation_geometry_xds"].POINTING_RA_DEC.values[:] = np.nan
    arguments, options = field.image_arguments([ms_xdt], gridder="aw_projection")
    with pytest.raises(ValueError, match=r"no antenna.*\['ms_0'\].*'phase_center'"):
        image_cube_single_field(*arguments, **options)


def test_the_noise_is_flat_and_has_the_sensitivity_of_the_setup():
    """Ten images of noise alone: in Stokes I at all places, in Q, U and V where the
    primary beam is nearly 1. The means have a scatter of 1 to 2 %."""
    ms_xdt = _observation("circular")
    ps_xdt, img_xds, normalization_xds, residual_image = _setup(
        "cube_mosaic",
        [ms_xdt],
        center=CENTERS["circular"],
        image_size=mosaic.IMAGE_SIZE,
    )
    sigma = ms_xdt.WEIGHT.values**-0.5
    rng = np.random.default_rng(4)
    variance = 0.0
    for _ in range(10):
        noise = rng.normal(size=sigma.shape) + 1j * rng.normal(size=sigma.shape)
        ps_xdt["ms_0"].VISIBILITY[:] = sigma * noise
        variance += residual_image()[0] ** 2 / 10
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    zone = np.digitize(primary_beam, [0.6, 0.9])
    rms = np.sqrt([variance[:, zone == i].mean(axis=1) for i in range(3)])
    rms /= normalization_xds.SENSITIVITY.values
    np.testing.assert_allclose(rms[:, 0], 1.0, rtol=0.03)
    np.testing.assert_allclose(rms[2], 1.0, rtol=0.03)


def test_chi_squared_tells_of_a_source_outside_of_the_image():
    """A source is 2 arcmin beyond the edge. False components take away most of what it
    leaves in the residual image, but not in the visibilities."""
    inside, outside = mosaic.SOURCES[:4], ((-6, 40), (0.5, 0.05, 0.03, 0.01))
    rng = np.random.default_rng(3)
    for sources in (inside, (*inside, outside)):
        ms_xdt = mosaic.observe(sources=sources)
        sigma = 0.01 / np.sqrt(ms_xdt.WEIGHT.values)
        noise = rng.normal(size=sigma.shape) + 1j * rng.normal(size=sigma.shape)
        ms_xdt.VISIBILITY[:] += sigma * noise
        ms_xdt.WEIGHT[:] = 1.0 / sigma**2
        _, _, record = mosaic.image(
            [ms_xdt],
            cycle_controls={
                "max_cycles": 5,
                # Above the noise, which has a chi squared of its own.
                "threshold": 2e-3,
                "psf_region_size": None,
            },
        )
        fields = next(iter(record.values()))
        assert fields["peakres"][-1] < 0.02 * fields["start_peakres"][0]
        per_value = fields["chi_squared"][-1] / (2 * fields["n_valid"][-1])
        if sources is inside:
            assert per_value == pytest.approx(1.0, abs=0.1)
        else:
            assert per_value > 20.0


def test_a_pointing_that_only_the_lower_channel_sees(monkeypatch):
    """The second pointing is 17 arcmin away from the image, and the beam of the gridder
    ends 23 arcmin from a pointing in one channel and 15 arcmin in the other. There its
    data count nothing, as if they had flags."""
    frequency, pixels = (2.5e9, 3.6e9), [(36, 40), (36, 132)]
    phase_center = [
        field.source_ra_dec(field.CENTER, pixel, mosaic.IMAGE_SIZE) for pixel in pixels
    ]
    ms_xdt = field.observe(
        frequency=frequency,
        n_time=4,
        sources=mosaic.SOURCES[:2],
        phase_center=np.array(phase_center)[[0, 1, 1, 0]],
        image_size=mosaic.IMAGE_SIZE,
    )
    # The flags change the beam of the gridder, a mean over the data. Here it stays the same.
    round_beam = []

    def made_once(*args):
        round_beam.append(mean_round_beam(*args))
        return round_beam[0]

    monkeypatch.setattr(wide_field_products, "mean_round_beam", made_once)
    found = []
    for flags in (False, True):
        ms_xdt.FLAG[1:3] = flags
        ps_xdt, img_xds, normalization_xds, residual_image = _setup(
            "cube_mosaic",
            [ms_xdt],
            frequency=frequency,
            image_size=mosaic.IMAGE_SIZE,
        )
        weight_imaging = ps_xdt["ms_0"].WEIGHT_IMAGING.values
        found.append(
            {
                "residual": residual_image(),
                "primary beam": img_xds.PRIMARY_BEAM.values[0],
                "PSF": img_xds.POINT_SPREAD_FUNCTION.values[0],
                "clean beam": img_xds.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values[0],
                "noise": normalization_xds.SENSITIVITY.values,
                "weights": np.nansum(weight_imaging, axis=1).swapaxes(0, 1),
            }
        )
    for name, with_it in found[0].items():
        without_it = found[1][name]
        largest = np.abs(with_it).max(axis=tuple(range(1, with_it.ndim)))
        np.testing.assert_allclose(
            with_it[1], without_it[1], rtol=0, atol=1e-12 * largest[1], err_msg=name
        )
        # The noise is that of the best place, in the middle of the first pointing.
        if name != "noise":
            assert np.abs(with_it[0] - without_it[0]).max() > 1e-3 * largest[0], name


def test_the_parameters_are_those_of_one_field_and_are_checked_first():
    of_one_field, of_mosaic = (
        dict(inspect.signature(function).parameters)
        for function in (image_cube_single_field, image_cube_mosaic)
    )
    assert list(of_mosaic) == list(of_one_field)
    other = {name for name in of_mosaic if of_mosaic[name] != of_one_field[name]}
    assert other == {"gridder", "beam_models"}
    assert of_mosaic["gridder"].default == "aw_projection"
    assert of_mosaic["beam_models"].default is inspect.Parameter.empty
    with pytest.raises(ValueError, match="needs a gridder that applies the beam"):
        image_cube_mosaic(
            None, None, {}, {}, {}, gridder="w_projection", beam_models=[{}]
        )
