"""Checks of a continuum image with beam models: each refused case, and what is reported."""

import json

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_SINGLE_FIELD,
    check_driver_workflow,
    check_model_update,
    check_residual_update,
)
from astroviper.processing_functions.imaging.config_check.wide_field import (
    check_image_channel_width,
    check_wide_field_data,
    prediction_params_of_tasks,
)
from astroviper.processing_functions.imaging.residual_update_continuum_wide_field import (
    continuum_wide_field_setup,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    complete_cycle_control_params,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    calculate_frequency_boundaries,
    make_frequency_groups,
)
from tests.unit.processing_functions.imaging import exact_small_continuum as continuum
from tests.unit.processing_functions.imaging import exact_small_field as field

AIRY = {"func": "airy", "dish_diameter": 25.0, "max_rad_1GHz": None}
IMAGE = {"polarization_coords": ["I", "Q", "U", "V"]}
IV = {"polarization_coords": ["I", "V"]}
CONFIG = {
    "continuum_mode": "mvc",
    "beam_models": [AIRY],
    "image_params": IMAGE,
    "instrument_polarization_basis": "circular",
}
WITHOUT = {"beam_models": None, "image_params": IV}


def test_the_accepted_parameters():
    check_residual_update(CONFIG, mode=CONTINUUM_SINGLE_FIELD)
    for changed in (
        {"image_params": {**IV, "taylor_variable": "log_frequency"}},
        {"primary_beam_limit": 5e-3, "imager_params": {}},
        {"imager": "continuum_mvc_wide_field", "continuum_mode": "mvc"},
        {**WITHOUT, "image_params": {**IV, "taylor_variable": "frequency"}},
    ):
        check_residual_update({**CONFIG, **changed}, mode=CONTINUUM_SINGLE_FIELD)


@pytest.mark.parametrize(
    "changed, message",
    [
        # Without beam models.
        *(
            ({**WITHOUT, name: value}, f"{name} can only be used with beam_models")
            for name, value in {
                "beam_params": {},
                "beam_model_map": [0],
                "pointing": "phase_center",
                "parallactic_angle_site": "array",
                "sky_components": [],
            }.items()
        ),
        ({"beam_models": None}, "does not image .* or give beam_models"),
        ({**WITHOUT, "image_params": {**IV, "taylor_variable": "log_frequency"}}, "must be 'frequency' without beam_models, got 'log_frequency'"),
        ({**WITHOUT, "imager": "continuum_mvc_wide_field"}, "needs beam_models, got None"),
        # With them.
        ({"beam_models": []}, "an empty list"),
        ({"primary_beam_params": {"telescope": "vla"}}, "must be None with beam_models"),
        ({"primary_beam_limit": 0.0}, "primary_beam_limit must be at least 0.005 .* got 0.0"),
        ({"primary_beam_limit": 4e-3}, "at least 0.005"),
        ({"beam_params": {"beyond_radius": "zero"}}, "unknown keys"),
        ({"continuum_mode": "mfs"}, r"must be one of \('mvc',\) with beam_models; received 'mfs'"),
        ({"imager": "continuum_mvc_single_field", "image_params": IV}, "cannot be used with beam_models"),
        ({"image_params": {**IMAGE, "taylor_variable": "wavelength"}}, "taylor_variable.* must be one of .* got 'wavelength'"),
        ({"image_params": {**IMAGE, "list_dish_diameters": [25.0]}}, r"must not have \['list_dish_diameters'\]"),
        ({"mvc_model_update_approximation": "channel_psf"}, "mvc_model_update_approximation must be 'local_beam_moments'"),
        ({"imager_params": {"mvc_model_update_approximation": "channel_psf"}}, "must be 'local_beam_moments' .* got 'channel_psf'"),
        ({"visibility_memory_mode": "uv_grid_cache"}, "visibility_memory_mode must be 'recompute' .* 'uv_grid_cache'"),
        ({"wideband_primary_beam_memory_mode": "cache"}, "wideband_primary_beam_memory_mode must be 'recompute'"),
        ({"cache_directory": "cache"}, "cache_directory must be None with beam_models, got 'cache'"),
        ({"clear_cache": False}, "clear_cache must be True with beam_models, got False"),
        ({"cycle_acceleration": "cg_polish"}, "cycle_acceleration must be 'none' .* 'cg_polish'"),
        ({"gridder": "aw_projection", "primary_beam_limit": 5e-3}, "must be at least 0.006 with gridder='aw_projection'"),
        ({**WITHOUT, "gridder": "aw_projection"}, "gridder='aw_projection' applies a beam .* needs beam_models"),
    ],
)  # fmt: skip
def test_parameters_that_are_refused(changed, message):
    with pytest.raises(ValueError, match=message):
        check_residual_update({**CONFIG, **changed}, mode=CONTINUUM_SINGLE_FIELD)


@pytest.mark.parametrize("deconvolver, n_terms", [("mtmfs", 2), ("hogbom", 1)])
def test_the_second_level_of_a_model_update(deconvolver, n_terms):
    """With beam models MT-MFS has it, too. The other imagers refuse it."""

    def check(**changed):
        image_params = {**IV, "n_taylor_terms": n_terms}
        config = {**CONFIG, "deconvolver": deconvolver, "image_params": image_params}
        check_model_update({**config, **changed}, mode=CONTINUUM_SINGLE_FIELD)

    controls = {"cycle_control_params": {"refinement_fraction": 0.05}}
    check(**controls)
    for mode, imager in (
        ("mfs", "continuum_single_field"),
        ("mvc", "continuum_mvc_single_field"),
    ):
        message = f"refinement_fraction=0.05 is not used by the imager '{imager}'"
        with pytest.raises(ValueError, match=message):
            check(continuum_mode=mode, beam_models=None, **controls)


STAGE = {"imager": "continuum_mvc_wide_field"}
ONE_PSF = {"clean_box": (1, 5, 2, 9), "record_iteration_history": True}


@pytest.mark.parametrize(
    "config, controls",
    [
        (CONFIG, {"psf_region_size": 1e-3}),
        (CONFIG, {"psf_region_size": None, **ONE_PSF}),
        (CONFIG, {"clean_box": (-1, -1, -1, -1), "record_iteration_history": False}),
        # A stage gets the size that is used, or none.
        (STAGE, {"psf_region_size": 1e-3}),
        (STAGE, ONE_PSF),
    ],
)
def test_what_works_with_and_without_regions(config, controls):
    config = {**config, "deconvolver": "mtmfs", "cycle_control_params": controls}
    config["image_params"] = {**IMAGE, "n_taylor_terms": 2}
    check_model_update(config, mode=CONTINUUM_SINGLE_FIELD)


@pytest.mark.parametrize("name", ONE_PSF)
@pytest.mark.parametrize(
    "config, controls",
    [
        # The regions are the default of an application with beam models.
        (CONFIG, {}),
        (STAGE, {"psf_region_size": 1e-3}),
        ({**STAGE, "setup_products": {"regions_xds": object()}}, {}),
    ],
)
def test_what_needs_one_psf_for_the_whole_image(config, controls, name):
    config = {**config, "deconvolver": "mtmfs"}
    config["cycle_control_params"] = {**controls, name: ONE_PSF[name]}
    config["image_params"] = {**IMAGE, "n_taylor_terms": 2}
    with pytest.raises(ValueError, match=f"{name} = .*set psf_region_size=None"):
        check_model_update(config, mode=CONTINUUM_SINGLE_FIELD)


@pytest.mark.parametrize("name", ["regions_xds", "read_region"])
def test_regions_need_both_products(name):
    config = {**STAGE, "deconvolver": "mtmfs", "cycle_control_params": {}}
    config["image_params"] = {**IMAGE, "n_taylor_terms": 2}
    products = {"regions_xds": object(), "read_region": object()}
    config["setup_products"] = products
    check_model_update(config, mode=CONTINUUM_SINGLE_FIELD)
    config["setup_products"] = {**products, name: None}
    with pytest.raises(KeyError, match=f"setup_products must contain '{name}'"):
        check_model_update(config, mode=CONTINUUM_SINGLE_FIELD)


@pytest.mark.parametrize(
    "size, config, message",
    [
        (0.0, STAGE, "above 0 and at most pi rad, got 0.0"),
        (0.9 * field.CELL, STAGE, "at least one pixel of the image"),
        (1e-3, WITHOUT, "= 0.001 rad is only .* a continuum image with beam_models"),
    ],
)
def test_regions_that_are_refused(size, config, message):
    config = {"continuum_mode": "mvc", **config}
    config["cycle_control_params"] = {"psf_region_size": size}
    config["image_params"] = {**IV, "cell_size": [-field.CELL, field.CELL]}
    with pytest.raises(ValueError, match=f"psf_region_size .*{message}"):
        check_model_update(config, mode=CONTINUUM_SINGLE_FIELD)


def test_model_visibilities_are_not_written():
    with pytest.raises(ValueError, match="write_visibility_model_to_ps"):
        check_driver_workflow(
            {**CONFIG, "write_visibility_model_to_ps": True},
            mode=CONTINUUM_SINGLE_FIELD,
        )


@pytest.fixture(scope="module")
def observed():
    return continuum.observe((2.9e9, 3.0e9, 3.1e9), continuum.SOURCES[:1], n_time=1)


def _setup(ms_xdt, image_frequency, **options):
    params = continuum.image_params(2, image_frequency)
    img_xds = field.empty_image(ms_xdt.polarization.values, frequency=image_frequency)
    img_xds.frequency.attrs["frequency_boundaries"] = calculate_frequency_boundaries(
        [2.0e9, *image_frequency, 4.0e9]
    )
    before = img_xds.copy(deep=True)
    try:
        return continuum_wide_field_setup(
            {"ms_0": ms_xdt},
            img_xds,
            params,
            {"weighting": "natural"},
            [AIRY, AIRY],
            processing_set_data_group_name="base",
            **options,
        )
    finally:
        assert img_xds.data_vars.keys() == before.data_vars.keys()
        assert "WEIGHT_IMAGING" not in ms_xdt


@pytest.mark.parametrize(
    "image_frequency, factor, options, message",
    [
        ((3.0e9, 3.1e9), 1.0, {}, "one image channel for each call"),
        ((3.0e9,), 1.0, {}, "cover 0.0667 of its frequency.*make_frequency_groups"),
        # The w coordinate gets so large that the gridder must know it.
        ((3.0e9,), 50.0, {}, "w_projection"),
        ((3.0e9,), 1.0, {"imager": "continuum_mvc_single_field"}, "cannot be used with beam_models"),
        ((3.0e9,), 1.0, {"imager": "cube_single_field"}, "imager must be one of"),
        ((3.0e9,), 1.0, {"cycle_control_params": {"psf_region_size": 1e-9}}, "psf_region_size must be at least one pixel"),
    ],
)  # fmt: skip
def test_data_that_are_refused(observed, image_frequency, factor, options, message):
    ms_xdt = observed.copy(deep=True)
    if factor != 1.0:
        ms_xdt = ms_xdt.isel(frequency=slice(1, 2))
        ms_xdt.UVW.values[..., 2] *= factor
    with pytest.raises(ValueError, match=message):
        _setup(ms_xdt, image_frequency, **options)


def test_the_record_tells_how_the_sky_model_is_predicted(observed, diagnostic_warnings):
    """A data channel takes the tables at two frequencies. If there can be none for a channel
    of the image, all tasks take the direct sum."""
    fixed, turning = (
        [field.beam_dataset(model, "circular", valid_radius=1.0) for model in models]
        for models in (field.FIXED_BEAM_MODELS, field.BEAM_MODELS)
    )

    def check(beam_models, **params):
        return check_wide_field_data(
            {"ms_0": observed},
            field.empty_image(
                observed.polarization.values, frequency=observed.frequency.values
            ),
            {
                "beam_models": beam_models,
                "image_params": continuum.image_params(2, observed.frequency.values),
                "cycle_control_params": complete_cycle_control_params(
                    {"max_iter": 1000}, wide_field=True, deconvolver="mtmfs"
                ),
                "processing_set_data_group_name": "base",
                "deconvolver": "mtmfs",
                "visibility_prediction_params": params or None,
            },
            mode=CONTINUUM_SINGLE_FIELD,
        )

    assert check(fixed)["n_dft_pixels"] == 1_000_000
    few = {"n_dft_pixels": 3, "convolution_function_tolerance": 1e-3}
    record = check(fixed, **few)
    assert record["prediction"].startswith("direct sum over the 3 brightest pixels")
    without_tables = []
    with diagnostic_warnings(match="predicts all pixels .* up to 3072, .*elevation"):
        without_tables.append(check(turning, **few))
    # The products of two beam models at one frequency fit into the memory with this
    # tolerance. Those at two do not.
    with diagnostic_warnings(match="up to 3072, .* at two frequencies .* 4 pair"):
        without_tables.append(check(fixed, n_dft_pixels=3))
    for record in without_tables:
        assert record["prediction"] == "direct sum over the pixels of the sky model"
        assert prediction_params_of_tasks(few, record) == {"predict": "dft"}


def test_the_image_channels_and_the_terms(observed, caplog):
    """There must be as many image channels with data as terms, and the reference frequency
    should be in the band. The image has a record of what its terms are."""
    params = continuum.image_params(3, [2.95e9, 3.1e9])
    with pytest.raises(ValueError, match="n_taylor_terms': 3"):
        continuum.prepare([observed.copy(deep=True)], params)

    caplog.clear()
    params = {**params, "n_taylor_terms": 2, "reference_frequency": 2.5e9}
    img_xds, prepared = continuum.prepare([observed.copy(deep=True)], params)
    assert "Reference frequency is outside" in caplog.text
    # A residual update chooses how it predicts.
    assert "prediction" not in img_xds.attrs["measurement_equation"]
    assert "degridder" not in caplog.text
    assert img_xds.attrs["imager"] == "continuum_mvc_wide_field"
    # Two terms go through the values of two image channels.
    record = json.loads(json.dumps(img_xds.attrs["taylor_terms"]))
    assert record["largest_rotation_measure"] == {"0.01": None, "0.001": None}
    assert record["n_taylor_terms"] == 2 and record["reference_frequency"] == 2.5e9
    assert record["equation"].endswith("x = nu / reference_frequency - 1")
    first, second = record["image_channels"]
    assert first["center"] == 2.95e9 and second["mean_frequency"] == 3.1e9
    assert first["mean_frequency"] == pytest.approx(2.95e9, rel=1e-3)
    assert first["boundaries"][1] == pytest.approx(3.025e9)
    normalization = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    noise = record["noise"]
    assert noise["units"] == "Jy/beam"
    np.testing.assert_array_equal(
        [noise["SENSITIVITY"][stokes] for stokes in "IQUV"], normalization.SENSITIVITY.T
    )
    for name in ("SMALLEST_TERM_NOISE", "LARGEST_ORTHONORMAL_NOISE"):
        np.testing.assert_array_equal(noise[name], normalization[name])

    caplog.clear()
    params = continuum.image_params(1, [3.1e9], taylor_variable="log_frequency")
    ms_xdt = observed.isel(frequency=slice(2, 3)).copy(deep=True)
    img_xds, _ = continuum.prepare([ms_xdt], params)
    record = json.loads(json.dumps(img_xds.attrs["taylor_terms"]))
    assert record["image_channels"][0]["boundaries"] is None
    assert record["equation"].endswith("x = ln(nu / reference_frequency)")
    assert "Reference frequency is outside" in caplog.text


def test_the_groups_of_the_driver_are_never_too_wide():
    """So :func:`check_image_channel_width` accepts them."""
    band = np.linspace(2.0e9, 4.0e9, 641)
    centers = make_frequency_groups(band, 2)
    img_xds = field.empty_image(["RR"], frequency=centers)
    check_image_channel_width({"ms_0": xr.Dataset(coords={"frequency": band})}, img_xds)
    img_xds = field.empty_image(["RR"], frequency=centers[::2])
    with pytest.raises(ValueError, match=r"at 2.31\d*e\+09 Hz cover 0.107"):
        check_image_channel_width(
            {"ms_0": xr.Dataset(coords={"frequency": band[band < 3.8e9]})}, img_xds
        )
