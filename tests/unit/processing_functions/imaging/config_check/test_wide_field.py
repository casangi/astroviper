"""Checks of imaging with beam models: each refused case, each warning, and the record.

The image has 48 x 64 pixels: its farthest pixel is 40 cells from the centre.
"""

import json
import re
from functools import partial

import numpy as np
import pytest
import xarray as xr
from scipy.constants import speed_of_light
from scipy.optimize import brentq
from scipy.special import j1

from astroviper.processing_functions.imaging.config_check import (
    CUBE_SINGLE_FIELD,
    check_residual_update,
)
from astroviper.processing_functions.imaging.config_check.wide_field import (
    check_wide_field_data,
    most_visibilities,
    prediction_params_of_tasks,
    resolve_imaging_beam_params,
    resolve_visibility_prediction_params,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    complete_cycle_control_params,
)
from astroviper.processing_functions.visibility_prediction.data_effects import (
    effects_of_geometry,
)
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.visibility_prediction.test_data_effects import (
    OF_AVERAGED_CHANNELS,
)
from tests.utils.traced_memory import traced_memory

AIRY = {"func": "airy", "dish_diameter": 25.0, "max_rad_1GHz": None}
IV = {"polarization_coords": ["I", "V"]}
CONFIG = {
    "beam_models": [AIRY],
    "image_params": {"polarization_coords": ["I", "Q", "U", "V"]},
    "instrument_polarization_basis": "circular",
}
WAVELENGTH = speed_of_light / field.FREQUENCY
JONES_MATRICES = {
    "gridder": "aw_projection",
    "gridding_kernel_params": {"mueller_selection": [0, 5, 10, 15]},
}


def elements_of_gridder(*mueller_selection, gridder="aw_projection"):
    recipe = {"mueller_selection": list(mueller_selection)}
    return {"gridder": gridder, "gridding_kernel_params": recipe}


def predict_with(params=None, **keys):
    return {"visibility_prediction_params": params or keys}


def image_of(cell):
    """The parameters of an image whose farthest pixel is 50 cells from its centre."""
    size = {"image_size": [60, 80], "cell_size": [-cell, cell]}
    return {**CONFIG["image_params"], **size}


# ----------------------------------------------------------------------------
# parameters
# ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "changed, error, message",
    [
        *(
            ({"beam_models": None, name: value}, ValueError, f"{name} can only be used")
            for name, value in {
                "beam_params": {},
                "beam_model_map": [0],
                "pointing": "phase_center",
                "parallactic_angle_site": "array",
                "data_effects": ["aberration"],
                "sky_components": [],
                "visibility_prediction_params": {},
            }.items()
        ),
        ({"beam_models": AIRY}, TypeError, "must be a list of beam models"),
        ({"beam_models": "evla_s.arm.zarr"}, TypeError, "must be a list of beam models"),
        ({"beam_models": []}, ValueError, "an empty list"),
        ({"beam_models": [AIRY, 25.0]}, TypeError, "Unsupported beam model"),
        ({"primary_beam_params": {"telescope": "vla"}}, ValueError, "must be None with"),
        ({"cycle_control_params": {"primary_beam_limit": 0}}, ValueError, "at least 0.005"),
        ({"cycle_control_params": {"primary_beam_limit": 4e-3}}, ValueError, "at least 0.005"),
        ({"task_coords": {}}, KeyError, "a node task needs .*direction_reference"),
        ({"data_effects": "aberration"}, TypeError, "data_effects must be a list"),
        ({"data_effects": ["aberration", "speed"]}, ValueError, r"unknown names \['speed'\]"),
        ({"beam_params": {"beyond_radius": "zero"}}, ValueError, "unknown keys"),
        ({"beam_params": {"beyond_valid_radius": "cut"}}, ValueError, "beyond_valid_radius"),
        ({"beam_params": ["zero"]}, TypeError, "beam_params must be a mapping"),
        ({"beam_params": {"mueller_selection": [0, 3, 12, 15]}}, ValueError, r"\[0, 5, 10, 15\]"),
        ({"beam_params": {"mueller_selection": [0, 3]}, "image_params": IV}, ValueError, r"\[0, 15\]"),
        ({"image_params": {"polarization_coords": ["I"]}}, ValueError, "polarization_coords"),
        ({**JONES_MATRICES, "instrument_polarization_basis": "linear"}, ValueError, "all 16 elements for linear"),
        (elements_of_gridder(0, 15), ValueError, r"gridding_kernel_params\['mueller_selection'\] .* \[0, 5, 10, 15\], .* RR, RL, LR, LL .* got \[0, 15\]"),
        ({**elements_of_gridder(5, 10), "image_params": IV}, ValueError, r"\[0, 15\], the response of RR, LL to themselves, got \[5, 10\]"),
        (elements_of_gridder(0, 1, 5, 10, 15), ValueError, r"gridding_kernel_params\['mueller_selection'\] must hold .* has no \[2\]"),
        ({"gridder": "aw_projection", "gridding_kernel_params": {"n_w_layers": 0}}, ValueError, r"\['n_w_layers'\] must be >= 1, got 0"),
        (predict_with("dft"), TypeError, "visibility_prediction_params must be a mapping"),
        (predict_with(n_pixels=5), ValueError, r"unknown keys \['n_pixels'\]"),
        (predict_with(predict="degrid"), ValueError, "'dft', 'gridded' or None, got 'degrid'"),
        (predict_with(n_dft_pixels=-1), ValueError, r"\['n_dft_pixels'\] must be >= 0, got -1"),
        (predict_with(n_dft_pixels=1e5), TypeError, r"\['n_dft_pixels'\] must be an integer, got 100000.0"),
        (predict_with(convolution_function_tolerance=2e-5), ValueError, "from 3e-05 to 0.01, got 2e-05"),
        (predict_with(convolution_function_tolerance=1), ValueError, "from 3e-05 to 0.01, got 1"),
        (
            {**predict_with(predict="gridded"), "beam_params": {"mueller_selection": [0, 1, 5, 10, 15]}},
            ValueError,
            r"must be 'dft' or None, got 'gridded': .* beam_params\['mueller_selection'\] .* has no \[2\]",
        ),
        ({"image_params": image_of(15.0)}, ValueError, r"in radians: \[-15.0, 15.0\] is 3.09e\+06 and 3.09e\+06 arcsec"),
        ({"image_params": image_of(0.0202)}, ValueError, "reaches 1.01 rad"),
    ],
)  # fmt: skip
def test_parameters_that_are_refused(changed, error, message):
    with pytest.raises(error, match=message):
        check_residual_update({**CONFIG, **changed}, mode=CUBE_SINGLE_FIELD)


@pytest.mark.parametrize(
    "changed",
    [
        {},
        {"beam_models": ["evla_s.arm.zarr", AIRY], "beam_model_map": {"ea01": 1}},
        {"beam_params": {"mueller_selection": [0, 3, 12, 15]}, "image_params": IV},
        {"cycle_control_params": {"primary_beam_limit": 5e-3}},
        {"beam_models": None, "beam_params": None, "pointing": "pointing_table"},
        {"data_effects": ["aberration"]},
        {"image_params": image_of(0.0199)},
        {"beam_models": None, "image_params": image_of(0.025)},
        {
            **JONES_MATRICES,
            "image_params": {**CONFIG["image_params"], "fft_padding": 1.2},
        },
        {**elements_of_gridder(0, 15), "image_params": {**IV, "fft_padding": 1.2}},
        # The defaults take the direct sum where there can be no table.
        {"beam_params": {"mueller_selection": [0, 1, 5, 10, 15]}},
        predict_with(predict="gridded", n_dft_pixels=0),
        predict_with(predict="dft", convolution_function_tolerance=3e-5),
    ],
)
def test_parameters_that_are_accepted(changed):
    check_residual_update({**CONFIG, **changed}, mode=CUBE_SINGLE_FIELD)


def test_the_beam_goes_on_beyond_its_valid_radius_by_default():
    given = {"beyond_valid_radius": "zero"}
    assert resolve_imaging_beam_params(None)["beyond_valid_radius"] == "extrapolate"
    assert resolve_imaging_beam_params(given)["beyond_valid_radius"] == "zero"


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def observed():
    return field.observe(n_time=2, sources=field.SOURCES[:1])


@pytest.fixture
def check(observed):
    """``check_wide_field_data`` for a Measurement Set that ``change`` can change. The
    keywords are parameters of the imager and those of :func:`field.empty_image`."""

    def run(
        change=None,
        largest_w=None,
        log_warnings=True,
        image=None,
        cycle_control_params=None,
        **config,
    ):
        ms_xdt = observed.copy(deep=True)
        geometry = ms_xdt["observation_geometry_xds"]
        # Every antenna points at the phase centre.
        geometry.POINTING_RA_DEC[:] = geometry.PHASE_CENTER_RA_DEC
        if change is not None:
            change(ms_xdt)
        return check_wide_field_data(
            {"ms_0": ms_xdt},
            field.empty_image(ms_xdt.polarization.values, **(image or {})),
            {
                "beam_models": [AIRY, AIRY],
                "image_params": field.image_params(),
                "cycle_control_params": complete_cycle_control_params(
                    {"max_iter": 1000, **(cycle_control_params or {})}, wide_field=True
                ),
                "processing_set_data_group_name": "base",
                "gridder": "w_projection",
                "deconvolver": "asp",
                **config,
            },
            largest_w=None if largest_w is None else {"ms_0": largest_w},
            log_warnings=log_warnings,
        )

    return run


def without_geometry(ms_xdt):
    del ms_xdt["observation_geometry_xds"]


def move_phase_center(ms_xdt, cells=1.0, time=slice(None)):
    phase_center = ms_xdt["observation_geometry_xds"].PHASE_CENTER_RA_DEC
    phase_center[time, 1] += cells * field.CELL


def turn_around(ms_xdt):
    phase_center = ms_xdt["observation_geometry_xds"].PHASE_CENTER_RA_DEC
    phase_center[:] = [np.pi, 0.0] + phase_center * [1.0, -1.0]


def give_an_unknown_model(ms_xdt):
    ms_xdt["observation_geometry_xds"].BEAM_MODEL_MAP[3] = 2


def with_effects(*effects, motion=0.0):
    """What ``add_data_effects`` does to the geometry. The antennas move by ``motion``
    (arcmin) in an integration, and in the last one it is not known."""

    def change(ms_xdt):
        n_time = ms_xdt.sizes["time"]
        way = np.tile([0.0, motion * field.ARCMIN], (n_time, 1))
        way[-1] = np.nan
        of_effects = {
            "aberration": ("ARRAY_VELOCITY", np.zeros((n_time, 3))),
            "channel_width": ("CHANNEL_WIDTH", np.array(2e6)),
            "integration_time": ("UVW_ROTATION", np.zeros((n_time, 3))),
            "beam_motion": ("POINTING_MOTION", way),
        }
        geometry_xdt = ms_xdt["observation_geometry_xds"]
        for name in effects:
            variable, values = of_effects[name]
            dims = ("time", f"axis_of_{name}")[: values.ndim]
            geometry_xdt[variable] = xr.DataArray(values, dims=dims)
        assert effects_of_geometry(geometry_xdt.dataset) == list(effects)

    return change


ABERRATION = {"data_effects": ["aberration"]}


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"change": without_geometry}, KeyError, "'ms_0'.*add_observation_geometry"),
        (ABERRATION, ValueError, r"is \['aberration'\], but .*'ms_0' .* for \[\]: call add_data_effects"),
        ({"change": with_effects("aberration")}, ValueError, r"is \[\], but .*'ms_0' .* for \['aberration'\]"),
        ({"change": with_effects("aberration", "channel_width"), **ABERRATION}, ValueError, r"'ms_0' .* for \['aberration', 'channel_width'\]"),
        ({"image": {"direction_reference": "fk5"}}, ValueError, "must be in the frame.*'fk5'"),
        ({"change": lambda ms: move_phase_center(ms, time=1)}, ValueError, "one phase centre, got 2.*image_cube_mosaic"),
        ({"change": lambda ms: move_phase_center(ms, 0.02)}, ValueError, "is 0.02 cells away.*image_cube_mosaic"),
        ({"change": turn_around}, ValueError, "cells away"),
        ({"change": give_an_unknown_model}, ValueError, "beam_model_map"),
        ({"beam_models": [field.beam_dataset(field.BEAM_MODELS[0], "linear"), AIRY]}, ValueError, "receptors"),
        ({"clean_mask": np.ones((64, 48))}, ValueError, r"expected \(48, 64\)"),
        ({"instrument_polarization_basis": "linear"}, ValueError, "must be 'circular', that of .* 'ms_0', got 'linear'"),
        (elements_of_gridder(0, 15), ValueError, r"must have the elements \[0, 5, 10, 15\]"),
        ({"gridder": "a_projection", "beam_models": [{**AIRY, "func": "none", "max_rad_1GHz": 0.003}] * 2}, ValueError, "does not fall from its centre"),
        ({**elements_of_gridder(*range(16)), "beam_models": [{**AIRY, "dish_diameter": 0.25}] * 2}, ValueError, "too wide for a table .* behind the horizon"),
    ],
)  # fmt: skip
def test_data_that_do_not_fit_the_image_are_refused(check, options, error, message):
    with pytest.raises(error, match=message):
        check(**options)


def test_the_jones_matrices_in_a_gridder_have_no_elevation(check):
    """The round beam in the gridder does without this."""
    models, fixed = (
        [field.beam_dataset(model, "circular") for model in models]
        for models in (field.BEAM_MODELS, field.FIXED_BEAM_MODELS)
    )
    with pytest.raises(ValueError, match="model 0 .*elevation"):
        check(beam_models=models, **JONES_MATRICES)
    check(beam_models=models, gridder="aw_projection", gridding_kernel_params=None)
    check(beam_models=fixed, **JONES_MATRICES)
    # The models of the antennas count, not all of the list.
    check(beam_models=[*fixed, models[0]], **JONES_MATRICES)


@pytest.mark.parametrize("why", ["elevation", "ends at 0.00"])
def test_the_record_tells_how_the_sky_model_is_predicted(
    check, why, diagnostic_warnings
):
    """The image has 3072 pixels. The degridder can have no table with beams that depend on
    the elevation, nor with those that end with a step."""
    models, fixed = (
        [field.beam_dataset(model, "circular", valid_radius=1.0) for model in models]
        for models in (field.BEAM_MODELS, field.FIXED_BEAM_MODELS)
    )
    if why != "elevation":
        # At this radius the voltage of the beam is 13 % of its peak, in a sidelobe.
        models = [{**AIRY, "max_rad_1GHz": 0.02}] * 2
    with pytest.raises(ValueError, match=f"or None, got 'gridded': .*{why}"):
        check(beam_models=models, **predict_with(predict="gridded"))
    with diagnostic_warnings() as messages:
        gridded = check(beam_models=fixed, **predict_with(n_dft_pixels=100))
        by_default = check(beam_models=fixed)
        summed = check(
            beam_models=fixed, **predict_with(predict="dft", n_dft_pixels=100)
        )
        check(beam_models=models, **predict_with(predict="dft", n_dft_pixels=100))
        # The direct sum takes them all in any case.
        check(beam_models=models, **predict_with(n_dft_pixels=3072))
        clean_mask = np.zeros(field.IMAGE_SIZE, dtype=bool)
        clean_mask[24, 32] = True
        check(beam_models=models, clean_mask=clean_mask, **predict_with(n_dft_pixels=1))
        # Hogbom changes one pixel in each iteration for one of the four polarizations.
        by_deconvolver = [
            check(
                beam_models=beams,
                deconvolver=deconvolver,
                cycle_control_params={"max_iter": max_iter},
                **predict_with(n_dft_pixels=100),
            )["prediction"]
            for beams, deconvolver, max_iter in (
                (models, "hogbom", 25),
                (fixed, "hogbom", 26),
                (fixed, "asp", 25),
            )
        ]
    assert not messages
    assert gridded["prediction"] == (
        "direct sum over the 100 brightest pixels of the sky model, degridder with a "
        "tolerance of 0.0001 for the others"
    )
    assert summed["prediction"] == "direct sum over the pixels of the sky model"
    # The image has fewer pixels than the default number.
    assert by_default["prediction"] == summed["prediction"]
    assert gridded["n_dft_pixels"] == 100 and by_default["n_dft_pixels"] == 1_000_000
    assert prediction_params_of_tasks(None, by_default) == {"n_dft_pixels": 1_000_000}
    assert prediction_params_of_tasks({"predict": "gridded"}, gridded) == {
        "predict": "gridded",
        "n_dft_pixels": 100,
    }
    assert prediction_params_of_tasks(None, summed) == {"predict": "dft"}
    assert by_deconvolver == [
        summed["prediction"],
        gridded["prediction"],
        gridded["prediction"],
    ]
    with diagnostic_warnings(match=f"predicts all pixels .* up to 3072, .*{why}"):
        record = check(beam_models=models, **predict_with(n_dft_pixels=3071))
    assert record["prediction"] == summed["prediction"]


def test_the_number_of_pixels_in_the_direct_sum_follows_from_the_visibilities():
    """That of the channel with the most of them in all of the data, if the user gives none."""

    def n_dft_pixels(n_visibility, **params):
        params = resolve_visibility_prediction_params(params, {}, n_visibility)
        return params["n_dft_pixels"]

    # One channel of the VLASS: 864 times and 351 baselines.
    assert n_dft_pixels(864 * 351) == 1_000_000
    assert n_dft_pixels(3_100_000) == 100_000
    assert n_dft_pixels(3_100_000, n_dft_pixels=7) == 7
    assert n_dft_pixels(0) == 1_000_000
    assert n_dft_pixels(None) is None

    ps_xdt = {
        name: xr.Dataset(
            coords={
                "time": np.arange(n_time),
                "baseline_id": np.arange(n_baseline),
                "frequency": frequency,
            }
        )
        for name, n_time, n_baseline, frequency in (
            ("ms_0", 5, 10, [1.0e9, 1.1e9, 1.2e9]),
            ("ms_1", 2, 6, [1.1e9, 1.3e9]),
        )
    }
    assert most_visibilities(ps_xdt) == 50 + 12
    image_channel = {"ms_0": np.array([0, 0, -1]), "ms_1": np.array([0, 1])}
    assert most_visibilities(ps_xdt, image_channel) == 100 + 12
    n_time = {"ms_0": np.array([1, 2, 5]), "ms_1": np.array([0, 2])}
    assert most_visibilities(ps_xdt, image_channel, n_time) == 30
    assert most_visibilities(ps_xdt, n_time=n_time) == 50
    assert most_visibilities({}) == 0


def test_a_model_without_a_table_leaves_no_data_of_a_caller_in_memory():
    """The exception that refuses the table would hold them if it was kept."""
    linear = {
        "mueller_selection": [0, 5, 10, 15],
        "circular_receptors": False,
        "beam_model_map": [0],
        "beam_models": [{}],
    }

    def caller():
        data = np.ones(10**6)
        params = resolve_visibility_prediction_params(None, {"ms": linear})
        return params["predict"], data.sum()

    assert caller()[0] == "dft"
    _, held = traced_memory(caller)
    assert held < 1e5


def test_cells_without_a_sample_on_the_uv_grid_are_refused(check, observed):
    """The text tells the largest cells with which all samples are on the grid."""
    farther = np.abs(observed.UVW.values[..., :2]).max(axis=-1)
    # Half of the uv grid of 80 x 80 cells, without the kernel, which has 9 cells.
    edge = (40 - 4.5) / 80 * speed_of_light / field.FREQUENCY

    def with_cells(cell):
        params = {"image_size": [64, 64], "cell": cell}
        return check(image=params, image_params=field.image_params(**params))

    with_cells(0.99 * edge / farther.min())
    with pytest.raises(ValueError, match="at 3 GHz no sample is on the uv") as error:
        with_cells(1.01 * edge / farther.min())
    largest = float(re.search(r"at most (\S+) rad", str(error.value))[1])
    assert largest == pytest.approx(edge / farther.max(), rel=2e-3)


def test_a_phase_center_close_to_the_centre_of_the_image_is_accepted(check):
    check(lambda ms_xdt: move_phase_center(ms_xdt, 0.009))


def w_of_phase(turns, cells):
    """The ``|w|`` (m) whose phase is ``turns`` at a distance of ``cells``."""
    return turns * WAVELENGTH / (1.0 - np.sqrt(1.0 - (cells * field.CELL) ** 2))


def test_a_gridder_without_the_w_term_needs_a_small_w(check, diagnostic_warnings):
    def largest_w_phase(turns, gridder):
        # In the image the power of a dish of 1 m does not fall to the limit.
        small_dish = [{**AIRY, "dish_diameter": 1.0}] * 2
        record = check(
            largest_w=w_of_phase(turns, 40), gridder=gridder, beam_models=small_dish
        )
        return record["largest_w_phase"]

    with diagnostic_warnings() as messages:
        assert largest_w_phase(0.069, "anti_alias") == 0.069
        assert largest_w_phase(3.0, "w_projection") == 3.0
        assert largest_w_phase(3.0, "direct_fourier_transform") == 3.0
    assert not messages
    with diagnostic_warnings(match="'anti_alias' leaves out the w term.* 0.12 turns"):
        largest_w_phase(0.12, "anti_alias")
    with pytest.raises(ValueError, match="0.17 turns .*gridder='w_projection'"):
        largest_w_phase(0.17, "anti_alias")
    with pytest.raises(ValueError, match="0.17 turns .*gridder='aw_projection'"):
        largest_w_phase(0.17, "a_projection")


def test_w_comes_from_the_data(check, observed):
    record = check(beam_models=[{**AIRY, "dish_diameter": 1.0}] * 2)
    phase = np.abs(observed.UVW.values[..., 2]).max() / w_of_phase(1.0, 40)
    assert record["largest_w_phase"] == pytest.approx(phase, rel=6e-3)  # rounded


# An Airy disk falls to half of its power at 0.5145 wavelengths / diameter.
HALF_POWER = 0.51450 * speed_of_light / 25.0 / 1e9  # rad at 1 GHz


def test_the_beam_is_used_up_to_the_limit_of_the_primary_beam(check):
    limit = {"cycle_control_params": {"primary_beam_limit": 0.5}}
    cells = HALF_POWER * 1e9 / field.FREQUENCY / field.CELL
    record = check(largest_w=w_of_phase(0.1, cells), **limit)
    assert [model["number"] for model in record["beam_models"]] == [0, 1]
    assert record["beam_models"][1] == {
        "number": 1,
        "name": "airy, 25 m",
        "n_antenna": 4,
        "effects": [],
        "max_rad_1GHz": None,
        "largest_used_rad_1GHz": pytest.approx(HALF_POWER, rel=2e-3),
        "extrapolated": False,
    }
    assert record["largest_w_phase"] == pytest.approx(0.1, rel=5e-3)

    # An antenna without data can have no direction.
    def without_direction(where, ms_xdt):
        ms_xdt["observation_geometry_xds"].POINTING_RA_DEC[where] = np.nan

    for where in ((0, 2), slice(None)):
        change = partial(without_direction, where)
        assert check(change, largest_w=w_of_phase(0.1, cells), **limit) == record

    # The beams are 5 cells from the centre of the image, but for one antenna once and for
    # another one that has no baseline.
    def point_elsewhere(ms_xdt):
        pointing = ms_xdt["observation_geometry_xds"].POINTING_RA_DEC
        pointing[:, :, 1] += 5 * field.CELL
        pointing[1, 4, 1] += 1.0
        pointing[:, 1, 1] += 1.0
        name = ms_xdt["antenna_xds"].antenna_name.values[1]
        ms_xdt.dataset = ms_xdt.dataset.isel(
            baseline_id=(ms_xdt.baseline_antenna1_name.values != name)
            & (ms_xdt.baseline_antenna2_name.values != name)
        )

    moved = check(point_elsewhere, largest_w=w_of_phase(0.1, cells + 5), **limit)
    record["beam_models"][1]["n_antenna"] -= 1
    assert moved["beam_models"] == record["beam_models"]
    assert moved["largest_w_phase"] == pytest.approx(0.1, rel=5e-3)


def test_a_sidelobe_above_the_limit_is_used(check):
    """The first one of an Airy disk has 1.7 % of the power at the centre."""
    x = brentq(lambda x: (2.0 * j1(x) / x) ** 2 - 0.01, 5.2, 7.0)  # behind its peak
    record = check(
        beam_models=[{**AIRY, "dish_diameter": 100.0}] * 2,
        cycle_control_params={"primary_beam_limit": 0.01},
    )
    radius = x / np.pi * speed_of_light / 100.0 / 1e9
    assert record["beam_models"][0]["largest_used_rad_1GHz"] == pytest.approx(
        radius, rel=2e-3
    )


def test_a_task_finds_for_its_channels_what_the_application_found(check):
    frequency = np.array([1.5e9, 1.51e9, 2.2e9, 3.0e9, 3.04e9])

    def of_channels(channels):
        def set_channels(ms_xdt):
            ms_xdt.dataset = ms_xdt.dataset.isel(
                frequency=np.zeros(len(channels), int)
            ).assign_coords(frequency=frequency[channels])

        record = check(
            set_channels,
            largest_w=300.0,
            image={"frequency": frequency[channels]},
            beam_models=[field.beam_dataset(m, "circular") for m in field.BEAM_MODELS],
            cycle_control_params={"primary_beam_limit": 0.3},
        )
        return [
            record["largest_w_phase"],
            *(model["largest_used_rad_1GHz"] for model in record["beam_models"]),
        ]

    of_tasks = [of_channels([channel]) for channel in range(5)]
    assert of_channels(list(range(5))) == np.max(of_tasks, axis=0).tolist()


def test_a_clean_mask_takes_the_place_of_the_limit(check):
    """At 21 cells the beam falls to the limit: the first pixels are closer."""

    def largest_w_phase(largest_w):
        record = check(
            largest_w=largest_w,
            clean_mask=mask,
            cycle_control_params={"primary_beam_limit": 0.5},
        )
        return record["largest_w_phase"]

    mask = np.zeros(field.IMAGE_SIZE, dtype=bool)
    assert largest_w_phase(1e6) == 0
    mask[27, 28:33] = True  # 3 cells from the centre along l and up to 4 along m
    assert largest_w_phase(w_of_phase(0.1, 5)) == pytest.approx(0.1, rel=5e-3)
    mask[24, 62] = True
    assert largest_w_phase(w_of_phase(0.1, 30)) == pytest.approx(0.1, rel=5e-3)


def test_the_record_tells_how_the_image_is_made(check):
    """All parameters, with their defaults, and the known sources."""
    direction = field.source_ra_dec(field.CENTER, (60.3, 32.0))  # 36.3 cells away
    stokes = np.array([[1.5, 0.0, 0.2, -0.5], [3.5, 0.0, 0.0, 0.5]])
    record = check(
        image={"frequency": (2.9e9, field.FREQUENCY)},
        beam_params={"mueller_selection": [0, 5, 10, 15]},
        cycle_control_params={"primary_beam_limit": 0.3},
        sky_components=[
            {"kind": "point", "stokes": stokes, "ra_dec": direction, "name": "3C 0"},
            {"kind": "disk", "flux": 0.5, "ra_dec": field.CENTER, "major": 1e-4, "minor": 1e-4},
        ],
    )  # fmt: skip
    assert json.loads(json.dumps(record)) == record
    assert {
        name: record[name]
        for name in ("gridder", "beam_params", "pointing", "pointing_offset", "parallactic_angle_site", "primary_beam_limit", "polarization_threshold_fraction", "polarization_frame", "sky_components")
    } == {
        "gridder": "w_projection",
        "beam_params": {"mueller_selection": [0, 5, 10, 15], "frequency_interpolation": "linear", "beyond_valid_radius": "extrapolate"},
        "pointing": "pointing_table",
        "pointing_offset": 0.0,
        "parallactic_angle_site": "antenna",
        "primary_beam_limit": 0.3,
        "polarization_threshold_fraction": 0.5,
        "polarization_frame": "north at the pixel; in the imaging cycles the axis m of the image",
        "sky_components": [
            {"kind": "point", "name": "3C 0", "ra_dec": direction.tolist(), "largest_flux": 3.5},
            {"kind": "disk", "name": None, "ra_dec": list(field.CENTER), "largest_flux": 0.5},
        ],
    }  # fmt: skip
    # The known source is beyond the radius at which the beam falls to 0.3.
    used = [model["largest_used_rad_1GHz"] for model in record["beam_models"]]
    assert used == pytest.approx([36.3 * 3.0 * field.CELL] * 2, rel=1e-3)
    assert "sky_components" not in check()


def test_a_beam_beyond_its_valid_radius(check, diagnostic_warnings):
    options = {
        "beam_models": [field.beam_dataset(m, "circular") for m in field.BEAM_MODELS],
        "largest_w": 0.0,
    }
    with diagnostic_warnings() as messages:
        record = check(**options)
        check(log_warnings=False, **options)
    assert [str(item.message).split(".")[0] for item in messages] == [
        f"The beam model {i} (synthetic) is for a radius of 5 arcmin at 3 GHz, and the "
        "image uses it to 13"
        for i in range(2)
    ]
    assert all("is extrapolated" in item.message for item in messages)
    model = record["beam_models"][0]
    assert model["extrapolated"] is True
    assert model["effects"] == ["squint", "leakage", "rotation"]
    assert model["max_rad_1GHz"] == pytest.approx(15 * field.ARCMIN)
    assert model["largest_used_rad_1GHz"] == pytest.approx(120 * field.CELL, rel=1e-3)

    with diagnostic_warnings() as messages:
        record = check(beam_params={"beyond_valid_radius": "zero"}, **options)
    model = record["beam_models"][0]
    assert not messages and model["extrapolated"] is False
    assert model["largest_used_rad_1GHz"] == pytest.approx(15 * field.ARCMIN, rel=1e-3)


def pointing_at(arcmin):
    """A change of the data: all antennas point so far from the centre of the image."""

    def change(ms_xdt):
        ms_xdt["observation_geometry_xds"].POINTING_RA_DEC[..., 1] += (
            arcmin * field.ARCMIN
        )

    return change


@pytest.mark.parametrize(
    "options, message, used",
    [
        ({}, r"it to 18.* extrapolated. The sky_components 1 \(far\) are beyond it. .*'zero'", 18),
        ({"beam_params": {"beyond_valid_radius": "zero"}}, r"ends 15 arcmin .*, before the sky_components 1 \(far\)", 15),
        ({"beam_models": [{**AIRY, "max_rad_1GHz": 45 * field.ARCMIN}] * 2}, r"ends 15 arcmin .* larger max_rad_1GHz", 15),
        ({"beam_models": [AIRY, AIRY]}, None, 18),
    ],
)  # fmt: skip
def test_known_sources_beyond_the_radius_of_a_beam(
    check, diagnostic_warnings, options, message, used
):
    """The second source is 14 arcmin from the centre and up to 18 from a pointing."""
    models = [
        field.beam_dataset(m, "circular", valid_radius=15 * field.ARCMIN)
        for m in field.BEAM_MODELS
    ]
    near, far = (
        {
            "kind": "point",
            "flux": 1.0,
            "ra_dec": field.source_ra_dec(field.CENTER, (24, 32 + 3 * arcmin)),
            "name": name,
        }
        for name, arcmin in (("near", 10), ("far", 14))
    )
    with diagnostic_warnings() as messages:
        record = check(
            pointing_at(4),
            **{"beam_models": models, "largest_w": 0.0, **options},
            sky_components=[near, far],
        )
    assert record["beam_models"][0]["largest_used_rad_1GHz"] == pytest.approx(
        3 * used * field.ARCMIN, rel=1e-3
    )
    messages = [item.message for item in messages]
    assert len(messages) == (0 if message is None else 2)
    for i, found in enumerate(messages):
        assert found.startswith(f"The beam model {i} (") and re.search(message, found)


def test_antennas_that_do_not_point_at_the_field(check, diagnostic_warnings):
    """The power of the beam is 0.5 at 7 arcmin."""
    with diagnostic_warnings() as messages:
        record = check(pointing_at(6), largest_w=w_of_phase(0.1, 40))
    assert not messages
    assert record["pointing_offset"] == pytest.approx(6 * field.ARCMIN, rel=1e-2)
    # The beams reach beyond the farthest pixel.
    assert record["largest_w_phase"] == pytest.approx(0.1, rel=5e-3)
    with diagnostic_warnings(
        match="'ms_0' point about 10 arcmin .* 0.2.* pointing='phase_center'"
    ):
        check(pointing_at(10))


@pytest.mark.parametrize("motion, is_long", [(6.0, False), (7.5, True)])
def test_motion_of_the_beams_that_is_not_known_or_too_long(
    check, diagnostic_warnings, motion, is_long
):
    """Half of the width of a beam is 6.9 arcmin. All effects of the data are in the
    record."""
    with diagnostic_warnings() as messages:
        record = check(
            with_effects(*OF_AVERAGED_CHANNELS, motion=motion),
            beam_models=[{**AIRY, "dish_diameter": 12.0}, AIRY],
            data_effects=OF_AVERAGED_CHANNELS,
        )
    assert record["data_effects"] == OF_AVERAGED_CHANNELS
    messages = [item.message for item in messages if "beam_motion" in item.message]
    n_time = 2
    assert f"1 of the {n_time} integrations have no motion" in messages[0]
    assert len(messages) == 1 + is_long
    if is_long:
        assert f"in 1 of the {n_time} integrations the antennas move" in messages[1]
        assert f"by up to {motion:.3g} arcmin" in messages[1]


def test_a_beam_model_for_another_dish(check, diagnostic_warnings):
    """The effective diameter of an analytic model of ALMA is 10.7 m."""

    def with_dishes(ms_xdt):
        antenna_xds = ms_xdt["antenna_xds"].dataset
        diameter = np.array([12.0, 7.0, 12.0, 7.0, 25.0, 12.0, 25.0, np.nan, 0.0])
        ms_xdt["antenna_xds"].dataset = antenna_xds.assign(
            ANTENNA_DISH_DIAMETER=("antenna_name", diameter)
        )

    model = field.beam_dataset(field.BEAM_MODELS[0], "circular", valid_radius=1.0)
    with diagnostic_warnings() as messages:
        check(with_dishes, beam_models=[{**AIRY, "dish_diameter": 10.7}, model])
    (of_airy_disk, of_dataset) = (item.message for item in messages)
    assert "(airy, 10.7 m) is for a dish of 10.7 m" in of_airy_disk
    assert "the antennas ea03 have 7 m. beam_model_map" in of_airy_disk
    assert "for a dish of 25 m, and the antennas ea01 have 7 m" in of_dataset


def test_leakage_from_stokes_parameters_that_the_image_does_not_have(
    check, diagnostic_warnings
):
    def messages_of(correlations, selection):
        def select(ms_xdt):
            ms_xdt.dataset = ms_xdt.dataset.isel(polarization=correlations)

        with diagnostic_warnings() as messages:
            check(
                select,
                beam_models=[
                    field.beam_dataset(field.BEAM_MODELS[0], "circular"),
                    AIRY,
                ],
                beam_params={
                    "beyond_valid_radius": "zero",
                    "mueller_selection": selection,
                },
            )
        return [item.message for item in messages]

    assert messages_of([0, 1, 2, 3], range(16)) == []
    assert messages_of([0, 3], [0, 3, 12, 15]) == []
    (message,) = messages_of([0, 3], range(16))
    assert message.startswith("The beam models synthetic have leakage.")


# ----------------------------------------------------------------------------
# imager
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("log_warnings", [True, False])
def test_the_image_has_the_record_and_the_log_the_warnings(
    observed, diagnostic_warnings, log_warnings
):
    """A node task images each channel by itself: its warnings would come once for each."""
    with diagnostic_warnings() as messages:
        img_xds, _, _ = field.image(
            [observed], cycle_controls={"max_iter": 0}, log_warnings=log_warnings
        )
    record = img_xds.attrs["measurement_equation"]
    assert [model["extrapolated"] for model in record["beam_models"]] == [True, True]
    assert len(messages) == (2 if log_warnings else 0)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda ms_xdt, img_xds: move_phase_center(ms_xdt), "is 1 cells away"),
        (
            lambda ms_xdt, img_xds: img_xds.attrs.clear(),
            "need an image with a reference",
        ),
    ],
)
def test_a_refused_call_of_the_imager_changes_nothing(observed, change, message):
    arguments, options = field.image_arguments([observed])
    change(arguments[0]["ms_0"], arguments[1])
    before = [argument.copy(deep=True) for argument in arguments[:2]]
    with pytest.raises(ValueError, match=message):
        field.image_cube_single_field(*arguments, **options)
    assert arguments[0].identical(before[0]) and arguments[1].identical(before[1])
