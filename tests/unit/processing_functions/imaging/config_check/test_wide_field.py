"""Checks of imaging with beam models: each refused case, each warning, and the record.

The image has 48 x 64 pixels: its farthest pixel is 40 cells from the centre.
"""

import json

import numpy as np
import pytest
from scipy.constants import speed_of_light
from scipy.optimize import brentq
from scipy.special import j1

from astroviper.processing_functions.imaging.config_check import (
    CUBE_SINGLE_FIELD,
    check_residual_update,
)
from astroviper.processing_functions.imaging.config_check.wide_field import (
    check_wide_field_data,
    resolve_imaging_beam_params,
)
from tests.unit.processing_functions.imaging import exact_small_field as field

AIRY = {"func": "airy", "dish_diameter": 25.0, "max_rad_1GHz": None}
IV = {"polarization_coords": ["I", "V"]}
CONFIG = {
    "beam_models": [AIRY],
    "image_params": {"polarization_coords": ["I", "Q", "U", "V"]},
    "instrument_polarization_basis": "circular",
}
WAVELENGTH = speed_of_light / field.FREQUENCY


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
                "sky_components": [],
            }.items()
        ),
        ({"beam_models": AIRY}, TypeError, "must be a list of beam models"),
        ({"beam_models": "evla_s.arm.zarr"}, TypeError, "must be a list of beam models"),
        ({"beam_models": []}, ValueError, "an empty list"),
        ({"beam_models": [AIRY, 25.0]}, TypeError, "Unsupported beam model"),
        ({"primary_beam_params": {"telescope": "vla"}}, ValueError, "must be None with"),
        ({"cycle_control_params": {"primary_beam_limit": 0}}, ValueError, "at least 0.0001"),
        ({"cycle_control_params": {"primary_beam_limit": 1e-5}}, ValueError, "at least 0.0001"),
        ({"beam_params": {"beyond_radius": "zero"}}, ValueError, "unknown keys"),
        ({"beam_params": {"beyond_valid_radius": "cut"}}, ValueError, "beyond_valid_radius"),
        ({"beam_params": ["zero"]}, TypeError, "beam_params must be a mapping"),
        ({"beam_params": {"mueller_selection": [0, 3, 12, 15]}}, ValueError, r"\[0, 5, 10, 15\]"),
        ({"beam_params": {"mueller_selection": [0, 3]}, "image_params": IV}, ValueError, r"\[0, 15\]"),
        ({"image_params": {"polarization_coords": ["I"]}}, ValueError, "polarization_coords"),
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
        {"cycle_control_params": {"primary_beam_limit": 1e-4}},
        {"beam_models": None, "beam_params": None, "pointing": "pointing_table"},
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

    def run(change=None, largest_w=None, log_warnings=True, image=None, **config):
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
                "cycle_control_params": {"primary_beam_limit": 0.05},
                "processing_set_data_group_name": "base",
                "gridder": "w_projection",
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


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"change": without_geometry}, KeyError, "'ms_0'.*add_observation_geometry"),
        ({"image": {"direction_reference": "fk5"}}, ValueError, "must be in the frame.*'fk5'"),
        ({"change": lambda ms: move_phase_center(ms, time=1)}, ValueError, "one phase centre, got 2"),
        ({"change": lambda ms: move_phase_center(ms, 0.02)}, ValueError, "is 0.02 cells away"),
        ({"change": turn_around}, ValueError, "cells away"),
        ({"change": give_an_unknown_model}, ValueError, "beam_model_map"),
        ({"beam_models": [field.beam_dataset(field.BEAM_MODELS[0], "linear"), AIRY]}, ValueError, "receptors"),
        ({"clean_mask": np.ones((64, 48))}, ValueError, r"expected \(48, 64\)"),
    ],
)  # fmt: skip
def test_data_that_do_not_fit_the_image_are_refused(check, options, error, message):
    with pytest.raises(error, match=message):
        check(**options)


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
        "max_rad_1GHz": None,
        "largest_used_rad_1GHz": pytest.approx(HALF_POWER, rel=2e-3),
        "extrapolated": False,
    }
    assert record["largest_w_phase"] == pytest.approx(0.1, rel=5e-3)

    # The beams are 5 cells from the centre of the image, but for one antenna once.
    def point_elsewhere(ms_xdt):
        pointing = ms_xdt["observation_geometry_xds"].POINTING_RA_DEC
        pointing[:, :, 1] += 5 * field.CELL
        pointing[1, 4, 1] += 1.0

    moved = check(point_elsewhere, largest_w=w_of_phase(0.1, cells + 5), **limit)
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
    assert model["max_rad_1GHz"] == pytest.approx(15 * field.ARCMIN)
    assert model["largest_used_rad_1GHz"] == pytest.approx(120 * field.CELL, rel=1e-3)
    assert json.loads(json.dumps(record)) == record
    assert record["parallactic_angle_site"] == "antenna"
    assert record["polarization_frame"] == "north at the pixel"

    with diagnostic_warnings() as messages:
        record = check(beam_params={"beyond_valid_radius": "zero"}, **options)
    model = record["beam_models"][0]
    assert not messages and model["extrapolated"] is False
    assert model["largest_used_rad_1GHz"] == pytest.approx(15 * field.ARCMIN, rel=1e-3)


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
def test_the_image_has_the_record_and_the_log_has_no_warning(
    observed, diagnostic_warnings
):
    """A node task images each channel by itself: its warnings would come once for each."""
    with diagnostic_warnings() as messages:
        img_xds, _, _ = field.image([observed], cycle_controls={"max_iter": 0})
    record = img_xds.attrs["measurement_equation"]
    assert [model["extrapolated"] for model in record["beam_models"]] == [True, True]
    assert not messages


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
