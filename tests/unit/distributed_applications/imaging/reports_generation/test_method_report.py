"""Unit tests for the method of a run in words
(astroviper.distributed_applications.imaging.reports_generation.method_report)."""

import types

import numpy as np
import pytest

from astroviper.distributed_applications.imaging.reports_generation import method_report
from tests.utils.imaging_runs import (
    ARCSEC,
    LIMIT,
    images_of_a_run,
    report_of,
    table_with,
)
from tests.utils.reports import RecordedReport


@pytest.mark.parametrize(
    "parameters, expected",
    [
        (
            {"gridder": "w_projection", "deconvolver": "asp"},
            {
                "Transform": "w projection",
                "Weights": "natural",
                "Deconvolver": "Asp (Coral)",
                "Clean mask": "none: the whole image",
            },
        ),
        (
            {
                "deconvolver": "asp",
                "cycle_control_params": {"asp_residual_components": False},
                "auto_mask_params": {"noise_threshold": 4.0},
                "imaging_weights_params": {"weighting": "briggs", "robust": 0.5},
            },
            {
                "Transform": "gridding with an anti-aliasing kernel",
                "Weights": "Briggs, robust 0.5",
                "Deconvolver": "Asp",
                "Clean mask": "automatic: what is above 4 \N{MULTIPLICATION SIGN} the noise "
                "and above 3 \N{MULTIPLICATION SIGN} the largest sidelobe of the largest "
                "residual, grown down to 1.5 \N{MULTIPLICATION SIGN} the noise; only "
                "positive emission",
            },
        ),
        (
            {"gridder": "direct_fourier_transform", "clean_mask": "box.npy"},
            {
                "Transform": "direct Fourier transform, without a grid",
                "Weights": "natural",
                "Deconvolver": "H\N{LATIN SMALL LETTER O WITH DIAERESIS}gbom CLEAN "
                "(hogbom)",
                "Clean mask": "given: box.npy",
            },
        ),
    ],
)
def test_method_in_words(parameters, expected):
    images = types.SimpleNamespace(primary_beam_limit=LIMIT, axis="frequency")
    levels = {"Levels of a model update": "one level"}
    rows = dict(method_report.method_rows(images, parameters))
    assert rows == {**expected, **levels}
    of_the_data = dict(method_report.method_rows(images, parameters, False))
    nothing = {
        "Deconvolver": "none",
        "Levels of a model update": "",
        "Clean mask": "none",
    }
    assert of_the_data == {**expected, **nothing}


@pytest.mark.parametrize(
    "auto_mask_params, level, signs",
    [
        (
            {},
            "2 \N{MULTIPLICATION SIGN} the largest sidelobe of the largest residual (in "
            "Stokes I of the largest positive one)",
            "positive emission in I, both signs in Q, U and V",
        ),
        (
            {"sidelobe_threshold": 2.5, "negative_threshold": 7.0},
            "2.5 \N{MULTIPLICATION SIGN} the largest sidelobe of the largest residual",
            "negative emission above 7 \N{MULTIPLICATION SIGN} the noise, too",
        ),
        (
            {"negative_threshold": 0.0},
            "2 \N{MULTIPLICATION SIGN} the largest sidelobe of the largest positive "
            "residual",
            "only positive emission",
        ),
    ],
)
def test_automatic_mask_with_beam_models(auto_mask_params, level, signs):
    """The defaults are those of the imagers with beam models, not those of ``tclean``."""
    parameters = {"beam_models": [], "auto_mask_params": auto_mask_params}
    images = types.SimpleNamespace(primary_beam_limit=LIMIT, axis="frequency")
    assert dict(method_report.method_rows(images, parameters))["Clean mask"] == (
        f"automatic: what is above 5 \N{MULTIPLICATION SIGN} the noise and above {level}, "
        f"grown down to 1.5 \N{MULTIPLICATION SIGN} the noise; {signs}"
    )


@pytest.mark.parametrize(
    "controls, more, expected",
    [
        (
            {"threshold": 1e-3},
            {},
            "two: at least 0.5 of the largest residual for new sources, 0.1 for the point "
            "sources that the model has",
        ),
        (
            {"refinement_fraction": 0.05, "min_psf_fraction": 0.3},
            {},
            "two: at least 0.3 of the largest residual for new sources, 0.05 for the point "
            "sources that the model has",
        ),
        ({"threshold": 0.0}, {}, "one level"),
        ({"threshold": 1e-3, "refinement_fraction": None}, {}, "one level"),
        ({"threshold": 1e-3}, {"deconvolver": "asp"}, "one level"),
    ],
)
def test_levels_of_a_model_update(controls, more, expected):
    """With beam models two levels are the default of Hogbom, if there is a threshold."""
    parameters = {"beam_models": [], "cycle_control_params": controls, **more}
    images = types.SimpleNamespace(primary_beam_limit=LIMIT, axis="frequency")
    rows = dict(method_report.method_rows(images, parameters))
    assert rows["Levels of a model update"] == expected


@pytest.mark.parametrize(
    "parameters, area, limit",
    [
        ({}, "the whole image", 0.2),
        ({"cycle_control_params": {"primary_beam_limit": 0.0}}, "the whole image", 0.2),
        ({"beam_models": []}, "where the primary beam is at or above 0.05", 0.05),
        (
            {"beam_models": [], "cycle_control_params": {"primary_beam_limit": 0.01}},
            "where the primary beam is at or above 0.01",
            0.01,
        ),
        ({"primary_beam_limit": 0.3}, "where the primary beam is at or above 0.3", 0.3),
    ],
)
def test_where_a_run_without_a_mask_seeks_emission(parameters, area, limit):
    """A cube without beam models seeks it in the whole image, and corrects the image down
    to 0.2 of the primary beam; a continuum run has one limit for both."""
    assert method_report.searched_area(parameters) == area
    assert method_report.primary_beam_limit(parameters) == limit


EFFECTS = [
    "w term",
    "Primary beam",
    "Squint",
    "Off-axis leakage",
    "Beam rotation",
    "Pointing of the antennas",
    "Direction of Q and U",
]
# The effects that the simulator leaves out by default.
OF_MEASURED_DATA = [
    "Motion of the Earth (aberration)",
    "Mean over a channel",
    "Smoothing of the channels (Hanning)",
    "Mean over an integration",
    "Motion of the antennas in an integration",
]


def _corrections(parameters, models=None, stokes="IQUV", corrected=True, **more):
    """The rows of the effects of the instrument. ``models`` holds the name and the effects
    of each beam model of a run, and ``more`` other entries of its record."""
    record = None
    if models is not None:
        names = ("name", "effects")
        models = [dict(zip(names, m, strict=False)) for m in models]
        record = {"beam_models": models, **more}
    rows = method_report.correction_rows(
        types.SimpleNamespace(
            corrected=corrected,
            stokes=list(stokes),
            axis="frequency",
            phase_centers=None,
            frequency=np.array([3e9]),
            data_frequency=None,
        ),
        parameters,
        method_report.grid_of_run(parameters),
        record,
    )
    assert [effect for effect, _ in rows] == EFFECTS + OF_MEASURED_DATA
    # Without the input there are no sizes.
    assert {text for _, text in rows[len(EFFECTS) :]} == {"not corrected"}
    return dict(rows[: len(EFFECTS)])


def test_corrections_without_beam_models():
    rows = _corrections({})
    assert rows.pop("Primary beam") == (
        "not corrected in the visibilities; the restored image is divided by one Airy "
        "disk for all antennas"
    )
    assert set(rows.values()) == {"not corrected"}
    assert _corrections({"gridder": "w_projection"})["w term"] == (
        "corrected by the gridder, to the error of its kernel"
    )
    assert _corrections({"gridder": "direct_fourier_transform"})["w term"] == (
        "corrected, exactly for each baseline and pixel"
    )
    polynomial = {"primary_beam_params": {"telescope": "vla"}}
    assert _corrections(polynomial, corrected=False)["Primary beam"] == (
        "not corrected: the images are the sky times one round beam for all antennas"
    )
    assert _corrections({}, stokes="IV")["Direction of Q and U"] == (
        "no Q and U in the image"
    )


def test_corrections_with_beam_models():
    vla = ("evla_s", ["squint", "leakage", "rotation"])
    each = "for each antenna and integration"
    projection = {"gridder": "w_projection"}
    assert _corrections(projection, [vla]) == {
        "w term": "corrected, exactly for each baseline and pixel in the prediction",
        "Primary beam": "corrected at each frequency, with one beam model for all "
        "antennas (evla_s); the restored image is divided by the primary beam",
        "Squint": "corrected, with a beam for each receptor",
        "Off-axis leakage": "corrected, with all 16 Mueller terms",
        "Beam rotation": f"corrected, with the parallactic angle {each}",
        "Pointing of the antennas": f"corrected, from the pointing table, {each}",
        "Direction of Q and U": "corrected, to north at each pixel",
    }
    for turns, text in (
        (1.33, "in the prediction; its largest phase is 1.33 turns"),
        (0.0, "none: its phase is 0 in all data"),
        (1.8e-16, "none: its phase is 0 in all data"),
    ):
        rows = _corrections(projection, [vla], largest_w_phase=turns)
        assert rows["w term"].endswith(text)
    # An analytic model is named after its function and its dish.
    assert _corrections({}, [("none, 25 m", [])])["Primary beam"] == (
        "none: the beam of the antennas is 1 everywhere"
    )
    many = _corrections({}, [(name, []) for name in "aabcdef"])["Primary beam"]
    assert "7 beam models for the antennas (a, b, c, d, 2 others);" in many
    # The two parallel hands, a gridder without the w term and no pointing table.
    rows = _corrections({"pointing": "phase_center"}, [vla], "IQ", corrected=False)
    assert rows["w term"].endswith("in the prediction; the gridder leaves it out")
    assert rows["Primary beam"].endswith(
        "; the images are the sky times the primary beam"
    )
    assert rows["Off-axis leakage"] == (
        "not corrected: that needs Stokes I, Q, U and V in the image"
    )
    assert rows["Pointing of the antennas"] == (
        "not corrected: all antennas at the phase centre"
    )
    assert rows["Direction of Q and U"] == (
        "corrected in part: the turn to north needs both Q and U"
    )


@pytest.mark.parametrize(
    "models, squint, leakage",
    [
        ([("airy, 25 m", [])], "not in the beam model", "not in the beam model"),
        (
            [("ray traced", ["squint", "rotation"])],
            "corrected, with a beam for each receptor",
            "not in the beam model",
        ),
        (
            [("a", []), ("b", ["leakage", "rotation"]), ("b", [])],
            "not in the beam models",
            "corrected, with all 16 Mueller terms",
        ),
        (
            [("of an older run",)],
            "corrected, with a beam for each receptor, as far as it is in the beam models",
            "corrected, with all 16 Mueller terms, as far as it is in the beam models",
        ),
    ],
)
def test_effects_that_are_not_in_the_beam_models(models, squint, leakage):
    rows = _corrections({}, models)
    assert (rows["Squint"], rows["Off-axis leakage"]) == (squint, leakage)


@pytest.mark.parametrize(
    "terms, expected",
    [
        ([0, 5, 10, 15], "not corrected: only the Mueller terms without leakage"),
        (range(0, 16, 5), "not corrected: only the Mueller terms without leakage"),
        ([0, 1, 5, 10, 15], "corrected in part, with 5 of the 16 Mueller terms"),
    ],
)
def test_selected_mueller_terms(terms, expected):
    parameters = {"beam_params": {"mueller_selection": terms}}
    rows = _corrections(parameters, [("evla_s", ["leakage", "rotation"])])
    assert rows["Off-axis leakage"] == expected


def test_sizes_of_the_effects_of_measured_data():
    """They are those for a source one width of the beam of a dish from the phase centre, in
    a small image at its corner, and in a mosaic 0.42 of the width away."""
    pixel = np.arange(-1024, 1024) * ARCSEC
    images = types.SimpleNamespace(
        frequency=np.array([2e9, 4e9]),
        data_frequency=None,
        corrected=True,
        stokes=["I"],
        axis="frequency",
        l=-pixel,
        m=pixel,
        phase_centers=None,
    )
    run_input = types.SimpleNamespace(
        channel_width=1e6,
        integration_time=3.0,
        longest_baseline=1.1e4,
        dish_diameter=25.0,
        pointing_motion=None,
    )

    def rows(**changes):
        """Of the images and the input with other values."""
        given = types.SimpleNamespace(**{**vars(run_input), **changes})
        record = {"beam_models": [{"name": "a"}], "data_effects": ["integration_time"]}
        grid = method_report.grid_of_run({})
        found = method_report.correction_rows(images, {}, grid, record, given)
        return dict(found[-len(OF_MEASURED_DATA) :])

    # 1.1 wavelengths over 25 m.
    of_field = rows()
    place = "of a source 15.1 arcmin from the phase centre on the longest"
    of_channel = of_field["Mean over a channel"]
    assert of_channel.startswith("not corrected. The mean over 1 MHz takes 4e-2 of")
    assert place in of_channel and "(11 km)" in of_channel
    assert of_field["Mean over an integration"].startswith(
        "corrected. In 3 s the Earth"
    )
    assert of_field["Motion of the antennas in an integration"] == (
        "not corrected. The motion of the antennas is not known."
    )
    images.l = images.l / 4
    images.m = images.m / 4
    assert "a source 6.03 arcmin from" in rows()["Mean over a channel"]
    images.phase_centers = object()
    of_mosaic = rows(pointing_motion=90 * ARCSEC, channel_width=None)
    assert of_mosaic["Mean over a channel"] == (
        "not corrected. The width of the channels is not known. This is only for channels "
        "that are means over their width. Those of the VLA and of ALMA that nobody "
        "averaged, also not the correlator, have no such loss, or that of smoothed "
        "channels."
    )
    assert (
        "The antennas move by 1.5 arcmin over the sky in an integration, and a "
        in (of_mosaic["Motion of the antennas in an integration"])
    )
    assert "source 6.35 arcmin from" in of_mosaic["Motion of the Earth (aberration)"]
    # What the data do not tell leaves no sizes.
    for unknown in ({"dish_diameter": None}, {"longest_baseline": np.nan}):
        assert rows(**unknown)["Motion of the Earth (aberration)"] == "not corrected"


def test_the_summary_tells_what_is_corrected():
    """The effects stand in one group of its table, and below it those that no run
    corrects."""
    for return_dict, first in (
        ({}, "not corrected"),
        ({"measurement_equation": {"beam_models": [{"name": "a"}]}}, "corrected"),
    ):
        document = RecordedReport()
        run = report_of(images_of_a_run(), return_dict, {"gridder": "anti_alias"})
        run.add_summary(document)
        table = table_with(document, "quantity")
        group = np.flatnonzero(table.index == "Corrections")[0]
        rows = table.iloc[group:]
        assert rows["quantity"].tolist() == EFFECTS + OF_MEASURED_DATA
        assert all(value.startswith(first) for value in rows["value"][: len(EFFECTS)])
        *_, (sentence,) = document.arguments("text")
        assert sentence == method_report.NOT_CORRECTED
