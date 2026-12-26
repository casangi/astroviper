"""Unit tests for the report of an imaging run as a whole
(astroviper.distributed_applications.imaging.reports_generation.run_report)."""

import numpy as np
import pytest

from tests.utils.figures import figure_texts
from tests.utils.imaging_runs import (
    RESTORED,
    all_sections,
    figures_of,
    images_of_a_run,
    report_of,
    summary_of,
)
from tests.utils.reports import RecordedReport


@pytest.mark.parametrize(
    "options, without, figures",
    [
        # Stokes I, and nothing but the restored image
        (
            {"n_channels": 1, "stokes": "I"},
            {"SKY_RESIDUAL", "SKY_MODEL", "PRIMARY_BEAM", "POINT_SPREAD_FUNCTION"},
            ["summary", "sources_from_1"],
        ),
        # no restored image: the sources are those of the model
        (
            {"n_channels": 1},
            RESTORED | {"BEAM_FIT_PARAMS_SKY_RESTORED"},
            [
                "summary",
                "images",
                "primary_beam",
                "sources_from_1",
                "residual_against_noise",
                "point_spread_function",
            ],
        ),
        # only the residual, of two correlations
        (
            {"n_channels": 5, "stokes": ("XX", "YY")},
            RESTORED
            | {
                "SKY_MODEL",
                "PRIMARY_BEAM",
                "BEAM_FIT_PARAMS_SKY_RESTORED",
                "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
            },
            [
                "summary",
                "images_channel_2",
                "residual_against_noise",
                "statistics_of_the_residual",
            ],
        ),
        # Taylor terms
        (
            {"n_channels": 2, "axis": "taylor_term"},
            {"SKY_RESTORED"},
            [
                "summary",
                "images_taylor_term_0",
                "images_taylor_term_1",
                "primary_beam",
                "sources_from_1",
                "residual_against_noise",
                "point_spread_function",
            ],
        ),
        # no image at all
        (
            {"n_channels": 1, "stokes": "I"},
            RESTORED | {"SKY_RESIDUAL", "SKY_MODEL", "POINT_SPREAD_FUNCTION"},
            ["primary_beam"],
        ),
    ],
)
def test_images_that_a_run_may_leave_out(options, without, figures):
    """What was kept is shown, and what is missing is told."""
    xds = images_of_a_run(**options).drop_vars(list(without))
    document, notes = all_sections(report_of(xds))
    names = [name for name in figures_of(document) if "emission" not in name]
    assert names == figures
    told = " ".join(notes)
    assert ("restore=True" in told) == bool(RESTORED <= without)
    assert ("the residual (sky_residual)" in told) == ("SKY_RESIDUAL" in without)
    assert ("The primary beam was not kept" in told) == ("PRIMARY_BEAM" in without)
    summary = summary_of(document)
    if options.get("axis") == "taylor_term":
        assert summary["Planes of the image"] == (
            "2 Taylor terms about the reference frequency 3 GHz; Stokes I, Q, U and V"
        )
        assert summary["Taylor term of these numbers"] == (
            "Taylor term 0 (of 0 to 1), reference frequency 3 GHz"
        )
    if options.get("stokes") == ("XX", "YY"):
        assert summary["Planes of the image"].endswith("GHz; XX and YY")
        titles = {
            name: figure_texts(figure)[0]
            for name, figure in figures_of(document).items()
        }
        assert titles["images_channel_2"] == "The images of each polarization"
    assert summary["Deconvolution"].startswith("none")


def test_channels_without_data():
    """The summary names them with their frequencies, they get no figure, and every curve
    over the channels has a gap there."""
    xds = images_of_a_run(n_channels=4)
    for name in ("SKY_RESIDUAL", "SKY_RESTORED", "SKY_MODEL"):
        xds[name][:, 1:3] = 0.0
    document, notes = all_sections(
        report_of(xds.drop_vars("SKY_RESTORED_PRIMARY_BEAM_CORRECTED"))
    )
    summary = summary_of(document)
    assert (
        summary["Channels without data"] == "2 of 4: channels 1 to 2 (3.1 to 3.2 GHz)"
    )
    assert "without a figure: channels 1 to 2 (3.1 to 3.2 GHz)." in " ".join(notes)
    figures = figures_of(document)
    shown = [name for name in figures if name.startswith("images_channel")]
    assert shown == ["images_channel_0", "images_channel_3"]
    for name in ("spectra_of_the_sources", "statistics_of_the_residual"):
        curves = [
            np.ma.filled(np.ma.masked_invalid(line.get_ydata()), np.nan)
            for ax in figures[name].axes
            for line in ax.lines
            if len(line.get_ydata()) == 4
        ]
        assert len(curves) >= 4
        for curve in curves:
            assert np.isfinite(curve).tolist() == [True, False, False, True], name


def test_a_section_that_fails_leaves_the_others():
    """What a run recorded wrongly costs the report only the section that shows it."""
    run = report_of(images_of_a_run(1), parameters={"kernels": {"trace": 3}})
    document = RecordedReport()
    run.add_method(document)
    run.add_processing(document, None, "frequency chunk")
    notes = [note for (note,) in document.arguments("note")]
    assert [note.split(" could not be made")[0] for note in notes] == [
        "The section on the kernels",
        "The input was not given to the report (no parameters).",
        "The section on the processing",
    ]
    titles = [title for (title,) in document.arguments("subsection")]
    assert titles == ["Parameters", "Kernels", "Input"]
