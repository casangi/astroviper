"""Unit tests for the sections on the deconvolution
(astroviper.distributed_applications.imaging.reports_generation.convergence_report)."""

import types

import numpy as np
import pytest

from astroviper.distributed_applications.imaging.reports_generation import (
    convergence_report,
)
from tests.utils.figures import figure_texts
from tests.utils.imaging_runs import (
    ARCSEC,
    NOISE,
    RESTORED,
    SIZE,
    SOURCES,
    SPECTRUM,
    WIDTH,
    column_with,
    deconvolution_record,
    figures_of,
    images_of_a_run,
    report_of,
    summary_of,
    table_with,
)
from tests.utils.reports import RecordedReport


@pytest.mark.parametrize(
    "steps, estimates",
    [
        ([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]], []),
        ([[1.0, 1.0, 0.4, 1.0], [1.0, 1.0, 1.0, 0.0]], [2, 3]),
        ([1.0, 0.4], [3]),
    ],
    ids=["all kept", "parts kept", "record of an older version"],
)
def test_fits_that_are_estimated(steps, estimates):
    """Where a plane of the channel has kept only a part of the change of its model, the fit
    is an estimate from the images: an open circle, which the text explains."""
    chi_squared = [9e4, 3e4, 2.1e4, 2.04e4]
    record = deconvolution_record(
        stokes="IQ",
        chi_squared=lambda *_: [9e4, 3e4, 2.2e4, 2.05e4],
        chi_squared_kept=lambda *_: chi_squared,
        n_valid=lambda *_: [10_000] * 4,
        model_step=lambda pol, channel: steps[pol],
    )
    run = report_of(images_of_a_run(1, "IQ"), {"deconvolution": record})
    document = RecordedReport()
    run.add_convergence(document)
    figure = figures_of(document)["fit_of_the_model"]
    line, *others = figure.axes[0].lines
    np.testing.assert_allclose(line.get_ydata(), np.array(chi_squared) / 2e4)
    circles = [other for other in others if other.get_marker() == "o"]
    assert [list(points.get_xdata()) for points in circles] == [estimates] * bool(
        estimates
    )
    texts = " ".join(figure_texts(figure))
    assert ("Open circle: only a part of the last change" in texts) == bool(estimates)


def test_fit_of_the_model():
    """Chi squared divided by the number of the real values, a line for each set of planes
    that have the same; nothing without these fields of the record."""
    chi_squared = np.array([9e4, 3e4, 2.1e4, 2.04e4])
    n_valid = np.array([10_000] * 4)
    record = deconvolution_record(
        chi_squared=lambda pol, channel: list(chi_squared),
        n_valid=lambda *_: list(n_valid),
    )
    run = report_of(images_of_a_run(1), {"deconvolution": record})
    document = RecordedReport()
    run.add_convergence(document)
    figure = figures_of(document)["fit_of_the_model"]
    (line, *_) = figure.axes[0].lines
    np.testing.assert_allclose(line.get_ydata(), chi_squared / (2 * n_valid))
    texts = " ".join(figure_texts(figure))
    assert "Stokes I, Q, U, V" in texts
    assert "stays far above 1" in texts

    run = report_of(images_of_a_run(1), {"deconvolution": deconvolution_record()})
    document = RecordedReport()
    run.add_convergence(document)
    assert "fit_of_the_model" not in figures_of(document)
    table = table_with(document, "why it ended")
    assert list(table["why it ended"]) == ["limit of the cycles reached"] * 4
    np.testing.assert_allclose(
        table["at the end (mJy per beam)"], 1e3 / 4**3 / np.arange(1, 5)
    )


@pytest.mark.parametrize(
    "controls, expected",
    [
        ({"threshold": 0.015}, "is below it or at most 2 % above it."),
        (
            {"threshold": [0.016, 0.02, 0.01, 0.01], "threshold_tolerance": 0.001},
            "is below it or at most 0.1 % above it.",
        ),
        ({"threshold": 0.02, "threshold_tolerance": 0}, "is below it."),
        ({"threshold": 0.0}, "The run had no threshold (0)."),
        ({}, "The noise is the robust rms of the residual."),
    ],
)
def test_threshold_of_the_run(controls, expected):
    """The table of the planes has the threshold of each plane, and tells how far above it
    a plane may end."""
    run = report_of(
        images_of_a_run(1),
        {"deconvolution": deconvolution_record()},
        {"cycle_control_params": controls},
    )
    document = RecordedReport()
    run.add_convergence(document)
    ((table, caption),) = (
        (args[0], options["caption"].replace("\N{NO-BREAK SPACE}", " "))
        for name, args, options in document.calls
        if name == "table" and "why it ended" in args[0]
    )
    assert caption.endswith(expected)
    column = [name for name in table if name.startswith("threshold")]
    assert len(column) == bool(np.any(controls.get("threshold", 0.0)))
    if column:
        np.testing.assert_allclose(
            table[column[0]], np.broadcast_to(1e3 * np.array(controls["threshold"]), 4)
        )


def test_model_without_sources_is_told():
    """The flux that the model of Stokes V holds outside of all sources."""
    xds = images_of_a_run(1)
    rng = np.random.default_rng(3)
    model = xds["SKY_MODEL"].values
    model[0, 0, 3] = 0.0
    pixels = rng.integers(4, SIZE - 4, size=(2, 200))
    model[(0, 0, 3, *pixels)] = 1e-4 * rng.choice([-1, 1], 200)
    restored = xds["SKY_RESTORED"].values
    restored[0, 0, 3] = NOISE * rng.normal(size=(SIZE, SIZE))
    run = report_of(xds)
    parts = run.images.model_in_sources(0)
    flux, part, noise, _ = parts["V"]
    assert flux == pytest.approx(np.abs(model[0, 0, 3]).sum()) and part < 0.1
    assert noise == NOISE
    assert parts["I"].part == pytest.approx(1.0)
    # The model holds the sky times the primary beam.
    in_sources = sum(b[0] * (w / WIDTH) ** 2 for _, b, w in SOURCES)
    assert parts["I"].on_the_sky == pytest.approx(SPECTRUM[0] * in_sources)
    assert [label for label in parts if parts[label].is_elsewhere] == ["V"]
    document = RecordedReport()
    run.add_summary(document)
    told = summary_of(document)["Flux of the model"].replace("\N{NO-BREAK SPACE}", " ")
    elsewhere = 1e3 * flux * (1.0 - part)
    assert f". {elsewhere:.3g} mJy of V were cleaned where no source is" in told
    convergence_report._tell_models_without_sources(
        document, run.images, {(0, label): found for label, found in parts.items()}
    )
    ((note,),) = document.arguments("note")
    note = note.replace("\N{NO-BREAK SPACE}", " ")
    assert f"only {100 * part:.2g} % of the {1e3 * flux:.3g} mJy of Stokes V" in note
    assert "channel 0 (sums" in note  # the only plane


def test_problems_and_the_end_of_the_deconvolution_in_words():
    """The planes that stopped at a limit are told with what is left in them."""
    # The largest residual at the end is 1 / 4^3 Jy/beam for I and half of it for Q.
    record = deconvolution_record(
        3, "IQ", stop_code_imaging=lambda pol, channel: 1 if pol or channel == 2 else 2
    )
    images = report_of(images_of_a_run(3, "IQ")).images

    def words(text):
        return text.replace("\N{NO-BREAK SPACE}", " ")

    problem = convergence_report.open_planes_problem({"deconvolution": record}, images)
    times_noise = round(1.0 / 4**3 / NOISE, -1)
    assert words(problem) == (
        "Stokes Q of all 3 channels and Stokes I of 1 of the 3 channels stopped at the "
        "limit of the iterations; the largest residual in the cleaned area is still "
        f"{times_noise:.0f} × the noise."
    )
    text = convergence_report.deconvolution_sentence(
        {"deconvolution": record}, {"deconvolver": "hogbom"}, images
    )
    assert text == (
        "Deconvolved with Högbom CLEAN (hogbom) and no mask in 3 cycles; it ended "
        "because: threshold reached (I in 2 of 3 channels), limit of the iterations "
        "reached (Q; I in 1 of 3 channels)."
    )
    # In the 500 pixels of three masks noise alone hardly passes 5 times itself, in the
    # 16,384 pixels of three images 5.2 times. A limit that leaves only noise is no problem.
    for n_pixels, code, end in (
        (500, 1, "is still 5.1 × the noise."),
        (SIZE**2, 1, ""),
        (SIZE**2, 5, "is 5.1 × the noise, which noise alone can reach."),
    ):
        record = deconvolution_record(
            3,
            "I",
            stop_code_imaging=lambda *_, code=code: code,
            peakres=lambda *_: [1.0, 0.1, 5.1 * NOISE],
            masksum=lambda *_, n_pixels=n_pixels: [n_pixels] * 3,
        )
        problem = convergence_report.open_planes_problem(
            {"deconvolution": record}, images
        )
        assert words(problem).endswith(end) and bool(problem) == bool(end)
    done = deconvolution_record(3, "IQ", stop_code_imaging=lambda *_: 2)
    assert convergence_report.open_planes_problem({"deconvolution": done}, images) == ""
    assert "without a deconvolution" in convergence_report.deconvolution_sentence(
        {}, None, images
    )


def test_channels_that_changed_their_course_and_diverged_windows():
    """Channels that went on with one level or got an earlier sky model back stand in one
    row each, and the windows of a mosaic that diverged are counted for each plane."""

    def of_a_channel(values):
        return lambda pol, channel: values.get(channel)

    images = report_of(images_of_a_run(6, "IQ")).images
    record = deconvolution_record(
        6,
        "IQ",
        one_level_after=of_a_channel({2: 12, 5: 1}),
        n_model_updates_kept=of_a_channel(dict.fromkeys(range(6), 9)),
    )
    rows = dict(convergence_report.work_rows({"deconvolution": record}, images))
    assert rows["Went on with one level"] == (
        "channel 2 after 12 model updates and channel 5 after 1 model update: the fit of "
        "the model had got worse"
    )
    assert rows["Best model taken back"].endswith(
        "channel 4 that after 9 model updates and 1 other: the later ones fitted worse"
    )
    # Without channels to tell apart.
    images = report_of(images_of_a_run(1, "IQ")).images
    record = deconvolution_record(1, "IQ", one_level_after=lambda *_: 3)
    rows = dict(convergence_report.work_rows({"deconvolution": record}, images))
    assert rows["Went on with one level"].startswith("after 3 model updates: ")
    assert "Best model taken back" not in rows

    for of_windows, counts in (([0, 2, 1], [3, np.nan]), ([0, 0, 0], None)):
        record = deconvolution_record(
            1,
            "IQ",
            n_diverged_windows=lambda pol, _, found=of_windows: (
                [0] * 3 if pol else found
            ),
        )
        run = report_of(images_of_a_run(1, "IQ"), {"deconvolution": record})
        document = RecordedReport()
        run.add_convergence(document)
        table = table_with(document, "why it ended")
        captions = [
            options.get("caption") or ""
            for name, _, options in document.calls
            if name == "table"
        ]
        is_told = any("A window is a part of the mosaic" in text for text in captions)
        assert is_told == ("windows that diverged" in table) == (counts is not None)
        if counts is not None:
            found = table["windows that diverged"].astype(float)
            np.testing.assert_array_equal(found, counts)


def test_a_mask_without_a_pixel_has_no_statistics():
    """The record has 0 for the statistics of its pixels: the tables have no value."""
    record = deconvolution_record(
        stokes="IQ",
        n_cycles=2,
        masksum=lambda pol, channel: [0, 0] if pol else [40, 50],
        start_peakres=lambda pol, channel: [0.0, 0.0] if pol else [1.0, 0.1],
        peakres=lambda pol, channel: [0.0, 0.0] if pol else [0.1, 2e-3],
        start_rms_outside_mask=lambda *_: [1e-3, 1e-3],
    )
    run = report_of(images_of_a_run(1, "IQ"), {"deconvolution": record})
    document = RecordedReport()
    run.add_convergence(document)
    for column, of_i in (
        ("largest residual, start", 1.0),
        ("at the end (", 2e-3),
        ("dirty image, peak", 1.0),
    ):
        values, factor = column_with(document, column)
        np.testing.assert_allclose(factor * values, [of_i, np.nan])
    values, factor = column_with(document, "rms outside")
    np.testing.assert_allclose(factor * values, 1e-3)


def test_mask_without_a_pixel_has_no_picture():
    xds = images_of_a_run(1)
    mask = 1.0 * (xds["SKY_RESTORED"] > 0.5)
    for chosen in (mask, 0.0 * mask):
        document = RecordedReport()
        run = report_of(
            xds.assign(MASK=chosen), {"deconvolution": deconvolution_record()}
        )
        run.add_convergence(document)
        is_told = any(
            "holds no pixel" in note for (note,) in document.arguments("note")
        )
        assert is_told == (not chosen.any())
        assert ("clean_mask" in figures_of(document)) == bool(chosen.any())


@pytest.mark.parametrize("beam_was_given", [False, True])
def test_mask_over_the_residual_of_a_run_without_a_restored_image(beam_was_given):
    """The ellipse is then the beam of the residual, which a given restoring beam does not
    change."""
    xds = images_of_a_run(1)
    mask = 1.0 * (xds["SKY_RESTORED"] > 0.5)
    run = report_of(
        xds.assign(MASK=mask).drop_vars([name for name in RESTORED if name in xds]),
        {"deconvolution": deconvolution_record()},
    )
    name = "restoring beam, 6"
    if beam_was_given:
        name = "fitted beam, 5 × 4"
        run.images.restored_noise = types.SimpleNamespace(
            beam_of_residual=lambda _: np.array([5 * ARCSEC, 4 * ARCSEC, 0.0])
        )
    document = RecordedReport()
    run.add_convergence(document)
    assert not document.arguments("note"), document.arguments("note")
    title, _, explanation, *_ = figure_texts(figures_of(document)["clean_mask"])
    assert title == "The clean mask over the residual"
    explanation = explanation.replace("\N{NO-BREAK SPACE}", " ")
    assert f"Ellipse at the lower left: {name} arcsec" in explanation


def test_planes_without_an_iteration():
    """They are told in one note, those of all channels together."""
    record = deconvolution_record(
        6,
        "IQV",
        iter_done=lambda pol, channel: [10 * (pol == 0 or channel in (1, 2))],
    )
    run = report_of(images_of_a_run(6, "IQV"), {"deconvolution": record})
    document = RecordedReport()
    run.add_convergence(document)
    notes = [note for (note,) in document.arguments("note")]
    assert (
        "Not deconvolved (no iteration): Stokes Q in channels 0 (3 GHz), 3 to 5 (3.3 to "
        "3.5 GHz), Stokes V in channels 0 (3 GHz), 3 to 5 (3.3 to 3.5 GHz)."
    ) in notes
    # A fit of listed point sources is work, too.
    record = deconvolution_record(
        1,
        "IQV",
        iter_done=lambda *_: [0, 0, 0],
        n_fitted_point_sources=lambda pol, _: [4 * (pol == 0), 0, 0],
    )
    run = report_of(images_of_a_run(1, "IQV"), {"deconvolution": record})
    document = RecordedReport()
    run.add_convergence(document)
    notes = [note for (note,) in document.arguments("note")]
    assert "Not deconvolved (no iteration): Stokes Q, Stokes V." in notes
    cycles = figures_of(document)["imaging_cycles"]
    assert "Stokes I" in " ".join(figure_texts(cycles))
    # One channel: the name of the plane is enough.
    record = deconvolution_record(1, "IV", iter_done=lambda pol, _: [10 * (pol == 0)])
    run = report_of(images_of_a_run(1, "IV"), {"deconvolution": record})
    document = RecordedReport()
    run.add_convergence(document)
    notes = [note for (note,) in document.arguments("note")]
    assert "Not deconvolved (no iteration): Stokes V." in notes
