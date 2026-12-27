"""Unit tests for the sections on the images, their sources and their quality
(astroviper.distributed_applications.imaging.reports_generation.imaging_report).

The images are made from sources and a noise that are known, and the tables of the report
are compared with these."""

import types

import numpy as np
import pytest
from scipy.constants import speed_of_light

from astroviper.distributed_applications.imaging.reports_generation import (
    imaging_report,
)
from astroviper.distributed_applications.imaging.reports_generation.restored_noise import (
    RestoredNoise,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    RunImages,
    find_sources,
)
from astroviper.distributed_applications.imaging.reports_generation.run_report import (
    RunReport,
)
from tests.utils.figures import figure_texts
from tests.utils.imaging_runs import (
    ARCSEC,
    AREA,
    DIMS,
    LIMIT,
    NOISE,
    RESTORED,
    SIZE,
    SOURCES,
    SPECTRUM,
    WIDTH,
    all_sections,
    column_with,
    figures_of,
    first_number,
    images_of_a_run,
    primary_beam,
    report_of,
    squared_distance,
    statistics_of,
    summary_of,
    table_with,
    tables_of,
)
from tests.utils.reports import RecordedReport


def test_numbers_of_a_polarized_field():
    """The summary, the table of the sources and that of the statistics against the
    sources and the noise that were put into the images."""
    xds = images_of_a_run()
    # Beside the second source something is left.
    (east, north), _, _ = SOURCES[1]
    beside = (SIZE // 2 - east + 3, SIZE // 2 + north - 2)
    xds["SKY_RESIDUAL"][(0, 1, 0, *beside)] = -12 * NOISE
    run = report_of(xds)
    assert run.channel == 1  # that with the most flux
    document, notes = all_sections(run)

    np.testing.assert_array_equal(
        run.sources.places,
        [(SIZE // 2 - east, SIZE // 2 + north) for (east, north), _, _ in SOURCES],
    )
    table = table_with(document, "primary beam")
    (of_i, jansky), (fluxes, flux_jansky) = (
        column_with(document, start) for start in ("I (", "flux I (")
    )
    level = [primary_beam(east**2 + north**2) for (east, north), _, _ in SOURCES]
    for row, ((east, north), brightness, width) in enumerate(SOURCES):
        cells = table.iloc[row]
        assert first_number(cells["east (arcsec)"]) == pytest.approx(east)
        assert first_number(cells["north (arcsec)"]) == pytest.approx(north)
        assert first_number(cells["primary beam"]) == pytest.approx(
            level[row], rel=1e-2
        )
        value, _, noise = of_i.iloc[row].split()
        assert jansky * float(noise) == pytest.approx(NOISE / level[row], rel=0.06)
        assert jansky * float(value) == pytest.approx(
            brightness[0], abs=5 * NOISE / level[row]
        )
        # the source without noise, divided by the primary beam at each pixel
        source = 0.5 ** (squared_distance((east, north)) / (0.5 * width) ** 2)
        on_sky = source * level[row] / primary_beam(squared_distance((0, 0)))
        flux = brightness[0] * on_sky.sum() / AREA
        assert flux_jansky * first_number(fluxes.iloc[row]) == pytest.approx(
            flux, rel=0.02
        )
    left = table["largest residual / noise"].map(first_number)
    assert left.iloc[1] == pytest.approx(12, rel=0.03) and max(left.iloc[[0, 2]]) < 5
    table = table_with(document, "linear polarization")
    polarized = np.hypot(0.1, 0.05)
    for text, value, error in (
        (table["linear polarization"].iloc[0], 100 * polarized, 100 * NOISE),
        (
            table["angle"].iloc[0].rstrip("\N{DEGREE SIGN}"),
            np.degrees(0.5 * np.arctan2(-0.05, 0.1)),
            np.degrees(0.5 * NOISE / polarized),
        ),
    ):
        assert first_number(text) == pytest.approx(value, abs=5 * error)
        assert float(text.split()[2]) == pytest.approx(error, rel=0.05)
    # Not detected: the limit is the measured value plus 3 times the noise.
    limit = table["linear polarization"].iloc[1]
    assert limit.startswith("< ") and not table["angle"].iloc[1]
    at_source = xds["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"][(0, 1, slice(None))]
    total, q, u, _ = at_source.values[(slice(None), *run.sources.places[1])]
    assert first_number(limit[2:]) == pytest.approx(
        100 * (np.hypot(q, u) + 3 * NOISE / level[1]) / total, rel=0.05
    )
    assert first_number(table["linear polarization"].iloc[2]) == pytest.approx(
        20, abs=3
    )

    summary = summary_of(document)
    assert summary["Noise of the residual"] == (
        "I 100, Q 100, U 100, V 100 \N{MICRO SIGN}Jy per beam"
    )
    assert summary["Noise that the weights give"].startswith("I 80, Q 80, U 80, V 80")
    assert summary["Dynamic range"].startswith("10,000, the peak of Stokes I before")
    # On the sky, although the images are the sky times the primary beam.
    peaks, corrected = summary["Peak of the image"].split("; ")
    assert corrected == "corrected for the primary beam"
    # In a unit in which the noise has few digits.
    assert peaks.endswith(" mJy per beam")
    for text, value in zip(peaks.split(", "), SOURCES[0][1], strict=True):
        _, peak, _, error = text.split()[:4]
        assert 1e-3 * first_number(peak) == pytest.approx(value, abs=5 * NOISE)
        assert 1e-3 * float(error) == pytest.approx(NOISE, rel=0.01)
    fluxes = summary["Flux of the model"].removeprefix("in the sources ")
    *planes, corrected = fluxes.split(", ")
    assert corrected == "corrected for the primary beam"
    np.testing.assert_allclose(
        [first_number(text.split()[1]) for text in planes],
        sum(np.array(b) * (w / WIDTH) ** 2 for _, b, w in SOURCES),
        atol=5e-3,
    )
    assert summary["Channel of these numbers"] == "channel 1 (of 0 to 1), 3.1 GHz"

    table = table_with(document, "robust rms")
    (name, *_) = table.columns
    assert name == "largest (\N{MICRO SIGN}Jy per beam)"
    np.testing.assert_allclose(
        1e-6 * table[name], xds["SKY_RESIDUAL"].max(("l", "m")).values.ravel()
    )
    told = " ".join(text for (text,) in document.arguments("text"))
    assert "visibilities give: I 1.25, Q 1.25, U 1.25, V 1.25." in told
    assert not [note for note in notes if "lies in no source" in note]
    # Most pixels of a model are empty: its median tells nothing.
    of_model = next(
        [str(name).split(" (")[0] for name in table]
        for table in tables_of(document)
        if any("per pixel" in str(name) for name in table)
    )
    assert of_model == ["largest", "smallest", "rms", "flux"]
    assert {
        "summary",
        "polarization_channel_0",
        "images_channel_0",
        "images_channel_1",
        "primary_beam",
        "sources_from_1",
        "residual_against_noise",
        "point_spread_function",
    } <= set(figures_of(document))
    # The lines of the electric field are explained where they are drawn.
    texts = " ".join(figure_texts(figures_of(document)["summary"]))
    assert "direction of the electric field" in texts and "same length" in texts


@pytest.mark.parametrize(
    "value, noise, text",
    [
        (99916.2, 167.4, "99,916 \N{PLUS-MINUS SIGN} 167"),
        (-9993.104, 0.264, "\N{MINUS SIGN}9993.10 \N{PLUS-MINUS SIGN} 0.26"),
        (np.nan, 1.0, "not known"),
        (1.020019, 9.6e-5, "1.020019 \N{PLUS-MINUS SIGN} 0.000096"),
        (0.578643, np.nan, "0.5786"),
        (-0.0032, 0.21, "0.00 \N{PLUS-MINUS SIGN} 0.21"),
    ],
)
def test_value_with_its_noise(value, noise, text):
    """Two digits of the noise, commas from 10,000 on, and no powers of ten."""
    assert imaging_report.with_noise(value, noise) == text


@pytest.mark.parametrize(
    "values, noise, texts, unit",
    [
        # The noise of the first in Jy would need 6 decimals.
        ([1.020019, 0.3], [9.6e-5, 0.01], ["1020.019 ± 0.096", "300 ± 10"], "mJy"),
        ([0.012, -0.003], [1e-4, 2e-4], ["12.00 ± 0.10", "−3.00 ± 0.20"], "mJy"),
        ([20.0, np.nan], [0.05, 1e-9], ["20.000 ± 0.050", "not known"], ""),
        ([0.5, 0.2], [np.nan, np.nan], ["500", "200"], "mJy"),  # no noise
    ],
)
def test_values_with_their_noise_in_one_unit(values, noise, texts, unit):
    found, name = imaging_report.texts_with_noise(values, noise)
    assert found == texts
    assert name == f"{unit or 'Jy'} per beam"


def test_many_channels_show_the_values_farthest_from_0():
    """The sign of the largest value over the channels stays; the spectra are the fluxes of
    the sources, of an extended one the sum over its region."""
    xds = images_of_a_run(6)
    xds["SKY_RESIDUAL"][0, 3, 0, 40, 50] = -20 * NOISE
    run = report_of(xds)
    document = RecordedReport()
    run.add_summary(document)
    run.add_images(document)
    figures = figures_of(document)
    assert list(figures) == [
        "summary",
        "images_channel_1",
        "largest_value_over_the_channels",
        "primary_beam",
        "sources_from_1",
        "spectra_of_the_sources",
    ]
    residual = figures["largest_value_over_the_channels"].axes[1]
    assert "Residual" in residual.get_title()
    drawn = np.asarray(residual.images[0].get_array())  # [m, l]
    assert drawn[50, 40] == pytest.approx(drawn.min()) and drawn.min() < 0
    # A panel for Stokes I and one for the other planes, in its own unit and with Stokes Q
    # drawn last. The third source has four times the flux of one like the beam.
    spectra = figures["spectra_of_the_sources"]
    assert len(spectra.axes) == 2 * len(SOURCES)
    height = spectra.axes[0].get_position().height * spectra.get_figheight()
    are_shown = []
    for row, (place, brightness, width) in enumerate(SOURCES):
        size = (width / WIDTH) ** 2
        level = primary_beam(np.sum(np.square(place)))
        n_beams = 1.0
        if size > 1:
            # The region above 5 times the noise in channel 1, and one beam around it.
            above = np.log2(brightness[0] * level / (5 * NOISE))
            n_beams = np.pi * (0.5 * width * np.sqrt(above) + WIDTH) ** 2 / AREA
        noise = NOISE * np.sqrt(n_beams) / level
        for ax, of_plane, n_lines in zip(
            spectra.axes[2 * row :], brightness, (1, 3), strict=False
        ):
            unit = {"Jy": 1.0, "mJy": 1e3, "µJy": 1e6}[
                ax.get_ylabel().split("(")[1][:-1]
            ]
            lines = [x.get_ydata() for x in ax.lines if len(x.get_ydata()) == 6]
            assert len(lines) == n_lines
            # The largest of 6 values is less than 4 times their noise.
            np.testing.assert_allclose(
                lines[-1],
                unit * of_plane * size * np.array(SPECTRUM),
                atol=unit * (4 * noise + 0.02 * of_plane * size),
            )
            edges = [
                np.abs(band.get_paths()[0].vertices[:, 1]).max()
                for band in ax.collections
            ]
            # A band that is narrower than its line is not drawn.
            is_shown = 2 * unit * noise / np.ptp(ax.get_ylim()) * height > 2 / 72
            assert len(edges) == is_shown
            np.testing.assert_allclose(edges, unit * noise, rtol=0.05)
            are_shown.append(is_shown)
    assert set(are_shown) == {True, False}
    titles = [ax.get_title().replace("\n", " ") for ax in spectra.axes]
    is_extended = [title.endswith(", extended") for title in titles[::2]]
    assert is_extended == [False, False, True]
    assert set(titles[1::2]) == {"Stokes Q, U and V"}


def test_spectrum_of_a_source_between_the_pixels():
    """A source in the middle of four pixels that has one brightness in all channels has a
    flat spectrum, although the beam gets smaller. At the nearest pixel it would lose 4 % of
    its flux in the first channel and 14 % in the last one."""
    xds = images_of_a_run(6, "IQ", sources=())
    place, image = (20.5, -9.5), xds["SKY_RESTORED"].values.copy()
    widths = np.linspace(6.0, 3.0, 6)
    for channel, width in enumerate(widths):
        source = 0.5 ** (squared_distance(place) / (0.5 * width) ** 2)
        image[0, channel] += np.multiply.outer([1.0, -0.1], source)
    xds["SKY_RESTORED"] = (DIMS, image)
    xds["BEAM_FIT_PARAMS_SKY_RESTORED"][0, ..., :2] = ARCSEC * widths[:, None, None]
    corrected = "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"
    run = report_of(xds.drop_vars(["PRIMARY_BEAM", corrected]))
    document = RecordedReport()
    run.add_summary(document)
    run.add_images(document)
    of_stokes = figures_of(document)["spectra_of_the_sources"].axes
    for ax, flux in zip(of_stokes, (1.0, -100.0), strict=True):  # Jy and mJy
        (spectrum,) = (x.get_ydata() for x in ax.lines if len(x.get_ydata()) == 6)
        unit = abs(flux) / (1.0 if flux > 0 else 0.1)
        np.testing.assert_allclose(spectrum, flux, atol=unit * (4 * NOISE + 3e-3))


def test_fluxes_of_the_sources_in_a_few_channels():
    """A table of the flux on the sky with a row for each source and Stokes plane that has
    flux: the third source is twice as wide as the beam, and has four times its peak."""
    run = report_of(images_of_a_run(3))
    document = RecordedReport()
    run.add_summary(document)
    run.add_images(document)
    table = table_with(document, "channel 0, 3 GHz")
    assert list(table.columns) == [
        f"channel {channel}, {frequency} GHz (mJy)"
        for channel, frequency in enumerate(("3", "3.1", "3.2"))
    ]
    assert table.index.tolist() == [
        *((1, label) for label in "IQUV"),
        (2, "I"),
        (3, "I"),
        (3, "U"),
    ]
    for (source, label), row in table.iterrows():
        _, brightness, width = SOURCES[source - 1]
        flux = 1e3 * brightness["IQUV".index(label)] * (width / WIDTH) ** 2
        cells = [cell.replace("\N{MINUS SIGN}", "-") for cell in row]
        values, noise = np.array(
            [[float(x) for x in cell.split(" \N{PLUS-MINUS SIGN} ")] for cell in cells]
        ).T
        assert (np.abs(values - flux * np.array(SPECTRUM[:3])) < 4 * noise).all()
        # A row needs a flux above 5 times its noise in one of the channels.
        assert (np.abs(values) > 5 * noise).any()


@pytest.mark.parametrize("polarized", [(True, False), (True, True), (False, False)])
def test_what_the_table_of_the_polarization_tells(polarized):
    """The angle is that of the polarized sources, and a limit that of the others: what no
    source has is neither a column nor a sentence."""
    places = ((0, 0), (25, -20))
    sources = [
        (place, (1.0, 0.1 * is_polarized, 0.0, 0.0), WIDTH)
        for place, is_polarized in zip(places, polarized, strict=True)
    ]
    run = report_of(images_of_a_run(1, sources=sources))
    document = RecordedReport()
    run.add_summary(document)
    run.add_images(document)
    ((table, caption),) = (
        (args[0], options["caption"])
        for name, args, options in document.calls
        if name == "table" and "linear polarization" in args[0].columns
    )
    limits = [text.startswith("< ") for text in table["linear polarization"]]
    assert limits == [not is_polarized for is_polarized in polarized]
    assert ("angle" in table) == ("electric field" in caption) == any(polarized)
    assert ("not detected at 5 times the noise" in caption) == any(limits)


@pytest.mark.parametrize("n_channels", [3, 4])
def test_flux_of_a_source_beyond_the_primary_beam(n_channels):
    """In the last channel the primary beam is too narrow for the third source: its flux is
    not known there, and the table and the figure for more channels tell why."""
    xds = images_of_a_run(n_channels, "I")
    last = {"frequency": n_channels - 1}
    level = xds["PRIMARY_BEAM"][last].values ** 3
    xds["PRIMARY_BEAM"][last] = level
    corrected = np.where(level >= LIMIT, xds["SKY_RESTORED"][last] / level, np.nan)
    xds["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"][last] = corrected
    run = report_of(xds)
    document = RecordedReport()
    run.add_summary(document)
    run.add_images(document)
    if n_channels == 3:
        table = table_with(document, "channel 0, 3 GHz")
        is_known = table.iloc[:, -1] != "not known"
        texts = str(document.calls)
    else:
        figure = figures_of(document)["spectra_of_the_sources"]
        lines = [ax.lines[-1].get_ydata() for ax in figure.axes[: len(SOURCES)]]
        is_known = np.isfinite([line[-1] for line in lines])
        texts = " ".join(figure_texts(figure))
    assert list(is_known) == [True, True, False]
    assert "reaches beyond the place where the primary beam is 0.2 has no flux" in texts


@pytest.mark.parametrize("has_noise", [True, False])
def test_planes_that_the_table_of_the_fluxes_leaves_out(has_noise):
    """Those without flux above the noise, and none of data without noise."""
    xds = images_of_a_run(2, "IV")
    if not has_noise:
        xds["SKY_RESIDUAL"].loc[{"polarization": "V"}] = 0.0
    run = report_of(xds)
    run.images.is_simulated = True
    document = RecordedReport()
    run.add_summary(document)
    run.add_images(document)
    table = table_with(document, "channel 0, 3 GHz")
    assert len(table) == (len(SOURCES) + 1 if has_noise else 2 * len(SOURCES))
    is_told = "5 times its noise in any channel are left out" in str(document.calls)
    assert is_told == has_noise


@pytest.mark.parametrize("n_parts", [1, 2])
def test_the_first_picture_of_a_field_full_of_sources(n_parts):
    """Emission all over the image: below it stands the brightest extended source, and all of
    one that was found as two, such as the lobes of a radio galaxy."""
    bright = (1.0, 0.1, -0.05, 0.0)
    sources = [((x, y), bright, WIDTH) for x in (-50, 50) for y in (-50, 50)]
    parts = [(20, -30), (5, -30)][:n_parts]
    sources += [(place, (0.01, 0.0, 0.0, 0.0), 1.5 * WIDTH) for place in parts]
    run = report_of(images_of_a_run(1, sources=sources))
    document = RecordedReport()
    run.add_summary(document)
    figure = figures_of(document)["summary"]
    numbers = 1 + np.flatnonzero(run.sources.is_extended)
    assert len(numbers) == n_parts
    names = [text.get_text() for ax in figure.axes for text in ax.texts]
    names = [" ".join(name.split()) for name in names]
    below = (
        f"Source {numbers[0]}, extended"
        if n_parts == 1
        else f"Sources {numbers[0]} and {numbers[1]}"
    )
    assert "The whole image" in names and below in names
    below = [ax for ax in figure.axes if ax.images and ax.get_label() != "<colorbar>"]
    limits = np.sort([below[2].get_xlim(), below[2].get_ylim()], axis=1)
    limits += np.mean(parts, axis=0)[:, np.newaxis]  # they are given from the middle
    for place in np.array(parts):
        assert np.all(limits[:, 0] < place - 1.5 * WIDTH)
        assert np.all(limits[:, 1] > place + 1.5 * WIDTH)
    assert np.all(np.diff(limits) < 0.6 * SIZE)


@pytest.mark.parametrize("width, lost", [(2.0, 29), (2.9, 15), (3.1, None)])
def test_a_beam_of_few_pixels_is_told(width, lost):
    """The brightest pixel of a source in the middle of four pixels: half a pixel away along
    both axes it has 1 - 2^(-4 x 0.5 / width^2) less than the source."""
    xds = images_of_a_run(3, "IV")
    for name in list(xds.data_vars):
        if name.startswith("BEAM_FIT_PARAMS"):
            xds[name][0, 2, :, :2] = width * ARCSEC
    run = report_of(xds)
    problem = imaging_report.few_pixels_problem(run.images)
    if lost is None:
        assert problem == ""
    else:
        assert lost == round(100 * (1 - 0.5 ** (2 / width**2)))
        assert problem.replace("\N{NO-BREAK SPACE}", " ") == (
            f"The restoring beam is only {width:g} by {width:g} pixels wide in channel 2 "
            "(of 0 to 2), 3.2 GHz: the brightest pixel of a point source between the "
            f"pixels can be up to {lost} % too faint. Smaller cells avoid it."
        )
        document = RecordedReport()
        run.add_summary(document)
        assert problem in document.arguments("problem")[-1]
    document = RecordedReport()
    imaging_report.add_point_spread_function(document, run.images, 0)
    (text,), *_ = document.arguments("text")
    text = text.replace("\N{NO-BREAK SPACE}", " ")
    assert text == (
        f"The fitted beam is {WIDTH:g} by {WIDTH:g} pixels wide (cells of 1 arcsec). The "
        f"smallest one of all channels is {width:g} by {width:g} pixels wide, in channel 2 "
        "(of 0 to 2), 3.2 GHz."
    )
    assert "Fewer than 4 pixels" in document.arguments("note")[0][0]


def test_summary_of_a_run_without_a_restored_image():
    """The residual and the model; the residual alone if there is no model."""
    xds = images_of_a_run(1, "IV").drop_vars(list(RESTORED))
    for factor, expected in ((1.0, ["Residual", "Model"]), (0.0, ["Residual"])):
        xds["SKY_MODEL"] = factor * xds["SKY_MODEL"]
        document, _ = all_sections(report_of(xds))
        axes = figures_of(document)["summary"].axes
        titles = [ax.get_title() for ax in axes if ax.get_title()]
        # The whole image, and below it its brightest source, which is sought in the model.
        assert titles == (1 + bool(factor)) * [
            f"{name} (Stokes I)" for name in expected
        ]
        if factor:
            # The noise is in Jy/beam, a model in Jy/pixel.
            fluxes = table_with(document, "primary beam")["I (mJy per pixel)"]
            assert list(fluxes) == ["800", "64", "40"]


def test_errors_without_the_images_that_they_need():
    """The noise at a restoring beam needs the residual, the error at a place the primary
    beam. The report tells which errors it gives without them."""
    xds = images_of_a_run(1)
    statistics = statistics_of(xds)
    fitted = xds["BEAM_FIT_PARAMS_SKY_RESTORED"] * [0.7, 0.7, 1.0]
    kept = xds.assign(BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION=fitted)
    kept = kept.drop_vars(["SKY_RESIDUAL", "PRIMARY_BEAM"])
    beam = [WIDTH * ARCSEC, WIDTH * ARCSEC, 0.0]
    images = RunImages(
        kept,
        primary_beam_limit=LIMIT,
        noise=statistics["sky_residual"]["mad_sigma"],
        restored_noise=RestoredNoise(
            kept, beam, fft_backend="scipy", processing_function_threads=1
        ),
    )
    run = RunReport({"image_statistics": statistics}, None, images, beam)
    document, _ = all_sections(run)
    summary = summary_of(document)
    why = "not known, because the run did not keep the residual (sky_residual)"
    assert summary["Noise of the restored image"].startswith(why)
    assert summary["Dynamic range"].endswith("divided by the noise of the residual")
    (table, caption), *_ = (
        (args[0], options["caption"])
        for name, args, options in document.calls
        if name == "table" and "I (mJy per beam)" in args[0]
    )
    assert f"The noise of the restored image is {why}" in caption
    assert "All values are divided by the primary beam" in caption
    assert "The errors are" not in caption
    assert "primary beam" not in table
    pm = "\N{PLUS-MINUS SIGN}"
    assert not any(pm in cell for cell in table["I (mJy per beam)"])

    # With the noise of the image, but without the primary beam.
    images = RunImages(kept, primary_beam_limit=LIMIT, noise=images.noise)
    document, _ = all_sections(
        RunReport({"image_statistics": statistics}, None, images)
    )
    (table, caption), *_ = (
        (args[0], options["caption"])
        for name, args, options in document.calls
        if name == "table" and "I (mJy per beam)" in args[0]
    )
    assert "The errors are those in the centre of the primary beam" in caption
    errors = [float(cell.split()[2]) for cell in table["I (mJy per beam)"]]
    assert errors == pytest.approx([1e3 * NOISE] * len(SOURCES))

    # The image that is not corrected has the values and the errors before the correction.
    images = RunImages(
        kept.drop_vars("SKY_RESTORED_PRIMARY_BEAM_CORRECTED"),
        primary_beam_limit=LIMIT,
        noise=images.noise,
    )
    document, _ = all_sections(
        RunReport({"image_statistics": statistics}, None, images)
    )
    captions = [
        options["caption"]
        for name, args, options in document.calls
        if name == "table" and "I (mJy per beam)" in args[0]
    ]
    assert "The values are not divided by the primary beam" in captions[0]
    assert "The errors are" not in captions[0]


@pytest.mark.parametrize(
    "n_channels, without_data, n_drawn, channels",
    [
        (1, None, 1, "one channel at 2 GHz"),
        (40, None, 16, "40 channels from 2 to 4 GHz"),
        (8, [6, 7], 6, "6 channels from 2 to 3.42857 GHz"),
    ],
)
def test_channels_of_the_taylor_terms(n_channels, without_data, n_drawn, channels):
    """The summary tells them, and the baselines are drawn at their frequencies; those
    without a weight are no part of the image."""
    run = report_of(images_of_a_run(2, axis="taylor_term"))
    run.images.data_frequency = 1e9 * np.linspace(2.0, 4.0, n_channels)
    if without_data is not None:
        run.images.data_has_weight = ~np.isin(np.arange(n_channels), without_data)
    document = RecordedReport()
    run.add_summary(document)
    summary = summary_of(document)
    assert summary["Planes of the image"] == (
        f"2 Taylor terms about the reference frequency 3 GHz, of {channels}; "
        "Stokes I, Q, U and V"
    )
    assert summary.get("Channels without data") == (
        without_data and "2 of 8: channels 6 to 7 (3.71429 to 4 GHz)"
    )
    baselines = types.SimpleNamespace(uvw=np.array([[300.0, 0, 0], [0, 900.0, 10.0]]))
    imaging_report.add_uv_coverage(document, run.images, 0, baselines)
    figure = figures_of(document)["uv_coverage"]
    told = figure_texts(figure)[1].replace("\n", " ")
    assert f"All channels of the image: {channels}" in told
    assert ("16 of them are drawn" in told) == (n_drawn == 16)
    # Each baseline of each channel, and its conjugate.
    u, _ = np.hstack([line.get_data() for line in figure.axes[0].lines])
    assert len(u) == 2 * 2 * n_drawn
    highest = np.delete(run.images.data_frequency, without_data or []).max()
    assert u.max() == pytest.approx(300.0 * highest / speed_of_light / 1e3)


def test_position_angles_of_the_beams():
    """From -90 to 90 degrees."""
    name, angle = (
        "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
        "position angle (\N{DEGREE SIGN})",
    )
    xds = images_of_a_run(2, "I")
    beams = xds[name].values.copy()
    beams[0, :, 0, 2] = np.radians([89.0, 271.0])
    images = RunImages(
        xds.assign({name: (xds[name].dims, beams)}), primary_beam_limit=LIMIT
    )
    document = RecordedReport()
    imaging_report.add_beams(document, images)
    ((table,),) = document.arguments("table")
    np.testing.assert_allclose(table[angle], [89.0, -89.0])
    # The Taylor terms of a continuum image have one point spread function.
    terms = RunImages(xds.rename(frequency="taylor_term"), primary_beam_limit=LIMIT)
    document = RecordedReport()
    imaging_report.add_beams(document, terms)
    ((table,),) = document.arguments("table")
    assert list(table.index) == ["all"]


def test_region_with_the_emission_is_shown_apart():
    """A large image with its sources near the middle gets pictures of this region, with
    the scale of the whole image."""
    xds = images_of_a_run(1)
    region = RunImages(xds, primary_beam_limit=LIMIT)
    assert imaging_report.emission_region(region, 0) is None
    # The same pixels in the middle of a larger image.
    pad = {name: (3 * SIZE // 2, 3 * SIZE // 2) for name in ("l", "m")}
    wide = xds.drop_vars(["right_ascension", "declination"], errors="ignore").pad(
        pad, constant_values=0.0
    )
    offset = np.arange(4 * SIZE) - 2 * SIZE
    wide = wide.assign_coords(l=-offset * ARCSEC, m=offset * ARCSEC)
    document, _ = all_sections(report_of(wide))
    figures = figures_of(document)
    assert "images_of_the_emission" in figures
    # The summary: total intensity and linear polarization, above the whole image and below
    # the region, both with the directions of the electric field.
    panels = [
        ax
        for ax in figures["summary"].axes
        if ax.images and ax.get_label() != "<colorbar>"
    ]
    assert len(panels) == 4
    widths = []
    for ax in (panels[0], panels[2]):
        unit = {"arcsec": 1.0, "arcmin": 60.0}[ax.get_xlabel().split("(")[1][:-1]]
        widths.append(abs(np.subtract(*ax.get_xlim())) * unit)
    assert widths[0] == pytest.approx(4 * SIZE)
    farthest = max(np.abs(place).max() for place, _, _ in SOURCES)
    assert 2 * farthest < widths[1] < 2 * SIZE
    for above, below in zip(panels[:2], panels[2:], strict=True):
        assert above.images[0].get_clim() == below.images[0].get_clim()
        assert any("LineCollection" in str(type(c)) for c in below.collections)


def test_scales_and_beams_of_the_stokes_planes():
    """The noise at the edge of the primary beam does not set the end of the scale; Q, U
    and V share one, also in the model, which has no beam."""
    xds = images_of_a_run(1)
    edge = SIZE // 2 + 55, SIZE // 2 + 32  # where the primary beam is 0.25
    for name, value in (("", 0.1), ("_PRIMARY_BEAM_CORRECTED", 0.4)):
        xds[f"SKY_RESTORED{name}"].values[0, 0, 1:, *edge] = value
    figure = figures_of(all_sections(report_of(xds))[0])["images"]
    axes = [ax for ax in figure.axes if ax.images and ax.get_label() != "<colorbar>"]
    rows = np.array(axes, dtype=object).reshape(4, 3)
    ends = [{ax.images[0].get_clim()[1] for ax in column} for column in rows[1:].T]
    assert [len(of_column) for of_column in ends] == [1, 1, 1]
    # 0.1 Jy per beam times the spectrum of the brightest source, in mJy.
    assert ends[0].pop() == pytest.approx(100 * SPECTRUM[0], abs=5e3 * NOISE)
    assert [[len(ax.patches) for ax in row] for row in rows] == [[1, 1, 0]] * 4
    assert "Dotted line: outside of it the noise is more than 2" in " ".join(
        figure_texts(figure)
    )


@pytest.mark.parametrize("corrected", [True, False])
def test_flux_of_an_extended_source_away_from_the_centre(corrected):
    """The primary beam is not the same over the source, and the brightest pixel of the
    image that is not corrected lies nearer to the centre. The flux is that on the sky:
    the beam at the brightest pixel would give 3 or 10 % less."""
    xds = images_of_a_run(1, "I")
    level = primary_beam(squared_distance((0, 0)))
    on_sky = 0.5 ** (squared_distance((40, 0)) / 13.0**2)
    apparent = on_sky * level + xds["SKY_RESIDUAL"].values[0, 0, 0]
    xds["SKY_RESTORED"][0, 0, 0] = apparent
    xds["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"][0, 0, 0] = np.where(
        level >= LIMIT, apparent / level, np.nan
    )
    if not corrected:
        xds = xds.drop_vars("SKY_RESTORED_PRIMARY_BEAM_CORRECTED")
    document, _ = all_sections(report_of(xds))
    (flux, *_), jansky = column_with(document, "flux I (")
    assert jansky * first_number(flux) == pytest.approx(on_sky.sum() / AREA, rel=5e-3)


def test_image_without_a_total_intensity():
    """The brightest channel, the sources and the dynamic range do not depend on the sign
    of a plane that can be negative; the tables have it. The linear polarization is no part
    of Stokes Q."""
    xds = images_of_a_run(3, "QU")
    source = 0.5 ** (squared_distance((0, 0)) / (0.5 * WIDTH) ** 2)
    spectrum = np.outer([1.0, 0.5, 0.2], [-0.1, 0.05])
    xds["SKY_RESTORED"][0] = np.multiply.outer(spectrum, source)
    xds["SKY_RESTORED"] += xds["SKY_RESIDUAL"]
    xds = xds.drop_vars(["SKY_RESTORED_PRIMARY_BEAM_CORRECTED", "SKY_MODEL"])
    run = report_of(xds)
    assert run.channel == 0
    document, _ = all_sections(run)
    assert run.sources.places.tolist() == [[SIZE // 2, SIZE // 2]]
    dynamic_range = summary_of(document)["Dynamic range"].split(",")[0]
    assert float(dynamic_range) == pytest.approx(0.1 / NOISE, rel=5 * NOISE / 0.1)
    sources = table_with(document, "primary beam")
    assert first_number(sources["Q (mJy per beam)"].iloc[0]) == pytest.approx(
        -100.0, abs=0.5
    )
    table = table_with(document, "linear polarization")
    name = "linear polarization (mJy per beam)"
    assert first_number(table[name].iloc[0]) == pytest.approx(111.8, abs=0.5)
    angle = np.degrees(0.5 * np.arctan2(0.05, -0.1))
    assert first_number(
        table["angle"].iloc[0].rstrip("\N{DEGREE SIGN}")
    ) == pytest.approx(angle, abs=0.3)


@pytest.mark.parametrize("has_noise", [True, False])
def test_pixels_of_the_residual_of_data_without_noise(has_noise):
    """The noise that the weights give is not in these data: there is neither its Gaussian
    nor a ratio to it, and what the residual has is an rms, no noise."""
    xds = images_of_a_run(1, "IV")
    if not has_noise:
        xds["SKY_RESIDUAL"].loc[{"polarization": "V"}] = 0.0
    run = report_of(xds)
    run.images.is_simulated = True
    document = RecordedReport()
    imaging_report.add_residual_histograms(document, run.images, 0, statistics_of(xds))
    heading = "Noise" if has_noise else "Residual"
    assert document.arguments("subsection") == [(heading,)]
    texts = " ".join(figure_texts(figures_of(document)["residual_against_noise"]))
    name = "noise" if has_noise else "rms"
    assert f"Gaussian with the {name} of the residual" in texts
    assert ("Gaussian with the noise that the weights give" in texts) == has_noise
    assert ("The data were simulated without noise." in texts) == (not has_noise)
    assert bool(document.arguments("text")) == has_noise
    assert not document.arguments("note")


@pytest.mark.parametrize("has_noise", [True, False])
def test_level_of_the_lines_along_the_electric_field(has_noise):
    """Without noise the lines are drawn above what the deconvolution left, not on it."""
    xds = images_of_a_run(1)
    if not has_noise:
        xds["SKY_RESIDUAL"].loc[{"polarization": "V"}] = 0.0
    run = report_of(xds)
    run.images.is_simulated = True
    figures = figures_of(all_sections(run)[0])
    name = "noise" if has_noise else "rms of the residual"
    for figure in (figures["summary"], figures["sources_from_1"]):
        texts = " ".join(figure_texts(figure))
        assert f"polarization is above 5 times the {name} and above 1 %" in texts


def test_no_source_above_the_noise():
    xds = images_of_a_run(1, "I")
    xds["SKY_RESTORED"][:] = xds["SKY_RESIDUAL"]
    xds["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"][:] = (
        xds["SKY_RESIDUAL"] / xds["PRIMARY_BEAM"]
    ).where(xds["PRIMARY_BEAM"] >= LIMIT)
    run = report_of(xds)
    assert len(find_sources(run.images, 0).places) == 0
    document, notes = all_sections(run)
    assert "No source is brighter than 10 times the noise at 3 GHz." in notes
    assert "sources_from_1" not in figures_of(document)


@pytest.mark.parametrize("has_fits", [True, False])
def test_beams_of_a_cube(has_fits):
    """A figure of the axes and the angle of each channel, from the restoring beams if the
    fits were not kept; one sentence if all beams are the same."""
    xds = images_of_a_run(6, "I")
    if not has_fits:
        xds = xds.drop_vars("BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION")
    images = RunImages(xds, primary_beam_limit=LIMIT)
    document = RecordedReport()
    imaging_report.add_beams(document, images)
    assert not document.arguments("figure")
    text, _ = (text for (text,) in document.arguments("text"))
    assert text.startswith("The beam of all channels is the same")
    assert f"{WIDTH:g} arcsec, round" in text.replace("\N{NO-BREAK SPACE}", " ")

    width = WIDTH * 3e9 / images.frequency
    for name in set(xds) & {
        "BEAM_FIT_PARAMS_SKY_RESTORED",
        "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
    }:
        xds[name][0, :, 0, 0] = width * ARCSEC
    images = RunImages(xds, primary_beam_limit=LIMIT)
    document = RecordedReport()
    imaging_report.add_beams(document, images)
    major, minor, _ = figures_of(document)["beams_of_the_channels"].axes
    np.testing.assert_allclose(major.lines[0].get_ydata(), width)
    np.testing.assert_allclose(minor.lines[0].get_ydata(), WIDTH)
