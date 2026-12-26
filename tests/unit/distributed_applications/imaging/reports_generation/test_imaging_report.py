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
    assert first_number(table["linear polarization"].iloc[0]) == pytest.approx(
        100 * np.hypot(0.1, 0.05), abs=0.1
    )
    assert first_number(
        table["angle"].iloc[0].rstrip("\N{DEGREE SIGN}")
    ) == pytest.approx(np.degrees(0.5 * np.arctan2(-0.05, 0.1)), abs=0.1)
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
    assert peaks.endswith(" Jy per beam")
    for text, value in zip(peaks.split(", "), SOURCES[0][1], strict=True):
        _, peak, _, error = text.split()[:4]
        assert first_number(peak) == pytest.approx(value, abs=5 * NOISE)
        assert float(error) == pytest.approx(NOISE, rel=0.01)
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


def test_many_channels_show_the_values_farthest_from_0():
    """The sign of the largest value over the channels stays; the spectra are the fluxes of
    the sources, of an extended one the sum over its region."""
    xds = images_of_a_run(6)
    xds["SKY_RESIDUAL"][0, 3, 0, 40, 50] = -20 * NOISE
    run = report_of(xds)
    document = RecordedReport()
    run.add_summary(document)
    found = {}

    def extremes():
        for name in ("SKY_RESTORED_PRIMARY_BEAM_CORRECTED", "SKY_RESIDUAL"):
            image = xds[name].isel(time=0)
            largest, smallest = image.max("frequency"), image.min("frequency")
            found[name] = largest.where(largest > -smallest, smallest)
        return found, "The maps are kept."

    run.add_images(document, extremes)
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
    # In the unit of the panel, a curve for each Stokes plane; Stokes I is drawn last, over
    # the other planes. The third source has four times the flux of one like the beam.
    spectra = figures["spectra_of_the_sources"]
    for ax, unit, (place, brightness, width) in zip(
        spectra.axes, (1.0, 1e3, 1e3), SOURCES, strict=False
    ):
        lines = [line.get_ydata() for line in ax.lines if len(line.get_ydata()) == 6]
        size = (width / WIDTH) ** 2
        level = primary_beam(np.sum(np.square(place)))
        n_beams = 1.0
        if size > 1:
            # The region above 5 times the noise in channel 1, and one beam around it.
            above = np.log2(brightness[0] * level / (5 * NOISE))
            n_beams = np.pi * (0.5 * width * np.sqrt(above) + WIDTH) ** 2 / AREA
        noise = NOISE * np.sqrt(n_beams) / level
        # The largest of 6 values is less than 4 times their noise.
        for line, of_plane in ((-1, brightness[0]), (-2, brightness[1])):
            np.testing.assert_allclose(
                lines[line],
                unit * of_plane * size * np.array(SPECTRUM),
                atol=unit * (4 * noise + 0.02 * of_plane * size),
            )
        (band,) = ax.collections
        assert np.abs(band.get_paths()[0].vertices[:, 1]).max() == pytest.approx(
            unit * noise, rel=0.05
        )
    titles = [ax.get_title().replace("\n", " ") for ax in spectra.axes]
    assert [title.endswith(", extended") for title in titles[:3]] == [
        False,
        False,
        True,
    ]


def test_summary_of_a_run_without_a_restored_image():
    """The residual and the model; the residual alone if there is no model."""
    xds = images_of_a_run(1, "IV").drop_vars(list(RESTORED))
    for factor, expected in ((1.0, ["Residual", "Model"]), (0.0, ["Residual"])):
        xds["SKY_MODEL"] = factor * xds["SKY_MODEL"]
        document, _ = all_sections(report_of(xds))
        axes = figures_of(document)["summary"].axes
        titles = [ax.get_title() for ax in axes if ax.get_title()]
        assert titles == [f"{name} (Stokes I)" for name in expected]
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
    assert "The errors are those in the centre of the primary beam" in caption
    assert "primary beam" not in table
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
