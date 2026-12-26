"""Unit tests for the sections that the reports of the imaging applications share
(astroviper.distributed_applications.imaging.reports_generation: run_report, run_images,
imaging_report, convergence_report and method_report).

The images are made here from sources and a noise that are known, and the tables of the
report are compared with these."""

import types

import numpy as np
import pytest
import xarray as xr
from scipy.constants import speed_of_light

from astroviper.distributed_applications.imaging.reports_generation import (
    convergence_report,
    imaging_report,
    method_report,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    RunImages,
    channel_with_the_most,
    channels_text,
    find_sources,
)
from astroviper.distributed_applications.imaging.reports_generation.run_report import (
    RunReport,
)
from tests.utils.figures import figure_texts
from tests.utils.reports import RecordedReport

ARCSEC = np.pi / 180.0 / 3600.0
DIMS = ("time", "frequency", "polarization", "l", "m")
SIZE = 128
WIDTH = 6.0  # of the restoring beam in pixels of 1 arcsec
NOISE = 1e-4
LIMIT = 0.2
AREA = np.pi / (4.0 * np.log(2.0)) * WIDTH**2  # of the beam in pixels
# Places in pixels to the east and to the north, the brightness I, Q, U, V at the peak on
# the sky in Jy/beam, and the width of the convolved source in pixels.
SOURCES = (
    ((0, 0), (1.0, 0.1, -0.05, 0.02), WIDTH),
    ((25, -20), (0.05, 0.0, 0.0, 0.0), WIDTH),
    ((-30, 34), (0.02, 0.0, 0.004, 0.0), 2 * WIDTH),
)
SPECTRUM = (0.8, 1.0, 0.9, 0.7, 0.6, 0.5)


def _number(text):
    """The first number of a cell of a table."""
    return float(text.replace("\N{MINUS SIGN}", "-").split()[0])


def _distance(place):
    """The squared distance of the pixels from a place, in pixels."""
    offset = np.arange(SIZE) - SIZE // 2
    return (-offset[:, None] - place[0]) ** 2 + (offset[None, :] - place[1]) ** 2


def _primary_beam(squared_distance):
    return 0.5 ** (squared_distance / 45.0**2)


def _dataset(n_channels=2, stokes="IQUV", axis="frequency", seed=1):
    """The images of a run that recovered all sources, with noise in its residual."""
    from xradio.image import make_empty_sky_image

    xds = make_empty_sky_image(
        phase_center=np.array([1.0, 0.2]),
        image_size=[SIZE, SIZE],
        cell_size=np.array([-ARCSEC, ARCSEC]),
        frequency_coords=3e9 + 1e8 * np.arange(n_channels),
        pol_coords=list("IQUV") if stokes == "IQUV" else list(stokes),
        time_coords=[0],
        do_sky_coords=False,
    )
    shape = (1, n_channels, len(stokes), SIZE, SIZE)
    level = np.broadcast_to(_primary_beam(_distance((0, 0))), shape).copy()
    sky, model = np.zeros(shape), np.zeros(shape)
    for place, brightness, width in SOURCES:
        apparent = np.outer(SPECTRUM[:n_channels], brightness[: len(stokes)])
        apparent *= _primary_beam(place[0] ** 2 + place[1] ** 2)
        source = 0.5 ** (_distance(place) / (0.5 * width) ** 2)
        sky[0] += np.multiply.outer(apparent, source)
        flux = apparent * (width / WIDTH) ** 2
        model[0, ..., SIZE // 2 - place[0], SIZE // 2 + place[1]] += flux
    residual = NOISE * np.random.default_rng(seed).normal(size=shape)
    restored = sky + residual
    beams = np.broadcast_to([WIDTH * ARCSEC, WIDTH * ARCSEC, 0.0], (*shape[:3], 3))
    psf = 0.5 ** (_distance((0, 0)) / (0.5 * WIDTH) ** 2)
    xds = xds.assign(
        SKY_RESTORED=(DIMS, restored),
        SKY_RESTORED_PRIMARY_BEAM_CORRECTED=(
            DIMS,
            np.where(level >= LIMIT, restored / level, np.nan),
        ),
        SKY_RESIDUAL=(DIMS, residual),
        SKY_MODEL=(DIMS, model),
        PRIMARY_BEAM=(DIMS, level),
        POINT_SPREAD_FUNCTION=(DIMS, np.broadcast_to(psf, shape).copy()),
        BEAM_FIT_PARAMS_SKY_RESTORED=((*DIMS[:3], "beam_params_label"), beams),
        BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION=((*DIMS[:3], "beam_params_label"), beams),
    )
    if axis != "frequency":
        # As taylor_images.taylor_images gives them: one primary beam, point spread function
        # and restoring beam for all terms, and the reference frequency.
        xds = xds.drop_vars("frequency").rename({"frequency": axis})
        for name in xds.data_vars:
            if name == "PRIMARY_BEAM" or "SPREAD" in name or "BEAM_FIT" in name:
                xds[name] = xds[name].isel({axis: 0})
        xds = xds.assign_coords({axis: np.arange(n_channels), "frequency": 3e9})
    return xds


def _statistics(xds):
    """The statistics of the images of a run that its report takes."""
    found = {}
    corrected = "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"
    for name in ("SKY_RESIDUAL", "SKY_RESTORED", corrected, "SKY_MODEL"):
        if name not in xds:
            continue
        image = xds[name]
        largest, smallest = image.max(("l", "m")), image.min(("l", "m"))
        found[name.lower()] = xr.Dataset(
            {
                "max": largest,
                "min": smallest,
                "peak": largest.where(largest > -smallest, smallest),
                "sum": image.sum(("l", "m")),
                "rms": np.sqrt((image**2).mean(("l", "m"))),
                "median": image.median(("l", "m")),
                "mad_sigma": xr.where(largest > smallest, NOISE, 0.0),
            }
        )
    if "sky_residual" in found:
        residual = found["sky_residual"]
        residual["sensitivity"] = xr.full_like(residual["max"], 0.8 * NOISE)
        residual["entropy"] = xr.full_like(residual["max"], 7.25)
    return found


def _run(xds, return_dict=None, parameters=None, **options):
    statistics = _statistics(xds)
    noise = None
    if "sky_residual" in statistics:
        noise = statistics["sky_residual"]["mad_sigma"]
    images = RunImages(xds, primary_beam_limit=LIMIT, noise=noise)
    return RunReport(
        {"image_statistics": statistics, **(return_dict or {})},
        parameters,
        images,
        **options,
    )


def _sections(run):
    """All sections of a report, but for the processing."""
    document = RecordedReport()
    run.add_summary(document)
    run.add_comparison(document)
    run.add_images(document)
    run.add_quality(document)
    run.add_convergence(document)
    run.add_method(document)
    notes = [note for (note,) in document.arguments("note")]
    assert not [note for note in notes if "could not be" in note], notes
    return document, notes


def _figures(document):
    return {name: figure for figure, name, _ in document.arguments("figure")}


def _tables(document):
    return [args[0] for name, args, _ in document.calls if name == "table"]


def _table_with(document, column):
    """The first table with a column whose name starts so."""
    return next(
        table
        for table in _tables(document)
        if any(str(name).startswith(column) for name in table.columns)
    )


def _summary(document):
    table = _table_with(document, "quantity")
    return dict(zip(table["quantity"], table["value"], strict=True))


def test_numbers_of_a_polarized_field():
    """The summary, the table of the sources and that of the statistics against the
    sources and the noise that were put into the images."""
    xds = _dataset()
    run = _run(xds)
    assert run.channel == 1  # that with the most flux
    document, notes = _sections(run)

    np.testing.assert_array_equal(
        run.sources.places,
        [(SIZE // 2 - east, SIZE // 2 + north) for (east, north), _, _ in SOURCES],
    )
    table = _table_with(document, "primary beam")
    level = [_primary_beam(east**2 + north**2) for (east, north), _, _ in SOURCES]
    for row, ((east, north), brightness, width) in enumerate(SOURCES):
        cells = table.iloc[row]
        assert _number(cells["east (arcsec)"]) == pytest.approx(east)
        assert _number(cells["north (arcsec)"]) == pytest.approx(north)
        assert _number(cells["primary beam"]) == pytest.approx(level[row], rel=1e-2)
        value, _, noise = cells["I (Jy/beam)"].split()
        assert float(noise) == pytest.approx(NOISE / level[row], rel=0.06)
        assert float(value) == pytest.approx(brightness[0], abs=5 * NOISE / level[row])
        # the source without noise, divided by the primary beam at each pixel
        source = 0.5 ** (_distance((east, north)) / (0.5 * width) ** 2)
        on_sky = source * level[row] / _primary_beam(_distance((0, 0)))
        flux = brightness[0] * on_sky.sum() / AREA
        assert _number(cells["flux I (Jy)"]) == pytest.approx(flux, rel=0.02)
    table = _table_with(document, "linear polarization")
    assert _number(table["linear polarization"].iloc[0]) == pytest.approx(
        100 * np.hypot(0.1, 0.05), abs=0.1
    )
    assert _number(table["angle"].iloc[0].rstrip("\N{DEGREE SIGN}")) == pytest.approx(
        np.degrees(0.5 * np.arctan2(-0.05, 0.1)), abs=0.1
    )
    limit = table["linear polarization"].iloc[1]
    assert limit.startswith("< ") and not table["angle"].iloc[1]
    assert _number(limit[2:]) == pytest.approx(
        100 * 3 * NOISE / level[1] / SOURCES[1][1][0], rel=0.05
    )
    assert _number(table["linear polarization"].iloc[2]) == pytest.approx(20, abs=3)

    summary = _summary(document)
    assert summary["Noise of the residual"] == (
        "I 100, Q 100, U 100, V 100 \N{MICRO SIGN}Jy per beam"
    )
    assert summary["Noise that the weights give"].startswith("I 80, Q 80, U 80, V 80")
    assert summary["Dynamic range"].startswith("10000, the peak of Stokes I before")
    # On the sky, although the images are the sky times the primary beam.
    for quantity, values in (
        ("Peak of the image", SOURCES[0][1]),
        (
            "Flux of the model",
            sum(np.array(b) * (w / WIDTH) ** 2 for _, b, w in SOURCES),
        ),
    ):
        *planes, unit = summary[quantity].split(", ")
        assert unit == "corrected for the primary beam"
        numbers = [_number(text.split()[1]) for text in planes]
        np.testing.assert_allclose(numbers, values, atol=5e-3, err_msg=quantity)
    assert summary["Channel of these numbers"] == "channel 1 (of 0 to 1), 3.1 GHz"

    table = _table_with(document, "robust rms")
    assert (table["entropy"] == 7.25).all()
    np.testing.assert_allclose(
        table["largest (\N{MICRO SIGN}Jy/beam)"],
        1e6 * xds["SKY_RESIDUAL"].max(("l", "m")).values.ravel(),
    )
    told = " ".join(text for (text,) in document.arguments("text"))
    assert "visibilities give: I 1.25, Q 1.25, U 1.25, V 1.25." in told
    assert not [note for note in notes if "lies in no source" in note]
    # Most pixels of a model are empty: its median tells nothing.
    of_model = next(
        [str(name).split(" (")[0] for name in table]
        for table in _tables(document)
        if any("/pixel" in str(name) for name in table)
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
    } <= set(_figures(document))
    # The lines of the electric field are explained where they are drawn.
    texts = " ".join(figure_texts(_figures(document)["summary"]))
    assert "direction of the electric field" in texts and "same length" in texts


def test_many_channels_show_the_values_farthest_from_0():
    """The sign of the largest value over the channels stays; the spectra are those of the
    pixels of the sources."""
    xds = _dataset(6)
    xds["SKY_RESIDUAL"][0, 3, 0, 40, 50] = -20 * NOISE
    run = _run(xds)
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
    figures = _figures(document)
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
    # In the unit of the panel, a curve for each Stokes plane.
    lines = [
        line.get_ydata()
        for line in figures["spectra_of_the_sources"].axes[0].lines
        if len(line.get_ydata()) == 6
    ]
    # Stokes I is drawn last, over the other planes.
    np.testing.assert_allclose(lines[-1], SPECTRUM, atol=6 * NOISE)
    np.testing.assert_allclose(lines[-2], 0.1 * np.array(SPECTRUM), atol=6 * NOISE)


RESTORED = {"SKY_RESTORED", "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"}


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
    xds = _dataset(**options).drop_vars(list(without))
    document, notes = _sections(_run(xds))
    names = [name for name in _figures(document) if "emission" not in name]
    assert names == figures
    told = " ".join(notes)
    assert ("restore=True" in told) == bool(RESTORED <= without)
    assert ("the residual (sky_residual)" in told) == ("SKY_RESIDUAL" in without)
    assert ("The primary beam was not kept" in told) == ("PRIMARY_BEAM" in without)
    summary = _summary(document)
    if options.get("axis") == "taylor_term":
        assert summary["Planes of the image"] == (
            "2 Taylor terms about the reference frequency 3 GHz; Stokes I, Q, U, V"
        )
        assert summary["Taylor term of these numbers"] == (
            "Taylor term 0 (of 0 to 1), reference frequency 3 GHz"
        )
    if options.get("stokes") == ("XX", "YY"):
        assert summary["Planes of the image"].endswith("GHz; XX, YY")
        titles = {
            name: figure_texts(figure)[0] for name, figure in _figures(document).items()
        }
        assert titles["images_channel_2"] == "The images of each polarization"
    assert summary["Deconvolution"].startswith("none")


def test_summary_of_a_run_without_a_restored_image():
    """The residual and the model; the residual alone if there is no model."""
    xds = _dataset(1, "IV").drop_vars(list(RESTORED))
    for factor, expected in ((1.0, ["Residual", "Model"]), (0.0, ["Residual"])):
        xds["SKY_MODEL"] = factor * xds["SKY_MODEL"]
        document, _ = _sections(_run(xds))
        axes = _figures(document)["summary"].axes
        titles = [ax.get_title() for ax in axes if ax.get_title()]
        assert titles == [f"{name} (Stokes I)" for name in expected]


@pytest.mark.parametrize("n_channels, n_drawn", [(1, 1), (40, 16)])
def test_channels_of_the_taylor_terms(n_channels, n_drawn):
    """The summary tells them, and the baselines are drawn at their frequencies."""
    run = _run(_dataset(2, axis="taylor_term"))
    run.images.data_frequency = 1e9 * np.linspace(2.0, 4.0, n_channels)
    channels = (
        "40 channels from 2 to 4 GHz" if n_drawn == 16 else "one channel at 2 GHz"
    )
    document = RecordedReport()
    run.add_summary(document)
    assert _summary(document)["Planes of the image"] == (
        f"2 Taylor terms about the reference frequency 3 GHz, of {channels}; "
        "Stokes I, Q, U, V"
    )
    baselines = types.SimpleNamespace(uvw=np.array([[300.0, 0, 0], [0, 900.0, 10.0]]))
    imaging_report.add_uv_coverage(document, run.images, 0, baselines)
    figure = _figures(document)["uv_coverage"]
    told = figure_texts(figure)[1].replace("\n", " ")
    assert f"All channels of the image: {channels}" in told
    assert ("16 of them are drawn" in told) == (n_drawn == 16)
    # Each baseline of each channel, and its conjugate.
    u, _ = np.hstack([line.get_data() for line in figure.axes[0].lines])
    assert len(u) == 2 * 2 * n_drawn
    longest = 300.0 * run.images.data_frequency[-1] / speed_of_light
    assert u.max() == pytest.approx(longest / 1e3)


def test_position_angles_of_the_beams(monkeypatch):
    """From -90 to 90 degrees, and their statistics without a jump between these."""
    name, angle = (
        "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
        "position angle (\N{DEGREE SIGN})",
    )
    xds = _dataset(2, "I")
    beams = xds[name].values.copy()
    beams[0, :, 0, 2] = np.radians([89.0, 271.0])
    images = RunImages(
        xds.assign({name: (xds[name].dims, beams)}), primary_beam_limit=LIMIT
    )
    tables = []
    for most_rows in (2, 1):
        monkeypatch.setattr(imaging_report, "MAX_BEAM_ROWS", most_rows)
        document = RecordedReport()
        imaging_report.add_beams(document, images)
        tables.append(document.arguments("table")[0][0])
    np.testing.assert_allclose(tables[0][angle], [89.0, -89.0])
    np.testing.assert_allclose(tables[1].loc[(angle, "mean")], 90.0)


def test_region_with_the_emission_is_shown_apart():
    """A large image with its sources near the middle gets pictures of this region, with
    the scale of the whole image."""
    xds = _dataset(1)
    region = RunImages(xds, primary_beam_limit=LIMIT)
    assert imaging_report.emission_region(region, 0) is None
    # The same pixels in the middle of a larger image.
    pad = {name: (3 * SIZE // 2, 3 * SIZE // 2) for name in ("l", "m")}
    wide = xds.drop_vars(["right_ascension", "declination"], errors="ignore").pad(
        pad, constant_values=0.0
    )
    offset = np.arange(4 * SIZE) - 2 * SIZE
    wide = wide.assign_coords(l=-offset * ARCSEC, m=offset * ARCSEC)
    document, _ = _sections(_run(wide))
    figures = _figures(document)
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


def test_model_without_sources_is_told():
    """The flux that the model of Stokes V holds outside of all sources."""
    xds = _dataset(1)
    rng = np.random.default_rng(3)
    model = xds["SKY_MODEL"].values
    model[0, 0, 3] = 0.0
    pixels = rng.integers(4, SIZE - 4, size=(2, 200))
    model[(0, 0, 3, *pixels)] = 1e-4 * rng.choice([-1, 1], 200)
    restored = xds["SKY_RESTORED"].values
    restored[0, 0, 3] = NOISE * rng.normal(size=(SIZE, SIZE))
    run = _run(xds)
    parts = run.images.model_in_sources(0)
    flux, part, noise = parts["V"]
    assert flux == pytest.approx(np.abs(model[0, 0, 3]).sum()) and part < 0.1
    assert noise == NOISE
    assert parts["I"].part == pytest.approx(1.0)
    assert [label for label in parts if parts[label].is_elsewhere] == ["V"]
    document = RecordedReport()
    run.add_summary(document)
    told = _summary(document)["Flux of the model"]
    assert told.endswith(f"; in sources lie only {100 * part:.2g} % of V")
    convergence_report._tell_models_without_sources(
        document, run.images, {(0, label): found for label, found in parts.items()}
    )
    ((note,),) = document.arguments("note")
    assert f"only {100 * part:.2g} % of the {1e3 * flux:.3g} mJy of Stokes V" in note
    assert "channel 0 (sums" in note  # the only plane


def _deconvolution(n_channels=1, stokes="IQUV", n_cycles=3, **fields):
    """The record of a run: ``{key: fields}`` as in ``return_dict["deconvolution"]``."""
    from astroviper.processing_functions.imaging.utils.imaging_dict import Key

    record = {}
    for channel in range(n_channels):
        for pol, label in enumerate(stokes):
            peak = 1.0 / (1 + pol) * 4.0 ** -np.arange(n_cycles + 1)
            record[Key(0, pol, channel)] = {
                "stokes": label,
                "frequency": 3e9 + 1e8 * channel,
                "n_cycles": n_cycles,
                "iter_total": 10 * n_cycles,
                "iter_done": [10] * n_cycles,
                "start_peakres": list(peak[:-1]),
                "peakres_start": float(peak[0]),
                "peakres_final": float(peak[-1]),
                "peakres": list(peak[1:]),
                "threshold_per_cycle": list(0.3 * peak[:-1]),
                "model_flux": list(1.0 - peak[1:]),
                "masksum": [500] * n_cycles,
                "model_update_stop_code": [2] * n_cycles,
                "stop_code_imaging": 9,
                **{name: function(pol, channel) for name, function in fields.items()},
            }
    return record


def test_fit_of_the_model():
    """Chi squared divided by the number of the real values, a line for each set of planes
    that have the same; nothing without these fields of the record."""
    chi_squared = np.array([9e4, 3e4, 2.1e4, 2.04e4])
    n_valid = np.array([10_000] * 4)
    record = _deconvolution(
        chi_squared=lambda pol, channel: list(chi_squared),
        n_valid=lambda *_: list(n_valid),
    )
    run = _run(_dataset(1), {"deconvolution": record})
    document = RecordedReport()
    run.add_convergence(document)
    figure = _figures(document)["fit_of_the_model"]
    (line, *_) = figure.axes[0].lines
    np.testing.assert_allclose(line.get_ydata(), chi_squared / (2 * n_valid))
    texts = " ".join(figure_texts(figure))
    assert "Stokes I, Q, U, V" in texts
    assert "stays far above 1" in texts

    run = _run(_dataset(1), {"deconvolution": _deconvolution()})
    document = RecordedReport()
    run.add_convergence(document)
    assert "fit_of_the_model" not in _figures(document)
    table = _table_with(document, "why it ended")
    assert list(table["why it ended"]) == ["limit of the cycles reached"] * 4
    np.testing.assert_allclose(
        table["at the end (mJy/beam)"], 1e3 / 4**3 / np.arange(1, 5)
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
    run = _run(
        _dataset(1),
        {"deconvolution": _deconvolution()},
        {"cycle_control_params": controls},
    )
    document = RecordedReport()
    run.add_convergence(document)
    ((table, caption),) = [
        (args[0], options["caption"].replace("\N{NO-BREAK SPACE}", " "))
        for name, args, options in document.calls
        if name == "table" and "why it ended" in args[0]
    ]
    assert caption.endswith(expected)
    column = [name for name in table if name.startswith("threshold")]
    assert len(column) == ("threshold" in controls)
    if column:
        np.testing.assert_allclose(
            table[column[0]], np.broadcast_to(1e3 * np.array(controls["threshold"]), 4)
        )


@pytest.mark.parametrize(
    "parameters, expected",
    [
        (
            {"gridder": "w_projection", "deconvolver": "asp"},
            {
                "Transform": "w projection",
                "Weights": "natural",
                "Deconvolver": "Asp (Coral)",
                "Clean mask": "none: where the primary beam is above 0.2",
            },
        ),
        (
            {
                "deconvolver": "asp",
                "cycle_control_params": {"asp_residual_components": False},
                "auto_mask_params": {"noise_threshold": 5.0},
                "imaging_weights_params": {"weighting": "briggs", "robust": 0.5},
            },
            {
                "Transform": "gridding with an anti-aliasing kernel",
                "Weights": "Briggs, robust 0.5",
                "Deconvolver": "Asp",
                "Clean mask": "automatic (auto_mask_params)",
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
    assert dict(method_report.method_rows(images, parameters)) == expected


EFFECTS = [
    "w term",
    "Primary beam",
    "Squint",
    "Off-axis leakage",
    "Beam rotation",
    "Pointing of the antennas",
    "Direction of Q and U",
]


def _corrections(parameters, models=None, stokes="IQUV", corrected=True):
    """The rows of the effects. ``models`` holds the name and the effects of each beam
    model of a run."""
    record = None
    if models is not None:
        names = ("name", "effects")
        record = {"beam_models": [dict(zip(names, m, strict=False)) for m in models]}
    rows = method_report.correction_rows(
        types.SimpleNamespace(
            corrected=corrected,
            stokes=list(stokes),
            axis="frequency",
            phase_centers=None,
        ),
        parameters,
        method_report.grid_of_run(parameters),
        record,
    )
    assert [effect for effect, _ in rows] == EFFECTS
    return dict(rows)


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
            "corrected, with a beam for each receptor, as far as it is in the beam model",
            "corrected, with all 16 Mueller terms, as far as it is in the beam model",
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


def test_the_summary_tells_what_is_corrected():
    """The effects stand in one group of its table, and below it those that no run
    corrects."""
    for return_dict, first in (
        ({}, "not corrected"),
        ({"measurement_equation": {"beam_models": [{"name": "a"}]}}, "corrected"),
    ):
        document = RecordedReport()
        run = _run(_dataset(), return_dict, {"gridder": "anti_alias"})
        run.add_summary(document)
        table = _table_with(document, "quantity")
        group = np.flatnonzero(table.index == "Corrections")[0]
        rows = table.iloc[group : group + len(EFFECTS)]
        assert rows["quantity"].tolist() == EFFECTS
        assert all(value.startswith(first) for value in rows["value"])
        ((sentence,),) = document.arguments("text")
        assert sentence == method_report.NOT_CORRECTED


def test_channels_without_data():
    """The summary names them with their frequencies, and they get no figure."""
    xds = _dataset(n_channels=4)
    for name in ("SKY_RESIDUAL", "SKY_RESTORED", "SKY_MODEL"):
        xds[name][:, 1:3] = 0.0
    document, notes = _sections(
        _run(xds.drop_vars("SKY_RESTORED_PRIMARY_BEAM_CORRECTED"))
    )
    summary = _summary(document)
    assert (
        summary["Channels without data"] == "2 of 4: channels 1 to 2 (3.1 to 3.2 GHz)"
    )
    assert "without a figure: channels 1 to 2 (3.1 to 3.2 GHz)." in " ".join(notes)
    shown = [name for name in _figures(document) if name.startswith("images_channel")]
    assert shown == ["images_channel_0", "images_channel_3"]
    frequency = 3e9 + 1e7 * np.arange(40)
    assert channels_text([7], frequency) == "channel 7 (3.07 GHz)"
    assert channels_text([0, 1, 2, 7], frequency) == (
        "channels 0 to 2 (3 to 3.02 GHz), 7 (3.07 GHz)"
    )
    assert channels_text(range(1, 40, 2), frequency) == (
        "20 ranges of channels from 1 to 39 (3.01 to 3.39 GHz)"
    )


def test_channel_with_the_most():
    """In the middle of channels with the same flux, and without any number."""
    assert channel_with_the_most([1.0, 3.0, 2.0]) == 1
    assert channel_with_the_most([1.0, 1.0, 1.0, 1.0, 1.0]) == 2
    assert channel_with_the_most([np.nan, 1.0, np.nan]) == 1
    assert channel_with_the_most([np.nan] * 3) == 1


def test_no_source_above_the_noise():
    xds = _dataset(1, "I")
    xds["SKY_RESTORED"][:] = xds["SKY_RESIDUAL"]
    xds["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"][:] = (
        xds["SKY_RESIDUAL"] / xds["PRIMARY_BEAM"]
    ).where(xds["PRIMARY_BEAM"] >= LIMIT)
    run = _run(xds)
    assert len(find_sources(run.images, 0).places) == 0
    document, notes = _sections(run)
    assert "No source is brighter than 10 times the noise at 3 GHz." in notes
    assert "sources_from_1" not in _figures(document)
