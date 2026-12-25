"""Unit tests for astroviper.distributed_applications.imaging.reports_generation.known_sky_report.

The images are made here from sources and errors that are known, and the numbers of the
report are compared with sums over these sources."""

import numpy as np
import pytest
import xarray as xr

from astroviper.distributed_applications.imaging.reports_generation.known_sky_report import (
    KnownSkyComparison,
    add_known_sky_comparison,
    known_sky_rows,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    channel_text,
    ranges_text,
)
from astroviper.utils.io.image_store import write_zarr_image_store
from tests.utils.figures import figure_texts
from tests.utils.reports import RecordedReport

CELL = np.radians(1.0 / 3600)
CENTER = np.array([1.0, 0.2])
DIMS = ("time", "frequency", "polarization", "l", "m")
FFT = {"fft_backend": "scipy", "processing_function_threads": 1}
LIMIT = 0.2


def _empty(size, frequency, stokes="IQUV", cell=CELL, frame="icrs"):
    from xradio.image import make_empty_sky_image

    return make_empty_sky_image(
        phase_center=CENTER,
        image_size=[size, size],
        cell_size=np.array([-cell, cell]),
        frequency_coords=np.atleast_1d(frequency),
        pol_coords=list(stokes),
        time_coords=[0],
        direction_reference=frame,
        do_sky_coords=False,
    )


def _gaussian(size, offset, width):
    """A round Gaussian about a place in pixels to the east and to the north."""
    east = -(np.arange(size) - size // 2)[:, None] - offset[0]
    north = (np.arange(size) - size // 2)[None, :] - offset[1]
    return np.exp(-4.0 * np.log(2.0) * (east**2 + north**2) / width**2)


def _write_known_sky(path, size, frequency, sources, stokes="IQUV", **options):
    """``sources``: ((east, north) in pixels, [n_frequency, n_stokes] or [n_stokes] Jy)."""
    known = _empty(size, frequency, stokes, **options)
    sky = np.zeros((1, np.size(frequency), len(stokes), size, size))
    for (east, north), flux in sources:
        sky[0, :, :, size // 2 - east, size // 2 + north] += flux
    known["SKY"] = (DIMS, sky)
    return write_zarr_image_store(known, str(path), overwrite=True)


def _comparison(img_xds, path, noise=None, **options):
    n_time, n_frequency, n_stokes = img_xds["SKY_RESTORED"].shape[:3]
    if noise is not None:
        noise = xr.DataArray(
            np.broadcast_to(noise, (n_time, n_frequency, n_stokes)),
            dims=DIMS[:3],
            coords={"polarization": img_xds["polarization"].values},
        )
    options = {"primary_beam_limit": LIMIT, **FFT, **options}
    return KnownSkyComparison(img_xds, str(path), noise=noise, **options)


def _tables(document):
    return [args[0] for name, args, _ in document.calls if name == "table"]


def _figures(document):
    return {args[1]: args[0] for args in document.arguments("figure")}


def _column(table, start):
    """The values of the column whose name starts so, and its unit."""
    (name,) = [name for name in table.columns if name.startswith(start)]
    return table[name].values, name[name.rindex("(") + 1 : -1]


# --------------------------------------------------------------------------------------
# Few sources, two channels
# --------------------------------------------------------------------------------------

SIZE = 96
WIDTH = 6.0  # of the restoring beam in pixels
FREQUENCY = np.array([3.0e9, 3.1e9])
SPECTRUM = np.array([1.0, 1.2])
SOURCES = (
    ((0, 0), np.array([1.0, 0.1, -0.05, 0.02])),
    ((20, -12), np.array([0.5, -0.1, 0.08, 0.0])),
    ((-14, 22), np.array([0.25, 0.0, 0.0, 0.0])),
)
NOISE = 1e-4
# Errors that are put into the restored image of channel 1: a place, and I, Q, U, V.
ERROR_AT, ERROR = (-30, 5), np.array([0.012, 0.003, -0.004, 0.0])
AREA = np.pi / (4.0 * np.log(2.0)) * WIDTH**2  # of the beam in pixels


def _primary_beam(offset):
    return 0.5 ** ((offset[0] ** 2 + offset[1] ** 2) / 45.0**2)


def _small_image():
    """The apparent image of the sources, with the errors."""
    xds = _empty(SIZE, FREQUENCY)
    east = -(np.arange(SIZE) - SIZE // 2)[:, None]
    north = (np.arange(SIZE) - SIZE // 2)[None, :]
    level = np.broadcast_to(_primary_beam((east, north)), (1, 2, 4, SIZE, SIZE)).copy()
    sky = np.zeros(level.shape)
    model = np.zeros(level.shape)
    for offset, flux in SOURCES:
        apparent = np.outer(SPECTRUM, flux) * _primary_beam(offset)
        shape = _gaussian(SIZE, offset, WIDTH)
        sky[0] += np.multiply.outer(apparent, shape)
        pixel = (SIZE // 2 - offset[0], SIZE // 2 + offset[1])
        model[(0, slice(None), slice(None), *pixel)] = apparent
    sky[0, 1] += np.multiply.outer(ERROR, _gaussian(SIZE, ERROR_AT, 3.0))
    xds["SKY_RESTORED"] = (DIMS, sky)
    xds["SKY_MODEL"] = (DIMS, model)
    xds["PRIMARY_BEAM"] = (DIMS, level)
    beam = [WIDTH * CELL, WIDTH * CELL, 0.0]
    xds["BEAM_FIT_PARAMS_SKY_RESTORED"] = (
        (*DIMS[:3], "beam_params_label"),
        np.broadcast_to(beam, (1, 2, 4, 3)).copy(),
    )
    return xds


@pytest.mark.parametrize("size", [SIZE, 160, 64])
def test_numbers_and_figures_of_an_image_with_known_errors(tmp_path, size):
    """The true sky has as many pixels as the image, more, or fewer; a source outside of
    the image is told, not compared."""
    path = tmp_path / "sky.img.zarr"
    outside = [((70, 0), np.array([0.07, 0, 0, 0]))] if size == 160 else []
    fluxes = [(at, np.outer(SPECTRUM, flux)) for at, flux in (*SOURCES, *outside)]
    _write_known_sky(path, size, FREQUENCY, fluxes)
    comparison = _comparison(_small_image(), path, NOISE)
    # The second channel has more flux, and the error.
    assert (comparison.brightest, comparison.worst) == (1, 1)
    document = RecordedReport()
    add_known_sky_comparison(document, comparison, shortest_baseline=1000.0)
    figures = _figures(document)
    assert list(figures) == [
        "true_sky_comparison",
        "true_sky_comparison_stokes",
        "true_sky_comparison_scales",
        "true_sky_comparison_sources",
    ]
    title, subtitle, explanation = figure_texts(figures["true_sky_comparison"])
    assert title.endswith("total intensity and linear polarization")
    assert subtitle.startswith(
        "Channel 1 (of 0 to 1), 3.1 GHz. The restored image is not"
    )
    assert "restoring beam, 6 arcsec, round." in explanation.replace(
        "\N{NO-BREAK SPACE}", " "
    )
    # 1000 m are 10340 wavelengths, 20 arcsec
    (mark,) = [
        line
        for line in figures["true_sky_comparison_scales"].axes[0].lines[-1:]
        if len(set(line.get_xdata())) == 1
    ]
    assert mark.get_xdata()[0] == pytest.approx(
        299792458.0 / 3.1e9 / 1000.0 / CELL, rel=1e-6
    )

    numbers, fluxes, sources = _tables(document)
    names = ["I", "Q", "U", "V", "linear polarization"]
    assert list(numbers.index) == list(fluxes.index) == names
    peak = 1.2
    largest, unit = _column(numbers, "largest |F|")
    assert unit == "%"
    # The error lies on the wings of no source: 40 % of a beam are 1e-12 there.
    expected = np.array([*np.abs(ERROR), np.hypot(0.003, 0.004)]) / peak * 100
    np.testing.assert_allclose(largest, expected, rtol=1e-6, atol=1e-9)
    shape = _gaussian(SIZE, ERROR_AT, 3.0)
    compared = comparison.compare(1)["COMPARED"].values
    assert compared.sum() == min(size, SIZE) ** 2
    rms, _ = _column(numbers, "rms of F")
    np.testing.assert_allclose(
        rms, expected * np.sqrt((shape[compared] ** 2).mean()), rtol=1e-6, atol=1e-9
    )
    noise, _ = _column(numbers, "noise / peak")
    np.testing.assert_allclose(noise[:4], 100 * NOISE / peak)
    np.testing.assert_allclose(
        _column(numbers, "model alone, largest")[0], 0, atol=1e-10
    )

    # The flux in the pixels of the figures, which are all that are compared
    true = sum(
        np.append(flux, np.nan)
        * 1.2
        * _primary_beam(at)
        * _gaussian(SIZE, at, WIDTH)[compared].sum()
        / AREA
        for at, flux in SOURCES
    )
    found, unit = _column(fluxes, "true flux")
    assert unit == "Jy"
    np.testing.assert_allclose(found, true, rtol=1e-6)
    extra = np.append(ERROR, np.nan) * shape[compared].sum() / AREA
    np.testing.assert_allclose(_column(fluxes, "flux in")[0], true + extra, rtol=1e-6)
    noise, unit = _column(fluxes, "noise of the flux")
    assert unit == "Jy" and np.isnan(noise[4])
    np.testing.assert_allclose(noise[:4], NOISE * np.sqrt(compared.sum() / AREA))
    angle, _ = _column(fluxes, "rms error of the angle")
    assert np.isnan(angle[:4]).all() and angle[4] < 1e-6

    assert _column(sources, "to the east")[0] == pytest.approx([0, 20, -14])
    assert _column(sources, "to the north")[0] == pytest.approx([0, -12, 22])
    apparent = np.array([1.2 * flux[0] * _primary_beam(at) for at, flux in SOURCES])
    np.testing.assert_allclose(_column(sources, "true flux")[0], apparent, rtol=1e-9)
    np.testing.assert_allclose(
        _column(sources, "measured flux")[0], apparent, rtol=1e-9
    )

    notes = " ".join(note for (note,) in document.arguments("note"))
    total = sum(flux[0] for _, flux in (*SOURCES, *outside))
    if outside:
        part = f"{100 * 0.07 / total:.2g} % of the flux of the true sky lies outside"
        assert part in notes
    else:
        assert notes == ""


def test_true_sky_that_does_not_belong_to_the_image(tmp_path):
    """A note tells what differs and how the simulator writes the right image."""
    img_xds = _small_image()
    for options, message in (
        ({"cell": 1.1 * CELL}, "along l its cells are 1.1 times as large"),
        ({"stokes": ("RR", "LL")}, "has the planes RR, LL, the image I, Q, U, V"),
    ):
        path = _write_known_sky(
            tmp_path / "other.img.zarr", 32, FREQUENCY, (), **options
        )
        document = RecordedReport()
        add_known_sky_comparison(document, _comparison(img_xds, path))
        assert [name for name, _, _ in document.calls] == ["section", "note"]
        ((note,),) = document.arguments("note")
        assert note.startswith("No comparison with the true sky") and message in note
    path = _write_known_sky(
        tmp_path / "cells.img.zarr", 32, FREQUENCY, (), cell=2 * CELL
    )
    ((note,),) = _noted(img_xds, path)
    assert "96 \N{MULTIPLICATION SIGN} 96 pixels of 1 arcsec" in note
    assert (
        "sky_image_params = {'image_store': 'sky.img.zarr', 'image_size': [96, 96]"
        in note
    )
    # A restored image is no known sky.
    path = write_zarr_image_store(img_xds, str(tmp_path / "restored.img.zarr"))
    ((note,),) = _noted(img_xds, path)
    assert "has no variable SKY, the sky in Jy/pixel" in note
    # A run writes FK5 for data in ICRS unless it is told the frame.
    path = _write_known_sky(
        tmp_path / "frame.img.zarr", 32, FREQUENCY, SOURCES[:1], frame="fk5"
    )
    comparison = _comparison(img_xds, path)
    assert comparison.statistics is not None
    assert (
        "its directions are in fk5, those of the image in icrs" in comparison.notes[0]
    )
    # Without a beam or an image there is nothing to compare.
    path = _write_known_sky(tmp_path / "sky.img.zarr", 32, FREQUENCY, SOURCES[:1])
    for left_out, message in (
        (["BEAM_FIT_PARAMS_SKY_RESTORED"], "the restoring beam was not kept"),
        (["SKY_RESTORED"], "neither a restored image nor the model and the residual"),
    ):
        comparison = KnownSkyComparison(
            img_xds.drop_vars(left_out), path, primary_beam_limit=LIMIT, **FFT
        )
        assert message in comparison.notes[-1] and comparison.statistics is None


def _noted(img_xds, path):
    document = RecordedReport()
    add_known_sky_comparison(document, _comparison(img_xds, path))
    return document.arguments("note")


# --------------------------------------------------------------------------------------
# Many sources
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("has_error", [False, True])
def test_wide_image_gets_pictures_of_its_sources(tmp_path, has_error):
    """130 beams with a bright point source, a cloud and faint sources: the errors of a
    picture of a source are parts of its own peak, and the place of the largest error has a
    picture if it is more than noise."""
    size, width = 520, 4.0
    cloud = (-140, 120)
    points = (((150, -160), 5.0), ((60, 200), 0.02), ((-60, -100), 0.05))
    frequency = [1.4e9]
    known = _empty(size, frequency, "IQU")
    sky = np.zeros((1, 1, 3, size, size))
    for (east, north), flux in points:
        sky[0, 0, 0, size // 2 - east, size // 2 + north] = flux
    shape = _gaussian(size, cloud, 40.0)
    sky[0, 0] += np.multiply.outer([1.0, 0.1, -0.1], shape / shape.sum())
    known["SKY"] = (DIMS, sky)
    path = write_zarr_image_store(known, str(tmp_path / "sky.img.zarr"))
    area = np.pi / (4.0 * np.log(2.0)) * width**2
    # A Gaussian with a Gaussian beam: the widths add in squares.
    wider = np.hypot(40.0, width)
    peak = area / (np.pi / (4.0 * np.log(2.0)) * wider**2)
    restored = np.multiply.outer([1.0, 0.1, -0.1], peak * _gaussian(size, cloud, wider))
    for offset, flux in points:
        restored[0] += flux * _gaussian(size, offset, width)
    noise = 2e-5
    error_at = np.array([(-140, 125), (-200, -200)])[int(has_error)]
    restored[0] += 0.01 * peak * _gaussian(size, error_at, width)
    if has_error:
        restored[0] += 0.02 * _gaussian(size, error_at, width)
    img_xds = _empty(size, frequency, "IQU")
    img_xds["SKY_RESTORED"] = (DIMS, restored[None, None].astype(np.float32))
    beam = np.broadcast_to([width * CELL, width * CELL, 0.0], (1, 1, 3, 3)).copy()
    img_xds["BEAM_FIT_PARAMS_SKY_RESTORED"] = ((*DIMS[:3], "beam_params_label"), beam)
    document = RecordedReport()
    add_known_sky_comparison(document, _comparison(img_xds, path, noise))

    figures = _figures(document)
    names = ["", "_stokes", "_brightest_source", "_extended_source"]
    names += ["_extended_source_stokes"] + has_error * ["_largest_error"]
    names += ["_scales", "_sources"]
    assert list(figures) == [f"true_sky_comparison{name}" for name in names]
    headings = [text for (text,) in document.arguments("subsection")]
    assert headings == [
        "The whole image",
        "The brightest source",
        "The brightest extended source",
        *(has_error * ["The region of the largest error"]),
    ]
    explanation = figure_texts(figures["true_sky_comparison"])[2]
    assert "Circles: the 3 brightest compact sources of the true sky." in explanation
    assert "the brightest source (1), the brightest extended source (2)" in explanation
    explanation = figure_texts(figures["true_sky_comparison_extended_source"])[2]
    assert "in Stokes I in this region, " in explanation
    middle = "The middle is 140 arcsec west and 120 arcsec north of the centre"
    assert middle in explanation

    tables = _tables(document)
    peaks = [_column(tables[index], "peak of the true sky") for index in (0, 2, 4)]
    values = [column[0] / (1 if unit == "Jy/beam" else 1e3) for column, unit in peaks]
    np.testing.assert_allclose(values, [5.0, 5.0, peak], rtol=2e-3)
    largest, unit = _column(tables[4], "largest |F|")
    if not has_error:
        assert unit == "%"
        # One per cent of the peak of the cloud; of the point source 0.002 per cent.
        assert largest[0] == pytest.approx(1.0, rel=2e-3)
        assert _column(tables[0], "largest |F|")[0][0] * 1e-6 == pytest.approx(
            0.01 * peak / 5.0, rel=2e-3
        )


# --------------------------------------------------------------------------------------
# A line cube
# --------------------------------------------------------------------------------------


def test_channels_of_a_line(tmp_path):
    """Channels without a line, or without a beam, are not compared, and in a channel that
    is hardly brighter than the noise the error is not the largest of the cube."""
    n_channel, size, width = 12, 64, 5.0
    frequency = 230e9 + 1e6 * np.arange(n_channel)
    line = np.array([0, 0, 1e-3, 0.2, 0.5, 1.0, 1.0, 1.0, 0.5, 0.2, 0, 0])
    path = _write_known_sky(
        tmp_path / "sky.img.zarr", size, frequency, [((5, 3), line[:, None])], "I"
    )
    img_xds = _empty(size, frequency, "I")
    restored = np.multiply.outer(line, _gaussian(size, (5, 3), width))[None, :, None]
    noise = 4e-4
    restored[0, 2, 0, 10, 10] += 1e-3  # 100 % of this faint channel
    restored[0, 8, 0, 10, 10] += 0.01  # 2 %
    img_xds["SKY_RESTORED"] = (DIMS, restored)
    beam = np.broadcast_to([width * CELL, width * CELL, 0], (1, n_channel, 1, 3)).copy()
    beam[0, 9] = np.nan
    img_xds["BEAM_FIT_PARAMS_SKY_RESTORED"] = ((*DIMS[:3], "beam_params_label"), beam)
    comparison = _comparison(img_xds, path, noise)
    assert (comparison.brightest, comparison.worst) == (6, 8)
    assert comparison.statistics["channel"].values.tolist() == [2, 3, 4, 5, 6, 7, 8]
    # The faint channel does not count for the largest error.
    largest = known_sky_rows(comparison)[0][1]
    assert largest.replace("\N{NO-BREAK SPACE}", " ") == "I 2 % (6 of 12 channels)"
    document = RecordedReport()
    add_known_sky_comparison(document, comparison)
    figures = _figures(document)
    assert list(figures) == [
        "true_sky_comparison",
        "true_sky_comparison_scales",
        "true_sky_comparison_worst_channel",
        "true_sky_comparison_channels",
    ]
    subtitle = figure_texts(figures["true_sky_comparison_worst_channel"])[1]
    assert (
        "Channel 8 (of 0 to 11), 230.008 GHz, the channel with the largest" in subtitle
    )
    drawn = figures["true_sky_comparison_channels"].axes[0].lines[0].get_ydata()
    drawn = np.ma.masked_invalid(drawn).compressed()
    np.testing.assert_allclose(drawn[[0, 6]], [100.0, 2.0], rtol=1e-6)
    of_channels = _tables(document)[-1]
    assert _column(of_channels, "largest |F|")[0] == pytest.approx([2.0], rel=1e-6)
    assert of_channels["in channel"].tolist() == [8]
    notes = [note for (note,) in document.arguments("note")]
    assert any(
        note.startswith("Not compared: channel 0 to 1, 10 to 11.") for note in notes
    )
    assert any("channel 9. There is no restoring beam" in note for note in notes)
    assert any(
        "true sky of channel 2 is fainter than 10 times" in note for note in notes
    )


def test_words():
    assert ranges_text([0, 1, 2, 7, 9, 10]) == "0 to 2, 7, 9 to 10"
    assert channel_text(0, [3e9]) == "3 GHz"
    assert channel_text(1, [3e9, 3.05e9]) == "channel 1 (of 0 to 1), 3.05 GHz"
