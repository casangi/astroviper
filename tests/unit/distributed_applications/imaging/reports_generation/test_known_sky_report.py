"""Unit tests for astroviper.distributed_applications.imaging.reports_generation.known_sky_report.

The images are made here from sources and errors that are known, and the numbers of the
report are compared with sums over these sources."""

import numpy as np
import pytest
import xarray as xr

from astroviper.distributed_applications.imaging.reports_generation.known_sky_report import (
    KnownSkyComparison,
    _or_zero,
    add_known_sky_comparison,
    invented_flux_problem,
    known_sky_rows,
    known_sky_sentence,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    Sources,
    channel_text,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    add_simulated_point_sources,
)
from astroviper.utils.io.image_store import write_zarr_image_store
from tests.utils.figures import figure_texts
from tests.utils.imaging_runs import in_jansky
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
    """The values of the column whose name starts so, and its unit. Those in mJy or µJy are
    given in Jy."""
    (name,) = (name for name in table.columns if name.startswith(start))
    unit = name[name.rindex("(") + 1 : -1]
    if "Jy" in unit:
        unit = unit[unit.index("Jy") :]
    return table[name].values * in_jansky(name), unit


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
    (mark,) = (
        line
        for line in figures["true_sky_comparison_scales"].axes[0].lines[-1:]
        if len(set(line.get_xdata())) == 1
    )
    assert mark.get_xdata()[0] == pytest.approx(
        299792458.0 / 3.1e9 / 1000.0 / CELL, rel=1e-6
    )

    numbers, fluxes, sources, channels = _tables(document)
    names = ["I", "Q", "U", "V", "linear polarization"]
    assert list(numbers.index) == list(fluxes.index) == names
    # Channel 0 has no figures of its own, but its numbers: the error is that of channel 1.
    assert list(channels.index) == [(c, stokes) for c in (0, 1) for stokes in "IQUV"]
    of_channels = np.abs([ERROR * 0, ERROR]) / SPECTRUM.max()
    errors_of_channels, unit = _column(channels, "largest error (")
    assert unit == "%"
    np.testing.assert_allclose(errors_of_channels, 100 * of_channels.ravel(), atol=1e-9)
    peak = 1.2
    largest, unit = _column(numbers, "largest error (")
    assert unit == "%"
    # The error lies on the wings of no source: 40 % of a beam are 1e-12 there.
    errors = np.array([*np.abs(ERROR), np.hypot(0.003, 0.004)])
    expected = errors / peak * 100
    np.testing.assert_allclose(largest, expected, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(
        numbers["largest error / noise"], errors / NOISE, rtol=1e-6, atol=1e-7
    )
    shape = _gaussian(SIZE, ERROR_AT, 3.0)
    compared = comparison.compare(1)["COMPARED"].values
    assert compared.sum() == min(size, SIZE) ** 2
    rms, _ = _column(numbers, "rms of F")
    np.testing.assert_allclose(
        rms, expected * np.sqrt((shape[compared] ** 2).mean()), rtol=1e-6, atol=1e-9
    )
    noise, _ = _column(numbers, "noise / peak")
    np.testing.assert_allclose(noise, 100 * NOISE / peak * np.sqrt([1, 1, 1, 1, 2]))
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
        assert part in notes.replace("\N{NO-BREAK SPACE}", " ")
    else:
        assert notes == ""


def test_the_first_sentences_on_the_true_sky(tmp_path):
    """The largest errors, and the flux of a model that has a source where the true sky is
    empty."""
    path = tmp_path / "sky.img.zarr"
    fluxes = [(at, np.outer(SPECTRUM, flux)) for at, flux in SOURCES]
    _write_known_sky(path, SIZE, FREQUENCY, fluxes)
    xds = _small_image()

    def words(text):
        return text.replace("\N{NO-BREAK SPACE}", " ")

    comparison = _comparison(xds, path, NOISE)
    assert words(known_sky_sentence(comparison)) == (
        "Against the true sky: largest error of Stokes I 1 % of the peak = 120 × the "
        "noise; Stokes Q 0.25 % of the peak = 30 × the noise; Stokes U 0.33 % of the peak "
        "= 40 × the noise; no error above 5 × the noise in Stokes V."
    )
    assert invented_flux_problem(comparison) == ""
    east, north = ERROR_AT
    xds["SKY_MODEL"][0, 1, 1, SIZE // 2 - east, SIZE // 2 + north] = -0.03
    problem = words(invented_flux_problem(_comparison(xds, path, NOISE)))
    assert problem == (
        "The model has flux where the true sky is empty: 30 mJy of Stokes Q, the most at "
        "30 arcsec west and 5 arcsec north of the centre in channel 1 (of 0 to 1), 3.1 GHz."
    )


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
    """130 beams with a bright point source, a cloud and faint sources: the errors in the
    picture of the cloud are parts of its own peak, and the place of the largest error has
    a picture if it is more than noise."""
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
    # What was found in the image: another source, and the second one of the true sky.
    found = np.array([[10, 10], [size // 2 + 60, size // 2 - 100]])
    found = Sources(
        0,
        found,
        np.zeros((size, size), dtype=int),
        "SKY_RESTORED",
        np.zeros(len(found), dtype=bool),
    )
    document = RecordedReport()
    comparison = _comparison(img_xds, path, noise)
    add_known_sky_comparison(document, comparison, sources=found)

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
    assert "the brightest source (A)" in explanation
    assert "the brightest extended source (B)" in explanation
    explanation = figure_texts(figures["true_sky_comparison_extended_source"])[2]
    assert "with the beam in this source, " in explanation
    middle = "The middle is 140 arcsec west and 120 arcsec north of the centre"
    assert middle in explanation

    of_image, _, of_source, of_cloud, *_, of_sources = _tables(document)
    peaks = [_column(table, "peak of the true sky") for table in (of_image, of_cloud)]
    assert [unit for _, unit in peaks] == ["Jy per beam"] * 2
    values = [column[0] for column, _ in peaks]
    np.testing.assert_allclose(values, [5.0, peak], rtol=2e-3)
    if not has_error:
        # One per cent of the peak of the cloud; of the point source 0.002 per cent.
        largest, unit = _column(of_cloud, "largest error (")
        assert unit == "%" and largest[0] == pytest.approx(1.0, rel=2e-3)
        assert _column(of_image, "largest error (")[0][0] * 1e-6 == pytest.approx(
            0.01 * peak / 5.0, rel=2e-3
        )
    # A compact source has its flux at its place, not the numbers of a region.
    for start in ("true flux", "measured flux"):
        flux, unit = _column(of_source, start)
        assert unit == "Jy"
        np.testing.assert_allclose(flux, [5.0, 0.0, 0.0], rtol=1e-6, atol=1e-6)
    # A source that was found in the image keeps its number, the others go on.
    assert of_sources.index.tolist() == [2, 3, 4]
    np.testing.assert_allclose(
        _column(of_sources, "true flux")[0], [0.05, 5.0, 0.02], rtol=1e-6
    )


def test_place_and_flux_of_the_brightest_source(tmp_path):
    """The source of the image is 0.3 pixels to the west and 0.2 to the north of the true
    one, and the brightness there is ``2 ** -(4 * 0.13 / 16)`` of its flux."""
    size, width, noise = 360, 4.0, 1e-3
    path = tmp_path / "sky.img.zarr"
    # A second one far away: the picture of both is much wider than one source.
    sources = [((50, -40), np.array([1.0])), ((-150, 150), np.array([0.5]))]
    _write_known_sky(path, size, 1.4e9, sources, "I")
    img_xds = _empty(size, 1.4e9, "I")
    restored = _gaussian(size, (49.7, -39.8), width)
    restored += 0.5 * _gaussian(size, (-150, 150), width)
    img_xds["SKY_RESTORED"] = (DIMS, restored[None, None, None])
    beam = np.array([width * CELL, width * CELL, 0.0])[None, None, None]
    img_xds["BEAM_FIT_PARAMS_SKY_RESTORED"] = ((*DIMS[:3], "beam_params_label"), beam)
    document = RecordedReport()
    add_known_sky_comparison(document, _comparison(img_xds, path, noise))
    (of_source, caption), *_ = (
        (args[0], options["caption"])
        for name, args, options in document.calls
        if name == "table"
        and options["caption"].startswith("The flux of the brightest")
    )
    measured = 2.0 ** (-4.0 * 0.13 / width**2)
    assert _column(of_source, "measured flux")[0] == pytest.approx([measured])
    assert of_source["difference / noise"].item() == pytest.approx(
        (measured - 1.0) / noise
    )
    # The error of a place: the beam in standard deviations, times the noise per flux.
    reach = 1e3 * width / np.sqrt(8.0 * np.log(2.0)) * noise
    assert (
        "Its maximum in the restored image is 0.3 arcsec west and 0.2 arcsec north of the "
        "true one, 9 % of the beam. The noise moves it by about "
        f"{reach:.2g} milliarcsec along each axis."
    ) in caption.replace("\N{NO-BREAK SPACE}", " ")
    figure = _figures(document)["true_sky_comparison_brightest_source"]
    plates = [text.get_text() for ax in figure.axes for text in ax.texts]
    assert any("at the source \N{MINUS SIGN}2.2" in text for text in plates)


def test_true_sources_between_the_pixels(tmp_path):
    """An exact image has no error if the true sky lists the places of its sources, and the
    tables have these places and the whole fluxes. The pixels of the true sky alone, as an
    image without the list has them, are up to 0.7 pixels beside the sources."""
    offsets = np.array([[0.5, 0.5], [20.3, -12.4], [-14.2, 22.0], [-30.0, -25.5]])
    flux = np.array([1.0, 0.7, 0.5, 0.4])
    stokes = np.array([1.0, 0.1, -0.05, 0.02])
    img_xds, known = _small_image(), _empty(SIZE, FREQUENCY)
    in_channels = np.multiply.outer(np.outer(SPECTRUM, stokes), flux)
    image, sky = np.zeros((2, 1, 2, 4, SIZE, SIZE))
    for offset, of_source in zip(offsets, np.moveaxis(in_channels, -1, 0), strict=True):
        shape = _primary_beam(offset) * _gaussian(SIZE, offset, WIDTH)
        image[0] += np.multiply.outer(of_source, shape)
        pixel = SIZE // 2 + offset * [-1, 1]
        # The first one of two pixels at the same distance.
        l_pixel, m_pixel = np.ceil(pixel - 0.5).astype(int)
        sky[0, :, :, l_pixel, m_pixel] = of_source
    img_xds["SKY_RESTORED"] = (DIMS, image)
    known["SKY"] = (DIMS, sky)
    pixels_only = write_zarr_image_store(known, str(tmp_path / "pixels.img.zarr"))
    known.attrs["data_groups"] = {"base": {"sky": "SKY"}}
    places = inverse_sin_project(CENTER, offsets * CELL)
    add_simulated_point_sources(known, in_channels, places)
    path = write_zarr_image_store(known, str(tmp_path / "sky.img.zarr"))

    comparison = _comparison(img_xds, path, NOISE)
    assert comparison.statistics["LARGEST_ERROR"].max() < 1e-9
    assert comparison.notes == []
    document = RecordedReport()
    add_known_sky_comparison(document, comparison)
    assert "point sources has the beam at its exact place" in str(document.calls)
    (of_sources,) = (table for table in _tables(document) if len(table) == len(flux))
    apparent = SPECTRUM[1] * flux * _primary_beam(offsets.T)
    for name in ("true flux", "measured flux"):
        np.testing.assert_allclose(_column(of_sources, name)[0], apparent, rtol=2e-5)
    for name, expected in zip(("to the east", "to the north"), offsets.T, strict=True):
        np.testing.assert_allclose(_column(of_sources, name)[0], expected, atol=1e-6)

    comparison = _comparison(img_xds, pixels_only, NOISE)
    errors = comparison.statistics["LARGEST_ERROR"].sel(polarization="I")
    assert errors.min() > 0.1 and not comparison.lists_point_sources


def test_faint_extended_source_beside_a_bright_one(tmp_path):
    """The image has 1.001 times the bright source and 0.8 times the faint one, which is
    4 beams away: the first is the largest error of the image, the second that of the
    faint source, whose view leaves out the pixels about the bright one."""
    size, cloud, wide, peak = 128, (30, -10), 24.0, 5e-3
    known = _empty(size, 3e9, "I")
    sky = peak * (wide**2 + WIDTH**2) / (wide**2 * AREA) * _gaussian(size, cloud, wide)
    sky[size // 2 - 10, size // 2 + 4] += 10.0
    known["SKY"] = (DIMS, sky[None, None, None])
    path = write_zarr_image_store(known, str(tmp_path / "sky.img.zarr"))
    img_xds = _empty(size, 3e9, "I")
    # The peak of the convolved cloud is 0.2 % less than ``peak``: it is cut into pixels.
    restored = 10.01 * _gaussian(size, (10, 4), WIDTH)
    restored += 0.8 * peak * _gaussian(size, cloud, np.hypot(wide, WIDTH))
    img_xds["SKY_RESTORED"] = (DIMS, restored[None, None, None])
    beam = np.array([WIDTH * CELL, WIDTH * CELL, 0.0])[None, None, None]
    img_xds["BEAM_FIT_PARAMS_SKY_RESTORED"] = ((*DIMS[:3], "beam_params_label"), beam)
    document = RecordedReport()
    add_known_sky_comparison(document, _comparison(img_xds, path, NOISE))
    figures = _figures(document)
    assert "true_sky_comparison_extended_source" in figures
    explanation = figure_texts(figures["true_sky_comparison_extended_source"])[2]
    assert "a brighter source lies there" in explanation
    of_image, _, of_cloud, of_its_flux, *_ = _tables(document)
    # 20 % of the cloud are missing below the bright source, too.
    there = 0.2 * peak * 2.0 ** (-4.0 * (20**2 + 14**2) / (wide**2 + WIDTH**2))
    assert _column(of_image, "largest error (")[0] == pytest.approx(
        [100 * (0.01 - there) / 10.0], rel=1e-3
    )
    assert _column(of_cloud, "largest error (")[0] == pytest.approx([20.0], rel=0.01)
    assert _column(of_its_flux, "difference / true flux")[0] == pytest.approx(
        [-20.0], rel=0.01
    )


def test_true_sky_fainter_than_the_noise(tmp_path):
    """There is no error as a part of its peak, but the difference in Jy/beam."""
    path = tmp_path / "sky.img.zarr"
    img_xds, noise = _point_source(path, [2e-3], [5.0], noise=1e-3)
    img_xds["SKY_RESTORED"][0, 0, 0, 40, 40] += 4e-3
    comparison = _comparison(img_xds, path, noise)
    text = dict(known_sky_rows(comparison))["Largest error"]
    assert text.replace("\N{NO-BREAK SPACE}", " ") == (
        "The true sky is fainter than 10 × the noise; no error above 5 × the noise"
    )
    document = RecordedReport()
    add_known_sky_comparison(document, comparison)
    axes = _figures(document)["true_sky_comparison"].axes
    titles = [ax.get_title() for ax in axes]
    assert "Difference" in titles and not any("peak" in title for title in titles)
    of_image, of_fluxes, *_ = _tables(document)
    assert of_image["largest error / noise"].tolist() == pytest.approx([4.0])
    assert not any("%" in name for name in of_image)
    # A flux of 2 times its noise in the beam, and less in a larger region.
    assert not any("%" in name for name in of_fluxes)


def test_planes_that_the_true_sky_does_not_have(tmp_path):
    """They are not compared, and are no error of 100 %."""
    path = tmp_path / "sky.img.zarr"
    fluxes = [(at, np.outer(SPECTRUM, flux[:1])) for at, flux in SOURCES]
    _write_known_sky(path, SIZE, FREQUENCY, fluxes, "I")
    of_weights = xr.DataArray(
        np.full((1, 2, 4), 0.5 * NOISE),
        dims=DIMS[:3],
        coords={"polarization": list("IQUV")},
    )
    comparison = _comparison(_small_image(), path, NOISE, noise_of_weights=of_weights)
    np.testing.assert_allclose(comparison.times_noise_of_weights, [[2.0], [2.0]])
    document = RecordedReport()
    add_known_sky_comparison(document, comparison)
    assert all(table.index.tolist() == ["I"] for table in _tables(document)[:2])
    text = " ".join(text for (text,) in document.arguments("text"))
    sentence = (
        "This sky has no Stokes Q, U and V: the planes of the image are not compared."
    )
    assert sentence in text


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
    assert known_sky_rows(comparison)[0][1].replace("\N{NO-BREAK SPACE}", " ") == (
        "Stokes I 2 % of the peak = 25 × the noise, 22 arcsec east and 22 arcsec south of "
        "the centre in channel 8 (of 0 to 11), 230.008 GHz (of the 6 of 12 channels whose "
        "true sky is brighter than 10 × the noise)"
    )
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
    np.testing.assert_allclose(drawn[[0, 6]], [2.5, 25.0], rtol=1e-6)
    of_channels = _tables(document)[-1]
    assert _column(of_channels, "largest error (")[0] == pytest.approx([2.0], rel=1e-6)
    assert of_channels["in channel"].tolist() == [8]
    notes = " ".join(note for (note,) in document.arguments("note"))
    assert (
        "Not compared: channels 0 to 1 (230 to 230.001 GHz), 10 to 11 (230.01 to "
        "230.011 GHz). The true sky is 0"
    ) in notes
    assert "channel 9 (230.009 GHz). There is no restoring beam" in notes
    assert "true sky of channel 2 (230.002 GHz) is fainter than 10 times" in notes


# --------------------------------------------------------------------------------------
# Channels and pixels that must not be compared
# --------------------------------------------------------------------------------------


def _point_source(path, flux, widths, stokes="I", noise=1e-3):
    """A perfect image of a point source with the flux ``[n_channel]`` in Jy at a
    restoring beam of ``widths`` pixels in each channel, the known sky at ``path``, and the
    noise of the channels, which is 0 where the width is: no data."""
    size, n_channel = 64, len(flux)
    frequency = 3e9 + 1e7 * np.arange(n_channel)
    flux, widths = np.asarray(flux), np.asarray(widths, dtype=float)
    _write_known_sky(path, size, frequency, [((5, 3), flux[:, None])], stokes)
    img_xds = _empty(size, frequency, stokes)
    shape = [
        _gaussian(size, (5, 3), width) if width else np.zeros((size, size))
        for width in widths
    ]
    img_xds["SKY_RESTORED"] = (DIMS, (flux[:, None, None] * shape)[None, :, None])
    beams = np.where(widths > 0, widths, widths.max())[:, None] * [CELL, CELL, 0.0]
    img_xds["BEAM_FIT_PARAMS_SKY_RESTORED"] = (
        (*DIMS[:3], "beam_params_label"),
        beams[None, :, None],
    )
    return img_xds, noise * (widths > 0)[None, :, None]


@pytest.mark.parametrize(
    "empty, note",
    [
        ([2], "channel 2 (3.02 GHz). It has no data."),
        ([1, 2], "channels 1 to 2 (3.01 to 3.02 GHz). They have no data."),
    ],
)
def test_channels_without_data_have_no_error(tmp_path, empty, note):
    """Their image is 0, which is no error of 100 %. The comparison names them, its curves
    have a gap there, and its numbers are those of another channel, also with a restoring
    beam that was given to the run."""
    path = tmp_path / "sky.img.zarr"
    widths = np.where(np.isin(np.arange(5), empty), 0.0, 5.0)
    img_xds, noise = _point_source(path, np.linspace(1.0, 1.1, 5), widths)
    img_xds["SKY_RESTORED"][0, 3, 0, 40, 40] += 0.01
    comparison = _comparison(img_xds, path, noise)
    assert (comparison.brightest, comparison.worst) == (4, 3)
    compared = [channel for channel in range(5) if channel not in empty]
    assert comparison.statistics["channel"].values.tolist() == compared
    document = RecordedReport()
    add_known_sky_comparison(document, comparison)
    assert (f"Not compared: {note}",) in document.arguments("note")
    if len(compared) < 4:  # a table instead of a curve
        table = next(
            table for table in _tables(document) if "channel" in table.index.names
        )
        assert table.index.get_level_values("channel").tolist() == compared
        return
    (line, *_) = _figures(document)["true_sky_comparison_channels"].axes[0].lines
    is_drawn = np.isfinite(np.ma.filled(np.ma.masked_invalid(line.get_ydata()), np.nan))
    assert np.flatnonzero(is_drawn).tolist() == compared


@pytest.mark.parametrize(
    "of_the_sky, note",
    [
        (
            [3.0],
            "The true sky has one plane, at 3 GHz: all channels are compared with it, "
            "up to 20 MHz away.",
        ),
        (
            [3.0, 3.018],
            "The true sky has 2 planes: each channel is compared with the one "
            "that is nearest in frequency, at most 8 MHz away.",
        ),
        ([3.0, 3.01, 3.02], None),
    ],
)
def test_planes_of_the_true_sky_at_other_frequencies(tmp_path, of_the_sky, note):
    path = tmp_path / "sky.img.zarr"
    img_xds, noise = _point_source(path, [1.0, 1.0, 1.0], [5.0, 5.0, 5.0])
    source = [((5, 3), np.ones((len(of_the_sky), 1)))]
    _write_known_sky(path, 64, 1e9 * np.array(of_the_sky), source, "I")
    notes = _comparison(img_xds, path, noise).notes
    found = [text for text in notes if text.startswith("The true sky has")]
    assert found == ([] if note is None else [note])


def test_the_flux_of_a_channel_does_not_depend_on_its_beam(tmp_path):
    """The sum of the pixels in Jy/beam is the largest at the lowest frequency, whose beam
    has the most pixels; the flux is the largest at the highest one."""
    path = tmp_path / "sky.img.zarr"
    flux = np.array([1.0, 1.25, 1.5])
    widths = np.sqrt(np.array([54.4, 34.8, 24.2]) * 4 * np.log(2) / np.pi)
    img_xds, noise = _point_source(path, flux, widths)
    comparison = _comparison(img_xds, path, noise)
    np.testing.assert_allclose(comparison.statistics["FLUX"], flux, rtol=1e-6)
    sums = img_xds["SKY_RESTORED"].sum(("l", "m")).values.ravel()
    assert sums.argmax() == 0 and comparison.brightest == 2


def test_a_cube_with_many_channels(tmp_path):
    """64 of 150 channels are compared: evenly spread over those with data, with the
    brightest one. The texts and the figure of the channels tell it."""
    path, n_channel, line = tmp_path / "sky.img.zarr", 150, 77
    flux, widths = np.full(n_channel, 0.5), np.full(n_channel, 5.0)
    flux[line], flux[110:] = 2.0, 2e-3  # the last ones are twice the noise
    widths[[0, 60]] = 0.0
    img_xds, noise = _point_source(path, flux, widths)
    img_xds["SKY_RESTORED"][0, :, 0, 40, 40] += 2e-4 * np.arange(n_channel)
    comparison = _comparison(img_xds, path, noise)
    with_data = np.delete(np.arange(n_channel), [0, 60])
    channels = comparison.statistics["channel"].values
    places = np.searchsorted(with_data, channels)
    np.testing.assert_array_equal(with_data[places], channels)
    assert (len(places), places[0], places[-1]) == (64, 0, len(with_data) - 1)
    # Each step is 147 / 63 channels but for the rounding; the brightest one is moved by 1.
    assert (
        set(np.diff(places)) <= {1, 2, 3, 4}
        and np.abs(np.diff(places) - 2.3).mean() < 0.6
    )
    assert comparison.brightest == line
    faint = channels >= 110
    assert comparison.worst == channels[~faint][-1]
    document = RecordedReport()
    add_known_sky_comparison(document, comparison)
    text = " ".join(text for (text,) in document.arguments("text"))
    assert (
        "64 of 150 channels are compared, evenly spread over the band, among them the one "
        "with the most flux."
    ) in text
    n_faint = np.count_nonzero(faint)
    assert (
        f"(of the {64 - n_faint} of 64 compared channels whose true sky is brighter than"
    ) in text.replace("\N{NO-BREAK SPACE}", " ")
    notes = " ".join(note for (note,) in document.arguments("note"))
    assert f"The true sky of {n_faint} of the 64 compared channels is fainter" in notes
    figure = _figures(document)["true_sky_comparison_channels"]
    assert "The 64 of 150 channels that are compared." in figure_texts(figure)[2]
    assert len(figure.axes[0].lines[0].get_xdata()) == 64
    assert _tables(document)[-1]["in channel"].tolist() == [comparison.worst]


@pytest.mark.parametrize("n_kept", [4, 100])
def test_each_chunk_of_the_images_is_read_once(tmp_path, monkeypatch, n_kept):
    """The channels of a chunk of the file are compared one after the other. If no more
    planes are kept than those of one chunk of each image, the chunk with the brightest
    channel is read again for the flux that is not compared."""
    from dask.array import map_blocks

    from astroviper.distributed_applications.imaging.reports_generation import (
        known_sky_report,
        run_images,
    )

    path, reads = tmp_path / "sky.img.zarr", {}

    def in_chunks(name, image):
        """The image in chunks of 4 channels that count how often they are read."""
        values = image.values

        def read(block_info=None):
            place = block_info[None]["array-location"]
            key = name, place[1][0]
            reads[key] = reads.get(key, 0) + 1
            return values[tuple(slice(*ends) for ends in place)]

        chunks = [(4, 4, 4) if size == 12 else (size,) for size in values.shape]
        lazily = map_blocks(
            read, chunks=chunks, dtype=values.dtype, meta=np.empty((0,) * 5)
        )
        return image.copy(data=lazily)

    img_xds, noise = _point_source(path, np.linspace(2.0, 1.0, 12), np.full(12, 5.0))
    img_xds["SKY_MODEL"] = 0.01 * img_xds["SKY_RESTORED"]
    img_xds["PRIMARY_BEAM"] = xr.ones_like(img_xds["SKY_RESTORED"])
    names = ("SKY_RESTORED", "SKY_MODEL", "PRIMARY_BEAM")
    for name in names:
        img_xds[name] = in_chunks(name, img_xds[name])
    open_known_sky = known_sky_report.open_known_sky

    def opened(*arguments):
        known, frames = open_known_sky(*arguments)
        return known.assign(SKY=in_chunks("known", known["SKY"].load())), frames

    monkeypatch.setattr(known_sky_report, "open_known_sky", opened)
    one_channel = img_xds["SKY_MODEL"].nbytes // 12
    monkeypatch.setattr(run_images, "_KEPT_BYTES", 4 * n_kept * one_channel)
    comparison = _comparison(img_xds, path, noise)
    assert comparison.statistics.sizes["frequency"] == 12 and comparison.brightest == 0
    expected = {(name, k): 1 for name in (*names, "known") for k in (0, 4, 8)}
    if n_kept == 4:
        expected |= {("known", 0): 2, ("PRIMARY_BEAM", 0): 2}
    assert reads == expected


def test_a_plane_that_can_be_negative(tmp_path):
    """Channel 0 has the most Stokes V; its source is found, and its sign stays."""
    path = tmp_path / "sky.img.zarr"
    img_xds, noise = _point_source(path, [-0.1, -0.05, 0.02], [5.0] * 3, "V", 1e-4)
    comparison = _comparison(img_xds, path, noise)
    assert comparison.brightest == 0
    np.testing.assert_allclose(comparison.statistics["FLUX"], [-0.1, -0.05, 0.02])
    document = RecordedReport()
    add_known_sky_comparison(document, comparison)
    found = _tables(document)[2]
    assert _column(found, "true flux")[0].tolist() == pytest.approx([-0.1])
    assert _column(found, "measured flux")[0].tolist() == pytest.approx([-0.1])


def test_true_sky_that_is_not_known_everywhere(tmp_path):
    """A pixel that is not finite holds a flux that nobody knows: with the beam it would be
    an error of its whole neighbourhood, which is therefore not compared."""
    path, width = tmp_path / "sky.img.zarr", 5.2
    img_xds, noise = _point_source(path, [1.0], [width])
    img_xds["SKY_RESTORED"] += 0.2 * _gaussian(64, (-20, 0), width)
    sky = np.zeros((1, 1, 1, 64, 64))
    sky[0, 0, 0, 32 - 5, 32 + 3] = np.nan
    sky[0, 0, 0, 32 + 20, 32] = 0.2
    known = _empty(64, 3e9, "I")
    known["SKY"] = (DIMS, sky)
    write_zarr_image_store(known, str(path), overwrite=True)
    comparison = _comparison(img_xds, path, noise)
    planes = comparison.compare(0)
    east = -(np.arange(64) - 32)[:, None] - 5
    distance = np.hypot(east, np.arange(64)[None, :] - 32 - 3)
    np.testing.assert_array_equal(planes["COMPARED"].values, distance > width)
    # What is left of the source, whose flux is not known, beyond one beam.
    largest = float(comparison.statistics["LARGEST_ERROR"][0, 0])
    outside = _gaussian(64, (5, 3), width)[distance > width].max() / 0.2
    assert largest == pytest.approx(outside, rel=1e-3)
    assert comparison.notes[-1] == (
        "1 pixel of the true sky is not finite. This pixel and all that are at most one "
        "restoring beam away are not compared."
    )
    # Too little is left.
    known["SKY"][0, 0, 0, :33] = np.nan
    write_zarr_image_store(known, str(path), overwrite=True)
    comparison = _comparison(img_xds, path, noise)
    assert comparison.statistics is None
    assert comparison.notes[-1] == (
        "Not compared: channel 0 (3 GHz). More than half of the pixels of the true sky "
        "are not finite."
    )


def test_true_values_far_below_the_noise():
    """The table has 0 for them: they are the far edge of a source."""
    noise = np.array([1e-3, 2e-3, np.nan])
    true = np.array([1.9e-5, -2.1e-5, 1.0])
    assert _or_zero(true, noise).tolist() == [0.0, -2.1e-5, 1.0]
    assert _or_zero(true, np.full(3, np.nan)) is true


def test_words():
    assert channel_text(0, [3e9]) == "3 GHz"
    assert channel_text(1, [3e9, 3.05e9]) == "channel 1 (of 0 to 1), 3.05 GHz"
