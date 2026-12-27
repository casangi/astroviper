"""Unit tests for astroviper.distributed_applications.reports.report_plots.

Each figure is drawn without a display, and each of its texts must be readable: none is
cut and none overlaps another one (:func:`tests.utils.figures.text_problems`).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import xarray as xr
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from astroviper.distributed_applications.reports.figure_style import (
    FIGURE_DPI,
    FIGURE_WIDTH,
    CalculatedPlane,
    sky_frame,
)
from astroviper.distributed_applications.reports.report_plots import (
    _asinh_ticks,
    _spectral_windows,
    end_of_scale,
    ordinal,
    plane_maximum_detections,
    plot_antenna_positions,
    plot_continuum_selection,
    plot_continuum_subtraction,
    plot_cycle_convergence,
    plot_deconvolution_summary,
    plot_error_of_angular_scales,
    plot_errors_of_runs,
    plot_fit_of_the_model,
    plot_image_rows,
    plot_image_statistics,
    plot_known_sky_comparison,
    plot_known_sky_errors,
    plot_mask,
    plot_noise_of_a_mosaic,
    plot_phase_centers,
    plot_plane_deconvolution_summary,
    plot_point_spread_function,
    plot_residual_histograms,
    plot_restoring_beam_axes,
    plot_signed_images,
    plot_sky_images,
    plot_source_fluxes,
    plot_source_spectral_indices,
    plot_sources,
    plot_spectra,
    plot_spectra_of_sources,
    plot_stokes_images,
    plot_uv_coverage,
    plot_visibility_comparison,
    point_spread_function_cross_sections,
    small_plane,
)
from astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit import (
    point_spread_function_gaussian_fit,
)
from tests.utils.figures import figure_texts, text_problems

ARCSEC = np.pi / (180 * 3600)
CELL = np.array([-0.1, 0.15]) * ARCSEC  # different pixel sizes along l and m


def _check(figure, n_axes):
    """A figure of a report has the width of a page, does not belong to pyplot, and each of
    its texts can be read."""
    assert isinstance(figure, Figure)
    assert figure.canvas.manager is None
    assert figure.get_size_inches()[0] == FIGURE_WIDTH
    assert len([ax for ax in figure.axes if ax.get_visible()]) == n_axes
    assert text_problems(figure) == []


def _panels(figure):
    """``{title: axes}`` of the visible panels of a figure."""
    return {
        ax.get_title().replace("\n", " "): ax
        for ax in figure.axes
        if ax.get_visible() and ax.get_title()
    }


def _plane_panels(figure, stokes):
    """``{row: {Stokes plane: axes}}`` of the panels with a column for each plane."""
    panels = [ax for ax in figure.axes if ax.get_label() != "<colorbar>"]
    # A row without a unit has no titles: those of the first row tell the planes.
    first = [ax.get_title().startswith("Stokes") for ax in panels].index(True)
    panels = panels[first:]
    rows = [panels[i : i + len(stokes)] for i in range(0, len(panels), len(stokes))]
    return {
        row[0].get_ylabel().replace("\n", " "): dict(zip(stokes, row, strict=True))
        for row in rows
    }


def _axis(n, cell):
    """The coordinates of ``n`` pixels with the direction of the image at pixel n // 2."""
    return (np.arange(n) - n // 2) * cell


def _gaussian_plane(beam, shape=(129, 129), cell=CELL):
    """A Gaussian of ``beam`` (position angle from north through east) in an image whose
    pixels go to the west along l and to the north along m."""
    major, minor, pa = beam
    l_grid, m_grid = np.meshgrid(
        _axis(shape[0], cell[0]), _axis(shape[1], cell[1]), indexing="ij"
    )
    along_major = l_grid * np.sin(pa) + m_grid * np.cos(pa)
    along_minor = l_grid * np.cos(pa) - m_grid * np.sin(pa)
    return np.exp(
        -4.0 * np.log(2.0) * ((along_major / major) ** 2 + (along_minor / minor) ** 2)
    )


def _planes(values, stokes, cell=ARCSEC):
    """An image ``(polarization, l, m)`` of square pixels."""
    _, n_l, n_m = np.shape(values)
    return xr.DataArray(
        values,
        dims=("polarization", "l", "m"),
        coords={
            "polarization": list(stokes),
            "l": _axis(n_l, -cell),
            "m": _axis(n_m, cell),
        },
    )


def test_cross_sections_of_a_gaussian_are_the_gaussian():
    beam = (4.0 * ARCSEC, 2.0 * ARCSEC, np.radians(30.0))
    cuts = point_spread_function_cross_sections(
        _gaussian_plane(beam, shape=(257, 257)), beam, CELL
    )
    assert set(cuts) == {"major", "minor", "diagonal"}
    for cut in cuts.values():
        valid = np.isfinite(cut["psf"])
        assert valid.mean() > 0.95
        np.testing.assert_allclose(cut["psf"][valid], cut["gaussian"][valid], atol=1e-5)
        assert cut["offset"][0] == pytest.approx(-cut["offset"][-1])
    assert cuts["major"]["fwhm"] == pytest.approx(beam[0])
    assert cuts["minor"]["fwhm"] == pytest.approx(beam[1])
    assert cuts["diagonal"]["fwhm"] == pytest.approx(
        1.0 / np.sqrt(0.5 / beam[0] ** 2 + 0.5 / beam[1] ** 2)
    )


def test_cross_sections_follow_the_fitted_beam():
    """The cuts of a PSF along its fitted beam match the fitted Gaussian: the
    cut directions and the fit share one position angle convention (a cut
    along a wrong direction of this 2:1 beam would miss by far more than the
    tolerance, which covers the fit)."""
    plane = _gaussian_plane((3.0 * ARCSEC, 1.5 * ARCSEC, np.radians(-50.0)))
    n_l, n_m = plane.shape
    img_xds = xr.Dataset(
        {
            "POINT_SPREAD_FUNCTION": (
                ("time", "frequency", "polarization", "l", "m"),
                plane[None, None, None],
            )
        },
        coords={
            "time": [0.0],
            "frequency": [1e11],
            "polarization": ["I"],
            "l": _axis(n_l, CELL[0]),
            "m": _axis(n_m, CELL[1]),
        },
        attrs={
            "data_groups": {"image": {"point_spread_function": "POINT_SPREAD_FUNCTION"}}
        },
    )
    point_spread_function_gaussian_fit(img_xds)
    beam = img_xds["BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"].values[0, 0, 0]
    cuts = point_spread_function_cross_sections(plane, beam, CELL)
    for cut in cuts.values():
        valid = np.isfinite(cut["psf"])
        np.testing.assert_allclose(cut["psf"][valid], cut["gaussian"][valid], atol=5e-3)


def test_cross_sections_are_smooth_between_the_pixels():
    """A function that is known at all places, with a beam only 2.5 pixels wide: straight
    lines between the pixels would be wrong by 0.09."""
    cell = np.array([-1.0, 1.0]) * ARCSEC
    n = np.arange(65) - 32
    # The transform of a taper that ends at a frequency of 0.4 per pixel.
    frequency = np.linspace(-0.4, 0.4, 81)
    weight = np.cos(np.pi * frequency / 0.8) ** 2
    weight /= weight.sum()

    def along(x):
        return np.cos(2 * np.pi * np.multiply.outer(x, frequency)) @ weight

    plane = np.outer(along(n), along(n))
    beam = (2.5 * ARCSEC, 2.5 * ARCSEC, 0.0)
    cuts = point_spread_function_cross_sections(plane, beam, cell)
    for name in ("major", "minor"):
        offset = cuts[name]["offset"] / ARCSEC
        np.testing.assert_allclose(cuts[name]["psf"], along(offset), atol=4e-3)
    # No value beside a pixel without a value.
    plane[32, 36] = np.nan
    values = point_spread_function_cross_sections(plane, beam, cell)["major"]["psf"]
    missing = ~np.isfinite(values)
    assert missing.any() and (np.abs(offset[missing]) - 4 < 1).all()


def test_cross_sections_stay_inside_the_image():
    beam = (30.0 * ARCSEC, 10.0 * ARCSEC, 0.0)  # three majors exceed the image
    cuts = point_spread_function_cross_sections(_gaussian_plane(beam), beam, CELL)
    half_width = 64 * abs(CELL[0])
    assert cuts["major"]["offset"].max() == pytest.approx(half_width)


@pytest.mark.parametrize("given_beam", [None, (2.5 * ARCSEC, 2.5 * ARCSEC, 0.0)])
def test_point_spread_function_figure(given_beam):
    beam = (2.0 * ARCSEC, 1.0 * ARCSEC, 0.3)
    plane = _gaussian_plane(beam)
    figure = plot_point_spread_function(
        plane,
        _axis(129, CELL[0]),
        _axis(129, CELL[1]),
        beam,
        subtitle="Stokes I",
        given_beam=given_beam,
    )
    _check(figure, 7)  # two images with their color bars and three cuts
    title, subtitle, explanation, *legend = figure_texts(figure)
    assert (title, subtitle) == ("Point spread function", "Stokes I")
    assert "2 × 1 arcsec, position angle 17" in explanation
    # The restoring beam is the fit, or that which the run was given.
    assert ("which is the restoring beam" in explanation) == (given_beam is None)
    assert ("2.5 arcsec, round" in explanation) == (given_beam is not None)
    expected = ["point spread function", "fitted Gaussian"]
    if given_beam is not None:
        expected.append("restoring beam that was given")
    assert legend == expected
    cuts = point_spread_function_cross_sections(plane, beam, CELL)
    panel = _panels(figure)["Along the minor axis fitted width 1 arcsec"]
    psf, gaussian, *given = panel.get_lines()[-len(expected) :]
    for line, name in ((psf, "psf"), (gaussian, "gaussian")):
        np.testing.assert_allclose(line.get_ydata(), cuts["minor"][name])
    for line in given:  # half of its peak at half of its width
        x, y = line.get_data()
        assert np.interp(1.25, x, y) == pytest.approx(0.5, abs=1e-3)


@pytest.mark.parametrize("shape", [(257, 41), (257, 9), (21, 257)])
def test_point_spread_function_of_a_long_image(shape):
    """The color bar is as long as the image, or below it, and all can be read."""
    beam = (4.0 * ARCSEC, 3.0 * ARCSEC, 0.3)
    plane = _gaussian_plane(beam, shape, (-ARCSEC, ARCSEC))
    axes = _axis(shape[0], -ARCSEC), _axis(shape[1], ARCSEC)
    figure = plot_point_spread_function(plane, *axes, beam, subtitle="Stokes I")
    _check(figure, 7)
    image = _panels(figure)["The centre and the sidelobes"].get_position()
    bars = (ax for ax in figure.axes if ax.get_label() == "<colorbar>")
    bar = next(bars).get_position()
    if shape[1] == 9:
        assert bar.width == pytest.approx(image.width, rel=0.05) and bar.y1 < image.y0
    else:
        assert bar.height == pytest.approx(image.height, rel=0.08)
        assert bar.y0 == pytest.approx(image.y0, abs=0.02)
    is_stretched = "Stretched: " in figure_texts(figure)[1]
    assert is_stretched == (shape != (257, 41))


@pytest.mark.parametrize("stretch", ["linear", "asinh"])
def test_stokes_images(stretch):
    values = 1e-3 * np.random.default_rng(1).normal(size=(2, 16, 12))
    values[0] = np.abs(values[0])
    figure = plot_stokes_images(
        _planes(values, "IQ"), "Restored image", stretch=stretch, beam=[3e-5, 2e-5, 0.4]
    )
    _check(figure, 4)  # two images and their color bars
    panels = _panels(figure)
    for stokes, plane in zip("IQ", values, strict=True):
        ax = panels[f"Stokes {stokes}"]
        np.testing.assert_allclose(ax.images[0].get_array(), 1e3 * plane.T)
        assert ax.get_xlim()[0] > ax.get_xlim()[1]  # east to the left
    assert panels["Stokes I"].get_xlabel() == "Offset to the east (arcsec)"
    assert panels["Stokes I"].get_ylabel() == "Offset to the north (arcsec)"
    bars = [ax for ax in figure.axes if ax not in panels.values()]
    assert [ax.get_ylabel() for ax in bars] == ["Brightness (mJy per beam)"] * 2
    # Q is signed: its scale is symmetric about 0
    low, high = panels["Stokes Q"].images[0].get_clim()
    assert low == -high == pytest.approx(-1e3 * np.abs(values[1]).max())
    assert panels["Stokes I"].images[0].get_clim()[0] == 0.0
    # (3e-5, 2e-5) rad
    assert "6.19 × 4.13 arcsec, position angle 23" in figure_texts(figure)[1]


@pytest.mark.parametrize("background, block", [(1e-3, 4), (0.0, 44)])
def test_stokes_images_keep_a_one_pixel_source_of_a_large_image(background, block):
    """An image with more pixels than the figure has dots is drawn in blocks, each with its
    value of largest magnitude: a source of one pixel stays at its value. The points of a
    model, with nothing around them, are a sixtieth of the image wide."""
    n = 2563
    values = np.full((1, n, n), background)
    values[0, 777, 401] = 1.0
    values[0, 10, 20] = -2.0
    values[0, :, :5] = np.nan
    figure = plot_stokes_images(_planes(values, "I"), "Large")
    _check(figure, 2)
    drawn = np.ma.masked_invalid(figure.axes[0].images[0].get_array())
    assert max(drawn.shape) < 1400  # dots of 7 inches at 200 per inch
    assert drawn.max() == 1.0 and drawn.min() == -2.0
    text = "Each dot of an image is the value farthest from zero, with its sign, of "
    if not background:
        text = "Single pixels with a value are drawn as dots of "
    assert f"{text}{block} × {block} pixels" in figure_texts(figure)[1]
    dots = figure.axes[0].get_window_extent().width / figure.dpi * FIGURE_DPI
    assert dots / drawn.shape[0] >= 1.0
    # A dot of the figure has 4 x 4 pixels.
    assert np.count_nonzero(drawn == 1.0) == (block // 4) ** 2


@pytest.mark.parametrize("shape", [(40, 40), (300, 24), (16, 200)])
def test_sky_images_with_everything(shape):
    """Contours, directions of the electric field, a note and a beam, in images that are
    square, much wider than high and much higher than wide."""
    rng = np.random.default_rng(3)
    l, m = _axis(shape[0], -60 * ARCSEC), _axis(shape[1], 60 * ARCSEC)
    plane = np.exp(-((l[:, None] / (l[0] / 2)) ** 2) - (m / (m[0] / 2)) ** 2)
    stokes_q, stokes_u = 0.1 * plane, 0.05 * plane
    panels = [
        {
            "plane": plane,
            "title": "Total intensity",
            "contours": [(plane, (0.1, 0.5), "-")],
            "electric_field": (stokes_q, stokes_u, 0.004),
            "stretch": "asinh",
        },
        {
            "plane": 1e-9 * rng.normal(size=shape),
            "title": "Difference",
            "quantity": "Difference",
            "signed": True,
            "limit": 2e-9,
            "note": "rms 1 nJy per beam",
        },
        {"plane": np.zeros(shape), "title": "Nothing"},
        {"plane": np.full(shape, np.nan), "title": "No value"},
    ]
    figure = plot_sky_images(
        panels,
        l,
        m,
        "Four images",
        "Stokes I, 3 GHz",
        "Lines: contours.",
        beam=[4 * 60 * ARCSEC, 3 * 60 * ARCSEC, 0.5],
    )
    # An image with nothing but 0 or without a value has no color bar.
    _check(figure, 6)
    drawn = _panels(figure)
    widths = [ax.get_position().width for ax in drawn.values()]
    np.testing.assert_allclose(widths, widths[0], rtol=0.01)
    assert drawn["Difference"].images[0].get_clim() == pytest.approx((-2.0, 2.0))
    notes = [" ".join(t.get_text().split()) for ax in drawn.values() for t in ax.texts]
    assert {"rms 1 nJy per beam", "0 in all pixels", "no finite value"} <= set(notes)
    assert "Grey: pixels without a value" in figure_texts(figure)[2]
    assert "White lines: direction of the electric field" in figure_texts(figure)[2]
    # The lines lie where the polarization, 0.11 times the plane, is above 0.02.
    (lines,) = (
        entry
        for entry in drawn["Total intensity"].collections
        if type(entry).__name__ == "LineCollection"
    )
    middle = np.abs(np.array(lines.get_segments()).mean(axis=1)[:, 0])
    assert middle.max() < 0.5 * np.sqrt(np.log(0.112 / 0.02)) * abs(l[0] / ARCSEC) / 60


def test_an_image_with_much_noise_at_its_edge():
    """The scale ends at the largest value where the noise is at most twice the smallest
    one, a line shows this area, and arrows tell that there is more. A model has no beam."""
    l, m = _axis(80, -ARCSEC), _axis(80, ARCSEC)
    distance = np.hypot(l[:, None], m) / ARCSEC
    relative_noise = np.where(distance < 36, 1.0 + (distance / 20) ** 2, np.nan)
    plane = 1e-3 * relative_noise * np.random.default_rng(3).choice([-1, 1], (80, 80))
    plane[40, 40] = 5e-3
    panel = {
        "plane": plane,
        "title": "Linear polarization",
        "relative_noise": relative_noise,
    }
    model = {"plane": 1.0 * (distance < 5), "title": "Model", "has_beam": False}
    beam = [4 * ARCSEC, 3 * ARCSEC, 0.5]
    figure = plot_sky_images([panel, model], l, m, "With a rim", beam=beam)
    _check(figure, 4)
    drawn = _panels(figure)
    image, others = drawn["Linear polarization"], drawn["Model"]
    assert image.images[0].get_clim() == pytest.approx((-5.0, 5.0))  # mJy
    (line,) = (c for c in image.collections if type(c).__name__ == "QuadContourSet")
    vertices = np.concatenate([path.vertices for path in line.get_paths()])
    np.testing.assert_allclose(np.hypot(*vertices.T), 20.0, atol=0.6)
    assert [len(ax.patches) for ax in (image, others)] == [1, 0]
    assert "Dotted line: outside of it the noise is more than 2 times" in " ".join(
        figure_texts(figure)
    )
    assert end_of_scale(plane, relative_noise) == 5e-3
    assert end_of_scale(plane) == pytest.approx(np.nanmax(np.abs(plane)))
    # Only pixels with much noise have a value: the scale is theirs.
    rim = np.where(relative_noise > 2, plane, np.nan)
    assert end_of_scale(rim, relative_noise) == np.nanmax(np.abs(rim)) > 2e-3
    # In rows with several noises and regions the line is explained once.
    rows = [
        {
            "l": l[pixels],
            "m": m[pixels],
            "panels": [
                {
                    "plane": plane[pixels, pixels],
                    "title": name,
                    "relative_noise": relative_noise[pixels, pixels],
                    "noise": 1e-3,
                    "noise_name": name,
                }
            ],
        }
        for pixels, name in (
            (slice(None), "the noise"),
            (slice(40, 80), "the noise of the residual"),
        )
    ]
    for shown, name in ((rows, "the noise"), (rows[1:], "the noise of the residual")):
        text = " ".join(figure_texts(plot_image_rows(shown, "Rows")))
        assert text.count("Dotted line:") == 1
        assert f"{name} is more than 2 times the smallest one" in text
    # No line in an image without such pixels, and none for the beam of a model alone.
    middle = slice(30, 51)
    part = {
        "plane": plane[middle, middle],
        "title": "The middle",
        "relative_noise": relative_noise[middle, middle],
    }
    figure = plot_sky_images([part], l[middle], m[middle], "The middle")
    assert "Dotted line" not in " ".join(figure_texts(figure))
    figure = plot_sky_images([model], l, m, "A model", beam=[1e-9, 1e-9, 0.0])
    assert "too small to be drawn" not in " ".join(figure_texts(figure))


@pytest.mark.parametrize("n_groups", [2, 7])
def test_phase_centres_on_images(n_groups):
    """Each group has a mark of its own while there are few, and the region shown is
    larger than the image if phase centres are beside it."""
    l, m = _axis(90, -ARCSEC), _axis(64, ARCSEC)
    level = np.exp(-((l[:, None] / l[0]) ** 2) - (m / m[0]) ** 2)
    places = ARCSEC * np.stack(
        [np.linspace(-60, 40, 2 * n_groups), np.full(2 * n_groups, 9)]
    )
    groups = [
        {"places": group, "name": f"group {i}", "numbers": [str(2 * i), str(2 * i + 1)]}
        for i, group in enumerate(np.split(places.T, n_groups))
    ]
    panels = [
        {"plane": level, "title": "Restored image"},
        {"plane": level, "title": "Primary beam", "quantity": "Level", "unit": ""},
    ]
    figure = plot_phase_centers(
        panels,
        l,
        m,
        groups,
        "Where the antennas looked",
        "3 GHz",
        beam=[4 * ARCSEC, 4 * ARCSEC, 0.0],
    )
    _check(figure, 4)
    drawn = _panels(figure)
    assert drawn["Restored image"].lines[:] == []
    ax = drawn["Primary beam"]
    assert [text.get_text() for text in ax.texts] == [
        str(number) for number in range(2 * n_groups)
    ]
    marks = [line.get_marker() for line in ax.lines]
    texts = figure_texts(figure)
    if n_groups == 2:
        assert marks == ["o", "s"] and texts[3:] == ["group 0", "group 1"]
    else:
        assert marks == ["o"] and texts[3:] == ["14 phase centres"]
    np.testing.assert_allclose(
        np.concatenate([line.get_xydata() for line in ax.lines]), places.T / ARCSEC
    )
    east, west = ax.get_xlim()
    assert east == pytest.approx(45.0, abs=1.0) and west < -60.0  # east is on the left
    assert "Grey: outside of the image." in texts[2]


def test_phase_centres_of_two_epochs_that_fall_on_each_other():
    """Each epoch has the image of the primary beam for itself."""
    l, m = _axis(90, -ARCSEC), _axis(90, ARCSEC)
    level = np.exp(-((l[:, None] / l[0]) ** 2) - (m / m[0]) ** 2)
    first = np.stack(np.meshgrid(*2 * [np.linspace(-40, 40, 12)]), -1).reshape(-1, 2)
    groups = [
        {"places": (first + shift) * ARCSEC, "name": f"Epoch {epoch}: 144 fields"}
        for epoch, shift in ((1, 0.0), (2, 0.8))
    ]
    panels = [
        {"plane": level, "title": "Restored image"},
        {"plane": level, "title": "Primary beam", "quantity": "Level", "unit": ""},
    ]
    figure = plot_phase_centers(panels, l, m, groups, "Two epochs")
    _check(figure, 6)
    drawn = _panels(figure)
    assert list(drawn)[1:] == ["Epoch 1: 144 fields", "Epoch 2: 144 fields"]
    for group in groups:
        (marks,) = drawn[group["name"]].lines
        np.testing.assert_allclose(marks.get_xydata() * ARCSEC, group["places"])
        assert marks.get_markersize() >= 3.0
    assert figure_texts(figure) == ["Two epochs"]  # The titles take the legend's place.


@pytest.mark.parametrize("largest, scale", [(1.1, "linear"), (10.0, "log")])
def test_noise_of_a_mosaic(largest, scale):
    l, m = _axis(90, -60 * ARCSEC), _axis(64, 60 * ARCSEC)
    noise = 1e-5 * np.linspace(1.0, largest, 90)[:, None] * np.ones(64)
    curve = 1e-5 * np.linspace(1.0, largest, 50), np.linspace(0.0, 1.6, 50)
    level = 1e-5 * 0.5 * (1.0 + largest)
    figure = plot_noise_of_a_mosaic(
        {"plane": noise, "title": "Noise", "contours": [(noise, (level,), "--")]},
        l,
        m,
        curve,
        [(level, "--")],
        "The noise of the mosaic",
        area_unit="square degrees",
    )
    _check(figure, 3)
    ax = _panels(figure)["Area with at most this noise"]
    assert ax.get_xscale() == scale
    assert ax.get_xlabel() == "Noise (\N{MICRO SIGN}Jy per beam)"
    assert ax.get_ylabel() == "Area (square degrees)"
    np.testing.assert_allclose(ax.lines[0].get_xdata(), curve[0] * 1e6)
    np.testing.assert_allclose(ax.lines[1].get_xdata(), level * 1e6)


def test_rows_of_images():
    """The whole image and a part of it have axes of their own; a beam that is too small
    in the one is drawn in the other, and each sentence is written once."""
    n = 512
    l, m = _axis(n, -ARCSEC), _axis(n, ARCSEC)
    plane = 1e-3 * np.random.default_rng(2).normal(size=(n, n))
    plane[:4] = np.nan
    plane[300, 200] = 1.0
    part = (slice(290, 311), slice(190, 211))
    rows = [
        {
            "name": name,
            "l": l[pixels[0]],
            "m": m[pixels[1]],
            "panels": [
                {"plane": plane[pixels], "title": "Image", "stretch": "asinh"},
                {"plane": -plane[pixels], "title": "Its negative", "signed": True},
            ],
        }
        for name, pixels in (
            ("The whole image", (slice(None), slice(None))),
            ("A part", part),
        )
    ]
    beam = [3 * ARCSEC, 2 * ARCSEC, 0.4]
    figure = plot_image_rows(rows, "Two rows", "3 GHz", "Said by the caller.", beam)
    _check(figure, 8)
    images = [ax for ax in figure.axes if ax.images]
    assert [len(ax.patches) for ax in images] == [0, 0, 1, 1]
    assert [ax.get_ylabel().split("\n")[0] for ax in images[::2]] == [
        "Offset to the north (arcmin)",
        "North of the middle (arcsec)",
    ]
    explanation = figure_texts(figure)[2]
    assert explanation.startswith("Said by the caller.")
    for sentence in (
        "Ellipse at the lower left",
        "Grey: pixels",
        "Each dot of an image",
    ):
        assert explanation.count(sentence) == 1, sentence
    assert "of up to " in explanation  # the rows have different blocks
    assert "too small" not in explanation
    # Without the second row the reader is told why there is no beam.
    figure = plot_image_rows(rows[:1], "One row", beam=beam)
    _check(figure, 4)
    text = "The restoring beam (3 × 2 arcsec, position angle 23°) is too small to be drawn."
    assert text in figure_texts(figure)[1]


@pytest.mark.parametrize("n_l, n_m", [(60, 600), (600, 60)])
def test_rows_of_a_narrow_and_of_a_low_image(n_l, n_m):
    """The part of the image is as wide as the image, and all words have their room."""
    l, m = _axis(n_l, -4 * ARCSEC), _axis(n_m, 4 * ARCSEC)
    plane = 1e-4 * np.random.default_rng(6).normal(size=(n_l, n_m))
    around = tuple(slice(n // 2 - 25, n // 2 + 25) for n in (n_l, n_m))
    rows = [
        {
            "name": name,
            "l": l[pixels[0]],
            "m": m[pixels[1]],
            "panels": [
                {
                    "plane": plane[pixels],
                    "title": "Restored image (Stokes I)",
                    "stretch": "asinh",
                    "limit": 0.0202,
                    "noise": 1e-4,
                },
                {
                    "plane": plane[pixels],
                    "title": "Residual (Stokes I)",
                    "stretch": "asinh",
                    "signed": True,
                    "limit": 5.97e-4,
                    "noise": 1e-4,
                },
            ],
        }
        for name, pixels in (
            ("The whole image", (slice(None), slice(None))),
            ("Source 3, extended", around),
        )
    ]
    figure = plot_image_rows(rows, "Two rows", "3 GHz")
    _check(figure, 8)
    images = [ax for ax in figure.axes if ax.images]
    boxes = [ax.get_window_extent() for ax in images]
    widths = np.array([box.width for box in boxes]) / figure.dpi
    np.testing.assert_allclose(widths, widths[0], rtol=0.02)
    # The rows fill the figure: 1.7 inches of words belong to each row at most.
    heights = np.array([box.height for box in boxes[::2]]) / figure.dpi
    texts = figure.get_figheight() - heights.sum()
    assert texts < 2 * 1.7, (heights, figure.get_figheight())


@pytest.mark.parametrize("n_l, n_m", [(300, 100), (600, 60), (60, 600)])
@pytest.mark.parametrize("n_rows", [2, 4])
def test_words_beside_rows_of_low_and_of_narrow_images(n_l, n_m, n_rows):
    """Those of one row do not touch those of the next one or the numbers of a bar."""
    l, m = _axis(n_l, -4 * ARCSEC), _axis(n_m, 4 * ARCSEC)
    plane = 1e-4 * np.random.default_rng(6).normal(size=(n_l, n_m))
    names = ["Restored image, Stokes I", "F of the linear polarization"] * 2
    panel = {"plane": plane, "stretch": "asinh", "limit": 0.0202, "noise": 1e-4}
    rows = [
        {"name": name, "l": l, "m": m, "panels": [{**panel, "signed": index > 0}] * 3}
        for index, name in enumerate(names[:n_rows])
    ]
    columns = ["All corrected", "Airy disk, with w term", "Airy disk, no w term"]
    figure = plot_image_rows(rows, "Runs", "3 GHz", columns=columns, one_bar=True)
    _check(figure, 4 * n_rows)


@pytest.mark.parametrize("much_noise", [False, True], ids=["same_noise", "edge"])
@pytest.mark.parametrize("peak, starts_at_noise", [(10.0, True), (30.0, False)])
def test_colors_of_a_length_that_is_mostly_noise(peak, starts_at_noise, much_noise):
    """The colors start at the usual noise of the dots if the source is not much above it:
    then hardly any dot looks like the source. Where the noise is large does not matter."""
    rng = np.random.default_rng(6)
    l, m = _axis(1500, -ARCSEC), _axis(1500, ARCSEC)
    noise, relative_noise = 1e-4, np.ones((1500, 1500))
    relative_noise[:, :500] = 10.0 if much_noise else 1.0
    plane = noise * relative_noise * np.hypot(*rng.normal(size=(2, 1500, 1500)))
    plane[1000, 1100] = peak * noise
    panel = {
        "plane": plane,
        "title": "Linear polarization",
        "length_name": "the linear polarization",
        "stretch": "asinh",
        "noise": noise,
        "relative_noise": relative_noise,
    }
    rows = [{"l": l, "m": m, "panels": [panel, {**panel, "length_name": None}]}]
    figure = plot_image_rows(rows, "A source in noise")
    _check(figure, 4)
    images = [ax.images[0] for ax in figure.axes if ax.images]
    dots = images[0].get_array().compressed().reshape(images[0].get_array().shape)
    dots = dots[len(dots) * 2 // 5 :]  # without those with the large noise
    start = images[0].norm.vmin
    assert images[1].norm.vmin == 0.0
    (note,) = figure_texts(figure)[-1:]
    assert ("start at the median of the dots" in note) == starts_at_noise
    if not starts_at_noise:
        assert start == 0.0
        return
    assert start == pytest.approx(np.median(dots), rel=0.02)
    assert f"dots, {start:.3g} mJy per beam: what is black" in note
    is_bright = [np.mean(image.norm(dots) > 0.35) for image in images]
    assert is_bright[0] < 0.01 < 0.2 < is_bright[1], is_bright
    bar, _ = (ax for ax in figure.axes if not ax.images)
    labels = [label.get_text() for label in bar.get_yticklabels()]
    assert labels == ["0.4", "0.6", "0.8", "1"]


@pytest.mark.parametrize("n_columns", [2, 3])
def test_rows_of_images_with_one_color_bar(n_columns):
    """The images of a row, which were made small before, have one scale with one color bar,
    and a beam with another name."""
    l, m = _axis(1200, -ARCSEC), _axis(1100, ARCSEC)
    rows, largest, beam = [], (2e-3, 7e-5), [3 * ARCSEC, 2 * ARCSEC, 0.4]
    for name, limit in zip(("Stokes I", "Linear polarization"), largest, strict=True):
        planes = limit * np.random.default_rng(3).random((n_columns, 1200, 1100))
        planes[-1, 200, 90] = limit
        panels = [
            {
                **small_plane(plane, l, m, 2, n_columns, beam),
                "signed": False,
                "stretch": "asinh",
                "limit": limit,
                "noise": 1e-5,
                "note": f"image {index}",
            }
            for index, plane in enumerate(planes)
        ]
        assert max(panel["plane"].shape[0] for panel in panels) < 600
        assert panels[-1]["plane"].max() == limit
        rows.append({"name": name, "l": l, "m": m, "panels": panels})
    columns = [f"Run {index}" for index in range(n_columns)]
    figure = plot_image_rows(
        rows,
        "Two rows",
        beam=beam,
        columns=columns,
        one_bar=True,
        beam_name="beam of the residual",
    )
    _check(figure, 2 * n_columns + 2)
    images = [ax for ax in figure.axes if ax.images]
    assert [ax.get_title() for ax in images[:n_columns]] == columns
    ends = [ax.images[0].norm.vmax for ax in images]
    np.testing.assert_allclose(ends, np.repeat([2.0, 70.0], n_columns))
    bars = [ax for ax in figure.axes if not ax.images and ax.get_ylabel()]
    assert [bar.get_ylabel() for bar in bars] == [
        "Brightness (mJy per beam)",
        "Brightness (µJy per beam)",
    ]
    explanation = figure_texts(figure)[-1]
    assert "The beam of the residual (3 × 2 arcsec" in explanation
    block = rows[0]["panels"][0]["block"]
    assert f"of {block} × {block} pixels" in explanation


@pytest.mark.parametrize("n_runs", [1, 6])
def test_errors_of_runs(n_runs):
    """A row for each run, with the largest and the rms error of each plane and the noise. A
    number that is not known is left out."""
    planes = ["Stokes I", "Linear polarization", "Stokes V"]
    largest = np.geomspace(3e-3, 0.25, 3 * n_runs).reshape(n_runs, 3)
    rms, noise = 0.1 * largest, np.full((n_runs, 3), 1e-4)
    noise[0] = largest[0, 2] = np.nan
    names = [f"The run with the long name {index}" for index in range(n_runs)]
    figure = plot_errors_of_runs(names, planes, largest, rms, noise, "The errors")
    _check(figure, 1)
    (ax,) = figure.axes
    assert ax.get_xscale() == "log" and ax.get_xlabel() == "F (%)"
    assert [
        text.get_text().replace("\n", " ") for text in ax.get_yticklabels()
    ] == names
    drawn = [
        line.get_xydata() for line in ax.lines if line.get_marker() not in ("", "None")
    ]
    values = np.concatenate([points[:, 0] for points in drawn])
    values = np.sort(values[np.isfinite(values)])
    known = np.concatenate([largest, rms, noise])
    np.testing.assert_allclose(values, np.sort(100.0 * known[known > 0]))
    texts = [text.get_text() for text in ax.texts]
    assert len(texts) == 3 * n_runs - 1 and texts[0] == "0.30\N{NO-BREAK SPACE}%"
    # From top to bottom, the planes of each run in their order.
    places = [points[0, 1] for points in drawn[2::3]]
    assert places == sorted(places)
    entries = {text.get_text() for text in figure.legends[0].get_texts()}
    assert set(planes) < entries
    assert ("rms from the noise" in entries) == (n_runs > 1)

    # An error that can be noise has no mark and no number.
    in_noise = np.isfinite(largest) & (np.arange(3) == 1)
    figure = plot_errors_of_runs(
        names, planes, largest, rms, noise, "The errors", in_noise=in_noise
    )
    _check(figure, 1)
    texts = [text.get_text() for text in figure.axes[0].texts]
    assert texts.count("in the noise") == n_runs and len(texts) == 3 * n_runs - 1


def test_image_with_a_beam_of_its_own():
    """As a residual that the restoration took to a larger beam."""
    l, m = _axis(40, -ARCSEC), _axis(36, ARCSEC)
    panels = [
        {"plane": np.ones((40, 36)), "title": "Image"},
        {
            "plane": np.ones((40, 36)),
            "title": "Residual",
            "beam": [3 * ARCSEC, 2 * ARCSEC, 0.0],
            "beam_name": "in the residual the fitted beam",
        },
    ]
    beam = [4 * ARCSEC, 4 * ARCSEC, 0.0]
    figure = plot_sky_images(panels, l, m, "Two images", beam=beam)
    _check(figure, 4)
    (image, residual) = (
        ax.patches[0] for ax in figure.axes if ax.images and ax.patches
    )
    np.testing.assert_allclose([image.width, image.height], 4.0)
    np.testing.assert_allclose([residual.width, residual.height], [2.0, 3.0])
    assert figure_texts(figure)[1].startswith(
        "Ellipse at the lower left: restoring beam, 4 arcsec, round; in the residual the "
        "fitted beam, 3 × 2 arcsec, position angle 0°."
    )
    # A figure without a beam draws none.
    figure = plot_sky_images(panels, l, m, "Two images")
    assert not [ax.patches for ax in figure.axes if ax.images and len(ax.patches)]


@pytest.mark.parametrize("n_planes", [1, 3, 4])
def test_residual_histograms(n_planes):
    """The bars are the numbers of the pixels, and the lines the numbers that noise
    gives; pixels beyond the picture are counted."""
    noise, n = 2e-5, 200_000
    rng = np.random.default_rng(4)
    residual = noise * rng.normal(size=n)
    residual[:400] = 50 * noise  # emission that was left: 0.2 %
    planes = [
        {
            "title": f"Stokes {label}",
            "residual": residual,
            "noise": noise,
            "calculated": 0.8 * noise if number else None,
        }
        for number, label in enumerate("IQUV"[:n_planes])
    ]
    if n_planes > 1:
        planes[-1] = {**planes[-1], "residual": np.zeros(n), "noise": 0.0}
    figure = plot_residual_histograms(planes, "Against noise", "3 GHz", "Bins.")
    _check(figure, n_planes)
    ax = figure.axes[0]
    assert ax.get_xlabel() == "Residual (\N{MICRO SIGN}Jy per beam)"
    (stairs,) = ax.patches
    counts, edges, _ = stairs.get_data()
    np.testing.assert_allclose(np.diff(edges), 0.25 * 1e6 * noise)
    assert counts.sum() == n - 400
    middle = np.searchsorted(edges, 0.0)
    expected = n * 0.25 / np.sqrt(2 * np.pi)  # at the middle of a Gaussian
    assert counts[middle] == pytest.approx(expected, rel=0.05)
    (gaussian, *_) = (line for line in ax.lines if len(line.get_ydata()) > 100)
    assert gaussian.get_ydata().max() == pytest.approx(expected)
    # Above the plot, where it hides no bar.
    beyond = "Stokes I\n0.20 % beyond, up to 50 × the noise"
    assert ax.get_title().replace("\N{NO-BREAK SPACE}", " ") == beyond
    assert not ax.texts
    legend = figure_texts(figure)[3:]
    assert ("Gaussian with the noise that the weights give" in legend) == (n_planes > 1)
    assert "Not drawn" not in figure_texts(figure)[2]
    if n_planes > 1:
        assert [text.get_text() for text in figure.axes[n_planes - 1].texts] == [
            "0 in all pixels"
        ]


def test_residual_histograms_of_data_without_noise():
    """A Gaussian that is much too narrow or too low for the plot is left out, with its
    entry of the legend, and the text gives its noise."""
    noise = 1e-3
    residual = noise * np.random.default_rng(4).normal(size=20_000)
    planes = [
        {
            "title": f"Stokes {label}",
            "residual": residual,
            "noise": noise,
            "calculated": calculated,
        }
        for label, calculated in (("I", 3.6e-10), ("Q", 3.2e-10), ("V", 20.0))
    ]
    title = "Against noise"
    figure = plot_residual_histograms(planes[:2], title, explanation="Bins.")
    _check(figure, 2)
    _, explanation, *legend = figure_texts(figure)
    assert legend == [
        "Pixels of the residual",
        "Gaussian with the noise of the residual",
    ]
    assert explanation == (
        "Bins. Not drawn, because it lies outside of the plot: the Gaussian with the "
        "noise that the weights give (pJy per beam: 360 in Stokes I, 320 in Stokes Q)."
    )
    for ax in figure.axes:
        curves = [line for line in ax.lines if len(line.get_ydata()) > 100]
        assert len(curves) == 1
    figure = plot_residual_histograms(
        [*planes[2:], {**planes[0], "calculated": noise}], title
    )
    _check(figure, 2)
    _, explanation, *legend = figure_texts(figure)
    assert explanation.endswith("(Jy per beam: 20 in Stokes V).")
    assert legend[-1] == "Gaussian with the noise that the weights give"


def test_an_image_in_blocks_tells_what_noise_alone_gives():
    """Noise that is drawn by the largest value of each block looks like emission: the text
    has what most dots show, and the scale of the residual does not end near it."""
    size, noise = 1200, 2e-5
    rng = np.random.default_rng(6)
    plane = noise * rng.normal(size=(size, size)).clip(-3, 3)
    l, m = _axis(size, -ARCSEC), _axis(size, ARCSEC)
    panel = {"plane": plane, "title": "Residual", "signed": True, "noise": noise}
    known = {**panel, "has_noise": False, "title": "Without noise"}
    figure = plot_sky_images([panel, known], l, m, "Noise", beam=[ARCSEC, ARCSEC, 0.0])
    _check(figure, 4)
    drawn = [np.asarray(ax.images[0].get_array()) for ax in figure.axes[:2]]
    explanation = figure_texts(figure)[1]
    # The beam has the width of a pixel: each pixel has a noise of its own.
    block = int(np.ceil(size / drawn[0].shape[0]))
    typical = np.median(np.abs(drawn[0])) / (1e6 * noise)
    told = explanation.split("Noise alone gives about ±")[1]
    assert float(told.split()[0]) == pytest.approx(typical, abs=0.06)
    assert told.endswith("× the noise in such a dot; the noise is 20 µJy per beam.")
    assert f"of {block} × {block} pixels" in explanation
    ends = [ax.images[0].norm.vmax for ax in figure.axes[:2]]
    assert ends == pytest.approx([40 * typical, 60], rel=0.03)
    # The largest value of 40 planes, one dot for each pixel, and one plane.
    few = [
        {**panel, "plane": plane[:90, :90], "n_planes": n, "beam_width": 3 * ARCSEC}
        for n in (40, 1)
    ]
    figure = plot_sky_images(few[:1], l[:90], m[:90], "Noise")
    # erf(u / sqrt 2)^40 = 1 / 2
    assert "about ±2.4 × the noise in a dot;" in figure_texts(figure)[1]
    figure = plot_sky_images(few[1:], l[:90], m[:90], "Noise")
    assert "Noise alone" not in " ".join(figure_texts(figure))


def test_points_of_a_model_are_drawn_wide():
    """Single pixels of an image get dots of at least a sixtieth of its side about them,
    together with the beam that they have, those of a model also beside values that are too
    faint to be seen. The value farthest from zero lies on top, and a pixel without a value
    stays free."""
    size = 300
    plane = np.zeros((size, size))
    plane[40, 200], plane[43, 200], plane[211, 87] = 1.0, -3.0, 0.2
    plane[39, 199] = np.nan
    l, m = _axis(size, -ARCSEC), _axis(size, ARCSEC)
    for beam, half in ((np.array([3.0, 3.0, 0.0]) * ARCSEC, 1), (None, 2)):
        panel = {"plane": plane, "title": "Model"}
        figure = plot_sky_images([panel], l, m, "Model", beam=beam)
        drawn = figure.axes[0].images[0].get_array()
        dots = np.zeros((size, size))
        for value, row, column in ((1.0, 200, 40), (-3.0, 200, 43), (0.2, 87, 211)):
            around = (slice(at - half, at + half + 1) for at in (row, column))
            dots[tuple(around)] = value
        dots[199, 39] = np.nan
        drawn = np.ma.filled(drawn, np.nan) / drawn.max()
        np.testing.assert_allclose(drawn, dots, 1e-6)
        side = 2 * half + 1
        text = f"Single pixels with a value are drawn as dots of {side} × {side} pixels"
        assert text in figure_texts(figure)[1]
    plane[90:240, 90:240] += 1e-3
    for has_beam, n_pixels in ((False, 5 * 5), (True, 1)):
        panel = {"plane": plane, "title": "Model", "has_beam": has_beam}
        figure = plot_sky_images([panel], l, m, "Model")
        drawn = figure.axes[0].images[0].get_array()
        assert np.count_nonzero(drawn == drawn.min()) == n_pixels
        assert ("Single pixels" in " ".join(figure_texts(figure))) == (not has_beam)
    # An image of zeros has no point, also if some of its pixels have no value.
    empty = np.where(plane == 1.0, np.nan, 0.0)
    figure = plot_sky_images([{"plane": empty, "title": "Model"}], l, m, "Model")
    assert "Single pixels" not in " ".join(figure_texts(figure))


def test_of_circles_that_would_touch_one_is_drawn():
    """One circle with a number stands for the places less than its width away."""
    size = 60
    l, m = _axis(size, -ARCSEC), _axis(size, ARCSEC)  # noqa: E741
    plane = _gaussian_plane((9 * ARCSEC,) * 2 + (0.0,), (size, size), (-ARCSEC, ARCSEC))

    def drawn(places):
        marks = [(x, y, str(n)) for n, (x, y) in enumerate(places, start=1)]
        panel = {"plane": plane, "title": "Restored image", "marks": marks}
        figure = plot_sky_images([panel, panel], l, m, "Sources")
        ax = figure.axes[0]
        (circles,) = (line for line in ax.lines if line.get_marker() == "o")
        names = [text.get_text() for text in ax.texts]
        assert len(circles.get_xdata()) == len(names)
        return figure, names

    figure, names = drawn([(0.0, 0.0)])
    assert names == ["1"] and "Of circles" not in " ".join(figure_texts(figure))
    width = figure.axes[0].get_position().width * figure.get_figwidth()
    inch = size * ARCSEC / width
    # The circles are 0.11 inches wide. Two touch the first one, and the fourth only the
    # second of these; the last two touch each other.
    places = [(0, 0), (0.1, 0), (0, 0.1), (0.2, 0), (0.6, 0.6), (0.6, 0.65)]
    figure, names = drawn(inch * np.array(places))
    assert names == ["1", "4", "5"]
    told = "Of circles that would touch, only the first one is drawn: "
    told += "1 for 1, 2 and 3; 5 for 5 and 6."
    assert " ".join(figure_texts(figure)).count(told) == 1


def test_rings_are_smaller_than_circles():
    """In an image, in a cut-out about a source and in the restored image of a comparison
    with the true sky. One sentence tells what they are, but not if all are outside. The
    name of a circle stands on its other side if a ring is on the right."""
    size = 60
    l, m = _axis(size, -ARCSEC), _axis(size, ARCSEC)  # noqa: E741
    plane = _gaussian_plane((9 * ARCSEC,) * 2 + (0.0,), (size, size), (-ARCSEC, ARCSEC))
    places = np.array(
        [[3.3, -7.6], [-12.2, 5.1], [400.0, 0.0]]
    )  # the last one is outside
    rings = {"rings": places * ARCSEC, "name_of_rings": "the listed sources"}

    def drawn(ax):
        return {
            line.get_markersize(): np.transpose(line.get_data())
            for line in ax.lines
            if line.get_marker() == "o"
        }

    def n_sentences(figure):
        return " ".join(figure_texts(figure)).count("Small rings: the listed sources.")

    panel = {"plane": plane, "title": "Model", **rings}
    panel["circles"] = places[:1] * ARCSEC
    outside = {**panel, "rings": rings["rings"][2:]}
    figure = plot_sky_images([panel, panel, outside], l, m, "Model")
    small, large = sorted(drawn(figure.axes[0]).items())
    assert small[0] < 0.6 * large[0]
    np.testing.assert_allclose(small[1], places[:2])
    assert len(drawn(figure.axes[2])) == 1 and n_sentences(figure) == 1
    assert n_sentences(plot_sky_images([outside], l, m, "Model")) == 0

    del panel["circles"]
    panel["marks"] = [(*places[0] * ARCSEC, "1")]
    # The axis l grows to the left. The name takes 0.15 inches.
    width = figure.axes[0].bbox.width / figure.dpi
    right_of_it = places[:1] - [0.15 * size / width, 0]
    rings_there = {**panel, "rings": right_of_it * ARCSEC}
    figure = plot_sky_images(
        [outside | {"marks": panel["marks"]}, rings_there], l, m, ""
    )
    sides = [ax.texts[0].get_position()[0] for ax in figure.axes[:2]]
    assert sides[0] > 0 > sides[1]

    del panel["marks"]
    centre = (20 * ARCSEC, -10 * ARCSEC)
    source = {"title": "Source 1", "l": l, "m": m, "centre": centre, "panels": [panel]}
    figure = plot_sources([source], "Sources")
    ((_, found),) = drawn(figure.axes[0]).items()
    np.testing.assert_allclose(found, places[:2] - [20, -10])
    assert n_sentences(figure) == 1

    planes = dict(known_sky=plane, restored=plane, error=1e-3 * plane)
    row = {"name": "Stokes I", "signed": False, "stretch": "asinh", **planes}
    figure = plot_known_sky_comparison([{**row, **rings}], l, m, "Comparison")
    true_sky, restored, errors = figure.axes[:3]
    assert drawn(true_sky) == drawn(errors) == {}
    np.testing.assert_allclose(drawn(restored)[small[0]], places[:2])
    assert n_sentences(figure) == 1


def test_sources_and_mask():
    """The cut-outs have the source at 0, a row for each source, and the edge of the mask."""
    plane = _gaussian_plane((2 * ARCSEC, ARCSEC, 0.4), (21, 21), (-ARCSEC, ARCSEC))
    mask = plane > 0.5
    l, m = _axis(21, -ARCSEC), _axis(21, ARCSEC)

    def source(number, centre):
        return {
            "title": f"Source {number}, 5 arcsec to the east and 7 arcsec to the north",
            "l": l + centre[0],
            "m": m + centre[1],
            "centre": centre,
            "panels": [
                {
                    "plane": plane,
                    "title": "Restored image",
                    "contours": [(mask, [0.5], "-")],
                },
                {"plane": 1e-4 * plane, "title": "Model", "unit": "Jy/pixel"},
                {"plane": 1e-6 * plane, "title": "Residual", "signed": True},
            ],
        }

    sources = [source(1, (5 * ARCSEC, 7 * ARCSEC)), source(2, (-9 * ARCSEC, ARCSEC))]
    figure = plot_sources(
        sources, "The brightest sources", beam=[2 * ARCSEC, ARCSEC, 0.4]
    )
    _check(figure, 12)
    first = figure.axes[0]
    assert first.get_xlim() == pytest.approx((10.5, -10.5))  # edges of the pixels
    np.testing.assert_array_equal(first.images[0].get_array(), plane.T)
    # A wide cut-out has another unit: the axes to the east then have a name below each
    # group of rows with one unit.
    wide = source(3, (0.0, 0.0))
    wide.update(l=60 * l, m=60 * m)
    figure = plot_sources([*sources, wide, sources[0]], "The brightest sources")
    _check(figure, 24)
    names = [
        ax.get_xlabel() for ax in figure.axes if ax.get_subplotspec() and ax.images
    ]
    arcsec, arcmin = (f"To the east ({unit})" for unit in ("arcsec", "arcmin"))
    assert names[::3] == ["", arcsec, arcmin, arcsec] == names[2::3]
    # One narrow column in the middle of the page, and headings with much to say.
    for n_words in (9, 30):
        long = source(1, (0.0, 0.0))
        long.update(title=" ".join(n_words * ["emission"]), panels=long["panels"][:1])
        figure = plot_sources([long, long], "The brightest sources")
        _check(figure, 4)
        heading = figure.axes[0].texts[0].get_text()
        assert heading.replace("\n", " ") == long["title"]
        assert ("\n" in heading) == (n_words == 30)
    figure = plot_mask(plane, mask, l, m, "The clean mask", "Stokes I")
    _check(figure, 2)
    vertices = np.concatenate(
        [path.vertices for path in figure.axes[0].collections[0].get_paths()]
    )
    edge = np.abs(np.where(mask)[0] - 10).max() + 0.5  # pixels from the source
    assert np.abs(vertices[:, 0]).max() == pytest.approx(edge, abs=1e-6)


@pytest.mark.parametrize(
    "shape, n_rows", [((60, 50), 1), ((40, 45), 2), ((30, 80), 4), ((200, 20), 5)]
)
@pytest.mark.parametrize("corner", [(0.0, 0.0), (900 * ARCSEC, -1400 * ARCSEC)])
def test_known_sky_comparison(shape, n_rows, corner):
    """The two images share their scale, all planes with a sign have one, and so have the
    errors. The error of a vector has no sign. The note is not written over its circle."""
    rng = np.random.default_rng(4)
    l = _axis(shape[0], -ARCSEC) + corner[0]  # noqa: E741
    m = _axis(shape[1], ARCSEC) + corner[1]
    known = np.exp(-((_axis(shape[0], 0.1)[:, None]) ** 2) - _axis(shape[1], 0.1) ** 2)
    rows = []
    for index, peak in enumerate((2.0, -0.2, 0.05, 1e-4, 0.2)[:n_rows]):
        error = 1e-4 * rng.normal(size=shape).clip(-3, 3)
        error[3 + index, 5] = -1e-3 * (index + 1)
        error[-1, -1] = np.nan
        if index == 4:
            error = np.abs(error)
        rows.append(
            {
                "name": "Linear polarization"
                if index == 4
                else "Stokes " + "IQUV"[index],
                "known_sky": peak * known,
                "restored": peak * known + 2.0 * error,
                "error": error,
                "signed": 0 < index < 4,
                "stretch": "asinh",
                "noise": 2e-4,
                "at_least": 0.5 if index == 4 else None,
                "is_length": index == 4,
                "note": f"error {index}",
                "circle": (l[3 + index], m[5 if index else -5]),
            }
        )
    # The third one lies outside of the image.
    marks = [(l[8], m[8], "A"), (l[-9], m[10], "B"), (2 * l[0] - l[4], m[8], "C")]
    marks = marks if n_rows == 2 else ()
    # To the right and to the left of the first circle: its number is written above it.
    beside = np.ptp(l) / 8
    circles = [(l[8] + side * beside, m[8]) for side in (-1, 1)] if marks else ()
    figure = plot_known_sky_comparison(
        rows,
        l,
        m,
        "The restored image against the true sky",
        "3 GHz",
        "F is the difference as a part of the peak.",
        [4 * ARCSEC, 3 * ARCSEC, 0.5],
        "Grey: outside of the primary beam.",
        marks,
        circles,
    )
    images = [ax for ax in figure.axes if ax.images and ax.get_label() != "<colorbar>"]
    _check(figure, len(figure.axes))
    assert len(images) == 3 * n_rows
    limits = [ax.images[0].get_clim() for ax in images]
    for index, row in enumerate(rows):
        true_sky, restored, error = limits[3 * index : 3 * index + 3]
        lowest = 0.0 if index == 4 else -0.1 * n_rows
        assert true_sky == restored
        assert error == pytest.approx((lowest, 0.1 * n_rows))  # per cent
        assert (true_sky[0] < 0) == row["signed"]
        if row["signed"]:
            assert true_sky == limits[3]
        if index == 4:
            assert true_sky == (0.0, 500.0)  # mJy/beam, although the peak is 200
        ax = images[3 * index + 2]
        (note,) = ax.texts
        assert note.get_text() == f"error {index}"
        (circle,) = (line for line in ax.lines if line.get_marker() == "o")
        frame = sky_frame(l, m)
        place = (np.array(row["circle"]) - frame.origin) * frame.factor
        np.testing.assert_allclose(np.ravel(circle.get_data()), place)
        # In a corner without the circle.
        at = ax.transAxes.inverted().transform(ax.transData.transform(place))
        assert np.any(np.abs(note.get_position() - at) > 0.5)
        restored = images[3 * index + 1]
        assert [text.get_text() for text in restored.texts] == ["A", "B"][: len(marks)]
        if marks:
            first = restored.texts[0]
            assert first.get_position()[0] == 0.0 and abs(first.get_position()[1]) == 6
            n_circles = [len(line.get_xdata()) for line in restored.lines]
            assert n_circles == [2, 2]
    explanation = figure_texts(figure)[2]
    assert "Grey: outside of the primary beam." in explanation
    away = (
        "The middle is 15 arcmin east and 23.3 arcmin south of the centre of the image"
    )
    assert (away in explanation) == (corner[0] != 0)
    # A part of an image whose axes are in arcseconds.
    whole = sky_frame(_axis(100, -ARCSEC), _axis(100, ARCSEC))
    figure = plot_known_sky_comparison(rows[:1], l, m, "A part", whole_frame=whole)
    away = (
        "The middle is 900 arcsec east and 1400 arcsec south of the centre of the image"
    )
    assert (away in " ".join(figure_texts(figure))) == (corner[0] != 0)


def test_known_sky_comparison_of_calculated_planes():
    """Planes that are calculated some rows at a time give the same picture as arrays: the
    scales with and without the noisy edge, the pixels of a large image, the lines along
    the electric field and the pixels without a value."""
    rng = np.random.default_rng(6)
    shape = (900, 700)
    distance = _axis(shape[0], 1 / 150)[:, None] ** 2 + _axis(shape[1], 1 / 150) ** 2
    relative_noise = np.exp(0.5 * distance)
    noises = 1e-3 * rng.normal(size=(5, *shape)) * relative_noise
    parts = np.array([1.0, 1.0, 0.3, -0.2, 0.0])[:, None, None]
    planes = parts * np.exp(-distance) + noises
    planes[1:, distance > 5] = np.nan

    def picture(form):
        known, restored, q, u, error = (form(plane) for plane in planes)
        row = {
            "name": "Total intensity",
            "known_sky": known,
            "restored": restored,
            "error": error,
            "stretch": "asinh",
            "noise": 1e-3,
            "relative_noise": relative_noise,
            "electric_field": [None, (q, u, 1e-3 * relative_noise)],
        }
        l, m = _axis(shape[0], -ARCSEC), _axis(shape[1], ARCSEC)
        figure = plot_known_sky_comparison([row], l, m, "Calculated")
        (lines,) = figure.axes[1].collections[-1:]
        assert len(lines.get_segments()) > 20
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())

    np.testing.assert_array_equal(
        picture(lambda plane: CalculatedPlane(shape, lambda rows: plane[rows])),
        picture(np.asarray),
    )


def test_known_sky_comparison_with_scales_of_each_row():
    """Taylor terms are not compared with each other: the errors of a faint one are seen
    beside those of a bright one. A row with nothing but 0 has no color bars."""
    rng = np.random.default_rng(5)
    shape = (40, 34)
    l, m = _axis(shape[0], -ARCSEC), _axis(shape[1], ARCSEC)
    rows = []
    for name, brightness, error in (
        ("Taylor term 1", 1.0, 0.06),
        ("Taylor term 2", 1e-3, 3e-6),
        ("Nothing", 0.0, 0.0),
    ):
        plane = brightness * rng.uniform(-1.0, 1.0, size=shape)
        errors = error * rng.uniform(-1.0, 1.0, size=shape)
        plane[4, 5], errors[7, 8] = brightness, error
        rows.append(
            {
                "name": name,
                "known_sky": plane,
                "restored": plane,
                "error": errors,
                "signed": True,
            }
        )
    figure = plot_known_sky_comparison(rows, l, m, "Terms", one_scale=False)
    bars = [ax for ax in figure.axes if ax.get_label() == "<colorbar>"]
    images = [ax for ax in figure.axes if ax.images and ax not in bars]
    _check(figure, len(images) + 4)
    assert [bar.get_ylabel() for bar in bars if bar.get_visible()] == [
        "F (%)",
        "Brightness (Jy/beam)",
        "F (10\N{SUPERSCRIPT MINUS}\N{SUPERSCRIPT SIX})",
        "Brightness (mJy/beam)",
    ]
    ends = [ax.images[0].get_clim()[1] for ax in images[:6]]
    np.testing.assert_allclose(ends, [1.0, 1.0, 6.0, 1.0, 1.0, 3.0])


@pytest.mark.parametrize(
    "of_others, ends", [(1e-3, [1.0, 0.1, 0.1]), (3e-3, [1.0] * 3)]
)
def test_scales_of_the_errors_of_the_polarization(of_others, ends):
    """They have one of their own if they are much smaller than those of Stokes I."""
    shape = (40, 34)
    l, m = _axis(shape[0], -ARCSEC), _axis(shape[1], ARCSEC)
    rows = []
    for label, largest in zip("IQU", (1e-2, of_others, 0.5 * of_others), strict=True):
        error = np.zeros(shape)
        error[4, 5] = largest
        plane = {"known_sky": np.ones(shape), "restored": np.ones(shape)}
        rows.append({"name": label, **plane, "error": error, "signed": label != "I"})
    figure = plot_known_sky_comparison(rows, l, m, "The errors")
    errors = [ax for ax in figure.axes if ax.images and ax.get_label() != "<colorbar>"]
    found = [ax.images[0].get_clim()[1] for ax in errors[2::3]]
    factor = {"F (%)": 100.0, "F (10\N{SUPERSCRIPT MINUS}\N{SUPERSCRIPT THREE})": 1e3}
    units = [ax.get_ylabel() for ax in figure.axes if ax.get_ylabel().startswith("F (")]
    values = [
        100.0 * end / factor[unit] for end, unit in zip(found, units, strict=True)
    ]
    np.testing.assert_allclose(values, ends)


@pytest.mark.parametrize("n_channel, stokes", [(3, "IQUV"), (60, "I"), (400, "IQUV")])
def test_known_sky_errors_of_the_channels(n_channel, stokes):
    """Each plane has a column. The noise is drawn if it is known, and that of the weights
    if it is given."""
    rng = np.random.default_rng(5)
    shape = (n_channel, len(stokes))
    largest = 2e-6 * (1 + rng.random(shape))
    largest[1] = np.nan
    noise = np.full(shape, 4e-7)
    frequency = 1.4e9 + 1e6 * np.arange(n_channel)
    arguments = (frequency, list(stokes), largest, 0.2 * largest)
    figure = plot_known_sky_errors(*arguments, noise, "The errors", "Against the sky")
    _check(figure, 2 * len(stokes))
    assert figure.axes[0].get_ylabel().split("\n")[0].startswith("Largest error")
    assert "measured noise of the image" in figure_texts(figure)
    drawn = figure.axes[0].lines[0].get_ydata()
    np.testing.assert_allclose(
        drawn[np.isfinite(drawn)], 1e6 * largest[np.isfinite(largest[:, 0]), 0]
    )
    figure = plot_known_sky_errors(*arguments, np.nan * noise, "The errors")
    _check(figure, 2 * len(stokes))
    assert "measured noise of the image" not in figure_texts(figure)
    # Multiples of the noise, with a line from which on they are errors.
    is_faint = np.arange(n_channel) > 0.7 * (n_channel - 1)
    figure = plot_known_sky_errors(
        frequency,
        list(stokes),
        2e6 * largest,
        0.2 * largest,
        noise,
        "The errors",
        noise_of_weights=0.5 * noise,
        clear_from=5.0,
        shade=is_faint,
    )
    _check(figure, 2 * len(stokes))
    of_largest, of_rms = figure.axes[0], figure.axes[len(stokes)]
    assert of_largest.get_ylabel().split() == ["Largest", "error", "/", "noise"]
    assert set(of_largest.lines[1].get_ydata()[:1]) == {5.0}
    factor = 0.2 * largest[0, 0] / of_rms.lines[0].get_ydata()[0]
    np.testing.assert_allclose(factor * of_rms.lines[1].get_ydata()[0], 4e-7)
    np.testing.assert_allclose(factor * of_rms.lines[2].get_ydata()[0], 2e-7)
    assert "noise that the weights give" in figure_texts(figure)
    assert all(ax.patches for ax in figure.axes)


@pytest.mark.parametrize(
    "shortest_baseline, names, sentence",
    [
        (None, ["restoring beam"], None),
        # 2 arcsec: beside the mark of the beam
        (1 / (2 * ARCSEC), ["restoring beam", "shortest baseline"], "are not measured"),
        (1 / (100 * ARCSEC), ["restoring beam", "shortest baseline"], "has guessed"),
        (1 / (1e4 * ARCSEC), ["restoring beam"], "than those shown, 167 arcmin."),
    ],
)
def test_error_of_angular_scales(shortest_baseline, names, sentence):
    scale = np.geomspace(300, 2, 20) * ARCSEC
    ratio = 1e-3 * (scale / scale[0])
    curves = [("I", scale, ratio, 0.5 * ratio), ("Q", scale, np.full(20, 0.02), None)]
    beam = [2.2 * ARCSEC, 2 * ARCSEC, 0]
    figure = plot_error_of_angular_scales(
        curves, "Error", "3 GHz", None, beam, shortest_baseline
    )
    _check(figure, 1)
    ax = figure.axes[0]
    assert [text.get_text() for text in ax.texts] == names
    assert ax.get_xlabel() == "Angular scale (arcsec)" and "(%)" in ax.get_ylabel()
    of_i, noise_of_i, of_q, *marks = ax.lines
    np.testing.assert_allclose(of_i.get_xdata(), scale / ARCSEC)
    np.testing.assert_allclose(noise_of_i.get_ydata(), 0.5 * of_i.get_ydata())
    np.testing.assert_allclose(of_q.get_ydata(), 2.0)
    explanation = " ".join(figure_texts(figure))
    assert sentence is None or sentence in explanation
    marked = [line.get_xdata()[0] for line in marks]
    assert marked[0] == pytest.approx(np.sqrt(4.4))
    if len(names) == 2:
        assert marked[1] == pytest.approx(1 / shortest_baseline / ARCSEC)
    # An error as large as the sky has a line.
    curves[1] = ("Q", scale, np.full(20, 2.0), None)
    figure = plot_error_of_angular_scales(curves, "Error", beam=beam)
    _check(figure, 1)
    assert "Grey line: an error as large as the true sky" in " ".join(
        figure_texts(figure)
    )
    np.testing.assert_allclose(figure.axes[0].lines[3].get_ydata(), 100.0)
    # The true sky has nothing at some scales.
    ratio = np.geomspace(0.5, 1e4, 20)
    curves[1] = ("Q", scale, ratio, 0.9 * ratio)
    figure = plot_error_of_angular_scales(curves, "Error", beam=beam)
    _check(figure, 1)
    for line, values in zip(
        figure.axes[0].lines[2:4], (ratio, 0.9 * ratio), strict=True
    ):
        expected = np.where(values <= 10.0, 100.0 * values, np.nan)
        np.testing.assert_allclose(np.ma.filled(line.get_ydata(), np.nan), expected)
    text = " ".join(figure_texts(figure))
    assert "What is above 1000 % is not drawn" in text
    assert "A line on the dotted one of its colour is noise alone." in text


@pytest.mark.parametrize("n_source, known_noise", [(3, True), (50, True), (3, False)])
def test_source_fluxes(n_source, known_noise):
    known = np.geomspace(1.2e-3, 0.9, n_source)
    measured = known * (1 + 1e-7 * (-1.0) ** np.arange(n_source))
    noise = np.full(n_source, 1e-10 if known_noise else np.nan)
    figure = plot_source_fluxes(known, measured, noise, "Fluxes", "Stokes I")
    _check(figure, 2)
    left, right = figure.axes
    assert left.get_xlabel() == "True flux (mJy)"
    assert right.get_ylabel() == "Difference / true flux (10⁻⁶)"
    np.testing.assert_allclose(np.abs(right.lines[0].get_ydata()), 0.1, rtol=1e-6)
    low, high = right.get_ylim()
    assert low == -high and high > 0.1


@pytest.mark.parametrize("n_source", [1, 60])
def test_spectral_indices_of_sources(n_source):
    """The measured index with its error against the known one, and the difference against
    the flux; every bar is inside of the panel."""
    rng = np.random.default_rng(5)
    flux = np.geomspace(2e-3, 0.4, n_source)
    known = rng.uniform(-1.4, 0.6, n_source)
    error = 1e-3 / flux
    measured = known + error * rng.normal(size=n_source)
    figure = plot_source_spectral_indices(
        flux, known, measured, error, "Spectral indices", "Stokes I", "Bars: one error."
    )
    _check(figure, 2)
    left, right = figure.axes
    np.testing.assert_allclose(left.lines[0].get_xydata().T, [known, measured])
    np.testing.assert_allclose(
        right.lines[0].get_xydata().T, [1e3 * flux, measured - known]
    )
    assert right.get_xlabel() == "True flux (mJy)"
    for ax, middle in ((left, measured), (right, measured - known)):
        low, high = ax.get_ylim()
        assert low < (middle - error).min() and (middle + error).max() < high
        assert 3 <= len([tick for tick in ax.get_yticks() if low <= tick <= high]) <= 7


def test_asinh_ticks_avoid_the_linear_part():
    values = np.array([-0.5, 0.0, 1.0, 2.5e-3])
    ticks = _asinh_ticks(0.01, values)
    assert ticks == pytest.approx([-0.1, 0.0, 0.1, 1.0])


FREQUENCY = np.array([372.7626, 372.7632, 372.7638]) * 1e9


@pytest.mark.parametrize("n_channel", [1, 3, 400])
def test_spectra(n_channel):
    frequency = 372.7626e9 + 6e5 * np.arange(n_channel)
    values = 1e-3 * np.random.default_rng(3).normal(size=(n_channel, 4))
    figure = plot_spectra(
        frequency, values, list("IQUV"), "Flux of the source", "Flux", "Jy"
    )
    _check(figure, 4)
    assert figure.axes[0].get_ylabel() == "Flux (mJy)"
    np.testing.assert_allclose(figure.axes[1].lines[-1].get_ydata(), 1e3 * values[:, 1])


@pytest.mark.parametrize("n_source, n_channel", [(1, 4), (5, 500)])
def test_spectra_of_sources(n_source, n_channel):
    """Two panels for each source, one for Stokes I and one for the other planes, each in
    the unit that suits it; or one for images of one plane, two sources in a row."""
    frequency = 3e9 + 1e6 * np.arange(n_channel)
    values = np.geomspace(1.0, 1e-5, n_source)[:, None, None] * np.array(
        [1.0, 0.1, -0.05, 0.02]
    )
    values = values * np.linspace(1.0, 0.5, n_channel)[:, None]
    names = [
        f"Source {number}, 12.3 arcmin west and 4.56 arcmin south of the centre"
        for number in range(1, n_source + 1)
    ]
    figure = plot_spectra_of_sources(
        frequency, values, names, list("IQUV"), "Spectra of the brightest sources"
    )
    _check(figure, 2 * n_source)
    prefixes = ("", "m") if n_source == 1 else ("\N{MICRO SIGN}", "\N{MICRO SIGN}")
    for plane, (ax, prefix) in enumerate(
        zip(figure.axes[2 * n_source - 2 :], prefixes, strict=False)
    ):
        curves = [line for line in ax.lines if len(line.get_ydata()) == n_channel]
        assert len(curves) == (3 if plane else 1)
        factor = {"": 1.0, "m": 1e3, "\N{MICRO SIGN}": 1e6}[prefix]
        np.testing.assert_allclose(
            curves[-1].get_ydata(), factor * values[-1, :, plane]
        )
        assert f"({prefix}Jy per beam)" in ax.get_ylabel()
    assert figure_texts(figure)[-4:] == [f"Stokes {label}" for label in "IQUV"]
    figure = plot_spectra_of_sources(
        frequency, values[..., :1], names, ["I"], "Spectra of the brightest sources"
    )
    _check(figure, n_source)


def _summary_arguments(frequency, stokes, **changes):
    """The arguments of :func:`plot_deconvolution_summary` for a run whose planes did 300
    iterations from 0.2 to 0.01 Jy/beam."""
    shape = (len(frequency), len(stokes))
    return {
        "frequency": frequency,
        "stokes": stokes,
        "imaging_stop_code": np.ones(shape),
        "model_update_stop_code_counts": {},
        "iterations": np.full(shape, 300.0),
        "imaging_cycles": np.full(shape[0], 2),
        "peakres_start": np.full(shape, -0.2),
        "peakres_final": np.full(shape, 0.01),
        "entropy": np.full(shape, np.nan),
        "residual_rms": np.ones(shape),
        "imaging_stop_descriptions": {1: "limit of the iterations reached"},
        "model_update_stop_descriptions": {1: "iteration limit of the cycle"},
        **changes,
    }


def test_deconvolution_summary():
    iterations = np.full((3, 2), 300.0)
    iterations[1, 0] = 0.0  # Stokes I of channel 1 was never deconvolved
    codes = np.ones((3, 2))
    codes[1, 0] = 7
    text = "no pixel in the mask, and a long name of the reason"
    figure = plot_deconvolution_summary(
        **_summary_arguments(
            FREQUENCY,
            ["I", "Q"],
            iterations=iterations,
            imaging_stop_code=codes,
            imaging_cycles=np.array([3, 1, 2]),
            imaging_stop_descriptions={1: "limit of the iterations", 7: text},
            model_update_stop_code_counts={1: [2, 0, 2], 2: [1, 1, 4], 4: [0, 0, 0]},
            threshold=np.full((3, 2), 2.5e-3),
        ),
        subtitle="t",
    )
    _check(figure, 4 + 3 * 2)  # one is the color bar of the model updates
    panels = _panels(figure)
    ended = panels["Why the imaging cycles of each plane ended"]
    names = [label.get_text().replace("\n", " ") for label in ended.get_yticklabels()]
    assert names == ["limit of the iterations", text]
    cycles = panels["Imaging cycles of each channel"]
    np.testing.assert_array_equal(cycles.lines[0].get_ydata(), [3, 1, 2])
    (bar,) = (ax for ax in figure.axes if ax.get_label() == "<colorbar>")
    assert (
        bar.get_ylim()[0] == 0.0
    )  # The scale starts at 0, not at the smallest number.
    rows = _plane_panels(figure, "IQ")
    # the entropy was not calculated
    assert list(rows) == ["Iterations", "Largest residual", "Rms of the residual"]
    updates = panels["Why the model updates of each channel ended (white: none)"]
    # the code without a text keeps its number
    names = [label.get_text() for label in updates.get_yticklabels()]
    assert names == ["iteration limit of the cycle", "code 2"]
    counts = np.ma.filled(updates.collections[0].get_array().reshape(2, 3), 0.0)
    np.testing.assert_array_equal(np.nan_to_num(counts), [[2, 0, 2], [1, 1, 4]])
    peak = rows["Largest residual"]["I"]
    assert peak.get_yscale() == "log"
    assert peak.get_title() == "Stokes I (mJy/beam)"
    final, start, threshold = peak.lines
    np.testing.assert_allclose(start.get_ydata(), 200.0)
    np.testing.assert_allclose(final.get_ydata(), 10.0)
    assert start.get_markerfacecolor() == "none" and final.get_linestyle() == "-"
    assert threshold.get_ydata()[0] == pytest.approx(2.5)
    for row in rows.values():  # the channel without an iteration is shaded
        (shade,) = row["I"].patches
        assert shade.get_width() == pytest.approx(np.diff(final.get_xdata())[0])
        assert not row["Q"].patches
    texts = figure_texts(figure)
    assert "no iteration" in texts and "threshold" in texts
    assert "5 of 6 planes were deconvolved" in texts[2]


def test_deconvolution_summary_of_channels_that_are_alike():
    """What is the same in all channels is a sentence, and a plane without an iteration has
    no panels; without any iteration there is no figure."""
    iterations = np.tile([300.0, 0.0], (3, 1))
    arguments = _summary_arguments(
        FREQUENCY,
        ["I", "Q"],
        iterations=iterations,
        imaging_stop_code=np.tile([1, 7], (3, 1)),
        imaging_stop_descriptions={1: "threshold reached", 7: "no pixel in the mask"},
        model_update_stop_code_counts={1: [2, 2, 2]},
    )
    figure = plot_deconvolution_summary(**arguments)
    _check(figure, 3)
    assert list(_plane_panels(figure, "I")) == [
        "Iterations",
        "Largest residual",
        "Rms of the residual",
    ]
    explanation = figure_texts(figure)[1]
    for sentence in (
        "3 of 6 planes were deconvolved.",
        "Stokes Q had no iteration in any channel (no pixel in the mask).",
        "The imaging cycles of all planes ended for the same reason: threshold reached.",
        "All model updates ended for the same reason: iteration limit of the cycle.",
        "Each channel had 2 imaging cycles.",
    ):
        assert sentence in explanation
    # Two reasons, but the same ones in each channel.
    arguments["model_update_stop_code_counts"] = {1: [2, 2, 2], 9: [1, 1, 1]}
    figure = plot_deconvolution_summary(**arguments)
    _check(figure, 3)
    text = "for the same reasons: 2 × iteration limit of the cycle, 1 × code 9."
    assert text in figure_texts(figure)[1]
    nothing = {**arguments, "iterations": np.zeros((3, 2))}
    assert plot_deconvolution_summary(**nothing) is None


def test_deconvolution_summary_threshold_of_each_plane():
    frequency = np.array([1.0, 1.1, 1.2]) * 1e9
    figure = plot_deconvolution_summary(
        **_summary_arguments(
            frequency,
            ["I"],
            peakres_start=np.full((3, 1), np.nan),
            peakres_final=np.full((3, 1), np.nan),
            entropy=np.ones((3, 1)),
            threshold=np.array([[1e-3], [2e-3], [4e-3]]),
        )
    )
    _check(figure, 4)
    rows = _plane_panels(figure, "I")
    assert list(rows)[-1] == "Entropy of the residual"
    threshold = rows["Largest residual"]["I"].lines[-1].get_ydata()
    np.testing.assert_allclose(threshold, [1, 2, 4])  # mJy
    assert not rows["Iterations"]["I"].patches
    for value in (None, 0.0):
        figure = plot_deconvolution_summary(
            **_summary_arguments(
                frequency, ["I"], threshold=value, residual_rms=np.full((3, 1), np.nan)
            )
        )
        rows = _plane_panels(figure, "I")
        assert len(rows["Largest residual"]["I"].lines) == 2
        assert "threshold" not in figure_texts(figure)
        # The lowest panel has no value, but the frequencies of its column.
        empty = rows["Rms of the residual"]["I"]
        assert empty.get_xlim() == rows["Iterations"]["I"].get_xlim()
        assert empty.get_xlim() == pytest.approx((0.99, 1.21))


def test_deconvolution_summary_marks_a_residual_of_zero():
    figure = plot_deconvolution_summary(
        **_summary_arguments(
            np.array([1e9]),
            ["I", "V"],
            peakres_start=np.array([[1.0, 0.0]]),
            peakres_final=np.array([[0.0, 0.0]]),
        )
    )
    _check(figure, 3 * 2)
    peak = _plane_panels(figure, "IV")["Largest residual"]["I"]
    zero = peak.lines[-1]
    assert zero.get_ydata()[0] == pytest.approx(peak.get_ylim()[0])
    assert (
        "A triangle at the lower end of an axis stands for 0."
        in (figure_texts(figure)[1])
    )


def test_deconvolution_summary_lines_break_between_spectral_windows():
    frequency = np.array([1.0, 1.001, 1.002, 2.0, 2.001]) * 1e9
    iterations = np.array([3, 3, 0, 0, 3]).reshape(5, 1)
    figure = plot_deconvolution_summary(
        **_summary_arguments(
            frequency,
            ["I"],
            iterations=iterations,
            imaging_cycles=np.arange(5),
            model_update_stop_code_counts={1: np.arange(1, 6), 2: np.arange(5)},
            entropy=np.ones((5, 1)),
            residual_rms=np.arange(5.0).reshape(5, 1),
            threshold=np.arange(1.0, 6.0).reshape(5, 1) * 1e-3,
        )
    )
    _check(figure, 3 + 4)
    rows = _plane_panels(figure, "I")
    cycles = _panels(figure)["Imaging cycles of each channel"]
    for ax in [cycles, *(row["I"] for row in rows.values())]:
        for line in ax.lines:
            assert len(line.get_xdata()) == 6
            assert np.isnan(line.get_xdata()[3]) and np.isnan(line.get_ydata()[3])
    rms = rows["Rms of the residual"]["I"].lines[0].get_ydata()
    np.testing.assert_array_equal(rms, [0, 1, 2, np.nan, 3, 4])
    # Two channels without an iteration, on both sides of the gap: each is shaded alone.
    widths = [shade.get_width() for shade in rows["Iterations"]["I"].patches]
    np.testing.assert_allclose(widths, 0.001)
    updates = _panels(figure)[
        "Why the model updates of each channel ended (white: none)"
    ]
    assert [mesh.get_array().size for mesh in updates.collections] == [2 * 3, 2 * 2]


def test_deconvolution_summary_of_many_channels():
    """Lines with many points are thin and solid, with a few marks."""
    n = 200
    rng = np.random.default_rng(5)
    figure = plot_deconvolution_summary(
        **_summary_arguments(
            3e9 + 1e6 * np.arange(n),
            list("IQUV"),
            iterations=rng.integers(0, 10**6, size=(n, 4)),
            imaging_stop_code=rng.integers(1, 3, size=(n, 4)),
            imaging_cycles=rng.integers(1, 9, n),
            model_update_stop_code_counts={k: rng.integers(0, 9, n) for k in (1, 2)},
            entropy=rng.uniform(size=(n, 4)),
        )
    )
    _check(figure, 4 + 4 * 4)
    rows = _plane_panels(figure, "IQUV")
    for name in ("Rms of the residual", "Iterations"):
        for ax, mark in zip(rows[name].values(), "os^D", strict=True):
            line = ax.lines[0]
            assert (line.get_linestyle(), line.get_marker()) == ("-", mark)
            first, every = line.get_markevery()
            assert 8 <= len(range(first, n, every)) <= 9
    start = rows["Largest residual"]["I"].lines[1]
    assert (start.get_linestyle(), start.get_marker()) == ("None", ".")


def _statistics_return_dict(rng=None, n_window=24, masked=True):
    """Image statistics of two spectral windows of ``n_window`` channels (1
    MHz apart, 1 GHz between them) and Stokes I and Q: unit noise, a line in
    I at channel 5 of the first window, bright first edge channels and
    ``n_pixels`` 1e6 (an expected noise maximum of sqrt(2 ln 1e6) = 5.26)."""
    rng = np.random.default_rng(7) if rng is None else rng
    frequency = np.concatenate(
        [100e9 + 1e6 * np.arange(n_window), 101e9 + 1e6 * np.arange(n_window)]
    )
    shape = (1, len(frequency), 2)
    maximum = 4.0 + 0.1 * rng.random(shape)
    maximum[0, min(5, n_window - 1), 0] = 20.0
    maximum[0, 0, :] = 30.0
    maximum[0, n_window, 1] = 30.0
    data = {
        "max": maximum,
        "min": -maximum,
        "mean": rng.normal(size=shape),
        "rms": np.ones(shape),
        "mad_sigma": np.ones(shape),
        "n_pixels": np.full(shape, 1e6),
        "sum": np.full(shape, np.nan),  # all NaN: left out
    }
    if masked:
        data |= {
            "max_masked": maximum / 2.0,
            "mad_sigma_masked": np.full(shape, 0.5),
            "n_pixels_masked": np.full(shape, 1e4),
            "rms_masked": np.full(shape, 0.5),
            "mean_masked": np.full(shape, np.nan),
        }
    dims = ("time", "frequency", "polarization")
    statistics = xr.Dataset(
        {name: (dims, values) for name, values in data.items()},
        coords={"time": [0.0], "frequency": frequency, "polarization": ["I", "Q"]},
    )
    return {"image_statistics": {"sky_residual": statistics}}


def test_spectral_windows_split_at_gaps():
    frequency = np.concatenate([np.arange(4.0), 100.0 + np.arange(3.0)])
    windows = _spectral_windows(frequency, 3.0)
    assert [list(window) for window in windows] == [[0, 1, 2, 3], [4, 5, 6]]
    assert [list(window) for window in _spectral_windows([5.0], 3.0)] == [[0]]


def test_plane_maximum_detections():
    return_dict = _statistics_return_dict()
    detections = plane_maximum_detections(
        return_dict,
        "sky_residual",
        1.0,
        spectral_lines={"line A": 100.0052e9, "far": 100.5e9},
    )
    assert list(detections.columns) == [
        "spectral_window",
        "frequency",
        "polarization",
        "max",
        "mad_sigma",
        "significance",
        "line_id",
        "statistics",
    ]
    # inside the mask: threshold 0.5 * (sqrt(2 ln 1e4) + 1) = 2.646
    assert detections["statistics"].unique().tolist() == ["masked"]
    first = detections[detections["spectral_window"] == 0]
    assert first["frequency"].tolist() == [100e9, 100e9, 100.005e9]
    assert first["polarization"].tolist() == ["I", "Q", "I"]
    row = detections.iloc[2]
    assert row["max"] == pytest.approx(10.0)
    assert row["significance"] == pytest.approx(20.0)
    assert row["line_id"] == "line A"
    assert detections.iloc[0]["line_id"] == ""
    # the threshold is noise maximum + margin: 2.0 + 0.1 noise stays below
    assert len(detections) == 4  # and Q in channel 0 of the second window
    assert detections.iloc[3][["spectral_window", "polarization"]].tolist() == [1, "Q"]

    flagged = plane_maximum_detections(
        return_dict,
        "sky_residual",
        1.0,
        masked=False,
        flagged_edge_channels=1,
        flagged_frequency_ranges={"line": (100.0045e9, 100.0055e9)},
    )
    assert flagged.empty
    assert list(flagged.columns)[0] == "spectral_window"
    # all-pixel statistics: threshold sqrt(2 ln 1e6) + 1 = 6.26
    detections = plane_maximum_detections(
        return_dict, "sky_residual", 1.0, masked=False
    )
    assert detections["statistics"].unique().tolist() == ["all"]
    assert detections["frequency"].tolist() == [100e9, 100e9, 100.005e9, 101e9]

    unmasked = _statistics_return_dict(masked=False)
    detections = plane_maximum_detections(unmasked, "sky_residual", 1.0)
    assert detections["statistics"].unique().tolist() == ["all"]
    with pytest.raises(ValueError, match="no max and mad_sigma"):
        plane_maximum_detections(unmasked, "sky_restored", 1.0)


def test_plane_maximum_detections_without_pixel_counts_or_noise():
    statistics = _statistics_return_dict(masked=False)["image_statistics"]
    statistics = statistics["sky_residual"].drop_vars("n_pixels")
    statistics["mad_sigma"][0, 5, 0] = 0.0
    return_dict = {"image_statistics": {"sky_residual": statistics}}
    detections = plane_maximum_detections(return_dict, "sky_residual", 1.0)
    # without n_pixels the noise maximum is sqrt(2 ln e) = 1.41, so the noise
    # (4.0 to 4.1) is detected too; a mad_sigma of 0 gives an inf significance
    assert len(detections) == 96
    row = detections[
        (detections.frequency == 100.005e9) & (detections.polarization == "I")
    ]
    assert row["significance"].iloc[0] == np.inf


def test_image_statistics_of_a_mask_that_holds_all_pixels():
    """The second line would lie on the first one."""
    return_dict = _statistics_return_dict()
    statistics = return_dict["image_statistics"]["sky_residual"]
    for name in ("max", "mean"):
        statistics[f"{name}_masked"] = statistics[name]
    figure = plot_image_statistics(return_dict, "sky_residual", ["max", "mean"])
    _check(figure, 4)
    assert all(len(ax.lines) == 1 for ax in figure.axes)
    _, explanation = figure_texts(figure)
    assert explanation.startswith("All pixels are inside of the mask.")


@pytest.mark.parametrize("n_window", [1, 24])
def test_image_statistics_grid(n_window):
    return_dict = _statistics_return_dict(n_window=n_window)
    statistics = return_dict["image_statistics"]["sky_residual"]
    figure = plot_image_statistics(return_dict, "sky_residual")
    # the sum is NaN in all channels: left out
    _check(figure, 5 * 2)
    rows = _plane_panels(figure, "IQ")
    names = ["Maximum", "Minimum", "Mean", "Rms", "Robust noise (MAD)"]
    assert list(rows) == names

    def gapped(values):  # a NaN between the two spectral windows
        return np.insert(np.asarray(values, dtype=float), n_window, np.nan)

    if n_window == 24:
        all_pixels, inside = rows["Maximum"]["I"].lines
        q = rows["Maximum"]["Q"].lines[0]
        unit = 1e3 if "(mJy/beam)" in rows["Maximum"]["Q"].get_title() else 1.0
        np.testing.assert_allclose(
            q.get_ydata(), unit * gapped(statistics["max"][0, :, 1])
        )
        np.testing.assert_allclose(
            inside.get_ydata(), gapped(statistics["max_masked"][0, :, 0])
        )
        assert all_pixels.get_linestyle() == "-"
        assert inside.get_markerfacecolor() == "none"
        # the mean inside of the mask is NaN in all channels
        assert len(rows["Mean"]["I"].lines) == 1
        assert rows["Rms"]["I"].get_ylim()[0] == 0.0
    title, explanation, *legend = figure_texts(figure)
    assert title == "Statistics of each channel of the residual image"
    assert explanation == "Each panel has its own scale."
    assert legend == ["all pixels", "pixels inside of the mask"]


def test_image_statistics_grid_options():
    return_dict = _statistics_return_dict()
    figure = plot_image_statistics(
        return_dict,
        "sky_residual",
        statistics=("rms",),
        masked=False,
        spectral_window_gap_factor=1e4,  # one window: no break
        title="t",
    )
    _check(figure, 2)
    for ax in figure.axes:
        assert len(ax.lines) == 1 and not np.isnan(ax.lines[0].get_xdata()).any()
    assert figure.get_suptitle() == "t"
    assert "Over all pixels." in figure_texts(figure)[1]
    assert plot_image_statistics(return_dict, "sky_restored") is None
    assert plot_image_statistics(return_dict, "sky_residual", ("sum",)) is None
    with pytest.raises(ValueError, match="layout"):
        plot_image_statistics(return_dict, "sky_residual", layout="stokes")


def test_image_statistics_per_spectral_window():
    return_dict = _statistics_return_dict()
    statistics = return_dict["image_statistics"]["sky_residual"]
    figure = plot_image_statistics(
        return_dict,
        "sky_residual",
        layout="spectral_windows",
        detection_margin_sigma=1.0,
        spectral_lines={"line A": 100.005e9, "line B": 100.0052e9, "far": 105e9},
        telluric_lines={"O3": 101.010e9},
        flagged_frequency_ranges={"telluric": (101.009e9, 101.011e9)},
        flagged_edge_channels=1,
    )
    _check(figure, 2)
    first, second = figure.axes[:2]
    assert first.get_title() == (
        "Spectral window 0, 24 channels:\n100.000 to 100.023 GHz"
    )
    assert first.get_yscale() == "log"
    assert " ".join(first.get_ylabel().split()) == (
        "Maximum inside of the mask (Jy per beam)"
    )
    lines = first.get_lines()
    kept = lines[0].get_ydata()
    assert np.isnan(kept[0])  # the flagged edge channel
    np.testing.assert_allclose(kept[1:-1], statistics["max_masked"][0, 1:23, 0])
    threshold = lines[2]
    assert threshold.get_linestyle() == "--"
    np.testing.assert_allclose(
        threshold.get_ydata()[1:-1], 0.5 * (np.sqrt(2.0 * np.log(1e4)) + 1.0)
    )
    detected = lines[3]
    assert detected.get_marker() == "o"
    np.testing.assert_allclose(detected.get_ydata(), [10.0])
    known = [line for line in lines if line.get_linestyle() == ":"]
    assert len(known) == 2  # "far" is outside of the window
    # lines that are close to each other share their text
    assert [text.get_text() for text in first.texts] == ["line A, line B"]
    assert len(first.patches) == 2  # the shaded edge channels
    telluric = [line for line in second.get_lines() if line.get_linestyle() == "-."]
    assert len(telluric) == 1
    assert len(second.patches) == 3  # edges and the range of the atmosphere
    title, explanation, *legend = figure_texts(figure)
    assert title.endswith("residual image in each spectral window")
    assert "plus 1 times the noise. Flagged: 7 channels." in explanation
    assert legend == [
        "Stokes I",
        "Stokes Q",
        "detection threshold",
        "detection",
        "spectral line",
        "line of the atmosphere",
        "flagged channels",
    ]

    # three windows: the fourth panel is hidden
    three = xr.concat(
        [
            statistics,
            statistics.isel(frequency=slice(0, 24)).assign_coords(
                frequency=102e9 + 1e6 * np.arange(24)
            ),
        ],
        dim="frequency",
    )
    figure = plot_image_statistics(
        {"image_statistics": {"sky_residual": three}},
        "sky_residual",
        layout="spectral_windows",
    )
    _check(figure, 3)

    # a single window, a statistic with a non-positive value, no threshold
    one_window = {
        "image_statistics": {"sky_residual": statistics.isel(frequency=slice(0, 24))}
    }
    figure = plot_image_statistics(
        one_window,
        "sky_residual",
        statistics=("min",),
        layout="spectral_windows",
        ylabel="minimum",
        title="t",
    )
    _check(figure, 1)
    ax = figure.axes[0]
    assert ax.get_yscale() == "linear" and ax.get_ylabel() == "minimum"
    assert len(ax.get_lines()) == 2
    assert figure_texts(figure) == ["t", "Stokes I", "Stokes Q"]
    for variable, names in (("sky_residual", ("sum",)), ("sky_model", None)):
        assert (
            plot_image_statistics(
                one_window, variable, names, layout="spectral_windows"
            )
            is None
        )
    with pytest.raises(ValueError, match="one statistic"):
        plot_image_statistics(
            return_dict, "sky_residual", ("max", "min"), layout="spectral_windows"
        )


def test_image_statistics_consistency_of_runs():
    reference = _statistics_return_dict()
    statistics = reference["image_statistics"]["sky_residual"]
    statistics["std"] = 0.0 * statistics["rms"]
    changed = statistics.copy(deep=True)
    changed["max"][0, 3, 0] += 0.3  # max |max| is 30
    changed["std"][0, 3, 0] = 5.0  # not a multiple of the 0 of the first run
    shorter = statistics.isel(frequency=slice(0, 10)).copy(deep=True)
    shorter["rms"][0, 0, 1] = 1.5
    shorter = shorter.drop_vars("min")
    elsewhere = statistics.assign_coords(frequency=statistics.frequency + 1e12)
    source = [
        reference,
        {"image_statistics": {"sky_residual": changed}},
        {"image_statistics": {}},
        {"image_statistics": {"sky_residual": shorter}},
        {"image_statistics": {"sky_residual": elsewhere}},  # no plane shared
    ]
    figure = plot_image_statistics(
        source,
        "sky_residual",
        layout="consistency",
        labels=["1 node", "2 nodes", "3 nodes", "4 nodes", "5 nodes"],
    )
    _check(figure, 1)
    ax = figure.axes[0]
    names = [label.get_text() for label in ax.get_yticklabels()]
    assert names == [
        "Maximum",
        "Minimum",
        "Mean",
        "Rms",
        "Standard deviation",
        "Robust noise (MAD)",
        "Maximum inside of the mask",
        "Rms inside of the mask",
        "Robust noise (MAD) inside of the mask",
    ]
    assert ax.get_xscale() == "symlog"
    title, _, *legend = figure_texts(figure)
    assert title == "Statistics of the residual image: difference from 1 node"
    assert legend == ["2 nodes", "4 nodes", "5 nodes"]
    two, four, five = (line.get_xdata() for line in ax.lines)
    np.testing.assert_allclose(two, [0.01, 0.0, 0.0, 0.0, np.nan, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(four[names.index("Rms")], 0.5)
    assert np.isnan(four[names.index("Minimum")])  # not in that run
    assert np.all(np.isnan(five))

    figure = plot_image_statistics(
        source[:2],
        "sky_residual",
        statistics=("max",),
        layout="consistency",
        masked=False,
    )
    _check(figure, 1)
    assert [label.get_text() for label in figure.axes[0].get_yticklabels()] == [
        "Maximum"
    ]
    for runs, chosen in ((source[1:3], None), (source[:2], ("sum",))):
        assert (
            plot_image_statistics(runs, "sky_residual", chosen, layout="consistency")
            is None
        )
    with pytest.raises(ValueError, match="labels"):
        plot_image_statistics(
            source, "sky_residual", layout="consistency", labels=["a"]
        )


def test_image_statistics_of_an_empty_plane():
    """A model that is 0 in all channels of a Stokes plane has no panels."""
    return_dict = _statistics_return_dict()
    statistics = return_dict["image_statistics"].pop("sky_residual")
    is_first = xr.DataArray([1.0, 0.0], dims="polarization")
    return_dict["image_statistics"]["sky_model"] = statistics * is_first
    figure = plot_image_statistics(
        return_dict, "sky_model", ["max", "rms"], unit="Jy/pixel"
    )
    _check(figure, 2)
    assert list(_plane_panels(figure, "I")) == ["Maximum", "Rms"]
    assert "Stokes Q: 0 in all pixels of all channels." in figure_texts(figure)[1]


def test_image_statistics_units_and_flux():
    """A model is in Jy/pixel and its sum is its flux; the sum of a Jy/beam image over the
    pixels of a beam is a flux."""
    dims = ("time", "frequency", "polarization")
    statistics = xr.Dataset(
        {
            "max": (dims, np.ones((1, 1, 1))),
            "sum": (dims, np.full((1, 1, 1), 44.0)),
            "sum_masked": (dims, np.full((1, 1, 1), 22.0)),
        },
        coords={"time": [0.0], "frequency": [1e9], "polarization": ["I"]},
    )
    return_dict = {
        "image_statistics": {"sky_model": statistics, "sky_restored": statistics}
    }
    figure = plot_image_statistics(return_dict, "sky_model", unit="Jy/pixel")
    _check(figure, 2)
    rows = _plane_panels(figure, "I")
    titles = {name: row["I"].get_title() for name, row in rows.items()}
    assert titles == {"Maximum": "Stokes I (Jy/pixel)", "Flux": "Stokes I (Jy)"}
    figure = plot_image_statistics(return_dict, "sky_restored", beam_area_pixels=[4.0])
    _check(figure, 2)
    all_pixels, inside = _plane_panels(figure, "I")["Flux"]["I"].lines
    assert all_pixels.get_ydata()[0] == pytest.approx(11.0)
    assert inside.get_ydata()[0] == pytest.approx(5.5)
    assert inside.get_markerfacecolor() == "none"
    figure = plot_image_statistics(return_dict, "sky_restored")
    _check(figure, 2)
    assert "Sum over the pixels" in _plane_panels(figure, "I")


def test_cycle_convergence_of_one_channel():
    plane = {
        "stokes": "I",
        "channel": "channel 0",
        "peak": [1.0, 0.17, 0.03, 0.005, 0.001],
        "cycle_threshold": [0.18, 0.03, 0.005, 0.001],
        "threshold": 1e-3,
        "iterations": [31, 43, 544, 3461],
        "model_flux": [4.28, 5.33, 5.45, 5.449],
    }
    figure = plot_cycle_convergence([plane], "The imaging cycles", "Channel 0")
    _check(figure, 3)
    ax_peak, ax_iterations, ax_flux = figure.axes
    assert ax_peak.get_yscale() == "log"
    peak, steps, threshold = ax_peak.lines
    np.testing.assert_allclose(peak.get_ydata(), plane["peak"])
    np.testing.assert_allclose(steps.get_ydata(), [0.18, 0.03, 0.005, 0.001, 0.001])
    assert threshold.get_ydata()[0] == pytest.approx(1e-3)
    np.testing.assert_allclose(ax_iterations.lines[0].get_xdata(), [1, 2, 3, 4])
    assert ax_iterations.get_xlim()[0] == 0.8  # There is no model update 0.
    first = {name: np.atleast_1d(values)[:2] for name, values in plane.items()}
    first |= {"stokes": "I", "channel": "channel 0", "threshold": None}
    figure = plot_cycle_convergence([first], "Two model updates")
    ticks = [t for t in figure.axes[1].get_xticks() if 0.8 < t < 2.2]
    assert ticks == [1.0, 2.0]
    np.testing.assert_allclose(ax_flux.lines[0].get_ydata(), plane["model_flux"])
    assert figure_texts(figure)[-1] == "Stokes I"


def test_cycle_convergence_with_two_levels():
    """The lower level of a model update is drawn where it is another one, and named."""
    plane = {
        "stokes": "I",
        "channel": "channel 0",
        "peak": [1.0, 0.1, 0.01, 1e-3],
        "cycle_threshold": [0.5, 0.05, 1e-3],
        "refinement_threshold": [0.1, 0.01, 1e-3],
        "threshold": 1e-3,
        "iterations": [20, 20, 20],
        "model_flux": [0.9, 1.0, 1.0],
    }
    figure = plot_cycle_convergence([plane], "The imaging cycles")
    _check(figure, 3)
    _, higher, lower, _ = figure.axes[0].lines
    np.testing.assert_allclose(higher.get_ydata(), [0.5, 0.05, 1e-3, 1e-3])
    np.testing.assert_allclose(lower.get_ydata(), [0.1, 0.01, np.nan, np.nan])
    assert [higher.get_linestyle(), lower.get_linestyle()] == ["--", "-."]
    assert "(refinement_threshold_per_cycle)" in " ".join(figure_texts(figure))
    for one_level in (plane["cycle_threshold"], []):
        plane["refinement_threshold"] = one_level
        figure = plot_cycle_convergence([plane], "The imaging cycles")
        assert len(figure.axes[0].lines) == 3
        assert "refinement" not in " ".join(figure_texts(figure))


def test_cycle_convergence_of_equal_planes_with_a_growing_mask():
    """Lines that lie on each other are both seen, and the mask has a panel."""
    planes = [
        {
            "stokes": stokes,
            "channel": "channel 0",
            "peak": [1.0, 0.1, 0.01],
            "cycle_threshold": [0.1, 0.01],
            "threshold": 1e-3,
            "iterations": [200, 200],
            "model_flux": [0.9, 1.0],
            "mask_pixels": [30, 4000],
        }
        for stokes in "IQUV"
    ]
    figure = plot_cycle_convergence(planes, "The imaging cycles")
    _check(figure, 5)
    panels = _panels(figure)
    pixels = panels["Pixels of the mask"]
    assert pixels.get_yscale() == "log"
    np.testing.assert_allclose(pixels.lines[0].get_ydata(), [30, 4000])
    widths = [line.get_linewidth() for line in panels["Iterations"].lines]
    assert np.all(np.diff(widths) < 0)
    # Two channels and several Stokes parameters leave no room for the mask.
    more = [{**plane, "channel": "channel 1"} for plane in planes]
    with pytest.raises(ValueError, match="room for one Stokes parameter"):
        plot_cycle_convergence(planes + more, "The imaging cycles")


@pytest.mark.parametrize("n_lines, n_updates", [(1, 1), (3, 7), (40, 30)])
def test_fit_of_the_model(n_lines, n_updates):
    lines = [
        {
            "name": f"channel {number}, Stokes I",
            "values": (1 + 0.1 * number) * (1 + 1e3 * 0.2 ** np.arange(n_updates)),
        }
        for number in range(n_lines)
    ]
    figure = plot_fit_of_the_model(lines, "How well the model fits the data", "Field 1")
    _check(figure, 1)
    ax = figure.axes[0]
    np.testing.assert_allclose(ax.lines[0].get_ydata(), lines[0]["values"])
    np.testing.assert_allclose(ax.lines[n_lines].get_ydata(), 1.0)
    _, _, explanation, *legend = figure_texts(figure)
    assert ("One line for each of 40 planes" in explanation) == (n_lines == 40)
    assert legend[-1] == "noise alone, if the weights are 1 / noise²"
    assert len(legend) == (1 if n_lines == 40 else n_lines + 1)


@pytest.mark.parametrize("n_channel, brightest", [(2, 0), (9, 3), (9, 8)])
def test_cycle_convergence_of_many_channels(n_channel, brightest):
    """Each Stokes parameter has its row, each channel its line. Of many channels that with
    the most flux and that with the largest residual at the end, here the last one, are
    told from the others."""
    planes = [
        {
            "stokes": stokes,
            "channel": f"channel {100 * channel}",
            "peak": np.geomspace(1.0, 1e-3 * (channel + 1), 5) / (1 + 9 * number),
            "cycle_threshold": np.geomspace(0.5, 1e-3, 4),
            "threshold": None,
            "iterations": [10 + channel, 20, 30, 40],
            "model_flux": np.linspace(0.5, 1.0 + (channel == brightest), 4)
            / (1 + 9 * number),
        }
        for channel in range(n_channel)
        for number, stokes in enumerate("IQ")
    ]
    figure = plot_cycle_convergence(planes, "The imaging cycles")
    _check(figure, 6)
    panels = _panels(figure)
    row = panels["Stokes Q: iterations"].lines
    _, explanation, *legend = figure_texts(figure)
    if n_channel == 2:
        assert [line.get_ydata()[0] for line in row] == [10, 11]
        assert legend == ["channel 0", "channel 100"]
        return
    # The two lie above the others, in the order of the channels.
    others = [channel for channel in range(9) if channel not in (brightest, 8)]
    drawn = [*others, *sorted({brightest, 8})]
    assert [line.get_ydata()[0] for line in row] == [10 + channel for channel in drawn]
    numbers = ", ".join(str(100 * channel) for channel in range(9))
    assert explanation.endswith(f"The lines are those of channels {numbers}.")
    looks = {(line.get_linewidth(), line.get_marker()) for line in row[: len(others)]}
    assert (
        len(looks) == 1
        and not {
            (line.get_linewidth(), line.get_marker()) for line in row[len(others) :]
        }
        & looks
    )
    if brightest == 8:
        names = [
            "channel 800: the most flux in the model and the largest residual at the end"
        ]
    else:
        names = [
            "channel 300: the most flux in the model",
            "channel 800: the largest residual at the end",
        ]
    assert legend == [*names, "the other channels"]


def test_continuum_selection():
    frequency = 230.0e9 + 0.9765625e6 * np.arange(40)
    spectrum = np.random.default_rng(1).standard_normal(40)
    figure = plot_continuum_selection(
        frequency, spectrum, [[0, 10], [25, 40]], 2.5, -2.0, 0.1, subtitle="window 0"
    )
    _check(figure, 1)
    ax = figure.axes[0]
    spans = [patch for patch in ax.patches]
    assert len(spans) == 2
    # The spans reach the outer edges of the selected channels, on the axis of the lines.
    x = ax.lines[0].get_xdata()
    half = 0.5 * (x[1] - x[0])
    edges = [spans[1].get_x(), spans[1].get_x() + spans[1].get_width()]
    np.testing.assert_allclose(edges, [x[25] - half, x[39] + half], rtol=1e-9)
    assert sorted(line.get_ydata()[0] for line in ax.lines[1:]) == [-2.0, 0.1, 2.5]
    assert figure_texts(figure)[-4:] == [
        "spectrum",
        "channels of the continuum",
        "thresholds",
        "corrected median",
    ]


def test_continuum_subtraction():
    frequency = 230e9 + 1e6 * np.arange(12)
    before = np.ones((12, 2), dtype=complex)
    before[4:7] += 2.0
    after = before - 1.0
    fraction = np.ones(12)
    fraction[4:7] = 0.0
    fraction[3] = fraction[7] = 0.5
    figure = plot_continuum_subtraction(
        frequency, before, after, fraction, ["XX", "YY"], subtitle="ALMA_spw_0"
    )
    _check(figure, 2)
    axes = figure.axes
    assert axes[0].get_ylabel() == "|XX| (Jy)"
    np.testing.assert_allclose(axes[1].lines[1].get_ydata(), np.abs(after[:, 1]))
    # Shaded: the runs at every time (0-2, 8-11) and at some times (3, 7).
    assert len(axes[0].patches) == 4
    assert figure_texts(figure)[-4:] == [
        "before the subtraction",
        "after the subtraction",
        "continuum at all times",
        "continuum at some times",
    ]


@pytest.mark.parametrize("not_contained", [[False, True, False], [False] * 3])
def test_restoring_beam_axes(not_contained):
    beams = np.array([[2.0, 1.0, 0.1], [2.2, 1.1, 0.2], [1.9, 0.9, 0.3]])
    beams[:, :2] *= ARCSEC
    figure = plot_restoring_beam_axes(
        FREQUENCY, beams, [2.1 * ARCSEC, 1.2 * ARCSEC, 0.0], not_contained
    )
    _check(figure, 3)
    drawn = [*(beams[:, :2] / ARCSEC).T, np.rad2deg(beams[:, 2])]
    common = (2.1, 1.2, 0.0)
    for ax, values, restoring in zip(figure.axes, drawn, common, strict=True):
        fit, beam, *missing = ax.lines
        np.testing.assert_allclose(fit.get_ydata(), values)
        np.testing.assert_allclose(beam.get_ydata(), restoring, atol=1e-12)
        assert len(missing) == any(not_contained)
        for marks in missing:
            np.testing.assert_allclose(marks.get_ydata(), [values[1]])
    assert figure.axes[0].get_ylabel() == "Major axis (arcsec)"


def test_position_angles_do_not_jump_by_half_a_turn():
    beams = np.array([[2.0, 1.0, 1.55], [2.0, 1.0, -1.55], [np.nan] * 3])
    beams[:, :2] *= ARCSEC
    figure = plot_restoring_beam_axes(FREQUENCY, beams)
    _check(figure, 3)
    angles = figure.axes[2].lines[0].get_ydata()
    np.testing.assert_allclose(angles, [*np.rad2deg([1.55, np.pi - 1.55]), np.nan])


def test_antenna_positions():
    """All names of a few antennas have room in the map. Of many antennas, those without
    room are counted, and every k-th one is named at the heights."""
    figure = plot_antenna_positions(
        ["A1", "A2", "A3"], [0.0, 10.0, -5.0], [0.0, 5.0, 8.0], [0.1, 0.2, 0.3]
    )
    _check(figure, 2)
    plane, heights = figure.axes
    assert sorted(text.get_text() for text in plane.texts) == ["A1", "A2", "A3"]
    assert [t.get_text() for t in heights.get_xticklabels()] == ["A1", "A2", "A3"]

    rng = np.random.default_rng(4)
    names = [f"A{index:03d}" for index in range(148)]
    outer = 5e3 * np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [1.4, 1.4], [-1.4, 1.4]])
    east, north = np.concatenate([rng.normal(size=(142, 2)) * 50.0, outer]).T
    figure = plot_antenna_positions(names, east, north, np.zeros(148))
    _check(figure, 2)
    plane, heights = figure.axes
    named = {text.get_text() for text in plane.texts}
    assert set(names[-6:]) <= named and len(named) < 30
    assert plane.get_title() == f"Positions ({148 - len(named)} names have no room)"
    every = 148 // (len(heights.get_xticklabels()) - 1)
    assert [t.get_text() for t in heights.get_xticklabels()] == names[::every]
    assert heights.get_xlabel() == f"Antenna (every {ordinal(every)} is named)"


def test_uv_coverage():
    """Each sample is drawn with its conjugate, as a point or, if there are many, counted in
    a cell; the shortest baseline is marked at its length."""
    rng = np.random.default_rng(2)
    angle, distance = rng.uniform(0, np.pi, 6000), 10 ** rng.uniform(2, 5, 6000)
    distance[0] = 100.0
    u, v = distance * np.cos(angle), distance * np.sin(angle)
    figure = plot_uv_coverage(u[:1000], v[:1000], subtitle="3 GHz")
    _check(figure, 2)
    everything, centre = figure.axes
    assert sum(len(line.get_xdata()) for line in everything.lines) == 2000
    assert everything.get_xlim()[0] > everything.get_xlim()[1]  # east to the left
    np.testing.assert_allclose(centre.get_xlim(), [1.2, -1.2])  # 12 times the shortest
    assert centre.get_xlabel() == "u, to the east (thousand wavelengths)"
    (circle,) = centre.patches
    assert circle.radius == pytest.approx(0.1)
    explanation = figure_texts(figure)[2]
    assert "the shortest baseline, 100 wavelengths" in explanation
    assert "larger than 34.4 arcmin" in explanation  # 1 / 100 radian

    figure = plot_uv_coverage(np.append(u, np.nan), np.append(v, 1.0))
    _check(figure, 3)  # with the color bar of the counts
    everything = figure.axes[0]
    (image,) = everything.images
    # The lines of the grid are not seen as a cross through the samples.
    assert image.get_zorder() > max(
        axis.get_zorder() for axis in everything._axis_map.values()
    )
    counts = np.nan_to_num(np.ma.filled(image.get_array(), 0.0))
    assert counts.sum() == 12000
    np.testing.assert_array_equal(counts, counts[::-1, ::-1])
    assert len(figure.axes[1].lines) == 2  # few samples lie in the centre
    _check(plot_uv_coverage([3.0], [4.0]), 1)


def _corner_of_the_text(plane, places=(), beam=None, l_step=-ARCSEC):
    """The corner of an image where its text stands, as ``(right, top)``."""
    l, m = _axis(plane.shape[0], l_step), _axis(plane.shape[1], ARCSEC)
    places = np.reshape(places, (-1, 2)) * [-ARCSEC, ARCSEC]  # to the west and north
    panel = {
        "plane": plane,
        "title": "Error",
        "signed": True,
        "note": "largest error 1 %",
        "free_places": places,
    }
    figure = plot_sky_images([panel], l, m, "An error", beam=beam)
    _check(figure, 2)
    (text,) = figure.axes[0].texts
    return text.get_ha() == "right", text.get_va() == "top"


def test_the_text_over_an_image_hides_what_is_least():
    """It stands in the corner with the fewest places, and of these where the image has the
    smallest values; the upper left one of nearly equal ones."""
    n, noise = 100, 0.02 * np.random.default_rng(4).normal(size=(100, 100))
    west, north = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    falling = noise + (np.abs(west + north - n) < 15)
    rising = noise + (np.abs(west - north) < 15)
    source = np.hypot(west - 50, north - 50) < 5
    left, right = (False, True), (True, True)
    assert _corner_of_the_text(1.0 * source) == left
    assert _corner_of_the_text(np.full((n, n), 1.0)) == left
    assert _corner_of_the_text(falling) in (right, (False, False))
    assert _corner_of_the_text(rising) in (left, (True, False))
    # With l to the other side in memory the picture is the same.
    assert _corner_of_the_text(falling[::-1], l_step=ARCSEC) in (right, (False, False))
    # Places count more than the image, and the beam has the lower left corner.
    places = [(47, 47), (47, -47)]
    beam = [5 * ARCSEC, 5 * ARCSEC, 0.0]
    assert _corner_of_the_text(falling, places) == (False, False)
    assert _corner_of_the_text(falling, places, beam) == left
    assert _corner_of_the_text(falling, beam=beam) == right


def _record(n, closing, asp, history):
    """A convergence record of ``n`` model updates: with ``closing`` the fields
    of the residual hold the closing stop test too (cube imaging), with ``asp``
    the component counts of Asp, with ``history`` the iteration history of
    those components."""
    rng = np.random.default_rng(3)
    n_residual = n + closing
    iterations = list(range(10, 10 + n))
    record = {
        "model_update_stop_code": [2] * (n - 1) + [1],
        "iter_done": iterations + [0] * closing,
        # signed, as the imagers record them
        "start_peakres": np.geomspace(1.0, 1e-3, n) * (-1.0) ** np.arange(n),
        "peakres": np.geomspace(0.5, 5e-4, n_residual)
        * (-1.0) ** np.arange(n_residual),
        "threshold_per_cycle": np.geomspace(0.8, 8e-4, n),
        "model_flux": np.linspace(1.0, 2.0, n),
        "model_flux_negative": -np.linspace(0.0, 0.02, n),
        "n_point_components": iterations,
        "n_scale_components": [0] * n,
        "start_rms_in_mask": np.geomspace(0.1, 1e-3, n),
        "start_mad_rms_outside_mask": np.geomspace(0.05, 1e-3, n),
        "start_skew_in_mask": np.linspace(1.0, 0.0, n),
        "start_excess_kurtosis_in_mask": np.linspace(2.0, -1.0, n),
        "entropy": [np.nan, *np.linspace(5.0, 7.0, n_residual - 1)],
    }
    if asp:
        record |= {
            "n_point_components": [size - 6 for size in iterations],
            "n_scale_components": [4] * n,
            "n_residual_components": [2] * n,
            "n_significance_components": [1] * n,
            "n_hogbom_runs": [0] + [1] * (n - 1),
        }
    if history:
        empty = [np.array([])] * closing
        record |= {
            name: [rng.normal(size=size) for size in iterations] + empty
            for name in (
                "iteration_peak_residual",
                "iteration_residual_rms",
                "iteration_model_flux",
                "iteration_component_flux",
            )
        }
        # residual-shaped components first, then 4 Asp Gaussians and points
        record["iteration_component_scale"] = [
            np.r_[-1.0, -1.0, [4.0] * 4, [0.0] * (size - 6)] if asp else np.zeros(size)
            for size in iterations
        ] + empty
        for name in ("iteration_component_l", "iteration_component_m"):
            record[name] = [
                rng.integers(0, 32, size).astype(float) for size in iterations
            ] + empty
    return record


STOP_DESCRIPTIONS = {1: "iteration limit", 2: "threshold"}


def _summary(record, **kwargs):
    plane = np.random.default_rng(1).normal(size=(32, 32))
    return plot_plane_deconvolution_summary(
        record,
        np.abs(plane),
        plane,
        stop_descriptions=STOP_DESCRIPTIONS,
        **kwargs,
    )


def _legend(ax):
    return [text.get_text() for text in ax.get_legend().get_texts()]


def _threshold_per_cycle(figure):
    (lines,) = (
        collection
        for collection in figure.subfigs[1].axes[0].collections
        if collection.get_label() == "threshold_per_cycle"
    )
    return [segment[0, 1] for segment in lines.get_segments()]


@pytest.mark.parametrize(
    "closing, asp", [(True, True), (False, False)], ids=["cube_asp", "continuum"]
)
def test_plane_deconvolution_summary(closing, asp):
    rng = np.random.default_rng(1)
    plane = rng.normal(size=(32, 32))
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:24, 8:24] = True
    figures = [
        _summary(
            _record(4, closing, asp, history),
            restored=np.abs(plane),
            mask=mask if asp else None,
            truth=np.abs(plane),
            model_error=plane,
            true_flux=2.0,
            threshold=1e-3,
            sigma=1.0,
            title="plane",
        )
        for history in (True, False)
    ]
    for figure in figures:
        assert figure.canvas.manager is None and len(figure.axes) >= 13
    # the iteration history adds its row of six panels
    assert len(figures[0].axes) == len(figures[1].axes) + 6


SIGMA = 1.0


def _drawn(closing):
    """A summary of 4 model updates with their history and planes neither
    square nor symmetric: the cube with a mask and its closing entropy, the
    continuum without a mask and its final entropy given. The residual has one
    pixel beyond 6 sigma, outside the mask."""
    rng = np.random.default_rng(5)
    record = _record(4, closing, asp=True, history=True)
    names = ("truth", "restored", "model", "residual", "model_error")
    planes = {name: rng.normal(size=(32, 24)) for name in names}
    planes["residual"][0, 0] = 10 * SIGMA
    mask = None
    if closing:
        mask = np.zeros((32, 24), dtype=bool)
        mask[4:20, 2:10] = True
    figure = plot_plane_deconvolution_summary(
        record,
        planes["model"],
        planes["residual"],
        restored=planes["restored"],
        mask=mask,
        truth=planes["truth"],
        model_error=planes["model_error"],
        true_flux=2.5,
        threshold=1e-3,
        sigma=SIGMA,
        stop_descriptions=STOP_DESCRIPTIONS,
        final_entropy=None if closing else 6.5,
    )
    return figure, record, planes, mask


def _reference(ax, label):
    (line,) = (line for line in ax.lines if line.get_label() == label)
    return line.get_ydata()[0]


@pytest.mark.parametrize("closing", [True, False], ids=["cube", "continuum"])
def test_plane_deconvolution_summary_draws_the_images(closing):
    """Every image as ``plane.T``: the truth, the restored image and the model
    on an asinh scale linear to 0.01 of their largest value, the residual to
    5 sigma, the model error to its largest value; and the distribution of the
    residual in units of sigma as a density over all its pixels."""
    figure, _, planes, mask = _drawn(closing)
    images = figure.subfigs[0].axes
    names = ("truth", "restored", "model", "residual", "model_error")
    for ax, name in zip(images, names, strict=False):
        np.testing.assert_array_equal(ax.images[0].get_array(), planes[name].T)
    for ax, name in zip(images, names[:3], strict=False):
        largest = np.abs(planes[name]).max()
        assert ax.images[0].norm.linear_width == pytest.approx(0.01 * largest)
    norm = images[3].images[0].norm
    assert (norm.vmin, norm.vmax) == (-5 * SIGMA, 5 * SIGMA)
    largest = np.abs(planes["model_error"]).max()
    norm = images[4].images[0].norm
    assert (norm.vmin, norm.vmax) == (-largest, largest)
    residual = planes["residual"]
    if closing:
        regions = [("in the mask", residual[mask]), ("outside", residual[~mask])]
    else:
        regions = [("all pixels", residual.ravel())]
    histogram = images[5]
    edges = np.linspace(-6.0, 6.0, 97)
    assert _legend(histogram) == [
        label + (" (1 beyond ±6)" if label != "in the mask" else "")
        for label, _ in regions
    ] + ["N(0, 1)"]
    for step, (_, values) in zip(histogram.patches, regions, strict=True):
        weights = np.full(values.size, 1.0 / (values.size * np.diff(edges)[0]))
        heights, _ = np.histogram(values / SIGMA, edges, weights=weights)
        np.testing.assert_array_equal(
            np.unique(step.get_xy()[:, 1]), np.unique(np.r_[0.0, heights])
        )


@pytest.mark.parametrize("closing", [True, False], ids=["cube", "continuum"])
def test_plane_deconvolution_summary_draws_the_record(closing):
    """Every panel of the model updates draws its field of the record at the
    model updates, and the residual written as the final star."""
    from scipy.stats import kurtosis, skew

    figure, record, planes, mask = _drawn(closing)
    n = len(record["model_update_stop_code"])
    update = np.arange(1, n + 1)
    residual = planes["residual"]
    inside = residual.ravel() if mask is None else residual[mask]
    peak, flux, iterations, components, rms, moments, entropy = figure.subfigs[1].axes
    region = "in the mask" if closing else "in the image"

    def drawn(ax, label, values):
        (line,) = (line for line in ax.lines if line.get_label() == label)
        np.testing.assert_array_equal(line.get_xdata(), update)
        np.testing.assert_array_equal(line.get_ydata(), values)

    def stars(ax):
        lines = [line for line in ax.lines if line.get_marker() == "*"]
        assert all(list(line.get_xdata()) == [n + 1] for line in lines)
        return [line.get_ydata()[0] for line in lines]

    assert peak.get_title() == f"|peak residual| {region}"
    drawn(peak, "at the start", np.abs(record["start_peakres"]))
    drawn(peak, "at the end", np.abs(record["peakres"][:n]))
    assert stars(peak) == [np.abs(inside).max()]
    assert _threshold_per_cycle(figure) == pytest.approx(record["threshold_per_cycle"])
    assert _reference(peak, "threshold") == 1e-3
    drawn(flux, "model", record["model_flux"])
    assert _reference(flux, "truth") == 2.5
    assert flux.get_title() == "model flux (negative 1.00 %)"
    centres, heights = zip(
        *sorted(
            (patch.get_x() + patch.get_width() / 2, patch.get_height())
            for container in iterations.containers
            for patch in container.patches
        ),
        strict=True,
    )
    assert centres == pytest.approx(update)
    assert list(heights) == record["iter_done"][:n]
    assert iterations.get_title() == f"iterations ({sum(record['iter_done'])})"
    counts = {
        "residual-shaped": "n_residual_components",
        "Asp Gaussian": "n_scale_components",
        "significance (a subset)": "n_significance_components",
        "point": "n_point_components",
        "Hogbom runs": "n_hogbom_runs",
    }
    assert _legend(components) == [
        f"{label} ({sum(record[name])})" for label, name in counts.items()
    ]
    for name, line in zip(counts.values(), components.lines, strict=True):
        np.testing.assert_array_equal(line.get_xdata(), update)
        values = np.asarray(record[name], dtype=float)
        np.testing.assert_array_equal(
            line.get_ydata(), np.where(values > 0, values, np.nan)
        )
    drawn(rms, f"rms {region}", record["start_rms_in_mask"])
    expected = [np.sqrt(np.mean(inside**2))]
    if closing:
        drawn(rms, "MAD rms outside", record["start_mad_rms_outside_mask"])
        outside = residual[~mask]
        expected.append(1.4826 * np.median(np.abs(outside - np.median(outside))))
    assert stars(rms) == pytest.approx(expected)
    assert _reference(rms, "sigma") == SIGMA
    drawn(moments, "skew", record["start_skew_in_mask"])
    drawn(moments, "excess kurtosis", record["start_excess_kurtosis_in_mask"])
    assert stars(moments) == pytest.approx([skew(inside), kurtosis(inside)])
    # the entropy at the start of every model update, then the final star
    np.testing.assert_array_equal(entropy.lines[0].get_xdata(), update)
    np.testing.assert_array_equal(entropy.lines[0].get_ydata(), record["entropy"][:n])
    assert stars(entropy) == [record["entropy"][n] if closing else 6.5]


@pytest.mark.parametrize("closing", [True, False], ids=["cube", "continuum"])
def test_plane_deconvolution_summary_draws_the_history(closing):
    """Every panel of the iteration history draws its field per component,
    between the boundaries of the model updates, and the components where
    they are, with the net flux and number of each kind."""
    from matplotlib.collections import LineCollection, PathCollection

    figure, record, _, mask = _drawn(closing)
    n = len(record["model_update_stop_code"])
    history = figure.subfigs[2].axes
    flat = {
        name: np.concatenate(record[f"iteration_{name}"][:n])
        for name in (
            "peak_residual",
            "residual_rms",
            "model_flux",
            "component_scale",
            "component_l",
            "component_m",
            "component_flux",
        )
    }
    component = np.arange(flat["component_scale"].size)
    starts = np.cumsum(
        [0] + [np.size(s) for s in record["iteration_component_scale"][:n]]
    )

    def points(ax):
        return sorted(
            tuple(offset)
            for c in ax.collections
            if isinstance(c, PathCollection)
            for offset in c.get_offsets()
        )

    for ax, values in zip(
        history[:4],
        (
            np.abs(flat["peak_residual"]),
            flat["residual_rms"],
            None,
            flat["component_scale"],
        ),
        strict=True,
    ):
        if values is not None:
            assert points(ax) == sorted(zip(component, values, strict=True))
        boundaries = [
            line.get_xdata()[0]
            for line in ax.lines
            if len(line.get_xdata()) == 2 and line.get_xdata()[0] == line.get_xdata()[1]
        ]
        assert boundaries == list(starts[1:-1])
    region = "in the mask" if closing else "in the image"
    assert history[1].get_title() == f"residual rms {region} after it"
    np.testing.assert_array_equal(history[2].lines[0].get_xdata(), component)
    np.testing.assert_array_equal(history[2].lines[0].get_ydata(), flat["model_flux"])
    truth = [
        line.get_ydata()[0]
        for line in history[2].lines
        if list(line.get_xdata()) == [0, 1]
    ]
    assert truth == [2.5]
    # the record and the history count the same Asp Gaussians
    gaussians = [
        text for text in _legend(figure.subfigs[1].axes[3]) if text.startswith("Asp")
    ]
    assert gaussians == [text for text in _legend(history[0]) if text.startswith("Asp")]
    assert gaussians == ["Asp Gaussian (16)"]
    # threshold_per_cycle over the components of its model update
    segments = [
        (segment[0, 0], segment[1, 0], segment[0, 1])
        for lines in history[0].collections
        if isinstance(lines, LineCollection)
        for segment in lines.get_segments()
    ]
    assert segments == list(
        zip(starts[:-1], starts[1:], record["threshold_per_cycle"], strict=True)
    )
    # every component where the history puts it, the mask along l and m
    assert points(history[4]) == sorted(
        zip(flat["component_l"], flat["component_m"], strict=True)
    )
    outlines = [c for c in history[4].collections if not isinstance(c, PathCollection)]
    if closing:
        vertices = np.concatenate([path.vertices for path in outlines[0].get_paths()])
        assert [*vertices.min(axis=0), *vertices.max(axis=0)] == [3.5, 1.5, 19.5, 9.5]
    else:
        assert not outlines
    # the net flux and the number of every kind
    scale = flat["component_scale"]
    kinds = (scale < 0, scale > 0, scale == 0)
    assert [patch.get_height() for patch in history[5].patches] == pytest.approx(
        [flat["component_flux"][chosen].sum() for chosen in kinds]
    )
    assert [text.get_text() for text in history[5].texts] == [
        str(np.count_nonzero(chosen)) for chosen in kinds
    ]


def test_plane_deconvolution_summary_of_one_model_update():
    """One model update draws its threshold_per_cycle, and a stop code keeps
    its color whatever codes occur."""
    one = _record(1, True, asp=False, history=False)
    one["model_update_stop_code"] = [2]
    figures = [_summary(record) for record in (_record(4, True, False, False), one)]

    def color(figure, code):
        (bars,) = (
            bars
            for bars in figure.subfigs[1].axes[2].containers
            if bars.get_label() == f"{code} {STOP_DESCRIPTIONS[code]}"
        )
        return bars.patches[0].get_facecolor()

    assert color(figures[0], 2) == color(figures[1], 2) != color(figures[0], 1)
    assert _threshold_per_cycle(figures[1]) == pytest.approx(one["threshold_per_cycle"])


def test_plane_deconvolution_summary_without_iterations():
    """Model updates of no iteration draw, and a run without a model update
    draws its images only: no record (continuum imaging) or one without the
    fields of the model updates (cube imaging)."""
    idle = _record(3, True, asp=False, history=False)
    idle["iter_done"] = [0, 0, 0, 0]
    idle["n_point_components"] = [0, 0, 0]
    assert _summary(idle).subfigs[1].axes[2].get_ylim()[0] == 0
    for record in (None, {"iter_done": [0], "peakres": [2.3], "entropy": [np.nan]}):
        figure = _summary(record, title="plane")
        assert len(figure.subfigs) == 1
        assert figure.get_suptitle() == "plane: no model update"


def test_plane_deconvolution_summary_of_degenerate_planes():
    """An all-NaN plane, a mask of no pixel, NaN pixels, iteration counts of
    None, an all-NaN residual and a constant one draw without a warning; the
    final stars are those of the finite pixels, and a constant residual has no
    skew or kurtosis."""
    import warnings

    plane = np.random.default_rng(1).normal(size=(32, 32))
    plane[:4] = np.nan
    plane[10, 10] = np.nan
    mask = np.zeros(plane.shape, dtype=bool)
    mask[8:24, 8:24] = True
    record = _record(2, False, asp=False, history=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        figure = plot_plane_deconvolution_summary(
            record,
            np.full_like(plane, np.nan),
            plane,
            restored=np.zeros_like(plane),
            mask=np.zeros(plane.shape, dtype=bool),
        )
        titles = [ax.get_title() for ax in figure.subfigs[0].axes]
        assert "model (no finite pixel)" in titles
        figure = plot_plane_deconvolution_summary(
            record, np.abs(plane), plane, mask=mask
        )
        (star,) = (
            line for line in figure.subfigs[1].axes[0].lines if line.get_marker() == "*"
        )
        assert star.get_ydata()[0] == np.nanmax(np.abs(plane[mask]))
        idle = record | {"iter_done": [None, None]}
        figure = plot_plane_deconvolution_summary(
            idle, np.abs(plane), np.full_like(plane, np.nan)
        )
        assert figure.subfigs[1].axes[2].get_ylim() == (0.0, 1.45)
        figure = plot_plane_deconvolution_summary(
            record, np.abs(plane), np.full_like(plane, 0.1)
        )
        moments = [
            line.get_ydata()[0]
            for line in figure.subfigs[1].axes[5].lines
            if line.get_marker() == "*"
        ]
        np.testing.assert_array_equal(moments, [np.nan, np.nan])


def test_signed_images():
    rng = np.random.default_rng(4)
    planes = [rng.normal(size=(16, 12)) for _ in range(2)] + [np.zeros((16, 12))]
    mask = np.zeros((16, 12), dtype=bool)
    mask[2:6, 1:9] = True
    figure = plot_signed_images(planes, ["a", "b", "c"], masks=[mask, None, None])
    _check(figure, 6)
    images = figure.axes[:3]
    np.testing.assert_array_equal(images[0].images[0].get_array(), planes[0].T)
    # each image on a linear scale symmetric about 0, to its largest value
    for ax, plane in zip(images, planes, strict=True):
        largest = np.abs(plane).max() or 1.0
        norm = ax.images[0].norm
        assert (norm.vmin, norm.vmax) == (-largest, largest)
    # the edge of the mask on the first image only, along l (x) and m (y)
    assert [len(ax.collections) for ax in images] == [1, 0, 0]
    vertices = np.concatenate(
        [path.vertices for path in images[0].collections[0].get_paths()]
    )
    assert [*vertices.min(axis=0), *vertices.max(axis=0)] == [1.5, 0.5, 5.5, 8.5]
    assert images[2].get_title() == "c (all zero)"
    figure = plot_signed_images([np.where(mask, np.nan, 0.0)], ["d"], title="signed")
    _check(figure, 2)
    assert figure.axes[0].get_title() == "d (all zero)"
    assert figure.get_suptitle() == "signed"


def test_visibility_comparison():
    rng = np.random.default_rng(4)
    expected = rng.normal(size=50) + 1j * rng.normal(size=50)
    visibility = expected.copy()
    visibility[::3] += 1e-12
    uv_distance = np.linspace(1e3, 1e5, 50)
    noise = rng.normal(size=500)
    noise[0] = 7.0
    figure = plot_visibility_comparison(
        uv_distance, visibility, expected, noise, title="comparison"
    )
    _check(figure, 3)
    amplitude, difference, distribution = figure.axes
    assert figure_texts(figure) == [
        "comparison",
        "Noise beyond the axis: 1 sample.",
        "prediction",
        "visibilities",
        "difference, noise",
        "normal distribution",
    ]
    # the noise as a density over all the samples, against a normal distribution
    edges = np.linspace(-5.0, 5.0, 81)
    weights = np.full(noise.size, 1.0 / (noise.size * np.diff(edges)[0]))
    heights, _ = np.histogram(noise, edges, weights=weights)
    np.testing.assert_array_equal(
        np.unique(distribution.patches[0].get_xy()[:, 1]),
        np.unique(np.r_[0.0, heights]),
    )
    (gaussian,) = distribution.lines
    x = gaussian.get_xdata()
    np.testing.assert_allclose(
        gaussian.get_ydata(), np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)
    )
    for line, values in zip(amplitude.lines, (expected, visibility), strict=True):
        np.testing.assert_array_equal(line.get_xdata(), uv_distance / 1e3)
        np.testing.assert_array_equal(line.get_ydata(), np.abs(values))
    unequal = visibility != expected
    (line,) = difference.lines
    np.testing.assert_array_equal(line.get_xdata(), uv_distance[unequal] / 1e3)
    np.testing.assert_array_equal(
        line.get_ydata(), np.abs(visibility - expected)[unequal]
    )
    assert difference.get_title() == "Difference (0 for 33 samples)"


def test_ordinal():
    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 102, 111)] == [
        "1st",
        "2nd",
        "3rd",
        "4th",
        "11th",
        "12th",
        "13th",
        "21st",
        "22nd",
        "102nd",
        "111th",
    ]
