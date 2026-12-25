"""Unit tests for astroviper.distributed_applications.reports.figure_style."""

import matplotlib.ticker
import numpy as np
import pytest
from matplotlib.colors import to_rgb

from astroviper.distributed_applications.reports import figure_style as style
from tests.utils.figures import text_problems

ARCSEC = np.pi / 180.0 / 3600.0


@pytest.mark.parametrize(
    "largest, unit, factor, name",
    [
        (2.5, "Jy/beam", 1.0, "Jy per beam"),
        (0.0, "Jy/beam", 1.0, "Jy per beam"),
        (np.nan, "Jy/beam", 1.0, "Jy per beam"),
        (3e-3, "Jy/beam", 1e3, "mJy per beam"),
        (3e-6, "Jy/pixel", 1e6, "\N{MICRO SIGN}Jy per pixel"),
        (3e-20, "Jy", 1e15, "fJy"),
        (4e3, "Jy/beam", 1e-3, "kJy per beam"),
        (4e6, "Jy/beam.Hz", 1e-6, "Jy per beam \N{MULTIPLICATION SIGN} MHz"),
        (4e6, "K", 1.0, "K"),
        (1.0, "", 1.0, ""),
    ],
)
def test_brightness_unit(largest, unit, factor, name):
    assert style.brightness_unit(largest, unit) == (pytest.approx(factor), name)


@pytest.mark.parametrize(
    "values, unit, expected",
    [
        ([1.0e9, 2.0e9], "Hz", (0.0, 1e-9, " (GHz)")),
        ([1.4e9], "Hz", (0.0, 1e-9, " (GHz)")),
        # a narrow band: MHz from a frequency with as many digits as the band needs
        (
            [230.540e9, 230.560e9],
            "Hz",
            (230.55e9, 1e-6, " \N{MINUS SIGN} 230.55 GHz (MHz)"),
        ),
        (
            [1.420000e9, 1.420004e9],
            "Hz",
            (1.420002e9, 1e-3, " \N{MINUS SIGN} 1.420002 GHz (kHz)"),
        ),
        ([-1e-3, 2e-3, np.nan], "Jy/beam", (0.0, 1e3, " (mJy per beam)")),
        (
            [1.0, 1.0002],
            "Jy/beam",
            (
                1.0001,
                1e6,
                " \N{MINUS SIGN} 1.0001 Jy per beam (\N{MICRO SIGN}Jy per beam)",
            ),
        ),
        ([1.0, 2.0], "", (0.0, 1.0, "")),
    ],
)
def test_value_unit(values, unit, expected):
    reference, factor, label = style.value_unit(values, unit)
    assert (reference, factor) == (
        pytest.approx(expected[0]),
        pytest.approx(expected[1]),
    )
    assert label == expected[2]
    # The numbers at an axis are short, and the reference tells them apart.
    numbers = (np.asarray(values) - reference) * factor
    assert np.nanmax(np.abs(numbers)) < 1000


def test_angles_get_the_unit_of_a_short_number():
    assert style.angle_unit(600 * ARCSEC)[0] == "arcmin"
    assert style.angle_unit(100 * ARCSEC)[0] == "arcsec"
    assert style.angle_unit(0.1 * ARCSEC)[0] == "milliarcsec"
    assert style.angle_unit(1e-4 * ARCSEC)[0] == "microarcsec"
    # the beam of a field in arcmin is still told in arcsec
    name, factor = style.angle_unit(2.5 * ARCSEC, beam=True)
    assert name == "arcsec" and 2.5 * ARCSEC * factor == pytest.approx(2.5)
    words = style.beam_text(np.array([2.5 * ARCSEC, 1.25 * ARCSEC, np.radians(170.0)]))
    assert words.replace("\N{NO-BREAK SPACE}", " ") == (
        "2.5 \N{MULTIPLICATION SIGN} 1.25 arcsec, position angle "
        "\N{MINUS SIGN}10\N{DEGREE SIGN}"
    )
    assert style.beam_text([np.nan] * 3) == "no beam was fitted"


@pytest.mark.parametrize("weight", ["normal", "bold"])
def test_wrapped_text_fits_and_keeps_every_letter(weight):
    text = (
        "one two three /a/path/without/any/space/that/is/longer/than/a/line.zarr four"
    )
    wrapped = style.wrap_text(text, 1.5, weight=weight)
    lines = wrapped.split("\n")
    assert len(lines) > 3
    assert max(style.text_width(line, weight=weight) for line in lines) <= 1.5
    assert wrapped.replace("\n", "").replace(" ", "") == text.replace(" ", "")


def test_a_large_image_is_drawn_in_blocks_of_their_largest_magnitude():
    """A source of one pixel, positive or negative, stays visible, also at the end of an
    axis that is no multiple of the block; the values are those of the image."""
    rng = np.random.default_rng(3)
    plane = rng.normal(size=(1007, 603)).astype(np.float32)
    plane[500, 300], plane[-1, -1], plane[0, 7] = 50.0, -60.0, np.nan
    reduced, block = style.reduce_plane(plane, 1.0, 0.5)  # 200 x 100 dots
    assert block == 7
    assert reduced.shape == (143, 86)
    assert reduced[500 // 7, 300 // 7] == 50.0 and reduced[-1, -1] == -60.0
    corner = plane[7:14, 14:21]
    assert reduced[1, 2] == corner.flat[np.argmax(np.abs(corner))]
    assert np.isfinite(reduced[0, 1])  # one pixel of the block has no value
    assert np.isnan(style.reduce_plane(np.full((900, 900), np.nan), 1, 1)[0]).all()
    small, block = style.reduce_plane(plane[:50, :50], 1.0, 1.0)
    assert block == 1 and small.shape == (50, 50)


def test_color_scales():
    values = np.array([-2.0, np.nan, 5.0])
    signed = style.color_scale(values, signed=True)
    assert signed["cmap"] == style.SIGNED_MAP
    assert (signed["norm"].vmin, signed["norm"].vmax) == (-5.0, 5.0)
    brightness = style.color_scale(values)
    assert brightness["cmap"] == style.SEQUENTIAL_MAP
    assert (brightness["norm"].vmin, brightness["norm"].vmax) == (0.0, 5.0)
    # The primary beam: all values far above 0 use the whole scale.
    assert style.color_scale([0.8, 1.0])["norm"].vmin == 0.8
    # Extended emission of a hundredth of the peak is still told from 0.
    stretched = style.color_scale([0.0, 1.0], stretch="asinh")["norm"]
    assert stretched(0.01) > 0.1 and stretched(1.0) == pytest.approx(1.0)
    for empty in (np.zeros(3), np.full(3, np.nan)):
        assert style.color_scale(empty, signed=True)["norm"].vmax == 1.0
    with pytest.raises(ValueError, match="stretch"):
        style.color_scale(values, stretch="log")


def _image(n_l=40, n_m=30, cell=ARCSEC):
    """An axes with an image: l to the east (its first pixel), m to the north."""
    l = -(np.arange(n_l) - n_l // 2) * cell  # noqa: E741
    m = (np.arange(n_m) - n_m // 2) * cell
    figure, axes = style.page_figure(3.0)
    frame = style.sky_frame(l, m)
    plane = np.zeros((n_l, n_m))
    ax = axes[0, 0]
    style.draw_image(ax, plane, frame, style.color_scale(plane), (3.0, 3.0))
    return ax, frame, l, m


def test_east_is_on_the_left_and_north_is_up():
    """For l that falls and for l that grows with the index of the pixel."""
    for turn in (1, -1):
        l = turn * np.array([1.0, 0.0, -1.0]) * 100 * ARCSEC  # noqa: E741
        m = np.array([-1.0, 0.0, 1.0, 2.0]) * 100 * ARCSEC
        plane = np.zeros((3, 4))
        plane[np.argmax(l), np.argmax(m)] = 1.0  # the north-east corner
        _, axes = style.page_figure(3.0)
        frame = style.sky_frame(l, m)
        image = style.draw_image(
            axes[0, 0], plane, frame, style.color_scale(plane), (3.0, 3.0)
        )
        left, right = axes[0, 0].get_xlim()
        bottom, top = axes[0, 0].get_ylim()
        assert left > right and bottom < top
        assert left == pytest.approx(150 * ARCSEC * frame.factor)
        drawn = np.asarray(image.get_array())  # [m, l]
        row, column = np.argwhere(drawn == 1.0)[0]
        assert row == 3  # origin="lower": the last row is the top
        edges = np.linspace(*image.get_extent()[:2], 4)
        assert 0.5 * (edges[column] + edges[column + 1]) == pytest.approx(
            100 * ARCSEC * frame.factor
        )


def test_the_beam_is_drawn_with_its_size_and_position_angle():
    """The ends of the major axis lie from north through east (to the left)."""
    ax, frame, *_ = _image()
    angle = np.radians(30.0)
    style.draw_beam(ax, [8 * ARCSEC, 2 * ARCSEC, angle], frame)
    (ellipse,) = ax.patches
    ends = ellipse.get_patch_transform().transform([(0.0, 1.0), (0.0, -1.0)])
    major = (ends[0] - ends[1]) / frame.factor / ARCSEC
    np.testing.assert_allclose(np.hypot(*major), 8.0)
    np.testing.assert_allclose(major, [8 * np.sin(angle), 8 * np.cos(angle)])
    # it lies inside of the image
    box = ellipse.get_patch_transform().transform(
        [(np.cos(t), np.sin(t)) for t in np.linspace(0, 2 * np.pi, 100)]
    )
    left, right = ax.get_xlim()
    bottom, top = ax.get_ylim()
    assert (box[:, 0] < left).all() and (box[:, 0] > right).all()
    assert (box[:, 1] > bottom).all() and (box[:, 1] < top).all()


@pytest.mark.parametrize("degrees", [0.0, 30.0, 90.0, 150.0])
def test_lines_of_the_electric_field(degrees):
    """The lines have the position angle of the electric field from north through east and
    one length, and lie where the emission is."""
    ax, frame, l, m = _image()
    q, u = (np.full((40, 30), f(2 * np.radians(degrees))) for f in (np.cos, np.sin))
    where = np.broadcast_to((l > 2 * ARCSEC)[:, np.newaxis], q.shape)
    n_lines = style.draw_electric_field(ax, q, u, where, frame, n_lines=10)
    segments = np.array(ax.collections[0].get_segments())
    assert len(segments) == n_lines > 10
    reach = segments[:, 1] - segments[:, 0]
    np.testing.assert_allclose(np.hypot(*reach.T), np.hypot(*reach[0]))
    angle = np.degrees(np.arctan2(reach[:, 0], reach[:, 1])) % 180
    np.testing.assert_allclose((angle - degrees + 90) % 180 - 90, 0.0, atol=1e-6)
    centres = segments.mean(axis=1)[:, 0] / frame.factor
    assert centres.min() > 0 and centres.max() < l.max() + ARCSEC


# Machado, Oliveira and Fernandes 2009 (IEEE Trans. Vis. Comput. Graph. 15, 1291), table 1:
# linear RGB as a reader without one kind of cones sees it.
COLOR_VISION = {
    "normal": np.eye(3),
    "protanopia": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ]
    ),
    "deuteranopia": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ]
    ),
}


@pytest.mark.parametrize("vision", COLOR_VISION)
def test_lines_have_contrast_and_differ_not_only_by_color(vision):
    """At least 3 to 1 to white (WCAG 2.2, 1.4.11), 4.5 to 1 for texts."""

    def contrast(color):
        value = np.array(to_rgb(color))
        linear = np.where(
            value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4
        )
        seen = np.clip(COLOR_VISION[vision] @ linear, 0.0, 1.0)
        return 1.05 / (seen @ [0.2126, 0.7152, 0.0722] + 0.05)

    assert min(contrast(color) for color in style.COLORS) >= 3.0
    assert min(contrast(color) for color in (style.INK, style.MUTED)) >= 4.5
    styles = [style.line_style(index) for index in range(len(style.COLORS))]
    assert len({entry["marker"] for entry in styles}) == len(styles)
    assert len({str(entry["linestyle"]) for entry in styles}) == len(styles)


def test_frequencies_of_one_channel_and_of_a_narrow_band():
    _, axes = style.page_figure(2.0, 1, 2)
    x = style.frequency_axis(axes[0, 0], np.array([1.4e9]))
    assert x == pytest.approx([1.4])
    assert "one channel" in axes[0, 0].get_xlabel()
    frequency = 1.4e9 + np.arange(5) * 1e6
    x = style.frequency_axis(axes[0, 1], frequency)
    np.testing.assert_allclose(np.diff(x), 1.0)
    assert axes[0, 1].get_xlabel() == "Frequency \N{MINUS SIGN} 1.402 GHz (MHz)"


@pytest.mark.parametrize(
    "shape, n_panels, expected",
    [
        ((100, 100), 4, (2, 2, "equal")),
        ((100, 100), 3, (1, 3, "equal")),
        ((400, 100), 4, (4, 1, "equal")),
        ((100, 2000), 2, (1, 2, "auto")),
        ((2000, 100), 1, (1, 1, "auto")),
    ],
)
def test_layout_of_images(shape, n_panels, expected):
    frame = style.sky_frame(-np.arange(shape[0]) * ARCSEC, np.arange(shape[1]) * ARCSEC)
    n_rows, n_columns, width, height, aspect = style.image_layout(n_panels, frame)
    assert (n_rows, n_columns, aspect) == expected
    assert n_columns * width < style.FIGURE_WIDTH and 0.3 < height < 5
    with pytest.raises(ValueError, match="two pixels"):
        style.sky_frame([0.0], [0.0, 1.0])


def test_numbers_and_places_in_words():
    assert style.count_text(1, "channels") == "1 channel"
    assert style.count_text(30, "channels") == "30 channels"
    minus, times = "\N{MINUS SIGN}", "\N{MULTIPLICATION SIGN}"
    assert style.number_text(12350.0) == "12350"
    assert style.number_text(-2.5e-12) == f"{minus}2.5e{minus}12"
    assert [style.power_text(value) for value in (0, 300, 1e-4, 3e5, -1e6)] == [
        "0",
        "300",
        "10\N{SUPERSCRIPT MINUS}\N{SUPERSCRIPT FOUR}",
        f"3 {times} 10\N{SUPERSCRIPT FIVE}",
        f"{minus}10\N{SUPERSCRIPT SIX}",
    ]
    assert style.place_text(0.0, 0.0) == "at the centre"
    assert style.place_text(4 * ARCSEC, -12.5 * ARCSEC) == (
        "4 arcsec east and 12.5 arcsec south of the centre"
    )
    assert style.place_text(-600 * ARCSEC, 0.0) == "10 arcmin west of the centre"
    # 1000 x 100 pixels drawn 6 inches wide and 1 inch high
    frame = style.sky_frame(-np.arange(1000) * ARCSEC, np.arange(100) * ARCSEC)
    assert style.stretch_text(frame, (6.0, 1.0)) == (
        "One arcmin to the north is drawn 1.7 times as long as one to the east."
    )


@pytest.mark.parametrize(
    "low, high, expected",
    [
        (0.5, 2e3, [1, 10, 100, 1000]),
        (200, 4e3, [300, 1000, 3000]),
        (90, 600, [100, 200, 500]),
        (2.1, 6.9, [3, 4, 5, 6]),
        (1.01, 1.29, [1.05, 1.1, 1.15, 1.2, 1.25]),
        (0.8, 2e12, [1, 1e3, 1e6, 1e9, 1e12]),
        (1e-7, 1.1e-4, [1e-7, 1e-6, 1e-5, 1e-4]),
    ],
)
def test_round_numbers_of_a_logarithmic_axis(low, high, expected):
    np.testing.assert_allclose(style.round_numbers(low, high), expected)


def test_almost_equal_values_on_a_logarithmic_axis():
    figure, axes = style.page_figure(1.5)
    axes[0, 0].plot([0, 1], [1e-12, 1.01e-12])
    style.logarithmic_axis(axes[0, 0])
    assert text_problems(figure) == []
    low, high = axes[0, 0].get_ylim()
    assert high / low == pytest.approx(3.0) and low < 1e-12 and high > 1.01e-12


@pytest.mark.parametrize("largest", [0, 1, 2, 7, 99, 101, 4e3, 3e9])
def test_counts_are_whole_numbers_from_zero(largest):
    figure, axes = style.page_figure(1.5)
    ax = axes[0, 0]
    ax.plot([0, 1], [min(largest, 1), largest])
    style.count_axis(ax, [min(largest, 1), largest])
    assert text_problems(figure) == []
    low, high = ax.get_ylim()
    ticks = [tick for tick in ax.get_yticks() if low <= tick <= high]
    assert low == 0.0 and ticks[0] == 0.0 and len(ticks) >= 3
    assert all(float(tick).is_integer() for tick in ticks)
    assert (ax.get_yscale() == "linear") == (largest <= 100)


def test_figures_that_cannot_be_read_are_found():
    """The check that each test of a report applies to its figures finds what it is for."""
    figure, axes = style.page_figure(2.0, 1, 2)
    for ax in axes[0]:
        ax.plot([0, 1], [0, 1])
    style.finish_figure(figure, "A figure", "that can be read")
    assert text_problems(figure) == []
    first, second = axes[0]
    ends = figure.text(0.95, 0.5, "a text that ends outside")
    hidden = figure.text(0.55, 0.5, "on a panel")
    double = [first.text(0.5, 0.5, text) for text in ("one", "two")]
    second.set_yticks([0.0, 0.5])
    first.yaxis.set_major_formatter(lambda value, _: "7")
    problems = "\n".join(text_problems(figure))
    for text in (
        "'a text that ends outside' leaves the canvas",
        "'on a panel' runs into another panel",
        "'one' overlaps 'two'",
        "has only the numbers ['0.0', '0.5']",
        "repeats a number",
    ):
        assert text in problems, text
    for text in (ends, hidden, *double):
        text.remove()
    first.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter(useOffset=True))
    first.set_ylim(1e6, 1e6 + 1e-3)
    second.set_yticks([0.0, 0.5, 1.0])
    (problem,) = text_problems(figure)
    assert "beside it" in problem
