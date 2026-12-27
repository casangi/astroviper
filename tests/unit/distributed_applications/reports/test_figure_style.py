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
        (1.0 - 1e-7, "Jy/beam", 1.0, "Jy per beam"),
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
    "columns, unit, expected",
    [
        # All columns have one unit, in which no number is below 0.1.
        (
            {"peak": [2.0, 0.05], "rms": [0.003, 0.0]},
            "Jy/beam",
            {"peak (mJy per beam)": [2000, 50], "rms (mJy per beam)": [3, 0]},
        ),
        ({"flux": [12.0, -0.5]}, "Jy", {"flux (Jy)": [12, -0.5]}),
        ({"flux": [-0.5, np.nan, np.inf]}, "Jy", {"flux (mJy)": [-500, None, None]}),
        # The unit is that of the texts, as brightness_text(0.1).
        ({"flux": [0.1]}, "Jy", {"flux (mJy)": [100]}),
        # With 40 Jy the numbers of 2 \N{MICRO SIGN}Jy cannot be above 0.1.
        (
            {"flux": [40.0, 2e-6, 0.3]},
            "Jy",
            {"flux (Jy)": [40, 2e-6, 0.3]},
        ),
        (
            {"flux": [4.0, 2e-6, 0.3]},
            "Jy",
            {"flux (mJy)": [4000, 2e-3, 300]},
        ),
        # The columns with much smaller numbers have a unit of their own.
        (
            {"flux": [3.0, 0.4], "noise": [2e-5, 1e-5], "Q": [0, 0], "V": [3e-6, 0]},
            "Jy",
            {
                "flux (Jy)": [3, 0.4],
                "noise (\N{MICRO SIGN}Jy)": [20, 10],
                "Q (Jy)": [0, 0],
                "V (\N{MICRO SIGN}Jy)": [3, 0],
            },
        ),
        # A residual at the start and at the end of a run can be compared.
        (
            {"start": [0.9997], "end": [2.951e-4]},
            "Jy/beam",
            {"start (mJy per beam)": [999.7], "end (mJy per beam)": [0.2951]},
        ),
        ({"flux": [0.05002, 5e-5]}, "Jy", {"flux (mJy)": [50.02, 0.05]}),
        ({"nothing": [0.0, np.nan]}, "Jy/pixel", {"nothing (Jy per pixel)": [0, None]}),
        ({"T": [3e-3]}, "K", {"T (K)": [3e-3]}),
        ({"count": [3000.0]}, "", {"count": [3000]}),
    ],
)
def test_columns_in_one_unit(columns, unit, expected):
    found = style.columns_in_one_unit(columns, unit)
    assert list(found) == list(expected)
    for name, numbers in expected.items():
        is_number = [x is not None for x in numbers]
        np.testing.assert_allclose(
            found[name][is_number], [x for x in numbers if x is not None]
        )
        assert not np.isfinite(found[name][~np.array(is_number)]).any()


@pytest.mark.parametrize(
    "value, digits, expected",
    [
        (12.345, 4, "12.35"),
        (-0.5, 4, "\N{MINUS SIGN}0.5"),
        (1234.5, 3, "1230"),
        (9999.6, 4, "10,000"),
        (-54321.0, 3, "\N{MINUS SIGN}54,300"),
        (0.0, 4, "0"),
    ],
)
def test_number_text(value, digits, expected):
    assert style.number_text(value, digits) == expected


@pytest.mark.parametrize(
    "seconds, text",
    [
        (0.25, "0.25 seconds"),
        (1.0, "1 second"),
        (59.9, "59.9 seconds"),
        (1609.0, "26.8 minutes"),
        (7500.0, "2.08 hours"),
        (1e6, "11.6 days"),
        (1e8, "3.17 years"),
    ],
)
def test_duration_text(seconds, text):
    assert style.duration_text(seconds) == text


def test_numbers_with_a_power_of_ten():
    times, minus = " \N{MULTIPLICATION SIGN} 10", "\N{SUPERSCRIPT MINUS}"
    assert style.power_text(2.5e-4) == f"2.5{times}{minus}\N{SUPERSCRIPT FOUR}"
    assert style.power_text(1.2345e6) == f"1.23{times}\N{SUPERSCRIPT SIX}"
    assert style.power_text(1.2345e6, digits=4) == f"1.234{times}\N{SUPERSCRIPT SIX}"
    assert style.power_text(-1e-5) == f"\N{MINUS SIGN}10{minus}\N{SUPERSCRIPT FIVE}"
    assert style.power_text(5e-4, plain=(1e-4, 1e6)) == "0.0005"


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
    # A small angle to the west of north has no sign of its own.
    along_north = np.array([2.5 * ARCSEC, 1.25 * ARCSEC, np.radians(-0.2)])
    assert style.beam_text(along_north).endswith(
        "angle\N{NO-BREAK SPACE}0\N{DEGREE SIGN}"
    )
    assert style.beam_text([np.nan] * 3) == "no beam was fitted"
    round_beam = np.array([3.2004 * ARCSEC, 3.2 * ARCSEC, 0.3])
    assert style.beam_text(round_beam) == "3.2\N{NO-BREAK SPACE}arcsec, round"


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


@pytest.mark.parametrize(
    "text",
    ["Restored image (Stokes I)", "blocks of 9 × 9 pixels", "a flux of 1.2 ± 0.1 mJy"],
)
def test_wrapped_text_keeps_a_name_and_a_size_in_one_line(text):
    for width in np.linspace(0.8, 1.6, 9):
        lines = style.wrap_text(text, width)
        assert any(
            part in line
            for line in lines.split("\n")
            for part in ("(Stokes I)", "9 × 9", "1.2 ± 0.1")
        )


def test_wrapped_text_keeps_the_words_of_a_long_name():
    """A narrow image has no room for what else stays on one line."""
    space = "\N{NO-BREAK SPACE}"
    text = f"no error above 5.3{space}×{space}the{space}noise"
    lines = style.wrap_text(text, 0.75).split("\n")
    assert " ".join(lines) == "no error above 5.3 × the noise"
    assert max(style.text_width(line) for line in lines) <= 0.75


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
    # The primary beam: all values far above 0 use the whole scale, but not if they differ
    # by less than a hundredth.
    for smallest, start in ((0.8, 0.8), (0.99999, 0.99), (1.0, 0.0)):
        assert style.color_scale([smallest, 1.0])["norm"].vmin == start
    # Extended emission of a hundredth of the peak is still told from 0.
    stretched = style.color_scale([0.0, 1.0], stretch="asinh")["norm"]
    assert stretched(0.01) > 0.1 and stretched(1.0) == pytest.approx(1.0)
    # With a known noise a source of 40 times the noise is seen beside one of 14000 times.
    faint = style.color_scale([0.0, 352.0], stretch="asinh", noise=0.025)["norm"]
    np.testing.assert_allclose(faint([0.025, 1.0]), [0.036, 0.36], atol=0.001)
    for noise, width in ((3.0, 0.3), (0.0, 0.01), (np.nan, 0.01), (1e-9, 1e-6)):
        scale = style.color_scale([0.0, 1.0], stretch="asinh", noise=noise)
        assert scale["norm"].linear_width == pytest.approx(width)
    for empty in (np.zeros(3), np.full(3, np.nan)):
        assert style.color_scale(empty, signed=True)["norm"].vmax == 1.0
    with pytest.raises(ValueError, match="stretch"):
        style.color_scale(values, stretch="log")


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("height", [0.6, 1.6, 4.0])
@pytest.mark.parametrize("noise", [2.5e-2, 2e-5])
def test_the_color_bar_of_a_wide_scale(noise, height, signed):
    """Round numbers over all decades of the scale, with room for each of them."""
    figure, axes = style.page_figure(height)
    plane = np.linspace(-352.0 if signed else 0.0, 352.0, 64).reshape(8, 8)
    scale = style.color_scale(plane, signed, "asinh", noise=noise)
    image = axes[0, 0].imshow(plane, **scale)
    axes[0, 0].set_axis_off()
    bar = style.add_color_bar(figure, image, axes[0, 0], "Brightness", height)
    ticks = bar.get_ticks()
    assert 0.0 in ticks and ticks.max() >= 100.0
    # The end of the scale has its number if it has room.
    inner = np.abs(ticks[(ticks != 0) & (np.abs(ticks) != 352.0)])
    digits = inner / 10.0 ** np.floor(np.log10(inner) + 1e-9)
    assert np.isin(digits.round(6), (1.0, 3.0)).all()
    assert np.diff(scale["norm"](ticks)).min() * height >= 0.199
    if height > 1:  # the scale from the noise to the peak
        assert digits.size >= 3 and inner.min() <= 1.0
    # No large part of the scale is without a number.
    assert (1.0 - scale["norm"](ticks.max())) * height < 0.2
    style.finish_figure(figure, "A wide scale")
    assert not text_problems(figure)


@pytest.mark.parametrize("height", [1.0, 2.5, 4.0])
def test_the_color_bar_of_a_narrow_image_is_as_long_as_it(height):
    figure, axes = style.page_figure(height, compress=True)
    plane = np.linspace(0.0, 1.0, 200).reshape(20, 10)
    ax = axes[0, 0]
    image = ax.imshow(plane, extent=(0, 1, 0, 1), aspect=height / 0.8)
    ax.set_xticks([])
    bar = style.add_color_bar(figure, image, ax, "Brightness", height, 0.8)
    style.finish_figure(figure, "A narrow image")
    assert text_problems(figure) == []
    assert bar.ax.get_position().height == pytest.approx(
        ax.get_position().height, rel=0.03
    )


@pytest.mark.parametrize("stretch", ["linear", "asinh"])
@pytest.mark.parametrize("height", [0.35, 0.7])
def test_the_color_bar_of_a_low_image(height, stretch):
    """It stands below an image that is too low for its numbers, and always has three of
    them. An arrow tells that values lie beyond the end of the scale."""
    figure, axes = style.page_figure(1.6, compress=True)
    plane = np.linspace(-2.0, 1.5, 200).reshape(20, 10)
    scale = style.color_scale(plane, True, stretch, limit=1.7)
    aspect = height / 3.0
    image = axes[0, 0].imshow(plane, extent=(0, 1, 0, 1), aspect=aspect, **scale)
    axes[0, 0].set_axis_off()
    bar = style.add_color_bar(figure, image, axes[0, 0], "Brightness", height, 3.0)
    assert (bar.orientation == "horizontal") == style.has_bar_below(3.0, height)
    assert style.has_bar_below(3.0, height) == (height == 0.35)
    assert bar.extend == "min"
    ticks = bar.get_ticks()
    assert len(ticks) >= 3 and 0.0 in ticks
    style.finish_figure(figure, "A low image")
    assert text_problems(figure) == []


@pytest.mark.parametrize("beyond, end", [(3e-5, "neither"), (0.01, "max")])
def test_no_arrow_for_a_difference_that_no_color_shows(beyond, end):
    figure, axes = style.page_figure(1.6)
    plane = np.linspace(0.0, 1.0 + beyond, 200).reshape(20, 10)
    image = axes[0, 0].imshow(plane, **style.color_scale(plane, limit=1.0))
    bar = style.add_color_bar(figure, image, axes[0, 0], "Primary beam", 1.6)
    assert bar.extend == end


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


@pytest.mark.parametrize("length, is_horizontal", [(1.05, False), (1.6, True)])
def test_an_axis_of_offsets_has_three_numbers(length, is_horizontal):
    """At least three round numbers for any field in the smallest panels, with room
    between them."""
    rng = np.random.default_rng(5)
    for span in 10 ** rng.uniform(-1, 3.3, 300):
        low = -span * rng.uniform(0, 1)
        ticks = style._offset_ticks(low, low + span, length, is_horizontal)
        assert 3 <= len(ticks) <= 6, (low, span, ticks)
        assert low <= ticks[0] and ticks[-1] <= low + span
        np.testing.assert_allclose(np.diff(ticks), ticks[1] - ticks[0])
        assert (ticks[1] - ticks[0]) / span * length >= 0.2


def test_the_beam_is_drawn_with_its_size_and_position_angle():
    """The ends of the major axis lie from north through east (to the left)."""
    ax, frame, *_ = _image()
    angle = np.radians(30.0)
    left, right = ax.get_xlim()
    bottom, top = ax.get_ylim()
    # The second one is large beside the image: an outline, black with a white core.
    for size, n_ellipses in ((4.0, 1), (12.0, 2)):
        assert style.draw_beam(ax, [size * ARCSEC, 2 * ARCSEC, angle], frame, width=3.0)
        ellipses = list(ax.patches)
        assert len(ellipses) == n_ellipses
        opaque = {float(ellipse.get_facecolor()[3]) for ellipse in ellipses}
        assert opaque == {1.0 if n_ellipses == 1 else 0.0}
        for ellipse in ellipses:
            transform = ellipse.get_patch_transform()
            ends = transform.transform([(0.0, 1.0), (0.0, -1.0)])
            major = (ends[0] - ends[1]) / frame.factor / ARCSEC
            np.testing.assert_allclose(np.hypot(*major), size)
            np.testing.assert_allclose(
                major, [size * np.sin(angle), size * np.cos(angle)]
            )
            # it lies inside of the image
            box = transform.transform(
                [(np.cos(t), np.sin(t)) for t in np.linspace(0, 2 * np.pi, 100)]
            )
            assert (box[:, 0] < left).all() and (box[:, 0] > right).all()
            assert (box[:, 1] > bottom).all() and (box[:, 1] < top).all()
            ellipse.remove()
    # one that is not seen, and none
    for beam in ([0.1 * ARCSEC, 0.1 * ARCSEC, 0.0], [np.nan] * 3):
        assert not style.draw_beam(ax, beam, frame, width=3.0)
    assert not ax.patches


@pytest.mark.parametrize("degrees", [0.0, 30.0, 90.0, 150.0])
@pytest.mark.parametrize("size", [(3.0, 2.25), (3.0, 1.0)])
def test_lines_of_the_electric_field(degrees, size):
    """The lines have the position angle of the electric field from north through east and
    one length on the paper, also in a stretched image, and lie where the emission is."""
    ax, frame, l, m = _image()
    q, u = (np.full((40, 30), f(2 * np.radians(degrees))) for f in (np.cos, np.sin))
    where = np.broadcast_to((l > 2 * ARCSEC)[:, np.newaxis], q.shape)
    n_lines = style.draw_electric_field(ax, q, u, where, frame, size)
    segments = np.array(ax.collections[0].get_segments()) / frame.factor / ARCSEC
    assert len(segments) == n_lines > 10
    reach = segments[:, 1] - segments[:, 0]
    inches = reach * np.array(size) / q.shape  # a pixel has 1 arcsec
    np.testing.assert_allclose(np.hypot(*inches.T), 0.8 * style.DISTANCE_OF_FIELD_LINES)
    angle = np.degrees(np.arctan2(reach[:, 0], reach[:, 1])) % 180
    np.testing.assert_allclose((angle - degrees + 90) % 180 - 90, 0.0, atol=1e-6)
    centres = segments.mean(axis=1)[:, 0]
    assert centres.min() > 2 and centres.max() < l.max() / ARCSEC + 1


def test_a_line_of_the_electric_field_lies_on_a_narrow_jet():
    """In a square with a jet of one pixel the line lies on the jet; one pixel of noise in
    a square of 25 gives none, and a square without emission neither."""
    ax, frame, l, m = _image(100, 100)
    q, u = np.zeros((100, 100)), np.zeros((100, 100))
    q[:, 47] = 1.0
    q[10, 10] = u[80, 80] = 1.0
    n_lines = style.draw_electric_field(ax, q, u, q + u > 0.5, frame, (1.8, 1.8))
    segments = np.array(ax.collections[0].get_segments()) / frame.factor / ARCSEC
    assert n_lines == len(segments) == 20  # 1.8 inches with a line each 0.09 inches
    np.testing.assert_allclose(segments.mean(axis=1)[:, 1], m[47] / ARCSEC, atol=1e-9)
    none = np.zeros((100, 100), dtype=bool)
    assert style.draw_electric_field(ax, q, u, none, frame, (1.8, 1.8)) == 0


@pytest.mark.parametrize("width", [0.4, 1.0, 1.5, 3.0])
@pytest.mark.parametrize(
    "l_edges", [(20.0, -20.0), (-253.0, -387.0), (5000.2, 5000.1), (0.3, -0.1)]
)
def test_the_offsets_of_an_image_have_short_round_numbers(width, l_edges):
    """A region that does not hold the centre of the image has offsets from its middle.
    The numbers never touch, and there are three of them if they have room."""
    n = 64
    l = np.linspace(*l_edges, n) * ARCSEC  # noqa: E741
    m = np.linspace(-20.0, 30.0, n) * ARCSEC
    frame = style.sky_frame(l, m)
    has_centre = l_edges[0] * l_edges[1] < 0
    middle = (0.5 * sum(l_edges) * ARCSEC, 5.0 * ARCSEC)
    assert frame.origin == ((0.0, 0.0) if has_centre else pytest.approx(middle))
    figure, axes = style.page_figure(2.0)
    ax = axes[0, 0]
    ax.set_position([0.3, 0.3, width / style.FIGURE_WIDTH, 0.65])
    figure.set_layout_engine("none")
    plane = np.zeros((n, n))
    # An aspect with which the image fills the axes.
    aspect = abs(l_edges[0] - l_edges[1]) / 50.0 * 1.4 / width
    scale = style.color_scale(plane)
    style.draw_image(ax, plane, frame, scale, (width, 1.4), aspect)
    style.label_sky_axes(axes, frame, (width, 1.4))
    of_the_middle = "" if has_centre else " of the middle"
    assert of_the_middle in " ".join(ax.get_xlabel().split())
    ticks = ax.get_xticks()
    assert len(ticks) >= (3 if width >= 1.5 else 1)
    problems = [text for text in text_problems(figure) if "only the number" not in text]
    assert problems == []


def test_numbers_of_an_axis_that_touch_are_a_problem():
    """The offsets -260, -280, ... of a region far away from the centre in 1.5 inches."""
    figure, axes = style.page_figure(1.5, 1, 3)
    for ax in axes[0]:
        ax.set_xlim(-253, -387)
        ax.set_xticks(np.arange(-380, -250, 20))
    assert any("no space between" in text for text in text_problems(figure))
    for ax in axes[0]:
        ax.set_xticks([-360, -320, -280])
    assert text_problems(figure) == []


@pytest.mark.parametrize(
    "part, unit, text",
    [
        (0.0054, "%", "0.54 %"),
        (1.7, "%", "170 %"),
        (0.0, "%", "0 %"),
        (np.nan, "%", "nan %"),
        (3.1e-6, "10⁻⁶", "3.1 × 10⁻⁶"),
        # Two digits, also if the second one is 0.
        (0.01047, "%", "1.0 %"),
        (0.0996, "%", "10 %"),
        (1.0, "%", "100 %"),
        (9e-5, "%", "0.0090 %"),
        (9e-6, "10⁻⁶", "9.0 × 10⁻⁶"),
        (2.8e-7, "10⁻⁶", "0.28 × 10⁻⁶"),
        (5e-9, "10⁻⁹", "5.0 × 10⁻⁹"),
    ],
)
def test_a_part_of_a_whole_in_words(part, unit, text):
    factor, name = style.part_unit(part)
    assert name == unit
    assert factor == pytest.approx({"%": 1e2, "10⁻⁶": 1e6, "10⁻⁹": 1e9}[unit])
    assert style.part_text(part).replace("\N{NO-BREAK SPACE}", " ") == text


def test_a_source_that_is_smaller_than_a_dot_gets_a_larger_one():
    """A beam of 3 pixels in an image of 3000 pixels that is 2 inches wide has 0.4 dots."""
    frame = style.sky_frame(-np.arange(3000) * ARCSEC, np.arange(3000) * ARCSEC)
    beam = np.array([3 * ARCSEC, 2 * ARCSEC, 0.0])
    assert style.dots_per_inch(beam, frame, 2.0) < style.FIGURE_DPI / 2
    for other in (None, [np.nan] * 3, 10 * beam):
        assert style.dots_per_inch(other, frame, 2.0) == style.FIGURE_DPI
    plane = np.zeros((3000, 3000))
    plane[1234, 567] = -2.0
    drawn, block = style.reduce_plane(plane, 2.0, 2.0, 80.0)
    assert (block, drawn.shape) == (19, (157, 157)) and drawn.min() == -2.0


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
        ((100, 100), 4, (2, 2, 1.0)),
        ((100, 100), 3, (1, 3, 1.0)),
        ((300, 100), 4, (4, 1, 1.0)),
        ((302, 100), 4, (4, 1, 1.0)),  # and not "1 times as long"
        ((450, 100), 4, (4, 1, 1.5)),
        ((100, 2000), 2, (1, 2, 0.5)),
        ((2000, 100), 1, (1, 1, 2.0)),
    ],
)
def test_layout_of_images(shape, n_panels, expected):
    """An image that is more than three times longer than wide is stretched, by at most
    two."""
    frame = style.sky_frame(-np.arange(shape[0]) * ARCSEC, np.arange(shape[1]) * ARCSEC)
    n_rows, n_columns, width, height, aspect = style.image_layout(n_panels, frame)
    assert (n_rows, n_columns, aspect) == pytest.approx(expected)
    assert aspect == pytest.approx(shape[0] / shape[1] * height / width)
    assert n_columns * width < style.FIGURE_WIDTH and 0.2 < height < 5
    # The same in a box of another size.
    wide, high, of_box = style.size_in_box(frame, 1.5, 1.5)
    assert of_box == aspect and max(wide, high) == pytest.approx(1.5)
    assert wide / high == pytest.approx(width / height)
    # None is higher than allowed.
    lower = style.image_layout(n_panels, frame, tallest=1.2)
    assert lower[3] == pytest.approx(min(1.2, height)) and lower[4] == aspect
    assert (style.stretch_text(frame) == "") == (aspect == 1.0)
    with pytest.raises(ValueError, match="two pixels"):
        style.sky_frame([0.0], [0.0, 1.0])


def test_numbers_and_places_in_words():
    assert style.count_text(1, "channels") == "1 channel"
    assert style.count_text(30, "channels") == "30 channels"
    assert [style.count_text(n, "") for n in (9999, 35207)] == ["9999", "35,207"]
    minus, times = "\N{MINUS SIGN}", "\N{MULTIPLICATION SIGN}"
    assert style.number_text(12350.0) == "12,350"
    assert style.number_text(-2.5e-12) == f"{minus}2.5e{minus}12"
    # A limit is never rounded up.
    assert [style.limit_text(value) for value in (1.23456, 0.0123476, 98765.4)] == [
        "1.234",
        "0.01234",
        "98,760",
    ]
    assert [style.power_text(value) for value in (0, 300, 1e-4, 3e5, -1e6)] == [
        "0",
        "300",
        "10\N{SUPERSCRIPT MINUS}\N{SUPERSCRIPT FOUR}",
        f"3 {times} 10\N{SUPERSCRIPT FIVE}",
        f"{minus}10\N{SUPERSCRIPT SIX}",
    ]
    assert style.place_text(0.0, 0.0) == "at the centre"
    assert style.place_text(*np.array([4 * ARCSEC, -12.5 * ARCSEC])) == (
        "4 arcsec east and 12.5 arcsec south of the centre"
    )
    assert style.place_text(-600 * ARCSEC, 0.0) == "10 arcmin west of the centre"
    # The rounding of 0 is no offset.
    assert style.place_text(-600 * ARCSEC, 6e-22) == "10 arcmin west of the centre"
    assert style.place_text(1e-20, -1e-19) == "at the centre"
    offsets = np.arange(-600, 600) * ARCSEC  # an image with axes in arcmin
    frame = style.sky_frame(-offsets, offsets)
    text = style.place_text(0.0, 30 * ARCSEC, frame)
    assert text == "0.5 arcmin north of the centre"
    frame = style.sky_frame(-np.arange(1000) * ARCSEC, np.arange(100) * ARCSEC)
    assert style.stretch_text(frame) == (
        "Stretched: one arcmin to the north is drawn 2 times as long as one to the east."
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


@pytest.mark.parametrize(
    "limits, labels",
    [
        ((0.5, 2e4), ["1", "10", "100", "1000", "10,000"]),
        ((0.5, 2e6), ["1", "100", "10⁴", "10⁶"]),
        ((5e-6, 20), ["10⁻⁴", "10⁻²", "1"]),
    ],
)
def test_powers_at_a_logarithmic_axis_are_written_alike(limits, labels):
    _, axes = style.page_figure(2.0)
    axes[0, 0].set_ylim(*limits)
    style.logarithmic_axis(axes[0, 0])
    assert [text.get_text() for text in axes[0, 0].get_yticklabels()] == labels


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


def _readable_figure():
    figure, axes = style.page_figure(2.0, 1, 2)
    for ax in axes[0]:
        ax.plot([0, 1], [0, 1])
        ax.set_ylabel("Noise (mJy)")
    style.finish_figure(figure, "A figure", "that can be read")
    assert text_problems(figure) == []
    return figure, axes[0]


def test_figures_that_cannot_be_read_are_found():
    """The check that each test of a report applies to its figures finds what it is for."""
    figure, (first, second) = _readable_figure()
    texts = [
        figure.text(0.95, 0.5, "a text that ends outside"),
        figure.text(0.55, 0.5, "on a panel"),
        *(first.text(0.5, 0.5, text) for text in ("one", "two")),
        first.text(0.2, 0.7, "for ants", fontsize=5),
        first.text(0.97, 0.3, "half of it", clip_on=True),
    ]
    second.set_yticks([0.0, 0.5])
    first.yaxis.set_major_formatter(lambda value, _: "7")
    problems = "\n".join(text_problems(figure))
    for text in (
        "'a text that ends outside' leaves the canvas",
        "'on a panel' runs into another panel",
        "'one' overlaps 'two'",
        "'for ants' has letters of 5.0 points",
        "'half of it' is cut at the edge of its panel",
        "has only the numbers ['0.0', '0.5']",
        "repeats a number",
    ):
        assert text in problems, text
    for text in texts:
        text.remove()
    first.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter(useOffset=True))
    first.set_ylim(1e6, 1e6 + 1e-3)
    second.set_yticks([0.0, 0.5, 1.0])
    (problem,) = text_problems(figure)
    assert "beside it" in problem


@pytest.mark.parametrize(
    "ticks, labels, problem",
    [
        ([0.0, 0.5], ["0 mJy", "0.5 mJy"], "has only the numbers"),
        ([0.2, 0.3, 0.4], ["0.3 mJy"] * 3, "repeats a number"),
        ([0.1, 1.0], [r"$\mathdefault{10^{-1}}$", r"$10^{0}$"], "has only the numbers"),
        ([0.2, 1.0], ["2 \N{MULTIPLICATION SIGN} 10⁻¹", "1"], "has only the numbers"),
        ([0.0, 0.5, 1.0], [""] * 3, "has no numbers"),
        ([0.0, 0.5, 1.0], ["0 %", "50 %", "100 %"], None),
        ([0.0, 1.0], ["8 to 9 May", "antenna 2"], None),
    ],
)
def test_numbers_of_an_axis_are_seen_with_their_unit_and_power(ticks, labels, problem):
    figure, (_, second) = _readable_figure()
    second.set_yticks(ticks, labels)
    found = text_problems(figure)
    assert len(found) == (problem is not None)
    assert all(problem in text for text in found)


def test_what_a_reader_does_not_miss_is_no_problem():
    """A transparent text over another one, and numbers at the panel that shares the
    axis."""
    figure, (first, second) = _readable_figure()
    first.text(0.5, 0.5, "seen")
    first.text(0.5, 0.5, "not seen", alpha=0.0)
    second.sharey(first)
    second.tick_params(labelleft=False)
    assert text_problems(figure) == []


def test_the_settings_of_a_session_do_not_change_a_figure():
    """With a dark style and large letters a figure has its own look, and the session gets
    its settings back."""
    import matplotlib.style
    from matplotlib import rcParams

    @style.in_report_style
    def draw():
        figure, axes = style.page_figure(1.5)
        axes[0, 0].plot([0, 1], [0, 1], label="line")
        axes[0, 0].legend()
        axes[0, 0].text(0.5, 0.2, "a text")
        return figure

    def look(figure):
        (ax,) = figure.axes
        (line,) = ax.lines
        return {
            "colors": [figure.get_facecolor(), ax.get_facecolor(), line.get_color()],
            "line": line.get_linewidth(),
            "legend": ax.get_legend().get_texts()[0].get_fontsize(),
            "text": (ax.texts[0].get_color(), ax.texts[0].get_fontsize()),
            "frame": ax.spines["left"].get_linewidth(),
        }

    expected = look(draw())
    assert expected["text"] == (style.INK, style.TEXT_SIZE)
    settings = {"font.size": 16, "lines.linewidth": 5, "axes.linewidth": 3}
    with matplotlib.style.context(["dark_background", settings]):
        assert look(draw()) == expected
        assert (rcParams["figure.facecolor"], rcParams["font.size"]) == ("black", 16)
