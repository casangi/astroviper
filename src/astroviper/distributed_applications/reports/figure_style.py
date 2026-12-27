"""The look of the figures of the reports: their size, texts, colors and image axes.

A figure of a report is also a picture for a memo or a web page, so it has to be
understood without the report around it. Every figure function
(:mod:`astroviper.distributed_applications.reports.report_plots`,
:mod:`astroviper.distributed_applications.reports.resource_plots`) takes from here:

- the settings of matplotlib, which are not those of the session (:func:`in_report_style`);
- the size: :data:`FIGURE_WIDTH` inches wide, the width of the text of a page, with
  text of :data:`TEXT_SIZE` points (:func:`page_figure`);
- the title above the panels, and below them the legend and the line that says what
  lines, contours and marks mean (:func:`finish_figure`). They are wrapped to the width
  of the figure, which grows in height by the room they take;
- the colors: images in :data:`SEQUENTIAL_MAP`, signed images in :data:`SIGNED_MAP`
  about 0, lines of :func:`line_style`, which differ in marker and dash and not only in
  color. Each color has a contrast of at least 3 to 1 to the white background, also as
  a reader with deuteranopia or protanopia sees it;
- the axes of an image: offsets to the east (left) and to the north (up) in a unit that
  suits the image (:func:`sky_frame`, :func:`draw_image`), the restoring beam
  (:func:`draw_beam`), color bars with round numbers (:func:`color_scale`,
  :func:`add_color_bar`);
- the numbers at the axes of a plot: round, at least three, with a prefix of the unit
  instead of a factor beside the axis (:func:`linear_axis`, :func:`logarithmic_axis`,
  :func:`count_axis`, :func:`frequency_axis`).

The figures are made without pyplot, so that a report can draw and close them in any
process.
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

__all__ = [
    "COLORS",
    "DISTANCE_OF_FIELD_LINES",
    "FIGURE_DPI",
    "FIGURE_WIDTH",
    "GRID",
    "INK",
    "LOWEST_BAR",
    "MUTED",
    "SEQUENTIAL_MAP",
    "SIGNED_MAP",
    "STOKES_STYLES",
    "CalculatedPlane",
    "SkyFrame",
    "TEXT_SIZE",
    "TITLE_SIZE",
    "add_color_bar",
    "angle_unit",
    "beam_text",
    "brightness_text",
    "brightness_unit",
    "color_scale",
    "columns_in_one_unit",
    "count_axis",
    "count_text",
    "dots_per_inch",
    "draw_beam",
    "draw_electric_field",
    "draw_image",
    "duration_text",
    "finish_figure",
    "frequency_axis",
    "has_bar_below",
    "image_layout",
    "image_title",
    "image_titles",
    "in_report_style",
    "keep_on_page",
    "keep_together",
    "label_sky_axes",
    "label_width",
    "limit_text",
    "line_style",
    "linear_axis",
    "logarithmic_axis",
    "longest_word_width",
    "number_text",
    "offset_text",
    "page_figure",
    "panel_title",
    "part_text",
    "part_unit",
    "place_text",
    "plane_in_memory",
    "plate",
    "power_text",
    "reduce_plane",
    "round_numbers",
    "rows_of",
    "show_region",
    "size_in_box",
    "sky_frame",
    "stokes_style",
    "stretch_text",
    "style_axes",
    "text_width",
    "value_unit",
    "wrap_text",
]

FIGURE_WIDTH = 7.0  # inches
FIGURE_DPI = 200  # pixels per inch of the images and of the PNG files
TEXT_SIZE = 8.0  # points
TITLE_SIZE = 9.0  # points
DISTANCE_OF_FIELD_LINES = 0.09  # inches between the lines of draw_electric_field
LOWEST_BAR = 0.6  # inches: a color bar beside a lower image has no room for its numbers
# Units of a duration: their names, seconds, and the smallest number that is written in
# them.
_DURATIONS = (
    ("years", 365.25 * 86400.0, 2.0),
    ("days", 86400.0, 2.0),
    ("hours", 3600.0, 1.0),
    ("minutes", 60.0, 1.0),
    ("seconds", 1.0, 0.0),
)

SEQUENTIAL_MAP = "inferno"
SIGNED_MAP = "RdBu_r"

INK = "#1f2328"
MUTED = "#57606a"
GRID = {"color": "#d0d7de", "linewidth": 0.5}
# The hues of Okabe and Ito, with the light ones darkened to a contrast of 3 to 1, and a
# dark grey.
COLORS = ("#0072B2", "#B26B00", "#008060", "#A8447F", "#D55E00", "#3B4048")
_MARKERS = ("o", "s", "^", "D", "v", "P")
_DASHES = ("-", (0, (5, 1.5)), (0, (1.5, 1)), (0, (6, 1.5, 1.5, 1.5)), "--", ":")
# A Stokes plane has the same look in every figure.
STOKES_STYLES = {
    stokes: {"color": color, "marker": marker, "linestyle": dash}
    for stokes, color, marker, dash in zip(
        "IQUV", COLORS, _MARKERS, _DASHES, strict=False
    )
}

# What the figures take from the settings of matplotlib besides its defaults: the sizes and
# colors that it reads when it makes the axes and the texts.
_SETTINGS = {
    "font.size": TEXT_SIZE,
    "axes.labelsize": TEXT_SIZE,
    "axes.titlepad": 3.0,
    "axes.labelpad": 2.0,
    "axes.linewidth": 0.6,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
}

# An image that is more than _LONG times longer in one direction than in the other is
# stretched in the shorter one, by at most _MOST_STRETCH.
_LONG = 3.0
_MOST_STRETCH = 2.0
# Inches between the edge of the figure and its texts, and between its blocks of text.
_EDGE = 0.08
_GAP = 0.05
_LINE_SPACING = 1.25
# The spaces at which no line ends.
_TOGETHER = re.compile(r"(?<=Stokes) (?=[IQUV]\b)|(?<=\d) (?=[×±])|(?<=[×±]) (?=\S)")
# Inches of a beam that is still seen beside an image.
_SMALLEST_BEAM = 0.025
# The least width of the linear part of an asinh scale, as a part of its end.
_FAINTEST_PART = 1e-6

RADIANS_TO_DEGREES = 180.0 / np.pi
# Units of an angle: number in a radian, and the smallest number that a field and a beam
# have in it.
_ANGLE_UNITS = (
    ("arcmin", RADIANS_TO_DEGREES * 60.0, 3.0, 5.0),
    ("arcsec", RADIANS_TO_DEGREES * 3600.0, 0.5, 0.05),
    ("milliarcsec", RADIANS_TO_DEGREES * 3600.0e3, 0.5, 0.05),
    ("microarcsec", RADIANS_TO_DEGREES * 3600.0e6, 0.0, 0.0),
)
_SUPERSCRIPTS = str.maketrans(
    "-0123456789",
    "\N{SUPERSCRIPT MINUS}\N{SUPERSCRIPT ZERO}\N{SUPERSCRIPT ONE}\N{SUPERSCRIPT TWO}"
    "\N{SUPERSCRIPT THREE}\N{SUPERSCRIPT FOUR}\N{SUPERSCRIPT FIVE}\N{SUPERSCRIPT SIX}"
    "\N{SUPERSCRIPT SEVEN}\N{SUPERSCRIPT EIGHT}\N{SUPERSCRIPT NINE}",
)
_PREFIXES = (
    ("G", 1e-9),
    ("M", 1e-6),
    ("k", 1e-3),
    ("", 1.0),
    ("m", 1e3),
    ("\N{MICRO SIGN}", 1e6),
    ("n", 1e9),
    ("p", 1e12),
    ("f", 1e15),
)


def line_style(index):
    """Color, marker and dash of the line number ``index`` of a figure.

    Parameters
    ----------
    index : int
    """
    return {
        "color": COLORS[index % len(COLORS)],
        "marker": _MARKERS[index % len(_MARKERS)],
        "linestyle": _DASHES[index % len(_DASHES)],
    }


def stokes_style(stokes, index=0):
    """The style of a Stokes plane, or :func:`line_style` for another label.

    Parameters
    ----------
    stokes : str
    index : int, optional
    """
    return dict(STOKES_STYLES.get(str(stokes), line_style(index)))


def number_text(value, digits=4, all_digits=False):
    """A number with ``digits`` digits and a minus sign, from 10,000 on with commas; one
    below 0.0001 or from a million on as ``2.5e-12``.

    Parameters
    ----------
    value : float
    digits : int, optional
    all_digits : bool, optional
        Keep the zeros at the end, as in ``"1.0"`` beside ``"1.5"``: by default a reader does
        not see how exact a number is.
    """
    value = float(value)
    form = f"#.{digits}g" if all_digits and value else f".{digits}g"
    text = f"{value:{form}}".removesuffix(".")
    if 1e4 <= abs(float(text)) < 1e6:
        text = f"{float(text):,.0f}"
    elif "e+0" in text and abs(float(text)) < 1e4:
        text = f"{float(text):.0f}"
    return text.replace("-", "\N{MINUS SIGN}")


def limit_text(value, digits=4):
    """A positive number that another one must not exceed, as :func:`number_text` but
    rounded down.

    Parameters
    ----------
    value : float
    digits : int, optional
    """
    step = 10.0 ** (math.floor(math.log10(value)) - digits + 1)
    return number_text(math.floor(value / step) * step, digits)


def count_text(n, nouns):
    """``"1 channel"``, ``"20,480 pixels"``: a count with its noun, given as the
    plural.

    Parameters
    ----------
    n : int or str
    nouns : str
        ``""`` for the number alone.
    """
    number = f"{n:,}" if isinstance(n, (int, np.integer)) and n >= 10_000 else str(n)
    return f"{number} {nouns[:-1] if number == '1' else nouns}".rstrip()


def pixels_text(source):
    """The pixels of a plane that count in its statistics, in words.

    Parameters
    ----------
    source : str or None
        As ``"PRIMARY_BEAM >= 0.05"``, the attributes ``pixels_source`` and ``mask_source`` of
        :func:`~astroviper.processing_functions.image_analysis.plane_statistics.calculate_plane_statistics`;
        ``None`` for all pixels.
    """
    if source is None:
        return "all pixels"
    return f"the pixels where the primary beam is at least {source.split()[-1]}"


def duration_text(seconds):
    """``"30 seconds"``, ``"22.3 minutes"``, ``"6.04 hours"``, ``"12.5 days"`` or ``"5.31
    years"``.

    Parameters
    ----------
    seconds : float
    """
    unit, length = next(
        (unit, length)
        for unit, length, fewest in _DURATIONS
        if seconds >= fewest * length
    )
    return count_text(number_text(seconds / length, 3), unit)


def power_text(value, plain=(1e-3, 1e5), digits=3):
    """A round number for an axis: as :func:`number_text`, but below the first and from the
    second value of ``plain`` on ``digits`` digits and a power of ten.

    Parameters
    ----------
    value : float
    plain : tuple of float, optional
    digits : int, optional
    """
    value = float(value)
    if value == 0 or plain[0] <= abs(value) < plain[1]:
        return number_text(value)
    number, exponent = f"{value:.{digits - 1}e}".split("e")
    number = number_text(number, digits)
    power = "10" + str(int(exponent)).translate(_SUPERSCRIPTS)
    if number.lstrip("\N{MINUS SIGN}") == "1":
        return number.replace("1", power)
    return f"{number} \N{MULTIPLICATION SIGN} {power}"


# --------------------------------------------------------------------------------------
# The figure and its texts
# --------------------------------------------------------------------------------------


def in_report_style(function):
    """Let a function draw with the settings of matplotlib that the figures need.

    A session may have others, such as a dark style or larger letters. They would show in
    all that a function does not set itself; and matplotlib reads most of them when a line
    or a text is made, not when the figure is.

    Parameters
    ----------
    function : callable
        A function that makes a figure, or a method.

    Returns
    -------
    callable
        The same function; the settings of the session are back when it returns.
    """

    @functools.wraps(function)
    def with_settings(*args, **kwargs):
        from matplotlib import style

        with style.context(["default", _SETTINGS]):
            return function(*args, **kwargs)

    return with_settings


def text_width(text, size=TEXT_SIZE, weight="normal"):
    """The width of one line of text in inches.

    Parameters
    ----------
    text : str
    size : float, optional
        In points.
    weight : str, optional
    """
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import text_to_path

    width, _, _ = text_to_path.get_text_width_height_descent(
        text, FontProperties(size=size, weight=weight), ismath=False
    )
    return width / 72.0


def keep_together(text):
    """``text`` with no-break spaces inside of "Stokes I", "3 × 4" and "1.2 ± 0.1": a line
    does not end there.

    Parameters
    ----------
    text : str
    """
    return _TOGETHER.sub("\N{NO-BREAK SPACE}", str(text))


def longest_word_width(text, size=TEXT_SIZE, weight="normal"):
    """The width in inches of the longest part of ``text`` in which :func:`wrap_text` begins
    a new line only if it must.

    Parameters
    ----------
    text : str
    size : float, optional
        In points.
    weight : str, optional
    """
    words = set(re.split("[ \n]", keep_together(text)))
    return max(text_width(word, size, weight) for word in words)


def wrap_text(text, width, size=TEXT_SIZE, weight="normal"):
    """``text`` with line breaks, so that each line fits into ``width`` inches.

    A line is broken at a space, but inside of what :func:`keep_together` joins, and inside
    of a word (the path of a file, for example), only if they alone are too long.

    Parameters
    ----------
    text : str
    width : float
    size : float, optional
        In points.
    weight : str, optional
    """

    def fits(line):
        # A renderer moves the letters to its dots, which makes a line up to 4 % longer.
        return 1.04 * text_width(line, size, weight) <= width

    lines = []
    for paragraph in keep_together(text).split("\n"):
        line = ""
        for word in paragraph.split(" "):
            joined = f"{line} {word}" if line else word
            if fits(joined):
                line = joined
                continue
            if line:
                lines.append(line)
            while not fits(word) and len(word) > 1:
                n = next(
                    n for n in range(len(word) - 1, 0, -1) if n == 1 or fits(word[:n])
                )
                space = word.rfind("\N{NO-BREAK SPACE}", 1, n + 1)
                lines.append(word[:space] if space > 0 else word[:n])
                word = word[space + 1 :] if space > 0 else word[n:]
            line = word
        lines.append(line)
    return "\n".join(lines).replace("\N{NO-BREAK SPACE}", " ")


@in_report_style
def page_figure(height, n_rows=1, n_columns=1, mosaic=None, compress=False, **subplots):
    """A figure of the width of a page with a grid of axes, for a function that draws
    :func:`in_report_style`.

    Parameters
    ----------
    height : float
        Height of the panels in inches, without the title, the legend and the
        explanation (:func:`finish_figure`).
    n_rows, n_columns : int, optional
    mosaic : list of list of str, optional
        Names of the axes on a grid, for axes that span several of its cells
        (:meth:`matplotlib.figure.Figure.subplot_mosaic`), instead of ``n_rows`` and
        ``n_columns``.
    compress : bool, optional
        Move panels with a fixed aspect ratio (images) together.
    **subplots
        For :meth:`matplotlib.figure.Figure.subplots` or ``subplot_mosaic``.

    Returns
    -------
    figure : matplotlib.figure.Figure
    axes : numpy.ndarray of matplotlib.axes.Axes, [n_rows, n_columns], or dict
        The dict has the names of ``mosaic``.
    """
    from matplotlib.figure import Figure

    figure = Figure(
        figsize=(FIGURE_WIDTH, height),
        facecolor="white",
        layout="compressed" if compress else "constrained",
    )
    figure.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.03, hspace=0.03)
    if mosaic is None:
        axes = figure.subplots(n_rows, n_columns, squeeze=False, **subplots)
        drawn = axes.flat
    else:
        axes = figure.subplot_mosaic(mosaic, **subplots)
        drawn = axes.values()
    for ax in drawn:
        style_axes(ax)
        linear_axis(ax, "x")
        linear_axis(ax, "y")
    return figure, axes


def style_axes(ax):
    """Give the ticks of ``ax`` the size of the texts. They are made when they are drawn,
    so they do not see the sizes that :func:`page_figure` sets.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Changed in place.
    """
    ax.tick_params(
        which="both",
        labelsize=TEXT_SIZE,
        width=0.6,
        pad=2.0,
        color=INK,
        labelcolor=INK,
    )
    ax.tick_params(which="major", length=2.5)
    ax.tick_params(which="minor", length=1.5)
    for axis in (ax.xaxis, ax.yaxis):
        axis.get_offset_text().set_size(TEXT_SIZE)


def panel_title(ax, text, width=None, weight="normal", pad=None):
    """Write the title of one panel; ``width`` inches wrap it.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Changed in place.
    text : str
    width : float, optional
    weight : str, optional
    pad : float, optional
        Points between the panel and the title.
    """
    if width is not None:
        text = wrap_text(text, width, weight=weight)
    ax.set_title(text, fontsize=TEXT_SIZE, fontweight=weight, pad=pad)


def image_title(ax, text, width):
    """Write the title of an image of ``width`` inches that has its color bar at its side,
    as :func:`image_titles`."""
    image_titles([ax], [text], width, beside=0.6)


def image_titles(axes, texts, width, beside=0.0, weight="normal"):
    """Write the titles of images beside each other. If one of them is wider than its
    image, all stand above the highest numbers of the axes and of the color bar.

    Parameters
    ----------
    axes : sequence of matplotlib.axes.Axes
        Changed in place.
    texts : sequence of str
        Those without an axes are left out.
    width : float
        Of an image in inches.
    beside : float, optional
        Inches beside an image that its title may take, too.
    weight : str, optional
    """
    room = max(width + beside, 0.9)
    lines = [
        line
        for text in texts
        for line in wrap_text(text, room, weight=weight).split("\n")
    ]
    is_wide = max(text_width(line, weight=weight) for line in lines) > width + 0.05
    for ax, text in zip(axes, texts, strict=False):
        panel_title(ax, text, room, weight, pad=TEXT_SIZE if is_wide else None)


def finish_figure(figure, title, subtitle=None, explanation=None, handles=None):
    """Write the title above the panels, and the legend and the explanation below them.

    The figure gets higher by the room of these texts, so that the panels keep their
    size.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        From :func:`page_figure`, changed in place.
    title : str
        What the figure shows.
    subtitle : str, optional
        What it was made from: Stokes parameter, channel or frequency, beam.
    explanation : str, optional
        What the lines, contours and marks mean.
    handles : list of matplotlib.artist.Artist, optional
        The entries of the legend of the whole figure.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    renderer = FigureCanvasAgg(figure).get_renderer()
    width, height = figure.get_size_inches()
    if any(ax.get_aspect() != "auto" for ax in figure.axes):
        height = min(height, _height_of_the_panels(figure, renderer))
        figure.set_size_inches(width, height)
    room = width - 2 * _EDGE
    options = {"ha": "left", "va": "top", "linespacing": _LINE_SPACING, "color": INK}

    def inches(artist):
        return artist.get_window_extent(renderer).height / figure.dpi

    above = [
        figure.suptitle(
            wrap_text(title, room, TITLE_SIZE, "bold"),
            x=_EDGE / width,
            y=1.0,
            fontsize=TITLE_SIZE,
            fontweight="bold",
            **options,
        )
    ]
    if subtitle:
        text = wrap_text(subtitle, room)
        above.append(figure.text(0.0, 1.0, text, fontsize=TEXT_SIZE, **options))
    below = []
    if handles:
        below.append(_figure_legend(figure, handles, room, renderer))
    if explanation:
        text = wrap_text(explanation, room)
        below.append(figure.text(0.0, 0.0, text, fontsize=TEXT_SIZE, **options))
    height_above, height_below = (
        sum(inches(artist) + _GAP for artist in artists) + (_EDGE if artists else 0.0)
        for artists in (above, below)
    )
    total = height_above + height + height_below
    figure.set_size_inches(width, total)
    figure.get_layout_engine().set(
        rect=(0.0, height_below / total, 1.0, height / total)
    )
    for top, artists in ((total - _EDGE, above), (height_below - _GAP, below)):
        for artist in artists:
            _place_top(artist, _EDGE / width, top / total)
            top -= inches(artist) + _GAP


def _height_of_the_panels(figure, renderer):
    """Inches that the panels take. Images that fill the width of the figure may be lower
    than the room that they were given."""
    figure.get_layout_engine().execute(figure)
    for _ in range(2):  # a label with more lines can make the images smaller again
        if not _break_labels_of_images(figure):
            break
        figure.get_layout_engine().execute(figure)
    boxes = [ax.get_tightbbox(renderer) for ax in figure.axes if ax.get_visible()]
    top, bottom = max(box.y1 for box in boxes), min(box.y0 for box in boxes)
    return (top - bottom) / figure.dpi + 0.06  # the h_pad of page_figure on both sides


def _break_labels_of_images(figure):
    """Break the labels of the axes of images that the layout made smaller than planned:
    labels of images beside or below each other must not touch. Returns whether one was
    changed."""
    width, height = figure.get_size_inches()
    is_changed = False
    for ax in figure.axes:
        if ax.get_aspect() == "auto":
            continue
        ax.apply_aspect()
        box = ax.get_position()
        for axis, room in (
            (ax.xaxis, label_width(box.width * width)),
            (ax.yaxis, _label_height(box.height * height)),
        ):
            old = axis.get_label_text()
            new = wrap_text(old.replace("\n", " "), room)
            is_changed |= new != old
            axis.set_label_text(new)
    return is_changed


def keep_on_page(figure, texts):
    """Move annotations of a finished figure to the left that go over its right edge.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
    texts : list of matplotlib.text.Annotation
        Changed in place.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    renderer = FigureCanvasAgg(figure).get_renderer()
    figure.get_layout_engine().execute(figure)
    right = figure.bbox.width - _EDGE * figure.dpi
    for text in texts:
        over = text.get_window_extent(renderer).x1 - right
        if over > 0:
            x, y = text.xyann
            text.xyann = (x - over * 72.0 / figure.dpi, y)


def _place_top(artist, left, top):
    """Move a text or a legend of a figure: its upper left corner, in figure units."""
    if hasattr(artist, "set_bbox_to_anchor"):
        artist.set_bbox_to_anchor((0.5, top))
    else:
        artist.set_position((left, top))


def _figure_legend(figure, handles, room, renderer):
    """The legend of a figure, with as many columns as fit into ``room`` inches."""
    labels = [wrap_text(handle.get_label(), room - 0.6) for handle in handles]
    for n_columns in range(len(handles), 0, -1):
        legend = figure.legend(
            handles=handles,
            labels=labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.5),
            ncols=n_columns,
            fontsize=TEXT_SIZE,
            frameon=False,
            borderpad=0.0,
            borderaxespad=0.0,
            handlelength=2.6,
            handletextpad=0.5,
            columnspacing=1.4,
            labelspacing=0.3,
        )
        width = legend.get_window_extent(renderer).width / figure.dpi
        if width <= room or n_columns == 1:
            return legend
        legend.remove()
    return None


def plate(ax, text, x=0.03, y=0.97, ha="left", va="top"):
    """Write ``text`` over the image of ``ax``, on a plate that keeps it readable.

    ``x`` and ``y`` are in units of the axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Changed in place.
    text : str
    x, y : float, optional
    ha, va : str, optional
        What of the text is at this place, as in matplotlib.
    """
    return ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=TEXT_SIZE,
        color=INK,
        bbox={
            "boxstyle": "round,pad=0.2",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.85,
        },
    )


# --------------------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------------------


def brightness_unit(largest, unit="Jy/beam"):
    """The unit in which a brightness has a short number.

    Parameters
    ----------
    largest : float
        The largest absolute value, in ``unit``.
    unit : str, optional
        ``"Jy"`` or a quotient with it, as ``"Jy/beam"``, also times Hz
        (``"Jy/beam.Hz"``). Another unit stays as it is.

    Returns
    -------
    factor : float
        Multiply a value in ``unit`` with it.
    name : str
        The unit for a label, as ``"mJy per beam"``.
    """
    unit = str(unit or "")
    name = unit.replace("/", " per ").replace(".", " \N{MULTIPLICATION SIGN} ")
    if not unit.startswith("Jy") or not np.isfinite(largest) or largest <= 0:
        return 1.0, name
    # 1 but for the rounding of a FFT in single precision is 1.
    prefix, factor = next(
        (entry for entry in _PREFIXES if largest * entry[1] >= 1.0 - 1e-6),
        _PREFIXES[-1],
    )
    if factor < 1.0 and name.endswith(" Hz"):  # the integral over a line
        return factor, f"{name[:-2]}{prefix}Hz"
    return factor, prefix + name


def brightness_text(value, unit="Jy/beam", digits=3):
    """A brightness, or a flux with ``"Jy"``, in words: ``"12.8 mJy per beam"``.

    Parameters
    ----------
    value : float
    unit : {"Jy/beam", "Jy"}, optional
    digits : int, optional
    """
    factor, name = brightness_unit(abs(value), unit)
    return f"{number_text(value * factor, digits)} {name}"


def columns_in_one_unit(columns, unit="Jy/beam"):
    """Columns of a table that hold the same quantity, in a unit in which their numbers can
    be compared.

    It is the unit of the largest value (:func:`brightness_unit`), or a smaller one in which
    no value is below 0.1, but none in which the largest value has more than four digits
    before the point. The columns whose values are all more than 100,000 times smaller than
    the largest one get a unit of their own.

    Parameters
    ----------
    columns : dict of str to array_like
        The values of each column in ``unit``; NaN and infinite ones are left out of the
        choice.
    unit : str, optional
        As for :func:`brightness_unit`.

    Returns
    -------
    dict of str to numpy.ndarray
        The columns with the unit in their names, as ``"rms (mJy per beam)"``.
    """

    def unit_of(sizes):
        largest = sizes.max(initial=0.0)
        factor, name = brightness_unit(largest, unit)
        if not largest or sizes.min() * factor >= 0.1:
            return factor, name
        factors = [factor for _, factor in _PREFIXES]
        factor = next(x for x in (*factors, np.inf) if sizes.min() * x >= 0.1)
        if largest * factor >= 1e4:
            factor = next((x for x in factors[::-1] if largest * x < 1e4), factors[0])
        return brightness_unit(1.0 / factor, unit)  # that of a value which is 1 in it

    columns = {
        title: np.asarray(values, dtype=np.float64) for title, values in columns.items()
    }
    sizes = {
        title: np.abs(values[np.isfinite(values) & (values != 0)])
        for title, values in columns.items()
    }
    largest_of = {title: size.max(initial=0.0) for title, size in sizes.items()}
    units, left = {}, list(columns)
    while left:
        # A column of zeros goes with any other.
        limit = 1e-5 * max(largest_of[title] for title in left)
        together = [x for x in left if largest_of[x] >= limit or not largest_of[x]]
        found = unit_of(np.concatenate([sizes[title] for title in together]))
        units |= dict.fromkeys(together, found)
        left = [title for title in left if title not in units]
    return {
        f"{title} ({units[title][1]})" if units[title][1] else title: units[title][0]
        * values
        for title, values in columns.items()
    }


def part_unit(largest):
    """The unit in which a part of a whole has a short number.

    Parameters
    ----------
    largest : float
        The largest absolute value: a part, 1 for the whole.

    Returns
    -------
    factor : float
        Multiply a part with it.
    name : str
        ``"%"``, or for parts below 0.001 % a power of ten as ``"10⁻⁶"``, with which the
        number is from 0.1 to 100.
    """
    if not np.isfinite(largest) or largest <= 0 or largest >= 1e-5:
        return 1e2, "%"
    exponent = 3 * int(np.ceil((-np.log10(largest) - 1.0) / 3.0 - 1e-9))
    return 10.0**exponent, "10" + str(-exponent).translate(_SUPERSCRIPTS)


def part_text(part, digits=2):
    """A part of a whole in words, as ``"0.54 %"``, ``"1.0 %"`` or ``"3.1 × 10⁻⁶"``. Its
    spaces keep it on one line.

    Parameters
    ----------
    part : float
    digits : int, optional
    """
    factor, name = part_unit(abs(part))
    words = [number_text(part * factor, digits, all_digits=True), name]
    if name != "%":
        words.insert(1, "\N{MULTIPLICATION SIGN}")
    return "\N{NO-BREAK SPACE}".join(words)


def value_unit(values, unit):
    """The reference and the unit in which values have short numbers.

    Values that are almost equal against their distance from 0 (the frequencies of a
    narrow band, a map of the mean frequency of a line) are given as differences from a
    reference with few digits.

    Parameters
    ----------
    values : array_like
        In ``unit``; NaN and infinite values are left out.
    unit : str
        ``"Hz"``, a unit of :func:`brightness_unit` or another one.

    Returns
    -------
    reference : float
        In ``unit``; 0 for values that are not almost equal.
    factor : float
        ``(values - reference) * factor`` has short numbers.
    label : str
        For the end of the label of an axis or a color bar: ``" (mJy per beam)"`` or
        ``" - 230.55 GHz (MHz)"``.
    """
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    first, last = (values.min(), values.max()) if values.size else (0.0, 0.0)
    span, largest = last - first, max(abs(first), abs(last))
    frequency = str(unit) == "Hz"
    if not 0.0 < span < 0.01 * largest:
        if frequency:
            return 0.0, 1e-9, " (GHz)"
        factor, name = brightness_unit(largest, unit)
        return 0.0, factor, f" ({name})" if name else ""
    # A reference with only as many digits as the span needs.
    step = 10.0 ** np.floor(np.log10(span))
    reference = np.round(0.5 * (first + last) / step) * step
    if frequency:
        name, size = next(
            (name, size)
            for name, size in (("MHz", 1e6), ("kHz", 1e3), ("Hz", 1.0))
            if span >= 2.0 * size or size == 1.0
        )
        factor, scale, scale_name = 1.0 / size, 1e-9, " GHz"
    else:
        factor, name = brightness_unit(span, unit)
        scale, scale_name = brightness_unit(largest, unit)
        scale_name = f" {scale_name}" if scale_name else ""
    digits = max(0, -int(np.floor(np.log10(step * scale) + 1e-9)))
    text = f"{reference * scale:.{digits}f}".replace("-", "\N{MINUS SIGN}")
    label = f" \N{MINUS SIGN} {text}{scale_name}"
    return reference, factor, f"{label} ({name})" if name else label


def angle_unit(angle, beam=False):
    """The unit in which an angle has a short number.

    Parameters
    ----------
    angle : float
        Radians: the size of a field, or with ``beam`` the width of a beam.
    beam : bool, optional

    Returns
    -------
    name : str
    factor : float
        The number of the units in a radian.
    """
    return next(
        (name, factor)
        for name, factor, field_limit, beam_limit in _ANGLE_UNITS
        if abs(angle) * factor >= (beam_limit if beam else field_limit)
    )


def beam_text(beam):
    """The restoring beam in words.

    Parameters
    ----------
    beam : array_like, [3]
        Full widths at half maximum of the major and minor axis and the position angle
        from north through east, in radians.
    """
    major, minor, angle = (float(value) for value in beam)
    if not np.isfinite([major, minor, angle]).all():
        return "no beam was fitted"
    unit, factor = angle_unit(major, beam=True)
    degrees = round((angle * RADIANS_TO_DEGREES + 90.0) % 180.0 - 90.0) + 0
    long, short = (number_text(axis * factor, 3) for axis in (major, minor))
    # A line is not broken between a number and its unit.
    if long == short:
        return f"{long}\N{NO-BREAK SPACE}{unit}, round"
    size = f"{long} \N{MULTIPLICATION SIGN} {short} {unit}".replace(
        " ", "\N{NO-BREAK SPACE}"
    )
    turned = f"{degrees}\N{DEGREE SIGN}".replace("-", "\N{MINUS SIGN}")
    return f"{size}, position angle\N{NO-BREAK SPACE}{turned}"


def place_text(l, m, frame=None):  # noqa: E741
    """A place in an image in words, as ``"4 arcsec east and 12 arcsec south of the
    centre"``.

    Parameters
    ----------
    l, m : float
        Offsets from the centre to the east and to the north in radians.
    frame : SkyFrame, optional
        Of the image whose unit the offsets get. ``None`` (default): the unit in which
        they are short numbers.
    """
    text = offset_text(l, m, frame)
    return f"{text} of the centre" if text else "at the centre"


# An offset in radians that is the rounding of 0: far below the pixels of any image.
_NO_OFFSET = 1e-14


def offset_text(l, m, frame=None):  # noqa: E741
    """An offset on the sky in words, as ``"4 arcsec east and 12 arcsec south"``, with the
    arguments of :func:`place_text`; ``""`` for none.

    Parameters
    ----------
    l, m : float
    frame : SkyFrame, optional
    """
    unit, factor = angle_unit(max(abs(l), abs(m)), beam=True)
    if frame is not None:
        unit, factor = frame.unit, frame.factor
    return " and ".join(
        f"{number_text(abs(offset) * factor, 3)} {unit} {below if offset < 0 else above}"
        for offset, above, below in ((l, "east", "west"), (m, "north", "south"))
        if abs(offset) > _NO_OFFSET
    )


def stretch_text(frame):
    """The sentence for the subtitle on an image that is stretched along its shorter side
    (:func:`_image_aspect`), ``""`` for one that is not.

    Parameters
    ----------
    frame : SkyFrame
    """
    aspect = _image_aspect(frame)
    if aspect == 1.0:
        return ""
    longer, shorter = ("east", "north") if aspect < 1 else ("north", "east")
    return (
        f"Stretched: one {frame.unit} to the {longer} is drawn "
        f"{number_text(max(aspect, 1.0 / aspect), 2)} times as long as one to the "
        f"{shorter}."
    )


def frequency_axis(ax, frequency, n_ticks=5):
    """Label the x axis of ``ax`` for frequencies, and give their places on it.

    A band that is narrow against its frequency is drawn as the offset from a frequency
    that the label names, so that the numbers at the ticks stay short.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Changed in place.
    frequency : array_like
        Hz.
    n_ticks : int, optional
        At most about this many ticks.

    Returns
    -------
    numpy.ndarray
        The frequencies in the unit of the axis.
    """
    frequency = np.asarray(frequency, dtype=np.float64)
    reference, factor, label = value_unit(frequency, "Hz")
    x = (frequency - reference) * factor
    if np.unique(x[np.isfinite(x)]).size == 1:  # one channel
        ax.set_xlim(x.flat[0] - 0.5, x.flat[0] + 0.5)
        ax.set_xticks([x.flat[0]], [f"{x.flat[0]:.6g}"])
        ax.set_xlabel("Frequency (GHz), one channel")
        return x
    ax.set_xlabel(f"Frequency{label}")
    linear_axis(ax, "x", n_ticks)
    return x


def logarithmic_axis(ax, name="y", most=5):
    """Make an axis of a plot logarithmic, with 3 to ``most`` round numbers at it.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Changed in place, after everything is drawn. The limits stay as they are, but an
        axis spans at least a factor of 3: values that are almost equal look so.
    name : {"x", "y"}, optional
    most : int, optional
    """
    getattr(ax, f"set_{name}scale")("log")
    low, high = sorted(getattr(ax, f"get_{name}lim")())
    if high < 3.0 * low:
        centre = np.sqrt(low * high)
        low, high = centre / np.sqrt(3.0), centre * np.sqrt(3.0)
        getattr(ax, f"set_{name}lim")(low, high)
    _write_ticks(ax, name, round_numbers(low, high, most))


def count_axis(ax, *counts, name="y", most=5):
    """The axis of a plot for counts: from 0, with whole numbers. It is logarithmic above
    1 if the counts span more than a factor of 100.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Changed in place, after everything is drawn.
    *counts : array_like
        All the counts that are drawn.
    name : {"x", "y"}, optional
    most : int, optional
        At most about this many numbers.
    """
    from matplotlib.ticker import MaxNLocator, MultipleLocator

    counts = np.concatenate([np.ravel(np.asarray(c, dtype=np.float64)) for c in counts])
    counts = counts[np.isfinite(counts)]
    positive = counts[counts > 0]
    largest = counts.max(initial=0.0)
    limits = getattr(ax, f"set_{name}lim")
    if positive.size and largest > 100.0 * positive.min():
        getattr(ax, f"set_{name}scale")("symlog", linthresh=1, linscale=0.4)
        limits(0, 2.0 * largest)
        # The powers of ten that are far enough from 0 and from each other.
        n_decades = np.log10(2.0 * largest)
        distance = (n_decades + 0.4) / (most + 0.5)
        step = int(np.ceil(distance))
        first = max(int(np.ceil(distance - 0.4)), 0)
        powers = 10.0 ** np.arange(first, int(n_decades) + 1, step)
        _write_ticks(ax, name, [0.0, *powers])
        return
    limits(0, 1.12 * max(largest, 2.0))
    axis = getattr(ax, f"{name}axis")
    axis.set_major_locator(
        MultipleLocator(1)
        if largest <= most
        else MaxNLocator(nbins=most, integer=True, min_n_ticks=3, steps=[1, 2, 5, 10])
    )
    axis.set_major_formatter(lambda value, _: number_text(value, 6))


def linear_axis(ax, name="y", most=5):
    """Write 3 or more round numbers at a linear axis of a plot, without a factor or an
    offset beside it.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Changed in place.
    name : {"x", "y"}, optional
    most : int, optional
        Of the intervals between the numbers.
    """
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    axis = getattr(ax, f"{name}axis")
    formatter = ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    axis.set_major_formatter(formatter)
    axis.set_major_locator(
        MaxNLocator(nbins=most, steps=[1, 2, 2.5, 5, 10], min_n_ticks=3)
    )


def _write_ticks(ax, name, ticks):
    """Write ``ticks`` at an axis with a logarithmic scale, whose limits stay."""
    from matplotlib.ticker import NullFormatter

    limits = getattr(ax, f"get_{name}lim")()
    axis = getattr(ax, f"{name}axis")
    labels = [power_text(tick) for tick in ticks]
    if labels != [number_text(tick) for tick in ticks]:
        # With a power of ten among them all are powers: 10⁴ beside 10⁶, not 10000.
        labels = [power_text(tick, (0.099, 1e3)) for tick in ticks]
    axis.set_ticks(ticks, labels=labels)
    axis.set_minor_formatter(NullFormatter())
    getattr(ax, f"set_{name}lim")(limits)


def round_numbers(low, high, most=5):
    """3 to ``most`` round numbers for a logarithmic axis.

    Powers of ten; if fewer than three lie between ``low`` and ``high`` also their
    threefold, then their twofold and fivefold, and then all their multiples.

    Parameters
    ----------
    low, high : float
        Above 0.
    most : int, optional

    Returns
    -------
    list of float
    """
    from matplotlib.ticker import MaxNLocator

    exponents = range(int(np.floor(np.log10(low))), int(np.floor(np.log10(high))) + 1)
    numbers = []
    for digits in ((1,), (1, 3), (1, 2, 5), range(1, 10)):
        numbers = [
            digit * 10.0**exponent
            for exponent in exponents
            for digit in digits
            if low * (1 - 1e-9) <= digit * 10.0**exponent <= high * (1 + 1e-9)
        ]
        if len(numbers) >= 3:
            step = int(np.ceil(len(numbers) / most))
            # Powers of ten whose exponents are multiples of the step, 1 among them.
            first = (
                -int(np.round(np.log10(numbers[0]))) % step if len(digits) == 1 else 0
            )
            chosen = numbers[first::step]
            return chosen if len(chosen) >= 3 else numbers[::step]
    locator = MaxNLocator(nbins=most, steps=[1, 2, 5, 10], min_n_ticks=3)
    return [n for n in locator.tick_values(low, high) if low <= n <= high]


# --------------------------------------------------------------------------------------
# Images of the sky
# --------------------------------------------------------------------------------------


class SkyFrame(NamedTuple):
    """The axes of an image.

    ``extent`` holds the offsets of the edges of the first and the last pixel along l and
    m in ``unit``, and ``factor`` the number of these units in a radian. The offsets are
    from ``origin``, a place ``(l, m)`` in radians."""

    extent: tuple
    unit: str
    factor: float
    origin: tuple


def sky_frame(l, m):  # noqa: E741
    """The offsets of an image from its reference direction, in a unit that suits it.

    For a region that does not hold the reference direction they are from the middle of
    the region, which gives short numbers.

    Parameters
    ----------
    l, m : array_like
        Coordinates of the centres of the pixels in radians, l to the east and m to the
        north.

    Returns
    -------
    SkyFrame
    """
    edges, origin = [], (0.0, 0.0)
    for centres in (np.asarray(l, dtype=np.float64), np.asarray(m, dtype=np.float64)):
        step = (
            (centres[-1] - centres[0]) / (centres.size - 1) if centres.size > 1 else 0
        )
        if step == 0:
            raise ValueError("An image needs at least two pixels along l and along m.")
        edges += [centres[0] - 0.5 * step, centres[-1] + 0.5 * step]
    unit, factor = angle_unit(max(abs(edges[1] - edges[0]), abs(edges[3] - edges[2])))
    if edges[0] * edges[1] > 0 or edges[2] * edges[3] > 0:
        origin = (0.5 * (edges[0] + edges[1]), 0.5 * (edges[2] + edges[3]))
    extent = tuple(
        (edge - origin[index // 2]) * factor for index, edge in enumerate(edges)
    )
    return SkyFrame(extent, unit, factor, origin)


def image_layout(n_panels, frame, max_columns=3, room=0.75, tallest=4.2):
    """How images of the same region share a figure.

    Parameters
    ----------
    n_panels : int
    frame : SkyFrame
    max_columns : int, optional
        At most this many images in a row. Images that are much wider than high get fewer.
    room : float, optional
        Inches in each column beside the image, for tick labels and color bar.
    tallest : float, optional
        Inches: an image is not higher, so that one image does not fill the page. Beside
        others it is not higher than 3.4.

    Returns
    -------
    n_rows, n_columns : int
    width, height, aspect : float
        Of one image, from :func:`size_in_box`.
    """
    wide, high, _ = size_in_box(frame, 1.0, 1.0)
    if high < 0.45 * wide:
        max_columns = 1
    elif high < 0.7 * wide:
        max_columns = min(max_columns, 2)
    n_columns = min(max_columns, n_panels)
    if n_panels == 4 and n_columns == 3:
        n_columns = 2
    n_rows = int(np.ceil(n_panels / n_columns))
    width = (FIGURE_WIDTH - 0.3) / n_columns - room
    tallest = min(tallest, 4.2 if n_columns == 1 else 3.4)
    # All rows fit on the page.
    return (
        n_rows,
        n_columns,
        *size_in_box(frame, width, min(tallest, 7.2 / n_rows - 0.35)),
    )


def _image_aspect(frame):
    """How much longer an angle along m is drawn than the same angle along l: 1, but for an
    image that is more than :data:`_LONG` times longer in one direction than in the other.
    Its shorter direction is stretched, by at most :data:`_MOST_STRETCH`, in all figures by
    the same factor."""
    first_l, last_l, first_m, last_m = frame.extent
    ratio = abs(last_l - first_l) / abs(last_m - first_m)
    stretch = min(max(ratio, 1.0 / ratio) / _LONG, _MOST_STRETCH)
    if stretch < 1.05:  # not to be seen
        return 1.0
    return stretch if ratio > 1.0 else 1.0 / stretch


def size_in_box(frame, width, height):
    """Width and height in inches of an image that is as large as a box of ``width`` by
    ``height`` inches lets it be, and its :func:`_image_aspect`.

    Parameters
    ----------
    frame : SkyFrame
    width, height : float
    """
    first_l, last_l, first_m, last_m = frame.extent
    aspect = _image_aspect(frame)
    wide, high = abs(last_l - first_l), aspect * abs(last_m - first_m)
    scale = min(width / wide, height / high)
    return wide * scale, high * scale, aspect


def dots_per_inch(beam, frame, width):
    """How fine an image is drawn: a source that is smaller than a dot of a picture gets a
    dot that can be seen.

    Parameters
    ----------
    beam : array_like, [3] or None
        As for :func:`beam_text`.
    frame : SkyFrame
    width : float
        Of the drawn image in inches.
    """
    if beam is None or not np.isfinite(beam[0]):
        return FIGURE_DPI
    first_l, last_l, _, _ = frame.extent
    beam_width = beam[0] * frame.factor / abs(last_l - first_l) * width
    return FIGURE_DPI if beam_width * FIGURE_DPI > 1.5 else 0.4 * FIGURE_DPI


class CalculatedPlane(NamedTuple):
    """A plane of an image for a figure that is calculated when it is drawn, some rows at a
    time: a difference of two large images needs no memory for a third one.

    ``shape`` is ``(n_l, n_m)``, and ``calculate`` gives the values ``[n_rows, n_m]`` of a
    slice of rows, NaN where the image has no value."""

    shape: tuple
    calculate: Callable


def plane_in_memory(plane):
    """An image ``[n_l, n_m]`` as an array, read if it is one of Dask; a
    :class:`CalculatedPlane` stays as it is."""
    return plane if isinstance(plane, CalculatedPlane) else np.asarray(plane)


def rows_of(plane, rows):
    """Some rows of an image.

    Parameters
    ----------
    plane : numpy.ndarray, [n_l, n_m], or CalculatedPlane
    rows : slice

    Returns
    -------
    numpy.ndarray, [n_rows, n_m]
    """
    return plane.calculate(rows) if isinstance(plane, CalculatedPlane) else plane[rows]


def reduce_plane(plane, width, height, dots=FIGURE_DPI):
    """An image with at most one pixel for each printed dot.

    A larger image is drawn in blocks of pixels, each as its value of the largest
    magnitude, so that a source of one pixel stays visible.

    Parameters
    ----------
    plane : array_like, [n_l, n_m], or CalculatedPlane
    width, height : float
        Size of the drawn image in inches.
    dots : float, optional
        In an inch, from :func:`dots_per_inch`.

    Returns
    -------
    plane : numpy.ndarray, [n_blocks_l, n_blocks_m]
    block : int
        Pixels of a block along each axis; 1 for an image that is drawn as it is.
    """
    plane = plane_in_memory(plane)
    most = (max(width * dots, 1.0), max(height * dots, 1.0))
    block = max(int(np.ceil(n / d)) for n, d in zip(plane.shape, most, strict=True))
    if block <= 1 or block > min(plane.shape):
        return rows_of(plane, slice(None)), 1
    # The rest of less than a block at the end of an axis belongs to its last block.
    starts = [np.arange(0, n - n % block, block) for n in plane.shape]
    ends = [*starts[0][1:], plane.shape[0]]
    reduced = []
    with np.errstate(invalid="ignore"):
        for start, end in zip(starts[0], ends, strict=True):
            rows = rows_of(plane, slice(start, end))
            high, low = (
                extreme.reduceat(extreme.reduce(rows, axis=0), starts[1])
                for extreme in (np.fmax, np.fmin)
            )
            reduced.append(np.where(np.abs(low) > np.abs(high), low, high))
    return np.stack(reduced), block


def color_scale(
    values,
    signed=False,
    stretch="linear",
    limit=None,
    noise=None,
    from_smallest=False,
    start=None,
):
    """The color map and the scale of an image.

    Parameters
    ----------
    values : array_like
        The values the image has, in the unit of the color bar.
    signed : bool, optional
        A scale that is symmetric about 0. Otherwise it starts at 0, or, if all values
        are far above 0, at the smallest one, at most a hundredth below the end.
    stretch : {"linear", "asinh"}, optional
        ``"asinh"`` is linear up to three times the noise and logarithmic above, so that
        an image shows its faint sources beside the brightest one. Without a noise it is
        linear up to a hundredth of the end of the scale.
    limit : float, optional
        End of the scale; the largest absolute value by default.
    noise : float, optional
        Rms of the noise in the unit of the values.
    from_smallest : bool, optional
        A linear scale from the smallest to the largest value, for values whose 0 has no
        meaning (differences from the reference of :func:`value_unit`).
    start : float, optional
        Where a scale that is not signed starts, for values whose noise is above 0.

    Returns
    -------
    dict
        ``cmap`` and ``norm`` for :func:`draw_image`.
    """
    from matplotlib.colors import AsinhNorm, Normalize

    if stretch not in ("linear", "asinh"):
        raise ValueError(f"stretch must be 'linear' or 'asinh'; got {stretch!r}.")
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    if from_smallest:
        norm = Normalize(vmin=float(finite.min()), vmax=float(finite.max()))
        return {"cmap": SEQUENTIAL_MAP, "norm": norm}
    if limit is None:
        limit = float(np.max(np.abs(finite))) if finite.size else 0.0
    limit = limit or 1.0
    lowest = -limit if signed else 0.0
    if not signed and stretch == "linear" and finite.size:
        smallest = float(finite.min())
        if 0.5 * limit < smallest < limit:
            lowest = min(smallest, 0.99 * limit)
    if start is not None:
        lowest = start
    if stretch == "asinh":
        width = 0.01 * limit
        if noise is not None and np.isfinite(noise) and noise > 0:
            width = min(max(3.0 * noise, _FAINTEST_PART * limit), 0.3 * limit)
        norm = AsinhNorm(linear_width=width, vmin=lowest, vmax=limit)
    else:
        norm = Normalize(vmin=lowest, vmax=limit)
    return {"cmap": SIGNED_MAP if signed else SEQUENTIAL_MAP, "norm": norm}


def draw_image(ax, plane, frame, scale, size, aspect=1.0):
    """Draw a plane of an image of the sky, east on the left and north up.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Changed in place.
    plane : numpy.ndarray, [n_l, n_m]
    frame : SkyFrame
    scale : dict
        From :func:`color_scale`.
    size : tuple of float
        Width and height of the drawn image in inches, for the number of the ticks.
    aspect : float, optional
        From :func:`_image_aspect`.

    Returns
    -------
    matplotlib.image.AxesImage
    """
    image = ax.imshow(
        np.asarray(plane, dtype=np.float64).T,
        origin="lower",
        extent=frame.extent,
        interpolation="nearest",
        aspect=aspect,
        **scale,
    )
    ax.set_facecolor("#c9ced4")
    show_region(ax, frame, size)
    return image


def show_region(ax, frame, size):
    """Give the axes of an image the limits of a region of the sky, and round numbers.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Changed in place.
    frame : SkyFrame
        Of the region: the image, or a region around it in the same unit.
    size : tuple of float
        Width and height of the region in inches, for the number of the ticks.
    """
    first_l, last_l, first_m, last_m = frame.extent
    # East is on the left also if l grows with the index of the pixel.
    ax.set_xlim(max(first_l, last_l), min(first_l, last_l))
    ax.set_ylim(min(first_m, last_m), max(first_m, last_m))
    for name, first, last, length in (
        ("x", first_l, last_l, size[0]),
        ("y", first_m, last_m, size[1]),
    ):
        ticks = _offset_ticks(min(first, last), max(first, last), length, name == "x")
        getattr(ax, f"set_{name}ticks")(
            ticks, labels=[number_text(tick) for tick in ticks]
        )


def _offset_ticks(low, high, length, is_horizontal):
    """Round numbers from ``low`` to ``high`` for an axis of ``length`` inches: as many as
    have room, at most 5.

    Numbers beside each other (``is_horizontal``) take their width and two spaces, numbers
    above each other the height of three lines. The steps are 1, 2 or 5 times a power of
    ten. If these give fewer than three numbers, other steps, 6 numbers and less room
    follow.
    """
    inch = length / (high - low)
    power = 10.0 ** np.floor(np.log10(high - low))
    usual = (10, 5, 2, 1, 0.5, 0.2, 0.1)
    others = (8, 6, 4, 3, 2.5, 1.5, 0.8, 0.6, 0.4, 0.3, 0.25, 0.15)
    wide, narrow, least = (0.07, 0.045, 0.045) if is_horizontal else (0.33, 0.2, 0.15)
    chosen = np.array([])
    for most, multiples, space in (
        (5, usual, wide),
        (5, (4, 0.4), wide),
        (5, (3, 0.3), wide),
        (6, usual, wide),
        (5, usual, narrow),
        (5, others, narrow),
        (5, usual, least),
        (5, others, least),
    ):
        if len(chosen) >= 3:
            break
        for step in np.multiply(multiples, power):
            ticks = np.arange(np.ceil(low / step), np.floor(high / step) + 1)
            ticks = step * ticks + 0.0  # no -0
            if len(ticks) > most:
                break
            room = space
            if is_horizontal and len(ticks) > 1:
                widths = np.array([text_width(number_text(tick)) for tick in ticks])
                room += 0.5 * np.max(widths[1:] + widths[:-1])
            if len(ticks) > 1 and step * inch < room:
                break
            if len(ticks) > len(chosen):
                chosen = ticks
    return chosen


def label_sky_axes(axes, frame, size):
    """Write the axis labels of a grid of images of one region: those of the lowest image
    of each column and of the first image of each row. The other images have no numbers.

    Parameters
    ----------
    axes : numpy.ndarray of matplotlib.axes.Axes, [n_rows, n_columns]
        Changed in place. An axes that is not visible is left out.
    frame : SkyFrame
    size : tuple of float
        Width and height of an image in inches.
    """
    for row, row_axes in enumerate(axes):
        for column, ax in enumerate(row_axes):
            below = [other for other in axes[row + 1 :, column] if other.get_visible()]
            lowest, first = not below, column == 0
            ax.tick_params(labelbottom=lowest, labelleft=first)
            for shown, write, direction, width in (
                (lowest, ax.set_xlabel, "east", label_width(size[0])),
                (first, ax.set_ylabel, "north", _label_height(size[1])),
            ):
                if shown:
                    label = (
                        f"Offset to the {direction}"
                        if frame.origin == (0.0, 0.0)
                        else f"{direction.capitalize()} of the middle"
                    )
                    write(wrap_text(f"{label} ({frame.unit})", width))


def label_width(length):
    """Inches that the label of an axis of ``length`` inches may take: a little more than
    the axis (images beside each other are 0.1 inch apart), and never less than its longest
    word needs.

    Parameters
    ----------
    length : float
    """
    return max(length + 0.08, 0.9)


def _label_height(length):
    """:func:`label_width` of a vertical axis. The next row may begin at the end of a low
    image: the label beside it has three lines."""
    return max(length + 0.08, 0.62)


def draw_beam(ax, beam, frame, width):
    """Draw the restoring beam in the lower left corner of an image, at its true size. One
    that is large beside the image is only an outline.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        With an image (:func:`draw_image`), changed in place.
    beam : array_like, [3]
        As for :func:`beam_text`.
    frame : SkyFrame
    width : float
        Of the image in inches.

    Returns
    -------
    bool
        Whether it is drawn: no beam, or one smaller than a dot, is not.
    """
    from matplotlib.patches import Ellipse

    major, minor, angle = (float(value) for value in beam)
    if not np.isfinite([major, minor, angle]).all() or minor <= 0:
        return False
    major, minor = major * frame.factor, minor * frame.factor
    left, right = ax.get_xlim()
    bottom, top = ax.get_ylim()
    if major * width / (left - right) < _SMALLEST_BEAM:
        return False
    half_l, half_m = (
        0.5 * np.hypot(major * along, minor * across)
        for along, across in (
            (np.sin(angle), np.cos(angle)),
            (np.cos(angle), np.sin(angle)),
        )
    )
    looks = [{"facecolor": "white", "edgecolor": "black", "linewidth": 0.7}]
    if max(half_l / (left - right), half_m / (top - bottom)) > 0.125:
        looks = [
            {"facecolor": "none", "edgecolor": color, "linewidth": line_width}
            for color, line_width in (("black", 2.2), ("white", 1.0))
        ]
    for look in looks:
        # l grows to the left: the major axis points along (l, m) = (sin, cos) of the
        # angle.
        ax.add_patch(
            Ellipse(
                (
                    left - 0.04 * (left - right) - half_l,
                    bottom + 0.04 * (top - bottom) + half_m,
                ),
                minor,
                major,
                angle=-angle * RADIANS_TO_DEGREES,
                zorder=5,
                **look,
            )
        )
    return True


def draw_electric_field(ax, stokes_q, stokes_u, where, frame, size):
    """Draw short lines along the electric field of the linearly polarized emission.

    One line stands for a square of the figure with sides of
    :data:`DISTANCE_OF_FIELD_LINES`. Its direction is that of the mean Q and U of the
    pixels of the square that ``where`` selects, and its place is the middle of their
    polarized brightness, so that a line for a narrow jet lies on the jet. All lines have
    the same length.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        With an image (:func:`draw_image`), changed in place.
    stokes_q, stokes_u : numpy.ndarray, [n_l, n_m], or CalculatedPlane
        Finite where ``where`` is true.
    where : numpy.ndarray of bool, [n_l, n_m]
        A line is drawn if a fifth of the pixels of its square are selected.
    frame : SkyFrame
    size : tuple of float
        Width and height of the drawn image in inches.

    Returns
    -------
    int
        Number of the lines.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.patheffects import Normal, Stroke

    shape = np.array(np.shape(stokes_q))
    first_l, last_l, first_m, last_m = frame.extent
    step = np.array([last_l - first_l, last_m - first_m]) / shape
    # Pixels in an inch of the figure: along l and m not the same in a stretched image.
    density = shape / np.asarray(size)
    block = np.maximum(1, np.ceil(density * DISTANCE_OF_FIELD_LINES).astype(int))
    starts = [np.arange(0, n, b) for n, b in zip(shape, block, strict=True)]

    def of_a_row_of_squares(start):
        """The sums over the pixels of each square: their number, Q, U, the polarized
        brightness, and this times the two numbers of the pixel."""
        rows = slice(start, start + block[0])
        selected = where[rows]
        values = [
            np.where(selected, rows_of(plane, rows), 0.0)
            for plane in (stokes_q, stokes_u)
        ]
        brightness = np.hypot(*values)
        of_columns = [
            np.sum(plane, axis=0, dtype=np.float64)
            for plane in (selected, *values, brightness)
        ]
        l_pixel = np.arange(rows.start, rows.start + len(selected), dtype=np.float64)
        of_columns += [l_pixel @ brightness, np.arange(shape[1]) * of_columns[-1]]
        return np.add.reduceat(of_columns, starts[1], axis=1)

    # One row of squares after the other: the sums need no copies of the whole planes.
    n_selected, *sums = np.stack([of_a_row_of_squares(k) for k in starts[0]], axis=1)
    drawn = (n_selected > 0) & (n_selected >= 0.2 * np.prod(block))
    if not drawn.any():
        return 0
    sum_q, sum_u, weight, *moments = (values[drawn] for values in sums)
    # From north through east: along l the sine of the angle, along m its cosine.
    angle = 0.5 * np.arctan2(sum_u, sum_q)
    pixel = np.stack([moment / weight + 0.5 for moment in moments], axis=-1)
    # Of two lines that would lie on each other that of the fewer pixels is left out.
    places, kept = pixel / density, []
    for line in np.argsort(-n_selected[drawn], kind="stable"):
        distance = np.linalg.norm(places[kept] - places[line], axis=-1)
        if np.all(distance >= 0.75 * DISTANCE_OF_FIELD_LINES):
            kept.append(line)
    pixel, angle = pixel[kept], angle[kept]
    # The same length on the paper, also in a stretched image.
    unit_of_inch = np.abs(step) * density
    direction = np.stack([np.sin(angle), np.cos(angle)], axis=-1) / unit_of_inch
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    reach = 0.4 * DISTANCE_OF_FIELD_LINES * direction * unit_of_inch
    centre = np.array([first_l, first_m]) + pixel * step
    ax.add_collection(
        LineCollection(
            np.stack([centre - reach, centre + reach], axis=1),
            colors="white",
            linewidths=0.8,
            path_effects=[Stroke(linewidth=1.8, foreground="black"), Normal()],
            zorder=4,
        ),
        autolim=False,
    )
    return len(kept)


def add_color_bar(figure, image, axes, label, height, width=None, row_height=None):
    """A color bar with round numbers beside one image or a row of images, or below images
    that are too low for its numbers. It has an arrow at an end that some values lie
    beyond, by more than half a step of the colors.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
    image : matplotlib.image.AxesImage
    axes : matplotlib.axes.Axes or list of them
        The images that share the color bar.
    label : str
        The quantity and its unit. ``" per "`` is written as ``"/"`` beside a small image.
    height : float
        Of the images in inches, for the number of the ticks.
    width : float, optional
        Of the images in inches, with their distances: without it the bar is beside them.
    row_height : float, optional
        Of the row of the figure in inches, if it is higher than the images: the bar is as
        long as the images.

    Returns
    -------
    matplotlib.colorbar.Colorbar
    """
    from matplotlib.colors import AsinhNorm

    norm = image.norm
    values = image.get_array()
    below = above = False
    if np.ma.count(values):
        smallest, largest = norm([np.ma.min(values), np.ma.max(values)])
        half_step = 0.5 / image.cmap.N
        below, above = smallest < -half_step, largest > 1.0 + half_step
    ends = ("neither", "min", "max", "both")[below + 2 * above]
    is_flat = width is not None and has_bar_below(width, height)
    length = width if is_flat else height
    part = 1.0 if row_height is None else min(height / row_height, 1.0)
    # Matplotlib gives a bar 0.15 of the width of the images: beside narrow ones it must
    # be thinner to be as long as they are.
    thin = height / (0.14 * (width or height))
    look = {"shrink": part, "aspect": max(22.0 * part, thin)}
    if is_flat:
        # As long as the images, and a fifth as high.
        look = {"location": "bottom", "aspect": 5.0 * width / height, "fraction": 0.2}
    bar = figure.colorbar(image, ax=axes, pad=0.02, extend=ends, **look)
    # The longest name of the unit decides, for the same form in all rows of a figure.
    if text_width(re.sub(r"\([a-z\N{MICRO SIGN}]?Jy", "(mJy", label)) > length:
        label = label.replace(" per ", "/")
    bar.set_label(wrap_text(label, max(1.05 * length, 0.8)), size=TEXT_SIZE, color=INK)
    bar.outline.set_linewidth(0.6)
    style_axes(bar.ax)
    if isinstance(norm, AsinhNorm) and norm.vmin <= 0:
        ticks = _asinh_ticks(norm, (0.4 if is_flat else 0.2) / length)
    else:
        from matplotlib.ticker import MaxNLocator

        n_ticks = min(max(int(length / (0.5 if is_flat else 0.3)), 1), 5)
        locator = MaxNLocator(nbins=n_ticks, steps=[1, 2, 2.5, 5, 10], min_n_ticks=3)
        ticks = [
            tick
            for tick in locator.tick_values(norm.vmin, norm.vmax)
            if norm.vmin <= tick <= norm.vmax
        ]
    # A number at the end that is not round needs three digits.
    ends = (norm.vmin, norm.vmax)
    labels = [
        power_text(tick)
        if 0 < abs(tick) < 0.99e-4
        else number_text(tick, 3 if tick in ends else 6)
        for tick in ticks
    ]
    bar.set_ticks(ticks, labels=labels)
    bar.ax.minorticks_off()
    return bar


def has_bar_below(width, height):
    """Whether the color bar of an image of ``width`` by ``height`` inches stands below it
    (:func:`add_color_bar`).

    Parameters
    ----------
    width, height : float
    """
    return height < LOWEST_BAR and width > height


def _asinh_ticks(norm, distance):
    """0 and the round numbers 1, 3, 10, 30, ... of both signs, at least ``distance`` apart
    as a part of the color bar; powers of ten alone where the scale has little room or
    more than four decades. The end of the scale follows if it has room."""
    limit = max(abs(norm.vmin), abs(norm.vmax))
    decade = float(norm(limit) - norm(0.1 * limit))
    is_long = limit > 1e4 * norm.linear_width
    digits = (1, 3) if decade >= 2 * distance and not is_long else (1,)
    step = max(1, int(np.ceil(distance / decade)))
    highest = int(np.floor(np.log10(limit)))
    round_numbers = [
        digit * 10.0**exponent
        for exponent in range(highest - 7 * step, highest + 1, step)
        for digit in digits
    ]
    ticks, last = [0.0], float(norm(0.0))
    for value in round_numbers:
        if value <= norm.vmax * (1 + 1e-9) and float(norm(value)) - last >= distance:
            ticks.append(value)
            last = float(norm(value))
    if 1.0 - last >= distance:
        ticks.append(norm.vmax)
    if norm.vmin < 0:
        ticks += [-tick for tick in ticks if 0 < tick <= -norm.vmin * (1 + 1e-9)]
    return sorted(ticks)
