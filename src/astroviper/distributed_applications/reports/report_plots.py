"""Figures of the distributed application reports (:mod:`astroviper.distributed_applications.reports.report`).

Every plotting function takes plain arrays (an :class:`xarray.DataArray`, the
convergence record of a deconvolution, or for the image statistics the return
dict of an imaging run) and returns a
:class:`matplotlib.figure.Figure` made without pyplot, so that a report can
draw and close its figures in any process. The figures have the look of
:mod:`~astroviper.distributed_applications.reports.figure_style`: the width of a
page, a title, and below the panels a line that says what the marks mean, so that
each figure is understood alone. Images are ``data[l, m]`` drawn as ``data.T``
with east on the left and north up.

A Stokes plane keeps its color, marker and dash in every figure
(:data:`~astroviper.distributed_applications.reports.figure_style.STOKES_STYLES`);
a stop code keeps its color whatever codes occur.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from astroviper.distributed_applications.reports.figure_style import (
    COLORS,
    FIGURE_WIDTH,
    GRID,
    INK,
    LOWEST_BAR,
    MUTED,
    SEQUENTIAL_MAP,
    SIGNED_MAP,
    TEXT_SIZE,
    CalculatedPlane,
    add_color_bar,
    angle_unit,
    beam_text,
    brightness_unit,
    color_scale,
    count_axis,
    count_text,
    dots_per_inch,
    draw_beam,
    draw_electric_field,
    draw_image,
    finish_figure,
    frequency_axis,
    has_bar_below,
    image_layout,
    image_title,
    image_titles,
    in_report_style,
    keep_on_page,
    label_sky_axes,
    label_width,
    line_style,
    linear_axis,
    logarithmic_axis,
    number_text,
    page_figure,
    panel_title,
    part_text,
    part_unit,
    pixels_text,
    place_text,
    plane_in_memory,
    plate,
    power_text,
    reduce_plane,
    round_numbers,
    rows_of,
    show_region,
    size_in_box,
    sky_frame,
    stokes_style,
    stretch_text,
    style_axes,
    text_width,
    value_unit,
    wrap_text,
)

__all__ = [
    "ordinal",
    "plot_antenna_positions",
    "plane_maximum_detections",
    "plot_continuum_selection",
    "plot_continuum_subtraction",
    "plot_cycle_convergence",
    "plot_deconvolution_summary",
    "plot_error_of_angular_scales",
    "plot_errors_of_runs",
    "plot_fit_of_the_model",
    "plot_image_rows",
    "plot_image_statistics",
    "plot_known_sky_comparison",
    "plot_known_sky_errors",
    "plot_mask",
    "plot_noise_of_a_mosaic",
    "plot_phase_centers",
    "plot_plane_deconvolution_summary",
    "plot_point_spread_function",
    "plot_residual_histograms",
    "plot_restoring_beam_axes",
    "plot_signed_images",
    "plot_sky_images",
    "plot_source_fluxes",
    "plot_source_spectral_indices",
    "plot_sources",
    "plot_spectra",
    "plot_spectra_of_sources",
    "plot_stokes_images",
    "plot_uv_coverage",
    "plot_visibility_comparison",
    "point_spread_function_cross_sections",
    "end_of_scale",
    "small_plane",
]

# The kinds of deconvolution component, each with its style: the iteration
# history gives every component its scale (-1 a residual-shaped component of
# Asp, 0 a point, above 0 an Asp Gaussian); the convergence record counts them
# per model update, the components of Asp's significance stage (counted as
# points or Asp Gaussians too) and its Hogbom runs as well.
_COMPONENT_STYLES = {
    "residual-shaped": {"color": COLORS[4], "marker": "*"},
    "Asp Gaussian": {"color": COLORS[2], "marker": "o"},
    "significance": {"color": COLORS[1], "marker": "D"},
    "point": {"color": COLORS[0], "marker": "s"},
    "Hogbom run": {"color": COLORS[3], "marker": "^"},
}
# At most about this many marks on a line: more hide it. A line with many points is thin
# and has no dashes, which could not be told from its values.
_MARKS_ON_A_LINE = 9
_MANY_POINTS = 60
# The direction of the electric field is drawn where the linear polarization is above so
# many times the noise and above this part of its largest value.
_FIELD_TIMES_NOISE = 5.0
_FIELD_LEVEL = 0.01
# Where the noise is so many times the smallest one, a line is drawn, and what is outside
# of it does not count for the scale of colors.
_MUCH_NOISE = 2.0
# The sentence on pixels without a value.
_BLANK = "Grey: pixels without a value."
# The largest error at an angular scale that is drawn, a part of the true sky.
_LARGEST_PART = 10.0
# The end of the sentence on a beam that is too small to be drawn, and the beginning of that
# on the line where the noise is large.
_SMALL_BEAM = "too small to be drawn."
_DOTTED_LINE = "Dotted line:"
# Two groups of errors that are so many times as large as each other have two scales.
_VERY_DIFFERENT = 5.0
# An image where less than this part of the dots is not 0 has only single points. Each is
# drawn at least as this part of the longer side of the image wide.
_SINGLE_POINTS = 0.02
_WIDTH_OF_A_POINT = 1.0 / 60.0
# A value looks like 0 up to this part of the way from 0 to the end of the scale of colors.
_LOOKS_LIKE_ZERO = 0.1
# The colors of an image of lengths start at the median of its dots if this is above such a
# part of the end of the scale.
_MOSTLY_NOISE = 0.2
# A text covers at most so many times as much of an image as in the best corner.
_NEARLY_AS_FREE = 1.1
# The rings at the point sources of a sky model: their diameter and the width of their line
# in points. They fit into the circles about sources.
_RING, _LINE_OF_A_RING = 4.4, 0.6
# Of circles with names that are closer than this, in inches, only the first one is drawn.
_CIRCLES_TOUCH = 0.14
# The scale of an image with both signs ends at least at so many times what noise alone
# gives in most of its dots.
_TIMES_TYPICAL_NOISE = 2.0
# A threshold.
_LEVEL = {"color": INK, "linestyle": (0, (4, 2)), "linewidth": 1.0}
# Points without a line.
_POINTS = {"linestyle": "none", "marker": ".", "markersize": 2.0}
# The marks of groups of places over an image. Their size in points is a part of the
# distance to the next place, between two limits, and from the last size on a reader can
# see their shape.
_GROUP_MARKERS = ("o", "s", "^", "D", "v", "P")
_MARK_PART, _MARK_SIZES, _LEAST_SIZE_OF_SHAPES = 0.6, (1.5, 6.0), 3.5
# At most so many groups whose marks fall on each other have an image each.
_MOST_PANELS_OF_GROUPS = 4
# The samples of the uv plane that are drawn as points; more are counted in cells.
_MOST_UV_POINTS = 5000


def ordinal(n):
    """``n`` as an English ordinal: 1st, 2nd, 3rd, 4th, 11th, 21st, ..."""
    n = int(n)
    suffix = (
        "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    )
    return f"{n}{suffix}"


def _line_look(style, n_points):
    """The look of a line of :func:`line_style` with ``n_points`` points. A line with many
    points is thin and solid: a reader could not tell its dashes from its values."""
    look = {"linewidth": 1.2, "markersize": 3.5, **style}
    if n_points > _MANY_POINTS and look.get("linestyle") != "none":
        look.update(linewidth=0.7, linestyle="-")
    return look


def _draw_line(ax, x, y, style, **options):
    """Plot a line of :func:`line_style`, with a few marks if it has many points. Those of
    lines with other marks, and open marks, are at other points."""
    look = _line_look({**style, **options}, np.size(x))
    every = int(np.ceil(np.size(x) / _MARKS_ON_A_LINE))
    if np.size(x) <= 20 or look.get("linestyle") == "none":
        every = 1
    number = [*_GROUP_MARKERS, look.get("marker")].index(look.get("marker"))
    if look.get("markerfacecolor") == "none":
        number = len(_GROUP_MARKERS)
    first = every * number // (len(_GROUP_MARKERS) + 1)
    return ax.plot(x, y, markevery=(first, every), **look)[0]


def _second_look(n_points):
    """The look of a second line beside that of a Stokes plane: open marks on a dotted
    line, or only points if there are many."""
    if n_points > _MANY_POINTS:
        return {"color": INK, **_POINTS}
    return {
        "color": INK,
        "linestyle": (0, (1.5, 1.5)),
        "linewidth": 0.8,
        "marker": "o",
        "markersize": 5.0,
        "markerfacecolor": "none",
    }


def _line_handle(style, label, n_points=1):
    """The entry of a legend for a line of :func:`_draw_line`."""
    from matplotlib.lines import Line2D

    return Line2D([], [], label=label, **_line_look(style, n_points))


def _channel_borders(x, windows):
    """The left and the right border of each channel at ``x``: half way to the next
    channel of its spectral window (index arrays of :func:`_spectral_windows`)."""
    x = np.asarray(x, dtype=np.float64)
    width = float(np.median(np.abs(np.diff(x)))) if x.size > 1 else 1.0
    left, right = x - 0.5 * width, x + 0.5 * width
    for window in windows:
        if window.size > 1:
            edges = _channel_edges(x[window])
            left[window], right[window] = edges[:-1], edges[1:]
    return left, right


def _shade_channels(ax, x, windows, chosen, **look):
    """Shade the ``chosen`` channels (bool, one for each) over the height of a panel."""
    left, right = _channel_borders(x, windows)
    for window in windows:
        changes = np.diff(np.concatenate([[0], chosen[window].astype(int), [0]]))
        for start, stop in zip(
            np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True
        ):
            ax.axvspan(
                left[window[start]], right[window[stop - 1]], linewidth=0, **look
            )


def _style_plot(ax):
    """The grid of a panel with lines."""
    ax.grid(True, **GRID)
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------------------
# Images of the sky
# --------------------------------------------------------------------------------------


@in_report_style
def plot_sky_images(
    panels,
    l,  # noqa: E741
    m,
    title,
    subtitle=None,
    explanation=None,
    beam=None,
    beam_name="restoring beam",
    max_columns=2,
    blank=_BLANK,
    tallest=4.2,
    whole_frame=None,
):
    """Images of one region of the sky, each with its own color bar.

    Parameters
    ----------
    panels : list of dict
        One for each image: ``"plane"`` ``[n_l, n_m]``, an array or a
        :class:`~astroviper.distributed_applications.reports.figure_style.CalculatedPlane`,
        and ``"title"``, and optionally

        - ``"quantity"``, the words at the color bar (default ``"Brightness"``), and
          ``"unit"`` (default ``"Jy/beam"``; Jy is drawn as mJy or µJy where it suits);
        - ``"signed"``, a scale that is symmetric about 0: true for a residual or a
          difference. By default that of an image with negative values of at least
          ``"signed_from"`` (default 0.3) times the largest one;
        - ``"stretch"``, ``"linear"`` or ``"asinh"``, ``"limit"``, the end of the scale,
          and ``"noise"`` (:func:`~astroviper.distributed_applications.reports.figure_style.color_scale`),
          in ``"unit"``;
        - ``"contours"``, a list of ``(plane, levels, dash)``;
        - ``"electric_field"``, ``(stokes_q, stokes_u, noise)``: short lines along the
          electric field, where the linear polarization is above 5 times the noise (a
          number or an image; ``None`` if it is not known) and above 1 % of its largest
          value;
        - ``"has_noise"``, false for an image without noise, such as the true sky, whose
          ``"noise"`` is that of the image beside it;
        - ``"length_name"``, such as ``"the linear polarization"``, for an image of the
          lengths of vectors, which noise makes larger than 0 at all places. If the median
          of its dots is above a fifth of the end of the scale, the colors start at the
          median, so that a source is seen beside the noise, and a sentence says so;
        - ``"noise_name"``, what the noise is for the sentences (default ``"the noise"``),
          ``"the rms of the residual"`` for data without noise;
        - ``"circles"``, places ``[n, 2]`` (l and m in radians) with a small circle, for
          sources of one pixel in a large image;
        - ``"rings"``, places ``[n, 2]`` with a ring that is smaller than all circles, and
          ``"name_of_rings"``, what they are, for the sentence on them;
        - ``"beam"``, that of this image if it is another one than that of the figure,
          and ``"beam_name"``, what it is and where, as ``"in the residual the fitted
          beam"``; ``"has_beam"``, false for an image without the beam, such as a model;
        - ``"relative_noise"``, an image of the noise at each pixel as a multiple of the
          smallest one, for an image whose noise grows to its edge: a dotted line is drawn
          where it is 2, and the scale ends at the largest value inside of this line;
        - ``"block"``, for a plane that :func:`small_plane` has made: the pixels along each
          axis that one of its values stands for;
        - ``"n_planes"``, for a plane that has at each pixel the value farthest from 0 of so
          many planes, and ``"beam_width"``, the mean width of their beams in radians if
          none is drawn: for the sentence on the noise in such a plane;
        - ``"note"``, a text written over the image in a corner without a mark, and
          ``"free_places"``, other places ``[n, 2]`` (l and m in radians) that it leaves free.
    l, m : array_like
        Coordinates of the pixels in radians.
    title, subtitle, explanation : str, optional
        For :func:`~astroviper.distributed_applications.reports.figure_style.finish_figure`.
        The explanation gets sentences on the lines of the electric field, on the beam, on
        pixels without a value and on images with more pixels than the figure has dots.
    beam : array_like, [3], optional
        Major and minor axis and position angle in radians, drawn on each image.
    beam_name : str, optional
        What the beam is.
    max_columns : int, optional
    blank : str, optional
        The sentence on pixels without a value.
    tallest : float, optional
        The largest height of an image in inches
        (:func:`~astroviper.distributed_applications.reports.figure_style.image_layout`).
    whole_frame : SkyFrame, optional
        For a figure of a part of an image: that of the whole image
        (:func:`~astroviper.distributed_applications.reports.figure_style.sky_frame`), whose
        unit the place of the middle of the part gets. By default it has the unit in which
        it is a short number.

    Returns
    -------
    matplotlib.figure.Figure
    """
    frame = sky_frame(l, m)
    n_rows, n_columns, width, height, aspect = image_layout(
        len(panels), frame, max_columns, tallest=tallest
    )
    titles = [panel["title"] for panel in panels]
    figure, axes = page_figure(
        _height_of_images(n_rows, (width, height), titles, frame),
        n_rows,
        n_columns,
        compress=True,
    )
    _make_room_for_words(figure, width)
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    drawn = []
    for ax, panel in zip(axes.flat, panels, strict=False):
        size = (width, height, aspect)
        drawn.append(_draw_panel(figure, ax, panel, frame, size, beam))
        image_title(ax, panel["title"], width)
    label_sky_axes(axes, frame, (width, height))
    notes = _notes_on_images(drawn, frame, panels, beam, beam_name, blank, whole_frame)
    explanation = " ".join([*([explanation] if explanation else []), *notes])
    finish_figure(figure, title, _with_stretch(subtitle, frame), explanation or None)
    return figure


def _with_stretch(subtitle, *frames):
    """A subtitle with a sentence on the images that are stretched."""
    texts = [text for text in dict.fromkeys(map(stretch_text, frames)) if text]
    if subtitle:
        texts.insert(0, f"{subtitle.rstrip('.')}." if texts else subtitle)
    return " ".join(texts) or None


@in_report_style
def plot_image_rows(
    rows,
    title,
    subtitle=None,
    explanation=None,
    beam=None,
    columns=None,
    blank=_BLANK,
    one_bar=False,
    beam_name="restoring beam",
    whole_frame=None,
):
    """Rows of images, each image or each row with its own color bar: several images of each
    Stokes plane, the whole image and a part of it, or the same images of several runs.

    Parameters
    ----------
    rows : list of dict
        ``"panels"``, dicts as for :func:`plot_sky_images`, at most three and as many in
        each row; ``"l"`` and ``"m"``, the coordinates of the pixels of the row in
        radians; and optionally ``"name"``, the words at the left of the row.
    title, subtitle, explanation, beam, blank, beam_name, whole_frame
        As for :func:`plot_sky_images`.
    columns : list of str, optional
        The titles of the columns. The images have titles of their own without them.
    one_bar : bool, optional
        True: one color bar at the right of each row, which leaves more room for the
        images. The panels of a row then have the same ``"signed"``, ``"stretch"``,
        ``"noise"``, ``"unit"``, ``"quantity"`` and ``"limit"``, which must be given.

    Returns
    -------
    matplotlib.figure.Figure
    """
    n_columns = max(len(row["panels"]) for row in rows)
    frames = [sky_frame(row["l"], row["m"]) for row in rows]
    one_region = all(frame == frames[0] for frame in frames)
    has_names = any(row.get("name") for row in rows)
    sizes = _sizes_in_rows(frames, n_columns, has_names, one_bar)
    figure, axes = page_figure(
        _height_of_rows(rows, frames, sizes, columns, one_bar),
        len(rows),
        n_columns,
        compress=True,
        height_ratios=[size[1] for size in sizes],
    )
    _make_room_for_words(figure, min(size[0] for size in sizes))
    drawn, notes = [], []
    noise_name = _name_of_noise([panel for row in rows for panel in row["panels"]])
    for row_axes, row, frame, size in zip(axes, rows, frames, sizes, strict=True):
        for ax in row_axes[len(row["panels"]) :]:
            ax.set_visible(False)
        of_row = [
            _draw_panel(figure, ax, panel, frame, size, beam, not one_bar)
            for ax, panel in zip(row_axes, row["panels"], strict=False)
        ]
        if one_bar:
            _add_bar_of_a_row(figure, row_axes, row["panels"], size)
        for ax, panel in zip(row_axes, row["panels"], strict=False):
            if columns is None and "title" in panel:
                image_title(ax, panel["title"], size[0])
        if not one_region:
            label_sky_axes(row_axes[None, :], frame, size[:2])
        if row.get("name"):
            _name_row(row_axes[0], row["name"], size[1])
        # The sentences that are the same for all rows are written once, and those on
        # blocks of pixels for all rows together.
        of_dots = _notes_on_dots(of_row)
        for note in _notes_on_images(
            of_row,
            frame,
            row["panels"],
            beam,
            beam_name,
            blank,
            whole_frame,
            noise_name,
        ):
            if note in notes or note in of_dots:
                continue
            if note.startswith(_DOTTED_LINE) and any(
                other.startswith(_DOTTED_LINE) for other in notes
            ):
                continue  # That of the whole image is written.
            notes.append(note)
        drawn += of_row
    if any(panel.has_beam for panel in drawn):
        notes = [note for note in notes if not note.endswith(_SMALL_BEAM)]
    if one_region:
        label_sky_axes(axes, frames[0], sizes[0][:2])
    if columns is not None:
        beside = 0.0 if one_bar else 0.6
        image_titles(axes[0], columns, sizes[0][0], beside, weight="bold")
    explanation = " ".join(
        [*([explanation] if explanation else []), *notes, *_notes_on_dots(drawn)]
    )
    finish_figure(figure, title, _with_stretch(subtitle, *frames), explanation or None)
    return figure


def _sizes_in_rows(frames, n_columns, has_names, one_bar):
    """The size (:func:`size_in_box`) of the images of each row of
    :func:`plot_image_rows`. The columns are as wide as the narrowest image."""
    one_region = all(frame == frames[0] for frame in frames)
    room = 6.85 - 0.2 * has_names
    height = min(7.4 / len(frames) - (0.12 if one_region else 0.4), 4.4)
    if one_bar:
        width = min((room - 0.78) / n_columns - 0.1, 4.4)
        sizes = [size_in_box(frame, width, height) for frame in frames]
    else:
        sizes = [_size_with_bar(frame, room / n_columns, height) for frame in frames]
    narrowest = min(size[0] for size in sizes)
    return [
        size_in_box(frame, narrowest, size[1])
        for frame, size in zip(frames, sizes, strict=True)
    ]


def small_plane(plane, l, m, n_rows, n_columns, beam=None):  # noqa: E741
    """An image with as many values as a figure of :func:`plot_image_rows` shows of it: rows
    of one region with names, and one color bar for each row. So the images of several runs
    need not be in memory together.

    Parameters
    ----------
    plane : array_like, [n_l, n_m], or CalculatedPlane
    l, m : array_like
        Coordinates of the pixels in radians.
    n_rows, n_columns : int
        Of the figure.
    beam : array_like, [3], optional
        In radians, as for the figure.

    Returns
    -------
    dict
        The entries ``"plane"`` and ``"block"`` of a panel.
    """
    frame = sky_frame(l, m)
    width, height, _ = _sizes_in_rows([frame] * n_rows, n_columns, True, True)[0]
    plane, block = reduce_plane(plane, width, height, dots_per_inch(beam, frame, width))
    return {"plane": np.array(plane), "block": block}


def _add_bar_of_a_row(figure, row_axes, panels, size):
    """The color bar at the right of a row of :func:`plot_image_rows` whose images have one
    scale, or below a very low one."""
    axes = list(row_axes[: len(panels)])
    first = panels[0]
    _, unit = brightness_unit(first["limit"], first.get("unit", "Jy/beam"))
    label = first.get("quantity", "Brightness") + (f" ({unit})" if unit else "")
    # The one with the largest value tells whether some lie beyond the scale.
    image = max(
        (ax.images[0] for ax in axes),
        key=lambda image: np.ma.max(np.ma.abs(image.get_array())),
    )
    width, height, _ = size
    bar = add_color_bar(figure, image, axes, label, height, len(axes) * width)
    bar.ax.set_visible(first["limit"] > 0)


def _height_of_images(n_rows, size, titles, frame):
    """Inches of a figure with rows of images of ``size``: with their titles, with the
    numbers and the label of the axis below them, and with the color bars below very low
    images."""
    width, height = size[:2]
    if has_bar_below(width, height):
        height += 0.55
    above = max(wrap_text(title, width + 0.6).count("\n") for title in titles)
    label = wrap_text(f"Offset to the east ({frame.unit})", label_width(width))
    return n_rows * (height + 0.2 + 0.14 * above) + 0.35 + 0.14 * label.count("\n")


def _height_of_rows(rows, frames, sizes, columns, one_bar):
    """Inches of the figure of :func:`plot_image_rows` with images of these ``sizes``."""
    one_region = all(frame == frames[0] for frame in frames)
    beside = 0.0 if one_bar else 0.6
    total = 0.5
    for index, (row, frame, size) in enumerate(zip(rows, frames, sizes, strict=True)):
        width, height = size[:2]
        n_panels = len(row["panels"])
        words = 0.12 if one_region else 0.4
        if has_bar_below(width * (n_panels if one_bar else 1), height):
            words += 0.55
        total += max(height + words, 0.75)  # the label of the vertical axis
        titles = [panel.get("title", "") for panel in row["panels"]]
        if columns is not None:
            titles = columns if index == 0 else []
        lines = [wrap_text(title, max(width + beside, 0.9)) for title in titles]
        total += 0.14 * max((text.count("\n") for text in lines), default=0)
        if not one_region or index == len(rows) - 1:
            label = f"Offset to the east ({frame.unit})"
            total += 0.14 * wrap_text(label, label_width(width)).count("\n")
    return total


def _make_room_for_words(figure, width):
    """Move images that are only ``width`` inches wide apart: the words above and below
    them need about an inch."""
    padding = 0.03 + 0.5 * max(0.0, 1.0 - width)
    figure.get_layout_engine().set(w_pad=padding)


def _size_with_bar(frame, room, height):
    """:func:`size_in_box` of an image that shares ``room`` inches of the width of a figure
    with its color bar, which stands beside it, or below a very low one
    (:func:`has_bar_below`)."""
    size = size_in_box(frame, min(room - 0.78, 4.4), height)
    if not has_bar_below(*size[:2]):
        return size
    return size_in_box(frame, room - 0.15, 0.99 * LOWEST_BAR)


def _name_row(ax, name, height):
    """Write what a row of images shows at the left of its first image."""
    ax.annotate(
        wrap_text(name, max(height, 0.8), weight="bold"),
        (0.0, 0.5),
        (-4.0, 0.0),
        xycoords=ax.yaxis.label,
        textcoords="offset points",
        rotation=90,
        ha="right",
        va="center",
        multialignment="center",
        fontsize=TEXT_SIZE,
        fontweight="bold",
        color=INK,
    )


class _Drawn(NamedTuple):
    """What :func:`_draw_panel` drew: an image in blocks of so many pixels, which can be
    those of single points; pixels without a value, lines along the electric field, the
    beam, and the line where the noise is :data:`_MUCH_NOISE` times the smallest one; the
    names of circles that would touch, the first of which is drawn; the multiple of the
    noise that noise alone gives in most dots with this noise, or ``None``; the name of an
    image of lengths whose colors do not start at 0, with the start and the end of its scale,
    or ``None``; and what the rings are, or ``None`` without any."""

    block: int
    has_points: bool
    has_blank: bool
    n_lines: int
    has_beam: bool
    has_much_noise: bool
    groups: tuple
    noise_of_a_dot: tuple | None
    start_of_colors: tuple | None
    name_of_rings: str | None


def _notes_on_images(
    drawn,
    frame,
    panels,
    beam=None,
    beam_name="restoring beam",
    blank=_BLANK,
    whole_frame=None,
    noise_name=None,
):
    """The sentences that explain what is drawn over the images of a figure.

    ``drawn`` is the list of :class:`_Drawn` of the ``panels``, ``blank`` the sentence on
    pixels without a value, ``whole_frame`` the :class:`SkyFrame` whose unit the place of the
    middle gets, and ``noise_name`` what the noise is, by default in these ``panels``.
    """
    rings = dict.fromkeys(panel.name_of_rings for panel in drawn if panel.name_of_rings)
    notes = [f"Small rings: {' and '.join(rings)}."] if rings else []
    noise_name = noise_name or _name_of_noise(panels)
    if any(panel.n_lines for panel in drawn):
        noises = [
            panel["electric_field"][2]
            for panel in panels
            if panel.get("electric_field") is not None
        ]
        above = f"{_FIELD_TIMES_NOISE:g} times {noise_name} and above "
        notes.append(
            "White lines: direction of the electric field, where the linear polarization "
            f"is above {'' if noises[0] is None else above}{100 * _FIELD_LEVEL:g} % of "
            "its largest value; all have the same length."
        )
    is_drawn = any(panel.has_beam for panel in drawn)
    if beam is not None and any(panel.get("has_beam", True) for panel in panels):
        beams = {beam_name: beam}
        for panel, look in zip(panels, drawn, strict=True):
            if panel.get("beam") is not None and look.has_beam == is_drawn:
                beams[panel["beam_name"]] = panel["beam"]
        if is_drawn:
            names = [f"{name}, {beam_text(shown)}" for name, shown in beams.items()]
            notes.append(f"Ellipse at the lower left: {'; '.join(names)}.")
        else:
            names = [f"{name} ({beam_text(shown)})" for name, shown in beams.items()]
            names = f"{', '.join(names)} {'is' if len(names) == 1 else 'are'}"
            notes.append(f"The {names} {_SMALL_BEAM}")
    if any(panel.has_much_noise for panel in drawn):
        side = "outside of it"
        if frame.origin != (0.0, 0.0):
            side = "beyond it, away from the centre of the image,"
        notes.append(
            f"{_DOTTED_LINE} {side} {noise_name} is more than {_MUCH_NOISE:g} times the "
            "smallest one, and the values can lie beyond the scale of colors."
        )
    if frame.origin != (0.0, 0.0):
        notes.append(
            f"The middle is {place_text(*frame.origin, whole_frame)} of the image, east is "
            "on the left and north is up."
        )
    if any(panel.has_blank for panel in drawn):
        notes.append(blank)
    groups = dict.fromkeys(group for panel in drawn for group in panel.groups)
    if groups:
        named = "; ".join(
            f"{group[0]} for {', '.join(group[:-1])} and {group[-1]}"
            for group in groups
        )
        notes.insert(
            0, f"Of circles that would touch, only the first one is drawn: {named}."
        )
    notes += _notes_on_dots(drawn)
    return notes


def _name_of_noise(panels):
    """What the noise is in the sentences on some images: ``"the noise"`` if it is not the
    same for all of them."""
    names = {
        panel.get("noise_name", "the noise")
        for panel in panels
        if "noise_name" in panel
        or (panel.get("noise") is not None and panel.get("has_noise", True))
    }
    return names.pop() if len(names) == 1 else "the noise"


def _notes_on_dots(drawn):
    """The sentences on images that are drawn in blocks of pixels, and on those whose colors
    do not start at 0, if there are any."""
    notes = []
    blocks = {panel.block for panel in drawn if not panel.has_points}
    block = max(blocks, default=1)
    if block > 1:
        notes.append(
            "Each dot of an image is the value farthest from zero, with its sign, of "
            f"{'up to ' if len(blocks) > 1 else ''}{block} \N{MULTIPLICATION SIGN} "
            f"{block} pixels."
        )
    noises = [panel.noise_of_a_dot for panel in drawn if panel.noise_of_a_dot]
    if noises:
        times_noise, noise = (np.array(values) for values in zip(*noises, strict=True))
        factor, unit = brightness_unit(noise.max())
        # One number if they are the same.
        ends = [number_text(factor * end, 3) for end in (noise.min(), noise.max())]
        notes.append(
            f"Noise alone gives about \N{PLUS-MINUS SIGN}{times_noise.max():.1f} "
            f"\N{MULTIPLICATION SIGN} the noise in {'such a dot' if block > 1 else 'a dot'}; "
            f"the noise is {' to '.join(dict.fromkeys(ends))} {unit}."
        )
    starts = [panel.start_of_colors for panel in drawn if panel.start_of_colors]
    if starts:
        names, values, ends = zip(*starts, strict=True)
        factor, unit = brightness_unit(max(ends))
        values = (number_text(factor * value, 3) for value in values)
        names, values = (
            " and ".join(dict.fromkeys(words)) for words in (names, values)
        )
        notes.append(
            f"The colors of {names} start at the median of the dots, {values} {unit}: what "
            "is black is not more than the usual noise."
        )
    points = max((panel.block for panel in drawn if panel.has_points), default=1)
    if points > 1:
        notes.append(
            f"Single pixels with a value are drawn as dots of {points} "
            f"\N{MULTIPLICATION SIGN} {points} pixels, so that they can be seen."
        )
    return notes


def _draw_panel(
    figure,
    ax,
    panel,
    frame,
    size,
    beam=None,
    color_bar=True,
    bar_height=None,
    row_height=None,
):
    """Draw an image of :func:`plot_sky_images` with the size ``(width, height, aspect)``
    of :func:`~astroviper.distributed_applications.reports.figure_style.size_in_box`, and
    its beam. ``bar_height`` is the height of the color bar in inches, for axes that are
    higher than the image, and ``row_height`` that of a row of the figure that is higher
    than the axes. Returns a :class:`_Drawn`."""
    width, height, aspect = size
    if not panel.get("has_beam", True):
        beam = None
    elif beam is not None and panel.get("beam") is not None:
        beam = panel["beam"]
    plane = plane_in_memory(panel["plane"])
    value_range = _range_of(plane, panel.get("relative_noise"))
    largest = max(-value_range.lowest, value_range.highest)
    signed = panel.get("signed")
    if signed is None:
        lowest = value_range.lowest
        signed = lowest < 0 and -lowest >= panel.get("signed_from", 0.3) * largest
    drawn, block = reduce_plane(plane, width, height, dots_per_inch(beam, frame, width))
    # The points of a model get dots that can be seen.
    has_points = _has_only_points(drawn, signed, panel)
    if has_points:
        drawn, side = _widen_points(drawn, beam, frame, (width, height))
        block *= side
    block *= panel.get("block", 1)
    noise = panel.get("noise")
    times_noise = None if has_points else _noise_of_a_dot(panel, block, beam, frame)
    limit = panel.get("limit")
    if limit is None and value_range.has_much_noise:
        limit = largest or None
    if signed and times_noise is not None and color_bar:
        limit = max(limit or largest, _TIMES_TYPICAL_NOISE * times_noise * noise)
    unit = panel.get("unit", "Jy/beam")
    if limit is None and not signed:
        reference, factor, label = value_unit(value_range.ends, unit)
    else:
        reference = 0.0
        factor, name = brightness_unit(limit or largest, unit)
        label = f" ({name})" if name else ""
    start = None
    if panel.get("length_name") and value_range.has_value:
        start = _median_of_noise(drawn, panel, (width, height), beam, frame)
        if not start > _MOSTLY_NOISE * (limit or largest):
            start = None
    drawn = (drawn - reference) * factor
    scale = color_scale(
        drawn,
        signed,
        panel.get("stretch", "linear"),
        None if limit is None else limit * factor,
        None if noise is None else noise * factor,
        from_smallest=reference != 0.0,
        start=None if start is None else (start - reference) * factor,
    )
    image = draw_image(ax, drawn, frame, scale, (width, height), aspect)
    has_beam = beam is not None and draw_beam(ax, beam, frame, width)
    if color_bar:
        label = panel.get("quantity", "Brightness") + label
        bar = add_color_bar(
            figure, image, ax, label, bar_height or height, width, row_height
        )
        # An image with nothing but 0 has no scale. The place of the color bar stays free,
        # so that all images have the same size.
        bar.ax.set_visible(value_range.has_value)
    contours = list(panel.get("contours", ()))
    if value_range.has_much_noise:
        contours.append((panel["relative_noise"], (_MUCH_NOISE,), ":"))
    for values, levels, dash in contours:
        _draw_contour(ax, reduce_plane(values, width, height)[0], levels, dash, signed)
    n_lines = 0
    if panel.get("electric_field") is not None:
        *vector, field_noise = panel["electric_field"]
        stokes_q, stokes_u = map(plane_in_memory, vector)
        n_lines = draw_electric_field(
            ax,
            stokes_q,
            stokes_u,
            _is_polarized(stokes_q, stokes_u, field_noise),
            frame,
            (width, height),
        )
    marks = panel.get("marks", ())
    circles, rings, places, free_places = (
        (np.reshape(points, (-1, 2)) - frame.origin) * frame.factor
        for points in (
            panel.get("circles", ()),
            panel.get("rings", ()),
            [mark[:2] for mark in marks],
            panel.get("free_places", ()),
        )
    )
    rings = rings[_in_image(ax, rings)]
    if len(rings):
        _draw_circles(ax, rings, signed, _RING, _LINE_OF_A_RING)
    circles = circles[_in_image(ax, circles)]
    is_shown = _in_image(ax, places)
    if len(circles):
        _draw_circles(ax, circles, signed, panel.get("circle_size", 8.0))
    groups = ()
    if is_shown.any():
        places = places[is_shown]
        names = [mark[2] for mark, shown in zip(marks, is_shown, strict=True) if shown]
        members = _circles_that_touch(_inches(ax, places, (width, height)))
        groups = tuple(
            tuple(names[k] for k in group) for group in members if len(group) > 1
        )
        places, names = (
            places[[group[0] for group in members]],
            [names[group[0]] for group in members],
        )
        _draw_circles(ax, places, signed)
        others = np.concatenate([circles, rings])
        _name_circles(ax, places, names, others, (width, height))
    note = panel.get("note")
    if not value_range.n_finite:
        note = "no finite value"
    elif not value_range.has_value:
        note = "0 in all pixels"
    if note:
        marked = np.concatenate([circles, rings, places, free_places])
        note = wrap_text(note, 0.9 * width)
        plate(ax, note, *_free_corner(ax, marked, has_beam, note, (width, height)))
    is_known = times_noise is not None and unit == "Jy/beam"
    return _Drawn(
        block,
        has_points,
        value_range.n_finite < np.prod(plane.shape),
        n_lines,
        has_beam,
        value_range.has_much_noise,
        groups,
        (times_noise, float(noise)) if is_known else None,
        None if start is None else (panel["length_name"], start, limit or largest),
        panel["name_of_rings"] if len(rings) else None,
    )


def _median_of_noise(drawn, panel, size, beam, frame):
    """The median of the dots ``drawn`` of a panel whose noise is at most
    :data:`_MUCH_NOISE` times the smallest one; NaN without any."""
    chosen = np.isfinite(drawn)
    if panel.get("relative_noise") is not None:
        dots = dots_per_inch(beam, frame, size[0])
        relative_noise, _ = reduce_plane(panel["relative_noise"], *size, dots)
        with np.errstate(invalid="ignore"):
            chosen &= relative_noise <= _MUCH_NOISE
    return float(np.median(drawn[chosen])) if chosen.any() else np.nan


def _has_only_points(drawn, signed, panel):
    """Whether an image shows nothing but single points: hardly any dot is not 0 or, in an
    image without the beam such as a model, looks different from 0 in the scale of colors.
    A dot without a value is no point."""
    is_seen = np.isfinite(drawn) & (drawn != 0)
    if not panel.get("has_beam", True):
        norm = color_scale(
            drawn,
            signed,
            panel.get("stretch", "linear"),
            panel.get("limit"),
            panel.get("noise"),
        )["norm"]
        zero, end = norm(0.0), norm(norm.vmax)
        is_seen = np.abs(norm(drawn) - zero) > _LOOKS_LIKE_ZERO * (end - zero)
    return 0 < np.count_nonzero(is_seen) < _SINGLE_POINTS * drawn.size


def _widen_points(drawn, beam, frame, size):
    """An image of single points, ``size`` inches wide and high, with each value as a dot
    about its own pixel, so that a point lies in the middle of a ring at its place. A point
    that has the width of the beam already is widened by less. Where dots overlap, the value
    farthest from zero is drawn, and a pixel without a value stays without one. Returns the
    image and the pixels along a side of a dot, an odd number."""
    from scipy.ndimage import maximum_filter, minimum_filter

    pixels = np.asarray(drawn.shape) / size  # in an inch
    wanted = _WIDTH_OF_A_POINT * max(size) * pixels.max()
    if beam is not None and np.isfinite(beam[0]):
        first_l, last_l, _, _ = frame.extent
        width = np.sqrt(beam[0] * beam[1]) * frame.factor / abs(last_l - first_l)
        wanted -= max(width * drawn.shape[0] - 1.0, 0.0)
    side = 2 * max(int(np.ceil((wanted - 1.0) / 2.0 - 1e-6)), 0) + 1
    has_value = np.isfinite(drawn)
    high = maximum_filter(np.where(has_value, drawn, -np.inf), side)
    low = minimum_filter(np.where(has_value, drawn, np.inf), side)
    wide = np.where(np.abs(low) > np.abs(high), low, high)
    return np.where(has_value, wide, np.nan), side


def _noise_of_a_dot(panel, block, beam, frame):
    """The multiple of the noise that noise alone gives in most of the dots of a panel, each
    the value farthest from zero of ``block`` x ``block`` pixels; ``None`` for an image with
    a dot for each pixel, or without a noise."""
    from astroviper.processing_functions.image_analysis.noise_peaks import (
        typical_noise_of_a_block,
    )

    noise, n_planes = panel.get("noise"), panel.get("n_planes", 1)
    if block * n_planes == 1 or not noise or not panel.get("has_noise", True):
        return None
    first_l, last_l, _, _ = frame.extent
    # Of the image, not of a smaller one that small_plane has made.
    n_pixels = panel["plane"].shape[0] * panel.get("block", 1)
    pixel = abs(last_l - first_l) / n_pixels
    width = panel.get("beam_width", np.nan)
    if beam is not None:
        width = float(np.sqrt(beam[0] * beam[1]))
    return typical_noise_of_a_block(block, width * frame.factor / pixel, n_planes)


def _circles_that_touch(places):
    """The circles that one circle stands for, a list of lists of their numbers: those of
    the ``places`` ``[n, 2]`` in inches that would touch the circle of an earlier place."""
    groups = []
    for number, place in enumerate(places):
        near = [
            group
            for group in groups
            if np.hypot(*(place - places[group[0]])) < _CIRCLES_TOUCH
        ]
        if near:
            near[0].append(number)
        else:
            groups.append([number])
    return groups


def end_of_scale(plane, relative_noise=None):
    """The end of a scale of colors for an image: its largest value without the sign.

    Parameters
    ----------
    plane : array_like, [n_l, n_m], or CalculatedPlane
    relative_noise : array_like, [n_l, n_m], optional
        As for :func:`plot_sky_images`: pixels with much noise do not count.

    Returns
    -------
    float
        0 without a finite value.
    """
    value_range = _range_of(plane_in_memory(plane), relative_noise)
    return max(-value_range.lowest, value_range.highest)


class _Range(NamedTuple):
    """The finite values of an image: their number, the smallest and the largest one
    (``ends``, empty without any), and whether one is not 0. ``lowest`` and ``highest`` are
    the smallest value that is not above 0 and the largest one that is not below 0 among the
    pixels whose noise is at most :data:`_MUCH_NOISE` times the smallest one, or among all if
    there are none; ``has_much_noise`` tells whether others were left out."""

    n_finite: int
    ends: tuple
    lowest: float
    highest: float
    has_much_noise: bool

    @property
    def has_value(self):
        """Whether a value is not 0."""
        return any(self.ends)


def _range_of(plane, relative_noise=None):
    """The :class:`_Range` of an image in memory or a calculated one, without a copy of
    it."""
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        blocks_of_rows,
    )

    if relative_noise is not None:
        relative_noise = np.asarray(relative_noise)
    n_finite, n_chosen, ends, of_chosen = 0, 0, [], [0.0]
    for rows in blocks_of_rows(plane.shape[0]):
        values = rows_of(plane, rows)
        finite = np.isfinite(values)
        values = values[finite]
        if not len(values):
            continue
        n_finite += len(values)
        ends += [float(values.min()), float(values.max())]
        if relative_noise is not None:
            values = values[relative_noise[rows][finite] <= _MUCH_NOISE]
            if not len(values):
                continue
        n_chosen += len(values)
        of_chosen += [float(values.min()), float(values.max())]
    if not n_chosen:
        of_chosen += ends
    return _Range(
        n_finite,
        (min(ends), max(ends)) if ends else (),
        min(of_chosen),
        max(of_chosen),
        0 < n_chosen < n_finite,
    )


def _is_polarized(stokes_q, stokes_u, noise):
    """The pixels ``[n_l, n_m]`` where the linear polarization is bright enough for a line
    along the electric field: above :data:`_FIELD_LEVEL` of its largest value and, unless
    the ``noise`` is ``None``, :data:`_FIELD_TIMES_NOISE` times this number or plane."""
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        blocks_of_rows,
    )

    polarized = CalculatedPlane(
        stokes_q.shape,
        lambda rows: np.hypot(rows_of(stokes_q, rows), rows_of(stokes_u, rows)),
    )
    level = _FIELD_LEVEL * _range_of(polarized).highest
    is_bright = np.empty(polarized.shape, dtype=bool)
    for rows in blocks_of_rows(len(is_bright)):
        least = level
        if noise is not None:
            # No line where the noise is not known.
            of_noise = np.asarray(noise[rows]) if np.ndim(noise) else noise
            least = np.maximum(level, _FIELD_TIMES_NOISE * of_noise)
        is_bright[rows] = rows_of(polarized, rows) > least
    return is_bright


def _free_corner(ax, places, has_beam, text, size):
    """The corner of an image of ``size`` inches in which a plate with ``text`` covers the
    fewest of the ``places`` ``[n, 2]`` in the units of the axes, and of these corners the
    one where it covers the least of the image: the sum of what is not 0, as a part of the
    scale of colors. Of nearly equal ones the first is taken, from the upper left one on.

    Returns ``x``, ``y``, ``ha`` and ``va`` of :func:`plate`. The beam, if it is drawn, has
    the lower left corner."""
    low = np.array([ax.get_xlim()[0], ax.get_ylim()[0]])
    high = np.array([ax.get_xlim()[1], ax.get_ylim()[1]])
    parts = (np.reshape(places, (-1, 2)) - low) / (high - low)
    if has_beam:
        parts = np.concatenate([parts, [[0.05, 0.05]]])
    lines = text.split("\n")
    inches = np.array([max(map(text_width, lines)), 0.14 * len(lines)])
    # A circle about a place needs room, too.
    size_for_places = (inches + [0.15, 0.12]) / size
    size_of_plate = 0.03 + (inches + 0.02) / size
    (image,) = ax.images
    colors = np.ma.filled(np.abs(image.norm(image.get_array()) - image.norm(0.0)), 0.0)
    colors = np.nan_to_num(np.minimum(colors, 1.0))
    # The middles of its dots as parts of the axes.
    left, right, bottom, top = image.get_extent()
    n_rows, n_columns = colors.shape
    across = left + (right - left) * (np.arange(n_columns) + 0.5) / n_columns
    along = bottom + (top - bottom) * (np.arange(n_rows) + 0.5) / n_rows
    across, along = (
        (middle - first) / (last - first)
        for middle, first, last in zip((across, along), low, high, strict=True)
    )

    def covered(corner):
        def is_inside(middles, plate):
            """Along each axis: whether the middles lie in the part of a plate."""
            return [
                middle < part if side < 0.5 else middle > 1.0 - part
                for middle, part, side in zip(middles, plate, corner, strict=False)
            ]

        n_places = np.count_nonzero(np.all(is_inside(parts.T, size_for_places), axis=0))
        columns, rows = is_inside((across, along), size_of_plate)
        return n_places, float(colors[rows][:, columns].sum())

    corners = [
        (0.03, 0.97, "left", "top"),
        (0.97, 0.97, "right", "top"),
        (0.97, 0.03, "right", "bottom"),
    ]
    if not has_beam:
        corners.append((0.03, 0.03, "left", "bottom"))
    of_corners = [covered(corner) for corner in corners]
    n_places, least = min(of_corners)
    return next(
        corner
        for corner, (n, of_image) in zip(corners, of_corners, strict=True)
        if n == n_places and of_image <= _NEARLY_AS_FREE * least
    )


def _in_image(ax, places):
    """Which of the places ``[n, 2]`` in the units of the axes lie in the image."""
    low, high = np.sort([ax.get_xlim(), ax.get_ylim()], axis=1).T
    return ((places >= low) & (places <= high)).all(axis=1)


def _draw_circles(ax, places, on_white, size=8.0, width=0.9):
    """Circles with a diameter of ``size`` points and lines of a ``width`` about places in the
    units of the axes: dark on a signed image and light on another one, with a rim of the
    other color, so that they are seen on each color of the image."""
    from matplotlib.patheffects import Normal, Stroke

    rim = Stroke(linewidth=width + 1.0, foreground="white" if on_white else "black")
    ax.plot(
        places[:, 0],
        places[:, 1],
        linestyle="none",
        marker="o",
        markersize=size,
        markerfacecolor="none",
        markeredgecolor=INK if on_white else "white",
        markeredgewidth=width,
        path_effects=[rim, Normal()],
        scalex=False,
        scaley=False,
        # That about a place at the edge of the image is drawn whole.
        clip_on=False,
    )


def _inches(ax, points, size):
    """Places ``[n, 2]`` in the units of the axes as inches from the lower left corner of
    an image of ``size`` inches."""
    low = np.array([ax.get_xlim()[0], ax.get_ylim()[0]])
    high = np.array([ax.get_xlim()[1], ax.get_ylim()[1]])
    return (np.reshape(points, (-1, 2)) - low) / (high - low) * size


def _name_circles(ax, places, names, others, size):
    """Write short names beside the circles of :func:`_draw_circles` in an image of
    ``size`` inches, away from its edges, from each other and from the ``others``."""
    shown = _inches(ax, places, size)
    taken = np.concatenate([shown, _inches(ax, others, size)])
    sides = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)])
    for place, at, name in zip(places, shown, names, strict=True):
        away = taken[np.hypot(*(taken - at).T) > 0.03]
        middles = at + 0.15 * sides
        free = np.minimum(middles, size - middles).min(axis=1)
        if len(away):
            distance = np.hypot(*(middles[:, None] - away).transpose(2, 0, 1))
            free = np.minimum(free, distance.min(axis=1) - 0.05)
        # The first side with enough room, else that with the most.
        right, up = sides[np.argmax(np.minimum(free, 0.09))]
        ax.annotate(
            name,
            place,
            (6.0 * right, 6.0 * up),
            textcoords="offset points",
            ha={1: "left", -1: "right", 0: "center"}[int(right)],
            va={1: "bottom", -1: "top", 0: "center"}[int(up)],
            fontsize=TEXT_SIZE,
            fontweight="bold",
            color=INK,
            bbox={"boxstyle": "round,pad=0.1", "facecolor": "white", "linewidth": 0},
            zorder=6,
        )
        taken = np.concatenate([taken, at[None] + 0.15 * np.array([[right, up]])])


def _draw_contour(ax, values, levels, dash, on_white):
    """Contours of ``values`` over the image of ``ax``, dark on a signed image and light
    with a dark rim on another one."""
    from matplotlib.patheffects import Normal, Stroke

    values = np.asarray(values, dtype=np.float64)
    low, high = np.nanmin(values, initial=np.inf), np.nanmax(values, initial=-np.inf)
    levels = [level for level in np.atleast_1d(levels) if low < level < high]
    if not levels:
        return
    left, right = ax.get_xlim(), ax.get_ylim()
    contour = ax.contour(
        values.T,
        levels=levels,
        origin="lower",
        extent=ax.images[0].get_extent(),
        colors=INK if on_white else "white",
        linewidths=0.9,
        linestyles=dash,
        zorder=3,
    )
    if not on_white:
        contour.set_path_effects([Stroke(linewidth=1.9, foreground="black"), Normal()])
    ax.set_xlim(left)
    ax.set_ylim(right)


@in_report_style
def plot_stokes_images(
    planes,
    title,
    subtitle=None,
    explanation=None,
    quantity="Brightness",
    unit="Jy/beam",
    stretch="linear",
    signed=None,
    limit=None,
    noise=None,
    beam=None,
    contours=(),
    circles=(),
):
    """One image for each Stokes plane, each with its own color bar.

    Parameters
    ----------
    planes : xarray.DataArray
        Dims ``(polarization, l, m)`` with the ``l`` and ``m`` coordinates in
        radians. The planes of a Dask array are read one after the other.
    title, subtitle, explanation, beam
        As for :func:`plot_sky_images`.
    quantity, unit, stretch, signed, limit, contours, circles
        As in a panel of :func:`plot_sky_images`, for all planes. By default the images
        of Stokes Q, U and V have a scale that is symmetric about 0.
    noise : array_like, [n_polarization], optional
        In ``unit``: a wider linear part of an asinh scale.

    Returns
    -------
    matplotlib.figure.Figure
    """
    planes = planes.transpose("polarization", "l", "m")
    panels = [
        {
            "plane": planes.isel(polarization=index),
            "title": f"Stokes {stokes}" if stokes in "IQUV" else stokes,
            "quantity": quantity,
            "unit": unit,
            "stretch": stretch,
            "signed": signed,
            "signed_from": 0.0 if stokes in "QUV" else 0.3,
            "limit": limit,
            "noise": None if noise is None else float(np.asarray(noise)[index]),
            "contours": contours,
            "circles": circles,
        }
        for index, stokes in enumerate(map(str, planes["polarization"].values))
    ]
    return plot_sky_images(
        panels,
        planes["l"].values,
        planes["m"].values,
        title,
        subtitle,
        explanation,
        beam,
    )


@in_report_style
def plot_sources(
    sources, title, subtitle=None, explanation=None, beam=None, blank=_BLANK
):
    """Cut-outs around compact sources: one row for each source, one image for each
    kind of image, each with its own color bar.

    Parameters
    ----------
    sources : list of dict
        ``"title"``, the heading of the row; ``"l"`` and ``"m"``, the coordinates of the
        pixels of the cut-out in radians; ``"centre"``, ``(l, m)`` of the source, the
        zero of the axes; and ``"panels"``, at most three dicts as for
        :func:`plot_sky_images`, the same kinds in the same order for each source.
    title, subtitle, explanation, beam, blank
        As for :func:`plot_sky_images`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    n_columns = max(len(source["panels"]) for source in sources)
    size = min(7.0 / n_columns - 0.85, 2.2)
    frames = [
        sky_frame(
            np.asarray(source["l"]) - source["centre"][0],
            np.asarray(source["m"]) - source["centre"][1],
        )
        for source in sources
    ]
    # The name of the axes to the east stands below the last of the rows with one unit.
    is_last_with_unit = [
        row + 1 == len(frames) or frames[row + 1].unit != frame.unit
        for row, frame in enumerate(frames)
    ]
    # With room for the heading and the titles of each row, and for the numbers and the
    # names of the axes below the last one.
    figure, axes = page_figure(
        len(sources) * (size + 0.45) + 0.23 + 0.17 * sum(is_last_with_unit),
        len(sources),
        n_columns,
        compress=True,
    )
    drawn, headings = [], []
    for row, (row_axes, source) in enumerate(zip(axes, sources, strict=True)):
        frame = frames[row]
        for ax in row_axes[len(source["panels"]) :]:
            ax.set_visible(False)
        for ax, panel in zip(row_axes, source["panels"], strict=False):
            if "rings" in panel:
                panel = {**panel, "rings": panel["rings"] - np.array(source["centre"])}
            inches = size_in_box(frame, size, size)
            drawn.append(_draw_panel(figure, ax, panel, frame, inches, beam))
            panel_title(ax, panel["title"])
            ax.tick_params(labelleft=ax is row_axes[0])
        # The heading stands above the titles of the images and goes on over the whole
        # row. The layout only sees its height, by blanks at the same place.
        heading = wrap_text(source["title"], FIGURE_WIDTH - 0.3, weight="bold")
        for text in (heading, "\n".join(" " for _ in heading.split("\n"))):
            headings.append(
                row_axes[0].annotate(
                    text,
                    (0.0, 1.0),
                    (0.0, 15.0),
                    xycoords="axes fraction",
                    textcoords="offset points",
                    fontsize=TEXT_SIZE,
                    fontweight="bold",
                    color=INK,
                    va="bottom",
                )
            )
            headings[-1].set_in_layout(text is not heading)
        row_axes[0].set_ylabel(f"To the north ({frame.unit})")
        if is_last_with_unit[row]:
            for ax in row_axes[: len(source["panels"])]:
                ax.set_xlabel(f"To the east ({frame.unit})")
    notes = [explanation] if explanation else []
    notes.append(
        "Offsets are from the place in the title, east is on the left and north is up."
    )
    panels = [panel for source in sources for panel in source["panels"]]
    notes += _notes_on_images(drawn, frame, panels, beam, blank=blank)
    finish_figure(figure, title, subtitle, " ".join(notes))
    keep_on_page(figure, headings)
    # Colour bars and several rows of cutouts can leave less room than
    # the requested size. Fit the ticks to the actual axes on the page.
    for row_axes, frame in zip(axes, frames, strict=True):
        for ax in row_axes:
            if ax.get_visible():
                show_region(
                    ax, frame, (ax.bbox.width / figure.dpi, ax.bbox.height / figure.dpi)
                )
    return figure


@in_report_style
def plot_phase_centers(
    panels,
    l,  # noqa: E741
    m,
    groups,
    title,
    subtitle=None,
    explanation=None,
    beam=None,
):
    """The images of a mosaic, the last one with its phase centres.

    The images are drawn in a region that holds all phase centres, also those beside the
    image.

    Parameters
    ----------
    panels : list of dict
        As for :func:`plot_sky_images`, at most two.
    l, m : array_like
        Coordinates of the pixels in radians.
    groups : list of dict
        Phase centres that have a mark of their own: ``"places"``, ``[n, 2]`` (l and m in
        radians); ``"name"``, the text of the legend; and optionally ``"numbers"``, short
        names beside the places. If the marks of the groups cannot be told apart, each
        group has the last image for itself, or, of many groups, all have one mark.
    title, subtitle, explanation, beam
        As for :func:`plot_sky_images`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib.patches import Rectangle

    frame = sky_frame(l, m)
    groups = [
        {
            **group,
            "places": (np.reshape(group["places"], (-1, 2)) - frame.origin)
            * frame.factor,
        }
        for group in groups
    ]
    region = _region_with(frame, np.concatenate([group["places"] for group in groups]))
    layout = image_layout(len(panels), region)
    # The groups of each image.
    of_panels = [[] for _ in panels]
    of_panels[-1] = groups
    if len(groups) > 1 and not _can_be_told_apart(groups, region, layout[2:4]):
        if len(groups) <= _MOST_PANELS_OF_GROUPS:
            of_panels[-1:] = [[group] for group in groups]
            panels = [
                *panels[:-1],
                *({**panels[-1], "title": group["name"]} for group in groups),
            ]
            layout = image_layout(len(panels), region)
        else:
            of_panels[-1] = [_joined(groups)]
    n_rows, n_columns, width, height, aspect = layout
    titles = [panel["title"] for panel in panels]
    figure, axes = page_figure(
        _height_of_images(n_rows, (width, height), titles, region),
        n_rows,
        n_columns,
        compress=True,
    )
    _make_room_for_words(figure, width)
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    shown = axes.flat[: len(panels)]
    # The size of the image inside of the region.
    parts = [
        abs(frame.extent[i + 1] - frame.extent[i])
        / abs(region.extent[i + 1] - region.extent[i])
        for i in (0, 2)
    ]
    size = (width * parts[0], height * parts[1], aspect)
    drawn = []
    for ax, panel in zip(shown, panels, strict=True):
        drawn.append(
            _draw_panel(figure, ax, panel, frame, size, beam, bar_height=height)
        )
        image_title(ax, panel["title"], width)
        show_region(ax, region, (width, height))
    label_sky_axes(axes, region, (width, height))
    if region != frame:
        first_l, last_l, first_m, last_m = frame.extent
        for ax in shown:
            ax.add_patch(
                Rectangle(
                    (first_l, first_m),
                    last_l - first_l,
                    last_m - first_m,
                    facecolor="none",
                    edgecolor=INK,
                    linewidth=0.6,
                )
            )
    notes = [explanation] if explanation else []
    has_blank = any(panel.has_blank for panel in drawn)
    blank = _BLANK
    if region != frame:
        blank = "Grey: outside of the image."
        if has_blank:
            blank = "Grey: outside of the image, and pixels without a value."
        notes.append(blank)
    notes += [
        note
        for note in _notes_on_images(drawn, frame, panels, beam, blank=blank)
        if note not in notes
    ]
    handles = []
    for ax, of_panel in zip(shown, of_panels, strict=True):
        if of_panel:
            handles = _draw_phase_centers(ax, of_panel, region, (width, height))
    if sum(map(bool, of_panels)) > 1:
        handles = []  # The titles of the images name the groups.
    subtitle = _with_stretch(subtitle, region)
    finish_figure(figure, title, subtitle, " ".join(notes) or None, handles or None)
    return figure


def _region_with(frame, places):
    """The region of an image, made larger so that it holds ``places``, ``[n, 2]`` in its
    unit, with a margin."""
    extent = []
    for i, along in zip((0, 2), places.T, strict=True):
        first, last = frame.extent[i], frame.extent[i + 1]
        low, high = sorted((first, last))
        if along.size:
            both = min(low, along.min()), max(high, along.max())
            margin = 0.04 * (both[1] - both[0])
            low = min(low, along.min() - margin)
            high = max(high, along.max() + margin)
        extent += [low, high] if first < last else [high, low]
    return frame._replace(extent=tuple(extent))


def _joined(groups):
    """One group of :func:`plot_phase_centers` with the places of all groups."""
    joined = {
        "places": np.concatenate([group["places"] for group in groups]),
        "numbers": sum((list(group.get("numbers", ())) for group in groups), []),
    }
    return {**joined, "name": f"{len(joined['places']):,} phase centres"}


def _size_of_marks(places, region, size):
    """The size in points of the marks at ``places`` in an image of ``size`` inches of a
    ``region``, and whether nearly all of them are apart on the paper."""
    from scipy.spatial import cKDTree

    first_l, last_l, first_m, last_m = region.extent
    points_of_unit = (
        72.0 * np.array(size) / np.abs([last_l - first_l, last_m - first_m])
    )
    apart = np.unique(np.round(places * points_of_unit), axis=0)
    distance = np.inf
    if len(apart) > 1:
        distance = np.median(cKDTree(apart).query(apart, k=2)[0][:, 1])
    mark_size = float(np.clip(_MARK_PART * distance, *_MARK_SIZES))
    return mark_size, len(apart) >= 0.9 * len(places)


def _can_be_told_apart(groups, region, size):
    """Whether a reader sees which mark of an image is of which of the ``groups``."""
    mark_size, are_apart = _size_of_marks(_joined(groups)["places"], region, size)
    return (
        are_apart
        and mark_size >= _LEAST_SIZE_OF_SHAPES
        and len(groups) <= len(_GROUP_MARKERS)
    )


def _draw_phase_centers(ax, groups, region, size):
    """Draw a mark at each place of the ``groups``, in the unit of the axes of an image of
    ``size`` inches, and their numbers. Returns the entries of the legend."""
    from matplotlib.lines import Line2D
    from matplotlib.patheffects import Normal, Stroke

    joined = _joined(groups)
    mark_size, _ = _size_of_marks(joined["places"], region, size)
    is_small = mark_size < 3.0
    look = {
        "linestyle": "none",
        "markersize": mark_size,
        "markerfacecolor": "black" if is_small else "white",
        "markeredgecolor": "black",
        "markeredgewidth": 0.0 if is_small else 0.8,
    }
    # The rim is seen where the image is dark.
    rim = [Stroke(linewidth=1.0 if is_small else 1.8, foreground="white"), Normal()]
    for group, marker in zip(groups, _GROUP_MARKERS, strict=False):
        ax.plot(
            *group["places"].T,
            marker=marker,
            path_effects=rim,
            zorder=4,
            scalex=False,
            scaley=False,
            **look,
        )
    if joined["numbers"]:
        _name_circles(ax, joined["places"], joined["numbers"], [], size)
    return [
        Line2D([], [], label=group["name"], marker=marker, **look)
        for group, marker in zip(groups, _GROUP_MARKERS, strict=False)
    ]


@in_report_style
def plot_noise_of_a_mosaic(
    panel,
    l,  # noqa: E741
    m,
    area,
    levels,
    title,
    subtitle=None,
    explanation=None,
    area_unit="square arcmin",
):
    """The noise at each place of a mosaic, and the area that has at most this noise.

    Parameters
    ----------
    panel : dict
        The image of the noise, as for :func:`plot_sky_images`.
    l, m : array_like
        Coordinates of the pixels in radians.
    area : tuple of numpy.ndarray
        The noise in the unit of the image, in ascending order, and the area with at most
        this noise in ``area_unit``.
    levels : list of (float, str)
        The noise of each contour of the image and its dash: a line in the plot.
    title, subtitle, explanation : str, optional
        For :func:`~astroviper.distributed_applications.reports.figure_style.finish_figure`.
    area_unit : str, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    frame = sky_frame(l, m)
    size = size_in_box(frame, 2.6, 2.7)
    noise, square = (np.asarray(values, dtype=np.float64) for values in area)
    unit = panel.get("unit", "Jy/beam")
    factor, name = brightness_unit(float(noise[-1]), unit)
    if size[1] < 1.4:
        # A low image is as wide as the figure, with the plot below it.
        size = size_in_box(frame, 5.9, 2.0)
        heights = [_height_of_images(1, size, [panel["title"]], frame), 1.7]
        figure, axes = page_figure(
            sum(heights), 2, 1, compress=True, height_ratios=heights
        )
    else:
        figure, axes = page_figure(
            size[1] + 0.55, 1, 2, compress=True, width_ratios=[size[0] + 0.7, 2.8]
        )
    ax_image, ax_area = axes.flat
    drawn = _draw_panel(figure, ax_image, panel, frame, size)
    panel_title(ax_image, panel["title"], size[0] + 0.6)
    label_sky_axes(np.array([[ax_image]]), frame, size[:2])
    ax_area.plot(noise * factor, square, color=COLORS[0], linewidth=1.4)
    for value, dash in levels:
        ax_area.axvline(value * factor, **{**_LEVEL, "linestyle": dash})
    if noise[-1] > 3.0 * noise[0]:
        ax_area.set_xlim(0.94 * noise[0] * factor, 1.06 * noise[-1] * factor)
        logarithmic_axis(ax_area, "x")
    ax_area.set_ylim(0.0, 1.05 * square[-1])
    ax_area.set_xlabel(f"{panel.get('quantity', 'Noise')} ({name})")
    ax_area.set_ylabel(f"Area ({area_unit})")
    panel_title(ax_area, "Area with at most this noise")
    _style_plot(ax_area)
    notes = _notes_on_images([drawn], frame, [panel])
    explanation = " ".join([*([explanation] if explanation else []), *notes])
    finish_figure(figure, title, _with_stretch(subtitle, frame), explanation or None)
    return figure


@in_report_style
def plot_mask(
    image,
    mask,
    l,
    m,
    title,
    subtitle=None,
    unit="Jy/beam",
    beam=None,  # noqa: E741
    blank=_BLANK,
    beam_name="restoring beam",
    **look,
):
    """The clean mask as a line over an image.

    Parameters
    ----------
    image : array_like, [n_l, n_m]
    mask : array_like, [n_l, n_m]
        0 to 1; the line is at 0.5.
    l, m : array_like
        Coordinates of the pixels in radians.
    title, subtitle, beam, blank, beam_name
        As for :func:`plot_sky_images`.
    unit : str, optional
        Of ``image``.
    **look
        More entries of the panel of :func:`plot_sky_images`, such as ``noise``.

    Returns
    -------
    matplotlib.figure.Figure
    """
    mask = np.asarray(mask, dtype=np.float64)
    inside = float(np.mean(mask >= 0.5))
    panel = {
        "plane": image,
        "title": f"The mask holds {number_text(100.0 * inside, 3)} % of the pixels",
        "unit": unit,
        "stretch": "asinh",
        "contours": [(mask, [0.5], "-")],
        **look,
    }
    explanation = (
        "Line: edge of the mask, inside of which the deconvolution looks for emission."
        if 0.0 < inside < 1.0
        else "The mask holds "
        + ("the whole image." if inside == 1.0 else "no pixel of the image.")
    )
    return plot_sky_images(
        [panel], l, m, title, subtitle, explanation, beam, beam_name, blank=blank
    )


# --------------------------------------------------------------------------------------
# An image against the known sky
# --------------------------------------------------------------------------------------


@in_report_style
def plot_known_sky_comparison(
    rows,
    l,  # noqa: E741
    m,
    title,
    subtitle=None,
    explanation=None,
    beam=None,
    blank="Grey: not compared.",
    marks=(),
    circles=(),
    one_scale=True,
    error_unit=None,
    whole_frame=None,
):
    """The known sky with the restoring beam, the restored image and the error of the
    image side by side, one row for each quantity.

    Parameters
    ----------
    rows : list of dict
        ``"name"``, as ``"Total intensity"``; ``"known_sky"`` and ``"restored"``,
        ``[n_l, n_m]`` in Jy/beam, drawn on the same scale; ``"error"``, the difference of
        the two as a part of the peak or in the ``error_unit``. Each is an array or a
        :class:`~astroviper.distributed_applications.reports.figure_style.CalculatedPlane`.
        And optionally

        - ``"signed"``, ``"stretch"``, ``"noise"``, ``"noise_name"`` and ``"has_noise"``,
          which is for the restored image, as in a panel of :func:`plot_sky_images`;
        - ``"at_least"``, a value that the scale reaches also if the images do not;
        - ``"relative_noise"``, that entry of a panel for all three images;
        - ``"electric_field"``, that entry of a panel for each of the two images;
        - ``"rings"`` and ``"name_of_rings"``, those entries of a panel for the restored
          image;
        - ``"is_length"``, true for the length of a vector: its error is never below 0;
        - ``"note"``, a text over the image of the error, and ``"circle"``, ``l`` and ``m``
          in radians of a circle there. ``explanation`` tells what it is.
    l, m : array_like
        Coordinates of the pixels in radians.
    title, subtitle, explanation, beam, whole_frame
        As for :func:`plot_sky_images`.
    blank : str, optional
        The sentence on pixels without a value.
    marks : list of (float, float, str), optional
        Circles with names in the first two images of each row: ``l`` and ``m`` in radians
        and a letter or a number. ``explanation`` tells what they are.
    circles : array_like, [n, 2], optional
        ``l`` and ``m`` of circles without a name there.
    one_scale : bool, optional
        True (default): the images of all rows with ``"signed"`` have one scale, and so
        have the errors of all rows, for quantities that a reader compares with each other,
        such as the Stokes parameters: a plane with nothing but noise looks faint beside
        the others. The errors of the rows with ``"signed"`` or ``"is_length"`` have a
        scale of their own if they are much larger or smaller than those of the others.
        False: each row has scales of its own.
    error_unit : str, optional
        ``"Jy/beam"`` for the difference itself, not a part of the peak.

    Returns
    -------
    matplotlib.figure.Figure
    """
    frame = sky_frame(l, m)
    size = size_in_box(frame, 1.62, min(6.9 / len(rows) - 0.1, 3.4))
    if has_bar_below(*size[:2]):
        size = size_in_box(frame, 2.0, 0.99 * LOWEST_BAR)
    width, height, _ = size
    figure, axes = page_figure(
        len(rows) * (max(height, 0.95) + 0.08) + 0.6, len(rows), 3, compress=True
    )
    _make_room_for_words(figure, width)
    error_limits = _limits_of_errors(rows, one_scale)
    pairs = [[row[key] for key in ("known_sky", "restored")] for row in rows]
    scales = [
        (
            max(
                row.get("at_least") or 0.0,
                *(end_of_scale(plane, row.get("relative_noise")) for plane in pair),
            ),
            row.get("noise"),
        )
        for row, pair in zip(rows, pairs, strict=True)
    ]
    # That of the brightest plane with a sign.
    of_signed = max(
        (scale for scale, row in zip(scales, rows, strict=True) if row.get("signed")),
        key=lambda scale: scale[0],
        default=None,
    )
    drawn, panels = [], []
    for row_axes, row, pair, scale, error_limit in zip(
        axes, rows, pairs, scales, error_limits, strict=True
    ):
        limit, noise = of_signed if one_scale and row.get("signed") else scale
        fields = row.get("electric_field") or (None, None)
        shown = [
            {
                "plane": plane,
                "has_noise": plane is row["restored"] and row.get("has_noise", True),
                "noise_name": row.get("noise_name", "the noise"),
                "signed": row.get("signed", False),
                "stretch": row.get("stretch", "linear"),
                "noise": noise,
                "relative_noise": row.get("relative_noise"),
                "limit": float(limit),
                "electric_field": field,
                "circles": circles,
                "circle_size": 6.0,
                "marks": marks,
            }
            for plane, field in zip(pair, fields, strict=True)
        ]
        shown[1] |= {
            name: row[name] for name in ("rings", "name_of_rings") if name in row
        }
        factor, unit = (1.0, error_unit) if error_unit else part_unit(error_limit)
        shown.append(
            {
                "plane": _times(row["error"], factor),
                "quantity": "Difference" if error_unit else "F",
                "unit": unit,
                "signed": not row.get("is_length", False),
                "relative_noise": row.get("relative_noise"),
                "limit": error_limit * factor,
                "note": row.get("note"),
            }
        )
        if row.get("circle") is not None:
            shown[-1]["circles"] = [row["circle"]]
        for ax, panel in zip(row_axes, shown, strict=True):
            drawn.append(
                _draw_panel(figure, ax, panel, frame, size, beam, ax is row_axes[-1])
            )
        panels += shown
        _, unit = brightness_unit(limit, "Jy/beam")
        bar = add_color_bar(
            figure,
            row_axes[1].images[0],
            row_axes[:2],
            f"Brightness ({unit})",
            height,
            2.0 * width,
        )
        bar.ax.set_visible(limit > 0)
    names = [
        "True sky with the beam",
        "Restored image",
        "Difference" if error_unit else "F = difference / peak",
    ]
    if text_width(names[0], TEXT_SIZE, "bold") > width + 0.08:
        names[0] = names[0].replace(" with", "\nwith")
        names[2] = names[2].replace(" /", "\n/")
    for ax, text in zip(axes[0], names, strict=True):
        panel_title(ax, text, weight="bold")
    label_sky_axes(axes, frame, (width, height))
    for ax, row in zip(axes[:, 0], rows, strict=True):
        _name_row(ax, row["name"], height)
    notes = [explanation] if explanation else []
    notes += _notes_on_images(
        drawn, frame, panels, beam, blank=blank, whole_frame=whole_frame
    )
    finish_figure(figure, title, _with_stretch(subtitle, frame), " ".join(notes))
    return figure


def _times(plane, factor):
    """An image times a number, calculated when it is drawn."""
    return CalculatedPlane(plane.shape, lambda rows: factor * rows_of(plane, rows))


def _limits_of_errors(rows, one_scale):
    """The end of the scale of the error of each row of
    :func:`plot_known_sky_comparison`."""
    largest = np.array(
        [end_of_scale(row["error"], row.get("relative_noise")) for row in rows]
    )
    if not one_scale:
        return largest.tolist()
    of_others = np.array(
        [bool(row.get("signed") or row.get("is_length")) for row in rows]
    )
    ends = [largest[which].max(initial=0.0) for which in (~of_others, of_others)]
    if min(ends) == 0.0 or max(ends) <= _VERY_DIFFERENT * min(ends):
        return [max(ends)] * len(rows)
    return np.where(of_others, ends[1], ends[0]).tolist()


@in_report_style
def plot_known_sky_errors(
    frequency,
    stokes,
    largest,
    rms,
    noise,
    title,
    subtitle=None,
    explanation=None,
    *,
    noise_of_weights=None,
    clear_from=None,
    shade=None,
):
    """The error of each channel of an image against the known sky.

    Parameters
    ----------
    frequency : array_like, [n_frequency]
        Hz.
    stokes : list of str
    largest : array_like, [n_frequency, n_stokes]
        The largest error: a multiple of the noise if ``clear_from`` is given, else a part
        of the peak. NaN for a channel that was not compared.
    rms, noise : array_like, [n_frequency, n_stokes]
        The rms of the error and of the measured noise of the image as parts of the peak; NaN
        where they are not known.
    title, subtitle, explanation : str, optional
    noise_of_weights : array_like, [n_frequency, n_stokes], optional
        The noise that the weights of the visibilities give, a part of the peak.
    clear_from : float, optional
        From so many times the noise on, a dashed line, an error is not noise.
    shade : numpy.ndarray of bool, [n_frequency], optional
        Channels with a grey background. ``explanation`` tells why.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib.lines import Line2D

    shape = (len(frequency), len(stokes))
    # Without marks, whatever the number of channels.
    dashed = {"color": INK, "linestyle": (0, (4, 2)), "linewidth": 0.8}
    lines = [(largest, "main")]
    if clear_from is not None:
        lines.append((np.full(shape, clear_from), "level"))
    name = "Largest error" if clear_from is None else "Largest error / noise"
    rows = [(name, lines)]
    handles = [Line2D([], [], color=MUTED, linewidth=1.2, label="error")]
    lines = [(rms, "main")]
    for values, name, kind, look in (
        (noise, "measured noise of the image", "second", _second_look(len(frequency))),
        (noise_of_weights, "noise that the weights give", dashed, dashed),
    ):
        if values is not None and np.isfinite(values).any():
            lines.append((values, kind))
            handles.append(Line2D([], [], label=name, **look))
    rows.append(("Rms of F", lines))
    panels = []
    for index, (name, lines) in enumerate(rows):
        lines = [(np.asarray(line, dtype=np.float64), kind) for line, kind in lines]
        every = np.concatenate([line.ravel() for line, _ in lines])
        factor, unit = part_unit(np.nanmax(every, initial=0.0))
        if index == 0 and clear_from is not None:
            factor, unit = 1.0, ""
        positive = every[every > 0]
        wide = positive.size > 0 and positive.max() > 30.0 * positive.min()
        panels.append(
            {
                "name": f"{name} ({unit})" if unit else name,
                "lines": [(line * factor, kind) for line, kind in lines],
                "scale": "log" if wide else "zero",
                "shade": None
                if shade is None
                else np.broadcast_to(np.asarray(shade)[:, None], shape),
            }
        )
    figure, axes = page_figure(2.8, 2, len(stokes))
    _plot_planes(axes, frequency, stokes, panels)
    finish_figure(
        figure, title, subtitle, explanation, handles if len(handles) > 1 else None
    )
    return figure


@in_report_style
def plot_errors_of_runs(
    runs,
    planes,
    largest,
    rms,
    noise,
    title,
    subtitle=None,
    explanation=None,
    name="F",
    in_noise=None,
):
    """The errors of several runs of the same data, in a row for each run.

    Parameters
    ----------
    runs : list of str
        Their names, from top to bottom.
    planes : list of str
        As ``"Stokes I"`` or ``"Linear polarization"``.
    largest, rms, noise : array_like, [n_runs, n_planes]
        The largest and the rms error, and the noise of the image, all as parts of the peak;
        NaN where they are not known.
    title, subtitle, explanation : str, optional
    name : str, optional
        What the errors are called at the axis.
    in_noise : array_like of bool, [n_runs, n_planes], optional
        Where the largest error can be a peak of the noise: it is not drawn, but "in the
        noise" stands there. ``explanation`` tells what that means.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib.lines import Line2D

    largest, rms, noise = (
        np.asarray(values, dtype=np.float64) for values in (largest, rms, noise)
    )
    if in_noise is None:
        in_noise = np.zeros(largest.shape, dtype=bool)
    largest = np.where(in_noise, np.nan, largest)
    drawn = np.concatenate([largest, rms, noise])
    drawn = drawn[drawn > 0]
    factor, unit = part_unit(drawn.max(initial=0.0))
    line = 0.14  # inches from plane to plane
    row = len(planes) * line + 0.1
    figure, axes = page_figure(row * len(runs) + 0.4)
    ax = axes[0, 0]
    low, high = (drawn.min() / 1.3, drawn.max()) if drawn.size else (0.1, 1.0)
    # The room of the texts beside the largest errors.
    high *= (high / low) ** (0.18 if np.any(in_noise) else 0.12)
    filled, open_, stroke = (
        {"linestyle": "none", "markersize": size} for size in (4.5, 4.5, 9.0)
    )
    # Taller than the symbols and above them: the rms error is often that of the noise.
    stroke |= {"marker": "|", "color": MUTED, "markeredgewidth": 1.3, "zorder": 4}
    for number in range(len(runs)):
        if number:
            ax.axhline(number - 0.5, **GRID)
        for index, plane in enumerate(planes):
            style = stokes_style(plane.removeprefix("Stokes "), index)
            color, marker = style["color"], style["marker"]
            y = number + (index - 0.5 * (len(planes) - 1)) * line / row
            values = [v[number, index] * factor for v in (largest, rms, noise)]
            shown = [value if value > 0 else np.nan for value in values]
            ax.plot(shown[:2], [y, y], color=color, linewidth=0.8, alpha=0.6)
            ax.plot(shown[2], y, **stroke)
            ax.plot(shown[1], y, marker=marker, color=color, mfc="white", **open_)
            ax.plot(shown[0], y, marker=marker, color=color, **filled)
            at = shown[0] if values[0] > 0 else low * factor
            text = number_text(values[0], 2, all_digits=True)
            text = f"{text}\N{NO-BREAK SPACE}{unit}"
            # As parts of the axis, which is about 5 inches wide.
            length = (0.1 + 0.07 * len(text)) / 5.0
            if at < values[2] < at * (high / low) ** length:
                at = values[2]  # The mark of the noise would lie in the text.
            if in_noise[number][index]:
                at = np.nanmax([*shown[1:], low * factor])
                text = "in the noise"
            if np.isfinite(values[0]) or in_noise[number][index]:
                ax.annotate(
                    text,
                    (at, y),
                    (5.0, -0.5),
                    textcoords="offset points",
                    va="center",
                    fontsize=TEXT_SIZE,
                    color=INK,
                )
    ax.set_xlim(low * factor, high * factor)
    ax.set_ylim(len(runs) - 0.5, -0.5)
    logarithmic_axis(ax, "x")
    ax.set_xlabel(f"{name} ({unit})")
    names = [wrap_text(run, 1.7) for run in runs]
    ax.set_yticks(range(len(runs)), labels=names)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", **GRID)
    ax.set_axisbelow(True)
    handles = [
        Line2D(
            [], [], label=plane, color=style["color"], marker=style["marker"], **filled
        )
        for plane, style in (
            (plane, stokes_style(plane.removeprefix("Stokes "), index))
            for index, plane in enumerate(planes)
        )
    ]
    grey = {"color": MUTED, "marker": "o"}
    handles += [
        Line2D([], [], label="filled: the largest", **grey, **filled),
        Line2D([], [], label="open: the rms", mfc="white", **grey, **open_),
    ]
    if np.isfinite(noise).any():
        handles.append(Line2D([], [], label="rms from the noise", **stroke))
    finish_figure(figure, title, subtitle, explanation, handles)
    return figure


@in_report_style
def plot_error_of_angular_scales(
    curves,
    title,
    subtitle=None,
    explanation=None,
    beam=None,
    shortest_baseline=None,
):
    """The error of an image as a part of the known sky, against the angular scale.

    Parameters
    ----------
    curves : list of (str, numpy.ndarray, numpy.ndarray, numpy.ndarray or None)
        The Stokes plane, the angular scales in radians, and the rms of the error and of
        the noise there
        (:func:`~astroviper.processing_functions.image_analysis.known_sky_comparison.rms_at_angular_scales`)
        divided by that of the known sky; ``None`` for a noise that is not known.
    title, subtitle, explanation : str, optional
    beam : array_like, [3], optional
        Restoring beam in radians: a mark at the mean of its two axes.
    shortest_baseline : float, optional
        In wavelengths: a mark at the angular scale that belongs to it, or a sentence if
        this scale is much larger than the image. No baseline measures structures that are
        larger.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib.lines import Line2D

    scales = np.concatenate([curve[1] for curve in curves])
    unit, factor = angle_unit(float(np.sqrt(scales.min() * scales.max())), beam=True)
    ratios = np.concatenate([curve[2] for curve in curves])
    largest = float(ratios.max())
    limit = _LARGEST_PART if ratios.min() <= _LARGEST_PART else np.inf
    part_factor, part_name = part_unit(min(largest, limit))

    def shown(ratio):
        return np.where((ratio > 0) & (ratio <= limit), ratio, np.nan) * part_factor

    figure, axes = page_figure(2.5)
    ax = axes[0, 0]
    handles = []
    of_noise = {"linestyle": (0, (1, 1.5)), "linewidth": 1.2}
    for index, (stokes, scale, ratio, noise) in enumerate(curves):
        style = stokes_style(stokes, index)
        ax.plot(scale * factor, shown(ratio), markersize=3.5, linewidth=1.2, **style)
        handles.append(_line_handle(style, f"Stokes {stokes}"))
        if noise is not None:
            ax.plot(scale * factor, shown(noise), color=style["color"], **of_noise)
    low, high = scales.min() * factor, scales.max() * factor
    notes, marks = [explanation] if explanation else [], []
    if any(noise is not None for *_, noise in curves):
        handles.append(Line2D([], [], color=MUTED, label="noise", **of_noise))
        notes.append("A line on the dotted one of its colour is noise alone.")
    if largest > 0.3:
        ax.axhline(part_factor, color=MUTED, linewidth=0.8)
        notes.append("Grey line: an error as large as the true sky, 100 %.")
    if beam is not None:
        marks.append((float(np.sqrt(beam[0] * beam[1])), "restoring beam"))
    if shortest_baseline and factor / shortest_baseline > 2.0 * high:
        large_unit, large_factor = angle_unit(1.0 / shortest_baseline)
        notes.append(
            "The shortest baseline belongs to a larger scale than those shown, "
            f"{number_text(large_factor / shortest_baseline, 3)} {large_unit}."
        )
    elif shortest_baseline:
        marks.append((1.0 / shortest_baseline, "shortest baseline"))
        notes.append(
            "Scales larger than that of the shortest baseline are not measured: there the "
            "deconvolution has guessed the flux."
        )
    for scale, _ in marks:
        low, high = min(low, scale * factor), max(high, scale * factor)
    ax.set_xlim(low / 1.08, high * 1.08)
    logarithmic_axis(ax, "x")
    logarithmic_axis(ax, "y")
    bottom, top = ax.get_ylim()
    if largest > limit:
        notes.append(
            f"What is above {100 * limit:.0f} % is not drawn: the true sky has hardly "
            "anything at these scales."
        )
    # Room for the names of the marks above the lines, each in a line of its own.
    ax.set_ylim(bottom, top * (top / bottom) ** (0.03 + 0.11 * len(marks)))
    for index, (scale, name) in enumerate(marks):
        ax.axvline(scale * factor, **_LEVEL)
        side = "left" if (scale * factor) ** 2 < low * high else "right"
        ax.annotate(
            name,
            (scale * factor, 1.0),
            (4.0 if side == "left" else -4.0, -3.0 - 1.35 * TEXT_SIZE * index),
            xycoords=("data", "axes fraction"),
            textcoords="offset points",
            ha=side,
            va="top",
            fontsize=TEXT_SIZE,
            color=INK,
        )
    ax.set_xlabel(f"Angular scale ({unit})")
    ax.set_ylabel(
        "Rms of the difference as a part of\nthe rms of the true sky"
        + (f" ({part_name})")
    )
    _style_plot(ax)
    finish_figure(figure, title, subtitle, " ".join(notes) or None, handles)
    return figure


@in_report_style
def plot_source_fluxes(
    known, measured, noise, title, subtitle=None, explanation=None, unit="Jy"
):
    """The fluxes of sources in an image against those of the known sky.

    Parameters
    ----------
    known, measured : array_like, [n_sources]
        In ``unit``; the known fluxes are above 0.
    noise : array_like, [n_sources]
        Standard deviation of the noise at each source in ``unit``; NaN if it is not
        known.
    title, subtitle, explanation : str, optional
    unit : str, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    known, measured, noise = (
        np.asarray(values, dtype=np.float64) for values in (known, measured, noise)
    )
    factor, unit = brightness_unit(known.max(), unit)
    noise = np.nan_to_num(noise, nan=0.0)
    figure, axes = page_figure(2.7, 1, 2)
    look = {
        "linestyle": "none",
        "marker": "o",
        "markersize": 3.5,
        "color": COLORS[0],
        "ecolor": MUTED,
        "elinewidth": 0.8,
    }
    low, high = known.min() * factor / 1.3, known.max() * factor * 1.3
    ax = axes[0, 0]
    positive = measured > 0
    lower = np.minimum(noise, 0.9 * np.abs(measured))
    ax.errorbar(
        known[positive] * factor,
        measured[positive] * factor,
        np.stack([lower, noise])[:, positive] * factor,
        **look,
    )
    ax.plot([low, high], [low, high], **_LEVEL)
    ax.set_xlim(low, high)
    logarithmic_axis(ax, "x")
    logarithmic_axis(ax, "y")
    ax.set_ylabel(f"Measured flux ({unit})")
    ax = axes[0, 1]
    difference, bar = (measured - known) / known, noise / known
    reach = float(np.max(np.abs(difference) + bar))
    part_factor, part_name = part_unit(reach)
    ax.errorbar(known * factor, difference * part_factor, bar * part_factor, **look)
    ax.axhline(0.0, **_LEVEL)
    ax.set_xlim(low, high)
    logarithmic_axis(ax, "x")
    reach = 1.15 * (reach or 1.0) * part_factor
    ax.set_ylim(-reach, reach)
    linear_axis(ax)
    ax.set_ylabel(f"Difference / true flux ({part_name})")
    for ax in axes[0]:
        ax.set_xlabel(f"True flux ({unit})")
        _style_plot(ax)
    finish_figure(figure, title, subtitle, explanation)
    return figure


@in_report_style
def plot_source_spectral_indices(
    flux, known, measured, error, title, subtitle=None, explanation=None
):
    """The spectral indices of sources in an image against those of the known sky.

    Parameters
    ----------
    flux : array_like, [n_sources]
        The known fluxes in Jy, above 0.
    known, measured : array_like, [n_sources]
        The spectral indices.
    error : array_like, [n_sources]
        Standard deviation of ``measured``.
    title, subtitle, explanation : str, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    flux, known, measured, error = (
        np.asarray(values, dtype=np.float64)
        for values in (flux, known, measured, error)
    )
    factor, unit = brightness_unit(flux.max(), "Jy")
    figure, axes = page_figure(2.7, 1, 2)
    look = {
        "linestyle": "none",
        "marker": "o",
        "markersize": 3.5,
        "color": COLORS[0],
        "ecolor": MUTED,
        "elinewidth": 0.8,
    }
    ax = axes[0, 0]
    ax.errorbar(known, measured, error, **look)
    low = min(known.min(), (measured - error).min())
    high = max(known.max(), (measured + error).max())
    margin = 0.08 * (high - low) or 0.1
    ends = [low - margin, high + margin]
    ax.plot(ends, ends, **_LEVEL)
    ax.set_xlim(ends)
    ax.set_ylim(ends)
    linear_axis(ax, "x")
    linear_axis(ax)
    ax.set_xlabel("True spectral index")
    ax.set_ylabel("Spectral index of the image")
    ax = axes[0, 1]
    ax.errorbar(flux * factor, measured - known, error, **look)
    ax.axhline(0.0, **_LEVEL)
    ax.set_xlim(flux.min() * factor / 1.3, flux.max() * factor * 1.3)
    logarithmic_axis(ax, "x")
    reach = 1.15 * float(np.max(np.abs(measured - known) + error))
    ax.set_ylim(-reach, reach)
    linear_axis(ax)
    ax.set_xlabel(f"True flux ({unit})")
    ax.set_ylabel("Difference of the index (image \N{MINUS SIGN} true)")
    for ax in axes[0]:
        _style_plot(ax)
    finish_figure(figure, title, subtitle, explanation)
    return figure


# --------------------------------------------------------------------------------------
# Beams
# --------------------------------------------------------------------------------------


def point_spread_function_cross_sections(
    psf_plane, beam, cell_size, extent=None, n_samples=401
):
    """Cuts of a point spread function along the axes of its fitted Gaussian.

    The cuts pass through the peak of the PSF along the major axis, the minor
    axis and the diagonal between them (45 degrees from both). Between the
    pixels the PSF is interpolated with splines of order 5: it is smooth, and
    straight lines between its pixels would give it corners. The Gaussian is
    the fit evaluated on the same lines, scaled to the PSF peak. The axes follow
    the convention of
    :func:`~astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit.point_spread_function_gaussian_fit`:
    in the frame of the pixel axes ``(l, m)``, in radians, the major axis
    points along ``(sin(pa), -cos(pa))`` and the minor axis along
    ``(cos(pa), sin(pa))``.

    Parameters
    ----------
    psf_plane : numpy.ndarray, [n_l, n_m]
        One plane of the point spread function.
    beam : array_like, [3]
        Fitted ``[major, minor, pa]``: full widths at half maximum and position
        angle, radians.
    cell_size : array_like, [2]
        Pixel size along ``l`` and ``m``, radians (the sign is ignored).
    extent : float, optional
        Half length of the cuts, radians. Default three major axes, at most
        the distance from the peak to the nearest image edge.
    n_samples : int, optional
        Samples along each cut. Default 401.

    Returns
    -------
    dict
        ``{"major" | "minor" | "diagonal": {"offset", "psf", "gaussian",
        "fwhm"}}``: the offset from the peak along the cut (radians), the
        PSF and the Gaussian at those offsets, and the full width at half
        maximum of the Gaussian along the cut (radians).
    """
    from scipy.ndimage import map_coordinates

    psf_plane = np.asarray(psf_plane, dtype=np.float64)
    major, minor, pa = (float(value) for value in beam)
    delta_l, delta_m = (abs(float(value)) for value in cell_size)
    finite = np.where(np.isfinite(psf_plane), psf_plane, -np.inf)
    peak_l, peak_m = np.unravel_index(np.argmax(finite), psf_plane.shape)
    peak = psf_plane[peak_l, peak_m]
    if extent is None:
        edge = min(
            peak_l * delta_l,
            (psf_plane.shape[0] - 1 - peak_l) * delta_l,
            peak_m * delta_m,
            (psf_plane.shape[1] - 1 - peak_m) * delta_m,
        )
        extent = min(3.0 * major, edge)
    offset = np.linspace(-extent, extent, n_samples)
    # The splines need the pixels about the cuts only.
    first_l, first_m, stop_l, stop_m = (
        int(np.clip(centre + side * (extent / delta + 12), 0, n))
        for side in (-1, 1)
        for centre, delta, n in zip(
            (peak_l, peak_m), (delta_l, delta_m), psf_plane.shape, strict=True
        )
    )
    part = psf_plane[first_l:stop_l, first_m:stop_m]
    is_known = np.isfinite(part).astype(np.float64)
    part = np.nan_to_num(part)
    major_axis = np.array([np.sin(pa), -np.cos(pa)])
    minor_axis = np.array([np.cos(pa), np.sin(pa)])
    cuts = {}
    for name, direction, angle in (
        ("major", major_axis, 0.0),
        ("minor", minor_axis, 0.5 * np.pi),
        ("diagonal", (major_axis + minor_axis) / np.sqrt(2.0), 0.25 * np.pi),
    ):
        pixels = np.array(
            [
                peak_l - first_l + offset * direction[0] / delta_l,
                peak_m - first_m + offset * direction[1] / delta_m,
            ]
        )
        values = map_coordinates(part, pixels, order=5, cval=np.nan)
        values[map_coordinates(is_known, pixels, order=1) < 1.0 - 1e-6] = np.nan
        # 1 / FWHM**2 along a line at ``angle`` from the major axis
        inverse_square = (np.cos(angle) / major) ** 2 + (np.sin(angle) / minor) ** 2
        gaussian = peak * np.exp(-4.0 * np.log(2.0) * offset**2 * inverse_square)
        cuts[name] = {
            "offset": offset,
            "psf": values,
            "gaussian": gaussian,
            "fwhm": 1.0 / np.sqrt(inverse_square),
        }
    return cuts


@in_report_style
def plot_point_spread_function(
    psf_plane,
    l,  # noqa: E741
    m,
    beam,
    title="Point spread function",
    subtitle=None,
    given_beam=None,
):
    """The point spread function and the Gaussian fitted to its main lobe: an image with
    the sidelobes, one of the centre, and cuts through the peak along the axes of the
    Gaussian (:func:`point_spread_function_cross_sections`).

    Parameters
    ----------
    psf_plane : numpy.ndarray, [n_l, n_m]
    l, m : array_like
        Coordinates of the pixels in radians.
    beam : array_like, [3]
        Fitted ``[major, minor, pa]``: full widths at half maximum and position angle,
        radians.
    title, subtitle : str, optional
    given_beam : array_like, [3], optional
        The restoring beam of a run that got one. It is drawn beside the fitted Gaussian,
        which is the restoring beam of a run without it.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse
    from matplotlib.patheffects import Normal, Stroke

    fitted = {"color": COLORS[1], "linestyle": "--", "linewidth": 1.3}
    given = {"color": INK, "linestyle": (0, (1.2, 1.2)), "linewidth": 1.5}
    ellipses = [(beam, "#56B4E9", (0, (4, 2)))]
    if given_beam is not None:
        ellipses.append((given_beam, "white", (0, (1.2, 1.2))))
    psf_plane = np.asarray(psf_plane, dtype=np.float64)
    l, m = (np.asarray(axis, dtype=np.float64) for axis in (l, m))  # noqa: E741
    cell_size = (l[1] - l[0], m[1] - m[0])
    cuts = point_spread_function_cross_sections(psf_plane, beam, cell_size)
    peak = np.unravel_index(np.nanargmax(psf_plane), psf_plane.shape)
    largest = float(psf_plane[peak])
    names = {
        "major": "Along the major axis",
        "minor": "Along the minor axis",
        "diagonal": "45\N{DEGREE SIGN} from both axes",
    }
    # Two images with their numbers and color bars fill the width of the figure.
    widest = 2.35
    figure, axes = page_figure(
        4.42,
        # Two nested rows, each with its own widths.
        mosaic=[[[["field", "core"]]], [[list(names)]]],
        height_ratios=[2.62, 1.6],
    )
    drawn, frames = [], []
    for name, n_beams, text in (
        ("field", 15.0, "The centre and the sidelobes"),
        ("core", 1.8, "The main lobe"),
    ):
        ax = axes[name]
        chosen = [
            slice(max(centre - reach, 0), centre + reach + 1)
            for centre, reach in zip(
                peak,
                (max(4, int(n_beams * beam[0] / abs(cell))) for cell in cell_size),
                strict=True,
            )
        ]
        frame = sky_frame(l[chosen[0]] - l[peak[0]], m[chosen[1]] - m[peak[1]])
        plane = psf_plane[tuple(chosen)] / largest
        panel = {
            "plane": plane,
            "quantity": "Response, peak = 1",
            "unit": "",
            "signed": name == "field",
            "stretch": "asinh" if name == "field" else "linear",
            "limit": 1.0,
        }
        if name == "core":
            panel["contours"] = [(plane, [0.5], "-")]
        size = size_in_box(frame, widest, widest)
        frames.append(frame)
        drawn.append(_draw_panel(figure, ax, panel, frame, size, row_height=widest))
        ax.set_xlabel(f"Offset to the east ({frame.unit})")
        ax.set_ylabel(f"Offset to the north ({frame.unit})")
        panel_title(ax, text, size[0] + 0.6)
        for shown, color, dash in ellipses if name == "core" else ():
            ax.add_patch(
                Ellipse(
                    (0.0, 0.0),
                    shown[1] * frame.factor,
                    shown[0] * frame.factor,
                    # l grows to the left: (sin, cos) of the angle along (l, m)
                    angle=-np.rad2deg(shown[2]),
                    facecolor="none",
                    edgecolor=color,
                    linestyle=dash,
                    linewidth=1.4,
                    path_effects=[Stroke(linewidth=2.4, foreground="black"), Normal()],
                    zorder=4,
                )
            )
    unit, factor = angle_unit(beam[0], beam=True)
    for name, text in names.items():
        ax, cut = axes[name], cuts[name]
        offset = cut["offset"] * factor
        ax.axhline(0.0, color=MUTED, linewidth=0.5)
        ax.plot(offset, cut["psf"] / largest, color=COLORS[0], linewidth=1.3)
        ax.plot(offset, cut["gaussian"] / largest, **fitted)
        if given_beam is not None:
            angle = beam[2] + {"major": 0.0, "minor": 90.0, "diagonal": 45.0}[name] * (
                np.pi / 180.0
            )
            width = _width_along(given_beam, angle)
            profile = np.exp(-4.0 * np.log(2.0) * (cut["offset"] / width) ** 2)
            ax.plot(offset, profile, **given)
        width = number_text(cut["fwhm"] * factor, 3)
        panel_title(ax, f"{text}\nfitted width {width} {unit}")
        ax.set_xlabel(f"Offset ({unit})")
        ax.tick_params(labelleft=name == "major")
        ax.set_ylim(
            min(-0.1, 1.1 * min(np.nanmin(c["psf"]) / largest for c in cuts.values())),
            1.08,
        )
        _style_plot(ax)
    axes["major"].set_ylabel("Response, peak = 1")
    explanation = [
        "Upper right: the solid white line is half of the peak of the point spread "
        f"function, the dashed blue ellipse that of the fitted Gaussian ({beam_text(beam)})"
        + (
            ", which is the restoring beam."
            if given_beam is None
            else ", the dotted white ellipse the restoring beam, which was given to the run "
            f"({beam_text(given_beam)})."
        ),
        "The widths are full widths at half maximum.",
        *_notes_on_dots(drawn),
    ]
    handles = [
        Line2D([], [], color=COLORS[0], label="point spread function"),
        Line2D([], [], label="fitted Gaussian", **fitted),
    ]
    if given_beam is not None:
        handles.append(Line2D([], [], label="restoring beam that was given", **given))
    subtitle = _with_stretch(subtitle, *frames)
    finish_figure(figure, title, subtitle, " ".join(explanation), handles)
    return figure


def _width_along(beam, angle):
    """The full width at half maximum of a beam ``[major, minor, position angle]`` along
    a line with the position angle ``angle``, in radians."""
    major, minor, position_angle = (float(value) for value in beam)
    along = np.cos(angle - position_angle) / major
    across = np.sin(angle - position_angle) / minor
    return 1.0 / np.hypot(along, across)


@in_report_style
def plot_restoring_beam_axes(
    frequency, beams, restoring_beam=None, not_contained=None, subtitle=None
):
    """The Gaussian fitted to the point spread function of each channel: its axes and its
    position angle, and those of a common restoring beam.

    Parameters
    ----------
    frequency : array_like, [n_frequency]
        Hz.
    beams : array_like, [n_frequency, 3]
        ``[major, minor, pa]`` of the fits in radians; NaN for a channel without a fit.
    restoring_beam : array_like, [3], optional
        ``[major, minor, pa]`` in radians, if the image was restored to one beam.
    not_contained : array_like of bool, [n_frequency], optional
        The channels whose beam the restoring beam does not contain.
    subtitle : str, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    beams = np.asarray(beams, dtype=np.float64)
    figure, axes = page_figure(1.75, 1, 3)
    common = np.full(3, np.nan) if restoring_beam is None else np.array(restoring_beam)
    unit, factor = angle_unit(
        np.nanmax(np.append(beams[:, 0], common[0]), initial=0.0), beam=True
    )
    # An angle and the same angle plus half a turn are one position: all are given near
    # that of the restoring beam or of the first fit.
    angles = np.append(common[2], beams[:, 2])
    near = angles[np.isfinite(angles)][0] if np.isfinite(angles).any() else 0.0
    near = (near + 0.5 * np.pi) % np.pi - 0.5 * np.pi
    turned = near + (beams[:, 2] - near + 0.5 * np.pi) % np.pi - 0.5 * np.pi
    missing = np.zeros(len(beams), dtype=bool)
    if not_contained is not None:
        missing = np.asarray(not_contained, dtype=bool)
    gapped = _gaps_broken(frequency)
    fits, level = {**line_style(0), "linestyle": "-"}, {"color": INK, "linestyle": "--"}
    cross = {"linestyle": "none", "marker": "x", "markersize": 7, "color": COLORS[4]}
    for ax, name, values, target, unit_name in zip(
        axes[0],
        ("Major axis", "Minor axis", "Position angle"),
        (beams[:, 0] * factor, beams[:, 1] * factor, np.rad2deg(turned)),
        (common[0] * factor, common[1] * factor, np.rad2deg(near)),
        (unit, unit, "degrees"),
        strict=True,
    ):
        x = frequency_axis(ax, frequency, n_ticks=3)
        _draw_line(ax, gapped(x), gapped(values), fits)
        if restoring_beam is not None:
            ax.axhline(target, linewidth=1.2, **level)
        if missing.any():
            ax.plot(x[missing], values[missing], **cross)
        ax.set_ylabel(f"{name} ({unit_name})")
        _style_plot(ax)
    handles = [_line_handle(fits, "fit of each channel", len(beams))]
    if restoring_beam is not None:
        handles.append(_line_handle({**level, "marker": ""}, "restoring beam"))
    if missing.any():
        handles.append(_line_handle(cross, "does not fit into the restoring beam"))
    finish_figure(
        figure,
        "Beam of each channel",
        subtitle,
        "The beam is the Gaussian fitted to the point spread function; its axes are full "
        "widths at half maximum, its position angle is from north through east.",
        handles,
    )
    return figure


# --------------------------------------------------------------------------------------
# Spectra and convergence
# --------------------------------------------------------------------------------------


@in_report_style
def plot_cycle_convergence(
    planes, title, subtitle=None, unit="Jy/beam", explanation=None
):
    """The imaging cycles of a deconvolution: the largest residual at the start of each
    cycle and at the end, the iterations of each model update, the flux of the model after
    it and, if the mask changes, the number of its pixels.

    Planes of one channel are the lines of common panels, with the flux of Stokes I and
    that of the other planes apart. With more channels each Stokes parameter has a row of
    panels, with a line for each channel. Of more channels than there are looks of lines
    only two can be told from the others: that with the most flux in the model and that
    with the largest residual at the end, both of the first Stokes parameter. A mask that
    changes leaves room for the planes of one Stokes parameter only.

    Parameters
    ----------
    planes : list of dict
        For each plane ``"stokes"`` and ``"channel"``, its name as ``"channel 7"``;
        ``"peak"``, the largest absolute residual inside of the mask at the start of
        each model update and, last, of the final residual; ``"cycle_threshold"``, the
        level of each model update; ``"threshold"``, the threshold of the run or None;
        ``"iterations"`` and ``"model_flux"`` of each model update; and optionally for
        each of them ``"refinement_threshold"``, the lower level for the point sources
        that the model has already, and ``"mask_pixels"``, the number of the pixels of
        the mask.
    title : str
    subtitle : str, optional
    unit : str, optional
        Of the residual and of the thresholds.
    explanation : str, optional
        A text behind the one that the function makes.

    Returns
    -------
    matplotlib.figure.Figure
    """
    channels = list(dict.fromkeys(plane["channel"] for plane in planes))
    stokes = list(dict.fromkeys(plane["stokes"] for plane in planes))
    one_channel = len(channels) == 1
    thin = not one_channel and len(channels) > len(COLORS)

    # Dashes are for the levels: the lines differ by their marks.
    if one_channel:
        looks = {
            label: stokes_style(label, index) for index, label in enumerate(stokes)
        }
        names = {label: f"Stokes {label}" for label in stokes}
    elif thin:
        looks, names = _looks_of_many_channels(
            channels, [plane for plane in planes if plane["stokes"] == stokes[0]]
        )
        # The lines that are told from the others lie above them.
        planes = sorted(planes, key=lambda plane: plane["channel"] in names)
    else:
        names = {label: label for label in channels}
        looks = {label: line_style(index) for index, label in enumerate(channels)}
    if not thin:
        # The first lines are wider: of two that lie on each other both are seen.
        widths = np.linspace(1.0, 0.0, len(looks)) if len(looks) > 1 else [0.0]
        for look, wider in zip(looks.values(), widths, strict=True):
            look["linewidth"] = 1.2 + 1.2 * wider
            look["markersize"] = 3.5 + 3.0 * wider
    looks = {label: {**look, "linestyle": "-"} for label, look in looks.items()}
    look_of = "stokes" if one_channel else "channel"

    has_mask = any(len(set(plane.get("mask_pixels", ()))) > 1 for plane in planes)
    if has_mask and not one_channel and len(stokes) > 1:
        raise ValueError(
            "The figure of several channels with a mask that changes has room for one "
            f"Stokes parameter; got {', '.join(stokes)}."
        )
    # The panels: what is drawn, the planes of the panel and its title.
    if one_channel:
        others = [plane for plane in planes if plane["stokes"] != "I"]
        apart = 0 < len(others) < len(planes)
        panels = [
            ("peak", planes, "Largest residual"),
            ("iterations", planes, "Iterations"),
        ]
        if apart:
            of_others = " and ".join(
                ", ".join(plane["stokes"] for plane in others).rsplit(", ", 1)
            )
            first = [plane for plane in planes if plane["stokes"] == "I"]
            panels += [
                ("model_flux", first, "Flux of the model, Stokes I"),
                ("model_flux", others, f"Flux of the model, Stokes {of_others}"),
            ]
        else:
            panels.append(("model_flux", planes, "Flux of the model"))
    else:
        panels = [
            (
                kind,
                [p for p in planes if p["stokes"] == label],
                f"Stokes {label}: {text}",
            )
            for label in stokes
            for kind, text in (
                ("peak", "largest residual"),
                ("iterations", "iterations"),
                ("model_flux", "flux of the model"),
            )
        ]
    if has_mask:
        name = "" if one_channel else f"Stokes {stokes[0]}: "
        text = f"{name}pixels of the mask"
        panels.insert(2, ("mask_pixels", planes, text[0].upper() + text[1:]))
    n_columns = 2 if len(panels) == 4 else 3
    n_rows = int(np.ceil(len(panels) / n_columns))
    if len(panels) == 5:
        figure, axes = page_figure(
            1.75 * n_rows + 0.1, mosaic=[[*"001122"], [*"333444"]]
        )
        axes = [axes[str(number)] for number in range(5)]
    else:
        figure, axes = page_figure(1.75 * n_rows + 0.1, n_rows, n_columns)
        axes = list(axes.flat)
    for number, (ax, (kind, shown, text)) in enumerate(zip(axes, panels, strict=True)):
        if kind == "peak":
            _draw_largest_residuals(ax, shown, looks, look_of, unit)
        else:
            _draw_model_updates(ax, shown, looks, look_of, kind)
        panel_title(ax, text)
        if not one_channel and not has_mask and number + n_columns < len(panels):
            ax.set_xlabel("")
        _style_plot(ax)
    notes = [
        "The residual is that inside of the mask at the start of each imaging cycle "
        "(cycle 0: the dirty image) and at the end; each cycle has one model update."
    ]
    if any(len(plane["cycle_threshold"]) for plane in planes):
        notes.append("Dashed steps: level to which a model update cleans.")
    if any(np.isfinite(_refinement_levels(plane)).any() for plane in planes):
        notes.append(
            "Dash-dotted steps: the lower level, to which it cleans the point sources that "
            "the model has already (refinement_threshold_per_cycle)."
        )
    if any(plane.get("threshold") for plane in planes):
        notes.append("Dotted: threshold of the run.")
    notes.append("Flux: the sum of the model, which is the sky times the primary beam.")
    if explanation:
        notes.append(explanation)
    handles = [_line_handle(looks[label], name) for label, name in names.items()]
    if thin:
        numbers = ", ".join(name.removeprefix("channel ") for name in channels)
        notes.append(f"The lines are those of channels {numbers}.")
        others = next(look for label, look in looks.items() if label not in names)
        handles.append(_line_handle(others, "the other channels"))
    finish_figure(figure, title, subtitle, " ".join(notes), handles)
    return figure


def _looks_of_many_channels(channels, planes):
    """The lines of :func:`plot_cycle_convergence` for more channels than there are looks
    of lines: ``{channel: look}``, and the names ``{channel: text}`` of the two that can be
    told from the others. ``planes`` are those of one Stokes parameter."""
    thin_line = {"color": COLORS[0], "linewidth": 0.7, "alpha": 0.4, "marker": ""}
    looks = dict.fromkeys(channels, thin_line)
    ends = np.array(
        [
            [
                np.abs(plane[kind][-1]) if len(plane[kind]) else np.nan
                for plane in planes
            ]
            for kind in ("model_flux", "peak")
        ],
        dtype=np.float64,
    )
    names = {}
    for values, text, look in (
        (ends[0], "the most flux in the model", {"marker": "", "linewidth": 2.2}),
        (ends[1], "the largest residual at the end", {"marker": "s", "linewidth": 1.0}),
    ):
        if not np.isfinite(values).any():
            continue
        channel = planes[int(np.nanargmax(values))]["channel"]
        if channel in names:
            looks[channel] = {**looks[channel], "marker": "s"}
            names[channel] += f" and {text}"
        else:
            looks[channel] = {"color": INK, "alpha": 1.0, **look}
            names[channel] = f"{channel}: {text}"
    return looks, names


def _draw_largest_residuals(ax, planes, looks, look_of, unit):
    """The panel of the largest residuals of :func:`plot_cycle_convergence`, with the
    level of each model update and the threshold of the run."""
    peaks = [np.abs(np.asarray(plane["peak"], dtype=np.float64)) for plane in planes]
    factor, name = brightness_unit(
        max(np.nanmax(peak, initial=0.0) for peak in peaks), unit
    )
    for plane, peak in zip(planes, peaks, strict=True):
        look = looks[plane[look_of]]
        cycles = np.arange(peak.size)
        _draw_line(ax, cycles, np.where(peak > 0, peak, np.nan) * factor, look)
        levels = {"color": look["color"], "alpha": min(look.get("alpha", 0.8), 0.8)}
        for steps, dashes in (
            (np.asarray(plane["cycle_threshold"], dtype=np.float64), "--"),
            (_refinement_levels(plane), "-."),
        ):
            if np.isfinite(steps).any():
                ax.step(
                    np.arange(steps.size + 1),
                    np.append(steps, steps[-1]) * factor,
                    where="post",
                    linestyle=dashes,
                    linewidth=0.7,
                    **levels,
                )
        threshold = plane.get("threshold")
        if threshold is not None and threshold > 0:
            ax.axhline(threshold * factor, linestyle=":", linewidth=1.2, **levels)
    if any(np.any(peak > 0) for peak in peaks):
        logarithmic_axis(ax)
    count_axis(ax, *(np.arange(peak.size) for peak in peaks), name="x", most=6)
    ax.set_xlim(left=-0.03 * ax.get_xlim()[1])
    ax.set_xlabel("Imaging cycle")
    ax.set_ylabel(f"|Residual| ({name})")


def _refinement_levels(plane):
    """The lower level of each model update of a plane of :func:`plot_cycle_convergence`,
    NaN where it has one level."""
    level = np.asarray(plane["cycle_threshold"], dtype=np.float64)
    lower = np.asarray(plane.get("refinement_threshold", ()), dtype=np.float64)
    if lower.shape != level.shape:
        return np.full(level.shape, np.nan)
    return np.where(lower < level, lower, np.nan)


def _draw_model_updates(ax, planes, looks, look_of, kind):
    """A panel of :func:`plot_cycle_convergence` with the ``"iterations"``, the
    ``"model_flux"`` or the ``"mask_pixels"`` of each model update."""
    values = [np.asarray(plane[kind], dtype=np.float64) for plane in planes]
    factor, name = 1.0, None
    if kind == "model_flux":
        largest = max(np.nanmax(np.abs(value), initial=0.0) for value in values)
        factor, name = brightness_unit(largest, "Jy")
    for plane, value in zip(planes, values, strict=True):
        updates = np.arange(1, value.size + 1)
        _draw_line(ax, updates, value * factor, looks[plane[look_of]])
    if kind == "mask_pixels":
        # A mask can grow from one source to a large part of the image.
        if min(np.nanmin(value, initial=1.0) for value in values) > 0:
            logarithmic_axis(ax)
        ax.set_ylabel("Pixels")
    elif name is None:
        count_axis(ax, *values)
        ax.set_ylabel("Iterations")
    else:
        ax.set_ylabel(f"Flux ({name})")
    count_axis(ax, *([value.size] for value in values), name="x", most=6)
    ax.set_xlim(left=0.8)  # The first model update is number 1.
    ax.set_xlabel("Model update")


@in_report_style
def plot_fit_of_the_model(lines, title, subtitle=None):
    """How well the model fits the visibilities: chi squared after each residual update,
    divided by the number of the real values that it sums.

    Parameters
    ----------
    lines : list of dict
        For each line its ``"name"`` in the legend, its ``"values"``, one for each
        residual update, and optionally ``"is_estimate"``, which of them are estimates from
        the images. They have open circles.
    title : str
    subtitle : str, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    figure, axes = page_figure(2.3)
    ax = axes[0, 0]
    thin = len(lines) > len(COLORS)
    looks = [
        {"color": COLORS[0], "linewidth": 0.7, "alpha": 0.5, "marker": ""}
        if thin
        else {**line_style(index), "linestyle": "-"}
        for index in range(len(lines))
    ]
    values = [np.asarray(line["values"], dtype=np.float64) for line in lines]
    has_estimates = False
    for value, look, line in zip(values, looks, lines, strict=True):
        _draw_line(ax, np.arange(value.size), np.where(value > 0, value, np.nan), look)
        is_estimate = line.get("is_estimate")
        if is_estimate is not None and np.any(is_estimate & (value > 0)):
            has_estimates = True
            ax.plot(
                np.flatnonzero(is_estimate),
                value[is_estimate],
                linestyle="none",
                marker="o",
                markersize=6.0,
                markerfacecolor="white",
                markeredgecolor=look["color"],
                zorder=3,
            )
    ax.axhline(1.0, **_LEVEL)
    logarithmic_axis(ax)
    count_axis(ax, *(np.arange(value.size) for value in values), name="x", most=10)
    ax.set_xlim(left=-0.03 * ax.get_xlim()[1])
    ax.set_xlabel("Residual update (0: that of the dirty image)")
    ax.set_ylabel("Chi squared / number of values")
    _style_plot(ax)
    handles = [
        _line_handle(look, line["name"])
        for look, line in zip(looks, lines, strict=True)
        if not thin
    ]
    handles.append(_line_handle(_LEVEL, "noise alone, if the weights are 1 / noise²"))
    finish_figure(
        figure,
        title,
        subtitle,
        "The sum of the squares of the residual visibilities times their weights, divided "
        "by the number of their real and imaginary parts."
        + (f" One line for each of {len(lines)} planes." if thin else "")
        + " Open circle: only a part of the last change of the sky model was kept, and the "
        "value is an estimate from the images, which is good if the weights are nearly "
        "natural."
        * has_estimates
        + " A value that stays far above 1 means that the beams, the calibration or the "
        "sky model do not fit the data; the largest residual alone does not show this.",
        handles,
    )
    return figure


@in_report_style
def plot_spectra(
    frequency, values, stokes, title, quantity, unit, subtitle=None, explanation=None
):
    """One panel per Stokes plane of a quantity against frequency.

    Parameters
    ----------
    frequency : array_like, [n_frequency]
        Hz.
    values : array_like, [n_frequency, n_stokes]
    stokes : list of str
        The Stokes labels of the columns of ``values``.
    title : str
    quantity : str
        The quantity in words.
    unit : str
        Of ``values``, as ``"Jy/beam"``.
    subtitle, explanation : str, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    values = np.asarray(values, dtype=np.float64).reshape(len(frequency), len(stokes))
    factor, unit = brightness_unit(np.nanmax(np.abs(values), initial=0.0), unit)
    n_columns = min(2, len(stokes))
    n_rows = int(np.ceil(len(stokes) / n_columns))
    figure, axes = page_figure(1.7 * n_rows + 0.3, n_rows, n_columns)
    for ax in axes.flat[len(stokes) :]:
        ax.set_visible(False)
    for index, (ax, label) in enumerate(zip(axes.flat, stokes, strict=False)):
        x = frequency_axis(ax, frequency)
        _draw_line(
            ax, x, values[:, index] * factor, stokes_style(label, index), linestyle="-"
        )
        panel_title(ax, f"Stokes {label}")
        _style_plot(ax)
        if index % n_columns == 0:
            ax.set_ylabel(f"{quantity} ({unit})")
        if index + n_columns < len(stokes):
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
    finish_figure(figure, title, subtitle, explanation)
    return figure


@in_report_style
def plot_spectra_of_sources(
    frequency,
    values,
    names,
    stokes,
    title,
    quantity="Brightness",
    unit="Jy/beam",
    subtitle=None,
    explanation=None,
    noise=None,
):
    """A quantity of several sources against frequency: a row for each source, with the
    first Stokes plane on the left, and with the others, which are often much fainter, in a
    panel of their own on the right. Images of one plane have two sources in a row.

    Parameters
    ----------
    frequency : array_like, [n_frequency]
        Hz.
    values : array_like, [n_source, n_frequency, n_stokes]
    names : list of str
        The titles of the panels.
    stokes : list of str
    title, quantity, unit, subtitle, explanation
        As for :func:`plot_spectra`.
    noise : array_like, [n_source, n_frequency, n_stokes], optional
        That of the ``values``, for a band about 0 with the largest one of the planes of a
        panel. A band that would be narrower than a line is left out.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib.patches import Patch

    values = np.asarray(values, dtype=np.float64)
    noise = np.full(values.shape, np.nan) if noise is None else np.asarray(noise)
    looks = {
        label: {**stokes_style(label, index), "linestyle": "-"}
        for index, label in enumerate(stokes)
    }
    panels = [(name, index, [0]) for index, name in enumerate(names)]
    if len(stokes) > 1:
        others = list(range(1, len(stokes)))
        name = (
            f"Stokes {', '.join(stokes[1:-1])}{' and ' * (len(others) > 1)}{stokes[-1]}"
        )
        panels = [
            panel
            for of_first in panels
            for panel in (of_first, (name, of_first[1], others))
        ]
    n_columns = min(2, len(panels))
    n_rows = int(np.ceil(len(panels) / n_columns))
    figure, axes = page_figure(1.6 * n_rows + 0.3, n_rows, n_columns)
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    has_band = False
    for number, (ax, (name, index, planes)) in enumerate(
        zip(axes.flat, panels, strict=False)
    ):
        shown = values[index][:, planes]
        factor, unit_name = brightness_unit(np.nanmax(np.abs(shown), initial=0.0), unit)
        x = frequency_axis(ax, frequency)
        ax.axhline(0.0, color=GRID["color"], linewidth=0.8, zorder=0)
        # The first plane lies above the others.
        for plane in reversed(planes):
            look = looks[stokes[plane]]
            _draw_line(ax, x, values[index, :, plane] * factor, look)
        edge = np.max(np.nan_to_num(noise[index][:, planes]), axis=1) * factor
        bottom, top = ax.get_ylim()
        # A panel is about an inch high, and its lines are about a point wide.
        if 2.0 * edge.max(initial=0.0) > 2.0 / 72.0 * (top - bottom):
            ax.fill_between(x, -edge, edge, where=edge > 0, zorder=0.5, **_NOISE_BAND)
            has_band = True
        panel_title(ax, name, 7.0 / n_columns - 0.7)
        ax.set_ylabel(f"{quantity}\n({unit_name})")
        if number + n_columns < len(panels):
            ax.set_xlabel("")
        _style_plot(ax)
    handles = [
        _line_handle(look, f"Stokes {label}", len(frequency))
        for label, look in looks.items()
    ]
    handles = handles if len(stokes) > 1 else []
    if has_band:
        handles.append(Patch(label="\N{PLUS-MINUS SIGN} the noise", **_NOISE_BAND))
    finish_figure(figure, title, subtitle, explanation, handles or None)
    return figure


# The look of the noise about 0.
_NOISE_BAND = {"facecolor": "#B8B8B8", "edgecolor": "none", "linewidth": 0}


def _channel_edges(x):
    """The edges of the channels at ``x``, half a channel from their centres."""
    return np.concatenate(
        [[1.5 * x[0] - 0.5 * x[1]], (x[:-1] + x[1:]) / 2, [1.5 * x[-1] - 0.5 * x[-2]]]
    )


@in_report_style
def plot_continuum_selection(
    frequency,
    spectrum,
    continuum_channel_ranges,
    positive_threshold,
    negative_threshold,
    corrected_median,
    title="Channels of the continuum",
    subtitle=None,
    quantity="Spectrum",
):
    """A spectrum with the continuum channels selected on it: the selected
    ranges shaded, the thresholds of the selection and its corrected median.

    Parameters
    ----------
    frequency : array_like, [n_channels]
        Hz, at least two channels.
    spectrum : array_like, [n_channels]
        The spectrum the selection read.
    continuum_channel_ranges : list of [start, stop)
        Channel ranges of the selection.
    positive_threshold, negative_threshold, corrected_median : float
        The selection's thresholds and its corrected median, in the units of
        ``spectrum``.
    title, subtitle : str, optional
    quantity : str, optional
        Label of the spectrum (with its units).

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    figure, axes = page_figure(2.4)
    ax = axes[0, 0]
    x = frequency_axis(ax, frequency, n_ticks=7)
    edges = _channel_edges(x)
    shade = {"facecolor": COLORS[2], "alpha": 0.25, "linewidth": 0}
    for start, stop in continuum_channel_ranges:
        ax.axvspan(edges[start], edges[stop], **shade)
    ax.plot(x, spectrum, color=COLORS[0], linewidth=1.0)
    for level, color, dash in (
        (positive_threshold, COLORS[4], "--"),
        (negative_threshold, COLORS[4], "--"),
        (corrected_median, INK, ":"),
    ):
        ax.axhline(level, color=color, linestyle=dash, linewidth=1.0)
    ax.set_ylabel(quantity)
    _style_plot(ax)
    finish_figure(
        figure,
        title,
        subtitle,
        "The channels of the continuum are chosen from those between the two thresholds.",
        [
            Line2D([], [], color=COLORS[0], linewidth=1.0, label="spectrum"),
            Patch(label="channels of the continuum", **shade),
            Line2D([], [], color=COLORS[4], linestyle="--", label="thresholds"),
            Line2D([], [], color=INK, linestyle=":", label="corrected median"),
        ],
    )
    return figure


@in_report_style
def plot_continuum_subtraction(
    frequency,
    mean_input,
    mean_output,
    continuum_time_fraction,
    polarization,
    title="Mean spectrum before and after the subtraction of the continuum",
    subtitle=None,
):
    """The mean spectrum before and after a continuum subtraction, per polarization.

    Parameters
    ----------
    frequency : array_like, [n_frequency]
        Hz, at least two channels.
    mean_input, mean_output : array_like, [n_frequency, n_polarization]
        The weighted mean visibilities over the times and baselines before and
        after the subtraction; their amplitudes are drawn.
    continuum_time_fraction : array_like, [n_frequency]
        The fraction of the times at which a channel is a continuum channel:
        shaded where it is 1, lighter where it is between 0 and 1.
    polarization : list of str
        The polarization labels of the columns.
    title, subtitle : str, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    n_polarization = len(polarization)
    mean_input = np.asarray(mean_input).reshape(len(frequency), n_polarization)
    mean_output = np.asarray(mean_output).reshape(len(frequency), n_polarization)
    fraction = np.asarray(continuum_time_fraction, dtype=np.float64)
    figure, axes = page_figure(
        1.5 * n_polarization + 0.3, n_polarization, 1, sharex=True
    )
    shades = [
        (fraction >= 1.0, {"alpha": 0.3}, "continuum at all times"),
        (
            (fraction > 0.0) & (fraction < 1.0),
            {"alpha": 0.12, "hatch": "///"},
            "continuum at some times",
        ),
    ]
    lines = [
        (mean_input, "-", COLORS[0], "before the subtraction"),
        (mean_output, "--", COLORS[1], "after the subtraction"),
    ]
    for index, (ax, label) in enumerate(zip(axes[:, 0], polarization, strict=True)):
        x = frequency_axis(ax, frequency, n_ticks=7)
        edges = _channel_edges(x)
        for level, look, _ in shades:
            changes = np.diff(np.concatenate([[0], level.astype(int), [0]]))
            for start, stop in zip(
                np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True
            ):
                ax.axvspan(
                    edges[start], edges[stop], color=COLORS[2], linewidth=0, **look
                )
        for values, dash, color, _ in lines:
            ax.plot(x, np.abs(values[:, index]), dash, color=color, linewidth=1.0)
        ax.set_ylabel(f"|{label}| (Jy)")
        if index + 1 < n_polarization:
            ax.set_xlabel("")
        _style_plot(ax)
    finish_figure(
        figure,
        title,
        subtitle,
        "Amplitude of the mean visibility over all times and baselines, with their "
        "weights.",
        [
            *(
                Line2D([], [], color=color, linestyle=dash, linewidth=1.0, label=label)
                for _, dash, color, label in lines
            ),
            *(
                Patch(
                    facecolor=COLORS[2],
                    edgecolor=COLORS[2],
                    linewidth=0,
                    label=label,
                    **look,
                )
                for level, look, label in shades
                if level.any()
            ),
        ],
    )
    return figure


# The panels of the "statistics" layout of plot_image_statistics, in drawing
# order: statistic -> panel title. ``n_pixels`` is left out.
_IMAGE_STATISTIC_PANELS = {
    "peak": "Value farthest from 0",
    "max": "Maximum",
    "min": "Minimum",
    "mean": "Mean",
    "median": "Median",
    "rms": "Rms",
    "std": "Standard deviation",
    "mad_sigma": "Robust noise (MAD)",
    "sum": "Sum over the pixels",
}
_POSITIVE_STATISTICS = ("rms", "std", "mad_sigma")
_IMAGE_NAMES = {
    "sky_restored": "restored image",
    "sky_restored_primary_beam_corrected": "restored image corrected for the beam",
    "sky_residual": "residual image",
    "sky_residual_primary_beam_corrected": "residual image corrected for the beam",
    "sky_model": "model image",
    "sky_dirty": "dirty image",
}
_IMAGE_STATISTICS_LAYOUTS = ("statistics", "spectral_windows", "consistency")


def _image_name(image_variable):
    """The name of an image variable of a run in words, as ``"residual image"``."""
    name = str(image_variable)
    return _IMAGE_NAMES.get(name.lower(), name.replace("_", " "))


def _statistic_name(statistic):
    """The name of a statistic of an image in words."""
    name = statistic.removesuffix("_masked")
    words = _IMAGE_STATISTIC_PANELS.get(name, name.replace("_", " "))
    return words + (" inside of the mask" if name != statistic else "")


def _plot_statistics_of_planes(
    frequency,
    stokes,
    panels,
    pixels,
    unit,
    beam_area_pixels,
    spectral_window_gap_factor,
    title,
    subtitle,
):
    """The ``"statistics"`` layout of :func:`plot_image_statistics`.

    Parameters
    ----------
    frequency, stokes
        Of the channels (Hz) and the planes.
    panels : list of (str, numpy.ndarray, numpy.ndarray or None)
        The name of each statistic, its values ``[n_frequency, n_stokes]`` over the
        ``pixels``, and those over the pixels inside of the mask.
    pixels : str
        From :func:`~astroviper.distributed_applications.reports.figure_style.pixels_text`.
    unit, beam_area_pixels, spectral_window_gap_factor, title, subtitle
        As in :func:`plot_image_statistics`.
    """
    from matplotlib.lines import Line2D

    has_values = np.any(
        [np.nan_to_num(values) != 0 for _, values, _ in panels], axis=(0, 1)
    )
    sentences = []
    if has_values.any() and not has_values.all():
        empty = [
            label for label, kept in zip(stokes, has_values, strict=True) if not kept
        ]
        sentences.append(f"Stokes {', '.join(empty)}: 0 in all pixels of all channels.")
        stokes = [label for label, kept in zip(stokes, has_values, strict=True) if kept]
        if np.ndim(beam_area_pixels) == 2:
            beam_area_pixels = np.asarray(beam_area_pixels)[:, has_values]
        panels = [
            (name, *(of if of is None else of[:, has_values] for of in both))
            for name, *both in panels
        ]
    both = [(values, inside) for _, values, inside in panels if inside is not None]
    if both and all(np.array_equal(*of, equal_nan=True) for of in both):
        sentences.append("All pixels are inside of the mask.")
        panels = [(name, values, None) for name, values, _ in panels]
    rows, inside_drawn = [], False
    for name, values, inside in panels:
        words, row_unit = _statistic_name(name), unit
        if name == "sum" and unit == "Jy/pixel":
            words, row_unit = "Flux", "Jy"
        elif name == "sum" and beam_area_pixels is not None:
            # A sum of Jy/beam over pixels is a flux once divided by the
            # pixels a beam covers.
            area = np.asarray(beam_area_pixels, dtype=np.float64)
            area = np.broadcast_to(
                area[:, None] if area.ndim == 1 else area, values.shape
            )
            values = values / area
            inside = None if inside is None else inside / area
            words, row_unit = "Flux", "Jy"
        lines = [(values, "main")]
        if inside is not None:
            inside_drawn = True
            lines.append((inside, "second"))
        rows.append(
            {
                "name": words,
                "unit": row_unit,
                "lines": lines,
                "scale": "zero" if name in _POSITIVE_STATISTICS else "linear",
            }
        )
    figure, axes = page_figure(0.93 * len(rows) + 0.4, len(rows), len(stokes))
    _plot_planes(axes, frequency, stokes, rows, spectral_window_gap_factor)
    handles = None
    if inside_drawn:
        handles = [
            Line2D([], [], color=MUTED, linewidth=1.2, label=pixels),
            Line2D(
                [],
                [],
                label="pixels inside of the mask",
                **_second_look(len(frequency)),
            ),
        ]
    elif not both:
        sentences.insert(0, f"Over {pixels}.")
    sentences.append("Each panel has its own scale.")
    finish_figure(figure, title, subtitle, " ".join(sentences), handles)
    return figure


def _image_statistics_planes(return_dict, image_variable, time_index):
    """The plane statistics of ``image_variable`` at ``time_index`` with dims
    ``(frequency, polarization)``, or None when the run has none."""
    statistics = (return_dict.get("image_statistics") or {}).get(image_variable)
    if statistics is None:
        return None
    return statistics.isel(time=time_index).transpose("frequency", "polarization")


def _plane_statistic(statistics, name):
    """``[n_frequency, n_stokes]`` values of the statistic ``name``, or None
    when it is absent or all NaN."""
    if name not in statistics:
        return None
    values = np.asarray(statistics[name].values, dtype=np.float64)
    return None if np.all(np.isnan(values)) else values


def _spectral_windows(frequency, spectral_window_gap_factor):
    """Index arrays of the spectral windows of a sorted frequency axis: a
    window ends where the channel spacing exceeds ``spectral_window_gap_factor``
    times the median spacing."""
    frequency = np.asarray(frequency, dtype=np.float64)
    if len(frequency) < 2:
        return [np.arange(len(frequency))]
    spacing = np.abs(np.diff(frequency))
    boundaries = (
        np.where(spacing > spectral_window_gap_factor * np.median(spacing))[0] + 1
    )
    return np.split(np.arange(len(frequency)), boundaries)


def _gaps_broken(frequency, spectral_window_gap_factor=3.0):
    """A function that inserts a NaN row (along the first axis) between the
    spectral windows of ``frequency``, so that lines do not span the gaps."""
    windows = _spectral_windows(frequency, spectral_window_gap_factor)
    starts = [window[0] for window in windows[1:]]
    return lambda values: np.insert(
        np.asarray(values, dtype=np.float64), starts, np.nan, axis=0
    )


def _plot_planes(axes, frequency, stokes, rows, spectral_window_gap_factor=3.0):
    """Quantities of each channel of a cube: a row of panels for each quantity, a column
    for each Stokes plane. Each panel has its own scale and its own unit, so that a faint
    plane is not a line on the zero of a bright one.

    Parameters
    ----------
    axes : numpy.ndarray of matplotlib.axes.Axes, [n_rows, n_stokes]
        Changed in place.
    frequency : array_like, [n_frequency]
        Hz.
    stokes : list of str
    rows : list of dict
        ``"name"``, the quantity; ``"unit"``; ``"lines"``, a list of ``(values, kind)``
        with values ``[n_frequency, n_stokes]`` and the kinds ``"main"`` (a line),
        ``"second"`` (open marks or, for many channels, points) and ``"level"``
        (dashed), or the options of a line for matplotlib; ``"scale"``, ``"linear"``,
        ``"zero"`` (linear from 0), ``"log"`` or ``"counts"``; and optionally
        ``"shade"``, the channels ``[n_frequency, n_stokes]`` (bool) with a grey
        background.
    spectral_window_gap_factor : float, optional
        A spectral window ends where the distance of two channels is more than so many
        times the median one: the lines have a gap there.

    Returns
    -------
    bool
        Whether a value of 0 was drawn at the lower end of a logarithmic axis.
    """
    windows = _spectral_windows(frequency, spectral_window_gap_factor)
    gapped = _gaps_broken(frequency, spectral_window_gap_factor)
    width = 7.0 / len(stokes) - 0.45
    zeros = False
    for row_axes, row in zip(axes, rows, strict=True):
        for index, (ax, label) in enumerate(zip(row_axes, stokes, strict=True)):
            n_ticks = 3 if len(stokes) > 2 else 6
            x = frequency_axis(ax, frequency, n_ticks)
            x_gapped = gapped(x)
            if np.ptp(x) > 0:
                # The numbers below a column are those of all its panels, also of those
                # without a value.
                margin = 0.05 * np.ptp(x)
                ax.set_xlim(x.min() - margin, x.max() + margin)
            style = {**stokes_style(label, index), "linestyle": "-"}
            lines = [
                (np.asarray(values, dtype=np.float64)[:, index], kind)
                for values, kind in row["lines"]
            ]
            largest = max(np.nanmax(np.abs(y), initial=0.0) for y, _ in lines)
            factor, unit = brightness_unit(largest, row.get("unit", ""))
            for y, kind in lines:
                shown = y * factor
                if row["scale"] == "log":
                    shown = np.where(shown > 0, shown, np.nan)
                if kind == "main":
                    _draw_line(ax, x_gapped, gapped(shown), style)
                    continue
                if kind == "second":
                    _draw_line(
                        ax, x_gapped, gapped(shown), _second_look(len(frequency))
                    )
                else:
                    look = _LEVEL if kind == "level" else kind
                    ax.plot(x_gapped, gapped(shown), **look)
            values = [y * factor for y, _ in lines]
            if row["scale"] == "log" and any(np.any(y > 0) for y in values):
                logarithmic_axis(ax, most=4)
                floor = ax.get_ylim()[0]
                for y, kind in lines:
                    zero = y == 0
                    if zero.any() and kind != "level":
                        zeros = True
                        ax.plot(
                            x[zero],
                            np.full(int(zero.sum()), floor),
                            linestyle="none",
                            marker=7,  # a caret whose tip is at the place
                            markersize=5,
                            color=style["color"] if kind == "main" else INK,
                            clip_on=False,
                        )
                ax.set_ylim(bottom=floor)
            elif row["scale"] == "counts":
                count_axis(ax, *values, most=3)
            else:
                if row["scale"] == "zero":
                    top = max(np.nanmax(y, initial=0.0) for y in values)
                    ax.set_ylim(0, 1.12 * top if top > 0 else None)
                linear_axis(ax, most=3)
            if row.get("shade") is not None and row["shade"][:, index].any():
                _shade_channels(
                    ax, x, windows, row["shade"][:, index], color=MUTED, alpha=0.2
                )
            title = f"Stokes {label}" if label in ("I", "Q", "U", "V") else str(label)
            # The short form of the unit, for the width of a panel.
            unit = unit.replace(" per ", "/")
            if unit or row is rows[0]:
                panel_title(ax, f"{title} ({unit})" if unit else title)
            _style_plot(ax)
            ax.set_xlabel(wrap_text(ax.get_xlabel(), width))
            if row is not rows[-1]:
                ax.set_xlabel("")
                ax.tick_params(labelbottom=False)
        row_axes[0].set_ylabel(wrap_text(row["name"], 0.8))
    return zeros


def _spectral_window_detections(
    statistics,
    statistic,
    masked,
    detection_margin_sigma,
    flagged_frequency_ranges,
    flagged_edge_channels,
    spectral_window_gap_factor,
):
    """The spectral windows, flagged channels, the statistic and, with
    ``detection_margin_sigma``, the detection threshold and the detections
    of every plane; None when the statistic (or the ``mad_sigma`` of the
    threshold) is absent.

    The masked twins are used when ``masked`` and recorded. The threshold of
    a plane maximum is ``mad_sigma * (sqrt(2 ln N) + detection_margin_sigma)``
    with ``N`` the ``n_pixels`` of the plane (e where it is not above 1): the
    expected maximum of ``N`` noise pixels plus the margin.
    """
    for suffix in ("_masked", "") if masked else ("",):
        values = _plane_statistic(statistics, statistic + suffix)
        mad_sigma = _plane_statistic(statistics, "mad_sigma" + suffix)
        if values is not None and (
            detection_margin_sigma is None or mad_sigma is not None
        ):
            break
    else:
        return None
    frequency = np.asarray(statistics["frequency"].values, dtype=np.float64)
    windows = _spectral_windows(frequency, spectral_window_gap_factor)
    flagged = np.zeros(len(frequency), dtype=bool)
    if flagged_edge_channels:
        for window in windows:
            flagged[window[:flagged_edge_channels]] = True
            flagged[window[-flagged_edge_channels:]] = True
    for low, high in (flagged_frequency_ranges or {}).values():
        flagged |= (frequency >= low) & (frequency <= high)
    threshold = detected = None
    if detection_margin_sigma is not None:
        n_pixels = _plane_statistic(statistics, "n_pixels" + suffix)
        if n_pixels is None:
            n_pixels = np.full(values.shape, np.nan)
        noise_maximum = np.sqrt(2.0 * np.log(np.where(n_pixels > 1, n_pixels, np.e)))
        threshold = mad_sigma * (noise_maximum + detection_margin_sigma)
        detected = (values > threshold) & ~flagged[:, None]
    return {
        "frequency": frequency,
        "stokes": [str(label) for label in statistics["polarization"].values],
        "windows": windows,
        "flagged": flagged,
        "statistic": statistic + suffix,
        "values": values,
        "mad_sigma": mad_sigma,
        "threshold": threshold,
        "detected": detected,
    }


def plane_maximum_detections(
    return_dict,
    image_variable,
    detection_margin_sigma,
    masked=True,
    time_index=0,
    spectral_lines=None,
    line_match_hz=5e6,
    flagged_frequency_ranges=None,
    flagged_edge_channels=0,
    spectral_window_gap_factor=3.0,
):
    """The planes whose maximum is above the expected noise maximum.

    A plane (channel and Stokes plane) is a detection when its ``max``
    exceeds ``mad_sigma * (sqrt(2 ln n_pixels) + detection_margin_sigma)``:
    the maximum of ``n_pixels`` independent noise pixels is expected near
    ``sqrt(2 ln n_pixels)`` times the noise, which the robust ``mad_sigma``
    measures. Flagged channels are never detections. This is the table of
    the ``"spectral_windows"`` layout of :func:`plot_image_statistics`.

    Parameters
    ----------
    return_dict : dict
        The return dict of an imaging run; ``image_statistics[image_variable]``
        is read.
    image_variable : str
        The image variable key, e.g. ``"sky_restored"``.
    detection_margin_sigma : float
        The margin above the expected noise maximum, in units of
        ``mad_sigma``.
    masked : bool, optional
        Use the statistics inside the mask (``max_masked``,
        ``mad_sigma_masked``, ``n_pixels_masked``) when they are recorded.
        Default True.
    time_index : int, optional
        The time plane. Default 0.
    spectral_lines : dict, optional
        ``{label: frequency}`` of known lines at their sky frequencies (Hz);
        a detection within ``line_match_hz`` of one carries its label (the
        nearest).
    line_match_hz : float, optional
        Default 5 MHz.
    flagged_frequency_ranges : dict, optional
        ``{label: (low, high)}`` frequency ranges (Hz, inclusive) of flagged
        channels.
    flagged_edge_channels : int, optional
        Channels flagged at both edges of every spectral window. Default 0.
    spectral_window_gap_factor : float, optional
        A spectral window ends where the channel spacing exceeds this factor
        times the median spacing. Default 3.

    Returns
    -------
    pandas.DataFrame
        One row per detection, sorted by ``frequency`` and ``polarization``,
        with the columns ``spectral_window`` (its index), ``frequency`` (Hz),
        ``polarization``, ``max``, ``mad_sigma``, ``significance`` (``max /
        mad_sigma``, inf for a ``mad_sigma`` of 0), ``line_id`` (empty when
        no line matches) and ``statistics`` (``"masked"`` or ``"all"``).

    Raises
    ------
    ValueError
        If the run has no ``max`` and ``mad_sigma`` statistics of
        ``image_variable``.
    """
    import pandas as pd

    statistics = _image_statistics_planes(return_dict, image_variable, time_index)
    detections = (
        None
        if statistics is None
        else _spectral_window_detections(
            statistics,
            "max",
            masked,
            detection_margin_sigma,
            flagged_frequency_ranges,
            flagged_edge_channels,
            spectral_window_gap_factor,
        )
    )
    if detections is None:
        raise ValueError(
            f"plane_maximum_detections: no max and mad_sigma statistics of "
            f"{image_variable} were recorded"
        )
    channel, pol = np.nonzero(detections["detected"])
    window_of_channel = np.empty(len(detections["frequency"]), dtype=int)
    for index, window in enumerate(detections["windows"]):
        window_of_channel[window] = index
    frequency = detections["frequency"][channel]
    maximum = detections["values"][channel, pol]
    mad_sigma = detections["mad_sigma"][channel, pol]
    with np.errstate(divide="ignore", invalid="ignore"):
        significance = np.where(mad_sigma > 0, maximum / mad_sigma, np.inf)

    def line_id(value):
        best, best_offset = "", line_match_hz
        for label, line_frequency in (spectral_lines or {}).items():
            if abs(value - line_frequency) < best_offset:
                best, best_offset = label, abs(value - line_frequency)
        return best

    frame = pd.DataFrame(
        {
            "spectral_window": window_of_channel[channel],
            "frequency": frequency,
            "polarization": [detections["stokes"][index] for index in pol],
            "max": maximum,
            "mad_sigma": mad_sigma,
            "significance": significance,
            "line_id": [line_id(value) for value in frequency],
            "statistics": "masked"
            if detections["statistic"].endswith("_masked")
            else "all",
        }
    )
    return frame.sort_values(["frequency", "polarization"], ignore_index=True)


@in_report_style
def plot_image_statistics(
    source,
    image_variable,
    statistics=None,
    layout="statistics",
    masked=True,
    time_index=0,
    labels=None,
    ylabel=None,
    detection_margin_sigma=None,
    spectral_lines=None,
    telluric_lines=None,
    flagged_frequency_ranges=None,
    flagged_edge_channels=0,
    spectral_window_gap_factor=3.0,
    title=None,
    subtitle=None,
    unit="Jy/beam",
    beam_area_pixels=None,
):
    """The per-plane statistics of an image variable against frequency.

    Layouts:

    - ``"statistics"``: a row of panels per statistic (default every statistic of
      :func:`~astroviper.processing_functions.image_analysis.plane_statistics.calculate_plane_statistics`
      but ``n_pixels``) with a panel for each Stokes plane, over the image and,
      with ``masked``, inside the mask. A statistic that is absent or all NaN is
      left out; the lines do not span the gaps between spectral windows.
    - ``"spectral_windows"``: one panel per spectral window of one statistic
      (default ``max``; inside the mask when ``masked`` and recorded), with
      the detection threshold and the detections of
      :func:`plane_maximum_detections` when ``detection_margin_sigma`` is
      given, the known and the telluric lines and the flagged channels
      (shaded, drawn faint, never detections). The y axis is logarithmic when
      every value of the window is positive.
    - ``"consistency"``: ``source`` is a sequence of return dicts of runs of
      the same image; per statistic (and its masked twin, with ``masked``)
      the largest absolute difference of every other run from the first
      over the planes they share, relative to the largest absolute value of
      the first. 0 is an identical cube. A statistic that is 0 in the first run
      and not in another one has no such number, and no mark.

    Parameters
    ----------
    source : dict or sequence of dict
        The return dict of an imaging run (``image_statistics`` is read), a
        sequence of them for ``"consistency"``.
    image_variable : str
        The image variable key, e.g. ``"sky_residual"``.
    statistics : sequence of str, optional
        The statistics (names without ``_masked``); one name for
        ``"spectral_windows"``.
    layout : str, optional
        ``"statistics"`` (default), ``"spectral_windows"`` or
        ``"consistency"``.
    masked : bool, optional
        Draw (or use) the statistics inside the mask. Default True.
    time_index : int, optional
        The time plane. Default 0.
    labels : sequence of str, optional
        ``"consistency"``: one label per return dict. Default ``run <i>``.
    ylabel : str, optional
        ``"spectral_windows"``: label of the statistic.
    detection_margin_sigma : float, optional
        ``"spectral_windows"``: draw the detection threshold and the
        detections with this margin (see :func:`plane_maximum_detections`).
    spectral_lines : dict, optional
        ``"spectral_windows"``: ``{label: frequency}`` of known lines at
        their sky frequencies (Hz), drawn dotted with their labels.
    telluric_lines : dict, optional
        ``"spectral_windows"``: ``{label: frequency}`` of atmospheric lines
        (Hz, topocentric), drawn dash-dotted in green.
    flagged_frequency_ranges : dict, optional
        ``"spectral_windows"``: ``{label: (low, high)}`` frequency ranges
        (Hz, inclusive) of flagged channels.
    flagged_edge_channels : int, optional
        ``"spectral_windows"``: channels flagged at both edges of every
        spectral window. Default 0.
    spectral_window_gap_factor : float, optional
        A spectral window ends where the channel spacing exceeds this factor
        times the median spacing. Default 3.
    title, subtitle : str, optional
    unit : str, optional
        ``"statistics"``: the unit of the image, ``"Jy/beam"`` (default) or
        ``"Jy/pixel"`` (a model, whose sum over the pixels is drawn as its
        flux in Jy).
    beam_area_pixels : float or array_like, optional
        ``"statistics"``: the pixels a beam covers, per channel
        ``[n_frequency]`` or per plane ``[n_frequency, n_stokes]``; with it
        the sum over the pixels of a Jy/beam image is drawn as a flux in Jy,
        the sum over the beam area.

    Returns
    -------
    matplotlib.figure.Figure or None
        None when the run has no statistics of ``image_variable`` or none of
        the statistics asked for (fewer than two runs with them for
        ``"consistency"``).

    Raises
    ------
    ValueError
        For an unknown ``layout``, more than one statistic for
        ``"spectral_windows"``, or ``labels`` not aligned with ``source``.
    """
    if layout not in _IMAGE_STATISTICS_LAYOUTS:
        raise ValueError(
            f"plot_image_statistics: layout {layout!r} is none of "
            f"{_IMAGE_STATISTICS_LAYOUTS}"
        )
    if layout == "consistency":
        return _plot_image_statistics_consistency(
            source, image_variable, statistics, masked, time_index, labels, title
        )
    planes = _image_statistics_planes(source, image_variable, time_index)
    if planes is None:
        return None
    if layout == "spectral_windows":
        statistics = tuple(statistics or ("max",))
        if len(statistics) != 1:
            raise ValueError(
                "plot_image_statistics: the spectral_windows layout draws one "
                f"statistic, not {statistics}"
            )
        detections = _spectral_window_detections(
            planes,
            statistics[0],
            masked,
            detection_margin_sigma,
            flagged_frequency_ranges,
            flagged_edge_channels,
            spectral_window_gap_factor,
        )
        if detections is None:
            return None
        return _plot_spectral_windows(
            detections,
            image_variable,
            ylabel,
            detection_margin_sigma,
            spectral_lines,
            telluric_lines,
            title,
        )

    panels = [
        (
            name,
            values,
            _plane_statistic(planes, name + "_masked") if masked else None,
        )
        for name in statistics or tuple(_IMAGE_STATISTIC_PANELS)
        if (values := _plane_statistic(planes, name)) is not None
    ]
    if not panels:
        return None
    return _plot_statistics_of_planes(
        planes["frequency"].values,
        [str(label) for label in planes["polarization"].values],
        panels,
        pixels_text(planes.attrs.get("pixels_source")),
        unit,
        beam_area_pixels,
        spectral_window_gap_factor,
        title or f"Statistics of each channel of the {_image_name(image_variable)}",
        subtitle,
    )


# The marks of the spectral lines of a source and of the atmosphere.
_LINE_MARKS = (
    {"color": INK, "linestyle": ":", "linewidth": 1.0},
    {"color": COLORS[2], "linestyle": "-.", "linewidth": 1.0},
)


def _names_of_lines(lines, distance):
    """The names of spectral lines, one text for lines that are closer than ``distance``.

    Parameters
    ----------
    lines : list of (float, str, int)
        Place, name and kind of each line.
    distance : float

    Returns
    -------
    list of (float, str, list of (float, int))
        The place of a text, the text, and the place and the kind of its lines.
    """
    groups = []
    for line in sorted(lines):
        if groups and line[0] - groups[-1][0][0] < distance:
            groups[-1].append(line)
        else:
            groups.append([line])
    return [
        (
            0.5 * (group[0][0] + group[-1][0]),
            ", ".join(name for _, name, _ in group[:2])
            + (f" +{len(group) - 2}" if len(group) > 2 else ""),
            [(place, kind) for place, _, kind in group],
        )
        for group in groups
    ]


def _plot_spectral_windows(
    detections,
    image_variable,
    ylabel,
    detection_margin_sigma,
    spectral_lines,
    telluric_lines,
    title,
):
    """The ``"spectral_windows"`` layout of :func:`plot_image_statistics`."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    frequency, stokes = detections["frequency"], detections["stokes"]
    values, threshold = detections["values"], detections["threshold"]
    flagged, windows = detections["flagged"], detections["windows"]
    statistic = detections["statistic"]
    n_columns = min(2, len(windows))
    n_rows = int(np.ceil(len(windows) / n_columns))
    figure, axes = page_figure(2.5 * n_rows, n_rows, n_columns)
    for index, (ax, window) in enumerate(zip(axes.ravel(), windows, strict=False)):
        x = frequency_axis(ax, frequency[window])

        def place(value, window=window, x=x):
            """A frequency in Hz on the axis of the panel."""
            if len(window) == 1:
                return x[0]
            return np.interp(value, frequency[window], x)

        window_flagged = flagged[window]
        for stokes_index, label in enumerate(stokes):
            color = stokes_style(label, stokes_index)["color"]
            y = values[window, stokes_index]
            ax.plot(x, np.where(window_flagged, np.nan, y), color=color, linewidth=0.9)
            if window_flagged.any():
                ax.plot(
                    x,
                    np.where(window_flagged, y, np.nan),
                    color=color,
                    linewidth=0.7,
                    alpha=0.25,
                )
            if threshold is None:
                continue
            ax.plot(
                x,
                np.where(window_flagged, np.nan, threshold[window, stokes_index]),
                color=color,
                linestyle="--",
                linewidth=0.9,
                alpha=0.7,
            )
            hit = detections["detected"][window, stokes_index]
            if hit.any():
                ax.plot(
                    x[hit],
                    y[hit],
                    color=color,
                    linestyle="none",
                    marker="o",
                    markersize=4,
                    markerfacecolor="none",
                )
        low, high = frequency[window[0]], frequency[window[-1]]
        finite = values[window][np.isfinite(values[window])]
        if finite.size and finite.min() > 0:
            ax.set_yscale("log")
        # The names of the lines stand above the spectra, each over the end of its mark.
        names = _names_of_lines(
            [
                (float(place(value)), str(label), kind)
                for kind, marked in enumerate((spectral_lines, telluric_lines))
                for label, value in (marked or {}).items()
                if low <= value <= high
            ],
            0.15 * float(np.ptp(x)) / 2.7,  # 0.15 inches on a panel of 2.7 inches
        )
        room = 0.0
        if names:
            longest = max(text_width(text) for _, text, _ in names)
            room = min((longest + 0.12) / 1.9, 0.6)
            bottom, top = ax.transData.transform([(0, end) for end in ax.get_ylim()])[
                :, 1
            ]
            top = bottom + (top - bottom) / (1.0 - room)
            ax.set_ylim(top=ax.transData.inverted().transform((0, top))[1])
        if ax.get_yscale() == "log":
            logarithmic_axis(ax)
        for position, text, marks in names:
            for mark, kind in marks:
                ax.plot(
                    [mark, mark],
                    [0.0, 1.0 - room],
                    transform=ax.get_xaxis_transform(),
                    zorder=0,
                    **_LINE_MARKS[kind],
                )
            ax.annotate(
                text,
                xy=(position, 1.0 - room),
                xytext=(0.0, 2.0),
                xycoords=("data", "axes fraction"),
                textcoords="offset points",
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=TEXT_SIZE,
                color=INK,
            )
        start = None
        for position, is_flagged in enumerate([*window_flagged, False]):
            if is_flagged and start is None:
                start = position
            elif not is_flagged and start is not None:
                ax.axvspan(
                    x[start], x[min(position, len(x) - 1)], color="0.85", zorder=0
                )
                start = None
        panel_title(
            ax,
            f"Spectral window {index}, {count_text(len(window), 'channels')}:\n"
            f"{low / 1e9:.3f} to {high / 1e9:.3f} GHz",
        )
        ax.set_ylabel(
            wrap_text(ylabel or f"{_statistic_name(statistic)} (Jy per beam)", 1.7)
        )
        _style_plot(ax)
    for ax in axes.ravel()[len(windows) :]:
        ax.set_visible(False)

    handles = [
        Line2D(
            [], [], color=stokes_style(label, index)["color"], label=f"Stokes {label}"
        )
        for index, label in enumerate(stokes)
    ]
    if threshold is not None:
        handles += [
            Line2D([], [], color=MUTED, linestyle="--", label="detection threshold"),
            Line2D(
                [],
                [],
                color=MUTED,
                linestyle="none",
                marker="o",
                markerfacecolor="none",
                label="detection",
            ),
        ]
    for marked, label, look in zip(
        (spectral_lines, telluric_lines),
        ("spectral line", "line of the atmosphere"),
        _LINE_MARKS,
        strict=True,
    ):
        if marked:
            handles.append(Line2D([], [], label=label, **look))
    if flagged.any():
        handles.append(Patch(facecolor="0.85", label="flagged channels"))
    if title is None:
        title = (
            f"{_statistic_name(statistic)}: {_image_name(image_variable)} in each "
            "spectral window"
        )
    explanation = None
    if threshold is not None:
        explanation = (
            "A detection is above the largest value that noise is expected to have in "
            f"the pixels of a plane, plus {detection_margin_sigma:g} times the noise."
        )
    if flagged.any():
        explanation = " ".join(
            [
                explanation or "",
                f"Flagged: {count_text(int(flagged.sum()), 'channels')}.",
            ]
        ).strip()
    finish_figure(figure, title, None, explanation, handles)
    return figure


def _plot_image_statistics_consistency(
    source, image_variable, statistics, masked, time_index, labels, title
):
    """The ``"consistency"`` layout of :func:`plot_image_statistics`."""
    import xarray as xr

    source = list(source)
    labels = (
        [f"run {index}" for index in range(len(source))]
        if labels is None
        else list(labels)
    )
    if len(labels) != len(source):
        raise ValueError(
            f"plot_image_statistics: {len(labels)} labels for {len(source)} runs"
        )
    runs = [
        (label, planes)
        for label, return_dict in zip(labels, source, strict=True)
        if (planes := _image_statistics_planes(return_dict, image_variable, time_index))
        is not None
    ]
    if len(runs) < 2:
        return None
    names = list(statistics or _IMAGE_STATISTIC_PANELS)
    if masked:
        names += [name + "_masked" for name in names]
    (reference_label, reference), others = runs[0], runs[1:]
    relative = np.full((len(others), len(names)), np.nan)
    for name_index, name in enumerate(names):
        if _plane_statistic(reference, name) is None:
            continue
        for other_index, (_, planes) in enumerate(others):
            if _plane_statistic(planes, name) is None:
                continue
            first, second = xr.align(reference[name], planes[name], join="inner")
            if first.size == 0:
                continue
            first = np.asarray(first.values, dtype=np.float64)
            difference = np.nanmax(np.abs(first - second.values))
            scale = np.nanmax(np.abs(first))
            if scale > 0 or difference == 0:
                relative[other_index, name_index] = difference / (scale or 1.0)
    present = ~np.all(np.isnan(relative), axis=0)
    if not present.any():
        return None
    drawn = [name for name, kept in zip(names, present, strict=True) if kept]
    relative = relative[:, present]
    figure, axes = page_figure(0.19 * len(drawn) + 0.6)
    ax = axes[0, 0]
    place = np.arange(len(drawn))
    for other_index, (label, _) in enumerate(others):
        # The marks of several runs with the same value stay apart.
        shift = 0.5 * (other_index - 0.5 * (len(others) - 1)) / max(len(others), 3)
        ax.plot(
            relative[other_index],
            place + shift,
            label=label,
            markersize=4,
            **{**line_style(other_index), "linestyle": "none"},
        )
    ax.set_yticks(place, [_statistic_name(name) for name in drawn])
    ax.set_ylim(len(drawn) - 0.4, -0.6)
    ax.set_xscale("symlog", linthresh=1e-12)
    ax.set_xlim(left=-3e-13)
    ax.set_xticks([0.0, *10.0 ** np.arange(-12, 1, 3)])
    ax.set_xlabel("Largest difference / largest value")
    _style_plot(ax)
    finish_figure(
        figure,
        title
        or f"Statistics of the {_image_name(image_variable)}: difference from "
        f"{reference_label}",
        None,
        "The largest difference over all channels and Stokes planes. 0: the statistic is "
        "the same. No mark: the statistic is not known, or it is 0 in the first run only.",
        ax.get_legend_handles_labels()[0],
    )
    return figure


def _name_reasons(ax, reasons):
    """Write reasons as the places 0, 1, ... of the y axis, the first one on top."""
    ax.set_yticks(range(len(reasons)), [wrap_text(text, 2.3) for text in reasons])
    ax.set_ylim(max(len(reasons), 1) - 0.5, -0.5)
    ax.grid(True, axis="x", **GRID)
    ax.set_axisbelow(True)


def _draw_update_reasons(figure, ax, x, windows, counts):
    """The number of the model updates that ended for each reason, in each channel: a row
    of colored fields for each reason.

    Parameters
    ----------
    figure, ax
        Changed in place.
    x : numpy.ndarray, [n_frequency]
        The places of the channels on the axis.
    windows : list of numpy.ndarray
        From :func:`_spectral_windows`.
    counts : dict
        ``{reason: [n_frequency]}``.
    """
    fields = np.array([np.asarray(values, float) for values in counts.values()])
    left, right = _channel_borders(x, windows)
    # The scale starts at 0, also if no field is near it.
    scale = color_scale(np.append(np.ravel(fields), 0.0))
    for window in windows:
        shown = fields[:, window]
        image = ax.pcolormesh(
            np.append(left[window], right[window[-1]]),
            np.arange(len(counts) + 1) - 0.5,
            np.where(shown > 0, shown, np.nan),
            rasterized=True,
            **scale,
        )
    bar = figure.colorbar(image, ax=ax, pad=0.01, aspect=8)
    bar.set_label(wrap_text("Model updates", 0.6), size=TEXT_SIZE, color=INK)
    largest = max(int(np.nanmax(fields, initial=1)), 1)
    bar.set_ticks(sorted({0, largest // 2, largest}))
    style_axes(bar.ax)
    bar.ax.minorticks_off()
    _name_reasons(ax, counts)
    panel_title(ax, "Why the model updates of each channel ended (white: none)")


@in_report_style
def plot_deconvolution_summary(
    frequency,
    stokes,
    imaging_stop_code,
    model_update_stop_code_counts,
    iterations,
    imaging_cycles,
    peakres_start,
    peakres_final,
    entropy,
    residual_rms,
    imaging_stop_descriptions,
    model_update_stop_descriptions,
    threshold=None,
    title="Deconvolution of each channel",
    subtitle=None,
    unit="Jy/beam",
):
    """The deconvolution of each channel of a cube: why it ended, its iterations and
    imaging cycles, and the residual before and after it.

    The iterations and the residuals have a column of panels for each Stokes plane that
    was deconvolved, whose channels without an iteration are shaded; the lines do not span
    the gaps between spectral windows. What is the same in all channels is a sentence and
    not a panel. The arrays of a run are those of
    :func:`~astroviper.processing_functions.imaging.utils.imaging_dict.deconvolution_per_channel`.

    Parameters
    ----------
    frequency : array_like, [n_frequency]
        Hz.
    stokes : list of str
        The Stokes planes.
    imaging_stop_code : array_like, [n_frequency, n_stokes]
        The cycle control stop code of every plane.
    model_update_stop_code_counts : dict
        ``{code: [n_frequency] counts}``, the number of model updates of each
        channel (over its Stokes planes) that ended with ``code``.
    iterations : array_like, [n_frequency, n_stokes]
        Total iterations of every plane.
    imaging_cycles : array_like, [n_frequency]
        Imaging cycles of every channel.
    peakres_start, peakres_final : array_like, [n_frequency, n_stokes]
        The peak residual inside the clean mask at the start of the first
        model update and at the end, drawn as absolute values on a
        logarithmic axis.
    entropy, residual_rms : array_like, [n_frequency, n_stokes]
        Final residual entropy and RMS of every plane. The entropy is left out if
        no value is finite.
    imaging_stop_descriptions, model_update_stop_descriptions : dict
        ``{code: description}`` of the two kinds of stop code.
    threshold : float or array_like, [n_frequency, n_stokes], optional
        The threshold, drawn with the peak residual. None, NaN or 0 draws none.
    title, subtitle : str, optional
    unit : str, optional
        Of the residual.

    Returns
    -------
    matplotlib.figure.Figure or None
        None if no plane has an iteration.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    shape = (len(frequency), len(stokes))
    imaging_stop_code, iterations, entropy, residual_rms, start, final = (
        np.asarray(values, dtype=np.float64).reshape(shape)
        for values in (
            imaging_stop_code,
            iterations,
            entropy,
            residual_rms,
            np.abs(np.asarray(peakres_start, dtype=np.float64)),
            np.abs(np.asarray(peakres_final, dtype=np.float64)),
        )
    )
    threshold = np.broadcast_to(
        np.asarray(np.nan if threshold is None else threshold, dtype=np.float64), shape
    )
    threshold = np.where(threshold > 0, threshold, np.nan)
    worked = np.any(iterations > 0, axis=0)
    if not worked.any():
        return None
    recorded = np.isfinite(iterations)
    sentences = [
        f"{int(np.sum(iterations[recorded] > 0))} of {int(recorded.sum())} planes were "
        "deconvolved."
    ]
    if not worked.all():
        idle_planes = [
            label for label, kept in zip(stokes, worked, strict=True) if not kept
        ]
        reasons = {
            imaging_stop_descriptions.get(int(code), f"code {int(code)}")
            for code in imaging_stop_code[:, ~worked].ravel()
            if np.isfinite(code)
        }
        sentences.append(
            f"Stokes {', '.join(idle_planes)} had no iteration in any channel"
            + (f" ({'; '.join(sorted(reasons))})." if reasons else ".")
        )
        # The looks of the planes stay those of all figures.
        stokes = [label for label, kept in zip(stokes, worked, strict=True) if kept]
        (
            imaging_stop_code,
            iterations,
            entropy,
            residual_rms,
            start,
            final,
            threshold,
        ) = (
            values[:, worked]
            for values in (
                imaging_stop_code,
                iterations,
                entropy,
                residual_rms,
                start,
                final,
                threshold,
            )
        )
        shape = iterations.shape
    has_threshold = bool(np.isfinite(threshold).any())
    levels = [(threshold, "level")] if has_threshold else []
    idle = iterations == 0
    rows = [
        {"name": "Iterations", "lines": [(iterations, "main")], "scale": "counts"},
        {
            "name": "Largest residual",
            "unit": unit,
            "lines": [(final, "main"), (start, "second"), *levels],
            "scale": "log",
        },
        {
            "name": "Rms of the residual",
            "unit": unit,
            "lines": [(residual_rms, "main")],
            "scale": "zero",
        },
    ]
    has_entropy = bool(np.isfinite(entropy).any())
    if has_entropy:
        rows.append(
            {
                "name": "Entropy of the residual",
                "lines": [(entropy, "main")],
                "scale": "linear",
            }
        )
    for row in rows:
        row["shade"] = idle

    ended = {
        code: imaging_stop_descriptions.get(code, f"code {code}")
        for code in sorted(
            {int(code) for code in imaging_stop_code.ravel() if np.isfinite(code)}
        )
    }
    updates = {
        model_update_stop_descriptions.get(code, f"code {code}"): counts
        for code, counts in sorted(model_update_stop_code_counts.items())
        if np.nansum(counts) > 0
    }
    imaging_cycles = np.asarray(imaging_cycles, dtype=np.float64)
    n_cycles = np.unique(imaging_cycles[np.isfinite(imaging_cycles)])
    # The heights of the panels above those of the planes.
    upper = {}
    if len(ended) > 1:
        upper["ended"] = 0.33 + 0.25 * len(ended)
    elif ended:
        sentences.append(
            "The imaging cycles of all planes ended for the same reason: "
            f"{next(iter(ended.values()))}."
        )
    of_channels = np.array(list(updates.values()), dtype=np.float64)
    if len(updates) > 1 and np.all(of_channels == of_channels[:, :1]):
        parts = [
            f"{int(counts[0])} × {reason}"
            for reason, counts in zip(updates, of_channels, strict=True)
        ]
        sentences.append(
            "The model updates of each channel ended for the same reasons: "
            f"{', '.join(parts)}."
        )
    elif len(updates) > 1:
        upper["updates"] = 0.33 + 0.2 * len(updates)
    elif updates:
        sentences.append(
            f"All model updates ended for the same reason: {next(iter(updates))}."
        )
    if len(n_cycles) > 1:
        upper["cycles"] = 0.85
    elif len(n_cycles):
        sentences.append(
            f"Each channel had {count_text(int(n_cycles[0]), 'imaging cycles')}."
        )
    names = [[f"{row}, {label}" for label in stokes] for row in range(len(rows))]
    lower = 0.93 * len(rows) + 0.4
    # Two grids, each with its own columns.
    figure, axes = page_figure(
        sum(upper.values()) + lower,
        mosaic=[[[[name] for name in upper]], [names]] if upper else names,
        height_ratios=[sum(upper.values()), lower] if upper else None,
    )
    if upper:
        first = axes[next(iter(upper))]
        first.get_gridspec().set_height_ratios(list(upper.values()))
    for name in upper:
        x = frequency_axis(axes[name], frequency, 7)
        if name != list(upper)[-1]:
            axes[name].set_xlabel("")
            axes[name].tick_params(labelbottom=False)
    if "cycles" in upper:
        ax = axes["cycles"]
        gapped = _gaps_broken(frequency)
        line = {**line_style(0), "color": INK, "linestyle": "-"}
        _draw_line(ax, gapped(x), gapped(imaging_cycles), line)
        count_axis(ax, imaging_cycles, most=3)
        panel_title(ax, "Imaging cycles of each channel")
        _style_plot(ax)
    if "ended" in upper:
        ax = axes["ended"]
        # The marks of the Stokes planes of a channel stand above each other.
        offsets = 0.2 * (np.arange(shape[1]) - 0.5 * (shape[1] - 1))
        places = {code: place for place, code in enumerate(ended)}
        for index, label in enumerate(stokes):
            place = [
                places[int(code)] if np.isfinite(code) else np.nan
                for code in imaging_stop_code[:, index]
            ]
            ax.plot(
                x,
                np.array(place) + offsets[index],
                markersize=2.0 if shape[0] > _MANY_POINTS else 3.5,
                **{**stokes_style(label, index), "linestyle": "none"},
            )
        _name_reasons(ax, ended.values())
        panel_title(ax, "Why the imaging cycles of each plane ended")
    if "updates" in upper:
        windows = _spectral_windows(frequency, 3.0)
        _draw_update_reasons(figure, axes["updates"], x, windows, updates)
    if upper:
        margin = 0.02 * np.ptp(x) or 0.5
        for name in upper:
            axes[name].set_xlim(np.min(x) - margin, np.max(x) + margin)

    grid = np.array([[axes[name] for name in row] for row in names], dtype=object)
    zeros = _plot_planes(grid, frequency, stokes, rows)

    handles = [
        *(
            Line2D(
                [],
                [],
                label=f"Stokes {label}",
                markersize=3.5,
                **{**stokes_style(label, index), "linestyle": "none"},
            )
            for index, label in enumerate(stokes)
        ),
        Line2D(
            [], [], label="residual before the first update", **_second_look(shape[0])
        ),
        Line2D([], [], color=MUTED, linewidth=1.2, label="residual at the end"),
    ]
    if has_threshold:
        handles.append(Line2D([], [], label="threshold", **_LEVEL))
    if idle.any():
        handles.append(Patch(facecolor=MUTED, alpha=0.3, label="no iteration"))
    sentences.append(
        "The largest residual is that inside of the mask. Each of the lower panels has its "
        "own scale."
    )
    if zeros:
        sentences.append("A triangle at the lower end of an axis stands for 0.")
    if has_entropy:
        sentences.append("The entropy is large for a residual that looks like noise.")
    finish_figure(figure, title, subtitle, " ".join(sentences), handles)
    return figure


def _place_names(x, y, names, width, height):
    """Where to write the names beside marks on a map without an overlap.

    Parameters
    ----------
    x, y : numpy.ndarray, [n]
        Places of the marks in inches, on a map of ``width`` by ``height`` inches whose
        lower left corner is (0, 0).
    names : list of str
    width, height : float

    Returns
    -------
    list of (int, float, float, str, str)
        For each name with a free place: its index, the offset of the text from the mark
        in points, and the horizontal and vertical alignment. Isolated marks come first.
    """
    marks = np.stack([x, y], axis=-1)
    line = 1.2 * TEXT_SIZE / 72.0
    distance = np.hypot(*(marks[:, None] - marks[None]).transpose(2, 0, 1))
    np.fill_diagonal(distance, np.inf)
    boxes = np.zeros((0, 4))
    placed = []
    for index in np.argsort(-distance.min(axis=1), kind="stable"):
        long = 1.05 * text_width(names[index])
        others = np.delete(marks, index, axis=0)
        for right, up in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            left = marks[index, 0] + (0.04 if right > 0 else -0.04 - long)
            low = marks[index, 1] + (0.03 if up > 0 else -0.03 - line)
            box = np.array([left, low, left + long, low + line])
            inside = (box[:2] >= 0.02).all() and box[2] <= width and box[3] <= height
            reach = 0.035  # inches of a mark
            free = not (
                (others[:, 0] > box[0] - reach)
                & (others[:, 0] < box[2] + reach)
                & (others[:, 1] > box[1] - reach)
                & (others[:, 1] < box[3] + reach)
            ).any()
            free = (
                free
                and not (
                    (boxes[:, 0] < box[2])
                    & (boxes[:, 2] > box[0])
                    & (boxes[:, 1] < box[3])
                    & (boxes[:, 3] > box[1])
                ).any()
            )
            if inside and free:
                boxes = np.vstack([boxes, box])
                placed.append(
                    (
                        int(index),
                        right * 0.04 * 72,
                        up * 0.03 * 72,
                        "left" if right > 0 else "right",
                        "bottom" if up > 0 else "top",
                    )
                )
                break
    return placed


@in_report_style
def plot_antenna_positions(
    antenna_name, east, north, up, title="Antennas", subtitle=None
):
    """Two panels: the antennas in the local horizontal plane with their names, and the
    height of every antenna against its name.

    Parameters
    ----------
    antenna_name : array_like of str, [n_antenna]
    east, north, up : array_like, [n_antenna]
        Local tangent plane offsets from the array reference position, metres
        (:func:`~astroviper.processing_functions.simulation.telescope_layout.itrf_to_local_tangent_plane`).
    title, subtitle : str, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    antenna_name = [str(name) for name in antenna_name]
    east, north, up = (
        np.asarray(value, dtype=np.float64) for value in (east, north, up)
    )
    width, height = 6.1, 3.9  # inches of the map
    figure, axes = page_figure(height + 2.3, 2, 1, height_ratios=[height, 1.5])
    ax_plane, ax_height = axes[:, 0]
    ax_plane.plot(east, north, "o", color=COLORS[0], markersize=4)
    # The map keeps its limits, with one scale for both axes and a rim of 8 %.
    scale = 0.84 * min(
        width / max(float(np.ptp(east)), 1e-9), height / max(float(np.ptp(north)), 1e-9)
    )
    scale = min(scale, width)  # at least a map of one metre
    middle = [0.5 * (axis.min() + axis.max()) for axis in (east, north)]
    ax_plane.set_xlim(middle[0] - 0.5 * width / scale, middle[0] + 0.5 * width / scale)
    ax_plane.set_ylim(
        middle[1] - 0.5 * height / scale, middle[1] + 0.5 * height / scale
    )
    ax_plane.set_aspect("equal", adjustable="box")
    placed = _place_names(
        (east - middle[0]) * scale + 0.5 * width,
        (north - middle[1]) * scale + 0.5 * height,
        antenna_name,
        width,
        height,
    )
    for index, right, above, horizontal, vertical in placed:
        ax_plane.annotate(
            antenna_name[index],
            (east[index], north[index]),
            xytext=(right, above),
            textcoords="offset points",
            fontsize=TEXT_SIZE,
            color=INK,
            ha=horizontal,
            va=vertical,
        )
    ax_plane.set_xlabel("To the east (m)")
    ax_plane.set_ylabel("To the north (m)")
    crowded = len(antenna_name) - len(placed)
    panel_title(
        ax_plane,
        "Positions" + (f" ({crowded} names have no room)" if crowded else ""),
    )

    index = np.arange(len(antenna_name))
    ax_height.plot(index, up, "o", color=COLORS[0], markersize=4)
    # A name needs 0.13 inches along the axis: every k-th antenna's.
    every = max(1, int(np.ceil(len(antenna_name) * 0.13 / 6.2)))
    ax_height.set_xticks(index[::every], antenna_name[::every], rotation=90)
    ax_height.set_xlim(-0.5, len(antenna_name) - 0.5)
    if every > 1:
        ax_height.set_xlabel(f"Antenna (every {ordinal(every)} is named)")
    ax_height.set_ylabel("Height (m)")
    panel_title(ax_height, "Heights")
    for ax in (ax_plane, ax_height):
        _style_plot(ax)
    finish_figure(
        figure,
        title,
        subtitle,
        "Positions and heights are in the horizontal plane at the reference position of "
        "the array.",
    )
    return figure


@in_report_style
def plot_uv_coverage(u, v, title="Coverage of the uv plane", subtitle=None):
    """The places of the visibilities in the uv plane, each with its conjugate at
    ``(-u, -v)``: all of them, and the centre with the shortest baseline.

    Up to 5000 samples of a panel are drawn as points, more as their number in the cells
    of a grid.

    Parameters
    ----------
    u, v : array_like
        Wavelengths; NaN values are left out.
    title, subtitle : str, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Circle
    from matplotlib.patheffects import Normal, Stroke

    u = np.asarray(u, dtype=np.float64).ravel()
    v = np.asarray(v, dtype=np.float64).ravel()
    keep = np.isfinite(u) & np.isfinite(v)
    u, v = u[keep], v[keep]
    distance = np.hypot(u, v)
    shortest = float(distance[distance > 0].min(initial=np.inf))
    longest = float(distance.max(initial=0.0))
    if longest == 0.0:
        shortest = longest = 1.0
    halves = [1.05 * longest, min(12.0 * shortest, 1.05 * longest)]
    names = ["All baselines", "The shortest baselines"]
    if halves[1] > 0.5 * halves[0]:
        halves, names = halves[:1], names[:1]
    figure, axes = page_figure(3.0 if len(halves) == 2 else 4.2, 1, len(halves))
    for ax, half, name in zip(axes[0], halves, names, strict=True):
        unit, factor = next(
            (text, size)
            for text, size in (
                ("million wavelengths", 1e-6),
                ("thousand wavelengths", 1e-3),
                ("wavelengths", 1.0),
            )
            if half * size >= 1.0 or size == 1.0
        )
        shown = np.maximum(np.abs(u), np.abs(v)) <= half
        if np.count_nonzero(shown) > _MOST_UV_POINTS:
            edges = np.linspace(-half, half, 151)
            count, _, _ = np.histogram2d(u, v, bins=(edges, edges))
            # The conjugate samples are the same grid, turned by half a turn.
            count += count[::-1, ::-1]
            image = ax.imshow(
                np.where(count > 0, count, np.nan).T,
                origin="lower",
                extent=np.array([-half, half, -half, half]) * factor,
                interpolation="nearest",
                cmap=SEQUENTIAL_MAP,
                norm=LogNorm(0.5, max(float(count.max()), 1.0)),
                zorder=1,  # above the grid
            )
            bar = figure.colorbar(image, ax=ax, pad=0.02, aspect=22, shrink=0.8)
            numbers = [n for n in round_numbers(0.5, count.max(), 5) if n >= 1]
            bar.set_ticks(numbers, labels=[power_text(n) for n in numbers])
            bar.ax.minorticks_off()
            bar.ax.tick_params(labelsize=TEXT_SIZE, width=0.6, length=2.5)
            bar.set_label("Samples in a cell", size=TEXT_SIZE, color=INK)
        else:
            for sign in (1.0, -1.0):
                ax.plot(
                    sign * u[shown] * factor,
                    sign * v[shown] * factor,
                    color=COLORS[0],
                    rasterized=True,
                    **{**_POINTS, "markersize": 2.5},
                )
        if np.isfinite(shortest) and shortest > 0.02 * half:
            circle = Circle(
                (0.0, 0.0),
                shortest * factor,
                facecolor="none",
                edgecolor=INK,
                linestyle=(0, (4, 2)),
                linewidth=1.2,
                zorder=4,
            )
            circle.set_path_effects(
                [Stroke(linewidth=2.6, foreground="white"), Normal()]
            )
            ax.add_patch(circle)
        ax.set_aspect("equal")
        # u grows to the east, as the image has it.
        ax.set_xlim(half * factor, -half * factor)
        ax.set_ylim(-half * factor, half * factor)
        for axis_name in ("x", "y"):
            linear_axis(ax, axis_name, 5)
        ax.set_xlabel(f"u, to the east ({unit})")
        ax.set_ylabel(f"v, to the north ({unit})")
        panel_title(ax, name)
        _style_plot(ax)
    angle = 1.0 / shortest if np.isfinite(shortest) else np.nan
    explanation = (
        "Each sample is drawn with its conjugate at (\N{MINUS SIGN}u, \N{MINUS SIGN}v)."
    )
    if np.isfinite(angle):
        name, factor = angle_unit(angle, beam=True)
        explanation += (
            f" Dashed circle: the shortest baseline, {number_text(shortest, 3)} "
            "wavelengths; structures much larger than "
            f"{number_text(angle * factor, 3)} {name} are not measured."
        )
    finish_figure(figure, title, subtitle, explanation)
    return figure


def _largest(plane):
    """The largest finite absolute value, 0 without one."""
    return float(np.max(np.abs(plane), where=np.isfinite(plane), initial=0.0))


@in_report_style
def plot_signed_images(planes, titles, masks=None, title="Images", subtitle=None):
    """Signed images (differences, residuals) with pixel indices, each on a linear
    scale symmetric about 0, with the outline of its mask.

    Parameters
    ----------
    planes : sequence of numpy.ndarray, [n_l, n_m]
    titles : sequence of str
        Title of every panel.
    masks : sequence of (numpy.ndarray of bool, [n_l, n_m], or None), optional
        The mask outlined on every panel.
    title, subtitle : str, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    n_columns = min(2, len(planes))
    n_rows = int(np.ceil(len(planes) / n_columns))
    figure, axes = page_figure(2.7 * n_rows + 0.2, n_rows, n_columns, compress=True)
    masks = [None] * len(planes) if masks is None else masks
    for ax in axes.flat[len(planes) :]:
        ax.set_visible(False)
    for ax, plane, label, mask in zip(axes.flat, planes, titles, masks, strict=False):
        plane = np.asarray(plane, dtype=np.float64)
        finite = plane[np.isfinite(plane)]
        if finite.size and not finite.any():
            label += " (all zero)"
        image = ax.imshow(
            plane.T,
            origin="lower",
            interpolation="nearest",
            **color_scale(plane, signed=True),
        )
        add_color_bar(figure, image, ax, "", 2.3)
        if mask is not None and np.any(mask) and not np.all(mask):
            ax.contour(
                np.asarray(mask, dtype=np.float64).T,
                levels=[0.5],
                colors=INK,
                linewidths=0.8,
            )
        panel_title(ax, label, 2.7)
        ax.set_xlabel("Pixel along l")
        ax.set_ylabel("Pixel along m")
    finish_figure(
        figure,
        title,
        subtitle,
        None if all(mask is None for mask in masks) else "Dark line: edge of the mask.",
    )
    return figure


def _normal_density(x):
    return np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi)


# The histograms of a residual go to so many times the noise, in steps of a part of it.
_HISTOGRAM_REACH = 8.0
_HISTOGRAM_STEP = 0.25


@in_report_style
def plot_residual_histograms(
    planes,
    title,
    subtitle=None,
    explanation=None,
    unit="Jy/beam",
    noise_name="noise",
):
    """The distribution of the pixels of residual images against that of noise.

    Parameters
    ----------
    planes : list of dict
        For each image ``"title"``; ``"residual"``, its pixels (NaN values are left out);
        ``"noise"``, their noise, and ``"calculated"``, the noise that the
        weights of the visibilities give, or ``None``. A Gaussian with this noise that lies
        outside of the plot, for data without noise, is left out and has a sentence.
    title, subtitle, explanation : str, optional
        For :func:`~astroviper.distributed_applications.reports.figure_style.finish_figure`.
    unit : str, optional
        Of the residuals.
    noise_name : str, optional
        What the texts call the noise of the residuals, ``"rms"`` for data without noise.

    Returns
    -------
    matplotlib.figure.Figure
    """
    n_columns = min(2, len(planes))
    n_rows = int(np.ceil(len(planes) / n_columns))
    figure, axes = page_figure(1.9 * n_rows + 0.3, n_rows, n_columns)
    for ax in axes.flat[len(planes) :]:
        ax.set_visible(False)
    pixels = {"color": COLORS[0], "linestyle": "-", "linewidth": 1.4, "marker": ""}
    of_residual = {
        "color": INK,
        "linestyle": (0, (5, 2)),
        "linewidth": 1.1,
        "marker": "",
    }
    of_weights = {**of_residual, "color": COLORS[1], "linestyle": "-", "linewidth": 1.1}
    has_calculated = False
    # The images whose calculated noise is much smaller or larger than their own noise.
    outside = []
    shown = []
    for plane in planes:
        values = np.asarray(plane["residual"]).ravel()
        values = values[np.isfinite(values)]
        noise = float(plane["noise"])
        if not (np.isfinite(noise) and noise > 0):
            noise = float(np.std(values, dtype=np.float64)) if values.size else 0.0
        shown.append((values, noise))
    noises = [noise for _, noise in shown if noise > 0]
    # Panels with nearly the same noise have the same unit.
    is_alike = bool(noises) and max(noises) < 5.0 * min(noises)
    for ax, plane, (values, noise) in zip(axes.flat, planes, shown, strict=False):
        panel_title(ax, plane["title"])
        if not noise > 0:
            ax.set_axis_off()
            ax.text(0.5, 0.5, "0 in all pixels", ha="center", transform=ax.transAxes)
            continue
        reach = _HISTOGRAM_REACH * noise
        factor, name = brightness_unit(
            _HISTOGRAM_REACH * (min(noises) if is_alike else noise), unit
        )
        n_bins = int(round(2 * _HISTOGRAM_REACH / _HISTOGRAM_STEP))
        counts, edges = np.histogram(values, n_bins, (-reach, reach))
        ax.stairs(counts, edges * factor, baseline=0.5, zorder=3, **_stair_look(pixels))
        fine = np.linspace(-reach, reach, 401)
        for look, width in (
            (of_residual, noise),
            (of_weights, plane.get("calculated")),
        ):
            if width is None or not (np.isfinite(width) and width > 0):
                continue
            expected = values.size * _HISTOGRAM_STEP * noise / width
            if look is of_weights:
                # A line at 0 much narrower than a bin, or below the lowest number.
                highest = expected * _normal_density(0.0)
                if width < 0.2 * _HISTOGRAM_STEP * noise or highest <= 0.5:
                    outside.append((plane["title"], width))
                    continue
                has_calculated = True
            ax.plot(
                fine * factor,
                expected * _normal_density(fine / width),
                zorder=4,
                **look,
            )
        ax.set_yscale("log")
        ax.set_ylim(0.5, 3.0 * counts.max(initial=1))
        ax.set_xlim(-reach * factor, reach * factor)
        logarithmic_axis(ax)
        ax.set_xlabel(f"Residual ({name})")
        ax.set_ylabel("Pixels in a bin")
        beyond = values.size - int(counts.sum())
        if beyond:
            # Not in the plot, where it would hide the histogram.
            part = part_text(beyond / values.size)
            largest = number_text(np.abs(values).max() / noise, 2)
            text = f"{part} beyond, up to {largest} \N{MULTIPLICATION SIGN} the {noise_name}"
            panel_title(ax, f"{plane['title']}\n{text}")
        _style_plot(ax)
    handles = [
        _line_handle(pixels, "Pixels of the residual"),
        _line_handle(of_residual, f"Gaussian with the {noise_name} of the residual"),
    ]
    if has_calculated:
        handles.append(
            _line_handle(of_weights, "Gaussian with the noise that the weights give")
        )
    if outside:
        factor, name = brightness_unit(max(width for _, width in outside), unit)
        values = ", ".join(
            f"{number_text(width * factor, 2)} in {of_plane}"
            for of_plane, width in outside
        )
        explanation = " ".join(
            [
                *([explanation] if explanation else []),
                "Not drawn, because it lies outside of the plot: the Gaussian with the "
                f"noise that the weights give ({name}: {values}).",
            ]
        )
    finish_figure(figure, title, subtitle, explanation, handles)
    return figure


def _stair_look(look):
    """A look of a line for :meth:`matplotlib.axes.Axes.stairs`, which has no marks."""
    return {name: value for name, value in look.items() if name != "marker"}


@in_report_style
def plot_visibility_comparison(
    uv_distance, visibility, expected, noise, title="Visibilities", subtitle=None
):
    """Visibilities against an independent prediction of them, and their noise
    against the noise their weights give.

    Parameters
    ----------
    uv_distance : array_like, [n]
        Wavelengths.
    visibility, expected : array_like of complex, [n]
        The visibilities and their prediction, at the same samples.
    noise : array_like
        Noise samples in units of the standard deviation the weights give, for
        example the real and imaginary parts of the noise times
        ``sqrt(WEIGHT)``.
    title, subtitle : str, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib.lines import Line2D

    uv_distance = np.asarray(uv_distance, dtype=np.float64) / 1e3
    visibility = np.asarray(visibility, dtype=np.complex128)
    expected = np.asarray(expected, dtype=np.complex128)
    noise = np.asarray(noise, dtype=np.float64).ravel()
    figure, axes = page_figure(2.2, 1, 3)

    ax = axes[0, 0]
    ax.plot(uv_distance, np.abs(expected), "o", color=COLORS[0], markersize=4)
    ax.plot(uv_distance, np.abs(visibility), ".", color=COLORS[1], markersize=3)
    ax.set_ylabel("Amplitude (Jy)")
    panel_title(ax, "Visibilities")

    ax = axes[0, 1]
    difference = np.abs(visibility - expected)
    equal = difference == 0
    ax.plot(uv_distance[~equal], difference[~equal], ".", color=COLORS[2])
    if not equal.all():
        logarithmic_axis(ax)
    ax.set_ylabel("|Difference| (Jy)")
    panel_title(ax, f"Difference (0 for {count_text(int(equal.sum()), 'samples')})")
    for ax in axes[0, :2]:
        ax.set_xlabel("uv distance (1000 wavelengths)")

    ax = axes[0, 2]
    edges = np.linspace(-5.0, 5.0, 81)
    # a density over all the samples, those beyond the axis counted
    beyond = np.count_nonzero(np.abs(noise) > edges[-1])
    ax.hist(
        noise,
        bins=edges,
        weights=np.full(noise.size, 1.0 / (noise.size * np.diff(edges)[0])),
        histtype="step",
        color=COLORS[2],
        linewidth=1.3,
    )
    x = np.linspace(edges[0], edges[-1], 201)
    ax.plot(x, _normal_density(x), "--", color=INK, linewidth=1.0)
    logarithmic_axis(ax)
    ax.set_xlabel("Noise / noise of the weights")
    ax.set_ylabel("Density")
    moments = [number_text(value, 3) for value in (noise.mean(), noise.std())]
    panel_title(ax, f"Noise: mean {moments[0]},\nrms {moments[1]}")
    for ax in axes[0]:
        _style_plot(ax)
    finish_figure(
        figure,
        title,
        subtitle,
        f"Noise beyond the axis: {count_text(beyond, 'samples')}." if beyond else None,
        [
            Line2D(
                [],
                [],
                color=COLORS[0],
                marker="o",
                linestyle="none",
                label="prediction",
            ),
            Line2D(
                [],
                [],
                color=COLORS[1],
                marker=".",
                linestyle="none",
                label="visibilities",
            ),
            Line2D([], [], color=COLORS[2], label="difference, noise"),
            Line2D([], [], color=INK, linestyle="--", label="normal distribution"),
        ],
    )
    return figure


def _image_panel(figure, ax, plane, title, cmap, norm, mask=None):
    """``plane`` drawn as ``plane.T`` with ``origin="lower"``, its color bar
    (ticks outside the linear part of an asinh scale) and, if given, the
    outline of ``mask``."""
    from matplotlib.ticker import FormatStrFormatter

    ax.set_xlabel("l pixel")
    if not np.isfinite(plane).any():
        ax.set_title(f"{title} (no finite pixel)", fontsize=10)
        return
    image = ax.imshow(
        plane.T, origin="lower", cmap=cmap, norm=norm, interpolation="nearest"
    )
    if mask is not None and np.any(mask) and not np.all(mask):
        ax.contour(
            np.asarray(mask, dtype=np.float64).T,
            levels=[0.5],
            colors="#1f2328",
            linewidths=0.8,
        )
    colorbar = figure.colorbar(image, ax=ax, shrink=0.8)
    if hasattr(norm, "linear_width"):
        colorbar.set_ticks(_asinh_ticks(norm.linear_width, plane))
    else:  # every tick in full: an exponent above the bar would hit the titles
        colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1e"))
    ax.set_title(title, fontsize=10)


def _signed_norm(plane, limit=None):
    """A linear scale symmetric about 0, to ``limit`` or the largest value."""
    from matplotlib.colors import Normalize

    limit = (_largest(plane) if limit is None else limit) or 1.0
    return Normalize(-limit, limit)


def _asinh_ticks(linear_width, values):
    """Color bar ticks of an asinh stretch: 0 and the powers of ten (of the
    signs present) outside its linear part, which crowd no tick near 0."""
    finite = values[np.isfinite(values)]
    ticks = [0.0]
    for sign, largest in ((1.0, finite.max()), (-1.0, -finite.min())):
        if largest > 2.0 * linear_width:
            exponents = range(
                int(np.ceil(np.log10(2.0 * linear_width))),
                int(np.floor(np.log10(largest))) + 1,
            )
            ticks += [sign * 10.0**exponent for exponent in exponents]
    return sorted(ticks)


def _record_values(record, name, n):
    """The first ``n`` values of a field of a convergence record, float, or
    ``None`` without the field."""
    if name not in record:
        return None
    return np.asarray(
        [np.nan if value is None else value for value in list(record[name])[:n]],
        dtype=np.float64,
    )


def _moments(values):
    """Skew and excess kurtosis."""
    if values.min() == values.max():
        return np.nan, np.nan
    deviation = values - values.mean()
    variance = np.mean(deviation**2)
    return (
        np.mean(deviation**3) / variance**1.5,
        np.mean(deviation**4) / variance**2 - 3.0,
    )


def _residual_histogram(ax, residual, mask, sigma):
    """The distribution of the finite residual pixels, in and outside the mask,
    in units of ``sigma`` (or of their standard deviation), against N(0, 1)."""
    finite = np.isfinite(residual)
    unit = sigma or (float(np.std(residual[finite])) if finite.any() else 0.0) or 1.0
    if mask is None:
        regions = [("all pixels", residual[finite])]
    else:
        regions = [
            ("in the mask", residual[mask & finite]),
            ("outside", residual[~mask & finite]),
        ]
    edges = np.linspace(-6.0, 6.0, 97)
    for index, (label, values) in enumerate(regions):
        if values.size:
            # a density over all the values, those beyond the axis counted
            beyond = np.count_nonzero(np.abs(values / unit) > edges[-1])
            ax.hist(
                values / unit,
                bins=edges,
                weights=np.full(values.size, 1.0 / (values.size * np.diff(edges)[0])),
                histtype="step",
                color=COLORS[index],
                linewidth=1.5,
                label=label + (f" ({beyond} beyond ±6)" if beyond else ""),
            )
    x = np.linspace(edges[0], edges[-1], 241)
    ax.plot(
        x,
        np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi),
        "--",
        color=MUTED,
        linewidth=1,
        label="N(0, 1)",
    )
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 2.0)
    ax.set_xlabel("residual / sigma" if sigma else "residual / its standard deviation")
    ax.set_title("residual distribution", fontsize=10)
    ax.grid(True, **GRID)
    ax.legend(fontsize=7)


def _model_update_panels(
    figure,
    record,
    residual,
    mask,
    true_flux,
    threshold,
    sigma,
    stop_descriptions,
    final_entropy,
):
    """The panels of the convergence record, one point per model update and,
    after them, a star for the residual written (``final``)."""
    from matplotlib.ticker import MaxNLocator

    n = len(record["model_update_stop_code"])
    update = np.arange(1, n + 1)
    final = n + 1
    region = "in the image" if mask is None else "in the mask"
    inside = residual.ravel() if mask is None else residual[mask]
    inside = inside[np.isfinite(inside)]
    axes = figure.subplots(1, 7)

    ax = axes[0]
    ax.plot(
        update,
        np.abs(_record_values(record, "start_peakres", n)),
        "o-",
        color=COLORS[0],
        markersize=4,
        label="at the start",
    )
    end = _record_values(record, "peakres", n)
    if end is not None:
        ax.plot(
            update,
            np.abs(end),
            "o",
            markerfacecolor="none",
            color=COLORS[0],
            markersize=5,
            label="at the end",
        )
    if inside.size:
        ax.plot(
            final,
            np.abs(inside).max(),
            "*",
            color=COLORS[0],
            markersize=9,
            label="final",
        )
    ax.hlines(
        _record_values(record, "threshold_per_cycle", n),
        update - 0.4,
        update + 0.4,
        color=COLORS[1],
        linestyle="--",
        label="threshold_per_cycle",
    )
    if threshold:
        ax.axhline(threshold, color=MUTED, linestyle=":", label="threshold")
    ax.set_yscale("log")
    ax.set_title(f"|peak residual| {region}", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[1]
    flux = _record_values(record, "model_flux", n)
    ax.plot(update, flux, "o-", color=COLORS[0], markersize=4, label="model")
    if true_flux is not None:
        ax.axhline(true_flux, color=MUTED, linestyle=":", label="truth")
    negative = _record_values(record, "model_flux_negative", n)
    label = "model flux"
    if negative is not None and flux[-1]:
        label += f" (negative {100 * abs(negative[-1] / flux[-1]):.2f} %)"
    ax.set_title(label, fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[2]
    iterations = _record_values(record, "iter_done", n)
    codes = np.asarray(record["model_update_stop_code"][:n], dtype=int)
    descriptions = stop_descriptions or {}
    known = sorted(descriptions)
    for code in sorted(set(codes.tolist())):
        index = known.index(code) if code in known else len(known) + code
        chosen = codes == code
        ax.bar(
            update[chosen],
            iterations[chosen],
            color=COLORS[index % len(COLORS)],
            label=f"{code} {descriptions.get(code, '')}".strip(),
        )
    ax.set_ylim(0, 1.45 * max(_largest(iterations), 1.0))
    ax.set_title(f"iterations ({int(np.nansum(iterations))})", fontsize=10)
    ax.legend(fontsize=6, title="model update stop", title_fontsize=7, loc="upper left")

    ax = axes[3]
    for kind, name, label in (
        ("residual-shaped", "n_residual_components", "residual-shaped"),
        ("Asp Gaussian", "n_scale_components", "Asp Gaussian"),
        ("significance", "n_significance_components", "significance (a subset)"),
        ("point", "n_point_components", "point"),
        ("Hogbom run", "n_hogbom_runs", "Hogbom runs"),
    ):
        counts = _record_values(record, name, n)
        if counts is None or not np.nansum(counts):
            continue
        style = _COMPONENT_STYLES[kind]
        ax.plot(
            update,
            np.where(counts > 0, counts, np.nan),
            marker=style["marker"],
            color=style["color"],
            markersize=5,
            label=f"{label} ({int(np.nansum(counts))})",
        )
    ax.set_yscale("log")
    ax.set_title("components and Hogbom runs per model update", fontsize=10)
    if ax.get_legend_handles_labels()[0]:
        ax.set_ylim(top=30 * ax.get_ylim()[1])  # room for the legend
        ax.legend(fontsize=7)

    ax = axes[4]
    rms_in = _record_values(record, "start_rms_in_mask", n)
    ax.plot(update, rms_in, "o-", color=COLORS[0], markersize=4, label=f"rms {region}")
    if inside.size:
        ax.plot(final, np.sqrt(np.mean(inside**2)), "*", color=COLORS[0], markersize=9)
    mad = _record_values(record, "start_mad_rms_outside_mask", n)
    if mask is not None and mad is not None and np.isfinite(mad).any():
        outside = residual[~mask]
        outside = outside[np.isfinite(outside)]
        ax.plot(
            update, mad, "s-", color=COLORS[1], markersize=4, label="MAD rms outside"
        )
        if outside.size:
            ax.plot(
                final,
                1.4826 * np.median(np.abs(outside - np.median(outside))),
                "*",
                color=COLORS[1],
                markersize=9,
            )
    if sigma:
        ax.axhline(sigma, color=MUTED, linestyle=":", label="sigma")
    ax.set_yscale("log")
    ax.set_title("residual at the start (star: final)", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[5]
    moments = _moments(inside) if inside.size else (np.nan, np.nan)
    for index, (name, label) in enumerate(
        (
            ("start_skew_in_mask", "skew"),
            ("start_excess_kurtosis_in_mask", "excess kurtosis"),
        )
    ):
        values = _record_values(record, name, n)
        if values is not None:
            ax.plot(
                update,
                values,
                marker=line_style(index)["marker"],
                color=COLORS[index],
                markersize=4,
                label=label,
            )
        ax.plot(final, moments[index], "*", color=COLORS[index], markersize=9)
    ax.axhline(0.0, color=MUTED, linewidth=0.8)
    ax.set_title(f"residual {region} (star: final)", fontsize=10)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7)

    ax = axes[6]
    entropy = _record_values(record, "entropy", n + 1)
    ax.plot(update, entropy[:n], "o-", color=COLORS[0], markersize=4)
    # cube imaging records the closing stop test too
    final_entropy = entropy[n] if entropy.size > n else final_entropy
    title = "residual entropy at the start"
    if final_entropy is not None and np.isfinite(final_entropy):
        ax.plot(final, final_entropy, "*", color=COLORS[0], markersize=9)
        title += " (star: final)"
    ax.set_title(title, fontsize=10)

    for ax in axes:
        ax.set_xlim(0.5, final + 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("model update")
        ax.grid(True, **GRID)


def _iteration_history_panels(figure, record, mask, true_flux, shape):
    """The panels of the iteration history, one point per component."""
    from matplotlib.ticker import MaxNLocator

    n = len(record["model_update_stop_code"])

    def flat(name):
        return np.concatenate(
            [np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in record[name][:n]]
        )

    scale = flat("iteration_component_scale")
    counts = [np.size(v) for v in record["iteration_component_scale"][:n]]
    boundaries = np.cumsum(counts)[:-1]
    component = np.arange(scale.size)
    kinds = np.where(
        scale < 0, "residual-shaped", np.where(scale > 0, "Asp Gaussian", "point")
    )
    present = [kind for kind in _COMPONENT_STYLES if np.any(kinds == kind)]
    # the most numerous kind first, so that the rarer ones are drawn on top
    drawn = sorted(present, key=lambda kind: -np.sum(kinds == kind))
    axes = figure.subplots(1, 6)

    def by_kind(ax, values, size=4):
        for kind in drawn:
            chosen = kinds == kind
            ax.scatter(
                component[chosen],
                values[chosen],
                s=size,
                color=_COMPONENT_STYLES[kind]["color"],
                marker=_COMPONENT_STYLES[kind]["marker"],
                label=f"{kind} ({int(chosen.sum())})",
                rasterized=True,
            )

    ax = axes[0]
    by_kind(ax, np.abs(flat("iteration_peak_residual")))
    threshold = _record_values(record, "threshold_per_cycle", n)
    starts = np.concatenate([[0], np.cumsum(counts)])
    for k in range(n):
        ax.hlines(
            threshold[k], starts[k], starts[k + 1], color=COLORS[1], linestyle="--"
        )
    ax.set_yscale("log")
    ax.set_title("|peak residual| before every component", fontsize=10)
    ax.legend(fontsize=7, markerscale=2, loc="upper right")

    ax = axes[1]
    by_kind(ax, flat("iteration_residual_rms"))
    ax.set_yscale("log")
    region = "in the image" if mask is None else "in the mask"
    ax.set_title(f"residual rms {region} after it", fontsize=10)

    ax = axes[2]
    ax.plot(component, flat("iteration_model_flux"), color=COLORS[0], linewidth=1.2)
    if true_flux is not None:
        ax.axhline(true_flux, color=MUTED, linestyle=":")
    ax.set_title("model flux after it", fontsize=10)

    ax = axes[3]
    by_kind(ax, scale)
    ax.set_title("component scale (pixels; -1 residual-shaped)", fontsize=10)

    for ax in axes[:4]:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        for boundary in boundaries:
            ax.axvline(boundary, color="#afb8c1", linewidth=0.6)
        ax.set_xlabel("component")
        ax.grid(True, **GRID)

    ax = axes[4]
    flux = flat("iteration_component_flux")
    l_pixel, m_pixel = flat("iteration_component_l"), flat("iteration_component_m")
    largest = np.abs(flux).max() if flux.size else 1.0
    for kind in drawn:
        chosen = kinds == kind
        ax.scatter(
            l_pixel[chosen],
            m_pixel[chosen],
            s=2 + 30 * np.sqrt(np.abs(flux[chosen]) / largest),
            color=_COMPONENT_STYLES[kind]["color"],
            marker=_COMPONENT_STYLES[kind]["marker"],
            alpha=0.5,
            rasterized=True,
        )
    if mask is not None and mask.any() and not mask.all():
        ax.contour(
            np.asarray(mask, dtype=np.float64).T,
            levels=[0.5],
            colors="#1f2328",
            linewidths=0.8,
        )
    ax.set_xlim(-0.5, shape[0] - 0.5)
    ax.set_ylim(-0.5, shape[1] - 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("l pixel")
    ax.set_ylabel("m pixel")
    ax.set_title("where the components are", fontsize=10)

    ax = axes[5]
    totals = [flux[kinds == kind].sum() for kind in present]
    ax.bar(
        present, totals, color=[_COMPONENT_STYLES[kind]["color"] for kind in present]
    )
    for x, (kind, total) in enumerate(zip(present, totals, strict=True)):
        ax.annotate(
            f"{int(np.sum(kinds == kind))}",
            (x, total),
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax.set_title("net flux and number of components", fontsize=10)
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(True, axis="y", **GRID)


def plot_plane_deconvolution_summary(
    record,
    model,
    residual,
    restored=None,
    mask=None,
    truth=None,
    model_error=None,
    true_flux=None,
    threshold=None,
    sigma=None,
    stop_descriptions=None,
    final_entropy=None,
    title=None,
):
    """What the deconvolution of one image plane did: its images, the
    convergence record of its model updates and, if the record holds it, the
    iteration history of its components.

    Three rows of panels. The images: the truth at the resolution of the
    restored image, the restored image, the model, the residual (the clean mask
    outlined), the model error and the distribution of the residual against
    that of Gaussian noise. One point per model update: the peak residual at its
    start and end with ``threshold_per_cycle``, the model flux, the iterations
    by stop code, the components of every kind, the rms of the residual and its
    skew, excess kurtosis and entropy; a star marks the residual written. With
    ``record_iteration_history`` (the ``iteration_*`` fields), one point per
    component: the peak residual before it, the rms of the residual after it,
    the model flux, its scale, where the components are and their net flux by
    kind. Without the history the third row is left out, without a model
    update the second too.

    Parameters
    ----------
    record : dict or None
        The convergence record of the plane: its fields in the ``"deconvolution"``
        record the imagers return, each with one value per model update (cube
        imaging adds the closing stop test to the fields of the residual). The
        fields ``model_update_stop_code``, ``iter_done``, ``start_peakres``,
        ``threshold_per_cycle``, ``model_flux``, ``start_rms_in_mask`` and
        ``entropy`` are needed; the others are drawn when present. A run that
        made no model update has no record (continuum imaging) or one without
        ``model_update_stop_code`` (cube imaging).
    model, residual : numpy.ndarray, [n_l, n_m]
    restored : numpy.ndarray, [n_l, n_m], optional
    mask : numpy.ndarray of bool, [n_l, n_m], optional
        The clean mask; ``None`` for none (the whole image).
    truth, model_error : numpy.ndarray, [n_l, n_m], optional
        The true sky at the resolution of the restored image, and the error of
        the model at that resolution, in the units of the restored image.
    true_flux : float, optional
        The flux of the true sky the model holds.
    threshold : float, optional
        The stopping threshold.
    sigma : float, optional
        The noise of the image; the residual is shown to 5 sigma and its
        distribution in units of sigma.
    stop_descriptions : dict, optional
        ``{code: description}`` of the model update stop codes.
    final_entropy : float, optional
        The entropy of the residual written, where the record does not hold it
        (continuum imaging returns it in its ``"residual_statistics"``).
    title : str, optional
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from matplotlib.colors import AsinhNorm
    from matplotlib.figure import Figure

    residual = np.asarray(residual, dtype=np.float64)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
    n = len((record or {}).get("model_update_stop_code", []))
    history = n > 0 and any(
        np.size(v) for v in record.get("iteration_component_scale", [])[:n]
    )
    n_rows = 1 + (n > 0) + history
    figure = Figure(figsize=(26.0, 4.2 * n_rows), layout="constrained")
    rows = figure.subfigures(n_rows, 1, squeeze=False)[:, 0]

    panels = [
        ("truth at the clean beam", truth, "asinh"),
        ("restored image", restored, "asinh"),
        ("model", model, "asinh"),
        ("residual", residual, "signed"),
        ("model error", model_error, "signed"),
    ]
    panels = [panel for panel in panels if panel[1] is not None]
    axes = rows[0].subplots(1, len(panels) + 1)
    for ax, (label, plane, stretch) in zip(axes, panels, strict=False):
        plane = np.asarray(plane, dtype=np.float64)
        if stretch == "asinh":
            _image_panel(
                rows[0],
                ax,
                plane,
                label,
                SEQUENTIAL_MAP,
                AsinhNorm(linear_width=0.01 * (_largest(plane) or 1.0)),
            )
        elif label == "residual":
            limit = 5 * sigma if sigma else None
            _image_panel(
                rows[0],
                ax,
                plane,
                "residual" + (" (5 sigma)" if sigma else ""),
                SIGNED_MAP,
                _signed_norm(plane, limit),
                mask,
            )
        else:
            _image_panel(rows[0], ax, plane, label, SIGNED_MAP, _signed_norm(plane))
    axes[0].set_ylabel("m pixel")
    _residual_histogram(axes[-1], residual, mask, sigma)

    if n:
        _model_update_panels(
            rows[1],
            record,
            residual,
            mask,
            true_flux,
            threshold,
            sigma,
            stop_descriptions,
            final_entropy,
        )
    else:
        title = f"{title}: no model update" if title else "no model update"
    if history:
        _iteration_history_panels(rows[2], record, mask, true_flux, residual.shape)
    if title:
        figure.suptitle(title, fontsize=12)
    return figure
