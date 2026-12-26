"""Helpers of the tests of figures: what a figure says, and whether it can be read."""

import itertools
import re

import numpy as np

# A text may reach this many points beyond the canvas or into another text: the boxes of
# the renderer are a little larger than the ink.
TOLERANCE = 0.75
# Points between two labels of the ticks of a horizontal axis: a space has 2.5.
SPACE = 2.5
# Smaller letters cannot be read. A figure that is wider than a page, in points, is made as
# wide as the page, with its letters.
SMALLEST_LETTERS = 6.5
PAGE_WIDTH = 7.0 * 72.0


def figure_texts(figure):
    """What stands around the panels of a figure: the title, the text under it and the
    explanation, each without its line breaks, and the entries of the legend."""
    texts = [" ".join(text.get_text().split()) for text in figure.texts]
    legends = [text for legend in figure.legends for text in legend.get_texts()]
    return texts + [" ".join(text.get_text().split()) for text in legends]


def drawn_texts(figure):
    """Draw a figure and return the texts that a reader sees.

    Parameters
    ----------
    figure : matplotlib.figure.Figure

    Returns
    -------
    texts : list of (matplotlib.text.Text, numpy.ndarray)
        Each text and the corners of its box in points, shape (4, 2), also if it is
        rotated. A transparent text and one that is clipped away completely are left out.
    size : numpy.ndarray, [2]
        Width and height of the canvas in points.
    """
    from unittest import mock

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import to_rgba
    from matplotlib.text import Text

    canvas = FigureCanvasAgg(figure)
    canvas.draw()  # the layout moves the axes in the first drawing
    found = {}
    draw = Text.draw

    def record(self, renderer, *args, **kwargs):
        if self.get_visible() and self.get_text().strip():
            found[id(self)] = (self, renderer)
        return draw(self, renderer, *args, **kwargs)

    with mock.patch.object(Text, "draw", record):
        canvas.draw()
    points = 72.0 / figure.dpi
    texts = []
    for text, renderer in found.values():
        box = text.get_window_extent(renderer)
        clip = _clip_of(text)
        is_seen = to_rgba(text.get_color(), text.get_alpha())[3] > 0
        if is_seen and (clip is None or clip.overlaps(box)):
            texts.append((text, _corners(text, box, renderer) * points))
    return texts, np.array(figure.get_size_inches()) * 72.0


def _clip_of(text):
    """The box in pixels outside of which a text is cut, None without one."""
    return text.get_clip_box() if text.get_clip_on() else None


def _box_corners(box):
    """The corners of a :class:`matplotlib.transforms.Bbox`."""
    return np.array(
        [[box.x0, box.y0], [box.x1, box.y0], [box.x1, box.y1], [box.x0, box.y1]]
    )


def _corners(text, box, renderer):
    """The corners of the box of a text in pixels, turned with the text."""
    angle = text.get_rotation()
    if angle % 90 == 0:
        return _box_corners(box)
    centre = np.array([0.5 * (box.x0 + box.x1), 0.5 * (box.y0 + box.y1)])
    text.set_rotation(0.0)
    try:
        flat = text.get_window_extent(renderer)
    finally:
        text.set_rotation(angle)
    half = 0.5 * np.array([flat.width, flat.height])
    turn = np.deg2rad(angle)
    matrix = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    return centre + (signs * half) @ matrix.T


def _depth(first, second):
    """How far two convex boxes reach into each other: the smallest move that parts them;
    0 or less for boxes that do not touch."""
    depth = np.inf
    for box in (first, second):
        for corner, following in zip(box[:2], box[1:3], strict=True):
            side = following - corner
            length = np.hypot(*side)
            if length == 0:
                continue
            normal = np.array([-side[1], side[0]]) / length
            a, b = first @ normal, second @ normal
            depth = min(depth, a.max() - b.min(), b.max() - a.min())
    return depth


_SUPERSCRIPTS = "\u2070\xb9\xb2\xb3\u2074\u2075\u2076\u2077\u2078\u2079\u207b"
_DIGITS_OF = str.maketrans(_SUPERSCRIPTS, "0123456789-")
# A number or a power of ten, and a unit.
_NUMBER = re.compile(
    r"(?:(?:(?P<factor>-?[\d.]+) ?\* ?|(?P<sign>-?))10\^(?P<power>-?\d+)"
    r"|(?P<number>-?[\d.]+(?:e[-+]?\d+)?))(?: ?[^\d\s]+(?: per \w+)?)?"
)


def _number(text):
    """The number that a label of a tick writes, also in mathtext or with a unit behind it;
    None for another text."""
    text = re.sub(r"\$|\\mathdefault|[{}]", "", text).replace("\\times", "*")
    text = text.replace("\N{MULTIPLICATION SIGN}", "*").replace("\N{MINUS SIGN}", "-")
    text = re.sub(
        f"[{_SUPERSCRIPTS}]+", lambda power: "^" + power[0].translate(_DIGITS_OF), text
    )
    found = _NUMBER.fullmatch(text)
    if found is None:
        return None
    if found["number"] is not None:
        return float(found["number"])
    return float(found["factor"] or f"{found['sign']}1") * 10.0 ** int(found["power"])


def _labels(axis):
    """The texts at the ticks of an axis that are in its range, and are shown."""
    low, high = sorted(axis.get_view_interval())
    texts = [
        tick.label1.get_text() or tick.label2.get_text()
        for tick in axis.get_major_ticks()
        if low <= tick.get_loc() <= high
        and (tick.label1.get_visible() or tick.label2.get_visible())
    ]
    return [text for text in texts if text]


def _smallest_gap(axis):
    """Points between the nearest two labels of an axis that lie beside each other."""
    figure = axis.get_figure(root=True)
    boxes = [
        label.get_window_extent()
        for tick in axis.get_major_ticks()
        for label in (tick.label1, tick.label2)
        if label.get_visible() and label.get_text() and label.get_rotation() % 180 == 0
    ]
    boxes.sort(key=lambda box: box.x0)
    gaps = [
        (right.x0 - left.x1) * 72.0 / figure.dpi
        for left, right in itertools.pairwise(boxes)
        # Labels in two lines are not beside each other.
        if min(left.y1, right.y1) > max(left.y0, right.y0)
    ]
    return min(gaps, default=np.inf)


def _axis_problems(figure):
    """The axes of a drawn figure that a reader cannot use: with a factor or an offset
    beside them, with the same number twice, with fewer than three numbers though there is
    room for them, or with a label but no numbers, neither here nor at the panels that
    share the axis."""
    problems = []
    for ax in figure.axes:
        if not ax.get_visible() or not ax.axison:
            continue
        box = ax.get_window_extent()
        for axis, name, room in (
            (ax.xaxis, "x", box.width / figure.dpi - 0.9),
            (ax.yaxis, "y", box.height / figure.dpi - 0.55),
        ):
            label = " ".join(axis.get_label().get_text().split())
            where = f"The {name} axis {label!r}"
            if axis.get_offset_text().get_text():
                offset = axis.get_offset_text().get_text()
                problems.append(f"{where} has {offset!r} beside it")
            texts = _labels(axis)
            sharing = getattr(ax, f"get_shared_{name}_axes")().get_siblings(ax)
            if label and not any(_labels(getattr(a, f"{name}axis")) for a in sharing):
                problems.append(f"{where} has no numbers")
            numbers = [_number(text) for text in texts]
            if len(set(texts)) < len(texts) and None not in numbers:
                problems.append(f"{where} repeats a number: {texts}")
            if name == "x" and _smallest_gap(axis) < SPACE:
                problems.append(f"{where} has no space between its labels: {texts}")
            if room < 0 or not numbers or None in numbers or len(numbers) >= 3:
                continue  # names, or no labels: those of another panel count
            if len(numbers) == 1 and "one channel" in label:
                continue
            # Counts and indices: all the whole numbers that the axis has.
            low, high = sorted(axis.get_view_interval())
            whole = np.arange(np.ceil(low), np.floor(high) + 1)
            if np.array_equal(numbers, whole):
                continue
            problems.append(f"{where} has only the numbers {texts}")
    return problems


def text_problems(figure, tolerance=TOLERANCE):
    """The texts of a figure that are too small, that are cut or that overlap, and axes
    without numbers.

    The figure is drawn, and the boxes of all visible texts are compared: titles, labels
    of axes and ticks, color bars, legends, annotations and texts of the figure. A text
    must also not run into another panel or color bar than its own, which would hide it.
    An axis needs three different numbers with a space between them, and without a factor
    or an offset beside them. The letters have at least :data:`SMALLEST_LETTERS` points.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
    tolerance : float, optional
        Points.

    Returns
    -------
    list of str
        One line for each text that is too small, is cut, leaves the canvas or runs into
        another panel, for each pair of texts that overlap and for each axis whose numbers
        do not help; empty for a figure without a problem.
    """
    texts, size = drawn_texts(figure)
    points = 72.0 / figure.dpi
    panels = [
        (ax, _box_corners(ax.get_window_extent()) * points)
        for ax in figure.axes
        if ax.get_visible()
    ]
    problems = []
    for text, corners in texts:
        letters = text.get_fontsize() * min(1.0, PAGE_WIDTH / size[0])
        if letters < SMALLEST_LETTERS:
            problems.append(f"{text.get_text()!r} has letters of {letters:.1f} points")
        clip = _clip_of(text)
        if clip is not None:
            low, high = np.reshape(clip.extents, (2, 2)) * points
            if (corners < low - tolerance).any() or (corners > high + tolerance).any():
                problems.append(f"{text.get_text()!r} is cut at the edge of its panel")
        if (corners < -tolerance).any() or (corners > size + tolerance).any():
            problems.append(
                f"{text.get_text()!r} leaves the canvas: "
                f"{corners.min(axis=0).round(1)} to {corners.max(axis=0).round(1)} of "
                f"{size.round(1)} points"
            )
        own = next((box for ax, box in panels if ax is text.axes), None)
        for _, box in panels:
            # An inset or a second axis lies over the panel of the text.
            inside = own is not None and _depth(own, box) > tolerance
            if not inside and _depth(corners, box) > tolerance:
                problems.append(f"{text.get_text()!r} runs into another panel")
    for (first, a), (second, b) in itertools.combinations(texts, 2):
        if _depth(a, b) > tolerance:
            problems.append(f"{first.get_text()!r} overlaps {second.get_text()!r}")
    return problems + _axis_problems(figure)
