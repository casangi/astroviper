"""A PDF of letter pages on which the texts, tables and pictures of a report flow from top
to bottom.

matplotlib, which draws the figures, also writes the pages, so that a report needs no other
package. It has no function for the outline of a file, the list of the sections that a
program shows beside the pages: :func:`_add_outline` adds it to the finished file.
"""

from __future__ import annotations

import io
import os
import re
import textwrap
import typing

import numpy as np

from astroviper.distributed_applications.reports.figure_style import (
    FIGURE_DPI,
    in_report_style,
    longest_word_width,
    text_width,
    wrap_text,
)

__all__ = ["PdfFlow"]

# The page, its margins, and the space under each item, in inches.
_PAGE_WIDTH, _PAGE_HEIGHT = 8.5, 11.0
_MARGIN = 0.6
_GAP = 0.08
_TEXT_WIDTH = _PAGE_WIDTH - 2 * _MARGIN
_TEXT_HEIGHT = _PAGE_HEIGHT - 2 * _MARGIN

# The distance of two lines of text, as a part of the size of their letters.
_LINE_SPACING = 1.25
# The part of a line above the foot of its letters.
_ABOVE_BASELINE = 0.78
# Points.
_CAPTION_SIZE = 8
_TABLE_SIZE = 7.5
_MONOSPACE_SIZE = 7
# The width of a letter of the monospace font, as a part of its size.
_MONOSPACE_LETTER = 0.602

_TEXT_COLOR = "#1f2328"
_QUIET_COLOR = "#57606a"
_RULE_COLOR = "#8c959f"
_LIGHT_RULE_COLOR = "#d0d7de"

# Inches between two columns of a table, and above and below the text of a row.
_COLUMN_GAP = 0.14
_ROW_PADDING = 0.03
# A word that is longer than this is broken if its column has no room, and a column of long
# texts gets at least this width.
_WORD_WIDTH = 1.6
_LONG_TEXT = 24  # letters
# A table that is shorter than this part of a page is not split.
_UNSPLIT = 0.4
# A picture gets smaller, down to this part, if it then has room on the page: its letters of
# 8 points have 7 at least.
_SMALLEST_PICTURE = 0.88


class _Lines(typing.NamedTuple):
    """Lines of text of one size, and their style (:class:`matplotlib.text.Text`)."""

    lines: list
    size: float
    style: dict

    @property
    def line_height(self):
        """Inches."""
        return _LINE_SPACING * self.size / 72

    @property
    def height(self):
        """Inches, with the space under the lines."""
        return len(self.lines) * self.line_height + _GAP


class _Table(typing.NamedTuple):
    """A table that is not wider than the page."""

    widths: list  # of the columns, inches
    numeric: list  # whether a column has numbers, which stand on the right
    rows: list  # the lines of each cell of each row; the first row is the header

    def row_height(self, row):
        """Inches."""
        n_lines = max(len(lines) for lines in row)
        return n_lines * _LINE_SPACING * _TABLE_SIZE / 72 + 2 * _ROW_PADDING


class PdfFlow:
    """Letter pages on which the items of a report flow from top to bottom.

    A heading stands on the page of the item after it, a caption on that of the end of the
    table or of the picture above it. The foot of a page has the name of the report and the
    number of the page. The headings with a level are also the outline of the file.

    Parameters
    ----------
    path : str
        The file to write.
    name : str
        The name of the report at the foot of each page.
    title : str
        The title of the report, which programs show for the file.
    """

    @in_report_style
    def __init__(self, path, name, title):
        from matplotlib.backends.backend_pdf import PdfPages

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._path = path
        self._name = wrap_text(name, _TEXT_WIDTH - 1, _MONOSPACE_SIZE).split("\n")[0]
        self._pages = PdfPages(path, metadata={"Title": title})
        self._n_finished = 0
        # Headings wait for the item after them, and titles of what is left out for the
        # next item that is not left out.
        self._headings = []
        self._left_out = []
        # (level, title, page, inches from the lower edge of the page)
        self._outline = []
        self._new_page()

    # ----------------------------------------------------------------------------------
    # The items
    # ----------------------------------------------------------------------------------

    @in_report_style
    def heading(self, text, size, level=None):
        """Add a heading of ``size`` points, an entry of the outline if it has a ``level``
        (1, 2, ...).

        Parameters
        ----------
        text : str
        size : float
        level : int, optional
        """
        self._name_what_is_left_out()
        self._headings.append((_wrapped(text, size, weight="bold"), text, level))

    def leave_out(self, title):
        """Name what the PDF does not hold. Titles that follow each other share a line.

        Parameters
        ----------
        title : str
        """
        self._left_out.append(title)

    @in_report_style
    def text(self, text, size, color=_TEXT_COLOR, **style):
        """Add a paragraph. One that is longer than a page goes on on the next.

        Parameters
        ----------
        text : str
        size : float
            In points.
        color : str, optional
        **style
            Other properties of a text of matplotlib.
        """
        self._name_what_is_left_out()
        self._add_lines(_wrapped(text, size, color=color, **style))

    @in_report_style
    def monospace(self, text):
        """Add lines of a program. A line that is wider than the page is broken.

        Parameters
        ----------
        text : str
        """
        self._name_what_is_left_out()
        most = int(_TEXT_WIDTH * 72 / (_MONOSPACE_LETTER * _MONOSPACE_SIZE))
        lines = []
        for line in text.splitlines():
            broken = textwrap.wrap(line, most, subsequent_indent="    ")
            lines += broken if len(line) > most else [line]
        style = {"family": "monospace", "color": _TEXT_COLOR}
        self._add_lines(_Lines(lines or [""], _MONOSPACE_SIZE, style))

    @in_report_style
    def table(self, columns, groups=False, caption=None):
        """Add a table. Its header stands on each page that the table reaches.

        Parameters
        ----------
        columns : list of tuple
            Of each column its name (str), the texts of its cells (list of str), whether it
            has numbers and whether it belongs to the index (bool). Columns that have no
            room beside the others follow in another table, with those of the index again.
        groups : bool, optional
            Whether the first column names groups of rows, empty in all rows of a group but
            the first one.
        caption : str, optional
        """
        self._name_what_is_left_out()
        *first, last = _tables_of_a_page_width(columns)
        for table in first:
            self._add_table(table, groups)
        self._add_table(last, groups, caption)

    @in_report_style
    def image(self, png, dpi, caption=None):
        """Add the bytes of a PNG picture at its size, or smaller: a little to have room on
        this page, or as much as it needs to be on one page with its caption.

        Parameters
        ----------
        png : bytes
        dpi : float
            The pixels of the picture for each inch of its size.
        caption : str, optional
        """
        import matplotlib.image

        self._name_what_is_left_out()
        picture = matplotlib.image.imread(io.BytesIO(png), format="png")
        n_rows, n_columns = picture.shape[:2]
        under = self._caption(caption)
        above = sum(lines.height for lines, _, _ in self._headings)
        below = _GAP + under.height if under else 0
        # The size of a pixel in inches, on a page of its own and on this page.
        on_a_page, on_this_page = (
            min(1 / dpi, _TEXT_WIDTH / n_columns, (room - above - below) / n_rows)
            for room in (_TEXT_HEIGHT, self._top - _MARGIN)
        )
        fits = on_this_page >= _SMALLEST_PICTURE * on_a_page
        scale = on_this_page if fits else on_a_page
        height = n_rows * scale
        self._place(height + below)
        axes = self._figure.add_axes(
            [
                _MARGIN / _PAGE_WIDTH,
                (self._top - height) / _PAGE_HEIGHT,
                n_columns * scale / _PAGE_WIDTH,
                height / _PAGE_HEIGHT,
            ]
        )
        axes.imshow(picture, interpolation="none")  # each pixel as it is
        axes.set_axis_off()
        self._top -= height + _GAP
        self._empty = False
        if under:
            self._draw(under)

    @in_report_style
    def close(self):
        """Write the last page and the outline."""
        self._name_what_is_left_out()
        self._place(0.0)
        if not self._empty:
            self._finish_page()
        self._pages.close()
        _add_outline(self._path, self._outline)

    # ----------------------------------------------------------------------------------
    # The pages
    # ----------------------------------------------------------------------------------

    def _new_page(self):
        from matplotlib.figure import Figure

        self._figure = Figure(figsize=(_PAGE_WIDTH, _PAGE_HEIGHT))
        self._top = _PAGE_HEIGHT - _MARGIN
        self._empty = True

    def _finish_page(self):
        self._n_finished += 1
        foot = {"size": _MONOSPACE_SIZE, "color": _QUIET_COLOR}
        self._write(self._name, _MARGIN, _MARGIN / 2, **foot)
        right = _PAGE_WIDTH - _MARGIN
        self._write(f"page {self._n_finished}", right, _MARGIN / 2, ha="right", **foot)
        self._pages.savefig(self._figure, dpi=FIGURE_DPI)

    def _has_room(self, height):
        # Lengths that are a sum can be too long by a rounding error.
        return self._empty or self._top - height > _MARGIN - 1e-6

    def _place(self, height):
        """Start a new page if ``height`` inches and the headings that wait have no room on
        this one, and draw the headings."""
        headings, self._headings = self._headings, []
        if not self._has_room(height + sum(lines.height for lines, _, _ in headings)):
            self._finish_page()
            self._new_page()
        for lines, title, level in headings:
            if level is not None:
                self._outline.append((level, title, self._n_finished, self._top))
            self._draw(lines)

    def _name_what_is_left_out(self):
        titles, self._left_out = self._left_out, []
        if titles:
            text = f"Only in the report as html: {'; '.join(titles)}."
            self._add_lines(self._caption(text))

    # ----------------------------------------------------------------------------------
    # Lines and tables
    # ----------------------------------------------------------------------------------

    @staticmethod
    def _caption(text):
        return _wrapped(text, _CAPTION_SIZE, color=_QUIET_COLOR) if text else None

    def _write(self, text, x, y, **style):
        """One line of text, the foot of its letters ``y`` inches from the lower edge."""
        self._figure.text(
            x / _PAGE_WIDTH, y / _PAGE_HEIGHT, text, parse_math=False, **style
        )

    def _write_lines(self, lines, x, top, size, **style):
        for i, line in enumerate(lines):
            y = top - (i + _ABOVE_BASELINE) * _LINE_SPACING * size / 72
            self._write(line, x, y, size=size, **style)

    def _add_lines(self, lines):
        """Lines that fit on a page stay together."""
        is_short = lines.height < _TEXT_HEIGHT
        self._place(lines.height if is_short else lines.line_height)
        self._draw(lines)

    def _draw(self, block):
        for line in block.lines:
            if not self._has_room(block.line_height):
                self._finish_page()
                self._new_page()
            self._write_lines([line], _MARGIN, self._top, block.size, **block.style)
            self._top -= block.line_height
            self._empty = False
        self._top -= _GAP

    def _add_table(self, table, groups, caption=None):
        under = self._caption(caption)
        end = _GAP + (under.height if under else 0)
        header, *rows = table.rows
        heights = [table.row_height(row) for row in table.rows]
        height = sum(heights) + end
        self._place(height if height < _UNSPLIT * _TEXT_HEIGHT else sum(heights[:4]))
        self._draw_rule(table, _RULE_COLOR)
        self._draw_row(table, header, weight="bold")
        self._draw_rule(table, _RULE_COLOR)
        name = [""]
        for i, (row, height) in enumerate(zip(rows, heights[1:], strict=True), 1):
            name = row[0] if row[0] != [""] else name
            # The last two rows and the caption stay together.
            is_near_the_end = i >= len(rows) - 1
            if not self._has_room(
                sum(heights[i:]) + end if is_near_the_end else height
            ):
                self._draw_rule(table, _RULE_COLOR)
                self._finish_page()
                self._new_page()
                self._draw_rule(table, _RULE_COLOR)
                self._draw_row(table, header, weight="bold")
                self._draw_rule(table, _RULE_COLOR)
                row = [name, *row[1:]] if groups else row
            elif i > 1:
                starts_a_group = groups and row[0] != [""]
                self._draw_rule(
                    table, _RULE_COLOR if starts_a_group else _LIGHT_RULE_COLOR
                )
            self._draw_row(table, row)
        self._draw_rule(table, _RULE_COLOR)
        self._top -= _GAP
        if under:
            self._draw(under)

    def _draw_row(self, table, row, weight="normal"):
        left = _MARGIN
        for lines, width, numeric in zip(row, table.widths, table.numeric, strict=True):
            self._write_lines(
                lines,
                left + (width if numeric else 0),
                self._top - _ROW_PADDING,
                _TABLE_SIZE,
                ha="right" if numeric else "left",
                weight=weight,
                color=_TEXT_COLOR,
            )
            left += width + _COLUMN_GAP
        self._top -= table.row_height(row)
        self._empty = False

    def _draw_rule(self, table, color):
        from matplotlib.lines import Line2D

        width = sum(table.widths) + _COLUMN_GAP * (len(table.widths) - 1)
        x = np.array([_MARGIN, _MARGIN + width]) / _PAGE_WIDTH
        y = [self._top / _PAGE_HEIGHT] * 2
        self._figure.add_artist(Line2D(x, y, color=color, linewidth=0.6))


def _wrapped(text, size, **style):
    """Text as lines of the width of the page."""
    lines = wrap_text(text, _TEXT_WIDTH, size, style.get("weight", "normal"))
    return _Lines(lines.split("\n"), size, style)


def _tables_of_a_page_width(columns):
    """Tables with ``columns`` (:meth:`PdfFlow.table`) that are not wider than the page: the
    texts that are too long are wrapped, and columns without room are in further tables."""
    full, least = [], []
    for name, texts, is_numeric, _ in columns:
        parts = [(name, "bold"), *((text, "normal") for text in dict.fromkeys(texts))]
        full.append(
            max(
                text_width(line, _TABLE_SIZE, weight)
                for text, weight in parts
                for line in text.split("\n")
            )
        )
        words = max(longest_word_width(text, _TABLE_SIZE, w) for text, w in parts)
        is_long = not is_numeric and max(map(len, texts), default=0) > _LONG_TEXT
        least.append(min(full[-1], _WORD_WIDTH if is_long else min(words, _WORD_WIDTH)))
    # wrap_text keeps a small part of the width free.
    full, least = 1.05 * np.array(full), 1.05 * np.array(least)

    def room_beside(n_columns):
        return _TEXT_WIDTH - _COLUMN_GAP * (n_columns - 1)

    index = [i for i, column in enumerate(columns) if column[3]]
    blocks = []
    for i in range(len(columns)):
        if i in index:
            continue
        joined = [*(blocks[-1] if blocks else index), i]
        if blocks and least[joined].sum() <= room_beside(len(joined)):
            blocks[-1] = joined
        else:
            blocks.append([*index, i])
    return [
        _wrapped_table(
            [columns[i] for i in block],
            _widths(least[block], full[block], room_beside(len(block))),
        )
        for block in blocks or [index]
    ]


def _widths(least, full, room):
    """Widths of columns that fill at most ``room``: the widest ones get less than their
    ``full`` width, but not less than their ``least`` one if there is room for these."""
    if full.sum() <= room:
        return full
    if least.sum() >= room:
        return least * room / least.sum()
    low, high = 0.0, full.max()
    for _ in range(30):
        limit = (low + high) / 2
        fits = np.maximum(least, np.minimum(full, limit)).sum() <= room
        low, high = (limit, high) if fits else (low, limit)
    return np.maximum(least, np.minimum(full, low))


def _wrapped_table(columns, widths):
    """The :class:`_Table` of columns with these widths."""
    cells = [
        [
            wrap_text(text, width, _TABLE_SIZE, "normal" if i else "bold").split("\n")
            for i, text in enumerate([name, *texts])
        ]
        for (name, texts, _, _), width in zip(columns, widths, strict=True)
    ]
    header, *rows = (list(row) for row in zip(*cells, strict=True))
    n_lines = max(len(lines) for lines in header)
    header = [[""] * (n_lines - len(lines)) + lines for lines in header]
    # A row that is higher than a page goes on in the next row.
    most = int(0.8 * _TEXT_HEIGHT * 72 / (_LINE_SPACING * _TABLE_SIZE))
    rows = [
        [lines[start : start + most] or [""] for lines in row]
        for row in rows
        for start in range(0, max(len(lines) for lines in row), most)
    ]
    return _Table(list(widths), [column[2] for column in columns], [header, *rows])


# --------------------------------------------------------------------------------------
# The outline
# --------------------------------------------------------------------------------------


def _add_outline(path, entries):
    """Add an outline to a PDF file of matplotlib.

    The file stays as it is. New objects follow at its end, and another version of its
    catalogue, which names the outline, as the format allows for a changed file
    (ISO 32000-1, 7.5.6, incremental updates).

    Parameters
    ----------
    path : str
    entries : list of tuple
        Level, title, number of the page from 0 and place on it (inches from its lower
        edge) of each heading, in their order.
    """
    if not entries:
        return
    with open(path, "r+b") as file:
        content = file.read()
        trailer = content[content.rindex(b"trailer") :]
        size, root, last_table = (
            int(re.search(pattern, trailer)[1])
            for pattern in (rb"/Size (\d+)", rb"/Root (\d+) 0 R", rb"startxref\s+(\d+)")
        )
        information = re.search(rb"/Info \d+ 0 R", trailer)[0]
        start = content.index(b"\n%d 0 obj" % root)
        catalogue = content[
            content.index(b"<<", start) : content.index(b"endobj", start)
        ]
        kids = content[content.rindex(b"/Kids [") :]
        pages = re.findall(rb"(\d+) 0 R", kids[: kids.index(b"]")])

        # The outline itself gets the number ``size``, its entries the numbers after it.
        parents = [
            next((j for j in range(i - 1, -1, -1) if entries[j][0] < entry[0]), -1)
            for i, entry in enumerate(entries)
        ]
        children = {
            i: [j for j, parent in enumerate(parents) if parent == i]
            for i in range(-1, len(entries))
        }

        def link(name, i):
            return b"/%s %d 0 R " % (name, size + 1 + i)

        def below(i):
            """The links to the entries below entry ``i``, which are all shown."""
            if not children[i]:
                return b""
            n_shown, new = 0, children[i]
            while new:
                n_shown += len(new)
                new = [k for j in new for k in children[j]]
            first, last = children[i][0], children[i][-1]
            return link(b"First", first) + link(b"Last", last) + b"/Count %d " % n_shown

        objects = {
            root: catalogue[: catalogue.rindex(b">>")]
            + link(b"Outlines", -1)
            + b"/PageMode /UseOutlines >>",
            size: b"<< /Type /Outlines " + below(-1) + b">>",
        }
        for i, (_, title, page, height) in enumerate(entries):
            siblings = children[parents[i]]
            place = siblings.index(i)
            objects[size + 1 + i] = b"".join(
                [
                    b"<< /Title <feff%s> " % title.encode("utf-16-be").hex().encode(),
                    link(b"Parent", parents[i]),
                    link(b"Prev", siblings[place - 1]) if place else b"",
                    link(b"Next", siblings[place + 1])
                    if siblings[place + 1 :]
                    else b"",
                    below(i),
                    b"/Dest [%s 0 R /XYZ 0 %.1f null] >>" % (pages[page], 72 * height),
                ]
            )

        places = {}
        for number, text in objects.items():
            places[number] = file.tell()
            file.write(b"%d 0 obj\n%s\nendobj\n" % (number, text))
        table = file.tell()
        file.write(b"xref\n")
        for first, numbers in (
            (root, [root]),
            (size, range(size, size + 1 + len(entries))),
        ):
            file.write(b"%d %d\n" % (first, len(numbers)))
            for number in numbers:
                file.write(b"%010d 00000 n \n" % places[number])
        file.write(
            b"trailer\n<< /Size %d /Root %d 0 R %s /Prev %d >>\nstartxref\n%d\n%%%%EOF\n"
            % (size + 1 + len(entries), root, information, last_table, table)
        )
