"""Reports of the distributed applications.

A distributed application called with ``report="html"``, ``"pdf"`` or
``"notebook"`` makes a compact report of its run once its output is written.
A report has the results of the application, assembled from text, tables and
figures with :class:`Report`; the run's parameters and the kernels that ran
(:func:`add_parameters_section`, :func:`add_kernels_section`); a processing
section common to all distributed applications
(:func:`add_processing_section`: the time of the run in a sentence, the task
stream, the task times and, for a monitored run, the CPU, memory and I/O of
the cluster, of every worker slot and of the tasks, and in folds the
performance measures and the timing of the application's steps and of its node
tasks); and at its end the time the report itself took
(:func:`add_report_time`). What only few readers need, such as raw records, is
in folds (:meth:`Report.fold`); a report as ``"pdf"`` names them only.

The report of an output store ``cube.img.zarr`` is ``cube.img_report.html`` (or
``.pdf``) next to it (:func:`report_path`). Every figure of the report is a PNG file in
``cube.img_report_files/figures``, for memos and web pages, and also a PDF file if the
caller asks for it (:meth:`Report.figure`). ``cube.img_report_files``
(:func:`report_files_directory`) also holds the trace of the kernels of a run
(:func:`report_kernels`), and what a report makes with other distributed applications. A
``"notebook"`` report is displayed in the calling Jupyter notebook and writes no file.
"""

from __future__ import annotations

import base64
import collections
import contextlib
import html
import io
import os
import re
import shutil
import time
import urllib.parse
import uuid

from astroviper.distributed_applications.reports.figure_style import (
    FIGURE_DPI,
    FIGURE_WIDTH,
    count_text,
    in_report_style,
    keep_together,
    number_text,
    power_text,
)
from astroviper.distributed_applications.reports.pdf_flow import PdfFlow

__all__ = [
    "FIGURE_FORMATS",
    "REPORT_FORMATS",
    "Report",
    "add_dataset_tables",
    "add_full_paths",
    "add_kernels_section",
    "add_parameters_section",
    "add_processing_section",
    "add_report_time",
    "add_schema_check",
    "add_tree",
    "captured",
    "file_name",
    "guarded",
    "make_report",
    "parameter_text",
    "report_files_directory",
    "report_kernels",
    "report_name",
    "report_path",
    "without_directories",
]

REPORT_FORMATS = ("html", "pdf", "notebook")
# The files of a figure. A PDF file costs as much time as the PNG file, so a report writes
# it only on request.
FIGURE_FORMATS = ("png", "pdf")

# A notebook has rules of its own, which are stronger than these without "!important":
# all cells of a table aligned on the right, lines of a preformatted text broken and, in a
# dark theme, white text.
#
# A long word is broken where the line ends, but not the short words of a table. A table
# that is wider than the page scrolls in its box, with a shadow at the side on which it
# goes on: the box has a shadow at each side, and covers of white that move with the
# table, so the cells are transparent. On a narrow screen the first column of a table in
# groups is a heading over the rows of its group.
_CSS = """
.astroviper-report {font-family: -apple-system, "Segoe UI", Helvetica, Arial,
  sans-serif; font-size: 14px; line-height: 1.4; color: #1f2328;
  background: #ffffff; max-width: 900px; margin: 0 auto; padding: 16px;}
.astroviper-report h1 {font-size: 22px; margin: 0 0 4px 0;}
.astroviper-report h2 {font-size: 18px; margin: 24px 0 8px 0;
  border-bottom: 1px solid #d0d7de; padding-bottom: 4px;}
.astroviper-report h3 {font-size: 15px; margin: 16px 0 6px 0;}
.astroviper-report p {margin: 4px 0 8px 0;}
.astroviper-report h1, .astroviper-report h2, .astroviper-report h3,
.astroviper-report p, .astroviper-report summary, .astroviper-report figcaption,
.astroviper-report .words {overflow-wrap: anywhere;}
.astroviper-report .note {color: #57606a; font-style: italic;}
.astroviper-report .problem {border-left: 4px solid #9a6700; background: #fff8c5;
  padding: 4px 8px;}
.astroviper-report .caption, .astroviper-report .subtitle, .astroviper-report nav,
.astroviper-report figcaption {color: #57606a; font-size: 12px;}
.astroviper-report a {color: #0550ae !important;}
.astroviper-report details {margin: 4px 0 8px 0;}
.astroviper-report details > summary {cursor: pointer; font-size: 13px;}
.astroviper-report details[open] {border-left: 2px solid #d0d7de; padding-left: 8px;}
.astroviper-report pre {font-size: 12px; background: #f6f8fa; padding: 8px;
  overflow-x: auto; font-family: monospace !important; white-space: pre !important;}
.astroviper-report .box {overflow-x: auto; margin: 4px 0 8px 0; background:
  linear-gradient(to right, #ffffff 50%, transparent) 0 0 / 48px 100% local,
  linear-gradient(to left, #ffffff 50%, transparent) 100% 0 / 48px 100% local,
  linear-gradient(to right, #8c959f, transparent) 0 0 / 14px 100%,
  linear-gradient(to left, #8c959f, transparent) 100% 0 / 14px 100%, #ffffff;
  background-repeat: no-repeat;}
.astroviper-report table {border-collapse: collapse; font-size: 12px; margin: 0;}
.astroviper-report table, .astroviper-report pre {color: #1f2328 !important;}
.astroviper-report tr, .astroviper-report td {background: transparent !important;}
.astroviper-report th {background: rgba(208, 215, 222, 0.25) !important;}
.astroviper-report th, .astroviper-report td {border: 1px solid #d0d7de;
  padding: 2px 8px; text-align: left !important; vertical-align: top;}
.astroviper-report .number {text-align: right !important;}
.astroviper-report td.number {white-space: nowrap;}
.astroviper-report .words {min-width: 14em;}
.astroviper-report figure {margin: 8px 0 16px 0;}
.astroviper-report img {max-width: 100%; height: auto;}
.astroviper-report .tree {font-size: 12px; margin: 4px 0 8px 0;}
@media (max-width: 600px) {
.astroviper-report {padding: 10px;}
.astroviper-report .long {min-width: 7em;}
.astroviper-report .words {min-width: 9em;}
.astroviper-report .groups .words {min-width: 0;}
.astroviper-report .groups, .astroviper-report .groups tbody {display: block;}
.astroviper-report .groups thead {display: none;}
.astroviper-report .groups tr {display: flex; flex-wrap: wrap;}
.astroviper-report .groups tr > * {box-sizing: border-box; width: 34%;}
.astroviper-report .groups tr > :first-child {width: 100%;}
.astroviper-report .groups tr > :first-child:empty {display: none;}
.astroviper-report .groups tr > :last-child {width: 66%;}
}
"""

# The width of an inch of a figure on the screen: a figure as wide as a page of a memo is
# as wide as the report.
_PIXELS_PER_INCH = 900 / FIGURE_WIDTH


def report_name(store):
    """The path of ``store`` without ``.zarr`` at its end.

    The rest of the name stays, so that the reports of the processing set
    ``field.ps.zarr`` and of the images ``field.img.zarr`` and ``field.img.fits``
    never replace each other.

    Parameters
    ----------
    store : str or os.PathLike
        The output store of the distributed application (an image store or a
        processing set).

    Returns
    -------
    str
        The normalized path without ``.zarr``.
    """
    return os.path.normpath(str(store)).removesuffix(".zarr")


def report_path(store, report):
    """The path of the report of an output store.

    Parameters
    ----------
    store : str
        The output store of the distributed application (an image store or a
        processing set).
    report : str
        ``"html"``, ``"pdf"`` or ``"notebook"``.

    Returns
    -------
    str or None
        ``<name>_report.html`` or ``<name>_report.pdf`` next to ``store``,
        where ``<name>`` is ``store`` without ``.zarr`` (``cube.img.zarr``
        gives ``cube.img_report.html``); ``None`` for ``"notebook"``.
    """
    if report not in REPORT_FORMATS:
        raise ValueError(f"report must be one of {REPORT_FORMATS}; got {report!r}.")
    if report == "notebook":
        return None
    return f"{report_name(store)}_report.{report}"


def report_files_directory(store):
    """The directory of the products the report of ``store`` makes,
    ``<name>_report_files`` next to ``store`` (see :func:`report_path`); on the
    file system of ``store``, so that remote workers can write into it."""
    return f"{report_name(store)}_report_files"


def file_name(path):
    """The name of a file or a directory, as the texts of a report give it. Only a fold of
    the parameters tells where the files are: who gets a report does not need the
    directories of the one who made it.

    Parameters
    ----------
    path : str or os.PathLike
    """
    return os.path.basename(os.path.normpath(str(path)))


def make_report(report_function, *args, **kwargs):
    """Make the report of a run, logging a failure instead of raising.

    A distributed application calls this once its output is written, so that a
    report that cannot be made never costs the run its results.

    Parameters
    ----------
    report_function : callable
        The function that makes the report, such as the ``make_report`` of an
        application's module
        (:func:`~astroviper.distributed_applications.imaging.image_cube_single_field.make_report`)
        or a report function.
    *args, **kwargs
        Passed to ``report_function``.

    Returns
    -------
    str or None
        What ``report_function`` returns (the path of the report written),
        ``None`` when it failed.
    """
    import traceback

    import toolviper.utils.logger as logger

    start = time.time()
    try:
        path = report_function(*args, **kwargs)
    except Exception:
        logger.error(
            f"The report could not be made ({report_function.__name__}); the "
            "results of the run are not affected.\n" + traceback.format_exc()
        )
        return None
    if path is not None:
        logger.info(f"Report written to {path} in {time.time() - start:.1f} s")
    return path


# The directory of the kernel trace that a run with a report and a kernels
# selection without a trace writes into its report files directory.
_REPORT_TRACE_DIRECTORY = "kernels_trace"


def report_kernels(kernels, store):
    """The ``kernels`` value a run with a report passes to its tasks.

    The report says which implementation ran each kernel call (a ``gpu`` call
    routed to the CPU, a call a fast implementation declined) from the kernel
    trace (see :mod:`astroviper._kernels`). A selection without a trace is
    traced into ``<name>_report_files/kernels_trace`` next to ``store``
    (:func:`report_files_directory`); the trace never changes a call's result.
    ``None`` (the reference kernels, called directly) and a value with a
    trace are returned as they are; the caller's dict is not modified.

    Parameters
    ----------
    kernels : str, dict or None
        The run's ``kernels``, already checked.
    store : str
        The output store of the run.

    Returns
    -------
    str, dict or None
    """
    if kernels is None:
        return None
    if isinstance(kernels, str):
        kernels = {"selection": kernels}
    if kernels.get("trace") is not None:
        return kernels
    return {
        **kernels,
        "trace": os.path.join(report_files_directory(store), _REPORT_TRACE_DIRECTORY),
    }


def _close_figure(figure):
    """Release ``figure``, also from pyplot when it was made there."""
    import matplotlib.pyplot as plt

    plt.close(figure)


# The files of the figures that a report wrote: a report made again replaces them.
_FIGURE_NAME = re.compile(r"[a-z0-9]+(_[a-z0-9]+)*")
_FIGURE_FILE = re.compile(r"\d{2,}_[a-z0-9_]+\.(png|pdf)")


class Report:
    """A compact report of headings, text, tables and figures.

    Items are rendered as they are added: a figure is drawn into the report
    and closed at once, so a report never holds more than one figure. The
    report is finished by :meth:`close` (or by leaving its ``with`` block):
    ``"html"`` writes one self contained file (figures embedded as PNG),
    ``"pdf"`` a PDF of letter pages in which text, tables and figures flow
    as in the HTML, and ``"notebook"`` displays the HTML in the calling
    Jupyter notebook. Links to the sections stand under the title.

    Parameters
    ----------
    title : str
        Title of the report.
    report : str
        ``"html"``, ``"pdf"`` or ``"notebook"``.
    path : str, optional
        File written by ``"html"`` and ``"pdf"`` (required for them, ignored
        for ``"notebook"``).
    subtitle : str, optional
        Line shown under the title.
    figure_formats : sequence of str, optional
        The files that ``"html"`` and ``"pdf"`` write of each figure (:meth:`figure`), of
        :data:`FIGURE_FORMATS`: ``"png"``, the picture that the report shows, and
        ``"pdf"``, with the text and the lines as vectors. Default ``("png",)``.

    Attributes
    ----------
    figures_directory : str or None
        Directory of the files of the figures (:meth:`figure`): ``figures`` in the
        directory ``<path without its extension>_files``, which is that of
        :func:`report_files_directory`. ``None`` for ``"notebook"``.
    """

    def __init__(
        self, title, report, path=None, subtitle=None, figure_formats=("png",)
    ):
        if report not in REPORT_FORMATS:
            raise ValueError(f"report must be one of {REPORT_FORMATS}; got {report!r}.")
        if isinstance(figure_formats, str) or set(figure_formats) - set(FIGURE_FORMATS):
            raise ValueError(
                f"figure_formats must hold some of {FIGURE_FORMATS}; got "
                f"{figure_formats!r}."
            )
        if report != "notebook" and path is None:
            raise ValueError(f'A "{report}" report needs a path.')
        self.report = report
        self.path = path
        self.figure_formats = [
            name for name in FIGURE_FORMATS if name in figure_formats
        ]
        self.figures_directory = (
            None
            if report == "notebook"
            else os.path.join(f"{os.path.splitext(path)[0]}_files", "figures")
        )
        self._n_figures = 0
        # Files that an interrupted report left.
        self._remove_new_figures()
        # Epoch seconds at which the report was started (add_report_time).
        self.started = time.time()
        self._html = []
        self._pdf = (
            PdfFlow(self._new_path, file_name(path), title) if report == "pdf" else None
        )
        self._closed = False
        # The sections, {place: title}. A notebook can hold several reports.
        self._sections = {}
        self._place = "section" if path is not None else f"report-{uuid.uuid4().hex}"
        self.heading(title, level=1)
        if subtitle:
            self._paragraph(subtitle, "subtitle", size=8, color="#57606a")
        # The place of the links to the sections.
        self._n_first = len(self._html)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False

    def heading(self, title, level=2):
        """Add a heading; ``level`` 1 is the title, 2 a section, 3 a subsection."""
        place = ""
        if level == 2:
            name = f"{self._place}-{len(self._sections) + 1}"
            self._sections[name] = title
            place = f' id="{name}"'
        self._html.append(f"<h{level}{place}>{html.escape(title)}</h{level}>")
        if self._pdf is not None:
            # The sections and subsections are the outline of the file.
            in_outline = level - 1 if level > 1 else None
            self._pdf.heading(title, {1: 16, 2: 13, 3: 11}[level], in_outline)

    def section(self, title):
        """Start a section."""
        self.heading(title, level=2)

    def subsection(self, title):
        """Start a subsection."""
        self.heading(title, level=3)

    def _paragraph(self, text, kind=None, **style):
        """A paragraph of a class of the style sheet, ``style`` for :meth:`PdfFlow.text`."""
        of_class = f' class="{kind}"' if kind else ""
        self._html.append(f"<p{of_class}>{html.escape(text)}</p>")
        if self._pdf is not None:
            self._pdf.text(text, **style)

    def text(self, text):
        """Add a paragraph."""
        self._paragraph(text, size=9)

    def note(self, text):
        """Add a note, e.g. on content the run did not record."""
        self._paragraph(text, "note", size=9, style="italic", color="#57606a")

    def problem(self, text):
        """Add a paragraph that stands out: what a reader must know before he uses the
        results.

        Parameters
        ----------
        text : str
        """
        self._paragraph(text, "problem", size=9, weight="bold")

    def preformatted(self, text):
        """Add a block of monospace text (e.g. a timing summary)."""
        self._html.append(f"<pre>{html.escape(text)}</pre>")
        if self._pdf is not None:
            self._pdf.monospace(text)

    @contextlib.contextmanager
    def fold(self, title, in_pdf=False):
        """Put what is added in a ``with`` block into a fold, which opens in the HTML by a
        click on its title: numbers and names that few readers need.

        Parameters
        ----------
        title : str
        in_pdf : bool, optional
            Whether a PDF holds the content, under the title. By default it only names
            what it leaves out.
        """
        pdf = self._pdf
        self._html.append(f"<details><summary>{html.escape(title)}</summary>")
        if pdf is not None and in_pdf:
            pdf.heading(title, size=9)
        elif pdf is not None:
            pdf.leave_out(title)
            self._pdf = None
        try:
            yield
        finally:
            self._pdf = pdf
            self._html.append("</details>")

    def html_fragment(self, fragment, text):
        """Add an HTML fragment (e.g. a collapsible tree), safe HTML made by the
        caller; a PDF gets ``text`` instead, as monospace lines."""
        self._html.append(fragment)
        if self._pdf is not None:
            self._pdf.monospace(text)

    def table(self, frame, caption=None, float_format=None, groups=False):
        """Add a :class:`pandas.DataFrame` as a table, its index as the first column.

        Parameters
        ----------
        frame : pandas.DataFrame
        caption : str, optional
            The text under the table.
        float_format : str, optional
            The format of the numbers that are not whole, as ``"{:.6g}"``. ``None``
            (default): 4 digits, and a power of ten only below 0.0001 and from a million
            on.
        groups : bool, optional
            Whether the first column names groups of rows, empty in all rows of a group
            but the first one. On a narrow screen this name stands over its rows.
        """
        number = float_format.format if float_format else _short_number
        columns = _table_columns(frame, number)
        self._html.append(_html_table(columns, groups))
        if caption:
            self._html.append(f'<p class="caption">{html.escape(caption)}</p>')
        if self._pdf is not None:
            self._pdf.table(columns, groups, caption)

    def figure(self, figure, name, caption=None):
        """Add a figure: it is drawn now and then closed.

        An ``"html"`` and a ``"pdf"`` report also write it as files, for memos and web
        pages: ``<number>_<name>.<format>`` in :attr:`figures_directory`, for each of the
        ``figure_formats`` of the report. The HTML has a link to the first of them. The
        files of a report take the place of those of an earlier report when the report is
        closed.

        Parameters
        ----------
        figure : matplotlib.figure.Figure
            It keeps its size, so its texts must lie inside of it
            (:func:`~astroviper.distributed_applications.reports.figure_style.finish_figure`).
        name : str
            Short name for the files: lower case letters, digits and underscores.
        caption : str, optional
            Text under the figure, for what the figure does not say itself.

        Raises
        ------
        ValueError
            For another ``name``.
        """
        if not _FIGURE_NAME.fullmatch(name):
            raise ValueError(
                "The name of a figure has lower case letters, digits and underscores; "
                f"got {name!r}."
            )
        number = self._n_figures + 1
        stem = f"{number:02d}_{name}"
        width = figure.get_size_inches()[0]
        described = caption or figure.get_suptitle() or name.replace("_", " ")
        try:
            png = _saved_figure(figure, "png")
            # The other file has all parts at the places that they have in the picture.
            figure.set_layout_engine("none")
            for extension in self.figure_formats if self.figures_directory else ():
                os.makedirs(self._new_figures, exist_ok=True)
                path = os.path.join(self._new_figures, f"{stem}.{extension}")
                with open(path, "wb") as file:
                    file.write(
                        png if extension == "png" else _saved_figure(figure, extension)
                    )
        finally:
            _close_figure(figure)
        self._n_figures = number
        picture = (
            '<img alt="{}" style="width: {:.0f}px" src="data:image/png;base64,{}">'
        )
        picture = picture.format(
            html.escape(described, quote=True),
            width * _PIXELS_PER_INCH,
            base64.b64encode(png).decode("ascii"),
        )
        if self.figures_directory is not None and self.figure_formats:
            name = f"{stem}.{self.figure_formats[0]}"
            link = urllib.parse.quote(f"{self._place_of_the_figures}/{name}")
            picture = f'<a href="{link}" title="Open {name}">{picture}</a>'
        under = f"<figcaption>{html.escape(caption)}</figcaption>" if caption else ""
        self._html.append(f"<figure>{picture}{under}</figure>")
        if self._pdf is not None:
            self._pdf.image(png, FIGURE_DPI, caption)

    @property
    def _place_of_the_figures(self):
        """The directory of the files of the figures as seen from that of the report."""
        directory = os.path.dirname(os.path.abspath(self.path))
        return os.path.relpath(self.figures_directory, directory).replace(os.sep, "/")

    @property
    def _new_path(self):
        """The file until the report is closed: a report that fails leaves the earlier
        one as it is."""
        return f"{self.path}.new"

    @property
    def _new_figures(self):
        """The directory of the files of the figures until the report is closed."""
        return f"{self.figures_directory}.new"

    def _replace_figures(self):
        """Put the files of the figures in the place of those of an earlier report."""
        if self.figures_directory is None:
            return
        if os.path.isdir(self.figures_directory):
            for name in os.listdir(self.figures_directory):
                if _FIGURE_FILE.fullmatch(name):
                    os.remove(os.path.join(self.figures_directory, name))
        if self._n_figures and self.figure_formats:
            os.makedirs(self.figures_directory, exist_ok=True)
            for name in os.listdir(self._new_figures):
                os.replace(
                    os.path.join(self._new_figures, name),
                    os.path.join(self.figures_directory, name),
                )
        self._remove_new_figures()

    def _remove_new_figures(self):
        if self.figures_directory is None:
            return
        shutil.rmtree(self._new_figures, ignore_errors=True)
        for directory in (
            self.figures_directory,
            os.path.dirname(self.figures_directory),
        ):
            with contextlib.suppress(OSError):  # it holds something, or does not exist
                os.rmdir(directory)

    def _caption(self, caption):
        self._paragraph(caption, "caption", size=8, color="#57606a")

    def html(self):
        """The report as an HTML fragment (a ``<div>`` with its own style)."""
        links = " \N{MIDDLE DOT} ".join(
            f'<a href="#{place}">{html.escape(title)}</a>'
            for place, title in self._sections.items()
        )
        contents = [f"<nav>{links}</nav>"] if len(self._sections) > 1 else []
        parts = [*self._html[: self._n_first], *contents, *self._html[self._n_first :]]
        return (
            f"<style>{_CSS}</style>"
            '<div class="astroviper-report">' + "\n".join(parts) + "</div>"
        )

    def close(self):
        """Finish the report: write the file or display it.

        Returns
        -------
        str or None
            The path of the file written; ``None`` for ``"notebook"``.
        """
        if self._closed:
            return self.path if self.report != "notebook" else None
        if self._n_figures and self.figures_directory and self.figure_formats:
            described = {
                "png": f"as PNG ({FIGURE_DPI} dots per inch)",
                "pdf": "as PDF (text and lines as vectors)",
            }
            formats = " and ".join(described[name] for name in self.figure_formats)
            self.note(
                "The figures of this report are also files, for memos and web pages, "
                f"next to the report in {self._place_of_the_figures}: {formats}."
            )
        self._closed = True
        if self.report == "notebook":
            from IPython.display import HTML, display

            display(HTML(self.html()))
            return None
        try:
            if self.report == "pdf":
                self._pdf.close()
            else:
                self._write_html()
            self._replace_figures()
            os.replace(self._new_path, self.path)
        finally:
            self._remove_new_files()
        return self.path

    def _write_html(self):
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        with open(self._new_path, "w", encoding="utf-8") as file:
            file.write(
                '<!doctype html>\n<html><head><meta charset="utf-8">'
                f"<title>{html.escape(_first_heading(self._html))}</title>"
                '<meta name="viewport" content="width=device-width, '
                'initial-scale=1"></head><body style="margin: 0; '
                f'background: #ffffff;">{self.html()}</body></html>\n'
            )

    def abort(self):
        """Discard an unfinished report. The files of an earlier one stay."""
        if self._closed:
            return
        self._closed = True
        if self._pdf is not None:
            self._pdf.close()
        self._remove_new_files()

    def _remove_new_files(self):
        self._remove_new_figures()
        if self.report != "notebook" and os.path.exists(self._new_path):
            os.remove(self._new_path)


@in_report_style
def _saved_figure(figure, extension):
    """The bytes of a figure as ``"png"`` or ``"pdf"``."""
    from matplotlib import rc_context

    buffer = io.BytesIO()
    # Fonts that other programs can edit, and no date: the same figure gives the same file.
    options = {"metadata": {"CreationDate": None}} if extension == "pdf" else {}
    with rc_context({"pdf.fonttype": 42}):
        figure.savefig(buffer, format=extension, dpi=FIGURE_DPI, **options)
    return buffer.getvalue()


def _short_number(value):
    """A number of a table with four digits."""
    return power_text(value, plain=(1e-4, 1e6), digits=4)


def _table_columns(frame, number):
    """The columns of a :class:`pandas.DataFrame`, those of the index first: name, the
    texts of the cells, whether it has numbers and whether it belongs to the index.
    ``number`` gives the text of a float."""
    import numpy as np
    import pandas as pd

    def text(value, is_index):
        if isinstance(value, (float, np.floating)):
            return "" if np.isnan(value) else number(value)
        is_count = isinstance(value, (int, np.integer)) and not is_index
        if is_count and abs(value) >= 10_000:
            return f"{value:,}"
        return "" if value is None or value is pd.NA else str(value)

    index = frame.index.to_frame(index=False)
    index.columns = ["" if name is None else name for name in frame.index.names]
    return [
        (
            str(name),
            [text(value, part is index) for value in values],
            pd.api.types.is_numeric_dtype(values),
            part is index,
        )
        for part in (index, frame)
        for name, values in part.items()
    ]


def _html_table(columns, groups=False):
    """The columns of :func:`_table_columns` as an HTML table in its box, numbers to the
    right. The long words of a column with long texts can be broken, but the column keeps
    some width, as one with a long name does on a narrow screen."""
    kinds = [
        "number" if numeric else "words" if max(map(len, texts), default=0) > 24 else ""
        for _, texts, numeric, _ in columns
    ]

    def cell(tag, text, kind):
        kind = f' class="{kind}"' if kind else ""
        return f"<{tag}{kind}>{html.escape(keep_together(text))}</{tag}>"

    head = "".join(
        cell("th", name, f"{kind} long".strip() if len(name) > 36 else kind)
        for (name, *_), kind in zip(columns, kinds, strict=True)
    )
    rows = (
        "".join(
            cell("th" if column[3] else "td", text, kind)
            for text, column, kind in zip(texts, columns, kinds, strict=True)
        )
        for texts in zip(*(texts for _, texts, _, _ in columns), strict=True)
    )
    body = "\n".join(f"<tr>{row}</tr>" for row in rows)
    kind = ' class="groups"' if groups else ""
    return (
        f'<div class="box"><table{kind}><thead><tr>{head}</tr></thead>\n'
        f"<tbody>{body}</tbody></table></div>"
    )


def _first_heading(fragments):
    """The text of the first heading of the HTML fragments (the title)."""
    for fragment in fragments:
        match = re.match(r"<h\d>(.*)</h\d>", fragment)
        if match:
            return html.unescape(match.group(1))
    return "AstroVIPER report"


def captured(function, *args, **kwargs):
    """Call ``function`` and collect the messages it logs at INFO and above.

    The plot functions log their notes and summaries to the toolviper logger;
    the report shows the figure, or the logged reason as a note when there is
    none. When the logger's effective level is above INFO, the logger is set to
    INFO for the call and each of its handlers to at least that effective level,
    so that they still drop the records below it; the levels are restored
    afterwards. An exception of ``function`` propagates.

    Parameters
    ----------
    function : callable
        The function to call.
    *args, **kwargs
        Passed to ``function``.

    Returns
    -------
    result : object
        What ``function(*args, **kwargs)`` returns.
    text : str
        The messages logged to the toolviper logger at INFO and above during
        the call, one per line, stripped (``""`` without any).
    """
    import logging

    import toolviper.utils.logger as logger

    messages = []

    class _Collect(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    # The logger the toolviper functions log to (a worker plugin's on a Dask
    # worker).
    target = logger.get_logger()
    handler = _Collect(logging.INFO)
    # A run whose logger is set above INFO still gives its notes to the
    # report: the logger lets INFO through for the call, and its own handlers
    # keep the level they had.
    level = target.level
    effective = target.getEffectiveLevel()
    handlers = [(existing, existing.level) for existing in target.handlers]
    if effective > logging.INFO:
        for existing, existing_level in handlers:
            existing.setLevel(max(existing_level, effective))
        target.setLevel(logging.INFO)
    target.addHandler(handler)
    try:
        result = function(*args, **kwargs)
    finally:
        target.removeHandler(handler)
        target.setLevel(level)
        for existing, existing_level in handlers:
            existing.setLevel(existing_level)
    return result, "\n".join(messages).strip()


# The rows of the performance-measures table: (label, key of
# resource_plots.performance_measures, unit).
_PERFORMANCE_MEASURE_ROWS = (
    ("parallelism p", "n_worker_slots", "worker slots"),
    ("map tasks", "n_map_tasks", ""),
    ("reduce tasks", "n_reduce_tasks", ""),
    ("work W of the map and reduce tasks", "work", "s"),
    ("work of the map tasks", "work_map", "s"),
    ("work of the reduce tasks", "work_reduce", "s"),
    ("ideal time W / p", "ideal_time", "s"),
    ("map-reduce window t3 - t1", "map_reduce_window", "s"),
    ("end-to-end window t3 - t0", "end_to_end_window", "s"),
    ("map window t2 - t1", "task_window", "s"),
    ("after the map window t3 - t2", "post_map", "s"),
    ("speedup S_mr = W / (t3 - t1)", "speedup_map_reduce", ""),
    ("speedup S_e2e = W / (t3 - t0)", "speedup_end_to_end", ""),
    ("efficiency E_mr = S_mr / p", "parallel_efficiency_map_reduce", ""),
    ("efficiency E_e2e = S_e2e / p", "parallel_efficiency_end_to_end", ""),
    ("busy fraction of the map window", "map_busy_fraction", ""),
    ("time from t1 to 95 % busy", "time_to_95_percent_busy", "s"),
    ("time from t1 to the end of 95 % of the map tasks", "p95_task_end", "s"),
)


def _performance_measures_table(measures):
    """The finite rows of :data:`_PERFORMANCE_MEASURE_ROWS` in ``measures``."""
    import numpy as np
    import pandas as pd

    rows = [
        (label, float(measures[key]), unit)
        for label, key, unit in _PERFORMANCE_MEASURE_ROWS
        if measures.get(key) is not None and np.isfinite(measures[key])
    ]
    table = pd.DataFrame(
        {
            "value": [value for _, value, _ in rows],
            "unit": [unit for *_, unit in rows],
        },
        index=[label for label, *_ in rows],
    )
    table.index.name = "performance measure"
    return table


def _compute_resources_table(compute_resources):
    """The recorded compute resources, one row per key of
    :data:`~astroviper.utils.data_partitioning.COMPUTE_RESOURCES_KEYS` but
    ``hosts`` (``n_hosts`` stands for it), without the values not known."""
    import pandas as pd

    from astroviper.utils.data_partitioning import COMPUTE_RESOURCES_KEYS

    keys = [
        key
        for key in COMPUTE_RESOURCES_KEYS
        if key != "hosts" and compute_resources.get(key) is not None
    ]
    table = pd.DataFrame(
        {"value": [compute_resources[key] for key in keys]}, index=keys, dtype=object
    )
    table.index.name = "compute resources"
    return table


_RESOURCE_VIEW_TITLES = {
    "cluster": "Cluster CPU, memory and I/O",
    "core": "CPU, memory and I/O per worker slot",
    "task": "CPU, memory and I/O per task",
}
# The short names of the figures of the three views.
_RESOURCE_FIGURES = {
    "cluster": "all_tasks",
    "core": "worker_slots",
    "task": "single_tasks",
}


# Longest text of a parameter value in the parameters tables.
_PARAMETER_TEXT_LIMIT = 300
# A dict with more keys than this, and at least so many keys for each value, is written the
# other way round.
_KEYS_OF_A_VALUE = 8


def _value_text(value):
    """A short text of a parameter value: numbers to 10 digits, arrays and
    long sequences summarised, data sets by their sizes."""
    import numpy as np

    if value is None or isinstance(value, (bool, np.bool_)):
        return str(value)
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.10g}"
    if isinstance(value, dict):
        return (
            "{"
            + ", ".join(f"{key}: {_value_text(item)}" for key, item in value.items())
            + "}"
        )
    if hasattr(value, "sizes") and hasattr(value, "dims"):  # an xarray object
        sizes = ", ".join(f"{dim}: {size}" for dim, size in dict(value.sizes).items())
        return f"{type(value).__name__} ({sizes})"
    if hasattr(value, "unit"):  # an astropy Quantity, which has no list
        return str(value)
    if isinstance(value, np.ndarray):
        if value.size <= 8:
            return _value_text(value.tolist())
        text = f"array {value.shape} {value.dtype}"
        if np.issubdtype(value.dtype, np.number) and np.isfinite(value).any():
            text += f", {np.nanmin(value):.10g} to {np.nanmax(value):.10g}"
        return text
    if isinstance(value, (list, tuple)):
        items = [_value_text(item) for item in value[:12]]
        if len(value) > 12:
            items = [*items[:3], "...", _value_text(value[-1])]
            return f"{len(value)} items [" + ", ".join(items) + "]"
        text = ", ".join(items)
        return f"[{text}]" if isinstance(value, list) else f"({text})"
    return repr(value)


def parameter_text(value):
    """The text of a parameter value in the parameters tables of a report.

    Parameters
    ----------
    value : object
        The parameter value.

    Returns
    -------
    str
        :func:`_value_text` of ``value``; a text longer than
        :data:`_PARAMETER_TEXT_LIMIT` (300) characters is cut to its first 297
        characters and ``"..."``.
    """
    text = _value_text(value)
    if len(text) > _PARAMETER_TEXT_LIMIT:
        text = text[: _PARAMETER_TEXT_LIMIT - 3] + "..."
    return text


def _is_default(value, default):
    """Whether a parameter value equals its default (never for arrays)."""
    import inspect

    import numpy as np

    if default is inspect.Parameter.empty:
        return False
    if value is default:
        return True
    try:
        equal = value == default
    except Exception:
        return False
    return bool(equal) if isinstance(equal, (bool, np.bool_)) else False


def _by_value(dictionary):
    """A dict with many keys and few values, such as the beam model of each antenna, the
    other way round: ``{value: "key, key, ..."}``. Any other dict as it is."""
    values = [
        None if isinstance(value, (dict, list, tuple)) else _value_text(value)
        for value in dictionary.values()
    ]
    few = max(1, len(values) // _KEYS_OF_A_VALUE)
    if len(values) <= _KEYS_OF_A_VALUE or None in values or len(set(values)) > few:
        return dictionary
    keys = {}
    for key, value in sorted(
        zip(dictionary, values, strict=True), key=lambda item: item[1]
    ):
        keys.setdefault(value, []).append(str(key))
    return {value: ", ".join(names) for value, names in keys.items()}


def without_directories(value, found):
    """A parameter value with the :func:`file_name` in the place of each full path: a report
    that somebody shares has these only where :func:`add_full_paths` writes them.

    Parameters
    ----------
    value : object
    found : list of str
        The full paths are added to it.
    """
    if isinstance(value, (str, os.PathLike)) and os.path.isabs(value):
        found.append(str(value))
        return file_name(value)
    if isinstance(value, dict):
        return {key: without_directories(item, found) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(without_directories(item, found) for item in value)
    return value


def add_full_paths(document, paths):
    """Add a fold with the full paths of the files that a report names, if there are any.

    Parameters
    ----------
    document : Report
    paths : iterable of str
        As :func:`without_directories` finds them.
    """
    import pandas as pd

    paths = sorted(set(paths))
    if not paths:
        return
    names = pd.Index(map(file_name, paths), name="name")
    with document.fold("The full paths of the files"):
        document.table(pd.DataFrame({"path": paths}, index=names))


def _parameters_table(parameters, name):
    """A table of parameters. A dict has a row for each of its keys."""
    import pandas as pd

    rows = []
    for parameter, value in parameters.items():
        if not (isinstance(value, dict) and value):
            rows.append((parameter, "", parameter_text(value)))
            continue
        entries = _by_value(value)
        rows += [
            (
                "" if number else parameter,
                str(key),
                parameter_text(item) if entries is value else item,
            )
            for number, (key, item) in enumerate(entries.items())
        ]
    frame = pd.DataFrame(rows, columns=[name, "key", "value"])
    has_keys = any(frame["key"])
    return frame.set_index([name, "key"] if has_keys else name)[["value"]]


def add_parameters_section(document, parameters, defaults=None, derived=None):
    """Add the parameters of the run: a subsection with the parameters the
    call set, the values derived from them and those left at their defaults.

    A dict has a row for each of its keys. One with many keys and few values, such as the
    beam model of each antenna, has a row for each value with its keys.

    Parameters
    ----------
    document : Report
        The report.
    parameters : dict or None
        ``{name: value}`` of the call (the distributed application's
        arguments). ``None`` adds a note that the report was not given them.
    defaults : dict, optional
        ``{name: default}`` of the distributed application's signature: a
        parameter equal to its default is listed with the defaults.
    derived : dict, optional
        ``{label: value}`` worked out from the parameters (e.g. the cell in
        arcseconds), listed in a table of its own. A text is shown as it is.
    """
    import inspect

    import pandas as pd

    document.subsection("Parameters")
    if parameters is None:
        document.note("The parameters of the run were not given to the report.")
        return
    given, at_default, paths = {}, {}, []
    for name, value in parameters.items():
        default = (defaults or {}).get(name, inspect.Parameter.empty)
        (at_default if _is_default(value, default) else given)[name] = value
    given = without_directories(given, paths)
    if given:
        with document.fold("The parameters that the call set", in_pdf=True):
            document.table(_parameters_table(given, "parameter"), groups=True)
    if derived:
        texts = [
            value if isinstance(value, str) else parameter_text(value)
            for value in derived.values()
        ]
        with document.fold("Values that follow from the parameters", in_pdf=True):
            document.table(
                pd.DataFrame({"value": texts}, index=pd.Index(list(derived), name=""))
            )
    if at_default:
        with document.fold("The parameters left at their defaults"):
            document.table(
                _parameters_table(at_default, "parameter (default)"), groups=True
            )
    add_full_paths(document, paths)


def _kernel_trace_summary(directory, start=None, end=None):
    """The calls of the kernel trace in ``directory`` that started between
    ``start`` and ``end`` (epoch seconds), counted per kernel, entry,
    implementation, path, reason and CPU path; ``None`` without any."""
    import glob
    import json

    import pandas as pd

    groups = {}
    for name in sorted(glob.glob(os.path.join(directory, "kernels-*.jsonl"))):
        with open(name, encoding="utf-8") as file:
            for line in file:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                t_start = record.get("t_start")
                if start is not None and (t_start is None or t_start < start):
                    continue
                if end is not None and t_start is not None and t_start > end:
                    continue
                key = tuple(
                    str(record.get(field) or "")
                    for field in (
                        "kernel",
                        "entry",
                        "impl",
                        "path",
                        "reason",
                        "cpu_path",
                    )
                )
                calls, errors, wall = groups.get(key, (0, 0, 0.0))
                groups[key] = (
                    calls + 1,
                    errors + (record.get("error") is not None),
                    wall + float(record.get("wall_s") or 0.0),
                )
    if not groups:
        return None
    index = pd.MultiIndex.from_tuples(
        list(groups),
        names=["kernel", "entry", "implementation", "path", "reason", "CPU path"],
    )
    return pd.DataFrame(
        list(groups.values()), index=index, columns=["calls", "errors", "wall (s)"]
    ).sort_index()


def add_kernels_section(document, kernels, return_dict, selection=None):
    """Add the kernels of the run: the implementation the ``kernels`` value
    selects for every kernel and, from the kernel trace, the calls that ran
    and the path each took.

    The trace is the directory ``kernels["trace"]`` (a run with a report
    traces a selection into its report files directory, see
    :func:`report_kernels`); its calls between the start and the end of the
    application (``application_start_unixtime`` and
    ``application_end_unixtime`` of its timing) are counted per kernel,
    entry, implementation and path (``gpu``; ``routed``, run on the CPU,
    with its ``reason`` and ``cpu_path``; ``declined``, run by the reference;
    an engine letter of a fast implementation; or the implementation's name).
    Without trace lines a note says that what ran is not known beyond the
    selection.

    Parameters
    ----------
    document : Report
        The report.
    kernels : str, dict or None
        The ``kernels`` value the run's tasks were given.
    return_dict : dict
        The application's return dict (its ``timing_distributed_application``).
    selection : dict, optional
        ``{kernel: implementation}``, the selection of ``kernels`` as
        :func:`astroviper._kernels.parse_kernels` gives it (the distributed
        application parses it; this module imports nothing of
        ``astroviper._kernels``). ``None``: not shown.
    """
    document.subsection("Kernels")
    if kernels is None:
        document.text("The reference implementation of every kernel ran.")
        return
    text = "The run selected the implementations of its kernels."
    if selection:
        counts = collections.Counter(selection.values())
        named = ", ".join(f"{name} for {n}" for name, n in counts.most_common())
        text = f"The implementations that the run selected for its kernels: {named}."
    document.text(text)
    with document.fold("The implementation of each kernel, and the calls that ran"):
        _add_kernels(document, kernels, return_dict, selection)


def _add_kernels(document, kernels, return_dict, selection):
    """The tables of :func:`add_kernels_section`."""
    import pandas as pd

    options = kernels if isinstance(kernels, dict) else {}
    trace = options.get("trace")
    if selection:
        floors = options.get("gpu_min_size") or {}
        limit = options.get("gpu_memory_limit")
        notes = []
        for kernel, name in selection.items():
            note = []
            if name == "gpu":
                if kernel in floors:
                    note.append(f"gpu_min_size {floors[kernel]}")
                if limit is not None:
                    note.append(f"gpu_memory_limit {limit}")
            notes.append(", ".join(note))
        document.table(
            pd.DataFrame(
                {"selected": list(selection.values()), "options": notes},
                index=pd.Index(list(selection), name="kernel"),
            ),
            caption="The implementation that the parameter kernels selects for each "
            "kernel (ref: the reference).",
        )
    timing = return_dict.get("timing_distributed_application") or {}
    summary = (
        None
        if trace is None
        else _kernel_trace_summary(
            trace,
            timing.get("application_start_unixtime"),
            timing.get("application_end_unixtime"),
        )
    )
    if summary is None:
        document.note(
            "What ran is not known beyond the selection: the kernel trace "
            + (
                "was not set (kernels['trace'])."
                if trace is None
                else f"({file_name(trace)}) holds no call of this run."
            )
            + " A gpu call may run on the CPU (routed) and a fast one with the "
            "reference (declined)."
        )
        return
    document.table(
        summary.reset_index(level=["reason", "CPU path"]),
        caption="The kernel calls of the run, from the kernel trace "
        f"({file_name(trace)}): path is the path the implementation reported for "
        "the call (gpu on the device; routed, on the CPU for the reason given, "
        "with the CPU path; declined, by the reference; an engine of a fast "
        "implementation; otherwise the implementation's name); wall is the "
        "summed wall time of the calls.",
    )


def guarded(document, title, function, *args, **kwargs):
    """``function(document, ...)``; a failure is noted in the report, which keeps its
    other sections.

    Parameters
    ----------
    document : Report
    title : str
        What the function makes, the first words of the note.
    function : callable
    *args, **kwargs
        For the function, after the document.

    Returns
    -------
    object
        What the function returned, None after a failure.
    """
    try:
        return function(document, *args, **kwargs)
    except Exception as error:
        document.note(f"{title} could not be made: {error!r}")
        return None


def add_report_time(document, return_dict):
    """Add the time the report took, which the run's timing does not hold.

    Parameters
    ----------
    document : Report
        The report, finished but for this subsection.
    return_dict : dict
        The application's return dict (``T_total`` of its
        ``timing_distributed_application``).
    """
    elapsed = time.time() - document.started
    total = (return_dict.get("timing_distributed_application") or {}).get("T_total")
    document.subsection("This report")
    document.text(
        f"Making this report took {elapsed:.1f} s (its figures and the images it "
        "makes), after the application"
        + (f"'s TOTAL of {total:.1f} s." if total is not None else ".")
    )


# Longest text of a leaf of a tree (add_tree).
_TREE_VALUE_LIMIT = 500


def _tree_leaves(dictionary):
    """A copy of a nested dict whose keys and leaves are escaped HTML text
    (a string as it is, other values as :func:`_value_text` writes them), cut
    to :data:`_TREE_VALUE_LIMIT` characters. A list of dicts is a dict of them."""
    leaves = {}
    for key, value in _by_value(dictionary).items():
        if (
            isinstance(value, (list, tuple))
            and value
            and all(isinstance(item, dict) for item in value)
        ):
            value = dict(enumerate(value))
        if isinstance(value, dict):
            leaves[html.escape(str(key))] = _tree_leaves(value)
            continue
        text = value if isinstance(value, str) else _value_text(value)
        if len(text) > _TREE_VALUE_LIMIT:
            text = text[: _TREE_VALUE_LIMIT - 3] + "..."
        leaves[html.escape(str(key))] = html.escape(text)
    return leaves


def _tree_lines(leaves, indent=0):
    """The indented ``key: value`` lines of :func:`_tree_leaves`' result."""
    lines = []
    for key, value in leaves.items():
        if isinstance(value, dict):
            lines.append("  " * indent + f"{key}:")
            lines += _tree_lines(value, indent + 1)
        else:
            lines.append("  " * indent + f"{key}: {value}")
    return lines


def add_tree(document, dictionary, caption=None):
    """Add a nested dict, such as the attributes of a dataset, as XRADIO's
    tutorials display it: :meth:`toolviper.utils.display.DataDict.html`, one
    collapsible level per nested dict (indented text in a PDF, and without
    IPython).

    Parameters
    ----------
    document : Report
        The report.
    dictionary : dict
        The dict; its values are written as text. A dict with many keys and few values
        is written the other way round, ``value: key, key, ...``.
    caption : str, optional
        A caption under it.
    """
    leaves = _tree_leaves(dictionary)
    text = "\n".join(_tree_lines(leaves))
    try:
        from toolviper.utils.display import DataDict

        fragment = DataDict.html(leaves).data
    except ImportError:  # DataDict.html makes an IPython HTML object
        fragment = f"<pre>{text}</pre>"
    document.html_fragment(f'<div class="tree">{fragment}</div>', html.unescape(text))
    if caption:
        document._caption(caption)


def _units_text(attrs):
    """The ``units`` attribute as text ("" without one)."""
    units = attrs.get("units", "")
    if isinstance(units, (list, tuple)):
        units = ", ".join(str(unit) for unit in units)
    return str(units)


def _coordinate_range(coord):
    """The values of a coordinate in short: all of up to four, else the
    first and the last, and only these are read."""
    import numpy as np

    is_long = coord.size > 4
    if is_long:
        coord = coord.isel({dim: [0, -1] for dim in coord.dims})
    values = np.asarray(coord.values).ravel()
    if not is_long:
        return ", ".join(
            f"{value:.10g}" if isinstance(value, float) else str(value)
            for value in values.tolist()
        )
    first, last = values[0].item(), values[-1].item()
    if isinstance(first, float):
        return f"{first:.10g} to {last:.10g}"
    return f"{first} to {last}"


def add_dataset_tables(document, dataset, name):
    """Add the dimensions, the coordinates and the data variables of an
    :class:`xarray.Dataset` (lazily opened: nothing but the ends of the coordinates is
    read) as tables in a fold, as its repr lists them: the coordinates with their
    values in short, units and other attributes, the data variables with
    their dtype, shape, chunks and units.

    Parameters
    ----------
    document : Report
        The report.
    dataset : xarray.Dataset
        The dataset.
    name : str
        What the dataset is, for the title of the fold and the captions.
    """
    with document.fold(f"The dimensions, coordinates and variables of {name}"):
        _add_dataset_tables(document, dataset, name)


def _add_dataset_tables(document, dataset, name):
    import pandas as pd

    document.table(
        pd.DataFrame(
            {"size": [int(size) for size in dataset.sizes.values()]},
            index=pd.Index([str(dim) for dim in dataset.sizes], name="dimension"),
        ),
        caption=f"The dimensions of {name}.",
    )
    rows = {}
    for coord_name, coord in dataset.coords.items():
        other = {key: value for key, value in coord.attrs.items() if key != "units"}
        rows[str(coord_name)] = {
            "dimensions": ", ".join(str(dim) for dim in coord.dims),
            "size": int(coord.size),
            "values": _coordinate_range(coord),
            "units": _units_text(coord.attrs),
            "attributes": parameter_text(other) if other else "",
        }
    if rows:
        document.table(
            pd.DataFrame.from_dict(rows, orient="index").rename_axis("coordinate"),
            caption=f"The coordinates of {name}: their values (all of up to four, "
            "else the first and the last), units and other attributes.",
        )
    rows = {}
    for variable_name, variable in dataset.data_vars.items():
        chunks = variable.chunks
        rows[str(variable_name)] = {
            "dimensions": ", ".join(str(dim) for dim in variable.dims),
            "dtype": str(variable.dtype),
            "shape": str(tuple(int(n) for n in variable.shape)),
            "chunks": str(tuple(int(chunk[0]) for chunk in chunks))
            if chunks
            else str(variable.encoding.get("chunks", "")),
            "units": _units_text(variable.attrs),
        }
    if rows:
        document.table(
            pd.DataFrame.from_dict(rows, orient="index").rename_axis("data variable"),
            caption=f"The data variables of {name}: dtype, shape, the chunk shape "
            "(the first chunk along every dimension) and units.",
        )


def add_schema_check(
    document, issues, what, meaning="It is complete, and XRADIO can read it."
):
    """Add the result of an XRADIO schema check: a sentence if there is nothing to tell, else
    a fold with what differs from the schema.

    Parameters
    ----------
    document : Report
    issues : xradio.schema.SchemaIssues
    what : str
        What was checked, with a capital letter.
    meaning : str, optional
        What the differences mean for a reader, a sentence.
    """
    if not len(issues):
        document.text(f"{what} conforms to its XRADIO schema.")
        return
    with document.fold("The check against the schema of XRADIO"):
        document.text(
            f"{what} differs from its XRADIO schema at "
            f"{count_text(len(issues), 'places')}. {meaning}"
        )
        document.preformatted(
            "\n".join(repr(issue)[:300] for issue in list(issues)[:50])
            + ("\n..." if len(issues) > 50 else "")
        )


# Rows of a node task timing frame shown in full; a longer frame shows its
# first and last rows.
MAX_TIMING_ROWS = 20

# The times of fewer tasks have no distribution that is worth a figure.
MIN_TASKS_OF_A_DISTRIBUTION = 10
# The figures of the processing of fewer tasks stand in a fold: the sentences above them say
# the same.
MIN_TASKS_WITH_FIGURES = 4


def _timing_frame_table(frame):
    """The scalar columns of a node task timing frame (not the resource
    monitor's series), its first and last rows when it is long, one column
    per task."""
    import pandas as pd

    columns = [
        column
        for column in frame.columns
        if not frame[column].map(lambda value: isinstance(value, (list, tuple))).any()
    ]
    table = frame[columns]
    if len(table) > MAX_TIMING_ROWS:
        half = MAX_TIMING_ROWS // 2
        table = pd.concat([table.head(half), table.tail(half)])
    table = table.T
    table.index.name = "column"
    return table


def _graphs_table(graphs, timing, task_column):
    """The graphs of a run (``return_dict["timing_graphs"]``, see
    :func:`~astroviper.distributed_applications.imaging.continuum_timing.graph_timing_record`),
    one row for each, of many the first and the last ones."""
    import numpy as np
    import pandas as pd

    starts = [graph.get("compute_start_unixtime") for graph in graphs]
    origin = timing.get("application_start_unixtime")
    if origin is None:
        origin = min((start for start in starts if start is not None), default=np.nan)
    rows = []
    for graph, start in zip(graphs, starts, strict=True):
        tasks = graph.get("timing_node_tasks")
        if tasks is None:
            tasks = graph.get("timing_finalization")
        times = [] if tasks is None else tasks.get(task_column, [])
        update = graph.get("timing_model_update")
        rows.append(
            {
                "start": np.nan if start is None else start - origin,
                "wall time": graph.get("T_compute", np.nan),
                "node tasks": len(times),
                "median task": np.median(times) if len(times) else np.nan,
                "longest task": np.max(times) if len(times) else np.nan,
                "model update": np.nan
                if update is None
                else update["T_model_update_node_task"].sum(),
            }
        )
    index = pd.Index([graph["stage"] for graph in graphs], name="graph")
    table = pd.DataFrame(rows, index=index)
    if len(table) > MAX_TIMING_ROWS:
        half = MAX_TIMING_ROWS // 2
        table = pd.concat([table.head(half), table.tail(half)])
    return table


def add_processing_section(
    document,
    return_dict,
    timing_phases,
    task_columns=None,
    task_name="node task",
    node_task_timing_phases=None,
):
    """Add the processing section common to all distributed applications.

    First a few sentences on the time and the machines of the run and the figures: Task
    stream (:func:`~astroviper.distributed_applications.reports.resource_plots.plot_task_stream`);
    Task times, for a run with :data:`MIN_TASKS_OF_A_DISTRIBUTION` tasks or more the
    distribution of the task time
    (:func:`~astroviper.distributed_applications.reports.resource_plots.plot_task_time_distribution`),
    and the median time of the phases
    (:func:`~astroviper.distributed_applications.reports.resource_plots.plot_task_phase_times`); and
    Resources, for a run with ``monitor_resources_seconds``, the CPU, memory
    and I/O of the cluster, of every worker slot and of the tasks
    (:func:`~astroviper.distributed_applications.reports.resource_plots.plot_cluster_resource_usage`,
    :func:`~astroviper.distributed_applications.reports.resource_plots.plot_core_resource_usage`,
    :func:`~astroviper.distributed_applications.reports.resource_plots.plot_task_resource_usage`).
    A run with fewer than :data:`MIN_TASKS_WITH_FIGURES` tasks has the figures in a fold.
    Then the numbers in folds: the performance measures
    (:func:`~astroviper.distributed_applications.reports.resource_plots.performance_measures`), the
    compute resources that the run recorded, and the timing of the application's own steps
    (:func:`~astroviper.utils.timing.format_timing_summary`), of its graphs and of its node
    tasks (:func:`~astroviper.utils.timing.node_task_timing_table`). A
    note says what the run did not record. The number of figures does not
    grow with the run: at most 12.

    Parameters
    ----------
    document : Report
        The report.
    return_dict : dict
        The application's return dict (``"timing_distributed_application"``,
        ``"timing_node_tasks"`` and, when recorded, ``"timing_reduce_nodes"``
        and ``"compute_resources"``; for a run of several graphs
        ``"timing_graphs"``, a row of a table for each).
    timing_phases : list of tuple
        The phase layout of ``"timing_distributed_application"``, the
        application's ``DISTRIBUTED_APPLICATION_TIMING_PHASES``: the timing
        summary and the driver strip of the task stream follow it.
    task_columns : dict, optional
        The node task columns of the task stream (``task_columns`` of
        :func:`~astroviper.distributed_applications.reports.resource_plots.plot_task_stream`); ``None``
        for the imager's.
    task_name : str, optional
        What a node task does, for the captions (e.g. ``"frequency chunk"``).
    node_task_timing_phases : list of tuple, optional
        The phase layout of the node task's timings (as for
        :func:`~astroviper.utils.timing.format_timing_summary`, e.g.
        ``IMAGING_TIMING_PHASES``): the node task table and the phase times
        are grouped by it. ``None`` (default): one row per ``T_*`` column and
        the load, non-I/O and write segments of the task stream as phases.
    """
    from astroviper.distributed_applications.reports.resource_plots import (
        IMAGING_TASK_STREAM_COLUMNS,
        performance_measures,
    )
    from astroviper.utils.timing import (
        format_timing_summary,
        node_task_timing_table,
    )

    columns = {**IMAGING_TASK_STREAM_COLUMNS, **(task_columns or {})}
    frame = return_dict["timing_node_tasks"]
    timing = return_dict.get("timing_distributed_application") or {}
    compute_resources = return_dict.get("compute_resources")
    has_times = "start_unixtime" in frame and frame["start_unixtime"].notna().all()
    measures = None
    if len(frame) and has_times:
        measures = performance_measures(
            return_dict, timing_phases=timing_phases, task_columns=task_columns
        )
    document.section("Processing")
    document.text(
        _processing_text(
            timing,
            frame.get(columns["task"], ()),
            task_name,
            measures,
            compute_resources,
        )
    )

    fold = contextlib.nullcontext()
    if 0 < len(frame) < MIN_TASKS_WITH_FIGURES:
        fold = document.fold("The figures of the processing")
    with fold:
        _add_processing_figures(
            document, return_dict, timing_phases, task_columns, node_task_timing_phases
        )

    document.subsection("The numbers")
    if measures is None:
        document.note(
            "The run did not record when its node tasks started, so there are no "
            "performance measures."
        )
    else:
        with document.fold("Performance measures"):
            document.table(
                _performance_measures_table(measures),
                caption="Performance measures (the RADPS benchmarking memo): t0 is "
                "the start of the application, t1 the start of the first task, t2 "
                "the end of the last map task and t3 the end of the compute call; W "
                "is the summed time of the map and reduce tasks and p the number of "
                "worker slots.",
            )
    if compute_resources:
        with document.fold("The compute resources of the run"):
            document.table(
                _compute_resources_table(compute_resources),
                caption='Recorded by the run (return_dict["compute_resources"]): p is '
                "n_worker_slots, and the capacity lines of the resource figures are "
                "taken from it.",
            )
    if timing:
        with document.fold("The times of the steps of the application"):
            document.preformatted(
                format_timing_summary(
                    timing,
                    timing_phases,
                    total_key="T_total",
                    title="Distributed application steps (seconds)",
                    total_label="TOTAL (wall time)",
                )
            )
            document.note(
                "TOTAL is the application's own time: the report is made after it."
            )
    graphs = return_dict.get("timing_graphs")
    if graphs:
        with document.fold("The times of the graphs of the run"):
            document.table(
                _graphs_table(graphs, timing, columns["task"]),
                caption="The graphs, which ran one after the other: the start "
                "since that of the application, the wall time, and the times of the node "
                "tasks and of the model update, in seconds"
                + (
                    f" (the first and last {MAX_TIMING_ROWS // 2} of {len(graphs)})"
                    if len(graphs) > MAX_TIMING_ROWS
                    else ""
                )
                + ".",
            )
    if not len(frame):
        return
    with document.fold("The times of the steps of the node tasks"):
        document.table(
            node_task_timing_table(
                frame,
                node_task_timing_phases,
                total_key=None if node_task_timing_phases is None else columns["task"],
            ),
            caption=f"Seconds, over the {len(frame)} tasks, one "
            f"per {task_name}: the mean, median, maximum and total over the tasks"
            + (
                "; grouped by phase, (unaccounted) is the time of a phase outside "
                "its steps and (outside the phases) the task time outside every phase"
                if node_task_timing_phases
                else ""
            )
            + ".",
        )
    with document.fold(
        "The times of every task"
        + (", and the name of its machine" if "hostname" in frame else "")
    ):
        document.table(
            _timing_frame_table(frame),
            caption='The node task timing frame (return_dict["timing_node_tasks"]), '
            "one column per task"
            + (
                f" (the first and last {MAX_TIMING_ROWS // 2} of {len(frame)})"
                if len(frame) > MAX_TIMING_ROWS
                else ""
            )
            + ": every column but the series of the resource monitor.",
            float_format="{:.6g}",
        )


def _add_processing_figures(
    document, return_dict, timing_phases, task_columns, node_task_timing_phases
):
    """The figures of :func:`add_processing_section`, which has the same parameters."""
    from astroviper.distributed_applications.reports.resource_plots import (
        phase_name,
        plot_task_phase_times,
        plot_task_stream,
        plot_task_time_distribution,
    )
    from astroviper.utils.timing import (
        node_task_phase_columns,
        node_task_phase_totals,
    )

    frame = return_dict["timing_node_tasks"]
    document.subsection("Task stream")
    figure, printed = captured(
        plot_task_stream,
        return_dict,
        timing_phases=timing_phases,
        task_columns=task_columns,
    )
    if figure is None:
        document.note("Task stream: " + (printed or "not recorded."))
    else:
        document.figure(figure, "task_stream")
        if printed:  # nothing with logging.disable
            with document.fold("The numbers of the task stream"):
                document.preformatted(printed)

    document.subsection("Task times")
    figures = []
    if len(frame) >= MIN_TASKS_OF_A_DISTRIBUTION:
        figures.append(
            (
                "Task time distribution",
                "task_times",
                None,
                captured(
                    plot_task_time_distribution, return_dict, task_columns=task_columns
                ),
            )
        )
    phase_columns = caption = None
    if node_task_timing_phases is not None:
        # The phases no task spent time in are named, not drawn.
        totals = node_task_phase_totals(frame, node_task_timing_phases)
        phase_columns = node_task_phase_columns(frame, node_task_timing_phases)
        idle = [title for title in phase_columns if not (totals[title] > 0).any()]
        if len(idle) < len(phase_columns):  # else the plot draws them all
            phase_columns = {
                title: column
                for title, column in phase_columns.items()
                if title not in idle
            }
        if idle:
            names = ", ".join(map(phase_name, idle))
            caption = f"Steps in which no task spent time: {names}."
    phase_times = captured(
        plot_task_phase_times,
        return_dict,
        columns=phase_columns,
        statistic="median",
        layout="grouped",
        task_columns=task_columns,
    )
    figures.append(("Task phase times", "task_steps", caption, phase_times))
    for title, name, caption, (figure, printed) in figures:
        if figure is None:
            document.note(f"{title}: " + (printed or "not recorded."))
        else:
            document.figure(figure, name, caption=caption)

    document.subsection("Resources")
    _add_resource_figures(document, return_dict)


def _processing_text(timing, task_times, task_name, measures, compute_resources):
    """How long the run took, on which machines, and how much of this time its node tasks
    worked, in a few sentences."""
    import numpy as np

    total = timing.get("T_total")
    took = "" if total is None else f" took {number_text(total)} s"
    text = f"The run{took}"
    resources = compute_resources or {}
    if resources.get("n_worker_slots"):
        slots = count_text(resources["n_worker_slots"], "worker slots")
        hosts = count_text(resources.get("n_hosts") or 1, "hosts")
        text += f"{' on' if took else ' had'} {hosts} with {slots}."
    elif took:
        text += "; it recorded no compute resources."
    else:
        text += " recorded neither its time nor its compute resources."
    times = np.asarray(task_times, dtype=np.float64)
    if not times.size:
        return f"{text} It recorded no node tasks."
    worked = f"worked {number_text(np.nansum(times))} s"
    if times.size == 1:
        return f"{text} Its node task {worked}."
    text += (
        f" Its {times.size} node tasks, one per {task_name}, {worked} in all, the median "
        f"one {number_text(np.nanmedian(times))} s"
    )
    busy = np.nan if measures is None else measures.get("map_busy_fraction", np.nan)
    if np.isfinite(busy):
        text += (
            f"; they filled {number_text(100 * busy, 2)} % of the time of the worker "
            "slots from the start of the first one to the end of the last one"
        )
    return f"{text}."


def _add_resource_figures(document, return_dict):
    """The cluster, per-slot and per-task CPU, memory and I/O figures, or notes
    on what was not recorded."""
    from astroviper.distributed_applications.reports.resource_plots import (
        plot_cluster_resource_usage,
        plot_core_resource_usage,
        plot_task_resource_usage,
    )

    drawn, reasons = {}, {}
    for view, function in (
        ("cluster", plot_cluster_resource_usage),
        ("core", plot_core_resource_usage),
        ("task", plot_task_resource_usage),
    ):
        axes, printed = captured(function, return_dict)
        if axes is None or all(ax is None for ax in axes.values()):
            reasons[view] = printed
        else:
            drawn[view] = axes
    if not drawn:
        document.note(
            "CPU, memory and I/O were not recorded: run with "
            "monitor_resources_seconds (e.g. 0.5) to record them."
        )
        return
    for view, axes in drawn.items():
        for key in ("cpu", "memory", "io"):
            if axes.get(key) is not None:
                document.figure(axes[key].figure, f"{_RESOURCE_FIGURES[view]}_{key}")
    for view, reason in reasons.items():
        document.note(f"{_RESOURCE_VIEW_TITLES[view]}: {reason or 'not recorded.'}")
    if any(axes.get("io") is None for axes in drawn.values()):
        document.note(
            "I/O was not recorded: the I/O counters of the monitor exist on Linux only."
        )
