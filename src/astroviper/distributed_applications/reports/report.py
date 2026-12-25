"""Reports of the distributed applications.

A distributed application called with ``report="html"``, ``"pdf"`` or
``"notebook"`` makes a compact report of its run once its output is written.
Every report starts with the run's parameters and the kernels that ran
(:func:`add_parameters_section`, :func:`add_kernels_section`), has a
processing section common to all distributed applications
(:func:`add_processing_section`: the performance measures, the timing of the
application's steps and of its node tasks, the task stream, the task times
and, for a monitored run, the CPU, memory and I/O of the cluster, of every
worker slot and of the tasks) and a results section of the application's own,
assembled from text, tables and figures with :class:`Report`, and ends with
the time the report itself took (:func:`add_report_time`).

The report of an output store ``cube.img.zarr`` is ``cube_report.html`` (or
``.pdf``) next to it, and the products a report makes with other distributed
applications are kept in ``cube_report_files`` (:func:`report_path`,
:func:`report_files_directory`); a ``"notebook"`` report is displayed in the
calling Jupyter notebook and writes no file.
"""

from __future__ import annotations

import base64
import html
import io
import os
import time

__all__ = [
    "REPORT_FORMATS",
    "Report",
    "add_dataset_tables",
    "add_kernels_section",
    "add_parameters_section",
    "add_processing_section",
    "add_report_time",
    "add_schema_check",
    "add_tree",
    "captured",
    "make_report",
    "parameter_text",
    "report_files_directory",
    "report_kernels",
    "report_name",
    "report_path",
]

REPORT_FORMATS = ("html", "pdf", "notebook")

# Suffixes of the output stores, longest first, stripped to name the report.
_STORE_SUFFIXES = (".img.zarr", ".ps.zarr", ".img.fits", ".zarr", ".fits")

_CSS = """
.astroviper-report {font-family: -apple-system, "Segoe UI", Helvetica, Arial,
  sans-serif; font-size: 14px; line-height: 1.4; color: #1f2328;
  background: #ffffff; max-width: 1100px; margin: 0 auto; padding: 16px;}
.astroviper-report h1 {font-size: 22px; margin: 0 0 4px 0;}
.astroviper-report h2 {font-size: 18px; margin: 24px 0 8px 0;
  border-bottom: 1px solid #d0d7de; padding-bottom: 4px;}
.astroviper-report h3 {font-size: 15px; margin: 16px 0 6px 0;}
.astroviper-report p {margin: 4px 0 8px 0;}
.astroviper-report .note {color: #57606a; font-style: italic;}
.astroviper-report .caption {color: #57606a; font-size: 12px;}
.astroviper-report pre {font-size: 12px; background: #f6f8fa; padding: 8px;
  overflow-x: auto;}
.astroviper-report table {border-collapse: collapse; font-size: 12px;
  margin: 4px 0;}
.astroviper-report th, .astroviper-report td {border: 1px solid #d0d7de;
  padding: 2px 8px; text-align: right;}
.astroviper-report th {background: #f6f8fa;}
.astroviper-report figure {margin: 8px 0 16px 0;}
.astroviper-report img {max-width: 100%; height: auto;}
.astroviper-report figcaption {color: #57606a; font-size: 12px;}
.astroviper-report .tree {font-size: 12px; margin: 4px 0 8px 0;}
"""


def report_name(store):
    """The path of ``store`` without its store suffix (``.img.zarr``, ...).

    Parameters
    ----------
    store : str or os.PathLike
        The output store of the distributed application (an image store or a
        processing set).

    Returns
    -------
    str
        ``os.path.normpath(str(store))`` without the first suffix of
        ``_STORE_SUFFIXES`` (``.img.zarr``, ``.ps.zarr``, ``.img.fits``,
        ``.zarr``, ``.fits``) that it ends with; the normalized path itself
        without one.
    """
    path = os.path.normpath(str(store))
    for suffix in _STORE_SUFFIXES:
        if path.endswith(suffix):
            return path[: -len(suffix)]
    return path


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
        where ``<name>`` is ``store`` without its suffix (``cube.img.zarr``
        gives ``cube_report.html``); ``None`` for ``"notebook"``.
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


class Report:
    """A compact report of headings, text, tables and figures.

    Items are rendered as they are added: a figure is drawn into the report
    and closed at once, so a report never holds more than one figure. The
    report is finished by :meth:`close` (or by leaving its ``with`` block):
    ``"html"`` writes one self contained file (figures embedded as PNG),
    ``"pdf"`` a PDF of letter pages in which text, tables and figures flow
    as in the HTML, and ``"notebook"`` displays the HTML in the calling
    Jupyter notebook.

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
    dpi : int, optional
        Resolution of the embedded figures. Default 100.
    """

    def __init__(self, title, report, path=None, subtitle=None, dpi=100):
        if report not in REPORT_FORMATS:
            raise ValueError(f"report must be one of {REPORT_FORMATS}; got {report!r}.")
        if report != "notebook" and path is None:
            raise ValueError(f'A "{report}" report needs a path.')
        self.report = report
        self.path = path
        self.dpi = dpi
        # Epoch seconds at which the report was started (add_report_time).
        self.started = time.time()
        self._html = []
        self._pdf = _PdfFlow(path) if report == "pdf" else None
        self._closed = False
        self.heading(title, level=1)
        if subtitle:
            self.text(subtitle)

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
        self._html.append(f"<h{level}>{html.escape(title)}</h{level}>")
        if self._pdf is not None:
            self._pdf.heading(title, size={1: 16, 2: 13, 3: 11}[level])

    def section(self, title):
        """Start a section."""
        self.heading(title, level=2)

    def subsection(self, title):
        """Start a subsection."""
        self.heading(title, level=3)

    def text(self, text):
        """Add a paragraph."""
        self._html.append(f"<p>{html.escape(text)}</p>")
        if self._pdf is not None:
            self._pdf.text(text, size=9)

    def note(self, text):
        """Add a note, e.g. on content the run did not record."""
        self._html.append(f'<p class="note">{html.escape(text)}</p>')
        if self._pdf is not None:
            self._pdf.text(text, size=9, style="italic", color="#57606a")

    def preformatted(self, text):
        """Add a block of monospace text (e.g. a timing summary)."""
        self._html.append(f"<pre>{html.escape(text)}</pre>")
        if self._pdf is not None:
            self._pdf.text(text, size=7, family="monospace", wrap=False)

    def html_fragment(self, fragment, text):
        """Add an HTML fragment (e.g. a collapsible tree), safe HTML made by the
        caller; a PDF gets ``text`` instead, as monospace lines."""
        self._html.append(fragment)
        if self._pdf is not None:
            self._pdf.text(text, size=7, family="monospace")

    def table(self, frame, caption=None, float_format="{:.4g}"):
        """Add a :class:`pandas.DataFrame` as a table, its index as the first column."""
        formatter = float_format.format
        self._html.append(
            frame.to_html(border=0, float_format=formatter, na_rep="", escape=True)
        )
        if self._pdf is not None:
            self._pdf.text(
                frame.to_string(float_format=formatter, na_rep=""),
                size=7,
                family="monospace",
                wrap=False,
            )
        if caption:
            self._caption(caption)

    def figure(self, figure, caption=None):
        """Add a matplotlib figure (rendered now, then closed)."""
        try:
            buffer = io.BytesIO()
            figure.savefig(buffer, format="png", dpi=self.dpi, bbox_inches="tight")
        finally:
            _close_figure(figure)
        png = buffer.getvalue()
        alt = html.escape(caption or "figure", quote=True)
        self._html.append(
            '<figure><img alt="{}" src="data:image/png;base64,{}">{}</figure>'.format(
                alt,
                base64.b64encode(png).decode("ascii"),
                f"<figcaption>{html.escape(caption)}</figcaption>" if caption else "",
            )
        )
        if self._pdf is not None:
            self._pdf.image(png, self.dpi)
            if caption:
                self._pdf.text(caption, size=8, color="#57606a")

    def _caption(self, caption):
        self._html.append(f'<p class="caption">{html.escape(caption)}</p>')
        if self._pdf is not None:
            self._pdf.text(caption, size=8, color="#57606a")

    def html(self):
        """The report as an HTML fragment (a ``<div>`` with its own style)."""
        return (
            f"<style>{_CSS}</style>"
            '<div class="astroviper-report">' + "\n".join(self._html) + "</div>"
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
        self._closed = True
        if self.report == "pdf":
            self._pdf.close()
            return self.path
        if self.report == "html":
            directory = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(directory, exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as file:
                file.write(
                    '<!doctype html>\n<html><head><meta charset="utf-8">'
                    f"<title>{html.escape(_first_heading(self._html))}</title>"
                    '<meta name="viewport" content="width=device-width, '
                    'initial-scale=1"></head><body style="margin: 0; '
                    f'background: #ffffff;">{self.html()}</body></html>\n'
                )
            return self.path
        from IPython.display import HTML, display

        display(HTML(self.html()))
        return None

    def abort(self):
        """Discard an unfinished report (a partial PDF is removed)."""
        if self._closed:
            return
        self._closed = True
        if self._pdf is not None:
            self._pdf.close()
            if os.path.exists(self.path):
                os.remove(self.path)


def _first_heading(fragments):
    """The text of the first heading of the HTML fragments (the title)."""
    import re

    for fragment in fragments:
        match = re.match(r"<h\d>(.*)</h\d>", fragment)
        if match:
            return html.unescape(match.group(1))
    return "AstroVIPER report"


class _PdfFlow:
    """Letter pages on which text lines and images flow from top to bottom."""

    PAGE_SIZE = (8.5, 11.0)  # inches
    MARGIN = 0.6  # inches
    GAP = 0.08  # inches between items

    def __init__(self, path):
        from matplotlib.backends.backend_pdf import PdfPages

        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        self._pages = PdfPages(path)
        self._figure = None
        self._headings = []
        self._new_page()

    @property
    def _width(self):
        return self.PAGE_SIZE[0] - 2 * self.MARGIN

    def _new_page(self):
        from matplotlib.figure import Figure

        self._figure = Figure(figsize=self.PAGE_SIZE)
        self._top = self.PAGE_SIZE[1] - self.MARGIN
        self._empty = True

    def _finish_page(self):
        if not self._empty:
            self._pages.savefig(self._figure)
        self._figure = None

    @property
    def _page_height(self):
        return self.PAGE_SIZE[1] - 2 * self.MARGIN

    def _room(self, height):
        """Start a new page unless ``height`` inches fit on this one."""
        if not self._empty and self._top - height < self.MARGIN:
            self._finish_page()
            self._new_page()

    def heading(self, text, size):
        """Add a heading, held back until the item after it, so that the two
        start on the same page."""
        self._headings.append(self._layout(text, size, "sans-serif", wrap=True))

    def _layout(self, text, size, family, wrap):
        """The lines, font size and line height of ``text``: wrapped to the
        page width, or for ``wrap=False`` (tables, monospace blocks) shrunk
        until its longest line fits."""
        import textwrap

        lines = text.splitlines() or [""]
        # Average glyph width: 0.6 em for monospace, about 0.5 em otherwise.
        em = 0.6 if family == "monospace" else 0.5
        if wrap:
            width = max(20, int(self._width * 72 / (em * size)))
            lines = [
                wrapped
                for line in lines
                for wrapped in (textwrap.wrap(line, width) or [""])
            ]
        else:
            longest = max(len(line) for line in lines)
            fit = self._width * 72 / (em * max(longest, 1))
            size = max(4.0, min(size, fit))
        line_height = 1.25 * size / 72
        return {
            "lines": lines,
            "size": size,
            "family": family,
            "line_height": line_height,
            "height": len(lines) * line_height + self.GAP,
        }

    def _place(self, height):
        """Make room for ``height`` inches of an item and the held headings
        before it, then draw the headings."""
        headings, self._headings = self._headings, []
        self._room(sum(heading["height"] for heading in headings) + height)
        for heading in headings:
            self._draw_lines(heading, weight="bold")

    def _draw_lines(self, block, weight="normal", style="normal", color="#1f2328"):
        for line in block["lines"]:
            self._room(block["line_height"])
            self._figure.text(
                self.MARGIN / self.PAGE_SIZE[0],
                self._top / self.PAGE_SIZE[1],
                line,
                fontsize=block["size"],
                family=block["family"],
                weight=weight,
                style=style,
                color=color,
                va="top",
                ha="left",
            )
            self._top -= block["line_height"]
            self._empty = False
        self._top -= self.GAP

    def text(
        self,
        text,
        size,
        family="sans-serif",
        style="normal",
        color="#1f2328",
        wrap=True,
    ):
        """Add ``text`` (see :meth:`_layout`); a block that fits on one page
        is not split, a longer one flows on."""
        block = self._layout(text, size, family, wrap)
        self._place(
            block["height"]
            if block["height"] < self._page_height
            else block["line_height"]
        )
        self._draw_lines(block, style=style, color=color)

    def image(self, png, dpi):
        """Add a PNG image at its size (``dpi``), shrunk to fit the page."""
        import matplotlib.image as mpimg

        image = mpimg.imread(io.BytesIO(png), format="png")
        height_px, width_px = image.shape[:2]
        width = min(self._width, width_px / dpi)
        height = width * height_px / width_px
        # Room for the headings held before the image on the same page.
        limit = self._page_height - sum(heading["height"] for heading in self._headings)
        if height > limit:
            height = limit
            width = height * width_px / height_px
        self._place(height)
        axes = self._figure.add_axes(
            [
                self.MARGIN / self.PAGE_SIZE[0],
                (self._top - height) / self.PAGE_SIZE[1],
                width / self.PAGE_SIZE[0],
                height / self.PAGE_SIZE[1],
            ]
        )
        axes.imshow(image, interpolation="antialiased")
        axes.set_axis_off()
        self._top -= height + self.GAP
        self._empty = False

    def close(self):
        self._place(0.0)
        if self._figure is not None:
            self._finish_page()
        self._pages.close()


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
# The figures of the three resource views: (key, caption).
_RESOURCE_CAPTIONS = {
    "cluster": (
        (
            "cpu",
            "Cluster CPU: busy cores summed over the running tasks; dashed, the "
            "logical CPUs of the hosts, and dotted, the worker slots times the "
            "processing function threads, where the compute resources give them.",
        ),
        (
            "memory",
            "Cluster memory: resident memory of the task-running workers; "
            "dashed, the hosts' memory, and dotted, the workers' memory limit, "
            "where the compute resources give them.",
        ),
        ("io", "Cluster I/O: aggregate read and write rate (syscall level)."),
    ),
    "core": (
        (
            "cpu",
            "CPU per worker slot: the peak, mean, median and minimum over the "
            "worker slots of the CPU of each slot's worker process (dashed, one "
            "core: 100 %).",
        ),
        (
            "memory",
            "Memory per worker slot: the peak, mean, median and minimum over the "
            "slots running a task; dashed, the host memory per worker slot, and "
            "dotted, the worker memory limit per slot, where the compute "
            "resources give them.",
        ),
        (
            "io",
            "I/O per worker slot: the write (top) and read (bottom) rate, as "
            "peak, mean, median and minimum over the slots.",
        ),
    ),
    "task": (
        (
            "cpu",
            "CPU per task: every task on its own clock (0 at its start), a "
            "subsample of the tasks and their mean while at least 5 % of them "
            "run; dashed, the processing function threads (100 % each), where "
            "the compute resources give them.",
        ),
        (
            "memory",
            "Memory per task: resident memory on the task's own clock, a "
            "subsample of the tasks and their mean while at least 5 % of them "
            "run.",
        ),
        (
            "io",
            "I/O per task: bytes read and written since the task's start, a "
            "subsample of the tasks and their mean (a finished task holds its "
            "total).",
        ),
    ),
}


# Longest text of a parameter value in the parameters tables.
_PARAMETER_TEXT_LIMIT = 300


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


def add_parameters_section(document, parameters, defaults=None, derived=None):
    """Add the parameters of the run: a subsection with the parameters the
    call set, those it left at their defaults and the values derived from
    them.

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
        arcseconds), listed in a third table.
    """
    import inspect

    import pandas as pd

    document.subsection("Parameters")
    if parameters is None:
        document.note("The parameters of the run were not given to the report.")
        return
    given, at_default = {}, {}
    for name, value in parameters.items():
        default = (defaults or {}).get(name, inspect.Parameter.empty)
        (at_default if _is_default(value, default) else given)[name] = value
    for rows, name, caption in (
        (given, "parameter", "The parameters the call set."),
        (at_default, "parameter (default)", "The parameters left at their defaults."),
        (
            derived or {},
            "derived from the parameters",
            "Values worked out from the parameters.",
        ),
    ):
        if rows:
            document.table(
                pd.DataFrame(
                    {
                        "value": [
                            # a derived text is shown as it is
                            value
                            if isinstance(value, str) and rows is derived
                            else parameter_text(value)
                            for value in rows.values()
                        ]
                    },
                    index=pd.Index(list(rows), name=name),
                ),
                caption=caption,
            )
    # Every dict the call set, key by key, as it was passed.
    for name, value in given.items():
        if isinstance(value, dict) and value:
            document.table(
                pd.DataFrame(
                    {"value": [parameter_text(item) for item in value.values()]},
                    index=pd.Index([str(key) for key in value], name=name),
                ),
                caption=f"{name}, as passed.",
            )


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
    import pandas as pd

    document.subsection("Kernels")
    if kernels is None:
        document.text(
            "kernels=None: every kernel call ran the reference implementation, "
            "called directly (not through the kernel switch, and not traced)."
        )
        return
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
            caption="The implementation the kernels value selects for every kernel "
            "(ref: the reference).",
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
                else f"({trace}) holds no call of this run."
            )
            + " A gpu call may run on the CPU (routed) and a fast one with the "
            "reference (declined)."
        )
        return
    document.table(
        summary.reset_index(level=["reason", "CPU path"]),
        caption="The kernel calls of the run, from the kernel trace "
        f"({trace}): path is the path the implementation reported for "
        "the call (gpu on the device; routed, on the CPU for the reason given, "
        "with the CPU path; declined, by the reference; an engine of a fast "
        "implementation; otherwise the implementation's name); wall is the "
        "summed wall time of the calls.",
        float_format="{:.4g}",
    )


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
    to :data:`_TREE_VALUE_LIMIT` characters."""
    leaves = {}
    for key, value in dictionary.items():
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
        The dict; its values are written as text.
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


def _coordinate_range(values):
    """The values of a coordinate in short: all of up to four, else the
    first and the last."""
    import numpy as np

    values = np.asarray(values).ravel()
    if values.size <= 4:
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
    :class:`xarray.Dataset` (lazily opened: nothing but the coordinates is
    read) as tables, as its repr lists them: the coordinates with their
    values in short, units and other attributes, the data variables with
    their dtype, shape, chunks and units.

    Parameters
    ----------
    document : Report
        The report.
    dataset : xarray.Dataset
        The dataset.
    name : str
        What the dataset is, for the captions.
    """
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
            "values": _coordinate_range(coord.values),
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


def add_schema_check(document, issues, what):
    """Add the result of an XRADIO schema check (its ``SchemaIssues``)."""
    if not len(issues):
        document.text(f"{what} conforms to its XRADIO schema (no schema issues).")
        return
    document.note(f"{what}: {len(issues)} XRADIO schema issues.")
    document.preformatted(
        "\n".join(repr(issue)[:300] for issue in list(issues)[:50])
        + ("\n..." if len(issues) > 50 else "")
    )


# Rows of a node task timing frame shown in full; a longer frame shows its
# first and last rows.
MAX_TIMING_ROWS = 20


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


def add_processing_section(
    document,
    return_dict,
    timing_phases,
    task_columns=None,
    task_name="node task",
    node_task_timing_phases=None,
):
    """Add the processing section common to all distributed applications.

    Its subsections: Performance, the performance measures
    (:func:`~astroviper.distributed_applications.reports.resource_plots.performance_measures`) and the
    compute resources the run recorded; Timing, the timing of the
    application's own steps
    (:func:`~astroviper.utils.timing.format_timing_summary`) and of its node
    tasks (:func:`~astroviper.utils.timing.node_task_timing_table`); Task
    stream (:func:`~astroviper.distributed_applications.reports.resource_plots.plot_task_stream`); Task
    times, the distribution of the task time
    (:func:`~astroviper.distributed_applications.reports.resource_plots.plot_task_time_distribution`)
    and the median time of the phases
    (:func:`~astroviper.distributed_applications.reports.resource_plots.plot_task_phase_times`); and
    Resources, for a run with ``monitor_resources_seconds``, the CPU, memory
    and I/O of the cluster, of every worker slot and of the tasks
    (:func:`~astroviper.distributed_applications.reports.resource_plots.plot_cluster_resource_usage`,
    :func:`~astroviper.distributed_applications.reports.resource_plots.plot_core_resource_usage`,
    :func:`~astroviper.distributed_applications.reports.resource_plots.plot_task_resource_usage`). A
    note says what the run did not record. The number of figures does not
    grow with the run: at most 12.

    Parameters
    ----------
    document : Report
        The report.
    return_dict : dict
        The application's return dict (``"timing_distributed_application"``,
        ``"timing_node_tasks"`` and, when recorded, ``"timing_reduce_nodes"``
        and ``"compute_resources"``).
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
        plot_task_phase_times,
        plot_task_stream,
        plot_task_time_distribution,
    )
    from astroviper.utils.timing import (
        format_timing_summary,
        node_task_phase_columns,
        node_task_phase_totals,
        node_task_timing_table,
    )

    columns = {**IMAGING_TASK_STREAM_COLUMNS, **(task_columns or {})}
    frame = return_dict["timing_node_tasks"]
    document.section("Processing")

    document.subsection("Performance")
    if (
        len(frame)
        and "start_unixtime" in frame.columns
        and frame["start_unixtime"].notna().all()
    ):
        measures = performance_measures(
            return_dict, timing_phases=timing_phases, task_columns=task_columns
        )
        document.table(
            _performance_measures_table(measures),
            caption="Performance measures (the RADPS benchmarking memo): t0 is "
            "the start of the application, t1 the start of the first task, t2 "
            "the end of the last map task and t3 the end of the compute call; W "
            "is the summed time of the map and reduce tasks and p the number of "
            "worker slots.",
            float_format="{:.6g}",
        )
    else:
        document.note(
            "Performance measures: the node tasks have no start_unixtime, so "
            "they cannot be placed on the run's wall clock."
        )
    compute_resources = return_dict.get("compute_resources")
    if compute_resources:
        document.table(
            _compute_resources_table(compute_resources),
            caption='Compute resources recorded by the run (return_dict["compute_'
            'resources"]): p is n_worker_slots, and the capacity lines of the '
            "resource figures are taken from it.",
        )
    else:
        document.note(
            "The run recorded no compute resources: p is reconstructed by lane "
            "packing and the resource figures have no capacity lines."
        )

    document.subsection("Timing")
    timing = return_dict.get("timing_distributed_application") or {}
    if timing:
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
            "TOTAL is the application's own time: the report is made after it "
            "(see This report at the end)."
        )
    if len(frame):
        document.table(
            node_task_timing_table(
                frame,
                node_task_timing_phases,
                total_key=None if node_task_timing_phases is None else columns["task"],
            ),
            caption=f"Node task timing (seconds) over the {len(frame)} tasks, one "
            f"per {task_name}: the mean, median, maximum and total over the tasks"
            + (
                "; grouped by phase, (unaccounted) is the time of a phase outside "
                "its steps and (outside the phases) the task time outside every phase"
                if node_task_timing_phases
                else ""
            )
            + ".",
        )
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
        document.figure(
            figure,
            caption="Task stream: one lane per worker slot, every task as its "
            "load (blue), science (green) and write (orange) time, above it the "
            "number of running tasks and the steps of the application itself "
            "(those before compute as one setup segment).",
        )

    document.subsection("Task times")
    if len(frame) == 1 and columns["task"] in frame.columns:
        # One task has no distribution.
        distribution = (
            None,
            f"one task, of {float(frame[columns['task']].iloc[0]):.4g} s.",
        )
    else:
        distribution = captured(
            plot_task_time_distribution, return_dict, task_columns=task_columns
        )
    phase_columns = None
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
            document.note(
                "Task phase times: no task spent time in " + ", ".join(idle) + "."
            )
    for title, (figure, printed), caption in (
        (
            "Task time distribution",
            distribution,
            "Task time distribution: the fraction of the tasks that took at "
            f"most a given time ({columns['task']}); the dotted line marks 95 % "
            "of the tasks.",
        ),
        (
            "Task phase times",
            captured(
                plot_task_phase_times,
                return_dict,
                columns=phase_columns,
                statistic="median",
                layout="grouped",
                task_columns=task_columns,
            ),
            "Task phase times: the median over the tasks of every phase (of the "
            "load, non-I/O and write segments for a node task without a phase "
            "layout), and its share of the median task time.",
        ),
    ):
        if figure is None:
            document.note(f"{title}: " + (printed or "not recorded."))
        else:
            document.figure(figure, caption=caption)

    document.subsection("Resources")
    _add_resource_figures(document, return_dict)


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
        for key, caption in _RESOURCE_CAPTIONS[view]:
            if axes.get(key) is not None:
                document.figure(axes[key].figure, caption=caption)
    for view, reason in reasons.items():
        document.note(f"{_RESOURCE_VIEW_TITLES[view]}: {reason or 'not recorded.'}")
    if any(axes.get("io") is None for axes in drawn.values()):
        document.note(
            "I/O was not recorded: the I/O counters of the monitor exist on Linux only."
        )
