"""Unit tests for astroviper.distributed_applications.reports.report (headless matplotlib)."""

from __future__ import annotations

import base64
import os
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from astroviper.distributed_applications.reports.figure_style import page_figure
from astroviper.distributed_applications.reports.report import (
    Report,
    add_processing_section,
    add_schema_check,
    captured,
    make_report,
    report_files_directory,
    report_path,
)
from tests.utils.figures import figure_texts
from tests.utils.reports import RecordedReport

PHASES = [("DRIVER", None, [("compute", "T_compute_dask_graph")])]


def _figure():
    figure, axes = page_figure(1.5)
    axes[0, 0].plot([0, 1], [1, 0])
    return figure


def _timing_frame(n_tasks=3, monitored=True, task_column="T_image_cube_task"):
    """A timing_node_tasks frame of staggered tasks on one host."""
    rows = []
    for task_id in range(n_tasks):
        row = {
            "task_id": task_id,
            task_column: 2.0,
            "T_make_empty_image": 0.1,
            "T_load": 0.4,
            "T_write": 0.3,
            "start_unixtime": 1.75e9 + task_id * 0.5,
            "hostname": "node",
            "process_pid": 100 + task_id,
            "thread_native_id": 1,
        }
        if monitored:
            t = np.arange(0.0, 2.01, 0.25)
            row.update(
                time_seconds=t.tolist(),
                cpu_percent=(100.0 + t).tolist(),
                memory_rss_bytes=(1e9 + 1e8 * t).tolist(),
                sample_interval_seconds=0.25,
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _return_dict(**kwargs):
    start = 1.75e9 - 0.5
    return {
        "timing_node_tasks": _timing_frame(**kwargs),
        "timing_distributed_application": {
            "T_compute_dask_graph": 3.5,
            "T_total": 4.0,
            "compute_start_unixtime": start + 0.4,
            "compute_end_unixtime": start + 3.9,
        },
    }


@pytest.mark.parametrize(
    "store, name",
    [
        ("cube.img.zarr", "cube.img"),
        ("data/sim.ps.zarr/", "data/sim.ps"),
        ("cube.zarr", "cube"),
        ("cube.img.fits", "cube.img.fits"),
        ("cube", "cube"),
    ],
)
def test_report_path_and_files_directory(store, name):
    """Stores of one run (the simulated data, the image, its FITS file) have reports of
    their own."""
    assert report_path(store, "html") == f"{name}_report.html"
    assert report_path(store, "pdf") == f"{name}_report.pdf"
    assert report_path(store, "notebook") is None
    assert report_files_directory(store) == f"{name}_report_files"


def test_unknown_report_format_is_refused(tmp_path):
    with pytest.raises(ValueError, match="report must be one of"):
        report_path("cube.img.zarr", "docx")
    with pytest.raises(ValueError, match="report must be one of"):
        Report("title", "docx", str(tmp_path / "x"))
    with pytest.raises(ValueError, match="needs a path"):
        Report("title", "html")
    for formats in (("png", "svg"), "png"):
        with pytest.raises(ValueError, match="figure_formats must hold some of"):
            Report("title", "html", str(tmp_path / "x"), figure_formats=formats)


def test_folds_of_an_html_report(tmp_path):
    """What is in a fold opens by a click on its title; a fold can hold others."""
    path = tmp_path / "x_report.html"
    with Report("title", "html", str(path)) as document:
        with document.fold("More numbers"):
            document.table(pd.DataFrame({"value": [1.5]}), caption="Seldom read.")
            with document.fold("Raw <record>", in_pdf=True):
                document.preformatted("1 < 2")
        document.text("After the fold.")
    text = path.read_text()
    outer, rest = text[text.index("<details>") :].rsplit("</details>", 1)
    assert outer.startswith("<details><summary>More numbers</summary>")
    assert "1.5" in outer and "Seldom read." in outer
    inner = outer[outer.rindex("<details>") :]
    assert inner.startswith("<details><summary>Raw &lt;record&gt;</summary>")
    assert "1 &lt; 2" in inner and "1.5" not in inner
    assert "After the fold." in rest


def test_a_pdf_leaves_the_folds_out_and_names_them(tmp_path, pdf_pages):
    """Raw records do not fill the pages of a PDF: a line tells what only the HTML has, but
    for the folds that a reader of the PDF needs."""
    with Report("title", "pdf", str(tmp_path / "x_report.pdf")) as document:
        document.section("First")
        with document.fold("All numbers"):
            document.text("secret one")
            document.figure(_figure(), "a_figure")
            with document.fold("Inner", in_pdf=True):
                document.text("secret two")
        with document.fold("The record"):
            document.preformatted("secret three")
        with document.fold("Parameters", in_pdf=True):
            document.text("shown")
        document.section("Second")
        document.text("the end")
    words = [text.get_text() for page in pdf_pages for text in page.texts]
    assert not any("secret" in text for text in words)
    start = words.index("Parameters")
    assert words[start + 1] == "shown"
    (named,) = (text for text in words if text.startswith("Only in the report as html"))
    assert named == "Only in the report as html: All numbers; The record."
    assert words.index("First") < words.index(named) < words.index("Second")
    # A figure in a fold is a file in both reports.
    assert "01_a_figure.png" in os.listdir(document.figures_directory)


def test_html_page_has_links_to_its_sections(tmp_path):
    """A line under the title leads to each section, and not to the subsections."""
    path = tmp_path / "x_report.html"
    with Report("title", "html", str(path)) as document:
        document.section("One & two")
        document.subsection("Within")
        document.section("Three")
    text = path.read_text()
    (links,) = re.findall(r"<nav>(.*?)</nav>", text, flags=re.DOTALL)
    found = re.findall(r'<a href="#([^"]+)">([^<]+)</a>', links)
    assert [name for _, name in found] == ["One &amp; two", "Three"]
    for place, name in found:
        assert text.count(f'id="{place}"') == 1
        assert re.search(rf'<h2 id="{place}">{name}</h2>', text)
    assert text.index("<h1>") < text.index("<nav>") < text.index("<h2")
    with Report("title", "html", str(path)) as document:
        document.section("The only one")
    assert "<nav>" not in path.read_text()


def test_numbers_of_a_table(tmp_path):
    """Numbers have four digits and a real minus sign, large and small ones a power of ten;
    the numbers of a column stand below each other at its right side. On a narrow screen a
    column with a long name is not as narrow as its numbers, and a value stays on one line
    with its error."""
    name = "peak of the true sky with the beam (mJy)"
    frame = pd.DataFrame(
        {
            name: [1.23456, -0.5, 1234567.0, 2.5e-7, 12345.6, np.nan],
            "count": [1, 20, 300, 4000, 50000, 6],
            "text": ["1.2 ± 0.1", *"bcdef"],
        }
    )
    path = tmp_path / "x_report.html"
    with Report("title", "html", str(path)) as document:
        document.table(frame)
    text = path.read_text()
    assert "<td>1.2 ± 0.1</td>".replace(" ", "\N{NO-BREAK SPACE}") in text
    text = text.replace("\N{NO-BREAK SPACE}", " ")
    numbers = re.findall(r'<td class="number">([^<]*)</td>', text)
    power = " \N{MULTIPLICATION SIGN} 10"
    assert numbers[::2] == [
        "1.235",
        "\N{MINUS SIGN}0.5",
        f"1.235{power}\N{SUPERSCRIPT SIX}",
        f"2.5{power}\N{SUPERSCRIPT MINUS}\N{SUPERSCRIPT SEVEN}",
        "12,350",
        "",
    ]
    assert numbers[1::2] == ["1", "20", "300", "4000", "50,000", "6"]
    assert f'<th class="number long">{name}</th><th class="number">count</th>' in text


def test_html_report_is_one_self_contained_file(tmp_path):
    path = str(tmp_path / "sub" / "run_report.html")
    with Report("A <title>", "html", path, subtitle="subtitle") as document:
        document.section("Section")
        document.subsection("Subsection")
        document.text("x < y & z")
        document.note("not recorded")
        document.problem("flux is missing")
        document.preformatted("a  b\nc  d")
        document.table(pd.DataFrame({"mean": [1.234567]}, index=["T_x"]), "caption")
        document.figure(_figure(), "a_figure", caption="a figure")
    text = (tmp_path / "sub" / "run_report.html").read_text()
    assert text.startswith("<!doctype html>")
    assert "<title>A &lt;title&gt;</title>" in text
    assert "<h1>A &lt;title&gt;</h1>" in text
    assert re.search(r"<h2[^>]*>Section</h2>", text)
    assert re.search(r"<h3[^>]*>Subsection</h3>", text)
    assert "x &lt; y &amp; z" in text
    assert '<p class="note">not recorded</p>' in text
    assert '<p class="problem">flux is missing</p>' in text
    assert "<pre>a  b\nc  d</pre>" in text
    assert '<th>T_x</th><td class="number">1.235</td>' in text
    assert text.count("data:image/png;base64,") == 1
    assert "<figcaption>a figure</figcaption>" in text
    # The page loads nothing from another place.
    links = re.findall(r'(?:src|href)="([^"]*)"', text)
    assert [link for link in links if not link.startswith("data:")] == [
        "run_report_files/figures/01_a_figure.png"
    ]


@pytest.mark.parametrize(
    "report, formats", [("html", ("png",)), ("pdf", ("pdf", "png")), ("html", ("pdf",))]
)
def test_the_figures_of_a_report_are_files(tmp_path, report, formats):
    """Each figure is a PNG file, which is the picture that the HTML shows, or a PDF file.
    A report that is made again replaces the figures of the earlier one, and nothing else;
    a report that failed replaces nothing, and the next one does not take its figures."""
    options = {} if formats == ("png",) else {"figure_formats": formats}
    path = tmp_path / f"run_report.{report}"
    figures = tmp_path / "run_report_files" / "figures"

    def make(names):
        with Report("t", report, str(path), **options) as document:
            for name in names:
                document.figure(_figure(), name)
        return document

    document = make(["first", "second", "second"])
    assert document.figures_directory == str(figures)
    stems = ["01_first", "02_second", "03_second"]
    files = sorted(f"{stem}.{kind}" for stem in stems for kind in formats)
    assert sorted(file.name for file in figures.iterdir()) == files
    if "pdf" in formats:
        assert (figures / "01_first.pdf").read_bytes().startswith(b"%PDF")
    if report == "html":
        text = path.read_text()
        assert re.findall(r'<a href="run_report_files/figures/([^"]*)"', text) == files
        assert ("as PNG (200 dots per inch)" in text) == ("png" in formats)
        assert ("as PDF (text and lines as vectors)" in text) == ("pdf" in formats)
    if report == "html" and "png" in formats:
        shown = re.findall(r'src="data:image/png;base64,([^"]*)"', text)
        assert [base64.b64decode(data) for data in shown] == [
            (figures / f"{stem}.png").read_bytes() for stem in stems
        ]
    (figures / "notes.txt").write_text("kept")
    earlier = path.read_bytes()
    with (
        pytest.raises(RuntimeError),
        Report("t", report, str(path), **options) as document,
    ):
        document.figure(_figure(), "unfinished")
        raise RuntimeError("failed")
    assert sorted(file.name for file in figures.iterdir()) == [*files, "notes.txt"]
    assert path.read_bytes() == earlier
    assert sorted(os.listdir(tmp_path)) == [path.name, "run_report_files"]
    # A report whose process was stopped.
    left = tmp_path / "run_report_files" / "figures.new"
    left.mkdir()
    (left / "07_left.png").write_bytes(b"")
    make(["other"])
    names = [*(f"01_other.{kind}" for kind in formats), "notes.txt"]
    assert sorted(file.name for file in figures.iterdir()) == names
    assert os.listdir(tmp_path / "run_report_files") == ["figures"]


def test_a_figure_that_cannot_be_drawn_is_not_counted(tmp_path):
    """The report is written without it, and the next figure takes its number."""
    path = tmp_path / "run_report.html"
    for figures in ([], [_figure()]):
        broken = _figure()
        broken.suptitle(r"$\frac{$")  # no formula that can be drawn
        with Report("t", "html", str(path)) as document:
            with pytest.raises(ValueError, match="frac"):
                document.figure(broken, "broken")
            for figure in figures:
                document.figure(figure, "drawn")
        assert path.read_text().count("<figure>") == len(figures)
    names = sorted(os.listdir(document.figures_directory))
    assert names == ["01_drawn.png"]


def test_the_name_of_a_figure_is_the_name_of_a_file(tmp_path):
    with Report("t", "html", str(tmp_path / "r.html")) as document:
        for name in ("Stokes I", "a/b", "../a", "", "a__b"):
            with pytest.raises(ValueError, match="lower case letters"):
                document.figure(_figure(), name)
    assert not (tmp_path / "r_files").exists()  # no figure, no directory


def test_figures_are_closed_once_drawn(tmp_path):
    figure = plt.figure()
    figure.add_subplot().plot([0, 1])
    with Report("t", "html", str(tmp_path / "r.html")) as document:
        document.figure(figure, "a_figure")
    assert figure.number not in plt.get_fignums()


def test_pdf_report_flows_over_pages(tmp_path):
    path = tmp_path / "run_report.pdf"
    with Report("PDF", "pdf", str(path)) as document:
        for index in range(6):
            document.section(f"Section {index}")
            document.text("word " * 300)
            document.table(pd.DataFrame({"value": np.arange(30.0)}))
            document.figure(_figure(), "a_figure", caption="caption")
    content = path.read_bytes()
    assert content.startswith(b"%PDF")
    assert content.count(b"/Type /Page\n") + content.count(b"/Type /Page ") > 2


def test_unfinished_pdf_is_removed(tmp_path):
    path = tmp_path / "run_report.pdf"
    with pytest.raises(RuntimeError), Report("PDF", "pdf", str(path)) as document:
        document.text("text")
        raise RuntimeError("failed")
    assert os.listdir(tmp_path) == []


def test_notebook_report_is_displayed(monkeypatch):
    import IPython.display

    shown = []
    monkeypatch.setattr(IPython.display, "display", shown.append)
    with Report("Notebook", "notebook") as document:
        document.text("text")
        document.figure(_figure(), "a_figure")
    assert document.close() is None
    assert document.figures_directory is None
    assert len(shown) == 1
    assert 'class="astroviper-report"' in shown[0].data
    assert "data:image/png;base64," in shown[0].data


def test_make_report_returns_the_path_or_logs_a_failure():
    assert make_report(lambda value: value, "report.html") == "report.html"

    def failing():
        raise RuntimeError("no report")

    assert make_report(failing) is None


def test_captured_returns_the_logged_note():
    import toolviper.utils.logger as logger

    def plot(value):
        logger.info("plot: no column; skipping.")
        logger.warning("plot: 1 of 3 tasks have no start_unixtime")
        logger.debug("plot: not a note")
        return value

    handlers = list(logger.get_logger().handlers)
    assert captured(plot, None) == (
        None,
        "plot: no column; skipping.\nplot: 1 of 3 tasks have no start_unixtime",
    )
    assert captured(lambda: 1) == (1, "")

    def failing():
        logger.info("plot: failing")
        raise RuntimeError("no figure")

    with pytest.raises(RuntimeError):
        captured(failing)
    assert logger.get_logger().handlers == handlers


def test_processing_section_of_a_monitored_run(tmp_path):
    """Without I/O counters (macOS): the task stream, the two task-time figures
    and the CPU and memory figures of the cluster, the worker slots and the
    tasks. The tables are in folds."""
    path = str(tmp_path / "r.html")
    with Report("t", "html", path) as document:
        add_processing_section(
            document, _return_dict(n_tasks=12), PHASES, task_name="chunk"
        )
    text = (tmp_path / "r.html").read_text()
    names = [file.stem for file in (tmp_path / "r_files/figures").glob("*.png")]
    assert re.search(r"<h2[^>]*>Processing</h2>", text)
    for heading in ("Task stream", "Task times", "Resources", "The numbers"):
        assert re.search(rf"<h3[^>]*>{heading}</h3>", text), heading
    # 12 tasks of 2 s, each 0.1 s after the last one.
    assert "The run took 4 s; it recorded no compute resources." in text
    assert "Its 12 node tasks, one per chunk, worked 24 s in all, the median" in text
    folds = dict(
        re.findall(r"<summary>(.*?)</summary>(.*?)</details>", text, flags=re.DOTALL)
    )
    assert "parallelism p" in folds["The numbers of the task stream"]
    assert "efficiency E_mr" in folds["Performance measures"]
    of_steps = folds["The times of the steps of the application"]
    assert "Distributed application steps (seconds)" in of_steps
    of_tasks = folds["The times of the steps of the node tasks"]
    assert "over the 12 tasks, one per chunk" in of_tasks
    assert '<th class="number">median</th>' in of_tasks
    assert "The times of every task, and the name of its machine" in folds
    assert "I/O was not recorded" in text
    assert text.count("data:image/png;base64,") == 9
    assert sorted(names) == [
        "01_task_stream",
        "02_task_times",
        "03_task_steps",
        "04_all_tasks_cpu",
        "05_all_tasks_memory",
        "06_worker_slots_cpu",
        "07_worker_slots_memory",
        "08_single_tasks_cpu",
        "09_single_tasks_memory",
    ]


def test_processing_section_without_monitoring_or_anchor(tmp_path):
    return_dict = _return_dict(monitored=False)
    return_dict["timing_node_tasks"] = return_dict["timing_node_tasks"].drop(
        columns="start_unixtime"
    )
    path = str(tmp_path / "r.html")
    with Report("t", "html", path) as document:
        add_processing_section(document, return_dict, PHASES)
    text = (tmp_path / "r.html").read_text()
    assert "did not record when its node tasks started" in text
    assert "Task stream: plot_task_stream: no start_unixtime column" in text
    assert "CPU, memory and I/O were not recorded" in text
    # The times of the phases: three tasks have no distribution.
    names = sorted(os.listdir(tmp_path / "r_files" / "figures"))
    assert names == ["01_task_steps.png"]


def test_processing_section_of_a_monitored_run_without_anchor(tmp_path):
    """The task-aligned figures need no start_unixtime; the cluster and
    per-slot views say why they are left out."""
    return_dict = _return_dict()
    return_dict["timing_node_tasks"] = return_dict["timing_node_tasks"].drop(
        columns="start_unixtime"
    )
    path = str(tmp_path / "r.html")
    with Report("t", "html", path) as document:
        add_processing_section(document, return_dict, PHASES)
    text = (tmp_path / "r.html").read_text()
    names = sorted(os.listdir(tmp_path / "r_files" / "figures"))
    assert "02_single_tasks_cpu.png" in names and "03_single_tasks_memory.png" in names
    assert "Cluster CPU, memory and I/O: plot_cluster_resource_usage: no " in text
    assert "CPU, memory and I/O per worker slot: plot_core_resource_usage: no " in (
        text
    )
    assert "CPU, memory and I/O were not recorded" not in text
    assert text.count("data:image/png;base64,") == 1 + 2


def test_processing_section_with_other_task_columns(tmp_path):
    return_dict = _return_dict(n_tasks=10, task_column="T_simulate_task")
    path = str(tmp_path / "r.html")
    with Report("t", "html", path) as document:
        add_processing_section(
            document,
            return_dict,
            PHASES,
            task_columns={"task": "T_simulate_task", "load": (), "write": "T_write"},
        )
    names = sorted(os.listdir(tmp_path / "r_files" / "figures"))
    assert "01_task_stream.png" in names and "02_task_times.png" in names


def test_processing_section_groups_the_node_task_table(tmp_path):
    """The node task table and the phase times follow the phase layout."""
    node_task_timing_phases = [
        ("NODE I/O", None, [("load", "T_load"), ("write", "T_write")]),
        ("NOT RECORDED", "T_absent", []),
    ]
    path = str(tmp_path / "r.html")
    with Report("t", "html", path) as document:
        add_processing_section(
            document,
            _return_dict(monitored=False),
            PHASES,
            node_task_timing_phases=node_task_timing_phases,
        )
    text = (tmp_path / "r.html").read_text()
    assert "grouped by phase" in text
    assert "NODE I/O" in text and "phase total" in text
    assert "(outside the phases)" in text and "T_image_cube_task" in text
    assert "NOT RECORDED" not in text

    document = RecordedReport()
    add_processing_section(
        document,
        _return_dict(monitored=False),
        PHASES,
        node_task_timing_phases=node_task_timing_phases,
    )
    phase_times, name, _ = document.arguments("figure")[1]
    assert name == "task_steps"
    (ax,) = phase_times.axes
    assert [label.get_text() for label in ax.get_yticklabels()] == ["Node I/O"]
    assert ax.patches[0].get_width() == pytest.approx(0.4 + 0.3)
    plt.close("all")


def test_processing_section_notes_a_phase_layout_with_nothing_recorded():
    document = RecordedReport()
    add_processing_section(
        document,
        _return_dict(monitored=False),
        PHASES,
        node_task_timing_phases=[("NOT RECORDED", "T_absent", [])],
    )
    assert ("Task phase times: not recorded.",) in document.arguments("note")
    plt.close("all")


def test_processing_section_shows_the_compute_resources(tmp_path):
    compute_resources = {
        "compute_backend": "dask",
        "scheduler": "distributed",
        "processing_function_threads": 1,
        "mpi_world_size": None,
        "n_hosts": 1,
        "n_workers": 3,
        "n_worker_slots": 3,
        "worker_memory_limit_bytes": None,
        "n_logical_cpus": 8,
        "memory_total_bytes": 16 * 2**30,
        "hosts": {
            "node": {
                "n_workers": 3,
                "n_worker_slots": 3,
                "worker_memory_limit_bytes": None,
                "n_logical_cpus": 8,
                "memory_total_bytes": 16 * 2**30,
            }
        },
    }
    document = RecordedReport()
    add_processing_section(
        document, {**_return_dict(), "compute_resources": compute_resources}, PHASES
    )
    tables = [args[0] for args in document.arguments("table")]
    resources = next(t for t in tables if t.index.name == "compute resources")
    assert list(resources.index) == [
        "compute_backend",
        "scheduler",
        "processing_function_threads",
        "n_hosts",
        "n_workers",
        "n_worker_slots",
        "n_logical_cpus",
        "memory_total_bytes",
    ]
    assert resources.loc["memory_total_bytes", "value"] == 16 * 2**30
    measures = next(t for t in tables if t.index.name == "performance measure")
    assert measures.loc["parallelism p", "value"] == 3
    (sentences,) = document.arguments("text")
    assert "The run took 4 s on 1 host with 3 worker slots." in sentences[0]
    # Three tasks of 2 s for three worker slots; the last one ends 3 s after the start of
    # the first one.
    assert "they filled 67 % of the time of the worker slots" in sentences[0]
    plt.close("all")


def test_performance_measures_table_keeps_the_finite_rows():
    from astroviper.distributed_applications.reports.report import (
        _performance_measures_table,
    )
    from astroviper.distributed_applications.reports.resource_plots import (
        performance_measures,
    )

    measures = performance_measures(_return_dict(), timing_phases=PHASES)
    table = _performance_measures_table(measures)
    assert list(table.columns) == ["value", "unit"]
    # three staggered 2 s tasks in three lanes, t3 - t1 = 3.4 s
    assert table.loc["parallelism p", "value"] == 3
    assert table.loc["parallelism p", "unit"] == "worker slots"
    assert table.loc["work W of the map and reduce tasks", "value"] == 6.0
    assert table.loc["efficiency E_mr = S_mr / p", "value"] == pytest.approx(
        6.0 / 3.4 / 3
    )
    assert table.loc["map-reduce window t3 - t1", "unit"] == "s"
    table = _performance_measures_table(
        {"n_worker_slots": 4, "work": np.nan, "ideal_time": None, "n_map_tasks": 8}
    )
    assert list(table.index) == ["parallelism p", "map tasks"]


def test_parameters_section_parts_the_call_from_the_defaults():
    """The parameters the call set, the derived values and those at their defaults, each
    value a short text (arrays and data sets summarised). A dict has a row for each key,
    one with many keys and few values a row for each value. Only a fold tells the
    directories of the files."""
    import astropy.units as u
    import xarray as xr

    from astroviper.distributed_applications.reports.report import (
        add_parameters_section,
        parameter_text,
    )

    document = RecordedReport()
    add_parameters_section(
        document,
        {
            "a": np.arange(100.0),
            "b": 2,
            "c": {"threshold": [1e-3, 1.0], "gain": 0.1},
            "d": "x",
            "models": {f"ea{number:02d}": number % 2 for number in range(1, 17)},
            "images": ["/data/run/a.zarr", "/data/run/b.zarr/", "relative/c.zarr"],
            "groups": {"base": "/data/run/a.zarr"},
        },
        defaults={"b": 2, "c": None, "d": "x", "kernels": None},
        derived={"cell (arcsec)": 0.25},
    )
    tables = [args[0] for args in document.arguments("table")]
    given, derived, at_default, paths = tables
    folds = [
        (args[0], options["in_pdf"])
        for name, args, options in document.calls
        if name == "fold"
    ]
    assert folds == [
        ("The parameters that the call set", True),
        ("Values that follow from the parameters", True),
        ("The parameters left at their defaults", False),
        ("The full paths of the files", False),
    ]
    even = ", ".join(f"ea{number:02d}" for number in range(2, 17, 2))
    odd = ", ".join(f"ea{number:02d}" for number in range(1, 17, 2))
    assert list(given.index.names) == ["parameter", "key"]
    assert given.reset_index().to_numpy().tolist() == [
        ["a", "", "array (100,) float64, 0 to 99"],
        ["c", "threshold", "[0.001, 1]"],
        ["", "gain", "0.1"],
        ["models", "0", even],
        ["", "1", odd],
        ["images", "", "['a.zarr', 'b.zarr', 'relative/c.zarr']"],
        ["groups", "base", "'a.zarr'"],
    ]
    assert paths["path"].to_dict() == {
        "a.zarr": "/data/run/a.zarr",
        "b.zarr": "/data/run/b.zarr/",
    }
    assert derived.loc["cell (arcsec)", "value"] == "0.25"
    assert at_default.index.name == "parameter (default)"
    assert at_default["value"].to_dict() == {"b": "2", "d": "'x'"}
    dataset = xr.Dataset(coords={"antenna_name": np.arange(148)})
    assert parameter_text(dataset) == "Dataset (antenna_name: 148)"
    assert parameter_text(list(range(20))) == "20 items [0, 1, 2, ..., 19]"
    assert parameter_text([{"major": 2.5 * u.arcsec}]) == "[{major: 2.5 arcsec}]"
    assert len(parameter_text("x" * 1000)) == 300

    document = RecordedReport()
    add_parameters_section(document, None)
    assert document.arguments("note") == [
        ("The parameters of the run were not given to the report.",)
    ]


def test_report_kernels_traces_a_selection_into_the_report_files(tmp_path):
    from astroviper.distributed_applications.reports.report import report_kernels

    store = str(tmp_path / "cube.img.zarr")
    trace = str(tmp_path / "cube.img_report_files" / "kernels_trace")
    assert report_kernels(None, store) is None
    assert report_kernels("fast", store) == {"selection": "fast", "trace": trace}
    given = {"selection": "fast", "gpu_memory_limit": "50%"}
    assert report_kernels(given, store) == {**given, "trace": trace}
    assert "trace" not in given  # the caller's dict is not modified
    traced = {"selection": "fast", "trace": "elsewhere"}
    assert report_kernels(traced, store) is traced


def _trace_line(start, **fields):
    import json

    return (
        json.dumps(
            {
                "kernel": "dft_image",
                "entry": "dft_image",
                "impl": "gpu",
                "path": "gpu",
                "error": None,
                "t_start": start,
                "wall_s": 2.0,
                **fields,
            }
        )
        + "\n"
    )


def test_kernels_section_counts_the_paths_of_the_run(tmp_path):
    """The selection of every kernel and, from the trace, the calls of the run
    (between its start and end) per path: a routed gpu call is shown with its
    reason and CPU path."""
    from astroviper.distributed_applications.reports.report import add_kernels_section

    trace = tmp_path / "trace"
    trace.mkdir()
    (trace / "kernels-host-1.jsonl").write_text(
        _trace_line(100.0)
        + _trace_line(101.0, path="routed", reason="fill", cpu_path="I")
        + _trace_line(102.0, path="routed", reason="fill", cpu_path="I")
        + _trace_line(50.0)  # an earlier run
        + "not json\n"
    )
    return_dict = {
        "timing_distributed_application": {
            "application_start_unixtime": 99.0,
            "application_end_unixtime": 200.0,
        }
    }
    document = RecordedReport()
    add_kernels_section(
        document,
        {"selection": "fast,dft_image=gpu", "trace": str(trace)},
        return_dict,
        {"hogbom": "fast", "fft": "ref", "dft_image": "gpu"},
    )
    ((sentence,),) = document.arguments("text")
    assert sentence == (
        "The implementations that the run selected for its kernels: fast for 1, ref for 1, "
        "gpu for 1."
    )
    selection, calls = (args[0] for args in document.arguments("table"))
    assert selection.loc["dft_image", "selected"] == "gpu"
    assert selection.loc["hogbom", "selected"] == "fast"
    assert selection.loc["fft", "selected"] == "ref"
    gpu = calls.xs("gpu", level="path").iloc[0]
    assert (gpu["calls"], gpu["wall (s)"]) == (1, 2.0)
    routed = calls.xs("routed", level="path").iloc[0]
    assert (routed["reason"], routed["CPU path"], routed["calls"]) == ("fill", "I", 2)

    document = RecordedReport()
    add_kernels_section(document, "fast", return_dict)
    (note,) = document.arguments("note")
    assert "the kernel trace was not set" in note[0]
    document = RecordedReport()
    add_kernels_section(document, None, return_dict)
    assert document.arguments("text") == [
        ("The reference implementation of every kernel ran.",)
    ]


def test_processing_section_of_a_run_of_several_graphs():
    """A run of many graphs has a table of them, the first and the last ones; the task
    stream shows the model updates, one task at the end of a graph."""
    start = 1.75e9
    graphs = [
        {
            "stage": f"graph {number}",
            "timing_node_tasks": pd.DataFrame(
                {"T_image_cube_task": [1.0, 2.0, 6.0 + number]}
            ),
            "timing_model_update": pd.DataFrame({"T_model_update_node_task": [0.25]}),
            "compute_start_unixtime": start + 0.1 * number,
            "compute_end_unixtime": start + 0.1 * number + 0.09,
            "T_compute": 0.09,
        }
        for number in range(24)
    ]
    graphs[-1] = {
        "stage": "restoration",
        "timing_finalization": pd.DataFrame({"T_image_cube_task": [0.5]}),
        "compute_start_unixtime": start + 2.4,
        "compute_end_unixtime": start + 3.0,
        "T_compute": 0.6,
    }
    return_dict = _return_dict(monitored=False)
    return_dict["timing_graphs"] = graphs
    return_dict["timing_distributed_application"]["application_start_unixtime"] = (
        start - 2.0
    )
    document = RecordedReport()
    add_processing_section(document, return_dict, PHASES)
    ((table, caption),) = (
        (args[0], options["caption"])
        for name, args, options in document.calls
        if name == "table" and options.get("caption", "").startswith("The graphs")
    )
    assert "the first and last 10 of 24" in caption
    assert list(table.index) == [
        *(f"graph {number}" for number in (*range(10), *range(14, 23))),
        "restoration",
    ]
    np.testing.assert_allclose(table["start"].iloc[[0, 1, -1]], [2.0, 2.1, 4.4])
    np.testing.assert_allclose(table["wall time"].iloc[[0, -1]], [0.09, 0.6])
    assert list(table["node tasks"].iloc[[0, -1]]) == [3, 1]
    np.testing.assert_allclose(table["median task"].iloc[[0, -1]], [2.0, 0.5])
    np.testing.assert_allclose(table["longest task"].iloc[[0, 1, -1]], [6.0, 7.0, 0.5])
    np.testing.assert_allclose(table["model update"].iloc[[0, -1]], [0.25, np.nan])
    (figure,) = (
        figure
        for figure, name, _ in document.arguments("figure")
        if name == "task_stream"
    )
    assert any("model updates (5.75 s)" in text for text in figure_texts(figure))
    plt.close("all")


def test_report_time_is_added_after_the_run():
    from astroviper.distributed_applications.reports.report import add_report_time

    document = RecordedReport()
    document.started = 0.0
    add_report_time(document, {"timing_distributed_application": {"T_total": 4.0}})
    assert ("subsection", ("This report",), {}) in document.calls
    (text,) = document.arguments("text")
    # true for a report made later too: no duration of the call is claimed
    assert text[0].endswith("after the application's TOTAL of 4.0 s.")


def test_processing_section_of_one_task(tmp_path):
    """Few tasks have no time distribution that is drawn, and a phase in which no task
    spent time is named below the figure of the others."""
    return_dict = _return_dict(n_tasks=1, monitored=False)
    return_dict["timing_node_tasks"]["T_auto_mask"] = 0.0
    document = RecordedReport()
    add_processing_section(
        document,
        return_dict,
        PHASES,
        node_task_timing_phases=[
            ("NODE I/O", None, [("load", "T_load"), ("write", "T_write")]),
            ("AUTO MASK", "T_auto_mask", []),
        ],
    )
    captions = {name: caption for _, name, caption in document.arguments("figure")}
    assert captions == {
        "task_stream": None,
        "task_steps": "Steps in which no task spent time: Auto mask.",
    }
    ((sentences,),) = document.arguments("text")
    assert sentences.endswith("Its node task worked 2 s.")
    plt.close("all")


@pytest.mark.parametrize("n_tasks, is_folded", [(3, True), (4, False)])
def test_the_figures_of_a_few_tasks_are_in_a_fold(n_tasks, is_folded):
    document = RecordedReport()
    add_processing_section(
        document, _return_dict(n_tasks=n_tasks, monitored=False), PHASES
    )
    fold = ("fold", ("The figures of the processing",), {"in_pdf": False})
    assert (fold in document.calls) == is_folded
    if is_folded:
        subsection = ("subsection", ("Task stream",), {})
        assert document.calls.index(fold) == document.calls.index(subsection) - 1
    plt.close("all")


def test_check_against_the_schema():
    """What differs from the schema is no message for most readers: it is in a fold, with
    what it means."""
    document = RecordedReport()
    add_schema_check(document, [], "The image")
    assert document.calls == [
        ("text", ("The image conforms to its XRADIO schema.",), {})
    ]
    document = RecordedReport()
    add_schema_check(document, ["an issue"] * 3, "The image", "It is complete.")
    assert [name for name, *_ in document.calls] == ["fold", "text", "preformatted"]
    ((text,),) = document.arguments("text")
    assert text == (
        "The image differs from its XRADIO schema at 3 places. It is complete."
    )


def test_processing_section_without_messages():
    """The numbers of the task stream come as a message of the logger. A program that
    switched these messages off gets no empty block."""
    import logging

    document = RecordedReport()
    logging.disable(logging.INFO)
    try:
        add_processing_section(document, _return_dict(monitored=False), PHASES)
    finally:
        logging.disable(logging.NOTSET)
    assert "task_stream" in [name for _, name, _ in document.arguments("figure")]
    assert ("The numbers of the task stream",) not in document.arguments("fold")
    plt.close("all")


def test_processing_section_of_tasks_shorter_than_two_samples(tmp_path):
    """Tasks shorter than two sample intervals of the monitor give the
    wall-clock figures no line: they are left out with the reason."""
    return_dict = _return_dict()
    frame = return_dict["timing_node_tasks"]
    frame["sample_interval_seconds"] = 2.0
    frame["start_unixtime"] = 1.75e9
    path = str(tmp_path / "r.html")
    with Report("t", "html", path) as document:
        add_processing_section(document, return_dict, PHASES)
    text = (tmp_path / "r.html").read_text()
    assert "Cluster CPU, memory and I/O: plot_cluster_resource_usage: the tasks" in text
    assert "less than two sample intervals of the resource monitor (2 s)" in text
    assert (tmp_path / "r_files" / "figures" / "03_single_tasks_cpu.png").exists()


def test_captured_takes_the_notes_of_a_quieter_logger():
    """A run whose logger is set to WARNING still gives the report the INFO
    notes of the plot functions, and the logger and its handlers keep their
    levels."""
    import logging

    import toolviper.utils.logger as logger

    target = logger.get_logger()
    level = target.level
    handler_levels = [handler.level for handler in target.handlers]
    target.setLevel(logging.WARNING)
    try:

        def plot():
            logger.info("plot: too few samples; skipping.")

        assert captured(plot) == (None, "plot: too few samples; skipping.")
        assert target.level == logging.WARNING
        assert [handler.level for handler in target.handlers] == handler_levels
    finally:
        target.setLevel(level)
