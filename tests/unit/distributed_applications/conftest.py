"""Shared fixtures of the tests of the distributed applications.

Each figure of each report that a test makes must be readable: none of its texts is cut, and
none overlaps another one (:func:`tests.utils.figures.text_problems`). Nor may a section of a
report fail: the report only notes it and goes on. A test that makes a report with such a
figure or note fails at its end.

Only the standard library and pytest are imported at module level, as in
``tests/unit/conftest.py``.
"""

import functools

import pytest

_PROBLEMS = []
_TEXTS = {}


@pytest.fixture(scope="session", autouse=True)
def _figures_of_reports_are_checked():
    from astroviper.distributed_applications.reports.report import Report
    from tests.utils.figures import figure_texts, text_problems

    add_figure, add_note = Report.figure, Report.note

    @functools.wraps(add_figure)
    def figure(self, figure, name, caption=None):
        _PROBLEMS.extend(f"{name}: {problem}" for problem in text_problems(figure))
        _TEXTS[name] = figure_texts(figure)
        return add_figure(self, figure, name, caption)

    @functools.wraps(add_note)
    def note(self, text):
        if "could not be" in text:
            _PROBLEMS.append(text)
        return add_note(self, text)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Report, "figure", figure)
        patch.setattr(Report, "note", note)
        yield


@pytest.fixture(autouse=True)
def _reports_are_complete(_figures_of_reports_are_checked):
    yield
    problems = _PROBLEMS.copy()
    _PROBLEMS.clear()
    _TEXTS.clear()
    assert problems == []


@pytest.fixture
def report_figures(_reports_are_complete):
    """The figures of the reports of a test in their order: ``{name: texts}`` with the title,
    the text under it, the explanation and the entries of the legend
    (:func:`tests.utils.figures.figure_texts`)."""
    return _TEXTS


@pytest.fixture
def pdf_pages(monkeypatch):
    """The pages of the PDF files that a test writes, as figures of matplotlib."""
    from matplotlib.backends.backend_pdf import PdfPages

    pages, save = [], PdfPages.savefig

    def record(self, page, **options):
        pages.append(page)
        save(self, page, **options)

    monkeypatch.setattr(PdfPages, "savefig", record)
    return pages
