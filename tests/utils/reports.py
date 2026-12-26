"""Helpers of the tests of the distributed applications' reports."""

import contextlib
import re
import xml.etree.ElementTree as ElementTree

from tests.utils.figures import text_problems


class RecordedReport:
    """Takes the calls of a section of a report, as a
    :class:`~astroviper.distributed_applications.reports.report.Report` does, and keeps them.

    Attributes
    ----------
    calls : list of (str, tuple, dict)
        The name of each method called, its positional and its other arguments.
    """

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.calls.append((name, args, kwargs))

    def figure(self, figure, name, caption=None):
        """Keep a figure, all texts of which must be readable."""
        assert text_problems(figure) == [], name
        self.calls.append(("figure", (figure, name, caption), {}))

    @contextlib.contextmanager
    def fold(self, title, in_pdf=False):
        """Keep the title of a fold, and after it the calls for what is in it."""
        self.calls.append(("fold", (title,), {"in_pdf": in_pdf}))
        yield

    def arguments(self, name):
        """The positional arguments of the calls of a method."""
        return [args for kind, args, _ in self.calls if kind == name]


def html_tables(path):
    """The tables of an HTML report.

    Parameters
    ----------
    path : str
        The HTML report.

    Returns
    -------
    list of dict of str to list of str
        The texts of the cells of each column by its name, with usual spaces.
    """
    with open(path, encoding="utf-8") as file:
        text = file.read().replace("\N{NO-BREAK SPACE}", " ")
    tables = re.findall(r"<table[^>]*>.*?</table>", text, flags=re.DOTALL)
    texts = [
        [[cell.text or "" for cell in row] for row in table.iter("tr")]
        for table in map(ElementTree.fromstring, tables)
    ]
    return [
        {name: [row[i] for row in rows] for i, name in enumerate(names)}
        for names, *rows in texts
    ]


def report_without_times(path):
    """The text of an HTML report without what changes from one making of it
    to the next.

    Parameters
    ----------
    path : str
        The HTML report.

    Returns
    -------
    str
        Its text, with the time it was made (in the line under its title) replaced by
        ``<time>`` and the paragraph of the time it took removed.
    """
    with open(path, encoding="utf-8") as file:
        text = file.read()
    text = re.sub(r"report made [0-9T:-]+\.", "report made <time>.", text)
    return re.sub(r"<p>Making this report took [^<]*</p>", "", text)
