"""Helpers of the tests of the distributed applications' reports."""

import re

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

    def arguments(self, name):
        """The positional arguments of the calls of a method."""
        return [args for kind, args, _ in self.calls if kind == name]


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
        Its text, with the time it was made (in its subtitle) replaced by
        ``<time>`` and the paragraph of the time it took removed.
    """
    with open(path, encoding="utf-8") as file:
        text = file.read()
    text = re.sub(r"report made [0-9T:-]+\.", "report made <time>.", text)
    return re.sub(r"<p>Making this report took [^<]*</p>", "", text)
