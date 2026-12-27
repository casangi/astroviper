"""Helpers of the tests of the distributed applications' reports."""

import re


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
