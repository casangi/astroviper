"""The sections of the Taylor terms, where a run cannot tell a spectral index. The sections of
a run that can are tested with its report (``test_image_continuum_single_field_report.py``)."""

from types import SimpleNamespace

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.taylor_term_report import (
    add_spectral_index,
    spectral_index_rows,
)
from tests.utils.reports import RecordedReport


def test_a_run_without_a_spectral_index():
    """The reason stands in the section, and in the summary that it is not known."""
    index = SimpleNamespace(
        why_unknown="The channels lie too close together.",
        columns=lambda places: {"spectral index": ["not known"] * len(places)},
    )
    images = SimpleNamespace(spectral_index=index)
    sources = SimpleNamespace(places=np.array([[3, 4], [5, 6]]))
    document = RecordedReport()
    add_spectral_index(document, images, sources)
    assert document.arguments("note") == [("The channels lie too close together.",)]
    assert document.arguments("figure") == []
    assert spectral_index_rows(images, sources) == [
        (
            "Spectral index of the brightest source",
            "not known: its error is too large",
        )
    ]


def test_an_image_without_sources():
    images = SimpleNamespace(spectral_index=SimpleNamespace(why_unknown=""))
    for sources in (None, SimpleNamespace(places=np.zeros((0, 2), dtype=int))):
        document = RecordedReport()
        add_spectral_index(document, images, sources)
        assert document.arguments("note") == [("No source was found.",)]
        assert spectral_index_rows(images, sources) == []
    assert spectral_index_rows(SimpleNamespace(spectral_index=None), sources) == []
