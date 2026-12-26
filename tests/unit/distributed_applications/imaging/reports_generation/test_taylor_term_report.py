"""The sections of the Taylor terms, where a run cannot tell a spectral index. The sections of
a run that can are tested with its report (``test_image_continuum_single_field_report.py``)."""

from types import SimpleNamespace

import numpy as np
import pytest

from astroviper.distributed_applications.imaging.reports_generation.taylor_images import (
    SpectralIndex,
)
from astroviper.distributed_applications.imaging.reports_generation.taylor_term_report import (
    add_spectral_index,
    spectral_index_rows,
)
from tests.utils.reports import RecordedReport


def _images(mode="mvc", corrected=False, has_own_noise=False, **index):
    """The images of a run with an index of 0.5 at all pixels, in 3 of 4 channels."""
    has_weight = np.array([True, False, True, True])
    index = {
        "value": np.full((8, 8), -0.5),
        "error": np.full((8, 8), 0.1),
        "why_unknown": "",
        "is_of_sky": True,
        **index,
    }
    return SimpleNamespace(
        spectral_index=SpectralIndex(**index),
        noise_model=SimpleNamespace(
            channels=SimpleNamespace(continuum_mode=mode, has_weight=has_weight)
        ),
        corrected=corrected,
        has_own_noise=lambda term: has_own_noise,
    )


def test_a_run_without_a_spectral_index():
    """The reason stands in the section, and in the summary that it is not known."""
    images = _images(why_unknown="The channels lie too close together.")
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
    images = _images()
    for sources in (None, SimpleNamespace(places=np.zeros((0, 2), dtype=int))):
        document = RecordedReport()
        add_spectral_index(document, images, sources)
        assert document.arguments("note") == [("No source was found.",)]
        assert spectral_index_rows(images, sources) == []
    assert spectral_index_rows(SimpleNamespace(spectral_index=None), sources) == []


@pytest.mark.parametrize(
    "options, told, not_told, in_summary",
    [
        ({}, "at the frequencies of the 3 channels.", "primary beam (", ""),
        (
            {"mode": "mfs"},
            "divided by the polynomial of the primary beam",
            "restoring beam is larger",
            "",
        ),
        (
            {"mode": "mfs", "is_of_sky": False},
            "did not keep its polynomial (primary_beam_taylor)",
            "quotient of two",
            ", of the sky times the primary beam",
        ),
        (
            {"mode": "mfs", "corrected": True, "has_own_noise": True},
            "more Taylor terms make it smaller",
            "divided by the polynomial of the primary beam",
            "",
        ),
    ],
)
def test_what_the_spectral_index_is(options, told, not_told, in_summary):
    """Of the sky, or of the sky times the primary beam; and what its error leaves out."""
    images = _images(**options)
    document = RecordedReport()
    add_spectral_index(document, images, None)
    ((text,),) = document.arguments("text")
    assert told in text and not_told not in text
    sources = SimpleNamespace(places=np.array([[3, 4]]))
    ((_, value),) = spectral_index_rows(images, sources)
    assert value == f"\N{MINUS SIGN}0.50 \N{PLUS-MINUS SIGN} 0.10{in_summary}"
