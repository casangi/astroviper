"""The interface classes of the deconvolvers declare no deconvolver and implement nothing."""

import pytest

from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_base import (
    Deconvolver,
    DeconvolverPixels,
    DeconvolverTaylorTerms,
)


@pytest.mark.parametrize(
    "base, model_basis",
    [
        (Deconvolver, None),
        (DeconvolverPixels, "pixels"),
        (DeconvolverTaylorTerms, "taylor_terms"),
    ],
)
def test_the_bases_declare_no_deconvolver(base, model_basis):
    assert base.name is None
    assert base.model_basis == model_basis
    assert base.imaging_kinds == ()


@pytest.mark.parametrize(
    "base, method",
    [
        (Deconvolver, "prepare_restoration"),
        (DeconvolverPixels, "deconvolve"),
        (DeconvolverTaylorTerms, "deconvolve"),
        (DeconvolverTaylorTerms, "clean_plane"),
        (DeconvolverTaylorTerms, "window_size"),
    ],
)
def test_the_methods_of_the_bases_are_static_and_abstract(base, method):
    assert isinstance(base.__dict__[method], staticmethod)
    assert getattr(base, method).__isabstractmethod__


def test_the_deconvolvers_of_planes_restore_the_residual_itself():
    residual = object()
    assert DeconvolverPixels.prepare_restoration(residual, None) is residual
