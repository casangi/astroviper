"""Each deconvolver hands every argument of deconvolve to the function that runs it."""

import pytest

from astroviper.processing_functions.imaging.model_update import deconvolve
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs import (
    deconvolver_mtmfs,
)


@pytest.mark.parametrize(
    "name, function",
    [
        ("hogbom", "hogbom_clean"),
        ("hogbom_many_threads", "hogbom_clean_many_threads"),
        ("asp", "asp_clean"),
    ],
)
@pytest.mark.parametrize("input_checked", [False, True])
def test_pixel_deconvolvers_pass_every_argument_by_keyword(
    monkeypatch, name, function, input_checked
):
    calls = []
    monkeypatch.setattr(
        deconvolve, function, lambda **kwargs: calls.append(kwargs) or "results"
    )
    arguments = {
        "residual_cube": object(),
        "psf_cube": object(),
        "model_cube": object(),
        "deconvolve_params": {"gain": 0.2},
        "processing_function_threads": 7,
        "mask_cube": object(),
        "n_planes_at_once": object(),
        "kernels": object(),
    }
    results = DECONVOLVERS[name].deconvolve(**arguments, input_checked=input_checked)
    assert results == "results"
    assert calls == [{**arguments, "input_checked": input_checked}]


@pytest.mark.parametrize("input_checked", [False, True])
def test_mtmfs_passes_every_argument_to_the_continuum_adapter(
    monkeypatch, input_checked
):
    calls = []
    monkeypatch.setattr(
        deconvolver_mtmfs,
        "model_update_native_mtmfs",
        lambda *args, **kwargs: calls.append((args, kwargs)) or "results",
    )
    arguments = tuple(object() for _ in range(8))
    results = DECONVOLVERS["mtmfs"].deconvolve(*arguments, input_checked=input_checked)
    assert results == "results"
    assert calls == [(arguments, {"input_checked": input_checked})]
