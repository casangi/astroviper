"""Each deconvolver hands every argument of deconvolve to the function that runs it, and
the limit of the planes and the mask of a model update reach the kernel."""

import numpy as np
import pytest

from astroviper.processing_functions.imaging.imager_continuum_single_field import (
    ImagerContinuumSingleField,
)
from astroviper.processing_functions.imaging.imager_cube_single_field import (
    ImagerCubeSingleField,
)
from astroviper.processing_functions.imaging.model_update import deconvolve
from astroviper.processing_functions.imaging.model_update.deconvolvers import (
    aspclean,
    hogbom,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs import (
    deconvolver_mtmfs,
)
from tests.unit.processing_functions.imaging.model_update.deconvolvers.test_deconvolver_bytes import (
    image_and_params,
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


@pytest.mark.parametrize("continuum", [False, True], ids=["cube", "continuum"])
@pytest.mark.parametrize("name, module", [("hogbom", hogbom), ("asp", aspclean)])
def test_the_limit_of_the_planes_and_the_mask_reach_the_kernel(
    monkeypatch, name, module, continuum
):
    clean_cube, calls = module.clean_cube, []

    def recorder(**arguments):
        calls.append(arguments)
        return clean_cube(**arguments)

    monkeypatch.setattr(module, "clean_cube", recorder)
    kind = "mtmfs" if continuum else name
    image, params, _ = image_and_params(kind, (48, 54), widths=(0.5, 0.5))
    imager = ImagerCubeSingleField
    if continuum:
        imager = ImagerContinuumSingleField
        image = image.isel(taylor_term=slice(0, 1), psf_taylor_order=slice(0, 1))
        params = {k: params[k] for k in ("max_iter", "gain", "threshold")}
    imager.model_update(image, name, params, 2, n_planes_at_once=3)
    ((arguments,),) = (calls,)
    assert arguments["n_planes_at_once"] == 3
    mask = arguments["mask" if name == "asp" else "mask_cube"]
    assert mask.dtype == bool
    if not continuum:  # not a copy: an image of bools is a quarter of the model
        assert np.shares_memory(mask, image["MASK"].values)
