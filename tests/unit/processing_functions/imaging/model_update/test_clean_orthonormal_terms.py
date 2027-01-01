"""One run of a deconvolver on orthonormal terms, for a residual made by hand. What it finds is
tested with the whole model update (``test_update_taylor_sky.py``)."""

import numpy as np
import pytest

from astroviper.processing_functions.imaging.model_update import (
    clean_orthonormal_terms as module,
)
from astroviper.processing_functions.imaging.model_update.deconvolve import (
    validate_deconvolve_params,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    MODEL_UPDATE_CONTINUE,
    MODEL_UPDATE_DIVERGENCE,
    MODEL_UPDATE_THRESHOLD_PER_CYCLE,
)
from tests.unit.processing_functions.imaging.model_update.test_update_taylor_sky import (
    SHAPE,
    SOURCES,
    I,
    functions,
    functions_of_a_cross,
    image,
)

PARAMS = validate_deconvolve_params({}, input_checked=True)


@pytest.mark.parametrize("deconvolver, n_terms", [("mtmfs", 3), ("hogbom", 1)])
def test_the_residual_can_stay_as_it_is(deconvolver, n_terms):
    """The components are the same, and the residual at a component tells its size."""
    img_xds, _, factor = image(n_terms)
    before = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0, :, I]
    psf, mask = functions(2 * n_terms - 1), np.ones(SHAPE, dtype=bool)
    found = []
    for update_residual in (True, False):
        residual = before.copy()
        results, pixels, components = module.clean_orthonormal_terms(
            deconvolver,
            residual,
            psf,
            factor,
            mask,
            1000,
            0.01,
            PARAMS,
            update_residual=update_residual,
        )
        assert np.array_equal(residual, before) != update_residual
        found.append((results["iterations_performed"], pixels, components))
    np.testing.assert_equal(*found)
    n_iter, pixels, components = found[0]
    assert n_iter == results["n_point_components"] > results["n_scale_components"] == 0
    assert pixels.tolist() == sorted(
        np.ravel_multi_index(pixel, SHAPE) for pixel, _ in SOURCES
    )
    at_components = before.reshape(n_terms, -1)[:, pixels].T
    np.testing.assert_allclose(components, at_components, atol=0.02)


@pytest.mark.parametrize("diverges", [False, True])
def test_only_a_run_that_diverges_needs_a_history(diverges, monkeypatch):
    """It is made again with one, which tells the best iteration. The result is the same as
    with a history from the start."""
    psf = functions_of_a_cross() if diverges else functions(5)
    img_xds, _, factor = image(psf=psf)
    before = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0, :, I]
    if diverges:
        sign = (-1.0) ** np.indices((9, SHAPE[1])).sum(axis=0)
        before[0, -9:] = np.random.default_rng(4).uniform(0.1, 0.12, sign.shape) * sign
    run, asked, found = module._run, [], []

    def note_the_history(*args, **options):
        asked.append(args[7]["record_iteration_history"])
        return run(*args, **options)

    monkeypatch.setattr(module, "_run", note_the_history)
    for with_history in (False, True):
        residual = before.copy()
        results, *components = module.clean_orthonormal_terms(
            "mtmfs",
            residual,
            psf,
            factor,
            np.ones(SHAPE, dtype=bool),
            1000,
            0.01,
            {**PARAMS, "record_iteration_history": with_history},
        )
        has_history = [name in results for name in module.HISTORY_OF_TERMS]
        assert has_history == [with_history] * len(has_history)
        n_iter = results["iterations_performed"]
        found.append((residual, results["stop_code"], n_iter, *components))
    np.testing.assert_equal(*found)
    assert n_iter == len(results["iteration_peak_residual"]) > 0
    if diverges:
        assert results["stop_code"] == MODEL_UPDATE_DIVERGENCE
        assert asked == [False, True, False, True, True]
    else:
        assert asked == [False, True]


def test_what_needs_no_run(monkeypatch):
    """No iterations, a value in the mask that is not a number, and a residual below the
    level. The first two end the update of the plane."""
    monkeypatch.setitem(DECONVOLVERS, "mtmfs", None)
    _, _, factor = image()
    mask = np.ones(SHAPE, dtype=bool)
    for value, max_iter, code in (
        (1.0, 0, MODEL_UPDATE_CONTINUE),
        (np.nan, 9, MODEL_UPDATE_CONTINUE),
        (0.1, 9, MODEL_UPDATE_THRESHOLD_PER_CYCLE),
    ):
        residual = np.zeros((3, *SHAPE))
        residual[1, 4, 5] = value
        results, pixels, components = module.clean_orthonormal_terms(
            "mtmfs",
            residual,
            functions(5),
            factor,
            mask,
            max_iter,
            0.5,
            {**PARAMS, "record_iteration_history": True},
        )
        assert results["stop_code"] == code
        assert results["iterations_performed"] == results["n_point_components"] == 0
        assert all(len(results[name]) == 0 for name in module.HISTORY_OF_TERMS)
        assert len(pixels) == 0 and components.shape == (0, 3)
