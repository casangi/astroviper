"""The Taylor terms that an image has of a known sky. That the imaging cycles end there is
tested in ``test_imaging_conclude_continuum_wide_field.py``."""

import numpy as np
import pytest

from astroviper.processing_functions.imaging.normalization import taylor_terms_of_sky
from tests.unit.processing_functions.imaging.normalization.test_taylor_normalization import (
    BAND,
    REFERENCE_FREQUENCY,
    _normalization,
    _sums,
)


def _sums_and_normalization(
    n_terms, applies_beam=False, channels=slice(None), **options
):
    """Sums as a setup makes them, and what is made of them."""
    sums = _sums(**options).isel(frequency=channels)
    normalization = _normalization(sums, REFERENCE_FREQUENCY, n_terms, applies_beam)
    return sums.assign_attrs(taylor_terms={"n_power": 0}), normalization


def _nodes(sums):
    """The coordinates of the nodes, one after the other."""
    nodes = np.meshgrid(sums.l_raster, sums.m_raster, indexing="ij")
    return (axis.ravel() for axis in nodes)


@pytest.mark.parametrize("n_terms, applies_beam", [(2, False), (3, True), (4, False)])
def test_terms_of_any_spectrum_solve_the_equations(n_terms, applies_beam, monkeypatch):
    """At the nodes, where the matrices follow from the sums without splines. The flux
    densities of the channels are random numbers, so that no polynomial has them."""
    monkeypatch.setattr(taylor_terms_of_sky, "_BLOCK_PIXELS", 7)
    sums, normalization = _sums_and_normalization(n_terms, applies_beam, basis="linear")
    l, m = _nodes(sums)  # noqa: E741
    flux = np.random.default_rng(3).normal(size=(len(l), len(BAND), 4))
    found = taylor_terms_of_sky.taylor_terms_of_sky(flux, l, m, sums, normalization)

    divide = np.linalg.inv(sums.to_correlations) / sums.SUM_OF_WEIGHTS.values[0].sum(0)
    matrix = np.einsum("pc,jcqlm->jpqlm", divide, sums.WEIGHT_MATRIX_SUM.values[0]).real
    if not applies_beam:
        weight = sums.SUM_OF_WEIGHTS.values[0, :, 0]
        matrix = matrix * (
            matrix[:, :1, :1] / (weight / weight.sum())[:, None, None, None, None]
        )
    matrix = matrix.reshape(*matrix.shape[:3], -1)
    powers = (BAND / REFERENCE_FREQUENCY - 1.0) ** np.arange(n_terms)[:, None]
    equations = np.einsum("tj,qj,jabp->ptaqb", powers, powers, matrix)
    right_side = np.einsum("tj,jabp,pjb->pta", powers, matrix, flux)
    size = 4 * n_terms
    expected = np.linalg.solve(
        equations.reshape(-1, size, size), right_side.reshape(-1, size, 1)
    )
    np.testing.assert_allclose(found, expected.reshape(found.shape), rtol=1e-5)


def test_polynomials_have_their_own_terms():
    """At any place. A term that is left out is 0, and where the beams end there is none."""
    sums, normalization = _sums_and_normalization(3, raster_step=1.5e-3)
    rng = np.random.default_rng(4)
    l = rng.uniform(sums.l_raster[0], sums.l_raster[-1], 200)  # noqa: E741
    m = rng.uniform(sums.m_raster[0], sums.m_raster[-1], 200)
    x = BAND / REFERENCE_FREQUENCY - 1.0
    sky = rng.normal(size=(200, 3, 4))
    flux = np.einsum("tj,pts->pjs", x ** np.arange(3)[:, None], sky)
    found = taylor_terms_of_sky.taylor_terms_of_sky(flux, l, m, sums, normalization)
    near = np.hypot(l, m) < 4e-3
    np.testing.assert_allclose(found[near], sky[near], atol=1e-9)

    # With two channels there are two terms.
    sums, normalization = _sums_and_normalization(
        3, channels=[0, 5], raster_step=1.5e-3
    )
    found = taylor_terms_of_sky.taylor_terms_of_sky(
        flux[near][:, [0, 5]], l[near], m[near], sums, normalization
    )
    line = (flux[near][:, 5] - flux[near][:, 0]) / (x[5] - x[0])
    np.testing.assert_allclose(found[:, 1], line, atol=1e-9)
    np.testing.assert_allclose(found[:, 0], flux[near][:, 0] - x[0] * line, atol=1e-9)
    np.testing.assert_array_equal(found[:, 2], 0.0)

    # The beam of the highest channel ends before the corner.
    sums, normalization = _sums_and_normalization(
        1, True, channels=[5], raster_step=1.5e-3
    )
    corner = sums.l_raster.values[-1:], sums.m_raster.values[-1:]
    found = taylor_terms_of_sky.taylor_terms_of_sky(
        flux[:1, [5]], *corner, sums, normalization
    )
    assert np.isnan(found).all()


def test_other_channels_are_refused():
    sums, normalization = _sums_and_normalization(3)
    with pytest.raises(ValueError, match=r"flux must have the shape \(2, 6, 4\)"):
        taylor_terms_of_sky.taylor_terms_of_sky(
            np.zeros((2, 5, 4)), np.zeros(2), np.zeros(2), sums, normalization
        )


def test_local_polynomial_of_a_known_sky_and_its_index():
    """Off-axis polarized sources on a sky with an exact power law of index one."""
    sums, norm = _sums_and_normalization(3, raster_step=1.5e-3)
    labels = list("UVIQ")
    known = np.zeros((4, 3, 2))
    known[:, 0, 0] = [0.2, -0.1, 2.0, 0.04]
    known[:, 2, 1] = [-0.04, 0.02, 1.0, 0.3]
    known[:, 1, 1] = np.nan
    ll, mm = np.array([-0.001, 0, 0.002]), np.array([0.002, -0.001])
    sky = taylor_terms_of_sky.known_sky_terms(
        lambda channel: known * (BAND[channel] / REFERENCE_FREQUENCY),
        lambda pixels: (ll[pixels[0]], mm[pixels[1]]),
        labels,
        np.array([1.0, 1.1]),
        sums,
        norm,
    )
    for k in range(2):
        np.testing.assert_allclose(sky.planes(k), known, atol=1e-10)
    np.testing.assert_allclose(sky.values[2], 0.0, atol=1e-10)
    np.testing.assert_allclose(sky.remainder, 0.0, atol=1e-10)
    found = taylor_terms_of_sky.known_sky_index(
        sky.values[:, 2], norm, ll[sky.pixels[0]], mm[sky.pixels[1]]
    )
    np.testing.assert_allclose(found, 1.0, atol=1.0e-5)
