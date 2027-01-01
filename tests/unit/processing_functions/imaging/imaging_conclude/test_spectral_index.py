"""The spectral index and the curvature against power laws whose Taylor terms are calculated
here from the equations of each channel of the data."""

import itertools

import numpy as np
import pytest
from scipy.constants import speed_of_light as SPEED_OF_LIGHT
from scipy.special import j1

from astroviper.processing_functions.imaging.imaging_conclude.spectral_index import (
    make_spectral_index,
    spectral_index_from_taylor_terms,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    normalization_at_restoring_beam,
    orthonormal_covariance,
    taylor_term_noise,
)
from tests.unit.processing_functions.imaging.normalization.test_taylor_normalization import (
    _normalization,
    _sums,
)

ARCMIN = np.pi / 180 / 60
REFERENCE_FREQUENCY = 3e9
N_CHANNELS = 16


def beam_of_a_dish(frequency, arcmin):
    """The primary beam of a dish of 25 m."""
    u = np.pi * 25 * frequency / SPEED_OF_LIGHT * max(arcmin, 1e-3) * ARCMIN
    return np.square(2 * j1(u) / u)


def of_band(frequency, name="frequency"):
    """The variable of the Taylor terms."""
    ratio = frequency / REFERENCE_FREQUENCY
    return ratio - 1 if name == "frequency" else np.log(ratio)


def power_law(frequency, alpha, beta=0.0):
    ratio = frequency / REFERENCE_FREQUENCY
    return ratio ** (alpha + beta * np.log(ratio))


def place(arcmin, n_terms, name, n_used=8):
    """What the image knows of a place at this distance from the pointing centre: ``L``, the
    weights and the mean frequencies of the image channels, 16 from 2 to 4 GHz. The last
    result is a function: the Taylor terms of a power law there.

    Each image channel has 8 channels of data, of which the lowest ``n_used`` have no
    flag."""
    edges = np.linspace(2e9, 4e9, 8 * N_CHANNELS + 1)
    frequency = ((edges[1:] + edges[:-1]) / 2).reshape(N_CHANNELS, 8)[:, :n_used]
    mean = frequency.mean(axis=1)
    order = np.arange(n_terms)[:, None]
    beam = beam_of_a_dish(mean, arcmin)
    weight = beam**2 / np.sum(beam**2)
    powers = of_band(mean, name) ** order
    factor = np.linalg.cholesky(np.einsum("tj,j,qj->tq", powers, weight, powers))

    # The gridder has the beam of an image channel. The data and the prediction of the model
    # have that of each of their channels: sum_j x_j^t g_j sum_c P_c (S_c - sum_q x_c^q T_q)
    # = 0.
    of_data = np.repeat(powers * beam, frequency.shape[1], axis=1)
    frequency = frequency.ravel()
    of_data = of_data * beam_of_a_dish(frequency, arcmin)
    equations = of_data @ (of_band(frequency, name) ** order).T

    def terms(alpha, beta):
        return np.linalg.solve(equations, of_data @ power_law(frequency, alpha, beta))

    return factor, weight, mean, terms


@pytest.mark.parametrize("name", ["frequency", "log_frequency"])
@pytest.mark.parametrize(
    "n_terms, alpha_limit, beta_limit",
    [(2, 4e-3, np.nan), (3, 2e-3, 8e-3), (4, 1e-3, 4e-3)],
)
def test_index_of_power_laws(n_terms, alpha_limit, beta_limit, name):
    """At the centre of the beam, at a half, a fifth and a twentieth of it. The differences are
    second order in the width of an image channel: there are none if it has one frequency."""
    limits = {8: (alpha_limit, beta_limit), 2: (6e-4, beta_limit), 1: (1e-9, 1e-9)}
    for arcmin, n_used in itertools.product((0.0, 7.1, 11.0, 15.0), limits):
        factor, weight, mean, terms = place(arcmin, n_terms, name, n_used)
        laws = list(itertools.product((-1.0, -0.7, 0.0, 0.4, 1.0), (0.0, -0.2)))
        if n_terms == 2:
            laws = [(alpha, beta) for alpha, beta in laws if beta == 0]
        if arcmin < 15:
            laws += [(-1.5, 0.0)]
        if n_used < 8:
            laws += [(-2.5, 0.0), (2.0, 0.0)]
        true_alpha, true_beta = np.transpose(laws)
        n_pixel = len(laws)
        # A primary beam in the terms does not change the index.
        of_laws = 0.3 * np.transpose([terms(*law) for law in laws])
        alpha, alpha_error, beta = spectral_index_from_taylor_terms(
            of_laws,
            np.broadcast_to(factor, (n_pixel, n_terms, n_terms)),
            np.broadcast_to(weight[:, None], (N_CHANNELS, n_pixel)),
            None,
            mean,
            REFERENCE_FREQUENCY,
            name,
        )
        limit_here, limit_of_beta = limits[n_used]
        np.testing.assert_allclose(alpha, true_alpha, atol=limit_here, rtol=0)
        np.testing.assert_array_equal(alpha_error, 0.0)
        if n_terms == 2:
            assert np.isnan(beta).all()
        else:
            np.testing.assert_allclose(beta, true_beta, atol=limit_of_beta, rtol=0)


@pytest.mark.parametrize("n_terms", [2, 3, 4])
def test_noise_makes_no_index_and_the_error_is_its_size(n_terms):
    """The noise of each image channel is drawn. The channels have other weights than those
    of their noise, so that the orthonormal terms are correlated."""
    rng = np.random.default_rng(n_terms)
    mean = np.linspace(2.05e9, 3.95e9, N_CHANNELS)
    beam = beam_of_a_dish(mean, 7.3)
    imaging_weight, variance = rng.uniform(1, 4, (2, N_CHANNELS))
    weight = imaging_weight * beam**2 / np.sum(imaging_weight * beam**2)
    powers = of_band(mean) ** np.arange(2 * n_terms - 1)[:, None]
    # r_t = sum_j x_j^t g_j w_j (dirty image of channel j) / sum_j w_j g_j^2
    to_moments = powers * beam * imaging_weight / np.sum(imaging_weight * beam**2)
    order = np.add.outer(range(n_terms), range(n_terms))
    curvature = (powers @ weight)[order]
    to_terms = np.linalg.solve(curvature, to_moments[:n_terms])
    noise_of_first_term = np.sqrt(np.sum(to_terms[0] ** 2 * variance))

    n_pixel = 20_000
    signal = np.repeat([0.0, 5.0, 7.0, 10.0, 20.0], n_pixel) * noise_of_first_term
    noise = rng.normal(size=(N_CHANNELS, len(signal))) * np.sqrt(variance)[:, None]
    of_law = np.linalg.solve(
        curvature, powers[:n_terms] @ (weight * power_law(mean, -0.7))
    )
    terms = to_terms @ noise + np.outer(of_law / of_law[0], signal)

    factor = np.linalg.cholesky(curvature)
    noise_moments = (powers * (beam * imaging_weight) ** 2) @ variance
    covariance = orthonormal_covariance(
        factor,
        noise_moments / noise_moments[0],
        np.sqrt(np.sum(to_moments[0] ** 2 * variance)),
    )
    shape = (len(signal), n_terms, n_terms)
    alpha, alpha_error, beta = spectral_index_from_taylor_terms(
        terms,
        np.broadcast_to(factor, shape),
        np.broadcast_to(weight[:, None], (N_CHANNELS, len(signal))),
        np.broadcast_to(covariance, shape),
        mean,
        REFERENCE_FREQUENCY,
        "frequency",
    )
    has_index = np.isfinite(alpha)
    is_bright = terms[0] > 5 * noise_of_first_term
    assert not has_index[~is_bright].any()
    # Of the bright ones a few of all kinds of noise look like no power law.
    assert np.count_nonzero(is_bright & ~has_index) <= 1e-3 * n_pixel
    np.testing.assert_array_equal(np.isfinite(beta), has_index & (n_terms > 2))
    of_level = np.reshape(has_index, (5, n_pixel))
    np.testing.assert_allclose(
        of_level.mean(axis=1), [0.0, 0.5, 0.977, 1.0, 1.0], atol=0.02
    )
    for level, tolerance in ((2, 0.1), (3, 0.05), (4, 0.03)):
        pixels = level * n_pixel + np.flatnonzero(of_level[level])
        error = alpha[pixels] + 0.7
        size = alpha_error[pixels]
        assert np.std(error / size) == pytest.approx(1, abs=tolerance)
        if level > 2:
            # In fainter sources the few largest errors make most of these sums.
            pooled = np.sqrt(np.mean(error**2) / np.mean(size**2))
            assert pooled == pytest.approx(1, abs=tolerance)


def test_places_without_an_index():
    """With one good Taylor term or none, and where the terms are those of no power law. Two
    good terms of three have an index without a curvature."""
    factor, weight, mean, terms = place(4.0, 3, "frequency")
    of_two, _, _, two_terms = place(4.0, 2, "frequency")
    factors = np.stack([factor] * 6)
    factors[0] = 0.0
    factors[1, 1:] = 0.0
    factors[2, 2] = 0.0
    values = np.stack([terms(-0.7, 0.0)] * 6)
    values[0] = 0.0
    values[1, 1:] = 0.0
    values[2] = [*two_terms(-0.7, 0.0), 0.0]
    values[3] *= -1.0
    # Negative in the lower half of the band.
    values[4] = [1.0, 6.0, 0.0]
    np.testing.assert_allclose(factors[2, :2, :2], of_two, rtol=1e-12)
    alpha, _, beta = spectral_index_from_taylor_terms(
        values.T,
        factors,
        np.broadcast_to(weight[:, None], (N_CHANNELS, 6)),
        None,
        mean,
        REFERENCE_FREQUENCY,
        "frequency",
    )
    nan = np.nan
    np.testing.assert_allclose(alpha, [nan, nan, -0.7, nan, nan, -0.7], atol=3e-3)
    np.testing.assert_allclose(beta, [nan, nan, nan, nan, nan, 0.0], atol=3e-3)


@pytest.mark.parametrize("name", ["frequency", "log_frequency"])
def test_images_of_the_index(name):
    """Every pixel has its own power law. The channels have the round beams and the weights
    of the sums; between the nodes the image has them from the raster. The data of a channel
    have another mean frequency than its middle."""
    sums = _sums(raster_step=2.5e-4)
    frequency = sums.frequency.values * (1.0 + 0.03 * (-1.0) ** np.arange(6))
    sums["FREQUENCY_SUM"] = sums.SUM_OF_WEIGHTS.sum("correlation") * frequency
    normalization = _normalization(sums, REFERENCE_FREQUENCY, 3, taylor_variable=name)
    l = np.linspace(-4.9e-4, 7.4e-4, 23)  # noqa: E741
    m = np.linspace(-2.4e-4, 7.4e-4, 31)
    distance = np.hypot(l[:, None], m)
    width = 1.6e-3 * 3e9 / sums.frequency.values
    beam = np.exp(-(distance**2) / (2 * width[:, None, None] ** 2))
    # The two parallel hands measure the total intensity.
    weight = (
        beam**2 * sums.SUM_OF_WEIGHTS.values[0, :, [0, 3]].sum(axis=0)[:, None, None]
    )
    powers = of_band(frequency, name) ** np.arange(3)[:, None]
    curvature = np.einsum("tj,jlm,qj->lmtq", powers, weight, powers)

    true_alpha = np.linspace(-1.5, 0.5, l.size)[:, None] + np.zeros(m.size)
    true_beta = np.linspace(-0.3, 0.2, m.size) + np.zeros((l.size, 1))
    law = power_law(frequency[:, None, None], true_alpha, true_beta)
    moments = np.einsum("tj,jlm,jlm->lmt", powers, weight, law)[..., None]
    terms = np.moveaxis(np.linalg.solve(curvature, moments)[..., 0], -1, 0)
    nodes = (axis.ravel() for axis in np.meshgrid(l, m, indexing="ij"))
    noise = taylor_term_noise(normalization, *nodes)[0].reshape(distance.shape)
    # From 1 to 1000 times the noise of term 0.
    flux = noise * np.geomspace(1, 1000, distance.size).reshape(distance.shape)
    terms *= flux / terms[0]
    n_terms = np.full(distance.shape, 3)
    n_terms[:, :4], n_terms[:, 4:8] = 1, 2

    images = make_spectral_index(terms, n_terms, l, m, normalization)
    alpha, alpha_error, beta = images
    is_bright = flux > 5 * noise
    np.testing.assert_array_equal(np.isfinite(alpha), is_bright & (n_terms > 1))
    np.testing.assert_array_equal(np.isfinite(alpha_error), np.isfinite(alpha))
    np.testing.assert_array_equal(np.isfinite(beta), is_bright & (n_terms > 2))
    np.testing.assert_allclose(
        alpha, np.where(alpha < 9, true_alpha, np.nan), atol=2e-3
    )
    np.testing.assert_allclose(beta, np.where(beta < 9, true_beta, np.nan), atol=5e-3)
    # The error goes with the noise over the flux density.
    ratio = (alpha_error * flux / noise)[np.isfinite(alpha)]
    assert 3 < ratio.min() < ratio.max() < 12

    # The same from terms with flat sky, with two threads and in single precision.
    primary_beam = beam[2]
    of_sky = (terms / primary_beam).astype(np.float32)
    again = make_spectral_index(of_sky, n_terms, l, m, normalization, primary_beam, 2)
    for image, expected in zip(again, images, strict=True):
        assert image.dtype == np.float32
        np.testing.assert_allclose(image, expected, rtol=1e-4, atol=1e-4)
    # With twice the noise fewer pixels have an index, with twice the error.
    powers = of_band(frequency, name) ** np.arange(5)[:, None]
    of_orders = powers @ normalization.CHANNEL_WEIGHT.values
    normalization = normalization_at_restoring_beam(
        normalization, [of_orders, 4.0 * of_orders]
    )
    more_noise = make_spectral_index(terms, n_terms, l, m, normalization)
    has_index = flux > 10 * noise
    np.testing.assert_array_equal(np.isfinite(more_noise[0]), has_index & (n_terms > 1))
    np.testing.assert_allclose(
        more_noise[1], np.where(has_index, 2 * alpha_error, np.nan), rtol=1e-6
    )
