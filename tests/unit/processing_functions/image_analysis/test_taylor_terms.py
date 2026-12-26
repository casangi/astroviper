"""Unit tests for astroviper.processing_functions.image_analysis.taylor_terms.

The terms of a known sky are compared with a least-squares fit at each pixel, and the
noise with that of many images made from random numbers."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.image_analysis.taylor_terms import (
    channel_weights_of_moments,
    covariance_after_beam_division,
    error_of_the_spectral_index,
    known_sky_taylor_terms,
    spectral_index_of_terms,
    taylor_noise_covariance,
    taylor_variable,
)

NU0 = 3e9
FREQUENCY = np.array([2.1e9, 2.5e9, 2.9e9, 3.2e9, 3.6e9, 3.9e9])
X = FREQUENCY / NU0 - 1.0
SHAPE = (5, 7)
# Of two Stokes planes: the second one misses a channel.
WEIGHTS = np.array(
    [[2.0, 1.0], [3.0, 2.0], [0.5, 4.0], [4.0, 0.0], [1.0, 3.0], [2.0, 1.0]]
)
LIMIT = 0.3


def _beams():
    """``[n_frequency, n_l, n_m]``, narrower at the higher frequencies and below the limit
    of the primary beam in a part of the channels."""
    distance = np.hypot(np.arange(5)[:, None] - 1.0, np.arange(7) - 2.0)
    return 0.5 ** ((distance * FREQUENCY[:, None, None] / NU0 / 3.0) ** 2)


def _sky():
    """``[n_frequency, n_stokes, n_l, n_m]`` with three sources and an unknown pixel. The
    spectrum of the first source is a polynomial."""
    sky = np.zeros((len(X), 2, *SHAPE))
    sky[:, 0, 1, 2] = 1.0 - 0.7 * X
    sky[:, 0, 3, 5] = 0.4 * (FREQUENCY / NU0) ** 1.5
    sky[:, 1, 3, 5] = -0.1 * (FREQUENCY / NU0) ** -2.0
    sky[:, 1, 4, 0] = 0.2 * (FREQUENCY / NU0) ** 0.5
    sky[2, 0, 0, 6] = np.nan
    return sky


@pytest.mark.parametrize("n_terms", [1, 2, 3])
@pytest.mark.parametrize(
    "mode, apparent, approximation",
    [
        ("mvc", False, "local_beam_moments"),
        ("mvc", True, "channel_psf"),
        ("mfs", True, "local_beam_moments"),
        ("mfs", False, "local_beam_moments"),
    ],
)
def test_terms_of_a_known_sky(mode, apparent, approximation, n_terms):
    """The terms against a weighted least-squares fit at each pixel."""
    sky, beams = _sky(), _beams()
    terms = known_sky_taylor_terms(
        lambda channel: sky[channel],
        lambda channel, pixels: beams[(channel, *pixels)],
        FREQUENCY,
        WEIGHTS,
        reference_frequency=NU0,
        n_taylor_terms=n_terms,
        continuum_mode=mode,
        apparent=apparent,
        mvc_model_update_approximation=approximation,
        primary_beam_limit=LIMIT,
    )
    assert sorted(zip(*terms.pixels, strict=True)) == [(1, 2), (3, 5), (4, 0)]
    planes = np.array([terms.planes(term) for term in range(n_terms)])
    expected = np.zeros_like(planes)
    expected[..., 0, 6] = np.nan
    left = np.zeros((2, 3))
    powers = X[:, None] ** np.arange(n_terms)
    for number, (row, column) in enumerate(zip(*terms.pixels, strict=True)):
        beam = beams[:, row, column]
        for stokes in range(2):
            spectrum, weights = sky[:, stokes, row, column], WEIGHTS[:, stokes]
            if mode == "mfs" and apparent:
                spectrum = beam * spectrum
            elif mode == "mvc":
                clipped = np.where(beam > LIMIT, beam, 0.0)
                is_local = approximation == "local_beam_moments"
                weights = weights * (beam**2 if is_local else clipped)
            root = np.sqrt(weights)
            fit = np.linalg.lstsq(root[:, None] * powers, root * spectrum)[0]
            expected[:, stokes, row, column] = fit
            rest = weights * (spectrum - powers @ fit) ** 2
            left[stokes, number] = np.sqrt(rest.sum() / weights.sum())
    np.testing.assert_allclose(planes, expected, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(terms.remainder, left.max(axis=1), rtol=1e-5, atol=1e-7)
    if n_terms > 1 and not (mode == "mfs" and apparent):
        np.testing.assert_allclose(planes[:2, 0, 1, 2], [1.0, -0.7], rtol=1e-10)


def test_terms_that_cannot_be_fitted():
    arguments = {
        "reference_frequency": NU0,
        "n_taylor_terms": 2,
        "continuum_mode": "mfs",
    }
    sky, beams = _sky(), _beams()

    def terms(weights, **changed):
        return known_sky_taylor_terms(
            lambda channel: sky[channel],
            lambda channel, pixels: beams[(channel, *pixels)],
            FREQUENCY,
            weights,
            **{**arguments, **changed},
        )

    with pytest.raises(ValueError, match="'mvc' or 'mfs', not 'cube'"):
        terms(WEIGHTS, continuum_mode="cube")
    with pytest.raises(ValueError, match="2 Taylor terms need as many channels.*not 1"):
        terms(np.eye(len(X))[:, :2])


def test_weights_of_the_channels_from_the_point_spread_functions():
    """The weights have the moments that an image keeps; equal weights are found again."""
    weights = WEIGHTS[:, 0] / WEIGHTS[:, 0].sum()
    order = np.arange(3)
    moments = weights @ X[:, None] ** order
    found = channel_weights_of_moments(5.0 * moments, X)
    assert (found >= 0).all() and not np.allclose(found, weights)
    np.testing.assert_allclose(found @ X[:, None] ** order, moments, atol=1e-12)
    equal = np.full(len(X), 1.0 / len(X))
    np.testing.assert_allclose(
        channel_weights_of_moments(equal @ X[:, None] ** order, X), equal
    )
    np.testing.assert_allclose(channel_weights_of_moments([1.0], X), equal)


@pytest.mark.parametrize("mode", ["mvc", "mfs"])
def test_noise_of_the_terms_and_of_the_spectral_index(mode):
    """The calculated noise against that of 40,000 images of one source."""
    n_terms, n_images = 3, 40_000
    rng = np.random.default_rng(5)
    noise = np.array([3.0, 2.0, 2.5, 1.5, 4.0, 3.0]) * 1e-3
    weights = WEIGHTS[:, 0].copy()
    weights[1] = 0.0  # a channel without data, of which nothing is known
    beam = 0.5 ** ((0.9 * FREQUENCY / NU0) ** 2)
    powers = X[:, None] ** np.arange(n_terms)
    sky = powers @ [1.0, -0.8, 0.3]
    # The images of the channels at the place of the source.
    images = beam * sky + noise * rng.normal(size=(n_images, len(X)))
    if mode == "mvc":
        fit = np.linalg.pinv(np.sqrt(weights)[:, None] * beam[:, None] * powers)
        terms = (images * np.sqrt(weights)) @ fit.T
        noise[1] = np.nan
        covariance = taylor_noise_covariance(
            weights, noise, X, n_terms, np.stack([beam, beam], axis=1)
        )
        assert covariance.shape == (2, n_terms, n_terms)
        covariance = covariance[1]
    else:
        from astroviper.processing_functions.imaging.imaging_conclude.restore import (
            divide_taylor_polynomials,
        )

        fit = np.linalg.pinv(np.sqrt(weights)[:, None] * powers)
        dims = ("time", "taylor_term", "polarization", "l", "m")
        apparent = (images * np.sqrt(weights)) @ fit.T
        beam_terms = fit @ (np.sqrt(weights) * beam)
        terms = divide_taylor_polynomials(
            xr.DataArray(apparent.T[None, :, None, :, None], dims=dims),
            xr.DataArray(
                np.broadcast_to(
                    beam_terms[None, :, None, None, None], (1, n_terms, 1, n_images, 1)
                ),
                dims=dims,
            ),
            limit=0.1,
        ).values[0, :, 0, :, 0]
        terms = terms.T
        noise[1] = np.nan
        of_image = taylor_noise_covariance(weights, noise, X, n_terms)
        covariance = np.array(
            [
                [
                    covariance_after_beam_division(of_image, beam_terms, i, j)
                    for j in range(n_terms)
                ]
                for i in range(n_terms)
            ]
        )
    unit = np.sqrt(np.diag(covariance))
    measured = np.cov(terms.T) / unit / unit[:, None]
    np.testing.assert_allclose(measured, covariance / unit / unit[:, None], atol=0.03)
    x = X[weights > 0]
    error = error_of_the_spectral_index(terms.mean(axis=0), x, covariance)
    assert np.std(spectral_index_of_terms(terms.T, x)) == pytest.approx(error, rel=0.03)


@pytest.mark.parametrize("n_terms", [2, 3])
def test_spectral_index_of_a_power_law(n_terms):
    """The slope of the polynomial over the band is nearly the index of the power law to
    which it was fitted. The ratio of its terms 1 and 0 is not."""
    frequency = np.linspace(2.005e9, 3.995e9, 200)
    x = taylor_variable(frequency, NU0)
    fluxes = np.array([1.0, 1e-4])
    fit = np.polynomial.polynomial.polyfit(x, (frequency / NU0) ** -0.7, n_terms - 1)
    terms = fit[:, None] * fluxes
    assert fit[1] / fit[0] < -0.72
    found = spectral_index_of_terms(terms, x)
    np.testing.assert_allclose(found, -0.7, atol=0.006)
    straight = np.polyfit(np.log(frequency), np.log(np.polyval(fit[::-1], x)), 1)[0]
    np.testing.assert_allclose(found, straight, rtol=1e-9)
    # Below 0 at the end of the band.
    assert np.isnan(spectral_index_of_terms([1.0, -4.0], x))


def test_variable_of_the_terms():
    np.testing.assert_allclose(taylor_variable([1.5e9, 3e9, 6e9], 3e9), [-0.5, 0, 1])
