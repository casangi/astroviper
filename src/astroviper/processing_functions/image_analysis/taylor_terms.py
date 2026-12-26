"""The Taylor terms of a continuum image: those of a known sky, and the noise of the terms
and of the spectral index.

Continuum imaging describes the spectrum of the sky at each pixel by a polynomial,

    I(nu) = sum_t I_t x**t    with    x = (nu - nu_0) / nu_0,

and the reference frequency ``nu_0``: ``I_0`` is the brightness at ``nu_0``, and ``I_1 /
I_0`` the spectral index of the polynomial there. The deconvolution fits the terms to all
channels by least squares. The terms of a perfect image are therefore those of the
polynomial that is nearest to the spectrum at the frequencies of the channels, not the
derivatives of the spectrum at ``nu_0``, and the index of a power law is nearest to the
slope of the polynomial over the band (:func:`spectral_index_of_terms`).

The weights of this fit depend on the imager, with the sum ``w`` of the imaging weights of
a channel and its primary beam ``A``:

- MVC images each channel by itself and minimizes the error of the visibilities, ``w A**2
  (I - sum_t I_t x**t)**2`` at a pixel (``mvc_model_update_approximation =
  "local_beam_moments"``;
  :mod:`~astroviper.processing_functions.imaging.residual_update.mvc_taylor_normal_equations`).
  Its other approximation ``"channel_psf"`` has the weights ``w A`` in the channels whose
  primary beam is above the limit.
- MFS images all channels on one uv grid. Its terms are those of the apparent sky ``A I``,
  with the weights ``w``; the restore divides them by the polynomial of the primary beam.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

# The least weight of a channel at a pixel, as a part of that in the centre of the primary
# beam: a pixel in the null of all channels still has a fit.
_LEAST_WEIGHT = 1e-12
# So many pixels are solved for at a time.
_PIXELS_AT_A_TIME = 100_000


def taylor_variable(frequency, reference_frequency):
    """The variable ``x = (nu - nu_0) / nu_0`` of the Taylor terms.

    Parameters
    ----------
    frequency : array_like
        ``nu`` in Hz.
    reference_frequency : float
        ``nu_0`` in Hz.

    Returns
    -------
    numpy.ndarray
    """
    frequency = np.asarray(frequency, dtype=np.float64)
    return (frequency - reference_frequency) / reference_frequency


def _hankel(moments):
    """The matrices ``[..., n, n]`` whose elements ``(i, j)`` are the moments of the order
    ``i + j`` of ``moments [..., 2 n - 1]``."""
    order = np.arange((moments.shape[-1] + 1) // 2)
    return moments[..., order[:, None] + order]


# --------------------------------------------------------------------------------------
# The terms of a known sky
# --------------------------------------------------------------------------------------


class SkyTaylorTerms(NamedTuple):
    """The Taylor terms of a sky, kept at the pixels with flux only.

    Attributes
    ----------
    pixels : tuple of numpy.ndarray
        The pixels ``(l, m)`` that are not 0 in all channels and Stokes planes.
    values : numpy.ndarray, [n_taylor_terms, n_stokes, n_pixels]
        The terms there, in the unit of the sky.
    is_known : numpy.ndarray of bool, [n_l, n_m]
        False where the sky is not known (NaN).
    remainder : numpy.ndarray, [n_stokes]
        The rms over the channels of what the polynomial leaves of the spectrum, at the
        pixel where it is largest.
    """

    pixels: tuple
    values: np.ndarray
    is_known: np.ndarray
    remainder: np.ndarray

    def planes(self, taylor_term):
        """The image ``[n_stokes, n_l, n_m]`` of a term, NaN where the sky is not known.

        Parameters
        ----------
        taylor_term : int
        """
        planes = np.zeros((self.values.shape[1], *self.is_known.shape))
        planes[:, ~self.is_known] = np.nan
        planes[(slice(None), *self.pixels)] = self.values[taylor_term]
        return planes


def known_sky_taylor_terms(
    known_sky_of,
    primary_beam_at,
    frequency,
    weights,
    *,
    reference_frequency,
    n_taylor_terms,
    continuum_mode,
    apparent=False,
    mvc_model_update_approximation="local_beam_moments",
    primary_beam_limit=0.2,
):
    """The Taylor terms that a perfect continuum image of a known sky has.

    They are the weighted least-squares fit of the polynomial to the spectrum of each
    pixel at the frequencies of the channels, with the weights of the imager (see the text
    of the module).

    Parameters
    ----------
    known_sky_of : callable
        ``known_sky_of(channel)`` gives the sky at the frequency of a channel, an array
        ``[n_stokes, n_l, n_m]`` in Jy/pixel, NaN where it is not known. It is called twice
        for each channel, which is alone in memory.
    primary_beam_at : callable
        ``primary_beam_at(channel, pixels)`` gives the primary beam of a channel at
        ``pixels``, a tuple of the numbers along ``l`` and those along ``m``.
    frequency : array_like, [n_frequency]
        Of the channels in Hz.
    weights : array_like, [n_frequency, n_stokes]
        Sums of the imaging weights of the channels, in any unit.
    reference_frequency : float
        In Hz.
    n_taylor_terms : int
    continuum_mode : {"mvc", "mfs"}
    apparent : bool, optional
        Give the terms that describe the image without the correction for the primary beam.
        For ``"mfs"`` these are the terms of the sky times the primary beam. For ``"mvc"``
        this changes nothing: the image without the correction is the terms of the sky
        times one primary beam.
    mvc_model_update_approximation : {"local_beam_moments", "channel_psf"}, optional
        That of the run, for ``"mvc"``.
    primary_beam_limit : float, optional
        That of the run, for ``"channel_psf"``.

    Returns
    -------
    SkyTaylorTerms

    Raises
    ------
    ValueError
        If ``continuum_mode`` is unknown, or if a Stokes plane has fewer channels with a
        weight than Taylor terms.
    """
    if continuum_mode not in ("mvc", "mfs"):
        raise ValueError(
            f"continuum_mode must be 'mvc' or 'mfs', not {continuum_mode!r}."
        )
    weights = np.asarray(weights, dtype=np.float64)
    n_with_weight = np.count_nonzero(weights > 0, axis=0)
    if np.any(n_with_weight < n_taylor_terms):
        raise ValueError(
            f"{n_taylor_terms} Taylor terms need as many channels with a weight, not "
            f"{int(n_with_weight.min())}."
        )
    x = taylor_variable(frequency, reference_frequency)
    # The powers of x / scale are at most 1, and the equations well-conditioned.
    scale = np.abs(x).max() or 1.0
    powers = (x[:, None] / scale) ** np.arange(2 * n_taylor_terms - 1)

    is_known, has_flux = True, False
    for channel in range(len(x)):
        planes = known_sky_of(channel)
        is_known = is_known & np.isfinite(planes).all(axis=0)
        has_flux = has_flux | (np.nan_to_num(planes) != 0).any(axis=0)
    pixels = np.nonzero(has_flux & is_known)
    shape = (weights.shape[1], len(pixels[0]))
    moments = np.zeros((2 * n_taylor_terms - 1, *shape))
    projections = np.zeros((n_taylor_terms, *shape))
    squares = np.zeros(shape)
    for channel in range(len(x)):
        spectrum = known_sky_of(channel)[(slice(None), *pixels)].astype(np.float64)
        weight = weights[channel, :, None]
        if continuum_mode == "mvc" or apparent:
            level = np.nan_to_num(primary_beam_at(channel, pixels))
            if continuum_mode == "mfs":
                spectrum *= level
            elif mvc_model_update_approximation == "local_beam_moments":
                weight = weight * np.maximum(level**2, _LEAST_WEIGHT)
            else:
                level = np.where(level > primary_beam_limit, level, 0.0)
                weight = weight * np.maximum(level, _LEAST_WEIGHT)
        weight = np.broadcast_to(weight, shape)
        for order, power in enumerate(powers[channel]):
            moments[order] += power * weight
            if order < n_taylor_terms:
                projections[order] += power * weight * spectrum
        squares += weight * spectrum**2

    values = np.empty_like(projections)
    for start in range(0, shape[1], _PIXELS_AT_A_TIME):
        some = (..., slice(start, start + _PIXELS_AT_A_TIME))
        values[some] = np.moveaxis(
            np.linalg.solve(
                _hankel(np.moveaxis(moments[some], 0, -1)),
                np.moveaxis(projections[some], 0, -1)[..., None],
            )[..., 0],
            -1,
            0,
        )
    left = np.maximum(squares - np.sum(values * projections, axis=0), 0.0)
    remainder = np.sqrt(np.max(left / moments[0], axis=1, initial=0.0))
    values /= scale ** np.arange(n_taylor_terms)[:, None, None]
    return SkyTaylorTerms(pixels, values, is_known, remainder)


def channel_weights_of_moments(moments, x):
    """Weights of the channels that have given moments, and are else as equal as possible.

    An image keeps the sums ``sum_nu w x**k / sum_nu w`` as the central pixels of its point
    spread functions of the Taylor orders ``k``, but not the weights of the channels.

    Parameters
    ----------
    moments : array_like, [n_orders]
        The central values of the point spread functions, from the order 0 on.
    x : array_like, [n_frequency]
        Of the channels (:func:`taylor_variable`).

    Returns
    -------
    numpy.ndarray, [n_frequency]
        Weights that are not negative, with the sum 1 but for the rounding.
    """
    x = np.asarray(x, dtype=np.float64)
    moments = np.asarray(moments, dtype=np.float64)
    scale = np.abs(x).max() or 1.0
    order = np.arange(len(moments))
    powers = (x / scale) ** order[:, None]
    equal = np.full(len(x), 1.0 / len(x))
    wanted = moments / moments[0] / scale**order
    # Of all solutions lstsq gives the smallest one: the least change of equal weights.
    change = np.linalg.lstsq(powers, wanted - powers @ equal, rcond=None)[0]
    return np.maximum(equal + change, 0.0)


# --------------------------------------------------------------------------------------
# The noise of the terms and of the spectral index
# --------------------------------------------------------------------------------------


def taylor_noise_covariance(weights, noise, x, n_taylor_terms, primary_beam=None):
    """The covariance of the noise of the Taylor terms of an image.

    Parameters
    ----------
    weights : array_like, [n_frequency]
        Sums ``w`` of the imaging weights of the channels, in any unit.
    noise : array_like, [n_frequency]
        Noise of the image of each channel in Jy/beam, before a correction for the primary
        beam. A channel without a weight does not count.
    x : array_like, [n_frequency]
        Of the channels (:func:`taylor_variable`).
    n_taylor_terms : int
    primary_beam : array_like, [n_frequency, ...], optional
        The primary beams ``A`` of the channels at some places. The terms are then those of
        the sky that MVC fits there with the weights ``w A**2``. Without it they are those
        that the weights ``w`` give, whose noise is the same at all places: the terms of an
        MFS image that is not corrected for the primary beam, and those of an MVC image in
        the centre of the primary beam.

    Returns
    -------
    numpy.ndarray, [..., n_taylor_terms, n_taylor_terms]
        In (Jy/beam)**2. The root of the diagonal is the noise of each term.
    """
    x = np.asarray(x, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    used = weights > 0
    x, weights = x[used], weights[used]
    noise = np.asarray(noise, dtype=np.float64)[used]
    level = np.ones(len(x))
    if primary_beam is not None:
        level = np.asarray(primary_beam, dtype=np.float64)[used]
    scale = np.abs(x).max() or 1.0
    powers = (x / scale) ** np.arange(2 * n_taylor_terms - 1)[:, None]

    def matrix(of_channels):
        """``sum_nu of_channels A**2 x**(i + j)``."""
        moments = np.tensordot(powers * of_channels, level**2, axes=1)
        return _hankel(np.moveaxis(moments, 0, -1))

    inverse = np.linalg.inv(matrix(weights))
    covariance = inverse @ matrix((weights * noise) ** 2) @ inverse
    order = np.arange(n_taylor_terms)
    return covariance / scale ** (order[:, None] + order)


def covariance_after_beam_division(covariance, primary_beam_taylor, term, other):
    """The covariance of two Taylor terms that were divided by the polynomial of the
    primary beam.

    The restore of an MFS image divides its terms ``J_t`` by the terms ``A_t`` of the
    primary beam
    (:func:`~astroviper.processing_functions.imaging.imaging_conclude.restore.divide_taylor_polynomials`),
    so that a term of the sky holds the noise of all terms ``J`` up to it.

    Parameters
    ----------
    covariance : array_like, [n_taylor_terms, n_taylor_terms]
        Of the terms ``J_t``, the same at all places
        (:func:`taylor_noise_covariance`).
    primary_beam_taylor : numpy.ndarray, [n_taylor_terms, ...]
        The terms ``A_t`` at some places.
    term, other : int
        The two terms; the variance of a term is the covariance with itself.

    Returns
    -------
    numpy.ndarray, [...]
        In the unit of ``covariance``.
    """
    beam = np.asarray(primary_beam_taylor)
    # The terms of 1 / A: I_t is the sum of inverse[t - s] J_s.
    inverse = [1.0 / beam[0]]
    for order in range(1, max(term, other) + 1):
        product = sum(beam[k] * inverse[order - k] for k in range(1, order + 1))
        inverse.append(-product / beam[0])
    covariance = np.asarray(covariance)
    result = np.zeros(beam.shape[1:])
    for s in range(term + 1):
        for v in range(other + 1):
            result += covariance[s, v] * inverse[term - s] * inverse[other - v]
    return result


def spectral_index_of_terms(terms, x):
    """The spectral index of the polynomial of the Taylor terms over the band of an image:
    the slope of the straight line through the logarithm of its brightness against that of
    the frequency, at the frequencies of the channels.

    The ratio ``I_1 / I_0`` is the slope at the reference frequency alone, where a
    polynomial with few terms is farther from a power law than in the mean over the band.
    For an index of -0.7 between 2 and 4 GHz and three terms it is -0.74, and this slope is
    -0.70.

    Parameters
    ----------
    terms : array_like, [n_taylor_terms, ...]
        The terms at some places.
    x : array_like, [n_frequency]
        Of the channels (:func:`taylor_variable`), at least two different ones.

    Returns
    -------
    numpy.ndarray, [...] float64
        NaN where the polynomial is not above 0 at the frequency of a channel.
    """
    index = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        for weight, brightness, _ in _brightness_of_the_channels(terms, x):
            index = index + weight * np.log(brightness)
    return index


def error_of_the_spectral_index(terms, x, covariance):
    """The noise of the spectral index of Taylor terms (:func:`spectral_index_of_terms`).

    Parameters
    ----------
    terms, x
        As for :func:`spectral_index_of_terms`.
    covariance : array_like, [n_taylor_terms, n_taylor_terms] or with the places, too
        Of the noise of the terms, the same at all places or at each of them.

    Returns
    -------
    numpy.ndarray, [...]
        One standard deviation, for a noise that is much smaller than the brightness.
    """
    # The change of the index with each term.
    change = np.zeros(np.shape(terms))
    with np.errstate(divide="ignore", invalid="ignore"):
        for weight, brightness, powers in _brightness_of_the_channels(terms, x):
            for order, power in enumerate(powers):
                change[order] += weight * power / brightness
    orders = range(len(change))
    variance = sum(
        change[i] * change[j] * np.asarray(covariance[i][j])
        for i in orders
        for j in orders
    )
    return np.sqrt(variance)


def _brightness_of_the_channels(terms, x):
    """For each channel: the weight of the logarithm of its brightness in the slope of the
    straight line, the brightness (NaN if it is not above 0), and the powers of ``x`` that
    multiply the ``terms`` in it."""
    x = np.asarray(x, dtype=np.float64)
    weights = np.log1p(x) - np.log1p(x).mean()
    weights /= np.sum(weights**2)
    for weight, powers in zip(
        weights, x[:, None] ** np.arange(len(terms)), strict=True
    ):
        brightness = sum(
            power * np.asarray(term, dtype=np.float64)
            for power, term in zip(powers, terms, strict=True)
        )
        yield weight, np.where(brightness > 0.0, brightness, np.nan), powers
