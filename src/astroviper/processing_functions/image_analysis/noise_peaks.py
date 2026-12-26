"""How far above its rms the noise of an image can rise somewhere: the test that tells a
source, or an error of an image, from a peak of the noise."""

from __future__ import annotations

import numpy as np

# The chance that noise alone has one place above the limit, in all planes together.
CHANCE_OF_A_PEAK = 0.01
# The least limit, in units of the noise. In a small image the noise itself is known only
# to some per cent, and it is not exactly Gaussian.
LEAST_LIMIT = 5.0


def expected_noise_peaks(times_noise, n_pixels, beam_width, is_length=False):
    """The number of places of an image at which noise alone is expected to be above a
    multiple of its rms.

    The noise of an image is correlated: its value at two places has the correlation of the
    beam at their distance, for natural weights exactly that of the point spread function.
    For a Gaussian beam of the widths ``a`` and ``b`` the slope of the noise then has the
    variance ``8 ln 2 / (a b)``, and the number of the peaks in the area ``A`` above ``u``
    times the rms is, for ``u`` well above 1 (Adler 1981, "The Geometry of Random Fields";
    Worsley 1994 for the length of a vector),

    - for the absolute value of a plane ``2 (A / a b) 8 ln 2 (2 pi)^(-3/2) u exp(-u^2 / 2)``;
    - for the length of the vector of two planes with the same noise, such as Q and U,
      ``(A / a b) (8 ln 2 / 2 pi) (u^2 - 1) exp(-u^2 / 2)``.

    A beam of less than about 4 pixels has fewer peaks on the grid of the pixels: there are
    never more than pixels above ``u``, ``n erfc(u / sqrt 2)`` or ``n exp(-u^2 / 2)``.

    Parameters
    ----------
    times_noise : float or numpy.ndarray
        The multiple ``u`` of the noise; for a length that of the noise of one of its two
        planes.
    n_pixels : array_like
        The number of the pixels of each plane.
    beam_width : array_like
        The full width at half maximum of the beam of each plane in pixels, the geometric
        mean of the major and the minor axis. NaN where it is not known: there only the
        number of the pixels counts.
    is_length : bool, optional
        Whether the values are lengths of vectors of two planes.

    Returns
    -------
    float or numpy.ndarray
        In all planes together, with the shape of ``times_noise``.
    """
    from scipy.special import erfc

    n_pixels, beam_width = (
        np.ravel(values).astype(np.float64)
        for values in np.broadcast_arrays(n_pixels, beam_width)
    )
    # No beam: as if each pixel had a noise of its own.
    width = np.where(beam_width > 0, beam_width, 1.0)
    curvature = 8.0 * np.log(2.0) * n_pixels / width**2
    u = np.asarray(times_noise, dtype=np.float64)[..., np.newaxis]
    density = np.exp(-0.5 * u**2)
    if is_length:
        peaks = curvature / (2.0 * np.pi) * (u**2 - 1.0) * density
        pixels = n_pixels * density
    else:
        peaks = 2.0 * curvature * (2.0 * np.pi) ** -1.5 * u * density
        pixels = n_pixels * erfc(u / np.sqrt(2.0))
    return np.minimum(peaks, pixels).sum(axis=-1)[()]


def typical_noise_of_a_block(block, beam_width, n_planes=1):
    """The multiple of the noise that the largest value of a block of pixels has if the
    image holds nothing but noise: an image that is drawn by the value farthest from zero of
    each block shows its noise as this multiple.

    The number of the places above ``u`` in a square of the side ``b`` is that of
    :func:`expected_noise_peaks` and that at its edges, ``2 b sqrt(8 ln 2) / w exp(-u^2 / 2)
    / (2 pi)`` for each sign (Worsley et al. 1996, "A unified statistical approach").
    Against images of noise it is right to 5 % for blocks of at least one beam, and at most
    15 % too large for smaller ones.

    Parameters
    ----------
    block : int
        The pixels of a block along each axis.
    beam_width : float
        As for :func:`expected_noise_peaks`; NaN if it is not known: each pixel then has a
        noise of its own.
    n_planes : int, optional
        Of so many planes with noises of their own a block has the largest value.

    Returns
    -------
    float
        The median over many blocks, without the sign.
    """
    from scipy.optimize import brentq
    from scipy.special import erfc

    slope = np.sqrt(8.0 * np.log(2.0)) / beam_width if beam_width > 0 else np.inf

    def without_a_place(u):
        """The logarithm of the chance that a block has no place above ``u``."""
        of_a_pixel = np.log1p(-erfc(u / np.sqrt(2.0)))
        density = 2.0 * np.exp(-0.5 * u**2)
        more = density * (
            (block * slope) ** 2 * (2.0 * np.pi) ** -1.5 * u
            + 2.0 * block * slope / (2.0 * np.pi)
        )
        return n_planes * max(of_a_pixel - more, block**2 * of_a_pixel)

    return float(brentq(lambda u: without_a_place(u) + np.log(2.0), 1e-3, 30.0))


def limit_of_noise(n_pixels, beam_width, is_length=False, chance=CHANCE_OF_A_PEAK):
    """The multiple of the noise that noise alone passes anywhere in some planes only with
    a small chance: what is above it is no noise.

    It grows slowly with the number of the pixels: with a beam of 5 pixels it is 5.2 for one
    plane of 256 x 256 pixels, 6.3 for one of 5400 x 5400 and 6.6 for 64 of 2048 x 2048.

    Parameters
    ----------
    n_pixels, beam_width, is_length
        As for :func:`expected_noise_peaks`.
    chance : float, optional
        The number of places that is expected above the limit, which is small, so that it is
        the chance to have one.

    Returns
    -------
    float
        At least :data:`LEAST_LIMIT`.
    """
    from scipy.optimize import brentq

    def too_many(times_noise):
        return (
            expected_noise_peaks(times_noise, n_pixels, beam_width, is_length) - chance
        )

    if not too_many(LEAST_LIMIT) > 0:
        return LEAST_LIMIT
    # No image has noise above 30 times its rms: exp(-450).
    return float(brentq(too_many, LEAST_LIMIT, 30.0, xtol=1e-6))
