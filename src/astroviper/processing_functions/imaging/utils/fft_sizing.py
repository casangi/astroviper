"""Choose FFT-friendly (5-smooth) grid sizes.

The cost of an FFT depends strongly on the prime factorization of its length.
Sizes whose only prime factors are 2, 3 and 5 -- "5-smooth" or *regular*
numbers -- use the fast mixed-radix path in pocketfft (scipy / numpy) and FFTW,
whereas a large prime factor forces the slow Bluestein / Rader fallback.

Rounding a gridded image's padded size up to the next 5-smooth number therefore
makes the grid<->image FFTs faster for "unlucky" image sizes.  For example an
8192-pixel image padded by ``fft_padding=1.2`` gives ``9830 = 2 * 5 * 983`` with
983 prime; :func:`next_fft_friendly_size` rounds that up to ``10000 = 2**4 * 5**4``.
"""


def next_fft_friendly_size(target, even=False):
    """Return the smallest 5-smooth integer ``>= target``.

    A 5-smooth (regular) number factors as ``2**a * 3**b * 5**c`` -- it has no
    prime factor larger than 5.  These are the lengths for which pocketfft and
    FFTW use their fast mixed-radix transforms.

    Parameters
    ----------
    target : int
        Lower bound, e.g. ``ceil(image_size * fft_padding)``.
    even : bool, optional
        If ``True`` return the smallest *even* 5-smooth integer ``>= target``.
        Imaging grids are normally even so the phase centre falls on a pixel.
        Default ``False``.

    Returns
    -------
    int
        The smallest 5-smooth integer ``>= target`` (and even when requested).

    Examples
    --------
    >>> next_fft_friendly_size(9830)        # 2 * 5 * 983  ->  next regular number
    10000
    >>> next_fft_friendly_size(13500)       # already 2**2 * 3**3 * 5**3
    13500
    >>> next_fft_friendly_size(1001, even=True)
    1024
    """
    target = int(target)
    if target <= 0:
        return 1

    # Every even 5-smooth number is 2 * (a 5-smooth number), so the smallest
    # even one >= target is 2 * (smallest 5-smooth >= ceil(target / 2)).
    if even:
        return 2 * next_fft_friendly_size(-(-target // 2), even=False)

    from astroviper.processing_functions import fft

    return fft.next_fast_len(target, real=True)


def padded_grid_size(image_lm, fft_padding):
    """Padded uv-grid size for an ``(l, m)`` image, rounded to FFT-friendly sizes.

    Returns ``[n_u, n_v]`` where each axis is the smallest *even* 5-smooth size
    ``>= ceil(fft_padding * image_size)``, so the grid<->image FFTs in the
    gridder use a fast mixed-radix length instead of an "unlucky" size with a
    large prime factor.  The chosen size is logged at debug level.

    Parameters
    ----------
    image_lm : sequence of int
        ``[n_l, n_m]`` unpadded image dimensions.
    fft_padding : float
        Gridding/FFT padding factor (e.g. ``1.2``).

    Returns
    -------
    numpy.ndarray
        ``[n_u, n_v]`` int padded grid dimensions.
    """
    import numpy as np
    import toolviper.utils.logger as logger

    n_l, n_m = int(image_lm[0]), int(image_lm[1])
    raw_u = fft_padding * n_l
    raw_v = fft_padding * n_m
    n_u = next_fft_friendly_size(int(np.ceil(raw_u)), even=True)
    n_v = next_fft_friendly_size(int(np.ceil(raw_v)), even=True)
    logger.debug(
        f"Padded uv-grid size: image [{n_l}, {n_m}] * fft_padding {fft_padding} "
        f"= [{raw_u:.1f}, {raw_v:.1f}] -> FFT-friendly [{n_u}, {n_v}]"
    )
    return np.array([n_u, n_v], dtype=int)


def beam_reaches_image(img_xds, pointing_lm, beam_radius):
    """Which pointings have a beam that reaches an image.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image, or a window of it, as for :func:`beam_grid_size`.
    pointing_lm : numpy.ndarray, [..., 2]
        Direction cosines ``(l, m)`` in which the antennas point.
    beam_radius : float, rad
        Radius beyond which the beam is zero.

    Returns
    -------
    numpy.ndarray, [...] bool
        ``False`` also for a direction that is not finite.
    """
    import numpy as np

    n_pixels, cell, center = _pixels(img_xds)
    beyond = np.maximum(np.abs(pointing_lm - center) - 0.5 * n_pixels * cell, 0.0)
    return np.hypot(beyond[..., 0], beyond[..., 1]) < beam_radius


def beam_grid_size(img_xds, pointing_lm, beam_radius):
    """Size of the uv grid of a gridder that applies the beams of the antennas.

    The FFT repeats the beam of each pointing with the width of the grid as period. This
    width is chosen so that no copy reaches the image: it is at least half of the image,
    plus the distance of the farthest pointing from the centre of the image, plus the
    radius of the beam.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image, or a window of it, with the axes ``l`` and ``m`` in equal steps. Its centre
        is the pixel ``n // 2`` of each axis.
    pointing_lm : numpy.ndarray, [..., 2]
        Direction cosines ``(l, m)`` in which the antennas point. Those whose beam does not
        reach the image (:func:`beam_reaches_image`) do not count. Do not grid their
        visibilities: a copy of the beam could reach the image.
    beam_radius : float, rad
        Radius beyond which the beam is zero.

    Returns
    -------
    tuple of int
        ``(n_u, n_v)``, even sizes from :func:`next_fft_friendly_size`, at least the size of
        the image.
    """
    import numpy as np

    n_pixels, cell, center = _pixels(img_xds)
    reaches_image = beam_reaches_image(img_xds, pointing_lm, beam_radius)
    distance = np.abs(pointing_lm - center)[reaches_image]
    width = 0.5 * n_pixels * cell + distance.max(axis=0, initial=0.0) + beam_radius
    return tuple(
        next_fft_friendly_size(max(np.ceil(w / c), n), even=True)
        for w, c, n in zip(width, cell, n_pixels, strict=True)
    )


def _pixels(img_xds):
    """Number of pixels, their step and the centre of an image along ``l`` and ``m``,
    ``[2]`` each."""
    import numpy as np

    axes = [img_xds.l.values, img_xds.m.values]
    return (
        np.array([len(axis) for axis in axes]),
        np.array([abs(axis[1] - axis[0]) for axis in axes]),
        np.array([axis[len(axis) // 2] for axis in axes]),
    )
