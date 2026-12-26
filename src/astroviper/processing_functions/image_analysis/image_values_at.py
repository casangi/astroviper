"""Values of images between the centres of their pixels."""

from functools import cache

import numpy as np
from scipy.interpolate import make_interp_spline

_SPLINE_ORDER = 5
# Pixels along each axis that give a value. Those at the ends of this window have 2e-4 of
# the weight of the nearest one.
_WINDOW_PIXELS = 17


def image_values_at(images, l, m, places):  # noqa: E741
    """Interpolate images with splines of the order 5 through the pixels around each place.

    Parameters
    ----------
    images : numpy.ndarray, [..., n_l, n_m]
        Images with the same pixels, at least 6 along each axis. Fine structure makes the
        values between the pixels less exact: those of a Gaussian with a width (FWHM) of 3,
        4 and 6 pixels have errors of up to 3e-3, 3e-4 and 1e-5 of its peak.
    l, m : numpy.ndarray, [n_l], [n_m]
        Coordinates of the pixels, evenly spaced.
    places : numpy.ndarray, [n_place, 2]
        ``l`` and ``m`` of the places.

    Returns
    -------
    numpy.ndarray, [n_place, ...] float64
        For each place the values of the images, and NaN for a place that is more than half
        a pixel outside of the centres of the pixels.
    """
    first = np.array([l[0], m[0]])
    size = np.array([len(l), len(m)])
    pixel = (np.reshape(places, (-1, 2)) - first) / ([l[1], m[1]] - first)
    is_inside = np.all((pixel >= -0.5) & (pixel <= size - 0.5), axis=1)
    values = np.full((len(pixel), *images.shape[:-2]), np.nan)
    n_window = np.minimum(size, _WINDOW_PIXELS)
    start = np.clip(
        np.round(pixel[is_inside]).astype(int) - n_window // 2, 0, size - n_window
    )
    weight_l, weight_m = (
        _splines_of_pixels(n)(position)
        for n, position in zip(n_window, (pixel[is_inside] - start).T, strict=True)
    )
    for i, place in enumerate(np.flatnonzero(is_inside)):
        rows, columns = (
            slice(at, at + n) for at, n in zip(start[i], n_window, strict=True)
        )
        # No matrix product here: OpenBLAS built with OpenMP returns wrong products when
        # threads of one process call it at once.
        values[place] = np.einsum(
            "i,...ij,j->...", weight_l[i], images[..., rows, columns], weight_m[i]
        )
    return values


@cache
def _splines_of_pixels(n_pixel):
    """One spline for each of ``n_pixel`` pixels, which is 1 there and 0 at the others: an
    interpolated value is the sum of these splines times the pixels."""
    return make_interp_spline(np.arange(n_pixel), np.eye(n_pixel), k=_SPLINE_ORDER)
