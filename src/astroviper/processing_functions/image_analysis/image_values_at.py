"""Values of images between the centres of their pixels."""

from functools import cache

import numpy as np
from scipy.interpolate import make_interp_spline

_SPLINE_ORDER = 5
# Pixels along each axis that give a value. Those at the ends of this window have 2e-4 of
# the weight of the nearest one.
_WINDOW_PIXELS = 17
_PLACES_AT_A_TIME = 1024


def image_values_at(images, l, m, places):  # noqa: E741
    """Interpolate images with splines of the order 5 through the pixels around each place.

    Parameters
    ----------
    images : numpy.ndarray, [..., n_l, n_m]
        Images with the same pixels, at least 6 along each axis. Fine structure makes the
        values between the pixels less exact: those of a Gaussian with a width (FWHM) of 3,
        4 and 6 pixels have errors of up to 3e-3, 3e-4 and 1e-5 of its peak. From 5 pixels
        on they are below 1e-4.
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
    nearest = np.clip(np.round(pixel[is_inside]).astype(int), 0, size - 1)
    for number in np.ndindex(images.shape[:-2]):
        found = image_derivatives_at(images[number], pixel[is_inside], 0, nearest)
        values[(is_inside, *number)] = found[:, 0, 0]
    return values


def image_derivatives_at(
    image, places, n_derivative=0, nearest=None, is_zero_outside=False
):
    """Values and derivatives of one image, with the splines of :func:`image_values_at`.

    The slopes of a Gaussian with a width (FWHM) of 3, 4 and 5 pixels have errors of up to
    3e-3, 4e-4 and 6e-5 of its peak for each pixel.

    Parameters
    ----------
    image : numpy.ndarray, [n_l, n_m]
        At least 6 pixels along each axis.
    places : numpy.ndarray, [n_place, 2]
        Places along ``l`` and ``m`` in pixels. A whole number is the centre of this pixel.
    n_derivative : int, optional
        The highest derivative along each axis.
    nearest : numpy.ndarray of int, [n_place, 2], optional
        The pixels in the middle of the windows. By default these are the nearest ones, and
        the values jump a little between two pixels, where the window changes. So for the
        difference between two places that are close to each other give the same window to
        both.
    is_zero_outside : bool, optional
        By default the windows end with the image, and the splines go on beyond its last
        pixels. If this is true, the image goes on with zeros, and the windows with it.

    Returns
    -------
    numpy.ndarray, [n_place, n_derivative + 1, n_derivative + 1] float64
        For each place the derivatives of the image, that of the order ``i`` along ``l`` and
        ``j`` along ``m`` at ``[..., i, j]``, for a step of one pixel. They are 0 for a place
        whose nearest pixel is outside of the image, or with ``is_zero_outside`` the whole
        window.
    """
    size = np.array(image.shape)
    n_window = np.minimum(size, _WINDOW_PIXELS)
    if nearest is None:
        nearest = np.round(places).astype(int)
    found = np.zeros((len(places), n_derivative + 1, n_derivative + 1))
    margin = n_window // 2 if is_zero_outside else 0
    is_inside = np.all((nearest >= -margin) & (nearest < size + margin), axis=1)
    is_inside = np.flatnonzero(is_inside)
    for first in range(0, len(is_inside), _PLACES_AT_A_TIME):
        here = is_inside[first : first + _PLACES_AT_A_TIME]
        start = nearest[here] - n_window // 2
        if not is_zero_outside:
            start = np.clip(start, 0, size - n_window)
        weight_l, weight_m = (
            np.stack(
                [_splines_of_pixels(n, i)(at) for i in range(n_derivative + 1)], axis=1
            )
            for n, at in zip(n_window, (places[here] - start).T, strict=True)
        )
        rows, columns = (
            at[:, None] + np.arange(n) for at, n in zip(start.T, n_window, strict=True)
        )
        if is_zero_outside:
            weight_l *= ((rows >= 0) & (rows < size[0]))[:, None]
            weight_m *= ((columns >= 0) & (columns < size[1]))[:, None]
            rows, columns = rows.clip(0, size[0] - 1), columns.clip(0, size[1] - 1)
        window = image[rows[:, :, None], columns[:, None, :]].astype(np.float64)
        # No matrix product here: OpenBLAS built with OpenMP returns wrong products when
        # threads of one process call it at once.
        of_rows = np.einsum("nil,nlm->nim", weight_l, window)
        found[here] = np.einsum("nim,njm->nij", of_rows, weight_m)
    return found


def pixels_of_place(places, nearest):
    """The pixels that are together what is at a place between them, for
    :func:`image_values_at`.

    An image that is moved by a part of a pixel is the sum of the images that are moved by
    whole pixels, times these numbers. So a source between the pixels has the response of
    these pixels.

    Parameters
    ----------
    places : numpy.ndarray, [n_place, 2]
        Places along ``l`` and ``m`` in pixels.
    nearest : numpy.ndarray of int, [n_place, 2]
        The pixels in the middle of the windows, as for :func:`image_derivatives_at`.

    Returns
    -------
    first : numpy.ndarray of int, [n_place, 2]
        The first of the pixels of each place along ``l`` and ``m``.
    of_l, of_m : numpy.ndarray, [n_place, 17]
        A pixel has the product of its two numbers.
    """
    first = nearest - _WINDOW_PIXELS // 2
    of_l, of_m = (_splines_of_pixels(_WINDOW_PIXELS)(at) for at in (places - first).T)
    return first, of_l, of_m


@cache
def _splines_of_pixels(n_pixel, n_derivative=0):
    """One spline for each of ``n_pixel`` pixels, which is 1 there and 0 at the others: an
    interpolated value is the sum of these splines times the pixels. With ``n_derivative``
    the derivatives of these splines."""
    splines = make_interp_spline(np.arange(n_pixel), np.eye(n_pixel), k=_SPLINE_ORDER)
    return splines.derivative(n_derivative) if n_derivative else splines
