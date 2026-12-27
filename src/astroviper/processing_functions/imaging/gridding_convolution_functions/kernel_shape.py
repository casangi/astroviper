"""The two shape parameters of a gridding kernel: aliasing error, tables, sampling.

A kernel module gives its transform, a table of shape parameters for the usual
supports and padding factors, and the optimizer for the others.
"""

from __future__ import annotations

import numpy as np


def aliasing_error(transform, x, n_alias=10):
    """The aliasing error of a kernel at image positions ``x``.

    The rms over the position of a visibility within a uv cell of the map
    error function (the gridded response of a unit visibility minus the
    ideal fringe, in units of the fringe) is

    .. math::

        \\epsilon(x) = \\sqrt{\\sum_{k \\ne 0} \\hat c(x - k)^2} \\, / \\,
        |\\hat c(x)|,

    the kernel's transform at the aliases of ``x`` (the periodic images of
    the FFT grid) over its transform at ``x``.

    Parameters
    ----------
    transform : callable
        The kernel's Fourier transform of an array of image coordinates.
    x : array_like
        Image coordinates in units of the padded image width.
    n_alias : int
        Aliases ``k = 1 .. n_alias`` on either side are summed.

    Returns
    -------
    numpy.ndarray
        float64, the shape of ``x``.
    """
    x = np.asarray(x, dtype=np.float64)
    k = np.arange(-n_alias, n_alias + 1)
    values = transform(np.add.outer(x, -k.astype(np.float64)))
    centre = values[..., n_alias]
    others = np.delete(values, n_alias, axis=-1)
    return np.sqrt(np.sum(others * others, axis=-1)) / np.abs(centre)


# the aliasing error the quadrature of the transform resolves
ALIASING_ERROR_FLOOR = 1e-12


def max_aliasing_error(kernel_transform, params, support, x):
    """The largest aliasing error of a kernel over the image positions ``x``.

    Parameters
    ----------
    kernel_transform : callable
        Fourier transform of the kernel, called as
        ``kernel_transform(positions, support, p1, p2)``, such as
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.gcf_exponential_semicircle.exponential_semicircle_transform`.
    params : sequence of float
        The two shape parameters ``(p1, p2)`` of the kernel, such as
        ``(beta, mu)``.
    support : int
        The support ``W``.
    x : array_like
        Image coordinates in units of the padded image width.

    Returns
    -------
    float
        The maximum over ``x`` of :func:`aliasing_error` (aliases
        ``k = 1 .. 10`` on either side).
    """
    p1, p2 = params

    def transform(pos):
        return kernel_transform(pos, support, p1, p2)

    return max(float(np.max(aliasing_error(transform, x))), ALIASING_ERROR_FLOOR)


def shape_parameters(support, x0, table, optimize, kernel_transform):
    """The shape parameters of a kernel and their largest aliasing error.

    Parameters
    ----------
    support : int
        Support of the kernel.
    x0 : float
        Half width of the image kept over the padded width, ``0.5 / fft_padding``.
    table : dict
        ``(support, fft_padding)`` to the two parameters.
    optimize : callable
        ``optimize(support, x0)``, for a pair that ``table`` does not hold; its
        two parameters are rounded to 4 decimals, as those of the table.
    kernel_transform : callable
        ``kernel_transform(x, support, p1, p2)``, the transform of the kernel.

    Returns
    -------
    tuple of float
        The two parameters and the largest aliasing error in ``|x| <= x0``.
    """
    support = int(support)
    key = (support, round(0.5 / x0, 6))
    if key in table:
        parameters = table[key]
    else:
        parameters = tuple(round(p, 4) for p in optimize(support, float(x0))[:2])
    x = np.linspace(0.0, x0, 129)
    return *parameters, max_aliasing_error(kernel_transform, parameters, support, x)


def table_positions(oversampling, support):
    """The positions of the entries of a kernel table, in units of the half width.

    Entry ``k`` is ``k / oversampling`` uv cells from the centre of the kernel,
    and the table runs to ``support // 2 + 1`` cells.
    """
    oversampling, support = int(oversampling), int(support)
    cells = np.arange(oversampling * (support // 2 + 1)) / oversampling
    return 2.0 * cells / support
