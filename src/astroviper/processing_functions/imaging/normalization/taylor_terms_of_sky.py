"""The Taylor terms that a continuum image with beam models has of a known sky.

They are what its restored terms are compared with. The terms of a source are not those of the
expansion of its spectrum about the reference frequency: they are those of the polynomial that
fits the spectrum best, and the weights of this fit change over the image. With the symbols of
:mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization` the imaging
cycles end where ``b_t = 0``. At a source with the flux densities ``S(nu_j)``, a vector of the
Stokes parameters, this is ::

    sum_j x_j^t g_j D_j (S(nu_j) - sum_q x_j^q S_q) = 0        t = 0 ... n - 1

with one unknown for each term and Stokes parameter. For Stokes I alone this is, nearly, the
least-squares fit with the weights ``g_j D_j,II``. Q, U and V also have the part that the
instrumental polarization makes from what the polynomial leaves of Stokes I. A sky that is such
a polynomial has its own terms everywhere.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    taylor_factor,
)
from astroviper.processing_functions.imaging.normalization.weight_matrix import (
    matrices_on_fine_raster,
    values_at_points,
)

# Sources in one block. With three terms and four Stokes parameters one has 1.2 kB.
_BLOCK_PIXELS = 1 << 15


def taylor_terms_of_sky(
    flux,
    l,  # noqa: E741
    m,
    weight_sums_xds,
    taylor_normalization_xds,
):
    """The Taylor terms of sources at some places.

    Parameters
    ----------
    flux : numpy.ndarray, [n_pixel, n_channel, n_stokes], Jy
        The flux density of each source in the Stokes parameters of
        ``taylor_normalization_xds`` at its ``MEAN_FREQUENCY``, without the primary beam. Q
        and U are relative to the axis ``m`` of the image.
    l, m : numpy.ndarray, [n_pixel], rad
        The places, inside the raster.
    weight_sums_xds : xarray.Dataset
        The sums from which ``taylor_normalization_xds`` was made.
    taylor_normalization_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`.

    Returns
    -------
    numpy.ndarray, [n_pixel, n_taylor_terms, n_stokes]
        ``S_t`` in Jy, float64, with Q and U as in ``flux``. 0 for a term that is left out at
        the place, and NaN at a place without any term. The matrices of a place come from
        splines between the nodes of the raster, so for a spectrum that is no polynomial the
        terms are not exactly those of the image. For power laws from 2 to 4 GHz they
        differed by less than 1e-4 of the flux density with an index of -0.7, and by less
        than 1e-3 with -2.5.

    Raises
    ------
    ValueError
        If ``flux`` has another shape.
    """
    n_channels = taylor_normalization_xds.sizes["image_channel"]
    n_terms = taylor_normalization_xds.sizes["taylor_term"]
    n_stokes = taylor_normalization_xds.sizes["stokes"]
    if np.shape(flux) != (len(l), n_channels, n_stokes):
        raise ValueError(
            f"flux must have the shape {(len(l), n_channels, n_stokes)} of the places, the "
            f"image channels and the Stokes parameters, got {np.shape(flux)}."
        )
    matrices = _channel_matrices(weight_sums_xds, taylor_normalization_xds)
    _, n_terms_here = taylor_factor(taylor_normalization_xds, l, m)
    x = taylor_normalization_xds.TAYLOR_VARIABLE.values
    powers = x ** np.arange(n_terms)[:, None]
    sky = np.empty((len(l), n_terms, n_stokes))
    for start in range(0, len(l), _BLOCK_PIXELS):
        block = slice(start, start + _BLOCK_PIXELS)
        # sum_j x_j^t g_j D_j S(nu_j) and sum_j x_j^(t+q) g_j D_j
        found = np.zeros_like(sky[block])
        equations = np.zeros((*found.shape, n_terms, n_stokes))
        for channel, matrix in enumerate(matrices):
            of_places = values_at_points(matrix, l[block], m[block])
            of_flux = np.einsum("abp,pb->pa", of_places, flux[block, channel])
            found += powers[:, channel, None] * of_flux[:, None]
            products = np.outer(powers[:, channel], powers[:, channel])
            equations += np.einsum("tq,abp->ptaqb", products, of_places)
        # A term that is left out has the equation S_t = 0.
        is_left_out = np.arange(n_terms) >= n_terms_here[block, None]
        found[is_left_out] = 0.0
        equations[is_left_out] = 0.0
        np.moveaxis(equations, 3, 1)[is_left_out] = 0.0
        size = n_terms * n_stokes
        equations = equations.reshape(-1, size, size)
        diagonal = np.einsum("pii->pi", equations)
        diagonal += np.repeat(is_left_out, n_stokes, axis=1)
        solution = np.linalg.solve(equations, found.reshape(-1, size, 1))
        sky[block] = solution.reshape(found.shape)
    sky[n_terms_here == 0] = np.nan
    return sky


def _channel_matrices(weight_sums_xds, taylor_normalization_xds):
    """``g_j D_j`` of each image channel, a list of ``xarray.DataArray`` ``(stokes,
    stokes_in, l_raster, m_raster)`` on the raster of ``taylor_normalization_xds``."""
    sum_of_weights = weight_sums_xds.SUM_OF_WEIGHTS.values.sum(axis=1, keepdims=True)
    n_power = weight_sums_xds.attrs["taylor_terms"]["n_power"]
    channel_beam = taylor_normalization_xds.CHANNEL_BEAM
    matrices = []
    for channel, beam in enumerate(channel_beam.values):
        matrix, *_ = matrices_on_fine_raster(
            weight_sums_xds.isel(frequency=[channel]), sum_of_weights, n_power
        )
        matrices.append(
            xr.DataArray(
                np.moveaxis(matrix[0, 0], (-2, -1), (0, 1)) * beam,
                dims=("stokes", "stokes_in", "l_raster", "m_raster"),
                coords={
                    axis: channel_beam[axis].values for axis in ("l_raster", "m_raster")
                },
            )
        )
    return matrices
