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


def known_sky_terms(
    known_sky_of,
    places_of,
    stokes,
    reference_direction,
    weight_sums,
    normalization,
):
    """Fit the terms of a known sky at its nonzero pixels or point sources.

    The input and output Stokes planes refer to north. The local Mueller
    matrices act on Q and U relative to the m axis. Work in blocks so a
    large image never needs a dense cube of spectra.
    """
    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        inverse_sin_project,
        meridian_convergence,
    )
    from astroviper.processing_functions.image_analysis.taylor_terms import (
        SkyTaylorTerms,
    )

    if weight_sums is None:
        raise ValueError(
            "Comparing a known sky with antenna beam models needs the channel weights. "
            "Give report or report_known_sky_image when imaging."
        )
    labels = normalization.stokes.values.tolist()
    order = [stokes.index(label) for label in labels]
    channels = np.flatnonzero(normalization.CHANNEL_WEIGHT.values > 0)
    is_known, has_flux = True, False
    for channel in channels:
        planes = known_sky_of(channel)
        is_known = is_known & np.isfinite(planes).all(axis=0)
        has_flux = has_flux | (planes != 0).any(axis=0)
    pixels = np.nonzero(is_known & has_flux)
    n_terms = normalization.sizes["taylor_term"]
    x = normalization.TAYLOR_VARIABLE.values
    powers = x[channels, None] ** np.arange(n_terms)
    values = np.zeros((n_terms, len(stokes), len(pixels[0])))
    remainder = np.zeros(len(stokes))
    block_size = max(1, (1 << 22) // (len(x) * len(stokes)))
    for start in range(0, len(pixels[0]), block_size):
        block = slice(start, start + block_size)
        selected = tuple(axis[block] for axis in pixels)
        l, m = places_of(selected)  # noqa: E741
        flux = np.zeros((len(l), len(x), len(labels)))
        for channel in channels:
            flux[:, channel] = known_sky_of(channel)[(slice(None), *selected)][order].T
        if {"Q", "U"} <= set(labels):
            q, u = (labels.index(label) for label in ("Q", "U"))
            turn = meridian_convergence(
                reference_direction,
                inverse_sin_project(reference_direction, np.column_stack((l, m))),
            )
            phase = np.exp(2j * turn[:, None])
            linear = (flux[..., q] + 1j * flux[..., u]) * phase.conj()
            flux[..., q], flux[..., u] = linear.real, linear.imag
        terms = taylor_terms_of_sky(flux, l, m, weight_sums, normalization)
        valid = np.isfinite(terms).all(axis=(1, 2))
        is_known[selected] = valid
        terms[~valid] = 0
        error = np.einsum("ct,pts->pcs", powers, terms) - flux[:, channels]
        if {"Q", "U"} <= set(labels):
            for array in (terms, error):
                linear = (array[..., q] + 1j * array[..., u]) * phase
                array[..., q], array[..., u] = linear.real, linear.imag
        values[:, order, block] = terms.transpose(1, 2, 0)
        rms = np.sqrt(np.mean(error[valid] ** 2, axis=1))
        remainder[order] = np.maximum(remainder[order], rms.max(axis=0, initial=0.0))
    keep = is_known[pixels]
    return SkyTaylorTerms(
        tuple(axis[keep] for axis in pixels), values[:, :, keep], is_known, remainder
    )


def known_sky_index(terms, normalization, l, m):  # noqa: E741
    """The index at the reference frequency for noise-free Stokes I terms.

    Use the fit of the imager at each place, with the same retained orders.
    """
    from astroviper.processing_functions.imaging.imaging_conclude.spectral_index import (
        spectral_index_from_taylor_terms,
    )

    index = np.full(len(l), np.nan)
    for start in range(0, len(l), _BLOCK_PIXELS):
        block = slice(start, start + _BLOCK_PIXELS)
        factor, count = taylor_factor(normalization, l[block], m[block])
        weights = values_at_points(normalization.TAYLOR_FIT_WEIGHT, l[block], m[block])
        use = (count >= 2) & (terms[0, block] > 0)
        if use.any():
            index[block][use] = spectral_index_from_taylor_terms(
                np.nan_to_num(terms[:, block][:, use]),
                factor[use],
                weights[:, use],
                None,
                normalization.MEAN_FREQUENCY.values,
                normalization.frequency.item(),
                normalization.attrs["taylor_variable"],
            )[0]
    return index
