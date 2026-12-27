"""The spectral index and the curvature of a continuum image with beam models.

They are ``alpha`` and ``beta`` of the power law ::

    S(nu) = I_0 (nu / nu_0)**(alpha + beta ln(nu / nu_0))

With the symbols of
:mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization`, a source
with this spectrum has the Taylor terms ::

    tau = C^-1 [sum_j w_j x_j^t S(nu_j)]

in the image, where ``w_j`` is the weight of image channel ``j`` at the source
(``TAYLOR_FIT_WEIGHT``) and ``nu_j`` the mean frequency of its data. They are those of the
polynomial that fits the spectrum best and not those of its expansion about ``nu_0``, and they
change over the image with the weights. So the spectral index is not the ratio of the first two
terms: from 2 to 4 GHz this ratio is wrong by up to 0.8 with two terms and 0.2 with three.

A pixel with the restored terms ``T`` gets the power law with the smallest ::

    (tau - T)^T C (tau - T) = |f|^2      f = L^-1 [w_j x_j^t] S(nu_j) - L^T T

With two terms, where ``beta`` is 0, and with three, ``tau = T``. With more terms the fit has the
weights of the noise: with natural weights the elements of ``L^T T`` have the same noise and are
not correlated.
"""

import numpy as np

from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    factor_at,
    moments_to_orthonormal,
    orthonormal_covariance_at,
    taylor_term_noise,
    taylor_to_orthonormal_terms,
    values_at_rows,
)
from astroviper.processing_functions.imaging.utils import taylor_planes
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks

# A pixel gets an index where term 0 is above this times its noise. Below it the noise of the
# image makes indices of any size.
_SMALLEST_SIGNAL = 5.0
# The fit: the largest index at its start, its steps, and how often one is halved while the
# misfit grows. The index is NaN if a step more would change a parameter by more than this part
# of its error.
_LARGEST_START = 10.0
_N_STEPS = 8
_N_HALVINGS = 10
_LARGEST_LAST_STEP = 0.1
# Pixels that are fitted at once.
_BLOCK_PIXELS = 1 << 14

#: Where a continuum image with beam models has a spectral index and a curvature.
SPECTRAL_INDEX_RULE = (
    f"where Taylor term 0 of Stokes I is above {_SMALLEST_SIGNAL:g} times its noise at the "
    "pixel and N_TAYLOR_TERMS is at least 2, for BETA at least 3; NaN also where one more step "
    f"of the fit would change a value by more than {_LARGEST_LAST_STEP} of its error"
)


def spectral_index_from_taylor_terms(
    taylor_terms,
    factor,
    fit_weight,
    covariance,
    frequency,
    reference_frequency,
    taylor_variable,
):
    """The power law that belongs to the Taylor terms of each pixel.

    Parameters
    ----------
    taylor_terms : numpy.ndarray, [n_taylor_terms, n_pixel]
        The terms of the total intensity in the image. A common factor of all terms of a
        pixel, as the primary beam, does not change the result.
    factor : numpy.ndarray, [n_pixel, n_taylor_terms, n_taylor_terms]
        ``L`` at the pixels, from
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.taylor_factor`.
    fit_weight : numpy.ndarray, [n_channel, n_pixel]
        ``TAYLOR_FIT_WEIGHT`` at the pixels.
    covariance : numpy.ndarray, [n_pixel, n_taylor_terms, n_taylor_terms], or None
        That of the noise of the orthonormal terms, as from
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.orthonormal_covariance`,
        with the unit and the common factor of ``taylor_terms``. ``None`` for the terms of a
        known sky, which have no noise.
    frequency : numpy.ndarray, [n_channel], Hz
        The mean frequency of the data of each image channel.
    reference_frequency : float, Hz
        That of the Taylor terms and of the power law.
    taylor_variable : {"frequency", "log_frequency"}
        See
        :func:`~astroviper.processing_functions.imaging.utils.taylor_planes.taylor_variable`.

    Returns
    -------
    alpha : numpy.ndarray, [n_pixel]
        The spectral index at the reference frequency. NaN where term 0 is not above 5 times
        its noise, with less than two terms, and where the fit does not end.
    alpha_error : numpy.ndarray, [n_pixel]
        Its standard deviation from the noise.
    beta : numpy.ndarray, [n_pixel]
        The curvature. NaN also with two terms, where the power law has none.
    """
    of_factor = np.moveaxis(factor, 0, -1)
    x = taylor_planes.taylor_variable(frequency, reference_frequency, taylor_variable)
    # [n_taylor_terms, n_pixel, n_channel]: L^-1 [w_j x_j^t].
    spectrum_to_terms = x ** np.arange(len(taylor_terms))[:, None, None] * fit_weight.T
    moments_to_orthonormal(of_factor[..., None], spectrum_to_terms)
    spectrum_to_terms = np.moveaxis(spectrum_to_terms, 0, 1)
    orthonormal_terms = taylor_to_orthonormal_terms(factor, taylor_terms.T)

    if covariance is None:
        covariance = np.zeros_like(factor)
    # Term 0 is this row times the orthonormal terms: the first one of L^-T.
    to_first_term = np.zeros_like(taylor_terms, dtype=np.float64)
    to_first_term[0] = 1.0
    moments_to_orthonormal(of_factor, to_first_term)
    variance = np.einsum(
        "tp,ptq,qp->p", to_first_term, covariance, to_first_term, optimize=True
    )
    is_bright = taylor_terms[0] > _SMALLEST_SIGNAL * np.sqrt(np.maximum(variance, 0.0))

    n_terms = np.count_nonzero(np.einsum("ptt->pt", factor), axis=1)
    alpha, alpha_error, beta = np.full((3, taylor_terms.shape[1]), np.nan)
    powers = np.log(frequency / reference_frequency) ** np.arange(3)[:, None]
    for n_parameters, has_these in ((2, n_terms == 2), (3, n_terms >= 3)):
        pixels = np.flatnonzero(has_these & is_bright)
        first_term = taylor_terms[0, pixels, None]
        start = np.zeros((len(pixels), n_parameters))
        start[:, 1] = (taylor_terms[1, pixels, None] / first_term)[:, 0]
        parameters, error = _fit_power_law(
            spectrum_to_terms[pixels],
            orthonormal_terms[pixels] / first_term,
            covariance[pixels] / first_term[..., None] ** 2,
            powers[:n_parameters],
            np.clip(start, -_LARGEST_START, _LARGEST_START),
        )
        alpha[pixels], alpha_error[pixels] = parameters[:, 1], error[:, 1]
        if n_parameters == 3:
            beta[pixels] = parameters[:, 2]
    return alpha, alpha_error, beta


def _fit_power_law(spectrum_to_terms, orthonormal_terms, covariance, powers, start):
    """The power laws ``exp(sum_p parameters_p powers_p)`` whose orthonormal terms are nearest
    to those of the pixels, by the method of Gauss and Newton.

    Parameters
    ----------
    spectrum_to_terms : numpy.ndarray, [n_pixel, n_taylor_terms, n_channel]
    orthonormal_terms : numpy.ndarray, [n_pixel, n_taylor_terms]
    covariance : numpy.ndarray, [n_pixel, n_taylor_terms, n_taylor_terms]
    powers : numpy.ndarray, [n_parameters, n_channel]
    start : numpy.ndarray, [n_pixel, n_parameters]

    Returns
    -------
    parameters, error : numpy.ndarray, [n_pixel, n_parameters]
        NaN where the fit has not ended.
    """

    def compare(parameters):
        spectrum = np.exp(parameters @ powers)
        difference = (spectrum_to_terms @ spectrum[..., None])[..., 0]
        difference -= orthonormal_terms
        return spectrum, difference, np.einsum("pt,pt->p", difference, difference)

    def next_step(spectrum, difference):
        """The step to the best parameters if the terms were linear in them, and the matrix
        ``(J^T J)^-1 J^T`` that makes it from the terms."""
        jacobian = (spectrum_to_terms * spectrum[:, None]) @ powers.T
        size = np.sqrt(np.einsum("ptk,ptk->pk", jacobian, jacobian))[:, None]
        jacobian /= np.maximum(size, np.finfo(float).tiny)
        transposed = np.swapaxes(jacobian, 1, 2)
        # Columns that are nearly parallel give a long step, not an error.
        normal = transposed @ jacobian + 1e-13 * np.eye(len(powers))
        inverse = np.linalg.inv(normal) @ transposed
        inverse /= np.maximum(np.swapaxes(size, 1, 2), np.finfo(float).tiny)
        return -(inverse @ difference[..., None])[..., 0], inverse

    parameters = start
    spectrum, difference, misfit = compare(parameters)
    # What rounding makes of a misfit of 0.
    least = 1e-24 * np.einsum("pt,pt->p", orthonormal_terms, orthonormal_terms)
    # A step that is much too long can give an infinite spectrum: then the misfit grows.
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(_N_STEPS):
            step, _ = next_step(spectrum, difference)
            for _ in range(_N_HALVINGS):
                grows = ~(compare(parameters + step)[2] <= misfit + least)
                if not grows.any():
                    break
                step[grows] *= 0.5
            else:
                step[grows] = 0.0
            parameters = parameters + step
            spectrum, difference, misfit = compare(parameters)
        step, inverse = next_step(spectrum, difference)
        variance = np.einsum(
            "pkt,ptq,pkq->pk", inverse, covariance, inverse, optimize=True
        )
        error = np.sqrt(np.maximum(variance, 0.0))
        # Without noise a millionth is good enough.
        has_ended = np.abs(step) <= _LARGEST_LAST_STEP * error + 1e-6
    for values in (parameters, error):
        values[~has_ended.all(axis=1)] = np.nan
    return parameters, error


def make_spectral_index(
    restored_terms,
    n_terms,
    l,  # noqa: E741
    m,
    taylor_normalization_xds,
    primary_beam=None,
    processing_function_threads=1,
):
    """The images of the spectral index, of its error and of the curvature.

    Parameters
    ----------
    restored_terms : numpy.ndarray, [n_taylor_terms, n_l, n_m]
        The restored Taylor terms of the total intensity, Jy/beam.
    n_terms : numpy.ndarray, [n_l, n_m]
        The number of terms that are good enough at each pixel, from
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.count_taylor_terms`.
    l, m : numpy.ndarray, rad
        Axes of the image, inside of the raster.
    taylor_normalization_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`,
        or for the noise of an image that is restored to a larger beam from
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.normalization_at_restoring_beam`.
    primary_beam : numpy.ndarray, [n_l, n_m], optional
        For terms with flat sky: the primary beam by which they are divided. ``None``
        (default) for terms with flat noise.
    processing_function_threads : int, optional
        Number of threads, each of which makes another block of rows. A count
        below 1 runs one thread.

    Returns
    -------
    alpha, alpha_error, beta : numpy.ndarray, [n_l, n_m]
        As from :func:`spectral_index_from_taylor_terms`, in the dtype of
        ``restored_terms``. NaN also where ``n_terms`` is below 2, and ``beta`` where it is
        below 3.
    """
    images = np.full((3, len(l), len(m)), np.nan, dtype=restored_terms.dtype)
    raster = [
        taylor_normalization_xds[name].values for name in ("l_raster", "m_raster")
    ]
    noise = taylor_term_noise(
        taylor_normalization_xds,
        *(nodes.ravel() for nodes in np.meshgrid(*raster, indexing="ij")),
    )
    # Fainter pixels do not have to be looked at: between the nodes the noise is hardly
    # smaller than at the best one.
    least = 0.9 * _SMALLEST_SIGNAL * noise[0].min()
    names = (
        "TAYLOR_MOMENTS",
        "TAYLOR_NOISE_MOMENTS",
        "PRIMARY_BEAM",
        "TAYLOR_FIT_WEIGHT",
        "TAYLOR_MOMENTS_RESTORED",
        "TAYLOR_NOISE_MOMENTS_RESTORED",
    )
    names = [name for name in names if name in taylor_normalization_xds]
    values_of_rows = values_at_rows(taylor_normalization_xds, names, l, m)

    def make(rows):
        flat_noise = 1.0 if primary_beam is None else primary_beam[rows]
        is_bright = (n_terms[rows] >= 2) & (
            restored_terms[0, rows] * flat_noise > least
        )
        n_pixel = np.count_nonzero(is_bright)
        if n_pixel == 0:
            return
        at_pixels = {name: values_of_rows(rows, name)[..., is_bright] for name in names}
        terms = (restored_terms[:, rows] * flat_noise)[:, is_bright].astype(np.float64)
        result = np.empty((3, n_pixel))
        for start in range(0, n_pixel, _BLOCK_PIXELS):
            block = slice(start, start + _BLOCK_PIXELS)
            of_block = {name: values[..., block] for name, values in at_pixels.items()}
            factor, _ = factor_at(taylor_normalization_xds, of_block.__getitem__)
            covariance = orthonormal_covariance_at(
                taylor_normalization_xds, of_block.__getitem__, factor
            )
            result[:, block] = spectral_index_from_taylor_terms(
                terms[:, block],
                np.moveaxis(factor, -1, 0),
                of_block["TAYLOR_FIT_WEIGHT"],
                np.moveaxis(covariance, -1, 0),
                taylor_normalization_xds.MEAN_FREQUENCY.values,
                taylor_normalization_xds.frequency.item(),
                taylor_normalization_xds.attrs["taylor_variable"],
            )
        for image, values in zip(images, result, strict=True):
            image[rows][is_bright] = values

    for_row_blocks(make, images.shape[1:], processing_function_threads)
    images[2][n_terms < 3] = np.nan
    return tuple(images)
