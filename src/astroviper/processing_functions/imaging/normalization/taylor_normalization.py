"""The Taylor terms of a continuum image: from sums over its channels to flat noise and flat sky.

In each Stokes parameter the sky is ``S(nu) = sum_t S_t x**t`` with ``n`` terms and ``x`` of
:func:`~astroviper.processing_functions.imaging.utils.taylor_planes.taylor_variable`. An image
channel ``j`` is a group of channels of the data, and ``x_j`` belongs to the mean frequency of
these data. It has the image ``I_W_j`` of the gridder and the matrices ``D_j`` and ``N_j`` of
:mod:`~astroviper.processing_functions.imaging.normalization.weight_matrix`, here divided by
the sum of weights of all channels. Only sums over the channels are kept::

    b_t = sum_j x_j^t g_j I_W_j            t = 0 ... n - 1, images
    D_k = sum_j x_j^k g_j D_j              k = 0 ... 2 n - 2, matrices on the raster
    N_k = sum_j x_j^k g_j^2 N_j

``g_j`` is 1 if the gridder has multiplied its image by the beams. Otherwise it is the mean
power beam of the channel, ``D_j,II`` divided by the part of the channel in the sum of weights:
a channel that sees a place weakly has a weak part in the sums there. Then, with ``F`` and
``P`` made of ``D_0`` and ``N_0`` as for an image with one channel::

    r_t = F b_t                            residual image: the moments of the sky
    C   = [C_(t+q)] = L L^T                C_k = [D_k]_II / [D_0]_II, L lower triangular
    c   = L^-1 r                           orthonormal terms
    P S = L^-T c                           Taylor terms

At a source ``r_t = sum_q C_(t+q) P S_q``. This is exact if the leakage between the Stokes
parameters is the same in all channels. What it leaves for other beams, the next residual
update measures: the imaging cycles end where all ``b_t`` are 0.

``c`` holds the coefficients of the polynomials that are orthonormal under the weights ``g_j
D_j,II / D_0,II`` of the place. With natural weights each of them has the noise of ``r_0``,
everywhere in the image, and they are not correlated. They do not depend on the reference
frequency or on the unit of ``x``. So they are what is cleaned. The two images have their own
names: ``SKY_RESIDUAL`` is always ``r_t`` and ``SKY_RESIDUAL_ORTHONORMAL`` is always ``c_t``.

Far from the pointing only the lowest channels see the sky, and there are fewer terms. The beam
of term ``t`` is ``P L_tt``. The term and all above it are left out at a pixel where this is
below 1e-3 of its largest value, or where ``L_tt^2`` is below 1e-10 of ``C_2t``, as with fewer
channels than terms. Then the rows and columns of ``L`` are 0, and so are ``c_t`` and ``P
S_t``. The lower terms are those of an image that does not have the others.

The restoration with a larger ``restoring_beam`` convolves the image. In channel ``j`` a source
then has ``a_j`` times its peak and the noise ``b_j`` times its variance. ``a_j`` falls with the
frequency, because the point spread functions of high channels are small. For the restored image
the terms of the residual are therefore, with ``w_j = g_j D_j,II / D_0,II``::

    P S = C'^-1 r                          C'_k = sum_j x_j^k w_j a_j

and their noise has ``N_k,II / N_0,II + sum_j x_j^k w_j (b_j - 1)`` in the place of ``N_k,II /
N_0,II``. The sum of the weights ``w_j`` is 1, and with natural weights they are also those of the
noise. This takes ``w_j`` as constant over the restoring beam. The error grows with the square of
the ratio of this beam to the primary beam.
"""

from __future__ import annotations

import functools

import numpy as np
import xarray as xr
from scipy import ndimage

from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
    select_transform_matrix,
)
from astroviper.processing_functions.imaging.normalization.weight_matrix import (
    fine_raster,
    make_flat_noise_matrix,
    matrices_on_fine_raster,
    multiply_stokes_planes,
    splines_at_pixels,
    values_at_points,
    weight_at_best_place,
)
from astroviper.processing_functions.imaging.utils import taylor_planes
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    calculate_frequency_boundaries,
)
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks
from astroviper.utils.data_group_tools import set_data_group_roles_xds

# A term is left out where its beam is below the first number times its largest value, or
# where the square of its diagonal element is below the second one times the element of C:
# this is rounding noise.
_SMALLEST_TERM_BEAM = 1e-3
_SMALLEST_TERM_PART = 1e-10
# A Taylor term counts where its noise is at most the first number times its smallest value:
# further out it would need more than 16 times the observing time. An area of connected pixels
# in which it counts must have a place where its noise is at most the second number times this
# value: beyond the first null of the high channels their sidelobes would make a ring of terms
# around places without them. The smallest value is that where P is at least the third number.
# In far sidelobes it can be several times smaller, if the weights of the channels are uneven,
# and then no term would count at the pointing.
_LARGEST_TERM_NOISE = 4.0
_LARGEST_NOISE_OF_BEST_PLACE = 1.5
_SMALLEST_BEAM_OF_BEST_PLACE = 0.5
# P has the ends of the beams, but C_k is that of beams without ends. So where the ends take the
# part q of the response, the terms of a source that is not cleaned are wrong. In a band from 2
# to 4 GHz, with beams that end at 0.1 to 10 per cent of their power, S_0 is wrong by up to 20 q
# S_0 with two terms and 120 q S_0 with three, S_1 by 15 to 70 q S_0 with two, and S_2 by 130 to
# 1900 q S_0 with three. An image with one term is right. With more terms none of them counts
# where q is above the first number, and only one where it is above the second one (two terms) or
# the third one.
_LARGEST_LOSS_FIRST_TERM = 3e-3
_LARGEST_LOSS_TWO_TERMS = 1e-3
_LARGEST_LOSS_MORE_TERMS = 1e-4
# Where no channel sees the sky, the moments are those of the sums of weights: everywhere each
# channel gets its part of this number times the largest D_0,II.
_LEAST_WEIGHT = 1e-30

# The names of the residual image with the moments and with the orthonormal terms.
_RESIDUALS = ("SKY_RESIDUAL", "SKY_RESIDUAL_ORTHONORMAL")


def make_taylor_normalization(weight_sums_xds):
    """The matrix to flat noise, the primary beam and the moments of the Taylor terms.

    Parameters
    ----------
    weight_sums_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_weight_sums`,
        for all data of the image: the sum over its parts. The attribute ``taylor_terms``,
        which the sums of a setup have
        (:func:`~astroviper.processing_functions.imaging.imaging_setup.taylor_setup_sums.make_taylor_setup_sums`),
        is a dict:

        * ``reference_frequency``: float, Hz, where the Taylor variable is 0;
        * ``n_taylor_terms``: int, at least 1. With more terms than channels the last ones
          are left out everywhere;
        * ``n_power``: int, see
          :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_normalization`;
        * ``applies_beam``: bool, True if the gridder has multiplied its image by the
          beams: ``g`` is 1. It is also 1 if only one channel has data: ``F`` and ``P`` are
          then those of ``make_normalization``;
        * ``taylor_variable``: ``"frequency"`` or ``"log_frequency"``, see
          :func:`~astroviper.processing_functions.imaging.utils.taylor_planes.taylor_variable`.

    Returns
    -------
    xarray.Dataset
        On the raster of ``make_normalization``, with the symbols of the module docstring:

        * ``FLAT_NOISE_MATRIX`` ``(time, frequency, stokes, stokes_in, l_raster,
          m_raster)``, ``F``, and ``PRIMARY_BEAM`` ``(time, frequency, l_raster,
          m_raster)``, ``P``, float64. The reference frequency is the only frequency;
        * ``TAYLOR_MOMENTS`` and ``TAYLOR_NOISE_MOMENTS`` ``(psf_taylor_order, l_raster,
          m_raster)`` float64, ``C_k`` and ``N_k,II / N_0,II``;
        * ``CHANNEL_BEAM`` and ``TAYLOR_FIT_WEIGHT`` ``(image_channel, l_raster,
          m_raster)`` float32, ``g_j`` and ``g_j D_j,II / D_0,II``. The coordinate
          ``image_channel`` has the frequencies of ``weight_sums_xds``.

        For the whole image, float64:

        * ``MEAN_FREQUENCY`` ``(image_channel)``, Hz, of the data with their imaging
          weights, or the frequency of a channel without data, and ``TAYLOR_VARIABLE``
          ``(image_channel)``, ``x_j``;
        * ``SENSITIVITY`` ``(taylor_term, polarization)``, Jy/beam, the noise of ``r_t``
          where ``P`` is 1. That of ``r_0`` in Stokes I is the same everywhere;
        * ``LARGEST_TERM_BEAM`` ``(taylor_term)``, the largest ``P L_tt``, and
          ``SMALLEST_TERM_NOISE`` ``(taylor_term)``, Jy/beam, the smallest noise of ``P
          S_t`` where ``P`` is at least 0.5, infinite for a term that is left out there;
        * ``LARGEST_ORTHONORMAL_NOISE`` ``(taylor_term)``, Jy/beam, the largest noise of
          ``c_t`` in Stokes I on the raster: that of ``r_0`` with natural weights, 0 for a
          term that is left out everywhere. This is for a threshold of the clean in units
          of the noise when the weights are not natural;
        * ``SUM_OF_WEIGHTS`` ``(time, correlation)`` of all channels, and
          ``WEIGHT_AT_BEST_PLACE`` ``(time, frequency)``, ``B`` of
          :mod:`~astroviper.processing_functions.imaging.normalization.weight_matrix` for
          them together: a small change ``z`` of the sky model in orthonormal terms lowers
          the sum of the squares by ``2 B sum_t z_t c_t``;
        * ``CHANNEL_WEIGHT`` ``(image_channel)``, the part of each channel in the sum of
          weights, which it has in the point spread functions of the image.

        The attribute ``taylor_variable`` is the name of the variable. Without data ``F``
        and ``P`` are 0 and the noise is infinite.

    Raises
    ------
    ValueError
        If ``n_taylor_terms`` is below 1, if the reference frequency is not positive, for
        an unknown Taylor variable, and as ``make_normalization``.
    """
    terms = weight_sums_xds.attrs["taylor_terms"]
    reference_frequency = terms["reference_frequency"]
    n_taylor_terms = terms["n_taylor_terms"]
    applies_beam = terms["applies_beam"]
    if n_taylor_terms < 1:
        raise ValueError(f"n_taylor_terms must be at least 1, got {n_taylor_terms}.")
    if not reference_frequency > 0:
        raise ValueError(
            f"reference_frequency must be positive, got {reference_frequency} Hz."
        )
    channel_weight = weight_sums_xds.SUM_OF_WEIGHTS.values.sum(axis=(0, 2))
    mean_frequency = mean_channel_frequency(weight_sums_xds)
    x = taylor_planes.taylor_variable(
        mean_frequency, reference_frequency, terms["taylor_variable"]
    )
    channel_part = None
    if not applies_beam and np.count_nonzero(channel_weight) > 1:
        channel_part = channel_weight / channel_weight.sum()
    weight_matrix, noise_matrix, noise_limit, channel_beam, *of_channels = (
        _sum_channels(
            weight_sums_xds, x, n_taylor_terms, terms["n_power"], channel_part
        )
    )
    flat_noise_matrix, primary_beam, (sensitivity,) = make_flat_noise_matrix(
        weight_matrix, noise_matrix[0], noise_limit
    )
    # The noise of r_t is that of r_0 with N_2t in the place of N_0.
    best = primary_beam == 1.0
    sensitivity = np.repeat(sensitivity, n_taylor_terms, axis=0)
    for term in range(1, n_taylor_terms) if best.any() else ():
        variance = np.einsum(
            "nij,njk,nik->ni",
            flat_noise_matrix[best],
            noise_matrix[term][best],
            flat_noise_matrix[best],
        )
        sensitivity[term] = np.sqrt(variance.max(axis=0))

    if not channel_weight.any():
        channel_weight = np.ones(len(x))
    fit_weight, fit_noise = (_parts(values, channel_weight) for values in of_channels)
    moments, noise_moments = (
        _moments(x, part, 2 * n_taylor_terms - 1) for part in (fit_weight, fit_noise)
    )
    beam = primary_beam[0, 0]
    factor, _ = _make_factor(moments, beam, np.zeros(n_taylor_terms))
    largest_term_beam = (beam * np.einsum("tt...->t...", factor)).max(axis=(1, 2))
    factor, _ = _make_factor(moments, beam, largest_term_beam)
    term_noise = _noise_of_terms(factor, noise_moments, sensitivity[0, 0])
    variance = np.einsum(
        "tt...->t...", orthonormal_covariance(factor, noise_moments, 1.0)
    )
    orthonormal_noise = np.sqrt(variance.max(axis=(1, 2)))
    # Without data there is no term, and the noise is infinite.
    orthonormal_noise[orthonormal_noise > 0] *= sensitivity[0, 0]

    l_raster, m_raster = fine_raster(weight_sums_xds)
    stokes = weight_sums_xds.stokes.values
    raster = ("l_raster", "m_raster")
    planes = ("time", "frequency")
    return xr.Dataset(
        {
            "FLAT_NOISE_MATRIX": (
                (*planes, "stokes", "stokes_in", *raster),
                np.moveaxis(flat_noise_matrix, (-2, -1), (2, 3)),
            ),
            "PRIMARY_BEAM": ((*planes, *raster), primary_beam),
            "TAYLOR_MOMENTS": (("psf_taylor_order", *raster), moments),
            "TAYLOR_NOISE_MOMENTS": (("psf_taylor_order", *raster), noise_moments),
            "CHANNEL_BEAM": (("image_channel", *raster), channel_beam),
            "TAYLOR_FIT_WEIGHT": (
                ("image_channel", *raster),
                fit_weight.astype(np.float32),
            ),
            "MEAN_FREQUENCY": ("image_channel", mean_frequency, {"units": "Hz"}),
            "TAYLOR_VARIABLE": ("image_channel", x),
            "CHANNEL_WEIGHT": ("image_channel", channel_weight / channel_weight.sum()),
            "SENSITIVITY": (
                ("taylor_term", "polarization"),
                sensitivity,
                {"units": "Jy/beam"},
            ),
            "LARGEST_TERM_BEAM": ("taylor_term", largest_term_beam),
            "SMALLEST_TERM_NOISE": (
                "taylor_term",
                term_noise.min(
                    axis=(1, 2),
                    where=beam >= _SMALLEST_BEAM_OF_BEST_PLACE,
                    initial=np.inf,
                ),
                {"units": "Jy/beam"},
            ),
            "LARGEST_ORTHONORMAL_NOISE": (
                "taylor_term",
                orthonormal_noise,
                {"units": "Jy/beam"},
            ),
            "SUM_OF_WEIGHTS": (
                ("time", "correlation"),
                weight_sums_xds.SUM_OF_WEIGHTS.values.sum(axis=1),
            ),
            "WEIGHT_AT_BEST_PLACE": (
                planes,
                weight_at_best_place(
                    weight_sums_xds[["SUM_OF_WEIGHTS"]].sum("frequency", keepdims=True),
                    flat_noise_matrix,
                    primary_beam,
                    applies_beam or channel_part is not None,
                ),
            ),
        },
        coords={
            "time": weight_sums_xds.time.values,
            "frequency": [float(reference_frequency)],
            "image_channel": weight_sums_xds.frequency.values,
            "taylor_term": np.arange(n_taylor_terms),
            "psf_taylor_order": np.arange(2 * n_taylor_terms - 1),
            "correlation": weight_sums_xds.correlation.values,
            "stokes": stokes,
            "stokes_in": stokes,
            "polarization": stokes,
            "l_raster": l_raster,
            "m_raster": m_raster,
        },
        attrs={"taylor_variable": terms["taylor_variable"]},
    )


def mean_channel_frequency(weight_sums_xds):
    """The mean frequency of the data of each image channel, with their imaging weights.

    Parameters
    ----------
    weight_sums_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_weight_sums`.

    Returns
    -------
    numpy.ndarray, [n_channel], Hz
        float64. A channel without data has its own frequency.
    """
    channel_weight = weight_sums_xds.SUM_OF_WEIGHTS.values.sum(axis=(0, 2))
    return np.divide(
        weight_sums_xds.FREQUENCY_SUM.values.sum(axis=0),
        channel_weight,
        out=weight_sums_xds.frequency.values.astype(np.float64),
        where=channel_weight > 0,
    )


def channel_response(weight_sums_xds, applies_beam=False):
    """How much each image channel counts at a place.

    This is ``g_j D_j,II`` of the module docstring times the sum of all weights. For a
    gridder that applies no beam it is the sum of the weights of the channel times the
    square of its mean power beam ``g_j``. It follows from the data of the channel alone.

    Parameters
    ----------
    weight_sums_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_weight_sums`.
    applies_beam : bool, optional
        True if the gridder multiplies its images by the beams: ``g_j`` is 1.

    Returns
    -------
    xarray.DataArray, (image_channel, l_raster, m_raster)
        On the raster of :func:`make_taylor_normalization`, float64. A channel without data
        has 0.
    """
    l_raster, m_raster = fine_raster(weight_sums_xds)
    response = np.zeros(
        (weight_sums_xds.sizes["frequency"], len(l_raster), len(m_raster))
    )
    sum_of_weights = weight_sums_xds.SUM_OF_WEIGHTS.values
    for channel in np.flatnonzero(np.all(sum_of_weights > 0, axis=(0, 2))):
        one = [channel]
        matrix, *_ = matrices_on_fine_raster(
            weight_sums_xds.isel(frequency=one), sum_of_weights[:, one], n_power=0
        )
        beam = matrix[0, 0, ..., 0, 0]
        response[channel] = sum_of_weights[:, channel].sum() * (
            beam if applies_beam else beam**2
        )
    return xr.DataArray(
        response,
        dims=("image_channel", "l_raster", "m_raster"),
        coords={
            "image_channel": weight_sums_xds.frequency.values,
            "l_raster": l_raster,
            "m_raster": m_raster,
        },
    )


def describe_taylor_terms(taylor_normalization_xds):
    """What the Taylor terms of a continuum image mean, for the record of the image.

    Parameters
    ----------
    taylor_normalization_xds : xarray.Dataset
        From :func:`make_taylor_normalization`.

    Returns
    -------
    dict
        Values for JSON:

        - ``n_taylor_terms``, ``reference_frequency`` (Hz), ``taylor_variable`` and
          ``equation``, the sky as a function of the frequency,
        - ``image_channels``, for each one its ``center``, its ``boundaries`` (``None`` for
          a single one) and the ``mean_frequency`` of its data (Hz),
        - ``SKY_MODEL``, ``SKY_RESIDUAL``, ``SKY_RESTORED_FLAT_NOISE``,
          ``SKY_RESTORED_FLAT_SKY`` and ``N_TAYLOR_TERMS``: what these images are,
        - ``terms_of_a_source``: which terms the image has of a source with any spectrum
          (:func:`~astroviper.processing_functions.imaging.normalization.taylor_terms_of_sky.taylor_terms_of_sky`),
        - ``term_is_left_out``: where the imaging cycles do not have a term,
        - ``noise``: ``SENSITIVITY`` for each Stokes parameter, ``SMALLEST_TERM_NOISE`` and
          ``LARGEST_ORTHONORMAL_NOISE`` as in the dataset, lists with one value for each
          term, and their ``units``. ``None`` is infinite. It is the noise of the residual,
          before the convolution to a ``restoring_beam``,
        - ``largest_rotation_measure``: for the rms errors 0.01 and 0.001 of Q and U the
          largest rotation measure (rad/m^2) of the channels and their weights where the
          image is most sensitive (``None`` without a limit), from
          :func:`~astroviper.processing_functions.imaging.utils.taylor_planes.largest_rotation_measure`.
    """
    n_taylor_terms = taylor_normalization_xds.sizes["taylor_term"]
    name = taylor_normalization_xds.attrs["taylor_variable"]
    centers = taylor_normalization_xds.image_channel.values
    frequency = taylor_normalization_xds.MEAN_FREQUENCY.values
    boundaries = calculate_frequency_boundaries(centers)
    beam = taylor_normalization_xds.PRIMARY_BEAM.values[0, 0]
    best = np.unravel_index(beam.argmax(), beam.shape)
    weight = taylor_normalization_xds.TAYLOR_FIT_WEIGHT.values[:, *best]
    limits = {
        str(error): taylor_planes.largest_rotation_measure(
            frequency, n_taylor_terms, error, name, weight
        )
        for error in (0.01, 0.001)
    }

    def of_terms(values):
        return [float(value) if np.isfinite(value) else None for value in values]

    return {
        "n_taylor_terms": n_taylor_terms,
        "reference_frequency": taylor_normalization_xds.frequency.item(),
        "taylor_variable": name,
        "equation": "S(nu) = sum_t S_t x**t, x = "
        + {
            "frequency": "nu / reference_frequency - 1",
            "log_frequency": "ln(nu / reference_frequency)",
        }[name],
        "image_channels": [
            {
                "center": float(center),
                "boundaries": boundaries and boundaries[str(float(center))],
                "mean_frequency": float(mean),
            }
            for center, mean in zip(centers, frequency, strict=True)
        ],
        "SKY_MODEL": "P S_t in Jy/pixel, one primary beam P for all terms t",
        "SKY_RESIDUAL": "moments r_t = sum_q C_(t+q) P dS_q of the flux dS_q that the model "
        "does not have, C_k = sum_j w_j x_j**k with the weights w_j of the image channels "
        "at the pixel",
        "SKY_RESTORED_FLAT_NOISE": "P S_t of SKY_MODEL, convolved with the clean beam, which "
        "is the same for all terms, plus P dS_t of SKY_RESIDUAL",
        "SKY_RESTORED_FLAT_SKY": "the same with both parts divided by P; NaN where P is "
        "below primary_beam_limit and where N_TAYLOR_TERMS is at most t",
        "terms_of_a_source": "the S_q with sum_j x_j**t g_j D_j (S(nu_j) - sum_q x_j**q S_q) "
        "= 0 for each t, S(nu_j) the flux density at the mean frequency of image channel j, "
        "D_j the weighted response of the beams to the Stokes parameters and g_j the mean "
        "power beam, or 1 for a gridder that applies it. In Stokes I this is nearly the "
        "least-squares fit with the weights w_j",
        "N_TAYLOR_TERMS": "the number of terms, counted from 0 up to the first whose noise "
        f"is above {_LARGEST_TERM_NOISE} times its smallest value where P is at least "
        f"{_SMALLEST_BEAM_OF_BEST_PLACE}, or whose area of connected pixels has no place "
        f"where the noise is at most {_LARGEST_NOISE_OF_BEST_PLACE} times this value; 0 "
        "where P is below primary_beam_limit. With more than one term, where the ends of "
        f"the beams take more than {_LARGEST_LOSS_TWO_TERMS} of the response "
        f"({_LARGEST_LOSS_MORE_TERMS} with three terms and more) at most 1, and above "
        f"{_LARGEST_LOSS_FIRST_TERM} 0",
        "term_is_left_out": "with all above it where its beam P L_tt is below "
        f"{_SMALLEST_TERM_BEAM} of the largest value, or L_tt**2 below "
        f"{_SMALLEST_TERM_PART} of C_2t; L is the lower triangular matrix with "
        "C_(t+q) = (L L^T)_tq",
        "noise": {
            "SENSITIVITY": {
                stokes: of_terms(values)
                for stokes, values in zip(
                    taylor_normalization_xds.polarization.values.tolist(),
                    taylor_normalization_xds.SENSITIVITY.values.T,
                    strict=True,
                )
            },
            **{
                name: of_terms(taylor_normalization_xds[name].values)
                for name in ("SMALLEST_TERM_NOISE", "LARGEST_ORTHONORMAL_NOISE")
            },
            "units": "Jy/beam",
        },
        "largest_rotation_measure": dict(
            zip(limits, of_terms(limits.values()), strict=True)
        ),
    }


def make_taylor_residual(
    img_xds,
    taylor_normalization_xds,
    image_data_group_name="residual",
    processing_function_threads=1,
):
    """Turn the sums over the channels of the residual images into the residual image.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image in Stokes parameters, inside the raster of
        ``taylor_normalization_xds``. Changed in place: ``TAYLOR_SKY_SUM`` ``(time,
        taylor_term, polarization, l, m)``, ``b_t`` of the module docstring before the
        division by the sum of weights, becomes ``SKY_RESIDUAL``, ``r_t``, in the same
        memory. This gets the role ``sky`` of the data group. The division here, after the
        change to Stokes parameters, is exact if the two cross hands have the same sum of
        weights. The imaging weights are the same for all correlations of a sample.
    taylor_normalization_xds : xarray.Dataset
        From :func:`make_taylor_normalization`, for the same number of terms.
    image_data_group_name : str, optional
        Data group of the image.
    processing_function_threads : int, optional
        Number of threads, each of which changes another block of rows. A count
        below 1 runs one thread.

    Raises
    ------
    ValueError
        If the image has other Stokes parameters or another number of terms, or is larger
        than the raster.
    """
    sums = img_xds.TAYLOR_SKY_SUM
    stokes = taylor_normalization_xds.stokes.values.tolist()
    n_terms = taylor_normalization_xds.sizes["taylor_term"]
    found = (sums.sizes["taylor_term"], img_xds.polarization.values.tolist())
    if found != (n_terms, stokes):
        raise ValueError(
            f"TAYLOR_SKY_SUM must have the {n_terms} Taylor terms and the Stokes "
            f"parameters {stokes} of taylor_normalization_xds, got {found}."
        )
    # F T^-1 [1 / sum W of each correlation] T: F is for sums divided by their weights.
    to_stokes, _, _ = select_transform_matrix(
        frozenset(taylor_normalization_xds.correlation.values.tolist()), "stokes"
    )
    sum_of_weights = taylor_normalization_xds.SUM_OF_WEIGHTS.values
    divide = np.einsum(
        "pc,tc,cq->tpq",
        to_stokes,
        1.0 / np.where(sum_of_weights > 0, sum_of_weights, np.inf),
        np.linalg.inv(to_stokes),
    ).real
    matrix = taylor_normalization_xds.FLAT_NOISE_MATRIX
    matrix = matrix.copy(data=np.einsum("tfsplm,tpq->tfsqlm", matrix.values, divide))
    image = sums.transpose("time", "taylor_term", "polarization", "l", "m").values
    l_splines, along_m = splines_at_pixels(
        matrix, img_xds.l.values, img_xds.m.values, image.dtype
    )
    # One matrix for all terms.
    along_m = np.broadcast_to(along_m, (len(along_m), n_terms, *along_m.shape[2:]))
    multiply_stokes_planes(image, l_splines, along_m, processing_function_threads)
    _rename_residual(img_xds, "TAYLOR_SKY_SUM", _RESIDUALS[0], image_data_group_name)


def turn_taylor_residual(
    img_xds,
    taylor_normalization_xds,
    to_orthonormal,
    image_data_group_name="residual",
    processing_function_threads=1,
):
    """Turn a residual image from moments of the sky to orthonormal terms, or back.

    ``c = L^-1 r`` of the module docstring, or ``r = L c``. A term that is left out at a
    pixel becomes 0, and stays 0 on the way back.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image inside the raster of ``taylor_normalization_xds``. Changed in
        place: ``SKY_RESIDUAL`` ``(time, taylor_term, polarization, l, m)`` becomes
        ``SKY_RESIDUAL_ORTHONORMAL`` in the same memory, or back, and the role ``sky`` of
        the data group follows.
    taylor_normalization_xds : xarray.Dataset
        From :func:`make_taylor_normalization`.
    to_orthonormal : bool
        True: to orthonormal terms. False: to moments.
    image_data_group_name : str, optional
        Data group of the image.
    processing_function_threads : int, optional
        Number of threads, each of which changes another block of rows. A count
        below 1 runs one thread.

    Raises
    ------
    ValueError
        If the image is already what it is turned to, or is larger than the raster.
    """
    old, new = _RESIDUALS if to_orthonormal else _RESIDUALS[::-1]
    found = img_xds.attrs["data_groups"][image_data_group_name]["sky"]
    if found != old:
        raise ValueError(
            f"The sky of the data group {image_data_group_name!r} must be {old}, got "
            f"{found}."
        )
    _turn_terms(
        img_xds[old].transpose("taylor_term", "time", "polarization", "l", "m").values,
        img_xds.l.values,
        img_xds.m.values,
        taylor_normalization_xds,
        moments_to_orthonormal if to_orthonormal else orthonormal_to_moments,
        processing_function_threads,
    )
    _rename_residual(img_xds, old, new, image_data_group_name)


def normalization_at_restoring_beam(taylor_normalization_xds, peaks):
    """What makes the Taylor terms of a residual that its restoration takes to a larger beam.

    Parameters
    ----------
    taylor_normalization_xds : xarray.Dataset
        From :func:`make_taylor_normalization`.
    peaks : numpy.ndarray, [2, 2 n_taylor_terms - 1]
        ``sum_j x_j^k W_j a_j / sum_j W_j``, and the same with ``b_j``, for each order
        ``k``, from
        :func:`~astroviper.processing_functions.imaging.imaging_conclude.restore.peaks_at_restoring_beam`
        for the point spread functions of the image. ``a_j`` and ``b_j`` are taken as
        polynomials in ``x_j`` with as many coefficients, or as the values of fewer
        channels. For a band from 2 to 4 GHz, three terms and a beam of up to 2.2 times the
        fitted one this gives ``a_j`` to 1e-4 and ``b_j`` to 1e-3.

    Returns
    -------
    xarray.Dataset
        The variables of ``taylor_normalization_xds``, not copied, with
        ``TAYLOR_MOMENTS_RESTORED`` and ``TAYLOR_NOISE_MOMENTS_RESTORED``
        ``(psf_taylor_order, l_raster, m_raster)`` float64: ``C'_k`` of the module
        docstring, and its moments of the noise. Then :func:`principal_taylor_residual`,
        :func:`taylor_term_noise` and :func:`orthonormal_covariance_at` are those of the
        restored image. The noise is exact for natural weights. For robust 0 and -2 it was
        right to 5 per cent at 1.3 times the fitted beam and to 20 per cent at 2.2 times.
    """
    x = taylor_normalization_xds.TAYLOR_VARIABLE.values
    peak, variance = (
        _values_of_moments(moments, x, taylor_normalization_xds.CHANNEL_WEIGHT.values)
        for moments in peaks
    )
    powers = x ** np.arange(len(peaks[0]))[:, None]
    weight = taylor_normalization_xds.TAYLOR_FIT_WEIGHT.values
    noise_moments = taylor_normalization_xds.TAYLOR_NOISE_MOMENTS
    return taylor_normalization_xds.assign(
        TAYLOR_MOMENTS_RESTORED=(
            noise_moments.dims,
            np.einsum("kj,jlm->klm", powers * peak, weight),
        ),
        TAYLOR_NOISE_MOMENTS_RESTORED=noise_moments
        + np.einsum("kj,jlm->klm", powers * (variance - 1.0), weight),
    )


def _values_of_moments(moments, x, weight):
    """The values ``a_j`` with ``sum_j weight_j x_j^k a_j = moments_k``, [n_channel].

    They are a polynomial in ``x`` with one coefficient for each moment or, if fewer channels
    have a weight, for each of these. The others get 0."""
    has_data = weight > 0
    x, weight = x[has_data], weight[has_data]
    # Between -1 and 1 the powers do not become small.
    scale = np.abs(x).max() or 1.0
    order = np.arange(len(moments))
    powers = (x / scale) ** order[:, None]
    basis = powers[: len(x)]
    coefficients, *_ = np.linalg.lstsq(
        (weight * powers) @ basis.T, moments / scale**order, rcond=None
    )
    values = np.zeros(len(has_data))
    values[has_data] = coefficients @ basis
    return values


def principal_taylor_residual(
    residual,
    l,  # noqa: E741
    m,
    taylor_normalization_xds,
    processing_function_threads=1,
    from_moments=False,
):
    """What a residual image still holds of the Taylor terms, for the restored image.

    ``L^-T c`` of the module docstring: at a source that is not in the model this is ``P
    S_t``. With :func:`normalization_at_restoring_beam` it is ``C'^-1 r``, which has these
    terms after the convolution.

    Parameters
    ----------
    residual : numpy.ndarray, [n_taylor_terms, ..., n_l, n_m]
        Orthonormal terms ``c``, as :func:`turn_taylor_residual` makes them, or moments
        ``r``.
    l, m : numpy.ndarray, rad
        Axes of the image, inside the raster of ``taylor_normalization_xds``.
    taylor_normalization_xds : xarray.Dataset
        From :func:`make_taylor_normalization` or :func:`normalization_at_restoring_beam`.
    processing_function_threads : int, optional
        Number of threads, each of which makes another block of rows. A count
        below 1 runs one thread.
    from_moments : bool, optional
        True if ``residual`` has moments. Default ``False``.

    Returns
    -------
    numpy.ndarray
        In the shape and dtype of ``residual``, 0 where a term is left out.

    Raises
    ------
    ValueError
        For another number of terms.
    """

    def turn(factor, terms, restored_factor=None):
        has_moments = from_moments
        if restored_factor is not None:
            if not has_moments:
                orthonormal_to_moments(factor, terms)
            factor, has_moments = restored_factor, True
        if has_moments:
            moments_to_orthonormal(factor, terms)
        _to_taylor_terms(factor, terms)

    terms = np.array(residual)
    _turn_terms(
        terms, l, m, taylor_normalization_xds, turn, processing_function_threads
    )
    return terms


def taylor_factor(taylor_normalization_xds, l, m):  # noqa: E741
    """The matrix ``L`` between orthonormal terms and moments at some points.

    Parameters
    ----------
    taylor_normalization_xds : xarray.Dataset
        From :func:`make_taylor_normalization`.
    l, m : numpy.ndarray, [n_pixel], rad
        The points, inside the raster.

    Returns
    -------
    factor : numpy.ndarray, [n_pixel, n_taylor_terms, n_taylor_terms]
        ``L`` of the module docstring, float64. The rows and columns of a term that is
        left out are 0.
    n_terms : numpy.ndarray, [n_pixel]
        Number of terms that are not left out, int64.
    """
    factor, n_terms = factor_at(
        taylor_normalization_xds,
        lambda name: values_at_points(taylor_normalization_xds[name], l, m),
    )
    return np.moveaxis(factor, -1, 0), n_terms


def point_source_width(taylor_normalization_xds, l, m, orthonormal_terms):  # noqa: E741
    """How many times as wide a point source is as one without a spectrum at the centre.

    Around a point source ``sum_t c_t(source) c_t(pixel)`` is a sum over the channels: the
    point spread function of each, times its part ``w`` of the weights at the source
    (``TAYLOR_FIT_WEIGHT``) and the square of the spectrum ``s``. If all channels have the
    same baselines, the curvature of one at its peak goes as ``nu**2``, and that of the sum
    as the mean. So a source is wide where only the low frequencies see it, and if it has
    most of its flux there.

    Parameters
    ----------
    taylor_normalization_xds : xarray.Dataset
        From :func:`make_taylor_normalization`.
    l, m : numpy.ndarray, [n_pixel], rad
        The points, inside the raster. The nearest node stands for each: the width changes by
        about 1 % from one to the next.
    orthonormal_terms : numpy.ndarray, [n_pixel, n_taylor_terms]
        ``c`` of the source at each point.

    Returns
    -------
    numpy.ndarray, [n_pixel]
        One over the root of ``sum w s**2 nu**2 / sum w s**2``, relative to that of ``s = 1``
        at the centre of the image; 1 for a source of 0. float64.
    """
    # The centre is the last point.
    node = tuple(
        np.rint((np.append(x, 0.0) - nodes[0]) / (nodes[1] - nodes[0])).astype(np.intp)
        for x, nodes in (
            (l, taylor_normalization_xds.l_raster.values),
            (m, taylor_normalization_xds.m_raster.values),
        )
    )

    def at_node(name):
        return taylor_normalization_xds[name].values[(..., *node)]

    factor, _ = factor_at(taylor_normalization_xds, at_node)
    factor = np.moveaxis(factor[..., :-1], -1, 0)
    terms = orthonormal_to_taylor_terms(factor, orthonormal_terms)
    x = taylor_normalization_xds.TAYLOR_VARIABLE.values
    spectrum = terms @ x ** np.arange(terms.shape[1])[:, None]
    weight = at_node("TAYLOR_FIT_WEIGHT").T.astype(np.float64)
    weight[:-1] *= spectrum**2
    square = weight @ taylor_normalization_xds.MEAN_FREQUENCY.values**2
    square /= np.where(square > 0, weight.sum(axis=1), 1.0)
    return np.sqrt(
        np.divide(square[-1], square[:-1], out=np.ones(len(l)), where=square[:-1] > 0)
    )


def moments_to_orthonormal(factor, terms):
    """``c = L^-1 r`` in place.

    Parameters
    ----------
    factor : numpy.ndarray
        ``L``, ``[taylor_term, taylor_term, ...]`` float64. A term that is left out has a row
        of 0 and becomes 0.
    terms : numpy.ndarray
        ``[taylor_term, ...]``: ``r``, which becomes ``c``. Its other axes are those of
        ``factor``, or ``factor`` has none.
    """
    for t, inverse in enumerate(_inverse_diagonal(factor)):
        for q in range(t):
            terms[t] -= factor[t, q] * terms[q]
        terms[t] *= inverse


def orthonormal_to_moments(factor, terms):
    """``r = L c`` in place, as :func:`moments_to_orthonormal`."""
    for t in reversed(range(len(factor))):
        terms[t] *= factor[t, t]
        for q in range(t):
            terms[t] += factor[t, q] * terms[q]


def size_of_terms(orthonormal_terms):
    """The size ``sqrt(sum_t c_t^2)`` of the orthonormal terms ``c`` of each pixel.

    All terms have the same noise with natural weights, so this is the root of what a
    component at the pixel can take away from the misfit. One term alone does not show it:
    Q and U of a source with a rotation measure can have a mean of 0 over the band.

    Parameters
    ----------
    orthonormal_terms : numpy.ndarray
        ``[taylor_term, ...]``.

    Returns
    -------
    numpy.ndarray
        ``[...]`` of the same type.
    """
    size = np.einsum("t...,t...->...", orthonormal_terms, orthonormal_terms)
    return np.sqrt(size, out=size)


def largest_terms(orthonormal_terms, mask):
    """The largest absolute value of each term where ``mask`` is true.

    Parameters
    ----------
    orthonormal_terms : numpy.ndarray
        ``[taylor_term, l, m]``.
    mask : numpy.ndarray
        ``[l, m]`` bool.

    Returns
    -------
    numpy.ndarray
        ``[taylor_term]`` float64, 0 for an empty mask.
    """
    return np.array(
        [np.abs(term).max(where=mask, initial=0.0) for term in orthonormal_terms],
        dtype=np.float64,
    )


def orthonormal_to_taylor_terms(factor, orthonormal_terms):
    """The Taylor terms ``L^-T z`` of orthonormal terms ``z`` at some points.

    Parameters
    ----------
    factor : numpy.ndarray, [n_pixel, n_taylor_terms, n_taylor_terms]
        From :func:`taylor_factor`.
    orthonormal_terms : numpy.ndarray, [n_pixel, n_taylor_terms]

    Returns
    -------
    numpy.ndarray, [n_pixel, n_taylor_terms]
        ``P S_t`` in the unit of ``z``, float64, 0 for a term that is left out.
    """
    terms = np.array(orthonormal_terms, dtype=np.float64).T
    _to_taylor_terms(np.moveaxis(factor, 0, -1), terms)
    return terms.T


def taylor_to_orthonormal_terms(factor, taylor_terms):
    """The orthonormal terms ``L^T P S`` of a sky model at some points.

    They have the unit of the residual: a component of this size leaves nothing of a residual
    that has the same orthonormal terms at its pixel. The inverse of
    :func:`orthonormal_to_taylor_terms`.

    Parameters
    ----------
    factor : numpy.ndarray, [n_pixel, n_taylor_terms, n_taylor_terms]
        From :func:`taylor_factor`.
    taylor_terms : numpy.ndarray, [n_pixel, n_taylor_terms]
        ``P S_t``, the Taylor terms of the sky times the primary beam.

    Returns
    -------
    numpy.ndarray, [n_pixel, n_taylor_terms]
        In the unit of ``taylor_terms``, float64, 0 for a term that is left out.
    """
    return np.einsum("pqt,pq->pt", factor, taylor_terms)


def taylor_term_noise(taylor_normalization_xds, l, m):  # noqa: E741
    """The noise of the Taylor terms in a flat noise image at some points, for a report.

    Parameters
    ----------
    taylor_normalization_xds : xarray.Dataset
        From :func:`make_taylor_normalization`.
    l, m : numpy.ndarray, [n_pixel], rad
        The points, inside the raster.

    Returns
    -------
    numpy.ndarray, [n_taylor_terms, n_pixel]
        Standard deviation of ``P S_t`` in Stokes I, Jy/beam, float64. The noise in the
        other Stokes parameters differs from it by the part of the leakage. It is infinite
        for a term that is left out.
    """
    return _term_noise_at(
        taylor_normalization_xds,
        lambda name: values_at_points(taylor_normalization_xds[name], l, m),
    )


def taylor_covariance_plane(
    normalization, l, m, term, other, processing_function_threads=1
):  # noqa: E741
    """Covariance in Jy²/beam² of two flat noise Taylor terms across an image.

    The two rows of the inverse moment matrix give the covariance with
    the same noise moments as :func:`taylor_term_noise`. Only one plane
    stays in memory. A missing term gives NaN at that pixel.
    """
    values = values_at_rows(
        normalization,
        [
            name
            for name in (
                "PRIMARY_BEAM",
                "TAYLOR_MOMENTS",
                "TAYLOR_NOISE_MOMENTS",
                "TAYLOR_MOMENTS_RESTORED",
                "TAYLOR_NOISE_MOMENTS_RESTORED",
            )
            if name in normalization
        ],
        l,
        m,
    )
    plane = np.empty((len(l), len(m)))
    scale = normalization.SENSITIVITY.values[0, 0] ** 2

    def covariance(rows):
        at_rows = functools.partial(values, rows)
        factor, count = factor_at(normalization, at_rows)
        restored = _restored_factor_at(normalization, at_rows, factor)
        if restored is not None:
            factor = restored
        inverse = _inverse_factor(factor)
        _to_taylor_terms(factor, inverse)
        order = np.add.outer(range(len(factor)), range(len(factor)))
        moments = _noise_moments_at(normalization, at_rows)
        plane[rows] = scale * np.einsum(
            "ab...,a...,b...->...", moments[order], inverse[term], inverse[other]
        )
        plane[rows][count <= max(term, other)] = np.nan

    for_row_blocks(covariance, plane.shape, processing_function_threads)
    return plane


def count_orthonormal_terms(
    taylor_normalization_xds, img_xds, processing_function_threads=1
):
    """How many orthonormal terms the residual has at each pixel.

    The others are left out there (see the module docstring). They are 0 in the residual, so a
    clean does not find them.

    Parameters
    ----------
    taylor_normalization_xds : xarray.Dataset
        From :func:`make_taylor_normalization`.
    img_xds : xarray.Dataset
        The image, inside the raster. Only its axes ``l`` and ``m`` count.
    processing_function_threads : int, optional
        Number of threads, each of which makes another block of rows. A count
        below 1 runs one thread.

    Returns
    -------
    numpy.ndarray, [n_l, n_m] uint8
        ``n_terms`` of :func:`taylor_factor`.
    """
    n_terms = np.empty((img_xds.sizes["l"], img_xds.sizes["m"]), dtype=np.uint8)
    values = values_at_rows(
        taylor_normalization_xds,
        ("TAYLOR_MOMENTS", "PRIMARY_BEAM"),
        img_xds.l.values,
        img_xds.m.values,
    )

    def count(rows):
        _, n_terms[rows] = factor_at(
            taylor_normalization_xds, functools.partial(values, rows)
        )

    for_row_blocks(count, n_terms.shape, processing_function_threads)
    return n_terms


def count_taylor_terms(
    taylor_normalization_xds,
    img_xds,
    primary_beam,
    primary_beam_limit,
    processing_function_threads=1,
):
    """How many Taylor terms of each pixel are good enough for the flat sky images.

    A term counts if its noise is at most 4 times the smallest one, ``SMALLEST_TERM_NOISE``,
    and all lower terms count. Such pixels that touch each other along an axis are an area,
    and the term counts in it only if its noise is at most 1.5 times the smallest one
    somewhere in the area. So an area with other pointings of a mosaic has all its terms, but
    the first sidelobe of the beams has none.

    Parameters
    ----------
    taylor_normalization_xds : xarray.Dataset
        From :func:`make_taylor_normalization`.
    img_xds : xarray.Dataset
        The image, inside the raster. Only its axes ``l`` and ``m`` count.
    primary_beam : numpy.ndarray, [n_l, n_m]
        The effective primary beam of the image.
    primary_beam_limit : float
        No term counts where the primary beam is below this limit, or 0.
    processing_function_threads : int, optional
        Number of threads, each of which makes another block of rows. A count
        below 1 runs one thread.

    Returns
    -------
    numpy.ndarray, [n_l, n_m] uint8
        For all Stokes parameters.
    """
    n_terms = np.zeros((img_xds.sizes["l"], img_xds.sizes["m"]), dtype=np.uint8)
    smallest = taylor_normalization_xds.SMALLEST_TERM_NOISE.values[:, None, None]
    smallest = np.where(np.isfinite(smallest), smallest, 0.0)
    is_best = np.zeros((len(smallest), *n_terms.shape), dtype=bool)
    sees_sky = (primary_beam > 0) & (primary_beam >= primary_beam_limit)
    values = values_at_rows(
        taylor_normalization_xds,
        ("TAYLOR_MOMENTS", "TAYLOR_NOISE_MOMENTS", "PRIMARY_BEAM"),
        img_xds.l.values,
        img_xds.m.values,
    )

    def count(rows):
        noise = _term_noise_at(
            taylor_normalization_xds, functools.partial(values, rows)
        )
        good = noise <= _LARGEST_TERM_NOISE * smallest
        n_terms[rows] = np.cumprod(good & sees_sky[rows], axis=0).sum(axis=0)
        is_best[:, rows] = noise <= _LARGEST_NOISE_OF_BEST_PLACE * smallest

    for_row_blocks(count, n_terms.shape, processing_function_threads)
    for term, best in enumerate(is_best):
        # A pixel that lost the term below does not count here.
        counts = n_terms > term
        areas, n_areas = ndimage.label(counts)
        has_best_place = np.zeros(n_areas + 1, dtype=bool)
        has_best_place[areas[best & counts]] = True
        n_terms[counts & ~has_best_place[areas]] = term
    return n_terms


def limit_terms_at_beam_ends(n_terms, part, n_taylor_terms):
    """Lower the number of good Taylor terms where the ends of the beams take a part of the
    response: there the terms of a source that is not cleaned are wrong.

    Parameters
    ----------
    n_terms : numpy.ndarray, [n_l, n_m] uint8
        From :func:`count_taylor_terms`. Changed in place.
    part : numpy.ndarray, [n_l, n_m]
        The part of the response that is left with the ends of the beams, from 0 to 1.
    n_taylor_terms : int
        The number of terms of the image. With one term nothing changes.

    Returns
    -------
    int
        The number of pixels that have fewer good terms than before.
    """
    if n_taylor_terms == 1:
        return 0
    largest_loss = (
        _LARGEST_LOSS_TWO_TERMS if n_taylor_terms == 2 else _LARGEST_LOSS_MORE_TERMS
    )
    limit = np.full(n_terms.shape, n_taylor_terms, dtype=np.uint8)
    limit[part < 1.0 - largest_loss] = 1
    limit[part < 1.0 - _LARGEST_LOSS_FIRST_TERM] = 0
    n_pixel = np.count_nonzero(n_terms > limit)
    np.minimum(n_terms, limit, out=n_terms)
    return n_pixel


def _sum_channels(weight_sums_xds, x, n_taylor_terms, n_power, channel_part):
    """The sums of the module docstring over the channels, one channel after the other.

    ``channel_part`` is the part of each channel in the sum of weights, or None for ``g`` =
    1. Returns ``D_0``, ``[N_0, N_2, ... N_(2 n - 2)]``, the limit of ``N_0`` as from
    ``matrices_on_fine_raster``, ``g``, and for each channel ``g D_II`` and ``g^2 N_II``,
    [n_channel, n_l_raster, n_m_raster].
    """
    sum_of_weights = weight_sums_xds.SUM_OF_WEIGHTS.values.sum(axis=1, keepdims=True)
    raster = [len(axis) for axis in fine_raster(weight_sums_xds)]
    plane = (len(sum_of_weights), 1, *raster)
    n_stokes = weight_sums_xds.sizes["stokes"]
    weight_matrix, noise_limit, *noise_matrix = np.zeros(
        (2 + n_taylor_terms, *plane, n_stokes, n_stokes)
    )
    channel_beam = np.ones((len(x), *raster), dtype=np.float32)
    fit_weight, fit_noise = np.zeros((2, len(x), *raster))
    for channel, x_channel in enumerate(x):
        matrix, noise, limit, _ = matrices_on_fine_raster(
            weight_sums_xds.isel(frequency=[channel]), sum_of_weights, n_power
        )
        if channel_part is not None and channel_part[channel] > 0:
            channel_beam[channel] = matrix[0, 0, ..., 0, 0] / channel_part[channel]
        beam = channel_beam[channel, ..., None, None].astype(np.float64)
        matrix, noise, limit = beam * matrix, beam**2 * noise, beam**2 * limit
        weight_matrix += matrix
        noise_limit += limit
        for term, total in enumerate(noise_matrix):
            total += x_channel ** (2 * term) * noise
        fit_weight[channel] = matrix[0, 0, ..., 0, 0]
        fit_noise[channel] = np.maximum(noise, limit)[0, 0, ..., 0, 0]
    return (
        weight_matrix,
        noise_matrix,
        noise_limit,
        channel_beam,
        fit_weight,
        fit_noise,
    )


def _parts(values, channel_weight):
    """The part of each channel in the sum of ``values``, [n_channel, n_l_raster,
    n_m_raster], that of its weight where all values are 0. Beside a null of the beams the
    splines can swing below 0: a channel has no part there."""
    values = np.maximum(values, 0.0)
    least = _LEAST_WEIGHT * (values.sum(axis=0).max() or 1.0)
    least = least * channel_weight / channel_weight.sum()
    values = values + least[:, None, None]
    return values / values.sum(axis=0)


def _moments(x, part, n_order):
    """``sum_j x_j^k part_j`` for each order ``k``, [n_order, n_l_raster, n_m_raster]."""
    moments = [np.einsum("j,jlm->lm", x**order, part) for order in range(n_order)]
    moments[0][:] = 1.0
    return np.stack(moments)


def _make_factor(moments, primary_beam, largest_term_beam):
    """``L`` of the module docstring and the number of its terms, at any pixels.

    Parameters
    ----------
    moments : numpy.ndarray, [2 n - 1, ...]
        ``C_k`` at the pixels.
    primary_beam : numpy.ndarray, [...]
    largest_term_beam : numpy.ndarray, [n]

    Returns
    -------
    factor : numpy.ndarray, [n, n, ...] float64
    n_terms : numpy.ndarray, [...] int64
    """
    n_taylor_terms = len(largest_term_beam)
    factor = np.zeros((n_taylor_terms, n_taylor_terms, *primary_beam.shape))
    n_terms = np.zeros(primary_beam.shape, dtype=np.int64)
    has_term = np.ones(primary_beam.shape, dtype=bool)
    # Row by row, so that a row does not depend on the later ones.
    for t, row in enumerate(factor):
        for q in range(t):
            rest = moments[t + q] - np.einsum("p...,p...->...", row[:q], factor[q, :q])
            np.divide(rest, factor[q, q], out=row[q], where=has_term)
        square = moments[2 * t] - np.einsum("p...,p...->...", row[:t], row[:t])
        has_term = has_term & (square > _SMALLEST_TERM_PART * moments[2 * t])
        row[t] = np.sqrt(np.where(has_term, square, 0.0))
        smallest = _SMALLEST_TERM_BEAM * largest_term_beam[t]
        has_term &= primary_beam * row[t] > smallest
        row *= has_term
        n_terms += has_term
    return factor, n_terms


def _to_taylor_terms(factor, terms):
    """``L^-T terms`` in place, as :func:`moments_to_orthonormal`."""
    inverse = _inverse_diagonal(factor)
    for t in reversed(range(len(factor))):
        for q in range(t + 1, len(factor)):
            terms[t] -= factor[q, t] * terms[q]
        terms[t] *= inverse[t]


def _inverse_diagonal(factor):
    """``1 / L_tt``, [n, ...], and 0 for a term that is left out."""
    diagonal = np.einsum("tt...->t...", factor)
    return np.divide(1.0, diagonal, out=np.zeros_like(diagonal), where=diagonal > 0)


def _rename_residual(img_xds, old, new, image_data_group_name):
    """Give the residual image another name, in the same memory."""
    img_xds[new] = img_xds[old]
    del img_xds[old]
    set_data_group_roles_xds(img_xds, image_data_group_name, {"sky": new})


def _noise_of_terms(factor, noise_moments, noise):
    """Noise of ``P S_t`` at any pixels, [n, ...], infinite for a term that is left out.

    The covariance of the terms is ``C^-1 [N_(t+q),II / N_0,II] C^-1`` times the square of
    ``noise``, the noise of ``r_0``. ``factor`` is [n, n, ...], ``noise_moments``
    [2 n - 1, ...].
    """
    inverse = _inverse_factor(factor)
    _to_taylor_terms(factor, inverse)
    order = np.add.outer(range(len(factor)), range(len(factor)))
    variance = np.einsum("ab...,tb...->ta...", noise_moments[order], inverse)
    variance = np.einsum("ta...,ta...->t...", inverse, variance)
    result = np.full(variance.shape, np.inf)
    has_term = np.einsum("tt...->t...", factor) > 0
    np.sqrt(np.maximum(variance, 0.0), out=result, where=has_term)
    return np.multiply(result, noise, out=result, where=has_term)


def _inverse_factor(factor):
    """``L^-1``, [n, n, ...], with rows and columns of 0 for a term that is left out."""
    terms = range(len(factor))
    inverse = np.zeros_like(factor)
    inverse[terms, terms] = 1.0
    moments_to_orthonormal(factor, inverse)
    return inverse


def orthonormal_covariance(factor, noise_moments, noise, restored_factor=None):
    """The covariance of the noise of the orthonormal terms in Stokes I at some pixels.

    It is ``L^-1 [N_(t+q),II / N_0,II] L^-T`` times the variance of ``r_0``: with natural
    weights the unit matrix times this variance. For the terms of an image that is restored
    to a larger beam, ``L^T C'^-1 r``, the matrix ``L^T C'^-1`` takes the place of ``L^-1``.

    Parameters
    ----------
    factor : numpy.ndarray, [n_taylor_terms, n_taylor_terms, ...]
        ``L``, from :func:`factor_at`.
    noise_moments : numpy.ndarray, [2 n_taylor_terms - 1, ...]
        ``TAYLOR_NOISE_MOMENTS`` at the pixels.
    noise : float, Jy/beam
        The noise of ``r_0``: ``SENSITIVITY`` of term 0 and Stokes I.
    restored_factor : numpy.ndarray, [n_taylor_terms, n_taylor_terms, ...], optional
        ``L'`` with ``C' = L' L'^T``. Then ``noise_moments`` are
        ``TAYLOR_NOISE_MOMENTS_RESTORED``.

    Returns
    -------
    numpy.ndarray, [n_taylor_terms, n_taylor_terms, ...]
        (Jy/beam)^2, 0 for a term that is left out.
    """
    if restored_factor is None:
        to_orthonormal = _inverse_factor(factor)
    else:
        to_terms = _inverse_factor(restored_factor)
        _to_taylor_terms(restored_factor, to_terms)
        to_orthonormal = np.einsum("pt...,pq...->tq...", factor, to_terms)
    order = np.add.outer(range(len(factor)), range(len(factor)))
    covariance = np.einsum("ab...,qb...->qa...", noise_moments[order], to_orthonormal)
    covariance = np.einsum("ta...,qa...->tq...", to_orthonormal, covariance)
    return np.multiply(covariance, noise**2, out=covariance)


def orthonormal_covariance_at(taylor_normalization_xds, values_of, factor):
    """:func:`orthonormal_covariance` of a restored image where a function gives the raster.

    Parameters
    ----------
    taylor_normalization_xds : xarray.Dataset
        From :func:`make_taylor_normalization` or :func:`normalization_at_restoring_beam`.
    values_of : callable
        As for :func:`factor_at`.
    factor : numpy.ndarray, [n_taylor_terms, n_taylor_terms, pixels]
        From :func:`factor_at` for the same pixels.

    Returns
    -------
    numpy.ndarray, [n_taylor_terms, n_taylor_terms, pixels]
    """
    return orthonormal_covariance(
        factor,
        _noise_moments_at(taylor_normalization_xds, values_of),
        taylor_normalization_xds.SENSITIVITY.values[0, 0],
        _restored_factor_at(taylor_normalization_xds, values_of, factor),
    )


def factor_at(taylor_normalization_xds, values_of):
    """The matrix ``L`` of :func:`taylor_factor` where a function gives the raster.

    Parameters
    ----------
    taylor_normalization_xds : xarray.Dataset
        From :func:`make_taylor_normalization`.
    values_of : callable
        ``values_of(name)`` is a variable of the raster at some pixels, ``[..., pixels]``
        float64, which this function may change.

    Returns
    -------
    factor : numpy.ndarray, [n_taylor_terms, n_taylor_terms, pixels]
    n_terms : numpy.ndarray, [pixels]
    """
    moments = values_of("TAYLOR_MOMENTS")
    moments[0] = 1.0
    return _make_factor(
        moments,
        values_of("PRIMARY_BEAM")[0, 0],
        taylor_normalization_xds.LARGEST_TERM_BEAM.values,
    )


def _restored_factor_at(taylor_normalization_xds, values_of, factor):
    """The lower triangular ``L'`` with ``C' = L' L'^T`` of the module docstring, with the terms
    of ``factor``, which is ``L`` at the same pixels, or ``None`` if the restoration leaves the
    residual as it is."""
    if "TAYLOR_MOMENTS_RESTORED" not in taylor_normalization_xds:
        return None
    moments = values_of("TAYLOR_MOMENTS_RESTORED")
    restored_factor, _ = _make_factor(
        moments, np.ones(moments.shape[1:]), np.zeros(len(factor))
    )
    return restored_factor * (np.einsum("tt...->t...", factor) > 0)[:, None]


def _noise_moments_at(taylor_normalization_xds, values_of):
    """The moments of the noise that belong to :func:`_restored_factor_at`."""
    restored = "TAYLOR_NOISE_MOMENTS_RESTORED"
    if restored in taylor_normalization_xds:
        return values_of(restored)
    return values_of("TAYLOR_NOISE_MOMENTS")


def _term_noise_at(taylor_normalization_xds, values_of):
    """:func:`_noise_of_terms` where ``values_of(name)`` gives the variables of the raster."""
    factor, _ = factor_at(taylor_normalization_xds, values_of)
    restored_factor = _restored_factor_at(taylor_normalization_xds, values_of, factor)
    return _noise_of_terms(
        factor if restored_factor is None else restored_factor,
        _noise_moments_at(taylor_normalization_xds, values_of),
        taylor_normalization_xds.SENSITIVITY.values[0, 0],
    )


def values_at_rows(taylor_normalization_xds, names, l, m):  # noqa: E741
    """Splines through variables of the raster, for one block of rows after the other.

    Parameters
    ----------
    taylor_normalization_xds : xarray.Dataset
        From :func:`make_taylor_normalization`.
    names : sequence of str
        Variables of the raster.
    l, m : numpy.ndarray, rad
        Axes of the image, inside of the raster.

    Returns
    -------
    callable
        ``values(rows, name)``, ``[..., n_row, n_m]`` float64, for a slice of rows. Threads
        can call it at the same time.
    """
    splines = {
        name: splines_at_pixels(taylor_normalization_xds[name], l, m) for name in names
    }

    def values(rows, name):
        l_splines, along_m = splines[name]
        result = np.empty((*along_m.shape[:-2], len(l[rows]), len(m)))
        for element in np.ndindex(along_m.shape[:-2]):
            result[element] = l_splines[rows] @ along_m[element]
        return result

    return values


def _turn_terms(images, l, m, taylor_normalization_xds, turn, n_threads):  # noqa: E741
    """``turn(L, images)`` for each pixel, in place: ``images`` [n, ..., n_l, n_m]. With
    :func:`normalization_at_restoring_beam` it is ``turn(L, images, L')``."""
    n_terms = taylor_normalization_xds.sizes["taylor_term"]
    if len(images) != n_terms:
        raise ValueError(
            f"The image must have the {n_terms} Taylor terms of "
            f"taylor_normalization_xds, got {len(images)}."
        )
    names = "TAYLOR_MOMENTS", "PRIMARY_BEAM", "TAYLOR_MOMENTS_RESTORED"
    values = values_at_rows(
        taylor_normalization_xds,
        [name for name in names if name in taylor_normalization_xds],
        l,
        m,
    )

    def change(rows):
        values_of = functools.partial(values, rows)
        factor, _ = factor_at(taylor_normalization_xds, values_of)
        restored = _restored_factor_at(taylor_normalization_xds, values_of, factor)
        more = () if restored is None else (restored,)
        for plane in np.ndindex(images.shape[1:-2]):
            block = images[(slice(None), *plane, rows)]
            terms = block.astype(np.float64)
            turn(factor, terms, *more)
            block[:] = terms

    for_row_blocks(change, images.shape[-2:], n_threads)
