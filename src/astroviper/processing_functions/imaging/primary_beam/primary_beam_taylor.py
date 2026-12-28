"""Primary beams of the continuum: the beam at the reference frequency and its Taylor polynomial."""

import numpy as np

from astroviper.processing_functions.image_analysis.make_mask import (
    primary_beam_support,
)
from astroviper.utils.data_group_tools import set_data_group_roles_xds
from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
def fit_primary_beam_taylor(
    contributions,
    *,
    numerator_name,
    moments_name,
    continuum_mode,
    primary_beam_limit,
    usage,
    mask_below_limit=True,
):
    """Solve a globally reduced primary-beam polynomial fit.

    The reduced normal equations are expressed in the fractional-frequency
    coordinate ``x = (nu - nu_0) / nu_0``. For ``nterms > 1``, solve them in
    the numerically scaled coordinate ``z = x / s``, where
    ``s = sqrt(sum(w * x**2) / sum(w))`` is obtained from the zeroth and second
    reduced moments. This prevents a narrow but nonzero frequency span from
    appearing rank deficient. Dividing the fitted coefficient of order ``q``
    by ``s**q`` returns it to the original ``x`` basis, so the scaling changes
    only the conditioning of the solve, not the fitted primary-beam polynomial.
    A zero span or a rank-deficient scaled system remains an error. The local
    numerical boundary also rejects non-finite scaled equations, solver
    failures, and non-finite coefficients after conversion back to ``x``.

    Parameters
    ----------
    contributions : xarray.Dataset
        Globally reduced contributions holding the variables ``numerator_name``
        and ``moments_name``.
    numerator_name : str
        Variable of the weighted primary-beam projections, the right-hand
        sides, with the dimensions ``time``, ``taylor_term``, ``polarization``,
        ``l`` and ``m``.
    moments_name : str
        Variable of the spectral weight moments, the entries of the Hankel
        normal matrix, with the dimensions ``time``, ``psf_taylor_order`` and
        ``polarization`` and ``2 * nterms - 1`` orders for the ``nterms``
        Taylor terms of the numerator.
    continuum_mode : str
        ``"mfs"`` or ``"mvc"``, the continuum mode of the contributions; it
        names the fit in the error messages and in the ``description`` and
        ``continuum_mode`` attributes of the result.
    primary_beam_limit : float
        Pixels whose fitted zeroth-order coefficient is at or below this value are
        NaN in every Taylor term. Stored as the ``primary_beam_limit``
        attribute of the result.
    mask_below_limit : bool, optional
        Mask fitted coefficients at or below the primary-beam cutoff.
    usage : str
        Stored as the ``usage`` attribute of the result.

    Returns
    -------
    xarray.DataArray
        ``PRIMARY_BEAM_TAYLOR``, the fitted coefficients in the ``x`` basis,
        with the dimensions ``(time, taylor_term, polarization, l, m)`` and the
        coordinates and dtype of the numerator, and the attributes
        ``description``, ``type``, ``method``, ``continuum_mode``,
        ``reference_frequency``, ``n_taylor_terms``, ``primary_beam_limit`` and
        ``usage``.

    Raises
    ------
    KeyError
        If ``contributions`` lacks ``numerator_name`` or ``moments_name``.
    ValueError
        If the moments do not have ``2 * nterms - 1`` orders, or, for a time and
        polarization, the zeroth or second moment (``nterms > 1``) or the
        frequency scale is not finite and positive, the scaled normal equations
        are not finite, rank deficient or cannot be solved, or a fitted
        coefficient is not finite.
    """

    missing = [
        name for name in (numerator_name, moments_name) if name not in contributions
    ]
    if missing:
        raise KeyError(
            f"{continuum_mode.upper()} primary-beam Taylor fit is missing {missing}."
        )

    numerator = contributions[numerator_name].transpose(
        "time", "taylor_term", "polarization", "l", "m"
    )
    moments = contributions[moments_name].transpose(
        "time", "psf_taylor_order", "polarization"
    )
    nterms = numerator.sizes["taylor_term"]
    if moments.sizes["psf_taylor_order"] != 2 * nterms - 1:
        raise ValueError(
            f"{continuum_mode.upper()} primary-beam Taylor fitting requires "
            "2 * nterms - 1 moments; received "
            f"{moments.sizes['psf_taylor_order']} for nterms={nterms}."
        )

    taylor_orders = np.arange(nterms)
    hankel = np.add.outer(taylor_orders, taylor_orders)
    gram = np.asarray(moments.values[:, hankel, :], dtype=np.float64)
    rhs = np.asarray(numerator.values, dtype=np.float64)
    coefficients = np.empty_like(rhs)
    for time_index in range(rhs.shape[0]):
        for polarization_index in range(rhs.shape[2]):
            matrix = gram[time_index, :, :, polarization_index]
            if nterms == 1:
                frequency_scale = 1.0
            else:
                zeroth_moment = matrix[0, 0]
                second_moment = matrix[1, 1]
                if (
                    not np.isfinite(zeroth_moment)
                    or not np.isfinite(second_moment)
                    or zeroth_moment <= 0.0
                    or second_moment <= 0.0
                ):
                    raise ValueError(
                        f"{continuum_mode.upper()} primary-beam Taylor fit is "
                        "underdetermined for "
                        f"time={time_index}, polarization={polarization_index}."
                    )
                frequency_scale = np.sqrt(second_moment / zeroth_moment)
                if not np.isfinite(frequency_scale) or frequency_scale <= 0.0:
                    raise ValueError(
                        f"{continuum_mode.upper()} primary-beam Taylor fit has "
                        "an invalid frequency scale for "
                        f"time={time_index}, polarization={polarization_index}."
                    )

            # Solve in z = x / frequency_scale so narrowly spaced channels do
            # not make otherwise independent polynomial columns appear singular.
            coefficient_scale = frequency_scale**taylor_orders
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                scaled_matrix = matrix / frequency_scale**hankel
                scaled_rhs = (
                    rhs[time_index, :, polarization_index].reshape(nterms, -1)
                    / coefficient_scale[:, None]
                )
            if not np.all(np.isfinite(scaled_matrix)) or not np.all(
                np.isfinite(scaled_rhs)
            ):
                raise ValueError(
                    f"{continuum_mode.upper()} primary-beam Taylor fit has "
                    "non-finite scaled normal equations for "
                    f"time={time_index}, polarization={polarization_index}."
                )
            if np.linalg.matrix_rank(scaled_matrix) < nterms:
                raise ValueError(
                    f"{continuum_mode.upper()} primary-beam Taylor fit is "
                    "underdetermined for "
                    f"time={time_index}, polarization={polarization_index}."
                )
            try:
                scaled_coefficients = np.linalg.solve(scaled_matrix, scaled_rhs)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    f"{continuum_mode.upper()} primary-beam Taylor fit could "
                    "not be solved for "
                    f"time={time_index}, polarization={polarization_index}."
                ) from error
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                fitted_coefficients = scaled_coefficients / coefficient_scale[:, None]
            if not np.all(np.isfinite(fitted_coefficients)):
                raise ValueError(
                    f"{continuum_mode.upper()} primary-beam Taylor fit produced "
                    "non-finite coefficients for "
                    f"time={time_index}, polarization={polarization_index}."
                )
            coefficients[time_index, :, polarization_index] = (
                fitted_coefficients.reshape((nterms, *rhs.shape[3:]))
            )

    coefficients = coefficients.astype(numerator.dtype, copy=False)
    if mask_below_limit:
        supported = primary_beam_support(coefficients[:, 0], primary_beam_limit)
        coefficients = np.where(supported[:, None], coefficients, np.nan)

    result = numerator.copy(data=coefficients)
    result.name = "PRIMARY_BEAM_TAYLOR"
    result.attrs = {
        "description": (
            "Taylor fit to the frequency-dependent "
            f"{continuum_mode.upper()} primary beam."
        ),
        "type": "primary_beam",
        "method": "frequency_polynomial_fit",
        "continuum_mode": continuum_mode,
        "reference_frequency": contributions.attrs.get(
            "reference_frequency",
            numerator.attrs.get("reference_frequency"),
        ),
        "n_taylor_terms": nterms,
        "primary_beam_limit": primary_beam_limit,
        "usage": usage,
    }
    return result


def fit_mvc_primary_beam_taylor(contributions, *, mask_below_limit=True):
    """Fit the frequency-dependent MVC primary beam in the Taylor basis.

    Map tasks supply additive weighted PB projections and spectral weight
    moments.  Solving their globally reduced normal equations produces the PB
    polynomial without carrying a channel-sized image cube through reduce.
    MVC finalization removes the common beam from its model and principal
    residual. This actual frequency-dependent beam polynomial reconstructs
    their apparent coefficients for optional flat-noise restoration.

    Parameters
    ----------
    contributions : xarray.Dataset
        Globally reduced first-cycle MVC contributions.
    mask_below_limit : bool, optional
        Set False only when reconstructing apparent inputs for flat-noise
        restoration, which requires beam coefficients below the sky cutoff.

    Returns
    -------
    xarray.DataArray
        ``PRIMARY_BEAM_TAYLOR`` with dimensions
        ``(time, taylor_term, polarization, l, m)``. Pixels whose fitted
        zeroth-order PB is at or below the configured PB limit are NaN unless
        mask_below_limit is False.
    """
    primary_beam_limit = float(contributions.attrs.get("primary_beam_limit", 0.2))
    result = fit_primary_beam_taylor(
        contributions,
        numerator_name="MVC_PRIMARY_BEAM_TAYLOR_NUMERATOR",
        moments_name="MVC_PRIMARY_BEAM_FIT_WEIGHT_MOMENTS",
        continuum_mode="mvc",
        primary_beam_limit=primary_beam_limit,
        usage="reconstruct_apparent_polynomial_after_common_beam_removal",
        mask_below_limit=mask_below_limit,
    )
    output_dtype = contributions.attrs.get("mvc_output_dtype")
    if output_dtype is not None:
        result = result.astype(output_dtype, copy=False)
    return result


def fit_mfs_primary_beam_taylor(contributions, primary_beam_limit=0.2):
    """Fit the MFS primary-beam Taylor polynomial after global reduction.

    The resulting coefficients describe ``A(nu)`` in the same fractional-
    frequency basis as the apparent-sky Taylor coefficients. They are used by
    restoration to recover intrinsic-sky model and residual coefficients via
    polynomial division before clean-beam convolution.
    """

    return fit_primary_beam_taylor(
        contributions,
        numerator_name="MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR",
        moments_name="MFS_PRIMARY_BEAM_FIT_MOMENTS",
        continuum_mode="mfs",
        primary_beam_limit=float(primary_beam_limit),
        usage="wideband_primary_beam_correction",
    )


def finalize_reference_primary_beam(
    img_xds,
    *,
    reference_frequency,
    image_data_group_name="residual",
):
    """Install the static MFS primary beam evaluated at reference frequency."""

    reference_name = "PRIMARY_BEAM_REFERENCE"
    if reference_name not in img_xds:
        raise KeyError(f"MFS image is missing {reference_name!r}.")
    primary_beam = img_xds[reference_name]

    # The globally reduced continuum products use Taylor dimensions, not
    # the chunk-local frequency dimension. Remove the stale frequency
    # coordinate before creating the effective one-channel PB.
    if "frequency" in img_xds.dims:
        variables_with_frequency = [
            name
            for name, data_array in img_xds.data_vars.items()
            if "frequency" in data_array.dims
        ]

        if variables_with_frequency:
            raise ValueError(
                "Cannot replace the chunk-local frequency dimension because "
                "these variables still depend on it: "
                f"{variables_with_frequency}."
            )

        for name in [n for n, v in img_xds.variables.items() if "frequency" in v.dims]:
            del img_xds[name]

    primary_beam = primary_beam.expand_dims(
        frequency=np.asarray(
            [float(reference_frequency)],
            dtype=np.float64,
        ),
        axis=1,
    )

    primary_beam.attrs = img_xds[reference_name].attrs.copy()
    primary_beam.attrs.update(
        {
            "description": (
                "Continuum zeroth-order primary beam evaluated directly "
                "at the MT-MFS reference frequency."
            ),
            "type": "primary_beam",
            "continuum_pb_order": 0,
            "effective_frequency_hz": float(reference_frequency),
            "effective_frequency_interpretation": "direct_evaluation",
        }
    )

    img_xds["PRIMARY_BEAM"] = primary_beam

    set_data_group_roles_xds(
        img_xds,
        image_data_group_name,
        {"primary_beam": "PRIMARY_BEAM", "primary_beam_reference": None},
    )

    if reference_name in img_xds:
        del img_xds[reference_name]
