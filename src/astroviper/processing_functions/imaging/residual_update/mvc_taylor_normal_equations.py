"""The Taylor normal equations of channel images with a frequency-dependent primary beam (MVC)."""

import numpy as np
import xarray as xr


def _positive_weights(normalization):
    """The weight of each channel in float64, 0 where it is not a positive number."""
    weight = normalization.values.astype(np.float64)
    return np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)


def _taylor_moments(channel_plane, weight, x_frequency, n_orders):
    """``sum(weight * x_frequency**order * plane)`` over the channels.

    The channels are added one at a time, so that the function holds one channel
    besides the sums and not the weighted cube of each order.

    Parameters
    ----------
    channel_plane : callable
        ``channel_plane(channel)`` gives the plane ``(time, polarization, l, m)``
        of a channel.
    weight : numpy.ndarray
        Weight of each channel, ``(time, frequency, polarization)``.
    x_frequency : numpy.ndarray
        ``(frequency - reference) / reference`` of each channel.
    n_orders : int
        Number of orders, from 0.

    Returns
    -------
    numpy.ndarray
        The sums in float64, ``(time, order, polarization, l, m)``. A product
        that is NaN is not added.
    """
    factors = [weight * x_frequency[:, None] ** order for order in range(n_orders)]
    sums = None
    for channel in range(x_frequency.size):
        plane = channel_plane(channel)
        if sums is None:
            sums = np.zeros((plane.shape[0], n_orders, *plane.shape[1:]))
            term = np.empty(plane.shape)
        for order, factor in enumerate(factors):
            np.multiply(factor[:, channel, :, None, None], plane, out=term)
            np.copyto(term, 0.0, where=np.isnan(term))
            sums[:, order] += term
    return sums


def make_mvc_taylor_normal_equation_contributions(
    residual_cube,
    psf_cube,
    primary_beam_cube,
    residual_normalization,
    psf_normalization,
    *,
    n_taylor_terms,
    reference_frequency,
    primary_beam_limit=0.2,
    mvc_model_update_approximation="local_beam_moments",
    include_local_beam_static=True,
    input_checked: bool = False,
):
    """Form additive MVC Taylor products for one map-task frequency chunk.

    The returned dataset has no frequency dimension and can therefore be
    combined by element-wise addition in the distributed reduce stage. The
    ``"channel_psf"`` approximation retains the frequency-dependent channel
    PSFs while approximating the channel-to-common-beam ratio as one. The
    ``"local_beam_moments"`` approximation instead retains local
    frequency-dependent squared-primary-beam moments and uses beam-free Taylor
    PSFs. Only globally coupled normalization and, for the local-beam-moment
    path, application of its spatial preconditioner remain for the append node.

    Parameters
    ----------
    residual_cube : xarray.DataArray
        Channel residual images with dimensions
        ``(time, frequency, polarization, l, m)``.
    psf_cube : xarray.DataArray or None
        Channel PSF images with the same dimensions as ``residual_cube``. Use
        ``None`` after the first imaging cycle.
    primary_beam_cube : xarray.DataArray
        Frequency-dependent primary beam with the same dimensions.
    residual_normalization : xarray.DataArray
        Per-channel residual sum of imaging weights with dimensions
        ``(time, frequency, polarization)``.
    psf_normalization : xarray.DataArray or None
        Per-channel PSF sum of imaging weights with dimensions
        ``(time, frequency, polarization)``. Required with ``psf_cube``.
    n_taylor_terms : int
        Number of sky-model Taylor coefficients.
    reference_frequency : float
        Taylor reference frequency in Hz.
    primary_beam_limit : float, default 0.2
        Primary-beam cutoff. For ``"channel_psf"``, channel beams at or below
        it do not contribute to residual, PSF, or effective-beam numerators.
        ``"local_beam_moments"`` retains every finite channel in its residual
        and Gram moments but uses the cutoff to determine local Taylor support.
        Final products are zero where the effective beam is at or below the
        cutoff.
    mvc_model_update_approximation : {"channel_psf", "local_beam_moments"}, default "local_beam_moments"
        MVC approximation used to construct the Taylor residuals and PSFs.
        ``"channel_psf"`` retains channel-dependent PSFs while approximating
        :math:`A_\\nu/A \\simeq 1`. ``"local_beam_moments"`` retains local
        frequency-dependent primary-beam moments through :math:`G` while
        approximating the channel PSFs by a common beam-free Taylor response.
    include_local_beam_static : bool, default True
        If true, calculate the squared-beam moments, beam-free spectral moments,
        and valid-channel count used by ``"local_beam_moments"``. These depend
        only on the fixed weights, frequencies, and primary beam, so distributed
        imaging enables them only in the first imaging cycle and caches the
        globally reduced results for later cycles.

    input_checked : bool, optional
        Skip shared configuration checks after validation by an upper layer.
        Existing data/product checks always run.

    Returns
    -------
    xarray.Dataset
        Additive residual Taylor numerators and residual-weight sum. The
        local-beam-moment path additionally contains squared-beam and beam-free
        spectral moments. When a PSF cube is supplied, also contains Taylor PSF
        numerators, the PSF weight sum, and the PSF-weighted primary-beam sum.

    Notes
    -----
    With ``x_nu = (nu - nu0) / nu0``, channel beams ``A_nu`` and common beam
    ``Abar = sum(w_nu * A_nu) / sum(w_nu)``, this implements

    ``R'_nu = Abar * R_nu / A_nu``,

    ``b_t = sum(w_nu * x_nu**t * A_nu * R'_nu) / (sum(w_nu) * Abar)``,

    and

    ``B_k = sum(w_nu * x_nu**k * A_nu * B_nu) / (sum(w_nu) * Abar)``.

    The first expression reduces exactly to the weighted residual moment
    ``sum(w_nu * x_nu**t * R_nu) / sum(w_nu)`` on channel-PB support. The
    ``"channel_psf"`` path evaluates this reduced expression directly.

    The ``"local_beam_moments"`` path accumulates
    ``u_t = sum(w_nu * x_nu**t * A_nu * R_nu)``
    and ``G_tq = sum(w_nu * x_nu**(t+q) * A_nu**2)``. Finalization returns
    ``Abar * C @ inv(G) @ u``, where
    ``C_tq = sum(w_nu * x_nu**(t+q)) / sum(w_nu)``, together with the beam-free
    Taylor PSFs ``sum(w_nu * x_nu**k * B_nu) / sum(w_nu)``.

    This factorization assumes that the primary beam is broad compared with
    the important PSF structure, so that
    ``B_nu * (A_nu * f) ~= A_nu * (B_nu * f)``, and that the normalized PSF
    response dominating the model update varies slowly with frequency.
    These assumptions are most appropriate for compact emission, including
    compact sources away from the pointing centre, because the local matrix
    ``G`` retains the frequency-dependent beam moments at each pixel. They are
    less reliable for diffuse emission, distant PSF sidelobes, strongly
    frequency-dependent PSFs, or poorly conditioned beam-weighted spectral
    coverage near the primary-beam cutoff.
    """

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_model_update,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)
        check_model_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    required_cube_dims = ("time", "frequency", "polarization", "l", "m")
    required_normalization_dims = ("time", "frequency", "polarization")

    cubes = {
        "residual_cube": residual_cube,
        "primary_beam_cube": primary_beam_cube,
    }
    if psf_cube is not None:
        cubes["psf_cube"] = psf_cube
    for name, cube in cubes.items():
        if cube.dims != required_cube_dims:
            raise ValueError(
                f"{name} has dimensions {cube.dims}; expected {required_cube_dims}."
            )

    normalizations = {"residual_normalization": residual_normalization}
    if psf_cube is not None:
        normalizations["psf_normalization"] = psf_normalization
    for name, normalization in normalizations.items():
        if normalization.dims != required_normalization_dims:
            raise ValueError(
                f"{name} has dimensions {normalization.dims}; expected "
                f"{required_normalization_dims}."
            )

    try:
        xr.align(residual_cube, primary_beam_cube, join="exact", copy=False)
        xr.align(
            residual_normalization,
            residual_cube,
            join="exact",
            copy=False,
            exclude={"l", "m"},
        )
        if psf_cube is not None:
            xr.align(residual_cube, psf_cube, join="exact", copy=False)
            xr.align(
                psf_normalization,
                residual_cube,
                join="exact",
                copy=False,
                exclude={"l", "m"},
            )
    except ValueError as exc:
        raise ValueError(
            "MVC cubes and normalizations are not coordinate-aligned."
        ) from exc

    n_taylor_terms = int(n_taylor_terms)
    reference_frequency = float(reference_frequency)
    primary_beam_limit = float(primary_beam_limit)

    frequency = np.asarray(residual_cube.frequency.values, dtype=np.float64)
    if frequency.size == 0:
        raise ValueError("An MVC map contribution requires at least one channel.")

    x_frequency = (frequency - reference_frequency) / reference_frequency

    # The sums are in float64 for numerical stability; the append node returns
    # images at the precision of the cubes.
    output_dtype = (
        np.float32
        if all(
            np.dtype(cube.dtype).itemsize <= np.dtype(np.float32).itemsize
            for cube in cubes.values()
        )
        else np.float64
    )
    n_psf_taylor_terms = 2 * n_taylor_terms - 1
    local_beam_moments = mvc_model_update_approximation == "local_beam_moments"
    residual = residual_cube.values
    primary_beam = primary_beam_cube.values
    plane_coords = {
        name: coordinate
        for name, coordinate in residual_cube.coords.items()
        if "frequency" not in coordinate.dims
    }
    weight_coords = {
        name: coordinate
        for name, coordinate in plane_coords.items()
        if set(coordinate.dims) <= {"time", "polarization"}
    }

    def finite_beam(channel):
        beam = primary_beam[:, channel]
        return np.where(np.isfinite(beam), beam, beam.dtype.type(0))

    def valid_beam(channel):
        # NaN and infinity are not above the limit.
        beam = primary_beam[:, channel]
        return np.isfinite(beam) & (beam > primary_beam_limit)

    def clipped_beam(channel):
        # CASA clips each channel PB before forming the effective PB and the
        # residual/PSF Taylor numerators. Keep every channel weight in the scalar
        # denominator, including weights from clipped channels.
        beam = primary_beam[:, channel]
        return np.where(valid_beam(channel), beam, beam.dtype.type(0))

    def residual_plane(channel):
        plane = residual[:, channel]
        if local_beam_moments:
            # The exact-gradient numerator u from A_nu R_nu.
            return finite_beam(channel) * plane
        # Approximate A_nu / A as one while retaining the channel-dependent PSF.
        return np.where(valid_beam(channel), plane, plane.dtype.type(0))

    def psf_plane(channel):
        plane = psf_cube.values[:, channel]
        plane = np.where(np.isfinite(plane), plane, plane.dtype.type(0))
        if local_beam_moments:
            return plane
        return clipped_beam(channel).astype(np.float64) * plane

    def moments(channel_plane, weight, dimension, n_orders):
        return xr.DataArray(
            _taylor_moments(channel_plane, weight, x_frequency, n_orders),
            dims=("time", dimension, "polarization", "l", "m"),
            coords={**plane_coords, dimension: np.arange(n_orders, dtype=np.int64)},
        )

    def weight_moments(weight):
        return xr.DataArray(
            np.stack(
                [
                    (weight * x_frequency[:, None] ** order).sum(axis=1)
                    for order in range(n_psf_taylor_terms)
                ],
                axis=1,
            ),
            dims=("time", "psf_taylor_order", "polarization"),
            coords={
                **weight_coords,
                "psf_taylor_order": np.arange(n_psf_taylor_terms, dtype=np.int64),
            },
        )

    def weight_sum(weight):
        return xr.DataArray(
            weight.sum(axis=1), dims=("time", "polarization"), coords=weight_coords
        )

    common_attrs = {
        "continuum_mode": "mvc",
        "reference_frequency": reference_frequency,
        "n_taylor_terms": n_taylor_terms,
        "primary_beam_limit": primary_beam_limit,
        "primary_beam_convention": "casa_mvc_common_beam",
        "mvc_model_update_approximation": mvc_model_update_approximation,
    }
    approximation = "local-beam-moment" if local_beam_moments else "channel-PSF"

    residual_weight = _positive_weights(residual_normalization)
    residual_numerator = moments(
        residual_plane, residual_weight, "taylor_term", n_taylor_terms
    )
    residual_numerator.attrs = {
        "description": f"Additive {approximation} MVC Taylor residual numerators.",
        **common_attrs,
    }
    contributions = xr.Dataset(
        {
            "MVC_RESIDUAL_TAYLOR_NUMERATOR": residual_numerator,
            "MVC_RESIDUAL_WEIGHT_SUM": weight_sum(residual_weight),
        },
        attrs={**common_attrs, "mvc_output_dtype": np.dtype(output_dtype).name},
    )

    if local_beam_moments and include_local_beam_static:
        contributions["MVC_RESIDUAL_BEAM_SQUARED_TAYLOR_SUM"] = moments(
            lambda channel: finite_beam(channel) ** 2,
            residual_weight,
            "psf_taylor_order",
            n_psf_taylor_terms,
        )
        contributions["MVC_RESIDUAL_WEIGHT_TAYLOR_SUM"] = weight_moments(
            residual_weight
        )
        channel_count = np.zeros(residual[:, 0].shape, dtype=np.int64)
        for channel in range(frequency.size):
            channel_count += valid_beam(channel) & (
                residual_weight[:, channel, :, None, None] > 0.0
            )
        contributions["MVC_RESIDUAL_BEAM_CHANNEL_COUNT"] = xr.DataArray(
            channel_count, dims=("time", "polarization", "l", "m"), coords=plane_coords
        )

    if psf_cube is not None:
        psf_weight = _positive_weights(psf_normalization)
        psf_numerator = moments(
            psf_plane, psf_weight, "psf_taylor_order", n_psf_taylor_terms
        )
        psf_numerator.attrs = {
            "description": (
                "Additive beam-free local-beam-moment MVC Taylor PSF numerators."
                if local_beam_moments
                else "Additive channel-PSF MVC Taylor PSF numerators."
            ),
            "n_psf_taylor_terms": n_psf_taylor_terms,
            **common_attrs,
        }
        contributions["MVC_PSF_TAYLOR_NUMERATOR"] = psf_numerator
        contributions["MVC_PSF_WEIGHT_SUM"] = weight_sum(psf_weight)
        contributions["MVC_PRIMARY_BEAM_WEIGHTED_SUM"] = moments(
            clipped_beam, psf_weight, "taylor_term", 1
        ).isel(taylor_term=0, drop=True)
        contributions["MVC_PRIMARY_BEAM_TAYLOR_NUMERATOR"] = moments(
            finite_beam, psf_weight, "taylor_term", n_taylor_terms
        )
        contributions["MVC_PRIMARY_BEAM_FIT_WEIGHT_MOMENTS"] = weight_moments(
            psf_weight
        )

    return contributions


def finalize_mvc_taylor_normal_equations(
    contributions,
    *,
    effective_primary_beam=None,
):
    """Normalize globally reduced MVC map contributions in the append node.

    For ``mvc_model_update_approximation="channel_psf"``, divide the reduced
    Taylor residual moments by the total residual weight and normalize the
    primary-beam-weighted channel PSFs by ``sum(w_nu) * Abar``. This implements
    the approximation ``A_nu / Abar ~= 1`` in the residual while retaining the
    channel-dependent PSFs.

    For ``"local_beam_moments"``, the map stage supplies the exact-gradient
    numerator

    ``u_t = sum(w_nu * x_nu**t * A_nu * R_nu)``,

    the pixel-local squared-beam matrix

    ``G_tq = sum(w_nu * x_nu**(t+q) * A_nu**2)``,

    and the beam-free spectral matrix

    ``C_tq = sum(w_nu * x_nu**(t+q)) / sum(w_nu)``.

    This function constructs the preconditioned right-hand side
    ``Abar * C @ inv(G) @ u`` and pairs it with the beam-free Taylor PSF
    matrix. The factorization assumes that the primary beam is broad compared
    with the important PSF structure and that the dominant normalized PSF
    response varies slowly with frequency. Pixels with insufficient channel
    support retain only a scalar Taylor-zero solution; pixels outside the
    effective-primary-beam support are set to zero.

    Parameters
    ----------
    contributions : xarray.Dataset
        Globally accumulated MVC residual, PSF, beam, and weight sums.
        Channel support may be supplied as additive integer counts or as the
        Boolean ``MVC_RESIDUAL_BEAM_SUPPORTED`` cache formed after global
        reduction for this fixed Taylor order.
    effective_primary_beam : xarray.DataArray or None, optional
        Previously calculated common primary beam. When omitted, calculate it
        from the supplied PSF-weighted beam sums.

    Returns
    -------
    residual_taylor : xarray.DataArray
        Normalized MVC Taylor residual planes,
        ``(time, taylor_term, polarization, l, m)``.
    psf_taylor : xarray.DataArray or None
        Normalized Taylor PSF/Hessian planes when PSF contributions are present,
        ``(time, psf_taylor_order, polarization, l, m)``.
    effective_primary_beam : xarray.DataArray
        Imaging-weighted common primary beam.
    """

    residual_sum = contributions["MVC_RESIDUAL_WEIGHT_SUM"]
    if bool((residual_sum <= 0.0).any()):
        raise ValueError(
            "MVC residual normalization has an empty image plane: "
            f"values={np.asarray(residual_sum.values)!r}."
        )

    if effective_primary_beam is None:
        psf_sum = contributions["MVC_PSF_WEIGHT_SUM"]
        if bool((psf_sum <= 0.0).any()):
            raise ValueError("MVC PSF normalization has an empty image plane.")
        effective_primary_beam = (
            contributions["MVC_PRIMARY_BEAM_WEIGHTED_SUM"] / psf_sum
        ).transpose("time", "polarization", "l", "m")

    primary_beam_limit = float(contributions.attrs.get("primary_beam_limit", 0.2))
    valid_effective_pb = np.isfinite(effective_primary_beam) & (
        effective_primary_beam > primary_beam_limit
    )

    mvc_model_update_approximation = contributions.attrs.get(
        "mvc_model_update_approximation", "local_beam_moments"
    )
    if mvc_model_update_approximation == "local_beam_moments":
        # Apply the spatially varying preconditioner Abar C G^-1 to the
        # exact-gradient numerator u. Pixels with too few supported channels
        # retain only the scalar Taylor-zero solution.
        taylor_dims = ("time", "taylor_term", "polarization", "l", "m")
        moment_dims = (
            "time",
            "psf_taylor_order",
            "polarization",
            "l",
            "m",
        )
        pixel_dims = ("time", "polarization", "l", "m")
        numerator = contributions["MVC_RESIDUAL_TAYLOR_NUMERATOR"].transpose(
            *taylor_dims
        )
        n_taylor_terms = numerator.sizes["taylor_term"]
        hankel = np.add.outer(np.arange(n_taylor_terms), np.arange(n_taylor_terms))
        beam_squared = (
            contributions["MVC_RESIDUAL_BEAM_SQUARED_TAYLOR_SUM"]
            .transpose(*moment_dims)
            .values
        )
        supported = valid_effective_pb.transpose(*pixel_dims).values
        if "MVC_RESIDUAL_BEAM_SUPPORTED" in contributions:
            channel_support = contributions["MVC_RESIDUAL_BEAM_SUPPORTED"]
            if channel_support.dtype != np.bool_:
                raise TypeError("Cached MVC channel support must be Boolean.")
            if (
                channel_support.attrs.get("n_taylor_terms", n_taylor_terms)
                != n_taylor_terms
            ):
                raise ValueError(
                    "Cached MVC channel support uses a different Taylor order."
                )
        else:
            # Raw map/reduce contributions still carry additive integer counts.
            # Only the global append may replace them with this fixed-order mask.
            channel_support = (
                contributions["MVC_RESIDUAL_BEAM_CHANNEL_COUNT"] >= n_taylor_terms
            )
        determined = supported & channel_support.transpose(*pixel_dims).values
        # Keep xarray and persistent NumPy products in canonical
        # spectral-before-polarization order. Only these private solver views
        # move the Taylor axes to the end as required by np.linalg.solve.
        gram = np.moveaxis(beam_squared[:, hankel, ...], (1, 2), (-2, -1))
        gram[~determined] = np.eye(n_taylor_terms)
        numerator_solver = np.moveaxis(numerator.values, 1, -1)
        coefficients = np.linalg.solve(
            gram,
            np.where(determined[..., None], numerator_solver, 0.0)[..., None],
        )[..., 0]
        flat = supported & ~determined & (beam_squared[:, 0] > 0.0)
        np.divide(
            numerator_solver[..., 0],
            beam_squared[:, 0],
            out=coefficients[..., 0],
            where=flat,
        )
        spectral_moments = (
            (contributions["MVC_RESIDUAL_WEIGHT_TAYLOR_SUM"] / residual_sum)
            .transpose("time", "psf_taylor_order", "polarization")
            .values[:, hankel, :]
        )
        residual_taylor = (
            contributions["MVC_RESIDUAL_TAYLOR_NUMERATOR"].copy(
                data=np.einsum("tijp,tplmj->tiplm", spectral_moments, coefficients)
            )
            * effective_primary_beam
        ).where(valid_effective_pb, 0.0)
        psf_taylor = None
        if "MVC_PSF_TAYLOR_NUMERATOR" in contributions:
            psf_taylor = (
                contributions["MVC_PSF_TAYLOR_NUMERATOR"]
                / contributions["MVC_PSF_WEIGHT_SUM"]
            )
    else:
        # CASA's R'_nu = Abar * R_nu / A_nu correction cancels the A_nu and
        # Abar factors introduced by its subsequent cube-to-Taylor residual sum.
        residual_taylor = (
            contributions["MVC_RESIDUAL_TAYLOR_NUMERATOR"] / residual_sum
        ).where(valid_effective_pb, 0.0)

        psf_taylor = None
        if "MVC_PSF_TAYLOR_NUMERATOR" in contributions:
            psf_sum = contributions["MVC_PSF_WEIGHT_SUM"]
            psf_taylor = (
                contributions["MVC_PSF_TAYLOR_NUMERATOR"]
                / (psf_sum * effective_primary_beam)
            ).where(valid_effective_pb, 0.0)

    output_dtype = np.dtype(contributions.attrs.get("mvc_output_dtype", "float64"))
    residual_taylor = residual_taylor.astype(output_dtype, copy=False)
    effective_primary_beam = effective_primary_beam.astype(output_dtype, copy=False)
    if psf_taylor is not None:
        psf_taylor = psf_taylor.astype(output_dtype, copy=False)

    residual_taylor.attrs = {
        "description": "MVC Taylor residual normal-equation right-hand sides.",
        "continuum_mode": "mvc",
        "reference_frequency": contributions.attrs.get("reference_frequency"),
        "n_taylor_terms": contributions.attrs.get("n_taylor_terms"),
        "primary_beam_limit": primary_beam_limit,
        "mvc_model_update_approximation": contributions.attrs.get(
            "mvc_model_update_approximation", "local_beam_moments"
        ),
    }
    effective_primary_beam.attrs = {
        "description": "Imaging-weighted effective primary beam for MVC.",
        "continuum_mode": "mvc",
        "primary_beam_limit": primary_beam_limit,
        "mvc_model_update_approximation": contributions.attrs.get(
            "mvc_model_update_approximation", "local_beam_moments"
        ),
    }
    if psf_taylor is not None:
        psf_taylor.attrs = {
            "description": "MVC Taylor PSF/Hessian planes formed in map tasks.",
            "type": "point_spread_function",
            "continuum_mode": "mvc",
            "reference_frequency": contributions.attrs.get("reference_frequency"),
            "n_taylor_terms": contributions.attrs.get("n_taylor_terms"),
            "n_psf_taylor_terms": psf_taylor.sizes["psf_taylor_order"],
            "primary_beam_limit": primary_beam_limit,
            "mvc_model_update_approximation": contributions.attrs.get(
                "mvc_model_update_approximation", "local_beam_moments"
            ),
        }

    return residual_taylor, psf_taylor, effective_primary_beam
