import numpy as np
import xarray as xr

from astroviper.processing_functions import fft
from astroviper.processing_functions.image_analysis.make_mask import (
    primary_beam_support,
)
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)
from astroviper.utils.io.planes_without_fit import fill_planes_without_fit
from astroviper.utils.param_docs import shares_param_docs

# FWHM = 2 * sqrt(2 * ln 2) * sigma. Matches the factor used by the PSF Gaussian
# fit (astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit)
# so a beam built here round-trips back to the same [major, minor, pa].
FWHM_factor = 2.0 * np.sqrt(2.0 * np.log(2.0))


# -----------------------------------------------------------------------------
# Runtime restoration product roles
# -----------------------------------------------------------------------------


def _restored_sky_groups(restoration_output, apparent_group):
    """Map the selected public sky variables to their data groups."""
    groups = {}
    if restoration_output in ("primary_beam_corrected", "both"):
        groups["SKY_PRIMARY_BEAM_CORRECTED_RESTORED"] = (
            "primary_beam_corrected_restored"
        )
    if restoration_output in ("apparent", "both"):
        if apparent_group == "primary_beam_corrected_restored":
            raise ValueError(
                "The primary_beam_corrected_restored group is reserved for corrected images"
            )
        groups["SKY_RESTORED"] = apparent_group
    return groups


def resolve_restoration_product(img_xds, data_group_name, role):
    """Resolve a required restoration role without reading or modifying pixels.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image products and their data-group registrations.
    data_group_name : str
        Group containing the requested role.
    role : str
        Logical role, such as sky, restoring-beam parameters, or primary beam.

    Returns
    -------
    str
        Existing variable name. No data-group entries or defaults are inserted.

    Raises
    ------
    KeyError
        If the data group, required role, or referenced variable is missing.
    """
    # --- Required data group ---
    groups = img_xds.attrs.get("data_groups", {})
    if data_group_name not in groups:
        raise KeyError(
            f"Restoration data group {data_group_name!r} is missing. "
            f"Available groups are {list(groups)}."
        )

    # --- Registered role ---
    variable_name = groups[data_group_name].get(role)
    if variable_name is None:
        raise KeyError(
            f"Restoration data group {data_group_name!r} does not define {role!r}."
        )

    # --- Actual product availability ---
    if variable_name not in img_xds:
        raise KeyError(
            f"Restoration variable {variable_name!r} for role {role!r} "
            f"in data group {data_group_name!r} is missing."
        )
    return variable_name


# -----------------------------------------------------------------------------
# Clean-beam kernels and plane restoration
# -----------------------------------------------------------------------------


def elliptical_gaussian_kernel(ny, nx, major_fwhm_pix, minor_fwhm_pix, pa, dtype):
    """Unit-peak elliptical Gaussian on an ``(ny, nx)`` pixel grid, centered.

    The kernel is centred on pixel ``(ny // 2, nx // 2)`` with a peak value of
    ``1.0`` (so convolving a model in Jy/pixel yields a restored image in
    Jy/beam). The orientation convention matches
    :func:`~astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit.point_spread_function_gaussian_fit`:
    that fit reports the position angle of the major axis measured from the
    ``m`` (axis 1) towards the ``l`` (axis 0) pixel axis, i.e. the major axis
    lies along ``(sin pa, -cos pa)`` in ``(l-index, m-index)`` space.  A beam
    built here from a fitted ``[major, minor, pa]`` therefore round-trips back
    to the same parameters through that fit (verified in the unit tests).

    Parameters
    ----------
    ny, nx : int
        Image dimensions along ``l`` (axis 0) and ``m`` (axis 1).
    major_fwhm_pix, minor_fwhm_pix : float
        Major/minor axis FWHM in **pixels**.
    pa : float
        Position angle in radians.
    dtype : numpy dtype
        Output dtype (the image dtype, e.g. ``float32``).

    Returns
    -------
    numpy.ndarray
        ``(ny, nx)`` unit-peak elliptical Gaussian.
    """
    # Work at the image dtype (never below float32): pixel offsets are exact in
    # float32 up to 2^24 and the Gaussian argument only needs ~7 significant
    # digits, while full-plane float64 temporaries cost ~1 GB each at 11 250².
    work_dtype = np.result_type(dtype, np.float32)
    di = (np.arange(ny, dtype=work_dtype) - ny // 2)[:, None]
    dj = (np.arange(nx, dtype=work_dtype) - nx // 2)[None, :]

    # point_spread_function_gaussian_fit measures the position angle from the m
    # axis (axis 1) towards the l axis (axis 0), the complement of the angle in
    # the rotated-coordinate form below, so build the beam at (pi/2 - pa). With
    # this the major axis lies along (sin pa, -cos pa) and a beam built from a
    # fitted [major, minor, pa] reproduces that fit.
    theta = 0.5 * np.pi - pa
    # Python-float scalars: NumPy-2 promotion keeps work_dtype planes at
    # work_dtype for python-float operands, but a np.float64 scalar would
    # silently promote every float32 plane back to float64.
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))
    sigma_major = float(major_fwhm_pix) / FWHM_factor
    sigma_minor = float(minor_fwhm_pix) / FWHM_factor

    # Project onto the beam's principal axes (major along (cos theta, -sin theta))
    # and accumulate the Gaussian argument in place, so peak scratch is two
    # (ny, nx) planes at work_dtype (the broadcasts of di/dj are the only
    # full-plane allocations).
    u = di * cos_t - dj * sin_t  # major-axis coordinate (pixels)
    u /= sigma_major
    u *= u
    v = di * sin_t + dj * cos_t  # minor-axis coordinate (pixels)
    v /= sigma_minor
    v *= v
    u += v
    del v
    u *= -0.5
    np.exp(u, out=u)
    return u.astype(dtype, copy=False)


def _inverse_rfft2(spectrum, shape, workers, fft_backend="scipy"):
    """The inverse real transform of ``spectrum`` to ``shape`` in the library
    ``fft_backend`` names; under ``"scipy"``
    ``scipy.fft.irfft2(spectrum, s=shape, workers=workers)``, element for
    element, without its hidden temporary. ``spectrum`` is overwritten.

    scipy's two-axis inverse real FFT (pocketfft in scipy 1.17, ducc0 in
    1.18) runs the complex inverse transform along the first axis into a
    temporary copy of the whole half spectrum, allocated in C++ (one image
    plane that tracemalloc does not see), then the complex-to-real transform
    along the last axis, scaled by ``1 / (ny * nx)``. The same two transforms
    are done here, the first in place in ``spectrum``, both unscaled
    (``norm="forward"`` of an inverse transform), and the result is then
    multiplied by the factor scipy computes, ``1 / (ny * nx)`` in long double
    rounded to the image dtype: the same operations on the same values, so
    the same result, without the temporary.
    """
    ny, nx = shape
    spectrum = fft.ifft(
        spectrum,
        axis=-2,
        norm="forward",
        overwrite_x=True,
        processing_function_threads=workers,
        fft_backend=fft_backend,
    )
    image = fft.irfft(
        spectrum,
        n=nx,
        axis=-1,
        norm="forward",
        processing_function_threads=workers,
        fft_backend=fft_backend,
    )
    image *= image.dtype.type(np.longdouble(1) / np.longdouble(ny * nx))
    return image


@shares_param_docs
def clean_beam_kernel_ft(
    beam_params, ny, nx, delta, dtype, workers, fft_backend="scipy"
):
    """FFT of the centred clean beam of one frequency, ``None`` without a beam.

    ``beam_params`` are ``[major, minor, pa]`` (FWHM and position angle in
    radians) and ``delta`` the pixel size in radians. A fit that is not finite
    or not positive has no clean beam.

    Parameters
    ----------
    beam_params : array_like
        ``[major, minor, pa]`` of the clean beam: FWHM of the major and minor
        axes and position angle, in radians.
    ny : int
        Number of pixels along ``l`` (axis 0).
    nx : int
        Number of pixels along ``m`` (axis 1).
    delta : float
        Pixel size in radians.
    dtype : numpy dtype
        Dtype of the beam plane, the image dtype (e.g. ``float32``).
    workers : int
        Threads handed to the library of ``fft_backend``; ``"numpy"`` runs one.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.

    Returns
    -------
    numpy.ndarray or None
        ``(ny, nx // 2 + 1)`` half spectrum of the unit-peak beam of
        :func:`elliptical_gaussian_kernel`, its centre ``(ny // 2, nx // 2)``
        shifted to the origin, complex in the precision of ``dtype``; ``None``
        when ``major``, ``minor`` or ``pa`` is not finite or an axis is not
        positive.
    """
    major, minor, pa = (float(x) for x in beam_params)
    if not np.isfinite([major, minor, pa]).all() or major <= 0 or minor <= 0:
        return None
    kernel = elliptical_gaussian_kernel(ny, nx, major / delta, minor / delta, pa, dtype)
    # centre shifted to the origin; only the transform is kept
    return fft.rfft2(
        fft.ifftshift(kernel),
        processing_function_threads=workers,
        fft_backend=fft_backend,
    )


@shares_param_docs
def convolve_with_clean_beam(plane, kernel_ft, workers, fft_backend="scipy"):
    """``plane`` convolved with the clean beam whose transform is ``kernel_ft``.

    A real FFT at the dtype of the plane; the spectrum is multiplied in place
    and inverse transformed with :func:`_inverse_rfft2`, so at most the
    spectrum and the output are live besides the plane.

    Parameters
    ----------
    plane : numpy.ndarray
        Real ``(ny, nx)`` plane; not modified.
    kernel_ft : numpy.ndarray
        ``(ny, nx // 2 + 1)`` half spectrum of the clean beam on the grid of
        ``plane``, from :func:`clean_beam_kernel_ft`.
    workers : int
        Threads handed to the library of ``fft_backend``; ``"numpy"`` runs one.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.

    Returns
    -------
    numpy.ndarray
        The circular convolution, ``(ny, nx)``, in the precision of ``plane``.
    """
    ny, nx = plane.shape
    plane_ft = fft.rfft2(
        plane, processing_function_threads=workers, fft_backend=fft_backend
    )
    np.multiply(plane_ft, kernel_ft, out=plane_ft)
    return _inverse_rfft2(plane_ft, (ny, nx), workers, fft_backend)


def _multiply_by_correcting_transform(spectrum, covariance_pixels, area_ratio, nx):
    """Multiply an ``rfft2`` half spectrum in place by the correcting transform.

    ``H(f) = r exp(-2 pi^2 f^T D f)``, with ``D`` (``covariance_pixels``) the
    covariance of the correcting Gaussian in pixels^2 of the ``(l index,
    m index)`` frame, ``r`` the area ratio, and ``f`` the frequencies of the
    spectrum in cycles per pixel (``fftfreq`` along ``l``, ``rfftfreq(nx)``
    along ``m``). The exponent is evaluated for 256 rows at a time in one
    float64 buffer and cast to the real dtype of the spectrum for the
    multiplication. ``H`` below ``tiny / eps**2`` of that dtype is zero, so that
    neither it nor its products with the spectrum are subnormal (slow on x86).
    """
    (c00, c01), (_, c11) = covariance_pixels
    f0 = fft.fftfreq(spectrum.shape[0])
    f1 = fft.rfftfreq(nx)
    cross = 2.0 * c01 * f1
    along_m = c11 * f1 * f1
    real = np.finfo(spectrum.dtype)
    floor = np.log(real.tiny) - 2.0 * np.log(real.eps) - np.log(area_ratio)
    exponent = np.empty((min(256, f0.size), f1.size))
    for start in range(0, f0.size, 256):
        rows = f0[start : start + 256]
        block = exponent[: rows.size]
        np.multiply(rows[:, None], cross, out=block)
        block += along_m
        block += (c00 * rows * rows)[:, None]
        block *= -2.0 * np.pi**2
        block[block < floor] = -np.inf
        np.exp(block, out=block)
        block *= area_ratio
        spectrum[start : start + rows.size] *= block.astype(real.dtype, copy=False)


def _correcting_spectrum(
    residual_plane, covariance_pixels, area_ratio, workers, fft_backend="scipy"
):
    """``rfft2`` of a residual plane times the correcting transform.

    Non-finite residual pixels are zero for the transform, in a copy freed
    right after it. Returns the spectrum and whether every pixel is finite.
    """
    finite = bool(np.isfinite(residual_plane).all())
    spectrum = fft.rfft2(
        residual_plane
        if finite
        else np.where(np.isfinite(residual_plane), residual_plane, 0),
        processing_function_threads=workers,
        fft_backend=fft_backend,
    )
    _multiply_by_correcting_transform(
        spectrum, covariance_pixels, area_ratio, residual_plane.shape[1]
    )
    return spectrum, finite


def _residual_to_beam(
    residual_plane, covariance_pixels, area_ratio, workers, fft_backend="scipy"
):
    """``R (*) K``: a residual plane taken to the target beam, as a new plane.

    ``D = 0`` scales the residual by the area ratio without a transform.
    Otherwise non-finite residual pixels are NaN in the result.
    """
    if not covariance_pixels.any():
        return residual_plane * residual_plane.dtype.type(area_ratio)
    spectrum, finite = _correcting_spectrum(
        residual_plane, covariance_pixels, area_ratio, workers, fft_backend
    )
    plane = _inverse_rfft2(spectrum, residual_plane.shape, workers, fft_backend)
    del spectrum
    if not finite:
        plane[~np.isfinite(residual_plane)] = np.nan
    return plane


@shares_param_docs
def primary_beam_corrected_plane(
    primary_beam_plane,
    primary_beam_limit,
    model_plane,
    residual_plane,
    kernel_ft=None,
    workers=1,
    out=None,
    fft_backend="scipy",
):
    """One plane of the primary beam corrected restored image.

    With ``P`` the (power) primary beam, ``M`` the model, ``R`` the residual
    and ``B`` the clean beam, the corrected plane is ``(M / P) * B + R / P``:
    the model is divided by the primary beam where it is a pixel value and
    then convolved with the clean beam, so a model that represents the
    apparent sky ``I P`` gives the true sky convolved with the clean beam,
    ``I * B``, exactly. Pixels where the primary beam is at or below
    ``primary_beam_limit`` are blanked with NaN, and the model is taken as
    zero there before the convolution. Non-finite and non-positive beam
    values are always blanked.

    CASA's ``pbcor`` divides the restored image instead, ``(M * B + R) / P``,
    which differs from this wherever the primary beam changes across the
    clean beam.

    Parameters
    ----------
    primary_beam_plane : numpy.ndarray
        The primary beam power of the plane.
    primary_beam_limit : float
        Absolute primary-beam power cutoff in [1e-3, 1].
    model_plane, residual_plane : numpy.ndarray
        Model and residual of the plane.
    kernel_ft : numpy.ndarray, optional
        Transform of the clean beam from :func:`clean_beam_kernel_ft`;
        ``None`` (no clean beam) leaves the divided model unconvolved, as the
        restore step leaves the model unrestored.
    workers : int, optional
        Threads handed to the library of ``fft_backend``; ``"numpy"`` runs one.
    out : numpy.ndarray, optional
        Plane, at the dtype of the residual plane, the result is written to;
        a new one by default.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.

    Returns
    -------
    numpy.ndarray
        The corrected plane, at the dtype of the residual plane (``out`` when
        given).
    """
    from astroviper.processing_functions.imaging.config_check.predicates import (
        check_primary_beam_limit,
    )

    check_primary_beam_limit(primary_beam_limit, corrected_restore=True)
    inside = primary_beam_support(primary_beam_plane, primary_beam_limit)
    if out is None:
        out = np.empty(residual_plane.shape, dtype=residual_plane.dtype)
    # the model divided by the primary beam inside the cutoff, zero outside
    out.fill(0)
    np.divide(model_plane, primary_beam_plane, out=out, where=inside)
    convolve = kernel_ft is not None and out.any()
    if convolve:
        # only the spectrum of the divided model is kept; ``out`` is reused
        scaled = fft.rfft2(
            out, processing_function_threads=workers, fft_backend=fft_backend
        )
        np.multiply(scaled, kernel_ft, out=scaled)
    else:
        scaled = out.copy()
    out.fill(np.nan)
    np.divide(residual_plane, primary_beam_plane, out=out, where=inside)
    del inside
    if convolve:
        scaled = _inverse_rfft2(scaled, out.shape, workers, fft_backend)
    # NaN outside the cutoff stays NaN
    out += scaled
    return out


def elliptical_gaussian_uv_taper(u, v, major, minor, pa):
    """Analytic visibility taper of an elliptical-Gaussian sky component.

    The Fourier transform of the same elliptical Gaussian that
    :func:`elliptical_gaussian_kernel` evaluates on the image plane (restore's
    clean beam), normalised to a **unit-total-flux** component, so the taper is
    1 at ``(u, v) = (0, 0)`` and multiplying a point source's visibilities by it
    turns the point source into a Gaussian of the same integrated flux::

        T(u, v) = exp(-(pi^2 / (4 ln 2)) * [ major^2 (u sin pa + v cos pa)^2
                                           + minor^2 (u cos pa - v sin pa)^2 ])

    This is the single source of truth the simulation subdomain uses to
    simulate Gaussian sources (no duplicated Gaussian parametrisation); the
    unit tests pin it to the FFT of :func:`elliptical_gaussian_kernel`, so the
    two cannot drift apart.  In sky coordinates the major axis lies along
    ``(sin pa, cos pa)`` in ``(l, m)`` -- position angle measured from the
    ``+m`` axis towards the ``+l`` axis -- which is the same beam that
    ``[major, minor, pa]`` describes in ``BEAM_FIT_PARAMS`` / the restore step
    (their pixel-index convention differs only by the sign of the ``l`` axis,
    under which the Gaussian is invariant).

    Parameters
    ----------
    u, v : numpy.ndarray (broadcastable), wavelengths
        Baseline coordinates in units of the observing wavelength.
    major, minor : float, radians
        FWHM of the major and minor axes on the sky.
    pa : float, radians
        Position angle of the major axis.

    Returns
    -------
    numpy.ndarray
        Broadcast shape of ``u`` and ``v``; real taper in ``(0, 1]``.

    See Also
    --------
    elliptical_gaussian_kernel : the image-plane form (unit peak).
    """
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    sin_pa = float(np.sin(pa))
    cos_pa = float(np.cos(pa))
    factor = np.pi**2 / (4.0 * np.log(2.0))
    return np.exp(
        -factor
        * (
            (float(major) * (u * sin_pa + v * cos_pa)) ** 2
            + (float(minor) * (u * cos_pa - v * sin_pa)) ** 2
        )
    )


def divide_taylor_polynomials(
    apparent_da,
    primary_beam_taylor_da,
    limit=0.2,
    outside_value=None,
):
    """Recover intrinsic Taylor coefficients from ``J(x) = A(x) I(x)``.

    Coefficients are solved recursively,

    ``I_t = (J_t - sum(A_p I_(t-p), p=1..t)) / A_0``.

    Pixels whose zeroth-order beam is non-finite or at or below
    ``limit`` receive ``outside_value`` in every output coefficient. Restored
    residuals use NaN; models use zero so masked model pixels do not
    contaminate the clean-beam FFT.

    Parameters
    ----------
    apparent_da : xarray.DataArray
        Apparent coefficients ``J_t`` with the dimensions ``time``,
        ``taylor_term``, ``polarization``, ``l`` and ``m``, in any order.
    primary_beam_taylor_da : xarray.DataArray
        Primary-beam coefficients ``A_t`` with the same dimensions, the
        ``time``, ``polarization``, ``l`` and ``m`` sizes of ``apparent_da``
        and at least its number of ``taylor_term``, matched by position.
    limit : float, optional
        Cutoff of ``A_0``. Default ``0.2``.
    outside_value : float, optional
        Value of every coefficient outside the cutoff and of every coefficient
        that is not finite; ``None`` (default) gives NaN.

    Returns
    -------
    xarray.DataArray
        Intrinsic coefficients ``I_t`` with the dimensions, coordinates and
        dtype of ``apparent_da``, and its attributes plus
        ``primary_beam_correction="taylor_polynomial_division"`` and
        ``primary_beam_limit`` (``limit``).

    Raises
    ------
    ValueError
        If either input lacks one of the five dimensions, the beam has fewer
        Taylor terms than ``apparent_da``, or a ``time``, ``polarization``,
        ``l`` or ``m`` size differs.
    """
    if outside_value is None:
        outside_value = np.nan

    image_dims = ("time", "taylor_term", "polarization", "l", "m")
    missing_image_dims = [dim for dim in image_dims if dim not in apparent_da.dims]
    missing_beam_dims = [
        dim for dim in image_dims if dim not in primary_beam_taylor_da.dims
    ]
    if missing_image_dims or missing_beam_dims:
        raise ValueError(
            "Taylor polynomial division requires dimensions "
            f"{image_dims}; image missing {missing_image_dims}, beam missing "
            f"{missing_beam_dims}."
        )

    apparent = apparent_da.transpose(*image_dims)
    primary_beam = primary_beam_taylor_da.transpose(*image_dims)
    if primary_beam.sizes["taylor_term"] < apparent.sizes["taylor_term"]:
        raise ValueError(
            "PRIMARY_BEAM_TAYLOR must contain at least as many coefficients as "
            "the apparent-sky Taylor stack."
        )
    for dimension in ("time", "polarization", "l", "m"):
        if primary_beam.sizes[dimension] != apparent.sizes[dimension]:
            raise ValueError(
                f"PRIMARY_BEAM_TAYLOR {dimension!r} size does not match the image."
            )

    # This triangular division is exact for coefficients of the full formal
    # Taylor series. In MFS, however, J and A are independent finite-order
    # weighted fits over the selected band. Fitting, truncating, and dividing
    # do not commute: omitted orders can alias differently into the retained
    # coefficients and bias I_0, alpha, and especially beta. The effect grows
    # with fractional bandwidth and off-axis beam chromaticity, and can be much
    # larger when the reference frequency is away from the weighted band
    # centre; a flat intrinsic spectrum remains exact.
    apparent_values = np.asarray(apparent.values)
    beam_values = np.asarray(primary_beam.values)
    intrinsic = np.empty_like(apparent_values)
    beam_zero = beam_values[:, 0]
    supported = primary_beam_support(beam_zero, limit)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for order in range(apparent.sizes["taylor_term"]):
            coefficient = apparent_values[:, order].copy()
            for beam_order in range(1, order + 1):
                coefficient -= (
                    beam_values[:, beam_order] * intrinsic[:, order - beam_order]
                )
            intrinsic[:, order] = np.where(
                supported,
                coefficient / beam_zero,
                outside_value,
            )
    intrinsic[~np.isfinite(intrinsic)] = outside_value
    result = apparent.copy(data=intrinsic).transpose(*apparent_da.dims)
    result.attrs = apparent_da.attrs.copy()
    result.attrs.update(
        {
            "primary_beam_correction": "taylor_polynomial_division",
            "primary_beam_limit": float(limit),
        }
    )
    return result


def _cube_planes_without_data(image, data_group_name):
    """Identify empty cube planes from their zero PSF gridding weight.

    Parameters
    ----------
    image : xarray.Dataset
        Cube with its UV sampling normalization in the Stokes basis.
    data_group_name : str
        Data group registering the UV sampling normalization.

    Returns
    -------
    numpy.ndarray or None
        Boolean mask with shape ``(time, frequency)``. Without the weight sum
        or Stokes I, there is no evidence that a missing fit means no data.
    """
    name = (
        image.attrs.get("data_groups", {})
        .get(data_group_name, {})
        .get("uv_sampling_normalization")
    )
    if name is None or name not in image:
        return None
    weights = image[name]
    dims = ("time", "frequency", "polarization")
    if set(weights.dims) != set(dims) or "I" not in weights.polarization.values:
        return None
    # Stokes I is the sum of the parallel-hand contributions (up to scale);
    # a difference such as Stokes Q alone could be zero even with data.
    return np.all(weights.transpose(*dims).values == 0.0, axis=-1)


def _correcting_transforms(
    beam, restoring_beam, pixel_size, plane_coordinate=None, *, empty_planes=None
):
    """The correcting transform of every plane whose residual goes to the target.

    Parameters
    ----------
    beam : numpy.ndarray
        PSF beams ``(time, plane, 3)``: ``[major, minor, pa]`` in radians.
    restoring_beam : array_like
        Target ``[major, minor, pa]`` in radians.
    pixel_size : float
        Absolute image-cell size in radians.
    plane_coordinate : tuple, optional
        ``(name, values)`` of the plane axis, by which the error names the
        planes; their indices by default.
    empty_planes : numpy.ndarray, optional
        Boolean ``(time, plane)`` mask of planes known to have no usable data.

    Returns
    -------
    dict
        ``(time, plane)`` to ``(covariance_pixels, area_ratio)`` of
        :func:`_multiply_by_correcting_transform`. A plane whose PSF beam is
        the target needs no transform, nor does a known empty plane. For a
        nonempty plane, a missing fit or an impossible target raises ValueError.
    """
    from astroviper.processing_functions.image_analysis.common_beam import (
        correcting_covariance,
    )

    covariance, area_ratio, state = correcting_covariance(beam, restoring_beam)
    _check_target_planes(beam, restoring_beam, state, plane_coordinate, empty_planes)
    transforms = {}
    for index in np.ndindex(beam.shape[:2]):
        if empty_planes is not None and empty_planes[index]:
            continue
        if covariance[index].any() or area_ratio[index] != 1.0:
            transforms[index] = (
                covariance[index] / pixel_size**2,
                float(area_ratio[index]),
            )
    return transforms


def check_cube_restoring_beam(image, restoring_beam, data_group_name):
    """Check the target against all fitted, nonempty time/frequency planes."""
    from astroviper.processing_functions.image_analysis.common_beam import (
        correcting_covariance,
    )

    group = image.attrs["data_groups"][data_group_name]
    beam = image[group["beam_fit_params_point_spread_function"]].values[:, :, 0]
    _, _, state = correcting_covariance(beam, restoring_beam)
    _check_target_planes(
        beam,
        restoring_beam,
        state,
        ("frequency in Hz", image.frequency.values),
        _cube_planes_without_data(image, data_group_name),
        time_coords=image.time.values,
    )


def _check_target_planes(
    beam, target, state, plane_coordinate, empty_planes, *, time_coords=None
):
    from astroviper.processing_functions.image_analysis.common_beam import growth_factor

    usable = True if empty_planes is None else ~empty_planes
    missing = np.argwhere((state == "no fit") & usable)
    outside = np.where((state == "not contained") & usable)
    if not len(missing) and not len(outside[0]):
        return

    axis, coords = plane_coordinate or ("plane index", range(beam.shape[1]))

    def location(time, plane):
        label = (
            f"time index {time}"
            if time_coords is None
            else f"time {time_coords[time]} (index {time})"
        )
        return f"({label}, {axis} {coords[plane]})"

    message = f"restoring_beam {list(map(float, target))} rad cannot be achieved."
    if len(outside[0]):
        factors = growth_factor(beam[outside], target)
        worst = int(np.argmax(factors))
        plane = location(outside[0][worst], outside[1][worst])
        message += f" Maximum growth factor for both target axes: {float(factors[worst])} at {plane}."
    if len(missing):
        message += (
            " Without a PSF fit: "
            + ", ".join(location(*index) for index in missing)
            + "."
        )
    raise ValueError(message)


def _restore_plane_to_beam(
    model_plane,
    residual_plane,
    kernel_ft,
    covariance_pixels,
    area_ratio,
    workers,
    apparent_plane=None,
    corrected_plane=None,
    primary_beam_plane=None,
    primary_beam_limit=0.2,
    fft_backend="scipy",
):
    """Restore one plane to the target beam into the given output planes.

    The apparent plane is ``M (*) B_T + R (*) K``: the model convolved with
    the target's clean beam (``kernel_ft``, ``None`` for a zero model) plus
    the residual taken to the target. The corrected plane is ``(M / P) (*)
    B_T + (R / P) (*) K``, NaN where the primary beam is at or below
    ``primary_beam_limit``: the residual, like the model, is divided by the
    primary beam before it is convolved, AstroVIPER's convention
    (:func:`primary_beam_corrected_plane`; CASA's ``pbcor`` divides the
    restored image). Both quotients are zero outside the cutoff for their
    transforms, so within a few widths of ``K`` of the cutoff the residual
    term leaves out the residual beyond it. ``D = 0`` scales the residual term
    by the area ratio without a transform. Non-finite residual pixels, and in
    the corrected plane pixels whose quotient overflows, are zero for the
    transform and NaN in the outputs; ``D = 0`` keeps them, as
    ``restoring_beam=None`` does. The corrected plane is made first, so the
    model plane may be the apparent output plane. An apparent plane alone is
    one inverse transform of its model and residual spectra; otherwise each
    term has its own inverse transform, so that, as without a target, at most
    one spectrum and one plane are live besides ``kernel_ft`` and the outputs.

    Returns
    -------
    float
        Wall-clock seconds spent on the corrected plane alone.
    """
    import time

    convolve_model = kernel_ft is not None and model_plane.any()
    if corrected_plane is None and covariance_pixels.any():
        # One inverse transform of rfft2(R) H + rfft2(M) B_T.
        spectrum, finite = _correcting_spectrum(
            residual_plane, covariance_pixels, area_ratio, workers, fft_backend
        )
        if convolve_model:
            model_spectrum = fft.rfft2(
                model_plane,
                processing_function_threads=workers,
                fft_backend=fft_backend,
            )
            model_spectrum *= kernel_ft
            spectrum += model_spectrum
            del model_spectrum
        apparent_plane[...] = _inverse_rfft2(
            spectrum, apparent_plane.shape, workers, fft_backend
        )
        del spectrum
        if not finite:
            apparent_plane[~np.isfinite(residual_plane)] = np.nan
        return 0.0

    corrected_seconds = 0.0
    if corrected_plane is not None:
        start = time.time()
        corrected_plane.fill(0)
        np.divide(
            model_plane,
            primary_beam_plane,
            out=corrected_plane,
            where=primary_beam_support(primary_beam_plane, primary_beam_limit),
        )
        if kernel_ft is not None and corrected_plane.any():
            corrected_plane[...] = convolve_with_clean_beam(
                corrected_plane, kernel_ft, workers, fft_backend
            )
        quotient = np.full_like(corrected_plane, np.nan)
        np.divide(
            residual_plane,
            primary_beam_plane,
            out=quotient,
            where=primary_beam_support(primary_beam_plane, primary_beam_limit),
        )
        if covariance_pixels.any():
            blank = ~np.isfinite(quotient)
            corrected_plane[blank] = np.nan
            quotient[blank] = 0
            del blank
            spectrum = fft.rfft2(
                quotient,
                processing_function_threads=workers,
                fft_backend=fft_backend,
            )
            del quotient
            _multiply_by_correcting_transform(
                spectrum, covariance_pixels, area_ratio, corrected_plane.shape[1]
            )
            corrected_plane += _inverse_rfft2(
                spectrum, corrected_plane.shape, workers, fft_backend
            )
            del spectrum
        else:
            quotient *= quotient.dtype.type(area_ratio)
            corrected_plane += quotient
            del quotient
        corrected_seconds = time.time() - start
    if apparent_plane is not None:
        if convolve_model:
            apparent_plane[...] = convolve_with_clean_beam(
                model_plane, kernel_ft, workers, fft_backend
            )
        else:
            apparent_plane.fill(0)
        apparent_plane += _residual_to_beam(
            residual_plane, covariance_pixels, area_ratio, workers, fft_backend
        )
    return corrected_seconds


@shares_param_docs
def restore_image_arrays(
    residual,
    model,
    beam,
    pixel_size,
    processing_function_threads=1,
    primary_beam=None,
    primary_beam_limit=0.2,
    output="apparent",
    consume_model=False,
    restoring_beam=None,
    plane_coordinate=None,
    fft_backend="scipy",
    *,
    empty_planes=None,
):
    """Restore generic image planes without assuming an axis coordinate name.

    Cube and continuum restoration both have arrays shaped as ``(time, plane,
    polarization, l, m)``; only the meaning of ``plane`` differs (frequency or
    Taylor term). This core owns their common clean-beam convolution, safe
    primary-beam division, cutoff masking, and output allocation.

    With ``restoring_beam`` planes with data are restored to that beam: the model is
    convolved with its clean beam, built once per call, and the residual is
    taken from the plane's beam to it (:func:`_restore_plane_to_beam`).
    Known empty planes require no convolution. Invalid native beams in any
    other plane or an impossible target cause an error before any output is written.

    Parameters
    ----------
    residual, model : numpy.ndarray
        Five-dimensional image arrays with identical shape.
    beam : numpy.ndarray
        Restoring-beam parameters ``[major, minor, pa]`` in radians, shape
        ``(time, plane, polarization, 3)``; those of polarization 0 restore
        every polarization.
    pixel_size : float
        Absolute image-cell size in radians.
    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels. A distributed application resolves ``0`` (auto) once, before
        its checks, to the CPUs per Dask worker thread of the host with the
        fewest, at least 1 (1 where these are not known, as under MPI), and
        warns when a host's worker threads times the count exceed its CPUs
        (see
        :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).
        Node tasks and processing functions do not resolve ``0``; those that
        check the count refuse it. Given a count below 1, a C++ kernel and the
        PSF fit run one thread, and the Python FFTs pass the count to scipy.fft
        and pyfftw, whose scipy interfaces refuse ``0`` and read a negative
        ``n`` (down to ``-os.cpu_count()``) as ``os.cpu_count() + 1 + n``.
        numpy.fft takes no count: under ``"numpy"`` the Python FFTs run one
        thread.
    primary_beam : numpy.ndarray, optional
        Primary-beam power with the same image-plane layout as ``residual``: its
        time, plane, ``l`` and ``m`` sizes, and one polarization or as many.
        Required for a primary-beam-corrected output.
    primary_beam_limit : float, optional
        Absolute beam cutoff at or below which corrected pixels are set to NaN.
        Corrected restoration requires a cutoff of at least 1e-3.
    output : {"apparent", "primary_beam_corrected", "both"}, optional
        Restored products to calculate.
    consume_model : bool, optional
        Reuse the model buffer for the apparent restored output when possible.
    restoring_beam : array_like, optional
        Target beam ``[major, minor, pa]`` in radians; ``None`` restores each
        plane with its own beam.
    plane_coordinate : tuple, optional
        ``(name, values)`` of the plane axis, by which the error of
        :func:`_correcting_transforms` names the planes; their indices by
        default.
    empty_planes : numpy.ndarray, optional
        Boolean ``(time, plane)`` mask of planes known to have no usable data.
        Used only with a target beam.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.

    Returns
    -------
    products : dict[str, numpy.ndarray]
        Requested arrays keyed by ``"apparent"`` and/or
        ``"primary_beam_corrected"``.
    timing : dict
        ``"apparent"`` and ``"primary_beam_corrected"``: wall-clock seconds
        spent on the apparent and corrected calculations; ``"consumed_model"``:
        whether ``model`` holds the apparent output.

    Raises
    ------
    ValueError
        If ``output`` is not one of the three, ``residual`` is not
        five-dimensional or ``model`` has another shape, ``beam`` is not
        ``(time, plane, polarization, 3)``, or a corrected output has no
        ``primary_beam`` or one whose shape does not match.
    """
    import time

    allowed_outputs = {"apparent", "primary_beam_corrected", "both"}
    if output not in allowed_outputs:
        raise ValueError(
            f"output must be one of {sorted(allowed_outputs)}; received {output!r}."
        )
    if residual.ndim != 5 or model.shape != residual.shape:
        raise ValueError(
            "residual and model must be identically shaped five-dimensional arrays."
        )
    expected_beam_shape = residual.shape[:3] + (3,)
    if beam.shape != expected_beam_shape:
        raise ValueError(
            "beam must have shape (time, plane, polarization, 3); received "
            f"{beam.shape}, expected {expected_beam_shape}."
        )

    make_apparent = output in {"apparent", "both"}
    make_corrected = output in {"primary_beam_corrected", "both"}
    if make_corrected:
        from astroviper.processing_functions.imaging.config_check.predicates import (
            check_primary_beam_limit,
        )

        check_primary_beam_limit(primary_beam_limit, corrected_restore=True)
        if primary_beam is None:
            raise ValueError(
                "primary_beam is required for a primary-beam-corrected output."
            )
        if primary_beam.ndim != 5 or primary_beam.shape[:2] != residual.shape[:2]:
            raise ValueError(
                "primary_beam must have time and plane axes matching the image."
            )
        if primary_beam.shape[-2:] != residual.shape[-2:]:
            raise ValueError(
                "primary_beam spatial axes must match the image spatial axes."
            )
        if primary_beam.shape[2] not in (1, residual.shape[2]):
            raise ValueError(
                "primary_beam polarization must be singleton or match the image."
            )

    if restoring_beam is not None:
        transforms = _correcting_transforms(
            beam[:, :, 0],
            restoring_beam,
            pixel_size,
            plane_coordinate,
            empty_planes=empty_planes,
        )

    workers = processing_function_threads
    nt, nplane, npol, ny, nx = residual.shape
    consume = (
        make_apparent
        and consume_model
        and model.dtype == residual.dtype
        and model.flags.writeable
        and not np.shares_memory(model, residual)
    )
    apparent = model if consume else np.empty_like(residual) if make_apparent else None
    corrected = np.empty_like(residual) if make_corrected else None
    apparent_seconds = 0.0
    corrected_seconds = 0.0
    total_start = time.time()
    if restoring_beam is not None:
        target_kernel_ft = (
            clean_beam_kernel_ft(
                restoring_beam,
                ny,
                nx,
                pixel_size,
                residual.dtype,
                workers,
                fft_backend,
            )
            if model.any()
            else None
        )

    for time_index in range(nt):
        for plane_index in range(nplane):
            if restoring_beam is None:
                kernel_ft = clean_beam_kernel_ft(
                    beam[time_index, plane_index, 0],
                    ny,
                    nx,
                    pixel_size,
                    residual.dtype,
                    workers,
                    fft_backend,
                )
                transform = None
            else:
                kernel_ft = (
                    None
                    if empty_planes is not None
                    and empty_planes[time_index, plane_index]
                    else target_kernel_ft
                )
                transform = transforms.get((time_index, plane_index))
            for polarization_index in range(npol):
                model_plane = model[time_index, plane_index, polarization_index]
                residual_plane = residual[time_index, plane_index, polarization_index]
                if transform is not None:
                    beam_polarization = (
                        polarization_index
                        if make_corrected and primary_beam.shape[2] == npol
                        else 0
                    )
                    corrected_seconds += _restore_plane_to_beam(
                        model_plane,
                        residual_plane,
                        kernel_ft,
                        *transform,
                        workers,
                        apparent_plane=(
                            apparent[time_index, plane_index, polarization_index]
                            if make_apparent
                            else None
                        ),
                        corrected_plane=(
                            corrected[time_index, plane_index, polarization_index]
                            if make_corrected
                            else None
                        ),
                        primary_beam_plane=(
                            primary_beam[time_index, plane_index, beam_polarization]
                            if make_corrected
                            else None
                        ),
                        primary_beam_limit=primary_beam_limit,
                        fft_backend=fft_backend,
                    )
                    continue
                # Corrected restoration must precede an apparent restoration
                # that consumes the model buffer.
                if make_corrected:
                    start = time.time()
                    beam_polarization = (
                        polarization_index if primary_beam.shape[2] == npol else 0
                    )
                    primary_beam_corrected_plane(
                        primary_beam[time_index, plane_index, beam_polarization],
                        primary_beam_limit,
                        model_plane,
                        residual_plane,
                        kernel_ft=kernel_ft,
                        workers=workers,
                        out=corrected[time_index, plane_index, polarization_index],
                        fft_backend=fft_backend,
                    )
                    corrected_seconds += time.time() - start

                if make_apparent:
                    start = time.time()
                    apparent_plane = apparent[
                        time_index, plane_index, polarization_index
                    ]
                    if kernel_ft is None or not model_plane.any():
                        apparent_plane[...] = residual_plane
                    else:
                        apparent_plane[...] = convolve_with_clean_beam(
                            model_plane, kernel_ft, workers, fft_backend
                        )
                        apparent_plane += residual_plane
                    apparent_seconds += time.time() - start

    total_seconds = time.time() - total_start
    if make_apparent:
        # Match the historical timing split: shared setup (notably the clean
        # beam FFT) belongs to restoration, while corrected plane work is
        # reported separately.
        apparent_seconds = total_seconds - corrected_seconds
    elif make_corrected:
        corrected_seconds = total_seconds

    products = {}
    if make_apparent:
        products["apparent"] = apparent
    if make_corrected:
        products["primary_beam_corrected"] = corrected
    return products, {
        "apparent": apparent_seconds,
        "primary_beam_corrected": corrected_seconds,
        "consumed_model": consume,
    }


def _restored_beam_variable(beam_da, beams):
    """``BEAM_FIT_PARAMS_SKY_RESTORED``: ``beams``, the beams the restore
    applied, broadcast to the PSF beam variable ``beam_da``, whose last
    dimension holds the parameters. That dimension is ``beam_params_label``,
    labelled as xradio's ``BeamFitParamsArray``, which its image writers
    require."""
    parameters = beam_da.dims[-1]
    return xr.DataArray(
        np.broadcast_to(np.asarray(beams, dtype=np.float64), beam_da.shape).copy(),
        dims=(*beam_da.dims[:-1], "beam_params_label"),
        coords={
            **{
                name: coordinate
                for name, coordinate in beam_da.coords.items()
                if parameters not in coordinate.dims
            },
            "beam_params_label": ["major", "minor", "pa"],
        },
        attrs={"type": "beam_fit_params_sky", "units": "rad"},
    )


@shares_param_docs
def restore_image(
    img_xds: xr.Dataset,
    image_data_group_in_residual_name: str = "residual",
    image_data_group_in_model_name: str = "model",
    image_data_group_out_restore_name: str = "restored",
    image_data_group_out_modified: dict | None = None,
    beam_fit_params_key: str = "beam_fit_params_point_spread_function",
    beam_polarization_index: int = 0,
    processing_function_threads: int = 1,
    consume_model: bool = False,
    restoration_output: str = "apparent",
    restoring_beam: list[float] | None = None,
    primary_beam_limit: float = 0.2,
    primary_beam_key: str = "primary_beam",
    overwrite: bool = True,
    fft_backend: str = "scipy",
    *,
    input_checked: bool = False,
):
    """Restore an image: model convolved with the clean beam plus the residual.

    For every frequency a 2-D elliptical Gaussian "clean beam" is built on the
    ``(l, m)`` plane from the ``[major, minor, pa]`` beam-fit parameters stored
    in the **residual** data group (the Gaussian fit to the point spread
    function; see the `CASA synthesized-beam definition
    <https://casadocs.readthedocs.io/en/stable/notebooks/casa-fundamentals.html#Definition-Synthesized-Beam>`_).
    The same beam is used for both polarizations of that frequency.  The beam is
    convolved (via FFT) with the sky in the **model** data group, and the sky in
    the **restored** output data group is that convolved model plus the sky in
    the residual data group::

        SKY_RESTORED = (clean_beam * SKY_MODEL) + SKY_RESIDUAL

    The clean beam is normalised to unit peak, so a model point source of flux
    ``F`` (Jy) becomes a Gaussian of peak ``F`` Jy/beam.

    With ``restoration_output="primary_beam_corrected"`` only the corrected
    image is made; ``"both"`` also retains the apparent image. The corrected
    image is stored as
    ``SKY_PRIMARY_BEAM_CORRECTED_RESTORED`` (role ``sky`` of the
    ``primary_beam_corrected_restored`` group): the model and the residual are divided by the
    primary beam before the convolution, ``(SKY_MODEL / P) * B + SKY_RESIDUAL
    / P``, which is exact for the model part (see
    :func:`primary_beam_corrected_plane`; CASA's ``pbcor`` divides the
    restored image instead).

    Corrected-only output does not allocate an apparent restored cube and
    leaves the input model intact even when ``consume_model=True``.

    Efficiency
    ----------
    The work is done plane by plane so no full-cube temporaries are allocated
    beyond the requested restored cubes.  The convolution is a real FFT in
    the library of ``fft_backend`` (the inverse done in two steps, the first
    in place, which under ``"scipy"`` give ``scipy.fft.irfft2``'s result
    without its hidden copy of the spectrum, see ``_inverse_rfft2``) at the
    image dtype (single-precision
    images stay single precision), and the clean beam's FFT is computed once per
    frequency and reused for every polarization (the beam plane itself is freed
    as soon as it is transformed).  Per polarization at most two extra planes
    are live at once -- the model spectrum, multiplied by the beam in place,
    and the inverse-transform output, with the residual added into the restored
    cube without a further temporary.  Without ``restoring_beam``, planes whose
    model is entirely zero skip the convolution (the restored plane is just the
    residual).  With ``restoring_beam`` the target's clean beam is transformed
    once per call, and every plane whose residual goes to the target costs one
    more transform pair per output (one more forward transform for the
    apparent output alone), its residual spectrum multiplied by the correcting
    transform in blocks of rows, with at most three planes besides the outputs
    live; a plane whose model is zero still takes its residual to the target.
    With ``consume_model=True`` and apparent output, its cube allocation is
    avoided: the model cube's buffer is reused and the model variable dropped.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset with dims ``(time, frequency, polarization, l, m)``
        containing the residual and model data groups (and the residual group's
        beam-fit parameters). Changed in place. Each requested restored sky
        variable is added with its own data group. It also
        gains the restored beam, ``BEAM_FIT_PARAMS_SKY_RESTORED`` unless
        ``image_data_group_out_modified`` names another variable (role
        ``beam_fit_params_sky`` of the restored group): the beams the restore
        applied, the target in every plane, or without one the PSF beam of
        ``beam_polarization_index`` in every polarization. Without a target, a
        plane without a fit, which no beam restores, holds the beam ``tclean``
        gives it, the first beam of largest area of the planes with a fit, and
        keeps its own when no plane has one.
    image_data_group_in_residual_name : str, optional
        Key of the residual input data group.  Supplies the residual sky
        (``"sky"`` role) and the clean-beam fit (``beam_fit_params_key`` role).
        Default ``"residual"``.
    image_data_group_in_model_name : str, optional
        Key of the model input data group.  Supplies the model sky (``"sky"``
        role) that is convolved with the clean beam.  Default ``"model"``.
    image_data_group_out_restore_name : str, optional
        Group for the apparent restored image (default ``"restored"``). The
        corrected image uses ``"primary_beam_corrected_restored"``.
    image_data_group_out_modified : dict, optional
        Role overrides layered on top of the residual group to form the restored
        group.  Default ``{"sky": "SKY_RESTORED"}`` so the restored sky is stored
        in the ``SKY_RESTORED`` data variable.  The restored beam goes to the
        variable of its ``"beam_fit_params_sky"`` entry,
        ``BEAM_FIT_PARAMS_SKY_RESTORED`` without one; like the restored sky, an
        existing variable of that name is refused unless ``overwrite``, and one
        that another data group names is always refused.
    beam_fit_params_key : str, optional
        Role key in the residual data group holding the ``[major, minor, pa]``
        beam-fit parameters (FWHM major/minor and position angle, in radians),
        with dims ``(time, frequency, polarization, beam_params)``.  Default
        ``"beam_fit_params_point_spread_function"``.
    beam_polarization_index : int, optional
        Polarization index of the beam-fit parameters used to build the clean
        beam (the same beam is applied to every polarization).  Default ``0``
        (Stokes I).
    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels. A distributed application resolves ``0`` (auto) once, before
        its checks, to the CPUs per Dask worker thread of the host with the
        fewest, at least 1 (1 where these are not known, as under MPI), and
        warns when a host's worker threads times the count exceed its CPUs
        (see
        :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).
        Node tasks and processing functions do not resolve ``0``; those that
        check the count refuse it. Given a count below 1, a C++ kernel and the
        PSF fit run one thread, and the Python FFTs pass the count to scipy.fft
        and pyfftw, whose scipy interfaces refuse ``0`` and read a negative
        ``n`` (down to ``-os.cpu_count()``) as ``os.cpu_count() + 1 + n``.
        numpy.fft takes no count: under ``"numpy"`` the Python FFTs run one
        thread.
    consume_model : bool, optional
        If ``True`` and apparent output is requested, that cube is written
        into the **model** variable's
        buffer instead of a freshly allocated cube (each model plane is fully
        read into its forward FFT before its slot is overwritten), and the
        model data variable is removed from ``img_xds`` afterwards — the model
        is destroyed.  Only set this when the model is not needed after the
        restore (e.g. it is not written to the output store).  Saves one full
        image cube of peak memory.  Requires the model and residual dtypes to
        match; otherwise a fresh cube is allocated as for ``False``.  Default
        ``False`` (model preserved).
    restoration_output : {"apparent", "primary_beam_corrected", "both"}, optional
        Restored products to compute. ``"apparent"`` (default) gives
        ``SKY_RESTORED``, ``"primary_beam_corrected"`` gives
        ``SKY_PRIMARY_BEAM_CORRECTED_RESTORED``, and ``"both"`` gives both.
    restoring_beam : list of float, optional
        ``None`` restores each plane with its own PSF fit [CASA ``tclean``
        ``restoringbeam=''``]. ``[major, minor, pa]`` (FWHM and position angle
        in radians, as ``BEAM_FIT_PARAMS``; ``major >= minor > 0``,
        ``|pa| <= pi``) restores planes with data to that beam as ``tclean`` does
        since CASA 5.6 (CAS-12148): the model is convolved with the unit-peak
        target beam, and the residual with the Gaussian that takes the plane's
        PSF beam to the target, times the ratio of the beam areas, so it is in
        Jy per target beam. SKY_RESIDUAL records the residual at the target beam,
        preserving the public restoration identity. In a cube, planes known
        to have no usable data from their zero UV sampling normalization
        are left untransformed. For all other planes, a missing native beam
        or a target that cannot contain it raises ValueError. Imaging checks
        this immediately after the PSF fit, before any model update; standalone
        restoration checks the supplied metadata before convolution. When a target
        beam is supplied, the cube imaging driver makes one extra preflight pass
        over the weights of all selected channels to check their PSF fits before
        creating the output image. With
        primary-beam correction, both native and target beams require a cutoff
        of at least 1e-3. Near a primary-beam null, division can amplify noise
        enough for float32 convolution errors to spread across the image. The
        beam is recorded as ``BEAM_FIT_PARAMS_SKY_RESTORED``. For
        ``tclean``'s ``restoringbeam='common'``, see
        :func:`~astroviper.processing_functions.image_analysis.common_beam.common_beam`.
    primary_beam_limit : float, optional
        Absolute primary-beam power cutoff (default 0.2). Corrected restoration
        requires at least 1e-3 and blanks pixels at or below the cutoff.
    primary_beam_key : str, optional
        Role key of the primary beam in the residual data group.  Default
        ``"primary_beam"``.
    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.
    overwrite : bool, optional
        If ``True`` an existing restored data group / output variable is
        overwritten.  Default ``True``.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.

    Returns
    -------
    return_df : pandas.DataFrame
        One-row timing frame with a ``T_restore`` column (wall-clock seconds of
        the clean-beam convolution), matching the other imaging processing
        functions, and a ``T_correct_sky_by_primary_beam`` column when a
        primary beam corrected image is made.

    Notes
    -----
    A square pixel grid (``|delta_l| == |delta_m|``) is assumed, as in the PSF
    Gaussian fit.  Frequencies whose beam-fit parameters are non-finite or
    non-positive have no defined clean beam; without ``restoring_beam`` their
    restored plane falls back to the residual (the model cannot be restored
    without a beam). With a target, a plane known to have no data does not
    need a transform; otherwise an undefined native beam or an impossible
    target raises ValueError before restoration.

    With ``restoring_beam`` the residual is multiplied in the uv plane by
    ``H = (Omega_T / Omega_p) exp(-2 pi^2 f^T D f)``, with ``D`` the covariance
    of the target minus that of the PSF beam (CASA Memo 10 in covariance form),
    which also holds for equal and touching beams. The corrected image is
    ``(SKY_MODEL / P) * B_T + (SKY_RESIDUAL / P) * K``: the residual too is
    divided by the primary beam before it is convolved, with both quotients
    zero outside the cutoff for the transforms, so within a few widths of K of
    the cutoff the corrected residual leaves out the residual beyond it.
    Non-finite residual pixels, and corrected pixels whose quotient overflows,
    are zero for the transform and NaN in the restored images; where ``D = 0``
    there is no transform, and they stay as with ``restoring_beam=None``. A
    small ``primary_beam_limit`` lets the large quotients near the nulls of the
    primary beam into the transform, and in single precision their rounding
    spreads over the corrected image.
    """

    from astroviper.processing_functions.imaging.config_check.predicates import (
        check_restoration_output,
    )

    check_restoration_output(restoration_output)
    sky_groups = _restored_sky_groups(
        restoration_output, image_data_group_out_restore_name
    )
    if img_xds.attrs.get("public_image_convention") == "flat_sky":
        from astroviper.processing_functions.imaging.imaging_conclude.finalize_image import (
            restore_finalized_image,
        )

        if image_data_group_out_modified is not None:
            raise ValueError(
                "Finalized image restoration uses canonical public product names"
            )
        if primary_beam_key != "primary_beam":
            raise ValueError("Finalized images use their registered primary_beam role")
        if not overwrite and (
            any(
                name in img_xds.attrs.get("data_groups", {})
                for name in sky_groups.values()
            )
            or any(
                name in img_xds
                for name in ("SKY_RESTORED", "SKY_PRIMARY_BEAM_CORRECTED_RESTORED")
            )
        ):
            raise FileExistsError("Restored public products already exist")
        restored, timing = restore_finalized_image(
            img_xds,
            restoration_output=restoration_output,
            restoring_beam=restoring_beam,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            beam_fit_params_key=beam_fit_params_key,
            beam_polarization_index=beam_polarization_index,
            image_data_group_in_residual_name=image_data_group_in_residual_name,
            image_data_group_in_model_name=image_data_group_in_model_name,
            image_data_group_out_restore_name=image_data_group_out_restore_name,
        )
        img_xds.update(restored)
        img_xds.attrs = restored.attrs
        return timing
    import pandas as pd

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check.predicates import (
            check_primary_beam_limit,
            check_restoration_output,
            check_restoring_beam,
            check_restoring_beam_within_image,
        )

        check_restoration_output(restoration_output)
        fft.check_fft_backend(fft_backend)
        check_primary_beam_limit(
            primary_beam_limit,
            corrected_restore=restoration_output in ("primary_beam_corrected", "both"),
        )
        if restoring_beam is not None:
            check_restoring_beam(restoring_beam)
            check_restoring_beam_within_image(
                restoring_beam,
                [img_xds.sizes["l"], img_xds.sizes["m"]],
                [
                    img_xds.l.values[1] - img_xds.l.values[0],
                    img_xds.m.values[1] - img_xds.m.values[0],
                ],
            )

    make_apparent = "SKY_RESTORED" in sky_groups
    correct = "SKY_PRIMARY_BEAM_CORRECTED_RESTORED" in sky_groups
    primary_sky = (
        "SKY_RESTORED" if make_apparent else "SKY_PRIMARY_BEAM_CORRECTED_RESTORED"
    )
    if image_data_group_out_modified is None:
        image_data_group_out_modified = {"sky": primary_sky}
    # The output-variable check of overwrite=False then covers the beam.
    image_data_group_out_modified = {
        "beam_fit_params_sky": "BEAM_FIT_PARAMS_SKY_RESTORED",
        **image_data_group_out_modified,
    }

    # Resolve every required runtime product before building output metadata.
    # A cube consumes the fitted beam directly and does not require a PSF.
    residual_sky_name = resolve_restoration_product(
        img_xds, image_data_group_in_residual_name, "sky"
    )
    model_sky_name = resolve_restoration_product(
        img_xds, image_data_group_in_model_name, "sky"
    )
    beam_name = resolve_restoration_product(
        img_xds, image_data_group_in_residual_name, beam_fit_params_key
    )
    empty_planes = None
    if restoring_beam is not None:
        empty_planes = _cube_planes_without_data(
            img_xds, image_data_group_in_residual_name
        )
        _correcting_transforms(
            img_xds[beam_name].values[:, :, beam_polarization_index],
            restoring_beam,
            abs(float(img_xds.l.values[1] - img_xds.l.values[0])),
            ("frequency in Hz", img_xds.frequency.values.tolist()),
            empty_planes=empty_planes,
        )
    if correct:
        primary_beam_name = resolve_restoration_product(
            img_xds, image_data_group_in_residual_name, primary_beam_key
        )

    # The restored outputs inherit the residual roles and share their clean beam.
    _, restored_group = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_residual_name,
        data_group_out_name=sky_groups[primary_sky],
        data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
    )
    # Even with overwrite, another group's restored sky keeps the beam it records.
    restored_beam_name = restored_group["beam_fit_params_sky"]
    groups_naming_beam = [
        name
        for name, group in img_xds.attrs["data_groups"].items()
        if name not in sky_groups.values() and restored_beam_name in group.values()
    ]
    if groups_naming_beam:
        raise ValueError(
            f"{restored_beam_name} is the beam of data group(s) {groups_naming_beam}; "
            "give this restore's beam another variable with "
            "image_data_group_out_modified['beam_fit_params_sky']."
        )
    restored_sky_name = restored_group["sky"]
    if correct:
        primary_beam = img_xds[primary_beam_name].values
        corrected_sky_name = (
            "SKY_PRIMARY_BEAM_CORRECTED_RESTORED"
            if make_apparent
            else restored_sky_name
        )
        if make_apparent and not overwrite and corrected_sky_name in img_xds:
            raise ValueError(
                f"Output data variable {corrected_sky_name} already exists"
            )

    residual_da = img_xds[residual_sky_name]
    # ``.values`` are views into the dataset; only written to when the model
    # buffer is consumed as the restored cube (``consume_model``).
    residual = residual_da.values
    model = img_xds[model_sky_name].values
    # Beam-fit parameters: (time, frequency, polarization, beam_params)
    # = [major, minor, pa] FWHM/angle in radians.
    beam = img_xds[beam_name].values

    # Pixel size in radians (square pixels assumed, as in the PSF fit).
    l = img_xds["l"].values
    delta = abs(float(l[1] - l[0]))
    products, array_timing = restore_image_arrays(
        residual,
        model,
        beam[:, :, beam_polarization_index : beam_polarization_index + 1].repeat(
            residual.shape[2], axis=2
        ),
        delta,
        processing_function_threads=processing_function_threads,
        primary_beam=primary_beam if correct else None,
        primary_beam_limit=primary_beam_limit,
        output=restoration_output,
        consume_model=(consume_model and model_sky_name != residual_sky_name),
        restoring_beam=restoring_beam,
        plane_coordinate=("frequency in Hz", residual_da["frequency"].values.tolist()),
        empty_planes=empty_planes,
        fft_backend=fft_backend,
    )
    consume = bool(array_timing["consumed_model"])
    if correct:
        corrected = products["primary_beam_corrected"]
        T_correct = float(array_timing["primary_beam_corrected"])

    # Store the restored sky, preserving the residual's dims, coords and attrs.
    if make_apparent:
        img_xds[restored_sky_name] = residual_da.copy(data=products["apparent"])
        img_xds[restored_sky_name].attrs["sky_convention"] = "flat_noise"
    if correct:
        img_xds[corrected_sky_name] = residual_da.copy(data=corrected)
        img_xds[corrected_sky_name].attrs.update(type="sky", sky_convention="flat_sky")

    if consume and model_sky_name != restored_sky_name:
        # The model buffer now lives on as the restored sky; drop the stale
        # model data variable so nothing reads the overwritten planes.
        del img_xds[model_sky_name]

    if restoring_beam is None:
        restored_beams = fill_planes_without_fit(
            beam[:, :, beam_polarization_index : beam_polarization_index + 1]
        )
        description = "Restored image: clean-beam-convolved model plus residual."
    else:
        restored_beams = restoring_beam
        description = (
            "Restored image: model convolved with the restoring beam "
            f"{list(map(float, restoring_beam))} rad plus residual taken to it."
        )
    img_xds[restored_group["beam_fit_params_sky"]] = _restored_beam_variable(
        img_xds[beam_name], restored_beams
    )
    if make_apparent:
        modify_data_groups_xds(
            img_xds,
            image_data_group_out_restore_name,
            restored_group.copy(),
            description=description,
        )
    if correct:
        modify_data_groups_xds(
            img_xds,
            sky_groups["SKY_PRIMARY_BEAM_CORRECTED_RESTORED"],
            {**restored_group, "sky": corrected_sky_name},
            description=f"{description} Primary beam corrected (primary_beam_limit {primary_beam_limit}).",
        )

    timing = {"T_restore": [float(array_timing["apparent"])]}
    if correct:
        timing["T_correct_sky_by_primary_beam"] = [T_correct]
    return_df = pd.DataFrame(timing)

    return return_df


def resolve_restoration_continuum_mode(img_xds, residual_da, continuum_mode):
    """Resolve and cross-check the continuum convention used for restoration."""
    from astroviper.processing_functions.imaging.imager_registry import IMAGERS

    metadata_modes = {
        "residual variable": residual_da.attrs.get("continuum_mode"),
        "image dataset": img_xds.attrs.get("continuum_mode"),
        "continuum_imaging metadata": img_xds.attrs.get("continuum_imaging", {}).get(
            "continuum_mode"
        ),
    }
    metadata_modes = {
        source: mode for source, mode in metadata_modes.items() if mode is not None
    }

    allowed_modes = tuple(
        imager.continuum_mode
        for imager in IMAGERS.values()
        if imager.imaging_kind == "continuum"
    )
    for source, mode in metadata_modes.items():
        if mode not in allowed_modes:
            raise ValueError(
                f"Invalid continuum_mode {mode!r} in {source}; "
                f"expected one of {allowed_modes}."
            )

    distinct_metadata_modes = set(metadata_modes.values())
    if len(distinct_metadata_modes) > 1:
        details = ", ".join(
            f"{source}={mode!r}" for source, mode in metadata_modes.items()
        )
        raise ValueError(f"Conflicting continuum_mode metadata: {details}.")

    metadata_mode = next(iter(distinct_metadata_modes), None)
    if continuum_mode is None:
        if metadata_mode is None:
            raise ValueError(
                "continuum_mode is required because the residual and image "
                "dataset contain no continuum-mode metadata."
            )
        return metadata_mode

    if continuum_mode not in allowed_modes:
        raise ValueError(
            f"continuum_mode must be one of {allowed_modes}; "
            f"received {continuum_mode!r}."
        )
    if metadata_mode is not None and continuum_mode != metadata_mode:
        raise ValueError(
            f"Explicit continuum_mode {continuum_mode!r} conflicts with image "
            f"metadata {metadata_mode!r}."
        )
    return continuum_mode


def check_continuum_restore_configuration(config, img_xds):
    """Check the configuration of a continuum restore.

    Parameters
    ----------
    config : mapping
        The arguments of the restore: those of
        :func:`restore_continuum_image`, or of an imager's
        ``imaging_conclude`` with the imager's ``continuum_mode``. A
        ``continuum_mode`` of ``None`` is not checked: the restore reads it
        from the image.
    img_xds : xarray.Dataset
        The image to restore; a ``restoring_beam`` must fit its grid.
    """
    from astroviper.processing_functions.imaging.config_check import (
        CONTINUUM_SINGLE_FIELD,
        check_driver_workflow,
    )
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_deconvolver,
    )

    deconvolver = config["deconvolver"]
    restoring_beam = config["restoring_beam"]

    check_deconvolver(deconvolver, mode=CONTINUUM_SINGLE_FIELD)
    config = {**config, "restore": config.get("restore", True)}
    config["cycle_control_params"] = {
        "primary_beam_limit": config.pop("primary_beam_limit")
    }
    if config["continuum_mode"] is None:
        del config["continuum_mode"]
    check_driver_workflow(config, mode=CONTINUUM_SINGLE_FIELD)
    if restoring_beam is not None:
        from astroviper.processing_functions.imaging.config_check.predicates import (
            check_restoring_beam_within_image,
        )

        check_restoring_beam_within_image(
            restoring_beam,
            [img_xds.sizes["l"], img_xds.sizes["m"]],
            [
                img_xds.l.values[1] - img_xds.l.values[0],
                img_xds.m.values[1] - img_xds.m.values[0],
            ],
        )


@shares_param_docs
def restore_continuum_image(
    img_xds,
    image_data_group_in_residual_name="residual",
    image_data_group_in_model_name="model",
    image_data_group_out_restore_name="restored",
    processing_function_threads=1,
    primary_beam_limit=0.2,
    primary_beam_key="primary_beam",
    deconvolver="hogbom",
    restoration_output="primary_beam_corrected",
    restoring_beam=None,
    continuum_mode=None,
    input_checked=False,
    fft_backend="scipy",
):
    """Finalize and restore continuum coefficients using the public flat-sky contract.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Internal or finalized continuum model, residual, PSF and primary beam.
        Changed in place. Published Taylor coefficients use frequency_polynomial.
    image_data_group_in_residual_name, image_data_group_in_model_name : str, optional
        Groups identifying the input model and residual.
    image_data_group_out_restore_name : str, optional
        Group for the apparent restored image. The corrected image uses
        ``"primary_beam_corrected_restored"``.
    processing_function_threads : int, optional
        Thread count for the restoration FFTs. Pass a positive integer
        (default 1). The SciPy and pyFFTW backends use this count. The
        NumPy backend runs these transforms with one thread.
    primary_beam_limit : float, optional
        Absolute primary-beam power cutoff (default 0.2). Corrected restoration
        requires at least 1e-3 and blanks pixels at or below the cutoff.
    primary_beam_key : str, optional
        Primary-beam role. The public contract uses primary_beam.
    deconvolver : str, optional
        Deconvolver that produced the internal model. MT-MFS finalization applies
        the Taylor Hessian inverse to the normal-equation residual before primary-
        beam correction. The public residual is this flat-sky principal residual;
        the input cycle-control residual is unchanged.
    restoration_output : {"apparent", "primary_beam_corrected", "both"}, optional
        Restored products to compute: ``"apparent"`` gives ``SKY_RESTORED``
        (flat noise), ``"primary_beam_corrected"`` (default) gives
        ``SKY_PRIMARY_BEAM_CORRECTED_RESTORED`` (flat sky), and ``"both"`` gives both.
        Each product is registered as ``sky`` in its own group: ``restored`` for
        apparent images and ``primary_beam_corrected_restored`` for corrected images.
        Every imager returns flat-sky ``SKY_MODEL`` and coefficient-space
        ``SKY_RESIDUAL`` even with ``restore=False``. Primary-beam correction happens
        before convolution: channel-wise division for cubes, coupled triangular
        polynomial division for MFS, and common-beam division for MVC. MVC reconstructs
        apparent coefficients using the frequency-dependent beam polynomial.
        Stokes Q, U, and V receive only a scalar primary-beam correction, which
        leaves instrumental polarization leakage uncorrected.
        Only requested restored products are allocated. Spectral diagnostics require
        the separate ``spectral_products`` analysis tool.
    restoring_beam : array_like or None, optional
        ``None`` restores each plane with its own PSF fit [CASA ``tclean``
        ``restoringbeam=''``]. ``[major, minor, pa]`` (FWHM and position angle
        in radians, as ``BEAM_FIT_PARAMS``; ``major >= minor > 0``,
        ``|pa| <= pi``) restores planes with data to that beam as ``tclean`` does
        since CASA 5.6 (CAS-12148): the model is convolved with the unit-peak
        target beam, and the residual with the Gaussian that takes the plane's
        PSF beam to the target, times the ratio of the beam areas, so it is in
        Jy per target beam. SKY_RESIDUAL records the residual at the target beam,
        preserving the public restoration identity. In a cube, planes known
        to have no usable data from their zero UV sampling normalization
        are left untransformed. For all other planes, a missing native beam
        or a target that cannot contain it raises ValueError. Imaging checks
        this immediately after the PSF fit, before any model update; standalone
        restoration checks the supplied metadata before convolution. When a target
        beam is supplied, the cube imaging driver makes one extra preflight pass
        over the weights of all selected channels to check their PSF fits before
        creating the output image. With
        primary-beam correction, both native and target beams require a cutoff
        of at least 1e-3. Near a primary-beam null, division can amplify noise
        enough for float32 convolution errors to spread across the image. The
        beam is recorded as ``BEAM_FIT_PARAMS_SKY_RESTORED``. For
        ``tclean``'s ``restoringbeam='common'``, see
        :func:`~astroviper.processing_functions.image_analysis.common_beam.common_beam`.
    continuum_mode : {"mfs", "mvc"} or None, optional
        Continuum construction convention. When omitted, infer it from the
        residual or image metadata. An explicit value must agree with any
        stored metadata. MFS corrects the Taylor polynomial as a whole; MVC
        divides each coefficient by its already-constructed common primary
        beam.
    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    fft_backend : {"numpy", "scipy", "pyfftw"}, optional
        FFT library for the restoring convolution: ``"scipy"`` (default),
        ``"numpy"`` or ``"pyfftw"``.

    Returns
    -------
    pandas.DataFrame
        Separate elapsed times for image product finalization and restoration.
        Spectral diagnostics are calculated only by the separate analysis tool.
    """

    if not input_checked:
        check_continuum_restore_configuration(locals(), img_xds)

    from astroviper.processing_functions.imaging.config_check import (
        CONTINUUM_SINGLE_FIELD,
    )
    from astroviper.processing_functions.imaging.imager_registry import (
        IMAGERS,
        imager_name,
    )

    # The residual and the model are checked before the mode is resolved from
    # their metadata; the imager's imaging_conclude holds the restore.
    residual_name = resolve_restoration_product(
        img_xds, image_data_group_in_residual_name, "sky"
    )
    continuum_mode = resolve_restoration_continuum_mode(
        img_xds,
        img_xds[residual_name],
        continuum_mode,
    )
    return IMAGERS[
        imager_name(CONTINUUM_SINGLE_FIELD, continuum_mode)
    ].imaging_conclude(
        img_xds,
        image_data_group_in_residual_name=image_data_group_in_residual_name,
        image_data_group_in_model_name=image_data_group_in_model_name,
        image_data_group_out_restore_name=image_data_group_out_restore_name,
        processing_function_threads=processing_function_threads,
        primary_beam_limit=primary_beam_limit,
        primary_beam_key=primary_beam_key,
        deconvolver=deconvolver,
        restoration_output=restoration_output,
        restoring_beam=restoring_beam,
        input_checked=True,
        fft_backend=fft_backend,
    )
