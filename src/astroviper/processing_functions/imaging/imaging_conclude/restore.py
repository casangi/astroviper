import numpy as np
import toolviper.utils.logger as logger
import xarray as xr

from astroviper.processing_functions import fft
from astroviper.processing_functions.imaging.imaging_conclude.add_point_sources import (
    add_point_sources,
)
from astroviper.processing_functions.imaging.utils.fft_sizing import (
    next_fft_friendly_size,
)
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    has_point_source_list,
)
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)
from astroviper.utils.io.image_store import SKY_CONVENTIONS
from astroviper.utils.io.planes_without_fit import NO_FIT_BEAM, fill_planes_without_fit
from astroviper.utils.param_docs import shares_param_docs

# FWHM = 2 * sqrt(2 * ln 2) * sigma. Matches the factor used by the PSF Gaussian
# fit (astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit)
# so a beam built here round-trips back to the same [major, minor, pa].
FWHM_factor = 2.0 * np.sqrt(2.0 * np.log(2.0))

# So many FWHM from its centre a beam has 1e-7 of its peak, less than a sum with the peak
# keeps in single precision.
_BEAM_REACH = 2.42

# The rows of a plane are transformed in parts of about so many pixels, so that no second array
# of the size of the plane is needed. The number of rows is a multiple of this one: then each
# row has the same place in the vectors of the processor as in a transform of all rows.
_PIXELS_AT_ONCE = 1 << 18
_SMALLEST_N_ROWS = 64
_SMALL_PLANE = 1 << 20  # pixels of the largest plane that is transformed as a whole


# -----------------------------------------------------------------------------
# Runtime restoration product roles
# -----------------------------------------------------------------------------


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
    return _gaussian_at(
        np.arange(ny) - ny // 2,
        np.arange(nx) - nx // 2,
        major_fwhm_pix,
        minor_fwhm_pix,
        pa,
        dtype,
    )


def _gaussian_at(rows, columns, major_fwhm_pix, minor_fwhm_pix, pa, dtype):
    """The values of :func:`elliptical_gaussian_kernel` for these rows and columns, counted
    from its centre."""
    # Work at the image dtype (never below float32): pixel offsets are exact in
    # float32 up to 2^24 and the Gaussian argument only needs ~7 significant
    # digits, while full-plane float64 temporaries cost ~1 GB each at 11 250².
    work_dtype = np.result_type(dtype, np.float32)
    di = rows.astype(work_dtype)[:, None]
    dj = columns.astype(work_dtype)[None, :]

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
    # planes at work_dtype (the broadcasts of di/dj are the only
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


def clean_beam_grid(beam_params, shape, pixel_size, model=None):
    """The grid on which an image is convolved with a clean beam.

    An FFT takes the image as periodic: the beam of a source near an edge comes back at the
    opposite edge. The grid therefore has room for the beam beyond the image.

    Parameters
    ----------
    beam_params : array_like
        ``[major, minor, pa]`` of the clean beam in radians, FWHM and position angle.
    shape : tuple of int
        ``(n_l, n_m)`` of the image.
    pixel_size : float
        Radians.
    model : numpy.ndarray, optional
        Planes ``(..., n_l, n_m)``. When all components are farther from the edges than the
        beam reaches, the grid is that of the image.

    Returns
    -------
    tuple of int
        ``(n_l, n_m)``. A grid with more pixels than the image has an even ``n_m``.
    """
    major, minor, pa = (float(x) for x in beam_params)
    if not np.isfinite([major, minor, pa]).all():
        return tuple(shape)
    # The FWHM of the beam projected onto l and onto m: pa goes from m towards l.
    projected = np.hypot(
        [major * np.sin(pa), major * np.cos(pa)],
        [minor * np.cos(pa), minor * np.sin(pa)],
    )
    # No two pixels of an image are farther apart than its size.
    reach = np.minimum(_BEAM_REACH * projected / pixel_size, shape).astype(int)
    if model is not None:
        (n_l, n_m), (reach_l, reach_m) = shape, reach
        edges = (
            model[..., :reach_l, :],
            model[..., n_l - reach_l :, :],
            model[..., :reach_m],
            model[..., n_m - reach_m :],
        )
        if not any(edge.any() for edge in edges):
            return tuple(shape)
    return tuple(
        next_fft_friendly_size(int(n), even=True) for n in np.add(shape, reach)
    )


def _grid_of_spectrum(spectrum, shape):
    """``(n_l, n_m)`` of the grid of a half spectrum: ``shape``, or that of
    :func:`clean_beam_grid` for an image of ``shape``."""
    n_l, n_half = spectrum.shape
    if (n_l, n_half) == (shape[0], shape[1] // 2 + 1):
        return tuple(shape)
    return n_l, 2 * (n_half - 1)


def _parts_of_rows(n_rows, n_columns, fft_backend):
    """The rows that are transformed at a time, as slices.

    One for all rows of a small plane, which is quicker, and under pyFFTW, whose transform
    of some rows can round differently.
    """
    n_at_once = _PIXELS_AT_ONCE // n_columns // _SMALLEST_N_ROWS * _SMALLEST_N_ROWS
    n_at_once = max(n_at_once, _SMALLEST_N_ROWS)
    if n_rows * n_columns <= _SMALL_PLANE or fft_backend == "pyfftw":
        n_at_once = max(n_rows, 1)
    return [
        slice(start, min(start + n_at_once, n_rows))
        for start in range(0, n_rows, n_at_once)
    ]


def _half_spectrum(rows_of, shape, grid, dtype, workers, fft_backend):
    """``rfft2`` of a plane that exists only in parts, with zeros beyond the plane.

    ``rfft2`` transforms the rows, and then the columns in place. Here the rows come one
    part after the other: the same operations on the same values, without the plane and
    without its copy with the zeros. A plane that comes in one part goes to ``rfft2``.

    Parameters
    ----------
    rows_of : callable
        Gives the rows of the plane for a slice.
    shape, grid : tuple of int
        ``(n_l, n_m)`` of the plane and of the transform.
    dtype : numpy.dtype
        Of the plane.
    workers : int
    fft_backend : str

    Returns
    -------
    numpy.ndarray
        ``(n_l, n_m // 2 + 1)`` of the grid.
    """
    threads = {"processing_function_threads": workers}
    parts = _parts_of_rows(*shape, fft_backend)
    if len(parts) == 1:
        return fft.rfft2(
            rows_of(parts[0]),
            s=None if grid == tuple(shape) else grid,
            fft_backend=fft_backend,
            **threads,
        )
    spectrum = np.zeros(
        (grid[0], grid[1] // 2 + 1), dtype=np.result_type(dtype, np.complex64)
    )
    for rows in parts:
        spectrum[rows] = fft.rfft(
            rows_of(rows), n=grid[1], fft_backend=fft_backend, **threads
        )
    return fft.fft(
        spectrum, axis=-2, overwrite_x=True, fft_backend=fft_backend, **threads
    )


def _clean_beam_spectrum(plane, kernel_ft, workers, fft_backend):
    """``rfft2`` of a plane on the grid of ``kernel_ft``, with zeros beyond the plane,
    times ``kernel_ft``."""
    grid = _grid_of_spectrum(kernel_ft, plane.shape)
    spectrum = _half_spectrum(
        plane.__getitem__, plane.shape, grid, plane.dtype, workers, fft_backend
    )
    np.multiply(spectrum, kernel_ft, out=spectrum)
    return spectrum


def _rows_of_inverse(spectrum, shape, workers, fft_backend):
    """The inverse real transform of ``spectrum``, one part of the rows after the other.

    ``spectrum`` is overwritten. Of a larger grid (:func:`clean_beam_grid`) the first
    ``shape`` pixels are kept.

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

    Yields
    ------
    rows : slice
    values : numpy.ndarray
        The result for these rows.
    """
    ny, nx = _grid_of_spectrum(spectrum, shape)
    threads = {"processing_function_threads": workers, "norm": "forward"}
    spectrum = fft.ifft(
        spectrum, axis=-2, overwrite_x=True, fft_backend=fft_backend, **threads
    )
    for rows in _parts_of_rows(shape[0], nx, fft_backend):
        values = fft.irfft(spectrum[rows], n=nx, fft_backend=fft_backend, **threads)
        values *= values.dtype.type(np.longdouble(1) / np.longdouble(ny * nx))
        yield rows, values[:, : shape[1]]


def _inverse_rfft2(spectrum, shape, workers, fft_backend="scipy", out=None):
    """The inverse real transform of ``spectrum`` to ``shape`` in the library
    ``fft_backend`` names; under ``"scipy"``
    ``scipy.fft.irfft2(spectrum, s=shape, workers=workers)``, element for
    element, without its hidden temporary (:func:`_rows_of_inverse`). ``spectrum`` is
    overwritten. The result is written to ``out``, by default a new plane."""
    if out is None:
        out = np.empty(shape, dtype=np.finfo(spectrum.dtype).dtype)
    for rows, values in _rows_of_inverse(spectrum, shape, workers, fft_backend):
        out[rows] = values
    return out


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
        Number of pixels along ``l`` (axis 0), of the image or of
        :func:`clean_beam_grid`.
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
    # The centre is the first pixel, so the rows and columns of the first half come last.
    rows, columns = (fft.ifftshift(np.arange(n) - n // 2) for n in (ny, nx))

    def kernel(some):
        return _gaussian_at(
            rows[some], columns, major / delta, minor / delta, pa, dtype
        )

    return _half_spectrum(kernel, (ny, nx), (ny, nx), dtype, workers, fft_backend)


@shares_param_docs
def convolve_with_clean_beam(plane, kernel_ft, workers, fft_backend="scipy", out=None):
    """``plane`` convolved with the clean beam whose transform is ``kernel_ft``.

    A real FFT at the dtype of the plane; the spectrum is multiplied in place
    and inverse transformed with :func:`_inverse_rfft2`, so at most the
    spectrum and the output are live besides the plane.

    Parameters
    ----------
    plane : numpy.ndarray
        Real ``(ny, nx)`` plane; not modified.
    kernel_ft : numpy.ndarray
        Half spectrum of the clean beam from :func:`clean_beam_kernel_ft`, on the
        grid of ``plane`` or on that of :func:`clean_beam_grid`.
    workers : int
        Threads handed to the library of ``fft_backend``; ``"numpy"`` runs one.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    out : numpy.ndarray, optional
        Plane that the result is written to, which can be ``plane`` itself; a new one by
        default.

    Returns
    -------
    numpy.ndarray
        The convolution, ``(ny, nx)``, in the precision of ``plane`` (``out`` when given).
        On the grid of ``plane`` it is circular.
    """
    plane_ft = _clean_beam_spectrum(plane, kernel_ft, workers, fft_backend)
    return _inverse_rfft2(plane_ft, plane.shape, workers, fft_backend, out)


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

    Non-finite residual pixels are zero for the transform. Returns the spectrum and
    whether every pixel is finite.
    """
    finite = True

    def finite_values(rows):
        nonlocal finite
        values = residual_plane[rows]
        is_finite = np.isfinite(values)
        if is_finite.all():
            return values
        finite = False
        return np.where(is_finite, values, 0)

    shape = residual_plane.shape
    spectrum = _half_spectrum(
        finite_values, shape, shape, residual_plane.dtype, workers, fft_backend
    )
    _multiply_by_correcting_transform(spectrum, covariance_pixels, area_ratio, shape[1])
    return spectrum, finite


def _add_residual_to_beam(
    plane,
    residual_plane,
    covariance_pixels,
    area_ratio,
    workers,
    fft_backend="scipy",
):
    """Add ``R (*) K`` to a plane: a residual plane taken to the target beam.

    ``D = 0`` scales the residual by the area ratio without a transform.
    Otherwise non-finite residual pixels are NaN in the result.
    """
    if not covariance_pixels.any():
        for rows in _parts_of_rows(*plane.shape, fft_backend):
            values = residual_plane[rows]
            plane[rows] += values * values.dtype.type(area_ratio)
        return
    spectrum, finite = _correcting_spectrum(
        residual_plane, covariance_pixels, area_ratio, workers, fft_backend
    )
    for rows, values in _rows_of_inverse(spectrum, plane.shape, workers, fft_backend):
        if not finite:
            values[~np.isfinite(residual_plane[rows])] = np.nan
        plane[rows] += values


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
    ``I * B``, exactly. Pixels where the primary beam is below
    ``primary_beam_limit`` are blanked with NaN, and the model is taken as
    zero there before the convolution. Non-finite and non-positive beam
    values are always blanked, including when ``primary_beam_limit`` is zero.

    CASA's ``pbcor`` divides the restored image instead, ``(M * B + R) / P``,
    which differs from this wherever the primary beam changes across the
    clean beam.

    Parameters
    ----------
    primary_beam_plane : numpy.ndarray
        The primary beam power of the plane.
    primary_beam_limit : float
        Cutoff of the primary beam power below which the plane is blanked.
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
    if out is None:
        out = np.empty(residual_plane.shape, dtype=residual_plane.dtype)

    def divide(plane, outside):
        _divide_by_primary_beam(
            plane, primary_beam_plane, primary_beam_limit, outside, out
        )

    divide(model_plane, 0)
    if kernel_ft is not None and out.any():
        # only the spectrum of the divided model is kept; ``out`` is reused
        spectrum = _clean_beam_spectrum(out, kernel_ft, workers, fft_backend)
        of_model = _rows_of_inverse(spectrum, out.shape, workers, fft_backend)
    else:
        of_model = [(slice(None), out.copy())]
    divide(residual_plane, np.nan)
    # NaN outside the cutoff stays NaN
    for rows, values in of_model:
        out[rows] += values
    return out


def _divide_by_primary_beam(
    plane, primary_beam_plane, primary_beam_limit, outside, out
):
    """Write ``plane`` divided by the primary beam to ``out``, and ``outside`` where the
    primary beam is not finite, not positive or below the cutoff."""

    def divide(rows):
        primary_beam = primary_beam_plane[rows]
        inside = (
            np.isfinite(primary_beam)
            & (primary_beam > 0.0)
            & (primary_beam >= primary_beam_limit)
        )
        out[rows] = outside
        np.divide(plane[rows], primary_beam, out=out[rows], where=inside)

    for_row_blocks(divide, out.shape)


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

    Pixels whose zeroth-order beam is non-finite, non-positive, or below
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
    supported = np.isfinite(beam_zero) & (beam_zero > 0.0) & (beam_zero >= float(limit))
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


def _correcting_transforms(beam, restoring_beam, pixel_size, plane_coordinate=None):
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
        ``(name, values)`` of the plane axis, by which the warning names the
        planes; their indices by default.

    Returns
    -------
    dict
        ``(time, plane)`` to ``(covariance_pixels, area_ratio)`` of
        :func:`_multiply_by_correcting_transform`. A plane whose PSF beam is
        the target, has no fit or is not contained by the target is left out:
        its residual is kept unconvolved and unscaled. The last two are named
        in one warning.
    """
    from astroviper.processing_functions.image_analysis.common_beam import (
        correcting_covariance,
    )

    covariance, area_ratio, state = correcting_covariance(beam, restoring_beam)
    transforms, not_contained, no_fit = {}, [], []
    for index in np.ndindex(beam.shape[:2]):
        if state[index] == "no fit":
            no_fit.append(index)
        elif state[index] == "not contained":
            not_contained.append(index)
        elif covariance[index].any() or area_ratio[index] != 1.0:
            transforms[index] = (
                covariance[index] / pixel_size**2,
                float(area_ratio[index]),
            )
    if not_contained or no_fit:
        name, values = plane_coordinate or ("plane index", range(beam.shape[1]))
        growth = [
            ((time_index, values[plane_index]), factor)
            for (time_index, plane_index), factor in _growth_factors(
                beam, restoring_beam, not_contained
            )
        ]
        without_fit = [
            (time_index, values[plane_index]) for time_index, plane_index in no_fit
        ]
        logger.warning(
            f"restoring_beam {list(map(float, restoring_beam))} rad: the residual "
            f"of these (time index, {name}) planes is kept unconvolved and "
            "unscaled. Not contained by the target (growth factor that would "
            f"contain them): {growth}. Without a PSF fit: {without_fit}."
        )
    return transforms


def peaks_at_restoring_beam(
    point_spread_functions,
    beam,
    restoring_beam,
    pixel_size,
    processing_function_threads=1,
    fft_backend="scipy",
):
    """The peak of a source and the variance of the noise in a residual at a ``restoring_beam``.

    A source in a residual has the shape of the point spread function ``B``. The way to the
    beam, the convolution with the correcting Gaussian ``K`` times the ratio of the beam
    areas, gives it the peak ``B (*) K`` at the centre of ``B``. With natural weights ``B`` is
    also the correlation of the noise, whose variance becomes ``B (*) K (*) K`` there.

    Parameters
    ----------
    point_spread_functions : xarray.DataArray, (n_function, l, m)
        With their centre at the pixel ``(n_l // 2, n_m // 2)``. Only the part about it that
        ``K`` reaches is read.
    beam : array_like, [3]
        The PSF beam ``[major, minor, pa]`` in radians that is taken to the target.
    restoring_beam : array_like, [3]
        Target ``[major, minor, pa]`` in radians.
    pixel_size : float
        Absolute image-cell size in radians.
    processing_function_threads : int, optional
        Threads handed to the library of ``fft_backend``.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library, see :func:`restore_image_arrays`.

    Returns
    -------
    numpy.ndarray, [2, n_function], or None
        ``B (*) K`` and ``B (*) K (*) K`` at the centre of each function, float64. ``None``
        where :func:`_correcting_transforms` keeps the residual as it is.
    """
    transforms = _correcting_transforms(
        np.asarray(beam, dtype=np.float64)[None, None], restoring_beam, pixel_size
    )
    if not transforms:
        return None
    covariance_pixels, area_ratio = transforms[0, 0]
    # Five widths of K (*) K, and some pixels for a narrow K: its transform is cut at the edge
    # of the uv plane, which gives it a wide foot. The peaks are right to 1e-4.
    reach = 16 + int(5.0 * np.sqrt(2.0 * np.trace(covariance_pixels)))
    first, centre = {}, []
    for dim in ("l", "m"):
        middle = point_spread_functions.sizes[dim] // 2
        first[dim] = max(middle - reach, 0)
        centre.append(middle - first[dim])
    window = {dim: slice(pixel, pixel + 2 * reach) for dim, pixel in first.items()}
    parts = point_spread_functions.isel(window).transpose(..., "l", "m").values
    parts = parts.astype(np.float64)
    peaks = np.empty((2, len(parts)), dtype=np.float64)
    plane = np.empty_like(parts[0])
    for n_times in (1, 2):
        for index, part in enumerate(parts):
            plane.fill(0)
            _add_residual_to_beam(
                plane,
                part,
                n_times * covariance_pixels,
                area_ratio**n_times,
                processing_function_threads,
                fft_backend,
            )
            peaks[n_times - 1, index] = plane[tuple(centre)]
    return peaks


def _growth_factors(beam, restoring_beam, planes):
    """``(time, plane)`` with the uniform growth of the target that would
    contain the plane's PSF beam, ``sqrt(max eig(S_T^-1 S_p))``."""
    from astroviper.processing_functions.image_analysis.common_beam import (
        growth_factor,
    )

    if not planes:
        return []
    growth = growth_factor(np.array([beam[index] for index in planes]), restoring_beam)
    return [
        (index, round(float(factor), 6))
        for index, factor in zip(planes, growth, strict=True)
    ]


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
    B_T + (R / P) (*) K``, NaN where the primary beam is below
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
    one inverse transform of its model and residual spectra when both have the
    grid of the image; otherwise each term has its own inverse transform, so
    that, as without a target, at most one spectrum and one plane are live
    besides ``kernel_ft`` and the outputs. The residual is always convolved on
    the grid of the image.

    Returns
    -------
    float
        Wall-clock seconds spent on the corrected plane alone.
    """
    import time

    convolve_model = kernel_ft is not None and model_plane.any()
    one_grid = not convolve_model or (
        _grid_of_spectrum(kernel_ft, model_plane.shape) == model_plane.shape
    )
    if corrected_plane is None and covariance_pixels.any() and one_grid:
        # One inverse transform of rfft2(R) H + rfft2(M) B_T.
        spectrum, finite = _correcting_spectrum(
            residual_plane, covariance_pixels, area_ratio, workers, fft_backend
        )
        if convolve_model:
            spectrum += _clean_beam_spectrum(
                model_plane, kernel_ft, workers, fft_backend
            )
        _inverse_rfft2(
            spectrum, apparent_plane.shape, workers, fft_backend, apparent_plane
        )
        del spectrum
        if not finite:
            apparent_plane[~np.isfinite(residual_plane)] = np.nan
        return 0.0

    corrected_seconds = 0.0
    if corrected_plane is not None:
        start = time.time()
        _divide_by_primary_beam(
            model_plane,
            primary_beam_plane,
            primary_beam_limit,
            0,
            corrected_plane,
        )
        if kernel_ft is not None and corrected_plane.any():
            convolve_with_clean_beam(
                corrected_plane, kernel_ft, workers, fft_backend, corrected_plane
            )

        def quotient(rows):
            values = np.empty_like(corrected_plane[rows])
            _divide_by_primary_beam(
                residual_plane[rows],
                primary_beam_plane[rows],
                primary_beam_limit,
                np.nan,
                values,
            )
            return values

        def finite_quotient(rows):
            values = quotient(rows)
            blank = ~np.isfinite(values)
            corrected_plane[rows][blank] = np.nan
            values[blank] = 0
            return values

        shape, dtype = corrected_plane.shape, corrected_plane.dtype
        if covariance_pixels.any():
            spectrum = _half_spectrum(
                finite_quotient, shape, shape, dtype, workers, fft_backend
            )
            _multiply_by_correcting_transform(
                spectrum, covariance_pixels, area_ratio, shape[1]
            )
            for rows, values in _rows_of_inverse(spectrum, shape, workers, fft_backend):
                corrected_plane[rows] += values
            del spectrum
        else:
            for rows in _parts_of_rows(*shape, fft_backend):
                corrected_plane[rows] += quotient(rows) * dtype.type(area_ratio)
        corrected_seconds = time.time() - start
    if apparent_plane is not None:
        if convolve_model:
            convolve_with_clean_beam(
                model_plane, kernel_ft, workers, fft_backend, apparent_plane
            )
        else:
            apparent_plane.fill(0)
        _add_residual_to_beam(
            apparent_plane,
            residual_plane,
            covariance_pixels,
            area_ratio,
            workers,
            fft_backend,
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
):
    """Restore generic image planes without assuming an axis coordinate name.

    Cube and continuum restoration both have arrays shaped as ``(time, plane,
    polarization, l, m)``; only the meaning of ``plane`` differs (frequency or
    Taylor term). This core owns their common clean-beam convolution, safe
    primary-beam division, cutoff masking, and output allocation.

    With ``restoring_beam`` every plane is restored to that beam: the model is
    convolved with its clean beam, built once per grid, and the residual is
    taken from the plane's beam to it (:func:`_restore_plane_to_beam`), except
    where :func:`_correcting_transforms` keeps the residual.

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
        Beam cutoff below which corrected pixels are set to NaN.
    output : {"apparent", "primary_beam_corrected", "both"}, optional
        Restored products to calculate.
    consume_model : bool, optional
        Reuse the model buffer for the apparent restored output when possible.
    restoring_beam : array_like, optional
        Target beam ``[major, minor, pa]`` in radians; ``None`` restores each
        plane with its own beam.
    plane_coordinate : tuple, optional
        ``(name, values)`` of the plane axis, by which the warning of
        :func:`_correcting_transforms` names the planes; their indices by
        default.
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

    workers = processing_function_threads
    nt, nplane, npol, ny, nx = residual.shape
    consume = (
        make_apparent
        and consume_model
        and model.dtype == residual.dtype
        and model is not residual
    )
    apparent = model if consume else np.empty_like(residual) if make_apparent else None
    corrected = np.empty_like(residual) if make_corrected else None
    apparent_seconds = 0.0
    corrected_seconds = 0.0
    total_start = time.time()

    def beam_transform(beam_params, grid):
        return clean_beam_kernel_ft(
            beam_params, *grid, pixel_size, residual.dtype, workers, fft_backend
        )

    target_kernels = {}
    if restoring_beam is not None:
        transforms = _correcting_transforms(
            beam[:, :, 0], restoring_beam, pixel_size, plane_coordinate
        )

    for time_index in range(nt):
        for plane_index in range(nplane):
            model_planes = model[time_index, plane_index]
            if restoring_beam is None:
                plane_beam = beam[time_index, plane_index, 0]
                kernel_ft = beam_transform(
                    plane_beam,
                    clean_beam_grid(plane_beam, (ny, nx), pixel_size, model_planes),
                )
                transform = None
            else:
                grid = clean_beam_grid(
                    restoring_beam, (ny, nx), pixel_size, model_planes
                )
                if grid not in target_kernels and model_planes.any():
                    target_kernels[grid] = beam_transform(restoring_beam, grid)
                kernel_ft = target_kernels.get(grid)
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
                        convolve_with_clean_beam(
                            model_plane, kernel_ft, workers, fft_backend, apparent_plane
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
    ``F`` (Jy) becomes a Gaussian of peak ``F`` Jy/beam. When a component of the
    model is closer to an edge of the image than the beam reaches, the model is
    convolved on a larger grid (:func:`clean_beam_grid`), so that its beam does
    not come back at the opposite edge.

    If the sky model has a list of point sources, they are added to the restored
    images at their exact places
    (:func:`~astroviper.processing_functions.imaging.imaging_conclude.add_point_sources.add_point_sources`).
    The residual data group must then have the primary beam.

    With ``restoration_output="primary_beam_corrected"`` only the corrected
    image is made; ``"both"`` also retains the apparent image. The corrected
    image is stored as
    ``SKY_RESTORED_PRIMARY_BEAM_CORRECTED`` (role ``sky_primary_beam_corrected``
    of the restored group): the model and the residual are divided by the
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
    once per grid, and every plane whose residual goes to the target costs one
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
        beam-fit parameters).  Changed in place: the restored sky variable is
        added and ``attrs["data_groups"]`` gains the restored group. It also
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
        Key under which the restored output data group is registered.  Default
        ``"restored"``.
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
        Restored products to compute: ``"apparent"``, ``"primary_beam_corrected"``,
        or ``"both"``. Cube outputs are ``SKY_RESTORED`` and
        ``SKY_RESTORED_PRIMARY_BEAM_CORRECTED``; continuum outputs are
        ``SKY_RESTORED_FLAT_NOISE`` and ``SKY_RESTORED_FLAT_SKY``.
        Cube corrects the model and residual by the channel power primary beam
        before convolution. MFS divides their Taylor polynomials; MVC divides
        by its common power primary beam. Corrected pixels below
        ``primary_beam_limit`` are blanked with NaN. Imaging workflows use this
        selector only when ``restore=True``.
    restoring_beam : list of float, optional
        ``None`` restores each plane with its own PSF fit [CASA ``tclean``
        ``restoringbeam=''``]. ``[major, minor, pa]`` (FWHM and position angle
        in radians, as ``BEAM_FIT_PARAMS``; ``major >= minor > 0``,
        ``|pa| <= pi``) restores every plane to that beam as ``tclean`` does
        since CASA 5.6 (CAS-12148): the model is convolved with the unit-peak
        target beam, and the residual with the Gaussian that takes the plane's
        PSF beam to the target, times the ratio of the beam areas, so it is in
        Jy per target beam. ``SKY_RESIDUAL`` is unchanged. A plane whose PSF
        beam the target does not contain, or that has no PSF fit, keeps its
        residual unconvolved and unscaled, as ``tclean`` does, and is named in a
        warning. The continuum imager refuses a target that does not contain its
        PSF beam, and any target when its PSF fit failed, right after that fit
        in its first imaging cycle: the residual update has run, but no model
        update. With primary-beam correction a restore cutoff below 1e-3 is
        refused (``primary_beam_limit``; in cube imaging that of
        ``cycle_control_params``, where 0 restores at 0.2): in the transform to
        the target, the float32 rounding of the residual divided by the primary
        beam, large near its nulls, would spread over the corrected image. The
        beam is recorded as ``BEAM_FIT_PARAMS_SKY_RESTORED``. For
        ``tclean``'s ``restoringbeam='common'``, see
        :func:`~astroviper.processing_functions.image_analysis.common_beam.common_beam`.
    primary_beam_limit : float, optional
        Primary beam (power) cutoff below which the corrected image is blanked
        with NaN, as a fraction of the beam peak.  Default ``0.2`` (the CASA
        ``pblimit`` default).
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
        functions, a ``T_correct_sky_by_primary_beam`` column when a
        primary beam corrected image is made, and ``T_point_sources`` when the
        sky model has a list of point sources.

    Notes
    -----
    A square pixel grid (``|delta_l| == |delta_m|``) is required, as in the PSF
    Gaussian fit.  Frequencies whose beam-fit parameters are non-finite or
    non-positive have no defined clean beam; without ``restoring_beam`` their
    restored plane falls back to the residual (the model cannot be restored
    without a beam), with a target their model is restored with the target and
    their residual added unconvolved and unscaled.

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
    import time

    import pandas as pd

    from astroviper.processing_functions.imaging.config_check.predicates import (
        require_square_pixels,
    )

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check.predicates import (
            check_primary_beam_limit,
            check_restoration_output,
            check_restoring_beam,
            check_restoring_beam_primary_beam_limit,
            check_restoring_beam_within_image,
        )

        check_restoration_output(restoration_output)
        fft.check_fft_backend(fft_backend)
        check_primary_beam_limit(primary_beam_limit)
        if restoring_beam is not None:
            check_restoring_beam(restoring_beam)
            if restoration_output in ("primary_beam_corrected", "both"):
                check_restoring_beam_primary_beam_limit(primary_beam_limit)
            check_restoring_beam_within_image(
                restoring_beam,
                [img_xds.sizes["l"], img_xds.sizes["m"]],
                [
                    img_xds.l.values[1] - img_xds.l.values[0],
                    img_xds.m.values[1] - img_xds.m.values[0],
                ],
            )

    make_apparent = restoration_output in ("apparent", "both")
    correct = restoration_output in ("primary_beam_corrected", "both")
    if image_data_group_out_modified is None:
        image_data_group_out_modified = {
            "sky": "SKY_RESTORED"
            if make_apparent
            else "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"
        }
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
    has_list = has_point_source_list(img_xds, image_data_group_in_model_name)
    if correct or has_list:
        primary_beam_name = resolve_restoration_product(
            img_xds, image_data_group_in_residual_name, primary_beam_key
        )

    # The restored output inherits the residual roles and replaces only sky.
    _, restored_group = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_residual_name,
        data_group_out_name=image_data_group_out_restore_name,
        data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
    )
    # Even with overwrite, another group's restored sky keeps the beam it records.
    restored_beam_name = restored_group["beam_fit_params_sky"]
    groups_naming_beam = [
        name
        for name, group in img_xds.attrs["data_groups"].items()
        if name != image_data_group_out_restore_name
        and restored_beam_name in group.values()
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
            "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"
            if make_apparent
            else restored_sky_name
        )
        restored_group["sky_primary_beam_corrected"] = corrected_sky_name

    residual_da = img_xds[residual_sky_name]
    # ``.values`` are views into the dataset; only written to when the model
    # buffer is consumed as the restored cube (``consume_model``).
    residual = residual_da.values
    model = img_xds[model_sky_name].values
    # Beam-fit parameters: (time, frequency, polarization, beam_params)
    # = [major, minor, pa] FWHM/angle in radians.
    beam = img_xds[beam_name].values

    delta = require_square_pixels(
        [img_xds[axis].values[1] - img_xds[axis].values[0] for axis in ("l", "m")]
    )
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
        fft_backend=fft_backend,
    )
    consume = bool(array_timing["consumed_model"])
    if correct:
        corrected = products["primary_beam_corrected"]
        T_correct = float(array_timing["primary_beam_corrected"])

    # Store the restored sky, preserving the residual's dims, coords and attrs.
    if make_apparent:
        img_xds[restored_sky_name] = residual_da.copy(data=products["apparent"])
    if correct:
        img_xds[corrected_sky_name] = residual_da.copy(data=corrected)
        img_xds[corrected_sky_name].attrs["type"] = "sky"
        if "sky_convention" in residual_da.attrs:
            img_xds[corrected_sky_name].attrs["sky_convention"] = SKY_CONVENTIONS[
                "sky_restored_primary_beam_corrected"
            ]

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
    if correct:
        description += (
            " Primary beam corrected restored image "
            f"(primary_beam_limit {primary_beam_limit})."
        )
    modify_data_groups_xds(
        img_xds,
        image_data_group_out_restore_name,
        restored_group,
        description=description,
    )

    timing = {"T_restore": [float(array_timing["apparent"])]}
    if correct:
        timing["T_correct_sky_by_primary_beam"] = [T_correct]
    if has_list:
        start = time.time()
        beams = beam[:, :, beam_polarization_index]
        if restoring_beam is not None:
            beams = np.broadcast_to(restoring_beam, beams.shape)
        add_point_sources(
            img_xds,
            [restored_sky_name, *([corrected_sky_name] if correct else [])],
            beams,
            image_data_group_in_residual_name,
            image_data_group_in_model_name,
        )
        timing["T_point_sources"] = [time.time() - start]
    return_df = pd.DataFrame(timing)

    return return_df


def _restored_spectral_products(
    restored_da,
    restoration_residual_da,
    *,
    flat_noise_restored_zero_da=None,
    flat_noise_residual_zero_da=None,
):
    """Derive CASA-style alpha, alpha error, and beta image products.

    Product values use flat-sky restored Taylor coefficients and their
    corresponding corrected residuals when those are supplied. Their validity
    mask instead uses the flat-noise Taylor-zero restored image and the
    flat-noise principal Taylor-zero residual, avoiding amplification of edge
    noise by primary-beam division. Each time/polarization plane is selected
    independently using the absolute signal and residual, so negative Q, U,
    or V emission is treated symmetrically with positive emission. For MT-MFS
    the residuals are principal-solution residuals, not the stored Taylor
    right-hand sides. Invalid pixels are represented by NaN because xarray
    does not attach CASA lattice masks.

    The optional flat-noise inputs are zeroth-order four-dimensional arrays.
    Omitting them preserves the helper's standalone behavior by using the
    zeroth-order planes of ``restored_da`` and ``restoration_residual_da``.

    ``ALPHA_ERROR`` uses CASA's residual-based diagnostic,

    ``sqrt(R1**2 + alpha**2 * R0**2) / abs(I0)``.

    It is a pixel-residual measure, not a statistically calibrated one-sigma
    uncertainty. This algebraic form remains finite when ``I1`` and therefore
    ``alpha`` are zero.
    """
    import numpy as np
    import xarray as xr

    if restored_da.sizes.get("taylor_term", 0) < 2:
        return {}

    spatial_dims = tuple(dim for dim in ("l", "m") if dim in restored_da.dims)
    restored_zero = restored_da.isel(taylor_term=0, drop=True)
    restored_one = restored_da.isel(taylor_term=1, drop=True)
    residual_zero = restoration_residual_da.isel(taylor_term=0, drop=True)
    residual_one = restoration_residual_da.isel(taylor_term=1, drop=True)
    if flat_noise_restored_zero_da is None:
        flat_noise_restored_zero_da = restored_zero
    if flat_noise_residual_zero_da is None:
        flat_noise_residual_zero_da = residual_zero
    spectral_threshold = (
        abs(flat_noise_residual_zero_da).max(dim=spatial_dims, skipna=True) / 10.0
    )
    valid = (
        np.isfinite(restored_zero)
        & np.isfinite(restored_one)
        & np.isfinite(flat_noise_restored_zero_da)
        & (abs(flat_noise_restored_zero_da) > spectral_threshold)
        & (restored_zero != 0.0)
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = xr.where(valid, restored_one / restored_zero, np.nan)
        alpha_error = np.sqrt(residual_one**2 + (alpha * residual_zero) ** 2) / abs(
            restored_zero
        )
    alpha_error = xr.where(valid & np.isfinite(alpha_error), alpha_error, np.nan)

    alpha = alpha.astype(restored_da.dtype, copy=False)
    alpha_error = alpha_error.astype(restored_da.dtype, copy=False)
    alpha.attrs = {
        "type": "spectral_index",
        "units": "dimensionless",
        "description": "Spectral index alpha derived from restored tt1 / tt0.",
        "spectral_product_threshold": (
            "abs(flat-noise tt0) > peak abs flat-noise principal tt0 residual / 10"
        ),
    }
    alpha_error.attrs = {
        "type": "spectral_index_error",
        "units": "dimensionless",
        "description": (
            "CASA-style residual-based spectral-index diagnostic; not a "
            "calibrated one-sigma uncertainty."
        ),
        "spectral_product_threshold": (
            "abs(flat-noise tt0) > peak abs flat-noise principal tt0 residual / 10"
        ),
    }
    products = {"ALPHA": alpha, "ALPHA_ERROR": alpha_error}

    if restored_da.sizes["taylor_term"] >= 3:
        restored_two = restored_da.isel(taylor_term=2, drop=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            beta = restored_two / restored_zero - 0.5 * alpha * (alpha - 1.0)
        beta = xr.where(valid & np.isfinite(restored_two), beta, np.nan).astype(
            restored_da.dtype, copy=False
        )
        beta.attrs = {
            "type": "spectral_curvature",
            "units": "dimensionless",
            "description": "Spectral curvature beta derived from restored Taylor terms.",
            "spectral_product_threshold": (
                "abs(flat-noise tt0) > peak abs flat-noise principal tt0 residual / 10"
            ),
        }
        products["BETA"] = beta

    return products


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
        dict.fromkeys(
            imager.continuum_mode
            for imager in IMAGERS.values()
            if imager.imaging_kind == "continuum"
        )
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


def repeat_for_taylor(data_array, taylor_coord):
    """Repeat one continuum plane across the Taylor coordinate.

    Parameters
    ----------
    data_array : xarray.DataArray
        One continuum plane, without a ``taylor_term`` dimension.
    taylor_coord : xarray.DataArray
        Taylor coordinate whose values label the new ``taylor_term`` dimension.

    Returns
    -------
    xarray.DataArray
        ``data_array`` with a ``taylor_term`` dimension inserted right after
        ``time`` (first without ``time``), the same plane for every term.
    """
    axis = data_array.dims.index("time") + 1 if "time" in data_array.dims else 0
    return data_array.expand_dims(
        taylor_term=taylor_coord.values,
        axis=axis,
    )


def require_backend_product(backend_products, product_name):
    """A product of the shared restoration backend, which must have created it.

    Parameters
    ----------
    backend_products : dict[str, numpy.ndarray]
        Products of :func:`restore_image_arrays`.
    product_name : str
        Key of the required product, ``"apparent"`` or
        ``"primary_beam_corrected"``.

    Returns
    -------
    numpy.ndarray
        ``backend_products[product_name]``.

    Raises
    ------
    RuntimeError
        If ``backend_products`` has no ``product_name``.
    """
    if product_name not in backend_products:
        raise RuntimeError(
            f"The shared restoration backend did not create {product_name!r}."
        )
    return backend_products[product_name]


@shares_param_docs
def restore_taylor_terms(
    residual_ordered,
    model_ordered,
    beam_taylor,
    pixel_size,
    processing_function_threads,
    primary_beam,
    primary_beam_limit,
    restoration_output,
    restoring_beam,
    fft_backend,
):
    """Restore the continuum Taylor terms in one call of the shared restoration.

    With ``primary_beam`` (a ``(time, taylor_term, polarization, l, m)``
    array) the corrected terms divide by it; the products that
    ``restoration_output`` asks for are required. Returns the products and
    their timing.

    Parameters
    ----------
    residual_ordered, model_ordered : xarray.DataArray
        Residual and model Taylor terms with the dimensions ``(time,
        taylor_term, polarization, l, m)``, in that order.
    beam_taylor : xarray.DataArray
        Beam-fit parameters ``[major, minor, pa]`` in radians with the
        dimensions ``(time, taylor_term, polarization, beam_params)``, in that
        order; those of polarization 0 restore every polarization.
    pixel_size : float
        Absolute image-cell size in radians.
    processing_function_threads : int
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
    primary_beam : xarray.DataArray or None
        Primary-beam power the corrected terms divide by; may be ``None``
        without a corrected output.
    primary_beam_limit : float
        Beam cutoff below which corrected pixels are set to NaN.
    restoration_output : {"apparent", "primary_beam_corrected", "both"}
        Products to compute: ``"apparent"``, ``"primary_beam_corrected"`` or
        ``"both"``.
    restoring_beam : array_like or None
        Target beam ``[major, minor, pa]`` in radians; ``None`` restores each
        plane with its own beam.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.

    Returns
    -------
    products : dict[str, numpy.ndarray]
        Requested arrays of :func:`restore_image_arrays`, keyed by
        ``"apparent"`` and/or ``"primary_beam_corrected"``.
    timing : dict
        Timing of :func:`restore_image_arrays`.

    Raises
    ------
    RuntimeError
        If :func:`restore_image_arrays` did not make a requested product
        (:func:`require_backend_product`).
    """
    products, array_timing = restore_image_arrays(
        residual_ordered.values,
        model_ordered.values,
        beam_taylor.values,
        pixel_size,
        processing_function_threads=processing_function_threads,
        primary_beam=(primary_beam.values if primary_beam is not None else None),
        primary_beam_limit=primary_beam_limit,
        output=restoration_output,
        restoring_beam=restoring_beam,
        fft_backend=fft_backend,
    )
    for required_product in (
        {"apparent"} if restoration_output in {"apparent", "both"} else set()
    ) | (
        {"primary_beam_corrected"}
        if restoration_output in {"primary_beam_corrected", "both"}
        else set()
    ):
        require_backend_product(products, required_product)
    return products, array_timing


def check_continuum_restore_configuration(config, img_xds):
    """Check the configuration of a continuum restore.

    Parameters
    ----------
    config : mapping
        The arguments of the restore: those of
        :func:`restore_continuum_image`, or of an imager's
        ``imaging_conclude`` with the imager's ``continuum_mode``. A
        ``continuum_mode`` of ``None`` is not checked: the restore reads it
        from the image. The name of the ``imager`` gives the field layout;
        without it the image has one field.
    img_xds : xarray.Dataset
        The image to restore; a ``restoring_beam`` must fit its grid.
    """
    from astroviper.processing_functions.imaging.config_check import (
        CONTINUUM_SINGLE_FIELD,
        check_driver_workflow,
    )
    from astroviper.processing_functions.imaging.config_check.common import (
        continuum_imaging_mode,
    )
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_deconvolver,
    )

    deconvolver = config["deconvolver"]
    restoring_beam = config["restoring_beam"]

    mode = CONTINUUM_SINGLE_FIELD
    if config.get("imager") is not None:
        mode = continuum_imaging_mode(config["imager"])
    check_deconvolver(deconvolver, mode=mode)
    config = {**config, "restore": True}
    if config["continuum_mode"] is None:
        del config["continuum_mode"]
    check_driver_workflow(config, mode=mode)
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


def resolve_continuum_restoration_products(
    img_xds, image_data_group_in_residual_name, image_data_group_in_model_name
):
    """The residual and the model that a continuum restore reads.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The image to restore.
    image_data_group_in_residual_name : str
        The data group of the residual.
    image_data_group_in_model_name : str
        The data group of the model.

    Returns
    -------
    residual_name, model_name : str
        Their variables, each with a ``taylor_term`` dimension of at least one
        term.

    Raises
    ------
    ValueError
        If either has no ``taylor_term`` dimension or no Taylor term.
    """
    # ------------------------------------------------------------------
    # Resolve the residual and model variables using the shared role contract.
    # Taylor-axis checks and cube-view construction remain local to continuum.
    # ------------------------------------------------------------------
    residual_name = resolve_restoration_product(
        img_xds, image_data_group_in_residual_name, "sky"
    )
    model_name = resolve_restoration_product(
        img_xds, image_data_group_in_model_name, "sky"
    )

    residual_da = img_xds[residual_name]
    model_da = img_xds[model_name]

    for variable_name, data_array in (
        (residual_name, residual_da),
        (model_name, model_da),
    ):
        if "taylor_term" not in data_array.dims:
            raise ValueError(
                f"{variable_name!r} must contain a 'taylor_term' "
                f"dimension. Found {data_array.dims}."
            )

        if data_array.sizes["taylor_term"] < 1:
            raise ValueError(f"{variable_name!r} contains no Taylor terms.")

    return residual_name, model_name


def prepare_continuum_restoration(
    img_xds,
    residual_name,
    model_name,
    image_data_group_in_residual_name,
    deconvolver,
):
    """The arrays that a continuum restore restores, in the order it restores
    them.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The image to restore.
    residual_name, model_name : str
        Its residual and model
        (:func:`resolve_continuum_restoration_products`).
    image_data_group_in_residual_name : str
        The data group of the residual, which names the PSF and its beam.
    deconvolver : str
        The deconvolver, whose ``prepare_restoration`` gives the residual to
        restore.

    Returns
    -------
    dict
        ``residual_da``, ``model_da`` and ``beam_da`` (the variables);
        ``restoration_residual_da``; ``image_dims``,
        ``("time", "taylor_term", "polarization", "l", "m")``;
        ``residual_ordered`` and ``model_ordered`` (in that order);
        ``taylor_coord``; ``beam_taylor``, the PSF beam of every Taylor term
        ``(time, taylor_term, polarization, beam_params)``; ``pixel_size`` in
        radians.
    """
    from astroviper.processing_functions.imaging.config_check.predicates import (
        require_square_pixels,
    )
    from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
        DECONVOLVERS,
    )

    residual_da = img_xds[residual_name]
    model_da = img_xds[model_name]

    # ------------------------------------------------------------------
    # Resolve the PSF.
    # ------------------------------------------------------------------
    psf_name = resolve_restoration_product(
        img_xds,
        image_data_group_in_residual_name,
        "point_spread_function",
    )

    psf_da = img_xds[psf_name]
    for plane_dimension in ("psf_taylor_order", "taylor_term", "frequency"):
        if plane_dimension in psf_da.dims and psf_da.sizes[plane_dimension] < 1:
            raise ValueError(
                f"PSF variable {psf_name!r} contains no Taylor-order planes."
            )

    restoration_residual_da = DECONVOLVERS[deconvolver].prepare_restoration(
        residual_da, psf_da
    )

    # ------------------------------------------------------------------
    # Resolve the fitted restoring beam.
    # ------------------------------------------------------------------
    beam_fit_key = "beam_fit_params_point_spread_function"
    beam_name = resolve_restoration_product(
        img_xds,
        image_data_group_in_residual_name,
        beam_fit_key,
    )

    beam_da = img_xds[beam_name]

    image_dims = ("time", "taylor_term", "polarization", "l", "m")
    for variable_name, data_array in (
        (residual_name, restoration_residual_da),
        (model_name, model_da),
    ):
        missing_dims = [dim for dim in image_dims if dim not in data_array.dims]
        if missing_dims:
            raise ValueError(
                f"{variable_name!r} is missing restoration dimensions {missing_dims}."
            )
    residual_ordered = restoration_residual_da.transpose(*image_dims)
    model_ordered = model_da.transpose(*image_dims)
    taylor_coord = residual_ordered.taylor_term

    beam_plane = beam_da
    for plane_dimension in ("frequency", "taylor_term", "psf_taylor_order"):
        if plane_dimension in beam_plane.dims:
            beam_plane = beam_plane.isel({plane_dimension: 0}, drop=True)
    beam_taylor = repeat_for_taylor(beam_plane, taylor_coord)
    expected_beam_dims = ("time", "taylor_term", "polarization", "beam_params")
    missing_beam_dims = [
        dim for dim in expected_beam_dims if dim not in beam_taylor.dims
    ]
    if missing_beam_dims:
        raise ValueError(
            f"Beam variable {beam_name!r} cannot be converted to dimensions "
            f"{expected_beam_dims}. Missing dimensions: {missing_beam_dims}."
        )
    beam_taylor = beam_taylor.transpose(*expected_beam_dims)

    pixel_size = require_square_pixels(
        [img_xds[axis].values[1] - img_xds[axis].values[0] for axis in ("l", "m")]
    )

    return {
        "residual_da": residual_da,
        "model_da": model_da,
        "beam_da": beam_da,
        "restoration_residual_da": restoration_residual_da,
        "image_dims": image_dims,
        "residual_ordered": residual_ordered,
        "model_ordered": model_ordered,
        "taylor_coord": taylor_coord,
        "beam_taylor": beam_taylor,
        "pixel_size": pixel_size,
    }


def _spectral_products_of_ratios(
    restoration_residual_da,
    apparent_da,
    corrected_da,
    corrected_spectral_residual,
    correction_primary_beam,
):
    """The spectral index and what belongs to it, from the ratios of the restored terms of
    :func:`write_continuum_restoration`."""
    spectral_restored_da = apparent_da
    spectral_residual_da = restoration_residual_da
    if corrected_da is not None:
        # The corrected Taylor stack is the best estimate of the intrinsic sky.
        spectral_restored_da = corrected_da
        spectral_residual_da = corrected_spectral_residual

    flat_noise_residual_zero_da = restoration_residual_da.isel(taylor_term=0, drop=True)
    flat_noise_restored_zero_da = None
    if spectral_restored_da is not None:
        if apparent_da is not None:
            flat_noise_restored_zero_da = apparent_da.isel(taylor_term=0, drop=True)
        elif corrected_da is not None:
            correction_beam_zero = correction_primary_beam.isel(
                taylor_term=0, drop=True
            )
            # Corrected-only output deliberately avoids constructing another
            # full restored Taylor stack; only its tt0 flat-noise proxy is
            # needed for the spectral-product validity mask.
            flat_noise_restored_zero_da = (
                corrected_da.isel(taylor_term=0, drop=True) * correction_beam_zero
            )
    return (
        _restored_spectral_products(
            spectral_restored_da,
            spectral_residual_da,
            flat_noise_restored_zero_da=flat_noise_restored_zero_da,
            flat_noise_residual_zero_da=flat_noise_residual_zero_da,
        )
        if spectral_restored_da is not None
        else {}
    )


def write_continuum_restoration(
    img_xds,
    prepared,
    products,
    array_timing,
    corrected_spectral_residual,
    correction_primary_beam,
    image_data_group_in_residual_name,
    image_data_group_out_restore_name,
    restoration_output,
    restoring_beam,
    spectral_products=None,
):
    """Write the products of a continuum restore into the image, in place.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The image restored; changed in place: the restored Taylor images,
        ``BEAM_FIT_PARAMS_SKY_RESTORED``, the spectral products and the
        restored data group.
    prepared : dict
        The arrays of :func:`prepare_continuum_restoration`.
    products : dict of str to numpy.ndarray
        The restored Taylor terms, ``"apparent"`` and or
        ``"primary_beam_corrected"``, in the order ``prepared["image_dims"]``.
    array_timing : dict
        The seconds of each product.
    corrected_spectral_residual, correction_primary_beam : xarray.DataArray or None
        With a primary-beam corrected product, the corrected residual and the
        primary beam of the correction; else ``None``.
    image_data_group_in_residual_name : str
        The data group of the residual.
    image_data_group_out_restore_name : str
        The data group of the restored images.
    restoration_output : {"apparent", "primary_beam_corrected", "both"}
        The restored images.
    restoring_beam : sequence of float or None
        The target beam, or ``None``.
    spectral_products : dict of str to xarray.DataArray, optional
        ``ALPHA``, ``ALPHA_ERROR`` and ``BETA`` of an imager that makes them itself.
        ``None`` (default): they are made here from the ratios of the restored terms.

    Returns
    -------
    pandas.DataFrame
        ``T_restore`` and, with a primary-beam corrected product,
        ``T_correct_sky_by_primary_beam``.
    """
    import pandas as pd

    from astroviper.utils.data_group_tools import (
        create_data_groups_in_and_out,
        modify_data_groups_xds,
    )

    residual_da = prepared["residual_da"]
    beam_da = prepared["beam_da"]
    restoration_residual_da = prepared["restoration_residual_da"]
    residual_ordered = prepared["residual_ordered"]
    needs_primary_beam = restoration_output in {"primary_beam_corrected", "both"}

    apparent_name = "SKY_RESTORED_FLAT_NOISE"
    corrected_name = "SKY_RESTORED_FLAT_SKY"
    sky_name = (
        corrected_name
        if restoration_output == "primary_beam_corrected"
        else apparent_name
    )
    _, continuum_restored_group = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_residual_name,
        data_group_out_name=image_data_group_out_restore_name,
        data_group_out_modified={"sky": sky_name},
        overwrite=True,
    )
    if restoring_beam is None:
        # The restore applies the plane zero beam of the first polarization to
        # every Taylor term and polarization.
        restored_beams = fill_planes_without_fit(
            beam_da.isel(
                {
                    dim: [0]
                    for dim in (
                        "frequency",
                        "taylor_term",
                        "psf_taylor_order",
                        "polarization",
                    )
                    if dim in beam_da.dims
                }
            ).values,
            NO_FIT_BEAM,
        )
    else:
        restored_beams = restoring_beam
    img_xds["BEAM_FIT_PARAMS_SKY_RESTORED"] = _restored_beam_variable(
        beam_da, restored_beams
    )
    continuum_restored_group["beam_fit_params_sky"] = "BEAM_FIT_PARAMS_SKY_RESTORED"

    apparent_da = None
    if "apparent" in products:
        apparent_da = residual_ordered.copy(data=products["apparent"]).transpose(
            *residual_da.dims
        )
        img_xds[apparent_name] = apparent_da

    corrected_da = None
    if "primary_beam_corrected" in products:
        corrected_da = residual_ordered.copy(
            data=products["primary_beam_corrected"]
        ).transpose(*residual_da.dims)
        img_xds[corrected_name] = corrected_da
        if restoration_output == "both":
            continuum_restored_group["sky_flat_sky"] = corrected_name

    if spectral_products is None:
        spectral_products = _spectral_products_of_ratios(
            restoration_residual_da,
            apparent_da,
            corrected_da,
            corrected_spectral_residual,
            correction_primary_beam,
        )
    for product_name, product in spectral_products.items():
        img_xds[product_name] = product
    if "ALPHA" in spectral_products:
        continuum_restored_group["alpha"] = "ALPHA"
        continuum_restored_group["alpha_error"] = "ALPHA_ERROR"
    if "BETA" in spectral_products:
        continuum_restored_group["beta"] = "BETA"

    description = (
        "Continuum Taylor images restored with the shared clean-beam and "
        "primary-beam implementation."
    )
    if restoring_beam is not None:
        description += f" Restored to the beam {list(map(float, restoring_beam))} rad."
    modify_data_groups_xds(
        img_xds,
        data_group_out_name=image_data_group_out_restore_name,
        data_group_out=continuum_restored_group,
        description=description,
    )
    timing = {"T_restore": [float(array_timing["apparent"])]}
    if needs_primary_beam:
        timing["T_correct_sky_by_primary_beam"] = [
            float(array_timing["primary_beam_corrected"])
        ]
    return pd.DataFrame(timing)


def restore_continuum_single_field(
    img_xds,
    continuum_mode,
    restore_primary_beam_corrected,
    *,
    image_data_group_in_residual_name,
    image_data_group_in_model_name,
    image_data_group_out_restore_name,
    processing_function_threads,
    primary_beam_limit,
    deconvolver,
    restoration_output,
    restoring_beam,
    fft_backend,
):
    """The restore of a continuum imager, whose configuration is checked.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The image to restore. Changed in place: its restored products are added.
    continuum_mode : {"mfs", "mvc"}
        The mode of the imager; the metadata of the image must name it.
    restore_primary_beam_corrected : callable
        The restore with the imager's correction for the primary beam, called
        when ``restoration_output`` asks for a corrected image (see
        :mod:`~astroviper.processing_functions.imaging.imaging_conclude.restore_primary_beam_corrected`).
    image_data_group_in_residual_name, image_data_group_in_model_name, image_data_group_out_restore_name, processing_function_threads, primary_beam_limit, deconvolver, restoration_output, restoring_beam, fft_backend
        As for :func:`restore_continuum_image`.

    Returns
    -------
    timing_df : pandas.DataFrame
        The timing of :func:`write_continuum_restoration`.
    """
    residual_name, model_name = resolve_continuum_restoration_products(
        img_xds, image_data_group_in_residual_name, image_data_group_in_model_name
    )
    resolve_restoration_continuum_mode(img_xds, img_xds[residual_name], continuum_mode)
    prepared = prepare_continuum_restoration(
        img_xds,
        residual_name,
        model_name,
        image_data_group_in_residual_name,
        deconvolver,
    )
    if restoration_output == "apparent":
        products, array_timing = restore_taylor_terms(
            prepared["residual_ordered"],
            prepared["model_ordered"],
            prepared["beam_taylor"],
            prepared["pixel_size"],
            processing_function_threads=processing_function_threads,
            primary_beam=None,
            primary_beam_limit=primary_beam_limit,
            restoration_output=restoration_output,
            restoring_beam=restoring_beam,
            fft_backend=fft_backend,
        )
        corrected_spectral_residual = correction_primary_beam = None
    else:
        (
            products,
            array_timing,
            corrected_spectral_residual,
            correction_primary_beam,
        ) = restore_primary_beam_corrected(
            img_xds,
            prepared,
            image_data_group_in_residual_name=image_data_group_in_residual_name,
            primary_beam_limit=primary_beam_limit,
            restoration_output=restoration_output,
            restoring_beam=restoring_beam,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
        )
    return write_continuum_restoration(
        img_xds,
        prepared,
        products,
        array_timing,
        corrected_spectral_residual,
        correction_primary_beam,
        image_data_group_in_residual_name,
        image_data_group_out_restore_name,
        restoration_output,
        restoring_beam,
    )


def _refuse_image_with_beam_models(img_xds):
    """Raise for a stored image that :func:`restore_continuum_image` would divide by wrong
    terms: its attribute ``imager`` names an imager with beam models."""
    from astroviper.processing_functions.imaging.imager_registry import IMAGERS

    imager = img_xds.attrs.get("imager")
    if imager in IMAGERS and IMAGERS[imager].uses_beam_models:
        raise ValueError(
            f"img_xds is an image of the imager {imager!r}, with beam_models: it cannot be "
            "restored again. Give restoring_beam to the application that makes the image."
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
    restoration_output="apparent",
    restoring_beam=None,
    continuum_mode=None,
    input_checked=False,
    fft_backend="scipy",
):
    """Restore the continuum image.

    Taylor planes are passed directly to the same array-level restoration core
    used by cube imaging. No temporary frequency cube is constructed. The
    caller may request the apparent restored stack, the intrinsic
    primary-beam-corrected stack, or both. These are stored as
    ``SKY_RESTORED_FLAT_NOISE`` and ``SKY_RESTORED_FLAT_SKY``, respectively.

    Every Taylor coefficient is restored independently with the same fitted
    clean beam. MFS first divides the apparent model and residual Taylor
    polynomials by ``PRIMARY_BEAM_TAYLOR``; MVC retains its common-primary-beam
    correction. Spectral-product values use the primary-beam-corrected Taylor
    stack whenever it is calculated, because that stack represents the
    inferred on-sky emission; their validity mask remains in the flat-noise
    convention so primary-beam-amplified edge noise cannot set its threshold.
    Invalid pixels are represented by NaN rather than a CASA lattice mask.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image dataset containing the residual image, sky model,
        point-spread function, and fitted restoring-beam parameters. Changed
        in place: the requested restored Taylor product or products are added.
        For at least two Taylor terms it also gains ``ALPHA`` and
        ``ALPHA_ERROR``; for at least three terms ``BETA`` as well. It also
        gains ``BEAM_FIT_PARAMS_SKY_RESTORED`` (role ``beam_fit_params_sky``),
        the beam the restore applied: the target, or without one the
        Taylor-zero PSF beam of the first polarization (Stokes I), in every
        polarization. Without a target a plane without a fit holds the beam
        ``tclean`` gives it, the first beam of largest area of the planes with
        a fit, or a circle of 1e-6 arcsec when no plane has one.

    image_data_group_in_residual_name : str, optional
        Name of the residual image data group.

    image_data_group_in_model_name : str, optional
        Name of the sky-model data group.

    image_data_group_out_restore_name : str, optional
        Name under which the restored image is registered.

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

    primary_beam_limit : float, optional
        Primary-beam cutoff below which the corrected image is blanked.

    primary_beam_key : str, optional
        Role key of the primary beam in the residual data group.

    deconvolver : {"hogbom", "asp", "mtmfs"}, optional
        Deconvolver that produced the model. MT-MFS restoration applies the
        Taylor Hessian's principal solution to a private copy of every residual
        Taylor term before restoration. The stored residual remains unchanged.

    restoration_output : {"apparent", "primary_beam_corrected", "both"}, default "apparent"
        Restored products to compute: ``"apparent"``, ``"primary_beam_corrected"``,
        or ``"both"``. Cube outputs are ``SKY_RESTORED`` and
        ``SKY_RESTORED_PRIMARY_BEAM_CORRECTED``; continuum outputs are
        ``SKY_RESTORED_FLAT_NOISE`` and ``SKY_RESTORED_FLAT_SKY``.
        Cube corrects the model and residual by the channel power primary beam
        before convolution. MFS divides their Taylor polynomials; MVC divides
        by its common power primary beam. Corrected pixels below
        ``primary_beam_limit`` are blanked with NaN. Imaging workflows use this
        selector only when ``restore=True``.

    restoring_beam : list of float, optional
        ``None`` restores each plane with its own PSF fit [CASA ``tclean``
        ``restoringbeam=''``]. ``[major, minor, pa]`` (FWHM and position angle
        in radians, as ``BEAM_FIT_PARAMS``; ``major >= minor > 0``,
        ``|pa| <= pi``) restores every plane to that beam as ``tclean`` does
        since CASA 5.6 (CAS-12148): the model is convolved with the unit-peak
        target beam, and the residual with the Gaussian that takes the plane's
        PSF beam to the target, times the ratio of the beam areas, so it is in
        Jy per target beam. ``SKY_RESIDUAL`` is unchanged. A plane whose PSF
        beam the target does not contain, or that has no PSF fit, keeps its
        residual unconvolved and unscaled, as ``tclean`` does, and is named in a
        warning. The continuum imager refuses a target that does not contain its
        PSF beam, and any target when its PSF fit failed, right after that fit
        in its first imaging cycle: the residual update has run, but no model
        update. With primary-beam correction a restore cutoff below 1e-3 is
        refused (``primary_beam_limit``; in cube imaging that of
        ``cycle_control_params``, where 0 restores at 0.2): in the transform to
        the target, the float32 rounding of the residual divided by the primary
        beam, large near its nulls, would spread over the corrected image. The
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
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.

    Returns
    -------
    None

    timing_df : pandas.DataFrame
        Timing information returned by the shared restoration core.

    Raises
    ------
    ValueError
        For an image that was made with ``beam_models``, whose terms are not divided by one
        primary beam here, and for a configuration that does not fit the image.

    Notes
    -----
    Primary-beam correction is not a post-restoration division: the apparent
    model and residual coefficients are corrected before clean-beam
    convolution. When corrected Taylor images are available, ``ALPHA`` and
    ``BETA`` are therefore formed from those images, and ``ALPHA_ERROR`` uses
    the corresponding corrected residual coefficients. ``ALPHA_ERROR`` is a
    CASA-style pixel-residual diagnostic, not a statistically calibrated
    one-sigma uncertainty. Validity is determined per time/polarization plane
    from the absolute flat-noise Taylor-zero image and one tenth of the peak
    absolute flat-noise principal Taylor-zero residual.

    With ``restoring_beam`` every Taylor term takes the Taylor-zero correction
    of its residual, as CASA restores every term with the Taylor-zero beam. For
    MFS with primary-beam correction it acts on the Taylor-divided residual
    terms, zero outside the cutoff, after the division,
    ``TaylorDivide(M) * B_T + TaylorDivide(R) * K``: the residual is divided
    before it is convolved, as the model is. ``ALPHA_ERROR`` and the validity
    threshold keep the unconvolved residuals, as CASA's ``calculateAlphaBeta``
    does."""

    if not input_checked:
        check_continuum_restore_configuration(locals(), img_xds)
    _refuse_image_with_beam_models(img_xds)

    from astroviper.processing_functions.imaging.config_check import (
        CONTINUUM_SINGLE_FIELD,
    )
    from astroviper.processing_functions.imaging.imager_registry import (
        IMAGERS,
        imager_name,
    )

    # The residual and the model are checked before the mode is resolved from
    # their metadata; the imager's imaging_conclude holds the restore.
    residual_name, _ = resolve_continuum_restoration_products(
        img_xds, image_data_group_in_residual_name, image_data_group_in_model_name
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
