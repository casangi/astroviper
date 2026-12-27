from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.optimize as optimize
import xarray as xr
from scipy.interpolate import interpn
from scipy.ndimage import label

from astroviper.processing_functions.image_analysis.gaussian_math import SIG2FWHM
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)

beam_initial_guess = [2.5, 2.5, 0.0]  # initial guess for [bmaj, bmin, pa]
expand_pixel = 5  # expand the fitting window by this many pixels on each side
# A Gaussian is 0 in double precision beyond this number of standard deviations.
_GAUSSIAN_REACH = 39.0
# Pixels of a PSF that one thread takes at a time.
_BLOCK_PIXELS = 1 << 18


def point_spread_function_gaussian_fit(
    img_xds: xr.Dataset,
    image_data_group_in_name="image",
    image_data_group_out_name="image",
    image_data_group_out_modified=None,
    overwrite=True,
    npix_window: tuple = (41, 41),
    sampling: tuple = (55, 55),
    cutoff: float = 0.35,
    interpolation_method: str = "splinef2d",
    processing_function_threads: int = 1,
    fitting_method: str = "astroviper",
    *,
    input_checked: bool = False,
):
    """
    fit 2D gaussian to psf

    For every (time, frequency, polarization) slice the main lobe of the PSF is
    isolated and a 2D Gaussian is fit to it. The maximum sidelobe is measured
    after subtracting that fitted main beam, following CASA's cycle-threshold
    convention. Both results are written back into ``img_xds``.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The input data cube.
        Changed in place: the beam-fit parameters and the maximum sidelobe are
        added (named according to ``image_data_group_out_modified``), with the
        ``beam_params_label`` coordinate.
    image_data_group_in_name : str
        The name of the image data group to fit. Default is 'image'.
    image_data_group_out_name : str
        The name of the image data group to write the results to. Default is
        'image'.
    image_data_group_out_modified : dict
        Maps the logical output names to the dataset variable names used to
        store the results. Defaults to writing the Gaussian fit parameters to
        ``BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION`` (key
        ``beam_fit_params_point_spread_function``) and the maximum sidelobe
        level to ``MAX_SIDELOBE_POINT_SPREAD_FUNCTION`` (key
        ``max_sidelobe_point_spread_function``).
    overwrite : bool, default True
        Whether to overwrite an existing output data group of the same name.
    npix_window : tuple
        The size of the search window in pixels. Both values must be odd
        integers so the window is centered on the peak.
    sampling : tuple
        The sampling of the fitting grid in pixels.
    cutoff : float
        The cutoff value for the fitting.
    interpolation_method : str
        The interpolation method to use when resampling the PSF for fitting.
    processing_function_threads : int, default 1
        Number of worker threads used to fit individual (time, frequency,
        polarization) PSF slices concurrently via a ``ThreadPoolExecutor``.
        A count below 1 runs one thread.  Each slice writes to
        its own output entry, so the threaded result is identical to the
        serial one.

    fitting_method : str
        ``"astroviper"`` (default) uses this module's spline-resampled
        least-squares fit; ``"casa"`` uses the C++ port of CASA's
        ``StokesImageUtil::FitGaussianPSF`` (CAS-13022, the fit behind
        ``tclean``'s restoring beam), with ``cutoff`` as CASA ``psfcutoff``.
        The maximum-sidelobe computation is identical for both.

    input_checked : bool, optional
        Skip shared configuration checks when an upper layer already ran them.
        The original fitter and product guards still execute.

    Returns
    -------
    None

    Notes:
    -----
    - Returns NaN values for beam parameters if the fitting fails
    - A plane without data, whose pixels are all 0, has no beam: its parameters are 0
      with both fitting methods. The common beam of a cube leaves it out.
    - L-BFGS-B optimization method is used with bounds on parameters
    - Fitted covariance is transformed from the resampled grid to angular
      coordinates before extracting the major/minor FWHM and position angle.
      This preserves rotated ellipses when the fitting window or sampling
      has unequal axis scales. The major-axis direction is
      ``(sin(pa), -cos(pa))`` in the physical ``(l, m)`` pixel-axis frame.
    - The maximum sidelobe level is a fraction of the PSF peak (dimensionless);
      it is 0 for a slice without a positive pixel, which is no PSF.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_model_update,
        )

        check_model_update(
            {**locals(), "psf_fitting_method": fitting_method}, mode=CUBE_SINGLE_FIELD
        )
    from astroviper.processing_functions.imaging.utils.shared_planes import (
        one_of_shared_planes,
    )

    if image_data_group_out_modified is None:
        image_data_group_out_modified = {
            "beam_fit_params_point_spread_function": "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
            "max_sidelobe_point_spread_function": "MAX_SIDELOBE_POINT_SPREAD_FUNCTION",
        }

    image_data_group_in, image_data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
    )
    psf_name = image_data_group_in["point_spread_function"]

    sampling = np.array(sampling)
    npix_window = np.array(npix_window)

    # pixel increments (radians)
    delta = np.array(
        [
            img_xds[psf_name]["l"][1] - img_xds[psf_name]["l"][0],
            img_xds[psf_name]["m"][1] - img_xds[psf_name]["m"][0],
        ]
    )

    # One fit serves for all polarizations if they share one plane.
    psf = one_of_shared_planes(img_xds[psf_name].values)
    psf_shape = psf.shape
    blc, trc, max_sidelobe = find_main_lobe(npix_window, cutoff, psf)
    # blc/trc are per-slice arrays of shape (time, frequency, polarization, 2).
    # Expand each slice's fitting window and clamp it to the image bounds.
    blc = blc - expand_pixel
    trc = trc + expand_pixel
    blc = np.maximum(blc, 0)
    trc[..., 0] = np.minimum(trc[..., 0], psf_shape[3] - 1)
    trc[..., 1] = np.minimum(trc[..., 1], psf_shape[4] - 1)

    if fitting_method == "casa":
        from astroviper.processing_functions.image_analysis.psf_gaussian_fit_cpp import (
            fit_psf_beam,
        )

        # The fit of CASA refuses a plane without data.
        has_data = np.array([psf[plane].any() for plane in np.ndindex(psf.shape[:3])])
        has_data = has_data.reshape(psf.shape[:3])
        ellipse_params = np.zeros((*psf.shape[:3], 3))
        if has_data.any():
            ellipse_params[has_data] = fit_psf_beam(
                psf if has_data.all() else psf[has_data][None, None],
                delta,
                psfcutoff=cutoff,
                processing_function_threads=processing_function_threads,
            ).reshape(-1, 3)
    elif fitting_method == "astroviper":
        ellipse_params = psf_gaussian_fit_core(
            psf,
            blc,
            trc,
            sampling,
            cutoff,
            delta,
            interpolation_method,
            processing_function_threads=processing_function_threads,
            input_checked=True,
        )
    max_sidelobe = _max_sidelobe_after_gaussian_subtraction(
        psf,
        ellipse_params,
        delta,
        fallback=max_sidelobe,
        processing_function_threads=processing_function_threads,
    )
    n_shared = img_xds[psf_name].shape[2] // psf_shape[2]
    ellipse_params = np.repeat(ellipse_params, n_shared, axis=2)
    max_sidelobe = np.repeat(max_sidelobe, n_shared, axis=2)

    img_xds.coords["beam_params_label"] = ["major", "minor", "pa"]

    img_xds[image_data_group_out["beam_fit_params_point_spread_function"]] = (
        xr.DataArray(
            ellipse_params,
            dims=["time", "frequency", "polarization", "beam_params"],
            attrs={"unit": "rad", "type": "point_spread_function_metadata"},
        )
    )

    img_xds[image_data_group_out["max_sidelobe_point_spread_function"]] = xr.DataArray(
        max_sidelobe,
        dims=["time", "frequency", "polarization"],
        attrs={"unit": "", "type": "point_spread_function_metadata"},
    )

    modify_data_groups_xds(
        img_xds,
        image_data_group_out_name,
        image_data_group_out,
        description="Added UV sampling grid to img_xds with add_uv_sampling_grid_single_field.",
    )


def _max_sidelobe_after_gaussian_subtraction(
    psf_image,
    ellipse_params,
    delta,
    fallback=None,
    processing_function_threads=1,
):
    """Measure CASA-style PSF sidelobes after removing the fitted main beam."""
    psf_image = np.asarray(psf_image)
    ellipse_params = np.asarray(ellipse_params)
    output = np.zeros(psf_image.shape[:3], dtype=np.float64)

    for index in np.ndindex(psf_image.shape[:3]):
        sidelobe = _max_sidelobe_2d(
            psf_image[index], ellipse_params[index], delta, processing_function_threads
        )
        if sidelobe is None:
            if fallback is not None:
                output[index] = fallback[index]
            continue
        output[index] = sidelobe

    return output


def _max_sidelobe_2d(psf_2d, beam, delta, processing_function_threads=1):
    """Sidelobe level of one (l, m) PSF slice after subtracting its fitted beam.

    Returns ``None`` when the slice has no finite pixel, no valid beam or no
    positive peak. The slice is read in blocks of its rows, and the beam is made
    only where it is not 0. The result is, bit for bit, that of
    ``peak * exp(-((major / sigma_major)**2 + (minor / sigma_minor)**2) / 2)``
    on meshgrids of the whole slice.
    """
    from astroviper.processing_functions.imaging.utils.row_blocks import (
        for_row_blocks,
    )

    if not (np.all(np.isfinite(beam)) and np.all(beam[:2] > 0.0)):
        return None

    def in_blocks(function):
        return for_row_blocks(
            function, psf_2d.shape, processing_function_threads, _BLOCK_PIXELS
        )

    def minimum_and_peak(rows):
        block = psf_2d[rows]
        finite = np.isfinite(block)
        # A pixel that is not finite counts as 0 for the peak.
        finite_psf = block if finite.all() else np.where(finite, block, 0.0)
        i_l, i_m = np.unravel_index(np.argmax(finite_psf), block.shape)
        minimum = np.min(block, where=finite, initial=np.inf)
        return minimum, (finite_psf[i_l, i_m], rows.start + i_l, i_m)

    minima, peaks = zip(*in_blocks(minimum_and_peak), strict=True)
    # max takes the first of equal peaks, as argmax of the whole slice does.
    peak, peak_l, peak_m = max(peaks, key=lambda peak_and_place: peak_and_place[0])
    if peak <= 0.0:
        return None

    l_offset = (np.arange(psf_2d.shape[0]) - peak_l) * abs(delta[0])
    m_offset = (np.arange(psf_2d.shape[1]) - peak_m) * abs(delta[1])
    # Match the fitted/restoring-beam PA convention: the major axis
    # points along (sin(PA), -cos(PA)), so theta = pi/2 - PA.
    theta = 0.5 * np.pi - beam[2]
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    sigma_major = beam[0] / SIG2FWHM
    sigma_minor = beam[1] / SIG2FWHM
    reach = _GAUSSIAN_REACH * max(sigma_major, sigma_minor)
    m_near = np.flatnonzero(np.abs(m_offset) <= reach)
    m_near = slice(m_near[0], m_near[-1] + 1)

    def delobed_maximum(rows):
        block = psf_2d[rows].astype(np.float64)
        finite = np.isfinite(block)
        l_near = np.abs(l_offset[rows]) <= reach
        if l_near.any():
            l, m = l_offset[rows][l_near], m_offset[m_near]  # noqa: E741
            major = np.subtract.outer(l * cos_theta, m * sin_theta)
            minor = np.add.outer(l * sin_theta, m * cos_theta)
            exponent = (major / sigma_major) ** 2 + (minor / sigma_minor) ** 2
            block[l_near, m_near] -= peak * np.exp(-0.5 * exponent)
        return np.max(block, where=finite, initial=-np.inf)

    return max(abs(min(minima)), abs(max(in_blocks(delobed_maximum))))


def _find_main_lobe_2d(npix_window, threshold, psf_2d):
    """
    Find the main lobe of a single 2D (l, m) PSF slice.

    Args:
        npix_window (tuple): The size of the search window in pixels.
        threshold (float): A threshold as a fraction of the peak value used to
            isolate the main lobe.
        psf_2d (np.ndarray): A single 2D PSF slice with dimensions (l, m).

    Returns:
        blc (np.ndarray): Bottom-left corner of the main lobe as [l, m]. On each
            side of the peak the box reaches at least as many pixels along l as
            along m, within the image.
        trc (np.ndarray): Top-right corner of the main lobe as [l, m].
        max_sidelobe (float): Largest magnitude outside the main lobe.
    """
    n_l, n_m = psf_2d.shape

    # argmax of a whole read-only slice would copy it.
    peak_l = np.argmax(psf_2d.max(axis=1))
    peak_m = np.argmax(psf_2d[peak_l])
    peak_intensity = psf_2d[peak_l, peak_m]
    if peak_intensity == 0:
        return np.array([0, 0]), np.array([n_l - 1, n_m - 1]), 0.0

    # A window centred on the peak limits the search. npix_window is enforced odd
    # upstream, so peak +/- npix_window // 2 (with an inclusive upper bound) yields
    # exactly npix_window pixels centred on the peak.
    l0 = max(0, peak_l - npix_window[0] // 2)
    l1 = min(n_l, peak_l + npix_window[0] // 2 + 1)
    m0 = max(0, peak_m - npix_window[1] // 2)
    m1 = min(n_m, peak_m + npix_window[1] // 2 + 1)
    window = psf_2d[l0:l1, m0:m1]

    # The main lobe is the connected component of the pixels above the threshold
    # that contains the peak.
    labels, _ = label(window > peak_intensity * threshold)
    main_lobe_label = labels[peak_l - l0, peak_m - m0]
    in_lobe = labels == main_lobe_label

    has_lobe = in_lobe & (window != 0)
    l_min, l_max = l0 + np.flatnonzero(has_lobe.any(axis=1))[[0, -1]]
    m_min, m_max = m0 + np.flatnonzero(has_lobe.any(axis=0))[[0, -1]]
    # The distances from the peak are compared, not the pixel numbers: the peak
    # has another number along l than along m if the image is not square.
    l_min = max(min(l_min, peak_l - (peak_m - m_min)), 0)
    l_max = min(max(l_max, peak_l + (m_max - peak_m)), n_l - 1)

    if main_lobe_label == 0:
        # No pixel is above the threshold, or the peak is not a number.
        max_sidelobe = 0.0 * peak_intensity
    else:
        # The per cycle threshold depends on the largest sidelobe magnitude. A
        # negative sidelobe is just as capable of destabilizing a model update as
        # a positive one, so do not discard it when estimating the safe cycle
        # threshold.
        outside = [psf_2d[:l0], psf_2d[l1:], psf_2d[l0:l1, :m0], psf_2d[l0:l1, m1:]]
        outside.append(np.where(in_lobe, 0, window))
        max_sidelobe = max(
            abs(extreme(part))
            for part in outside
            if part.size
            for extreme in (np.min, np.max)
        )
    return np.array([l_min, m_min]), np.array([l_max, m_max]), max_sidelobe


def find_main_lobe(npix_window, threshold, psf_image):
    """
    Finds the main lobe of a PSF image independently for every
    (time, frequency, polarization) slice.

    Each 2D (l, m) slice is processed on its own, so the returned bounding box
    and sidelobe level reflect that slice's main lobe rather than a single box
    derived from the global peak. The window defined by ``npix_window`` is used
    to handle large images efficiently.

    Args:
        npix_window (tuple): The size of the window in pixels for searching features.
        threshold (float): A threshold in fraction of peak value for determining the main lobe.
        psf_image (np.ndarray): The input PSF image with 5 dimensions (time, frequency, polarization, l, m).

    Returns:
        blc (np.ndarray): Per-slice bottom-left corners of the bounding box,
            shape (time, frequency, polarization, 2) as [l, m].
        trc (np.ndarray): Per-slice top-right corners of the bounding box,
            shape (time, frequency, polarization, 2) as [l, m].
        max_sidelobe (np.ndarray): Per-slice maximum sidelobe level,
            shape (time, frequency, polarization).
    """
    planes = psf_image.shape[:3]
    blc = np.zeros((*planes, 2), dtype=int)
    trc = np.zeros((*planes, 2), dtype=int)
    max_sidelobe = np.zeros(planes, dtype=np.float64)

    for index in np.ndindex(planes):
        blc[index], trc[index], max_sidelobe[index] = _find_main_lobe_2d(
            npix_window, threshold, psf_image[index]
        )

    return blc, trc, max_sidelobe


def beam_chi2(params, psf_ravel_masked, x_grid, y_grid, psf_mask):
    """
    Chi-squared function for beam fitting.

    psf_ravel_masked : pre-ravelled and masked PSF values (non-NaN pixels)
    x_grid, y_grid   : pre-computed centred coordinate grids (shape: sampling_x, sampling_y)
    psf_mask         : boolean mask of non-NaN pixels in the ravelled PSF
    """
    width_x, width_y, rotation = params
    cos_r = np.cos(rotation)
    sin_r = np.sin(rotation)
    xp = x_grid * cos_r - y_grid * sin_r
    yp = x_grid * sin_r + y_grid * cos_r
    gaussian = np.exp(-(xp**2 / width_x**2 + yp**2 / width_y**2) / 2.0)
    return np.sum((gaussian.ravel()[psf_mask] - psf_ravel_masked) ** 2)


def psf_gaussian_fit_core(
    image_to_fit,
    blc,
    trc,
    sampling,
    cutoff,
    delta,
    interpolation_method="linear",
    processing_function_threads: int = 1,
    *,
    input_checked=False,
):
    """
    core function to fit gaussian to psf

    Each (time, frequency, polarization) slice is fit independently using its
    own bounding box, so a different main-lobe window may be used per slice.

    Parameters
    ----------
    image_to_fit : np.ndarray
        The input data cube (time, frequency, polarization, l, m).
    blc : np.ndarray
        Bottom-left corner(s) of the fitting window. Either a single ``[l, m]``
        pair applied to every slice, or a per-slice array of shape
        ``(time, frequency, polarization, 2)``.
    trc : np.ndarray
        Top-right corner(s) of the fitting window, with the same shape
        conventions as ``blc``.
    sampling : np.ndarray
        The sampling of the fitting grid in pixels.
    cutoff : float
        The cutoff value for the fitting.
    delta : np.ndarray
        The pixel size in radians.
    processing_function_threads : int, default 1
        Number of worker threads used to fit (time, chan, pol) slices
        concurrently via a ``ThreadPoolExecutor``. A count below 1 runs
        one thread. Each slice writes to its own entry in
        the output, so results are independent of the thread count.
    input_checked : bool, optional
        Skip fitting-grid checks already performed by the calling layer.
        Checks and handling of the actual PSF remain active.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
            check_psf_fit_counts,
        )

        check_psf_fit_counts("sampling", sampling)
    sampling = np.asarray(sampling)

    ellipse_params = np.zeros(image_to_fit.shape[0:3] + (3,), dtype=np.float64)
    # fmax skips NaN, so it is NaN only if all pixels are.
    if np.isnan(np.fmax.reduce(image_to_fit, axis=None)):
        return ellipse_params + np.nan
    elif not image_to_fit.any():
        return ellipse_params

    n_time, n_chan, n_pol = image_to_fit.shape[0:3]

    # Normalise blc/trc to per-slice arrays so a single ``[l, m]`` pair is
    # broadcast to every (time, frequency, polarization) slice, while per-slice
    # arrays of shape (time, frequency, polarization, 2) are used as-is.
    blc = np.asarray(blc, dtype=int)
    trc = np.asarray(trc, dtype=int)
    if blc.ndim == 1:
        blc = np.broadcast_to(blc, (n_time, n_chan, n_pol, 2))
        trc = np.broadcast_to(trc, (n_time, n_chan, n_pol, 2))

    # The interpolated image is transposed into (m, l) for the fit. Keep
    # that order explicitly, including rectangular/even sampling grids.
    x_grid, y_grid = np.meshgrid(
        np.arange(sampling[1]) - (sampling[1] - 1) / 2.0,
        np.arange(sampling[0]) - (sampling[0] - 1) / 2.0,
        indexing="ij",
    )

    bound = [(None, None), (None, None), (-np.pi / 2, np.pi / 2)]

    def _fit_slice(time, chan, pol):
        # Each slice uses its own bounding box, so the fitting window and the
        # interpolation grid are rebuilt per slice.
        xmin = blc[time, chan, pol, 0]
        ymin = blc[time, chan, pol, 1]
        xmax = trc[time, chan, pol, 0] + 1
        ymax = trc[time, chan, pol, 1] + 1
        npix_window = np.array([xmax - xmin, ymax - ymin])
        slice_to_fit = image_to_fit[time, chan, pol, xmin:xmax, ymin:ymax]

        d0 = np.arange(0, npix_window[0]) * np.abs(delta[0])
        d1 = np.arange(0, npix_window[1]) * np.abs(delta[1])
        interp_d0 = np.linspace(0, npix_window[0] - 1, sampling[0]) * np.abs(delta[0])
        interp_d1 = np.linspace(0, npix_window[1] - 1, sampling[1]) * np.abs(delta[1])

        d0_shape = interp_d0.shape[0]
        d1_shape = interp_d1.shape[0]

        xp_grid = np.repeat(interp_d0, d1_shape).reshape(d0_shape, d1_shape)
        yp_grid = np.repeat(interp_d1, d0_shape).reshape(d1_shape, d0_shape).T
        points = np.vstack((np.ravel(xp_grid), np.ravel(yp_grid))).T

        # ``npix_window`` pixels span ``npix_window - 1`` intervals, and the
        # resampled grid spans the same distance with ``sampling - 1``
        # intervals. Convert the fitted sigma from resampled-grid units to the
        # physical image coordinates using that interval ratio.
        resampled_pixel_size = np.abs(delta) * (npix_window - 1) / (sampling - 1)

        interp_image_to_fit = np.reshape(
            interpn(
                (d0, d1),
                slice_to_fit,
                points,
                method=interpolation_method,
            ),
            tuple(sampling),
        ).T
        interp_image_to_fit[interp_image_to_fit < cutoff] = np.nan

        # Pre-compute mask and masked PSF values once per slice
        psf_mask = ~np.isnan(interp_image_to_fit.ravel())
        psf_ravel_masked = interp_image_to_fit.ravel()[psf_mask]
        if not psf_mask.any():
            # The minimizer would return its first guess as the beam.
            has_data = image_to_fit[time, chan, pol].any()
            ellipse_params[time, chan, pol] = np.nan if has_data else 0.0
            return

        res = optimize.minimize(
            beam_chi2,
            beam_initial_guess,
            args=(psf_ravel_masked, x_grid, y_grid, psf_mask),
            bounds=bound,
        )
        if not res.success or not np.all(np.isfinite(res.x)):
            # Preserve the failed-fit convention without passing NaNs to eigh.
            ellipse_params[time, chan, pol] = np.nan
            return

        # Principal widths in the resampled frame cannot be scaled separately
        # by the l/m pixel increments: a rectangular fitting window generally
        # makes those increments unequal. Transform the full covariance back
        # to angular (l, m) coordinates before extracting axes and position angle.
        width_x, width_y, rotation = res.x
        cos_r, sin_r = np.cos(rotation), np.sin(rotation)
        rotate = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
        covariance = rotate.T @ np.diag([width_x**2, width_y**2]) @ rotate
        covariance = covariance[::-1, ::-1]  # undo the interpolation transpose
        covariance *= np.outer(resampled_pixel_size, resampled_pixel_size)
        variances, directions = np.linalg.eigh(covariance)
        major_direction = directions[:, -1]

        ellipse_params[time, chan, pol, :2] = (
            np.sqrt(np.maximum(variances[::-1], 0.0)) * SIG2FWHM
        )
        # Match restoration: the major axis is (sin(pa), -cos(pa)) in (l, m).
        ellipse_params[time, chan, pol, 2] = (
            np.arctan2(major_direction[0], -major_direction[1]) % np.pi
        )

    tasks = [
        (time, chan, pol)
        for time in range(n_time)
        for chan in range(n_chan)
        for pol in range(n_pol)
    ]

    resolved_threads = max(1, min(processing_function_threads, len(tasks)))

    if resolved_threads == 1 or len(tasks) <= 1:
        for t, c, p in tasks:
            _fit_slice(t, c, p)
    else:
        with ThreadPoolExecutor(max_workers=resolved_threads) as pool:
            # Consume the iterator to surface any exceptions raised by a worker.
            for _ in pool.map(lambda tcp: _fit_slice(*tcp), tasks):
                pass

    return ellipse_params
