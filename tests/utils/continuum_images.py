"""Small generated images for continuum software tests; no external data."""

import numpy as np
import xarray as xr

from astroviper.processing_functions.imaging.residual_update.mvc_taylor_normal_equations import (
    finalize_mvc_taylor_normal_equations,
    make_mvc_taylor_normal_equation_contributions,
)


def make_continuum_image(
    psf_axis="psf_taylor_order",
    beam_axis=None,
    image_shape=(8, 8),
    continuum_mode="mfs",
):
    """Create a small deterministic continuum image for unit tests.

    Parameters
    ----------
    psf_axis : str or None, optional
        Optional Taylor-like dimension added to the point-spread function.
    beam_axis : str or None, optional
        Optional Taylor-like dimension added to the fitted beam parameters.
    image_shape : tuple of int, optional
        Spatial ``(l, m)`` image shape.
    continuum_mode : {"mfs", "mvc"}, optional
        Continuum convention recorded in the synthetic image metadata.

    Returns
    -------
    xarray.Dataset
        Synthetic two-term model/residual image with PSF, beam, and primary
        beam products.
    """
    nl, nm = image_shape
    coords = dict(
        time=[0.0],
        taylor_term=[0, 1],
        polarization=["I"],
        l=np.arange(nl) * -1e-5,
        m=np.arange(nm) * 1e-5,
    )
    dims = ("time", "taylor_term", "polarization", "l", "m")
    model = np.zeros((1, 2, 1, nl, nm))
    model[0, 0, 0, nl // 2, nm // 2] = 2.0
    model[0, 1, 0, nl // 2, nm // 2] = 17.0
    image = xr.Dataset(
        {"SKY_MODEL": (dims, model), "SKY_RESIDUAL": (dims, np.full_like(model, 0.25))},
        coords=coords,
    )
    plane = xr.DataArray(
        np.ones((1, 1, nl, nm)),
        dims=("time", "polarization", "l", "m"),
        coords={k: image.coords[k] for k in ("time", "polarization", "l", "m")},
    )
    psf = plane
    beam = xr.DataArray(
        np.array([3e-5, 2e-5, 0.3]).reshape(1, 1, 3),
        dims=("time", "polarization", "beam_params"),
        coords={
            "time": [0.0],
            "polarization": ["I"],
            "beam_params": ["major", "minor", "pa"],
        },
    )
    for axis, kind in ((psf_axis, "psf"), (beam_axis, "beam")):
        if axis is not None:
            values = image[axis].values if axis in image.coords else [100.0]
            if kind == "psf":
                psf = psf.expand_dims({axis: values}, axis=1)
            else:
                beam = beam.expand_dims({axis: values}, axis=1)
    image["POINT_SPREAD_FUNCTION"] = psf
    image["BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"] = beam
    image["PRIMARY_BEAM"] = plane * 0.5
    primary_beam_taylor = xr.zeros_like(image.SKY_MODEL)
    primary_beam_taylor.loc[{"taylor_term": 0}] = image.PRIMARY_BEAM.isel(
        polarization=0
    )
    image["PRIMARY_BEAM_TAYLOR"] = primary_beam_taylor
    image["SKY_RESIDUAL"].attrs["continuum_mode"] = continuum_mode
    residual = {
        "sky": "SKY_RESIDUAL",
        "primary_beam": "PRIMARY_BEAM",
        "primary_beam_taylor": "PRIMARY_BEAM_TAYLOR",
        "point_spread_function": "POINT_SPREAD_FUNCTION",
        "beam_fit_params_point_spread_function": (
            "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
        ),
    }
    image = image.assign_coords(frequency=[100.0])
    image.attrs = {
        "reference_frequency": 100.0,
        "continuum_imaging": {"continuum_mode": continuum_mode},
        "data_groups": {"residual": residual, "model": {"sky": "SKY_MODEL"}},
    }
    return image


def make_runaway_taylor_image(dtype=np.float64):
    """Two-term Taylor residual on which every CLEAN component makes it grow.

    The PSF and checkerboard of the MT-MFS divergence tests
    (``_negative_transfer_problem`` in ``test_mtmfs_clean.py``): a component
    adds 0.9 of itself to its four neighbours, which have the opposite sign.
    The amplitudes are spread by up to 20 percent so that no rounding decides
    a tie. Taylor term one of the residual is zero; PSF orders one and two
    are 0 and 0.25 times order zero (a band symmetric about the reference
    frequency). One time and one polarization, no mask or primary beam.

    Parameters
    ----------
    dtype : numpy.dtype, optional
        Numeric dtype of the generated image products.

    Returns
    -------
    xarray.Dataset
        Synthetic two-term residual and three-order PSF that exercise the
        MT-MFS divergence guard.
    """
    n = 32
    psf = np.zeros((n, n))
    psf[16, 16] = 1.0
    psf[[15, 17, 16, 16], [16, 16, 15, 17]] = 0.9
    yy, xx = np.indices((n, n))
    box = (abs(yy - 16) < 6) & (abs(xx - 16) < 6)
    amplitude = 1.0 + 0.2 * np.random.default_rng(7).uniform(-1.0, 1.0, (n, n))
    residual = np.where((yy + xx) % 2 == 0, 1.0, -1.0) * box * amplitude
    return xr.Dataset(
        {
            "SKY_RESIDUAL": (
                ("time", "taylor_term", "polarization", "l", "m"),
                np.stack([residual, np.zeros((n, n))])[None, :, None].astype(dtype),
            ),
            "POINT_SPREAD_FUNCTION": (
                ("time", "psf_taylor_order", "polarization", "l", "m"),
                np.stack([psf, 0.0 * psf, 0.25 * psf])[None, :, None].astype(dtype),
            ),
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": (
                ("time", "polarization"),
                np.zeros((1, 1), dtype=dtype),
            ),
        },
        coords={
            "time": [0.0],
            "taylor_term": [0, 1],
            "psf_taylor_order": [0, 1, 2],
            "polarization": ["I"],
            "l": np.arange(n),
            "m": np.arange(n),
        },
        attrs={
            "reference_frequency": 100.0,
            "data_groups": {
                "residual": {
                    "sky": "SKY_RESIDUAL",
                    "point_spread_function": "POINT_SPREAD_FUNCTION",
                }
            },
        },
    )


def make_single_term_continuum_image(dtype=np.float64, shape=(25, 21)):
    """One-Taylor-term continuum image of resolved and unresolved emission.

    Two times and two polarizations. The sky is a 1 Jy point source at pixel
    (8, 7) and a Gaussian of peak 0.1 Jy and width 2 pixels at (15, 12); every
    ``(time, polarization)`` plane scales it by ``1 + 0.25 t + 0.125 p``. The
    PSF is a unit-peak Gaussian of width 1.5 pixels centred on pixel
    ``(n_l // 2, n_m // 2)``, and the residual is the linear convolution of
    the sky with it (no wrap-around). The primary beam is one everywhere,
    laid out as the continuum primary beam is,
    ``(time, frequency, polarization, l, m)`` with one frequency.

    Returns
    -------
    image : xarray.Dataset
        Residual, PSF, primary beam and PSF sidelobe level, with the
        ``residual`` data group.
    sky : numpy.ndarray
        The unscaled ``(l, m)`` sky.
    scale : numpy.ndarray
        The ``(time, polarization)`` scale factors.
    """
    nl, nm = shape
    ntime, npol = 2, 2
    yy, xx = np.indices(shape)
    psf = np.exp(-((yy - nl // 2) ** 2 + (xx - nm // 2) ** 2) / (2 * 1.5**2))
    sky = np.zeros(shape)
    sky[8, 7] = 1.0
    sky += 0.1 * np.exp(-((yy - 15) ** 2 + (xx - 12) ** 2) / (2 * 2.0**2))
    padded = (2 * nl, 2 * nm)
    full = np.fft.irfft2(np.fft.rfft2(sky, padded) * np.fft.rfft2(psf, padded), padded)
    dirty = full[nl // 2 : nl // 2 + nl, nm // 2 : nm // 2 + nm]
    scale = 1.0 + 0.25 * np.arange(ntime)[:, None] + 0.125 * np.arange(npol)[None, :]
    residual = scale[:, None, :, None, None] * dirty[None, None, None]
    image = xr.Dataset(
        {
            "SKY_RESIDUAL": (
                ("time", "taylor_term", "polarization", "l", "m"),
                residual.astype(dtype),
            ),
            "POINT_SPREAD_FUNCTION": (
                ("time", "psf_taylor_order", "polarization", "l", "m"),
                np.tile(psf, (ntime, 1, npol, 1, 1)).astype(dtype),
            ),
            "PRIMARY_BEAM": (
                ("time", "frequency", "polarization", "l", "m"),
                np.ones((ntime, 1, npol, nl, nm), dtype=dtype),
            ),
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": (
                ("time", "polarization"),
                np.zeros((ntime, npol), dtype=dtype),
            ),
        },
        coords={
            "time": np.arange(ntime, dtype=float),
            "taylor_term": [0],
            "psf_taylor_order": [0],
            "frequency": [100.0],
            "polarization": ["I", "Q"],
            "l": np.arange(nl),
            "m": np.arange(nm),
        },
        attrs={
            "reference_frequency": 100.0,
            "data_groups": {
                "residual": {
                    "sky": "SKY_RESIDUAL",
                    "point_spread_function": "POINT_SPREAD_FUNCTION",
                    "primary_beam": "PRIMARY_BEAM",
                }
            },
        },
    )
    return image, sky, scale


def make_single_term_runaway_image():
    """Taylor term zero of :func:`make_runaway_taylor_image`, float64, with a
    primary beam of ones laid out as the continuum primary beam is."""
    image = make_runaway_taylor_image().isel(
        taylor_term=slice(0, 1), psf_taylor_order=slice(0, 1)
    )
    image = image.assign_coords(frequency=[100.0])
    image["PRIMARY_BEAM"] = (
        ("time", "frequency", "polarization", "l", "m"),
        np.ones((1, 1, 1, 32, 32)),
    )
    image.attrs["data_groups"]["residual"]["primary_beam"] = "PRIMARY_BEAM"
    return image


def _linear_convolution(image, psf):
    """``image (*) psf`` with the PSF centred on ``(n // 2, n // 2)`` of its own
    image and zero beyond it (no wrap-around)."""
    nl, nm = image.shape
    padded = (2 * nl, 2 * nm)
    full = np.fft.irfft2(
        np.fft.rfft2(image, padded) * np.fft.rfft2(psf, padded), padded
    )
    return full[nl // 2 : nl // 2 + nl, nm // 2 : nm // 2 + nm]


def make_single_term_faint_source_image(white_noise_outside_mask=False):
    """One-Taylor-term continuum image of a faint broad source, with a clean mask.

    The scene of the faint source in the Asp kernel tests
    (``tests/unit/processing_functions/imaging/model_update/deconvolvers/test_aspclean.py``): on 128 x 128
    pixels, a PSF of 80 % filled uv coverage (unit peak at pixel (64, 64)), a
    Gaussian of width 12 pixels at the centre scaled so that its dirty peak is
    2, and noise convolved with the PSF with a standard deviation of 1. The
    explicit clean mask (``CLEAN_MASK`` in the ``residual`` data group, as the
    continuum node task installs a user clean mask) holds the pixels within 40
    pixels of the centre; the pixels outside it hold noise only. With
    ``white_noise_outside_mask`` the residual outside the mask is replaced by
    white noise with the same standard deviation, and the pixels in the mask
    are unchanged. One time and one polarization, a primary beam of ones.

    Returns
    -------
    image : xarray.Dataset
        Residual, PSF, clean mask, primary beam and PSF sidelobe level, with
        the ``residual`` data group.
    sky : numpy.ndarray
        The ``(l, m)`` sky.
    mask : numpy.ndarray
        The ``(l, m)`` clean mask (bool).
    """
    n = 128
    rng = np.random.default_rng(2)
    ku, kv = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    sampling = ((np.hypot(ku, kv) < 0.15) & (rng.random((n, n)) < 0.8)).astype(float)
    sampling += sampling[::-1, ::-1]  # Hermitian uv coverage
    psf = np.fft.fftshift(np.real(np.fft.ifft2(sampling)))
    psf /= psf.max()
    yy, xx = np.indices((n, n))
    radius = np.hypot(xx - n // 2, yy - n // 2)
    noise = _linear_convolution(rng.standard_normal((n, n)), psf)
    noise /= noise.std()
    sky = np.exp(-0.5 * (radius / 12.0) ** 2)
    sky *= 2.0 / _linear_convolution(sky, psf).max()
    residual = _linear_convolution(sky, psf) + noise
    mask = radius < 40
    if white_noise_outside_mask:
        outside = ~mask
        residual[outside] = (
            np.random.default_rng(7).standard_normal(outside.sum())
            * residual[outside].std()
        )
    plane = (1, 1, 1, n, n)
    dims = ("time", "taylor_term", "polarization", "l", "m")
    image = xr.Dataset(
        {
            "SKY_RESIDUAL": (dims, residual.reshape(plane)),
            "POINT_SPREAD_FUNCTION": (
                ("time", "psf_taylor_order", "polarization", "l", "m"),
                psf.reshape(plane),
            ),
            "CLEAN_MASK": (dims, mask.reshape(plane)),
            "PRIMARY_BEAM": (
                ("time", "frequency", "polarization", "l", "m"),
                np.ones(plane),
            ),
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": (
                ("time", "polarization"),
                np.zeros((1, 1)),
            ),
        },
        coords={
            "time": [0.0],
            "taylor_term": [0],
            "psf_taylor_order": [0],
            "frequency": [100.0],
            "polarization": ["I"],
            "l": np.arange(n),
            "m": np.arange(n),
        },
        attrs={
            "reference_frequency": 100.0,
            "data_groups": {
                "residual": {
                    "sky": "SKY_RESIDUAL",
                    "point_spread_function": "POINT_SPREAD_FUNCTION",
                    "primary_beam": "PRIMARY_BEAM",
                    "mask": "CLEAN_MASK",
                }
            },
        },
    )
    return image, sky, mask


def restore_continuum_for_numerics(image, **kwargs):
    """View public output on the fixture axes for numerical comparisons.

    These algebra tests request both images explicitly. Public coordinate names,
    defaults, metadata, and output selection are tested without this view in
    test_public_image_conventions and config_check/test_continuum_restoration_output.
    """
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        restore_continuum_image,
    )

    kwargs.setdefault("restoration_output", "both")
    # Preserve the internal coefficients for comparisons with the restored sky.
    out = image.copy(deep=True)
    timing = restore_continuum_image(out, **kwargs)
    return out.rename(
        {
            axis: private
            for axis, private in (
                ("frequency_polynomial", "taylor_term"),
                ("frequency_polynomial_moment", "psf_taylor_order"),
            )
            if axis in out.dims
        }
    ), timing


def expected_spectral_mask(restored_zero, residual_zero, beam_zero):
    """Calculate the five-RMS detection mask independently on each spatial plane."""
    noise = (residual_zero * beam_zero).transpose(..., "l", "m").values
    rms = np.sqrt(np.nanmean(np.square(noise, dtype=np.float64), axis=(-2, -1)))
    signal = (restored_zero * beam_zero).transpose(..., "l", "m")
    return abs(signal) > 5 * rms[..., None, None]


def analyze_restored_for_numerics(image):
    """Explicitly request diagnostics, returning fixture-axis views for algebra."""
    from astroviper.processing_functions.image_analysis import spectral_products
    from astroviper.processing_functions.imaging.imaging_conclude.finalize_image import (
        public_continuum_layout,
    )

    public = public_continuum_layout(image)
    products = (
        ("ALPHA", "ALPHA_ERROR", "BETA")
        if public.sizes["frequency_polynomial"] >= 3
        else ("ALPHA", "ALPHA_ERROR")
    )
    analyzed = spectral_products(public, products=products)
    for name in products:
        image[name] = analyzed[name].isel(frequency=0, drop=True)
    return image


def apparent_model_and_residual_for_numerics(image):
    """View public solutions in the apparent basis used by visibility oracles.

    Restored products remain in their declared conventions. The caller's image
    is unchanged. This is for cube and single-term numerical-floor comparisons;
    multi-term spectral checks use the public polynomial algebra directly.
    """
    if image.attrs.get("public_image_convention") != "flat_sky":
        return image
    out = image.copy(deep=False)
    beam = image.PRIMARY_BEAM
    if "frequency_polynomial" in beam.dims and beam.sizes["frequency_polynomial"] != 1:
        raise ValueError("This numerical-oracle view requires one continuum term")
    for name in ("SKY_MODEL", "SKY_RESIDUAL"):
        if name in image:
            out[name] = image[name] * beam
    return out


def convert_mvc_cubes_to_taylor_normal_equations(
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
):
    """The MVC Taylor normal equations of complete channel cubes.

    The contributions of the map tasks and their finalization in one call. The
    continuum application runs the two apart, so that no channel cube enters
    its reduce graph.

    Parameters
    ----------
    residual_cube : xarray.DataArray
        Frequency-resolved residual image cube.
    psf_cube : xarray.DataArray
        Frequency-resolved PSF image cube.
    primary_beam_cube : xarray.DataArray
        Frequency-resolved primary-beam cube.
    residual_normalization : xarray.DataArray
        Per-channel residual normalization weights.
    psf_normalization : xarray.DataArray
        Per-channel PSF normalization weights.
    n_taylor_terms : int
        Number of sky-model Taylor coefficients.
    reference_frequency : float
        Taylor-expansion reference frequency in Hz.
    primary_beam_limit : float, optional
        Minimum common primary-beam response used by the Taylor solution.
    mvc_model_update_approximation : {"channel_psf", "local_beam_moments"}, optional
        MVC approximation used to construct the Taylor residuals and PSFs.

    Returns
    -------
    residual_taylor : xarray.DataArray
        Normalized MVC Taylor residual planes.
    psf_taylor : xarray.DataArray or None
        Normalized Taylor PSF/Hessian planes.
    effective_primary_beam : xarray.DataArray
        Imaging-weighted common primary beam.
    """
    if residual_cube.sizes.get("frequency", 0) < int(n_taylor_terms):
        raise ValueError(
            f"MVC requires at least n_taylor_terms={int(n_taylor_terms)} channels; received "
            f"{residual_cube.sizes.get('frequency', 0)}."
        )
    contributions = make_mvc_taylor_normal_equation_contributions(
        residual_cube,
        psf_cube,
        primary_beam_cube,
        residual_normalization,
        psf_normalization,
        n_taylor_terms=n_taylor_terms,
        reference_frequency=reference_frequency,
        primary_beam_limit=primary_beam_limit,
        mvc_model_update_approximation=mvc_model_update_approximation,
    )
    return finalize_mvc_taylor_normal_equations(contributions)
