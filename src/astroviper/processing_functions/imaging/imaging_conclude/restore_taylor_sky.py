"""The restoration of a continuum image that is made with the beam of each antenna."""

import time

import numpy as np
import xarray as xr

from astroviper.processing_functions.imaging.imaging_conclude.restore import (
    peaks_at_restoring_beam,
    resolve_continuum_restoration_products,
    resolve_restoration_product,
    restore_image_arrays,
    write_continuum_restoration,
)
from astroviper.processing_functions.imaging.imaging_conclude.spectral_index import (
    SPECTRAL_INDEX_RULE,
    make_spectral_index,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    normalization_at_restoring_beam,
    principal_taylor_residual,
)
from astroviper.utils.param_docs import shares_param_docs

_POWER_LAW = (
    "of the power law I_0 (nu / nu_0)**(alpha + beta ln(nu / nu_0)) of Stokes I, nu_0 the "
    "reference frequency, whose Taylor terms are nearest to the restored ones, with the "
    "weights of the image channels at the pixel"
)
_RESIDUAL_EMISSION = (
    "extended emission that is still in the residual has the resolution of each image channel, "
    "which makes its index too steep"
)
# Role: the least number of Taylor terms, the type and the description of the image, in the
# order of make_spectral_index.
_SPECTRAL_PRODUCTS = {
    "alpha": (
        2,
        "spectral_index",
        f"alpha {_POWER_LAW}. With two terms beta is 0. Not corrected: {_RESIDUAL_EMISSION}.",
    ),
    "alpha_error": (
        2,
        "spectral_index_error",
        "The standard deviation of ALPHA from the noise of the restored terms, as WEIGHT gives "
        "it: where WEIGHT is not 1/sigma^2 of the data, the error is wrong by the same factor as "
        f"their noise. Not in it: {_RESIDUAL_EMISSION}.",
    ),
    "beta": (3, "spectral_curvature", f"beta {_POWER_LAW}."),
}


@shares_param_docs
def restore_taylor_sky(
    img_xds,
    setup_products,
    *,
    image_data_group_in_residual_name="residual",
    image_data_group_in_model_name="model",
    image_data_group_out_restore_name="restored",
    processing_function_threads=1,
    primary_beam_limit=0.05,
    restoration_output="apparent",
    restoring_beam=None,
    fft_backend="scipy",
):
    """Restore the Taylor terms of the sky, one Stokes parameter after the other.

    The terms of the model are convolved with one clean beam, that of Taylor order zero, and
    get what the residual still holds of the same terms
    (:func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.principal_taylor_residual`).
    The primary beam is the same for all terms. Q and U refer to the axis ``m`` of the
    image, as in the model and in the residual.

    With two Taylor terms or more the restored Stokes I gives the spectral index, its error
    and, with three or more, the curvature
    (:mod:`~astroviper.processing_functions.imaging.imaging_conclude.spectral_index`), from
    the terms with flat sky if they are made.

    With a ``restoring_beam`` the terms of the residual and their noise are those after its
    convolution
    (:func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.normalization_at_restoring_beam`).
    The point spread functions of the centre of the image give them for the whole image, also
    if the model update has others for its regions.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image with one time, all its Taylor terms and any of its Stokes
        parameters, with residual, model, the fitted beam, the primary beam and
        ``N_TAYLOR_TERMS``, and for a ``restoring_beam`` the ``POINT_SPREAD_FUNCTION`` with
        all Taylor orders, of which only the middle is read. Changed in place:
        ``SKY_RESTORED_FLAT_NOISE`` and ``SKY_RESTORED_FLAT_SKY`` ``(time, taylor_term,
        polarization, l, m)`` as ``restoration_output`` asks for, ``ALPHA``, ``ALPHA_ERROR``
        and ``BETA`` ``(time, polarization, l, m)``, which are NaN for all but Stokes I,
        ``BEAM_FIT_PARAMS_SKY_RESTORED`` and their data group are added.
    setup_products : dict
        ``taylor_normalization_xds`` from
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`.
    image_data_group_in_residual_name, image_data_group_in_model_name, image_data_group_out_restore_name : str, optional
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
        ``SKY_RESTORED_FLAT_SKY`` is NaN where the primary beam is smaller. Term ``t`` is
        also NaN where ``N_TAYLOR_TERMS`` is at most ``t``.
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
    restoring_beam : array_like, [3], optional
        ``None`` (default): the clean beam is the fit to the PSF. ``[major, minor,
        pa]`` (FWHM and position angle in radians, as ``BEAM_FIT_PARAMS``;
        ``major >= minor > 0``, ``|pa| <= pi``): the model is convolved with this
        beam, and the residual with the Gaussian that takes the PSF beam to it,
        times the ratio of the beam areas.
        The convolution of the residual lowers a source in the high image channels,
        whose PSFs are small, more than in the low ones. The Taylor terms of the
        residual allow for it, so a point source has its spectral index there too.
        Extended emission does not: in the residual it has the resolution of each
        channel, also without a ``restoring_beam``, and its index is too steep. The
        beam should be small against the primary beam: at half power the index of a
        point source in the residual was wrong by 0.01 for a fifteenth of the
        primary beam, and by 0.1 for a fifth.
        A beam that does not contain the PSF beam, or a PSF without a fit, leaves
        the residual as it is, with a warning. With
        primary-beam correction a ``primary_beam_limit`` below 1e-3 is refused:
        the rounding errors of the residual, large where they are divided by a
        small primary beam, would spread over the image. The beam is recorded as
        ``BEAM_FIT_PARAMS_SKY_RESTORED``.
    fft_backend : str, optional
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.

    Returns
    -------
    pandas.DataFrame
        ``T_restore``, with ``SKY_RESTORED_FLAT_SKY``
        ``T_correct_sky_by_primary_beam``, and with two Taylor terms or more
        ``T_spectral_index``.

    Raises
    ------
    KeyError
        If the image or ``setup_products`` lack a product.
    """
    residual_name, model_name = resolve_continuum_restoration_products(
        img_xds, image_data_group_in_residual_name, image_data_group_in_model_name
    )
    beam_name, primary_beam_name, count_name = (
        resolve_restoration_product(img_xds, image_data_group_in_residual_name, role)
        for role in (
            "beam_fit_params_point_spread_function",
            "primary_beam",
            "n_taylor_terms",
        )
    )
    if "taylor_normalization_xds" not in (setup_products or {}):
        raise KeyError(
            "setup_products must have the taylor_normalization_xds of the image, got "
            f"{list(setup_products or {})}."
        )
    taylor_normalization_xds = setup_products["taylor_normalization_xds"]
    image_dims = ("time", "taylor_term", "polarization", "l", "m")
    residual, model = (
        img_xds[name].transpose(*image_dims) for name in (residual_name, model_name)
    )
    # The restored images take all but the values from this view, and not the attributes of
    # the residual. drop_attrs would copy both images and take the attributes of the axes.
    residual.attrs = {}
    l, m = img_xds.l.values, img_xds.m.values  # noqa: E741
    n_terms = residual.sizes["taylor_term"]
    one_plane = {"frequency": 0, "taylor_term": 0, "psf_taylor_order": 0}
    beam = img_xds[beam_name].isel(one_plane, missing_dims="ignore")
    beam = beam.isel(time=0, polarization=0).values
    primary_beam = img_xds[primary_beam_name].isel(time=0, frequency=0, polarization=0)
    primary_beam = primary_beam.transpose("l", "m").values
    n_good_terms = img_xds[count_name].isel(time=0, polarization=0)
    n_good_terms = n_good_terms.transpose("l", "m").values
    pixel_size = abs(float(l[1] - l[0]))
    timing = {"apparent": 0.0, "primary_beam_corrected": 0.0, "spectral_index": 0.0}
    if restoring_beam is not None:
        start = time.time()
        point_spread_function_name = resolve_restoration_product(
            img_xds, image_data_group_in_residual_name, "point_spread_function"
        )
        peaks = peaks_at_restoring_beam(
            img_xds[point_spread_function_name].isel(time=0, polarization=0),
            beam,
            restoring_beam,
            pixel_size,
            processing_function_threads,
            fft_backend,
        )
        if peaks is not None:
            taylor_normalization_xds = normalization_at_restoring_beam(
                taylor_normalization_xds, peaks
            )
        timing["apparent"] += time.time() - start

    products, index_images = {}, None
    for parameter, stokes in enumerate(img_xds.polarization.values.tolist()):
        plane = slice(parameter, parameter + 1)
        start = time.time()
        terms = principal_taylor_residual(
            residual.values[0, :, parameter],
            l,
            m,
            taylor_normalization_xds,
            processing_function_threads,
            from_moments=residual_name != "SKY_RESIDUAL_ORTHONORMAL",
        )
        timing["apparent"] += time.time() - start
        restored, seconds = restore_image_arrays(
            terms[None, :, None],
            model.values[:, :, plane],
            np.broadcast_to(beam, (1, n_terms, 1, 3)),
            pixel_size,
            processing_function_threads=processing_function_threads,
            primary_beam=np.broadcast_to(
                primary_beam, (1, n_terms, 1, *primary_beam.shape)
            ),
            primary_beam_limit=primary_beam_limit,
            output=restoration_output,
            restoring_beam=restoring_beam,
            fft_backend=fft_backend,
        )
        del terms
        flat_sky = restored.get("primary_beam_corrected")
        start = time.time()
        if stokes == "I" and n_terms > 1:
            has_flat_sky = flat_sky is not None
            index_images = make_spectral_index(
                (flat_sky if has_flat_sky else restored["apparent"])[0, :, 0],
                n_good_terms,
                l,
                m,
                taylor_normalization_xds,
                primary_beam if has_flat_sky else None,
                processing_function_threads,
            )
        timing["spectral_index"] += time.time() - start
        if flat_sky is not None:
            for term in range(n_terms):
                flat_sky[0, term, 0][n_good_terms <= term] = np.nan
        for name, image in restored.items():
            if name not in products:
                products[name] = np.empty(residual.shape, image.dtype)
            products[name][:, :, plane] = image
            timing[name] += seconds[name]
        del restored, flat_sky
    timing_df = write_continuum_restoration(
        img_xds,
        {
            "residual_da": residual,
            "residual_ordered": residual,
            "restoration_residual_da": residual,
            "beam_da": img_xds[beam_name],
        },
        products,
        timing,
        None,
        None,
        image_data_group_in_residual_name,
        image_data_group_out_restore_name,
        restoration_output,
        restoring_beam,
        _spectral_products(residual, index_images),
    )
    if n_terms > 1:
        timing_df["T_spectral_index"] = [timing["spectral_index"]]
    return timing_df


def _spectral_products(residual, images):
    """The images of the spectral index for all Stokes parameters of an image.

    Parameters
    ----------
    residual : xarray.DataArray, (time, taylor_term, polarization, l, m)
        For the coordinates and the dtype.
    images : tuple of numpy.ndarray, [n_l, n_m], or None
        From ``make_spectral_index``; ``None`` for an image without Stokes I.

    Returns
    -------
    dict of str to xarray.DataArray
        ``ALPHA`` and ``ALPHA_ERROR`` with two Taylor terms or more, and ``BETA`` with
        three or more. The other Stokes parameters have NaN.
    """
    plane = residual.isel(taylor_term=0, drop=True)
    stokes = residual.polarization.values.tolist()
    products = {}
    for index, (role, (least_terms, kind, description)) in enumerate(
        _SPECTRAL_PRODUCTS.items()
    ):
        if residual.sizes["taylor_term"] < least_terms:
            continue
        # Without Stokes I this is one value in the memory.
        values = np.broadcast_to(np.array(np.nan, plane.dtype), plane.shape)
        if images is not None:
            values = values.copy()
            values[0, stokes.index("I")] = images[index]
        products[role.upper()] = xr.DataArray(
            values,
            plane.coords,
            plane.dims,
            attrs={
                "type": kind,
                "units": "dimensionless",
                "description": description,
                "spectral_product_threshold": SPECTRAL_INDEX_RULE,
            },
        )
    return products
