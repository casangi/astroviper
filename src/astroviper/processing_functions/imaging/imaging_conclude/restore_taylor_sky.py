"""The restoration of a continuum image that is made with the beam of each antenna."""

import numpy as np

from astroviper.processing_functions.imaging.imaging_conclude.restore import (
    resolve_continuum_restoration_products,
    resolve_restoration_product,
    restore_image_arrays,
    write_continuum_restoration,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    principal_taylor_residual,
)
from astroviper.utils.param_docs import shares_param_docs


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

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image with one time, with residual, model, the fitted beam and the primary
        beam. Changed in place: ``SKY_RESTORED_FLAT_NOISE`` and ``SKY_RESTORED_FLAT_SKY``
        ``(time, taylor_term, polarization, l, m)`` as ``restoration_output`` asks for,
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
        ``SKY_RESTORED_FLAT_SKY`` is NaN where the primary beam is smaller.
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
    fft_backend : str, optional
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.

    Returns
    -------
    pandas.DataFrame
        ``T_restore`` and, with ``SKY_RESTORED_FLAT_SKY``,
        ``T_correct_sky_by_primary_beam``.

    Raises
    ------
    KeyError
        If the image or ``setup_products`` lack a product.
    """
    residual_name, model_name = resolve_continuum_restoration_products(
        img_xds, image_data_group_in_residual_name, image_data_group_in_model_name
    )
    beam_name, primary_beam_name = (
        resolve_restoration_product(img_xds, image_data_group_in_residual_name, role)
        for role in ("beam_fit_params_point_spread_function", "primary_beam")
    )
    if "taylor_normalization_xds" not in (setup_products or {}):
        raise KeyError(
            "setup_products must have the taylor_normalization_xds of the image, got "
            f"{list(setup_products or {})}."
        )
    image_dims = ("time", "taylor_term", "polarization", "l", "m")
    residual, model = (
        img_xds[name].transpose(*image_dims) for name in (residual_name, model_name)
    )
    # The restored images take all but the values from this view, and not the attributes of
    # the residual. drop_attrs would copy both images and take the attributes of the axes.
    residual.attrs = {}
    n_terms = residual.sizes["taylor_term"]
    one_plane = {"frequency": 0, "taylor_term": 0, "psf_taylor_order": 0}
    beam = img_xds[beam_name].isel(one_plane, missing_dims="ignore")
    beam = beam.isel(time=0, polarization=0).values
    primary_beam = img_xds[primary_beam_name].isel(time=0, frequency=0, polarization=0)
    primary_beam = primary_beam.transpose("l", "m").values

    products = {}
    timing = {"apparent": 0.0, "primary_beam_corrected": 0.0}
    for parameter in range(residual.sizes["polarization"]):
        plane = slice(parameter, parameter + 1)
        terms = principal_taylor_residual(
            residual.values[0, :, parameter],
            img_xds.l.values,
            img_xds.m.values,
            setup_products["taylor_normalization_xds"],
            processing_function_threads,
            from_moments=residual_name != "SKY_RESIDUAL_ORTHONORMAL",
        )
        restored, seconds = restore_image_arrays(
            terms[None, :, None],
            model.values[:, :, plane],
            np.broadcast_to(beam, (1, n_terms, 1, 3)),
            abs(float(img_xds.l.values[1] - img_xds.l.values[0])),
            processing_function_threads=processing_function_threads,
            primary_beam=np.broadcast_to(
                primary_beam, (1, n_terms, 1, *primary_beam.shape)
            ),
            primary_beam_limit=primary_beam_limit,
            output=restoration_output,
            restoring_beam=restoring_beam,
            fft_backend=fft_backend,
        )
        for name, image in restored.items():
            if name not in products:
                products[name] = np.empty(residual.shape, image.dtype)
            products[name][:, :, plane] = image
            timing[name] += seconds[name]
    return write_continuum_restoration(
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
        # The terms of a power law are not in the ratio of its spectral index: the weights
        # of the image channels change over the image.
        with_spectral_index=False,
    )
