"""The end of continuum imaging with the beam of each antenna.

The imaging cycles leave the residual image and a sky model that is a list of pixels. From them
come here the image of the model, the restored Taylor terms and the spectral index
(:mod:`~astroviper.processing_functions.imaging.imaging_conclude.restore_taylor_sky`). Up to here
Q and U refer to the axis ``m`` of the image, also in the convolution with the clean beam. The
last step turns those of all images to north.
"""

from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
def imaging_conclude_continuum_wide_field(
    img_xds,
    setup_products,
    sky_xds,
    restore=True,
    imager="continuum_mvc_wide_field",
    primary_beam_limit=0.05,
    restoration_output="apparent",
    restoring_beam=None,
    processing_function_threads=1,
    fft_backend="scipy",
    *,
    input_checked: bool = False,
):
    """Make the images of a continuum image with beam models after its last residual update.

    Call it once for an image: a second call would turn Q and U again and is refused. The
    images of Stokes I, of V, and of Q with U can be made one after the other, which needs less
    memory and gives the same values.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image with one time, all its Taylor terms and any of its Stokes
        parameters, Q and U together. Its data group ``"residual"`` has the residual of
        ``sky_xds``, as moments or as orthonormal terms, and the primary beam, the number of
        the terms and the beam fit of the setup, for a ``restoring_beam`` also its
        ``POINT_SPREAD_FUNCTION`` with all Taylor orders. Only the middle of this one is
        read, so it can be a variable of a store. Changed in place: ``SKY_RESIDUAL`` gets
        the moments, ``SKY_MODEL`` is added, and with ``restore`` the images of
        :func:`~astroviper.processing_functions.imaging.imaging_conclude.restore_taylor_sky.restore_taylor_sky`.
        Q and U of all of them refer to north. The attribute ``imager`` gets the name of
        the imager:
        :func:`~astroviper.processing_functions.imaging.imaging_conclude.restore.restore_continuum_image`
        does not restore such an image again.
    setup_products : dict
        For an imager with beam models: what stays the same in all imaging cycles.
        ``"antenna_responses"``, which only the residual update reads, has the beams of
        the antennas for the data of the call. It is in the second return value of the
        setup of the same data, or, for a part of their channels, from
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_antenna_responses`.
        ``"gcf_xds"``, also for the residual update, has the tables of a gridder with a beam. It is
        in the second return value of the setup of all data of the image channel. A part of these
        data needs the same tables, and its Measurement Sets need
        :func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_tangent_plane_geometry`.
        In a mosaic they need, before it,
        :func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_mosaic_data_group`
        for the integrations that ``LARGEST_POINTING_DISTANCE`` of the tables tells
        (:func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`).
        ``"taylor_normalization_xds"`` is for the whole band. It is from
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`,
        which makes it of the sums of all setups.
        ``"regions_xds"`` and ``"read_region"``, which only the model update reads, are for an
        image with regions (``psf_region_size``): the regions, from
        :func:`~astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions.make_regions`,
        and a function ``read_region(region)`` that returns what
        :func:`~astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions.make_taylor_region_functions`
        makes for a region. The model update asks for one region after the other, for some of
        them more than once. Without these two entries the whole image has the point spread
        functions of its centre.
    sky_xds : xarray.Dataset or None
        For an imager with beam models: the sky model, as its model update returns it.
        It is a list of the pixels with a component: ``SKY`` ``(pixel, taylor_term,
        polarization)`` has the Taylor terms of the sky without the primary beam, in
        Jy, with Q and U relative to the axis ``m`` of the image, and ``L_INDEX`` and
        ``M_INDEX`` ``(pixel)`` have the numbers of the pixel. ``None``: there is no
        model yet. The other imagers have their model in an image.
    restore : bool, optional
        ``True`` (default): the restored Taylor terms, and with two terms or more the
        images of the spectral index. ``False``: only the images of the model and of
        the residual.
    imager : str, optional
        Registry name of an imager with beam models (a key of
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`)
        whose methods run the stage: ``"continuum_mvc_wide_field"`` (default), or
        ``"continuum_mvc_mosaic"`` for several pointings in one image, which needs a
        gridder that applies a beam and natural weights.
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
    fft_backend : str, optional
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    Returns
    -------
    pandas.DataFrame
        One row: with ``restore`` the columns of ``restore_taylor_sky``, then
        ``T_install_model``, for the images of the model and of the moments of the
        residual, and ``T_polarization_to_north``.

    Raises
    ------
    KeyError, TypeError, ValueError
        For parameters that do not fit, for Q without U or U without Q, if ``img_xds`` has
        the image of a model already or if a product of it is missing, before anything is
        changed.
    """
    import time

    import pandas as pd

    from astroviper.processing_functions.imaging.imager_registry import IMAGERS
    from astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north import (
        turn_polarization_to_north,
    )
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        resolve_restoration_product,
    )
    from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
        turn_taylor_residual,
    )

    if not input_checked:
        _check(locals())
    imager = IMAGERS[imager]
    roles = ["sky", "primary_beam"]
    if restore:
        roles += ["n_taylor_terms", "beam_fit_params_point_spread_function"]
        if restoring_beam is not None:
            roles += ["point_spread_function"]
    names = {
        role: resolve_restoration_product(img_xds, "residual", role) for role in roles
    }
    taylor_normalization_xds = setup_products["taylor_normalization_xds"]
    if "point_spread_function" in names:
        n_orders = img_xds[names["point_spread_function"]].sizes["psf_taylor_order"]
        n_needed = taylor_normalization_xds.sizes["psf_taylor_order"]
        if n_orders < n_needed:
            raise ValueError(
                f"A restoring_beam needs all {n_needed} Taylor orders of the point spread "
                f"function of the image, got {n_orders}."
            )
    data_groups = img_xds.attrs["data_groups"]
    if data_groups.get("model", {}).get("sky") in img_xds:
        raise ValueError(
            "img_xds has the image of a model already, as after an earlier call: a second one "
            "would turn Q and U to north again."
        )
    stokes = img_xds.polarization.values.tolist()
    # The data of two parallel hands have no U: then Q alone is the best that there is.
    of_the_data = taylor_normalization_xds.polarization.values.tolist()
    if {"Q", "U"} <= set(of_the_data) and ("Q" in stokes) != ("U" in stokes):
        raise ValueError(
            "The turn of Q and U to north needs both of them in one image, got the Stokes "
            f"parameters {stokes}."
        )

    # New dictionaries, as xarray gives a part of an image the same ones as the whole.
    img_xds.attrs = {
        **img_xds.attrs,
        "imager": imager.name,
        "data_groups": {**data_groups},
    }
    timing_dfs = []
    start = time.time()
    imager.install_model(img_xds, sky_xds)
    T_install_model = time.time() - start
    if restore:
        timing_dfs.append(
            imager.imaging_conclude(
                img_xds,
                processing_function_threads=processing_function_threads,
                primary_beam_limit=primary_beam_limit,
                restoration_output=restoration_output,
                restoring_beam=restoring_beam,
                input_checked=True,
                fft_backend=fft_backend,
                setup_products=setup_products,
            )
        )
    start = time.time()
    if names["sky"] == "SKY_RESIDUAL_ORTHONORMAL":
        # After the restoration, which is less exact from the rounded moments.
        turn_taylor_residual(
            img_xds,
            taylor_normalization_xds,
            False,
            processing_function_threads=processing_function_threads,
        )
    T_install_model += time.time() - start
    start = time.time()
    turn_polarization_to_north(
        img_xds, processing_function_threads=processing_function_threads
    )
    T_polarization_to_north = time.time() - start
    timing_dfs.append(
        pd.DataFrame(
            {
                "T_install_model": [T_install_model],
                "T_polarization_to_north": [T_polarization_to_north],
            }
        )
    )
    return pd.concat(timing_dfs, axis=1)


def _check(config):
    """The checks of the arguments, a mapping."""
    from astroviper.processing_functions.imaging.config_check import (
        check_driver_workflow,
    )
    from astroviper.processing_functions.imaging.config_check.common import (
        configured_imager,
        continuum_imaging_mode,
    )

    mode = continuum_imaging_mode(config["imager"])
    imager = configured_imager({"imager": config["imager"]}, mode=mode)
    if not imager.uses_beam_models:
        raise ValueError(
            f"The imager {imager.name!r} has no beam models: its conclusion is "
            "restore_continuum_image."
        )
    img_xds = config["img_xds"]
    names = (
        "restore",
        "restoration_output",
        "restoring_beam",
        "primary_beam_limit",
        "fft_backend",
    )
    check_driver_workflow(
        {
            **{name: config[name] for name in names},
            "image_params": {
                "image_size": [img_xds.sizes["l"], img_xds.sizes["m"]],
                "cell_size": [
                    axis[1] - axis[0] for axis in (img_xds.l.values, img_xds.m.values)
                ],
            },
        },
        mode=mode,
    )
