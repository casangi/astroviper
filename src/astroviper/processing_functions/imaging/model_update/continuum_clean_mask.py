"""The clean mask of a continuum model update."""

from astroviper.processing_functions.imaging.utils.taylor_planes import (
    continuum_frequency_coord,
    continuum_plane_to_frequency,
)
from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
def continuum_clean_support(
    img_xds, image_data_group_in_name, residual_plane, control_params
):
    """The pixels of Taylor term zero that may be cleaned, or ``None``.

    One support for the stop test (:func:`build_continuum_residual_imaging_dict`)
    and every model update, so that a plane is never kept going
    for a peak its model update may not clean. It is the clean mask of the
    data group (values above 0.5) or, without one, the pixels where the
    primary beam is at least ``primary_beam_limit`` times its peak and not 0.
    When both are present, their intersection is used so an explicit mask
    cannot re-enable pixels below the primary-beam cutoff.
    ``primary_beam_limit`` defaults to 0, every pixel where the primary beam
    is above 0, as for cube imaging,
    which makes the same mask with the same default
    (:func:`~astroviper.processing_functions.image_analysis.make_mask.make_mask`):
    the residual holds the sky seen through the primary beam wherever that
    is above 0, and a source there that is not cleaned leaves its sidelobes
    across the image.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image dataset holding the residual data group.
    image_data_group_in_name : str
        Residual data group whose ``mask`` or ``primary_beam`` role gives the
        support.
    residual_plane : xarray.DataArray
        Taylor term zero of the residual, dimensions
        ``(time, polarization, l, m)``; the support is broadcast to it.
    control_params : dict
        Cycle control or model update parameters; ``primary_beam_limit``
        (default 0) is read from it.

    Returns
    -------
    numpy.ndarray or None
        Boolean support, shape ``(time, polarization, l, m)``; ``None`` when
        the data group has neither a mask nor a primary beam.
    """
    import numpy as np

    group = img_xds.attrs["data_groups"][image_data_group_in_name]

    def plane_zero(array):
        selection = {
            dim: 0
            for dim in ("taylor_term", "psf_taylor_order", "frequency")
            if dim in array.dims
        }
        return array.isel(selection, drop=True)

    mask_name = group.get("mask")
    primary_beam_name = group.get("primary_beam")
    support = None
    if mask_name is not None:
        support = plane_zero(img_xds[mask_name]).broadcast_like(residual_plane) > 0.5
    if primary_beam_name is not None:
        primary_beam = plane_zero(img_xds[primary_beam_name])
        primary_beam_limit = float(control_params.get("primary_beam_limit", 0.0))
        primary_beam_support = (
            (primary_beam >= primary_beam_limit * primary_beam.max(skipna=True))
            & (primary_beam != 0)
        ).broadcast_like(residual_plane)
        support = (
            primary_beam_support if support is None else support & primary_beam_support
        )
    if support is None:
        return None
    return np.ascontiguousarray(
        support.transpose("time", "polarization", "l", "m").values,
        dtype=bool,
    )


@shares_param_docs
def make_auto_mask_continuum(
    img_xds,
    auto_mask_params,
    auto_mask_state=None,
    primary_beam_limit=0.0,
    threshold_reached=None,
    processing_function_threads=1,
    image_data_group_in_name="residual",
    image_data_group_out_name="residual",
    fft_backend="scipy",
    *,
    input_checked: bool = False,
):
    """Update the automatic clean mask from Taylor term zero of the residual.

    Presents Taylor term zero to
    :func:`~astroviper.processing_functions.image_analysis.make_auto_mask.make_auto_mask`
    as a cube of one channel, with the clean beam and the largest sidelobe of
    the Taylor term zero PSF, and installs the mask on every Taylor term.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image with the residual and its static products. ``MASK`` is
        installed on it as the ``mask`` of the data group.
    auto_mask_params : dict
        The automatic mask parameters.
    auto_mask_state : dict, optional
        What this function returned after the preceding residual update;
        ``None`` for the first.
    primary_beam_limit : float, optional
        Fraction of the peak primary beam below which no pixel is masked.
    threshold_reached : numpy.ndarray, optional
        ``(time, 1, polarization)`` bool, the planes whose preceding
        ``threshold_per_cycle`` was the absolute ``threshold``.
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
    image_data_group_in_name : str, optional
        Data group of the residual. Default ``"residual"``.
    image_data_group_out_name : str, optional
        Data group that gets the mask. Default ``"residual"``.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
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
    dict
        ``"mask"``, ``(time, 1, polarization, l, m)`` bool, and
        ``"planes_stopped"``, ``(time, 1, polarization)`` bool.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check._common import (
            check_fft_backend,
        )
        from astroviper.processing_functions.imaging.config_check._predicates import (
            check_auto_mask_params,
            check_primary_beam_limit,
        )

        check_auto_mask_params(auto_mask_params)
        check_primary_beam_limit(primary_beam_limit)
        check_fft_backend(fft_backend)

    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.image_analysis.make_auto_mask import (
        make_auto_mask,
    )
    from astroviper.utils.data_group_tools import (
        create_data_groups_in_and_out,
        modify_data_groups_xds,
    )

    group, image_data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified={"mask": "MASK"},
        overwrite=True,
    )
    frequency = continuum_frequency_coord(img_xds)
    beam_role = "beam_fit_params_point_spread_function"
    sidelobe_role = "max_sidelobe_point_spread_function"
    cube_group = {
        "sky": "SKY_RESIDUAL",
        beam_role: group[beam_role],
        sidelobe_role: group[sidelobe_role],
    }
    cube_xds = xr.Dataset(
        {
            "SKY_RESIDUAL": continuum_plane_to_frequency(
                img_xds, img_xds[group["sky"]], "taylor_term"
            ),
            group[beam_role]: img_xds[group[beam_role]].expand_dims(
                frequency=frequency, axis=1
            ),
            group[sidelobe_role]: img_xds[group[sidelobe_role]].expand_dims(
                frequency=frequency, axis=1
            ),
        }
    )
    primary_beam_name = group.get("primary_beam")
    if primary_beam_name is not None:
        cube_xds[primary_beam_name] = continuum_plane_to_frequency(
            img_xds, img_xds[primary_beam_name], "frequency"
        )
        cube_group["primary_beam"] = primary_beam_name
    planes_stopped = None
    if auto_mask_state is not None:
        cube_xds["MASK"] = cube_xds["SKY_RESIDUAL"].copy(data=auto_mask_state["mask"])
        cube_group["mask"] = "MASK"
        planes_stopped = auto_mask_state["planes_stopped"]
    cube_xds.attrs["data_groups"] = {image_data_group_in_name: cube_group}

    planes_stopped = make_auto_mask(
        cube_xds,
        auto_mask_params,
        primary_beam_limit=primary_beam_limit,
        planes_stopped=planes_stopped,
        threshold_reached=threshold_reached,
        processing_function_threads=processing_function_threads,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_in_name,
        fft_backend=fft_backend,
        input_checked=True,
    )
    mask = cube_xds["MASK"].values
    sky = img_xds[group["sky"]]
    img_xds[image_data_group_out["mask"]] = (
        sky.dims,
        np.broadcast_to(mask, sky.shape).copy(),
        {"description": "Automatic deconvolution mask.", "type": "mask"},
    )
    modify_data_groups_xds(
        img_xds,
        image_data_group_out_name,
        image_data_group_out,
        description="Automatic deconvolution mask updated.",
    )
    return {"mask": mask, "planes_stopped": planes_stopped}
