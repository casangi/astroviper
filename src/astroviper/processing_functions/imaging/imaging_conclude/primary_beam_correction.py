"""Primary beam correction of the restored sky image."""

from astroviper.utils.param_docs import shares_param_docs


def correct_sky_by_primary_beam(
    img_xds,
    primary_beam_limit=0.2,
    image_data_group_in_name="restored",
    image_data_group_out_name="restored",
    image_data_group_in_model_name="model",
    image_data_group_in_residual_name="residual",
    beam_fit_params_key="beam_fit_params_point_spread_function",
    beam_polarization_index=0,
    processing_function_threads=1,
    overwrite=True,
    fft_backend="scipy",
):
    """Primary beam corrected restored sky from the model and the residual.

    The apparent sky of an interferometric image is attenuated by the (power)
    primary beam ``P`` (``PRIMARY_BEAM`` holds ``|V| ** 2``, the CASA
    definition). With ``M`` the model, ``R`` the residual and ``B`` the clean
    beam, the corrected restored image is::

        SKY_RESTORED_PRIMARY_BEAM_CORRECTED = (M / P) * B + R / P

    The model is divided by the primary beam where it is a pixel value and
    then convolved with the clean beam, so for a model that represents the
    apparent sky ``I P`` the model part is the true sky convolved with the
    clean beam, ``I * B``, exactly. CASA's ``pbcor`` divides the restored
    image instead, ``(M * B + R) / P``, which differs from this wherever the
    primary beam changes across the clean beam. Pixels where the primary beam
    is below ``primary_beam_limit`` are blanked with NaN (as ``tclean`` and
    ``impbcor`` blank below ``pblimit``); there the correction amplifies noise
    without bound.

    The listed point sources of the model are added at their exact places
    (:func:`~astroviper.processing_functions.imaging.imaging_conclude.add_point_sources.add_point_sources`).

    :func:`~astroviper.processing_functions.imaging.imaging_conclude.restore.restore_image`
    makes the same corrected image in its own pass when asked to, which is
    what the imaging cycle uses; this function serves an image that has been
    restored already.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset with the restored data group (``primary_beam`` role),
        the model data group and the residual data group with the clean beam
        fit (``beam_fit_params_key`` role).  Changed in place: the corrected
        sky variable is added and registered on the output data group under
        the ``sky_primary_beam_corrected`` role.
    primary_beam_limit : float, optional
        Primary beam (power) cutoff below which the corrected image is blanked
        with NaN, as a fraction of the beam peak.  Default ``0.2`` (the CASA
        ``pblimit`` default).
    image_data_group_in_name : str, optional
        Data group supplying the primary beam (``primary_beam`` role).
        Default ``"restored"`` (the restored group inherits ``primary_beam``
        from the residual group).
    image_data_group_out_name : str, optional
        Data group the corrected sky is registered under.  Default
        ``"restored"``.
    image_data_group_in_model_name, image_data_group_in_residual_name : str, optional
        Data groups of the model and of the residual.  Defaults ``"model"``
        and ``"residual"``.
    beam_fit_params_key : str, optional
        Role key in the residual data group holding the ``[major, minor, pa]``
        clean beam fit.  Default ``"beam_fit_params_point_spread_function"``.
    beam_polarization_index : int, optional
        Polarization index of the beam fit used for the clean beam.  Default
        ``0``.
    processing_function_threads : int, optional
        Threads of the convolution's transforms.  Default ``1``.
    overwrite : bool, optional
        If ``True`` an existing corrected variable / group entry is
        overwritten.  Default ``True``.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library of the convolution.

    Returns
    -------
    return_df : pandas.DataFrame
        One-row timing frame with the ``T_correct_sky_by_primary_beam`` column.

    See Also
    --------
    astroviper.processing_functions.imaging.primary_beam.make_primary_beam.make_primary_beam_single_field
    astroviper.processing_functions.imaging.imaging_conclude.restore.restore_image
    astroviper.processing_functions.imaging.imaging_conclude.restore.primary_beam_corrected_plane
    """
    import time

    import numpy as np
    import pandas as pd
    import xarray as xr

    from astroviper.processing_functions.imaging.config_check.predicates import (
        require_square_pixels,
    )
    from astroviper.processing_functions.imaging.imaging_conclude.add_point_sources import (
        add_point_sources,
    )
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        clean_beam_grid,
        clean_beam_kernel_ft,
        primary_beam_corrected_plane,
    )
    from astroviper.utils.data_group_tools import (
        create_data_groups_in_and_out,
        modify_data_groups_xds,
    )
    from astroviper.utils.io.image_store import SKY_CONVENTIONS

    start = time.time()

    image_data_group_in, image_data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified={
            "sky_primary_beam_corrected": "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"
        },
        overwrite=overwrite,
    )

    if "primary_beam" not in image_data_group_in:
        raise ValueError(
            f"Data group {image_data_group_in_name!r} has no primary_beam entry; "
            "run make_primary_beam_single_field first."
        )
    data_groups = img_xds.attrs["data_groups"]
    for name in (image_data_group_in_model_name, image_data_group_in_residual_name):
        if name not in data_groups:
            raise ValueError(
                f"Data group {name!r} not found in img_xds data_groups: "
                f"{list(data_groups)}."
            )
    residual_group = data_groups[image_data_group_in_residual_name]
    if beam_fit_params_key not in residual_group:
        raise ValueError(
            f"Beam-fit parameters {beam_fit_params_key!r} not found in the residual "
            f"data group {image_data_group_in_residual_name!r}. Run "
            "point_spread_function_gaussian_fit first."
        )

    primary_beam = img_xds[image_data_group_in["primary_beam"]].values
    model = img_xds[data_groups[image_data_group_in_model_name]["sky"]].values
    residual_da = img_xds[residual_group["sky"]]
    residual = residual_da.values
    beam = img_xds[residual_group[beam_fit_params_key]].values
    nt, nf, npol, ny, nx = residual.shape
    delta = require_square_pixels(
        [img_xds[axis].values[1] - img_xds[axis].values[0] for axis in ("l", "m")]
    )
    workers = processing_function_threads

    corrected = np.empty_like(residual)
    for tt in range(nt):
        for ff in range(nf):
            plane_beam = beam[tt, ff, beam_polarization_index]
            kernel_ft = clean_beam_kernel_ft(
                plane_beam,
                *clean_beam_grid(plane_beam, (ny, nx), delta, model[tt, ff]),
                delta,
                residual.dtype,
                workers,
                fft_backend,
            )
            for pp in range(npol):
                pb_pol = pp if primary_beam.shape[2] == npol else 0
                corrected[tt, ff, pp] = primary_beam_corrected_plane(
                    primary_beam[tt, ff, pb_pol],
                    primary_beam_limit,
                    model[tt, ff, pp],
                    residual[tt, ff, pp],
                    kernel_ft=kernel_ft,
                    workers=workers,
                    fft_backend=fft_backend,
                )

    corrected_name = "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"
    img_xds[corrected_name] = xr.DataArray(corrected, dims=residual_da.dims)
    img_xds[corrected_name].attrs["type"] = "sky"
    if "sky_convention" in residual_da.attrs:
        img_xds[corrected_name].attrs["sky_convention"] = SKY_CONVENTIONS[
            "sky_restored_primary_beam_corrected"
        ]
    add_point_sources(
        img_xds,
        [corrected_name],
        beam[:, :, beam_polarization_index],
        image_data_group_in_residual_name,
        image_data_group_in_model_name,
    )

    modify_data_groups_xds(
        img_xds,
        data_group_out_name=image_data_group_out_name,
        data_group_out=image_data_group_out,
        description=(
            "Added primary-beam-corrected restored sky "
            f"(primary_beam_limit {primary_beam_limit})."
        ),
    )

    return pd.DataFrame({"T_correct_sky_by_primary_beam": [time.time() - start]})


@shares_param_docs
def correct_restored_image(
    restored,
    primary_beam,
    primary_beam_limit,
    model=None,
    beam_fit_params=None,
    cell_size=None,
    point_sources=(),
    *,
    fft_backend,
    processing_function_threads,
):
    """The primary beam corrected image from the restored one that a run kept.

    With ``P`` the (power) primary beam, ``M`` the model and ``B`` the restoring beam it is::

        (M / P) * B + (restored - M * B) / P

    The second term is the residual in the form in which the restoration has added it, also
    after a change to a given restoring beam. Where the primary beam changes across the
    restoring beam this is not the restored image divided by the primary beam: for a source
    at half of the beam of an antenna of 25 m at 3 GHz the two differ by up to 0.3 % of its
    peak with a restoring beam of 3 arcsec.

    The point sources that the sky model lists beside its pixels are taken out of the restored
    image before, and put into the corrected one afterwards.

    Parameters
    ----------
    restored : numpy.ndarray, [..., n_l, n_m]
        In Jy/beam.
    primary_beam : numpy.ndarray
        With a shape that can be broadcast to that of the restored image.
    primary_beam_limit : float
        The corrected image is NaN where the primary beam is below it.
    model : numpy.ndarray, optional
        In Jy/pixel, with a shape as the primary beam. ``None`` (default): it is not known,
        and the restored image is divided by the primary beam. Q and U of the model and of
        the restored image must refer to the axes with which the image was restored: those
        of a run with beam models are turned to north at each pixel afterwards
        (:func:`~astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north.turn_linear_polarization`
        turns them back).
    beam_fit_params : numpy.ndarray, [..., 3], optional
        ``[major, minor, position angle]`` of the restoring beams in radians, needed with a
        model. NaN for a plane without a beam, whose restored image is the residual alone.
    cell_size : float, optional
        Of a pixel in radians, needed with a model.
    point_sources : iterable, optional
        The listed point sources, each as
        :func:`~astroviper.processing_functions.imaging.imaging_conclude.add_point_sources.restored_point_sources`
        gives it, for the planes of the image.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    processing_function_threads : int
        Number of threads handed to the FFTs.

    Returns
    -------
    numpy.ndarray, [..., n_l, n_m]
        In Jy/beam, with the dtype of the restored image.

    See Also
    --------
    correct_sky_by_primary_beam : The corrected image from the model and the residual.
    """
    import numpy as np

    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        clean_beam_grid,
        clean_beam_kernel_ft,
        convolve_with_clean_beam,
        primary_beam_corrected_plane,
    )

    leading, plane_shape = restored.shape[:-2], restored.shape[-2:]
    primary_beam = np.broadcast_to(primary_beam, restored.shape)
    point_sources = list(point_sources)
    if point_sources:
        restored = restored.copy()
    for rows, columns, source, level in point_sources:
        restored[..., rows, columns] -= level * source
    # One value, seen as a plane: the correction takes the model in blocks of rows.
    no_model = np.broadcast_to(np.zeros((), restored.dtype), plane_shape)
    if model is not None:
        model = np.broadcast_to(model, restored.shape)
        beam_fit_params = np.broadcast_to(beam_fit_params, (*leading, 3))
    corrected = np.empty(restored.shape, restored.dtype)
    # {beam: its transform}, the last one: the planes of a channel have the same beam.
    kernels = {}
    for index in np.ndindex(leading):
        residual, model_plane, kernel_ft = restored[index], no_model, None
        if model is not None and model[index].any():
            beam = tuple(beam_fit_params[index])
            if beam not in kernels:
                kernels = {
                    beam: clean_beam_kernel_ft(
                        beam,
                        *clean_beam_grid(beam, plane_shape, cell_size, model),
                        cell_size,
                        restored.dtype,
                        processing_function_threads,
                        fft_backend,
                    )
                }
            kernel_ft = kernels[beam]
        if kernel_ft is not None:
            model_plane = model[index].astype(restored.dtype, copy=False)
            residual = residual - convolve_with_clean_beam(
                model_plane, kernel_ft, processing_function_threads, fft_backend
            )
        primary_beam_corrected_plane(
            primary_beam[index],
            primary_beam_limit,
            model_plane,
            residual,
            kernel_ft,
            processing_function_threads,
            corrected[index],
            fft_backend,
        )
    for rows, columns, source, _ in point_sources:
        corrected[..., rows, columns] += source
    return corrected
