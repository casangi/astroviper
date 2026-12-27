"""Primary beam correction of the restored sky image."""


def correct_sky_by_primary_beam(
    img_xds,
    primary_beam_limit=0.2,
    image_data_group_in_name="restored",
    image_data_group_out_name="primary_beam_corrected_restored",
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

        SKY_PRIMARY_BEAM_CORRECTED_RESTORED = (M / P) * B + R / P

    The model is divided by the primary beam where it is a pixel value and
    then convolved with the clean beam, so for a model that represents the
    apparent sky ``I P`` the model part is the true sky convolved with the
    clean beam, ``I * B``, exactly. CASA's ``pbcor`` divides the restored
    image instead, ``(M * B + R) / P``, which differs from this wherever the
    primary beam changes across the clean beam. Pixels where the primary beam
    is at or below ``primary_beam_limit`` are blanked with NaN (as ``tclean`` and
    ``impbcor`` blank below ``pblimit``); there the correction amplifies noise
    without bound.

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
        the ``sky`` role.
    primary_beam_limit : float, optional
        Absolute primary-beam power cutoff (default 0.2). Corrected restoration
        requires at least 1e-3 and blanks pixels at or below the cutoff.
    image_data_group_in_name : str, optional
        Data group supplying the primary beam (``primary_beam`` role).
        Default ``"restored"`` (the restored group inherits ``primary_beam``
        from the residual group).
    image_data_group_out_name : str, optional
        Data group the corrected sky is registered under.  Default
        ``"primary_beam_corrected_restored"``.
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

    if image_data_group_out_name == "restored":
        raise ValueError("The restored group is reserved for apparent images")
    if img_xds.attrs.get("public_image_convention") == "flat_sky":
        raise ValueError(
            "Model and residual are already flat sky; use restore_image to restore finalized products."
        )

    import numpy as np
    import pandas as pd
    import xarray as xr

    from astroviper.processing_functions.imaging.config_check.predicates import (
        check_primary_beam_limit,
    )
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        clean_beam_kernel_ft,
        primary_beam_corrected_plane,
    )
    from astroviper.utils.data_group_tools import (
        create_data_groups_in_and_out,
        modify_data_groups_xds,
    )

    check_primary_beam_limit(primary_beam_limit, corrected_restore=True)
    start = time.time()

    image_data_group_in, image_data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified={"sky": "SKY_PRIMARY_BEAM_CORRECTED_RESTORED"},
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
    l = img_xds["l"].values
    delta = abs(float(l[1] - l[0]))
    workers = processing_function_threads

    corrected = np.empty_like(residual)
    for tt in range(nt):
        for ff in range(nf):
            kernel_ft = clean_beam_kernel_ft(
                beam[tt, ff, beam_polarization_index],
                ny,
                nx,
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

    img_xds["SKY_PRIMARY_BEAM_CORRECTED_RESTORED"] = xr.DataArray(
        corrected, dims=residual_da.dims
    )
    img_xds["SKY_PRIMARY_BEAM_CORRECTED_RESTORED"].attrs.update(
        type="sky", sky_convention="flat_sky"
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
