from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
def model_update_cube_single_field(
    img_xds,
    deconvolver,
    deconvolve_params,
    model_exists,
    processing_function_threads=1,
    image_data_group_in_name="residual",
    image_data_group_out_name="model",
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """Run one model update: build a mask and deconvolve.

    Ensures a primary-beam mask exists on the input data group, then runs the
    configured deconvolver (Hogbom or Asp CLEAN) which updates the sky model in
    place and returns per-plane convergence statistics.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset holding the residual image (input data group) and the sky
        model (output data group).  Modified in place.
    deconvolver : str
        Deconvolution algorithm for the model update. One of ``"hogbom"`` (C++, threaded across planes), ``"hogbom_many_threads"``
        (C++, threaded across *and* within planes -- faster when there are
        few planes, e.g. single-channel imaging) or ``"asp"``.
    deconvolve_params : dict
        Per-cycle deconvolution / iteration control parameters passed straight
        to the deconvolver: ``gain``, the absolute ``threshold`` (floor) and
        the per-plane ``max_iter_per_cycle_updated`` and ``threshold_per_cycle``
        arrays computed by the cycle controller.  ``max_iter_divergence`` (default
        1, ``-1`` disables its two limits) is the divergence test of the
        deconvolvers: a plane stops its model update when the RMS of its
        residual inside the mask has been above ``(1 + gain / 10)`` times the
        lowest RMS reached for that many iterations in a row or, for Hogbom,
        at once when the peak exceeds ``(1 + gain)`` times the peak at the
        start of the model update (Asp has no peak limit and allows
        ``(1 + gain)`` times the lowest RMS). An infinite peak always stops
        it.  ``record_iteration_history`` (default ``False``) records every
        component, with the peak residual before it, the residual RMS and the
        model flux after it (see
        :func:`~astroviper.processing_functions.imaging.deconvolution.hogbom_clean`).
        ``exact_psf_subtraction`` (default ``False``; Hogbom only) subtracts
        with ``subtraction_psf_cube``, the PSF of twice the image size (see
        :func:`~astroviper.processing_functions.imaging.deconvolution.deconvolve`).
        The
        separate ``primary_beam_limit`` builds the primary-beam mask (a
        chunk-independent quantity, so the mask does not depend on how the cube
        was split across tasks); it is distinct from the deconvolver
        ``threshold``.
    model_exists : bool
        ``False`` on the first model update (no model yet), ``True`` afterwards.
        Currently informational.
    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels.
    image_data_group_in_name : str, optional
        Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
        ``"mask"``) roles name the input data variables.  Datasets without
        data groups fall back to the conventional ``"SKY"`` variable.
    image_data_group_out_name : str, optional
        Data group that the updated sky model is registered under.  Default
        ``"model"``.
    kernels : str, dict or None, optional
        Implementations of the compute kernels: the DFT prediction (``dft``),
        the DFT imaging (``dft_image``), the Hogbom and Asp model updates
        (``hogbom``, ``asp``), the uv <-> lm FFTs (``fft``), the gridder
        (``grid``) and the imaging-weight gridder (``weights``). It does not
        choose the gridding convolution kernel (the table that ``grid``
        convolves with). ``None`` (default) calls the reference kernels, as
        without this parameter. A string selects implementations: an optional
        leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
        tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
        stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
        bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``,
        ``dft_image=fast`` and ``dft_image=gpu``, which agree to rounding, and
        ``grid=fast`` and ``grid=gpu``, which give ``grid=ref1``'s bits on the
        calls they take; a call they decline (a float32 ``weight`` or a strided
        ``vis_data``, for example: see :mod:`astroviper._kernels.fast.grid`) runs
        the reference as given, on ``processing_function_threads`` threads.
        ``grid=ref1`` is the reference gridder at one thread, whose grids do
        not change from run to run. A dict holds the string under ``"selection"``
        with the options ``"gpu_min_size"`` (a dict ``{kernel: size}``: for each
        kernel, the size, in its unit, below which a ``gpu`` call of it runs on
        the CPU), ``"gpu_memory_limit"`` (bytes, or a percentage such as
        ``"50%"``, of the device memory; a ``gpu`` call that does not fit in it or
        in the free device memory runs on the CPU) and ``"trace"`` (a directory
        for one JSON line per kernel call); see :mod:`astroviper._kernels`.

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    Returns
    -------
    imaging_dict : ImagingDict
        Per-plane deconvolution statistics for this cycle. Every plane
        carries the reason the deconvolver ended its model update as the
        model update stop code (iteration control: ``MODEL_UPDATE_*`` of
        :mod:`~astroviper.processing_functions.imaging.utils.cycle_control`).
        With ``record_iteration_history`` every plane also carries its
        iteration history (``ITERATION_HISTORY_FIELDS``).
    return_df : pandas.DataFrame
        One-row timing frame with the ``T_make_mask`` and ``T_deconvolve``
        columns.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_model_update,
        )

        check_model_update(locals(), mode=CUBE_SINGLE_FIELD)

    import time

    import pandas as pd

    from astroviper.processing_functions.image_analysis.make_mask import make_mask
    from astroviper.processing_functions.imaging.config_check._common import (
        CUBE_SINGLE_FIELD,
    )
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_model_products,
    )
    from astroviper.processing_functions.imaging.deconvolution import (
        _validate_deconvolve_params,
        deconvolve,
    )

    product_diagnostics = check_model_products(
        img_xds,
        {"deconvolver": deconvolver, "deconvolve_params": deconvolve_params},
        mode=CUBE_SINGLE_FIELD,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
    )
    img_xds.attrs.setdefault("input_validation", {})["model_products"] = (
        product_diagnostics
    )

    # Apply deconvolve-parameter defaults (e.g. ``primary_beam_limit``) up front
    # so both the mask step below and the deconvolver see a complete dict.
    deconvolve_params = _validate_deconvolve_params(
        deconvolve_params, input_checked=True
    )

    # Add a primary-beam mask to the input data group if one is not present yet.
    T_make_mask = 0.0
    mask_name = img_xds.attrs["data_groups"][image_data_group_in_name].get("mask", None)
    if mask_name is None:
        start = time.time()
        make_mask(
            img_xds,
            primary_beam_limit=deconvolve_params["primary_beam_limit"],
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_in_name,
            combine_mask=False,
            overwrite=False,
        )
        T_make_mask = time.time() - start

    start = time.time()
    imaging_dict = deconvolve(
        img_xds=img_xds,
        algorithm=deconvolver,
        deconvolve_params=deconvolve_params,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        processing_function_threads=processing_function_threads,
        kernels=kernels,
        input_checked=True,
    )
    T_deconvolve = time.time() - start

    return_df = pd.DataFrame(
        {"T_make_mask": [T_make_mask], "T_deconvolve": [T_deconvolve]}
    )

    return imaging_dict, return_df
