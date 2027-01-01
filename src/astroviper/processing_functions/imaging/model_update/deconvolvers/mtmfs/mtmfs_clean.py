"""MT-MFS CLEAN of the Taylor terms of a continuum image, and the residual its restoration adds."""

from astroviper.processing_functions.imaging.model_update.continuum_clean_mask import (
    continuum_clean_support,
)
from astroviper.processing_functions.imaging.utils.taylor_planes import (
    continuum_frequency_coord,
    plane_zero,
)
from astroviper.utils.data_group_tools import set_data_group_roles_xds
from astroviper.utils.param_docs import shares_param_docs


def taylor_stack(stack):
    """The Taylor stack of one polarization as the kernel takes it: the view itself where
    its spatial planes are contiguous, else (Taylor terms after the image axes) a copy."""
    import numpy as np

    itemsize, plane_bytes = stack.itemsize, stack[0].nbytes
    is_native = (
        stack.strides[1:] == (stack.shape[2] * itemsize, itemsize)
        and stack.strides[0] >= plane_bytes
        and stack.strides[0] % itemsize == 0
    )
    return stack if is_native else np.array(stack, copy=True, order="C")


@shares_param_docs
def model_update_native_mtmfs(
    img_xds,
    deconvolve_params,
    residual_name,
    psf_name,
    max_sidelobe_name,
    image_data_group_in_name,
    image_data_group_out_name,
    processing_function_threads=1,
    *,
    input_checked=False,
):
    """Run MT-MFS on products validated by ``model_update_continuum_single_field``.

    It implements
    :meth:`~astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs.deconvolver_mtmfs.DeconvolverMtmfs.deconvolve`.
    Product and control validation precede dispatch; writable buffers and native
    memory layouts are handled here. The C++ MT-MFS kernel cleans the residual
    Taylor terms of each time and polarization in place and adds the components
    to the model.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image dataset with the residual, PSF and largest-sidelobe
        variables. The residual is updated in place, in writable storage installed first
        when its own is read-only. ``SKY_MODEL`` (zeros without one) receives
        the components.
    deconvolve_params : dict
        The ``scales`` in pixels (default ``[0.0]``), the iteration controls (``gain``, ``max_iter``, ``max_iter_per_cycle``,
        ``threshold``, ``max_iter_divergence``, ``small_scale_bias``,
        ``mask_threshold``, ``record_iteration_history`` and
        ``primary_beam_limit``) and the per-plane limits
        ``threshold_per_cycle`` and ``max_iter_per_cycle_updated``, scalars or
        ``(time, 1, polarization)`` arrays. Without a per-plane limit,
        ``threshold`` (0 when None) and ``min(max_iter_per_cycle, max_iter)``
        (``max_iter`` when ``max_iter_per_cycle`` is None or negative) apply.
    residual_name : str
        Variable of the residual Taylor stack.
    psf_name : str
        Variable of the PSF Taylor-order stack.
    max_sidelobe_name : str
        Variable of the largest PSF sidelobe.
    image_data_group_in_name : str
        Residual data group whose ``mask`` or ``primary_beam`` role gives the
        clean support (:func:`~astroviper.processing_functions.imaging.model_update.continuum_clean_mask.continuum_clean_support`); without either, the
        support is every non-NaN pixel of Taylor term zero.
    image_data_group_out_name : str
        Data group set to ``{"sky": "SKY_MODEL"}``.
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
    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    Returns
    -------
    imaging_dict : dict
        The record of the model update, keyed by ``Key(time, pol, chan)``.
    timing : pandas.DataFrame
        One row: ``T_mtmfs`` and ``T_model_update_cycle``, both the elapsed
        seconds.

    Raises
    ------
    ValueError
        If ``deconvolve_params`` has a ``refinement_threshold_per_cycle``.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_model_update,
        )

        check_model_update(
            {"deconvolver": "mtmfs", "deconvolve_params": deconvolve_params},
            mode=CONTINUUM_SINGLE_FIELD,
        )
    if deconvolve_params.get("refinement_threshold_per_cycle") is not None:
        raise ValueError(
            "refinement_threshold_per_cycle: this model update of all Taylor terms has "
            "one level. Only the imager with beam_models has a second one."
        )

    import time

    import numpy as np
    import pandas as pd

    from astroviper.processing_functions.image_analysis import (
        image_statistics as imgstats,
    )
    from astroviper.processing_functions.imaging.utils import (
        ITERATION_HISTORY_FIELDS,
        StopCode,
        add_to_imaging_dict,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_CONTINUE,
        MODEL_UPDATE_STOP_DESCRIPTIONS,
    )

    stored_residual_dims = img_xds[residual_name].dims
    residual_da = img_xds[residual_name].transpose(
        "time", "taylor_term", "polarization", "l", "m"
    )
    psf_da = img_xds[psf_name].transpose(
        "time", "psf_taylor_order", "polarization", "l", "m"
    )
    residual = residual_da.values
    psf = psf_da.values
    ntime, _, npol = residual.shape[:3]

    # A read-only source cannot receive the native kernel's residual update.
    # Give the dataset writable storage while preserving its current layout;
    # individual non-canonical Taylor stacks are handled below.
    if not residual.flags.writeable:
        residual = np.array(residual, copy=True, order="K")
        residual_da = residual_da.copy(data=residual)
        img_xds[residual_name] = residual_da.transpose(*stored_residual_dims)

    from astroviper.processing_functions.image_analysis.make_mask import (
        primary_beam_of_noise,
    )

    beam = primary_beam_of_noise(img_xds, image_data_group_in_name)
    reference_plane = residual_da.isel(taylor_term=0, drop=True)
    support = continuum_clean_support(
        img_xds, image_data_group_in_name, deconvolve_params
    )
    if support is None:
        support = reference_plane.notnull().values

    max_sidelobe = (
        plane_zero(img_xds[max_sidelobe_name])
        .broadcast_like(reference_plane.isel(l=0, m=0, drop=True))
        .transpose("time", "polarization")
        .values
    )

    def plane_control(name, tt, pp, default):
        value = deconvolve_params.get(name, default)
        if value is None:
            value = default
        if np.ndim(value) == 0:
            return value
        values = np.asarray(value)
        return values[tt, 0, pp]

    # A call without the per-cycle limits (outside the imaging cycle loop) is
    # one model update with all of max_iter left, as in deconvolve():
    # min(max_iter_per_cycle, max_iter), a negative cap meaning no cap, and
    # the absolute threshold.
    max_iter_total = int(deconvolve_params.get("max_iter", 0))
    cap = deconvolve_params.get("max_iter_per_cycle")
    cap = max_iter_total if cap is None or int(cap) < 0 else int(cap)
    default_max_iter = min(cap, max_iter_total)
    default_threshold = deconvolve_params.get("threshold")
    default_threshold = 0.0 if default_threshold is None else default_threshold

    record_iteration_history = bool(
        deconvolve_params.get("record_iteration_history", False)
    )
    # The components are added to the model in place, as in the cube.
    model = (
        img_xds["SKY_MODEL"].transpose(*residual_da.dims).values
        if "SKY_MODEL" in img_xds
        else np.zeros_like(residual)
    )
    imaging_dict = {}
    start = time.time()
    for tt in range(ntime):
        for pp in range(npol):
            residual_view, model_view = residual[tt, :, pp], model[tt, :, pp]
            term_zero = np.ascontiguousarray(residual_view[0])
            start_model_flux = float(np.ascontiguousarray(model_view[0]).sum())
            selected = support[tt, pp] & np.isfinite(term_zero)
            start_peak = float(np.max(np.abs(term_zero[selected]), initial=0.0))
            start_peak_nomask = float(np.max(np.abs(term_zero), initial=0.0))
            threshold_per_cycle = float(
                plane_control("threshold_per_cycle", tt, pp, default_threshold)
            )
            max_iter = int(
                plane_control(
                    "max_iter_per_cycle_updated",
                    tt,
                    pp,
                    default_max_iter,
                )
            )
            result = clean_taylor_plane(
                residual_view,
                psf[tt, :, pp],
                model_view,
                support[tt, pp],
                max_iter,
                threshold_per_cycle,
                deconvolve_params,
                processing_function_threads,
            )
            term_zero = np.ascontiguousarray(residual_view[0])
            final_selected = support[tt, pp] & np.isfinite(term_zero)
            model_update_stop_code = int(result["stop_code"])
            fields = {
                "max_iter": deconvolve_params.get("max_iter"),
                "threshold_per_cycle": threshold_per_cycle,
                "iter_done": int(result["iterations_performed"]),
                "gain": deconvolve_params.get("gain", 0.1),
                "max_psf_sidelobe": float(max_sidelobe[tt, pp]),
                "stop_code": StopCode(
                    imaging=IMAGING_CONTINUE,
                    model_update=model_update_stop_code,
                ),
                "stop_description": MODEL_UPDATE_STOP_DESCRIPTIONS[
                    model_update_stop_code
                ],
                "stokes": img_xds.coords["polarization"].values[pp],
                "frequency": float(continuum_frequency_coord(img_xds)[0]),
                "time": img_xds.coords["time"].values[tt],
                "start_model_flux": start_model_flux,
                "model_flux": float(result["model_flux"]),
                "start_peakres": start_peak,
                "start_peakres_nomask": start_peak_nomask,
                "peakres": float(result["peak_residual"]),
                "peakres_nomask": float(np.max(np.abs(term_zero), initial=0.0)),
                "masksum": int(np.count_nonzero(final_selected)),
                "scales": result["scales"],
                "hessian_condition_number": result["hessian_condition_number"],
                "n_point_components": int(result["n_point_components"]),
                "n_scale_components": int(result["n_scale_components"]),
                **imgstats.plane_residual_statistics(
                    term_zero,
                    support[tt, pp],
                    primary_beam=None if beam is None else beam[tt, 0, pp],
                    primary_beam_limit=deconvolve_params.get("primary_beam_limit", 0.0),
                ),
                "taylor_hessian_condition_number": result["hessian_condition_number"],
            }
            positive, negative = imgstats.cube_flux_by_sign(
                np.ascontiguousarray(model_view[0])
            )
            fields["model_flux_positive"] = float(positive)
            fields["model_flux_negative"] = float(negative)
            if record_iteration_history:
                for field in ITERATION_HISTORY_FIELDS:
                    if field in result:
                        fields[field] = np.asarray(result[field])
                fields["iteration_model_flux"] = start_model_flux + np.cumsum(
                    fields["iteration_component_flux"]
                )
            add_to_imaging_dict(imaging_dict, fields, time=tt, pol=pp, chan=0)

    img_xds["SKY_MODEL"] = residual_da.copy(data=model)
    set_data_group_roles_xds(img_xds, image_data_group_out_name, {"sky": "SKY_MODEL"})
    elapsed = time.time() - start
    return imaging_dict, pd.DataFrame(
        {"T_mtmfs": [elapsed], "T_model_update_cycle": [elapsed]}
    )


def prepare_taylor_psf(
    psf, deconvolve_params, processing_function_threads=1, earlier=None
):
    """What :func:`clean_taylor_plane` can take in the place of a point spread function.

    It implements
    :meth:`~astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs.deconvolver_mtmfs.DeconvolverMtmfs.prepare_psf`,
    whose docstring describes the arguments.

    Returns
    -------
    mtmfs.PreparedPsf
        The point spread function convolved with each pair of scales, and its Hessians: most of
        the work and of the memory of a clean with few components.
    """
    from astroviper.processing_functions.imaging.model_update.deconvolvers import mtmfs

    return mtmfs.prepare_psf(
        taylor_stack(psf),
        scales=deconvolve_params.get("scales", [0.0]),
        processing_function_threads=processing_function_threads,
        earlier=earlier,
    )


def clean_taylor_plane(
    residual,
    psf,
    model,
    mask,
    max_iter,
    threshold,
    deconvolve_params,
    processing_function_threads=1,
    *,
    all_terms=False,
    update_residual=True,
):
    """Clean the Taylor terms of one Stokes plane, or of a window of it, in place.

    It implements
    :meth:`~astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs.deconvolver_mtmfs.DeconvolverMtmfs.clean_plane`,
    whose docstring describes the arguments.

    Returns
    -------
    dict
        That of ``mtmfs.clean``.

    Notes
    -----
    The kernel tests the residual for divergence. A plane stops as diverged when
    the RMS of the residual has been above ``1 + gain`` times the lowest RMS of the
    call for ``max_iter_divergence`` consecutive iterations (default 1, -1 turns the
    test off), or at once when its peak exceeds ``1 + gain`` times its peak at the
    start. The RMS limit is that of Asp, not Hogbom's ``1 + gain / 10``: in healthy
    MT-MFS model updates the RMS of Taylor term 0 can rise by more than ``gain / 10``
    above its lowest value (a component subtracted where that residual is not shaped
    like the PSF raises it), and the tighter limit stopped such updates after a few
    components. The peak limit is Hogbom's; it stops a runaway. The limits need
    ``0 < gain <= 1``, so the kernel's adaptive gain is refused as on the Hogbom path.
    """
    import numpy as np

    from astroviper.processing_functions.imaging.model_update.deconvolve import (
        divergence_factors,
    )
    from astroviper.processing_functions.imaging.model_update.deconvolvers import mtmfs

    gain = deconvolve_params.get("gain", 0.1)
    _, limit = divergence_factors(gain)
    # Images with their Taylor terms before the polarizations are cleaned in place.
    # MVC and external callers may put the terms after the image axes: these stacks
    # are copied and written back.
    residual_work, model_work = taylor_stack(residual), taylor_stack(model)
    result = mtmfs.clean(
        residual_work,
        psf if isinstance(psf, mtmfs.PreparedPsf) else taylor_stack(psf),
        model_work,
        mask=np.ascontiguousarray(mask),
        scales=deconvolve_params.get("scales", [0.0]),
        small_scale_bias=deconvolve_params.get("small_scale_bias", 0.0),
        max_iter_per_cycle_updated=max_iter,
        gain=gain,
        threshold_per_cycle=threshold,
        mask_threshold=deconvolve_params.get("mask_threshold", 0.9),
        max_iter_divergence=int(deconvolve_params.get("max_iter_divergence", 1)),
        divergence_rms_factor=limit,
        divergence_peak_factor=limit,
        record_iteration_history=bool(
            deconvolve_params.get("record_iteration_history", False)
        ),
        processing_function_threads=processing_function_threads,
        all_terms=all_terms,
        update_residual=update_residual,
    )
    if residual_work is not residual:
        residual[...] = residual_work
    if model_work is not model:
        model[...] = model_work
    return result


def mtmfs_principal_residual_for_restoration(residual_da, psf_da):
    """Return an MT-MFS principal-solution residual copy for restoration.

    The stored MT-MFS Taylor residuals are normal-equation right-hand sides,
    not independent sky-coefficient residual images. At the central pixel of
    the Taylor PSF stack, form the Taylor Hessian ``H`` and apply its inverse to
    every residual pixel,

    ``R_principal[:, l, m] = inv(H) @ R[:, l, m]``.

    Restoration then adds these coefficient-space residuals to the separately
    restored model coefficients. The transformation is performed on a private
    contiguous copy so the residual used for cycle control and written to the
    output remains unchanged. Pixels containing a non-finite value in any
    Taylor term are temporarily zeroed for the native solver and restored to
    NaN afterwards.

    Parameters
    ----------
    residual_da : xarray.DataArray
        MT-MFS residual Taylor stack with the dimensions ``time``,
        ``taylor_term``, ``polarization``, ``l`` and ``m``, in any order. It is
        not modified.
    psf_da : xarray.DataArray
        PSF Taylor-order stack with the dimensions ``time``,
        ``psf_taylor_order``, ``polarization``, ``l`` and ``m``, in any order,
        and ``2 * n_taylor_terms - 1`` orders.

    Returns
    -------
    xarray.DataArray
        The principal-solution residual, with the dimension order,
        coordinates, attributes and dtype of ``residual_da``.

    Raises
    ------
    ValueError
        If ``residual_da`` or ``psf_da`` lacks one of its dimensions, or
        ``psf_da`` does not have ``2 * n_taylor_terms - 1`` orders.
    """
    import numpy as np

    from astroviper.processing_functions.imaging.model_update.deconvolvers import mtmfs

    residual_dims = ("time", "taylor_term", "polarization", "l", "m")
    psf_dims = ("time", "psf_taylor_order", "polarization", "l", "m")
    missing_residual_dims = [
        dim for dim in residual_dims if dim not in residual_da.dims
    ]
    missing_psf_dims = [dim for dim in psf_dims if dim not in psf_da.dims]
    if missing_residual_dims:
        raise ValueError(
            "MT-MFS restoration requires residual dimensions "
            f"{residual_dims}; missing {missing_residual_dims}."
        )
    if missing_psf_dims:
        raise ValueError(
            "MT-MFS restoration requires PSF dimensions "
            f"{psf_dims}; missing {missing_psf_dims}."
        )

    residual_ordered = residual_da.transpose(*residual_dims)
    psf_ordered = psf_da.transpose(*psf_dims)
    n_taylor_terms = residual_ordered.sizes["taylor_term"]
    expected_psf_terms = 2 * n_taylor_terms - 1
    if psf_ordered.sizes["psf_taylor_order"] != expected_psf_terms:
        raise ValueError(
            "MT-MFS restoration requires 2 * n_taylor_terms - 1 PSF Taylor "
            f"orders; received {psf_ordered.sizes['psf_taylor_order']} for "
            f"n_taylor_terms={n_taylor_terms}."
        )

    principal_values = np.array(residual_ordered.values, copy=True, order="C")
    psf_values = psf_ordered.values
    for time_index in range(residual_ordered.sizes["time"]):
        for polarization_index in range(residual_ordered.sizes["polarization"]):
            psf_stack = taylor_stack(psf_values[time_index, :, polarization_index])
            inverse_hessian = mtmfs.hessian(psf_stack)["inverse_hessian"][0]
            residual_stack = np.ascontiguousarray(
                principal_values[time_index, :, polarization_index]
            )
            finite_pixels = np.all(np.isfinite(residual_stack), axis=0)
            residual_stack[:, ~finite_pixels] = 0
            mtmfs.principal_solution(residual_stack, inverse_hessian)
            residual_stack[:, ~finite_pixels] = np.nan
            principal_values[time_index, :, polarization_index] = residual_stack

    principal = residual_ordered.copy(data=principal_values)
    return principal.transpose(*residual_da.dims)
