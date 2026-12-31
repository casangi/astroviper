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
    static_xds=None,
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

    import time

    import numpy as np
    import pandas as pd

    from astroviper.processing_functions.image_analysis import (
        image_statistics as imgstats,
    )
    from astroviper.processing_functions.imaging.model_update.deconvolve import (
        divergence_factors,
    )
    from astroviper.processing_functions.imaging.model_update.deconvolvers import mtmfs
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
    ntime, n_taylor_terms, npol, nl, nm = residual.shape

    # A read-only source cannot receive the native kernel's residual update.
    # Give the dataset writable storage while preserving its current layout;
    # individual non-canonical Taylor stacks are handled below.
    if not residual.flags.writeable:
        residual = np.array(residual, copy=True, order="K")
        residual_da = residual_da.copy(data=residual)
        img_xds[residual_name] = residual_da.transpose(*stored_residual_dims)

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
    # The divergence test of the model update, made by the kernel on the
    # Taylor-zero residual: a plane is stopped as diverged when the RMS of
    # that residual has been above (1 + gain) times the lowest RMS of the
    # model update for max_iter_divergence consecutive iterations, or at once
    # when its peak exceeds (1 + gain) times its peak at the start of the
    # model update. max_iter_divergence defaults to 1 as in deconvolve(), and
    # -1 turns the test off. The RMS limit is that of Asp, not Hogbom's
    # (1 + gain / 10): in healthy MT-MFS model updates the Taylor-zero RMS
    # can rise by more than gain / 10 above its lowest value (a component
    # subtracted where that residual is not shaped like the PSF raises it),
    # and the tighter limit stopped such updates after a few components.
    # The peak limit is Hogbom's; it stops a runaway. gain and
    # max_iter_divergence are checked as deconvolve() checks them: the
    # limits need 0 < gain <= 1, so the kernel's adaptive gain (gain <= 0)
    # is refused as on the Hogbom path.
    gain = deconvolve_params.get("gain", 0.1)
    max_iter_divergence = deconvolve_params.get("max_iter_divergence", 1)
    _, limit = divergence_factors(gain)
    divergence = {
        "max_iter_divergence": int(max_iter_divergence),
        "divergence_rms_factor": limit,
        "divergence_peak_factor": limit,
    }

    record_iteration_history = bool(
        deconvolve_params.get("record_iteration_history", False)
    )
    # The components are added to the model in place, as in the cube.
    model = (
        img_xds["SKY_MODEL"].transpose(*residual_da.dims).values
        if "SKY_MODEL" in img_xds
        else np.zeros_like(residual)
    )
    from astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs.static_setup import (
        MATRICES,
        PATCH_BUDGET,
        PATCHES,
        cached_basis,
        save_plane,
        setup_key,
    )

    reuse = False
    if static_xds is not None:
        key = setup_key(
            psf,
            deconvolve_params.get("scales", [0.0]),
            deconvolve_params.get("_validated_setup_key"),
        )
        reuse = cached_basis(static_xds, key)
    imaging_dict = {}
    start = time.time()
    for tt in range(ntime):
        for pp in range(npol):
            residual_view = residual[tt, :, pp, :, :]
            itemsize = residual_view.dtype.itemsize
            plane_bytes = nl * nm * itemsize
            native_layout = (
                residual_view.flags.writeable
                and residual_view.strides[2] == itemsize
                and residual_view.strides[1] == nm * itemsize
                and residual_view.strides[0] >= plane_bytes
                and residual_view.strides[0] % itemsize == 0
            )
            # Preserve the zero-copy path for canonical image storage. MVC and
            # external callers may instead place Taylor terms after the image
            # axes; copy those stacks into the native layout and write them back.
            residual_work = (
                residual_view
                if native_layout
                else np.array(residual_view, copy=True, order="C")
            )
            psf_view = psf[tt, :, pp, :, :]
            psf_work = (
                psf_view
                if psf_view.flags.c_contiguous
                else np.ascontiguousarray(psf_view)
            )
            model_view = model[tt, :, pp, :, :]
            model_native_layout = model_view.flags.c_contiguous
            model_work = (
                model_view if model_native_layout else np.ascontiguousarray(model_view)
            )
            start_model_flux = float(model_work[0].sum())
            mask_work = np.ascontiguousarray(support[tt, pp], dtype=residual_work.dtype)
            selected = support[tt, pp] & np.isfinite(residual_work[0])
            start_peak = float(np.max(np.abs(residual_work[0][selected]), initial=0.0))
            start_peak_nomask = float(np.max(np.abs(residual_work[0]), initial=0.0))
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
            setup_args = {}
            if reuse:
                # Serialized worker inputs may be read-only. Borrow them without copying.
                setup_args["_static_setup"] = (
                    *(static_xds[name].data[tt, pp] for name in MATRICES),
                    static_xds[PATCHES].data[tt, pp] if PATCHES in static_xds else None,
                )
            elif static_xds is not None:
                setup_args["_patch_budget"] = PATCH_BUDGET // (ntime * npol)
            result = mtmfs.clean(
                residual_work,
                psf_work,
                model_work,
                mask=mask_work,
                scales=deconvolve_params.get("scales", [0.0]),
                small_scale_bias=deconvolve_params.get("small_scale_bias", 0.0),
                max_iter_per_cycle_updated=max_iter,
                gain=deconvolve_params.get("gain", 0.1),
                threshold_per_cycle=threshold_per_cycle,
                mask_threshold=deconvolve_params.get("mask_threshold", 0.9),
                **divergence,
                **setup_args,
                record_iteration_history=record_iteration_history,
                processing_function_threads=processing_function_threads,
            )
            if static_xds is not None and not reuse:
                save_plane(static_xds, key, result, tt, pp, ntime, npol)
            if not native_layout:
                residual_view[...] = residual_work
            if not model_native_layout:
                model_view[...] = model_work
            final_selected = support[tt, pp] & np.isfinite(residual_work[0])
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
                "peakres_nomask": float(np.max(np.abs(residual_work[0]), initial=0.0)),
                "masksum": int(np.count_nonzero(final_selected)),
                "scales": result["scales"],
                "hessian_condition_number": result["hessian_condition_number"],
                "n_point_components": int(result["n_point_components"]),
                "n_scale_components": int(result["n_scale_components"]),
                **imgstats.plane_residual_statistics(residual_work[0], support[tt, pp]),
                "taylor_hessian_condition_number": result["hessian_condition_number"],
            }
            positive, negative = imgstats.cube_flux_by_sign(model_work[0])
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
            psf_stack = np.ascontiguousarray(
                psf_values[time_index, :, polarization_index]
            )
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
