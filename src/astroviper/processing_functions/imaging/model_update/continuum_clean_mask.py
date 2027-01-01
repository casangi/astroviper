"""The clean mask of a continuum model update."""

from astroviper.processing_functions import fft
from astroviper.processing_functions.image_analysis.image_statistics import (
    plane_extrema,
)
from astroviper.processing_functions.image_analysis.make_mask import (
    primary_beam_support,
)
from astroviper.processing_functions.imaging.utils.taylor_planes import (
    plane_zero,
    plane_zero_cube,
)
from astroviper.utils.data_group_tools import set_data_group_roles_xds
from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
def continuum_clean_support(img_xds, image_data_group_in_name, control_params):
    """The pixels of Taylor term zero that may be cleaned, or ``None``.

    One support for the stop test (:func:`~astroviper.processing_functions.imaging.model_update.continuum_residual_statistics.build_continuum_residual_imaging_dict`)
    and every model update, so that a plane is never kept going
    for a peak its model update may not clean. It is the clean mask of the
    data group (values above 0.5) or, without one, the pixels where the
    primary beam is at least ``primary_beam_limit`` and not 0.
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
        support, broadcast to Taylor term zero of its ``sky``.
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
    residual_plane = plane_zero(img_xds[group["sky"]])
    mask_name = group.get("mask")
    primary_beam_name = group.get("primary_beam")
    support = None
    if mask_name is not None:
        support = plane_zero(img_xds[mask_name]).broadcast_like(residual_plane) > 0.5
    if primary_beam_name is not None:
        in_primary_beam = primary_beam_support(
            plane_zero(img_xds[primary_beam_name]),
            float(control_params.get("primary_beam_limit", 0.0)),
        ).broadcast_like(residual_plane)
        support = in_primary_beam if support is None else support & in_primary_beam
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
    planes_without_model=None,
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
        The smallest primary beam where a pixel can be in the mask.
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
    planes_without_model : numpy.ndarray, optional
        ``(time, 1, polarization)`` bool, the planes that wait with an empty model.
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
        _check_auto_mask(auto_mask_params, primary_beam_limit, fft_backend)

    import numpy as np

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
    cube_xds = plane_zero_cube(
        img_xds,
        {
            image_data_group_in_name: (
                "sky",
                "beam_fit_params_point_spread_function",
                "max_sidelobe_point_spread_function",
                "primary_beam",
            )
        },
    )
    planes_stopped = None
    if auto_mask_state is not None:
        cube_xds["MASK"] = cube_xds[group["sky"]].copy(data=auto_mask_state["mask"])
        set_data_group_roles_xds(cube_xds, image_data_group_in_name, {"mask": "MASK"})
        planes_stopped = auto_mask_state["planes_stopped"]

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
        planes_without_model=planes_without_model,
        input_checked=True,
    )
    mask = cube_xds["MASK"].values
    sky = img_xds[group["sky"]]
    img_xds[image_data_group_out["mask"]] = (
        sky.dims,
        np.broadcast_to(mask, sky.shape),
        {"description": "Automatic deconvolution mask.", "type": "mask"},
    )
    modify_data_groups_xds(
        img_xds,
        image_data_group_out_name,
        image_data_group_out,
        description="Automatic deconvolution mask updated.",
    )
    return {"mask": mask, "planes_stopped": planes_stopped}


@shares_param_docs
def make_auto_mask_taylor_terms(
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
    planes_without_model=None,
    input_checked: bool = False,
):
    """Update the automatic clean mask from the orthonormal Taylor terms of the residual.

    Q, U and V of a source can have a mean of 0 over the band. So
    :func:`~astroviper.processing_functions.image_analysis.make_auto_mask.make_auto_mask`
    makes a mask of each of their terms, and their union is the mask of the plane. In Stokes
    I Taylor term zero is enough. A source whose term zero is 0 in Stokes I never enters the
    mask there: a real source would need a negative flux in a part of the band for that. One
    mask holds for all terms of a plane.

    The sidelobe level of a plane refers to the largest value in any of its terms: a source
    that is strong in one term has sidelobes in the others. The largest sidelobe is that of
    the PSF of order zero.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image in the Stokes parameters I, Q, U and V, whose data group has the
        roles ``sky``, the orthonormal terms ``SKY_RESIDUAL_ORTHONORMAL``,
        ``beam_fit_params_point_spread_function``, ``max_sidelobe_point_spread_function``
        and ``primary_beam``. ``MASK`` is installed on it as the ``mask`` of the data group.
    auto_mask_params : dict
        The automatic mask parameters. Those left out take the defaults with beam
        models (:data:`~astroviper.processing_functions.image_analysis.make_auto_mask.WIDE_FIELD_AUTO_MASK`).
    auto_mask_state : dict, optional
        What this function returned after the preceding residual update; ``None`` for the
        first.
    primary_beam_limit : float, optional
        The smallest primary beam where a pixel can be in the mask.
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
    planes_without_model : numpy.ndarray, optional
        ``(time, 1, polarization)`` bool, the planes that have no component in any term of
        the sky model. Such a plane gets a new mask, without that of the preceding residual
        update, and goes on when it is empty.
    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    Returns
    -------
    dict
        ``"mask"``, ``(time, taylor_term, polarization, l, m)`` bool, the mask of each term,
        and ``"planes_stopped"``, ``(time, 1, polarization)`` bool: a plane stops when all
        its terms do.
    """
    if not input_checked:
        _check_auto_mask(auto_mask_params, primary_beam_limit, fft_backend)

    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.image_analysis.make_auto_mask import (
        complete_auto_mask_params,
        make_auto_mask,
        peak_of_the_sidelobes,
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
    sky = img_xds[group["sky"]]
    dims = ("time", "taylor_term", "polarization", "l", "m")
    terms = sky.transpose(*dims).values
    n_time, n_terms, n_pol = terms.shape[:3]
    primary_beam = plane_zero(img_xds[group["primary_beam"]])
    primary_beam = primary_beam.transpose("time", "polarization", "l", "m").values
    support = primary_beam_support(primary_beam, primary_beam_limit)
    params = complete_auto_mask_params(auto_mask_params, wide_field=True)
    peak = np.empty((n_time, 1, n_pol))
    for tt, pp in np.ndindex(n_time, n_pol):
        stokes = img_xds.polarization.values[pp]
        peak[tt, 0, pp] = max(
            peak_of_the_sidelobes(
                *plane_extrema(plane, support[tt, pp], processing_function_threads),
                params,
                stokes,
            )
            for plane in terms[tt, :, pp]
        )
    if auto_mask_state is None:
        mask, planes_stopped = np.zeros(terms.shape, dtype=bool), None
    else:
        # The caller may need the state once more.
        mask = np.array(auto_mask_state["mask"])
        planes_stopped = auto_mask_state["planes_stopped"].copy()

    # The terms are the channels of a cube whose variables are views. A term that is left
    # out at a pixel is 0 in all planes there. That is not noise, and a beam of 0 says so.
    cube_dims = ("time", "frequency", "polarization", "l", "m")
    has_term = terms.any(axis=2, keepdims=True)
    term_beam = np.where(has_term, primary_beam[:, np.newaxis, :1], 0)
    static_roles = (
        "beam_fit_params_point_spread_function",
        "max_sidelobe_point_spread_function",
    )
    cube_xds = xr.Dataset(
        {
            "SKY": (cube_dims, terms),
            "MASK": (cube_dims, mask),
            "PRIMARY_BEAM": (cube_dims, np.broadcast_to(term_beam, terms.shape)),
            **{
                role: plane_zero(img_xds[group[role]]).expand_dims(
                    frequency=n_terms, axis=1
                )
                for role in static_roles
            },
        },
        coords={name: img_xds[name].values for name in ("polarization", "l", "m")},
    )
    cube_xds.attrs["data_groups"] = {
        "residual": {
            "sky": "SKY",
            "mask": "MASK",
            "primary_beam": "PRIMARY_BEAM",
            **{role: role for role in static_roles},
        }
    }
    for n_used, stokes in ((1, slice(0, 1)), (n_terms, slice(1, None))):
        limits = {
            name: None if values is None else np.repeat(values[:, :, stokes], n_used, 1)
            for name, values in (
                ("planes_stopped", planes_stopped),
                ("threshold_reached", threshold_reached),
                ("peak", peak),
                ("planes_without_model", planes_without_model),
            )
        }
        terms_stopped = make_auto_mask(
            cube_xds.isel(frequency=slice(0, n_used), polarization=stokes),
            params,
            primary_beam_limit=primary_beam_limit,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            input_checked=True,
            **limits,
        )
        if planes_stopped is None:
            planes_stopped = np.zeros(peak.shape, dtype=bool)
        planes_stopped[:, 0, stokes] = terms_stopped.all(axis=1)

    union = np.broadcast_to(mask.any(axis=1, keepdims=True), terms.shape)
    img_xds[image_data_group_out["mask"]] = xr.DataArray(
        union,
        dims=dims,
        attrs={"description": "Automatic deconvolution mask.", "type": "mask"},
    ).transpose(*sky.dims)
    modify_data_groups_xds(
        img_xds,
        image_data_group_out_name,
        image_data_group_out,
        description="Automatic deconvolution mask updated.",
    )
    return {"mask": mask, "planes_stopped": planes_stopped}


def _check_auto_mask(auto_mask_params, primary_beam_limit, fft_backend):
    from astroviper.processing_functions.imaging.config_check.predicates import (
        check_auto_mask_params,
        check_primary_beam_limit,
    )

    check_auto_mask_params(auto_mask_params)
    check_primary_beam_limit(primary_beam_limit)
    fft.check_fft_backend(fft_backend)
