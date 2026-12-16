"""Shared anti-aliasing gridder visibility prediction primitive."""

import copy

import numpy as np
import xarray as xr

from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)
from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
def degrid_visibility_grid_single_field(
    ms_xds: xr.Dataset,
    gcf_xds: xr.Dataset,
    img_xds: xr.Dataset,
    grid: np.ndarray,
    frequency_map: np.ndarray,
    ms_data_group_in_name: str = "base",
    ms_data_group_out_name: str = "model",
    ms_data_group_out_modified: dict | None = None,
    overwrite: bool = True,
    fft_padding: float = 1.2,
    processing_function_threads: int = 1,
    description: str = "Degridded anti-aliasing gridder model visibilities.",
    *,
    kernels: str | dict | None = None,
):
    """Sample a prepared UV grid directly onto visibility coordinates.

    This is the shared numerical primitive beneath cube and continuum model
    prediction with the anti-aliasing gridder (the standard gridder in
    CASA). Callers own the spectral representation of ``grid`` and supply the
    mapping from each visibility channel to its corresponding grid plane.

    Parameters
    ----------
    ms_xds : xarray.Dataset
        Measurement-set partition modified in place with model visibilities.
        Must expose the ``correlated_data`` and ``uvw`` roles of
        ``ms_data_group_in_name`` and a ``frequency`` coordinate. Cached
        continuum prediction may omit the observed visibility array if a
        registered ``weight_imaging`` array supplies its shape and dimensions.
    gcf_xds : xarray.Dataset
        The ``gcf_xds`` of the gridding kernel, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare table of CASA's prolate spheroidal kernel of support 7.
    img_xds : xarray.Dataset
        Image geometry supplying direction-cell sizes and unpadded image shape.
    grid : numpy.ndarray
        C-contiguous ``complex64`` or ``complex128`` UV grid with dimensions
        ``(time, spectral_plane, polarization, u, v)``. The polarization axis
        must match ``ms_xds`` (an identity polarization map is used) and only
        time plane ``0`` is sampled (time mapping is not implemented).
    frequency_map : numpy.ndarray
        Integer grid-plane index for every visibility frequency channel.
    ms_data_group_in_name, ms_data_group_out_name : str
        Input and output measurement-set data-group names.
    ms_data_group_out_modified : dict, optional
        Output role-to-variable mapping. Defaults to
        ``{"correlated_data": "VISIBILITY_MODEL"}``.
    overwrite : bool
        Whether an existing output data group may be replaced.
    fft_padding : float
        FFT padding used to derive the UV-grid shape from the image geometry.
    processing_function_threads : int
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
    description : str
        Description stored with a newly registered output data group.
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

    Returns
    -------
    None
        ``ms_xds`` is modified in place.

    Raises
    ------
    ValueError
        If ``frequency_map`` does not hold one index per visibility channel,
        if ``grid`` is not five-dimensional, if a ``frequency_map`` entry
        does not name a grid plane, or if the polarization axes of ``grid``
        and ``ms_xds`` differ in length.
    AssertionError
        If the output data group exists and ``overwrite`` is ``False`` (raised
        by :func:`~astroviper.utils.data_group_tools.create_data_groups_in_and_out`).

    Notes
    -----
    The C++ degridder runs one thread for a ``processing_function_threads``
    below 1, as for ``1`` (serial).
    """
    if ms_data_group_out_modified is None:
        ms_data_group_out_modified = {"correlated_data": "VISIBILITY_MODEL"}

    output_mapping = copy.deepcopy(ms_data_group_out_modified)
    ms_data_group_in, ms_data_group_out = create_data_groups_in_and_out(
        ms_xds,
        data_group_in_name=ms_data_group_in_name,
        data_group_out_name=ms_data_group_out_name,
        data_group_out_modified=output_mapping,
        overwrite=overwrite,
    )

    frequency_map = np.ascontiguousarray(frequency_map, dtype=np.int64)
    n_chan = ms_xds.sizes["frequency"]
    if frequency_map.shape != (n_chan,):
        raise ValueError(
            "frequency_map must contain one grid-plane index per visibility "
            f"channel; received shape {frequency_map.shape} for {n_chan} channels."
        )

    # The C++ binding rejects a non-contiguous grid; make it contiguous here
    # (a no-op, no copy, for the contiguous grids the imaging loop produces).
    grid = np.ascontiguousarray(grid)
    if grid.ndim != 5:
        raise ValueError(
            "grid must have dimensions (time, spectral_plane, polarization, u, v)."
        )
    if np.any(frequency_map < 0) or np.any(frequency_map >= grid.shape[1]):
        raise ValueError("frequency_map contains an index outside the UV grid.")

    # The C++ kernel does not bounds-check the polarization map, so enforce
    # the identity-map assumption (visibility and grid polarization axes agree)
    # before handing over raw pointers.
    n_pol = ms_xds.sizes["polarization"]
    if grid.shape[2] != n_pol:
        raise ValueError(
            "grid polarization axis must match the measurement set; received "
            f"{grid.shape[2]} grid polarizations for {n_pol} visibility "
            "polarizations."
        )

    # Initialise the output visibility array on the first call; subsequent
    # calls reuse (and overwrite) the existing data variable in place.
    # The model visibilities are kept double precision (complex128): the
    # visibilities stay double even when the image-domain model grid is single
    # precision, and the residual = observed - model is formed in double
    # precision. The C++ degridder widens each (possibly complex64) model-grid
    # cell to complex128 for the accumulation, so it can write complex128 here.
    output_name = ms_data_group_out["correlated_data"]
    if output_name not in ms_xds:
        input_visibility_name = ms_data_group_in["correlated_data"]
        if input_visibility_name in ms_xds:
            input_visibility = ms_xds[input_visibility_name]
        else:
            # Cached-grid continuum cycles deliberately avoid loading the
            # observed visibility values. Imaging weights have the identical
            # visibility layout and therefore provide a zero-allocation shape
            # template for the degridded model array.
            template_name = ms_data_group_in.get("weight_imaging")
            if template_name is None or template_name not in ms_xds:
                raise KeyError(
                    f"Neither input visibility {input_visibility_name!r} nor a "
                    "registered imaging-weight template is available for model "
                    "visibility allocation."
                )
            input_visibility = ms_xds[template_name]
        ms_xds[output_name] = xr.DataArray(
            np.zeros(input_visibility.shape, dtype=np.complex128),
            dims=input_visibility.dims,
        )
        modify_data_groups_xds(
            ms_xds,
            ms_data_group_out_name,
            ms_data_group_out,
            description=description,
        )

    vis_data = ms_xds[output_name].values
    uvw = np.ascontiguousarray(ms_xds[ms_data_group_in["uvw"]].values)
    frequency_coord = np.ascontiguousarray(ms_xds.frequency.values, dtype=np.float64)
    # Time mapping is not implemented: every visibility time samples plane 0.
    time_map = np.zeros(ms_xds.sizes["time"], dtype=np.int64)
    pol_map = np.arange(n_pol, dtype=np.int64)

    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )

    n_uv = padded_grid_size([img_xds.sizes["l"], img_xds.sizes["m"]], fft_padding)
    delta_lm = img_xds.xr_img.get_lm_cell_size()

    from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (
        anti_alias_degrid,
    )

    if kernels is not None:
        from astroviper._kernels import resolve

        anti_alias_degrid = resolve(kernels, "grid", "anti_alias_degrid")

    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        anti_alias_kernel_arguments,
    )

    table, support, oversampling, interpolation = anti_alias_kernel_arguments(gcf_xds)
    anti_alias_degrid(
        grid,
        vis_data,
        uvw,
        frequency_coord,
        frequency_map,
        time_map,
        pol_map,
        table,
        n_uv,
        delta_lm,
        support=support,
        oversampling=oversampling,
        interpolation=interpolation,
        processing_function_threads=processing_function_threads,
    )
