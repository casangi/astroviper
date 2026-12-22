import copy

import numpy as np
import xarray as xr

from astroviper.processing_functions.imaging.gridders.mosaic_grid import mosaic_grid_jit
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)
from astroviper.utils.param_docs import shares_param_docs


def add_visibility_grid_mosaic(
    ms_xds: xr.Dataset,
    gcf_xds: xr.Dataset,
    img_xds: xr.Dataset,
    ms_data_group_in_name: str = "base",
    image_data_group_in_name: str = "mosaic",
    image_data_group_out_name: str = "mosaic",
    image_data_group_out_modified: dict | None = None,
    overwrite: bool = True,
    fft_padding: float = 1.2,
    *,
    frequency_map: np.ndarray,
    n_frequency_planes: int,
):
    """Grid correlated visibilities for a mosaic observation into an image dataset.

    Reads correlated visibility data and imaging weights from ``ms_xds``, grids
    them onto the UV plane using a direction-dependent convolution function
    (GCF), and accumulates the result into ``img_xds``.  The gridded
    visibilities and their normalization (sum of weights) are stored as new
    data variables in ``img_xds``, and a corresponding output data group is
    registered via
    :func:`~astroviper.utils.data_group_tools.modify_data_groups_xds`.

    This function is designed to be called once per measurement set in a
    mosaic loop; the grid arrays in ``img_xds`` are accumulated in place so
    that repeated calls sum contributions from multiple MSes.

    Parameters
    ----------
    ms_xds : xr.Dataset
        Measurement set dataset.  Must contain the data variables referenced
        by ``ms_data_group_in_name`` (``correlated_data``, ``uvw``,
        ``weight_imaging``) and a ``frequency`` coordinate.
    gcf_xds : xr.Dataset
        Gridding convolution function dataset.  Must contain
        ``CF_BASELINE_MAP``, ``CF_CHAN_MAP``, ``CF_POL_MAP``, ``CONV_KERNEL``,
        ``SUPPORT``, and ``PHASE_GRADIENT`` data variables, as well as an
        ``oversampling`` attribute.
    img_xds : xr.Dataset
        Image dataset that accumulates the gridded visibilities.  The arrays
        named by ``image_data_group_out_modified`` are created on the first call
        (if absent) and accumulated on subsequent calls.  Cell size and image
        dimensions are read directly from ``img_xds`` via
        ``img_xds.xr_img.get_lm_cell_size()`` and ``img_xds.sizes``.
    ms_data_group_in_name : str, default ``"base"``
        Key of the MS input data group in ``ms_xds.attrs["data_groups"]``.
        Must provide ``"correlated_data"``, ``"uvw"``, and ``"weight_imaging"``
        role keys.
    image_data_group_in_name : str, default ``"mosaic"``
        Key of the image input data group in ``img_xds.attrs["data_groups"]``.
        Typically set by a preceding call to
        :func:`~astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function.add_uv_sampling_grid_mosaic`.
    image_data_group_out_name : str, default ``"mosaic"``
        Key under which the output data group is registered in
        ``img_xds.attrs["data_groups"]``.
    image_data_group_out_modified : dict, default ``{"visibility": "VISIBILITY", "visibility_normalization": "VISIBILITY_NORMALIZATION"}``
        Mapping of role keys to the data-variable names written into
        ``img_xds``.  ``"visibility"`` stores the complex gridded visibilities
        and ``"visibility_normalization"`` stores the per-channel,
        per-polarization sum of imaging weights.
    overwrite : bool, default ``True``
        If ``True``, an existing output data group or output data variables
        are silently overwritten.  Defaults to ``True`` because this function
        is typically called in a loop that accumulates into the same arrays.
    fft_padding : float, default ``1.2``
        Padding factor applied to the image size when computing the UV-grid
        dimensions: ``n_uv = fft_padding * [img_xds.sizes["l"], img_xds.sizes["m"]]``.
        Values greater than ``1.0`` reduce aliasing from the FFT.
    frequency_map : numpy.ndarray
        Integer image channel of every channel: ``numpy.arange`` of the
        channels gives each its own image channel, all zeros (with
        ``n_frequency_planes`` 1) collapses them onto one image channel.
    n_frequency_planes : int
        Number of image channels of the arrays created on the first call.

    Returns
    -------
    None
        Modifies ``img_xds`` in place (data variables and ``data_groups``
        attribute); no return value.

    See Also
    --------
    add_visibility_grid_single_field : Non-mosaic (anti-aliasing gridder) variant.
    mosaic_grid_jit : Mosaic gridding kernel (pure Python; currently unmaintained).
    """
    if image_data_group_out_modified is None:
        image_data_group_out_modified = {
            "visibility": "VISIBILITY",
            "visibility_normalization": "VISIBILITY_NORMALIZATION",
        }
    _image_data_group_out_modified = copy.deepcopy(image_data_group_out_modified)

    # Read the MS input data group directly; the MS is read-only here.
    ms_data_group_in = ms_xds.attrs["data_groups"][ms_data_group_in_name]

    # Resolve the image input and output data groups, guarding against
    # accidental overwrites according to the overwrite flag.
    _, image_data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified=_image_data_group_out_modified,
        overwrite=overwrite,
    )

    n_imag_pol = img_xds.sizes["polarization"]
    pol_map = (np.arange(0, n_imag_pol)).astype(int)

    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )

    n_uv = padded_grid_size([img_xds.sizes["l"], img_xds.sizes["m"]], fft_padding)
    delta_lm = img_xds.xr_img.get_lm_cell_size()
    oversampling = gcf_xds.attrs["oversampling"]

    # Initialise output arrays on the first call; subsequent calls accumulate.
    if image_data_group_out["visibility"] not in img_xds:
        img_xds[image_data_group_out["visibility"]] = xr.DataArray(
            np.zeros(
                (n_frequency_planes, n_imag_pol, n_uv[0], n_uv[1]), dtype=np.complex128
            ),
            dims=["frequency", "polarization", "u", "v"],
        )
        img_xds[image_data_group_out["visibility_normalization"]] = xr.DataArray(
            np.zeros((n_frequency_planes, n_imag_pol), dtype=np.double),
            dims=["frequency", "polarization"],
        )

    grid = img_xds[image_data_group_out["visibility"]].values
    sum_weight = img_xds[image_data_group_out["visibility_normalization"]].values

    vis_data = ms_xds[ms_data_group_in["correlated_data"]].values
    uvw = ms_xds[ms_data_group_in["uvw"]].values
    freq_chan = ms_xds.frequency.values
    imaging_weight = ms_xds[ms_data_group_in["weight_imaging"]].values

    do_psf = False

    cf_baseline_map = gcf_xds["CF_BASELINE_MAP"].values
    cf_chan_map = gcf_xds["CF_CHAN_MAP"].values
    cf_pol_map = gcf_xds["CF_POL_MAP"].values
    conv_kernel = gcf_xds["CONV_KERNEL"].values
    weight_support = gcf_xds["SUPPORT"].values
    phase_gradient = gcf_xds["PHASE_GRADIENT"].values

    mosaic_grid_jit(
        grid,
        sum_weight,
        do_psf,
        vis_data,
        uvw,
        freq_chan,
        frequency_map,
        pol_map,
        cf_baseline_map,
        cf_chan_map,
        cf_pol_map,
        imaging_weight,
        conv_kernel,
        n_uv,
        delta_lm,
        weight_support,
        oversampling,
        phase_gradient,
    )

    modify_data_groups_xds(
        img_xds,
        image_data_group_out_name,
        image_data_group_out,
        description="Added gridded visibilities to img_xds with add_visibility_grid_mosaic.",
    )


def add_visibility_grid_single_field(
    ms_xds: xr.Dataset,
    gcf_xds: xr.Dataset,
    img_xds: xr.Dataset,
    ms_data_group_in_name: str = "base",
    image_data_group_in_name: str = "residual",
    image_data_group_out_name: str = "residual",
    image_data_group_out_modified: dict | None = None,
    overwrite: bool = True,
    fft_padding: float = 1.2,
    processing_function_threads: int = 1,
    complex_dtype=None,
    gridder: str = "anti_alias",
    *,
    frequency_map: np.ndarray,
    n_frequency_planes: int,
    kernels: str | dict | None = None,
):
    """Grid correlated visibilities for a single-field observation into an image dataset.

    Reads correlated visibility data and imaging weights from ``ms_xds``, grids
    them onto the UV plane using a separable 1-D convolutional gridding kernel
    (``gcf_xds``), and accumulates the result into ``img_xds``.  The gridded
    visibilities and their normalization (sum of weights) are stored as new
    data variables in ``img_xds``, and a corresponding output data group is
    registered via
    :func:`~astroviper.utils.data_group_tools.modify_data_groups_xds`.

    This function is the non-mosaic counterpart of
    :func:`add_visibility_grid_mosaic`.  By default it uses the separable anti-aliasing gridder (the C++ ``anti_alias_grid`` kernel, the
    standard gridder in CASA) rather than the direction-dependent mosaic
    gridder, so ``gcf_xds`` needs only the anti-alias term.

    Parameters
    ----------
    ms_xds : xr.Dataset
        Measurement set dataset.  Must contain the data variables referenced
        by ``ms_data_group_in_name`` (``correlated_data``, ``uvw``,
        ``weight_imaging``) and a ``frequency`` coordinate.
    gcf_xds : xr.Dataset
        The ``gcf_xds`` of the gridding kernel, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare table of CASA's prolate spheroidal kernel of support 7;
        its table, support and oversampling go to the C++
        ``anti_alias_grid`` kernel.
    img_xds : xr.Dataset
        Image dataset that accumulates the gridded visibilities.  The arrays
        named by ``image_data_group_out_modified`` are created on the first call
        (if absent) and accumulated on subsequent calls.  Cell size and image
        dimensions are read directly from ``img_xds`` via
        ``img_xds.xr_img.get_lm_cell_size()`` and ``img_xds.sizes``.
    ms_data_group_in_name : str, default ``"base"``
        Key of the MS input data group in ``ms_xds.attrs["data_groups"]``.
        Must provide ``"correlated_data"``, ``"uvw"``, and ``"weight_imaging"``
        role keys.
    image_data_group_in_name : str, default ``"residual"``
        Key of the image input data group in ``img_xds.attrs["data_groups"]``,
        created by
        :func:`~astroviper.processing_functions.imaging.imaging_setup.imaging_setup.imaging_setup_single_field`.
    image_data_group_out_name : str, default ``"residual"``
        Key under which the output data group is registered in
        ``img_xds.attrs["data_groups"]``.
    image_data_group_out_modified : dict, default the ``grid_roles`` of the gridder
        Mapping of role keys to the data-variable names written into
        ``img_xds``.  ``"visibility"`` stores the complex gridded visibilities
        and ``"visibility_normalization"`` stores the per-channel,
        per-polarization sum of imaging weights (``"direct_fourier_transform"``
        accumulates into the role ``"sky"`` in place of ``"visibility"``).
    overwrite : bool, default ``True``
        If ``True``, an existing output data group or output data variables
        are silently overwritten.  Defaults to ``True`` because this function
        is typically called in a loop that accumulates into the same arrays.
    fft_padding : float, default ``1.2``
        Padding factor applied to the image size when computing the UV-grid
        dimensions: ``n_uv = fft_padding * [img_xds.sizes["l"], img_xds.sizes["m"]]``.
        Values greater than ``1.0`` reduce aliasing from the FFT.
    processing_function_threads : int, default ``1``
        Threads handed to the C++ gridding kernel.
    complex_dtype : numpy.dtype, optional
        Complex precision of the gridded visibilities (``complex64`` for a
        single-precision image, ``complex128`` otherwise).  Defaults to
        ``numpy.complex128``.
    gridder : str, default ``"anti_alias"``
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` or ``"direct_fourier_transform"``, which uses neither
        ``gcf_xds`` nor ``fft_padding``.
    frequency_map : numpy.ndarray
        Integer image channel of every channel of ``ms_xds``: for a cube the
        map of
        :func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.get_frequency_map`;
        all zeros (with ``n_frequency_planes`` 1) collapses the channels onto
        one image channel.
    n_frequency_planes : int
        Number of image channels of the arrays created on the first call.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    None
        Modifies ``img_xds`` in place (data variables and ``data_groups``
        attribute); no return value.

    Raises
    ------
    ValueError
        If the image and the measurement set have different numbers of
        polarizations, or if ``frequency_map`` does not give every channel
        of ``ms_xds`` an image channel of the grid.
    RuntimeError
        With ``gridder="direct_fourier_transform"``, from the kernel, if an
        image pixel lies beyond ``l**2 + m**2 < 1``.

    See Also
    --------
    add_visibility_grid_mosaic : Mosaic (direction-dependent GCF) variant.
    astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp.anti_alias_grid :
        C++ separable anti-aliasing gridder.
    """
    add_grid_single_field(
        ms_xds,
        gcf_xds,
        img_xds,
        ms_data_group_in_name=ms_data_group_in_name,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
        frequency_map=frequency_map,
        n_frequency_planes=n_frequency_planes,
        fft_padding=fft_padding,
        processing_function_threads=processing_function_threads,
        complex_dtype=complex_dtype,
        gridder=gridder,
        uv_sampling=False,
        description="Added gridded visibilities to img_xds with add_visibility_grid_single_field.",
        kernels=kernels,
    )


@shares_param_docs
def add_grid_single_field(
    ms_xds,
    gcf_xds,
    img_xds,
    *,
    ms_data_group_in_name,
    image_data_group_in_name,
    image_data_group_out_name,
    image_data_group_out_modified,
    overwrite,
    frequency_map,
    n_frequency_planes,
    fft_padding,
    processing_function_threads,
    complex_dtype,
    gridder,
    uv_sampling,
    description,
    kernels: str | dict | None = None,
):
    """Grid the visibilities, or the weights, of one measurement set into ``img_xds``.

    The body of :func:`add_visibility_grid_single_field` and of
    :func:`~astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function.add_uv_sampling_grid_single_field`,
    whose other parameters it takes.

    Parameters
    ----------
    ms_xds : xarray.Dataset
        Measurement set, not modified. Its data group ``ms_data_group_in_name``
        provides the ``weight_imaging`` and ``uvw`` roles, and
        ``correlated_data`` when the visibilities are gridded, and its
        ``frequency`` coordinate.
    gcf_xds : xarray.Dataset
        The ``gcf_xds`` of the gridding kernel, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare table of CASA's prolate spheroidal kernel of support 7.
    img_xds : xarray.Dataset
        Image dataset that accumulates the grid, in place. The arrays of the
        output roles are created on the first call (if absent) and
        accumulated on later calls.
    ms_data_group_in_name : str
        Key of the measurement-set input data group in
        ``ms_xds.attrs["data_groups"]``.
    image_data_group_in_name : str
        Key of the image input data group in ``img_xds.attrs["data_groups"]``;
        the output data group takes its roles, with
        ``image_data_group_out_modified`` on top.
    image_data_group_out_name : str
        Key under which the output data group is registered in
        ``img_xds.attrs["data_groups"]``.
    image_data_group_out_modified : dict or None
        Mapping of role keys to the data-variable names written into
        ``img_xds``, for the gridder's two roles: the grid, then its
        normalization. ``None`` takes the gridder's ``grid_uv_sampling_roles``
        with ``uv_sampling``, else its ``grid_roles``. Not modified.
    overwrite : bool
        ``False`` refuses output data variables that ``img_xds`` already holds
        (:func:`~astroviper.utils.data_group_tools.create_data_groups_in_and_out`).
    frequency_map : numpy.ndarray
        Integer frequency plane of the grid of every channel of ``ms_xds``:
        for a cube the map of
        :func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.get_frequency_map`;
        all zeros (with ``n_frequency_planes`` 1) collapses the channels onto
        one plane.
    n_frequency_planes : int
        Number of frequency planes of the grid.
    fft_padding : float
        Padding factor of the uv grid, handed to the gridder's ``grid_layout``
        and its ``grid`` or ``grid_uv_sampling``.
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
    complex_dtype : numpy.dtype or None
        Complex precision handed to the gridder's ``grid_layout`` for the created
        grid; ``None`` for ``numpy.complex128``.
    gridder : str
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"``, convolutional gridding with the kernel of ``gcf_xds``,
        or ``"direct_fourier_transform"``, which uses neither ``gcf_xds`` nor
        ``fft_padding``.
    uv_sampling : bool
        ``True`` grids the weights with the gridder's ``grid_uv_sampling``
        into the roles of its ``grid_uv_sampling_roles``, ``False`` the
        visibilities with its ``grid`` into those of its ``grid_roles``.
    description : str
        Description of the output data group, registered when the arrays
        are created.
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

    Raises
    ------
    ValueError
        If ``frequency_map`` does not have an integer dtype or does not give
        every channel of ``ms_xds`` a frequency plane of the grid, ``img_xds``
        then being unchanged; or if ``img_xds`` holds arrays of another layout.
    """
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        checked_frequency_map,
    )

    ms_data_group_in = ms_xds.attrs["data_groups"][ms_data_group_in_name]
    weight_imaging = ms_xds[ms_data_group_in["weight_imaging"]].values
    frequency_map = checked_frequency_map(
        frequency_map, ms_xds.sizes["frequency"], n_frequency_planes
    )
    grid, normalization = accumulation_arrays(
        img_xds,
        gridder,
        uv_sampling=uv_sampling,
        plane_dim="frequency",
        n_planes=n_frequency_planes,
        n_polarizations=ms_xds.sizes["polarization"],
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
        fft_padding=fft_padding,
        complex_dtype=complex_dtype,
        description=description,
    )

    grid_method = (
        GRIDDERS[gridder].grid_uv_sampling if uv_sampling else GRIDDERS[gridder].grid
    )
    grid_method(
        ms_xds,
        img_xds,
        gcf_xds,
        weights=weight_imaging,
        frequency_map=frequency_map,
        grid=grid,
        normalization=normalization,
        ms_data_group_in_name=ms_data_group_in_name,
        fft_padding=fft_padding,
        processing_function_threads=processing_function_threads,
        kernels=kernels,
    )


def delete_accumulated_grid(img_xds, gridder, image_data_group_name, *, uv_sampling):
    """Delete the array that an earlier call accumulated, if there is one.

    A gridder adds to the array that is in ``img_xds``.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset, changed in place.
    gridder : str
        Registry name of the gridder.
    image_data_group_name : str
        Image data group of the array.
    uv_sampling : bool
        ``True`` for the array of the weights, ``False`` for that of the
        visibilities.
    """
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )

    roles = (
        GRIDDERS[gridder].grid_uv_sampling_roles
        if uv_sampling
        else GRIDDERS[gridder].grid_roles
    )
    grid_role = next(iter(roles))
    data_group = img_xds.attrs["data_groups"].get(image_data_group_name, {})
    grid_name = data_group.get(grid_role, roles[grid_role])
    if grid_name in img_xds:
        img_xds.xr_img.delete_data_variables(variables=[grid_name])


def grid_processing_set(ps_xdt, add_grid):
    """Grid every measurement set of a processing set, without autocorrelations.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Processing set. Changed in place: the autocorrelations are dropped.
    add_grid : callable
        Called with each measurement set.

    Returns
    -------
    T_vis_mask, T_grid : float
        Seconds of the autocorrelations and of ``add_grid``.
    """
    import time

    from astroviper.processing_functions.imaging.utils import drop_auto_correlations

    T_vis_mask = T_grid = 0.0
    for ms_xdt in ps_xdt.values():
        start = time.time()
        drop_auto_correlations(ms_xdt)
        T_vis_mask += time.time() - start
        start = time.time()
        add_grid(ms_xdt)
        T_grid += time.time() - start
    return T_vis_mask, T_grid


def accumulation_arrays(
    img_xds,
    gridder,
    *,
    uv_sampling,
    plane_dim,
    n_planes,
    n_polarizations,
    image_data_group_in_name,
    image_data_group_out_name,
    image_data_group_out_modified,
    overwrite,
    fft_padding,
    complex_dtype,
    description,
):
    """The arrays of ``img_xds`` that a gridder accumulates into.

    The first call creates them, zero, in ``img_xds`` and registers the output
    data group; the next calls return the same arrays, so that the measurement
    sets of a processing set accumulate.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset. Changed in place by the first call.
    gridder : str
        Registry name of the gridder, which gives the layout of the grid
        (:meth:`~astroviper.processing_functions.imaging.gridders.gridder_base.Gridder.grid_layout`).
    uv_sampling : bool
        ``True`` for the roles of the gridder's ``grid_uv_sampling_roles``,
        ``False`` for those of its ``grid_roles``.
    plane_dim : str
        The plane dimension: ``"frequency"``, ``"taylor_term"`` or
        ``"psf_taylor_order"``.
    n_planes : int
        Number of planes.
    n_polarizations : int
        Number of polarizations.
    image_data_group_in_name, image_data_group_out_name : str
        The image data groups, as for :func:`add_grid_single_field`.
    image_data_group_out_modified : dict or None
        Data-variable names of the two roles; ``None`` takes the gridder's.
    overwrite : bool
        ``False`` refuses output data variables that ``img_xds`` already holds.
    fft_padding : float or None
        Padding factor of the uv grid.
    complex_dtype : numpy.dtype or None
        Complex precision of the grid; ``None`` for ``numpy.complex128``.
    description : str
        Description of the output data group.

    Returns
    -------
    grid : numpy.ndarray
        The grid, ``(time, plane, polarization)`` followed by the gridder's
        two spatial dimensions.
    normalization : numpy.ndarray
        float64 array ``(time, plane, polarization)``.

    Raises
    ------
    ValueError
        If ``img_xds`` holds arrays of another layout.
    """
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )

    roles = (
        GRIDDERS[gridder].grid_uv_sampling_roles
        if uv_sampling
        else GRIDDERS[gridder].grid_roles
    )
    grid_role, normalization_role = roles
    _, image_data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified=dict(
            roles
            if image_data_group_out_modified is None
            else image_data_group_out_modified
        ),
        overwrite=overwrite,
    )
    grid_name = image_data_group_out[grid_role]
    normalization_name = image_data_group_out[normalization_role]

    # Every visibility time is gridded onto one image time.
    leading_shape = (1, n_planes, n_polarizations)
    leading_dims = ("time", plane_dim, "polarization")
    shape, dtype, spatial_dims, variable_type = GRIDDERS[gridder].grid_layout(
        img_xds,
        leading_shape,
        uv_sampling=uv_sampling,
        fft_padding=fft_padding,
        complex_dtype=np.complex128 if complex_dtype is None else complex_dtype,
    )
    dims = (*leading_dims, *spatial_dims)
    if grid_name not in img_xds:
        if plane_dim not in img_xds.coords and plane_dim != "frequency":
            img_xds.coords[plane_dim] = np.arange(n_planes, dtype=np.int64)
        attrs = {} if variable_type is None else {"type": variable_type}
        img_xds[grid_name] = (dims, np.zeros(shape, dtype=dtype), attrs)
        img_xds[normalization_name] = (
            leading_dims,
            np.zeros(leading_shape, dtype=np.float64),
        )
        modify_data_groups_xds(
            img_xds,
            image_data_group_out_name,
            image_data_group_out,
            description=description,
        )
    grid = img_xds[grid_name]
    normalization = img_xds[normalization_name]
    if (grid.dims, grid.shape) != (dims, shape) or (
        normalization.dims,
        normalization.shape,
    ) != (leading_dims, leading_shape):
        raise ValueError(
            f"img_xds holds {grid_name} {dict(grid.sizes)} and {normalization_name} "
            f"{dict(normalization.sizes)}; the gridder {gridder!r} needs "
            f"{dict(zip(dims, shape, strict=True))} with a normalization of its "
            "first three dimensions."
        )
    return grid.values, normalization.values


def add_taylor_grid_single_field(
    ms_xds,
    gcf_xds,
    img_xds,
    *,
    plane_dim,
    n_planes,
    reference_frequency,
    ms_data_group_in_name,
    image_data_group_in_name,
    image_data_group_out_name,
    image_data_group_out_modified,
    overwrite,
    fft_padding,
    processing_function_threads,
    complex_dtype,
    gridder,
    uv_sampling,
    description,
    kernels: str | dict | None = None,
):
    """Grid one measurement set with the weights of every Taylor term into ``img_xds``.

    The body of :func:`add_visibility_grid_continuum_single_field` and of
    :func:`~astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function.add_uv_sampling_grid_continuum_single_field`.
    Plane ``t`` accumulates every channel with the imaging weights times
    ``((frequency - reference_frequency) / reference_frequency) ** t``. The
    normalization of every plane is that of plane 0, the sum of the imaging
    weights: the sum of an odd term has both signs and can be near zero.

    Parameters
    ----------
    ms_xds, gcf_xds, img_xds
        As for :func:`add_grid_single_field`; ``img_xds`` is changed in place.
    plane_dim : {"taylor_term", "psf_taylor_order"}
        The plane dimension.
    n_planes : int
        Number of Taylor planes.
    reference_frequency : float
        Reference frequency of the Taylor terms in Hz.
    ms_data_group_in_name, image_data_group_in_name, image_data_group_out_name, image_data_group_out_modified, overwrite, fft_padding, processing_function_threads, complex_dtype, gridder, uv_sampling, description
        As for :func:`add_grid_single_field`.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the imaging weights are not ``(time, baseline, frequency,
        polarization)`` of the channels of ``ms_xds``, or ``img_xds`` holds
        arrays of another layout.
    """
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )

    ms_data_group_in = ms_xds.attrs["data_groups"][ms_data_group_in_name]
    weight_imaging = np.ascontiguousarray(
        ms_xds[ms_data_group_in["weight_imaging"]].values, dtype=np.float64
    )
    frequency = np.asarray(ms_xds.frequency.values, dtype=np.float64)
    if weight_imaging.ndim != 4 or weight_imaging.shape[2:3] != frequency.shape:
        raise ValueError(
            "The imaging weights must have dimensions (time, baseline, frequency, "
            f"polarization) with the {frequency.size} channels of the measurement "
            f"set; received shape {weight_imaging.shape}."
        )
    grid, normalization = accumulation_arrays(
        img_xds,
        gridder,
        uv_sampling=uv_sampling,
        plane_dim=plane_dim,
        n_planes=n_planes,
        n_polarizations=weight_imaging.shape[3],
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
        fft_padding=fft_padding,
        complex_dtype=complex_dtype,
        description=description,
    )

    grid_method = (
        GRIDDERS[gridder].grid_uv_sampling if uv_sampling else GRIDDERS[gridder].grid
    )
    offset = (frequency - reference_frequency) / reference_frequency
    # Every channel goes to the one plane of the view of its Taylor term.
    frequency_map = np.zeros(frequency.size, dtype=np.int64)
    taylor_weight = np.empty_like(weight_imaging) if n_planes > 1 else None
    for taylor_term in range(n_planes):
        if taylor_term == 0:
            weights = weight_imaging
        else:
            weights = np.multiply(
                weight_imaging, (offset**taylor_term)[:, None], out=taylor_weight
            )
        plane_normalization = np.zeros_like(normalization[:, :1])
        grid_method(
            ms_xds,
            img_xds,
            gcf_xds,
            weights=weights,
            frequency_map=frequency_map,
            grid=grid[:, taylor_term : taylor_term + 1],
            normalization=plane_normalization,
            ms_data_group_in_name=ms_data_group_in_name,
            fft_padding=fft_padding,
            processing_function_threads=processing_function_threads,
            kernels=kernels,
        )
        if taylor_term == 0:
            normalization += plane_normalization


def add_visibility_grid_continuum_single_field(
    ms_xds: xr.Dataset,
    gcf_xds: xr.Dataset,
    img_xds: xr.Dataset,
    n_taylor_terms: int,
    reference_frequency: float,
    ms_data_group_in_name: str = "base",
    image_data_group_in_name: str = "residual",
    image_data_group_out_name: str = "residual",
    image_data_group_out_modified: dict | None = None,
    overwrite: bool = True,
    fft_padding: float = 1.2,
    processing_function_threads: int = 1,
    complex_dtype=None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    gridder: str = "anti_alias",
):
    """Grid visibilities into MT-MFS residual Taylor uv grids.

    For each Taylor order ``t`` this function grids the visibility data using
    the effective imaging weight

    ``weight_imaging * x**t``

    where

    ``x = (frequency - reference_frequency) / reference_frequency``.

    The generated arrays have dimensions

    ``VISIBILITY(time, taylor_term, polarization, u, v)``

    and

    ``VISIBILITY_NORMALIZATION(time, taylor_term, polarization)``.

    Repeated calls accumulate contributions from multiple measurement sets into
    the same image dataset.

    Parameters
    ----------
    ms_xds : xr.Dataset
        Measurement-set dataset containing correlated data, UVW coordinates,
        imaging weights, and a frequency coordinate.
    gcf_xds : xr.Dataset
        The ``gcf_xds`` of the gridding kernel, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare table of CASA's prolate spheroidal kernel of support 7;
        its table, support and oversampling go to the C++
        ``anti_alias_grid`` kernel.
    img_xds : xr.Dataset
        Image dataset that receives the Taylor uv grids.
    n_taylor_terms : int
        Number of residual Taylor terms.
    reference_frequency : float
        Common MT-MFS reference frequency in Hz.
    ms_data_group_in_name : str, optional
        Input measurement-set data group.
    image_data_group_in_name : str, optional
        Existing image data group used as the input group.
    image_data_group_out_name : str, optional
        Image data group under which the Taylor grids are registered.
    image_data_group_out_modified : dict, optional
        Output role-to-variable mapping. Default the ``grid_roles`` of the
        gridder.
    overwrite : bool, optional
        Passed to the data-group helper.
    fft_padding : float, optional
        FFT padding factor.
    processing_function_threads : int, optional
        Number of threads used by the C++ gridder.
    complex_dtype : numpy dtype, optional
        Complex precision of the visibility grid.

    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    input_checked : bool, optional
        Skip shared configuration checks after validation by an upper layer.
        Existing data/product checks always run.
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default) or ``"direct_fourier_transform"``,
        which accumulates into the residual Taylor images themselves and uses
        neither ``gcf_xds`` nor ``fft_padding``.

    Returns
    -------
    None
        ``img_xds`` is modified in place.

    Raises
    ------
    ValueError
        As :func:`~astroviper.processing_functions.imaging.residual_update.make_visibility_grid.add_visibility_grid_single_field`.
    RuntimeError
        As :func:`~astroviper.processing_functions.imaging.residual_update.make_visibility_grid.add_visibility_grid_single_field`.
    """

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    add_taylor_grid_single_field(
        ms_xds,
        gcf_xds,
        img_xds,
        plane_dim="taylor_term",
        n_planes=int(n_taylor_terms),
        reference_frequency=float(reference_frequency),
        ms_data_group_in_name=ms_data_group_in_name,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
        fft_padding=fft_padding,
        processing_function_threads=processing_function_threads,
        complex_dtype=complex_dtype,
        gridder=gridder,
        uv_sampling=False,
        description=(
            "Added Taylor-weighted gridded visibilities to img_xds "
            "with add_visibility_grid_continuum_single_field."
        ),
        kernels=kernels,
    )


def get_visibility_grid_single_field(
    ms_xds: xr.Dataset,
    gcf_xds: xr.Dataset,
    img_xds: xr.Dataset,
    ms_data_group_in_name: str = "base",
    ms_data_group_out_name: str = "model",
    ms_data_group_out_modified: dict | None = None,
    image_data_group_in_name: str = "model",
    overwrite: bool = True,
    fft_padding: float = 1.2,
    processing_function_threads: int = 1,
    gridder: str = "anti_alias",
    *,
    frequency_map: np.ndarray,
    kernels: str | dict | None = None,
):
    """Degrid a UV-domain model onto measurement-set visibility coordinates.

    Samples a model UV grid stored in ``img_xds`` at each visibility's
    ``(u, v)`` coordinate using a separable 1-D convolutional gridding kernel
    (``gcf_xds``), and writes the resulting predicted visibilities into
    ``ms_xds`` under the data variable named by
    ``ms_data_group_out_modified["correlated_data"]`` (default
    ``"VISIBILITY_MODEL"``).  A corresponding output data group is registered
    on ``ms_xds`` via
    :func:`~astroviper.utils.data_group_tools.modify_data_groups_xds`.

    This function is the inverse of
    :func:`~astroviper.processing_functions.imaging.residual_update.make_visibility_grid.add_visibility_grid_single_field`:
    it predicts visibilities *from* a UV-plane model rather than gridding
    observed visibilities onto a UV plane.  It uses the separable C++ anti-aliasing degridder (the standard gridder in CASA), so its ``gcf_xds``
    needs only the anti-alias term. Cube and continuum callers share that numerical
    primitive without sharing their spectral-model preparation APIs.

    Parameters
    ----------
    ms_xds : xr.Dataset
        Measurement set dataset.  Must contain the data variables referenced
        by ``ms_data_group_in_name`` (``correlated_data`` and ``uvw``) and a
        ``frequency`` coordinate.  On the first call the output visibility
        data variable is created on ``ms_xds`` as a ``complex128`` array shaped
        like the input ``correlated_data``.
    gcf_xds : xr.Dataset
        The ``gcf_xds`` of the gridding kernel, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare table of CASA's prolate spheroidal kernel of support 7.
    img_xds : xr.Dataset
        Image dataset holding the model UV grid.  Must expose an image data
        group under ``image_data_group_in_name`` whose ``"visibility"`` role
        names a data variable shaped ``(time, frequency, polarization, u, v)``,
        the same ``(u, v)`` axis order used by the C++
        ``anti_alias_grid`` kernel (the role is the ``degrid_role`` of the
        gridder: ``"sky"``, a model image ``(time, frequency, polarization,
        l, m)``, for ``"direct_fourier_transform"``).
        Cell size and image dimensions are read directly from ``img_xds`` via
        ``img_xds.xr_img.get_lm_cell_size()`` and ``img_xds.sizes``.
    ms_data_group_in_name : str, default ``"base"``
        Key of the MS input data group in ``ms_xds.attrs["data_groups"]``.
        Must provide the ``"correlated_data"`` and ``"uvw"`` role keys.
    ms_data_group_out_name : str, default ``"model"``
        Key under which the output data group is registered in
        ``ms_xds.attrs["data_groups"]``.
    ms_data_group_out_modified : dict, default ``{"correlated_data": "VISIBILITY_MODEL"}``
        Mapping of role keys to the data-variable names written into
        ``ms_xds``.  ``"correlated_data"`` stores the complex predicted
        visibilities.
    image_data_group_in_name : str, default ``"model"``
        Key of the image input data group in ``img_xds.attrs["data_groups"]``
        whose ``"visibility"`` role names the model UV grid.
    overwrite : bool, default ``True``
        If ``True``, an existing output data group or output data variable is
        silently overwritten.  Defaults to ``True`` because this function is
        typically called once per imaging cycle.
    fft_padding : float, default ``1.2``
        Padding factor applied to the image size when computing the UV-grid
        dimensions.
    processing_function_threads : int, default ``1``
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels.
    gridder : str, default ``"anti_alias"``
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` or ``"direct_fourier_transform"``, which uses neither
        ``gcf_xds`` nor ``fft_padding``.
    frequency_map : numpy.ndarray
        Integer image channel of the model of every channel of ``ms_xds``:
        for a cube the map of
        :func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.get_frequency_map`;
        all zeros samples image channel 0 for every channel.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    None
        Modifies ``ms_xds`` in place (output data variable and ``data_groups``
        attribute); no return value.

    Raises
    ------
    ValueError
        If the grid's polarization axis does not match ``ms_xds``, or if
        ``frequency_map`` does not have an integer dtype or does not give
        every channel of ``ms_xds`` an image channel of the model.

    Notes
    -----
    - Flags must be applied by the caller before invoking this function.  The
      underlying degridder has no flag argument and only skips samples whose
      ``vis_data`` value is ``NaN``. Newly
      allocated output arrays are zero-initialised (not ``NaN``), so every
      visibility whose ``uvw`` is finite and whose support falls inside the
      grid will receive a prediction.
    - Time mapping is not currently implemented: every visibility time index
      is mapped to image time index 0.
    - The C++ degridder runs one thread for a ``processing_function_threads``
      below 1, as for ``1`` (serial).

    See Also
    --------
    astroviper.processing_functions.imaging.residual_update.make_visibility_grid.add_visibility_grid_single_field :
        Forward (gridding) counterpart.
    degrid_visibility_grid_single_field :
        Shared anti-aliasing gridder numerical primitive.
    """
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )

    if ms_data_group_out_modified is None:
        ms_data_group_out_modified = {
            "correlated_data": "VISIBILITY_MODEL",
        }
    model_name = img_xds.attrs["data_groups"][image_data_group_in_name][
        GRIDDERS[gridder].degrid_role
    ]
    model = img_xds[model_name].transpose(
        "time", "frequency", "polarization", *GRIDDERS[gridder].degrid_dims
    )

    GRIDDERS[gridder].degrid(
        ms_xds,
        img_xds,
        gcf_xds,
        model.values,
        frequency_map,
        ms_data_group_in_name=ms_data_group_in_name,
        ms_data_group_out_name=ms_data_group_out_name,
        ms_data_group_out_modified=ms_data_group_out_modified,
        overwrite=overwrite,
        fft_padding=fft_padding,
        processing_function_threads=processing_function_threads,
        description="Degridded visibilities from img_xds "
        + image_data_group_in_name
        + " to ms_xds "
        + ms_data_group_out_name
        + " with get_visibility_grid_single_field.",
        kernels=kernels,
    )
