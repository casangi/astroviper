import numpy as np
import xarray as xr

from astroviper.processing_functions.imaging.utils.stokes_planes import StokesPlanes
from astroviper.processing_functions.imaging.utils.taylor_planes import (
    taylor_variable,
)
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)
from astroviper.utils.param_docs import shares_param_docs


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
    fft_backend: str = "scipy",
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

    ``gridder`` names the gridder; the default is the separable anti-aliasing
    gridder (the C++ ``anti_alias_grid`` kernel, the standard gridder in CASA).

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
        per-polarization sum of imaging weights (all gridders but
        ``"anti_alias"`` accumulate into the role ``"sky"`` in place of
        ``"visibility"``).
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
        ``"anti_alias"``, ``"w_projection"``, ``"direct_fourier_transform"``,
        which uses neither ``gcf_xds`` nor ``fft_padding``, or, with the products
        of ``make_wide_field_products``, ``"aw_projection"`` or ``"a_projection"``.
    frequency_map : numpy.ndarray
        Integer image channel of every channel of ``ms_xds``: for a cube the
        map of
        :func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.get_frequency_map`;
        all zeros (with ``n_frequency_planes`` 1) collapses the channels onto
        one image channel.
    n_frequency_planes : int
        Number of image channels of the arrays created on the first call.
    fft_backend : str, optional
        FFT library (see :mod:`astroviper.processing_functions.fft`) of a gridder
        that makes its FFTs in ``grid``.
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
    astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp.anti_alias_grid :
        C++ separable anti-aliasing gridder.
    """
    add_grid_single_field(
        {"": ms_xds},
        gcf_xds,
        img_xds,
        ms_data_group_in_name=ms_data_group_in_name,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
        frequency_map={"": frequency_map},
        n_frequency_planes=n_frequency_planes,
        fft_padding=fft_padding,
        processing_function_threads=processing_function_threads,
        complex_dtype=complex_dtype,
        gridder=gridder,
        uv_sampling=False,
        fft_backend=fft_backend,
        kernels=kernels,
    )


@shares_param_docs
def add_grid_single_field(
    ps_xdt,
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
    to_stokes=False,
    stokes_weights=None,
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Grid the visibilities, or the weights, of measurement sets into ``img_xds``.

    The body of :func:`add_visibility_grid_single_field` and of
    :func:`~astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function.add_uv_sampling_grid_single_field`,
    whose other parameters it takes. The imagers call it with all measurement
    sets of an image, which a gridder with ``w`` layers takes together
    (:func:`~astroviper.processing_functions.imaging.gridders.measurement_sets.grid_measurement_sets`).

    Parameters
    ----------
    ps_xdt : mapping of str to xarray.DataTree or xarray.Dataset
        Measurement sets, not modified. The data group ``ms_data_group_in_name``
        of each provides the ``weight_imaging`` and ``uvw`` roles, and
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
        ``ms_xdt.attrs["data_groups"]``.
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
    frequency_map : mapping of str to numpy.ndarray
        ``{name: value}``, for each measurement set the integer frequency plane of
        the grid of every channel: for a cube the map of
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
    fft_backend : str, optional
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    complex_dtype : numpy.dtype or None
        Complex precision handed to the gridder's ``grid_layout`` for the created
        grid; ``None`` for ``numpy.complex128``.
    gridder : str
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"``, convolutional gridding with the kernel of ``gcf_xds``,
        ``"w_projection"``, which includes the w term,
        ``"direct_fourier_transform"``, which uses neither ``gcf_xds`` nor
        ``fft_padding``, or ``"aw_projection"`` or ``"a_projection"``, which give
        each visibility the beams of its antennas and need the products of
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`.
    to_stokes : bool, optional
        Whether the image gets Stokes planes, each correlation divided by its sum of
        weights. Only for a gridder with layers in w, all four correlations, and
        Measurement Sets with the same ones. The labels of ``img_xds`` do not change, and
        ``uv_to_image`` of the gridder must not follow. Default: ``False``.
    stokes_weights : numpy.ndarray, optional
        Multipliers of the correlations for ``to_stokes``, after division by the
        gridder normalization, shape ``(time, frequency, polarization)``. For sums
        of Taylor terms each multiplier is the sum of imaging weights.
    uv_sampling : bool
        ``True`` grids the weights with the gridder's ``grid_uv_sampling``
        into the roles of its ``grid_uv_sampling_roles``, ``False`` the
        visibilities with its ``grid`` into those of its ``grid_roles``.
    kernels : str, dict or None, optional
        Implementations of the compute kernels: the DFT prediction (``dft``),
        the DFT imaging (``dft_image``), the Hogbom and Asp model updates
        (``hogbom``, ``asp``), the uv <-> lm FFTs, and in the model update of
        a mosaic the subtraction of many components by FFTs (``fft``), the
        gridder (``grid``), the gridder with the beams of the antennas (``aw``), the
        gridders with w layers as a whole (``aw_image``, ``w_image``), the
        imaging-weight gridder (``weights``) and the visibilities
        of point sources with the beam of each antenna (``vis``). It does not
        choose the gridding convolution kernel (the table that ``grid``
        convolves with). ``None`` (default) calls the reference kernels, as
        without this parameter. A string selects implementations: an optional
        leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
        tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
        stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
        bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``, ``aw=fast``,
        ``aw_image=gpu``, ``w_image=gpu``,
        ``dft_image=fast``, ``dft_image=gpu``, ``vis=fast`` and ``vis=gpu``,
        which agree to rounding, and ``grid=fast`` and ``grid=gpu``, which give
        ``grid=ref1``'s bits on the calls they take; a call they decline (a
        float32 ``weight`` or a strided ``vis_data``, for example: see
        :mod:`astroviper._kernels.fast.grid`) runs the reference as given, on
        ``processing_function_threads`` threads. ``vis=gpu`` calculates in single
        precision only: where double precision is needed, as in the simulator, it
        runs ``vis=fast``.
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
        every channel a frequency plane of the grid, ``img_xds`` then being
        unchanged; or if ``img_xds`` holds arrays of another layout.
    """
    from astroviper.processing_functions.imaging.gridders.measurement_sets import (
        grid_measurement_sets,
    )
    from astroviper.processing_functions.imaging.utils.plane_mapping import (
        checked_plane_map,
        get_polarization_map,
        get_time_map,
    )

    if stokes_weights is not None:
        expected = (
            img_xds.sizes["time"],
            n_frequency_planes,
            img_xds.sizes["polarization"],
        )
        if not to_stokes or np.shape(stokes_weights) != expected:
            raise ValueError(
                f"stokes_weights needs to_stokes=True and shape {expected}, got "
                f"to_stokes={to_stokes} and shape {np.shape(stokes_weights)}."
            )
    weights, time_map, checked_map, polarization_map = {}, {}, {}, {}
    for name, ms_xdt in ps_xdt.items():
        data_group = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
        weights[name] = ms_xdt[data_group["weight_imaging"]].values
        time_map[name] = get_time_map(img_xds, ms_xdt)
        checked_map[name] = checked_plane_map(
            "frequency",
            frequency_map[name],
            ms_xdt.sizes["frequency"],
            n_frequency_planes,
        )
        polarization_map[name] = get_polarization_map(img_xds, ms_xdt)
    grid, normalization = accumulation_arrays(
        img_xds,
        gridder,
        uv_sampling=uv_sampling,
        plane_dim="frequency",
        n_planes=n_frequency_planes,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
        fft_padding=fft_padding,
        complex_dtype=complex_dtype,
        to_stokes=to_stokes,
        description=(
            "Added UV sampling grid to img_xds with add_uv_sampling_grid_single_field."
            if uv_sampling
            else "Added gridded visibilities to img_xds with "
            "add_visibility_grid_single_field."
        ),
    )
    if to_stokes:
        grid = StokesPlanes(
            grid,
            img_xds.polarization.values.tolist(),
            np.complex128 if complex_dtype is None else complex_dtype,
            stokes_weights=stokes_weights,
        )
    grid_measurement_sets(
        gridder,
        ps_xdt,
        img_xds,
        gcf_xds,
        weights,
        time_map,
        checked_map,
        polarization_map,
        grid,
        normalization,
        ms_data_group_in_name,
        fft_padding,
        processing_function_threads,
        uv_sampling=uv_sampling,
        fft_backend=fft_backend,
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
        Called with ``ps_xdt``.

    Returns
    -------
    T_vis_mask, T_grid : float
        Seconds of the autocorrelations and of ``add_grid``.
    """
    import time

    from astroviper.processing_functions.imaging.utils import drop_auto_correlations

    start = time.time()
    for ms_xdt in ps_xdt.values():
        drop_auto_correlations(ms_xdt)
    T_vis_mask = time.time() - start
    start = time.time()
    add_grid(ps_xdt)
    return T_vis_mask, time.time() - start


def accumulation_arrays(
    img_xds,
    gridder,
    *,
    uv_sampling,
    plane_dim,
    n_planes,
    image_data_group_in_name,
    image_data_group_out_name,
    image_data_group_out_modified,
    overwrite,
    fft_padding,
    complex_dtype,
    description,
    to_stokes=False,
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
    to_stokes : bool, optional
        Whether the grid is for Stokes planes, which are real.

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

    leading_shape = (img_xds.sizes["time"], n_planes, img_xds.sizes["polarization"])
    leading_dims = ("time", plane_dim, "polarization")
    shape, dtype, spatial_dims, variable_type = GRIDDERS[gridder].grid_layout(
        img_xds,
        leading_shape,
        uv_sampling=uv_sampling,
        fft_padding=fft_padding,
        complex_dtype=np.complex128 if complex_dtype is None else complex_dtype,
    )
    if to_stokes:
        dtype = np.empty(0, dtype).real.dtype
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
    ps_xdt,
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
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Grid measurement sets with the weights of every Taylor term into ``img_xds``.

    The body of :func:`add_visibility_grid_continuum_single_field` and of
    :func:`~astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function.add_uv_sampling_grid_continuum_single_field`.
    Plane ``t`` accumulates every channel with the imaging weights times
    ``((frequency - reference_frequency) / reference_frequency) ** t``. The
    normalization of every plane is that of plane 0, the sum of the imaging
    weights: the sum of an odd term has both signs and can be near zero.

    Parameters
    ----------
    ps_xdt, gcf_xds, img_xds
        As for :func:`add_grid_single_field`; ``img_xds`` is changed in place.
    plane_dim : {"taylor_term", "psf_taylor_order"}
        The plane dimension.
    n_planes : int
        Number of Taylor planes.
    reference_frequency : float
        Reference frequency of the Taylor terms in Hz.
    ms_data_group_in_name, image_data_group_in_name, image_data_group_out_name, image_data_group_out_modified, overwrite, fft_padding, processing_function_threads, fft_backend, complex_dtype, gridder, uv_sampling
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
        polarization)`` of the channels of their measurement set, or ``img_xds``
        holds arrays of another layout.
    """
    from astroviper.processing_functions.imaging.gridders.measurement_sets import (
        grid_measurement_sets,
    )
    from astroviper.processing_functions.imaging.utils.plane_mapping import (
        get_polarization_map,
        get_time_map,
    )

    weights, taylor_factor, time_map, frequency_map, polarization_map = (
        {} for _ in range(5)
    )
    for name, ms_xdt in ps_xdt.items():
        data_group = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
        weights[name] = ms_xdt[data_group["weight_imaging"]].values
        frequency = np.asarray(ms_xdt.frequency.values, dtype=np.float64)
        if weights[name].ndim != 4 or weights[name].shape[2:3] != frequency.shape:
            raise ValueError(
                "The imaging weights must have dimensions (time, baseline, frequency, "
                f"polarization) with the {frequency.size} channels of the measurement "
                f"set; received shape {weights[name].shape}."
            )
        offset = taylor_variable(frequency, reference_frequency)
        taylor_factor[name] = np.stack([offset**term for term in range(n_planes)])
        time_map[name] = get_time_map(img_xds, ms_xdt)
        # The image has one frequency.
        frequency_map[name] = np.zeros(frequency.size, dtype=np.int64)
        polarization_map[name] = get_polarization_map(img_xds, ms_xdt)
    grid, normalization = accumulation_arrays(
        img_xds,
        gridder,
        uv_sampling=uv_sampling,
        plane_dim=plane_dim,
        n_planes=n_planes,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
        fft_padding=fft_padding,
        complex_dtype=complex_dtype,
        description=(
            "Added MT-MFS Taylor-weighted UV-sampling grids with "
            "add_uv_sampling_grid_continuum_single_field."
            if uv_sampling
            else "Added Taylor-weighted gridded visibilities to img_xds "
            "with add_visibility_grid_continuum_single_field."
        ),
    )
    of_planes = np.zeros_like(normalization)
    grid_measurement_sets(
        gridder,
        ps_xdt,
        img_xds,
        gcf_xds,
        weights,
        time_map,
        frequency_map,
        polarization_map,
        grid,
        of_planes,
        ms_data_group_in_name,
        fft_padding,
        processing_function_threads,
        channel_factor=taylor_factor,
        uv_sampling=uv_sampling,
        fft_backend=fft_backend,
        kernels=kernels,
    )
    normalization += of_planes[:, :1]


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
    fft_backend: str = "scipy",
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

    fft_backend : str, optional
        FFT library (see :mod:`astroviper.processing_functions.fft`) of a gridder
        that makes its FFTs in ``grid``.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    input_checked : bool, optional
        Skip shared configuration checks after validation by an upper layer.
        Existing data/product checks always run.
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default), or ``"w_projection"`` or
        ``"direct_fourier_transform"``, which accumulate into the residual
        Taylor images themselves; the last uses neither ``gcf_xds`` nor
        ``fft_padding``.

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
        {"": ms_xds},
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
        fft_backend=fft_backend,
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
    fft_backend: str = "scipy",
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
        l, m)``, for all but ``"anti_alias"``).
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
        ``"anti_alias"``, ``"w_projection"``, ``"direct_fourier_transform"``,
        which uses neither ``gcf_xds`` nor ``fft_padding``, or, with the products
        of ``make_wide_field_products``, ``"aw_projection"`` or ``"a_projection"``.
    frequency_map : numpy.ndarray
        Integer image channel of the model of every channel of ``ms_xds``:
        for a cube the map of
        :func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.get_frequency_map`;
        all zeros samples image channel 0 for every channel.
    fft_backend : str, optional
        FFT library (see :mod:`astroviper.processing_functions.fft`) of a gridder
        that makes its FFTs in ``degrid``.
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
    degrid_single_field(
        {"": ms_xds},
        gcf_xds,
        img_xds,
        ms_data_group_in_name=ms_data_group_in_name,
        ms_data_group_out_name=ms_data_group_out_name,
        ms_data_group_out_modified=ms_data_group_out_modified,
        image_data_group_in_name=image_data_group_in_name,
        overwrite=overwrite,
        fft_padding=fft_padding,
        processing_function_threads=processing_function_threads,
        gridder=gridder,
        frequency_map={"": frequency_map},
        fft_backend=fft_backend,
        kernels=kernels,
    )


def degrid_single_field(
    ps_xdt,
    gcf_xds,
    img_xds,
    *,
    ms_data_group_in_name,
    ms_data_group_out_name,
    ms_data_group_out_modified,
    image_data_group_in_name,
    overwrite,
    fft_padding,
    processing_function_threads,
    gridder,
    frequency_map,
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Predict the visibilities of measurement sets from the model of an image.

    The body of :func:`get_visibility_grid_single_field`, whose other parameters
    it takes. The imagers call it with all measurement sets of an image, which a
    gridder with ``w`` layers takes together
    (:func:`~astroviper.processing_functions.imaging.gridders.measurement_sets.degrid_measurement_sets`).

    Parameters
    ----------
    ps_xdt : mapping of str to xarray.DataTree or xarray.Dataset
        Measurement sets, changed in place.
    frequency_map : mapping of str to numpy.ndarray
        ``{name: value}``, for each measurement set the image channel of every
        channel.
    gcf_xds, img_xds, ms_data_group_in_name, ms_data_group_out_name, ms_data_group_out_modified, image_data_group_in_name, overwrite, fft_padding, processing_function_threads, gridder, fft_backend
        As for :func:`get_visibility_grid_single_field`.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.gridders.measurement_sets import (
        degrid_measurement_sets,
    )
    from astroviper.processing_functions.imaging.utils.plane_mapping import (
        get_polarization_map,
        get_time_map,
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

    degrid_measurement_sets(
        gridder,
        ps_xdt,
        img_xds,
        gcf_xds,
        model.values,
        {name: get_time_map(img_xds, ms_xdt) for name, ms_xdt in ps_xdt.items()},
        frequency_map,
        {
            name: get_polarization_map(img_xds, ms_xdt)
            for name, ms_xdt in ps_xdt.items()
        },
        ms_data_group_in_name,
        ms_data_group_out_name,
        ms_data_group_out_modified,
        overwrite,
        fft_padding,
        processing_function_threads,
        description="Degridded visibilities from img_xds "
        + image_data_group_in_name
        + " to ms_xds "
        + ms_data_group_out_name
        + " with get_visibility_grid_single_field.",
        fft_backend=fft_backend,
        kernels=kernels,
    )
