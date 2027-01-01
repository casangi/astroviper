"""The interface of the gridders.

A gridder grids the visibilities of one measurement set, degrids model
visibilities from a model and transforms between the uv grid and the image.
The imaging modes stay with the callers: they choose the weights and the
plane maps, and own the arrays the gridder accumulates into.
"""

from abc import abstractmethod
from types import MappingProxyType

from astroviper.utils.interface import Interface
from astroviper.utils.param_docs import shares_param_docs


class Gridder(metaclass=Interface):
    """Base class of the gridders.

    An interface class (:class:`~astroviper.utils.interface.Interface`): the
    constants declare a gridder, and its static methods are called through
    the class. Here the methods raise ``NotImplementedError``.

    Attributes
    ----------
    name : str or None
        Registry key of the gridder.
    normalization : str or None
        What the image is divided by: ``"sum_of_weights"``, the
        normalization array that :meth:`grid` accumulates.
    gcf_terms : tuple of str
        The terms of ``gcf_xds`` the gridder applies.
    applies_w_term : bool
        Whether the transforms hold the w term of the measurement equation,
        ``exp(+-2 pi i w (n - 1))``.
    applies_beam : bool
        Whether :meth:`grid` multiplies the image of each visibility by a beam at
        the mean pointing of its two antennas (see the Notes).
    n_power : int
        Power of ``n = sqrt(1 - l**2 - m**2)`` in the image of a source: a source
        of flux density ``S`` has the value ``n**n_power S``.
    grid_roles : mapping of str to str
        The image data-group roles that :meth:`grid` writes, each with its
        default data-variable name: the accumulated array, then its
        normalization, ``"visibility_normalization"``. Read-only.
    grid_uv_sampling_roles : mapping of str to str
        The same for :meth:`grid_uv_sampling`, with the normalization
        ``"uv_sampling_normalization"``. Read-only.
    degrid_role : str or None
        The image data-group role of the model that :meth:`degrid` reads.
    degrid_dims : tuple of str
        The two spatial dimensions of that model.

    Notes
    -----
    The gridders form one family: each method has the signature and the
    return structure given here in every gridder, and the constants declare
    what differs. A gridder whose :attr:`degrid_role` is ``"visibility"``
    (``anti_alias``) accumulates into uv grids and transforms them; one
    whose :attr:`degrid_role` is ``"sky"`` (all others) accumulates into
    the images and degrids from them, with any FFTs it needs inside
    :meth:`grid`, :meth:`grid_uv_sampling` and :meth:`degrid`. The gridding kernel
    belongs to the gridder: :meth:`resolve_gridding_kernel_params` and
    :meth:`make_gcf_xds` return ``None`` for a gridder without one. The
    methods that change ``img_xds`` or ``ms_xds`` in place return ``None``.

    A gridder with :attr:`applies_beam` (``aw_projection``, ``a_projection``)
    needs ``beam_models``. The setup
    (:func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`)
    makes what :meth:`grid` and :meth:`degrid` read beside the data: ``gcf_xds``
    with ``ROUND_BEAM``, and the sub-dataset ``tangent_plane_geometry_xds`` of
    each Measurement Set. If ``"a_term"`` is one of its :attr:`gcf_terms`, then
    ``gcf_xds`` also has the table of
    :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term.make_aw_term`,
    and the key ``mueller_selection`` of its recipe, if it is not ``None``, puts the
    Jones matrices of the beam models into the table and into the weight matrix.
    The gridder turns the data into the axes of the tangent plane, so all
    correlations of a sample have one weight, and a sample without a weight in one
    of them is left out. Its normalization is the sum of the weights without the
    beam: the weight matrix of the image holds the beam.
    """

    name = None
    normalization = None
    gcf_terms = ()
    applies_w_term = False
    applies_beam = False
    n_power = 0
    grid_roles = MappingProxyType({})
    grid_uv_sampling_roles = MappingProxyType({})
    degrid_role = None
    degrid_dims = ()

    @staticmethod
    @abstractmethod
    def resolve_gridding_kernel_params(gridding_kernel_params):
        """The complete recipe of the gridding kernel.

        Parameters
        ----------
        gridding_kernel_params : dict or None
            The recipe; the keys that are not given take their defaults.

        Returns
        -------
        dict or None
            The recipe with every key; ``None`` for a gridder without a
            gridding kernel.

        Raises
        ------
        ValueError
            For a recipe that the gridder does not support: any recipe, for a
            gridder without a gridding kernel.
        """

    @staticmethod
    @abstractmethod
    def make_gcf_xds(gridding_kernel_params, fft_padding):
        """Make the gridding convolution functions that the gridder applies.

        Parameters
        ----------
        gridding_kernel_params : dict or None
            The recipe, as for :meth:`resolve_gridding_kernel_params`.
        fft_padding : float or None
            Padding factor of the uv grid; not read by a gridder without one.

        Returns
        -------
        xarray.Dataset or None
            The ``gcf_xds`` of the other methods, with the terms
            :attr:`gcf_terms`; ``None`` for a gridder without a gridding
            kernel. For a gridder with :attr:`applies_beam` only what does not
            depend on the data: the setup adds the beam.

        Raises
        ------
        ValueError
            For a recipe or a padding that the gridder does not support.
        """

    @staticmethod
    @abstractmethod
    def grid_layout(img_xds, leading_shape, uv_sampling, fft_padding, complex_dtype):
        """The layout of the array that :meth:`grid` or :meth:`grid_uv_sampling` accumulates into.

        The caller allocates the array, zero at the start, and the float64
        normalization array of the leading shape. In ``img_xds`` the array has
        its leading dimensions (time, plane, polarization) followed by the two
        spatial dimensions returned here, and the ``type`` attribute returned
        here if there is one.

        Parameters
        ----------
        img_xds : xarray.Dataset
            Image dataset; its ``l`` and ``m`` sizes are the image size.
        leading_shape : tuple of int
            Sizes of the leading dimensions (time, plane, polarization).
        uv_sampling : bool
            ``True`` for the array of :meth:`grid_uv_sampling`, ``False`` for
            that of :meth:`grid`.
        fft_padding : float
            Padding factor of the uv grid.
        complex_dtype : numpy.dtype
            Complex precision of the image (``numpy.complex64`` or
            ``numpy.complex128``).

        Returns
        -------
        shape : tuple of int
            ``leading_shape`` followed by the two spatial sizes.
        dtype : numpy.dtype
            Data type of the array.
        spatial_dims : tuple of str
            Names of the two spatial dimensions.
        variable_type : str or None
            The ``type`` attribute of the variable, or ``None`` for none.
        """

    @staticmethod
    @abstractmethod
    @shares_param_docs
    def grid(
        ms_xds,
        img_xds,
        gcf_xds,
        weights,
        time_map,
        frequency_map,
        polarization_map,
        grid,
        normalization,
        ms_data_group_in_name,
        fft_padding,
        processing_function_threads,
        *,
        fft_backend: str = "scipy",
        kernels: str | dict | None = None,
    ):
        """Accumulate the weighted visibilities of one measurement set.

        Adds the visibilities, weighted by ``weights``, to ``grid`` and the
        sums that normalize the image to ``normalization``, both in place.
        The caller owns the two arrays (see :meth:`grid_layout`; views of larger
        arrays are allowed), and the weights and the plane maps, which are only read.
        Repeated calls accumulate. A gridder that makes FFTs here makes them with
        ``fft_backend``; the others do not use it.

        Parameters
        ----------
        ms_xds : xarray.Dataset
            Measurement set; the ``correlated_data`` and ``uvw`` roles of
            ``ms_data_group_in_name`` and the ``frequency`` coordinate are
            read. For a gridder with :attr:`applies_beam` it is the node of the
            tree (``xarray.DataTree``), with ``antenna_xds`` and
            ``tangent_plane_geometry_xds``.
        img_xds : xarray.Dataset
            Image dataset; its ``l`` and ``m`` coordinates give the image
            size and the cell size.
        gcf_xds : xarray.Dataset
            The gridding convolution functions, from :meth:`make_gcf_xds`; for a
            gridder with :attr:`applies_beam` those of
            :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`.
        weights : numpy.ndarray
            float64, C-contiguous, shaped like the visibilities
            ``(time, baseline, frequency, polarization)``.
        time_map, frequency_map, polarization_map : numpy.ndarray
            Integer plane of the grid of every visibility time, channel and
            correlation (see
            :mod:`~astroviper.processing_functions.imaging.utils.plane_mapping`).
        grid : numpy.ndarray
            C-contiguous accumulation array ``(time, plane, polarization)``
            followed by the spatial dimensions of :meth:`grid_layout`.
        normalization : numpy.ndarray
            float64, C-contiguous accumulation array
            ``(time, plane, polarization)``.
        ms_data_group_in_name : str
            Measurement-set data group whose roles are read.
        fft_padding : float
            Padding factor of the uv grid.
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
        """

    @staticmethod
    @abstractmethod
    def grid_uv_sampling(
        ms_xds,
        img_xds,
        gcf_xds,
        weights,
        time_map,
        frequency_map,
        polarization_map,
        grid,
        normalization,
        ms_data_group_in_name,
        fft_padding,
        processing_function_threads,
        *,
        fft_backend: str = "scipy",
        kernels: str | dict | None = None,
    ):
        """Accumulate the weights of one measurement set: the uv sampling.

        As :meth:`grid`, with the same parameters, but the weights are
        accumulated in place of the weighted visibilities and the
        ``correlated_data`` role is not read; the image of ``grid`` is the
        point spread function.
        """

    @staticmethod
    @abstractmethod
    @shares_param_docs
    def degrid(
        ms_xds,
        img_xds,
        gcf_xds,
        grid,
        time_map,
        frequency_map,
        polarization_map,
        ms_data_group_in_name,
        ms_data_group_out_name,
        ms_data_group_out_modified,
        overwrite,
        fft_padding,
        processing_function_threads,
        description,
        *,
        fft_backend: str = "scipy",
        kernels: str | dict | None = None,
    ):
        """Predict the model visibilities of one measurement set.

        Writes them in place into the variable that the ``correlated_data``
        role of the output data group names. When that variable is not in
        ``ms_xds`` it is allocated and the output data group registered;
        otherwise its samples that are not predicted keep their values. The
        caller owns ``grid`` and the plane maps, which are only read. A gridder
        that makes FFTs here makes them with ``fft_backend``; the others do not
        use it.

        Parameters
        ----------
        ms_xds : xarray.Dataset
            Measurement set, modified in place; the ``uvw`` role of
            ``ms_data_group_in_name`` and the ``frequency`` coordinate are
            read.
        img_xds : xarray.Dataset
            Image dataset; its ``l`` and ``m`` coordinates give the image
            size and the cell size.
        gcf_xds : xarray.Dataset
            The ``gcf_xds`` of the gridding kernel, from
            :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
            or from
            :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
            for a bare table of CASA's prolate spheroidal kernel of support 7.
        grid : numpy.ndarray
            The model, ``(time, plane, polarization)`` followed by two
            spatial dimensions: the array of the role :attr:`degrid_role`.
        time_map, frequency_map, polarization_map : numpy.ndarray
            Integer plane of the grid of every visibility time, channel and
            correlation (see
            :mod:`~astroviper.processing_functions.imaging.utils.plane_mapping`).
        ms_data_group_in_name : str
            Measurement-set data group whose roles are read.
        ms_data_group_out_name : str
            Measurement-set data group of the model visibilities.
        ms_data_group_out_modified : dict or None
            Output role-to-variable mapping; ``None`` is
            ``{"correlated_data": "VISIBILITY_MODEL"}``.
        overwrite : bool
            Whether an existing output data group may be replaced.
        fft_padding : float
            Padding factor of the uv grid.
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
            Description of a newly registered output data group.
        fft_backend : str, optional
            FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
            ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
            kernels' FFTs do not use it.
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
        """

    @staticmethod
    @abstractmethod
    @shares_param_docs
    def uv_to_image(
        img_xds,
        image_params,
        gcf_xds,
        image_data_group_in_name,
        image_data_group_out_name,
        image_data_group_out_modified,
        overwrite,
        image_data_variables_keep,
        processing_function_threads,
        fft_backend,
        complex_dtype,
        *,
        to_stokes=False,
        kernels: str | dict | None = None,
    ):
        """Turn the accumulated arrays of ``img_xds`` into normalized images.

        Makes the images that ``image_data_group_out_modified`` names (roles
        ``"sky"`` and ``"point_spread_function"``) from the arrays of
        :meth:`grid` and :meth:`grid_uv_sampling` in the input data group, and
        registers the output data group. A gridder that accumulates into the
        images themselves (``"sky"`` in :attr:`grid_roles`) instead divides
        the images of those roles in the output data group by their
        normalization, in place, and registers no group.

        Parameters
        ----------
        img_xds : xarray.Dataset
            Image dataset, modified in place.
        image_params : dict
            Image geometry and output coordinates: ``image_size`` (pixels), ``cell_size``
            and ``phase_direction`` (rad), ``frequency_coords``, the centres of the image
            channels (Hz), ``time_coords``, ``polarization_coords`` and the
            ``fft_padding`` gridding/FFT padding factor. ``polarization_coords`` is
            ``["I", "Q"]`` (linear feeds) or ``["I", "V"]`` (circular feeds) to image
            the two parallel hands, or ``["I", "Q", "U", "V"]`` to image all four
            correlations (see ``instrument_polarization_basis``). The labels must be a
            nonempty one-dimensional vector. An xarray DataArray must have exactly
            the dimension ``polarization``; other dimension names are rejected.
            ``time_coords`` accepts XRADIO image-factory time formats: numeric MJD
            (UTC) days, numeric strings, ISO time strings, datetime64 values, Python
            datetime objects, or Astropy Time, as scalars or one-dimensional sequences.
            Times must be finite and nonempty; validation preserves the supplied values.
            ``direction_reference``, the frame of ``phase_direction`` and of the image, is
            ``"fk5"`` (default) or ``"icrs"``. With ``beam_models`` the applications
            ``image_cube_single_field`` and ``image_continuum_single_field`` take that of the
            phase centre of the data by default, and their node tasks need it.
            Distributed single-field imagers require exactly one image time plane and
            an explicit ``fft_padding``. Designed kernels, including the default,
            require padding at least 1.05; CASA's fixed kernel permits 1.0.
        gcf_xds : xarray.Dataset
            The ``gcf_xds`` of the gridding kernel, from
            :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
            or from
            :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
            for a bare table of CASA's prolate spheroidal kernel of support 7.
        image_data_group_in_name : str
            Image data group of the accumulated arrays; not read by a gridder
            that accumulates into the images.
        image_data_group_out_name : str
            Image data group of the images.
        image_data_group_out_modified : dict
            Role-to-variable mapping of the images to make.
        overwrite : bool
            Whether an existing output data group or variable may be replaced.
        image_data_variables_keep : list of str or None
            Roles of the uv grids kept in ``img_xds`` after the transform
            (``"visibility"``, ``"uv_sampling"``); the other grids transformed
            in this call are deleted from it. ``None`` keeps none.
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
        fft_backend : str
            FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
            ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
            kernels' FFTs do not use it.
        complex_dtype : numpy.dtype
            Complex precision of the image (``numpy.complex64`` or
            ``numpy.complex128``).
        to_stokes : bool, optional
            Whether the sky gets the planes I, Q, U and V in place of the four complex
            images of the correlations, which are then not in memory together. The
            polarization labels of ``img_xds`` do not change. Only for a gridder with a uv
            grid (``"visibility"`` in :attr:`grid_roles`); the others raise a
            ``ValueError``. Default: ``False``.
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
        """

    @staticmethod
    @abstractmethod
    @shares_param_docs
    def image_to_uv(
        img_xds,
        image_params,
        gcf_xds,
        plane_dim,
        image_data_group_in_name,
        image_data_group_out_name,
        image_data_group_out_modified,
        overwrite,
        image_data_variables_keep,
        processing_function_threads,
        fft_backend,
        data_variables_to_process,
        complex_dtype,
        new_polarization_basis,
        *,
        kernels: str | dict | None = None,
    ):
        """Turn the model images of ``img_xds`` into the models :meth:`degrid` reads.

        Makes the arrays that ``image_data_group_out_modified`` names from the
        images of the roles in ``data_variables_to_process``, and registers
        the output data group. A gridder that degrids from the images
        themselves (:attr:`degrid_role` ``"sky"``) makes no arrays: it
        registers those images under the output data group when its name
        differs from that of the input data group. With a
        ``new_polarization_basis`` it first replaces them in ``img_xds`` by
        new images in that basis.

        Parameters
        ----------
        img_xds : xarray.Dataset
            Image dataset, modified in place.
        image_params : dict
            Image geometry and output coordinates: ``image_size`` (pixels), ``cell_size``
            and ``phase_direction`` (rad), ``frequency_coords``, the centres of the image
            channels (Hz), ``time_coords``, ``polarization_coords`` and the
            ``fft_padding`` gridding/FFT padding factor. ``polarization_coords`` is
            ``["I", "Q"]`` (linear feeds) or ``["I", "V"]`` (circular feeds) to image
            the two parallel hands, or ``["I", "Q", "U", "V"]`` to image all four
            correlations (see ``instrument_polarization_basis``). The labels must be a
            nonempty one-dimensional vector. An xarray DataArray must have exactly
            the dimension ``polarization``; other dimension names are rejected.
            ``time_coords`` accepts XRADIO image-factory time formats: numeric MJD
            (UTC) days, numeric strings, ISO time strings, datetime64 values, Python
            datetime objects, or Astropy Time, as scalars or one-dimensional sequences.
            Times must be finite and nonempty; validation preserves the supplied values.
            ``direction_reference``, the frame of ``phase_direction`` and of the image, is
            ``"fk5"`` (default) or ``"icrs"``. With ``beam_models`` the applications
            ``image_cube_single_field`` and ``image_continuum_single_field`` take that of the
            phase centre of the data by default, and their node tasks need it.
            Distributed single-field imagers require exactly one image time plane and
            an explicit ``fft_padding``. Designed kernels, including the default,
            require padding at least 1.05; CASA's fixed kernel permits 1.0.
        gcf_xds : xarray.Dataset
            The ``gcf_xds`` of the gridding kernel, from
            :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
            or from
            :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
            for a bare table of CASA's prolate spheroidal kernel of support 7.
        plane_dim : {"frequency", "taylor_term"}
            The plane dimension of the images.
        image_data_group_in_name : str
            Image data group of the model images.
        image_data_group_out_name : str
            Image data group the models are registered under.
        image_data_group_out_modified : dict or None
            Role-to-variable mapping of the models to make.
        overwrite : bool
            Whether an existing output data group or variable may be replaced.
        image_data_variables_keep : list of str or None
            Roles of the images kept in ``img_xds`` after the transform
            (``"sky"``); the other images transformed in this call are deleted
            from it. ``None`` keeps none.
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
        fft_backend : str
            FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
            ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
            kernels' FFTs do not use it.
        data_variables_to_process : list of str or None
            Roles of the images to transform; ``None`` is ``["sky"]``.
        complex_dtype : numpy.dtype
            Complex precision of the image (``numpy.complex64`` or
            ``numpy.complex128``).
        new_polarization_basis : {"linear", "circular"} or None
            The basis whose correlations the Stokes planes of the images are
            combined into; ``None`` transforms the planes as they are. The
            ``polarization`` coordinate of ``img_xds`` keeps the labels of the
            images.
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
            If ``plane_dim`` is not ``"frequency"`` or ``"taylor_term"``.
        """


class LayeredGridder(Gridder):
    """Base class of the gridders that make their FFTs for layers in w.

    ``w_projection``, ``aw_projection``, and ``a_projection`` with a single layer. The
    distance of the layers depends on the image and not on the data. So the Measurement Sets
    of an image can share the layers and their FFTs, and that is what the methods here do.
    The imagers call them through
    :mod:`~astroviper.processing_functions.imaging.gridders.measurement_sets`.

    :meth:`Gridder.grid` and :meth:`Gridder.degrid` for each Measurement Set give the same up
    to the error of the kernel or of the table of the gridder. With the beams of the antennas
    the size of the uv grid follows from the pointings of all sets of a call.
    ``w_projection`` takes a single layer if the w terms of all samples of a call are below
    the error of its kernel.
    """

    @staticmethod
    @abstractmethod
    def grid_measurement_sets(
        ps_xdt,
        img_xds,
        gcf_xds,
        weights,
        time_map,
        frequency_map,
        polarization_map,
        grid,
        normalization,
        ms_data_group_in_name,
        fft_padding,
        processing_function_threads,
        *,
        channel_factor=None,
        uv_sampling=False,
        fft_backend: str = "scipy",
        kernels: str | dict | None = None,
    ):
        """Accumulate the weighted visibilities of some Measurement Sets.

        Parameters
        ----------
        ps_xdt : mapping of str to xarray.DataTree or xarray.Dataset
            Measurement Sets with the same correlations in the same order.
        img_xds, gcf_xds : xarray.Dataset
            As for :meth:`Gridder.grid`.
        weights, time_map, frequency_map : mapping of str to numpy.ndarray
            ``{name: value}``, for each Measurement Set what :meth:`Gridder.grid` takes.
        polarization_map, grid, normalization, ms_data_group_in_name, fft_padding, processing_function_threads, fft_backend
            As for :meth:`Gridder.grid`.
        channel_factor : mapping of str to numpy.ndarray, optional
            ``{name: [n_plane, n_frequency]}``, for the planes of Taylor terms: every channel
            goes into every plane of the second axis of ``grid``, and its weights get this
            factor, also in ``normalization``. Then ``frequency_map`` names the frequency of
            ``img_xds`` whose beam a channel has. By default a channel goes only into the
            plane that ``frequency_map`` names.
        uv_sampling : bool, optional
            Whether to accumulate the weights alone, as :meth:`Gridder.grid_uv_sampling`.
        kernels : str, dict or None, optional
            Implementations of the compute kernels, as the distributed applications
            take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

        Returns
        -------
        None
        """

    @staticmethod
    @abstractmethod
    def degrid_measurement_sets(
        ps_xdt,
        img_xds,
        gcf_xds,
        grid,
        time_map,
        frequency_map,
        polarization_map,
        ms_data_group_in_name,
        ms_data_group_out_name,
        ms_data_group_out_modified,
        overwrite,
        fft_padding,
        processing_function_threads,
        description,
        *,
        channel_factor=None,
        fft_backend: str = "scipy",
        kernels: str | dict | None = None,
    ):
        """Predict the model visibilities of some Measurement Sets.

        Parameters
        ----------
        ps_xdt : mapping of str to xarray.DataTree or xarray.Dataset
            Measurement Sets with the same correlations in the same order. Changed in place,
            as by :meth:`Gridder.degrid`.
        time_map, frequency_map : mapping of str to numpy.ndarray
            ``{name: value}``, for each Measurement Set what :meth:`Gridder.degrid` takes.
        img_xds, gcf_xds, grid, polarization_map, ms_data_group_in_name, ms_data_group_out_name, ms_data_group_out_modified, overwrite, fft_padding, processing_function_threads, description, fft_backend
            As for :meth:`Gridder.degrid`.
        channel_factor : mapping of str to numpy.ndarray, optional
            As for :meth:`grid_measurement_sets`: a visibility is the sum over the planes of
            the second axis of ``grid``, each times this factor of its channel.
        kernels : str, dict or None, optional
            Implementations of the compute kernels, as the distributed applications
            take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

        Returns
        -------
        None
        """
