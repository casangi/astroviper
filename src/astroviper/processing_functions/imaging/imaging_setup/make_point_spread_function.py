"""Point-spread-function creation for the single-field cube and continuum imagers.

This module also owns the UV-sampling gridders (``add_uv_sampling_grid_*``) that
build the PSF numerator: gridding the imaging weights onto the UV plane *is* the
first step of forming the point spread function.

The MFS functions ``add_uv_sampling_grid_continuum_single_field`` and
``make_point_spread_function_continuum_single_field`` mirror the cube-imaging PSF
path, but grid a stack of Taylor-weighted UV-sampling functions.  For
``n_taylor_terms`` sky-model Taylor coefficients, the MT-MFS
normal equations require ``2 * n_taylor_terms - 1`` PSF/Hessian Taylor orders.

For a channel frequency ``nu`` and a shared reference frequency ``nu0``,

    x = (nu - nu0) / nu0

the UV-sampling function for PSF Taylor order ``k`` is gridded with the effective
weight

    weight_imaging * x**k.

All PSF Taylor orders use the zeroth-order sum of weights for normalization.  In
particular, odd Taylor orders must not be normalized by their own signed sum,
which can be close to zero.
"""

import copy
import time

import numpy as np
import pandas as pd
import xarray as xr

from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)
from astroviper.utils.param_docs import shares_param_docs


def add_uv_sampling_grid_mosaic(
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
    """Accumulate the UV-sampling grid for a mosaic observation into an image dataset.

    Reads imaging weights from ``ms_xds``, grids them onto the UV plane using a
    direction-dependent convolution function (GCF), and accumulates the result
    into ``img_xds``.  The UV-sampling grid and its normalization (sum of
    weights) are stored as new data variables in ``img_xds``, and a
    corresponding output data group is registered via
    :func:`~astroviper.utils.data_group_tools.modify_data_groups_xds`.

    This function is designed to be called once per measurement set in a
    mosaic loop; the grid arrays in ``img_xds`` are accumulated in place so
    that repeated calls sum contributions from multiple MSes.

    Parameters
    ----------
    ms_xds : xr.Dataset
        Measurement set dataset.  Must contain the data variables referenced
        by the input data group (``uvw``, ``weight_imaging``, ``flag``) and a
        ``frequency`` coordinate.
    gcf_xds : xr.Dataset
        Gridding convolution function dataset.  Must contain
        ``CF_BASELINE_MAP``, ``CF_CHAN_MAP``, ``CF_POL_MAP``, ``CONV_KERNEL``,
        ``SUPPORT``, and ``PHASE_GRADIENT`` data variables, as well as an
        ``oversampling`` attribute.
    img_xds : xr.Dataset
        Image dataset that accumulates the UV-sampling grid.  The arrays
        named by ``image_data_group_out_modified`` are created on the first call
        (if absent) and accumulated on subsequent calls.  Cell size and image
        dimensions are read directly from ``img_xds`` via
        ``img_xds.xr_img.get_lm_cell_size()`` and ``img_xds.sizes``.
    ms_data_group_in_name : str, default ``"base"``
        Key of the input data group in ``ms_xds.attrs["data_groups"]``.
        Must provide ``"uvw"`` and ``"weight_imaging"`` role keys.
    image_data_group_in_name : str, default ``"mosaic"``
        Key of the input data group in ``img_xds.attrs["data_groups"]``.
    image_data_group_out_name : str, default ``"mosaic"``
        Key under which the output data group is registered in
        ``img_xds.attrs["data_groups"]``.
    image_data_group_out_modified : dict, default ``{"uv_sampling": "UV_SAMPLING", "uv_sampling_normalization": "UV_SAMPLING_NORMALIZATION"}``
        Mapping of role keys to the data-variable names that will be written
        into ``img_xds``.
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
    add_uv_sampling_grid_single_field : Non-mosaic (anti-aliasing gridder) variant.
    """
    from astroviper.processing_functions.imaging.gridders.mosaic_grid import (
        mosaic_grid_jit,
    )

    if image_data_group_out_modified is None:
        image_data_group_out_modified = {
            "uv_sampling": "UV_SAMPLING",
            "uv_sampling_normalization": "UV_SAMPLING_NORMALIZATION",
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

    weight_imaging = ms_xds[ms_data_group_in["weight_imaging"]].values
    n_imag_pol = weight_imaging.shape[3]
    pol_map = (np.arange(0, n_imag_pol)).astype(int)

    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )

    n_uv = padded_grid_size([img_xds.sizes["l"], img_xds.sizes["m"]], fft_padding)
    delta_lm = img_xds.xr_img.get_lm_cell_size()
    oversampling = gcf_xds.attrs["oversampling"]

    # Initialise output arrays on the first call; subsequent calls accumulate.
    if image_data_group_out["uv_sampling"] not in img_xds:
        img_xds[image_data_group_out["uv_sampling"]] = xr.DataArray(
            np.zeros(
                (n_frequency_planes, n_imag_pol, n_uv[0], n_uv[1]), dtype=np.complex128
            ),
            dims=["frequency", "polarization", "u", "v"],
        )
        img_xds[image_data_group_out["uv_sampling_normalization"]] = xr.DataArray(
            np.zeros((n_frequency_planes, n_imag_pol), dtype=np.double),
            dims=["frequency", "polarization"],
        )

    grid = img_xds[image_data_group_out["uv_sampling"]].values
    sum_weight = img_xds[image_data_group_out["uv_sampling_normalization"]].values

    # vis_data is unused for PSF-only gridding (do_psf=True); a minimal
    # placeholder array is passed to satisfy the gridder's signature.
    vis_data = np.zeros((1, 1, 1, 1), dtype=bool)
    uvw = ms_xds[ms_data_group_in["uvw"]].values
    freq_chan = ms_xds.frequency.values
    imaging_weight = ms_xds[ms_data_group_in["weight_imaging"]].values

    do_psf = True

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
        description="Added UV sampling grid to img_xds with add_uv_sampling_grid_mosaic.",
    )


def add_uv_sampling_grid_single_field(
    ms_xdt: xr.Dataset,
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
    """Accumulate the UV-sampling grid for a single-field observation into an image dataset.

    Reads imaging weights from ``ms_xdt``, grids them onto the UV plane using a
    separable 1-D convolutional gridding kernel (``gcf_xds``), and accumulates
    the result into ``img_xds``.  The UV-sampling grid and its normalization
    (sum of weights) are stored as new data variables in ``img_xds``, and a
    corresponding output data group is registered via
    :func:`~astroviper.utils.data_group_tools.modify_data_groups_xds`.

    This function is the non-mosaic counterpart of
    :func:`add_uv_sampling_grid_mosaic`.  By default it uses the separable anti-aliasing gridder (the standard gridder in CASA) rather than the
    direction-dependent mosaic gridder, so ``gcf_xds`` needs only the
    anti-alias term.

    Parameters
    ----------
    ms_xdt : xr.Dataset
        Measurement set dataset.  Must contain the data variables referenced
        by ``ms_data_group_in_name`` (``uvw``, ``weight_imaging``) and a
        ``frequency`` coordinate.
    gcf_xds : xr.Dataset
        The ``gcf_xds`` of the gridding kernel, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare table of CASA's prolate spheroidal kernel of support 7.
    img_xds : xr.Dataset
        Image dataset that accumulates the UV-sampling grid.  The arrays
        named by ``image_data_group_out_modified`` are created on the first call
        (if absent) and accumulated on subsequent calls.
    ms_data_group_in_name : str, default ``"base"``
        Key of the MS input data group in ``ms_xdt.attrs["data_groups"]``.
        Must provide ``"uvw"`` and ``"weight_imaging"`` role keys.
    image_data_group_in_name : str, default ``"residual"``
        Key of the image input data group in ``img_xds.attrs["data_groups"]``.
    image_data_group_out_name : str, default ``"residual"``
        Key under which the output data group is registered in
        ``img_xds.attrs["data_groups"]``.
    image_data_group_out_modified : dict, default the ``grid_uv_sampling_roles`` of the gridder
        Mapping of role keys to the data-variable names written into
        ``img_xds``.  ``"uv_sampling"`` stores the complex UV grid and
        ``"uv_sampling_normalization"`` stores the per-channel,
        per-polarization sum of imaging weights
        (``"direct_fourier_transform"`` accumulates into the role
        ``"point_spread_function"`` in place of ``"uv_sampling"``).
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
        Complex precision of the gridded UV-sampling data (``complex64`` for a
        single-precision image, ``complex128`` otherwise).  Defaults to
        ``numpy.complex128``.
    gridder : str, default ``"anti_alias"``
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` or ``"direct_fourier_transform"``, which uses neither
        ``gcf_xds`` nor ``fft_padding``.
    frequency_map : numpy.ndarray
        Integer image channel of every channel of ``ms_xdt``: for a cube the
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
        of ``ms_xdt`` an image channel of the grid.
    RuntimeError
        With ``gridder="direct_fourier_transform"``, from the kernel, if an
        image pixel lies beyond ``l**2 + m**2 < 1``.

    See Also
    --------
    add_uv_sampling_grid_mosaic : Mosaic (direction-dependent GCF) variant.
    """
    from astroviper.processing_functions.imaging.residual_update.make_visibility_grid import (
        add_grid_single_field,
    )

    add_grid_single_field(
        ms_xdt,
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
        uv_sampling=True,
        description="Added UV sampling grid to img_xds with add_uv_sampling_grid_single_field.",
        kernels=kernels,
    )


@shares_param_docs
def make_point_spread_function_single_field(
    ps_xdt,
    img_xds,
    image_params,
    ms_data_group_in_name="base",
    image_data_group_in_name="residual",
    image_data_group_out_name="residual",
    image_data_variables_keep=None,
    gridding_kernel_params=None,
    processing_function_threads=1,
    fft_backend="pyfftw",
    complex_dtype=None,
    gridder="anti_alias",
    *,
    kernels: str | dict | None = None,
):
    """Build the point spread function for a single-field image chunk.

    Grids the UV-sampling function of every measurement set in ``ps_xdt`` onto
    the ``UV_SAMPLING`` grid (via :func:`add_uv_sampling_grid_single_field`) and
    inverse-transforms it (with prolate-spheroidal normalization) to the
    ``POINT_SPREAD_FUNCTION`` image.  Auto-correlations are dropped in place
    before gridding.  The resulting PSF is produced in whatever polarization
    basis ``img_xds`` currently carries (the correlation basis for the
    single-field imager); it is stamped with ``type="point_spread_function"`` by
    the inverse transform so a later
    :func:`~astroviper.processing_functions.image_analysis.transform_polarization_basis.transform_polarization_basis`
    leaves it untouched.

    This is the once-per-chunk PSF builder; the per-cycle visibility grid is made
    separately by
    :func:`~astroviper.processing_functions.imaging.residual_update.make_undeconvolved_image.make_undeconvolved_image_single_field`.
    The Gaussian beam fit of the PSF is performed afterwards by
    :func:`~astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit.point_spread_function_gaussian_fit`.

    With ``gridder="direct_fourier_transform"`` the PSF is the exact direct
    Fourier transform of the imaging weights, w term included, over the
    unpadded image
    (:class:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.gridder_direct_fourier_transform.GridderDirectFourierTransform`);
    no ``UV_SAMPLING`` grid is made.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Processing set whose measurement sets are gridded.  Auto-correlations
        are dropped in place.
    img_xds : xarray.Dataset
        Image dataset to populate.  The data group ``image_data_group_out_name``
        must already exist.  Modified in place.
    image_params : dict
        Image geometry and output coordinates: ``image_size``, ``cell_size``,
        ``phase_direction``, ``time_coords``, ``polarization_coords`` and the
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
        Distributed single-field imagers require exactly one image time plane and
        an explicit ``fft_padding``. Designed kernels, including the default,
        require padding at least 1.05; CASA's fixed kernel permits 1.0.
    ms_data_group_in_name : str, optional
        Measurement-set data group that supplies the weights/uvw used for the
        UV-sampling grid.  Default ``"base"``.
    image_data_group_in_name : str, optional
        Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
        ``"mask"``) roles name the input data variables.  Datasets without
        data groups fall back to the conventional ``"SKY"`` variable.
    image_data_group_out_name : str, optional
        Image data group that the ``UV_SAMPLING`` and ``POINT_SPREAD_FUNCTION``
        variables are registered under.  Default ``"residual"``.
    image_data_variables_keep : list of str, optional
        Logical image-variable keys to retain on disk (e.g. ``"sky_residual"``,
        ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``).
        The distributed cube writer does not publish UV grids; standalone
        processing functions may retain their working grids in memory.
    gridding_kernel_params : dict, optional
        The gridding convolution kernel the gridder and degridder use:
        ``type`` (``"prolate_spheroidal_casa"``, Schwab's rational
        approximation of the ``m = 6``, ``alpha = 1`` function with its
        analytic correction, the kernel CASA uses; ``"prolate_spheroidal"``,
        the generalised prolate spheroidal function of Schwab 1984 with its
        bandwidth and weight exponent chosen for the image region the
        ``fft_padding`` keeps; ``"exponential_semicircle"``, the modified
        exponential of a semicircle of Barnett et al. 2019 and Arras et al.
        2021 shaped for that region; or
        ``"least_misfit"``, the table that minimises the map error over that
        region for the lookup used, after Ye et al. 2020), ``support`` (the
        odd number of grid points the kernel spans along one axis; 7 for the
        ``prolate_spheroidal_casa`` kernel, any odd number from 3 for the others),
        ``oversampling`` (samples of the kernel table per uv cell) and
        ``interpolation`` (how the gridders read the table at a stencil
        point: ``"nearest"`` takes the nearest sample, so the lookup error,
        and with it the floor the imaging cycle converges to, falls as 1 over
        the oversampling; ``"linear"`` interpolates the two neighbouring
        samples and the error falls as 1 over its square). Missing keys take
        the defaults ``{"type": "least_misfit", "support": 9,
        "oversampling": 300, "interpolation": "linear"}``, the kernel RADPS
        Memo 13a selects for kernel errors of at most 0.1 sigma at a dynamic
        range of 1e4 (its table for ``fft_padding`` 1.2 ships with the
        package, other paddings solve it at run time); ``None`` is all
        defaults. With the type ``"prolate_spheroidal_casa"`` missing keys
        take CASA's values instead, so that type alone is CASA's kernel and
        sampling, ``{"type": "prolate_spheroidal_casa", "support": 7,
        "oversampling": 100, "interpolation": "nearest"}``, with Schwab's
        analytic correction. A ``prolate_spheroidal``,
        ``exponential_semicircle`` or ``least_misfit`` kernel whose image
        plane correction falls below 1e-6 of its centre value at the edge of
        the image kept (a support too large for the ``fft_padding``, e.g. 17
        at 1.05) is refused. The kernel of the
        former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
        not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
        uses no kernel: ``gridding_kernel_params`` must then be ``None``.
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
    fft_backend : str, optional
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    complex_dtype : numpy.dtype, optional
        Complex precision of the gridded data.  Defaults to
        ``numpy.complex128``.
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default), convolutional gridding with the
        anti-aliasing kernel of ``gridding_kernel_params`` (by default the
        ``least_misfit`` kernel of support 9, oversampling 300 and linear
        lookup), or ``"direct_fourier_transform"``, which replaces the gridding
        and the FFTs by the exact direct Fourier transform over the unpadded
        image, w term included: with the phase
        ``2 pi (u l + v m + w (n - 1))`` and ``n = sqrt(1 - l**2 - m**2)``, the
        model visibilities are ``sum M exp(+i phase) / n`` over the model pixels
        and the image is ``n sum W V exp(-i phase) / sum W`` over the samples,
        the measurement equation of ``simulate_processing_set``. It uses no
        kernel and no ``fft_padding``. Its cost is proportional to the samples
        times the image pixels (30 to 40 s per residual update of 451,500
        samples, four correlations and 160 x 160 pixels on one core), so give
        it several ``processing_function_threads``; its results do not depend
        on their number. Its ``VISIBILITY_NORMALIZATION`` and
        ``UV_SAMPLING_NORMALIZATION`` hold the sum of the imaging weights, the
        anti-alias gridder's that sum times the kernel's stencil sums.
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
    img_xds : xarray.Dataset
        The input dataset with ``UV_SAMPLING`` and ``POINT_SPREAD_FUNCTION``
        added.
    return_df : pandas.DataFrame
        One-row timing frame with the ``T_gcf``, ``T_vis_mask``,
        ``T_uv_sampling_grid`` and ``T_fft_norm`` columns.

    See Also
    --------
    astroviper.processing_functions.imaging.primary_beam.make_primary_beam.make_primary_beam_single_field
    """
    import time

    import pandas as pd

    from astroviper.processing_functions.imaging.config_check._gridding import (
        check_gridder_kernel,
    )
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        make_gridding_kernel,
    )
    from astroviper.processing_functions.imaging.utils import drop_auto_correlations
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        get_frequency_map,
    )

    if complex_dtype is None:
        complex_dtype = np.complex128
    if image_data_variables_keep is None:
        image_data_variables_keep = []

    # No configuration check runs here.
    check_gridder_kernel(gridder, gridding_kernel_params)
    if "point_spread_function" in GRIDDERS[gridder].grid_uv_sampling_roles:
        # The gridder accumulates into the point spread function itself.
        data_group = img_xds.attrs["data_groups"].get(image_data_group_out_name, {})
        image_name = data_group.get(
            "point_spread_function",
            GRIDDERS[gridder].grid_uv_sampling_roles["point_spread_function"],
        )
        if image_name in img_xds:
            img_xds.xr_img.delete_data_variables(variables=[image_name])

    T_start_gcf = time.time()
    if "anti_alias" in GRIDDERS[gridder].gcf_terms:
        fft_padding = image_params["fft_padding"]
        gcf_xds = make_gridding_kernel(gridding_kernel_params, fft_padding)
    else:
        fft_padding = None
        gcf_xds = None
    T_gcf = time.time() - T_start_gcf

    T_vis_mask = 0.0
    T_uv_sampling_grid = 0.0
    for ms_xdt in ps_xdt.values():
        T_start_vis_mask = time.time()
        drop_auto_correlations(ms_xdt)
        T_vis_mask += time.time() - T_start_vis_mask

        T_start_uv = time.time()
        add_uv_sampling_grid_single_field(
            ms_xdt,
            gcf_xds,
            img_xds,
            ms_data_group_in_name=ms_data_group_in_name,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            image_data_group_out_modified=dict(
                GRIDDERS[gridder].grid_uv_sampling_roles
            ),
            overwrite=True,
            fft_padding=fft_padding,
            processing_function_threads=processing_function_threads,
            complex_dtype=complex_dtype,
            gridder=gridder,
            frequency_map=get_frequency_map(img_xds, ms_xdt),
            n_frequency_planes=img_xds.sizes["frequency"],
            kernels=kernels,
        )  # Will become the PSF.
        T_uv_sampling_grid += time.time() - T_start_uv

    T_start_fft_norm = time.time()
    img_xds = GRIDDERS[gridder].uv_to_image(
        img_xds,
        image_params=image_params,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified={
            "point_spread_function": "POINT_SPREAD_FUNCTION",
        },
        overwrite=True,
        image_data_variables_keep=image_data_variables_keep,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        complex_dtype=complex_dtype,
        gcf_xds=gcf_xds,
        kernels=kernels,
    )
    T_fft_norm = time.time() - T_start_fft_norm

    return_df = pd.DataFrame(
        {
            "T_gcf": [T_gcf],
            "T_vis_mask": [T_vis_mask],
            "T_uv_sampling_grid": [T_uv_sampling_grid],
            "T_fft_norm": [T_fft_norm],
        }
    )

    return img_xds, return_df


@shares_param_docs
def make_subtraction_point_spread_function_single_field(
    ps_xdt,
    img_xds,
    image_params,
    correlation_coords,
    ms_data_group_in_name="base",
    gridding_kernel_params=None,
    processing_function_threads=1,
    fft_backend="pyfftw",
    complex_dtype=None,
    gridder="anti_alias",
    *,
    kernels: str | dict | None = None,
):
    """Build the PSF of twice the image size that exact PSF subtraction uses.

    Makes the PSF with :func:`make_point_spread_function_single_field` on an
    empty image of ``2 n_l x 2 n_m`` pixels with the cell size, gridding kernel
    and ``fft_padding`` of the image, from the imaging weights (``WEIGHT_IMAGING``)
    already in ``ps_xdt``, so it is the response of exactly the weights the
    residual images are made with. The weights are not recomputed: Briggs
    weights depend on the uv cell, which the larger grid halves. The peak lies
    at ``(n_l, n_m)``, the centre the Hogbom kernels take for a PSF of twice the
    image size; the ``n_l x n_m`` pixels from ``(n_l - n_l // 2, n_m - n_m // 2)``
    on are the image-sized PSF up to the gridding errors of the two: the lookup
    of the kernel table, on uv cells that differ by a factor of two, and the
    aliasing at the edge of the padded grid, which lies at the edge of the image
    for the image-sized PSF and twice as far out for this one. With the direct
    Fourier transform (``gridder="direct_fourier_transform"``) those
    pixels are the image-sized PSF to rounding.

    Imaging weights equal in every correlation (``NaN`` at the same samples),
    as the imaging weights of the single-field imager are, give every
    correlation the same uv sampling grid and so the same PSF, to the bit.
    The PSF is then made once, for the first correlation, and copied to the
    others: the uv grid of the ``2 n_l x 2 n_m`` image, the largest array
    while the PSF is made, holds one correlation instead of all.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Processing set holding the imaging weights of the image. Its
        auto-correlations are dropped in place.
    img_xds : xarray.Dataset
        Image whose ``l``, ``m`` sizes and ``frequency`` coordinate the PSF
        follows. Not modified.
    image_params : dict
        Image geometry and output coordinates: ``image_size``, ``cell_size``,
        ``phase_direction``, ``time_coords``, ``polarization_coords`` and the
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
        Distributed single-field imagers require exactly one image time plane and
        an explicit ``fft_padding``. Designed kernels, including the default,
        require padding at least 1.05; CASA's fixed kernel permits 1.0.
    correlation_coords : sequence of str
        The correlations of the imaging weights, in their order: the PSF
        planes, as the image-sized PSF has them before the transform to the
        Stokes basis (which leaves PSF planes unchanged).
    ms_data_group_in_name : str, optional
        Measurement-set data group that supplies the weights/uvw used for the
        UV-sampling grid.  Default ``"base"``.
    gridding_kernel_params : dict, optional
        The gridding convolution kernel the gridder and degridder use:
        ``type`` (``"prolate_spheroidal_casa"``, Schwab's rational
        approximation of the ``m = 6``, ``alpha = 1`` function with its
        analytic correction, the kernel CASA uses; ``"prolate_spheroidal"``,
        the generalised prolate spheroidal function of Schwab 1984 with its
        bandwidth and weight exponent chosen for the image region the
        ``fft_padding`` keeps; ``"exponential_semicircle"``, the modified
        exponential of a semicircle of Barnett et al. 2019 and Arras et al.
        2021 shaped for that region; or
        ``"least_misfit"``, the table that minimises the map error over that
        region for the lookup used, after Ye et al. 2020), ``support`` (the
        odd number of grid points the kernel spans along one axis; 7 for the
        ``prolate_spheroidal_casa`` kernel, any odd number from 3 for the others),
        ``oversampling`` (samples of the kernel table per uv cell) and
        ``interpolation`` (how the gridders read the table at a stencil
        point: ``"nearest"`` takes the nearest sample, so the lookup error,
        and with it the floor the imaging cycle converges to, falls as 1 over
        the oversampling; ``"linear"`` interpolates the two neighbouring
        samples and the error falls as 1 over its square). Missing keys take
        the defaults ``{"type": "least_misfit", "support": 9,
        "oversampling": 300, "interpolation": "linear"}``, the kernel RADPS
        Memo 13a selects for kernel errors of at most 0.1 sigma at a dynamic
        range of 1e4 (its table for ``fft_padding`` 1.2 ships with the
        package, other paddings solve it at run time); ``None`` is all
        defaults. With the type ``"prolate_spheroidal_casa"`` missing keys
        take CASA's values instead, so that type alone is CASA's kernel and
        sampling, ``{"type": "prolate_spheroidal_casa", "support": 7,
        "oversampling": 100, "interpolation": "nearest"}``, with Schwab's
        analytic correction. A ``prolate_spheroidal``,
        ``exponential_semicircle`` or ``least_misfit`` kernel whose image
        plane correction falls below 1e-6 of its centre value at the edge of
        the image kept (a support too large for the ``fft_padding``, e.g. 17
        at 1.05) is refused. The kernel of the
        former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
        not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
        uses no kernel: ``gridding_kernel_params`` must then be ``None``.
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
    fft_backend : str, optional
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    complex_dtype : numpy.dtype, optional
        Complex precision of the gridded data: ``complex64`` gives a float32
        PSF, ``complex128`` (the default) a float64 one.
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default), convolutional gridding with the
        anti-aliasing kernel of ``gridding_kernel_params`` (by default the
        ``least_misfit`` kernel of support 9, oversampling 300 and linear
        lookup), or ``"direct_fourier_transform"``, which replaces the gridding
        and the FFTs by the exact direct Fourier transform over the unpadded
        image, w term included: with the phase
        ``2 pi (u l + v m + w (n - 1))`` and ``n = sqrt(1 - l**2 - m**2)``, the
        model visibilities are ``sum M exp(+i phase) / n`` over the model pixels
        and the image is ``n sum W V exp(-i phase) / sum W`` over the samples,
        the measurement equation of ``simulate_processing_set``. It uses no
        kernel and no ``fft_padding``. Its cost is proportional to the samples
        times the image pixels (30 to 40 s per residual update of 451,500
        samples, four correlations and 160 x 160 pixels on one core), so give
        it several ``processing_function_threads``; its results do not depend
        on their number. Its ``VISIBILITY_NORMALIZATION`` and
        ``UV_SAMPLING_NORMALIZATION`` hold the sum of the imaging weights, the
        anti-alias gridder's that sum times the kernel's stencil sums.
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
    point_spread_function : numpy.ndarray
        C-contiguous ``(n_time, n_frequency, n_correlation, 2 n_l, 2 n_m)``
        PSF, peak 1 at ``(n_l, n_m)``.
    return_df : pandas.DataFrame
        The one-row timing frame of
        :func:`make_point_spread_function_single_field`.
    """
    from xradio.image import make_empty_sky_image

    from astroviper.processing_functions.imaging.utils import drop_auto_correlations

    for ms_xdt in ps_xdt.values():
        drop_auto_correlations(ms_xdt)
    n_correlation = len(correlation_coords)
    made_once = n_correlation > 1 and _correlation_weights_equal(
        ps_xdt, ms_data_group_in_name
    )
    if made_once:
        ps_xdt = _first_correlation(ps_xdt, ms_data_group_in_name)
        correlation_coords = correlation_coords[:1]

    image_size = [2 * img_xds.sizes["l"], 2 * img_xds.sizes["m"]]
    psf_xds = make_empty_sky_image(
        phase_center=image_params["phase_direction"],
        image_size=image_size,
        cell_size=image_params["cell_size"],
        frequency_coords=img_xds.frequency.values,
        pol_coords=correlation_coords,
        time_coords=image_params["time_coords"],
        do_sky_coords=False,
    )
    psf_xds.frequency.attrs.update(img_xds.frequency.attrs)
    psf_xds.attrs["type"] = "image_dataset"
    psf_xds = psf_xds.xr_img.add_data_group(
        new_data_group_name="residual",
        new_data_group={"description": "PSF of twice the image size."},
    )
    psf_xds, return_df = make_point_spread_function_single_field(
        ps_xdt,
        psf_xds,
        {**image_params, "image_size": image_size},
        ms_data_group_in_name=ms_data_group_in_name,
        image_data_group_in_name="residual",
        image_data_group_out_name="residual",
        gridding_kernel_params=gridding_kernel_params,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        complex_dtype=complex_dtype,
        gridder=gridder,
        kernels=kernels,
    )
    point_spread_function = psf_xds["POINT_SPREAD_FUNCTION"].values
    if made_once:
        point_spread_function = np.repeat(point_spread_function, n_correlation, axis=2)
    return point_spread_function, return_df


def _correlation_weights_equal(ps_xdt, ms_data_group_in_name):
    """Whether the imaging weights of every measurement set in ``ps_xdt`` are
    equal in every correlation (``NaN`` at the same samples), so that one uv
    sampling grid serves all correlations."""
    for ms_xdt in ps_xdt.values():
        name = ms_xdt.attrs["data_groups"][ms_data_group_in_name]["weight_imaging"]
        weight = ms_xdt[name].values
        for p in range(1, weight.shape[-1]):
            if not np.array_equal(weight[..., p], weight[..., 0], equal_nan=True):
                return False
    return True


def _first_correlation(ps_xdt, ms_data_group_in_name):
    """``{ms_name: measurement set}`` of ``ps_xdt`` (a processing set or, as
    the node task hands it over, a dict of measurement sets) with the first
    correlation alone: views of its arrays, except the imaging weights, a
    C-contiguous copy for the gridders."""
    first = {}
    for ms_name, ms_xdt in ps_xdt.items():
        ms_first = ms_xdt.isel(polarization=slice(0, 1))
        name = ms_first.attrs["data_groups"][ms_data_group_in_name]["weight_imaging"]
        ms_first[name] = ms_first[name].copy(
            data=np.ascontiguousarray(ms_first[name].values)
        )
        first[ms_name] = ms_first
    return first


def _validate_mtmfs_parameters(
    image_params: dict,
) -> tuple[int, int, float]:
    """Return validated ``n_taylor_terms``, number of PSF terms, and reference frequency."""
    from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
        check_continuum_basis,
    )

    check_continuum_basis(image_params)
    n_taylor_terms = int(image_params["n_taylor_terms"])
    reference_frequency = float(
        np.asarray(image_params["reference_frequency"]).reshape(())
    )
    return n_taylor_terms, 2 * n_taylor_terms - 1, reference_frequency


def add_uv_sampling_grid_continuum_single_field(
    ms_xdt: xr.Dataset,
    gcf_xds: xr.Dataset,
    img_xds: xr.Dataset,
    *,
    n_psf_taylor_terms: int,
    reference_frequency: float,
    ms_data_group_in_name: str = "base",
    image_data_group_in_name: str = "residual",
    image_data_group_out_name: str = "residual",
    image_data_group_out_modified: dict | None = None,
    overwrite: bool = True,
    fft_padding: float = 1.2,
    processing_function_threads: int = 1,
    complex_dtype=None,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    gridder: str = "anti_alias",
) -> None:
    """Accumulate Taylor-weighted UV-sampling grids for one measurement set.

    The output arrays have dimensions

    ``(time, psf_taylor_order, polarization, u, v)``

    and

    ``(time, psf_taylor_order, polarization)``.

    The C++ cube gridder is reused one Taylor order at a time. All channels map
    directly into one Taylor plane of the output grid, while their imaging weights
    are multiplied by ``x**k`` for Taylor order ``k``.

    Parameters
    ----------
    ms_xdt : xarray.Dataset
        One Measurement Set partition with visibility coordinates and imaging
        weights.
    gcf_xds : xarray.Dataset
        The ``gcf_xds`` of the gridding kernel, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare table of CASA's prolate spheroidal kernel of support 7;
        its table, support and oversampling go to the C++
        ``anti_alias_grid_uv_sampling`` kernel.
    img_xds : xarray.Dataset
        Image dataset whose UV-sampling arrays are updated in place.
    n_psf_taylor_terms : int
        Number of Taylor PSF/Hessian orders to grid.
    reference_frequency : float
        Taylor-expansion reference frequency in Hz.
    ms_data_group_in_name : str, optional
        Measurement Set data group registering the input weights.
    image_data_group_in_name : str, optional
        Existing image data group used as the output template.
    image_data_group_out_name : str, optional
        Image data group in which to register the UV-sampling arrays.
    image_data_group_out_modified : dict or None, optional
        Role-to-variable-name overrides for the output data group. Default
        the ``grid_uv_sampling_roles`` of the gridder.
    overwrite : bool, optional
        Permit replacement of existing registered output variables.
    fft_padding : float, optional
        Image-to-UV-grid padding factor.
    processing_function_threads : int, optional
        Threads supplied to the C++ gridder.
    complex_dtype : numpy.dtype or None, optional
        Complex dtype of the accumulated UV grids.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    input_checked : bool, optional
        Whether an upper layer has validated this unchanged configuration.
        Direct calls default to False.
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default) or ``"direct_fourier_transform"``,
        which accumulates into the point spread function itself and uses
        neither ``gcf_xds`` nor ``fft_padding``.

    Raises
    ------
    ValueError
        As :func:`~astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function.add_uv_sampling_grid_single_field`.
    RuntimeError
        As :func:`~astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function.add_uv_sampling_grid_single_field`.

    Notes
    -----
    ``UV_SAMPLING_NORMALIZATION`` is repeated along ``psf_taylor_order`` but every
    entry contains the zeroth-order sum of weights.  This gives all Hessian PSFs a
    common normalization and avoids dividing odd Taylor orders by a signed sum
    that may be nearly zero.
    """

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )

    if image_data_group_out_modified is None:
        image_data_group_out_modified = dict(GRIDDERS[gridder].grid_uv_sampling_roles)

    if complex_dtype is None:
        complex_dtype = np.complex128

    output_mapping = copy.deepcopy(image_data_group_out_modified)
    ms_data_group_in = ms_xdt.attrs["data_groups"][ms_data_group_in_name]

    _, image_data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified=output_mapping,
        overwrite=overwrite,
    )

    weight_imaging = np.asarray(ms_xdt[ms_data_group_in["weight_imaging"]].values)
    if weight_imaging.ndim != 4:
        raise ValueError(
            "The imaging-weight array must have dimensions "
            "(time, baseline, frequency, polarization); "
            f"received shape {weight_imaging.shape}."
        )

    n_time, _, n_chan, n_pol = weight_imaging.shape
    frequency_coord = np.asarray(ms_xdt.frequency.values, dtype=np.float64)

    if frequency_coord.ndim != 1 or frequency_coord.size != n_chan:
        raise ValueError(
            "The frequency coordinate must be one-dimensional and match the "
            f"weight-imaging channel axis: {frequency_coord.shape} versus {n_chan}."
        )

    # The current single-field image gridder maps all input times into one image
    # time plane, matching the cube implementation.
    n_image_time = 1
    frequency_map = np.zeros(n_chan, dtype=np.int64)

    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )

    normalization_role = "uv_sampling_normalization"
    (grid_role,) = GRIDDERS[gridder].grid_uv_sampling_roles.keys() - {
        normalization_role
    }
    # The gridder accumulates into a uv grid or into the point spread function.
    into_image = grid_role == "point_spread_function"

    if into_image:
        if "psf_taylor_order" not in img_xds.coords:
            img_xds.coords["psf_taylor_order"] = np.arange(
                n_psf_taylor_terms, dtype=np.int64
            )
        elif img_xds.sizes["psf_taylor_order"] != n_psf_taylor_terms:
            raise ValueError(
                "Existing psf_taylor_order coordinate has length "
                f"{img_xds.sizes['psf_taylor_order']}, but {n_psf_taylor_terms} "
                "planes were requested."
            )
        # The new arrays take the coordinate of the image they belong to.
        psf_taylor_order = img_xds.coords["psf_taylor_order"].values
    else:
        n_uv = padded_grid_size(
            [img_xds.sizes["l"], img_xds.sizes["m"]],
            fft_padding,
        )
        psf_taylor_order = np.arange(
            n_psf_taylor_terms,
            dtype=np.int64,
        )

    uv_name = image_data_group_out[grid_role]
    norm_name = image_data_group_out[normalization_role]

    if uv_name not in img_xds:
        grid_values, grid_dims, grid_type = GRIDDERS[gridder].new_grid(
            img_xds,
            (n_image_time, n_psf_taylor_terms, n_pol),
            uv_sampling=True,
            fft_padding=fft_padding,
            complex_dtype=complex_dtype,
        )
        img_xds[uv_name] = xr.DataArray(
            grid_values,
            dims=[
                "time",
                "psf_taylor_order",
                "polarization",
                *grid_dims,
            ],
            coords={"psf_taylor_order": psf_taylor_order},
        )
        if grid_type is not None:
            img_xds[uv_name].attrs["type"] = grid_type

        img_xds[norm_name] = xr.DataArray(
            np.zeros(
                (n_image_time, n_psf_taylor_terms, n_pol),
                dtype=np.float64,
            ),
            dims=[
                "time",
                "psf_taylor_order",
                "polarization",
            ],
            coords={"psf_taylor_order": psf_taylor_order},
        )

        modify_data_groups_xds(
            img_xds,
            image_data_group_out_name,
            image_data_group_out,
            description=(
                "Added MT-MFS Taylor-weighted UV-sampling grids with "
                "add_uv_sampling_grid_continuum_single_field."
            ),
        )
    elif into_image:
        image_dims = ("time", "psf_taylor_order", "polarization", "l", "m")
        image_shape = tuple(
            n_psf_taylor_terms if dim == "psf_taylor_order" else img_xds.sizes[dim]
            for dim in image_dims
        )
        if (
            img_xds[uv_name].dims != image_dims
            or img_xds[uv_name].shape != image_shape
            or img_xds[norm_name].shape != image_shape[:3]
        ):
            raise ValueError(
                f"Existing {uv_name} has dimensions {img_xds[uv_name].dims} and "
                f"shape {img_xds[uv_name].shape}; expected {image_dims} and "
                f"{image_shape}."
            )
    else:
        expected_grid_shape = (
            n_image_time,
            n_psf_taylor_terms,
            n_pol,
            n_uv[0],
            n_uv[1],
        )
        if img_xds[uv_name].shape != expected_grid_shape:
            raise ValueError(
                f"Existing {uv_name} has shape {img_xds[uv_name].shape}, "
                f"but {expected_grid_shape} is required."
            )

    target_grid = img_xds[uv_name].values
    target_normalization = img_xds[norm_name].values

    x_frequency = (frequency_coord - reference_frequency) / reference_frequency

    # Reuse the existing continuum channel map. With one image-time plane, each
    # Taylor-order view has the contiguous layout required by the C++ gridder.
    for taylor_order in range(n_psf_taylor_terms):
        taylor_factor = np.power(x_frequency, taylor_order)

        if (
            taylor_order == 0
            and weight_imaging.dtype == np.float64
            and weight_imaging.flags.c_contiguous
        ):
            effective_weight = weight_imaging
        else:
            effective_weight = np.ascontiguousarray(
                weight_imaging * taylor_factor[np.newaxis, np.newaxis, :, np.newaxis]
            )

        grid_view = target_grid[:, taylor_order : taylor_order + 1, ...]
        temporary_normalization = np.zeros(
            (n_image_time, 1, n_pol),
            dtype=np.float64,
        )

        GRIDDERS[gridder].grid_uv_sampling(
            ms_xdt,
            img_xds,
            gcf_xds,
            weights=effective_weight,
            frequency_map=frequency_map,
            grid=grid_view,
            normalization=temporary_normalization,
            ms_data_group_in_name=ms_data_group_in_name,
            fft_padding=fft_padding,
            processing_function_threads=processing_function_threads,
            kernels=kernels,
        )

        # Only order zero defines the common MT-MFS normalization.
        if taylor_order == 0:
            target_normalization[:, 0, ...] += temporary_normalization[:, 0, ...]

    # Every Taylor PSF is normalized by the zeroth-order sum of weights.
    target_normalization[...] = target_normalization[:, 0:1, :]


@shares_param_docs
def make_point_spread_function_mvc_single_field(
    ps_xdt,
    img_xds,
    image_params,
    ms_data_group_in_name="base",
    image_data_group_in_name="residual",
    image_data_group_out_name="residual",
    gridding_kernel_params=None,
    processing_function_threads=1,
    complex_dtype=None,
    input_checked: bool = False,
    *,
    kernels: str | dict | None = None,
):
    """Grid a frequency-resolved PSF cube for an MVC map partition.

    Unlike direct MFS, MVC does not apply Taylor weights during gridding.  Channels use the shared cube nearest-channel policy. Map tasks subsequently
    FFT these planes and form ``2*n_taylor_terms-1`` Taylor Hessian contributions;
    reduction combines the contributions before global normalization.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or mapping
        Processing Set partition containing prepared imaging weights.
    img_xds : xarray.Dataset
        Frequency-resolved MVC image dataset updated with UV-sampling grids.
    image_params : dict
        Image geometry and output coordinates: ``image_size``, ``cell_size``,
        ``phase_direction``, ``time_coords``, ``polarization_coords`` and the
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
        Distributed single-field imagers require exactly one image time plane and
        an explicit ``fft_padding``. Designed kernels, including the default,
        require padding at least 1.05; CASA's fixed kernel permits 1.0.
        Continuum imaging also requires ``frequency_coords``,
        ``n_taylor_terms`` (CASA ``nterms``), and ``reference_frequency`` in Hz.
        ``spectral_reference``
        sets the spectral frame (default ``"lsrk"``). ``primary_beam_model``
        selects ``auto``, ``airy`` or ``casa_airy``; ``list_dish_diameters`` and
        ``list_blockage_diameters`` are arrays in metres,
        ``primary_beam_max_radius_1ghz`` is a radius in radians at 1 GHz, and
        ``primary_beam_ipower`` is the exponent applied to the voltage pattern
        (default 2, the power beam). These primary-beam keys override the inferred
        beam prescription.
    ms_data_group_in_name : str, optional
        Measurement Set data group registering the imaging weights.
    image_data_group_in_name : str, optional
        Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
        ``"mask"``) roles name the input data variables.  Datasets without
        data groups fall back to the conventional ``"SKY"`` variable.
    image_data_group_out_name : str, optional
        Output image data-group name.
    gridding_kernel_params : dict, optional
        The gridding convolution kernel the gridder and degridder use:
        ``type`` (``"prolate_spheroidal_casa"``, Schwab's rational
        approximation of the ``m = 6``, ``alpha = 1`` function with its
        analytic correction, the kernel CASA uses; ``"prolate_spheroidal"``,
        the generalised prolate spheroidal function of Schwab 1984 with its
        bandwidth and weight exponent chosen for the image region the
        ``fft_padding`` keeps; ``"exponential_semicircle"``, the modified
        exponential of a semicircle of Barnett et al. 2019 and Arras et al.
        2021 shaped for that region; or
        ``"least_misfit"``, the table that minimises the map error over that
        region for the lookup used, after Ye et al. 2020), ``support`` (the
        odd number of grid points the kernel spans along one axis; 7 for the
        ``prolate_spheroidal_casa`` kernel, any odd number from 3 for the others),
        ``oversampling`` (samples of the kernel table per uv cell) and
        ``interpolation`` (how the gridders read the table at a stencil
        point: ``"nearest"`` takes the nearest sample, so the lookup error,
        and with it the floor the imaging cycle converges to, falls as 1 over
        the oversampling; ``"linear"`` interpolates the two neighbouring
        samples and the error falls as 1 over its square). Missing keys take
        the defaults ``{"type": "least_misfit", "support": 9,
        "oversampling": 300, "interpolation": "linear"}``, the kernel RADPS
        Memo 13a selects for kernel errors of at most 0.1 sigma at a dynamic
        range of 1e4 (its table for ``fft_padding`` 1.2 ships with the
        package, other paddings solve it at run time); ``None`` is all
        defaults. With the type ``"prolate_spheroidal_casa"`` missing keys
        take CASA's values instead, so that type alone is CASA's kernel and
        sampling, ``{"type": "prolate_spheroidal_casa", "support": 7,
        "oversampling": 100, "interpolation": "nearest"}``, with Schwab's
        analytic correction. A ``prolate_spheroidal``,
        ``exponential_semicircle`` or ``least_misfit`` kernel whose image
        plane correction falls below 1e-6 of its centre value at the edge of
        the image kept (a support too large for the ``fft_padding``, e.g. 17
        at 1.05) is refused. The kernel of the
        former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
        not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
        uses no kernel: ``gridding_kernel_params`` must then be ``None``.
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
    complex_dtype : numpy.dtype or None, optional
        Complex dtype of the UV-sampling grids.

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.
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
    img_xds : xarray.Dataset
        Dataset containing frequency-resolved ``UV_SAMPLING`` and
        ``UV_SAMPLING_NORMALIZATION`` arrays.
    return_df : pandas.DataFrame
        One-row timing dataframe for kernel creation, visibility filtering, and
        UV-sampling gridding.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    from astroviper.processing_functions.imaging.gridders.anti_alias.gridder_anti_alias import (
        GridderAntiAlias,
    )
    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        make_gridding_kernel,
    )
    from astroviper.processing_functions.imaging.utils import drop_auto_correlations
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        get_frequency_map,
    )

    # Validate the shared cube nearest-channel policy before gridding.
    for ms_xdt in ps_xdt.values():
        get_frequency_map(img_xds, ms_xdt)

    if complex_dtype is None:
        complex_dtype = np.complex128

    start = time.time()
    cgk_1D = make_gridding_kernel(gridding_kernel_params, image_params["fft_padding"])
    T_gcf = time.time() - start

    T_vis_mask = 0.0
    T_uv_sampling_grid = 0.0

    for _, ms_xdt in ps_xdt.items():
        start = time.time()
        drop_auto_correlations(ms_xdt)
        T_vis_mask += time.time() - start

        start = time.time()
        add_uv_sampling_grid_single_field(
            ms_xdt,
            cgk_1D,
            img_xds,
            ms_data_group_in_name=ms_data_group_in_name,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            image_data_group_out_modified=dict(GridderAntiAlias.grid_uv_sampling_roles),
            overwrite=True,
            fft_padding=image_params["fft_padding"],
            processing_function_threads=processing_function_threads,
            complex_dtype=complex_dtype,
            frequency_map=get_frequency_map(img_xds, ms_xdt),
            n_frequency_planes=img_xds.sizes["frequency"],
            kernels=kernels,
        )
        T_uv_sampling_grid += time.time() - start

    return_df = pd.DataFrame(
        {
            "T_gcf": [T_gcf],
            "T_vis_mask": [T_vis_mask],
            "T_uv_sampling_grid": [T_uv_sampling_grid],
        }
    )

    return img_xds, return_df


@shares_param_docs
def make_point_spread_function_continuum_single_field(
    ps_xdt,
    img_xds,
    image_params,
    n_taylor_terms=None,
    reference_frequency=None,
    ms_data_group_in_name="base",
    image_data_group_in_name="residual",
    image_data_group_out_name="residual",
    image_data_variables_keep=None,
    gridding_kernel_params=None,
    processing_function_threads=1,
    fft_backend="pyfftw",
    complex_dtype=None,
    input_checked: bool = False,
    gridder="anti_alias",
    *,
    kernels: str | dict | None = None,
):
    """Build the MT-MFS Taylor UV-sampling stack for one continuum-imaging chunk.

    For ``n_taylor_terms`` sky-model Taylor coefficients, this function produces

    ``2 * n_taylor_terms - 1``

    PSF/Hessian Taylor orders.  Each measurement-set channel is weighted by
    ``((nu - nu0) / nu0)**k`` before gridding order ``k``.  The reference
    frequency ``nu0`` must be supplied globally in ``image_params`` and must be
    identical for every distributed frequency chunk.

    With ``gridder="direct_fourier_transform"`` the orders are the exact
    direct Fourier transforms of the weighted imaging weights, w term
    included, over the unpadded image, still to be normalised
    (:class:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.gridder_direct_fourier_transform.GridderDirectFourierTransform`);
    no ``UV_SAMPLING`` grid is made.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or mapping
        Processing Set partition containing prepared imaging weights.
    img_xds : xarray.Dataset
        Continuum image dataset updated with Taylor UV-sampling grids.
    image_params : dict
        Image geometry and output coordinates: ``image_size``, ``cell_size``,
        ``phase_direction``, ``time_coords``, ``polarization_coords`` and the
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
        Distributed single-field imagers require exactly one image time plane and
        an explicit ``fft_padding``. Designed kernels, including the default,
        require padding at least 1.05; CASA's fixed kernel permits 1.0.
        Continuum imaging also requires ``frequency_coords``,
        ``n_taylor_terms`` (CASA ``nterms``), and ``reference_frequency`` in Hz.
        ``spectral_reference``
        sets the spectral frame (default ``"lsrk"``). ``primary_beam_model``
        selects ``auto``, ``airy`` or ``casa_airy``; ``list_dish_diameters`` and
        ``list_blockage_diameters`` are arrays in metres,
        ``primary_beam_max_radius_1ghz`` is a radius in radians at 1 GHz, and
        ``primary_beam_ipower`` is the exponent applied to the voltage pattern
        (default 2, the power beam). These primary-beam keys override the inferred
        beam prescription.
    n_taylor_terms : int or None, optional
        Number of sky-model Taylor coefficients; defaults to ``image_params``.
    reference_frequency : float or None, optional
        Taylor reference frequency in Hz; defaults to ``image_params``.
    ms_data_group_in_name : str, optional
        Measurement Set data group registering the imaging weights.
    image_data_group_in_name : str, optional
        Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
        ``"mask"``) roles name the input data variables.  Datasets without
        data groups fall back to the conventional ``"SKY"`` variable.
    image_data_group_out_name : str, optional
        Output image data-group name.
    image_data_variables_keep : list of str or None, optional
        Logical image-variable keys to retain on disk (e.g. ``"sky_residual"``,
        ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``).
        The distributed cube writer does not publish UV grids; standalone
        processing functions may retain their working grids in memory.
    gridding_kernel_params : dict, optional
        The gridding convolution kernel the gridder and degridder use:
        ``type`` (``"prolate_spheroidal_casa"``, Schwab's rational
        approximation of the ``m = 6``, ``alpha = 1`` function with its
        analytic correction, the kernel CASA uses; ``"prolate_spheroidal"``,
        the generalised prolate spheroidal function of Schwab 1984 with its
        bandwidth and weight exponent chosen for the image region the
        ``fft_padding`` keeps; ``"exponential_semicircle"``, the modified
        exponential of a semicircle of Barnett et al. 2019 and Arras et al.
        2021 shaped for that region; or
        ``"least_misfit"``, the table that minimises the map error over that
        region for the lookup used, after Ye et al. 2020), ``support`` (the
        odd number of grid points the kernel spans along one axis; 7 for the
        ``prolate_spheroidal_casa`` kernel, any odd number from 3 for the others),
        ``oversampling`` (samples of the kernel table per uv cell) and
        ``interpolation`` (how the gridders read the table at a stencil
        point: ``"nearest"`` takes the nearest sample, so the lookup error,
        and with it the floor the imaging cycle converges to, falls as 1 over
        the oversampling; ``"linear"`` interpolates the two neighbouring
        samples and the error falls as 1 over its square). Missing keys take
        the defaults ``{"type": "least_misfit", "support": 9,
        "oversampling": 300, "interpolation": "linear"}``, the kernel RADPS
        Memo 13a selects for kernel errors of at most 0.1 sigma at a dynamic
        range of 1e4 (its table for ``fft_padding`` 1.2 ships with the
        package, other paddings solve it at run time); ``None`` is all
        defaults. With the type ``"prolate_spheroidal_casa"`` missing keys
        take CASA's values instead, so that type alone is CASA's kernel and
        sampling, ``{"type": "prolate_spheroidal_casa", "support": 7,
        "oversampling": 100, "interpolation": "nearest"}``, with Schwab's
        analytic correction. A ``prolate_spheroidal``,
        ``exponential_semicircle`` or ``least_misfit`` kernel whose image
        plane correction falls below 1e-6 of its centre value at the edge of
        the image kept (a support too large for the ``fft_padding``, e.g. 17
        at 1.05) is refused. The kernel of the
        former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
        not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
        uses no kernel: ``gridding_kernel_params`` must then be ``None``.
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
    fft_backend : str, optional
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    complex_dtype : numpy.dtype or None, optional
        Complex dtype of the UV-sampling grids.

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default), convolutional gridding with the
        anti-aliasing kernel of ``gridding_kernel_params`` (by default the
        ``least_misfit`` kernel of support 9, oversampling 300 and linear
        lookup), or ``"direct_fourier_transform"``, which replaces the gridding
        and the FFTs by the exact direct Fourier transform over the unpadded
        image, w term included: with the phase
        ``2 pi (u l + v m + w (n - 1))`` and ``n = sqrt(1 - l**2 - m**2)``, the
        model visibilities are ``sum M exp(+i phase) / n`` over the model pixels
        and the image is ``n sum W V exp(-i phase) / sum W`` over the samples,
        the measurement equation of ``simulate_processing_set``. It uses no
        kernel and no ``fft_padding``. Its cost is proportional to the samples
        times the image pixels (30 to 40 s per residual update of 451,500
        samples, four correlations and 160 x 160 pixels on one core), so give
        it several ``processing_function_threads``; its results do not depend
        on their number. Its ``VISIBILITY_NORMALIZATION`` and
        ``UV_SAMPLING_NORMALIZATION`` hold the sum of the imaging weights, the
        anti-alias gridder's that sum times the kernel's stencil sums.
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
    img_xds : xarray.Dataset
        Image dataset containing ``UV_SAMPLING``,
        ``UV_SAMPLING_NORMALIZATION`` with a
        ``psf_taylor_order`` dimension.
    return_df : pandas.DataFrame
        One-row timing frame with ``T_gcf``, ``T_vis_mask``,
        and ``T_uv_sampling_grid``.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        make_gridding_kernel,
    )
    from astroviper.processing_functions.imaging.utils import drop_auto_correlations

    if complex_dtype is None:
        complex_dtype = np.complex128
    if image_data_variables_keep is None:
        image_data_variables_keep = []

    # Work on a local copy so that this function does not modify the caller's
    # image-parameter dictionary.
    image_params = copy.deepcopy(image_params)

    # Support both explicit keyword arguments and values stored in image_params.
    if n_taylor_terms is not None:
        image_params["n_taylor_terms"] = int(n_taylor_terms)

    if reference_frequency is not None:
        image_params["reference_frequency"] = float(reference_frequency)

    n_psf_taylor_terms = 2 * image_params["n_taylor_terms"] - 1
    reference_frequency = float(
        np.asarray(image_params["reference_frequency"]).reshape(())
    )

    if "point_spread_function" in GRIDDERS[gridder].grid_uv_sampling_roles:
        # The gridder accumulates into the point spread functions themselves.
        data_group = img_xds.attrs["data_groups"].get(image_data_group_out_name, {})
        image_name = data_group.get(
            "point_spread_function",
            GRIDDERS[gridder].grid_uv_sampling_roles["point_spread_function"],
        )
        if image_name in img_xds:
            img_xds.xr_img.delete_data_variables(variables=[image_name])

    start = time.time()
    if "anti_alias" in GRIDDERS[gridder].gcf_terms:
        fft_padding = image_params["fft_padding"]
        gcf_xds = make_gridding_kernel(gridding_kernel_params, fft_padding)
    else:
        fft_padding = None
        gcf_xds = None
    T_gcf = time.time() - start

    T_vis_mask = 0.0
    T_uv_sampling_grid = 0.0

    for _, ms_xdt in ps_xdt.items():
        start = time.time()
        drop_auto_correlations(ms_xdt)
        T_vis_mask += time.time() - start

        start = time.time()
        add_uv_sampling_grid_continuum_single_field(
            ms_xdt,
            gcf_xds,
            img_xds,
            n_psf_taylor_terms=n_psf_taylor_terms,
            reference_frequency=reference_frequency,
            ms_data_group_in_name=ms_data_group_in_name,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            image_data_group_out_modified=dict(
                GRIDDERS[gridder].grid_uv_sampling_roles
            ),
            overwrite=True,
            fft_padding=fft_padding,
            processing_function_threads=processing_function_threads,
            complex_dtype=complex_dtype,
            input_checked=True,
            gridder=gridder,
            kernels=kernels,
        )
        T_uv_sampling_grid += time.time() - start

    return_df = pd.DataFrame(
        {
            "T_gcf": [T_gcf],
            "T_vis_mask": [T_vis_mask],
            "T_uv_sampling_grid": [T_uv_sampling_grid],
            # "T_fft_norm": [T_fft_norm],
        }
    )

    return img_xds, return_df
