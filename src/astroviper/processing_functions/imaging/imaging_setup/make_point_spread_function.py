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

import time

import numpy as np
import pandas as pd
import xarray as xr

from astroviper.processing_functions.imaging.utils.shared_planes import (
    share_equal_planes,
)
from astroviper.utils.data_tree import release_data_tree
from astroviper.utils.param_docs import shares_param_docs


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
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Accumulate the UV-sampling grid for a single-field observation into an image dataset.

    Reads imaging weights from ``ms_xdt``, grids them onto the UV plane using a
    separable 1-D convolutional gridding kernel (``gcf_xds``), and accumulates
    the result into ``img_xds``.  The UV-sampling grid and its normalization
    (sum of weights) are stored as new data variables in ``img_xds``, and a
    corresponding output data group is registered via
    :func:`~astroviper.utils.data_group_tools.modify_data_groups_xds`.

    ``gridder`` names the gridder; the default is the separable anti-aliasing
    gridder (the standard gridder in CASA).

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
        per-polarization sum of imaging weights (all gridders but
        ``"anti_alias"`` accumulate into the role ``"point_spread_function"`` in
        place of ``"uv_sampling"``).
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
        ``"anti_alias"``, ``"w_projection"`` or ``"direct_fourier_transform"``,
        which uses neither ``gcf_xds`` nor ``fft_padding``.
    frequency_map : numpy.ndarray
        Integer image channel of every channel of ``ms_xdt``: for a cube the
        map of
        :func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.get_frequency_map`;
        all zeros (with ``n_frequency_planes`` 1) collapses the channels onto
        one image channel.
    n_frequency_planes : int
        Number of image channels of the arrays created on the first call.
    fft_backend : str, optional
        FFT library (see :mod:`astroviper.processing_functions.fft`) of a gridder
        that makes its FFTs in ``grid_uv_sampling``.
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
    """
    from astroviper.processing_functions.imaging.residual_update.make_visibility_grid import (
        add_grid_single_field,
    )

    add_grid_single_field(
        {"": ms_xdt},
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
        uv_sampling=True,
        fft_backend=fft_backend,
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
    fft_backend="scipy",
    complex_dtype=None,
    gridder="anti_alias",
    *,
    kernels: str | dict | None = None,
    copy_equal_planes: bool = False,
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
    (:class:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.gridder_direct_fourier_transform.GridderDirectFourierTransform`),
    and with ``gridder="w_projection"`` the same to the error of the gridding
    kernel; no ``UV_SAMPLING`` grid is made.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Processing set whose measurement sets are gridded.  Auto-correlations
        are dropped in place.
    img_xds : xarray.Dataset
        Image dataset to populate.  The data group ``image_data_group_out_name``
        must already exist. Changed in place: ``UV_SAMPLING`` and
        ``POINT_SPREAD_FUNCTION`` are added.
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
        ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``, ``"mask"``).
        The distributed cube writer does not publish UV grids; standalone
        processing functions may retain their working grids in memory. If the sky
        model can have a list of point sources (``max_point_sources``), the
        distributed applications add ``"point_source_flux"`` and
        ``"point_source_ra_dec"``: the pixels of the model do not hold them.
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
        at 1.05) is refused. ``"w_projection"`` divides by the corrections of
        three axes and refuses narrower kernels, e.g. a support of 13 at 1.05.
        The kernel of the
        former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
        not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
        uses no kernel: ``gridding_kernel_params`` must then be ``None``.
        For ``"aw_projection"`` and ``"a_projection"`` this is the kernel of the point
        spread function only. They have other keys for the images of the sky.
        ``mueller_selection`` is the beam that they give to the data: ``None``
        (default) for one round beam for all antennas and correlations, or a list of
        elements of the Mueller matrix, 0 to 15, for the Jones matrices of the beam
        models. The round beam is the right choice for most images: the weight matrix
        and the prediction of the sky model have the Jones matrices in any case, so
        the sky is the same. With Jones matrices in the gridder an image of the VLASS
        takes 5 to 7 times as long, and their table needs up to 0.07 GB for each
        channel and pair of beam models. Where the image reaches the end of beams that
        turn on the sky, they need a ``min_psf_fraction`` of 0.33 or more (the default
        with beam models is 0.5). Dishes of two sizes need them if a
        ``primary_beam_limit`` below 0.05 lets in sources near the first null of the
        large dishes: with the round beam the cycles stop there, with a few 1e-3 of the
        brightest source left. All 16 elements always work. A part of them needs
        circular receptors, the elements 0, 5, 10 and 15 (0 and 15 for two
        correlations), and with an element ``(ab, cd)`` also ``(ba, dc)``.
        ``n_w_layers``, for ``"aw_projection"`` only, is the number of w layers. It
        changes the time and the memory, not the result, and ``None`` (default)
        chooses it from the data.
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
        ``"anti_alias"`` (the default) only while ``|w| (1 - n)``, the phase
        error in turns, is small over the image (``w`` in wavelengths,
        ``n = sqrt(1 - l**2 - m**2)``), ``"w_projection"`` otherwise, and
        ``"direct_fourier_transform"`` as the exact reference for small images.
        ``"anti_alias"`` is convolutional gridding with the anti-aliasing kernel
        of ``gridding_kernel_params`` (by default the ``least_misfit`` kernel of
        support 9, oversampling 300 and linear lookup), without a w term.
        ``"w_projection"`` convolves with that kernel along ``w`` too, onto
        layers of constant ``w``, and agrees with ``"direct_fourier_transform"``
        to the error of the kernel: about 1e-5 of a source with the default
        kernel, 5e-7 with an ``exponential_semicircle`` of support 13 and
        oversampling 10000 (both at ``fft_padding`` 1.2), but 1e-2 with CASA's
        kernel, also at the phase centre. Every sample is gridded onto as many
        layers as the support of the kernel. There is one FFT of the padded image
        for each layer, image plane and measurement set, so a continuum image of
        16 spectral windows takes 16 times the FFTs of one. The layers are about
        ``max(fft_padding, 1.2) (w_max - w_min) max(1 - n)`` plus the support of
        the kernel. ``"direct_fourier_transform"`` replaces the gridding and the FFTs
        by the exact direct Fourier transform over the unpadded image: with the
        phase ``2 pi (u l + v m + w (n - 1))``, the model visibilities are
        ``sum M exp(+i phase) / n`` over the model pixels and the image is
        ``n sum W V exp(-i phase) / sum W`` over the samples, so that a source of
        flux density ``S`` has the value ``n S``. It uses no kernel and no
        ``fft_padding``. Its cost is proportional to the samples times the image
        pixels (30 to 40 s per residual update of 451,500 samples, four
        correlations and 160 x 160 pixels on one core), so give it several
        ``processing_function_threads``; its results do not depend on their
        number. Its ``VISIBILITY_NORMALIZATION`` and ``UV_SAMPLING_NORMALIZATION``
        hold the sum of the imaging weights, those of the other gridders that sum
        times the kernel's stencil sums.
        Two more gridders need ``beam_models``. ``"aw_projection"`` gives each
        visibility the beam of its two antennas while it grids it, with the ``w``
        term, and ``"a_projection"`` does it without the ``w`` term, for short
        baselines. They image the data of many pointings together: the beam is the
        weight of a pointing in the image, and the weight matrix takes it out again.
        With their default, a round beam, the image ends at the first minimum of the
        beams. A strong source beyond it cannot be cleaned, and its pattern stays in
        the image: give it in ``sky_components``, or image a single field with
        ``"w_projection"`` and a low ``primary_beam_limit``. Their normalization is
        the sum of the imaging weights.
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
    copy_equal_planes : bool, optional
        If the imaging weights are equal in all correlations (``NaN`` at the same
        samples), make the PSF of the first correlation only, for all of them.
        This saves their FFTs, and all planes have the same bits. Made one by one with
        several threads they differ by rounding errors. ``False`` (default) makes every
        plane by itself.
        In both cases planes with the same bits are one plane in memory: the
        ``point_spread_function`` is then a read-only view of it for all correlations.

    Returns
    -------
    return_df : pandas.DataFrame
        One-row timing frame with the ``T_gcf``, ``T_vis_mask``,
        ``T_uv_sampling_grid`` and ``T_fft_norm`` columns.

    See Also
    --------
    astroviper.processing_functions.imaging.primary_beam.make_primary_beam.make_primary_beam_single_field
    """

    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.utils import drop_auto_correlations

    if complex_dtype is None:
        complex_dtype = np.complex128
    if image_data_variables_keep is None:
        image_data_variables_keep = []

    image_of_all = None
    if copy_equal_planes:
        for ms_xdt in ps_xdt.values():
            drop_auto_correlations(ms_xdt)
        if _correlation_weights_equal(ps_xdt, ms_data_group_in_name):
            ps_xdt = first_correlation(ps_xdt, img_xds, ms_data_group_in_name)
            image_of_all = img_xds
            img_xds = img_xds.drop_vars(img_xds.data_vars).isel(
                polarization=slice(0, 1)
            )

    timing_df = grid_point_spread_function_single_field(
        ps_xdt,
        img_xds,
        image_params,
        ms_data_group_in_name=ms_data_group_in_name,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        gridding_kernel_params=gridding_kernel_params,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        complex_dtype=complex_dtype,
        gridder=gridder,
        kernels=kernels,
    )

    T_start_fft_norm = time.time()
    GRIDDERS[gridder].uv_to_image(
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
        gcf_xds=GRIDDERS[gridder].make_gcf_xds(
            gridding_kernel_params, image_params.get("fft_padding")
        ),
        kernels=kernels,
    )
    if image_of_all is not None:
        _show_to_all_correlations(img_xds, image_of_all)
    else:
        name = img_xds.attrs["data_groups"][image_data_group_out_name][
            "point_spread_function"
        ]
        cube = img_xds[name].transpose("time", "frequency", "polarization", "l", "m")
        img_xds[name] = cube.copy(
            data=share_equal_planes(cube.values, processing_function_threads)
        )
    timing_df["T_fft_norm"] = time.time() - T_start_fft_norm
    return timing_df


def grid_point_spread_function_single_field(
    ps_xdt,
    img_xds,
    image_params,
    *,
    ms_data_group_in_name,
    image_data_group_in_name,
    image_data_group_out_name,
    gridding_kernel_params,
    processing_function_threads,
    complex_dtype,
    gridder,
    n_psf_taylor_terms=None,
    reference_frequency=None,
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Accumulate the arrays that the point spread function is made from.

    Grids the imaging weights of every measurement set, without the
    autocorrelations, into the arrays of the gridder's
    ``grid_uv_sampling_roles``: one plane per image channel, or with
    ``n_psf_taylor_terms`` one plane per Taylor term over all channels. The
    gridder's ``uv_to_image`` makes the point spread function of them.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Processing set. Changed in place: the autocorrelations are dropped.
    img_xds : xarray.Dataset
        Image dataset. Changed in place: the arrays are added.
    image_params : dict
        Image geometry; ``fft_padding`` is read.
    ms_data_group_in_name, image_data_group_in_name, image_data_group_out_name, gridding_kernel_params, processing_function_threads, fft_backend, complex_dtype, gridder
        As for :func:`make_point_spread_function_single_field`.
    n_psf_taylor_terms : int, optional
        Number of Taylor terms of the point spread function.
    reference_frequency : float, optional
        Reference frequency of the Taylor terms in Hz.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    pandas.DataFrame
        One row of timings: ``T_gcf``, ``T_vis_mask`` and
        ``T_uv_sampling_grid``.
    """

    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.residual_update.make_visibility_grid import (
        add_grid_single_field,
        add_taylor_grid_single_field,
        delete_accumulated_grid,
        grid_processing_set,
    )
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        get_frequency_map,
    )

    start = time.time()
    fft_padding = image_params.get("fft_padding")
    gcf_xds = GRIDDERS[gridder].make_gcf_xds(gridding_kernel_params, fft_padding)
    T_gcf = time.time() - start

    delete_accumulated_grid(
        img_xds, gridder, image_data_group_out_name, uv_sampling=True
    )
    settings = {
        "ms_data_group_in_name": ms_data_group_in_name,
        "image_data_group_in_name": image_data_group_in_name,
        "image_data_group_out_name": image_data_group_out_name,
        "image_data_group_out_modified": None,
        "overwrite": True,
        "fft_padding": fft_padding,
        "processing_function_threads": processing_function_threads,
        "fft_backend": fft_backend,
        "complex_dtype": complex_dtype,
        "gridder": gridder,
        "uv_sampling": True,
    }

    def add_grid(ps_xdt):
        if n_psf_taylor_terms is None:
            add_grid_single_field(
                ps_xdt,
                gcf_xds,
                img_xds,
                frequency_map={
                    name: get_frequency_map(img_xds, ms_xdt)
                    for name, ms_xdt in ps_xdt.items()
                },
                n_frequency_planes=img_xds.sizes["frequency"],
                kernels=kernels,
                **settings,
            )
        else:
            add_taylor_grid_single_field(
                ps_xdt,
                gcf_xds,
                img_xds,
                plane_dim="psf_taylor_order",
                n_planes=n_psf_taylor_terms,
                reference_frequency=reference_frequency,
                kernels=kernels,
                **settings,
            )

    T_vis_mask, T_uv_sampling_grid = grid_processing_set(ps_xdt, add_grid)
    return pd.DataFrame(
        {
            "T_gcf": [T_gcf],
            "T_vis_mask": [T_vis_mask],
            "T_uv_sampling_grid": [T_uv_sampling_grid],
        }
    )


@shares_param_docs
def make_subtraction_point_spread_function_single_field(
    ps_xdt,
    img_xds,
    image_params,
    correlation_coords,
    ms_data_group_in_name="base",
    gridding_kernel_params=None,
    processing_function_threads=1,
    fft_backend="scipy",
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
        at 1.05) is refused. ``"w_projection"`` divides by the corrections of
        three axes and refuses narrower kernels, e.g. a support of 13 at 1.05.
        The kernel of the
        former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
        not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
        uses no kernel: ``gridding_kernel_params`` must then be ``None``.
        For ``"aw_projection"`` and ``"a_projection"`` this is the kernel of the point
        spread function only. They have other keys for the images of the sky.
        ``mueller_selection`` is the beam that they give to the data: ``None``
        (default) for one round beam for all antennas and correlations, or a list of
        elements of the Mueller matrix, 0 to 15, for the Jones matrices of the beam
        models. The round beam is the right choice for most images: the weight matrix
        and the prediction of the sky model have the Jones matrices in any case, so
        the sky is the same. With Jones matrices in the gridder an image of the VLASS
        takes 5 to 7 times as long, and their table needs up to 0.07 GB for each
        channel and pair of beam models. Where the image reaches the end of beams that
        turn on the sky, they need a ``min_psf_fraction`` of 0.33 or more (the default
        with beam models is 0.5). Dishes of two sizes need them if a
        ``primary_beam_limit`` below 0.05 lets in sources near the first null of the
        large dishes: with the round beam the cycles stop there, with a few 1e-3 of the
        brightest source left. All 16 elements always work. A part of them needs
        circular receptors, the elements 0, 5, 10 and 15 (0 and 15 for two
        correlations), and with an element ``(ab, cd)`` also ``(ba, dc)``.
        ``n_w_layers``, for ``"aw_projection"`` only, is the number of w layers. It
        changes the time and the memory, not the result, and ``None`` (default)
        chooses it from the data.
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
        ``"anti_alias"`` (the default) only while ``|w| (1 - n)``, the phase
        error in turns, is small over the image (``w`` in wavelengths,
        ``n = sqrt(1 - l**2 - m**2)``), ``"w_projection"`` otherwise, and
        ``"direct_fourier_transform"`` as the exact reference for small images.
        ``"anti_alias"`` is convolutional gridding with the anti-aliasing kernel
        of ``gridding_kernel_params`` (by default the ``least_misfit`` kernel of
        support 9, oversampling 300 and linear lookup), without a w term.
        ``"w_projection"`` convolves with that kernel along ``w`` too, onto
        layers of constant ``w``, and agrees with ``"direct_fourier_transform"``
        to the error of the kernel: about 1e-5 of a source with the default
        kernel, 5e-7 with an ``exponential_semicircle`` of support 13 and
        oversampling 10000 (both at ``fft_padding`` 1.2), but 1e-2 with CASA's
        kernel, also at the phase centre. Every sample is gridded onto as many
        layers as the support of the kernel. There is one FFT of the padded image
        for each layer, image plane and measurement set, so a continuum image of
        16 spectral windows takes 16 times the FFTs of one. The layers are about
        ``max(fft_padding, 1.2) (w_max - w_min) max(1 - n)`` plus the support of
        the kernel. ``"direct_fourier_transform"`` replaces the gridding and the FFTs
        by the exact direct Fourier transform over the unpadded image: with the
        phase ``2 pi (u l + v m + w (n - 1))``, the model visibilities are
        ``sum M exp(+i phase) / n`` over the model pixels and the image is
        ``n sum W V exp(-i phase) / sum W`` over the samples, so that a source of
        flux density ``S`` has the value ``n S``. It uses no kernel and no
        ``fft_padding``. Its cost is proportional to the samples times the image
        pixels (30 to 40 s per residual update of 451,500 samples, four
        correlations and 160 x 160 pixels on one core), so give it several
        ``processing_function_threads``; its results do not depend on their
        number. Its ``VISIBILITY_NORMALIZATION`` and ``UV_SAMPLING_NORMALIZATION``
        hold the sum of the imaging weights, those of the other gridders that sum
        times the kernel's stencil sums.
        Two more gridders need ``beam_models``. ``"aw_projection"`` gives each
        visibility the beam of its two antennas while it grids it, with the ``w``
        term, and ``"a_projection"`` does it without the ``w`` term, for short
        baselines. They image the data of many pointings together: the beam is the
        weight of a pointing in the image, and the weight matrix takes it out again.
        With their default, a round beam, the image ends at the first minimum of the
        beams. A strong source beyond it cannot be cleaned, and its pattern stays in
        the image: give it in ``sky_components``, or image a single field with
        ``"w_projection"`` and a low ``primary_beam_limit``. Their normalization is
        the sum of the imaging weights.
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
    if made_once:
        ps_xdt = first_correlation(ps_xdt, psf_xds, ms_data_group_in_name)
        psf_xds = psf_xds.isel(polarization=slice(0, 1))
    psf_xds.frequency.attrs.update(img_xds.frequency.attrs)
    psf_xds.attrs["type"] = "image_dataset"
    psf_xds.xr_img.add_data_group(
        new_data_group_name="residual",
        new_data_group={"description": "PSF of twice the image size."},
    )
    return_df = make_point_spread_function_single_field(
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
        shape = (*point_spread_function.shape[:2], n_correlation, *image_size)
        point_spread_function = np.broadcast_to(point_spread_function, shape)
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


def first_correlation(ps_xdt, img_xds, ms_data_group_in_name):
    """``{ms_name: measurement set}`` of ``ps_xdt`` (a processing set or, as
    the node task hands it over, a dict of measurement sets) with the correlation
    of the first plane of ``img_xds`` alone: views of its arrays, except the
    imaging weights, a C-contiguous copy for the gridders. ``img_xds`` has all
    correlations of the data, and each measurement set can have them in another
    order."""
    from astroviper.processing_functions.imaging.utils.plane_mapping import (
        get_polarization_map,
    )

    first = {}
    for ms_name, ms_xdt in ps_xdt.items():
        position = get_polarization_map(img_xds, ms_xdt).tolist().index(0)
        ms_first = ms_xdt.isel(polarization=slice(position, position + 1))
        # The PSF needs no sub-datasets: their links to ``ms_first`` would keep its
        # weights in memory until a full garbage collection.
        release_data_tree(ms_first)
        name = ms_first.attrs["data_groups"][ms_data_group_in_name]["weight_imaging"]
        ms_first[name] = ms_first[name].copy(
            data=np.ascontiguousarray(ms_first[name].values)
        )
        first[ms_name] = ms_first
    return first


def _show_to_all_correlations(plane_xds, img_xds):
    """Give every correlation of ``img_xds`` the arrays of ``plane_xds``, which has one, as
    read-only views."""
    for name, plane in plane_xds.data_vars.items():
        shape = list(plane.shape)
        shape[plane.get_axis_num("polarization")] = img_xds.sizes["polarization"]
        img_xds[name] = plane.dims, np.broadcast_to(plane.values, shape), plane.attrs
    img_xds.attrs["data_groups"] = plane_xds.attrs["data_groups"]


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
    fft_backend: str = "scipy",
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
    fft_backend : str, optional
        FFT library (see :mod:`astroviper.processing_functions.fft`) of a gridder
        that makes its FFTs in ``grid_uv_sampling``.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    input_checked : bool, optional
        Whether an upper layer has validated this unchanged configuration.
        Direct calls default to False.
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default), or ``"w_projection"`` or
        ``"direct_fourier_transform"``, which accumulate into the point spread
        function itself; the last uses neither ``gcf_xds`` nor ``fft_padding``.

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

    from astroviper.processing_functions.imaging.residual_update.make_visibility_grid import (
        add_taylor_grid_single_field,
    )

    add_taylor_grid_single_field(
        {"": ms_xdt},
        gcf_xds,
        img_xds,
        plane_dim="psf_taylor_order",
        n_planes=n_psf_taylor_terms,
        reference_frequency=reference_frequency,
        ms_data_group_in_name=ms_data_group_in_name,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
        fft_padding=fft_padding,
        processing_function_threads=processing_function_threads,
        complex_dtype=complex_dtype,
        gridder=gridder,
        uv_sampling=True,
        fft_backend=fft_backend,
        kernels=kernels,
    )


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
    fft_backend="scipy",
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
    (:class:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.gridder_direct_fourier_transform.GridderDirectFourierTransform`),
    and with ``gridder="w_projection"`` the same to the error of the gridding
    kernel; no ``UV_SAMPLING`` grid is made.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or mapping
        Processing Set partition containing prepared imaging weights.
    img_xds : xarray.Dataset
        Continuum image dataset updated with Taylor UV-sampling grids.
        Changed in place: ``UV_SAMPLING`` and ``UV_SAMPLING_NORMALIZATION``,
        with a ``psf_taylor_order`` dimension, are added.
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
        Continuum imaging also requires
        ``n_taylor_terms`` (CASA ``nterms``) and ``reference_frequency`` in Hz.
        ``spectral_reference``
        sets the spectral frame (default ``"lsrk"``). ``taylor_variable`` is the
        variable ``x`` of the Taylor terms: ``"frequency"`` (default), ``nu /
        reference_frequency - 1``, or, only for the imager with beam models of the
        antennas, ``"log_frequency"``, ``ln(nu / reference_frequency)``. That imager
        refuses the keys that follow, of a round beam. ``primary_beam_model``
        selects ``airy`` (default) or ``casa_airy``; ``list_dish_diameters`` and
        ``list_blockage_diameters`` are arrays in metres,
        ``primary_beam_max_radius_1ghz`` is a radius in radians at 1 GHz, and
        ``primary_beam_ipower`` is the exponent applied to the voltage pattern
        (default 2, the power beam). A diameter that is left out is that of the
        antennas of the data
        (:func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_diameters`).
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
        ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``, ``"mask"``).
        The distributed cube writer does not publish UV grids; standalone
        processing functions may retain their working grids in memory. If the sky
        model can have a list of point sources (``max_point_sources``), the
        distributed applications add ``"point_source_flux"`` and
        ``"point_source_ra_dec"``: the pixels of the model do not hold them.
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
        at 1.05) is refused. ``"w_projection"`` divides by the corrections of
        three axes and refuses narrower kernels, e.g. a support of 13 at 1.05.
        The kernel of the
        former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
        not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
        uses no kernel: ``gridding_kernel_params`` must then be ``None``.
        For ``"aw_projection"`` and ``"a_projection"`` this is the kernel of the point
        spread function only. They have other keys for the images of the sky.
        ``mueller_selection`` is the beam that they give to the data: ``None``
        (default) for one round beam for all antennas and correlations, or a list of
        elements of the Mueller matrix, 0 to 15, for the Jones matrices of the beam
        models. The round beam is the right choice for most images: the weight matrix
        and the prediction of the sky model have the Jones matrices in any case, so
        the sky is the same. With Jones matrices in the gridder an image of the VLASS
        takes 5 to 7 times as long, and their table needs up to 0.07 GB for each
        channel and pair of beam models. Where the image reaches the end of beams that
        turn on the sky, they need a ``min_psf_fraction`` of 0.33 or more (the default
        with beam models is 0.5). Dishes of two sizes need them if a
        ``primary_beam_limit`` below 0.05 lets in sources near the first null of the
        large dishes: with the round beam the cycles stop there, with a few 1e-3 of the
        brightest source left. All 16 elements always work. A part of them needs
        circular receptors, the elements 0, 5, 10 and 15 (0 and 15 for two
        correlations), and with an element ``(ab, cd)`` also ``(ba, dc)``.
        ``n_w_layers``, for ``"aw_projection"`` only, is the number of w layers. It
        changes the time and the memory, not the result, and ``None`` (default)
        chooses it from the data.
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
        ``"anti_alias"`` (the default) only while ``|w| (1 - n)``, the phase
        error in turns, is small over the image (``w`` in wavelengths,
        ``n = sqrt(1 - l**2 - m**2)``), ``"w_projection"`` otherwise, and
        ``"direct_fourier_transform"`` as the exact reference for small images.
        ``"anti_alias"`` is convolutional gridding with the anti-aliasing kernel
        of ``gridding_kernel_params`` (by default the ``least_misfit`` kernel of
        support 9, oversampling 300 and linear lookup), without a w term.
        ``"w_projection"`` convolves with that kernel along ``w`` too, onto
        layers of constant ``w``, and agrees with ``"direct_fourier_transform"``
        to the error of the kernel: about 1e-5 of a source with the default
        kernel, 5e-7 with an ``exponential_semicircle`` of support 13 and
        oversampling 10000 (both at ``fft_padding`` 1.2), but 1e-2 with CASA's
        kernel, also at the phase centre. Every sample is gridded onto as many
        layers as the support of the kernel. There is one FFT of the padded image
        for each layer, image plane and measurement set, so a continuum image of
        16 spectral windows takes 16 times the FFTs of one. The layers are about
        ``max(fft_padding, 1.2) (w_max - w_min) max(1 - n)`` plus the support of
        the kernel. ``"direct_fourier_transform"`` replaces the gridding and the FFTs
        by the exact direct Fourier transform over the unpadded image: with the
        phase ``2 pi (u l + v m + w (n - 1))``, the model visibilities are
        ``sum M exp(+i phase) / n`` over the model pixels and the image is
        ``n sum W V exp(-i phase) / sum W`` over the samples, so that a source of
        flux density ``S`` has the value ``n S``. It uses no kernel and no
        ``fft_padding``. Its cost is proportional to the samples times the image
        pixels (30 to 40 s per residual update of 451,500 samples, four
        correlations and 160 x 160 pixels on one core), so give it several
        ``processing_function_threads``; its results do not depend on their
        number. Its ``VISIBILITY_NORMALIZATION`` and ``UV_SAMPLING_NORMALIZATION``
        hold the sum of the imaging weights, those of the other gridders that sum
        times the kernel's stencil sums.
        Two more gridders need ``beam_models``. ``"aw_projection"`` gives each
        visibility the beam of its two antennas while it grids it, with the ``w``
        term, and ``"a_projection"`` does it without the ``w`` term, for short
        baselines. They image the data of many pointings together: the beam is the
        weight of a pointing in the image, and the weight matrix takes it out again.
        With their default, a round beam, the image ends at the first minimum of the
        beams. A strong source beyond it cannot be cleaned, and its pattern stays in
        the image: give it in ``sky_components``, or image a single field with
        ``"w_projection"`` and a low ``primary_beam_limit``. Their normalization is
        the sum of the imaging weights.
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

    image_params = dict(image_params)
    if n_taylor_terms is not None:
        image_params["n_taylor_terms"] = n_taylor_terms
    if reference_frequency is not None:
        image_params["reference_frequency"] = reference_frequency
    return grid_point_spread_function_single_field(
        ps_xdt,
        img_xds,
        image_params,
        ms_data_group_in_name=ms_data_group_in_name,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        gridding_kernel_params=gridding_kernel_params,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        complex_dtype=complex_dtype,
        gridder=gridder,
        n_psf_taylor_terms=2 * int(image_params["n_taylor_terms"]) - 1,
        reference_frequency=float(
            np.asarray(image_params["reference_frequency"]).reshape(())
        ),
        kernels=kernels,
    )
