import os
from typing import Any

import toolviper.utils.parameter

from astroviper.utils.param_docs import shares_param_docs

# toolviper reads the parameter-check schemas of this module's functions from
# parameter_json/<module name>.param.json beside it.
_PARAM_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "parameter_json"
)


@shares_param_docs
@toolviper.utils.parameter.validate(config_dir=_PARAM_CONFIG_DIR)
def point_spread_function_cube_single_field(
    ps_store: str,
    image_params: dict[str, Any],
    imaging_weights_params: dict[str, Any],
    image_store: str | None = None,
    instrument_polarization_basis: str = "linear",
    scan_intents: list[str] | None = ["OBSERVE_TARGET#ON_SOURCE"],  # noqa: B006 - None means every intent, so the default stays a list; never mutated
    field_name: str | None = None,
    processing_set_data_group_name: str = "corrected",
    single_precision_image: bool = True,
    gridding_kernel_params: dict[str, Any] | None = None,
    primary_beam_params: dict[str, Any] | None = None,
    psf_fitting_method: str = "astroviper",
    n_mapping_parallelism: dict[str, int | None] | None = None,
    thread_info: dict | None = None,
    processing_function_threads: int = 1,
    overwrite: bool = False,
    compute_backend: str = "dask",
    mpi_cluster_setup: dict[str, Any] | None = None,
    io_engine: str = "chunk",
    output_image_format: str = "zarr",
    fft_backend: str = "scipy",
    *,
    kernels: str | dict | None = None,
    input_checked=False,
    gridder: str = "anti_alias",
):
    """
    Make the point spread function of a spectral cube, with its beam fit and
    the theoretical sensitivity of the imaging weights.

    Only the point spread function is made: no sky, residual or model image
    and no deconvolution, and ``VISIBILITY`` is not loaded (the node tasks
    load only the data group's weight, flag and uvw variables). Every image
    channel goes through the same setup as in
    :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.image_cube_single_field`
    (imaging weights, point spread function, primary beam, Stokes basis,
    Gaussian beam fit), so the beam fit and the largest sidelobe equal what
    the imager records for the same parameters. The cube
    (``POINT_SPREAD_FUNCTION`` and ``BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION``)
    is written only when ``image_store`` is given.

    Parameters
    ----------
    ps_store : str
        Path of the input processing set (Zarr store). A Measurement Set v2 is
        not supported.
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
    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` (default) for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.
    image_store : str, optional
        Path/URL of the on-disk Zarr image cube.
    instrument_polarization_basis : str
        Correlation (instrument) polarization basis the gridding is performed in:
        ``"linear"`` or ``"circular"``. The residual update grids and degrids the
        correlations of this basis and the model update deconvolves in the
        Stokes basis, in which the image is written. The Stokes planes requested
        in ``image_params["polarization_coords"]`` fix the correlations that are
        loaded and gridded: the two parallel hands give ``I, Q`` (linear) or
        ``I, V`` (circular), all four correlations give ``I, Q, U, V``. A sample
        is used only if none of its loaded correlations is flagged.
    scan_intents : list[str] or None
        The scan intents to image. ``None`` images every scan intent (a
        Measurement Set v2 from CASA often lacks the default
        ``"OBSERVE_TARGET#ON_SOURCE"``).
    field_name : str, optional
        Reserved field-selection argument, retained for future support. It does
        not currently filter fields; prepare a single-field input Processing Set.
    processing_set_data_group_name : str
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    single_precision_image : bool
        If ``True`` the image-domain arrays (gridded uv grids and sky/PSF/model
        images) are single precision (``complex64`` / ``float32``) and the model
        update runs in single precision. If ``False`` they are double precision.
        The visibilities that a gridder predicts always have double precision.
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
    primary_beam_params : dict, optional
        The primary beam of the imager, the power pattern that gives the clean
        mask and the primary beam correction. ``None`` is the textbook obscured
        Airy disk of the antennas of the data, without a cut: their dish and
        blockage diameters are looked up with
        :func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_diameters`.
        ``effective_dish_diameter`` and ``blockage_diameter`` (metres) replace
        these diameters, and ``max_rad_1GHz`` (radians at 1 GHz, scaled as
        1 / frequency) is a cut, beyond which the beam is zero.
        ``telescope`` selects a beam by name and not from the antennas:
        ``"alma"``, ``"aca"``, ``"ngvla"`` or ``"vla_nvss"``, the Airy disk of
        :func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_model`,
        of which the diameters and the cut can be replaced;
        or ``"vla"``, the EVLA beam polynomial of CASA's ``PBMath1DEVLA``,
        with the coefficients CASA picks for each channel (of its two 10052 MHz
        rows, the first), at the exact radius and zero beyond 58 arcmin at
        1 GHz, past the 5 percent power level its polynomials were fitted to; it
        refuses the diameters.
        ``beam_model``, alone, is an analytic dict
        or a beam-polynomial dataset as ``simulate_processing_set`` takes it in
        ``beam_models`` (``"vla"`` is
        ``read_beam_polynomial_coefficients("EVLA_")``). The beam is the square
        of the voltage pattern the simulator applies for the model, computed by
        the same function
        (:func:`~astroviper.processing_functions.antenna_beams.symmetric_beams.symmetric_beam_response`);
        an Airy disk (``func="airy"``) the imager interpolates from a radial
        table, within 1e-9 of it.
        The CASA variants, to compare with the ``.pb`` of ``tclean``, are such
        models: ``airy_disk_model(telescope, func="casa_airy")`` and
        ``read_beam_polynomial_coefficients("EVLA_", n_sample=10000)``.
        Aperture (Zernike) models are not supported: they are not azimuthally
        symmetric and turn on the sky with the parallactic angle. Cube imaging
        takes them as ``beam_models``.
    psf_fitting_method : str, optional
        Beam-fit algorithm for the PSF: ``"astroviper"`` (default) or
        ``"casa"``, the C++ port of CASA's ``StokesImageUtil::FitGaussianPSF``
        (the fit behind ``tclean``'s restoring beam).
    n_mapping_parallelism : dict, optional
        Mapping parallelism of the distributed graph, as ``{parallel_axis:
        n_chunks}``: the named axis is split into ``n_chunks`` chunks, with one
        node task mapped over each chunk. Cube imaging always maps over
        ``frequency``, so the only allowed key is ``"frequency"`` (e.g.
        ``{"frequency": 500}``). An entry value of ``None``, or omitting the
        parameter entirely (default), auto-determines the chunk count from the
        image size, memory constraints, and available parallelism.
    thread_info : dict, optional
        Thread information as returned by
        :func:`~astroviper.utils.data_partitioning.get_thread_info`. Queried
        automatically when ``None``.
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
    overwrite : bool
        Whether to overwrite an existing ``image_store``. Default is False.
    io_engine : {"chunk", "xradio"}, optional
        I/O engine of the node tasks. ``"chunk"`` reads and writes Zarr chunk
        blobs (and FITS data blocks) directly by byte offset
        (:mod:`astroviper.utils.io.chunk_io`); ``"xradio"`` reads with XRADIO's
        loaders and xarray and writes with zarr-python. A Measurement Set v2
        and CASA or FITS images are read through XRADIO by both. Default
        ``"chunk"``.
    output_image_format : {"zarr", "fits"}, optional
        Format of ``image_store``: a Zarr store, or a directory with one FITS
        file per variable (``io_engine="chunk"`` only). Default ``"zarr"``.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    compute_backend : str
        Engine used to execute the map/reduce graph. ``"dask"`` (default) builds
        a ``dask.delayed`` graph with
        :func:`graphviper.graph_tools.generate_dask_workflow` and runs
        ``dask.compute``. ``"mpi"`` instead executes the same graph with
        :func:`graphviper.graph_tools.processes_with_mpi` on an
        ``mpi4py.futures`` manager-worker pool; the program must then be launched
        in the static model (``... python -m mpi4py.futures <script>``), where the
        rank running this function is the manager and the other ranks are the
        worker pool. The Dask client is unused in MPI mode.
    mpi_cluster_setup : dict, optional
        Options forwarded to :func:`graphviper.graph_tools.processes_with_mpi`
        when ``compute_backend="mpi"`` (e.g. ``max_workers``, ``chunksize``,
        ``reduce_in_pool``, ``progress_every``). Ignored for the Dask backend.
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

    Returns
    -------
    xarray.Dataset
        Dims ``frequency`` (the image channels, the same frequencies as the
        imager's image), ``polarization`` (the Stokes planes of
        ``image_params["polarization_coords"]``) and ``beam_params_label``
        (``major``, ``minor``, ``pa``), with the data variables

        - ``BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION`` (frequency, polarization,
          beam_params_label): the Gaussian fit of the point spread function
          (radians), as in the imager.
        - ``MAX_SIDELOBE_POINT_SPREAD_FUNCTION`` (frequency, polarization): the
          largest sidelobe, as the imager computes it.
        - ``SENSITIVITY`` and ``SENSITIVITY_NATURAL`` (frequency,
          polarization): the theoretical point source noise (Jy/beam) for the
          imaging weights and for natural weights. Per correlation ``c``,
          ``sigma_c = sqrt(sum_k W_ck**2 / w_ck) / sum_k W_ck`` over the
          unflagged cross-correlation samples ``k`` (unique visibilities, no
          conjugate doubling), with ``w`` the natural weight ``WEIGHT =
          1 / sigma_vis**2`` of one real or imaginary component and ``W`` the
          imaging weight (``W = w`` for the natural sensitivity); per Stokes
          plane ``S``, ``sigma_S**2 = sum_c |M_Sc|**2 sigma_c**2`` with ``M``
          the imager's instrument basis to Stokes matrix (``I = (XX + YY) / 2``
          gives ``sigma_I**2 = (sigma_XX**2 + sigma_YY**2) / 4``). An absolute
          noise only when the weights are absolute (a simulation with noise:
          yes; a simulation without noise writes ``WEIGHT = 1``).
        - ``SUM_OF_WEIGHTS`` (frequency, polarization): the sum of the imaging
          weights of the correlations forming the plane, the mean per
          correlation.
        - ``EFFECTIVE_NUMBER_OF_VISIBILITIES`` (frequency, polarization):
          ``(sum W)**2 / sum W**2`` per correlation, the mean over the
          correlations forming the plane.
        - ``UV_DISTANCE_MAX``, ``UV_DISTANCE_MIN`` and ``ABS_W_MAX``
          (frequency): the uv extent of the unflagged cross correlations, in
          wavelengths.
        - ``FLAGGED_FRACTION`` (frequency): the fraction of cross-correlation
          samples excluded (flagged, or a non-finite or non-positive weight).

        Attributes: ``image_size``, ``cell_size`` (radians), ``fft_padding``,
        ``imaging_weights_params``, ``gridding_kernel_params`` (defaults filled
        in; ``None`` for a gridder that uses no kernel) and
        ``psf_fitting_method``.
    """
    from astroviper.utils.data_partitioning import resolve_processing_function_threads

    processing_function_threads = resolve_processing_function_threads(
        processing_function_threads, compute_backend
    )

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_driver_workflow,
            check_model_update,
            check_residual_update,
        )

        # PSF-only work needs complete geometry, but no deconvolution controls.
        check_residual_update(locals(), mode=CUBE_SINGLE_FIELD, require_complete=True)
        check_model_update(locals(), mode=CUBE_SINGLE_FIELD)
        check_driver_workflow(locals(), mode=CUBE_SINGLE_FIELD)

    import time

    import dask
    import numpy as np
    import toolviper.utils.logger as logger
    import zarr
    from graphviper.graph_tools import (
        generate_dask_workflow,
        map,
        processes_with_mpi,
        reduce,
    )
    from graphviper.graph_tools.coordinate_utils import make_parallel_coord
    from numcodecs import Blosc
    from xradio.image import make_empty_sky_image
    from xradio.measurement_set import open_processing_set

    from astroviper.distributed_applications.imaging.driver_steps import (
        get_data_group_of_tasks,
        map_tasks_to_input,
        select_correlations,
    )
    from astroviper.distributed_applications.imaging.image_cube_single_field import (
        calculate_mapping_parallelism_for_cube_imaging,
        validate_n_mapping_parallelism,
    )
    from astroviper.node_tasks.imaging.point_spread_function_cube_single_field import (
        POINT_SPREAD_FUNCTION_IMAGE_VARIABLES,
    )
    from astroviper.node_tasks.imaging.point_spread_function_cube_single_field import (
        point_spread_function_cube_single_field as point_spread_function_node_task,
    )
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.primary_beam.make_primary_beam import (
        complete_primary_beam_params,
    )
    from astroviper.processing_functions.imaging.utils.imaging_polarization import (
        correlation_selection,
        correlations_for_stokes,
    )
    from astroviper.utils.data_group_tools import modify_data_groups_xds
    from astroviper.utils.data_tree import release_data_tree
    from astroviper.utils.io.image_store import (
        create_empty_data_variables_on_disk,
        image_data_groups_for_kept_variables,
        write_zarr_image_store,
    )
    from astroviper.utils.io.measurement_set_v2 import is_measurement_set_v2
    from astroviper.utils.io.measurement_set_v4 import require_measurement_sets

    application_start = time.time()

    # The node tasks load through XRADIO's processing set loader, which can
    # leave VISIBILITY out; a Measurement Set v2 is read only by the imager's
    # chunk engine.
    from astroviper.processing_functions.imaging.config_check.param_check_driver_workflow import (
        check_input_storage,
    )

    check_input_storage(
        locals(), input_is_msv2=is_measurement_set_v2(ps_store), allow_msv2=False
    )
    if n_mapping_parallelism is not None:
        validate_n_mapping_parallelism(n_mapping_parallelism)
    # The requested Stokes planes fix the correlations that are loaded and
    # gridded. Checked here, before anything is created.
    correlation_coords = correlations_for_stokes(
        image_params["polarization_coords"], instrument_polarization_basis
    )

    img_xds = make_empty_sky_image(
        phase_center=image_params["phase_direction"],
        image_size=image_params["image_size"],
        cell_size=image_params["cell_size"],
        frequency_coords=image_params["frequency_coords"],
        pol_coords=image_params["polarization_coords"],
        time_coords=image_params["time_coords"],
        direction_reference=image_params.get("direction_reference", "fk5"),
        do_sky_coords=False,
    )

    n_frequency_chunks = int(
        calculate_mapping_parallelism_for_cube_imaging(
            img_xds,
            single_precision_image,
            None
            if n_mapping_parallelism is None
            else n_mapping_parallelism["frequency"],
            thread_info,
            fft_padding=image_params.get("fft_padding"),
            gridder=gridder,
        )
    )
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        calculate_frequency_boundaries,
    )

    frequency_boundaries = calculate_frequency_boundaries(img_xds.frequency.values)

    parallel_coords = {
        "frequency": make_parallel_coord(
            coord=img_xds.frequency, n_chunks=n_frequency_chunks
        )
    }
    logger.info(
        "Number of frequency chunks ... : "
        + str(len(parallel_coords["frequency"]["data_chunks"]))
    )

    # The input is opened and its metadata checked before the output is
    # created: an input that a check refuses leaves no output and an existing
    # one untouched.
    ps_xdt = open_processing_set(ps_store, scan_intents=scan_intents)
    require_measurement_sets(
        ps_xdt, ps_store, scan_intents, lambda: open_processing_set(ps_store)
    )
    # The roles the node tasks read; the xradio engine's loader also names
    # the correlated data it leaves out.
    roles = ("weight", "flag", "uvw")
    if io_engine == "xradio":
        roles += ("correlated_data",)
    from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
        check_point_spread_function_input,
    )

    check_point_spread_function_input(
        ps_xdt,
        img_xds.frequency.values,
        group_name=processing_set_data_group_name,
        roles=roles,
    )
    # One beam for all tasks.
    primary_beam_params = complete_primary_beam_params(primary_beam_params, ps_xdt)
    node_task_data_mapping = map_tasks_to_input(
        parallel_coords, ps_xdt, img_xds, frequency_boundaries, timing={}
    )

    # Load only the correlations that are needed (as in the imager).
    select_correlations(
        node_task_data_mapping,
        {
            ms_name: correlation_selection(
                ms_xdt.polarization.values, correlation_coords, ms_name
            )
            for ms_name, ms_xdt in ps_xdt.items()
        },
    )

    # The point spread function cube is written like the imager's image store:
    # an empty store with the kept variables' data groups, filled by the node
    # tasks one frequency chunk each.
    if image_store is not None:
        img_xds.attrs.get("data_groups", {}).pop("base", None)
        for data_group_name, data_group in image_data_groups_for_kept_variables(
            POINT_SPREAD_FUNCTION_IMAGE_VARIABLES
        ).items():
            modify_data_groups_xds(
                img_xds,
                data_group_out_name=data_group_name,
                data_group_out=data_group,
                description="Created by the point_spread_function_cube_single_field "
                "driver; populated by its node tasks.",
            )
        if output_image_format == "zarr":
            image_store = write_zarr_image_store(
                img_xds, image_store, overwrite=overwrite
            )
            create_empty_data_variables_on_disk(
                image_store,
                POINT_SPREAD_FUNCTION_IMAGE_VARIABLES,
                shape_dict=img_xds.sizes,
                parallel_coords=parallel_coords,
                compressor=Blosc(cname="lz4", clevel=5),
                double_precision=not single_precision_image,
                data_variable_definitions="imaging",
            )

    if image_store is not None and output_image_format == "fits":
        from astroviper.utils.io.chunk_io import create_empty_fits_images
        from astroviper.utils.io.image_store import (
            imaging_data_variables_and_dims_double_precision,
            imaging_data_variables_and_dims_single_precision,
        )

        create_empty_fits_images(
            image_store,
            img_xds,
            POINT_SPREAD_FUNCTION_IMAGE_VARIABLES,
            double_precision=not single_precision_image,
            telescope_name=next(iter(ps_xdt.values()))
            .dataset.attrs.get("observation_info", {})
            .get("telescope_name")
            or "UNKNOWN",
            overwrite=overwrite,
            data_variable_definitions=(
                imaging_data_variables_and_dims_single_precision
                if single_precision_image
                else imaging_data_variables_and_dims_double_precision
            ),
        )

    input_params = {}
    # frequency_coords is not used by the node tasks (they use
    # task_coords["frequency"]["data"]).
    input_params["image_params"] = {
        k: v for k, v in image_params.items() if k != "frequency_coords"
    }
    input_params["imaging_weights_params"] = imaging_weights_params
    input_params["input_data_store"] = ps_store
    input_params["image_store"] = image_store
    input_params["processing_set_data_group_name"] = processing_set_data_group_name
    input_params["instrument_polarization_basis"] = instrument_polarization_basis
    input_params["single_precision_image"] = single_precision_image
    input_params["processing_function_threads"] = processing_function_threads
    input_params["fft_backend"] = fft_backend
    input_params["psf_fitting_method"] = psf_fitting_method
    input_params["gridding_kernel_params"] = gridding_kernel_params
    input_params["gridder"] = gridder
    input_params["primary_beam_params"] = primary_beam_params
    # The point spread function and the weight statistics read only the data
    # group's weight, flag and uvw variables: VISIBILITY is never loaded.
    input_params["load_correlated_data"] = False
    input_params["io_engine"] = io_engine
    input_params["kernels"] = kernels
    input_params["output_image_format"] = output_image_format
    input_params["data_group"] = get_data_group_of_tasks(
        node_task_data_mapping, ps_xdt, processing_set_data_group_name
    )
    input_params["input_checked"] = True

    viper_graph = map(
        input_data=ps_xdt,
        node_task_data_mapping=node_task_data_mapping,
        node_task=point_spread_function_node_task,
        input_params=input_params,
        in_memory_compute=False,
    )
    viper_graph = reduce(
        viper_graph, combine_point_spread_function_results, {}, mode="tree"
    )

    if compute_backend == "mpi":
        result = processes_with_mpi(viper_graph, mpi_cluster_setup)
    elif compute_backend == "dask":
        result = dask.compute(generate_dask_workflow(viper_graph))[0]
    else:
        raise ValueError(
            f"Unknown compute_backend {compute_backend!r}; expected 'dask' or 'mpi'."
        )

    release_data_tree(ps_xdt)
    ps_xdt = None
    if image_store is not None and output_image_format == "zarr":
        zarr.consolidate_metadata(image_store)

    # The reduce concatenates the chunks in graph order; put the channels in
    # the image's order.
    properties = result["point_spread_function_properties"].sel(
        frequency=img_xds.frequency.values
    )
    properties.attrs = {
        "image_size": [int(size) for size in image_params["image_size"]],
        "cell_size": [float(cell) for cell in np.asarray(image_params["cell_size"])],
        "fft_padding": float(image_params["fft_padding"]),
        "imaging_weights_params": dict(imaging_weights_params),
        "gridding_kernel_params": GRIDDERS[gridder].resolve_gridding_kernel_params(
            gridding_kernel_params
        ),
        "psf_fitting_method": psf_fitting_method,
    }

    timing_node_tasks = result["timing_node_tasks"]
    logger.info(
        "point_spread_function_cube_single_field: "
        f"{len(timing_node_tasks)} node tasks, slowest "
        f"{timing_node_tasks['T_point_spread_function_task'].max():.2f} s, "
        f"total {time.time() - application_start:.2f} s."
    )
    return properties


def combine_point_spread_function_results(input_data, input_params):
    """Reduce per-chunk point spread function results into one dict.

    Concatenates the one-row timing frames and the per-chunk
    ``point_spread_function_properties`` datasets (disjoint channel ranges)
    along ``frequency``. Returns the same keys, so it composes under tree
    reduction.

    Parameters
    ----------
    input_data : list of dict
        Per-chunk (or partially reduced) results with ``"timing_node_tasks"``
        and ``"point_spread_function_properties"`` keys.
    input_params : dict
        Unused; present for the GraphVIPER reduce signature.

    Returns
    -------
    dict
        ``{"timing_node_tasks": pandas.DataFrame,
        "point_spread_function_properties": xarray.Dataset}``.
    """
    import pandas as pd
    import xarray as xr

    return {
        "timing_node_tasks": pd.concat(
            [result["timing_node_tasks"] for result in input_data],
            ignore_index=True,
        ),
        "point_spread_function_properties": xr.concat(
            [result["point_spread_function_properties"] for result in input_data],
            dim="frequency",
        ),
    }
