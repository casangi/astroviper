"""The graph nodes of a continuum image with beam models.

- The setup, once: :func:`continuum_wide_field_setup_node` for some image channels each, the
  sum of its results by :func:`add_taylor_sums`, and
  :func:`continuum_wide_field_setup_append_node` with what no imaging cycle changes.
- The PSFs of the regions, once: :func:`taylor_region_functions_node` for some regions each,
  :func:`gather_region_records` and :func:`continuum_wide_field_regions_append_node`.
- An imaging cycle: :func:`residual_update_continuum_wide_field_node` for some image channels
  each, the same sum, and :func:`continuum_wide_field_append_node` with the model update.
- The conclusion, once: :func:`continuum_wide_field_finalize_node`.

An image is a group of data channels here. A node loads the data of one image channel, or of a
part of it, at a time and returns sums over all of them, which have no axis of the frequency.

No image is in the memory between two graphs. What the next graph needs is in the image store:
the images that do not change among its variables, and all else in the caches
:data:`~astroviper.utils.io.continuum_cache.BEAM_MODEL_CACHES`. A node writes under the number of
its residual update and reads what an earlier one has written, so that it can run again. Only
the application removes old entries.
"""

import copy
import functools
import time

import numpy as np
import pandas as pd
import toolviper.utils.logger as logger
import xarray as xr

from astroviper.node_tasks.imaging.image_continuum_single_field import (
    _load_continuum_weights_in_place,
    _unregister_imaging_weights_continuum,
    _write_continuum_weights_in_place,
    prepare_continuum_result_for_transfer,
)
from astroviper.node_tasks.imaging.image_cube_single_field import _prepare_wide_field
from astroviper.node_tasks.imaging.task_input import (
    load_task_visibilities,
    make_task_image,
)
from astroviper.utils.io.continuum_cache import (
    cache_array_dims,
    open_cache_group,
    read_cache_dataset,
    read_cache_planes,
    write_cache_dataset,
    write_cache_planes,
)
from astroviper.utils.param_docs import shares_param_docs
from astroviper.utils.task_records import (
    execution_identity,
    gather_timing,
    peak_resident_bytes,
    reduce_record,
    write_task_kill_switch_log,
)

# A larger dataset goes from one graph to the next in a file: a graph copies the parameters for
# each of its tasks.
_LARGEST_IN_GRAPH = 50e6  # bytes
_RESIDUAL = "SKY_RESIDUAL_ORTHONORMAL"
# What only the next model update reads of a sky model.
OF_MODEL_UPDATE = ("ORTHONORMAL_STEP", "PREVIOUS_SKY")
_IMAGE_DIMS = ("time", "taylor_term", "polarization", "l", "m")
# What the cache holds of a region.
_REGION_ARRAYS = ("REGION_FUNCTIONS", "TERM_FACTOR")


@shares_param_docs
def continuum_wide_field_setup_node(
    image_channels,
    image_params,
    imaging_weights_params,
    cycle_control_params,
    beam_models,
    image_store,
    input_data_store,
    imager="continuum_mvc_wide_field",
    processing_set_data_group_name="corrected",
    instrument_polarization_basis="linear",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="scipy",
    gridding_kernel_params=None,
    io_engine="chunk",
    data_group=None,
    caches_imaging_weights=False,
    task_id=0,
    task_time_kill_switch_seconds=None,
    *,
    gridder="anti_alias",
    beam_model_map=None,
    beam_params=None,
    pointing="pointing_table",
    parallactic_angle_site=None,
    restoring_beam=None,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """The setup of some image channels of a continuum image with beam models.

    It calls
    :func:`~astroviper.processing_functions.imaging.residual_update_continuum_wide_field.continuum_wide_field_setup`
    for one image channel after the other, with all of its data. The imaging weights and what
    the PSFs of the regions need of the data go to the caches of the image store.

    Parameters
    ----------
    image_channels : list of dict
        The image channels of this task. Each is a dict with ``image_channel``, its number
        in the image, ``task_coords``, the coordinate ``frequency`` of a task with this
        channel, and ``data_selection``, for each Measurement Set the slices of its axes
        that belong to the channel. ``n_data_blocks`` (default 1) is the number of parts
        in which a residual update takes the channels of the data.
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
        ``frequency_coords`` are all image channels of the continuum image, not only
        that of ``img_xds``: the groups of data channels of
        :func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.make_frequency_groups`.
    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` (default) for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.
    cycle_control_params : dict
        Of these the setup reads ``primary_beam_limit`` and ``psf_region_size``. All
        values are resolved, as the application does it.
    beam_models : list
        Beams of the antennas, as the application takes them: analytic dicts, beam
        polynomial datasets and aperture (Zernike) models, or paths of the latter, which the
        task opens.
    image_store : str
        Path/URL of the on-disk Zarr image cube.
    input_data_store : str
        Path of the processing set.
    imager : str, optional
        Registry name of an imager with beam models (a key of
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`)
        whose methods run the stage: ``"continuum_mvc_wide_field"`` (default), or
        ``"continuum_mvc_mosaic"`` for several pointings in one image, which needs a
        gridder that applies a beam.
    processing_set_data_group_name : str, optional
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    instrument_polarization_basis : str, optional
        Correlation (instrument) polarization basis the gridding is performed in:
        ``"linear"`` or ``"circular"``. The residual update grids and degrids the
        correlations of this basis and the model update deconvolves in the
        Stokes basis, in which the image is written. The Stokes planes requested
        in ``image_params["polarization_coords"]`` fix the correlations that are
        loaded and gridded: the two parallel hands give ``I, Q`` (linear) or
        ``I, V`` (circular), all four correlations give ``I, Q, U, V``. A sample
        is used only if none of its loaded correlations is flagged.
    single_precision_image : bool, optional
        If ``True`` the image-domain arrays (gridded uv grids and sky/PSF/model
        images) are single precision (``complex64`` / ``float32``) and the model
        update runs in single precision. If ``False`` they are double precision.
        The visibilities that a gridder predicts always have double precision.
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
    io_engine : str, optional
        I/O engine of the node tasks. ``"chunk"`` reads and writes Zarr chunk
        blobs (and FITS data blocks) directly by byte offset
        (:mod:`astroviper.utils.io.chunk_io`); ``"xradio"`` reads with XRADIO's
        loaders and xarray and writes with zarr-python. A Measurement Set v2
        and CASA or FITS images are read through XRADIO by both. Default
        ``"chunk"``.
    data_group : dict, optional
        The data group ``processing_set_data_group_name`` as it is stored; read from
        ``input_data_store`` if it is not given.
    caches_imaging_weights : bool, optional
        Whether the imaging weights are in the cache ``imaging_weights`` of the image
        store, where the setup writes them. Without it each residual update makes them
        again, which only natural weights allow. Default ``False``.
    task_id : int, optional
        Identifier of the parallel chunk being processed.
    task_time_kill_switch_seconds : float, optional
        A task that takes longer writes its times to a file beside the image store and stops
        the run.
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
    beam_model_map : optional
        Number in ``beam_models`` of the beam model of each antenna:
        ``{antenna name: number}``, or a list in the order of the antennas of the data.
        The names are those of ``antenna_xds``; XRADIO calls the antennas of a
        Measurement Set v2 ``<antenna>_<station>``. A dict serves Measurement Sets with
        different antennas, and may have more antennas than the data; a list needs the
        same antennas in all of them.
        ``None`` (default): all antennas have the one model of ``beam_models``.
    beam_params : dict, optional
        Evaluation of ``beam_models``: ``mueller_selection``, the row-major indices
        of the elements of the 4x4 Mueller matrix of a baseline to apply, the others
        being zero (default all 16; it needs 0, 5, 10 and 15, or 0 and 15 for an
        image from two correlations); ``frequency_interpolation``, how an aperture
        model is taken between its frequencies: ``"linear"`` (default) or
        ``"nearest"``; and ``beyond_valid_radius``, the beam of an aperture model
        beyond its valid radius: ``"extrapolate"`` (default), the far field of the
        fitted aperture field, with sidelobes at the right places, but not measured
        there (the attribute ``measurement_equation`` of the image tells how far it
        was used), or ``"zero"``, the default of ``simulate_processing_set``. Analytic
        models and beam polynomials always end at their own radius.
        Where a beam model ends inside the image above about 2 per cent of its power,
        the spectrum of a source is not reliable.
    pointing : str, optional
        Where the antennas point, with ``beam_models``. ``"pointing_table"`` (default):
        each antenna points where the pointing table of the data (``pointing_xds``)
        tells, interpolated to the times of the visibilities; data without a pointing
        table are refused. Where the samples of an antenna are missing for more than an
        integration, its direction is not known, and its data get no weight: a warning
        names the antennas and the part of the weight, and more than half of it is an
        error. ``"phase_center"``: every antenna points at the phase centre.
    parallactic_angle_site : str, optional
        Place whose vertical is the azimuth axis of the antennas, for their
        parallactic angles and elevations: ``"antenna"``, each antenna stands on
        its own horizon, or ``"array"``, all mounts are parallel to the vertical at
        the reference position of the array, so that all antennas have one
        parallactic angle.  ``None`` (default) is ``"array"`` for the VLA and the
        ATCA, which are built so, and ``"antenna"`` for all other telescopes.  The
        axis of an equatorial mount is that of the Earth.
    restoring_beam : list of float or None, optional
        For an imager with beam models: the ``restoring_beam`` of the images, of which
        the setup reads only whether there is one. Then it also makes all
        ``2 n_taylor_terms - 1`` orders of the point spread function for an image with
        regions (``psf_region_size``), as the restoration needs them. ``None``
        (default): the clean beam is the fit to the PSF.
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

    Returns
    -------
    dict
        ``taylor_sums_xds``, the sums
        :data:`~astroviper.processing_functions.imaging.imaging_setup.taylor_setup_sums.TAYLOR_SETUP_SUMS`,
        and ``timing_node_tasks``, one row.
    """
    from astroviper.processing_functions.imaging.config_check.common import (
        imaging_weighting_scope,
    )
    from astroviper.processing_functions.imaging.residual_update_continuum_wide_field import (
        continuum_wide_field_setup,
    )
    from astroviper.processing_functions.imaging.utils import accumulate_timing
    from astroviper.utils.io.antenna_response_model import load_beam_models

    task_start = time.time()
    beam_models = load_beam_models(beam_models)
    # Nothing is predicted here, so that the data need no effects and can keep known sources.
    config = {
        **locals(),
        "kernels": kernels,
        "data_effects": None,
        "sky_components": None,
    }
    is_global = imaging_weighting_scope(imaging_weights_params) == "global"
    sums_xds, timing, observations = None, {}, {}
    for position, image_channel in enumerate(image_channels):
        earlier_observations, observations = observations, {}
        img_xds = _make_channel_image(config, image_channel, timing)
        ps_xdt = _load_data(
            config,
            img_xds,
            image_channel,
            image_channel["data_selection"],
            timing,
            earlier_observations,
            observations,
        )
        if is_global:
            _load_weights(config, ps_xdt, timing, processing_set_data_group_name)
        timing_df, setup_products = continuum_wide_field_setup(
            ps_xdt,
            img_xds,
            image_params,
            imaging_weights_params,
            beam_models,
            beam_params,
            imager=imager,
            taylor_setup_sums_xds=sums_xds,
            cycle_control_params=cycle_control_params,
            processing_set_data_group_name=processing_set_data_group_name,
            single_precision_image=single_precision_image,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            gridding_kernel_params=gridding_kernel_params,
            task_id=task_id,
            kernels=kernels,
            input_checked=input_checked or position > 0,
            gridder=gridder,
            restoring_beam=restoring_beam,
            # The application gives one warning for all channels of the run.
            log_warnings=False,
        )
        accumulate_timing(timing, timing_df.filter(regex="^T_"))
        sums_xds = setup_products["taylor_setup_sums_xds"]
        start = time.time()
        if caches_imaging_weights and not is_global:
            _write_continuum_weights_in_place(ps_xdt, image_store, io_engine)
        number = image_channel["image_channel"]
        if "gcf_xds" in setup_products:
            write_cache_dataset(
                image_store, "gridder_tables", str(number), setup_products["gcf_xds"]
            )
        for ms_name, weights_xds in (setup_products["region_weights"] or {}).items():
            write_cache_dataset(
                image_store, "region_weights", f"{number}_{ms_name}", weights_xds
            )
        _add_seconds(timing, "T_write", start)
        _release(ps_xdt, img_xds)
        ps_xdt = img_xds = setup_products = None
    return _task_result(config, sums_xds, timing, task_start)


@shares_param_docs
def residual_update_continuum_wide_field_node(
    image_channels,
    image_params,
    imaging_weights_params,
    beam_models,
    setup_products,
    image_store,
    input_data_store,
    sky_xds=None,
    imager="continuum_mvc_wide_field",
    processing_set_data_group_name="corrected",
    instrument_polarization_basis="linear",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="scipy",
    gridding_kernel_params=None,
    io_engine="chunk",
    data_group=None,
    caches_imaging_weights=False,
    task_id=0,
    task_time_kill_switch_seconds=None,
    *,
    gridder="anti_alias",
    beam_model_map=None,
    beam_params=None,
    pointing="pointing_table",
    parallactic_angle_site=None,
    data_effects=None,
    sky_components=None,
    sky_components_frequency=None,
    visibility_prediction_params=None,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """The residual update of some image channels of a continuum image with beam models.

    It calls
    :func:`~astroviper.processing_functions.imaging.residual_update_continuum_wide_field.residual_update_continuum_wide_field`
    for one block of the data after the other: a part of the data channels of one image
    channel (``n_data_blocks`` of ``image_channels``). With the gridder
    ``"direct_fourier_transform"`` the result does not depend on the blocks, up to the
    rounding. The others divide the grid of each block by a sum of their kernel, so it changes
    by a part of the error of the kernel.

    Parameters
    ----------
    image_channels : list of dict
        The image channels of this task. Each is a dict with ``image_channel``, its number
        in the image, ``task_coords``, the coordinate ``frequency`` of a task with this
        channel, and ``data_selection``, for each Measurement Set the slices of its axes
        that belong to the channel. ``n_data_blocks`` (default 1) is the number of parts
        in which a residual update takes the channels of the data.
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
        ``frequency_coords`` are all image channels of the continuum image, not only
        that of ``img_xds``: the groups of data channels of
        :func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.make_frequency_groups`.
    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` (default) for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.
    beam_models : list
        Beams of the antennas, as the application takes them: analytic dicts, beam
        polynomial datasets and aperture (Zernike) models, or paths of the latter, which the
        task opens.
    setup_products : dict
        ``"taylor_normalization_xds"``, from
        :func:`~astroviper.node_tasks.imaging.image_continuum_wide_field.continuum_wide_field_setup_append_node`.
    image_store : str
        Path/URL of the on-disk Zarr image cube.
    input_data_store : str
        Path of the processing set.
    sky_xds : xarray.Dataset or str, optional
        The sky model of
        :func:`~astroviper.node_tasks.imaging.image_continuum_wide_field.continuum_wide_field_append_node`:
        the dataset, or the name of its entry in the cache ``sky_model``. ``None``: there
        is no model yet.
    imager : str, optional
        Registry name of an imager with beam models (a key of
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`)
        whose methods run the stage: ``"continuum_mvc_wide_field"`` (default), or
        ``"continuum_mvc_mosaic"`` for several pointings in one image, which needs a
        gridder that applies a beam.
    processing_set_data_group_name : str, optional
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    instrument_polarization_basis : str, optional
        Correlation (instrument) polarization basis the gridding is performed in:
        ``"linear"`` or ``"circular"``. The residual update grids and degrids the
        correlations of this basis and the model update deconvolves in the
        Stokes basis, in which the image is written. The Stokes planes requested
        in ``image_params["polarization_coords"]`` fix the correlations that are
        loaded and gridded: the two parallel hands give ``I, Q`` (linear) or
        ``I, V`` (circular), all four correlations give ``I, Q, U, V``. A sample
        is used only if none of its loaded correlations is flagged.
    single_precision_image : bool, optional
        If ``True`` the image-domain arrays (gridded uv grids and sky/PSF/model
        images) are single precision (``complex64`` / ``float32``) and the model
        update runs in single precision. If ``False`` they are double precision.
        The visibilities that a gridder predicts always have double precision.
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
    io_engine : str, optional
        I/O engine of the node tasks. ``"chunk"`` reads and writes Zarr chunk
        blobs (and FITS data blocks) directly by byte offset
        (:mod:`astroviper.utils.io.chunk_io`); ``"xradio"`` reads with XRADIO's
        loaders and xarray and writes with zarr-python. A Measurement Set v2
        and CASA or FITS images are read through XRADIO by both. Default
        ``"chunk"``.
    data_group : dict, optional
        The data group ``processing_set_data_group_name`` as it is stored; read from
        ``input_data_store`` if it is not given.
    caches_imaging_weights : bool, optional
        Whether the imaging weights are in the cache ``imaging_weights`` of the image
        store, where the setup writes them. Without it each residual update makes them
        again, which only natural weights allow. Default ``False``.
    task_id : int, optional
        Identifier of the parallel chunk being processed.
    task_time_kill_switch_seconds : float, optional
        A task that takes longer writes its times to a file beside the image store and stops
        the run.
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
    beam_model_map : optional
        Number in ``beam_models`` of the beam model of each antenna:
        ``{antenna name: number}``, or a list in the order of the antennas of the data.
        The names are those of ``antenna_xds``; XRADIO calls the antennas of a
        Measurement Set v2 ``<antenna>_<station>``. A dict serves Measurement Sets with
        different antennas, and may have more antennas than the data; a list needs the
        same antennas in all of them.
        ``None`` (default): all antennas have the one model of ``beam_models``.
    beam_params : dict, optional
        Evaluation of ``beam_models``: ``mueller_selection``, the row-major indices
        of the elements of the 4x4 Mueller matrix of a baseline to apply, the others
        being zero (default all 16; it needs 0, 5, 10 and 15, or 0 and 15 for an
        image from two correlations); ``frequency_interpolation``, how an aperture
        model is taken between its frequencies: ``"linear"`` (default) or
        ``"nearest"``; and ``beyond_valid_radius``, the beam of an aperture model
        beyond its valid radius: ``"extrapolate"`` (default), the far field of the
        fitted aperture field, with sidelobes at the right places, but not measured
        there (the attribute ``measurement_equation`` of the image tells how far it
        was used), or ``"zero"``, the default of ``simulate_processing_set``. Analytic
        models and beam polynomials always end at their own radius.
        Where a beam model ends inside the image above about 2 per cent of its power,
        the spectrum of a source is not reliable.
    pointing : str, optional
        Where the antennas point, with ``beam_models``. ``"pointing_table"`` (default):
        each antenna points where the pointing table of the data (``pointing_xds``)
        tells, interpolated to the times of the visibilities; data without a pointing
        table are refused. Where the samples of an antenna are missing for more than an
        integration, its direction is not known, and its data get no weight: a warning
        names the antennas and the part of the weight, and more than half of it is an
        error. ``"phase_center"``: every antenna points at the phase centre.
    parallactic_angle_site : str, optional
        Place whose vertical is the azimuth axis of the antennas, for their
        parallactic angles and elevations: ``"antenna"``, each antenna stands on
        its own horizon, or ``"array"``, all mounts are parallel to the vertical at
        the reference position of the array, so that all antennas have one
        parallactic angle.  ``None`` (default) is ``"array"`` for the VLA and the
        ATCA, which are built so, and ``"antenna"`` for all other telescopes.  The
        axis of an equatorial mount is that of the Earth.
    data_effects : list of str, optional
        Effects of measured data that the prediction of the visibilities has with
        ``beam_models``. ``None`` (default): none, which is right for the data of
        ``simulate_processing_set`` without its ``data_effects``. Measured data need
        ``"aberration"`` and ``"integration_time"``, those of antennas that move while they
        observe also ``"beam_motion"``, averaged channels ``"channel_width"``, and data of the
        VLA after its pipeline, those of VLASS too, ``"hanning_smoothing"``. A list of these
        names:

        - ``"aberration"``: the array moves with the Earth and sees the sources in other
          directions. This changes their distances from the phase centre, and from the axis
          of a beam, by up to 1e-4, with another factor at each time and in each direction.
          Without it a source 18 arcmin from the phase centre is up to 0.1 arcsec from its
          place, and an image of two epochs with a beam of 2.5 arcsec keeps 4e-3 of a source
          at the half power point of the antennas in its residual. The ``uvw`` in data of
          the VLA and of ALMA do not have this scale. They get it in memory, for each
          integration, before anything else uses them; the stored data stay as they are.
          Data whose baselines have this scale already are refused if it differs from 1 by
          more than 1e-5: these are then longer or shorter than the distances between the
          antennas. The observer of the frequencies must be known: those that the array has
          measured (``TOPO``), or converted ones (``BARY``, ``lsrk``, ``lsrd``), which have a
          part of the effect already. Other observers are refused. The gridder has the first
          order only, which leaves 0.28 mas at 18 arcmin in the images of the cycles, and
          nothing in the sky model.
        - ``"channel_width"``: a visibility is the mean over its channel. Only for channels
          that are means over their width, for example averaged ones. Channels of the VLA and
          of ALMA that nobody averaged, also not the correlator, have no such loss, or that of
          ``"hanning_smoothing"``. On long baselines the mean makes a source weaker, the more
          the farther it is from the phase centre: a mean over 2 MHz at 3 GHz takes 3e-3 of a
          source at the half power point in the B configuration of the VLA, and 1.3e-2 at 14
          arcmin. An average of ``n`` channels without a taper loses ``1 - 1 / n^2`` of this.
          Smoothed channels that were averaged afterwards need this name, too (``mstransform``
          with ``chanbin`` after the pipeline). Of their loss about 55 % is left with 2
          channels, a quarter with 4 and 7 % with 8, because the smoothing before the mean is
          left out. It needs the attribute ``channel_width`` of ``frequency``.
        - ``"hanning_smoothing"``: a visibility has 1/4, 1/2 and 1/4 of those of three
          neighbouring channels. The pipeline of the VLA smooths continuum windows in this
          way, and line windows with a possible maser line, but none at all if the correlator
          averaged the channels of one science window. Raw data of the VLA do not need it. The
          correlator of ALMA smooths, too: its wide windows (TDM) are not averaged after this,
          the others mostly are, by two or more channels. A source loses six times as much as
          in a mean over the same width: with 2 MHz at 3 GHz 1.8e-2 at the half power point in
          the B configuration, and 7e-2 at 14 arcmin. Nothing is left of it on baselines where
          its delay is longer than half of the inverse of the width: the correlator does not
          measure this. CASA flags the first and the last channel of a window, and both
          neighbours of a flagged channel, so every channel that is left has this response. It
          needs the attribute ``channel_width`` of ``frequency``, which the smoothing leaves as
          it is, and cannot come with ``"channel_width"``. The noise of such channels is
          correlated by 2/3 with that of the next one. ``hanningsmooth`` multiplies the weights
          by 2.7, and ``statwt`` finds the same factor afterwards. This is right for one
          channel, but 2.7 times too large for an image of many channels, and the noise that a
          report takes from them is 1.6 times too small.
        - ``"integration_time"``: a visibility is the mean over its integration, in which
          the Earth turns the baselines. In 0.45 s a source at 14 arcmin loses 1.3e-5 in the
          same data, and 4e-4 on their longest baseline; the loss grows with the square of
          the time. It needs the attribute ``integration_time`` of ``time``. If the data have
          ``EFFECTIVE_INTEGRATION_TIME``, the length of each integration is the median of this
          over its samples without a flag, also for ``"beam_motion"``.
        - ``"beam_motion"``: the antennas move over the sky while they observe, as in the
          scans of VLASS: 1.5 arcmin in an integration change a source at the half power
          point by 1.5e-3. The motion comes from the pointing table, at the neighbouring
          integrations of the same Measurement Set. It is not for antennas that go from one
          pointing to the next between two integrations: with a gap in the times they do not
          move, and without one the motion would be wrong.

        The noise tells whether channels were smoothed, whoever did it: it is correlated by 2/3
        with that of the next channel and by 1/6 with that of the one after it, in raw channels
        not at all. In ``SPECTRAL_WINDOW`` of a Measurement Set ``OFFLINE_HANNING_SMOOTH`` is
        True if the pipeline smoothed (without this column see ``hanningsmooth`` in ``HISTORY``),
        ``SDM_NUM_BIN`` is above 1 if the correlator averaged, and ``SDM_WINDOW_FUNCTION`` is
        ``HANNING`` if it smoothed. A processing set has none of these.

        The names hold for all Measurement Sets of the processing set: image windows that were
        smoothed and windows that were not apart from each other.

        The width of the channels is one number for each Measurement Set: different ones
        (``EFFECTIVE_CHANNEL_WIDTH``) are not covered. The change of the beams within a
        channel and an integration is that of a mean antenna for each beam model, or for each
        size of the dishes with more than four models. In a scan of 1.5 arcmin in an
        integration, pointing errors of 20 arcsec then leave 1e-5 of a source in the residual.
        The PSF of a field and the primary beam do not have these means, because the cycles
        correct it.

        Such errors of the prediction, about 1e-5 of the brightest source, are a limit for
        ``threshold``: below it the model updates clean them, which takes several times as
        long and puts false sources into the sky model. ``sky_components`` leave the same
        errors.

        Not corrected are:

        - a delay that is longer than half of the inverse of the width of a channel, if this
          is one of the correlator (2 MHz and 11 km: from 23 arcmin on). The data have nothing
          of the source on this baseline; the prediction has it, except with
          ``"hanning_smoothing"``;
        - the axes of the baselines in the data. They were turned against those of the
          prediction by up to 3 arcsec in data of ALMA, and by less than 1 arcsec in data of
          the VLA: this moves a source by up to 1.3e-5 of its distance from the phase centre;
        - a phase centre that was moved after the observation: the means are those about the
          old one, and baselines without the scale leave 1e-4 of the move;
        - with converted frequencies the coefficients of an aperture model, which are those at
          the converted frequency, not at the measured one: up to 3e-5 of the power beam for
          the models of the VLA, and 1.7e-4 for that of MeerKAT at 1.4 GHz;
        - the change of these coefficients within a channel. Where a channel of 2 MHz holds a
          frequency of the model, it leaves up to 8e-5 of a source for the VLA in the S band
          and 2e-4 for the VLA and MeerKAT in the L band, elsewhere less than 1e-6;
        - the turn of the antennas about their axes: in a scan 8e-6 of a source for 1.5 arcmin
          in an integration and a beam with asymmetric terms of 5 %, and 4e-5 at 1 degree from
          the zenith. In a field that they follow it grows with the square of the time: for
          the VLA at 3 GHz with 3 s and 11 km 7e-7 at 23 degrees from the zenith and 2e-5 at
          1 degree; with 100 s, 370 m and very asymmetric beams 1e-4 and 5e-3;
        - the bending of the light by the Sun, up to 2.5e-7 of a distance farther than 23
          degrees from the Sun and 1.3e-6 at 10 degrees, and refraction.

        The node task calls
        :func:`~astroviper.processing_functions.visibility_prediction.data_effects.add_data_effects`
        for this; a processing function needs data after this call. The attribute
        ``measurement_equation`` of the image names the effects.
    sky_components : list of dict, optional
        Known sources that are subtracted from the data once, before the imaging; the
        images do not hold them. It is for strong sources outside of the image: the sky
        model has only the pixels of the image, and the sidelobes of such a source would
        stop the cycles. Needs ``beam_models``, through which the sources are seen as in
        the prediction. The components are those of ``simulate_processing_set``
        (:mod:`~astroviper.processing_functions.simulation.sky_components`), in the frame
        of the image. ``flux`` is the true flux density in Jy, not that behind the
        primary beam: a scalar for a source without polarization, or the four
        correlations of the data, ``[I + V, Q + iU, Q - iU, I - V]`` for circular feeds and
        ``[I + Q, U + iV, U - iV, I - Q]`` for linear ones. ``stokes`` takes its place
        with the Stokes parameters, ``[I, Q, U, V]``. Their axis of the frequency is that
        of the image channels, for a continuum image that of the ``frequency_coords`` given
        to the application, or has length 1; an axis of the time must have length 1.
        :func:`~astroviper.processing_functions.simulation.sky_components.sky_components_from_point_source_list`
        makes them of the listed point sources of an image with the same channels.
        ``None`` (default): nothing is subtracted.
    sky_components_frequency : array_like, optional
        The frequencies (Hz) of the axis of the frequency of ``sky_components``: the
        ``frequency_coords`` that the application was given.
    visibility_prediction_params : dict, optional
        How the visibilities of the sky model are predicted with ``beam_models``;
        ``None`` without them. ``None`` or a dict with some of these keys:

        - ``predict``: ``"dft"``, the exact sum over all pixels of the sky model that
          are not zero, or ``"gridded"``, this sum over the ``n_dft_pixels`` pixels
          with the largest absolute value in any Stokes parameter or channel, and a
          degridder for the others. The degridder is that of
          ``gridder="aw_projection"`` with the Jones matrices of the beam models, for
          every ``gridder``. ``None`` (default): ``"gridded"`` where there can be a
          table of the beams, else ``"dft"``. There is none for a beam model that
          depends on the elevation, for a ``mueller_selection`` without all 16
          elements for linear receptors, or with an element ``(ab, cd)`` but not
          ``(ba, dc)``, and if the tables at one frequency need more than 2 GiB: for
          many beam models, or for a beam that ends with an edge, as beam polynomials
          do, with a small tolerance.
        - ``n_dft_pixels``: with fewer pixels the degridder is not used. ``None``
          (default): 1000000, or fewer if these pixels times the visibilities of a
          channel of the data are more than 3.1e11. For one channel of the VLASS
          (303000 visibilities, an image of 7200 x 7200 pixels, 4 threads) the sum with
          its fast kernel takes about as long for 1000000 pixels as the degridder. With
          the reference kernel this is so for 60000 pixels, and in a smaller image for
          fewer, too. 0: no sum. The attribute ``measurement_equation`` of the image
          has the number.
        - ``convolution_function_tolerance`` (default 1e-4, 3e-5 to 1e-2): the error
          of the degridder, rms, in units of the visibilities of its pixels. It sets
          the steps, the support and the radius of the tables of the beams, and their
          number: with the default nearly each channel of the data has its own.

        One table for one beam model takes 0.44 GiB at a tolerance of 1e-4 and 0.02
        GiB at 1e-3 for the VLASS. Each prediction makes them again, for one channel
        of the image after the other, and has at most 2 GiB of them in the memory at a
        time, unless one alone has more.

        Of the ``data_effects`` the degridder has the aberration only. The pixels that go
        through it do not get the mean over a channel or its smoothing, nor the mean over an
        integration. A larger ``n_dft_pixels`` keeps these effects. In a continuum image with
        these effects the sum gets the pixels for which the degridder would make the largest
        error, and far from the phase centres these can be faint.

        The degridder takes the mean of the pointings and of the parallactic angles of
        two antennas. If they differ, its error is larger than the tolerance: for the
        VLASS 7e-4 (2e-3 in RL and LR) with 20 arcsec between the pointings (rms), and
        more for antennas with different beams. Each prediction measures the error
        with a part of the data. There is a warning if it is more than 10 times the
        tolerance in units of the visibilities of all pixels. The record of the
        deconvolution has the error in units of the visibilities of the faint pixels
        as ``gridded_prediction_error`` (NaN: not measured), and as
        ``gridded_model_flux`` the flux that went through the degridder.

        In a continuum image each channel of the data has the flux densities that the
        Taylor terms give there. The pixels with the exact sum are those with the largest
        value of the sky model times ``PRIMARY_BEAM`` in the band, and the same ones for all
        channels. There are tables at some frequencies only, and a channel between two of
        them takes both, with the weights of a linear interpolation. The tables are as near
        to each other as the ``convolution_function_tolerance`` needs, for the VLA in the
        band S about 50 MHz. The two of a channel have at most 2 GiB together. If this is
        not possible at the frequency of one image channel, all pixels have the exact sum in
        the whole run, and there is one warning before it.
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

    Returns
    -------
    dict
        ``taylor_sums_xds``, the sums
        :data:`~astroviper.processing_functions.imaging.residual_update.taylor_sky_sums.TAYLOR_SUMS`,
        and ``timing_node_tasks``, one row.
    """
    from astroviper.processing_functions.imaging.config_check.mosaic import (
        find_times_that_reach_image,
    )
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.imager_registry import IMAGERS
    from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights import (
        calculate_imaging_weights,
    )
    from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
        add_mosaic_data_group,
        add_tangent_plane_geometry,
    )
    from astroviper.processing_functions.imaging.imaging_setup.wide_field_products import (
        make_antenna_responses,
    )
    from astroviper.processing_functions.imaging.residual_update.taylor_sky_sums import (
        make_taylor_sums,
    )
    from astroviper.processing_functions.imaging.residual_update_continuum_wide_field import (
        residual_update_continuum_wide_field,
    )
    from astroviper.processing_functions.imaging.utils import accumulate_timing
    from astroviper.utils.io.antenna_response_model import load_beam_models

    task_start = time.time()
    beam_models = load_beam_models(beam_models)
    config = {**locals(), "kernels": kernels}
    sky_xds = _from_graph(image_store, sky_xds, OF_MODEL_UPDATE)
    taylor_normalization_xds = setup_products["taylor_normalization_xds"]
    has_tables = GRIDDERS[gridder].applies_beam
    is_mosaic = IMAGERS[imager].field_layout == "mosaic"
    # The data group that the imager grids. That of a mosaic is made here.
    group_name = IMAGERS[imager].gridded_data_group_name
    group_name = group_name or processing_set_data_group_name
    sums_xds, timing, n_blocks, is_checked = None, {}, 0, input_checked
    observations = {}
    for image_channel in image_channels:
        earlier_observations, observations = observations, {}
        of_channel = {"taylor_normalization_xds": taylor_normalization_xds}
        beam_radius = None
        if has_tables:
            start = time.time()
            of_channel["gcf_xds"] = read_cache_dataset(
                image_store, "gridder_tables", str(image_channel["image_channel"])
            )
            _add_seconds(timing, "T_load", start)
        if is_mosaic:
            beam_radius = of_channel["gcf_xds"].LARGEST_POINTING_DISTANCE.values
        for data_selection in data_blocks(
            image_channel["data_selection"], image_channel.get("n_data_blocks", 1)
        ):
            img_xds = _make_channel_image(config, image_channel, timing)
            if sums_xds is None:
                sums_xds = make_taylor_sums(
                    img_xds, taylor_normalization_xds, single_precision_image
                )
            ps_xdt = _load_data(
                config,
                img_xds,
                image_channel,
                data_selection,
                timing,
                earlier_observations,
                observations,
                beam_radius,
            )
            n_blocks += 1
            if not len(ps_xdt):
                # No beam of the block reaches the image.
                continue
            products = dict(of_channel)
            start = time.time()
            if is_mosaic:
                add_mosaic_data_group(
                    ps_xdt,
                    img_xds,
                    find_times_that_reach_image(
                        ps_xdt, img_xds, beam_models, beam_params
                    ),
                    processing_set_data_group_name,
                    group_name,
                )
            if caches_imaging_weights:
                _load_weights(config, ps_xdt, timing, group_name)
            else:
                calculate_imaging_weights(
                    ps_xdt,
                    img_xds,
                    imaging_weights_params=imaging_weights_params,
                    ms_data_group_in_name=group_name,
                    ms_data_group_out_name=group_name,
                    ms_data_group_out_modified={"weight_imaging": "WEIGHT_IMAGING"},
                    overwrite=True,
                    processing_function_threads=processing_function_threads,
                    kernels=kernels,
                    input_checked=True,
                )
            if sky_xds is not None or has_tables:
                products["antenna_responses"] = make_antenna_responses(
                    ps_xdt, img_xds, beam_models, beam_params, group_name
                )
            if has_tables:
                add_tangent_plane_geometry(
                    ps_xdt, img_xds, products["antenna_responses"], group_name
                )
            _add_seconds(timing, "T_prep", start)
            timing_df = residual_update_continuum_wide_field(
                ps_xdt,
                img_xds,
                sums_xds,
                image_params,
                products,
                sky_xds,
                imager=imager,
                processing_set_data_group_name=processing_set_data_group_name,
                single_precision_image=single_precision_image,
                processing_function_threads=processing_function_threads,
                fft_backend=fft_backend,
                gridding_kernel_params=gridding_kernel_params,
                task_id=task_id,
                kernels=kernels,
                input_checked=is_checked,
                gridder=gridder,
                visibility_prediction_params=visibility_prediction_params,
            )
            is_checked = True
            accumulate_timing(timing, timing_df.filter(regex="^T_"))
            _release(ps_xdt, img_xds)
            ps_xdt = img_xds = products = None
    return _task_result(config, sums_xds, timing, task_start, n_data_blocks=n_blocks)


def data_blocks(data_selection, n_blocks):
    """Divide the data channels of an image channel into parts that are imaged one by one.

    Parameters
    ----------
    data_selection : dict
        ``{Measurement Set: {"frequency": slice, ...}}``.
    n_blocks : int
        Each part has the same share of the channels of each Measurement Set. A Measurement
        Set with fewer channels than parts is in some of them only.

    Yields
    ------
    dict
        The data selection of one part.
    """
    for block in range(n_blocks):
        selection = {}
        for ms_name, of_ms in data_selection.items():
            channels = of_ms["frequency"]
            first, last = (
                channels.start + (channels.stop - channels.start) * number // n_blocks
                for number in (block, block + 1)
            )
            if last > first:
                selection[ms_name] = {**of_ms, "frequency": slice(first, last)}
        if selection:
            yield selection


def _make_channel_image(config, image_channel, timing):
    """The empty image of one image channel. ``config`` has the parameters of the node."""
    start = time.time()
    img_xds = make_task_image(
        config["image_params"],
        image_channel["task_coords"],
        config["instrument_polarization_basis"],
    )
    _add_seconds(timing, "T_make_empty_image", start)
    return img_xds


def _load_data(
    config,
    img_xds,
    image_channel,
    data_selection,
    timing,
    earlier_observations,
    observations,
    beam_radius=None,
):
    """Data of an image channel without imaging weights and without the known sources. They
    have the geometry of the observation and what the prediction needs for ``data_effects``.
    ``config`` has the parameters of the node.

    Those of a mosaic are without the integrations whose beams do not reach the image, which
    can be all of them, and what differs only in its times is one Measurement Set.

    ``observations`` is a dict that gets what the Measurement Sets have for all their channels
    (:func:`_observation_of`), and ``earlier_observations`` that of the image channel before.
    If both have the same integrations, nothing of it is read or calculated again.
    ``beam_radius`` is that of ``find_times_that_reach_image``."""
    from astroviper.processing_functions.coordinates.observation_geometry import (
        add_observation_geometry,
    )
    from astroviper.processing_functions.imaging.imager_registry import IMAGERS
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        calculate_frequency_boundaries,
    )
    from astroviper.processing_functions.visibility_manipulation.join_measurement_sets import (
        join_measurement_sets,
    )
    from astroviper.processing_functions.visibility_prediction.data_effects import (
        needs_integration_times,
    )
    from astroviper.processing_functions.visibility_prediction.image_point_sources import (
        image_reference_direction,
    )
    from astroviper.utils.data_tree import release_data_tree

    start = time.time()
    data_group_name = config["processing_set_data_group_name"]
    threads = config["processing_function_threads"]
    # The integrations of each Measurement Set: all of its selection but the channels.
    keys = {
        ms_name: (ms_name, _selection_key({**selection, "frequency": None}))
        for ms_name, selection in data_selection.items()
    }
    kept = earlier_observations | observations
    is_kept = all(key in kept for key in keys.values())
    ps_xdt = load_task_visibilities(
        img_xds,
        None,
        config["io_engine"],
        config["input_data_store"],
        data_selection,
        image_channel["task_coords"],
        data_group_name,
        config["instrument_polarization_basis"],
        config["data_group"],
        processing_function_threads=threads,
        load_sub_datasets=not is_kept,
        load_integration_times=needs_integration_times(config["data_effects"]),
    )
    # An earlier run can have left its weights there.
    _unregister_imaging_weights_continuum(
        ps_xdt, processing_set_data_group_name=data_group_name
    )
    if is_kept:
        for ms_name, key in keys.items():
            observations[key] = kept[key]
            _attach_observation(ps_xdt[ms_name], kept[key])
    _add_seconds(timing, "T_load", start)
    if not is_kept:
        start = time.time()
        add_observation_geometry(
            ps_xdt,
            data_group_name,
            image_reference_direction(img_xds)[1],
            len(config["beam_models"]),
            config["beam_model_map"],
            config["pointing"],
            config["parallactic_angle_site"],
        )
        for ms_name, key in keys.items():
            observations[key] = _observation_of(ps_xdt[ms_name])
        _add_seconds(timing, "T_observation_geometry", start)
    components_xds = None
    if config["sky_components"] is not None:
        # The user knows the channels of the request, not those of the image.
        frequency = np.asarray(config["sky_components_frequency"], dtype=float)
        components_xds = img_xds.drop_dims("frequency").assign_coords(
            frequency=("frequency", frequency)
        )
        components_xds.frequency.attrs["frequency_boundaries"] = (
            calculate_frequency_boundaries(frequency)
        )
    is_mosaic = IMAGERS[config["imager"]].field_layout == "mosaic"
    if is_mosaic and beam_radius is None:
        beam_radius = image_channel["task_coords"]["frequency"].get("beam_radius")
    _, seconds = _prepare_wide_field(
        ps_xdt,
        img_xds,
        config["beam_models"],
        config["beam_model_map"],
        config["beam_params"],
        config["pointing"],
        config["parallactic_angle_site"],
        config["data_effects"],
        config["sky_components"],
        data_group_name,
        threads,
        is_mosaic=is_mosaic,
        beam_radius=beam_radius,
        components_xds=components_xds,
        kernels=config["kernels"],
    )
    for name, value in seconds.items():
        timing[name] = timing.get(name, 0.0) + value
    if is_mosaic and len(ps_xdt):
        start = time.time()
        joined = join_measurement_sets(ps_xdt)
        release_data_tree(ps_xdt)
        ps_xdt = joined
        _add_seconds(timing, "T_join_measurement_sets", start)
    return ps_xdt


def _selection_key(value):
    """The full selection, including the samples of the pointing table. An array of
    indices can differ only in a part left out of its printed representation."""
    if isinstance(value, dict):
        return tuple(
            (name, _selection_key(item)) for name, item in sorted(value.items())
        )
    if isinstance(value, slice):
        return ("slice", value.start, value.stop, value.step)
    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, (list, tuple)):
        return tuple(_selection_key(item) for item in value)
    return value


def _observation_of(ms_xdt):
    """What a Measurement Set has for all its channels: its sub-datasets, among them the
    geometry of the observation, the field of each integration and the attributes of the
    axes."""
    return {
        "field_name": ms_xdt.coords["field_name"].variable,
        "attributes": {name: ms_xdt[name].attrs for name in ("time", "frequency")},
        "sub_datasets": {
            name: node.to_dataset(inherit=False)
            for name, node in ms_xdt.children.items()
        },
    }


def _attach_observation(ms_xdt, observation):
    """Give a Measurement Set, in place, the ``observation`` of the same integrations in other
    channels, from :func:`_observation_of`."""
    ms_xdt.coords["field_name"] = observation["field_name"]
    for name, attributes in observation["attributes"].items():
        ms_xdt[name].attrs = {**attributes, **ms_xdt[name].attrs}
    for name, sub_xds in observation["sub_datasets"].items():
        # The node is a shallow copy: what is added to it stays with this Measurement Set.
        ms_xdt[name] = xr.DataTree(sub_xds)


def _load_weights(config, ps_xdt, timing, group_name):
    """Give a data group the imaging weights of the cache."""
    start = time.time()
    _load_continuum_weights_in_place(ps_xdt, config["image_store"], group_name)
    _add_seconds(timing, "T_load", start)


def _add_seconds(timing, name, start):
    timing[name] = timing.get(name, 0.0) + time.time() - start


def _release(ps_xdt, img_xds):
    """Take the data and the image of a block apart, so that their memory is free at once."""
    from astroviper.utils.data_tree import clear_cached_accessors, release_data_tree

    release_data_tree(ps_xdt)
    clear_cached_accessors(img_xds)


def _task_result(config, sums_xds, timing, task_start, **counts):
    """What a map task returns. ``config`` has the parameters of the node."""
    from astroviper.processing_functions.imaging.utils import (
        CONTINUUM_IMAGING_TIMING_PHASES,
        IMAGING_TIMING_TOTAL_KEY,
    )
    from astroviper.utils.timing import print_timing_summary

    timing_df = _timing_row(
        {
            "task_id": config["task_id"],
            "n_channels": len(config["image_channels"]),
            "n_taylor_terms": config["image_params"]["n_taylor_terms"],
            **counts,
            **timing,
        },
        IMAGING_TIMING_TOTAL_KEY,
        task_start,
    )
    seconds = timing_df[IMAGING_TIMING_TOTAL_KEY].iloc[0]
    limit = config["task_time_kill_switch_seconds"]
    if limit is not None and seconds > limit:
        log_path = write_task_kill_switch_log(
            timing_df,
            seconds,
            limit,
            config["image_store"],
            config["task_id"],
            timing_df["hostname"].iloc[0],
        )
        message = (
            f"task_time_kill_switch tripped: task {config['task_id']} took {seconds:.1f}s > "
            f"{limit}s threshold. Aborting the run. Timing log written to: {log_path}"
        )
        logger.error(message)
        raise RuntimeError(message)
    print_timing_summary(
        timing_df,
        CONTINUUM_IMAGING_TIMING_PHASES,
        total_key=IMAGING_TIMING_TOTAL_KEY,
        printer=logger.debug,
    )
    result = {"taylor_sums_xds": sums_xds, "timing_node_tasks": timing_df}
    prepare_continuum_result_for_transfer(result)
    return result


def _timing_row(timing, total_name, start):
    """One row for a node that began at ``start``: its times with the sum ``total_name``,
    where it ran, and the largest memory of its process until now."""
    return pd.DataFrame(
        [
            {
                **timing,
                total_name: time.time() - start,
                "start_unixtime": start,
                "peak_resident_bytes": peak_resident_bytes(),
                **execution_identity(),
            }
        ]
    )


def add_taylor_sums(input_data, input_params):
    """Add the sums of map tasks or of other reduce nodes, in the memory of the first one.

    So a reduce node needs no third image. All inputs are checked before the first one is
    changed. No other node reads it.

    Parameters
    ----------
    input_data : list of dict
        Results of :func:`continuum_wide_field_setup_node` or of
        :func:`residual_update_continuum_wide_field_node`. Changed in place: the sums of the
        first one, unless its arrays can only be read, as after a transfer between workers.
        Then they are copied.
    input_params : dict
        ``imager``, ``gridder`` and ``is_first_cycle``, ``True`` for the setup, choose the
        ``additive_variables`` of the imager.

    Returns
    -------
    dict
        The keys of an input, and ``timing_reduce_nodes``, the records of the reduce nodes.

    Raises
    ------
    ValueError
        If the sums of two inputs have different shapes or Taylor terms.
    """
    from astroviper.processing_functions.imaging.imager_registry import IMAGERS
    from astroviper.processing_functions.imaging.residual_update.predict_taylor_sky import (
        largest_gridded_prediction,
    )

    start = time.time()
    names = IMAGERS[input_params["imager"]].additive_variables(
        input_params["gridder"], input_params["is_first_cycle"], False, None
    )
    total_xds, *others = (result["taylor_sums_xds"] for result in input_data)
    for other_xds in others:
        for name in names:
            shapes = total_xds[name].shape, other_xds[name].shape
            if shapes[0] != shapes[1]:
                raise ValueError(
                    f"{name} of two tasks must have the same shape, got {shapes[0]} and "
                    f"{shapes[1]}."
                )
        terms = [xds.attrs.get("taylor_terms") for xds in (total_xds, other_xds)]
        if terms[0] != terms[1]:
            raise ValueError(
                "The sums of two tasks must have the same Taylor terms, got "
                f"{terms[0]} and {terms[1]}."
            )
    for name in names if others else ():
        values = total_xds[name].values
        if not values.flags.writeable:
            values = values.copy()
        for other_xds in others:
            values += other_xds[name].values
        total_xds[name] = total_xds[name].copy(data=values)
    # The radius up to which each beam model is known, of all tasks that have its antennas.
    ends = {}
    for xds in (total_xds, *others):
        ends |= xds.attrs.get("beam_ends", {})
    if "beam_ends" in total_xds.attrs:
        total_xds.attrs["beam_ends"] = ends
    prediction = largest_gridded_prediction(
        xds.attrs.get("gridded_prediction") for xds in (total_xds, *others)
    )
    if prediction is not None:
        total_xds.attrs["gridded_prediction"] = prediction
    timing, records = gather_timing(input_data)
    return {
        "taylor_sums_xds": total_xds,
        "timing_node_tasks": timing,
        "timing_reduce_nodes": [*records, reduce_record(start, input_data, timing)],
    }


def continuum_wide_field_setup_append_node(input_data, input_params):
    """Make what no imaging cycle changes, from the sums of the setup.

    Parameters
    ----------
    input_data : dict
        The sums of all image channels, from :func:`add_taylor_sums` or of the only task.
        Its arrays are changed in place.
    input_params : dict
        - ``imager``, ``gridder``, ``image_store``, ``io_engine``, ``compressor``,
          ``processing_function_threads`` and ``kernels``,
        - ``cycle_control_params``, with ``primary_beam_limit`` and ``psf_region_size``,
        - ``image_data_variables_keep``: with ``"point_spread_function"`` its images are
          written also if the regions have their own PSFs,
        - ``restoring_beam``, or ``None``,
        - ``keep_weight_sums``: the result then has ``weight_sums_xds``.

    Returns
    -------
    dict
        - ``static_xds``: the image without its images, with the clean beam, the largest side
          lobe and the attributes. ``PRIMARY_BEAM``, ``N_TAYLOR_TERMS`` and, where it is
          needed, ``POINT_SPREAD_FUNCTION`` are variables of the image store now.
        - ``setup_products``: ``taylor_normalization_xds``, from
          :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`,
          and with ``psf_region_size`` ``regions_xds``, from
          :func:`~astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions.make_regions`.
        - ``weight_sums_xds``: the sums from which ``taylor_normalization_xds`` is made, with
          the axis of the image channels, for the Taylor terms of a known sky.
        - ``timing_node_tasks``, ``timing_reduce_nodes`` and ``timing_append_node``.

    Raises
    ------
    ValueError
        If too few image channels have data for the number of Taylor terms, if a correlation
        has none, if the fit of the clean beam fails where a ``restoring_beam`` needs it, or
        if this beam does not contain the clean beam.
    """
    from astroviper.processing_functions.imaging.imager_registry import IMAGERS
    from astroviper.processing_functions.imaging.imaging_setup.fit_point_spread_function_continuum import (
        point_spread_function_gaussian_fit_continuum,
    )
    from astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions import (
        make_regions,
    )
    from astroviper.processing_functions.imaging.imaging_setup.taylor_setup_sums import (
        WEIGHT_SUMS,
    )
    from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
        make_taylor_normalization,
    )
    from astroviper.utils.io.image_store import write_image_planes

    start = time.time()
    timing_node_tasks, records = gather_timing([input_data])
    img_xds = input_data["taylor_sums_xds"]
    threads = input_params["processing_function_threads"]
    controls = input_params["cycle_control_params"]
    result = {}
    if input_params.get("keep_weight_sums", False):
        result["weight_sums_xds"] = img_xds[list(WEIGHT_SUMS)].copy(deep=True)
    setup_products = {"taylor_normalization_xds": make_taylor_normalization(img_xds)}
    combine_params = {
        "setup_products": setup_products,
        "image_data_group_in_name": "residual",
        "processing_function_threads": threads,
        "primary_beam_limit": controls["primary_beam_limit"],
        "gridder": input_params["gridder"],
        "kernels": input_params["kernels"],
    }
    IMAGERS[input_params["imager"]].combine(
        img_xds, combine_params, None, initialize_static_products=True
    )
    point_spread_function_gaussian_fit_continuum(
        img_xds, processing_function_threads=threads
    )
    _check_restoring_beam(img_xds, input_params["restoring_beam"])
    names = ["PRIMARY_BEAM", "N_TAYLOR_TERMS"]
    if controls.get("psf_region_size") is not None:
        setup_products["regions_xds"] = make_regions(
            img_xds,
            controls["psf_region_size"],
            controls["primary_beam_limit"],
            setup_products["taylor_normalization_xds"],
            threads,
        )
    if (
        "regions_xds" not in setup_products
        or input_params["restoring_beam"] is not None
        or "point_spread_function" in input_params["image_data_variables_keep"]
    ):
        names.append("POINT_SPREAD_FUNCTION")
    start_write = time.time()
    write_image_planes(
        input_params["image_store"],
        img_xds,
        names,
        img_xds.polarization.values.tolist(),
        input_params["compressor"],
        input_params["io_engine"],
    )
    timing = {"T_write": time.time() - start_write}
    result |= {
        "static_xds": _without_images(img_xds),
        "setup_products": setup_products,
        "timing_node_tasks": timing_node_tasks,
        "timing_reduce_nodes": records,
        "timing_append_node": _timing_row(timing, "T_append_node", start),
    }
    prepare_continuum_result_for_transfer(result)
    return result


def _check_restoring_beam(img_xds, restoring_beam):
    """The restoration takes the residual from the clean beam to ``restoring_beam``: refuse one
    that does not contain the clean beam, before the first imaging cycle."""
    if restoring_beam is None:
        return
    from astroviper.processing_functions.image_analysis.common_beam import (
        correcting_beam,
    )

    data_group = img_xds.attrs["data_groups"]["residual"]
    beam = img_xds[data_group["beam_fit_params_point_spread_function"]]
    # The restoration takes that of the first Stokes parameter for all.
    beam = beam.isel(polarization=[0])
    values = beam.values
    if not (np.isfinite(values).all() and (values[..., :2] > 0.0).all()):
        raise ValueError(
            f"The PSF fit failed (beam {values.reshape(-1, 3).tolist()} rad): the restore "
            "needs the PSF beam to take the residual to restoring_beam "
            f"{list(map(float, restoring_beam))} rad."
        )
    correcting_beam(beam, restoring_beam)


def _without_images(img_xds):
    """The image without the variables that have a value for each pixel."""
    small_xds = img_xds.drop_vars(
        [name for name, image in img_xds.data_vars.items() if "l" in image.dims]
    )
    small_xds.attrs = copy.deepcopy(img_xds.attrs)
    return small_xds


@shares_param_docs
def taylor_region_functions_node(
    regions,
    static_xds,
    setup_products,
    image_store,
    processing_function_threads=1,
    fft_backend="scipy",
    task_id=0,
    *,
    kernels: str | dict | None = None,
):
    """The functions of some regions of a continuum image, in the cache ``region_functions``.

    They are those of
    :func:`~astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions.make_taylor_region_functions`,
    made of the weights that the setup has written for all image channels.

    Parameters
    ----------
    regions : list of int
        Numbers of the regions of this task.
    static_xds : xarray.Dataset
        The image without its images, from :func:`continuum_wide_field_setup_append_node`.
    setup_products : dict
        From the same node, with ``regions_xds``.
    image_store : str
        Path/URL of the on-disk Zarr image cube.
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
    task_id : int, optional
        Identifier of the parallel chunk being processed.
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
    dict
        ``region_records``: for each region its number, the number of its orthonormal terms and
        the largest side lobe in all of them; and ``timing_node_tasks``, one row.
    """
    from astroviper.processing_functions.imaging.imager_registry import IMAGERS
    from astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions import (
        join_round_beams,
        largest_side_lobe_of_terms,
        make_taylor_region_functions,
        needs_round_beam,
    )
    from astroviper.processing_functions.imaging.utils import IMAGING_TIMING_TOTAL_KEY

    task_start = time.time()
    timing = {"task_id": task_id, "n_psf_region": len(regions)}
    names = _open_cache(image_store, "region_weights").group_keys()
    region_weights = {
        name: read_cache_dataset(image_store, "region_weights", name)
        for name in sorted(names)
    }
    round_beam = None
    is_mosaic = IMAGERS[static_xds.attrs["imager"]].field_layout == "mosaic"
    if is_mosaic and needs_round_beam(region_weights):
        round_beam = join_round_beams(
            [
                read_cache_dataset(
                    image_store, "gridder_tables", name, only=["ROUND_BEAM"]
                )
                for name in _open_cache(image_store, "gridder_tables").group_keys()
            ],
            setup_products["taylor_normalization_xds"].image_channel.values,
        )
    _add_seconds(timing, "T_load", task_start)
    cell = [np.diff(static_xds[axis].values[:2]).item() for axis in ("l", "m")]
    records = []
    for region in regions:
        start = time.time()
        functions, factor = make_taylor_region_functions(
            region_weights,
            setup_products["regions_xds"],
            region,
            setup_products["taylor_normalization_xds"],
            static_xds,
            round_beam,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            kernels=kernels,
        )
        side_lobe = largest_side_lobe_of_terms(
            functions,
            factor,
            cell,
            processing_function_threads=processing_function_threads,
        )
        records.append((region, len(factor), side_lobe))
        _add_seconds(timing, "T_region_functions", start)
        start = time.time()
        functions_xds = xr.Dataset(
            {
                "REGION_FUNCTIONS": (
                    ("psf_taylor_order", "l_window", "m_window"),
                    functions,
                ),
                "TERM_FACTOR": (("taylor_term", "orthonormal_term"), factor),
            }
        )
        write_cache_dataset(image_store, "region_functions", str(region), functions_xds)
        del functions_xds, functions
        _add_seconds(timing, "T_write", start)
    timing_df = _timing_row(timing, IMAGING_TIMING_TOTAL_KEY, task_start)
    return {"region_records": records, "timing_node_tasks": timing_df}


def gather_region_records(input_data, input_params):
    """Join the results of :func:`taylor_region_functions_node`.

    Parameters
    ----------
    input_data : list of dict
        Results of these tasks, or of this function.
    input_params : dict
        Not used.

    Returns
    -------
    dict
        The keys of an input, and ``timing_reduce_nodes``.
    """
    start = time.time()
    timing, records = gather_timing(input_data)
    return {
        "region_records": [
            record for result in input_data for record in result["region_records"]
        ],
        "timing_node_tasks": timing,
        "timing_reduce_nodes": [*records, reduce_record(start, input_data, timing)],
    }


def continuum_wide_field_regions_append_node(input_data, input_params):
    """Give the image without its images what cycle control needs of the regions.

    Parameters
    ----------
    input_data : dict
        From :func:`gather_region_records`, or of the only task.
    input_params : dict
        ``static_xds`` and ``setup_products`` of
        :func:`continuum_wide_field_setup_append_node`, and ``cycle_control_params`` with
        ``psf_region_size``.

    Returns
    -------
    dict
        ``static_xds``, a new one with the results of
        :func:`~astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions.install_taylor_regions`,
        ``timing_node_tasks`` and ``timing_reduce_nodes``.
    """
    from astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions import (
        install_taylor_regions,
    )

    timing, records = gather_timing([input_data])
    static_xds = _without_images(input_params["static_xds"])
    _, n_terms, side_lobes = zip(*sorted(input_data["region_records"]), strict=True)
    install_taylor_regions(
        static_xds,
        input_params["setup_products"]["regions_xds"],
        input_params["cycle_control_params"]["psf_region_size"],
        n_terms,
        side_lobes,
    )
    return {
        "static_xds": static_xds,
        "timing_node_tasks": timing,
        "timing_reduce_nodes": records,
    }


def continuum_wide_field_append_node(input_data, input_params):
    """Make the residual image of a residual update and, if the run goes on, a model update.

    It calls
    :func:`~astroviper.processing_functions.imaging.model_update_continuum_wide_field.model_update_continuum_wide_field`
    with the images and the states that the last call has left.

    Parameters
    ----------
    input_data : dict
        The sums of all image channels, from :func:`add_taylor_sums` or of the only task.
        Its arrays are changed in place.
    input_params : dict
        - ``static_xds`` and ``setup_products``, from
          :func:`continuum_wide_field_setup_append_node` and
          :func:`continuum_wide_field_regions_append_node`,
        - ``number``: the number of this residual update in the run, under which the node
          writes to the caches,
        - ``last_result``: what this node has returned after the last residual update, ``None``
          after the first one,
        - ``imager``, ``image_store``, ``io_engine``, ``compressor``, ``cycle_control_params``,
          ``deconvolver``, ``auto_mask_params``, ``n_planes_at_once``,
          ``processing_function_threads``, ``fft_backend`` and ``kernels``,
        - ``has_clean_mask``: the cache ``clean_mask`` has the entry ``user``,
          ``[1, 1, 1, n_l, n_m]``,
        - ``image_data_variables_keep``: with ``"mask"`` the last mask is written.

    Returns
    -------
    dict
        What ``model_update_continuum_wide_field`` returns, for the next call and the record. A
        large dataset, and each mask, is the name of its entry in the cache instead. After
        the outcome ``"converged"`` the cache ``residual`` has the residual image, under
        ``number``. Also ``chi_squared`` and ``n_valid``, ``[n_image_channel]``, from the
        sums, ``timing_node_tasks`` and ``timing_reduce_nodes``.
    """
    from astroviper.processing_functions.imaging.imager_registry import IMAGERS
    from astroviper.processing_functions.imaging.model_update_continuum_wide_field import (
        model_update_continuum_wide_field,
    )
    from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
        turn_taylor_residual,
    )
    from astroviper.processing_functions.imaging.utils import record_cycle_time
    from astroviper.processing_functions.imaging.utils.clean_mask import (
        install_clean_mask,
    )
    from astroviper.utils.data_group_tools import set_data_group_roles_xds
    from astroviper.utils.io.image_store import write_image_planes

    start = time.time()
    timing_node_tasks, records = gather_timing([input_data])
    image_store = input_params["image_store"]
    threads = input_params["processing_function_threads"]
    entry = str(input_params["number"])
    setup_products = dict(input_params["setup_products"])
    names = ["PRIMARY_BEAM"]
    if "regions_xds" in setup_products:
        setup_products["read_region"] = functools.partial(
            _read_region, _open_cache(image_store, "region_functions")
        )
    else:
        names.append("POINT_SPREAD_FUNCTION")
    img_xds = _with_static_images(input_params["static_xds"], image_store, names)
    sums_xds = input_data["taylor_sums_xds"]
    prediction = sums_xds.attrs.get("gridded_prediction")
    if prediction is not None:
        setup_products["gridded_model_flux"] = prediction["model_flux"][None]
        setup_products["gridded_prediction_error"] = np.array([prediction["error"]])
    for name in sums_xds.data_vars:
        img_xds[name] = sums_xds[name]
    set_data_group_roles_xds(
        img_xds, "residual", sums_xds.attrs["data_groups"]["residual"]
    )
    combine_params = {
        "setup_products": setup_products,
        "image_data_group_in_name": "residual",
        "processing_function_threads": threads,
        "kernels": input_params["kernels"],
    }
    IMAGERS[input_params["imager"]].combine(
        img_xds, combine_params, None, initialize_static_products=False
    )
    if input_params["has_clean_mask"]:
        clean_mask = read_cache_planes(image_store, "clean_mask", "user")
        install_clean_mask(img_xds, clean_mask[0, 0, 0])
    turn_taylor_residual(
        img_xds,
        setup_products["taylor_normalization_xds"],
        True,
        processing_function_threads=threads,
    )
    last = input_params["last_result"] or {}
    auto_mask_state = last.get("auto_mask_state")
    if auto_mask_state is not None:
        auto_mask_state = {
            **auto_mask_state,
            "mask": read_cache_planes(
                image_store, "clean_mask", auto_mask_state["mask"]
            ),
        }
    fit = {
        "chi_squared": img_xds.CHI_SQUARED.values[0].copy(),
        "n_valid": img_xds.N_VALID.values[0].copy(),
    }
    seconds = time.time() - start

    result = model_update_continuum_wide_field(
        img_xds,
        setup_products,
        _from_graph(image_store, last.get("sky_xds")),
        input_params["cycle_control_params"],
        cycle_control_state=last.get("cycle_control_state"),
        imaging_dict=last.get("imaging_dict"),
        deconvolver=input_params["deconvolver"],
        auto_mask_params=input_params["auto_mask_params"],
        auto_mask_state=auto_mask_state,
        imager=input_params["imager"],
        processing_function_threads=threads,
        fft_backend=input_params["fft_backend"],
        model_history=_map_best_models(
            functools.partial(_from_graph, image_store), last.get("model_history")
        ),
        read_previous_residual=lambda rows: read_cache_planes(
            image_store, "residual", str(last["number"]), rows=rows
        ),
        write_previous_residual=functools.partial(
            write_cache_planes, image_store, "residual", entry
        ),
        n_planes_at_once=input_params["n_planes_at_once"],
        kernels=input_params["kernels"],
        input_checked=True,
    )

    start_write = time.time()
    if result["outcome"] == "converged":
        write_cache_planes(image_store, "residual", entry, img_xds[_RESIDUAL].values)
        if (
            "mask" in input_params["image_data_variables_keep"]
            and "mask" in img_xds.attrs["data_groups"]["residual"]
        ):
            write_image_planes(
                image_store,
                img_xds,
                ["MASK"],
                img_xds.polarization.values.tolist(),
                input_params["compressor"],
                input_params["io_engine"],
            )
    if result["auto_mask_state"] is not None:
        write_cache_planes(
            image_store, "clean_mask", entry, result["auto_mask_state"]["mask"]
        )
        result["auto_mask_state"] = {**result["auto_mask_state"], "mask": entry}
    result["sky_xds"] = _to_graph(image_store, f"last_{entry}", result["sky_xds"])
    result["model_history"] = _map_best_models(
        functools.partial(_to_graph, image_store, f"best_{entry}"),
        result["model_history"],
    )
    # The residual update of a cycle takes as long as its longest task.
    of_tasks = float(timing_node_tasks["T_image_cube_task"].max())
    record_cycle_time(result["residual_statistics"], "t_residual_update", of_tasks)
    if result["outcome"] == "continue":
        for fields in result["imaging_dict"].values():
            fields["t_residual_update"] = [
                *fields.get("t_residual_update", []),
                of_tasks,
            ]
    timing = {
        **result["timing_model_update"].iloc[0].to_dict(),
        "T_make_residual": seconds,
        "T_write": time.time() - start_write,
    }
    result |= fit | {
        "number": input_params["number"],
        "warning_of_prediction": None if prediction is None else prediction["warning"],
        "timing_model_update": _timing_row(timing, "T_model_update_node_task", start),
        "timing_node_tasks": timing_node_tasks,
        "timing_reduce_nodes": records,
    }
    prepare_continuum_result_for_transfer(result)
    return result


def _with_static_images(static_xds, image_store, names, polarization=slice(None)):
    """The image with images of the store that are the same for all Stokes parameters. Each is
    in the memory once."""
    import zarr

    img_xds = static_xds.isel(polarization=polarization)
    img_xds.attrs = copy.deepcopy(static_xds.attrs)
    found = zarr.open_group(image_store, mode="r", use_consolidated=False)
    for name in names:
        dims, shape = cache_array_dims(found[name]), list(found[name].shape)
        shape[dims.index("polarization")] = img_xds.sizes["polarization"]
        first = tuple(slice(1 if axis == "polarization" else None) for axis in dims)
        image = np.broadcast_to(found[name][first], shape)
        img_xds[name] = (dims, image, dict(found[name].attrs))
    return img_xds


def _open_cache(image_store, cache_name):
    return open_cache_group(
        image_store, cache_name, "r", f"The image store has no cache {cache_name!r}."
    )


def _read_region(group, region):
    """The functions and the factor of a region, as ``make_taylor_region_functions`` returned
    them."""
    return tuple(group[str(region)][name][:] for name in _REGION_ARRAYS)


def _to_graph(image_store, name, sky_xds):
    """A sky model for the next graph: itself, or the name of its entry in the cache."""
    if sky_xds is None or sky_xds.nbytes <= _LARGEST_IN_GRAPH:
        return sky_xds
    write_cache_dataset(image_store, "sky_model", name, sky_xds)
    return name


def _from_graph(image_store, sky_xds, without=()):
    """What :func:`_to_graph` was given. The variables ``without`` are not read."""
    if isinstance(sky_xds, str):
        return read_cache_dataset(image_store, "sky_model", sky_xds, without)
    return sky_xds


def _map_best_models(change, model_history):
    """The history with ``change`` of the best sky models."""
    if model_history is None:
        return None
    return {
        **model_history,
        "best_models": {
            channel: {**kept, "model": change(kept["model"])}
            for channel, kept in model_history["best_models"].items()
        },
    }


def continuum_wide_field_finalize_node(
    input_data, input_params, *, input_checked=False
):
    """Make and write the images of the last sky model and its residual.

    Stokes I, V, and Q with U follow one another, so that the images of two Stokes parameters
    at most are in the memory:
    :func:`~astroviper.processing_functions.imaging.imaging_conclude_continuum_wide_field.imaging_conclude_continuum_wide_field`.

    Parameters
    ----------
    input_data : dict
        What the imaging cycles have left: ``static_xds`` and ``setup_products``, as for
        :func:`continuum_wide_field_append_node`, and of the last result of that node
        ``number``, the entry of the residual in the cache ``residual``, and ``sky_xds``.
    input_params : dict
        ``imager``, ``image_store``, ``io_engine``, ``compressor``,
        ``image_data_variables_keep``, ``restore``, ``primary_beam_limit``,
        ``restoration_output``, ``restoring_beam``, ``processing_function_threads`` and
        ``fft_backend``.
    input_checked : bool, optional
        Whether the caller has checked the parameters.

    Returns
    -------
    dict
        ``static_xds``, the image without its images, with the data groups of the written ones
        and the restoring beam; and ``timing_finalization``, one row.
    """
    from astroviper.processing_functions.imaging.imaging_conclude_continuum_wide_field import (
        imaging_conclude_continuum_wide_field,
    )
    from astroviper.processing_functions.imaging.utils import (
        IMAGING_TIMING_TOTAL_KEY,
        accumulate_timing,
    )
    from astroviper.utils.io.image_store import (
        imaging_data_variables_and_dims_double_precision,
        write_image_planes,
    )

    start, timing, parts = time.time(), {}, []
    image_store = input_params["image_store"]
    setup_products = input_data["setup_products"]
    static_xds = input_data["static_xds"]
    sky_xds = _from_graph(image_store, input_data["sky_xds"], OF_MODEL_UPDATE)
    kept = {
        imaging_data_variables_and_dims_double_precision[key]["name"]
        for key in input_params["image_data_variables_keep"]
    }
    stokes = static_xds.polarization.values.tolist()
    names = ["PRIMARY_BEAM", "N_TAYLOR_TERMS"]
    # The turn to north needs Q and U together.
    for together in ("I", "V", "QU"):
        planes = [number for number, name in enumerate(stokes) if name in together]
        if not planes:
            continue
        planes = slice(planes[0], planes[-1] + 1)
        start_load = time.time()
        img_xds = _with_static_images(static_xds, image_store, names, planes)
        if input_params["restoring_beam"] is not None:
            # The restoration reads only the middle of it.
            stored_xds = xr.open_zarr(image_store, chunks=None, consolidated=False)
            img_xds["POINT_SPREAD_FUNCTION"] = stored_xds.POINT_SPREAD_FUNCTION.isel(
                polarization=planes
            )
        img_xds[_RESIDUAL] = (
            _IMAGE_DIMS,
            read_cache_planes(
                image_store, "residual", str(input_data["number"]), planes
            ),
        )
        img_xds.attrs["data_groups"]["residual"]["sky"] = _RESIDUAL
        _add_seconds(timing, "T_load", start_load)
        accumulate_timing(
            timing,
            imaging_conclude_continuum_wide_field(
                img_xds,
                setup_products,
                sky_xds,
                input_params["restore"],
                input_params["imager"],
                input_params["primary_beam_limit"],
                input_params["restoration_output"],
                input_params["restoring_beam"],
                input_params["processing_function_threads"],
                input_params["fft_backend"],
                input_checked=input_checked or bool(parts),
            ),
        )
        start_write = time.time()
        write_image_planes(
            image_store,
            img_xds,
            [
                name
                for name, image in img_xds.data_vars.items()
                if name in kept and "l" in image.dims and name not in names
            ],
            stokes,
            input_params["compressor"],
            input_params["io_engine"],
        )
        _add_seconds(timing, "T_write", start_write)
        parts.append(_without_images(img_xds))
        del img_xds
    static_xds = xr.concat(parts, "polarization", data_vars="minimal")
    result = {
        "static_xds": static_xds.sel(polarization=stokes),
        "timing_finalization": _timing_row(timing, IMAGING_TIMING_TOTAL_KEY, start),
    }
    prepare_continuum_result_for_transfer(result)
    return result
