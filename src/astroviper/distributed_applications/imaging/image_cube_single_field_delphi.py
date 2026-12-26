"""Single field cube imaging with every imaging parameter derived from the data.

:func:`image_cube_single_field_delphi` builds no graph itself. It reads the
metadata of the processing set (telescope, dish diameters, antenna positions,
correlations, frequencies, phase centre), runs one PSF pass
(:func:`~astroviper.distributed_applications.imaging.point_spread_function_cube_single_field.point_spread_function_cube_single_field`)
and two refits of the PSF of its highest channel, and derives from them every
argument of
:func:`~astroviper.distributed_applications.imaging.image_cube_single_field.image_cube_single_field`.
The arguments are written to a JSON parameters file, from which
``image_cube_single_field(parameters_file=...)`` reproduces the run, and the
cube is then imaged from that file.
"""

import importlib.metadata
import inspect
import json
import math
import os
from typing import Any

import toolviper.utils.parameter

from astroviper.distributed_applications.imaging.image_cube_single_field import (
    image_cube_single_field,
)
from astroviper.processing_functions.imaging.utils.imaging_parameter_heuristics import (
    FFT_PADDING,
    GRIDDING_KERNEL_PARAMS,
)
from astroviper.utils.param_docs import shares_param_docs

# toolviper reads the parameter-check schemas of this module's functions from
# parameter_json/<module name>.param.json beside it.
_PARAM_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "parameter_json"
)

PSF_FITTING_METHOD = "astroviper"
IMAGE_DATA_VARIABLES_KEEP = [
    "sky_model",
    "sky_residual",
    "point_spread_function",
    "primary_beam",
    "beam_fit_params_point_spread_function",
]

# The variables of the PSF pass written to the "derived" block.
_POINT_SPREAD_FUNCTION_VARIABLES = (
    "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
    "MAX_SIDELOBE_POINT_SPREAD_FUNCTION",
    "SENSITIVITY",
    "SENSITIVITY_NATURAL",
    "SUM_OF_WEIGHTS",
    "EFFECTIVE_NUMBER_OF_VISIBILITIES",
    "UV_DISTANCE_MAX",
    "UV_DISTANCE_MIN",
    "ABS_W_MAX",
    "FLAGGED_FRACTION",
)


@shares_param_docs
@toolviper.utils.parameter.validate(config_dir=_PARAM_CONFIG_DIR)
def image_cube_single_field_delphi(
    ps_store: str,
    image_store: str,
    pixels_per_beam: float = 5.0,
    image_edge_primary_beam_limit: float = 0.2,
    weighting: str = "briggs",
    robust: float | None = None,
    n_sigma: float = 3.0,
    processing_set_data_group_name: str = "corrected",
    field_name: str | None = None,
    scan_intents: list[str] | None = ["OBSERVE_TARGET#ON_SOURCE"],  # noqa: B006 - None means every intent, so the default stays a list; never mutated
    calculate_parameters_only: bool = False,
    parameters_file: str | None = None,
    overwrite: bool = False,
    n_mapping_parallelism: dict[str, int | None] | None = None,
    compute_backend: str = "dask",
    mpi_cluster_setup: dict[str, Any] | None = None,
    processing_function_threads: int = 1,
    fft_backend: str = "scipy",
    *,
    kernels: str | dict | None = None,
    input_checked=False,
) -> dict:
    """
    Image a single field cube with parameters derived from the data.

    The derivations, for ALMA (12 m and 7 m arrays), the VLA and the ngVLA:

    * ``primary_beam_params``: ``{"telescope": ...}`` from the telescope
      name (of the observation, else of the antennas) and the dish diameters
      (the smallest dish of a mixed ALMA array), see
      :func:`~astroviper.processing_functions.imaging.utils.imaging_parameter_heuristics.primary_beam_telescope`.
    * ``instrument_polarization_basis`` and the Stokes planes from the
      correlations every MSv4 holds: ``I, Q`` (linear) or ``I, V`` (circular)
      for the two parallel hands, ``I, Q, U, V`` for four correlations.
    * The frequency coordinate is every channel of the processing set and the
      phase direction is that of ``field_name`` (the centre field for
      ``None``).
    * Geometry: the field of view is 1.1 times the diameter at which the
      primary beam of the imager falls to ``image_edge_primary_beam_limit`` at
      the lowest frequency. The PSF pass uses the cell ``1 / (3 u_max)``, with
      ``u_max`` the longest antenna separation at the highest frequency, so
      that no sample falls off the uv grid. Its fits sample the minor axis
      with about 2 to 3 pixels, too few for a reliable fit, so the Stokes I
      PSF of the highest frequency with data is made and fitted twice more,
      at cells of 5 and 6.25 pixels across the minor axis that the plausible
      fits of the pass predict
      (:func:`~astroviper.processing_functions.imaging.utils.imaging_parameter_heuristics.beam_refit_cells`).
      The cube uses the cell that puts ``pixels_per_beam`` pixels across the
      minor axis of these refits; a refit counts only when it is plausible
      and agrees with the other refit or with the prediction
      (:func:`~astroviper.processing_functions.imaging.utils.imaging_parameter_heuristics.refitted_minor_axis`).
      Each image size is the next even 2, 3, 5 smooth size that covers the
      field of view.
    * Imaging weights: ``weighting`` with ``robust`` (``None``: 0.5 for ALMA
      and ACA, 2.0 for the VLA, the CASA pipeline values of a cube; the ngVLA
      has none, so Briggs weighting needs ``robust``, 0.5 in RADPS Memo 13).
    * Gridding kernel: the imager's default, least misfit, support 9,
      oversampling 300, linear interpolation, with ``fft_padding`` 1.2, the
      kernel of the dynamic range rule of RADPS Memo 13a: kernel errors of at
      most 0.1 sigma at a dynamic range of 1e4, that is a residual floor of at
      most 1e-5 of the peak with a source near the edge of the image, worst
      case over the memo's ALMA 12 m and 7 m array cases. Measured 2.7e-7, a
      margin of 36; it replaces requirement (a) of RADPS Memo 13
      (``GRIDDING_KERNEL_PARAMS`` of
      :mod:`~astroviper.processing_functions.imaging.utils.imaging_parameter_heuristics`).
    * Cycle controls for noisy data
      (:func:`~astroviper.processing_functions.imaging.utils.cycle_control_heuristics.noisy_cycle_control_params`):
      a per channel threshold of ``n_sigma`` times the theoretical
      sensitivity of every channel and Stokes plane with a
      ``threshold_tolerance`` of 0.02, a stop level of its own for every
      Stokes plane (``polarization_threshold_fraction`` 0), gain 0.3,
      ``psf_sidelobe_factor`` 1.5, no cap on the iterations of a model update,
      no entropy stop and ``max_cycles`` 40 as a safety limit.
      The clean mask is the primary beam above
      ``image_edge_primary_beam_limit``. The sensitivity is a noise level only
      when ``WEIGHT`` holds absolute ``1 / sigma**2`` weights; with unit or
      relative weights (a simulation without noise, data without ``statwt``)
      the threshold is in arbitrary units. The controls were measured on
      simulated noisy ALMA 12 m (C-3, C-8), VLA (D, C) and ngVLA core cubes
      with ``max_psf_sidelobe`` 0.034 to 0.20 (RADPS Memo 13; scope in
      :func:`~astroviper.processing_functions.imaging.utils.cycle_control_heuristics.noisy_cycle_control_params`);
      a plane stopped by ``max_cycles`` is not validated.
    * Products: the model, residual, PSF, primary beam and beam fit, the
      restored cube and its primary beam correction.

    Parameters
    ----------
    ps_store : str
        Path of the input processing set (Zarr store).
    image_store : str
        Path/URL of the on-disk Zarr image cube.
    pixels_per_beam : float, optional
        Pixels across the fitted minor axis of the Stokes I PSF at the highest
        frequency. Default 5 (assumed).
    image_edge_primary_beam_limit : float, optional
        Primary beam power at the radius whose 1.1 times sets the half width
        of the image, at the lowest frequency; also the primary beam limit of
        the clean mask. Default 0.2.
    weighting : str, optional
        ``"briggs"`` (default), ``"natural"`` or ``"uniform"``.
    robust : float, optional
        Briggs robust parameter; ``None`` (default) takes the CASA pipeline
        value of the telescope.
    n_sigma : float, optional
        Threshold of every channel and Stokes plane in units of its
        theoretical sensitivity, which needs absolute weights (see the cycle
        controls above). Default 3 (assumed: the controls were measured at 3).
    processing_set_data_group_name : str
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    field_name : str, optional
        The field whose phase centre is the image centre; ``None`` (default)
        takes the centre field of the processing set.
    scan_intents : list[str] or None
        The scan intents to image. ``None`` images every scan intent.
    calculate_parameters_only : bool, optional
        If ``True``, run only the PSF pass, its refits and the derivations,
        write the parameters file and return the parameters without imaging.
    parameters_file : str, optional
        Path of the JSON parameters file; ``None`` (default) is
        ``f"{image_store}.parameters.json"``. An existing file is refused
        unless ``overwrite``.
    overwrite : bool
        Whether to overwrite an existing parameters file and image. Default
        is False.
    n_mapping_parallelism : dict, optional
        Mapping parallelism of the PSF pass and of the imaging, as
        ``{"frequency": n_chunks}``; ``None`` (default) auto-determines it.
    compute_backend : str
        ``"dask"`` (default) or ``"mpi"``, for the PSF pass and the imaging.
    mpi_cluster_setup : dict, optional
        Options of the MPI backend (see
        :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.image_cube_single_field`).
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
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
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

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    Returns
    -------
    dict
        With ``calculate_parameters_only`` the parameters: the content of the
        parameters file, ``{"image_cube_single_field": {every argument of
        image_cube_single_field but parameters_file}, "derived": {the
        observables of the PSF pass per channel and Stokes plane, the refits
        (``frequency_refit``, ``minor_axis_estimate``, ``cell_size_refit``,
        ``image_size_refit`` and the Stokes I ``beam_fit_params_refit``) and
        the derived geometry}, "provenance": {"astroviper": version,
        "delphi_inputs": {the arguments of this call, with
        processing_function_threads as resolved}}}``. Otherwise the result
        of :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.image_cube_single_field`
        with the parameters added under ``"parameters"``;
        :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.make_report`
        makes its report (the run makes none).

    Raises
    ------
    FileExistsError
        For an existing parameters file without ``overwrite``.
    ValueError
        For a telescope without a primary beam model (or without a pipeline
        robust when ``robust`` is ``None``), correlations the imager cannot
        image, or refits of the PSF that give no plausible minor axis.
    """
    from astroviper.utils.data_partitioning import (
        processing_function_threads_resolved,
        resolve_processing_function_threads,
    )

    processing_function_threads = resolve_processing_function_threads(
        processing_function_threads, compute_backend
    )

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_driver_workflow,
        )
        from astroviper.processing_functions.imaging.config_check.common import (
            check_kernels,
        )
        from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
            check_delphi_parameters,
        )

        check_delphi_parameters(locals())
        check_driver_workflow(locals(), mode=CUBE_SINGLE_FIELD)
        check_kernels(kernels)

    import numpy as np
    import toolviper.utils.logger as logger
    from xradio.measurement_set import open_processing_set

    from astroviper.distributed_applications.imaging.point_spread_function_cube_single_field import (
        point_spread_function_cube_single_field,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control_heuristics import (
        noisy_cycle_control_params,
    )
    from astroviper.processing_functions.imaging.utils.imaging_parameter_heuristics import (
        beam_refit_cells,
        cell_size_from_beam,
        cell_size_guess,
        default_robust,
        field_of_view,
        image_size_for_field_of_view,
        longest_antenna_separation,
        max_cell_size_for_uv_coverage,
        primary_beam_telescope,
        refitted_minor_axis,
        stokes_for_correlations,
    )

    call_locals = dict(locals())
    delphi_inputs = {
        name: call_locals[name]
        for name in inspect.signature(image_cube_single_field_delphi).parameters
    }
    if parameters_file is None:
        parameters_file = f"{image_store}.parameters.json"
    if os.path.exists(parameters_file) and not overwrite:
        raise FileExistsError(
            f"parameters file {parameters_file} exists; pass overwrite=True"
        )

    # Metadata only: nothing is loaded.
    ps_xdt = open_processing_set(ps_store, scan_intents=scan_intents)
    metadata = _processing_set_metadata(ps_xdt, field_name)
    telescope = primary_beam_telescope(
        metadata["telescope_name"], metadata["dish_diameters"]
    )
    primary_beam_params = {"telescope": telescope}
    instrument_polarization_basis, polarization_coords = stokes_for_correlations(
        metadata["correlations"]
    )
    frequency_coords = metadata["frequency_coords"]
    imaging_weights_params = {"weighting": weighting}
    if weighting == "briggs":
        imaging_weights_params["robust"] = float(
            default_robust(telescope) if robust is None else robust
        )

    fov = field_of_view(
        float(frequency_coords.min()),
        image_edge_primary_beam_limit,
        primary_beam_params,
        input_checked=True,
    )
    max_antenna_separation = longest_antenna_separation(metadata["antenna_positions"])
    cell_guess = cell_size_guess(max_antenna_separation, float(frequency_coords.max()))
    image_size_guess = image_size_for_field_of_view(fov, cell_guess)
    image_params = {
        "image_size": [image_size_guess, image_size_guess],
        "cell_size": np.array([-cell_guess, cell_guess]),
        "phase_direction": metadata["phase_direction"],
        "frequency_coords": frequency_coords,
        "polarization_coords": polarization_coords,
        "time_coords": [0],
        "fft_padding": FFT_PADDING,
    }
    point_spread_function_arguments = {
        "image_store": None,
        "instrument_polarization_basis": instrument_polarization_basis,
        "scan_intents": scan_intents,
        "field_name": field_name,
        "processing_set_data_group_name": processing_set_data_group_name,
        "gridding_kernel_params": GRIDDING_KERNEL_PARAMS,
        "primary_beam_params": primary_beam_params,
        "psf_fitting_method": PSF_FITTING_METHOD,
        "processing_function_threads": processing_function_threads,
        "fft_backend": fft_backend,
        "compute_backend": compute_backend,
        "kernels": kernels,
    }
    # graphviper arms teardown_force_exit_seconds at the end of a compute and
    # never disarms it, so only the last compute gets it.
    mpi_cluster_setup_before_last = (
        None
        if mpi_cluster_setup is None
        else {
            k: v
            for k, v in mpi_cluster_setup.items()
            if k != "teardown_force_exit_seconds"
        }
    )
    # The applications it calls take the count resolved above.
    with processing_function_threads_resolved(processing_function_threads):
        point_spread_function_xds = point_spread_function_cube_single_field(
            ps_store,
            image_params,
            imaging_weights_params,
            n_mapping_parallelism=n_mapping_parallelism,
            mpi_cluster_setup=mpi_cluster_setup_before_last,
            **point_spread_function_arguments,
        )

    # The pass samples the minor axis with 2 to 3 pixels, too few for a
    # reliable fit: the PSF of its highest channel is fitted again at 5 and
    # 6.25 pixels across the minor axis.
    refit_frequency, minor_axis_estimate, refit_cell_sizes = beam_refit_cells(
        point_spread_function_xds
    )
    refit_image_sizes = [
        image_size_for_field_of_view(fov, refit_cell) for refit_cell in refit_cell_sizes
    ]
    refits = []
    for index, refit_cell in enumerate(refit_cell_sizes):
        last_compute = calculate_parameters_only and index == len(refit_cell_sizes) - 1
        with processing_function_threads_resolved(processing_function_threads):
            refits.append(
                point_spread_function_cube_single_field(
                    ps_store,
                    {
                        **image_params,
                        "image_size": [refit_image_sizes[index]] * 2,
                        "cell_size": np.array([-refit_cell, refit_cell]),
                        "frequency_coords": np.array([refit_frequency]),
                    },
                    imaging_weights_params,
                    n_mapping_parallelism={"frequency": 1},
                    mpi_cluster_setup=mpi_cluster_setup
                    if last_compute
                    else mpi_cluster_setup_before_last,
                    **point_spread_function_arguments,
                )
            )
    beam_fit_params_refit = [
        refit["BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"].sel(polarization="I").values[0]
        for refit in refits
    ]
    logger.info(
        f"Stokes I PSF at {refit_frequency:.6g} Hz refitted at cells "
        f"{refit_cell_sizes} rad: [major, minor, pa] "
        f"{[beam.tolist() for beam in beam_fit_params_refit]} rad, minor axis "
        f"expected from the PSF pass {minor_axis_estimate} rad."
    )
    cell = cell_size_from_beam(
        refitted_minor_axis(refits, minor_axis_estimate),
        pixels_per_beam,
        input_checked=True,
    )
    max_cell = max_cell_size_for_uv_coverage(cell_guess)
    if cell > max_cell:
        logger.warning(
            f"The cell {cell:.4g} rad of {pixels_per_beam} pixels per beam is "
            f"larger than 1 / (2 u_max) = {max_cell:.4g} rad: the "
            "longest baselines may fall off the uv grid."
        )
    image_size = image_size_for_field_of_view(fov, cell)
    image_params = {
        **image_params,
        "image_size": [image_size, image_size],
        "cell_size": np.array([-cell, cell]),
    }
    cycle_control_params = noisy_cycle_control_params(
        point_spread_function_xds,
        n_sigma=n_sigma,
        primary_beam_limit=image_edge_primary_beam_limit,
    )

    arguments = {
        name: parameter.default
        for name, parameter in inspect.signature(
            image_cube_single_field
        ).parameters.items()
        if name != "parameters_file"
    }
    arguments.update(
        ps_store=ps_store,
        image_store=image_store,
        image_params=image_params,
        imaging_weights_params=imaging_weights_params,
        cycle_control_params=cycle_control_params,
        instrument_polarization_basis=instrument_polarization_basis,
        scan_intents=scan_intents,
        field_name=field_name,
        image_data_variables_keep=IMAGE_DATA_VARIABLES_KEEP,
        processing_set_data_group_name=processing_set_data_group_name,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        n_mapping_parallelism=n_mapping_parallelism,
        overwrite=overwrite,
        restore=True,
        restoration_output="both",
        psf_fitting_method=PSF_FITTING_METHOD,
        gridding_kernel_params=GRIDDING_KERNEL_PARAMS,
        primary_beam_params=primary_beam_params,
        compute_backend=compute_backend,
        mpi_cluster_setup=mpi_cluster_setup,
        kernels=kernels,
    )
    derived = {
        "telescope_name": metadata["telescope_name"],
        "telescope": telescope,
        "frequency": frequency_coords,
        "polarization": polarization_coords,
        "field_of_view": fov,
        "longest_antenna_separation": max_antenna_separation,
        "cell_size_guess": cell_guess,
        "image_size_guess": image_size_guess,
        "frequency_refit": refit_frequency,
        "minor_axis_estimate": minor_axis_estimate,
        "cell_size_refit": refit_cell_sizes,
        "image_size_refit": refit_image_sizes,
        "beam_fit_params_refit": beam_fit_params_refit,
        "cell_size": cell,
        "image_size": image_size,
        "beam_params_label": point_spread_function_xds["beam_params_label"].values,
    }
    for name in _POINT_SPREAD_FUNCTION_VARIABLES:
        if name in point_spread_function_xds:
            derived[name.lower()] = point_spread_function_xds[name].values
    parameters = _json_compatible(
        {
            "image_cube_single_field": arguments,
            "derived": derived,
            "provenance": {
                "astroviper": importlib.metadata.version("astroviper"),
                "delphi_inputs": delphi_inputs,
            },
        }
    )
    with open(parameters_file, "w") as file:
        json.dump(parameters, file, indent=2, allow_nan=False)
    logger.info(f"Imaging parameters written to {parameters_file}")
    if calculate_parameters_only:
        return parameters

    with processing_function_threads_resolved(processing_function_threads):
        result = image_cube_single_field(parameters_file=parameters_file)
    result["parameters"] = parameters
    return result


def _processing_set_metadata(ps_xdt, field_name):
    """Telescope, dish diameters, antenna positions, correlations, frequencies
    and phase direction of a processing set (metadata only).

    The telescope name is the ``telescope_name`` of the observation info of
    the first MSv4, else the ``overall_telescope_name`` of the antennas, else
    the ``telescope_name`` of the first antenna.
    """
    import numpy as np

    first_ms = next(iter(ps_xdt.values()))
    antenna_xds = ps_xdt.xr_ps.get_combined_antenna_xds()
    telescope_name = first_ms.dataset.attrs.get("observation_info", {}).get(
        "telescope_name"
    ) or antenna_xds.attrs.get("overall_telescope_name")
    if not telescope_name and "telescope_name" in antenna_xds.coords:
        telescope_name = str(antenna_xds.telescope_name.values[0])
    dish_diameters = (
        antenna_xds["ANTENNA_DISH_DIAMETER"].values
        if "ANTENNA_DISH_DIAMETER" in antenna_xds
        else None
    )
    # The Stokes planes are made from the correlations every MSv4 holds.
    correlations = None
    for ms_xdt in ps_xdt.values():
        labels = {str(label) for label in ms_xdt.dataset.polarization.values}
        correlations = labels if correlations is None else correlations & labels
    combined = ps_xdt.xr_ps.get_combined_field_and_source_xds()
    if combined.sizes.get("field_name", 1) > 1:
        raise ValueError(
            "The imager makes one field; the selected scan intents leave the "
            f"fields {list(combined.field_name.values)}."
        )
    if field_name is None:
        field_name = combined.attrs["center_field_name"]
    return {
        "telescope_name": telescope_name,
        "dish_diameters": dish_diameters,
        "antenna_positions": antenna_xds["ANTENNA_POSITION"].values,
        "correlations": sorted(correlations),
        "frequency_coords": np.asarray(ps_xdt.xr_ps.get_freq_axis().values, float),
        "phase_direction": np.asarray(
            combined.FIELD_PHASE_CENTER_DIRECTION.sel(field_name=field_name).values,
            float,
        ),
    }


def _json_compatible(value):
    """``value`` with NumPy arrays and scalars as Python lists and numbers,
    tuples as lists and dict keys as strings."""
    if isinstance(value, dict):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_compatible(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_compatible(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
