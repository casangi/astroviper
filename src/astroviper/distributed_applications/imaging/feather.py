#!/usr/bin/env python
"""Feather workflow driver (graph layer).

Builds and runs the GraphVIPER map graph that combines a single-dish and an
interferometer image with the feather algorithm.  It follows the same approach
as :func:`astroviper.distributed_applications.imaging.image_cube_single_field`:

1. create the empty output image on disk (coordinates + the interferometer beam),
2. pre-allocate the ``SKY`` data variable on disk with
   :func:`astroviper.utils.io.image_store.create_empty_data_variables_on_disk`,
3. map the per-frequency-chunk node task
   :func:`astroviper.node_tasks.imaging.feather`, which writes its own ``SKY``
   slice in parallel via
   :func:`astroviper.utils.io.image_store.write_result_chunk_to_disk_using_zarr`.

"""

import copy
import os
import time

import numpy as np
import toolviper.utils.logger as logger
import xarray as xr
from numcodecs import Blosc

import astroviper.node_tasks as node_tasks
from astroviper.processing_functions.imaging.feather import rename_beam_to_convention
from astroviper.utils.param_docs import shares_param_docs

_sky = "SKY"
_beam = "BEAM_FIT_PARAMS_SKY"


def _open_input_image(path, selection):
    """Open an input image (zarr or XRADIO image) lazily and normalize naming."""
    from xradio.image import open_image

    if "zarr" in path:
        xds = xr.open_zarr(path).isel(selection)
    else:
        xds = open_image({"sky": path}, selection=selection)
    return rename_beam_to_convention(xds)


@shares_param_docs
def feather(
    outim: dict | None,
    highres: str,
    lowres: str,
    sdfactor: float = 1.0,
    selection: dict | None = None,
    thread_info=None,
    processing_function_threads: int = 1,
    fft_backend: str = "scipy",
    compressor=None,
    io_engine: str = "chunk",
    output_image_format: str = "zarr",
    *,
    kernels: str | dict | None = None,
    input_checked=False,
):
    """Create an image from a single dish and interferometer image (feather).

    Parameters
    ----------
    outim : dict
        Output image information.  Must contain ``"name"`` (the directory the
        Zarr image is written to; XRADIO versions that give image Zarr stores
        the ``.img.zarr`` extension give it to a name without it, e.g.
        ``feather.zarr`` gives ``feather.img.zarr``; a name that ends in
        ``.img.zarr`` is kept by every version).  Optional ``"overwrite"``
        (bool, default ``False``): ``True`` replaces an existing store the
        image is written to; with ``False``, ``RuntimeError`` is raised if
        that store or ``"name"`` exists.  Only the Zarr format is written;
        convert afterwards if another format is needed.  The store is created
        up front and written to chunk-by-chunk in parallel.
    highres : str
        Path to the interferometer (high-resolution) image (a ``.zarr`` store or
        an XRADIO image directory).
    lowres : str
        Path to the single-dish (low-resolution) image.
    sdfactor : float, default 1.0
        Single-dish scaling factor applied in the feather combination.
    selection : dict, optional
        ``xarray`` ``isel`` selection applied to both input images (e.g. a
        frequency channel range or an ``l``/``m`` sub-window). Chunking is determined
        from the selected images.
    thread_info : dict, optional
        Thread information as returned by
        :func:`~astroviper.utils.data_partitioning.get_thread_info`; queried
        automatically when ``None``.
    processing_function_threads : int, default 1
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
        FFT backend used by the feather combination (``"numpy"``, ``"scipy"`` or ``"pyfftw"``).
    compressor : numcodecs compressor
        Compressor applied to each on-disk ``SKY`` chunk.
    io_engine : {"chunk", "xradio"}, optional
        I/O engine of the node tasks. ``"chunk"`` reads and writes Zarr chunk
        blobs (and FITS data blocks) directly by byte offset
        (:mod:`astroviper.utils.io.chunk_io`); ``"xradio"`` reads with XRADIO's
        loaders and xarray and writes with zarr-python. A Measurement Set v2
        and CASA or FITS images are read through XRADIO by both. Default
        ``"chunk"``.
    output_image_format : {"zarr", "fits"}, optional
        Format of the output image: a Zarr store, or a directory with
        ``SKY.fits`` (``io_engine="chunk"`` only). Default ``"zarr"``.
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

    Notes
    -----
    Supplied configuration is checked before opening images. Shape and dtype
    checks use the opened image metadata and always run before output creation.
    """
    from astroviper.utils.data_partitioning import resolve_processing_function_threads

    processing_function_threads = resolve_processing_function_threads(
        processing_function_threads, "dask"
    )

    from astroviper.node_tasks.load_data import check_io_engine

    check_io_engine(io_engine)
    from astroviper.processing_functions.imaging.config_check.param_check_feather import (
        check_feather_output,
    )

    check_feather_output(output_image_format, io_engine)
    import dask
    import zarr
    from graphviper.graph_tools import generate_dask_workflow
    from graphviper.graph_tools.coordinate_utils import (
        interpolate_data_coords_onto_parallel_coords,
        make_parallel_coord,
    )
    from graphviper.graph_tools.map import map

    from astroviper.utils.data_partitioning import (
        bytes_in_dtype,
        calculate_data_chunking,
        get_thread_info,
    )
    from astroviper.utils.io.image_store import (
        create_empty_data_variables_on_disk,
        write_zarr_image_store,
    )

    if selection is None:
        selection = {}
    axes = ("l", "m")
    if compressor is None:
        compressor = Blosc(cname="lz4", clevel=5)

    # --- Supplied configuration and filesystem policy ---
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check.common import (
            check_kernels,
        )
        from astroviper.processing_functions.imaging.config_check.param_check_feather import (
            check_feather_combination,
            check_feather_config,
        )

        check_feather_config(outim, highres, lowres)
        check_feather_combination(sdfactor, axes, fft_backend)
        check_kernels(kernels)
    overwrite = outim.get("overwrite", False)
    if not overwrite and os.path.exists(outim["name"]):
        raise RuntimeError(
            f"Already existing file {outim['name']} will not be overwritten. To "
            "overwrite it, set outim['overwrite'] = True"
        )

    # --- Read input image metadata -------------------------------------------
    sd_xds = _open_input_image(lowres, selection)
    int_xds = _open_input_image(highres, selection)
    from astroviper.processing_functions.imaging.config_check.param_check_feather import (
        check_feather_inputs,
    )

    check_feather_inputs(int_xds, sd_xds)

    # Output adopts the interferometer dtype-or-lower precision, matching the
    # feather science function (feather_core).
    if sd_xds[_sky].dtype.itemsize <= int_xds[_sky].dtype.itemsize:
        out_dtype = sd_xds[_sky].dtype
    else:
        out_dtype = int_xds[_sky].dtype
    double_precision = out_dtype == np.float64

    # --- Determine frequency chunking ----------------------------------------
    # Memory for a single-frequency chunk: two input images + one output image.
    singleton_chunk_sizes = dict(sd_xds[_sky].sizes)
    del singleton_chunk_sizes["frequency"]
    fudge_factor = 1.1
    n_images_in_memory = 3.0
    memory_singleton_chunk = (
        n_images_in_memory
        * np.prod(np.array(list(singleton_chunk_sizes.values())))
        * fudge_factor
        * bytes_in_dtype[str(sd_xds[_sky].dtype)]
        / (1024**3)
    )
    if thread_info is None:
        thread_info = get_thread_info()
    logger.debug("Thread info " + str(thread_info))
    n_chunks_dict = calculate_data_chunking(
        memory_singleton_chunk,
        {"frequency": int_xds[_sky].sizes["frequency"]},
        thread_info,
        constant_memory=0,
        tasks_per_thread=4,
    )

    parallel_coords = {
        "frequency": make_parallel_coord(
            coord=int_xds.frequency, n_chunks=n_chunks_dict["frequency"]
        )
    }
    logger.info(
        "Number of frequency chunks: "
        + str(len(parallel_coords["frequency"]["data_chunks"]))
    )

    # --- Create the empty image on disk --------------------------------------
    # Coordinates and attributes are copied from the interferometer image. The
    # beam is written whole (not chunked): its parallel dim is frequency but the
    # feathered image simply adopts the interferometer beam unchanged.
    featherd_img_xds = xr.Dataset(coords=int_xds.coords)
    featherd_img_xds.attrs = copy.deepcopy(int_xds.attrs)
    featherd_img_xds[_beam] = int_xds[_beam].copy()
    # Drop encoding inherited from the source Zarr store: it carries a numcodecs
    # compressor that Zarr v3's to_zarr rejects. Cleared so xarray picks a
    # Zarr-v3-compatible default codec.
    for name in featherd_img_xds.variables:
        featherd_img_xds[name].encoding = {}
    # The store written can differ from outim["name"] (the ".img.zarr" extension
    # of newer XRADIO versions); everything below uses the store written. The
    # check above tests outim["name"]; XRADIO raises FileExistsError, before
    # writing anything, if the store written exists.
    if output_image_format == "fits":
        from astroviper.utils.io.chunk_io import create_empty_fits_images
        from astroviper.utils.io.image_store import (
            beam_params_dims,
            imaging_data_variables_and_dims_double_precision,
            imaging_data_variables_and_dims_single_precision,
        )

        definitions = (
            imaging_data_variables_and_dims_double_precision
            if double_precision
            else imaging_data_variables_and_dims_single_precision
        )
        image_store = outim["name"]
        create_empty_fits_images(
            image_store,
            featherd_img_xds,
            ["sky", "beam_fit_params_sky"],
            double_precision=double_precision,
            overwrite=overwrite,
            data_variable_definitions={
                "sky": definitions["sky"],
                "beam_fit_params_sky": {"dims": beam_params_dims},
            },
        )
    else:
        try:
            image_store = write_zarr_image_store(
                featherd_img_xds, outim["name"], overwrite=overwrite
            )
        except FileExistsError as exc:
            raise RuntimeError(
                "Already existing image store will not be overwritten. To "
                f"overwrite it, set outim['overwrite'] = True ({exc})"
            ) from exc

        # Pre-allocate the SKY data variable (NaN-filled) so each map task can lazily
        # write its own frequency slice in parallel (Zarr v3 compatible).
        create_empty_data_variables_on_disk(
            image_store,
            ["sky"],
            shape_dict=int_xds.sizes,
            parallel_coords=parallel_coords,
            compressor=compressor,
            double_precision=double_precision,
            data_variable_definitions="imaging",
        )

    # --- Build and run the map graph -----------------------------------------
    input_data = {"sd": sd_xds, "int": int_xds}
    node_task_data_mapping = interpolate_data_coords_onto_parallel_coords(
        parallel_coords, input_data
    )

    input_params = {
        "input_data_store": {"sd": lowres, "int": highres},
        "image_store": image_store,
        "image_data_variables_keep": (
            ["sky", "beam_fit_params_sky"] if output_image_format == "fits" else ["sky"]
        ),
        "output_image_format": output_image_format,
        "axes": axes,
        "sdfactor": sdfactor,
        "selection": selection,
        "fft_backend": fft_backend,
        "processing_function_threads": processing_function_threads,
        "to_disk": True,
        "compressor": compressor,
        "io_engine": io_engine,
        "input_checked": True,
        "kernels": kernels,
    }

    t0 = time.time()
    viper_graph = map(
        input_data=input_data,
        node_task_data_mapping=node_task_data_mapping,
        node_task=node_tasks.imaging.feather,
        input_params=input_params,
        in_memory_compute=False,
    )
    dask_graph = generate_dask_workflow(viper_graph)
    logger.debug("Time to create feather graph " + str(time.time() - t0) + "s")

    t0 = time.time()
    dask.compute(dask_graph)
    logger.info("Time to compute() feather " + str(time.time() - t0) + "s")

    if output_image_format == "zarr":
        zarr.consolidate_metadata(image_store)
