full_dims_lm = ["time", "frequency", "polarization", "l", "m"]
full_dims_uv = ["time", "frequency", "polarization", "u", "v"]
norm_dims = ["time", "frequency", "polarization"]
beam_params_dims = ["time", "frequency", "polarization", "beam_params_label"]
continuum_spectral_product_dims = ["time", "polarization", "l", "m"]

# Measurement Set v4 main-dataset variables written chunk-wise by the simulator
# (see ``astroviper.utils.measurement_set_tools`` and the ``simulation`` subdomain).
visibility_dims = ["time", "baseline_id", "frequency", "polarization"]
uvw_dims = ["time", "baseline_id", "uvw_label"]

visibility_data_variables_and_dims_double_precision = {
    "visibility": {
        "dims": visibility_dims,
        "dtype": "<c16",
        "name": "VISIBILITY",
        "attrs": {"type": "quantity", "units": "Jy"},
    },
    "uvw": {
        "dims": uvw_dims,
        "dtype": "<f8",
        "name": "UVW",
        "attrs": {"type": "uvw", "units": "m", "frame": "icrs"},
    },
    "weight": {
        "dims": visibility_dims,
        "dtype": "<f8",
        "name": "WEIGHT",
        "attrs": {"type": "quantity", "units": "1/Jy^2"},
    },
    "flag": {"dims": visibility_dims, "dtype": "|b1", "name": "FLAG"},
}

visibility_data_variables_and_dims_single_precision = {
    **visibility_data_variables_and_dims_double_precision,
    "visibility": {
        **visibility_data_variables_and_dims_double_precision["visibility"],
        "dtype": "<c8",
    },
    "weight": {
        **visibility_data_variables_and_dims_double_precision["weight"],
        "dtype": "<f4",
    },
}

imaging_data_variables_and_dims_double_precision = {
    "aperture": {"dims": full_dims_uv, "dtype": "<c16", "name": "APERTURE"},
    "aperture_normalization": {
        "dims": norm_dims,
        "dtype": "<c16",
        "name": "APERTURE_NORMALIZATION",
    },
    "primary_beam": {"dims": full_dims_lm, "dtype": "<f8", "name": "PRIMARY_BEAM"},
    "uv_sampling": {"dims": full_dims_uv, "dtype": "<c16", "name": "UV_SAMPLING"},
    "uv_sampling_normalization": {
        "dims": norm_dims,
        "dtype": "<c16",
        "name": "UV_SAMPLING_NORMALIZATION",
    },
    "point_spread_function": {
        "dims": full_dims_lm,
        "dtype": "<f8",
        "name": "POINT_SPREAD_FUNCTION",
    },
    "visibility": {"dims": full_dims_uv, "dtype": "<c16", "name": "VISIBILITY"},
    "visibility_normalization": {
        "dims": norm_dims,
        "dtype": "<c16",
        "name": "VISIBILITY_NORMALIZATION",
    },
    "sky_deconvolved": {
        "dims": full_dims_lm,
        "dtype": "<f8",
        "name": "SKY_DECONVOLVED",
    },
    "sky_dirty": {"dims": full_dims_lm, "dtype": "<f8", "name": "SKY_DIRTY"},
    "sky_model": {"dims": full_dims_lm, "dtype": "<f8", "name": "SKY_MODEL"},
    "sky_residual": {"dims": full_dims_lm, "dtype": "<f8", "name": "SKY_RESIDUAL"},
    "sky_restored": {"dims": full_dims_lm, "dtype": "<f8", "name": "SKY_RESTORED"},
    "sky_primary_beam_corrected_restored": {
        "dims": full_dims_lm,
        "dtype": "<f8",
        "name": "SKY_PRIMARY_BEAM_CORRECTED_RESTORED",
    },
    "alpha": {
        "dims": continuum_spectral_product_dims,
        "dtype": "<f8",
        "name": "ALPHA",
    },
    "alpha_error": {
        "dims": continuum_spectral_product_dims,
        "dtype": "<f8",
        "name": "ALPHA_ERROR",
    },
    "beta": {
        "dims": continuum_spectral_product_dims,
        "dtype": "<f8",
        "name": "BETA",
    },
    "sky": {"dims": full_dims_lm, "dtype": "<f8", "name": "SKY"},
    "mask": {
        "dims": full_dims_lm,
        "dtype": "|i1",
        "name": "MASK",
        "attrs": {"dtype": "bool"},
    },
    "beam_fit_params_point_spread_function": {
        "dims": beam_params_dims,
        "dtype": "<f8",
        "name": "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
    },
    "beam_fit_params_sky_dirty": {
        "dims": beam_params_dims,
        "dtype": "<f8",
        "name": "BEAM_FIT_PARAMS_SKY_DIRTY",
    },
    "beam_fit_params_sky_deconvolved": {
        "dims": beam_params_dims,
        "dtype": "<f8",
        "name": "BEAM_FIT_PARAMS_SKY_DECONVOLVED",
    },
    "beam_fit_params_sky_restored": {
        "dims": beam_params_dims,
        "dtype": "<f8",
        "name": "BEAM_FIT_PARAMS_SKY_RESTORED",
        "attrs": {"type": "beam_fit_params_sky", "units": "rad"},
    },
    "beam_fit_params_sky_residual": {
        "dims": beam_params_dims,
        "dtype": "<f8",
        "name": "BEAM_FIT_PARAMS_SKY_RESIDUAL",
        "attrs": {"type": "beam_fit_params_sky", "units": "rad"},
    },
}

imaging_data_variables_and_dims_single_precision = {
    "aperture": {"dims": full_dims_uv, "dtype": "<c8", "name": "APERTURE"},
    "aperture_normalization": {
        "dims": norm_dims,
        "dtype": "<c16",
        "name": "APERTURE_NORMALIZATION",
    },
    "primary_beam": {"dims": full_dims_lm, "dtype": "<f4", "name": "PRIMARY_BEAM"},
    "uv_sampling": {"dims": full_dims_uv, "dtype": "<c8", "name": "UV_SAMPLING"},
    "uv_sampling_normalization": {
        "dims": norm_dims,
        "dtype": "<c16",
        "name": "UV_SAMPLING_NORMALIZATION",
    },
    "point_spread_function": {
        "dims": full_dims_lm,
        "dtype": "<f4",
        "name": "POINT_SPREAD_FUNCTION",
    },
    "visibility": {"dims": full_dims_uv, "dtype": "<c8", "name": "VISIBILITY"},
    "visibility_normalization": {
        "dims": norm_dims,
        "dtype": "<c16",
        "name": "VISIBILITY_NORMALIZATION",
    },
    "sky_deconvolved": {
        "dims": full_dims_lm,
        "dtype": "<f4",
        "name": "SKY_DECONVOLVED",
    },
    "sky_dirty": {"dims": full_dims_lm, "dtype": "<f4", "name": "SKY_DIRTY"},
    "sky_model": {"dims": full_dims_lm, "dtype": "<f4", "name": "SKY_MODEL"},
    "sky_residual": {"dims": full_dims_lm, "dtype": "<f4", "name": "SKY_RESIDUAL"},
    "sky_restored": {"dims": full_dims_lm, "dtype": "<f4", "name": "SKY_RESTORED"},
    "sky_primary_beam_corrected_restored": {
        "dims": full_dims_lm,
        "dtype": "<f4",
        "name": "SKY_PRIMARY_BEAM_CORRECTED_RESTORED",
    },
    "alpha": {
        "dims": continuum_spectral_product_dims,
        "dtype": "<f4",
        "name": "ALPHA",
    },
    "alpha_error": {
        "dims": continuum_spectral_product_dims,
        "dtype": "<f4",
        "name": "ALPHA_ERROR",
    },
    "beta": {
        "dims": continuum_spectral_product_dims,
        "dtype": "<f4",
        "name": "BETA",
    },
    "sky": {"dims": full_dims_lm, "dtype": "<f4", "name": "SKY"},
    "mask": {
        "dims": full_dims_lm,
        "dtype": "|i1",
        "name": "MASK",
        "attrs": {"dtype": "bool"},
    },
    # Beam fits stay float64: float32 copies can change their common_beam.
    "beam_fit_params_point_spread_function": {
        "dims": beam_params_dims,
        "dtype": "<f8",
        "name": "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
    },
    "beam_fit_params_sky_dirty": {
        "dims": beam_params_dims,
        "dtype": "<f8",
        "name": "BEAM_FIT_PARAMS_SKY_DIRTY",
    },
    "beam_fit_params_sky_deconvolved": {
        "dims": beam_params_dims,
        "dtype": "<f8",
        "name": "BEAM_FIT_PARAMS_SKY_DECONVOLVED",
    },
    "beam_fit_params_sky_restored": {
        "dims": beam_params_dims,
        "dtype": "<f8",
        "name": "BEAM_FIT_PARAMS_SKY_RESTORED",
        "attrs": {"type": "beam_fit_params_sky", "units": "rad"},
    },
    "beam_fit_params_sky_residual": {
        "dims": beam_params_dims,
        "dtype": "<f8",
        "name": "BEAM_FIT_PARAMS_SKY_RESIDUAL",
        "attrs": {"type": "beam_fit_params_sky", "units": "rad"},
    },
}


# Data-group membership of the image variables: variable key (as used in
# ``image_data_variables_keep``) -> (data group name, role). Mirrors the
# groups the processing functions register on the in-memory per-chunk image
# dataset (``residual`` / ``model`` / ``restored``) so the driver can stamp
# the same layout onto the on-disk store. Variables not listed here do not
# belong to a data group.
imaging_data_variable_data_group_roles = {
    "sky_residual": ("residual", "sky"),
    "point_spread_function": ("residual", "point_spread_function"),
    "primary_beam": ("residual", "primary_beam"),
    "mask": ("residual", "mask"),
    "uv_sampling": ("residual", "uv_sampling"),
    "uv_sampling_normalization": ("residual", "uv_sampling_normalization"),
    "visibility": ("residual", "visibility"),
    "visibility_normalization": ("residual", "visibility_normalization"),
    "beam_fit_params_point_spread_function": (
        "residual",
        "beam_fit_params_point_spread_function",
    ),
    "sky_model": ("model", "sky"),
    "sky_restored": ("restored", "sky"),
    "sky_primary_beam_corrected_restored": (
        "primary_beam_corrected_restored",
        "sky",
    ),
    "beam_fit_params_sky_restored": ("restored", "beam_fit_params_sky"),
    "beam_fit_params_sky_residual": ("residual", "beam_fit_params_sky"),
    "alpha": ("alpha", "sky"),
    "alpha_error": ("alpha_error", "sky"),
    "beta": ("beta", "sky"),
}


def image_data_groups_for_kept_variables(image_data_variables_keep):
    """Build the image data groups for the variables kept on disk.

    Parameters
    ----------
    image_data_variables_keep : list of str
        Keys into ``imaging_data_variables_and_dims_*`` selecting which image
        variables are written to the output Zarr store.

    Returns
    -------
    dict
        ``{data_group_name: {role: DATA_VARIABLE_NAME}}`` restricted to the
        kept variables. The group layout mirrors what the processing
        functions register on the in-memory per-chunk image dataset
        (``residual`` / ``model`` / ``restored``); kept variables with no
        data-group membership are skipped. A sole restored image belongs to
        ``restored``. With both restored products, the corrected image belongs
        to ``primary_beam_corrected_restored`` instead.
    """
    registry = imaging_data_variables_and_dims_double_precision
    data_groups = {}
    for key in image_data_variables_keep:
        membership = imaging_data_variable_data_group_roles.get(key)
        if membership is None:
            continue
        group_name, role = membership
        if (
            key == "sky_primary_beam_corrected_restored"
            and "sky_restored" not in image_data_variables_keep
        ):
            group_name = "restored"
        data_groups.setdefault(group_name, {})[role] = registry[key]["name"]
    shared = {
        role: value
        for role, value in data_groups.get("residual", {}).items()
        if role != "sky"
    }
    for name in ("model", "restored", "primary_beam_corrected_restored"):
        if name in data_groups:
            data_groups[name] = {**shared, **data_groups[name]}
    if (
        "primary_beam_corrected_restored" in data_groups
        and "beam_fit_params_sky_restored" in image_data_variables_keep
    ):
        data_groups["primary_beam_corrected_restored"]["beam_fit_params_sky"] = (
            "BEAM_FIT_PARAMS_SKY_RESTORED"
        )
    return data_groups


def write_result_chunk_to_disk_using_zarr(
    image_store, image_data_variables_keep, task_coords, img_xds
):
    import zarr

    for dv in image_data_variables_keep:
        dv = dv.upper()
        # size_dict = img_xds.sizes
        idx = []
        for dim in img_xds[dv].dims:
            if dim in task_coords:
                idx.append(task_coords[dim]["slice"])
            else:
                idx.append(slice(None))
        idx = tuple(idx)

        group = zarr.open_group(image_store, mode="r+")
        sky = group[dv]
        sky[idx] = img_xds[dv].values


def write_result_chunk(
    io_engine,
    image_store,
    image_data_variables_keep,
    task_coords,
    img_xds,
    output_image_format="zarr",
    image_sharding=None,
    processing_function_threads=1,
):
    """Write a node task's result chunk into the pre-created image store.

    Parameters
    ----------
    io_engine : {"chunk", "xradio"}
        ``"chunk"`` writes the chunk blobs directly
        (:func:`~astroviper.utils.chunk_io.write_zarr`,
        :func:`~astroviper.utils.chunk_io.write_zarr_sharded` when
        ``image_sharding`` is set, :func:`~astroviper.utils.chunk_io.write_fits`
        for FITS); ``"xradio"`` writes with
        :func:`write_result_chunk_to_disk_using_zarr`.
    image_store : str
        Path of the image store (the directory of the FITS files for FITS).
    image_data_variables_keep : list of str
        Variables to write.
    task_coords : dict
        ``{dimension: {"slice": slice, ...}}`` of the chunk in the image.
    img_xds : xarray.Dataset
        The chunk.
    output_image_format : {"zarr", "fits"}, optional
        Format of the image store; FITS needs ``io_engine="chunk"``.
    image_sharding : dict, optional
        Shard sizes of a sharded Zarr store (``io_engine="chunk"`` only).
    processing_function_threads : int, optional
        Threads of the chunk writers.
    """
    if io_engine not in ("chunk", "xradio"):
        raise ValueError(f"io_engine must be 'chunk' or 'xradio', not {io_engine!r}.")
    if io_engine == "xradio":
        if output_image_format == "fits" or image_sharding:
            raise ValueError("FITS and sharded output need io_engine='chunk'.")
        write_result_chunk_to_disk_using_zarr(
            image_store, image_data_variables_keep, task_coords, img_xds
        )
        return

    from astroviper.utils import chunk_io

    if output_image_format == "fits":
        writer = chunk_io.write_fits
    elif image_sharding:
        writer = chunk_io.write_zarr_sharded
    else:
        writer = chunk_io.write_zarr
    writer(
        image_store,
        image_data_variables_keep,
        task_coords,
        img_xds,
        processing_function_threads=processing_function_threads,
    )


def _to_zarr_v3_codec(compressor):
    """Translate a numcodecs compressor to a Zarr v3 ``BytesBytesCodec``.

    Zarr v3's ``create_array`` rejects numcodecs compressor instances and
    requires codecs from ``zarr.codecs``. Pass-through if ``compressor`` is
    already a v3 codec.
    """
    from zarr.abc.codec import BytesBytesCodec

    if isinstance(compressor, BytesBytesCodec):
        return compressor

    cfg = compressor.get_config()
    codec_id = cfg.get("id")

    if codec_id == "blosc":
        from zarr.codecs import BloscCodec

        shuffle_map = {0: "noshuffle", 1: "shuffle", 2: "bitshuffle", -1: None}
        return BloscCodec(
            cname=cfg["cname"],
            clevel=cfg["clevel"],
            shuffle=shuffle_map.get(cfg.get("shuffle", -1)),
            blocksize=cfg.get("blocksize", 0),
        )
    if codec_id == "zstd":
        from zarr.codecs import ZstdCodec

        return ZstdCodec(level=cfg.get("level", 0), checksum=cfg.get("checksum", False))
    if codec_id == "gzip":
        from zarr.codecs import GzipCodec

        return GzipCodec(level=cfg.get("level", 5))

    raise TypeError(
        f"Cannot translate numcodecs compressor {compressor!r} to a Zarr v3 codec."
    )


def _task_extent(dim, shape_dict, parallel_coords):
    """Extent of one node task along ``dim``: the first task's chunk on a
    parallelized dimension, the whole axis otherwise."""
    if parallel_coords and dim in parallel_coords:
        return len(parallel_coords[dim]["data_chunks"][0])
    return int(shape_dict[dim])


def _task_chunk_lengths(dim, parallel_coords):
    """Per-task chunk lengths along the parallelized dimension ``dim``."""
    data_chunks = parallel_coords[dim]["data_chunks"]
    chunks = data_chunks.values() if isinstance(data_chunks, dict) else data_chunks
    return [len(chunk) for chunk in chunks]


def validate_image_chunking_and_sharding(
    image_chunking,
    image_sharding,
    shape_dict,
    parallel_coords,
    extra_dims=("u", "v"),
    *,
    parallelism_pending=False,
):
    """Validate the on-disk image chunking and sharding against the image and
    the mapping parallelism.

    Rules, per dimension:

    * every key of ``image_chunking`` / ``image_sharding`` is an image dimension
      (a key of ``shape_dict``, or one of ``extra_dims`` -- the uv-domain
      ``u``/``v`` -- which are accepted but not checked further) and every value
      a positive int;
    * ``image_chunking[dim]`` is at most the node task's extent on ``dim`` (the
      per-task chunk of a parallelized dimension, the whole axis otherwise) and,
      on a parallelized dimension, divides every node task's chunk except the
      last (the array-edge partial chunk): node tasks write whole on-disk
      chunks, so a chunk straddling two tasks would be written -- and
      clobbered -- by both;
    * ``image_sharding[dim]`` is a multiple of the on-disk chunk on ``dim`` (Zarr
      requires a shard to hold whole chunks); the chunk defaults to the task
      extent when ``dim`` is not in ``image_chunking``. Shards may span several
      node tasks (the fixed-slot sharded writer is concurrency-safe), and a
      shard larger than the axis is clipped to it on creation, so neither is an
      error.

    Parameters
    ----------
    image_chunking : dict or None
        ``{dimension_name: chunk_size}`` requested by the caller.
    image_sharding : dict or None
        ``{dimension_name: shard_size}`` requested by the caller.
    shape_dict : dict
        ``{dimension_name: size}`` of the image being written.
    parallel_coords : dict or None
        Parallel coordinates of the mapping (for cube imaging keyed by
        ``frequency``), providing the per-task chunk lengths.
    extra_dims : tuple of str, optional
        Dimension names accepted as keys although absent from ``shape_dict``.
    parallelism_pending : bool, optional
        Before mapping, defer the implicit frequency chunk's shard divisibility
        check until task extents are known. Explicit chunks and known image
        extents are still checked. Default False.

    Raises
    ------
    ValueError
        On an unknown dimension key, a non-positive / non-integer size, a chunk
        larger than the task extent or not dividing the task chunks, or a shard
        that is not a multiple of its chunk.
    """
    from collections.abc import Mapping

    for label, value in (
        ("image_chunking", image_chunking),
        ("image_sharding", image_sharding),
    ):
        if value is not None and not isinstance(value, Mapping):
            raise TypeError(f"{label} must be a mapping.")
    chunking = dict(image_chunking or {})
    sharding = dict(image_sharding or {})
    if sharding:
        import zarr

        if int(zarr.__version__.split(".")[0]) < 3:
            raise ValueError("image_sharding requires Zarr v3.")
    valid_dims = set(shape_dict) | set(extra_dims)
    for label, mapping in (("image_chunking", chunking), ("image_sharding", sharding)):
        for dim, size in mapping.items():
            if dim not in valid_dims:
                raise ValueError(
                    f"{label} key {dim!r} is not an image dimension; expected one "
                    f"of {sorted(valid_dims)}."
                )
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError(
                    f"{label}[{dim!r}] must be a positive int, got {size!r}."
                )
    for dim, size in chunking.items():
        if dim not in shape_dict:
            continue
        extent = _task_extent(dim, shape_dict, parallel_coords)
        if size > extent:
            raise ValueError(
                f"image_chunking[{dim!r}]={size} exceeds the {dim} extent of one "
                f"node task ({extent}); an on-disk chunk cannot be larger than "
                "what one node task writes."
            )
        if parallel_coords and dim in parallel_coords:
            for task_length in _task_chunk_lengths(dim, parallel_coords)[:-1]:
                if task_length % size:
                    raise ValueError(
                        f"image_chunking[{dim!r}]={size} must divide every node "
                        f"task's {dim} chunk (found a task chunk of length "
                        f"{task_length}); otherwise an on-disk chunk would "
                        "straddle two node tasks and be written by both."
                    )
    for dim, size in sharding.items():
        if dim not in shape_dict:
            continue
        if parallelism_pending and dim == "frequency" and dim not in chunking:
            continue
        chunk = chunking.get(dim, _task_extent(dim, shape_dict, parallel_coords))
        if size < int(shape_dict[dim]) and size % chunk:
            raise ValueError(
                f"image_sharding[{dim!r}]={size} must be a multiple of the on-disk "
                f"chunk on {dim} ({chunk}); set image_chunking[{dim!r}] to a "
                "divisor of the shard size."
            )


def image_chunk_and_shard_shapes(
    dims, shape_dict, parallel_coords, image_chunking=None, image_sharding=None
):
    """On-disk (inner) chunk shape and shard shape of a variable with ``dims``.

    The chunk on a dimension is ``image_chunking[dim]`` when given, else the
    node task's extent (its per-task chunk on a parallelized dimension, the
    whole axis otherwise). The shard is ``image_sharding[dim]`` when given,
    clipped to the axis and rounded up to a multiple of the chunk, else the
    task extent rounded up to a multiple of the chunk (one shard per task
    chunk on a parallelized dimension, the whole axis otherwise). Assumes
    :func:`validate_image_chunking_and_sharding` passed.

    Returns
    -------
    chunks, shards : list of int
        Per-axis chunk and shard sizes, in ``dims`` order. ``shards`` is only
        meaningful for a sharded array.
    """
    chunking = image_chunking or {}
    sharding = image_sharding or {}
    chunks, shards = [], []
    for dim in dims:
        extent = _task_extent(dim, shape_dict, parallel_coords)
        chunk = int(chunking.get(dim, extent))
        want = min(int(sharding.get(dim, extent)), int(shape_dict[dim]))
        chunks.append(chunk)
        shards.append(max(chunk, -(-want // chunk) * chunk))
    return chunks, shards


def check_image_output_destination(
    image_store, *, overwrite=False, output_image_format="zarr"
):
    """Reject an existing destination before opening imaging input data.

    Parameters
    ----------
    image_store : str or path-like
        Requested output name. Zarr follows the installed XRADIO writer's
        naming policy. Cube FITS output uses this directory unchanged and
        creates its per-variable FITS files inside it.
    overwrite : bool, optional
        Permit replacement. This check never creates, deletes, or changes files.
    output_image_format : {"zarr", "fits"}, optional
        Output representation, default "zarr".

    Raises
    ------
    FileExistsError
        If the actual output destination exists and overwrite is False.

    Notes
    -----
    The writer must still check at write time: a destination can appear after
    this early check. Older XRADIO writers without a Zarr naming resolver keep
    the requested name; newer writers supply the resolver used here.
    """
    import os

    if overwrite:
        return
    destination = os.fsdecode(os.fspath(image_store))
    if output_image_format == "zarr":
        from xradio.image import image as image_module

        resolve_name = getattr(image_module, "zarr_store_name", None)
        if resolve_name is not None:
            destination = os.path.expanduser(destination)
            if len(destination) > 1:
                destination = destination.rstrip(os.sep)
            destination = resolve_name(destination)
    if os.path.lexists(destination):
        raise FileExistsError(
            f"{destination} already exists. Set overwrite=True to replace it."
        )


def write_zarr_image_store(img_xds, image_store, overwrite=False):
    """Write an image dataset to a Zarr store and return the path of the store.

    The store is written with :func:`xradio.image.write_image`. XRADIO
    versions that give image Zarr stores the ``.img.zarr`` extension keep a
    name that ends in ``.img.zarr``, replace a bare ``.zarr`` extension
    (``out.zarr`` gives ``out.img.zarr``), append ``.img.zarr`` to any other
    name and return the paths written; earlier versions write ``image_store``
    as given and return ``None``. Code that opens the store, adds data
    variables to it or passes it on must use the returned path; a name that
    ends in ``.img.zarr`` is kept by every XRADIO version.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset to write (coordinates, attributes and any data
        variables).
    image_store : str
        Requested path of the Zarr store.
    overwrite : bool, default False
        If ``True``, replace an existing store.

    Returns
    -------
    str
        Path of the Zarr store written.

    Raises
    ------
    FileExistsError
        If the store to be written exists and ``overwrite`` is ``False``;
        XRADIO raises it before anything is written.
    """
    from xradio.image import write_image

    written_paths = write_image(
        img_xds, imagename=image_store, out_format="zarr", overwrite=overwrite
    )
    if written_paths:
        return written_paths[0]
    return image_store


def fill_zarr_restored_beams_without_fit(image_store):
    """Give the planes of ``BEAM_FIT_PARAMS_SKY_RESTORED`` without a fit the beam
    ``tclean`` gives them.

    Run ONCE in the driver, after every node task has written its beams, for
    every Zarr image store, whichever writer made it. The planes without a fit
    (a flagged channel, a failed fit, a skipped task) take the first beam of
    largest area of the planes with one, or a circle of 1e-6 arcsec at 0
    degrees when no plane has one
    (:func:`~astroviper.processing_functions.imaging.restore.fill_planes_without_fit`).

    Parameters
    ----------
    image_store : str
        Path of the Zarr image store, which holds ``BEAM_FIT_PARAMS_SKY_RESTORED``.
    """
    import zarr

    from astroviper.processing_functions.imaging.restore import (
        NO_FIT_BEAM,
        fill_planes_without_fit,
    )

    restored_beam = zarr.open_group(image_store, mode="r+")[
        "BEAM_FIT_PARAMS_SKY_RESTORED"
    ]
    beams = restored_beam[...]
    filled = fill_planes_without_fit(beams, NO_FIT_BEAM)
    if filled is not beams:
        restored_beam[...] = filled


def create_empty_data_variables_on_disk(
    zarr_store,
    data_variables,
    shape_dict,
    parallel_coords,
    compressor,
    double_precision,
    data_variable_definitions,
    image_chunking=None,
    image_sharding=None,
):
    """Create multiple empty data variables on disk.

    No data is allocated in memory; only zarr metadata and array structure are
    written. Unwritten chunks return ``fill_value=nan`` on read until overwritten
    with actual data.

    Parameters
    ----------
    zarr_store : str
        Path to the zarr store on disk.
    data_variables : list of str
        Names of the data variables to create
        (e.g. ``["sky", "point_spread_function"]``).
    shape_dict : dict
        Mapping of dimension name to size for all dimensions used by the
        requested data variables
        (e.g. ``{"time": 1, "frequency": 5, "polarization": 1, "l": 250, "m": 250}``).
    parallel_coords : dict
        Parallel coordinates dictionary as returned by
        :func:`~graphviper.graph_tools.coordinate_utils.make_parallel_coord`.
        Used to determine the chunk size along each parallelized dimension.
    compressor : numcodecs compressor or None
        Compressor applied to every chunk when writing.
        Set to ``None`` for no compression.
    double_precision : bool
        If ``True``, use double precision dtypes; otherwise single precision.
    data_variable_definitions : dict or str
        Dictionary mapping variable names to their definition dicts (with keys
        ``"dims"``, ``"dtype"``, ``"name"``), or the string ``"imaging"`` to
        select the built-in imaging variable definitions.
    image_chunking : dict, optional
        On-disk chunk shape as ``{dimension_name: chunk_size}`` (e.g. ``{"l":
        1024, "m": 1024}`` to chunk the sky plane, ``{"frequency": 1}`` for
        one-channel chunks). A dimension not listed defaults to the node task's
        extent: its per-task chunk (from ``parallel_coords``) on a parallelized
        dimension, the whole axis otherwise. A chunk may not exceed that extent
        and must divide the per-task chunk of a parallelized dimension (see
        :func:`validate_image_chunking_and_sharding`). For a sharded array this
        is the *inner* chunk shape. ``None`` (default) uses the defaults on
        every dimension.
    image_sharding : dict, optional
        If set, create each array as a Zarr v3 **sharded** array, in a Zarr
        format 3 store, with shard shape ``{dimension_name: shard_size}``: a shard must be a
        multiple of the chunk on its dimension (a shard larger than the axis is
        clipped to it), and a dimension not listed gets one shard per node task
        chunk on a parallelized dimension and the whole axis otherwise. The
        index CRC is disabled so concurrent single-chunk writers can each set
        their own index entry, and the shard files are pre-created sparse with
        an empty index. This replaces one-file-per-chunk with far fewer files
        (metadata-server relief) and is written by
        :func:`astroviper.utils.chunk_io.write_zarr_sharded`.
        ``None`` (default) keeps the original one-file-per-chunk layout.

    Raises
    ------
    ValueError
        If ``image_sharding`` is set for a Zarr format 2 store, or the chunking
        or sharding fails :func:`validate_image_chunking_and_sharding`.
    """
    import os

    import numpy as np
    import zarr

    group = zarr.open_group(zarr_store, mode="r+")
    # The format of the store: zarr-python 3 also adds arrays to a format 2
    # store (an MSv4 written by an older XRADIO).
    _ZARR_V3 = group.metadata.zarr_format == 3

    validate_image_chunking_and_sharding(
        image_chunking, image_sharding, shape_dict, parallel_coords
    )
    if image_sharding and not _ZARR_V3:
        raise ValueError(
            f"image_sharding needs a Zarr format 3 store; {zarr_store} is format 2."
        )
    sharded = bool(image_sharding)

    if _ZARR_V3 and compressor is not None:
        compressor = _to_zarr_v3_codec(compressor)

    if isinstance(data_variable_definitions, dict):
        pass
    if data_variable_definitions == "imaging" and double_precision:
        data_variable_definitions = imaging_data_variables_and_dims_double_precision
    elif data_variable_definitions == "imaging" and not double_precision:
        data_variable_definitions = imaging_data_variables_and_dims_single_precision

    for dv in data_variables:
        dv_def = data_variable_definitions[dv]
        dims = dv_def["dims"]

        shape = tuple(shape_dict[dim] for dim in dims)

        chunks, shard = image_chunk_and_shard_shapes(
            dims, shape_dict, parallel_coords, image_chunking, image_sharding
        )

        dtype = np.dtype(dv_def["dtype"])
        extra_attrs = dv_def.get("attrs", {})
        if extra_attrs.get("dtype") == "bool" or (
            not _ZARR_V3 and dtype.kind not in ("f", "c")
        ):
            # A format 2 fill value is a CF _FillValue to xarray, which would
            # mask the zeros of an integer and turn it into floats.
            fill_value = None
        elif dtype.kind in ("f", "c"):
            fill_value = np.nan
        elif dtype.kind == "b":
            fill_value = False
        else:
            fill_value = 0

        dv_name = dv_def["name"]
        if sharded:
            # Sharded array: `chunks` is the INNER chunk shape and `shard` the
            # shard shape (see image_chunk_and_shard_shapes). The index CRC is
            # disabled so independent single-chunk writers can set their own
            # index entries (see write_zarr_sharded).
            from zarr.codecs import BytesCodec, ShardingCodec

            inner_codecs = [BytesCodec()] + ([compressor] if compressor else [])
            sky = group.require_array(
                dv_name,
                shape=shape,
                chunks=tuple(shard),
                dtype=dtype,
                fill_value=fill_value,
                serializer=ShardingCodec(
                    chunk_shape=tuple(chunks),
                    codecs=inner_codecs,
                    index_codecs=[BytesCodec()],  # no crc32c -> concurrent-writer safe
                    index_location="end",
                ),
                compressors=[],
                dimension_names=list(dv_def["dims"]),
            )
        elif _ZARR_V3:
            sky = group.require_array(
                dv_name,
                shape=shape,
                chunks=tuple(chunks),
                dtype=dtype,
                fill_value=fill_value,
                compressors=[compressor] if compressor else [],
                dimension_names=list(dv_def["dims"]),
            )
        else:
            sky = group.require_array(
                dv_name,
                shape=shape,
                chunks=tuple(chunks),
                dtype=dtype,
                fill_value=fill_value,
                compressors=compressor,
            )
            sky.attrs["_ARRAY_DIMENSIONS"] = dv_def["dims"]

        if dv_name in (
            "SKY_MODEL",
            "SKY_RESIDUAL",
            "SKY_PRIMARY_BEAM_CORRECTED_RESTORED",
        ):
            sky.attrs["sky_convention"] = "flat_sky"
            sky.attrs["primary_beam_convention"] = "flat_sky"
        if dv_name == "SKY_RESIDUAL":
            sky.attrs["residual_representation"] = "coefficient_space"
        if dv_name == "SKY_RESTORED":
            sky.attrs["sky_convention"] = "flat_noise"
            sky.attrs["primary_beam_convention"] = "flat_noise"
        for k, v in extra_attrs.items():
            sky.attrs[k] = v

    zarr.consolidate_metadata(zarr_store)

    if sharded:
        # Pre-create every shard file (sparse, empty index) ONCE here in the driver
        # so the concurrent write phase creates no files (metadata-server relief).
        from astroviper.utils.chunk_io import (
            precreate_sharded_files,
            record_shard_ost_map,
        )

        for dv in data_variables:
            precreate_sharded_files(
                os.path.join(zarr_store, data_variable_definitions[dv]["name"])
            )

        # Record which OST each freshly created shard file landed on (Lustre's
        # allocator gives no distinctness guarantee); saved as a sibling
        # feather of the store. Best-effort: must never fail the imaging run.
        try:
            record_shard_ost_map(
                zarr_store,
                [data_variable_definitions[dv]["name"] for dv in data_variables],
            )
        except Exception as exc:
            import toolviper.utils.logger as logger

            logger.warning(f"record_shard_ost_map failed ({exc}); continuing.")


def continuum_frequency_span(processing_set, task_mapping):
    """Return the edge-to-edge span of the selected observation channels, in Hz.

    Parameters
    ----------
    processing_set : xarray.DataTree
        Observation metadata, including full frequency axes and channel widths.
    task_mapping : dict
        Task selections, using indices into those original observation axes.

    Returns
    -------
    float
        Highest selected upper channel edge minus the lowest selected lower edge.
        Overlapping task selections are counted only once; bulk data are not read.
    """
    import numpy as np

    edges = []
    for name, child in processing_set.items():
        frequency = child.ds.frequency
        axis = np.asarray(frequency.values, dtype=float)
        indices = []
        for task in task_mapping.values():
            selection = task.get("data_selection", {}).get(name)
            if selection is not None:
                indices.extend(
                    np.atleast_1d(
                        np.arange(axis.size)[selection.get("frequency", slice(None))]
                    ).tolist()
                )
        if not indices:
            continue
        selected = np.unique(indices)
        width = frequency.attrs.get("channel_width", {}).get("data")
        if width is None:
            width = np.median(np.diff(axis)) if axis.size > 1 else 0.0
        widths = np.broadcast_to(np.asarray(width, dtype=float), axis.shape)
        half_width = abs(widths[selected]) / 2
        edges.append(
            (np.min(axis[selected] - half_width), np.max(axis[selected] + half_width))
        )
    if not edges:
        raise ValueError("Continuum bandwidth requires selected observation channels")
    return float(max(upper for _, upper in edges) - min(lower for lower, _ in edges))
