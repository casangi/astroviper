"""Check requested output representations before creating any files."""

import numpy as np

from astroviper.processing_functions.imaging.config_check.common import (
    makes_channel_images,
    require_mapping,
)


def check_kept_variables(
    config, *, mode=None, fits=False, require_image=True, distributed=False
):
    """Check the requested variable registry and the FITS representation.

    Parameters
    ----------
    config : mapping
        Output configuration, including restoration switches.
    mode : ImagingMode or None
        Workflow whose output capabilities must be checked. None checks only
        registry membership and storage representation for direct writer calls.
    distributed : bool, optional
        Enforce the distributed driver's disk-publication capabilities. Working
        UV grids may still be retained by standalone processing functions.
    require_image : bool, optional
        Require at least one image-domain variable when checking FITS output.
    fits : bool
        Whether to require the fixed FITS writer's image/beam dimensions.
    """
    from astroviper.utils.io.image_store import (
        imaging_data_variables_and_dims_double_precision,
    )

    # --- Output variable names ---
    kept = config.get("image_data_variables_keep")
    if kept is None:
        return
    if (
        isinstance(kept, str)
        or not isinstance(kept, list | tuple | np.ndarray)
        or np.ndim(kept) != 1
    ):
        raise TypeError(
            "image_data_variables_keep must be a sequence of variable names."
        )
    # Direct callers to the analysis tool before checking registry membership:
    # its standalone diagnostics are intentionally not imaging outputs.
    if any(
        isinstance(name, str) and name in {"alpha", "alpha_error", "beta"}
        for name in kept
    ):
        raise ValueError(
            "Spectral diagnostics require the separate spectral_products analysis tool."
        )
    definitions = imaging_data_variables_and_dims_double_precision
    if any(not isinstance(name, str) or name not in definitions for name in kept):
        raise ValueError(
            "image_data_variables_keep contains an unknown imaging variable."
        )
    # --- Workflow product capabilities ---
    # Shared registry membership does not mean every imager produces the key.
    # Reject impossible requests before allocating stores or constructing graphs.
    if mode is not None:
        requested = set(kept)
        restored_products = {"sky_restored", "sky_primary_beam_corrected_restored"}
        # --- Published UV grids ---
        # Visibility and sampling grids are working arrays, not public
        # imaging products. Keep the shared registry for standalone callers.
        grids = requested & {"visibility", "uv_sampling"}
        if "aperture" in requested and makes_channel_images(config, mode=mode):
            grids.add("aperture")
        if distributed and grids:
            raise ValueError(
                f"UV-grid outputs {sorted(grids)} are not supported by this imaging workflow."
            )

        if (
            distributed
            and mode.imaging_kind == "continuum"
            and makes_channel_images(config, mode=mode)
        ):
            normalizations = requested & {
                "visibility_normalization",
                "uv_sampling_normalization",
            }
            if normalizations:
                raise ValueError(
                    f"MVC does not publish {sorted(normalizations)}. "
                    "Remove these products from image_data_variables_keep."
                )

        # --- Restoration-dependent products ---
        # The keep list must not promise images that the disabled step cannot make.
        restored_products = requested & restored_products
        if "restore" in config and not config["restore"] and restored_products:
            raise ValueError(
                f"Requested variables {sorted(restored_products)} require restore=True."
            )
        # --- Restored beam ---
        # A restore records the beams it applied.
        if (
            "beam_fit_params_sky_restored" in requested
            and "restore" in config
            and not config["restore"]
        ):
            raise ValueError("beam_fit_params_sky_restored requires restore=True.")
        if (
            "beam_fit_params_sky_residual" in requested
            and config.get("restoring_beam") is None
        ):
            raise ValueError("beam_fit_params_sky_residual requires a restoring_beam.")
        # --- Selected restoration products (same convention for every imager) ---
        if "restoration_output" in config:
            for key, allowed in (
                ("sky_restored", ("apparent", "both")),
                (
                    "sky_primary_beam_corrected_restored",
                    ("primary_beam_corrected", "both"),
                ),
            ):
                if key in requested and config["restoration_output"] not in allowed:
                    raise ValueError(
                        f"{key} is unavailable with restoration_output={config['restoration_output']!r}."
                    )

    if not fits:
        return

    # --- Effective output set ---
    # Restoration adds mandatory outputs locally; never append to the caller list.
    effective = set(kept)
    if distributed:
        effective.update(("sky_model", "sky_residual"))
    if config.get("restore", False):
        output = config.get("restoration_output", "primary_beam_corrected")
        if output in ("apparent", "both"):
            effective.add("sky_restored")
        if output in ("primary_beam_corrected", "both"):
            effective.add("sky_primary_beam_corrected_restored")
    image_dims = ("time", "frequency", "polarization", "l", "m")
    beam_dims = ("time", "frequency", "polarization", "beam_params_label")
    unsupported = [
        name
        for name in effective
        if tuple(definitions[name]["dims"]) not in (image_dims, beam_dims)
    ]
    if unsupported:
        raise ValueError(
            f"Variables {sorted(unsupported)} have no FITS representation."
        )
    if require_image and not any(
        tuple(definitions[name]["dims"]) == image_dims for name in effective
    ):
        raise ValueError(
            "image_data_variables_keep contains no image-domain variables for FITS."
        )


def check_output_layout(config, *, parallel_coords=None, image_shape=None):
    """Check disk layout using parameters and, when available, task boundaries.

    Parameters
    ----------
    config : mapping
        Image coordinates and optional image_chunking/image_sharding mappings.
    parallel_coords : mapping or None
        Generated task coordinates. Absent during the first parameter check.
    image_shape : mapping or None
        Actual image dimension sizes when available. Otherwise infer sizes from
        supplied coordinates; scalar time formats represent one image plane.
    """
    # --- Layout schema ---
    # A positive count and a known dimension are decidable before partitioning.
    from astroviper.utils.io.image_store import validate_image_chunking_and_sharding

    # Before mapping, only image extents and explicit disk chunks are known.
    # Once task coordinates exist, the same validator checks write alignment.
    if image_shape is None:
        image = config.get("image_params", {})
        shape = {
            dim: np.size(image[f"{dim}_coords"])
            for dim in ("time", "frequency", "polarization")
            if f"{dim}_coords" in image
        }
        if "image_size" in image:
            shape.update(zip(("l", "m"), image["image_size"], strict=True))
        extra_dims = ("time", "frequency", "polarization", "l", "m", "u", "v")
    else:
        shape = dict(image_shape)
        extra_dims = ("u", "v")
    validate_image_chunking_and_sharding(
        config.get("image_chunking"),
        config.get("image_sharding"),
        shape,
        parallel_coords,
        extra_dims=extra_dims,
        parallelism_pending=parallel_coords is None,
    )


def check_output_codec(config):
    """Check the selected compressor against the writer without file access.

    Parameters
    ----------
    config : mapping
        Output settings with an optional compressor instance.
    """
    # --- Supplied/planned direct-writer metadata ---
    # Validate known codec chains before dispatch; actual disk metadata is still
    # checked by the original reader/writer guards at the point of use.
    if config.get("io_engine", "chunk") == "chunk" and config.get("zarr_meta"):
        metadata = require_mapping("zarr_meta", config["zarr_meta"])
        for name, meta in metadata.items():
            require_mapping(f"zarr_meta[{name!r}]", meta)
            sharding = meta.get("sharding")
            if sharding:
                if any(
                    codec.get("name") == "crc32c"
                    for codec in sharding.get("index_codecs", [])
                ):
                    raise ValueError(
                        "The concurrent sharded writer does not support index crc32c."
                    )
                codecs = sharding.get("codecs", [])
            else:
                codecs = meta.get("codecs", [])
            transformed = False
            for codec in codecs:
                codec_name = codec.get("name")
                if codec_name in ("bytes", "sharding_indexed"):
                    continue
                if codec_name not in ("blosc", "zstd", "gzip", "gz", "crc32c"):
                    raise ValueError(
                        f"The direct writer does not support codec {codec_name!r}."
                    )
                if sharding and codec_name == "blosc" and transformed:
                    raise ValueError(
                        "blosc must be the first transform codec in a shard."
                    )
                transformed = True

    compressor = config.get("compressor")
    if compressor is None or config.get("output_image_format", "zarr") == "fits":
        return
    import zarr

    # --- Zarr compressor interface ---
    # The standard v3 writer needs a BytesBytesCodec or a supported translation.
    if int(zarr.__version__.split(".")[0]) >= 3:
        from zarr.abc.codec import BytesBytesCodec

        from astroviper.utils.io.image_store import to_zarr_v3_codec

        if not isinstance(compressor, BytesBytesCodec) and not callable(
            getattr(compressor, "get_config", None)
        ):
            raise TypeError("compressor must be a supported Zarr/numcodecs codec.")
        codec = to_zarr_v3_codec(compressor)
        description = codec.to_dict()
        codec_name = description["name"]
    else:
        from numcodecs.abc import Codec

        if not isinstance(compressor, Codec):
            raise TypeError("Zarr v2 compressor must be a numcodecs codec.")
        codec_name = compressor.get_config()["id"]

    # --- Direct writer codec support ---
    # That writer implements a smaller codec set than the Zarr library itself.
    if config.get("io_engine", "chunk") == "chunk" and codec_name not in (
        "blosc",
        "zstd",
        "gzip",
        "crc32c",
        "bytes",
    ):
        raise ValueError(
            f"The direct writer does not support compressor {codec_name!r}."
        )
