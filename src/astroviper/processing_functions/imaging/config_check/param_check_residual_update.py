"""Check frequency metadata and residual-imaging settings."""

import numpy as np

from astroviper.processing_functions import fft
from astroviper.processing_functions.imaging.config_check.common import (
    configured_imager,
    imaging_weighting_scope,
    makes_channel_images,
    require_boolean,
    require_mapping,
)
from astroviper.processing_functions.imaging.config_check.predicates import (
    check_briggs_robust,
    check_taylor_count,
)
from astroviper.utils.param_docs import shares_param_docs
from astroviper.utils.value_checks import require_finite_real

# The data group roles whose variables the cube and continuum imagers load.
IMAGING_DATA_GROUP_ROLES = ("correlated_data", "weight", "flag", "uvw")
# The keys of the image_params of the applications. A cube does not use the second half,
# so that one dictionary can serve a cube and a continuum image.
IMAGE_PARAMS = (
    "image_size",
    "cell_size",
    "phase_direction",
    "direction_reference",
    "frequency_coords",
    "spectral_reference",
    "time_coords",
    "polarization_coords",
    "fft_padding",
    "n_taylor_terms",
    "n_psf_taylor_terms",
    "taylor_variable",
    "reference_frequency",
    "primary_beam_model",
    "list_dish_diameters",
    "list_blockage_diameters",
    "primary_beam_max_radius_1ghz",
    "primary_beam_ipower",
)

# ========================================================================
# Configuration checks
# ========================================================================


@shares_param_docs
def check_residual_update(config, *, mode, require_complete=False):
    """Validate residual-update settings without modifying the configuration.

    Parameters
    ----------
    config : mapping
        Configuration containing ``image_params``, ``imaging_weights_params``,
        and ``continuum_mode`` where applicable. Only supplied keys are checked.
        Frequencies are in Hz.
    mode : ImagingMode
        Imaging kind (cube or continuum) and field layout.

    require_complete : bool, optional
        Require all coordinates and cycle controls needed by a distributed driver.
        Lower-level entry points check only the configuration they receive.

    Raises
    ------
    TypeError
        If a supplied frequency is not real numerical data.
    ValueError
        If frequencies, continuum mode, or weighting scope are invalid.
    NotImplementedError
        If no imager has the mode, or if the weights of a mosaic need one density for all
        channels.
    """
    # ========================================================================
    # 1. Supported execution choices
    # ========================================================================

    # --- Supported imaging mode ---
    # Reject a mode that no imager has.
    mode.require_supported()
    require_mapping("config", config)

    # --- Several pointings in one image ---
    # A mosaic needs the beams of the antennas and a gridder that applies them.
    if mode.field_layout == "mosaic":
        from astroviper.processing_functions.imaging.config_check.mosaic import (
            check_mosaic_params,
        )

        check_mosaic_params(config)

    # --- Data group of the input ---
    # Residual visibilities that a run has left can be imaged, but not cleaned.
    group_name = config.get("processing_set_data_group_name")
    max_cycles = (config.get("cycle_control_params") or {}).get("max_cycles")
    if group_name in ("cycle_model", "cycle_residual") and max_cycles != 0:
        raise ValueError(
            f"The imaging cycles write their own visibilities into {group_name!r}. Give "
            "the data group of the input another name, or image it with max_cycles=0."
        )

    # --- FFT implementation ---
    # Fail before allocating grids if the requested transform is unavailable.
    if "fft_backend" in config:
        fft.check_fft_backend(config["fft_backend"])

    # --- Kernel implementations ---
    # Fail before any data is read if a selected implementation is not built
    # or cannot run here; None selects the reference kernels and imports nothing.
    if config.get("kernels") is not None:
        from astroviper.processing_functions.imaging.config_check.common import (
            check_kernels,
        )

        check_kernels(config["kernels"])

    # --- Implemented gridder ---
    # The single-field nodes implement the gridders of the registry; no fallback.
    # One that applies a beam makes it from the beams of the antennas.
    if "gridder" in config:
        from astroviper.processing_functions.imaging.config_check.gridding import (
            check_beam_of_gridder,
        )

        check_beam_of_gridder(config)

    # --- MVC model-update approximation ---
    # Each approximation needs its own static products; reject unknown names
    # before creating them rather than silently changing the selected model.
    imager_params = config.get("imager_params") or {}
    require_mapping("imager_params", imager_params)
    for options in (config, imager_params):
        if "mvc_model_update_approximation" in options and options[
            "mvc_model_update_approximation"
        ] not in ("channel_psf", "local_beam_moments"):
            raise ValueError(
                "mvc_model_update_approximation must be 'channel_psf' or "
                "'local_beam_moments'."
            )

    # --- Options of one imager ---
    # A misspelled option must not leave the imager's default in place.
    from astroviper.processing_functions.imaging.imager_registry import IMAGERS

    known = {name for imager in IMAGERS.values() for name in imager.own_params}
    unknown = set(imager_params) - known
    if unknown:
        raise ValueError(
            f"Unknown imager_params: {sorted(unknown)}; known: {sorted(known)}."
        )

    # --- Reusable MVC moments ---
    # This switch determines whether static moments are computed this cycle.
    if "include_local_beam_static" in config:
        require_boolean(
            "include_local_beam_static", config["include_local_beam_static"]
        )

    # ========================================================================
    # 2. Image and spectral configuration
    # ========================================================================

    # --- Required image coordinates ---
    # Full application calls need every coordinate before any output is created.
    image_params = require_mapping("image_params", config.get("image_params", {}))
    if mode.imaging_kind == "continuum" and "continuum_mode" in image_params:
        raise ValueError(
            "continuum_mode must be supplied at the top level, not inside image_params."
        )
    # A misspelled key must not leave its default in place.
    if require_complete:
        unknown = sorted(set(image_params) - set(IMAGE_PARAMS))
        if unknown:
            text = f"Unknown image_params: {unknown}; known: {sorted(IMAGE_PARAMS)}."
            if mode.field_layout == "mosaic":
                raise ValueError(text)
            # Many scripts for the other applications still have "cpp_gridder".
            import toolviper.utils.logger as logger

            logger.warning(f"{text} The unknown ones have no effect.")
    # Leaf gridders receive these same settings as separate keyword arguments.
    # A local view lets them reuse this validator without rewriting their inputs.
    image_params = {
        **image_params,
        **{
            name: config[name]
            for name in ("reference_frequency", "n_taylor_terms", "fft_padding")
            if config.get(name) is not None
        },
    }
    if require_complete:
        for name in (
            "image_size",
            "cell_size",
            "phase_direction",
            "frequency_coords",
            "time_coords",
            "polarization_coords",
            "fft_padding",
        ):
            if name not in image_params:
                raise KeyError(f"image_params must contain {name!r}.")

    # --- Channel frequencies ---
    # Frequencies must be nonempty, finite, positive, and strictly increasing:
    # duplicate or reversed centres cannot define the requested channel axis.
    if "frequency_coords" in image_params:
        frequencies = require_finite_real(
            "frequency_coords", image_params["frequency_coords"], positive=True
        )
        if frequencies.ndim != 1:
            raise ValueError("frequency_coords must be one-dimensional.")
        if np.any(frequencies[1:] <= frequencies[:-1]):
            raise ValueError("frequency_coords must be strictly increasing.")

    # --- Reference frequency ---
    # The Taylor reference must be one finite, strictly positive frequency.
    if "reference_frequency" in image_params:
        check_reference_frequency(image_params["reference_frequency"])

    # --- Direct Taylor-grid counts ---
    # Gridding helpers need positive counts even without a deconvolver choice.
    for name in ("n_taylor_terms", "n_psf_taylor_terms"):
        value = image_params.get(name, config.get(name))
        if value is not None:
            check_taylor_count(value, name=name)

    # --- Explicit helper precision ---
    # Native complex grids have exactly these two supported storage types.
    if config.get("complex_dtype") is not None:
        if np.dtype(config["complex_dtype"]) not in (
            np.dtype("complex64"),
            np.dtype("complex128"),
        ):
            raise TypeError("complex_dtype must be complex64 or complex128.")

    # --- Imager and gridder ---
    # The imager declares whether it forms channel images or grids all channels
    # together (MVC or MFS).
    from astroviper.processing_functions.imaging.config_check.gridding import (
        check_gridder,
    )

    imager = None
    if mode.imaging_kind == "continuum":
        imager = configured_imager(config, mode=mode)
    is_mvc = imager is not None and imager.images_channels
    check_gridder(config.get("gridder", "anti_alias"))

    # --- Cube weighting scope ---
    # Cube imaging does not implement a density shared across all channels.
    if mode.imaging_kind == "cube":
        imaging_weights_params = config.get("imaging_weights_params", {})
        if imaging_weights_params.get("weighting_scope") == "global":
            raise ValueError("Cube imaging does not support weighting_scope='global'.")

    # --- Canonical continuum basis ---
    # Require one explicit Taylor basis. Deprecated spellings are not rewritten.
    if mode.imaging_kind == "continuum" and "image_params" in config:
        if "nterms" in image_params:
            raise ValueError(
                "Use image_params['n_taylor_terms']; nterms is not accepted."
            )
        if require_complete:
            for name in ("reference_frequency", "n_taylor_terms"):
                if name not in image_params:
                    raise KeyError(
                        f"image_params must contain {name!r} for continuum imaging."
                    )

    # ========================================================================
    # 3. Image geometry and time sampling
    # ========================================================================

    # --- Image size ---
    # Both spatial dimensions are positive integer pixel counts.
    if "image_size" in image_params:
        size = np.asarray(image_params["image_size"])
        if size.shape != (2,) or size.dtype.kind not in "iu" or np.any(size <= 0):
            raise ValueError(
                "image_size must contain two positive integer pixel counts."
            )
        # PSF fitting reads a coordinate increment; MT-MFS needs two pixels too.
        if np.any(size < 2):
            raise ValueError(
                "Single-field imaging/PSF fitting needs at least 2 pixels per spatial axis."
            )

    # --- Angular cell size ---
    # Signed cells are allowed; both angular increments must be nonzero.
    if "cell_size" in image_params:
        cell_size = require_finite_real(
            "cell_size (radians)", image_params["cell_size"]
        )
        if cell_size.shape != (2,) or (cell_size == 0).any():
            raise ValueError(
                "cell_size must contain two finite, nonzero angles in radians."
            )

    # --- Phase direction ---
    # Declination is bounded by the poles; both angles are expressed in radians.
    if "phase_direction" in image_params:
        direction = require_finite_real(
            "phase_direction (radians)", image_params["phase_direction"]
        )
        if direction.shape != (2,) or abs(direction[1]) > 1.5707963267948966:
            raise ValueError(
                "phase_direction must be [right ascension, declination] in radians with |declination| <= pi/2."
            )
    if "direction_reference" in image_params:
        frame = image_params["direction_reference"]
        if not isinstance(frame, str) or frame not in ("fk5", "icrs"):
            raise ValueError(
                "image_params['direction_reference'], the frame of phase_direction, "
                f"must be 'fk5' or 'icrs', got {frame!r}."
            )

    # --- FFT padding ---
    # The supported padding range must not be changed by a later grid setup.
    if "fft_padding" in image_params:
        padding = require_finite_real(
            "fft_padding", image_params["fft_padding"], scalar=True
        )
        if not 1 <= padding <= 10:
            raise ValueError("fft_padding must be between 1 and 10.")

    # --- Image time coordinates ---
    # Use the image factory's parser so numeric MJD, calendar times, and
    # Astropy Time follow exactly XRADIO's contract. Parse a temporary value;
    # the original configuration passes unchanged to the image constructor.
    if "time_coords" in image_params:
        from xradio.image._util.image_factory import _time_coords_to_mjd

        time_coords = require_finite_real(
            "time_coords", _time_coords_to_mjd(image_params["time_coords"])
        )
        if time_coords.ndim != 1:
            raise ValueError("time_coords must be one-dimensional.")
        # The distributed imagers integrate their selected times into one
        # image plane; they do not partition input integrations by image time.
        if require_complete and time_coords.size != 1:
            raise ValueError(
                "Single-field imaging requires exactly one image time plane."
            )
        if is_mvc and time_coords.size != 1:
            raise ValueError("Single-field MVC requires exactly one image time plane.")

    # ========================================================================
    # 4. Feeds, polarization, and primary beams
    # ========================================================================

    # --- Polarization coordinate representation ---
    # Image construction must create the canonical polarization axis. A labeled
    # input must name that axis explicitly; accepting another dimension here
    # would make image layout depend on the container rather than the labels.
    # Inspect the supplied coordinates without renaming or modifying them.
    if "polarization_coords" in image_params:
        import xarray as xr

        coordinates = image_params["polarization_coords"]
        if isinstance(coordinates, xr.DataArray) and coordinates.dims != (
            "polarization",
        ):
            raise ValueError(
                "polarization_coords DataArray must have dimensions ('polarization',); "
                f"received {coordinates.dims}."
            )
        labels = np.asarray(coordinates)
        if labels.ndim != 1 or labels.size == 0:
            raise ValueError(
                "polarization_coords must be a nonempty one-dimensional vector."
            )
        if any(not isinstance(label, str) for label in labels):
            raise TypeError("polarization_coords must contain Stokes label strings.")
        if not np.isin(labels, ("I", "Q", "U", "V")).all():
            raise ValueError(
                "polarization_coords contains an unsupported Stokes label."
            )

    # --- Instrument feeds ---
    # A direct model-preparation call may supply the basis without Stokes labels.
    if "instrument_polarization_basis" in config and config[
        "instrument_polarization_basis"
    ] not in ("linear", "circular"):
        raise ValueError(
            "instrument_polarization_basis must be 'linear' or 'circular'."
        )

    # --- MVC beam support ---
    # The cutoff is known before a primary-beam image is available.
    if "primary_beam_limit" in config:
        from astroviper.processing_functions.imaging.config_check.predicates import (
            check_primary_beam_limit,
        )

        check_primary_beam_limit(config["primary_beam_limit"])

    # --- Requested Stokes planes ---
    # Validate supported feed/Stokes combinations when this boundary knows the feeds.
    if (
        "polarization_coords" in image_params
        and "instrument_polarization_basis" in config
    ):
        from astroviper.processing_functions.imaging.utils.imaging_polarization import (
            correlations_for_stokes,
        )

        correlations = correlations_for_stokes(
            image_params["polarization_coords"], config["instrument_polarization_basis"]
        )
        if is_mvc and not imager.uses_beam_models:
            from astroviper.processing_functions.imaging.utils.imaging_polarization import (
                is_four_correlation_basis,
            )

            # Real MVC Taylor images cannot retain the imaginary cross-hand plane.
            if is_four_correlation_basis(correlations):
                raise ValueError(
                    f"continuum_mode='mvc' does not image polarization_coords {list(image_params['polarization_coords'])} without beam_models: request the two parallel hands, use continuum_mode='mfs' or give beam_models."
                )

    # --- Primary-beam prescription ---
    # Explicit choices and physical apertures are known without a PSF.
    from astroviper.processing_functions.imaging.config_check.primary_beam import (
        check_continuum_primary_beam,
        check_cube_primary_beam,
    )

    if mode.imaging_kind == "continuum":
        check_continuum_primary_beam(image_params)
    elif "primary_beam_params" in config:
        check_cube_primary_beam(config["primary_beam_params"])

    # --- Beam models of the antennas ---
    from astroviper.processing_functions.imaging.config_check.wide_field import (
        check_wide_field_continuum_params,
        check_wide_field_params,
    )

    check_wide_field_params(config)
    if mode.imaging_kind == "continuum":
        check_wide_field_continuum_params(config, imager)

    # ========================================================================
    # 5. Gridding kernels and imaging weights
    # ========================================================================

    # --- Kernel design ---
    # Validate schema, padding and cached image-edge correction before gridding.
    # A gridder without a gridding kernel refuses a recipe.
    if "gridding_kernel_params" in config:
        from astroviper.processing_functions.imaging.config_check.gridding import (
            check_gridding_kernel,
        )

        check_gridding_kernel(
            config.get("gridder", "anti_alias"),
            config["gridding_kernel_params"],
            fft_padding=image_params.get("fft_padding"),
        )

    # --- Weighting method ---
    # Keep uniform as a public method; its kernel recipe must not rewrite inputs.
    weights = require_mapping(
        "imaging_weights_params", config.get("imaging_weights_params", {})
    )
    unknown_weight_parameters = set(weights) - {
        "weighting",
        "weighting_scope",
        "robust",
        "briggs_abs_noise",
        "casa_weighting_implementation",
        "per_field_weighting",
    }
    if unknown_weight_parameters:
        raise ValueError(
            f"Unknown imaging-weight parameters: {sorted(unknown_weight_parameters)}."
        )
    weighting = weights.get("weighting", "natural")
    if weighting not in ("natural", "uniform", "briggs", "briggs_abs"):
        raise ValueError("weighting must be natural, uniform, briggs, or briggs_abs.")
    per_field_weighting = weights.get("per_field_weighting", False)
    if "per_field_weighting" in weights and mode.field_layout != "mosaic":
        raise ValueError(
            "imaging_weights_params['per_field_weighting'] is only for a mosaic: an image "
            "of one pointing has one field."
        )
    if not isinstance(per_field_weighting, bool):
        raise TypeError(
            "imaging_weights_params['per_field_weighting'] must be True or False, got "
            f"{per_field_weighting!r}."
        )

    # --- Weight-density scope ---
    # Validate the supplied value even when natural weighting does not use it.
    # Resolution selects execution without rewriting the caller's dictionary.
    if "weighting_scope" in weights and weights["weighting_scope"] not in (
        "local",
        "global",
    ):
        raise ValueError("weighting_scope must be 'local' or 'global'.")
    # Absolute Briggs uses per-channel density; continuum Briggs may use global.
    scope = imaging_weighting_scope(weights)
    if weighting == "briggs_abs" and scope == "global":
        raise ValueError("briggs_abs requires weighting_scope='local'.")

    # --- Briggs robustness ---
    # Both Briggs variants require an explicit weighting trade-off. Validate
    # that finite value in [-2, 2] without inferring or inserting a default.
    if weighting in ("briggs", "briggs_abs"):
        if "robust" not in weights:
            raise KeyError(
                "Briggs weighting requires imaging_weights_params['robust']."
            )
        check_briggs_robust(weights["robust"])

    # --- Absolute Briggs noise ---
    # The absolute-noise recipe requires a positive noise scale in Jy.
    if weighting == "briggs_abs":
        if "briggs_abs_noise" not in weights:
            raise KeyError(
                "briggs_abs requires imaging_weights_params['briggs_abs_noise']."
            )
        require_finite_real(
            "briggs_abs_noise (Jy)",
            weights["briggs_abs_noise"],
            positive=True,
            scalar=True,
        )

    # --- Correlation-weight equalization ---
    # Do not interpret strings or numbers as a request for CASA equalization.
    if "casa_weighting_implementation" in weights:
        require_boolean(
            "casa_weighting_implementation", weights["casa_weighting_implementation"]
        )


# ========================================================================
# Source metadata and inferred primary beams
# ========================================================================


def check_input_metadata(source, config, *, mode, measurement_set="input"):
    """Check selected source structure without loading visibility samples.

    Parameters
    ----------
    source : xarray.Dataset
        Lazy Measurement Set dataset. Only coordinates, dimensions and dtypes
        are inspected; visibility, flag, weight and UVW values are not read.
    config : mapping
        Image coordinates, input data-group name and continuum mode.
    mode : ImagingMode
        Explicit imaging kind and field layout.
    measurement_set : str
        Dataset name included in failures.
    """
    mode.require_supported()
    group_name = config.get("processing_set_data_group_name", "corrected")

    # --- Spectral units ---
    # Metadata are compared in Hz; never interpret another unit as Hz.
    units = source.frequency.attrs.get("units", ["Hz"])
    if set(np.atleast_1d(units)) != {"Hz"}:
        raise ValueError(
            f"Selected frequencies in {measurement_set!r} must be expressed in Hz; received units={units!r}."
        )

    # --- Role targets ---
    group = check_data_group_roles(
        source,
        IMAGING_DATA_GROUP_ROLES,
        group_name=group_name,
        measurement_set=measurement_set,
    )

    # --- Sample axes ---
    # These shapes are metadata, so mismatches need no visibility I/O to find.
    sample_dims = ("time", "baseline_id", "frequency", "polarization")
    reference = source[group["correlated_data"]]
    for role in ("correlated_data", "weight", "flag"):
        array = source[group[role]]
        if set(array.dims) != set(sample_dims) or array.ndim != 4:
            raise ValueError(
                f"{measurement_set}: {role} must have dimensions {sample_dims}."
            )
        if dict(array.sizes) != dict(reference.sizes):
            raise ValueError(
                f"{measurement_set}: {role} shape differs from correlated_data."
            )
    uvw = source[group["uvw"]]
    if uvw.dims != ("time", "baseline_id", "uvw_label") or uvw.sizes["uvw_label"] != 3:
        raise ValueError(
            f"{measurement_set}: uvw must have dimensions (time, baseline_id, uvw_label) with three components."
        )
    for dim in ("time", "baseline_id"):
        if uvw.sizes[dim] != reference.sizes[dim]:
            raise ValueError(
                f"{measurement_set}: uvw {dim} extent differs from correlated_data."
            )

    # --- Numerical storage ---
    # Inspect dtypes only; finite-value predicates require loaded sample arrays.
    for role, kinds in (
        ("correlated_data", "c"),
        ("weight", "iuf"),
        ("flag", "biu"),
        ("uvw", "iuf"),
    ):
        if source[group[role]].dtype.kind not in kinds:
            raise TypeError(
                f"{measurement_set}: unsupported {role} dtype {source[group[role]].dtype}."
            )
    for dim in ("frequency", "polarization"):
        if dim not in source.coords or source[dim].dims != (dim,):
            raise ValueError(
                f"{measurement_set}: {dim} must be a one-dimensional coordinate."
            )

    # --- Channel assignment ---
    # Use the production nearest-channel rule, preserving averaging/shifted axes.
    image = config.get("image_params", {})
    if "frequency_coords" in image and makes_channel_images(config, mode=mode):
        from astroviper.processing_functions.imaging.config_check.common import (
            selected_frequency_mask,
        )
        from astroviper.processing_functions.imaging.utils.frequency_mapping import (
            calculate_frequency_boundaries,
            map_visibility_frequencies_to_image,
        )

        frequencies = np.asarray(source.frequency.values)
        selected = selected_frequency_mask(frequencies, image["frequency_coords"])
        if np.any(selected):
            boundaries = source.frequency.attrs.get("image_frequency_boundaries")
            if boundaries is None and len(image["frequency_coords"]) == 1:
                boundaries = calculate_frequency_boundaries(
                    image["frequency_coords"], frequencies
                )
            map_visibility_frequencies_to_image(
                frequencies[selected],
                image["frequency_coords"],
                frequency_boundaries=boundaries,
            )


def check_data_group_roles(
    source, roles, *, group_name, measurement_set, not_loaded=()
):
    """Require a data group to name the variables of ``roles`` and the source to hold them.

    Parameters
    ----------
    source : xarray.Dataset
        Lazy Measurement Set dataset; only its attributes and variable names
        are read.
    roles : sequence of str
        The data group roles to check.
    group_name : str
        The data group.
    measurement_set : str
        Dataset name included in failures.
    not_loaded : sequence of str, optional
        Those of ``roles`` whose variable is named but not loaded: the source
        need not hold it.

    Returns
    -------
    dict
        The data group, as the source registers it.
    """
    group = source.attrs.get("data_groups", {}).get(group_name)
    if group is None:
        raise KeyError(f"{measurement_set}: data group {group_name!r} is missing.")
    # A registered role is insufficient if its variable is absent on disk.
    for role in roles:
        if role not in group or (role not in not_loaded and group[role] not in source):
            raise KeyError(
                f"{measurement_set}: data group {group_name!r} lacks {role!r} or its variable."
            )
    return group


def check_data_groups_agree(data_groups, roles, *, group_name):
    """Require the measurement sets of a run to name the same variables.

    The node tasks get one role->variable mapping for all the measurement sets
    they read.

    Parameters
    ----------
    data_groups : mapping
        ``{measurement set name: data group}`` of the measurement sets that a
        task reads.
    roles : sequence of str
        The data group roles to compare; every other entry, such as the
        description and the date, may differ.
    group_name : str
        The data group, for the message.
    """
    for name, group in data_groups.items():
        first_name, first_group = next(iter(data_groups.items()))
        for role in roles:
            if group[role] != first_group[role]:
                raise ValueError(
                    f"{name}: data group {group_name!r} names {group[role]!r} as "
                    f"{role!r}, but that of {first_name} names {first_group[role]!r}. "
                    "Measurement sets imaged together must name the same variables."
                )


def check_point_spread_function_input(
    processing_set, image_frequencies, *, group_name, roles
):
    """Check the input of a point spread function run before its output is created.

    Every measurement set that a task reads must have ``roles`` in its data
    group, all of them naming the same variables, and every image channel must
    have data. A measurement set without a channel in the image is not read,
    and not checked. The correlated data are not loaded, so only their role is
    checked.

    Parameters
    ----------
    processing_set : xarray.DataTree or mapping
        Lazy input measurement sets; only coordinates, attributes and variable
        names are read.
    image_frequencies : array-like
        Frequencies of all image channels in Hz.
    group_name : str
        The data group.
    roles : sequence of str
        The data group roles that the node tasks use.
    """
    from graphviper.graph_tools.coordinate_utils import map_to_nearest_coordinate

    image_frequencies = np.asarray(image_frequencies)
    has_data = np.zeros(image_frequencies.size, dtype=bool)
    data_groups = {}
    for name, child in processing_set.items():
        # The mapping by which the graph selects each task's data.
        image_channels = map_to_nearest_coordinate(
            child.frequency.values, image_frequencies
        )
        image_channels = image_channels[image_channels >= 0]
        if not image_channels.size:
            continue
        has_data[image_channels] = True
        data_groups[name] = check_data_group_roles(
            child.dataset,
            roles,
            group_name=group_name,
            measurement_set=name,
            not_loaded=("correlated_data",),
        )
    check_selected_samples(data_groups)
    check_data_groups_agree(data_groups, roles, group_name=group_name)
    if not np.all(has_data):
        channels = np.flatnonzero(~has_data)
        raise ValueError(
            "No measurement set has data for the image channels "
            f"{channels.tolist()}, at {image_frequencies[channels].tolist()} Hz."
        )


# ========================================================================
# Selected visibility data predicates: require loaded sample arrays
# ========================================================================


def check_selected_fields(fields, *, mode):
    """Reject a multi-field selection before reading sample arrays.

    Parameters
    ----------
    fields : sequence of str
        Distinct selected field identifiers from source metadata.
    mode : ImagingMode
        Workflow whose single-field restriction applies.
    """
    mode.require_supported()
    if mode.field_layout == "single_field" and len(fields) > 1:
        raise ValueError(
            "Single-field imaging selected multiple fields: "
            f"{name_at_most_three(sorted(fields))}."
        )


def absent_visibility_rows(weights, uvw, *, time_centroid=None):
    """Identify padding without modifying the supplied arrays.

    Parameters
    ----------
    weights : numpy.ndarray
        Statistical weights with axes (time, baseline, frequency, polarization).
    uvw : numpy.ndarray
        UVW coordinates with axes (time, baseline, uvw_label).
    time_centroid : numpy.ndarray or None, optional
        Per-row time markers. Without them, no rows are classified as padding.

    Returns
    -------
    numpy.ndarray of bool
        Padding mask with shape (time, baseline).

    Notes
    -----
    Missing time and UVW markers must agree with non-contributing weights.
    XRADIO padding weights may be zero or NaN after sigma-to-weight conversion;
    positive, negative, or infinite weights must not hide corrupt observations.
    """
    if time_centroid is None:
        return np.zeros(weights.shape[:2], dtype=bool)
    return (
        ~np.isfinite(time_centroid)
        & np.isnan(uvw).all(axis=-1)
        & ((weights == 0) | np.isnan(weights)).all(axis=(2, 3))
    )


def check_statistical_weights(weights, active, *, context):
    """Require finite, non-negative statistical weights for active samples.

    Parameters
    ----------
    weights : numpy.ndarray
        Statistical sample weights.
    active : numpy.ndarray of bool
        Broadcast-compatible mask selecting non-absent, unflagged samples.
    context : mapping
        Selection identifiers included in failures.
    """
    if np.any((~np.isfinite(weights) | (weights < 0)) & active):
        details = "; ".join(f"{name}={value!r}" for name, value in context.items())
        raise ValueError(
            "Spectral-design preflight: unflagged weights must be finite and non-negative; "
            f"{details}, usable/distinct/rank/condition=unavailable."
        )


def check_visibility_uvw(uvw, *, measurement_set):
    """Reject invalid UVW after known absent rows have been excluded.

    Parameters
    ----------
    uvw : numpy.ndarray
        Selected UVW coordinates after removing known absent rows.
    measurement_set : str
        Source identifier included in failures.
    """
    if not np.all(np.isfinite(uvw)):
        raise ValueError(
            f"Spectral-design preflight: non-finite UVW coordinates in {measurement_set!r}."
        )


def check_effective_weights(weights, active, *, context):
    """Check computed imaging weights before accumulating spectral constraints.

    Parameters
    ----------
    weights : numpy.ndarray
        Computed effective imaging weights.
    active : numpy.ndarray of bool
        Broadcast-compatible mask selecting samples to validate.
    context : mapping
        Measurement Set, channel_selection, and polarization identifiers for
        failures.
    """
    if np.any((~np.isfinite(weights) | (weights < 0)) & active):
        raise ValueError(
            "Spectral-design preflight: negative or non-finite effective imaging weights "
            f"in {context['measurement_set']!r}; channel_selection={context['channel_selection']}, "
            f"polarization={context['polarization']}."
        )


def name_at_most_three(names):
    """``names``, a list of str, as the text of a message: a mosaic has hundreds of fields.

    Returns
    -------
    str
        For example ``"['a', 'b', 'c'] and 7 others"``.
    """
    text = str(list(names[:3]))
    return text if len(names) <= 3 else f"{text} and {len(names) - 3} others"


def check_image_channels_have_data(data_frequencies, image_frequencies):
    """Require data for each channel of a cube.

    Parameters
    ----------
    data_frequencies : list of numpy.ndarray
        Channel frequencies of each Measurement Set, in Hz.
    image_frequencies : array_like
        Channel frequencies of the image, in Hz.

    Raises
    ------
    ValueError
        If no channel of the data belongs to a channel of the image. The text names the
        first of these channels and the band of the data.
    """
    from graphviper.graph_tools.coordinate_utils import map_to_nearest_coordinate

    image_frequencies = np.atleast_1d(np.asarray(image_frequencies, dtype=np.float64))
    has_data = np.zeros(image_frequencies.size, dtype=bool)
    for frequencies in data_frequencies:
        channel = map_to_nearest_coordinate(np.asarray(frequencies), image_frequencies)
        has_data[channel[channel >= 0]] = True
    if has_data.all():
        return
    empty = image_frequencies[~has_data]
    of_data = np.concatenate([np.ravel(values) for values in data_frequencies])
    nearest = of_data[np.argmin(np.abs(of_data - empty[0]))]
    names = " and ".join(
        [", ".join(f"{value / 1e9:.9g}" for value in empty[:3])]
        + ([f"{empty.size - 3} others"] if empty.size > 3 else [])
    )
    raise ValueError(
        f"No data for {empty.size} of {has_data.size} image channels, at {names} GHz. The "
        f"data have {of_data.min() / 1e9:.9g} to {of_data.max() / 1e9:.9g} GHz, and the "
        f"channel nearest to the first of these is at {nearest / 1e9:.9g} GHz. "
        "image_params['frequency_coords'] is in Hz, and channels without data must be left "
        "out of it."
    )


def warn_of_image_channels_beside_the_data(sampling):
    """Warn once of the channels of a cube that lie beside the data that belong to them.

    Parameters
    ----------
    sampling : list of dict
        For each image channel the result of :func:`check_spectral_sampling`.
    """
    import toolviper.utils.logger as logger

    frequency, lowest, highest = np.transpose(
        [
            (of_channel["reference_frequency"], *of_channel["frequency_range_hz"])
            for of_channel in sampling
        ]
    )
    # The rounding of a frequency does not count.
    margin = 1e-9 * frequency
    beside = (frequency < lowest - margin) | (frequency > highest + margin)
    if beside.any():
        first = np.argmax(beside)
        logger.warning(
            f"{beside.sum()} of {beside.size} image channels lie beside the channels of "
            f"the data that belong to them. The first is at {frequency[first] / 1e9:.9g} "
            f"GHz, and its data have {lowest[first] / 1e9:.9g} to "
            f"{highest[first] / 1e9:.9g} GHz."
        )


def check_selected_samples(samples):
    """Require selected samples before constructing spectral diagnostics.

    Parameters
    ----------
    samples : sequence
        Selected channel/sample records; an empty selection is rejected.
    """
    if not samples:
        raise ValueError(
            "Spectral-design preflight: no source channels match the requested frequency selection."
        )


# ========================================================================
# Spectral sampling and numerical diagnostics
# ========================================================================


def check_spectral_sampling(
    frequencies,
    effective_weights,
    *,
    n_taylor_terms,
    reference_frequency,
    precision="float64",
    context=None,
    warn_reference_frequency=True,
):
    """Check the weighted Taylor design and return reproducible diagnostics.

    Parameters
    ----------
    frequencies, effective_weights : array-like
        Selected frequencies in Hz and nonnegative relative sample weights.
        Metadata-only preflight supplies unit weights: flags and actual imaging
        weights are not known at that stage. Callers with prepared weights may
        supply them directly. Repeated frequencies add weight, not independent
        Taylor constraints. Neither input is modified.
    n_taylor_terms : int
        Number of Taylor terms required by the model.
    reference_frequency : float
        Reference frequency in Hz.
    precision : {"float32", "float64"}
        Requested image precision, recorded as context. Numerical rank is
        assessed in float64, independently of the image storage precision.
    context : mapping, optional
        Field, spectral-window, channel-selection, and polarization identifiers.
    warn_reference_frequency : bool, optional
        Warn of a reference frequency outside of the samples. A channel of a cube has no
        expansion, and its caller warns once for all channels.

    Returns
    -------
    dict
        Channel counts, numerical rank, singular values, frequency range, and
        explicitly named 2-norm spectral-design condition number and reciprocal,
        plus order-zero noise amplification relative to a constant-only fit.
        Rank singular values and their tolerance describe the column-normalized
        distinct-frequency design. Condition numbers describe the original
        Taylor basis and are diagnostic, not rejection thresholds.

    Raises
    ------
    ValueError
        If metadata, weights, or the weighted design are invalid.
    """
    import toolviper.utils.logger as logger

    from astroviper.processing_functions.imaging.config_check.spectral import (
        make_weighted_taylor_design,
        prepare_spectral_samples,
    )

    # ========================================================================
    # 1. Diagnostic context and selected-data sanity
    # ========================================================================

    # --- Diagnostic context ---
    # Keep the same identifying information on successful and failed checks.
    diagnostics = {
        "field": None,
        "spectral_window": None,
        "channel_selection": None,
        "polarization": None,
        **(context or {}),
        "n_taylor_terms": n_taylor_terms,
        "reference_frequency": reference_frequency,
        "usable_channel_count": 0,
        "distinct_frequency_count": 0,
        "spectral_design_rank": None,
        "spectral_design_condition_number": None,
        "spectral_design_reciprocal_condition_number": None,
    }

    def fail(reason):
        raise ValueError(f"Spectral-design preflight: {reason}; {diagnostics}")

    # --- Frequency and weight metadata ---
    # Rank is meaningful only for finite, positive frequencies and valid weights.
    try:
        frequencies, weights, reference_value, usable = prepare_spectral_samples(
            frequencies,
            effective_weights,
            n_taylor_terms=n_taylor_terms,
            reference_frequency=reference_frequency,
            precision=precision,
        )
    except (TypeError, ValueError) as error:
        fail(str(error))
    diagnostics["reference_frequency"] = reference_value
    diagnostics["n_taylor_terms"] = int(n_taylor_terms)

    # ========================================================================
    # 2. Independent frequency constraints and numerical rank
    # ========================================================================

    # --- Independent usable samples ---
    # Zero-weight channels contribute neither constraints nor frequency support.
    usable_frequencies = frequencies[usable]
    diagnostics["usable_channel_count"] = int(usable.sum())
    diagnostics["distinct_frequency_count"] = int(np.unique(usable_frequencies).size)
    if not np.any(usable):
        fail("no selected channel has positive effective imaging weight")
    diagnostics["frequency_range_hz"] = [
        float(usable_frequencies.min()),
        float(usable_frequencies.max()),
    ]

    # --- Enough independent frequency constraints ---
    # A degree-(p-1) polynomial needs at least p distinct frequency constraints.
    # Repeating a frequency cannot remove an exact null direction. Reject an
    # underdetermined request rather than changing its Taylor order or basis.
    if diagnostics["distinct_frequency_count"] < n_taylor_terms:
        fail("fewer distinct positive-weight frequencies than requested Taylor terms")

    # --- Distinct-frequency design ---
    # Combine weights only for rank assessment. Equal-frequency rows are
    # proportional, and replacing them by one row with their summed weight
    # preserves A.T @ A. Repeating the complete input therefore leaves both
    # the normalized design and its rank tolerance unchanged.
    unique_frequencies, inverse = np.unique(usable_frequencies, return_inverse=True)
    usable_weights = weights[usable].astype(np.float64)
    usable_weights = usable_weights / usable_weights.max()
    combined_weights = np.zeros(unique_frequencies.size, dtype=np.float64)
    np.add.at(combined_weights, inverse, usable_weights)
    try:
        rank_design, _, _ = make_weighted_taylor_design(
            unique_frequencies,
            combined_weights,
            n_taylor_terms=n_taylor_terms,
            reference_frequency=reference_value,
        )
    except ValueError as error:
        fail(str(error))

    # --- Column normalization ---
    # A_ik = sqrt(q_i) * x_i**k maps physical coefficients c to observations.
    # With D_kk = ||A_:k||_2 and B = A D^-1, Ac = Bz for z = Dc. Nonzero
    # column scaling preserves rank while separating polynomial dependence from
    # the naturally different magnitudes of intensity, slope, and curvature.
    # Scaling by each column's maximum first keeps its norm representable.
    column_maximum = np.max(np.abs(rank_design), axis=0)
    if np.any(column_maximum == 0):
        fail("a Taylor design column has no representable frequency constraint")
    scaled_design = rank_design / column_maximum
    scaled_design /= np.linalg.norm(scaled_design, axis=0)
    rank_singular_values = np.linalg.svd(scaled_design, compute_uv=False)

    # --- Numerical resolution of the diagnostic ---
    # For B = U Sigma V.T, subtracting sigma_min * u_min * v_min.T removes
    # its weakest direction. Thus sigma_min is the spectral-norm distance to
    # loss of full column rank. Compare it with max(M, p) * eps64 * ||B||_2,
    # where M is the number of distinct frequencies and p the Taylor count.
    # This conventional SVD rank tolerance accounts approximately for roundoff
    # in the float64 diagnostic. The dimension factor is a numerical convention,
    # not a derived uncertainty bound for the imaging pipeline. Image precision,
    # visibility noise, flags, weighting, and spatial PSFs require their own
    # diagnostics; passing this check does not certify coefficient accuracy.
    tolerance = (
        max(scaled_design.shape) * np.finfo(np.float64).eps * rank_singular_values[0]
    )
    rank = int(np.count_nonzero(rank_singular_values > tolerance))
    diagnostics.update(
        spectral_design_rank=rank,
        spectral_design_rank_singular_values=rank_singular_values.tolist(),
        spectral_design_rank_tolerance=float(tolerance),
        spectral_design_rank_precision="float64",
        spectral_design_rank_scaling="unit_column_norm",
        working_precision=np.dtype(precision).name,
    )
    if rank != n_taylor_terms:
        fail("the column-normalized Taylor design is numerically rank deficient")

    # --- Conditioning in the physical Taylor basis ---
    # Retain every original sample for noise propagation: grouping repeated
    # frequencies for rank must not change the assumed independent noise model.
    try:
        design, normalized_weights, sqrt_weights = make_weighted_taylor_design(
            usable_frequencies,
            weights[usable],
            n_taylor_terms=n_taylor_terms,
            reference_frequency=reference_value,
        )
    except ValueError as error:
        fail(str(error))
    singular_values = np.linalg.svd(design, compute_uv=False)
    reciprocal_condition = float(singular_values[-1] / singular_values[0])
    diagnostics.update(
        spectral_design_singular_values=singular_values.tolist(),
        spectral_design_reciprocal_condition_number=reciprocal_condition,
        spectral_design_condition_number=(
            1.0 / reciprocal_condition if reciprocal_condition else None
        ),
    )

    # ========================================================================
    # 3. Noise amplification and reference placement
    # ========================================================================

    # --- Order-zero noise amplification ---
    # A small singular value may describe slope or curvature with little effect
    # on intensity at the reference frequency. Target c_0 instead of bounding
    # the error of the entire coefficient vector by 1 / sigma_min.
    # With A_ik = sqrt(q_i) * x_i**k, the first pseudoinverse row h gives
    # delta_c_0 = h @ delta_b. For independent, equal-noise unweighted channels
    # (standard deviation sigma), delta_b_i = sqrt(q_i) * noise_i, so
    # Var(c_0) = sigma**2 * sum(q_i * h_i**2).
    # A constant-only fit has Var(reference) = sigma**2 * sum(q_i**2) / W**2,
    # where W = sum(q_i). Their standard-deviation ratio is therefore
    # G_0 = W * sqrt(sum(q_i * h_i**2)) / sqrt(sum(q_i**2)).
    # Absolute flux and noise cancel. Compute h from the thin SVD, avoiding
    # normal equations, which square the condition number.
    # Solve in normalized coefficient coordinates and transform back: since
    # A = B D, A^+ = D^-1 B^+. This preserves the original coefficient/noise
    # meaning while avoiding division by raw tiny higher-order columns.
    sample_maximum = np.max(np.abs(design), axis=0)
    normalized_design = design / sample_maximum
    sample_norm = np.linalg.norm(normalized_design, axis=0)
    normalized_design /= sample_norm
    left_vectors, scaled_values, right_vectors_transposed = np.linalg.svd(
        normalized_design, full_matrices=False
    )
    order_zero_row = (
        (right_vectors_transposed[:, 0] / scaled_values) @ left_vectors.T
    ) / (sample_maximum[0] * sample_norm[0])
    noise_amplification = float(
        normalized_weights.sum()
        * np.linalg.norm(order_zero_row * sqrt_weights)
        / np.linalg.norm(normalized_weights)
    )
    # Three is an explicit noise-amplification policy motivated by a 3-sigma
    # residual target, not a derived equivalence to CLEAN stopping depth. Warn
    # rather than reject: unequal channel noise, correlations, model bias, and
    # spatial imaging effects are not represented by this spectral diagnostic.
    noise_amplification_limit = 3.0
    diagnostics.update(
        taylor_zero_noise_amplification=noise_amplification,
        taylor_zero_noise_amplification_limit=noise_amplification_limit,
    )
    if noise_amplification > noise_amplification_limit:
        logger.warning(
            f"Taylor order-zero noise amplification exceeds {noise_amplification_limit}: {diagnostics}",
        )

    # --- Reference-frequency placement ---
    # Outside the usable frequency hull the Taylor model is extrapolating.
    if warn_reference_frequency and (
        reference_value < usable_frequencies.min()
        or reference_value > usable_frequencies.max()
    ):
        logger.warning(
            f"Reference frequency is outside the usable frequency range: {diagnostics}",
        )

    return diagnostics


# ========================================================================
# Shared Taylor-basis and reference-frequency helpers
# ========================================================================


def check_continuum_basis(image_params):
    """Require the common Taylor order and reference frequency for map helpers.

    Parameters
    ----------
    image_params : mapping
        Continuum geometry with required n_taylor_terms and reference_frequency
        in Hz.

    Raises
    ------
    KeyError
        A required Taylor count or reference frequency is absent.
    TypeError, ValueError
        The supplied configuration violates the continuum basis rules.
    """
    from astroviper.processing_functions.imaging.config_check.common import (
        CONTINUUM_SINGLE_FIELD,
    )

    require_mapping("image_params", image_params)
    check_residual_update({"image_params": image_params}, mode=CONTINUUM_SINGLE_FIELD)
    for name in ("n_taylor_terms", "reference_frequency"):
        if name not in image_params:
            raise KeyError(f"image_params must contain {name!r}.")


def check_reference_frequency(value, *, allow_one_element=False):
    """Check the reference frequency of the Taylor expansion.

    Parameters
    ----------
    value : float or array-like
        Finite positive scalar reference frequency in Hz.
    allow_one_element : bool, optional
        Also accept an array with one element.
    """
    values = value
    if allow_one_element:
        values = np.asarray(value)
        if values.size == 1:
            values = values.reshape(())
    try:
        require_finite_real("reference_frequency", values, positive=True, scalar=True)
    except (ValueError, TypeError) as error:
        if allow_one_element:
            raise ValueError(
                "The reference frequency must be scalar, finite and positive."
            ) from error
        raise


def check_weight_density_method(params):
    """Require a density-based method for density gridding and degridding.

    Parameters
    ----------
    params : mapping
        Imaging weights configuration selecting Briggs or uniform weighting.

    Notes
    -----
    Natural weighting has no density grid. Absolute Briggs weighting uses a
    different recipe; these continuum helpers implement Briggs and uniform only.
    General weighting validation remains in ``check_residual_update``.
    """
    require_mapping("imaging_weights_params", params)
    weighting = params.get("weighting", "natural")
    if weighting not in ("briggs", "uniform"):
        raise ValueError(
            "Weight-density operations require Briggs or uniform weighting; natural and briggs_abs are not supported."
        )


# ========================================================================
# Geometry heuristic arguments
# ========================================================================


def check_pixels_per_beam(value):
    """Require finite, positive sampling across the fitted minor beam axis.

    Parameters
    ----------
    value : float
        Finite positive number of image pixels across the minor beam axis.
    """
    require_finite_real("pixels_per_beam", value, positive=True, scalar=True)


def check_beam_level(value, *, name="level"):
    """A beam boundary must lie strictly between zero and peak power.

    Parameters
    ----------
    value : float
        Finite scalar fractional beam power strictly between zero and one.
    name : str, optional
        Parameter label included in errors.
    """
    level = require_finite_real(name, value, scalar=True)
    if not 0 < level < 1:
        raise ValueError(f"{name} must lie in (0, 1).")


def check_telescope_prescription(telescope, *, default_robust=False):
    """Require a supported prescription after observatory metadata is interpreted.

    Parameters
    ----------
    telescope : str
        Interpreted telescope identifier: ALMA/ACA/VLA/EVLA/NGVLA for beams, or
        alma/aca/vla for default robustness.
    default_robust : bool, optional
        Check availability of a default robustness prescription instead of a
        beam model.

    Notes
    -----
    ngVLA has a beam model but no pipeline robustness prescription. Do not
    silently substitute another telescope's robustness.
    """
    if default_robust:
        if telescope not in ("alma", "aca", "vla"):
            raise ValueError(
                f"no default robust for telescope {telescope!r}; pass robust explicitly"
            )
    elif telescope not in ("ALMA", "ACA", "VLA", "EVLA", "NGVLA"):
        raise ValueError(
            f"no primary beam model for telescope {telescope!r}; expected ALMA, "
            "ACA, VLA, EVLA or ngVLA"
        )


def check_delphi_parameters(config):
    """Check supplied Delphi controls before metadata access or its PSF pass.

    Parameters
    ----------
    config : mapping
        Supplied pixels_per_beam, n_sigma, image-edge beam limit, weighting, and
        optional robustness. Derived geometry is validated later.

    Notes
    -----
    Image geometry and cycle thresholds are derived later and must be checked
    as a new imaging configuration. This check never resolves defaults.
    """
    require_mapping("config", config)

    # --- Sampling and stopping policy ---
    # Both controls are positive physical multipliers, not zero sentinels.
    if "pixels_per_beam" in config:
        check_pixels_per_beam(config["pixels_per_beam"])
    if "n_sigma" in config:
        require_finite_real("n_sigma", config["n_sigma"], positive=True, scalar=True)

    # --- Field-of-view boundary ---
    # A beam level strictly between zero and its peak defines a finite radius.
    if "image_edge_primary_beam_limit" in config:
        check_beam_level(
            config["image_edge_primary_beam_limit"],
            name="image_edge_primary_beam_limit",
        )

    # --- Weighting recipe ---
    # Delphi derives missing Briggs robustness from the telescope metadata.
    if config.get("weighting", "briggs") not in ("natural", "uniform", "briggs"):
        raise ValueError("Delphi weighting must be natural, uniform, or briggs.")
    if config.get("robust") is not None:
        check_briggs_robust(config["robust"])
