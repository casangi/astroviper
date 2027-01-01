"""Checks of imaging with the beam models of the antennas, and the record of what was assumed."""

import os
from collections.abc import Mapping
from functools import cache

import numpy as np
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.beam_models import beam_model_kind
from astroviper.processing_functions.antenna_beams.jones_beams import (
    aperture_diameters,
    beam_model_effects,
    check_beam_model_map,
    check_receptors,
    pack_beam_models,
    resolve_beam_params,
    sample_jones,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    direction_offset,
    sin_project,
    tangent_plane_uvw,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.config_check.common import (
    CUBE_SINGLE_FIELD,
    require_integer,
    require_mapping,
)
from astroviper.processing_functions.imaging.config_check.gridding import check_gridder
from astroviper.processing_functions.imaging.config_check.mosaic import (
    channels_with_data,
    find_times_that_reach_image,
)
from astroviper.processing_functions.imaging.config_check.predicates import (
    check_primary_beam_limit,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    LARGEST_CHANNEL_WIDTH,
    get_frequency_map,
)
from astroviper.processing_functions.imaging.utils.taylor_planes import (
    TAYLOR_VARIABLES,
    WIDE_FIELD_TAYLOR_VARIABLE,
)
from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
    uv_grid_of_image,
    wavelengths_on_uv_grid,
)
from astroviper.processing_functions.visibility_prediction.data_effects import (
    effects_of_geometry,
    resolve_data_effects,
)
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    image_reference_direction,
)
from astroviper.utils.polarization_labels import polarization_basis

# Phase, in turns, that a gridder without the w term may leave out at the farthest pixel
# of the sky model. At the place of a source, 0.06 turns cost nothing. With 0.11 the
# cycles are slow and the model keeps false components, with 0.24 the cycles diverge.
W_PHASE_WARNING = 0.07
W_PHASE_LIMIT = 0.16

# The sky model has no flux where PRIMARY_BEAM is smaller: there the cycles make false
# sources of the errors of the image and of its noise, which grow without an end.
SMALLEST_PRIMARY_BEAM_LIMIT = 5e-3
# With a gridder that applies a beam PRIMARY_BEAM is 3.2e-3 where no beam reaches, the root
# of the 1e-5 that the weight matrix has on its diagonal.
_SMALLEST_LIMIT_OF_A_GRIDDER_WITH_BEAM = 6e-3

# Distance of the horizon from the centre of an image, in direction cosines (rad).
_HORIZON = 1.0

# Largest distance of the centre of the image from the phase centre, in cells.
_CENTER_TOLERANCE = 0.01

# An antenna that observes while it moves goes less far in an integration, in units of
# wavelength / diameter.
_LONGEST_MOTION = 0.5

# What the continuum imagers without beam models can be asked for, with the defaults.
_CONTINUUM_DEFAULTS = {
    "mvc_model_update_approximation": "local_beam_moments",
    "weight_memory_mode": "in_place",
    "visibility_memory_mode": "recompute",
    "wideband_primary_beam_memory_mode": "recompute",
    "cache_directory": None,
    "clear_cache": True,
    "cycle_acceleration": "none",
}

# The round primary beam of a continuum image is given in image_params.
_ROUND_PRIMARY_BEAM = (
    "primary_beam_model",
    "list_dish_diameters",
    "list_blockage_diameters",
    "primary_beam_max_radius_1ghz",
    "primary_beam_ipower",
)

# The radius of a beam is calculated at frequencies with this step in their logarithm.
_FREQUENCY_STEP = 0.02

# Largest difference between the dish of a beam model and that of its antennas, as a part of
# the latter. Analytic models have an effective diameter, 11 % smaller for ALMA.
_DISH_TOLERANCE = 0.2

_VISIBILITY_PREDICTION_DEFAULTS = {
    "predict": None,
    "n_dft_pixels": None,
    "convolution_function_tolerance": 1e-4,
}
# Without n_dft_pixels the direct sum has at most this number of pixels, and at most this number
# of products of pixels and visibilities for a channel. For the VLASS, with 303,000 visibilities
# in a channel and images of 7200 x 7200 pixels, it then takes about as long as the degridder:
# measured 0.4 ns for a product with the fast kernel and 4 threads, 0.05 ns on a graphics card.
# For smaller images it takes longer, up to five times. It is the more accurate of the two.
_MOST_DFT_PIXELS, _MOST_DFT_PRODUCTS = 1_000_000, 3.1e11
# At the first tolerance the table of one pair of beam models has 1.6 GiB for the VLASS, near
# the limit MAX_TABLE_SIZE. Above the second a table with a few samples has no use.
_TOLERANCE_RANGE = (3e-5, 1e-2)

# Values of the weights that check_directions reads at once, about 14 B each.
_WEIGHTS_PER_BLOCK = 2**23


def resolve_imaging_beam_params(beam_params):
    """The beam parameters of the imager, with its defaults filled in.

    Parameters
    ----------
    beam_params : dict or None

    Returns
    -------
    dict
        A new dict, from
        :func:`~astroviper.processing_functions.antenna_beams.jones_beams.resolve_beam_params`.

    Raises
    ------
    ValueError
        For an unknown key or value.
    """
    return resolve_beam_params(
        {"beyond_valid_radius": "extrapolate", **(beam_params or {})}
    )


def describe_beam_models(beam_models):
    """Beam models for a record of the parameters of a run.

    Parameters
    ----------
    beam_models : list of str, dict or xarray.Dataset

    Returns
    -------
    list
        Paths and analytic dicts as they are. A dataset, which can be large, is its name:
        that of its group in the store, or the telescope and the type of the antenna.
    """
    return [
        _name_of_dataset(model) if isinstance(model, xr.Dataset) else model
        for model in beam_models
    ]


def most_visibilities(ps_xdt, image_channel=None, n_time=None):
    """The number of visibilities of the channel that has the most.

    A visibility is one time, baseline and channel of the data, with or without flags.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with all data of the channels. Only their sizes and
        the frequencies are read.
    image_channel : dict, optional
        ``{name: [n_frequency]}``, the channel of the image for each channel of the data, -1
        for none. ``None``: each frequency of the data is a channel of its own, as for a sky
        model with Taylor terms.
    n_time : dict, optional
        ``{name: [n_frequency]}``, the number of times that count for each channel of the
        data. ``None``: all.

    Returns
    -------
    int
    """
    numbers = {}
    for ms_name, ms_xdt in ps_xdt.items():
        channels = (
            ms_xdt.frequency.values if image_channel is None else image_channel[ms_name]
        )
        times = ms_xdt.sizes["time"] if n_time is None else n_time[ms_name]
        n_visibility = (
            np.broadcast_to(times, channels.shape) * ms_xdt.sizes["baseline_id"]
        )
        for channel, number in zip(
            channels.tolist(), n_visibility.tolist(), strict=True
        ):
            if image_channel is None or channel >= 0:
                numbers[channel] = numbers.get(channel, 0) + number
    return max(numbers.values(), default=0)


def resolve_visibility_prediction_params(
    visibility_prediction_params, antenna_responses, n_visibility=None
):
    """How the visibilities of the sky model are predicted, with the defaults filled in.

    Parameters
    ----------
    visibility_prediction_params : dict or None
    antenna_responses : dict
        ``{name: antenna response}`` from
        :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`.
        Of each are used ``mueller_selection``, ``circular_receptors``,
        ``beam_model_map`` and ``beam_models``. Empty if they are not known yet: then the
        degridder is taken to be possible.
    n_visibility : int, optional
        From :func:`most_visibilities`, for all data of a channel: the number of pixels in
        the direct sum must not depend on the division of the data into tasks.

    Returns
    -------
    dict
        A new dict with ``predict``, which is ``"gridded"`` or ``"dft"``,
        ``n_dft_pixels`` and ``convolution_function_tolerance``. ``n_dft_pixels`` is ``None``
        only if neither the user has given a number nor the caller ``n_visibility``.

    Raises
    ------
    TypeError, ValueError
        For an unknown key or a wrong value, and for ``"gridded"`` if there can be no
        table for the degridder because of ``mueller_selection``, or because a beam model
        of an antenna depends on the elevation.
    """
    name = "visibility_prediction_params"
    params = dict(_VISIBILITY_PREDICTION_DEFAULTS)
    if visibility_prediction_params is not None:
        params.update(require_mapping(name, visibility_prediction_params))
    unknown = set(params) - set(_VISIBILITY_PREDICTION_DEFAULTS)
    if unknown:
        raise ValueError(
            f"{name} has the unknown keys {sorted(unknown)}; allowed are "
            f"{list(_VISIBILITY_PREDICTION_DEFAULTS)}."
        )
    if params["predict"] not in (None, "dft", "gridded"):
        raise ValueError(
            f"{name}['predict'] must be 'dft', 'gridded' or None, got "
            f"{params['predict']!r}."
        )
    if params["n_dft_pixels"] is not None:
        require_integer(f"{name}['n_dft_pixels']", params["n_dft_pixels"])
    elif n_visibility is not None:
        params["n_dft_pixels"] = int(
            min(_MOST_DFT_PIXELS, _MOST_DFT_PRODUCTS // max(n_visibility, 1))
        )
    tolerance = params["convolution_function_tolerance"]
    smallest, largest = _TOLERANCE_RANGE
    if not isinstance(tolerance, float) or not smallest <= tolerance <= largest:
        raise ValueError(
            f"{name}['convolution_function_tolerance'] must be a float from {smallest} "
            f"to {largest}, got {tolerance!r}. A larger n_dft_pixels and predict='dft' "
            "make the prediction more accurate, too."
        )
    error = _error_without_table(antenna_responses)
    if error is not None and params["predict"] == "gridded":
        raise _error_of_request(error)
    if params["predict"] is None:
        params["predict"] = "gridded" if error is None else "dft"
    return params


def _error_without_table(antenna_responses):
    """The message that says why the degridder can have no table, or ``None``.

    Not the exception: this would hold the arrays of all callers until the next garbage
    collection.
    """
    from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
        elements_of_table,
    )

    for response in antenna_responses.values():
        try:
            elements_of_table(
                response["mueller_selection"],
                {"": response},
                "beam_params['mueller_selection']",
            )
        except ValueError as error:
            return str(error)
    return None


def prediction_params_of_tasks(visibility_prediction_params, measurement_equation):
    """``visibility_prediction_params`` with the number of pixels in the direct sum that the
    record has. A task cannot know it: it has a part of the data of a channel. A record
    without a number is that of a run whose direct sum predicts all pixels.

    Parameters
    ----------
    visibility_prediction_params : dict or None
        From the user.
    measurement_equation : dict
        The record of :func:`check_wide_field_data`.

    Returns
    -------
    dict
    """
    if "n_dft_pixels" not in measurement_equation:
        return {"predict": "dft"}
    return {
        **(visibility_prediction_params or {}),
        "n_dft_pixels": measurement_equation["n_dft_pixels"],
    }


def _error_of_request(error):
    return ValueError(
        "visibility_prediction_params['predict'] must be 'dft' or None, got 'gridded': the "
        f"degridder can have no table for the beam_models and beam_params. {error}"
    )


def check_wide_field_params(config):
    """Check ``beam_models`` and the parameters that belong to them.

    Parameters
    ----------
    config : mapping
        The parameters of a cube application, node task or processing function. Only
        supplied keys are checked. ``setup_products`` with ``antenna_responses`` take the
        place of ``beam_models``.

    Raises
    ------
    KeyError, TypeError, ValueError
    """
    beam_models = config.get("beam_models")
    prediction_params = config.get("visibility_prediction_params")
    antenna_responses = (config.get("setup_products") or {}).get("antenna_responses")
    if antenna_responses is not None:
        resolve_visibility_prediction_params(prediction_params, antenna_responses)
    if beam_models is None:
        given = [
            name
            for name in (
                "beam_params",
                "beam_model_map",
                "parallactic_angle_site",
                "data_effects",
                "sky_components",
            )
            if config.get(name) is not None
        ]
        if config.get("pointing", "pointing_table") != "pointing_table":
            given.append("pointing")
        if prediction_params is not None and antenna_responses is None:
            given.append("visibility_prediction_params")
        if given:
            raise ValueError(
                f"{' and '.join(given)} can only be used with beam_models."
            )
        return

    # --- Beam models ---
    if not isinstance(beam_models, list | tuple):
        raise TypeError(
            f"beam_models must be a list of beam models, got a {type(beam_models)}."
        )
    if not beam_models:
        raise ValueError("beam_models must have a beam model, got an empty list.")
    for model in beam_models:
        # Applications and node tasks take paths, too.
        if not isinstance(model, str):
            beam_model_kind(model)
    resolve_data_effects(config.get("data_effects"))

    # --- Primary beam ---
    if config.get("primary_beam_params") is not None:
        raise ValueError(
            "primary_beam_params must be None with beam_models, which give the primary "
            f"beam; got {config['primary_beam_params']}."
        )
    # That of a continuum image is an argument of its own.
    for name, limit in (
        (
            "cycle_control_params['primary_beam_limit']",
            (config.get("cycle_control_params") or {}).get("primary_beam_limit"),
        ),
        ("primary_beam_limit", config.get("primary_beam_limit")),
    ):
        if limit is None:
            continue
        check_primary_beam_limit(limit)
        smallest, owner, advice = SMALLEST_PRIMARY_BEAM_LIMIT, "beam_models", ""
        gridder = config.get("gridder", "anti_alias")
        if check_gridder(gridder).applies_beam:
            smallest = _SMALLEST_LIMIT_OF_A_GRIDDER_WITH_BEAM
            owner = f"gridder={gridder!r}"
            advice = (
                " With a round beam the gridder does not see sources beyond the first "
                "minimum of the beams: subtract them from the data before the imaging "
                "(sky_components)."
            )
        if limit < smallest:
            raise ValueError(
                f"{name} must be at least {smallest} with {owner}, got {limit}: where "
                f"the beams are weaker, the sky model gets false sources.{advice}"
            )

    # --- Frame of the image ---
    # A node task makes its image before it loads the data: it cannot take their frame.
    image_params = config.get("image_params", {})
    if "task_coords" in config and "direction_reference" not in image_params:
        raise KeyError(
            "With beam_models a node task needs image_params['direction_reference'], the "
            "frame of phase_direction, 'fk5' or 'icrs'."
        )

    # --- Size of the image ---
    if "image_size" in image_params and "cell_size" in image_params:
        cell_size = np.asarray(image_params["cell_size"])
        half_size = np.asarray(image_params["image_size"]) // 2
        farthest = float(np.linalg.norm(half_size * cell_size))
        if farthest >= _HORIZON:
            arcsec = np.abs(np.degrees(cell_size) * 3600.0)
            raise ValueError(
                f"The image reaches {farthest:.3g} rad from its centre, and the sky ends at "
                f"1. cell_size is in radians: {cell_size.tolist()} is {arcsec[0]:.3g} and "
                f"{arcsec[1]:.3g} arcsec."
            )

    # --- Mueller matrix ---
    if config.get("beam_params") is not None:
        require_mapping("beam_params", config["beam_params"])
    selection = resolve_imaging_beam_params(config.get("beam_params"))[
        "mueller_selection"
    ]
    selection_of_gridder = _selection_of_gridder(config)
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
        _check_own_elements("beam_params", selection, correlations)
        _check_own_elements(
            "gridding_kernel_params", selection_of_gridder, correlations
        )
    of_antennas = {}
    if "instrument_polarization_basis" in config:
        circular = config["instrument_polarization_basis"] == "circular"
        if selection_of_gridder is not None:
            from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
                elements_of_table,
            )

            receptors = {"circular_receptors": circular}
            elements_of_table(
                selection_of_gridder,
                {"": {**receptors, "beam_model_map": (), "beam_models": ()}},
                "gridding_kernel_params['mueller_selection']",
            )
        of_antennas[""] = {
            "mueller_selection": selection,
            "circular_receptors": circular,
            "beam_model_map": (),
            "beam_models": (),
        }
    resolve_visibility_prediction_params(prediction_params, of_antennas)


def _selection_of_gridder(config):
    """The elements of the Mueller matrix in the table of the gridder, or ``None`` if its
    table has none."""
    recipe = config.get("gridding_kernel_params")
    gridder = check_gridder(config.get("gridder", "anti_alias"))
    if "a_term" not in gridder.gcf_terms or not isinstance(recipe, Mapping):
        return None
    return recipe.get("mueller_selection")


def _check_own_elements(name, selection, correlations):
    """Refuse elements of the Mueller matrix without those that take each correlation to
    itself: without them it does not hold the flux that it measures."""
    needed = [0, 15] if len(correlations) == 2 else [0, 5, 10, 15]
    if selection is not None and not np.isin(needed, selection).all():
        raise ValueError(
            f"{name}['mueller_selection'] must have the elements {needed}, the response "
            f"of {', '.join(correlations)} to themselves, got "
            f"{np.asarray(selection).tolist()}."
        )


def check_wide_field_continuum_params(config, imager=None):
    """Check what a continuum image with ``beam_models`` can be asked for.

    :func:`check_wide_field_params` checks what is the same for a cube.

    Parameters
    ----------
    config : mapping
        The parameters of a continuum application, node task or processing function. Only
        supplied keys are checked.
    imager : type, optional
        The registered imager of ``config``.

    Raises
    ------
    ValueError
    """
    image_params = config.get("image_params", {})
    has_beam_models = config.get("beam_models") is not None
    if imager is not None and "beam_models" not in config:
        # A residual update gets the responses of the antennas.
        has_beam_models = imager.uses_beam_models
    elif imager is not None and imager.uses_beam_models != has_beam_models:
        raise ValueError(
            f"The imager {imager.name!r} "
            + (
                "cannot be used with beam_models."
                if has_beam_models
                else "needs beam_models, got None."
            )
        )
    if not has_beam_models:
        taylor_variable = image_params.get("taylor_variable", "frequency")
        if taylor_variable != "frequency":
            raise ValueError(
                "image_params['taylor_variable'] must be 'frequency' without "
                f"beam_models, got {taylor_variable!r}."
            )
        return
    taylor_variable = image_params.get("taylor_variable", WIDE_FIELD_TAYLOR_VARIABLE)
    if taylor_variable not in TAYLOR_VARIABLES:
        raise ValueError(
            f"image_params['taylor_variable'] must be one of {TAYLOR_VARIABLES}, got "
            f"{taylor_variable!r}."
        )
    options = {**config, **(config.get("imager_params") or {})}
    for name, default in _CONTINUUM_DEFAULTS.items():
        if options.get(name, default) != default:
            raise ValueError(
                f"{name} must be {default!r} with beam_models, got {options[name]!r}."
            )
    given = [name for name in _ROUND_PRIMARY_BEAM if image_params.get(name) is not None]
    if given:
        raise ValueError(
            f"image_params must not have {given} with beam_models, which give the "
            "primary beam."
        )


def check_image_channel_width(ps_xdt, img_xds):
    """Check that the image channels of a continuum image are narrow enough.

    The beams that the matrices of the weights have are those at one frequency for each
    image channel. The visibilities of the sky model have the beams of each channel.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with the channels that the image uses.
    img_xds : xarray.Dataset
        The image. Its ``frequency`` is read.

    Raises
    ------
    ValueError
        If the data of an image channel cover more than 6.5 % of its frequency.
    """
    frequencies = img_xds.frequency.values
    lowest, highest = np.full(len(frequencies), np.inf), np.zeros(len(frequencies))
    for ms_xdt in ps_xdt.values():
        image_channel = get_frequency_map(img_xds, ms_xdt)
        np.minimum.at(lowest, image_channel, ms_xdt.frequency.values)
        np.maximum.at(highest, image_channel, ms_xdt.frequency.values)
    width = np.maximum(highest - lowest, 0.0) / frequencies
    widest = np.argmax(width)
    if width[widest] > LARGEST_CHANNEL_WIDTH:
        raise ValueError(
            f"The data of the image channel at {frequencies[widest]:.6g} Hz cover "
            f"{width[widest]:.3g} of its frequency. With beam_models an image channel can "
            f"be at most {LARGEST_CHANNEL_WIDTH} of its frequency wide: "
            "image_params['frequency_coords'] must be from make_frequency_groups."
        )


def warning_of_beam_ends(n_pixel, ends, frequency):
    """The warning of a continuum image that has fewer good Taylor terms where beams end.

    Parameters
    ----------
    n_pixel : int
        The number of pixels with fewer terms.
    ends : dict
        ``{number: radius}`` of the beam models that end, in rad at 1 GHz.
    frequency : float, Hz
        The radii of the text are those at this frequency.

    Returns
    -------
    str
    """
    to_arcmin = np.degrees(60.0) * 1e9 / frequency
    models = ", ".join(
        f"number {number} at {radius * to_arcmin:.3g} arcmin"
        for number, radius in ends.items()
    )
    return (
        f"In {n_pixel} pixels not all channels see the sky, because beam models end: "
        f"{models} from the pointing at {frequency / 1e9:.4g} GHz. There the spectrum of a "
        "source is not reliable, and N_TAYLOR_TERMS is smaller. The beam goes on with "
        "beam_params={'beyond_valid_radius': 'extrapolate'}, that of an analytic model "
        "with a larger max_rad_1GHz."
    )


def observation_geometry(ms_name, ms_xdt, image_frame):
    """The ``observation_geometry_xds`` of a Measurement Set.

    Parameters
    ----------
    ms_name : str
        For the messages.
    ms_xdt : xarray.DataTree
    image_frame : str
        Frame of the reference direction of the image.

    Returns
    -------
    xarray.Dataset

    Raises
    ------
    KeyError
        If the Measurement Set does not have it.
    ValueError
        If its directions are in another frame.
    """
    if "observation_geometry_xds" not in ms_xdt.children:
        raise KeyError(
            f"The Measurement Set {ms_name!r} has no observation_geometry_xds, which "
            "beam_models need: call add_observation_geometry "
            "(astroviper.processing_functions.coordinates.observation_geometry) first."
        )
    geometry_xds = ms_xdt["observation_geometry_xds"].dataset
    if geometry_xds.attrs["frame"] != image_frame:
        raise ValueError(
            f"The directions of the Measurement Set {ms_name!r} must be in the frame of "
            f"the image, {image_frame!r}, got {geometry_xds.attrs['frame']!r}."
        )
    return geometry_xds


def observation_geometries(ps_xdt, img_xds, one_phase_center=True):
    """The ``observation_geometry_xds`` of all Measurement Sets of an image.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}``.
    img_xds : xarray.Dataset
        The image. Its coordinates and its reference direction are read.
    one_phase_center : bool, optional
        True (default): all data must have one phase centre, that of the image. The
        gridders and the setup of one field need this.

    Returns
    -------
    dict of xarray.Dataset
        By the name of the Measurement Set.

    Raises
    ------
    KeyError
        If a Measurement Set has no ``observation_geometry_xds``.
    ValueError
        If the image has no reference direction or one in another frame than the data, and,
        with ``one_phase_center``, if there is more than one phase centre or it is not the
        centre of the image.
    """
    reference = image_reference_direction(img_xds)
    if reference is None:
        raise ValueError(
            "beam_models need an image with a reference direction "
            "(coordinate_system_info)."
        )
    geometry = {
        ms_name: observation_geometry(ms_name, ms_xdt, reference[1])
        for ms_name, ms_xdt in ps_xdt.items()
    }
    if one_phase_center:
        _check_phase_center(geometry.values(), img_xds, reference)
    return geometry


def check_directions(ps_xdt, ms_data_group_in_name, reaches_image=None):
    """Tell of the data of antennas without a direction, to which the imager gives no weight.

    Where nothing is known of the direction of an antenna
    (:func:`~astroviper.processing_functions.coordinates.observation_geometry.calculate_observation_geometry`),
    its beam is not known either. One warning names the antennas, the times and the part
    of the weight. Flagged data do not count. The weights and the flags are read only if a
    direction is missing, in blocks of times.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}``, which can be lazy, with the channels that the
        image uses, and with ``antenna_xds`` and ``observation_geometry_xds``.
    ms_data_group_in_name : str
    reaches_image : dict of xarray.DataArray, optional
        For a mosaic, from
        :func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`:
        the integrations whose beams do not reach the image do not count.

    Raises
    ------
    ValueError
        If more than half of the weight belongs to antennas without a direction.
    """
    used_times, is_complete = {}, True
    for ms_name, ms_xdt in ps_xdt.items():
        antennas = np.unique(baseline_antennas(ms_xdt))
        pointing = ms_xdt["observation_geometry_xds"].POINTING_RA_DEC.values
        has_direction = np.isfinite(pointing[:, antennas]).all(axis=-1)
        used = np.ones(len(pointing), dtype=bool)
        if reaches_image is not None:
            # If no antenna has a direction, it is not known what the beams reach.
            used = reaches_image[ms_name].values.any(axis=1) | ~has_direction.any(
                axis=1
            )
        used_times[ms_name] = np.flatnonzero(used)
        is_complete &= bool(has_direction[used].all())
    if is_complete:
        return

    total, lost, times, names = 0.0, 0.0, [], set()
    for ms_name, ms_xdt in ps_xdt.items():
        pointing = ms_xdt["observation_geometry_xds"].POINTING_RA_DEC
        without_direction = ~np.isfinite(pointing.values).all(axis=-1)
        antennas = np.stack(baseline_antennas(ms_xdt))
        data_group = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
        for block, weight in _weight_of_baselines(
            ms_xdt, data_group, used_times[ms_name]
        ):
            total += float(weight.sum())
            # Of the first and of the second antenna, [n_time, 2, n_baseline]
            lacks = without_direction[block][:, antennas]
            weight *= lacks.any(axis=1)
            lost += float(weight.sum())
            times.append(ms_xdt.time.values[block[weight.any(axis=1)]])
            is_named = (lacks & (weight > 0)[:, None]).any(axis=0)
            names.update(pointing.antenna_name.values[antennas[is_named]].tolist())
    if lost == 0.0:
        return
    times = np.unique(np.concatenate(times))
    first, last = (
        np.datetime_as_string(np.datetime64(int(1e3 * time), "ms"), unit="s")
        for time in (times[0], times[-1])
    )
    message = (
        f"The pointing table has no direction for the antennas {sorted(names)} in "
        f"{times.size} integrations from {first} to {last}. This is "
        f"{lost / total:.2%} of the weight of the data"
    )
    way_out = "pointing='phase_center' lets every antenna point at the phase centre."
    if lost > 0.5 * total:
        raise ValueError(f"{message}. {way_out}")

    import toolviper.utils.logger as logger

    logger.warning(f"{message}, which is left out. {way_out}")


def _weight_of_baselines(ms_xdt, data_group, times):
    """Yield blocks of ``times``, the numbers of integrations of a Measurement Set that can
    be lazy, with ``[n_time, n_baseline]`` the weight of their valid samples. It is 0 for
    autocorrelations."""
    weight, flag = (
        ms_xdt[data_group[role]].transpose("time", "baseline_id", ...)
        for role in ("weight", "flag")
    )
    antenna1, antenna2 = baseline_antennas(ms_xdt)
    n_time = max(1, _WEIGHTS_PER_BLOCK // int(np.prod(weight.shape[1:])))
    for start in range(0, times.size, n_time):
        block = times[start : start + n_time]
        values = weight.isel(time=block).values.astype(np.float64)
        is_valid = (values > 0) & (flag.isel(time=block).values == 0)
        # As in the imager, a sample counts with all of its correlations.
        is_valid = is_valid.all(axis=-1, keepdims=True)
        values = np.sum(values, axis=(2, 3), where=is_valid)
        yield block, np.where(antenna1 != antenna2, values, 0.0)


def check_wide_field_data(
    ps_xdt,
    img_xds,
    config,
    *,
    largest_w=None,
    uv_wavelengths=None,
    reaches_image=None,
    log_warnings=True,
    mode=CUBE_SINGLE_FIELD,
):
    """Check that the data fit the image, the beam models and the gridder.

    Nothing is changed. The radius up to which the image uses the beams, and with it the
    phase of the w term, are estimates: from the largest ``|w|`` of all samples, also
    flagged ones, and the power beam of the widest beam model of each Measurement Set. A
    part of the data does not get larger values than all.

    In a mosaic the integrations whose beams reach the image in none of its channels add
    nothing to it. They do not count here.

    A warning is about what can be meant so, but is often a mistake: a gridder without the
    w term, a beam model that is used beyond the radius for which it was made, that has
    leakage which the image does not show, or that is for another dish, antennas that point
    elsewhere or whose motion in an integration is not known, and known sources behind the
    end of a beam.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with the channels that the image uses, and with
        the sub-datasets ``antenna_xds`` and ``observation_geometry_xds``.
    img_xds : xarray.Dataset
        The image. Its coordinates and its reference direction are read.
    config : mapping
        The parameters of the caller: ``beam_models`` in memory, ``beam_params``,
        ``visibility_prediction_params``, ``data_effects``, ``gridder``,
        ``gridding_kernel_params``, ``image_params``, ``instrument_polarization_basis``,
        ``deconvolver``, ``clean_mask`` (an array or ``None``), ``sky_components``,
        ``processing_set_data_group_name``, ``processing_function_threads``, and
        ``cycle_control_params`` with the defaults of
        :func:`~astroviper.processing_functions.imaging.utils.cycle_control.complete_cycle_control_params`.
    largest_w : dict of float, optional
        The largest ``|w|`` (m) of each Measurement Set (:func:`largest_abs_w`), in a
        mosaic that of the baselines from
        :func:`~astroviper.processing_functions.coordinates.coordinate_transforms.tangent_plane_uvw`.
        ``None`` (default): from ``uvw``, which is then in memory, with the scale that
        ``data_effects`` ask for.
    uv_wavelengths : dict of numpy.ndarray, [n_time, 2], optional
        With ``largest_w``: at which wavelengths the samples of the same baselines are on
        the uv grid, for the integrations that count, from
        :func:`~astroviper.processing_functions.imaging.utils.uv_grid_coverage.wavelengths_on_uv_grid`.
        The uv grid is not checked without them.
    reaches_image : dict of xarray.DataArray, optional
        For a mosaic, from
        :func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`.
        ``None`` (default): it is called here.
    log_warnings : bool, optional
        False for a function that sees only one channel of many. Its image has the record.
    mode : ImagingMode, optional
        One field (the default) or a mosaic.

    Returns
    -------
    dict
        The attribute ``measurement_equation`` of the image, with values for JSON. It tells
        how the image was made:

        - ``prediction``: how many pixels of the sky model the direct sum predicts, and
          whether the degridder predicts the others,
        - ``n_dft_pixels``: the largest number of pixels in the direct sum, that of the
          user or the default for the number of visibilities. A sky model with more pixels
          needs the degridder. There is no number if the direct sum predicts them all,
        - ``polarization_frame``, ``parallactic_angle_correction`` and ``primary_beam``:
          what they mean, in words,
        - ``gridder``, ``beam_params``, ``primary_beam_limit`` and
          ``polarization_threshold_fraction``: the parameters with their defaults,
        - ``pointing`` and ``parallactic_angle_site``: those that were used,
        - ``data_effects``: the names of the effects of measured data that the prediction
          has (:mod:`~astroviper.processing_functions.visibility_prediction.data_effects`),
        - ``pointing_offset``: 90 % of the pointings, each antenna at each time, are at
          most so far (rad) from the phase centre,
        - ``beam_models``: for each one that an antenna has, its ``number`` and ``name``,
          the number of these antennas, ``n_antenna``, its ``effects``
          (:func:`~astroviper.processing_functions.antenna_beams.jones_beams.beam_model_effects`),
          its valid radius ``max_rad_1GHz`` (``None`` for a model without one), the
          largest radius at which the image or a known source uses it,
          ``largest_used_rad_1GHz``, and whether it was ``extrapolated``. Both radii are
          in rad at 1 GHz, from the direction in which the antenna points,
        - ``largest_w_phase``: ``|w| (1 - n)`` at the farthest pixel that the sky model
          can use, in turns. In a mosaic: at the distance from a phase centre at which the
          beam of a pointing falls to the limit of the primary beam,
        - ``sky_components``, if the caller has this parameter: the known sources that are
          subtracted from the data, with ``kind``, ``name``, ``ra_dec`` (rad) and
          ``largest_flux``, the largest Stokes I of a channel (Jy).

        In a mosaic also ``tangent_point_ra_dec`` (rad) and ``tangent_point_frame``, the
        number of different phase centres, ``n_phase_center``, and that of the
        integrations that reach the image in none of its channels, ``n_time_outside_image``.

    Raises
    ------
    KeyError
        If a Measurement Set has no ``observation_geometry_xds``.
    ValueError
        As for :func:`observation_geometries`, if no beam of a mosaic reaches the image in
        one of its channels, if ``cell_size`` is so large that a channel has no sample on
        the uv grid, if a beam model or ``instrument_polarization_basis`` has other
        receptors than the data, for a known source that is not valid, and if the gridder
        leaves out a w term that is too large.
        For ``data_effects`` if they are not those that
        :func:`~astroviper.processing_functions.visibility_prediction.data_effects.add_data_effects`
        gave the data.
        Also if there can be no beam for a gridder that applies one, or no table of the
        Jones matrices for it or for the degridder that ``visibility_prediction_params``
        ask for: for a beam model that depends on the elevation, for one that ends with an
        edge, and for too many.
    """
    is_mosaic = mode.field_layout == "mosaic"
    geometry = observation_geometries(ps_xdt, img_xds, one_phase_center=not is_mosaic)
    reference = image_reference_direction(img_xds)
    beam_models = config["beam_models"]
    beam_params = resolve_imaging_beam_params(config.get("beam_params"))
    controls = config["cycle_control_params"]
    limit = controls["primary_beam_limit"]
    if is_mosaic:
        if reaches_image is None:
            reaches_image = find_times_that_reach_image(
                ps_xdt,
                img_xds,
                beam_models,
                beam_params,
                config.get("processing_function_threads", 1),
            )
        is_used = {
            ms_name: reaches.any("image_frequency").values
            for ms_name, reaches in reaches_image.items()
        }
        geometry = {
            ms_name: geometry[ms_name].isel(time=of_times)
            for ms_name, of_times in is_used.items()
            if of_times.any()
        }
        # The other Measurement Sets are not imaged.
        ps_xdt = {ms_name: ps_xdt[ms_name] for ms_name in geometry}
    data_effects = resolve_data_effects(config.get("data_effects"))
    _check_effects_of_data(geometry, data_effects)
    phase_center_ra_dec = np.concatenate(
        [xds.PHASE_CENTER_RA_DEC.values for xds in geometry.values()]
    )
    phase_center_lm = sin_project(reference[0], phase_center_ra_dec)
    centers, farthest_phase_center, of_mosaic = reference[0][None], 0.0, {}
    if is_mosaic:
        centers = np.unique(phase_center_ra_dec, axis=0)
        farthest_phase_center = float(np.max(np.hypot(*phase_center_lm.T)))
        of_mosaic = {
            "tangent_point_ra_dec": reference[0].tolist(),
            "tangent_point_frame": reference[1],
            "n_phase_center": len(centers),
            "n_time_outside_image": int(sum(np.sum(~of) for of in is_used.values())),
        }
    clean_mask = config.get("clean_mask")
    gridder = config.get("gridder", "anti_alias")
    if largest_w is None:
        uv_grid = uv_grid_of_image(
            config["image_params"],
            config.get("gridder", "anti_alias"),
            config.get("gridding_kernel_params"),
        )
        group = config.get("processing_set_data_group_name", "corrected")
        largest_w, uv_wavelengths = {}, {}
        for ms_name, xds in geometry.items():
            ms_xdt = ps_xdt[ms_name]
            data_group = ms_xdt.attrs["data_groups"][group]
            uvw = ms_xdt[data_group.get("uvw_phase_center", data_group["uvw"])]
            uvw = uvw.transpose("time", "baseline_id", "uvw_label")
            if is_mosaic:
                uvw = uvw.isel(time=is_used[ms_name])
                uvw, _ = tangent_plane_uvw(
                    uvw.values, xds.PHASE_CENTER_RA_DEC.values, reference[0]
                )
            uvw = np.asarray(uvw)
            largest_w[ms_name] = largest_abs_w(uvw)
            if uv_grid is not None:
                antenna1, antenna2 = baseline_antennas(ms_xdt)
                uv_wavelengths[ms_name] = wavelengths_on_uv_grid(
                    uvw[:, antenna1 != antenna2], **uv_grid
                )
    if uv_wavelengths:
        _check_uv_grid(
            img_xds,
            uv_wavelengths,
            {
                ms_name: reaches_image[ms_name].values[is_used[ms_name]]
                if is_mosaic
                else channels_with_data(img_xds, ps_xdt[ms_name])
                for ms_name in uv_wavelengths
            },
        )
    antennas = _observing_antennas(ps_xdt, geometry, len(beam_models))
    pointing_offset = max(of_ms["pointing_offset"] for of_ms in antennas.values())
    used_radius, w_phase = _used_radius_and_w_phase(
        ps_xdt,
        antennas,
        beam_models,
        beam_params,
        # The mask of a user takes the place of the limit.
        limit if clean_mask is None else SMALLEST_PRIMARY_BEAM_LIMIT,
        _farthest_pixel(img_xds, clean_mask),
        largest_w,
        farthest_phase_center,
    )
    # A beam is smallest at the highest frequency. Packed without parameters, a model has
    # its own valid radius.
    frequency = float(np.max(img_xds.frequency.values))
    packed_models = pack_beam_models(beam_models, np.array([frequency]))
    for ms_xdt in ps_xdt.values():
        for i_model in used_radius:
            check_receptors(
                packed_models[i_model], polarization_basis(ms_xdt.polarization.values)
            )
    is_continuum = mode.imaging_kind == "continuum"
    # The tables of a continuum image are for all of a wide band.
    antenna_responses = {
        of_channel: _responses_at_frequency(
            ps_xdt, geometry, used_radius, beam_models, beam_params, of_channel, config
        )
        for of_channel in (
            img_xds.frequency.values.tolist() if is_continuum else [frequency]
        )
    }
    for of_channel, responses in antenna_responses.items():
        _check_beams_of_gridder(config, ps_xdt, responses, of_channel, img_xds)
    prediction, prediction_messages = _prediction_of_model(
        config,
        ps_xdt,
        antenna_responses,
        img_xds,
        phase_center_lm,
        clean_mask,
        _visibilities_of_channel(
            ps_xdt, img_xds, reaches_image if is_mosaic else None, is_continuum
        ),
        is_continuum,
    )
    sky_components, distance = _known_sources(
        config.get("sky_components"),
        ps_xdt,
        img_xds,
        centers,
        config.get("sky_components_frequency"),
    )
    distance_1ghz = (distance + pointing_offset) * frequency / 1e9
    of_beam_models = []
    for i_model, radius in sorted(used_radius.items()):
        packed_model = packed_models[i_model]
        valid_radius = float(packed_model["max_rad_1GHz"])
        goes_on = (
            packed_model["kind"] == "aperture"
            and beam_params["beyond_valid_radius"] == "extrapolate"
        )
        radius = max(radius, float(np.max(distance_1ghz, initial=0.0)))
        if not goes_on:
            radius = min(radius, valid_radius)
        of_beam_models.append(
            {
                "number": i_model,
                "name": _name_of_beam_model(beam_models[i_model], packed_model),
                "n_antenna": len(_antennas_of_model(antennas, i_model)),
                "effects": beam_model_effects(packed_model),
                "max_rad_1GHz": _finite_or_none(valid_radius),
                "largest_used_rad_1GHz": float(f"{radius:.4g}"),
                "extrapolated": goes_on and radius > valid_radius,
            }
        )
    # Also without warnings, this refuses a phase that is too large.
    messages = _check_w_phase(
        w_phase,
        gridder,
        "in the clean mask"
        if clean_mask is not None
        else f"where the primary beam is above {limit}",
    )
    messages += prediction_messages
    if log_warnings:
        import toolviper.utils.logger as logger

        for model in of_beam_models:
            messages += _end_of_the_beam(
                model, frequency, sky_components, distance_1ghz[:, 0]
            )
        if img_xds.sizes["polarization"] == 2:
            messages += _leakage(
                [model["name"] for model in of_beam_models],
                [packed_models[model["number"]] for model in of_beam_models],
                beam_params["mueller_selection"],
            )
        messages += _other_dishes(of_beam_models, beam_models, packed_models, antennas)
        messages += _pointing_elsewhere(ps_xdt, antennas, beam_models, beam_params)
        if "beam_motion" in data_effects:
            messages += _motion_of_the_beams(
                geometry, [packed_models[i_model] for i_model in used_radius], frequency
            )
        for message in messages:
            logger.warning(message)
        if of_mosaic.get("n_time_outside_image"):
            logger.info(
                f"The beams of {of_mosaic['n_time_outside_image']} of the "
                f"{sum(of.size for of in is_used.values())} integrations do not reach the "
                "image. They are left out."
            )
    record = {
        **prediction,
        "gridder": gridder,
        "beam_models": of_beam_models,
        "beam_params": {
            **beam_params,
            "mueller_selection": beam_params["mueller_selection"].tolist(),
        },
        **{
            name: ", ".join(sorted({xds.attrs[name] for xds in geometry.values()}))
            for name in ("pointing", "parallactic_angle_site")
        },
        "data_effects": data_effects,
        "pointing_offset": float(f"{pointing_offset:.3g}"),
        "polarization_frame": "north at the pixel; in the imaging cycles the axis m of "
        "the image",
        "parallactic_angle_correction": "assumed: each antenna at its phase centre",
        "primary_beam": (
            "smallest noise of Stokes I, corrected for the beams, over its noise at the "
            "pixel, times the part of the response in Stokes I that is left with the "
            "ends of the beams: 1 at the most sensitive place, which can be outside of "
            "the image"
        ),
        "primary_beam_limit": float(limit),
        "polarization_threshold_fraction": float(
            controls["polarization_threshold_fraction"]
        ),
        "largest_w_phase": float(f"{w_phase:.3g}"),
        **of_mosaic,
    }
    if "sky_components" in config:
        record["sky_components"] = [
            {
                "kind": component["kind"],
                "name": component["name"],
                "ra_dec": component["ra_dec"][0].tolist(),
                "largest_flux": float(
                    np.abs(component["flux"][..., [0, 3]].mean(axis=-1)).max()
                ),
            }
            for component in sky_components
        ]
    return record


def largest_abs_w(uvw):
    """Largest ``|w|`` (m) of ``uvw`` ([..., 3], m); 0 if no value is finite."""
    w = np.abs(uvw[..., 2])
    return float(np.max(w, initial=0.0, where=np.isfinite(w)))


def _check_effects_of_data(geometries, data_effects):
    """Refuse Measurement Sets that were given other effects than ``data_effects``."""
    for ms_name, geometry_xds in geometries.items():
        effects = effects_of_geometry(geometry_xds)
        if effects != data_effects:
            raise ValueError(
                f"data_effects is {data_effects}, but the Measurement Set {ms_name!r} was "
                f"given what the prediction needs for {effects}: call add_data_effects "
                "(astroviper.processing_functions.visibility_prediction.data_effects) once, "
                "after add_observation_geometry and with the same data_effects."
            )


def _check_phase_center(geometries, img_xds, reference):
    """Refuse data with more than one phase centre, or with one that is not ``reference``,
    the direction (rad) of the centre of the image and its frame."""
    direction, frame = reference
    cell = np.array([np.diff(img_xds[name].values[:2])[0] for name in ("l", "m")])
    ra_dec = np.concatenate([xds.PHASE_CENTER_RA_DEC.values for xds in geometries])
    ra_dec = np.unique(ra_dec, axis=0)
    # The opposite direction has l = m = 0, too, but n = -1.
    offset = direction_offset(direction, ra_dec) / np.append(cell, np.abs(cell).max())
    distance = np.abs(offset).max()
    if distance <= _CENTER_TOLERANCE:
        return
    if np.any(np.ptp(offset, axis=0) > _CENTER_TOLERANCE):
        raise ValueError(
            "The data of one field must have one phase centre, got "
            f"{len(ra_dec)} of them, up to {distance:.3g} cells from the centre of the "
            "image. Give the data of one field alone, for example those of "
            "xr_ps.query(field_name=...) of the processing set, or use image_cube_mosaic or "
            "image_continuum_mosaic."
        )
    raise ValueError(
        "The centre of the image must be the phase centre of the data, but it is "
        f"{distance:.3g} cells away: image_params['phase_direction'] must be "
        f"{ra_dec[0].tolist()} rad ({frame}), got {direction.tolist()}. "
        "image_cube_mosaic and image_continuum_mosaic make images with another centre."
    )


def _distance(center, ra_dec):
    """``sqrt(l**2 + m**2)`` of directions from a centre, [..., 2] in rad, 1 for the other
    half of the sky, and NaN for a direction that is not known."""
    offset = direction_offset(center, ra_dec)
    distance = np.hypot(offset[..., 0], offset[..., 1])
    return np.where(offset[..., 2] <= -1.0, 1.0, distance)


def _check_uv_grid(img_xds, uv_wavelengths, is_used):
    """Refuse cells that are so large that a channel has no sample on the uv grid.

    ``uv_wavelengths`` are those of :func:`check_wide_field_data`. ``is_used``, ``[n_time or
    1, n_frequency]``, tells which channels of the image use the same integrations.
    """
    wavelength = SPEED_OF_LIGHT / img_xds.frequency.values
    first = np.min(
        [
            np.min(np.where(is_used[ms_name], of_time[:, :1], np.inf), axis=0)
            for ms_name, of_time in uv_wavelengths.items()
        ],
        axis=0,
    )
    beyond = np.isfinite(first) & (first >= wavelength)
    if not beyond.any():
        return
    shortest = wavelength[beyond].min()
    cell = np.array([np.diff(img_xds[name].values[:2])[0] for name in ("l", "m")])
    # A little less, because the text rounds it.
    largest = 0.999 * np.abs(cell).min() * shortest
    largest /= max(of_time[:, 1].max() for of_time in uv_wavelengths.values())
    to_arcsec = np.degrees(3600.0)
    raise ValueError(
        "image_params['cell_size'] is too large for these data: at "
        f"{SPEED_OF_LIGHT / shortest / 1e9:.4g} GHz no sample is on the uv grid of cells "
        f"of {np.abs(cell).max() * to_arcsec:.4g} arcsec. With cells of at most "
        f"{largest:.4g} rad ({largest * to_arcsec:.4g} arcsec) all samples are."
    )


def _farthest_pixel(img_xds, clean_mask):
    """Largest ``sqrt(l**2 + m**2)`` of the image, or of the pixels of its clean mask."""
    l, m = np.abs(img_xds.l.values), np.abs(img_xds.m.values)  # noqa: E741
    if clean_mask is None:
        return float(np.hypot(l.max(), m.max()))
    clean_mask = np.asarray(clean_mask, dtype=bool)
    if clean_mask.shape != (l.size, m.size):
        raise ValueError(
            f"The clean mask has shape {clean_mask.shape}; expected {(l.size, m.size)}."
        )
    # Along a line of the image, the largest m is at one end of the mask.
    first = m[clean_mask.argmax(axis=1)]
    last = m[::-1][clean_mask[:, ::-1].argmax(axis=1)]
    radius = np.hypot(l, np.maximum(first, last))
    return float(np.max(radius, initial=0.0, where=clean_mask.any(axis=1)))


def _observing_antennas(ps_xdt, geometry, n_beam_model):
    """What the checks need of the antennas that have a baseline, for each Measurement Set.

    ``name``, ``beam_model`` (its number) and ``dish_diameter`` (m, NaN if it is not known)
    are [n_antenna]; 90 % of the pointings are at most ``pointing_offset`` (rad) from the
    phase centre: a few antennas that point elsewhere do not make the image larger.
    """
    antennas = {}
    for ms_name, xds in geometry.items():
        antenna_xds = ps_xdt[ms_name]["antenna_xds"].dataset
        observing = np.unique(np.concatenate(baseline_antennas(ps_xdt[ms_name])))
        beam_model_map = xds.BEAM_MODEL_MAP.values
        beam_model_map = check_beam_model_map(
            beam_model_map, n_beam_model, beam_model_map.size
        )
        dish_diameter = np.full(beam_model_map.size, np.nan)
        if "ANTENNA_DISH_DIAMETER" in antenna_xds:
            dish_diameter = antenna_xds.ANTENNA_DISH_DIAMETER.values
        offset = _distance(
            xds.PHASE_CENTER_RA_DEC.values[:, None],
            xds.POINTING_RA_DEC.values[:, observing],
        )
        # An antenna without data can have no direction.
        offset = offset[np.isfinite(offset)]
        antennas[ms_name] = {
            "name": antenna_xds.antenna_name.values[observing],
            "beam_model": beam_model_map[observing],
            "dish_diameter": dish_diameter[observing],
            "pointing_offset": float(np.quantile(offset, 0.9)) if offset.size else 0.0,
        }
    return antennas


def _antennas_of_model(antennas, i_model):
    """``{name: dish diameter}`` of the antennas that have a beam model, in any of the
    Measurement Sets of :func:`_observing_antennas`."""
    return {
        str(name): float(diameter)
        for of_ms in antennas.values()
        for name, number, diameter in zip(
            of_ms["name"], of_ms["beam_model"], of_ms["dish_diameter"], strict=True
        )
        if number == i_model
    }


def _known_sources(
    sky_components, ps_xdt, img_xds, phase_center_ra_dec, component_frequency=None
):
    """The checked ``sky_components``, and the distances (rad) of each one from the nearest
    and from the farthest of the phase centres, ``[n_component, 2]``.

    ``component_frequency``: the frequencies of their fluxes, ``None`` for those of
    ``img_xds``. A continuum image has other channels than its request.
    """
    # The simulator uses this module.
    from astroviper.processing_functions.simulation.sky_components import (
        normalize_sky_components,
        polarization_basis_of,
    )

    _, frame = image_reference_direction(img_xds)
    components = normalize_sky_components(
        sky_components,
        1,
        (
            img_xds.sizes["frequency"]
            if component_frequency is None
            else len(component_frequency)
        ),
        frame,
        polarization_basis_of(next(iter(ps_xdt.values())).polarization.values),
    )
    distance = np.empty((len(components), 2))
    for i, component in enumerate(components):
        of_centers = _distance(phase_center_ra_dec, component["ra_dec"][0])
        distance[i] = of_centers.min(), of_centers.max()
    return components, distance


def _used_radius_and_w_phase(
    ps_xdt,
    antennas,
    beam_models,
    beam_params,
    limit,
    farthest,
    largest_w,
    farthest_phase_center,
):
    """The largest radius (rad at 1 GHz) that the image uses of each beam model that an
    antenna has, by its number, and the largest ``|w| (1 - n)`` (turns).

    ``antennas`` come from :func:`_observing_antennas`. ``limit`` is that of the primary
    beam, and ``farthest`` and ``farthest_phase_center`` (rad) are the distances of the
    farthest pixel and phase centre from the centre of the image. In a mosaic the image
    also uses the beam of a pointing where only another one sees the primary beam above its
    limit.
    """
    farthest = farthest + farthest_phase_center
    farthest_from_pointing = farthest + max(
        of_ms["pointing_offset"] for of_ms in antennas.values()
    )

    @cache
    def beam_radius(i_model, step):
        return _beam_radius(
            beam_models[i_model],
            beam_params,
            np.exp(_FREQUENCY_STEP * step),
            limit,
            farthest_from_pointing,
        )

    used_radius = {}
    w_phase = 0.0
    for ms_name, of_ms in antennas.items():
        offset = of_ms["pointing_offset"]
        frequency = ps_xdt[ms_name].frequency.values
        # Within one step of the frequency the radius is proportional to the wavelength.
        # The steps do not depend on the data: a task finds for its channels what an
        # application found with all.
        steps, step_of_channel = np.unique(
            np.round(np.log(frequency) / _FREQUENCY_STEP), return_inverse=True
        )
        radius = np.zeros(frequency.size)
        for i_model in np.unique(of_ms["beam_model"]).tolist():
            of_model = np.array([beam_radius(i_model, step) for step in steps])
            of_model = (of_model * np.exp(_FREQUENCY_STEP * steps))[step_of_channel]
            of_model = of_model / frequency
            used = np.minimum(of_model + 2.0 * farthest_phase_center, farthest + offset)
            used_radius[i_model] = max(
                used_radius.get(i_model, 0.0), float(np.max(used * frequency / 1e9))
            )
            radius = np.maximum(radius, np.minimum(of_model, farthest + offset))
        radius = np.minimum(radius + offset, min(farthest, _HORIZON))
        turns = largest_w[ms_name] * frequency / SPEED_OF_LIGHT
        turns = turns * (1.0 - np.sqrt(1.0 - radius**2))
        w_phase = max(w_phase, float(np.max(turns)))
    return used_radius, w_phase


def _beam_radius(beam_model, beam_params, frequency, limit, farthest):
    """Radius (rad) around the pointing from which on the power beam at ``frequency`` (Hz)
    is below ``limit`` of its peak, at most a little more than ``farthest`` (rad)."""
    packed_model = _pack(beam_model, beam_params, frequency)
    diameter = (
        2.0 * np.max(packed_model["radius"] * np.maximum(packed_model["axis_ratio"], 1))
        if packed_model["kind"] == "aperture"
        else packed_model["dish_diameter"]
    )
    # 20 points in the width of a sidelobe, up to 2 % more than the farthest radius: so
    # that the radius can be scaled to the other frequencies of the step.
    step = 0.05 * SPEED_OF_LIGHT / (frequency * diameter)
    radius = step * np.arange(np.ceil(1.02 * min(farthest, _HORIZON) / step) + 1)
    power = _power_beam(packed_model, radius, frequency)
    power = power / power.max()
    last = np.flatnonzero(power >= limit)[-1]
    found = radius[last]
    if last < radius.size - 1:
        found = np.interp(limit, power[[last + 1, last]], radius[[last + 1, last]])
    # A beam that is cut ends at its own radius, between two of the points.
    return float(min(found, packed_model["max_rad_1GHz"] * 1e9 / frequency))


def _pack(beam_model, beam_params, frequency):
    """A beam model at one frequency (Hz), with the parameters of the imager."""
    return pack_beam_models(
        [beam_model],
        np.array([frequency]),
        beam_params["frequency_interpolation"],
        beam_params["beyond_valid_radius"],
    )[0]


def _power_beam(packed_model, radius, frequency):
    """The largest power on each circle of ``radius`` ([n], rad) around the pointing."""
    angle = np.arange(16) * np.pi / 8.0
    lm = radius[:, None, None] * np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    jones = sample_jones(
        packed_model, lm.reshape(-1, 2), np.array([frequency]), np.pi / 4
    )
    power = np.sum(np.abs(jones) ** 2, axis=(1, 2)).reshape(radius.size, angle.size)
    return power.max(axis=1)


def _check_w_phase(w_phase, gridder, where):
    """Refuse a gridder that leaves out a large w term, of ``w_phase`` turns. The list has
    the warning of a smaller one."""
    gridder_class = check_gridder(gridder)
    if gridder_class.applies_w_term or w_phase <= W_PHASE_WARNING:
        return []
    with_w_term = "aw_projection" if gridder_class.applies_beam else "w_projection"
    found = (
        f"gridder={gridder!r} leaves out the w term, whose phase reaches {w_phase:.2g} "
        f"turns {where}"
    )
    if w_phase > W_PHASE_LIMIT:
        raise ValueError(
            f"{found}. It must be at most {W_PHASE_LIMIT}, or the cycles do not "
            f"converge. Use gridder={with_w_term!r}."
        )
    return [
        f"{found}. Above {W_PHASE_WARNING} the cycles are slow and the sky model can keep "
        f"false components. gridder={with_w_term!r} has the w term."
    ]


def _end_of_the_beam(model, frequency, sky_components, distance_1ghz):
    """The warning, in a list, of a beam model that is used beyond its valid radius, or
    that ends before a known source.

    ``model`` is its entry in the record, and ``distance_1ghz`` has the distances of
    ``sky_components`` from the nearest pointing, in rad at 1 GHz. The radii of the text
    are those at ``frequency`` (Hz).
    """
    if model["max_rad_1GHz"] is None:
        return []
    beyond = [
        f"{i}" if component["name"] is None else f"{i} ({component['name']})"
        for i, component in enumerate(sky_components)
        if distance_1ghz[i] > model["max_rad_1GHz"]
    ]
    to_arcmin = np.degrees(60.0) * 1e9 / frequency
    valid_radius = f"{model['max_rad_1GHz'] * to_arcmin:.3g} arcmin"
    at_frequency = f"at {frequency / 1e9:.4g} GHz"
    name = f"The beam model {model['number']} ({model['name']})"
    if model["extrapolated"]:
        text = (
            f"{name} is for a radius of {valid_radius} {at_frequency}, and the image uses "
            f"it to {model['largest_used_rad_1GHz'] * to_arcmin:.3g} arcmin. Beyond the "
            "first radius it is extrapolated."
        )
        if beyond:
            text += (
                f" The sky_components {', '.join(beyond)} are beyond it. Data that were "
                "simulated with beam_params={'beyond_valid_radius': 'zero'}, the default of "
                "simulate_processing_set, do not have them: give the imager the same."
            )
        return [text]
    if beyond:
        return [
            f"{name} ends {valid_radius} from the pointing {at_frequency}, before the "
            f"sky_components {', '.join(beyond)}: there they are not subtracted from the "
            "data. The beam goes on with beam_params={'beyond_valid_radius': "
            "'extrapolate'}, that of an analytic model with a larger max_rad_1GHz."
        ]
    return []


def _responses_at_frequency(
    ps_xdt, geometry, used_models, beam_models, beam_params, frequency, config
):
    """What the checks of the tables take of the antenna responses, with the beam models at
    one frequency (Hz): ``{ms_name: dict}``. Refuses another polarization basis than that
    of the data.
    """
    packed_models = pack_beam_models(
        beam_models,
        np.array([frequency]),
        beam_params["frequency_interpolation"],
        beam_params["beyond_valid_radius"],
    )
    responses = {}
    for ms_name, ms_xdt in ps_xdt.items():
        circular = polarization_basis(ms_xdt.polarization.values) == ("R", "L")
        basis = "circular" if circular else "linear"
        given = config.get("instrument_polarization_basis", basis)
        if given != basis:
            raise ValueError(
                f"instrument_polarization_basis must be {basis!r}, that of the Measurement "
                f"Set {ms_name!r}, got {given!r}."
            )
        # The model of an antenna without a baseline does not count.
        beam_model_map = geometry[ms_name].BEAM_MODEL_MAP.values
        beam_model_map = np.where(
            np.isin(beam_model_map, list(used_models)), beam_model_map, min(used_models)
        )
        responses[ms_name] = {
            "mueller_selection": beam_params["mueller_selection"],
            "circular_receptors": circular,
            "beam_model_map": beam_model_map,
            "beam_models": packed_models,
        }
    return responses


def _check_tables(
    ps_xdt,
    antenna_responses,
    frequency,
    selection,
    tolerance,
    name,
    processing_function_threads,
    radius=None,
    is_interpolated=False,
):
    """Refuse beam models and elements of the Mueller matrix for which there can be no
    table. ``name`` is the parameter with the ``selection``, and ``radius`` gives the end of
    the products of the beams (rad) from ``{number: packed beam model}``. ``None``: that of
    a gridder. ``is_interpolated``: a channel takes the tables at two frequencies."""
    from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
        check_beam_products,
        elements_of_table,
        pairs_of_beam_models,
    )

    elements = elements_of_table(
        selection, antenna_responses, f"{name}['mueller_selection']"
    )
    pairs = pairs_of_beam_models(ps_xdt, antenna_responses)
    packed_models = next(iter(antenna_responses.values()))["beam_models"]
    packed_models = {int(i): packed_models[i] for i in np.unique(pairs)}
    check_beam_products(
        packed_models,
        pairs,
        frequency,
        elements,
        tolerance,
        None if radius is None else radius(packed_models),
        processing_function_threads,
        is_interpolated,
    )


def _check_beams_of_gridder(config, ps_xdt, antenna_responses, frequency, img_xds):
    """Refuse beam models of which a gridder that applies a beam can have none, and elements
    of the Mueller matrix that do not fit the image. The beam models of the responses are
    those at ``frequency`` (Hz)."""
    if not check_gridder(config.get("gridder", "anti_alias")).applies_beam:
        return
    from astroviper.processing_functions.antenna_beams.round_beam import make_round_beam
    from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
        TABLE_TOLERANCE,
    )
    from astroviper.processing_functions.imaging.utils.imaging_polarization import (
        CORRELATIONS,
    )
    from astroviper.processing_functions.visibility_prediction.antenna_response import (
        antenna_response_without_ends,
    )

    make_round_beam(
        next(iter(antenna_responses.values()))["beam_models"],
        np.concatenate([r["beam_model_map"] for r in antenna_responses.values()]),
        frequency,
        # The beam has to fall from its centre at any elevation.
        np.pi / 4,
        config.get("processing_function_threads", 1),
    )
    selection = _selection_of_gridder(config)
    if selection is None:
        return
    name = "gridding_kernel_params"
    for response in antenna_responses.values():
        basis = "circular" if response["circular_receptors"] else "linear"
        correlations = CORRELATIONS[basis][img_xds.sizes["polarization"]]
        _check_own_elements(name, selection, correlations)
    _check_tables(
        ps_xdt,
        {
            ms_name: antenna_response_without_ends(response)
            for ms_name, response in antenna_responses.items()
        },
        frequency,
        selection,
        TABLE_TOLERANCE,
        name,
        config.get("processing_function_threads", 1),
    )


def most_model_pixels(img_xds, clean_mask, deconvolver, max_iter):
    """The most pixels that the sky model of an image channel can have.

    A pixel counts once if it has flux in one or more polarizations, as for
    ``n_dft_pixels`` of ``visibility_prediction_params``.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The image. Its sizes are read.
    clean_mask : numpy.ndarray or None
        Bool ``(l, m)`` plane, the clean mask of the user.
    deconvolver : str
    max_iter : int
        That of ``cycle_control_params``, for each polarization: a deconvolver with
        ``changes_one_pixel_per_iteration`` cannot change more pixels.

    Returns
    -------
    int
    """
    from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
        DECONVOLVERS,
    )

    n_pixels = (
        img_xds.sizes["l"] * img_xds.sizes["m"]
        if clean_mask is None
        else np.count_nonzero(clean_mask)
    )
    if DECONVOLVERS[deconvolver].changes_one_pixel_per_iteration:
        n_pixels = min(n_pixels, img_xds.sizes["polarization"] * max_iter)
    return int(n_pixels)


def _visibilities_of_channel(ps_xdt, img_xds, reaches_image, is_continuum):
    """:func:`most_visibilities` of an image. A mosaic leaves out the times that do not reach
    the image in a channel."""
    image_channel = {
        ms_name: get_frequency_map(img_xds, ms_xdt)
        if img_xds.sizes["frequency"] > 1
        else np.zeros(ms_xdt.sizes["frequency"], dtype=np.int64)
        for ms_name, ms_xdt in ps_xdt.items()
    }
    n_time = None
    if reaches_image is not None:
        n_time = {
            ms_name: reaches_image[ms_name].values.sum(axis=0)[channels]
            for ms_name, channels in image_channel.items()
        }
    return most_visibilities(ps_xdt, None if is_continuum else image_channel, n_time)


def _prediction_of_model(
    config,
    ps_xdt,
    antenna_responses,
    img_xds,
    pointing_lm,
    clean_mask,
    n_visibility,
    is_continuum,
):
    """What the record says of the prediction, and the warning, in a list, if the degridder
    is not possible for a sky model that needs it. ``antenna_responses`` are those at each
    frequency to look at, ``{frequency (Hz): {name: antenna response}}``, ``pointing_lm``,
    ``[n, 2]``, are the directions of the phase centres, and ``n_visibility`` is from
    :func:`_visibilities_of_channel`."""
    from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
        radius_with_sidelobes,
    )

    params = config.get("visibility_prediction_params")
    threads = config.get("processing_function_threads", 1)
    resolved = resolve_visibility_prediction_params(
        params, next(iter(antenna_responses.values())), n_visibility
    )
    record = {"prediction": "direct sum over the pixels of the sky model"}
    request = (params or {}).get("predict")
    if request == "dft":
        return record, []
    of_tasks = {"n_dft_pixels": resolved["n_dft_pixels"]}
    n_pixels = most_model_pixels(
        img_xds,
        clean_mask,
        config["deconvolver"],
        config["cycle_control_params"]["max_iter"],
    )
    if request is None and n_pixels <= resolved["n_dft_pixels"]:
        return record | of_tasks, []
    tolerance = resolved["convolution_function_tolerance"]
    try:
        for frequency, responses in antenna_responses.items():
            _check_tables(
                ps_xdt,
                responses,
                frequency,
                next(iter(responses.values()))["mueller_selection"],
                tolerance,
                "beam_params",
                threads,
                lambda packed_models, frequency=frequency: radius_with_sidelobes(
                    packed_models, frequency, img_xds, pointing_lm, tolerance, threads
                ),
                is_interpolated=is_continuum,
            )
    except ValueError as error:
        if request == "gridded":
            raise _error_of_request(error) from error
        if not is_continuum:
            # A task looks at the channels that it has. At a lower frequency there can be
            # a table.
            record |= of_tasks
        return record, [
            f"The direct sum predicts all pixels of the sky model, up to {n_pixels}, and "
            "its time is proportional to their number. The degridder can have no table "
            f"for the beam_models and beam_params. {error}"
        ]
    if n_pixels > resolved["n_dft_pixels"]:
        record["prediction"] = (
            f"direct sum over the {resolved['n_dft_pixels']} brightest pixels of the sky "
            f"model, degridder with a tolerance of {tolerance} for the others"
        )
    return record | of_tasks, []


def _leakage(names, packed_models, selection):
    """The warning, in a list, of an image with two of the four Stokes parameters if a
    beam model has a response to the other two, and the selection of its elements, too."""
    if not np.isin([1, 2, 13, 14], selection).any():
        return []
    with_leakage = [
        name
        for name, packed_model in zip(names, packed_models, strict=True)
        if "leakage" in beam_model_effects(packed_model)
    ]
    if not with_leakage:
        return []
    return [
        f"The beam models {', '.join(with_leakage)} have leakage. The image has two Stokes "
        "parameters, and what leaks into them from the other two stays in it. Image I, Q, "
        "U and V."
    ]


def _other_dishes(of_beam_models, beam_models, packed_models, antennas):
    """A warning for each beam model that is for another dish than some of its antennas.

    ``of_beam_models`` are the entries of the record. A dish whose diameter the model or
    the data do not tell is not compared.
    """
    messages = []
    for model in of_beam_models:
        i_model = model["number"]
        if packed_models[i_model]["kind"] == "aperture":
            diameter = beam_models[i_model].attrs.get("dish_diameter", {}).get("data")
        else:
            diameter = packed_models[i_model]["dish_diameter"]
        if not diameter:
            continue
        others = {
            name: of_antenna
            for name, of_antenna in _antennas_of_model(antennas, i_model).items()
            if of_antenna > 0
            and abs(diameter - of_antenna) > _DISH_TOLERANCE * of_antenna
        }
        if others:
            sizes = " or ".join(f"{size:g}" for size in sorted(set(others.values())))
            messages.append(
                f"The beam model {i_model} ({model['name']}) is for a dish of {diameter:g} "
                f"m, and the antennas {', '.join(sorted(others))} have {sizes} m. "
                "beam_model_map gives each antenna its own model."
            )
    return messages


def _pointing_elsewhere(ps_xdt, antennas, beam_models, beam_params):
    """The warning, in a list, of antennas most of which do not see the phase centre with
    half of the power of their beam, as with the pointing table of another field."""
    highest = {ms_name: ps_xdt[ms_name].frequency.values.max() for ms_name in antennas}
    ms_name = max(
        antennas, key=lambda name: antennas[name]["pointing_offset"] * highest[name]
    )
    offset, frequency = antennas[ms_name]["pointing_offset"], float(highest[ms_name])
    power = [
        _power_beam(
            _pack(beam_models[i_model], beam_params, frequency),
            np.array([0.0, offset]),
            frequency,
        )
        for i_model in np.unique(antennas[ms_name]["beam_model"])
    ]
    power = max(at_offset / at_center for at_center, at_offset in power)
    if power >= 0.5:
        return []
    return [
        f"Most antennas of the Measurement Set {ms_name!r} point about "
        f"{np.degrees(60.0 * offset):.3g} arcmin from the phase centre, where their beam has "
        f"{power:.2g} of its peak at {frequency / 1e9:.4g} GHz. If its pointing table does "
        "not belong to the field, use pointing='phase_center'."
    ]


def _motion_of_the_beams(geometry, packed_models, frequency):
    """Warnings for the effect "beam_motion": about integrations in which the motion of the
    antennas is not known, or is so long that they hardly observe on the way. Flagged data
    count, too."""
    motion = np.concatenate([xds.POINTING_MOTION.values for xds in geometry.values()])
    length = np.hypot(*motion.T)
    messages = []
    n_unknown = np.count_nonzero(np.isnan(length))
    if n_unknown:
        messages.append(
            f"data_effects has 'beam_motion', but {n_unknown} of the {length.size} "
            "integrations have no motion, because no other one of their Measurement Set "
            "follows them, or comes before them, without a gap."
        )
    largest_dish = max(aperture_diameters(model)[1] for model in packed_models)
    beam_width = SPEED_OF_LIGHT / frequency / largest_dish
    is_long = length > _LONGEST_MOTION * beam_width
    if is_long.any():
        messages.append(
            f"data_effects has 'beam_motion', and in {np.count_nonzero(is_long)} of the "
            f"{length.size} integrations the antennas move by up to "
            f"{np.degrees(60.0 * np.nanmax(length)):.3g} arcmin, which is more than half of "
            "the width of a beam. If they go from one pointing to the next and do not "
            "observe on the way, leave 'beam_motion' out."
        )
    return messages


def _name_of_beam_model(beam_model, packed_model):
    """What the record calls a beam model: the group of its store, or what it describes."""
    if packed_model["kind"] == "analytic":
        return f"{packed_model['func']}, {packed_model['dish_diameter']:g} m"
    return _name_of_dataset(beam_model)


def _name_of_dataset(beam_model):
    if "source" in beam_model.encoding:
        return os.path.basename(beam_model.encoding["source"].rstrip("/"))
    return " ".join(
        str(beam_model.attrs[key])
        for key in ("telescope_name", "antenna_type", "band", "model_method")
        if key in beam_model.attrs
    )


def _finite_or_none(value):
    """A float for JSON, which has no infinity."""
    return float(value) if np.isfinite(value) else None
