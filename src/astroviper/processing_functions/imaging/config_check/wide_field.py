"""Checks of imaging with the beam models of the antennas, and the record of what was assumed."""

import os
from functools import cache

import numpy as np
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.beam_models import beam_model_kind
from astroviper.processing_functions.antenna_beams.jones_beams import (
    check_beam_model_map,
    check_receptors,
    pack_beam_models,
    resolve_beam_params,
    sample_jones,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    direction_offset,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.config_check.common import require_mapping
from astroviper.processing_functions.imaging.config_check.gridding import check_gridder
from astroviper.processing_functions.imaging.config_check.predicates import (
    check_primary_beam_limit,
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

# Where no beam reaches, PRIMARY_BEAM is not 0 but about 1e-5.
_SMALLEST_PRIMARY_BEAM_LIMIT = 1e-4

# Largest distance of the centre of the image from the phase centre, in cells.
_CENTER_TOLERANCE = 0.01

# The radius of a beam is calculated at frequencies with this step in their logarithm.
_FREQUENCY_STEP = 0.02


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


def check_wide_field_params(config):
    """Check ``beam_models`` and the parameters that belong to them.

    Parameters
    ----------
    config : mapping
        The parameters of a cube application, node task or processing function. Only
        supplied keys are checked.

    Raises
    ------
    TypeError, ValueError
    """
    beam_models = config.get("beam_models")
    if beam_models is None:
        given = [
            name
            for name in (
                "beam_params",
                "beam_model_map",
                "parallactic_angle_site",
                "sky_components",
            )
            if config.get(name) is not None
        ]
        if config.get("pointing", "pointing_table") != "pointing_table":
            given.append("pointing")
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

    # --- Primary beam ---
    if config.get("primary_beam_params") is not None:
        raise ValueError(
            "primary_beam_params must be None with beam_models, which give the primary "
            f"beam; got {config['primary_beam_params']}."
        )
    limit = (config.get("cycle_control_params") or {}).get("primary_beam_limit")
    if limit is not None:
        check_primary_beam_limit(limit)
        if limit < _SMALLEST_PRIMARY_BEAM_LIMIT:
            raise ValueError(
                "cycle_control_params['primary_beam_limit'] must be at least "
                f"{_SMALLEST_PRIMARY_BEAM_LIMIT} with beam_models, got {limit}: the sky "
                "is not known where no beam reaches, and PRIMARY_BEAM is not 0 there."
            )

    # --- Mueller matrix ---
    if config.get("beam_params") is not None:
        require_mapping("beam_params", config["beam_params"])
    selection = resolve_imaging_beam_params(config.get("beam_params"))[
        "mueller_selection"
    ]
    image_params = config.get("image_params", {})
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
        # Without them a correlation does not hold the flux that it measures.
        needed = [0, 15] if len(correlations) == 2 else [0, 5, 10, 15]
        if not np.isin(needed, selection).all():
            raise ValueError(
                f"beam_params['mueller_selection'] must have the elements {needed}, the "
                f"response of {', '.join(correlations)} to themselves, got "
                f"{selection.tolist()}."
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


def check_wide_field_data(
    ps_xdt, img_xds, config, *, largest_w=None, log_warnings=True
):
    """Check that the data of one field fit the image, the beam models and the gridder.

    Nothing is changed. The radius up to which the image uses the beams, and with it the
    phase of the w term, are estimates: from the largest ``|w|`` of all samples, also
    flagged ones, and the power beam of the widest beam model of each Measurement Set. A
    part of the data does not get larger values than all.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with the channels that the image uses, and with
        the sub-datasets ``antenna_xds`` and ``observation_geometry_xds``.
    img_xds : xarray.Dataset
        The image. Its coordinates and its reference direction are read.
    config : mapping
        The parameters of the caller: ``beam_models`` in memory, ``beam_params``,
        ``gridder``, ``clean_mask`` (an array or ``None``),
        ``processing_set_data_group_name``, and ``cycle_control_params`` with the defaults of
        :func:`~astroviper.processing_functions.imaging.utils.cycle_control.complete_cycle_control_params`.
    largest_w : dict of float, optional
        The largest ``|w|`` (m) of each Measurement Set (:func:`largest_abs_w`). ``None``
        (default): from ``uvw``, which is then in memory.
    log_warnings : bool, optional
        False for a function that sees only one channel of many. Its image has the record.

    Returns
    -------
    dict
        The attribute ``measurement_equation`` of the image, with values for JSON:

        - ``prediction``, ``polarization_frame``, ``parallactic_angle_correction`` and
          ``primary_beam``: what they mean, in words,
        - ``parallactic_angle_site``: the one that was used,
        - ``beam_models``: for each one that an antenna has, its ``number`` and ``name``,
          its valid radius ``max_rad_1GHz`` (``None`` for a model without one), the
          largest radius that the image uses, ``largest_used_rad_1GHz``, and whether it
          was ``extrapolated``. Both radii are in rad at 1 GHz, from the direction in
          which the antenna points,
        - ``largest_w_phase``: ``|w| (1 - n)`` at the farthest pixel that the sky model
          can use, in turns.

    Raises
    ------
    KeyError
        If a Measurement Set has no ``observation_geometry_xds``.
    ValueError
        If the image has no reference direction or one in another frame than the data, if
        there is more than one phase centre or it is not the centre of the image, if a
        beam model has other receptors than the data, and if the gridder leaves out a w
        term that is too large.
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
    _check_phase_center(geometry.values(), img_xds, reference)

    beam_models = config["beam_models"]
    beam_params = resolve_imaging_beam_params(config.get("beam_params"))
    clean_mask = config.get("clean_mask")
    limit = config["cycle_control_params"]["primary_beam_limit"]
    if largest_w is None:
        group = config.get("processing_set_data_group_name", "corrected")
        largest_w = {
            ms_name: largest_abs_w(
                ms_xdt[ms_xdt.attrs["data_groups"][group]["uvw"]].values
            )
            for ms_name, ms_xdt in ps_xdt.items()
        }
    used_radius, w_phase = _used_radius_and_w_phase(
        ps_xdt,
        geometry,
        beam_models,
        beam_params,
        # The mask of a user takes the place of the limit.
        limit if clean_mask is None else 0.0,
        _farthest_pixel(img_xds, clean_mask),
        largest_w,
    )
    # Packed without parameters, a model has its own valid radius.
    frequency = float(np.min(img_xds.frequency.values))
    packed_models = pack_beam_models(beam_models, np.array([frequency]))
    for ms_xdt in ps_xdt.values():
        for i_model in used_radius:
            check_receptors(
                packed_models[i_model], polarization_basis(ms_xdt.polarization.values)
            )
    of_beam_models = [
        {
            "number": i_model,
            "name": _name_of_beam_model(beam_models[i_model], packed_models[i_model]),
            "max_rad_1GHz": _finite_or_none(packed_models[i_model]["max_rad_1GHz"]),
            "largest_used_rad_1GHz": float(f"{radius:.4g}"),
            "extrapolated": packed_models[i_model]["kind"] == "aperture"
            and beam_params["beyond_valid_radius"] == "extrapolate"
            and radius > packed_models[i_model]["max_rad_1GHz"],
        }
        for i_model, radius in sorted(used_radius.items())
    ]
    messages = _check_w_phase(
        w_phase,
        config.get("gridder", "anti_alias"),
        "in the clean mask"
        if clean_mask is not None
        else f"where the primary beam is above {limit}",
    )
    messages += [
        _extrapolation(model, frequency)
        for model in of_beam_models
        if model["extrapolated"]
    ]
    if img_xds.sizes["polarization"] == 2:
        messages += _leakage(
            [model["name"] for model in of_beam_models],
            [packed_models[model["number"]] for model in of_beam_models],
            beam_params["mueller_selection"],
        )
    if log_warnings:
        import toolviper.utils.logger as logger

        for message in messages:
            logger.warning(message)
    return {
        "prediction": "direct sum over the pixels of the sky model",
        "polarization_frame": "north at the pixel",
        "parallactic_angle_correction": "assumed: each antenna at its phase centre",
        "parallactic_angle_site": ", ".join(
            sorted({xds.attrs["parallactic_angle_site"] for xds in geometry.values()})
        ),
        "primary_beam": "min(sigma_I) / sigma_I of inv(D) N inv(D)^T",
        "beam_models": of_beam_models,
        "largest_w_phase": float(f"{w_phase:.3g}"),
    }


def largest_abs_w(uvw):
    """Largest ``|w|`` (m) of ``uvw`` ([..., 3], m); 0 if no value is finite."""
    w = np.abs(uvw[..., 2])
    return float(np.max(w, initial=0.0, where=np.isfinite(w)))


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
            "image. Select the data of one."
        )
    raise ValueError(
        "The centre of the image must be the phase centre of the data, but it is "
        f"{distance:.3g} cells away: image_params['phase_direction'] must be "
        f"{ra_dec[0].tolist()} rad ({frame}), got {direction.tolist()}."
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


def _used_radius_and_w_phase(
    ps_xdt, geometry, beam_models, beam_params, limit, farthest, largest_w
):
    """The largest radius (rad at 1 GHz) that the image uses of each beam model that an
    antenna has, by its number, and the largest ``|w| (1 - n)`` (turns).

    ``limit`` is that of the primary beam and ``farthest`` (rad) the farthest pixel.
    """
    models_of, pointing_offset = {}, {}
    for ms_name, xds in geometry.items():
        antennas = np.unique(np.concatenate(baseline_antennas(ps_xdt[ms_name])))
        beam_model_map = xds.BEAM_MODEL_MAP.values
        beam_model_map = check_beam_model_map(
            beam_model_map, len(beam_models), beam_model_map.size
        )
        models_of[ms_name] = np.unique(beam_model_map[antennas]).tolist()
        # A few antennas that point elsewhere do not make the image larger.
        offset = direction_offset(
            xds.PHASE_CENTER_RA_DEC.values[:, None],
            xds.POINTING_RA_DEC.values[:, antennas],
        )
        offset = np.hypot(offset[..., 0], offset[..., 1])
        pointing_offset[ms_name] = float(np.quantile(offset, 0.9))
    farthest_from_pointing = farthest + max(pointing_offset.values())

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
    for ms_name, offset in pointing_offset.items():
        frequency = ps_xdt[ms_name].frequency.values
        # Within one step of the frequency the radius is proportional to the wavelength.
        # The steps do not depend on the data: a task finds for its channels what an
        # application found with all.
        steps, step_of_channel = np.unique(
            np.round(np.log(frequency) / _FREQUENCY_STEP), return_inverse=True
        )
        radius = np.zeros(frequency.size)
        for i_model in models_of[ms_name]:
            of_model = np.array([beam_radius(i_model, step) for step in steps])
            of_model = (of_model * np.exp(_FREQUENCY_STEP * steps))[step_of_channel]
            of_model = np.minimum(of_model / frequency, farthest + offset)
            used_radius[i_model] = max(
                used_radius.get(i_model, 0.0), float(np.max(of_model * frequency / 1e9))
            )
            radius = np.maximum(radius, of_model)
        radius = np.minimum(radius + offset, min(farthest, 1.0))
        turns = largest_w[ms_name] * frequency / SPEED_OF_LIGHT
        turns = turns * (1.0 - np.sqrt(1.0 - radius**2))
        w_phase = max(w_phase, float(np.max(turns)))
    return used_radius, w_phase


def _beam_radius(beam_model, beam_params, frequency, limit, farthest):
    """Radius (rad) around the pointing from which on the power beam at ``frequency`` (Hz)
    is below ``limit`` of its peak, at most a little more than ``farthest`` (rad)."""
    packed_model = pack_beam_models(
        [beam_model],
        np.array([frequency]),
        beam_params["frequency_interpolation"],
        beam_params["beyond_valid_radius"],
    )[0]
    diameter = (
        2.0 * np.max(packed_model["radius"] * np.maximum(packed_model["axis_ratio"], 1))
        if packed_model["kind"] == "aperture"
        else packed_model["dish_diameter"]
    )
    # 20 points in the width of a sidelobe, up to 2 % more than the farthest radius: so
    # that the radius can be scaled to the other frequencies of the step.
    step = 0.05 * SPEED_OF_LIGHT / (frequency * diameter)
    radius = step * np.arange(np.ceil(1.02 * farthest / step) + 1)
    angle = np.arange(16) * np.pi / 8.0
    lm = radius[:, None, None] * np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    jones = sample_jones(
        packed_model, lm.reshape(-1, 2), np.array([frequency]), np.pi / 4
    )
    power = np.sum(np.abs(jones) ** 2, axis=(1, 2)).reshape(radius.size, angle.size)
    power = power.max(axis=1) / power.max()
    last = np.flatnonzero(power >= limit)[-1]
    found = radius[last]
    if last < radius.size - 1:
        found = np.interp(limit, power[[last + 1, last]], radius[[last + 1, last]])
    # A beam that is cut ends at its own radius, between two of the points.
    return float(min(found, packed_model["max_rad_1GHz"] * 1e9 / frequency))


def _check_w_phase(w_phase, gridder, where):
    """Refuse a gridder that leaves out a large w term, of ``w_phase`` turns. The list has
    the warning of a smaller one."""
    if check_gridder(gridder).applies_w_term or w_phase <= W_PHASE_WARNING:
        return []
    found = (
        f"gridder={gridder!r} leaves out the w term, whose phase reaches {w_phase:.2g} "
        f"turns {where}"
    )
    if w_phase > W_PHASE_LIMIT:
        raise ValueError(
            f"{found}. It must be at most {W_PHASE_LIMIT}, or the cycles do not "
            "converge. Use gridder='w_projection'."
        )
    return [
        f"{found}. Above {W_PHASE_WARNING} the cycles are slow and the sky model can keep "
        "false components. gridder='w_projection' has the w term."
    ]


def _extrapolation(model, frequency):
    """The warning of a beam model that is used beyond its valid radius. ``model`` is its
    entry in the record; the radii of the text are those at ``frequency`` (Hz)."""
    to_arcmin = np.degrees(60.0) * 1e9 / frequency
    return (
        f"The beam model {model['number']} ({model['name']}) is for a radius of "
        f"{model['max_rad_1GHz'] * to_arcmin:.3g} arcmin at {frequency / 1e9:.4g} GHz, and "
        f"the image uses it to {model['largest_used_rad_1GHz'] * to_arcmin:.3g} arcmin. "
        "Beyond the first radius it is extrapolated."
    )


def _leakage(names, packed_models, selection):
    """The warning, in a list, of an image with two of the four Stokes parameters if a
    beam model has a response to the other two, and the selection of its elements, too."""
    if not np.isin([1, 2, 13, 14], selection).any():
        return []
    with_leakage = []
    for name, packed_model in zip(names, packed_models, strict=True):
        if packed_model["kind"] == "aperture":
            coefficients = np.abs(packed_model["coefficients"])
            if coefficients[..., 1:3].max() > 1e-6 * coefficients.max():
                with_leakage.append(name)
    if not with_leakage:
        return []
    return [
        f"The beam models {', '.join(with_leakage)} have leakage. The image has two Stokes "
        "parameters, and what leaks into them from the other two stays in it. Image I, Q, "
        "U and V."
    ]


def _name_of_beam_model(beam_model, packed_model):
    """What the record calls a beam model: the group of its store, or what it describes."""
    if packed_model["kind"] == "analytic":
        return f"{packed_model['func']}, {packed_model['dish_diameter']:g} m"
    if "source" in beam_model.encoding:
        return os.path.basename(beam_model.encoding["source"].rstrip("/"))
    return " ".join(
        str(beam_model.attrs[key])
        for key in ("telescope_name", "antenna_type")
        if key in beam_model.attrs
    )


def _finite_or_none(value):
    """A float for JSON, which has no infinity."""
    return float(value) if np.isfinite(value) else None
