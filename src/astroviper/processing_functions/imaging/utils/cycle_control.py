"""
Cycle Control Module for Deconvolution Algorithms

This module implements cycle control logic for deconvolution processes,
adapted from CASA's iteration control implementation in _gclean.py and
imager_return_dict.py. It has been streamlined to work with AstroViper's
imaging_dict structure while retaining all original functionality.

Cycle control is the stop test between the residual update and the model
update, made on the residual the residual update has just made: it decides
whether a plane gets another imaging cycle and sets the limits of its next
model update. Iteration control is the stop test inside the model update,
made by the deconvolver at every iteration against those limits
(``max_iter_per_cycle_updated``, ``threshold_per_cycle``).

Per-plane cycle control
----------------------------
All cycle control is performed independently for every
``(time, chan(frequency), pol)`` plane. Concretely:

- ``max_iter_remaining`` is a per-plane array of the iterations left of
  ``max_iter`` (``cycle_control_state["max_iter_remaining"]``, shape
  ``(ntime, nchan, npol)``);
- every stopping criterion (zero mask, iteration limit, threshold, residual
  entropy, imaging cycle limit, no progress) is evaluated per plane, and
  each plane carries its own stop code;
- thresholds may differ per plane — :func:`per_plane_threshold_per_cycle`
  produces a per-plane threshold_per_cycle array, and the deconvolvers accept
  per-plane ``max_iter_per_cycle_updated`` and ``threshold_per_cycle`` arrays.

The one coupling is ``polarization_threshold_fraction`` (default 0, off): it
raises the ``threshold_per_cycle`` of a plane to a fraction of the highest level
of the polarization planes of its time and channel
(:func:`per_plane_threshold_per_cycle`). A plane can then wait for a brighter one
(:func:`record_model_update`). The fraction gets smaller when the highest level
does not fall any more (:func:`_follow_levels`), and the no progress stop ends the
planes that wait once no plane of their time and channel can be cleaned any more
(:func:`check_convergence`).

The imaging cycle loop continues while *any* plane is still active.
"""

import math
from collections import namedtuple
from typing import Any

import numpy as np

from astroviper.processing_functions.image_analysis import image_statistics as imgstats
from astroviper.processing_functions.image_analysis.make_mask import (
    primary_beam_of_noise,
    primary_beam_support,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.imaging.utils.cycle_control_heuristics import (
    EXTRA_CYCLES,
    NOISY_CYCLE_SAFETY,
    POLARIZATION_THRESHOLD_FRACTION,
    THRESHOLD_TOLERANCE,
    WIDE_FIELD_CYCLE_CONTROL,
    predicted_imaging_cycles,
)
from astroviper.processing_functions.imaging.utils.imaging_dict import (
    CHI_SQUARED_FIELDS,
    FIELD_ACCUM,
    ITERATION_HISTORY_FIELDS,
    Key,
    add_to_imaging_dict,
    ends_with_stop_test,
    matches,
    select_from_imaging_dict,
)

# Stop codes matching CASA's implementation
# See: https://casadocs.readthedocs.io/en/stable/notebooks/synthesis_imaging.html#Returned-Dictionary
# CASA Source: imager_return_dict.py:9-10, lines 463-565
#
# StopCode(imaging, model_update) separates the reason a plane's imaging cycles
# ended from the reason its last model update ended, using CASA's stop code
# numbering for both.

StopCode = namedtuple("StopCode", ["imaging", "model_update"])

# Imaging cycle stop codes (global convergence)
IMAGING_CONTINUE = 0  # Continue imaging cycles
IMAGING_MAX_ITER = 1  # Reached total iteration limit (max_iter)
IMAGING_THRESHOLD = 2  # Peak residual below global threshold
IMAGING_NO_PROGRESS = 4  # Model updates subtract nothing from the plane
IMAGING_DIVERGENCE = 5  # Model update, residual, model step or chi squared diverged
IMAGING_ZERO_MASK = 7  # Zero mask (no valid pixels)
IMAGING_MAX_CYCLES = 9  # Reached imaging cycle limit (max_cycles)
IMAGING_ENTROPY = 10  # Entropy of the residual passed its maximum (entropy_stop)

# Model update stop codes (per-cycle convergence): the iteration control stop
# code the deconvolver reports for every plane (deconvolvers/include/
# plane_stop_test.hpp)
MODEL_UPDATE_CONTINUE = 0  # No model update ran (no iterations allotted)
MODEL_UPDATE_MAX_ITER_PER_CYCLE = (
    1  # Reached per-cycle iteration limit (max_iter_per_cycle_updated)
)
MODEL_UPDATE_THRESHOLD_PER_CYCLE = 2  # Peak residual below threshold_per_cycle
MODEL_UPDATE_DIVERGENCE = 4  # Divergence detected by the deconvolver
MODEL_UPDATE_ALGORITHM = 5  # A stop test of the deconvolver itself (Asp)

# A plane from which the model update subtracted nothing keeps its residual, so
# a second identical imaging cycle would follow, and a third. After this many
# such model updates in a row the plane is stopped with IMAGING_NO_PROGRESS.
NO_PROGRESS_MODEL_UPDATES = 2

# The highest level of the polarization planes of a channel falls when it gets below this
# part of its lowest value so far. A model update that reaches its threshold_per_cycle
# lowers it to the PSF fraction, which is at most 0.8 by default.
CHANNEL_LEVEL_FALL = 0.8
# While it does not fall, polarization_threshold_fraction is halved, but not below this. In
# a test with very extended emission 0.1 from the first model update on gave the smallest
# errors in Q and U, and V got no false flux.
LOWEST_POLARIZATION_THRESHOLD_FRACTION = 0.1
# After so many residual updates without a fall the lowest fraction is in use, whatever the
# given one is: the first of them costs nothing, and each other one halves the fraction.
_UPDATES_TO_LOWEST_FRACTION = 1 + math.ceil(
    -math.log2(LOWEST_POLARIZATION_THRESHOLD_FRACTION)
)

# max_cycles="auto": the limit is predicted from the dirty image (see
# resolve_max_cycles).
AUTO_MAX_CYCLES = "auto"

# Stop code descriptions for imaging cycle codes
IMAGING_STOP_DESCRIPTIONS = {
    IMAGING_CONTINUE: "Continue imaging cycles",
    IMAGING_MAX_ITER: "Reached max_iter",
    IMAGING_THRESHOLD: "Reached threshold (peak residual within the mask)",
    IMAGING_NO_PROGRESS: "No progress (model updates subtract nothing)",
    IMAGING_DIVERGENCE: "Imaging cycles diverged",
    IMAGING_ZERO_MASK: "Zero mask",
    IMAGING_MAX_CYCLES: "Reached max_cycles",
    IMAGING_ENTROPY: "Residual entropy passed its maximum",
}

# What planes did that stopped for different reasons, in the order of the description: first
# the reasons that the user can change something about.
_WHAT_PLANES_DID = {
    IMAGING_MAX_ITER: "reached max_iter",
    IMAGING_MAX_CYCLES: "reached max_cycles",
    IMAGING_DIVERGENCE: "diverged",
    IMAGING_NO_PROGRESS: "made no progress",
    IMAGING_ENTROPY: "passed the maximum of the residual entropy",
    IMAGING_THRESHOLD: "reached the threshold",
    IMAGING_ZERO_MASK: "had an empty mask",
}

# Stop code descriptions for model update codes
MODEL_UPDATE_STOP_DESCRIPTIONS = {
    MODEL_UPDATE_CONTINUE: "No model update ran",
    MODEL_UPDATE_MAX_ITER_PER_CYCLE: "Reached max_iter_per_cycle_updated",
    MODEL_UPDATE_THRESHOLD_PER_CYCLE: "Reached threshold_per_cycle",
    MODEL_UPDATE_DIVERGENCE: "Possible divergence detected",
    MODEL_UPDATE_ALGORITHM: "Stopped by a test of the deconvolver itself",
}


# ============================================================================
# imaging_dict Utility Functions
# ============================================================================


def _validate_imaging_dict_selection(
    imaging_dict: dict,
    selected: Any,
    time: int | None = None,
    pol: int | None = None,
    chan: int | None = None,
) -> None:
    """
    Validate that select_from_imaging_dict() returned data when explicit
    filters were provided.

    Raises KeyError if explicit time/pol/chan values were specified but
    no matching entries exist in the imaging_dict.

    Parameters:
    -----------
    imaging_dict : dict
        The imaging_dict that was queried
    selected : Any
        Result from select_from_imaging_dict()
    time, pol, chan : Optional[int]
        The filter values that were used

    Raises:
    -------
    KeyError
        If explicit filters were specified but no matches found
    """
    # Only validate when at least one filter is explicitly specified
    has_explicit_filter = any(x is not None for x in (time, pol, chan))

    if not has_explicit_filter:
        return  # Wildcard behavior - no validation needed

    # Check if selection returned no results
    no_results = selected is None or (isinstance(selected, list) and len(selected) == 0)

    if no_results:
        # Build descriptive error message
        filter_parts = []
        if time is not None:
            filter_parts.append(f"time={time}")
        if pol is not None:
            filter_parts.append(f"pol={pol}")
        if chan is not None:
            filter_parts.append(f"chan={chan}")

        filter_str = ", ".join(filter_parts)

        # Get available keys for the error message
        available_keys = list(imaging_dict.keys())
        if len(available_keys) == 0:
            available_str = "imaging_dict is empty"
        elif len(available_keys) <= 10:
            available_str = f"Available keys: {available_keys}"
        else:
            available_str = f"Available keys (first 10 of {len(available_keys)}): {available_keys[:10]}"

        raise KeyError(f"No entries found for {filter_str}. {available_str}")


def _select_entries(imaging_dict, time, pol, chan):
    """The entries of the planes that match ``time``, ``pol`` and ``chan``, as a list.

    Raises the KeyError of :func:`_validate_imaging_dict_selection` for an
    explicit selection that matches no plane.
    """
    selected = select_from_imaging_dict(imaging_dict, time=time, pol=pol, chan=chan)
    _validate_imaging_dict_selection(imaging_dict, selected, time, pol, chan)
    if not isinstance(selected, list):
        selected = [selected] if selected is not None else []
    return selected


def _sum_latest(imaging_dict, field, time, pol, chan):
    """Sum of the latest values of ``field`` over the selected planes, from 0.0.

    A plane whose ``field`` is an empty list is left out.
    """
    total = 0.0
    for entry in _select_entries(imaging_dict, time, pol, chan):
        if entry is not None and field in entry:
            # A history is a list; a single value is its only entry.
            value = entry[field]
            if isinstance(value, list):
                if len(value) == 0:
                    continue
                # Use latest value (last in list)
                value = value[-1]
            total += value
    return total


def merge_imaging_dicts(
    imaging_dicts: list[dict],
    merge_strategy: str = "update",
) -> dict:
    """
    Merge multiple imaging_dict objects into a single imaging_dict.

    This is essential for dask workflows where each node processes a subset
    of (time, pol, chan) combinations and returns its own imaging_dict. Before
    making cycle control decisions, we need to merge all results.

    Merge Strategies:
    -----------------
    - "update" (default): Merge dictionaries at the value level if keys conflict. For
      FIELD_ACCUM fields (peakres, iter_done, etc.), concatenates history lists.
      For FIELD_SINGLE_VALUE fields, replaces with latest value. Use when
      different nodes may update different fields for the same plane.

    - "latest": If the same (time, pol, chan) key appears in multiple dicts,
      keep the value from the last dict in the list. Use when dicts represent
      sequential updates.

    - "error": Raise an error if any (time, pol, chan) key appears in multiple
      dicts. Use when each node should process unique planes.

    Parameters:
    -----------
    imaging_dicts : list of dict
        List of imaging_dict objects to merge

    merge_strategy : str, optional
        Strategy for handling conflicting keys. Options:
        - "update" (default): Merge value dicts, later entries overwrite earlier
        - "error": Raise error on conflicts
        - "latest": Use value from last dict with this key

    Returns:
    --------
    merged : dict
        Merged imaging_dict containing all data from input dicts

    Raises:
    -------
    ValueError
        If merge_strategy is "error" and conflicting keys are found

    Example:
    --------
    >>> # Dask workflow: 3 workers process different channels
    >>> rd1 = {}
    >>> add_to_imaging_dict(rd1, {'peakres': 0.5, 'iter_done': 100}, time=0, pol=0, chan=0)
    >>>
    >>> rd2 = {}
    >>> add_to_imaging_dict(rd2, {'peakres': 0.3, 'iter_done': 120}, time=0, pol=0, chan=1)
    >>>
    >>> rd3 = {}
    >>> add_to_imaging_dict(rd3, {'peakres': 0.4, 'iter_done': 110}, time=0, pol=0, chan=2)
    >>>
    >>> # Merge results
    >>> merged = merge_imaging_dicts([rd1, rd2, rd3])
    >>> # merged now has 3 entries, one for each channel
    """
    from astroviper.processing_functions.imaging.config_check.param_check_driver_workflow import (
        check_imaging_merge_strategy,
    )

    check_imaging_merge_strategy(merge_strategy)
    if not imaging_dicts:
        return {}

    merged = {}

    for rd in imaging_dicts:
        for key, value in rd.items():
            if key in merged:
                # Key conflict - apply merge strategy
                if merge_strategy == "latest":
                    # Overwrite with latest value
                    merged[key] = value
                elif merge_strategy == "error":
                    raise ValueError(
                        f"Conflicting key found during merge: {key}. "
                        f"Use merge_strategy='latest' or 'update' to handle conflicts."
                    )
                elif merge_strategy == "update":
                    # Merge dictionaries - handle FIELD_ACCUM specially
                    if isinstance(merged[key], dict) and isinstance(value, dict):
                        # Merge field by field, concatenating lists for FIELD_ACCUM
                        for field, field_value in value.items():
                            if field in FIELD_ACCUM:
                                if field in merged[key]:
                                    existing = merged[key][field]

                                    if not isinstance(existing, list):
                                        existing = [existing]
                                    if not isinstance(field_value, list):
                                        field_value = [field_value]

                                    merged[key][field] = existing + field_value
                                else:
                                    # First occurrence - ensure it's a list
                                    merged[key][field] = (
                                        field_value
                                        if isinstance(field_value, list)
                                        else [field_value]
                                    )
                            else:
                                # Single-value field - replace
                                merged[key][field] = field_value
                    else:
                        merged[key] = value
            else:
                # No conflict - just add
                merged[key] = value

    return merged


def get_peak_residual_from_imaging_dict(
    imaging_dict: dict,
    use_mask: bool = True,
    time: int | None = None,
    pol: int | None = None,
    chan: int | None = None,
) -> float:
    """
    Extract peak residual from imaging_dict structure.

    This adapts CASA's get_peakres() from imager_return_dict.py
    to work with AstroViper's imaging_dict which uses (time, pol, chan) indexing.

    Parameters:
    -----------
    imaging_dict : dict
        imaging_dict containing deconvolution statistics

    use_mask : bool, optional
        If True, use 'peakres' (masked). If False, use 'peakres_nomask' (default: True)

    time : int, optional
        Filter by specific time index (None = all times)

    pol : int, optional
        Filter by specific polarization index (None = all pols)

    chan : int, optional
        Filter by specific channel index (None = all chans)

    Returns:
    --------
    peak_residual : float
        Maximum peak residual across selected planes (latest value from history)
        Returns 0.0 if no valid data found
    """
    selected = _select_entries(imaging_dict, time, pol, chan)

    peak = 0.0
    key = "peakres" if use_mask else "peakres_nomask"

    for entry in selected:
        if entry is not None and key in entry:
            value = entry[key]
            if isinstance(value, list):
                if len(value) == 0:
                    continue
                # Use latest value (last in list)
                value = value[-1]

            # Only consider planes with valid mask when using mask
            if use_mask and "masksum" in entry:
                masksum = entry["masksum"]
                # Handle masksum as list or single value
                if isinstance(masksum, list):
                    masksum = masksum[-1] if len(masksum) > 0 else 0
                if masksum == 0:
                    continue

            peak = max(peak, abs(value))

    return peak


def get_masksum_from_imaging_dict(
    imaging_dict: dict,
    time: int | None = None,
    pol: int | None = None,
    chan: int | None = None,
) -> float:
    """
    Calculate total mask sum from imaging_dict structure.

    Parameters:
    -----------
    imaging_dict : dict
        imaging_dict containing mask statistics

    time : int, optional
        Filter by specific time index (None = all times)

    pol : int, optional
        Filter by specific polarization index (None = all pols)

    chan : int, optional
        Filter by specific channel index (None = all chans)

    Returns:
    --------
    total_masksum : float
        Sum of latest mask values across selected planes
        Returns 0.0 if no mask data found
    """
    return _sum_latest(imaging_dict, "masksum", time, pol, chan)


def get_iterations_done_from_imaging_dict(
    imaging_dict: dict,
    time: int | None = None,
    pol: int | None = None,
    chan: int | None = None,
) -> int:
    """
    Calculate total iterations done from imaging_dict structure.

    Parameters:
    -----------
    imaging_dict : dict
        imaging_dict containing iteration statistics

    time : int, optional
        Filter by specific time index (None = all times)

    pol : int, optional
        Filter by specific polarization index (None = all pols)

    chan : int, optional
        Filter by specific channel index (None = all chans)

    Returns:
    --------
    total_iterations : int
        Sum of all iterations done across entire history and selected planes
    """
    selected = _select_entries(imaging_dict, time, pol, chan)

    total_iters = 0
    for entry in selected:
        if entry is not None and "iter_done" in entry:
            # A history is a list; a single value is its only entry.
            value = entry["iter_done"]
            if isinstance(value, list):
                # Sum entire history
                total_iters += sum(value)
            else:
                total_iters += value

    return total_iters


def get_max_psf_sidelobe_from_imaging_dict(
    imaging_dict: dict,
    time: int | None = None,
    pol: int | None = None,
    chan: int | None = None,
) -> float:
    """
    Extract maximum PSF sidelobe level from imaging_dict.

    This should be populated by psf_fitting.py analysis and stored
    in the imaging_dict as 'max_psf_sidelobe'.

    Parameters:
    -----------
    imaging_dict : dict
        imaging_dict containing PSF analysis results

    time : int, optional
        Filter by specific time index (None = all times)

    pol : int, optional
        Filter by specific polarization index (None = all pols)

    chan : int, optional
        Filter by specific channel index (None = all chans)

    Returns:
    --------
    max_sidelobe : float
        Maximum PSF sidelobe level across selected planes
        Returns 0.2 (conservative default) if not found
    """
    selected = _select_entries(imaging_dict, time, pol, chan)

    max_sidelobe = 0.0
    found_any = False

    for entry in selected:
        if entry is not None and "max_psf_sidelobe" in entry:
            max_sidelobe = max(max_sidelobe, entry["max_psf_sidelobe"])
            found_any = True

    # If no PSF sidelobe info found, return conservative default
    if not found_any:
        return 0.2  # Typical value for real observations

    return max_sidelobe


def get_model_flux_from_imaging_dict(
    imaging_dict: dict,
    time: int | None = None,
    pol: int | None = None,
    chan: int | None = None,
) -> float:
    """
    Extract cumulative model flux from imaging_dict structure.

    The 'model_flux' field tracks the cumulative flux in the CLEAN model
    at each imaging cycle. This function returns the latest (most recent)
    cumulative flux value from the history.

    **History Tracking**: The model_flux field is history-tracked (stored as
    a list). This function returns the latest value, which represents the
    current total flux in the model.

    Parameters:
    -----------
    imaging_dict : dict
        imaging_dict containing deconvolution statistics

    time : int, optional
        Filter by specific time index (None = all times)

    pol : int, optional
        Filter by specific polarization index (None = all pols)

    chan : int, optional
        Filter by specific channel index (None = all chans)

    Returns:
    --------
    model_flux : float
        Latest cumulative model flux across selected planes (Jy)
        Returns 0.0 if no valid data found

    Examples:
    ---------
    >>> rd = {}
    >>> add_to_imaging_dict(rd, {'model_flux': 1.5}, time=0, pol=0, chan=0)
    >>> add_to_imaging_dict(rd, {'model_flux': 2.3}, time=0, pol=0, chan=0)
    >>> get_model_flux_from_imaging_dict(rd, time=0, pol=0, chan=0)
    2.3  # Latest cumulative flux
    """
    return _sum_latest(imaging_dict, "model_flux", time, pol, chan)


ENTROPY_PARAM_DEFAULTS = {
    "entropy_stop": False,
    "entropy_max_snr": 6.0,
    "entropy_spatial_bins": 7,
    "entropy_flux_bins": 10,
}


def validate_entropy_params(cycle_control_params):
    """Entropy stop parameters of ``cycle_control_params``, with defaults.

    Parameters
    ----------
    cycle_control_params : dict or None
        Cycle control parameters. The keys ``entropy_stop``,
        ``entropy_max_snr``, ``entropy_spatial_bins`` and
        ``entropy_flux_bins`` are read; a missing key takes its default
        (``False``, ``6.0``, ``7`` and ``10``).

    Returns
    -------
    entropy_stop : bool
        Whether the entropy of the residual stops the imaging cycles.
    entropy_max_snr : float
        Ratio of the peak to the RMS of the residual below which the entropy
        is followed.
    entropy_spatial_bins : int
        Spatial bins per image axis.
    entropy_flux_bins : int
        Flux bins per unit of RMS.

    Raises
    ------
    ValueError
        If ``entropy_stop`` is not a bool, ``entropy_max_snr`` is not a
        positive number, or a number of bins is not a positive integer.
    """
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_entropy_controls,
    )

    params = {**ENTROPY_PARAM_DEFAULTS, **(cycle_control_params or {})}
    entropy = {name: params[name] for name in ENTROPY_PARAM_DEFAULTS}
    try:
        check_entropy_controls(entropy)
    except TypeError as error:
        raise ValueError(str(error)) from error
    return (
        bool(params["entropy_stop"]),
        float(params["entropy_max_snr"]),
        int(params["entropy_spatial_bins"]),
        int(params["entropy_flux_bins"]),
    )


def can_have_point_sources(image_params, output_image_format="zarr"):
    """Whether the sky model of an image can have a list of point sources.

    The list needs Stokes I, where the sources are found, and an image with one time. FITS
    files have no place for it, and the image of the sky model alone lacks its sources.

    Parameters
    ----------
    image_params : dict
        ``time_coords`` and ``polarization_coords`` as for the imaging applications. What is
        missing does not count.
    output_image_format : str, optional
        ``"zarr"`` or ``"fits"``.

    Returns
    -------
    bool
    """
    return (
        output_image_format != "fits"
        and np.size(image_params.get("time_coords", 0)) == 1
        and "I" in image_params.get("polarization_coords", ["I"])
    )


def complete_cycle_control_params(
    cycle_control_params, wide_field, deconvolver=None, has_point_sources=True
):
    """The cycle controls with the defaults that depend on the beam models.

    All layers need the same values, so each calls this function at its entry. The
    other defaults are those of the functions that read them.

    Parameters
    ----------
    cycle_control_params : dict
    wide_field : bool
        Whether the imager has ``beam_models``.
    deconvolver : str, optional
        The deconvolver of the model updates. It gets no control that only another one
        takes, because the checks refuse these. ``None`` (default): all controls.
    has_point_sources : bool, optional
        Whether the sky model can have a list of point sources
        (:func:`can_have_point_sources`). If not, ``max_point_sources`` is 0 by default.

    Returns
    -------
    dict
        A new dict. With ``wide_field`` the keys of
        :data:`~astroviper.processing_functions.imaging.utils.cycle_control_heuristics.WIDE_FIELD_CYCLE_CONTROL`
        that are missing have the values from there. But a missing ``refinement_fraction``
        is ``None`` without a ``threshold`` above 0 for every plane: the cycles do not end at
        the noise then, and two levels clean more of it than one.
    """
    defaults = dict(WIDE_FIELD_CYCLE_CONTROL) if wide_field else {}
    if wide_field and not np.all(cycle_control_params.get("threshold", 0)):
        defaults["refinement_fraction"] = None
    if wide_field and not has_point_sources:
        defaults["max_point_sources"] = 0
    if deconvolver in DECONVOLVERS:
        own_controls = DECONVOLVERS[deconvolver].own_controls
        for other in DECONVOLVERS.values():
            for name in set(other.own_controls).difference(own_controls):
                defaults.pop(name, None)
    return {**defaults, **cycle_control_params}


def make_cycle_control_state_from_params(cycle_control_params):
    """Build a cycle control state from the complete cycle control mapping."""
    entropy_stop, entropy_max_snr, entropy_spatial_bins, entropy_flux_bins = (
        validate_entropy_params(cycle_control_params)
    )
    return make_cycle_control_state(
        max_iter=cycle_control_params["max_iter"],
        max_cycles=cycle_control_params["max_cycles"],
        threshold_sigma=cycle_control_params.get("threshold_sigma", 0.0),
        threshold=cycle_control_params["threshold"],
        gain=cycle_control_params["gain"],
        psf_sidelobe_factor=cycle_control_params["psf_sidelobe_factor"],
        min_psf_fraction=cycle_control_params["min_psf_fraction"],
        max_psf_fraction=cycle_control_params["max_psf_fraction"],
        max_iter_per_cycle=cycle_control_params["max_iter_per_cycle"],
        entropy_stop=entropy_stop,
        entropy_max_snr=entropy_max_snr,
        entropy_spatial_bins=entropy_spatial_bins,
        entropy_flux_bins=entropy_flux_bins,
        max_cycles_divergence=cycle_control_params.get("max_cycles_divergence", -1),
        threshold_tolerance=cycle_control_params.get(
            "threshold_tolerance",
            THRESHOLD_TOLERANCE,
        ),
        polarization_threshold_fraction=cycle_control_params.get(
            "polarization_threshold_fraction",
            POLARIZATION_THRESHOLD_FRACTION,
        ),
        refinement_fraction=cycle_control_params.get("refinement_fraction"),
    )


def _is_auto_max_cycles(max_cycles):
    """True for a ``max_cycles`` that is still ``"auto"`` (not resolved)."""
    return isinstance(max_cycles, str) and max_cycles == AUTO_MAX_CYCLES


def validate_max_cycles(max_cycles, max_psf_fraction=None):
    """``max_cycles`` checked: an integer of at least -1, or ``"auto"``.

    Parameters
    ----------
    max_cycles : int or str
        Maximum number of imaging cycles, ``-1`` for no limit, or ``"auto"``
        to predict it from the dirty image
        (:func:`resolve_max_cycles`). An integral float
        (``5.0``) is taken as the integer.
    max_psf_fraction : float, optional
        The upper clamp of the PSF fraction, which ``"auto"`` needs below 1
        (the cycles needed to clean down grow without bound as the PSF
        fraction approaches 1). Not checked when omitted.

    Returns
    -------
    int or str
        ``max_cycles`` as an ``int``, or ``"auto"``.

    Raises
    ------
    ValueError
        For anything else: a float that is not an integer, a bool, an integer
        below -1 or any other string; or for ``"auto"`` with a
        ``max_psf_fraction`` of 1 or more.
    """
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_max_cycles,
    )

    try:
        check_max_cycles(max_cycles, max_psf_fraction, allow_integral_float=True)
    except TypeError as error:
        raise ValueError(str(error)) from error
    return max_cycles if _is_auto_max_cycles(max_cycles) else int(max_cycles)


def validate_threshold_tolerance(threshold_tolerance):
    """``threshold_tolerance`` checked: a finite number >= 0.

    Parameters
    ----------
    threshold_tolerance : float
        Relative tolerance of the threshold stop
        (:func:`check_convergence`).

    Returns
    -------
    float
        ``threshold_tolerance`` as a ``float``.

    Raises
    ------
    ValueError
        For a bool, anything that is not a number, NaN, infinity or a value
        below 0.
    """
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_nonnegative,
    )

    try:
        check_nonnegative("threshold_tolerance", threshold_tolerance, scalar=True)
    except TypeError as error:
        raise ValueError(str(error)) from error
    return float(threshold_tolerance)


# ============================================================================
# Cycle Control State
# ============================================================================


def make_cycle_control_state(
    max_iter: int = 1000,
    max_cycles: int | str = -1,
    threshold: float = 0.0,
    gain: float = 0.1,
    psf_sidelobe_factor: float = 1.0,
    min_psf_fraction: float = 0.05,
    max_psf_fraction: float = 0.8,
    max_iter_per_cycle: int = -1,
    threshold_sigma: float = 0.0,
    entropy_stop: bool = False,
    entropy_max_snr: float = 6.0,
    entropy_spatial_bins: int = 7,
    entropy_flux_bins: int = 10,
    max_cycles_divergence: int = -1,
    threshold_tolerance: float = THRESHOLD_TOLERANCE,
    polarization_threshold_fraction: float = POLARIZATION_THRESHOLD_FRACTION,
    refinement_fraction: float | None = None,
):
    """
    Make the cycle control state from deconvolution parameters.

    The cycle control functions extract needed statistics (peak residual,
    masksum, iterations done, etc.) from imaging_dict internally, so callers
    don't need to manually pass individual values.

    Parameters:
    -----------
    max_iter : int, optional
        Maximum CLEAN iterations for ONE plane, summed over all
        imaging cycles (default: 1000). Every plane is seeded
        with this full value; no budget is shared or split between
        planes. This is the deliberate difference from CASA's
        image-wide ``niter``.

    max_cycles : int or str, optional
        Maximum number of imaging cycles (default: -1 for unlimited), or
        ``"auto"`` to predict it from the dirty image (see
        :func:`resolve_max_cycles`). An integral float (``5.0``) is taken
        as the integer.

    threshold : float, optional
        Global stopping threshold in Jy (default: 0.0)

    gain : float, optional
        CLEAN loop gain, range (0, 1] (default: 0.1)

    psf_sidelobe_factor : float, optional
        Multiplier for adaptive threshold_per_cycle (default: 1.0)

    min_psf_fraction : float, optional
        Minimum PSF sidelobe fraction (default: 0.05)

    max_psf_fraction : float, optional
        Maximum PSF sidelobe fraction (default: 0.8)

    max_iter_per_cycle : int, optional
        Max iterations per model update (default: -1)

    threshold_sigma : float, optional
        N-sigma threshold for stopping (default: 0.0, disabled)

    entropy_stop : bool, optional
        Stop the imaging cycles of a plane once the entropy of its
        residual has passed its maximum (default: False)

    entropy_max_snr : float, optional
        Ratio of the peak to the RMS of the residual below which the
        entropy is followed (default: 6.0)

    entropy_spatial_bins : int, optional
        Spatial bins per image axis of the entropy (default: 7)

    entropy_flux_bins : int, optional
        Flux bins per unit of RMS of the entropy (default: 10)

    max_cycles_divergence : int, optional
        Stop a plane once this many of its model updates in a row ended
        diverged (default: -1, disabled; which ones count:
        :func:`record_model_update`)

    threshold_tolerance : float, optional
        Relative tolerance of the threshold stop, finite and >= 0: a
        plane stops once its peak residual is at most
        ``threshold * (1 + threshold_tolerance)``; ``threshold_per_cycle``
        is not changed (default: ``THRESHOLD_TOLERANCE``, 0.02)

    polarization_threshold_fraction : float, optional
        Lower limit of the ``threshold_per_cycle`` of a plane as a fraction,
        in [0, 1], of the highest level of the polarization planes of its
        time and channel (:func:`per_plane_threshold_per_cycle`); 0 gives
        every plane its own level (default:
        ``POLARIZATION_THRESHOLD_FRACTION``, 0). A fraction above
        ``LOWEST_POLARIZATION_THRESHOLD_FRACTION`` gets smaller while this
        level does not fall

    refinement_fraction : float, optional
        The part of the peak residual down to which a model update cleans the point
        sources that the sky model has already
        (:func:`refinement_threshold_per_cycle`), above 0 and at most 1 (default:
        None, no such level)

    Returns:
    --------
    cycle_control_state : dict
        The state the cycle control functions are given; they change it in
        place. An array holds one value per plane: a ``numpy.ndarray`` of
        shape ``(ntime, nchan, npol)``, indexed ``(time, chan, pol)``. It is
        ``None`` until allocated (:func:`ensure_planes`, or a function that
        sizes the state from its imaging_dict) and grows when a larger shape
        is needed. The two ``refreshed`` arrays are allocated only by
        :func:`check_refreshed_residual_divergence`.

        ========================================= ============== =====================================================================
        Key                                       Type           Meaning
        ========================================= ============== =====================================================================
        ``max_iter``                              int            Iteration budget of one plane over all imaging cycles
        ``max_iter_remaining``                    int array      Iterations left of ``max_iter``
        ``stop_code_imaging``                     int array      Imaging stop code, set by :func:`check_convergence`
        ``stop_code_model_update``                int array      Stop code of the last model update that ran
        ``zero_iter_model_updates``               int array      Model updates in a row without progress (:func:`record_model_update`)
        ``entropy_stop``                          bool           Whether the entropy of the residual stops a plane
        ``entropy_max_snr``                       float          Peak to RMS ratio of the residual below which the entropy is followed
        ``entropy_spatial_bins``                  int            Spatial bins per image axis of the entropy
        ``entropy_flux_bins``                     int            Flux bins per unit of RMS of the entropy
        ``max_entropy``                           float array    Highest entropy of the residual so far, NaN while none is recorded
        ``entropy_stopped``                       bool array     The entropy stop has ended the plane
        ``max_cycles_divergence``                 int            Diverged model updates in a row that stop a plane (-1: no such stop)
        ``diverged_model_updates``                int array      Model updates in a row that ended diverged
        ``was_cleaned``                           bool array     A model update since the last model step made progress in the plane
        ``rejected_model_updates``                int array      With a list of point sources: such model updates in a row of which the sky model kept nothing
        ``divergence_stopped``                    bool array     The divergence stop has ended the plane
        ``stop_code_of_channel``                  int array      Stop code of a channel that got its best sky model back, else 0
        ``has_one_level``                         bool array     The channel goes on without ``refinement_fraction``, because its fit got worse
        ``previous_refreshed_peak_residual``      float array    Residual peak after the preceding residual update
        ``refreshed_residual_divergence_stopped`` bool array     The refreshed residual peak grew by more than the given factor
        ``max_cycles``                            int or str     Imaging cycles left (-1: no limit, ``"auto"``: not resolved yet)
        ``max_cycles_auto``                       dict or None   With ``"auto"``, ``{(time, chan, pol): predicted limit or None}``
        ``threshold``                             float or tuple Absolute stopping threshold: one value, or one per polarization
        ``threshold_sigma``                       float          N-sigma threshold for stopping
        ``threshold_tolerance``                   float          Relative tolerance of the threshold stop
        ``polarization_threshold_fraction``       float          Lowest ``threshold_per_cycle``, as a fraction of the highest level
        ``refinement_fraction``                   float or None  Part of the peak down to which the known point sources are cleaned
        ``channel_level``                         float array    Lowest value so far of the highest level of a time and channel (Jy)
        ``updates_since_channel_level_fell``      int array      Residual updates since it fell (:func:`_follow_levels`)
        ``gain``                                  float          CLEAN loop gain
        ``psf_sidelobe_factor``                   float          Factor on the PSF sidelobe that gives the PSF fraction
        ``min_psf_fraction``                      float          Lower clamp of the PSF fraction
        ``max_psf_fraction``                      float          Upper clamp of the PSF fraction
        ``max_iter_per_cycle``                    int            Cap on the iterations of one model update (-1: none)
        ``cycles_done``                           int            Model updates booked by :func:`update_counts`
        ``total_iter_done``                       int            Iterations booked by :func:`update_counts`, over all planes
        ``stopcode``                              StopCode       Aggregate over the planes of the last :func:`check_convergence`
        ``stopdescription``                       str            Description of ``stopcode``
        ========================================= ============== =====================================================================

        ``entropy_max_snr``, ``entropy_spatial_bins``, ``entropy_flux_bins``,
        ``threshold_sigma`` and ``gain`` are only stored: in this module no
        function but :func:`get_state` reads them.

    Raises:
    -------
    ValueError
        If ``max_cycles_divergence`` is not -1 or a positive integer, if
        ``threshold_tolerance`` is not a finite number >= 0, if
        ``polarization_threshold_fraction`` is not a finite number in [0, 1], if
        ``refinement_fraction`` is out of its range, if
        one of the entropy parameters has a wrong type or value, if
        ``max_cycles`` is neither an integer >= -1 nor ``"auto"``, or if
        it is ``"auto"`` with a ``max_psf_fraction`` of 1 or more (the
        cycles needed to clean down grow without bound as the PSF
        fraction approaches 1).
    """
    cycle_control_state = {}
    entropy_stop, entropy_max_snr, entropy_spatial_bins, entropy_flux_bins = (
        validate_entropy_params(
            {
                "entropy_stop": entropy_stop,
                "entropy_max_snr": entropy_max_snr,
                "entropy_spatial_bins": entropy_spatial_bins,
                "entropy_flux_bins": entropy_flux_bins,
            }
        )
    )
    # Iteration limits. max_iter_remaining is per-plane and allocated lazily
    # (the cube shape is not known until the first imaging_dict is seen);
    # max_iter holds the scalar per-plane budget. See _ensure_state.
    cycle_control_state["max_iter"] = max_iter
    cycle_control_state["max_iter_remaining"] = None
    # Per-plane stop codes, same shape as max_iter_remaining (allocated lazily).
    cycle_control_state["stop_code_imaging"] = None
    cycle_control_state["stop_code_model_update"] = None
    # Per-plane consecutive model updates without progress (record_model_update).
    cycle_control_state["zero_iter_model_updates"] = None
    # Entropy stop: parameters and per-plane state (allocated lazily).
    cycle_control_state["entropy_stop"] = entropy_stop
    cycle_control_state["entropy_max_snr"] = entropy_max_snr
    cycle_control_state["entropy_spatial_bins"] = entropy_spatial_bins
    cycle_control_state["entropy_flux_bins"] = entropy_flux_bins
    cycle_control_state["max_entropy"] = None
    cycle_control_state["entropy_stopped"] = None
    # Divergence stop: parameter and per-plane state (allocated lazily).
    from astroviper.processing_functions.imaging.config_check.common import (
        require_integer,
    )
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_fraction,
        check_nonnegative,
        check_refinement_fraction,
    )

    try:
        require_integer(
            "max_cycles_divergence",
            max_cycles_divergence,
            minimum=1,
            allow_minus_one=True,
        )
        check_nonnegative("threshold", threshold)
        check_fraction(
            "polarization_threshold_fraction", polarization_threshold_fraction
        )
        check_refinement_fraction(refinement_fraction)
    except TypeError as error:
        raise ValueError(str(error)) from error
    cycle_control_state["max_cycles_divergence"] = int(max_cycles_divergence)
    cycle_control_state["diverged_model_updates"] = None
    cycle_control_state["was_cleaned"] = None
    cycle_control_state["rejected_model_updates"] = None
    cycle_control_state["divergence_stopped"] = None
    cycle_control_state["stop_code_of_channel"] = None
    cycle_control_state["has_one_level"] = None
    cycle_control_state["previous_refreshed_peak_residual"] = None
    cycle_control_state["refreshed_residual_divergence_stopped"] = None
    cycle_control_state["max_cycles"] = validate_max_cycles(
        max_cycles, max_psf_fraction
    )
    cycle_control_state["max_cycles_auto"] = None

    # Threshold parameters: one value for every plane, or one per
    # polarization plane (the floors of noise free Stokes planes scale
    # with their fluxes)
    if np.ndim(threshold) == 0:
        cycle_control_state["threshold"] = threshold
    else:
        cycle_control_state["threshold"] = tuple(float(value) for value in threshold)
    cycle_control_state["threshold_sigma"] = threshold_sigma
    cycle_control_state["threshold_tolerance"] = validate_threshold_tolerance(
        threshold_tolerance
    )
    cycle_control_state["polarization_threshold_fraction"] = float(
        polarization_threshold_fraction
    )
    cycle_control_state["refinement_fraction"] = (
        None if refinement_fraction is None else float(refinement_fraction)
    )
    # Highest level of every time and channel (allocated lazily, _follow_levels).
    cycle_control_state["channel_level"] = None
    cycle_control_state["updates_since_channel_level_fell"] = None

    # CLEAN parameters
    cycle_control_state["gain"] = gain
    cycle_control_state["psf_sidelobe_factor"] = psf_sidelobe_factor
    cycle_control_state["min_psf_fraction"] = min_psf_fraction
    cycle_control_state["max_psf_fraction"] = max_psf_fraction
    cycle_control_state["max_iter_per_cycle"] = max_iter_per_cycle

    # Tracking state
    cycle_control_state["cycles_done"] = 0
    cycle_control_state["total_iter_done"] = 0

    # Convergence state (namedtuple matching CASA). stopcode is the
    # aggregate over all planes; per-plane codes live in stop_code_imaging /
    # stop_code_model_update (allocated lazily alongside max_iter_remaining).
    reset_stopcode(cycle_control_state)
    return cycle_control_state


# ------------------------------------------------------------------
# Per-plane state helpers
# ------------------------------------------------------------------


def _key_index(key):
    """Map an imaging_dict Key(time, pol, chan) to a (time, chan, pol) index.

    The per-plane arrays follow the image-cube axis order
    ``(time, chan, pol)``, whereas imaging_dict keys are
    ``(time, pol, chan)``.
    """
    return (int(key.time), int(key.chan), int(key.pol))


def _latest(entry, field, default=0.0):
    """Return the most recent value of a (possibly history-tracked) field."""
    if field not in entry:
        return default
    value = entry[field]
    if isinstance(value, list):
        return value[-1] if value else default
    return value


def plane_threshold(cycle_control_state, pol):
    """The absolute threshold of polarization plane ``pol`` (``None``: the lowest)."""
    if np.ndim(cycle_control_state["threshold"]) == 0:
        return cycle_control_state["threshold"]
    return (
        min(cycle_control_state["threshold"])
        if pol is None
        else cycle_control_state["threshold"][pol]
    )


# The per-plane arrays of the state after max_iter_remaining, with the value a
# new plane starts with and the dtype, in the order they are allocated.
_PLANE_ARRAYS = (
    ("stop_code_imaging", IMAGING_CONTINUE, int),
    ("stop_code_model_update", MODEL_UPDATE_CONTINUE, int),
    ("zero_iter_model_updates", 0, int),
    ("max_entropy", np.nan, float),
    ("entropy_stopped", False, bool),
    ("diverged_model_updates", 0, int),
    ("was_cleaned", False, bool),
    ("rejected_model_updates", 0, int),
    ("divergence_stopped", False, bool),
    ("stop_code_of_channel", IMAGING_CONTINUE, int),
    ("has_one_level", False, bool),
    ("channel_level", np.inf, float),
    ("updates_since_channel_level_fell", 0, int),
)
# The two arrays check_refreshed_residual_divergence allocates.
_REFRESHED_ARRAYS = (
    ("previous_refreshed_peak_residual", np.nan, float),
    ("refreshed_residual_divergence_stopped", False, bool),
)


def _psf_fraction(cycle_control_state, max_psf_sidelobe):
    """The PSF fraction of ``max_psf_sidelobe``, clamped; a NaN fraction stays NaN."""
    return min(
        max(
            max_psf_sidelobe * cycle_control_state["psf_sidelobe_factor"],
            cycle_control_state["min_psf_fraction"],
        ),
        cycle_control_state["max_psf_fraction"],
    )


def _plane_level(cycle_control_state, fields, peak="peakres"):
    """The level one model update cleans a plane down to by itself (Jy).

    The PSF fraction of the plane times the absolute peak of its residual, the
    field ``peak`` of its imaging_dict entry ``fields``. In the statistics of a
    residual (:func:`build_residual_imaging_dict`) a plane with an empty clean
    mask or without data has a peak, and so a level, of 0; a peak or a PSF
    sidelobe that is not a number gives NaN.
    """
    psf_fraction = _psf_fraction(
        cycle_control_state, _latest(fields, "max_psf_sidelobe", 0.2)
    )
    return psf_fraction * abs(_latest(fields, peak, 0.0))


def _highest_levels(cycle_control_state, imaging_dict, time=None, chan=None):
    """The highest level of the polarization planes of one time and channel (Jy).

    The level of a plane is that of :func:`_plane_level`. The planes that are not
    cleaned any more count too: their residual still makes false emission in the
    others. So does that of a plane with an empty clean mask. With beam models it
    counts with its peak without the mask (:func:`record_peaks_without_mask`). A
    level that is not finite does not count: a pixel that is not a number, in the
    clean mask of a cube plane, makes its peak NaN. The peak of a continuum plane
    is that of its finite pixels.

    Returns
    -------
    dict
        ``{(time, chan): level}`` for the selected times and channels of
        ``imaging_dict`` that have a plane with a finite level.
    """
    highest_levels = {}
    for key, fields in imaging_dict.items():
        if not matches(key, time, None, chan):
            continue
        peak = "peakres_empty_mask" if "peakres_empty_mask" in fields else "peakres"
        level = _plane_level(cycle_control_state, fields, peak)
        if np.isfinite(level):
            group = (key.time, key.chan)
            highest_levels[group] = max(highest_levels.get(group, 0.0), level)
    return highest_levels


def _follow_levels(cycle_control_state, imaging_dict, time=None, chan=None):
    """Follow the highest level of every time and channel, once per residual update.

    ``imaging_dict`` holds the statistics of the new residual, and
    ``channel_level`` of the state the lowest value so far of the highest level
    (:func:`_highest_levels`). A level below ``CHANNEL_LEVEL_FALL`` times this
    value takes its place, and ``updates_since_channel_level_fell`` is 0 again.
    Any other level counts as one more residual update without a fall. Without a
    finite level nothing changes.
    """
    lowest = cycle_control_state["channel_level"]
    n_update = cycle_control_state["updates_since_channel_level_fell"]
    levels = _highest_levels(cycle_control_state, imaging_dict, time, chan)
    for group, level in levels.items():
        # All polarization planes of a time and channel hold the same values.
        if level < CHANNEL_LEVEL_FALL * lowest[group][0]:
            lowest[group], n_update[group] = level, 0
        else:
            n_update[group] += 1


def _fraction_in_use(cycle_control_state, group):
    """The fraction of their highest level that the polarization planes of the
    ``(time, chan)`` ``group`` share.

    It is ``polarization_threshold_fraction`` as long as this level falls. The
    second residual update in a row without a fall (:func:`_follow_levels`)
    halves it, and so does each later one, down to
    ``LOWEST_POLARIZATION_THRESHOLD_FRACTION``. A given fraction that is smaller
    stays as it is.

    Returns
    -------
    fraction : float
    can_fall : bool
        Whether more residual updates without a fall of the level make it
        smaller.
    """
    given = cycle_control_state["polarization_threshold_fraction"]
    lowest = min(given, LOWEST_POLARIZATION_THRESHOLD_FRACTION)
    # All polarization planes of a time and channel hold the same value.
    n_update = int(cycle_control_state["updates_since_channel_level_fell"][group][0])
    fraction = max(given * 0.5 ** max(0, n_update - 1), lowest)
    return fraction, fraction > lowest


def _shared_levels(cycle_control_state, imaging_dict, time=None, chan=None):
    """The level the polarization planes of one time and channel share (Jy).

    A fraction (:func:`_fraction_in_use`) of their highest level
    (:func:`_highest_levels`).

    Returns
    -------
    dict
        ``{(time, chan): level}`` for the selected times and channels, empty
        when ``polarization_threshold_fraction`` is 0.
    """
    if cycle_control_state["polarization_threshold_fraction"] == 0:
        return {}
    # A caller can ask for the limits before the first stop test.
    _ensure_state(cycle_control_state, imaging_dict)
    levels = _highest_levels(cycle_control_state, imaging_dict, time, chan)
    return {
        group: _fraction_in_use(cycle_control_state, group)[0] * level
        for group, level in levels.items()
    }


def _plane_threshold_per_cycle(cycle_control_state, key, fields, shared_levels):
    """``threshold_per_cycle`` of the plane ``key`` with the entry ``fields`` (Jy).

    The formula is in :func:`per_plane_threshold_per_cycle`; ``shared_levels``
    is the result of :func:`_shared_levels`.
    """
    return max(
        _plane_level(cycle_control_state, fields),
        shared_levels.get((key.time, key.chan), 0.0),
        plane_threshold(cycle_control_state, int(key.pol)),
    )


def _planes_at_rest(cycle_control_state, imaging_dict):
    """The planes without a stop code that no further model update brings to an end.

    ``imaging_dict`` holds the statistics of a residual, and
    ``stop_code_imaging`` of the state the stop codes of its planes. A time and
    channel is at rest when none of its planes without a stop code has a peak
    above its ``threshold_per_cycle``. The level that they share is then that of
    a brighter plane, which has ended: no model update lowers it any more, so
    none looks for new sources in the planes that are left. It could still
    subtract something from sources that the sky model has already
    (``refinement_fraction``), and Asp a smooth component by its significance
    (``asp_scale_significance``); like the ``threshold`` stop, this test does not
    look at that. Empty with a ``polarization_threshold_fraction`` of 0.

    Returns
    -------
    list of Key
    """
    if cycle_control_state["polarization_threshold_fraction"] == 0:
        return []
    shared_levels = _shared_levels(cycle_control_state, imaging_dict)
    going_on = {
        key: fields
        for key, fields in imaging_dict.items()
        if cycle_control_state["stop_code_imaging"][_key_index(key)] == IMAGING_CONTINUE
    }
    # A peak that is not a number compares as False: such a plane is left to the
    # count of the model updates without progress.
    not_at_rest = {
        (key.time, key.chan)
        for key, fields in going_on.items()
        if not abs(_latest(fields, "peakres", 0.0))
        <= _plane_threshold_per_cycle(cycle_control_state, key, fields, shared_levels)
    }
    return [key for key in going_on if (key.time, key.chan) not in not_at_rest]


def _was_cleaned(cycle_control_state, fields, has_changed):
    """Whether the model update of an imaging_dict entry cleaned the plane.

    It did if the fit has changed a listed point source. Otherwise the pixels of the
    sky model must be other ones (``has_changed``), and with a
    ``polarization_threshold_fraction`` of 0 every iteration counts. With
    a fraction above 0 a plane is often at or below its ``threshold_per_cycle``
    when a model update starts, and Asp reports one iteration, without a
    component, for such a plane.
    """
    if int(_latest(fields, "n_fitted_point_sources", 0)) > 0:
        return True
    if not has_changed:
        return False
    if (
        cycle_control_state["polarization_threshold_fraction"] == 0
        and int(_latest(fields, "iter_done", 0)) > 0
    ):
        return True
    return any(
        int(_latest(fields, field, 0)) > 0
        for field in (
            "n_point_components",
            "n_scale_components",
            "n_residual_components",
        )
    )


def _waiting_planes(cycle_control_state, imaging_dict, cleaned):
    """The planes that wait for a brighter polarization plane.

    ``imaging_dict`` is the record of a model update, and ``cleaned`` are the
    planes that it cleaned. The planes that wait are defined in
    :func:`record_model_update`; with a ``polarization_threshold_fraction`` of
    0 no plane waits.

    Returns
    -------
    set of Key
    """
    if cycle_control_state["polarization_threshold_fraction"] == 0:
        return set()
    cleaned_groups = {(key.time, key.chan) for key in cleaned}
    waiting = set()
    for key, fields in imaging_dict.items():
        # get_per_cycle_limits gives a plane at its threshold no iterations,
        # also when its peak is, within the tolerance, above threshold_per_cycle.
        rest_level = max(
            _latest(fields, "threshold_per_cycle", 0.0),
            plane_threshold(cycle_control_state, int(key.pol))
            * (1 + cycle_control_state["threshold_tolerance"]),
        )
        group = (key.time, key.chan)
        _, can_fall = _fraction_in_use(cycle_control_state, group)
        if (
            (group in cleaned_groups or can_fall)
            and key not in cleaned
            and (
                _latest(fields, "masksum", 0) == 0
                or 0 < abs(_latest(fields, "start_peakres", 0.0)) <= rest_level
            )
        ):
            waiting.add(key)
    return waiting


def _ensure_shape(cycle_control_state, needed):
    """Allocate (or grow) the per-plane arrays to the ``needed`` shape.

    ``needed`` is ``(ntime, nchan, npol)``. Newly allocated planes start at
    the full per-plane budget (``max_iter``) with a CONTINUE stop
    code. Growing only ever enlarges the arrays (existing values kept).
    """
    if (
        np.ndim(cycle_control_state["threshold"])
        and len(cycle_control_state["threshold"]) != needed[2]
    ):
        raise ValueError(
            f"threshold has {len(cycle_control_state['threshold'])} values for {needed[2]} "
            "polarization planes; give one value or one per plane"
        )
    if cycle_control_state["max_iter_remaining"] is None:
        cycle_control_state["max_iter_remaining"] = np.full(
            needed, cycle_control_state["max_iter"], dtype=int
        )
        for attr, fill, dtype in _PLANE_ARRAYS:
            cycle_control_state[attr] = np.full(needed, fill, dtype=dtype)
    elif any(
        n > c
        for n, c in zip(
            needed, cycle_control_state["max_iter_remaining"].shape, strict=False
        )
    ):
        grown = tuple(
            max(n, c)
            for n, c in zip(
                needed, cycle_control_state["max_iter_remaining"].shape, strict=False
            )
        )
        sl = tuple(slice(0, d) for d in cycle_control_state["max_iter_remaining"].shape)
        state_arrays = [
            ("max_iter_remaining", cycle_control_state["max_iter"], int),
            *_PLANE_ARRAYS,
        ]
        if cycle_control_state["previous_refreshed_peak_residual"] is not None:
            state_arrays.extend(_REFRESHED_ARRAYS)
        for attr, fill, dtype in state_arrays:
            new = np.full(grown, fill, dtype=dtype)
            new[sl] = cycle_control_state[attr]
            cycle_control_state[attr] = new


def ensure_planes(cycle_control_state, ntime, nchan, npol):
    """Pre-allocate per-plane state for an ``(ntime, nchan, npol)`` cube.

    Cycle control is performed independently for every
    ``(time, chan, pol)`` plane. Callers that know the cube shape up front
    (e.g. before the first deconvolution) call this so that ``max_iter_remaining`` is a
    fully-sized per-plane array by the time the deconvolver needs it.
    """
    _ensure_shape(cycle_control_state, (int(ntime), int(nchan), int(npol)))


def _ensure_state(cycle_control_state, imaging_dict):
    """Allocate (or grow) the per-plane arrays to cover ``imaging_dict``.

    The cube shape is inferred from the imaging_dict keys (max index + 1 on
    each axis). A no-op when the imaging_dict is empty.
    """
    keys = list(imaging_dict.keys())
    if not keys:
        return
    needed = (
        max(k.time for k in keys) + 1,
        max(k.chan for k in keys) + 1,
        max(k.pol for k in keys) + 1,
    )
    _ensure_shape(cycle_control_state, needed)


def check_refreshed_residual_divergence(
    cycle_control_state,
    imaging_dict: dict,
    factor: float = 3.0,
    time: int | None = None,
    pol: int | None = None,
    chan: int | None = None,
) -> list[tuple[tuple[int, int, int], float, float]]:
    """Stop planes whose exact residual peak grows by more than ``factor``.

    This is the CASA-style major-cycle safeguard: it compares consecutive
    residual peaks measured after the visibility residual has been
    recomputed, rather than the approximate residual maintained inside a
    model update. Continuum MVC calls it for its synthetic Taylor-term-zero
    plane. The first refreshed residual only establishes the baseline.

    Parameters
    ----------
    cycle_control_state : dict
        Cycle control state (:func:`make_cycle_control_state`).
    imaging_dict : dict
        Statistics of an exact refreshed residual.
    factor : float, optional
        Strict growth factor that marks divergence. Must be finite and
        greater than one; the default is 3.
    time, pol, chan : int, optional
        Restrict the comparison to selected planes.

    Returns
    -------
    list of tuple
        Newly stopped ``((time, chan, pol), previous, current)`` records.
        A stopped plane remains stopped on later calls.
    """
    if (
        isinstance(factor, bool)
        or not isinstance(factor, int | float | np.integer | np.floating)
        or not np.isfinite(factor)
        or factor <= 1
    ):
        raise ValueError(
            "refreshed residual divergence factor must be a finite number "
            f"greater than one; got {factor!r}."
        )

    _ensure_state(cycle_control_state, imaging_dict)
    if cycle_control_state["max_iter_remaining"] is None:
        return []
    if cycle_control_state["previous_refreshed_peak_residual"] is None:
        for attr, fill, dtype in _REFRESHED_ARRAYS:
            cycle_control_state[attr] = np.full(
                cycle_control_state["max_iter_remaining"].shape, fill, dtype=dtype
            )
    newly_stopped = []
    for key, fields in imaging_dict.items():
        if not matches(key, time, pol, chan):
            continue
        idx = _key_index(key)
        current = abs(_latest(fields, "peakres", np.nan))
        previous = cycle_control_state["previous_refreshed_peak_residual"][idx]
        if (
            not cycle_control_state["refreshed_residual_divergence_stopped"][idx]
            and np.isfinite(previous)
            and np.isfinite(current)
            and current > float(factor) * previous
        ):
            cycle_control_state["refreshed_residual_divergence_stopped"][idx] = True
            cycle_control_state["divergence_stopped"][idx] = True
            newly_stopped.append((idx, float(previous), float(current)))
        if np.isfinite(current):
            cycle_control_state["previous_refreshed_peak_residual"][idx] = current
    return newly_stopped


def calculate_per_cycle_limits(
    cycle_control_state,
    imaging_dict: dict,
    time: int | None = None,
    pol: int | None = None,
    chan: int | None = None,
) -> tuple[int, float]:
    """
    Calculate max_iter_per_cycle_updated and threshold_per_cycle for the next model update.

    Logic:
    ------
    1. Extract max_psf_sidelobe and peak_residual from imaging_dict
    2. Start with the largest remaining budget over the planes (max_iter_remaining)
    3. If max_iter_per_cycle is set (>= 0), max_iter_per_cycle_updated = min(max_iter_per_cycle, that budget)
    4. Calculate PSF fraction = max_psf_sidelobe * psf_sidelobe_factor
    5. Clamp PSF fraction to [min_psf_fraction, max_psf_fraction]
    6. threshold_per_cycle = max(psf_fraction * peak_residual, threshold)
    7. With a polarization_threshold_fraction above 0, raise it to the
       fraction in use of the highest level of the polarization planes of the
       selected times and channels (:func:`per_plane_threshold_per_cycle`).
       This matters for a selected pol only: over all of them the value of
       step 6 is not below any level

    Parameters:
    -----------
    cycle_control_state : dict
        Cycle control state (:func:`make_cycle_control_state`).
    imaging_dict : dict
        imaging_dict containing deconvolution statistics including:
        - 'max_psf_sidelobe': Maximum PSF sidelobe level
        - 'peakres': Current peak residual

    time : int, optional
        Filter by specific time index

    pol : int, optional
        Filter by specific polarization index

    chan : int, optional
        Filter by specific channel index

    Returns:
    --------
    max_iter_per_cycle_updated : int
        Iteration limit of the next model update over the selected planes
        (:func:`get_per_cycle_limits` caps each plane's own
        ``max_iter_remaining`` with it)

    threshold_per_cycle : float
        Stopping threshold for this model update

    Example:
    --------
    >>> cycle_control_state = make_cycle_control_state(max_iter=1000, psf_sidelobe_factor=1.5)
    >>> # imaging_dict populated by deconvolver and PSF analysis
    >>> max_iter_per_cycle_updated, threshold_per_cycle = calculate_per_cycle_limits(cycle_control_state, imaging_dict)
    """
    # Extract needed values from imaging_dict
    max_psf_sidelobe = get_max_psf_sidelobe_from_imaging_dict(
        imaging_dict, time=time, pol=pol, chan=chan
    )
    peak_residual = get_peak_residual_from_imaging_dict(
        imaging_dict, use_mask=True, time=time, pol=pol, chan=chan
    )

    # Start with all remaining iterations: the largest remaining budget
    # across planes (get_per_cycle_limits caps every plane's own budget
    # with the result). Before the per-plane array exists, fall back to
    # the initial per-plane budget.
    if cycle_control_state["max_iter_remaining"] is None:
        max_iter_per_cycle_updated = cycle_control_state["max_iter"]
    else:
        max_iter_per_cycle_updated = int(
            cycle_control_state["max_iter_remaining"].max()
        )

    # If user forced a specific max_iter_per_cycle, respect it
    if cycle_control_state["max_iter_per_cycle"] >= 0:
        max_iter_per_cycle_updated = min(
            cycle_control_state["max_iter_per_cycle"], max_iter_per_cycle_updated
        )

    # Calculate adaptive PSF fraction for threshold_per_cycle
    psf_fraction = _psf_fraction(cycle_control_state, max_psf_sidelobe)

    # Set threshold_per_cycle as fraction of current peak residual, at least
    # the level the polarization planes share
    threshold_per_cycle = psf_fraction * peak_residual
    threshold_per_cycle = max(
        threshold_per_cycle,
        *_shared_levels(cycle_control_state, imaging_dict, time, chan).values(),
        plane_threshold(cycle_control_state, pol),
    )

    return int(max_iter_per_cycle_updated), threshold_per_cycle


def per_plane_threshold_per_cycle(
    cycle_control_state,
    imaging_dict: dict,
    time: int | None = None,
    pol: int | None = None,
    chan: int | None = None,
) -> "np.ndarray":
    """Compute the per-plane model update ``threshold_per_cycle`` array.

    The adaptive threshold_per_cycle is allowed to differ for every
    ``(time, chan, pol)`` plane. The polarization planes ``p`` of one time and
    one channel present in ``imaging_dict`` get::

        psf_fraction_p = clamp(max_psf_sidelobe_p * psf_sidelobe_factor,
                               min_psf_fraction, max_psf_fraction)
        level_p = psf_fraction_p * peak_residual_p
        threshold_per_cycle_p = max(
            level_p,
            fraction * max_q level_q,
            threshold_p,
        )

    ``fraction`` is ``polarization_threshold_fraction``, or less while
    ``max_q level_q`` does not fall (:func:`_shared_levels`).
    With a ``polarization_threshold_fraction`` of 0 (the default) every plane
    has its own level, floored at the absolute user ``threshold``. In a wide
    field the sidelobes of a source depend on its place, so a model update
    with one PSF leaves a part of a bright source of Stokes I in the residual,
    and the polarized response of the beam puts some of it into Q, U and V.
    Cleaned below this pattern, Q, U and V get false emission; a fraction
    above 0 stops them above it, and 1 gives all planes one level.

    ``max_q`` goes over all polarization planes of the time and channel in
    ``imaging_dict``, whatever ``pol`` selects, also over those that are not
    cleaned any more. A plane without data has a peak of 0 and raises nothing.
    Nor does one with an empty clean mask, but with beam models it counts with
    its largest residual inside ``primary_beam_limit``
    (:func:`record_peaks_without_mask`). A level that is not finite does not
    count.

    A plane uses only the peaks of its own time and channel, and for
    ``fraction`` also those after the earlier residual updates. The polarization
    planes of a channel are always in one task, so the result is independent
    of how the cube was chunked across tasks. Planes not present in
    ``imaging_dict`` fall back to the representative scalar
    threshold_per_cycle from :func:`calculate_per_cycle_limits`.

    Parameters
    ----------
    cycle_control_state : dict
        Cycle control state (:func:`make_cycle_control_state`).
    imaging_dict : dict
        Per-plane statistics (``peakres`` and ``max_psf_sidelobe``).
    time, pol, chan : int, optional
        Restrict the computation to a selection (otherwise all planes).

    Returns
    -------
    numpy.ndarray
        ``(ntime, nchan, npol)`` array of per-plane threshold_per_cycle values, indexed
        ``(time, chan, pol)`` to match ``max_iter_remaining``.
    """
    _ensure_state(cycle_control_state, imaging_dict)
    # Representative threshold_per_cycle, used only as the fallback for any plane
    # that has no entry in imaging_dict.
    _, fallback_threshold_per_cycle = calculate_per_cycle_limits(
        cycle_control_state, imaging_dict, time=time, pol=pol, chan=chan
    )
    threshold_per_cycle = np.full(
        cycle_control_state["max_iter_remaining"].shape,
        fallback_threshold_per_cycle,
        dtype=float,
    )
    shared_levels = _shared_levels(cycle_control_state, imaging_dict, time, chan)
    for key, fields in imaging_dict.items():
        if not matches(key, time, pol, chan):
            continue
        threshold_per_cycle[_key_index(key)] = _plane_threshold_per_cycle(
            cycle_control_state, key, fields, shared_levels
        )
    return threshold_per_cycle


def refinement_threshold_per_cycle(
    cycle_control_state, imaging_dict, threshold_per_cycle
):
    """The level of a model update for the point sources that the sky model has already.

    It is ``threshold_per_cycle`` (:func:`per_plane_threshold_per_cycle`) with
    ``refinement_fraction`` as the PSF fraction, if this is lower. So ``threshold`` and
    ``polarization_threshold_fraction`` limit it, too. In a channel that goes on with one
    level it is ``threshold_per_cycle``
    (:func:`~astroviper.processing_functions.imaging.residual_update.chi_squared.record_best_model`).

    Parameters
    ----------
    cycle_control_state : dict
        Cycle control state (:func:`make_cycle_control_state`).
    imaging_dict : dict
        Statistics of the residual that the model update starts from.
    threshold_per_cycle : numpy.ndarray
        ``(ntime, nchan, npol)`` in Jy: the level for the other sources
        (:func:`get_per_cycle_limits`).

    Returns
    -------
    numpy.ndarray or None
        ``(ntime, nchan, npol)`` in Jy, never above ``threshold_per_cycle``;
        ``None`` if ``refinement_fraction`` is ``None``.
    """
    fraction = cycle_control_state["refinement_fraction"]
    if fraction is None:
        return None
    controls = {"min_psf_fraction": fraction, "max_psf_fraction": fraction}
    level = per_plane_threshold_per_cycle(cycle_control_state | controls, imaging_dict)
    has_one_level = cycle_control_state["has_one_level"]
    return np.where(
        has_one_level, threshold_per_cycle, np.minimum(threshold_per_cycle, level)
    )


def resolve_max_cycles(
    cycle_control_state,
    imaging_dict,
    sensitivity=None,
    mask_pixels=None,
    noise_is_threshold=False,
):
    """Predict ``max_cycles="auto"`` from the dirty image.

    A no-op unless ``max_cycles`` is ``"auto"``. ``imaging_dict`` holds
    the statistics of the residual of the first residual update, the
    dirty image (:func:`build_residual_imaging_dict`). For every plane:

    - ``P0`` is its peak residual inside the clean mask (``peakres``), the
      peak its first model update starts from and sets its
      ``threshold_per_cycle`` from;
    - ``f`` is its PSF fraction, ``clamp(max_psf_sidelobe *
      psf_sidelobe_factor, min_psf_fraction, max_psf_fraction)``;
    - ``L`` is its threshold if that is above 0, else its theoretical
      point source sensitivity (``sensitivity``);
    - ``n = predicted_imaging_cycles(P0, L, f)``, the imaging cycles that
      bring the peak down from ``P0`` to ``L`` when every model update
      cleans to ``f`` times the peak it starts from (one cycle for
      ``f = 0``).

    The limit of the plane is ``n + EXTRA_CYCLES`` when ``L`` is its
    threshold and ``NOISY_CYCLE_SAFETY * n`` when ``L`` is its
    sensitivity (the controls of
    :mod:`~astroviper.processing_functions.imaging.utils.cycle_control_heuristics`).
    With ``noise_is_threshold`` it is ``n + EXTRA_CYCLES`` for both.
    The sensitivity is the noise of the plane when the weights are
    absolute (``WEIGHT = 1 / sigma**2``). With unit weights (``WEIGHT =
    1``, as a simulation without noise writes them) it is not a noise
    level but, for natural weighting, about 1 over the square root of the
    number of visibilities, in the units of the data (1e-3 for a
    million). The limit grows only with ``ln(P0 / L)``: on the same
    prediction, ``NOISY_CYCLE_SAFETY * n`` cycles bring the peak down to
    ``P0 * (L / P0)**NOISY_CYCLE_SAFETY``.
    A ``polarization_threshold_fraction`` ``F`` above
    ``LOWEST_POLARIZATION_THRESHOLD_FRACTION`` (0.1) raises the limits: to
    ``n + EXTRA_CYCLES + w`` against the threshold, and to at least
    ``n + 1 + w`` against the sensitivity, with
    ``w = predicted_imaging_cycles(F, 0.1, f)``.
    ``max_cycles`` becomes the largest limit over the planes, at least 1,
    and from then on counts down like a number given by the caller. A
    plane nothing can be predicted for is left out: one without a pixel
    in its clean mask, with a peak or a level ``L`` that is 0 or not
    finite (an infinite sensitivity: no data), or with a PSF fraction
    that is not a number.

    These limits leave room for a plane that waits for a brighter one. The
    plane with the highest level of a channel is never raised, and the
    polarization planes of a channel have nearly one PSF fraction. So with a
    fraction of up to 0.1 a plane that waited reaches its ``L``, or the level it
    shares with the brighter plane, at most one model update after the largest
    ``n``. With a larger one it can wait until the brighter plane is finished.
    About ``w`` more model updates then clean it down from ``F`` to 0.1 of the
    level of this plane: up to two more where ``f`` is below 0.5, because one
    update only halves the fraction. With a ``max_iter_per_cycle`` a model update
    can end above its ``threshold_per_cycle``: then the limit can end the plane
    above its ``L``.

    Parameters
    ----------
    cycle_control_state : dict
        Cycle control state (:func:`make_cycle_control_state`).
    imaging_dict : dict
        Statistics of the dirty image of every plane: ``peakres``,
        ``max_psf_sidelobe`` and ``masksum``.
    sensitivity : numpy.ndarray, optional
        ``(ntime, nchan, npol)`` theoretical point source sensitivity of
        the planes, indexed ``(time, chan, pol)``: the ``SENSITIVITY`` of
        :func:`~astroviper.processing_functions.imaging.weight_statistics.calculate_weight_statistics_single_field`.
        Needed for the planes whose threshold is 0, which are left out
        without it.
    mask_pixels : numpy.ndarray, optional
        ``(ntime, nchan, npol)`` number of pixels in the clean mask of the
        planes, indexed ``(time, chan, pol)``; the ``masksum`` of the
        entries when omitted.
    noise_is_threshold : bool, optional
        The constant of the imager. ``True`` where a model update cleans as deep as the
        prediction assumes, so that more cycles only change the noise.

    Returns
    -------
    int
        ``max_cycles``, resolved.
    """
    if not _is_auto_max_cycles(cycle_control_state["max_cycles"]):
        return cycle_control_state["max_cycles"]
    shared_fraction = cycle_control_state["polarization_threshold_fraction"]
    limits = {}
    for key, fields in imaging_dict.items():
        idx = _key_index(key)
        peak = abs(float(_latest(fields, "peakres", 0.0)))
        pixels = (
            _latest(fields, "masksum", 0) if mask_pixels is None else mask_pixels[idx]
        )
        threshold = plane_threshold(cycle_control_state, idx[2])
        if threshold > 0:
            level = float(threshold)
        else:
            level = np.nan if sensitivity is None else float(sensitivity[idx])
        fraction = _psf_fraction(
            cycle_control_state, _latest(fields, "max_psf_sidelobe", 0.2)
        )
        if not (
            pixels > 0
            and np.isfinite(peak)
            and peak > 0
            and np.isfinite(level)
            and level > 0
            and np.isfinite(fraction)
        ):
            limits[idx] = None
            continue
        cycles, cycles_after_wait = 1, 0
        if fraction > 0:
            cycles = predicted_imaging_cycles(peak, level, fraction)
            if shared_fraction > LOWEST_POLARIZATION_THRESHOLD_FRACTION:
                cycles_after_wait = predicted_imaging_cycles(
                    shared_fraction, LOWEST_POLARIZATION_THRESHOLD_FRACTION, fraction
                )
        limits[idx] = (
            cycles + EXTRA_CYCLES + cycles_after_wait
            if threshold > 0 or noise_is_threshold
            else max(NOISY_CYCLE_SAFETY * cycles, cycles + 1 + cycles_after_wait)
        )
    cycle_control_state["max_cycles_auto"] = limits
    cycle_control_state["max_cycles"] = max(
        (limit for limit in limits.values() if limit is not None), default=1
    )
    return cycle_control_state["max_cycles"]


def _require_resolved_max_cycles(cycle_control_state):
    """Raise while ``max_cycles`` is still ``"auto"``."""
    if _is_auto_max_cycles(cycle_control_state["max_cycles"]):
        raise ValueError(
            f'max_cycles="{AUTO_MAX_CYCLES}" is not resolved yet: call '
            "resolve_max_cycles with the dirty image (resolve_auto_max_cycles "
            "in the imaging cycle loop) before the cycles are checked or "
            "counted."
        )


def check_convergence(
    cycle_control_state,
    imaging_dict: dict,
    time: int | None = None,
    pol: int | None = None,
    chan: int | None = None,
    model_update_ran: bool = False,
) -> tuple[StopCode, str]:
    """
    Cycle control: the stop test on the residual of a residual update.

    The imaging cycle loop makes it after every residual update, the
    first included, on :func:`build_residual_imaging_dict` of the
    residual that update has just made, and a plane that continues gets
    another model update; the residual a model update ends with decides
    nothing (:func:`record_model_update` books the model update).

    This implements CASA's convergence checking from imager_return_dict.py:463-565.

    StopCode(imaging, model_update) separates the imaging cycle and
    model update convergence criteria. This handles the "degeneracy in stopcode
    numbers" (CASA comment line 476-477).

    Imaging cycle Stopping Criteria (in order of precedence):
    --------------------------------------------------------
    1. Zero mask (stopcode 7): No valid pixels to clean
    2. Iteration limit (stopcode 1): max_iter_remaining <= 0
    3. Threshold reached (stopcode 2): peak_residual <= threshold *
       (1 + threshold_tolerance), with ``peak_residual`` the ``peakres``
       of the entry (the peak of the residual inside the clean mask)
    4. Residual entropy (stopcode 10), only with ``entropy_stop``: the
       entropy of the plane's residual (``entropy`` in the imaging_dict,
       see :func:`build_residual_imaging_dict`) is lower than the highest
       entropy of an earlier imaging cycle. The entropy rises while the
       clean removes emission and falls once the clean starts to fit
       noise (Homan, Roth and Pushkarev 2024, AJ 167, 11), so a fall means
       that the maximum has been passed. Only residuals whose peak is at
       most ``entropy_max_snr`` times their RMS count. The stop is final
       for the plane: it gets no more iterations and keeps this stop code.
       The test is made on the residual of a residual update
       (``model_update_ran`` False), so it notices the fall one model
       update after the maximum; the model of that last model update is
       kept. For a plane that waits for a brighter polarization plane
       (:func:`record_model_update`) the comparison begins again.
    5. Divergence (stopcode 5): the plane's last
       ``max_cycles_divergence`` model updates all ended diverged,
       :func:`check_refreshed_residual_divergence` marked its exact
       refreshed residual as a runaway, no part of the last change of its
       sky model was useful, with a list of point sources none of the last
       two (:func:`record_model_step`), or the residual
       visibilities of its channel grew, so that it got its best sky model
       back
       (:func:`~astroviper.processing_functions.imaging.residual_update.chi_squared.record_best_model`).
       The stop is final for the plane: it gets no more iterations and
       keeps this stop code. A channel can also get its best sky model back
       after another stop. A plane that is above its ``threshold`` with this
       one then gets the stop code that had ended the channel.
    6. Imaging cycle limit (stopcode 9): max_cycles == 0 (if not -1). A
       ``max_cycles="auto"`` has to be resolved first
       (:func:`resolve_max_cycles`).
    7. No progress (stopcode 4): the plane's last
       ``NO_PROGRESS_MODEL_UPDATES`` model updates made no progress: they
       subtracted nothing from it, or nothing that changed its sky model, and
       it did not wait for a brighter polarization plane
       (:func:`record_model_update`). Such a plane cannot change its
       residual, so without this stop it would cycle for ever whenever
       ``threshold`` is 0 and ``max_cycles`` is -1 (for example an all-zero
       Stokes plane). With a ``polarization_threshold_fraction`` above 0 the
       stop also comes before a further model update, for all planes of a time
       and channel that are left, once none of them has a peak above its
       ``threshold_per_cycle``: a brighter plane that has ended sets this
       level, so no model update lowers it any more. The fraction first goes
       to its lowest value (``LOWEST_POLARIZATION_THRESHOLD_FRACTION``), and
       the planes go on if one of them is then above it.

    Model update Stopping Criteria:
    -------------------------------
    - Checked by the deconvolver (iteration control:
      max_iter_per_cycle_updated, threshold_per_cycle, divergence, and
      for Asp tests of its own).
    - The deconvolver reports why every plane's model update ended through
      the ``stop_code`` placeholder of the imaging_dict entry (1
      ``MODEL_UPDATE_MAX_ITER_PER_CYCLE``, 2
      ``MODEL_UPDATE_THRESHOLD_PER_CYCLE``, 4 ``MODEL_UPDATE_DIVERGENCE``,
      5 ``MODEL_UPDATE_ALGORITHM``, 0 did not run).
      :func:`record_model_update` makes it the plane's model update stop
      code, kept until a later model update runs for the plane: a check
      on the residual alone, or a model update that gave the plane no
      iterations, leaves it as it is. No model update stop code ends the
      plane's imaging cycles by itself: the next residual update
      recomputes the true residual and the stop test is made on it.

    Parameters:
    -----------
    cycle_control_state : dict
        Cycle control state (:func:`make_cycle_control_state`).
    imaging_dict : dict
        imaging_dict containing deconvolution statistics including:
        - 'peakres': Current peak residual
        - 'masksum': Sum of mask (number of valid pixels)

    time : int, optional
        Filter by specific time index

    pol : int, optional
        Filter by specific polarization index

    chan : int, optional
        Filter by specific channel index
    model_update_ran : bool, optional
        ``True`` when ``imaging_dict`` is the result of a model update:
        it is booked first (:func:`record_model_update`) and then tested.
        The imaging cycle loop does not use this. ``False`` (default) for
        the stop test on the residual of a residual update; the entropy
        stop is decided on such a test.

    Returns:
    --------
    stopcode : StopCode
        Aggregate StopCode(imaging, model_update) across the selected planes.
        imaging=0 (CONTINUE) while *any* selected plane is still active;
        once every plane has stopped it is a representative nonzero code
        (the shared code if uniform, else the largest, which hides the other
        reasons). Per-plane codes are available in ``stop_code_imaging`` /
        ``stop_code_model_update``.

    stopdescription : str
        Human-readable description of the aggregate stop reason. If the planes
        stopped for different reasons it names all of them with their number of
        planes, first those that the user can change something about.

    Side Effects:
    -------------
    Evaluates every selected ``(time, pol, chan)`` plane and
    writes that plane's own StopCode and description into the 'stop_code'
    and 'stop_description' fields of the corresponding imaging_dict entry,
    overwriting the placeholder set by the deconvolver. With
    ``max_cycles="auto"`` the entry also gets the plane's predicted limit
    as 'max_cycles_auto' (the ``max_cycles_auto`` of the state). Also allocates /
    updates the per-plane ``max_iter_remaining``, ``stop_code_imaging`` and
    ``stop_code_model_update`` arrays.

    Raises:
    -------
    ValueError
        While ``max_cycles`` is an unresolved ``"auto"``.

    Example:
    --------
    >>> cycle_control_state = make_cycle_control_state(max_iter=100, threshold=0.01)
    >>> # After a residual update...
    >>> stopcode, desc = check_convergence(cycle_control_state, residual_imaging_dict)
    >>> if stopcode.imaging != 0:
    >>>     print(f"Converged: {desc}")
    >>> # Check both the imaging and the model update stop code
    >>> if stopcode.imaging != 0 or stopcode.model_update != 0:
    >>>     print(f"Stopped: imaging={stopcode.imaging}, model_update={stopcode.model_update}")
    """
    _ensure_state(cycle_control_state, imaging_dict)
    _require_resolved_max_cycles(cycle_control_state)
    if model_update_ran:
        record_model_update(
            cycle_control_state, imaging_dict, time=time, pol=pol, chan=chan
        )

    # Evaluate every selected plane independently and record its own stop
    # code. The aggregate returned to the caller is CONTINUE while any
    # plane is still active.
    selected = {
        key: fields
        for key, fields in imaging_dict.items()
        if matches(key, time, pol, chan)
    }
    for key, fields in selected.items():
        idx = _key_index(key)
        peak_residual = abs(_latest(fields, "peakres", 0.0))
        masksum = _latest(fields, "masksum", 0)
        remaining = int(cycle_control_state["max_iter_remaining"][idx])
        threshold = plane_threshold(cycle_control_state, idx[2])

        # Entropy of the fresh residual of this plane against the highest
        # entropy of its earlier imaging cycles.
        if cycle_control_state["entropy_stop"] and not model_update_ran:
            _follow_entropy(cycle_control_state, idx, fields)

        # Imaging cycle stopping criteria, in priority order (per plane):
        #   1 zero mask, 2 iteration limit, 3 threshold, 4 residual entropy,
        #   5 divergence, 6 imaging cycle limit, 7 no progress
        if masksum == 0:
            maj = IMAGING_ZERO_MASK
        elif remaining <= 0:
            maj = IMAGING_MAX_ITER
        elif threshold > 0 and peak_residual <= threshold * (
            1 + cycle_control_state["threshold_tolerance"]
        ):
            maj = IMAGING_THRESHOLD
        elif cycle_control_state["entropy_stopped"][idx]:
            maj = IMAGING_ENTROPY
        elif cycle_control_state["divergence_stopped"][idx]:
            maj = IMAGING_DIVERGENCE
        elif cycle_control_state["stop_code_of_channel"][idx]:
            maj = int(cycle_control_state["stop_code_of_channel"][idx])
        elif (
            cycle_control_state["max_cycles"] != -1
            and cycle_control_state["max_cycles"] <= 0
        ):
            maj = IMAGING_MAX_CYCLES
        elif (
            cycle_control_state["zero_iter_model_updates"][idx]
            >= NO_PROGRESS_MODEL_UPDATES
        ):
            maj = IMAGING_NO_PROGRESS
        else:
            maj = IMAGING_CONTINUE

        cycle_control_state["stop_code_imaging"][idx] = maj

    if (
        cycle_control_state["polarization_threshold_fraction"] > 0
        and not model_update_ran
    ):
        _follow_levels(cycle_control_state, imaging_dict, time, chan)
    # Waiting does not help the planes that share a level if none of them is
    # above it: their fraction is the lowest one at once.
    for key in _planes_at_rest(cycle_control_state, imaging_dict):
        if key in selected:
            cycle_control_state["updates_since_channel_level_fell"][
                key.time, key.chan
            ] = _UPDATES_TO_LOWEST_FRACTION
    # If they are not above this level, either, they end together, before a
    # residual update that would find the same residual.
    for key in _planes_at_rest(cycle_control_state, imaging_dict):
        if key in selected:
            cycle_control_state["stop_code_imaging"][_key_index(key)] = (
                IMAGING_NO_PROGRESS
            )

    plane_imaging_codes = []
    for key, fields in selected.items():
        idx = _key_index(key)
        maj = int(cycle_control_state["stop_code_imaging"][idx])
        plane_imaging_codes.append(maj)

        # Stamp this plane's stop code/description into the imaging_dict,
        # replacing the placeholder set by the deconvolver. Written
        # directly (not via add_to_imaging_dict()) so it stays a single value.
        fields["stop_code"] = StopCode(
            imaging=maj,
            model_update=int(cycle_control_state["stop_code_model_update"][idx]),
        )
        fields["stop_description"] = IMAGING_STOP_DESCRIPTIONS[maj]
        if cycle_control_state["max_cycles_auto"] is not None:
            fields["max_cycles_auto"] = cycle_control_state["max_cycles_auto"].get(idx)

    # Aggregate across the selected planes.
    if not plane_imaging_codes:
        # No matching planes (e.g. an empty imaging_dict): nothing left to
        # clean, so report a stop (matches the historical zero-mask result).
        agg_imaging = IMAGING_ZERO_MASK
        cycle_control_state["stopdescription"] = IMAGING_STOP_DESCRIPTIONS[
            IMAGING_ZERO_MASK
        ]
    elif any(m == IMAGING_CONTINUE for m in plane_imaging_codes):
        agg_imaging = IMAGING_CONTINUE
        cycle_control_state["stopdescription"] = IMAGING_STOP_DESCRIPTIONS[
            IMAGING_CONTINUE
        ]
    elif len(set(plane_imaging_codes)) == 1:
        agg_imaging = plane_imaging_codes[0]
        cycle_control_state["stopdescription"] = IMAGING_STOP_DESCRIPTIONS[agg_imaging]
    else:
        # All planes stopped, but for different reasons.
        agg_imaging = max(plane_imaging_codes)
        reasons = ", ".join(
            f"{plane_imaging_codes.count(code)} {what}"
            for code, what in _WHAT_PLANES_DID.items()
            if code in plane_imaging_codes
        )
        cycle_control_state["stopdescription"] = f"All planes stopped: {reasons}"

    cycle_control_state["stopcode"] = StopCode(
        imaging=agg_imaging, model_update=MODEL_UPDATE_CONTINUE
    )
    return cycle_control_state["stopcode"], cycle_control_state["stopdescription"]


def record_model_update(
    cycle_control_state,
    imaging_dict: dict,
    time: int | None = None,
    pol: int | None = None,
    chan: int | None = None,
    has_changed=None,
) -> None:
    """Book one model update for the stop test after the next residual update.

    For every selected plane: the run of model updates without progress
    (no progress stop), the model update stop code the deconvolver
    reported in the ``stop_code`` placeholder of the entry,
    and the run of diverged model updates (divergence stop). A plane given
    no iterations reports ``MODEL_UPDATE_CONTINUE`` and keeps its code and
    its run of diverged model updates. Nothing is decided here and
    ``stopcode`` is left as it is: :func:`check_convergence` decides on
    the residual the next residual update recomputes.

    A plane of a mosaic that is cleaned in windows has the code of divergence if
    one of them diverged (``n_diverged_windows``). A window counts only if it
    diverged in a search for new sources, not in a step at the known point sources
    (``refinement_fraction``). If the peak of the plane got smaller all the same,
    from ``start_peakres`` to ``peakres``, its run of diverged model updates ends.

    A model update without an iteration makes no progress in a plane, unless it
    moved components of the sky model to other pixels. With a
    ``polarization_threshold_fraction`` above 0 this is a model update that
    subtracted no component from the plane: the one iteration Asp reports for a
    plane that starts below its ``threshold_per_cycle`` does not count. Nor does
    a model update that left the sky model of the plane as it was
    (``has_changed``), whatever the deconvolver has counted. A listed point source
    that the fit has changed is progress, also if no pixel is another one.

    With a fraction above 0 a plane can also wait for a brighter one. It waits
    when three things are true:

    - nothing was subtracted from it;
    - its clean mask was empty, or its peak at the start of the model update was
      above 0 and at most the larger of ``threshold_per_cycle`` and
      ``threshold * (1 + threshold_tolerance)``;
    - a component was subtracted from another polarization plane of its time and
      channel, or the fraction that they share can still fall
      (:func:`_fraction_in_use`).

    Cleaning the other plane can lower the level they share, lift the waiting
    plane above its ``threshold``, or uncover emission for its automatic mask. A
    smaller fraction lowers this level, too. So a later model update can clean
    the plane, and its run of model updates without progress starts again at 0.
    Where no model update changes the brighter plane, that one ends, and the
    others go on with a smaller fraction.

    The residual of a waiting plane changes only by rounding. A fall of its
    entropy by rounding must not stop it before it is cleaned, so its highest
    entropy (``max_entropy``) is forgotten.

    Parameters
    ----------
    cycle_control_state : dict
        Cycle control state (:func:`make_cycle_control_state`).
    imaging_dict : dict
        Result of the model update: ``iter_done`` and ``stop_code``, and with
        a ``polarization_threshold_fraction`` above 0 also ``start_peakres``,
        ``threshold_per_cycle`` and the component counts
        (``n_point_components``, ...). For a mosaic that is cleaned in windows
        also ``n_diverged_windows``, ``start_peakres`` and ``peakres``, and with a
        list of point sources ``n_fitted_point_sources``.
    time, pol, chan : int, optional
        Restrict the booking to a selection (otherwise all planes).
    has_changed : numpy.ndarray of bool, [n_time, n_frequency, n_polarization], optional
        Whether the pixels of the sky model of each plane are other ones after the model
        update
        (:func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.find_changed_planes`).
        By default only the counts in ``imaging_dict`` tell.

    Raises
    ------
    ValueError
        If a plane reports a model update stop code that is not in
        ``MODEL_UPDATE_STOP_DESCRIPTIONS``.
    """
    _ensure_state(cycle_control_state, imaging_dict)
    cleaned = {
        key
        for key, fields in imaging_dict.items()
        if _was_cleaned(
            cycle_control_state,
            fields,
            has_changed is None or has_changed[_key_index(key)],
        )
    }
    waiting = _waiting_planes(cycle_control_state, imaging_dict, cleaned)
    for key, fields in imaging_dict.items():
        if not matches(key, time, pol, chan):
            continue
        idx = _key_index(key)
        cycle_control_state["was_cleaned"][idx] = key in cleaned
        if key in waiting:
            cycle_control_state["zero_iter_model_updates"][idx] = 0
            cycle_control_state["max_entropy"][idx] = np.nan
        elif key in cleaned:
            cycle_control_state["zero_iter_model_updates"][idx] = 0
        else:
            cycle_control_state["zero_iter_model_updates"][idx] += 1
        placeholder = fields.get("stop_code", None)
        reported = (
            int(placeholder.model_update)
            if isinstance(placeholder, StopCode)
            else MODEL_UPDATE_CONTINUE
        )
        if reported not in MODEL_UPDATE_STOP_DESCRIPTIONS:
            raise ValueError(
                f"Unknown model-update stop code {reported} for plane {key}."
            )
        if reported == MODEL_UPDATE_CONTINUE:
            continue
        cycle_control_state["stop_code_model_update"][idx] = reported
        # One window can diverge while the others are cleaned.
        is_better = _latest(fields, "n_diverged_windows", 0) > 0 and (
            abs(_latest(fields, "peakres")) < abs(_latest(fields, "start_peakres"))
        )
        if reported == MODEL_UPDATE_DIVERGENCE and not is_better:
            cycle_control_state["diverged_model_updates"][idx] += 1
        else:
            cycle_control_state["diverged_model_updates"][idx] = 0
        if (
            cycle_control_state["max_cycles_divergence"] > 0
            and cycle_control_state["diverged_model_updates"][idx]
            >= cycle_control_state["max_cycles_divergence"]
        ):
            cycle_control_state["divergence_stopped"][idx] = True


def _follow_entropy(cycle_control_state, idx, fields):
    """Entropy stop of one plane, from the residual of a residual update.

    ``fields`` is the plane's imaging_dict entry. Its latest ``entropy`` is
    compared with the highest entropy of the plane's earlier imaging
    cycles (``max_entropy``): a lower value sets ``entropy_stopped``, a
    higher one becomes the new maximum. An entry without an entropy, or
    with one that is not a number (the peak of the residual is above
    ``entropy_max_snr`` times its RMS), changes nothing. Nor does any
    entropy of a plane that has been stopped already: the residual of a
    channel that got its best sky model back can have an earlier, lower one.
    """
    if any(
        cycle_control_state[name][idx]
        for name in ("entropy_stopped", "divergence_stopped", "stop_code_of_channel")
    ):
        return
    entropy = _latest(fields, "entropy", np.nan)
    if entropy is None or not np.isfinite(entropy):
        return
    highest = cycle_control_state["max_entropy"][idx]
    if np.isfinite(highest) and entropy < highest:
        cycle_control_state["entropy_stopped"][idx] = True
    elif not np.isfinite(highest) or entropy > highest:
        cycle_control_state["max_entropy"][idx] = entropy


def update_counts(
    cycle_control_state,
    imaging_dict: dict,
    time: int | None = None,
    pol: int | None = None,
    chan: int | None = None,
) -> None:
    """
    Update iteration counts after a imaging cycle completes.

    Updates:
    --------
    1. Extracts iterations_done from imaging_dict
    2. Decrements max_iter_remaining by iterations_done
    3. Decrements max_cycles by 1 (if not -1)
    4. Increments cycles_done and total_iter_done
    5. Enforces floor values (no negatives)

    Parameters:
    -----------
    cycle_control_state : dict
        Cycle control state (:func:`make_cycle_control_state`).
    imaging_dict : dict
        imaging_dict containing iteration statistics including:
        - 'iter_done': Number of iterations completed in this imaging cycle

    time : int, optional
        Filter by specific time index

    pol : int, optional
        Filter by specific polarization index

    chan : int, optional
        Filter by specific channel index

    Raises:
    -------
    ValueError
        While ``max_cycles`` is an unresolved ``"auto"``
        (:func:`resolve_max_cycles`).

    Example:
    --------
    >>> cycle_control_state = make_cycle_control_state(max_iter=1000, max_cycles=5)
    >>> # After imaging cycle completes...
    >>> update_counts(cycle_control_state, imaging_dict)
    >>> # max_iter_remaining is an (ntime, nchan, npol) array, one
    >>> # remaining budget per plane -- not a scalar.
    >>> print(cycle_control_state["max_iter_remaining"], cycle_control_state["max_cycles"], cycle_control_state["cycles_done"])
    [[[900]]] 4 1
    """
    # Only update if not converged (check both the imaging and the model update code)
    if (
        cycle_control_state["stopcode"].imaging != IMAGING_CONTINUE
        or cycle_control_state["stopcode"].model_update != MODEL_UPDATE_CONTINUE
    ):
        return

    _ensure_state(cycle_control_state, imaging_dict)
    _require_resolved_max_cycles(cycle_control_state)

    # Decrement the global imaging cycle count (imaging cycles are shared
    # across planes) once per call.
    if cycle_control_state["max_cycles"] != -1:
        cycle_control_state["max_cycles"] = max(
            cycle_control_state["max_cycles"] - 1, 0
        )

    # Decrement each selected plane's remaining iterations by the work it
    # did this cycle. Planes that already stopped are left untouched.
    cycle_iters = 0
    for key, fields in imaging_dict.items():
        if not matches(key, time, pol, chan):
            continue
        idx = _key_index(key)
        iters = int(_latest(fields, "iter_done", 0))
        if cycle_control_state["stop_code_imaging"][idx] == IMAGING_CONTINUE:
            cycle_control_state["max_iter_remaining"][idx] = max(
                int(cycle_control_state["max_iter_remaining"][idx]) - iters, 0
            )
        cycle_iters += iters

    # Update tracking counters
    cycle_control_state["cycles_done"] += 1
    cycle_control_state["total_iter_done"] += cycle_iters


def update_parameters(
    cycle_control_state,
    max_iter: int | None = None,
    max_iter_per_cycle: int | None = None,
    max_cycles: int | None = None,
    threshold: float | None = None,
    psf_sidelobe_factor: float | None = None,
) -> tuple[int, str]:
    """
    Update cycle control parameters with validation.

    This implements CASA's interactive parameter update from _gclean.py:127-180.
    Used in interactive clean workflows.

    Parameters:
    -----------
    cycle_control_state : dict
        Cycle control state (:func:`make_cycle_control_state`).
    max_iter : int, optional
        New maximum iteration count

    max_iter_per_cycle : int, optional
        New iterations per model update

    max_cycles : int, optional
        New imaging cycle limit (checked by :func:`validate_max_cycles`).
        ``"auto"`` is refused: it is given when the state is
        made and resolved from the dirty image.

    threshold : float or str, optional
        New stopping threshold (can include units like "10mJy")

    psf_sidelobe_factor : float, optional
        New cycle factor for adaptive thresholding

    Returns:
    --------
    error_code : int
        0 if successful, -1 if validation failed

    error_message : str
        Empty string if successful, error description if failed
    """
    # Update and validate max_iter (the total budget) and reset the per-plane
    # max_iter_remaining array to it if that array has already been allocated.
    if max_iter is not None:
        try:
            max_iter_int = int(max_iter)
            if max_iter_int < -1:
                return -1, "max_iter must be >= -1"
            cycle_control_state["max_iter"] = max_iter_int
            if cycle_control_state["max_iter_remaining"] is not None:
                cycle_control_state["max_iter_remaining"][...] = max_iter_int
        except (ValueError, TypeError):
            return -1, "max_iter must be an integer"

    # Update and validate max_iter_per_cycle
    if max_iter_per_cycle is not None:
        try:
            max_iter_per_cycle_int = int(max_iter_per_cycle)
            if max_iter_per_cycle_int < -1:
                return -1, "max_iter_per_cycle must be >= -1"
            cycle_control_state["max_iter_per_cycle"] = max_iter_per_cycle_int
        except (ValueError, TypeError):
            return -1, "max_iter_per_cycle must be an integer"

    # Update and validate max_cycles
    if max_cycles is not None:
        if _is_auto_max_cycles(max_cycles):
            return (
                -1,
                f'max_cycles="{AUTO_MAX_CYCLES}" is given when the controller '
                "is created (it is resolved from the dirty image), not updated",
            )
        try:
            cycle_control_state["max_cycles"] = validate_max_cycles(max_cycles)
        except ValueError:
            return -1, f"max_cycles must be an integer >= -1; got {max_cycles!r}"

    # Update and validate threshold
    if threshold is not None:
        try:
            if isinstance(threshold, str):
                threshold_float = _parse_threshold_string(threshold)
                if threshold_float < 0:
                    return -1, "threshold must be >= 0"
                cycle_control_state["threshold"] = threshold_float
            else:
                threshold_float = float(threshold)
                if threshold_float < 0:
                    return -1, "threshold must be >= 0"
                cycle_control_state["threshold"] = threshold_float
        except (ValueError, TypeError):
            return (
                -1,
                "threshold must be a number, or a number with units (Jy/mJy/uJy)",
            )

    # Update and validate psf_sidelobe_factor
    if psf_sidelobe_factor is not None:
        try:
            psf_sidelobe_factor_float = float(psf_sidelobe_factor)
            if psf_sidelobe_factor_float <= 0:
                return -1, "psf_sidelobe_factor must be > 0"
            cycle_control_state["psf_sidelobe_factor"] = psf_sidelobe_factor_float
        except (ValueError, TypeError):
            return -1, "psf_sidelobe_factor must be a number"

    return 0, ""


def _parse_threshold_string(threshold_str: str) -> float:
    """Parse threshold string with units (Jy, mJy, uJy) to float."""
    threshold_str = threshold_str.strip()

    if "uJy" in threshold_str:
        return float(threshold_str.replace("uJy", "")) / 1e6
    elif "mJy" in threshold_str:
        return float(threshold_str.replace("mJy", "")) / 1e3
    elif "Jy" in threshold_str:
        return float(threshold_str.replace("Jy", ""))
    else:
        raise ValueError(f"Unknown units in threshold string: {threshold_str}")


def reset(cycle_control_state) -> None:
    """Reset the cycle control state to initial state."""
    if cycle_control_state["max_iter_remaining"] is not None:
        cycle_control_state["max_iter_remaining"][...] = cycle_control_state["max_iter"]
    reset_stopcode(cycle_control_state)
    cycle_control_state["cycles_done"] = 0
    cycle_control_state["total_iter_done"] = 0


def reset_stopcode(cycle_control_state) -> None:
    """Reset the aggregate and per-plane stop codes of the state."""
    cycle_control_state["stopcode"] = StopCode(
        imaging=IMAGING_CONTINUE, model_update=MODEL_UPDATE_CONTINUE
    )
    cycle_control_state["stopdescription"] = IMAGING_STOP_DESCRIPTIONS[IMAGING_CONTINUE]
    _start_planes_again(cycle_control_state, ...)


def go_on_with_one_level(cycle_control_state, time, chan) -> None:
    """Let a channel go on from an earlier sky model with one level of the cleaning.

    Its planes have the iterations that are left. All that is followed from one residual
    update to the next starts again, as the highest entropy, the levels and the model
    updates without progress: it belongs to the sky models that came after this one.
    """
    _start_planes_again(cycle_control_state, (time, chan))
    cycle_control_state["has_one_level"][time, chan] = True


def _start_planes_again(cycle_control_state, planes):
    """Set the per-plane arrays, but not the iterations left, to the values of new planes.

    ``planes`` is an index of these arrays.
    """
    for arrays in (_PLANE_ARRAYS, _REFRESHED_ARRAYS):
        for attr, fill, _ in arrays:
            if cycle_control_state[attr] is not None:
                cycle_control_state[attr][planes] = fill


def get_state(cycle_control_state) -> dict[str, Any]:
    """Get current state of cycle control as a dictionary.

    Note: The stopcode is serialized as a dict with 'imaging' and 'model_update' keys
    to preserve the namedtuple structure across serialization.
    """
    return {
        "max_iter_remaining": cycle_control_state["max_iter_remaining"].tolist()
        if cycle_control_state["max_iter_remaining"] is not None
        else None,
        "max_cycles": cycle_control_state["max_cycles"],
        "max_iter": cycle_control_state["max_iter"],
        "threshold": list(cycle_control_state["threshold"])
        if np.ndim(cycle_control_state["threshold"])
        else cycle_control_state["threshold"],
        "threshold_sigma": cycle_control_state["threshold_sigma"],
        "threshold_tolerance": cycle_control_state["threshold_tolerance"],
        "polarization_threshold_fraction": cycle_control_state[
            "polarization_threshold_fraction"
        ],
        "refinement_fraction": cycle_control_state["refinement_fraction"],
        "gain": cycle_control_state["gain"],
        "psf_sidelobe_factor": cycle_control_state["psf_sidelobe_factor"],
        "min_psf_fraction": cycle_control_state["min_psf_fraction"],
        "max_psf_fraction": cycle_control_state["max_psf_fraction"],
        "max_iter_per_cycle": cycle_control_state["max_iter_per_cycle"],
        "entropy_stop": cycle_control_state["entropy_stop"],
        "entropy_max_snr": cycle_control_state["entropy_max_snr"],
        "entropy_spatial_bins": cycle_control_state["entropy_spatial_bins"],
        "entropy_flux_bins": cycle_control_state["entropy_flux_bins"],
        "max_cycles_divergence": cycle_control_state["max_cycles_divergence"],
        "cycles_done": cycle_control_state["cycles_done"],
        "total_iter_done": cycle_control_state["total_iter_done"],
        "stopcode": {
            "imaging": cycle_control_state["stopcode"].imaging,
            "model_update": cycle_control_state["stopcode"].model_update,
        },
        "stopdescription": cycle_control_state["stopdescription"],
    }


# ============================================================================
# Convergence Visualization
# ============================================================================


def plot_convergence_history(imaging_dict, time=0, stokes="I", chan=0, **kwargs):
    """
    Plot interactive convergence history from imaging_dict.

    Creates an interactive HoloViews plot showing peak residual and model flux
    evolution over iterations, with widgets to select Stokes parameter and channel.
    Displays dual y-axis plot with Peak Residual (left, blue) and Model Flux (right, red).

    Parameters
    ----------
    imaging_dict : dict
        imaging_dict with convergence history (peakres, iter_done, model_flux fields)
    time : int, optional
        Time index to plot (default: 0)
    stokes : str, optional
        Initial Stokes parameter to display: 'I', 'Q', 'U', or 'V' (default: 'I')
    chan : int, optional
        Initial channel index to display (default: 0)
    **kwargs : dict, optional
        Additional plotting options:
        - width : int, plot width in pixels per subplot (default: 700)
        - height : int, plot height in pixels (default: 400)
        - responsive : bool, make plot responsive (default: False)

    Returns
    -------
    holoviews.DynamicMap
        Interactive dual y-axis plot with Stokes and channel selector widgets

    Examples
    --------
    >>> rd = {}
    >>> for cycle in range(5):
    ...     add_to_imaging_dict(rd, {'peakres': 1.0 * 0.7**cycle, 'iter_done': 100, 'model_flux': 0.5 * cycle},
    ...                         time=0, pol=0, chan=0)
    >>> plot = plot_convergence_history(rd, time=0, stokes='I', chan=0)
    >>> plot  # Display in Jupyter notebook

    Notes
    -----
    - Requires holoviews with bokeh backend
    - Uses lazy imports to avoid hard dependency
    - Displays error message if selected (time, pol, chan) not found
    - Falls back to single-axis plot if no model_flux data in imaging_dict
    """
    stokes_to_pol = {"I": 0, "Q": 1, "U": 2, "V": 3}

    # Plotting parameters for make_plot
    width = kwargs.get("width", 700)
    height = kwargs.get("height", 400)
    responsive = kwargs.get("responsive", False)

    def make_plot(stokes_sel, chan_sel):
        """
        Generate a convergence plot for given Stokes and channel selection.

        This function is called by HoloViews DynamicMap when widget values change.

        Parameters
        ----------
        stokes_sel : str
            Stokes parameter selection ('I', 'Q', 'U', 'V')
        chan_sel : int
            Channel index selection

        Returns
        -------
        holoviews.Curve
            Convergence history curve or empty curve with error message
        """
        # Lazy imports
        try:
            import holoviews as hv
            import numpy as np

            hv.extension("bokeh")
        except ImportError as e:
            raise ImportError(
                "plot_convergence_history requires holoviews and bokeh. "
                "Install with: pip install holoviews bokeh"
            ) from e

        pol_sel = stokes_to_pol.get(stokes_sel, 0)

        # Get data for this (time, pol, chan)
        key = Key(time=time, pol=pol_sel, chan=chan_sel)

        if key not in imaging_dict:
            # Show error message
            return hv.Curve([]).opts(
                title=f"No data for Time={time}, Stokes={stokes_sel}, Channel={chan_sel}",
                xlabel="Cumulative Iterations",
                ylabel="Peak Residual (Jy)",
                width=width,
                height=height,
                show_grid=True,
            )

        data = imaging_dict[key]

        # Extract history
        peakres_history = data.get("peakres", [])
        iter_done_history = data.get("iter_done", [])
        model_flux_history = data.get("model_flux", [])

        # Handle single values (convert to list)
        if not isinstance(peakres_history, list):
            peakres_history = [peakres_history]
        if not isinstance(iter_done_history, list):
            iter_done_history = [iter_done_history]
        if not isinstance(model_flux_history, list):
            model_flux_history = [model_flux_history]

        if not peakres_history or not iter_done_history:
            return hv.Curve([]).opts(
                title=f"No convergence history - Time={time}, Stokes={stokes_sel}, Channel={chan_sel}",
                xlabel="Cumulative Iterations",
                ylabel="Peak Residual (Jy)",
                width=width,
                height=height,
                show_grid=True,
            )

        # Prepend initial state at iteration 0
        start_peakres_history = data.get("start_peakres", [])
        start_model_flux_history = data.get("start_model_flux", [])
        if not isinstance(start_peakres_history, list):
            start_peakres_history = [start_peakres_history]
        if not isinstance(start_model_flux_history, list):
            start_model_flux_history = [start_model_flux_history]

        if start_peakres_history:
            peakres_history = [start_peakres_history[0]] + list(peakres_history)
        if start_model_flux_history:
            model_flux_history = [start_model_flux_history[0]] + list(
                model_flux_history
            )

        # Calculate cumulative iterations (with 0 prepended for initial state)
        cumulative_iters = np.concatenate([[0], np.cumsum(iter_done_history)])

        # Create peak residual curve (left y-axis)
        peakres_data = list(zip(cumulative_iters, peakres_history, strict=False))
        peakres_curve = hv.Curve(
            peakres_data, kdims=["Cumulative Iterations"], vdims=["Peak Residual (Jy)"]
        ).opts(
            color="blue",
            line_width=2,
            tools=["hover"],
        )

        # Create model flux curve (right y-axis) if available
        if model_flux_history and any(f is not None for f in model_flux_history):
            modelflux_data = list(
                zip(cumulative_iters, model_flux_history, strict=False)
            )
            modelflux_curve = hv.Curve(
                modelflux_data,
                kdims=["Cumulative Iterations"],
                vdims=["Model Flux (Jy)"],
            ).opts(
                color="red",
                line_width=2,
                tools=["hover"],
            )

            # Overlay both curves with dual y-axes
            overlay = (peakres_curve * modelflux_curve).opts(
                title=f"Convergence History - Time={time}, Stokes={stokes_sel}, Channel={chan_sel}",
                xlabel="Cumulative Iterations",
                ylabel="Peak Residual (Jy)",
                width=width,
                height=height,
                show_grid=True,
                show_legend=True,
                responsive=responsive,
                multi_y=True,  # Enable dual y-axes
            )
            return overlay
        else:
            # Fall back to single plot if no model flux data
            return peakres_curve.opts(
                title=f"Convergence History - Time={time}, Stokes={stokes_sel}, Channel={chan_sel}",
                xlabel="Cumulative Iterations",
                ylabel="Peak Residual (Jy)",
                width=width,
                height=height,
                show_grid=True,
                show_legend=True,
                tools=["hover"],
                responsive=responsive,
            )

    # Lazy imports
    try:
        import holoviews as hv

        hv.extension("bokeh")
    except ImportError as e:
        raise ImportError(
            "plot_convergence_history requires holoviews and bokeh. "
            "Install with: pip install holoviews bokeh"
        ) from e

    # Extract available channels and stokes from imaging_dict
    available_keys = list(imaging_dict.keys())
    if not available_keys:
        return hv.Curve([]).opts(
            title="No data in imaging_dict",
            xlabel="Cumulative Iterations",
            ylabel="Peak Residual (Jy)",
        )

    channels = sorted({k.chan for k in available_keys if k.time == time})
    pols = sorted({k.pol for k in available_keys if k.time == time})
    stokes_available = [s for s, p in stokes_to_pol.items() if p in pols]

    if not channels:
        return hv.Curve([]).opts(
            title=f"No data for time={time}",
            xlabel="Cumulative Iterations",
            ylabel="Peak Residual (Jy)",
        )

    # Create widgets
    if stokes_available:
        stokes_default = stokes if stokes in stokes_available else stokes_available[0]
    else:
        stokes_default = "I"

    chan_default = chan if chan in channels else (channels[0] if channels else 0)

    # Create DynamicMap with widgets
    dmap = hv.DynamicMap(make_plot, kdims=["Stokes", "Channel"])
    dmap = dmap.redim.values(
        Stokes=stokes_available if stokes_available else ["I"],
        Channel=channels if channels else [0],
    )
    dmap = dmap.redim.default(Stokes=stokes_default, Channel=chan_default)

    return dmap


# ============================================================================
# imaging_dict Pretty-Printing
# ============================================================================


def format_imaging_dict(combined_imaging_dict, float_format="{:.6g}"):
    """Return a human-readable string representation of a deconvolution imaging_dict.

    A deconvolution imaging_dict maps ``Key(time, pol, chan)`` planes to field
    dicts that mix constant parameters (``max_iter``, ``threshold``, ...) with
    per-imaging cycle history lists (``peakres``, ``iter_done``, ``model_flux``,
    ...). The default ``repr`` dumps the planes on one very long line, which is
    hard to read. This formatter groups each plane, separates scalar parameters
    from the per-cycle history, and lays the history out as an aligned table
    with one column per imaging cycle (the record of the imaging cycle loop
    ends with a column ``stop``, its closing stop test). Numpy scalars
    (``np.float64``, ``np.str_``) are unwrapped so they print as plain
    values; an array in the history (the
    iteration history of a model update, ``record_iteration_history``) prints
    as the number of its values.

    Parameters
    ----------
    combined_imaging_dict : dict
        Mapping of ``Key(time, pol, chan)`` -> field dict.
    float_format : str, optional
        Format string applied to floating point values (default ``"{:.6g}"``).

    Returns
    -------
    str
        The formatted, multi-line representation.
    """

    def to_py(v):
        # Unwrap numpy scalars (np.float64, np.str_, ...) to native Python types.
        return v.item() if hasattr(v, "item") else v

    def fmt(v):
        if isinstance(v, np.ndarray) and v.ndim:
            return f"<{v.size} values>"
        v = to_py(v)
        if v is None:
            return "None"
        if isinstance(v, float):
            return float_format.format(v)
        return str(v)

    if not combined_imaging_dict:
        return "<empty deconvolve dict>"

    lines = []
    for key, fields in combined_imaging_dict.items():
        # Split fields into per-cycle history (lists) and scalar parameters.
        history = {f: list(v) for f, v in fields.items() if isinstance(v, list)}
        scalars = {f: v for f, v in fields.items() if not isinstance(v, list)}

        time = getattr(key, "time", key[0] if len(key) > 0 else "?")
        pol = getattr(key, "pol", key[1] if len(key) > 1 else "?")
        chan = getattr(key, "chan", key[2] if len(key) > 2 else "?")
        stokes = scalars.get("stokes")
        header = f"Key(time={time}, pol={pol}, chan={chan})"
        if stokes is not None:
            header += f"  -  Stokes {to_py(stokes)}"

        lines.append("=" * 78)
        lines.append(header)
        lines.append("-" * 78)

        # Scalar parameters (skip stokes, already shown in the header).
        scalar_items = [(f, v) for f, v in scalars.items() if f != "stokes"]
        if scalar_items:
            label_w = max(len(f) for f, _ in scalar_items)
            lines.append("Parameters:")
            for f, v in scalar_items:
                lines.append(f"  {f:<{label_w}} : {fmt(v)}")

        # Per-cycle history table (one column per imaging cycle). The record of
        # the imaging cycle loop ends with the closing stop test, which has no
        # model update fields (start_peakres).
        if history:
            n_cycles = max(len(v) for v in history.values())
            label_w = max([len(f) for f in history] + [len("cycle")])
            # Format every cell, then right-justify to a uniform width.
            formatted = {f: [fmt(x) for x in v] for f, v in history.items()}
            closing = int(
                ends_with_stop_test(
                    history.get("iter_done", []), history.get("start_peakres", [])
                )
            )
            n_model_updates = n_cycles - closing
            cycle_labels = [str(i) for i in range(n_model_updates)] + ["stop"] * closing
            cell_w = max(
                [len(c) for cells in formatted.values() for c in cells]
                + [len(c) for c in cycle_labels]
            )

            def row(label, cells, cell_w=cell_w, label_w=label_w):
                padded = " ".join(f"{c:>{cell_w}}" for c in cells)
                return f"  {label:<{label_w}} : {padded}"

            plural = "s" if n_model_updates != 1 else ""
            stop = " and the closing stop test" if closing else ""
            lines.append(f"Per-cycle history ({n_model_updates} cycle{plural}{stop}):")
            lines.append(row("cycle", cycle_labels))
            for f, cells in formatted.items():
                lines.append(row(f, cells))
        lines.append("")

    return "\n".join(lines)


def print_imaging_dict(combined_imaging_dict, float_format="{:.6g}"):
    """Pretty-print a deconvolution imaging_dict. See :func:`format_imaging_dict`."""
    print(format_imaging_dict(combined_imaging_dict, float_format=float_format))


def _clean_mask(img_xds, image_data_group_in_name, primary_beam_limit, use_mask=True):
    """The clean mask of a residual data group as a bool cube, or ``None``.

    The mask of the data group or, before the first model update has made
    it, the mask that model update makes
    (:func:`~astroviper.processing_functions.image_analysis.make_mask.make_mask`
    with ``primary_beam_limit``: the nonzero primary beam at or above
    ``primary_beam_limit``), made without a float copy of the primary beam and
    without touching ``img_xds``.
    ``None`` when the data group has neither a mask nor a primary beam.
    Without ``use_mask`` always the one of the primary beam.
    """
    data_group = img_xds.attrs["data_groups"][image_data_group_in_name]
    mask_name = data_group.get("mask", None) if use_mask else None
    if mask_name is not None and mask_name in img_xds:
        return img_xds[mask_name].values.astype(bool, copy=False)
    primary_beam_name = data_group.get("primary_beam", None)
    if primary_beam_name is None or primary_beam_name not in img_xds:
        return None
    return primary_beam_support(img_xds[primary_beam_name].values, primary_beam_limit)


def build_residual_imaging_dict(
    img_xds,
    image_data_group_in_name,
    cycle_control_params,
    processing_function_threads=1,
):
    """Seed a per-plane ``imaging_dict`` of peak-residual/masksum stats
    straight from the current residual image, no deconvolution involved.

    The record of the stop test after every residual update
    (:func:`check_convergence`) and the seed of the per cycle
    limits of the model update that follows it (:func:`get_per_cycle_limits`).
    The clean mask is the mask of the data group or, before the first model
    update has made it, the mask that model update makes
    (``primary_beam_limit``); ``img_xds`` is not modified. Without a mask and
    a primary beam every pixel counts.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset providing the residual image.
    image_data_group_in_name : str
        Name of the entry in ``img_xds.attrs["data_groups"]`` whose
        ``"sky"`` key resolves to the residual variable.
    cycle_control_params : dict
        Cycle control parameters; ``gain`` seeds the placeholder
        per-plane field and ``primary_beam_limit`` (default 0) gives the
        clean mask before the first model update, and the pixels that count in
        an image whose noise ends with its primary beam
        (:func:`~astroviper.processing_functions.image_analysis.make_mask.primary_beam_of_noise`).
        The entropy of the residual
        is worked out with ``entropy_max_snr``, ``entropy_spatial_bins`` and
        ``entropy_flux_bins``.
    processing_function_threads : int, optional
        The result does not depend on it.

    Returns
    -------
    dict
        Per-plane ``peakres`` (the absolute peak of the residual inside the
        clean mask, 0 for an empty mask), ``peakres_nomask`` (that of the
        whole plane), ``masksum`` (the pixels of the clean mask) and
        ``iter_done`` (0), keyed by ``Key(time, pol, chan)``, ``entropy`` and
        ``residual_snr``, the entropy of the whole plane and the ratio of the
        peak inside the same clean mask to the RMS of the plane
        (:func:`~astroviper.processing_functions.image_analysis.image_statistics.image_residual_entropy`),
        and the statistics of the residual inside and outside the clean mask
        (:func:`~astroviper.processing_functions.image_analysis.image_statistics.plane_residual_statistics`).
        With ``max_cycles=0`` (no model update follows) the entropy,
        ``residual_snr`` and the residual statistics are NaN, not measured.
        With ``beam_models`` ``chi_squared`` and ``n_valid`` of the channel
        (:func:`~astroviper.processing_functions.imaging.residual_update.chi_squared.add_chi_squared`).
        With ``record_iteration_history`` also an empty array for every field
        of ``ITERATION_HISTORY_FIELDS`` (no iteration ran), so that a merged
        record holds one iteration history per entry of ``iter_done``.
    """
    entropy_stop, entropy_max_snr, entropy_spatial_bins, entropy_flux_bins = (
        validate_entropy_params(cycle_control_params)
    )
    record_iteration_history = cycle_control_params.get(
        "record_iteration_history", False
    )
    residual_data_group = img_xds.attrs["data_groups"][image_data_group_in_name]
    residual = img_xds[residual_data_group["sky"]].values
    # plane by plane and block by block: no copy of the residual cube
    plane_peak_nomask = imgstats.cube_plane_abs_max(
        residual, processing_function_threads=processing_function_threads
    )
    ntime, nfreq, npol = plane_peak_nomask.shape
    primary_beam_limit = cycle_control_params.get("primary_beam_limit", 0.0)
    mask = _clean_mask(img_xds, image_data_group_in_name, primary_beam_limit)
    if mask is None:
        plane_peak = plane_peak_nomask
        masksum = imgstats.get_image_masksum(
            img_xds, data_group_name=image_data_group_in_name
        )
    else:
        plane_peak = imgstats.cube_plane_abs_max(
            residual, mask, processing_function_threads
        )
        masksum = np.empty(plane_peak.shape, dtype=int)
        for index in np.ndindex(masksum.shape):
            masksum[index] = np.count_nonzero(mask[index])
    # A model update cleans all regions of a mosaic down to one level, that of the region
    # with the largest sidelobe.
    max_sidelobe_name = residual_data_group.get(
        "max_sidelobe_all_regions",
        residual_data_group["max_sidelobe_point_spread_function"],
    )
    max_psf_sidelobe_arr = img_xds[max_sidelobe_name].values  # (ntime, nfreq, npol)
    if cycle_control_params.get("max_cycles") == 0:
        entropy = np.full(plane_peak_nomask.shape, np.nan)
        residual_snr = np.full(plane_peak_nomask.shape, np.nan)
        residual_statistics = {
            name: np.full(plane_peak_nomask.shape, np.nan)
            for name in imgstats.RESIDUAL_STATISTICS
        }
    else:
        entropy, residual_snr = imgstats.image_residual_entropy(
            img_xds,
            data_group_name=image_data_group_in_name,
            spatial_bins=entropy_spatial_bins,
            flux_bins=entropy_flux_bins,
            max_snr=entropy_max_snr,
            mask=mask,
            primary_beam_limit=primary_beam_limit,
            processing_function_threads=processing_function_threads,
        )
        residual_statistics = imgstats.cube_residual_statistics(
            residual,
            mask,
            processing_function_threads,
            primary_beam=primary_beam_of_noise(img_xds, image_data_group_in_name),
            primary_beam_limit=primary_beam_limit,
        )
    of_channels = {
        field: img_xds[residual_data_group[field]].values  # (ntime, nfreq)
        for field in CHI_SQUARED_FIELDS
        if field in residual_data_group
    }
    rd = {}
    for tt in range(ntime):
        for nn in range(nfreq):
            for pp in range(npol):
                fields = {
                    "peakres": float(plane_peak[tt, nn, pp]),
                    "peakres_nomask": float(plane_peak_nomask[tt, nn, pp]),
                    "masksum": int(masksum[tt, nn, pp]),
                    "iter_done": 0,
                    "max_psf_sidelobe": float(max_psf_sidelobe_arr[tt, nn, pp]),
                    "gain": cycle_control_params["gain"],
                    "entropy": float(entropy[tt, nn, pp]),
                    "residual_snr": float(residual_snr[tt, nn, pp]),
                    **{
                        field: float(values[tt, nn, pp])
                        for field, values in residual_statistics.items()
                    },
                    **{
                        field: float(values[tt, nn])
                        for field, values in of_channels.items()
                    },
                }
                if record_iteration_history:
                    for field in ITERATION_HISTORY_FIELDS:
                        fields[field] = np.empty(0)
                add_to_imaging_dict(rd, fields, time=tt, pol=pp, chan=nn)
    return rd


def record_cycle_time(imaging_dict, field, seconds):
    """Record the seconds of a step of the imaging cycle for every plane.

    Parameters
    ----------
    imaging_dict : dict
        Record of the cycle. Modified in place.
    field : str
        One of :data:`~astroviper.processing_functions.imaging.utils.imaging_dict.CYCLE_TIMING_FIELDS`.
    seconds : float
        Wall time of the step, shared by the planes it processed.
    """
    for fields in imaging_dict.values():
        fields[field] = [float(seconds)]


def record_gridded_prediction(imaging_dict, setup_products):
    """Record the part of the sky model that the degridder predicted, for every plane.

    With beam models the direct sum predicts the brightest pixels of the sky model and a
    degridder the others
    (:func:`~astroviper.processing_functions.imaging.residual_update.predict_sky_model.predict_sky_model_visibilities`).
    ``gridded_model_flux`` is the sum of the pixels of the plane that went through the
    degridder in the residual update, 0 if there was none, and
    ``gridded_prediction_error`` the error of the degridder in the channel, NaN where
    nothing was measured. A continuum image has the largest of all parts of the data.
    Without beam models nothing is recorded.

    Parameters
    ----------
    imaging_dict : dict
        Record of the cycle. Modified in place.
    setup_products : dict
        The products of the setup, with what the residual update has added.
    """
    if not {"antenna_responses", "taylor_normalization_xds"} & setup_products.keys():
        return
    flux = setup_products.get("gridded_model_flux")
    error = setup_products.get("gridded_prediction_error")
    for key, fields in imaging_dict.items():
        fields["gridded_model_flux"] = [
            0.0 if flux is None else float(flux[key.chan, key.pol])
        ]
        if error is not None:
            fields["gridded_prediction_error"] = float(error[key.chan])


def record_peaks_without_mask(
    imaging_dict, img_xds, image_data_group_in_name, primary_beam_limit
):
    """Record the largest residual of the planes whose clean mask is empty.

    With beam models the emission of such a plane is in the residual of the other
    polarization planes, too, and no model update takes it out. So these must not be
    cleaned below it (``polarization_threshold_fraction``).

    Parameters
    ----------
    imaging_dict : dict
        Statistics of the residual images (:func:`build_residual_imaging_dict`).
        Modified in place: the planes with a ``masksum`` of 0 get
        ``peakres_empty_mask``, the absolute peak inside ``primary_beam_limit`` (Jy).
    img_xds : xarray.Dataset
        The image, with a primary beam.
    image_data_group_in_name : str
        Data group with the residual image as ``sky``. In a continuum image this is the
        residual of the orthonormal Taylor terms, and the peak that of their size
        (:func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.size_of_terms`),
        as ``peakres``.
    primary_beam_limit : float
        That of ``cycle_control_params``.
    """
    from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
        size_of_terms,
    )

    empty = [
        key for key, fields in imaging_dict.items() if _latest(fields, "masksum") == 0
    ]
    if not empty:
        return
    sky = img_xds[img_xds.attrs["data_groups"][image_data_group_in_name]["sky"]]
    inside = _clean_mask(
        img_xds, image_data_group_in_name, primary_beam_limit, use_mask=False
    )
    for key in empty:
        plane = _key_index(key)
        if "taylor_term" in sky.dims:
            residual = size_of_terms(sky.values[key.time, :, key.pol])
        else:
            residual = sky.values[plane]
        peak = imgstats.plane_abs_max(residual, inside[plane])
        imaging_dict[key]["peakres_empty_mask"] = float(peak)


def record_model_step(
    cycle_control_state,
    imaging_dict,
    part,
    chi_squared_excess,
    has_point_sources=False,
):
    """Record the part of its last change that the sky model of each plane has kept.

    If this is 0, no part of the change was useful, and the next model update would propose
    the same one. So the plane is stopped as diverged: it gets no more iterations. With a
    list of point sources it is stopped after ``NO_PROGRESS_MODEL_UPDATES`` such changes in a
    row: the places of the sources come from Stokes I, so the next change of another plane is
    not the same one if Stokes I has kept its own.
    The list also changes a little in a plane without progress, for example in one that
    waits for a brighter one (:func:`record_model_update`): this does not count.
    In a channel that goes on with one level (:func:`go_on_with_one_level`) the count starts
    again, because its next change is another one.

    Parameters
    ----------
    cycle_control_state : dict
        Cycle control state with the arrays of its planes. Modified in place.
    imaging_dict : dict
        Statistics of the residual after the change
        (:func:`build_residual_imaging_dict`). Modified in place: ``model_step`` and
        ``chi_squared_kept``. In a continuum image ``chi_squared`` has a value for each of
        its image channels, which are one sum here.
    part : numpy.ndarray, [n_time, n_frequency, n_polarization]
        From :func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_model_step`.
    chi_squared_excess : numpy.ndarray, [n_time, n_frequency]
        How much larger ``chi_squared`` is than that of the sky model that was kept.
    has_point_sources : bool, optional
        Whether the sky model has a list of point sources.
    """
    _ensure_state(cycle_control_state, imaging_dict)
    is_stopped = part == 0.0
    if has_point_sources:
        rejected = cycle_control_state["rejected_model_updates"]
        rejected[part > 0.0] = 0
        rejected[(part == 0.0) & cycle_control_state["was_cleaned"]] += 1
        # The images can be made again without a model update, and this does not count again.
        cycle_control_state["was_cleaned"][:] = False
        is_stopped = rejected >= NO_PROGRESS_MODEL_UPDATES
    cycle_control_state["divergence_stopped"][is_stopped] = True
    for key, fields in imaging_dict.items():
        fields["model_step"] = [float(part[_key_index(key)])]
        chi_squared = np.sum(fields["chi_squared"][-1])
        kept = chi_squared - chi_squared_excess[key.time, key.chan]
        fields["chi_squared_kept"] = [float(kept)]


def copy_residual_statistics(imaging_dict, residual_imaging_dict):
    """Record the statistics of the residual in the result of a model update.

    A model update reports what the deconvolver did. The statistics of the
    residual it started from belong to the residual update before it, which
    :func:`build_residual_imaging_dict` has measured. This copies ``entropy``,
    ``residual_snr``, ``t_residual_update``, ``gridded_model_flux``,
    ``gridded_prediction_error`` and, if there are any, ``model_step`` and the fields of
    chi squared (``CHI_SQUARED_FIELDS``) of every plane into ``imaging_dict``, and the
    residual statistics
    (:data:`~astroviper.processing_functions.image_analysis.image_statistics.RESIDUAL_STATISTICS`)
    with the prefix ``start_``, so that the merged record holds one value per
    imaging cycle.

    Parameters
    ----------
    imaging_dict : dict
        Result of the model update. Modified in place.
    residual_imaging_dict : dict
        Statistics of the residual the model update started from.
    """
    copied = {
        field: field
        for field in (
            "entropy",
            "residual_snr",
            "t_residual_update",
            "gridded_model_flux",
            "model_step",
            *CHI_SQUARED_FIELDS,
        )
    }
    copied.update({field: f"start_{field}" for field in imgstats.RESIDUAL_STATISTICS})
    copied["peakres_taylor_terms"] = "start_peakres_taylor_terms"
    for key, residual_fields in residual_imaging_dict.items():
        if key not in imaging_dict:
            continue
        for field, name in copied.items():
            if field in residual_fields:
                value = residual_fields[field]
                imaging_dict[key][name] = (
                    list(value) if isinstance(value, list) else [value]
                )
        if "gridded_prediction_error" in residual_fields:
            imaging_dict[key]["gridded_prediction_error"] = residual_fields[
                "gridded_prediction_error"
            ]


def get_per_cycle_limits(cycle_control_state, residual_imaging_dict):
    """Compute the per-plane ``max_iter_per_cycle_updated`` and ``threshold_per_cycle`` for the next model update.

    The controls of every model update are derived from
    ``residual_imaging_dict``, the record of the stop test on the residual the
    residual update before it has just made (each plane's own peak residual
    inside the clean mask): the dirty image for the first model update, the
    fresh residual for a later one.  Both arrays are built per
    ``(time, frequency, polarization)`` plane from that plane's own state and,
    with a ``polarization_threshold_fraction`` above 0, the peaks of the other
    polarization planes of its time and channel, so the result is independent
    of how the cube was chunked across tasks.

    Parameters
    ----------
    cycle_control_state : dict
        State that :func:`calculate_per_cycle_limits` and
        :func:`per_plane_threshold_per_cycle` derive the result from.
    residual_imaging_dict : dict
        :func:`build_residual_imaging_dict` of the residual the latest
        residual update has made, the record of the stop test before this
        model update.

    Returns
    -------
    max_iter_per_cycle_updated : numpy.ndarray
        ``(time, frequency, polarization)`` int array: the iterations each
        plane may spend in the next model update,
        ``min(max_iter_per_cycle, max_iter_remaining)`` per plane (0 for a
        plane the entropy or divergence stop has ended, for one whose channel
        got its best sky model back, and with a
        ``threshold_tolerance`` above 0 for a plane the threshold stop has
        ended).
    threshold_per_cycle : numpy.ndarray
        ``(time, frequency, polarization)`` float array of per-plane stopping
        thresholds for the next model update.
    """
    # Per-plane threshold_per_cycle so each plane is cleaned to its own depth
    # (allocates the per-plane state if needed).
    threshold_per_cycle = per_plane_threshold_per_cycle(
        cycle_control_state, residual_imaging_dict
    )
    # Scalar cap = min(max_iter_per_cycle, largest remaining budget); clipping
    # the per-plane remaining budget with it gives each plane
    # min(max_iter_per_cycle, its own max_iter_remaining). .clip returns a
    # copy; the state's own budget is decremented later by update_counts.
    max_iter_per_cycle_cap, _ = calculate_per_cycle_limits(
        cycle_control_state, residual_imaging_dict
    )
    max_iter_per_cycle_updated = cycle_control_state["max_iter_remaining"].clip(
        max=max_iter_per_cycle_cap
    )
    # A plane that the entropy or divergence stop has ended is not cleaned any
    # further while the other planes of its channel carry on. Nor is one whose
    # channel got its best sky model back.
    for name in ("entropy_stopped", "divergence_stopped", "stop_code_of_channel"):
        if cycle_control_state[name] is not None:
            max_iter_per_cycle_updated[cycle_control_state[name] != 0] = 0
    # Nor is a plane the threshold stop has ended within a tolerance above 0,
    # whose peak can lie above its threshold_per_cycle; without a tolerance the
    # peak is at or below it and the deconvolver does no iteration.
    if (
        cycle_control_state["threshold_tolerance"] > 0
        and cycle_control_state["stop_code_imaging"] is not None
    ):
        max_iter_per_cycle_updated[
            cycle_control_state["stop_code_imaging"] == IMAGING_THRESHOLD
        ] = 0

    return max_iter_per_cycle_updated, threshold_per_cycle


def resolve_auto_max_cycles(
    cycle_control_state,
    residual_imaging_dict,
    ps_xdt,
    img_xds,
    cycle_control_params,
    processing_set_data_group_name="corrected",
    image_data_group_in_name="residual",
    normalization_xds=None,
):
    """Resolve ``max_cycles="auto"`` of ``cycle_control_state`` from the dirty image.

    A no-op unless the state's ``max_cycles`` is still ``"auto"``: the
    imaging cycle loop calls it after every residual update, and only the
    first one, which makes the dirty image, resolves it (see
    :func:`resolve_max_cycles`). The clean mask is the mask
    of the residual data group or, before the first model update has made it,
    the mask that model update makes
    (:func:`~astroviper.processing_functions.image_analysis.make_mask.make_mask`
    with ``primary_beam_limit``). The level of a plane whose threshold is 0
    is its theoretical point source sensitivity, the ``SENSITIVITY`` the
    point spread function pass reports, from the imaging weights of
    ``ps_xdt``
    (:func:`~astroviper.processing_functions.imaging.weight_statistics.calculate_weight_statistics_single_field`;
    the noise of the plane when the weights are absolute, see
    :func:`resolve_max_cycles`). It takes one pass over the
    weights, made only when such a plane has a pixel in its clean mask.
    ``ps_xdt`` and ``img_xds`` are not modified.

    Parameters
    ----------
    cycle_control_state : dict
        State whose ``max_cycles`` is resolved.
    residual_imaging_dict : dict
        :func:`build_residual_imaging_dict` of the dirty image.
    ps_xdt : xarray.DataTree
        The visibilities imaged, whose data group holds the imaging weights
        (``weight_imaging``).
    img_xds : xarray.Dataset
        Image dataset holding the dirty image and the primary beam, in the
        Stokes basis.
    cycle_control_params : dict
        Cycle control parameters; ``primary_beam_limit`` (default 0) gives the
        clean mask of the first model update.
    processing_set_data_group_name : str, optional
        Measurement-set data group of the weights. Default ``"corrected"``.
    image_data_group_in_name : str, optional
        Image data group holding the residual image. Default ``"residual"``.
    normalization_xds : xarray.Dataset, optional
        From
        :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_normalization`
        if the images have flat noise: its ``SENSITIVITY`` is their noise, and the
        weights are not read.

    Returns
    -------
    int
        The state's ``max_cycles``.
    """
    if not _is_auto_max_cycles(cycle_control_state["max_cycles"]):
        return cycle_control_state["max_cycles"]
    from astroviper.processing_functions.imaging.weight_statistics import (
        calculate_weight_statistics_single_field,
    )

    mask = _clean_mask(
        img_xds,
        image_data_group_in_name,
        cycle_control_params.get("primary_beam_limit", 0.0),
    )
    mask_pixels = (
        imgstats.get_image_masksum(img_xds, data_group_name=image_data_group_in_name)
        if mask is None
        else mask.sum(axis=(-2, -1))
    )
    # The weights are read only for a plane whose level is its sensitivity
    # (threshold not above 0, as in resolve_max_cycles) and that has a clean
    # mask. Planes are (time, chan, pol), the order of the state's
    # per-plane arrays; the sensitivity, (frequency, polarization), goes to
    # every time plane.
    sensitivity = None
    if any(
        not plane_threshold(cycle_control_state, index[2]) > 0
        and mask_pixels[index] > 0
        for index in np.ndindex(mask_pixels.shape)
    ):
        statistics = (
            calculate_weight_statistics_single_field(
                ps_xdt, img_xds, processing_set_data_group_name
            )
            if normalization_xds is None
            else normalization_xds
        )
        sensitivity = np.broadcast_to(
            statistics["SENSITIVITY"].values, mask_pixels.shape
        )
    return resolve_max_cycles(
        cycle_control_state,
        residual_imaging_dict,
        sensitivity=sensitivity,
        mask_pixels=mask_pixels,
    )
