"""Checks of an image of several pointings."""

import numpy as np

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    direction_offset,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.config_check.common import require_mapping
from astroviper.processing_functions.imaging.config_check.gridding import check_gridder


def check_mosaic_params(config):
    """Check what a mosaic needs, and what it does not have yet.

    Parameters
    ----------
    config : mapping
        The parameters of a cube application, node task or processing function for a
        mosaic. Only supplied keys are checked.

    Raises
    ------
    ValueError
        Without ``beam_models``, and for a gridder that does not apply a beam.
    NotImplementedError
        For another weighting than natural.
    """
    if "beam_models" in config and config["beam_models"] is None:
        raise ValueError(
            "beam_models must be given for a mosaic, got None: the beams of the "
            "antennas put its pointings together."
        )
    if "gridder" in config and not check_gridder(config["gridder"]).applies_beam:
        from astroviper.processing_functions.imaging.gridders.gridder_registry import (
            GRIDDERS,
        )

        names = tuple(name for name, item in GRIDDERS.items() if item.applies_beam)
        raise ValueError(
            "A mosaic needs a gridder that applies the beam of each pointing, one of "
            f"{names}, got gridder={config['gridder']!r}."
        )
    weights = require_mapping(
        "imaging_weights_params", config.get("imaging_weights_params", {})
    )
    weighting = weights.get("weighting", "natural")
    if weighting in ("uniform", "briggs", "briggs_abs"):
        raise NotImplementedError(
            f"imaging_weights_params['weighting'] = {weighting!r} is not implemented for "
            "a mosaic: use 'natural'."
        )


def check_pointings(ps_xdt, geometry, img_xds, reference, beam_models, beam_params):
    """Find the integrations of a mosaic whose beams reach the image.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``antenna_xds``.
    geometry : dict of xarray.Dataset
        Their ``observation_geometry_xds``, in the frame of the image.
    img_xds : xarray.Dataset
    reference : tuple
        Direction (rad) of the centre of the image, which is the tangent point, and its
        frame.
    beam_models : list of dict or xarray.Dataset
    beam_params : dict or None

    Returns
    -------
    dict of numpy.ndarray, [n_time] bool
        For each Measurement Set, the integrations in which an antenna points closer to the
        image than the beam of the gridder reaches at the lowest frequency of the image.

    Raises
    ------
    ValueError
        If there is no such integration at the highest frequency of the image.
    """
    from astroviper.processing_functions.imaging.imaging_setup.mosaic_beam import (
        round_beam_radius,
    )

    direction, frame = reference
    half_width = np.array(
        [
            0.5 * axis.size * abs(axis[1] - axis[0])
            for axis in (img_xds.l.values, img_xds.m.values)
        ]
    )
    distance = {}
    for ms_name, xds in geometry.items():
        antennas = np.unique(baseline_antennas(ps_xdt[ms_name]))
        offset = direction_offset(direction, xds.POINTING_RA_DEC.values[:, antennas])
        beyond = np.maximum(np.abs(offset[..., :2]) - half_width, 0.0)
        # The other half of the sky has the same (l, m), with n below 0.
        distance[ms_name] = np.min(
            np.hypot(beyond[..., 0], beyond[..., 1]),
            axis=1,
            initial=np.inf,
            where=offset[..., 2] > -1.0,
        )
    lowest, highest = np.min(img_xds.frequency.values), np.max(img_xds.frequency.values)
    radius = round_beam_radius(ps_xdt, beam_models, beam_params, highest)
    nearest = min(np.min(of_times, initial=np.inf) for of_times in distance.values())
    if nearest >= radius:
        to_arcmin = np.degrees(60.0)
        raise ValueError(
            f"No beam reaches the image at {highest / 1e9:.4g} GHz: it ends "
            f"{radius * to_arcmin:.3g} arcmin from its pointing, and the nearest pointing "
            f"is {nearest * to_arcmin:.3g} arcmin from the edge of the image. "
            f"image_params['phase_direction'] is {direction.tolist()} rad ({frame})."
        )
    if lowest < highest:
        radius = round_beam_radius(ps_xdt, beam_models, beam_params, lowest)
    return {ms_name: of_times < radius for ms_name, of_times in distance.items()}
