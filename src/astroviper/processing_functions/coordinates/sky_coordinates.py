"""Conversion of sky directions to the direction cosines ``(l, m)`` of an image."""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np


def image_direction_reference(image_params, ps_xdt=None, data_group_name=None):
    """Frame of the requested image phase direction, without transforming its values.

    For bare radians the driver reads the frame of the input data group's field
    directions. Standalone calls without frame metadata retain XRADIO's FK5 default.
    """
    direction = image_params["phase_direction"]
    tagged = getattr(direction, "attrs", {}).get("frame")
    explicit = image_params.get("direction_reference")
    for frame in (explicit, tagged):
        if frame is not None and (not isinstance(frame, str) or not frame.strip()):
            raise ValueError(
                f"Expected a direction_reference frame name, got {frame!r}."
            )
    if (
        explicit is not None
        and tagged is not None
        and explicit.lower() != tagged.lower()
    ):
        raise ValueError(
            f"direction_reference {explicit!r} conflicts with phase_direction frame {tagged!r}."
        )
    if tagged is not None or explicit is not None:
        return (tagged if tagged is not None else explicit).lower()

    frames = set()
    if ps_xdt is not None:
        for ms in ps_xdt.values():
            group = ms.attrs.get("data_groups", {}).get(data_group_name, {})
            if group.get("field_and_source") in ms.children:
                fields = ms.xr_ms.get_field_and_source_xds(data_group_name)
                phase = fields.get("FIELD_PHASE_CENTER_DIRECTION")
                if phase is not None and "frame" in phase.attrs:
                    frames.add(phase.attrs["frame"].lower())
    if len(frames) > 1:
        raise ValueError(
            f"Ambiguous phase_direction frame {sorted(frames)}; supply its direction_reference."
        )
    return next(iter(frames), "fk5")


def skycoord_to_lm_from_wcs(
    lon_rad: float,
    lat_rad: float,
    phase_center: Sequence[float],
    projection: str,
) -> tuple[float, float]:
    """Convert sky longitude/latitude into native direction-cosine coordinates.

    Parameters
    ----------
    lon_rad : float
        Sky longitude in radians.
    lat_rad : float
        Sky latitude in radians.
    phase_center : sequence[float]
        Reference ``[lon0, lat0]`` in radians.
    projection : str
        WCS projection code. Currently only ``"SIN"`` is modeled explicitly;
        other values warn and reuse the SIN small-field relation.

    Returns
    -------
    tuple[float, float]
        Native ``(l, m)`` coordinates in radians.

    Notes
    -----
    The returned coordinates are the standard direction cosines used by radio
    imaging, relative to the supplied phase center. The current implementation
    explicitly models the SIN projection and reuses that relation as a fallback
    for unsupported projection labels while emitting a warning. This keeps the
    function useful for small-field workflows without silently pretending that an
    arbitrary projection has exact support.
    """
    if projection != "SIN":
        warnings.warn(
            f"Projection {projection!r} not directly supported for sky -> "
            f"l,m conversion; falling back to SIN projection.",
            stacklevel=2,
        )
    lon0, lat0 = float(phase_center[0]), float(phase_center[1])
    dlon = float(lon_rad) - lon0
    lat = float(lat_rad)
    l_val = np.cos(lat) * np.sin(dlon)
    m_val = np.sin(lat) * np.cos(lat0) - np.cos(lat) * np.sin(lat0) * np.cos(dlon)
    return float(l_val), float(m_val)
