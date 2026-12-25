"""Observatories: their reference positions and the azimuth axes of their antennas.

The reference positions are the ITRF values of CASA's ``Observatories`` table, so
that uvw agree with CASA. The vertical there is the direction of the azimuth axes
of all antennas of the VLA and of the ATCA.
"""

from __future__ import annotations

import numpy as np

# ITRF geocentric (x, y, z) in metres of the array reference position, as given
# by CASA's ``me.observatory(name)`` measure converted to ITRF.  ``None`` means
# "use the centroid of the antenna positions".
OBSERVATORY_ITRF_POSITIONS: dict[str, tuple[float, float, float] | None] = {
    "ACA": (2225066.2462818427, -5440107.534105327, -2481532.700718496),
    "ALMA": (2225142.180268967, -5440307.370348562, -2481029.851873547),
    "ALMASD": (2225142.180268967, -5440307.370348562, -2481029.851873547),
    "ATCA": (-4750915.837000001, 2792906.182, -3200483.747),
    "CARMA": (-2397389.6519749276, -4482068.562521395, 3843528.4147928944),
    "EVLA": (-1601156.673287362, -5041988.986065895, 3554879.2368205097),
    "NGVLA": (-1601156.673287362, -5041988.986065895, 3554879.2368205097),
    "IRAM_PDB": (4523998.400000571, 468045.24000039644, 4460309.760000601),
    "MEERKAT": (5109360.133, 2006852.586, -3238948.127),
    "SMA": (-5462448.949394941, -2491969.9165984807, 2164446.105479709),
    "VLA": (-1601185.3650000016, -5041977.546999999, 3554875.8700000006),
    "VLBA": None,
    # WGS84 lon/lat/height (0.11526445268379215 rad, 0.923574425836796 rad, 5 m)
    "WSRT": (3828488.8640655093, 443253.4204053785, 5064977.777133618),
}

# Arrays on foundations that are parallel to the horizon at the reference
# position, so that the azimuth axes of all antennas are parallel (VLA: EVLA
# Memo 113, p. 4; ATCA: ATNF technical memo AT/39.3/015, p. 8).
_TELESCOPES_WITH_PARALLEL_MOUNTS = ("ATCA", "EVLA", "VLA")


def observatory_position(
    telescope_name: str, antenna_position: np.ndarray | None = None
):
    """ITRF ``(x, y, z)`` metres of an observatory's reference position.

    Parameters
    ----------
    telescope_name : str
        Observatory name (case-insensitive), e.g. ``"VLA"``, ``"ALMA"``, ``"NGVLA"``.
    antenna_position : np.ndarray, [n_antenna, 3], optional
        Used as a fallback (centroid) when the observatory is unknown.

    Returns
    -------
    np.ndarray, [3]
    """
    key = telescope_name.upper()
    pos = OBSERVATORY_ITRF_POSITIONS.get(key)
    if pos is not None:
        return np.array(pos, dtype=np.float64)
    if antenna_position is None:
        raise ValueError(
            f"Unknown observatory '{telescope_name}' and no antenna positions given "
            "to compute a centroid."
        )
    return np.mean(np.asarray(antenna_position, dtype=np.float64), axis=0)


def default_parallactic_angle_site(telescope_name: str) -> str:
    """The ``parallactic_angle_site`` of a telescope, as it is built.

    Parameters
    ----------
    telescope_name : str
        Observatory name (case-insensitive).

    Returns
    -------
    {"antenna", "array"}
        ``"array"`` for the VLA and the ATCA, whose mounts are all parallel to
        the vertical at the reference position (:func:`observatory_position`);
        ``"antenna"``, the vertical at each antenna, for all others.
    """
    if telescope_name.upper() in _TELESCOPES_WITH_PARALLEL_MOUNTS:
        return "array"
    return "antenna"
