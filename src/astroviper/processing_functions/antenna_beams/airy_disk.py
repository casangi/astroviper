"""Airy-disk antenna responses.

* :func:`airy_disk_response`: the obscured Airy pattern
  (https://en.wikipedia.org/wiki/Airy_disk, *Obscured Airy pattern* section), and
  :func:`airy_disk_response_from_table` for the pixels of an image;
* :func:`casa_airy_disk_response`: the pattern of CASA's ``PBMath1DAiry``, with its
  10000-point table and truncated constants, and
  :func:`casa_airy_beam_image_response` with the rounding of the ``.pb`` image of
  ``tclean`` too.

The primary beam is the power pattern of the antenna, the square of the voltage
pattern: ``ipower=2`` gives the power pattern and ``ipower=1`` the voltage pattern.
"""

from __future__ import annotations

import numpy as np
from scipy.constants import speed_of_light as SPEED_OF_LIGHT
from scipy.special import j1

# CASA PBMath truncates some constants when building its 1 GHz lookup table; this
# factor reproduces CASA's Airy disk to ~7 significant figures.
CASA_AIRY_TWIDDLE = (180 * 7.016 * SPEED_OF_LIGHT) / ((np.pi**2) * 1e9 * 1.566 * 24.5)
CASA_AIRY_N_SAMPLE = 10000


def airy_disk_response(
    l: np.ndarray,  # noqa: E741
    m: np.ndarray,
    frequency: np.ndarray,
    dish_diameter: float,
    blockage_diameter: float = 0.0,
    ipower: int = 1,
) -> np.ndarray:
    """Airy-disk (voltage if ``ipower=1``, power if ``2``) response at directions ``(l, m)``.

    Obscured Airy pattern ``(2 J1(r)/r - 2 e J1(e r)/r) / (1 - e^2)`` with
    ``e = blockage / dish`` and ``r = |lm| k D / 2``.

    Parameters
    ----------
    l, m : np.ndarray (broadcastable), radians
    frequency : np.ndarray (broadcastable), Hz
    dish_diameter, blockage_diameter : float, metres
    ipower : int

    Returns
    -------
    np.ndarray
        Broadcast shape of ``l``, ``m`` and ``frequency``.
    """
    k = 2 * np.pi * np.asarray(frequency, dtype=np.float64) / SPEED_OF_LIGHT
    r = (
        np.sqrt(
            np.asarray(l, dtype=np.float64) ** 2 + np.asarray(m, dtype=np.float64) ** 2
        )
        * k
        * (dish_diameter / 2)
    )
    r = np.asarray(r)
    safe = np.where(r == 0, 1.0, r)
    if blockage_diameter == 0.0:
        val = 2.0 * j1(safe) / safe
    else:
        e = blockage_diameter / dish_diameter
        val = (2.0 * j1(safe) / safe - 2.0 * e * j1(safe * e) / safe) / (1.0 - e**2)
    val = np.where(r == 0, 1.0, val)
    return val**ipower


def casa_airy_pattern(r, dish_diameter, blockage_diameter):
    """CASA ``PBMath1DAiry`` voltage pattern at the argument ``r``.

    Parameters
    ----------
    r : np.ndarray
        The pattern's argument, as the caller forms it.
    dish_diameter, blockage_diameter : float, metres

    Returns
    -------
    np.ndarray
        1 at ``r = 0``. A blockage enters with CASA's inverted argument
        ``r * dish_diameter / blockage_diameter``.
    """
    r = np.asarray(r)
    safe = np.where(r == 0, 1.0, r)
    if blockage_diameter == 0.0:
        val = 2.0 * j1(safe) / safe
    else:
        area_ratio = (dish_diameter / blockage_diameter) ** 2
        length_ratio = dish_diameter / blockage_diameter
        val = (
            area_ratio * 2.0 * j1(safe) / safe
            - 2.0 * j1(safe * length_ratio) / (safe * length_ratio)
        ) / (area_ratio - 1.0)
    return np.where(r == 0, 1.0, val)


def casa_airy_disk_response(
    l: np.ndarray,  # noqa: E741
    m: np.ndarray,
    frequency: np.ndarray,
    dish_diameter: float,
    blockage_diameter: float,
    max_rad_1GHz: float,
    ipower: int = 1,
    n_sample: int | None = CASA_AIRY_N_SAMPLE,
) -> np.ndarray:
    """CASA ``PBMath1DAiry`` compatible Airy-disk response.

    CASA tabulates the pattern on ``n_sample`` radii out to ``max_rad_1GHz``
    (scaled to the observing frequency) and truncates to the nearest lower sample;
    :data:`CASA_AIRY_TWIDDLE` reproduces its truncated constants.  Directions
    beyond ``max_rad_1GHz / (frequency / 1 GHz)`` are **not** zeroed here (see
    :func:`~astroviper.processing_functions.antenna_beams.jones_beams.sample_jones`).

    Parameters
    ----------
    l, m : np.ndarray (broadcastable), radians
    frequency : np.ndarray (broadcastable), Hz
    dish_diameter, blockage_diameter : float, metres
    max_rad_1GHz : float, radians
    ipower : int
    n_sample : int or None
        ``None`` disables the lookup quantisation (exact ``arcsin`` argument).

    Returns
    -------
    np.ndarray
    """
    frequency = np.asarray(frequency, dtype=np.float64)
    k = 2 * np.pi * frequency / SPEED_OF_LIGHT
    aperture = dish_diameter / 2
    rho = np.sqrt(
        np.asarray(l, dtype=np.float64) ** 2 + np.asarray(m, dtype=np.float64) ** 2
    )
    if n_sample is not None:
        r_max = max_rad_1GHz / (frequency / 1e9)
        r_inc = r_max / (n_sample - 1)
        r = (np.trunc(rho / r_inc) * r_inc) * aperture * k * CASA_AIRY_TWIDDLE
    else:
        r = np.arcsin(rho * k * aperture)
    val = casa_airy_pattern(r, dish_diameter, blockage_diameter)
    return val**ipower


def casa_airy_beam_image_response(
    l: np.ndarray,  # noqa: E741
    m: np.ndarray,
    frequency: np.ndarray,
    dish_diameter: float,
    blockage_diameter: float,
    max_rad_1GHz: float,
    ipower: int = 1,
    n_sample: int | None = CASA_AIRY_N_SAMPLE,
) -> np.ndarray:
    """The Airy disk of CASA's primary-beam image, with its single-precision rounding.

    :func:`casa_airy_disk_response` with the roundings of the image that ``tclean``
    writes (``PBMath1D`` applies a single-precision table to a single-precision
    image), and zero beyond the table. CASA tabulates the pattern on ``n_sample`` radii out to ``max_rad_1GHz``
    (scaled to the observing frequency) and truncates to the nearest lower sample;
    :data:`CASA_AIRY_TWIDDLE` reproduces its truncated constants.  Directions
    beyond ``max_rad_1GHz / (frequency / 1 GHz)`` are zeroed, matching the
    support of CASA's lookup table.

    The blockage enters as in :func:`casa_airy_pattern`; the notebook
    ``docs/processing_functions_tutorials/imaging/cube_single_field_primary_beam.ipynb``
    compares it with the obscured Airy disk.

    Parameters
    ----------
    l, m : np.ndarray (broadcastable), radians
    frequency : np.ndarray (broadcastable), Hz
    dish_diameter, blockage_diameter : float, metres
    max_rad_1GHz : float, radians
    ipower : int
    n_sample : int or None
        ``None`` disables lookup quantisation while retaining CASA's radial scale.

    Returns
    -------
    np.ndarray
    """
    frequency = np.asarray(frequency, dtype=np.float64)
    k = 2 * np.pi * frequency / SPEED_OF_LIGHT
    aperture = dish_diameter / 2
    rho = np.sqrt(
        np.asarray(l, dtype=np.float64) ** 2 + np.asarray(m, dtype=np.float64) ** 2
    )
    if n_sample is not None:
        # PBMath1D applies its Float image using squared pixel offsets in
        # degrees, a Float radius in arcmin GHz, and truncation to a table bin.
        # Preserving those roundings avoids one-bin errors near boundaries.
        degree_l = np.rad2deg(np.asarray(l, dtype=np.float64))
        degree_m = np.rad2deg(np.asarray(m, dtype=np.float64))
        radius_squared = (degree_l**2).astype(np.float32) + (degree_m**2).astype(
            np.float32
        )
        radius = (np.sqrt(radius_squared) * (60.0 * frequency / 1e9)).astype(np.float32)
        max_arcmin = np.rad2deg(max_rad_1GHz) * 60.0
        index = np.trunc(radius.astype(np.float64) * ((n_sample - 1) / max_arcmin))
        # Evaluate Bessel functions only on the lookup table, not every pixel.
        r = (
            np.arange(n_sample, dtype=np.float64)
            / (n_sample - 1)
            * max_rad_1GHz
            * aperture
            * (2 * np.pi * 1e9 / SPEED_OF_LIGHT)
            * CASA_AIRY_TWIDDLE
        )
    else:
        r = rho * k * aperture * CASA_AIRY_TWIDDLE
    val = casa_airy_pattern(r, dish_diameter, blockage_diameter)
    if n_sample is not None:
        # The CASA voltage table and output image are single precision.
        val = val.astype(np.float32)[np.clip(index, 0, n_sample - 1).astype(np.int64)]
    return np.where(rho <= max_rad_1GHz / (frequency / 1e9), val**ipower, 0.0)


#: Step of the table of :func:`airy_disk_response_from_table` in the argument
#: ``r = rho k D / 2``: a linear interpolation errs by at most
#: ``AIRY_TABLE_STEP**2 / 8`` times the curvature.
AIRY_TABLE_STEP = 1e-4


def airy_disk_response_from_table(
    radius, frequency, dish_diameter, blockage_diameter=0.0, ipower=1
):
    """:func:`airy_disk_response` at many radii, interpolated from a table.

    The table has the spacing :data:`AIRY_TABLE_STEP` along one radius, so the
    result is within 1e-9 of the exact response.

    Parameters
    ----------
    radius : numpy.ndarray
        Radii ``sqrt(l**2 + m**2)`` in radians.
    frequency : float, Hz
    dish_diameter, blockage_diameter : float, metres
    ipower : int

    Returns
    -------
    numpy.ndarray
        float64, the shape of ``radius``.
    """
    return airy_disk_interpolation(
        float(radius.max()), frequency, dish_diameter, blockage_diameter, ipower
    )(radius)


def airy_disk_interpolation(
    radius_max, frequency, dish_diameter, blockage_diameter=0.0, ipower=1
):
    """The function that :func:`airy_disk_response_from_table` applies to its radii.

    With it an image can be made in parts of its rows from one table.

    Parameters
    ----------
    radius_max : float
        The largest radius, radians.
    frequency, dish_diameter, blockage_diameter, ipower
        As for :func:`airy_disk_response_from_table`.

    Returns
    -------
    callable
        Gives the response, float64, for an array of radii up to ``radius_max``.
    """
    if radius_max == 0.0:
        return np.ones_like
    r_per_radian = np.pi * frequency * dish_diameter / SPEED_OF_LIGHT
    n_table = int(np.ceil(radius_max * r_per_radian / AIRY_TABLE_STEP)) + 2
    table = airy_disk_response(
        np.linspace(0.0, radius_max, n_table),
        0.0,
        frequency,
        dish_diameter,
        blockage_diameter,
        ipower,
    )
    steps = np.diff(table)

    def response(radius):
        # Evenly spaced table: the index is arithmetic, not a search.
        position = radius * ((n_table - 1) / radius_max)
        index = np.minimum(position.astype(np.intp), n_table - 2)
        position -= index
        values = np.take(steps, index)
        values *= position
        values += np.take(table, index)
        return values

    return response
