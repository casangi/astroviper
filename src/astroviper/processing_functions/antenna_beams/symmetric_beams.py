"""Azimuthally symmetric antenna beams: Airy disks and beam polynomials.

:func:`symmetric_beam_response` gives the response at any directions and
:func:`symmetric_beam_image` the response on the pixels of an image. The imagers
take the power pattern (``ipower=2``) and the simulator the voltage pattern
(``ipower=1``) of the same beam model (:mod:`astroviper.processing_functions.antenna_beams.beam_models`).
"""

import numpy as np

from astroviper.processing_functions.antenna_beams.airy_disk import (
    CASA_AIRY_N_SAMPLE,
    airy_disk_response,
    airy_disk_response_from_table,
    casa_airy_disk_response,
)
from astroviper.processing_functions.antenna_beams.beam_models import (
    beam_model_kind,
    beam_polynomial_coefficient_index,
    normalize_beam_model,
)


def polynomial_beam_response(
    l: np.ndarray,  # noqa: E741
    m: np.ndarray,
    frequency: np.ndarray,
    coefficients: np.ndarray,
    max_rad_1GHz: float,
    ipower: int = 1,
    n_sample: int | None = CASA_AIRY_N_SAMPLE,
) -> np.ndarray:
    """CASA ``PBMath1DPoly`` style 1-D beam: ``(sum_i c_i r^(2 i))^(ipower / 2)``.

    ``r`` is the radius in radians scaled to 1 GHz (``|lm| * frequency / 1 GHz``),
    quantised like the CASA lookup when ``n_sample`` is given.  The coefficients
    describe the **power** beam, so ``ipower=1`` returns the voltage response.

    Parameters
    ----------
    l, m : np.ndarray (broadcastable), radians
    frequency : np.ndarray (broadcastable), Hz
    coefficients : np.ndarray, [..., n_coefficients]
        Leading axes broadcast with ``l``, ``m`` and ``frequency``.
    max_rad_1GHz : float, radians
    ipower : int
    n_sample : int or None

    Returns
    -------
    np.ndarray
    """
    frequency = np.asarray(frequency, dtype=np.float64)
    rho = np.sqrt(
        np.asarray(l, dtype=np.float64) ** 2 + np.asarray(m, dtype=np.float64) ** 2
    )
    if n_sample is not None:
        r_inc = (max_rad_1GHz / (frequency / 1e9)) / (n_sample - 1)
        rho = np.trunc(rho / r_inc) * r_inc
    r = rho * (frequency / 1e9)
    beam = np.zeros(np.broadcast(r, frequency).shape, dtype=np.float64)
    for i, c in enumerate(
        np.moveaxis(np.asarray(coefficients, dtype=np.float64), -1, 0)
    ):
        beam = beam + c * r ** (2 * i)
    beam = np.where(beam < 0, 0.0, beam)
    return beam ** (0.5 * ipower)


def packed_max_rad(max_rad_1GHz):
    return np.inf if max_rad_1GHz is None else float(max_rad_1GHz)


def _analytic_response(model: dict, l, m, frequency, ipower=1):  # noqa: E741
    func = model["func"]
    if func == "casa_airy":
        return casa_airy_disk_response(
            l,
            m,
            frequency,
            model["dish_diameter"],
            model["blockage_diameter"],
            model["max_rad_1GHz"],
            ipower,
        )
    if func == "airy":
        return airy_disk_response(
            l, m, frequency, model["dish_diameter"], model["blockage_diameter"], ipower
        )
    if func == "none":
        return np.ones(
            np.broadcast(np.asarray(l), np.asarray(m), np.asarray(frequency)).shape
        )
    raise ValueError(
        f"Unknown analytic beam function {func!r} (use 'casa_airy', 'airy' or 'none')."
    )


def nearest_frequency_index(frequency, model_frequency):
    # np.argmin(np.abs(frequency[..., None] - model_frequency), axis=-1); for a
    # model resolved to these frequencies the first row of each frequency,
    # without the (..., n_frequency, n_model_frequency) temporary.
    if frequency.shape[-1:] == model_frequency.shape and np.array_equal(
        frequency, np.broadcast_to(model_frequency, frequency.shape)
    ):
        _, first, inverse = np.unique(
            model_frequency, return_index=True, return_inverse=True
        )
        return np.broadcast_to(first[inverse], frequency.shape)
    return np.argmin(np.abs(frequency[..., None] - model_frequency), axis=-1)


def outside_beam_cut(packed_model: dict, l, m, frequency):  # noqa: E741
    # the radius as the C++ kernel computes it, not np.hypot
    rho = np.sqrt(
        np.asarray(l, dtype=np.float64) ** 2 + np.asarray(m, dtype=np.float64) ** 2
    )
    return rho >= packed_model["max_rad_1GHz"] / (frequency / 1e9)


def beam_polynomial_of_channels(bpc_xds, frequency):
    """The rows of a beam-polynomial model that CASA uses for these channels.

    Parameters
    ----------
    bpc_xds : xarray.Dataset
        Beam-polynomial model.
    frequency : numpy.ndarray, [n_frequency], Hz

    Returns
    -------
    xarray.Dataset
        One row per channel (:func:`~astroviper.processing_functions.antenna_beams.beam_models.beam_polynomial_coefficient_index`),
        with ``frequency`` as its coordinate.
    """
    return bpc_xds.isel(
        frequency=beam_polynomial_coefficient_index(bpc_xds, frequency)
    ).assign_coords(frequency=frequency)


def pack_symmetric_beam_model(beam_model, frequency=None):
    """The plain values of a symmetric beam model, for :func:`symmetric_beam_response` and the visibility kernels.

    Parameters
    ----------
    beam_model : dict or xarray.Dataset
        Analytic or beam-polynomial antenna beam model.
    frequency : array_like, [n_frequency], Hz, optional
        Reduce a beam polynomial to the rows of these channels
        (:func:`beam_polynomial_of_channels`). ``None`` (default): keep its rows.

    Returns
    -------
    dict
        ``kind``, ``dish_diameter`` and ``max_rad_1GHz`` (``inf`` for no cut),
        and ``func`` and ``blockage_diameter`` (``"analytic"``) or
        ``frequency``, ``coefficients[n_frequency, n_coefficients]`` and
        ``n_sample`` (``"polynomial"``).

    Raises
    ------
    ValueError
        For another kind of beam model or an ``n_sample`` below 2.
    """
    kind = beam_model_kind(beam_model)
    if kind == "analytic":
        model = normalize_beam_model(beam_model)
        return {
            "kind": "analytic",
            "func": model["func"],
            "dish_diameter": float(model["dish_diameter"]),
            "blockage_diameter": float(model["blockage_diameter"]),
            "max_rad_1GHz": packed_max_rad(model["max_rad_1GHz"]),
        }
    if kind != "beam_polynomial_coefficients":
        raise ValueError(f"A {kind} beam model is not azimuthally symmetric.")
    n_sample = beam_model.attrs.get("n_sample")
    if n_sample is not None and int(n_sample) < 2:
        raise ValueError(
            f"n_sample must be None (exact radius) or at least 2; got {n_sample!r}"
        )
    if frequency is not None:
        beam_model = beam_polynomial_of_channels(
            beam_model, np.atleast_1d(np.asarray(frequency, dtype=np.float64))
        )
    return {
        "kind": "polynomial",
        "frequency": np.asarray(beam_model.frequency.values, dtype=np.float64),
        "coefficients": np.ascontiguousarray(
            beam_model.BPC.values[:, 0, :], dtype=np.float64
        ),
        "dish_diameter": float(beam_model.attrs["dish_diameter"]),
        "max_rad_1GHz": float(beam_model.attrs["max_rad_1GHz"]),
        "n_sample": n_sample,
    }


def symmetric_beam_response(
    packed_model: dict,
    l: np.ndarray,  # noqa: E741
    m: np.ndarray,
    frequency: np.ndarray,
    ipower: int = 1,
) -> np.ndarray:
    """Response of an analytic or beam-polynomial model, zero beyond its cut.

    A beam polynomial takes the row of the nearest of its frequencies.

    Parameters
    ----------
    packed_model : dict
        From :func:`pack_symmetric_beam_model`.
    l, m : np.ndarray (broadcastable), radians
    frequency : np.ndarray (broadcastable), Hz
    ipower : int

    Returns
    -------
    np.ndarray
        Broadcast shape of ``l``, ``m`` and ``frequency``; zero where
        ``sqrt(l**2 + m**2) >= max_rad_1GHz / (frequency / 1 GHz)``.

    Raises
    ------
    ValueError
        For another kind of model or an unknown analytic function.
    """
    frequency = np.asarray(frequency, dtype=np.float64)
    kind = packed_model["kind"]
    if kind == "analytic":
        response = _analytic_response(packed_model, l, m, frequency, ipower)
    elif kind == "polynomial":
        i_chan = nearest_frequency_index(frequency, packed_model["frequency"])
        response = polynomial_beam_response(
            l,
            m,
            frequency,
            packed_model["coefficients"][i_chan],
            packed_model["max_rad_1GHz"],
            ipower,
            packed_model["n_sample"],
        )
    else:
        raise ValueError(
            f"Packed beam model kind {kind!r} is not azimuthally symmetric."
        )
    return np.where(outside_beam_cut(packed_model, l, m, frequency), 0.0, response)


def symmetric_beam_image(
    beam_model, l, m, frequency, ipower=1, dtype=np.float64
):  # noqa: E741
    """Response of an analytic or beam-polynomial model on the pixels of an image.

    The channels are evaluated one at a time. A textbook Airy disk is interpolated
    from a table along one radius
    (:func:`~astroviper.processing_functions.antenna_beams.airy_disk.airy_disk_response_from_table`),
    the other beams are evaluated at every pixel.

    Parameters
    ----------
    beam_model : dict or xarray.Dataset
        Analytic or beam-polynomial antenna beam model.
    l, m : array_like, [n_l] and [n_m], radians
        Image axes.
    frequency : array_like, [n_frequency], Hz
    ipower : int, optional
        1 (default) for the voltage pattern, 2 for the power pattern.
    dtype : numpy.dtype, optional
        Float type of the image. Default float64.

    Returns
    -------
    numpy.ndarray, [n_frequency, n_l, n_m]
        Zero beyond ``max_rad_1GHz / (frequency / 1 GHz)`` of the model.
    """
    frequency = np.atleast_1d(frequency)
    image = np.empty((frequency.size, np.size(l), np.size(m)), dtype=dtype)
    planes = iter_symmetric_beam_planes(beam_model, l, m, frequency, ipower, dtype)
    for target in image:
        target[...] = next(planes)
    return image


def iter_symmetric_beam_planes(
    beam_model, l, m, frequency, ipower=1, dtype=np.float64
):  # noqa: E741
    """Yield the planes of :func:`symmetric_beam_image` in input frequency order.

    Pack the model and prepare its angular grid once for the frequency block.
    Each yielded array has shape ``(n_l, n_m)`` and the requested dtype.
    """
    frequency = np.atleast_1d(np.asarray(frequency, dtype=np.float64))
    packed_model = pack_symmetric_beam_model(beam_model, frequency)
    l_grid = np.asarray(l, dtype=np.float64)[:, None]
    m_grid = np.asarray(m, dtype=np.float64)[None, :]
    if packed_model["kind"] == "analytic" and packed_model["func"] == "airy":
        radius = np.sqrt(l_grid**2 + m_grid**2)

        def airy_plane(channel_frequency):
            plane = airy_disk_response_from_table(
                radius,
                channel_frequency,
                packed_model["dish_diameter"],
                packed_model["blockage_diameter"],
                ipower,
            )
            plane[
                radius >= packed_model["max_rad_1GHz"] / (channel_frequency / 1e9)
            ] = 0
            return plane.astype(dtype, copy=False)

        for channel_frequency in frequency:
            yield airy_plane(channel_frequency)
    else:
        for channel_frequency in frequency:
            yield symmetric_beam_response(
                packed_model, l_grid, m_grid, channel_frequency, ipower
            ).astype(dtype, copy=False)
