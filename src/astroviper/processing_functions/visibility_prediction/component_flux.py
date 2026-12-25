"""Checks of the flux and the direction of sources.

A flux density has the four correlations of receptors at position angle 0 on its
last axis. A direction is a right ascension and a declination.
"""

from __future__ import annotations

import numpy as np


def as_correlation_flux(flux, name="flux"):
    """Correlation fluxes as ``float64``, or ``complex128`` when the cross hands are complex.

    The Stokes parameters of a brightness are real, so the parallel hands
    (first and last correlation) must be real and the cross hands complex
    conjugates of each other: ``XY = U + iV`` and ``YX = U - iV`` for linear
    feeds, ``RL = Q + iU`` and ``LR = Q - iU`` for circular feeds.  Real cross
    hands must therefore be equal.

    Parameters
    ----------
    flux : array_like
        Fluxes with the four correlations on the last axis, or a real scalar.
    name : str
        Name used in error messages.

    Returns
    -------
    numpy.ndarray
        ``float64`` when every value is real, otherwise ``complex128``: ``flux``
        itself, not a copy, if it has this type.
    """
    flux = np.asarray(flux)
    is_complex = np.iscomplexobj(flux)
    flux = flux.astype(np.complex128 if is_complex else np.float64, copy=False)
    if flux.ndim == 0 or flux.shape[-1] != 4:
        if is_complex:
            raise ValueError(
                f"{name}: complex fluxes need the four correlations on the last axis; "
                f"got shape {flux.shape}."
            )
        return flux
    if flux.size and np.all(np.isfinite(flux)):
        rows = flux.reshape(-1, 4)
        tolerance = 1e-12 * max(np.abs(hand).max() for hand in rows.T)
        for hand in (0, 3) if is_complex else ():
            imaginary = np.abs(rows[:, hand].imag)
            if imaginary.max() > tolerance:
                raise ValueError(
                    f"{name}: the parallel-hand fluxes (first and last correlation) "
                    f"must be real; got {rows[imaginary.argmax()]}."
                )
        difference = np.abs(rows[:, 1] - np.conj(rows[:, 2]))
        if difference.max() > tolerance:
            raise ValueError(
                f"{name}: the cross-hand fluxes must be complex conjugates of each other "
                "(XY = U + iV, YX = U - iV; RL = Q + iU, LR = Q - iU); "
                f"got {rows[difference.argmax()]}."
            )
    if is_complex and not np.any(flux.imag):
        return np.ascontiguousarray(flux.real)
    return flux


def normalize_flux(flux, kind, n_time, n_frequency):
    """Flux of one source with all its axes.

    Parameters
    ----------
    flux : array_like, Jy
        A scalar (Stokes I, for both parallel hands), or the four correlations:
        ``[4]``, ``[n_frequency | 1, 4]`` or ``[n_time | 1, n_frequency | 1, 4]``.
    kind : str
        Name of the source in error messages.
    n_time, n_frequency : int or None
        Lengths that the axes must fit to. ``None``: any.

    Returns
    -------
    numpy.ndarray, [n_time | 1, n_frequency | 1, 4], Jy
        With the dtype of :func:`as_correlation_flux`.

    Raises
    ------
    ValueError
        For a shape that does not fit, a value that is not finite, or correlations
        that :func:`as_correlation_flux` refuses.
    """
    flux = as_correlation_flux(flux, f"{kind} flux")
    if flux.ndim == 0:
        flux = np.array([flux, 0.0, 0.0, flux])
    if flux.ndim == 1:
        flux = flux[None, None, :]
    elif flux.ndim == 2:
        flux = flux[None, :, :]
    if flux.ndim != 3 or flux.shape[2] != 4:
        raise ValueError(
            f"{kind} flux must be a scalar, [4], [n_frequency|1, 4] or [n_time|1, n_frequency|1, 4]; "
            f"got shape {np.shape(flux)}."
        )
    if n_time is not None and flux.shape[0] not in (1, n_time):
        raise ValueError(
            f"{kind} flux time axis must be 1 or n_time={n_time}; got {flux.shape[0]}."
        )
    if n_frequency is not None and flux.shape[1] not in (1, n_frequency):
        raise ValueError(
            f"{kind} flux frequency axis must be 1 or n_frequency={n_frequency}; got {flux.shape[1]}."
        )
    if not np.all(np.isfinite(flux)):
        raise ValueError(f"{kind} flux must be finite.")
    return flux


def check_direction(ra_dec, name):
    """Refuse directions that do not exist.

    Parameters
    ----------
    ra_dec : numpy.ndarray, [..., 2], radians
    name : str
        Name used in error messages.

    Raises
    ------
    ValueError
        For a value that is not finite, or a declination beyond ``pi / 2``.
    """
    if not np.all(np.isfinite(ra_dec)):
        raise ValueError(f"{name} must be finite; got {ra_dec}.")
    declination = ra_dec[..., 1]
    beyond = np.abs(declination) > np.pi / 2
    if beyond.any():
        raise ValueError(
            f"{name}: the declination must be within -pi/2 .. pi/2 radians; "
            f"got {declination[beyond][0]}."
        )


def normalize_ra_dec(ra_dec, kind, n_time, direction_frame):
    """Direction of one source with all its axes.

    Parameters
    ----------
    ra_dec : array_like or astropy.coordinates.SkyCoord
        ``[2]`` or ``[n_time | 1, 2]`` in radians in ``direction_frame``. A
        ``SkyCoord`` is converted to it.
    kind : str
        Name of the source in error messages.
    n_time : int or None
        Length that the axis of the time must fit to. ``None``: any.
    direction_frame : str
        Astropy frame of the result.

    Returns
    -------
    numpy.ndarray, [n_time | 1, 2], radians

    Raises
    ------
    ValueError
        For a shape that does not fit, or a direction that :func:`check_direction`
        refuses.
    """
    if hasattr(ra_dec, "transform_to"):  # astropy SkyCoord
        import astropy.units as units

        coord = ra_dec.transform_to(direction_frame)
        ra_dec = np.stack(
            [
                np.atleast_1d(coord.ra.to_value(units.rad)),
                np.atleast_1d(coord.dec.to_value(units.rad)),
            ],
            axis=-1,
        )
    ra_dec = np.asarray(ra_dec, dtype=np.float64)
    if ra_dec.ndim == 1:
        ra_dec = ra_dec[None, :]
    if ra_dec.ndim != 2 or ra_dec.shape[1] != 2:
        raise ValueError(
            f"{kind} ra_dec must be [2] or [n_time|1, 2] radians; got shape {ra_dec.shape}."
        )
    if n_time is not None and ra_dec.shape[0] not in (1, n_time):
        raise ValueError(
            f"{kind} ra_dec time axis must be 1 or n_time={n_time}; got {ra_dec.shape[0]}."
        )
    check_direction(ra_dec, f"{kind} ra_dec")
    return ra_dec
