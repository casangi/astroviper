"""Zernike basis of the aperture models and its Fourier transform.

The functions are those of the basis ``"zernike_osa"`` of XRADIO's antenna
response models. The conventions of XRADIO
(https://xradio.readthedocs.io/en/latest/conventions.html) define their index,
their normalization and the sign of the transform. The transform over the disc
has a closed form, so a beam is exact in every direction, without a grid.
"""

from __future__ import annotations

import numpy as np
from scipy.special import jv

_POWERS_OF_I = np.array([1.0, 1.0j, -1.0, -1.0j])


def zernike_orders(index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Radial order and azimuthal frequency of the functions of the basis.

    Parameters
    ----------
    index : np.ndarray of int
        OSA/ANSI index ``j = (n (n + 2) + m) / 2``, not negative.

    Returns
    -------
    radial_order, azimuthal_frequency : np.ndarray of int64, as ``index``
        ``n`` and ``m``. ``m >= 0`` belongs to ``cos(m theta)`` and ``m < 0``
        to ``sin(|m| theta)``.
    """
    index = np.asarray(index, dtype=np.int64)
    if index.size and index.min() < 0:
        raise ValueError(f"A Zernike index must not be negative, got {index.min()}.")
    radial_order = np.floor((np.sqrt(8.0 * index + 1.0) - 1.0) / 2.0).astype(np.int64)
    return radial_order, 2 * index - radial_order * (radial_order + 2)


def zernike_transform_factor(index: np.ndarray) -> np.ndarray:
    """Constant factor ``2 pi i^n N`` of the transform of each function of the basis.

    ``N`` normalizes the function: ``sqrt(n + 1)`` for ``m = 0`` and
    ``sqrt(2 (n + 1))`` for all other ``m``.

    Parameters
    ----------
    index : np.ndarray of int
        OSA/ANSI index of each function.

    Returns
    -------
    np.ndarray of complex128, as ``index``
    """
    n, m = zernike_orders(index)
    return (
        2.0
        * np.pi
        * _POWERS_OF_I[n % 4]
        * np.sqrt(np.where(m == 0, n + 1.0, 2.0 * (n + 1.0)))
    )


def zernike_transform(
    index: np.ndarray, k_x: np.ndarray, k_y: np.ndarray
) -> np.ndarray:
    """Fourier transform of each function of the basis over the unit disc.

    ``integral of Z_j(x, y) exp(i (k_x x + k_y y)) dx dy``, the product of
    :func:`zernike_transform_factor` and :func:`zernike_transform_pattern`.

    Parameters
    ----------
    index : np.ndarray, [n_coefficient] int
        OSA/ANSI index of each function.
    k_x, k_y : np.ndarray (broadcastable), rad
        ``2 pi / wavelength`` times the direction cosine and the radius of the
        disc along each axis.

    Returns
    -------
    np.ndarray, [..., n_coefficient] complex128
        At ``k = 0``: ``pi`` for index 0 and 0 for all others.
    """
    return zernike_transform_factor(index) * zernike_transform_pattern(
        *zernike_orders(index), k_x, k_y
    )


def zernike_transform_pattern(
    radial_order: np.ndarray,
    azimuthal_frequency: np.ndarray,
    k_x: np.ndarray,
    k_y: np.ndarray,
) -> np.ndarray:
    """The part of the transform of each function that depends on the direction.

    ``J_{n + 1}(k) / k`` times ``cos(m phi)`` for ``m >= 0`` or ``sin(|m| phi)``
    for ``m < 0``, with ``k`` and ``phi`` the length and the angle of
    ``(k_x, k_y)``.

    Parameters
    ----------
    radial_order, azimuthal_frequency : np.ndarray, [n_coefficient] int
        ``n`` and ``m`` of each function, from :func:`zernike_orders`.
    k_x, k_y : np.ndarray (broadcastable), rad
        As for :func:`zernike_transform`.

    Returns
    -------
    np.ndarray, [..., n_coefficient] float64
    """
    m = np.asarray(azimuthal_frequency)
    k_x, k_y = np.broadcast_arrays(
        np.asarray(k_x, dtype=np.float64), np.asarray(k_y, dtype=np.float64)
    )
    k = np.hypot(k_x, k_y)[..., None]
    phi = np.arctan2(k_y, k_x)[..., None]
    n, order_of_term = np.unique(radial_order, return_inverse=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        radial = jv(n + 1, k) / k  # of each radial order, once
    radial = np.where(k == 0.0, np.where(n == 0, 0.5, 0.0), radial)
    angular = np.where(m >= 0, np.cos(m * phi), np.sin(-m * phi))
    return radial[..., order_of_term] * angular
