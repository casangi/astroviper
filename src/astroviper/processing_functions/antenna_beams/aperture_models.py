"""Zernike aperture models of antennas: XRADIO's antenna response models (``.arm.zarr``).

A model gives the illumination of the aperture for each element of the Jones
matrix, frequency and, optionally, elevation, as coefficients ``c_j`` of Zernike
polynomials on a disc. XRADIO defines the datasets, their frame, the sign of the
transform and the normalization (``xradio.antenna_response_model`` and the
section "Antenna response models" of its conventions,
https://xradio.readthedocs.io/en/latest/conventions.html). The voltage pattern is
the Fourier transform of the illumination::

    J_pq(l, m) = sum over j of c_j T_j(2 pi a_x l / wavelength, 2 pi a_y m / wavelength)

with ``T_j`` the closed transform of each polynomial
(:func:`~astroviper.processing_functions.antenna_beams.zernike_polynomials.zernike_transform`),
``a_x`` and ``a_y`` the radii of the disc, and ``l`` and ``m`` the direction
cosines towards increasing azimuth and elevation from the direction in which the
antenna points.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib import metadata

import numpy as np
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.zernike_polynomials import (
    zernike_orders,
    zernike_transform_factor,
    zernike_transform_pattern,
)
from astroviper.utils.polarization_labels import polarization_basis, polarization_index

FREQUENCY_INTERPOLATIONS = ("linear", "nearest")

# The attributes that fix the meaning of the coefficients, and the values that
# this module evaluates.
_SUPPORTED_ATTRIBUTES = {
    "type": ("zernike_polynomial_coefficients",),
    "domain": ("aperture",),
    "basis": ("zernike_osa",),
    "aperture_frame": ("altaz",),
    "normalization": ("jones_beam_center", "first_parallel_hand", "none"),
}


def make_aperture_model_xds(
    coefficients: np.ndarray,
    frequency: np.ndarray,
    polarization: Sequence[str],
    coefficient_index: np.ndarray,
    zernike_radius: np.ndarray | float,
    dish_diameter: float,
    max_radius_1ghz: float,
    telescope_name: str,
    normalization: str = "none",
    zernike_axis_ratio: np.ndarray | float | None = None,
    elevation: np.ndarray | None = None,
    provenance: dict | None = None,
) -> xr.Dataset:
    """An aperture model as a dataset of XRADIO's schema, from arrays.

    Parameters
    ----------
    coefficients : np.ndarray, [(n_elevation,) n_frequency, n_polarization, n_coefficient]
        Complex coefficients of the illumination in the frame of the antenna.
    frequency : np.ndarray, [n_frequency], Hz
        Increasing, in the rest frame of the antenna.
    polarization : sequence of str
        ``RR, RL, LR, LL`` or ``XX, XY, YX, YY``, or both parallel hands.
    coefficient_index : np.ndarray, [n_coefficient] int
        OSA/ANSI index of each coefficient: 0 and others, increasing.
    zernike_radius : np.ndarray, [(n_elevation,) n_frequency] or a scalar, m
        Radius of the disc of the polynomials along azimuth.
    dish_diameter : float, m
    max_radius_1ghz : float, rad
        Radius from the beam centre, at 1 GHz, out to which the model is valid.
    telescope_name : str
    normalization : {"none", "first_parallel_hand", "jones_beam_center"}
    zernike_axis_ratio : np.ndarray, [(n_elevation,) n_frequency] or a scalar, optional
        Radius of the disc along elevation divided by ``zernike_radius``.
    elevation : np.ndarray, [n_elevation], rad, optional
        Increasing; only for coefficients that depend on the elevation.
    provenance : dict, optional
        Source and processing of the model in free form.

    Returns
    -------
    xr.Dataset
    """
    in_m = {"type": "quantity", "units": "m"}
    in_rad = {"type": "quantity", "units": "rad"}
    rows = ("frequency",) if elevation is None else ("elevation", "frequency")
    shape = np.shape(coefficients)[: len(rows)]
    data_vars = {
        "ZERNIKE_POLYNOMIAL_COEFFICIENTS": (
            (*rows, "polarization", "coefficient"),
            np.asarray(coefficients, dtype=np.complex128),
        ),
        "ZERNIKE_RADIUS": (
            rows,
            np.array(np.broadcast_to(zernike_radius, shape), dtype=np.float64),
            in_m,
        ),
    }
    data_group = {
        "coefficients": "ZERNIKE_POLYNOMIAL_COEFFICIENTS",
        "zernike_radius": "ZERNIKE_RADIUS",
    }
    if zernike_axis_ratio is not None:
        data_vars["ZERNIKE_AXIS_RATIO"] = (
            rows,
            np.array(np.broadcast_to(zernike_axis_ratio, shape), dtype=np.float64),
        )
        data_group["zernike_axis_ratio"] = "ZERNIKE_AXIS_RATIO"
    xds = xr.Dataset(
        data_vars,
        coords={
            "frequency": (
                "frequency",
                np.asarray(frequency, dtype=np.float64),
                {
                    "type": "spectral_coord",
                    "long_name": "Frequency",
                    "units": "Hz",
                    "observer": "TOPO",
                },
            ),
            "polarization": (
                "polarization",
                np.asarray(polarization, dtype=str),
                {"long_name": "Polarization"},
            ),
            "coefficient": np.asarray(coefficient_index, dtype=np.int64),
        },
        attrs={
            "type": "zernike_polynomial_coefficients",
            "schema_version": "0.0.1",
            "domain": "aperture",
            "basis": "zernike_osa",
            "aperture_frame": "altaz",
            "normalization": normalization,
            "telescope_name": telescope_name,
            "dish_diameter": {
                "data": float(dish_diameter),
                "dims": [],
                "attrs": in_m,
            },
            "max_radius_1ghz": {
                "data": float(max_radius_1ghz),
                "dims": [],
                "attrs": in_rad,
            },
            "data_groups": {"base": data_group},
            "creator": {
                "software_name": "astroviper",
                "version": metadata.version("astroviper"),
            },
        },
    )
    if elevation is not None:
        xds = xds.assign_coords(
            elevation=("elevation", np.asarray(elevation, dtype=np.float64), in_rad)
        )
    if provenance is not None:
        xds.attrs["provenance"] = provenance
    return xds


def interpolation_rows(
    grid: np.ndarray, value: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows of a grid around each value, for linear interpolation.

    Parameters
    ----------
    grid : np.ndarray, [n_row]
        Strictly increasing.
    value : np.ndarray

    Returns
    -------
    lower, upper : np.ndarray of int, as ``value``
    weight : np.ndarray, as ``value``
        Weight of the row ``upper``; ``lower`` has the weight ``1 - weight``. A
        value outside the grid takes the row at the end.
    """
    grid = np.asarray(grid, dtype=np.float64)
    value = np.asarray(value, dtype=np.float64)
    lower = np.clip(
        np.searchsorted(grid, value, side="right") - 1, 0, max(grid.size - 1, 0)
    )
    upper = np.minimum(lower + 1, grid.size - 1)
    step = grid[upper] - grid[lower]
    weight = (value - grid[lower]) / np.where(step > 0, step, np.inf)
    return lower, upper, np.clip(weight, 0.0, 1.0)


def _interpolate(values, lower, upper, weight, axis):
    """Linear interpolation of ``values`` along ``axis`` at :func:`interpolation_rows`."""
    shape = [1] * values.ndim
    shape[axis] = -1
    weight = np.reshape(weight, shape)
    return (1.0 - weight) * np.take(values, lower, axis) + weight * np.take(
        values, upper, axis
    )


def pack_aperture_model(
    beam_model: xr.Dataset,
    frequency: np.ndarray,
    frequency_interpolation: str = "linear",
) -> dict:
    """The plain values of an aperture model at the channels of the data, for the visibility kernels.

    At each frequency and elevation of the model the inverse of the Jones
    matrix on the beam axis multiplies all coefficients from the left, so that
    the Jones matrix on the axis is the identity: the data are calibrated for a
    source at the beam centre. The coefficients, the radius and the axis ratio
    of the disc are then interpolated to the channels with the same weights. A
    channel outside the range of the model takes the values at its end, with the
    wavelength of the channel.

    Parameters
    ----------
    beam_model : xr.Dataset
        One model of an ``.arm.zarr`` store
        (:func:`~astroviper.utils.io.antenna_response_model.load_antenna_response_model`).
        Its data group ``base`` is used.
    frequency : np.ndarray, [n_frequency], Hz
        In the rest frame of the antenna.
    frequency_interpolation : {"linear", "nearest"}
        ``"nearest"`` takes the values of the nearest frequency of the model.

    Returns
    -------
    dict
        ``kind`` (``"aperture"``), ``frequency[n_frequency]`` (Hz, of the
        channels), ``radial_order[n_coefficient]`` and
        ``azimuthal_frequency[n_coefficient]`` of the polynomials,
        ``coefficients[n_elevation, n_frequency, n_coefficient, 4]`` times the
        constant factor of the transform
        (:func:`~astroviper.processing_functions.antenna_beams.zernike_polynomials.zernike_transform_factor`),
        ``radius[n_elevation, n_frequency]`` (m, along azimuth) and
        ``axis_ratio[n_elevation, n_frequency]`` (radius along elevation divided
        by that along azimuth), ``elevation[n_elevation]`` (rad; one row for a
        model without elevations), ``frequency_range`` (Hz, of the model),
        ``diameters`` (m, the smallest and the largest over all frequencies,
        elevations and directions of the model), ``max_rad_1GHz`` (rad) and
        ``polarization_basis`` (``("R", "L")`` or ``("X", "Y")``).

    Raises
    ------
    ValueError
        For an attribute with a value that is not supported, a model without
        the response of both receptors, a frequency or elevation that does not
        increase, values that are not finite or do not give a Jones matrix with
        an inverse on the beam axis, or an unknown interpolation.
    """
    for name, supported in _SUPPORTED_ATTRIBUTES.items():
        value = beam_model.attrs.get(name)
        if value not in supported:
            raise ValueError(
                f"Aperture model: the attribute {name!r} must be one of {supported}, "
                f"got {value!r}."
            )
    if frequency_interpolation not in FREQUENCY_INTERPOLATIONS:
        raise ValueError(
            f"frequency_interpolation must be one of {FREQUENCY_INTERPOLATIONS}, "
            f"got {frequency_interpolation!r}."
        )
    labels = [str(label) for label in beam_model.polarization.values]
    planes = polarization_index(labels)
    if not {0, 3} <= set(planes.tolist()):
        raise ValueError(
            f"Aperture model: the elements {labels} do not hold the response of both "
            "receptors."
        )

    frequency = np.atleast_1d(np.asarray(frequency, dtype=np.float64))
    grid = np.asarray(beam_model.frequency.values, dtype=np.float64)
    group = beam_model.attrs["data_groups"]["base"]
    # A model without elevations is the same at every elevation.
    model = (
        beam_model
        if "elevation" in beam_model.dims
        else beam_model.assign_coords(elevation=[np.pi / 2])
    )
    elevation = np.asarray(model.elevation.values, dtype=np.float64)
    for name, values in (("frequency", grid), ("elevation", elevation)):
        if np.any(np.diff(values) <= 0):
            raise ValueError(f"Aperture model: {name} must increase, got {values}.")

    def values_of(name, *dims):
        variable = model[name].broadcast_like(model.elevation)
        return variable.transpose("elevation", "frequency", *dims).values

    index = np.asarray(model.coefficient.values, dtype=np.int64)
    if index[0] != 0:
        raise ValueError(
            f"Aperture model: the first coefficient must be 0, got {index}."
        )
    stored = values_of(group["coefficients"], "polarization", "coefficient")
    radius = values_of(group["zernike_radius"])
    axis_ratio = (
        values_of(group["zernike_axis_ratio"])
        if group.get("zernike_axis_ratio")
        else np.ones_like(radius)
    )
    n_elevation, n_row, _, n_coefficient = stored.shape
    coefficients = np.zeros((n_elevation, n_row, 4, n_coefficient), np.complex128)
    coefficients[:, :, planes] = stored
    # Of the polynomials only the first has a transform that is not zero there.
    on_axis = np.pi * coefficients[..., 0].reshape(n_elevation, n_row, 2, 2)
    usable = (
        np.all(np.isfinite(stored), axis=(2, 3))
        & (np.linalg.det(on_axis) != 0)
        & (np.isfinite(radius) & (radius > 0))
        & (np.isfinite(axis_ratio) & (axis_ratio > 0))
    )
    if not np.all(usable):
        raise ValueError(
            "Aperture model: the values must be finite, the radii positive and the "
            "Jones matrix on the beam axis must have an inverse, which is not so at "
            f"{grid[~np.all(usable, axis=0)] / 1e9} GHz."
        )
    coefficients = np.linalg.solve(
        on_axis, coefficients.reshape(n_elevation, n_row, 2, 2 * n_coefficient)
    ).reshape(n_elevation, n_row, 4, n_coefficient)

    lower, upper, weight = interpolation_rows(grid, frequency)
    if frequency_interpolation == "nearest":
        weight = np.where(weight > 0.5, 1.0, 0.0)
    at_channels = (lower, upper, weight, 1)
    radial_order, azimuthal_frequency = zernike_orders(index)
    max_radius = beam_model.attrs["max_radius_1ghz"]  # a dict or a DataArray
    return {
        "kind": "aperture",
        "frequency": frequency,
        "radial_order": radial_order,
        "azimuthal_frequency": azimuthal_frequency,
        "coefficients": np.ascontiguousarray(
            np.moveaxis(_interpolate(coefficients, *at_channels), 2, 3)
            * zernike_transform_factor(index)[:, None]
        ),
        "radius": _interpolate(radius, *at_channels),
        "axis_ratio": _interpolate(axis_ratio, *at_channels),
        "elevation": elevation,
        "frequency_range": (float(grid[0]), float(grid[-1])),
        "diameters": ellipse_diameters(radius, axis_ratio),
        "max_rad_1GHz": float(
            max_radius["data"] if isinstance(max_radius, dict) else max_radius
        ),
        "polarization_basis": polarization_basis(labels),
    }


def ellipse_diameters(
    radius: np.ndarray, axis_ratio: np.ndarray
) -> tuple[float, float]:
    """The smallest and the largest diameter of the apertures of a packed model.

    Parameters
    ----------
    radius : np.ndarray, m
        Along azimuth.
    axis_ratio : np.ndarray
        Radius along elevation divided by that along azimuth.

    Returns
    -------
    tuple of float, m
    """
    return (
        2.0 * float(np.min(radius * np.minimum(axis_ratio, 1.0))),
        2.0 * float(np.max(radius * np.maximum(axis_ratio, 1.0))),
    )


def aperture_model_at_frequencies(packed_model: dict, frequency: np.ndarray) -> dict:
    """A packed aperture model at other frequencies than those of its channels.

    Parameters
    ----------
    packed_model : dict
        From :func:`pack_aperture_model`.
    frequency : np.ndarray, [n_frequency], Hz

    Returns
    -------
    dict
        As from :func:`pack_aperture_model` for these frequencies, with linear
        interpolation between the channels of ``packed_model``. The two are equal if no
        frequency of the model itself lies between the two channels around a frequency.
        Outside of the channels it has the values at the end.
    """
    frequency = np.atleast_1d(np.asarray(frequency, dtype=np.float64))
    order = np.argsort(packed_model["frequency"])
    rows = interpolation_rows(packed_model["frequency"][order], frequency)
    return {
        **packed_model,
        "frequency": frequency,
        **{
            name: _interpolate(packed_model[name][:, order], *rows, 1)
            for name in ("coefficients", "radius", "axis_ratio")
        },
    }


def aperture_model_response(
    packed_model: dict, lm: np.ndarray, frequency: np.ndarray, elevation: np.ndarray
) -> np.ndarray:
    """Jones matrix of an aperture model, also beyond its valid radius.

    Parameters
    ----------
    packed_model : dict
        From :func:`pack_aperture_model`, for the same ``frequency``.
    lm : np.ndarray, [n, 2]
        Direction cosines from the direction in which the antenna points,
        towards increasing azimuth and increasing elevation.
    frequency : np.ndarray, [n_frequency], Hz
    elevation : np.ndarray, [n] or a scalar, rad
        Elevation of the antenna. A model with several elevations is
        interpolated linearly, with the values at its end outside its range.

    Returns
    -------
    np.ndarray, [n, n_frequency, 4] complex128
        ``[J_pp, J_pq, J_qp, J_qq]`` in the basis of the receptors.
    """
    elevation = np.atleast_1d(np.asarray(elevation, dtype=np.float64))
    at_elevations = (*interpolation_rows(packed_model["elevation"], elevation), 0)
    radius = _interpolate(packed_model["radius"], *at_elevations)
    radius_m = radius * _interpolate(packed_model["axis_ratio"], *at_elevations)
    wavenumber = 2.0 * np.pi * frequency / SPEED_OF_LIGHT
    pattern = zernike_transform_pattern(
        packed_model["radial_order"],
        packed_model["azimuthal_frequency"],
        wavenumber * radius * lm[:, 0, None],
        wavenumber * radius_m * lm[:, 1, None],
    )  # [n, n_frequency, n_coefficient]
    coefficients = _interpolate(packed_model["coefficients"], *at_elevations)
    return np.einsum("...jp,...j->...p", coefficients, pattern)
