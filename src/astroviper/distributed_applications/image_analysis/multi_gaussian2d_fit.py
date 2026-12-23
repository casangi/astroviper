# 2D gaussian fitter
# Dave Mehringer

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import xarray as xr
from scipy.linalg import qr
from scipy.optimize import least_squares

from astroviper.processing_functions.image_analysis.gaussian_math import (
    SIG2FWHM as _SIG2FWHM,
)
from astroviper.processing_functions.image_analysis.gaussian_math import (
    fwhm_from_sigma as _fwhm_from_sigma,
)
from astroviper.processing_functions.image_analysis.gaussian_math import (
    scale_gaussian,
)
from astroviper.processing_functions.image_analysis.gaussian_math import (
    sigma_from_fwhm as _sigma_from_fwhm,
)
from astroviper.processing_functions.image_analysis.gaussian_math import (
    theta_math_to_pa as _theta_math_to_pa,
)
from astroviper.processing_functions.image_analysis.gaussian_math import (
    theta_pa_to_math as _theta_pa_to_math,
)

Number = int | float
ArrayOrDA = np.ndarray | da.Array | xr.DataArray
MaskSpec = np.ndarray | da.Array | xr.DataArray | str | Path
InitialGuesses = np.ndarray | Sequence[dict[str, Number]] | dict[str, Any] | None
Bounds = dict[str, tuple[float, float] | Sequence[tuple[float, float]]] | None

# ----------------------- Core Gaussian pieces -----------------------


def _gauss2d_component(
    X: np.ndarray,
    Y: np.ndarray,
    amp: float,
    x0: float,
    y0: float,
    sx: float,
    sy: float,
    th: float,
) -> np.ndarray:
    """
    Evaluate one rotated elliptical Gaussian component.

    Parameters
    ----------
    X, Y : np.ndarray
        Coordinates of the pixels, in shapes that broadcast against each other.
    amp : float
        Peak amplitude of the Gaussian component above the shared offset.
    x0 : float
        Component center along the x axis, in the same coordinate system as ``X``.
    y0 : float
        Component center along the y axis, in the same coordinate system as ``Y``.
    sx : float
        Gaussian sigma along the intrinsic x-like principal axis. Must be positive.
    sy : float
        Gaussian sigma along the intrinsic y-like principal axis. Must be positive.
    th : float
        Rotation angle in radians, interpreted in the internal math convention
        from +x toward +y.

    Returns
    -------
    np.ndarray
        Value of the component at each pixel, in the broadcast shape.

    Notes
    -----
    The function does not add a constant background term. For a plane, x is the
    horizontal axis (the columns) and y the vertical axis (the rows).
    """
    ct, st = np.cos(th), np.sin(th)
    x = X - x0
    y = Y - y0
    a = (ct**2) / (2 * sx**2) + (st**2) / (2 * sy**2)
    b = st * ct * (1.0 / (2 * sx**2) - 1.0 / (2 * sy**2))
    c = (st**2) / (2 * sx**2) + (ct**2) / (2 * sy**2)
    return amp * np.exp(-(a * x**2 + 2 * b * x * y + c * y**2))


# ----------------------- Parameter packing helpers -----------------------


def _pack_params(offset: float, components: np.ndarray) -> np.ndarray:
    """
    Pack the shared offset and the component table into the optimizer layout.

    Parameters
    ----------
    offset : float
        Shared constant background term for the full model.
    components : np.ndarray
        Table with one row ``[amp, x0, y0, sx, sy, th]`` for each component.

    Returns
    -------
    np.ndarray
        One-dimensional parameter vector with layout
        ``[offset, amp1, x01, y01, sx1, sy1, th1, ..., ampN, x0N, y0N, sxN, syN, thN]``.
    """
    return np.concatenate(([offset], np.ravel(components)))


def _unpack_params(
    params: np.ndarray, n: int
) -> tuple[
    float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """
    Unpack a packed optimizer parameter vector into component arrays.

    Parameters
    ----------
    params : np.ndarray
        One-dimensional parameter vector in the layout produced by
        :func:`_pack_params`.
    n : int
        Number of Gaussian components encoded in ``params``.

    Returns
    -------
    tuple
        Tuple ``(offset, amps, x0, y0, sx, sy, th)`` where ``offset`` is a scalar
        and the remaining entries are length-``n`` arrays.

    Notes
    -----
    The function assumes ``params`` contains exactly ``1 + 6 * n`` numeric values.
    """
    components = np.asarray(params[1:], dtype=float).reshape(n, 6)
    return float(params[0]), *components.T


# ----------------------- Multi-Gaussian model -----------------------


def _wrap_axis_angle(theta):
    """Return the angle in ``[-pi/2, pi/2)`` that gives the same axis as ``theta``."""
    return (theta + np.pi / 2) % np.pi - np.pi / 2


def _multi_gaussian2d_sum(
    X: np.ndarray,
    Y: np.ndarray,
    params: np.ndarray,
    n: int,
) -> np.ndarray:
    """
    Evaluate the full multi-component Gaussian model.

    Parameters
    ----------
    X, Y : np.ndarray
        Coordinates of the pixels. The shapes broadcast against each other: for a plane,
        the axes as a row and as a column need less memory than two grids.
    params : np.ndarray
        Packed parameter vector in the format produced by :func:`_pack_params`.
    n : int
        Number of Gaussian components encoded in ``params``.

    Returns
    -------
    np.ndarray
        The shared offset plus the sum of all components, in the broadcast shape.
    """
    offset, amps, x0, y0, sx, sy, th = _unpack_params(params, n)
    model = np.full(np.broadcast_shapes(X.shape, Y.shape), offset)
    for i in range(n):
        model += _gauss2d_component(X, Y, amps[i], x0[i], y0[i], sx[i], sy[i], th[i])
    return model


def _linear_equations(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, params: np.ndarray, n: int
) -> np.ndarray:
    """
    Linearize the difference between the model and the data at the given parameters.

    Parameters
    ----------
    x, y : np.ndarray
        Coordinates of the pixels, one-dimensional.
    z : np.ndarray
        Data of the pixels.
    params : np.ndarray
        Packed parameter vector in the format produced by :func:`_pack_params`.
    n : int
        Number of Gaussian components encoded in ``params``.

    Returns
    -------
    np.ndarray
        Array of ``(params.size + 1, x.size)``: the derivative of the model to each
        parameter, and in the last row the model minus the data.
    """
    equations = np.empty((params.size + 1, x.size))
    equations[0] = 1.0
    residual = equations[-1]
    residual[:] = params[0] - z
    for i, (amp, x0, y0, sx, sy, th) in enumerate(params[1:].reshape(n, 6)):
        ct, st = np.cos(th), np.sin(th)
        dx, dy = x - x0, y - y0
        # Distances from the center along the principal axes, in units of sigma.
        u = (ct * dx + st * dy) / sx
        v = (ct * dy - st * dx) / sy
        shape = _gauss2d_component(x, y, 1.0, x0, y0, sx, sy, th)
        source = amp * shape
        equations[6 * i + 1 : 6 * i + 7] = (
            shape,
            source * (ct / sx * u - st / sy * v),
            source * (st / sx * u + ct / sy * v),
            source * u**2 / sx,
            source * v**2 / sy,
            source * u * v * (sx / sy - sy / sx),
        )
        residual += source
    return equations


# ----------------------- Seeding and bounds -----------------------


def _greedy_peak_seeds(
    z: np.ndarray, n: int, excl_radius: int = 5
) -> list[tuple[int, int, float]]:
    """
    Select approximate seed peaks by greedily taking the brightest remaining pixel.

    Parameters
    ----------
    z : np.ndarray
        Two-dimensional image plane used for seed detection.
    n : int
        Number of peaks to return.
    excl_radius : int, default 5
        Pixel exclusion radius applied around each selected peak before choosing the
        next one.

    Returns
    -------
    list[tuple[int, int, float]]
        List of ``(y_index, x_index, value)`` tuples, ordered by greedy selection.

    Notes
    -----
    The input plane uses NumPy storage order ``[y, x]``. Returned tuples preserve
    that index order because they refer to pixel indices, not model parameters.
    """
    z_copy = np.array(z, dtype=float)
    seeds: list[tuple[int, int, float]] = []
    ny, nx = z.shape
    for _ in range(n):
        j, i = np.unravel_index(np.nanargmax(z_copy), z_copy.shape)
        val = float(z_copy[j, i])
        seeds.append((j, i, val))
        y0a = max(0, j - excl_radius)
        y1a = min(ny, j + excl_radius + 1)
        x0a = max(0, i - excl_radius)
        x1a = min(nx, i + excl_radius + 1)
        z_copy[y0a:y1a, x0a:x1a] = -np.inf
    return seeds


def _mean_step(axis: np.ndarray) -> float:
    """Return the mean distance between the pixels of an axis; 1 for a single pixel."""
    return float(np.ptp(axis)) / max(axis.size - 1, 1) or 1.0


def _default_bounds_multi(
    x1d: np.ndarray, y1d: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build default lower and upper bounds for the packed multi-Gaussian parameters.

    Parameters
    ----------
    x1d, y1d : np.ndarray
        Axis coordinates of the plane.
    n : int
        Number of Gaussian components.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Lower-bound and upper-bound vectors in packed parameter order.

    Notes
    -----
    The centers are on the plane. The widths are between a thousandth of a pixel and
    the length of the axis. Theta has no limits: the model is periodic in it, and an
    optimizer that reaches a limit stops there.
    """
    x_step, y_step = _mean_step(x1d), _mean_step(y1d)
    # amp, x0, y0, sx, sy, theta
    lower = [0.0, np.min(x1d), np.min(y1d), 1e-3 * x_step, 1e-3 * y_step, -np.inf]
    upper = [
        np.inf,
        np.max(x1d),
        np.max(y1d),
        max(np.ptp(x1d), 2.0 * x_step),
        max(np.ptp(y1d), 2.0 * y_step),
        np.inf,
    ]
    return _pack_params(-np.inf, [lower] * n), _pack_params(np.inf, [upper] * n)


def _optimizer_frame(
    x1d: np.ndarray, y1d: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the zero point and the unit of each parameter in the optimizer.

    Parameters
    ----------
    x1d, y1d : np.ndarray
        Axis coordinates of the plane.
    n : int
        Number of Gaussian components.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(origin, unit)`` in packed parameter order. A center is measured from the
        lowest coordinate of its axis, and centers and widths are in units of the mean
        pixel distance.

    Notes
    -----
    The optimizer takes its steps and its tolerances for parameters of about one. The
    axes can be in radians or in hertz, where one pixel is 1e-12 or 1e6.
    """
    x_step, y_step = _mean_step(x1d), _mean_step(y1d)
    origin = [0.0, np.min(x1d), np.min(y1d), 0.0, 0.0, 0.0]
    unit = [1.0, x_step, y_step, x_step, y_step, 1.0]
    return _pack_params(0.0, [origin] * n), _pack_params(1.0, [unit] * n)


def _component_dict_to_row(
    component: Mapping[str, Number], *, theta_is_pa: bool
) -> list[float]:
    """
    Convert the description of one component into a row of the component table.

    Parameters
    ----------
    component : Mapping[str, Number]
        Supported keys are ``"amp"`` or ``"amplitude"``, ``"x0"``, ``"y0"``,
        ``"sigma_x"`` or ``"sx"`` or ``"fwhm_major"``, ``"sigma_y"`` or ``"sy"`` or
        ``"fwhm_minor"``, and optional ``"theta"``.
    theta_is_pa : bool
        Whether ``"theta"`` is a position angle.

    Returns
    -------
    list[float]
        ``[amp, x0, y0, sx, sy, th]`` with the widths as sigma. Without ``"theta"``,
        ``th`` is ``0.0``.

    Notes
    -----
    A missing amplitude, center or width raises ``KeyError``.
    """

    def _sigma(name: str, short_name: str, fwhm_name: str) -> float:
        for key in (name, short_name):
            if component.get(key) is not None:
                return float(component[key])
        if component.get(fwhm_name) is None:
            raise KeyError(f"component missing {name}/{short_name} (or {fwhm_name})")
        return float(_sigma_from_fwhm(component[fwhm_name]))

    theta = float(component.get("theta", 0.0))
    if theta_is_pa and "theta" in component:
        theta = float(_theta_pa_to_math(theta))
    return [
        float(component["amp"] if "amp" in component else component["amplitude"]),
        float(component["x0"]),
        float(component["y0"]),
        _sigma("sigma_x", "sx", "fwhm_major"),
        _sigma("sigma_y", "sy", "fwhm_minor"),
        theta,
    ]


def _parse_initial_guesses(
    init: np.ndarray | Sequence[Any] | Mapping[str, Any],
    n: int,
    *,
    widths_are_fwhm: bool = False,
    theta_is_pa: bool = False,
) -> tuple[float | None, np.ndarray]:
    """
    Convert each supported form of the initial guesses into one component table.

    Parameters
    ----------
    init : np.ndarray | Sequence | Mapping
        An ``(n, 6)`` array-like value with columns ``[amp, x0, y0, sx, sy, th]``, a
        sequence of ``n`` component dictionaries, or a dictionary with
        ``"components"`` in one of these forms and optional ``"offset"``. For
        ``n == 1``, one row of six numbers or one component dictionary is also
        accepted.
    n : int
        Number of Gaussian components.
    widths_are_fwhm : bool
        Whether the width columns of an array-like value are FWHM and not sigma. In a
        component dictionary the key gives the kind of width.
    theta_is_pa : bool
        Whether the angles are position angles.

    Returns
    -------
    tuple[float | None, np.ndarray]
        The offset, or ``None`` if ``init`` has no offset, and the ``(n, 6)`` table
        with the widths as sigma and the angles in the math convention.
    """
    name, offset, components = "initial_guesses", None, init
    if isinstance(init, Mapping):
        if "components" in init or "offset" in init:
            name, components = "init['components']", init.get("components")
            if components is None:
                raise ValueError(
                    "init dict must include 'components' with shape (n,6) or list of dicts."
                )
            if "offset" in init:
                offset = float(init["offset"])
        elif n == 1:
            components = [init]
        else:
            raise ValueError(
                "Single-dict initial_guesses is only valid when n_components == 1."
            )

    if (
        isinstance(components, list | tuple)
        and components
        and isinstance(components[0], Mapping)
    ):
        if len(components) != n:
            raise ValueError(f"{name} must have length n={n}")
        rows = [_component_dict_to_row(c, theta_is_pa=theta_is_pa) for c in components]
        return offset, np.array(rows)

    # a copy, because the columns are converted in place
    table = np.array(components, dtype=float)
    if table.shape == (6,) and n == 1:
        table = table.reshape(1, 6)
    if table.shape != (n, 6):
        raise ValueError(f"{name} must have shape (n,6); got {table.shape}")
    if widths_are_fwhm:
        table[:, 3:5] = _sigma_from_fwhm(table[:, 3:5])
    if theta_is_pa:
        table[:, 5] = _theta_pa_to_math(table[:, 5])
    return offset, table


def _seed_components(
    z: np.ndarray,
    n: int,
    background: float,
    x1d: np.ndarray | None,
    y1d: np.ndarray | None,
) -> np.ndarray:
    """
    Make a component table from the brightest pixels of a plane.

    Parameters
    ----------
    z : np.ndarray
        Two-dimensional image plane. Pixels that are not used are NaN.
    n : int
        Number of Gaussian components to seed.
    background : float
        Level below the peaks.
    x1d, y1d : np.ndarray | None
        Axis coordinates. Without them, or with plain pixel indices, the centers and
        widths are in pixels.

    Returns
    -------
    np.ndarray
        Table with one row ``[amp, x0, y0, sx, sy, th]`` for each component.
    """
    ny, nx = z.shape
    if x1d is None or y1d is None or _is_pixel_index_axes(x1d, y1d):
        x1d, y1d = np.arange(nx), np.arange(ny)
        sigma_x = sigma_y = max(nx, ny) / 10.0
    else:
        sigma_x, sigma_y = (
            (np.nanmax(axis) - np.nanmin(axis)) / 10.0 for axis in (x1d, y1d)
        )
    seeds = _greedy_peak_seeds(z, n=n, excl_radius=max(3, max(ny, nx) // 50))
    return np.array(
        [
            [max(value - background, 1e-3), x1d[i], y1d[j], sigma_x, sigma_y, 0.0]
            for j, i, value in seeds
        ],
        dtype=float,
    )


def _is_pixel_index_axes(x1d, y1d):
    """
    Detect whether supplied axis arrays are plain zero-based pixel indices.

    Parameters
    ----------
    x1d : array-like
        Candidate x-axis coordinate array.
    y1d : array-like
        Candidate y-axis coordinate array.

    Returns
    -------
    bool
        ``True`` when both axes are numerically equal to ``np.arange(N)`` for their
        respective lengths.

    Notes
    -----
    This check is used to distinguish true world-coordinate fits from pixel-grid
    fits even when explicit coordinate arrays were supplied.
    """
    _x = np.asarray(x1d, dtype=float)
    _y = np.asarray(y1d, dtype=float)
    is_pixel_index_axes = np.allclose(_x, np.arange(_x.size)) and np.allclose(
        _y, np.arange(_y.size)
    )
    return is_pixel_index_axes


def _normalize_initial_guesses(
    z2d: np.ndarray,
    n: int,
    init: InitialGuesses,
    *,
    x1d: np.ndarray | None = None,
    y1d: np.ndarray | None = None,
) -> np.ndarray:
    """
    Normalize user or auto-generated initial guesses into packed optimizer parameters.

    Parameters
    ----------
    z2d : np.ndarray
        Two-dimensional image plane for auto-seeding and background estimation. Pixels
        that the fit does not use are NaN.
    n : int
        Number of Gaussian components to seed.
    init : np.ndarray | Sequence[dict] | dict | None
        Initial guesses in a form that :func:`_parse_initial_guesses` accepts, with
        the widths as sigma and math angles. ``None`` selects auto-seeding with
        :func:`_seed_components`.
    x1d : np.ndarray | None, optional
        One-dimensional x-axis coordinates for world-coordinate auto-seeding.
    y1d : np.ndarray | None, optional
        One-dimensional y-axis coordinates for world-coordinate auto-seeding.

    Returns
    -------
    np.ndarray
        Packed parameter vector in the format expected by the optimizer.

    Notes
    -----
    Without a given offset, the offset is the median of the plane.
    """
    offset, components = None, None
    if init is not None:
        offset, components = _parse_initial_guesses(init, n)
    if offset is None:
        offset = float(np.nanmedian(z2d))
    if components is None:
        components = _seed_components(z2d, n, offset, x1d, y1d)
    return _pack_params(offset, components)


def _merge_bounds_multi(
    base_lb: np.ndarray,
    base_ub: np.ndarray,
    user_bounds: Bounds,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Merge user-specified parameter bounds into default packed lower/upper bounds.

    Parameters
    ----------
    base_lb : np.ndarray
        Default lower-bound vector in packed parameter order.
    base_ub : np.ndarray
        Default upper-bound vector in packed parameter order.
    user_bounds : dict | None
        Optional user bounds. Supported keys are ``"offset"``, ``"amp"``,
        ``"amplitude"``, ``"x0"``, ``"y0"``, ``"sigma_x"``, ``"sigma_y"``,
        ``"fwhm_major"``, ``"fwhm_minor"``, and ``"theta"``. Each value may be a
        single ``(low, high)`` tuple for all components or a length-``n`` sequence of
        tuples for per-component bounds.
    n : int
        Number of Gaussian components.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Updated ``(lb, ub)`` vectors.

    Notes
    -----
    FWHM keys are converted into sigma-space bounds because the optimizer works in
    sigma units internally. Unknown keys are ignored.
    """
    if user_bounds is None:
        return base_lb, base_ub
    lb = base_lb.copy()
    ub = base_ub.copy()
    column = {
        "amp": 0,
        "amplitude": 0,
        "x0": 1,
        "y0": 2,
        "sigma_x": 3,
        "sigma_y": 4,
        "fwhm_major": 3,
        "fwhm_minor": 4,
        "theta": 5,
    }
    for key, value in user_bounds.items():
        if key == "offset":
            lb[0], ub[0] = value
        elif key in column:
            limits = np.asarray(value, dtype=float)
            if limits.ndim == 2 and len(limits) != n:
                raise ValueError(f"bounds[{key!r}] length must be n={n}")
            if key.startswith("fwhm"):
                limits = _sigma_from_fwhm(limits)
            # each component has six parameters; the first parameter is the offset
            elements = slice(1 + column[key], None, 6)
            lb[elements] = limits[..., 0]
            ub[elements] = limits[..., 1]
    return lb, ub


# ----------------------- Single-plane multi fit -----------------------


#: Number of pixels that the fit handles at a time.
_BLOCK_PIXELS = 8192


def _curve_fit(
    equations: Callable[[np.ndarray], Iterable[np.ndarray]],
    n_data: int,
    *,
    p0: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    maxfev: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Fit the parameters of a model to data by least squares, in blocks of data.

    Parameters
    ----------
    equations : Callable
        ``equations(params)`` gives the blocks of the data one by one, each as an array
        of ``(params.size + 1, block size)``: the derivative of the model to each
        parameter, and in the last row the model minus the data.
    n_data : int
        Number of data in all blocks.
    p0 : np.ndarray
        Start values of the parameters.
    bounds : tuple[np.ndarray, np.ndarray]
        Lower and upper bounds of the parameters.
    maxfev : int
        Maximum number of evaluations of the equations.

    Returns
    -------
    popt : np.ndarray
        Parameters with the smallest sum of squared residuals.
    pcov : np.ndarray | None
        Covariance of ``popt``, scaled with the variance of the residuals; ``None`` if
        there are not more data than parameters.

    Notes
    -----
    The solver gets the triangular factor R of the QR decomposition of the equations, a
    matrix of ``params.size + 1`` squared, in the place of the equations. Both have the
    same sum of squares, gradient and singular values, so the solver takes the same
    steps. R is updated with one block at a time, so the memory does not depend on the
    number of data. The sums of products (J^T J) are as small, but they square the
    condition number.
    """

    @lru_cache(maxsize=1)  # the solver asks for the residuals, then for the derivatives
    def _triangular_factor(params: tuple[float, ...]) -> np.ndarray:
        size = len(params) + 1
        factor = np.empty((0, size))
        for block in equations(np.array(params)):
            # In Fortran order, so that LAPACK works in the memory of this array.
            stacked = np.concatenate((factor.T, block), axis=1).T
            (factor,) = qr(stacked, mode="r", overwrite_a=True, check_finite=False)
            factor = factor[:size]
        return factor

    # The limit gtol has the unit of the data: with it, the fit of a faint image stops
    # too early. The limits ftol and xtol are relative.
    fit = least_squares(
        lambda params: _triangular_factor(tuple(params))[:, -1],
        p0,
        jac=lambda params: _triangular_factor(tuple(params))[:, :-1],
        bounds=bounds,
        max_nfev=maxfev,
        gtol=None,
    )
    if not fit.success:
        raise RuntimeError(f"Optimal parameters not found: {fit.message}")
    if n_data <= fit.x.size:
        return fit.x, None
    # The inverse of J^T J, without the directions that the data do not constrain.
    _, singular, directions = np.linalg.svd(fit.jac, full_matrices=False)
    constrained = singular > np.finfo(float).eps * n_data * singular[0]
    scaled = directions[constrained] / singular[constrained, None]
    variance = 2.0 * fit.cost / (n_data - fit.x.size)
    return fit.x, variance * (scaled.T @ scaled)


def _fit_multi_plane_numpy(
    z2d: np.ndarray,
    n_components: int,
    min_threshold: Number | None,
    max_threshold: Number | None,
    initial_guesses: InitialGuesses,
    bounds: Bounds,
    max_nfev: int,
    *,
    x1d: np.ndarray | None = None,
    y1d: np.ndarray | None = None,
    mask2d: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit a multi-component Gaussian model to one concrete 2-D image plane.

    Parameters
    ----------
    z2d : np.ndarray
        Two-dimensional data plane with NumPy storage order ``[y, x]``.
    n_components : int
        Number of Gaussian components to fit.
    min_threshold : Number | None
        Inclusive lower data threshold. Pixels below this value are excluded.
    max_threshold : Number | None
        Inclusive upper data threshold. Pixels above this value are excluded.
    initial_guesses : np.ndarray | Sequence[dict] | dict | None
        Initial-guess specification accepted by :func:`_normalize_initial_guesses`.
    bounds : dict | None
        Optional parameter bounds accepted by :func:`_merge_bounds_multi`.
    max_nfev : int
        Maximum number of function evaluations passed to :func:`_curve_fit`.
    x1d : np.ndarray | None, optional
        One-dimensional x-axis coordinates. ``None`` selects pixel-index fitting.
    y1d : np.ndarray | None, optional
        One-dimensional y-axis coordinates. ``None`` selects pixel-index fitting.
    mask2d : np.ndarray | None, optional
        Optional boolean keep-mask aligned with ``z2d``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(popt, perr, mask)`` where ``popt`` is the best-fit packed parameter
        vector, ``perr`` contains one-sigma parameter uncertainties, and ``mask`` is
        the final fit mask after combining user masking and thresholds.

    Notes
    -----
    Coordinates are modeled in x-before-y semantic order even though the input plane
    is stored in ``[y, x]`` order. The function validates that enough unmasked pixels
    remain to constrain the requested parameters before calling the optimizer.
    """
    if z2d.ndim != 2:
        # cannot cover using public API, defensive coding
        raise ValueError(
            "Internal: _fit_multi_plane_numpy expects a 2-D array."
        )  # pragma: no cover
    ny, nx = z2d.shape
    if x1d is None or y1d is None:
        x1d, y1d = np.arange(nx, dtype=float), np.arange(ny, dtype=float)
    elif y1d.shape[0] != ny or x1d.shape[0] != nx:
        raise ValueError("Length of y1d/x1d must match z2d shape.")

    # user mask + thresholds
    if mask2d is None:
        mask = np.ones_like(z2d, dtype=bool)
    else:
        mask = np.array(mask2d, dtype=bool)
        if mask.shape != z2d.shape:
            raise ValueError("mask shape must match the 2-D plane being fit.")
    if min_threshold is not None:
        mask &= z2d >= min_threshold
    if max_threshold is not None:
        mask &= z2d <= max_threshold
    if np.any(mask & ~np.isfinite(z2d)):
        raise ValueError(
            "The image has NaN or infinite pixels; exclude them with the mask."
        )
    n_pixels = np.count_nonzero(mask)
    if n_pixels == 0:
        raise ValueError(
            "Thresholding removed all pixels (empty mask); adjust min/max thresholds."
        )
    if n_pixels < 1 + 6 * n_components:  # offset + 6 per component
        raise ValueError(
            "Thresholding resulted in not enough pixels being left to fit all parameters"
        )

    # The seeds use the same pixels as the fit.
    p0 = _normalize_initial_guesses(
        np.where(mask, z2d, np.nan), n_components, initial_guesses, x1d=x1d, y1d=y1d
    )
    lb, ub = _merge_bounds_multi(
        *_default_bounds_multi(x1d, y1d, n_components), bounds, n_components
    )
    origin, unit = _optimizer_frame(x1d, y1d, n_components)
    p0, lb, ub = ((params - origin) / unit for params in (p0, lb, ub))
    # Ensure seeds within bounds
    p0 = np.clip(p0, lb + 1e-12, ub - 1e-12)
    # The centers in the optimizer are relative to the lowest coordinates.
    x_fit, y_fit = x1d - np.min(x1d), y1d - np.min(y1d)
    pixels = np.flatnonzero(mask)

    def _equations(params: np.ndarray) -> Iterator[np.ndarray]:
        for start in range(0, pixels.size, _BLOCK_PIXELS):
            row, column = np.divmod(pixels[start : start + _BLOCK_PIXELS], nx)
            block = _linear_equations(
                x_fit[column],
                y_fit[row],
                z2d[row, column],
                unit * params,
                n_components,
            )
            block[:-1] *= unit[:, None]
            yield block

    try:
        popt, pcov = _curve_fit(
            _equations, pixels.size, p0=p0, bounds=(lb, ub), maxfev=int(max_nfev)
        )
        # A covariance that is missing, has a wrong shape or is not finite (parameters
        # that depend on each other) does not make the fit fail: only the
        # uncertainties are not known.
        perr = np.full(popt.size, np.nan)
        if pcov is not None:
            pcov = np.asarray(pcov, dtype=float)
            if pcov.shape == (popt.size, popt.size) and np.isfinite(pcov).all():
                # Some fits yield small negative variances; avoid exceptions if seterr=raise
                variance = np.diag(pcov)
                perr = np.sqrt(np.where(variance >= 0, variance, np.nan))
    except Exception as e:
        # propagate optimizer failure with original message
        raise type(e)(f"curve_fit failed: {e}") from e
    return origin + unit * popt, unit * perr, mask


# ----------------------- Vectorized wrapper (for xarray) -----------------------


def _multi_fit_plane_wrapper(
    z2d: np.ndarray,
    mask2d: np.ndarray,
    x1d: np.ndarray,
    y1d: np.ndarray,
    n_components: int,
    min_threshold: Number | None,
    max_threshold: Number | None,
    initial_guesses: InitialGuesses,
    bounds: Bounds,
    max_nfev: int,
    planes: Sequence[str],
) -> tuple:
    """
    Execute one plane fit inside the vectorized ``xarray.apply_ufunc`` wrapper.

    Parameters
    ----------
    z2d : np.ndarray
        Two-dimensional data plane in ``[y, x]`` storage order.
    mask2d : np.ndarray
        Boolean keep-mask for ``z2d``.
    x1d : np.ndarray
        One-dimensional x-axis coordinates associated with the plane.
    y1d : np.ndarray
        One-dimensional y-axis coordinates associated with the plane.
    n_components : int
        Number of Gaussian components.
    min_threshold : Number | None
        Inclusive lower threshold.
    max_threshold : Number | None
        Inclusive upper threshold.
    initial_guesses : np.ndarray | Sequence[dict] | dict | None
        Initial-guess specification forwarded to :func:`_fit_multi_plane_numpy`.
    bounds : dict | None
        Optional parameter bounds.
    max_nfev : int
        Maximum function evaluations for the optimizer.
    planes : Sequence[str]
        Image planes to return, from ``"residual"`` and ``"model"``.

    Returns
    -------
    tuple
        The six component arrays ``amp, x0, y0, sx, sy, th``, their six uncertainties,
        the scalars ``offset, offset_err, success, variance_explained``, and the
        ``planes`` in the given order.

    Notes
    -----
    Component-wise arrays are length ``n_components``; scalar diagnostics are shape
    ``()``; image outputs are shape ``(ny, nx)``. When the fit fails, all outputs
    except ``success`` are NaN.
    """
    popt, perr, mask = _fit_multi_plane_numpy(
        z2d=z2d,
        n_components=n_components,
        min_threshold=min_threshold,
        max_threshold=max_threshold,
        initial_guesses=initial_guesses,
        bounds=bounds,
        max_nfev=max_nfev,
        x1d=x1d,
        y1d=y1d,
        mask2d=mask2d,
    )
    success = bool(np.all(np.isfinite(popt)))
    variance_explained = np.nan
    if success:
        model = _multi_gaussian2d_sum(x1d, y1d[:, None], popt, n_components)
        residual = z2d - model
        total = np.nanvar(z2d[mask].astype(float))
        if np.isfinite(total) and total > 0:
            variance_explained = 1.0 - np.nanvar(residual[mask]) / total
    else:
        popt = perr = np.full(popt.size, np.nan)
        model = residual = np.broadcast_to(np.nan, z2d.shape)

    offset, *components = _unpack_params(popt, n_components)
    offset_err, *component_errs = _unpack_params(perr, n_components)
    images = {"residual": residual, "model": model}
    return (
        *components,
        *component_errs,
        offset,
        offset_err,
        success,
        variance_explained,
        *(images[name] for name in planes),
    )


def _ensure_dataarray(data: ArrayOrDA) -> xr.DataArray:
    """
    Normalize supported input data into an ``xarray.DataArray``.

    Parameters
    ----------
    data : ArrayOrDA
        Supported input object. Choices are ``numpy.ndarray``,
        ``dask.array.Array``, or ``xarray.DataArray``.

    Returns
    -------
    xr.DataArray
        DataArray view of the input. Raw arrays receive synthetic dimension names and
        zero-based numeric coordinates.

    Notes
    -----
    For non-DataArray inputs, dimensions are named ``dim_0``, ``dim_1``, ... and
    coordinates are pixel indices as floats.
    """
    if isinstance(data, xr.DataArray):
        return data
    if isinstance(data, np.ndarray | da.Array):
        dims = [f"dim_{i}" for i in range(data.ndim)]
        coords = {
            d: np.arange(s, dtype=float) for d, s in zip(dims, data.shape, strict=False)
        }
        # Raw NumPy/Dask arrays arrive without semantic axis names. We wrap them
        # generically here; downstream dimension resolution applies the caller's
        # unlabeled_axis_order contract (or explicit dims= override) to decide
        # how those stored axes map onto semantic x/y fit-plane coordinates.
        return xr.DataArray(data, dims=dims, coords=coords, name="data")
    raise TypeError(
        "Unsupported input type; use numpy.ndarray, dask.array.Array, or xarray.DataArray."
    )


def _resolve_dims(
    da: xr.DataArray,
    dims: Sequence[str | int] | None,
    *,
    unlabeled_input: bool = False,
    unlabeled_axis_order: str | None = None,
) -> tuple[str, str]:
    """
    Resolve the two dimensions that define the fit plane.

    Parameters
    ----------
    da : xr.DataArray
        Input data array.
    dims : Sequence[str | int] | None
        Optional dimension specifier. Supported choices are explicit dimension names
        or integer dimension indices.
    unlabeled_input : bool, optional
        Whether ``da`` originated from a raw NumPy/Dask input without semantic
        dimension names.
    unlabeled_axis_order : {"yx", "xy"} | None, optional
        Semantic interpretation to apply for unlabeled 2-D arrays when ``dims`` is
        omitted. ``"yx"`` means stored rows/columns order; ``"xy"`` means the first
        axis is interpreted semantically as x and the second as y. This must be
        provided explicitly whenever an unlabeled raw 2-D array would otherwise be
        ambiguous.

    Returns
    -------
    tuple[str, str]
        ``(x_dim, y_dim)`` names for the fit plane.

    Notes
    -----
    If ``dims`` is omitted, the helper prefers explicit ``("x", "y")`` dimensions.
    Otherwise, for plain 2-D arrays it assumes the last dimension is x and the
    second-last is y.
    """
    axis_order = None if unlabeled_axis_order is None else unlabeled_axis_order.lower()
    if unlabeled_input and dims is None and axis_order not in (None, "yx", "xy"):
        raise ValueError("unlabeled_axis_order must be either 'yx' or 'xy'.")

    if dims is None:
        # ✅ new: prefer explicitly named axes when present
        if "x" in da.dims and "y" in da.dims:
            return "x", "y"
        if da.ndim == 2:
            if unlabeled_input and axis_order is None:
                raise ValueError(
                    "unlabeled_axis_order must be specified for unlabeled raw 2-D "
                    "arrays when dims is omitted."
                )
            if unlabeled_input and axis_order == "xy":
                # Allow callers with unlabeled arrays that already use semantic
                # (x, y) ordering to declare that contract explicitly.
                return da.dims[-2], da.dims[-1]
            # For unlabeled/raw 2-D arrays, interpret stored image-plane order as
            # (y, x): rows first, columns second. Public semantic fit-plane order
            # remains (x, y), so x maps to the last axis and y to the second-last.
            return da.dims[-1], da.dims[-2]
        raise ValueError(
            "For arrays with ndim != 2, specify two dims (names or indices)."
        )

    if len(dims) != 2:
        raise ValueError("dims must be length-2.")

    out: list[str] = []
    for d in dims:
        if isinstance(d, int):
            out.append(da.dims[d])
        else:
            if d not in da.dims:
                raise ValueError(f"Dimension {d!r} not found.")
            out.append(d)
    return out[0], out[1]


def _axis_sign(coord: np.ndarray | None) -> float:
    """
    Determine the orientation sign of a one-dimensional coordinate axis.

    Parameters
    ----------
    coord : np.ndarray | None
        Candidate coordinate axis.

    Returns
    -------
    float
        ``+1.0`` for ascending or indeterminate axes, ``-1.0`` for descending axes.

    Notes
    -----
    The helper intentionally falls back to ``+1.0`` for missing, non-1-D, too-short,
    or non-finite inputs so that handedness logic remains conservative.
    """
    if coord is None or coord.ndim != 1 or coord.size < 2:
        return 1.0
    c0, c1 = float(coord[0]), float(coord[1])
    return 1.0 if np.isfinite(c0) and np.isfinite(c1) and (c1 > c0) else -1.0


def _select_mask(da_tr: xr.DataArray, spec: str | Path, mask_source: Any = None):
    """
    Resolve a string mask specification through the local selection helper.

    Parameters
    ----------
    da_tr : xr.DataArray
        Transposed data array used as the mask-selection context.
    spec : str or pathlib.Path
        Selection spec understood by ``selection.select_mask``.
    mask_source : any, optional
        Mapping or Dataset used to resolve exact mask names and expressions.

    Returns
    -------
    Any
        Whatever object ``selection.select_mask`` returns. Downstream code normalizes
        this into a boolean ``DataArray``.

    Notes
    -----
    The wrapper exists so tests can monkeypatch a stable symbol in this module
    without importing the heavier selection machinery at module import time.
    """
    # local import to avoid hard module dependency at import time
    from astroviper.distributed_applications.image_analysis.selection import (
        select_mask,  # type: ignore, pragma: no cover
    )

    return select_mask(da_tr, spec, mask_source=mask_source)  # pragma: no cover


def _axis_is_valid(a: np.ndarray) -> bool:
    """
    Validate that a coordinate axis is usable for one-dimensional interpolation.

    Parameters
    ----------
    a : np.ndarray
        Candidate coordinate axis.

    Returns
    -------
    bool
        ``True`` when the axis is one-dimensional, finite, non-empty, and strictly
        monotonic.

    Notes
    -----
    Both ascending and descending axes are accepted because downstream interpolation
    code explicitly handles either ordering.
    """
    a = np.asarray(a)
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)):
        return False
    d = np.diff(a)
    return np.all(d > 0) or np.all(d < 0)


def _prepare_interp_pair(
    source_axis: np.ndarray,
    target_axis: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Normalize a monotonic interpolation pair so ``np.interp`` sees ascending ``xp``.

    Parameters
    ----------
    source_axis : np.ndarray
        Coordinate values to use as the ``xp`` argument to ``np.interp``.
    target_axis : np.ndarray
        Values paired elementwise with ``source_axis`` to use as the ``fp``
        argument after any required reversal.

    Returns
    -------
    tuple[np.ndarray | None, np.ndarray | None]
        ``(xp, fp)`` suitable for ``np.interp`` when the input axis is strictly
        monotonic, or ``(None, None)`` when the axis is invalid.

    Notes
    -----
    ``np.interp`` requires ``xp`` to be strictly increasing. This helper accepts
    either ascending or descending physical axes and, for descending input, reverses
    both ``source_axis`` and ``target_axis`` together so the coordinate mapping is
    preserved while satisfying the interpolation precondition.
    """
    xp = np.asarray(source_axis, dtype=float)
    fp = np.asarray(target_axis, dtype=float)
    if (
        xp.ndim != 1
        or fp.ndim != 1
        or xp.size == 0
        or xp.size != fp.size
        or not np.all(np.isfinite(xp))
        or not np.all(np.isfinite(fp))
    ):
        return None, None
    if xp.size >= 2:
        d_xp = np.diff(xp)
        if not (np.all(d_xp > 0) or np.all(d_xp < 0)):
            return None, None
        if np.all(d_xp < 0):
            xp = xp[::-1]
            fp = fp[::-1]
    return xp, fp


def _extract_1d_coords_for_fit(
    original_input: ArrayOrDA,
    da_tr: xr.DataArray,
    coord_type: str,
    coords: Sequence[np.ndarray] | None,
    dim_y: str,
    dim_x: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Resolve the one-dimensional coordinate vectors used for model evaluation.

    Parameters
    ----------
    original_input : ArrayOrDA
        Original object passed to :func:`fit_multi_gaussian2d`.
    da_tr : xr.DataArray
        DataArray after transposing the fit plane to the trailing ``(y, x)`` axes.
    coord_type : str
        Coordinate-mode selector for DataArray inputs. Supported choices are
        ``"world"`` and ``"pixel"``.
    coords : Sequence[np.ndarray] | None
        For NumPy/Dask inputs only, optional explicit coordinate vectors supplied as
        ``(x1d, y1d)``.
    dim_y : str
        Name of the y dimension in ``da_tr``.
    dim_x : str
        Name of the x dimension in ``da_tr``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Tuple ``(x1d, y1d)`` of one-dimensional coordinate arrays.

    Notes
    -----
    DataArray inputs can use either pixel indices or their attached 1-D coordinate
    variables. NumPy/Dask inputs ignore ``coord_type`` and use ``coords`` when
    provided; otherwise they fall back to zero-based pixel indices. DataArray
    inputs requested in ``coord_type="world"`` mode also fall back to pixel-index
    coordinates when the fit dimensions do not have explicit 1-D coordinate
    variables attached.
    """
    ny, nx = int(da_tr.sizes[dim_y]), int(da_tr.sizes[dim_x])
    pixel_axes = np.arange(nx, dtype=float), np.arange(ny, dtype=float)

    if isinstance(original_input, xr.DataArray):
        ctype = (coord_type or "world").lower()
        if ctype not in ("world", "pixel"):
            raise ValueError(
                "coord_type must be 'world' or 'pixel' for DataArray inputs"
            )
        if ctype == "pixel" or not {dim_x, dim_y} <= set(da_tr.coords):
            return pixel_axes
        x1d = np.asarray(da_tr.coords[dim_x].values)
        y1d = np.asarray(da_tr.coords[dim_y].values)
        if x1d.shape != (nx,) or y1d.shape != (ny,):
            raise ValueError(
                "World coords must be 1-D and match the data shape along (y, x)."
            )  # pragma: no cover
        if (not _axis_is_valid(x1d)) or (not _axis_is_valid(y1d)):
            raise ValueError(
                "World coords must be strictly monotonic and finite along both axes."
            )
        return x1d.astype(float), y1d.astype(float)

    # NumPy/Dask input: coord_type is ignored; pick by presence of coords
    if coords is None:
        return pixel_axes
    if len(coords) != 2:
        raise ValueError("coords must be a tuple/list of (x1d, y1d).")
    x1d, y1d = (np.asarray(axis, dtype=float) for axis in coords)
    if x1d.shape != (nx,) or y1d.shape != (ny,):
        raise ValueError("coords must be 1-D arrays with lengths matching (nx, ny).")
    return x1d, y1d


def _prepare_pixel_center_interp(
    coord: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Prepare pixel-center and world-coordinate arrays for ``np.interp``.

    Parameters
    ----------
    coord : np.ndarray
        One-dimensional world-coordinate axis associated with zero-based pixel
        centers.

    Returns
    -------
    tuple[np.ndarray | None, np.ndarray | None]
        ``(idx, values)`` suitable for ``np.interp`` where ``idx`` is the
        ascending pixel-index axis and ``values`` are the paired world
        coordinates. Returns ``(None, None)`` when ``coord`` is not a finite,
        one-dimensional array whose size matches the synthetic pixel-index axis.

    Notes
    -----
    This helper always constructs an ascending synthetic pixel-index axis and
    pairs it with the provided world-coordinate values. It relies on
    :func:`_prepare_interp_pair` for the shared finiteness and shape checks
    needed before those arrays are passed to ``np.interp``. Non-monotonic
    coordinate values in ``coord`` are allowed; only the synthetic pixel-index
    axis is required to be strictly increasing for use with ``np.interp``.
    """
    idx = np.arange(np.asarray(coord).size, dtype=float)
    return _prepare_interp_pair(idx, coord)


def _map_elements(
    function: Callable, *arrays: xr.DataArray, n_outputs: int = 1, **kwargs: Any
) -> xr.DataArray | tuple[xr.DataArray, ...]:
    """
    Apply a NumPy function that works element by element to NumPy or Dask arrays.

    Parameters
    ----------
    function : Callable
        Function of the arrays. Its ``n_outputs`` results are float arrays with the
        broadcast shape of the inputs.
    *arrays : xr.DataArray
        Inputs of ``function``.
    n_outputs : int
        Number of results.
    **kwargs : Any
        Keyword arguments of ``function``.

    Returns
    -------
    xr.DataArray or tuple[xr.DataArray, ...]
        The results. They are lazy if an input is lazy.
    """
    return xr.apply_ufunc(
        function,
        *arrays,
        output_core_dims=[[]] * n_outputs,
        kwargs=kwargs,
        dask="parallelized",
        output_dtypes=[float] * n_outputs,
    )


def _interp_centers_world(ds: xr.Dataset, cx: np.ndarray, cy: np.ndarray) -> None:
    """
    Add world-coordinate center estimates by interpolating fitted pixel centers.

    Parameters
    ----------
    ds : xr.Dataset
        Result dataset with ``x0_pixel``, ``y0_pixel`` and their uncertainties;
        changed in place: ``x0_world``, ``y0_world`` and their uncertainties are
        added.
    cx : np.ndarray
        One-dimensional x-axis world coordinate values associated with pixel columns.
    cy : np.ndarray
        One-dimensional y-axis world coordinate values associated with pixel rows.

    Returns
    -------
    None

    Notes
    -----
    Ascending and descending coordinate axes are both supported. The uncertainty is
    multiplied by the local distance between the pixels of the axis.
    """
    for name, axis in (("x0", cx), ("y0", cy)):
        index, values = _prepare_pixel_center_interp(axis)
        center = ds[f"{name}_pixel"]
        ds[f"{name}_world"] = _map_elements(np.interp, center, xp=index, fp=values)
        step = np.abs(np.gradient(values))
        scale = _map_elements(np.interp, center, xp=index, fp=step)
        ds[f"{name}_world_err"] = scale * ds[f"{name}_pixel_err"]
        ds[f"{name}_world"].attrs["description"] = (
            f"Component center {name[0]} in world coordinates "
            "(interpolated from pixel index)."
        )
        ds[f"{name}_world_err"].attrs["description"] = (
            f"1-sigma uncertainty of {name}_world via local axis slope."
        )


def _add_variance_explained(ds: xr.Dataset) -> None:
    """
    Attach a descriptive metadata note to the variance-explained result variable.

    Parameters
    ----------
    ds : xr.Dataset
        Result dataset containing a ``variance_explained`` variable; changed in
        place: an expanded explanatory note is stored in
        ``ds["variance_explained"].attrs["note"]``.

    Returns
    -------
    None

    Notes
    -----
    This helper only annotates metadata; it does not recompute the metric.
    """
    ds["variance_explained"].attrs["note"] = (
        "R²-style fit quality for each 2-D image plane (y×x). "
        "Measures how much of the pixel-to-pixel variance is explained by the fitted model.\n\n"
        "Definitions (per plane): let Z be the data, \\hat{Z} the fitted model, "
        "and R = Z - \\hat{Z} the residuals.\n\n"
        "Explained variance fraction:\n"
        "    EVF = 1 - \\mathrm{Var}(R) \\/ \\mathrm{Var}(Z)\n"
        "Equivalently:\n"
        "    EVF = 1 - \\sum (R - \\bar{R})^2 \\/ \\sum (Z - \\bar{Z})^2\n\n"
        "Range: values near 1.0 indicate an excellent fit, values near 0.0 indicate "
        "little improvement over the raw plane variance, and negative values mean "
        "the residual variance exceeds the data variance. If the denominator is near "
        "zero (nearly flat plane), the metric is reported as NaN.\n\n"
        "Quick gut-check scale (per plane):\n"
        "  ≥0.9 — excellent; model captures most structure\n"
        "  0.6–0.9 — usable but imperfect\n"
        "  0.2–0.6 — poor to fair\n"
        "  ≈0.0 — little reduction in pixel-to-pixel variance\n"
        "  <0.0 — residuals are more variable than the input plane\n\n"
        "For example, a value of 0.2 might indicate:\n"
        "  • Source shape not well modeled by the chosen number of 2-D Gaussians\n"
        "  • Centers/widths/angle off (bad seeds or tight bounds)\n"
        "  • Coordinates/scales mismatched (pixel vs world, anisotropic scaling)\n"
        "  • Additional structure present (neighbors, wings, gradients)\n\n"
        "For low values, some additional ideas:\n"
        "  • Inspect residuals — should look noise-like if the model is right\n"
        "  • Loosen/improve seeds or bounds; try adding a component\n"
        "  • Check whether the shared offset/background is appropriate\n"
        "  • Verify frame/scale (pixel vs world, local pixel size)\n"
        "  • If noise is high, a low value can be expected — consider SNR or weighting in the fit"
    )


def _build_call(param: Mapping[str, Any]) -> str:
    """
    Build a compact string representation of the user call for result metadata.

    Parameters
    ----------
    param : Mapping[str, Any]
        Arguments of :func:`fit_multi_gaussian2d`, summarized with
        :func:`_summarize_metadata_value`.

    Returns
    -------
    str
        Call string with the arguments that differ from their default values.
    """
    signature = inspect.signature(fit_multi_gaussian2d).parameters
    arguments = ", ".join(
        f"{name}={_summarize_metadata_value(value)}"
        for name, value in param.items()
        if value != signature[name].default
    )
    return f"fit_multi_gaussian2d({arguments})"


def _add_angle_attrs(ds: xr.Dataset, conv: str) -> None:
    """
    Add the convention, the frame and the unit to the angle variables of a result.

    Parameters
    ----------
    ds : xr.Dataset
        Result dataset containing the theta variables produced by the fitter;
        changed in place: the angle metadata is populated.
    conv : str
        Convention of ``theta_pixel`` and ``theta_world``: ``"math"`` or ``"pa"``.
    """
    for frame in ("pixel", "world"):
        for suffix, convention in (("", conv), ("_math", "math"), ("_pa", "pa")):
            for name in (f"theta_{frame}{suffix}", f"theta_{frame}{suffix}_err"):
                if name in ds:
                    ds[name].attrs.update(
                        convention=convention, frame=frame, units="rad"
                    )


@dataclass
class _FitExecutionContext:
    """
    Bundle the geometric and dimensional context for one public fit invocation.

    Parameters
    ----------
    da_in : xr.DataArray
        Normalized input as a DataArray before any transposition.
    da_tr : xr.DataArray
        DataArray with the fit plane moved to trailing ``(y, x)`` order.
    dim_x : str
        Name of the x dimension used by the fit plane.
    dim_y : str
        Name of the y dimension used by the fit plane.
    coord_x : np.ndarray | None
        Attached x-axis coordinate values from ``da_tr`` when present.
    coord_y : np.ndarray | None
        Attached y-axis coordinate values from ``da_tr`` when present.
    has_explicit_public_coords : bool
        Whether the original public input carried explicit coordinates on both fit
        axes, as opposed to synthetic wrapper coordinates added for raw arrays.
    is_left_handed : bool
        Whether the two axes form a left-handed image frame.

    Notes
    -----
    The public fitter repeatedly needs the same dimensional bookkeeping and axis
    handedness. Grouping those values in one structure keeps the orchestration
    logic short and avoids recomputing subtle frame information.
    """

    da_in: xr.DataArray
    da_tr: xr.DataArray
    dim_x: str
    dim_y: str
    coord_x: np.ndarray | None
    coord_y: np.ndarray | None
    has_explicit_public_coords: bool
    is_left_handed: bool

    @property
    def has_attached_world_axes(self) -> bool:
        """Whether the public input has coordinates from which world values follow."""
        return (
            self.has_explicit_public_coords
            and _axis_is_valid(self.coord_x)
            and _axis_is_valid(self.coord_y)
        )


def _build_fit_execution_context(
    data: ArrayOrDA,
    dims: Sequence[str | int] | None,
    unlabeled_axis_order: str | None = None,
) -> _FitExecutionContext:
    """
    Normalize the public input into a stable fit-plane context.

    Parameters
    ----------
    data : ArrayOrDA
        Input accepted by :func:`fit_multi_gaussian2d`.
    dims : Sequence[str | int] | None
        Optional dimension specifier for the fit plane. Supported choices are
        explicit dimension names or integer dimension indices.
    unlabeled_axis_order : {"yx", "xy"} | None, optional
        Semantic axis-order contract for unlabeled NumPy/Dask inputs when
        ``dims`` is omitted. This is ignored for labeled ``xarray`` inputs.

    Returns
    -------
    _FitExecutionContext
        Context object containing the normalized DataArray, the transposed fit
        view, and handedness metadata derived from the fit axes.

    Notes
    -----
    The fitter operates internally on trailing ``(y, x)`` axes regardless of the
    original input ordering. Axis-orientation signs are derived from any attached
    1-D coordinate vectors and default conservatively when coordinates are absent.
    The returned context also records whether those coordinates came explicitly from
    the public input, which matters when deciding whether duplicate world-frame
    outputs should still be published.
    """
    unlabeled_input = not isinstance(data, xr.DataArray)
    da_in = _ensure_dataarray(data)
    dim_x, dim_y = _resolve_dims(
        da_in,
        dims,
        unlabeled_input=unlabeled_input,
        unlabeled_axis_order=unlabeled_axis_order,
    )
    # Normalize to trailing (y, x) because image planes are stored in row/column
    # memory order internally even though the public fit-plane API is (x, y).
    da_tr = da_in.transpose(..., dim_y, dim_x)
    coord_x, coord_y = (
        np.asarray(da_tr.coords[dim].values, dtype=float)
        if dim in da_tr.coords
        else None
        for dim in (dim_x, dim_y)
    )
    return _FitExecutionContext(
        da_in=da_in,
        da_tr=da_tr,
        dim_x=dim_x,
        dim_y=dim_y,
        coord_x=coord_x,
        coord_y=coord_y,
        has_explicit_public_coords=(
            not unlabeled_input and coord_x is not None and coord_y is not None
        ),
        is_left_handed=_axis_sign(coord_x) * _axis_sign(coord_y) < 0.0,
    )


def _warn_if_suboptimal_dask_chunking(context: _FitExecutionContext) -> None:
    """
    Warn when a Dask-backed input is chunked across the fit-plane dimensions.

    Parameters
    ----------
    context : _FitExecutionContext
        Prepared fit context for the current invocation.

    Notes
    -----
    Plane-wise fitting works best when each fit plane is available as a single
    chunk along the two core fit dimensions. Chunking across those axes can add
    scheduler overhead and interfere with the intended outer-dimension
    parallelization strategy.
    """
    chunksizes = getattr(context.da_in, "chunksizes", None)
    if not chunksizes:
        return

    split_fit_dims = [
        dim
        for dim in (context.dim_x, context.dim_y)
        if dim in chunksizes and len(chunksizes[dim]) > 1
    ]
    if not split_fit_dims:
        return

    suggested_chunks = {context.dim_x: -1, context.dim_y: -1}
    warnings.warn(
        "Dask-backed input is chunked across the fit-plane dimension(s) "
        f"{split_fit_dims!r}. This fitter generally performs best when each full "
        f"plane is contained in a single chunk along {context.dim_x!r} and "
        f"{context.dim_y!r}. Consider rechunking before the fit, for example "
        f"`data = data.chunk({suggested_chunks!r})`, while choosing outer-dimension "
        "chunks separately for stack-level parallelism.",
        RuntimeWarning,
        stacklevel=3,
    )


def _resolve_fit_mask(
    mask: MaskSpec | None,
    da_tr: xr.DataArray,
    dim_y: str,
    dim_x: str,
    *,
    raw_plane_dims: Sequence[str] | None = None,
    mask_source: Any | None = None,
) -> xr.DataArray:
    """
    Normalize the public mask argument into a boolean DataArray aligned to the fit grid.

    Parameters
    ----------
    mask : numpy.ndarray | dask.array.Array | xarray.DataArray | str | pathlib.Path | None
        Mask-like object accepted by :func:`fit_multi_gaussian2d`. Supported
        choices are ``None``, a NumPy array, a Dask array, an xarray.DataArray,
        a named-mask / CRTF string, or a CRTF file path.
    da_tr : xr.DataArray
        Transposed fit view whose trailing axes are ``(y, x)``.
    dim_y : str
        Name of the y dimension for the fit plane.
    dim_x : str
        Name of the x dimension for the fit plane.
    raw_plane_dims : Sequence[str] | None, optional
        Original public plane-dimension order for an accompanying unlabeled raw
        2-D mask. When provided, a plain 2-D mask is first labeled with this
        public x/y order so xarray can apply the same alignment/transposition that
        was already used to normalize the raw data into ``da_tr``.
    mask_source : any, optional
        Mapping or Dataset used to resolve exact string mask names and named-mask
        expressions before CRTF text parsing.

    Returns
    -------
    xr.DataArray
        Boolean mask broadcast and aligned to ``da_tr``.

    Notes
    -----
    String masks are resolved through the image-selection helper. Plain arrays are
    wrapped with either the fit-plane dims or the full data dims depending on
    their rank before xarray alignment handles broadcasting. The fitter always
    consumes trailing ``(y, x)`` planes internally, but raw unlabeled masks must
    first be labeled in the same public plane order as the raw data so they
    undergo the same semantic x/y-to-row/column conversion during alignment.
    """
    if mask is None:
        return xr.ones_like(da_tr, dtype=bool)

    if isinstance(mask, str | Path):
        if mask_source is None:
            mda = _select_mask(da_tr, mask)
        else:
            mda = _select_mask(da_tr, mask, mask_source=mask_source)
        if isinstance(mda, xr.Dataset):
            if "mask" not in mda:
                raise TypeError(
                    "selection.select_mask returned a Dataset without a 'mask' variable"
                )
            mda = mda["mask"]
        if isinstance(mda, np.ndarray):
            # String masks are resolved against da_tr, which already uses the
            # fitter's internal trailing (y, x) storage order. If the selection
            # helper hands us back a bare ndarray, its axes therefore already
            # match row/column order and can be labeled directly as (y, x).
            mda = xr.DataArray(
                mda, dims=[dim_y, dim_x] if mda.ndim == 2 else da_tr.dims
            )
        if not isinstance(mda, xr.DataArray):
            raise TypeError("selection.select_mask returned unsupported mask type")
    elif isinstance(mask, xr.DataArray):
        mda = mask
    elif getattr(mask, "ndim", None) == 2:
        # A plain 2-D mask of raw input data has the public plane order of that data:
        # with these labels, the alignment below applies the same transpose to (y, x)
        # that made da_tr. A plain mask of a DataArray is in row/column order.
        mda = xr.DataArray(mask, dims=raw_plane_dims or (dim_y, dim_x))
    else:
        mda = xr.DataArray(mask, dims=da_tr.dims)

    mda = mda.astype(bool)
    mda, _ = xr.align(mda, da_tr, join="right")
    return mda


def _width_bounds_to_sigma(bounds: Bounds, n: int) -> Bounds:
    """
    Check the public bounds and convert the FWHM bounds into sigma bounds.

    Parameters
    ----------
    bounds : dict | None
        Bounds mapping accepted by :func:`fit_multi_gaussian2d`.
    n : int
        Number of Gaussian components.

    Returns
    -------
    dict | None
        Bounds with ``"sigma_x"`` and ``"sigma_y"`` in the place of ``"fwhm_major"``
        and ``"fwhm_minor"``.

    Notes
    -----
    The two FWHM bounds must be given together, and the major interval of a component
    must not be below its minor interval. Bounds of ``theta`` are refused because the
    optimizer does not parameterize the major-axis angle directly.
    """
    if bounds is None:
        return None
    if ("fwhm_major" in bounds) != ("fwhm_minor" in bounds):
        raise ValueError(
            "bounds for 'fwhm_major' and 'fwhm_minor' must be provided together."
        )
    if "theta" in bounds:
        raise ValueError(
            "public bounds for 'theta' are not supported with the current width parameterization."
        )
    if "fwhm_major" not in bounds:
        return bounds

    major, minor = (
        np.asarray(bounds[name], dtype=float) for name in ("fwhm_major", "fwhm_minor")
    )
    for limits in (major, minor):
        if limits.shape not in ((2,), (n, 2)):
            raise ValueError(
                "paired 'fwhm_major'/'fwhm_minor' bounds must each have shape "
                f"(2,), or ({n}, 2) when specified per component; "
                f"got shape {limits.shape}."
            )
    pairs = zip(
        np.broadcast_to(major, (n, 2)).tolist(),
        np.broadcast_to(minor, (n, 2)).tolist(),
        strict=True,
    )
    for i, ((major_lo, major_hi), (minor_lo, minor_hi)) in enumerate(pairs):
        if major_lo < minor_lo or major_hi < minor_hi:
            raise ValueError(
                "paired principal-axis bounds must satisfy "
                f"fwhm_major_lo >= fwhm_minor_lo and fwhm_major_hi >= fwhm_minor_hi "
                f"for each component; component {i} received "
                f"major=({major_lo}, {major_hi}) and minor=({minor_lo}, {minor_hi})."
            )

    def _to_sigma(limits: np.ndarray) -> tuple | list[tuple]:
        sigma = _sigma_from_fwhm(limits).tolist()
        return tuple(sigma) if limits.ndim == 1 else [tuple(pair) for pair in sigma]

    other = {k: v for k, v in bounds.items() if k not in ("fwhm_major", "fwhm_minor")}
    return {**other, "sigma_x": _to_sigma(major), "sigma_y": _to_sigma(minor)}


def _prepare_fit_configuration(
    initial_guesses: InitialGuesses,
    bounds: Bounds,
    initial_is_fwhm: bool,
    angle: str,
    n_components: int,
    is_left_handed: bool,
) -> tuple[dict[str, Any] | None, Bounds, bool]:
    """
    Prepare user-supplied configuration into the optimizer's native representation.

    Parameters
    ----------
    initial_guesses : np.ndarray | Sequence[dict] | dict | None
        Initial-guess specification accepted by :func:`fit_multi_gaussian2d`.
    bounds : dict | None
        Bounds mapping accepted by :func:`fit_multi_gaussian2d`.
    initial_is_fwhm : bool
        Whether array-form width guesses should be interpreted as FWHM and converted
        to sigma before optimization.
    angle : str
        Public angle convention selector. Supported choices are ``"math"``,
        ``"pa"``, and ``"auto"``. Matching is case-insensitive.
    n_components : int
        Number of Gaussian components.
    is_left_handed : bool
        Whether the fit plane is left-handed.

    Returns
    -------
    tuple
        ``(init_for_fit, bounds_for_fit, want_pa)`` where ``init_for_fit`` and
        ``bounds_for_fit`` are ready for the low-level fitter and ``want_pa``
        records whether public angle reporting should use the PA convention.

    Notes
    -----
    The optimizer gets the widths as sigma and the angles in the internal math
    convention.
    """
    angle_normalized = str(angle).lower()
    if angle_normalized not in {"math", "pa", "auto"}:
        raise ValueError(
            f"Unsupported angle value {angle!r}. Supported values are "
            "{'math', 'pa', 'auto'}."
        )
    want_pa = (angle_normalized == "pa") or (
        angle_normalized == "auto" and is_left_handed
    )
    init_for_fit = None
    if initial_guesses is not None:
        offset, components = _parse_initial_guesses(
            initial_guesses,
            n_components,
            widths_are_fwhm=initial_is_fwhm,
            theta_is_pa=want_pa,
        )
        init_for_fit = {"components": components}
        if offset is not None:
            init_for_fit["offset"] = offset
    return init_for_fit, _width_bounds_to_sigma(bounds, n_components), want_pa


def _resolve_fit_coordinate_axes(
    original_input: ArrayOrDA,
    context: _FitExecutionContext,
    coord_type: str,
    coords: Sequence[np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Resolve the coordinate vectors that define the optimizer's working frame.

    Parameters
    ----------
    original_input : ArrayOrDA
        Original public input passed to :func:`fit_multi_gaussian2d`.
    context : _FitExecutionContext
        Prepared fit context containing the transposed fit plane and dim names.
    coord_type : str
        DataArray coordinate selection mode. Supported choices are ``"world"``
        and ``"pixel"``.
    coords : Sequence[np.ndarray] | None
        Optional ``(x1d, y1d)`` coordinate vectors for NumPy/Dask inputs.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, bool]
        ``(x1d, y1d, world_mode)`` where ``world_mode`` indicates whether the
        optimizer is operating in the explicitly requested or supplied world frame.

    Notes
    -----
    ``world_mode`` is semantic rather than purely numeric. Explicitly attached
    DataArray coordinates requested via ``coord_type="world"`` and explicit
    ``coords=(x1d, y1d)`` supplied for raw arrays both count as world-coordinate
    fits even when those world values numerically equal zero-based pixel indices.
    """
    x1d, y1d = _extract_1d_coords_for_fit(
        original_input,
        context.da_tr,
        coord_type,
        coords,
        context.dim_y,
        context.dim_x,
    )
    if isinstance(original_input, xr.DataArray):
        world_mode = (
            coord_type or "world"
        ).lower() == "world" and context.has_attached_world_axes
    else:
        world_mode = coords is not None
    return x1d, y1d, world_mode


def _run_fit_apply_ufunc(
    context: _FitExecutionContext,
    mask_da: xr.DataArray,
    x1d: np.ndarray,
    y1d: np.ndarray,
    n_components: int,
    min_threshold: Number | None,
    max_threshold: Number | None,
    init_for_fit: InitialGuesses,
    bounds_for_fit: Bounds,
    max_nfev: int,
    planes: Sequence[str],
) -> tuple[xr.DataArray, ...]:
    """
    Execute the vectorized plane-by-plane Gaussian fit on the prepared coordinate grid.

    Parameters
    ----------
    context : _FitExecutionContext
        Prepared fit context containing dims and the transposed fit plane.
    mask_da : xr.DataArray
        Boolean mask aligned to ``context.da_tr``.
    x1d : np.ndarray
        One-dimensional x-axis coordinates used by the optimizer.
    y1d : np.ndarray
        One-dimensional y-axis coordinates used by the optimizer.
    n_components : int
        Number of Gaussian components.
    min_threshold : Number | None
        Inclusive lower data threshold.
    max_threshold : Number | None
        Inclusive upper data threshold.
    init_for_fit : np.ndarray | Sequence[dict] | dict | None
        Initial guesses already converted into optimizer-native units.
    bounds_for_fit : dict | None
        Bounds already converted into optimizer-native units.
    max_nfev : int
        Maximum optimizer evaluations.
    planes : Sequence[str]
        Image planes to return, from ``"residual"`` and ``"model"``.

    Returns
    -------
    tuple
        The outputs of :func:`_multi_fit_plane_wrapper` for all planes.

    Notes
    -----
    This helper isolates the ``xarray.apply_ufunc`` signature and output-layout
    bookkeeping from the public API so that the orchestration code reads as a
    sequence of conceptual steps instead of a large gufunc configuration block.
    """
    # The fitter returns the image planes in its (y, x) order.
    plane_dims = [context.dim_y, context.dim_x]
    return xr.apply_ufunc(
        _multi_fit_plane_wrapper,
        context.da_tr,
        mask_da,
        xr.DataArray(x1d, dims=[context.dim_x]),
        xr.DataArray(y1d, dims=[context.dim_y]),
        input_core_dims=[plane_dims, plane_dims, [context.dim_x], [context.dim_y]],
        output_core_dims=[["component"]] * 12 + [[]] * 4 + [plane_dims] * len(planes),
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float] * 14 + [bool, float] + [float] * len(planes),
        dask_gufunc_kwargs={"output_sizes": {"component": n_components}},
        kwargs=dict(
            n_components=n_components,
            min_threshold=min_threshold,
            max_threshold=max_threshold,
            initial_guesses=init_for_fit,
            bounds=bounds_for_fit,
            max_nfev=max_nfev,
            planes=planes,
        ),
    )


def _canonicalize_fit_outputs(
    results: Sequence[xr.DataArray], planes: Sequence[str]
) -> dict[str, xr.DataArray]:
    """
    Canonicalize raw fitter outputs into a consistent major-axis representation.

    Parameters
    ----------
    results : tuple
        Raw tuple returned by the vectorized plane-fitting helper.
    planes : Sequence[str]
        Names of the image planes at the end of ``results``.

    Returns
    -------
    dict[str, xr.DataArray]
        ``amplitude``, ``x0``, ``y0``, ``sigma_major``, ``sigma_minor``, ``theta`` and
        ``offset`` in the frame of the fit, each with its ``*_err``; ``success``,
        ``variance_explained`` and the ``planes``.

    Notes
    -----
    ``theta`` is the angle of the major axis in the math convention, in
    ``[-pi/2, pi/2)``.
    """
    amp, x0, y0, sx, sy, th, amp_e, x0_e, y0_e, sx_e, sy_e, th_e, *others = results
    offset, offset_e, success, variance_explained, *images = others
    is_major_sx = sx >= sy
    theta = xr.where(is_major_sx, th, th + np.pi / 2)
    return {
        "amplitude": amp,
        "amplitude_err": amp_e,
        "x0": x0,
        "x0_err": x0_e,
        "y0": y0,
        "y0_err": y0_e,
        "sigma_major": xr.where(is_major_sx, sx, sy),
        "sigma_major_err": xr.where(is_major_sx, sx_e, sy_e),
        "sigma_minor": xr.where(is_major_sx, sy, sx),
        "sigma_minor_err": xr.where(is_major_sx, sy_e, sx_e),
        "theta": _wrap_axis_angle(theta),
        "theta_err": th_e,
        "offset": offset,
        "offset_err": offset_e,
        "success": success,
        "variance_explained": variance_explained,
        **dict(zip(planes, images, strict=True)),
    }


# The parameters that describe the shape of a component, in the order of
# _scale_shape_with_errors.
_SHAPE_NAMES = (
    "sigma_major",
    "sigma_minor",
    "theta",
    "sigma_major_err",
    "sigma_minor_err",
    "theta_err",
)


def _scale_shape_with_errors(
    sigma_major: np.ndarray,
    sigma_minor: np.ndarray,
    theta: np.ndarray,
    sigma_major_err: np.ndarray,
    sigma_minor_err: np.ndarray,
    theta_err: np.ndarray,
    scale_x: np.ndarray,
    scale_y: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """
    Convert component shapes and their uncertainties to other axis units.

    Parameters
    ----------
    sigma_major, sigma_minor, theta : np.ndarray
        Shape of each component, with ``theta`` in the math convention.
    sigma_major_err, sigma_minor_err, theta_err : np.ndarray
        One-sigma uncertainties of the shape.
    scale_x, scale_y : np.ndarray
        New units per old unit at each component.

    Returns
    -------
    tuple[np.ndarray, ...]
        The six values of the shape in the new units, in the same order.

    Notes
    -----
    The derivatives are finite differences. The uncertainty of a new width comes from
    the two old widths, the uncertainty of the new angle from the old angle.
    """
    shape = (sigma_major, sigma_minor, theta)
    steps = (1e-3 * sigma_major, 1e-3 * sigma_minor, 1e-3)

    def _derivative(i: int) -> np.ndarray:
        """Return the derivative of the new shape with respect to old parameter i."""
        step = steps[i]
        above, below = (
            np.stack(
                scale_gaussian(
                    *shape[:i], shape[i] + change, *shape[i + 1 :], scale_x, scale_y
                )
            )
            for change in (step, -step)
        )
        difference = above - below
        difference[2] = _wrap_axis_angle(difference[2])
        return difference / (2.0 * step)

    new_major_err, new_minor_err = np.hypot(
        _derivative(0)[:2] * sigma_major_err, _derivative(1)[:2] * sigma_minor_err
    )
    new_theta_err = np.abs(_derivative(2)[2]) * theta_err
    return (
        *scale_gaussian(*shape, scale_x, scale_y),
        new_major_err,
        new_minor_err,
        new_theta_err,
    )


def _local_pixel_scale(axis: np.ndarray, center_pixel: xr.DataArray) -> xr.DataArray:
    """Return the world units per pixel of ``axis`` at the pixel nearest to each center."""

    def _step_at(center: np.ndarray, step: np.ndarray) -> np.ndarray:
        # A failed fit has the center NaN; its results stay NaN for each step.
        nearest = np.nan_to_num(np.rint(center)).astype(int)
        return np.take(step, nearest, mode="clip")

    return _map_elements(_step_at, center_pixel, step=np.gradient(axis))


def _shape_variables(
    frame: str, shape: Mapping[str, xr.DataArray], want_pa: bool
) -> dict[str, xr.DataArray]:
    """
    Name the published shape variables of one coordinate frame.

    Parameters
    ----------
    frame : str
        ``"pixel"`` or ``"world"``.
    shape : Mapping[str, xr.DataArray]
        The parameters of ``_SHAPE_NAMES`` in this frame.
    want_pa : bool
        Whether ``theta_<frame>`` uses the PA convention.

    Returns
    -------
    dict[str, xr.DataArray]
        The widths as sigma and FWHM and the angle in each convention, each with its
        uncertainty.
    """
    theta_math = shape["theta"]
    theta_pa = _map_elements(_theta_math_to_pa, theta_math)
    variables = {}
    for axis in ("major", "minor"):
        for suffix in ("", "_err"):
            sigma = shape[f"sigma_{axis}{suffix}"]
            variables[f"sigma_{axis}_{frame}{suffix}"] = sigma
            variables[f"fwhm_{axis}_{frame}{suffix}"] = sigma * _SIG2FWHM
    for suffix, theta in (
        ("", theta_pa if want_pa else theta_math),
        ("_math", theta_math),
        ("_pa", theta_pa),
    ):
        variables[f"theta_{frame}{suffix}"] = theta
        variables[f"theta_{frame}{suffix}_err"] = shape["theta_err"]
    return variables


def _build_published_parameter_dataset(
    fit: dict[str, xr.DataArray],
    context: _FitExecutionContext,
    x1d: np.ndarray,
    y1d: np.ndarray,
    world_mode: bool,
    want_pa: bool,
) -> xr.Dataset:
    """
    Build the published result dataset in both pixel and world parameter views.

    Parameters
    ----------
    fit : dict[str, xr.DataArray]
        Canonicalized fit outputs produced by :func:`_canonicalize_fit_outputs`.
    context : _FitExecutionContext
        Prepared fit context containing dim names and axis metadata.
    x1d : np.ndarray
        One-dimensional x-axis coordinates used by the optimizer.
    y1d : np.ndarray
        One-dimensional y-axis coordinates used by the optimizer.
    world_mode : bool
        Whether the optimizer ran natively in world coordinates.
    want_pa : bool
        Whether the public-facing angle aliases should use the PA convention.

    Returns
    -------
    xr.Dataset
        Dataset containing mirrored pixel-space and world-space component
        parameters together with fit diagnostics.

    Notes
    -----
    This helper centralizes the most mathematically dense part of the public API:
    converting native fit outputs into the alternate coordinate frame while
    propagating center, width, and angle uncertainties through local axis scales.
    World-frame widths and angles are published whenever the public input carried
    usable explicit fit-axis coordinates, or when the optimizer ran natively in
    world coordinates from explicit raw-array coordinate vectors.
    """
    native_shape = {name: fit[name] for name in _SHAPE_NAMES}

    def _scaled_shape(scale_x: xr.DataArray, scale_y: xr.DataArray) -> dict:
        values = _map_elements(
            _scale_shape_with_errors,
            *native_shape.values(),
            scale_x,
            scale_y,
            n_outputs=len(_SHAPE_NAMES),
        )
        return dict(zip(_SHAPE_NAMES, values, strict=True))

    centers = {}
    if world_mode:
        scales = []
        for name, axis in (("x0", x1d), ("y0", y1d)):
            # The world axes may ascend or descend, but np.interp requires an
            # increasing source axis.
            source, index = _prepare_interp_pair(axis, np.arange(axis.size))
            if source is None:
                raise ValueError(
                    "world_mode requires strictly monotonic finite coordinate axes "
                    "for world-to-pixel center interpolation."
                )
            center = _map_elements(np.interp, fit[name], xp=source, fp=index)
            scale = _local_pixel_scale(axis, center)
            centers[f"{name}_pixel"] = center
            centers[f"{name}_pixel_err"] = fit[f"{name}_err"] / np.abs(scale)
            scales.append(scale)
        shapes = {
            "pixel": _scaled_shape(*(1.0 / scale for scale in scales)),
            "world": native_shape,
        }
    else:
        for name in ("x0", "y0"):
            centers[f"{name}_pixel"] = fit[name]
            centers[f"{name}_pixel_err"] = fit[f"{name}_err"]
        shapes = {"pixel": native_shape}
        if context.has_attached_world_axes:
            shapes["world"] = _scaled_shape(
                _local_pixel_scale(context.coord_x, fit["x0"]),
                _local_pixel_scale(context.coord_y, fit["y0"]),
            )

    data_vars = {
        "amplitude": fit["amplitude"],
        "amplitude_err": fit["amplitude_err"],
        "peak": fit["amplitude"] + fit["offset"],
        "peak_err": np.hypot(fit["amplitude_err"], fit["offset_err"]),
        **centers,
        "offset": fit["offset"],
        "offset_err": fit["offset_err"],
        "success": fit["success"],
        "variance_explained": fit["variance_explained"],
    }
    for frame, shape in shapes.items():
        data_vars.update(_shape_variables(frame, shape, want_pa))
    ds = xr.Dataset(data_vars=data_vars)
    conv = "pa" if want_pa else "math"
    ds.attrs["axes_handedness"] = "left" if context.is_left_handed else "right"
    ds.attrs["theta_convention"] = conv
    _add_angle_attrs(ds, conv)
    return ds


def _attach_optional_plane_outputs(
    ds: xr.Dataset,
    fit: dict[str, xr.DataArray],
    context: _FitExecutionContext,
    planes: Sequence[str],
) -> None:
    """
    Attach optional model and residual planes using the public axis ordering.

    Parameters
    ----------
    ds : xr.Dataset
        Result dataset under construction; changed in place: the requested
        image-plane outputs are added.
    fit : dict[str, xr.DataArray]
        Canonicalized fit outputs containing the ``planes``.
    context : _FitExecutionContext
        Prepared fit context containing public x/y dimension names.
    planes : Sequence[str]
        Requested image planes, from ``"residual"`` and ``"model"``.

    Returns
    -------
    None

    Notes
    -----
    The low-level fitter works on trailing ``(y, x)`` axes. Public result planes are
    transposed back to ``(..., x, y)`` so their named dimensions remain consistent
    with the rest of the dataset.
    """
    for name in planes:
        ds[name] = fit[name].transpose(..., context.dim_x, context.dim_y)


def _attach_world_center_outputs(
    ds: xr.Dataset,
    fit: dict[str, xr.DataArray],
    context: _FitExecutionContext,
    world_mode: bool,
) -> None:
    """
    Publish component-center coordinates in world units when axis metadata permit it.

    Parameters
    ----------
    ds : xr.Dataset
        Result dataset under construction; changed in place: the
        ``x0_world``/``y0_world`` variables are added when possible.
    fit : dict[str, xr.DataArray]
        Canonicalized fit outputs containing native center parameters.
    context : _FitExecutionContext
        Prepared fit context with any attached coordinate axes.
    world_mode : bool
        Whether the optimizer ran natively in world coordinates.

    Returns
    -------
    None

    Notes
    -----
    If the fit was already performed in world coordinates, the world-center outputs
    are direct aliases of the native fit parameters. Otherwise they are interpolated
    from the pixel centers using any explicit attached 1-D fit-axis coordinates from
    the public input, even when those coordinates numerically equal pixel indices.
    """
    if world_mode:
        for name in ("x0", "y0"):
            ds[f"{name}_world"] = fit[name]
            ds[f"{name}_world_err"] = fit[f"{name}_err"]
            ds[f"{name}_world"].attrs["description"] = (
                f"Component center {name[0]} in world coordinates."
            )
            ds[f"{name}_world_err"].attrs["description"] = (
                f"1-sigma uncertainty of {name}_world."
            )
    elif context.has_attached_world_axes:
        _interp_centers_world(ds, context.coord_x, context.coord_y)


def _summarize_metadata_value(v, maxlen: int = 120):
    """
    Create a compact metadata-safe representation of a runtime argument value.

    Parameters
    ----------
    v : Any
        Runtime value to summarize.
    maxlen : int
        Maximum representation length for generic objects.

    Returns
    -------
    Any
        Lightweight summary suitable for storing in ``Dataset.attrs``.

    Notes
    -----
    Arrays and DataArrays are summarized by type and shape to avoid bloating
    metadata. Simple scalars are preserved directly so call metadata stays readable.
    """
    if v is None:
        return None
    if isinstance(v, float | int | bool | str):
        return v
    if isinstance(v, dict):
        out = {}
        for k, vv in list(v.items())[:50]:
            out[k] = _summarize_metadata_value(vv, maxlen // 2)
        return out
    if isinstance(v, list | tuple):
        return [_summarize_metadata_value(x, maxlen // 2) for x in list(v)[:50]]
    try:
        shape = tuple(getattr(v, "shape", ()))
        return f"<{type(v).__name__} shape={shape}>"
    except Exception:
        s = repr(v)
        return s if len(s) <= maxlen else (s[: maxlen - 3] + "...")


def _attach_fit_invocation_metadata(
    ds: xr.Dataset,
    *,
    n_components: int,
    dims: Sequence[str | int] | None,
    min_threshold: Number | None,
    max_threshold: Number | None,
    initial_guesses,
    bounds,
    initial_is_fwhm: bool,
    max_nfev: int,
    return_model: bool,
    return_residual: bool,
    angle: str,
    coord_type: str,
    unlabeled_axis_order: str | None,
    coords,
    world_mode: bool,
) -> None:
    """
    Attach call provenance and package metadata to the fit result dataset.

    Parameters
    ----------
    ds : xr.Dataset
        Result dataset under construction; changed in place: the provenance and
        package metadata are stored in its attrs.
    n_components : int
        Number of Gaussian components used in the fit.
    dims : Sequence[str | int] | None
        Public fit-plane specification.
    min_threshold : Number | None
        Inclusive lower data threshold.
    max_threshold : Number | None
        Inclusive upper data threshold.
    initial_guesses : Any
        Original initial-guesses argument supplied by the caller.
    bounds : Any
        Original bounds argument supplied by the caller.
    initial_is_fwhm : bool
        Whether array-form width guesses were interpreted as FWHM.
    max_nfev : int
        Maximum optimizer evaluations.
    return_model : bool
        Whether model planes were requested.
    return_residual : bool
        Whether residual planes were requested.
    angle : str
        Public angle-convention selector.
    coord_type : str
        Public coordinate-frame selector.
    unlabeled_axis_order : {"yx", "xy"} | None
        Semantic axis-order contract for unlabeled NumPy/Dask inputs, or
        ``None`` when the caller supplied labeled data or otherwise did not
        need to resolve unlabeled raw-array axis order.
    coords : Any
        Optional NumPy/Dask coordinate vectors.
    world_mode : bool
        Whether the optimizer ran natively in world coordinates.

    Returns
    -------
    None

    Notes
    -----
    The stored parameter payload intentionally excludes the raw image data and
    summarizes complex objects compactly so that metadata stay readable.
    """
    from importlib import metadata

    param = dict(
        n_components=n_components,
        dims=(list(dims) if dims is not None else None),
        min_threshold=min_threshold,
        max_threshold=max_threshold,
        initial_guesses=_summarize_metadata_value(initial_guesses),
        bounds=_summarize_metadata_value(bounds),
        initial_is_fwhm=bool(initial_is_fwhm),
        max_nfev=int(max_nfev),
        return_model=bool(return_model),
        return_residual=bool(return_residual),
        angle=str(angle),
        coord_type=str(coord_type),
        unlabeled_axis_order=(
            None if unlabeled_axis_order is None else str(unlabeled_axis_order)
        ),
        coords=_summarize_metadata_value(coords),
    )
    pkg = "astroviper"
    try:
        ver = metadata.version(pkg)
    except Exception:
        import astroviper

        ver = getattr(astroviper, "__version__", "unknown")

    ds.attrs["call"] = _build_call(param)
    ds.attrs["param"] = param
    ds.attrs["package"] = pkg
    ds.attrs["version"] = ver
    ds.attrs["fit_native_frame"] = "world" if world_mode else "pixel"


def _apply_fit_variable_docs(ds: xr.Dataset) -> None:
    """
    Attach self-documenting descriptions and units to published fit variables.

    Parameters
    ----------
    ds : xr.Dataset
        Result dataset returned by :func:`fit_multi_gaussian2d`; changed in
        place: the variable descriptions are populated.

    Returns
    -------
    None

    Notes
    -----
    These descriptions are intentionally verbose because the result dataset is part
    of the user-facing API and should remain understandable when inspected without
    opening the source code.
    """
    dv_docs = {
        "x0_pixel": "Gaussian center x-coordinate in pixel indices (0-based), derived from world coords if necessary.",
        "y0_pixel": "Gaussian center y-coordinate in pixel indices (0-based), derived from world coords if necessary.",
        "x0_pixel_err": "1σ uncertainty of x0_pixel (native if pixel fit; world fit propagated via local pixel scale).",
        "y0_pixel_err": "1σ uncertainty of y0_pixel (native if pixel fit; world fit propagated via local pixel scale).",
        "x0_world": "Component center x in world coordinates (if available).",
        "y0_world": "Component center y in world coordinates (if available).",
        "x0_world_err": "1σ uncertainty of x0_world (direct if world fit; else via interpolation/pixel-scale propagation).",
        "y0_world_err": "1σ uncertainty of y0_world (direct if world fit; else via interpolation/pixel-scale propagation).",
        "sigma_major_pixel": "Gaussian 1σ scale along the major principal axis in pixel units (after world→pixel conversion).",
        "sigma_minor_pixel": "Gaussian 1σ scale along the minor principal axis in pixel units (after world→pixel conversion).",
        "sigma_major_pixel_err": "1σ uncertainty in sigma_major_pixel in pixel units (after world→pixel conversion).",
        "sigma_minor_pixel_err": "1σ uncertainty in sigma_minor_pixel in pixel units (after world→pixel conversion).",
        "sigma_major_world": "Principal-axis 1σ (major) expressed in world coordinates.",
        "sigma_minor_world": "Principal-axis 1σ (minor) expressed in world coordinates.",
        "sigma_major_world_err": "1σ uncertainty of sigma_major_world (native if world fit; else propagated).",
        "sigma_minor_world_err": "1σ uncertainty of sigma_minor_world (native if world fit; else propagated).",
        "fwhm_major_pixel": "Full-width at half-maximum along the major principal axis in pixel coordinates.",
        "fwhm_minor_pixel": "Full-width at half-maximum along the minor principal axis in pixel coordinates.",
        "fwhm_major_pixel_err": "1σ uncertainty of pixel-frame FWHM(major) (native if pixel fit; else propagated).",
        "fwhm_minor_pixel_err": "1σ uncertainty of pixel-frame FWHM(minor) (native if pixel fit; else propagated).",
        "fwhm_major_world": "FWHM of the major principal axis in world coordinates.",
        "fwhm_minor_world": "FWHM of the minor principal axis in world coordinates.",
        "fwhm_major_world_err": "1σ uncertainty of world-frame FWHM(major) (native if world fit; else propagated).",
        "fwhm_minor_world_err": "1σ uncertainty of world-frame FWHM(minor) (native if world fit; else propagated).",
        "theta_pixel": "Orientation of the ellipse MAJOR axis in pixel coordinates (same convention as 'theta').",
        "theta_pixel_err": "1σ uncertainty of theta_pixel (major-axis orientation) in radians; propagated through the world↔pixel transform.",
        "theta_pixel_math": "Orientation of the ellipse MAJOR axis in pixel coordinates using the math convention (+x toward +y).",
        "theta_pixel_math_err": "1σ uncertainty of theta_pixel_math in radians.",
        "theta_pixel_pa": "Orientation of the ellipse MAJOR axis in pixel coordinates using position angle (+y toward +x).",
        "theta_pixel_pa_err": "1σ uncertainty of theta_pixel_pa in radians.",
        "theta_world": "Orientation of the ellipse MAJOR axis in world coordinates (same convention as 'theta').",
        "theta_world_err": "1σ uncertainty of theta_world (major-axis orientation) in radians; propagated through the pixel↔world transform.",
        "theta_world_math": "Orientation of the ellipse MAJOR axis in world coordinates using the math convention (+x toward +y).",
        "theta_world_math_err": "1σ uncertainty of theta_world_math in radians.",
        "theta_world_pa": "Orientation of the ellipse MAJOR axis in world coordinates using position angle (+y toward +x).",
        "theta_world_pa_err": "1σ uncertainty of theta_world_pa in radians.",
        "amplitude": "Component amplitude (peak height above offset) in data units.",
        "peak": "Model peak value at the component center (offset + amplitude) in data units.",
        "peak_err": "1σ uncertainty of the model peak (quadrature of amplitude_err and offset_err).",
        "offset": "Additive constant background in data units for this fit plane.",
        "offset_err": "1σ uncertainty on the additive background.",
        "amplitude_err": "1σ uncertainty of amplitude parameter in data units.",
        "success": "Optimizer success flag (True/False).",
        "variance_explained": "Explained variance fraction by the fitted model on this plane; values near 1 are best and negative values are possible.",
        "model": "Best-fit model image on the published public (x, y) grid of the input.",
        "residual": "Residual image = data - model on the published public (x, y) grid of the input.",
    }
    for name, desc in dv_docs.items():
        if name in ds:
            ds[name].attrs.setdefault("description", desc)
    if "variance_explained" in ds:
        _add_variance_explained(ds)


# ----------------------- Public API -----------------------


def fit_multi_gaussian2d(
    data: ArrayOrDA,
    n_components: int,
    dims: Sequence[str | int] | None = None,
    *,
    mask: MaskSpec | None = None,
    mask_source: Any | None = None,
    min_threshold: Number | None = None,
    max_threshold: Number | None = None,
    initial_guesses: InitialGuesses = None,
    bounds: Bounds = None,
    initial_is_fwhm: bool = True,
    max_nfev: int = 20000,
    return_model: bool = False,
    return_residual: bool = True,
    angle: str = "math",
    coord_type: str = "world",
    unlabeled_axis_order: str | None = None,
    coords: Sequence[np.ndarray] | None = None,
) -> xr.Dataset:
    """
    Fit a sum of N rotated 2-D Gaussians (with a shared constant offset) to each plane.

    The model for one plane is:
        model(x, y) = offset + Σ_{i=1..N} amp_i · G_i(x, y; x0_i, y0_i, sigma_x_i, sigma_y_i, theta_i)

    Supports NumPy, Dask, and Xarray inputs, and vectorizes across all non-fit dims.
    When input is Dask-backed, computation is parallelized via
    ``xarray.apply_ufunc(dask="parallelized")``.

    Parameters
    ----------
    data: numpy.ndarray | dask.array.Array | xarray.DataArray
      Input array. If not a DataArray, it is wrapped with synthetic dims
      ``("dim_0", "dim_1", ...)`` and generated numeric coords.

    n_components: int
      Number of Gaussian components (N ≥ 1).

    dims: Sequence[str | int] | None
      Two dims (names or indices) that define the fit plane (x, y). If omitted: uses ('x','y') if present; else for 2-D uses (last, second-last). Required for ndim ≠ 2 without ('x','y').

    mask: numpy.ndarray | dask.array.Array | xarray.DataArray | str | pathlib.Path | None
      Optional boolean mask. **True means the associated pixel is good.** If 2-D with dims (y, x), it is
      broadcast across leading dims; if it matches the full array shape, it is used
      elementwise. Combined with thresholds as: `final_mask = mask ∧ (>= min_threshold) ∧ (<= max_threshold)`.
      String inputs are resolved in this order: exact name from ``mask_source``,
      CRTF file contents, CRTF text, then named-mask expression text.
    mask_source: Mapping[str, array-like] | xarray.Dataset | None
      Optional source of named masks for exact-name resolution and expression
      masks. Ignored for array-like masks.
    min_threshold: float | None
      Inclusive lower threshold; pixels with values < min_threshold are ignored during the fit.

    max_threshold: float | None
      Inclusive upper threshold; pixels with values > max_threshold are ignored during the fit.
    initial_guesses: numpy.ndarray[(N,6)] | list[float] | list[dict] | dict | None
      Initial guesses. **Interpreted in FWHM units** for widths by default:
        • array shape (N,6): columns **[amp, x0, y0, fwhm_major, fwhm_minor, theta]**.
        • for ``n_components == 1``, a flat length-6 numeric sequence is accepted and treated as one component.
        • list of N dicts: keys {"amp"/"amplitude","x0","y0","fwhm_major"|"sigma_x"|"sx","fwhm_minor"|"sigma_y"|"sy","theta"}.
        • dict: {"offset": float (optional), "components": (N,6) array OR list[dict] as above}.
      If omitted, peaks are auto-seeded and offset defaults to the median of threshold-masked data.
      The centers and widths are in the units of the axes of the fit (see `coord_type`).
      Note: θ in `initial_guesses` is interpreted per `angle`.
      FWHM are converted to σ internally for the optimizer. Set ``initial_is_fwhm=False`` only if
      your array-form guesses use σ columns instead.
    bounds: dict[str, (float,float) | Sequence[(float,float)]] | None
      Bounds to constrain parameters. Keys may include {"offset","amp"/"amplitude","x0","y0","fwhm_major","fwhm_minor"}.
      The centers and widths are in the units of the axes of the fit (see `coord_type`).
      Each parameter is either a single two element (low, high) tuple applied to all components,
      or a length-N sequence of
      (low, high) tuples for per-component bounds. To **fix** a parameter, use a very small, meaningless difference
      between (low, high), e.g. (1.0, 1.000001).
      FWHM bounds must provide both ``fwhm_major`` and ``fwhm_minor`` simultaneously.
      For each component, the major interval must remain ordered above the minor interval:
      ``fwhm_major_lo >= fwhm_minor_lo`` and ``fwhm_major_hi >= fwhm_minor_hi``.
      ``theta`` bounds are not supported by the current raw-width parameterization.

    initial_is_fwhm: bool
      Default **True**. When ``True`` and ``initial_guesses`` is an array of shape (N,6), columns 3–4
      are treated as **FWHM** and converted to σ internally. Set to ``False`` only if your array guesses
      are for σ widths. (Dict/list forms can use ``fwhm_major/fwhm_minor`` keys directly.)

    max_nfev: int
      Maximum function evaluations for the optimizer. Default: 20000.

    return_model: bool
      If True, include the fitted model plane(s) as variable ``model``.

    return_residual: bool
      If True, include residual plane(s) (``data − model``) as variable ``residual``.

    angle: {"math","pa","auto"}
      Convention used to interpret any input ``theta`` values supplied in
      ``initial_guesses``.
        • "math": ``theta`` is interpreted as the mathematical angle from +x toward +y.
        • "pa": ``theta`` is interpreted as astronomical position angle from +y toward +x.
        • "auto": interpret input ``theta`` as PA on left-handed axes and math otherwise.

    coord_type: {"world","pixel"}, default "world"
      Applies only to xarray.DataArray inputs.
        • "world": the optimizer evaluates the Gaussian model on the DataArray's attached 1-D coordinate axes.
        • "pixel": the optimizer evaluates the Gaussian model on zero-based pixel-index axes.
      When coordinate metadata are available, the returned dataset may still report both pixel-space and world-space component parameters; ``coord_type`` only selects the native frame in which the fit is performed.
      Ignored for NumPy/Dask inputs.
    unlabeled_axis_order: {"yx","xy"} | None, default None
      Applies only when ``data`` is a NumPy/Dask array and ``dims`` is omitted.
      In that ambiguous raw-array case the caller must specify this explicitly:
        • "yx": interpret the stored 2-D plane as rows then columns, so the last axis is x and the second-last is y.
        • "xy": interpret the stored 2-D plane semantically as x then y, so the first axis is x and the second is y.
      Ignored for labeled ``xarray.DataArray`` inputs and for calls that already
      specify ``dims`` explicitly.
    coords: tuple[np.ndarray, np.ndarray] | list[np.ndarray] | None
      For NumPy/Dask inputs only: provide (x1d, y1d) to fit in world coordinates. Ignored for DataArray inputs.

    Returns
    -------
    xarray.Dataset
        Per-plane results with a new core dim ``component`` (length N).

        Per-component fit values include:
            - ``amplitude(component)``
            - pixel-frame centers ``x0_pixel(component)``, ``y0_pixel(component)``
            - pixel-frame widths ``sigma_major_pixel(component)``,
              ``sigma_minor_pixel(component)``, ``fwhm_major_pixel(component)``,
              ``fwhm_minor_pixel(component)``
            - pixel-frame angles ``theta_pixel(component)``,
              ``theta_pixel_math(component)``, ``theta_pixel_pa(component)``
            - ``peak(component)`` [= amplitude + offset]
        Per-component 1σ uncertainties include matching ``*_err`` variables for
        all published component quantities above.
        Scalars:
            - ``offset``, ``offset_err``, ``success`` (bool), ``variance_explained``
        Optional planes:
            - ``residual`` (if ``return_residual``), ``model`` (if ``return_model``)
        Optional world-frame component variables are added when the input carries
        usable explicit 1-D coordinate variables for the fit axes, or when raw
        arrays provide explicit ``coords=(x1d, y1d)`` for world-coordinate fitting:
            - centers ``x0_world(component)``, ``y0_world(component)``
            - world-frame widths ``sigma_major_world(component)``,
              ``sigma_minor_world(component)``, ``fwhm_major_world(component)``,
              ``fwhm_minor_world(component)``
            - world-frame angles ``theta_world(component)``,
              ``theta_world_math(component)``, ``theta_world_pa(component)``
            - matching ``*_err`` variables for each published world-frame quantity

    Notes
    -----
    The fitter models coordinates in x-before-y semantic order while operating on
    image planes stored in NumPy ``[y, x]`` memory order. Supported angle choices are
    ``"math"`` for the internal mathematical convention, ``"pa"`` for astronomical
    position angle measured from +y toward +x, and ``"auto"`` to choose based on axis
    handedness. When coordinate metadata are available, the result can include both
    pixel-space and world-space views of the fitted components, but ``coord_type``
    determines which frame was used by the optimizer itself. Width parameters are
    optimized internally in sigma units even when array-form initial guesses or
    bounds are provided in FWHM. For unlabeled NumPy/Dask inputs with omitted
    ``dims``, callers must now specify ``unlabeled_axis_order`` explicitly so the
    public x/y plane semantics are not inferred silently.

    Parallelization
    ---------------
    This function is intentionally generic and remains public for callers working
    with plain NumPy, Dask, or Xarray arrays outside any Astroviper image schema.
    Its parallel execution behavior therefore depends on the backing array type and
    on the numerical libraries active in the current Python process.

    For Dask-backed inputs, vectorization across all non-fit dims is dispatched
    through ``xarray.apply_ufunc(dask="parallelized")``. In that mode, performance
    is typically controlled by Dask chunking and scheduler configuration rather than
    by this function directly. For stacks of many independent planes, parallelizing
    across the outer stack dims is usually the right first strategy. In general, do
    not chunk along the two dimensions that define the fit plane. Each fit needs the
    full ``(y, x)`` plane available as one unit, so chunking the fit axes usually
    adds overhead or can prevent the gufunc-style execution from matching the
    intended plane-by-plane pattern. Prefer chunking only along outer stack dims
    such as ``time``, ``frequency``, ``stokes``, or similar non-fit dims. For
    example, if the fit plane is ``("x", "y")``, a layout such as
    ``data.chunk({"time": 4, "y": -1, "x": -1})`` is typically a better starting
    point than chunking ``x`` or ``y``.

    As a first Dask configuration to try for CPU-bound plane fitting on one
    machine, prefer more single-threaded workers rather than fewer heavily threaded
    workers. A practical starting point is a local distributed client such as
    ``Client(n_workers=<physical_cores>, threads_per_worker=1)`` with chunking only
    along the outer plane dims. If memory is tight, reduce ``n_workers`` first. If
    there are many more planes than worker slots, choose outer-dimension chunking so
    the total number of chunks is several times larger than the total number of
    worker task slots, which usually gives better load balancing than creating only
    one chunk per worker.

    For small stacks with only a few fit tasks, timing can vary substantially under
    threaded or distributed schedulers because scheduling overhead and task
    interleaving become a larger fraction of total runtime. For benchmarking, start
    with the synchronous scheduler on a fixed input cube, then compare distributed
    configurations only after the single-process baseline is stable.

    For NumPy-backed inputs, this function does not create Dask tasks. However, the
    underlying NumPy/SciPy operations may still use multithreaded native libraries
    such as OpenBLAS, MKL, BLIS, or OpenMP-backed kernels. As a result, a NumPy
    input can still consume many CPU cores even though the public API itself has no
    explicit ``n_workers`` or ``n_threads`` parameter.

    Single-threaded native execution can be faster for workloads dominated by many
    small independent plane fits, because heavily threaded BLAS/OpenMP execution may
    add synchronization overhead and oversubscribe CPU resources. This is workload
    dependent, so benchmark representative data rather than assuming that more
    threads are always faster.

    A possible in-process, best-effort option is to limit supported native thread
    pools with ``threadpoolctl``:

    >>> from threadpoolctl import threadpool_limits
    >>> with threadpool_limits(limits=1):
    ...     ds = fit_multi_gaussian2d(cube, n_components=2, initial_guesses=init)

    This can be effective even after NumPy/SciPy have already been imported, but it
    is not guaranteed to force strict single-threaded execution for every backend or
    every library already loaded into the process. Treat it as a convenience option,
    not as a hard guarantee.

    The most reliable way to guarantee single-threaded native math is to set the
    relevant environment variables before starting Python, so that the numerical
    libraries initialize with the desired thread limits from process start. Typical
    examples include ``OMP_NUM_THREADS=1``, ``OPENBLAS_NUM_THREADS=1``,
    ``MKL_NUM_THREADS=1``, ``VECLIB_MAXIMUM_THREADS=1``, and
    ``NUMEXPR_NUM_THREADS=1``. The exact variables that matter depend on the BLAS
    and OpenMP backend linked into the user's NumPy/SciPy build. When Dask is used
    to parallelize across planes, setting those native thread counts to ``1`` is
    usually a good first choice so that Dask worker concurrency and native linear
    algebra threading do not compete with each other.

    Examples
    --------
    Basic two-component fit on a 2-D array:
    >>> import numpy as np, xarray as xr
    >>> ny, nx = 128, 128
    >>> y, x = np.mgrid[0:ny, 0:nx]
    >>> g1 = np.exp(-((x-40)**2+(y-60)**2)/(2*3.0**2))
    >>> th = 0.4
    >>> xr_ = (x-90)*np.cos(th) + (y-30)*np.sin(th)
    >>> yr_ = -(x-90)*np.sin(th) + (y-30)*np.cos(th)
    >>> g2 = 0.7*np.exp(-(xr_**2)/(2*5.0**2) - (yr_**2)/(2*2.5**2))
    >>> img_da = xr.DataArray(g1 + g2 + 0.1 + 0.05*np.random.randn(ny, nx), dims=("y","x"))
    >>> init = np.array([[1.0, 40.0, 60.0, 3.0, 3.0, 0.0],
    ...                  [0.7, 90.0, 30.0, 5.0, 2.5, 0.4]])
    >>> ds = fit_multi_gaussian2d(img_da, n_components=2, initial_guesses=init, return_residual=True)

    Vectorized across a stack (auto-detects ('x','y') when present):
    >>> planes = [img_da + 0.01*np.random.randn(*img_da.shape) for _ in range(3)]
    >>> cube = xr.concat(planes, dim="time")  # dims ('time','y','x')
    >>> ds3 = fit_multi_gaussian2d(cube, n_components=2, initial_guesses=init)

    3-D array with explicit plane dims:
    >>> vol = xr.DataArray(np.zeros((2, ny, nx)), dims=("z","y","x"))
    >>> ds_z0 = fit_multi_gaussian2d(vol, n_components=1, dims=("x","y"))

    Using bounds (including fixed parameters via equal bounds):
    >>> bounds = {"sigma_x": [(1.0, 1.0), (2.0, 4.0)], "offset": (0.05, 0.2)}
    >>> ds_b = fit_multi_gaussian2d(img_da, n_components=2, initial_guesses=init, bounds=bounds)

    """
    if n_components < 1:
        raise ValueError("n_components must be >= 1.")
    n_components = int(n_components)
    planes = [
        name
        for name, wanted in (("residual", return_residual), ("model", return_model))
        if wanted
    ]
    # Stage 1: normalize the public input layout and derive the fit-plane frame
    # metadata. For raw unlabeled arrays this is the point where the caller's
    # explicit public plane contract is resolved and then converted into the
    # fitter's internal trailing (y, x) row/column plane order.
    context = _build_fit_execution_context(data, dims, unlabeled_axis_order)
    _warn_if_suboptimal_dask_chunking(context)
    raw_plane_dims = None
    if not isinstance(data, xr.DataArray):
        # Preserve the original public plane-dimension order of the raw input so
        # plain 2-D masks can be labeled the same way before xarray aligns them to
        # the internal trailing (y, x) fit view.
        raw_plane_dims = tuple(
            d for d in context.da_in.dims if d in (context.dim_x, context.dim_y)
        )

    # Stage 2: align all user-facing configuration to that internal (y, x) fit
    # view. Raw unlabeled masks must honor the same public plane order as the raw
    # data first so they undergo the same semantic x/y -> row/column conversion.
    mask_da = _resolve_fit_mask(
        mask,
        context.da_tr,
        context.dim_y,
        context.dim_x,
        raw_plane_dims=raw_plane_dims,
        mask_source=mask_source,
    )
    init_for_fit, bounds_for_fit, want_pa = _prepare_fit_configuration(
        initial_guesses,
        bounds,
        initial_is_fwhm,
        angle,
        n_components,
        context.is_left_handed,
    )
    x1d, y1d, world_mode = _resolve_fit_coordinate_axes(
        data, context, coord_type, coords
    )

    # Stage 3: run the numerical optimizer plane-by-plane on the chosen coordinate grid.
    raw_results = _run_fit_apply_ufunc(
        context,
        mask_da,
        x1d,
        y1d,
        n_components,
        min_threshold,
        max_threshold,
        init_for_fit,
        bounds_for_fit,
        int(max_nfev),
        planes,
    )

    # Stage 4: canonicalize the raw optimizer output into the public major-axis convention.
    fit = _canonicalize_fit_outputs(raw_results, planes)

    # Stage 5: publish mirrored pixel/world parameter views and optional plane outputs.
    ds = _build_published_parameter_dataset(
        fit,
        context,
        x1d,
        y1d,
        world_mode,
        want_pa,
    )
    _attach_optional_plane_outputs(ds, fit, context, planes)
    _attach_world_center_outputs(ds, fit, context, world_mode)

    # Stage 6: finish with call provenance and self-documenting variable metadata.
    _attach_fit_invocation_metadata(
        ds,
        n_components=n_components,
        dims=dims,
        min_threshold=min_threshold,
        max_threshold=max_threshold,
        initial_guesses=initial_guesses,
        bounds=bounds,
        initial_is_fwhm=initial_is_fwhm,
        max_nfev=max_nfev,
        return_model=return_model,
        return_residual=return_residual,
        angle=angle,
        coord_type=coord_type,
        unlabeled_axis_order=unlabeled_axis_order,
        coords=coords,
        world_mode=world_mode,
    )
    _apply_fit_variable_docs(ds)
    return ds


# TODO: move to a plotting module

# ---- plotting helpers --------------------------------------------------------


def overlay_fit_components(
    ax,
    fit,
    frame: str,
    metric: str,
    n_sigma: float,
    angle: str,
    edgecolor="k",
    zorder: float = 10.0,
    lw: float = 1.5,
    alpha: float = 0.9,
    label: bool = True,
):
    """
    Draw fitted 2D-Gaussian components as ellipses on a Matplotlib Axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes to draw on.
    fit : Mapping-like (e.g., xarray.Dataset or dict)
        Result object holding per-component parameters. Fields are probed
        robustly with fallbacks; typical names include:
          - centers:  x0_{pixel|world}, y0_{pixel|world}, x0, y0
          - sizes:    sigma_{pixel|world}_{x|y}, sigma_{pixel|world}_{major|minor}
                      fwhm_{pixel|world}_{x|y},  fwhm_{pixel|world}_{major|minor}
                      (generic fallbacks without frame prefix are also tried)
          - angles:   theta_{pixel|world}_{math|pa}, theta_{pixel|world}, theta
    frame : {"pixel","world"}
        Which frame to prefer when looking up centers/sizes/angles.
    metric : {"sigma","fwhm"}
        Size metric to use for ellipse sizing. If the requested metric is
        unavailable, a conversion is applied from the available one.
    n_sigma : float
        Multiplicative scale applied to σ (or to FWHM after conversion) before
        converting to ellipse half-width/half-height.
        Final ellipse *width/height* are 2 * (scaled radii).
    angle : {"math","pa","auto"}
        Preferred angle convention. "pa" means position angle (east of north).
        "math" means the usual mathematical angle (CCW from +x). "auto" tries
        math then PA. If only PA is available, it is converted to Matplotlib's
        rotation via: rotation_deg = 90° − PA_deg.
    edgecolor : any Matplotlib color
    lw : float
        Line width.
    alpha : float
    label : bool
        If True, annotate each component with its index at the center.

    Notes
    -----
    This implementation is resilient: when requested fields are missing, it
    falls back to other reasonable options and, as a last resort, draws
    axis-aligned ellipses (rotation = 0°) instead of raising KeyError.

    Returns
    -------
    None
        The function draws in place on ``ax`` and does not return a value.
    """
    from matplotlib.patches import Ellipse

    if metric not in ("sigma", "fwhm"):
        raise ValueError(f"Unknown metric {metric!r}; expected 'sigma' or 'fwhm'.")

    def _first(*names: str) -> np.ndarray | None:
        """Return the values of the first field in ``names`` that is present."""
        for name in names:
            if name in fit:
                # np.asarray takes the values of a DataArray or a scalar
                return np.atleast_1d(np.asarray(fit[name], dtype=float))
        return None

    def _width_fields(kind: str, letter: str, principal: str) -> tuple[str, ...]:
        """Return the names of a width field: x/y first, then major/minor."""
        return (
            f"{kind}_{frame}_{letter}",
            f"{kind}_{letter}",
            f"{kind}_{frame}_{principal}",
            f"{kind}_{principal}_{frame}",
            f"{kind}_{principal}",
        )

    def _widths(kind: str) -> list[np.ndarray | None]:
        return [
            _first(*_width_fields(kind, letter, principal))
            for letter, principal in (("x", "major"), ("y", "minor"))
        ]

    def _theta(frame_name: str) -> tuple[np.ndarray | None, str]:
        """Return the angles in radians and their convention, ``math`` or ``pa``."""
        first, second = ("pa", "math") if angle == "pa" else ("math", "pa")
        for name, convention in (
            (f"theta_{frame_name}_{first}", first),
            (f"theta_{frame_name}_{second}", second),
            (f"theta_{frame_name}", first),
            ("theta", first),
        ):
            values = _first(name)
            if values is not None:
                return values, convention
        return None, first

    # ---- widths, converted from the other metric if they are missing ----
    widths = _widths(metric)
    other, convert = (
        ("fwhm", _sigma_from_fwhm) if metric == "sigma" else ("sigma", _fwhm_from_sigma)
    )
    if any(width is None for width in widths):
        other_widths = _widths(other)
        if all(width is not None for width in other_widths):
            widths = [
                convert(other_width) if width is None else width
                for width, other_width in zip(widths, other_widths, strict=True)
            ]
        else:
            names = "sigma/FWHM" if metric == "sigma" else "FWHM/sigma"
            warnings.warn(
                f"Missing size info ({names}); drawing components without size.",
                RuntimeWarning,
                stacklevel=2,
            )
            widths = [np.zeros(1), np.zeros(1)]
    # The full axes of the ellipse: twice n_sigma * sigma, or n_sigma * FWHM.
    full_axis = n_sigma * (2.0 if metric == "sigma" else 1.0)

    # ---- angles, from the other frame if they are missing ----
    theta, convention = _theta(frame)
    if theta is None:
        theta, convention = _theta("pixel" if frame == "world" else "world")
    if theta is None:
        warnings.warn(
            f"Missing theta for frame '{frame}' (and fallback frame); drawing axis-aligned ellipses.",
            RuntimeWarning,
            stacklevel=2,
        )
        rotation = np.zeros(1)
    else:
        # Matplotlib Ellipse angle is CCW from +x; PA is E of N
        rotation = np.degrees(theta)
        if convention == "pa":
            rotation = 90.0 - rotation

    # ---- one value for all components, or one value for each component ----
    centers = [
        _first(f"{axis}0_{frame}", f"{axis}0", f"{axis}_{frame}", axis)
        for axis in ("x", "y")
    ]
    columns = [np.zeros(1) if center is None else center for center in centers]
    columns += [full_axis * width for width in widths]
    columns.append(rotation)
    amplitude = _first("amp", "amplitude")
    n = max(column.shape[0] for column in [*columns, amplitude] if column is not None)

    # ---- draw ----
    for i in range(n):
        x, y, width, height, rotation_deg = (
            float(column[i if i < column.shape[0] else 0]) for column in columns
        )
        if not np.isfinite([x, y, width, height, rotation_deg]).all():
            continue
        if width <= 0 or height <= 0:
            continue
        ax.add_patch(
            Ellipse(
                (x, y),
                width=width,
                height=height,
                angle=rotation_deg,
                facecolor="none",
                edgecolor=edgecolor,
                lw=lw,
                alpha=alpha,
                zorder=zorder,
            )
        )
        if label:
            ax.text(
                x,
                y,
                f"{i + 1}",
                ha="center",
                va="center",
                fontsize=9,
                color=edgecolor,
                alpha=alpha,
                zorder=zorder,
            )


def plot_components(
    data,
    result: xr.Dataset,
    dims: Sequence[str | int] | None = None,
    *,
    indexer: Mapping[str, int] | None = None,
    show_residual: bool = True,
    fwhm: bool = False,
    angle: str | None = None,  # "math" | "pa" | None(=auto)
    show: bool = None,
):
    """
    Plot one fitted image plane and optionally its residual with component overlays.

    Parameters
    ----------
    data : ArrayOrDA
        Original image-like input accepted by :func:`fit_multi_gaussian2d`.
    result : xr.Dataset
        Dataset produced by :func:`fit_multi_gaussian2d`.
    dims : Sequence[str | int] | None, optional
        Plot-plane dimension specifier. Supported choices are explicit dimension names
        or integer dimension indices. If omitted, the same rules as
        :func:`_resolve_dims` are used.
    indexer : Mapping[str, int] | None, optional
        For inputs with leading non-plane dimensions, integer index selections used to
        choose a single plane for plotting.
    show_residual : bool, default True
        If ``True`` and the result dataset contains ``residual``, add a second panel
        showing the residual image.
    fwhm : bool, default False
        If ``True``, draw FWHM ellipses. If ``False``, draw one-sigma ellipses.
    angle : str | None, optional
        Preferred overlay angle convention. Supported choices are ``"math"``,
        ``"pa"``, or ``None`` to let the plotting helper auto-select.
    show : bool | None, optional
        If ``True``, call ``matplotlib.pyplot.show()``. If ``False``, suppress the
        display call. If ``None``, defer to the module's existing plotting behavior.

    Returns
    -------
    tuple
        Tuple ``(fig, axes)`` where ``fig`` is the Matplotlib figure and ``axes`` is
        either a single axes object or an array of axes, matching the created layout.

    Notes
    -----
    The helper uses world coordinates when the plotted dimensions carry finite,
    monotonic 1-D coordinates; otherwise it falls back to pixel plotting. Component
    overlays are drawn in the matching frame so fitted x/y centers are interpreted in
    the same convention as the displayed axes.
    """
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Matplotlib is required for plot_components()") from exc

    # Normalize input & dims. When raw unlabeled arrays are plotted without an
    # explicit dims= override, reuse the fit-time unlabeled-axis contract stored
    # in the result metadata so plotting interprets the same semantic x/y plane
    # that the fitter used before it normalized internally to trailing (y, x).
    param = getattr(result, "attrs", {}).get("param", {})
    if dims is None and param.get("dims") is not None:
        dims = tuple(param["dims"])
    image = _ensure_dataarray(data)
    dim_x, dim_y = _resolve_dims(
        image,
        dims,
        unlabeled_input=not isinstance(data, xr.DataArray),
        unlabeled_axis_order=param.get("unlabeled_axis_order"),
    )
    # Plotting extracts a single stored image plane, so it follows the internal
    # row/column ordering (y, x) before labeling axes semantically.
    data2d = image.transpose(..., dim_y, dim_x)
    res_plane = result
    if data2d.ndim > 2:
        if indexer is None:
            indexer = {d: 0 for d in data2d.dims[:-2]}
        data2d = data2d.isel(**indexer)
        res_plane = result.isel(
            {
                d: i
                for d, i in indexer.items()
                if d in result.dims and d not in ("component", dim_y, dim_x)
            }
        )

    # If the caller passes a spatially subsetted data plane but an unsliced fit result,
    # align the result to the displayed x/y coordinates before plotting residual/model.
    if (
        isinstance(res_plane, xr.Dataset)
        and dim_x in res_plane.dims
        and dim_y in res_plane.dims
    ):
        try:
            res_plane, _ = xr.align(res_plane, data2d, join="right")
        except Exception:
            pass

    # Decide plotting coords (world if possible)
    use_world = {dim_x, dim_y} <= set(data2d.coords)
    if use_world:
        x, y = (np.asarray(data2d.coords[dim].values) for dim in (dim_x, dim_y))
        use_world = _axis_is_valid(x) and _axis_is_valid(y)

    # Prefer world overlays only when the plotted axes are world-like *and* the
    # fit result actually publishes world-frame component variables. Raw inputs
    # wrapped by _ensure_dataarray() always have synthetic coordinates, but those
    # coordinates do not imply that x0_world/y0_world-style outputs exist.
    has_world_overlay_vars = any(
        name in res_plane
        for name in (
            "x0_world",
            "y0_world",
            "sigma_major_world",
            "fwhm_major_world",
            "theta_world",
            "theta_world_math",
            "theta_world_pa",
        )
    )

    def _draw_panel(ax, plane: xr.DataArray, title: str, **overlay: Any) -> None:
        """Draw a (y, x) plane and the fitted components."""
        values = np.asarray(plane.values, dtype=float)
        if use_world:
            ax.pcolormesh(x, y, values, shading="auto")
        else:
            ax.imshow(values, origin="lower", aspect="equal")
        ax.set_title(title)
        ax.set_xlabel(dim_x)
        ax.set_ylabel(dim_y)
        overlay_fit_components(
            ax,
            res_plane,
            frame="world" if (use_world and has_world_overlay_vars) else "pixel",
            metric="fwhm" if fwhm else "sigma",
            n_sigma=1.0,
            angle=angle or "auto",
            **overlay,
        )

    # Figure and panels
    if show_residual and ("residual" in res_plane):
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        residual = res_plane["residual"]
        if {dim_x, dim_y} <= set(residual.dims):
            residual = residual.transpose(..., dim_y, dim_x)
        _draw_panel(
            ax1,
            residual,
            "Residual (data − model)",
            edgecolor="w",  # higher contrast on residuals
            alpha=0.95,
            label=False,
        )
    else:
        fig, ax0 = plt.subplots(1, 1, figsize=(6, 5), constrained_layout=True)
        ax1 = None
    _draw_panel(ax0, data2d, "Data with fitted components")

    # Optional showing: avoid duplicate displays in notebooks.
    # If show is None, auto-detect: show in scripts, NOT in notebooks.
    if show is None:
        in_ipy = False
        try:
            from IPython import get_ipython

            in_ipy = get_ipython() is not None
        except Exception:
            pass
        show = not in_ipy

    if show:
        plt.show()

    return fig, (ax0, ax1)
