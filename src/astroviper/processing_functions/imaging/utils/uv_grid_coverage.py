"""The samples that the anti-alias gridders leave out: those beyond the uv grid.

The gridders of the anti-alias kind (the reference ``anti_alias_grid`` and
its uv-sampling twin, and ``grid=fast`` and ``grid=gpu``, which give their
grids) place a sample at the cell nearest to its ``(u, v)`` on the padded
``n_u x n_v`` grid of cell ``1 / (n_u |cell_l|)`` wavelengths and skip it,
without a word, unless its whole kernel support lies on the grid::

    centre = floor(u * scale + n_u // 2 + 0.5),
    scale = -(frequency * cell_l * n_u) / c,
    kept when support // 2 <= centre < n_u - support // 2

(and the same along ``v``). A cell too coarse for the longest baselines
therefore drops them from the image and the point spread function, which
grow broader than the data's. :func:`uv_grid_coverage` counts those samples
and their share of the imaging weight from the arrays already in memory, in
blocks of times (no array of the size of the data is made), so that a run can
warn about them and its report show them; it changes nothing.
"""

from __future__ import annotations

import numpy as np
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

__all__ = [
    "UV_GRID_COLUMNS",
    "count_uv_grid_coverage",
    "largest_cell",
    "samples_on_uv_grid",
    "uv_extremes",
    "uv_grid_coverage",
    "uv_grid_limit",
    "uv_grid_of_image",
    "uv_grid_of_task",
    "wavelengths_on_uv_grid",
    "weight_of_samples",
]


# Elements (times x baselines x channels) of the blocks of uv_grid_coverage.
_BLOCK_ELEMENTS = 2**18
# The columns of the timing row of a node task with the counts of uv_grid_of_task, for the
# report of the run: {key: column}.
UV_GRID_COLUMNS = {
    "n_samples": "uv_grid_samples",
    "n_outside": "uv_grid_samples_outside",
    "weight": "uv_grid_weight",
    "weight_outside": "uv_grid_weight_outside",
    "uv_max": "uv_grid_uv_max",
}


def uv_grid_of_image(image_params, gridder, gridding_kernel_params):
    """The uv grid on which the point spread function of an image is made.

    It is that of the images, too, but a gridder with the beams of the antennas has a grid
    of its own for them.

    Parameters
    ----------
    image_params : dict
        With ``cell_size``, ``image_size`` and ``fft_padding``.
    gridder : str
    gridding_kernel_params : dict or None
        As for the imager.

    Returns
    -------
    dict or None
        ``cell_size``, ``n_uv`` and ``support`` for the functions of this module; ``None``
        for a gridder without a gridding kernel, which has no uv grid.
    """
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )

    params = GRIDDERS[gridder].resolve_gridding_kernel_params(gridding_kernel_params)
    if params is None:
        return None
    n_uv = padded_grid_size(image_params["image_size"], image_params["fft_padding"])
    return {
        "cell_size": tuple(float(cell) for cell in image_params["cell_size"]),
        "n_uv": tuple(int(n) for n in n_uv),
        "support": int(params["support"]),
    }


def uv_grid_limit(cell_size, n_uv, support):
    """The largest ``|u|`` and ``|v|`` (wavelengths) of a sample that the
    gridders keep: its kernel support lies wholly on the grid.

    Parameters
    ----------
    cell_size : sequence of float
        The image cell ``(cell_l, cell_m)``, radians (the sign is ignored).
    n_uv : sequence of int
        The padded grid size ``(n_u, n_v)``
        (:func:`~astroviper.processing_functions.imaging.utils.fft_sizing.padded_grid_size`).
    support : int
        The gridding kernel's support (grid points along one axis).

    Returns
    -------
    tuple of float
        ``(u_limit, v_limit)``: a sample must lie below it, and on the side of
        each axis with the sign of the image cell a sample up to one grid cell
        further out is kept as well.
    """
    half = int(support) // 2
    return tuple(
        (int(n) // 2 - half - 0.5) / (int(n) * abs(float(cell)))
        for n, cell in zip(n_uv, cell_size, strict=True)
    )


def largest_cell(uv_max, n_uv, support):
    """The largest image cell (radians) with which a padded grid of the size
    ``n_uv`` keeps every sample up to ``|u|`` and ``|v|`` of ``uv_max``
    (wavelengths); ``support`` as for :func:`uv_grid_limit`."""
    return min(uv_grid_limit([uv_max] * len(n_uv), n_uv, support))


def uv_extremes(uvw):
    """``(u_min, u_max, v_min, v_max)`` of ``uvw[..., 0:2]`` in metres, NaN
    ignored (NaN when every value is NaN); reductions only, no copy."""
    with np.errstate(invalid="ignore"):
        return tuple(
            float(reduce(uvw[..., axis], axis=None))
            for axis in (0, 1)
            for reduce in (np.fmin.reduce, np.fmax.reduce)
        )


def _scales(frequency, cell_size, n_uv):
    """The gridders' per-channel factors from metres to grid cells."""
    frequency = np.asarray(frequency, dtype=np.float64).ravel()
    return tuple(
        -(frequency * float(cell) * int(n)) / SPEED_OF_LIGHT
        for cell, n in zip(cell_size, n_uv, strict=True)
    )


def _off_grid(coordinate, scale, n, half):
    """Whether the cell centre of each sample leaves its kernel off the grid."""
    centre = np.floor(coordinate * scale + (int(n) // 2) + 0.5)
    return (centre + half >= n) | (centre - half < 0)


def samples_on_uv_grid(uvw, frequency, cell_size, n_uv, support):
    """Tell which samples the gridders keep.

    Parameters
    ----------
    uvw : numpy.ndarray, [n_time, n_baseline, 3], m
    frequency : array_like, [n_frequency], Hz
    cell_size, n_uv, support
        As for :func:`uv_grid_coverage`.

    Returns
    -------
    numpy.ndarray of bool, [n_time, n_baseline, n_frequency]
        ``False`` for a sample beyond the uv grid, and for one without a finite ``(u, v)``.
    """
    on_grid = np.isfinite(uvw[..., :2]).all(axis=-1)[..., None]
    scales = _scales(frequency, cell_size, n_uv)
    for axis, (scale, n) in enumerate(zip(scales, n_uv, strict=True)):
        outside = _off_grid(uvw[..., axis, None], scale, n, int(support) // 2)
        on_grid = on_grid & ~outside
    return on_grid


def wavelengths_on_uv_grid(uvw, cell_size, n_uv, support):
    """The wavelengths at which the samples of each integration are on the uv grid.

    Parameters
    ----------
    uvw : numpy.ndarray, [n_time, n_baseline, 3], m
        Without the autocorrelations, which are always on the grid. A NaN is ignored.
    cell_size, n_uv, support
        As for :func:`uv_grid_coverage`.

    Returns
    -------
    numpy.ndarray, [n_time, 2], m
        At a longer wavelength than the first one, the integration has a sample on the
        grid, and at a longer one than the second all its samples are there.
    """
    u_limit, v_limit = uv_grid_limit(cell_size, n_uv, support)
    needed = np.maximum(np.abs(uvw[..., 0]) / u_limit, np.abs(uvw[..., 1]) / v_limit)
    return np.stack(
        [
            np.fmin.reduce(needed, axis=1, initial=np.inf),
            np.fmax.reduce(needed, axis=1, initial=0.0),
        ],
        axis=1,
    )


def uv_grid_coverage(
    uvw, frequency, weight, cell_size, n_uv, support, extremes=None, totals=False
):
    """The samples of one measurement set that lie beyond the uv grid.

    Parameters
    ----------
    uvw : numpy.ndarray, [n_time, n_baseline, 3]
        Metres.
    frequency : array_like, [n_frequency]
        Hz.
    weight : numpy.ndarray, [n_time, n_baseline, n_frequency, n_polarization]
        The imaging weights: a sample (time, baseline, frequency) counts when
        one of its polarizations has a weight that is finite and not 0, as
        the gridders count it, and its weight is the sum over them.
    cell_size : sequence of float
        ``(cell_l, cell_m)``, radians, signed as the image's.
    n_uv : sequence of int
        The padded grid size ``(n_u, n_v)``.
    support : int
        The gridding kernel's support.
    extremes : tuple of float, optional
        :func:`uv_extremes` of ``uvw``, when known.
    totals : bool, optional
        Count every sample and its weight even when the extremes of ``uvw``
        show that all of them lie on the grid. Default False.

    Returns
    -------
    dict
        ``n_outside`` and ``weight_outside``, the samples beyond the grid and
        their weight, and ``n_samples`` and ``weight``, those of every sample;
        without ``totals``, when the extremes of ``uvw`` show that every
        sample lies on the grid, the totals are not worked out (``n_samples``
        and ``weight`` None).
    """
    half = int(support) // 2
    scale_u, scale_v = _scales(frequency, cell_size, n_uv)
    u_min, u_max, v_min, v_max = uv_extremes(uvw) if extremes is None else extremes
    corners = [
        _off_grid(np.array([low, high]), scale[:, None], n, half).any()
        for low, high, scale, n in (
            (u_min, u_max, scale_u, n_uv[0]),
            (v_min, v_max, scale_v, n_uv[1]),
        )
        if np.isfinite(low) and np.isfinite(high)
    ]
    if not totals and not any(corners):
        return {
            "n_samples": None,
            "weight": None,
            "n_outside": 0,
            "weight_outside": 0.0,
        }
    n_time, n_baseline = uvw.shape[:2]
    n_frequency = len(scale_u)
    block = max(1, _BLOCK_ELEMENTS // max(1, n_baseline * n_frequency))
    counts = {"n_samples": 0, "weight": 0.0, "n_outside": 0, "weight_outside": 0.0}
    for start in range(0, n_time, block):
        times = slice(start, min(n_time, start + block))
        u = uvw[times, :, 0][..., None]
        v = uvw[times, :, 1][..., None]
        w = weight[times]
        kept = np.isfinite(w) & (w != 0)
        sample_weight = np.where(kept, w, 0.0).sum(axis=-1)
        sample = kept.any(axis=-1) & np.isfinite(u) & np.isfinite(v)
        outside = sample & (
            _off_grid(u, scale_u, n_uv[0], half) | _off_grid(v, scale_v, n_uv[1], half)
        )
        counts["n_samples"] += int(sample.sum())
        counts["weight"] += float(sample_weight[sample].sum())
        counts["n_outside"] += int(outside.sum())
        counts["weight_outside"] += float(sample_weight[outside].sum())
    return counts


def uv_grid_of_task(image_params, gridding_kernel_params, gridder, totals):
    """The uv grid of the gridding of a node task, with counts that
    :func:`count_uv_grid_coverage` adds to.

    Parameters
    ----------
    image_params : dict
        Its ``image_size``, ``cell_size`` and ``fft_padding`` give the grid.
    gridding_kernel_params : dict or None
    gridder : str
        Its registry name.
    totals : bool
        Count every sample (a report tells the share of those beyond the grid), or
        only those beyond the grid.

    Returns
    -------
    dict or None
        What :func:`uv_grid_of_image` gives, ``totals``, the counts ``n_samples``,
        ``weight``, ``n_outside`` and ``weight_outside`` of :func:`uv_grid_coverage`,
        and ``uv_max``, the farthest sample in wavelengths. ``None`` for a gridder
        without a gridding kernel, which has no grid.
    """
    uv_grid = uv_grid_of_image(image_params, gridder, gridding_kernel_params)
    if uv_grid is None:
        return None
    return {
        **uv_grid,
        "totals": totals,
        "extremes": {},
        "n_samples": 0,
        "weight": 0.0,
        "n_outside": 0,
        "weight_outside": 0.0,
        "uv_max": 0.0,
    }


def weight_of_samples(ms_xdt, data_group_name):
    """The weight of each sample of a Measurement Set over its correlations, for
    :func:`count_uv_grid_coverage`.

    Parameters
    ----------
    ms_xdt : xarray.DataTree
        With a weight, not an imaging weight, and a flag in the data group.
    data_group_name : str

    Returns
    -------
    numpy.ndarray, [n_time, n_baseline, n_frequency, 1]
        The sum of the weights. 0 for a sample with a flag, or without a weight, in one of
        its correlations: the imagers with beam models use none of them then.
    """
    group = ms_xdt.attrs["data_groups"][data_group_name]
    weight, flag = (ms_xdt[group[role]].values for role in ("weight", "flag"))
    total = np.empty((*weight.shape[:-1], 1), weight.dtype)
    block = max(1, _BLOCK_ELEMENTS // max(1, weight[:1].size))
    for start in range(0, len(weight), block):
        times = slice(start, start + block)
        w = weight[times]
        is_used = np.all((w > 0) & (flag[times] == 0), axis=-1, keepdims=True)
        counted = np.where(is_used & np.isfinite(w), w, 0.0)
        counted.sum(axis=-1, keepdims=True, out=total[times])
    return total


def count_uv_grid_coverage(uv_grid, ps_xdt, data_group_name, weight_of_data=None):
    """Add the samples of some visibilities beyond the uv grid to the counts of
    :func:`uv_grid_of_task`.

    Without ``uv_grid["totals"]`` visibilities whose samples all lie on the grid are
    passed on the extremes of their uvw alone.

    Parameters
    ----------
    uv_grid : dict
        From :func:`uv_grid_of_task`. Changed in place.
    ps_xdt : dict or xarray.DataTree
        ``{ms_name: node}``, with imaging weights in the data group.
    data_group_name : str
    weight_of_data : dict, optional
        ``{ms_name: weights}`` from :func:`weight_of_samples`, before the imager took away
        those of the samples beyond the grid, as it does with beam models. By default the
        imaging weights of the data group.
    """
    for ms_name, ms_xdt in ps_xdt.items():
        group = ms_xdt.attrs["data_groups"][data_group_name]
        uvw = ms_xdt[group["uvw"]].values
        if weight_of_data is None:
            weight = ms_xdt[group.get("weight_imaging") or group["weight"]].values
        else:
            weight = weight_of_data[ms_name]
        # The channels of a task share the loaded uvw: its extremes once.
        key = (ms_name, uvw.__array_interface__["data"][0], uvw.shape)
        if key not in uv_grid["extremes"]:
            uv_grid["extremes"][key] = uv_extremes(uvw)
        frequency = ms_xdt["frequency"].values
        counts = uv_grid_coverage(
            uvw,
            frequency,
            weight,
            uv_grid["cell_size"],
            uv_grid["n_uv"],
            uv_grid["support"],
            extremes=uv_grid["extremes"][key],
            totals=uv_grid["totals"],
        )
        for name, value in counts.items():
            if value is not None:
                uv_grid[name] += value
        # The farthest sample, wavelengths.
        farthest = np.nanmax(np.abs(uv_grid["extremes"][key]))
        if np.isfinite(farthest):
            uv_grid["uv_max"] = max(
                uv_grid["uv_max"],
                float(farthest * np.max(frequency) / SPEED_OF_LIGHT),
            )
