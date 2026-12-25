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

__all__ = ["largest_cell", "uv_extremes", "uv_grid_coverage", "uv_grid_limit"]


# Elements (times x baselines x channels) of the blocks of uv_grid_coverage.
_BLOCK_ELEMENTS = 2**18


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
