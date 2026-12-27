"""Find the Gaussian sources of an image plane, as start values for a fit."""

from __future__ import annotations

import numpy as np

from astroviper.processing_functions.image_analysis.gaussian_math import (
    covariance_from_gaussian,
    gaussian_2d,
    gaussian_from_covariance,
)

# The moments use blocks of an eighth of the best block (three halvings). A source is
# then a few blocks wide, so the time does not depend on its number of pixels.
_FINER_LEVELS = 3
# First width (sigma) of the weight as a fraction of the best block, and the smallest
# width in blocks: a narrower weight stays on one block.
_FIRST_WIDTH = 0.25
_MIN_WIDTH = 0.7
# Each iteration halves the error of the widths.
_MOMENT_ITERATIONS = 15
# A source is subtracted out to this number of sigmas.
_SUBTRACT_SIGMAS = 5.0
_WEIGHT_SIGMAS = 4.0


def find_gaussians(plane: np.ndarray, n_components: int) -> np.ndarray:
    """Estimate the position and the shape of the Gaussian sources of a plane.

    The sources are found one after the other. The function searches blocks of 1, 2, 4,
    ... pixels for the highest ratio of signal to noise, which gives the place and the
    approximate size of a source, also when no pixel of it is above the noise. It then
    measures the source with adaptive moments and subtracts it from the plane.

    Parameters
    ----------
    plane : np.ndarray
        Image plane ``(rows, columns)`` with a background of zero. Pixels that are not
        finite are not used. Changed in place: they become zero, and the sources are
        subtracted.
    n_components : int
        Number of sources.

    Returns
    -------
    np.ndarray
        Table with one row ``[amplitude, column, row, sigma_major, sigma_minor, theta]``
        for each source, the brightest first. The positions and widths are in pixels,
        the angle in radians from the direction of the columns (+x) to that of the rows
        (+y).
    """
    valid = np.isfinite(plane)
    plane[~valid] = 0.0
    sources = []
    for _ in range(n_components):
        source = _measure_brightest(_block_levels(plane, valid))
        _subtract(plane, valid, source)
        sources.append(source)
    return np.array(sorted(sources, reverse=True))


def _block_levels(
    plane: np.ndarray, valid: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the sum and the number of valid pixels in blocks of 1, 2, 4, ... pixels."""
    levels = [(plane, valid)]
    while min(levels[-1][0].shape) >= 4:
        levels.append(tuple(_halve(values) for values in levels[-1]))
    return levels


def _halve(values: np.ndarray) -> np.ndarray:
    """Return the sums of blocks of 2 x 2 elements."""
    rows, columns = (np.arange(0, size, 2) for size in values.shape)
    half = np.add.reduceat(values, rows, axis=0, dtype=float)
    return np.add.reduceat(half, columns, axis=1)


def _measure_brightest(
    levels: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, ...]:
    """Measure the source with the highest ratio of signal to noise."""
    peaks = []
    for total, count in levels:
        # The sum over one pixel is its value; this saves an array of the size of the plane.
        ratio = (
            total if total is levels[0][0] else total / np.sqrt(np.maximum(count, 1))
        )
        index = np.unravel_index(np.argmax(ratio), ratio.shape)
        peaks.append((ratio[index], index))
    best = max(range(len(levels)), key=lambda level: peaks[level][0])

    # The center of a block at the edge can be outside the plane.
    level = max(best - _FINER_LEVELS, 0)
    total, count = levels[level]
    ratio_of_sizes = 2 ** (best - level)
    row, column = (
        min((index + 0.5) * ratio_of_sizes - 0.5, size - 1)
        for index, size in zip(peaks[best][1], total.shape, strict=True)
    )
    amplitude, column, row, *shape = _adaptive_moments(
        total, count, column, row, _FIRST_WIDTH * ratio_of_sizes
    )

    # Convert blocks to pixels. The mean over a block makes the source wider by the
    # variance of the pixel positions in the block, and its peak lower.
    size = 2**level
    column, row = ((center + 0.5) * size - 0.5 for center in (column, row))
    cxx, cxy, cyy = np.multiply(covariance_from_gaussian(*shape), size**2)
    variance = (size**2 - 1) / 12
    sigma_major, sigma_minor, theta = map(
        float, gaussian_from_covariance(cxx - variance, cxy, cyy - variance)
    )
    amplitude *= shape[0] * shape[1] * size**2 / (sigma_major * sigma_minor)
    return amplitude, column, row, sigma_major, sigma_minor, theta


def _window(
    column: float, row: float, radius: float, shape: tuple[int, int]
) -> tuple[tuple[slice, slice], np.ndarray, np.ndarray]:
    """Return the part of a plane around a position, and its columns and rows."""
    window = tuple(
        slice(max(int(center - radius), 0), min(int(center + radius) + 2, size))
        for center, size in zip((row, column), shape, strict=True)
    )
    rows, columns = (np.arange(part.start, part.stop) for part in window)
    return window, columns, rows[:, None]


def _adaptive_moments(
    total: np.ndarray, count: np.ndarray, column: float, row: float, width: float
) -> tuple[float, ...]:
    """Measure one source with moments that have a Gaussian weight.

    The weight takes the position and the shape of the source: the product of two equal
    Gaussians has half of their covariance, so twice the measured covariance is the
    next weight. Noise and other sources far from the center thus have little influence.

    Parameters
    ----------
    total, count : np.ndarray
        Sum and number of the valid pixels in each block.
    column, row, width : float
        Position and sigma of the first weight, in blocks.

    Returns
    -------
    tuple of float
        ``(amplitude, column, row, sigma_major, sigma_minor, theta)``, in blocks.
    """
    widest = max(total.shape)
    sigma_major = sigma_minor = max(width, _MIN_WIDTH)
    theta = 0.0
    amplitude = max(
        total[int(row), int(column)] / max(count[int(row), int(column)], 1), 0.0
    )
    for _ in range(_MOMENT_ITERATIONS):
        window, x, y = _window(column, row, _WEIGHT_SIGMAS * sigma_major, total.shape)
        weight = gaussian_2d(x, y, 1.0, column, row, sigma_major, sigma_minor, theta)
        weighted = weight * total[window]
        flux = weighted.sum()
        if flux <= 0.0:
            break
        np.square(weight, out=weight)
        weight *= count[window]
        amplitude = flux / weight.sum()
        x = x - column
        y = y[:, 0] - row
        along_x, along_y = weighted.sum(axis=0) / flux, weighted.sum(axis=1) / flux
        dx, dy = along_x @ x, along_y @ y
        cxx, cyy = along_x @ x**2 - dx**2, along_y @ y**2 - dy**2
        cxy = y @ weighted @ x / flux - dx * dy
        sigmas_and_theta = gaussian_from_covariance(2 * cxx, 2 * cxy, 2 * cyy)
        sigma_major, sigma_minor, theta = map(float, sigmas_and_theta)
        sigma_major, sigma_minor = np.clip(
            (sigma_major, sigma_minor), _MIN_WIDTH, widest
        )
        column = np.clip(column + dx, 0, total.shape[1] - 1)
        row = np.clip(row + dy, 0, total.shape[0] - 1)
    return tuple(map(float, (amplitude, column, row, sigma_major, sigma_minor, theta)))


def _subtract(plane: np.ndarray, valid: np.ndarray, source: tuple[float, ...]) -> None:
    """Subtract a source from the valid pixels of ``plane``. Changed in place."""
    _, column, row, sigma_major, _, _ = source
    window, x, y = _window(column, row, _SUBTRACT_SIGMAS * sigma_major, plane.shape)
    part = plane[window]
    np.subtract(part, gaussian_2d(x, y, *source), out=part, where=valid[window])
