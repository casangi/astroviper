"""Chauvenet's criterion for outliers [casacore ``ChauvenetCriterionStatistics``].

The clipping of CASA ``imstat`` and ``ia.statistics`` with
``algorithm="chauvenet"`` and ``maxiter=5``.
"""

import math

import numpy as np
import scipy.special

from astroviper.processing_functions.image_analysis.image_statistics import (
    pixels_selected_by,
)
from astroviper.processing_functions.image_analysis.statistics.plane_values import (
    PlaneValues,
)

CHAUVENET_MAX_ITERATIONS = 5


def chauvenet_sample(values):
    """``values`` without the outliers of Chauvenet's criterion.

    As casacore's ``ChauvenetCriterionStatistics`` with five iterations: up
    to six passes each remove the values farther from the mean than ``z``
    standard deviations (``ddof=1``), where ``n * erfc(z / sqrt(2)) = 0.5``
    for the ``n`` values the pass starts from. The passes stop when one
    removes nothing or fewer than two values are left.

    Parameters
    ----------
    values : numpy.ndarray
        One-dimensional finite values. The arithmetic is done in their dtype.

    Returns
    -------
    numpy.ndarray
        The values kept, in their order; ``values`` itself when none is
        removed.

    Notes
    -----
    casacore's ``z`` is any value in ``[z(n), z(n + 1))``, found by bisection
    from a table, and it applies each range to all the values; here ``z`` is
    ``z(n)`` and each pass filters the values the previous one kept. The
    results differ when a value lies between the two ``z`` ranges, or when a
    later casacore range reaches a value an earlier pass removed. A value
    between the ``z`` ranges changes the later passes too: in samples of tens
    of values the kept values can differ by several and the RMS by tens of
    percent, in samples of 1000 values by one and less than 1 percent.
    """
    for _ in range(CHAUVENET_MAX_ITERATIONS + 1):
        if values.size < 2:
            break
        mean, deviation = values.mean(), values.std(ddof=1)
        distance = values - mean
        keep = np.abs(distance, out=distance) <= _z_score(values.size) * deviation
        del distance  # one copy of the values at a time
        kept = values[keep]
        if kept.size == values.size:
            break
        values = kept
    return values


def chauvenet_limits(plane, selected=None, processing_function_threads=1):
    """The limits of the values that Chauvenet's criterion leaves of a plane, without a
    copy of it.

    Parameters
    ----------
    plane : numpy.ndarray, [n_l, n_m]
        The pixels that are not NaN must be finite.
    selected : numpy.ndarray of bool, [n_l, n_m], or callable, optional
        Only these pixels
        (:func:`~astroviper.processing_functions.image_analysis.image_statistics.pixels_selected_by`).
    processing_function_threads : int, optional
        The result does not depend on it.

    Returns
    -------
    tuple of float
        The smallest and the largest value of :func:`chauvenet_sample`, which takes the same
        pixels as one array: these are the pixels between the two. The first one is above the
        second one if no pixel is left.
    """
    kind = plane.dtype.type
    low, high = kind(-np.inf), kind(np.inf)
    of_selected = None if selected is None else pixels_selected_by(selected)

    def is_left(pixels):
        values = plane[pixels]
        left = (values >= low) & (values <= high)
        if of_selected is not None:
            left &= of_selected(pixels)
        return left

    for _ in range(CHAUVENET_MAX_ITERATIONS + 1):
        values = PlaneValues(
            plane, is_left, processing_function_threads=processing_function_threads
        )
        if values.n < 2:
            break
        mean, deviation = _mean_and_deviation(values, kind)
        largest = _z_score(values.n) * deviation

        def extremes(of_group, _, mean=mean, largest=largest):
            kept = of_group[np.abs(of_group - mean) <= largest]
            if not kept.size:
                return 0, kind(np.inf), kind(-np.inf)
            return kept.size, kept.min(), kept.max()

        n_kept, lowest, highest = zip(*values.of_groups(extremes), strict=True)
        # On each side of the mean the distance grows with the value, so nothing between
        # these two is left out.
        low, high = min(lowest), max(highest)
        if sum(n_kept) == values.n:
            break
    return float(low), float(high)


def _mean_and_deviation(values, kind):
    """``numpy.mean`` and ``numpy.std`` with ``ddof=1`` of a :class:`PlaneValues`."""
    # So the divisions have double precision, as those of numpy.
    n = np.intp(values.n)
    mean = kind(values.total(values.of_groups(values.sums_of_parts)) / n)

    def squared_deviations(of_group, first):
        return values.sums_of_parts(np.square(of_group - mean), first)

    variance = kind(values.total(values.of_groups(squared_deviations)) / (n - 1))
    return mean, np.sqrt(variance)


def _z_score(n_values):
    return math.sqrt(2.0) * float(scipy.special.erfcinv(0.5 / n_values))
