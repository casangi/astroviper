"""The sum of an array that is never in memory as a whole, with the bits of ``numpy.sum``."""

import numpy as np

# Most values of a part that is in memory. NumPy itself divides an array down to 128 values.
_PART_VALUES = 1 << 15


class PairwiseSum:
    """Add the values of an array piece by piece, as ``numpy.sum`` adds them all at once.

    NumPy adds the two halves of a long array on their own, and each half in the same way. So
    the rounding depends on the number of values. Here the pieces, which can have any size,
    fill the halves of the halves one after the other.

    Parameters
    ----------
    n : int
        Number of values of the whole array.
    """

    def __init__(self, n):
        self._n = n
        self._sizes = sizes_of_parts(n)
        self._sums = []
        self._part = np.empty(min(n, _PART_VALUES))
        self._n_filled = 0

    def add(self, values):
        """Take the next values of the array.

        Parameters
        ----------
        values : numpy.ndarray, [n_value]
            Added in double precision.
        """
        while len(values):
            size = self._sizes[len(self._sums)]
            stop = min(size, self._n_filled + len(values))
            n_value = stop - self._n_filled
            self._part[self._n_filled : stop] = values[:n_value]
            self._n_filled = stop
            if stop == size:
                self._sums.append(float(np.sum(self._part[:size])))
                self._n_filled = 0
            values = values[n_value:]

    def result(self):
        """The sum of all ``n`` values.

        Returns
        -------
        float

        Raises
        ------
        ValueError
            If :meth:`add` did not get ``n`` values.
        """
        n_added = sum(self._sizes[: len(self._sums)]) + self._n_filled
        if n_added != self._n:
            raise ValueError(f"Got {n_added} of {self._n} values.")
        return sum_of_parts(self._n, self._sums)


def sizes_of_parts(n):
    """How many values each part of an array has whose sum can be calculated on its own.

    Parameters
    ----------
    n : int
        Number of values of the whole array.

    Returns
    -------
    list of int
        In the order of the array.
    """
    if n <= _PART_VALUES:
        return [n] if n else []
    return [size for half in _halves(n) for size in sizes_of_parts(half)]


def sum_of_parts(n, sums):
    """The sum of an array, as ``numpy.sum`` rounds it, from the sums of its parts.

    Parameters
    ----------
    n : int
        Number of values of the whole array.
    sums : sequence of float
        ``numpy.sum`` of each part of :func:`sizes_of_parts`.

    Returns
    -------
    float
    """
    return _sum_of_halves(n, iter(sums)) if n else 0.0


def _halves(n):
    """How NumPy divides ``n`` values: the first half is a multiple of 8."""
    first = n // 2 // 8 * 8
    return first, n - first


def _sum_of_halves(n, sums):
    if n <= _PART_VALUES:
        return next(sums)
    first, second = _halves(n)
    return _sum_of_halves(first, sums) + _sum_of_halves(second, sums)
