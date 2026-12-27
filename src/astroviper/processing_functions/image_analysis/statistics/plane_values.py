"""The pixels of a plane that count, in blocks of rows."""

import numpy as np

from astroviper.processing_functions.image_analysis import image_statistics
from astroviper.utils.pairwise_sum import sizes_of_parts, sum_of_parts


class PlaneValues:
    """The pixels of a plane that count, as one long array of which only parts are made.

    ``numpy.sum`` adds the halves of the halves of an array. Each thread takes some of these,
    so the sums have the bits of those of the long array.

    Parameters
    ----------
    plane : numpy.ndarray, [n_l, n_m]
        Its NaN pixels are left out.
    selected : numpy.ndarray of bool, [n_l, n_m], or callable, optional
        Only these pixels
        (:func:`~astroviper.processing_functions.image_analysis.image_statistics.pixels_selected_by`).
    dtype : numpy.dtype or type, optional
        Precision of the values. Default: that of the plane.
    processing_function_threads : int, optional
        No result depends on it.

    Attributes
    ----------
    n : int
        How many pixels count.
    """

    def __init__(self, plane, selected=None, dtype=None, processing_function_threads=1):
        self._plane = plane
        self._selected = selected
        self._dtype = plane.dtype if dtype is None else dtype
        self._threads = processing_function_threads
        n_block = image_statistics.SCAN_BLOCK_ELEMENTS
        self._n_rows = max(1, n_block // max(1, plane.shape[1]))
        of_rows = image_statistics.in_threads(
            self._count, self._blocks(0, len(plane)), processing_function_threads
        )
        # How many pixels count in all rows before each row.
        self._n_before = np.cumsum(np.concatenate([np.zeros(1, int), *of_rows]))
        self.n = int(self._n_before[-1])
        self._ends = np.cumsum(sizes_of_parts(self.n), dtype=int)
        self._groups, first = [], 0
        for end in self._ends.tolist():
            if end - first >= n_block or end == self.n:
                self._groups.append((first, end))
                first = end

    def _blocks(self, first_row, stop_row):
        starts = range(first_row, stop_row, self._n_rows)
        return [slice(start, min(start + self._n_rows, stop_row)) for start in starts]

    def _that_count(self, rows):
        counted = ~np.isnan(self._plane[rows])
        if self._selected is not None:
            counted &= image_statistics.pixels_selected_by(self._selected)(rows)
        return counted

    def _count(self, rows):
        """How many pixels of each row count."""
        counted = self._that_count(rows)
        n = np.count_nonzero(counted)
        if n in (0, counted.size):
            return np.full(len(counted), n // len(counted))
        return np.count_nonzero(counted, axis=1)

    def _values(self, first, stop):
        """The values with these numbers."""
        n_before = self._n_before
        first_row = int(np.searchsorted(n_before, first, side="right")) - 1
        stop_row = int(np.searchsorted(n_before, stop))
        first_value = n_before[first_row]
        values = np.empty(n_before[stop_row] - first_value, dtype=self._dtype)
        for rows in self._blocks(first_row, stop_row):
            begin, end = n_before[[rows.start, rows.stop]] - first_value
            block = self._plane[rows]
            values[begin:end] = (
                block.ravel()
                if end - begin == block.size
                else block[self._that_count(rows)]
            )
        return values[first - first_value : stop - first_value]

    def of_groups(self, function):
        """What a function returns for each group of values.

        Parameters
        ----------
        function : callable
            Takes the values of a group, which it can change, and the number of the first one.

        Returns
        -------
        list
            In the order of the values.
        """

        def of_group(group):
            return function(self._values(*group), group[0])

        return list(image_statistics.in_threads(of_group, self._groups, self._threads))

    def sums_of_parts(self, values, first):
        """The sums that :meth:`total` needs of one group.

        Parameters
        ----------
        values : numpy.ndarray
            One for each value of the group.
        first : int
            The number of the first one.

        Returns
        -------
        list of float
        """
        inside = self._ends[(self._ends > first) & (self._ends < first + values.size)]
        return [part.sum() for part in np.split(values, inside - first)]

    def total(self, sums):
        """The sum over all values.

        Parameters
        ----------
        sums : sequence of list
            From :meth:`sums_of_parts`, for each group.

        Returns
        -------
        float
            As ``numpy.sum`` gives it for the long array.
        """
        return sum_of_parts(self.n, sum(sums, []))
