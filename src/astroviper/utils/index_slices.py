"""Some places of an axis as slices: a few numbers, and a view of an array where numbers of
places make a copy."""

import numpy as np


def as_slice(places):
    """Places of an axis as a slice, if they are ascending without a gap.

    Parameters
    ----------
    places : numpy.ndarray, [n] int

    Returns
    -------
    slice or numpy.ndarray
        ``places`` itself if there is a gap.
    """
    is_run = places.size > 0 and np.array_equal(
        places, places[0] + np.arange(places.size)
    )
    return slice(int(places[0]), int(places[-1]) + 1) if is_run else places


def slices_of_places(is_used, n_beside=0, n_most=64):
    """The parts of an axis that hold all of its used places.

    Parameters
    ----------
    is_used : numpy.ndarray, [n] bool
    n_beside : int, optional
        Places on both sides of each used one that are in a part, too.
    n_most : int, optional
        Not more parts than this. If the used places have more gaps, the smallest gaps are
        in a part.

    Returns
    -------
    list of slice
        Ascending and without an overlap. Empty if no place is used.
    """
    used = np.flatnonzero(is_used)
    if not used.size:
        return []
    n_between = np.diff(used) - 1 - 2 * n_beside
    ends = np.flatnonzero(n_between > 0)
    if ends.size >= n_most:
        largest = np.argsort(-n_between[ends], kind="stable")[: n_most - 1]
        ends = np.sort(ends[largest])
    first = np.maximum(used[np.append(0, ends + 1)] - n_beside, 0)
    stop = np.minimum(used[np.append(ends, used.size - 1)] + n_beside + 1, len(is_used))
    return [slice(*part) for part in zip(first.tolist(), stop.tolist(), strict=True)]


def places_of_slices(slices):
    """What selects the places of :func:`slices_of_places` from an array.

    Parameters
    ----------
    slices : list of slice

    Returns
    -------
    slice or numpy.ndarray, [n] int
        A slice for one of them or none.
    """
    if len(slices) == 1:
        return slices[0]
    return np.r_[tuple(slices)] if slices else slice(0, 0)
