"""Tests of the parts of an axis as slices."""

import numpy as np
import pytest

from astroviper.utils.index_slices import as_slice, places_of_slices, slices_of_places


@pytest.mark.parametrize(
    "places, expected",
    [([4, 5, 6], slice(4, 7)), ([3], slice(3, 4)), ([1, 3], None), ([2, 1], None)],
)
def test_places_without_a_gap_are_a_slice(places, expected):
    places = np.array(places)
    result = as_slice(places)
    assert result is places if expected is None else result == expected


def test_the_parts_have_the_places_beside_the_used_ones():
    is_used = np.zeros(20, dtype=bool)
    is_used[[0, 4, 9, 10, 19]] = True
    assert slices_of_places(is_used) == [
        slice(0, 1),
        slice(4, 5),
        slice(9, 11),
        slice(19, 20),
    ]
    # Places 1 and 3 are beside used ones: the part has place 2 between them, too, only if
    # no place is left between two parts.
    assert slices_of_places(is_used, n_beside=1) == [
        slice(0, 2),
        slice(3, 6),
        slice(8, 12),
        slice(18, 20),
    ]
    assert slices_of_places(is_used, n_beside=2) == [slice(0, 13), slice(17, 20)]


def test_many_gaps_give_few_parts():
    """The largest gaps stay, and every used place is in a part."""
    is_used = np.random.default_rng(3).random(5000) < 0.02
    slices = slices_of_places(is_used, n_most=7)
    places = places_of_slices(slices)
    assert len(slices) == 7
    assert np.isin(np.flatnonzero(is_used), places).all()
    assert (np.diff(places) >= 1).all()
    gaps = np.diff(np.flatnonzero(is_used))
    left_out = [b.start - a.stop for a, b in zip(slices, slices[1:], strict=False)]
    assert sorted(left_out) == sorted(gaps - 1)[-6:]


def test_slices_of_no_place():
    assert slices_of_places(np.zeros(5, dtype=bool)) == []
    assert np.arange(5)[places_of_slices([])].size == 0
    assert places_of_slices([slice(2, 4)]) == slice(2, 4)
    assert places_of_slices([slice(0, 2), slice(3, 4)]).tolist() == [0, 1, 3]
