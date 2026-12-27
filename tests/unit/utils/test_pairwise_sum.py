"""The sum of an array in pieces against that of NumPy."""

import numpy as np
import pytest

from astroviper.utils import pairwise_sum
from astroviper.utils.pairwise_sum import PairwiseSum


@pytest.mark.parametrize("part_values", [128, 1 << 15])
def test_the_sum_in_pieces_has_the_bits_of_numpy(part_values, monkeypatch):
    """The values have 16 orders of magnitude, so that another order has other bits."""
    monkeypatch.setattr(pairwise_sum, "_PART_VALUES", part_values)
    rng = np.random.default_rng(4)
    sizes = [0, 1, 7, 127, 128, 129, 1000, 32768, 32769, *rng.integers(1, 400_000, 30)]
    n_other = 0
    for n in sizes:
        values = rng.normal(size=n) * 10.0 ** rng.uniform(-8, 8, n)
        total = PairwiseSum(n)
        for piece in np.split(values, np.sort(rng.integers(0, n + 1, 5))):
            total.add(piece)
        assert total.result() == np.sum(values), n
        n_other += sum(values.tolist()) != np.sum(values)
    assert n_other > 20


def test_a_sum_that_misses_values_is_refused():
    total = PairwiseSum(3)
    total.add(np.ones(2))
    with pytest.raises(ValueError, match="Got 2 of 3 values"):
        total.result()
