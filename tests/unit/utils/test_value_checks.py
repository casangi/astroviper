"""Checks of the values that a caller gives."""

import re

import numpy as np
import pytest

from astroviper.utils.value_checks import require_shape


def test_shape_of_an_array():
    """An axis has its length, or one element where the text says so."""
    sizes = {"n_source": 3, "n_time": 2}
    for shape in [(3, 2, 4), (3, 1, 4)]:
        require_shape("flux", np.ones(shape), "n_source, n_time | 1, 4", **sizes)
    for shape in [(3, 2), (3, 2, 4, 1), (1, 2, 4), (3, 3, 4), (3, 2, 1)]:
        message = (
            "flux must have shape [n_source, n_time | 1, 4] = [3, 2 | 1, 4], "
            f"got {shape}."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            require_shape("flux", np.ones(shape), "n_source, n_time | 1, 4", **sizes)
