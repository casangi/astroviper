import numpy as np
import pytest

from astroviper.processing_functions.imaging.utils.shared_planes import (
    one_of_shared_planes,
    share_equal_planes,
)


@pytest.mark.parametrize("change", [None, 1e-7, np.nan, "sign of a zero"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_planes_with_the_same_bits_become_one(dtype, change):
    """``NaN`` at the same pixel in all planes is no difference, but the sign of a zero is."""
    rng = np.random.default_rng(5)
    plane = rng.standard_normal((1, 2, 1, 6, 9)).astype(dtype)
    plane[0, 0, 0, 1, 1] = np.nan
    plane[0, 0, 0, 5, 8] = 0.0
    cube = np.repeat(plane, 4, axis=2)
    if change == "sign of a zero":
        cube[0, 0, 3, 5, 8] = -0.0
    elif change is not None:
        cube[0, 1, 3, 5, 8] += change

    shared = share_equal_planes(cube, 2)

    np.testing.assert_array_equal(shared, cube)
    if change is None:
        assert not np.shares_memory(shared, cube) and not shared.flags.writeable
        one = one_of_shared_planes(shared)
        assert one.shape == plane.shape and np.shares_memory(one, shared)
        np.testing.assert_array_equal(one, plane)
    else:
        assert shared is cube and one_of_shared_planes(cube) is cube
