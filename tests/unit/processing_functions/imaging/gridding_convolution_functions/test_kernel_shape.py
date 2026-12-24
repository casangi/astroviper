"""The shape parameters and the sampling of the gridding kernels."""

import numpy as np

from astroviper.processing_functions.imaging.gridding_convolution_functions.kernel_shape import (
    ALIASING_ERROR_FLOOR,
    aliasing_error,
    max_aliasing_error,
    shape_parameters,
    table_positions,
)


def _gaussian_transform(x, support, width, scale):
    return scale * np.exp(-((np.asarray(x) * support / width) ** 2))


def _refuse(support, x0):
    raise AssertionError("the table holds this pair")


def test_shape_parameters_of_the_table_and_of_the_optimizer():
    """A pair of the table is taken as it is; another one is optimized and
    rounded to the decimals of the table."""
    table = {(7, 1.25): (3.0, 1.0)}
    listed = shape_parameters(7, 0.4, table, _refuse, _gaussian_transform)
    assert listed[:2] == (3.0, 1.0)
    x = np.linspace(0.0, 0.4, 129)
    expected = np.max(aliasing_error(lambda x: _gaussian_transform(x, 7, 3.0, 1.0), x))
    assert listed[2] == max(expected, ALIASING_ERROR_FLOOR)

    optimized = shape_parameters(
        5, 0.4, table, lambda support, x0: (3.00004, 0.99996, 0.0), _gaussian_transform
    )
    assert optimized[:2] == (3.0, 1.0)


def test_max_aliasing_error_is_not_below_the_floor():
    x = np.linspace(0.0, 0.1, 3)
    assert (
        max_aliasing_error(_gaussian_transform, (1.0, 1.0), 9, x)
        == ALIASING_ERROR_FLOOR
    )


def test_table_positions():
    positions = table_positions(4, 3)
    assert positions.shape == (8,)
    np.testing.assert_allclose(positions * 3 / 2, np.arange(8) / 4)
