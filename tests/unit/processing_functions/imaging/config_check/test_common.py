"""Type, units, and scalar contracts of the shared validation helpers."""

import astropy.units as u
import pytest

from astroviper.processing_functions.imaging.config_check.common import (
    require_integer,
)
from astroviper.utils.value_checks import require_finite_real


def test_unit_bearing_values_are_not_silently_interpreted_as_si():
    value = 1.0 * u.GHz
    with pytest.raises(TypeError, match="plain numerical SI"):
        require_finite_real("reference_frequency", value, positive=True, scalar=True)
    assert value.unit == u.GHz and value.value == 1.0


@pytest.mark.parametrize(
    "value, error, message",
    [
        (2.5, TypeError, "^n must be an integer, got 2.5"),
        (True, TypeError, "^n must be an integer, got True"),
        (-2, ValueError, "^n must be >= 1, or -1, got -2"),
    ],
)
def test_the_error_of_an_integer_has_its_value(value, error, message):
    with pytest.raises(error, match=message):
        require_integer("n", value, minimum=1, allow_minus_one=True)
    require_integer("n", -1, minimum=1, allow_minus_one=True)
