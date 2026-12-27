"""The variable of the Taylor terms."""

from fractions import Fraction

import numpy as np
import pytest

from astroviper.processing_functions.imaging.utils.taylor_planes import (
    largest_rotation_measure,
    taylor_variable,
)


def test_the_difference_from_the_reference_frequency_is_right_to_the_last_bit():
    """``frequency / reference_frequency - 1`` would be wrong in its last digits."""
    frequency = np.random.default_rng(4).uniform(2e9, 4e9, 50)
    reference = 3.07e9
    exact = [
        float((Fraction(value) - Fraction(reference)) / Fraction(reference))
        for value in frequency
    ]
    np.testing.assert_array_equal(taylor_variable(frequency, reference), exact)
    assert np.any(frequency / reference - 1.0 != exact)


def test_the_logarithm_of_the_frequency():
    x = taylor_variable([1e9, 2e9, 6e9], 2e9, "log_frequency")
    np.testing.assert_allclose(x, [-np.log(2.0), 0.0, np.log(3.0)], rtol=1e-15)
    with pytest.raises(ValueError, match="must be one of .*, got 'wavelength'"):
        taylor_variable([1e9], 2e9, "wavelength")


@pytest.mark.parametrize("name", ["frequency", "log_frequency"])
@pytest.mark.parametrize("n_terms, approximate", [(1, 1.1), (2, 4.1), (3, 16.2)])
def test_the_largest_rotation_measure(n_terms, approximate, name):
    """Between 2 and 4 GHz, with weights. The best polynomials for Q and U have the error
    that was asked for; the numbers are known for equal weights."""
    frequency = np.linspace(2e9, 4e9, 200)
    limit = largest_rotation_measure(frequency, n_terms, 0.01)
    assert limit == pytest.approx(approximate, rel=0.05)

    weight = np.random.default_rng(1).uniform(0.0, 1.0, frequency.size)
    weight[:20] = 0.0
    limit = largest_rotation_measure(frequency, n_terms, 0.01, name, weight)
    linear = np.exp(2j * limit * (299792458.0 / frequency) ** 2)
    x = taylor_variable(frequency, 2.9e9, name)
    fit = np.polynomial.polynomial.polyfit(x, linear, n_terms - 1, w=np.sqrt(weight))
    squared = np.abs(linear - np.polynomial.polynomial.polyval(x, fit)) ** 2
    assert np.sqrt(np.average(squared, weights=weight)) == pytest.approx(0.01, rel=1e-6)


def test_as_many_terms_as_channels_have_no_largest_rotation_measure():
    assert largest_rotation_measure([2e9, 3e9, 4e9], 3, 0.01) == np.inf
    assert (
        largest_rotation_measure([2e9, 3e9, 4e9], 2, 0.01, weight=[1, 0, 1]) == np.inf
    )
