"""Fluxes of the four correlations."""

import numpy as np
import pytest

from astroviper.processing_functions.visibility_prediction.component_flux import (
    as_correlation_flux,
)


def test_cross_hands_are_complex_conjugates():
    i, q, u, v = 2.0, 0.3, -0.4, 0.25
    flux = np.array([i + q, u + 1j * v, u - 1j * v, i - q])  # linear feeds
    out = as_correlation_flux(flux)
    assert out.dtype == np.complex128
    np.testing.assert_array_equal(out, flux)
    # complex input without any imaginary part becomes real; real input is unchanged
    assert as_correlation_flux(flux.real + 0j).dtype == np.float64
    assert as_correlation_flux([1.0, 0.2, 0.2, 0.5]).dtype == np.float64
    with pytest.raises(ValueError, match="complex conjugates"):
        as_correlation_flux([1.0, 0.2 + 0.1j, 0.2 + 0.1j, 1.0])
    # real cross hands that differ would be an imaginary V (linear) or U (circular)
    with pytest.raises(ValueError, match=r"complex conjugates.*got \[1\. *0\.1 0\.3 1\. *\]"):  # fmt: skip
        as_correlation_flux([[1.0, 0.2, 0.2, 1.0], [1.0, 0.1, 0.3, 1.0]])
    with pytest.raises(ValueError, match="parallel-hand"):
        as_correlation_flux([1.0 + 0.1j, 0.2, 0.2, 1.0])
    with pytest.raises(ValueError, match="four correlations"):
        as_correlation_flux(1.0 + 1j)
