"""Tests of the conversion of sky directions to direction cosines."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.coordinates.sky_coordinates import (
    image_direction_reference,
    skycoord_to_lm_from_wcs,
)


def test_image_direction_reference_reads_caller_frame():
    direction = xr.DataArray([1.0, 0.5], attrs={"frame": "icrs"})
    assert image_direction_reference({"phase_direction": direction}) == "icrs"
    assert (
        image_direction_reference(
            {"phase_direction": direction.values, "direction_reference": "ICRS"}
        )
        == "icrs"
    )
    with pytest.raises(ValueError, match="conflicts with phase_direction frame"):
        image_direction_reference(
            {"phase_direction": direction, "direction_reference": "fk5"}
        )


def test_skycoord_to_lm_from_wcs_maps_phase_center_to_origin():
    """The phase center should map to native ``(l, m) = (0, 0)``."""
    l_val, m_val = skycoord_to_lm_from_wcs(1.0, 0.5, (1.0, 0.5), "SIN")

    np.testing.assert_allclose(l_val, 0.0, atol=1e-12)
    np.testing.assert_allclose(m_val, 0.0, atol=1e-12)


def test_skycoord_to_lm_from_wcs_warns_for_non_sin_projection():
    """Unsupported projections should warn while reusing the SIN conversion."""
    with pytest.warns(UserWarning, match="falling back to SIN projection"):
        l_val, m_val = skycoord_to_lm_from_wcs(1.0, 0.5, (1.0, 0.5), "TAN")

    np.testing.assert_allclose(l_val, 0.0, atol=1e-12)
    np.testing.assert_allclose(m_val, 0.0, atol=1e-12)
