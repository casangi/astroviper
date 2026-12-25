"""Tests for astroviper.processing_functions.coordinates.observatories."""

import numpy as np
import pytest

from astroviper.processing_functions.coordinates.observatories import (
    default_parallactic_angle_site,
    observatory_position,
)


def test_the_mounts_of_the_vla_and_the_atca_are_parallel():
    for telescope_name, site in [
        ("VLA", "array"),
        ("evla", "array"),
        ("ATCA", "array"),
        ("ALMA", "antenna"),
        ("NGVLA", "antenna"),
        ("NOWHERE", "antenna"),
    ]:
        assert default_parallactic_angle_site(telescope_name) == site


def test_observatory_position_fallback():
    with pytest.raises(ValueError):
        observatory_position("NOWHERE")
    pos = observatory_position(
        "NOWHERE", antenna_position=np.array([[0, 0, 0], [2, 2, 2.0]])
    )
    np.testing.assert_allclose(pos, [1, 1, 1])
