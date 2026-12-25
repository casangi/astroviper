"""The beam model and the mount of each antenna. The tests of the simulator's
application have the other checks."""

import numpy as np
import pytest

from astroviper.processing_functions.antenna_beams.beam_checks import (
    beam_model_of_antennas,
    check_mounts,
)

NAMES = np.array(["ea01", "ea05", "ea12"])


@pytest.mark.parametrize(
    "beam_model_map, n_beam_model, expected",
    [
        ([1, 0, 1], 2, [1, 0, 1]),
        ({"ea12": 2, "ea28": 5, "ea05": 0, "ea01": np.int64(1)}, 3, [1, 0, 2]),
        (None, 1, [0, 0, 0]),
    ],
    ids=["numbers", "names", "one model"],
)
def test_every_antenna_has_its_model(beam_model_map, n_beam_model, expected):
    found = beam_model_of_antennas(beam_model_map, NAMES, n_beam_model)
    assert found.dtype == np.int64
    np.testing.assert_array_equal(found, expected)


@pytest.mark.parametrize(
    "beam_model_map, message",
    [
        (None, "There are 2 beam models: beam_model_map must"),
        ({"ea05": 1, "ea28": 0}, r"the antennas \['ea01', 'ea12'\]"),
        ({"ea01": -1, "ea05": 1, "ea12": 0.5}, r"0 \.\. 1 .*{'ea01': -1, 'ea12': 0\.5}"),
        ([0, 1, 2], r"0 \.\. 1 .*{'ea12': 2}"),
        ([0, 1], "each of the 3 antennas"),
    ],
)  # fmt: skip
def test_antennas_without_a_model_are_named(beam_model_map, message):
    with pytest.raises(ValueError, match=message):
        beam_model_of_antennas(beam_model_map, NAMES, 2)


def test_mounts_that_the_beams_and_the_pointings_need():
    """An aperture model has the axes of an altitude azimuth mount. An antenna that
    does not point at the phase centre must have receptors with a known orientation."""
    mount = np.array(["ALT-AZ", "EQUATORIAL", "X-Y"])
    models = [{"kind": "aperture"}, {"kind": "analytic"}]
    pointing_ra_dec = np.zeros((1, 3, 2))
    check_mounts(mount, None, models, np.array([0, 1, 1]))
    check_mounts(mount[:2], pointing_ra_dec, models, np.array([0, 1]))
    with pytest.raises(ValueError, match=r"aperture model .* got \['EQUATORIAL'\]"):
        check_mounts(mount, None, models, np.array([0, 0, 1]))
    with pytest.raises(ValueError, match=r"pointing_ra_dec .* got \['X-Y'\]"):
        check_mounts(mount, pointing_ra_dec, models, np.array([0, 1, 1]))
