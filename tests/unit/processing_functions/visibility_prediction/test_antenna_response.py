"""The angles of the antennas against vectors, and what is refused."""

import numpy as np
import pytest

from astroviper.processing_functions.antenna_beams.beam_models import (
    read_beam_polynomial_coefficients,
)
from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    ANTENNA_ANGLES,
    make_antenna_response,
    mean_antenna_response,
    select_antenna_response,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

FREQUENCY = np.array([1.0e9, 1.4e9, 2.0e9])
DISC = {"func": "airy", "dish_diameter": 25.0, "max_rad_1GHz": 0.02}


def _arguments():
    """Two times and three antennas, each with its own zenith, pointing and receptors."""
    rng = np.random.default_rng(2)
    phase_center = np.array([[1.0, 0.9], [1.1, 0.8]])
    return {
        "polarization": ["RR", "LL"],
        "phase_center_ra_dec": phase_center,
        "pointing_ra_dec": phase_center[:, None] + rng.uniform(-0.1, 0.1, (2, 3, 2)),
        "zenith_direction": exact.unit_vector(
            phase_center[:, None] + rng.uniform(-0.6, 0.6, (2, 3, 2))
        ),
        "beam_model_map": np.array([1, 0, 1]),
        "packed_beam_models": pack_beam_models([DISC, DISC], FREQUENCY),
        "mueller_selection": [5, 0, 5],
        "antenna_receptor_angle": np.array([0.3, -1.2, 2.0]),
    }


def _position_angle(vector, direction):
    north, east = exact.north_and_east(direction)
    return np.arctan2(vector @ east, vector @ north)


@pytest.mark.parametrize("pointing", ["own", "phase centre"])
def test_angles_are_those_of_the_vectors(pointing):
    arguments = _arguments()
    if pointing == "phase centre":
        arguments["pointing_ra_dec"] = None
    response = make_antenna_response(**arguments)
    centers = exact.unit_vector(arguments["phase_center_ra_dec"])
    angles = ("parallactic_angle", "receptor_position_angle", "corrected_angle")
    for t in range(2):
        for a in range(3):
            zenith = arguments["zenith_direction"][t, a]
            direction = centers[t]
            if pointing == "own":
                direction = exact.unit_vector(arguments["pointing_ra_dec"][t, a])
            receptor_angle = arguments["antenna_receptor_angle"][a]
            expected = [
                _position_angle(exact.receptor_vectors(d, zenith, angle)[0], d)
                for d, angle in (
                    (direction, 0.0),
                    (direction, receptor_angle),
                    (centers[t], receptor_angle),
                )
            ]
            for name, value in zip(angles, expected, strict=True):
                turn = np.exp(1j * (response[name][t, a] - value))
                assert abs(turn - 1.0) < 1e-13, name
            elevation = np.arcsin(direction @ zenith)
            assert abs(response["elevation"][t, a] - elevation) < 1e-13


def test_the_rest_of_the_response():
    arguments = _arguments()
    response = make_antenna_response(**arguments)
    assert response["beam_models"] is arguments["packed_beam_models"]
    for name, expected in {
        "correlation_index": [0, 3],
        "mueller_selection": [0, 5],
        "beam_model_map": [1, 0, 1],
        "pointing_ra_dec": arguments["pointing_ra_dec"],
        "phase_center_ra_dec": arguments["phase_center_ra_dec"],
        "circular_receptors": True,
    }.items():
        np.testing.assert_array_equal(response[name], expected)
    fixed = make_antenna_response(
        **{
            **arguments,
            "polarization": ["YX", "XX"],
            "phase_center_ra_dec": [1.0, 0.9],  # of all times
            "pointing_ra_dec": None,
            "antenna_receptor_angle": None,
        }
    )
    assert fixed["corrected_angle"].shape == (2, 3)
    np.testing.assert_array_equal(fixed["corrected_angle"], fixed["parallactic_angle"])
    np.testing.assert_array_equal(fixed["correlation_index"], [2, 0])
    assert not fixed["circular_receptors"]


def test_a_fixed_phase_center_has_one_row():
    """Also if it is given for each time."""
    arguments = _arguments()
    center = arguments["phase_center_ra_dec"][:1]
    once, for_each_time = (
        make_antenna_response(**{**arguments, "phase_center_ra_dec": given})
        for given in (center, np.repeat(center, 2, axis=0))
    )
    assert for_each_time["phase_center_ra_dec"].shape == (1, 2)
    for name, values in once.items():
        if isinstance(values, np.ndarray):
            np.testing.assert_array_equal(for_each_time[name], values, err_msg=name)


@pytest.mark.parametrize(
    "changed, message",
    [
        ({"zenith_direction": np.ones((2, 2, 3))}, r"zenith_direction must have shape .* = \[2, 3, 3\]"),
        ({"phase_center_ra_dec": np.ones((3, 2))}, r"phase_center_ra_dec must have shape .* = \[2 \| 1, 2\]"),
        ({"pointing_ra_dec": np.ones((2, 2, 2))}, "pointing_ra_dec must have shape"),
        ({"antenna_receptor_angle": np.ones(2)}, r"antenna_receptor_angle must have shape \[n_antenna\] = \[3\]"),
        ({"beam_model_map": [0, 1, 2]}, r"must have an index 0 \.\. 1 of a beam model"),
        ({"mueller_selection": [16]}, "0 to 15"),
    ],
)  # fmt: skip
def test_unusable_arguments_are_refused(changed, message):
    with pytest.raises(ValueError, match=message):
        make_antenna_response(**{**_arguments(), **changed})


@pytest.mark.parametrize("pointing", ["own", "phase centre"])
@pytest.mark.parametrize("n_phase_center", [1, 2])
def test_some_times_and_antennas(n_phase_center, pointing):
    """The response is the one that is made for them alone."""
    arguments = _arguments()
    arguments["phase_center_ra_dec"] = arguments["phase_center_ra_dec"][:n_phase_center]
    if pointing == "phase centre":
        arguments["pointing_ra_dec"] = None
    times, antennas = np.array([1]), np.array([2, 0])
    found = select_antenna_response(make_antenna_response(**arguments), times, antennas)
    if n_phase_center == 2:
        arguments["phase_center_ra_dec"] = arguments["phase_center_ra_dec"][times]
    for name in ("pointing_ra_dec", "zenith_direction"):
        if arguments[name] is not None:
            arguments[name] = arguments[name][np.ix_(times, antennas)]
    for name in ("beam_model_map", "antenna_receptor_angle"):
        arguments[name] = arguments[name][antennas]
    expected = make_antenna_response(**arguments)
    assert found.keys() == expected.keys()
    for name in expected.keys() - {"beam_models"}:
        np.testing.assert_array_equal(found[name], expected[name], err_msg=name)


def test_some_channels():
    """The beam models are those that are packed for these channels alone."""
    models = [
        DISC,
        read_beam_polynomial_coefficients("EVLA_"),
        as_dataset(aperture_model(1), ["RR", "RL", "LR", "LL"]),
    ]
    arguments = {**_arguments(), "beam_model_map": np.array([1, 0, 2])}
    frequency, channels = np.array([1.05e9, 1.3e9, 1.45e9]), np.array([2, 0])
    arguments["packed_beam_models"] = pack_beam_models(models, frequency)
    response = make_antenna_response(**arguments)
    found = select_antenna_response(response, channels=channels)["beam_models"]
    for one, other in zip(
        found, pack_beam_models(models, frequency[channels]), strict=True
    ):
        assert one.keys() == other.keys()
        for name in one:
            np.testing.assert_array_equal(one[name], other[name], err_msg=name)


def test_mean_antennas():
    """Each mean is half way between two directions, some of them on both sides of the
    angle 0. The antennas 0 and 2 have the last of three models."""
    pi = np.pi
    response = {
        **make_antenna_response(**_arguments()),
        "beam_model_map": np.array([2, 0, 2]),
        "beam_models": ["first", "without an antenna", "last"],
        "phase_center_ra_dec": np.array([[0.1, 0.0], [2 * pi - 0.3, 0.0]]),
        "pointing_ra_dec": np.array(
            [
                [[0.2, 0.0], [1.0, 0.5], [2 * pi - 0.3, 0.0]],
                [[0.6, 0.0], [2.0, -0.5], [0.5, 0.4]],
            ]
        ),
        **dict.fromkeys(ANTENNA_ANGLES, np.array([[3.0, 0.5, -3.1], [2.8, 0.7, 2.0]])),
    }
    mean = mean_antenna_response(response)
    assert mean["beam_models"] == ["first", "last"]
    np.testing.assert_array_equal(mean["beam_model_map"], [0, 1])
    np.testing.assert_allclose(mean["pointing_ra_dec"][0], [[1.0, 0.5], [-0.05, 0.0]], atol=1e-14)  # fmt: skip
    for name in ANTENNA_ANGLES:
        np.testing.assert_allclose(mean[name], [[0.5, pi - 0.05], [0.7, 2.4]])

    # The direction of an antenna without weight may not be known.
    weight = np.array([[1.0, 2.0, 0.0], [1.0, 2.0, 0.0]])
    for name in ("pointing_ra_dec", *ANTENNA_ANGLES):
        response[name][:, 2] = np.nan
    mean = mean_antenna_response(response, weight, np.array([0, 0]))
    np.testing.assert_allclose(mean["phase_center_ra_dec"], [[-0.1, 0.0]], atol=1e-14)
    np.testing.assert_allclose(mean["pointing_ra_dec"], [[[1.5, 0.0], [0.4, 0.0]]], atol=1e-14)  # fmt: skip
    for name in ANTENNA_ANGLES:
        np.testing.assert_allclose(mean[name], [[0.6, 2.9]])

    with pytest.raises(ValueError, match=r"weight must have shape .* = \[2, 3\]"):
        mean_antenna_response(response, weight[0])
