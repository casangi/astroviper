"""Tests for the thermal noise of the simulator."""

import numpy as np
import pytest

from astroviper.processing_functions.simulation.calculate_noise import (
    DEFAULT_NOISE_PARAMS,
    resolve_noise_params,
)


@pytest.mark.parametrize(
    "noise_params, error, message",
    [
        ({"t_reciever": 100.0}, ValueError, "unknown keys .'t_reciever'."),
        ({"mode": "simplenoise"}, ValueError, "tsys-manual"),
        ({"t_receiver": "50"}, TypeError, "t_receiver"),
        ({"t_receiver": np.nan}, ValueError, "t_receiver"),
        ({"t_atmos": -1.0}, ValueError, "t_atmos.* negative"),
        ({"ant_efficiency": 0.0}, ValueError, "ant_efficiency.* strictly positive"),
        ({"random_seed": -1}, ValueError, "random_seed"),
        ({"random_seed": 1.5}, ValueError, "random_seed"),
    ],
)
def test_noise_parameters_that_give_no_noise_are_refused(noise_params, error, message):
    with pytest.raises(error, match=message):
        resolve_noise_params(noise_params)


def test_noise_parameters_that_are_not_given_have_their_defaults():
    assert resolve_noise_params(None) is None
    given = {"t_receiver": 0, "random_seed": np.int64(3)}
    assert resolve_noise_params(given) == {**DEFAULT_NOISE_PARAMS, **given}
