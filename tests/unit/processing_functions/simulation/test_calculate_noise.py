"""Tests for the thermal noise of the simulator."""

import numpy as np
import pytest

from astroviper.processing_functions.simulation.calculate_noise import (
    DEFAULT_NOISE_PARAMS,
    calculate_noise,
    calculate_noise_sigma,
    resolve_noise_params,
)

DISHES = [25.0, 12.0]  # m
CHANNEL_WIDTH, INTEGRATION_TIME = 100.0, 0.5  # 50 samples
PARAMS = {"t_receiver": 30.0, "corr_efficiency": 1.0, "quantization_efficiency": 1.0}
ANTENNA1, ANTENNA2 = np.array([0, 0, 1]), np.array([0, 1, 1])
AUTO = [0, 2]


@pytest.mark.parametrize(
    "noise_params, error, message",
    [
        ({"t_reciever": 100.0}, ValueError, "unknown keys .'t_reciever'."),
        ({"mode": "simplenoise"}, ValueError, "tsys-manual"),
        ({"t_receiver": "50"}, TypeError, "t_receiver"),
        ({"t_receiver": np.nan}, ValueError, "t_receiver"),
        ({"t_atmos": -1.0}, ValueError, "t_atmos.* negative"),
        ({"ant_efficiency": 0.0}, ValueError, "ant_efficiency.* strictly positive"),
        ({"ant_efficiency": 80.0}, ValueError, "ant_efficiency.* above 1: 80.0"),
        ({"t_receiver": 0, "t_atmos": 0, "t_cmb": 0}, ValueError, "system temperature"),
        ({"random_seed": -1}, ValueError, "random_seed"),
        ({"random_seed": 1.5}, ValueError, "random_seed"),
    ],
)
def test_noise_parameters_that_give_no_noise_are_refused(noise_params, error, message):
    with pytest.raises(error, match=message):
        calculate_noise_sigma(
            DISHES, 0, 1, CHANNEL_WIDTH, INTEGRATION_TIME, noise_params
        )


@pytest.mark.parametrize("value", [0.0, -3.0, np.nan, np.inf])
@pytest.mark.parametrize(
    "name", ["dish_diameter_per_antenna", "channel_width", "integration_time"]
)
def test_quantities_that_give_no_noise_are_refused(name, value):
    quantities = {
        "dish_diameter_per_antenna": DISHES,
        "channel_width": CHANNEL_WIDTH,
        "integration_time": INTEGRATION_TIME,
    }
    quantities[name] = [25.0, value] if name == "dish_diameter_per_antenna" else value
    with pytest.raises(ValueError, match=name):
        calculate_noise_sigma(antenna1=0, antenna2=1, noise_params=PARAMS, **quantities)


def test_noise_parameters_that_are_not_given_have_their_defaults():
    assert resolve_noise_params(None) is None
    given = {"t_receiver": 0, "random_seed": np.int64(3)}
    assert resolve_noise_params(given) == {**DEFAULT_NOISE_PARAMS, **given}


def noise_of(shape, **kwargs):
    return calculate_noise(
        shape, DISHES, ANTENNA1, ANTENNA2, CHANNEL_WIDTH, INTEGRATION_TIME, PARAMS,
        random_seed=4, **kwargs,
    )  # fmt: skip


def correlator(n_trial):
    """``[n_trial, n_baseline, (XX, XY, YX, YY)]`` from complex voltages with the system noise power."""
    t_sys = 30.0 + 250.0 * (1 - 0.85) + 2.725  # K
    area = 0.8 * np.pi * np.square(DISHES) / 4
    power = 2 * 1.380649e-23 * t_sys / area * 1e26  # Jy
    rng = np.random.default_rng(8)
    shape = (n_trial, round(CHANNEL_WIDTH * INTEGRATION_TIME), 2, 2)
    voltage = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    voltage *= np.sqrt(power / 2)[:, None]  # [trial, sample, antenna, receptor]
    products = np.einsum("tsap,tsbq->tabpq", voltage, voltage.conj()) / shape[1]
    return products[:, ANTENNA1, ANTENNA2].reshape(n_trial, 3, 4)


def test_noise_has_the_statistics_of_a_correlator():
    truth = correlator(8000)
    noise, weight, sigma = noise_of((40, 3, 200, 4), auto_correlations=True)
    np.testing.assert_allclose(noise.real.std((0, 2)), truth.real.std(0), rtol=0.05)
    for parallel_hand in (0, 3):  # XX, YY
        np.testing.assert_array_equal(noise.imag[:, AUTO, :, parallel_hand], 0.0)
    # The reference forms V * conj(V) in complex arithmetic, so its imaginary
    # part can have roundoff at the scale of the autocorrelation power.
    roundoff = np.finfo(truth.real.dtype).eps * truth.real[:, AUTO].max()
    np.testing.assert_allclose(
        noise.imag.std((0, 2)), truth.imag.std(0), rtol=0.05, atol=roundoff
    )
    np.testing.assert_allclose(sigma[0, :, 0], truth.real.std(0), rtol=0.03)
    np.testing.assert_array_equal(weight, 1 / sigma**2)
    # the two cross hands of an autocorrelation are products of the same voltages
    np.testing.assert_array_equal(noise[:, AUTO, :, 2], noise[:, AUTO, :, 1].conj())
    np.testing.assert_allclose(truth[:, AUTO, 2], truth[:, AUTO, 1].conj())
    normalized = (noise / sigma)[:, AUTO][..., :3]
    pairs = [normalized[..., 0].real, normalized[..., 1].real, normalized[..., 1].imag]
    correlation = np.corrcoef([p.ravel() for p in pairs])
    np.testing.assert_allclose(correlation, np.eye(3), atol=0.04)


def test_autocorrelations_change_nothing_else():
    shape = (3, 3, 5, 4)
    whole = noise_of(shape, auto_correlations=True)
    for array, without in zip(whole, noise_of(shape), strict=True):
        np.testing.assert_array_equal(array[:, 1], without[:, 1])
    block = noise_of(
        (2, 3, 3, 4), auto_correlations=True, time_index_offset=1, frequency_index_offset=2
    )  # fmt: skip
    for array, part in zip(whole, block, strict=True):
        np.testing.assert_array_equal(array[1:, :, 2:], part)


def test_correlations_are_known_by_their_index():
    def ratio(n_polarization, polarization_index=None):
        """sigma of the first autocorrelation in units of that of its cross hands, and which are real."""
        noise, _, sigma = noise_of(
            (2, 3, 2, n_polarization),
            auto_correlations=True,
            polarization_index=polarization_index,
        )
        cross_hand = noise_of((1, 3, 1, 1))[2][0, 0, 0, 0]
        return sigma[0, 0, 0] / cross_hand, ~noise[:, 0].imag.any((0, 1))

    root2 = np.sqrt(2)
    for index, sigma in (([3, 2, 1, 0], [root2, 1, 1, root2]), ([0, 1], [root2, 1]),
                         ([2], [1]), ([0, 1, 3], [root2, 1, root2])):  # fmt: skip
        got, is_real = ratio(len(index), index)
        np.testing.assert_allclose(got, sigma, rtol=1e-14)
        np.testing.assert_array_equal(is_real, np.isin(index, (0, 3)))
    for n_polarization in (1, 2, 3):  # they can be any of the four
        with pytest.raises(ValueError, match="needs polarization_index"):
            ratio(n_polarization)
    for index in ([0, 0], [0, 4], [0], [0, 1, 1]):
        with pytest.raises(ValueError, match=r"polarization_index must be 2.*got \[0"):
            ratio(2, index)
