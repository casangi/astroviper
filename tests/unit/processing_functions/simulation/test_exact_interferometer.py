"""The exact interferometer against closed formulas: an array that moves, the mean over a
channel and over an integration, and the sum of three channels."""

import numpy as np
import pytest

from tests.unit.processing_functions.simulation import exact_interferometer as exact

PHASE_CENTER = np.array([1.3, 0.6])
FREQUENCY = 3.0e9
# So small that it has no beam.
NO_BEAM = {"dish_diameter": 1e-9, "blockage_diameter": 0.0, "max_radius_1ghz": np.inf}
DISH = {"dish_diameter": 25.0, "blockage_diameter": 2.0, "max_radius_1ghz": np.inf}


def direction_at(l, m):  # noqa: E741
    """Right ascension and declination (rad) at direction cosines about the phase centre."""
    center = exact.unit_vector(PHASE_CENTER)
    north, east = exact.north_and_east(center)
    x, y, z = l * east + m * north + np.sqrt(1.0 - l**2 - m**2) * center
    return np.array([np.arctan2(y, x), np.arcsin(z)])


def visibility(uvw, l, m, model=NO_BEAM, **options):  # noqa: E741
    """``[n_baseline]`` the correlation XX of a source of 1 Jy without polarization, on
    baselines of two antennas that point to the phase centre."""
    terms = exact.mueller_terms(
        np.asarray(uvw, dtype=np.float64)[None],
        np.zeros(len(uvw), int),
        np.ones(len(uvw), int),
        [FREQUENCY],
        False,
        np.array([[1.0, 0.0, 0.0, 1.0]]),
        direction_at(l, m)[None],
        PHASE_CENTER[None],
        np.tile(PHASE_CENTER, (1, 2, 1)),
        np.tile(exact.unit_vector([1.0, 0.7]), (1, 2, 1)),
        np.zeros(2),
        [model],
        [0, 0],
        **options,
    )
    return terms.sum(axis=-1)[0, :, 0, 0]


@pytest.mark.parametrize("speed", [1e-4, 0.3])
def test_an_array_that_moves_sees_another_scale(speed):
    """The baselines have a component along one axis each. The velocity ``b`` of any size and
    direction gives ``l' = D(s) (l + b1 (1 - n) / (1 + b3))``, ``m'`` in the same way and
    ``1 - n' = D(s) D0 (1 - n)`` with ``D(s) = 1 / (gamma (1 + b . s))``."""
    l, m = 0.11, -0.07  # noqa: E741
    n = np.sqrt(1.0 - l**2 - m**2)
    b = speed * np.array([0.48, -0.6, 0.64])  # to the east, the north and the source
    center = exact.unit_vector(PHASE_CENTER)
    north, east = exact.north_and_east(center)
    uvw = 0.3 * np.eye(3)
    found = visibility(uvw, l, m, velocity=(b @ [east, north, center])[None])

    of_source, of_center = (
        np.sqrt(1.0 - b @ b) / (1.0 + b @ s) for s in ([l, m, n], [0.0, 0.0, 1.0])
    )
    seen = np.array(
        [
            of_source * (l + b[0] * (1.0 - n) / (1.0 + b[2])),
            of_source * (m + b[1] * (1.0 - n) / (1.0 + b[2])),
            -of_source * of_center * (1.0 - n),
        ]
    )
    expected = np.exp(2j * np.pi * uvw @ seen * FREQUENCY / exact.SPEED_OF_LIGHT)
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-12)


def delay_and_rate(uvw, l, m):  # noqa: E741
    """The delay (s) of a source against the phase centre on each baseline, and its change in
    a second: the Earth changes ``u``, ``v`` and ``w`` by ``w cos(d) - v sin(d)``,
    ``u sin(d)`` and ``-u cos(d)`` while it turns by a radian."""
    u, v, w = np.transpose(uvw)
    c, s = np.cos(PHASE_CENTER[1]), np.sin(PHASE_CENTER[1])
    change = np.stack([w * c - v * s, u * s, -u * c], axis=1)
    offset = np.array([l, m, np.sqrt(1.0 - l**2 - m**2) - 1.0]) / exact.SPEED_OF_LIGHT
    return uvw @ offset, exact.TURN_OF_THE_EARTH * change @ offset


def test_the_mean_over_a_channel_and_an_integration():
    """The fringe loses ``sinc(width delay) sinc(time rate)``, the rate in turns. The phase
    is not quite linear in the time. This adds up to ``pi (turn)^2 u l / 12``."""
    l, m = 4e-3, -3e-3  # noqa: E741
    uvw = np.array([[9e3, 5e3, 3e3], [-2e3, 7e3, 6e3]])
    width, time = 3e6, 2.0
    found = visibility(uvw, l, m, channel_width=width, integration_time=time)

    delay, rate = delay_and_rate(uvw, l, m)
    of_channel, of_time = np.sinc(width * delay), np.sinc(time * rate * FREQUENCY)
    expected = of_channel * of_time * np.exp(2j * np.pi * delay * FREQUENCY)
    assert np.all(1.0 - of_channel > 1e-2) and np.all(1.0 - of_time > 1e-5)
    np.testing.assert_allclose(found, expected, rtol=0, atol=3e-6)


def test_the_sum_of_three_channels():
    """The fringe loses ``1 - cos^2(pi x)`` at ``x`` turns over a channel. A source with half a
    turn or more is not in the data, although the same sum would bring it back at one turn."""
    l, m = 4e-3, -3e-3  # noqa: E741
    turns = np.array([0.03, -0.2, 0.4999, -0.5001, 1.0])
    width = 2e6
    uvw = np.outer(turns * exact.SPEED_OF_LIGHT / width / 25e-6, [4e-3, -3e-3, 0.0])
    found = visibility(uvw, l, m, channel_width=width, hanning_smoothing=True)

    delay, _ = delay_and_rate(uvw, l, m)
    np.testing.assert_allclose(width * delay, turns, rtol=1e-12)
    expected = np.cos(np.pi * turns) ** 2 * (np.abs(turns) < 0.5)
    expected = expected * np.exp(2j * np.pi * delay * FREQUENCY)
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-10)


def test_the_mean_over_the_motion_of_an_antenna():
    """The mean of beam and fringe at 100 places along the way, without a baseline and with a
    long one. There it counts whether the beam gets weaker while the phase grows, or while it
    falls: the Earth and the antennas must move in the right direction."""
    uvw = np.array([[0.0, 0.0, 0.0], [0.0, 1e5, -2e5]])
    time, l = 0.5, 2e-3  # noqa: E741
    pointing_rate = np.array([[[4e-3, 0.0], [0.0, -3e-3]]])  # rad/s, of each antenna
    found = visibility(
        uvw, l, 0.0, DISH, integration_time=time, pointing_rate=pointing_rate
    )
    later = time * ((np.arange(100) + 0.5) / 100 - 0.5)
    beam = [
        np.prod(
            [
                exact.jones_matrix(
                    DISH,
                    np.hypot(l - ra * t * np.cos(PHASE_CENTER[1]), dec * t),
                    0.0,
                    FREQUENCY,
                    1.0,
                )[0, 0].real
                for ra, dec in pointing_rate[0]
            ]
        )
        for t in later
    ]
    delay, rate = delay_and_rate(uvw, l, 0.0)
    fringe = np.exp(2j * np.pi * FREQUENCY * (delay + np.outer(later, rate)))
    expected, backwards = (np.mean(f * np.c_[beam], axis=0) for f in (fringe, fringe[::-1]))  # fmt: skip
    assert abs(expected[0] - beam[50]) > 1e-2
    assert abs(expected[1] - backwards[1]) > 1e-2
    np.testing.assert_allclose(found, expected, rtol=0, atol=2e-5)
