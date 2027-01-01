"""The round beam of an array against formulas and against numerical integrals."""

import numpy as np
import pytest
from scipy.special import j1

from astroviper.processing_functions.antenna_beams import (
    airy_disk_model,
    pack_beam_models,
)
from astroviper.processing_functions.antenna_beams.round_beam import (
    make_round_beam,
    round_beam_overlap,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

CORRELATIONS = ["RR", "RL", "LR", "LL"]


def test_an_airy_disk_ends_at_its_first_zero():
    frequency = np.array([2.0e9, 3.5e9])
    models = pack_beam_models([airy_disk_model("vla_nvss")], frequency)
    radius, power_beam = make_round_beam(models, [0, 0, 0], frequency)
    assert radius[0] == 0 and power_beam.shape == (2, radius.size)
    for beam, nu in zip(power_beam, frequency, strict=True):
        x = np.pi * 24.5 * nu / exact.SPEED_OF_LIGHT * radius
        np.testing.assert_allclose(beam, _airy_beam(x), rtol=0, atol=5e-5)
    # Between the radii the beam is a line.
    x = np.pi * 24.5 * 3.5e9 / exact.SPEED_OF_LIGHT * (radius[:-1] + radius[1] / 2)
    between = (power_beam[1, :-1] + power_beam[1, 1:]) / 2
    np.testing.assert_allclose(between, _airy_beam(x), rtol=0, atol=5e-5)


def _airy_beam(x):
    """The power beam of an Airy disk, that ends at its first zero without a slope."""
    x, end = np.maximum(x, 1e-9), 1.2196699 * np.pi
    beam = (2 * j1(x) / x) ** 2 * (1 - (x / end) ** 4)
    return np.where(x < end, beam, 0.0)


@pytest.mark.parametrize("antenna_weight", [None, [[1, 6, 2], [4, 0, 1]]])
def test_the_mean_of_the_antennas(antenna_weight):
    """Of 3 antennas, over the receptors and the position angle. The antennas have squint,
    leakage and a beam that is not round."""
    models = [aperture_model(1), aperture_model(2, elevation=(0.5, 0.9, 1.3))]
    frequency, elevation = np.array([1.1e9, 1.3e9]), 0.8
    packed = pack_beam_models([as_dataset(m, CORRELATIONS) for m in models], frequency)
    radius, power_beam = make_round_beam(
        packed, [1, 0, 1], frequency, elevation, antenna_weight=antenna_weight
    )
    # Of the two models, at each frequency.
    parts = [[1 / 3, 2 / 3]] * 2 if antenna_weight is None else [[2 / 3, 1 / 3], [0, 1]]

    def power(r, nu, part):
        return np.dot([_mean_power(m, r, nu, elevation) for m in models], part)

    for beam, nu, part in zip(power_beam, frequency, parts, strict=True):
        end = np.flatnonzero(beam)[-1] + 1
        minimum = power(radius[end], nu, part)
        assert 0.0 < minimum < 0.1
        assert minimum < min(power(radius[end] * f, nu, part) for f in (0.97, 1.03))
        assert np.all(np.diff(beam[: end + 1]) < 0)
        for i in (0, end // 5, end // 2, end - 5):
            expected = (power(radius[i], nu, part) - minimum) / (1 - minimum)
            expected *= 1 - (i / end) ** 4
            np.testing.assert_allclose(beam[i], expected, rtol=0, atol=1e-6)

    with pytest.raises(ValueError, match="elevation must be given"):
        make_round_beam(packed, [1, 0, 1], frequency)
    # The first model does not need it.
    make_round_beam(packed, [0, 0, 0], frequency)


def _mean_power(model, radius, frequency, elevation):
    """The power beam of an antenna, the mean over 40 position angles."""
    angle = 2 * np.pi * np.arange(40) / 40
    jones = [
        exact.jones_matrix(model, l, m, frequency, elevation)
        for l, m in zip(radius * np.cos(angle), radius * np.sin(angle), strict=True)
    ]
    return np.sum(np.abs(jones) ** 2) / 2 / angle.size


@pytest.mark.parametrize("model_end", [0.06, 0.036])
def test_the_beams_of_an_image_with_taylor_terms_end_at_one_distance(model_end):
    """Near the end of that of the lowest frequency, but not beyond the end of the model.
    Until there the others have their sidelobes."""
    frequency = np.array([1.05e9, 1.2e9, 1.45e9])
    model = {**aperture_model(1), "max_radius_1ghz": model_end}
    packed = pack_beam_models([as_dataset(model, CORRELATIONS)], frequency)
    own_radius, own_beam = make_round_beam(packed, [0], frequency)
    radius, power_beam = make_round_beam(
        packed, [0], frequency, lowest_frequency=frequency[0]
    )
    n = own_radius.size
    np.testing.assert_array_equal(radius[:n], own_radius)
    np.testing.assert_array_equal(power_beam[0, :n], own_beam[0])
    assert not power_beam[0, n:].any() and radius[-1] < 1.02 * own_radius[-1]
    for channel in (1, 2):
        nu = frequency[channel]
        own_end, end = (
            np.flatnonzero(beam[channel])[-1] + 1 for beam in (own_beam, power_beam)
        )
        # The radius of a beam is proportional to the wavelength.
        expected_end = min(radius[own_end] * nu / frequency[0], model_end / (nu / 1e9))
        np.testing.assert_allclose(radius[1] * end, expected_end, atol=radius[1])
        center = _mean_power(model, 0.0, nu, np.pi / 2)
        for i in (0, own_end // 2, own_end, (own_end + end) // 2):
            expected = _mean_power(model, radius[i], nu, np.pi / 2) / center
            expected *= (1 - (i / end) ** 4) ** 2
            np.testing.assert_allclose(
                power_beam[channel, i], expected, rtol=0, atol=1e-6
            )
        assert expected > 5e-4

    # This model ends at its first zero, and the beam with it.
    airy = pack_beam_models([airy_disk_model("vla_nvss", func="casa_airy")], frequency)
    for longer, own in zip(
        make_round_beam(airy, [0], frequency, lowest_frequency=frequency[0]),
        make_round_beam(airy, [0], frequency),
        strict=True,
    ):
        np.testing.assert_array_equal(longer, own)
    with pytest.raises(
        ValueError, match="lowest_frequency must be above 0 and at most"
    ):
        make_round_beam(packed, [0], frequency, lowest_frequency=1.2e9)


def test_a_beam_goes_on_beyond_the_end_of_its_model():
    """To its first minimum, at 0.0255 rad."""
    beams = []
    for end in (0.012, np.inf):
        model = {**aperture_model(1), "max_radius_1ghz": end}
        packed = pack_beam_models([as_dataset(model, CORRELATIONS)], [1.2e9])
        beams.append(make_round_beam(packed, [0], [1.2e9]))
    (radius, power_beam), (longer_radius, longer_beam) = beams
    np.testing.assert_allclose(radius[-1], longer_radius[-1], rtol=0.02)
    n = len(radius) - 1
    np.testing.assert_allclose(power_beam[0, :n], longer_beam[0, :n], atol=1e-3)

    with pytest.raises(ValueError, match="does not fall from its centre at"):
        make_round_beam(
            pack_beam_models([airy_disk_model("vla_nvss", func="none")], [1.2e9]),
            [0],
            [1.2e9],
        )


def test_the_overlap_of_two_gaussian_beams():
    radius = np.linspace(0.0, 5e-3, 800)
    distance = np.array([[0.0, 1.03e-4, 7e-4], [2e-3, 3.1e-3, 0.011]])
    overlap = round_beam_overlap(radius, np.exp(-((radius / 1e-3) ** 2) / 2), distance)
    expected = np.exp(-((distance / 1e-3) ** 2) / 4)
    np.testing.assert_allclose(overlap, expected, rtol=0, atol=1e-5)
    assert overlap[1, 2] == 0.0
