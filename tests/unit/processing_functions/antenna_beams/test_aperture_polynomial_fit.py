"""Zernike aperture coefficients fitted to holography samples."""

import numpy as np
import pytest
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.aperture_polynomial_fit import (
    fit_aperture_polynomial_coefficients,
)
from astroviper.processing_functions.antenna_beams.zernike_polynomials import (
    zernike_transform,
)

DISH_DIAMETER = 12.0
FREQUENCY = np.array([100.0e9])
POLARIZATION = ["XX", "XY", "YX", "YY"]
LAMBDA_OVER_D = SPEED_OF_LIGHT / FREQUENCY[0] / DISH_DIAMETER


def _true_coefficients():
    """Tapered illumination in the parallel hands, weak cross hands.

    The illumination of Y is the complex conjugate of that of X, so the beams of
    the receptors are mirror images of each other in amplitude: they have a
    squint, and the mean of their centres is the direction of the antenna."""
    rng = np.random.default_rng(7)
    zpc = 0.01 * (rng.normal(size=(4, 66)) + 1j * rng.normal(size=(4, 66)))
    zpc[0, 0] += 1.0
    zpc[0, 2] += 0.1j  # a slope of the phase: X is 0.06 lambda / D from the centre
    zpc[0, 4] -= 0.17
    zpc[3] = zpc[0].conj()
    return zpc


def _make_map(
    zpc, offset=(0.0, 0.0), gains=(1.0, 1.0), frequency=FREQUENCY, half=6.0, step=0.25
):
    """Raster of +-half in steps of step around a pointing offset (all in lambda / D),
    with gains ``[2]`` or ``[n_frequency, 2]`` of the receptors X, Y."""
    lambda_over_d = SPEED_OF_LIGHT / frequency.mean() / DISH_DIAMETER
    n_side = round(half / step)
    steps = np.arange(-n_side, n_side + 1) * step * lambda_over_d
    lm = np.stack(np.meshgrid(steps, steps, indexing="ij"), axis=-1).reshape(-1, 2)
    gains = np.broadcast_to(gains, (frequency.size, 2))
    vis = np.empty((lm.shape[0], frequency.size, len(POLARIZATION)), dtype=complex)
    for i_chan, freq in enumerate(frequency):
        k = np.pi * DISH_DIAMETER * freq / SPEED_OF_LIGHT
        k = k * (lm - np.asarray(offset) * lambda_over_d)
        jones = zernike_transform(np.arange(66), *k.T) @ zpc.T
        vis[:, i_chan] = jones * np.repeat(gains[i_chan], 2)
    return xr.Dataset(
        {
            "DIRECTIONAL_COSINES": (("time", "lm"), lm),
            "VIS": (("time", "frequency", "polarization"), vis),
            "WEIGHT": (("time", "frequency", "polarization"), np.ones(vis.shape)),
        },
        coords={"frequency": frequency, "polarization": POLARIZATION},
    )


def _fit(maps, **kwargs):
    return fit_aperture_polynomial_coefficients(maps, DISH_DIAMETER, "ALMA", **kwargs)


def _relative(zpc):
    """Coefficients relative to the piston of the parallel hand of their receptor."""
    return zpc / zpc[..., [0, 0, 3, 3], 0][..., None]


def _radius(model):
    """Valid radius in units of ``LAMBDA_OVER_D``."""
    return model.attrs["max_radius_1ghz"]["data"] / 100.0 / LAMBDA_OVER_D


class TestFitAperturePolynomialCoefficients:
    @pytest.mark.parametrize("gains", [(1.0, 1.0), (3.0, -1.0), (0.2j, 2.0)])
    def test_recovers_coefficients(self, gains):
        """Test that one map gives the coefficients whatever the gains of its receptors are, which have a squint, and that the beam of each is 1 at its own centre"""
        zpc = _true_coefficients()
        fitted = _fit([_make_map(zpc, gains=gains)])
        coefficients = fitted.ZERNIKE_POLYNOMIAL_COEFFICIENTS.values
        assert coefficients.shape == (1, 4, 66)
        np.testing.assert_allclose(
            _relative(coefficients[0]), _relative(zpc), rtol=0, atol=1e-8
        )
        at_centre = coefficients[0] @ zernike_transform(np.arange(66), 0.0, 0.0)
        np.testing.assert_allclose(at_centre[[0, 3]], 1.0, rtol=0, atol=0.01)
        assert _radius(fitted) == pytest.approx(6.0, abs=0.01)

    @pytest.mark.parametrize("step", [0.25, 0.85])
    def test_maps_with_offsets_and_gains(self, step):
        """Test that maps with different pointing offsets, complex gains of the receptors and samples without a value, a direction or weight give the coefficients, also when only a few samples are in the main lobe"""
        zpc = _true_coefficients()
        maps = [
            _make_map(
                zpc, (0.4, -0.35), (0.8 * np.exp(0.5j), 1.1 * np.exp(2.9j)), step=step
            ),
            _make_map(
                zpc, (-1.3, 1.2), (1.2 * np.exp(-1.0j), 0.7 * np.exp(0.3j)), step=step
            ),
        ]
        maps[0].VIS[100:103] = 50.0
        maps[0].WEIGHT[100:103] = np.array([0.0, -1.0, np.nan])[:, None, None]
        maps[0].VIS[110, 0, 2] = np.nan
        maps[0].DIRECTIONAL_COSINES[120] = np.nan
        fitted = _fit(maps).ZERNIKE_POLYNOMIAL_COEFFICIENTS.values
        np.testing.assert_allclose(
            _relative(fitted[0]), _relative(zpc), rtol=0, atol=5e-4
        )

    def test_noise_a_wild_sample_and_flagged_samples(self):
        """Test that noise of a fifth of the peak in every sample, one sample far above the peak in one channel, and a channel with samples on one side of the main lobe only leave the centre of the beam where it is, also when the direction of the antenna is near the first null"""
        zpc = _true_coefficients()
        rng = np.random.default_rng(1)
        frequency = np.linspace(99.0e9, 101.0e9, 16)
        holog_map = _make_map(zpc, (1.2, -0.7), frequency=frequency, step=0.7)
        noise = rng.normal(size=(*holog_map.VIS.shape, 2)) @ [1.0, 1.0j]
        holog_map["VIS"] = holog_map.VIS + 0.2 * np.pi * noise
        l, m = holog_map.DIRECTIONAL_COSINES.values.T / LAMBDA_OVER_D  # noqa: E741
        near = np.argmin(np.hypot(l + 1.4, m - 1.4))
        holog_map.VIS[near, 3, 0] = 15.0 * np.pi
        holog_map.WEIGHT[l < 1.8, 5] = 0.0
        fitted = _fit([holog_map]).ZERNIKE_POLYNOMIAL_COEFFICIENTS.values
        # An offset of lambda / D is a slope of the phase of pi / 2 in these two.
        slope = (_relative(fitted[0]) - _relative(zpc))[[0, 3]][:, [1, 2]].mean(axis=0)
        np.testing.assert_allclose(slope / (np.pi / 2), 0.0, rtol=0, atol=0.03)

    def test_samples_count_with_their_weight_and_gain(self):
        """Test that two maps whose cross hands differ give the mean of both with the weights of the maps times the squares of the gains"""
        first, second = _true_coefficients(), _true_coefficients()
        second[[1, 2]] *= -2.0
        maps = [_make_map(first), _make_map(second, gains=(2.0, 0.5))]
        maps[1]["WEIGHT"] = maps[1].WEIGHT * 0.3
        fitted = _fit(maps).ZERNIKE_POLYNOMIAL_COEFFICIENTS.values
        share = 0.3 * np.array([2.0, 0.5]) ** 2  # of X and Y in the second map
        expected = first.copy()
        expected[[1, 2]] *= ((1.0 - 2.0 * share) / (1.0 + share))[:, None]
        np.testing.assert_allclose(
            _relative(fitted[0]), _relative(expected), rtol=0, atol=1e-8
        )

    def test_channels(self):
        """Test that every channel has its wavelength, gains and weights: the phases turn over the band, a channel has no weight, and one of two maps has none in the second group"""
        zpc = _true_coefficients()
        frequency = np.array([80.0e9, 84.0e9, 95.0e9, 110.0e9, 120.0e9])
        turn = np.exp(2j * np.pi * np.linspace(0.0, 1.0, 5))[:, None]
        maps = [
            _make_map(zpc, gains=turn * [1.0, 2.0], frequency=frequency),
            _make_map(zpc, gains=turn.conj() * [0.5, 1.0], frequency=frequency),
        ]
        maps[0].VIS[:, 1] = 7.0
        maps[0].WEIGHT[:, 1] = 0.0
        maps[0].WEIGHT[:, 4] = 3.0
        maps[1].WEIGHT[:, 3:] = 0.0
        model = _fit([m.isel(frequency=[4, 3, 2, 1, 0]) for m in maps], n_frequency=2)
        for fitted in model.ZERNIKE_POLYNOMIAL_COEFFICIENTS.values:
            np.testing.assert_allclose(
                _relative(fitted), _relative(zpc), rtol=0, atol=1e-5
            )
        # the first map counts four times as much as the second one
        expected = [(5 * 80.0 + 84.0 + 5 * 95.0) / 11, (110.0 + 3 * 120.0) / 4]
        np.testing.assert_allclose(model.frequency.values / 1e9, expected, rtol=1e-3)
        # the radius of the raster at the lowest of these frequencies
        raster_radius = 6 * SPEED_OF_LIGHT / frequency.mean() / DISH_DIAMETER
        assert model.attrs["max_radius_1ghz"]["data"] == pytest.approx(
            raster_radius * expected[0], rel=1e-3
        )

    @pytest.mark.parametrize("planes", [(0, 1), (1, 0)])
    def test_valid_radius_is_that_of_the_samples_with_weight(self, planes):
        """Test that the model does not hold beyond the samples with weight of the smallest map, here in one correlation and channel group: 3 lambda/D around a point 0.5 lambda/D from the centre, and a single sample farther out"""
        zpc = _true_coefficients()
        frequency = FREQUENCY * [0.99, 1.01]
        maps = [_make_map(zpc, (0.0, y), frequency=frequency) for y in (-0.5, 0.0)]
        distance = np.hypot(*maps[0].DIRECTIONAL_COSINES.values.T) / LAMBDA_OVER_D
        outside = distance > 3.0
        outside[0] = False
        maps[0].VIS[(outside, *planes)] = 9.0
        maps[0].WEIGHT[(outside, *planes)] = 0.0
        assert 2.1 < _radius(_fit(maps, n_frequency=2)) < 2.5

    def test_attributes(self):
        """Test the names of the dimensions of astrohack, the labels and the attributes"""
        holog_map = _make_map(_true_coefficients()).rename(
            {"frequency": "chan", "polarization": "pol"}
        )
        fitted = _fit([holog_map.isel(pol=[0, 1])], zernike_radius=6.1)
        assert fitted.frequency.attrs["units"] == "Hz"
        assert list(fitted.polarization.values) == ["XX", "XY"]
        np.testing.assert_array_equal(fitted.ZERNIKE_RADIUS.values, 6.1)
        assert fitted.attrs["dish_diameter"]["data"] == DISH_DIAMETER
        assert fitted.attrs["telescope_name"] == "ALMA"
        assert fitted.attrs["provenance"]["number_of_maps"] == 1

    def test_unusable_maps(self):
        """Test that maps that do not fix the coefficients are refused"""
        zpc = _true_coefficients()
        holog_map = _make_map(zpc)
        l = holog_map.DIRECTIONAL_COSINES.isel(lm=0)  # noqa: E741
        weight, polarization = holog_map.WEIGHT, holog_map.polarization
        few = (polarization != "XY") | xr.DataArray(
            np.arange(l.size) % 40 == 0, dims="time"
        )

        def with_hole(center, frequency=FREQUENCY):
            sparse = _make_map(zpc, frequency=frequency, step=0.5)
            from_center = sparse.DIRECTIONAL_COSINES - [center * LAMBDA_OVER_D, 0.0]
            beyond = np.hypot(*from_center.transpose("lm", ...)) > 1.3 * LAMBDA_OVER_D
            return sparse.assign(WEIGHT=sparse.WEIGHT * beyond)

        for maps, message in [
            ([holog_map.drop_vars("VIS")], "missing VIS"),
            ([holog_map.isel(polarization=[0, 1, 2])], "need \\['YY'\\]"),
            (
                [holog_map.assign(WEIGHT=weight * (polarization != "YY"))],
                "no sample with weight in a parallel hand",
            ),
            (
                [holog_map.assign(WEIGHT=weight * (polarization != "XY"))],
                "no sample with weight and a gain in a channel group",
            ),
            ([holog_map, holog_map.isel(polarization=[0, 3, 1, 2])], "different"),
            ([holog_map, _make_map(zpc, frequency=FREQUENCY * 0.9)], "different"),
            ([holog_map.isel(time=l.values > -0.9 * LAMBDA_OVER_D)], "surround"),
            ([_make_map(zpc, offset=(2.5, 0.0))], "no main lobe within"),
            ([_make_map(zpc, half=3.0, step=0.75)], "do not fix 66 coefficients of XX"),
            ([with_hole(2.25)], "do not fix 66 coefficients of XX"),
            ([with_hole(0.0)], "do not fix the beam at its centre"),
            (
                [holog_map.assign(WEIGHT=weight * few)],
                "do not fix .* coefficients of XY",
            ),
        ]:
            with pytest.raises(ValueError, match=message):
                _fit(maps)
        second_channel = with_hole(0.0, FREQUENCY[0] * np.array([1.0, 1.001]))
        second_channel.WEIGHT[:, 0] = 1.0
        with pytest.raises(ValueError, match="no sample with weight and a gain"):
            _fit([second_channel], n_frequency=2)
