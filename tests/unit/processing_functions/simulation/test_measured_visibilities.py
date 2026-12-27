"""The simulator with the effects of measured data against the exact interferometer."""

import importlib
import re

import astropy.units as u
import numpy as np
import pytest
import xarray as xr
from astropy.coordinates import EarthLocation, SkyCoord, SpectralCoord
from astropy.time import Time

from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    calculate_zenith_directions,
)
from astroviper.processing_functions.simulation import (
    calculate_visibilities,
    measured_visibilities,
    simulate_processing_set,
)
from astroviper.processing_functions.simulation.measured_visibilities import (
    resolve_data_effects_params,
)
from astroviper.processing_functions.simulation.sky_components import (
    normalize_sky_components,
)
from tests.unit.processing_functions.imaging.exact_small_field import (
    VLA_POSITION,
    velocity_of_the_vla,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)
from tests.unit.processing_functions.visibility_prediction.test_data_effects import (
    OF_AVERAGED_CHANNELS,
)

ARCMIN = np.radians(1.0 / 60.0)
CORRELATIONS = ["RR", "RL", "LR", "LL"]
# Between two frequencies of the beam models, where their interpolation has a kink.
FREQUENCY = np.array([1.05e9, 1.1e9])
CHANNEL_WIDTH = 2.5e7
INTEGRATION_TIME = 20.0
# In August, three integrations and one more after a gap.
TIME = 1787000000.0 + INTEGRATION_TIME * np.array([0.0, 1.0, 2.0, 30.0])
# For smoothed channels. In the first three of these integrations the second source has too long a
# delay on three baselines, with a negative sign on one of them, and three hours later on none.
TIME_OF_DELAYS = 1787000000.0 + INTEGRATION_TIME * np.array([0.0, 1.0, 2.0, 540.0])
WIDTH_OF_DELAYS = 3e7
CENTER = np.array([0.6, 1.1])
MODELS = [aperture_model(1), aperture_model(2, elevation=(0.5, 0.9, 1.3))]
BEAM_MODEL_MAP = np.array([0, 1, 1, 0])
RECEPTOR_ANGLE = np.array([0.3, -1.2, -1.2, 0.3])
# To the east and to the north of the VLA, with a height, m.
GROUND = np.array(
    [[0.0, 0.0, 0.0], [900.0, 300.0, 5.0], [-500.0, 800.0, -3.0], [200.0, -1100.0, 2.0]]
)
OFFSET = np.array([[14.0, 9.0], [-25.0, 16.0]]) * ARCMIN
# RR, RL, LR, LL of (I, Q, U, V) = (1, 0.3, -0.2, 0.1) and (0.7, -0.1, 0.2, 0).
FLUX = np.array(
    [[1.1, 0.3 - 0.2j, 0.3 + 0.2j, 0.9], [0.7, -0.1 + 0.2j, -0.1 - 0.2j, 0.7]]
)


def _points(center):
    return [
        {"kind": "point", "flux": flux, "ra_dec": center + offset}
        for flux, offset in zip(FLUX, OFFSET, strict=True)
    ]


def _antenna_position(scale=1.0):
    up = VLA_POSITION / np.linalg.norm(VLA_POSITION)
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east)
    return VLA_POSITION + scale * GROUND @ np.stack([east, np.cross(up, east), up])


def _pointing(rate, time=TIME):
    """``[n_time, n_antenna, 2]`` for a change ``rate`` (rad/s) of the right ascension and
    the declination, with a pointing error of its own for each antenna."""
    error = np.random.default_rng(4).normal(0.0, 2.0 * ARCMIN, (4, 2))
    way = (time - time.mean())[:, None] * rate * (np.arange(4) < 3)[:, None]
    return CENTER + error + way[:, None]


def _simulate(
    data_effects,
    pointing=None,
    components=None,
    center=CENTER,
    scale=1.0,
    channel_width=CHANNEL_WIDTH,
    integration_time=INTEGRATION_TIME,
    frequency=FREQUENCY,
    observer="TOPO",
    models=MODELS,
    n_more=0,
    time=TIME,
    **options,
):
    """The dataset and the resolved effects, with ``n_more`` points in each mean than these
    ask for."""
    beam_models = [as_dataset(model, CORRELATIONS) for model in models]
    antenna_position = _antenna_position(scale)
    components = normalize_sky_components(
        _points(center) if components is None else components
    )
    params = resolve_data_effects_params(
        data_effects,
        time,
        frequency,
        channel_width,
        integration_time,
        observer,
        antenna_position,
        antenna_position,
        pack_beam_models(beam_models, frequency),
        center[None],
        pointing,
        "icrs",
        components,
        options.get("sky_model_image"),
    )
    if n_more:
        params["n_point"] = [n + n_more * (n > 1) for n in params["n_point"]]
    xds, _ = simulate_processing_set(
        time,
        frequency,
        CORRELATIONS,
        antenna_position,
        VLA_POSITION,
        point_source_flux=None,
        point_source_ra_dec=None,
        phase_center_ra_dec=center[None],
        beam_models=beam_models,
        beam_model_map=BEAM_MODEL_MAP,
        pointing_ra_dec=pointing,
        antenna_receptor_angle=RECEPTOR_ANGLE,
        channel_width=channel_width,
        integration_time=integration_time,
        sky_components=components,
        data_effects_params=params,
        **options,
    )
    return xds, params


def _exact_uvw(time):
    """The vectors between the antennas, along the axes of the phase centre that were carried
    to the place where the moving array sees it."""
    position = EarthLocation.from_geocentric(*_antenna_position().T, unit=u.m)
    obstime = Time(time[:, None], format="unix", scale="utc")
    position = np.moveaxis(position.get_gcrs_posvel(obstime)[0].xyz.to_value(u.m), 0, 2)
    uvw = []
    for velocity, of_time in zip(velocity_of_the_vla(time), position, strict=True):
        toward, (north, east) = exact.seen(exact.unit_vector(CENTER), velocity)
        uvw.append(of_time @ np.stack([east, north, toward], axis=-1))
    antenna1, antenna2 = np.triu_indices(4, 1)
    return np.array(uvw)[:, antenna1] - np.array(uvw)[:, antenna2]


@pytest.mark.parametrize(
    "data_effects, step, tolerance",
    [
        (["aberration"], (0.0, 0.0), 1e-8),
        (["channel_width"], (0.0, 0.0), 1e-8),
        (["aberration", "integration_time"], (0.0, 0.0), 1e-8),
        (["aberration", "hanning_smoothing", "integration_time"], (0.0, 0.0), 1e-8),
        (["beam_motion", "integration_time"], (-3.0, 2.0), 5e-6),
        (OF_AVERAGED_CHANNELS, (0.0, 2.0), 1e-8),
    ],
)
def test_each_effect_is_exact(data_effects, step, tolerance, monkeypatch):
    """``step`` (arcmin) is the change of the right ascension and of the declination of the
    antennas in an integration. The exact interferometer changes both evenly. This is 1e-7 rad
    beside the great circle on which the antennas move, unless they move to the north."""
    moves = "beam_motion" in data_effects
    is_smoothed = "hanning_smoothing" in data_effects
    time, channel_width = TIME, CHANNEL_WIDTH
    if is_smoothed:
        time, channel_width = TIME_OF_DELAYS, WIDTH_OF_DELAYS
    pointing = _pointing(np.array(step) * ARCMIN / INTEGRATION_TIME, time)

    def simulate(data_effects):
        return _simulate(data_effects, pointing, time=time, channel_width=channel_width)

    xds, params = simulate(data_effects)
    effects = {}
    uvw = xds.UVW.values
    if "aberration" in data_effects:
        uvw = _exact_uvw(time)
        np.testing.assert_allclose(xds.UVW, uvw, rtol=0, atol=1e-7)
        effects["velocity"] = velocity_of_the_vla(time)
    if "channel_width" in data_effects or is_smoothed:
        effects |= {"channel_width": channel_width, "hanning_smoothing": is_smoothed}
    if "integration_time" in data_effects:
        effects["integration_time"] = INTEGRATION_TIME
        north_pole = EarthLocation.from_geocentric(0.0, 0.0, 6356752.3, unit=u.m)
        obstime = Time(time[0], format="unix", scale="utc")
        pole = north_pole.get_gcrs_posvel(obstime)[0].xyz.to_value(u.m)
        effects["pole"] = pole / np.linalg.norm(pole)
    if moves:
        way = np.array([step[0] * np.cos(CENTER[1]), step[1]]) * ARCMIN
        motion = params["pointing_motion"]
        np.testing.assert_allclose(motion[:3], np.tile(way, (3, 1)), rtol=0.01)
        # After the gap it is not known.
        assert not motion[3].any()
        effects["pointing_rate"] = np.repeat(motion[:, None], 4, axis=1)
        effects["pointing_rate"][..., 0] /= np.cos(pointing[..., 1])
        effects["pointing_rate"] /= INTEGRATION_TIME
    antenna1, antenna2 = np.triu_indices(4, 1)
    expected = exact.mueller_terms(
        uvw,
        antenna1,
        antenna2,
        FREQUENCY,
        True,
        FLUX,
        CENTER + OFFSET,
        np.tile(CENTER, (len(time), 1)),
        pointing,
        calculate_zenith_directions(time, _antenna_position()),
        RECEPTOR_ANGLE,
        MODELS,
        BEAM_MODEL_MAP,
        **effects,
    ).sum(axis=-1)
    without = simulate(None)[0].VISIBILITY.values
    assert np.abs(without - expected).max() > 5e-4
    np.testing.assert_allclose(xds.VISIBILITY, expected, rtol=0, atol=tolerance)
    if is_smoothed:  # the sources that a baseline does not measure, one after the other
        module = importlib.import_module(calculate_visibilities.__module__)
        monkeypatch.setattr(module, "UNMEASURED_BLOCK_BYTES", 1)
        one_by_one = simulate(data_effects)[0].VISIBILITY
        np.testing.assert_allclose(one_by_one, expected, rtol=0, atol=tolerance)


@pytest.mark.filterwarnings("ignore:No velocity defined on frame")
def test_the_frequencies_can_be_for_another_observer():
    """Against data at the frequencies that the array itself measures, from astropy. The beam
    models have the same coefficients at all frequencies: a prediction takes those at the
    frequencies of the data."""
    models = [
        model
        | {
            name: np.repeat(model[name][:, :1], 3, axis=1)
            for name in ("coefficients", "radius", "axis_ratio")
        }
        for model in MODELS
    ]
    source = SkyCoord(
        *CENTER * u.rad,
        distance=1.0 * u.Mpc,
        radial_velocity=0.0 * u.km / u.s,
        pm_ra_cosdec=0.0 * u.mas / u.yr,
        pm_dec=0.0 * u.mas / u.yr,
    )
    vla = EarthLocation.from_geocentric(*VLA_POSITION, unit=u.m)
    array = vla.get_itrs(Time(TIME[0], format="unix", scale="utc"))
    converted = (
        SpectralCoord(FREQUENCY * u.Hz, observer=array, target=source)
        .with_observer_stationary_relative_to("lsrk")
        .to_value(u.Hz)
    )
    found, of_array, expected = (
        _simulate(
            ["aberration"], frequency=frequency, observer=observer, models=models
        )[0].VISIBILITY.values[0]
        for frequency, observer in (
            (converted, "lsrk"),
            (converted, "TOPO"),
            (FREQUENCY, "TOPO"),
        )
    )
    assert np.abs(of_array - expected).max() > 1e-3
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-7)


@pytest.mark.parametrize("phase", [0.0, 0.3, 2.0, 9.0, 70.0])
def test_the_number_of_points_is_enough(phase):
    n_point = measured_visibilities._number_of_points(phase)

    def error(n):
        place, weight = np.polynomial.legendre.leggauss(n)
        mean = np.sum(0.5 * weight * np.exp(0.5j * phase * place))
        return abs(mean - np.sinc(phase / (2.0 * np.pi)))

    assert error(n_point) < 1e-10
    assert n_point <= 3 or error(max(n_point - 4, 1)) > 1e-10
    assert (n_point == 1) == (phase == 0.0)


def test_the_samples_are_enough():
    """For a ring of 20 arcmin in diameter about the phase centre, for baselines of 3 km that
    turn by half a degree, and for points in the turning beams of antennas on short baselines
    at one degree from the zenith."""
    ring = {
        "kind": "gaussian_ring",
        "flux": [1.0, 0.0, 0.0, 1.0],
        "ra_dec": CENTER,
        "radius": 10.0 * ARCMIN,
        "fwhm": 0.1 * ARCMIN,
        "inclination": 0.0,
        "pa": 0.0,
    }
    toward = calculate_zenith_directions(TIME[:1], _antenna_position(0.0))[0, 0]
    zenith = np.array([np.arctan2(toward[1], toward[0]), np.arcsin(toward[2])])
    for options in (
        {"data_effects": ["channel_width"], "components": [ring]},
        {
            "data_effects": ["integration_time"],
            "scale": 1.5,
            "integration_time": 120.0,
        },
        {
            "data_effects": ["integration_time"],
            "center": zenith - [0.0, np.radians(1.0)],
            "scale": 0.05,
            "integration_time": 100.0,
        },
    ):
        measured = _simulate(**options)[0].VISIBILITY.values
        without = _simulate(**{**options, "data_effects": None})[0].VISIBILITY.values
        assert np.abs(without - measured).max() > 1e-4
        np.testing.assert_allclose(
            _simulate(**options, n_more=4)[0].VISIBILITY, measured, rtol=0, atol=1e-9
        )


@pytest.mark.parametrize(
    "effect, not_known",
    [("integration_time", "channel_width"), ("channel_width", "integration_time")],
)
def test_a_width_that_no_effect_needs_can_be_unknown(effect, not_known):
    expected, _ = _simulate([effect])
    found, _ = _simulate([effect], **{not_known: None})
    np.testing.assert_array_equal(found.VISIBILITY, expected.VISIBILITY)


@pytest.mark.parametrize("value", [0.0, None])
@pytest.mark.parametrize(
    "effect, width, parameter",
    [
        ("channel_width", "channel_width", 'frequency_params["channel_width"]'),
        ("integration_time", "integration_time", 'time_params["time_delta"]'),
        ("beam_motion", "integration_time", 'time_params["time_delta"]'),
    ],
)
def test_a_width_that_an_effect_needs_is_above_zero(effect, width, parameter, value):
    message = re.escape(f"{effect!r} needs {parameter} above 0, got {value}")
    with pytest.raises(ValueError, match=message):
        _simulate([effect], **{width: value})


def test_a_source_that_no_antenna_sees_needs_no_samples():
    """One half a turn away would need some hundreds. The beams end at 3.3 degrees."""
    behind = {
        "kind": "point",
        "flux": [1.0, 0, 0, 1.0],
        "ra_dec": CENTER + [np.pi, 0.0],
    }
    components = [*_points(CENTER), behind]
    _, params = _simulate(["channel_width"], components=components)
    assert params["n_point"][0] < 40 and params["n_point"][1] == 1


def test_the_pixels_of_an_image_have_the_effects():
    """An image with one pixel that is not zero, at the first source without polarization."""
    pointing = _pointing(np.array([-0.15, 0.1]) * ARCMIN)
    place = 14.0 * ARCMIN, -9.0 * ARCMIN
    image = xr.Dataset(
        {
            "SKY": (
                ("time", "frequency", "polarization", "l", "m"),
                np.zeros((1, 1, 1, 3, 3)),
                {"units": "Jy/pixel"},
            )
        },
        coords={
            "time": [0.0],
            "frequency": [1.05e9],
            "polarization": ["I"],
            "l": np.array([1.0, 0.0, -1.0]) * place[0],
            "m": np.array([1.0, 0.0, -1.0]) * place[1],
        },
        attrs={
            "coordinate_system_info": {
                "reference_direction": {
                    "data": list(CENTER),
                    "attrs": {"frame": "icrs", "units": "rad"},
                }
            }
        },
    )
    image.SKY[0, 0, 0, 0, 0] = 1.0
    north, east = exact.north_and_east(exact.unit_vector(CENTER))
    direction = place[0] * east + place[1] * north
    direction = direction + np.sqrt(1.0 - np.sum(np.square(place))) * exact.unit_vector(
        CENTER
    )
    source = {
        "kind": "point",
        "flux": [1.0, 0.0, 0.0, 1.0],
        "ra_dec": [np.arctan2(direction[1], direction[0]), np.arcsin(direction[2])],
    }
    of_image, _ = _simulate(
        OF_AVERAGED_CHANNELS, pointing, components=[], sky_model_image=image
    )
    of_source, _ = _simulate(OF_AVERAGED_CHANNELS, pointing, components=[source])
    np.testing.assert_allclose(
        of_image.VISIBILITY, of_source.VISIBILITY, rtol=0, atol=1e-11
    )
