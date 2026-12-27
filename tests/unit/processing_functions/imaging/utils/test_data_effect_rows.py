"""The rows of a report for the effects of measured data: their sizes against the exact
interferometer, and against the error budget of a VLASS mosaic."""

import astropy.units as u
import numpy as np
from astropy.time import Time

from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    calculate_zenith_directions,
)
from astroviper.processing_functions.imaging.utils.data_effect_rows import (
    data_effect_rows,
)
from astroviper.processing_functions.simulation.calculate_uvw import (
    calculate_antenna_uvw,
)
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)
from astroviper.processing_functions.visibility_prediction.data_effects import (
    DATA_EFFECTS,
)
from tests.unit.processing_functions.imaging.exact_small_field import (
    velocity_of_the_vla,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact

ARCMIN = np.radians(1.0 / 60.0)
SPEED_OF_LIGHT = 299792458.0
# S band of VLASS, rad, m and s.
FREQUENCY, CHANNEL_WIDTH, INTEGRATION_TIME = 2.82e9, 2e6, 0.45
BEAM_WIDTH, MOTION = 15.9 * ARCMIN, 1.5 * ARCMIN
AIRY = {"dish_diameter": 25.0, "blockage_diameter": 2.0, "max_radius_1ghz": np.inf}


def _rows(data_effects=None, **changes):
    arguments = {
        "frequency": FREQUENCY,
        "channel_width": CHANNEL_WIDTH,
        "integration_time": INTEGRATION_TIME,
        "longest_baseline": 1.57e4,
        "distance": 0.42 * BEAM_WIDTH,
        "beam_width": BEAM_WIDTH,
        "pointing_motion": MOTION,
    } | changes
    rows = data_effect_rows(data_effects, **arguments)
    return dict(zip(DATA_EFFECTS, rows, strict=True))


def test_the_sizes_are_those_of_a_mosaic_of_the_exact_interferometer():
    """Seven antennas of the BnA configuration of the VLA look at nine places around a source,
    in March and in September. Its flux is fitted to visibilities that have one effect."""
    source = np.array([1.0, np.radians(-20.0)])
    antenna_xds = read_telescope_layout("vla.bna", polarization_type=["R", "L"])
    antenna_position = antenna_xds.ANTENNA_POSITION.values[::4]
    n_antenna = len(antenna_position)
    step = 7.0 * ARCMIN * np.arange(-1.0, 2.0) + 1.5 * ARCMIN
    places = np.stack(np.meshgrid(step, step), axis=-1).reshape(-1, 2)
    time = []
    for day, hour_angle in (("2026-03-01", -1.0), ("2026-09-01", 1.0)):
        start = Time(day, scale="utc")
        sidereal = start.sidereal_time("apparent", longitude=-107.618 * u.deg).hour
        wait = (np.degrees(source[0]) / 15.0 + hour_angle - sidereal) % 24.0
        time.append((start + wait / 24.07 * u.day).unix + 60.0 * np.arange(9))
    time = np.concatenate(time)
    center = np.tile(source + places / [np.cos(source[1]), 1.0], (2, 1))
    antenna1, antenna2 = np.triu_indices(n_antenna, 1)
    uvw = calculate_antenna_uvw(
        antenna_position, antenna_position.mean(axis=0), time, center
    )
    uvw = uvw[:, antenna1] - uvw[:, antenna2]
    zenith = calculate_zenith_directions(time, antenna_position)

    def visibility(**effects):
        terms = exact.mueller_terms(
            uvw,
            antenna1,
            antenna2,
            [FREQUENCY],
            True,
            np.array([[1.0, 0.0, 0.0, 1.0]]),
            source[None],
            center,
            np.repeat(center[:, None], n_antenna, axis=1),
            zenith,
            np.zeros(n_antenna),
            [AIRY],
            np.zeros(n_antenna, int),
            n_point=2,
            **effects,
        )
        return terms.sum(axis=-1)[:, :, 0, 0].ravel()

    # A long integration: its effect grows with the square of the time.
    effects = {
        "aberration": {"velocity": velocity_of_the_vla(time)},
        "channel_width": {"channel_width": CHANNEL_WIDTH},
        "hanning_smoothing": {
            "channel_width": CHANNEL_WIDTH,
            "hanning_smoothing": True,
        },
        "integration_time": {"integration_time": 9.0},
        "beam_motion": {
            "integration_time": INTEGRATION_TIME,
            "pointing_rate": np.full((len(time), n_antenna, 2), [0.0, 1.0])
            * (MOTION / INTEGRATION_TIME),
        },
    }
    rows = _rows(
        longest_baseline=np.hypot(uvw[..., 0], uvw[..., 1]).max(), integration_time=9.0
    )
    # Places within an arcmin of the source, rad.
    offset = np.random.default_rng(5).uniform(-ARCMIN, ARCMIN, (2000, 2))
    uv = uvw[..., :2].reshape(-1, 2) * FREQUENCY / SPEED_OF_LIGHT
    to_image = np.exp(-2j * np.pi * offset @ uv.T)
    at_rest = visibility()
    # A mosaic weights each visibility with the beam at the source, |at_rest|.
    power = np.sum(np.abs(at_rest) ** 2)
    for effect, of_truth in effects.items():
        measured = visibility(**of_truth)
        flux = np.sum(measured * at_rest.conj()).real / power
        residual = (to_image @ ((measured - flux * at_rest) * at_rest.conj())).real
        assert 1.0 / 3.0 < abs(1.0 - flux) / rows[effect]["flux_error"] < 3.0, effect
        assert np.abs(residual).max() / power < 1.5 * rows[effect]["residual"], effect


def test_the_error_budget_of_a_vlass_mosaic():
    """The errors of the flux density and the residuals of a mosaic of three epochs in the BnA
    configuration, whose longest baseline a source at -20 degrees sees with 15.7 km. They came
    from a program of its own with other beams."""
    budget = {
        "aberration": ((5e-4, 7e-4), (3e-3, 1e-2)),
        "channel_width": ((4e-3, 7e-3), (3e-3, 6e-3)),
        "beam_motion": ((1e-3, 1.3e-3), (1e-4, 1e-3)),
    }
    rows = _rows()
    for effect, ((least, most), (_, largest_residual)) in budget.items():
        assert least / 2.0 < rows[effect]["flux_error"] < 2.0 * most, effect
        assert rows[effect]["residual"] > 0.6 * largest_residual, effect
    # In the B configuration a source at 18 arcmin loses 5e-4 on the longest baseline. One at 14
    # arcmin loses 1.3e-5 of its flux density.
    far = _rows(longest_baseline=1.11e4, distance=18.0 * ARCMIN)["integration_time"]
    assert "This takes up to 5e-4 of a source 18 arcmin from the phase" in far["text"]
    near = _rows(longest_baseline=1.11e4, distance=14.0 * ARCMIN)["integration_time"]
    assert 1.3e-5 < near["flux_error"] < 3.0 * 1.3e-5


def test_what_the_rows_tell():
    rows = _rows(["beam_motion", "aberration"], distance=14.0 * ARCMIN)
    assert [row["state"] for row in rows.values()] == [
        "corrected",
        "not corrected",
        "not corrected",
        "not corrected",
        "corrected",
    ]
    assert rows["aberration"]["text"] == (
        "The array sees a source 14 arcmin from the phase centre up to 0.084 arcsec from its "
        "place, and each epoch sees it at another one. Without the correction it would change "
        "the flux density of this source by about 6e-3 and leave up to 7e-2 of it in the "
        "residual image."
    )
    channel = rows["channel_width"]["text"]
    assert channel.startswith(
        "The mean over 2 MHz takes 0.3 of a source 14 arcmin from the phase centre on the "
        "longest baseline (15.7 km). It changes the flux density of this source by about 2e-2 "
        "and leaves up to 2e-2 of it in the residual image."
    )
    assert "only for channels that are means over their width" in channel
    # Six times as much is lost for a small part, all of it where the correlator does not
    # measure the delay.
    smoothed = _rows(["hanning_smoothing"], distance=2.0 * ARCMIN)
    assert smoothed["hanning_smoothing"]["state"] == "corrected"
    assert smoothed["hanning_smoothing"]["text"] == (
        "A visibility has a quarter of that of each neighbouring channel, 2 MHz away. This "
        "takes 4e-2 of a source 2 arcmin from the phase centre on the longest baseline (15.7 "
        "km). Without the correction it would change the flux density of this source by about "
        "3e-3 and leave up to 2e-3 of it in the residual image. This is only for channels that "
        "were smoothed, as those of the VLA in its pipeline, and not averaged after it."
    )
    near = _rows(distance=2.0 * ARCMIN)
    of_smoothing, of_mean = (
        near[name]["flux_error"] for name in ("hanning_smoothing", "channel_width")
    )
    np.testing.assert_allclose(of_smoothing, 6.0 * of_mean, rtol=0.01)
    # A channel has one of the two, and the row of the other one tells no size.
    does_not_apply = {
        "state": "does not apply",
        "flux_error": None,
        "residual": None,
    }
    assert smoothed["channel_width"] == does_not_apply | {
        "name": "Mean over a channel",
        "text": "The prediction is for smoothed channels, which are not means over their width.",
    }
    averaged = _rows(["channel_width"])
    assert averaged["channel_width"]["state"] == "corrected"
    assert averaged["hanning_smoothing"] == does_not_apply | {
        "name": "Smoothing of the channels (Hanning)",
        "text": "The prediction is for channels that are means over their width, not for "
        "smoothed ones.",
    }
    far = _rows(channel_width=8e6, distance=18.0 * ARCMIN)
    for effect in ("channel_width", "hanning_smoothing"):
        assert "takes all of a source 18 arcmin from" in far[effect]["text"], effect

    unknown = _rows(channel_width=None, integration_time=None, pointing_motion=None)
    for effect in DATA_EFFECTS[1:]:
        row = unknown[effect]
        assert row["flux_error"] is None and row["residual"] is None
        assert "is not known." in row["text"] and "None" not in row["text"]
    without_data = _rows(["hanning_smoothing"], longest_baseline=None, distance=None)
    assert [row["state"] for row in without_data.values()] == [
        row["state"] for row in smoothed.values()
    ]
    assert without_data["channel_width"] == smoothed["channel_width"]
    assert without_data["hanning_smoothing"]["text"] == ""
    assert without_data["hanning_smoothing"]["flux_error"] is None
    at_rest = _rows(pointing_motion=0.0)["beam_motion"]
    assert at_rest["flux_error"] == 0.0
    assert at_rest["text"] == "The antennas do not move over the sky."
