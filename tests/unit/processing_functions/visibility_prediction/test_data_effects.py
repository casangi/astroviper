"""The effects of measured data: their names, the metadata that they need, and what the
geometry of a Measurement Set gets for them."""

import numpy as np
import pytest
import xarray as xr
from xarray.core import indexing

from astroviper.processing_functions.visibility_prediction.data_effects import (
    DATA_EFFECTS,
    add_data_effects,
    check_data_effects,
    effects_of_geometry,
    measurement_effects,
    needs_integration_times,
    resolve_data_effects,
    uvw_rotation,
)
from tests.unit.processing_functions.coordinates.test_observation_geometry import (
    measured_data,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact
from tests.unit.utils.io.test_measurement_set_v2_input import RecordingArray

MOTION = 4e-4  # rad, of the antennas in an integration
# All effects that data can have together: their channels are averaged or smoothed.
OF_AVERAGED_CHANNELS = [
    "aberration",
    "channel_width",
    "integration_time",
    "beam_motion",
]
OF_SMOOTHED_CHANNELS = [
    "aberration",
    "hanning_smoothing",
    "integration_time",
    "beam_motion",
]


def test_each_name_comes_once_and_in_the_order_of_a_record():
    assert resolve_data_effects(None) == resolve_data_effects([]) == []
    for names in (OF_AVERAGED_CHANNELS, OF_SMOOTHED_CHANNELS):
        assert resolve_data_effects([*names[::-1], names[0]]) == names
    needing = [name for name in DATA_EFFECTS if needs_integration_times([name])]
    assert needing == ["integration_time", "beam_motion"]
    assert not needs_integration_times(None)


@pytest.mark.parametrize(
    "data_effects, error, message",
    [
        ("aberration", TypeError, "a list of names or None, got 'aberration'"),
        (("aberration",), TypeError, r"a list of names or None, got \('aberration',\)"),
        (["aberration", "speed", 3], ValueError, r"\['speed', 3\]; .*'aberration'"),
        (
            ["channel_width", "hanning_smoothing"],
            ValueError,
            "not both.* 44 %.* of 2 channels",
        ),
    ],
)
def test_other_values_are_refused(data_effects, error, message):
    with pytest.raises(error, match=message):
        resolve_data_effects(data_effects)


def moving_antennas(observer="lsrk", channel_width=None, integration_time=None):
    """:func:`measured_data` with the metadata that all effects need. Its first three
    integrations follow without a gap, and the antennas move north."""
    ms_xdt = measured_data()
    length = float(np.diff(ms_xdt.time.values)[0])
    attrs = {"channel_width": {"data": 2e6}, "integration_time": {"data": length}}
    ms_xdt.frequency.attrs["observer"] = observer
    ms_xdt.frequency.attrs["channel_width"] = channel_width or attrs["channel_width"]
    ms_xdt.time.attrs["integration_time"] = (
        integration_time or attrs["integration_time"]
    )
    geometry_xdt = ms_xdt["observation_geometry_xds"]
    geometry_xdt.attrs["pointing"] = "pointing_table"
    pointing = np.tile([1.0, 0.0], (ms_xdt.sizes["time"], 4, 1))
    pointing[..., 1] = MOTION * np.arange(len(pointing))[:, None]
    geometry_xdt["POINTING_RA_DEC"] = geometry_xdt.POINTING_RA_DEC.copy(data=pointing)
    return ms_xdt


def without_observer(ms_xdt):
    ms_xdt.frequency.attrs["observer"] = None


def without_channel_width(ms_xdt):
    del ms_xdt.frequency.attrs["channel_width"]


def without_integration_time(ms_xdt):
    del ms_xdt.time.attrs["integration_time"]


def without_pointing_table(ms_xdt):
    ms_xdt["observation_geometry_xds"].attrs["pointing"] = "phase_center"


@pytest.mark.parametrize(
    "change, effects, message",
    [
        (without_observer, ["aberration"], "observer .*got None"),
        (without_channel_width, ["channel_width", "hanning_smoothing"], "'channel_width' of 'frequency'"),
        (without_integration_time, ["integration_time", "beam_motion"], "'integration_time' of 'time'"),
        (without_pointing_table, ["beam_motion"], "must be 'pointing_table', got 'phase_center'"),
    ],
)  # fmt: skip
def test_data_without_what_an_effect_needs_are_refused(change, effects, message):
    """With the names of the Measurement Set and of the effect, and before anything changes.
    The other effects can have them."""
    others = [name for name in OF_SMOOTHED_CHANNELS if name not in effects]
    ps_xdt = {"good": moving_antennas(), "bad": moving_antennas()}
    change(ps_xdt["bad"])
    before = {name: ms_xdt.copy(deep=True) for name, ms_xdt in ps_xdt.items()}
    for effect in effects:
        for function in (check_data_effects, add_data_effects):
            with pytest.raises(ValueError, match=f"'bad'.*'{effect}'.*{message}"):
                function(ps_xdt, "base", [effect])
    for name, ms_xdt in ps_xdt.items():
        xr.testing.assert_identical(ms_xdt, before[name])
    add_data_effects(ps_xdt, "base", others)
    for ms_xdt in ps_xdt.values():
        geometry_xds = ms_xdt["observation_geometry_xds"].dataset
        assert effects_of_geometry(geometry_xds) == others


def test_the_motion_of_the_beams_needs_integrations_that_follow_each_other():
    """In one Measurement Set of a run at least. A task can have the others alone: their motion
    is not known, and 0 in the prediction."""
    short = {"data": 1.0}
    ps_xdt = {"gaps": moving_antennas(integration_time=short)}
    with pytest.raises(ValueError, match="no integration follows .* 'beam_motion' out"):
        check_data_effects(ps_xdt, "base", ["beam_motion"])
    assert effects_of_geometry(ps_xdt["gaps"]["observation_geometry_xds"].dataset) == []
    ps_xdt["good"] = moving_antennas()
    check_data_effects(ps_xdt, "base", ["beam_motion"])
    ps_xdt = {
        "gaps": moving_antennas(integration_time=short),
        "good": moving_antennas(),
    }
    for ms_name, ms_xdt in ps_xdt.items():
        add_data_effects({ms_name: ms_xdt}, "base", ["beam_motion"])
    gaps, good = (ms["observation_geometry_xds"].to_dataset() for ms in ps_xdt.values())
    assert effects_of_geometry(gaps) == effects_of_geometry(good) == ["beam_motion"]
    assert np.isnan(gaps.POINTING_MOTION).all() and measurement_effects(gaps) == {}
    is_known = np.isfinite(good.POINTING_MOTION.values).all(axis=1)
    motion = measurement_effects(good)["pointing_motion"]
    assert is_known[:3].all() and not is_known.all()
    np.testing.assert_allclose(
        motion[is_known], [[0.0, MOTION]] * is_known.sum(), atol=1e-10
    )
    assert not motion[~is_known].any()


@pytest.mark.parametrize("name", DATA_EFFECTS)
def test_each_effect_gives_the_geometry_its_own_variables(name):
    """In the shapes and units that the antenna response takes."""
    ms_xdt = moving_antennas()
    before = set(ms_xdt["observation_geometry_xds"].data_vars)
    stored = ms_xdt.UVW.values
    add_data_effects({"vla": ms_xdt}, "base", [name])
    geometry = ms_xdt["observation_geometry_xds"].to_dataset()
    assert effects_of_geometry(geometry) == [name]
    found = measurement_effects(geometry)
    assert {key.upper() for key in found} == set(geometry.data_vars) - before
    assert (ms_xdt.UVW.values is stored) == (name != "aberration")
    n_time = ms_xdt.sizes["time"]
    assert {key: np.shape(value) for key, value in found.items()} == {
        "aberration": {"array_velocity": (n_time, 3), "frequency_factor": (n_time,)},
        "channel_width": {"channel_width": ()},
        "hanning_smoothing": {"channel_width": (), "hanning_smoothing": ()},
        "integration_time": {"uvw_rotation": (n_time, 3)},
        "beam_motion": {"pointing_motion": (n_time, 2)},
    }[name]
    assert found.get("channel_width", 2e6) == 2e6 and found.get(
        "hanning_smoothing", True
    )


def test_the_check_of_a_run_changes_no_baselines():
    """It reads the longest of them once, and it describes the effects as the tasks do."""
    ms_xdt, checked = moving_antennas(), moving_antennas()
    stored, reads = ms_xdt.UVW.values, []
    lazy = indexing.LazilyIndexedArray(RecordingArray(stored, reads))
    checked["UVW"] = xr.Variable(ms_xdt.UVW.dims, lazy)
    check_data_effects({"vla": checked}, "base", OF_SMOOTHED_CHANNELS)
    assert len(reads) == 1 and stored[reads[0]].size < stored.size
    np.testing.assert_array_equal(checked.UVW.values, stored)

    add_data_effects({"vla": ms_xdt}, "base", OF_SMOOTHED_CHANNELS)
    before, after = (
        measurement_effects(node["observation_geometry_xds"].dataset)
        for node in (checked, ms_xdt)
    )
    assert before.keys() == after.keys() and len(after) == 6
    for name, value in after.items():
        np.testing.assert_array_equal(before[name], value, err_msg=name)
    # A check before the change of the same data does not hide that they have no scale yet.
    add_data_effects({"vla": checked}, "base", OF_SMOOTHED_CHANNELS)
    np.testing.assert_array_equal(checked.UVW.values, ms_xdt.UVW.values)
    assert np.nanmax(np.abs(ms_xdt.UVW.values / stored - 1.0)) > 5e-5


def test_each_measurement_set_has_its_own_widths():
    """As two spectral windows have, or data that were averaged in other ways."""
    length = moving_antennas().time.attrs["integration_time"]["data"]
    ps_xdt = {
        "narrow": moving_antennas(),
        "wide": moving_antennas(
            channel_width={"data": 8e6}, integration_time={"data": 3.0 * length}
        ),
    }
    add_data_effects(ps_xdt, "base", ["channel_width", "integration_time"])
    narrow, wide = (
        measurement_effects(ms_xdt["observation_geometry_xds"].dataset)
        for ms_xdt in ps_xdt.values()
    )
    assert (narrow["channel_width"], wide["channel_width"]) == (2e6, 8e6)
    np.testing.assert_allclose(wide["uvw_rotation"], 3.0 * narrow["uvw_rotation"])


@pytest.mark.parametrize("none", [None, []])
def test_a_geometry_without_effects_has_none(none):
    ms_xdt = measured_data()
    before = ms_xdt.copy(deep=True)
    add_data_effects({"vla": ms_xdt}, "base", none)
    xr.testing.assert_identical(ms_xdt, before)
    geometry_xds = ms_xdt["observation_geometry_xds"].dataset
    assert effects_of_geometry(geometry_xds) == []
    assert measurement_effects(geometry_xds) == {}


def test_only_antennas_with_data_move():
    """The others would hide the motion: of the antennas 1 and 3, whose baseline is left, and
    not of 0 and 2."""
    ms_xdt = moving_antennas().isel(time=slice(0, 3), baseline_id=[0])
    geometry_xdt = ms_xdt["observation_geometry_xds"]
    pointing = geometry_xdt.POINTING_RA_DEC.copy(deep=True)
    pointing[:, [0, 2]] = [1.0, 0.0]
    geometry_xdt["POINTING_RA_DEC"] = pointing
    add_data_effects({"vla": ms_xdt}, "base", ["beam_motion"])
    motion = geometry_xdt.POINTING_MOTION.values
    np.testing.assert_allclose(motion, [[0.0, MOTION]] * 3, atol=1e-10)


def test_the_baselines_turn_with_the_earth():
    """``r x uvw`` is the change of the truth, whose Earth turns about the pole of the
    catalogue: the axis of date is 2.6e-3 rad away from it."""
    time, integration_time = np.array([1.77e9, 1.78e9]), 10.0
    ra_dec = np.array([[1.0, 0.6], [4.0, -0.3]])
    uvw = np.random.default_rng(3).uniform(-1e4, 1e4, (2, 3))
    rotation = uvw_rotation(time, ra_dec, integration_time)
    for t in range(2):
        toward = exact.unit_vector(ra_dec[t])
        north, east = exact.north_and_east(toward)
        axes = np.stack([east, north, toward])
        baseline = uvw[t] @ axes
        change = exact.turned(baseline, integration_time / 2) - exact.turned(
            baseline, -integration_time / 2
        )
        found = np.cross(rotation[t], uvw[t])
        size = exact.TURN_OF_THE_EARTH * integration_time * np.linalg.norm(baseline)
        np.testing.assert_allclose(found, axes @ change, rtol=0, atol=3e-3 * size)
        assert np.linalg.norm(found) > 0.1 * size
