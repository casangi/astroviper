"""What imaging with beam models checks in the stored data before a run writes anything."""

import dask.array as da
import numpy as np
import pytest
import toolviper.utils.logger as logger
import xarray as xr
from dask import delayed
from xarray.core import indexing

from astroviper.node_tasks.imaging import config_check
from astroviper.processing_functions.imaging.config_check import (
    CUBE_MOSAIC,
    CUBE_SINGLE_FIELD,
    wide_field,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    complete_cycle_control_params,
)
from astroviper.processing_functions.simulation.measurement_set_layout import (
    make_empty_visibility_xds,
    make_field_and_source_xds,
    make_frequency_coordinate,
    make_pointing_xds,
    make_time_coordinate,
)
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.visibility_prediction.test_data_effects import (
    OF_SMOOTHED_CHANNELS,
)
from tests.unit.utils.io.test_measurement_set_v2_input import RecordingArray

N_TIME = 5
TIME = make_time_coordinate(
    {"time_start": "2026-03-01T14:00:00", "time_delta": 10.0, "n_samples": N_TIME}
)
CENTER = np.array([4.9, 0.3])  # high above the VLA at this time
AIRY = {"func": "airy", "dish_diameter": 25.0, "max_rad_1GHz": None}


def forbidden_read():
    raise AssertionError("The checks read samples of the visibilities.")


def measurement_set(antennas=(5, 0, 9, 3), frequency=3.0e9, center=CENTER, w=0.0):
    """A Measurement Set as on disk, with two channels. ``w`` (m) is that of one row of the
    last time."""
    antenna_xds = read_telescope_layout(
        "vla.d", antenna_selection=list(antennas), polarization_type=["R", "L"]
    )
    names = antenna_xds.antenna_name.values
    channels = {"freq_start": frequency, "freq_delta": 1e8, "n_channels": 2}
    ms_xds = make_empty_visibility_xds(
        TIME,
        make_frequency_coordinate(channels),
        field.CORRELATIONS["circular"],
        antenna_xds,
        np.full(N_TIME, "field"),
    )
    shape = tuple(ms_xds.sizes[name] for name in field.DIMS)
    for name, dtype in {"VISIBILITY": "c8", "WEIGHT": "f4", "FLAG": bool}.items():
        samples = da.from_delayed(delayed(forbidden_read)(), shape, dtype)
        ms_xds[name] = (field.DIMS, samples)
    uvw = np.zeros((N_TIME, ms_xds.sizes["baseline_id"], 3))
    uvw[-1, 2, 2] = -w
    uvw[0, 1] = np.nan
    ms_xds["UVW"] = (("time", "baseline_id", "uvw_label"), da.from_array(uvw, 2))
    pointing = np.broadcast_to(center, (N_TIME, len(names), 2))
    return xr.DataTree.from_dict(
        {
            "/": ms_xds,
            "antenna_xds": antenna_xds,
            "field_and_source_base_xds": make_field_and_source_xds(
                np.array(["field"]), np.array([center]), "icrs"
            ),
            "pointing_xds": make_pointing_xds(pointing, TIME, names, "icrs"),
        }
    ).copy(deep=False)


def preflight(
    ps_xdt, frequency=(3.0e9, 3.1e9), center=CENTER, mode=CUBE_SINGLE_FIELD, **config
):
    """The record for the image of the small field, with an aperture model for the
    antennas that are not on the north arm, the phase centres and the integrations."""
    img_xds = field.empty_image(field.CORRELATIONS["circular"], center, frequency)
    names = {
        name
        for ms_xdt in ps_xdt.values()
        for name in ms_xdt["antenna_xds"].antenna_name.values
    }
    return config_check.preflight_wide_field_inputs(
        ps_xdt,
        img_xds,
        {
            "beam_models": [field.beam_dataset(field.BEAM_MODELS[0], "circular"), AIRY],
            "beam_model_map": {name: int(name.startswith("N")) for name in names},
            "gridder": "w_projection",
            "processing_set_data_group_name": "base",
            "image_params": field.image_params(center, frequency),
            "deconvolver": "asp",
            "cycle_control_params": complete_cycle_control_params(
                {"max_iter": 1000}, wide_field=True
            ),
            **config,
        },
        mode=mode,
    )


def test_the_record_comes_from_the_metadata_and_uvw(monkeypatch, tmp_path):
    """``uvw`` is read in blocks. The set with other channels has another phase centre, and
    nobody looks at it."""
    monkeypatch.setattr(config_check, "UVW_ROWS_PER_BLOCK", 7)  # one or two times
    ps_xdt = {
        "ms_0": measurement_set(w=100.0),
        "ms_1": measurement_set(antennas=(2, 7, 20), w=400.0),
        "other": measurement_set(frequency=5e9, center=[4.8, 0.1], w=1e5),
    }
    reads = {}
    for name, ms_xdt in ps_xdt.items():
        uvw = RecordingArray(ms_xdt.UVW.values, reads.setdefault(name, []))
        lazy = indexing.LazilyIndexedArray(uvw)
        ms_xdt["UVW"] = xr.Variable(ms_xdt.UVW.dims, lazy)
    path = tmp_path / "synthetic.arm.zarr"
    model = field.beam_dataset(field.BEAM_MODELS[0], "circular")
    model.to_zarr(path, group="a_dish", consolidated=False)
    record, phase_centers, integrations = preflight(
        ps_xdt, beam_models=[f"{path}/a_dish", AIRY], data_effects=OF_SMOOTHED_CHANNELS
    )
    assert phase_centers is None and integrations is None
    assert not reads.pop("other")
    for name, of_set in reads.items():
        rows = np.empty((N_TIME, ps_xdt[name].sizes["baseline_id"]), dtype=bool)
        assert max(rows[key[:2]].size for key in of_set) <= 7
    assert record["data_effects"] == OF_SMOOTHED_CHANNELS
    one_minus_n = 1.0 - np.sqrt(1.0 - (40 * field.CELL) ** 2)
    assert record["largest_w_phase"] == pytest.approx(
        400.0 * 3.1e9 / 299792458.0 * one_minus_n, rel=5e-3
    )
    assert [model["name"] for model in record["beam_models"]] == [
        "a_dish",
        "airy, 25 m",
    ]
    assert record["parallactic_angle_site"] == "array"
    for ms_xdt in ps_xdt.values():
        assert "pointing_xds" in ms_xdt.children
        assert "observation_geometry_xds" not in ms_xdt.children
        assert ms_xdt.sizes["frequency"] == 2


def without_pointing_table(ms_xdt):
    del ms_xdt["pointing_xds"]


def on_an_equatorial_mount(ms_xdt):
    antenna_xds = ms_xdt["antenna_xds"].dataset
    mount = ("antenna_name", np.full(antenna_xds.sizes["antenna_name"], "EQUATORIAL"))
    ms_xdt["antenna_xds"].dataset = antenna_xds.assign_coords(mount=mount)


def with_frequencies_of_nobody(ms_xdt):
    ms_xdt.frequency.attrs["observer"] = "REST"


def without_channel_width(ms_xdt):
    del ms_xdt.frequency.attrs["channel_width"]


@pytest.mark.parametrize(
    "change, options, message",
    [
        (without_pointing_table, {}, "pointing='phase_center'"),
        (with_frequencies_of_nobody, {"data_effects": ["aberration"]}, "'ms_0' does not fit data_effects .*observer .*'REST'"),
        (without_channel_width, {"data_effects": ["channel_width"]}, "'ms_0' does not fit data_effects .*'channel_width'"),
        (None, {"data_effects": ["beam_motion"], "pointing": "phase_center"}, "'beam_motion'.* must be 'pointing_table'"),
        (on_an_equatorial_mount, {}, "aperture model needs antennas with the mount ALT-AZ"),
        (None, {"beam_model_map": {"W06": 0}}, "beam_model_map has no beam model for"),
        (None, {"beam_models": [field.beam_dataset(field.BEAM_MODELS[0], "linear"), AIRY]}, "receptors"),
        (None, {"frequency": (1e9,)}, "no source channels match"),
        (None, {"gridder": "anti_alias"}, "gridder='w_projection'"),
    ],
)  # fmt: skip
def test_data_that_cannot_be_imaged_are_refused(change, options, message):
    ms_xdt = measurement_set(w=5e3)
    if change is not None:
        change(ms_xdt)
    with pytest.raises(ValueError, match=message):
        preflight({"ms_0": ms_xdt}, **options)


@pytest.fixture
def warnings(monkeypatch):
    messages = []
    monkeypatch.setattr(logger, "warning", messages.append)
    return messages


def test_warnings_come_once_for_all_measurement_sets(warnings):
    ps_xdt = {f"ms_{i}": measurement_set(frequency=5e9) for i in range(3)}
    for ms_xdt in ps_xdt.values():
        without_pointing_table(ms_xdt)
    preflight(ps_xdt, frequency=(5.0e9, 5.1e9), pointing="phase_center")
    of_the_channels, of_the_radius = warnings
    assert "is for 2.5 to 3.6 GHz and the channels span 5 to 5.1 GHz" in of_the_channels
    assert "is for a radius of 2.94 arcmin at 5.1 GHz" in of_the_radius


def test_a_field_below_the_horizon(warnings):
    center = [CENTER[0] + np.pi, -CENTER[1]]
    preflight({"ms_0": measurement_set(center=center)}, center=center)
    assert "100.0% of the pointings" in warnings[0] and "do not fit" in warnings[0]


def set_with_weights(antennas=(5, 0, 9, 3)):
    """A Measurement Set whose weights and flags can be read, its pointing table, its flags,
    and the weights of its samples ``[time, baseline]``."""
    ms_xdt = measurement_set(antennas)
    shape = tuple(ms_xdt.sizes[name] for name in field.DIMS)
    weight = np.random.default_rng(2).uniform(0.5, 2.0, shape).astype("f4")
    ms_xdt["WEIGHT"] = xr.DataArray(weight, dims=field.DIMS)
    ms_xdt["FLAG"] = xr.DataArray(np.zeros(shape, dtype=bool), dims=field.DIMS)
    pointing_xdt = ms_xdt["pointing_xds"]
    pointing_xdt["POINTING_BEAM"] = pointing_xdt.POINTING_BEAM.copy(deep=True)
    pointing = pointing_xdt.POINTING_BEAM.values
    return ms_xdt, pointing, ms_xdt.FLAG.values, weight.sum(axis=(2, 3))


def of_directions(warnings):
    return [message for message in warnings if "no direction" in message]


def test_the_data_of_antennas_without_a_direction_are_named(monkeypatch, warnings):
    """Of four antennas the second has no direction at the times 1 and 2, and the fourth
    none at the last time, where all of its data are flagged."""
    monkeypatch.setattr(wide_field, "_WEIGHTS_PER_BLOCK", 100)  # two times
    ms_xdt, pointing, flag, weight = set_with_weights()
    other, _, _, weight_of_other = set_with_weights(antennas=(2, 7, 20))
    ps_xdt = {"ms_0": ms_xdt, "ms_1": other}
    pointing[1:3, 1] = pointing[-1, 3] = np.nan
    antenna1, antenna2 = (ms_xdt[f"baseline_antenna{i}_name"].values for i in (1, 2))
    second, fourth = ms_xdt["antenna_xds"].antenna_name.values[[1, 3]]
    of_second = (antenna1 == second) | (antenna2 == second)
    of_fourth = (antenna1 == fourth) | (antenna2 == fourth)
    flag[-1, of_fourth, :, 2] = True  # one correlation is enough
    weight[-1, of_fourth] = 0.0
    part = weight[1:3, of_second].sum() / (weight.sum() + weight_of_other.sum())

    preflight(ps_xdt)
    (message,) = of_directions(warnings)
    assert f"antennas ['{second}'] in 2 integrations" in message
    assert "from 2026-03-01T14:00:15 to 2026-03-01T14:00:25" in message
    assert f"This is {part:.2%} of the weight" in message
    assert "pointing='phase_center'" in message

    # With flags nothing is lost, and no weight is read if every direction is known.
    warnings.clear()
    flag[1:3, of_second] = True
    preflight(ps_xdt)
    preflight({"ms_0": measurement_set()})
    assert not of_directions(warnings)


def test_half_of_the_data_need_a_direction(warnings):
    """Without two of four antennas five of six baselines are lost, at 2 or 4 of 5 times."""
    ms_xdt, pointing, _, _ = set_with_weights()
    pointing[:2, [0, 2]] = np.nan
    preflight({"ms_0": ms_xdt})
    (message,) = of_directions(warnings)
    assert "in 2 integrations" in message
    pointing[:4, [0, 2]] = np.nan
    with pytest.raises(ValueError, match="no direction.*4 integr.*'phase_center'"):
        preflight({"ms_0": ms_xdt})


def test_a_mosaic_needs_the_directions_of_the_integrations_that_reach_it(warnings):
    """At the first time one antenna has no direction and the others point elsewhere. At the
    last time no antenna has one."""
    ms_xdt, pointing, _, weight = set_with_weights()
    pointing[0] = CENTER + [0.0, 0.3]
    pointing[0, 1] = pointing[-1] = np.nan
    _, phase_centers, integrations = preflight(
        {"ms_0": ms_xdt}, mode=CUBE_MOSAIC, gridder="aw_projection"
    )
    assert phase_centers.N_TIME_USED.values.tolist() == [[N_TIME - 2] * 2]
    reaches = integrations["reaches_image"]["ms_0"]
    assert reaches.values.tolist() == [[0 < i < N_TIME - 1] * 2 for i in range(N_TIME)]
    assert integrations["sample_step"] == {"ms_0": pytest.approx(10.0)}
    (message,) = of_directions(warnings)
    assert "in 1 integrations from 2026-03-01T14:00:45" in message
    assert f"This is {weight[-1].sum() / weight[1:].sum():.2%} of" in message

    pointing[:] = np.nan
    with pytest.raises(ValueError, match="no antenna has a direction.*'phase_center'"):
        preflight({"ms_0": ms_xdt}, mode=CUBE_MOSAIC, gridder="aw_projection")


def test_only_the_integrations_that_reach_a_mosaic_count(monkeypatch):
    """The other ones have a larger w, and point below the horizon."""
    monkeypatch.setattr(config_check, "UVW_ROWS_PER_BLOCK", 7)
    used = measurement_set(w=400.0)
    mosaic = {"mode": CUBE_MOSAIC, "gridder": "aw_projection"}
    expected, _, _ = preflight({"used": used}, **mosaic)
    partly = measurement_set(antennas=(2, 7, 20), w=1e5)
    away = [CENTER[0] + np.pi, -CENTER[1]]
    partly["pointing_xds"].POINTING_BEAM[-1] = away
    record, phase_centers, _ = preflight(
        {
            "away": measurement_set(center=away, w=1e6),
            "partly": partly,
            "used": used,
        },
        **mosaic,
    )
    assert record["n_time_outside_image"] == N_TIME + 1
    assert record["largest_w_phase"] == expected["largest_w_phase"] > 0
    assert dict(
        zip(
            phase_centers.measurement_set.values,
            phase_centers.N_TIME_USED.values.tolist(),
            strict=True,
        )
    ) == {"partly": [N_TIME - 1] * 2, "used": [N_TIME] * 2}
    assert phase_centers.n_phase_center_outside_image == 1


def test_a_beam_must_reach_a_mosaic_in_each_of_its_channels():
    """The channels at 5 GHz have a Measurement Set of their own."""
    options = {
        "frequency": (3.0e9, 3.1e9, 5.0e9, 5.1e9),
        "mode": CUBE_MOSAIC,
        "gridder": "aw_projection",
    }
    ps_xdt = {"low": measurement_set(), "high": measurement_set(frequency=5e9)}
    preflight(ps_xdt, **options)
    ps_xdt["high"] = measurement_set(frequency=5e9, center=CENTER + [0.0, 0.05])
    with pytest.raises(ValueError, match="No beam reaches the image at 5.1 GHz"):
        preflight(ps_xdt, **options)
