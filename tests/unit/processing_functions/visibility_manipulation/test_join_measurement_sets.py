"""Measurement Sets of one mosaic, joined along the time."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.coordinates.observation_geometry import (
    add_observation_geometry,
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
from astroviper.processing_functions.visibility_manipulation import (
    join_measurement_sets,
    times_of_measurement_sets,
)
from astroviper.utils.data_group_tools import create_ps_xdt_data_groups_in_and_out
from astroviper.utils.data_tree import release_data_tree
from tests.utils.traced_memory import traced_memory

FIELD_NAME = np.array(["a", "field 2", "b", "field 10"])
FIELD_RA_DEC = np.array([(1.0, 0.7), (1.004, 0.7), (1.0, 0.703), (1.004, 0.703)])
FIELD_OF_TIME = np.array([0, 1, 2, 3, 1, 2, 0])


@pytest.fixture
def whole():
    """A mosaic of four fields in one Measurement Set, with the geometry of each time."""
    time = make_time_coordinate(
        {
            "time_start": "2026-03-01T14:00:00",
            "time_delta": 60.0,
            "n_samples": len(FIELD_OF_TIME),
        }
    )
    antenna_xds = read_telescope_layout("vla.d", antenna_selection=[5, 0, 9, 3])
    frequency = {"freq_start": 3e9, "freq_delta": 1e6, "n_channels": 2}
    xds = make_empty_visibility_xds(
        time,
        make_frequency_coordinate(frequency),
        ["RR", "LL"],
        antenna_xds,
        FIELD_NAME[FIELD_OF_TIME],
    )
    rng = np.random.default_rng(3)
    dims = ("time", "baseline_id", "frequency", "polarization")
    shape = tuple(xds.sizes[dim] for dim in dims)
    visibility = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    xds["VISIBILITY"] = (dims, visibility.astype(np.complex64), {"units": "Jy"})
    xds["WEIGHT"] = (dims, rng.uniform(1.0, 2.0, shape).astype(np.float32))
    xds["FLAG"] = (dims, rng.uniform(size=shape) < 0.1)
    xds["UVW"] = ((*dims[:2], "uvw_label"), rng.normal(size=(*shape[:2], 3)))
    pointing = rng.normal(FIELD_RA_DEC[FIELD_OF_TIME, None], 1e-4, (shape[0], 4, 2))
    ms_xdt = xr.DataTree.from_dict(
        {
            "/": xds,
            "antenna_xds": antenna_xds,
            "field_and_source_base_xds": make_field_and_source_xds(
                FIELD_NAME, FIELD_RA_DEC, "icrs"
            ),
            "pointing_xds": make_pointing_xds(
                pointing, time, antenna_xds.antenna_name.values, "icrs"
            ),
        }
    )
    add_observation_geometry({"whole": ms_xdt}, "base", "icrs", 2, [0, 1, 1, 0])
    return ms_xdt


def in_parts(whole):
    """A Measurement Set for each field, as the converters make them."""
    parts = {}
    for number, name in enumerate(FIELD_NAME):
        part = whole.isel(time=np.flatnonzero(FIELD_OF_TIME == number)).copy(deep=True)
        fields = whole["field_and_source_base_xds"].to_dataset(inherit=False)
        part["field_and_source_base_xds"] = xr.DataTree(fields.sel(field_name=[name]))
        part.attrs["creation_date"] = f"2026-12-0{number + 1}"
        part.attrs["data_groups"]["base"]["date"] = f"2026-12-0{number + 1}"
        parts[f"ms_{number}"] = part
    return parts


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (2, 0, 3, 1), (3, 2, 1, 0)])
def test_the_parts_give_the_whole_in_any_order(whole, order):
    parts = in_parts(whole)
    ps_xdt = xr.DataTree.from_dict({f"ms_{i}": parts[f"ms_{i}"] for i in order})
    ps_xdt.attrs["type"] = "processing_set"
    joined = join_measurement_sets(ps_xdt)

    assert joined.attrs == {"type": "processing_set"}
    ((name, ms_xdt),) = joined.items()
    assert name == f"ms_{order[0]}"
    assert set(ms_xdt.children) == {"antenna_xds", "observation_geometry_xds"}
    source = ms_xdt.coords["measurement_set_name"]
    assert source.values.tolist() == [f"ms_{number}" for number in FIELD_OF_TIME]
    xr.testing.assert_equal(
        ms_xdt.to_dataset().drop_vars(source.name), whole.to_dataset()
    )
    for child in ms_xdt.children:
        xr.testing.assert_identical(
            ms_xdt[child].to_dataset(), whole[child].to_dataset()
        )
    assert ms_xdt.VISIBILITY.dtype == np.complex64
    assert ms_xdt.VISIBILITY.attrs == {"units": "Jy"}
    # The dataset of the fields is gone, and so is its name.
    data_group = dict(
        whole.attrs["data_groups"]["base"], date=f"2026-12-0{order[0] + 1}"
    )
    del data_group["field_and_source"]
    assert ms_xdt.attrs["data_groups"] == {"base": data_group}


def test_two_parts_with_one_time_in_common(whole):
    """Both rows of this time stay, each with its own geometry and the name of its part."""
    first, second = (
        whole.isel(time=times).copy(deep=True) for times in ([0, 2, 3], [1, 2])
    )
    second.VISIBILITY[:] *= 2.0
    second["observation_geometry_xds"].POINTING_RA_DEC[:] += 1.0
    joined = join_measurement_sets({"first": first, "second": second})["first"]
    rows = [(whole, 0), (second, 0), (whole, 2), (second, 1), (whole, 3)]
    np.testing.assert_array_equal(joined.time, whole.time[[0, 1, 2, 2, 3]])
    for i_time, (source, i_source) in enumerate(rows):
        for node in ("", "observation_geometry_xds/"):
            name = f"{node}{'POINTING_RA_DEC' if node else 'VISIBILITY'}"
            np.testing.assert_array_equal(joined[name][i_time], source[name][i_source])
    times = times_of_measurement_sets("first", joined)
    assert {
        name: np.arange(5)[of_part].tolist() for name, of_part in times.items()
    } == {
        "first": [0, 2, 4],
        "second": [1, 3],
    }
    assert times_of_measurement_sets("alone", second) == {"alone": slice(None)}


def rename_antenna(ms_xdt):
    names = ms_xdt["antenna_xds"].antenna_name.values.copy()
    names[-1] = "other"
    for child in ("antenna_xds", "observation_geometry_xds"):
        xds = ms_xdt[child].to_dataset(inherit=False)
        ms_xdt[child] = xr.DataTree(xds.assign_coords(antenna_name=names))


def in_place(name, function):
    """A change of the values of one variable."""

    def change(ms_xdt):
        ms_xdt[name].values[...] = function(ms_xdt[name].values)

    return change


def of_dataset(function):
    def change(ms_xdt):
        ms_xdt.dataset = function(ms_xdt.to_dataset(inherit=False))

    return change


GEOMETRY = "observation_geometry_xds"
CHANGES = {
    "name of an antenna": rename_antenna,
    "position": in_place("antenna_xds/ANTENNA_POSITION", lambda xyz: xyz + 1.0),
    "antennas of the baselines": in_place(
        "baseline_antenna1_name", lambda names: names[::-1]
    ),
    "number of baselines": of_dataset(lambda xds: xds.isel(baseline_id=slice(1, 6))),
    "receptors": in_place(
        f"{GEOMETRY}/ANTENNA_RECEPTOR_ANGLE", lambda angle: angle + 1
    ),
    "beam models": in_place(f"{GEOMETRY}/BEAM_MODEL_MAP", lambda number: 1 - number),
    "frame": lambda ms_xdt: ms_xdt[GEOMETRY].attrs.update(frame="fk5"),
    "integration time": lambda ms_xdt: ms_xdt.time.attrs.update(
        integration_time={**ms_xdt.time.attrs["integration_time"], "data": 2.0}
    ),
    "channels": of_dataset(lambda xds: xds.assign_coords(frequency=xds.frequency + 1)),
    "channels of the image": lambda ms_xdt: ms_xdt.frequency.attrs.update(
        image_frequency_boundaries=[1.0]
    ),
    "observer of the frequencies": lambda ms_xdt: ms_xdt.frequency.attrs.update(
        observer="TOPO"
    ),
    "width of the channels": lambda ms_xdt: ms_xdt.frequency.attrs.update(
        channel_width={**ms_xdt.frequency.attrs["channel_width"], "data": 2e6}
    ),
    "polarizations": of_dataset(lambda xds: xds.isel(polarization=[1, 0])),
    "variables": of_dataset(lambda xds: xds.drop_vars("WEIGHT")),
    "precision": of_dataset(lambda xds: xds.assign(WEIGHT=xds.WEIGHT.astype("f8"))),
    "data group": lambda ms_xdt: ms_xdt.attrs["data_groups"]["base"].update(weight="W"),
}


@pytest.mark.parametrize("changed", CHANGES)
def test_what_is_different_stays_apart(whole, changed):
    parts = in_parts(whole)
    CHANGES[changed](parts["ms_1"])
    before = parts["ms_1"].copy(deep=True)
    before.name = "ms_1"
    del before.attrs["data_groups"]["base"]["field_and_source"]
    joined = join_measurement_sets(parts)
    assert list(joined) == ["ms_0", "ms_1"]
    assert joined["ms_0"].sizes["time"] == np.count_nonzero(FIELD_OF_TIME != 1)
    # With all of its sub-datasets, and without a copy of its data.
    xr.testing.assert_identical(joined["ms_1"], before)
    assert np.shares_memory(joined["ms_1"].VISIBILITY, parts["ms_1"].VISIBILITY)


def test_the_name_of_the_spectral_window_does_not_matter(whole):
    parts = in_parts(whole)
    parts["ms_1"].frequency.attrs["spectral_window_name"] = "EVLA_S#A0C0#18"
    assert list(join_measurement_sets(parts)) == ["ms_0"]


def test_joined_and_single_sets_have_the_same_data_groups(whole):
    """The imager needs them. Here three epochs have the same antennas, and one other ones."""
    parts = in_parts(whole)
    rename_antenna(parts["ms_3"])
    joined = join_measurement_sets(parts)
    assert list(joined) == ["ms_0", "ms_3"]
    of_image = ("base", "natural", {"weight_imaging": "WEIGHT_IMAGING"}, True)
    create_ps_xdt_data_groups_in_and_out(joined, *of_image)


def test_the_input_stays_as_it_is(whole):
    parts = in_parts(whole)
    CHANGES["polarizations"](parts["ms_3"])
    before = {name: part.copy(deep=True) for name, part in parts.items()}
    joined = join_measurement_sets(parts)
    for ms_xdt in joined.values():
        ms_xdt.attrs["data_groups"]["new"] = {"weight": "WEIGHT"}
    joined["ms_0"].VISIBILITY[:] = 0.0
    for name, part in parts.items():
        xr.testing.assert_identical(part, before[name])


def test_the_result_is_the_only_copy_of_the_data(whole):
    parts = in_parts(whole)
    for part in parts.values():
        data = np.ones((part.sizes["time"], 100_000))
        part["DATA"] = xr.DataArray(data, dims=("time", "sample"))
    size = len(FIELD_OF_TIME) * 800_000
    peak, _ = traced_memory(lambda: join_measurement_sets(parts))
    assert size < peak < 1.1 * size
    # Nothing is left in a reference cycle after the caller takes the result apart.
    _, held = traced_memory(lambda: release_data_tree(join_measurement_sets(parts)))
    assert held < 0.1 * size


def test_no_join_without_the_geometry(whole):
    parts = in_parts(whole)
    del parts["ms_2"]["observation_geometry_xds"]
    with pytest.raises(KeyError, match="'ms_2' has no observation_geometry_xds"):
        join_measurement_sets(parts)
