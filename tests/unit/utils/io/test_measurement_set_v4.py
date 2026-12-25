"""Unit tests for the readers of :mod:`astroviper.utils.io.measurement_set_v4`.

Its writers are tested with the datasets that they write, in
``tests/unit/processing_functions/simulation/test_measurement_set_layout.py``, and
:func:`~astroviper.utils.io.measurement_set_v4.attach_sub_datasets` with the loaders, in
``tests/unit/node_tasks/test_load_data.py``.
"""

import numpy as np
import pytest
import xarray as xr

from astroviper.utils.io.measurement_set_v4 import (
    add_sub_dataset,
    observation_sub_dataset_names,
)


@pytest.mark.parametrize(
    "name, own_time",
    [
        ("pointing_xds", "time_pointing"),
        ("field_and_source_base_xds", "time_field_and_source"),
    ],
)
def test_a_sub_dataset_of_other_times_gets_an_axis_of_its_own(name, own_time):
    """The dataset of an ephemeris has two axes: the phase centre is at the times of the
    data, the source at those of the ephemeris."""
    attrs = {"type": "time", "units": "s"}
    sub_xds = xr.Dataset(
        {
            "DIRECTION": ("time", [1.0, 2.0, 3.0]),
            "SOURCE_DIRECTION": ("time_ephemeris", [4.0, 5.0]),
        },
        {"time": ("time", [10.0, 20.0, 30.0], attrs), "time_ephemeris": [0.0, 60.0]},
    )
    for times, dimension in [(slice(None), "time"), (slice(1, 3), own_time)]:
        ms_xdt = xr.DataTree(sub_xds[["time"]].isel(time=times))
        add_sub_dataset(ms_xdt, name, sub_xds)
        attached = ms_xdt[name].DIRECTION
        assert attached.dims == (dimension,)
        np.testing.assert_array_equal(attached[dimension], [10.0, 20.0, 30.0])
        assert attached[dimension].attrs == {"type": dimension, "units": "s"}
        xr.testing.assert_identical(
            ms_xdt[name].SOURCE_DIRECTION, sub_xds.SOURCE_DIRECTION
        )
    assert sub_xds.time.attrs == attrs


def test_the_data_group_names_the_field_and_source_dataset():
    data_group = {"uvw": "UVW", "field_and_source": "field_and_source_corrected_xds"}
    needed = ["antenna_xds", "field_and_source_corrected_xds"]
    for optional in ([], ["pointing_xds"]):
        there = ["weather_xds", *optional, "field_and_source_base_xds", *needed]
        names = observation_sub_dataset_names("ms", data_group, there)
        assert names == needed + optional
    with pytest.raises(KeyError, match="data group of ms names no field_and_source"):
        observation_sub_dataset_names("ms", {"uvw": "UVW"}, there)
    with pytest.raises(KeyError, match=r"ms does not have.*\['field_and_source_corr"):
        observation_sub_dataset_names("ms", data_group, ["antenna_xds"])
