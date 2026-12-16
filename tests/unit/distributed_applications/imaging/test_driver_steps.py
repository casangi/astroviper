"""Unit tests of the steps that the imaging drivers share."""

import numpy as np
import pandas as pd
import pytest

from astroviper.distributed_applications.imaging.driver_steps import (
    check_task_inputs,
    make_empty_image_xds,
    with_resource_usage,
)
from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_SINGLE_FIELD,
    CUBE_SINGLE_FIELD,
)


@pytest.mark.parametrize(
    "application_name, description",
    [
        (
            "image_cube_single_field",
            "Created by the image_cube_single_field driver; "
            "populated by its node tasks.",
        ),
        (
            "image_continuum_single_field",
            "Created by the image_continuum_single_field driver; "
            "populated by its node tasks.",
        ),
    ],
    ids=["cube", "continuum"],
)
def test_each_data_group_names_the_application(application_name, description):
    """The data groups of the kept variables replace the base placeholder,
    each described as made by the driver."""
    timing = {}
    img_xds = make_empty_image_xds(
        {
            "phase_direction": np.array([5.233686, 0.71094]),
            "image_size": [8, 8],
            "cell_size": np.array([-8.0, 8.0]) * np.pi / (180 * 3600),
            "frequency_coords": [1.0e9, 1.5e9],
            "polarization_coords": ["I"],
            "time_coords": [0],
        },
        ["sky_residual", "sky_model"],
        application_name,
        timing,
    )
    groups = img_xds.attrs["data_groups"]
    assert sorted(groups) == ["model", "residual"]
    assert [group["description"] for group in groups.values()] == [description] * 2
    assert list(timing) == ["T_make_empty_image_xds"]


@pytest.mark.parametrize(
    "mode", [CUBE_SINGLE_FIELD, CONTINUUM_SINGLE_FIELD], ids=["cube", "continuum"]
)
def test_partitions_are_checked_before_the_preflight(monkeypatch, mode):
    """The preflight gets the driver's configuration after the channel
    partitions pass; a refused partition stops before it."""
    from astroviper.node_tasks.imaging import config_check
    from astroviper.processing_functions.imaging.config_check import (
        param_check_driver_workflow,
    )

    calls, refusals = [], []

    def check_channel_partitions(mapping, ps_xdt, *, image_params, mode):
        calls.append(("partitions", mapping, ps_xdt, image_params, mode))
        if refusals:
            raise refusals.pop()

    def preflight_imaging_inputs(ps_xdt, config, *, mode):
        calls.append(("preflight", ps_xdt, config, mode))
        return {"diagnostics": True}

    monkeypatch.setattr(
        param_check_driver_workflow,
        "check_channel_partitions",
        check_channel_partitions,
    )
    monkeypatch.setattr(
        config_check, "preflight_imaging_inputs", preflight_imaging_inputs
    )
    mapping, ps_xdt, config, image_params = {0: {}}, object(), {}, {}
    timing = {}
    diagnostics = check_task_inputs(
        mapping, ps_xdt, config, image_params=image_params, mode=mode, timing=timing
    )
    (partitions, *partition_args), (preflight, *preflight_args) = calls
    assert (partitions, preflight) == ("partitions", "preflight")
    for args, given in (
        (partition_args, (mapping, ps_xdt, image_params, mode)),
        (preflight_args, (ps_xdt, config, mode)),
    ):
        assert all(a is b for a, b in zip(args, given, strict=True))
    assert diagnostics == {"diagnostics": True}
    assert list(timing) == ["T_input_preflight"]

    calls.clear()
    timing.clear()
    refusals.append(ValueError("Channel partition refused"))
    with pytest.raises(ValueError, match="Channel partition refused"):
        check_task_inputs(
            mapping, ps_xdt, config, image_params=image_params, mode=mode, timing=timing
        )
    assert [call[0] for call in calls] == ["partitions"]
    assert timing == {}


def test_resource_usage_becomes_columns_of_a_copy():
    """A list series becomes one cell of the one-row frame and a scalar
    broadcasts; the frame given is left as it was."""
    timing = pd.DataFrame({"task_id": [7], "T_load": [0.5]})
    frame = with_resource_usage(
        timing, {"cpu_percent": [10.0, 20.0], "sample_interval_seconds": 0.25}
    )
    pd.testing.assert_frame_equal(
        frame,
        pd.DataFrame(
            {
                "task_id": [7],
                "T_load": [0.5],
                "cpu_percent": [[10.0, 20.0]],
                "sample_interval_seconds": [0.25],
            }
        ),
    )
    pd.testing.assert_frame_equal(
        timing, pd.DataFrame({"task_id": [7], "T_load": [0.5]})
    )
