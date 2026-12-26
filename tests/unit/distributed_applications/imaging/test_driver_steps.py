"""Unit tests of the steps that the imaging drivers share."""

import numpy as np
import pytest

from astroviper.distributed_applications.imaging.driver_steps import (
    check_known_sky_image,
    check_task_inputs,
    make_empty_image_xds,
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


def _empty_image(n_pixels, cell_size):
    from xradio.image import make_empty_sky_image

    return make_empty_sky_image(
        phase_center=np.array([5.233686, 0.71094]),
        image_size=[n_pixels, n_pixels],
        cell_size=np.array([-cell_size, cell_size]),
        frequency_coords=np.array([1.0e9]),
        pol_coords=["I"],
        time_coords=[0],
        do_sky_coords=False,
    )


def test_known_sky_is_checked_before_the_imaging(tmp_path):
    """The path, the variable and the cells of the known sky; the number of its pixels may
    differ from that of the image."""
    image = _empty_image(16, 1e-4)
    for name, cell_size, variable in (
        ("sky", 1e-4, "SKY"),
        ("cells", 2e-4, "SKY"),
        ("model", 1e-4, "SKY_MODEL"),
    ):
        known_sky = _empty_image(32, cell_size)
        shape = tuple(
            known_sky.sizes[axis]
            for axis in ("time", "frequency", "polarization", "l", "m")
        )
        known_sky[variable] = (
            ("time", "frequency", "polarization", "l", "m"),
            np.zeros(shape),
        )
        known_sky.attrs["data_groups"] = {"base": {"sky": variable}}
        known_sky.to_zarr(tmp_path / f"{name}.img.zarr")
    check_known_sky_image(str(tmp_path / "sky.img.zarr"), image)
    for name, message in (
        ("nowhere", r"nowhere.img.zarr'?: nowhere.img.zarr cannot be opened"),
        ("cells", "along l its cells are 2 times as large.*'image_size': \\[16, 16\\]"),
        ("model", "model.img.zarr has no variable SKY, the sky in Jy/pixel"),
    ):
        with pytest.raises(ValueError, match=message) as refused:
            check_known_sky_image(str(tmp_path / f"{name}.img.zarr"), image)
        assert str(refused.value).startswith("report_known_sky_image='")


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
