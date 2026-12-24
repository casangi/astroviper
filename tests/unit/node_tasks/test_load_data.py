"""Unit tests for :mod:`astroviper.node_tasks.load_data`."""

import numpy as np
import pytest
import xarray as xr

from astroviper.node_tasks import load_data


@pytest.fixture
def image_store(tmp_path):
    from tests.unit.processing_functions.image_analysis.moments_test_utils import (
        make_test_image_xds,
        write_test_image,
    )

    path = str(tmp_path / "image.img.zarr")
    write_test_image(make_test_image_xds(n_frequency=5, n_l=12, n_m=10), path)
    return path


def test_open_image_engines_agree(image_store):
    chunk = load_data.open_image("chunk", image_store)
    xradio = load_data.open_image("xradio", image_store)
    xr.testing.assert_identical(chunk.load(), xradio.load())


def test_load_image_engines_agree(image_store):
    selection = {"frequency": slice(1, 4), "m": 3}
    chunk = load_data.load_image("chunk", image_store, selection)
    xradio = load_data.load_image("xradio", image_store, selection)
    xr.testing.assert_identical(chunk.load(), xradio.load())


def test_load_image_reads_fits(tmp_path):
    from xradio.image import write_image

    from tests.unit.processing_functions.image_analysis.moments_test_utils import (
        make_test_image_xds,
    )

    image = make_test_image_xds(n_l=12, n_m=10, with_mask=False)
    path = str(tmp_path / "image.fits")
    write_image(image, path, out_format="fits")
    for i_channel in (2, np.int64(2)):
        selection = {"frequency": i_channel, "m": slice(1, 4)}
        channel = load_data.load_image("chunk", path, selection)
        np.testing.assert_allclose(
            channel.SKY.values, image.SKY.isel(frequency=[2], m=slice(1, 4)).values
        )


def test_refuses_unknown_engine(image_store):
    with pytest.raises(ValueError, match="io_engine must be"):
        load_data.open_image("zarr", image_store)


def test_stored_data_group(tmp_path):
    import json
    import os

    ms = tmp_path / "ps.zarr" / "ms0"
    os.makedirs(ms)
    group = {"correlated_data": "VISIBILITY", "uvw": "UVW"}
    (ms / "zarr.json").write_text(
        json.dumps({"attributes": {"data_groups": {"base": group}}})
    )
    assert (
        load_data.stored_data_group(str(tmp_path / "ps.zarr"), "ms0", "base") == group
    )


def test_load_processing_set_engines_agree(tmp_path):
    from xradio.measurement_set import open_processing_set

    from tests.unit.distributed_applications.imaging.test_image_cube_single_field import (
        _simulate_point_source,
    )

    store = _simulate_point_source(tmp_path)
    ps = open_processing_set(store)
    ms_name = next(iter(ps))
    frequencies = ps[ms_name].frequency.values
    selection = {ms_name: {"frequency": slice(0, frequencies.size)}}
    common = dict(frequency_coords=frequencies, processing_function_threads=1)
    chunk = load_data.load_processing_set("chunk", store, selection, "base", **common)
    xradio = load_data.load_processing_set("xradio", store, selection, "base", **common)
    group = ps[ms_name].attrs["data_groups"]["base"]
    for role in ("correlated_data", "weight", "flag", "uvw"):
        ours, reference = chunk[ms_name][group[role]], xradio[ms_name][group[role]]
        assert ours.dtype == reference.dtype, role
        np.testing.assert_array_equal(ours.values, reference.values)
    without = load_data.load_processing_set(
        "xradio", store, selection, "base", load_correlated_data=False, **common
    )
    assert group["correlated_data"] not in without[ms_name]
