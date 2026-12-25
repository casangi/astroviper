"""Loading a model of an ``.arm.zarr`` store."""

import pytest
import xarray as xr

from astroviper.utils.io.antenna_response_model import (
    load_antenna_response_model,
    load_beam_models,
)


def test_default_and_named_models(tmp_path):
    models = {
        name: xr.Dataset({"X": ("x", [value])}) for name, value in (("a", 1), ("b", 2))
    }
    store = str(tmp_path / "models.arm.zarr")
    root = xr.Dataset(attrs={"default_node": "b"})
    xr.DataTree.from_dict({"/": root, **models}).to_zarr(store)
    xr.testing.assert_identical(load_antenna_response_model(store), models["b"])
    xr.testing.assert_identical(load_antenna_response_model(store + "/a"), models["a"])

    airy_disk = {"func": "airy"}
    loaded = load_beam_models([airy_disk, store, models["a"]])
    assert loaded[0] is airy_disk and loaded[2] is models["a"]
    xr.testing.assert_identical(loaded[1], models["b"])

    without_default = str(tmp_path / "no_default.arm.zarr")
    xr.DataTree.from_dict(models).to_zarr(without_default)
    with pytest.raises(KeyError, match=r"default_node.*\['a', 'b'\]"):
        load_antenna_response_model(without_default)
    for missing in (str(tmp_path / "missing.arm.zarr"), store + "/c"):
        with pytest.raises(FileNotFoundError):
            load_antenna_response_model(missing)
