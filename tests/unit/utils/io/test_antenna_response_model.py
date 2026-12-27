"""Loading a model of an ``.arm.zarr`` store."""

import pytest
import xarray as xr

from astroviper.utils.io.antenna_response_model import load_antenna_response_model


def test_default_and_named_models(tmp_path):
    models = {
        name: xr.Dataset({"X": ("x", [value])}) for name, value in (("a", 1), ("b", 2))
    }
    store = str(tmp_path / "models.arm.zarr")
    root = xr.Dataset(attrs={"default_node": "b"})
    xr.DataTree.from_dict({"/": root, **models}).to_zarr(store)
    xr.testing.assert_identical(load_antenna_response_model(store), models["b"])
    xr.testing.assert_identical(load_antenna_response_model(store + "/a"), models["a"])

    without_default = str(tmp_path / "no_default.arm.zarr")
    xr.DataTree.from_dict(models).to_zarr(without_default)
    with pytest.raises(KeyError, match=r"default_node.*\['a', 'b'\]"):
        load_antenna_response_model(without_default)
    for missing in (str(tmp_path / "missing.arm.zarr"), store + "/c"):
        with pytest.raises(FileNotFoundError):
            load_antenna_response_model(missing)
