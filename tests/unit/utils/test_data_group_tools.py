"""Tests of utils.data_group_tools."""

import xarray as xr

from astroviper.utils.data_group_tools import (
    remove_data_group_xds,
    set_data_group_roles_xds,
)


def test_remove_data_group_keeps_the_variables():
    xds = xr.Dataset(
        {"VISIBILITY": ("time", [1.0]), "VISIBILITY_LINE": ("time", [2.0])},
        attrs={
            "data_groups": {
                "base": {"correlated_data": "VISIBILITY"},
                "line": {"correlated_data": "VISIBILITY_LINE"},
            }
        },
    )
    assert remove_data_group_xds(xds, "line") == {"correlated_data": "VISIBILITY_LINE"}
    assert list(xds.attrs["data_groups"]) == ["base"]
    assert "VISIBILITY_LINE" in xds.data_vars
    assert remove_data_group_xds(xds, "line") is None
    assert remove_data_group_xds(xr.Dataset(), "line") is None


def test_set_data_group_roles_leaves_a_dataset_that_shares_the_groups():
    groups = {"residual": {"sky": "SKY_RESIDUAL", "primary_beam_reference": "PB"}}
    xds = xr.Dataset(attrs={"data_groups": groups})
    other = xds.copy(deep=False)
    set_data_group_roles_xds(
        xds,
        "residual",
        {"primary_beam": "PRIMARY_BEAM", "primary_beam_reference": None},
    )
    set_data_group_roles_xds(xds, "model", {"sky": "SKY_MODEL"})
    assert xds.attrs["data_groups"] == {
        "residual": {"sky": "SKY_RESIDUAL", "primary_beam": "PRIMARY_BEAM"},
        "model": {"sky": "SKY_MODEL"},
    }
    assert other.attrs["data_groups"] is groups
    assert groups["residual"]["primary_beam_reference"] == "PB" and len(groups) == 1
