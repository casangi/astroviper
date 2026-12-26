"""The names of the effects of measured data."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.visibility_prediction.data_effects import (
    DATA_EFFECTS,
    check_data_for_effects,
    resolve_data_effects,
)


def test_each_name_comes_once_and_in_the_order_of_a_record():
    names = list(DATA_EFFECTS)
    assert resolve_data_effects(None) == resolve_data_effects([]) == []
    assert resolve_data_effects([*names[::-1], names[0]]) == names
    assert resolve_data_effects(tuple(names)) == names


@pytest.mark.parametrize(
    "data_effects, error, message",
    [
        ("aberration", TypeError, "a list of names or None, got 'aberration'"),
        (["aberration", "speed", 3], ValueError, r"\['speed', 3\]; .*'aberration'"),
    ],
)
def test_other_values_are_refused(data_effects, error, message):
    with pytest.raises(error, match=message):
        resolve_data_effects(data_effects)


def test_data_without_what_an_effect_needs_are_refused():
    def measurement_set(**attrs):
        frequency = xr.DataArray(np.array([3e9]), dims="frequency", attrs=attrs)
        return xr.DataTree(xr.Dataset(coords={"frequency": frequency}))

    ps_xdt = {"good": measurement_set(observer="lsrk"), "bad": measurement_set()}
    check_data_for_effects(ps_xdt, [])
    check_data_for_effects({"good": ps_xdt["good"]}, ["aberration"])
    with pytest.raises(ValueError, match="'bad'.*'aberration'.*observer .*got None"):
        check_data_for_effects(ps_xdt, ["aberration"])
