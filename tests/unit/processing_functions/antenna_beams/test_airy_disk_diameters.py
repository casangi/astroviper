"""The lookup of the Airy disk of the antennas of an array."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.antenna_beams.beam_models import (
    AIRY_DISK_DIAMETERS,
    airy_disk_diameters,
    airy_disk_model,
    telescope_names_of_antennas,
)


def antennas(telescopes, dishes):
    """Antennas with a telescope name and a physical dish diameter each."""
    return xr.Dataset(
        {"ANTENNA_DISH_DIAMETER": ("antenna_name", np.array(dishes, dtype=float))},
        coords={"telescope_name": ("antenna_name", np.array(telescopes, dtype=str))},
    )


@pytest.mark.parametrize(
    ("telescope", "dish", "expected"),
    [
        ("ALMA", 12, (10.7, 0.75)),
        ("ALMA", 7, (6.25, 0.75)),
        ("ACA", 7, (6.25, 0.75)),
        ("ALMASD", 12, (10.7, 0.75)),
        ("VLA", 25, (25.0, 2.36)),
        ("EVLA", 25, (25.0, 2.36)),
        ("NGVLA", 18, (18.0, 0.0)),
        ("ngVLA", 6, (6.0, 0.0)),
    ],
)
def test_diameters_of_a_telescope(telescope, dish, expected):
    source = antennas([telescope] * 3, [dish] * 3)
    original = source.copy(deep=True)
    assert airy_disk_diameters(source) == expected
    xr.testing.assert_identical(source, original)


def test_every_disk_is_physical():
    for disks in AIRY_DISK_DIAMETERS.values():
        for dish, (effective, blockage) in disks.items():
            assert 0 <= blockage < effective <= dish


@pytest.mark.parametrize(
    ("name", "telescope", "dish"),
    [("alma", "ALMA", 12), ("aca", "ACA", 7), ("ngvla", "NGVLA", 18)],
)
def test_the_named_models_have_the_diameters_of_the_table(name, telescope, dish):
    model = airy_disk_model(name)
    diameters = airy_disk_diameters(antennas([telescope], [dish]))
    assert (model["dish_diameter"], model["blockage_diameter"]) == diameters


def test_the_observation_names_the_telescope_if_the_antennas_do_not():
    source = antennas(["", ""], [7, 7]).drop_vars("telescope_name")
    source.attrs["overall_telescope_name"] = " Alma"
    np.testing.assert_array_equal(telescope_names_of_antennas(source), ["ALMA"] * 2)
    assert airy_disk_diameters(source) == (6.25, 0.75)


def test_antennas_with_one_airy_disk_may_have_two_telescope_names():
    assert airy_disk_diameters(antennas(["ALMA", "ACA"], [7, 7])) == (6.25, 0.75)


@pytest.mark.parametrize(
    ("source", "error", "message"),
    [
        (xr.Dataset(), KeyError, "ANTENNA_DISH_DIAMETER"),
        (antennas([], []), ValueError, "one kind of antenna"),
        (antennas(["ALMA"], [10]), ValueError, "10.0 m antennas of telescope 'ALMA'"),
        (antennas(["ALMA"], [np.nan]), ValueError, "nan m antennas"),
        (antennas(["SKA"], [15]), ValueError, "15.0 m antennas of telescope 'SKA'"),
        (
            antennas(["ALMA", "ALMA"], [12, 7]),
            ValueError,
            r"\('ALMA', 7.0\), \('ALMA', 12.0\)",
        ),
        (antennas(["VLA", "ALMA"], [25, 12]), ValueError, "one kind of antenna"),
    ],
)
def test_antennas_without_one_airy_disk_are_refused(source, error, message):
    with pytest.raises(error, match=message):
        airy_disk_diameters(source)
