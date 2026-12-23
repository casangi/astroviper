"""Directions between ICRS and the horizontal frame, and pointing directions at
the times of the spectral data."""

import astropy.units as u
import numpy as np
import pytest
import xarray as xr
from astropy.coordinates import EarthLocation
from astropy.time import Time

from astroviper.processing_functions.coordinates.direction_frame_conversion import (
    convert_direction_frame,
    interpolate_pointing_to_spectral_times,
)

LOCATION = EarthLocation.from_geodetic(
    lon=-67.755 * u.deg, lat=-23.029 * u.deg, height=5000 * u.m
)
TIMES = Time(57000.0 + np.linspace(0.0, 0.1, 5), format="mjd", scale="utc")
RA = np.deg2rad([10.0, 80.0, 150.0, 220.0, 359.9])
DEC = np.deg2rad([-60.0, -23.0, 0.0, 15.0, 40.0])


@pytest.mark.parametrize("interpolate", [False, True])
def test_the_two_conversions_are_inverses(interpolate):
    az, el, frame = convert_direction_frame(
        RA, DEC, "icrs", "altaz", TIMES, LOCATION, interpolate=interpolate
    )
    assert frame == "ALTAZ"
    assert np.all((az >= -np.pi) & (az < np.pi)) and np.all(np.abs(el) <= np.pi / 2)
    ra, dec, frame = convert_direction_frame(
        az, el, "ALTAZ", "ICRS", TIMES, LOCATION, interpolate=interpolate
    )
    assert frame == "ICRS"
    np.testing.assert_allclose(ra, RA, rtol=0, atol=1e-10)
    np.testing.assert_allclose(dec, DEC, rtol=0, atol=1e-10)


def test_the_elevation_is_that_of_the_hour_angle():
    """sin(el) = sin(dec) sin(lat) + cos(dec) cos(lat) cos(H), to the 7 mrad
    that precession, nutation and aberration add between J2000 and 2014."""
    _, el, _ = convert_direction_frame(RA, DEC, "ICRS", "ALTAZ", TIMES, LOCATION)
    lst = TIMES.sidereal_time("apparent", longitude=LOCATION.lon).rad
    lat = LOCATION.lat.rad
    sin_el = np.sin(DEC) * np.sin(lat) + np.cos(DEC) * np.cos(lat) * np.cos(lst - RA)
    np.testing.assert_allclose(el, np.arcsin(sin_el), rtol=0, atol=7e-3)


@pytest.mark.parametrize(
    "in_frame, out_frame, message",
    [("ICRS", "FK5", "supported"), ("ICRS", "icrs", "must differ")],
)
def test_a_frame_pair_without_a_conversion_is_refused(in_frame, out_frame, message):
    with pytest.raises(ValueError, match=message):
        convert_direction_frame(RA, DEC, in_frame, out_frame, TIMES, LOCATION)


def test_pointing_is_interpolated_across_the_wrap_of_the_right_ascension():
    start = 1.4e9
    pointing = np.arange(0.0, 11.0)
    spectral = np.array([0.5, 4.25, 9.75])
    ms = xr.DataTree(
        dataset=xr.Dataset(
            coords={
                "time": (
                    "time",
                    start + spectral,
                    {"units": "s", "format": "unix", "scale": "utc"},
                )
            }
        )
    )
    ra, dec, times = interpolate_pointing_to_spectral_times(
        (6.275 + 0.002 * pointing) % (2 * np.pi),
        -0.5 + 0.003 * pointing,
        Time(start + pointing, format="unix", scale="utc"),
        ms,
    )
    np.testing.assert_allclose(ra, (6.275 + 0.002 * spectral) % (2 * np.pi), atol=1e-7)
    np.testing.assert_allclose(dec, -0.5 + 0.003 * spectral, atol=1e-7)
    np.testing.assert_allclose(times.unix, start + spectral, rtol=0, atol=1e-6)
