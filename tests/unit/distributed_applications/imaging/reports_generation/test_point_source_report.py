"""Unit tests for the section on the listed point sources
(astroviper.distributed_applications.imaging.reports_generation.point_source_report)."""

import numpy as np
from astropy.coordinates import SkyCoord

from tests.utils.imaging_runs import (
    NOISE,
    first_number,
    give_list,
    images_of_a_run,
    primary_beam,
    report_of,
    table_with,
)
from tests.utils.reports import RecordedReport


def test_the_listed_point_sources():
    """The brightest ones of the channel with the most flux: their places, their flux with
    its error, and their polarization. One of them was not seen in Q, U and V."""
    flux = np.outer(np.geomspace(2.0, 0.02, 22), [1.0, 0.03, -0.04, -0.01])
    flux[2, 1:] = 0.0
    names = ["03h49m13.7070s +11d27m32.9612s", "03h49m10.9870s +11d28m03.1234s"]
    ra_dec = np.tile([1.0, 0.2], (22, 1))
    for source, name in enumerate(names):
        place = SkyCoord(name)
        ra_dec[source] = place.ra.rad, place.dec.rad
    xds = images_of_a_run(3)
    give_list(xds, [(flux[:3], ra_dec[:3]), (flux, ra_dec), (flux[:0], ra_dec[:0])])
    run = report_of(xds)
    assert run.channel == 1
    document = RecordedReport()
    run.add_images(document)

    assert ("Point sources of the sky model",) in document.arguments("subsection")
    (text,) = next(t for t in document.arguments("text") if "sky model lists" in t[0])
    assert "lists 0 to 22 point sources in a channel (median 3), at most 30" in text
    table = table_with(document, "right ascension, declination")
    assert table.index.name == "listed source" and len(table) == 20
    places = list(table["right ascension, declination"])
    assert places[:2] == [f"{name} (fk5)" for name in names]
    # The direction cosines of the two.
    turn, north = ra_dec[0, 0] - 1.0, ra_dec[1, 1] - 0.2
    east = np.degrees(np.cos(0.2) * np.sin(turn)) * 3600
    np.testing.assert_allclose(first_number(table["east (arcsec)"][1]), east, atol=5e-3)
    north = np.degrees(np.sin(north)) * 3600
    np.testing.assert_allclose(
        first_number(table["north (arcsec)"][2]), north, atol=5e-3
    )
    level = primary_beam(east**2)
    np.testing.assert_allclose(first_number(table["primary beam"][1]), level, atol=5e-3)
    first, second, *_ = (text.split(" ") for text in table["flux I (mJy)"])
    assert float(first[0].replace(",", "")) == 2000.0
    np.testing.assert_allclose(float(first[2]), 1e3 * NOISE / level, atol=0.006)
    np.testing.assert_allclose(
        float(second[0].replace(",", "")), 1e3 * flux[1, 0], 1e-4
    )

    table = table_with(document, "linear polarization")
    assert list(table.loc[3]) == ["0", "0", "0", "", ""]
    np.testing.assert_allclose(first_number(table["flux V (mJy)"][1]), -20.0, atol=0.01)
    assert first_number(table["linear polarization"][1]) == 5.0
    angle = np.degrees(np.arctan2(-0.04, 0.03)) / 2
    np.testing.assert_allclose(first_number(table["angle"][1]), angle, atol=0.1)


def test_a_run_without_a_list():
    """It has no such section, and one with an empty list says that it is empty."""
    xds = images_of_a_run(1)
    for has_list in (False, True):
        if has_list:
            give_list(xds, [])
        document = RecordedReport()
        report_of(xds).add_images(document)
        titles = [title for (title,) in document.arguments("subsection")]
        assert ("Point sources of the sky model" in titles) == has_list
    assert ("The list is empty at 3 GHz.",) in document.arguments("note")
