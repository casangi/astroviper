"""Unit tests for the sections of the reports of mosaics
(astroviper.distributed_applications.imaging.reports_generation.mosaic_report).

The mosaic is made here: phase centres, times, beams, sources and noise are known, and the
numbers of the report are compared with these."""

import html
import os
import types

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from astropy.coordinates import SkyCoord
from matplotlib.contour import ContourSet

from astroviper.distributed_applications.imaging.reports_generation import (
    method_report,
    mosaic_report,
)
from astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report import (
    image_cube_single_field_report,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    RunImages,
)
from astroviper.distributed_applications.imaging.reports_generation.run_report import (
    RunReport,
)
from tests.utils.figures import figure_texts
from tests.utils.reports import RecordedReport, html_tables

ARCSEC = np.pi / 180.0 / 3600.0
ARCMIN = 60.0 * ARCSEC
DAY = 86400.0
DIMS = ("time", "frequency", "polarization", "l", "m")
CENTRE = np.array([1.0, 0.5])  # rad, ICRS
SIZE = (120, 100)  # pixels along l and m
CELL = 6.0 * ARCSEC
WIDTH = 4.0  # of the restoring beam in pixels
NOISE = 2e-4  # Jy/beam in the residual, in each Stokes plane
LIMIT = 0.1
FREQUENCY = np.array([2.9e9, 3.1e9])
BEAM = 4.0 * ARCMIN  # full width of the beam of an antenna at half power
# The phase centres in arcmin to the east and to the north: two rows of three.
PLACES = ARCMIN * np.array([(x, y) for y in (-1.5, 1.5) for x in (-3.0, 0.0, 3.0)])
START = 1.5e9  # seconds from 1970 on
# Pixels to the east and north of the centre, and the flux on the sky in Jy.
SOURCES = (((0, 5), 0.8), ((-38, 20), 0.3))


def _directions(places):
    """Right ascension and declination (rad) of ``(l, m)``, from the definition of the
    orthographic projection."""
    l, m = np.asarray(places).T  # noqa: E741
    n = np.sqrt(1.0 - l**2 - m**2)
    ra, dec = CENTRE
    return np.stack(
        [
            ra + np.arctan2(l, n * np.cos(dec) - m * np.sin(dec)),
            np.arcsin(m * np.cos(dec) + n * np.sin(dec)),
        ],
        axis=-1,
    )


def _phase_centers(rows, frequency=FREQUENCY, pointing_error=5.0 * ARCSEC):
    """The record of a run. ``rows`` holds for each phase centre of each Measurement Set
    its name, place ``(l, m)``, first and last time in days after START, the number of
    integrations of each channel, and that of those that do not reach the image. The record
    has those that the image uses, and the number of the others."""
    n_time_outside = sum(row[5] for row in rows)
    n_center = len(rows)
    rows = [row for row in rows if any(row[4])]
    names, places, first, last, used, outside = zip(*rows, strict=True)
    ra_dec = ("phase_center", "sky_dir_label")
    attrs = {"type": "sky_coord", "units": "rad", "frame": "icrs"}
    places = np.array(places, dtype=float)
    return xr.Dataset(
        {
            "PHASE_CENTER_RA_DEC": (ra_dec, _directions(places), attrs),
            "POINTING_RA_DEC": (
                ra_dec,
                _directions(places + [0.0, pointing_error]),
                attrs,
            ),
            "FIRST_TIME": ("phase_center", START + DAY * np.array(first)),
            "LAST_TIME": ("phase_center", START + DAY * np.array(last)),
            "N_TIME_USED": (("phase_center", "frequency"), np.array(used)),
            "N_TIME_OUTSIDE_IMAGE": ("phase_center", np.array(outside)),
        },
        coords={
            "measurement_set": ("phase_center", np.array(names)),
            "frequency": frequency,
            "sky_dir_label": ["ra", "dec"],
        },
        attrs={
            "n_phase_center_outside_image": n_center - len(rows),
            "n_time_outside_image": n_time_outside,
        },
    )


def _two_epochs():
    """The first epoch has all six places in two Measurement Sets, the second one, 100 days
    later, the first three, half an arcsecond away, and one place 9 arcmin to the east,
    whose integrations do not reach the image."""
    rows = [
        (f"row{i // 3}", place, 0.01 * i, 0.01 * i + 0.002, (4, 3), 0)
        for i, place in enumerate(PLACES)
    ]
    rows += [
        ("again", place + 0.5 * ARCSEC, 100 + 0.01 * i, 100.002 + 0.01 * i, (2, 0), 1)
        for i, place in enumerate(PLACES[:3])
    ]
    rows.append(("again", (9.0 * ARCMIN, 0.0), 100.05, 100.06, (0, 0), 5))
    return rows


def _primary_beam(places, weights):
    """The smallest noise of a mosaic of equal antennas divided by the noise at each pixel:
    the noise falls with the root of the sum of weight * beam^2."""
    offset = [CELL * (np.arange(n) - n // 2) for n in SIZE]
    distance = (-offset[0][:, None, None] - places[:, 0]) ** 2
    distance = distance + (offset[1][:, None] - places[:, 1]) ** 2
    beam = 0.5 ** (distance / (0.5 * BEAM) ** 2)
    level = np.sqrt(np.sum(weights * beam**2, axis=-1))
    return level / level.max()


def _images(stokes="IQUV", places=PLACES, weights=1.0, seed=3):
    """The images of a run that recovered all sources, with noise in its residual."""
    from xradio.image import make_empty_sky_image

    xds = make_empty_sky_image(
        phase_center=CENTRE,
        image_size=list(SIZE),
        cell_size=np.array([-CELL, CELL]),
        frequency_coords=FREQUENCY,
        pol_coords=list(stokes),
        time_coords=[0],
        direction_reference="icrs",
        do_sky_coords=False,
    )
    shape = (1, len(FREQUENCY), len(stokes), *SIZE)
    level = np.broadcast_to(_primary_beam(places, weights), shape).copy()
    x, y = (np.arange(n) - n // 2 for n in SIZE)
    sky, model = np.zeros(shape), np.zeros(shape)
    for (east, north), flux in SOURCES:
        pixel = (..., SIZE[0] // 2 - east, SIZE[1] // 2 + north)
        apparent = flux * level[pixel][:, :, 0]
        of_source = (x[:, None] + east) ** 2 + (y - north) ** 2
        sky[:, :, 0] += apparent[..., None, None] * 0.5 ** (
            of_source / (0.5 * WIDTH) ** 2
        )
        model[pixel][:, :, 0] = apparent
    residual = NOISE * np.random.default_rng(seed).normal(size=shape)
    psf = 0.5 ** ((x[:, None] ** 2 + y**2) / (0.5 * WIDTH) ** 2)
    beams = np.broadcast_to([WIDTH * CELL, WIDTH * CELL, 0.0], (*shape[:3], 3))
    return xds.assign(
        SKY_RESTORED=(DIMS, sky + residual),
        SKY_RESTORED_PRIMARY_BEAM_CORRECTED=(
            DIMS,
            np.where(level >= LIMIT, (sky + residual) / level, np.nan),
        ),
        SKY_RESIDUAL=(DIMS, residual),
        SKY_MODEL=(DIMS, model),
        PRIMARY_BEAM=(DIMS, level),
        POINT_SPREAD_FUNCTION=(DIMS, np.broadcast_to(psf, shape).copy()),
        BEAM_FIT_PARAMS_SKY_RESTORED=((*DIMS[:3], "beam_params_label"), beams.copy()),
        BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION=(
            (*DIMS[:3], "beam_params_label"),
            beams.copy(),
        ),
    )


def _statistics(xds, sensitivity=(1.0, 0.8, 0.8, 0.9)):
    """What the run records of its residual: the noise of the image, and that which the
    weights give for each Stokes plane as a multiple of NOISE."""
    planes = xds["SKY_RESIDUAL"].isel(l=0, m=0, drop=True)
    noise = xr.full_like(planes, NOISE)
    calculated = noise * xr.DataArray(
        list(sensitivity)[: planes.sizes["polarization"]], dims="polarization"
    )
    return {"sky_residual": xr.Dataset({"mad_sigma": noise, "sensitivity": calculated})}


def _run(phase_centers, xds=None, statistics=None, parameters=None, **return_dict):
    xds = _images() if xds is None else xds
    statistics = _statistics(xds) if statistics is None else statistics
    images = RunImages(
        xds,
        primary_beam_limit=LIMIT,
        noise=statistics["sky_residual"]["mad_sigma"],
    )
    return RunReport(
        {
            "image_statistics": statistics,
            "phase_centers": phase_centers,
            **return_dict,
        },
        parameters,
        images,
    )


def _sections(run, channel=0):
    """The two sections of a mosaic for a channel: the figures, the tables and the texts."""
    document = RecordedReport()
    if run.images.phase_centers is not None:
        mosaic_report.add_phase_centers(document, run.images, channel)
        mosaic_report.add_noise_map(document, run.images, channel, run.statistics)
    assert not [note for (note,) in document.arguments("note") if "could not" in note]
    return (
        {name: figure for figure, name, _ in document.arguments("figure")},
        [table for (table,) in document.arguments("table")],
        [text for (text,) in document.arguments("text")],
    )


def _marks(figure, title="Primary beam"):
    """The places (arcmin) of the phase centres that an image shows, for each mark."""
    ax = [ax for ax in figure.axes if ax.get_title().startswith(title)][0]
    lines = [line for line in ax.lines if line.get_linestyle() == "None"]
    return {
        line.get_marker(): np.stack([line.get_xdata(), line.get_ydata()], axis=-1)
        for line in lines
    }


def test_places_epochs_and_integrations():
    """Another epoch of a place and another Measurement Set of it are the same place."""
    run = _run(_phase_centers(_two_epochs()))
    centers = run.images.phase_centers
    np.testing.assert_allclose(centers.places, PLACES, atol=1e-12)
    entries = centers.entries
    assert entries["place"].tolist() == [0, 1, 2, 3, 4, 5, 0, 1, 2]
    assert entries["epoch"].tolist() == [1] * 6 + [2] * 3
    assert centers.n_epochs == 2
    assert centers.n_outside_image == 1 and centers.n_time_outside_image == 8
    # A tenth of the time of the observation starts a new epoch.
    assert centers.epoch_gap == pytest.approx(0.1 * 100.022 * DAY)
    np.testing.assert_allclose(entries["distance"], 5.0 * ARCSEC, rtol=1e-3)
    assert centers.used(0).tolist() == [4] * 6 + [2] * 3
    epochs_of_places = mosaic_report._epochs_of_places
    assert epochs_of_places(centers, 0) == {(1, 2): [0, 1, 2], (1,): [3, 4, 5]}
    assert epochs_of_places(centers, 1) == {(1,): [0, 1, 2, 3, 4, 5]}


def test_phase_centres_in_another_order_and_frame():
    """Neither the order of the record nor its frame changes the places."""
    record = _phase_centers(_two_epochs())
    in_fk5 = SkyCoord(*record["PHASE_CENTER_RA_DEC"].values.T, unit="rad").fk5
    record["PHASE_CENTER_RA_DEC"] = record["PHASE_CENTER_RA_DEC"].copy(
        data=np.stack([in_fk5.ra.rad, in_fk5.dec.rad], axis=-1)
    )
    record["PHASE_CENTER_RA_DEC"].attrs["frame"] = "fk5"
    centers = _run(record.isel(phase_center=slice(None, None, -1))).images.phase_centers
    np.testing.assert_allclose(centers.places, PLACES, atol=1e-10)
    assert centers.entries["epoch"].tolist() == [2] * 3 + [1] * 6
    assert centers.entries["place"].tolist() == [2, 1, 0, 5, 4, 3, 2, 1, 0]


def test_map_and_table_of_the_phase_centres():
    figures, tables, texts = _sections(_run(_phase_centers(_two_epochs())))
    figure = figures["phase_centres"]
    marks = _marks(figure)
    # The mark with the most epochs first.
    np.testing.assert_allclose(marks["o"], PLACES[:3] / ARCMIN, atol=1e-6)
    np.testing.assert_allclose(marks["s"], PLACES[3:] / ARCMIN, atol=1e-6)
    # The image ends at the limit of the primary beam, 0.1, and with it its contours.
    n_contours = [
        sum(isinstance(line, ContourSet) for line in ax.collections)
        for ax in figure.axes
        if ax.get_title()
    ]
    assert n_contours == [3, 4]
    title, _, explanation, *legend = figure_texts(figure)
    assert title == "The phase centres of the mosaic"
    assert legend == [
        "Both epochs: 3 phase centres",
        "Epoch 1: 3 phase centres",
    ]
    assert (
        "0.8 (solid), 0.5 (dashed), 0.2 (dash-dotted) and 0.1 (dotted)." in explanation
    )
    assert "The run images the sky down to 0.1." in explanation
    assert "First day of epoch 1: 2017-07-14 and 2: 2017-10-22." in explanation
    outside = "1 phase centre whose beams do not reach the image is not drawn."
    assert outside in explanation and "only other channels" not in explanation
    epochs, places = tables
    assert epochs["Measurement Sets"].tolist() == [2, 1]
    assert epochs["phase centres"].tolist() == [6, 3]
    assert epochs["integrations used"].tolist() == [24, 6]
    assert epochs["of each phase centre"].tolist() == ["4", "2"]
    assert epochs["integrations left out"].tolist() == [0, 3]
    assert epochs["observed"].iloc[0] == ("2017-07-14 02:40 to 03:54 UTC, 1.25 hours")
    assert places["epochs"].tolist() == ["1, 2"] * 3 + ["1"] * 3
    assert places["integrations used"].tolist() == [6] * 3 + [4] * 3
    level = _primary_beam(PLACES, 1.0)
    pixel = SIZE[0] // 2 + 30, SIZE[1] // 2 - 15  # the first place
    assert float(places["primary beam"].iloc[0]) == pytest.approx(
        level[pixel], abs=5e-4
    )
    direction = SkyCoord(places.iloc[1, 0].split(" (")[0], unit=("hourangle", "deg"))
    np.testing.assert_allclose(
        [direction.ra.rad, direction.dec.rad],
        _directions(PLACES[1:2])[0],
        atol=0.2 * ARCSEC,
    )
    assert texts[0] == (
        "The mean direction of the antennas in the integrations of a phase centre is at "
        "most 5 arcsec from it."
    )
    # Data of the first channel only.
    rows = [*_two_epochs()[:5], ("row1", PLACES[5], 0.05, 0.06, (4, 0), 0)]
    figures, _, _ = _sections(_run(_phase_centers(rows)), channel=1)
    explanation = figure_texts(figures["phase_centres"])[2]
    assert "1 phase centre that only other channels use is not drawn." in explanation


def test_noise_and_area_of_the_mosaic():
    """The noise of the corrected image is that of the residual over the primary beam."""
    run = _run(_phase_centers(_two_epochs()))
    figures, _, texts = _sections(run)
    ax_image, ax_area = (ax for ax in figures["noise_map"].axes if ax.get_title())
    level = _primary_beam(PLACES, 1.0)
    expected = np.where(level >= LIMIT, NOISE / level, np.nan)
    # In the unit of the figure, with l growing to the left.
    drawn = np.asarray(ax_image.images[0].get_array().filled(np.nan)).T
    np.testing.assert_allclose(drawn, expected * 1e3, rtol=1e-5)
    curve = ax_area.lines[0]
    noise, area = (np.asarray(values) for values in curve.get_data())
    assert "mJy per beam" in ax_area.get_xlabel()
    assert ax_area.get_ylabel() == "Area (square arcmin)"
    for largest in (1.2, 2.0, 5.0):
        pixels = np.count_nonzero(expected <= largest * NOISE)
        assert np.interp(largest * NOISE * 1e3, noise, area) == pytest.approx(
            pixels * (CELL / ARCMIN) ** 2, rel=0.01
        )
    # The lines are where the contours are; the image ends at the limit, 0.1.
    lines = [line.get_xdata()[0] for line in ax_area.lines[1:]]
    np.testing.assert_allclose(lines, NOISE * 1e3 / np.array([0.8, 0.5, 0.2]))
    assert (
        "Contours and vertical lines: 1.25 (solid), 2 (dashed) and 5 (dash-dotted) "
        "times the smallest noise." in figure_texts(figures["noise_map"])[2]
    )
    assert texts[-1] == (
        "The noise of the other planes as a multiple of this one: 0.8 in Stokes Q, 0.8 "
        "in Stokes U and 0.9 in Stokes V."
    )
    half = np.count_nonzero(level >= 0.5) * (CELL / ARCMIN) ** 2
    ((quantity, text),) = mosaic_report.area_rows(run.images, 0)
    assert quantity == "Area" and "square arcmin of the image have at most" in text
    assert float(text.split()[0]) == pytest.approx(half, rel=0.01)


@pytest.mark.parametrize("change", [0.0, 1e-5])
def test_a_piece_of_a_mosaic_with_the_same_noise_everywhere(change):
    """The summary has the area of the whole image, and the images do not show the last
    digits of the primary beam."""
    xds = _images("I")
    level = np.ones(xds["PRIMARY_BEAM"].shape, np.float32)
    level[..., : SIZE[0] // 2, :] -= np.float32(change)
    run = _run(_phase_centers(_two_epochs()), xds.assign(PRIMARY_BEAM=(DIMS, level)))
    area = SIZE[0] * SIZE[1] * (CELL / ARCMIN) ** 2
    assert dict(mosaic_report.area_rows(run.images, 0))["Area"] == (
        f"{area:.0f} square arcmin of the image have at most twice the smallest noise"
    )
    figures, _, _ = _sections(run)
    for name, i, value in (("phase_centres", 1, 1.0), ("noise_map", 0, NOISE * 1e6)):
        (image,) = [ax for ax in figures[name].axes if ax.get_title()][i].images
        np.testing.assert_allclose(image.get_array().compressed(), value, rtol=2e-5)
        assert image.norm.vmin <= 0.991 * image.norm.vmax, name


@pytest.mark.parametrize("is_kept", [True, False])
def test_noise_map_of_a_run_with_a_restoring_beam(is_kept):
    """The change to the restoring beam multiplies the noise of Stokes I by 1.5 and that
    of the others by 3; without the residual the map keeps the noise and tells it."""
    run = _run(_phase_centers(_two_epochs()))
    run.images.restored_noise = types.SimpleNamespace(
        beam_of_residual=lambda channel: np.ones(3),
        why_unknown=lambda channel: "" if is_kept else "the residual (sky_residual)",
        level=lambda channel, label: (1.5 if label == "I" else 3.0) * NOISE,
    )
    figures, _, texts = _sections(run)
    level = _primary_beam(PLACES, 1.0)
    drawn = np.asarray(
        figures["noise_map"].axes[0].images[0].get_array().filled(np.nan)
    ).T
    factor = 1.5 if is_kept else 1.0
    np.testing.assert_allclose(
        drawn, np.where(level >= LIMIT, 1e3 * factor * NOISE / level, np.nan), rtol=1e-5
    )
    explanation = figure_texts(figures["noise_map"])[2]
    assert ("times 1.5 for the change of the residual" in explanation) == is_kept
    assert ("not at the restoring beam that the run got" in explanation) != is_kept
    assert ("1.6 in Stokes Q" if is_kept else "0.8 in Stokes Q") in texts[-1]


def test_rows_of_the_summary():
    run = _run(_phase_centers(_two_epochs()))
    assert mosaic_report.phase_center_rows(run.images) == [
        (
            "Phase centres",
            "6, observed in 2 epochs; the beams of 1 more do not reach the image",
        ),
        (
            "Integrations",
            "18 to 30 used in a channel, of 3 Measurement Sets; 8 left out, whose beams "
            "do not reach the image",
        ),
    ]
    rows = [("one", place, 0.0, 0.1, (1, 1), 0) for place in PLACES]
    run = _run(_phase_centers(rows))
    assert mosaic_report.phase_center_rows(run.images) == [
        ("Phase centres", "6"),
        ("Integrations", "6 used, of 1 Measurement Set"),
    ]


def test_effects_that_only_a_mosaic_has():
    images = types.SimpleNamespace(
        corrected=True,
        stokes=list("IQUV"),
        axis="frequency",
        frequency=np.array([3e9]),
        data_frequency=None,
        phase_centers=object(),
    )
    record = {"beam_models": [{"name": "a", "effects": []}]}
    regions = {"psf_region_size": 6.0 * ARCMIN, "n_psf_region": 48}
    for more, words in (
        ({}, "not corrected in the model updates: one for the whole image"),
        ({**regions, "n_psf_region": 1}, "not corrected in the model updates"),
        (
            regions,
            "corrected in the model updates, with one for each of 48 regions of 6 "
            "\N{MULTIPLICATION SIGN} 6 arcmin",
        ),
    ):
        rows = method_report.correction_rows(
            images, {}, method_report.grid_of_run({}), {**record, **more}
        )
        assert [name for name, _ in rows[7:9]] == [
            "Tangent planes of the pointings",
            "Point spread function of each place",
        ]
        assert rows[7][1].startswith("corrected: u, v, w turned")
        assert rows[8][1].startswith(words)


def test_gridder_with_the_beams_of_the_antennas():
    """Its uv grid is that of the point spread function alone, and so are the samples that
    lie beyond it."""
    parameters = {
        "gridder": "aw_projection",
        "image_params": {"image_size": SIZE, "cell_size": [-CELL, CELL]},
    }
    grid = method_report.grid_of_run(parameters)
    derived = method_report.derived_parameters(parameters, grid)
    assert "uv grid" not in derived
    assert derived["uv grid of the point spread function"].startswith("144 x 120 cells")
    frame = pd.DataFrame(
        {
            "uv_grid_samples": [1000],
            "uv_grid_samples_outside": [10],
            "uv_grid_weight": [500.0],
            "uv_grid_weight_outside": [1.0],
        }
    )
    for of_psf, left_out in (
        (True, "were left out of the point spread function: the beam"),
        (False, "were left out of the image and the point spread function: the beam"),
    ):
        document = RecordedReport()
        method_report.add_uv_grid_coverage(
            document, {"timing_node_tasks": frame}, {**grid, "is_of_psf": of_psf}
        )
        ((text,),) = document.arguments("note")
        text = text.replace("\N{NO-BREAK SPACE}", " ")
        assert "10 of 1,000 samples (1.0 %), 0.20 % of the imaging weight" in text
        assert left_out in text


def _many_places():
    """An on the fly mosaic of 432 places and three epochs with other places."""
    grid = np.stack(np.meshgrid(np.arange(18), np.arange(8)), axis=-1).reshape(-1, 2)
    places = (grid - [8.5, 3.5]) * [40.0, 80.0] * ARCSEC
    return [
        (f"epoch{i}", place + 7.0 * i * ARCSEC, 300 * i + j / 1e4, 300 * i + j / 1e4, 1)
        for i in range(3)
        for j, place in enumerate(places)
    ]


@pytest.mark.parametrize("case", ["one", "outside", "many", "no noise", "few planes"])
def test_other_mosaics(case):
    """One phase centre, phase centres beside the image, hundreds of them, a run without the
    calculated noise and unknown pointings, and one without its images."""
    if case == "many":
        rows = [(*row[:4], (row[4],) * 2, 0) for row in _many_places()]
    elif case == "one":
        rows = [("one", (0.0, 0.0), 0.0, 0.0, (9, 9), 0)]
    else:
        spread = 2.5 if case == "outside" else 1.0
        rows = [("one", spread * place, 0.0, 0.2, (3, 3), 0) for place in PLACES]
    record = _phase_centers(rows)
    xds, statistics = _images("I"), None
    if case == "no noise":
        record["POINTING_RA_DEC"][1:] = np.nan
        statistics = _statistics(xds)
        del statistics["sky_residual"]["sensitivity"]
    if case == "few planes":
        record["POINTING_RA_DEC"][:] = np.nan
        xds = xds.drop_vars(["SKY_RESTORED", "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"])
    figures, tables, texts = _sections(_run(record, xds, statistics))
    legend = figure_texts(figures["phase_centres"])[3:]
    explanation = figure_texts(figures["noise_map"])[2]
    assert ("residual (the calculated one" in explanation) == (case == "no noise")
    if case == "many":
        # The marks of the epochs fall on each other: each epoch has an image.
        for epoch in (1, 2, 3):
            name = f"Epoch {epoch}: 144 phase centres"
            (places,) = _marks(figures["phase_centres"], name).values()
            assert len(places) == 144
        assert legend == []
        (epochs,) = tables
        assert epochs["phase centres"].tolist() == [144] * 3
        return
    (places,) = _marks(figures["phase_centres"]).values()
    assert len(places) == len(rows)
    assert legend == ["1 phase centre" if case == "one" else "6 phase centres"]
    (table,) = tables
    assert "epochs" not in table and "integrations left out" not in table
    if case == "outside":
        assert table["primary beam"].tolist().count("outside of the image") == 4
        assert "Grey: outside of the image" in figure_texts(figures["phase_centres"])[2]
    if case == "no noise":
        assert texts[0].endswith(" It is not known for 5 of the phase centres.")
    if case == "few planes":
        assert texts == ["The directions in which the antennas point are not known."]
        titles = [ax.get_title() for ax in figures["phase_centres"].axes]
        assert [title for title in titles if title] == ["Primary beam of the mosaic"]


def test_what_is_not_there():
    """Without the primary beam or the noise there is a note, and a record that cannot be
    read does not stop the report."""
    record = _phase_centers(_two_epochs())
    xds = _images("I")
    empty = xds.assign(PRIMARY_BEAM=0.0 * xds["PRIMARY_BEAM"])
    for without, note in (
        (
            xds.drop_vars("PRIMARY_BEAM"),
            "The primary beam was not kept (primary_beam).",
        ),
        (empty, "There is no primary beam in channel 0 (of 0 to 1), 2.9 GHz."),
    ):
        document = RecordedReport()
        run = _run(record, without)
        mosaic_report.add_phase_centers(document, run.images, 0)
        mosaic_report.add_noise_map(document, run.images, 0, run.statistics)
        assert document.arguments("note") == [(note,)]
        assert document.arguments("figure") == []
        assert len(document.arguments("table")) == 2
        assert mosaic_report.area_rows(run.images, 0) == []

    xds = xds.drop_vars("SKY_RESIDUAL")
    images = RunImages(xds, primary_beam_limit=LIMIT)
    images.phase_centers = mosaic_report.phase_centers_in_image(record, images)
    document = RecordedReport()
    mosaic_report.add_noise_map(document, images, 0, {})
    assert document.arguments("note") == [("The noise of the mosaic is not known.",)]

    document = RecordedReport()
    run = _run(record.drop_vars("FIRST_TIME"))
    assert run.images.phase_centers is None
    run.add_images(document)
    (note,) = (n for (n,) in document.arguments("note") if n.startswith("The phase "))
    assert "could not be found in the image" in note and "FIRST_TIME" in note


@pytest.fixture(scope="module")
def mosaic_data(tmp_path_factory):
    """Visibilities of the mosaic of :func:`_whole_run`: two Measurement Sets of six phase
    centres each, 200 days apart."""
    from astroviper.distributed_applications.simulation import simulate_processing_set
    from astroviper.processing_functions.antenna_beams.beam_models import (
        airy_disk_model,
    )
    from astroviper.processing_functions.simulation.telescope_layout import (
        read_telescope_layout,
    )

    store = str(tmp_path_factory.mktemp("mosaic") / "mosaic.ps.zarr")
    for name, start in (
        ("first", "2019-10-03T19:00:00"),
        ("second", "2020-04-20T07:00:00"),
    ):
        simulate_processing_set(
            ps_store=store,
            ms_name=name,
            antenna_xds=read_telescope_layout(
                "vla.d", antenna_selection=[0, 9, 18, 26]
            ),
            time_params={"time_start": start, "time_delta": 60.0, "n_samples": 6},
            frequency_params={
                "freq_start": 2.9e9,
                "freq_delta": 2e8,
                "n_channels": 2,
                "channel_width": 1e6,
            },
            polarization=["RR", "RL", "LR", "LL"],
            phase_center_ra_dec=_directions(PLACES),
            beam_models=[airy_disk_model("vla_nvss")],
            beam_model_map=np.zeros(4, int),
            point_source_flux=np.array([1.0, 0, 0, 1.0])[None, None, None, :],
            point_source_ra_dec=_directions([(0.0, 0.0)])[None],
            n_time_chunks=1,
            n_frequency_chunks=1,
        )
    return store


def _whole_run(store):
    """The arguments and the return dict of a run on ``mosaic_data``, as an application that
    makes mosaics records them."""
    from xradio.measurement_set import open_processing_set

    from astroviper.processing_functions.imaging.utils import IMAGING_TIMING_PHASES

    rows = []
    for name, ms_xdt in open_processing_set(store).items():
        for place, time in zip(PLACES, ms_xdt["time"].values, strict=True):
            rows.append((name, place, *2 * [(time - START) / DAY], (1, 1), 0))
    rows.sort(key=lambda row: row[2])
    parameters = {
        "ps_store": store,
        "processing_set_data_group_name": "base",
        "image_params": {
            "image_size": list(SIZE),
            "cell_size": [-CELL, CELL],
            "phase_direction": CENTRE,
            "frequency_coords": FREQUENCY,
            "polarization_coords": list("IQUV"),
        },
        "beam_models": ["evla_s"],
        "beam_model_map": np.zeros(4, int),
        "gridder": "w_projection",
        "cycle_control_params": {"primary_beam_limit": LIMIT},
    }
    beam_model = {
        "number": 0,
        "name": "evla_s",
        "n_antenna": 4,
        "effects": ["squint", "leakage", "rotation"],
        "max_rad_1GHz": 0.03,
        "largest_used_rad_1GHz": 0.02,
        "extrapolated": False,
    }
    record = {
        "prediction": "direct sum over the 900 brightest pixels of the sky model, "
        "degridder with a tolerance of 0.01 for the others",
        "gridder": "aw_projection",
        "beam_models": [beam_model, {**beam_model, "number": 1, "max_rad_1GHz": None}],
        "beam_params": {"mueller_selection": [0, 5, 10, 15]},
        "pointing": "pointing_table",
        "parallactic_angle_site": "array",
        "pointing_offset": 10.0 * ARCSEC,
        "polarization_frame": "north at the pixel",
        "parallactic_angle_correction": "assumed: each antenna at its phase centre",
        "primary_beam": "smallest noise of Stokes I over its noise at the pixel",
        "primary_beam_limit": LIMIT,
        "polarization_threshold_fraction": 0.5,
        "largest_w_phase": 0.0123456,
        "sky_components": [
            {
                "kind": "point",
                "name": "bright",
                "ra_dec": CENTRE.tolist(),
                "largest_flux": 1.25,
            }
        ],
        "tangent_point_ra_dec": CENTRE.tolist(),
        "tangent_point_frame": "icrs",
        "n_phase_center": 6,
        "n_time_outside_image": 0,
        "psf_region_size": 4.0 * ARCMIN,
        "n_psf_region": 9,
        "a_new_entry": [1, 2],
    }
    steps = {
        name: [0.01, 0.02]
        for _, total, of_phase in IMAGING_TIMING_PHASES
        for name in (total, *(step for _, step in of_phase))
        if name is not None
    }
    return_dict = {
        "phase_centers": _phase_centers(rows),
        "measurement_equation": record,
        "timing_node_tasks": pd.DataFrame(
            {
                **steps,
                "task_id": [0, 1],
                "T_image_cube_task": [2.0, 3.0],
                "start_unixtime": [10.0, 11.0],
                "hostname": "node",
                "process_pid": [1, 2],
                "thread_native_id": 1,
            }
        ),
        "timing_distributed_application": {
            "T_compute_dask_graph": 5.0,
            "T_total": 6.0,
            "compute_start_unixtime": 9.5,
            "compute_end_unixtime": 14.5,
        },
    }
    return parameters, return_dict


def test_report_of_a_mosaic(mosaic_data, tmp_path, report_figures):
    """The whole report of an image store that the test writes, with the record of a mosaic
    and with all entries of the measurement equation that a run can have."""
    parameters, return_dict = _whole_run(mosaic_data)
    xds = _images()
    store = str(tmp_path / "mosaic.img.zarr")
    xds.to_zarr(store)
    path = image_cube_single_field_report(
        {**return_dict, "image_statistics": _statistics(xds)},
        store,
        parameters=parameters,
        application_name="image_cube_mosaic",
        figure_formats=("png", "pdf"),
        fft_backend="scipy",
        processing_function_threads=1,
    )
    assert path == str(tmp_path / "mosaic.img_report.html")
    files = os.listdir(tmp_path / "mosaic.img_report_files" / "figures")
    for name in ("phase_centres", "noise_map"):
        assert sum(file.endswith(f"{name}.png") for file in files) == 1
        assert sum(file.endswith(f"{name}.pdf") for file in files) == 1
    assert "primary_beam" not in report_figures
    with open(path, encoding="utf-8") as file:
        text = html.unescape(file.read())
    name = "Mosaic of 6 fields, field_0 to field_5"
    assert f"<h1>{name}: 2 channels at 2.9 and 3.1 GHz</h1>" in text
    title = report_figures["summary"][0].replace("\N{NO-BREAK SPACE}", " ")
    assert title == f"{name}: the image in the channel with the most flux"
    assert "image_cube_mosaic. Image store mosaic.img.zarr, report made " in text
    # The sections of an image of one field that say something wrong about a mosaic.
    assert "The centre field" not in text

    tables = html_tables(path)
    summary = dict(zip(tables[0]["quantity"], tables[0]["value"], strict=True))
    assert summary["Phase centres"] == "6, observed in 2 epochs"
    assert summary["Integrations"] == "12 used, of 2 Measurement Sets"
    assert summary["Time"].endswith(" UTC, 12 minutes on the fields in 12 integrations")
    assert summary["Point spread function of each place"].endswith(
        "with one for each of 9 regions of 4 \N{MULTIPLICATION SIGN} 4 arcmin"
    )
    assert "by the degridder for the others" in summary["w term"]
    derived, beams, assumed = (
        next(table for table in tables if name in [*table, *next(iter(table.values()))])
        for name in (
            "model visibilities",
            "known out to (arcmin)",
            "Tangent point of the image",
        )
    )
    derived = dict(zip(*derived.values(), strict=True))
    assert derived["model visibilities"].startswith(
        "direct sum over the 900 brightest pixels"
    )
    # The radii at 3.1 GHz, the highest frequency.
    assert beams["known out to (arcmin)"] == ["33.3", "without a limit"]
    assert beams["used out to (arcmin)"] == ["22.2", "22.2"]
    assert beams["effects"] == ["squint, leakage, rotation"] * 2
    assumed = dict(zip(*assumed.values(), strict=True))
    assert not any("_" in name for name in assumed)
    direction = "03h49m10.99s +28d38m52.40s (icrs)"
    assert assumed == {
        "Model visibilities": return_dict["measurement_equation"]["prediction"],
        "Transform": "AW projection: gridding with the beams of the antennas and the w "
        "term",
        "Parameters of the beams": "{mueller_selection: [0, 5, 10, 15]}",
        "Directions of the antennas": "from the pointing table",
        "Place of the parallactic angle": "the middle of the array, for all antennas",
        "Pointings of the antennas": "90 % of them are at most 10 arcsec from the phase "
        "centre",
        "Direction of Stokes Q and U": "north at the pixel",
        "Parallactic angle taken out of the data": "assumed: each antenna at its phase "
        "centre",
        "Primary beam": return_dict["measurement_equation"]["primary_beam"],
        "Limit of the primary beam": "0.1",
        "Lowest stop level of a Stokes plane": "0.5 of the highest one of the planes of a "
        "channel",
        "Largest phase of the w term": "0.0123 turns, at the farthest pixel that the sky "
        "model can use",
        "Known sources taken out of the data": f"bright at {direction}, 1.25 Jy",
        "Tangent point of the image": direction,
        "Phase centres whose beams reach the image": "6",
        "Integrations whose beams do not reach the image": "0",
        "Point spread functions": "9 for the model updates, each for a region of 4 "
        "\N{MULTIPLICATION SIGN} 4 arcmin",
        "A new entry": "[1, 2]",
    }
