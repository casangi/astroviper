"""Unit tests for the section on the listed point sources
(astroviper.distributed_applications.imaging.reports_generation.point_source_report)."""

import numpy as np
import pandas as pd
import pytest
from astropy.coordinates import SkyCoord

from astroviper.distributed_applications.imaging.reports_generation.point_source_report import (
    listed_source_rows,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    sin_pixel_to_celestial_coord,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    add_simulated_point_sources,
)
from astroviper.utils.io.image_store import write_zarr_image_store
from tests.utils.figures import figure_texts
from tests.utils.imaging_runs import (
    ARCSEC,
    DIMS,
    NOISE,
    SIZE,
    SOURCES,
    SPECTRUM,
    all_sections,
    deconvolution_record,
    figures_of,
    first_number,
    give_list,
    images_of_a_run,
    primary_beam,
    report_of,
    summary_of,
    table_with,
    tables_of,
)
from tests.utils.reports import RecordedReport


def _at(places):
    """The right ascension and declination of places in pixels to the east and north."""
    return sin_pixel_to_celestial_coord(
        np.array([1.0, 0.2]),
        np.array([SIZE, SIZE]),
        np.array([-ARCSEC, ARCSEC]),
        SIZE // 2 + np.array(places) * [-1, 1],
    )


def test_the_listed_point_sources():
    """The brightest ones of the channel that has the most flux with them: their places,
    their flux with its error, and their polarization. One was not seen in Q, U and V."""
    flux = np.outer(np.geomspace(2.0, 0.02, 22), [1.0, 0.03, -0.04, -0.01])
    flux[2, 1:] = 0.0
    names = ["03h49m13.7070s +11d27m32.9612s", "03h49m10.9870s +11d28m03.1234s"]
    ra_dec = np.tile([1.0, 0.2], (22, 1))
    for source, name in enumerate(names):
        place = SkyCoord(name)
        ra_dec[source] = place.ra.rad, place.dec.rad
    xds = images_of_a_run(3)
    give_list(xds, [(flux[:3], ra_dec[:3]), (flux[:0], ra_dec[:0]), (flux, ra_dec)])
    run = report_of(xds)
    assert run.channel == 2
    ((_, text),) = listed_source_rows(run.images, 2)
    n, _, together = text.partition(" beside its pixels, together ")
    assert n == "22" and first_number(together) == round(flux[:, 0].sum(), 1)
    assert together.endswith(" Jy of Stokes I on the sky; 0 to 22 in a channel")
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


def test_the_report_of_a_run_with_and_without_a_list():
    """The brightest source once on the pixels of the model, and once in its list: the model
    has the same flux in both. The list has rows in the summary, a column in the table of
    the planes and rings in the images of the model, or in the first image without one. The
    report of a run without a list has nothing on it."""
    words, summaries, models = [], [], []
    for has_list, without in ((False, []), (True, []), (True, ["SKY_MODEL"])):
        xds = images_of_a_run(1)
        record = deconvolution_record(1)
        tasks = pd.DataFrame({"n_cycles": [3, 3]})
        if has_list:
            xds["SKY_MODEL"][0, :, :, SIZE // 2, SIZE // 2] = 0.0
            flux = SPECTRUM[0] * np.array([SOURCES[0][1]])
            give_list(xds, [(flux, _at([(0, 0)]))])
            for key, row in record.items():
                row["n_listed_point_sources"] = [0, 1, 1]
                row["n_fitted_point_sources"] = [0, int(key.pol == 0), 1]
            tasks["T_fit_point_sources"] = [20.0, 30.5]
        run = report_of(
            xds.drop_vars(without),
            {"deconvolution": record, "timing_node_tasks": tasks},
            {"cycle_control_params": {"primary_beam_limit": 0.2}},
        )
        document = RecordedReport()
        if has_list:
            for add in (run.add_summary, run.add_images, run.add_convergence):
                add(document)
        else:
            document, _ = all_sections(run)
        summaries.append(summary_of(document))
        in_figures = {
            name: " ".join(figure_texts(figure))
            for name, figure in figures_of(document).items()
        }
        tables = [table.to_string() for table in tables_of(document)]
        words.append(" ".join([str(document.calls), *in_figures.values(), *tables]))
        if not without:
            models.append(table_with(document, "part of the flux in sources"))
        # Only the components on the pixels are iterations.
        assert ("Iterations are" in in_figures["imaging_cycles"]) == has_list
        with_rings = {name for name, text in in_figures.items() if "rings" in text}
        assert with_rings == (
            {"summary", "images", "sources_from_1"} if has_list else set()
        )
    for word in ("listed", "lists", "beside its pixels", "point sources"):
        assert word not in words[0] and (word in words[1])
    rows = {
        "Point sources of the model": "1 beside its pixels, together 800 mJy of Stokes I "
        "on the sky",
        "Fit of the point sources": "up to 1 source of a plane at once, in 2 of the 3 model "
        "updates; 50.5 seconds in all node tasks together",
    }
    for summary in summaries[1:]:
        assert {name: summary.get(name) for name in rows} == rows
    assert not rows.keys() & summaries[0].keys()
    assert summaries[1]["Flux of the model"] == summaries[0]["Flux of the model"]
    assert list(models[1].pop("listed point sources")) == [1] * 4
    pd.testing.assert_frame_equal(*models)


def _true_sky(folder, places, flux, is_listed):
    """An image of point sources in one channel ``[n_source, 4]`` in their nearest pixels. If
    it ``is_listed``, it has the list of their places, and else no Stokes V."""
    known = images_of_a_run(1, sources=())
    known = known.drop_vars(list(known.data_vars))
    sky = np.zeros((1, 1, 4, SIZE, SIZE))
    pixels = np.round(SIZE // 2 + np.array(places) * [-1, 1]).astype(int)
    for (row, column), of_source in zip(pixels, flux, strict=True):
        sky[0, 0, :, row, column] += of_source
    known["SKY"] = DIMS, sky
    known.attrs["data_groups"] = {"base": {"sky": "SKY"}}
    if is_listed:
        add_simulated_point_sources(known, flux.T[None], _at(places))
    else:
        known = known.isel(polarization=slice(3))
    return write_zarr_image_store(known, str(folder / "true.img.zarr"))


def _against_the_true_sky(run, known):
    """The row of the summary on the listed sources, and the recorded section."""
    run.compare_with(known, "scipy", 1)
    document = RecordedReport()
    run.add_summary(document)
    run.add_comparison(document)
    text = summary_of(document)["Listed point sources"]
    return text.replace("\N{NO-BREAK SPACE}", " "), document


@pytest.mark.parametrize(
    "is_listed, has_noise", [(True, False), (False, True), (True, True)]
)
def test_errors_against_the_true_sky(tmp_path, is_listed, has_noise):
    """Each listed source beside the brightest true one near it. The errors of the fluxes
    are those that were put into them, as multiples of the noise at the place or as parts of
    the flux. One listed source is false, a true one near it is missing, and two are too
    faint. The true sky has its sources in a list, or only in its pixels and without Stokes
    V. The image with noise is not corrected for the primary beam."""
    places = np.array(
        [[1.0, -2.0], [20.0, 10.0], [-25.0, 12.0], [10.0, -30.0], [-12.0, -20.0]]
    )
    flux = np.zeros((5, 4))
    # With the primary beam, which is 0.83 there, the last one is below 10 times the noise.
    flux[:, 0] = 1.0, 0.5, 0.2, 0.1, 11 * NOISE if has_noise else 2 * NOISE
    flux[0, 1:] = 0.1, -0.05, 0.02
    if is_listed:
        places += [[0.3, -0.4], [0.5, 0.2], [-0.1, 0.4], [0.4, 0.3], [0.0, 0.0]]
    # A faint one beside the third one is the first of the true list.
    known = _true_sky(
        tmp_path,
        np.concatenate([places[2:3] + [0, 2], places]),
        np.concatenate([1e-6 * flux[1:2], flux]),
        is_listed,
    )
    # The second one is 0.6 pixels beside its place, a tenth of the beam, and the false one
    # 1.2 beams beside the missing one.
    of_list = places[:4] + [[0, 0], [0, 0.6], [0, 0], [0, 7.2]]
    level = primary_beam((of_list**2).sum(axis=1))
    noise = NOISE / level
    listed = np.concatenate([flux[:3], [[0.05, 0.0, 0.0, 0.0]]])
    listed[0, 1] += 4.0 * noise[0]
    listed[0, 2] = 0.0  # nothing was subtracted in Stokes U
    listed[1, 0] -= 3.0 * noise[1]
    xds = images_of_a_run(1, sources=())
    give_list(xds, [(listed, _at(of_list))])
    if has_noise:
        xds = xds.drop_vars("SKY_RESTORED_PRIMARY_BEAM_CORRECTED")
    run = report_of(xds, {"measurement_equation": {}})
    if not has_noise:
        run.images.noise = None
    row, document = _against_the_true_sky(run, known)
    level = (
        "above 10 \N{MULTIPLICATION SIGN} the noise"
        if has_noise
        else "that are clearly"
    )
    assert row.startswith(f"3 of the 4 true ones {level}")
    assert "; 1 listed one without a true one within half a beam; " in row
    # The largest one as a multiple of the noise, or as a part of the flux of the source.
    largest = "4 \N{MULTIPLICATION SIGN} the noise (source 1 in Stokes Q)"
    if not has_noise:
        largest = f"{100 * 3 * noise[1] / 0.5:.2g} % (source 2 in Stokes I)"
    assert row.endswith(f"at most {largest}")
    table = table_with(document, "listed flux")
    assert table.index.name == "listed source" and len(table) == 4
    numbers = {name.split(" (")[0]: table[name].values for name in table}
    expected = np.array([0.0, -3.0, 0.0, np.nan])
    np.testing.assert_allclose(numbers["true flux I"], [1000, 500, 200, np.nan], 1e-4)
    np.testing.assert_allclose(numbers["listed flux I"], 1e3 * listed[:, 0], 1e-12)
    np.testing.assert_allclose(numbers["distance"], [0, 10, 0, np.nan], atol=0.01)
    assert ("difference / noise" in table) == has_noise
    if has_noise:
        np.testing.assert_allclose(numbers["difference / noise"], expected, atol=0.05)
    (part,) = (x for name, x in numbers.items() if name.startswith("difference / true"))
    np.testing.assert_allclose(
        part, 100 * expected * noise / [1.0, 0.5, 0.2, 1.0], atol=2e-3
    )
    # The model has no error at the third source, for it has the list at the exact places.
    model = run.comparison.compare(0)["MODEL_ERROR"].transpose("polarization", "l", "m")
    row, column = np.round(SIZE // 2 + places[2] * [-1, 1]).astype(int)
    assert abs(model[0, row, column]) < 1e-5


def test_a_list_without_sources(tmp_path):
    """The report says so, and no source of the true sky is in the list."""
    xds = images_of_a_run(1)
    give_list(xds, [])
    places, flux = zip(*[source[:2] for source in SOURCES[:2]], strict=True)
    known = _true_sky(tmp_path, places, np.array(flux), True)
    row, document = _against_the_true_sky(report_of(xds), known)
    assert row.startswith("0 of the 2 true ones") and "errors" not in row
    assert summary_of(document)["Point sources of the model"] == "0 beside its pixels"
    report_of(xds).add_images(document)
    assert ("The list is empty at 3 GHz.",) in document.arguments("note")
