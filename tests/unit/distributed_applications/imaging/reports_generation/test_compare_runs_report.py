"""Unit tests for astroviper.distributed_applications.imaging.reports_generation.compare_runs_report.

The images of the runs are made here from sources, errors and noise that are known, and the
numbers of the report are compared with what was put into the images."""

import re
import threading
import tracemalloc

import numpy as np
import pytest
import xarray as xr
from xradio.image import make_empty_sky_image

from astroviper.distributed_applications.imaging.reports_generation import (
    compare_runs_report as module,
)
from astroviper.distributed_applications.imaging.reports_generation import (
    known_sky_report,
)
from astroviper.distributed_applications.imaging.reports_generation.compare_runs_report import (
    MAX_RUNS_IN_A_FIGURE,
    compare_runs_report,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    RunImages,
)
from astroviper.distributed_applications.imaging.reports_generation.run_report import (
    RunReport,
)
from astroviper.distributed_applications.reports import report_plots
from astroviper.processing_functions.imaging.imaging_conclude import (
    primary_beam_correction,
)
from astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north import (
    turn_polarization_to_north,
)
from astroviper.processing_functions.imaging.imaging_conclude.restore import (
    restore_image,
)
from astroviper.utils.io.image_store import write_zarr_image_store
from tests.utils.imaging_runs import (
    ARCSEC,
    DIMS,
    LIMIT,
    NOISE,
    SIZE,
    SPECTRUM,
    WIDTH,
    deconvolution_record,
    give_list,
    images_of_a_run,
    primary_beam,
    squared_distance,
    statistics_of,
)
from tests.utils.reports import html_tables

CORRECTED = "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"
# Places in pixels to the east and to the north, and I, Q, U and V in Jy.
SOURCES = (((0, 0), (1.0, 0.1, -0.05, 0.0)), ((25, -20), (0.05, 0.0, 0.0, 0.0)))
# What the model of some runs holds and the sky does not.
ERROR_AT, ERROR = (-20, 12), np.array([0.03, 0.004, -0.003, 0.002])
PLANES = ["Stokes I", "Stokes Q", "Stokes U", "Stokes V", "linear polarization"]


def _return_dict(
    folder,
    name,
    error=None,
    without=(),
    beam=WIDTH,
    psf_beam=None,
    empty=(),
    times_noise=1.0,
    limit=LIMIT,
    sources=SOURCES,
    spectrum=SPECTRUM[:2],
    spectrum_of_error=SPECTRUM[:2],
    **parameters,
):
    """What a run returned whose images are in the folder: the sources, an ``error`` (I, Q, U
    and V in Jy), both with their spectra, and the noise, which is the same in all runs but
    for the factor ``times_noise``. ``psf_beam`` is the width of the fitted beam of a run
    with a restoring ``beam`` that was given to it. The channels ``empty`` have no data, and
    the primary beam goes down to the ``limit``."""
    xds = images_of_a_run(sources=())
    level = xds["PRIMARY_BEAM"].values
    xds["SKY_RESIDUAL"] *= times_noise
    # The corrected image has the brightness of the sources themselves, not their apparent
    # one divided by the primary beam at each pixel.
    restored = xds["SKY_RESIDUAL"].values.copy()
    sky, model = restored / level, xds["SKY_MODEL"].values
    for place, flux, of_channels in (
        *((*source, spectrum) for source in sources),
        *([] if error is None else [(ERROR_AT, error, spectrum_of_error)]),
    ):
        shape = 0.5 ** (squared_distance(place) / (0.5 * WIDTH) ** 2)
        brightness = np.outer(of_channels, flux)
        apparent = primary_beam(np.dot(place, place)) * brightness
        sky[0] += np.multiply.outer(brightness, shape)
        restored[0] += np.multiply.outer(apparent, shape)
        model[0, ..., SIZE // 2 - place[0], SIZE // 2 + place[1]] += apparent
    xds[CORRECTED] = (DIMS, np.where(level >= limit, sky, np.nan))
    xds["SKY_RESTORED"] = (DIMS, restored)
    xds["SKY_MODEL"] = (DIMS, model)
    for image, width in (
        ("SKY_RESTORED", beam),
        ("POINT_SPREAD_FUNCTION", psf_beam or beam),
    ):
        beams = xds[f"BEAM_FIT_PARAMS_{image}"].copy()
        beams[..., :2] = width * ARCSEC
        xds[f"BEAM_FIT_PARAMS_{image}"] = beams
    for image in ("SKY_RESIDUAL", "SKY_RESTORED", CORRECTED):
        xds[image][:, list(empty)] = np.nan
    xds["SKY_MODEL"][:, list(empty)] = 0.0
    statistics = statistics_of(xds)
    for measured in ("mad_sigma", "sensitivity"):
        statistics["sky_residual"][measured] *= times_noise
    path = write_zarr_image_store(
        xds.drop_vars(without), str(folder / f"{name}.img.zarr"), overwrite=True
    )
    return {
        "report_arguments": {
            "image_store": path,
            "restoring_beam": psf_beam and [beam * ARCSEC, beam * ARCSEC, 0.0],
            "parameters": {
                "ps_store": "deleted.ps.zarr",
                "image_store": path,
                "gridder": "w_projection",
                "cycle_control_params": {"primary_beam_limit": limit, "gain": 0.1},
                **parameters,
            },
            "fft_backend": "scipy",
            "processing_function_threads": 1,
        },
        "image_statistics": statistics,
        "deconvolution": deconvolution_record(2),
    }


def _known_sky(folder, sources=SOURCES, spectrum=SPECTRUM[:2]):
    """The sources in the pixels of an image of the true sky."""
    known = images_of_a_run(sources=())
    known = known.drop_vars(list(known.data_vars))
    sky = np.zeros((1, 2, 4, SIZE, SIZE))
    for (east, north), flux in sources:
        pixel = (SIZE // 2 - east, SIZE // 2 + north)
        sky[(0, slice(None), slice(None), *pixel)] = np.outer(spectrum, flux)
    known["SKY"] = (DIMS, sky)
    return write_zarr_image_store(known, str(folder / "known.img.zarr"), overwrite=True)


def _errors(table):
    """``{(quantity, run): numbers of the planes}`` of a table of the errors."""
    found, quantity = {}, None
    for index, run in enumerate(table["run"]):
        quantity = table[""][index] or quantity
        found[quantity, run] = [float(table[plane][index]) for plane in PLANES]
    return found


def _page(path):
    """The text of a report."""
    with open(path, encoding="utf-8") as file:
        text = file.read().replace("\N{NO-BREAK SPACE}", " ")
    return text.replace("&#x27;", "'").replace("&#39;", "'")


@pytest.fixture
def drawn(monkeypatch):
    """The figures with rows of images that a test makes."""
    figures, plot_image_rows = [], report_plots.plot_image_rows

    def keep(*args, **kwargs):
        figures.append(plot_image_rows(*args, **kwargs))
        return figures[-1]

    monkeypatch.setattr(report_plots, "plot_image_rows", keep)
    return figures


def _scales(figure, n_rows):
    """The ends of the scales of colors of the images of each row."""
    images = [ax.images[0] for ax in figure.axes if ax.images]
    ends = [(image.norm.vmin, image.norm.vmax) for image in images]
    return np.reshape(ends, (n_rows, -1, 2))


def test_errors_of_runs_against_the_true_sky(tmp_path, report_figures, drawn):
    """The numbers of each run are what was put into its images, also if it did not keep the
    image that is corrected for the primary beam. All images of a row have one scale."""
    path = str(tmp_path / "compared.html")
    of_channels = {"spectrum_of_error": (0.4, 1.0)}
    runs = {
        "Without errors": _return_dict(tmp_path, "good"),
        "With\nan error": _return_dict(tmp_path, "error", ERROR, **of_channels),
        "Not corrected": _return_dict(
            tmp_path, "apparent", ERROR, [CORRECTED], **of_channels
        ),
        "A small error": _return_dict(tmp_path, "small", 0.1 * ERROR, **of_channels),
    }
    assert MAX_RUNS_IN_A_FIGURE == 3
    known_sky = _known_sky(tmp_path)
    made = compare_runs_report(list(runs.values()), list(runs), known_sky, path=path)
    assert made == path
    names = ["Without errors", "With an error", "Not corrected", "A small error"]
    tables = html_tables(path)
    errors = _errors(tables[0])
    assert {run for _, run in errors} == set(names)
    # The peak of channel 1 is 1 Jy per beam. The linear polarization is that of Q and U.
    percent = 100.0 * np.abs([*ERROR, np.hypot(ERROR[1], ERROR[2])])
    noise = 100.0 * NOISE / primary_beam(np.dot(ERROR_AT, ERROR_AT))
    largest = errors["largest error (%)", "With an error"]
    np.testing.assert_allclose(largest, percent, atol=5 * noise)
    # The noise is that of the weights, 0.8 times the measured one.
    np.testing.assert_allclose(
        errors["largest error / noise", "With an error"][:4],
        percent[:4] / (0.8 * noise),
        atol=6,
    )
    small = errors["largest error (%)", "A small error"]
    np.testing.assert_allclose(small[0], 0.1 * percent[0], atol=5 * noise)
    assert max(errors["largest error / noise", "Without errors"]) < 6.5
    for quantity in ("largest error (%)", "largest error / noise", "rms of F (%)"):
        np.testing.assert_allclose(
            errors[quantity, "Not corrected"], errors[quantity, "With an error"], 0.006
        )

    text = _page(path)
    assert "4 runs of the same data, compared with the true sky known.img.zarr." in text
    in_words = (
        r"Stokes V 0.2\d? % \('[^;]*, no error above 5.4 × the noise \([^)]*errors'"
    )
    assert re.search(in_words, text)
    assert "All runs have one noise, the smallest one of theirs" in text

    # Two figures with two runs each, below that of the true sky.
    assert list(report_figures) == [
        "errors_of_the_runs",
        "true_sky",
        "runs_1",
        "runs_2",
    ]
    title, subtitle, explanation, *_ = report_figures["runs_1"]
    assert title == "The runs against the true sky: the whole image (1 of 2)"
    assert "corrected for the primary beam of its run" in subtitle
    for words in (
        "F = (restored image − true sky with the beam) / peak.",
        "in this part of the image, 1 Jy per beam.",
        "also those of the other figures, have one scale",
    ):
        assert words in explanation
    first, second = drawn
    plates = [text.get_text() for ax in first.axes for text in ax.texts]
    assert "no error above\n5.4 × the noise" in plates
    assert any(
        re.fullmatch(r"largest error 3\.0 %\n= 3\d0 × the noise", s) for s in plates
    )
    scales = _scales(first, 4)
    np.testing.assert_array_equal(scales, _scales(second, 4))
    np.testing.assert_array_equal(scales[:, 0], scales[:, 1])
    assert scales[0, 0, 1] == pytest.approx(1.0, abs=1e-3)  # Jy per beam
    assert scales[1, 0, 1] == pytest.approx(percent[0], abs=5 * noise)


def test_runs_against_the_first_one(tmp_path, report_figures, drawn):
    """Without a true sky the table holds the differences from the first run, and each run
    that has a residual shows it."""
    path = str(tmp_path / "compared.html")
    runs = {
        "First": _return_dict(tmp_path, "first"),
        "Second": _return_dict(tmp_path, "second", ERROR),
    }
    compare_runs_report(list(runs.values()), list(runs), path=path)
    errors = _errors(html_tables(path)[0])
    # The noise is the same in both runs.
    percent = 100.0 * np.abs([*ERROR, np.hypot(ERROR[1], ERROR[2])])
    np.testing.assert_allclose(errors["largest difference (%)", "Second"], percent)
    assert {run for _, run in errors} == {"Second"}
    assert list(report_figures) == [
        "errors_of_the_runs",
        "restored",
        "differences",
        "residuals",
    ]
    title, _, explanation, *_ = report_figures["differences"]
    assert title == "The differences from 'First': the whole image"
    assert (
        "Difference = (restored image − that of the first run) / peak." in explanation
    )
    assert "Each image has its own scale." in explanation
    restored, residuals = drawn
    assert _scales(restored, 3).shape == (3, 2, 2)
    # All residuals have the same scale.
    assert np.ptp(_scales(residuals, 4), axis=(0, 1)).max() == 0.0
    assert "All images have one scale." in report_figures["residuals"][2]
    # How large the noise is stands where no error is given as a multiple of it.
    for name, end in (
        ("restored", ", where it is smallest. The noise makes the linear"),
        ("residuals", "."),
    ):
        text = report_figures[name][2]
        found = re.search(
            r"The noise of a Stokes plane is ([\d. to]+) µJy per beam", text
        )
        assert text[found.end() :].startswith(end)
        ends = [float(number) for number in found[1].split(" to ")]
        np.testing.assert_allclose(ends, 1e6 * NOISE, rtol=0.03)
    # Only the image stores are different.
    assert "the same method and the same data." in _page(path)


@pytest.mark.parametrize("with_true_sky", [True, False])
def test_figure_channel_outside_the_summary_sample(
    tmp_path, report_figures, with_true_sky, monkeypatch
):
    """The figures and their numbers follow the weaker channel, the summary the stronger one."""
    from astroviper.distributed_applications.imaging.image_cube_single_field import (
        compare_runs,
    )

    monkeypatch.setattr(known_sky_report, "MAX_COMPARED_CHANNELS", 1)
    path = str(tmp_path / "compared.html")
    runs = [
        _return_dict(tmp_path, "first"),
        _return_dict(tmp_path, "second", ERROR, spectrum_of_error=(0.4, 1.0)),
    ]
    sky = _known_sky(tmp_path) if with_true_sky else None
    compare_runs(runs, ["First", "Second"], sky, path=path, figure_channel=0)
    name = "runs" if with_true_sky else "differences"
    assert report_figures[name][1].startswith("Channel 0 (of 0 to 1), 3 GHz.")
    key = ("largest error (%)" if with_true_sky else "largest difference (%)", "Second")
    summary, shown = html_tables(path)[:2]
    assert _errors(summary)[key][0] == pytest.approx(3.0, abs=0.1)
    assert _errors(shown)[key][0] == pytest.approx(1.5, abs=0.1)
    values = {}
    for table in _values_of_the_runs(path):
        values.update(table)
    assert "3 GHz" in values["Channel of these numbers"]["all"]


def test_figure_channel_needs_data_in_every_run(tmp_path):
    """An invalid choice leaves a previous report untouched."""
    path = tmp_path / "compared.html"
    path.write_text("Previous report")
    runs = [_return_dict(tmp_path, "a"), _return_dict(tmp_path, "b", empty=[1])]
    for channel in (1, 2, -1, True, 0.5):
        with pytest.raises(ValueError, match=rf"figure_channel={channel} .*\[0\]"):
            compare_runs_report(
                runs, ["A", "B"], path=str(path), figure_channel=channel
            )
        assert path.read_text() == "Previous report"


@pytest.mark.parametrize("with_true_sky", [True, False])
def test_a_channel_without_data_in_one_run(tmp_path, report_figures, with_true_sky):
    """All runs are compared in the channels that have data in each of them, here not in that
    with the most flux."""
    path = str(tmp_path / "compared.html")
    runs = [
        _return_dict(tmp_path, "both", ERROR),
        _return_dict(tmp_path, "one", 0.0 * ERROR, empty=[1]),
    ]
    known_sky = _known_sky(tmp_path) if with_true_sky else None
    compare_runs_report(runs, ["Both", "One"], known_sky, path=path)
    name = "runs" if with_true_sky else "differences"
    assert report_figures[name][1].startswith("Channel 0 (of 0 to 1), 3 GHz.")
    text = _page(path)
    assert (
        "'One': Channel 1 (3.1 GHz) has no data. The comparison leaves it out" in text
    )
    pixels = "all pixels (of the 1 channel with data) that every run has"
    assert f"Of {pixels}, with a primary beam of at least 0.2." in text
    tables = html_tables(path)
    (different,) = (t for t in tables if "Channels without data" in t.get("", ()))
    row = different[""].index("Channels without data")
    assert different["value"][row : row + 2] == ["none", "1 of 2: channel 1 (3.1 GHz)"]
    # The error is there in one of the runs only.
    errors = _errors(tables[0])
    run = "Both" if with_true_sky else "One"
    part = np.hypot(ERROR[1], ERROR[2]) / SOURCES[0][1][0]
    linear = [values[4] for (_, name), values in errors.items() if name == run]
    assert linear[0] == pytest.approx(100.0 * part, abs=0.2)


def test_what_a_run_did_not_keep(tmp_path, report_figures):
    """The runs of other restoring beams are named, and so is what was not kept."""
    path = str(tmp_path / "compared.html")
    without_model = [CORRECTED, "SKY_MODEL"]
    runs = {
        "First": _return_dict(tmp_path, "first"),
        "Wide": _return_dict(
            tmp_path, "wide", beam=1.5 * WIDTH, without=["SKY_RESIDUAL"]
        ),
        "No model": _return_dict(tmp_path, "no_model", without=without_model),
        "No beam": _return_dict(
            tmp_path, "x", without=[*without_model, "PRIMARY_BEAM"]
        ),
    }
    compare_runs_report(list(runs.values()), list(runs), path=path)
    beams = (
        "restoring beam of 'First', 6 arcsec, round; that of 'Wide', 9 arcsec, round."
    )
    assert beams in report_figures["restored_1"][2]
    beams = "of 'Wide', 9 arcsec, round; that of 'No model' and 'No beam', 6 arcsec"
    assert beams in report_figures["differences"][2]
    # Three runs have a residual.
    assert "residuals" in report_figures and "residuals_1" not in report_figures
    assert "differences" in report_figures
    text = _page(path)
    assert "'No model': The run did not keep its model" in text
    assert "'No beam': The image is not corrected for the primary beam" in text
    assert "of its run, but not that of 'No beam'." in report_figures["restored_2"][1]
    assert "The runs have different restoring beams." in text


@pytest.mark.parametrize("has_list", [False, True])
def test_corrected_image_of_a_run_that_turned_its_polarization(has_list):
    """A run with beam models restores Q and U relative to the axis m of the image and turns
    them to north at each pixel afterwards. The corrected image that is made of its apparent
    one is the one that the run itself makes, also for a source 2 pixels from the pole, and
    for a source of the list between two pixels, where the primary beam changes by 1.5 % from
    one pixel to the next."""
    pole = np.array([1.0, 0.5 * np.pi - 20 * ARCSEC])
    dims, shape = DIMS, (1, 1, 4, 64, 64)
    img_xds = make_empty_sky_image(
        phase_center=pole,
        image_size=[64, 64],
        cell_size=np.array([-ARCSEC, ARCSEC]),
        frequency_coords=np.array([3e9]),
        pol_coords=list("IQUV"),
        time_coords=[0],
        do_sky_coords=False,
    )
    model = np.zeros(shape)
    model[0, 0, :, 34, 52] = 1.0, 0.1, -0.05, 0.02
    offset = np.arange(64) - 32
    level = 0.5 ** ((offset[:, None] ** 2 + offset**2) / 30.0**2)
    noise = 1e-3 * np.random.default_rng(3).normal(size=shape)
    beam = np.broadcast_to([5 * ARCSEC, 3 * ARCSEC, 0.4], (1, 1, 4, 3))
    img_xds["SKY_MODEL"] = dims, model
    img_xds["SKY_RESIDUAL"] = dims, noise, {"linear_polarization_axis": "m"}
    img_xds["PRIMARY_BEAM"] = dims, np.broadcast_to(level, shape)
    fits = "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
    img_xds[fits] = (*dims[:3], "beam_params_label"), beam
    img_xds.attrs["data_groups"] = {
        "model": {"sky": "SKY_MODEL"},
        "residual": {
            "sky": "SKY_RESIDUAL",
            "primary_beam": "PRIMARY_BEAM",
            fits.lower(): fits,
        },
    }
    if has_list:
        at_source = pole + [0.0, 12.4 * ARCSEC]
        listed = np.array([[2.0, -0.2, 0.3, 0.1]]), at_source[None]
        give_list(img_xds, [listed], 3)
    restore_image(img_xds, restoration_output="both")
    turn_polarization_to_north(img_xds)
    expected = img_xds[CORRECTED].values
    fft_options = {"fft_backend": "scipy", "processing_function_threads": 1}

    def corrected(**return_dict):
        images = RunImages(img_xds.drop_vars(CORRECTED), primary_beam_limit=LIMIT)
        run = RunReport(return_dict, None, images)
        on_the_sky, note = module._on_the_sky(run, [], True, fft_options)
        assert not note
        image = on_the_sky.img_xds[CORRECTED]
        # A single plane is the same one as beside the others.
        np.testing.assert_array_equal(image[0, 0, 2].values, image.values[0, 0, 2])
        return image.values

    found = corrected(measurement_equation={})
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-12)
    wrong = np.abs(corrected() - expected)
    assert np.nanmax(wrong[:, :, 1:3]) > 1e-3 and np.nanmax(wrong[:, :, ::3]) < 1e-12


def _values_of_the_runs(path):
    """The tables ``{quantity: {runs: value}}`` of what the runs have in common and what is
    different."""
    tables = []
    for table in html_tables(path):
        if list(table) != ["", "runs", "value"]:
            continue
        tables.append({})
        quantity = None
        for name, *value in zip(*table.values(), strict=True):
            quantity = name or quantity
            tables[-1].setdefault(quantity, {}).update([value])
    return tables


def test_a_run_that_lists_point_sources(tmp_path, report_figures):
    """It has rings in its restored image, and the rows on its list say that the other run has
    none. The source is once in the list and once on the pixels of the model: both models
    have the same flux."""
    runs = [_return_dict(tmp_path, name) for name in "ab"]
    store = runs[0]["report_arguments"]["image_store"]
    xds = xr.open_zarr(store).load()
    xds["SKY_MODEL"][..., SIZE // 2, SIZE // 2] = 0.0
    (_, flux), centre = SOURCES[0], np.array([[1.0, 0.2]])
    give_list(xds, [(part * np.array([flux]), centre) for part in SPECTRUM[:2]])
    write_zarr_image_store(xds, store, overwrite=True)
    runs[0]["image_statistics"] = statistics_of(xds)
    for row in runs[0]["deconvolution"].values():
        row["n_fitted_point_sources"] = [1, 1, 1]
    path = str(tmp_path / "compared.html")
    compare_runs_report(runs, ["A", "B"], _known_sky(tmp_path), path=path)
    assert "Small rings: the point sources" in " ".join(report_figures["runs"])
    values = {}
    for table in _values_of_the_runs(path):
        values |= table
    assert values["Point sources of the model"] == {
        "'A'": "1 beside its pixels in each channel, together 1 Jy of Stokes I on the sky",
        "'B'": "none beside its pixels",
    }
    assert values["Fit of the point sources"]["'B'"] == "none"
    for quantity in ("Flux of the model", "Channel of these numbers"):
        assert set(values[quantity]) == {"all"}


def test_what_is_different_between_the_runs(tmp_path):
    """The corrections, the parameters and the results that differ stand in a table with the
    names of the runs; what is the same stands in another one. The results are those of one
    channel, also if the models have the most flux in different ones."""
    path = str(tmp_path / "compared.html")
    first, second, third, fourth = (
        _return_dict(tmp_path, name, psf_beam=width, deconvolver="hogbom")
        for name, width in zip("abcd", (None, None, 0.7 * WIDTH, None), strict=True)
    )
    parameters = second["report_arguments"]["parameters"]
    parameters |= {"gridder": "anti_alias", "single_precision_image": True}
    parameters["cycle_control_params"]["gain"] = 0.2
    # The automatic mask has other levels with beam models of the antennas.
    parameters["beam_models"] = []
    for run in (first, second, third):
        run["report_arguments"]["parameters"]["auto_mask_params"] = {}
    second["deconvolution"] = deconvolution_record(2, n_cycles=5)
    second["image_statistics"]["sky_model"]["sum"][:, 0] = 100.0
    # A run that did not record its parameters is no other run for that.
    fourth["report_arguments"]["parameters"] = None
    runs = [first, second, third, fourth]
    compare_runs_report(runs, ["A", "B", "C", "D"], path=path)
    different, results, same, parameters = _values_of_the_runs(path)
    # The full paths stand in a fold of their own.
    stores = parameters.pop("image_store")
    assert (stores["'A'"], stores["'D'"]) == ("'a.img.zarr'", "not known")
    with open(path, encoding="utf-8") as file:
        page, paths = file.read().split("The full paths of the files")
    assert str(tmp_path) not in page and str(tmp_path) in paths
    assert set(different["w term"]) == {"'A' and 'C'", "'B'", "'D'"}
    assert different["w term"]["'B'"] == "not corrected"
    assert different["w term"]["'A' and 'C'"].startswith("corrected")
    assert set(same["Pixels"]) == {"all"} and not set(different) & set(same)
    assert set(results["Deconvolver"]) == {"'A', 'B' and 'C'", "'D'"}
    mask = different["Clean mask"]
    assert "3 \N{MULTIPLICATION SIGN} the largest sidelobe" in mask["'A' and 'C'"]
    assert "2 \N{MULTIPLICATION SIGN} the largest sidelobe" in mask["'B'"]
    assert set(results["Channel of these numbers"]) == {"all"}
    noise = results["Noise of the restored image"]
    assert noise["'A', 'B' and 'D'"] == "that of the residual"
    assert "that of the residual at the restoring beam" in noise["'C'"]
    assert "3 in each" in results["Imaging cycles"]["'A', 'C' and 'D'"]
    assert "5 in each" in results["Imaging cycles"]["'B'"]
    assert parameters == {
        name: {"'A' and 'C'": usual, "'B'": other, "'D'": "not known"}
        for name, usual, other in (
            ("gridder", "'w_projection'", "'anti_alias'"),
            ("cycle_control_params.gain", "0.1", "0.2"),
            ("single_precision_image", "not given", "True"),
            ("beam_models", "not given", "[]"),
        )
    }


def test_runs_that_cannot_be_compared(tmp_path):
    good = _return_dict(tmp_path, "good")
    path = str(tmp_path / "compared.html")

    def message(other, **options):
        with pytest.raises(ValueError) as error:
            compare_runs_report([good, other], ["A", "B"], path=path, **options)
        return str(error.value)

    not_restored = _return_dict(
        tmp_path, "no", without=["SKY_RESTORED", CORRECTED, "SKY_MODEL"]
    )
    assert message(not_restored).startswith(
        "The run 'B' did not keep its restored image and its beam (sky_restored in "
    )
    shifted = _return_dict(tmp_path, "other")
    store = str(tmp_path / "other.img.zarr")
    xds = images_of_a_run()
    for changed, words in (
        (xds.isel(frequency=[1]), "'B' has one channel at 3.1 GHz"),
        (xds.isel(polarization=[0]), "'A' has Stokes I, Q, U and V, 'B' has Stokes I"),
        (
            xds.isel(l=slice(2, None)),
            "'A' has 128 × 128 pixels of 1 arcsec, 'B' has 126",
        ),
        (xds.assign_coords(l=xds["l"] + 0.3 * ARCSEC), "'B' has others"),
    ):
        write_zarr_image_store(changed, store, overwrite=True)
        text = message(shifted)
        assert "must have the same pixels, channels and Stokes planes" in text
        assert words in text
    write_zarr_image_store(
        xds.assign({CORRECTED: np.nan * xds[CORRECTED]}), store, overwrite=True
    )
    for options in ({}, {"known_sky_image": _known_sky(tmp_path)}):
        assert message(shifted, **options).startswith(
            "The run 'B' cannot be compared: "
        )


def test_runs_with_more_noise_are_compared_in_the_same_channels(tmp_path):
    """The same error in all runs: that in the faint channel, half of its peak, counts for
    none, because the true sky is brighter than the noise there in one of them only. The run
    of other data keeps its noise."""
    path = str(tmp_path / "compared.html")
    spectra = {"spectrum": (0.005, 1.0), "spectrum_of_error": (1.0, 1.0)}
    small = 0.1 * ERROR
    runs = {
        "Quiet": _return_dict(tmp_path, "quiet", small, **spectra),
        "Loud": _return_dict(
            tmp_path, "loud", small, **spectra, times_noise=8.0, ps_store="b"
        ),
    }
    known_sky = _known_sky(tmp_path, spectrum=spectra["spectrum"])
    compare_runs_report(list(runs.values()), list(runs), known_sky, path=path)
    errors, text = _errors(html_tables(path)[0]), _page(path)
    assert (
        "(of the 1 of 2 channels whose true sky is brighter than 10 × the noise)"
        in text
    )
    noise = 100.0 * NOISE / primary_beam(np.dot(ERROR_AT, ERROR_AT))
    for name, factor in (("Quiet", 1.0), ("Loud", 8.0)):
        # Of the channel with 1 Jy per beam; half of the peak of the other one is 60 %.
        assert errors["largest error (%)", name][0] == pytest.approx(
            0.3, abs=5 * factor * noise
        )
    of_noise = [errors["rms of F from the noise (%)", name][:4] for name in runs]
    np.testing.assert_allclose(of_noise[1], 8.0 * np.array(of_noise[0]), rtol=0.01)
    assert "2 runs of different data, compared with the true sky" in text
    assert (
        "The runs did not read the same data: processing set deleted.ps.zarr of 'Quiet', b "
        "of 'Loud'. Their images are different for this reason, too."
    ) in text
    assert "Each run has its own noise: their data can differ." in text


def _write_large_run(folder, name, error):
    """What a run returned that kept only the image that is not corrected for the primary
    beam, of 768 by 768 pixels."""
    few = images_of_a_run(1, sources=()).drop_vars([CORRECTED, "POINT_SPREAD_FUNCTION"])
    pixels = np.arange(6 * SIZE)
    offsets = ARCSEC * (pixels - len(pixels) // 2)
    xds = few.isel(l=pixels % SIZE, m=pixels % SIZE)
    xds = xds.assign_coords(l=-offsets, m=offsets).astype(np.float32)
    shape = 0.5 ** (np.add.outer(offsets**2, offsets**2) / (0.5 * WIDTH * ARCSEC) ** 2)
    flux = np.array([1.0 + error, 0.1, -0.05, 0.0])
    level = np.exp(-0.5 * np.add.outer(offsets**2, offsets**2) / (300 * ARCSEC) ** 2)
    xds["PRIMARY_BEAM"][:] = level
    xds["SKY_RESTORED"][0, 0] += np.multiply.outer(flux, shape)
    xds["SKY_MODEL"][(0, 0, slice(None), *(2 * (len(pixels) // 2,)))] = flux
    path = write_zarr_image_store(xds, str(folder / f"{name}.img.zarr"))
    return {
        "report_arguments": {
            "image_store": path,
            "parameters": {"cycle_control_params": {"primary_beam_limit": LIMIT}},
            "fft_backend": "scipy",
            "processing_function_threads": 1,
        },
        "image_statistics": statistics_of(xds),
    }, xds["SKY_RESTORED"].nbytes


def test_memory_does_not_grow_with_the_number_of_runs(tmp_path, monkeypatch):
    """A run is released before the next one is read; only small images of it stay. The
    corrected images are made plane by plane in the thread that reads them: each thread of
    a pool would keep the memory that it needed for this."""
    runs = [_write_large_run(tmp_path, f"run_{k}", 0.01 * k) for k in range(4)]
    dicts, sizes = zip(*runs, strict=True)
    for section in ("_add_summary", "_add_images", "_add_differences"):
        monkeypatch.setattr(module, section, lambda *_: None)
    correct, calls = primary_beam_correction.correct_restored_image, []

    def recorded(restored, *args, **kwargs):
        calls.append((threading.current_thread(), restored.shape))
        return correct(restored, *args, **kwargs)

    monkeypatch.setattr(primary_beam_correction, "correct_restored_image", recorded)

    def most_memory(n_runs):
        names = [f"run {k}" for k in range(n_runs)]
        tracemalloc.start()
        compare_runs_report(dicts[:n_runs], names, path=str(tmp_path / "compared.html"))
        _, most = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return most

    most_memory(2)  # imports the modules
    two, four = most_memory(2), most_memory(4)
    assert set(calls) == {(threading.current_thread(), (1, *2 * (6 * SIZE,)))}
    # Each run has four images of this size, and three more are made for the comparison.
    assert four - two < 2 * 1.5 * sizes[0]


def test_runs_with_other_limits_of_the_primary_beam(tmp_path):
    """The same image down to a primary beam of 0.05 and of 0.2 has the same errors, and one
    noise: the smallest one, although a run holds more in its residual."""
    path = str(tmp_path / "compared.html")
    runs = [
        _return_dict(tmp_path, str(limit), ERROR, limit=limit) for limit in (0.05, 0.2)
    ]
    runs[0]["image_statistics"]["sky_residual"]["mad_sigma"] *= 3.0
    runs[0]["image_statistics"]["sky_residual"]["sensitivity"] *= 3.0
    compare_runs_report(runs, ["A", "B"], _known_sky(tmp_path), path=path)
    errors = _errors(html_tables(path)[0])
    assert {quantity for quantity, _ in errors} == {
        "largest error (%)",
        "largest error / noise",
        "rms of F (%)",
        "rms of F from the noise (%)",
    }
    for quantity, _ in errors:
        assert errors[quantity, "A"] == errors[quantity, "B"]
    level = primary_beam(squared_distance((0, 0)))
    noise = 0.8 * NOISE * np.sqrt(np.mean(level[level >= 0.2] ** -2.0))
    of_noise = [100.0 * noise * np.sqrt(np.mean(1.0 / np.square(SPECTRUM[:2])))]
    np.testing.assert_allclose(
        errors["rms of F from the noise (%)", "A"][:4],
        np.repeat(of_noise, 4),
        rtol=0.01,
    )
    text = _page(path)
    pixels = "all pixels in all channels that every run has"
    assert f"Of {pixels}, with a primary beam of at least 0.2." in text


def test_runs_of_data_without_noise(tmp_path, report_figures):
    """The errors are parts of the peak alone. Two runs with the same image have no
    difference, and Stokes V no error."""
    path = str(tmp_path / "compared.html")
    runs = [
        _return_dict(tmp_path, name, ERROR * [1, 1, 1, 0], times_noise=1e-9)
        for name in "ab"
    ]
    for run in runs:
        run["image_statistics"]["sky_residual"]["sensitivity"] *= 1e6
    compare_runs_report(runs, ["A", "B"], _known_sky(tmp_path), path=path)
    errors, text = _errors(html_tables(path)[0]), _page(path)
    assert {quantity for quantity, _ in errors} == {"largest error (%)", "rms of F (%)"}
    assert "The data have less noise than their weights say" in text
    assert "The largest error is" not in text
    assert "is no peak of the noise" not in report_figures["runs"][2]
    compare_runs_report(runs, ["A", "B"], path=path)
    in_words = "Stokes I no difference; linear polarization no difference; Stokes V no"
    assert in_words in _page(path)


@pytest.mark.parametrize("with_true_sky", [True, False])
def test_a_spot_far_from_the_centre_is_inside_of_the_scales(
    tmp_path, report_figures, drawn, monkeypatch, with_true_sky
):
    """The scale of the colors of a zoom holds its source also where the noise is so much
    larger than in the centre that the scale is made without these pixels."""
    monkeypatch.setattr(known_sky_report, "MAX_BEAMS_IN_IMAGE", 15)
    place, flux = (0, 60), (3.0, 0.3, 0.0, 0.2)
    sources = [(place, flux), ((0, -30), (0.05, 0.0, 0.0, 0.0))]
    runs = [
        _return_dict(tmp_path, name, limit=0.1, sources=sources, spectrum=(1.0, 1.0))
        for name in "ab"
    ]
    known_sky = _known_sky(tmp_path, sources, (1.0, 1.0)) if with_true_sky else None
    path = str(tmp_path / "compared.html")
    compare_runs_report(runs, ["A", "B"], known_sky, path=path)
    names = [name for name in report_figures if name.endswith("_brightest_source")]
    of_images = [name for name in names if name.startswith(("runs", "restored"))]
    assert of_images == [f"{'runs' if with_true_sky else 'restored'}_brightest_source"]
    # The figure of the restored images: the rows are I, or I, the linear polarization, V.
    is_zoom = [figure for figure in drawn if "brightest" in figure.texts[0].get_text()]
    ends = _scales(is_zoom[0], 4 if with_true_sky else 3)[:, 0, 1]
    assert ends[0] == pytest.approx(3.0, rel=0.05)
    if not with_true_sky:
        np.testing.assert_allclose(ends[1:], [300.0, 200.0], rtol=0.1)  # mJy per beam


def test_the_rows_of_the_summaries_are_all_there(tmp_path):
    """What the summary of a run tells of its image stands in the comparison, too."""
    path = str(tmp_path / "compared.html")
    runs = [_return_dict(tmp_path, name) for name in "ab"]
    compare_runs_report(runs, ["A", "B"], path=path)
    quantities = {
        name for table in html_tables(path) if "value" in table for name in table[""]
    }
    assert {
        "Left in the residual",
        "Noise of the residual",
        "Peak of the image",
        "Flux of the model",
        "Dynamic range",
    } <= quantities
