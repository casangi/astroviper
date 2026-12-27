"""The ``report`` of the image_cube_single_field distributed application, on a
small simulated processing set."""

import os
import re

import numpy as np
import pytest
import xarray as xr
from astropy.coordinates import SkyCoord
from xradio.measurement_set import open_processing_set

import astroviper.distributed_applications as distributed_applications
from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
from astroviper.processing_functions.imaging.utils import imaging_dict_to_dataframe
from astroviper.processing_functions.imaging.utils.imaging_dict import Key
from tests.utils.imaging_runs import (
    ARCSEC,
    FIELD_CENTRE,
    N_ANTENNA,
    NOISE,
    SIZE,
    WIDTH,
    images_of_a_run,
    in_jansky,
    squared_distance,
)
from tests.utils.reports import RecordedReport, html_tables

CYCLE_CONTROL_PARAMS = {
    "max_iter": 40,
    "max_cycles": 3,
    "threshold": 0.0,
    "gain": 0.1,
    "psf_sidelobe_factor": 1.5,
    "max_iter_per_cycle": 15,
    "min_psf_fraction": 0.05,
    "max_psf_fraction": 0.8,
    "primary_beam_limit": 0.2,
}


def _image(processing_set, image_store, n_channels=2, **kwargs):
    ps_xdt = open_processing_set(processing_set)
    arguments = {
        "ps_store": processing_set,
        "image_store": image_store,
        "image_params": {
            "image_size": [64, 64],
            "cell_size": np.array([-8.0, 8.0]) * ARCSEC,
            "phase_direction": FIELD_CENTRE,
            "frequency_coords": ps_xdt.xr_ps.get_freq_axis().values[:n_channels],
            "polarization_coords": ["I", "Q"],
            "time_coords": [0],
            "fft_padding": 1.2,
        },
        "instrument_polarization_basis": "linear",
        "imaging_weights_params": {"weighting": "natural"},
        "cycle_control_params": CYCLE_CONTROL_PARAMS,
        "image_data_variables_keep": [
            "sky_residual",
            "sky_model",
            "point_spread_function",
            "primary_beam",
        ],
        "processing_set_data_group_name": "base",
        "single_precision_image": False,
        "restore": True,
        "restoration_output": "both",
        "n_mapping_parallelism": {"frequency": 2},
        "overwrite": True,
        **kwargs,
    }
    return distributed_applications.imaging.image_cube_single_field(**arguments)


def _text(path):
    with open(path, encoding="utf-8") as file:
        return file.read()


def _write_known_sky(path, n_pixels, flux):
    """``flux`` Jy at the place of the point source, in the cells of the images."""
    from xradio.image import make_empty_sky_image

    from astroviper.utils.io.image_store import write_zarr_image_store

    known = make_empty_sky_image(
        phase_center=FIELD_CENTRE,
        image_size=[n_pixels, n_pixels],
        cell_size=np.array([-8.0, 8.0]) * ARCSEC,
        frequency_coords=[3e9],
        pol_coords=["I"],
        time_coords=[0.0],
        direction_reference="fk5",
        do_sky_coords=False,
    )
    sky = np.zeros((1, 1, 1, n_pixels, n_pixels))
    sky[..., n_pixels // 2, n_pixels // 2] = flux
    known["SKY"] = (("time", "frequency", "polarization", "l", "m"), sky)
    return write_zarr_image_store(known, str(path), overwrite=True)


def _peaks(path):
    """The peaks of Stokes I in the first table of the comparison: the true sky with the
    beam and the restored image, in Jy/beam."""
    table = next(
        table
        for table in html_tables(path)
        if any(name.startswith("peak of the true sky") for name in table)
    )
    # The known sky has no Stokes Q.
    assert table["plane"] == ["I"]
    names = [name for name in table if name.startswith("peak of the")]
    return [float(table[name][0]) * in_jansky(name) for name in names]


def test_html_report_of_a_monitored_single_task_run(
    processing_set, tmp_path, report_figures
):
    """One map task: the monitor's series reach the timing frame without a
    reduce node; the report has every section, the results first, and the residual
    statistics hold the final entropy and the noise of the weights."""
    pytest.importorskip("psutil")
    image_store = str(tmp_path / "cube.img.zarr")
    result = _image(
        processing_set,
        image_store,
        n_mapping_parallelism={"frequency": 1},
        monitor_resources_seconds=0.02,
        report="html",
    )
    assert result["report"] == str(tmp_path / "cube.img_report.html")
    text = _text(result["report"])
    title = "Image of field_0: 2 channels at 3 and 3.4 GHz"
    assert f"<h1>{title}</h1>" in text and f"<title>{title}</title>" in text
    subtitle = "image_cube_single_field. Image store cube.img.zarr, report made "
    assert f'<p class="subtitle">{subtitle}' in text
    headings = re.findall(r"<h[23][^>]*>(.*?)</h[23]>", text)
    assert headings == [
        "Summary",
        "Images",
        "The brightest sources",
        "Quality of the images",
        "Noise",
        "Point spread function",
        "Beams",
        "uv grid",
        "Statistics of the images",
        "Convergence",
        "Clean mask",
        "How it was run",
        "Parameters",
        "Kernels",
        "Input",
        "Processing",
        "Task stream",
        "Task times",
        "Resources",
        "The numbers",
        "Output image dataset",
        "This report",
    ]
    assert "The reference implementation of every kernel ran." in text
    assert re.search(r">cycle_control_params</th><th[^>]*>max_iter</th>", text)
    assert "the anti_alias gridder with the gridding kernel" in text
    assert "w term</th>" in text and "not corrected" in text
    assert "The fitted beam is" in text and "pixels wide" in text
    assert "samples lies on the uv grid" in text or "lie beyond the uv grid" in text
    assert "The first residual, which is the dirty image" in text
    assert "of the record refer to the axis m" not in text  # no beam models
    assert "Making this report took" in text
    # the return dict and the stores
    assert "ps_xdt.xr_ps.summary()" in text and "The data groups (the run" in text
    assert "The centre field" in text and "arcsec from it." in text  # in two frames
    assert "The node task timing frame" in text
    assert "was restored with the Gaussian that was fitted to its point spread" in text
    assert "<summary>The record of every plane</summary>" in text
    assert "as print_imaging_dict prints it" in text
    assert "All statistics of the model" in text and "sensitivity" in text
    assert "The data groups of the image dataset" in text
    assert "coordinate_system_info" in text and "SKY_RESIDUAL" in text
    assert "XRADIO schema" in text and "Schema version" in text
    assert "parallelism p" in text and "compute resources" in text
    assert "grouped by phase" in text and "(outside the phases)" in text
    assert "PREPARATION (once per chunk)" in text
    assert "Each channel was restored with the Gaussian that was fitted" in text
    # One task has no distribution of its time; the counters of the I/O exist on Linux
    # only. What belongs to a channel is a table for two channels.
    frame = result["timing_node_tasks"]
    io = "read_chars" in frame and bool(frame["read_chars"].notna().any())
    assert list(report_figures) == [
        "summary",
        "images_channel_0",
        "images_channel_1",
        "primary_beam",
        "sources_from_1",
        "residual_against_noise",
        "point_spread_function",
        "uv_coverage",
        "imaging_cycles_channel_0",
        "imaging_cycles_channel_1",
        "task_stream",
        "task_steps",
        *(
            f"{name}_{quantity}"
            for name in ("all_tasks", "worker_slots", "single_tasks")
            for quantity in ("cpu", "memory", "io")[: 2 + io]
        ),
    ]
    assert text.count("data:image/png;base64,") == len(report_figures)
    figures = tmp_path / "cube.img_report_files" / "figures"
    assert sorted(file.name for file in figures.iterdir()) == [
        f"{number:02d}_{name}.png" for number, name in enumerate(report_figures, 1)
    ]

    # The summary tells in words what was done.
    (summary, *_) = html_tables(result["report"])
    summary = dict(zip(summary["quantity"], summary["value"], strict=True))
    record = imaging_dict_to_dataframe(result["deconvolution"])
    total = int(record["iter_total"].sum())
    assert summary["Telescope"] == f"VLA, {N_ANTENNA} antennas"
    assert (
        summary["Planes of the image"] == "2 channels at 3 and 3.4 GHz; Stokes I and Q"
    )
    assert summary["Deconvolver"] == "Högbom CLEAN (hogbom)"
    assert summary["Clean mask"] == "none: where the primary beam is at least 0.2"
    assert summary["Imaging cycles"] == "3 in each of the 2 channels, 6 in all"
    assert summary["Iterations"].endswith(f"; together {total}, of all channels")

    assert "cpu_percent" in result["timing_node_tasks"]
    assert len(result["timing_node_tasks"]) == 1
    timing = result["timing_distributed_application"]
    assert timing["T_total"] == pytest.approx(
        timing["application_end_unixtime"] - timing["application_start_unixtime"]
    )
    residual = result["image_statistics"]["sky_residual"]
    assert residual["entropy"].dims == ("time", "frequency", "polarization")
    # I and Q are half of the sum and of the difference of XX and YY.
    (ms_xdt,) = open_processing_set(processing_set).values()
    weight = ms_xdt["WEIGHT"].sum(("time", "baseline_id"), dtype=np.float64)
    noise = 0.5 * np.sqrt((1.0 / weight).sum("polarization")).values[:2]
    np.testing.assert_allclose(
        residual["sensitivity"].values[0], np.stack([noise, noise], axis=1), rtol=1e-6
    )
    # the report keeps the beam fit with the point spread function
    assert "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION" in xr.open_zarr(image_store)
    for codes, n_cycles in zip(
        record["model_update_stop_code"], record["n_cycles"], strict=True
    ):
        assert len(codes) == n_cycles  # one code per model update


def test_report_of_a_cube_of_many_channels(processing_set, tmp_path, report_figures):
    """More channels than pictures: the channel with the most flux, the values that are
    farthest from 0 over the channels, and curves against the frequency. The model is not
    kept."""
    image_store = str(tmp_path / "cube.img.zarr")
    result = _image(
        processing_set,
        image_store,
        n_channels=6,
        image_data_variables_keep=["sky_residual", "primary_beam"],
        restoring_beam=[250 * ARCSEC, 250 * ARCSEC, 0.0],
        report="html",
    )
    names = list(report_figures)
    assert names[: names.index("task_stream")] == [
        "summary",
        "images_channel_0",
        "largest_value_over_the_channels",
        "primary_beam",
        "sources_from_1",
        "spectra_of_the_sources",
        "residual_against_noise",
        "beams_of_the_channels",
        "uv_coverage",
        "statistics_of_the_residual",
        "statistics_of_the_restored",
        "statistics_of_the_restored_primary_beam_corrected",
        "deconvolution_of_the_channels",
        "imaging_cycles",
    ]
    assert "The run did not keep the model (sky_model)." in _text(result["report"])
    assert "in 6 channels, with its sign" in " ".join(
        report_figures["largest_value_over_the_channels"][1].split()
    )


def test_no_report(processing_set, tmp_path):
    result = _image(processing_set, str(tmp_path / "cube.img.zarr"))
    assert result["report"] is None
    assert not {"entropy", "sensitivity"} & set(
        result["image_statistics"]["sky_residual"]
    )
    assert not (tmp_path / "cube.img_report_files").exists()


def test_notebook_report_and_a_failing_report(processing_set, tmp_path, monkeypatch):
    import IPython.display

    import astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report as module
    from astroviper.distributed_applications.imaging.image_cube_single_field import (
        make_report,
    )

    shown = []
    monkeypatch.setattr(IPython.display, "display", shown.append)
    result = _image(
        processing_set,
        str(tmp_path / "cube.img.zarr"),
        report="notebook",
        report_known_sky_image=_write_known_sky(tmp_path / "sky.img.zarr", 64, 1.0),
    )
    assert result["report"] is None
    assert len(shown) == 1 and "Convergence</h2>" in shown[0].data
    assert "Comparison with the true sky</h2>" in shown[0].data

    def failing(*args, **kwargs):
        raise RuntimeError("no report")

    monkeypatch.setattr(module, "image_cube_single_field_report", failing)
    result = _image(processing_set, str(tmp_path / "again.img.zarr"), report="html")
    assert result["report"] is None  # logged; the run's results are intact
    assert not result["deconvolution"] == {}
    assert not os.path.exists(tmp_path / "again.img_report.html")
    with pytest.raises(RuntimeError, match="no report"):  # a direct call raises
        make_report(result)


def test_pdf_report_of_fits_output(processing_set, tmp_path, report_figures):
    """FITS output: the images of the run and the comparison with the known sky read the
    FITS files of the run, and the beams of the comparison the table in that of the
    restored image."""
    result = _image(
        processing_set,
        str(tmp_path / "cube.img.fits"),
        io_engine="chunk",
        output_image_format="fits",
        image_data_variables_keep=["sky_residual", "sky_model", "primary_beam"],
        report="pdf",
        report_known_sky_image=_write_known_sky(tmp_path / "sky.img.zarr", 64, 1.0),
    )
    assert result["report"] == str(tmp_path / "cube.img.fits_report.pdf")
    with open(result["report"], "rb") as file:
        assert file.read(4) == b"%PDF"
    figures = tmp_path / "cube.img.fits_report_files" / "figures"
    for name in ("01_summary", "02_true_sky_comparison"):
        assert (figures / f"{name}.png").exists()


def test_report_of_a_run_with_a_restoring_beam(processing_set, tmp_path):
    """A 250" circle contains the PSF beam of channel 1 (213" x 189") but not
    that of channel 0 (290" x 106"): the restored image is labelled with it in
    every plane, and the report names channel 0 with the growth the circle
    would need, the ratio of the major axes. The report keeps the PSF beams
    for it, although the point spread function is not kept."""
    import html

    image_store = str(tmp_path / "cube.img.zarr")
    restoring_beam = [250 * ARCSEC, 250 * ARCSEC, 0.0]
    result = _image(
        processing_set,
        image_store,
        image_data_variables_keep=["sky_residual", "sky_model", "primary_beam"],
        restoring_beam=restoring_beam,
        report="html",
    )
    stored = xr.open_zarr(image_store)
    assert (
        stored.attrs["data_groups"]["restored"]["beam_fit_params_sky"]
        == "BEAM_FIT_PARAMS_SKY_RESTORED"
    )
    restored_beam = stored["BEAM_FIT_PARAMS_SKY_RESTORED"].values
    np.testing.assert_array_equal(
        restored_beam, np.broadcast_to(restoring_beam, restored_beam.shape)
    )
    psf_major = stored["BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"].values[0, :, 0, 0]
    assert psf_major[0] > restoring_beam[0] > psf_major[1]
    text = html.unescape(_text(result["report"])).replace("\N{NO-BREAK SPACE}", " ")
    assert "the beam that was given to the run: 250 arcsec, round." in text
    assert text.count("<td>not contained</td>") == 1
    assert f">{psf_major[0] / restoring_beam[0]:.10g}</td>" in text


def test_report_after_the_run(processing_set, tmp_path):
    """make_report makes the report of a finished run made without one from
    its return dict alone, here through pickle as in another session; what
    the run did not write or record is left out with a note."""
    import pickle
    from inspect import signature

    from astroviper.distributed_applications.imaging.image_cube_single_field import (
        make_report,
    )
    from astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report import (
        image_cube_single_field_report,
    )

    image_store = str(tmp_path / "dirty.img.zarr")
    result = _image(
        processing_set,
        image_store,
        cycle_control_params={**CYCLE_CONTROL_PARAMS, "max_iter": 0, "max_cycles": 0},
        image_data_variables_keep=["sky_residual"],
        restore=False,
        restoration_output="apparent",
    )
    assert result["report"] is None
    # the arguments of the report function but those make_report passes itself, here or
    # for a mosaic
    assert set(result["report_arguments"]) == set(
        signature(image_cube_single_field_report).parameters
    ) - {"return_dict", "report", "application_name", "figure_formats"}
    copied = pickle.loads(pickle.dumps(result))
    path = make_report(copied)
    assert copied.keys() == result.keys() and copied["report"] is None  # not modified
    assert path == str(tmp_path / "dirty.img_report.html")
    text = _text(path)
    assert "The parameters that the call set" in text
    assert "The samples beyond the uv grid were not counted" in text
    assert "The point spread function was not kept" in text
    assert "No restoring beam was written: that needs restore=True" in text
    assert "restored image (that needs restore=True) and the model (sky_model)" in text
    assert "The primary beam was not kept (primary_beam)." in text
    assert "The noise that the weights give was not recorded" in text
    # the stop test of the dirty image is recorded; the entropy only with a report
    assert "why it ended" in text
    assert "The entropy of the final residual is left out" in text
    assert "All statistics of the residual" in text


def test_unknown_report_format_is_refused(processing_set, tmp_path):
    with pytest.raises(AssertionError):  # the param.json schema
        _image(processing_set, str(tmp_path / "cube.img.zarr"), report="docx")
    assert not (tmp_path / "cube.img.zarr").exists()


def _beam_store(tmp_path, output_image_format, psf_beams, restoring_beam):
    """An image store with the PSF fits ``psf_beams`` (one per channel, equal
    in Stokes I and Q) and ``restoring_beam`` in every plane, as a run writes
    them; returns the store and its kept variables. A ``restoring_beam`` for each plane
    is none that was given to the run."""
    from xradio.image import make_empty_sky_image

    from astroviper.utils.io.chunk_io import create_empty_fits_images, write_fits
    from astroviper.utils.io.image_store import (
        imaging_data_variables_and_dims_double_precision,
        write_zarr_image_store,
    )

    n_chan = len(psf_beams)
    img_xds = make_empty_sky_image(
        phase_center=FIELD_CENTRE,
        image_size=[8, 8],
        cell_size=np.array([-1.0, 1.0]) * ARCSEC,
        frequency_coords=1e11 + 1e7 * np.arange(n_chan),
        pol_coords=["I", "Q"],
        time_coords=[60000.0],
        do_sky_coords=False,
    )
    image_dims = ["time", "frequency", "polarization", "l", "m"]
    beam_dims = ["time", "frequency", "polarization", "beam_params_label"]
    psf = np.repeat(np.asarray(psf_beams)[None, :, None], 2, axis=2)
    img_xds = img_xds.assign(
        SKY_RESIDUAL=(image_dims, np.zeros((1, n_chan, 2, 8, 8))),
        SKY_RESTORED=(image_dims, np.zeros((1, n_chan, 2, 8, 8))),
        BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION=(beam_dims, psf),
        BEAM_FIT_PARAMS_SKY_RESTORED=(
            beam_dims,
            np.broadcast_to(restoring_beam, psf.shape).copy(),
        ),
    )
    keep = [
        "sky_residual",
        "sky_restored",
        "beam_fit_params_point_spread_function",
        "beam_fit_params_sky_restored",
    ]
    if output_image_format == "zarr":
        return write_zarr_image_store(img_xds, str(tmp_path / "cube.img.zarr")), keep
    store = str(tmp_path / "cube.img.fits")
    create_empty_fits_images(
        store,
        img_xds,
        keep,
        data_variable_definitions=imaging_data_variables_and_dims_double_precision,
        restoring_beam=restoring_beam if np.ndim(restoring_beam) == 1 else None,
    )
    write_fits(store, keep, {"frequency": {"slice": slice(0, n_chan)}}, img_xds)
    return store, keep


def _beams_section(tmp_path, img_xds, restoring_beam):
    """The text of the section on the beams of some images."""
    import html

    from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
        add_beams,
    )
    from astroviper.distributed_applications.imaging.reports_generation.run_images import (
        RunImages,
    )
    from astroviper.distributed_applications.reports.report import Report

    path = str(tmp_path / "section.html")
    with Report("beams", "html", path) as document:
        add_beams(document, RunImages(img_xds, primary_beam_limit=0.2), restoring_beam)
    return html.unescape(_text(path)).replace("\N{NO-BREAK SPACE}", " ")


def _open(store, output_image_format, available, planes_without_fit=None):
    from astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report import (
        _open_images,
    )

    return _open_images(store, output_image_format, available, planes_without_fit)


@pytest.mark.parametrize("output_image_format", ["zarr", "fits"])
def test_beams_section(tmp_path, output_image_format):
    """The restoring beam, the ratios of its axes to those of the PSF fits, and
    the channels whose residual was left uncorrected: one without a fit, and
    one whose 2" x 1" beam the 1.5" circle does not contain (it would have to
    grow by 2 / 1.5)."""
    psf_beams = np.array(
        [[1.2, 1.0, 0.3], [np.nan, np.nan, np.nan], [2.0, 1.0, 0.0], [1.4, 1.1, 1.0]]
    )
    psf_beams[:, :2] *= ARCSEC
    target = [1.5 * ARCSEC, 1.5 * ARCSEC, 0.0]
    store, keep = _beam_store(tmp_path, output_image_format, psf_beams, target)
    text = _beams_section(
        tmp_path, _open(store, output_image_format, set(keep)), target
    )
    assert ">Beams</h3>" in text
    assert "with the beam that was given to the run: 1.5 arcsec, round." in text
    assert "0.7500 to 1.2500 times the major axes" in text
    assert "1.3636 to 1.5000 times the minor axes" in text
    assert text.count("data:image/png;base64,") == 1
    assert text.count("<td>no fit</td>") == 1
    assert text.count("<td>not contained</td>") == 1
    # FITS output holds the PSF beams as float32 radians.
    major = 2.0 * ARCSEC
    if output_image_format == "fits":
        major = float(np.float32(major))
    assert f">{major / (1.5 * ARCSEC):.10g}</td>" in text


def test_beams_section_without_uncorrected_channels(tmp_path):
    psf_beams = np.array([[1.2, 1.0, 0.3], [1.4, 1.1, 1.0]])
    psf_beams[:, :2] *= ARCSEC
    target = [2 * ARCSEC, 2 * ARCSEC, 0]
    img_xds = _open(*_beam_store(tmp_path, "zarr", psf_beams, target), None)
    text = _beams_section(tmp_path, img_xds, target)
    assert "It contains the fitted beam of every channel." in text
    assert text.count("<table") == 1  # the fits; two channels need no figure
    assert "data:image/png;base64," not in text
    # without the PSF fits only the restoring beam is told
    img_xds = img_xds.drop_vars("BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION")
    text = _beams_section(tmp_path, img_xds, target)
    assert "given to the run: 2 arcsec, round." in text and "<table" not in text
    assert "The beam fits of the point spread function were not kept" in text


@pytest.mark.parametrize("n_channels", [1, 3])
def test_beams_section_without_a_restoring_beam(tmp_path, n_channels):
    """Without a restoring beam the restored beams are the PSF fits, the null
    fit of a flagged channel among them: no restoring beam, nothing drawn. Those of one
    channel are all equal, as a given beam would be."""
    psf_beams = np.array([[1.2, 1.0, 0.3], [0.0, 0.0, 0.0], [1.4, 1.1, 1.0]])
    psf_beams = psf_beams[:n_channels] * [ARCSEC, ARCSEC, 1.0]
    psf = np.repeat(psf_beams[None, :, None], 2, axis=2)
    img_xds = _open(*_beam_store(tmp_path, "zarr", psf_beams, psf), None)
    text = _beams_section(tmp_path, img_xds, None)
    assert "Each channel was restored with the Gaussian that was fitted to its" in text
    assert "given to the run" not in text
    assert "data:image/png;base64," not in text
    # the row of a channel without a fit has no beam
    assert text.count('<td class="number"></td>') == (3 if n_channels == 3 else 0)


def test_beams_section_of_fits_output_without_the_kept_variables(tmp_path):
    """The beams of the restored image are those of its FITS file, in the header or in the
    BEAMS table; the PSF beams of the other tables are found only with the kept
    variables."""
    psf_beams = np.array([[1.2, 1.0, 0.3], [1.4, 1.1, 1.0]])
    psf_beams[:, :2] *= ARCSEC
    target = [2 * ARCSEC, 2 * ARCSEC, 0]
    store, _ = _beam_store(tmp_path, "fits", psf_beams, target)
    img_xds = _open(store, "fits", {"sky_residual", "sky_restored"})  # the files
    text = _beams_section(tmp_path, img_xds, target)
    assert "given to the run: 2 arcsec, round." in text
    assert "or no FITS file holds them" in text
    text = _beams_section(tmp_path, _open(store, "fits", {"sky_residual"}), target)
    assert "No restoring beam was written: that needs restore=True" in text

    each = np.repeat(psf_beams[None, :, None], 2, axis=2)
    (tmp_path / "each").mkdir()
    store, _ = _beam_store(tmp_path / "each", "fits", psf_beams, each)
    img_xds = _open(store, "fits", {"sky_residual", "sky_restored"})
    beams = img_xds["BEAM_FIT_PARAMS_SKY_RESTORED"]
    beams = beams.transpose("time", "frequency", "polarization", "beam_params_label")
    np.testing.assert_allclose(beams.values, each, rtol=1e-7)
    text = _beams_section(tmp_path, img_xds, None)
    assert "Each channel was restored with the Gaussian that was fitted to its" in text


def test_beams_section_of_fits_output_with_filled_rows(tmp_path):
    """Once the run has filled the BEAMS rows of a channel without a fit, the
    report knows the channel from the planes the fill returned."""
    from astroviper.utils.io.chunk_io.fits_blocks import (
        fill_fits_beams_without_fit,
    )

    psf_beams = np.array([[1.2, 1.0, 0.3], [np.nan, np.nan, np.nan], [1.4, 1.1, 1.0]])
    psf_beams[:, :2] *= ARCSEC
    target = [2 * ARCSEC, 2 * ARCSEC, 0.0]
    store, keep = _beam_store(tmp_path, "fits", psf_beams, target)
    planes_without_fit = fill_fits_beams_without_fit(store, keep)
    np.testing.assert_array_equal(
        planes_without_fit["sky_residual"],
        [[False, False], [True, True], [False, False]],
    )
    img_xds = _open(store, "fits", set(keep), planes_without_fit)
    text = _beams_section(tmp_path, img_xds, target)
    assert text.count("<td>no fit</td>") == 1
    # The filled rows alone hold a fit.
    text = _beams_section(tmp_path, _open(store, "fits", set(keep)), target)
    assert "<td>no fit</td>" not in text


def test_beams_section_after_a_skipped_first_task(tmp_path):
    """The channels of a skipped task keep the store's NaN: the restoring beam
    comes from the first plane that holds it, those channels have no fit."""
    psf_beams = np.array([[1.2, 1.0, 0.3], [2.0, 1.0, 0.0], [1.4, 1.1, 1.0]])
    psf_beams[:, :2] *= ARCSEC
    target = [1.5 * ARCSEC, 1.5 * ARCSEC, 0.0]
    img_xds = _open(*_beam_store(tmp_path, "zarr", psf_beams, target), None).load()
    for name in (
        "BEAM_FIT_PARAMS_SKY_RESTORED",
        "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
    ):
        img_xds[name][:, 0] = np.nan
    text = _beams_section(tmp_path, img_xds, target)
    assert "given to the run: 1.5 arcsec, round." in text
    assert text.count("<td>no fit</td>") == 1
    assert text.count("<td>not contained</td>") == 1


@pytest.mark.parametrize("part_of_the_pixels", [0.25, 0.6])
@pytest.mark.parametrize(
    "is_recorded, without", [(True, ()), (False, ()), (False, ("SKY_RESIDUAL",))]
)
def test_noise_where_the_beams_reach(
    tmp_path, part_of_the_pixels, is_recorded, without
):
    """The images of a run with beam models have noise only where a beam reaches. The report
    tells this noise and that of the restored image. If the run recorded the statistics of all
    pixels, it is measured in the residual, or else the report says what the number is. What
    lies outside, as an error of the primary beam in Stokes Q, is not the largest residual."""
    from astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report import (
        open_run,
    )
    from astroviper.processing_functions.image_analysis.plane_statistics import (
        calculate_plane_statistics,
    )
    from astroviper.utils.io.image_store import write_zarr_image_store

    limit = 0.05
    xds = images_of_a_run(1, sources=())
    beams = {"fft_backend": "scipy", "processing_function_threads": 1}
    beams["restoring_beam"] = [1.5 * WIDTH * ARCSEC, 1.5 * WIDTH * ARCSEC, 0.0]

    def opened(name, img_xds, **return_dict):
        path = write_zarr_image_store(img_xds, str(tmp_path / f"{name}.img.zarr"))
        run = open_run(return_dict, path, **beams)
        return run, dict(run.rows()["Result"])

    # The same noise at all pixels.
    everywhere, _ = opened("everywhere", xds, image_statistics={})
    radius = SIZE * np.sqrt(part_of_the_pixels / np.pi)
    level = limit ** (squared_distance((0, 0)) / radius**2)
    assert np.mean(level >= limit) == pytest.approx(part_of_the_pixels, rel=0.01)
    xds["PRIMARY_BEAM"].values[:] = level
    residual = xds["SKY_RESIDUAL"].values
    residual[..., level < 0.5 * limit] = 0.0
    outside = np.unravel_index(np.abs(level - 0.8 * limit).argmin(), level.shape)
    residual[0, 0, 1][outside] = 50.0 * NOISE
    if is_recorded:
        xds["PRIMARY_BEAM"].attrs["method"] = "weight_matrix"
        xds.attrs["data_groups"] = {"residual": {"primary_beam": "PRIMARY_BEAM"}}
    run, rows = opened(
        "ends",
        xds.drop_vars(without),
        image_statistics=calculate_plane_statistics(xds, primary_beam_limit=limit),
        measurement_equation={"primary_beam_limit": limit},
    )
    of_residual = rows["Noise of the residual"]
    if without:
        assert of_residual.endswith("of all pixels, also of those that no beam reaches")
        assert run.images.noise_of_residual(0, ["I"]) < 0.8 * NOISE
        assert "in the whole image" in rows["Largest residual"]
        return
    where = "where the primary beam is at least 0.05"
    assert of_residual.endswith(f" \N{MICRO SIGN}Jy per beam, {where}")
    for index, label in enumerate("IQUV"):
        noise = run.images.noise_of_residual(0, [label])
        assert noise == pytest.approx(NOISE, rel=0.05)
        restored = everywhere.images.restored_noise.residual(0, index)[level >= limit]
        expected = 1.4826 * np.median(np.abs(restored - np.median(restored)))
        assert 0.1 * NOISE < expected < 0.9 * NOISE
        assert run.images.noise_of_restored(0, [label]) == pytest.approx(
            expected, rel=0.02
        )
    values, times_noise = rows["Largest residual"].split(f" {where}: ")
    assert max(map(float, re.findall(r"[\d.]+", times_noise))) < 5.0
    largest = run.images.largest_residual(run.statistics["sky_residual"]["peak"])
    assert level[largest.pixel] >= limit and largest.times_noise < 5.0


def _fast_is_built():
    """Whether every ``fast`` implementation is built here (not on macOS, whose
    builds and wheels have no fast modules)."""
    from astroviper._kernels import check

    try:
        check("fast")
    except ImportError:
        return False
    return True


@pytest.mark.parametrize(
    "selection",
    [
        "ref",
        pytest.param(
            "fast",
            marks=pytest.mark.skipif(
                not _fast_is_built(), reason="the fast kernels are not built"
            ),
        ),
    ],
)
def test_report_of_a_run_that_leaves_samples_off_the_uv_grid(
    processing_set, tmp_path, selection
):
    """At 120" cells the longest baselines lie beyond the uv grid: the run
    warns, the timing rows count them and the report gives their share; a
    kernels selection is traced into the report files, and the report counts
    the paths of the calls. The images are those of the same run without a
    report."""
    import html

    from astroviper.distributed_applications.reports.report import captured

    keep = ["sky_residual", "sky_model", "point_spread_function", "primary_beam"]
    image_params = {
        "image_size": [32, 32],
        "cell_size": np.array([-120.0, 120.0]) * ARCSEC,
        "phase_direction": FIELD_CENTRE,
        "frequency_coords": [3e9, 3.4e9],
        "polarization_coords": ["I", "Q"],
        "time_coords": [0],
        "fft_padding": 1.2,
    }
    result, logged = captured(
        _image,
        processing_set,
        str(tmp_path / "coarse.img.zarr"),
        image_params=image_params,
        image_data_variables_keep=keep,
        kernels=selection,
        report="html",
    )
    frame = result["timing_node_tasks"]
    outside = int(frame["uv_grid_samples_outside"].sum())
    samples = int(frame["uv_grid_samples"].sum())
    assert 0 < outside < samples
    assert frame["uv_grid_uv_max"].max() > 0
    assert "lie beyond the uv grid" in logged
    text = html.unescape(_text(result["report"]))
    assert f"{outside:,} of {samples:,} samples" in text
    assert "lie beyond the uv grid" in text and "keeps them all" in text
    trace = tmp_path / "coarse.img_report_files" / "kernels_trace"
    assert any(trace.glob("kernels-*.jsonl"))
    assert "The kernel calls of the run, from the kernel trace" in text
    assert f"<td>{selection}</td>" in text  # the selection table
    # the report and the trace change no image
    plain = _image(
        processing_set,
        str(tmp_path / "plain.img.zarr"),
        image_params=image_params,
        image_data_variables_keep=keep,
        kernels=selection,
    )
    assert "uv_grid_samples" not in plain["timing_node_tasks"]
    reported = xr.open_zarr(tmp_path / "coarse.img.zarr")
    unreported = xr.open_zarr(tmp_path / "plain.img.zarr")
    for name in ("SKY_RESIDUAL", "SKY_MODEL", "POINT_SPREAD_FUNCTION"):
        np.testing.assert_array_equal(reported[name].values, unreported[name].values)


def test_report_of_a_dft_run_names_the_dft(processing_set, tmp_path):
    """The direct Fourier transform's steps are named as such in the node task
    timing, and the report says that it images every sample."""
    import html

    result = _image(
        processing_set,
        str(tmp_path / "dft.img.zarr"),
        image_data_variables_keep=[
            "sky_residual",
            "sky_model",
            "point_spread_function",
        ],
        gridder="direct_fourier_transform",
        report="html",
    )
    text = html.unescape(_text(result["report"]))
    assert "DFT image (vis->image)" in text and "DFT of the uv sampling (PSF)" in text
    assert "vis grid (vis->image)" not in text
    assert "The direct Fourier transform images every sample" in text
    assert "the direct Fourier transform (gridder 'direct_fourier_transform')" in text
    assert "uv_grid_samples" not in result["timing_node_tasks"]


def test_report_of_a_w_projection_run(processing_set, tmp_path):
    """The steps of the w-projection gridder are named after the images it makes,
    the w term is applied, and the samples beyond the uv grid are counted."""
    import html

    result = _image(
        processing_set,
        str(tmp_path / "w_projection.img.zarr"),
        gridder="w_projection",
        report="html",
    )
    text = html.unescape(_text(result["report"]))
    assert "image of the uv sampling (PSF)" in text and "predict (model->vis)" in text
    assert "vis grid (vis->image)" not in text and "DFT image" not in text
    assert "the w_projection gridder with the gridding kernel" in text
    assert "applied, to the error of the gridding kernel" in text
    assert "uv_grid_samples" in result["timing_node_tasks"]


def test_report_of_a_run_with_beam_models(processing_set, tmp_path):
    """The report tells how the model visibilities were made and what was assumed. The
    image is in FK5 and the data are in ICRS, which differ by 0.03 arcsec here."""
    import html

    center = SkyCoord(*FIELD_CENTRE, unit="rad", frame="icrs").fk5
    result = _image(
        processing_set,
        str(tmp_path / "beam_models.img.zarr"),
        image_params={
            "image_size": [64, 64],
            "cell_size": np.array([-8.0, 8.0]) * ARCSEC,
            "phase_direction": np.array([center.ra.rad, center.dec.rad]),
            "direction_reference": "fk5",
            "frequency_coords": [3e9, 3.4e9],
            "polarization_coords": ["I", "Q"],
            "time_coords": [0],
            "fft_padding": 1.2,
        },
        gridder="aw_projection",
        beam_models=[airy_disk_model("vla_nvss")],
        pointing="phase_center",
        cycle_control_params={**CYCLE_CONTROL_PARAMS, "max_cycles": 1},
        image_data_variables_keep=["sky_residual"],
        restore=False,
        restoration_output="apparent",
        report="html",
    )
    text = html.unescape(_text(result["report"]))
    assert "the aw_projection gridder which gives the data the mean round" in text
    axes = (
        "Q and U of the record of the deconvolution refer to the axis m of the image, "
        "those of the images and of their statistics to north at each pixel."
    )
    assert text.count(axes) == 1
    assert "direct sum over the pixels of the sky model, through the beam" in text
    assert "lists 1 point source in each channel (median 1), at most 100" in text
    tables = html_tables(result["report"])
    beams = next(table for table in tables if "known out to (arcmin)" in table)
    # An Airy disk has no limit; its radii are those at the highest frequency.
    assert beams["known out to (arcmin)"] == ["without a limit"]
    ((model,),) = [result["measurement_equation"]["beam_models"]]
    used = np.rad2deg(model["largest_used_rad_1GHz"]) * 60 / 3.4
    assert float(beams["used out to (arcmin)"][0]) == pytest.approx(used, rel=0.005)
    assumed = next(
        t for t in tables if "Largest phase of the w term" in t[next(iter(t))]
    )
    assumed = dict(zip(*assumed.values(), strict=True))
    assert not any("_" in name for name in assumed)
    assert (
        assumed["Effects of measured data that the model visibilities have"] == "none"
    )
    assert assumed["Primary beam"].startswith("smallest noise of Stokes I")
    (summary, *_) = html_tables(result["report"])
    summary = dict(zip(summary["quantity"], summary["value"], strict=True))
    assert (
        "for each baseline and pixel in the prediction; its largest phase is"
        in (summary["w term"])
    )
    assert "one beam model for all antennas (airy, 24.5 m)" in summary["Primary beam"]
    for effect in ("Squint", "Off-axis leakage", "Beam rotation"):
        assert summary[effect] == "not in the beam model"
    assert summary["Pointing of the antennas"].startswith("not corrected")
    assert summary["Mean over an integration"].startswith("not corrected. In ")
    assert "No run corrects Faraday rotation" in text
    # The noise that the weights give comes from the record, which knows the beams.
    assert "sensitivity" not in result["image_statistics"]["sky_residual"]
    noise = [
        result["deconvolution"][Key(0, pol, 0)]["sensitivity"] * 1e3 for pol in range(2)
    ]
    text_of_noise = "I {:.3g}, Q {:.3g} mJy per beam".format(*noise)
    assert summary["Noise that the weights give"] == text_of_noise
    assert ", the centre of the image." in text
    coordinates = xr.open_zarr(tmp_path / "beam_models.img.zarr").coordinate_system_info
    assert coordinates["reference_direction"]["attrs"]["frame"] == "fk5"


@pytest.mark.parametrize(
    "corrected, name, other",
    [
        (
            "hanning_smoothing",
            "Smoothing of the channels (Hanning)",
            "Mean over a channel",
        ),
        (
            "channel_width",
            "Mean over a channel",
            "Smoothing of the channels (Hanning)",
        ),
    ],
)
def test_channels_are_smoothed_or_averaged(
    processing_set, tmp_path, pdf_pages, corrected, name, other
):
    """The summary tells that one of the two is corrected, and why the other one does not
    apply, without a number for it. In HTML and in PDF."""
    from astroviper.distributed_applications.imaging.image_cube_single_field import (
        make_report,
    )

    result = _image(
        processing_set,
        str(tmp_path / "of_channels.img.zarr"),
        gridder="aw_projection",
        beam_models=[airy_disk_model("vla_nvss")],
        pointing="phase_center",
        data_effects=[corrected],
        cycle_control_params={**CYCLE_CONTROL_PARAMS, "max_cycles": 1},
    )
    assert result["measurement_equation"]["data_effects"] == [corrected]
    (summary, *_) = html_tables(make_report(result))
    rows = dict(zip(summary["quantity"], summary["value"], strict=True))
    assert rows[name].startswith("corrected. ") and "it would change the" in rows[name]
    assert rows[other].startswith("does not apply. The prediction is for ")
    assert not re.search(r"\d|None|nan", rows[other])
    assert make_report(result, report="pdf").endswith(".pdf")
    text = " ".join(entry.get_text() for page in pdf_pages for entry in page.texts)
    text = " ".join(text.replace("\N{NO-BREAK SPACE}", " ").split())
    for state in (rows[name], rows[other]):
        assert state in text


def test_html_report_of_fits_output_lists_the_files(processing_set, tmp_path):
    """FITS output: the output section lists the files with their main header
    keys and checks the dataset XRADIO opens from them."""
    import html

    result = _image(
        processing_set,
        str(tmp_path / "cube.img.fits"),
        io_engine="chunk",
        output_image_format="fits",
        report="html",
    )
    text = html.unescape(_text(result["report"]))
    assert "The images are FITS files in the directory cube.img.fits." in text
    assert "The FITS files with their main header keys" in text
    assert "SKY_RESIDUAL.fits" in text and "<th>CTYPE3</th>" in text
    assert "The output image section could not be made" not in text


def test_report_of_an_asp_run_with_a_clean_mask(
    processing_set, tmp_path, report_figures
):
    """Asp with a clean box: the report draws the mask with its pixel count,
    gives the largest residual inside and outside of it, zooms on its region
    and shows the Asp options and the components."""
    import html

    mask = np.zeros((64, 64))
    mask[26:38, 28:36] = 1.0
    mask_path = str(tmp_path / "box.npy")
    np.save(mask_path, mask)
    result = _image(
        processing_set,
        str(tmp_path / "asp.img.zarr"),
        deconvolver="asp",
        cycle_control_params={**CYCLE_CONTROL_PARAMS, "asp_largest_scale": 6},
        clean_mask=mask_path,
        report="html",
    )
    text = html.unescape(_text(result["report"]))
    assert ">Clean mask</h3>" in text
    assert "The options of Asp and the components that it subtracted" in text
    (summary, *_) = html_tables(result["report"])
    summary = dict(zip(summary["quantity"], summary["value"], strict=True))
    assert summary["Deconvolver"].startswith("Asp (Coral)")
    assert summary["Clean mask"].startswith("given")
    assert "The mask is that of the file box.npy." in text
    assert re.search(
        "The largest residual of .* inside of it and .* outside of it", text
    )
    assert {"clean_mask", "mask_regions_from_1"} <= set(report_figures)
    assert "96 pixels in 1 region" in report_figures["clean_mask"][1]
    assert "<th>asp_largest_scale</th>" in text
    assert "The components that Asp subtracted, of every kind" in text
    assert "The same for each model update, with the flux of the model" in text


def test_report_compares_the_run_with_the_known_sky(
    processing_set, tmp_path, report_figures
):
    """The known sky of the run, and another one that is given to the report of the saved
    return dict in a new process. It has more pixels than the image, and one plane for
    both channels."""
    import pickle
    import subprocess
    import sys

    known = _write_known_sky(tmp_path / "known.img.zarr", 80, 1.0)
    image_store = str(tmp_path / "cube.img.zarr")
    result = _image(
        processing_set, image_store, report="html", report_known_sky_image=known
    )
    text = _text(result["report"])
    assert re.findall("<h2[^>]*>(.*?)</h2>", text)[:3] == [
        "Summary",
        "Comparison with the true sky",
        "Images",
    ]
    files = tmp_path / "cube.img_report_files" / "figures"
    assert (files / "02_true_sky_comparison.png").exists()
    peaks = _peaks(result["report"])
    assert peaks[0] == pytest.approx(1.0, abs=1e-6)
    restored = xr.open_zarr(image_store)["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"]
    restored = restored.isel(time=0, frequency=1).sel(polarization="I")
    assert peaks[1] == pytest.approx(float(np.abs(restored).max()), rel=1e-3)
    texts = " ".join(report_figures["true_sky_comparison_scales"][:3])
    assert "shortest baseline" in texts.replace("\n", " ")

    other = _write_known_sky(tmp_path / "other.img.zarr", 48, 0.5)
    with open(tmp_path / "return_dict.pkl", "wb") as file:
        pickle.dump(result, file)
    program = """
import pickle, sys
from astroviper.distributed_applications.imaging.image_cube_single_field import make_report
if __name__ == "__main__":
    with open(sys.argv[1], "rb") as file:
        print("report:", make_report(pickle.load(file), known_sky_image=sys.argv[2]))
"""
    done = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path / "return_dict.pkl"), other],
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"report: {result['report']}" in done.stdout
    assert _peaks(result["report"])[0] == pytest.approx(0.5, abs=1e-6)
    assert result["report_arguments"]["known_sky_image"] == known


def test_comparison_of_two_runs_with_the_known_sky(
    processing_set, tmp_path, report_figures
):
    """The return dicts of two runs are enough. The errors of a run are those of its own
    report, and those of a run that kept only its apparent image are close to them."""
    from astroviper.distributed_applications.imaging.image_cube_single_field import (
        compare_runs,
        make_report,
    )

    known = _write_known_sky(tmp_path / "known.img.zarr", 64, 1.0)
    both = _image(processing_set, str(tmp_path / "both.img.zarr"))
    apparent = _image(
        processing_set,
        str(tmp_path / "apparent.img.zarr"),
        restoration_output="apparent",
        gridder="w_projection",
    )
    path = compare_runs([both, apparent], ["No w term", "w term"], known)
    assert path == str(tmp_path / "both.img_compared.html")
    assert (tmp_path / "both.img_compared_files" / "figures").is_dir()
    assert {"errors_of_the_runs", "true_sky", "runs"} <= set(report_figures)
    errors, *tables = html_tables(path)
    # The known sky has no Stokes Q.
    assert list(errors) == ["", "run", "Stokes I"]
    assert errors["run"][:2] == ["No w term", "w term"]
    largest, other = map(float, errors["Stokes I"][:2])
    own = next(
        table
        for table in html_tables(make_report(both, known_sky_image=known))
        if "largest error" in " ".join(table)
    )
    (name,) = (name for name in own if name.startswith("largest error ("))
    assert name == errors[""][0]
    assert largest == pytest.approx(float(own[name][0]), rel=5e-3)
    assert other == pytest.approx(largest, rel=0.05)
    different = next(table for table in tables if list(table) == ["", "runs", "value"])
    row = different[""].index("w term")
    assert different["runs"][row : row + 2] == ["'No w term'", "'w term'"]
    assert different["value"][row] == "not corrected"


def test_report_without_the_input(processing_set, tmp_path):
    """The input is not there any more, or cannot be read: this is told, and what needs it
    is left out, here the mark of the shortest baseline and the coverage of the uv
    plane."""
    from astroviper.distributed_applications.imaging.reports_generation.run_images import (
        RunImages,
    )
    from astroviper.distributed_applications.imaging.reports_generation.run_report import (
        RunReport,
    )

    known = _write_known_sky(tmp_path / "sky.img.zarr", 64, 1.0)
    img_xds = xr.open_zarr(known).load()
    offset = np.arange(64) - 32
    shape = np.exp(-4.0 * np.log(2.0) * (offset[:, None] ** 2 + offset**2) / 5.0**2)
    img_xds["SKY_RESTORED"] = img_xds["SKY"].dims, shape[None, None, None]
    img_xds["BEAM_FIT_PARAMS_SKY_RESTORED"] = (
        ("time", "frequency", "polarization", "beam_params_label"),
        np.array([40.0 * ARCSEC, 40.0 * ARCSEC, 0.0])[None, None, None],
    )
    no_input = tmp_path / "empty.ps.zarr"
    no_input.mkdir()
    for ps_store, told in (
        (tmp_path / "gone.ps.zarr", "is not there any more"),
        (no_input, "The input could not"),
    ):
        document = RecordedReport()
        run = RunReport(
            {},
            {"ps_store": str(ps_store)},
            RunImages(img_xds.drop_vars("SKY"), primary_beam_limit=0.2),
        )
        run.compare_with(known, "scipy", 1)
        run.read_input()
        run.add_summary(document)
        run.add_comparison(document)
        run.add_quality(document)
        run.add_method(document)
        names = [name for _, name, _ in document.arguments("figure")]
        assert names == [
            "summary",
            "true_sky_comparison",
            "true_sky_comparison_scales",
        ]
        notes = [note for (note,) in document.arguments("note")]
        assert any(told in note for note in notes), (told, notes[-3:])
