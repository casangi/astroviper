"""The ``report`` of the image_cube_single_field distributed application, on a
small simulated processing set."""

import os

import numpy as np
import pytest
import xarray as xr
from astropy.coordinates import SkyCoord
from astropy.io import fits
from xradio.measurement_set import open_processing_set

import astroviper.distributed_applications as distributed_applications
from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
from astroviper.processing_functions.imaging.utils import imaging_dict_to_dataframe
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)

PHASE_CENTER = SkyCoord(ra="19h59m28.5s", dec="+40d44m01.5s", frame="fk5")
PC = np.array([PHASE_CENTER.ra.rad, PHASE_CENTER.dec.rad])
N_ANTENNA = 8
ARCSEC = np.pi / (180 * 3600)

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


@pytest.fixture(scope="module")
def processing_set(tmp_path_factory):
    """1 Jy unpolarised point source at the phase centre, 8 VLA antennas,
    2 channels, linear feeds (a FITS Stokes axis holds I and Q, not I and V)."""
    work_dir = tmp_path_factory.mktemp("report")
    result = distributed_applications.simulation.simulate_processing_set(
        ps_store=str(work_dir / "point.ps.zarr"),
        antenna_xds=read_telescope_layout(
            "vla.d",
            antenna_selection=list(range(N_ANTENNA)),
            polarization_type=["X", "Y"],
        ),
        time_params={
            "time_start": "2019-10-03T19:00:00.000",
            "time_delta": 1800.0,
            "n_samples": 4,
        },
        frequency_params={
            "freq_start": 3e9,
            "freq_delta": 0.4e9,
            "n_channels": 2,
            "channel_width": 1e7,
        },
        polarization=["XX", "YY"],
        point_source_flux=np.array([1.0, 0, 0, 1.0])[None, None, None, :],
        point_source_ra_dec=PC[None, None, :],
        phase_center_ra_dec=PC[None, :],
        beam_models=[airy_disk_model("vla_nvss")],
        beam_model_map=np.zeros(N_ANTENNA, int),
        n_time_chunks=1,
        n_frequency_chunks=2,
        overwrite=True,
    )
    return result["ps_store"]


def _image(processing_set, image_store, **kwargs):
    ps_xdt = open_processing_set(processing_set)
    arguments = {
        "ps_store": processing_set,
        "image_store": image_store,
        "image_params": {
            "image_size": [64, 64],
            "cell_size": np.array([-8.0, 8.0]) * ARCSEC,
            "phase_direction": PC,
            "frequency_coords": ps_xdt.xr_ps.get_freq_axis().values,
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


def test_html_report_of_a_monitored_single_task_run(processing_set, tmp_path):
    """One map task: the monitor's series reach the timing frame without a
    reduce node; the report has every section, the moment maps are kept and
    the residual statistics hold the final entropy."""
    pytest.importorskip("psutil")
    image_store = str(tmp_path / "cube.img.zarr")
    result = _image(
        processing_set,
        image_store,
        n_mapping_parallelism={"frequency": 1},
        monitor_resources_seconds=0.02,
        report="html",
    )
    assert result["report"] == str(tmp_path / "cube_report.html")
    text = _text(result["report"])
    for heading in (
        "Run",
        "Parameters",
        "Kernels",
        "Processing",
        "Performance",
        "Timing",
        "Task stream",
        "Task times",
        "Resources",
        "Results",
        "Point spread function",
        "uv grid",
        "Restoring beam",
        "Maximum over frequency",
        "Sources",
        "Image statistics",
        "Deconvolution",
        "This report",
    ):
        assert f">{heading}</h" in text, heading
    assert "kernels=None: every kernel call ran the reference" in text
    assert "<th>cycle_control_params</th>" in text  # set by the call
    assert "the anti_alias gridder with the gridding kernel" in text
    assert "w term</th>" in text and "not corrected" in text
    assert "The beam spans" in text and "pixels" in text
    assert "samples lies on the uv grid" in text or "lie beyond the uv grid" in text
    assert "ranked by peak SNR using a flat-noise residual RMS" in text
    assert "Every imaging cycle of the deconvolved planes" in text
    assert "The first residual, which is the dirty image" in text
    assert "Making this report took" in text
    # the return dict and the stores
    for heading in ("Input", "Output image dataset"):
        assert f">{heading}</h" in text, heading
    assert "ps_xdt.xr_ps.summary()" in text and "The data groups of the MSv4s" in text
    assert "The centre field" in text and "from it" in text
    assert "<th>image_params</th>" in text  # the dict as passed, key by key
    assert "The node task timing frame" in text
    assert "The clean beam (the PSF fit" in text
    assert "The deconvolution record (return_dict" in text
    assert "as print_imaging_dict prints it" in text
    assert "Every per-plane statistic of the model" in text
    assert "The data groups of the image dataset" in text
    assert "coordinate_system_info" in text and "SKY_RESIDUAL" in text
    assert "XRADIO schema" in text and "Schema version" in text
    assert "parallelism p" in text and "compute resources" in text
    assert "grouped by phase" in text and "(outside the phases)" in text
    assert "PREPARATION (once per chunk)" in text
    assert "Cluster CPU" in text and "CPU per worker slot" in text
    assert "CPU per task" in text
    assert "No restoring beam: every plane was restored with the PSF fit" in text
    # processing: the task stream, the task phase times (one task has no time
    # distribution) and the cluster, per-slot and per-task CPU and memory
    # figures, each with an I/O figure where the monitor recorded I/O (its
    # counters exist on Linux only); then the point spread function, 3 maxima,
    # deconvolution and the image statistics drawn
    frame = result["timing_node_tasks"]
    io = "read_chars" in frame and bool(frame["read_chars"].notna().any())
    assert text.count("data:image/png;base64,") == 1 + 1 + 3 * (2 + io) + 5 + sum(
        key in result["image_statistics"] for key in ("sky_residual", "sky_restored")
    )
    files = tmp_path / "cube_report_files"
    for key in ("sky_residual", "sky_model", "sky_primary_beam_corrected_restored"):
        assert (files / f"moment_maximum_{key}.img.zarr").exists(), key

    assert "cpu_percent" in result["timing_node_tasks"]
    assert len(result["timing_node_tasks"]) == 1
    timing = result["timing_distributed_application"]
    assert timing["T_total"] == pytest.approx(
        timing["application_end_unixtime"] - timing["application_start_unixtime"]
    )
    entropy = result["image_statistics"]["sky_residual"]["entropy"]
    assert entropy.dims == ("time", "frequency", "polarization")
    # the report keeps the beam fit with the point spread function
    assert "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION" in xr.open_zarr(image_store)
    record = imaging_dict_to_dataframe(result["deconvolution"])
    for codes, n_cycles in zip(
        record["model_update_stop_code"], record["n_cycles"], strict=True
    ):
        assert len(codes) == n_cycles  # one code per model update
    # the moment map of the residual is the maximum over the channels
    maximum = xr.open_zarr(files / "moment_maximum_sky_residual.img.zarr")
    np.testing.assert_allclose(
        maximum["SKY_MOMENT_MAXIMUM"].values[:, 0],
        xr.open_zarr(image_store)["SKY_RESIDUAL"].max(dim="frequency").values,
        rtol=1e-6,
    )


def test_final_convergence_uses_flat_noise_and_image_statistics_use_flat_sky(
    processing_set, tmp_path
):
    from astroviper.processing_functions.image_analysis.image_statistics import (
        image_residual_entropy,
    )
    from astroviper.processing_functions.imaging.utils import deconvolution_per_channel

    store = str(tmp_path / "cube.img.zarr")
    # Include source-dominated planes in the entropy comparison.
    controls = {**CYCLE_CONTROL_PARAMS, "entropy_max_snr": 100.0}
    result = _image(processing_set, store, cycle_control_params=controls, report="html")
    image = xr.open_zarr(store)
    residual = image.SKY_RESIDUAL
    apparent = residual * image.PRIMARY_BEAM
    stats = result["image_statistics"]["sky_residual"]
    summary = deconvolution_per_channel(result)
    assert stats.attrs["sky_convention"] == "flat_sky"
    sky_rms = np.sqrt((residual**2).mean(("l", "m"))).values
    noise_rms = np.sqrt((apparent**2).mean(("l", "m"))).values
    np.testing.assert_allclose(stats.rms, sky_rms)
    np.testing.assert_allclose(summary["residual_rms"], noise_rms[0])
    assert not np.allclose(sky_rms, noise_rms)

    sky_entropy, _ = image_residual_entropy(image, "residual", max_snr=100.0)
    noise_entropy, _ = image_residual_entropy(
        image.assign(SKY_RESIDUAL=apparent), "residual", max_snr=100.0
    )
    np.testing.assert_allclose(stats.entropy, sky_entropy)
    np.testing.assert_allclose(summary["entropy"], noise_entropy[0])
    assert not np.allclose(sky_entropy, noise_entropy, equal_nan=True)
    text = _text(result["report"])
    assert "Every per-plane statistic of the residual (flat-sky)" in text
    assert "entropy and RMS of the final flat-noise residual" in text


def test_no_report(processing_set, tmp_path):
    from astroviper.processing_functions.imaging.utils import deconvolution_per_channel

    store = str(tmp_path / "cube.img.zarr")
    result = _image(processing_set, store)
    summary = deconvolution_per_channel(result)
    image = xr.open_zarr(store)
    apparent = image.SKY_RESIDUAL * image.PRIMARY_BEAM
    np.testing.assert_allclose(
        summary["residual_rms"], np.sqrt((apparent**2).mean(("l", "m")))[0]
    )
    assert np.isnan(summary["entropy"]).all()
    assert result["report"] is None
    assert "entropy" not in result["image_statistics"]["sky_residual"]
    assert not (tmp_path / "cube_report_files").exists()


def test_notebook_report_and_a_failing_report(processing_set, tmp_path, monkeypatch):
    import IPython.display

    import astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report as module
    from astroviper.distributed_applications.imaging.image_cube_single_field import (
        make_report,
    )

    shown = []
    monkeypatch.setattr(IPython.display, "display", shown.append)
    result = _image(processing_set, str(tmp_path / "cube.img.zarr"), report="notebook")
    assert result["report"] is None
    assert len(shown) == 1 and "Deconvolution" in shown[0].data

    def failing(*args, **kwargs):
        raise RuntimeError("no report")

    monkeypatch.setattr(module, "image_cube_single_field_report", failing)
    result = _image(processing_set, str(tmp_path / "again.img.zarr"), report="html")
    assert result["report"] is None  # logged; the run's results are intact
    assert not result["deconvolution"] == {}
    assert not os.path.exists(tmp_path / "again_report.html")
    with pytest.raises(RuntimeError, match="no report"):  # a direct call raises
        make_report(result)


def test_pdf_report_of_fits_output(processing_set, tmp_path):
    """FITS output: the moment maps read the FITS files of the run, and the
    report lists the files with their main header keys."""
    result = _image(
        processing_set,
        str(tmp_path / "cube.img.fits"),
        io_engine="chunk",
        output_image_format="fits",
        report="pdf",
    )
    assert result["report"] == str(tmp_path / "cube_report.pdf")
    with open(result["report"], "rb") as file:
        assert file.read(4) == b"%PDF"
    files = tmp_path / "cube_report_files"
    for key in ("sky_residual", "sky_model", "sky_primary_beam_corrected_restored"):
        assert (files / f"moment_maximum_{key}.img.zarr").exists(), key


def test_report_of_a_run_with_a_restoring_beam(processing_set, tmp_path):
    """A feasible target is recorded and the report confirms containment."""
    import html

    image_store = str(tmp_path / "cube.img.zarr")
    restoring_beam = [300 * ARCSEC, 300 * ARCSEC, 0.0]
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
    assert (psf_major < restoring_beam[0]).all()
    text = html.unescape(_text(result["report"]))
    assert 'Every plane was restored to the beam 300" x 300"' in text
    assert "The restoring beam contains the PSF beam of every channel." in text
    assert "<td>not contained</td>" not in text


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
    # the arguments of the report function but those make_report passes itself
    assert set(result["report_arguments"]) == set(
        signature(image_cube_single_field_report).parameters
    ) - {"return_dict", "report", "thread_info"}
    copied = pickle.loads(pickle.dumps(result))
    path = make_report(copied)
    assert copied.keys() == result.keys() and copied["report"] is None  # not modified
    assert path == str(tmp_path / "dirty_report.html")
    text = _text(path)
    assert "The parameters the call set." in text
    assert "The samples beyond the uv grid were not counted" in text
    assert "The point spread function was not kept" in text
    assert "No restoring beam: beam_fit_params_sky_restored was not written" in text
    assert "No model: sky_model was not written." not in text
    assert (
        tmp_path / "dirty_report_files" / "moment_maximum_sky_model.img.zarr"
    ).exists()
    assert "it needs restore=True and restoration_output=" in text
    # the stop test of the dirty image is recorded; the entropy only with a report
    assert "Per channel: the cycle control stop code" in text
    assert "The final residual entropy is not a number for every plane" in text
    assert "Every per-plane statistic of the residual" in text


def test_unknown_report_format_is_refused(processing_set, tmp_path):
    with pytest.raises(AssertionError):  # the param.json schema
        _image(processing_set, str(tmp_path / "cube.img.zarr"), report="docx")
    assert not (tmp_path / "cube.img.zarr").exists()


def _beam_store(tmp_path, output_image_format, psf_beams, restoring_beam):
    """An image store with the PSF fits ``psf_beams`` (one per channel, equal
    in Stokes I and Q) and ``restoring_beam`` in every plane, as a run writes
    them; returns the store and its kept variables."""
    from xradio.image import make_empty_sky_image

    from astroviper.utils.io.chunk_io import create_empty_fits_images, write_fits
    from astroviper.utils.io.image_store import (
        imaging_data_variables_and_dims_double_precision,
        write_zarr_image_store,
    )

    n_chan = len(psf_beams)
    img_xds = make_empty_sky_image(
        phase_center=PC,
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
        restoring_beam=restoring_beam,
    )
    write_fits(store, keep, {"frequency": {"slice": slice(0, n_chan)}}, img_xds)
    return store, keep


def _restoring_beam_section(
    tmp_path,
    store,
    output_image_format,
    available,
    restoring_beam,
    planes_without_fit=None,
):
    import html

    from astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report import (
        _add_restoring_beam,
    )
    from astroviper.distributed_applications.reports.report import Report

    path = str(tmp_path / "section.html")
    with Report("restoring beam", "html", path) as document:
        _add_restoring_beam(
            document,
            store,
            output_image_format,
            available,
            restoring_beam,
            planes_without_fit,
        )
    return html.unescape(_text(path))


@pytest.mark.parametrize("output_image_format", ["zarr", "fits"])
def test_restoring_beam_section(tmp_path, output_image_format):
    """The restoring beam, the ratios of its axes to those of the PSF fits, and
    the channels with an unavailable or incompatible fit: one without a fit, and
    one whose 2" x 1" beam the 1.5" circle does not contain (it would have to
    grow by 2 / 1.5)."""
    psf_beams = np.array(
        [[1.2, 1.0, 0.3], [np.nan, np.nan, np.nan], [2.0, 1.0, 0.0], [1.4, 1.1, 1.0]]
    )
    psf_beams[:, :2] *= ARCSEC
    target = [1.5 * ARCSEC, 1.5 * ARCSEC, 0.0]
    store, keep = _beam_store(tmp_path, output_image_format, psf_beams, target)
    text = _restoring_beam_section(
        tmp_path, store, output_image_format, set(keep), target
    )
    assert ">Restoring beam</h3>" in text
    assert 'restored to the beam 1.5" x 1.5", position angle 0.0 deg' in text
    assert "0.7500 to 1.2500 times the major axes" in text
    assert "1.3636 to 1.5000 times the minor axes" in text
    assert text.count("data:image/png;base64,") == 1
    assert text.count("<td>no fit</td>") == 1
    assert text.count("<td>not contained</td>") == 1
    # FITS output holds the PSF beams as float32 radians.
    major = 2.0 * ARCSEC
    if output_image_format == "fits":
        major = float(np.float32(major))
    assert f"<td>{major / (1.5 * ARCSEC):.10g}</td>" in text


def test_restoring_beam_section_without_uncorrected_channels(tmp_path):
    psf_beams = np.array([[1.2, 1.0, 0.3], [1.4, 1.1, 1.0]])
    psf_beams[:, :2] *= ARCSEC
    target = [2 * ARCSEC, 2 * ARCSEC, 0]
    store, keep = _beam_store(tmp_path, "zarr", psf_beams, target)
    text = _restoring_beam_section(tmp_path, store, "zarr", set(keep), target)
    assert "The restoring beam contains the PSF beam of every channel." in text
    assert "<table" not in text
    # without the PSF fits only the restoring beam is shown
    available = set(keep) - {"beam_fit_params_point_spread_function"}
    text = _restoring_beam_section(tmp_path, store, "zarr", available, target)
    assert 'restored to the beam 2" x 2"' in text
    assert "The beam fit of the point spread function was not kept" in text


def test_restoring_beam_section_without_a_restoring_beam(tmp_path):
    """Without a restoring beam the restored beams are the PSF fits, the null
    fit of a flagged channel among them: no restoring beam, nothing drawn."""
    psf_beams = np.array([[1.2, 1.0, 0.3], [0.0, 0.0, 0.0], [1.4, 1.1, 1.0]])
    psf_beams[:, :2] *= ARCSEC
    psf = np.repeat(psf_beams[None, :, None], 2, axis=2)
    store, keep = _beam_store(tmp_path, "zarr", psf_beams, psf)
    text = _restoring_beam_section(tmp_path, store, "zarr", set(keep), None)
    assert (
        "No restoring beam: every plane was restored with the PSF fit of its "
        "first Stokes plane" in text
    )
    assert "data:image/png;base64," not in text
    assert "<table" not in text


def test_restoring_beam_section_of_one_channel_without_a_restoring_beam(tmp_path):
    """The restored beams of one channel restored without a target are all
    equal, as a target would be."""
    psf_beams = np.array([[1.2 * ARCSEC, 1.0 * ARCSEC, 0.3]])
    store, keep = _beam_store(tmp_path, "zarr", psf_beams, psf_beams[0])
    text = _restoring_beam_section(tmp_path, store, "zarr", set(keep), None)
    assert (
        "No restoring beam: every plane was restored with the PSF fit of its "
        "first Stokes plane" in text
    )
    assert "Every plane was restored to the beam" not in text


def test_restoring_beam_section_of_fits_output_without_the_kept_variables(tmp_path):
    """The restoring beam is the header beam of the restored FITS image; the
    PSF beams of the BEAMS tables are found only with the kept variables."""
    psf_beams = np.array([[1.2, 1.0, 0.3], [1.4, 1.1, 1.0]])
    psf_beams[:, :2] *= ARCSEC
    target = [2 * ARCSEC, 2 * ARCSEC, 0]
    store, _ = _beam_store(tmp_path, "fits", psf_beams, target)
    available = {"sky_residual", "sky_restored"}  # the FITS files
    text = _restoring_beam_section(tmp_path, store, "fits", available, target)
    assert 'restored to the beam 2" x 2", position angle 0.0 deg' in text
    assert "or no FITS file carries it" in text
    available = {"sky_residual"}
    text = _restoring_beam_section(tmp_path, store, "fits", available, target)
    assert "No restoring beam: no restored FITS image has a header beam" in text


def test_restoring_beam_section_of_fits_output_with_filled_rows(tmp_path):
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
    text = _restoring_beam_section(
        tmp_path, store, "fits", set(keep), target, planes_without_fit
    )
    assert text.count("<td>no fit</td>") == 1
    # The filled rows alone hold a fit.
    text = _restoring_beam_section(tmp_path, store, "fits", set(keep), target)
    assert "<td>no fit</td>" not in text


def test_restoring_beam_section_after_a_skipped_first_task(tmp_path):
    """The channels of a skipped task keep the store's NaN: the restoring beam
    comes from the first plane that holds it, those channels have no fit."""
    import zarr

    psf_beams = np.array([[1.2, 1.0, 0.3], [2.0, 1.0, 0.0], [1.4, 1.1, 1.0]])
    psf_beams[:, :2] *= ARCSEC
    target = [1.5 * ARCSEC, 1.5 * ARCSEC, 0.0]
    store, keep = _beam_store(tmp_path, "zarr", psf_beams, target)
    group = zarr.open_group(store, mode="r+")
    for name in (
        "BEAM_FIT_PARAMS_SKY_RESTORED",
        "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
    ):
        group[name][:, 0] = np.nan
    text = _restoring_beam_section(tmp_path, store, "zarr", set(keep), target)
    assert 'restored to the beam 1.5" x 1.5", position angle 0.0 deg' in text
    assert text.count("<td>no fit</td>") == 1
    assert text.count("<td>not contained</td>") == 1


class _Document:
    """The calls a report section makes, without rendering."""

    def __init__(self):
        self.calls = []

    def subsection(self, title):
        self.calls.append(("subsection", title))

    def note(self, text):
        self.calls.append(("note", text))

    def figure(self, figure, caption):
        self.calls.append(("figure", caption))

    def table(self, frame, caption, float_format=None):
        self.calls.append(("table", caption, frame))


@pytest.mark.parametrize("output", ["apparent", "primary_beam_corrected", "both"])
def test_sources_rank_by_snr_inside_the_pb_cutoff(tmp_path, output, monkeypatch):
    from astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report import (
        _add_sources,
    )

    dims = ("time", "frequency", "polarization", "l", "m")
    cube = xr.Dataset(
        coords={
            "time": [0],
            "frequency": [1e9],
            "polarization": ["I"],
            "l": np.arange(18) * ARCSEC,
            "m": np.arange(20) * ARCSEC,
        }
    )
    shape = (1, 1, 1, 18, 20)
    pb = np.ones(shape)
    pb[..., :5, :] = 0.25
    pb[..., 0, :] = 0.21
    apparent = np.zeros(shape)
    apparent[..., 10, 10] = 8
    apparent[..., 3, 3] = 3
    apparent[..., 0, 15] = 100
    cube["PRIMARY_BEAM"] = (dims, pb)
    residual = np.where(np.indices(shape)[-1] % 2, 1.0, -1.0) / pb
    # Below or exactly at the cutoff contributes neither a peak nor noise.
    residual[..., 0, :] = 1e5
    cube["SKY_RESIDUAL"] = (dims, residual, {"sky_convention": "flat_sky"})
    if output in ("both", "apparent"):
        cube["SKY_RESTORED"] = (dims, apparent, {"sky_convention": "flat_noise"})
    if output in ("both", "primary_beam_corrected"):
        cube["SKY_PRIMARY_BEAM_CORRECTED_RESTORED"] = (
            dims,
            apparent / pb,
            {"sky_convention": "flat_sky"},
        )
    store = str(tmp_path / "sources.img.zarr")
    cube.to_zarr(store)
    document = _Document()
    monkeypatch.setattr(
        "astroviper.distributed_applications.reports.report_plots.plot_image_zooms",
        lambda rows, **kwargs: None,
    )
    _add_sources(
        document,
        store,
        "zarr",
        {key.lower() for key in cube.data_vars},
        cycle_control_params={"primary_beam_limit": 0.21},
    )
    table = next(call[2] for call in document.calls if call[0] == "table")
    assert table["pixel (l, m)"].tolist() == ["(10, 10)", "(3, 3)"]
    np.testing.assert_allclose(table["peak SNR"], [8, 3])
    if output != "apparent":
        np.testing.assert_allclose(table["primary beam corrected (Jy/beam)"], [8, 12])


def test_results_notes_without_statistics_or_record():
    from astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report import (
        _add_deconvolution,
        _add_image_statistics,
    )

    document = _Document()
    _add_image_statistics(document, {"image_statistics": {}})
    _add_deconvolution(document, {"image_statistics": {}})
    assert [call[0] for call in document.calls] == [
        "subsection",
        "note",
        "subsection",
        "note",
    ]
    assert "of the residual, the model or the restored images" in document.calls[1][1]
    assert document.calls[3][1] == "No image statistics of the residual were recorded."

    statistics = xr.Dataset(
        {"rms": (("time", "frequency", "polarization"), np.ones((1, 2, 1)))},
        coords={"time": [0.0], "frequency": [1e9, 2e9], "polarization": ["I"]},
    )
    return_dict = {
        "image_statistics": {"sky_residual": statistics, "sky_model": statistics},
        "deconvolution": {},
    }
    document = _Document()
    _add_image_statistics(document, return_dict)
    _add_deconvolution(document, return_dict)
    kinds = [call[0] for call in document.calls]
    # two planes each: tables of every statistic, the model's sum as its flux
    assert kinds == ["subsection", "table", "table", "subsection", "note"]
    assert "the sum of the model is the total cleaned flux" in document.calls[2][1]
    model = document.calls[2][2]
    assert list(model.columns) == ["channel 0, I", "channel 1, I"]
    assert "sum: total cleaned flux (Jy)" not in model.index  # no sum recorded
    assert model.loc["rms"].tolist() == [1.0, 1.0]
    assert document.calls[4][1].startswith("No deconvolution (max_iter=0")


@pytest.mark.parametrize("output", ["apparent", "primary_beam_corrected", "both"])
def test_report_resolves_restored_group_from_saved_metadata(tmp_path, output):
    import zarr

    from astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report import (
        _moment_input,
    )

    skies = {
        "apparent": {"restored": "SKY_RESTORED"},
        "primary_beam_corrected": {
            "primary_beam_corrected_restored": "SKY_PRIMARY_BEAM_CORRECTED_RESTORED"
        },
        "both": {
            "restored": "SKY_RESTORED",
            "primary_beam_corrected_restored": "SKY_PRIMARY_BEAM_CORRECTED_RESTORED",
        },
    }[output]
    store = str(tmp_path / "groups.img.zarr")
    root = zarr.open_group(store, mode="w")
    root.attrs["data_groups"] = {name: {"sky": sky} for name, sky in skies.items()}
    for name, sky in skies.items():
        assert _moment_input(store, "zarr", sky.lower()) == (store, name, "sky")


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
        "phase_direction": PC,
        "frequency_coords": open_processing_set(processing_set)
        .xr_ps.get_freq_axis()
        .values,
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
    assert f"{outside} of {samples} samples" in text
    assert "lie beyond the uv grid" in text and "keeps them all" in text
    trace = tmp_path / "coarse_report_files" / "kernels_trace"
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
    assert "ranked by peak SNR using a flat-noise residual RMS" in text
    assert "<th>peak SNR</th>" in text
    assert "The FITS files written, with their main header keys." in text
    assert "SKY_RESIDUAL.fits" in text and "<th>CTYPE3</th>" in text
    assert "The output image section could not be made" not in text


def test_report_of_an_asp_run_with_a_clean_mask(processing_set, tmp_path):
    """Asp with a clean box: the report draws the mask with its pixel count,
    gives the final peak residual inside and outside it, zooms on its region
    and shows the Asp options and components per model update, and the model
    flux with its positive and negative parts."""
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
    assert ">Clean mask</h3>" in text and ">Asp</h3>" in text
    assert "box.npy): 96 pixels in 1 regions" in text
    assert "inside the mask" in text and "outside it." in text
    assert "Zooms on the 1 largest regions of the clean mask" in text
    assert "<th>asp_largest_scale</th>" in text
    assert "Per model update: the components Asp subtracted" in text
    assert "negative (Jy)" in text and "|peak| final, whole image" in text
    for title in ("clean mask", "sources", "Asp", "deconvolution record"):
        assert f"The {title} section could not be made" not in text, title


def _known_sky(
    path, n, cell, *, direction_reference, frequencies=(1e11,), labels=("I",), flux=2.0
):
    """A known sky store: ``flux`` Jy in the centre pixel of an ``n x n`` grid."""
    from xradio.image import make_empty_sky_image

    from astroviper.utils.io.image_store import write_zarr_image_store

    known = make_empty_sky_image(
        phase_center=PC,
        direction_reference=direction_reference,
        image_size=[n, n],
        cell_size=np.array([-cell, cell]) * ARCSEC,
        frequency_coords=list(frequencies),
        pol_coords=list(labels),
        time_coords=[60000.0],
        do_sky_coords=False,
    )
    sky = np.zeros((1, len(frequencies), len(labels), n, n))
    sky[:, :, 0, n // 2, n // 2] = flux
    known["SKY"] = (("time", "frequency", "polarization", "l", "m"), sky)
    return write_zarr_image_store(known, str(path), overwrite=True)


def _known_sky_section(
    tmp_path,
    model_scale,
    primary_beam=0.5,
    cycle_control_params=None,
    labels=("I",),
    n=16,
    restored=False,
    fft_backend="scipy",
    processing_function_threads=1,
):
    """The known sky section of a 2-channel I, Q cube whose model is
    ``model_scale`` times the flat sky (2 Jy in the centre pixel), with a
    configurable primary beam (default 0.5) and a residual of 0.01 Jy/beam."""
    from xradio.image import make_empty_sky_image

    from astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report import (
        _add_known_sky,
    )
    from astroviper.utils.io.image_store import write_zarr_image_store

    img_xds = make_empty_sky_image(
        phase_center=PC,
        image_size=[16, 16],
        direction_reference=PHASE_CENTER.frame.name,
        cell_size=np.array([-1.0, 1.0]) * ARCSEC,
        frequency_coords=1e11 + 1e7 * np.arange(2),
        pol_coords=["I", "Q"],
        time_coords=[60000.0],
        do_sky_coords=False,
    )
    dims = ("time", "frequency", "polarization", "l", "m")
    model = np.zeros((1, 2, 2, 16, 16))
    model[:, :, 0, 8, 8] = model_scale * 2.0
    beam = np.array([3.0 * ARCSEC, 2.0 * ARCSEC, 0.3])
    img_xds = img_xds.assign(
        SKY_MODEL=(dims, model),
        SKY_RESIDUAL=(dims, np.full(model.shape, 0.01)),
        BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION=(
            ("time", "frequency", "polarization", "beam_params_label"),
            np.broadcast_to(beam, (1, 2, 2, 3)).copy(),
        ),
    )
    # The apparent restored image must not enter the flat-sky comparison.
    img_xds["SKY_RESTORED"] = (dims, np.zeros(model.shape))
    available = {
        "sky_model",
        "sky_residual",
        "sky_restored",
        "beam_fit_params_point_spread_function",
    }
    if restored:
        corrected = np.full_like(model, np.nan)
        corrected[:, :, 0, 8, 8] = 2.02
        img_xds["SKY_PRIMARY_BEAM_CORRECTED_RESTORED"] = (dims, corrected)
        available.add("sky_primary_beam_corrected_restored")
    if primary_beam is not None:
        img_xds["PRIMARY_BEAM"] = (dims, np.broadcast_to(primary_beam, model.shape))
        available.add("primary_beam")
    store = write_zarr_image_store(img_xds, str(tmp_path / "cube.img.zarr"))
    document = _Document()
    _add_known_sky(
        document,
        store,
        "zarr",
        available,
        _known_sky(
            tmp_path / "known.img.zarr",
            n,
            1.0,
            direction_reference=PHASE_CENTER.frame.name,
            labels=labels,
        ),
        fft_backend,
        processing_function_threads,
        cycle_control_params=cycle_control_params,
    )
    return document.calls


@pytest.mark.parametrize("restored", [False, True])
def test_known_sky_of_a_perfect_model(tmp_path, restored):
    """Compare in flat sky with or without a corrected restored image."""
    calls = _known_sky_section(tmp_path, 1.0, restored=restored)
    assert [call[0] for call in calls] == ["figure", "figure", "figure", "table"]
    assert "flat-sky convention" in calls[0][1]
    frame = calls[3][2]
    assert frame.index.tolist() == ["I"]
    row = frame.iloc[0]
    assert row["peak of known sky * beam (Jy/beam)"] == pytest.approx(2.0)
    difference = 0.02 if restored else 0.01
    assert row["peak of restored (Jy/beam)"] == pytest.approx(2.0 + difference)
    assert row["largest |restored - known sky * beam| (Jy/beam)"] == pytest.approx(
        difference
    )
    assert row["largest |F|"] == pytest.approx(0.0, abs=1e-12)


def test_known_sky_hands_its_backend_and_count_to_the_ffts(tmp_path, monkeypatch):
    """The convolutions with the restoring beam run on the given fft_backend
    with the given processing_function_threads, to the values of a perfect
    model."""
    from astroviper.processing_functions import fft

    calls = []

    def spy(name, real):
        def wrapper(*args, **kwargs):
            calls.append(
                (name, kwargs["fft_backend"], kwargs["processing_function_threads"])
            )
            return real(*args, **kwargs)

        return wrapper

    for name in ("fft2", "ifft2", "rfft2", "irfft2", "ifft", "irfft"):
        monkeypatch.setattr(fft, name, spy(name, getattr(fft, name)))
    sections = _known_sky_section(
        tmp_path, 1.0, fft_backend="numpy", processing_function_threads=2
    )
    assert {name for name, _, _ in calls} == {"rfft2", "ifft", "irfft"}
    assert {call[1:] for call in calls} == {("numpy", 2)}
    row = sections[3][2].iloc[0]
    assert row["peak of known sky * beam (Jy/beam)"] == pytest.approx(2.0)
    assert row["peak of restored (Jy/beam)"] == pytest.approx(2.01)
    assert row["largest |restored - known sky * beam| (Jy/beam)"] == pytest.approx(0.01)
    assert row["largest |F|"] == pytest.approx(0.0, abs=1e-12)


def test_known_sky_of_an_empty_model(tmp_path):
    calls = _known_sky_section(tmp_path, 0.0)
    assert "flat-sky convention" in calls[0][1]
    row = calls[3][2].iloc[0]
    assert row["peak of known sky * beam (Jy/beam)"] == pytest.approx(2.0)
    assert row["largest |restored - known sky * beam| (Jy/beam)"] == pytest.approx(1.99)
    assert row["largest |F|"] == pytest.approx(1.0)


def test_known_sky_requires_the_saved_primary_beam(tmp_path):
    assert _known_sky_section(tmp_path, 1.0, primary_beam=None) == [
        ("note", "No comparison with the known sky: primary_beam not written.")
    ]


def test_known_sky_requires_pixels_above_cutoff(tmp_path):
    assert _known_sky_section(
        tmp_path, 1.0, cycle_control_params={"primary_beam_limit": 0.5}
    ) == [("note", "No finite known-sky reference inside PB > 0.5.")]


def test_known_sky_errors_and_reference_use_each_planes_pb_support(
    tmp_path, monkeypatch
):
    from astroviper.distributed_applications.reports import report_plots
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        elliptical_gaussian_kernel,
    )

    # The 2 Jy point source is exactly at the cutoff. Only a different pixel
    # in its convolved wing is supported in each channel. Q has no support.
    pb = np.full((1, 2, 2, 16, 16), 0.1)
    pb[:, :, 0, 8, 8] = 0.4
    pb[:, :, 0, 7, 8] = np.nan
    positions = [(8, 9), (10, 8)]
    for channel, (l_index, m_index) in enumerate(positions):
        pb[0, channel, 0, l_index, m_index] = 0.41

    maps = []

    def capture(planes, **kwargs):
        maps.append(planes.values.copy())

    monkeypatch.setattr(report_plots, "plot_stokes_images", capture)
    calls = _known_sky_section(
        tmp_path,
        0.5,
        primary_beam=pb,
        labels=("I", "Q"),
        cycle_control_params={"primary_beam_limit": 0.4},
    )
    reference = 2 * elliptical_gaussian_kernel(16, 16, 3.0, 2.0, 0.3, np.float64)
    for position in positions:
        index = (0, *position)
        assert maps[0][index] == pytest.approx(reference[position])
        assert maps[1][index] == pytest.approx(abs(0.01 - 0.5 * reference[position]))
        # Each channel has its own peak in support, even when its wing is faint.
        assert maps[2][index] == pytest.approx(0.5)
    for values in maps:
        np.testing.assert_array_equal(np.isfinite(values), (pb[0] > 0.4).any(axis=0))
    frame = calls[-1][2]
    peak = max(reference[pos] for pos in positions)
    assert frame.loc["I", "peak of known sky * beam (Jy/beam)"] == pytest.approx(peak)
    assert frame.loc["I", "peak of restored (Jy/beam)"] == pytest.approx(
        0.5 * peak + 0.01
    )
    assert frame.loc[
        "I", "largest |restored - known sky * beam| (Jy/beam)"
    ] == pytest.approx(max(abs(0.01 - 0.5 * reference[pos]) for pos in positions))
    assert frame.loc["I", "largest |F|"] == pytest.approx(0.5)
    assert frame.loc["Q"].isna().all()


def test_known_sky_on_another_grid_is_noted(tmp_path):
    calls = _known_sky_section(tmp_path, 1.0, n=8)
    assert calls == [
        (
            "note",
            "No comparison with the known sky: "
            f"{tmp_path / 'known.img.zarr'} has 8 x 8 pixels, the image 16 x 16.",
        )
    ]


@pytest.mark.parametrize("output_image_format", ["zarr", "fits"])
def test_report_compares_the_run_with_the_known_sky(
    processing_set, tmp_path, output_image_format
):
    """report_known_sky_image reaches the report: the 1 Jy point source the
    processing set was simulated from, on the image grid."""
    fields = open_processing_set(
        processing_set
    ).xr_ps.get_combined_field_and_source_xds("base")
    frame = fields.FIELD_PHASE_CENTER_DIRECTION.attrs["frame"]
    known = _known_sky(
        tmp_path / "known.img.zarr", 64, 8.0, direction_reference=frame, flux=1.0
    )
    cube_store = tmp_path / f"cube.img.{output_image_format}"
    result = _image(
        processing_set,
        str(cube_store),
        io_engine="chunk",
        output_image_format=output_image_format,
        report="html",
        report_known_sky_image=known,
        cycle_control_params={**CYCLE_CONTROL_PARAMS, "primary_beam_limit": 0.37},
    )
    with xr.open_zarr(known) as reference:
        reference_frame = reference.attrs["coordinate_system_info"][
            "reference_direction"
        ]["attrs"]["frame"]
    if output_image_format == "fits":
        cube_frame = fits.getval(cube_store / "SKY_RESIDUAL.fits", "RADESYS").lower()
    else:
        with xr.open_zarr(cube_store) as cube:
            cube_frame = cube.attrs["coordinate_system_info"]["reference_direction"][
                "attrs"
            ]["frame"]
    assert reference_frame == cube_frame == frame
    import html

    text = html.unescape(_text(result["report"]))
    for caption in (
        "convolved with the restoring beam of each channel: the restored image of "
        "a perfect deconvolution",
        "The largest absolute difference over the channels of the flat-sky restored image",
        "The largest |F| over the channels",
        "Both the error and the reference peak use PB > 0.37",
        "The run's images against the known sky",
    ):
        assert caption in text, caption
