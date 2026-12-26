"""The ``report`` of the image_continuum_single_field distributed application, on a small
simulated processing set with sources whose spectra are known.

The numbers of the comparison with the known sky are calculated here a second time: the
Taylor terms with a fit for each source, their convolution with the beam as a sum over the
sources, and the noise from the weights of the visibilities."""

import pickle
import re
import shutil
from inspect import signature

import dask
import numpy as np
import pytest
import xarray as xr
from xradio.measurement_set import open_processing_set

import astroviper.distributed_applications as distributed_applications
from astroviper.distributed_applications.imaging.continuum_timing import (
    combine_graph_timing_frames,
)
from astroviper.distributed_applications.imaging.image_continuum_single_field import (
    make_report,
)
from astroviper.distributed_applications.imaging.reports_generation.image_continuum_single_field_report import (
    _open_images,
)
from astroviper.processing_functions.antenna_beams.beam_models import (
    airy_disk_diameters,
    airy_disk_model,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    sin_pixel_to_celestial_coord,
)
from astroviper.processing_functions.image_analysis.noise_peaks import limit_of_noise
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)
from tests.utils.reports import html_tables, report_without_times

ARCSEC = np.pi / (180 * 3600)
CENTER = np.radians([150.0, 30.0])
SIZE = (100, 90)
CELL = np.array([-7.0, 7.0]) * ARCSEC
NU0 = 3e9
FREQUENCY = 2.25e9 + 0.3e9 * np.arange(6)
X = FREQUENCY / NU0 - 1.0
# Pixels to the east and to the north of the centre; I at 3 GHz in Jy, the spectral index,
# Q / I and U / I.
SOURCES = (
    ((0, 0), 1.0, -0.7, 0.05, -0.03),
    ((24, -14), 0.5, 0.6, 0.0, 0.0),
    ((-16, 22), 0.3, -1.2, 0.0, 0.1),
)


@pytest.fixture(scope="module")
def field(tmp_path_factory):
    """The visibilities, and the image of the sky that they were made from."""
    folder = tmp_path_factory.mktemp("continuum_report")
    components = []
    for (east, north), flux, alpha, q, u in SOURCES:
        pixel = np.array([[SIZE[0] // 2 - east, SIZE[1] // 2 + north]])
        spectrum = flux * (FREQUENCY / NU0) ** alpha
        components.append(
            {
                "kind": "point",
                "flux": np.outer(spectrum, [1.0, q + 1j * u, q - 1j * u, 1.0]),
                "ra_dec": sin_pixel_to_celestial_coord(CENTER, SIZE, CELL, pixel)[0],
            }
        )
    antenna_xds = read_telescope_layout("vla.d", polarization_type=["R", "L"])
    dish, blockage = airy_disk_diameters(antenna_xds)
    beam = airy_disk_model("vla_nvss")
    beam.update(dish_diameter=dish, blockage_diameter=blockage)
    with dask.config.set(scheduler="synchronous"):
        distributed_applications.simulation.simulate_processing_set(
            ps_store=str(folder / "field.ps.zarr"),
            antenna_xds=antenna_xds,
            time_params={
                "time_start": "2026-03-01T03:30:00",
                "time_delta": 3600.0,
                "n_samples": 5,
            },
            frequency_params={
                "freq_start": FREQUENCY[0],
                "freq_delta": 0.3e9,
                "n_channels": len(FREQUENCY),
                "channel_width": 2e6,
            },
            polarization=["RR", "RL", "LR", "LL"],
            phase_center_ra_dec=CENTER[None],
            beam_models=[beam],
            beam_model_map=np.zeros(antenna_xds.sizes["antenna_name"], int),
            sky_components=components,
            sky_image_params={
                "image_store": str(folder / "sky.img.zarr"),
                "image_size": list(SIZE),
                "cell_size": CELL,
            },
            noise_params={"t_receiver": 800.0, "random_seed": 3},
            n_time_chunks=1,
            n_frequency_chunks=1,
        )
    return folder


def _image(field, image_store, mode="mvc", stokes="IV", n_terms=2, **options):
    arguments = {
        "ps_store": str(field / "field.ps.zarr"),
        "image_store": str(image_store),
        "image_params": {
            "image_size": list(SIZE),
            "cell_size": CELL,
            "phase_direction": CENTER,
            "frequency_coords": FREQUENCY,
            "polarization_coords": list(stokes),
            "time_coords": [0],
            "fft_padding": 1.2,
            "n_taylor_terms": n_terms,
            "reference_frequency": NU0,
            "direction_reference": "icrs",
        },
        "imaging_weights_params": {"weighting": "natural"},
        "cycle_control_params": {
            "max_iter": 2000,
            "max_cycles": 5,
            "threshold": 3e-3,
            "gain": 0.1,
            "psf_sidelobe_factor": 1.5,
            "max_iter_per_cycle": -1,
            "min_psf_fraction": 0.05,
            "max_psf_fraction": 0.8,
        },
        "deconvolver": "mtmfs",
        "continuum_mode": mode,
        "instrument_polarization_basis": "circular",
        "processing_set_data_group_name": "base",
        "restore": True,
        "restoration_output": "both",
        "single_precision_image": False,
        "n_mapping_parallelism": {"frequency": 2},
        "overwrite": True,
        **options,
    }
    with dask.config.set(scheduler="synchronous"):
        return distributed_applications.imaging.image_continuum_single_field(
            **arguments
        )


def _table(tables, *columns):
    """The first table that has columns whose names start so."""
    return next(
        table
        for table in tables
        if all(any(name.startswith(column) for name in table) for column in columns)
    )


def _number(text):
    return float(text.replace("\N{MINUS SIGN}", "-").split()[0])


def _column(table, name):
    """The numbers of the column whose name starts so."""
    (column,) = (cells for title, cells in table.items() if title.startswith(name))
    return np.array([_number(cell) if cell else np.nan for cell in column])


def _text_without_figures(path):
    text = re.sub(r'src="data:[^"]*"', "", report_without_times(path))
    assert text.count("<img") > 10
    return text


def _sums_of_weights(field):
    """The weights of the visibilities of each channel, ``[n_frequency]``: of RR and LL
    together, which are those of Stokes I and of Stokes V."""
    xdt = next(iter(open_processing_set(str(field / "field.ps.zarr")).values()))
    weights = xdt["WEIGHT"].sel(polarization=["RR", "LL"])
    used = weights.where(~xdt["FLAG"].sel(polarization=["RR", "LL"]))
    return used.sum(["time", "baseline_id", "polarization"]).values


def _true_terms(weights):
    """The Taylor terms of the sources ``[n_source, 2]``, fitted with the weights
    ``[n_source, n_frequency]``."""
    powers = X[:, None] ** np.arange(2)
    return np.array(
        [
            np.linalg.lstsq(
                np.sqrt(weight)[:, None] * powers,
                np.sqrt(weight) * flux * (FREQUENCY / NU0) ** alpha,
            )[0]
            for weight, (_, flux, alpha, _, _) in zip(weights, SOURCES, strict=True)
        ]
    )


def _with_beam(terms, beam):
    """The images of point sources with the brightness ``terms [n_source, 2]``, convolved
    with the beam ``[major, minor, position angle]`` in rad: ``[2, n_l, n_m]``."""
    images = np.zeros((2, *SIZE))
    for ((east, north), *_), brightness in zip(SOURCES, terms, strict=True):
        x = (-(np.arange(SIZE[0]) - SIZE[0] // 2)[:, None] - east) * CELL[1]
        y = ((np.arange(SIZE[1]) - SIZE[1] // 2)[None, :] - north) * CELL[1]
        along = x * np.sin(beam[2]) + y * np.cos(beam[2])
        across = x * np.cos(beam[2]) - y * np.sin(beam[2])
        distance = (along / beam[0]) ** 2 + (across / beam[1]) ** 2
        images += np.multiply.outer(brightness, np.exp(-4 * np.log(2) * distance))
    return images


def _primary_beams():
    """At the places of the sources, ``[n_source, n_frequency]``."""
    from astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam import (
        continuum_primary_beam_image,
    )

    params = {
        "primary_beam_model": "airy",
        "list_dish_diameters": [25.0],
        "list_blockage_diameters": [2.36],
    }
    return np.array(
        [
            continuum_primary_beam_image(
                params,
                np.array([-east * CELL[1]]),
                np.array([north * CELL[1]]),
                FREQUENCY,
                np.float64,
            )[:, 0, 0]
            for (east, north), *_ in SOURCES
        ]
    )


def _check_against_the_known_sky(path, image, weights):
    """The tables of the comparison against F and the spectral index calculated here, with
    the ``weights [n_source, n_frequency]`` of the fit of the terms."""
    tables = html_tables(path)
    terms = _true_terms(weights)
    beam = image["BEAM_FIT_PARAMS_SKY_RESTORED"].values[0, 0]
    true = _with_beam(terms, beam)
    restored = image["SKY_RESTORED_FLAT_SKY"].sel(polarization="I").values[0]
    compared = np.isfinite(restored).all(axis=0)
    peak = true[0][compared].max()
    error = (restored - true)[:, compared] / peak
    table = _table(tables, "Taylor term", "rms of F")
    is_total = np.array(table["Stokes"]) == "I"
    unit = 0.01 if any("(%)" in name for name in table) else None
    # The largest one above the limit of the noise, which grows as 1 / primary beam, or
    # else the largest multiple of the noise.
    level = image["PRIMARY_BEAM"].sel(polarization="I").values[0, 0][compared]
    limit = limit_of_noise(compared.sum(), np.sqrt(beam[0] * beam[1]) / CELL[1])
    largest = unit * _column(table, "largest error (")[is_total]
    times_noise = _column(table, "largest error / noise")[is_total]
    for plane, value, multiple in zip(np.abs(error), largest, times_noise, strict=True):
        at = np.argmin(np.abs(plane - value))
        multiples = plane * level * multiple / (value * level[at])
        is_told = multiples > min(limit, multiples.max() * 0.999)
        assert value == pytest.approx(plane[is_told].max(), rel=1e-3)
    np.testing.assert_allclose(
        unit * _column(table, "rms of F")[is_total],
        np.sqrt((error**2).mean(axis=1)),
        rtol=1e-3,
    )
    table = _table(tables, "true index", "index of the image")
    pixels = tuple(
        np.array([(SIZE[0] // 2 - e, SIZE[1] // 2 + n) for (e, n), *_ in SOURCES]).T
    )
    # The slope of the polynomial over the band. That of the spectra is the index itself.
    for column, planes in (("true index", true), ("index of the image", restored)):
        spectra = planes[(0, *pixels)] + np.multiply.outer(X, planes[(1, *pixels)])
        slope = np.polyfit(np.log(FREQUENCY), np.log(spectra), 1)[0]
        np.testing.assert_allclose(_column(table, column), slope, atol=6e-4)
    np.testing.assert_allclose(slope, [alpha for *_, alpha, _, _ in SOURCES], atol=0.1)
    return tables


def test_report_of_an_mvc_run(field, tmp_path, report_figures):
    """All sections, the noise and the spectral index against the known sky, and images
    that do not depend on the report."""
    options = {"report_known_sky_image": str(field / "sky.img.zarr")}
    result = _image(field, tmp_path / "mvc.img.zarr", report="html", **options)
    path = str(tmp_path / "mvc.img_report.html")
    assert result["report"] == path
    plain = _image(field, tmp_path / "plain.img.zarr")
    assert plain["report"] is None and "weight_statistics" not in plain
    xr.testing.assert_equal(result["image"], plain["image"])
    times = [
        combine_graph_timing_frames(run["timing_graphs"], "timing_node_tasks")[
            "T_report_statistics"
        ].sum()
        for run in (result, plain)
    ]
    assert times[0] > times[1] == 0
    with open(path, encoding="utf-8") as file:
        text = file.read()
    assert "<h1>Image of field_0: continuum at 3 GHz, 2 Taylor terms</h1>" in text
    assert re.findall(r"<h[23][^>]*>(.*?)</h[23]>", text) == [
        "Summary",
        "Comparison with the true sky",
        "Taylor term 1",
        "The spectral index against the true one",
        "Images",
        "The brightest sources",
        "Spectral index",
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
    for name in (
        "summary",
        "true_sky_comparison_taylor_terms",
        "true_sky_comparison_spectral_index",
        "true_sky_comparison_sources_spectral_index",
        "images_taylor_term_0",
        "images_taylor_term_1",
        "spectral_index_of_the_sources",
        "residual_against_noise",
        "imaging_cycles",
        "task_stream",
    ):
        assert name in report_figures

    # The sums of the weights and the noise that they give.
    weights = _sums_of_weights(field)
    recorded = result["weight_statistics"]
    np.testing.assert_array_equal(recorded["frequency"].values, FREQUENCY)
    np.testing.assert_allclose(
        recorded["SENSITIVITY"].sel(polarization="I").values, weights**-0.5, rtol=1e-9
    )
    beams = _primary_beams()
    tables = _check_against_the_known_sky(path, result["image"], weights * beams**2)
    summary = _table(tables, "quantity", "value")
    summary = dict(zip(summary["quantity"], summary["value"], strict=True))
    powers = X[:, None] ** np.arange(2)
    noise = np.sqrt(np.linalg.inv((weights[:, None] * powers).T @ powers)[0, 0])
    for name, tolerance, of_what in (
        ("Noise that the weights give", 6e-3, ""),
        (
            "Noise of the residual",
            0.15,
            ", of the residual of the fitted Taylor terms",
        ),
    ):
        # "I 402, V 402 µJy per beam"
        assert summary[name].endswith(f"{chr(0xB5)}Jy per beam{of_what}")
        number = float(summary[name].split()[1].rstrip(","))
        assert 1e-6 * number == pytest.approx(noise, rel=tolerance)
    assert "corrected at each frequency in the fit" in summary["Primary beam"]
    assert summary["Continuum"].startswith("MVC")
    # The difference from the truth is that of the noise.
    deviation = _column(_table(tables, "true index"), "difference / error")
    assert np.abs(deviation).max() < 4.0
    index = summary["Spectral index of the brightest source"]
    assert _number(index) == pytest.approx(-0.7, abs=0.02)
    # The time of each graph.
    graphs = _table(tables, "graph", "model update")
    assert graphs["graph"] == [graph["stage"] for graph in result["timing_graphs"]]
    np.testing.assert_allclose(
        _column(graphs, "wall time"),
        [graph["T_compute"] for graph in result["timing_graphs"]],
        rtol=1e-3,
    )


def test_report_of_an_mfs_run_from_its_return_dict(field, tmp_path):
    """Four Stokes planes; the report is made in the way of another session, and is the
    same whether the images are in the dict or only in the store."""
    from astroviper.distributed_applications.imaging.reports_generation.image_continuum_single_field_report import (
        image_continuum_single_field_report,
    )

    result = _image(
        field,
        tmp_path / "mfs.img.zarr",
        "mfs",
        "IQUV",
        image_data_variables_keep=[
            "sky_model",
            "sky_residual",
            "point_spread_function",
            "primary_beam",
            "beam_fit_params_point_spread_function",
        ],
    )
    assert set(result["report_arguments"]) == set(
        signature(image_continuum_single_field_report).parameters
    ) - {"return_dict", "report", "figure_formats"}
    copied = pickle.loads(pickle.dumps(result))
    known_sky = str(field / "sky.img.zarr")
    path = make_report(copied, known_sky_image=known_sky)
    assert path == str(tmp_path / "mfs.img_report.html")
    assert copied.keys() == result.keys() and copied["report"] is None  # not modified
    weights = np.repeat(_sums_of_weights(field)[None], len(SOURCES), axis=0)
    tables = _check_against_the_known_sky(path, result["image"], weights)
    summary = _table(tables, "quantity", "value")
    summary = dict(zip(summary["quantity"], summary["value"], strict=True))
    assert "Noise that the weights give" not in summary
    assert summary["Continuum"].startswith("MFS")
    assert "divided by the Taylor terms of one Airy disk" in summary["Primary beam"]
    first = _text_without_figures(path)
    assert "The noise that the weights give was not recorded" in first
    assert "The samples beyond the uv grid were not counted" in first
    del copied["image"]
    make_report(copied, known_sky_image=known_sky)
    assert _text_without_figures(path) == first


def test_pdf_report_of_one_taylor_term_in_fits_files(field, tmp_path, report_figures):
    """One term has no spectral index and no other terms in its comparison."""
    pytest.importorskip("astropy")
    result = _image(
        field,
        tmp_path / "one.img.zarr",
        "mfs",
        "IQUV",
        1,
        deconvolver="hogbom",
        output_image_format="fits",
        report="pdf",
        report_known_sky_image=str(field / "sky.img.zarr"),
    )
    store = result["report_arguments"]["image_store"]
    assert "SKY_RESTORED_FLAT_SKY" in result["image"]
    assert result["report"].endswith("one.img_report.pdf")
    with open(result["report"], "rb") as file:
        assert file.read(5) == b"%PDF-"
    pictures = tmp_path / "one.img_report_files" / "figures"
    assert {file.suffix for file in pictures.iterdir()} == {".png"}
    assert store.startswith(str(tmp_path))
    assert "true_sky_comparison" in report_figures
    assert not [name for name in report_figures if "spectral" in name or "term" in name]
    subtitle = report_figures["summary"][1]
    assert subtitle.startswith("Reference frequency 3 GHz")

    # Without its images the dict is small: the report then reads the files. They have no
    # Taylor terms of the primary beam, so that report does not compare the model and has no
    # noise at each scale.
    figures = {name: list(texts) for name, texts in report_figures.items()}
    report_figures.clear()
    del result["image"]
    again = make_report(result, report="pdf", figure_formats=("png", "pdf"))
    assert again == result["report"]
    assert {file.suffix for file in pictures.iterdir()} == {".png", ".pdf"}
    for texts in (figures, report_figures):
        assert texts.pop("true_sky_comparison_scales")
    assert report_figures == figures
    shutil.rmtree(store)
    with pytest.raises(ValueError, match=r'return_dict\["image"\] is missing'):
        make_report(result)


def test_images_from_the_fits_files_of_a_run(field, tmp_path):
    """The files of the Taylor terms give the images that the run returned."""
    pytest.importorskip("astropy")
    store = str(tmp_path / "two.img.fits")
    result = _image(field, store, "mfs", "IQUV", output_image_format="fits")
    image = result["image"]
    keep = result["report_arguments"]["image_data_variables_keep"]
    opened = _open_images(store, "fits", keep)
    assert opened.sizes["taylor_term"] == 2 and opened.sizes["psf_taylor_order"] == 3
    np.testing.assert_allclose(opened["frequency"], image["frequency"])
    names = {name for name in image.data_vars if name.lower() in keep}
    assert {"SKY_RESIDUAL", "PRIMARY_BEAM", "BEAM_FIT_PARAMS_SKY_RESTORED"} < names
    for name in names:
        expected = image[name].rename(
            {"beam_params": "beam_params_label"}
            if "beam_params" in image[name].dims
            else {}
        )
        np.testing.assert_allclose(
            opened[name].transpose(*expected.dims), expected, rtol=1e-6, atol=1e-12
        )


def test_report_of_a_dirty_continuum_image(field, tmp_path):
    """What a run did not make or keep is left out with a note."""
    result = _image(
        field,
        tmp_path / "dirty.img.zarr",
        cycle_control_params={
            "max_iter": 0,
            "max_cycles": 0,
            "threshold": 0.0,
            "gain": 0.1,
            "psf_sidelobe_factor": 1.5,
            "max_iter_per_cycle": -1,
            "min_psf_fraction": 0.05,
            "max_psf_fraction": 0.8,
        },
        restore=False,
        restoration_output="apparent",
        image_data_variables_keep=["sky_residual"],
    )
    image = result.pop("image")
    path = make_report(result)
    with open(path, encoding="utf-8") as file:
        text = file.read()
    assert "a restored image (that needs restore=True)" in text
    assert "Spectral index</h3>" not in text
    assert "The primary beam was not kept" in text
    assert "The residual of the Taylor terms is left out: it needs the point" in text
    assert "No deconvolution: the residual is the image of the data" in text
    assert "Clean mask</h3>" not in text
    # With the images that the run returned
    result["image"] = image
    make_report(result)
    with open(path, encoding="utf-8") as file:
        text = file.read()
    assert "The residual of the Taylor terms is left out" not in text
    assert "All statistics of the residual" in text
