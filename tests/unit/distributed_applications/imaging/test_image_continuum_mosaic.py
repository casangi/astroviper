"""``image_continuum_mosaic`` on stored visibilities of the exact interferometer: 3 x 3 phase
centres in two Measurement Sets, and integrations of a place 3 degrees away, with data of 100
Jy, that no task may use."""

import os

import numpy as np
import pytest
import toolviper.utils.logger as logger
import xarray as xr
import zarr
from toolviper.utils.parameter import ParameterError
from xradio.image import open_image
from xradio.measurement_set import open_processing_set

from astroviper.distributed_applications.imaging import image_continuum_mosaic
from astroviper.node_tasks.imaging import image_continuum_wide_field
from astroviper.node_tasks.imaging.image_continuum_wide_field import data_blocks
from astroviper.processing_functions.coordinates.observation_geometry import (
    add_observation_geometry,
)
from astroviper.processing_functions.imaging.imaging_conclude_continuum_wide_field import (
    imaging_conclude_continuum_wide_field,
)
from astroviper.processing_functions.imaging.utils.imaging_dict import Key
from astroviper.utils.io.antenna_response_model import load_beam_models
from tests.unit.processing_functions.imaging import exact_small_continuum as continuum
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging.test_model_update_continuum_wide_field import (
    SOURCES,
    boxes,
)

N_TERMS = 2
SOURCES = tuple((pixel, terms[:N_TERMS]) for pixel, terms in SOURCES)
N_TASKS = 2
BAND = np.array(continuum.WIDE_BAND)
# The channels and the pointings of the second Measurement Set.
SECOND_BAND = slice(2, 6)
SECOND_ORDER = np.arange(9) * 5 % 9
N_AWAY = 2


@pytest.fixture(scope="module")
def five_sources(tmp_path_factory):
    """The arguments of the application for the field with five sources, which antennas with
    two beam models and dishes of two sizes observe. The last times of ``first`` and all of
    ``away`` are of the place 3 degrees away."""
    folder = tmp_path_factory.mktemp("five_sources")
    centers = continuum.phase_centers(9, field.VLA_CENTER)
    away = np.tile(np.add(field.VLA_CENTER, [0.0, np.radians(3.0)]), (N_AWAY, 1))
    phase_center = {
        "first": np.concatenate([centers, away]),
        "second": centers[SECOND_ORDER],
        "away": away,
    }
    bands = {"first": BAND, "second": BAND[SECOND_BAND], "away": BAND}
    arguments = continuum.write_wide_field(
        folder,
        SOURCES,
        [(name, band, len(phase_center[name])) for name, band in bands.items()],
        n_taylor_terms=N_TERMS,
        phase_center=phase_center,
    )
    for name in ("first", "away"):
        path = f"{arguments['ps_store']}/{name}"
        zarr.open_group(path, mode="r+")["VISIBILITY"][-N_AWAY:] = 100.0
    np.save(folder / "mask.npy", boxes(SOURCES))
    return {**arguments, "clean_mask": str(folder / "mask.npy")}


def image(arguments, image_store, max_cycles, memory_per_thread=2.0, **options):
    controls = {**arguments["cycle_control_params"], "max_cycles": max_cycles}
    result = image_continuum_mosaic(
        **{**arguments, "cycle_control_params": controls, **options},
        image_store=str(image_store),
        thread_info={"n_threads": N_TASKS, "memory_per_thread": memory_per_thread},
    )
    return result["image"].load(), result


@pytest.fixture(scope="module")
def run(five_sources, tmp_path_factory):
    """Whole imaging cycles in two tasks. One beam model is a dataset, the other a path."""
    _, path = five_sources["beam_models"]
    model = continuum.SCALING_BEAM_MODELS[0]
    image_store = tmp_path_factory.mktemp("run") / "mosaic.img.zarr"
    return *image(
        five_sources,
        image_store,
        12,
        beam_models=[field.beam_dataset(model, "circular", np.inf), path],
        scan_intents=None,
    ), str(image_store)


def test_report_of_a_continuum_mosaic(five_sources, tmp_path):
    from pathlib import Path

    _, result = image(five_sources, tmp_path / "mosaic.img.zarr", 1, report="html")
    assert "phase_centers" in result
    assert result["report"] is not None
    text = Path(result["report"]).read_text(encoding="utf-8")
    assert "image_continuum_mosaic" in text
    assert "phase centres" in text
    assert "ALPHA_ERROR" in text
    assert "Chi squared divided" in text
    assert "could not be made" not in text
    assert "could not be found" not in text


def test_the_images_show_the_sky(run):
    """The residual is below 1e-6 of the brightest source, and the restored terms are those
    of the true sky where the primary beam is above 0.1."""
    img_xds, result, _ = run
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    seen = primary_beam > 0.1
    brightest = continuum.brightest_source(primary_beam, SOURCES)
    assert np.abs(img_xds.SKY_RESIDUAL.values[0][..., seen]).max() < 1e-6 * brightest
    limits = np.array([1e-6, 1e-5]) * brightest
    for name, is_flat_noise in ("FLAT_NOISE", True), ("FLAT_SKY", False):
        expected = continuum.true_restored_terms(img_xds, SOURCES, is_flat_noise)
        error = np.abs(img_xds[f"SKY_RESTORED_{name}"].values[0] - expected)
        assert (error[..., seen].max(axis=(1, 2)) < limits).all(), name


def test_the_answer_tells_how_the_image_was_made(run, five_sources):
    img_xds, result, image_store = run
    xr.testing.assert_identical(open_image(image_store).load(), img_xds)
    left = zarr.open_group(image_store, mode="r", use_consolidated=False)
    assert list(left.group_keys()) == []
    record = result["measurement_equation"]
    assert record == img_xds.attrs["measurement_equation"]
    assert record["gridder"] == "aw_projection"
    np.testing.assert_allclose(record["tangent_point_ra_dec"], field.VLA_CENTER)
    # The place away from the image does not count.
    assert record["n_phase_center"] == 9
    assert record["n_time_outside_image"] == 2 * N_AWAY
    # Half the width of the beam at the highest frequency.
    size = record["psf_region_size"]
    assert size == pytest.approx(5.3 * field.ARCMIN, rel=0.1)
    regions = result["taylor_terms"]["regions"]
    assert regions["psf_region_size"] == size
    assert regions["n_psf_region"] > 16

    centers = result["phase_centers"]
    of_set = centers[["N_TIME_USED", "N_TIME_OUTSIDE_IMAGE"]]
    of_set = of_set.groupby("measurement_set").sum()
    # Both sets observed the same unused phase centre. Only the totals include it.
    assert of_set.measurement_set.values.tolist() == ["first", "second"]
    assert centers.n_phase_center_outside_image == 1
    assert centers.n_time_outside_image == record["n_time_outside_image"]
    of_second = np.zeros(8, dtype=int)
    of_second[SECOND_BAND] = 9
    np.testing.assert_array_equal(of_set.N_TIME_USED, [[9] * 8, of_second])
    np.testing.assert_array_equal(of_set.N_TIME_OUTSIDE_IMAGE, [0, 0])

    # The samples of the integrations that reach the image.
    stored = open_processing_set(five_sources["ps_store"])
    n_valid = np.zeros(8, dtype=int)
    for name, channels in (("first", slice(None)), ("second", SECOND_BAND)):
        flag = stored[name].FLAG.values[:9].any(axis=-1)
        n_valid[channels] += 4 * np.count_nonzero(~flag, axis=(0, 1))
    fit_xds = result["chi_squared_xds"]
    np.testing.assert_allclose(fit_xds.image_frequency, BAND)
    assert (fit_xds.N_VALID == n_valid).all()
    # The largest sum of squares would be that of the place away.
    assert fit_xds.CHI_SQUARED[0].sum() < 1e3 * fit_xds.N_VALID[0].sum()


def test_the_images_are_those_of_the_processing_functions(five_sources, tmp_path):
    """One call after the other, without tasks and without files, with the data that reach the
    image. The sums of the tasks round in another way."""
    n_cycles = 2
    found_xds, result = image(five_sources, tmp_path / "mosaic.img.zarr", n_cycles)
    assert result["n_cycles"] == n_cycles
    stored = open_processing_set(five_sources["ps_store"]).load()
    ps_xdt = {
        "first": stored["first"].isel(time=slice(0, 9)),
        "second": stored["second"],
    }
    beam_model_map = five_sources["beam_model_map"]
    add_observation_geometry(ps_xdt, "base", "icrs", 2, beam_model_map)
    img_xds, prepared = continuum.prepare(
        list(ps_xdt.values()),
        five_sources["image_params"],
        beam_models=load_beam_models(five_sources["beam_models"]),
        imager="continuum_mvc_mosaic",
        gridder="aw_projection",
        single_precision_image=True,
        psf_region_size=result["measurement_equation"]["psf_region_size"],
    )
    controls = {"max_cycles": n_cycles}
    sky_xds, _ = continuum.clean(img_xds, prepared, controls, boxes(SOURCES))
    imaging_conclude_continuum_wide_field(
        img_xds,
        prepared["config"]["setup_products"],
        sky_xds,
        imager="continuum_mvc_mosaic",
        restore=True,
        restoration_output="both",
    )
    names = [name for name, values in found_xds.items() if "l" in values.dims]
    assert {"POINT_SPREAD_FUNCTION", "SKY_MODEL", "SKY_RESTORED_FLAT_SKY"} < set(names)
    is_inside = img_xds.PRIMARY_BEAM.values[0, 0, 0] > 0.2
    for name in names:
        images = found_xds[name].values, img_xds[name].values
        np.testing.assert_allclose(*images, atol=2e-5, rtol=0.0, err_msg=name)
        images = [values[..., is_inside] for values in images]
        np.testing.assert_allclose(*images, atol=1e-6, rtol=0.0, err_msg=name)


def test_the_effects_of_measured_data(tmp_path):
    """An array that moves has averaged its visibilities over 10 MHz and 30 s. The prediction
    has these effects, but for the change of the beam within a channel and an integration,
    which is that of a mean antenna: this is left in the residual."""
    sources = SOURCES[:2]
    arguments = continuum.write_wide_field(
        tmp_path,
        sources,
        [("first", BAND[::2], 9)],
        n_taylor_terms=N_TERMS,
        effects={"channel_width": 1e7, "integration_time": 30.0, "n_point": 3},
        phase_center={"first": continuum.phase_centers(9, field.VLA_CENTER)},
    )
    np.save(tmp_path / "mask.npy", boxes(sources))
    data_effects = ["aberration", "channel_width", "integration_time"]
    img_xds, result = image(
        {**arguments, "clean_mask": str(tmp_path / "mask.npy")},
        tmp_path / "mosaic.img.zarr",
        6,
        data_effects=data_effects,
    )
    assert result["measurement_equation"]["data_effects"] == data_effects
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    seen = primary_beam > 0.1
    brightest = continuum.brightest_source(primary_beam, sources)
    residual = np.abs(img_xds.SKY_RESIDUAL.values[0][..., seen]).max() / brightest
    expected = continuum.true_restored_terms(img_xds, sources)
    error = np.abs(img_xds.SKY_RESTORED_FLAT_NOISE.values[0] - expected)[..., seen]
    assert residual < 1e-5
    assert (error.max(axis=(1, 2)) < np.array([1e-5, 2e-5]) * brightest).all()


def test_the_faint_pixels_through_the_degridder(tmp_path):
    """The images differ from those with the direct sum by its error. Two Measurement Sets
    share the uv planes of an image channel."""
    n_dft_pixels, tolerance, n_cycles = 2, 1e-3, 3
    centers = continuum.phase_centers(9, field.VLA_CENTER)
    arguments = continuum.write_wide_field(
        tmp_path,
        SOURCES,
        [(name, BAND[::2], 9) for name in ("first", "second")],
        n_taylor_terms=N_TERMS,
        models=continuum.FIXED_BEAM_MODELS,
        phase_center={"first": centers, "second": centers[SECOND_ORDER]},
    )
    np.save(tmp_path / "mask.npy", boxes(SOURCES))
    arguments["clean_mask"] = str(tmp_path / "mask.npy")
    found, records = [], []
    for name, prediction in (
        ("exact", None),
        (
            "gridded",
            {"n_dft_pixels": n_dft_pixels, "convolution_function_tolerance": tolerance},
        ),
    ):
        img_xds, result = image(
            arguments,
            tmp_path / f"{name}.img.zarr",
            n_cycles,
            pointing="phase_center",
            visibility_prediction_params=prediction,
            memory_per_thread=4.0,
        )
        found.append(img_xds)
        records.append(result)
    equation = records[1]["measurement_equation"]
    assert equation["prediction"].endswith("a tolerance of 0.001 for the others")
    # The brightest pixels of any Stokes parameter in the band, here those of Stokes I.
    model = found[1].SKY_MODEL.values[0].copy()
    brightest = np.argsort(np.abs(model[0, 0]), axis=None)[-n_dft_pixels:]
    model[..., brightest // model.shape[-1], brightest % model.shape[-1]] = 0.0
    gridded_flux = model[0, 0].sum()
    assert gridded_flux > 0.1
    fields = records[1]["residual_statistics"][Key(0, 0, 0)]
    assert fields["gridded_model_flux"][-1] == pytest.approx(gridded_flux, abs=1e-6)
    for name in ("SKY_MODEL", "SKY_RESIDUAL"):
        difference = np.abs(found[1][name] - found[0][name]).max().item()
        assert 0.0 < difference < 0.1 * tolerance * gridded_flux, name


def test_tables_that_are_too_large(five_sources, tmp_path, monkeypatch):
    """The products of these two beam models at two frequencies need more memory than the
    tables may have. One line in the log says it, and all tasks take the direct sum."""
    messages = []
    monkeypatch.setattr(
        logger, "warning", lambda message, **options: messages.append(str(message))
    )
    img_xds, result = image(
        five_sources,
        tmp_path / "mosaic.img.zarr",
        1,
        visibility_prediction_params={
            "n_dft_pixels": 1,
            "convolution_function_tolerance": 1e-4,
        },
    )
    assert np.count_nonzero(img_xds.SKY_MODEL.values[0, 0, 0]) > 1
    assert len([line for line in messages if "predicts all pixels" in line]) == 1
    equation = result["measurement_equation"]
    assert equation["prediction"] == "direct sum over the pixels of the sky model"
    assert result["residual_statistics"][Key(0, 0, 0)]["gridded_model_flux"] == [0.0]


def test_what_a_mosaic_refuses(five_sources, tmp_path):
    """Before anything is written."""
    image_store = tmp_path / "none.img.zarr"
    far_away = np.add(field.VLA_CENTER, [0.0, np.radians(-3.0)])
    of_image = {**five_sources["image_params"], "phase_direction": far_away}
    for changes, error, message in (
        ({"gridder": "w_projection"}, ParameterError, None),
        ({"beam_models": None}, ParameterError, None),
        (
            {
                "imaging_weights_params": {
                    "weighting": "uniform",
                    "weighting_scope": "global",
                }
            },
            NotImplementedError,
            "global",
        ),
        ({"image_params": of_image}, ValueError, "reach"),
        (
            {"image_params": {**five_sources["image_params"], "dish_diameter": 25.0}},
            ValueError,
            "dish_diameter",
        ),
    ):
        with pytest.raises(error, match=message):
            image(five_sources, image_store, 1, **changes)
        assert not os.path.exists(image_store), changes


BRIGGS = {"weighting": "briggs", "robust": 0.0}


def test_briggs_weights_with_a_density_for_each_phase_center(five_sources, tmp_path):
    """The residual goes to zero only if the residual updates have the weights of the PSFs."""
    img_xds, _ = image(
        five_sources,
        tmp_path / "mosaic.img.zarr",
        12,
        imaging_weights_params={**BRIGGS, "per_field_weighting": True},
    )
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    brightest = continuum.brightest_source(primary_beam, SOURCES)
    residual = img_xds.SKY_RESIDUAL.values[0][..., primary_beam > 0.1]
    assert np.abs(residual).max() < 1e-6 * brightest


def test_briggs_weights_come_from_all_data_of_a_channel(
    five_sources, tmp_path, monkeypatch
):
    """Also if a residual update takes the data in parts, here those of the two channels of
    the data in a channel of the image. The density of a part would give other weights."""
    image_params = {
        **five_sources["image_params"],
        "frequency_coords": BAND.reshape(-1, 2).mean(axis=1),
    }
    attach = image_continuum_wide_field._load_continuum_weights_in_place

    def attach_and_check(ps_xdt, image_store, group_name):
        attach(ps_xdt, image_store, group_name)
        for ms_xdt in ps_xdt.values():
            group = ms_xdt.attrs["data_groups"][group_name]
            # The estimated memory of a residual update has room for no larger type.
            assert (
                ms_xdt[group["weight_imaging"]].dtype == ms_xdt[group["weight"]].dtype
            )

    monkeypatch.setattr(
        image_continuum_wide_field, "_load_continuum_weights_in_place", attach_and_check
    )
    found = []
    for n_blocks in (1, 2):
        monkeypatch.setattr(
            image_continuum_wide_field,
            "data_blocks",
            lambda data_selection, _, n=n_blocks: data_blocks(data_selection, n),
        )
        img_xds, _ = image(
            five_sources,
            tmp_path / f"blocks_{n_blocks}.img.zarr",
            0,
            image_params=image_params,
            imaging_weights_params=BRIGGS,
        )
        found.append(img_xds.SKY_RESIDUAL.values)
    assert np.abs(found[0]).max() > 0.1
    np.testing.assert_allclose(found[1], found[0], rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("per_field_weighting", [False, True])
def test_briggs_weights_of_tracks_that_are_joined(tmp_path, per_field_weighting):
    """Measurement Sets that differ only in their times are one in the tasks. Each has its own
    weights in the store, also if the times of the two lie between each other."""
    arguments = continuum.write_wide_field(
        tmp_path,
        SOURCES,
        [("whole", BAND, 9)],
        n_taylor_terms=N_TERMS,
        phase_center={"whole": continuum.phase_centers(9, field.VLA_CENTER)},
    )
    tracks = str(tmp_path / "tracks.ps.zarr")
    whole = xr.open_datatree(
        f"{arguments['ps_store']}/whole", engine="zarr", consolidated=False
    ).load()
    for name, times in (("early", [0, 1, 4, 6]), ("late", [2, 3, 5, 7, 8])):
        for node in whole.subtree:
            part = node.to_dataset(inherit=False).isel(
                time=times, missing_dims="ignore"
            )
            part.drop_encoding().to_zarr(
                tracks, group=f"{name}{node.path}", mode="a", consolidated=False
            )
    attributes = dict(zarr.open_group(arguments["ps_store"], mode="r").attrs)
    zarr.open_group(tracks, mode="r+").attrs.update(attributes)
    zarr.consolidate_metadata(tracks)
    of_store = []
    for number, ps_store in enumerate((arguments["ps_store"], tracks)):
        img_xds, _ = image(
            {**arguments, "ps_store": ps_store},
            tmp_path / f"{number}.img.zarr",
            1,
            imaging_weights_params={
                **BRIGGS,
                "per_field_weighting": per_field_weighting,
            },
        )
        of_store.append(img_xds)
    assert np.abs(of_store[0].SKY_RESIDUAL.values).max() > 0.1
    for name in ("POINT_SPREAD_FUNCTION", "SKY_RESIDUAL"):
        np.testing.assert_allclose(
            of_store[1][name].values, of_store[0][name].values, rtol=0.0, atol=1e-6
        )
