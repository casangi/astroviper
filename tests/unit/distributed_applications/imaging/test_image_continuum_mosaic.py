"""``image_continuum_mosaic`` on stored visibilities of the exact interferometer: 3 x 3 phase
centres in two Measurement Sets, and integrations of a place 3 degrees away, with data of 100
Jy, that no task may use."""

import os

import numpy as np
import pytest
import xarray as xr
import zarr
from toolviper.utils.parameter import ParameterError
from xradio.image import open_image
from xradio.measurement_set import open_processing_set

from astroviper.distributed_applications.imaging import image_continuum_mosaic
from astroviper.processing_functions.coordinates.observation_geometry import (
    add_observation_geometry,
)
from astroviper.processing_functions.imaging.imaging_conclude_continuum_wide_field import (
    imaging_conclude_continuum_wide_field,
)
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


def image(arguments, image_store, max_cycles, **options):
    controls = {**arguments["cycle_control_params"], "max_cycles": max_cycles}
    result = image_continuum_mosaic(
        **{**arguments, "cycle_control_params": controls, **options},
        image_store=str(image_store),
        thread_info={"n_threads": N_TASKS, "memory_per_thread": 2.0},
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
    of_set = of_set.sel(measurement_set=["first", "second", "away"])
    of_second = np.zeros(8, dtype=int)
    of_second[SECOND_BAND] = 9
    np.testing.assert_array_equal(of_set.N_TIME_USED, [[9] * 8, of_second, [0] * 8])
    np.testing.assert_array_equal(of_set.N_TIME_OUTSIDE_IMAGE, [N_AWAY, 0, N_AWAY])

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


def test_what_a_mosaic_refuses(five_sources, tmp_path):
    """Before anything is written."""
    image_store = tmp_path / "none.img.zarr"
    far_away = np.add(field.VLA_CENTER, [0.0, np.radians(-3.0)])
    of_image = {**five_sources["image_params"], "phase_direction": far_away}
    for changes, error, message in (
        ({"gridder": "w_projection"}, ParameterError, None),
        ({"beam_models": None}, ParameterError, None),
        (
            {"imaging_weights_params": {"weighting": "briggs", "robust": 0.5}},
            NotImplementedError,
            "natural",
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
