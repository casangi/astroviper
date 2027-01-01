"""``image_continuum_single_field`` with the beams of the antennas, on stored visibilities of
the exact interferometer."""

import numpy as np
import pytest
import xarray as xr
import zarr
from xradio.image import open_image
from xradio.measurement_set import open_processing_set

from astroviper.distributed_applications.imaging import image_continuum_single_field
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
N_CYCLES = 3
N_TASKS = 2


@pytest.fixture(scope="module")
def five_sources(tmp_path_factory):
    """The arguments of the application for the field with five sources, which antennas with
    two beam models and dishes of two sizes observe."""
    folder = tmp_path_factory.mktemp("five_sources")
    arguments = continuum.write_wide_field(folder, SOURCES, n_taylor_terms=N_TERMS)
    np.save(folder / "mask.npy", boxes(SOURCES))
    return {**arguments, "clean_mask": str(folder / "mask.npy")}


@pytest.fixture(scope="module")
def run(five_sources, tmp_path_factory):
    """The first cycles of this field, with two tasks in a graph. One beam model is a
    dataset, the other a path. The scans can have any intent."""
    image_store = str(tmp_path_factory.mktemp("run") / "field.img.zarr")
    _, path = five_sources["beam_models"]
    model = continuum.SCALING_BEAM_MODELS[0]
    changes = {
        "beam_models": [field.beam_dataset(model, "circular", np.inf), path],
        "cycle_control_params": {
            **five_sources["cycle_control_params"],
            "max_cycles": N_CYCLES,
        },
        "thread_info": {"n_threads": N_TASKS, "memory_per_thread": 2.0},
        "scan_intents": None,
    }
    result = image_continuum_single_field(
        **{**five_sources, **changes},
        image_store=image_store,
        image_data_variables_keep=["sky_model", "sky_residual", "primary_beam"],
    )
    return image_store, result


def test_the_images_are_those_of_the_processing_functions(run, five_sources):
    """One call after the other, without tasks and without files. The brightest source has 1
    Jy. The sums of the tasks round in another way, and where the beams are weak their
    matrices make more of it."""
    image_store, result = run
    ps_xdt = open_processing_set(five_sources["ps_store"]).load()
    beam_model_map = five_sources["beam_model_map"]
    add_observation_geometry(ps_xdt, "base", "icrs", 2, beam_model_map)
    img_xds, prepared = continuum.prepare(
        [ps_xdt["first"]],
        five_sources["image_params"],
        beam_models=load_beam_models(five_sources["beam_models"]),
        gridder="anti_alias",
        single_precision_image=True,
        psf_region_size=result["measurement_equation"]["psf_region_size"],
    )
    controls = {"max_cycles": N_CYCLES}
    sky_xds, last = continuum.clean(img_xds, prepared, controls, boxes(SOURCES))
    assert last["stopdesc"] == result["stopdesc"]
    imaging_conclude_continuum_wide_field(
        img_xds,
        prepared["config"]["setup_products"],
        sky_xds,
        restore=True,
        restoration_output="both",
    )
    image_xds = xr.open_zarr(image_store).load()
    found = [name for name, image in image_xds.data_vars.items() if "l" in image.dims]
    assert set(found) == {
        "ALPHA",
        "ALPHA_ERROR",
        "N_TAYLOR_TERMS",
        "PRIMARY_BEAM",
        "SKY_MODEL",
        "SKY_RESIDUAL",
        "SKY_RESTORED_FLAT_NOISE",
        "SKY_RESTORED_FLAT_SKY",
    }
    is_inside = img_xds.PRIMARY_BEAM.values[0, 0, 0] > 0.2
    for name in found:
        images = image_xds[name].values, img_xds[name].values
        np.testing.assert_allclose(*images, atol=2e-5, rtol=0.0)
        images = [values[..., is_inside] for values in images]
        np.testing.assert_allclose(*images, atol=1e-6, rtol=0.0)


def test_what_is_left_of_a_run(run):
    """The caches are gone, and the image tells how it was made."""
    image_store, result = run
    left = zarr.open_group(image_store, mode="r", use_consolidated=False)
    assert list(left.group_keys()) == []
    image = open_image(image_store)
    xr.testing.assert_identical(image.load(), result["image"].load())
    assert image.sizes["frequency"] == 1
    assert image.frequency.item() == continuum.REFERENCE_FREQUENCY
    assert image.taylor_term.values.tolist() == list(range(N_TERMS))
    for name in ("measurement_equation", "taylor_terms", "input_validation"):
        assert image.attrs[name] == result[name]
    for data_group in image.attrs["data_groups"].values():
        images = {
            name
            for role, name in data_group.items()
            if role not in ("date", "description")
        }
        assert images <= set(image.data_vars)


def test_the_record_of_a_run(run, five_sources):
    result = run[1]
    assert result["n_cycles"] == N_CYCLES
    assert result["stopdesc"] == "Reached max_cycles"
    equation = result["measurement_equation"]
    assert [model["name"] for model in equation["beam_models"]] == [
        "synthetic",
        "model",
    ]
    terms = result["taylor_terms"]
    assert terms["n_taylor_terms"] == N_TERMS
    regions = terms["regions"]
    assert regions["psf_region_size"] == equation["psf_region_size"]
    assert len(regions["max_sidelobe"]) == regions["n_psf_region"]

    # One residual update more than model updates, and all unflagged samples in each.
    fit_xds = result["chi_squared_xds"]
    assert fit_xds.n_model_updates.values.tolist() == list(range(N_CYCLES + 1))
    np.testing.assert_allclose(fit_xds.image_frequency, continuum.WIDE_BAND)
    flag = open_processing_set(five_sources["ps_store"])["first"].FLAG.values
    n_valid = 4 * np.count_nonzero(~flag.any(axis=-1), axis=(0, 1))
    np.testing.assert_array_equal(fit_xds.N_VALID, [n_valid] * (N_CYCLES + 1))
    assert (np.diff(fit_xds.CHI_SQUARED.sum("image_channel")) < 0.0).all()

    record = result["deconvolution"]
    for polarization in range(4):
        fields = record[Key(0, polarization, 0)]
        assert len(fields["t_residual_update"]) == N_CYCLES
        assert len(fields["t_model_update"]) == N_CYCLES
    assert [graph["stage"] for graph in result["timing_graphs"]] == [
        "setup",
        "point spread functions of the regions",
        *(f"residual update {number}" for number in range(1, N_CYCLES + 2)),
        "restoration",
    ]
    for name in ("timing_node_tasks", "timing_model_update", "timing_finalization"):
        assert (result[name]["peak_resident_bytes"] > 0).all()
    stages = result["stage_memory"]
    assert (stages.n_tasks[["setup", "residual update"]] == N_TASKS).all()
    measured = stages.peak_resident_bytes.dropna()
    assert len(measured) == len(stages) - 1  # The sums are added in all of the graphs.
    assert (measured > 0).all()
    assert result["timing_distributed_application"]["T_total"] > 0.0


def test_the_faint_pixels_through_the_degridder(tmp_path):
    """The images differ from those with the direct sum by its error. This has no part from
    the pointing errors here, because the degridder takes the mean of two antennas."""
    arguments = continuum.write_wide_field(
        tmp_path, SOURCES, n_taylor_terms=N_TERMS, models=continuum.FIXED_BEAM_MODELS
    )
    controls = {**continuum.CYCLE_CONTROLS, "max_cycles": N_CYCLES}

    def image(name, prediction):
        result = image_continuum_single_field(
            **{**arguments, "cycle_control_params": controls},
            image_store=str(tmp_path / f"{name}.img.zarr"),
            image_data_variables_keep=["sky_model", "sky_residual", "primary_beam"],
            thread_info={"n_threads": N_TASKS, "memory_per_thread": 4.0},
            pointing="phase_center",
            visibility_prediction_params=prediction,
        )
        return result, result["image"].load()

    summed, exact = image("exact", None)
    tolerance, n_dft_pixels = 1e-3, 2
    gridded, found = image(
        "gridded",
        {"n_dft_pixels": n_dft_pixels, "convolution_function_tolerance": tolerance},
    )
    equation = gridded["measurement_equation"]
    assert equation["n_dft_pixels"] == n_dft_pixels
    assert equation["prediction"].endswith("a tolerance of 0.001 for the others")
    assert summed["measurement_equation"]["n_dft_pixels"] == 1_000_000
    # The brightest pixels of any Stokes parameter in the band, here those of Stokes I.
    model = found.SKY_MODEL.values[0].copy()
    brightest = np.argsort(np.abs(model[0, 0]), axis=None)[-n_dft_pixels:]
    model[..., brightest // model.shape[-1], brightest % model.shape[-1]] = 0.0
    assert np.count_nonzero(model[0, 0]) == 2
    for polarization in range(4):
        fields = gridded["residual_statistics"][Key(0, polarization, 0)]
        flux = fields["gridded_model_flux"][-1]
        assert flux == pytest.approx(model[0, polarization].sum(), abs=1e-6)
        # A part of these visibilities. The tolerance is one of the peak of the beam, and at the
        # two pixels the beam has 0.1 and less at the highest frequency.
        assert 0.0 < fields["gridded_prediction_error"] < 10.0 * tolerance
    for name in ("SKY_MODEL", "SKY_RESIDUAL"):
        difference = np.abs(found[name] - exact[name]).max().item()
        assert 0.0 < difference < tolerance * model[0, 0].sum(), name


def test_a_gridder_that_applies_the_beams(five_sources, tmp_path):
    """All blocks of the data use the tables that the setup has made. After ten model updates
    the residual is below 1e-6 of the brightest source, and the restored terms are those of the
    true sky."""
    n_cycles = 10
    result = image_continuum_single_field(
        **{
            **five_sources,
            "cycle_control_params": {
                **five_sources["cycle_control_params"],
                "max_cycles": n_cycles,
            },
        },
        image_store=str(tmp_path / "field.img.zarr"),
        gridder="aw_projection",
        thread_info={"n_threads": N_TASKS, "memory_per_thread": 2.0},
    )
    assert result["n_cycles"] == n_cycles
    assert result["measurement_equation"]["gridder"] == "aw_projection"
    img_xds = result["image"].load()
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    brightest = continuum.brightest_source(primary_beam, SOURCES)
    seen = primary_beam > 0.1
    assert np.abs(img_xds.SKY_RESIDUAL.values[0][..., seen]).max() < 1e-6 * brightest
    found = img_xds.SKY_RESTORED_FLAT_NOISE.values[0]
    error = np.abs(found - continuum.true_restored_terms(img_xds, SOURCES))
    limits = np.array([1e-6, 1e-5]) * brightest
    assert (error[..., seen].max(axis=(1, 2)) < limits).all()


def test_a_larger_restoring_beam_with_regions(tmp_path):
    """A source that is only in the residual keeps its flux density and its spectral index. For
    this the setup makes all orders of the point spread function of the image, also where the
    regions have their own. The antennas are three times as far apart as in the other tests, so
    that the primary beam is nearly the same in the restoring beam."""
    pixel, index = (58, 44), -0.7
    ratio = np.array(continuum.WIDE_BAND) / continuum.REFERENCE_FREQUENCY
    # The polynomial through the power law in all channels.
    vandermonde = np.vander(ratio - 1.0, len(ratio), increasing=True)
    terms = np.linalg.solve(vandermonde, ratio**index)
    stokes = np.array([1.0, 0.1, -0.05, 0.02])
    arguments = continuum.write_wide_field(
        tmp_path,
        ((pixel, np.multiply.outer(terms, stokes)),),
        n_taylor_terms=3,
        stretch=3.0,
    )
    controls = {**continuum.CYCLE_CONTROLS, "threshold": 10.0}
    arguments["cycle_control_params"] = {**controls, "psf_region_size": 1.5e-3}

    def image(**options):
        image_store = str(tmp_path / f"field_{len(options)}.img.zarr")
        result = image_continuum_single_field(
            **arguments, image_store=image_store, **options
        )
        assert result["n_cycles"] == 0
        assert result["taylor_terms"]["regions"]["n_psf_region"] > 1
        return result["image"].load()

    without = image()
    fitted = without.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values.reshape(-1, 3)[0]
    beam = fitted * [1.3, 1.3, 1.0]
    larger = image(restoring_beam=beam.tolist())
    found = larger.BEAM_FIT_PARAMS_SKY_RESTORED.values.reshape(-1, 3)[0]
    np.testing.assert_allclose(found, beam)
    assert [one.sizes["psf_taylor_order"] for one in (without, larger)] == [1, 5]
    assert larger.ALPHA.values[(0, 0, *pixel)] == pytest.approx(index, abs=0.01)
    found, expected = (
        one.SKY_RESTORED_FLAT_SKY.values[(0, 0, slice(None), *pixel)]
        for one in (larger, without)
    )
    np.testing.assert_allclose(found, expected, atol=2e-3)
