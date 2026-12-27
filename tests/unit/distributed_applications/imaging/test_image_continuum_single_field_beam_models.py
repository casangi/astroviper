"""``image_continuum_single_field`` with the beams of the antennas, on stored visibilities of
the exact interferometer."""

import importlib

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

# The package has the function under the name of its module.
CYCLES = importlib.import_module(
    "astroviper.distributed_applications.imaging.continuum_wide_field_cycles"
)
N_TERMS = 2
SOURCES = tuple((pixel, terms[:N_TERMS]) for pixel, terms in SOURCES)
N_CYCLES = 3


def names_in(image_store):
    return set(zarr.open_group(image_store, mode="r", use_consolidated=False))


@pytest.fixture(scope="module")
def five_sources(tmp_path_factory):
    """The arguments of the application for the field with five sources."""
    folder = tmp_path_factory.mktemp("five_sources")
    arguments = continuum.write_wide_field(folder, SOURCES, n_taylor_terms=N_TERMS)
    np.save(folder / "mask.npy", boxes(SOURCES))
    return {**arguments, "clean_mask": str(folder / "mask.npy")}


@pytest.fixture(scope="module")
def run(five_sources, tmp_path_factory):
    """The first cycles of this field. One beam model is a dataset, the other a path."""
    image_store = str(tmp_path_factory.mktemp("run") / "field.img.zarr")
    _, path = five_sources["beam_models"]
    model = continuum.SCALING_BEAM_MODELS[0]
    changes = {
        "beam_models": [field.beam_dataset(model, "circular", np.inf), path],
        "cycle_control_params": {
            **five_sources["cycle_control_params"],
            "max_cycles": N_CYCLES,
        },
    }
    result = image_continuum_single_field(
        **{**five_sources, **changes},
        image_store=image_store,
        image_data_variables_keep=["sky_model", "sky_residual", "primary_beam"],
    )
    return image_store, result


def test_the_images_are_those_of_the_processing_functions(run, five_sources):
    """One call after the other in one process, without a graph and without files."""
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
    for name in found:
        expected = img_xds[name].values
        np.testing.assert_allclose(
            image_xds[name], expected, atol=1e-6 * np.nanmax(abs(expected)), rtol=0.0
        )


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
    assert result["timing_distributed_application"]["T_total"] > 0.0
