"""The graphs of a continuum image with beam models, for one source, one Taylor term and two
image channels: what they do with the data, with their files and after an error."""

import inspect
import itertools
import shutil

import numpy as np
import pytest
import xarray as xr
import zarr
from astropy.io import fits
from xradio.measurement_set import open_processing_set

import astroviper.node_tasks as node_tasks
from astroviper.distributed_applications.imaging import (
    continuum_wide_field_cycles as cycles,
)
from astroviper.distributed_applications.imaging import image_continuum_single_field
from astroviper.node_tasks.imaging import image_continuum_wide_field as nodes
from astroviper.processing_functions.imaging.normalization.taylor_terms_of_sky import (
    taylor_terms_of_sky,
)
from astroviper.processing_functions.imaging.residual_update import take_model_step
from astroviper.processing_functions.imaging.utils.imaging_dict import Key
from astroviper.utils.io.continuum_cache import CONTINUUM_CACHES
from tests.unit.processing_functions.imaging import exact_small_continuum as continuum
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging.test_model_update_continuum_wide_field import (
    lengthen,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact

PIXEL, STOKES = (38, 47), (1.0, 0.1, -0.06, 0.02)
# The image has the two channels in the middle of the first Measurement Set.
BAND = np.array([2.85e9, 2.95e9, 3.05e9, 3.15e9])
FREQUENCY = BAND[1:3]
CONTROLS = {**continuum.CYCLE_CONTROLS, "max_cycles": 2, "psf_region_size": None}


@pytest.fixture(scope="module")
def one_source(tmp_path_factory):
    """The arguments of the application. Nothing in the second Measurement Set belongs to the
    band of the image."""
    arguments = continuum.write_wide_field(
        tmp_path_factory.mktemp("one_source"),
        ((PIXEL, (STOKES,)),),
        (("first", BAND, 2), ("second", (2.0e9, 2.1e9), 2)),
        n_taylor_terms=1,
    )
    image_params = {**arguments["image_params"], "frequency_coords": FREQUENCY}
    return {
        **arguments,
        "image_params": image_params,
        "deconvolver": "hogbom",
        "cycle_control_params": CONTROLS,
        "image_data_variables_keep": ["sky_model", "sky_residual", "primary_beam"],
        # One task for each graph.
        "thread_info": {"n_threads": 1, "memory_per_thread": 2.0},
    }


def image(arguments, folder, **changes):
    """The images and the record of a run."""
    image_store = str(folder / "field.img.zarr")
    result = image_continuum_single_field(
        **{**arguments, "image_store": image_store, **changes}
    )
    return xr.open_zarr(image_store).load(), result


@pytest.fixture(scope="module")
def run(one_source, tmp_path_factory):
    return image(one_source, tmp_path_factory.mktemp("run"))


def names_in(image_store):
    return set(zarr.open_group(image_store, mode="r", use_consolidated=False))


def assert_same_images(image_xds, expected_xds):
    assert set(image_xds) == set(expected_xds)
    for name, expected in expected_xds.data_vars.items():
        limit = 1e-6 * np.nanmax(abs(expected.values))
        np.testing.assert_allclose(image_xds[name], expected, atol=limit, rtol=0.0)


def test_the_source(run):
    """Two model updates find it. The second Measurement Set takes no part."""
    image_xds, result = run
    error = abs(image_xds.SKY_RESTORED_FLAT_SKY.values[0, 0, :, *PIXEL] - STOKES)
    assert (error < 3e-4).all()
    assert result["n_cycles"] == 2
    assert "weight_sums_xds" not in result


@pytest.fixture
def known_sky(one_source, tmp_path):
    from xradio.image import make_empty_sky_image

    from astroviper.utils.io.image_store import write_zarr_image_store

    params = one_source["image_params"]
    known = make_empty_sky_image(
        phase_center=params["phase_direction"],
        image_size=params["image_size"],
        cell_size=params["cell_size"],
        frequency_coords=FREQUENCY,
        pol_coords=list("IQUV"),
        time_coords=[0],
        do_sky_coords=False,
    )
    sky = np.zeros((1, len(FREQUENCY), 4, *params["image_size"]))
    sky[0, :, :, *PIXEL] = STOKES
    known["SKY"] = (("time", "frequency", "polarization", "l", "m"), sky)
    return write_zarr_image_store(known, str(tmp_path / "sky.img.zarr"))


def test_report_with_a_known_sky_and_no_stored_psf(
    one_source, run, tmp_path, known_sky
):
    from pathlib import Path

    image_xds, result = image(
        one_source, tmp_path, report="html", report_known_sky_image=known_sky
    )
    xr.testing.assert_equal(image_xds, run[0])
    assert "POINT_SPREAD_FUNCTION" not in image_xds
    assert result["report"] is not None
    text = Path(result["report"]).read_text(encoding="utf-8")
    assert "image_continuum_single_field" in text
    assert "local Mueller matrices" in text
    assert "Chi squared divided" in text
    assert "could not be made" not in text
    assert "could not be found" not in text


def test_the_images_do_not_depend_on_the_tasks_and_the_files(
    run, one_source, tmp_path, monkeypatch
):
    """Two tasks side by side, and a sky model that goes from one graph to the next in a file,
    as one of more than 50 MB does."""
    read, files = nodes.read_cache_dataset, set()

    def look(image_store, cache_name, name, *args):
        files.add((cache_name, name))
        return read(image_store, cache_name, name, *args)

    monkeypatch.setattr(nodes, "_LARGEST_IN_GRAPH", 0)
    monkeypatch.setattr(nodes, "read_cache_dataset", look)
    thread_info = {"n_threads": 2, "memory_per_thread": 2.0}
    image_xds, result = image(one_source, tmp_path, thread_info=thread_info)
    assert (result["stage_memory"].n_tasks[["setup", "residual update"]] == 2).all()
    assert {("sky_model", "last_0"), ("sky_model", "last_1")} <= files
    assert_same_images(image_xds, run[0])


def test_the_nodes_get_all_of_their_parameters(one_source, tmp_path, monkeypatch):
    """One that the application leaves out would take its default without a word."""
    compute, missing = cycles.compute_continuum_graph, {}

    def look(**options):
        node, tasks = options["map_node"], options["node_task_data_mapping"]
        given = {*options["cycle_input_params"], *tasks[0]}
        missing[node.__name__] = set(inspect.signature(node).parameters) - given
        return compute(**options)

    monkeypatch.setattr(cycles, "compute_continuum_graph", look)
    controls = {**CONTROLS, "max_cycles": 1, "psf_region_size": 5e-3}
    image(one_source, tmp_path, cycle_control_params=controls, restore=False)
    # The number of the task comes from the graph.
    assert missing == {
        "continuum_wide_field_setup_node": {"task_id"},
        "taylor_region_functions_node": {"task_id"},
        "residual_update_continuum_wide_field_node": {"task_id"},
    }


def test_a_change_that_was_too_long_is_no_other_cycle(
    one_source, tmp_path, monkeypatch
):
    """The only model update goes three times too far. The residual update after it finds this
    and keeps the best part, which is the source itself. One more, which is not counted, makes
    the residual image of what was kept."""
    lengthen(monkeypatch, np.full(4, 3.0))
    controls = {"max_cycles": 1, "polarization_threshold_fraction": 0.0}
    image_xds, result = image(
        one_source, tmp_path, cycle_control_params={**CONTROLS, **controls}
    )
    assert result["n_cycles"] == 1
    fit_xds = result["chi_squared_xds"]
    assert fit_xds.n_model_updates.values.tolist() == [0, 1, 1]
    data, too_long, kept = fit_xds.CHI_SQUARED.sum("image_channel").values
    assert too_long > 2.0 * data and kept < 3e-3 * data
    step = result["residual_statistics"][Key(0, 0, 0)]["model_step"]
    assert np.ravel(step)[-1] < 0.5
    # The model of the image is the sky behind the primary beam.
    sky = (image_xds.SKY_MODEL[0, 0] / image_xds.PRIMARY_BEAM[0, 0]).values[:, *PIXEL]
    assert sky[0] == pytest.approx(STOKES[0], abs=0.01)
    assert result["warnings"] == []


def test_a_run_that_ends_with_an_earlier_sky_model_says_so_once(
    one_source, tmp_path, monkeypatch, caplog
):
    """Every model update finds half of the source and makes it five times too strong, and
    the images do not tell. So the visibilities fit best without a sky model."""
    lengthen(monkeypatch, np.full(4, 5.0))
    monkeypatch.setattr(take_model_step, "_part_to_keep", lambda b_0, b_1: 1.0)
    controls = {**CONTROLS, "refinement_fraction": None}
    image_xds, result = image(one_source, tmp_path, cycle_control_params=controls)
    assert not image_xds.SKY_MODEL.any()
    (warning,) = result["warnings"]
    assert "with the sky model of 0 model updates" in warning
    logged = [record.getMessage() for record in caplog.records]
    assert sum(warning in message for message in logged) == 1
    for polarization in range(4):
        statistics = result["residual_statistics"][Key(0, polarization, 0)]
        assert statistics["stop_description"] == "Imaging cycles diverged"


def test_a_mask_with_pixels_outside_the_beam(one_source, tmp_path):
    mask = np.ones(one_source["image_params"]["image_size"], dtype=bool)
    mask[::3, ::2] = False
    path = tmp_path / "clean.npy"
    np.save(path, mask)
    image_xds, result = image(
        one_source, tmp_path, clean_mask=str(path), primary_beam_limit=0.2
    )
    left = np.count_nonzero(mask & (image_xds.PRIMARY_BEAM.values[0, 0, 0] < 0.2))
    assert 0 < left < mask.sum()
    for fields in result["residual_statistics"].values():
        assert fields["clean_mask_pixels_left_out"] == left
    (warning,) = result["warnings"]
    assert warning.startswith(f"{left} pixels of clean_mask")
    assert "primary_beam_limit=0.2" in warning


def test_a_strong_source_below_the_beam_limit(tmp_path):
    pixel = (24, 23)
    arguments = continuum.write_wide_field(
        tmp_path,
        ((pixel, ((100.0, 0.0, 0.0, 0.0),)),),
        (("first", FREQUENCY, 3),),
        n_taylor_terms=1,
    )
    image_xds, result = image(
        arguments,
        tmp_path,
        deconvolver="hogbom",
        primary_beam_limit=0.7,
        cycle_control_params={**CONTROLS, "max_cycles": 1},
    )
    response = image_xds.PRIMARY_BEAM.values[0, 0, 0, *pixel]
    assert 0.01 < response < 0.7
    fields = result["residual_statistics"][Key(0, 0, 0)]
    assert fields["uncleaned_primary_beam"] == pytest.approx(response)
    assert fields["uncleaned_residual"] == pytest.approx(100 * response, rel=0.02)
    (warning,) = result["warnings"]
    assert "strongest residual of Stokes I" in warning and "ra_dec" in warning


def test_an_error_in_the_middle_of_a_run(one_source, tmp_path, monkeypatch):
    """The caches go, also those that the next graph would have read."""
    append, found = node_tasks.imaging.continuum_wide_field_append_node, []

    def fail(input_data, input_params):
        found.append(names_in(input_params["image_store"]))
        if input_params["number"]:
            raise RuntimeError("the disk is full")
        return append(input_data, input_params)

    monkeypatch.setattr(node_tasks.imaging, "continuum_wide_field_append_node", fail)
    with pytest.raises(RuntimeError, match="the disk is full"):
        image(
            one_source,
            tmp_path,
            imaging_weights_params={"weighting": "briggs", "robust": 0.5},
            cycle_control_params={**CONTROLS, "psf_region_size": 5e-3},
        )
    names = ("imaging_weights", "region_functions", "region_weights", "residual")
    assert {CONTINUUM_CACHES[name]["group"] for name in names} <= found[-1]
    left = zarr.open_group(tmp_path / "field.img.zarr", mode="r")
    assert list(left.group_keys()) == []


def test_image_channels_without_a_valid_sample(one_source, tmp_path):
    """One of the two is enough for the source. Without both the run ends with an error, and
    no cache is left."""
    ps_store = str(shutil.copytree(one_source["ps_store"], tmp_path / "field.ps.zarr"))
    flag = zarr.open_group(ps_store, mode="r+", use_consolidated=False)["first/FLAG"]
    flag[:, :, 1] = True
    image_xds, result = image(one_source, tmp_path, ps_store=ps_store)
    error = abs(image_xds.SKY_RESTORED_FLAT_SKY.values[0, 0, :, *PIXEL] - STOKES)
    assert (error < 3e-4).all()
    n_valid = result["chi_squared_xds"].N_VALID.values[-1]
    assert n_valid[0] == 0 < n_valid[1]

    flag[:] = True
    with pytest.raises(ValueError, match="no selected channel has positive effective"):
        image(one_source, tmp_path, ps_store=ps_store, overwrite=True)
    left = zarr.open_group(tmp_path / "field.img.zarr", mode="r")
    assert list(left.group_keys()) == []


@pytest.mark.parametrize("n_requested", [2, 3])
def test_a_known_source_is_not_in_the_image(n_requested, one_source, tmp_path):
    """The antennas see it through their beams, and nothing of it is left in the data. Its
    spectrum has the channels of the request, also if the image has another number."""
    width = 0.2e9 / n_requested
    requested = 2.9e9 + width * (np.arange(n_requested) + 0.5)
    sources = ((PIXEL, (STOKES,)),)
    # Q and U are relative to north here.
    ((_, stokes),) = continuum.sources_of_channel(
        sources, field.VLA_CENTER, **continuum.WIDE_FIELD
    )(FREQUENCY[0])
    component = {
        "kind": "point",
        "flux": np.tile(field.TO_CORRELATIONS["circular"] @ stokes, (n_requested, 1)),
        "ra_dec": field.source_ra_dec(
            field.VLA_CENTER, PIXEL, *continuum.WIDE_FIELD.values()
        ),
    }
    image_xds, result = image(
        one_source,
        tmp_path,
        image_params={**one_source["image_params"], "frequency_coords": requested},
        sky_components=[component],
        cycle_control_params={**CONTROLS, "threshold": 1e-4},
    )
    assert abs(image_xds.SKY_RESIDUAL).max() < 1e-8
    assert result["n_cycles"] == 0
    assert not image_xds.SKY_MODEL.any()


def test_the_sums_for_the_terms_of_a_known_sky(one_source, tmp_path, known_sky):
    """A deferred comparison with a known sky keeps the sums without making a report."""
    controls = {**CONTROLS, "max_cycles": 0}
    known = known_sky
    image_xds, result = image(
        one_source,
        tmp_path,
        cycle_control_params=controls,
        restore=False,
        report_known_sky_image=known,
    )
    assert result["report"] is None
    assert result["report_arguments"]["known_sky_image"] == known
    place = image_xds.isel(l=[PIXEL[0]], m=[PIXEL[1]])
    terms = taylor_terms_of_sky(
        np.array([[STOKES, STOKES]]),
        place.l.values,
        place.m.values,
        result["weight_sums_xds"],
        result["taylor_normalization_xds"],
    )
    np.testing.assert_allclose(terms, [[STOKES]], rtol=1e-12)


@pytest.mark.parametrize("scope", ["local", "global"])
def test_the_samples_of_a_cell_have_the_same_weight_together(
    scope, one_source, tmp_path
):
    """With uniform weights all cells of the uv plane count alike, those of each image channel
    or those of the whole band. The Processing Set keeps the weights."""
    ps_store = shutil.copytree(one_source["ps_store"], tmp_path / "field.ps.zarr")
    image(
        one_source,
        tmp_path,
        ps_store=str(ps_store),
        imaging_weights_params={"weighting": "uniform", "weighting_scope": scope},
        write_imaging_weights_to_ps=True,
        cycle_control_params={**CONTROLS, "max_cycles": 0},
        restore=False,
    )
    ms_xds = open_processing_set(str(ps_store))["first"].ds.isel(frequency=slice(1, 3))
    name = ms_xds.attrs["data_groups"]["base"]["weight_imaging"]
    in_wavelengths = (
        ms_xds.UVW.values[..., None, :2] * FREQUENCY[:, None] / exact.SPEED_OF_LIGHT
    )
    size, cell = np.array(continuum.WIDE_FIELD["image_size"]), [-1.0, 1.0]
    position = in_wavelengths * size * np.multiply(cell, continuum.WIDE_FIELD["cell"])
    weight = ms_xds[name].values[..., 0]
    used = np.isfinite(weight)
    channel = np.broadcast_to(np.arange(2) * (scope == "local"), weight.shape)
    sums = np.zeros((2, *size))
    for sign in (1, -1):
        cells = np.floor(sign * position + size // 2 + 0.5).astype(int)[used]
        np.add.at(sums, (channel[used], *cells.T), weight[used])
    for cells in sums[: 2 if scope == "local" else 1]:
        filled = cells[cells > 0.0]
        np.testing.assert_allclose(filled, filled.max(), rtol=4e-5)


def test_the_files_of_fits(run, one_source, tmp_path):
    """They take the place of the image store. The restored images have the given beam."""
    beam = [2.2e-3, 1.8e-3, 0.3]
    result = image_continuum_single_field(
        **one_source,
        image_store=str(tmp_path / "field"),
        output_image_format="fits",
        restoring_beam=beam,
    )
    assert result["image"] is None
    assert [path.name for path in tmp_path.iterdir()] == ["field"]
    model = fits.getdata(tmp_path / "field" / "SKY_MODEL.tt0.fits")[0]
    expected = run[0].SKY_MODEL.values.squeeze().transpose(0, 2, 1)
    np.testing.assert_allclose(model, expected, atol=1e-6, rtol=0.0)
    header = fits.getheader(tmp_path / "field" / "SKY_RESTORED_FLAT_SKY.tt0.fits")
    in_degrees = [header[name] for name in ("BMAJ", "BMIN", "BPA")]
    np.testing.assert_allclose(in_degrees, np.degrees(beam), rtol=1e-6)
    assert header["BUNIT"] == "Jy/beam"
    number = fits.getheader(tmp_path / "field" / "N_TAYLOR_TERMS.fits")
    assert "BUNIT" not in number


@pytest.mark.parametrize(
    "options, message",
    [
        ({"beam_models": None, "beam_model_map": None}, "give beam_models"),
        ({"continuum_mode": "mfs"}, "'mfs'"),
        ({"mvc_model_update_approximation": "channel_psf"}, "'channel_psf'"),
        ({"weight_memory_mode": "in_memory"}, "weight_memory_mode .* 'in_memory'"),
        ({"visibility_memory_mode": "in_memory"}, "visibility_memory_mode .* 'in_memory'"),
        ({"wideband_primary_beam_memory_mode": "in_memory"}, "wideband_.* 'in_memory'"),
        ({"cache_directory": "elsewhere"}, "cache_directory .* 'elsewhere'"),
        ({"report":"bad_format"}, "report"),
        ({"report_known_sky_image":123}, "report_known_sky_image"),
        ({"cycle_control_params":{"max_point_sources":1}}, "max_point_sources"),
        ({"clear_cache": False}, "clear_cache .* False"),
        ({"cycle_acceleration": "conjugate_gradient"}, "'conjugate_gradient'"),
        ({"image_params": {"list_dish_diameters": [25.0]}}, "list_dish_diameters"),
        ({"write_visibility_model_to_ps": True}, "write_visibility_model_to_ps"),
        ({"visibility_prediction_params": {"predict": "degrid"}}, "'degrid'"),
        ({"gridder": "aw_projection", "cycle_control_params": {"primary_beam_limit": 5e-3}}, "at least 0.006 with gridder='aw_projection'"),
        ({"cycle_control_params": {"clean_box": (1, 5, 2, 9), "psf_region_size": 1e-3}}, "clean_box"),
        ({"cycle_control_params": {"record_iteration_history": True, "psf_region_size": 1e-3}}, "record_iteration_history"),
        ({"cycle_control_params": {"refinement_fraction": 1.5}}, "refinement_fraction .* 1.5"),
        ({"image_params": {"n_taylor_terms": 3}, "deconvolver": "mtmfs"}, "n_taylor_terms': 3"),
        ({"thread_info": {"n_threads": 1, "memory_per_thread": 0.5}}, "a worker, 0.5 GiB, .* 'setup' needs"),
        ({"beam_model_map": {"N01": 1}}, "no beam model for the antennas"),
    ],
)  # fmt: skip
def test_a_refused_call_leaves_the_old_image(options, message, one_source, tmp_path):
    options = {
        name: {**one_source[name], **value}
        if name in ("image_params", "cycle_control_params")
        else value
        for name, value in options.items()
    }
    image_store = tmp_path / "field.img.zarr"
    xr.Dataset({"SKY": ("l", [1.0])}).to_zarr(image_store)
    with pytest.raises(ValueError, match=message):
        image(one_source, tmp_path, overwrite=True, **options)
    assert list(xr.open_zarr(image_store)) == ["SKY"]


def test_the_tasks_get_about_the_same_work():
    """The channels stay side by side, and no task is empty."""

    def sums(work, n_tasks):
        tasks = cycles._tasks(range(len(work)), n_tasks, work)
        numbers = [task["image_channels"] for task in tasks]
        assert all(numbers) and sum(numbers, []) == list(range(len(work)))
        return [sum(work[number] for number in of_task) for of_task in numbers]

    rng = np.random.default_rng(2)
    for work in (
        [0, 0, 0, 0, 7, 0],
        [5, 1, 1, 1, 5, 5],
        rng.integers(0, 9, 8).tolist(),
    ):
        for n_tasks in range(1, len(work) + 1):
            divisions = itertools.combinations(range(1, len(work)), n_tasks - 1)
            best = min(
                max(sum(part) for part in np.split(np.array(work), ends))
                for ends in divisions
            )
            assert max(sums(work, n_tasks)) == best
