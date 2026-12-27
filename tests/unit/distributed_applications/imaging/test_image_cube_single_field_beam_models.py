"""``image_cube_single_field`` with the beams of the antennas, on stored visibilities of
the exact interferometer."""

import functools
import importlib
import re

import numpy as np
import pytest
import toolviper.utils.logger as logger
import xarray as xr
from scipy.constants import speed_of_light
from xradio.measurement_set import open_processing_set

import astroviper.node_tasks.imaging as node_tasks
import astroviper.processing_functions as pf
from astroviper.distributed_applications.imaging import image_cube_single_field
from astroviper.distributed_applications.imaging.image_cube_single_field import (
    calculate_mapping_parallelism_for_cube_imaging,
)
from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.coordinates.observation_geometry import (
    add_observation_geometry,
)
from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_image import (
    aw_projection_sizes,
)
from astroviper.processing_functions.imaging.gridders.gridder_bytes import gridder_bytes
from astroviper.processing_functions.imaging.residual_update.degrid_sky_model import (
    degridder_bytes,
)
from astroviper.processing_functions.simulation.sky_components import (
    sky_components_from_point_source_list,
)
from astroviper.processing_functions.simulation.subtract_sky_components import (
    subtract_sky_components,
)
from astroviper.utils.io.measurement_set_v2 import write_measurement_set_v2
from astroviper.utils.io.measurement_set_v2_input import msv2_engine_available
from tests.unit.processing_functions.imaging import exact_small_field as field

_ENGINE_AVAILABLE, _ENGINE_REASON = msv2_engine_available()
# The package has the function under the name of its module.
APPLICATION = importlib.import_module(
    calculate_mapping_parallelism_for_cube_imaging.__module__
)

KEEP = ["sky_residual", "sky_model", "primary_beam"]
# The first source is subtracted before the imaging.
SOURCES = field.SOURCES[1:]


def image(small_field, image_store, **options):
    """Image the stored field. A task has one thread: with more of them the last bits of
    an image change from run to run."""
    arguments = {
        **small_field,
        "image_store": str(image_store),
        "image_data_variables_keep": KEEP,
        **options,
    }
    result = image_cube_single_field(**arguments)
    return xr.open_zarr(image_store).load(), result


def loaded(small_field, first, second):
    """The stored data with these channels of the two Measurement Sets."""
    ps_xdt = open_processing_set(small_field["ps_store"]).load()
    return {
        "first": ps_xdt["first"].isel(frequency=first),
        "second": ps_xdt["second"].isel(frequency=second),
    }


def assert_exact(img_xds):
    for name, error in field.errors(img_xds, SOURCES).items():
        assert error.max() < 1e-6, name


@pytest.fixture(scope="module")
def run(stored_small_field, tmp_path_factory):
    """The image of the field in two tasks, the answer of the application and the
    arguments of its node tasks. One beam model is a dataset, the other a path."""
    tasks = []
    original = node_tasks.image_cube_single_field

    # GraphVIPER hands over only the arguments that the signature has.
    @functools.wraps(original)
    def node_task(**arguments):
        tasks.append(arguments)
        return original(**arguments)

    _, path = stored_small_field["beam_models"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(node_tasks, "image_cube_single_field", node_task)
        img_xds, result = image(
            stored_small_field,
            tmp_path_factory.mktemp("run") / "field.img.zarr",
            beam_models=[field.beam_dataset(field.BEAM_MODELS[0], "circular"), path],
            find_continuum_first_round=True,
        )
    return img_xds, result, sorted(tasks, key=lambda task: task["task_id"])


def test_the_images_show_the_sky(run):
    img_xds, result, tasks = run
    assert len(tasks) == 2
    assert_exact(img_xds)
    timing_df = result["timing_node_tasks"]
    assert (timing_df["T_observation_geometry"] > 0).all()
    assert (timing_df["T_subtract_sky_components"] > 0).all()


def test_the_image_tells_how_it_was_made(run):
    img_xds, result, _ = run
    record = img_xds.attrs["measurement_equation"]
    assert record == result["measurement_equation"]
    assert record["parallactic_angle_site"] == "array"
    assert [model["name"] for model in record["beam_models"]] == ["synthetic", "model"]
    name, path = result["report_arguments"]["parameters"]["beam_models"]
    assert isinstance(name, str) and name == "synthetic"
    assert path.endswith("dish_1.arm.zarr/model")
    assert img_xds.coordinate_system_info["reference_direction"]["attrs"]["frame"] == (
        "icrs"
    )
    assert {
        name: image.attrs["sky_convention"]
        for name, image in img_xds.data_vars.items()
        if "sky_convention" in image.attrs
    } == {
        "SKY_RESIDUAL": "flat_noise",
        "SKY_MODEL": "flat_noise",
        "SKY_RESTORED": "flat_noise",
        "SKY_RESTORED_PRIMARY_BEAM_CORRECTED": "flat_sky",
    }


def test_the_listed_sources_are_known_sources_for_another_run(
    run, stored_small_field, tmp_path
):
    """The store has them with the flux of the sky, for each channel. The other run
    subtracts them from the data, and nothing is left."""
    img_xds, result, _ = run
    flux, ra_dec = img_xds.POINT_SOURCE_FLUX, img_xds.POINT_SOURCE_RA_DEC
    planes = ("time", "frequency", "polarization")
    assert flux.dims == (*planes, "point_source")
    assert ra_dec.dims == (*planes[:2], "point_source", "sky_dir_label")
    assert flux.dtype == ra_dec.dtype == np.float64
    assert flux.sizes["point_source"] == 100
    assert flux.attrs["units"] == "Jy" and ra_dec.attrs["units"] == "rad"
    assert ra_dec.attrs["frame"] == "icrs"
    assert img_xds.sky_dir_label.values.tolist() == ["ra", "dec"]
    roles = img_xds.attrs["data_groups"]["model"]
    assert roles["point_source_flux"] == "POINT_SOURCE_FLUX"
    assert roles["point_source_ra_dec"] == "POINT_SOURCE_RA_DEC"
    expected = [
        (of_stokes, np.mod(field.source_ra_dec(field.VLA_CENTER, pixel), 2 * np.pi))
        for pixel, of_stokes in sorted(SOURCES, key=lambda source: -source[1][0])
    ]
    for channel in range(2):
        of_channel = {"time": 0, "frequency": channel}
        assert flux.isel(of_channel).notnull().sum() == 4 * len(SOURCES)
        for number, (of_stokes, place) in enumerate(expected):
            np.testing.assert_allclose(
                flux.isel(of_channel).values[:, number], of_stokes, rtol=0, atol=3e-7
            )
            np.testing.assert_allclose(
                ra_dec.isel(of_channel).values[number],
                place,
                rtol=0,
                atol=1e-5 * field.CELL,
            )
        record = result["deconvolution"][0, 0, channel]
        assert record["n_listed_point_sources"][-1] == len(SOURCES)

    known = sky_components_from_point_source_list(img_xds)
    dirty_image, _ = image(
        stored_small_field,
        tmp_path / "subtracted.img.zarr",
        sky_components=[*stored_small_field["sky_components"], *known],
        cycle_control_params={**field.CYCLE_CONTROLS, "max_iter": 0},
        restore=False,
    )
    assert np.abs(dirty_image.SKY_RESIDUAL).max() < 1e-6
    # The list is there, without a source.
    assert dirty_image.POINT_SOURCE_FLUX.isnull().all()


def test_the_bits_are_those_of_the_processing_function(run, stored_small_field):
    """Which channels of the data belong to an image channel is written by hand."""
    (component,) = stored_small_field["sky_components"]
    for channel, first, second in ((0, [0], [0, 1]), (1, [1], [2])):
        ps_xdt = loaded(stored_small_field, first, second)
        add_observation_geometry(
            ps_xdt, "base", "icrs", 2, stored_small_field["beam_model_map"]
        )
        arguments, options = field.image_arguments(
            list(ps_xdt.values()),
            center=field.VLA_CENTER,
            frequency=field.STORED_FREQUENCY[[channel]],
            single_precision_image=True,
            image_data_variables_keep=KEEP,
        )
        frequency = field.STORED_FREQUENCY[channel]
        arguments[1].frequency.attrs["frequency_boundaries"] = {
            str(frequency): [frequency - 0.05e9, frequency + 0.05e9]
        }
        known_source = {**component, "flux": component["flux"][[channel]]}
        subtract_sky_components(
            *arguments[:2], [known_source], options["beam_models"], None, "base"
        )
        pf.imaging.image_cube_single_field(*arguments, **options)
        for name, image in run[0].isel(frequency=[channel]).data_vars.items():
            np.testing.assert_array_equal(image, arguments[1][name], err_msg=name)
            assert image.attrs.get("sky_convention") == arguments[1][name].attrs.get(
                "sky_convention"
            )


def test_the_settings_reach_the_processing_functions(
    stored_small_field, tmp_path, monkeypatch
):
    """The settings that the other tests leave at their defaults, through the application
    and the node task. The baselines get the scale of the aberration before the known source
    is subtracted; the stored ones have none."""
    settings = {"pointing": "phase_center", "parallactic_angle_site": "antenna"}
    beam_params = {"beyond_valid_radius": "zero"}
    prediction = {"predict": "dft"}
    data_effects = ["aberration"]
    given = []

    def subtract(
        ps_xdt, img_xds, sky_components, beam_models, *arguments, kernels=None
    ):
        given.append(arguments[0])
        for ms_name, ms_xdt in ps_xdt.items():
            assert "ARRAY_VELOCITY" in ms_xdt["observation_geometry_xds"]
            stored = xr.open_zarr(
                f"{stored_small_field['ps_store']}/{ms_name}", consolidated=False
            )
            assert np.nanmean(ms_xdt.UVW.values / stored.UVW.values) - 1.0 > 1e-5

    def image_channel(ps_xdt, *arguments, **options):
        given.extend([options["beam_params"], options["visibility_prediction_params"]])
        given.append(options["data_effects"])
        for ms_xdt in ps_xdt.values():
            attrs = ms_xdt["observation_geometry_xds"].attrs
            given.append({name: attrs[name] for name in settings})
        raise InterruptedError

    monkeypatch.setattr(
        "astroviper.processing_functions.simulation.subtract_sky_components"
        ".subtract_sky_components",
        subtract,
    )
    monkeypatch.setattr(pf.imaging, "image_cube_single_field", image_channel)
    with pytest.raises(InterruptedError):
        image(
            stored_small_field,
            tmp_path / "none.img.zarr",
            n_mapping_parallelism={"frequency": 1},
            beam_params=beam_params,
            visibility_prediction_params=prediction,
            data_effects=data_effects,
            **settings,
        )
    assert given == [
        beam_params,
        beam_params,
        prediction,
        data_effects,
        settings,
        settings,
    ]


@pytest.mark.parametrize(
    "stokes, frequency, n_channel",
    [("IQUV", field.STORED_FREQUENCY, 2), ("IV", np.array([2.98e9, 3.03e9]), 1)],
)
def test_the_parallelism_counts_the_visibilities(
    stored_small_field, tmp_path, monkeypatch, stokes, frequency, n_channel
):
    """The first image channel of the field has the most of them: 7 times of 28 baselines
    in one channel and 5 times of 15 baselines in two. In the other image it is the second
    one, with one channel of both sets, and other data are left out. The store has 8 + 4 + 1
    bytes for each of the four correlations of a sample, and 24 for the coordinates of a
    baseline."""
    image_params = {
        **stored_small_field["image_params"],
        "polarization_coords": list(stokes),
        "frequency_coords": frequency,
    }
    seen = []

    def mapping(*_, bytes_beside_images, **__):
        seen.append(bytes_beside_images["visibilities"])
        raise InterruptedError

    monkeypatch.setattr(
        APPLICATION, "calculate_mapping_parallelism_for_cube_imaging", mapping
    )
    with pytest.raises(InterruptedError):
        image(stored_small_field, tmp_path / "none.img.zarr", image_params=image_params)
    n_sample = 7 * 28 + 5 * 15 * n_channel
    coordinates = 24 * (7 * 28 + 5 * 15)
    stored = 13 * 4 * n_sample + coordinates
    used = 13 * len(stokes) * n_sample + coordinates
    assert seen == [(int(2.3 * stored), int(2.2 * used))]


@pytest.fixture(scope="module")
def field_of_fixed_beams(tmp_path_factory):
    """The field with beams that do not depend on the elevation, as the tables with the
    Jones matrices need it."""
    return field.write_small_field(
        tmp_path_factory.mktemp("fixed_beams"), field.FIXED_BEAM_MODELS
    )


@pytest.mark.parametrize(
    "gridder, mueller_selection, prediction, limit",
    [
        ("aw_projection", None, None, 1e-6),
        # The degridder predicts the faintest of the three sources, if all are on pixels.
        (
            "a_projection",
            list(range(16)),
            {"n_dft_pixels": 2, "convolution_function_tolerance": 1e-3},
            4e-3,
        ),
    ],
)
def test_the_gridders_with_the_beams(
    field_of_fixed_beams, tmp_path, gridder, mueller_selection, prediction, limit
):
    img_xds, result = image(
        field_of_fixed_beams,
        tmp_path / "field.img.zarr",
        gridder=gridder,
        gridding_kernel_params={"mueller_selection": mueller_selection},
        visibility_prediction_params=prediction,
        cycle_control_params={
            **field.CYCLE_CONTROLS,
            "threshold": limit / 10,
            "max_point_sources": 100 if prediction is None else 0,
        },
    )
    for name, error in field.errors(img_xds, SOURCES).items():
        assert error.max() < limit, name
    record = result["measurement_equation"]
    assert record["gridder"] == gridder
    assert ("degridder" in record["prediction"]) == (prediction is not None)
    assert ("POINT_SOURCE_FLUX" in img_xds) == (prediction is None)
    for plane, fields in result["deconvolution"].items():
        flux = 0.0 if prediction is None else SOURCES[-1][1][plane.pol]
        found = fields["gridded_model_flux"][-1]
        assert abs(found) <= abs(flux) and (found == 0.0) == (flux == 0.0)


def test_the_parallelism_counts_the_tables_of_the_beams(
    field_of_fixed_beams, tmp_path, monkeypatch
):
    """Once for a task. The first image channel has data at two frequencies. The gridder has
    no uv planes while the degridder works."""
    seen = []

    def mapping(*_, bytes_beside_images, degridder_bytes, **__):
        parts = ("gridder", "tables of the beams")
        seen.extend(bytes_beside_images[part] for part in parts)
        seen.append(degridder_bytes)
        raise InterruptedError

    monkeypatch.setattr(
        APPLICATION, "calculate_mapping_parallelism_for_cube_imaging", mapping
    )
    with pytest.raises(InterruptedError):
        image(
            field_of_fixed_beams,
            tmp_path / "none.img.zarr",
            gridder="aw_projection",
            gridding_kernel_params={"mueller_selection": [0, 5, 10, 15]},
            visibility_prediction_params={
                "n_dft_pixels": 0,
                "convolution_function_tolerance": 1e-3,
            },
            thread_info={"n_threads": 1, "memory_per_thread": 100.0},
        )
    lowest = field.STORED_FREQUENCY[:1]
    img_xds = field.empty_image(field.CORRELATIONS["circular"], frequency=lowest)
    models = pack_beam_models(
        [field.beam_dataset(model, "circular") for model in field.FIXED_BEAM_MODELS],
        lowest,
        beyond_valid_radius="extrapolate",
    )
    center = np.zeros((1, 2))
    n_uv, table = aw_projection_sizes(img_xds, center, models, 4)
    # 7 times of 28 baselines have one channel, and 5 times of 15 baselines two.
    visibilities = (7 * 28 + 5 * 15, 2, 4)
    shapes = (1, 1, 4, 48, 64), np.complex64, n_uv, visibilities
    options = {"has_jones_matrices": True, "to_stokes": True}
    of_image, _ = gridder_bytes("aw_projection", *shapes, **options)
    of_degridder = degridder_bytes(img_xds, center, models, 1e-3, visibilities, 2)
    # The products of the Jones matrices take 0.1 GiB. Two sky models have at most 12 bytes
    # for each pixel of the four planes.
    of_table = int(1.2 * table) + int(0.1 * 1024**3)
    of_models = 2 * 4 * 48 * 64 * 12
    assert of_degridder > of_image
    assert seen == [(0, of_image), (0, of_table), of_degridder - of_image + of_models]


def test_a_degridder_that_does_not_fit_is_no_error(monkeypatch):
    """A sky model with few pixels needs none: a task then gets one channel."""
    warnings = []
    monkeypatch.setattr(logger, "warning", warnings.append)
    img_xds = field.empty_image(list("IQUV"), frequency=3e9 + 1e6 * np.arange(8))

    def n_task(**memory):
        return calculate_mapping_parallelism_for_cube_imaging(
            img_xds,
            True,
            None,
            {"n_threads": 1, "memory_per_thread": 2.0},
            fft_padding=1.2,
            **memory,
        )

    assert n_task() == n_task(degridder_bytes=2**30) == 4 and not warnings
    # The two never work at the same time.
    assert n_task(degridder_bytes=2**30, deconvolver_bytes=2**30) == 4 and not warnings
    assert n_task(degridder_bytes=2**31) == 8
    assert "The degridder needs up to 2 GiB" in warnings[0]
    with pytest.raises(AssertionError, match="Not enough cluster memory"):
        n_task(bytes_beside_images={"gridder": (0, 2**31)})


def test_one_task_that_reads_with_xradio(run, stored_small_field, tmp_path):
    one_task, _ = image(
        stored_small_field,
        tmp_path / "one_task.img.zarr",
        io_engine="xradio",
        n_mapping_parallelism={"frequency": 1},
    )
    xr.testing.assert_equal(one_task, run[0][list(one_task.data_vars)])


def test_the_order_of_the_correlations(stored_small_field, tmp_path):
    """The images are the same if one of the two Measurement Sets has another order."""
    ps_xdt = open_processing_set(stored_small_field["ps_store"]).load()
    ps_xdt["second"] = ps_xdt["second"].isel(polarization=[3, 1, 0, 2])
    ps_xdt.to_zarr(tmp_path / "other.ps.zarr")
    expected, found = (
        image(
            stored_small_field,
            tmp_path / f"{number}.img.zarr",
            cycle_control_params={**field.CYCLE_CONTROLS, "max_cycles": 2},
            single_precision_image=False,
            **options,
        )[0]
        for number, options in enumerate(
            ({}, {"ps_store": str(tmp_path / "other.ps.zarr")})
        )
    )
    assert expected.POINT_SOURCE_FLUX.notnull().any()
    xr.testing.assert_allclose(found, expected, rtol=1e-9, atol=1e-12)


def test_a_node_task_alone(run, stored_small_field, tmp_path):
    """It writes its whole image, completes the settings as the application does, and does
    not change data that it is given. Its second image channel has no data of its own and
    is made from all data of the task, here those of the first. The statistics of a dirty
    image, which has no mask, are those at or above ``primary_beam_limit``."""
    img_xds, result, (_, arguments) = run
    limit = arguments["cycle_control_params"]["primary_beam_limit"]
    assert limit == result["find_continuum_first_round"]["primary_beam_limit"] == 0.05
    frequency = field.STORED_FREQUENCY[1] + np.array([0.0, 0.2e9])
    (component,) = arguments["sky_components"]
    input_data = loaded(stored_small_field, [1], [2])
    before = {name: ms_xdt.copy(deep=True) for name, ms_xdt in input_data.items()}
    image_store = str(tmp_path / "alone.img.zarr")
    task = {
        "input_data": input_data,
        "task_coords": {"frequency": {"data": frequency, "slice": slice(0, 2)}},
        "sky_components": [{**component, "flux": component["flux"][:, [0, 0]]}],
        "cycle_control_params": field.CYCLE_CONTROLS,
        "image_store": image_store,
        "graph_mode": False,
        "input_checked": False,
    }
    node_tasks.image_cube_single_field(**{**arguments, **task})
    alone = xr.open_zarr(image_store).load()
    assert_exact(alone)
    for name, expected in img_xds.data_vars.items():
        np.testing.assert_array_equal(alone[name][:, 0], expected[:, 1], err_msg=name)
    for name, ms_xdt in before.items():
        xr.testing.assert_equal(input_data[name], ms_xdt)
    task["cycle_control_params"] = {**field.CYCLE_CONTROLS, "max_iter": 0}
    task["image_store"] = str(tmp_path / "dirty.img.zarr")
    dirty = node_tasks.image_cube_single_field(**{**arguments, **task})
    statistics = dirty["image_statistics"]["sky_residual"]
    assert statistics.attrs["mask_source"] == "PRIMARY_BEAM >= 0.05"


@pytest.fixture
def warnings_of_a_dirty_image(stored_small_field, tmp_path, monkeypatch):
    """A function that makes only the dirty image and gives it and the logged warnings."""
    messages = []
    monkeypatch.setattr(logger, "warning", lambda text, **_: messages.append(text))

    def run(**options):
        messages.clear()
        img_xds, _ = image(
            stored_small_field,
            tmp_path / "field.img.zarr",
            overwrite=True,
            cycle_control_params={**field.CYCLE_CONTROLS, "max_iter": 0},
            restore=False,
            **options,
        )
        return img_xds, list(messages)

    return run


def test_pixels_of_the_clean_mask_without_a_beam(warnings_of_a_dirty_image, tmp_path):
    """A warning for both tasks, with the number of the channel that has more of them."""
    clean_mask = str(tmp_path / "mask.npy")
    np.save(clean_mask, np.ones(field.IMAGE_SIZE))
    img_xds, messages = warnings_of_a_dirty_image(
        clean_mask=clean_mask, beam_params={"beyond_valid_radius": "zero"}
    )
    without_beam = (img_xds.PRIMARY_BEAM.isel(time=0, polarization=0) < 5e-3).sum(
        ("l", "m")
    )
    assert 0 < without_beam[0] < without_beam[1]
    (message,) = (text for text in messages if "clean_mask" in text)
    assert message.startswith(f"{without_beam[1].item()} pixels ")
    assert "in image channel 1," in message


def test_samples_beyond_the_uv_grid(warnings_of_a_dirty_image, stored_small_field):
    """The warning has their share, and the cell with which there are none."""
    (component,) = stored_small_field["sky_components"]

    def warnings_of(cell):
        _, messages = warnings_of_a_dirty_image(
            image_params={
                **stored_small_field["image_params"],
                "frequency_coords": field.STORED_FREQUENCY[1:],
                "cell_size": np.array([-cell, cell]),
            },
            sky_components=[{**component, "flux": component["flux"][1:]}],
        )
        return [text for text in messages if "uv grid" in text]

    cell = 1.5 * field.CELL
    (message,) = warnings_of(cell)
    # The nearest point of the grid must be at least 4 points, half of the kernel, from
    # its edge.
    n_uv = np.array([60, 80])
    uv = np.concatenate(
        [
            ms_xdt.UVW.values[..., :2].reshape(-1, 2) * ms_xdt.frequency.item()
            for ms_xdt in loaded(stored_small_field, [1], [2]).values()
        ]
    )
    uv /= speed_of_light
    nearest = np.floor(uv * [cell, -cell] * n_uv + n_uv // 2 + 0.5)
    outside = np.any((nearest < 4) | (nearest >= n_uv - 4), axis=1)
    assert f" {outside.sum()} samples ({outside.mean():.3%} of the samples," in message
    largest_cell = float(re.search(r"cell_size of at most (\S+) rad", message)[1])
    assert field.CELL < largest_cell < cell
    assert warnings_of(largest_cell) == []


@pytest.mark.parametrize(
    "options, message",
    [
        ({"beam_models": None, "input_checked": False}, "beam_model_map"),
        ({"beam_model_map": {"N01": 1}}, "no beam model for the antennas"),
    ],
)
def test_wrong_settings_stop_a_node_task(options, message, run):
    """They are not a failed read, after which a run goes on without the task."""
    with pytest.raises(ValueError, match=message):
        node_tasks.image_cube_single_field(**{**run[2][0], **options})


@pytest.mark.skipif(not _ENGINE_AVAILABLE, reason=_ENGINE_REASON or "no open_msv2")
def test_a_measurement_set_v2(stored_small_field, tmp_path):
    """XRADIO gives other names to its antennas; a list needs no names. The length of an
    integration comes from the column ``EXPOSURE``: here the Earth hardly turns in it."""
    from arcae.lib.arrow_tables import Table

    ps_store, beam_model_map = (
        stored_small_field[name] for name in ("ps_store", "beam_model_map")
    )
    antennas = open_processing_set(ps_store)["first"]["antenna_xds"].antenna_name.values
    path = write_measurement_set_v2(ps_store, str(tmp_path / "first.ms"), "first")
    with Table.from_filename(path, readonly=False) as main:
        main.putcol("EXPOSURE", np.full(main.nrow(), 1e-3))
    image_params = {
        **stored_small_field["image_params"],
        "frequency_coords": [3.03e9],
    }
    (component,) = stored_small_field["sky_components"]
    img_xds, _ = image(
        stored_small_field,
        tmp_path / "first.img.zarr",
        ps_store=path,
        scan_intents=None,
        image_params=image_params,
        beam_model_map=[beam_model_map[name] for name in antennas],
        sky_components=[{**component, "flux": component["flux"][:1]}],
        data_effects=["integration_time"],
    )
    assert_exact(img_xds)


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"beam_model_map": [0, 1, 0, 0, 1, 1, 0, 0]}, ValueError, "beam_model_map"),
        ({"beam_model_map": {"N01": 1}}, ValueError, "no beam model for the antennas"),
        ({"beam_models": ["none.arm.zarr", "none.arm.zarr"]}, FileNotFoundError, "none.arm"),
        ({"beam_models": None}, ValueError, "beam_model_map"),
        ({"primary_beam_params": {}}, ValueError, "primary_beam_params"),
        ({"sky_components": [{"kind": "point", "flux": np.ones((3, 4)), "ra_dec": [4.9, 0.3]}]}, ValueError, "flux"),
    ],
)  # fmt: skip
def test_a_refused_call_leaves_the_old_image(
    options, error, message, stored_small_field, tmp_path
):
    image_store = tmp_path / "old.img.zarr"
    xr.Dataset({"SKY": ("l", [1.0])}).to_zarr(image_store)
    with pytest.raises(error, match=message):
        image(stored_small_field, image_store, overwrite=True, **options)
    assert list(xr.open_zarr(image_store)) == ["SKY"]
