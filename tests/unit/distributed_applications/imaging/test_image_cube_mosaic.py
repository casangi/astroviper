"""``image_cube_mosaic`` on stored visibilities of the exact interferometer: 3 x 3 phase
centres, one Measurement Set that scans, and integrations of a place 3 degrees away, with
data of 100 Jy, that no task may use."""

import functools
import inspect
import pathlib
import sys

import numpy as np
import pytest
import xarray as xr
import zarr
from toolviper.utils.parameter import ParameterError
from xradio.measurement_set import open_processing_set

import astroviper.node_tasks.imaging as node_tasks
import astroviper.processing_functions as pf
from astroviper.distributed_applications.imaging import driver_steps, image_cube_mosaic
from astroviper.distributed_applications.imaging.image_cube_mosaic import make_report
from astroviper.node_tasks import load_data
from astroviper.processing_functions.coordinates.observation_geometry import (
    add_observation_geometry,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.simulation.subtract_sky_components import (
    subtract_sky_components,
)
from astroviper.processing_functions.visibility_prediction.data_effects import (
    add_data_effects,
)
from astroviper.utils.io.measurement_set_v2 import write_measurement_set_v2
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging import exact_small_mosaic as mosaic
from tests.unit.processing_functions.visibility_prediction.test_data_effects import (
    OF_SMOOTHED_CHANNELS,
)

# The images that the application keeps if nothing else is asked for.
KEEP = (
    inspect.signature(image_cube_mosaic).parameters["image_data_variables_keep"].default
)
# The first source is subtracted before the imaging.
SOURCES = mosaic.SOURCES[1:]


@pytest.fixture(scope="module")
def small_mosaic(tmp_path_factory):
    """The known source has its Stokes parameters in place of its correlations."""
    arguments = mosaic.write_small_mosaic(tmp_path_factory.mktemp("small_mosaic"))
    (component,) = arguments["sky_components"]
    del component["flux"]
    component["stokes"] = field.SPECTRUM[:, None] * mosaic.SOURCES[0][1]
    return arguments


def image(small_mosaic, image_store, **options):
    """Image the stored mosaic. A task has one thread: with more of them the last bits of
    an image change from run to run."""
    arguments = {
        **small_mosaic,
        "image_store": str(image_store),
        "image_data_variables_keep": KEEP,
        **options,
    }
    result = image_cube_mosaic(**arguments)
    return xr.open_zarr(image_store).load(), result


def assert_exact(img_xds):
    for name, error in field.errors(img_xds, SOURCES).items():
        assert error.max() < 1e-6, name


@pytest.fixture(scope="module")
def run(small_mosaic, tmp_path_factory):
    """The image of the mosaic in two tasks, the answer of the application and the
    arguments of its node tasks. One beam model is a dataset, the other a path."""
    tasks = []
    original = node_tasks.image_cube_mosaic

    # GraphVIPER hands over only the arguments that the signature has.
    @functools.wraps(original)
    def node_task(**arguments):
        tasks.append(arguments)
        return original(**arguments)

    _, path = small_mosaic["beam_models"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(node_tasks, "image_cube_mosaic", node_task)
        img_xds, result = image(
            small_mosaic,
            tmp_path_factory.mktemp("run") / "mosaic.img.zarr",
            beam_models=[field.beam_dataset(field.BEAM_MODELS[0], "circular"), path],
        )
    return img_xds, result, sorted(tasks, key=lambda task: task["task_id"])


def test_the_images_show_the_sky(run):
    img_xds, result, tasks = run
    assert len(tasks) == 2
    assert_exact(img_xds)
    assert not [name for name, image in img_xds.items() if image.isnull().all()]
    timing_df = result["timing_node_tasks"]
    for step in (
        "T_observation_geometry",
        "T_subtract_sky_components",
        "T_join_measurement_sets",
    ):
        assert (timing_df[step] > 0).all(), step


def test_the_answer_tells_how_the_image_was_made(run):
    img_xds, result, tasks = run
    record = img_xds.attrs["measurement_equation"]
    assert record == result["measurement_equation"]
    np.testing.assert_allclose(record["tangent_point_ra_dec"], field.VLA_CENTER)
    assert record["tangent_point_frame"] == "icrs"
    # The place away from the image does not count.
    assert record["n_phase_center"] == 9
    assert record["n_time_outside_image"] == 5
    assert result["report_arguments"]["parameters"]["gridder"] == "aw_projection"
    # Half the width of the beam. Both tasks have regions of the same size.
    size = record["psf_region_size"]
    assert size == pytest.approx(7.0 * field.ARCMIN, rel=0.1)
    assert {task["cycle_control_params"]["psf_region_size"] for task in tasks} == {size}
    of_planes = result["deconvolution"].values()
    assert {plane["n_psf_region"] for plane in of_planes} == {record["n_psf_region"]}
    assert record["n_psf_region"] == 16

    centers = result["phase_centers"]
    of_set = centers.N_TIME_USED.groupby("measurement_set").sum()
    assert of_set.measurement_set.values.tolist() == ["first", "second"]
    # In each of the two channels.
    np.testing.assert_array_equal(of_set, [[18, 18], [18, 18]])
    # The same one in two Measurement Sets.
    assert centers.n_phase_center_outside_image == 1
    assert centers.n_time_outside_image == record["n_time_outside_image"]
    np.testing.assert_allclose(
        np.unique(centers.PHASE_CENTER_RA_DEC.values, axis=0),
        np.unique(mosaic.phase_centers(field.VLA_CENTER), axis=0),
        atol=1e-12,
    )
    assert {
        name: [image.attrs.get(key) for key in ("type", "units", "sky_convention")]
        for name, image in img_xds.data_vars.items()
        if {"l", "m"} <= set(image.dims)
    } == {
        "SKY_RESIDUAL": ["sky", "Jy/beam", "flat_noise"],
        "SKY_MODEL": ["sky", "Jy/pixel", "flat_noise"],
        "SKY_RESTORED": ["sky", "Jy/beam", "flat_noise"],
        "SKY_RESTORED_PRIMARY_BEAM_CORRECTED": ["sky", "Jy/beam", "flat_sky"],
        "POINT_SPREAD_FUNCTION": ["point_spread_function", None, None],
        "PRIMARY_BEAM": ["primary_beam", None, None],
    }


def test_the_bits_are_those_of_the_processing_function(run, small_mosaic):
    """Which integrations are left out, and which channels of the data belong to an image
    channel, is written by hand. Nothing of the third Measurement Set is used."""
    stored = open_processing_set(small_mosaic["ps_store"]).load()
    (component,) = small_mosaic["sky_components"]
    for channel, first, second in ((0, [0], [0, 1]), (1, [1], [2])):
        ps_xdt = {
            "first": stored["first"].isel(frequency=first, time=slice(0, 18)),
            "second": stored["second"].isel(frequency=second),
        }
        add_observation_geometry(
            ps_xdt, "base", "icrs", 2, small_mosaic["beam_model_map"]
        )
        arguments, options = field.image_arguments(
            list(ps_xdt.values()),
            center=field.VLA_CENTER,
            frequency=field.STORED_FREQUENCY[[channel]],
            image_size=mosaic.IMAGE_SIZE,
            single_precision_image=True,
            image_data_variables_keep=KEEP,
        )
        frequency = field.STORED_FREQUENCY[channel]
        arguments[1].frequency.attrs["frequency_boundaries"] = {
            str(frequency): [frequency - 0.05e9, frequency + 0.05e9]
        }
        stokes = component["stokes"][[channel]]
        known_source = {
            "kind": "point",
            "ra_dec": component["ra_dec"],
            "flux": stokes @ field.TO_CORRELATIONS["circular"].T,
        }
        subtract_sky_components(
            *arguments[:2], [known_source], options["beam_models"], None, "base"
        )
        pf.imaging.image_cube_mosaic(*arguments, **options)
        for name, image in run[0].isel(frequency=[channel]).data_vars.items():
            np.testing.assert_array_equal(image, arguments[1][name], err_msg=name)


def test_the_divergence_limit_of_the_deconvolver(small_mosaic, tmp_path, monkeypatch):
    """The default of the beam models."""
    limits = []

    class Deconvolver(DECONVOLVERS["hogbom"]):
        @staticmethod
        def deconvolve(deconvolve_params, **_):
            limits.append(deconvolve_params["max_iter_divergence"])
            raise InterruptedError

    monkeypatch.setitem(DECONVOLVERS, "hogbom", Deconvolver)
    with pytest.raises(InterruptedError):
        image(
            small_mosaic,
            tmp_path / "none.img.zarr",
            n_mapping_parallelism={"frequency": 1},
        )
    assert limits == [10]


def test_one_task_that_reads_with_xradio(run, small_mosaic, tmp_path):
    one_task, _ = image(
        small_mosaic,
        tmp_path / "one_task.img.zarr",
        io_engine="xradio",
        n_mapping_parallelism={"frequency": 1},
    )
    xr.testing.assert_equal(one_task, run[0][list(one_task.data_vars)])


@pytest.fixture(scope="module")
def survey(small_mosaic, tmp_path_factory):
    """8 of 40 integrations look at the image, in two groups. A processing set."""
    ps_store = str(tmp_path_factory.mktemp("survey") / "survey.ps.zarr")
    phase_center = np.tile(np.add(field.VLA_CENTER, [0.0, np.radians(3.0)]), (40, 1))
    of_image = mosaic.phase_centers(field.VLA_CENTER)[[0, 2, 6, 8]]
    phase_center[10:14] = phase_center[25:29] = of_image
    antennas = ["N01", "W03", "E02", "N04", "W05"]
    field.write_measurement_set(
        ps_store,
        "all",
        {name: small_mosaic["beam_model_map"][name] for name in antennas},
        field.STORED_FREQUENCY,
        40,
        phase_center,
        sources=mosaic.SOURCES,
        image_size=mosaic.IMAGE_SIZE,
    )
    zarr.consolidate_metadata(ps_store)
    return ps_store


def write_changed(ps_store, ms_name, change, path):
    """Write a processing set of the Measurement Set ``change(ms_xdt)`` alone."""
    stored = open_processing_set(ps_store).load()
    changed = xr.DataTree.from_dict({ms_name: change(stored[ms_name].copy())})
    changed.attrs = stored.attrs
    changed.to_zarr(path)
    return path


def exchange_scans(ms_xdt):
    """The integrations of the last scan before those of the second one. The pointing table
    stays as it is."""
    pointing_xds = ms_xdt["pointing_xds"].to_dataset().rename(time="time_pointing")
    del ms_xdt["pointing_xds"]
    ms_xdt = ms_xdt.isel(time=np.r_[:8, 20:40, 8:20])
    ms_xdt["pointing_xds"] = xr.DataTree(pointing_xds)
    return ms_xdt


@pytest.mark.parametrize(
    "data, pointing, n_sample",
    # One integration more on both sides, and one more sample of the pointing table.
    [
        ("processing_set", "pointing_table", 16),
        ("processing_set", "phase_center", None),
        ("exchanged_scans", "pointing_table", 16),
        ("msv2", "pointing_table", 16),
    ],
)
def test_a_task_loads_only_what_its_image_uses(
    data, pointing, n_sample, small_mosaic, survey, tmp_path, monkeypatch
):
    """The images are the same numbers as those of tasks that load all integrations, also
    with the motion of the antennas, which needs the integrations beside those that are
    used."""
    effects = ["integration_time"]
    if pointing == "pointing_table":
        effects.append("beam_motion")
    options = {}
    if data == "exchanged_scans":
        path = str(tmp_path / "exchanged.ps.zarr")
        survey = write_changed(survey, "all", exchange_scans, path)
    if data == "msv2":
        pytest.importorskip("arcae")
        path = str(tmp_path / "survey.ms")
        write_measurement_set_v2(survey, path)
        beam_model_map = {  # antenna_station
            f"{name}_{name}": number
            for name, number in small_mosaic["beam_model_map"].items()
        }
        options = {"scan_intents": None, "beam_model_map": beam_model_map}
        survey = path
    loaded = []
    load = load_data.load_processing_set

    def load_processing_set(*args, **kwargs):
        ps_xdt = load(*args, **kwargs)
        (ms_xdt,) = ps_xdt.children.values()
        n_loaded = None
        if "pointing_xds" in ms_xdt.children:
            beam = ms_xdt["pointing_xds"].POINTING_BEAM
            n_loaded = beam.sizes[beam.dims[0]]
        loaded.append((ms_xdt.sizes["time"], n_loaded))
        return ps_xdt

    monkeypatch.setattr(load_data, "load_processing_set", load_processing_set)

    def image_survey(name):
        img_xds, result = image(
            small_mosaic,
            tmp_path / f"{name}.img.zarr",
            ps_store=survey,
            sky_components=None,
            pointing=pointing,
            data_effects=effects,
            cycle_control_params={**field.CYCLE_CONTROLS, "max_cycles": 1},
            **options,
        )
        assert result["measurement_equation"]["n_time_outside_image"] == 32
        return img_xds

    img_xds = image_survey("part")
    assert loaded == [(12, n_sample)] * 2
    monkeypatch.setattr(driver_steps, "select_integrations", lambda *_, **__: None)
    expected = image_survey("all")
    assert loaded[2:] == [(40, 40 if n_sample else None)] * 2
    assert expected.SKY_MODEL.any()
    xr.testing.assert_equal(img_xds, expected)


def test_the_images_do_not_depend_on_the_tasks(small_mosaic, tmp_path):
    """The beams reach 30 arcmin at 2 GHz and 14 arcmin at 4 GHz. Beside the centre of the
    image the antennas look at places 19 and 27 arcmin from its edge, which fewer channels
    see, and at one that is too far away for all of them."""
    ps_store = str(tmp_path / "wide_band.ps.zarr")
    pixels = np.array([(36, 40), (36, 137), (36, 161), (36, 220)])
    phase_center = np.array(
        [field.source_ra_dec(field.VLA_CENTER, p, mosaic.IMAGE_SIZE) for p in pixels]
    )[[0, 1, 2, 3, 0, 1, 2, 0]]
    antennas = ["N01", "W03", "E02", "N04", "W05", "E05"]
    frequency = np.linspace(2e9, 4e9, 4)
    field.write_measurement_set(
        ps_store,
        "all",
        {name: small_mosaic["beam_model_map"][name] for name in antennas},
        frequency,
        len(phase_center),
        phase_center,
        sources=mosaic.SOURCES[:2],
        image_size=mosaic.IMAGE_SIZE,
    )
    zarr.consolidate_metadata(ps_store)
    of_one, of_two, of_four = (
        image(
            small_mosaic,
            tmp_path / f"{n_task}.img.zarr",
            ps_store=ps_store,
            sky_components=None,
            image_params={
                **small_mosaic["image_params"],
                "frequency_coords": frequency,
            },
            image_data_variables_keep=[*KEEP, "mask"],
            cycle_control_params={**field.CYCLE_CONTROLS, "max_cycles": 2},
            n_mapping_parallelism={"frequency": n_task},
        )
        for n_task in (1, 2, 4)
    )
    names = {"POINT_SPREAD_FUNCTION", "BEAM_FIT_PARAMS_SKY_RESTORED", "SKY_RESTORED"}
    assert names < set(of_one[0].data_vars)
    xr.testing.assert_equal(of_two[0], of_one[0])
    xr.testing.assert_equal(of_four[0], of_one[0])
    used = of_one[1]["phase_centers"].N_TIME_USED
    np.testing.assert_array_equal(used.sum("phase_center"), [7, 5, 3, 3])


# In the first row and in the last column of an image of 40 x 44 pixels.
EDGE_SOURCES = (
    ((0, 26), (0.5, 0.05, -0.02, 0.01)),
    ((26, 43), (0.4, -0.02, 0.04, 0.02)),
)


@pytest.fixture(scope="module")
def cut_out(small_mosaic, tmp_path_factory):
    """The image of a part of a mosaic: the beams reach far beyond its edges."""
    folder = tmp_path_factory.mktemp("cut_out")
    ps_store = str(folder / "cut_out.ps.zarr")
    antennas = ["N01", "W03", "E02", "N04", "W05", "E05"]
    field.write_measurement_set(
        ps_store,
        "all",
        {name: small_mosaic["beam_model_map"][name] for name in antennas},
        field.STORED_FREQUENCY,
        18,
        mosaic.phase_centers(field.VLA_CENTER)[np.arange(18) % 9],
        sources=EDGE_SOURCES,
        image_size=[40, 44],
    )
    zarr.consolidate_metadata(ps_store)
    return image(
        small_mosaic,
        folder / "cut_out.img.zarr",
        ps_store=ps_store,
        sky_components=None,
        image_params={
            **small_mosaic["image_params"],
            "image_size": [40, 44],
            "frequency_coords": field.STORED_FREQUENCY[:1],
        },
    )[0]


def test_sources_at_the_edge_of_a_part_of_a_mosaic(cut_out):
    """Nothing of them comes back at the opposite edge."""
    primary_beam = cut_out.PRIMARY_BEAM.isel(time=0, frequency=0, polarization=0)
    assert all(primary_beam[pixel] > 0.5 for pixel, _ in EDGE_SOURCES)
    for name, error in field.errors(cut_out, EDGE_SOURCES).items():
        assert error.max() < 1e-6, name


@pytest.fixture(scope="module")
def four_centers(small_mosaic, tmp_path_factory):
    """A processing set with one Measurement Set: five antennas look at four phase centres
    in turn, as an observation goes."""
    ps_store = str(tmp_path_factory.mktemp("four_centers") / "one.ps.zarr")
    antennas = ["N01", "W03", "E02", "N04", "W05"]
    field.write_measurement_set(
        ps_store,
        "all",
        {name: small_mosaic["beam_model_map"][name] for name in antennas},
        field.STORED_FREQUENCY,
        12,
        mosaic.phase_centers(field.VLA_CENTER)[[0, 2, 6, 8]][np.arange(12) % 4],
        sources=mosaic.SOURCES,
        image_size=mosaic.IMAGE_SIZE,
    )
    zarr.consolidate_metadata(ps_store)
    return ps_store


def write_parts(ps_store, parts, path):
    """Store parts ``{name: change of the one Measurement Set}`` of ``ps_store``."""
    together = open_processing_set(ps_store)
    ps_xdt = xr.DataTree.from_dict(
        {name: change(together["all"].load().copy()) for name, change in parts.items()}
    )
    ps_xdt.attrs = together.attrs
    ps_xdt.to_zarr(path)
    return str(path)


def assert_same_images(img_xds, expected):
    """To the rounding of double precision."""
    assert expected.POINT_SOURCE_FLUX.notnull().any()
    for name, image in expected.data_vars.items():
        tolerance = 1e-12 * np.abs(image).max().item()
        np.testing.assert_allclose(
            img_xds[name], image, rtol=0, atol=tolerance, err_msg=name
        )


def test_phase_centers_in_one_or_in_four_measurement_sets(
    small_mosaic, four_centers, tmp_path
):
    """In double precision."""

    def of_field(name, part):
        part = part.isel(time=np.flatnonzero(part.field_name.values == name))
        fields = part["field_and_source_base_xds"]
        fields.dataset = fields.dataset.sel(field_name=[name])
        return part

    names = np.unique(open_processing_set(four_centers)["all"].field_name.values)
    assert len(names) == 4
    parts = {f"of_{name}": functools.partial(of_field, name) for name in names}
    of_one, of_four = (
        image(
            small_mosaic,
            tmp_path / f"{number}.img.zarr",
            ps_store=ps_store,
            cycle_control_params={**field.CYCLE_CONTROLS, "max_cycles": 3},
            single_precision_image=False,
        )
        for number, ps_store in enumerate(
            (four_centers, write_parts(four_centers, parts, tmp_path / "four.ps.zarr"))
        )
    )
    assert of_one[1]["phase_centers"].sizes == of_four[1]["phase_centers"].sizes
    assert_same_images(of_four[0], of_one[0])


def test_the_order_of_the_correlations(small_mosaic, four_centers, tmp_path):
    """The images are the same if one of two Measurement Sets has another order."""

    def half(number, order, part):
        times = slice(6 * number, 6 * number + 6)
        return part.isel(time=times, polarization=order)

    usual, other = [0, 1, 2, 3], [3, 1, 0, 2]
    expected, found = (
        image(
            small_mosaic,
            tmp_path / f"{name}.img.zarr",
            ps_store=write_parts(
                four_centers,
                {
                    "first": functools.partial(half, 0, usual),
                    "second": functools.partial(half, 1, order),
                },
                tmp_path / f"{name}.ps.zarr",
            ),
            cycle_control_params={**field.CYCLE_CONTROLS, "max_cycles": 2},
            single_precision_image=False,
        )[0]
        for name, order in (("usual", usual), ("other", other))
    )
    assert_same_images(found, expected)


def test_two_epochs_and_a_third_with_an_antenna_less(
    small_mosaic, four_centers, tmp_path
):
    """The first two are joined, the third stays alone. The baselines get the scale of the
    aberration before; the imager refuses them without it."""

    def epoch(number, part):
        part = part.isel(time=slice(4 * number, 4 * number + 4))
        if number == 2:
            has_antenna = part.baseline_antenna2_name.values == "W05"
            part = part.isel(baseline_id=np.flatnonzero(~has_antenna))
        return part

    parts = {f"epoch_{i}": functools.partial(epoch, i) for i in range(3)}
    img_xds, result = image(
        small_mosaic,
        tmp_path / "epochs.img.zarr",
        ps_store=write_parts(four_centers, parts, tmp_path / "epochs.ps.zarr"),
        cycle_control_params={**field.CYCLE_CONTROLS, "max_cycles": 1},
        data_effects=["aberration"],
        restore=False,
    )
    assert result["measurement_equation"]["data_effects"] == ["aberration"]
    assert (result["phase_centers"].N_TIME_USED.sum("phase_center") == 12).all()
    assert img_xds.POINT_SOURCE_FLUX.notnull().any()


def test_the_effects_of_measured_data_in_a_scan(small_mosaic, tmp_path):
    """A task describes the effects before it leaves out the integrations whose beams do not
    reach the image: the motion of the antennas next to them follows from them, too. The images
    are those of the processing function with this description of the whole scan.

    One spectral window has integrations of two lengths. The other one, which has a task of
    its own, has a gap after each integration, so that nobody knows how its antennas move.
    """
    ps_store = str(tmp_path / "scan.ps.zarr")
    antennas = ["N01", "W03", "E02", "N04", "W05", "E05"]
    place = np.array([-48, -17, 1, 20, 51]) * field.ARCMIN
    for i, name in enumerate(("scan", "gaps")):
        field.write_measurement_set(
            ps_store,
            name,
            {name: small_mosaic["beam_model_map"][name] for name in antennas},
            field.STORED_FREQUENCY[i] + np.array([0.0, 2e7]),
            len(place),
            pointing_offset=np.stack([0.0 * place, place], axis=-1),
            sources=mosaic.SOURCES,
            image_size=mosaic.IMAGE_SIZE,
        )
        group = zarr.open_group(f"{ps_store}/{name}", mode="r+")
        time = dict(group["time"].attrs)
        step = time["integration_time"]["data"]
        if name == "gaps":
            time["integration_time"]["data"] = 0.5 * step
            group["time"].attrs.update(time)
            continue
        length = np.full(group["UVW"].shape[:2], step)
        length[[1, 3]] *= 0.5
        group.create_array(
            "EFFECTIVE_INTEGRATION_TIME",
            data=length,
            dimension_names=("time", "baseline_id"),
        )
    zarr.consolidate_metadata(ps_store)

    img_xds, result = image(
        small_mosaic,
        tmp_path / "scan.img.zarr",
        ps_store=ps_store,
        sky_components=None,
        data_effects=OF_SMOOTHED_CHANNELS,
        cycle_control_params={**field.CYCLE_CONTROLS, "max_cycles": 2},
    )
    assert len(result["timing_node_tasks"]) == 2
    used = result["phase_centers"].N_TIME_USED.sum("phase_center")
    np.testing.assert_array_equal(used, 3)

    stored = open_processing_set(ps_store).load()
    for channel, name in enumerate(("scan", "gaps")):
        ps_xdt = {name: stored[name]}
        add_observation_geometry(
            ps_xdt, "base", "icrs", 2, small_mosaic["beam_model_map"]
        )
        add_data_effects(ps_xdt, "base", OF_SMOOTHED_CHANNELS)
        motion = ps_xdt[name]["observation_geometry_xds"].POINTING_MOTION[1:-1]
        if name == "gaps":
            assert np.isnan(motion).all()
        else:
            # A half of the way in an integration with a half of the length.
            way = np.array([0.5 * (31 + 18) / 2, (18 + 19) / 2, 0.5 * (19 + 31) / 2])
            np.testing.assert_allclose(motion[:, 1], way * field.ARCMIN, rtol=0.05)
        arguments, options = field.image_arguments(
            [ps_xdt[name].isel(time=slice(1, -1))],
            center=field.VLA_CENTER,
            frequency=field.STORED_FREQUENCY[[channel]],
            image_size=mosaic.IMAGE_SIZE,
            cycle_controls={"max_cycles": 2},
            single_precision_image=True,
            image_data_variables_keep=KEEP,
            data_effects=OF_SMOOTHED_CHANNELS,
        )
        frequency = field.STORED_FREQUENCY[channel]
        arguments[1].frequency.attrs["frequency_boundaries"] = {
            str(frequency): [frequency - 0.05e9, frequency + 0.05e9]
        }
        pf.imaging.image_cube_mosaic(*arguments, **options)
        for variable, expected in arguments[1].data_vars.items():
            if variable in img_xds:
                np.testing.assert_array_equal(
                    img_xds[variable][:, [channel]], expected, err_msg=variable
                )
        assert np.abs(arguments[1].SKY_MODEL).max() > 0.1


def test_a_node_task_alone(run, small_mosaic, tmp_path):
    """It writes its whole image, completes the settings as the application does, and does
    not change data that it is given."""
    img_xds, _, (_, arguments) = run
    stored = open_processing_set(small_mosaic["ps_store"]).load()
    input_data = {
        "first": stored["first"].isel(frequency=[1]),
        "second": stored["second"].isel(frequency=[2]),
        "third": stored["third"].isel(frequency=[1]),
    }
    before = {name: ms_xdt.copy(deep=True) for name, ms_xdt in input_data.items()}
    image_store = str(tmp_path / "alone.img.zarr")
    frequency = field.STORED_FREQUENCY[[1]]
    task = {
        "input_data": input_data,
        "task_coords": {"frequency": {"data": frequency, "slice": slice(0, 1)}},
        "cycle_control_params": field.CYCLE_CONTROLS,
        "image_store": image_store,
        "graph_mode": False,
        "input_checked": False,
    }
    node_tasks.image_cube_mosaic(**{**arguments, **task})
    alone = xr.open_zarr(image_store).load()
    for name, expected in img_xds.data_vars.items():
        np.testing.assert_array_equal(alone[name][:, 0], expected[:, 1], err_msg=name)
    for name, ms_xdt in before.items():
        xr.testing.assert_equal(input_data[name], ms_xdt)
    with pytest.raises(ValueError, match="No beam reaches the image at 3.1 GHz"):
        node_tasks.image_cube_mosaic(
            **{**arguments, **task, "input_data": {"third": stored["third"]}}
        )
    with pytest.raises(ValueError, match="gridder that applies the beam"):
        node_tasks.image_cube_mosaic(**{**arguments, **task, "gridder": "w_projection"})


def test_the_samples_beyond_the_uv_grid_are_counted(
    run, small_mosaic, tmp_path, monkeypatch
):
    """Three times as large cells. The samples on the grid are those with a weight in the
    images; the first two sets are used, without their last two integrations."""
    original, on_grid = pf.imaging.image_cube_mosaic, []

    @functools.wraps(original)
    def image_channel(ps_xdt, *args, **kwargs):
        result = original(ps_xdt, *args, **kwargs)
        for ms_xdt in ps_xdt.values():
            has_weight = np.isfinite(ms_xdt.WEIGHT_IMAGING).all("polarization")
            on_grid.append(int(has_weight.sum()))
        return result

    monkeypatch.setattr(pf.imaging, "image_cube_mosaic", image_channel)
    _, _, (_, arguments) = run
    image_params = arguments["image_params"]
    result = node_tasks.image_cube_mosaic(
        **{
            **arguments,
            "image_params": {
                **image_params,
                "cell_size": 3 * image_params["cell_size"],
            },
            "cycle_control_params": {**field.CYCLE_CONTROLS, "max_cycles": 0},
            "image_store": str(tmp_path / "large_cells.img.zarr"),
            "graph_mode": False,
            "report_statistics": True,
        }
    )
    row = result["timing_node_tasks"].iloc[0]
    stored = open_processing_set(small_mosaic["ps_store"])
    n_sample = sum(
        int((~stored[name].FLAG[:18, :, channel]).all("polarization").sum())
        for name, channel in (("first", 1), ("second", 2))
    )
    assert row.uv_grid_samples == n_sample
    assert row.uv_grid_samples - row.uv_grid_samples_outside == sum(on_grid)
    assert 0.2 < row.uv_grid_weight_outside / row.uv_grid_weight < 0.8


def test_a_report_can_be_made_later(run):
    path = pathlib.Path(make_report(run[1]))
    assert path.name == "mosaic.img_report.html"
    assert "<title>Mosaic of" in path.read_text()


FAR = {"phase_direction": np.array([4.9, 0.5])}
GHZ = {"frequency_coords": [3.0, 3.1]}


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"beam_models": None}, ParameterError, "beam_models"),
        ({"gridder": "w_projection"}, ParameterError, "gridder"),
        ({"imaging_weights_params": {"weighting": "uniform", "weighting_scope": "global"}}, NotImplementedError, "global"),
        ({"imaging_weights_params": {"weighting": "uniform", "per_field_weighting": 1}}, TypeError, "per_field_weighting"),
        ({"find_continuum_first_round": True}, NotImplementedError, "find_continuum_first_round"),
        ({"primary_beam_params": {}}, ValueError, "primary_beam_params"),
        ({"image_params": FAR}, ValueError, "No beam reaches the image.*phase_direction"),
        ({"image_params": GHZ}, ValueError, "No data for 2 of 2 image channels, .* is in Hz"),
        ({"image_params": {"time": [0.0]}}, ValueError, r"Unknown image_params: \['time'\]"),
        ({"scan_intents": ["CALIBRATE_PHASE#ON_SOURCE"]}, ValueError, r"The data have \['OBSERVE_TARGET#ON_SOURCE'\]"),
        ({"image_data_variables_keep": ["residual"]}, ValueError, r"\['residual'\]; known: \["),
        ({"compute_backend": "slurm"}, ValueError, "'dask' or 'mpi', got 'slurm'"),
        ({"compute_backend": "mpi"}, ImportError, "needs the package mpi4py"),
        ({"thread_info": {}}, ValueError, "'n_threads' and 'memory_per_thread'"),
        ({"beam_model_map": {"N01": 1}}, ValueError, "no beam model for the antennas"),
    ],
)  # fmt: skip
def test_a_refused_call_leaves_the_old_image(
    options, error, message, small_mosaic, tmp_path, monkeypatch
):
    monkeypatch.setitem(sys.modules, "mpi4py", None)
    image_store = tmp_path / "old.img.zarr"
    xr.Dataset({"SKY": ("l", [1.0])}).to_zarr(image_store)
    for name in {"image_params"} & set(options):
        options = {name: {**small_mosaic[name], **options[name]}}
    with pytest.raises(error, match=message):
        image(small_mosaic, image_store, overwrite=True, **options)
    assert list(xr.open_zarr(image_store)) == ["SKY"]


@pytest.mark.parametrize("missing", ["./pointing_xds", "pointing_xds/POINTING_BEAM"])
def test_data_without_a_pointing_table(missing, small_mosaic, tmp_path):
    """Nothing is assumed: the message names the setting for antennas that point at the
    phase centre. With it the image needs no table."""

    def without(ms_xdt):
        dataset, name = missing.split("/")
        del ms_xdt[dataset][name]
        return ms_xdt

    first = small_mosaic["ps_store"]
    ps_store = write_changed(first, "first", without, str(tmp_path / "without.ps.zarr"))
    with pytest.raises(ValueError, match="pointing='phase_center'"):
        image(small_mosaic, tmp_path / "none.img.zarr", ps_store=ps_store)
    assert not (tmp_path / "none.img.zarr").exists()
    img_xds, _ = image(
        small_mosaic,
        tmp_path / "center.img.zarr",
        ps_store=ps_store,
        pointing="phase_center",
        cycle_control_params={**field.CYCLE_CONTROLS, "max_cycles": 1},
    )
    residual = img_xds.SKY_RESIDUAL
    assert np.isfinite(residual).all() and residual.any()


@pytest.mark.parametrize("pointing", ["pointing_table", "phase_center"])
def test_data_with_the_geometry_of_the_observation(
    pointing, small_mosaic, survey, tmp_path
):
    """A processing set can have ``observation_geometry_xds`` in its store. The tasks load
    the pointing table all the same."""

    def with_geometry(ms_xdt):
        pointing_xds = ms_xdt["pointing_xds"].to_dataset(inherit=False)
        names = ms_xdt["antenna_xds"].antenna_name.values
        beam_model_map = {name: small_mosaic["beam_model_map"][name] for name in names}
        add_observation_geometry(
            {"all": ms_xdt}, "base", "icrs", 2, beam_model_map, pointing
        )
        ms_xdt["pointing_xds"] = xr.DataTree(pointing_xds)
        return ms_xdt

    path = str(tmp_path / "geometry.ps.zarr")
    expected, found = (
        image(
            small_mosaic,
            tmp_path / f"{number}.img.zarr",
            ps_store=ps_store,
            sky_components=None,
            pointing=pointing,
            cycle_control_params={**field.CYCLE_CONTROLS, "max_cycles": 1},
        )[0]
        for number, ps_store in enumerate(
            (survey, write_changed(survey, "all", with_geometry, path))
        )
    )
    assert expected.SKY_MODEL.any()
    xr.testing.assert_equal(found, expected)
