"""The graph nodes of a continuum image with beam models, each called as a graph calls it."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import astroviper.node_tasks.imaging as nodes
from astroviper.node_tasks.imaging.image_continuum_wide_field import data_blocks
from astroviper.node_tasks.imaging.task_input import make_task_image
from astroviper.processing_functions.imaging.imager_registry import IMAGERS
from astroviper.utils.io.continuum_cache import replace_cache_group
from astroviper.utils.io.image_store import write_zarr_image_store
from tests.unit.processing_functions.imaging import exact_small_continuum as continuum
from tests.unit.processing_functions.imaging import exact_small_field as field

IMAGER = "continuum_mvc_wide_field"
GRIDDER = "direct_fourier_transform"
# Two image channels of four data channels.
DATA_FREQUENCY = np.linspace(2.8e9, 3.1e9, 8)
IMAGE_FREQUENCY = DATA_FREQUENCY.reshape(2, 4).mean(axis=1)
# The data channels of each image channel, for one field and for a mosaic.
FIELD_CHANNELS = ({"first": slice(0, 4)}, {"first": slice(4, 8)})
MOSAIC_CHANNELS = (
    {"first": slice(0, 4), "second": slice(0, 2)},
    {"first": slice(4, 8), "away": slice(0, 4)},
)
N_TIME = 4
IMAGE_SIZE = (40, 32)
SOURCES = (
    ((12, 20), ((1.0, 0.1, -0.06, 0.02), (-0.7, 0.05, 0.1, 0.0))),
    ((29, 9), ((0.5, -0.04, 0.1, -0.03), (0.3, 0.02, -0.05, 0.02))),
)


@pytest.fixture(scope="module")
def arguments(tmp_path_factory):
    """The arguments that the two map nodes have in common, for a stored field."""
    folder = tmp_path_factory.mktemp("field")
    of_application = continuum.write_wide_field(
        folder, continuum.SOURCES[:1], (("first", DATA_FREQUENCY, N_TIME),)
    )
    return {
        "image_params": continuum.image_params(
            2,
            IMAGE_FREQUENCY,
            of_application["image_params"]["phase_direction"],
            IMAGE_SIZE,
            continuum.WIDE_FIELD["cell"],
            direction_reference="icrs",
        ),
        "input_data_store": of_application["ps_store"],
        "image_store": str(folder / "field.img.zarr"),
        "imager": IMAGER,
        "gridder": GRIDDER,
        **{
            name: of_application[name]
            for name in (
                "beam_models",
                "beam_model_map",
                "imaging_weights_params",
                "instrument_polarization_basis",
                "processing_set_data_group_name",
            )
        },
    }


def tasks_of(n_tasks, n_data_blocks=1, channels=FIELD_CHANNELS, **selection):
    """The image channels of each task."""
    image_channels = [
        {
            "image_channel": number,
            "task_coords": {"frequency": {"data": [frequency]}},
            "data_selection": {
                name: {"frequency": of_ms, **selection}
                for name, of_ms in of_all.items()
            },
            "n_data_blocks": n_data_blocks,
        }
        for number, (frequency, of_all) in enumerate(
            zip(IMAGE_FREQUENCY, channels, strict=True)
        )
    ]
    return [list(task) for task in np.array_split(image_channels, n_tasks)]


def add(results, is_first_cycle):
    """What the reduction of a graph makes of the results of its tasks."""
    return nodes.add_taylor_sums(
        results,
        {"imager": IMAGER, "gridder": GRIDDER, "is_first_cycle": is_first_cycle},
    )


def setup(arguments, tasks, **options):
    return add(
        [
            nodes.continuum_wide_field_setup_node(
                task,
                cycle_control_params={"primary_beam_limit": 0.05},
                **{**arguments, **options},
            )
            for task in tasks
        ],
        True,
    )


def update(arguments, tasks, of_setup, sky_xds=None, **options):
    return add(
        [
            nodes.residual_update_continuum_wide_field_node(
                task,
                setup_products=of_setup["setup_products"],
                sky_xds=sky_xds,
                **{**arguments, **options},
            )
            for task in tasks
        ],
        False,
    )


def append_params(arguments, **options):
    return {
        **{name: arguments[name] for name in ("imager", "gridder", "image_store")},
        "io_engine": "chunk",
        "compressor": None,
        "processing_function_threads": 1,
        "kernels": None,
        "cycle_control_params": {"primary_beam_limit": 0.05},
        "restoring_beam": None,
        "image_data_variables_keep": [],
        **options,
    }


def set_up(arguments, channels=FIELD_CHANNELS, **options):
    """The answer of the append node of the setup, for an image store that is empty so far."""
    image_channel = tasks_of(1)[0][0]
    empty_xds = make_task_image(
        arguments["image_params"], image_channel["task_coords"], "circular"
    ).assign_coords(polarization=list("IQUV"))
    write_zarr_image_store(empty_xds, arguments["image_store"], overwrite=True)
    replace_cache_group(arguments["image_store"], "gridder_tables")
    return nodes.continuum_wide_field_setup_append_node(
        setup(arguments, tasks_of(1, channels=channels), **options),
        append_params(arguments),
    )


@pytest.fixture(scope="module")
def of_setup(arguments):
    """For images in both precisions."""
    return {
        single: set_up(arguments, single_precision_image=single)
        for single in (True, False)
    }


def assert_same_sums(found, expected, tolerance, is_first_cycle=False):
    names = IMAGERS[IMAGER].additive_variables(GRIDDER, is_first_cycle, False, None)
    for name in names:
        one, other = (
            sums["taylor_sums_xds"][name].values for sums in (found, expected)
        )
        assert one.dtype == other.dtype and one.shape == other.shape
        assert np.abs(one - other).max() <= tolerance * np.abs(other).max(), name


# A task for each image channel, the data of an image channel in four blocks, and the times in
# two parts.
DIVISIONS = {
    "tasks": tasks_of(2),
    "blocks": tasks_of(1, n_data_blocks=4),
    "times": [
        task
        for times in (slice(0, 1), slice(1, N_TIME))
        for task in tasks_of(1, time=times)
    ],
}


@pytest.mark.parametrize("single, tolerance", [(True, 1e-6), (False, 1e-12)])
def test_the_sums_do_not_depend_on_the_tasks(arguments, of_setup, single, tolerance):
    arguments = {**arguments, "single_precision_image": single}
    one_task = tasks_of(1)
    expected = setup(arguments, one_task)
    assert_same_sums(setup(arguments, tasks_of(2)), expected, tolerance, True)

    of_setup = of_setup[single]
    sky_xds = continuum.sky(of_setup["static_xds"], SOURCES)
    expected = update(arguments, one_task, of_setup, sky_xds)
    for name, tasks in DIVISIONS.items():
        found = update(arguments, tasks, of_setup, sky_xds)
        assert_same_sums(found, expected, tolerance)
        n_blocks = found["timing_node_tasks"]["n_data_blocks"].tolist()
        assert n_blocks == {"tasks": [1, 1], "blocks": [8], "times": [2, 2]}[name]


def test_the_blocks_of_a_gridder_with_a_kernel(arguments, of_setup):
    """``anti_alias`` divides each of its grids by the sum of the weights times the sums of its
    kernel over the pixels, which differ from sample to sample by the error of the kernel. So
    the blocks change the sums by as much, and the tasks do not change a bit."""
    arguments = {**arguments, "gridder": "anti_alias"}
    expected = update(arguments, tasks_of(1), of_setup[True])
    found = update(arguments, DIVISIONS["tasks"], of_setup[True])
    assert_same_sums(found, expected, 0.0)
    found = update(arguments, DIVISIONS["blocks"], of_setup[True])
    assert_same_sums(found, expected, 1.2e-4)


@pytest.mark.parametrize("has_jones_matrices", [False, True])
@pytest.mark.parametrize("single, tolerance", [(True, 1e-6), (False, 1e-12)])
def test_the_blocks_of_a_gridder_with_a_beam(
    arguments, tmp_path, has_jones_matrices, single, tolerance
):
    """The setup keeps one set of tables for each image channel. Made for each block, their
    round beam would have the weights of the block, and those of Jones matrices the number of
    its values of w: this changed the sums by 2.5e-6."""
    arguments = {
        **arguments,
        "gridder": "aw_projection",
        "gridding_kernel_params": {"mueller_selection": list(range(16))}
        if has_jones_matrices
        else None,
        "beam_models": [
            field.beam_dataset(model, "circular", np.inf)
            for model in continuum.FIXED_BEAM_MODELS
        ],
        "image_store": str(tmp_path / "field.img.zarr"),
        "single_precision_image": single,
    }
    of_setup = set_up(arguments)
    expected = setup(arguments, tasks_of(1))
    assert_same_sums(setup(arguments, tasks_of(2)), expected, tolerance, True)
    sky_xds = continuum.sky(of_setup["static_xds"], SOURCES)
    expected = update(arguments, tasks_of(1), of_setup, sky_xds)
    for tasks in DIVISIONS.values():
        found = update(arguments, tasks, of_setup, sky_xds)
        assert_same_sums(found, expected, tolerance)


@pytest.fixture(scope="module")
def mosaic(arguments, tmp_path_factory):
    """The arguments for the pointings of a mosaic. The first Measurement Set has all of
    them, the second three, and the third looks at a place 3 degrees away."""
    folder = tmp_path_factory.mktemp("mosaic")
    away = np.add(field.VLA_CENTER, [0.0, np.radians(3.0)])
    written = continuum.write_wide_field(
        folder,
        continuum.SOURCES[:1],
        (
            ("first", DATA_FREQUENCY, 9),
            ("second", DATA_FREQUENCY[:2], 3),
            ("away", DATA_FREQUENCY[4:], 2),
        ),
        phase_center={
            "first": continuum.phase_centers(9, field.VLA_CENTER),
            "second": continuum.phase_centers(9, field.VLA_CENTER)[[4, 0, 5]],
            "away": np.tile(away, (2, 1)),
        },
    )
    return {
        **arguments,
        "imager": "continuum_mvc_mosaic",
        "gridder": "aw_projection",
        "input_data_store": written["ps_store"],
        "image_store": str(folder / "mosaic.img.zarr"),
    }


@pytest.mark.parametrize("single, tolerance", [(True, 1e-6), (False, 1e-12)])
def test_the_sums_of_a_mosaic_do_not_depend_on_the_tasks(mosaic, single, tolerance):
    """The second Measurement Set has data for two of the four blocks. The third gives
    nothing, together with others, and as the only one of a task."""
    arguments = {**mosaic, "single_precision_image": single}

    def tasks(n_tasks=1, channels=MOSAIC_CHANNELS, **options):
        return tasks_of(n_tasks, channels=channels, **options)

    of_setup = set_up(arguments, MOSAIC_CHANNELS)
    assert of_setup["static_xds"].attrs["imager"] == "continuum_mvc_mosaic"
    expected = setup(arguments, tasks())
    assert_same_sums(setup(arguments, tasks(2)), expected, tolerance, True)
    sky_xds = continuum.sky(of_setup["static_xds"], SOURCES)
    expected = update(arguments, tasks(), of_setup, sky_xds)
    n_valid = expected["taylor_sums_xds"].N_VALID
    assert n_valid.min() > 0
    divisions = {
        "tasks": tasks(2),
        "blocks": tasks(n_data_blocks=4),
        "times": [
            task for times in (slice(0, 1), slice(1, 9)) for task in tasks(time=times)
        ],
        "measurement sets": [
            [
                {**image_channel, "data_selection": {name: selection}}
                for image_channel in tasks()[0]
                for name, selection in image_channel["data_selection"].items()
                if name == of_task
            ]
            for of_task in ("first", "second", "away")
        ],
    }
    for name, division in divisions.items():
        found = update(arguments, division, of_setup, sky_xds)
        assert_same_sums(found, expected, tolerance)
        n_blocks = found["timing_node_tasks"]["n_data_blocks"].tolist()
        assert (
            n_blocks
            == {
                "tasks": [1, 1],
                "blocks": [8],
                "times": [2, 2],
                "measurement sets": [2, 1, 1],
            }[name]
        )
    away = update(arguments, divisions["measurement sets"][2:], of_setup, sky_xds)
    for values in away["taylor_sums_xds"].data_vars.values():
        assert not values.any()


def test_a_task_reads_the_observation_once(mosaic, monkeypatch):
    """Two image channels with four blocks of data each have the same integrations. If the
    second one has another Measurement Set, too, it reads those of both."""
    from astroviper.utils.io import measurement_set_v4

    of_setup = set_up(mosaic, MOSAIC_CHANNELS)
    attach_sub_datasets, read = measurement_set_v4.attach_sub_datasets, []

    def attach(ms_xdt, ms_path, *arguments):
        read.append(Path(ms_path).name)
        attach_sub_datasets(ms_xdt, ms_path, *arguments)

    monkeypatch.setattr(measurement_set_v4, "attach_sub_datasets", attach)
    first = ({"first": slice(0, 4)}, {"first": slice(4, 8)})
    for channels, expected in (
        (first, ["first"]),
        ((first[0], MOSAIC_CHANNELS[1]), ["first", "first", "away"]),
    ):
        read.clear()
        setup(mosaic, tasks_of(1, channels=channels))
        assert read == expected
        read.clear()
        update(mosaic, tasks_of(1, n_data_blocks=4, channels=channels), of_setup)
        assert read == expected

    # Equal numbers of integrations, but different phase centres. The two
    # channels in one task must agree with two independent reads.
    tasks = tasks_of(1, channels=first)
    for channel, start in zip(tasks[0], (0, 1), strict=True):
        channel["data_selection"]["first"]["time"] = [slice(start, start + 8)]
    separate = [[channel] for channel in tasks[0]]
    expected = setup(mosaic, separate)
    read.clear()
    assert_same_sums(setup(mosaic, tasks), expected, 1e-12, True)
    assert read == ["first", "first"]
    expected = update(mosaic, separate, of_setup)
    read.clear()
    assert_same_sums(update(mosaic, tasks, of_setup), expected, 1e-12)
    assert read == ["first", "first"]


def test_the_observation_includes_the_selected_pointing_samples():
    from astroviper.node_tasks.imaging.image_continuum_wide_field import _selection_key

    times = [slice(1, 4), slice(6, 9)]
    samples = {"time": np.arange(1500), "sample_step": 2.0}
    selection = {"time": times, "pointing_xds": samples}
    before = _selection_key(selection)
    samples["time"][799] += 1
    assert _selection_key(selection) != before


def test_the_effects_of_a_measurement(arguments, tmp_path):
    """An array that moves has averaged its visibilities over 10 MHz and 30 s. The prediction
    has these effects, but for the change of the beam within a channel and an integration,
    which is that of a mean antenna: this leaves 7e-6. Without one of the effects 8e-4, 1.1e-4
    and 4e-5 are left."""
    names = ["aberration", "channel_width", "integration_time"]
    source = continuum.SOURCES[:1]  # 11 arcmin from the phase centre
    written = continuum.write_wide_field(
        tmp_path,
        source,
        (("first", DATA_FREQUENCY, N_TIME),),
        effects={"channel_width": 1e7, "integration_time": 30.0, "n_point": 3},
    )
    arguments = {
        **arguments,
        "image_params": continuum.image_params(
            2,
            IMAGE_FREQUENCY,
            arguments["image_params"]["phase_direction"],
            **continuum.WIDE_FIELD,
            direction_reference="icrs",
        ),
        "input_data_store": written["ps_store"],
        "image_store": str(tmp_path / "field.img.zarr"),
        "single_precision_image": False,
    }
    of_setup = set_up(arguments)
    sky_xds = continuum.sky(of_setup["static_xds"], source)
    data, *left = (
        update(arguments, tasks_of(1), of_setup, model, data_effects=data_effects)[
            "taylor_sums_xds"
        ].CHI_SQUARED
        for model, data_effects in ((None, None), (sky_xds, None), (sky_xds, names))
    )
    left = [np.sqrt(chi_squared / data).max().item() for chi_squared in left]
    assert left[0] > 5e-4 and left[1] < 2e-5


def test_the_blocks_have_each_data_channel_once():
    selection = {
        "first": {"frequency": slice(3, 10), "time": slice(0, 2)},
        "second": {"frequency": slice(0, 2)},
    }
    blocks = list(data_blocks(selection, 4))
    assert len(blocks) == 4
    for ms_name, of_ms in selection.items():
        parts = [block[ms_name] for block in blocks if ms_name in block]
        channels = [
            channel for part in parts for channel in range(100)[part["frequency"]]
        ]
        assert channels == list(range(100)[of_ms["frequency"]])
        assert all({**part, "frequency": of_ms["frequency"]} == of_ms for part in parts)
    # No block is without data.
    assert [
        len(block) for block in data_blocks({"second": selection["second"]}, 4)
    ] == [
        1,
        1,
    ]


def test_the_sum_leaves_its_input(arguments, of_setup):
    """Dask hands over arrays that nothing may write to."""
    results = [update(arguments, [task], of_setup[True]) for task in tasks_of(2)]
    before = []
    for result in results:
        for image in result["taylor_sums_xds"].data_vars.values():
            image.values.flags.writeable = False
        before.append(result["taylor_sums_xds"].copy(deep=True))
    total = add(results, False)["taylor_sums_xds"]
    for result_xds, before_xds in zip(results[1:], before[1:], strict=True):
        xr.testing.assert_identical(result_xds["taylor_sums_xds"], before_xds)
    expected = sum(xds.TAYLOR_SKY_SUM.values for xds in before)
    np.testing.assert_allclose(
        total.TAYLOR_SKY_SUM, expected, atol=1e-6 * abs(expected).max()
    )

    others = results[1]["taylor_sums_xds"]
    results[1]["taylor_sums_xds"] = others.isel(polarization=[0])
    with pytest.raises(ValueError, match="of two tasks must have the same shape"):
        add(results, False)
    others = others.copy()
    others.attrs = {**others.attrs, "taylor_terms": {"n_taylor_terms": 2}}
    results[1]["taylor_sums_xds"] = others
    with pytest.raises(ValueError, match="must have the same Taylor terms"):
        add(results, False)


def test_a_restoring_beam_that_does_not_contain_the_fitted_one(arguments, tmp_path):
    """It is refused before the first imaging cycle, and nothing is written."""
    sums = setup(arguments, tasks_of(1))
    image_store = tmp_path / "field.img.zarr"
    beam = 1e-5
    params = append_params(
        arguments, image_store=str(image_store), restoring_beam=[beam, beam, 0.0]
    )
    with pytest.raises(ValueError, match="restoring_beam"):
        nodes.continuum_wide_field_setup_append_node(sums, params)
    assert not image_store.exists()


@pytest.mark.parametrize(
    "node",
    ["continuum_wide_field_setup_node", "residual_update_continuum_wide_field_node"],
)
def test_a_task_that_takes_too_long(arguments, of_setup, tmp_path, node):
    """The run ends with the times of the task in a file."""
    options = {
        "continuum_wide_field_setup_node": {
            "cycle_control_params": {"primary_beam_limit": 0.05}
        }
    }.get(node, {"setup_products": of_setup[True]["setup_products"]})
    arguments = {**arguments, "image_store": str(tmp_path / "field.img.zarr")}
    with pytest.raises(RuntimeError, match="task 7 took") as error:
        getattr(nodes, node)(
            tasks_of(2)[0],
            task_id=7,
            task_time_kill_switch_seconds=0.0,
            **options,
            **arguments,
        )
    log_path = str(error.value).rpartition(" ")[2]
    with open(log_path) as log:
        assert "T_load" in log.read()
