"""The memory of the stages of a continuum image with beam models: against measured peaks, and
how the work is divided with it."""

import numpy as np
import pytest
import xarray as xr

from astroviper.distributed_applications.imaging import continuum_task_memory
from astroviper.distributed_applications.imaging.continuum_task_memory import (
    continuum_stage_bytes,
    divide_continuum_work,
)
from tests.unit.processing_functions.imaging.exact_small_continuum import (
    FIXED_BEAM_MODELS,
    SCALING_BEAM_MODELS,
)
from tests.unit.processing_functions.imaging.exact_small_field import beam_dataset

GIB = 1024**3
MB = 10**6
GB = 10**9
REGIONS = "point spread functions of the regions"
STAGES = (
    "setup",
    "images of the setup",
    REGIONS,
    "residual update",
    "model update",
    "conclusion",
)
# The smallest worker of a Dask cluster, with one thread, between two nodes.
PROCESS = 309 * MB


def of_process(n_threads=1):
    """What the module has for a worker without its tasks."""
    return int(0.32 * GIB) + (n_threads - 1) * 48 * MB


def image(n_pixels, stokes="IQUV", width=38):
    """``width`` arcmin in each direction."""
    axis = (np.arange(n_pixels) - n_pixels // 2) * np.pi / 180 * width / 60 / n_pixels
    return xr.Dataset(
        coords={
            "frequency": np.linspace(2.05e9, 3.95e9, 8),
            "l": -axis,
            "m": axis,
            "polarization": list(stokes),
        }
    )


def beam_models(models):
    return [beam_dataset(model, "circular", np.inf) for model in models]


def config(n_terms=2, has_regions=True, **options):
    """The parameters of a run with the default automatic mask, in a Dask cluster."""
    return {
        "imager": "continuum_mvc_wide_field",
        "image_params": {"n_taylor_terms": n_terms, "fft_padding": 1.2},
        "gridder": "anti_alias",
        "gridding_kernel_params": None,
        "beam_models": beam_models(SCALING_BEAM_MODELS),
        "beam_params": None,
        "deconvolver": "mtmfs",
        "cycle_control_params": {"psf_region_size": 1.532e-3 if has_regions else None},
        "imaging_weights_params": {"weighting": "natural"},
        "clean_mask_array": None,
        "auto_mask_params": {},
        "restore": True,
        "restoration_output": "both",
        "restoring_beam": None,
        "visibility_prediction_params": {"predict": "dft"},
        "single_precision_image": True,
        "processing_function_threads": 2,
        "fft_backend": "scipy",
        "kernels": None,
        "thread_info": None,
        "compute_resources": {"scheduler": "distributed"},
        "n_mapping_parallelism": None,
        "processing_set_data_group_name": "base",
        **options,
    }


LARGER_BEAM = {"restoring_beam": [2.4e-4, 2.4e-4, 0.0]}
MOSAIC = {"imager": "continuum_mvc_mosaic", "gridder": "aw_projection"}
# 3 x 3 phase centres, 7.6 arcmin apart.
OF_MOSAIC = np.radians(7.6 / 60) * np.array(
    [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
)
# The largest resident memory in MB of one task in each of STAGES, above its process, of runs of
# image_continuum_single_field or image_continuum_mosaic with few visibilities and the setting of
# Dask's workers (MALLOC_TRIM_THRESHOLD_). In the residual update the task has the sum of an
# earlier image channel.
PEAKS = [
    (1024, "IQUV", {}, (43.9, 54.5, 36.2, 123.2, 116.9, 83.4)),
    (2048, "IQUV", {}, (106.5, 182.9, 97.8, 475.0, 360.4, 326.7)),
    (4096, "IQUV", {}, (403.0, 720.2, 365.3, 1876.4, 1378.0, 1294.4)),
    (1024, "IQUV", {"n_terms": 3}, (44.0, 82.6, 45.5, 141.5, 143.9, 118.3)),
    (2048, "IQUV", {"n_terms": 3}, (109.1, 183.8, 144.0, 543.5, 462.8, 462.3)),
    (1024, "IQUV", {"has_regions": False}, (47.7, 59.4, None, 123.0, 129.7, 84.0)),
    (2048, "IQUV", {"has_regions": False}, (139.3, 215.6, None, 474.7, 458.0, 326.7)),
    (
        1024,
        "IQUV",
        {"has_regions": False, "n_terms": 3},
        (59.1, 103.3, None, 142.1, 166.8, 118.9),
    ),
    (
        2048,
        "IQUV",
        {"has_regions": False, "n_terms": 3},
        (176.0, 250.3, None, 543.8, 645.4, 462.3),
    ),
    (2048, "IV", {}, (103.5, 149.1, 96.2, 205.2, 207.1, 242.3)),
    (1024, "IQUV", LARGER_BEAM, (45.3, 61.6, 51.5, 121.8, 116.8, 91.6)),
    (
        1024,
        "IQUV",
        {**LARGER_BEAM, "n_terms": 3},
        (61.2, 100.1, 66.1, 145.1, 146.9, 131.7),
    ),
    (2048, "IQUV", LARGER_BEAM, (170.2, 217.3, 112.3, 473.9, 350.4, 358.7)),
    (
        1024,
        "IQUV",
        {"single_precision_image": False},
        (56.0, 80.7, 36.2, 239.6, 171.3, 159.4),
    ),
    (
        1024,
        "IQUV",
        {"gridder": "direct_fourier_transform"},
        (28.1, 49.7, 47.5, 69.7, 110.3, 80.1),
    ),
    (
        2048,
        "IQUV",
        {"gridder": "direct_fourier_transform"},
        (88.3, 179.0, 108.2, 271.0, 343.2, 323.2),
    ),
    (
        1024,
        "IQUV",
        {"gridder": "w_projection"},
        (60.8, 51.3, 49.2, 122.9, 112.8, 81.9),
    ),
    (
        2048,
        "IQUV",
        {"gridder": "w_projection"},
        (229.9, 179.5, 108.3, 480.1, 354.4, 323.6),
    ),
    (
        1024,
        "IQUV",
        {"gridder": "aw_projection"},
        (58.2, 53.9, 49.7, 83.9, 115.7, 83.4),
    ),
    (
        2048,
        "IQUV",
        {"gridder": "aw_projection"},
        (229.4, 182.5, 111.5, 315.9, 349.8, 327.1),
    ),
    (1024, "IQUV", MOSAIC, (59.7, 53.3, 49.7, 83.3, 99.3, 83.8)),
    (2048, "IQUV", MOSAIC, (229.5, 182.9, 115.7, 328.8, 349.0, 326.7)),
    (
        1024,
        "IQUV",
        {**MOSAIC, "n_terms": 3},
        (59.5, 83.9, 66.5, 100.4, 135.6, 117.9),
    ),
    (
        2048,
        "IQUV",
        {**MOSAIC, "n_terms": 3},
        (229.5, 184.0, 168.4, 396.7, 451.3, 462.6),
    ),
]


@pytest.mark.parametrize("n_pixels, stokes, options, peaks", PEAKS)
def test_the_estimates_are_upper_limits_near_the_peaks(
    n_pixels, stokes, options, peaks
):
    estimates = continuum_stage_bytes(
        image(n_pixels, stokes),
        config(**options),
        len(stokes),
        pointing_lm=OF_MOSAIC if "imager" in options else None,
    )
    for stage, peak in zip(STAGES, peaks, strict=True):
        if peak is None:
            assert stage not in estimates
            continue
        assert peak * MB <= estimates[stage], stage
        assert of_process() + estimates[stage] <= 1.3 * (PROCESS + peak * MB), stage


@pytest.mark.parametrize(
    "n_pixels, imager, of_setup, of_residual_update",
    [
        (1024, {}, 69.4, 225.0),
        (2048, {}, 228.6, 822.2),
        (1024, MOSAIC, 104.2, 252.9),
        (2048, MOSAIC, 228.7, 916.7),
    ],
)
def test_the_estimate_with_tables_of_jones_matrices_is_an_upper_limit(
    n_pixels, imager, of_setup, of_residual_update
):
    """The tables are read for each image channel. Those of these runs are smaller than the
    largest that the estimate counts."""
    img_xds = image(n_pixels)
    options = {
        "gridder": "aw_projection",
        "beam_models": beam_models(FIXED_BEAM_MODELS),
        "gridding_kernel_params": {"mueller_selection": list(range(16))},
    }
    pointing_lm = OF_MOSAIC if imager else None
    of_round_beam, of_tables = (
        continuum_stage_bytes(
            img_xds, config(**{**imager, **of_run}), 4, pointing_lm=pointing_lm
        )
        for of_run in ({"gridder": "aw_projection"}, options)
    )
    assert max(of_round_beam["setup"], of_setup * MB) < of_tables["setup"]
    assert of_residual_update * MB < of_tables["residual update"]
    assert of_round_beam["residual update"] < of_tables["residual update"]


# One data channel in an image channel, which is a frequency of the tables, or three channels
# with two tables.
@pytest.mark.parametrize(
    "n_pixels, peak", [(1024, 290.3), (1024, 473.4), (2048, 508.2)]
)
def test_the_estimate_of_the_degridder_is_an_upper_limit(n_pixels, peak):
    """The degridder predicts the whole sky model of these runs, with two beam models. Their
    tables are smaller than the largest that the estimate counts: it takes ``w`` of any size."""
    img_xds = image(n_pixels)
    options = {
        "beam_models": beam_models(FIXED_BEAM_MODELS),
        "visibility_prediction_params": {
            "n_dft_pixels": 0,
            "convolution_function_tolerance": 1e-3,
        },
        "cycle_control_params": {
            "psf_region_size": 1.532e-3,
            "max_cycles": 2,
            "max_iter": -1,
            "max_iter_per_cycle": 20,
        },
    }
    estimates = [
        continuum_stage_bytes(img_xds, config(**of_run), 4, n_row=144)[
            "residual update"
        ]
        for of_run in ({}, options)
    ]
    assert max(estimates[0], peak * MB) < estimates[1]


def measurement_set(n_time, n_baseline, n_channel):
    """Without numbers in the memory: 52 bytes for a sample and 24 for a row. Its longest
    baseline has 11 km, and it has the frequencies of VLASS."""
    shape = (n_time, n_baseline, n_channel, 4)
    dims = ("time", "baseline_id", "frequency", "polarization")

    def nothing(dtype, shape=shape):
        return np.broadcast_to(np.zeros((), dtype), shape)

    roles = {
        "correlated_data": "VISIBILITY",
        "weight": "WEIGHT",
        "flag": "FLAG",
        "uvw": "UVW",
    }
    ms_xds = xr.Dataset(
        {
            "VISIBILITY": (dims, nothing("c8")),
            "WEIGHT": (dims, nothing("f4")),
            "FLAG": (dims, nothing(bool)),
            "UVW": ((*dims[:2], "uvw_label"), nothing("f8", (*shape[:2], 3))),
        },
        coords={
            "polarization": ["RR", "RL", "LR", "LL"],
            "frequency": np.linspace(2e9, 4e9, n_channel, endpoint=False),
        },
        attrs={"data_groups": {"base": roles}},
    )
    position = [[0.0, 0.0, 0.0], [11e3, 0.0, 0.0], [0.0, 5e3, 0.0]]
    antenna_xds = xr.Dataset(
        {"ANTENNA_POSITION": (("antenna_name", "cartesian_pos_label"), position)}
    )
    return xr.DataTree.from_dict({"/": ms_xds, "antenna_xds": antenna_xds})


def test_the_cached_geometry_counts_the_selected_times():
    data = {"first": measurement_set(11, 351, 8)}
    selection = {"first": {"time": [slice(1, 5), slice(7, 10)]}}
    count = continuum_task_memory._observation_bytes
    assert count(data, selection) == count(
        {"first": measurement_set(7, 351, 8)}, {"first": {}}
    )
    assert count(data, {"first": {}}) - count(data, selection) >= 4 * 3 * 5 * 8


def divided(workers, ps_xdt, img_xds, n_image_channel=16, **options):
    """The division for some image channels, with the number of the data blocks of each, and
    the table of the stages. ``workers`` has the threads of each one, and its memory in bytes
    beside that of its process."""
    n_channel = next(iter(ps_xdt.values())).sizes["frequency"] // n_image_channel
    image_channels = [
        {
            "data_selection": {
                name: {"frequency": slice(n_channel * j, n_channel * (j + 1))}
                for name in ps_xdt
            }
        }
        for j in range(n_image_channel)
    ]
    beside = of_process(max(n for n, _ in workers))
    workers = [(n, (size + beside) / GIB) for n, size in workers]
    thread_info = {
        "n_threads": sum(n for n, _ in workers),
        "memory_per_thread": min(size / n for n, size in workers),
        "workers": workers,
    }
    settings = config(**{"thread_info": thread_info, **options})
    division, stages = divide_continuum_work(ps_xdt, img_xds, image_channels, settings)
    (n_blocks,) = {channel["n_data_blocks"] for channel in image_channels}
    return division | {"n_data_blocks": n_blocks}, stages


@pytest.mark.parametrize("options", [{}, MOSAIC])
def test_three_epochs_of_vlass_fit_into_12_gb(options, monkeypatch):
    """One task at a time for 7200 x 7200 pixels in I, Q, U and V with two terms, and all data
    of an image channel in one block. The phase centres of the mosaic are 30 arcmin apart."""
    monkeypatch.setattr(
        continuum_task_memory, "phase_center_lm", lambda *_: 4.0 * OF_MOSAIC
    )
    epoch = measurement_set(288, 351, 1024)
    ps_xdt = {"first": epoch, "second": epoch, "third": epoch}
    division, stages = divided(
        [(1, 11.6 * GB)], ps_xdt, image(7200, width=72), **options
    )
    assert division["n_data_blocks"] == 1
    assert (stages.n_tasks == 1).all() and (stages.estimated_bytes < 12 * GB).all()


@pytest.fixture
def simple_sizes(monkeypatch):
    """The images of a residual update take 4 GB, and all data of an image channel 8 GB."""

    def of_stages(img_xds, config, n_correlations, n_planes_at_once=None, **_):
        n_planes = n_planes_at_once or config["processing_function_threads"]
        return {
            "setup": GB,
            "images of the setup": GB,
            "residual update": 4 * GB,
            "sum of two tasks": 2 * GB,
            "model update": (3 + min(n_planes, 4)) * GB,
            "conclusion": GB,
        }

    monkeypatch.setattr(continuum_task_memory, "continuum_stage_bytes", of_stages)
    # 3.3 times its size in the store, 64 channels with 723 x 1000 rows.
    ps_xdt = {"first": measurement_set(723, 1000, 16 * 64)}

    def divide(workers, **options):
        return divided(workers, ps_xdt, image(100), **options)

    return divide


@pytest.mark.parametrize(
    "memory, n_tasks, n_blocks",
    [
        (97, 8, 1),
        (66, 8, 2),
        # Eight tasks need two rounds and six or seven need three. A block costs a task much
        # less time than the data.
        (42, 8, 8),
        # Eight tasks have nothing left for data. Seven need more blocks than six.
        (33, 6, 6),
        # Three tasks would need 32 blocks each.
        (13, 2, 4),
        (8.5, 1, 2),
    ],
)
def test_the_tasks_and_blocks_of_a_residual_update(
    simple_sizes, memory, n_tasks, n_blocks
):
    """Eight threads that share ``memory`` GB, in one worker or in two."""
    for n_worker in (1, 2):
        if n_worker == 2 and n_tasks % 2:
            continue
        worker = (8 // n_worker, memory * GB / n_worker)
        division, stages = simple_sizes([worker] * n_worker)
        assert division["n_residual_update_tasks"] == n_tasks
        assert division["n_data_blocks"] == n_blocks
        of_stage = stages.loc["residual update"]
        assert of_stage.n_tasks == n_tasks
        assert of_stage.tasks_at_a_time == n_tasks / n_worker
        assert (stages.estimated_bytes <= of_process(worker[0]) + worker[1]).all()


def test_a_model_update_has_the_memory_of_a_worker(simple_sizes):
    """With three GB, and one for each plane that it cleans at the same time."""
    options = {"processing_function_threads": 8}
    for memory, n_planes in ((9, 4), (6.5, 3), (5.5, 2)):
        division, stages = simple_sizes([(2, memory * GB)], **options)
        assert division["n_planes_at_once"] == n_planes
        found = stages.loc["model update", "estimated_bytes"]
        assert found == of_process(2) + (3 + n_planes) * GB


def test_a_thread_without_a_worker_has_its_own_memory(simple_sizes):
    """``thread_info`` of a user can be without ``workers``."""
    thread_info = {"n_threads": 8, "memory_per_thread": 12.5}
    division, stages = simple_sizes([(1, 0.0)], thread_info=thread_info)
    assert division["n_residual_update_tasks"] == 8
    assert (stages.tasks_at_a_time == 1).all()


def test_a_requested_number_of_tasks(simple_sizes, caplog):
    """The user takes the responsibility for the memory."""
    many = {"n_mapping_parallelism": {"frequency": 40}}
    division, stages = simple_sizes([(8, 101 * GB)], **many)
    assert division["n_setup_tasks"] == division["n_residual_update_tasks"] == 16
    assert not caplog.records
    found = stages.loc["residual update"]
    assert found.tasks_at_a_time == 8
    # The sums of the tasks that are ready, a GB each, wait for others.
    expected = of_process(8) + (8 * 12 + 4) * GB
    np.testing.assert_allclose(found.estimated_bytes, expected, rtol=1e-3)
    # The setup takes the data of an image channel at once.
    division, _ = simple_sizes([(8, 40 * GB)], **many)
    assert division["n_residual_update_tasks"] == 16
    assert "'setup' needs 5.27 GiB for a task, and there are 4.66 GiB" in caplog.text


def test_a_worker_that_is_too_small_is_an_error(simple_sizes):
    with pytest.raises(ValueError, match="a worker, 4.18 GiB, is too small") as error:
        simple_sizes([(2, 4.1 * GB)])
    message = str(error.value)
    # In the smallest blocks. The model update with one plane at once just fits.
    assert (
        "'residual update' needs 3.89 GiB for a task, and there are 3.82 GiB" in message
    )
    assert "model update" not in message
    assert "n_taylor_terms" in message and "n_mapping_parallelism" in message


@pytest.mark.parametrize(
    "options, n_bytes",
    [
        # The C library keeps freed arrays, which Dask switches off in its workers.
        ({"compute_resources": {"scheduler": "threads"}}, GIB // 4),
        ({"kernels": "fast,fft=gpu"}, GIB // 2),
        ({"kernels": "fast"}, 0),
    ],
)
def test_what_a_process_has_beside_its_tasks(simple_sizes, options, n_bytes):
    _, stages = simple_sizes([(1, 13 * GB)], **options)
    found = stages.loc["conclusion", "estimated_bytes"]
    assert found == of_process() + n_bytes + GB


@pytest.mark.parametrize("n_pixels, peak", [(88, 648.6), (701, 726.9)])
def test_a_new_worker_with_four_threads(n_pixels, peak):
    """The first tasks of its threads load the tables of astropy at the same time. ``peak`` is
    that of the whole worker in MB, in its first four tasks, measured."""
    ps_xdt = {"first": measurement_set(6, 36, 8)}
    _, stages = divided([(4, 2 * GB)], ps_xdt, image(n_pixels), n_image_channel=8)
    of_setup = stages.loc["setup"]
    assert of_setup.tasks_at_a_time == 4
    assert peak * MB <= of_setup.estimated_bytes <= 1.3 * peak * MB


@pytest.mark.parametrize("n_pixels, peak", [(1024, 75.8), (2048, 302.3)])
def test_the_weights_of_the_whole_band(n_pixels, peak):
    """The process of the application has a copy of their density for each task, here for eight
    image channels with few data. ``peak`` is measured, in MB above the process. A worker of a
    cluster has only those of its own tasks."""
    ps_xdt = {"first": measurement_set(6, 36, 8)}
    params = {"weighting": "uniform", "weighting_scope": "global"}
    estimates = {}
    for scheduler, beside in (("threads", GIB // 4), ("distributed", 0)):
        _, stages = divided(
            [(1, GB)],
            ps_xdt,
            image(n_pixels),
            n_image_channel=8,
            imaging_weights_params=params,
            compute_resources={"scheduler": scheduler},
        )
        of_stage = stages.loc["weights of the whole band"]
        assert of_stage.n_tasks == 8
        estimates[scheduler] = of_stage.estimated_bytes - of_process() - beside
    assert peak * MB <= estimates["threads"]
    assert of_process() + estimates["threads"] <= 1.3 * (PROCESS + peak * MB)
    # 5 copies fewer, each with 8 bytes for a pixel.
    assert estimates["threads"] - estimates["distributed"] == 5 * 8 * n_pixels**2


@pytest.mark.parametrize("scheduler, slots", [("synchronous", 1), ("threads", 3)])
def test_local_tasks_share_only_the_slots_of_the_scheduler(
    simple_sizes, scheduler, slots
):
    """The host may have more CPUs than the scheduler uses for simultaneous tasks."""
    resources = {
        "scheduler": scheduler,
        "n_worker_slots": slots,
        "memory_total_bytes": 100 * GB,
    }
    _, stages = simple_sizes([(1, 0)], thread_info=None, compute_resources=resources)
    assert stages.tasks_at_a_time.max() == slots
    assert (
        stages.loc["conclusion", "estimated_bytes"] == of_process(slots) + GIB // 4 + GB
    )


@pytest.mark.parametrize("options", [{}, MOSAIC])
def test_one_channel_has_the_psf_windows_of_a_cube(options):
    """Between the two storage limits, the band can keep whole functions. A single
    channel should never need a larger transform than the same channel of a cube."""
    from astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions import (
        region_psf_bytes,
    )

    band = image(1024)
    channel = band.isel(frequency=[0])
    params = config(n_terms=1, deconvolver="hogbom", **options)
    size = params["cycle_control_params"]["psf_region_size"]
    _, cube = region_psf_bytes(channel, size, np.inf, np.zeros((1, 2)))
    _, continuum = region_psf_bytes(
        channel, size, np.inf, np.zeros((1, 2)), n_taylor_terms=1
    )
    assert continuum == cube
    assert max(cube) < 1024
    _, window = continuum_task_memory._regions(channel, params)
    assert tuple(window) == cube
    _, whole = continuum_task_memory._regions(band, params)
    assert whole == [2048, 2048]


def test_single_channel_with_synchronous_regions():
    """One channel of a field has many regional PSFs but only one task at a time."""
    resources = {
        "scheduler": "synchronous",
        "n_worker_slots": 1,
        "memory_total_bytes": 16 * GB,
    }
    _, stages = divided(
        [(1, 0)],
        {"first": measurement_set(6, 36, 1)},
        image(1024),
        n_image_channel=1,
        thread_info=None,
        compute_resources=resources,
        n_terms=1,
        deconvolver="hogbom",
    )
    assert stages.loc[REGIONS, "n_tasks"] == 1
    assert (stages.tasks_at_a_time == 1).all()
