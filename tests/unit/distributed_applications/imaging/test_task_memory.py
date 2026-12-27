"""What a task needs beside its images: against measured peaks and sizes by hand. The
functions for the parts of a model update and for the gridder have tests of their own against
measured peaks."""

import re
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from xradio.image import make_empty_sky_image

from astroviper.distributed_applications.imaging.task_memory import (
    memory_beside_images,
    wide_field_bytes,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
)
from astroviper.processing_functions.image_analysis.make_auto_mask import (
    auto_mask_bytes,
)
from astroviper.processing_functions.imaging.config_check import (
    CUBE_MOSAIC,
    CUBE_SINGLE_FIELD,
)
from astroviper.processing_functions.imaging.gridders.gridder_bytes import gridder_bytes
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_bytes import (
    deconvolver_bytes,
)
from astroviper.processing_functions.imaging.model_update.fit_point_sources_bytes import (
    fit_point_sources_bytes,
)
from astroviper.processing_functions.imaging.model_update.model_update_by_regions_bytes import (
    model_update_by_regions_bytes,
)
from astroviper.processing_functions.simulation.measurement_set_layout import (
    make_field_and_source_xds,
)

GIB = 1024**3
ARCMIN = np.pi / 180 / 60
CENTER = (1.0, 0.2)  # rad
CELL = ARCMIN / 2
# The Airy disk of a dish of 25 m has its first minimum at 50.3 arcmin at 1 GHz.
AIRY = {"func": "airy", "dish_diameter": 25.0, "max_rad_1GHz": None}


def measurement_set(frequency, n_time, n_baseline, dtype, phase_center=(CENTER,)):
    """Without numbers. Its times are those of the phase centres in turn."""
    shape = (n_time, n_baseline, len(frequency), 4)
    dims = ("time", "baseline_id", "frequency", "polarization")
    names = [f"field_{i}" for i in range(len(phase_center))]
    ms_xds = xr.Dataset(
        {
            "VISIBILITY": (dims, np.zeros(shape, dtype)),
            "WEIGHT": (dims, np.zeros(shape, "f4")),
            "FLAG": (dims, np.zeros(shape, bool)),
            "UVW": (("time", "baseline_id", "uvw_label"), np.zeros((*shape[:2], 3))),
        },
        coords={
            "time": np.arange(n_time),
            "frequency": np.array(frequency),
            "polarization": ["XX", "XY", "YX", "YY"],
            "field_name": ("time", np.resize(names, n_time)),
            "baseline_antenna1_name": ("baseline_id", n_baseline * ["a"]),
            "baseline_antenna2_name": ("baseline_id", n_baseline * ["b"]),
        },
        attrs={
            "data_groups": {
                "base": {
                    "correlated_data": "VISIBILITY",
                    "weight": "WEIGHT",
                    "flag": "FLAG",
                    "uvw": "UVW",
                    "field_and_source": "field_and_source_base_xds",
                }
            }
        },
    )
    return xr.DataTree.from_dict(
        {
            "/": ms_xds,
            "/antenna_xds": xr.Dataset(),
            "/field_and_source_base_xds": make_field_and_source_xds(
                names, np.array(phase_center), "icrs"
            ),
        }
    )


def image(frequency=(2e9, 3e9), n_per_cell=1):
    """50 x 60 arcmin, with ``n_per_cell`` pixels for ``CELL`` on each axis."""
    return make_empty_sky_image(
        phase_center=CENTER,
        image_size=[100 * n_per_cell, 120 * n_per_cell],
        cell_size=np.array([-CELL, CELL]) / n_per_cell,
        frequency_coords=np.array(frequency),
        pol_coords=list("IQUV"),
        time_coords=[0],
        direction_reference="icrs",
    )


def config(**options):
    """The parameters of a dirty image with the beams of a dish of 25 m."""
    return {
        "beam_models": [AIRY],
        "beam_params": None,
        "gridder": "w_projection",
        "gridding_kernel_params": None,
        "visibility_prediction_params": None,
        "deconvolver": "asp",
        "cycle_control_params": {"max_iter": 0, "max_cycles": 0},
        "clean_mask": None,
        "auto_mask_params": None,
        "fft_backend": "scipy",
        "processing_set_data_group_name": "base",
        "correlation_coords": ["XX", "XY", "YX", "YY"],
        "instrument_polarization_basis": "linear",
        "single_precision_image": True,
        "processing_function_threads": 2,
        "kernels": None,
        **options,
    }


def test_the_visibilities_of_the_channel_with_the_most_of_them_count():
    ps_xdt = {
        # Two channels of the data in the first image channel, and one in the second.
        "wide": measurement_set([1.95e9, 2.05e9, 3e9], 10, 20, "c16"),
        "other": measurement_set([2.9e9, 3.1e9], 100, 30, "c8"),
    }
    # In the second image channel: 200 samples of 16 + 4 + 1 bytes and 3000 x 2 of 8 + 4
    # + 1, both with four correlations, and three coordinates of 8 bytes for each uvw.
    stored = 200 * 4 * 21 + 6000 * 4 * 13 + 3200 * 24
    estimate, *_ = wide_field_bytes(ps_xdt, image(), config(), CUBE_SINGLE_FIELD)
    for_each_channel, once = estimate["visibilities"]
    # Measured peaks above a run without data, with one, two and four image channels in a
    # task: 4.4, 3.0 and 2.6 times the stored data of the task.
    for n_channel, peak in ((1, 4.4), (2, 3.0), (4, 2.6)):
        data = for_each_channel * n_channel + once
        assert peak <= data / (stored * n_channel) <= 1.3 * peak
    assert sum(of_task for _, of_task in estimate.values()) - once < 0.2 * GIB
    # The chunks of the store hold all four correlations, the copies only two of them.
    two = config(correlation_coords=["XX", "YY"])
    of_two = wide_field_bytes(ps_xdt, image(), two, CUBE_SINGLE_FIELD)[0][
        "visibilities"
    ]
    assert of_two[0] == for_each_channel
    assert 0.5 * once < of_two[1] < 0.6 * once


def around(l_m):
    """Right ascension and declination of offsets (l, m) in arcmin from the centre of the
    image."""
    return inverse_sin_project(np.array(CENTER), ARCMIN * np.array(l_m, float))


@pytest.mark.parametrize(
    "single, dtype", [(True, np.complex64), (False, np.complex128)]
)
@pytest.mark.parametrize("gridder", ["aw_projection", "a_projection"])
def test_the_pointings_that_reach_the_image_size_the_grid(gridder, single, dtype):
    """At 2 GHz the beam ends 25 arcmin from its centre. So the second pointing, 15 arcmin
    from the edge of the image, reaches it, and the last one does not."""
    pointing = [(0.0, 0.0), (0.0, 45.0), (52.0, 0.0)]
    ps_xdt = {"ms_0": measurement_set([2e9], 6, 1, "c8", around(pointing))}
    options = {"gridder": gridder, "single_precision_image": single}
    estimate, degridder, of_regions = wide_field_bytes(
        ps_xdt, image(), config(**options), CUBE_MOSAIC
    )
    # No copy of a beam reaches the image: half of it, the pointing and the beam. The sizes
    # for the FFTs are 108 and 216.
    n_pixels = (25 + 25.15) / 0.5 * (30 + 45 + 25.15) / 0.5
    assert 0.8 * 108 * 216 < n_pixels < 108 * 216
    shapes = (1, 1, 4, 100, 120), dtype, (108, 216), (6, 1, 4)
    options = {"to_stokes": True, "processing_function_threads": 2}
    of_image, _ = gridder_bytes(gridder, *shapes, **options)
    assert estimate["gridder"] == (0, of_image)
    assert estimate["tables of the beams"] == estimate["PSFs of the regions"] == (0, 0)
    assert (degridder, of_regions) == (0, None)


CLEANED = {"max_iter": 1000, "max_cycles": -1}


# An image without beam models: only its sizes are read.
LARGE = {"time": 1, "frequency": 3, "polarization": 4, "l": 2000, "m": 2400}


def of_deconvolver(deconvolver="asp", mask_box=None, kernels=None, shape=(2000, 2400)):
    """The deconvolver at four planes, with the threads of ``config()``."""
    return deconvolver_bytes(
        deconvolver,
        (1, 1, 4, *shape),
        np.float32,
        CLEANED,
        mask_box=mask_box,
        processing_function_threads=2,
        kernels=kernels,
    )


def needed_without_beam_models(**options):
    options = {"beam_models": None, "cycle_control_params": CLEANED, **options}
    img_xds = SimpleNamespace(sizes=LARGE)
    needs = memory_beside_images({}, img_xds, config(**options), CUBE_SINGLE_FIELD)
    assert needs["degridder_bytes"] == 0
    return needs["bytes_beside_images"], needs["deconvolver_bytes"]


def test_the_model_update_of_one_field():
    assert needed_without_beam_models() == ({}, of_deconvolver())
    # Asp has arrays of the size of the box around the mask.
    mask = np.zeros((2000, 2400), bool)
    assert needed_without_beam_models(clean_mask=mask)[1] == of_deconvolver(
        mask_box=(0, 0)
    )
    mask[[300, 700, 1100], [2000, 900, 800]] = True
    assert needed_without_beam_models(clean_mask=mask)[1] == of_deconvolver(
        mask_box=(801, 1201)
    )
    # An automatic mask is ready before the deconvolver starts: the larger one counts.
    params = {"fast_noise": False}
    of_mask = auto_mask_bytes(
        (1, 1, 4, 2000, 2400), np.float32, params, processing_function_threads=2
    )
    assert of_deconvolver("hogbom") < of_mask < of_deconvolver("asp")
    for deconvolver, larger in (("asp", of_deconvolver()), ("hogbom", of_mask)):
        options = {"deconvolver": deconvolver, "auto_mask_params": params}
        assert needed_without_beam_models(**options) == ({}, larger)
    no_updates = {"max_iter": 0, "max_cycles": 0}
    assert needed_without_beam_models(cycle_control_params=no_updates) == ({}, 0)


def test_the_automatic_mask_with_beam_models():
    """By default it has features of both signs, because Q, U and V have such sources. pyFFTW
    needs more memory for them, and with Hogbom the mask needs more than the deconvolver."""
    ps_xdt, img_xds = {"ms_0": measurement_set([2e9], 1, 1, "c8")}, image(n_per_cell=10)
    of_both_signs, of_one_sign = (
        auto_mask_bytes(
            (1, 1, 4, 1000, 1200),
            np.float32,
            {"negative_threshold": threshold},
            fft_backend="pyfftw",
        )
        for threshold in (None, 0.0)
    )
    assert of_deconvolver("hogbom", shape=(1000, 1200)) < of_one_sign < of_both_signs
    kept = 2 * 4 * 1000 * 8  # two sky models: 4 + 4 bytes for a pixel in four planes
    for params, of_mask in (
        ({}, of_both_signs),
        ({"negative_threshold": 0.0}, of_one_sign),
    ):
        arguments = config(
            deconvolver="hogbom",
            cycle_control_params=CLEANED,
            auto_mask_params=params,
            fft_backend="pyfftw",
        )
        needs = memory_beside_images(ps_xdt, img_xds, arguments, CUBE_SINGLE_FIELD)
        assert needs["deconvolver_bytes"] == of_mask + kept


def test_the_fit_of_the_point_sources():
    """It ends before the deconvolver starts: the larger one counts. With a clean box it has
    a mask, one byte for each pixel."""
    ps_xdt, img_xds = {"ms_0": measurement_set([2e9], 1, 1, "c8")}, image(n_per_cell=20)
    shape = (2000, 2400)
    of_fits = [fit_point_sources_bytes(shape, n, np.float32, 2) for n in (100, 1000)]
    cleaning, box = of_deconvolver("hogbom"), 4 * 2000 * 2400
    assert of_fits[0] < cleaning < of_fits[1]
    kept = 2 * 4 * 1000 * 8  # two sky models: 4 + 4 bytes for a pixel in four planes
    for n_source, clean_box, expected in (
        (100, None, cleaning),
        (1000, None, of_fits[1]),
        (1000, (10, 60, 20, 70), of_fits[1] + box),
    ):
        controls = {**CLEANED, "max_point_sources": n_source, "clean_box": clean_box}
        arguments = config(deconvolver="hogbom", cycle_control_params=controls)
        needs = memory_beside_images(ps_xdt, img_xds, arguments, CUBE_SINGLE_FIELD)
        assert needs["deconvolver_bytes"] == expected + kept


def test_the_start_of_the_graphics_card_counts_once():
    """Whichever kernel uses it: the bytes of the kernels do not have it."""
    for kernels, parts in (
        ("fast", {}),
        ("fast,asp=gpu", {"start of the graphics card": (0, GIB // 2)}),
        ("fast,asp=gpu,fft=gpu", {"start of the graphics card": (0, GIB // 2)}),
        ("fast,fft=gpu", {"start of the graphics card": (0, GIB // 2)}),
    ):
        expected = parts, of_deconvolver(kernels=kernels)
        assert needed_without_beam_models(kernels=kernels) == expected


@pytest.mark.parametrize(
    "deconvolver, of_model",
    [
        ("asp", 100 * 120),
        # They have one pixel for each iteration.
        ("hogbom", 1000),
        ("hogbom_many_threads", 1000),
    ],
)
def test_the_regions_of_a_mosaic(deconvolver, of_model):
    """2 x 3 squares of 25 x 20 arcmin. A task cleans one after the other."""
    ps_xdt = {"ms_0": measurement_set([2e9], 1, 1, "c8")}
    options = {"gridder": "aw_projection", "deconvolver": deconvolver}

    def needed(size, **changed):
        controls = {**CLEANED, "psf_region_size": size}
        arguments = config(cycle_control_params=controls, **options, **changed)
        return memory_beside_images(ps_xdt, image(), arguments, CUBE_MOSAIC)

    of_regions, of_one_psf = needed(25.0 * ARCMIN), needed(None)
    # A small mosaic keeps the whole PSFs, twice as long as the image.
    psf_shape = (200, 240)
    psfs = 6 * np.prod(psf_shape) * 4
    squares = [
        (l, l + 50, m, m + 40)  # noqa: E741
        for l in (0, 50)  # noqa: E741
        for m in (0, 40, 80)
    ]
    of_windows = model_update_by_regions_bytes(
        deconvolver,
        np.array(squares),
        psf_shape,
        (1, 1, 4, 100, 120),
        np.float32,
        CLEANED,
        2,
    )
    of_planes = of_deconvolver(deconvolver, shape=(100, 120))
    assert of_windows != of_planes
    assert of_regions["bytes_beside_images"]["PSFs of the regions"] == (0, psfs)
    assert of_one_psf["bytes_beside_images"]["PSFs of the regions"] == (0, 0)
    # Two sky models of four planes: 4 + 4 bytes for a pixel with flux, or whole planes.
    kept = 2 * 4 * min(8 * of_model, 4 * 100 * 120)
    for needs, cleaning in ((of_regions, of_windows), (of_one_psf, of_planes)):
        assert needs["deconvolver_bytes"] == cleaning + kept
        residual = needs["bytes_beside_images"]["residual before a model update"]
        assert residual == (0, 4 * 100 * 120 * 4)
    # With two levels of a model update one byte for each pixel, and two with a clean box.
    two_levels = {**CLEANED, "psf_region_size": None, "refinement_fraction": 0.1}
    for box, n_bytes in ((None, 1), ((10, 60, 20, 70), 2)):
        arguments = config(
            cycle_control_params=two_levels | {"clean_box": box}, **options
        )
        needs = memory_beside_images(ps_xdt, image(), arguments, CUBE_MOSAIC)
        assert needs["deconvolver_bytes"] == cleaning + kept + n_bytes * 4 * 100 * 120
    # A mask of 10 pixels.
    mask = np.arange(100 * 120).reshape(100, 120) < 10
    of_mask = needed(None, clean_mask=mask)["deconvolver_bytes"]
    cleaning = of_deconvolver(deconvolver, (1, 10), shape=(100, 120))
    assert of_mask == cleaning + 2 * 4 * 10 * 8


def test_the_degridder_counts_if_the_model_can_have_enough_pixels():
    """In each of four polarizations Hogbom changes one pixel in each of its 1000 iterations,
    and Asp can change all 12000."""
    ps_xdt = {"ms_0": measurement_set([2e9], 1, 1, "c8")}

    def needed(deconvolver, prediction, controls=CLEANED, clean_mask=None):
        arguments = config(
            deconvolver=deconvolver,
            visibility_prediction_params=prediction,
            cycle_control_params=controls,
            clean_mask=clean_mask,
        )
        needs = memory_beside_images(ps_xdt, image(), arguments, CUBE_SINGLE_FIELD)
        return needs["degridder_bytes"]

    def kept(n_pixels):
        return 2 * 4 * min(8 * n_pixels, 4 * 100 * 120)

    of_degridder = needed("hogbom", {"n_dft_pixels": 3999}) - kept(1000)
    assert of_degridder > 4 * 100 * 120 * 8
    assert needed("hogbom", {"n_dft_pixels": 4000}) == kept(1000)
    assert needed("asp", {"n_dft_pixels": 11999}) == of_degridder + kept(12000)
    assert needed("asp", {"n_dft_pixels": 12000}) == kept(12000)
    assert needed("asp", {"predict": "dft"}) == kept(12000)
    mask = np.arange(100 * 120).reshape(100, 120) < 100
    for deconvolver in ("hogbom", "asp"):
        few = {"n_dft_pixels": 100}
        assert needed(deconvolver, few, clean_mask=mask) == kept(100)
        assert needed(deconvolver, few, {"max_iter": 0, "max_cycles": -1}) == 0


@pytest.mark.parametrize(
    "deconvolver, memory_per_thread, n_tasks, warns",
    [
        # Of 1 GiB 0.2 GiB are for the task, and 0.265 GiB for each of 40 channels: three
        # channels of a task fit, and two beside the deconvolver.
        (0.0, 1.0, 14, False),
        (0.26, 1.0, 20, False),
        # Only the largest mask does not fit.
        (0.9, 1.0, 40, True),
    ],
)
def test_the_tasks_have_room_for_all_of_it(
    deconvolver, memory_per_thread, n_tasks, warns, monkeypatch
):
    found, messages = tasks(deconvolver, memory_per_thread, monkeypatch)
    assert found == n_tasks
    assert len(messages) == warns
    if warns:
        assert "0.9 GiB" in messages[0] and "processing_function_threads" in messages[0]


def test_few_channels_can_use_the_memory_of_a_worker(monkeypatch):
    """A task with one channel needs 0.465 GiB, and a thread has 0.125 GiB."""
    one = {"n_threads": 24, "workers": [(24, 3.0)]}
    four = {"n_threads": 24, "workers": [(6, 0.75)] * 4}
    for cluster, n_channels in ((one, 1), (one, 6), (four, 1), (four, 4)):
        found, messages = tasks(0.0, 0.125, monkeypatch, n_channels, **cluster)
        assert found == n_channels and not messages
    # Seven tasks of one worker, or two of a smaller one, have less than they need.
    for cluster, n_channels in ((one, 7), (four, 5), (one, 40)):
        with pytest.raises(
            AssertionError, match="Not enough cluster memory for a task"
        ):
            tasks(0.0, 0.125, monkeypatch, n_channels, **cluster)


def test_images_and_data_that_do_not_fit_are_an_error(monkeypatch):
    with pytest.raises(AssertionError, match="Not enough cluster memory") as error:
        tasks(0.9, 0.4, monkeypatch)
    # The largest part comes first, and the way out is named.
    assert re.search(
        "needs 0.26 GiB for visibilities, 0.2 GiB for tables of the beams, 0.0016 GiB for "
        "images. n_mapping_parallelism=",
        str(error.value),
    )


def tasks(deconvolver, memory_per_thread, monkeypatch, n_channels=40, **cluster):
    import toolviper.utils.logger as logger

    from astroviper.distributed_applications.imaging.image_cube_single_field import (
        calculate_mapping_parallelism_for_cube_imaging,
    )

    messages = []
    monkeypatch.setattr(logger, "warning", messages.append)
    sizes = {"time": 1, "frequency": n_channels, "polarization": 4, "l": 100, "m": 100}
    n_tasks = calculate_mapping_parallelism_for_cube_imaging(
        SimpleNamespace(sizes=sizes),
        True,
        None,
        {"n_threads": 1, "memory_per_thread": memory_per_thread, **cluster},
        # The images have 0.0016 GiB.
        bytes_beside_images={
            "visibilities": (int(0.263 * GIB), 0),
            "tables of the beams": (0, int(0.2 * GIB)),
        },
        deconvolver_bytes=int(deconvolver * GIB),
    )
    return n_tasks, messages
