"""Tests of the gridders with w layers on the GPU (``kernels="aw_image=gpu"`` and
``"w_image=gpu"``).

The oracle is the reference. The calls have the mosaics of ``aw_cases.py`` and the data of
``layered_gridder_cases.py``: both signs of w, two beam models with squint and leakage, a moved
image centre, samples without a weight, a direction or a finite value. The tests with the
fixture ``device`` need a graphics card, the others do not.
"""

import itertools
import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest

from astroviper._kernels import impl, resolve
from astroviper._kernels.gpu import _layers, _runtime, prewarm
from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_image import (
    AWSamples,
)
from astroviper.processing_functions.imaging.gridders.aw_projection.pixel_images import (
    PixelImages,
)
from astroviper.processing_functions.imaging.gridders.w_projection.gridder_w_projection import (
    WSamples,
)
from tests.unit.kernels import aw_cases as aw
from tests.unit.kernels.conftest import patch_device
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging import exact_small_mosaic
from tests.unit.processing_functions.imaging.gridders import (
    layered_gridder_cases as layered,
)
from tests.unit.processing_functions.imaging.gridders.aw_projection.aw_projection_test_data import (
    kernel_arguments,
    random_samples,
    table_case,
)
from tests.unit.processing_functions.imaging.mosaic_test_data import exact_responses

W, JONES, ROUND = "w_projection", "circular receptors", "round beam, two channels"
CASES = [
    W, JONES, "linear receptors", "a pointing outside of the image",
    "some elements, one layer", ROUND, "round beam, XX and YY",
]  # fmt: skip
ENTRIES = {
    "aw_image": ("aw_projection_image", "aw_projection_predict"),
    "w_image": ("w_projection_image", "w_projection_predict"),
}
#: The fields of a set of samples that have times.
ALONG_TIME = {"visibility", "weight", "uvw", "phase_center_lm", "pointing_lm"}
ALONG_TIME |= {"antenna_axes", "receptor_angle", "corrected_angle"}
#: The fields that have baselines or channels, and the number of this axis.
ALONG_BASELINE = {"visibility": 1, "weight": 1, "uvw": 1, "antenna1": 0, "antenna2": 0}
ALONG_CHANNEL = {"visibility": 2, "weight": 2, "frequency": 0, "channel_factor": 1}
#: Largest and rms difference from the reference, relative to the largest value: in single
#: precision, and in double precision for each kernel.
SINGLE = (5e-6, 1e-6)
DOUBLE = {"aw_image": (1e-12, 1e-13), "w_image": (1e-9, 1e-10)}


@pytest.fixture(scope="module")
def device():
    try:
        return _runtime.require_device()
    except RuntimeError as error:
        pytest.skip(str(error))


def make_call(name, dtype=np.complex64, n_uv=None):
    """The arguments of the two functions of a kernel: two sets of samples with different times,
    and two Taylor terms for each correlation. No input can be written."""
    if name == W:
        case = layered.layered_case(W)
        ms_xds = case.together["all"]
        visibility = ms_xds.VISIBILITY.values.copy()
        weight, uvw = ms_xds.WEIGHT_IMAGING.values.copy(), ms_xds.UVW.values.copy()
        weight[0, 0, 0, 1], weight[0, 1, 0, 1], visibility[0, 2, 0, 1] = 0, np.nan, 0
        uvw[0, 3, 1], uvw[2, 1, 2] = np.nan, np.inf
        uvw[-1, ::2, :2] *= 10.0  # some of them are longer than the grid
        sets = [WSamples(visibility, weight, uvw, ms_xds.frequency.values, None)]
        kernel, correlation, gcf_xds, last = "w_image", [2, 0, 1, 3], case.gcf_xds, 1.2
    else:
        case, call = aw._mosaic(name), aw.make_call(name)
        arguments = call.shared | {"w_layers": np.array(call.w_layers)}
        arguments |= {"channel_factor": None}
        arguments |= {"visibility": call.visibility.copy(), "weight": call.weight}
        sets = [AWSamples(*(arguments[field] for field in AWSamples._fields))]
        kernel, correlation = "aw_image", arguments["plane_correlation_index"]
        gcf_xds, last = case.aw_term_xds, n_uv or call.model.shape[-2:]
    (one_set,) = sets
    planes, parts = np.repeat(correlation, 2), []
    x = np.linspace(-0.5, 0.4, one_set.frequency.size)
    of_term = np.tile(x ** np.array([[0], [1]]), (len(correlation), 1))
    for times, factor in ((np.s_[:3], 1.0), (np.s_[3:], 0.7)):
        part = {key: getattr(one_set, key) for key in one_set._fields}
        part |= {key: part[key][times] for key in ALONG_TIME & part.keys()}
        part |= {"visibility": part["visibility"].astype(np.complex64)}
        parts.append(type(one_set)(**part | {"channel_factor": factor * of_term}))
    rng = np.random.default_rng(6)
    pixels = (len(planes), case.img_xds.sizes["l"], case.img_xds.sizes["m"])
    return SimpleNamespace(
        kernel=kernel,
        planes=planes,
        sets=parts,
        images=1e-3 * random_samples(rng, pixels).astype(dtype),
        model=random_samples(rng, pixels).astype(dtype),
        last=(case.img_xds, gcf_xds, last),
    )


def results(call, image_entry, predict_entry, threads=2):
    """Copies of the images, of their normalization and of the visibilities to which the two
    functions added theirs."""
    images, model = [image.copy() for image in call.images], list(call.model)
    normalization = np.zeros(len(images))
    of_kernel = (normalization,) if call.kernel == "w_image" else ()
    image_entry(images, *of_kernel, call.planes, call.sets, *call.last, threads)
    predicted = [
        s._replace(visibility=np.full(s.visibility.shape, 0.1 + 0j), weight=None)
        for s in call.sets
    ]
    predict_entry(predicted, model, call.planes, *call.last, threads)
    visibility = [s.visibility for s in predicted if s.visibility.size]
    return np.stack(images), normalization, np.concatenate(visibility or [np.zeros(0)])


def reference(call):
    return results(call, *(impl(call.kernel, e, "ref") for e in ENTRIES[call.kernel]))


def on_gpu(call, **options):
    bound = {"gpu_min_size": 0, "gpu_memory_limit": options.pop("limit", None)}
    entries = (impl(call.kernel, e, "gpu", **bound) for e in ENTRIES[call.kernel])
    return results(call, *entries, **options)


def assert_agrees(actual, expected, bounds=SINGLE):
    for one, other in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(np.isnan(one), np.isnan(other))
        difference = np.abs(np.nan_to_num(one) - np.nan_to_num(other))
        largest = np.nanmax(np.abs(other)) or 1.0
        errors = difference.max(), np.sqrt(np.mean(difference**2))
        for error, bound in zip(errors, bounds, strict=True):
            assert error <= bound * largest


def assert_same_bits(actual, expected):
    for one, other in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(one, other)


@pytest.fixture
def traced(tmp_path):
    """Runs a call as ``kernels`` selects the GPU with these options, and returns the results
    and the trace lines of the two functions."""

    def run(call, floor=0, limit=None):
        kernels = {"selection": f"{call.kernel}=gpu", "trace": str(tmp_path)}
        kernels |= {"gpu_min_size": {} if floor is None else {call.kernel: floor}}
        kernels |= {"gpu_memory_limit": limit}
        entries = (resolve(kernels, call.kernel, e) for e in ENTRIES[call.kernel])
        actual = results(call, *entries)
        (trace,) = tmp_path.iterdir()
        lines = [json.loads(line) for line in trace.read_text().splitlines()]
        return actual, [line for line in lines if line["kernel"] == call.kernel][-2:]

    return run


# ------------------------------------------------------------------- calls on the device
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("name", CASES)
def test_agrees_with_the_reference(device, traced, monkeypatch, name, dtype):
    """Also with small batches, and copies in many pieces. The bits are those of every run and of
    any number of threads."""
    call = make_call(name, dtype)
    bounds = SINGLE if dtype == np.complex64 else DOUBLE[call.kernel]
    expected = reference(call)
    assert np.abs(expected[2] - 0.1).max() > 1.0
    actual, lines = traced(call)
    assert [line["path"] for line in lines] == ["gpu"] * 2
    assert all(line["device_s"] > 0 for line in lines)
    assert_agrees(actual, expected, bounds)
    for threads in (1, 3):
        assert_same_bits(on_gpu(call, threads=threads), actual)
    for size, value in {
        "BATCH": 50,
        "PAIRS": 500,
        "PIECE_BYTES": 1000,
        "BLOCK": 20,
    }.items():
        monkeypatch.setattr(_layers, f"_{size}", value)
    assert_agrees(on_gpu(call), expected, bounds)


@pytest.mark.parametrize("name", [JONES, "linear receptors", ROUND])
def test_models_with_some_pixels(request, traced, monkeypatch, caplog, name):
    """The reference gives the bits that it gives for the whole images. On the device the
    Taylor terms of a correlation share the kernels of the samples, if there is room for their
    planes."""
    call = make_call(name)
    n_plane, *shape = call.model.shape
    rng = np.random.default_rng(3)
    pixels = rng.choice(np.prod(shape), 60, replace=False)
    pixels = np.unravel_index(pixels, shape)
    values = random_samples(rng, (n_plane // 2, 2, 60)).astype(np.complex64)
    # A Taylor term without flux.
    values[1, 1] = 0.0
    images = PixelImages(values, *pixels, shape)
    assert images.shape == (1, n_plane // 2, 2, *shape)
    full = np.zeros_like(call.model)
    full[(slice(None), *pixels)] = values.reshape(n_plane, -1)
    call.model = full
    expected = reference(call)
    call.model = [images[0, i, j] for i in range(n_plane // 2) for j in range(2)]
    assert_same_bits(reference(call), expected)

    device = request.getfixturevalue("device")
    actual, lines = traced(call)
    assert [line["path"] for line in lines] == ["gpu"] * 2
    assert_agrees(actual, expected)
    assert_same_bits(on_gpu(call, threads=3), actual)

    needed, device_bytes = [], _layers.LayeredCall.device_bytes

    def counted(self, fft_work_bytes):
        needed.append(device_bytes(self, fft_work_bytes))
        return needed[-1]

    monkeypatch.setattr(_layers.LayeredCall, "device_bytes", counted)
    monkeypatch.setattr(_layers, "_warned", set())

    def predict(limit):
        entry = impl("aw_image", "aw_projection_predict", "gpu", gpu_min_size=0, gpu_memory_limit=limit)  # fmt: skip
        sets = [
            s._replace(visibility=np.full(s.visibility.shape, 0.1 + 0j), weight=None)
            for s in call.sets
        ]
        entry(sets, call.model, call.planes, *call.last, 2)
        return np.concatenate([s.visibility for s in sets])

    device.reclaim()
    used = device.pool.used_bytes()
    assert_same_bits([predict(None)], actual[2:])
    (for_two, *_), needed[:] = needed[:], []
    with caplog.at_level(logging.WARNING, "astroviper.kernels"):
        with_one_plane = predict(used + for_two - 1)
    assert needed[0] == for_two > needed[-1] and not caplog.records
    assert_agrees([with_one_plane], expected[2:])


@pytest.mark.parametrize("name", [JONES, ROUND])
@pytest.mark.parametrize("n_uv", [(162, 174), (640, 738)])
def test_the_size_of_the_uv_grid(device, name, n_uv):
    """The last tile along an axis has fewer cells, and the kernels of the larger grid are wider
    than a tile."""
    call = make_call(name, np.complex128, n_uv)
    assert_agrees(on_gpu(call), reference(call), DOUBLE[call.kernel])


def test_real_models(device):
    for name, dtype in itertools.product((W, ROUND), (np.float32, np.float64)):
        call = make_call(name)
        call.model = call.model.real.astype(dtype)
        assert_agrees(on_gpu(call), reference(call))


@pytest.mark.parametrize("name", [JONES, "linear receptors", ROUND])
def test_the_prediction_is_the_adjoint_of_the_images(device, name):
    """``<G v, m> = <v, G* m>`` for the real parts: a sample with w < 0 counts as its
    conjugate."""
    call = make_call(name, np.complex128)
    call.images[:] = 0
    images, _, visibility = on_gpu(call)
    data = np.concatenate([s.visibility * s.weight for s in call.sets])
    is_used = np.isfinite(data).all(axis=-1) & (data != 0).all(axis=-1)
    np.testing.assert_allclose(
        np.vdot(call.model, images).real,
        np.vdot(visibility[is_used] - 0.1, data[is_used]).real,
        rtol=1e-6,  # the data are in single precision
    )


@pytest.mark.parametrize("run", [reference, on_gpu])
@pytest.mark.parametrize(
    "axis_of", [dict.fromkeys(ALONG_TIME, 0), ALONG_BASELINE, ALONG_CHANNEL]
)
@pytest.mark.parametrize("name", [W, JONES, ROUND])
def test_a_set_without_samples(request, name, axis_of, run):
    """It changes nothing, beside other sets and alone."""
    if run is on_gpu:
        request.getfixturevalue("device")
    call = make_call(name)
    expected, one_set = run(call), call.sets[0]
    empty = one_set._replace(
        **{
            key: np.take(getattr(one_set, key), [], axis)
            for key, axis in axis_of.items()
            if key in one_set._fields
        }
    )
    call.sets = [empty, *call.sets]
    assert_agrees(run(call), expected, DOUBLE[call.kernel])
    call.sets = [empty]
    images, normalization, _ = run(call)
    assert_same_bits((images, normalization), (call.images, np.zeros(len(images))))


@pytest.mark.parametrize("basis", ["circular", "linear"])
def test_visibilities_of_the_exact_interferometer(device, basis):
    """Sources in the beams of two antenna types, for the tolerance 1e-3 of the table."""
    case, rng = table_case(basis), np.random.default_rng(4)
    mosaic, img_xds = case.mosaic, case.img_xds
    arguments, n_uv = kernel_arguments(mosaic.ms_xdt, img_xds, case.aw_term_xds)
    pixels = [rng.integers(20, n - 20, 9) for n in (img_xds.l.size, img_xds.m.size)]
    lm = np.stack([img_xds.l.values[pixels[0]], img_xds.m.values[pixels[1]]], axis=-1)
    responses = exact_responses(mosaic, case.tangent_point, lm)
    flux = rng.normal(size=responses.shape[-2:])
    expected = np.einsum("tbfcqs,qs->tbfc", responses, flux)
    order = arguments["plane_correlation_index"]
    model = np.zeros((4, img_xds.l.size, img_xds.m.size), np.complex64)
    np.add.at(model, (slice(None), *pixels), mosaic.to_correlations[order] @ flux)
    fields = {key: arguments[key] for key in AWSamples._fields if key in arguments}
    samples = AWSamples(
        visibility=np.zeros(expected.shape, complex),
        weight=None,
        w_layers=np.array(aw.w_layers(arguments)),
        channel_factor=np.ones((4, expected.shape[2])),
        **fields,
    )
    predict = impl("aw_image", "aw_projection_predict", "gpu", gpu_min_size=0)
    predict([samples], list(model), order, img_xds, case.aw_term_xds, n_uv)
    error = np.abs(samples.visibility - expected)
    assert np.sqrt(np.mean(error**2)) < 2e-3 * np.sqrt(np.mean(np.abs(expected) ** 2))


@pytest.mark.parametrize("name", layered.CASES)
def test_the_gridders_run_it(device, name, tmp_path):
    """The images of all planes for several Measurement Sets, and the visibilities of a model."""
    case = layered.layered_case(name)
    model = layered.random_model(case).astype(np.complex64)
    selection = ",".join(f"{kernel}=gpu" for kernel in ENTRIES)
    kernels = {"selection": selection, "gpu_min_size": dict.fromkeys(ENTRIES, 0)}
    kernels |= {"trace": str(tmp_path)}
    actual, expected = (
        [
            *layered.grid_images(case, case.parts, dtype=np.complex64, kernels=value),
            *layered.degrid_model(case, case.parts, model, kernels=value).values(),
        ]
        for value in (kernels, None)
    )
    assert_agrees(actual, expected)
    # One correlation at a time in the Stokes planes, in the bits of the images on the device.
    stokes = layered.grid_images(
        case, case.parts, dtype=np.complex64, to_stokes=True, kernels=kernels
    )
    assert_same_bits(stokes, (layered.as_stokes_planes(case, *actual[:2]), actual[1]))
    (trace,) = tmp_path.iterdir()
    kernel = "w_image" if name == W else "aw_image"
    lines = [json.loads(line) for line in trace.read_text().splitlines()]
    lines = [line for line in lines if line["kernel"] in ("fft", kernel)]
    assert {(line["entry"], line.get("path")) for line in lines} == {
        (entry, "gpu") for entry in ENTRIES[kernel]
    }


@pytest.mark.parametrize(
    "basis, declination, jones_matrices, limit",
    [
        ("circular", -20.0, False, 1e-6),
        # The degridder predicts the faintest of the five sources, to its tolerance.
        ("linear", 75.0, True, 1e-3),
    ],
)
def test_the_mosaic_imager(device, basis, declination, jones_matrices, limit, tmp_path):
    """The small mosaic of ``test_image_cube_mosaic.py``, whose images are the true sky."""
    center, models = (1.0, np.radians(declination)), field.FIXED_BEAM_MODELS
    options, entries = {}, ENTRIES["aw_image"][:1]
    if jones_matrices:
        entries = ENTRIES["aw_image"]
        options = {
            # Listed sources are predicted by direct sums. Keep the five
            # sources on pixels so that the faintest exercises the degridder.
            "cycle_controls": {"max_point_sources": 0},
            "gridding_kernel_params": {"mueller_selection": list(range(16))},
            "visibility_prediction_params": {
                "n_dft_pixels": 4,
                "convolution_function_tolerance": limit,
            },
        }
    img_xds, _, _ = exact_small_mosaic.image(
        [exact_small_mosaic.observe(basis, center=center, models=models)],
        basis,
        center,
        gridder="aw_projection",
        beam_models=[field.beam_dataset(model, basis) for model in models],
        kernels={
            "selection": "fast,aw_image=gpu",
            "gpu_min_size": {"aw_image": 0},
            "trace": str(tmp_path),
        },
        **options,
    )
    error = field.errors(img_xds, exact_small_mosaic.SOURCES)
    assert max(values.max() for values in error.values()) < limit, error
    (trace,) = tmp_path.iterdir()
    lines = [json.loads(line) for line in trace.read_text().splitlines()]
    assert {
        (line["entry"], line["path"]) for line in lines if line["kernel"] == "aw_image"
    } == {(entry, "gpu") for entry in entries}


# ----------------------------------------------------------------- memory and errors
@pytest.mark.parametrize("name", [W, JONES, ROUND])
def test_the_memory_limit(device, traced, monkeypatch, caplog, name):
    """A call uses no more memory than it says, and leaves none behind but its page-locked
    buffers. With one byte less the reference runs it, which is logged once."""
    from cupy.cuda import memory_hook

    class Most(memory_hook.MemoryHook):
        """Notes the largest number of bytes in use."""

        most = 0

        def malloc_postprocess(self, **_):
            self.most = max(self.most, device.pool.used_bytes())

    needed, device_bytes = [], _layers.LayeredCall.device_bytes

    def counted(self, fft_work_bytes):
        needed.append(device_bytes(self, fft_work_bytes))
        return needed[-1]

    monkeypatch.setattr(_layers.LayeredCall, "device_bytes", counted)
    call = make_call(name)
    device.reclaim()
    used = device.pool.used_bytes()
    with Most() as memory:
        expected, _ = traced(call)
    limit = max(needed)
    assert 0.95 * limit < memory.most - used <= limit
    assert device.pool.total_bytes() == used
    device.reclaim()
    assert device.cp.get_default_pinned_memory_pool().n_free_blocks() == 0
    actual, lines = traced(call, limit=used + limit)
    assert [line["path"] for line in lines] == ["gpu"] * 2
    assert_same_bits(actual, expected)

    monkeypatch.setattr(_layers, "_warned", set())
    with caplog.at_level(logging.WARNING, "astroviper.kernels"):
        actual, lines = traced(call, limit=used + min(needed) - 1)
    routed = [(line["path"], line["reason"]) for line in lines]
    assert routed == [("routed", "does not fit")] * 2
    assert_agrees(actual, reference(call))
    (message,) = (record.getMessage() for record in caplog.records)
    assert f"{call.kernel}=gpu: a call needs {needed[0]} bytes" in message


@pytest.mark.parametrize("n_image", [0, 1])
def test_a_launch_that_fails(device, monkeypatch, n_image):
    """An error of the device is raised, not repeated on the CPU."""
    call = make_call(ROUND)
    used, module, launches = device.pool.used_bytes(), device.module, itertools.count()
    n_layer = len({w for s in call.sets for w in s.w_layers})

    def failing(*names):
        def add_layer(*args):
            if next(launches) == n_image * n_layer:
                raise device.errors[0](700)
            real(*args)

        kernels = module(*names)
        (name,) = (name for name in kernels if name.startswith("add_layer"))
        real = kernels[name]
        return kernels | {name: add_layer}

    patch_device(monkeypatch, device, "module", failing)
    images = [image.copy() for image in call.images]
    entry = impl("aw_image", "aw_projection_image", "gpu", gpu_min_size=0)
    with pytest.raises(RuntimeError, match="aw_image=gpu: CUDA error") as error:
        entry(images, call.planes, call.sets, *call.last, 2)
    written = "part of the results may be" if n_image else "nothing is"
    assert error.value.__notes__ == [f"aw_image=gpu: {written} written"]
    changed = [
        not np.array_equal(*pair) for pair in zip(images, call.images, strict=True)
    ]
    assert changed == [True] * n_image + [False] * (len(images) - n_image)
    assert device.pool.total_bytes() == used


@pytest.mark.parametrize("where", ["an array", "a sort", "a plan"])
def test_memory_that_is_gone_after_the_check(device, traced, monkeypatch, where):
    """Another program took it: the reference runs the call."""
    from cupy.cuda.cufft import CuFFTError

    error = {
        "an array": device.cp.cuda.memory.OutOfMemoryError(1, 2, 3),
        "a sort": MemoryError("std::bad_alloc"),
        "a plan": CuFFTError(2),  # CUFFT_ALLOC_FAILED
    }[where]

    def failing(*_):
        raise error

    if where == "a plan":
        patch_device(monkeypatch, device, "fft_plan", failing)
    else:
        monkeypatch.setattr(_layers.LayeredCall, "_grid_batch", failing)
    call = make_call(ROUND)
    actual, lines = traced(call)
    reasons = [line.get("reason") for line in lines]
    assert reasons == ["does not fit", "does not fit" if where == "a plan" else None]
    assert_agrees(actual, reference(call))


@pytest.mark.parametrize("name", [W, JONES, ROUND])
def test_a_call_that_begins_has_all_its_memory(device, traced, monkeypatch, name):
    """It needs no more device memory after its first copies, also for a second image with more
    samples than the first one."""
    call = make_call(name)
    is_first_channel = np.arange(call.sets[0].frequency.size) == 0
    of_first_image = np.arange(len(call.planes))[:, None] == 0
    call.sets = [
        s._replace(
            channel_factor=s.channel_factor * (is_first_channel | ~of_first_image)
        )
        for s in call.sets
    ]
    expected = on_gpu(call)
    pool, limit = device.pool, device.pool.get_limit()
    run, allocate = _layers.LayeredCall.run, _layers.LayeredCall._allocate

    def allocate_all(self, *args):
        allocate(self, *args)
        pool.set_limit(size=pool.total_bytes())

    def run_and_reset(self, *args):
        try:
            run(self, *args)
        finally:
            pool.set_limit(size=limit)

    monkeypatch.setattr(_layers.LayeredCall, "_allocate", allocate_all)
    monkeypatch.setattr(_layers.LayeredCall, "run", run_and_reset)
    actual, lines = traced(call)
    assert [line["path"] for line in lines] == ["gpu"] * 2
    assert_same_bits(actual, expected)


def test_prewarm(device):
    kernels = list(ENTRIES)
    selection = ",".join(f"{kernel}=gpu" for kernel in kernels)
    assert prewarm.prewarm(selection)["kernels"] == kernels
    with pytest.raises(RuntimeError, match=r"did not run .* \(does not fit\)"):
        prewarm.prewarm({"selection": selection, "gpu_memory_limit": 4096})


# ----------------------------------------------------------------- calls that it does not run
def without_samples(call):
    call.sets = [s._replace(uvw=np.full(s.uvw.shape, np.nan)) for s in call.sets]


def with_two_precisions(call):
    call.images = [*call.images[:-1], call.images[-1].astype(complex)]
    call.model = call.images


@pytest.mark.parametrize("name", [W, ROUND])
@pytest.mark.parametrize(
    "path, reason, change",
    [
        ("routed", "empty", without_samples),
        ("routed", "floor", lambda call: None),
        ("declined", None, with_two_precisions),
    ],
)
def test_the_reference_runs_the_call(traced, name, path, reason, change):
    call = make_call(name)
    change(call)
    actual, lines = traced(call, floor=2**40 if reason == "floor" else 0)
    assert [(line["path"], line.get("reason")) for line in lines] == [
        (path, reason)
    ] * 2
    assert_agrees(actual, reference(call))


@pytest.mark.parametrize(
    "name, limit", [(W, "TILES"), (JONES, "TILES"), (JONES, "NODES")]
)
def test_the_reference_runs_a_call_with_too_many_tiles_or_nodes(
    traced, monkeypatch, name, limit
):
    monkeypatch.setattr(_layers, f"_MAX_{limit}", 1)
    _, lines = traced(make_call(name))
    assert [line["path"] for line in lines] == ["declined"] * 2


def test_the_reference_raises_the_error_of_a_refused_call():
    call = make_call(JONES)
    before = call.images.copy()
    for change in (
        {"w_layers": np.array([1e9])},  # beyond the end of the table
        {"correlation_index": np.array([0, 1, 2, 7])},
        {"beam_model_map": call.sets[1].beam_model_map + 5},
        {"weight": call.sets[1].weight[..., :1]},
    ):
        sets = [call.sets[0], call.sets[1]._replace(**change)]
        errors = []
        for implementation in ("ref", "gpu"):
            entry = impl("aw_image", "aw_projection_image", implementation)
            with pytest.raises((RuntimeError, ValueError, TypeError)) as error:
                entry(call.images, call.planes, sets, *call.last, 2)
            errors.append((error.type, str(error.value)))
            call.images[:] = before
        assert errors[0] == errors[1]
    call = make_call(ROUND, n_uv=(161, 174))
    for implementation in ("ref", "gpu"):
        entry = impl("aw_image", "aw_projection_image", implementation)
        with pytest.raises(ValueError, match="even sizes"):
            entry(call.images, call.planes, call.sets, *call.last, 2)


def test_bind_names_what_it_does_not_have():
    from astroviper._kernels.gpu import aw_image, w_image

    for module, name in ((aw_image, "w_projection_image"), (w_image, "grid")):
        with pytest.raises(ValueError, match=f"'{name}' is not an entry"):
            module.bind(name)
