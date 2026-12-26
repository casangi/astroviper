"""Tests of ``vis=fast`` and ``vis=gpu`` with the phase centres in place of the offsets of the
sources from them (``direction_offset``), as the prediction of a mosaic gives them.

The oracle is the reference kernel, with the offsets that NumPy calculates, on the calls of
``vis_cases.py``. The tests of ``vis=gpu`` need a graphics card.
"""

import numpy as np
import pytest

from astroviper._kernels import impl
from astroviper._kernels.gpu import _runtime
from astroviper._kernels.gpu import vis as gpu
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    direction_offset,
)
from astroviper.processing_functions.imaging.residual_update import predict_sky_model
from astroviper.processing_functions.visibility_prediction import (
    point_source_visibilities as prediction,
)
from tests.unit.kernels import vis_cases as vis
from tests.unit.processing_functions.imaging import mosaic_test_data
from tests.unit.processing_functions.visibility_prediction.test_point_source_visibilities import (
    one_source,
)

pytest.importorskip(
    "astroviper._kernels.fast.vis._vis_fast_ext",
    reason="the fast kernels are not built",
    exc_type=ModuleNotFoundError,
)
FAST = impl("vis", "calculate_visibilities", "fast")
GPU = impl("vis", "calculate_visibilities", "gpu", gpu_min_size=0)


@pytest.fixture(scope="module")
def device():
    try:
        return _runtime.require_device()
    except RuntimeError as error:
        pytest.skip(str(error))


@pytest.fixture(params=["fast", "gpu"])
def kernel(request):
    if request.param == "gpu":
        request.getfixturevalue("device")
    return request.param


def make_calls(dtype=np.complex64, **case):
    """A call with the phase centres of ``make_call()``, as many as its ``direction_offset`` has
    times, and the same call with the offsets of the sources from them."""
    call = vis.make_call(dtype=dtype, **case)
    n_time = len(call["direction_offset"])
    center = np.array([1.0, 0.6]) + np.linspace(0, 0.002, n_time)[:, None]
    offset = direction_offset(center[:, None], call["point_source_ra_dec"])
    return call | {"direction_offset": center}, call | {"direction_offset": offset}


@pytest.mark.parametrize("case", vis.CASES)
@pytest.mark.parametrize(
    "name, dtype", [("fast", np.complex64), ("fast", np.complex128), ("gpu", np.complex64)]
)  # fmt: skip
def test_agrees_with_the_offsets_of_numpy(request, name, dtype, case, monkeypatch):
    """Sources that move or not, and phase centres that move or not. One source is opposite to
    the phase centre. Baselines of 1e10 wavelengths show that the offsets have errors of at most
    4e-16."""
    entry = FAST if name == "fast" else GPU
    if entry is GPU:
        request.getfixturevalue("device")
    of_centers, of_offsets = make_calls(dtype, **vis.CASES[case])
    visibility = vis.run(entry, of_centers)
    if dtype == np.complex64:
        expected = vis.reference(of_offsets)
        vis.assert_agrees(visibility, expected, of_offsets["point_source_flux"])
        monkeypatch.setattr(gpu, "TILE_BYTES", 1)
        np.testing.assert_array_equal(vis.run(entry, of_centers), visibility)
    far = {"uvw": 3e5 * of_offsets["uvw"]}
    error = np.abs(vis.run(entry, of_centers | far) - vis.run(entry, of_offsets | far))
    turns = np.linalg.norm(far["uvw"], axis=-1).max() * vis.FREQUENCY.max() / 299792458
    of_sources = np.abs(of_offsets["point_source_flux"]).max(axis=(1, 2, 3)).sum()
    assert turns > 1e10 and error.max() <= 2 * np.pi * turns * 4e-16 * of_sources


@pytest.mark.parametrize("by_name", [False, True])
def test_the_reference_gets_the_offsets(by_name):
    """In a call that the kernels do not take, because the visibilities share memory with an
    input."""
    of_centers, of_offsets = make_calls()
    for call in (of_centers, of_offsets):
        call["visibility"] = np.zeros_like(call["visibility"])
        angles = call["visibility"].view(np.float64).ravel()[-3 * vis.N_ANTENNA :]
        call["parallactic_angle"] = angles.reshape(3, vis.N_ANTENNA)
    expected = vis.reference(of_offsets).astype(np.complex64)
    if by_name:
        FAST(**of_centers)
    else:
        FAST(*of_centers.values())
    np.testing.assert_array_equal(of_centers["visibility"], expected)


@pytest.mark.parametrize("entry", [FAST, GPU])
@pytest.mark.parametrize("shape", [(2, 2), (vis.N_TIME, 3)])
def test_a_wrong_shape_is_refused(entry, shape):
    call, _ = make_calls()
    before = call["visibility"].copy()
    with pytest.raises((RuntimeError, ValueError), match="direction_offset|broadcast"):
        entry(**call | {"direction_offset": np.zeros(shape)})
    np.testing.assert_array_equal(call["visibility"], before)


def test_the_memory_on_the_device(device):
    """A call uses no more than it says, and not much less."""
    from cupy.cuda import memory_hook

    class Most(memory_hook.MemoryHook):
        """Notes the largest number of bytes in use."""

        most = 0

        def malloc_postprocess(self, **_):
            self.most = max(self.most, device.pool.used_bytes())

    call, _ = make_calls(n_source=600)
    device.reclaim()
    used, needed = device.pool.used_bytes(), gpu._Prediction(call)._bytes(3, 2, 600)
    with Most() as memory:
        vis.run(GPU, call)
    assert 0.9 * needed < memory.most - used <= needed


def test_the_prediction_makes_no_offsets_in_single_precision(kernel, monkeypatch):
    """:func:`add_point_source_visibilities` gives the phase centres to the kernel for a
    ``complex64`` array. For ``complex128`` it makes the offsets, so that ``vis=fast`` agrees
    with the reference to 1e-12."""
    arguments, expected = one_source()
    response = dict(arguments["antenna_response"])
    n_time = len(expected)
    response["phase_center_ra_dec"] = (
        response["phase_center_ra_dec"] + np.linspace(0, 1e-3, n_time)[:, None]
    )
    arguments = arguments | {"antenna_response": response}
    expected = np.zeros_like(expected)
    prediction.add_point_source_visibilities(expected, **arguments)

    calls = []

    def noted(*args):
        calls.append(args)
        return direction_offset(*args)

    monkeypatch.setattr(prediction, "direction_offset", noted)
    options = {"kernels": {"selection": f"vis={kernel}", "gpu_min_size": {"vis": 0}}}
    if kernel == "fast":
        options = {"kernels": "vis=fast"}
    single = np.zeros(expected.shape, np.complex64)
    prediction.add_point_source_visibilities(single, **arguments, **options)
    assert not calls
    assert np.sqrt(np.mean(np.abs(single - expected) ** 2)) <= 2e-7
    double = np.zeros_like(expected)
    prediction.add_point_source_visibilities(double, **arguments, **options)
    assert len(calls) == 1
    np.testing.assert_allclose(double, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "kernels, dtype, moves",
    [
        ("vis=fast", np.complex64, False),
        ("vis=fast", np.complex128, False),
        (None, np.complex64, False),
        (None, np.complex64, True),
    ],
)
def test_the_blocks_of_pixels_do_not_depend_on_the_phase_centres(
    monkeypatch, kernels, dtype, moves
):
    """With 600 phase centres a block of 32 MB has 555 pixels, if the array of their offsets
    from these must be in it. An array that moves has no such array."""
    centers = np.random.default_rng(1).uniform(-0.01, 0.01, (300, 2))
    mosaic = mosaic_test_data.make_mosaic("circular", (1.0, 0.9), centers, n_time=2)
    img_xds = mosaic_test_data.make_image((1.0, 0.9), 50, 100, 1e-4)
    dims = ("time", "frequency", "polarization", "l", "m")
    for name in ("PRIMARY_BEAM", "SKY_MODEL"):
        img_xds[name] = (dims, np.ones((1, 1, 4, 50, 100)), {"type": "sky"})
    model = {"sky": "SKY_MODEL", "primary_beam": "PRIMARY_BEAM"}
    img_xds.attrs["data_groups"]["model"] = model
    n_pixel = []
    monkeypatch.setattr(
        predict_sky_model,
        "add_point_source_visibilities",
        lambda *args, **_: n_pixel.append(len(args[5])),
    )
    velocity = {"array_velocity": np.zeros((600, 3))} if moves else {}
    predict_sky_model.predict_sky_model_visibilities(
        {"ms_0": mosaic.ms_xdt},
        img_xds,
        {"antenna_responses": {"ms_0": mosaic.response | velocity}},
        "corrected",
        instrument_polarization_basis="circular",
        complex_dtype=dtype,
        kernels=kernels,
    )
    in_one = moves or (kernels is not None and dtype == np.complex64)
    assert n_pixel == [5000] if in_one else 24 * 600 * max(n_pixel) < 10e6
