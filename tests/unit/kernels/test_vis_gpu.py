"""Tests of the visibilities of point sources on the GPU (``kernels="vis=gpu"``).

The oracle is the reference kernel, on the calls of ``vis_cases.py``. The tests with the
fixture ``device`` need a graphics card, the others do not.
"""

import itertools
import json
import logging

import numpy as np
import pytest

from astroviper._kernels import impl, resolve
from astroviper._kernels.gpu import _runtime, prewarm
from astroviper._kernels.gpu import vis as gpu
from astroviper.processing_functions.visibility_prediction.point_source_visibilities import (
    add_point_source_visibilities,
)
from tests.unit.kernels import vis_cases as vis
from tests.unit.kernels.conftest import patch_device
from tests.unit.processing_functions.simulation import exact_interferometer as exact
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    INDEX,
    aperture_model,
    as_dataset,
)
from tests.unit.processing_functions.visibility_prediction.test_point_source_visibilities import (
    one_source,
)

pytest.importorskip(
    "astroviper._kernels.fast.vis._vis_fast_ext",
    reason="the fast kernels are not built",
    exc_type=ModuleNotFoundError,
)
GPU = impl("vis", "calculate_visibilities", "gpu", gpu_min_size=0)
FAST = impl("vis", "calculate_visibilities", "fast")


@pytest.fixture(scope="module")
def device():
    try:
        return _runtime.require_device()
    except RuntimeError as error:
        pytest.skip(str(error))


@pytest.fixture
def traced(tmp_path):
    """Runs a call as ``kernels`` selects ``vis=gpu`` with these options, and returns the
    visibilities and the trace line."""

    def run(call, floor=0, limit=None):
        kernels = {"selection": "vis=gpu", "trace": str(tmp_path)}
        kernels |= {"gpu_min_size": {} if floor is None else {"vis": floor}}
        kernels |= {"gpu_memory_limit": limit}
        entry = resolve(kernels, "vis", "calculate_visibilities")
        visibility = vis.run(entry, call)
        (trace,) = tmp_path.iterdir()
        return visibility, json.loads(trace.read_text().splitlines()[-1])

    return run


# ------------------------------------------------------------------- calls on the device
CASES = vis.CASES | vis.EFFECT_CASES


@pytest.mark.parametrize("case", CASES)
def test_agrees_with_the_reference(device, traced, monkeypatch, case):
    """In one tile, and with the same bits in tiles of one time, one channel and 256 sources."""
    call = vis.make_call(dtype=np.complex64, **CASES[case])
    visibility, line = traced(call)
    assert line["path"] == "gpu" and line["device_s"] > 0
    vis.assert_agrees(visibility, vis.reference(call), call["point_source_flux"])
    monkeypatch.setattr(gpu, "TILE_BYTES", 1)
    np.testing.assert_array_equal(vis.run(GPU, call), visibility)


def test_errors_in_single_precision(device):
    vis.check_errors_in_single_precision(GPU, of_sum=1.5e-7)
    vis.check_means_over_any_number_of_turns(GPU)


def test_symmetric_beam_models(device):
    """No beam, Airy disks with and without a blockage and a cut, those of CASA, one with a
    negative diameter, which the reference takes, and a polynomial of the radius as it is,
    not rounded as in CASA."""
    disk = {"func": "airy", "dish_diameter": 12.0, "max_rad_1GHz": 0.03}
    casa, blocked = {"func": "casa_airy"}, {"blockage_diameter": 1.5}
    models = [disk | {"func": "none"}, disk | {"max_rad_1GHz": None}, disk | blocked]
    models += [disk | casa, disk | casa | blocked, disk | {"dish_diameter": -12.0}]
    call = vis.make_call(dtype=np.complex64)
    exact = call["beam_models"][5] | {"n_sample": 0}
    call["beam_models"] = [*vis.packed(models), exact]
    call["beam_model_map"] = np.arange(7)
    vis.assert_agrees(
        vis.run(GPU, call), vis.reference(call), call["point_source_flux"]
    )


def test_airy_disks_beyond_the_table_of_the_radial_functions(device, traced):
    """Without a cut, at 275 and 350 GHz: the arguments of J_1 are 270 to 12,000 for the sources
    that have a flux here. The error is relative to their small visibilities."""
    disk = {"func": "airy", "dish_diameter": 12.0, "max_rad_1GHz": None}
    call = vis.make_call(dtype=np.complex64)
    call["visibility"][:] = 0
    call["frequency"], call["uvw"] = 250 * call["frequency"], call["uvw"] / 250
    call["beam_models"] = vis.packed([disk, disk | {"blockage_diameter": 1.5}])
    call["beam_model_map"] = np.arange(7) % 2
    distance = np.hypot(*call["direction_offset"][0, :, :2].T)
    call["point_source_flux"][distance < 0.015] = 0
    visibility, line = traced(call)
    assert line["path"] == "gpu"
    expected = vis.reference(call)
    assert np.abs(visibility - expected).max() <= 1e-4 * np.abs(expected).max()


def test_more_baselines_than_a_block_of_threads(device):
    """The same baselines 20 times have the same visibilities 20 times."""
    call = vis.make_call(dtype=np.complex64)
    expected = np.concatenate([vis.run(GPU, call)] * 20, axis=1)
    many = {name: np.tile(call[name], 20) for name in ("antenna1", "antenna2")}
    for name in ("uvw", "visibility"):
        many[name] = np.concatenate([call[name]] * 20, axis=1)
    assert many["antenna1"].size > gpu._SUM_THREADS
    np.testing.assert_array_equal(vis.run(GPU, call | many), expected)


def test_more_times_and_channels_than_a_launch_has_blocks(device):
    """With one baseline, eight sources and one element the memory of a tile has room for them."""
    one = dict.fromkeys(("visibility", "uvw"), np.s_[:, 1:2])
    one |= dict.fromkeys(("antenna1", "antenna2"), np.s_[1:2])
    shape = {"n_time": 33000, "n_source": 8, "full_axes": False, "parts": one}
    elements = {"correlation_index": [0], "mueller_selection": [0]}
    call = vis.make_call(dtype=np.complex64, **shape, **elements)
    n_time, n_channel, _ = gpu._Prediction(call)._tile(gpu.TILE_BYTES)
    assert n_time * n_channel <= gpu._MAX_GRID < 2 * 33000
    vis.assert_agrees(
        vis.run(GPU, call), vis.reference(call), call["point_source_flux"]
    )


def test_sources_behind_and_far_from_the_antennas(device):
    vis.check_sources_behind_and_far_from_the_antennas(GPU, np.complex64, 1e-4)


@pytest.mark.parametrize("tile_bytes", [gpu.TILE_BYTES, 1])
def test_uvw_that_are_not_differences_between_antennas(device, monkeypatch, tile_bytes):
    monkeypatch.setattr(gpu, "TILE_BYTES", tile_bytes)
    vis.check_uvw_that_are_not_differences_between_antennas(GPU)


def test_pointing_that_is_nan(device):
    vis.check_pointing_that_is_nan(GPU)


def test_the_prediction_hands_single_precision_over(device, tmp_path):
    """``add_point_source_visibilities`` gives an array of complex64 to the GPU as it is: a
    source of 1 Jy has an error of at most 2e-7 Jy rms."""
    arguments, expected = one_source()
    visibility = np.zeros(expected.shape, np.complex64)
    kernels = {
        "selection": "vis=gpu",
        "gpu_min_size": {"vis": 0},
        "trace": str(tmp_path),
    }
    add_point_source_visibilities(visibility, **arguments, kernels=kernels)
    (trace,) = tmp_path.iterdir()
    assert json.loads(trace.read_text())["path"] == "gpu"
    assert np.sqrt(np.mean(np.abs(visibility - expected) ** 2)) <= 2e-7


def test_a_call_leaves_only_the_table_on_the_device(device):
    call = vis.make_call(dtype=np.complex64)
    device.reclaim()
    before = device.pool.used_bytes()
    expected = vis.run(GPU, call)
    table = _runtime.pool_bytes(gpu._table.nbytes)
    assert device.pool.total_bytes() == device.pool.used_bytes() == before + table
    GPU(*call.values())  # by position, as the simulator does
    np.testing.assert_array_equal(call["visibility"], expected)
    assert device.reclaim() and gpu._table is None


@pytest.mark.parametrize("effects", [(), vis.EFFECTS])
def test_the_memory_limit(device, traced, monkeypatch, caplog, effects):
    """The bits do not depend on the tiles, and a call uses no more memory than it says:
    in one tile, and in the smallest ones of one time, one channel and 256 sources. With one
    byte less than these need ``vis=fast`` runs the call, which is logged once."""
    from cupy.cuda import memory_hook

    class Most(memory_hook.MemoryHook):
        """Notes the largest number of bytes in use."""

        most = 0

        def malloc_postprocess(self, **_):
            self.most = max(self.most, device.pool.used_bytes())

    call = vis.make_call(dtype=np.complex64, n_source=600, effects=effects)
    expected, _ = traced(call)
    prediction = gpu._Prediction(call)
    device.reclaim()
    used = device.pool.used_bytes()
    for tile in ((3, 2, 600), (1, 1, 256)):
        needed = prediction._bytes(*tile)
        with Most() as memory:
            visibility, line = traced(call, limit=used + needed)
        assert line["path"] == "gpu" and 0.9 * needed < memory.most - used <= needed
        np.testing.assert_array_equal(visibility, expected)

    monkeypatch.setattr(gpu, "_warned", False)
    for _ in range(2):
        with caplog.at_level(logging.WARNING, "astroviper.kernels"):
            visibility, line = traced(call, limit=used + needed - 1)
        assert (line["path"], line["reason"]) == ("routed", "does not fit")
        np.testing.assert_array_equal(visibility, vis.run(FAST, call))
    (message,) = (record.getMessage() for record in caplog.records)
    assert f"a call needs at least {needed} bytes of device memory" in message


@pytest.mark.parametrize(
    "launch, note", [(1, "nothing is"), (2, "part of the visibilities may be")]
)
def test_a_launch_that_fails(device, monkeypatch, launch, note):
    """An error of the device is raised, not repeated on the CPU. In tiles of one time, one
    channel and 256 of the 300 sources the launches 0 and 1 complete the first ones."""
    call = vis.make_call(dtype=np.complex64)
    vis.run(GPU, call)
    used, before = device.pool.used_bytes(), call["visibility"].copy()
    module, launches = device.module, itertools.count()

    def failing(*names):
        kernels = module(*names)

        def add_parts(*args):
            if next(launches) == launch:
                raise device.errors[0](700)
            kernels["add_parts"](*args)

        return kernels | {"add_parts": add_parts}

    monkeypatch.setattr(gpu, "TILE_BYTES", 1)
    patch_device(monkeypatch, device, "module", failing)
    with pytest.raises(RuntimeError, match="vis=gpu: CUDA error") as error:
        GPU(**call)
    assert error.value.__notes__ == [f"vis=gpu: {note} written"]
    changed = call["visibility"] != before
    assert changed[0, :, 0].all() == (launch == 2)
    changed[0, :, 0] = False
    assert not changed.any()
    assert device.pool.total_bytes() == used


def test_memory_that_is_gone_after_the_check(device, traced, monkeypatch):
    """Another program took it: ``vis=fast`` runs the call."""

    def failing(*_):
        raise device.cp.cuda.memory.OutOfMemoryError(1, 2, 3)

    monkeypatch.setattr(gpu._Prediction, "_add_sources", failing)
    call = vis.make_call(dtype=np.complex64)
    visibility, line = traced(call)
    assert (line["path"], line["reason"]) == ("routed", "does not fit")
    np.testing.assert_array_equal(visibility, vis.run(FAST, call))


def test_prewarm(device, monkeypatch):
    """After it the calls without a mean antenna and with one compile nothing."""
    monkeypatch.setattr(device, "_modules", {})
    assert prewarm.prewarm("vis=gpu")["kernels"] == ["vis"]
    compiled = set(device._modules)
    call = vis.make_call(dtype=np.complex64)
    # Without the baselines of the last antenna, which is the mean one here.
    others = (call["antenna2"] < vis.N_ANTENNA - 1).nonzero()[0]
    for name, axis in (("visibility", 1), ("uvw", 1), ("antenna1", 0), ("antenna2", 0)):
        call[name] = np.ascontiguousarray(np.take(call[name], others, axis=axis))
    means = {
        "channel_width": 1e6,
        "mean_antenna_weight": np.ones(1),
        "mean_antenna_map": np.zeros(vis.N_ANTENNA - 1, int),
    }
    for selection in (np.arange(16), np.array([0, 5, 10, 15])):
        for effects in ({}, means):
            vis.run(GPU, call | {"mueller_selection": selection} | effects)
    assert set(device._modules) == compiled
    with pytest.raises(RuntimeError, match=r"did not run .* \(does not fit\)"):
        prewarm.prewarm({"selection": "vis=gpu", "gpu_memory_limit": 4096})


# ----------------------------------------------------------------- calls that it does not run
def without_sources(call):
    none = {
        name: call[name][:, :0] for name in ("direction_offset", "point_source_ra_dec")
    }
    return none | {"point_source_flux": call["point_source_flux"][:0]}


def with_aperture_model(**changes):
    """The change of a call to a synthetic aperture model with ``changes`` of its values."""
    model = as_dataset(aperture_model(3) | changes, ["RR", "RL", "LR", "LL"])
    return lambda call: {"beam_models": vis.packed([model]) + call["beam_models"][1:]}


def with_odd_terms(call):
    """n - m of the terms of the first model is odd."""
    first, *others = call["beam_models"]
    return {
        "beam_models": [first | {"radial_order": first["radial_order"] + 1}, *others]
    }


@pytest.mark.parametrize(
    "reason, change",
    [
        ("empty", without_sources),
        ("complex128", lambda call: {"visibility": call["visibility"].astype(complex)}),
        ("floor", lambda call: {}),
        ("beam model", with_odd_terms),
        ("beam model", with_aperture_model(index=np.append(INDEX[:-1], 144))),  # n = 16
        ("beam model", with_aperture_model(radius=np.full((1, 3), 30.0), axis_ratio=np.full((1, 3), 1.1), max_radius_1ghz=0.4)),  # k = 277
        # without an end, and a source on the other side of the sky
        ("beam model", lambda call: {"beam_models": vis.beam_models(beyond_valid_radius="extrapolate")}),
    ],
)  # fmt: skip
def test_vis_fast_runs_a_call_that_the_gpu_does_not_take(traced, reason, change):
    call = vis.make_call(dtype=np.complex64)
    call |= change(call)
    visibility, line = traced(call, floor=None if reason == "floor" else 0)
    assert (line["path"], line["reason"]) == ("routed", reason)
    np.testing.assert_array_equal(visibility, vis.run(FAST, call))


def test_the_largest_radius_at_which_a_call_needs_the_beams():
    """The bound is not far above the largest sine of an angle between a source and a pointing
    at any time, and a direction that is NaN does not count."""
    call = vis.make_call(**vis.CASES["aperture models without an end"])
    pointing, source = (
        exact.unit_vector(call[name])
        for name in ("pointing_ra_dec", "point_source_ra_dec")
    )
    largest = np.linalg.norm(
        np.cross(pointing[:, :, None], source[:, None]), axis=-1
    ).max()
    assert largest < gpu._largest_radius(call) < 1.05 * largest
    before = gpu._largest_radius(call)
    call["pointing_ra_dec"][1, 4, 0] = call["point_source_ra_dec"][2, 9, 1] = np.nan
    assert gpu._largest_radius(call) == pytest.approx(before, rel=0.02)
    # A smoothed channel needs the beams at the middle of the next one, too.
    call = vis.make_call(effects=vis.SMOOTHED)
    width = call["channel_width"] / call["frequency"].min()
    without = gpu._largest_radius(call | {"channel_width": 0.0})
    assert gpu._largest_radius(call) == pytest.approx((1 + width) * without)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("change", vis.REFUSED)
def test_the_reference_judges_a_call_that_vis_fast_does_not_take(change, dtype):
    vis.check_refused_call(GPU, change, dtype)


def test_without_the_fast_kernel(monkeypatch):
    def missing(*_):
        raise ImportError("vis=fast: not built")

    monkeypatch.setattr(gpu, "impl", missing)
    assert not gpu.available()
    for function in (gpu.check_environment, GPU):
        with pytest.raises(ImportError, match="vis=gpu needs vis=fast: not built"):
            function()
