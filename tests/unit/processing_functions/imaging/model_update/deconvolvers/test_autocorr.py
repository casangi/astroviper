"""Autocorr-CLEAN component selection and image-domain flux accounting."""

import numpy as np
import pytest
from scipy.signal import convolve2d

from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)

ACTIVE = dict(
    autogain=0.25,
    automaxiter=32,
    autothreshold=0.1,
    hogbomgain=0.1,
    autopower=2.0,
    autoxmask=5,
    autoymask=3,
)

clean = DECONVOLVERS["autocorr"].deconvolve


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_extended_component_with_sidelobes(dtype):
    shape = (1, 1, 1, 31, 41)
    psf = np.zeros(shape, dtype=dtype)
    beam = psf[0, 0, 0]
    beam[15, 20] = 1
    beam[14, 18] = beam[16, 22] = -0.12
    sky = np.zeros_like(beam)
    sky[8, 10:20] = -1
    dirty = convolve2d(sky, beam, mode="same")
    residual = dirty.copy().reshape(shape)
    model = np.zeros_like(residual)
    result = clean(residual, psf, model, {**ACTIVE, "max_iter": 5, "gain": 0.35})
    assert result["n_scale_components"].item() >= 1
    assert np.linalg.norm(residual) < np.linalg.norm(dirty)
    np.testing.assert_allclose(
        residual.squeeze() + convolve2d(model.squeeze(), beam, mode="same"),
        dirty,
        atol=2e-6,
    )
    assert model[..., -1, :].max() == 0


def test_masks_limits_and_broadcast_psf():
    residual = np.zeros((2, 2, 2, 12, 15))
    residual[..., 1, 2] = -4
    residual[..., 2, 2] = 30
    psf = np.zeros_like(residual[:, :, :1])
    psf[..., 6, 7] = 2
    model = np.ones_like(residual)
    mask = np.zeros_like(residual, dtype=bool)
    mask[..., 1, 2] = True
    limits = np.arange(8).reshape(2, 2, 2) % 3
    params = dict(
        max_iter_per_cycle_updated=limits, gain=0.5, hogbomgain=0.5, threshold=1
    )
    result = clean(residual, psf, model, params, mask_cube=mask)
    np.testing.assert_array_equal(result["iterations_performed"], limits)
    np.testing.assert_allclose(residual[..., 1, 2], -4 * 0.5**limits)
    np.testing.assert_allclose(model[..., 1, 2], 1 - 2 * (1 - 0.5**limits))
    assert np.all(residual[..., 2, 2] == 30)
    result = clean(residual, psf, model, dict(threshold=4), mask_cube=mask)
    assert np.all(result["stop_code"] == 2)


@pytest.mark.parametrize(
    "name,value",
    [
        ("autogain", np.nan),
        ("autopower", np.inf),
        ("autoymask", -1),
        ("autocorr_refresh_steps", -1),
        ("autoxmask", -1),
        ("autocorr_point_run", 0),
        ("autocorr_window_mode", "half"),
        ("autocorr_window_mode", None),
    ],
)
def test_invalid_controls_leave_images_unchanged(name, value):
    plane = np.ones((1, 1, 1, 3, 3))
    model = np.zeros_like(plane)
    with pytest.raises(ValueError, match=name):
        clean(plane, plane.copy(), model, {name: value})
    assert not model.any()
    assert np.all(plane == 1)


def test_incremental_products_match_direct_sums(monkeypatch):
    """Native FFT sums and clipped add/subtract at opposite image edges."""
    from astroviper.processing_functions.imaging.model_update.deconvolvers import (
        autocorr,
    )

    rng = np.random.default_rng(515)
    shape = (7, 10)
    origin = np.array((3, 5))
    residual, beam = rng.normal(size=(2, *shape))
    products = autocorr._CorrelationProducts(residual, beam, origin, (1, 2), 1)

    def forbid_fft(*args, **kwargs):
        pytest.fail("incremental update called an FFT")

    monkeypatch.setattr(autocorr.fft, "rfft2", forbid_fft)
    monkeypatch.setattr(autocorr.fft, "irfft2", forbid_fft)

    def shifted(image, lag):
        out = np.zeros_like(image)
        for index in np.ndindex(shape):
            src = index - np.asarray(lag)
            if np.all((src >= 0) & (src < shape)):
                out[index] = image[tuple(src)]
        return out

    def autocorrelation(image):
        return np.array(
            [
                np.sum(image * np.roll(image, idx - origin, axis=(0, 1)))
                for idx in np.ndindex(shape)
            ]
        ).reshape(shape)

    bb = autocorrelation(beam)
    rr = autocorrelation(residual)
    rb = convolve2d(residual, beam, mode="full", boundary="wrap")
    # A full convolution starts at lag zero. Keep one period, then center it.
    rb = np.roll(rb[: shape[0], : shape[1]], origin, axis=(0, 1))
    for actual, expected in ((products.bb, bb), (products.rr, rr), (products.rb, rb)):
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    increments = [
        (np.array((0, 0)), 1.0),
        (np.array((1, -1)), 0.3),
        (np.array((-1, 1)), 0.3),
    ]
    products.increments.extend(increments)
    products.set_basis(initial=True)

    def smooth(image):
        return sum(weight * shifted(image, lag) for lag, weight in increments)

    wb, wbb, wr, wrb = map(smooth, (beam, bb, residual, rb))
    wwb, wwbb = smooth(wb), smooth(wbb)
    for index, flux, clustered in (((0, 9), 0.41, True), ((6, 0), -0.23, False)):
        lag = index - origin
        cross = wrb if clustered else rb
        rr += flux**2 * (wwbb if clustered else bb) - flux * (
            shifted(cross, -lag) + shifted(cross[::-1, ::-1], lag)
        )
        rb -= flux * shifted(wbb if clustered else bb, lag)
        wrb -= flux * shifted(wwbb if clustered else wbb, lag)
        wr -= flux * shifted(wwb if clustered else wb, lag)
        delta = flux * shifted(wb if clustered else beam, lag)
        residual -= delta
        np.testing.assert_allclose(
            products.subtract(index, flux, clustered), delta, atol=1e-12
        )
        for actual, expected in (
            (products.dirty, residual),
            (products.rr, rr),
            (products.rb, rb),
            (products.wrb, wrb),
            (products.wr, wr),
            (products.wb, wb),
            (products.wbb, wbb),
            (products.wwb, wwb),
            (products.wwbb, wwbb),
        ):
            np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_minor_loop_initializes_correlations_once(monkeypatch):
    from astroviper.processing_functions.imaging.model_update.deconvolvers import (
        autocorr,
    )

    residual = np.zeros((1, 1, 1, 19, 25))
    residual[..., 8, 5:16] = -1
    beam = np.zeros_like(residual)
    beam[..., 9, 12] = 1
    transforms = []
    for name in ("rfft2", "irfft2"):
        transform = getattr(autocorr.fft, name)

        def record(*args, transform=transform, **kwargs):
            transforms.append(transform.__name__)
            return transform(*args, **kwargs)

        monkeypatch.setattr(autocorr.fft, name, record)
    stats = clean(
        residual,
        beam,
        np.zeros_like(residual),
        {**ACTIVE, "max_iter": 6, "automaxiter": 9},
    )
    assert stats["iterations_performed"].item() == 6
    assert stats["n_scale_components"].item() > 1
    assert transforms.count("rfft2") == 2
    assert transforms.count("irfft2") == 3


def test_reference_defaults_and_forced_hogbom(monkeypatch):
    from astroviper.processing_functions.imaging.model_update.deconvolvers import (
        autocorr,
    )

    assert autocorr.DEFAULTS == dict(
        autothreshold=0,
        automaxiter=0,
        autogain=0,
        hogbomgain=0,
        autohogbom=False,
        autotrigger=1,
        autopower=1,
        autoxmask=0,
        autoymask=0,
        autocorr_refresh_steps=10,
        autocorr_window_mode="libra",
    )

    def no_correlations(*args, **kwargs):
        pytest.fail("point-only run initialized correlations")

    monkeypatch.setattr(autocorr, "_CorrelationProducts", no_correlations)
    residual = np.zeros((1, 1, 1, 9, 13))
    residual[..., 4, 6] = 4
    psf = residual.copy() / 4
    model = np.zeros_like(residual)
    stats = clean(residual, psf, model, {"max_iter": 2})
    assert stats["iterations_performed"].item() == 0
    stats = clean(
        residual,
        psf,
        model,
        {**ACTIVE, "autohogbom": True, "hogbomgain": 0.25, "gain": 1, "max_iter": 2},
    )
    assert stats["n_point_components"].item() == 2
    assert residual.max() == 2.25
    assert model.max() == 1.75


def test_hogbom_switch_requires_strict_gain_excess(monkeypatch):
    from astroviper.processing_functions.imaging.model_update.deconvolvers import (
        autocorr,
    )

    count = 0
    original = autocorr._CorrelationProducts.subtract

    def record(self, *args):
        nonlocal count
        count += 1
        return original(self, *args)

    monkeypatch.setattr(autocorr._CorrelationProducts, "subtract", record)
    residual = np.zeros((1, 1, 1, 11, 15))
    residual[..., 5, 7] = 1
    beam = residual.copy()
    # No fitted atoms; all four steps select a point. The first two gains sum
    # to exactly the trigger, so the third step still updates the products.
    stats = clean(
        residual,
        beam,
        np.zeros_like(beam),
        {
            **ACTIVE,
            "max_iter": 4,
            "autothreshold": 1,
            "hogbomgain": 0.25,
            "autotrigger": 0.5,
        },
    )
    assert stats["n_point_components"].item() == 4
    assert count == 3


def test_manual_and_automatic_central_window():
    from astroviper.processing_functions.imaging.model_update.deconvolvers.autocorr import (
        _window,
    )

    rr = np.ones((29, 39))
    rr[2, 0] = rr[0, 5] = rr[3, 3] = -1
    assert _window(rr, rr.shape, (0, 0)) == (6, 10)
    assert _window(rr, rr.shape, (0, 7)) == (0, 7)
    assert _window(np.ones((3, 5)), (3, 5), (0, 0)) == (0, 0)


@pytest.mark.parametrize("shape", [(81, 91), (80, 90), (1, 91)])
def test_initial_half_height_measures_gaussian_over_pedestal(shape):
    from astroviper.processing_functions.imaging.model_update.deconvolvers.autocorr import (
        _initial_half_height_radius,
    )

    y, x = np.indices(shape) - (np.array(shape) // 2)[:, None, None]
    acf = 0.7 + np.exp(-0.5 * ((y / 2) ** 2 + (x / 4) ** 2))
    # Two detached peaks exceed half height but must not enlarge the box.
    for dx in (-24, 24):
        acf += 0.8 * np.exp(-0.5 * (y**2 + (x - dx) ** 2))
    expected = (min(2, (shape[0] - 1) // 2), 4)
    assert _initial_half_height_radius(acf) == expected
    assert _initial_half_height_radius(acf.T) == expected[::-1]
    assert _initial_half_height_radius(np.ones(shape)) == (0, 0)


def test_initial_half_height_trims_secondary_maximum_in_corner():
    from astroviper.processing_functions.imaging.model_update.deconvolvers.autocorr import (
        _initial_half_height_radius,
    )

    y, x = np.ogrid[-12:13, -16:17]
    acf = np.exp(-0.5 * ((y / 2) ** 2 + (x / 3) ** 2))
    assert _initial_half_height_radius(acf) == (2, 3)
    acf[14, 19] = acf[10, 13] = 0.92
    assert _initial_half_height_radius(acf) == (1, 2)


def test_manual_widths_conflict_with_initial_half_height():
    dirty = np.ones((1, 1, 1, 5, 7))
    model = np.zeros_like(dirty)
    with pytest.raises(ValueError, match="initial_half_height.*autoxmask"):
        clean(
            dirty,
            dirty.copy(),
            model,
            {"autocorr_window_mode": "initial_half_height", "autoxmask": 1},
        )
    assert np.all(dirty == 1)
    assert not model.any()


def test_initial_half_height_checkpoint_is_per_plane_and_per_model(
    tmp_path, monkeypatch
):
    import xarray as xr

    from astroviper.processing_functions.imaging.model_update.deconvolvers import (
        autocorr,
    )
    from astroviper.utils.io.autocorr_checkpoint import model_update_checkpoint

    y, x = np.ogrid[-12:13, -16:17]
    narrow = np.zeros((25, 33))
    narrow[12, 16] = 1
    broad = np.exp(-0.5 * ((y / 1.5) ** 2 + (x / 2.5) ** 2))
    dirty = np.stack([narrow, broad])[None, :, None]
    beam = np.zeros_like(dirty)
    beam[..., 12, 16] = 1
    model = np.zeros_like(dirty)
    params = {
        **ACTIVE,
        "autoxmask": 0,
        "autoymask": 0,
        "autocorr_window_mode": "initial_half_height",
        "max_iter": 1,
    }
    original = autocorr._initial_half_height_radius
    measured = []

    def measure(acf):
        measured.append(original(acf))
        return measured[-1]

    monkeypatch.setattr(autocorr, "_initial_half_height_radius", measure)
    store = tmp_path / "image.img.zarr"
    for cycle in (0, 1, 2):
        image = xr.Dataset(coords={"frequency": [1.0, 2.0]})
        with model_update_checkpoint(
            True, store, image, "cube", fresh_model=cycle == 2
        ):
            state = image.encoding.setdefault("_correlation_state", {})
            residual = dirty.copy() if cycle == 0 else dirty[:, ::-1].copy()
            clean(
                residual,
                beam,
                model,
                {**params, "_correlation_state": state},
                input_checked=True,
            )
            radii = [state[(0, f, 0)]["initial_radius"] for f in range(2)]
        # The Gaussian ACF has widths sqrt(2) times the input widths.
        expected = [(0, 0), (2, 4)]
        assert radii == (expected if cycle < 2 else expected[::-1])
        assert measured == (expected if cycle < 2 else expected + expected[::-1])

    # A fresh model below threshold still supersedes the previous checkpoint.
    for fresh in (True, False):
        with model_update_checkpoint(True, store, image, "cube", fresh_model=fresh):
            assert image.encoding["_correlation_state"] == {}


@pytest.mark.parametrize(
    "first,second", [("libra", "initial_half_height"), ("initial_half_height", "libra")]
)
def test_changing_window_modes_starts_a_new_fit(first, second):
    y, x = np.ogrid[-12:13, -16:17]
    dirty = np.exp(-0.5 * ((y / 1.5) ** 2 + (x / 2.5) ** 2))[None, None, None]
    beam = np.zeros_like(dirty)
    beam[..., 12, 16] = 1
    state = {}

    def run(mode, cache, residual):
        model = np.zeros_like(residual)
        params = {
            **ACTIVE,
            "max_iter": 2,
            "autoxmask": 0,
            "autoymask": 0,
            "autocorr_window_mode": mode,
            "_correlation_state": cache,
        }
        clean(residual, beam, model, params, input_checked=True)
        return model

    run(first, state, dirty.copy())
    residual = dirty[..., ::-1, :].copy() + beam
    independent = residual.copy()
    np.testing.assert_array_equal(
        run(second, state, residual), run(second, {}, independent)
    )
    np.testing.assert_array_equal(residual, independent)
    assert ("initial_radius" in state[(0, 0, 0)]) == (second == "initial_half_height")


@pytest.mark.parametrize(
    "cutoff,steps,refresh",
    [
        (None, 9, False),
        (None, 10, True),
        (None, 11, True),
        (3, 2, False),
        (3, 3, True),
        (3, 4, True),
        (0, 0, True),
    ],
)
def test_refresh_uses_actual_subminor_iteration_count(
    monkeypatch, cutoff, steps, refresh
):
    from astroviper.processing_functions.imaging.model_update.deconvolvers import (
        autocorr,
    )

    events = []
    original_fit = autocorr._fit_cluster
    original_basis = autocorr._CorrelationProducts.set_basis

    def fit(*args):
        original_fit(*args)
        return steps

    def record(self, *, initial=False, refresh=False):
        events.append(refresh)
        original_basis(self, initial=initial, refresh=refresh)

    monkeypatch.setattr(autocorr, "_fit_cluster", fit)
    monkeypatch.setattr(autocorr._CorrelationProducts, "set_basis", record)
    residual = np.zeros((1, 1, 1, 11, 15))
    residual[..., 5, 4:10] = 1
    psf = np.zeros_like(residual)
    psf[..., 5, 7] = 1
    params = {**ACTIVE, "max_iter": 1}
    if cutoff is not None:
        params["autocorr_refresh_steps"] = cutoff
    clean(residual, psf, np.zeros_like(psf), params)
    assert events == [False, refresh]


def test_disk_checkpoint_rebases_residual_and_reuses_stationary_products(tmp_path):
    import xarray as xr

    from astroviper.processing_functions.imaging.model_update.deconvolvers import (
        autocorr,
    )
    from astroviper.utils.io.autocorr_checkpoint import model_update_checkpoint

    rng = np.random.default_rng(515)
    dirty = rng.normal(size=(11, 15))
    psf = np.zeros_like(dirty)
    psf[5, 7] = 1
    checkpoint_path = tmp_path / "test.img.zarr"
    key = (0, 0, 0)
    image = xr.Dataset(coords={"frequency": [1e9]})
    with model_update_checkpoint(True, checkpoint_path, image, "cube"):
        state = image.encoding.setdefault("_correlation_state", {})
        params = {**ACTIVE, "max_iter": 1, "_correlation_state": state}
        clean(
            dirty.copy()[None, None, None],
            psf[None, None, None],
            np.zeros((1, 1, 1, *dirty.shape)),
            params,
            input_checked=True,
        )
    assert "_correlation_state" not in image.encoding
    new_image = xr.Dataset(coords={"frequency": [1e9]})
    with model_update_checkpoint(True, checkpoint_path, new_image, "cube"):
        saved = new_image.encoding["_correlation_state"][key]
        residual = 2 * dirty[::-1]
        products = autocorr._CorrelationProducts(
            residual, psf, (5, 7), (3, 5), 1, auto_window=True, saved=saved
        )
        fresh = autocorr._CorrelationProducts(
            residual, psf, (5, 7), (3, 5), 1, auto_window=True
        )
        fresh.basis = saved["basis"].copy()
        fresh.set_basis(refresh=True)
        assert products.bb is saved["bb"]
        for name in ("wb", "wwb", "wbb", "wwbb", "support", "fitted"):
            np.testing.assert_array_equal(getattr(products, name), saved[name])
        for name in ("rb", "rr", "wr", "wrb"):
            np.testing.assert_allclose(
                getattr(products, name), getattr(fresh, name), atol=1e-12
            )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("refresh_steps", [0, 33])
def test_within_plane_threads_preserve_fit_and_checkpoint(dtype, refresh_steps):
    shape = (1, 1, 1, 31, 41)
    beam = np.zeros(shape, dtype=dtype)
    beam[..., 15, 20] = 1
    beam[..., 14, 18] = beam[..., 16, 22] = -0.12
    sky = np.zeros(shape[-2:], dtype=dtype)
    sky[7, 3:13] = -1
    sky[22, 24] = 3
    dirty = convolve2d(sky, beam.squeeze(), mode="same").reshape(shape)
    params = {
        **ACTIVE,
        "max_iter": 6,
        "gain": 0.35,
        "autocorr_refresh_steps": refresh_steps,
    }

    def run(threads):
        residual = dirty.copy()
        model = np.zeros_like(residual)
        state = {}
        stats = clean(
            residual,
            beam,
            model,
            {**params, "_correlation_state": state},
            processing_function_threads=threads,
            input_checked=True,
        )
        assert stats["n_point_components"].item() > 0
        assert stats["n_scale_components"].item() > 0
        return residual, model, stats, state[(0, 0, 0)]

    for serial, parallel in zip(run(1), run(4), strict=True):
        if isinstance(serial, dict):
            assert serial.keys() == parallel.keys()
            for key in serial:
                if key in {"signature", "basis"}:
                    assert serial[key] == parallel[key]
                else:
                    np.testing.assert_array_equal(serial[key], parallel[key])
        else:
            np.testing.assert_array_equal(serial, parallel)


def test_thread_budget_reaches_subminor_and_native_maps(monkeypatch):
    from threading import get_ident

    from astroviper.processing_functions.imaging.model_update.deconvolvers import (
        autocorr,
    )

    # Record the maps that worker threads actually update on this single plane.
    observed = set()

    class RecordingPool(autocorr.ThreadPoolExecutor):
        def submit(self, update, dest, *args):
            def record():
                observed.add((get_ident(), update.__name__, dest.shape))
                return update(dest, *args)

            return super().submit(record)

    monkeypatch.setattr(autocorr, "ThreadPoolExecutor", RecordingPool)
    residual = np.zeros((1, 1, 1, 19, 25))
    residual[..., 8, 5:16] = 1
    beam = np.zeros_like(residual)
    beam[..., 9, 12] = 1
    for threads in (1, 2):
        clean(
            residual.copy(),
            beam,
            np.zeros_like(beam),
            {**ACTIVE, "max_iter": 2},
            processing_function_threads=threads,
        )
        if threads == 1:
            assert not observed
    worker_ids, operations, shapes = zip(*observed, strict=True)
    assert len(set(worker_ids)) == 1
    assert get_ident() not in worker_ids
    assert {"update_map", "subtract_product"} <= set(operations)
    assert set(shapes) == {residual.shape[-2:]}


@pytest.fixture
def libra_planes():
    y, x = np.indices((31, 31)) - 15
    beam = np.exp(-(x * x + 2 * y * y) / 9) - 0.12 * np.exp(
        -((x - 5) ** 2 + (y + 3) ** 2) / 7
    )
    beam /= beam.max()
    extended = ((2 * x - y) ** 2 + 4 * (y + 1) ** 2 < 69).astype(float)
    dirty = convolve2d(extended, beam, mode="same") / 20 + 0.5 * np.roll(
        beam, (4, -6), (0, 1)
    )
    residual = dirty.astype(np.float32)[None, None, None]
    return residual, beam.astype(np.float32)[None, None, None]


@pytest.mark.parametrize("threads", [1, 4])
def test_native_products_against_libra_autocorrclean(
    threads, monkeypatch, libra_planes
):
    """Reference from AutoCleaner at 18665bb7, including incremental and FFT updates."""
    from astroviper.processing_functions.imaging.model_update.deconvolvers import (
        autocorr,
    )

    residual, beam = libra_planes
    model = np.zeros_like(residual)
    trace = []
    fit = autocorr._fit_cluster

    def record(*args):
        steps = fit(*args)
        trace.append((steps, abs(residual).max(), model.sum()))
        return steps

    monkeypatch.setattr(autocorr, "_fit_cluster", record)
    clean(
        residual,
        beam,
        model,
        {
            **ACTIVE,
            "max_iter": 10,
            "gain": 0.1,
            "automaxiter": 24,
            "autothreshold": 0.05,
            "autoxmask": 6,
            "autoymask": 6,
        },
        processing_function_threads=threads,
    )
    assert [row[0] for row in trace] == [24, 4, 1, 2, 0, 1, 1, 24, 24, 24, 24]
    np.testing.assert_allclose(trace[1][1:], [0.761588, 0.217382], atol=1e-6)
    np.testing.assert_allclose(trace[-1][1:], [0.461074, 1.47804], atol=5e-6)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize(
    "weight,beam_scale,threshold,trigger,limit,points,peak,flux",
    [
        (0.95, 1, 0, 1, 1, 0, 0.766257048, 0.206513003),
        (1, 2, 0, 1, 1, 0, 0.761587620, 0.217382133),
        (1, 1, 0.75, 1, 10, 0, 0.461073995, 1.47803760),
        (1, 1, 0, -1, 2, 1, 0.728532732, 0.45744589),
    ],
)
def test_libra_mask_normalization_switch_and_stop(
    libra_planes,
    threads,
    weight,
    beam_scale,
    threshold,
    trigger,
    limit,
    points,
    peak,
    flux,
):
    """Counts, unweighted residual peaks and model sums from AutoCleaner 18665bb7."""
    residual, beam = libra_planes
    model = np.zeros_like(residual)
    stats = clean(
        residual,
        beam_scale * beam,
        model,
        {
            **ACTIVE,
            "gain": 0.1,
            "max_iter": limit,
            "automaxiter": 24,
            "autothreshold": 0.05,
            "autoxmask": 6,
            "autoymask": 6,
            "threshold": threshold,
            "autotrigger": trigger,
        },
        mask_cube=np.full_like(residual, weight),
        processing_function_threads=threads,
    )
    assert stats["n_point_components"].item() == points
    assert stats["n_scale_components"].item() == limit - points
    np.testing.assert_allclose(
        [abs(residual).max(), model.sum()], [peak, flux], rtol=2e-6
    )


def test_mask_admits_centers_and_clips_cluster_at_edge(libra_planes):
    residual, beam = libra_planes
    residual[:] = np.roll(residual, -15, axis=-2)
    model = np.zeros_like(residual)
    mask = np.zeros_like(residual)
    mask[..., 0, 15] = 0.89
    params = {**ACTIVE, "max_iter": 1, "gain": 0.1}
    assert (
        clean(residual, beam, model, params, mask_cube=mask)[
            "iterations_performed"
        ].item()
        == 0
    )
    mask[..., 0, 15] = 1
    stats = clean(residual, beam, model, params, mask_cube=mask)
    assert stats["n_scale_components"].item() == 1
    assert np.count_nonzero(model[mask == 0]) > 0
    assert not model[..., -1, :].any()


def test_long_point_run_tests_threshold_at_libra_block_boundary():
    residual = np.ones((1, 1, 1, 1, 1), dtype=np.float64)
    psf = residual.copy()
    model = np.zeros_like(psf)
    stats = clean(
        residual,
        psf,
        model,
        dict(
            autohogbom=True,
            hogbomgain=0.001,
            max_iter=5000,
            max_iter_per_cycle=5000,
            threshold=0.5,
        ),
    )
    assert stats["iterations_performed"].item() == 2000
    assert stats["stop_code"].item() == 2
    np.testing.assert_allclose(residual.item(), 0.999**2000)
