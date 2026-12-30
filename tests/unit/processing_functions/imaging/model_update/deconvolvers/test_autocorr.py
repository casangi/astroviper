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
    sky[2, 3:13] = -1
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
    """Change the cluster, clean at opposite edges, and remove a lag pair."""
    from astroviper.processing_functions.imaging.model_update.deconvolvers import (
        autocorr,
    )

    rng = np.random.default_rng(515)
    residual = rng.normal(size=(7, 10))
    beam = rng.normal(size=residual.shape)
    origin = (2, 6)
    radius = (1, 2)
    cache = autocorr._CorrelationProducts(residual, beam, origin, radius, 1)
    dirty = cache.dirty.copy()

    def forbid_fft(*args, **kwargs):
        pytest.fail("incremental update called an FFT")

    monkeypatch.setattr(autocorr.fft, "rfft2", forbid_fft)
    monkeypatch.setattr(autocorr.fft, "irfft2", forbid_fft)

    def correlate(left, right):
        # Direct definition on the padded translation grid.
        return np.array(
            [
                np.sum(left * np.roll(right, lag, axis=(0, 1)))
                for lag in np.ndindex(left.shape)
            ]
        ).reshape(left.shape)

    def smooth(array, basis):
        return sum(
            weight * np.roll(array, lag, axis=(0, 1)) for lag, weight in basis.items()
        )

    diag = {(0, 0): 1.0, (1, -1): 0.3, (-1, 1): 0.3}
    broad = {**diag, (0, 2): 0.6, (0, -2): 0.6}
    bb = correlate(cache.beam, cache.beam)
    for basis, center, flux, clustered in (
        (diag, (0, 9), 0.41, True),
        (broad, (6, 0), -0.23, False),
        ({**diag, (0, 0): 0.8}, (3, 4), -0.37, True),
    ):
        cache.set_basis(basis)
        wb = smooth(cache.beam, basis)
        delta = flux * np.roll(wb if clustered else cache.beam, center, axis=(0, 1))
        dirty -= delta
        np.testing.assert_allclose(
            cache.subtract(center, flux, clustered), delta[cache.image], atol=1e-12
        )
        rb = correlate(dirty, cache.beam)
        rr = correlate(dirty, dirty)[np.ix_(np.arange(-1, 2), np.arange(-2, 3))]
        for actual, expected in (
            (cache.rr, rr),
            (cache.rb, rb),
            (cache.wrb, smooth(rb, basis)),
            (cache.wr, smooth(dirty, basis)),
            (cache.wb, wb),
            (cache.wwb, smooth(wb, basis)),
            (cache.wbb, smooth(bb, basis)),
            (cache.wwbb, smooth(smooth(bb, basis), basis)),
        ):
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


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

    def record(self, basis, *, refresh=False):
        events.append(refresh)
        original_basis(self, basis, refresh=refresh)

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
        fresh.set_basis(saved["basis"], refresh=True)
        assert products.bb is saved["bb"]
        for name in ("rb", "rr", "wr", "wrb", "wb", "wwb", "wbb", "wwbb"):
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
                if key in {"signature", "basis", "atoms"}:
                    assert serial[key] == parallel[key]
                else:
                    np.testing.assert_array_equal(serial[key], parallel[key])
        else:
            np.testing.assert_array_equal(serial, parallel)


def test_thread_budget_reaches_subminor_and_padded_maps(monkeypatch):
    from threading import get_ident

    from astroviper.processing_functions.imaging.model_update.deconvolvers import (
        autocorr,
    )

    # Record the maps that worker threads actually update on this single plane.
    observed = set()

    class RecordingPool(autocorr.ThreadPoolExecutor):
        def submit(self, update, dest, *args):
            def record():
                observed.add((get_ident(), dest.shape))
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
    worker_ids, shapes = zip(*observed, strict=True)
    assert len(set(worker_ids)) == 1
    assert get_ident() not in worker_ids
    assert (7, 11) in shapes  # Autocorrelation fit window, half-widths 3 and 5.
    assert any(y >= 2 * 19 - 1 and x >= 2 * 25 - 1 for y, x in shapes)
