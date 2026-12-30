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
    residual = np.zeros((2, 2, 2, 13, 15))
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


@pytest.mark.parametrize("shape", [(10, 10), (9, 10), (10, 9)])
def test_even_spatial_axes_rejected_before_clean(shape):
    from astroviper.processing_functions.imaging.config_check import (
        CUBE_SINGLE_FIELD,
        check_model_update,
    )

    dirty = np.ones((1, 1, 1, *shape))
    model = np.zeros_like(dirty)
    with pytest.raises(ValueError, match="odd lengths on both spatial axes"):
        check_model_update(
            {"deconvolver": "autocorr", "image_params": {"image_size": shape}},
            mode=CUBE_SINGLE_FIELD,
        )
    with pytest.raises(ValueError, match="odd lengths on both spatial axes"):
        clean(dirty, dirty.copy(), model, input_checked=True)
    assert np.all(dirty == 1)
    assert not model.any()


def assert_fft_products(products, residual, beam):
    """Fresh complex FFT oracle, independent of the cleaner's real transforms."""
    kernel = np.zeros(beam.shape)
    for lag, weight in products.basis.items():
        kernel[tuple(np.array(beam.shape) // 2 + lag)] = weight
    r, b, w = (
        np.fft.fft2(np.fft.ifftshift(image.astype(np.float64)))
        for image in (residual, beam, kernel)
    )
    spectra = dict(
        bb=b * b.conj(),
        rr=r * r.conj(),
        rb=r * b,
        wb=b * w.conj(),
        wr=r * w.conj(),
        wrb=r * b * w.conj(),
        wbb=b * b.conj() * w.conj(),
        wwb=b * abs(w) ** 2,
        wwbb=abs(b * w) ** 2,
    )
    for name, spectrum in spectra.items():
        expected = np.fft.fftshift(np.fft.ifft2(spectrum)).real
        np.testing.assert_allclose(
            getattr(products, name),
            expected,
            rtol=3e-12,
            atol=3e-12 * max(1, abs(expected).max()),
            err_msg=name,
        )


@pytest.mark.parametrize("shape", [(11, 11), (7, 13)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_incremental_products_match_fresh_ffts(shape, dtype):
    from astroviper.processing_functions.imaging.model_update.deconvolvers.autocorr import (
        _CorrelationProducts,
    )

    rng = np.random.default_rng(515)
    dirty, beam = rng.normal(size=(2, *shape)).astype(dtype)
    origin = (2, 4)
    beam[origin] = 4
    p = _CorrelationProducts(dirty, beam, origin, (2, 2), 1)
    assert_fft_products(p, dirty, beam)
    for step, (lag, weight, pixel, flux, clustered) in enumerate(
        [
            ((0, 0), 0.5, (3, 2), 0.3, True),
            ((1, -1), 0.2, (0, shape[1] - 1), -0.4, True),
            ((1, -1), -0.3, (shape[0] - 1, 0), 0.2, False),
            ((-1, -2), 0.12, (0, 0), 0.15, True),
        ]
    ):
        for offset in (np.array(lag), -np.array(lag)):
            key = tuple(offset)
            p.basis[key] = p.basis.get(key, 0) + weight
            p.increments.append((offset, weight))
        p.set_basis(initial=step == 0, refresh=step == 2)
        assert_fft_products(p, dirty, beam)
        model = np.zeros(shape)
        for offset, amplitude in p.basis.items() if clustered else [((0, 0), 1)]:
            loc = np.add(pixel, offset)
            if np.all((loc >= 0) & (loc < shape)):
                model[tuple(loc)] += flux * amplitude
        predicted = convolve2d(model, beam, mode="full")
        y, x = origin
        dirty -= predicted[y : y + shape[0], x : x + shape[1]]
        p.subtract(pixel, flux, clustered)
        np.testing.assert_allclose(p.dirty, dirty, rtol=0, atol=2e-15)
        assert_fft_products(p, dirty, beam)


def test_masked_nonfinite_pixel_is_excluded_from_product_updates():
    from astroviper.processing_functions.imaging.model_update.deconvolvers.autocorr import (
        _CorrelationProducts,
    )

    dirty = np.ones((7, 9))
    dirty[0, 0] = np.nan
    beam = np.ones_like(dirty)
    p = _CorrelationProducts(dirty, beam, (3, 4), (1, 1), 1)
    p.subtract((3, 4), 0.3, False)
    expected = np.full_like(dirty, 0.7)
    expected[0, 0] = 0
    assert_fft_products(p, expected, beam)
    np.testing.assert_allclose(p.dirty, expected)


def test_residual_energy_of_centered_impulse():
    from astroviper.processing_functions.imaging.model_update.deconvolvers.autocorr import (
        _CorrelationProducts,
    )

    image = np.zeros((31, 31))
    image[15, 15] = 1
    p = _CorrelationProducts(image, image, (15, 15), (0, 0), 1)
    p.subtract((15, 15), 0.3, False)
    assert p.rr[15, 15] == pytest.approx(0.49)
    assert np.unravel_index(p.rb.argmax(), image.shape) == (15, 15)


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


@pytest.mark.parametrize("shape", [(81, 91), (1, 91)])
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
    assert {"update_map", "update"} <= set(operations)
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
def test_fitted_products_track_actual_residual(threads, monkeypatch, libra_planes):
    from astroviper.processing_functions.imaging.model_update.deconvolvers import (
        autocorr,
    )

    residual, beam = libra_planes
    model = np.zeros_like(residual)
    dirty = residual.copy()
    fit = autocorr._fit_cluster
    energies = []

    def verify(products, params):
        assert_fft_products(products, residual.squeeze(), beam.squeeze())
        energies.append(products.rr[tuple(products.center)])
        return fit(products, params)

    monkeypatch.setattr(autocorr, "_fit_cluster", verify)
    clean(
        residual,
        beam,
        model,
        {**ACTIVE, "max_iter": 10, "gain": 0.1},
        processing_function_threads=threads,
    )
    assert len(energies) == 11
    assert energies[-1] < energies[0]
    np.testing.assert_allclose(
        residual.squeeze() + convolve2d(model.squeeze(), beam.squeeze(), mode="same"),
        dirty.squeeze(),
        atol=6e-7,
    )


@pytest.mark.parametrize("threads", [1, 4])
def test_mask_weights_psf_normalization_and_stopping(libra_planes, threads):
    dirty, beam = libra_planes

    def run(weight, beam_scale, **controls):
        residual = dirty.copy()
        model = np.zeros_like(dirty)
        stats = clean(
            residual,
            beam_scale * beam,
            model,
            {**ACTIVE, "gain": 0.1, "max_iter": 1, **controls},
            mask_cube=np.full_like(dirty, weight),
            processing_function_threads=threads,
        )
        return residual, model, stats

    residual, model, _ = run(1, 1)
    scaled, scaled_model, _ = run(1, 2)
    np.testing.assert_allclose(scaled, residual, atol=1e-7)
    np.testing.assert_allclose(scaled_model, model, atol=1e-7)
    weighted, weighted_model, _ = run(0.95, 1)
    assert abs(weighted).max() >= abs(residual).max()
    assert 0 < weighted_model.sum() <= model.sum()
    _, _, stats = run(1, 1, threshold=0.75, max_iter=10)
    assert stats["iterations_performed"].item() == 10
    assert stats["stop_code"].item() == 2
    _, _, stats = run(1, 1, autotrigger=-1, max_iter=2)
    assert stats["n_point_components"].item() == 1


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
