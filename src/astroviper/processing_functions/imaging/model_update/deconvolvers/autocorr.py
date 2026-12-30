"""Autocorr-CLEAN (Müller & Bhatnagar 2025, A&A 698, A176).

As in LibRA's AutoCleaner, a subminor CLEAN of the residual autocorrelation
with the beam autocorrelation builds a centrosymmetric cluster of pixels.
This reference implementation updates the cluster from the current residual
and uses linear shifts with zero exterior support.
"""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np

from astroviper.processing_functions import fft
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_base import (
    DeconvolverPixels,
)

# Read the synthesis interface defaults (SynthesisUtilMethods::setDefaults).
# Hummbee's command-line and Python front ends explicitly override autotrigger to 0.
DEFAULTS = dict(
    autothreshold=0.0,
    automaxiter=0,
    autogain=0.0,
    hogbomgain=0.0,
    autohogbom=False,
    autotrigger=1.0,
    autopower=1.0,
    autoxmask=0,
    autoymask=0,
    autocorr_refresh_steps=10,  # LibRA uses a fixed crossover.
)
ALIASES = {
    "autocorr_fraction": "autothreshold",
    "autocorr_max_iter": "automaxiter",
    "autocorr_gain": "autogain",
    "autocorr_power": "autopower",
}


def _window(rr, shape, requested):
    """LibRA searches outwards along the two axes and the positive diagonal."""
    bounds = tuple((n - 1) // 2 for n in shape)
    if any(requested):
        if any(r > b for r, b in zip(requested, bounds, strict=True)):
            raise ValueError("autoxmask and autoymask must fit the image")
        return requested

    def crossing(line):
        positions = np.flatnonzero(line < 0)
        return int(positions[0]) if positions.size else 0

    y, x = bounds
    diag = crossing(rr.diagonal()[: min(y, x) + 1])
    return (
        min(y, 2 * max(diag, crossing(rr[: y + 1, 0]))),
        min(x, 2 * max(diag, crossing(rr[0, : x + 1]))),
    )


def _overlap(shape, shift):
    """Matching output and input slices for a translated plane."""
    dst = tuple(
        slice(max(d, 0), n + min(d, 0)) for n, d in zip(shape, shift, strict=True)
    )
    src = tuple(
        slice(max(-d, 0), n - max(d, 0)) for n, d in zip(shape, shift, strict=True)
    )
    return dst, src


def _update_together(pool, update, first, *others):
    """Run independent writes, joining the whole group before the next phase."""
    if pool is None:
        for args in (first, *others):
            update(*args)
    else:
        futures = [pool.submit(update, *args) for args in others]
        update(*first)
        for future in futures:
            future.result()


class _CorrelationProducts:
    """Image, beam and adaptive-basis products (Müller & Bhatnagar, Table 1).

    All products share a padded translation grid. It holds the complete
    response of a beam at any permitted component position, plus the lags
    measured by the basis fit. Thus subtraction cannot wrap into the image.
    The mask restricts model placement. Correlations include finite residuals
    throughout the plane and the wings of translated beams beyond its edges.
    """

    def __init__(
        self,
        residual,
        psf,
        origin,
        radius,
        threads,
        *,
        auto_window=False,
        saved=None,
        pool=None,
    ):
        self.pool = pool
        self.image = tuple(slice(n) for n in residual.shape)
        padding = (
            tuple((n - 1) // 2 for n in residual.shape)
            if auto_window and not any(radius)
            else radius
        )
        shape = tuple(
            fft.next_fast_len(2 * n - 1 + r)
            for n, r in zip(residual.shape, padding, strict=True)
        )
        self.beam = np.zeros(shape)
        self.beam[self.image] = psf
        self.beam = np.roll(self.beam, -np.asarray(origin), axis=(0, 1))
        self.dirty = np.zeros(shape)
        self.dirty[self.image] = np.where(np.isfinite(residual), residual, 0)
        kwargs = dict(s=shape, processing_function_threads=threads)
        self.fft_kwargs = kwargs
        beam_fft = (
            saved["beam_fft"]
            if saved is not None
            else fft.rfft2(self.beam, fft_backend="scipy", **kwargs)
        )
        self.beam_fft = beam_fft
        dirty_fft = fft.rfft2(self.dirty, fft_backend="scipy", **kwargs)
        self.bb = (
            saved["bb"]
            if saved is not None
            else fft.irfft2(beam_fft * beam_fft.conj(), fft_backend="scipy", **kwargs)
        )
        self.rb = fft.irfft2(dirty_fft * beam_fft.conj(), fft_backend="scipy", **kwargs)
        rr = fft.irfft2(dirty_fft * dirty_fft.conj(), fft_backend="scipy", **kwargs)
        if auto_window and not any(radius):
            # The reference finds its crossings on the native (periodic) ACF.
            # The model/residual updates below retain linear image boundaries.
            native = dict(
                processing_function_threads=threads,
                s=residual.shape,
            )
            native_fft = fft.rfft2(
                self.dirty[self.image], fft_backend="scipy", **native
            )
            window_rr = fft.irfft2(
                native_fft * native_fft.conj(), fft_backend="scipy", **native
            )
            self.radius = _window(window_rr, residual.shape, radius)
        else:
            self.radius = radius
        radius = self.radius
        self.lags = tuple(np.arange(-r, r + 1) for r in radius)
        self.rr = rr[np.ix_(*self.lags)]
        beam_lags = [np.arange(-2 * r, 2 * r + 1) for r in radius]
        self.fit_beam = self.bb[np.ix_(*beam_lags)] / self.bb[0, 0]

        self.basis = {} if saved is None else saved["basis"].copy()
        static = ("wb", "wbb", "wwb", "wwbb")
        for name in static:
            setattr(
                self, name, np.zeros(shape) if saved is None else saved[name].copy()
            )
        if saved is None:
            self.wr = np.zeros(shape)
            self.wrb = np.zeros(shape)
        else:
            wf = self._basis_fft(self.basis)
            self.wr = fft.irfft2(wf * dirty_fft, fft_backend="scipy", **kwargs)
            self.wrb = fft.irfft2(
                wf * dirty_fft * beam_fft.conj(), fft_backend="scipy", **kwargs
            )

    def checkpoint(self):
        """Keep PSF/basis products; residual-dependent products need the new dirty image."""
        return {
            name: getattr(self, name)
            for name in ("beam_fft", "bb", "basis", "wb", "wbb", "wwb", "wwbb")
        }

    def _basis_fft(self, basis):
        image = np.zeros_like(self.beam)
        for lag, weight in basis.items():
            image[lag] = weight
        return fft.rfft2(image, fft_backend="scipy", **self.fft_kwargs)

    def set_basis(self, basis, *, refresh=False):
        """Update the basis products incrementally or rebuild them by FFT."""
        if refresh:
            wf = self._basis_fft(basis)
            rf = fft.rfft2(self.dirty, fft_backend="scipy", **self.fft_kwargs)
            bf = self.beam_fft
            bb = bf * bf.conj()
            for name, spectrum in (
                ("wr", rf),
                ("wb", bf),
                ("wbb", bb),
                ("wrb", rf * bf.conj()),
                ("wwb", wf * bf),
                ("wwbb", wf * bb),
            ):
                setattr(
                    self,
                    name,
                    fft.irfft2(wf * spectrum, fft_backend="scipy", **self.fft_kwargs),
                )
            self.basis = basis
            return
        changes = {
            lag: weight
            for lag in self.basis.keys() | basis.keys()
            if (weight := basis.get(lag, 0.0) - self.basis.get(lag, 0.0))
        }
        if not changes:
            return
        old_wb = self.wb.copy()
        old_wbb = self.wbb.copy()

        def update_product(dest, source):
            for lag, weight in changes.items():
                shifted = np.roll(source, lag, axis=(0, 1))
                shifted *= weight
                dest += shifted

        _update_together(
            self.pool,
            update_product,
            (self.wr, self.dirty),
            (self.wb, self.beam),
            (self.wbb, self.bb),
            (self.wrb, self.rb),
        )
        # W_new^2 - W_old^2 = (W_new - W_old) * (W_new + W_old)
        old_wb += self.wb
        old_wbb += self.wbb
        _update_together(
            self.pool, update_product, (self.wwb, old_wb), (self.wwbb, old_wbb)
        )
        self.basis = basis

    def subtract(self, center, flux, clustered):
        """Advance all products using the pre-subtraction cross correlations."""
        response, cross, power = (
            (self.wb, self.wrb, self.wwbb)
            if clustered
            else (self.beam, self.rb, self.bb)
        )
        shifted_lags = [c + lag for c, lag in zip(center, self.lags, strict=True)]
        cross_patch = cross[np.ix_(*shifted_lags)]
        self.rr += flux**2 * power[np.ix_(*self.lags)] - flux * (
            cross_patch + cross_patch[::-1, ::-1]
        )
        # The cross patch above must be read before rb or wrb is advanced.
        # Keep only the image-sized dirty change after the padded update.
        subtraction = np.empty_like(self.dirty[self.image])

        def subtract_product(dest, source):
            shifted = np.roll(source, center, axis=(0, 1))
            shifted *= flux
            dest -= shifted
            if dest is self.dirty:
                subtraction[:] = shifted[self.image]

        _update_together(
            self.pool,
            subtract_product,
            (self.dirty, response),
            (self.rb, self.wbb if clustered else self.bb),
            (self.wrb, self.wwbb if clustered else self.wbb),
            (self.wr, self.wwb if clustered else self.wb),
        )
        return subtraction


def _fit_cluster(products, params, atoms, weights, fitted):
    """CLEAN the autocorrelation with symmetric pairs, applying power per increment."""
    radius = products.radius
    power = params["autopower"]
    target = products.rr.copy()
    # Fit in units of zero-lag power. Rescale the old model to the new peak.
    target /= target[radius]
    if atoms:
        peak = np.max(abs(fitted))
        if peak > 0:
            fitted /= peak
            for lag in atoms:
                atoms[lag] /= peak
                weights[lag] /= peak**power
    target -= fitted

    # A task owns a map so both offsets are applied in order, even at zero lag.
    def update_map(dest, operation, changes):
        for change in changes:
            operation(dest, change, out=dest)

    steps = 0
    for _ in range(params["automaxiter"]):
        if np.max(abs(target)) <= params["autothreshold"]:
            break
        high = np.unravel_index(target.argmax(), target.shape)
        low = np.unravel_index(target.argmin(), target.shape)
        low_lag = tuple(np.subtract(low, radius))
        index = low if -target[low] >= target[high] and low_lag in atoms else high
        lag = tuple(np.subtract(index, radius))
        delta = params["autogain"] * target[index]
        powered = np.sign(delta) * abs(delta) ** power
        # At zero lag the coincident pair contributes twice, as in AutoCleaner.
        changes = []
        for offset in (lag, tuple(-v for v in lag)):
            atoms[offset] = atoms.get(offset, 0.0) + delta
            weights[offset] = weights.get(offset, 0.0) + powered
            patch = tuple(
                slice(r - d, 3 * r - d + 1) for r, d in zip(radius, offset, strict=True)
            )
            changes.append(delta * products.fit_beam[patch])

        _update_together(
            products.pool,
            update_map,
            (target, np.subtract, changes),
            (fitted, np.add, changes),
        )
        steps += 1
    return steps


def _component(residual, psf_peak, mask, products):
    """Choose a point or the cached cluster by normalized correlation."""
    score = np.where(mask, abs(residual), 0)
    point = np.unravel_index(score.argmax(), score.shape)
    single = point, residual[point] / psf_peak, False
    if products is None or not products.basis:
        return single
    allowed = mask.copy()
    for lag in products.basis:
        dst, src = _overlap(mask.shape, lag)
        inside = np.zeros_like(mask)
        inside[src] = mask[dst]
        allowed &= inside
    filtered = products.wr[products.image]
    score_cluster = np.where(allowed, abs(filtered), 0)
    center = np.unravel_index(score_cluster.argmax(), mask.shape)
    norm = np.linalg.norm(list(products.basis.values()))
    curvature = products.wwb.max()
    beam_peak = products.wb.max()
    if score_cluster[center] < score[point] * norm or curvature <= 0 or beam_peak <= 0:
        return single
    strength = filtered[center] / curvature
    central = residual[center] / beam_peak
    return center, strength if abs(strength) > abs(central) else central, True


def _clean_plane(
    residual, psf, model, mask, limit, threshold, params, threads, cache, key, pool
):
    origin = np.unravel_index(psf.argmax(), psf.shape)
    requested = params["autoymask"], params["autoxmask"]
    products = None
    scales = points = above = 0
    minimum = np.inf
    cluster = {}
    weights = {}
    switched = params["autohogbom"]
    point_run = 0
    trigger = np.float32(0)
    previous = None
    fitted = None
    signature = None
    saved = cache.get(key) if cache is not None else None
    stop = 1 if limit else 0
    for _ in range(limit):
        active = np.where(mask, residual, 0)
        peak = np.max(np.abs(active))
        if not np.isfinite(peak):
            stop = 4
            break
        if peak <= threshold:
            stop = 2
            break
        energy = np.sum(np.square(active, dtype=np.float64))
        if energy > minimum * (1 + params["gain"]) ** 2:
            above += 1
            if 0 <= params["max_iter_divergence"] <= above:
                stop = 4
                break
        else:
            above = 0
        minimum = min(minimum, energy)
        adaptive = not switched and (
            saved is not None or (params["automaxiter"] > 0 and params["autogain"] > 0)
        )
        if adaptive and products is None:
            signature = (
                psf.shape,
                psf.dtype.str,
                hashlib.blake2b(psf.tobytes(), digest_size=16).hexdigest(),
                tuple(map(int, requested)),
                float(params["autopower"]),
            )
            if saved is not None and saved["signature"] != signature:
                saved = None
            products = _CorrelationProducts(
                residual,
                psf,
                origin,
                requested,
                threads,
                auto_window=True,
                saved=saved,
                pool=pool,
            )
            fitted = np.zeros(products.rr.shape)
            if saved is None:
                _fit_cluster(products, params, cluster, weights, fitted)
                products.set_basis(weights.copy())
            else:
                cluster = saved["atoms"].copy()
                weights = saved["basis"].copy()
                for lag, value in cluster.items():
                    indices = [
                        axis - d for axis, d in zip(products.lags, lag, strict=True)
                    ]
                    fitted += value * products.bb[np.ix_(*indices)] / products.bb[0, 0]
        center, strength, clustered = _component(
            residual, psf[origin], mask, products if adaptive else None
        )
        if clustered and previous is not None and center == previous[0]:
            last = previous[1]
            optimum = strength * products.wb.max()
            if abs(abs(optimum) - abs(last)) < 0.1 * abs(optimum) and abs(
                optimum + last
            ) < 0.1 * abs(optimum):
                center, strength, clustered = _component(
                    residual, psf[origin], mask, None
                )
        gain = params["gain"] if clustered else params["hogbomgain"]
        flux = gain * strength
        if flux == 0:
            stop = 5
            break
        if clustered:
            previous = center, strength * products.wb.max()
            for lag, weight in products.basis.items():
                model[tuple(np.add(center, lag))] += flux * weight
        else:
            model[center] += flux
        if adaptive:
            residual -= products.subtract(center, flux, clustered)
        else:
            dst, src = _overlap(psf.shape, np.subtract(center, origin))
            residual[dst] -= flux * psf[src]
        if adaptive and products.rr[products.radius] > 0:
            steps = _fit_cluster(products, params, cluster, weights, fitted)
            products.set_basis(
                weights.copy(), refresh=steps >= params["autocorr_refresh_steps"]
            )
        if not clustered:
            points += 1
            point_run += 1
            trigger += np.float32(params["hogbomgain"])
            if "autocorr_point_run" in params:
                switched |= point_run >= params["autocorr_point_run"]
            else:
                switched |= trigger > np.float32(params["autotrigger"])
        else:
            scales += 1
            point_run = 0
            trigger = np.float32(0)
    if cache is not None and products is not None:
        cache[key] = dict(products.checkpoint(), signature=signature, atoms=cluster)
    return points, scales, stop


class DeconvolverAutocorr(DeconvolverPixels):
    """Fit clusters to the residual autocorrelation independently for each plane."""

    name = "autocorr"
    label = "Autocorr-CLEAN"
    imaging_kinds = ("cube", "continuum")
    own_controls = (*DEFAULTS, *ALIASES, "autocorr_point_run")
    reuses_correlation_products = True
    peak_residual_can_rise = True

    @staticmethod
    def deconvolve(
        residual_cube,
        psf_cube,
        model_cube,
        deconvolve_params=None,
        processing_function_threads=1,
        mask_cube=None,
        *,
        kernels: str | dict | None = None,
        input_checked=False,
    ):
        """Run Autocorr-CLEAN with the inputs and outputs of DeconvolverPixels.

        Each plane uses up to `processing_function_threads` for its FFTs,
        independent correlation products, and subminor map updates. Each
        component is selected after the preceding updates have finished.
        """
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_model_update,
        )
        from astroviper.processing_functions.imaging.config_check.common import (
            check_kernels,
        )
        from astroviper.processing_functions.imaging.model_update.deconvolve import (
            _check_cubes,
            _per_plane_per_cycle_limits,
            validate_deconvolve_params,
        )

        if not input_checked:
            check_model_update(
                {
                    "deconvolver": "autocorr",
                    "deconvolve_params": deconvolve_params or {},
                },
                mode=CUBE_SINGLE_FIELD,
            )
            check_kernels(kernels)
        params = validate_deconvolve_params(deconvolve_params, input_checked=True)
        for alias, name in ALIASES.items():
            if alias in params:
                params[name] = params[alias]
        params = {**DEFAULTS, **params}
        for name, fallback in (
            ("autothreshold", 0),
            ("autogain", 0),
            ("automaxiter", 0),
            ("hogbomgain", 0),
            ("autopower", 1),
        ):
            if params[name] < 0:
                params[name] = fallback
        _check_cubes(residual_cube, psf_cube, model_cube, mask_cube, False)
        if residual_cube.dtype not in (np.float32, np.float64) or not (
            model_cube.dtype == residual_cube.dtype == psf_cube.dtype
        ):
            raise ValueError(
                "Autocorr-CLEAN requires matching float32 or float64 cubes."
            )
        if not (residual_cube.flags.writeable and model_cube.flags.writeable):
            raise ValueError("Residual and model must be writable.")
        if not np.isfinite(psf_cube).all() or np.any(psf_cube.max(axis=(-2, -1)) <= 0):
            raise ValueError("Each PSF must be finite with a positive peak.")
        shape = residual_cube.shape[:3]
        limits, thresholds = _per_plane_per_cycle_limits(
            params, *shape, residual_cube.dtype
        )
        for name, n in zip(
            ("autoymask", "autoxmask"), residual_cube.shape[-2:], strict=True
        ):
            if params[name] > (n - 1) // 2:
                raise ValueError(f"{name} must fit the image")
        region = np.ones(residual_cube.shape[-2:], dtype=bool)
        box = params["clean_box"]
        if box is not None and tuple(box) != (-1,) * 4:
            x0, x1, y0, y1 = box
            if x1 > region.shape[1] or y1 > region.shape[0]:
                raise ValueError("clean_box exceeds the image")
            region[:] = False
            region[y0:y1, x0:x1] = True
        points, scales, stop = (np.zeros(shape, dtype=np.int32) for _ in range(3))
        threads = max(1, processing_function_threads)
        # The caller runs one update. FFTs use the same budget between groups.
        with ThreadPoolExecutor(threads - 1) if threads > 1 else nullcontext() as pool:
            for idx in np.ndindex(shape):
                t, f, p = idx
                psf = psf_cube[t, f, p % psf_cube.shape[2]]
                mask = region if mask_cube is None else region & (mask_cube[idx] > 0.99)
                points[idx], scales[idx], stop[idx] = _clean_plane(
                    residual_cube[idx],
                    psf,
                    model_cube[idx],
                    mask,
                    limits[idx],
                    thresholds[idx],
                    params,
                    threads,
                    params.get("_correlation_state"),
                    idx,
                    pool,
                )
        return dict(
            iterations_performed=points + scales,
            n_point_components=points,
            n_scale_components=scales,
            stop_code=stop,
            diverged=stop == 4,
        )
