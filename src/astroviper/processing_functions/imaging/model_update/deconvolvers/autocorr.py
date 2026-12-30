"""Autocorr-CLEAN (Müller & Bhatnagar 2025, A&A 698, A176).

As in LibRA's AutoCleaner, a subminor CLEAN of the residual autocorrelation
with the beam autocorrelation builds a centrosymmetric cluster of pixels.
Correlation lags are periodic on the native odd grid. Image-domain model
components and their translated PSFs are clipped at the image boundary.
"""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np

from astroviper.processing_functions import fft
from astroviper.processing_functions.imaging.config_check.predicates import (
    check_odd_image_size,
)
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
    autocorr_window_mode="libra",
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


def _central_peak_basin(acf, background):
    """Identify lags whose steepest uphill path ends at the zero-lag pixel."""
    height, width = acf.shape
    center = (height // 2, width // 2)
    offsets = np.zeros(acf.shape, dtype=np.intp)
    best_slope = np.zeros_like(acf)
    # Strict ascent excludes secondary maxima. Axial directions precede diagonals
    # for exact ties. Lags at opposite image boundaries are not neighbors here.
    for dy, dx in (
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    ):
        here, neighbor = _overlap(acf.shape, (-dy, -dx))
        slope = (acf[neighbor] - acf[here]) / np.hypot(dy, dx)
        higher = slope > best_slope[here]
        np.copyto(best_slope[here], slope, where=higher)
        np.copyto(offsets[here], dy * width + dx, where=higher)

    # Jump two links at a time until each pixel points at its local maximum.
    links = offsets.ravel()
    links += np.arange(acf.size, dtype=np.intp)
    while True:
        following = links[links]
        if np.array_equal(links, following):
            break
        links = following
    return (links.reshape(acf.shape) == np.ravel_multi_index(center, acf.shape)) & (
        acf > background
    )


def _initial_half_height_radius(acf):
    """Enclose the connected half-height core, trimming corners to the central lobe."""
    cy, cx = np.array(acf.shape) // 2
    background = np.median(acf)
    peak = acf[cy, cx]
    if not np.isfinite(peak) or peak <= background:
        return (0, 0)
    basin = _central_peak_basin(acf, background)
    # Every uphill path from a half-height pixel in this basin stays above
    # half height all the way to zero lag, so these pixels form one component.
    rows, cols = np.nonzero(basin & (acf >= background + (peak - background) * 0.5))
    if not rows.size:
        return (0, 0)
    ry = min(max(cy - rows.min(), rows.max() - cy), (acf.shape[0] - 1) // 2)
    rx = min(max(cx - cols.min(), cols.max() - cx), (acf.shape[1] - 1) // 2)
    box = basin[cy - ry : cy + ry + 1, cx - rx : cx + rx + 1]
    both = box[:, rx:] & box[:, rx::-1]
    quadrants = both[ry:] & both[ry::-1]
    # For each symmetric height, count the contiguous columns shared by all rows.
    widths = np.minimum.accumulate(
        np.logical_and.accumulate(quadrants, axis=1).sum(axis=1) - 1
    )
    areas = (2 * np.arange(ry + 1) + 1) * (2 * widths + 1)
    y = int(areas.argmax())
    return y, int(widths[y])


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


def _add_shift(dest, source, shift, weight):
    """Accumulate a translated native plane, clipping at the image boundary."""
    dst, src = _overlap(source.shape, shift)
    dest[dst] += weight * source[src]


class _CorrelationProducts:
    """AutoCleaner products on the image grid, with zero lag at its center."""

    def __init__(
        self,
        residual,
        psf,
        origin,
        radius,
        threads,
        *,
        auto_window=False,
        initial_half_height=False,
        saved=None,
        pool=None,
    ):
        check_odd_image_size(residual.shape)
        self.dtype = residual.dtype
        self.pool = pool
        self.origin = np.asarray(origin)
        self.center = np.asarray(residual.shape) // 2
        self.beam = np.asarray(psf, dtype=np.float64)
        self.dirty = np.array(residual, dtype=np.float64, copy=True)
        finite = np.isfinite(residual)
        self.valid = True if finite.all() else finite
        self.dirty[~finite] = 0
        self.threads = threads

        self.beam_fft = self._fft(self.beam) if saved is None else saved["beam_fft"]
        self.residual_fft = rf = self._fft(self.dirty)
        self.bb = (
            self._inverse(self.beam_fft * self.beam_fft.conj())
            if saved is None
            else saved["bb"]
        )
        self.rr = self._inverse(rf * rf.conj())
        # AutoCleaner forms BI by convolution, including the final FFT shift.
        self.rb = self._inverse(rf * self.beam_fft)
        self.radius = radius
        if initial_half_height:
            self.radius = (
                _initial_half_height_radius(self.rr)
                if saved is None
                else saved["initial_radius"]
            )
        elif auto_window and not any(radius):
            self.radius = _window(fft.ifftshift(self.rr), residual.shape, radius)
        self.window = tuple(
            slice(c - r, c + r + 1)
            for c, r in zip(self.center, self.radius, strict=True)
        )
        self.fit_beam = self.bb / self.bb[tuple(self.center)]
        self.basis = {} if saved is None else saved["basis"].copy()
        for name in ("wb", "wbb", "wwb", "wwbb", "fitted"):
            setattr(
                self,
                name,
                np.zeros_like(self.beam) if saved is None else saved[name].copy(),
            )
        self.support = (
            np.zeros(psf.shape, dtype=bool)
            if saved is None
            else saved["support"].copy()
        )
        self.increments = []
        if saved is None:
            self.basis_fft = np.zeros_like(rf)
            self.wr = np.zeros_like(self.beam)
            self.wrb = np.zeros_like(self.beam)
        else:
            self.basis_fft = wf = self._basis_fft()
            self.wr = self._inverse(rf * wf.conj())
            self.wrb = self._inverse(rf * self.beam_fft * wf.conj())

    def _fft(self, image):
        return fft.rfft2(
            fft.ifftshift(image),
            s=self.beam.shape,
            fft_backend="scipy",
            processing_function_threads=self.threads,
        )

    def _inverse(self, spectrum):
        return fft.fftshift(
            fft.irfft2(
                spectrum,
                s=self.beam.shape,
                fft_backend="scipy",
                processing_function_threads=self.threads,
            )
        )

    def checkpoint(self):
        return {
            name: getattr(self, name)
            for name in (
                "beam_fft",
                "bb",
                "basis",
                "wb",
                "wbb",
                "wwb",
                "wwbb",
                "fitted",
                "support",
            )
        }

    def _basis_fft(self):
        image = np.zeros_like(self.beam)
        for lag, weight in self.basis.items():
            image[tuple(self.center + lag)] = weight
        return self._fft(image)

    def set_basis(self, *, initial=False, refresh=False):
        """Advance the six products from signed increments or rebuild them by FFT."""
        if refresh:
            self.basis_fft = wf = self._basis_fft()
            self.wb = self._inverse(self.beam_fft * wf.conj())
            self.wbb = self._inverse(abs(self.beam_fft) ** 2 * wf.conj())
            self.wwb = self._inverse(self.beam_fft * abs(wf) ** 2)
            self.wwbb = self._inverse(abs(self.beam_fft * wf) ** 2)
            self.wr = self._inverse(self.residual_fft * wf.conj())
            self.wrb = self._inverse(self.residual_fft * self.beam_fft * wf.conj())
        elif self.increments:
            # Each subminor step contributes a matched pair, so the old and
            # new kernels are symmetric. Both cross terms use the same shift.
            weights = {}
            for lag, weight in self.increments:
                key = tuple(lag)
                weights[key] = weights.get(key, 0.0) + weight

            def add_kernel(dest, source):
                for lag, weight in weights.items():
                    shifted = np.roll(source, lag, axis=(0, 1)) if any(lag) else source
                    dest += weight * shifted

            def update(linear, source, quadratic=None):
                if quadratic is not None and not initial:
                    add_kernel(quadratic, linear)
                add_kernel(linear, source)
                if quadratic is not None:
                    add_kernel(quadratic, linear)

            _update_together(
                self.pool,
                update,
                (self.wb, self.beam, self.wwb),
                (self.wbb, self.bb, self.wwbb),
                (self.wr, self.dirty),
                (self.wrb, self.rb),
            )
            # The DFT of a lag impulse is a phase ramp. Combine paired lags
            # as a real cosine, including the zero-lag coefficient just once.
            for (y, x), weight in weights.items():
                if (y, x) == (0, 0):
                    self.basis_fft += weight
                elif (y, x) > (0, 0):
                    ky = fft.fftfreq(self.beam.shape[0])[:, None]
                    kx = fft.rfftfreq(self.beam.shape[1])
                    self.basis_fft += 2 * weight * np.cos(2 * np.pi * (ky * y + kx * x))
        self.increments.clear()

    def subtract(self, center, flux, clustered):
        """Advance the residual spectrum by the actual finite-image subtraction."""
        delta = np.zeros_like(self.dirty)
        components = self.basis.items() if clustered else [((0, 0), 1.0)]
        for lag, weight in components:
            pixel = np.add(center, lag)
            if np.all((0 <= pixel) & (pixel < self.dirty.shape)):
                _add_shift(delta, self.beam, pixel - self.origin, flux * weight)

        # Use the change representable in the caller's residual dtype. A PSF
        # clipped at the edge has a different spectrum from a periodic shift.
        updated = (self.dirty - delta).astype(self.dtype)
        if self.valid is not True:
            updated[~self.valid] = 0
        np.subtract(self.dirty, updated, out=delta)
        self.dirty[:] = updated
        self.residual_fft -= self._fft(delta)
        rf = self.residual_fft
        self.rr = self._inverse(rf * rf.conj())
        self.rb = self._inverse(rf * self.beam_fft)
        if len(self.basis) == 1 and (0, 0) in self.basis:
            weight = self.basis[(0, 0)]
            self.wr = self.dirty * weight
            self.wrb = self.rb * weight
        else:
            filtered = rf * self.basis_fft.conj()
            self.wr = self._inverse(filtered)
            self.wrb = self._inverse(filtered * self.beam_fft)


def _fit_cluster(products, params):
    """Fit the windowed residual ACF while maintaining the full fitted map."""
    fitted = products.fitted
    power = params["autopower"]
    if products.basis:
        peak = np.max(abs(fitted))
        if peak > 0:
            factor = np.max(abs(products.rr)) / peak
            fitted *= factor
            powered = factor**power
            for lag in products.basis:
                products.basis[lag] *= powered
            products.basis_fft *= powered
            for array in (products.wb, products.wbb, products.wr, products.wrb):
                array *= powered
            for array in (products.wwb, products.wwbb):
                array *= powered**2
    target = products.rr - fitted
    window = target[products.window]
    threshold = params["autothreshold"] * np.max(abs(products.rr[products.window]))
    steps = 0

    def update_map(dest, sign, lag, delta):
        for shift in (lag, -lag):
            shifted = (
                np.roll(products.fit_beam, shift, axis=(0, 1))
                if np.any(shift)
                else products.fit_beam
            )
            dest += sign * delta * shifted

    for _ in range(params["automaxiter"]):
        high = np.unravel_index(window.argmax(), window.shape)
        low = np.unravel_index(window.argmin(), window.shape)
        if max(abs(window[low]), abs(window[high])) <= threshold:
            break
        index = (
            low
            if -window[low] >= window[high] and products.support[products.window][low]
            else high
        )
        lag = np.subtract(index, products.radius)
        delta = params["autogain"] * window[index]
        powered = np.sign(delta) * abs(delta) ** power
        for offset in (lag, -lag):
            key = tuple(offset)
            products.basis[key] = products.basis.get(key, 0.0) + powered
            products.increments.append((offset, powered))
        position = products.center + lag
        products.support[tuple(position)] = True
        products.support[tuple(products.center - lag)] = True
        _update_together(
            products.pool, update_map, (target, -1, lag, delta), (fitted, 1, lag, delta)
        )
        steps += 1
    return steps


def _peak(work, values, mask, box):
    """Refresh the current work box and return the signed, mask-weighted peak."""
    weights = mask[box]
    dest = work[box]
    dest.fill(0)
    np.multiply(values[box], weights, out=dest, where=weights != 0)
    high = np.unravel_index(work.argmax(), work.shape)
    low = np.unravel_index(work.argmin(), work.shape)
    pos = low if -work[low] > work[high] else high
    return pos, work[pos]


def _component(residual, single, point_peak, center, filtered_peak, products):
    """Compare weighted center peaks in AutoCleaner's point and cluster units."""
    if not products.basis:
        return single
    norm = np.linalg.norm(list(products.basis.values()))
    curvature = products.wwb.max()
    beam_peak = products.wb.max()
    one_tap = len(products.basis) == 1 and products.basis.get((0, 0), 0) > 0
    if one_tap:
        center = single[0]
        filtered_peak = point_peak * norm
    if abs(filtered_peak) < abs(point_peak) * norm or curvature <= 0 or beam_peak <= 0:
        return single
    strength = filtered_peak / curvature
    central = residual[center] / beam_peak
    return center, strength if abs(strength) > abs(central) else central, True


def _clean_plane(
    residual, psf, model, mask, limit, threshold, params, threads, cache, key, pool
):
    origin = np.unravel_index(psf.argmax(), psf.shape)
    requested = params["autoymask"], params["autoxmask"]
    initial_half_height = params["autocorr_window_mode"] == "initial_half_height"
    products = None
    scales = points = 0
    if not limit:
        return 0, 0, 0
    if np.max(mask) < np.float32(0.9):
        return 0, 0, 3
    # SDAlgorithmBase enters a block using the peak on positive mask pixels.
    minimum = np.max(np.where(mask > 0, np.abs(residual), 0))
    if not np.isfinite(minimum):
        return 0, 0, 4
    if minimum <= threshold:
        return 0, 0, 2
    block = limit if limit < 5000 else 2000
    support = mask > 1e-6
    rows = np.flatnonzero(support.any(axis=1))
    cols = np.flatnonzero(support.any(axis=0))
    mask_box = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    point_work = np.zeros_like(residual)
    cluster_work = np.zeros(residual.shape, dtype=np.float64)
    psf_peak = float(psf[origin])
    model_scale = 1.0
    switched = params["autohogbom"]
    point_run = 0
    trigger = np.float32(0)
    previous = None
    signature = None
    saved = cache.get(key) if cache is not None else None
    stop = 1
    for iteration in range(limit):
        if iteration % block == 0:
            point_work.fill(0)
            cluster_work.fill(0)
            previous = None
        adaptive = not switched and (
            saved is not None or (params["automaxiter"] > 0 and params["autogain"] > 0)
        )
        if adaptive and products is None:
            signature = (
                psf.shape,
                psf.dtype.str,
                hashlib.blake2b(
                    psf.tobytes(), digest_size=16, person=b"autocorr-v3"
                ).hexdigest(),
                "initial_half_height"
                if initial_half_height
                else tuple(map(int, requested)),
                float(params["autopower"]),
            )
            if saved is not None and (
                saved["signature"] != signature or "support" not in saved
            ):
                saved = None
            products = _CorrelationProducts(
                residual,
                psf,
                origin,
                requested,
                threads,
                auto_window=True,
                initial_half_height=initial_half_height,
                saved=saved,
                pool=pool,
            )
            # Products use the input beam units. AutoCleaner divides its beam
            # by its peak and then by the L2 norm of that unit-peak beam.
            # Its adaptive model divides out the latter factor again.
            model_scale = psf_peak
            if saved is None:
                _fit_cluster(products, params)
                products.set_basis(initial=True)
        point, point_peak = _peak(point_work, residual, mask, mask_box)
        single = point, point_peak / psf_peak, False
        center, strength, clustered = single
        if adaptive:
            center, filtered_peak = _peak(cluster_work, products.wr, mask, mask_box)
            center, strength, clustered = _component(
                residual, single, point_peak, center, filtered_peak, products
            )
        if clustered and previous is not None and center == previous[0]:
            last = previous[1]
            optimum = strength * products.wb.max()
            if abs(abs(optimum) - abs(last)) < 0.1 * abs(optimum) and abs(
                optimum + last
            ) < 0.1 * abs(optimum):
                center, strength, clustered = single
        gain = params["gain"] if clustered else params["hogbomgain"]
        flux = gain * strength
        if not np.isfinite(flux):
            stop = 4
            break
        if flux == 0 and gain == 0 and not adaptive and not switched:
            stop = 5
            break
        if clustered:
            previous = center, strength * products.wb.max()
            for lag, weight in products.basis.items():
                y, x = center[0] + lag[0], center[1] + lag[1]
                if 0 <= y < model.shape[0] and 0 <= x < model.shape[1]:
                    model[y, x] += flux * model_scale * weight
        else:
            model[center] += flux * model_scale
        if adaptive:
            products.subtract(center, flux, clustered)
            np.copyto(residual, products.dirty, where=products.valid)
        else:
            dst, src = _overlap(psf.shape, np.subtract(center, origin))
            residual[dst] -= flux * psf[src]
        if adaptive and products.rr[tuple(products.center)] > 0:
            steps = _fit_cluster(products, params)
            products.set_basis(refresh=steps >= params["autocorr_refresh_steps"])
        if not clustered:
            points += 1
            point_run += 1
            trigger += np.float32(params["hogbomgain"])
        else:
            scales += 1
            point_run = 0
            trigger = np.float32(0)
        switch_now = (
            point_run >= params["autocorr_point_run"]
            if "autocorr_point_run" in params
            else trigger > np.float32(params["autotrigger"])
        )
        if adaptive and switch_now:
            switched = True
            # Permanent Högbom retains the normalized beam, and writes its
            # entire scale factor to the model (no adaptive flux correction).
            model_scale = np.sqrt(np.sum(np.square(psf, dtype=np.float64)))
        if (iteration + 1) % block == 0 or iteration + 1 == limit:
            peak = np.max(np.abs(np.where(mask != 0, residual, 0) * mask))
            if not np.isfinite(peak) or peak > 1.1 * minimum:
                stop = 4
                break
            if peak <= threshold:
                stop = 2
                break
            minimum = min(minimum, peak)
    if cache is not None and products is not None:
        entry = dict(products.checkpoint(), signature=signature)
        if initial_half_height:
            entry["initial_radius"] = products.radius
        cache[key] = entry
    return points, scales, stop


class DeconvolverAutocorr(DeconvolverPixels):
    """Fit clusters to the residual autocorrelation independently for each plane."""

    name = "autocorr"
    label = "Autocorr-CLEAN"
    imaging_kinds = ("cube", "continuum")
    own_controls = (*DEFAULTS, *ALIASES, "autocorr_point_run")
    requires_odd_image_size = True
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
        check_odd_image_size(residual_cube.shape[-2:])
        if mask_cube is not None and not np.isfinite(mask_cube).all():
            raise ValueError("mask_cube must contain finite weights.")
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
                mask = (
                    region if mask_cube is None else np.where(region, mask_cube[idx], 0)
                )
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
