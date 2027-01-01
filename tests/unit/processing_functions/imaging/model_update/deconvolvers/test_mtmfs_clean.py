"""
Unit tests for the stateless MTMFS CLEAN functions
(``astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs``).

Casacore-free port of the model update behind CASA tclean's
``deconvolver='mtmfs'`` (``SDAlgorithmMSMFS`` / ``MultiTermMatrixCleaner``),
exposed as free functions (``clean``, ``hessian``, ``principal_solution``)
in the style of the hogbom module. Residual and model stacks are written
in place; nothing is retained between calls.

Organised as:
  * ports of ``tStdMTHessian.cc`` and ``tStdMTClean.cc`` on the same
    synthetic inputs, checked against NumPy references and the invariant
    ``residual_out = residual_in - sum_t2 psf[t1+t2] (*) delta_model[t2]``;
  * synthetic analogues of ``test_task_tclean.py`` mtmfs cases
    ``test_onefield_mtmfs``, ``test_onefield_mtmfs_nterms1`` and
    ``test_onefield_mtmfs_smallscalebias``;
  * statelessness, the zero-copy contract and input validation.
"""

import pickle
import runpy
import subprocess
import sys

import numpy as np
import pytest
from scipy.signal import fftconvolve

try:
    from astroviper.processing_functions.imaging.model_update.deconvolvers import mtmfs
    from astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs.deconvolver_mtmfs import (
        DeconvolverMtmfs,
    )

    MTMFS_AVAILABLE = True
except ImportError as e:  # pragma: no cover
    MTMFS_AVAILABLE = False
    IMPORT_ERROR = e


pytestmark = pytest.mark.skipif(
    not MTMFS_AVAILABLE, reason="MTMFS extension not compiled/available"
)


def test_missing_extension(monkeypatch):
    monkeypatch.setitem(sys.modules, f"{mtmfs.__name__}._mtmfs_ext", None)
    with pytest.raises(
        ImportError, match="Failed to import MTMFS CLEAN extension module"
    ):
        runpy.run_path(mtmfs.__file__)


_PSF_AMP = np.array([1.0, 0.4, 0.5, 0.3, 0.45], dtype=np.float32)
_DIRTY_AMP = np.array([1.0, 0.3, 0.15], dtype=np.float32)


def make_psf(order, nx, ny, dtype=np.float32):
    cx, cy = nx // 2, ny // 2
    sig = nx / 12.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    a = _PSF_AMP[order % 5]
    p = a * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sig * sig))
    return np.ascontiguousarray(p, dtype=dtype)


def make_psf_stack(nterms, nx, ny, dtype=np.float32):
    return np.ascontiguousarray(
        np.stack([make_psf(o, nx, ny, dtype) for o in range(2 * nterms - 1)])
    )


def _lcg_noise(n, seed):
    mask = (1 << 64) - 1
    s = seed
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        s = (s * 6364136223846793005 + 1442695040888963407) & mask
        out[i] = ((s >> 33) & 0x7FFFFF) / 4194304.0 - 1.0
    return out


def make_dirty(taylor, nx, ny, seed=5, dtype=np.float32):
    cx, cy = nx // 2, ny // 2
    blob_sig = nx / 6.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    a = _DIRTY_AMP[taylor % 3]
    noise = _lcg_noise(nx * ny, seed + taylor * 101).reshape(ny, nx)
    d = a * (0.5 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * blob_sig**2)))
    d = d + 0.01 * noise
    d[cy, cx] += a * 1.0
    return np.ascontiguousarray(d, dtype=dtype)


def make_dirty_stack(nterms, nx, ny, seed=5, dtype=np.float32):
    return np.ascontiguousarray(
        np.stack([make_dirty(t, nx, ny, seed, dtype) for t in range(nterms)])
    )


def np_spheroidal(nu):
    nu = np.asarray(nu, dtype=np.float64)
    p = np.array(
        [
            [8.203343e-2, 4.028559e-3],
            [-3.644705e-1, -3.697768e-2],
            [6.278660e-1, 1.021332e-1],
            [-5.335581e-1, -1.201436e-1],
            [2.312756e-1, 6.412774e-2],
        ]
    )
    q = np.array([[1.0, 1.0], [8.212018e-1, 9.599102e-1], [2.078043e-1, 2.918724e-1]])
    part = (nu >= 0.75).astype(int)
    nuend = np.where(part == 0, 0.75, 1.0)
    delnusq = nu**2 - nuend**2
    top = p[0][part]
    for k in range(1, 5):
        top = top + p[k][part] * delnusq**k
    bot = q[0][part]
    for k in range(1, 3):
        bot = bot + q[k][part] * delnusq**k
    out = np.where(bot != 0, top / bot, 0.0)
    out = np.where(nu <= 0, 1.0, out)
    out = np.where(nu >= 1, 0.0, out)
    return out


def np_make_scale(nx, ny, scale_size):
    img = np.zeros((ny, nx), dtype=np.float64)
    refi, refj = nx // 2, ny // 2
    if scale_size == 0:
        img[refj, refi] = 1.0
        return img
    yy, xx = np.mgrid[0:ny, 0:nx]
    rad2 = ((refj - yy) / scale_size) ** 2 + ((refi - xx) / scale_size) ** 2
    inside = rad2 < 1.0
    rad = np.sqrt(np.where(inside, rad2, 0.0))
    vals = (1.0 - rad2) * np_spheroidal(rad)
    img[inside] = vals[inside]
    return img / img.sum()


def np_convolve_origin(a, b):
    return np.real(np.fft.ifft2(np.fft.fft2(a) * np.fft.fft2(b)))


def np_convolve_centered(a, b):
    """Convolve an image with a kernel whose origin is at its central pixel."""
    return np_convolve_origin(a, np.fft.ifftshift(b))


def np_convolve_linear(a, b):
    """The convolution of ``a`` with ``b``, which is centred on the image and 0 beyond it."""
    (ny, nx), (y, x) = a.shape, (b.shape[0] // 2, b.shape[1] // 2)
    return fftconvolve(a, b)[y : y + ny, x : x + nx]


def np_hessian(psf_stack, nterms, scale_img):
    ny, nx = psf_stack.shape[1:]
    peak = np.unravel_index(np.argmax(np.abs(psf_stack[0])), (ny, nx))
    scale_origin = np.fft.ifftshift(scale_img)
    sc2 = np_convolve_origin(scale_origin, scale_origin)
    h = np.zeros((nterms, nterms))
    for t1 in range(nterms):
        for t2 in range(nterms):
            h[t1, t2] = np_convolve_origin(psf_stack[t1 + t2].astype(np.float64), sc2)[
                peak
            ]
    return h


def expected_residual(residual_in, psf_stack, delta_model):
    nterms = delta_model.shape[0]
    out = residual_in.astype(np.float64).copy()
    for t1 in range(nterms):
        for t2 in range(nterms):
            out[t1] -= np_convolve_linear(
                delta_model[t2].astype(np.float64),
                psf_stack[t1 + t2].astype(np.float64),
            )
    return out


def _tclean_like_psf(nterms, nx, ny, dtype=np.float32):
    cx, cy = nx // 2, ny // 2
    yy, xx = np.mgrid[0:ny, 0:nx]
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    core = np.exp(-r2 / (2.0 * 2.5**2))
    sidelobe = 0.15 * np.cos(np.sqrt(r2) / 2.0) * np.exp(-r2 / (2.0 * 12.0**2))
    tt0 = core + sidelobe
    tt0 /= tt0[cy, cx]
    amps = [1.0, 1e-3, 0.3, 5e-4, 0.15]
    stack = np.stack([tt0 * amps[o] for o in range(2 * nterms - 1)])
    return np.ascontiguousarray(stack, dtype=dtype)


def _dirty_from_model(psf, true_model):
    nterms = true_model.shape[0]
    dirty = np.zeros_like(true_model, dtype=np.float64)
    for t1 in range(nterms):
        for t2 in range(nterms):
            dirty[t1] += np_convolve_centered(
                psf[t1 + t2].astype(np.float64), true_model[t2].astype(np.float64)
            )
    return np.ascontiguousarray(dirty, dtype=true_model.dtype)


class TestHessian:
    @pytest.mark.parametrize(
        "name,nx,ny,nterms,scales",
        [
            ("nt2", 64, 64, 2, [0.0, 6.0]),
            ("nt2b", 96, 96, 2, [0.0, 8.0, 16.0]),
            ("nt3", 64, 64, 3, [0.0, 6.0]),
        ],
    )
    def test_hessian_matches_numpy_reference(self, name, nx, ny, nterms, scales):
        psf = make_psf_stack(nterms, nx, ny)
        out = mtmfs.hessian(psf, scales=scales)
        assert out["nterms"] == nterms
        assert out["scales"] == scales
        for s, sc in enumerate(scales):
            ref = np_hessian(psf, nterms, np_make_scale(nx, ny, sc))
            np.testing.assert_allclose(out["hessian"][s], ref, rtol=2e-5, atol=1e-6)
            np.testing.assert_allclose(out["hessian"][s], out["hessian"][s].T)
            eig = np.linalg.eigvalsh(out["hessian"][s])
            assert np.all(eig > 0)
            ident = out["inverse_hessian"][s] @ out["hessian"][s]
            np.testing.assert_allclose(ident, np.eye(nterms), atol=2e-5)
            np.testing.assert_allclose(
                out["inverse_hessian"][s], np.linalg.inv(out["hessian"][s]), rtol=2e-5
            )
            assert out["hessian_condition_number"][s] == pytest.approx(
                np.linalg.cond(out["hessian"][s], p=np.inf), rel=1e-12
            )

    def test_delta_scale_hessian_is_psf_peak_amplitudes(self):
        nterms, nx, ny = 2, 64, 64
        psf = make_psf_stack(nterms, nx, ny)
        H = mtmfs.hessian(psf, scales=[0.0])["hessian"][0]
        peak = np.unravel_index(np.argmax(np.abs(psf[0])), (ny, nx))
        for t1 in range(nterms):
            for t2 in range(nterms):
                assert H[t1, t2] == pytest.approx(float(psf[t1 + t2][peak]), rel=2e-5)

    def test_scale_kernel_uses_image_working_precision(self):
        """The float64 path must not quantise a multi-scale kernel to float32."""
        nx = ny = 96
        scale = float(np.float32(11.3))
        reference = np.sum(np_make_scale(nx, ny, scale) ** 2)
        errors = {}
        for dtype in (np.float32, np.float64):
            psf = np.zeros((1, ny, nx), dtype=dtype)
            psf[0, ny // 2, nx // 2] = 1.0
            measured = mtmfs.hessian(psf, scales=[0.0, scale])["hessian"][1, 0, 0]
            errors[dtype] = abs(measured - reference)

        assert errors[np.float64] < 1e-14
        assert errors[np.float32] > 1e-10
        assert errors[np.float64] < errors[np.float32] * 1e-6

    def test_float64_matches_float32_hessian(self):
        nterms, nx, ny = 2, 64, 64
        h32 = mtmfs.hessian(
            make_psf_stack(nterms, nx, ny, np.float32), scales=[0.0, 6.0]
        )
        h64 = mtmfs.hessian(
            make_psf_stack(nterms, nx, ny, np.float64), scales=[0.0, 6.0]
        )
        np.testing.assert_allclose(h32["hessian"], h64["hessian"], rtol=1e-5)

    def test_psf_peak_search_covers_last_row(self):
        """On a 2-pixel axis the PSF centre is the last row and must be found."""
        psf = np.zeros((1, 2, 16), dtype=np.float64)
        psf[0, 1, 8] = 1.0
        psf[0, 0, 8] = 0.5
        assert mtmfs.hessian(psf)["hessian"][0, 0, 0] == pytest.approx(1.0)

    def test_singular_hessian_raises(self):
        nterms, nx, ny = 2, 32, 32
        psf = np.zeros((2 * nterms - 1, ny, nx), dtype=np.float32)
        with pytest.raises(ValueError, match="non-zero absolute peak"):
            mtmfs.hessian(psf)

    def test_nonpositive_taylor_zero_normalization_raises(self):
        psf = np.zeros((1, 16, 16), dtype=np.float64)
        psf[0, 8, 8] = -1.0
        with pytest.raises(
            RuntimeError, match=r"Invalid Taylor Hessian at scale index 0.*H\[0,0\]=-1"
        ):
            mtmfs.hessian(psf)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_positive_diagonal_indefinite_hessian_raises(self, dtype):
        """A finite, nonsingular but non-positive-definite Hessian is invalid."""
        psf = np.zeros((3, 16, 16), dtype=dtype)
        psf[:, 8, 8] = [1.0, 2.0, 1.0]
        with pytest.raises(
            RuntimeError, match=r"Non-invertible Hessian.*Taylor pivot 1"
        ):
            mtmfs.hessian(psf)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize(
        "x1,x2", [(-0.25, 0.05), (-0.1, 0.2), (-0.05, 0.25), (-0.15, 0.15)]
    )
    def test_numerically_singular_hessian_raises(self, dtype, x1, x2):
        """Two channels cannot constrain three Taylor terms (rank-2 Hessian)."""
        ny, nx = 64, 64
        yy, xx = np.mgrid[0:ny, 0:nx]
        psf = np.zeros((5, ny, nx))
        for x in (x1, x2):
            beam = np.exp(
                -0.5
                * (
                    ((xx - nx // 2) * (1 + x) / 2.0) ** 2
                    + ((yy - ny // 2) * (1 + x) / 3.0) ** 2
                )
            )
            for t in range(5):
                psf[t] += x**t * beam
        psf = np.ascontiguousarray(psf / psf[0, ny // 2, nx // 2], dtype=dtype)
        with pytest.raises(
            RuntimeError,
            match=r"Non-invertible Hessian at scale index 0.*Taylor pivot 2",
        ):
            mtmfs.hessian(psf, scales=[0.0, 2.0])
        residual = np.zeros((3, ny, nx), dtype=dtype)
        with pytest.raises(RuntimeError, match="Non-invertible Hessian"):
            mtmfs.clean(residual, psf, np.zeros_like(residual))

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_ill_conditioned_hessian_is_accepted(self, dtype):
        """Four terms with the reference frequency at the band edge stay invertible."""
        frequencies = np.linspace(0.0, 1.0, 64)
        moments = [(frequencies**order).mean() for order in range(7)]
        psf = np.zeros((7, 16, 16), dtype=dtype)
        psf[:, 8, 8] = moments
        out = mtmfs.hessian(psf)
        np.testing.assert_allclose(
            out["inverse_hessian"][0], np.linalg.inv(out["hessian"][0]), rtol=1e-3
        )

    def test_unsorted_scales_are_sorted(self):
        nx = ny = 128
        psf = make_psf_stack(1, nx, ny)
        a = mtmfs.hessian(psf, scales=[0.0, 10.0, 2.0], small_scale_bias=0.8)
        b = mtmfs.hessian(psf, scales=[0.0, 2.0, 10.0], small_scale_bias=0.8)
        assert a["scales"] == [0.0, 2.0, 10.0]
        assert a["psf_support"] == b["psf_support"]
        np.testing.assert_allclose(a["hessian"], b["hessian"])


class TestMtclean:
    def test_clean_exposes_cube_iteration_control_names(self):
        doc = mtmfs.clean.__doc__
        assert "max_iter_per_cycle_updated" in doc
        assert "threshold_per_cycle" in doc
        assert "max_iter_remaining" not in doc
        assert "psf_fraction" not in doc

    @pytest.mark.parametrize(
        "name,nx,ny,nterms,scales,niter,gain",
        [
            ("nt2", 64, 64, 2, [0.0, 6.0], 15, 0.1),
            ("nt2b", 96, 96, 2, [0.0, 8.0], 12, 0.15),
        ],
    )
    def test_mtclean_reconstruction_invariant(
        self, name, nx, ny, nterms, scales, niter, gain
    ):
        psf = make_psf_stack(nterms, nx, ny)
        residual = make_dirty_stack(nterms, nx, ny)
        residual_in = residual.copy()
        model = np.zeros_like(residual)
        out = mtmfs.clean(
            residual,
            psf,
            model,
            scales=scales,
            max_iter_per_cycle_updated=niter,
            gain=gain,
            threshold_per_cycle=1e-5,
        )
        assert 0 < out["iterations_performed"] <= niter
        for t in range(nterms):
            assert np.any(model[t] != 0)
        ref = expected_residual(residual_in, psf, model)
        scale = np.max(np.abs(residual_in))
        np.testing.assert_allclose(residual, ref, atol=2e-5 * scale)
        cy, cx = ny // 2, nx // 2
        assert abs(residual[0, cy, cx]) < abs(residual_in[0, cy, cx])
        assert out["peak_residual"] < np.max(np.abs(residual_in[0]))
        assert out["model_flux"] == pytest.approx(float(model[0].sum()), rel=1e-5)

    def test_iteration_history(self):
        """One record per component, without changing the clean: points and
        scale components add up to the iterations, the Taylor-0 fluxes to the
        model, and every scale is one of the effective scales."""
        nterms, nx, ny = 2, 64, 64
        psf = make_psf_stack(nterms, nx, ny, dtype=np.float64)
        yy, xx = np.mgrid[0:ny, 0:nx]
        blob = np.exp(-((yy - 32) ** 2 + (xx - 30) ** 2) / (2 * 5.0**2))
        dirty = _dirty_from_model(psf, np.stack([blob, 0.2 * blob]))
        runs = {}
        for record in (False, True):
            residual, model = dirty.copy(), np.zeros_like(dirty)
            out = mtmfs.clean(
                residual,
                psf,
                model,
                scales=[0, 4, 8],
                max_iter_per_cycle_updated=60,
                gain=0.2,
                threshold_per_cycle=1e-5,
                record_iteration_history=record,
            )
            runs[record] = out, residual, model
        (off, residual_off, model_off), (out, residual, model) = runs[False], runs[True]
        np.testing.assert_array_equal(residual, residual_off)
        np.testing.assert_array_equal(model, model_off)
        assert "iteration_component_flux" not in off
        n = out["iterations_performed"]
        assert out["n_point_components"] + out["n_scale_components"] == n
        assert out["n_point_components"] > 0 and out["n_scale_components"] > 0
        for field in (
            "iteration_peak_residual",
            "iteration_residual_rms",
            "iteration_component_l",
            "iteration_component_m",
            "iteration_component_scale",
            "iteration_component_flux",
        ):
            assert out[field].shape == (n,)
            assert np.isfinite(out[field]).all()
        np.testing.assert_allclose(
            out["iteration_component_flux"].sum(), model[0].sum(), rtol=1e-9
        )
        assert set(out["iteration_component_scale"]) <= set(out["scales"])
        assert (
            np.count_nonzero(out["iteration_component_scale"] == 0)
            == (out["n_point_components"])
        )
        assert np.all(out["iteration_residual_rms"] > 0)

    def test_float64_run_close_to_float32(self):
        nterms, nx, ny = 2, 64, 64
        res32 = make_dirty_stack(nterms, nx, ny, dtype=np.float32)
        res64 = res32.astype(np.float64)
        mod32 = np.zeros_like(res32)
        mod64 = np.zeros_like(res64)
        o32 = mtmfs.clean(
            res32,
            make_psf_stack(nterms, nx, ny, np.float32),
            mod32,
            scales=[0.0, 6.0],
            max_iter_per_cycle_updated=10,
            gain=0.1,
            threshold_per_cycle=1e-5,
        )
        o64 = mtmfs.clean(
            res64,
            make_psf_stack(nterms, nx, ny, np.float64),
            mod64,
            scales=[0.0, 6.0],
            max_iter_per_cycle_updated=10,
            gain=0.1,
            threshold_per_cycle=1e-5,
        )
        assert o32["iterations_performed"] == o64["iterations_performed"]
        np.testing.assert_allclose(mod32, mod64, rtol=1e-3, atol=1e-5)
        np.testing.assert_allclose(res32, res64, rtol=1e-3, atol=1e-5)

    def test_threshold_stops_early(self):
        residual = make_dirty_stack(2, 64, 64)
        model = np.zeros_like(residual)
        out = mtmfs.clean(
            residual,
            make_psf_stack(2, 64, 64),
            model,
            max_iter_per_cycle_updated=50,
            gain=0.1,
            threshold_per_cycle=100.0,
        )
        assert out["iterations_performed"] == 0
        assert out["converged"]
        assert out["stop_code"] == mtmfs.STOP_THRESHOLD
        assert np.all(model == 0)

    def test_negative_max_iter_per_cycle_raises(self):
        residual = make_dirty_stack(1, 32, 32)
        with pytest.raises(ValueError, match="max_iter_per_cycle_updated must be >= 0"):
            mtmfs.clean(
                residual,
                make_psf_stack(1, 32, 32),
                np.zeros_like(residual),
                max_iter_per_cycle_updated=-1,
            )

    def test_negative_threshold_per_cycle_raises(self):
        residual = make_dirty_stack(1, 32, 32)
        with pytest.raises(ValueError, match="threshold_per_cycle must be >= 0"):
            mtmfs.clean(
                residual,
                make_psf_stack(1, 32, 32),
                np.zeros_like(residual),
                threshold_per_cycle=-1.0,
            )

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_fixed_gain_above_one_raises_without_mutation(self, dtype):
        residual = make_dirty_stack(1, 32, 32, dtype=dtype)
        residual_in = residual.copy()
        model = np.zeros_like(residual)
        with pytest.raises(ValueError, match="fixed gain must be <= 1"):
            mtmfs.clean(
                residual,
                make_psf_stack(1, 32, 32, dtype=dtype),
                model,
                gain=1.1,
            )
        np.testing.assert_array_equal(residual, residual_in)
        assert not np.any(model)

    def test_converged_follows_engine_threshold_not_raw_peak(self):
        ny = nx = 48
        yy, xx = np.mgrid[0:ny, 0:nx]
        g = np.exp(-((yy - ny // 2) ** 2 + (xx - nx // 2) ** 2) / (2 * 2.5**2))
        g = g / g[ny // 2, nx // 2] * 4.0
        psf = np.ascontiguousarray(g[None], dtype=np.float32)
        residual = np.zeros((1, ny, nx), dtype=np.float32)
        residual[0, ny // 2, nx // 2] = 1.0
        model = np.zeros_like(residual)
        out = mtmfs.clean(
            residual,
            psf,
            model,
            max_iter_per_cycle_updated=50,
            gain=0.1,
            threshold_per_cycle=0.5,
        )
        assert out["iterations_performed"] == 0
        assert out["converged"]
        assert out["stop_code"] == mtmfs.STOP_THRESHOLD
        assert np.all(model == 0)

    def test_principal_solution_matches_numpy(self):
        nterms, nx, ny = 3, 48, 48
        inv = mtmfs.hessian(make_psf_stack(nterms, nx, ny), scales=[0.0, 4.0])[
            "inverse_hessian"
        ][0]
        rng = np.random.default_rng(3)
        residual = np.ascontiguousarray(
            rng.standard_normal((nterms, ny, nx)), dtype=np.float32
        )
        expected = np.einsum("ij,jyx->iyx", inv, residual.astype(np.float64))
        ptr_before = residual.__array_interface__["data"][0]
        mtmfs.principal_solution(residual, inv)
        assert residual.__array_interface__["data"][0] == ptr_before
        np.testing.assert_allclose(residual, expected, rtol=1e-4, atol=1e-5)


class TestTcleanAnalogues:
    def test_onefield_mtmfs(self):
        nterms, nx, ny = 2, 100, 100
        psf = _tclean_like_psf(nterms, nx, ny)
        true_model = np.zeros((nterms, ny, nx), dtype=np.float32)
        true_model[0, ny // 2, nx // 2] = 1.0
        true_model[1, ny // 2, nx // 2] = -0.5
        residual = _dirty_from_model(psf, true_model)
        residual_in = residual.copy()
        model = np.zeros_like(residual)
        out = mtmfs.clean(residual, psf, model, max_iter_per_cycle_updated=10, gain=0.1)
        assert out["iterations_performed"] == 10
        assert out["peak_residual"] < np.max(np.abs(residual_in[0]))
        assert out["model_flux"] > 0
        assert np.any(model[1] != 0)
        assert model[0, ny // 2, nx // 2] == pytest.approx(1.0 - 0.9**10, rel=1e-5)
        np.testing.assert_allclose(
            residual, expected_residual(residual_in, psf, model), atol=2e-5
        )

    def test_onefield_mtmfs_recovers_spectral_terms(self):
        nterms, nx, ny = 2, 100, 100
        psf = _tclean_like_psf(nterms, nx, ny)
        true_model = np.zeros((nterms, ny, nx), dtype=np.float32)
        true_model[0, ny // 2, nx // 2] = 1.0
        true_model[1, ny // 2, nx // 2] = -0.5
        residual = _dirty_from_model(psf, true_model)
        model = np.zeros_like(residual)
        total = 0
        for _cycle in range(10):
            out = mtmfs.clean(
                residual,
                psf,
                model,
                max_iter_per_cycle_updated=50,
                gain=0.1,
                threshold_per_cycle=1e-4,
            )
            total += out["iterations_performed"]
            if out["converged"]:
                break
        assert out["converged"]
        assert 50 < total < 200
        assert model[0, ny // 2, nx // 2] == pytest.approx(1.0, rel=2e-3)
        assert model[1, ny // 2, nx // 2] == pytest.approx(-0.5, rel=2e-3)
        assert np.max(np.abs(residual[0])) < 1e-3

    def test_onefield_mtmfs_nterms1(self):
        nterms, nx, ny = 1, 100, 100
        psf = _tclean_like_psf(nterms, nx, ny)
        assert psf.shape == (1, ny, nx)
        true_model = np.zeros((1, ny, nx), dtype=np.float32)
        true_model[0, ny // 2, nx // 2] = 1.0
        residual = _dirty_from_model(psf, true_model)
        residual_in = residual.copy()
        model = np.zeros_like(residual)
        out = mtmfs.clean(residual, psf, model, max_iter_per_cycle_updated=10, gain=0.1)
        assert out["iterations_performed"] == 10
        assert out["peak_residual"] < residual_in[0].max()
        assert model[0, ny // 2, nx // 2] == pytest.approx(1.0 - 0.9**10, rel=1e-3)
        np.testing.assert_allclose(
            residual, expected_residual(residual_in, psf, model), atol=2e-5
        )

    def test_onefield_mtmfs_smallscalebias(self):
        nterms, nx, ny = 1, 200, 200
        psf = _tclean_like_psf(nterms, nx, ny)
        yy, xx = np.mgrid[0:ny, 0:nx]
        blob = 3.0 * np.exp(
            -((xx - nx // 2) ** 2 + (yy - ny // 2) ** 2) / (2.0 * 15.0**2)
        )
        true_model = np.ascontiguousarray(blob[None], dtype=np.float32)
        residual = _dirty_from_model(psf, true_model)
        residual_in = residual.copy()
        model = np.zeros_like(residual)
        out = mtmfs.clean(
            residual,
            psf,
            model,
            scales=[0, 20, 40, 100],
            small_scale_bias=0.9,
            max_iter_per_cycle_updated=10,
            gain=0.1,
        )
        assert out["scales"] == [0.0, 20.0, 40.0, 100.0]
        assert out["small_scale_bias"] == pytest.approx(0.9)
        assert out["iterations_performed"] == 10
        assert out["peak_residual"] < residual_in[0].max()
        assert out["model_flux"] > 0
        assert np.count_nonzero(model[0]) > 100
        np.testing.assert_allclose(
            residual,
            expected_residual(residual_in, psf, model),
            atol=5e-5 * residual_in.max(),
        )

    @pytest.mark.parametrize("bias,expected", [(1.5, 1.0), (-3.0, -1.0), (0.4, 0.4)])
    def test_smallscalebias_clamped(self, bias, expected):
        out = mtmfs.hessian(
            make_psf_stack(1, 32, 32), scales=[0, 4], small_scale_bias=bias
        )
        assert out["small_scale_bias"] == pytest.approx(expected)

    def test_default_scales_is_point_source(self):
        out = mtmfs.hessian(make_psf_stack(2, 32, 32))
        assert out["scales"] == [0.0]

    def test_too_large_scales_are_dropped(self):
        out = mtmfs.hessian(make_psf_stack(1, 64, 64), scales=[0, 10, 60])
        assert out["scales"] == [0.0, 10.0]
        with pytest.raises(ValueError):
            mtmfs.hessian(make_psf_stack(1, 64, 64), scales=[60])

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -1.0])
    def test_invalid_scale_raises(self, bad):
        with pytest.raises(
            ValueError, match="scale sizes must be finite and non-negative"
        ):
            mtmfs.hessian(make_psf_stack(1, 64, 64), scales=[0.0, bad])

    def test_explicit_scales_require_zero_as_smallest_effective_scale(self):
        with pytest.raises(ValueError, match="must include 0 as the smallest scale"):
            mtmfs.hessian(make_psf_stack(1, 64, 64), scales=[4.0, 8.0])

    def test_trailing_zero_is_sorted_not_divided(self):
        psf = make_psf_stack(1, 64, 64)
        residual = np.zeros((1, 64, 64), dtype=np.float32)
        residual[0, 32, 32] = 1.0
        model = np.zeros_like(residual)
        out = mtmfs.clean(
            residual,
            psf,
            model,
            scales=[5.0, 0.0],
            small_scale_bias=0.6,
            max_iter_per_cycle_updated=5,
            gain=0.1,
        )
        assert out["scales"] == [0.0, 5.0]
        assert out["iterations_performed"] == 5
        assert np.max(np.abs(model)) > 0

    def test_mask_restricts_components(self):
        nterms, nx, ny = 1, 64, 64
        psf = _tclean_like_psf(nterms, nx, ny)
        true_model = np.zeros((1, ny, nx), dtype=np.float32)
        true_model[0, ny // 2, nx // 2] = 1.0
        true_model[0, 12, 12] = 0.3
        residual = _dirty_from_model(psf, true_model)
        model = np.zeros_like(residual)
        mask = np.zeros((ny, nx), dtype=np.float32)
        mask[6:19, 6:19] = 1.0
        out = mtmfs.clean(
            residual, psf, model, mask=mask, max_iter_per_cycle_updated=20, gain=0.1
        )
        assert out["iterations_performed"] == 20
        assert np.all(model[0][mask == 0] == 0)
        assert model[0, 12, 12] > 0
        assert out["peak_residual"] == pytest.approx(np.max(np.abs(residual[0] * mask)))

    def test_empty_mask_places_nothing(self):
        ny = nx = 32
        psf = make_psf_stack(1, nx, ny)
        residual = np.ones((1, ny, nx), dtype=np.float32)
        model = np.zeros_like(residual)
        mask = np.zeros((ny, nx), dtype=np.float32)
        out = mtmfs.clean(
            residual, psf, model, mask=mask, max_iter_per_cycle_updated=3, gain=0.5
        )
        assert out["iterations_performed"] == 0
        assert out["stop_code"] == mtmfs.STOP_THRESHOLD
        assert out["converged"]
        assert np.all(model == 0)

    def test_no_iteration_limit_does_not_run(self):
        ny = nx = 32
        psf = make_psf_stack(1, nx, ny)
        residual = np.ones((1, ny, nx), dtype=np.float32)
        model = np.zeros_like(residual)
        out = mtmfs.clean(residual, psf, model, max_iter_per_cycle_updated=0)
        assert out["iterations_performed"] == 0
        assert out["stop_code"] == mtmfs.STOP_NONE
        assert np.all(model == 0)

    def test_mask_none_is_accepted(self):
        residual = make_dirty_stack(1, 32, 32)
        model = np.zeros_like(residual)
        out = mtmfs.clean(
            residual,
            make_psf_stack(1, 32, 32),
            model,
            mask=None,
            max_iter_per_cycle_updated=3,
            gain=0.1,
        )
        assert out["iterations_performed"] == 3
        assert np.any(model != 0)


class TestInPlaceContract:
    def test_residual_and_model_modified_in_place(self):
        residual = make_dirty_stack(2, 48, 40)
        model = np.zeros_like(residual)
        r_ptr = residual.__array_interface__["data"][0]
        m_ptr = model.__array_interface__["data"][0]
        r_before = residual.copy()
        mtmfs.clean(
            residual,
            make_psf_stack(2, 48, 40),
            model,
            scales=[0.0, 4.0],
            max_iter_per_cycle_updated=5,
        )
        assert residual.__array_interface__["data"][0] == r_ptr
        assert model.__array_interface__["data"][0] == m_ptr
        assert not np.array_equal(residual, r_before)
        assert np.any(model != 0)

    def test_psf_and_mask_not_modified(self):
        psf = make_psf_stack(2, 48, 40)
        residual = make_dirty_stack(2, 48, 40)
        model = np.zeros_like(residual)
        mask = np.ones(residual.shape[1:], dtype=residual.dtype)
        psf_before, mask_before = psf.copy(), mask.copy()
        mtmfs.clean(
            residual,
            psf,
            model,
            mask=mask,
            scales=[0.0, 4.0],
            max_iter_per_cycle_updated=5,
        )
        np.testing.assert_array_equal(psf, psf_before)
        np.testing.assert_array_equal(mask, mask_before)

    def test_model_accumulates_from_non_zero_initial(self):
        residual = make_dirty_stack(2, 48, 40)
        residual_in = residual.copy()
        model = np.full_like(residual, 0.25)
        init = model.copy()
        mtmfs.clean(
            residual,
            make_psf_stack(2, 48, 40),
            model,
            scales=[0.0, 4.0],
            max_iter_per_cycle_updated=5,
        )
        delta = model - init
        assert np.any(delta != 0)
        assert np.any(model == 0.25)
        ref = expected_residual(residual_in, make_psf_stack(2, 48, 40), delta)
        np.testing.assert_allclose(
            residual, ref, atol=2e-5 * np.max(np.abs(residual_in))
        )

    def test_repeated_calls_are_independent(self):
        psf = make_psf_stack(2, 48, 40)
        residual = make_dirty_stack(2, 48, 40)
        model = np.zeros_like(residual)
        o1 = mtmfs.clean(
            residual,
            psf,
            model,
            scales=[0.0, 4.0],
            max_iter_per_cycle_updated=5,
            gain=0.1,
        )
        o2 = mtmfs.clean(
            residual,
            psf,
            model,
            scales=[0.0, 4.0],
            max_iter_per_cycle_updated=5,
            gain=0.1,
        )
        assert o1["iterations_performed"] == 5 and o2["iterations_performed"] == 5
        assert o2["peak_residual"] < o1["peak_residual"]
        assert o2["model_flux"] > o1["model_flux"]

    def test_float64_path(self):
        residual = make_dirty_stack(2, 48, 40, dtype=np.float64)
        model = np.zeros_like(residual)
        out = mtmfs.clean(
            residual,
            make_psf_stack(2, 48, 40, np.float64),
            model,
            max_iter_per_cycle_updated=5,
            gain=0.1,
        )
        assert out["iterations_performed"] == 5
        assert np.any(model != 0)

    def test_return_dict_keys(self):
        residual = make_dirty_stack(2, 48, 40)
        model = np.zeros_like(residual)
        out = mtmfs.clean(
            residual, make_psf_stack(2, 48, 40), model, max_iter_per_cycle_updated=3
        )
        assert {
            "iterations_performed",
            "peak_residual",
            "model_flux",
            "converged",
            "diverged",
            "stop_code",
            "scales",
            "small_scale_bias",
            "psf_support",
            "hessian",
            "inverse_hessian",
            "hessian_condition_number",
        } <= set(out)
        assert {"iter_done", "peakres"}.isdisjoint(out)
        assert isinstance(out["iterations_performed"], int)


class TestArrayValidation:
    def test_psf_wrong_shape_raises(self):
        residual = np.zeros((2, 40, 48), dtype=np.float32)
        model = np.zeros_like(residual)
        with pytest.raises(RuntimeError, match="shape"):
            mtmfs.clean(residual, make_psf_stack(1, 48, 40), model)
        with pytest.raises(RuntimeError, match="shape"):
            mtmfs.clean(residual, make_psf_stack(2, 40, 48), model)

    def test_psf_wrong_dtype_raises(self):
        residual = np.zeros((2, 40, 48), dtype=np.float32)
        model = np.zeros_like(residual)
        with pytest.raises(RuntimeError, match="dtype"):
            mtmfs.clean(residual, make_psf_stack(2, 48, 40, np.float64), model)

    def test_residual_dtype_mismatch_raises(self):
        residual = make_dirty_stack(2, 48, 40)
        model = np.zeros_like(residual)
        psf = make_psf_stack(2, 48, 40)
        with pytest.raises(RuntimeError, match="dtype"):
            mtmfs.clean(residual.astype(np.float64), psf, model)
        with pytest.raises(RuntimeError, match="dtype"):
            mtmfs.clean(residual, psf, model.astype(np.float64))

    @pytest.mark.parametrize("nterms", [1, 2, 3])
    def test_stacks_of_one_polarization_are_used_without_copy(self, nterms):
        """The Taylor stacks of a polarization of larger images: the same bits as with stacks
        of their own, and the other polarization stays as it is."""
        images = [
            np.repeat(stack[:, None], 2, axis=1)
            for stack in (
                make_dirty_stack(nterms, 48, 40),
                make_psf_stack(nterms, 48, 40),
                np.zeros((nterms, 40, 48), dtype=np.float32),
            )
        ]
        before = [image.copy() for image in images]
        residual, psf, model = (image[:, 1].copy() for image in images)
        views = [image[:, 1] for image in images]
        assert nterms == 1 or not any(view.flags.c_contiguous for view in views)
        options = {"max_iter_per_cycle_updated": 5, "gain": 0.1, "scales": [0.0, 3.0]}

        expected = mtmfs.clean(residual, psf, model, **options)
        actual = mtmfs.clean(*views, **options)

        assert expected["iterations_performed"] == 5
        np.testing.assert_equal(actual, expected)
        for view, own in zip(views, (residual, psf, model), strict=True):
            np.testing.assert_array_equal(view, own)
        for image, old in zip(images, before, strict=True):
            np.testing.assert_array_equal(image[:, 0], old[:, 0])
        np.testing.assert_equal(mtmfs.hessian(views[1]), mtmfs.hessian(psf))

    def test_stacks_whose_images_are_not_contiguous_are_refused(self):
        stacks = {
            "residual": np.zeros((2, 40, 48), dtype=np.float32),
            "psf": make_psf_stack(2, 48, 40),
            "model": np.zeros((2, 40, 48), dtype=np.float32),
        }
        for name, stack in stacks.items():
            wide = np.repeat(stack, 2, axis=2)[:, :, ::2]
            with pytest.raises(RuntimeError, match=f"{name} spatial planes must be C-"):
                mtmfs.clean(**(stacks | {name: wide}))

    def test_readonly_arrays_raise(self):
        residual = make_dirty_stack(2, 48, 40)
        model = np.zeros_like(residual)
        psf = make_psf_stack(2, 48, 40)
        ro = residual.copy()
        ro.setflags(write=False)
        with pytest.raises(RuntimeError, match="writeable"):
            mtmfs.clean(ro, psf, model)
        rom = model.copy()
        rom.setflags(write=False)
        with pytest.raises(RuntimeError, match="writeable"):
            mtmfs.clean(residual, psf, rom)
        inv = mtmfs.hessian(psf)["inverse_hessian"][0]
        with pytest.raises(RuntimeError, match="writeable"):
            mtmfs.principal_solution(ro, inv)

    def test_shape_mismatch_raises(self):
        residual = make_dirty_stack(2, 48, 40)
        model = np.zeros_like(residual)
        psf = make_psf_stack(2, 48, 40)
        with pytest.raises(RuntimeError, match="shape"):
            mtmfs.clean(residual[:1], psf, model)
        with pytest.raises(RuntimeError, match="shape"):
            mtmfs.clean(residual, psf, np.zeros((2, 48, 40), dtype=np.float32))
        with pytest.raises(RuntimeError, match="3-D"):
            mtmfs.clean(residual[0], psf[0], model[0])

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_equal_dtype_from_pickle_is_accepted(self, dtype):
        """An equal but non-builtin dtype object (pickle, Dask, Zarr) is used in place."""
        residual, psf, model, mask = pickle.loads(
            pickle.dumps(
                (
                    make_dirty_stack(2, 48, 40, dtype=dtype),
                    make_psf_stack(2, 48, 40, dtype=dtype),
                    np.zeros((2, 40, 48), dtype=dtype),
                    np.ones((40, 48), dtype=dtype),
                )
            )
        )
        residual_ptr = residual.__array_interface__["data"][0]
        model_ptr = model.__array_interface__["data"][0]
        out = mtmfs.clean(residual, psf, model, mask=mask)
        assert out["iterations_performed"] > 0 and np.any(model)
        assert residual.__array_interface__["data"][0] == residual_ptr
        assert model.__array_interface__["data"][0] == model_ptr
        mtmfs.principal_solution(residual, mtmfs.hessian(psf)["inverse_hessian"][0])
        with pytest.raises(RuntimeError, match="float32 or float64"):
            mtmfs.clean(
                residual.astype(">f4" if dtype == np.float32 else ">f8"), psf, model
            )

    def test_mask_validation(self):
        residual = make_dirty_stack(2, 48, 40)
        model = np.zeros_like(residual)
        psf = make_psf_stack(2, 48, 40)
        with pytest.raises(RuntimeError, match="dtype"):
            mtmfs.clean(
                residual, psf, model, mask=np.ones(residual.shape[1:], dtype=np.int32)
            )
        with pytest.raises(RuntimeError, match="shape"):
            mtmfs.clean(residual, psf, model, mask=np.ones((40, 47), dtype=np.float32))
        with pytest.raises(TypeError, match="mask must be a numpy.ndarray"):
            mtmfs.clean(residual, psf, model, mask=np.ones((40, 48)).tolist())

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize(
        "target", ["first_pixel", "residual", "model", "psf", "mask"]
    )
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_non_finite_input_raises(self, bad, target, dtype):
        residual = make_dirty_stack(2, 48, 40, dtype=dtype)
        model = np.zeros_like(residual)
        psf = make_psf_stack(2, 48, 40, dtype=dtype)
        mask = np.ones(residual.shape[1:], dtype=residual.dtype)
        {
            "first_pixel": residual[0],
            "residual": residual[1],
            "model": model[1],
            "psf": psf[2],
            "mask": mask,
        }[target][0, 0] = bad
        residual_in = residual.copy()
        model_in = model.copy()
        with pytest.raises(ValueError, match="must be finite"):
            mtmfs.clean(residual, psf, model, mask=mask)
        np.testing.assert_equal(residual, residual_in)
        np.testing.assert_equal(model, model_in)
        if target == "psf":
            with pytest.raises(ValueError, match="psf must be finite"):
                mtmfs.hessian(psf)

    @pytest.mark.parametrize(
        "parameter", ["gain", "threshold_per_cycle", "mask_threshold"]
    )
    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_non_finite_clean_scalar_raises_without_mutation(
        self, parameter, bad, dtype
    ):
        residual = make_dirty_stack(1, 32, 32, dtype=dtype)
        residual_in = residual.copy()
        model = np.zeros_like(residual)
        with pytest.raises(ValueError, match=parameter):
            mtmfs.clean(
                residual,
                make_psf_stack(1, 32, 32, dtype=dtype),
                model,
                **{parameter: bad},
            )
        np.testing.assert_array_equal(residual, residual_in)
        assert not np.any(model)

    @pytest.mark.parametrize("entrypoint", ["clean", "hessian"])
    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_non_finite_small_scale_bias_raises(self, entrypoint, bad):
        psf = make_psf_stack(1, 32, 32)
        if entrypoint == "clean":
            residual = make_dirty_stack(1, 32, 32)
            with pytest.raises(ValueError, match="small_scale_bias"):
                mtmfs.clean(
                    residual, psf, np.zeros_like(residual), small_scale_bias=bad
                )
        else:
            with pytest.raises(ValueError, match="small_scale_bias"):
                mtmfs.hessian(psf, small_scale_bias=bad)

    @pytest.mark.parametrize("target", ["residual", "inverse_hessian"])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_principal_solution_rejects_non_finite_input_without_mutation(
        self, target, dtype
    ):
        residual = make_dirty_stack(2, 16, 16, dtype=dtype)
        inverse_hessian = np.eye(2, dtype=np.float64)
        {"residual": residual, "inverse_hessian": inverse_hessian}[target].flat[0] = (
            np.nan
        )
        residual_in = residual.copy()
        with pytest.raises(ValueError, match=f"{target} must be finite"):
            mtmfs.principal_solution(residual, inverse_hessian)
        np.testing.assert_equal(residual, residual_in)

    def test_same_buffer_for_residual_and_model_raises(self):
        residual = make_dirty_stack(2, 48, 40)
        with pytest.raises(RuntimeError, match="distinct"):
            mtmfs.clean(residual, make_psf_stack(2, 48, 40), residual)
        buf = make_dirty_stack(3, 48, 40)
        with pytest.raises(RuntimeError, match="distinct"):
            mtmfs.clean(buf[0:2], make_psf_stack(2, 48, 40), buf[1:3])

    @pytest.mark.parametrize(
        "readonly_input,writable_input",
        [
            ("psf", "residual"),
            ("psf", "model"),
            ("mask", "residual"),
            ("mask", "model"),
        ],
    )
    def test_readonly_input_must_not_overlap_writable_output(
        self, readonly_input, writable_input
    ):
        residual = make_dirty_stack(1, 32, 32)
        model = np.zeros_like(residual)
        psf = make_psf_stack(1, 32, 32)
        writable = {"residual": residual, "model": model}[writable_input]
        kwargs = {readonly_input: writable if readonly_input == "psf" else writable[0]}
        if readonly_input == "psf":
            psf = kwargs.pop("psf")
        with pytest.raises(RuntimeError, match=f"must not overlap {readonly_input}"):
            mtmfs.clean(residual, psf, model, **kwargs)

    def test_nterms_too_large_raises(self):
        residual = np.zeros((5, 8, 8), dtype=np.float32)
        model = np.zeros_like(residual)
        psf = np.zeros((9, 8, 8), dtype=np.float32)
        with pytest.raises(RuntimeError, match="too many Taylor terms"):
            mtmfs.clean(residual, psf, model)

    def test_no_copy_on_valid_input(self):
        residual = make_dirty_stack(2, 48, 40)
        model = np.zeros_like(residual)
        r_before = residual.copy()
        view_m = model.view()
        mtmfs.clean(
            residual,
            make_psf_stack(2, 48, 40),
            model,
            max_iter_per_cycle_updated=3,
            gain=0.1,
        )
        assert not np.array_equal(residual, r_before)
        assert np.shares_memory(view_m, model) and np.any(view_m != 0)


# Square and rectangular images with all four combinations of axis parity.
_PARITY_SHAPES = [
    (32, 32),
    (33, 33),
    (32, 33),
    (33, 32),
    (40, 48),
    (41, 49),
    (40, 49),
    (41, 48),
]


def _parity_psf_stack(nterms, shape, dtype, gaussian=False):
    """Make centered PSFs with a positive-definite Taylor peak matrix."""
    ny, nx = shape
    psf = np.zeros(shape)
    psf[ny // 2, nx // 2] = 1.0
    if gaussian:
        yy, xx = np.indices(shape)
        psf = np.exp(-((xx - nx // 2) ** 2 + (yy - ny // 2) ** 2) / 4.0)
    amplitudes = [1.0, 0.0, 0.3, 0.0, 0.15]
    return np.asarray(
        [amplitude * psf for amplitude in amplitudes[: 2 * nterms - 1]], dtype=dtype
    )


def _parity_dirty_from_model(psf, model):
    """Form the coupled dirty images independently of the C++ implementation."""
    nterms = len(model)
    return np.asarray(
        [
            sum(np_convolve_centered(model[t2], psf[t1 + t2]) for t2 in range(nterms))
            for t1 in range(nterms)
        ],
        dtype=model.dtype,
    )


@pytest.mark.parametrize("shape", _PARITY_SHAPES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nterms", [1, 2, 3])
@pytest.mark.parametrize(
    "position", ["center", "off_center", "first_corner", "last_corner"]
)
def test_parity_masked_point_source(shape, dtype, nterms, position):
    """Delta PSFs must clean the correct pixel even at a clipped patch boundary."""
    ny, nx = shape
    pixel = {
        "center": (ny // 2, nx // 2),
        "off_center": (7, 11),
        "first_corner": (0, 0),
        "last_corner": (ny - 1, nx - 1),
    }[position]
    psf = _parity_psf_stack(nterms, shape, dtype)
    true_model = np.zeros((nterms, ny, nx), dtype=dtype)
    true_model[:, pixel[0], pixel[1]] = [1.0, -0.5, 0.2][:nterms]
    residual = _parity_dirty_from_model(psf, true_model)
    residual_in = residual.copy()
    model = np.zeros_like(residual)
    mask = np.zeros(shape, dtype=dtype)
    mask[pixel] = 1.0

    result = mtmfs.clean(
        residual, psf, model, mask=mask, max_iter_per_cycle_updated=5, gain=0.2
    )

    assert result["iterations_performed"] == 5
    np.testing.assert_allclose(model, true_model * (1.0 - 0.8**5), atol=2e-6, rtol=1e-5)
    np.testing.assert_allclose(residual, residual_in * 0.8**5, atol=2e-6, rtol=1e-5)
    expected_hessian = np.array(
        [
            [psf[t1 + t2, ny // 2, nx // 2] for t2 in range(nterms)]
            for t1 in range(nterms)
        ]
    )
    np.testing.assert_allclose(result["hessian"][0], expected_hessian, atol=1e-6)


@pytest.mark.parametrize("shape", _PARITY_SHAPES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nterms", [1, 2, 3])
def test_parity_extended_source(shape, dtype, nterms):
    """Scale selection, Hessians and full residual reconstruction share one origin."""
    ny, nx = shape
    psf = _parity_psf_stack(nterms, shape, dtype, gaussian=True)
    scale_image = np_make_scale(nx, ny, 4.0)
    true_model = np.asarray(
        [amplitude * scale_image for amplitude in [1.0, -0.5, 0.2][:nterms]],
        dtype=dtype,
    )
    residual = _parity_dirty_from_model(psf, true_model)
    residual_in = residual.copy()
    model = np.zeros_like(residual)

    result = mtmfs.clean(
        residual, psf, model, scales=[0.0, 4.0], max_iter_per_cycle_updated=5, gain=0.2
    )

    np.testing.assert_allclose(model, true_model * (1.0 - 0.8**5), atol=2e-6, rtol=2e-4)
    np.testing.assert_allclose(
        residual,
        expected_residual(residual_in, psf, model),
        atol=2e-6,
        rtol=2e-4,
    )
    for scale_index, scale in enumerate([0.0, 4.0]):
        reference = np_hessian(psf, nterms, np_make_scale(nx, ny, scale))
        np.testing.assert_allclose(
            result["hessian"][scale_index], reference, atol=2e-6, rtol=2e-4
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("gain, all_terms", [(0.0, False), (-1.0, False), (0.0, True)])
@pytest.mark.parametrize("threshold_per_cycle,niter", [(0.0, 6), (1e-4, 50)])
def test_adaptive_gain_cleans_past_three_iterations(
    dtype, gain, all_terms, threshold_per_cycle, niter
):
    """A decreasing peak must not be classified as divergence in adaptive mode."""
    psf = np.zeros((1, 32, 32), dtype=dtype)
    psf[0, 16, 16] = 1.0
    residual = psf.copy()
    model = np.zeros_like(residual)

    result = mtmfs.clean(
        residual,
        psf,
        model,
        gain=gain,
        threshold_per_cycle=threshold_per_cycle,
        max_iter_per_cycle_updated=niter,
        all_terms=all_terms,
    )

    assert result["iterations_performed"] > 3
    assert np.isfinite(residual).all() and np.isfinite(model).all()
    if threshold_per_cycle:
        assert result["stop_code"] == mtmfs.STOP_THRESHOLD
        assert result["converged"]
        assert result["peak_residual"] < threshold_per_cycle
    else:
        assert result["stop_code"] == mtmfs.STOP_MAX_ITER
        assert result["iterations_performed"] == niter
        assert not result["converged"]
        # Three updates at gain 0.5, followed by three at the adaptive cap 0.6.
        assert result["peak_residual"] == pytest.approx(0.5**3 * 0.4**3, rel=2e-5)
    np.testing.assert_allclose(residual + model, psf, atol=2e-7)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_adaptive_gain_already_below_threshold(dtype):
    """The preliminary threshold check still stops before selecting a component."""
    psf = np.zeros((1, 32, 32), dtype=dtype)
    psf[0, 16, 16] = 1.0
    residual = psf * 0.01
    original = residual.copy()
    model = np.zeros_like(residual)
    result = mtmfs.clean(
        residual,
        psf,
        model,
        gain=0.0,
        threshold_per_cycle=0.1,
        max_iter_per_cycle_updated=20,
    )
    assert result["iterations_performed"] == 0
    assert result["stop_code"] == mtmfs.STOP_THRESHOLD
    np.testing.assert_array_equal(residual, original)
    assert not np.any(model)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_four_taylor_terms_supported_by_all_entry_points(dtype):
    """Four fitted terms need seven PSF planes, including for standalone Hessians."""
    frequencies = np.linspace(-0.75, 0.75, 8)
    moments = np.asarray(
        [(frequencies**order).mean() for order in range(7)], dtype=dtype
    )
    psf = np.zeros((7, 16, 16), dtype=dtype)
    psf[:, 8, 8] = moments
    expected_hessian = moments[np.add.outer(np.arange(4), np.arange(4))]
    true_model = np.zeros((4, 16, 16), dtype=dtype)
    true_model[:, 8, 8] = [1.0, -0.5, 0.2, 0.1]
    residual = np.zeros_like(true_model)
    residual[:, 8, 8] = expected_hessian @ true_model[:, 8, 8]

    hessian = mtmfs.hessian(psf)
    assert hessian["nterms"] == 4
    np.testing.assert_allclose(hessian["hessian"][0], expected_hessian, atol=1e-7)
    principal = residual.copy()
    mtmfs.principal_solution(principal, hessian["inverse_hessian"][0])
    np.testing.assert_allclose(principal, true_model, atol=2e-5)

    model = np.zeros_like(residual)
    result = mtmfs.clean(residual, psf, model, max_iter_per_cycle_updated=1, gain=1.0)
    assert result["iterations_performed"] == 1
    np.testing.assert_allclose(model, true_model, atol=2e-5)
    np.testing.assert_allclose(residual, 0.0, atol=2e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_five_taylor_terms_rejected_by_all_entry_points(dtype):
    residual = np.zeros((5, 8, 8), dtype=dtype)
    psf = np.zeros((9, 8, 8), dtype=dtype)
    for call in (
        lambda: mtmfs.clean(residual, psf, np.zeros_like(residual)),
        lambda: mtmfs.hessian(psf),
        lambda: mtmfs.principal_solution(residual, np.eye(5)),
    ):
        with pytest.raises(RuntimeError, match=r"too many Taylor terms \(max 4\)"):
            call()


@pytest.mark.parametrize("nplanes", [0, 2, 4, 6, 8])
def test_hessian_rejects_empty_or_even_psf_stack(nplanes):
    psf = np.zeros((nplanes, 8, 8), dtype=np.float64)
    message = "at least one plane" if nplanes == 0 else "odd number of planes"
    with pytest.raises(RuntimeError, match=message):
        mtmfs.hessian(psf)


@pytest.mark.parametrize("scale", [0.0, 4.0, 8.0])
def test_first_component_matches_source_scale(scale):
    """A source shaped like one scale kernel is removed with that scale first."""
    ny = nx = 64
    psf = _parity_psf_stack(1, (ny, nx), np.float32, gaussian=True)
    true_model = np_make_scale(nx, ny, scale)[None].astype(np.float32)
    residual = _parity_dirty_from_model(psf, true_model)
    model = np.zeros_like(residual)
    mtmfs.clean(
        residual,
        psf,
        model,
        scales=[0.0, 4.0, 8.0],
        max_iter_per_cycle_updated=1,
        gain=0.1,
    )
    np.testing.assert_array_equal(model[0] != 0, true_model[0] != 0)


@pytest.mark.parametrize("bias,count", [(0.0, 193), (1.0, 1)])
def test_small_scale_bias_changes_selected_scale(bias, count):
    """small_scale_bias=1 gives the largest scale zero weight."""
    ny = nx = 64
    psf = _parity_psf_stack(1, (ny, nx), np.float32, gaussian=True)
    true_model = np_make_scale(nx, ny, 8.0)[None].astype(np.float32)
    residual = _parity_dirty_from_model(psf, true_model)
    model = np.zeros_like(residual)
    mtmfs.clean(
        residual,
        psf,
        model,
        scales=[0.0, 8.0],
        small_scale_bias=bias,
        max_iter_per_cycle_updated=1,
        gain=0.1,
    )
    assert np.count_nonzero(model) == count


@pytest.mark.parametrize(
    "mask_threshold,peak,count", [(0.9, (32, 33), 9), (0.0, (32, 32), 1)]
)
def test_mask_threshold_binarises_scale_masks(mask_threshold, peak, count):
    """A one-pixel mask convolved with the 2-pixel scale is 0.43 there and 0.12 on
    its four neighbours, so only the binarised mask admits a scale-2 neighbour."""
    ny = nx = 64
    psf = _parity_psf_stack(1, (ny, nx), np.float32, gaussian=True)
    true_model = np.roll(np_make_scale(nx, ny, 2.0), 1, axis=1)[None].astype(np.float32)
    residual = _parity_dirty_from_model(psf, true_model)
    model = np.zeros_like(residual)
    mask = np.zeros((ny, nx), dtype=np.float32)
    mask[32, 32] = 1.0
    mtmfs.clean(
        residual,
        psf,
        model,
        mask=mask,
        scales=[0.0, 2.0],
        max_iter_per_cycle_updated=1,
        gain=0.1,
        mask_threshold=mask_threshold,
    )
    assert np.count_nonzero(model) == count
    assert np.unravel_index(np.argmax(model[0]), (ny, nx)) == peak


@pytest.mark.parametrize(
    "centre,count",
    [((3, 24), 1), ((60, 24), 1), ((32, 3), 1), ((32, 44), 1), ((32, 24), 45)],
)
def test_scale_components_avoid_image_border(centre, count):
    """A scale-4 source within 1.5*4 pixels of an edge is taken with the 0 scale."""
    ny, nx = 64, 48
    psf = _parity_psf_stack(1, (ny, nx), np.float32, gaussian=True)
    shift = (centre[0] - ny // 2, centre[1] - nx // 2)
    blob = np.roll(np_make_scale(nx, ny, 4.0), shift, axis=(0, 1))
    residual = _parity_dirty_from_model(psf, blob[None].astype(np.float32))
    model = np.zeros_like(residual)
    mtmfs.clean(
        residual,
        psf,
        model,
        scales=[0.0, 4.0],
        small_scale_bias=-1.0,
        max_iter_per_cycle_updated=1,
        gain=0.1,
    )
    assert np.count_nonzero(model) == count
    assert np.unravel_index(np.argmax(model[0]), (ny, nx)) == centre


def test_adaptive_gain_reports_divergence():
    """A PSF with a negative transfer function makes the residual grow."""
    psf = np.zeros((1, 32, 32), dtype=np.float32)
    psf[0, 16, 16] = 1.0
    psf[0, [15, 17, 16, 16], [16, 16, 15, 17]] = 0.9
    yy, xx = np.indices((32, 32))
    box = (abs(yy - 16) < 6) & (abs(xx - 16) < 6)
    residual = np.where((yy + xx) % 2 == 0, 1.0, -1.0) * box
    residual = np.ascontiguousarray(residual[None], dtype=np.float32)
    model = np.zeros_like(residual)
    result = mtmfs.clean(residual, psf, model, gain=0.0, max_iter_per_cycle_updated=200)
    assert result["stop_code"] == mtmfs.STOP_DIVERGED
    assert not result["converged"]
    assert result["iterations_performed"] == 4


def _negative_transfer_problem(dtype=np.float32):
    """The PSF and checkerboard of test_adaptive_gain_reports_divergence, with
    amplitudes spread by 20 percent so that no rounding decides a tie: every
    component makes the residual grow."""
    psf = np.zeros((1, 32, 32), dtype=dtype)
    psf[0, 16, 16] = 1.0
    psf[0, [15, 17, 16, 16], [16, 16, 15, 17]] = 0.9
    yy, xx = np.indices((32, 32))
    box = (abs(yy - 16) < 6) & (abs(xx - 16) < 6)
    amplitude = 1.0 + 0.2 * _lcg_noise(32 * 32, 7).reshape(32, 32).astype(np.float64)
    residual = np.where((yy + xx) % 2 == 0, 1.0, -1.0) * box * amplitude
    return np.ascontiguousarray(residual[None], dtype=dtype), psf


def test_divergence_test_is_off_by_default():
    residual, psf = _negative_transfer_problem()
    model = np.zeros_like(residual)
    result = mtmfs.clean(residual, psf, model, gain=0.1, max_iter_per_cycle_updated=200)
    # with a fixed gain nothing else stops the runaway
    assert result["stop_code"] == mtmfs.STOP_MAX_ITER
    assert result["iterations_performed"] == 200
    assert not result["diverged"]
    off_residual, _ = _negative_transfer_problem()
    off_model = np.zeros_like(off_residual)
    mtmfs.clean(
        off_residual,
        psf,
        off_model,
        gain=0.1,
        max_iter_per_cycle_updated=200,
        max_iter_divergence=-1,
    )
    np.testing.assert_array_equal(off_residual, residual)
    np.testing.assert_array_equal(off_model, model)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("gain", "iterations"), [(0.1, 4), (0.5, 2)])
def test_divergence_test_stops_a_fixed_gain_runaway(dtype, gain, iterations):
    """The divergence test shared with the other deconvolvers, with the factors
    deconvolve() derives from the gain (divergence_factors)."""
    residual, psf = _negative_transfer_problem(dtype)
    result = mtmfs.clean(
        residual,
        psf,
        np.zeros_like(residual),
        gain=gain,
        max_iter_per_cycle_updated=200,
        max_iter_divergence=1,
        divergence_rms_factor=1 + gain / 10,
        divergence_peak_factor=1 + gain,
    )
    assert result["stop_code"] == mtmfs.STOP_DIVERGED
    assert result["diverged"]
    assert not result["converged"]
    assert result["iterations_performed"] == iterations


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("max_iter_divergence", "iterations"), [(1, 4), (3, 6)])
def test_divergence_soft_limit_counts_consecutive_components(
    dtype, max_iter_divergence, iterations
):
    residual, psf = _negative_transfer_problem(dtype)
    result = mtmfs.clean(
        residual,
        psf,
        np.zeros_like(residual),
        gain=0.1,
        max_iter_per_cycle_updated=200,
        max_iter_divergence=max_iter_divergence,
        divergence_rms_factor=1.01,
        divergence_peak_factor=1e9,
    )
    assert result["stop_code"] == mtmfs.STOP_DIVERGED
    assert result["iterations_performed"] == iterations


def test_divergence_rms_is_taken_inside_the_mask():
    # one pixel of the runaway is selected: its RMS does not grow
    residual, psf = _negative_transfer_problem()
    mask = np.zeros((32, 32), dtype=np.float32)
    mask[16, 16] = 1.0
    result = mtmfs.clean(
        residual,
        psf,
        np.zeros_like(residual),
        mask=mask,
        gain=0.1,
        max_iter_per_cycle_updated=200,
        max_iter_divergence=1,
        divergence_rms_factor=1.01,
        divergence_peak_factor=1.1,
    )
    assert result["stop_code"] == mtmfs.STOP_MAX_ITER
    assert result["iterations_performed"] == 200


def test_divergence_at_the_first_check_places_nothing():
    residual, psf = _negative_transfer_problem()
    residual_in = residual.copy()
    model = np.zeros_like(residual)
    result = mtmfs.clean(
        residual,
        psf,
        model,
        gain=0.1,
        max_iter_per_cycle_updated=200,
        max_iter_divergence=1,
        divergence_peak_factor=0.5,
    )
    assert result["stop_code"] == mtmfs.STOP_DIVERGED
    assert result["iterations_performed"] == 0
    assert not model.any()
    np.testing.assert_array_equal(residual, residual_in)


@pytest.mark.parametrize("nterms", [1, 2])
def test_divergence_test_leaves_a_healthy_clean_unchanged(nterms):
    psf = _tclean_like_psf(nterms, 100, 100)
    true_model = np.zeros((nterms, 100, 100), dtype=np.float32)
    true_model[0, 50, 50] = 1.0
    if nterms == 2:
        true_model[1, 50, 50] = -0.5
    dirty = _dirty_from_model(psf, true_model)
    runs = []
    for kwargs in (
        {},
        {
            "max_iter_divergence": 1,
            "divergence_rms_factor": 1.01,
            "divergence_peak_factor": 1.1,
        },
    ):
        residual = dirty.copy()
        model = np.zeros_like(residual)
        result = mtmfs.clean(
            residual,
            psf,
            model,
            max_iter_per_cycle_updated=50,
            gain=0.1,
            threshold_per_cycle=1e-4,
            **kwargs,
        )
        runs.append((result, residual, model))
    (result, residual, model), (on, residual_on, model_on) = runs
    assert not on["diverged"]
    assert on["iterations_performed"] == result["iterations_performed"]
    np.testing.assert_array_equal(residual_on, residual)
    np.testing.assert_array_equal(model_on, model)


def test_divergence_test_does_not_stop_a_multiscale_clean():
    """Large-scale components change the residual inside the scale-0 mask
    without tripping the test."""
    psf = _tclean_like_psf(1, 200, 200)
    yy, xx = np.mgrid[0:200, 0:200]
    blob = 3.0 * np.exp(-((xx - 100) ** 2 + (yy - 100) ** 2) / (2.0 * 15.0**2))
    residual = _dirty_from_model(psf, np.ascontiguousarray(blob[None], np.float32))
    model = np.zeros_like(residual)
    for _cycle in range(3):
        result = mtmfs.clean(
            residual,
            psf,
            model,
            scales=[0, 20, 40, 100],
            small_scale_bias=0.9,
            max_iter_per_cycle_updated=100,
            gain=0.1,
            max_iter_divergence=1,
            divergence_rms_factor=1.01,
            divergence_peak_factor=1.1,
        )
        assert result["stop_code"] == mtmfs.STOP_MAX_ITER


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nterms", [1, 2, 3])
@pytest.mark.parametrize("first_sign", [-1, 1])
def test_mask_box_keeps_holes_and_separated_candidates(dtype, nterms, first_sign):
    """Search the mask box, including candidates outside the last update patch."""
    shape = (64, 64)
    psf = _parity_psf_stack(nterms, shape, dtype)
    sky = np.zeros((nterms, *shape), dtype=dtype)
    first, second = (8, 16), (48, 40)
    sky[0, *first] = first_sign * 2.0
    sky[0, *second] = -first_sign * 1.75
    residual = _parity_dirty_from_model(psf, sky)
    # Larger peaks in a hole and outside the box must never be selected.
    residual[0, 24, 32] = 100.0
    residual[0, 56, 56] = 200.0
    mask = np.zeros(shape, dtype=dtype)
    mask[first] = mask[second] = 1.0
    original = residual.copy()
    model = np.zeros_like(residual)

    result = mtmfs.clean(
        residual, psf, model, mask=mask, max_iter_per_cycle_updated=1, gain=1.0
    )
    assert result["iterations_performed"] == 1
    assert model[0, *first] == pytest.approx(first_sign * 2.0, abs=2e-5)
    assert np.count_nonzero(model[0]) == 1

    # Continue in a fresh call: the other island is still a candidate.
    result = mtmfs.clean(
        residual, psf, model, mask=mask, max_iter_per_cycle_updated=1, gain=1.0
    )
    assert result["iterations_performed"] == 1
    assert model[0, *second] == pytest.approx(-first_sign * 1.75, abs=2e-5)
    assert np.count_nonzero(model[0]) == 2
    np.testing.assert_allclose(
        residual, expected_residual(original, psf, model), atol=2e-5
    )

    # Both islands must also be found within one model update, after its
    # moving subtraction patch has been centred on the first island.
    residual = original.copy()
    together = np.zeros_like(residual)
    result = mtmfs.clean(
        residual, psf, together, mask=mask, max_iter_per_cycle_updated=2, gain=1.0
    )
    assert result["iterations_performed"] == 2
    np.testing.assert_allclose(together, model, atol=2e-5)


def test_large_scale_component_is_not_truncated():
    """psf_support grows with the largest scale so a component keeps its footprint."""
    ny = nx = 200
    psf = _parity_psf_stack(1, (ny, nx), np.float32, gaussian=True)
    kernel = np_make_scale(nx, ny, 60.0)
    residual = _parity_dirty_from_model(psf, kernel[None].astype(np.float32))
    model = np.zeros_like(residual)
    out = mtmfs.clean(
        residual, psf, model, scales=[0.0, 60.0], max_iter_per_cycle_updated=1, gain=0.1
    )
    assert out["psf_support"] == 200
    assert mtmfs.hessian(psf, scales=[0.0, 60.0])["psf_support"] == 200
    np.testing.assert_array_equal(model[0] != 0, kernel != 0)


@pytest.mark.parametrize("shape", [(40, 160), (160, 40)])
def test_rectangular_patch_keeps_long_axis_sidelobes(shape):
    """The in-loop update must not clamp both PSF axes to the short image axis."""
    ny, nx = shape
    cy, cx = ny // 2, nx // 2
    psf = np.zeros((1, ny, nx), dtype=np.float32)
    psf[0, cy, cx] = 1.0
    if nx > ny:
        psf[0, cy, cx + 30] = 0.5
    else:
        psf[0, cy + 30, cx] = 0.5
    residual = psf.copy()
    model = np.zeros_like(residual)

    out = mtmfs.clean(
        residual,
        psf,
        model,
        gain=1.0,
        threshold_per_cycle=1e-6,
        max_iter_per_cycle_updated=2,
    )

    assert out["iterations_performed"] == 1
    assert out["stop_code"] == mtmfs.STOP_THRESHOLD
    assert out["psf_support"] == 80
    assert model[0, cy, cx] == pytest.approx(1.0)
    assert np.count_nonzero(model) == 1
    np.testing.assert_allclose(residual, 0.0, atol=2e-7)


def test_clean_returns_hessians_of_effective_scales():
    nterms, nx, ny, scales = 2, 64, 64, [6.0, 0.0]
    psf = make_psf_stack(nterms, nx, ny)
    residual = make_dirty_stack(nterms, nx, ny)
    out = mtmfs.clean(
        residual,
        psf,
        np.zeros_like(residual),
        scales=scales,
        max_iter_per_cycle_updated=1,
    )
    ref = mtmfs.hessian(psf, scales=scales)
    np.testing.assert_array_equal(out["hessian"], ref["hessian"])
    np.testing.assert_array_equal(out["inverse_hessian"], ref["inverse_hessian"])
    np.testing.assert_array_equal(
        out["hessian_condition_number"], ref["hessian_condition_number"]
    )


def test_concurrent_calls_match_serial():
    from concurrent.futures import ThreadPoolExecutor

    psf = make_psf_stack(2, 64, 64)
    inputs = [make_dirty_stack(2, 64, 64, seed=s) for s in range(4)]

    def run(residual):
        residual = residual.copy()
        model = np.zeros_like(residual)
        mtmfs.clean(
            residual, psf, model, scales=[0.0, 4.0], max_iter_per_cycle_updated=20
        )
        return residual, model

    serial = [run(r) for r in inputs]
    with ThreadPoolExecutor(4) as ex:
        threaded = list(ex.map(run, inputs))
    for (r1, m1), (r2, m2) in zip(serial, threaded, strict=True):
        np.testing.assert_array_equal(r1, r2)
        np.testing.assert_array_equal(m1, m2)


def test_mtmfs_native_alignment_contract(unaligned_array):
    """Use external unaligned buffers in place and retain equivalent dtype support."""
    import numpy as np
    from astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs._mtmfs_ext import (
        clean as mtmfs,
    )

    r = np.zeros((16, 16))
    r[8, 8] = 1
    p = r.copy()
    model = r * 0
    kwargs = dict(
        residual=r[None], psf=p[None], model=model[None], max_iter_per_cycle_updated=1
    )
    reference = {
        k: v.copy() if isinstance(v, np.ndarray) else v for k, v in kwargs.items()
    }
    mtmfs(**reference)
    for key, value in kwargs.items():
        if not isinstance(value, np.ndarray) or value.dtype.alignment == 1:
            continue
        for offset in range(1, value.dtype.alignment):
            trial = {
                k: v.copy() if isinstance(v, np.ndarray) else v
                for k, v in kwargs.items()
            }
            trial[key] = unaligned_array(value, offset)
            mtmfs(**trial)
            for name, expected in reference.items():
                if isinstance(expected, np.ndarray):
                    np.testing.assert_array_equal(trial[name], expected)
            assert trial[key].base[0] == 0xA5
            assert trial[key].base[-1] == 0xA5


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_multiscale_mtmfs_updates_unaligned_strided_external_buffers(
    dtype, unaligned_array
):
    """Use real FFT inputs, multiple Taylor terms, and a padded residual view."""
    psf = make_psf_stack(2, 64, 64).astype(dtype)
    dirty = make_dirty_stack(2, 64, 64, seed=7).astype(dtype)
    mask = np.ones((64, 64), dtype=dtype)
    expected = dirty.copy()
    model = np.zeros_like(dirty)
    options = dict(
        scales=[0.0, 4.0],
        max_iter_per_cycle_updated=3,
        gain=0.1,
        record_iteration_history=True,
    )
    mtmfs.clean(expected, psf, model, mask, **options)
    backing = unaligned_array(np.full((2, 2, 64, 64), -99.0, dtype=dtype))
    residual = backing[:, 0]
    residual[:] = dirty
    actual_model = unaligned_array(np.zeros_like(dirty))
    actual_psf = unaligned_array(psf)
    actual_mask = unaligned_array(mask)
    mtmfs.clean(residual, actual_psf, actual_model, actual_mask, **options)
    np.testing.assert_array_equal(residual, expected)
    np.testing.assert_array_equal(actual_model, model)
    np.testing.assert_array_equal(actual_psf, psf)
    np.testing.assert_array_equal(backing[:, 1], -99.0)
    assert backing.base[0] == backing.base[-1] == 0xA5


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(101, 97), (257, 263)])
def test_clean_identical_for_every_thread_count(dtype, shape):
    """2, 3 and 7 threads, 512 (more than the lines of any transform) and the
    counts below 1 give the residual, the model and every returned value of one
    thread, bit for bit. (101, 97) takes Bluestein's algorithm along y and a
    prime-length pass along x, and (257, 263) Bluestein's along both axes; the
    second is large enough for both passes of every transform to run on several
    threads for a count of 2 or more. The Hessians are those of hessian, which
    runs one thread."""
    ny, nx = shape
    psf = make_psf_stack(2, nx, ny, dtype)
    yy, xx = np.mgrid[0:ny, 0:nx]
    blob = np.exp(-((yy - ny // 2) ** 2 + (xx - nx // 2 + 2) ** 2) / (2 * 5.0**2))
    dirty = _dirty_from_model(psf, np.stack([blob, 0.2 * blob]).astype(dtype))
    mask = np.zeros((ny, nx), dtype=dtype)
    mask[8 : ny - 8, 8 : nx - 8] = 1.0
    options = dict(
        scales=[0.0, 4.0, 8.0],
        max_iter_per_cycle_updated=60,
        gain=0.2,
        threshold_per_cycle=1e-5,
        record_iteration_history=True,
    )

    def run(threads):
        residual, model = dirty.copy(), np.zeros_like(dirty)
        out = mtmfs.clean(
            residual, psf, model, mask, processing_function_threads=threads, **options
        )
        return residual, model, out

    residual_1, model_1, out_1 = run(1)
    assert out_1["n_point_components"] > 0 and out_1["n_scale_components"] > 0
    for threads in (2, 3, 7, 512, 0, -1):
        residual, model, out = run(threads)
        np.testing.assert_array_equal(residual, residual_1)
        np.testing.assert_array_equal(model, model_1)
        assert out.keys() == out_1.keys()
        for key, value in out_1.items():
            np.testing.assert_array_equal(out[key], value, err_msg=key)
    reference = mtmfs.hessian(psf, scales=options["scales"])
    for key in ("hessian", "inverse_hessian", "hessian_condition_number"):
        np.testing.assert_array_equal(out_1[key], reference[key], err_msg=key)


def test_clean_starts_fft_threads_only_for_a_count_above_one():
    """In a new process, clean starts pocketfft's threads only for a count
    above 1: the count reaches pocketfft, and a count below 1 runs one
    thread."""
    pytest.importorskip("psutil")
    code = (
        "import numpy as np, psutil\n"
        "from astroviper.processing_functions.imaging.model_update.deconvolvers import mtmfs\n"
        "yy, xx = np.mgrid[0:256, 0:256]\n"
        "psf = np.exp(-((xx - 128) ** 2 + (yy - 128) ** 2) / 8.0)[None]\n"
        "process = psutil.Process()\n"
        "start = process.num_threads()\n"
        "for threads in (1, 0, -1, 2):\n"
        "    residual = 0.5 * np.roll(psf, (3, -2), axis=(1, 2))\n"
        "    mtmfs.clean(residual, psf, np.zeros_like(residual),\n"
        "                max_iter_per_cycle_updated=2, processing_function_threads=threads)\n"
        "    print(process.num_threads() - start)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr
    new_threads = [int(line) for line in result.stdout.split()]
    assert new_threads[:3] == [0, 0, 0]
    assert new_threads[3] > 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mask_threshold", [0.0, 0.9])
def test_a_bool_mask_is_the_mask_of_zeros_and_ones(dtype, mask_threshold):
    """A mask off the image's centre, whose searches keep only its box, as bool and
    as values of the image's type: the same bits of the residual, the model and
    every returned value, with the convolved mask as a weight and as a threshold."""
    ny, nx = 90, 76
    psf = make_psf_stack(2, nx, ny, dtype)
    yy, xx = np.mgrid[0:ny, 0:nx]
    blob = np.exp(-((yy - 30) ** 2 + (xx - 50) ** 2) / (2 * 3.0**2))
    dirty = _dirty_from_model(psf, np.stack([blob, -0.4 * blob]).astype(dtype))
    mask = np.zeros((ny, nx), dtype=bool)
    mask[18:44, 37:66] = True
    mask[25:28, 40:43] = False
    results = []
    for given in (mask, mask.astype(dtype)):
        residual, model = dirty.copy(), np.zeros_like(dirty)
        out = mtmfs.clean(
            residual,
            psf,
            model,
            given,
            scales=[0.0, 3.0, 6.0],
            max_iter_per_cycle_updated=40,
            gain=0.2,
            mask_threshold=mask_threshold,
            record_iteration_history=True,
        )
        results.append((residual, model, *(out[key] for key in sorted(out))))
    assert out["n_scale_components"] > 0
    for of_bool, of_values in zip(*results, strict=True):
        np.testing.assert_array_equal(of_bool, of_values)


def _band_psf(nterms, shape, width=1.0):
    """``sum_j x_j^k B_j``: the point spread functions ``B_j`` of five channels at ``x_j``."""
    ny, nx = shape
    uv = np.random.default_rng(3).normal(scale=0.12 / width, size=(40, 2))
    y, x = np.arange(ny) - ny // 2, np.arange(nx) - nx // 2
    psf = np.zeros((2 * nterms - 1, ny, nx))
    for variable in np.linspace(-0.3, 0.35, 5):
        u, v = 2 * np.pi * (1 + variable) * uv.T
        point = np.cos(u[:, None, None] * y[:, None] + v[:, None, None] * x).mean(0)
        psf += variable ** np.arange(2 * nterms - 1)[:, None, None] * point / 5
    return psf


def _subtract_one_by_one(residual, psf, model):
    """The residual after the components of ``model``, without a transform."""
    nterms, ny, nx = residual.shape
    residual = residual.astype(float)
    for q, row, column in np.argwhere(model):
        # The pixels of the image that the PSF at the component covers.
        rows = np.arange(max(row - ny // 2, 0), min(row - ny // 2 + ny, ny))
        columns = np.arange(max(column - nx // 2, 0), min(column - nx // 2 + nx, nx))
        in_psf = np.ix_(rows - row + ny // 2, columns - column + nx // 2)
        for t in range(nterms):
            residual[t][np.ix_(rows, columns)] -= (
                model[q, row, column] * psf[t + q][in_psf]
            )
    return residual


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nterms", [1, 3])
@pytest.mark.parametrize("shape", [(41, 50), (64, 45)])
def test_a_component_does_not_change_the_opposite_edge(shape, nterms, dtype):
    """Sources a few pixels from the four edges, and a PSF with side lobes everywhere."""
    ny, nx = shape
    psf = _band_psf(nterms, shape)
    sky = np.zeros((nterms, *shape))
    sky[:, 3, nx // 3] = [1.0, -0.6, 0.2][:nterms]
    sky[:, ny - 4, nx // 2 + 5] = [0.5, 0.3, 0.1][:nterms]
    sky[:, ny // 2, nx - 3] = [0.3, 0.1, 0.1][:nterms]
    sky[:, ny // 3, 2] = [0.4, 0.1, -0.1][:nterms]
    dirty = _subtract_one_by_one(np.zeros(sky.shape), psf, -sky).astype(dtype)
    psf = psf.astype(dtype)
    runs = []
    for update_residual in (True, False):
        residual, model = dirty.copy(), np.zeros_like(dirty)
        result = mtmfs.clean(
            residual,
            psf,
            model,
            gain=0.2,
            max_iter_per_cycle_updated=60,
            record_iteration_history=True,
            update_residual=update_residual,
        )
        runs.append((residual, model, result))
    (residual, model, result), (same, model_too, result_too) = runs
    assert result["iterations_performed"] == 60
    expected = _subtract_one_by_one(dirty, psf.astype(float), model)
    tolerance = 100 * np.finfo(dtype).eps
    np.testing.assert_allclose(residual, expected, rtol=0, atol=tolerance)
    assert result["peak_residual"] == pytest.approx(np.abs(residual[0]).max())
    # The option leaves out the subtraction at the end and nothing else.
    np.testing.assert_array_equal(same, dirty)
    np.testing.assert_array_equal(model, model_too)
    assert result_too.pop("peak_residual") == pytest.approx(np.abs(dirty[0]).max())
    del result["peak_residual"]
    np.testing.assert_equal(result, result_too)


def _np_clean(
    residual,
    psf,
    mask,
    scales,
    gain,
    threshold,
    max_iter,
    *,
    all_terms=True,
    mask_threshold=0.9,
    small_scale_bias=0.0,
):
    """The clean on whole images, without FFTs in place and without running sums."""
    nterms, ny, nx = residual.shape
    images = [np_make_scale(nx, ny, scale) for scale in scales]
    weights = []
    for scale, image in zip(scales, images, strict=True):
        weight = np.ones((ny, nx))
        if mask is not None:
            weight = np_convolve_centered(mask, image)
            if mask_threshold > 0:
                weight = weight > 0.1
        if scale > 0:
            border = int(1.5 * scale)
            edge = np.zeros((ny, nx), dtype=bool)
            edge[border + 1 : ny - border - 1, border + 1 : nx - border - 1] = True
            weight = weight * edge
        weights.append(weight)
    smooth = [
        np.stack([np_convolve_centered(plane, image) for plane in residual])
        for image in images
    ]
    response = [
        [
            np.stack([np_convolve_centered(np_convolve_centered(q, a), b) for q in psf])
            for b in images
        ]
        for a in images
    ]
    order = np.add.outer(np.arange(nterms), np.arange(nterms))
    inverse = [
        np.linalg.inv(response[s][s][:, ny // 2, nx // 2][order])
        for s in range(len(scales))
    ]
    bias = 1 - small_scale_bias * np.array(scales) / max(scales[-1], 1)
    # Half of the pixels around a component that it changes: 20 beams of 4 pixels and the
    # largest scale, or a PSF at its place.
    half_l, half_m = (min(int(20 * np.hypot(4, scales[-1])), n) // 2 for n in (ny, nx))
    model = np.zeros_like(residual)
    record, best = [], []
    # Without a fixed gain it grows while the best score falls.
    gain_now = gain if gain > 0 else 0.5
    while True:
        solution = [
            np.einsum("tq,qlm->tlm", inverse[s], smooth[s]) for s in range(len(scales))
        ]
        score = [
            np.sum(solution[s] * smooth[s], axis=0) * weights[s]
            for s in range(len(scales))
        ]
        if all_terms:
            peak, squares = np.sqrt(score[0].max()), score[0]
        else:
            of_peak = response[0][0][0, ny // 2, nx // 2]
            tested = smooth[0][0] * weights[0] / of_peak
            peak, squares = tested.flat[np.abs(tested).argmax()], tested**2
        if record:
            record[-1]["rms"] = np.sqrt(squares.sum() / np.count_nonzero(weights[0]))
            record[-1]["peak_after"] = peak
        if len(best) > 2 and gain <= 0:
            gain_now = min(0.6, gain_now * (1.5 if best[-1] < best[-2] else 1 / 1.5))
        if abs(peak) < threshold or len(record) == max_iter:
            return model, record
        s = int(np.argmax([values.max() for values in score] * bias))
        best.append(score[s].max() * bias[s])
        row, column = np.unravel_index(score[s].argmax(), (ny, nx))
        flux = gain_now * solution[s][:, row, column]
        record.append({"peak": peak, "l": row, "m": column, "scale": scales[s]})
        # A component changes the part of the image that a PSF at its place covers.
        rows = np.arange(max(row - half_l, 0), min(row + half_l, ny))
        columns = np.arange(max(column - half_m, 0), min(column + half_m, nx))
        there = np.ix_(rows, columns)
        in_psf = np.ix_(rows - row + ny // 2, columns - column + nx // 2)
        record[-1]["flux"] = flux[0] * images[s][in_psf].sum()
        for t in range(nterms):
            model[t][there] += flux[t] * images[s][in_psf]
            for other in range(len(scales)):
                for q in range(nterms):
                    smooth[other][t][there] -= (
                        flux[q] * response[other][s][t + q][in_psf]
                    )


@pytest.mark.parametrize(
    "max_iter, stop_code", [(60, mtmfs.STOP_THRESHOLD), (10, mtmfs.STOP_MAX_ITER)]
)
@pytest.mark.parametrize("scales", [[0.0], [0.0, 3.0, 6.0]])
@pytest.mark.parametrize("nterms", [1, 2, 3, 4])
def test_all_terms_stops_at_the_size_of_the_residual(
    nterms, scales, max_iter, stop_code
):
    """A source, one whose Taylor term 0 has no residual, and a wide one, in two boxes. One
    between the boxes is not cleaned, and its residual does not count."""
    psf = _band_psf(nterms, (48, 40))
    y, x = np.mgrid[:48, :40]
    sky = np.zeros((nterms, 48, 40))
    sky[:, 14, 12] = [1.0, -0.7, 0.4, 0.3][:nterms]
    sky[:, 31, 27] = [0.0, 1.2, 0.0, 0.5][:nterms]
    sky[0] += 0.05 * np.exp(-((y - 30) ** 2 + (x - 12) ** 2) / 8)
    sky[0, 23, 34] = 0.8
    mask = np.zeros((48, 40))
    mask[8:20, 5:36] = mask[26:42, 5:36] = 1.0
    dirty = _dirty_from_model(psf, sky)
    controls = dict(gain=0.2, threshold=0.2)
    expected, record = _np_clean(
        dirty, psf, mask, scales, max_iter=max_iter, **controls
    )
    runs = []
    for threads in (1, 3):
        residual, model = dirty.copy(), np.zeros_like(dirty)
        result = mtmfs.clean(
            residual,
            psf,
            model,
            mask,
            scales=scales,
            gain=controls["gain"],
            threshold_per_cycle=controls["threshold"],
            max_iter_per_cycle_updated=max_iter,
            record_iteration_history=True,
            processing_function_threads=threads,
            all_terms=True,
        )
        runs.append((residual, model, result))
    for one, three in zip(runs[0][:2], runs[1][:2], strict=True):
        np.testing.assert_array_equal(one, three)
    assert result["stop_code"] == stop_code
    assert result["iterations_performed"] == len(record) >= 10
    for name, field in (
        ("l", "iteration_component_l"),
        ("m", "iteration_component_m"),
        ("scale", "iteration_component_scale"),
        ("peak", "iteration_peak_residual"),
        ("rms", "iteration_residual_rms"),
    ):
        np.testing.assert_allclose(
            result[field], [entry[name] for entry in record], rtol=1e-9
        )
    np.testing.assert_allclose(model, expected, rtol=0, atol=1e-10)
    hessian = psf[np.add.outer(np.arange(nterms), np.arange(nterms)), 24, 20]
    size = np.einsum("tlm,tq,qlm->lm", residual, np.linalg.inv(hessian), residual)
    np.testing.assert_allclose(
        result["peak_residual"], np.sqrt((size * mask).max()), rtol=1e-9
    )


def _mask(name, shape):
    """The mask ``[l, m]`` of this name, or ``None``."""
    mask = np.zeros(shape, dtype=bool)
    if name == "pixels":
        mask[[0, 9, 10, 26, -1], [0, 31, 29, 14, -1]] = True
    elif name == "gaps":
        mask[5:-7] = np.arange(shape[1]) % 11 < 7
        mask[17] = False
        mask[20, 1::2] = True
    elif name == "edge":
        mask[:2] = mask[:, -3:] = True
    return None if name == "absent" else mask


def _noise(nterms, shape, dtype, seed=7):
    """A residual with peaks of several widths, no two of which are equal, and a PSF."""
    noise = np.random.default_rng(seed).normal(size=(2, nterms, *shape))
    wide = np_make_scale(*shape[::-1], 5.0)
    residual = noise[0] + 30 * np.array(
        [np_convolve_centered(n, wide) for n in noise[1]]
    )
    return residual.astype(dtype), _band_psf(nterms, shape).astype(dtype)


def _clean(residual, psf, mask, options, threads=1):
    """The model and what ``clean`` returns, with the record of the components."""
    model = np.zeros_like(residual)
    results = mtmfs.clean(
        residual,
        psf,
        model,
        mask,
        record_iteration_history=True,
        processing_function_threads=threads,
        update_residual=False,
        **options,
    )
    return model, results


def _assert_same_bits(run, other):
    np.testing.assert_array_equal(other[0], run[0])
    np.testing.assert_equal(other[1], run[1])


def _plain_clean(residual, psf, mask, options, **others):
    """What :func:`_np_clean` finds with the options of ``clean``."""
    names = {
        "threshold_per_cycle": "threshold",
        "max_iter_per_cycle_updated": "max_iter",
    }
    options = {"all_terms": False} | options | others
    options = {names.get(name, name): value for name, value in options.items()}
    return _np_clean(residual.astype(float), psf.astype(float), mask, **options)


def _assert_is_the_plain_clean(run, plain, options, has_rms=True):
    (model, results), (expected, record) = run, plain
    is_at_threshold = (
        not record or abs(record[-1]["peak_after"]) < options["threshold_per_cycle"]
    )
    assert results["stop_code"] == (
        mtmfs.STOP_THRESHOLD if is_at_threshold else mtmfs.STOP_MAX_ITER
    )
    assert results["iterations_performed"] == len(record)
    tolerance = 1e-9 if model.dtype == np.float64 else 2e-3
    for name, field in (
        ("l", "iteration_component_l"),
        ("m", "iteration_component_m"),
        ("scale", "iteration_component_scale"),
        ("peak", "iteration_peak_residual"),
        ("flux", "iteration_component_flux"),
        ("rms", "iteration_residual_rms"),
    ):
        if name != "rms" or has_rms:
            wanted = [component[name] for component in record]
            np.testing.assert_allclose(results[field], wanted, tolerance, err_msg=name)
    largest = np.abs(expected).max()
    np.testing.assert_allclose(model, expected, rtol=0, atol=tolerance * largest)


@pytest.mark.parametrize("mask_name", ["pixels", "gaps", "edge", "empty", "absent"])
@pytest.mark.parametrize(
    "nterms, dtype, options, level",
    [
        (1, np.float32, {}, 0.6),
        (1, np.float64, {"all_terms": True, "gain": 0.0}, 0.5),
        (3, np.float32, {"all_terms": True}, 0.6),
        (3, np.float64, {"gain": -1.0, "small_scale_bias": 0.6}, 0.01),
        (3, np.float64, {"all_terms": True, "mask_threshold": 0.0}, 0.01),
        (4, np.float32, {"mask_threshold": 0.0}, 0.01),
        (4, np.float64, {"all_terms": True, "small_scale_bias": -0.4}, 0.6),
    ],
)
def test_the_components_are_those_of_a_plain_clean(
    mask_name, nterms, dtype, options, level
):
    """The kernel works only on the pixels at which a component may be found. Its mask is of
    bools, or of values that are weights. The clean stops at this part of its first peak."""
    shape = (38, 51)
    residual, psf = _noise(nterms, shape, dtype)
    mask = _mask(mask_name, shape)
    is_weight = options.get("mask_threshold") == 0.0 and mask is not None
    if is_weight:
        mask = mask * np.random.default_rng(8).uniform(0.3, 1.0, shape).astype(dtype)
        if mask_name == "edge":
            mask[mask == 0] = 0.01
    scales = [0.0, 2.0, 5.0]
    options = {
        "scales": scales,
        "gain": 0.2,
        "threshold_per_cycle": 1e-3,
        "max_iter_per_cycle_updated": 40,
        **options,
    }
    _, first = _plain_clean(residual, psf, mask, options, max_iter=1)
    assert len(first) == (mask_name != "empty")
    if first:
        options["threshold_per_cycle"] = level * abs(first[0]["peak"])
    plain = _plain_clean(residual, psf, mask, options)
    run = _clean(residual, psf, mask, options)
    # Rounding decides whether a pixel far from the pixels of the mask has a weight, too.
    has_rms = not is_weight or mask.all()
    _assert_is_the_plain_clean(run, plain, options, has_rms)
    prepared = mtmfs.prepare_psf(psf, scales)
    for threads in (1, 2, 5):
        _assert_same_bits(run, _clean(residual, psf, mask, options, threads))
        _assert_same_bits(run, _clean(residual, prepared, mask, options, threads))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_several_threads_update_a_large_mask(dtype):
    """Each of five threads has some thousand pixels of the searches."""
    shape = (170, 131)
    images = (*_noise(3, shape, dtype), _mask("gaps", shape))
    options = {
        "scales": [0.0, 2.0, 5.0],
        "gain": 0.2,
        "threshold_per_cycle": 0.1,
        "max_iter_per_cycle_updated": 25,
        "all_terms": True,
    }
    run = _clean(*images, options)
    _assert_is_the_plain_clean(run, _plain_clean(*images, options), options)
    for threads in (2, 5):
        _assert_same_bits(run, _clean(*images, options, threads))


def test_a_prepared_psf_serves_several_cleans():
    """One PSF after the other, and each for cleans at the same time. A PSF gets the memory of
    the one before it, also where the images are others. The array is not needed any more."""
    from concurrent.futures import ThreadPoolExecutor

    options = {"scales": [0.0, 3.0, 6.0], "max_iter_per_cycle_updated": 30}
    prepared = None
    for nterms, dtype, shape, width in [
        (3, np.float32, (38, 51), 1.0),
        (3, np.float32, (38, 51), 1.4),
        (2, np.float32, (38, 51), 1.0),
        (2, np.float64, (33, 40), 1.0),
        (2, np.float64, (33, 40), 1.4),
    ]:
        psf = _band_psf(nterms, shape, width).astype(dtype)
        before = psf.copy()
        prepared = mtmfs.prepare_psf(before, options["scales"], 2, prepared)
        before[:] = np.nan
        masks = [_mask(name, shape) for name in ("pixels", "gaps", "absent")]
        residuals = [_noise(nterms, shape, dtype, seed)[0] for seed in range(3)]
        runs = [_clean(residuals[k], psf, masks[k], options) for k in range(3)]
        assert all(results["n_scale_components"] for _, results in runs)
        with ThreadPoolExecutor(3) as pool:
            again = [
                pool.submit(_clean, residuals[k], prepared, masks[k], options)
                for k in range(3)
            ]
        for run, other in zip(runs, again, strict=True):
            _assert_same_bits(run, other.result())


def test_a_prepared_psf_that_does_not_fit_is_refused():
    psf = _band_psf(2, (38, 51))
    prepared = mtmfs.prepare_psf(psf, [0.0, 3.0])
    residual = np.random.default_rng(7).normal(size=(2, 38, 51))

    def clean(given, message, residual=residual, error=ValueError, **options):
        options = {"scales": [0.0, 3.0], "update_residual": False} | options
        before, model = residual.copy(), np.zeros_like(residual)
        with pytest.raises(error, match=message):
            mtmfs.clean(residual, given, model, **options)
        np.testing.assert_array_equal(residual, before)
        assert not model.any()

    clean(prepared, "update of the residual needs the psf", update_residual=True)
    clean(prepared, "other images or scales", scales=[0.0, 4.0])
    clean(prepared, "other images or scales", residual[:, :36].copy())
    clean(prepared, "other images or scales", residual[:1].copy())
    clean(prepared, "another dtype", residual.astype(np.float32))
    clean(psf.tolist(), "psf must be", error=TypeError)
    with pytest.raises(ValueError, match="psf must be finite"):
        mtmfs.prepare_psf(np.full_like(psf, np.nan), [0.0, 3.0], earlier=prepared)
    clean(prepared, "given to prepare_psf as earlier")


@pytest.mark.parametrize("max_iter", [0, 50])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_all_terms_below_the_level_changes_nothing(dtype, max_iter):
    psf = _band_psf(3, (32, 32)).astype(dtype)
    sky = np.zeros((3, 32, 32), dtype)
    sky[1, 12, 20] = 1.0
    dirty = _dirty_from_model(psf, sky)
    size = float(np.sqrt(psf[2, 16, 16]))
    for level, codes in (
        (1.001 * size, {0: mtmfs.STOP_THRESHOLD, 50: mtmfs.STOP_THRESHOLD}),
        (0.999 * size, {0: mtmfs.STOP_NONE, 50: mtmfs.STOP_THRESHOLD}),
    ):
        residual, model = dirty.copy(), np.zeros_like(dirty)
        result = mtmfs.clean(
            residual,
            psf,
            model,
            threshold_per_cycle=level,
            max_iter_per_cycle_updated=max_iter,
            all_terms=True,
        )
        assert result["stop_code"] == codes[max_iter]
        assert (result["iterations_performed"] > 0) == (max_iter > 0 and level < size)
        if not result["iterations_performed"]:
            np.testing.assert_array_equal(residual, dirty)
            assert not model.any()
            np.testing.assert_allclose(result["peak_residual"], size, rtol=1e-5)


def test_all_terms_tests_the_size_for_divergence():
    """A loop gain that is too large for a PSF that is not that of the residual."""
    psf = _band_psf(2, (32, 32))
    sky = np.zeros((2, 32, 32))
    sky[1, 16, 16] = 1.0
    residual = _dirty_from_model(psf, sky)
    # The clean subtracts with the other sign, and the peak of term 0 stays below its start.
    psf[1:] *= 0.25
    result = mtmfs.clean(
        residual,
        psf,
        np.zeros_like(residual),
        gain=0.9,
        max_iter_per_cycle_updated=100,
        max_iter_divergence=1,
        divergence_rms_factor=1.1,
        divergence_peak_factor=1.1,
        record_iteration_history=True,
        all_terms=True,
    )
    assert result["stop_code"] == mtmfs.STOP_DIVERGED
    sizes = result["iteration_peak_residual"]
    assert result["iterations_performed"] == len(sizes) < 20


@pytest.mark.parametrize("scales, n_l", [([0.0], 24), ([0.0, 3.0, 5.0], 150)])
def test_a_part_of_an_image_in_a_window_of_its_own(scales, n_l):
    """The components are those of a clean of the whole image. The first mask is as long as the
    distance of a side lobe, and the second one is longer than the patch that an iteration
    changes. Extended sources lie at both ends of it."""
    # The part, and an image with 100 pixels more on each side.
    n_box, around = np.array([n_l, 7]), 100
    shape = n_box + 2 * around
    l, m = np.indices(shape) - shape[:, None, None] // 2  # noqa: E741
    psf = np.exp(-(l**2 + m**2) / 4.0)
    for side in (1, -1):
        psf += 0.2 * np.exp(-((l - side * 20) ** 2 + (m - side * 3) ** 2) / 4.0)
    sky, rng = np.zeros((1, *shape)), np.random.default_rng(1)
    for row, flux in ((around + 1, 1.0), (around + n_l - 3, 0.77)):
        # No two places are alike: rounding would decide between them.
        sky[0, row - 3 : row + 4, around : around + 7] = rng.uniform(0.0, 0.05, (7, 7))
        sky[0, row, around + 3] += flux
    dirty = _dirty_from_model(psf[None], sky)

    params = {"scales": scales, "gain": 0.2}
    size = DeconvolverMtmfs.window_size(n_box, params)
    assert np.all(size < n_box + around)
    runs = []
    for n_pixel in (shape, size):
        # The pixels of the image and of the PSF that the window has.
        first = around - (n_pixel - n_box) // 2
        window = tuple(map(slice, first, first + n_pixel))
        center = shape // 2 - n_pixel // 2
        of_window = tuple(map(slice, center, center + n_pixel))
        mask = np.zeros(shape, dtype=bool)
        mask[around : around + n_l, around : around + 7] = True
        model = np.zeros((1, *n_pixel))
        results = DeconvolverMtmfs.clean_plane(
            dirty[(0, *window)][None].copy(),
            psf[of_window][None].copy(),
            model,
            mask[window].copy(),
            200,
            0.05,
            params,
        )
        of_image = np.zeros(shape)
        of_image[window] = model[0]
        runs.append((results["iterations_performed"], of_image))
    (n_iter, model), (n_iter_of_window, model_of_window) = runs
    assert n_iter == n_iter_of_window > 10
    np.testing.assert_allclose(model_of_window, model, rtol=0, atol=1e-9)
    # A scale puts flux on the pixels around the mask, too.
    assert model[:around].any() == (len(scales) > 1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("threads", [1, 3])
def test_equal_scores_choose_the_first_pixel_and_scale(dtype, threads):
    """All blocks have the same peak and both scales have the kernel of a point."""
    residual = np.ones((1, 64, 64), dtype=dtype)
    psf = np.zeros_like(residual)
    psf[0, 32, 32] = 1
    mask = np.zeros((64, 64), bool)
    mask[5:, 7:] = True
    options = dict(
        scales=[0.0, 0.4],
        small_scale_bias=0.0,
        gain=0.5,
        threshold_per_cycle=0.0,
        max_iter_per_cycle_updated=1,
    )
    _, results = _clean(residual, psf, mask, options, threads)
    for key, value in (("l", 5), ("m", 7), ("scale", 0)):
        np.testing.assert_array_equal(results[f"iteration_component_{key}"], [value])


def test_a_prepared_psf_with_new_zero_rows():
    """Reuse a buffer after moving the PSF to rows that were previously zero."""
    shape = (80, 94)
    options = {"scales": [0.0, 3.0], "max_iter_per_cycle_updated": 9}
    psf = _band_psf(2, shape)
    psf[:, :19] = psf[:, -19:] = 0
    residual, mask = _noise(2, shape, np.float64)[0], _mask("pixels", shape)
    prepared = mtmfs.prepare_psf(psf, options["scales"])
    _clean(residual, prepared, mask, options)
    shifted = np.roll(psf, 7, axis=1)
    prepared = mtmfs.prepare_psf(shifted, options["scales"], earlier=prepared)
    _assert_same_bits(
        _clean(residual, shifted, mask, options),
        _clean(residual, prepared, mask, options),
    )
