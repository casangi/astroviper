"""The numba fast path of ``kring_snr`` must reproduce the scipy reference.

The reference is the original implementation: ``scipy.special.ive`` through
``kring_f`` and a ``root_scalar`` bisection. The fast path
(``kring_snr_jit``) replaces the Bessel functions with the Abramowitz &
Stegun polynomial fits and the root finder with a safeguarded Newton
iteration using the analytic derivative, so agreement is to a few 1e-5
relative, far below anything an SNR threshold can feel.
"""

import numpy as np
import pytest
from scipy.optimize import root_scalar

from astroviper.node_tasks.calibration import fringefit_tasks, kring_snr_jit
from astroviper.node_tasks.calibration.fringefit_tasks import kring_f, kring_snr

needs_numba = pytest.mark.skipif(
    not kring_snr_jit._HAVE_NUMBA, reason="numba not installed"
)


def reference_kring_snr(peak, n, sumw_, sumww_):
    """The original scipy implementation, kept here as the reference."""
    if n == 0:
        return 0.0
    ave_w = sumw_ / n
    ave_w_sq = sumww_ / n
    X = peak / n
    lhs = float((X**2 * n - ave_w_sq) / (ave_w**2 * (n - 1)))
    upper_k = 2
    while kring_f(upper_k, lhs) <= 0:
        upper_k *= 2
    try:
        res = root_scalar(kring_f, args=(lhs,), bracket=(0, upper_k), method="bisect")
        return np.sqrt(n) * res.root
    except Exception:
        return 0.0


@needs_numba
def test_fast_path_matches_scipy_reference(monkeypatch):
    monkeypatch.setattr(fringefit_tasks, "_USE_JIT", True)
    rng = np.random.default_rng(seed=314159)
    for _ in range(300):
        n = int(rng.integers(2, 20000))
        ave_w = float(rng.uniform(0.01, 100.0))
        sumw_ = ave_w * n
        sumww_ = (ave_w**2) * n * float(rng.uniform(1.0, 3.0))
        # from barely coherent to a strong detection
        peak = float(rng.uniform(0.0, 1.0)) * sumw_
        expected = reference_kring_snr(peak, n, sumw_, sumww_)
        got = kring_snr(peak, n, sumw_, sumww_)
        if expected == 0.0:
            assert got == pytest.approx(0.0, abs=1e-6)
        else:
            assert got == pytest.approx(expected, rel=1e-4), (peak, n, sumw_, sumww_)


def test_scipy_fallback_matches_reference(monkeypatch):
    """The default kring_snr runs the scipy Newton iteration: exact
    Bessels on both sides, so it matches the bisection reference to the
    root-finder tolerance."""
    monkeypatch.setattr(fringefit_tasks, "_USE_JIT", False)
    rng = np.random.default_rng(seed=271828)
    for _ in range(100):
        n = int(rng.integers(2, 20000))
        ave_w = float(rng.uniform(0.01, 100.0))
        sumw_ = ave_w * n
        sumww_ = (ave_w**2) * n * float(rng.uniform(1.0, 3.0))
        peak = float(rng.uniform(0.0, 1.0)) * sumw_
        expected = reference_kring_snr(peak, n, sumw_, sumww_)
        got = kring_snr(peak, n, sumw_, sumww_)
        if expected == 0.0:
            assert got == pytest.approx(0.0, abs=1e-6)
        else:
            assert got == pytest.approx(expected, rel=1e-8), (peak, n, sumw_, sumww_)


def test_scipy_fallback_edge_cases(monkeypatch):
    monkeypatch.setattr(fringefit_tasks, "_USE_JIT", False)
    assert kring_snr(0.0, 0, 0.0, 0.0) == 0.0
    # one sample: the old bisection fallback looped forever here
    assert kring_snr(1.0, 1, 1.0, 1.0) == 0.0
    # pure noise (lhs <= 0) and exact coherence (lhs >= 1): no root
    assert kring_snr(0.0, 100, 100.0, 100.0) == 0.0
    assert kring_snr(100.0, 100, 100.0, 100.0) == 0.0


@needs_numba
def test_newton_derivative_matches_finite_differences():
    """f'(k) = G * (i0e - i1e) * sqrt(pi/2), from dS/dgamma = -i1e/gamma.

    The identity is exact for the true Bessel functions; through the
    polynomial fits the difference i0e - i1e cancels catastrophically at
    large gamma (~4e-4 relative at k = 50), which Newton shrugs off."""
    h = 1e-6
    for k in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0):
        _, df = kring_snr_jit._kring_fdf(k, 0.5)
        f_plus, _ = kring_snr_jit._kring_fdf(k + h, 0.5)
        f_minus, _ = kring_snr_jit._kring_fdf(k - h, 0.5)
        numeric = (f_plus - f_minus) / (2 * h)
        assert df == pytest.approx(numeric, rel=1e-2), k


@needs_numba
def test_newton_root_solves_kring_f():
    """The root returned for lhs must satisfy the scipy kring_f to ~1e-5."""
    for lhs in (1e-6, 0.01, 0.1, 0.5, 0.9, 0.99, 0.9999, 1 - 1e-9):
        k = kring_snr_jit._kring_root(lhs)
        assert kring_f(k, lhs) == pytest.approx(0.0, abs=2e-5 * max(lhs, 1e-3)), lhs


@needs_numba
def test_edge_cases(monkeypatch):
    monkeypatch.setattr(fringefit_tasks, "_USE_JIT", True)
    assert kring_snr(0.0, 0, 0.0, 0.0) == 0.0
    # one sample: no SNR (the scipy path loops forever here)
    assert kring_snr(1.0, 1, 1.0, 1.0) == 0.0
    # a pure-noise peak (lhs <= 0): no bracket, scipy raises and returns 0
    assert kring_snr(0.0, 100, 100.0, 100.0) == 0.0
    # exactly coherent data with constant weights (lhs == 1): no finite root
    assert kring_snr(100.0, 100, 100.0, 100.0) == 0.0
