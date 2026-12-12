"""Optional numba fast path for ``kring_snr`` (it dominated the node-task
profile before jitting).

We solve ``G(gamma)**2 = lhs`` for ``k`` (``gamma = k**2/4``), where
``G = (I0e + I1e) * sqrt(pi*gamma/2)`` is smooth and strictly increasing
from 0 to 1. scipy.special isn't usable inside numba, so the scaled
Bessel functions I0e/I1e use the Abramowitz & Stegun 9.8.1-9.8.4
polynomial fits (a few 1e-5 relative on the resulting SNR, far below
what an SNR threshold can feel).

The root finder is a safeguarded Newton iteration. With ``S = i0e + i1e``
the Bessel identities ``I0' = I1`` and ``I1' = I0 - I1/gamma`` collapse to
``dS/dgamma = -i1e/gamma`` (the exponential-scaling terms cancel), giving
the closed form

    f(k)  = G**2 - lhs
    f'(k) = G * (i0e - i1e) * sqrt(pi/2)

so the derivative reuses the same two Bessel evaluations as ``f``. The
starting guess comes from the asymptotics of ``G**2`` (``pi*gamma/2`` for
small gamma, ``1 - 1/(4*gamma)`` for large), and every iterate updates a
bracket around the root; a Newton step that leaves the bracket is
replaced by a bisection step, so convergence is guaranteed.

Without numba (``_HAVE_NUMBA`` is False) callers should use the scipy
path in ``fringefit_tasks``.
"""

import numpy as np

try:
    from numba import njit as _njit

    _HAVE_NUMBA = True
except ImportError:
    _HAVE_NUMBA = False

if _HAVE_NUMBA:

    @_njit(cache=True)
    def _i0e(x: float) -> float:
        ax = abs(x)
        if ax < 3.75:
            t = (x / 3.75) ** 2
            p = 1.0 + t * (
                3.5156229
                + t
                * (
                    3.0899424
                    + t
                    * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813)))
                )
            )
            return p * np.exp(-ax)
        t = 3.75 / ax
        p = 0.39894228 + t * (
            0.01328592
            + t
            * (
                0.00225319
                + t
                * (
                    -0.00157565
                    + t
                    * (
                        0.00916281
                        + t
                        * (
                            -0.02057706
                            + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377))
                        )
                    )
                )
            )
        )
        return p / np.sqrt(ax)

    @_njit(cache=True)
    def _i1e(x: float) -> float:
        ax = abs(x)
        if ax < 3.75:
            t = (x / 3.75) ** 2
            p = ax * (
                0.5
                + t
                * (
                    0.87890594
                    + t
                    * (
                        0.51498869
                        + t
                        * (
                            0.15084934
                            + t * (0.02658733 + t * (0.00301532 + t * 0.00032411))
                        )
                    )
                )
            )
            return p * np.exp(-ax)
        t = 3.75 / ax
        p = 0.39894228 + t * (
            -0.03988024
            + t
            * (
                -0.00362018
                + t
                * (
                    0.00163801
                    + t
                    * (
                        -0.01031555
                        + t
                        * (
                            0.02282967
                            + t * (-0.02895312 + t * (0.01787654 + t * -0.00420059))
                        )
                    )
                )
            )
        )
        return p / np.sqrt(ax)

    @_njit(cache=True)
    def _kring_fdf(k: float, lhs: float) -> tuple:
        """``f(k) = G(k**2/4)**2 - lhs`` and its analytic derivative."""
        gamma = (k * k) / 4.0
        i0 = _i0e(gamma)
        i1 = _i1e(gamma)
        g = (i0 + i1) * np.sqrt(np.pi * gamma / 2.0)
        f = g * g - lhs
        df = g * (i0 - i1) * np.sqrt(np.pi / 2.0)
        return f, df

    @_njit(cache=True)
    def _kring_root(lhs: float) -> float:
        """The k with G(k**2/4)**2 == lhs, for 0 < lhs < 1."""
        # Within 1e-5 of lhs = 1 the polynomial fits cannot resolve f
        # better than the truncation error of the asymptote
        # 1 - G**2 ~ 1/(4*gamma), so return its root directly:
        # relative error O(1 - lhs). (It also keeps Newton away from
        # the huge-gamma regime where i0e - i1e loses all precision.)
        if lhs > 1.0 - 1e-5:
            return 1.0 / np.sqrt(1.0 - lhs)
        # Starting guess from the asymptotics of G**2.
        if lhs > 0.5:
            k = 1.0 / np.sqrt(1.0 - lhs)
        else:
            k = 2.0 * np.sqrt(2.0 * lhs / np.pi)
        lo = 0.0  # f(0) = -lhs < 0
        hi = np.inf
        for _ in range(100):
            f, df = _kring_fdf(k, lhs)
            if f > 0.0:
                hi = k
            else:
                lo = k
            if hi - lo < 2e-12:
                break
            k_new = k - f / df if df > 0.0 else -1.0
            if not (lo < k_new < hi):
                # Newton left the bracket: expand or bisect instead.
                k_new = 2.0 * k if np.isinf(hi) else 0.5 * (lo + hi)
            if abs(k_new - k) < 2e-12 + 1e-14 * k:
                k = k_new
                break
            k = k_new
        return k

    @_njit(cache=True)
    def _kring_snr_jit(peak: float, n: float, sumw_: float, sumww_: float) -> float:
        if n < 2:  # the scipy path hangs for n == 1; no SNR from one sample
            return 0.0
        ave_w = sumw_ / n
        ave_w_sq = sumww_ / n
        X = peak / n
        lhs = (X * X * n - ave_w_sq) / (ave_w * ave_w * (n - 1))
        # lhs <= 0 means no bracket (f(0) = -lhs >= 0): scipy's
        # root_scalar would raise and the scipy path returns 0.
        # lhs >= 1 (exactly coherent data, constant weights) has no
        # finite root; the scipy path never brackets it either.
        if not np.isfinite(lhs) or lhs <= 0.0 or lhs >= 1.0:
            return 0.0
        return np.sqrt(n) * _kring_root(lhs)
