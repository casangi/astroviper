"""High-precision oracle of the direct Fourier transform prediction (tests only).

``predict`` evaluates the sum that ``dft_predict`` computes,

    V_k = sum_q (M_q / n_q) exp(+2 pi i (u_k l_q + v_k m_q + w_k (n_q - 1))),

for the double-precision inputs as given (u_k = uvw * (frequency / c), rounded
as the kernels round it), far more accurately than double precision allows:

* the phases u l and v m are exact products (Dekker's two-product, which
  needs no FMA, and NumPy never contracts a * b + c into one), reduced exactly
  to their fractional turns; w (n - 1) is formed in long double;
* n, M / n, the cosines and sines and the sums are long double, the sums by
  Neumaier's compensated summation.

With ``kernel_weights=True`` it evaluates instead the exact sum of the
weights that path S shares with the reference, bit for bit: W = fl(M / fl(n)),
n formed as the kernels form it (the phases stay exact). Path S differs from
that sum only by its own arithmetic, whatever the phases (w = 0, the case of
path S). With ``kernel_n_minus_one=True`` the w phase is that of the n - 1
that the kernels share with the reference, bit for bit: nu = fl(n - 1) formed
in float64 as the reference's ``direction_n`` forms it (r2 = l l + m m, n =
sqrt(1 - r2), nu = -r2 / (1 + n)), the phase w nu then formed in long double
(the reference's own product fl(w nu) differs from it by one rounding). With
both, path B's engine O differs from the sum only by its own arithmetic and
that one rounding of w nu, whatever the phases. With ``kernel_w_product=True``
as well, the w phase is that product itself, t = fl(w nu) formed in float64 as
engine O and the reference form it, bit for bit, whose fractional part t -
rint(t) is exact in float64: with all three options the oracle is V_sh, the
exact sum with every rounding that engine O shares with the reference (W =
fl(M / n), nu = fl(n - 1) and t = fl(w nu)), from which engine O differs only
by its own arithmetic, whatever the phases (FW section 2.3, erratum of
2026-11-28: the bounds (1t_O) and (2'_O)).

NumPy's long double is the x87 80-bit format on x86-64 (64-bit significand)
and IEEE binary128 on aarch64 Linux; on macOS arm64 it is double precision
and ``AVAILABLE`` is false (tests that need the oracle skip there). With a
64-bit significand the oracle's error is about 1e-18 of sum |M / n| (of
sum |W| with ``kernel_weights``), plus, where the w phase is formed in long
double (without ``kernel_w_product``), that of its long-double w (n - 1): up
to about 2 pi (5.75 + kappa / 2) T_w 2^-64 sum |M / n| for the exact n - 1
(about 2 pi T_w 2^-64 sum |W| for ``kernel_n_minus_one``'s), T_w = max |w (n -
1)| over the sample's non-zero pixels and kappa = max r2 / (1 - r2): about
1.8e4 eps sum |M / n| at T_w = 1e6 turns in the worst case, below the 2 pi (6
+ kappa) T_w eps sum |M / n| of a bound against it by 2^11, but above a
bound of a few eps sum |M / n| without a T_w term at large T_w. With
``kernel_w_product`` the w phase is a float64 product whose fractional part
is exact, so the error is about 1e-18 of sum |W| whatever T_w (review r1,
H4).
"""

import numpy as np

C = 299792458.0
LONG = np.longdouble
#: Whether long double is wider than double (the oracle is meaningful).
AVAILABLE = np.finfo(LONG).nmant >= 63
TWO_PI = 2 * LONG("3.14159265358979323846264338327950288419716939937510582097494")
#: Samples evaluated together (bounds the memory of the pixel x sample terms).
CHUNK = 128


def two_prod(a, b):
    """``(p, e)`` with ``a * b = p + e`` exactly, for float64 arrays."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    p = a * b
    split = 134217729.0  # 2^27 + 1
    t = split * a
    a_hi = t - (t - a)
    a_lo = a - a_hi
    t = split * b
    b_hi = t - (t - b)
    b_lo = b - b_hi
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


def reduced_turns(a, b):
    """The fractional turns of the exact product ``a * b``, in long double."""
    p, e = two_prod(a, b)
    return (p - np.rint(p)).astype(LONG) + e.astype(LONG)


def neumaier_sum(terms):
    """Sum along the last axis by Neumaier's compensated summation."""
    total = np.zeros(terms.shape[:-1], terms.dtype)
    compensation = np.zeros_like(total)
    for j in range(terms.shape[-1]):
        x = terms[..., j]
        t = total + x
        compensation += np.where(
            np.abs(total) >= np.abs(x), (total - t) + x, (x - t) + total
        )
        total = t
    return total + compensation


def predict(
    model,
    uvw,
    frequency_coord,
    frequency_map,
    time_map,
    pol_map,
    l,
    m,
    kernel_weights=False,
    kernel_n_minus_one=False,
    return_w_turns=False,
    kernel_w_product=False,
):
    """The exact visibilities of ``dft_predict``'s sum, with its error scales.

    Parameters are those of ``dft_predict`` without ``vis_data``, and
    ``kernel_weights``, ``kernel_n_minus_one`` and ``kernel_w_product`` (see
    the module docstring; ``kernel_w_product`` needs ``kernel_n_minus_one``).
    With ``return_w_turns``, a fourth array is returned.

    Returns
    -------
    vis : numpy.ndarray of clongdouble
        ``(n_time, n_baseline, n_vis_chan, n_pol)``; NaN for the rows the
        kernels skip (a non-finite uvw component).
    norm : numpy.ndarray of float64
        sum_q |M_q / n_q| of each sample's model plane and polarization.
    turns : numpy.ndarray of float64
        max over the non-zero pixels of |u l| + |v m| + |w (n - 1)| per sample.
    w_turns : numpy.ndarray of float64
        Only with ``return_w_turns``: T_w, the max over the sample's non-zero
        pixels of |w (n - 1)| (with the n - 1 that ``kernel_n_minus_one``
        selects, and |fl(w nu)| with ``kernel_w_product``); 0 where the plane has no non-zero pixel, NaN for the rows
        the kernels skip.
    """
    if kernel_w_product and not kernel_n_minus_one:
        raise ValueError("kernel_w_product=True needs kernel_n_minus_one=True")
    model = np.asarray(model)
    uvw = np.asarray(uvw, np.float64)
    frequency = np.asarray(frequency_coord, np.float64)
    l = np.asarray(l, np.float64)
    m = np.asarray(m, np.float64)
    n_time, n_baseline = uvw.shape[:2]
    shape = (n_time, n_baseline, frequency.size, len(pol_map))
    vis = np.full(shape, np.nan, np.clongdouble)
    norm = np.full(shape, np.nan)
    turns = np.full(shape, np.nan)
    w_turns_max = np.full(shape, np.nan)

    r2 = l.astype(LONG)[:, None] ** 2 + m.astype(LONG)[None, :] ** 2
    n = np.sqrt(1 - r2)
    n_minus_one = -r2 / (1 + n)
    # r2, n and n - 1 in float64, as the kernels and direction_n form them
    r2_kernel = l[:, None] * l[:, None] + m[None, :] * m[None, :]
    n_kernel = np.sqrt(1.0 - r2_kernel)
    if kernel_weights:
        n = n_kernel
    nu_kernel = -r2_kernel / (1.0 + n_kernel)
    if kernel_n_minus_one:
        n_minus_one = nu_kernel.astype(LONG)
    scale = frequency / C
    weights = {}
    for t in range(n_time):
        rows = np.flatnonzero(np.isfinite(uvw[t]).all(axis=1))
        for c in range(frequency.size):
            u, v, w = (uvw[t, rows, i] * scale[c] for i in range(3))
            for p, a_pol in enumerate(pol_map):
                key = (int(time_map[t]), int(frequency_map[c]), int(a_pol))
                if key not in weights:
                    plane = model[key].astype(np.complex128)
                    i, j = np.nonzero(plane)
                    if kernel_weights:  # W = fl(M / n) in float64
                        weight = (plane[i, j].real / n[i, j]).astype(LONG)
                        weight_im = (plane[i, j].imag / n[i, j]).astype(LONG)
                    else:
                        weight = plane[i, j].real.astype(LONG) / n[i, j]
                        weight_im = plane[i, j].imag.astype(LONG) / n[i, j]
                    flux = float(np.sum(np.hypot(weight, weight_im)))
                    weights[key] = (i, j, weight, weight_im, flux)
                i, j, weight, weight_im, flux = weights[key]
                for k0 in range(0, rows.size, CHUNK):
                    ks = slice(k0, k0 + CHUNK)
                    uk, vk, wk = u[ks, None], v[ks, None], w[ks, None]
                    if kernel_w_product:  # t = fl(w nu), its fraction exact
                        w_turns = wk * nu_kernel[i, j][None, :]
                        w_fraction = (w_turns - np.rint(w_turns)).astype(LONG)
                    else:
                        w_turns = wk.astype(LONG) * n_minus_one[i, j][None, :]
                        w_fraction = w_turns - np.rint(w_turns)
                    phase = (
                        reduced_turns(uk, l[None, i])
                        + reduced_turns(vk, m[None, j])
                        + w_fraction
                    )
                    cos, sin = np.cos(TWO_PI * phase), np.sin(TWO_PI * phase)
                    re = neumaier_sum(weight * cos - weight_im * sin)
                    im = neumaier_sum(weight * sin + weight_im * cos)
                    vis[t, rows[ks], c, p] = re + 1j * im
                    w_span = np.abs(w_turns.astype(np.float64))
                    span = np.abs(uk * l[None, i]) + np.abs(vk * m[None, j])
                    span = span + w_span
                    turns[t, rows[ks], c, p] = span.max(axis=1) if i.size else 0.0
                    w_turns_max[t, rows[ks], c, p] = (
                        w_span.max(axis=1) if i.size else 0.0
                    )
                norm[t, rows, c, p] = flux
    if return_w_turns:
        return vis, norm, turns, w_turns_max
    return vis, norm, turns
