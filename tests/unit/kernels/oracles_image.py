"""High-precision oracle of the direct Fourier transform imager (tests only).

:func:`image` evaluates the sums that ``dft_image`` and
``dft_image_uv_sampling`` compute, the transpose of ``oracles.predict``,

    S[plane, p, i, j] = n_ij sum_k (re_k + i im_k) exp(-2 pi i phi_k(i, j))
                        (for the uv sampling: n_ij sum_k weight_k cos(2 pi phi_k)),
    phi_k(i, j) = u_k l_i + v_k m_j + w_k (n_ij - 1),

over each plane's kept samples k as the reference keeps and stores them
(``dft_image_twin.collect_samples``: (re, im) = (Re V w, Im V w) in float64,
u = fl(uvw fl(f / c))), for the double-precision l and m as given, far more
accurately than double precision allows:

* u l and v m are exact products reduced exactly to their fractional turns
  (``oracles.reduced_turns``); n, n - 1 and w (n - 1) are long double,
  w (n - 1) reduced by whole turns;
* the cosines and sines are long double of the long-double phase, the sums
  Neumaier's (``oracles.neumaier_sum``) over chunks of :data:`CHUNK` samples,
  then over the chunk sums.

With ``kernel_n_minus_one=True`` n and n - 1 are formed in float64 instead,
as the reference's ``direction_n`` forms them (the phases otherwise exact).

:func:`expected` adds the sums to a prior image as the entries add them (per
visibility polarization p into image polarization ``pol_map[p]``);
:func:`ir_bound` is the accuracy bound C-I4 of ``dft_image=fast``'s engine IR
(dft-image-fast DESIGN section 2.2), which the reference meets as well;
:func:`xa_bound` the bounds (1_X) and (1t_X) of its engine XA (section 2.3),
from the counts of each plane's samples with w = 0 and w != 0
(:func:`xa_counts`).
``oracles.AVAILABLE`` says whether long double is wider than double here.
"""

import dataclasses

import numpy as np

from tests.unit.kernels import dft_image_cases as cases
from tests.unit.kernels import dft_image_twin as twin
from tests.unit.kernels.oracles import LONG, TWO_PI, neumaier_sum, reduced_turns

#: Samples evaluated together (bounds the memory of the pixel x sample terms).
CHUNK = 64
EPS = 2.0**-53


@dataclasses.dataclass
class Oracle:
    """The sums of a call and their error scales, per image plane (time and
    channel, ``a_time * m_chan + a_chan``) and visibility polarization p."""

    re: np.ndarray  # (n_planes, n_pol, n_l, n_m) long double: Re S
    im: np.ndarray  # the same: Im S (zero for the uv sampling)
    A: np.ndarray  # (n_planes, n_pol): sum_k (|re_k| + |im_k|)
    L: np.ndarray  # (n_planes,): the kept samples
    T: np.ndarray  # (n_planes, n_l, n_m): max_k |u l| + |v m| + |w (n - 1)| (turns)
    T_w: np.ndarray  # (n_planes, n_l, n_m): max_k |w (n - 1)| (turns)
    n: np.ndarray  # (n_l, n_m): n as the reference forms it (float64)
    kappa: np.ndarray  # (n_l, n_m): r^2 / (1 - r^2), r^2 = l^2 + m^2


def image(entry, *args, kernel_n_minus_one=False, **kwargs):
    """The :class:`Oracle` of a call of ``entry`` (the reference's arguments;
    nothing is written)."""
    v = cases.named(entry, args, kwargs)
    m_time, m_chan, m_pol, n_l, n_m = v["image"].shape
    samples = twin.collect_samples(entry, v, np.zeros((m_time, m_chan, m_pol)))
    l = np.asarray(v["l"], np.float64)
    m = np.asarray(v["m"], np.float64)
    n, n_minus_one = cases.direction_n(l, m)
    if kernel_n_minus_one:
        n_long, n_minus_one_long = n.astype(LONG), n_minus_one.astype(LONG)
    else:
        r2 = l.astype(LONG)[:, None] ** 2 + m.astype(LONG)[None, :] ** 2
        n_long = np.sqrt(1 - r2)
        n_minus_one_long = -r2 / (1 + n_long)
    n_planes, n_pol = m_time * m_chan, samples.values.shape[1]
    shape = (n_planes, n_pol, n_l, n_m)
    out = Oracle(
        re=np.zeros(shape, LONG),
        im=np.zeros(shape, LONG),
        A=np.zeros((n_planes, n_pol)),
        L=np.diff(samples.plane_start),
        T=np.zeros((n_planes, n_l, n_m)),
        T_w=np.zeros((n_planes, n_l, n_m)),
        n=n,
        kappa=(l[:, None] ** 2 + m[None, :] ** 2)
        / (1 - (l[:, None] ** 2 + m[None, :] ** 2)),
    )
    uv = entry == cases.UV
    for plane in range(n_planes):
        k_begin, k_end = samples.plane_start[plane], samples.plane_start[plane + 1]
        parts_re, parts_im = [], []
        for c0 in range(k_begin, k_end, CHUNK):
            ks = slice(c0, min(c0 + CHUNK, k_end))
            u, vv, w = samples.u[ks], samples.v[ks], samples.w[ks]
            w_turns = w.astype(LONG)[:, None, None] * n_minus_one_long[None]
            phase = (
                reduced_turns(u[:, None], l[None, :])[:, :, None]
                + reduced_turns(vv[:, None], m[None, :])[:, None, :]
                + (w_turns - np.rint(w_turns))
            )
            angle = TWO_PI * np.moveaxis(phase, 0, -1)  # (n_l, n_m, k)
            cos, sin = np.cos(angle)[None], np.sin(angle)[None]
            values = samples.values[ks].astype(LONG)
            re = values[:, :, 0].T[:, None, None, :]  # (n_pol, 1, 1, k)
            if uv:
                parts_re.append(neumaier_sum(re * cos))
            else:
                im = values[:, :, 1].T[:, None, None, :]
                parts_re.append(neumaier_sum(re * cos + im * sin))
                parts_im.append(neumaier_sum(im * cos - re * sin))
            span = np.abs(w_turns.astype(np.float64))
            out.T_w[plane] = np.maximum(out.T_w[plane], span.max(axis=0))
            span += np.abs(u[:, None] * l[None, :])[:, :, None]
            span += np.abs(vv[:, None] * m[None, :])[:, None, :]
            out.T[plane] = np.maximum(out.T[plane], span.max(axis=0))
        if parts_re:
            out.re[plane] = n_long * neumaier_sum(np.stack(parts_re, axis=-1))
        if parts_im:
            out.im[plane] = n_long * neumaier_sum(np.stack(parts_im, axis=-1))
        magnitude = np.abs(samples.values[k_begin:k_end].astype(LONG)).sum(axis=-1)
        out.A[plane] = magnitude.sum(axis=0).astype(np.float64)
    return out


def _parts(prior):
    prior = np.asarray(prior)
    if prior.dtype.kind == "c":
        return prior.real, prior.imag
    return prior, np.zeros_like(prior)


def expected(oracle, prior, pol_map):
    """``(re, im)`` (long double, the image's shape): the prior image plus
    the oracle's sums, each visibility polarization p into ``pol_map[p]``."""
    re, im = (part.astype(LONG) for part in _parts(prior))
    m_chan = prior.shape[1]
    for plane in np.flatnonzero(oracle.L):
        a_time, a_chan = divmod(int(plane), m_chan)
        for p, q in enumerate(pol_map):
            re[a_time, a_chan, q] += oracle.re[plane, p]
            im[a_time, a_chan, q] += oracle.im[plane, p]
    return re, im


def ir_bound(oracle, prior, pol_map, dtype, constant=8.0):
    """``(re, im)`` (float64, the image's shape): per element and part, the
    bound C-I4 of engine IR on |I - I_oracle| (:func:`expected`),

        sum_{p -> q} [(L + constant + kappa + 6 pi T) eps n A_p + 8 L 2^-1074]
        + n_q (eps_out (|I_0| + 2 S_q) + tiny_out),

    eps = 2^-53, S_q = sum_{p -> q} n A_p, n_q the visibility polarizations
    that ``pol_map`` sends to the element's polarization, eps_out and tiny_out
    the unit roundoff and smallest subnormal of the output dtype. The first
    term is the double-precision evaluation (chain, phases, cos and sin, n),
    the 2^-1074 term its subnormal products, the last the narrowing and the
    additions into the image (one each per polarization)."""
    part = np.dtype(dtype).type(0).real.dtype
    eps_out, tiny_out = np.finfo(part).eps / 2, float(np.finfo(part).smallest_subnormal)
    prior_re, prior_im = (np.abs(x).astype(np.float64) for x in _parts(prior))
    main = np.zeros(prior_re.shape)
    scale = np.zeros(prior_re.shape)
    count = np.zeros(prior_re.shape)
    m_chan = prior.shape[1]
    for plane in np.flatnonzero(oracle.L):
        a_time, a_chan = divmod(int(plane), m_chan)
        slack = oracle.L[plane] + constant + oracle.kappa + 6 * np.pi * oracle.T[plane]
        for p, q in enumerate(pol_map):
            nA = oracle.n * oracle.A[plane, p]
            main[a_time, a_chan, q] += (
                slack * EPS * nA + 8 * oracle.L[plane] * 2.0**-1074
            )
            scale[a_time, a_chan, q] += nA
            count[a_time, a_chan, q] += 1
    return tuple(
        main + count * (eps_out * (x + 2 * scale) + tiny_out)
        for x in (prior_re, prior_im)
    )


def xa_counts(entry, *args, **kwargs):
    """``(K_Z, K_N)`` (int arrays, one entry per image plane): the kept
    samples of each plane with w == 0 (-0 included) and with w != 0, the
    split of engine XA's Z and N parts (nothing is written)."""
    v = cases.named(entry, args, kwargs)
    shape = v["image"].shape
    samples = twin.collect_samples(entry, v, np.zeros(shape[:3]))
    plane = np.repeat(np.arange(shape[0] * shape[1]), np.diff(samples.plane_start))
    n_planes = shape[0] * shape[1]
    k_z = np.bincount(plane[samples.w == 0.0], minlength=n_planes)
    return k_z, np.diff(samples.plane_start) - k_z


#: c_X of (1_X) and (1t_X), tightened from the measured maxima (16 to start,
#: DESIGN 2.3): on every folding case engine XA's and ``xa_twin``'s
#: elements need c_X <= -387 (L_X alone covers them; the largest error is
#: 0.051 of the bound at c_X = 0, M: eval/phase4/impl/l9b/
#: xa_calibration_s2_3_1.json), so the constant is 0. That was measured with
#: L_X before DESIGN 2.3's erratum E1, which only enlarges it (g >= 1).
XA_CONSTANT = 0.0


def xa_bound(
    oracle,
    prior,
    pol_map,
    dtype,
    counts,
    kernel_n_minus_one=False,
    constant=XA_CONSTANT,
):
    """``(re, im)`` (float64, the image's shape): per element and part, the
    bound of engine XA on |I - I_oracle| (:func:`expected`), with ``oracle``
    from :func:`image` with the same ``kernel_n_minus_one``: (1_X) against
    the exact oracle,

        sum_{p -> q} [n (L_X + c_X + 2 pi (6 + kappa) T_w + kappa) eps A_p + U]
        + n_q (eps_out (|I_0| + 2 S_q) + tiny_out),

    and (1t_X) (``kernel_n_minus_one=True``) against the oracle with the
    kernel's n and n - 1, (L_X + c_X + 2 pi T_w) in place of the bracket's
    first factor: the only w-dependent slack left is the one rounding of
    fl(w (n - 1)). L_X = K_B + ceil(K_Z / K_B) + g (K_BN + ceil(K_N / K_BN))
    + 6 for the plane's ``counts = (K_Z, K_N)`` (:func:`xa_counts`;
    K_B = 256, K_BN = 128, the block sizes), with g = min(1 + 2 pi T_w,
    sqrt(2)) at the pixel (DESIGN 2.3, erratum E1: the N part sums the
    rotated values zx = x cos e + y sin e and zy = y cos e - x sin e, whose
    |zx| + |zy| reaches g (|x| + |y|), so its slots' terms sum to at most
    g A_p, not A_p), c_X = ``constant``, T_w = max |w (n - 1)| in turns over
    the plane's samples at the pixel, U = (16 L + 16) 2^-1074 for the plane's
    L kept samples (at most 16 products in the path of each sample's term to
    a part, and the write's), the rest as in :func:`ir_bound`."""
    part = np.dtype(dtype).type(0).real.dtype
    eps_out, tiny_out = np.finfo(part).eps / 2, float(np.finfo(part).smallest_subnormal)
    prior_re, prior_im = (np.abs(x).astype(np.float64) for x in _parts(prior))
    main = np.zeros(prior_re.shape)
    scale = np.zeros(prior_re.shape)
    count = np.zeros(prior_re.shape)
    m_chan = prior.shape[1]
    k_z, k_n = (np.asarray(c, np.int64) for c in counts)
    for plane in np.flatnonzero(oracle.L):
        a_time, a_chan = divmod(int(plane), m_chan)
        t_w = oracle.T_w[plane]
        # the N part's growth under the w rotation (erratum E1); fl(sqrt 2)
        # is above sqrt 2
        g = np.minimum(1 + 2 * np.pi * t_w, np.sqrt(2.0))
        l_x = (
            twin.K_B
            + -(-k_z[plane] // twin.K_B)
            + g * (twin.K_BN + -(-k_n[plane] // twin.K_BN))
            + 6
        )
        if kernel_n_minus_one:
            slack = l_x + constant + 2 * np.pi * t_w
        else:
            slack = l_x + constant + 2 * np.pi * (6 + oracle.kappa) * t_w + oracle.kappa
        subnormal = (16 * oracle.L[plane] + 16) * 2.0**-1074
        for p, q in enumerate(pol_map):
            nA = oracle.n * oracle.A[plane, p]
            main[a_time, a_chan, q] += slack * EPS * nA + subnormal
            scale[a_time, a_chan, q] += nA
            count[a_time, a_chan, q] += 1
    return tuple(
        main + count * (eps_out * (x + 2 * scale) + tiny_out)
        for x in (prior_re, prior_im)
    )
