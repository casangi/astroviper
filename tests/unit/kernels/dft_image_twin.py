"""A bitwise NumPy twin of the reference DFT imager (tests only).

:func:`ir_twin` runs a call of ``dft_image`` or ``dft_image_uv_sampling`` as
the reference imager computes it (``direct_fourier_transform.cpp:225-458``),
in NumPy float64 with one IEEE operation per elementwise ufunc (NumPy neither
contracts nor reassociates them), vectorised over the pixels and looping over
each plane's samples in stored order, so that every chain is the reference's
sequential sum from +0:

* :func:`collect_samples`, the reference's ``collect_samples``
  (``cpp:225-320``): the kept samples per plane in (time, baseline, channel)
  order, their weighted values as ``std::complex<double> * double`` forms
  them, (re w, im w), never NumPy's complex promotion, and the normalization
  added serially in (t, b, c, p) order;
* the reference's tiles and their max |n - 1| (``cpp:337-372``,
  ``dft_image_cases.tile_max``) and its per-(sample, tile) w-term test as
  written (``cpp:378-382``);
* :func:`cos_sin_of_turns` node for node (``cpp:56-81``), the three w
  evaluations (``cpp:394-424``), the accumulation (``cpp:104-133``) and the
  write per visibility polarization: the double values narrowed, then added
  in the image's arithmetic (``cpp:443-454``, ``add_to_pixel``).

``small_angle`` says how a term on one of the reference's small-angle tiles
is evaluated (:data:`MODES`):

* ``"R"``: the reference's own Taylor polynomials of
  x = fl(fl(2 pi w) (n - 1)) (``cos_sin_of_small_angle``, ``cpp:84-88``), then
  its rotation: the twin is then the reference binding, bit for bit
  (``test_dft_image_twin.py``), which guards every bitwise test built on it;
* ``"P"``: the polynomial replaced by ``cos_sin_of_turns(fl(w (n - 1)))``,
  then the same rotation: the arithmetic of ``dft_image=fast``'s engine IR in
  its small-angle mode P (its ``SMALL_ANGLE``) and of ``dft_image=gpu``'s
  ``core``; on these tiles |w (n - 1)| < 1/8 turn, where the reduction-free
  core of ``cos_sin_of_turns`` is bitwise the full function;
* ``"full"``: every w != 0 term on the reference's full-phase branch
  (``cpp:414-424``).

The modes differ only on the elements that :func:`ir_twin` returns as its
mask: those whose plane has a sample on a small-angle tile of the element's
reference tile. Elsewhere (every element of a call without a w != 0 kept
sample, and every full-phase term) all three are the reference's bytes.
"""

from collections import namedtuple

import numpy as np

from tests.unit.kernels import dft_image_cases as cases

#: The reference's constants (``cpp:15-54``), as Python parses its literals.
TWO_PI = 6.28318530717958647692528676655900577
ROUND_MAGIC = 6755399441055744.0  # 1.5 * 2^52
SMALL_ANGLE = 0.0078125  # 2^-7 radians
SIN = (
    1.58962301576546568060e-10,
    -2.50507477628578072866e-8,
    2.75573136213857245213e-6,
    -1.98412698295895385996e-4,
    8.33333333332211858878e-3,
    -1.66666666666666307295e-1,
)
COS = (
    -1.13585365213876817300e-11,
    2.08757008419747316778e-9,
    -2.75573141792967388112e-7,
    2.48015872888517045348e-5,
    -1.38888888888730564116e-3,
    4.16666666666665929218e-2,
)
#: The small-angle evaluations: the reference's polynomial, mode P, full phase.
MODES = ("R", "P", "full")

#: The kept samples as ``collect_samples`` stores them: ``plane_start``
#: (n_planes + 1), ``u``, ``v``, ``w`` (n_samples, wavelengths) and ``values``
#: (n_samples, n_pol, 2 for ``dft_image`` or 1 for the uv sampling).
Samples = namedtuple("Samples", "plane_start u v w values")


def round_to_integer(x):
    """``(x + 1.5 * 2^52) - 1.5 * 2^52`` (``cpp:56-58``)."""
    return (x + ROUND_MAGIC) - ROUND_MAGIC


def cos_sin_of_turns(turns):
    """``(cos, sin)`` of 2 pi turns as the reference's ``cos_sin_of_turns``
    evaluates them (``cpp:66-81``), node for node."""
    t = np.asarray(turns, np.float64)
    reduced = t - round_to_integer(t)
    quarter = round_to_integer(4.0 * reduced)
    x = TWO_PI * (reduced - 0.25 * quarter)
    z = x * x
    p_sin = (
        (((SIN[0] * z + SIN[1]) * z + SIN[2]) * z + SIN[3]) * z + SIN[4]
    ) * z + SIN[5]
    p_cos = (
        (((COS[0] * z + COS[1]) * z + COS[2]) * z + COS[3]) * z + COS[4]
    ) * z + COS[5]
    sin_x = x + (x * z) * p_sin
    cos_x = (1.0 - 0.5 * z) + (z * z) * p_cos
    abs_quarter = np.abs(quarter)
    cos_quarter = 1.0 - abs_quarter
    sin_quarter = quarter * (2.0 - abs_quarter)
    return (
        cos_quarter * cos_x - sin_quarter * sin_x,
        sin_quarter * cos_x + cos_quarter * sin_x,
    )


def cos_sin_of_small_angle(x):
    """The reference's Taylor polynomials of cos x and sin x (``cpp:84-88``):
    the truncated series that mode P replaces."""
    z = x * x
    sin = x + (x * z) * (-1.0 / 6.0 + z * (1.0 / 120.0))
    cos = 1.0 + z * (-0.5 + z * (1.0 / 24.0 - z * (1.0 / 720.0)))
    return cos, sin


def collect_samples(entry, values, normalization):
    """The kept samples of a call (:data:`Samples`), with the normalization
    added in place as the reference adds it (``cpp:225-320``). ``values``
    are the call's arguments by name (``dft_image_cases.named``)."""
    weight, uvw = values["weight"], values["uvw"]
    n_pol = weight.shape[-1]
    m_chan = values["image"].shape[1]
    scale = values["frequency_coord"] / cases.C
    with np.errstate(invalid="ignore", over="ignore"):
        if entry == cases.IMAGE:
            vis = values["vis_data"]
            re, im = vis.real * weight, vis.imag * weight
            valid = ~(np.isnan(re) | np.isnan(im)) & (weight != 0)
            stored = np.stack([re, im], axis=-1)
        else:
            valid = ~np.isnan(weight) & (weight != 0)
            stored = weight[..., None]
    stored = np.where(valid[..., None], stored, 0.0)  # +0.0 when not valid
    kept = valid.any(axis=-1) & np.isfinite(uvw).all(axis=-1)[:, :, None]
    t, b, c = np.nonzero(kept)  # in (t, b, c) order
    time_map, frequency_map, pol_map = (
        values[k] for k in ("time_map", "frequency_map", "pol_map")
    )
    plane = time_map[t] * m_chan + frequency_map[c]

    # the normalization: per element, a sequential sum in (t, b, c, p) order
    target = (plane[:, None] * normalization.shape[2] + pol_map[None, :])[
        valid[t, b, c]
    ]
    added = weight[t, b, c][valid[t, b, c]]
    flat = normalization.reshape(-1)
    for index in np.unique(target):
        flat[index] = np.add.accumulate(
            np.concatenate(([flat[index]], added[target == index]))
        )[-1]

    order = np.argsort(plane, kind="stable")
    n_planes = values["image"].shape[0] * m_chan
    plane_start = np.concatenate(
        ([0], np.cumsum(np.bincount(plane, minlength=n_planes)))
    )
    t, b, c = t[order], b[order], c[order]
    u, v, w = (uvw[t, b, i] * scale[c] for i in range(3))
    values_out = stored[t, b, c].reshape(t.size, n_pol, stored.shape[-1])
    return Samples(plane_start, u, v, w, values_out)


def _paths(w, two_pi_w, tiles):
    """Per pixel, the reference's w evaluation of a sample (0, 1 or 2)."""
    if w == 0.0:
        return np.zeros(tiles.shape, np.int8)
    return np.where(np.abs(two_pi_w) * tiles <= SMALL_ANGLE, 1, 2).astype(np.int8)


def _phasor(u, v, w, l, m, n_minus_one, path, small_angle):
    """``(cos, sin)`` of one sample's phase on the image as the reference (or
    the mode) evaluates it, given the reference's paths."""
    two_pi_w = TWO_PI * w
    full = (path == 2) if small_angle != "full" else (path != 0)
    c = s = None
    if not full.all():  # the separable product (paths 0 and 1)
        cos_u, sin_u = cos_sin_of_turns(u * l)
        cos_v, sin_v = cos_sin_of_turns(v * m)
        c = cos_u[:, None] * cos_v[None, :] - sin_u[:, None] * sin_v[None, :]
        s = cos_u[:, None] * sin_v[None, :] + sin_u[:, None] * cos_v[None, :]
        small = (path == 1) & ~full
        if small.any():
            if small_angle == "R":
                cos_w, sin_w = cos_sin_of_small_angle(two_pi_w * n_minus_one)
            else:
                cos_w, sin_w = cos_sin_of_turns(w * n_minus_one)
            c1 = c * cos_w - s * sin_w
            s1 = c * sin_w + s * cos_w
            c, s = np.where(small, c1, c), np.where(small, s1, s)
    if full.any():
        turns = ((u * l)[:, None] + (v * m)[None, :]) + w * n_minus_one
        c2, s2 = cos_sin_of_turns(turns)
        c = c2 if c is None else np.where(full, c2, c)
        s = s2 if s is None else np.where(full, s2, s)
    return c, s


def _add(out, re, im):
    """``add_to_pixel`` (``cpp:178-187``): narrow, then add in the image's
    arithmetic (componentwise for a complex image)."""
    with np.errstate(over="ignore", invalid="ignore"):
        if out.dtype.kind == "c":
            value = np.empty(out.shape, out.dtype)
            value.real = re.astype(out.real.dtype)
            value.imag = im.astype(out.real.dtype)
            out += value
        else:
            out += re.astype(out.dtype)


def ir_twin(entry, *args, small_angle="R", **kwargs):
    """Run a call of ``entry`` (the reference's arguments) as the reference
    imager computes it, with the small-angle evaluation ``small_angle``
    (:data:`MODES`), writing ``image`` and ``normalization`` in place.

    Returns the boolean mask (the image's shape) of the elements that a term
    on one of the reference's small-angle tiles reached, the only elements
    where the modes can differ (see the module docstring). The arguments must
    be in the shared domain (``dft_image_cases.decline_reason`` is ``None``);
    n_l * n_m = 0 writes the normalization only (as the reference does since
    main's #479; before it, it crashed for n_m = 0)."""
    if small_angle not in MODES:
        raise ValueError(f"small_angle={small_angle!r}: expected one of {MODES}")
    v = cases.named(entry, args, kwargs)
    image, normalization = v["image"], v["normalization"]
    m_time, m_chan, m_pol, n_l, n_m = image.shape
    samples = collect_samples(entry, v, normalization)
    mask = np.zeros(image.shape, bool)
    if n_l * n_m == 0 or samples.u.size == 0:
        return mask
    l, m = v["l"], v["m"]
    n, n_minus_one = cases.direction_n(l, m)
    tiles = cases.tile_max(n_minus_one)
    complex_image = image.dtype.kind == "c"
    n_pol = samples.values.shape[1]
    for plane in range(m_time * m_chan):
        k_begin, k_end = samples.plane_start[plane], samples.plane_start[plane + 1]
        if k_begin == k_end:
            continue
        acc_re = np.zeros((n_pol, n_l, n_m))
        acc_im = np.zeros((n_pol, n_l, n_m))
        small = np.zeros((n_l, n_m), bool)
        for k in range(k_begin, k_end):
            u, vv, w = samples.u[k], samples.v[k], samples.w[k]
            path = _paths(w, TWO_PI * w, tiles)
            small |= path == 1
            c, s = _phasor(u, vv, w, l, m, n_minus_one, path, small_angle)
            re = samples.values[k, :, 0][:, None, None]
            if entry == cases.IMAGE:
                im = samples.values[k, :, 1][:, None, None]
                acc_re += re * c + im * s
                if complex_image:
                    acc_im += im * c - re * s
            else:
                acc_re += re * c
        a_time, a_chan = divmod(plane, m_chan)
        for p, q in enumerate(v["pol_map"]):
            _add(image[a_time, a_chan, q], n * acc_re[p], n * acc_im[p])
            mask[a_time, a_chan, q] |= small
    return mask


def w_paths(entry, *args, **kwargs):
    """``(terms, mixed)``: the number of (kept sample, pixel) terms that the
    reference evaluates by each of its paths (w = 0, small angle, full phase),
    and the number of samples whose tiles take both of the last two. Writes
    nothing."""
    v = cases.named(entry, args, kwargs)
    samples = collect_samples(entry, v, v["normalization"].copy())
    terms, mixed = np.zeros(3, np.int64), 0
    if v["image"].shape[3] * v["image"].shape[4] == 0:
        return terms, mixed
    tiles = cases.tile_max(cases.direction_n(v["l"], v["m"])[1])
    for w in samples.w:
        path = _paths(w, TWO_PI * w, tiles)
        terms += np.bincount(path.reshape(-1), minlength=3)
        mixed += bool((path == 1).any() and (path == 2).any())
    return terms, mixed
