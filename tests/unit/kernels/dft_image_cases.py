"""DFT imager cases, the shared decline predicate and the subset rule (tests only).

One module for the tests of every implementation of the ``dft_image`` kernel
(the reference binding, ``dft_image=fast``, ``dft_image=gpu``), as
``grid_cases.py`` is for the gridder (INTEGRATION_DFT_IMAGE.md P20, P25):

* :data:`CORPUS` names calls that every implementation takes, built afresh by
  :func:`case` (a :class:`Call`): the four image dtypes and the uv sampling,
  each w evaluation of the reference imager (w = 0, its small-angle tiles,
  the full phase, and samples whose tiles take both), 1 to 6 polarizations
  with permuted, partial, repeated and collapsing maps, several planes and
  an empty one, skipped samples (NaN and zero weights and visibilities,
  non-finite uvw), w = -0 and subnormal w, equal polarizations, prior images
  with NaN, signalling NaN, infinities and -0, subnormal and overflowing
  values, odd image shapes and grids, phases of 6e6 turns, the largest range
  the domain takes, a wide field, pixels near the horizon, thread counts and
  call forms. Calls are small: images of at most 64 x 64 pixels (7 x 131,
  81 x 79 and 17 x 200 apart) and at most 600 samples. The GPU lane adds its
  cases here (``shared:`` commits).
* :data:`DECLINES` names calls that every implementation declines, each with
  the predicate's reason and what the reference binding does with it
  (:data:`LABELS`): it raises (type and message), converts an argument into a
  copy, runs it with an output that shares memory with an argument, runs it
  outside the domain, or crashes (no call: n_m = 0 runs since main's #479).
* :func:`decline_reason` is the one predicate of the domain that both lanes
  apply: ``None`` when an implementation may take the call, else why every
  implementation declines it (the reference then runs the call as given),
  in this order: :data:`ARGS` (the reference binding would convert an
  argument or raise), :data:`OVERLAP` (an output shares bytes with the other
  or with an input), :data:`EMPTY` (n_l * n_m = 0), :data:`RANGE` (a kept
  sample with ``(|u| + |v|) + |w| >= 2**50`` in wavelengths, NaN included,
  so that every phase the reference reduces stays below 2**51 turns, where
  its ``cos_sin_of_turns`` is exact) and :data:`VALUES` (a kept weighted
  value that is not finite, or a plane and polarization whose
  ``sum (|re| + |im|)`` exceeds 2**1000). Only an allocation failure can
  make an implementation decline beyond it.
* :func:`check_subset` applies the rule **gpu takes => fast takes => the
  reference runs it as given, inside the domain**.
* :func:`engine_i` is ``dft_image=fast``'s engine IR in the form of the GPU
  imager's CPU route, the one form both lanes' tests run it in.
* :func:`direction_n`, :func:`reference_tiles` and :func:`tile_max` are the
  reference's geometry (``direct_fourier_transform.cpp:165-171, 337-372``),
  which the twin (``dft_image_twin.py``) and the builder share.
* The fold of an image grid, for ``dft_image=fast``'s engine XA
  (dft-image-fast DESIGN 2.4 (3), 3.3.1): :func:`axis_classes` (mirror pairs
  of an axis and its singletons), :func:`fold_factor` (F = n_l n_m over the
  product of the class counts), :func:`kept_counts` (the kept samples and the
  planes with one), :func:`expected_path` (the routing rule restated:
  ``"declined"``, else ``"X"`` when F >= :data:`FOLD_MIN` and the call has at
  least its entry's :data:`XA_MIN_SAMPLES` kept samples per plane with one,
  else ``"I"``)
  and :data:`FOLD_CASES`, a corpus of its own (:func:`fold_case`):
  centred grids, even and odd, square and rectangular, every w kind, both
  entries, sample counts at engine XA's block boundaries, and grids that
  fold on one axis or not at all. :data:`CORPUS` is left as it was, so that
  the tests parametrized over it keep their cases.
"""

import dataclasses
import inspect
import operator
import zlib

import numpy as np

#: The speed of light of the reference imager (``cpp:15``).
C = 299792458.0
IMAGE = "dft_image"
UV = "dft_image_uv_sampling"
ENTRIES = (IMAGE, UV)
#: The parameters of each entry, in the binding's order (``bindings.cpp``).
PARAMETERS = {
    IMAGE: (
        "image",
        "normalization",
        "vis_data",
        "uvw",
        "frequency_coord",
        "frequency_map",
        "time_map",
        "pol_map",
        "weight",
        "l",
        "m",
        "processing_function_threads",
    ),
}
PARAMETERS[UV] = tuple(p for p in PARAMETERS[IMAGE] if p != "vis_data")
DEFAULTS = {"processing_function_threads": 1}
#: The arguments both entries write.
WRITTEN = ("image", "normalization")
_F32, _F64 = np.dtype(np.float32), np.dtype(np.float64)
_C64, _C128, _I64 = np.dtype(np.complex64), np.dtype(np.complex128), np.dtype(np.int64)
#: The image dtypes each entry dispatches on (``bindings.cpp:184-196, 252-260``).
IMAGE_DTYPES = {IMAGE: (_F32, _F64, _C64, _C128), UV: (_F32, _F64)}

#: ``(|u| + |v|) + |w|`` of every kept sample must stay below it.
RANGE_LIMIT = 2.0**50
#: ``sum (|re| + |im|)`` of every plane and polarization must not exceed it.
SUM_LIMIT = 2.0**1000

# -------------------------------------------------------- decline reasons
ARGS = "args"
OVERLAP = "overlap"
EMPTY = "empty"
RANGE = "range"
VALUES = "values"
REASONS = (ARGS, OVERLAP, EMPTY, RANGE, VALUES)

# ---------------------------- what the reference does with a call as given
#: It runs the call exactly as given (outside the shared domain, for a call
#: of :data:`DECLINES`).
RUNS = "runs"
#: pybind11 converts an argument into a copy (another dtype, a list, a
#: non-contiguous or byte-swapped array): the result is that of the call with
#: the converted argument.
CONVERTS = "converts"
#: It raises before it writes anything.
RAISES = "raises"
#: An output shares memory with another argument: it runs, and the result
#: depends on the order of its reads and writes.
ALIASED = "aliased"
#: It kills the process; never run in a test process. No call has this label
#: since main's #479 (the fix of #473), where the reference returns for an
#: image without a pixel; n_m = 0 died of SIGFPE before (``cpp:339-340``).
CRASHES = "crashes"
LABELS = (RUNS, CONVERTS, RAISES, ALIASED, CRASHES)


# ------------------------------------------------------------------ calls
@dataclasses.dataclass
class Call:
    """A call of ``entry``: ``values`` by parameter name (absent ones are not
    passed), the first ``positional`` of them by position (``None``: all but
    the thread count) and the rest by keyword, then ``extra_args`` and
    ``extra_kwargs``."""

    entry: str
    values: dict
    positional: int | None = None
    extra_args: tuple = ()
    extra_kwargs: dict = dataclasses.field(default_factory=dict)

    def _names(self):
        return [p for p in PARAMETERS[self.entry] if p in self.values]

    def _split(self):
        names = self._names()
        if self.positional is not None:
            return names[: self.positional], names[self.positional :]
        return [p for p in names if p not in DEFAULTS], [
            p for p in names if p in DEFAULTS
        ]

    @property
    def args(self):
        return tuple(self.values[p] for p in self._split()[0]) + self.extra_args

    @property
    def kwargs(self):
        return {p: self.values[p] for p in self._split()[1]} | self.extra_kwargs

    def run(self, function):
        """``function(*self.args, **self.kwargs)``."""
        return function(*self.args, **self.kwargs)

    def reason(self):
        """:func:`decline_reason` of the call."""
        return decline_reason(self.entry, *self.args, **self.kwargs)

    def replace(self, **values):
        """The call with some values replaced (the others shared, not copied)."""
        return dataclasses.replace(self, values=self.values | values)


_SIGNATURES = {
    entry: inspect.Signature(
        [
            inspect.Parameter(
                name,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=DEFAULTS.get(name, inspect.Parameter.empty),
            )
            for name in names
        ]
    )
    for entry, names in PARAMETERS.items()
}


def named(entry, args, kwargs):
    """The arguments by parameter name as pybind11 binds them to the
    reference's parameters, the default thread count filled in; ``TypeError``
    where the reference's call fails to bind (too many positional arguments,
    an unknown, repeated or missing name)."""
    bound = _SIGNATURES[entry].bind(*args, **kwargs)
    bound.apply_defaults()
    return dict(bound.arguments)


# --------------------------------------------------- the reference's geometry
def direction_n(l, m):
    """``(n, n - 1)`` on the image grid as ``direction_n`` forms them
    (``cpp:165-171``): r2 = l l + m m, n = sqrt(1 - r2), n - 1 = -r2 / (1 + n)."""
    l = np.asarray(l, np.float64)[:, None]
    m = np.asarray(m, np.float64)[None, :]
    r2 = l * l + m * m
    n = np.sqrt(1.0 - r2)
    return n, -r2 / (1.0 + n)


def reference_tiles(n_l, n_m):
    """The reference's imaging tiles (``cpp:337-342``) as ``(rows, columns)``
    slices: 4 image rows by ceil(n_m / ceil(n_m / 64)) columns; none for
    n_m = 0 (where the reference divided by zero before main's #479)."""
    if n_m <= 0:
        return []
    n_column_tiles = -(-n_m // 64)
    columns = -(-n_m // n_column_tiles)
    return [
        (slice(r, min(r + 4, n_l)), slice(c, min(c + columns, n_m)))
        for r in range(0, n_l, 4)
        for c in range(0, n_column_tiles * columns, columns)
    ]


def tile_max(n_minus_one):
    """Per pixel, the max |n - 1| over its reference tile (``cpp:362-372``)."""
    out = np.zeros_like(n_minus_one)
    for rows, columns in reference_tiles(*n_minus_one.shape):
        out[rows, columns] = np.max(np.abs(n_minus_one[rows, columns]), initial=0.0)
    return out


# ------------------------------------------------------ the fold (engine XA)
#: Engine XA takes a call iff its grid's fold factor is at least this ...
FOLD_MIN = 3.0
#: ... and it has at least this many kept samples per plane with a kept sample
#: (the sample floor of its entry, dft-image-fast DESIGN 2.4 (3): below it
#: engine IR is the faster engine).
XA_MIN_SAMPLES = {IMAGE: 128, UV: 256}


def axis_classes(x):
    """The classes of an image axis ``x`` (dft-image-fast DESIGN 3.3.1) as
    ``(representative, mirror)``, two index arrays in the order of the
    representatives: entries i and i' form a pair when x[i'] is -x[i] bit
    for bit and x[i] != 0, matched in index order among the entries of equal
    magnitude (the k-th positive with the k-th negative), the representative
    being the positive one; every other entry (+0, -0, an unmatched one) is a
    singleton, its own representative, with mirror -1. Mirror pixels share n
    and n - 1 bit for bit, since (-x)^2 = x^2."""
    x = np.asarray(x, np.float64)
    magnitude = np.abs(x)
    order = np.argsort(magnitude, kind="stable")  # index order within a magnitude
    representative, mirror = [], []
    begin = 0
    while begin < x.size:
        end = begin
        while end < x.size and magnitude[order[end]] == magnitude[order[begin]]:
            end += 1
        group = order[begin:end]
        if magnitude[group[0]] != 0.0:
            positive, negative = group[x[group] > 0.0], group[x[group] < 0.0]
            pairs = min(positive.size, negative.size)
            representative += list(positive[:pairs])
            mirror += list(negative[:pairs])
            group = np.concatenate([positive[pairs:], negative[pairs:]])
        representative += list(group)
        mirror += [-1] * group.size
        begin = end
    representative = np.array(representative, np.int64)
    mirror = np.array(mirror, np.int64)
    by_index = np.argsort(representative, kind="stable")
    return representative[by_index], mirror[by_index]


def fold_factor(l, m):
    """F = n_l n_m / (N_rc N_cc), N_rc and N_cc the classes of l and m
    (:func:`axis_classes`), as engine XA's routing forms it (a double
    quotient); ``None`` for a grid without a pixel."""
    rows, columns = (axis_classes(x)[0].size for x in (l, m))
    if rows * columns == 0:
        return None
    return float(np.float64(len(l) * len(m)) / np.float64(rows * columns))


def kept_counts(entry, v):
    """``(samples, planes)`` of an accepted call of ``entry`` (its named
    arguments ``v``): the kept samples, rows with finite uvw and at least one
    valid polarization (as :func:`_domain` and the reference keep them), and
    the image planes (time, channel) with a kept sample."""
    valid = _valid(entry, v)[2]
    kept = valid.any(axis=-1) & np.isfinite(v["uvw"]).all(axis=-1)[:, :, None]
    m_chan = v["image"].shape[1]
    plane = v["time_map"][:, None, None] * m_chan + v["frequency_map"][None, None, :]
    plane = np.broadcast_to(plane, kept.shape)[kept]
    return int(np.count_nonzero(kept)), int(np.unique(plane).size)


def expected_path(call):
    """The path that ``dft_image=fast`` gives ``call`` by its routing rule
    (dft-image-fast DESIGN 2.4): ``"declined"`` when :func:`decline_reason`
    is not ``None`` (an allocation failure, the one other decline, is never
    provoked), else ``"X"`` (engine XA) when the grid's :func:`fold_factor`
    is at least :data:`FOLD_MIN` and the call has at least
    :data:`XA_MIN_SAMPLES` (its entry's) kept samples per plane with a kept sample
    (:func:`kept_counts`), else ``"I"`` (engine IR). A call without a kept
    sample takes the engine of its grid (it writes nothing)."""
    if call.reason() is not None:
        return "declined"
    v = named(call.entry, call.args, call.kwargs)
    if fold_factor(v["l"], v["m"]) < FOLD_MIN:
        return "I"
    samples, planes = kept_counts(call.entry, v)
    return "X" if samples >= XA_MIN_SAMPLES[call.entry] * planes else "I"


# --------------------------------------------------------- the predicate
def _typed(value, dtype):
    """Whether the binding's ``array_t<T, c_style>`` takes ``value`` as it is:
    an ndarray (or subclass) of ``dtype`` in native byte order with NumPy's
    C-contiguous flag (anything else is converted into a copy, or refused)."""
    return (
        isinstance(value, np.ndarray)
        and value.dtype == dtype
        and value.flags.c_contiguous
    )


def _samples(value, dtypes):
    """Whether the binding reads ``value`` as samples in place: an ndarray (or
    subclass) of one of ``dtypes`` in native byte order, with any strides."""
    return isinstance(value, np.ndarray) and value.dtype in dtypes


def _int_argument(value):
    """Whether pybind11's ``int`` caster, with conversions, takes ``value``: a
    ``float`` (NumPy's ``float64`` included) is refused, an integer
    (``__index__``) taken, another number through ``int()``; it must fit a C
    ``int``."""
    if isinstance(value, float):
        return False
    if hasattr(type(value), "__index__"):
        number = operator.index(value)
    elif isinstance(value, str | bytes) or not (
        hasattr(type(value), "__int__") or hasattr(type(value), "__float__")
    ):
        return False
    else:
        try:
            number = int(value)
        except (TypeError, ValueError, OverflowError):
            return False
    return -(2**31) <= number < 2**31


def _valid_map(values, length, limit):
    return (
        values.ndim == 1
        and values.shape[0] == length
        and not np.any((values < 0) | (values >= limit))
    )


def _accepted(entry, v):
    """Whether the reference binding runs the call with every argument as
    given, and raises nothing (``bindings.cpp:21-261, 374-410``)."""
    image, normalization = v["image"], v["normalization"]
    if not (isinstance(image, np.ndarray) and isinstance(normalization, np.ndarray)):
        return False  # py::array converts anything else into a new array
    typed = {name: _F64 for name in ("uvw", "frequency_coord", "l", "m")}
    typed |= dict.fromkeys(("frequency_map", "time_map", "pol_map"), _I64)
    if not all(_typed(v[name], dtype) for name, dtype in typed.items()):
        return False
    if not _samples(v["weight"], (_F32, _F64)):
        return False
    if entry == IMAGE and not _samples(v["vis_data"], (_C64, _C128)):
        return False
    if not _int_argument(v["processing_function_threads"]):
        return False
    if image.ndim != 5 or normalization.shape != image.shape[:3]:
        return False
    if not (image.flags.c_contiguous and normalization.flags.c_contiguous):
        return False
    if not (image.flags.writeable and normalization.flags.writeable):
        return False
    if normalization.dtype != _F64:
        return False
    uvw, weight = v["uvw"], v["weight"]
    data = v["vis_data"] if entry == IMAGE else weight
    if uvw.ndim != 3 or uvw.shape[2] != 3 or data.ndim != 4:
        return False
    if data.shape[:2] != uvw.shape[:2] or weight.shape != data.shape:
        return False
    n_time, _, n_vis_chan, n_pol = data.shape
    m_time, m_chan, m_pol, n_l, n_m = image.shape
    if v["frequency_coord"].shape != (n_vis_chan,):
        return False
    if not (
        _valid_map(v["frequency_map"], n_vis_chan, m_chan)
        and _valid_map(v["time_map"], n_time, m_time)
        and _valid_map(v["pol_map"], n_pol, m_pol)
    ):
        return False
    l, m = v["l"], v["m"]
    if l.shape != (n_l,) or m.shape != (n_m,):
        return False
    if not (np.isfinite(l).all() and np.isfinite(m).all()):
        return False
    if not np.max(l * l, initial=0.0) + np.max(m * m, initial=0.0) < 1.0:
        return False
    return image.dtype in IMAGE_DTYPES[entry]


def _span(array):
    start = array.__array_interface__["data"][0]
    return start, start + array.nbytes


def _overlaps(entry, v):
    """Whether an output shares bytes with the other output or an input."""
    spans = {
        name: _span(v[name])
        for name in PARAMETERS[entry][:-1]
        if isinstance(v[name], np.ndarray) and v[name].nbytes
    }
    pairs = [WRITTEN] + [(o, i) for o in WRITTEN for i in spans if i not in WRITTEN]
    return any(
        a in spans
        and b in spans
        and spans[a][0] < spans[b][1]
        and spans[b][0] < spans[a][1]
        for a, b in pairs
    )


def _valid(entry, v):
    """``(re, im, valid)``: the weighted values of an accepted call and its
    valid (row, channel, polarization) values, as the reference reads them
    (``cpp:246-279``)."""
    weight = v["weight"]
    with np.errstate(invalid="ignore", over="ignore"):
        if entry == IMAGE:
            re, im = v["vis_data"].real * weight, v["vis_data"].imag * weight
            valid = ~(np.isnan(re) | np.isnan(im)) & (weight != 0)
        else:
            re, im = weight, np.zeros_like(weight)
            valid = ~np.isnan(weight) & (weight != 0)
    return re, im, valid


def _domain(entry, v):
    """:data:`RANGE`, :data:`VALUES` or ``None`` for an accepted call: the
    checks of the kept samples (rows with finite uvw, one valid polarization
    at least, as the reference keeps them, ``cpp:246-279``)."""
    weight, uvw = v["weight"], v["uvw"]
    scale = v["frequency_coord"] / C
    re, im, valid = _valid(entry, v)
    with np.errstate(invalid="ignore", over="ignore"):
        kept = valid.any(axis=-1) & np.isfinite(uvw).all(axis=-1)[:, :, None]
        u, vv, w = (uvw[:, :, i, None] * scale for i in range(3))
        if np.any(kept & ~((np.abs(u) + np.abs(vv)) + np.abs(w) < RANGE_LIMIT)):
            return RANGE
        values = valid & kept[..., None]
        finite = np.isfinite(re) & np.isfinite(im) & np.isfinite(weight)
        if np.any(values & ~finite):
            return VALUES
        m_chan = v["image"].shape[1]
        plane = (
            v["time_map"][:, None, None] * m_chan + v["frequency_map"][None, None, :]
        )
        plane = np.broadcast_to(plane, kept.shape)[kept]
        terms = np.where(values, np.abs(re) + np.abs(im), 0.0)[kept]
        for p in np.unique(plane):  # in stored order, as the samples are kept
            if np.any(np.add.accumulate(terms[plane == p], axis=0)[-1] > SUM_LIMIT):
                return VALUES
    return None


def decline_reason(entry, *args, **kwargs):
    """Why every implementation declines this call of ``entry`` (one of
    :data:`REASONS`, see the module docstring), or ``None`` when it may take
    it. Reads the arguments only."""
    try:
        v = named(entry, args, kwargs)
    except TypeError:
        return ARGS
    if not _accepted(entry, v):
        return ARGS
    if _overlaps(entry, v):
        return OVERLAP
    if v["image"].shape[3] * v["image"].shape[4] == 0:
        return EMPTY
    return _domain(entry, v)


#: The paths on which an implementation's entry ran the call itself.
TAKES = {"fast": ("I", "X"), "gpu": ("gpu",)}


def check_subset(call, fast=None, gpu=None):
    """Assert **gpu takes => fast takes => the reference runs the call as
    given, inside the domain** (:func:`decline_reason` is ``None``) for the
    paths that ``dft_image=fast`` and ``dft_image=gpu`` returned or reported
    for ``call`` (``None``: not run). "Takes" is :data:`TAKES`: not declined,
    and for the GPU not routed to the CPU either."""
    fast_takes = fast in TAKES["fast"]
    gpu_takes = gpu in TAKES["gpu"]
    reason = call.reason()
    assert not (gpu_takes and fast is not None and not fast_takes), (
        f"{call.entry}: gpu took a call that fast declined ({fast!r})"
    )
    for name, takes in (("gpu", gpu_takes), ("fast", fast_takes)):
        assert not (takes and reason is not None), (
            f"{call.entry}: {name} took a call outside the domain ({reason})"
        )


def engine_i(fast, entry, isa="best", on_decline=None, report=None, form="part"):
    """``dft_image=fast``'s engine IR for ``entry`` whatever the grid's fold,
    as the GPU imager's CPU route runs it (``gpu/dft_image.py``'s ``_cpu``;
    U-I2 (b), A P18 (b)), the one form of it in the tests: a function of a
    call's arguments that returns the path of ``fast._image_part(entry,
    *args, rows=(0, n_l), write_normalization=True, engine="I", isa=isa,
    **kwargs)`` (``form="part"``, the GPU's own; ``fast``, the module
    ``astroviper._kernels.fast.dft_image``; n_l the rows of the image
    argument, 0 where it is not 5-D: a call the module declines) or of
    ``fast._image(entry, *args, engine="I", isa=isa, **kwargs)``
    (``form="image"``: the same bits and declines, for a test that watches
    the GPU's own calls of ``_image_part``). Both forms decline, nothing
    written, what the module declines and also what ``_image`` would raise
    a ``TypeError`` for (arguments that do not bind to the reference's
    parameters, a private keyword such as ``engine`` or ``isa``), as the GPU
    imager does. ``report(path)`` (if given) is called once the path is
    known, then ``on_decline(*args, **kwargs)`` (if given; the reference
    binding, for a route that runs it) for a declined call. A test helper:
    no ``kernels`` value selects engine IR."""
    if form not in ("part", "image"):
        raise ValueError(f"form={form!r}: expected 'part' or 'image'")

    def run(*args, **kwargs):
        try:
            shape = getattr(named(entry, args, kwargs)["image"], "shape", ())
        except TypeError:  # not a call of the reference
            path = fast.DECLINED
        else:
            n_l = shape[3] if isinstance(shape, tuple) and len(shape) == 5 else 0
            route = dict(rows=(0, n_l), write_normalization=True, engine="I", isa=isa)
            if form == "image":
                path = fast._image(entry, *args, engine="I", isa=isa, **kwargs)
            else:
                path = fast._image_part(entry, *args, **route, **kwargs)
        if report is not None:
            report(path)
        if path == fast.DECLINED and on_decline is not None:
            on_decline(*args, **kwargs)
        return path

    return run


# ---------------------------------------------------------------- builder
_SMALL_ANGLE = 0.0078125  # the reference's kSmallAngle, cpp:34
W_KINDS = ("zero", "small", "large", "mixed", "true")


def _w_turns(kind, rows, tiles, u_max, rng):
    """w in wavelengths of each row for a ``kind`` of :data:`W_KINDS`, from
    the tiles' max |n - 1|: ``"small"`` puts every term on the reference's
    small-angle branch (fl(|2 pi w| max) <= 2^-7, with a factor 2 to spare),
    ``"large"`` on its full-phase branch, ``"mixed"`` a third of the rows
    each with w = 0 (and -0), small, and between the two (some tiles of a row
    on each branch), ``"true"`` w of up to a fifth of the uv extent."""
    largest, smallest = tiles.max(initial=0.0), tiles.min(initial=0.0)
    small = _SMALL_ANGLE / (2 * np.pi * largest) if largest > 0 else 1.0e3
    large = _SMALL_ANGLE / (2 * np.pi * smallest) if smallest > 0 else small
    sign = rng.choice([-1.0, 1.0], rows)
    w = {
        "zero": np.zeros(rows),
        "small": sign * rng.uniform(0.05, 0.5, rows) * small,
        "large": sign * rng.uniform(4.0, 40.0, rows) * large,
        "true": rng.uniform(-0.2, 0.2, rows) * u_max,
    }.get(kind)
    if kind == "mixed":
        w = sign * np.exp(rng.uniform(np.log(0.5 * small), np.log(2.0 * large), rows))
        w[0::3] = 0.0
        w[1::3] = sign[1::3] * rng.uniform(0.05, 0.5, w[1::3].size) * small
        w[2] = np.sqrt(small * large)  # its tiles take both branches
    if kind in ("zero", "mixed"):
        w[0::6] = -0.0
    return w


def _prior(kind, shape, dtype, rng):
    """The image before the call: zeros, random values, or random values with
    NaN, infinities, -0 and subnormals (``"special"``), or with signalling
    NaNs of several payloads (``"snan"``)."""
    image = np.zeros(shape, dtype)
    if kind == "zero":
        return image
    part = image.real.dtype
    flat = image.reshape(-1).view(part)  # both parts of a complex image
    with np.errstate(over="ignore"):
        flat[:] = rng.standard_normal(flat.size).astype(part)
    if kind == "special":
        tiny = np.finfo(part).smallest_subnormal
        specials = [np.nan, np.inf, -np.inf, -0.0, tiny, -tiny, -0.0, np.nan]
        flat[: len(specials)] = specials
    elif kind == "snan":
        payloads = {
            _F64: [0x7FF0000000000001, 0xFFF4000000000000, 0x7FF00000DEADBEEF],
            _F32: [0x7F800001, 0xFFA00000, 0x7F80BEEF],
        }[part]
        unsigned = flat.view(np.uint64 if part == _F64 else np.uint32)
        unsigned[1 : 2 * len(payloads) : 2] = payloads
    return image


def _edit(name, v, rng):
    """Apply the edit ``name`` (one of the branches below) to the arrays in place."""
    weight = v["weight"].reshape(-1, v["weight"].shape[-1])
    vis = v["vis_data"].reshape(weight.shape) if "vis_data" in v else None
    uvw = v["uvw"].reshape(-1, 3)
    if name == "weights_nan_zero":
        weight[0, 0], weight[1, :] = np.nan, np.nan
        weight[2, 1], weight[3, -1], weight[4, :] = 0.0, -0.0, 0.0
    elif name == "vis_nan":
        vis[0, 0], vis[1, -1] = complex(np.nan, 1.0), complex(1.0, np.nan)
        vis[2, :], vis[3, 1] = np.nan, complex(np.nan, np.nan)
    elif name == "vis_zero":
        vis[0, :], vis[1, -1] = 0.0, complex(0.0, -0.0)
    elif name == "uvw_nonfinite":
        uvw[0, 0], uvw[1, 2], uvw[2, 1] = np.nan, np.inf, -np.inf
    elif name == "w_signed_zero_subnormal":
        uvw[0::4, 2], uvw[1::4, 2], uvw[2::4, 2] = -0.0, 5.0e-324, -5.0e-324
    elif name == "pols_equal":  # XX = YY: one chain for both in a fast engine
        vis[:, -1], weight[:, -1] = vis[:, 0], weight[:, 0]
    elif name == "pols_equal_but_last":  # XX = YY on every sample but the last
        vis[:, -1], weight[:, -1] = vis[:, 0], weight[:, 0]
        vis[-1, -1] += 1.0
    elif name == "inf_weight_zero_vis":  # 0 * inf = NaN: skipped, not kept
        vis[0, 0], vis[1, 1], vis[2, :] = complex(0.0, 1.0), complex(1.0, 0.0), 0.0
        weight[0, 0], weight[1, 1], weight[2, :] = np.inf, np.inf, np.inf
    elif name == "values_subnormal":
        weight *= 1.0e-310
        weight[0, :] = 5.0e-324
    elif name == "narrowing_overflow":  # float32 parts narrow to inf
        vis *= 1.0e38
    elif name == "no_valid_sample":
        weight[:] = np.nan
        weight[0::2, 0] = 0.0
    elif name == "range_below":  # (|u| + |v|) + |w| = 2^50 - 2^-3 (frequency c)
        uvw[0] = (2.0**50 - 2.0**-3, 0.0, 0.0)
    # chains of a fast engine (dft_image=fast, FD 3.2.3): polarizations with
    # bitwise equal stored values share one, one stored as +-0 needs none
    elif name == "pols_all_equal":  # Stokes I or a PSF: one chain
        weight[:, 1:] = weight[:, :1]
        if vis is not None:
            vis[:, 1:] = vis[:, :1]
    elif name == "pols_cross_zero":  # XY = YX = 0 (some -0 parts) over a -0 prior
        vis[:, 1:3] = 0.0
        vis[0::3, 1], vis[1::3, 2] = complex(-0.0, 0.0), complex(0.0, -0.0)
        vis[2::3, 1:3] = complex(-0.0, -0.0)
        _negative_zero_prior(v["image"], [1, 2])
    elif name == "pols_negative_zero":  # one all -0; one = another but zero signs
        vis[:, 3] = complex(-0.0, -0.0)
        vis[0::4, 0] = complex(0.0, 1.0)
        vis[:, 1], weight[:, 1] = vis[:, 0], weight[:, 0]
        vis[0::4, 1] = complex(-0.0, 1.0)
        _negative_zero_prior(v["image"], [3])
    elif name == "pols_6_shared":  # 1 = 2 and 0 = 4, which pol_map writes alike
        vis[:, 2], weight[:, 2] = vis[:, 1], weight[:, 1]
        vis[:, 4], weight[:, 4] = vis[:, 0], weight[:, 0]
    elif name == "pols_three_chains":  # 2 = 0: three chains
        vis[:, 2], weight[:, 2] = vis[:, 0], weight[:, 0]
    elif name == "pols_equal_but_one_flag":  # equal but for one flag on one sample
        weight[:, 1:] = weight[:, :1]
        weight[len(weight) // 2, 2] = 0.0
    elif name == "pols_re_equal_im_differs":  # 3 = 0 in re on every sample, not in im
        weight[:, 3] = weight[:, 0]
        vis.real[:, 3] = vis.real[:, 0]
        vis.imag[:, 3] = vis.imag[:, 0] + 1.0
    elif name == "pols_one_part_zero":  # XY's re and YX's im +-0 on every sample
        vis.real[:, 1], vis.imag[:, 2] = 0.0, 0.0
        vis.real[1::3, 1], vis.imag[2::3, 2] = -0.0, -0.0
    else:
        raise ValueError(f"unknown edit {name!r}")


def _negative_zero_prior(image, pols):
    """Set the prior image of the image polarizations ``pols`` to -0 (both
    parts of a complex image), which only a write turns into +0."""
    image[:, :, pols] = -0.0
    if image.dtype.kind == "c":
        image.imag[:, :, pols] = -0.0


def synth(
    entry=IMAGE,
    dtype="complex128",
    n_l=12,
    n_m=10,
    cell=2.0e-3,
    l_shift=0.0,
    m_shift=0.0,
    n_time=5,
    n_baseline=8,
    n_chan=1,
    n_pol=4,
    m_time=1,
    m_chan=1,
    m_pol=None,
    pol_map=None,
    time_map=None,
    frequency_map=None,
    frequency=1.0e9,
    w="small",
    turns=8.0,
    weights="random",
    prior="zero",
    edits=(),
    threads=1,
    keywords=False,
    seed=0,
):
    """A :class:`Call` of ``entry`` on fresh arrays (deterministic in
    ``seed``): l, m as xradio forms them (``l = (i - n_l // 2) (-cell)``, so
    that the grid has exact mirror pairs, shifted by ``l_shift`` pixels;
    ``m = (j - n_m // 2) cell``, shifted by ``m_shift`` pixels), uv phases of
    up to ``turns`` turns, w of the kind ``w`` (:func:`_w_turns`),
    visibilities and weights (``"random"``, ``"equal"`` across
    polarizations, ``"ones"``), the prior image ``prior`` (:func:`_prior`)
    and then the ``edits`` (:func:`_edit`). Frequencies are
    ``frequency + k 2^20`` Hz (float32 numbers for the default). With
    ``threads=None`` the thread count is not passed; with ``keywords`` every
    argument is passed by name."""
    rng = np.random.default_rng(seed)
    m_pol = n_pol if m_pol is None else m_pol
    maps = {
        "pol_map": np.arange(n_pol) if pol_map is None else pol_map,
        "time_map": np.arange(n_time) % m_time if time_map is None else time_map,
        "frequency_map": (
            np.arange(n_chan) % m_chan if frequency_map is None else frequency_map
        ),
    }
    maps = {k: np.array(x, np.int64).reshape(-1) for k, x in maps.items()}
    l = (np.arange(n_l) - n_l // 2 + l_shift) * -cell
    m = (np.arange(n_m) - n_m // 2 + m_shift) * cell
    frequency_coord = frequency + 2.0**20 * np.arange(n_chan)
    scale = frequency_coord[0] / C
    reach = max(np.max(np.abs(l), initial=0.0), np.max(np.abs(m), initial=0.0))
    u_max = turns / (reach if reach > 0 else cell)
    rows = n_time * n_baseline
    uv = rng.uniform(-u_max, u_max, (rows, 2))
    w_turns = _w_turns(w, rows, tile_max(direction_n(l, m)[1]), u_max, rng)
    uvw = np.column_stack([uv, w_turns]).reshape(n_time, n_baseline, 3) / scale
    shape = (n_time, n_baseline, n_chan, n_pol)
    if weights == "equal":
        weight = np.repeat(rng.uniform(0.1, 2.0, shape[:3])[..., None], n_pol, axis=-1)
    elif weights == "ones":
        weight = np.ones(shape)
    else:
        weight = rng.uniform(0.1, 2.0, shape)
    image_shape = (m_time, m_chan, m_pol, n_l, n_m)
    values = {
        "image": _prior(prior, image_shape, np.dtype(dtype), rng),
        "normalization": rng.uniform(0.0, 3.0, image_shape[:3]),
    }
    if entry == IMAGE:
        values["vis_data"] = rng.standard_normal(shape) + 1j * rng.standard_normal(
            shape
        )
    values |= {
        "uvw": uvw,
        "frequency_coord": frequency_coord,
        **maps,
        "weight": weight,
        "l": l,
        "m": m,
    }
    values = {p: values[p] for p in PARAMETERS[entry] if p in values}
    for name in edits:
        _edit(name, values, rng)
    if threads is not None:
        values["processing_function_threads"] = threads
    return Call(entry, values, 0 if keywords else None)


#: The shared corpus: ``name -> synth() keyword arguments``. Every call is in
#: the domain (:func:`decline_reason` is ``None``); ``w`` names the w kind
#: that ``test_dft_image_twin`` checks against the paths the call takes.
CORPUS = {
    # the four image dtypes x each w evaluation of the reference
    **{
        f"{d}_{w}": dict(dtype=d, w=w)
        for d in ("complex128", "complex64", "float64", "float32")
        for w in W_KINDS[:4]
    },
    "complex64_true": dict(dtype="complex64", w="true"),
    # the uv sampling (the point spread function)
    "uv_float64_zero_equal": dict(entry=UV, dtype="float64", w="zero", weights="equal"),
    "uv_float32_zero": dict(entry=UV, dtype="float32", w="zero", n_pol=2),
    "uv_float64_small": dict(entry=UV, dtype="float64", w="small", n_pol=2),
    "uv_float32_large": dict(entry=UV, dtype="float32", w="large", n_pol=1),
    "uv_float64_mixed": dict(entry=UV, dtype="float64", w="mixed", weights="equal"),
    "uv_float32_true": dict(entry=UV, dtype="float32", w="true", n_pol=2),
    "uv_pol_repeated": dict(
        entry=UV, dtype="float64", w="mixed", n_pol=3, m_pol=2, pol_map=(1, 0, 1)
    ),
    "uv_planes": dict(
        entry=UV, dtype="float64", w="true", n_chan=3, m_chan=2, frequency_map=(1, 0, 1)
    ),
    "uv_weights_nan_zero": dict(
        entry=UV, dtype="float64", w="mixed", edits=("weights_nan_zero",)
    ),
    "uv_shape_7x131": dict(
        entry=UV, dtype="float32", w="mixed", n_l=7, n_m=131, n_pol=2, n_time=3
    ),
    # polarizations: 1, 2, 3, 6; permuted, reversed, partial, repeated, collapsing
    "pol1": dict(w="mixed", n_pol=1),
    "pol2": dict(w="true", n_pol=2),
    "pol3": dict(dtype="complex64", w="small", n_pol=3),
    "pol4_permuted": dict(w="mixed", pol_map=(3, 1, 0, 2)),
    "pol4_reversed": dict(dtype="float64", w="large", pol_map=(3, 2, 1, 0)),
    "pol6_repeated": dict(w="mixed", n_pol=6, m_pol=4, pol_map=(0, 1, 1, 3, 0, 2)),
    "pol_partial": dict(w="mixed", n_pol=2, m_pol=4, pol_map=(3, 0), prior="random"),
    "pol_collapse": dict(dtype="complex64", w="large", m_pol=2, pol_map=(0, 0, 1, 1)),
    # dft_image=gpu (L10): the order of the adds into one image polarization
    # (a prior image, or three into one), chains equal on all samples but one
    "pol_collapse_prior": dict(
        dtype="complex64", w="mixed", m_pol=2, pol_map=(0, 0, 1, 1), prior="random"
    ),
    "pol_three_to_one": dict(w="small", n_pol=3, m_pol=1, pol_map=(0, 0, 0)),
    "pols_equal_but_last": dict(
        w="mixed", weights="equal", edits=("pols_equal_but_last",)
    ),
    # planes and channels
    "planes_2x3": dict(
        w="mixed",
        m_time=2,
        m_chan=3,
        n_time=4,
        n_chan=3,
        time_map=(0, 1, 1, 0),
        frequency_map=(2, 0, 2),
    ),
    "channels_collapsed": dict(w="small", n_chan=4, n_time=3),
    "channels_cube": dict(dtype="complex64", w="true", n_chan=3, m_chan=3, n_time=3),
    # skipped and special samples and values
    "weights_nan_zero": dict(w="mixed", edits=("weights_nan_zero",)),
    "vis_nan": dict(w="mixed", edits=("vis_nan",)),
    "vis_zero": dict(dtype="complex64", w="small", edits=("vis_zero",)),
    "uvw_nonfinite": dict(w="mixed", edits=("uvw_nonfinite",)),
    "w_signed_zero_subnormal": dict(w="zero", edits=("w_signed_zero_subnormal",)),
    "pols_equal": dict(w="mixed", weights="equal", edits=("pols_equal",)),
    "inf_weight_zero_vis": dict(w="small", edits=("inf_weight_zero_vis",)),
    "values_subnormal": dict(w="mixed", edits=("values_subnormal",)),
    "narrowing_overflow_complex64": dict(
        dtype="complex64", w="mixed", edits=("narrowing_overflow",)
    ),
    "narrowing_overflow_float32": dict(
        dtype="float32", w="zero", edits=("narrowing_overflow",)
    ),
    "no_valid_sample": dict(w="mixed", edits=("no_valid_sample",)),
    "rows_1": dict(w="small", n_time=1, n_baseline=1),
    "rows_23": dict(w="mixed", n_time=1, n_baseline=23),
    "rows_none": dict(w="zero", n_time=0),
    # prior images
    "prior_special_complex128": dict(w="mixed", prior="special"),
    "prior_special_complex64": dict(dtype="complex64", w="small", prior="special"),
    "prior_special_float32": dict(dtype="float32", w="large", prior="special"),
    "prior_snan_float64": dict(dtype="float64", w="mixed", prior="snan"),
    "prior_snan_complex64": dict(dtype="complex64", w="zero", prior="snan"),
    "prior_random_complex128": dict(w="true", prior="random"),
    # image shapes and grids
    "shape_1x1": dict(w="small", n_l=1, n_m=1),
    "shape_5x3": dict(w="mixed", n_l=5, n_m=3),
    "shape_33x17": dict(w="mixed", n_l=33, n_m=17, n_time=4),
    "shape_7x131": dict(dtype="complex64", w="mixed", n_l=7, n_m=131, n_time=3),
    "shape_20x70": dict(w="large", n_l=20, n_m=70, n_time=3),
    "shape_64x64": dict(
        w="mixed", n_l=64, n_m=64, n_time=4, n_baseline=10, cell=1.0e-3
    ),
    "shape_81x79": dict(
        dtype="complex64", w="true", n_l=81, n_m=79, n_time=2, cell=1.0e-3
    ),
    "shape_17x200": dict(
        dtype="float64", w="mixed", n_l=17, n_m=200, n_time=2, cell=1.0e-3
    ),
    "off_centre": dict(w="mixed", l_shift=0.3),
    # phases and fields
    "turns_6e6": dict(w="large", turns=6.0e6),
    "range_below": dict(w="small", frequency=C, n_chan=1, edits=("range_below",)),
    "wide_field": dict(w="true", n_l=33, n_m=33, cell=0.02, n_time=3),
    "near_horizon": dict(w="mixed", cell=float(np.sqrt(0.999 / 61.0))),
    # thread counts and call forms (no bit depends on them)
    "threads_0": dict(w="mixed", threads=0),
    "threads_minus_1": dict(w="mixed", threads=-1),
    "threads_24": dict(w="mixed", threads=24),
    "threads_bool": dict(w="small", threads=True),
    "threads_numpy": dict(w="small", threads=np.int64(3)),
    "threads_default": dict(w="large", threads=None),
    "keywords": dict(dtype="complex64", w="mixed", threads=2, keywords=True),
    # chains (dft_image=fast, L9 S1.3; FD 9.1 item 10): one chain for a PSF
    # with equal weights or for Stokes I, none for XY = YX = 0 or an all -0
    # polarization (written over a -0 prior), values equal up to zero signs,
    # equal values that pol_map sends to one image polarization, 3 chains
    "chains_uv_psf_float32": dict(
        entry=UV, dtype="float32", w="zero", weights="equal", edits=("pols_all_equal",)
    ),
    "chains_uv_one_flag": dict(
        entry=UV, dtype="float64", w="zero", edits=("pols_equal_but_one_flag",)
    ),
    "chains_stokes_i": dict(w="zero", edits=("pols_all_equal",)),
    "chains_stokes_i_float64": dict(
        dtype="float64", w="mixed", edits=("pols_all_equal",)
    ),
    "chains_cross_zero": dict(w="zero", edits=("pols_cross_zero",)),
    "chains_cross_zero_float32": dict(
        dtype="float32", w="mixed", edits=("pols_cross_zero",)
    ),
    "chains_negative_zero": dict(
        dtype="complex64", w="mixed", edits=("pols_negative_zero",)
    ),
    "chains_pol6_shared": dict(
        w="zero",
        n_pol=6,
        m_pol=4,
        pol_map=(0, 1, 1, 3, 0, 2),
        prior="random",
        edits=("pols_6_shared",),
    ),
    "chains_three": dict(w="zero", edits=("pols_three_chains",)),
    # chains compare both parts and zero-test both (L9 S1 review, round 1): a
    # polarization equal to an earlier one in re but not in im, and one whose
    # re (another whose im) is +-0 on every sample while the other part is not
    "chains_re_equal_im_differs": dict(w="zero", edits=("pols_re_equal_im_differs",)),
    "chains_re_equal_im_differs_float64": dict(
        dtype="float64", w="mixed", edits=("pols_re_equal_im_differs",)
    ),
    "chains_one_part_zero": dict(w="zero", edits=("pols_one_part_zero",)),
    "chains_one_part_zero_complex64": dict(
        dtype="complex64", w="mixed", edits=("pols_one_part_zero",)
    ),
}


def _seed(name):
    return zlib.crc32(name.encode())


def case(name):
    """The :data:`CORPUS` case ``name`` as a fresh :class:`Call`."""
    return synth(**CORPUS[name], seed=_seed(name))


# ------------------------------------------------------------- folding cases
_FOLDING_COUNTS = [
    (1, "zero"),
    (1, "large"),
    (255, "zero"),
    (256, "zero"),
    (257, "zero"),
    (385, "zero"),
    (127, "large"),
    (128, "large"),
    (129, "large"),
    (255, "large"),
    (256, "large"),
    (257, "large"),
    (385, "large"),
    (385, "mixed"),
    (600, "mixed"),
]
#: The folding corpus (``name -> synth() keyword arguments``; names disjoint
#: from :data:`CORPUS`'s), for engine XA of ``dft_image=fast`` (dft-image-fast
#: DESIGN 9.2): every call is in the domain and within the corpus's size
#: rules; every grid but those of the last group is centred (as xradio and
#: the unit tests form l and m), so that its fold factor is at least
#: :data:`FOLD_MIN` (``"fold_exactly_3_12x7"``: 3 exactly).
FOLD_CASES = {
    # centred grids: even and odd, square and rectangular
    "even_16x16_mixed": dict(n_l=16, n_m=16, w="mixed"),
    "odd_15x15_mixed": dict(n_l=15, n_m=15, w="mixed"),
    "even_odd_20x15_small": dict(n_l=20, n_m=15, w="small"),
    "odd_even_17x12_large": dict(n_l=17, n_m=12, w="large"),
    "even_64x64_zero": dict(
        n_l=64, n_m=64, w="zero", n_time=4, n_baseline=10, cell=1.0e-3
    ),
    "odd_33x33_true": dict(n_l=33, n_m=33, w="true", n_time=3, cell=1.0e-3),
    "shape_7x131_c64_mixed": dict(
        dtype="complex64", n_l=7, n_m=131, w="mixed", n_time=3
    ),
    "fold_exactly_3_12x7": dict(n_l=12, n_m=7, w="mixed"),
    # the other image dtypes, each w kind
    "c64_zero": dict(dtype="complex64", n_l=16, n_m=15, w="zero"),
    "c64_mixed": dict(dtype="complex64", n_l=16, n_m=15, w="mixed"),
    "f64_small": dict(dtype="float64", n_l=15, n_m=16, w="small"),
    "f32_large": dict(dtype="float32", n_l=15, n_m=16, w="large"),
    "f32_true": dict(dtype="float32", n_l=16, n_m=16, w="true"),
    # polarizations: 1 and 2; one chain (Stokes I), none (XY = YX = 0 over a
    # -0 prior), a map that collapses them, over a prior image
    "pols_1": dict(n_l=16, n_m=16, w="mixed", n_pol=1),
    "pols_2": dict(n_l=16, n_m=16, w="true", n_pol=2),
    "chains_one": dict(n_l=16, n_m=16, w="mixed", edits=("pols_all_equal",)),
    "chains_none_cross": dict(n_l=16, n_m=16, w="zero", edits=("pols_cross_zero",)),
    "pols_collapse_prior": dict(
        dtype="complex64",
        n_l=16,
        n_m=16,
        w="mixed",
        m_pol=2,
        pol_map=(0, 0, 1, 1),
        prior="random",
    ),
    # the uv sampling, w = 0 and w != 0 (the four slots of its N part)
    "uv_zero_equal": dict(
        entry=UV, dtype="float64", n_l=16, n_m=16, w="zero", weights="equal"
    ),
    "uv_f32_mixed": dict(entry=UV, dtype="float32", n_l=16, n_m=15, w="mixed", n_pol=2),
    "uv_small": dict(entry=UV, dtype="float64", n_l=15, n_m=15, w="small", n_pol=2),
    "uv_large_pol1": dict(
        entry=UV, dtype="float64", n_l=15, n_m=16, w="large", n_pol=1
    ),
    "uv_true_psf": dict(
        entry=UV,
        dtype="float32",
        n_l=16,
        n_m=16,
        w="true",
        weights="equal",
        edits=("pols_all_equal",),
    ),
    # samples per plane at engine XA's block boundaries (w = 0: blocks of
    # 256; w != 0: blocks of 128; mixed: a third with w = 0)
    **{
        f"count_{count}_{w}": dict(n_l=14, n_m=13, w=w, n_time=1, n_baseline=count)
        for count, w in _FOLDING_COUNTS
    },
    "uv_count_257_zero": dict(
        entry=UV,
        dtype="float64",
        n_l=14,
        n_m=13,
        w="zero",
        n_pol=1,
        n_time=1,
        n_baseline=257,
    ),
    "uv_count_129_large": dict(
        entry=UV,
        dtype="float64",
        n_l=14,
        n_m=13,
        w="large",
        n_pol=1,
        n_time=1,
        n_baseline=129,
    ),
    "uv_count_385_mixed": dict(
        entry=UV,
        dtype="float32",
        n_l=14,
        n_m=13,
        w="mixed",
        n_pol=2,
        n_time=1,
        n_baseline=385,
    ),
    # planes (one without a sample), skipped samples, w = -0 (a w = 0 sample)
    # and subnormal w (w != 0), subnormal values, prior images
    "planes_six": dict(
        n_l=16,
        n_m=15,
        w="mixed",
        m_time=2,
        m_chan=3,
        n_time=4,
        n_chan=3,
        time_map=(0, 1, 1, 0),
        frequency_map=(2, 0, 2),
    ),
    "skipped_samples": dict(n_l=16, n_m=16, w="mixed", edits=("weights_nan_zero",)),
    "w_minus_zero_subnormal": dict(
        n_l=16, n_m=16, w="zero", edits=("w_signed_zero_subnormal",)
    ),
    "subnormal_values": dict(n_l=16, n_m=16, w="mixed", edits=("values_subnormal",)),
    "prior_c64": dict(dtype="complex64", n_l=16, n_m=16, w="true", prior="random"),
    "prior_f32": dict(dtype="float32", n_l=15, n_m=15, w="mixed", prior="random"),
    # w (n - 1) of up to 30 turns (a wide field); pixels near the horizon
    # (l^2 + m^2 = 0.999 at the corners)
    "wide_field_30_turns": dict(
        n_l=33, n_m=33, cell=0.02, w="true", turns=450.0, n_time=3
    ),
    "horizon_33x33": dict(
        n_l=33, n_m=33, cell=float(np.sqrt(0.999 / 512.0)), w="mixed", n_time=3
    ),
    # closer still (0.99999: kappa ~ 1e5, where the rounding of n alone can
    # exceed the bound's other terms)
    "horizon_33x33_deep": dict(
        n_l=33, n_m=33, cell=float(np.sqrt(0.99999 / 512.0)), w="mixed", n_time=3
    ),
    # grids that fold on one axis (F ~ 1.8) or on none (F = 1), and the
    # corpus's 12 x 10 grid (F = 2.86): engine IR's
    "one_axis_m_shifted": dict(n_l=16, n_m=16, w="mixed", m_shift=0.3),
    "l_shifted_0_3_px": dict(n_l=16, n_m=16, w="mixed", l_shift=0.3),
    "no_fold": dict(n_l=16, n_m=15, w="mixed", l_shift=0.3, m_shift=0.3),
    "grid_12x10": dict(w="mixed"),
}


def fold_case(name):
    """The :data:`FOLD_CASES` case ``name`` as a fresh :class:`Call`."""
    return synth(**FOLD_CASES[name], seed=_seed(name))


# ----------------------------------------------------------------- declines
@dataclasses.dataclass(frozen=True)
class Decline:
    """A call that every implementation declines: ``make`` builds it from a
    fresh :func:`decline_base` of ``entry``; ``reason`` is the predicate's,
    ``label`` what the reference does; for :data:`RAISES`, ``error`` is the
    exception's type name and a regular expression of its message (``None``:
    any)."""

    make: object
    reason: str
    label: str
    error: tuple = ()
    entry: str = IMAGE


def decline_base(entry=IMAGE):
    """The base call of the declines: complex128 (float64 for the uv
    sampling), w on small-angle tiles, 12 x 10 pixels, two channels into one,
    24 samples, frequencies that float32 holds exactly."""
    dtype = "complex128" if entry == IMAGE else "float64"
    params = dict(entry=entry, dtype=dtype, n_time=3, n_baseline=4, n_chan=2)
    return synth(**params, seed=_seed(f"decline {entry}"))


def _with(**changes):
    """A ``make`` that replaces values of the base call: ``name=f`` by
    ``f(value)`` if ``f`` is callable, else by ``f``."""

    def make(c):
        new = {k: f(c.values[k]) if callable(f) else f for k, f in changes.items()}
        return c.replace(**new)

    return make


def _at(index, value):
    """``f(array)``: a copy of the array with ``array[index] = value``."""

    def f(array):
        array = array.copy()
        array[index] = value
        return array

    return f


def _read_only(array):
    array = array.copy()
    array.setflags(write=False)
    return array


def _strided(array):
    strided = np.empty((*array.shape, 2), array.dtype)[..., 0]
    strided[...] = array
    return strided


def _aliased(name, target):
    """A ``make``: the base call with ``name``'s values in a view of the
    bytes of ``target`` (a C-contiguous float64 array)."""

    def make(c):
        source = c.values[name]
        view = c.values[target].reshape(-1).view(np.float64)[: source.size]
        view[...] = source.reshape(-1)
        return c.replace(**{name: view.reshape(source.shape)})

    return make


def _empty(axis):
    def make(c):
        shape = list(c.values["image"].shape)
        shape[axis] = 0
        image = np.zeros(shape, c.values["image"].dtype)
        return c.replace(image=image, **{"lm"[axis - 3]: np.zeros(0)})

    return make


def _range(row, uvw):
    """The base call at frequency c (a scale of exactly 1) with one row's
    uvw replaced."""
    return _with(uvw=_at((0, row), uvw), frequency_coord=np.full(2, C))


def _call_form(**form):
    return lambda c: dataclasses.replace(c, **form)


_RT, _TE = "RuntimeError", ("TypeError", None)
_C16 = np.complex128
#: The decline corpus: ``name -> Decline``. The reasons are
#: :func:`decline_reason`'s; the labels are checked against the reference.
DECLINES = {
    # the binding's RuntimeErrors (its test_binding_validation and more)
    "image_4d": Decline(_with(image=lambda x: x[0]), ARGS, RAISES, (_RT, "5-D")),
    # (the dtype messages: main's dtype_error, processing_functions/include)
    "image_int64": Decline(
        _with(image=lambda x: np.zeros(x.shape, np.int64)),
        ARGS,
        RAISES,
        (_RT, "image has wrong dtype; expected native float32, float64, complex64"),
    ),
    "image_big_endian": Decline(
        _with(image=lambda x: x.astype(">c16")),
        ARGS,
        RAISES,
        (_RT, "image has non-native byte order"),
    ),
    "image_read_only": Decline(
        _with(image=_read_only), ARGS, RAISES, (_RT, "writable")
    ),
    "image_not_c_contiguous": Decline(
        _with(image=lambda x: np.zeros(x.shape[::-1], _C16).T),
        ARGS,
        RAISES,
        (_RT, "C-contiguous"),
    ),
    "uv_image_complex": Decline(
        _with(image=lambda x: np.zeros(x.shape, _C16)),
        ARGS,
        RAISES,
        (_RT, "image has wrong dtype; expected native float32 or float64 "),
        UV,
    ),
    "normalization_shape": Decline(
        _with(normalization=np.zeros((1, 1, 2))),
        ARGS,
        RAISES,
        (_RT, "normalization must have"),
    ),
    "normalization_float32": Decline(
        _with(normalization=lambda x: x.astype(np.float32)),
        ARGS,
        RAISES,
        (_RT, "normalization has wrong dtype; expected native float64 "),
    ),
    "normalization_read_only": Decline(
        _with(normalization=_read_only), ARGS, RAISES, (_RT, "writable")
    ),
    "uvw_2d": Decline(
        _with(uvw=lambda x: x[..., :2].copy()), ARGS, RAISES, (_RT, "uvw must be 3-D")
    ),
    "vis_time_axis": Decline(
        _with(vis_data=lambda x: x[:2].copy(), weight=lambda x: x[:2].copy()),
        ARGS,
        RAISES,
        (_RT, "same time and baseline axes"),
    ),
    "weight_shape": Decline(
        _with(weight=lambda x: x[..., :1].copy()),
        ARGS,
        RAISES,
        (_RT, "weight must have the shape"),
    ),
    "frequency_length": Decline(
        _with(frequency_coord=lambda x: x[:1].copy()),
        ARGS,
        RAISES,
        (_RT, "frequency_coord must"),
    ),
    "frequency_map_outside": Decline(
        _with(frequency_map=_at(1, 1)), ARGS, RAISES, (_RT, "outside the image axis")
    ),
    "time_map_negative": Decline(
        _with(time_map=_at(1, -1)), ARGS, RAISES, (_RT, "outside the image axis")
    ),
    "pol_map_length": Decline(
        _with(pol_map=lambda x: x[:3].copy()), ARGS, RAISES, (_RT, "pol_map")
    ),
    "l_hemisphere": Decline(
        _with(l=lambda x: x * 100.0), ARGS, RAISES, (_RT, "hemisphere")
    ),
    "l_nan": Decline(_with(l=_at(3, np.nan)), ARGS, RAISES, (_RT, "l must be finite")),
    "m_length": Decline(
        _with(m=lambda x: x[:-1].copy()), ARGS, RAISES, (_RT, "image column")
    ),
    # the samples are single or double precision, never converted
    "vis_float64": Decline(
        _with(vis_data=lambda x: x.real.copy()),
        ARGS,
        RAISES,
        (_RT, "vis_data has wrong dtype; expected native complex64 or complex128 "),
    ),
    "vis_big_endian": Decline(
        _with(vis_data=lambda x: x.astype(">c16")),
        ARGS,
        RAISES,
        (_RT, "vis_data has non-native byte order"),
    ),
    "weight_int64": Decline(
        _with(weight=lambda x: x.astype(np.int64)),
        ARGS,
        RAISES,
        (_RT, "weight has wrong dtype; expected native float32 or float64 "),
    ),
    "uv_weight_big_endian": Decline(
        _with(weight=lambda x: x.astype(">f8")),
        ARGS,
        RAISES,
        (_RT, "weight has non-native byte order"),
        UV,
    ),
    # pybind11's TypeErrors: uvw is never converted; names; the thread count
    "uvw_float32": Decline(
        _with(uvw=lambda x: x.astype(np.float32)), ARGS, RAISES, _TE
    ),
    "map_float64": Decline(
        _with(pol_map=lambda x: x.astype(np.float64)), ARGS, RAISES, _TE
    ),
    "keyword_isa": Decline(_call_form(extra_kwargs={"isa": "best"}), ARGS, RAISES, _TE),
    "keyword_engine": Decline(
        _call_form(extra_kwargs={"engine": "I"}), ARGS, RAISES, _TE
    ),
    "too_many_positional": Decline(
        _call_form(positional=12, extra_args=(1,)), ARGS, RAISES, _TE
    ),
    "argument_missing": Decline(
        lambda c: dataclasses.replace(
            c, values={k: x for k, x in c.values.items() if k != "m"}
        ),
        ARGS,
        RAISES,
        _TE,
    ),
    "argument_repeated": Decline(
        lambda c: dataclasses.replace(c, extra_kwargs={"l": c.values["l"]}),
        ARGS,
        RAISES,
        _TE,
    ),
    "threads_float": Decline(_with(processing_function_threads=1.0), ARGS, RAISES, _TE),
    "threads_str": Decline(_with(processing_function_threads="1"), ARGS, RAISES, _TE),
    "threads_too_large": Decline(
        _with(processing_function_threads=2**31), ARGS, RAISES, _TE
    ),
    # pybind11 converts these into copies of the same values
    "maps_int32": Decline(
        _with(
            **dict.fromkeys(
                ("frequency_map", "time_map", "pol_map"), lambda x: x.astype(np.int32)
            )
        ),
        ARGS,
        CONVERTS,
    ),
    "l_list": Decline(_with(l=lambda x: x.tolist()), ARGS, CONVERTS),
    "frequency_float32": Decline(
        _with(frequency_coord=lambda x: x.astype(np.float32)), ARGS, CONVERTS
    ),
    "m_not_contiguous": Decline(_with(m=_strided), ARGS, CONVERTS),
    "l_big_endian": Decline(_with(l=lambda x: x.astype(">f8")), ARGS, CONVERTS),
    "uv_frequency_list": Decline(
        _with(frequency_coord=lambda x: x.tolist()), ARGS, CONVERTS, (), UV
    ),
    # an output sharing bytes with the other output or with an input
    "image_aliases_weight": Decline(_aliased("weight", "image"), OVERLAP, ALIASED),
    "normalization_aliases_image": Decline(
        _aliased("normalization", "image"), OVERLAP, ALIASED
    ),
    "image_aliases_l": Decline(_aliased("l", "image"), OVERLAP, ALIASED),
    "uv_normalization_aliases_uvw": Decline(
        _aliased("normalization", "uvw"), OVERLAP, ALIASED, (), UV
    ),
    # no pixel
    "n_l_zero": Decline(_empty(3), EMPTY, RUNS),
    "uv_n_l_zero": Decline(_empty(3), EMPTY, RUNS, (), UV),
    "n_m_zero": Decline(_empty(4), EMPTY, RUNS),
    # the range of the kept samples
    "range_at": Decline(_range(0, (2.0**49, 2.0**48, 2.0**48)), RANGE, RUNS),
    "w_at": Decline(_range(1, (0.0, 0.0, -(2.0**50))), RANGE, RUNS),
    "uv_range_at": Decline(_range(0, (2.0**49, -(2.0**49), 0.0)), RANGE, RUNS, (), UV),
    "frequency_nan": Decline(_with(frequency_coord=_at(1, np.nan)), RANGE, RUNS),
    "frequency_inf": Decline(_with(frequency_coord=_at(1, np.inf)), RANGE, RUNS),
    # the values of the kept samples
    "weight_inf": Decline(_with(weight=_at((0, 0, 0, 0), np.inf)), VALUES, RUNS),
    "vis_part_inf": Decline(
        _with(vis_data=_at((0, 0, 0, 1), complex(np.inf, 1.0))), VALUES, RUNS
    ),
    "value_overflow": Decline(
        _with(
            vis_data=_at((0, 0, 0, 1), 1.0e200 + 1.0e200j),
            weight=_at((0, 0, 0, 1), 1.0e200),
        ),
        VALUES,
        RUNS,
    ),
    "sum_above": Decline(
        _with(
            vis_data=_at((0, 0, 0, 0), 1.0 + 0.0j), weight=_at((0, 0, 0, 0), 2.0**1001)
        ),
        VALUES,
        RUNS,
    ),
    "uv_weight_inf": Decline(
        _with(weight=_at((0, 0, 0, 0), -np.inf)), VALUES, RUNS, (), UV
    ),
    "uv_sum_above": Decline(
        _with(weight=_at((0, 0, 0, 0), 2.0**1001)), VALUES, RUNS, (), UV
    ),
}


def decline(name):
    """The :data:`DECLINES` call ``name`` (a fresh :class:`Call`) and its
    :class:`Decline`."""
    d = DECLINES[name]
    return d.make(decline_base(d.entry)), d
