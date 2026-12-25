"""Calls of the gridder with beams and of its degridder, for the tests of the implementations
(``kernels="aw=..."``).

:data:`CASES` are the mosaics on which every implementation is compared, small enough for the
reference. :func:`make_call` gives the arguments for one of them, and :func:`grid_all_layers` and
:func:`degrid_all_layers` call an implementation, given as its entry. The calls of the functions
for all w layers are in ``layered_gridder_cases.py``, beside the tests of the gridders.
"""

from functools import cache
from types import SimpleNamespace

import numpy as np

from astroviper._kernels import impl
from tests.unit.processing_functions.imaging.gridders.aw_projection.aw_projection_test_data import (
    kernel_arguments,
    lose_directions,
    make_case,
    make_table,
    random_samples,
    round_beam_case,
    table_case,
    w_layers,
)

GRID, DEGRID = "aw_projection_grid", "aw_projection_degrid"
#: The largest difference from the reference, relative to the largest value.
BOUND = {np.dtype(np.complex64): 1e-6, np.dtype(np.complex128): 1e-13}
_ALONG_TIME = """uvw time_map phase_center_lm pointing_lm antenna_axes receptor_angle
corrected_angle""".split()


def _of_table(case, **options):
    options = {"mueller_selection": range(16), "n_w_layers": 3, **options}
    case.aw_term_xds = make_table(case, **options)
    return case


#: name -> the mosaic with its table, and the changes of its arguments. All have both signs of
#: w, two beam models with squint, leakage and own receptor angles, a moved image centre and
#: another number of pixels along l than along m.
CASES = {
    "circular receptors": (lambda: table_case("circular"), {}),
    "linear receptors": (lambda: table_case("linear"), {}),
    "a pointing outside of the image": (
        lambda: _of_table(
            make_case("circular", offsets=((0.012, 0.004), (-0.011, 0.013), (0.047, 0)))
        ),
        {},
    ),
    # The data have LL and RR, and the grid has other correlations in another order.
    "some elements, one layer": (
        lambda: _of_table(
            make_case("circular"),
            mueller_selection=[0, 1, 2, 5, 10, 15],
            n_w_layers=None,
            w_term=False,
        ),
        {
            "correlation_index": [3, 0],
            "plane_correlation_index": [2, 0, 1],
            "w_term": False,
        },
    ),
    # The table has the w term, but the kernels must not take it.
    "w term left out": (lambda: table_case("linear"), {"w_term": False}),
    "round beam, two channels": (
        lambda: round_beam_case("linear", (3, 1, 2, 0), (1.09e9, 1.11e9)),
        {},
    ),
    "round beam, XX and YY": (
        lambda: round_beam_case("linear", (0, 3), (1.1e9,)),
        {},
    ),
    "round beam, two times and two channels of the grid": (
        lambda: round_beam_case("circular", (0, 1, 2, 3), (1.09e9, 1.11e9)),
        {"n_image": (2, 2)},
    ),
}


@cache
def _mosaic(name):
    return CASES[name][0]()


def make_call(
    name, dtype=np.complex64, n_repeat=1, n_uv=None, n_image=(1, 1), **changes
):
    """The arguments for one of the :data:`CASES`.

    Parameters
    ----------
    name : str
    dtype : data-type, optional
        Of the grid and the visibilities.
    n_repeat : int, optional
        The times of the mosaic so many times, each with other baselines.
    n_uv : tuple of int, optional
        Size of the uv grid, in place of that of the mosaic.
    n_image : tuple of int, optional
        The numbers of times and channels of the grid, which the data take in turn.
    **changes
        Other values of the arguments.

    Returns
    -------
    types.SimpleNamespace
        ``shared``, the arguments of both entries by name, without ``w_layer``; ``w_layers``;
        ``visibility`` and ``weight`` of the gridder, one channel of a larger chunk, and
        ``model``, the grid of the degridder, none of which can be written; ``grid``,
        ``normalization`` and ``predicted`` with small values, to which the entries add.
        Of the samples some are left out: two baselines are not finite, four antennas have no
        direction, two weights are 0 or NaN and one visibility is NaN. The baselines of the
        last time are longer than the grid.
    """
    case = _mosaic(name)
    changes = {**CASES[name][1], **changes}
    n_image = changes.pop("n_image", n_image)
    shared, own_n_uv = kernel_arguments(
        case.mosaic.ms_xdt, case.img_xds, case.aw_term_xds, changes.pop("w_term", True)
    )
    n_uv = n_uv or own_n_uv
    lose_directions(shared)
    rng = np.random.default_rng(3)
    if n_repeat > 1:
        for key in _ALONG_TIME:
            shared[key] = np.concatenate([shared[key]] * n_repeat)
        shared["uvw"] *= rng.uniform(0.3, 1.0, (*shared["uvw"].shape[:2], 1))
    shared["uvw"] = shared["uvw"].copy()
    shared["uvw"][0, 3, 1], shared["uvw"][2, 1, 2] = np.nan, np.inf
    shared["uvw"][-1, :, :2] *= 10.0
    for key, n in zip(("time_map", "frequency_map"), n_image, strict=True):
        shared[key] = np.arange(len(shared[key]))[::-1] % n
    shared["table_index"] = np.repeat(shared["table_index"], n_image[1], axis=1)
    shared |= changes
    # The entries take only C-contiguous arrays.
    for key, value in shared.items():
        if np.ndim(value):
            shared[key] = np.ascontiguousarray(value)

    shape = (*shared["uvw"].shape[:2], len(shared["frequency"]))
    n_correlation = len(shared["correlation_index"])
    chunk = random_samples(rng, (*shape[:2], 2 * shape[2], n_correlation)).astype(dtype)
    weights = rng.uniform(0.5, 1.5, (*shape[:2], 2 * shape[2], 1))
    weights = np.repeat(weights, n_correlation, axis=-1).astype(chunk.real.dtype)
    visibility, weight = chunk[:, :, ::2], weights[:, :, ::2]
    weight[0, 0, 0, 1], weight[0, 1, 0, 1], visibility[0, 2, 0, 1] = np.nan, 0, np.nan
    planes = (*n_image, len(shared["plane_correlation_index"]))
    model = random_samples(rng, (*planes, *n_uv)).astype(dtype)
    for inputs in (visibility, weight, model):
        inputs.flags.writeable = False
    return SimpleNamespace(
        shared=shared,
        w_layers=w_layers(shared),
        visibility=visibility,
        weight=weight,
        model=model,
        grid=1e-3 * random_samples(rng, model.shape).astype(dtype),
        normalization=rng.uniform(size=planes),
        predicted=1e-2 * random_samples(rng, visibility.shape).astype(dtype),
    )


def grid_all_layers(entry, call, **options):
    """Copies of the grid and the normalization to which ``entry`` added all w layers."""
    grid, normalization = call.grid.copy(), call.normalization.copy()
    for w_layer in call.w_layers:
        entry(
            grid, normalization, call.visibility, call.weight,
            w_layer=w_layer, **call.shared, **options,
        )  # fmt: skip
    return grid, normalization


def degrid_all_layers(entry, call, **options):
    """A copy of the visibilities to which ``entry`` added all w layers."""
    visibility = call.predicted.copy()
    for w_layer in call.w_layers:
        entry(visibility, call.model, w_layer=w_layer, **call.shared, **options)
    return visibility


def results(entries, call, **options):
    """The grid, the normalization and the visibilities of a call, by ``entries``, the gridder
    and the degridder."""
    grid, degrid = entries
    return (
        *grid_all_layers(grid, call, **options),
        degrid_all_layers(degrid, call, **options),
    )


def reference(call, **options):
    """The :func:`results` of the reference."""
    return results(
        [impl("aw", name, "ref") for name in (GRID, DEGRID)], call, **options
    )


def in_double_precision(call):
    """The same values in complex128."""
    values = {
        name: value.astype(np.float64 if name == "weight" else np.complex128)
        for name, value in vars(call).items()
        if name in ("visibility", "weight", "model", "grid", "predicted")
    }
    return SimpleNamespace(**{**vars(call), **values})


def assert_agrees(actual, expected, call):
    """That the :func:`results` differ from those of the reference by the :data:`BOUND`.

    In complex64 this is only true for up to some hundred samples in a cell: with more, the
    rounding of their sum is larger, in the reference, too.
    """
    before = call.grid, call.normalization, call.predicted
    names = "grid", "normalization", "visibility"
    for name, one, other, start in zip(names, actual, expected, before, strict=True):
        largest = np.abs(other).max()
        assert np.abs(other - start).max() > 0.8 * largest, name
        difference = np.abs(one - other).max() / largest
        assert difference <= BOUND.get(one.dtype, 1e-13), (name, difference)
