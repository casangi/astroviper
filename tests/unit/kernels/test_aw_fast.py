"""Tests of the fast gridder with beams (``kernels="aw=fast"``).

The oracle is the reference kernel, on the calls of ``aw_cases.py``. One test compares with an
independent interferometer, and one runs the gridders with the fast kernel.
"""

import json
from functools import partial

import numpy as np
import pytest

from astroviper._kernels import impl
from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_grid import (
    aw_projection_degrid,
)
from tests.unit.kernels import aw_cases as aw
from tests.unit.kernels.conftest import OPTIONS
from tests.unit.processing_functions.imaging.gridders import (
    layered_gridder_cases as layered,
)
from tests.unit.processing_functions.imaging.gridders.aw_projection.aw_projection_test_data import (
    kernel_arguments,
    table_case,
    visibilities_of,
)
from tests.unit.processing_functions.imaging.mosaic_test_data import exact_responses

ext = pytest.importorskip(
    "astroviper._kernels.fast.aw._aw_fast_ext",
    reason="the fast kernels are not built",
    exc_type=ModuleNotFoundError,
)
ENTRIES = (aw.GRID, aw.DEGRID)
FAST = [impl("aw", entry, "fast", isa=OPTIONS["isa"]) for entry in ENTRIES]
GENERIC = [impl("aw", entry, "fast", isa="generic") for entry in ENTRIES]
BOTH_DTYPES = pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
JONES, ROUND = "circular receptors", "round beam, two channels"
#: Without the w term all samples have the same node of w'.
ONE_NODE = "some elements, one layer"


def _rms(values):
    return np.sqrt(np.mean(np.abs(values) ** 2))


@BOTH_DTYPES
@pytest.mark.parametrize("name", aw.CASES)
def test_agrees_with_the_reference(name, dtype):
    call = aw.make_call(name, dtype)
    actual = aw.results(FAST, call)
    aw.assert_agrees(actual, aw.reference(call), call)
    for one, other in zip(aw.results(GENERIC, call), actual, strict=True):
        np.testing.assert_array_equal(one, other)


@BOTH_DTYPES
@pytest.mark.parametrize(
    "name, n_repeat", [(JONES, 100), (ONE_NODE, 100), (ROUND, 500)]
)
def test_bits_do_not_depend_on_the_threads(name, n_repeat, dtype):
    """A layer has many more samples than a thread of the degridder takes at a time and than
    are calculated together, also with the same node of w'. With the round beam it has several
    batches of them. A cell gets the sum of about 1500 samples, whose rounding is that of the
    reference."""
    call = aw.make_call(name, dtype, n_repeat)
    expected = aw.results(FAST, call)
    reference = aw.reference(call, processing_function_threads=3)
    if dtype == np.complex64:
        exact = aw.reference(
            aw.in_double_precision(call), processing_function_threads=3
        )
        for values in (0, 2):  # the grid and the visibilities
            error, of_reference = (
                _rms(result[values] - exact[values]) for result in (expected, reference)
            )
            assert error < 1.3 * of_reference
    else:
        aw.assert_agrees(expected, reference, call)
    for threads in (0, 1, 2, 3, 3, 7):
        many = aw.results(FAST, call, processing_function_threads=threads)
        for one, other in zip(many, expected, strict=True):
            np.testing.assert_array_equal(one, other)


@pytest.mark.parametrize("name", [JONES, "linear receptors", ROUND])
def test_a_wide_kernel(name):
    """Four times as many cells along each axis. All samples have nearly the same w'. There are
    more of them than are calculated together with as many cells."""
    shared = aw.make_call(name, n_repeat=10).shared
    shared["uvw"][..., 2] = 40.0
    changes = {"uvw": shared["uvw"], "cell_uv": shared["cell_uv"] / 4}
    call = aw.make_call(name, np.complex128, 10, **changes)
    aw.assert_agrees(aw.results(FAST, call), aw.reference(call), call)


@pytest.mark.parametrize("name", [JONES, ROUND])
def test_a_kernel_at_the_edge_of_the_grid(name):
    """What a small grid has not is at its other edge, down to a grid that is as wide as the
    table."""
    n_uv = aw.make_call(name).grid.shape[-2:]
    with pytest.raises(ValueError, match="cells of the uv grid") as error:
        aw.results(FAST, aw.make_call(name, n_uv=(5, 5)))
    words = str(error.value).split()
    width = int(words[5]), int(words[7])
    for n_u, n_v in (width, (width[0] + 1, n_uv[1]), (n_uv[0], width[1] + 9)):
        call = aw.make_call(name, np.complex128, n_uv=(n_u, n_v))
        aw.assert_agrees(aw.results(FAST, call), aw.reference(call), call)
        for one, other in zip(
            aw.results(FAST, call, processing_function_threads=3),
            aw.results(FAST, call),
            strict=True,
        ):
            np.testing.assert_array_equal(one, other)


@pytest.mark.parametrize("name", aw.CASES)
def test_only_the_cells_of_the_samples_are_read_and_written(name):
    """NaN in all other cells of a grid stay there, and change no visibility."""
    call = aw.make_call(name)
    # The degridder reads for all samples, those without a weight, too.
    call.visibility = np.nan_to_num(call.visibility, nan=1.0)
    call.weight = np.ones_like(call.weight)
    call.grid[:] = 0
    touched = np.abs(aw.reference(call)[0]).sum(axis=2, keepdims=True) > 0
    untouched = np.broadcast_to(~touched, call.grid.shape)
    assert 0.1 < untouched.mean() < 1
    expected = aw.degrid_all_layers(FAST[1], call)
    call.grid[untouched] = np.nan
    call.model = np.where(untouched, call.grid, call.model)
    grid = aw.grid_all_layers(FAST[0], call)[0]
    np.testing.assert_array_equal(np.isnan(grid), untouched)
    np.testing.assert_array_equal(aw.degrid_all_layers(FAST[1], call), expected)


@pytest.mark.parametrize("name", aw.CASES)
def test_the_degridder_is_the_adjoint_of_the_gridder(name):
    """``<G v, m> = <v, G* m>`` for the real parts: a sample with w < 0 counts as its
    conjugate."""
    call = aw.make_call(name, np.complex128)
    weighted = call.visibility * call.weight
    is_used = np.isfinite(weighted) & (call.weight != 0)
    weighted = np.where(is_used.all(axis=-1, keepdims=True), weighted, 0)
    call.grid[:] = call.predicted[:] = 0
    gridded = aw.grid_all_layers(FAST[0], call)[0]
    predicted = aw.degrid_all_layers(FAST[1], call)
    np.testing.assert_allclose(
        np.vdot(call.model, gridded).real,
        np.vdot(predicted, weighted).real,
        rtol=1e-11,
    )


@pytest.mark.parametrize("basis", ["circular", "linear"])
def test_visibilities_of_the_exact_interferometer(basis):
    """Sources in the beams of two antenna types, for the tolerance 1e-3 of the table."""
    case, rng = table_case(basis), np.random.default_rng(4)
    mosaic = case.mosaic
    arguments, n_uv = kernel_arguments(mosaic.ms_xdt, case.img_xds, case.aw_term_xds)
    image_center = arguments["image_center_lm"]
    pixel = -1.0 / (n_uv * arguments["cell_uv"])
    lm = rng.uniform(-0.018, 0.018, (9, 2)) + arguments["pointing_lm"].mean(axis=(0, 1))
    lm = np.round((lm - image_center) / pixel) * pixel + image_center
    responses = exact_responses(mosaic, case.tangent_point, lm)
    flux = rng.normal(size=responses.shape[-2:])
    expected = np.einsum("tbfcqs,qs->tbfc", responses, flux)
    planes = mosaic.to_correlations[arguments["plane_correlation_index"]] @ flux
    predicted = visibilities_of(
        partial(aw_projection_degrid, kernels="aw=fast"), planes, arguments, n_uv, lm
    )
    assert _rms(predicted - expected) < 2e-3 * _rms(expected)


@BOTH_DTYPES
@pytest.mark.parametrize("name", ["a_projection", "round beam", "Jones matrices"])
def test_the_gridders_run_it(name, dtype, tmp_path):
    """The images of all w layers, and the visibilities of a model."""
    case = layered.layered_case(name)
    kernels = {"selection": "aw=fast", "trace": str(tmp_path)}
    model = layered.random_model(case).astype(dtype)
    results = [
        [
            *layered.grid_images(case, case.parts, dtype=dtype, kernels=value),
            *layered.degrid_model(case, case.parts, model, kernels=value).values(),
        ]
        for value in (kernels, None)
    ]
    for actual, expected in zip(*results, strict=True):
        largest = np.abs(expected).max()
        bound = 4 * aw.BOUND[np.dtype(dtype)] * largest
        np.testing.assert_allclose(actual, expected, rtol=0, atol=bound)
    lines = [json.loads(line) for path in tmp_path.iterdir() for line in path.open()]
    of_kernel = [line for line in lines if line["kernel"] == "aw"]
    assert {line["entry"] for line in of_kernel} == set(ENTRIES)
    assert {line["path"] for line in of_kernel} == {"fast"}


def test_arrays_that_are_not_aligned(unaligned_array):
    """The grid and the visibilities have different precisions here."""
    for name in (JONES, "some elements, one layer", ROUND):
        call = aw.make_call(name, np.complex64)
        w_layer, shared = call.w_layers[0], call.shared
        other = {
            key: unaligned_array(value) if isinstance(value, np.ndarray) else value
            for key, value in shared.items()
        }
        visibility = np.ascontiguousarray(call.visibility)
        weight = np.ascontiguousarray(call.weight)
        grids, predicted = [], []
        for arguments, change in ((shared, np.copy), (other, unaligned_array)):
            for dtype in (np.complex64, np.complex128):
                grid = change(call.grid.astype(dtype))
                FAST[0](
                    grid, change(call.normalization), change(visibility),
                    change(weight), w_layer=w_layer, **arguments,
                )  # fmt: skip
                grids.append(grid)
                model = change(call.model.astype(dtype))
                vis = change(call.predicted.astype(np.complex64))
                FAST[1](vis, model, w_layer=w_layer, **arguments)
                predicted.append(vis)
        for values in (grids, predicted):
            for one, unaligned in zip(values[:2], values[2:], strict=True):
                np.testing.assert_array_equal(unaligned, one)
        np.testing.assert_allclose(predicted[0], predicted[1], rtol=0, atol=1e-5)


# --------------------------------------------------------------------------
# Calls that the reference judges
# --------------------------------------------------------------------------


def _of_one_layer(call):
    return dict(call.shared, w_layer=call.w_layers[0])


@pytest.mark.parametrize(
    "changes",
    [
        {"uvw": lambda x: x.astype(np.float32)},
        {"table": lambda x: x[..., ::2]},
        {"antenna1": lambda x: x + 9},
        {"w_layer": lambda x: np.nan},
        {"w_layer_width": lambda x: np.inf},  # beyond the end of the table: ValueError
        {"cell_uv": lambda x: x[:1]},
        {"no_such_argument": None},
    ],
)
def test_the_reference_raises_the_error_of_a_refused_call(changes):
    call = aw.make_call(JONES)
    arguments = _of_one_layer(call)
    for name, change in changes.items():
        arguments[name] = change and change(arguments[name])
    grid, normalization = call.grid.copy(), call.normalization.copy()
    predicted = call.predicted.copy()
    for number, outputs, inputs in (
        (0, (grid, normalization), (call.visibility, call.weight)),
        (1, (predicted,), (call.model,)),
    ):
        errors = []
        for entry in (impl("aw", ENTRIES[number], "ref"), FAST[number]):
            with pytest.raises((RuntimeError, ValueError, TypeError)) as error:
                entry(*outputs, *inputs, **arguments)
            errors.append((error.type, str(error.value)))
        assert errors[0] == errors[1]
    np.testing.assert_array_equal(grid, call.grid)
    np.testing.assert_array_equal(normalization, call.normalization)
    np.testing.assert_array_equal(predicted, call.predicted)


def test_an_output_that_shares_memory_with_an_input(tmp_path):
    """The reference runs the call: the results are its bits."""
    call = aw.make_call(ROUND, np.complex128)
    arguments = _of_one_layer(call)
    results = []
    for number in range(2):
        for implementation in ("ref", "fast"):
            values = np.zeros(call.grid.size + call.predicted.size, complex)
            if number == 0:
                grid = values[: call.grid.size].reshape(call.grid.shape)
                visibility = values[: call.predicted.size].reshape(call.predicted.shape)
                visibility[:] = np.nan_to_num(call.visibility)
                given = grid, call.normalization.copy(), visibility, call.weight
            else:
                model = values[-call.model.size :].reshape(call.model.shape)
                model[:] = call.model
                visibility = values[-call.predicted.size :]
                visibility = visibility.reshape(call.predicted.shape)
                given = visibility, model
            kernels = {"selection": f"aw={implementation}", "trace": str(tmp_path)}
            from astroviper._kernels import resolve

            resolve(kernels, "aw", ENTRIES[number])(*given, **arguments)
            results.append(values)
    np.testing.assert_array_equal(results[1], results[0])
    np.testing.assert_array_equal(results[3], results[2])
    lines = [json.loads(line) for path in tmp_path.iterdir() for line in path.open()]
    assert [line["path"] for line in lines] == ["ref", "declined"] * 2


def test_calls_without_a_sample():
    """No sample is in the last w layer."""
    call = aw.make_call(JONES)
    call.shared["uvw"][..., 2] *= 1e-3
    arguments = dict(call.shared, w_layer=call.w_layers[-1])
    grid, normalization = call.grid.copy(), call.normalization.copy()
    FAST[0](grid, normalization, call.visibility, call.weight, **arguments)
    np.testing.assert_array_equal(grid, call.grid)
    np.testing.assert_array_equal(normalization, call.normalization)
    visibility = call.predicted.copy()
    FAST[1](visibility, call.model, **arguments)
    np.testing.assert_array_equal(visibility, call.predicted)


def test_bind_names_what_it_does_not_have():
    from astroviper._kernels.fast import aw as module

    with pytest.raises(ValueError, match="'grid' is not an entry"):
        module.bind("grid")
    with pytest.raises(ValueError, match="avx512"):
        module.bind(aw.GRID, isa="avx512")
