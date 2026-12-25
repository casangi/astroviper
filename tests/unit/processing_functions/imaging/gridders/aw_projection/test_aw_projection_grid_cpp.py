"""The C++ gridder with a beam and its degridder: the values of the NumPy functions."""

from inspect import signature

import numpy as np
import pytest

from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_grid import (
    aw_projection_degrid,
    aw_projection_degrid_numpy,
    aw_projection_grid,
    aw_projection_grid_numpy,
)
from tests.unit.processing_functions.imaging.gridders.aw_projection.aw_projection_test_data import (
    kernel_arguments,
    lose_directions,
    make_table,
    random_samples,
    round_beam_case,
    table_case,
    w_layers,
)

pytest.importorskip(
    "astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_grid_cpp"
)


def _of_mosaic(case, aw_term_xds=None, w_term=True, correlations=None, planes=None):
    """The arguments that both kernels share. Some samples are left out: baselines that are
    not finite, and antennas without a direction. The baselines of the last time are longer
    than the grid."""
    ms_xdt = case.mosaic.ms_xdt
    aw_term_xds = case.aw_term_xds if aw_term_xds is None else aw_term_xds
    arguments, n_uv = kernel_arguments(ms_xdt, case.img_xds, aw_term_xds, w_term)
    lose_directions(arguments)
    arguments["uvw"] = arguments["uvw"].copy()
    arguments["uvw"][0, 3, 1], arguments["uvw"][2, 1, 2] = np.nan, np.inf
    arguments["uvw"][-1, :, :2] *= 10.0
    if correlations is not None:
        arguments["correlation_index"] = np.array(correlations)
        arguments["plane_correlation_index"] = np.array(planes)
    return arguments, n_uv


def _selection_without_w_term():
    """The data have LL and RR, and the grid has other correlations in another order."""
    case = table_case("circular")
    table = make_table(case, mueller_selection=[0, 1, 2, 5, 10, 15], w_term=False)
    arguments, n_uv = _of_mosaic(case, table, False, [3, 0], [2, 0, 1])
    # There is one w layer. The rounding of 1500 wavelengths in w alone would be 5e-13.
    arguments["uvw"][..., 2] *= 0.1
    return arguments, n_uv


CASES = {
    "circular receptors": lambda: _of_mosaic(table_case("circular")),
    "linear receptors": lambda: _of_mosaic(table_case("linear")),
    "selection without w term": _selection_without_w_term,
    # The table has the w term, but the kernels must not take it.
    "w term left out": lambda: _of_mosaic(table_case("linear"), w_term=False),
    "round beam, two channels": lambda: _of_mosaic(
        round_beam_case("linear", (3, 1, 2, 0), (1.09e9, 1.11e9))
    ),
    "round beam, XX and YY": lambda: _of_mosaic(
        round_beam_case("linear", (0, 3), (1.1e9,))
    ),
}


def _samples(arguments, dtype):
    """Visibilities and weights as one channel of a larger chunk that cannot be changed,
    with samples that are left out."""
    rng = np.random.default_rng(3)
    shape = (*arguments["uvw"].shape[:2], len(arguments["frequency"]))
    n_correlation = len(arguments["correlation_index"])
    chunk = random_samples(rng, (*shape[:2], 2 * shape[2], n_correlation)).astype(dtype)
    weights = rng.uniform(0.5, 1.5, (*shape[:2], 2 * shape[2], 1))
    weights = np.repeat(weights, n_correlation, axis=-1).astype(chunk.real.dtype)
    visibility, weight = chunk[:, :, ::2], weights[:, :, ::2]
    weight[0, 0, 0, 1], weight[0, 1, 0, 1], visibility[0, 2, 0, 1] = np.nan, 0.0, np.nan
    visibility.flags.writeable = weight.flags.writeable = False
    return visibility, weight


def _add_all_layers(function, outputs, inputs, arguments, **options):
    """Copies of the ``outputs`` with the results of all w layers."""
    outputs = [output.copy() for output in outputs]
    for w_layer in w_layers(arguments):
        function(*outputs, *inputs, w_layer=w_layer, **arguments, **options)
    return outputs


@pytest.mark.parametrize(
    "dtype, tolerance", [(np.complex128, 1e-12), (np.complex64, 1e-6)]
)
@pytest.mark.parametrize("name", CASES)
def test_the_values_of_the_numpy_functions(name, dtype, tolerance):
    arguments, n_uv = CASES[name]()
    visibility, weight = _samples(arguments, dtype)
    rng = np.random.default_rng(4)
    n_plane = len(arguments["plane_correlation_index"])
    grid = random_samples(rng, (1, 1, n_plane, *n_uv)).astype(dtype)
    grid.flags.writeable = False
    # The kernels add to what is there.
    of_gridder = (
        (aw_projection_grid, aw_projection_grid_numpy),
        [0.1 * grid, rng.uniform(size=(1, 1, n_plane))],
        [visibility, weight],
    )
    predicted = random_samples(rng, visibility.shape).astype(dtype)
    of_degridder = (
        (aw_projection_degrid, aw_projection_degrid_numpy),
        [predicted],
        [grid],
    )
    for (function, reference), outputs, inputs in (of_gridder, of_degridder):
        expected = _add_all_layers(reference, outputs, inputs, arguments)
        results = _add_all_layers(function, outputs, inputs, arguments)
        for result, right, before in zip(results, expected, outputs, strict=True):
            added = np.abs(right - before).max()
            assert added > 0.0
            np.testing.assert_allclose(result, right, rtol=0.0, atol=tolerance * added)
        for threads in (0, 3, 4):
            again = _add_all_layers(
                function,
                outputs,
                inputs,
                arguments,
                processing_function_threads=threads,
            )
            for one, other in zip(results, again, strict=True):
                np.testing.assert_array_equal(other, one)


@pytest.mark.parametrize("function", [aw_projection_grid, aw_projection_grid_numpy])
def test_a_kernel_at_the_edge_of_the_grid(function):
    """What a small grid has not is at its other edge, down to a grid that is as wide as the
    table. A smaller one is refused."""
    case = table_case("circular")
    arguments, n_uv = kernel_arguments(
        case.mosaic.ms_xdt, case.img_xds, case.aw_term_xds, w_term=False
    )
    arguments |= {"w_layer": 0.0, "w_layer_width": np.inf}
    visibility = random_samples(
        np.random.default_rng(6), (*arguments["uvw"].shape[:2], 1, 4)
    )
    weight = np.ones(visibility.shape)

    def grid_with(axis, size):
        n_cells = [*n_uv]
        n_cells[axis] = size
        grid = np.zeros((1, 1, 4, *n_cells), complex)
        function(grid, np.zeros((1, 1, 4)), visibility, weight, **arguments)
        return grid[0, 0]

    for axis in range(2):
        whole = np.moveaxis(grid_with(axis, n_uv[axis]), axis + 1, 0)
        with pytest.raises(ValueError, match="cells of the uv grid") as error:
            grid_with(axis, 5)
        width = int(str(error.value).split()[[5, 7][axis]])
        for size in (width, width + 1, n_uv[axis] // 2 + 1):
            expected = np.zeros((size, *whole.shape[1:]), complex)
            cells = np.arange(n_uv[axis]) - n_uv[axis] // 2 + size // 2
            np.add.at(expected, cells % size, whole)
            result = np.moveaxis(grid_with(axis, size), axis + 1, 0)
            np.testing.assert_allclose(
                result, expected, atol=1e-12 * np.abs(whole).max()
            )
        with pytest.raises(ValueError, match="cells of the uv grid"):
            grid_with(axis, width - 1)


def test_arrays_that_are_not_aligned(unaligned_array):
    """The grid and the visibilities also have different precisions here."""
    arguments, n_uv = CASES["circular receptors"]()
    arguments["w_layer"] = w_layers(arguments)[0]
    unaligned = {
        name: unaligned_array(value) if isinstance(value, np.ndarray) else value
        for name, value in arguments.items()
    }
    visibility, weight = (np.ascontiguousarray(x) for x in _samples(arguments, "c8"))
    grids, predicted = [], []
    for of_kernel, change in ((arguments, np.copy), (unaligned, unaligned_array)):
        grids.append(change(np.zeros((1, 1, 4, *n_uv), complex)))
        normalization = change(np.zeros((1, 1, 4)))
        aw_projection_grid(
            grids[-1], normalization, change(visibility), change(weight), **of_kernel
        )
        for dtype in (np.complex64, np.complex128):
            predicted.append(change(np.zeros(visibility.shape, dtype)))
            aw_projection_degrid(predicted[-1], change(grids[-1]), **of_kernel)
    assert np.any(grids[0])
    np.testing.assert_array_equal(grids[1], grids[0])
    np.testing.assert_array_equal(predicted[2:], predicted[:2])
    np.testing.assert_allclose(predicted[0], predicted[1], rtol=1e-6)


def _all_arguments(arguments, n_uv):
    """The arguments of the gridder and of the degridder, for the first w layer."""
    visibility, weight = _samples(arguments, np.complex64)
    n_plane = len(arguments["plane_correlation_index"])
    return arguments | {
        "w_layer": w_layers(arguments)[0],
        "grid": np.zeros((1, 1, n_plane, *n_uv), np.complex64),
        "normalization": np.zeros((1, 1, n_plane)),
        "visibility": visibility.copy(),
        "weight": weight,
    }


def _call(function, arguments):
    """Call the function with those of the arguments that it has."""
    names = arguments.keys() & signature(function).parameters
    function(**{name: arguments[name] for name in names})


def _assert_refused(function, arguments, error, message):
    """That the function raises an error and does not change its outputs."""
    outputs = ("grid", "normalization")
    if function in (aw_projection_degrid, aw_projection_degrid_numpy):
        outputs = ("visibility",)
    before = [arguments[name].copy() for name in outputs]
    with pytest.raises(error, match=message):
        _call(function, arguments)
    for name, values in zip(outputs, before, strict=True):
        np.testing.assert_array_equal(arguments[name], values)


def _with(index, value):
    """A change of an argument: the same array with another value at ``index``."""

    def change(array):
        array = np.array(array)
        array[index] = value
        return array

    return change


@pytest.mark.parametrize(
    "name, change, message",
    [
        ("grid", lambda x: x.real.copy(), "grid has wrong dtype"),
        ("grid", lambda x: x.astype(">c8"), "grid has non-native byte order"),
        ("grid", lambda x: x[..., ::2], "grid must be C-contiguous"),
        ("grid", lambda x: x[0], "grid must be a 5-D array"),
        ("normalization", lambda x: x[..., 1:], "normalization must"),
        ("normalization", lambda x: x.astype("f4"), "normalization has wrong dtype"),
        ("visibility", lambda x: x.real.copy(), "visibility has wrong dtype"),
        ("weight", lambda x: x[:, 1:], "weight has the wrong shape"),
        ("uvw", lambda x: x[..., :2], r"uvw must have shape .* got \("),
        ("frequency", _with(0, 0.0), "frequency must be finite and positive"),
        ("time_map", _with(1, 1), r"time_map must be in 0\.\.0, got 1"),
        ("frequency_map", _with(0, -1), "frequency_map must be in"),
        ("correlation_index", _with(0, 2), "must have different values, got 2 twice"),
        ("plane_correlation_index", _with(0, 4), r"must be in 0\.\.3, got 4"),
        ("plane_correlation_index", lambda x: x[:3], "one value for each"),
        ("antenna1", _with(2, 4), "antenna1 must be in"),
        ("antenna2", _with(2, -1), "antenna2 must be in"),
        ("beam_model_map", _with(0, 2), "beam_model_map must be in"),
        ("phase_center_lm", _with((0, 0), 1.0), "phase_center_lm must have l"),
        ("pointing_lm", _with((1, 1, 0), 1.0), "pointing_lm must have l"),
        ("table", lambda x: x.astype("c16"), "table has wrong dtype"),
        ("table", lambda x: x[..., :4].copy(), "table must have the shape"),
        ("table", lambda x: x[:, :1].copy(), "at least 2 values of w"),
        ("table_index", _with((0, 0, 1, 0), 99), "table_index must be in"),
        ("table_index", _with((0, 0, 1, 0), -1), "table_index is -1 for beam models"),
        ("table_frequency", _with(0, np.nan), "table_frequency must be"),
        ("table_support", _with((0, 0), 1e9), "table_support .* the end of table"),
        ("table_step", _with((0, 2), 0.0), "table_step must be finite and positive"),
        ("mueller_element", _with(0, 16), r"mueller_element must be in 0\.\.15"),
        ("w_layer", lambda x: np.nan, "w_layer must be finite"),
        ("w_layer_width", lambda x: 0.0, "w_layer_width must be positive"),
        ("cell_uv", _with(1, 0.0), "cell_uv must not be 0"),
    ],
)
def test_a_refused_call_changes_no_output(name, change, message):
    arguments = _all_arguments(*_of_mosaic(table_case("circular")))
    arguments[name] = change(arguments[name])
    _assert_refused(aw_projection_grid, arguments, RuntimeError, message)
    if name not in ("normalization", "weight"):
        _assert_refused(aw_projection_degrid, arguments, RuntimeError, message)


@pytest.mark.parametrize("name", ["circular receptors", "round beam, two channels"])
def test_a_table_that_is_too_small_or_too_wide(name):
    """The grid must have the cells of the widest kernel, and the table the largest ``w'`` of
    the layer. Both have a factor 1 / n of the pointing."""
    arguments = _all_arguments(*CASES[name]())
    support, step = arguments["table_support"], arguments["table_step"]
    for function in (aw_projection_grid, aw_projection_degrid):
        too_wide = arguments | {"table_support": 100.0 * support}
        message = "table_support .* beyond the end of table"
        _assert_refused(function, too_wide, RuntimeError, message)

    n_pointing = np.sqrt(1.0 - np.nansum(arguments["pointing_lm"] ** 2, axis=-1)).min()
    ratio = arguments["frequency"][:, None] / arguments["table_frequency"]
    widest = 2.0 * np.max(support.max(axis=1) * ratio) / n_pointing
    cell_uv = np.sign(arguments["cell_uv"]) * widest / arguments["grid"].shape[-2:]
    last_w = np.min((support.shape[1] - 1) * step[:, 2] * ratio**2)
    # In a layer that begins at w = 0 the largest w' is its width / n.
    width = last_w * n_pointing
    arguments |= {"cell_uv": 1.00001 * cell_uv, "w_layer": 0.0, "w_layer_width": width}
    for function in (
        aw_projection_grid,
        aw_projection_grid_numpy,
        aw_projection_degrid,
        aw_projection_degrid_numpy,
    ):
        _call(function, arguments)
        for change, message in (
            ({"cell_uv": cell_uv * [0.99999, 1.00001]}, "needs up to .* has only"),
            ({"cell_uv": cell_uv * [1.00001, 0.99999]}, "needs up to .* has only"),
            ({"w_layer_width": 1.00001 * width}, "needs w' up to .* the table ends at"),
            ({"w_layer_width": np.inf}, "needs w' up to inf"),
        ):
            _assert_refused(function, arguments | change, ValueError, message)


def test_outputs_and_indices_that_cannot_be_used():
    arguments, n_uv = _of_mosaic(table_case("circular"))
    arguments["w_layer"] = w_layers(arguments)[0]
    visibility, weight = _samples(arguments, np.complex64)
    grid, normalization = np.zeros((1, 1, 4, *n_uv), np.complex64), np.zeros((1, 1, 4))
    with pytest.raises(RuntimeError, match="visibility must be C-contiguous"):
        aw_projection_degrid(visibility, grid, **arguments)
    grid.flags.writeable = False
    with pytest.raises(RuntimeError, match="grid must be writeable"):
        aw_projection_grid(grid, normalization, visibility, weight, **arguments)
    arguments["time_map"] = arguments["time_map"] + 0.5
    with pytest.raises(TypeError, match="Cannot cast"):
        aw_projection_grid(grid.copy(), normalization, visibility, weight, **arguments)
    assert not np.any(normalization)
