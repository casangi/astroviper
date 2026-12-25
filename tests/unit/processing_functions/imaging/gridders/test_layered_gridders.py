"""The gridders with layers in w take several Measurement Sets and Taylor terms in one call.

The references are the calls for one Measurement Set and one image, which the tests of each
gridder compare with direct sums. All data have both signs of w and several layers.
"""

from functools import cache
from types import SimpleNamespace

import numpy as np
import pytest

from astroviper.processing_functions.imaging.gridders.aw_projection import (
    aw_projection_image as images_with_beams,
)
from astroviper.processing_functions.imaging.gridders.gridder_base import (
    LayeredGridder,
)
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.normalization import fourier_transform
from tests.unit.processing_functions.imaging.gridders.aw_projection.aw_projection_test_data import (
    kernel_arguments,
    make_case,
    make_table,
    random_samples,
    round_beam_case,
    w_layers,
)
from tests.unit.processing_functions.imaging.gridders.w_projection import (
    test_gridder_w_projection as w_projection,
)

FOUR = (0, 1, 2, 3)
# Channels 0 and 1 belong to image channel 0, channel 2 to image channel 1.
FREQUENCIES = {"frequency": (1.05e9, 1.1e9, 1.42e9), "image_frequency": (1.1e9, 1.4e9)}
CASES = ["w_projection", "a_projection", "round beam", "Jones matrices"]
THREADS = 2


@cache
def _case(name):
    """A gridder, an image, the products of the gridder, and two Measurement Sets: other
    times and channels of one observation. The second has no data in the last w layers."""
    if name == "w_projection":
        img_xds = w_projection._image(4)
        ms_xds, weights = w_projection._random_measurement_set(img_xds)
        ms_xds["WEIGHT_IMAGING"] = (w_projection.VISIBILITY_DIMS, weights)
        group, uvw = "base", ms_xds.UVW
        products = GRIDDERS[name].make_gcf_xds(None, 1.2)
    else:
        if name == "a_projection":
            case = round_beam_case(
                "circular", FOUR, w_term=False, center_lm=(0.0, 0.0),
                baseline_length=np.array([30.0, 30.0, 0.0]), **FREQUENCIES,
            )  # fmt: skip
        elif name == "round beam":
            case = round_beam_case("circular", FOUR, **FREQUENCIES)
        else:
            case = make_case("circular", **FREQUENCIES)
            case.aw_term_xds = make_table(
                case, mueller_selection=range(16), n_w_layers=3
            )
        img_xds, ms_xds, products = case.img_xds, case.ps_xdt["a"], case.aw_term_xds
        group, uvw = "tangent_plane", ms_xds.UVW_TANGENT_PLANE
        shape = ms_xds.VISIBILITY.shape
        ms_xds.VISIBILITY[:] = random_samples(np.random.default_rng(1), shape)
    uvw[2:, :, 2] *= 0.2
    return SimpleNamespace(
        gridder=GRIDDERS[name if name in GRIDDERS else "aw_projection"],
        img_xds=img_xds,
        gcf_xds=products,
        group=group,
        together={"all": ms_xds},
        parts={
            "first times": ms_xds.isel(time=slice(0, 2)),
            "low channels": ms_xds.isel(time=slice(2, None), frequency=slice(0, 2)),
            "last channel": ms_xds.isel(time=slice(2, None), frequency=slice(2, 3)),
        },
    )


def _maps(case, ps_xdt):
    """The planes of the image for the times, and for the channels, of each set."""
    image_frequency = case.img_xds.frequency.values[:, None]
    time_map, frequency_map = {}, {}
    for name, ms_xds in ps_xdt.items():
        time_map[name] = np.zeros(ms_xds.sizes["time"], int)
        distance = np.abs(ms_xds.frequency.values - image_frequency)
        frequency_map[name] = distance.argmin(axis=0)
    return time_map, frequency_map


def _grid(case, ps_xdt, n_plane=2, weight_factor=None, time_map=None, **options):
    """The images ``[n_time, n_plane, n_correlation, n_l, n_m]`` and their normalization.
    ``weight_factor``, ``{name: [n_frequency]}``, multiplies the weights."""
    n_time = 1 if time_map is None else 2
    shape, dtype, *_ = case.gridder.grid_layout(
        case.img_xds, (n_time, n_plane, 4), False, 1.2, np.complex128
    )
    grid, normalization = np.zeros(shape, dtype), np.zeros(shape[:3])
    zeros, frequency_map = _maps(case, ps_xdt)
    weights = {name: ms.WEIGHT_IMAGING.values for name, ms in ps_xdt.items()}
    if weight_factor:
        weights = {
            name: weight * weight_factor[name][:, None]
            for name, weight in weights.items()
        }
    case.gridder.grid_measurement_sets(
        ps_xdt, case.img_xds, case.gcf_xds, weights, time_map or zeros, frequency_map,
        np.arange(4), grid, normalization, case.group, 1.2, THREADS, **options,
    )  # fmt: skip
    return grid, normalization


def _degrid(case, ps_xdt, model, time_map=None, **options):
    """``{name: visibilities}`` of the images ``model``."""
    zeros, frequency_map = _maps(case, ps_xdt)
    ps_xdt = {name: ms_xds.copy() for name, ms_xds in ps_xdt.items()}
    case.gridder.degrid_measurement_sets(
        ps_xdt, case.img_xds, case.gcf_xds, model, time_map or zeros, frequency_map,
        np.arange(4), case.group, "model", None, True, 1.2, THREADS, "", **options,
    )  # fmt: skip
    return {name: ms.VISIBILITY_MODEL.values for name, ms in ps_xdt.items()}


def _random_model(case, n_time=1, n_plane=2):
    shape = (n_time, n_plane, 4, case.img_xds.sizes["l"], case.img_xds.sizes["m"])
    return random_samples(np.random.default_rng(2), shape)


@pytest.fixture
def n_fft(monkeypatch):
    """A list that gets an entry for each FFT."""
    calls = []

    def counted(transform):
        def count_and_transform(*args, **kwargs):
            calls.append(1)
            return transform(*args, **kwargs)

        return count_and_transform

    for name in ("ifft_uv_to_lm", "fft_lm_to_uv"):
        transform = counted(getattr(fourier_transform, name))
        monkeypatch.setattr(fourier_transform, name, transform)
    return calls


def _assert_same(actual, expected, tolerance=1e-10):
    """Up to rounding: the layers of w_projection cancel in part at the image corner."""
    atol = tolerance * np.abs(expected).max()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


def test_which_gridders_have_layers():
    layered = {
        name for name, cls in GRIDDERS.items() if issubclass(cls, LayeredGridder)
    }
    assert layered == {"w_projection", "a_projection", "aw_projection"}


@pytest.mark.parametrize("n_times_longer", [1.0, 10.0])
@pytest.mark.parametrize("name", CASES)
def test_the_ffts_leave_out_only_what_does_not_count(name, n_times_longer, monkeypatch):
    """They leave out the rows without pixels and the columns without cells of the samples:
    a plane is zero there before an FFT, and NaN there after it does not get into a result.
    Baselines can be longer than the grid. Their cells with a beam are at the other edge."""
    case = _case(name)
    ps_xdt = {part: ms_xds.copy() for part, ms_xds in case.parts.items()}
    uvw = "UVW" if case.group == "base" else "UVW_TANGENT_PLANE"
    ps_xdt["first times"][uvw] = ps_xdt["first times"][uvw] * [
        n_times_longer, n_times_longer, 1.0
    ]  # fmt: skip
    model = _random_model(case)
    expected = _grid(case, ps_xdt)[0], *_degrid(case, ps_xdt, model).values()
    left_out = []

    def with_nan(transform, is_inverse):
        def check_and_transform(plane, *args, **options):
            in_rows, in_columns = (np.zeros(n, bool) for n in plane.shape)
            for rows in options["image_rows"]:
                in_rows[rows] = True
            in_columns[options["uv_columns"]] = True
            left_out.append((1.0 - in_rows.mean(), 1.0 - in_columns.mean()))
            no_pixels, no_cells = np.s_[~in_rows, :], np.s_[:, ~in_columns]
            before, after = (
                (no_cells, no_pixels) if is_inverse else (no_pixels, no_cells)
            )
            assert not plane[before].any()
            transformed = transform(plane, *args, **options)
            transformed[after] = np.nan
            return transformed

        return check_and_transform

    for function, is_inverse in (("ifft_uv_to_lm", True), ("fft_lm_to_uv", False)):
        transform = with_nan(getattr(fourier_transform, function), is_inverse)
        monkeypatch.setattr(fourier_transform, function, transform)
    actual = _grid(case, ps_xdt)[0], *_degrid(case, ps_xdt, model).values()
    for with_gaps, reference in zip(actual, expected, strict=True):
        _assert_same(with_gaps, reference)
    rows, columns = np.max(left_out, axis=0)
    assert rows > 0.05 and (columns > 0.1) == (n_times_longer == 1.0), (rows, columns)


# --------------------------------------------------------------------------
# Several Measurement Sets
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", CASES)
def test_measurement_sets_share_the_ffts(name, n_fft):
    """Three sets in one call have the images and the visibilities of the observation that
    they are parts of, with as many FFTs."""
    case = _case(name)
    expected = _grid(case, case.together)
    n_of_images = len(n_fft)
    assert n_of_images >= 2 * 4
    for actual, reference in zip(_grid(case, case.parts), expected, strict=True):
        _assert_same(actual, reference)
    assert len(n_fft) == 2 * n_of_images

    n_fft.clear()
    model = _random_model(case)
    visibilities = _degrid(case, case.together, model)["all"]
    n_of_prediction = len(n_fft)
    predicted = _degrid(case, case.parts, model)
    assert len(n_fft) == 2 * n_of_prediction
    _assert_same(predicted["first times"], visibilities[:2])
    _assert_same(predicted["low channels"], visibilities[2:, :, :2])
    _assert_same(predicted["last channel"], visibilities[2:, :, 2:])


@pytest.mark.parametrize("name", ["w_projection", "aw_projection"])
def test_the_point_spread_function_of_several_measurement_sets(name, n_fft):
    """All gridders make it without the beams."""
    case = _case("w_projection")
    options = {"uv_sampling": True}
    case = SimpleNamespace(**{**vars(case), "gridder": GRIDDERS[name]})
    expected = _grid(case, case.together, **options)
    for actual, reference in zip(
        _grid(case, case.parts, **options), expected, strict=True
    ):
        _assert_same(actual, reference)


@pytest.mark.parametrize("name", CASES)
def test_two_times_of_the_image(name):
    """Each time plane is that of a call with its data alone."""
    case = _case(name)
    ms_xds = case.together["all"]
    time_map = {"all": np.arange(ms_xds.sizes["time"]) % 2}
    model = _random_model(case, n_time=2)
    images, normalization = _grid(case, case.together, time_map=time_map)
    visibilities = _degrid(case, case.together, model, time_map)["all"]
    for time_plane in range(2):
        rows = np.flatnonzero(time_map["all"] == time_plane)
        part = {"part": ms_xds.isel(time=rows)}
        expected, sums = _grid(case, part)
        # The layers of w_projection depend on the largest w of all data.
        tolerance = 1e-4 if name == "w_projection" else 1e-10
        _assert_same(images[time_plane], expected[0], tolerance)
        np.testing.assert_allclose(normalization[time_plane], sums[0], rtol=1e-4)
        predicted = _degrid(case, part, model[time_plane : time_plane + 1])["part"]
        _assert_same(visibilities[rows], predicted, tolerance)


# --------------------------------------------------------------------------
# Factors of the channels
# --------------------------------------------------------------------------


@pytest.fixture
def one_uv_grid(monkeypatch):
    """The same uv grid for all channels, so that the calls of these tests agree to more
    digits than the tables have."""
    monkeypatch.setattr(images_with_beams, "beam_grid_size", lambda *_: (240, 256))


@pytest.mark.parametrize("name", CASES)
def test_the_planes_of_taylor_terms(name, n_fft, one_uv_grid):
    """The channels of three sets go into two Taylor planes, each with its own beam, and a
    visibility is the sum over the planes. The FFTs are those of two images."""
    case = _case(name)
    offset = {  # x of nu, 0 for one channel
        part: ms_xds.frequency.values / 1.1e9 - 1.0
        for part, ms_xds in case.parts.items()
    }
    factor = {part: x ** np.arange(2)[:, None] for part, x in offset.items()}
    images, normalization = _grid(case, case.parts, channel_factor=factor)
    n_of_terms = len(n_fft)
    model = _random_model(case)
    visibilities = _degrid(case, case.parts, model, channel_factor=factor)
    for term in range(2):
        weights = {part: x**term for part, x in offset.items()}
        n_fft.clear()
        of_channels, sums = _grid(case, case.parts, weight_factor=weights)
        # A channel of a low frequency can reach a layer less.
        assert len(n_fft) <= n_of_terms <= 1.1 * len(n_fft)
        _assert_same(images[0, term], of_channels[0].sum(axis=0))
        np.testing.assert_allclose(normalization[0, term], sums[0].sum(axis=0))
        of_term = _degrid(case, case.parts, model[:, [term, term]])
        for part, x in offset.items():
            visibilities[part] -= of_term[part] * (x**term)[:, None]
    scale = np.abs(of_term["first times"]).max()
    for difference in visibilities.values():
        assert np.abs(difference).max() < 1e-10 * scale


@pytest.mark.parametrize("name", ["round beam", "Jones matrices"])
def test_a_channel_between_two_tables(name, n_fft):
    """A linear interpolation between the tables of two frequencies: two sets with the same
    samples and one FFT for each layer and plane. The two functions are adjoint, for the
    real parts: a sample with w < 0 counts as its conjugate."""
    case = _case(name)
    ms_xds, img_xds, gcf_xds = case.together["all"], case.img_xds, case.gcf_xds
    arguments, _ = kernel_arguments(ms_xds, img_xds, gcf_xds)
    # Both tables of this case reach far enough along w for these channels.
    arguments["frequency"] = np.array([1.42e9, 1.43e9, 1.45e9])
    n_uv, layers = (240, 256), w_layers(arguments)
    arguments["w_layers"] = layers
    fields = images_with_beams.AWSamples._fields
    shared = {key: arguments[key] for key in fields if key in arguments}
    del shared["table_index"]
    order, upper = np.array([1, 3, 0, 2]), np.array([0.2, 0.5, 0.9])
    table_factor = np.array([1.0 - upper, upper])
    # What the channels count in the four images, one pair of them for each Taylor term.
    of_plane = np.array([1.0, 0.3, -0.7]) ** np.array([0, 0, 1, 1])[:, None]

    def sets(visibility, tables, factors):
        return [
            images_with_beams.AWSamples(
                visibility=visibility,
                weight=ms_xds.WEIGHT_IMAGING.values,
                table_index=gcf_xds.TABLE_INDEX.values[:, [table]],
                channel_factor=of_plane * factors[table],
                **shared,
            )
            for table in tables
        ]

    def make_images(tables, factors):
        images = np.zeros((4, img_xds.sizes["l"], img_xds.sizes["m"]), complex)
        images_with_beams.aw_projection_image(
            images, order, sets(ms_xds.VISIBILITY.values, tables, factors),
            img_xds, gcf_xds, n_uv, THREADS,
        )  # fmt: skip
        return images

    def predict(images, tables, factors):
        visibility = np.zeros(ms_xds.VISIBILITY.shape, complex)
        images_with_beams.aw_projection_predict(
            sets(visibility, tables, factors), images, order,
            img_xds, gcf_xds, n_uv, THREADS,
        )  # fmt: skip
        return visibility

    images = make_images((0, 1), table_factor)
    assert len(n_fft) == 4 * len(layers)
    of_tables = [make_images((table,), table_factor) for table in (0, 1)]
    _assert_same(images, sum(of_tables))
    assert np.abs(of_tables[1]).max() > 0.1 * np.abs(images).max()

    model = _random_model(case)[0, 0]
    n_fft.clear()
    visibility = predict(model, (0, 1), table_factor)
    assert len(n_fft) == 4 * len(layers)
    ones = np.ones_like(table_factor)
    _assert_same(
        visibility,
        sum(
            predict(model, (table,), ones) * table_factor[table][:, None]
            for table in (0, 1)
        ),
    )
    weighted = ms_xds.VISIBILITY.values * ms_xds.WEIGHT_IMAGING.values
    np.testing.assert_allclose(
        np.vdot(model, images).real, np.vdot(visibility, weighted).real, rtol=1e-12
    )


# --------------------------------------------------------------------------
# What is refused
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["w_projection", "round beam"])
def test_what_does_not_fit_together_is_refused(name):
    """Nothing is written before the error."""
    case = _case(name)
    ones = {
        part: np.ones((2, ms.sizes["frequency"])) for part, ms in case.parts.items()
    }
    not_finite = dict(ones, **{"last channel": np.array([[1.0], [np.nan]])})
    other_order = dict(case.parts)
    other_order["low channels"] = other_order["low channels"].isel(
        polarization=[3, 1, 2, 0]
    )
    model = _random_model(case)
    for call in (_grid, lambda *args, **kwargs: _degrid(*args, model, **kwargs)):
        with pytest.raises(ValueError, match="same correlations in the same order"):
            call(case, other_order)
        for factor in (not_finite, {part: f[:1] for part, f in ones.items()}):
            with pytest.raises(ValueError, match="channel_factor must have a finite"):
                call(case, case.parts, channel_factor=factor)
