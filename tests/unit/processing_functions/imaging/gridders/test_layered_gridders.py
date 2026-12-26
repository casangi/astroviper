"""The gridders with layers in w take several Measurement Sets and Taylor terms in one call.

The references are the calls for one Measurement Set and one image, which the tests of each
gridder compare with direct sums. All data have both signs of w and several layers.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.gridders.aw_projection import (
    aw_projection_image as images_with_beams,
)
from astroviper.processing_functions.imaging.gridders.gridder_base import (
    LayeredGridder,
)
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.gridders.measurement_sets import (
    degrid_measurement_sets,
)
from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
    grid_point_spread_function_single_field,
)
from astroviper.processing_functions.imaging.normalization import fourier_transform
from astroviper.processing_functions.imaging.residual_update.make_undeconvolved_image import (
    make_undeconvolved_image_continuum_single_field,
    make_undeconvolved_image_single_field,
)
from astroviper.processing_functions.imaging.residual_update.make_visibility_model import (
    make_visibility_model_continuum_single_field,
    make_visibility_model_single_field,
)
from tests.unit.processing_functions.imaging.gridders.aw_projection.aw_projection_test_data import (
    kernel_arguments,
    w_layers,
)
from tests.unit.processing_functions.imaging.gridders.layered_gridder_cases import (
    CASES,
    THREADS,
    degrid_model,
    grid_images,
    layered_case,
    random_model,
)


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
    case = layered_case(name)
    ps_xdt = {part: ms_xds.copy() for part, ms_xds in case.parts.items()}
    uvw = "UVW" if case.group == "base" else "UVW_TANGENT_PLANE"
    ps_xdt["first times"][uvw] = ps_xdt["first times"][uvw] * [
        n_times_longer, n_times_longer, 1.0
    ]  # fmt: skip
    model = random_model(case)
    expected = grid_images(case, ps_xdt)[0], *degrid_model(case, ps_xdt, model).values()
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
    actual = grid_images(case, ps_xdt)[0], *degrid_model(case, ps_xdt, model).values()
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
    case = layered_case(name)
    expected = grid_images(case, case.together)
    n_of_images = len(n_fft)
    assert n_of_images >= 2 * 4
    for actual, reference in zip(grid_images(case, case.parts), expected, strict=True):
        _assert_same(actual, reference)
    assert len(n_fft) == 2 * n_of_images

    n_fft.clear()
    model = random_model(case)
    visibilities = degrid_model(case, case.together, model)["all"]
    n_of_prediction = len(n_fft)
    predicted = degrid_model(case, case.parts, model)
    assert len(n_fft) == 2 * n_of_prediction
    _assert_same(predicted["first times"], visibilities[:2])
    _assert_same(predicted["low channels"], visibilities[2:, :, :2])
    _assert_same(predicted["last channel"], visibilities[2:, :, 2:])


@pytest.mark.parametrize("name", ["w_projection", "aw_projection"])
def test_the_point_spread_function_of_several_measurement_sets(name, n_fft):
    """All gridders make it without the beams."""
    case = layered_case("w_projection")
    options = {"uv_sampling": True}
    case = SimpleNamespace(**{**vars(case), "gridder": GRIDDERS[name]})
    expected = grid_images(case, case.together, **options)
    for actual, reference in zip(
        grid_images(case, case.parts, **options), expected, strict=True
    ):
        _assert_same(actual, reference)


@pytest.mark.parametrize("axis", ["time", "baseline_id", "frequency"])
@pytest.mark.parametrize("name", CASES)
def test_a_measurement_set_without_data(name, axis):
    """It has no times, no baselines or no channels. Beside another set it changes nothing, and
    alone it gives images of zeros."""
    case = layered_case(name)
    full, model = case.together, random_model(case)

    def without_data(dataset):
        return dataset.isel({axis: slice(0)}, missing_dims="ignore")

    if name == "w_projection":
        empty = {"empty": without_data(full["all"])}
    else:
        empty = {"empty": xr.map_over_datasets(without_data, full["all"])}
    actual, expected = grid_images(case, empty | full), grid_images(case, full)
    for one, other in zip(actual, expected, strict=True):
        _assert_same(one, other)
    predicted = degrid_model(case, empty | full, model)
    _assert_same(predicted["all"], degrid_model(case, full, model)["all"])
    assert not any(array.any() for array in grid_images(case, empty))
    for visibility in (predicted["empty"], degrid_model(case, empty, model)["empty"]):
        assert visibility.shape == empty["empty"].VISIBILITY.shape


@pytest.mark.parametrize("name", CASES)
def test_two_times_of_the_image(name):
    """Each time plane is that of a call with its data alone."""
    case = layered_case(name)
    ms_xds = case.together["all"]
    time_map = {"all": np.arange(ms_xds.sizes["time"]) % 2}
    model = random_model(case, n_time=2)
    images, normalization = grid_images(case, case.together, time_map=time_map)
    visibilities = degrid_model(case, case.together, model, time_map)["all"]
    for time_plane in range(2):
        rows = np.flatnonzero(time_map["all"] == time_plane)
        part = {"part": ms_xds.isel(time=rows)}
        expected, sums = grid_images(case, part)
        # The layers of w_projection depend on the largest w of all data.
        tolerance = 1e-4 if name == "w_projection" else 1e-10
        _assert_same(images[time_plane], expected[0], tolerance)
        np.testing.assert_allclose(normalization[time_plane], sums[0], rtol=1e-4)
        predicted = degrid_model(case, part, model[time_plane : time_plane + 1])["part"]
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
    case = layered_case(name)
    offset = {  # x of nu, 0 for one channel
        part: ms_xds.frequency.values / 1.1e9 - 1.0
        for part, ms_xds in case.parts.items()
    }
    factor = {part: x ** np.arange(2)[:, None] for part, x in offset.items()}
    images, normalization = grid_images(case, case.parts, channel_factor=factor)
    n_of_terms = len(n_fft)
    model = random_model(case)
    visibilities = degrid_model(case, case.parts, model, channel_factor=factor)
    for term in range(2):
        weights = {part: x**term for part, x in offset.items()}
        n_fft.clear()
        of_channels, sums = grid_images(case, case.parts, weight_factor=weights)
        # A channel of a low frequency can reach a layer less.
        assert len(n_fft) <= n_of_terms <= 1.1 * len(n_fft)
        _assert_same(images[0, term], of_channels[0].sum(axis=0))
        np.testing.assert_allclose(normalization[0, term], sums[0].sum(axis=0))
        of_term = degrid_model(case, case.parts, model[:, [term, term]])
        for part, x in offset.items():
            visibilities[part] -= of_term[part] * (x**term)[:, None]
    scale = np.abs(of_term["first times"]).max()
    for difference in visibilities.values():
        assert np.abs(difference).max() < 1e-10 * scale


@pytest.mark.parametrize("name", CASES)
def test_equal_factors_and_zeros(name, one_uv_grid):
    """Three Taylor planes. A set with one channel at the reference frequency counts only in the
    first of them, another set counts the same in two, and one counts in none."""
    case = layered_case(name)
    parts = {**case.parts, "in no plane": case.parts["low channels"]}
    factor = {
        "first times": np.array([-0.3, -0.2, 0.1]) ** np.arange(3)[:, None],
        "low channels": np.array([[0.7, -0.4], [0.7, -0.4], [0.0, 0.0]]),
        "last channel": np.array([[1.0], [0.0], [0.0]]),
        "in no plane": np.zeros((3, 2)),
    }
    images, normalization = grid_images(case, parts, 3, channel_factor=factor)
    model = random_model(case, n_plane=3)
    visibilities = degrid_model(case, parts, model, channel_factor=factor)
    assert not visibilities["in no plane"].any()
    for term in range(3):
        weights = {part: factors[term] for part, factors in factor.items()}
        of_channels, sums = grid_images(case, parts, weight_factor=weights)
        _assert_same(images[0, term], of_channels[0].sum(axis=0))
        np.testing.assert_allclose(normalization[0, term], sums[0].sum(axis=0))
        of_term = degrid_model(case, parts, model[:, [term, term]])
        for part, factors in factor.items():
            visibilities[part] -= of_term[part] * factors[term][:, None]
    scale = np.abs(of_term["first times"]).max()
    for difference in visibilities.values():
        assert np.abs(difference).max() < 1e-10 * scale


@pytest.mark.parametrize("name", ["round beam", "Jones matrices"])
def test_a_channel_between_two_tables(name, n_fft):
    """A linear interpolation between the tables of two frequencies: two sets with the same
    samples and one FFT for each layer and plane. The two functions are adjoint, for the
    real parts: a sample with w < 0 counts as its conjugate."""
    case = layered_case(name)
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

    model = random_model(case)[0, 0]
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
# The functions of the imagers
# --------------------------------------------------------------------------

TAYLOR = {"n_taylor_terms": 2, "reference_frequency": 1.1e9, "input_checked": True}


def _of_an_imager(case, ps_xdt, n_taylor_terms, n_fft):
    """What the functions of an imager make: the images and the sums of their weights, the
    visibilities of a model ``{name: visibilities}``, and the number of FFTs of each function.
    The point spread function has no beams, so it is made with ``w_projection`` only."""
    ps_xdt = {name: ms_xds.copy() for name, ms_xds in ps_xdt.items()}
    img_xds = case.img_xds.isel(frequency=slice(0, 1 if n_taylor_terms else None))
    planes = "taylor_term" if n_taylor_terms else "frequency"
    model = (("time", planes, "polarization", "l", "m"), random_model(case))
    data_groups = {"residual": {}, "model": {"sky": "SKY_MODEL"}}
    model_xds = img_xds.assign(SKY_MODEL=model)
    img_xds.attrs = model_xds.attrs = {
        "type": "image_dataset",
        "data_groups": data_groups,
    }
    make_images = make_undeconvolved_image_single_field
    predict = make_visibility_model_single_field
    taylor, of_psf, params = {}, {}, {"fft_padding": 1.2}
    if n_taylor_terms:
        make_images = make_undeconvolved_image_continuum_single_field
        predict = make_visibility_model_continuum_single_field
        taylor, of_psf = TAYLOR, {
            "n_psf_taylor_terms": 3, "reference_frequency": 1.1e9
        }  # fmt: skip
    options = {
        "ms_data_group_in_name": case.group,
        "gridder": case.gridder.name,
        "processing_function_threads": THREADS,
    }
    counts = [len(n_fft)]
    make_images(ps_xdt, img_xds, params, case.gcf_xds, **taylor, **options)
    counts.append(len(n_fft))
    if case.gridder.name == "w_projection":
        grid_point_spread_function_single_field(
            ps_xdt, img_xds, params,
            image_data_group_in_name="residual", image_data_group_out_name="residual",
            gridding_kernel_params=None, complex_dtype=None, **of_psf, **options,
        )  # fmt: skip
    counts.append(len(n_fft))
    predict(ps_xdt, model_xds, case.gcf_xds, **taylor, **options)
    counts.append(len(n_fft))
    images = [img_xds[name].values for name in img_xds.data_vars]
    visibilities = {name: ms.VISIBILITY_MODEL.values for name, ms in ps_xdt.items()}
    return images, visibilities, np.diff(counts).tolist()


@pytest.mark.parametrize("n_taylor_terms", [None, 2])
@pytest.mark.parametrize("name", CASES)
def test_the_imagers_give_a_gridder_all_measurement_sets(
    name, n_taylor_terms, n_fft, one_uv_grid
):
    """Three sets have the images and the visibilities of the observation that they are parts
    of, with as many FFTs. One of them can have another order of the correlations."""
    case = layered_case(name)
    images, visibilities, n_of_one = _of_an_imager(
        case, case.together, n_taylor_terms, n_fft
    )
    visibilities, order = visibilities["all"], [0, 1, 2, 3]
    for has_other_order in (False, True):
        parts = dict(case.parts)
        if has_other_order:
            order = [3, 1, 0, 2]
            parts["low channels"] = parts["low channels"].isel(polarization=order)
        actual, predicted, n_of_parts = _of_an_imager(
            case, parts, n_taylor_terms, n_fft
        )
        assert has_other_order or n_of_parts == n_of_one
        for one, reference in zip(actual, images, strict=True):
            _assert_same(one, reference)
        _assert_same(predicted["first times"], visibilities[:2])
        _assert_same(predicted["low channels"], visibilities[2:, :, :2][..., order])
        _assert_same(predicted["last channel"], visibilities[2:, :, 2:])


@pytest.mark.parametrize("gridder", ["w_projection", "direct_fourier_transform"])
def test_all_taylor_terms_go_into_a_new_array(gridder):
    """The terms have the visibilities of their sum. A gridder without layers gets one after
    the other, and does not take the array of the first for one from before the call."""
    case = layered_case("w_projection")
    model = random_model(case)
    maps = [
        {name: np.zeros(ms.sizes[dim], int) for name, ms in case.parts.items()}
        for dim in ("time", "frequency")
    ]
    maps.append(dict.fromkeys(case.parts, np.arange(4)))

    def predict(model, factor):
        ps_xdt = {name: ms.copy(deep=True) for name, ms in case.parts.items()}
        channel_factor = factor and {
            name: np.outer(factor, np.ones(ms.sizes["frequency"]))
            for name, ms in ps_xdt.items()
        }
        degrid_measurement_sets(
            gridder, ps_xdt, case.img_xds, case.gcf_xds, model, *maps, case.group, "model",
            None, False, 1.2, THREADS, "", channel_factor=channel_factor,
        )  # fmt: skip
        return [ms.VISIBILITY_MODEL.values for ms in ps_xdt.values()]

    expected = predict(model[:, :1] - 0.3 * model[:, 1:], None)
    for one, reference in zip(predict(model, [1.0, -0.3]), expected, strict=True):
        _assert_same(one, reference)


# --------------------------------------------------------------------------
# What is refused
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["w_projection", "round beam"])
def test_what_does_not_fit_together_is_refused(name):
    """Nothing is written before the error."""
    case = layered_case(name)
    ones = {
        part: np.ones((2, ms.sizes["frequency"])) for part, ms in case.parts.items()
    }
    not_finite = dict(ones, **{"last channel": np.array([[1.0], [np.nan]])})
    other_order = dict(case.parts)
    other_order["low channels"] = other_order["low channels"].isel(
        polarization=[3, 1, 2, 0]
    )
    model = random_model(case)
    for call in (
        grid_images,
        lambda *args, **kwargs: degrid_model(*args, model, **kwargs),
    ):
        with pytest.raises(ValueError, match="same correlations in the same order"):
            call(case, other_order)
        for factor in (not_finite, {part: f[:1] for part, f in ones.items()}):
            with pytest.raises(ValueError, match="channel_factor must have a finite"):
                call(case, case.parts, channel_factor=factor)
