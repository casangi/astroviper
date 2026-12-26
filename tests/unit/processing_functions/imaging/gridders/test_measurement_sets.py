"""All Measurement Sets and Taylor terms of an image, for the gridders with and without layers
in w."""

import itertools

import numpy as np
import pytest

from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.gridders.measurement_sets import (
    degrid_measurement_sets,
    grid_measurement_sets,
)
from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
    grid_point_spread_function_single_field,
)
from astroviper.processing_functions.imaging.residual_update.make_undeconvolved_image import (
    make_undeconvolved_image_continuum_single_field,
    make_undeconvolved_image_single_field,
)
from astroviper.processing_functions.imaging.residual_update.make_visibility_model import (
    make_visibility_model_continuum_single_field,
    make_visibility_model_single_field,
)
from tests.unit.processing_functions.imaging.gridders.layered_gridder_cases import (
    CASES,
    THREADS,
    assert_same,
    layered_case,
    random_model,
)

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
            assert_same(one, reference)
        assert_same(predicted["first times"], visibilities[:2])
        assert_same(predicted["low channels"], visibilities[2:, :, :2][..., order])
        assert_same(predicted["last channel"], visibilities[2:, :, 2:])


def _maps_to_one_plane(ps_xdt):
    """The planes of the times, channels and correlations of each set: one time and one channel
    of the image."""
    time_map, frequency_map = (
        {name: np.zeros(ms_xds.sizes[dim], int) for name, ms_xds in ps_xdt.items()}
        for dim in ("time", "frequency")
    )
    return time_map, frequency_map, dict.fromkeys(ps_xdt, np.arange(4))


@pytest.mark.parametrize("method", ["grid", "grid_uv_sampling"])
@pytest.mark.parametrize("as_stored", [np.float32, np.asfortranarray, np.asarray])
@pytest.mark.parametrize("n_taylor_terms", [1, 3])
def test_a_gridder_without_layers_gets_contiguous_double_weights(
    n_taylor_terms, as_stored, method, monkeypatch
):
    """``grid=gpu`` takes no others. So the gridder gets them for each Taylor term of an image
    and of a point spread function, whatever the type and the order of the weights in memory.
    Weights that are like this already, here those of the first of three sets, are not
    copied."""
    case, gridder = layered_case("w_projection"), GRIDDERS["anti_alias"]
    products = gridder.make_gcf_xds(None, 1.2)
    maps = _maps_to_one_plane(case.parts)
    of_data = {
        name: as_stored(ms.WEIGHT_IMAGING.values) for name, ms in case.parts.items()
    }
    factor = {
        name: (ms.frequency.values / 1.1e9 - 1.0) ** np.arange(n_taylor_terms)[:, None]
        for name, ms in case.parts.items()
    }
    is_psf = method == "grid_uv_sampling"
    shape, dtype, *_ = gridder.grid_layout(
        case.img_xds, (1, n_taylor_terms, 4), is_psf, 1.2, np.complex128
    )
    grid, sums = np.zeros(shape, dtype), np.zeros(shape[:3])
    of_calls, sums_of_calls = np.zeros_like(grid), np.zeros_like(sums)
    for name, term in itertools.product(case.parts, range(n_taylor_terms)):
        weights = of_data[name] * factor[name][term][:, None]
        plane = np.s_[:, term : term + 1]
        getattr(gridder, method)(
            case.parts[name], case.img_xds, products, np.ascontiguousarray(weights),
            *(values[name] for values in maps), of_calls[plane], sums_of_calls[plane],
            case.group, 1.2, THREADS,
        )  # fmt: skip

    is_ready, is_copied = [], []

    def record_and_grid(*args, weights, **options):
        is_ready.append(weights.dtype == np.float64 and weights.flags.c_contiguous)
        is_copied.append(
            not any(np.shares_memory(weights, array) for array in of_data.values())
        )
        getattr(gridder, method)(*args, weights=weights, **options)

    recorder = type("Recorder", (gridder,), {method: staticmethod(record_and_grid)})
    monkeypatch.setitem(GRIDDERS, "anti_alias", recorder)
    grid_measurement_sets(
        "anti_alias", case.parts, case.img_xds, products, of_data, *maps, grid, sums,
        case.group, 1.2, THREADS, channel_factor=factor, uv_sampling=is_psf,
    )  # fmt: skip
    assert len(is_ready) == 3 * n_taylor_terms and all(is_ready)
    assert is_copied.count(False) == (as_stored is np.asarray)
    assert_same(grid, of_calls)
    assert_same(sums, sums_of_calls)


@pytest.mark.parametrize("gridder", ["w_projection", "direct_fourier_transform"])
def test_all_taylor_terms_go_into_a_new_array(gridder):
    """The terms have the visibilities of their sum. A gridder without layers gets one after
    the other, and does not take the array of the first for one from before the call."""
    case = layered_case("w_projection")
    model = random_model(case)
    maps = _maps_to_one_plane(case.parts)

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
        assert_same(one, reference)
