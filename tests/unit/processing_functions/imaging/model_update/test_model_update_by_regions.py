"""The model update of a mosaic region by region: against one of the whole image, and on
planes calculated by hand."""

import re
import threading
from importlib import import_module

import numpy as np
import pytest
import toolviper.utils.logger as logger
import xarray as xr

from astroviper.processing_functions.imaging.imager_registry import IMAGERS
from astroviper.processing_functions.imaging.model_update import (
    model_update_by_regions as by_regions,
)
from astroviper.processing_functions.imaging.model_update import (
    subtract_response,
)
from astroviper.processing_functions.imaging.model_update.deconvolve import deconvolve
from astroviper.processing_functions.imaging.model_update.deconvolvers import (
    aspclean,
    hogbom,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.imaging.model_update.model_update_by_regions import (
    model_update_by_regions,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    MODEL_UPDATE_ALGORITHM,
    MODEL_UPDATE_CONTINUE,
    MODEL_UPDATE_DIVERGENCE,
    MODEL_UPDATE_MAX_ITER_PER_CYCLE,
    MODEL_UPDATE_THRESHOLD_PER_CYCLE,
    complete_cycle_control_params,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    PointSources,
    make_point_source_list,
    set_point_sources_of_channel,
)
from tests.unit.processing_functions.imaging import exact_small_field as field

DIMS = ("time", "frequency", "polarization", "l", "m")


def _region_psfs(psf, squares, region_of_square=None):
    """The dataset of ``make_region_point_spread_functions`` for one channel, with one PSF
    ``[region, l_window, m_window]`` for each square."""
    if region_of_square is None:
        region_of_square = np.arange(len(squares))
    dims = ("time", "frequency", "region", "l_window", "m_window")
    return xr.Dataset(
        {
            "POINT_SPREAD_FUNCTION": (dims, np.asarray(psf, np.float32)[None, None]),
            "SQUARE_PIXELS": (("square", "l_m_limit"), np.array(squares)),
            "REGION_OF_SQUARE": (("frequency", "square"), [region_of_square]),
        }
    )


def _image():
    """Two planes of 24 x 30 pixels with sources and noise, and their PSF with twice as
    many pixels: a sum of 40 cosines, times a Gaussian."""
    rng = np.random.default_rng(1)
    n_l, n_m = 24, 30
    u, v = rng.normal(0.0, 0.09, (2, 40, 1, 1))
    l, m = np.arange(-n_l, n_l)[:, None], np.arange(-n_m, n_m)  # noqa: E741
    psf = np.cos(2 * np.pi * (u * l + v * m)).mean(axis=0)
    psf = (psf * np.exp(-(l**2 + m**2) / 800)).astype(np.float32)
    residual = rng.normal(0.0, 0.003, (1, 1, 2, n_l, n_m)).astype(np.float32)
    sources = [(0, 9, 11, 1.0), (0, 10, 13, 0.5), (0, 20, 4, 0.7), (1, 5, 20, -0.4)]
    for plane, i, j, flux in sources:
        residual[0, 0, plane] += flux * psf[n_l - i : -i, n_m - j : -j]
    psf_of_image = psf[n_l // 2 : -(n_l // 2), n_m // 2 : -(n_m // 2)]
    mask = np.zeros(residual.shape, bool)
    mask[..., 2:, 3:28] = True
    group = {
        "sky": "SKY_RESIDUAL",
        "point_spread_function": "PSF",
        "max_sidelobe_point_spread_function": "SIDE_LOBE",
        "beam_fit_params_point_spread_function": "BEAM",
        "mask": "MASK",
        "primary_beam": "PRIMARY_BEAM",
    }
    # The width of the PSF follows from that of its (u, v) points.
    beam = 1e-4 * np.array([1.0, 1.0, 0.0]) * np.sqrt(2 * np.log(2)) / (np.pi * 0.09)
    img_xds = xr.Dataset(
        {
            "SKY_RESIDUAL": (DIMS, residual),
            "PSF": (DIMS, np.broadcast_to(psf_of_image, residual.shape).copy()),
            "SIDE_LOBE": (DIMS[:3], np.full((1, 1, 2), 0.3)),
            "BEAM": ((*DIMS[:3], "beam_params_label"), np.tile(beam, (1, 1, 2, 1))),
            "MASK": (DIMS, mask),
            "PRIMARY_BEAM": (DIMS, np.ones(residual.shape, np.float32)),
        },
        coords={
            "time": [0.0],
            "frequency": [3.0e9],
            "polarization": ["I", "Q"],
            "l": -1e-4 * np.arange(-n_l // 2, n_l // 2),
            "m": 1e-4 * np.arange(-n_m // 2, n_m // 2),
        },
        attrs={"data_groups": {"residual": group}},
    )
    return img_xds, psf


@pytest.mark.parametrize(
    "deconvolver, lower_level", [("hogbom", None), ("hogbom", 0.1), ("asp", None)]
)
def test_one_region_is_the_model_update_of_the_image(deconvolver, lower_level):
    """The same bits and the same record, also when a model exists, and in the steps of two
    levels, of which one diverges."""
    of_image, psf = _image()
    of_region = of_image.copy(deep=True)
    n_l, n_m = of_image.sizes["l"], of_image.sizes["m"]
    with_regions = {"region_psf_xds": _region_psfs([psf], [(0, n_l, 0, n_m)])}
    without, controls = {}, {"gain": 0.2}
    if deconvolver == "hogbom":
        without["exact_psf_subtraction"] = True
        shape = (1, 1, 2, *psf.shape)
        without["subtraction_psf_cube"] = np.broadcast_to(psf, shape).copy()
    else:
        # In Q, where the source is negative, another value than in I.
        controls["asp_residual_component_positive_only"] = None
    for threshold, max_iter in ((0.2, 1000), (0.02, 1000), (0.001, 30)):
        params = {
            **controls,
            "max_iter_per_cycle_updated": max_iter,
            "threshold_per_cycle": threshold,
        }
        if lower_level is not None:
            params["refinement_threshold_per_cycle"] = lower_level * threshold
        expected = deconvolve(of_image, deconvolver, {**params, **without})
        found, timing_df = IMAGERS["cube_mosaic"].model_update(
            of_region, deconvolver, {**params, **with_regions}
        )
        assert "T_deconvolve" in timing_df
        for name in ("SKY_MODEL", "SKY_RESIDUAL"):
            assert np.array_equal(of_region[name], of_image[name]), name
        assert found.keys() == expected.keys()
        for plane, fields in expected.items():
            assert fields["iter_done"][0] > 0
            assert found[plane] == {**fields, "n_diverged_windows": [0]}
            level = fields.get("refinement_threshold_per_cycle")
            assert level == (lower_level and [lower_level * threshold])


@pytest.mark.parametrize(
    "deconvolver, lower_level, n_at_once, max_point_sources",
    [
        ("hogbom", 0.02, None, 0),
        ("hogbom", 0.02, 1, 3),
        ("asp", None, 1, 0),
        ("asp", None, None, 3),
    ],
)
def test_the_residual_image_can_stay_as_it_is(
    deconvolver, lower_level, n_at_once, max_point_sources, monkeypatch
):
    """Then the planes of two channels, each with its own PSFs and primary beam, are cleaned
    in copies: small ones together, large ones one after the other. The fit of the listed
    point sources changes such copies, too. The sky model and the record are those of a model
    update that changes the residual."""
    module = import_module(deconvolve.__module__)
    assert [
        module.n_planes_copied(4, (n, n)) for n in (100, 1024, 1025, 1448, 3000)
    ] == [4, 4, 3, 2, 1]
    if n_at_once is not None:
        monkeypatch.setattr(module, "n_planes_copied", lambda *_: n_at_once)
    image, psf = _image()
    image.attrs |= field.empty_image(["I", "Q"]).attrs | image.attrs
    image.SKY_RESIDUAL.attrs["sky_convention"] = "flat_noise"
    # The noise of the image ends with this primary beam.
    image.PRIMARY_BEAM.attrs["method"] = "weight_matrix"
    image.PRIMARY_BEAM.values[..., 25:] = 0.1
    other = image.copy(deep=True).assign_coords(frequency=[3.1e9])
    other.SKY_RESIDUAL.values[:] *= 0.8
    other.MASK.values[..., :8] = False
    other.PRIMARY_BEAM.values[..., 20:] = 0.1
    squares = [(0, 12, 0, 15), (0, 12, 15, 30), (12, 24, 0, 15), (12, 24, 15, 30)]
    before = xr.concat([image, other], "frequency", data_vars="minimal")
    if max_point_sources:
        # One source is known: a part of its flux, and nearly its place.
        make_point_source_list(before, max_point_sources)
        ra_dec = field.source_ra_dec(field.CENTER, (20, 4), (24, 30))
        known = PointSources(np.array([[0.3, 0.0, 0.0, 0.0]]), ra_dec[None])
        for channel in range(2):
            set_point_sources_of_channel(before, (0, channel), known)
    images = [before.copy(deep=True) for _ in range(2)]
    region_psf_xds = xr.concat(
        [_region_psfs(4 * [psf**power], squares) for power in (1, 3)],
        "frequency",
        data_vars="minimal",
        coords="minimal",
        compat="override",
    )
    params = {
        "gain": 0.2,
        "threshold_per_cycle": 0.05,
        "primary_beam_limit": 0.2,
        "region_psf_xds": region_psf_xds,
        "max_point_sources": max_point_sources,
        # In Q, where the source is negative, another value than in I.
        "asp_residual_component_positive_only": None,
    }
    if deconvolver == "hogbom":
        del params["asp_residual_component_positive_only"]
        params["refinement_threshold_per_cycle"] = lower_level
    changed, kept = (
        deconvolve(img_xds, deconvolver, {**params, "keep_residual": keep})
        for img_xds, keep in zip(images, (False, True), strict=True)
    )
    for plane, fields in (*changed.items(), *kept.items()):
        # The fit leaves false peaks. The deconvolver stays above them.
        assert (fields["threshold_per_cycle"][0] > 0.05) == (max_point_sources > 0)
        assert fields["iter_done"][0] > 0 or (plane.pol == 1 and max_point_sources)
        if max_point_sources:
            assert fields["n_fitted_point_sources"][0] > 0
            assert fields.pop("t_fit_point_sources")[0] > 0.0
    np.testing.assert_equal(kept, changed)
    for name in {"SKY_MODEL", *before.data_vars} - {"SKY_RESIDUAL"}:
        assert np.array_equal(images[1][name], images[0][name], equal_nan=True), name
    assert np.array_equal(images[1].SKY_RESIDUAL, before.SKY_RESIDUAL)
    assert not np.array_equal(images[0].SKY_RESIDUAL, before.SKY_RESIDUAL)

    with pytest.raises(ValueError, match="keep_residual = True needs region_psf_xds"):
        deconvolve(images[0], deconvolver, {"keep_residual": True})


@pytest.mark.parametrize("with_regions", [False, True])
@pytest.mark.parametrize(
    "deconvolver, kernel, controls",
    [
        # I and Q are cleaned in calls of their own.
        ("asp", aspclean, {"asp_residual_component_positive_only": None}),
        # A search, and a step at the known sources.
        ("hogbom", hogbom, {"refinement_threshold_per_cycle": 0.02}),
    ],
)
def test_every_call_of_a_kernel_gets_the_limit_of_the_planes(
    deconvolver, kernel, controls, with_regions, monkeypatch
):
    clean_cube, limits = kernel.clean_cube, []

    def recorder(**arguments):
        limits.append(arguments["n_planes_at_once"])
        return clean_cube(**arguments)

    monkeypatch.setattr(kernel, "clean_cube", recorder)
    img_xds, psf = _image()
    params = {
        **controls,
        "max_iter_per_cycle_updated": 1000,
        "threshold_per_cycle": 0.2,
    }
    if with_regions:
        square = (0, img_xds.sizes["l"], 0, img_xds.sizes["m"])
        params["region_psf_xds"] = _region_psfs([psf], [square])
    IMAGERS["cube_mosaic"].model_update(
        img_xds, deconvolver, params, n_planes_at_once=3
    )
    assert len(limits) >= 2 and set(limits) == {3}


@pytest.mark.parametrize("deconvolver", ["hogbom", "asp"])
def test_the_planes_at_once_do_not_change_a_cube(deconvolver):
    """The same bits for four planes in four regions, with one or with four at once."""
    img_xds, psf = _image()
    squares = [(i, i + 12, j, j + 15) for i in (0, 12) for j in (0, 15)]
    psfs = [psf, psf**2, psf**3, psf]
    of_two = img_xds.SKY_RESIDUAL.values
    found = []
    for n_planes_at_once in (1, 4):
        residual = np.concatenate([of_two, -0.7 * of_two], axis=2)
        model = np.zeros_like(residual)
        planes = residual.shape[:3]
        results = model_update_by_regions(
            deconvolver,
            _region_psfs(psfs, squares),
            residual,
            model,
            np.ones(residual.shape, bool),
            np.full(planes, 300),
            np.full(planes, 0.1),
            {"gain": 0.2},
            4,
            n_planes_at_once=n_planes_at_once,
        )
        assert (model != 0).any(axis=(3, 4)).all()
        found.append({**results, "residual": residual, "model": model})
    for name, values in found[0].items():
        assert np.array_equal(values, found[1][name]), name


@pytest.mark.parametrize(
    "with_regions, keep_residual, positive_only",
    [
        (False, False, True),
        (False, False, None),
        (True, False, None),
        (True, True, None),
    ],
)
def test_asp_knows_the_planes_that_go_down_to_the_threshold(
    with_regions, keep_residual, positive_only, monkeypatch
):
    """The model update ends at the threshold of I, but above the one of Q. With
    ``keep_residual`` the planes are cleaned one after the other. With components of both
    signs in Q only (``None``), one field has a call for each of the two planes, too."""
    clean_cube, reached = aspclean.clean_cube, []
    module = import_module(deconvolve.__module__)
    monkeypatch.setattr(module, "n_planes_copied", lambda *_: 1)

    def recorder(**arguments):
        reached.extend(np.ravel(arguments["threshold_reached"]).tolist())
        return clean_cube(**arguments)

    monkeypatch.setattr(aspclean, "clean_cube", recorder)
    img_xds, psf = _image()
    params = {
        "max_iter_per_cycle_updated": 1000,
        "threshold_per_cycle": 0.2,
        "threshold": [0.2, 0.1],
        "keep_residual": keep_residual,
        "asp_residual_component_positive_only": positive_only,
    }
    if with_regions:
        square = (0, img_xds.sizes["l"], 0, img_xds.sizes["m"])
        params["region_psf_xds"] = _region_psfs([psf], [square])
    IMAGERS["cube_mosaic"].model_update(img_xds, "asp", params)
    assert reached == [True, False]


@pytest.mark.parametrize(
    "deconvolver, of_mask, whole",
    [("hogbom", {(12, 13), (10, 13)}, (18, 23)), ("asp", set(), (36, 45))],
)
def test_only_the_window_of_hogbom_ends_with_the_mask(
    deconvolver, of_mask, whole, monkeypatch
):
    """It has fewer pixels then, and the model update has the same bits: without FFTs, which
    would have another size. The mask of the first plane has a part of each of the four
    squares, and the other one is empty. Asp measures the noise outside the mask."""
    monkeypatch.setattr(subtract_response, "_N_DIRECT_PER_PIXEL", 1000)
    shapes, in_registry = [], DECONVOLVERS[deconvolver]

    class WithShapes:
        subtracts_double_size_psf = in_registry.subtracts_double_size_psf

        @staticmethod
        def deconvolve(**arguments):
            shapes.append(arguments["residual_cube"].shape[-2:])
            return in_registry.deconvolve(**arguments)

    monkeypatch.setitem(DECONVOLVERS, deconvolver, WithShapes)
    images, psf = [_image()[0] for _ in range(2)], _image()[1]
    squares = [(0, 12, 0, 15), (0, 12, 15, 30), (12, 24, 0, 15), (12, 24, 15, 30)]
    results = []
    for img_xds in images:
        img_xds.MASK[:] = False
        img_xds.MASK[0, 0, 0, 4:16, 9:22] = True
        img_xds.MASK[0, 0, 0, 7, 12] = False
        params = {
            "gain": 0.2,
            "threshold_per_cycle": 0.02,
            "region_psf_xds": _region_psfs(4 * [psf], squares),
        }
        results.append(deconvolve(img_xds, deconvolver, params, input_checked=True))
        monkeypatch.setattr(by_regions, "_box_of_mask", lambda _, *limits: limits)
    np.testing.assert_equal(*results)
    for name in ("SKY_MODEL", "SKY_RESIDUAL"):
        assert np.array_equal(images[0][name], images[1][name]), name
    n_call = len(shapes) // 2
    # The windows of the last two squares begin with the seventh row.
    assert set(shapes[:n_call]) == {*of_mask, whole}
    assert set(shapes[n_call:]) == {whole}


@pytest.mark.parametrize(
    "squares, n_channel, got",
    [([(0, 24, 0, 28)], 1, (1, 1, 24, 28)), ([(0, 24, 0, 30)], 2, (1, 2, 24, 30))],
)
def test_the_psfs_of_another_image_are_refused(squares, n_channel, got):
    img_xds, psf = _image()
    region_psf_xds = _region_psfs([psf], squares).isel(frequency=n_channel * [0])
    before = img_xds.copy(deep=True)
    message = re.escape(f"pixels of the image, (1, 1, 24, 30), got {got}")
    with pytest.raises(ValueError, match=message):
        deconvolve(img_xds, "hogbom", {"region_psf_xds": region_psf_xds})
    assert img_xds.identical(before)


# Four squares of 10 x 12 pixels. A window has 5 rows and 6 columns more on each side.
SQUARES = [(0, 10, 0, 12), (0, 10, 12, 24), (10, 20, 0, 12), (10, 20, 12, 24)]
# The second source is in the window of the first one, but not in its square.
A, B, C, D = (3, 4), (12, 5), (15, 20), (4, 20)
SKY = {A: 1.0, B: 0.7, C: -0.6, D: 0.3}


def _point_psfs():
    """The PSF 1 at one pixel, for each of the four squares."""
    psf = np.zeros((4, 40, 48))
    psf[:, 20, 24] = 1.0
    return psf


def _clean(
    psf,
    max_iter,
    deconvolver="hogbom",
    outside_mask=(),
    sky=SKY,
    squares=SQUARES,
    **deconvolve_params,
):
    """Clean the sources down to 0.1 with a gain of one half, each plane with its own
    ``max_iter``. The mask of the last plane does not have the pixels ``outside_mask``.
    Returns the residual, the model and the results."""
    n_plane = len(max_iter)
    residual = np.zeros((1, 1, n_plane, 20, 24), np.float32)
    mask = np.ones(residual.shape, bool)
    for pixel in outside_mask:
        mask[(0, 0, -1, *pixel)] = False
    for pixel, flux in sky.items():
        residual[(..., *pixel)] = flux
    model = np.full_like(residual, -0.0)  # it becomes 0.0 where 0.0 is added
    results = model_update_by_regions(
        deconvolver,
        _region_psfs(psf, squares),
        residual,
        model,
        mask if outside_mask else None,
        np.reshape(max_iter, (1, 1, n_plane)),
        np.full((1, 1, n_plane), 0.1),
        {"gain": 0.5, "max_iter_divergence": 5, **deconvolve_params},
        processing_function_threads=2,
    )
    return (
        residual[0, 0],
        model[0, 0],
        {k: v[0, 0].tolist() for k, v in results.items()},
    )


def test_the_iterations_and_stop_codes_of_a_plane():
    """The number of iterations is that of the halves down to 0.1. In the window of the
    first source there is the second one, whose three iterations count, too. It is not in
    the mask of the last plane."""
    max_iter = [100, 9, 0, 100]
    residual, model, results = _clean(_point_psfs(), max_iter, outside_mask=(B, D))
    assert results == {
        "iterations_performed": [3 + 4 + 3 + 3 + 2, 9, 0, 4 + 3],
        "stop_code": [
            MODEL_UPDATE_THRESHOLD_PER_CYCLE,
            MODEL_UPDATE_MAX_ITER_PER_CYCLE,
            MODEL_UPDATE_CONTINUE,
            MODEL_UPDATE_THRESHOLD_PER_CYCLE,
        ],
        "diverged": 4 * [False],
        "n_diverged_windows": 4 * [0],
    }
    n_iter = [
        {A: 4, B: 3, C: 3, D: 2},
        {A: 4, B: 2, C: 0, D: 0},  # they end in the second region
        dict.fromkeys(SKY, 0),
        {A: 4, B: 0, C: 3, D: 0},
    ]
    for plane, of_source in enumerate(n_iter):
        of_model, of_residual = np.zeros((2, 20, 24))
        for pixel, flux in SKY.items():
            of_residual[pixel] = flux * 0.5 ** of_source[pixel]
            of_model[pixel] = flux - of_residual[pixel]
        np.testing.assert_allclose(model[plane], of_model, rtol=0, atol=1e-6)
        np.testing.assert_allclose(residual[plane], of_residual, rtol=0, atol=1e-6)
    # A page of a sky model takes memory as soon as something is written.
    assert np.signbit(model[model == 0.0]).all()


@pytest.mark.parametrize("flip", [1, -1])
@pytest.mark.parametrize("n_pixel_for_threads", [0, 1 << 20])
def test_the_regions_that_a_psf_reaches_are_searched_again(
    n_pixel_for_threads, flip, monkeypatch
):
    """The source is at the edge of the third of five rows and of the third of six columns of
    regions, and the side lobes at the ends of its PSF are in the first row and in the fifth
    column. There nothing is above the threshold before the source is cleaned. With -1 all
    this is turned by 180 degrees."""
    monkeypatch.setattr(
        by_regions, "_SMALLEST_N_PIXEL_FOR_THREADS", n_pixel_for_threads
    )
    threads, largest_residual = [], by_regions.largest_residual

    def search(*of_square):
        threads.append(threading.get_ident())
        return largest_residual(*of_square)

    monkeypatch.setattr(by_regions, "largest_residual", search)
    squares = [(i, i + 4, j, j + 4) for i in range(0, 20, 4) for j in range(0, 24, 4)]
    psf = np.zeros((11, 11))
    psf[5, 5], psf[0, 5], psf[5, 10] = 1.0, -0.2, -0.2
    source = (8, 11) if flip == 1 else (19 - 8, 23 - 11)
    residual, model, _ = _clean(
        np.tile(psf[::flip, ::flip], (30, 1, 1)),
        [100],
        sky={source: 1.0},
        squares=squares,
    )
    # A gain of one half, down to 0.1.
    expected = np.zeros((20, 24))
    expected[8, 11] = 1 - 0.5**4
    expected[3, 11] = expected[8, 16] = 0.5 * 0.2 * expected[8, 11]
    np.testing.assert_allclose(model[0, ::flip, ::flip], expected, rtol=0, atol=1e-7)
    assert np.abs(residual).max() < 0.1
    # All 30, and those that wait and are at most 5 pixels away from each of the three.
    assert len(threads) <= 30 + (5 * 5 - 1) + (3 * 5 - 2) + (5 * 4 - 3)
    assert (threading.get_ident() in threads) == (n_pixel_for_threads > 0)


def _psfs_that_diverge():
    """The PSF of the third square has more than its peak two rows below."""
    psf = _point_psfs()
    psf[2, 20 + 2, 24] = 2.5
    return psf


def test_a_region_that_diverges_does_not_stop_the_others():
    """The first source is in the last row, where the PSF of its square does no harm, and the
    second one is not. So the residual of the window is smallest after the first iteration,
    and only this one counts. Without the first source nothing goes into the model."""
    psf = _psfs_that_diverge()
    first = (19, 8)
    sky = {first: 0.9, B: 0.7, C: -0.6, A: 1.0}
    _, model, results = _clean(psf, [1000], sky=sky)
    assert results["stop_code"] == [MODEL_UPDATE_DIVERGENCE] and results["diverged"][0]
    assert results["n_diverged_windows"] == [1]
    # A window has a source beside its square, too: A and B, then the kept run, then C and
    # what is left of the first source.
    assert results["iterations_performed"] == [(4 + 3) + 1 + (3 + 3)]
    for pixel in (A, C):
        assert abs(sky[pixel] - model[(0, *pixel)]) < 0.1
    assert model[(0, *first)] == pytest.approx(0.45)
    assert np.count_nonzero(model[0, 10:, :12]) == 1

    _, model, results = _clean(psf, [1000], sky={B: 0.7})
    assert results["stop_code"] == [MODEL_UPDATE_DIVERGENCE]
    assert results["iterations_performed"] == [0] and not model.any()


@pytest.mark.parametrize("rms, n_best", [((0.07, 0.05, 0.2), 2), ((0.08, 0.1), 0)])
def test_only_a_window_that_diverges_has_a_history(rms, n_best, monkeypatch):
    """The stand-in changes all that it gets, and in the window of the first source it
    diverges. There the RMS is 0.074 before the first iteration."""
    calls = []

    class Deconvolver:
        subtracts_double_size_psf = False

        @staticmethod
        def deconvolve(residual_cube, model_cube, mask_cube, deconvolve_params, **_):
            limit = deconvolve_params["max_iter_per_cycle_updated"]
            with_history = deconvolve_params["record_iteration_history"]
            peak = np.unravel_index(np.argmax(residual_cube), residual_cube.shape)
            largest, n_masked = residual_cube[peak], np.count_nonzero(mask_cube)
            calls.append((largest, n_masked, model_cube.max(), limit, with_history))
            diverges = largest == 1.0
            n_iter = min(limit, len(rms) if diverges else 1)
            residual_cube[:], model_cube[:], mask_cube[:] = 0.0, 0.0, False
            model_cube[peak] = 0.01 * n_iter
            shape = residual_cube.shape[:3]
            return {
                "iterations_performed": np.full(shape, n_iter),
                "stop_code": np.full(shape, 4 if diverges else 2),
                "n_point_components": np.full(shape, n_iter),
                "iteration_residual_rms": [[[rms]]],
            }

    monkeypatch.setitem(DECONVOLVERS, "changes_all", Deconvolver)
    sky = {A: 1.0, C: 0.6}
    _, model, results = _clean(_point_psfs(), [400], "changes_all", sky=sky)
    n_pixel = 15 * 18
    assert calls == [
        (1.0, n_pixel, 0.0, 200, False),
        (1.0, n_pixel, 0.0, 200, True),
        (1.0, n_pixel, 0.0, n_best, False),
        (pytest.approx(0.6), n_pixel, 0.0, 400 - n_best, False),
    ]
    assert model[(0, *A)] == pytest.approx(0.01 * n_best)
    assert model[(0, *C)] == pytest.approx(0.01)
    assert results["iterations_performed"] == [n_best + 1]
    assert results["n_point_components"] == [n_best + 1]
    assert results["stop_code"] == [MODEL_UPDATE_DIVERGENCE]
    assert results["n_diverged_windows"] == [1]


def _deconvolve(residual, model, monkeypatch, **controls):
    """One model update of an image with the squares, whose third one has the PSF that
    diverges. ``residual`` and ``model`` are the fluxes of single pixels. Returns the
    residual, the record of the plane and the messages on its windows."""
    messages, warnings = [], []
    monkeypatch.setattr(logger, "debug", lambda message, **_: messages.append(message))
    monkeypatch.setattr(logger, "warning", lambda text, **_: warnings.append(text))
    img_xds = _image()[0].isel(l=slice(20), m=slice(24), polarization=slice(1))
    img_xds = img_xds.copy(deep=True)
    img_xds["SKY_MODEL"] = xr.zeros_like(img_xds.SKY_RESIDUAL)
    img_xds.data_groups["model"] = {"sky": "SKY_MODEL"}
    img_xds.SKY_RESIDUAL[:], img_xds.MASK[:] = 0.0, True
    for name, sky in (("SKY_RESIDUAL", residual), ("SKY_MODEL", model)):
        for pixel, flux in sky.items():
            img_xds[name].values[(0, 0, 0, *pixel)] = flux
    region_psf_xds = _region_psfs(_psfs_that_diverge(), SQUARES)
    params = {"gain": 0.5, "region_psf_xds": region_psf_xds, **controls}
    (fields,) = deconvolve(img_xds, "hogbom", params).values()
    # The record of a run gives one for all of its model updates.
    assert warnings == []
    messages = [message for message in messages if "windows of a mosaic" in message]
    return img_xds.SKY_RESIDUAL.values[0, 0, 0], fields, messages


@pytest.mark.parametrize("lower_level, n_window", [(None, 1), (0.1, 3)])
def test_a_search_that_diverges_in_one_square(lower_level, n_window, monkeypatch):
    """The other squares go on, with two levels down to the lower one. Each of the searches
    down to 0.7, 0.49, 0.34 and 0.3 finds one of their sources, and the last three find the
    one that makes its window diverge. One message has all of these windows."""
    in_other_squares = {A: 1.0, C: -0.6, (3, 10): 0.4, D: 0.32}
    sky = {(19, 8): 0.9, B: 0.7, **in_other_squares}
    residual, fields, messages = _deconvolve(
        sky,
        {},
        monkeypatch,
        threshold_per_cycle=0.3,
        refinement_threshold_per_cycle=lower_level,
    )
    assert residual[B] == pytest.approx(0.7)
    for pixel in in_other_squares:
        assert abs(residual[pixel]) <= (lower_level or 0.3)
    assert fields["model_update_stop_code"] == [MODEL_UPDATE_DIVERGENCE]
    assert fields["n_diverged_windows"] == [n_window]
    (message,) = messages
    assert f"'hogbom' diverged in windows of a mosaic: {n_window} in the" in message
    assert "in the plane (0, 0, 0) (time, " in message


def test_a_step_at_known_sources_that_diverges_in_one_square(monkeypatch):
    """Cleaning one of the two components makes the residual at the other one larger. No
    search follows, so this is no divergence of the plane, and no message tells it."""
    sky = {(12, 5): 0.28, (14, 5): -0.1, A: 0.25}
    residual, fields, messages = _deconvolve(
        sky,
        dict.fromkeys(sky, 1.0),
        monkeypatch,
        threshold_per_cycle=0.3,
        refinement_threshold_per_cycle=0.1,
    )
    assert residual[12, 5] == pytest.approx(0.28) and abs(residual[A]) <= 0.1
    assert fields["model_update_stop_code"] == [MODEL_UPDATE_THRESHOLD_PER_CYCLE]
    assert fields["n_diverged_windows"] == [0] and messages == []


def test_the_divergence_limit_of_a_small_mask_around_one_source():
    """The source lies at the corner of four pixels, and the sky model has 5 % too much of it
    in these four. This leaves residuals of both signs side by side. In the mask of 197
    pixels their RMS rises by 4 % in the first iteration, although the clean converges. With
    the limit 1 nothing is cleaned, in this and in every later model update. With the
    default of the beam models the region reaches its level. The default still ends a region
    where each iteration makes the peak 0.5 % larger: it diverges."""
    l, m = np.arange(-24, 24)[:, None], np.arange(-30, 30)  # noqa: E741

    def response(l_0, m_0):
        """To a source of 1 Jy: a main lobe of 3 pixels on a wide foot of 12 pixels."""
        exponent = -4 * np.log(2) * ((l - l_0) ** 2 + (m - m_0) ** 2)
        return 0.7 * np.exp(exponent / 3**2) + 0.3 * np.exp(exponent / 12**2)

    four = sum(response(*pixel) for pixel in ((0, 0), (0, 1), (1, 0), (1, 1)))
    left = response(0.5, 0.5) - 1.05 / 4 * four
    point = np.where((l == 0) & (m == 0), 1.0, 0.0)
    wrong_sidelobe = point - 10.05 * np.where((l == 0) & (m == 1), 1.0, 0.0)
    level = 0.5 * abs(left).max()

    def clean(psf, sky, **controls):
        """The sky is in the first of two regions."""
        residual, mask = np.zeros((48, 30), np.float32), np.zeros((48, 30), bool)
        residual[:24] = sky[12:-12, 15:-15]
        mask[:24] = (l**2 + m**2 <= 8**2)[12:-12, 15:-15]
        model = np.zeros_like(residual)
        results = model_update_by_regions(
            "hogbom",
            _region_psfs([psf, psf], [(0, 24, 0, 30), (24, 48, 0, 30)]),
            *(array[None, None, None] for array in (residual, model, mask)),
            np.full((1, 1, 1), 1000),
            np.full((1, 1, 1), level),
            complete_cycle_control_params({"gain": 0.1, **controls}, wide_field=True),
        )
        return abs(residual[mask]).max(), model.any(), results["stop_code"].item()

    peak, has_model, stop_code = clean(response(0, 0), left, max_iter_divergence=1)
    assert stop_code == MODEL_UPDATE_DIVERGENCE and not has_model
    assert peak == pytest.approx(2 * level)
    peak, has_model, stop_code = clean(response(0, 0), left)
    assert stop_code == MODEL_UPDATE_THRESHOLD_PER_CYCLE and has_model
    assert peak <= level
    _, has_model, stop_code = clean(wrong_sidelobe, point)
    assert stop_code == MODEL_UPDATE_DIVERGENCE and not has_model


@pytest.mark.parametrize(
    "deconvolver, n_direct_per_pixel", [("hogbom", 1), ("hogbom", 0), ("asp", 1)]
)
def test_a_window_has_the_whole_response_to_its_components(
    deconvolver, n_direct_per_pixel, monkeypatch
):
    """The source is at one end of its square, and its side lobe at the other end: farther
    away than half of the window. With 0 the response comes from FFTs."""
    monkeypatch.setattr(subtract_response, "_N_DIRECT_PER_PIXEL", n_direct_per_pixel)
    psf = _point_psfs()
    psf[:, 20, [24 - 10, 24 + 10]] = 0.4
    sky = {(3, 1): 1.0, (3, 11): 0.4}
    residual, model, _ = _clean(
        psf,
        [1000],
        deconvolver,
        sky=sky,
        # They can put flux on every place that is above the threshold.
        **({"asp_residual_components": False} if deconvolver == "asp" else {}),
    )
    assert np.abs(residual).max() < 0.1
    assert model[0, 3, 1] == pytest.approx(1.0, abs=0.1)
    assert np.count_nonzero(model) == 1


class OnlyCounts:
    """A deconvolver that finds nothing. It says that it had as many iterations as
    ``n_iter`` has for each square, or all that it may have."""

    subtracts_double_size_psf = False
    n_iter, calls = iter(()), []

    @classmethod
    def deconvolve(cls, **arguments):
        cls.calls.append(arguments)
        limit = arguments["deconvolve_params"]["max_iter_per_cycle_updated"]
        n_iter = min(limit, next(cls.n_iter))
        shape = arguments["residual_cube"].shape[:3]
        return {
            "iterations_performed": np.full(shape, n_iter),
            "stop_code": np.full(shape, 1 if n_iter == limit else 2),
        }


@pytest.fixture
def only_counts(monkeypatch):
    def set_iterations(n_iter):
        monkeypatch.setattr(OnlyCounts, "n_iter", iter(n_iter))

    monkeypatch.setitem(DECONVOLVERS, "only_counts", OnlyCounts)
    monkeypatch.setattr(OnlyCounts, "calls", [])
    return set_iterations


def test_the_border_of_a_window(only_counts):
    """It has the residual outside the mask, where Asp measures the noise. The window of the
    first square has 15 x 18 pixels, and half of them more on each side."""
    only_counts([1])
    _clean(_point_psfs(), [1], "only_counts", outside_mask=(B, D))
    (call,) = OnlyCounts.calls
    residual, mask = np.zeros((29, 36)), np.zeros((29, 36), bool)
    mask[7:-7, 9:-9] = True
    mask[7 + B[0], 9 + B[1]] = False
    for pixel in (A, B, D):  # C is in the mask
        residual[7 + pixel[0], 9 + pixel[1]] = SKY[pixel]
    np.testing.assert_array_equal(call["mask_cube"][0, 0, 0], mask)
    np.testing.assert_allclose(call["residual_cube"][0, 0, 0], residual)
    assert call["psf_cube"].shape == (1, 1, 1, 29, 36)


@pytest.mark.parametrize(
    "max_iter, n_iter, limits",
    [
        # What the first square does not need is for the others.
        (1000, [10, 1000, 1000, 1000], [250, 330, 330, 330]),
        (300, 3 * [1000], 3 * [100]),
        (50, [1000], [50]),
    ],
)
def test_no_square_takes_the_iterations_of_the_others(
    max_iter, n_iter, limits, only_counts
):
    only_counts(n_iter)
    _, _, results = _clean(_point_psfs(), [max_iter], "only_counts")
    params = [call["deconvolve_params"] for call in OnlyCounts.calls]
    assert [of_call["max_iter_per_cycle_updated"] for of_call in params] == limits
    assert results["stop_code"] == [MODEL_UPDATE_MAX_ITER_PER_CYCLE]


@pytest.mark.parametrize(
    "lower_level, max_iter, n_iter, stop_code",
    [
        (None, 240, 135 + 35 + 22, MODEL_UPDATE_THRESHOLD_PER_CYCLE),
        (None, 3 * 135, 135 + 35 + 22, MODEL_UPDATE_THRESHOLD_PER_CYCLE),
        (None, 150, 150, MODEL_UPDATE_MAX_ITER_PER_CYCLE),
        (0.05, 400, 149 + 49 + 35, MODEL_UPDATE_THRESHOLD_PER_CYCLE),
        (0.05, 150, 150, MODEL_UPDATE_MAX_ITER_PER_CYCLE),
    ],
)
def test_a_square_that_needs_more_than_its_part_gets_another_turn(
    lower_level, max_iter, n_iter, stop_code, monkeypatch
):
    """Each iteration takes a twentieth. The first source needs 135 of them to get down to
    0.1. One third of 240 is only 80, and one third of 405 is just enough."""
    monkeypatch.setattr(by_regions, "_SMALLEST_N_ITER", 10)
    sky = {A: 100.0, C: -0.6, D: 0.3}
    residual, fields, _ = _deconvolve(
        sky,
        {},
        monkeypatch,
        gain=0.05,
        max_iter_per_cycle_updated=max_iter,
        threshold_per_cycle=0.1,
        refinement_threshold_per_cycle=lower_level,
    )
    assert fields["iter_done"] == [n_iter]
    assert fields["model_update_stop_code"] == [stop_code]
    is_ready = np.abs(residual).max() <= (lower_level or 0.1)
    assert is_ready == (stop_code == MODEL_UPDATE_THRESHOLD_PER_CYCLE)


@pytest.mark.parametrize(
    "of_squares, of_plane",
    [
        # The iterations of each square and its stop code; None for one that is not cleaned.
        ([(3, 2), (5, 2), (1, 2), (1, 2)], MODEL_UPDATE_THRESHOLD_PER_CYCLE),
        ([(3, 5), (5, 5), (1, 5), (1, 5)], MODEL_UPDATE_ALGORITHM),
        ([(3, 2), (5, 5), (1, 2), (1, 2)], MODEL_UPDATE_ALGORITHM),
        ([(3, 2), (5, 4), (1, 5), (1, 2)], MODEL_UPDATE_DIVERGENCE),
        ([(3, 2), (97, 1), None, None], MODEL_UPDATE_MAX_ITER_PER_CYCLE),
        # Asp has no code for a limit that its first components spend.
        ([(3, 2), (97, 0), None, None], MODEL_UPDATE_MAX_ITER_PER_CYCLE),
        ([(100, 0)], MODEL_UPDATE_MAX_ITER_PER_CYCLE),
        # It does nothing where the residual is not a number.
        ([(0, 0), None, None, None], MODEL_UPDATE_CONTINUE),
        ([(0, 0)], MODEL_UPDATE_CONTINUE),
    ],
)
def test_the_stop_code_of_a_plane(of_squares, of_plane, monkeypatch):
    n_square = len(of_squares)
    of_squares = [of_square for of_square in of_squares if of_square is not None]
    calls, of_square = iter(of_squares), []

    class Deconvolver:
        subtracts_double_size_psf = False

        @staticmethod
        def deconvolve(residual_cube, deconvolve_params, **_):
            # A window that diverges is cleaned again with a history, and then up to the
            # smallest RMS, here that before the first iteration.
            limit = deconvolve_params["max_iter_per_cycle_updated"]
            if limit > 0 and not deconvolve_params["record_iteration_history"]:
                of_square[:] = next(calls)
            n_iter, code = min(limit, of_square[0]), of_square[1]
            shape = residual_cube.shape[:3]
            return {
                "iterations_performed": np.full(shape, n_iter),
                "stop_code": np.full(shape, code),
                "n_point_components": np.full(shape, 2 * n_iter),
                "iteration_residual_rms": [[[np.ones(n_iter)]]],
            }

    monkeypatch.setitem(DECONVOLVERS, "of_squares", Deconvolver)
    _, _, results = _clean(
        _point_psfs()[:n_square],
        [100],
        deconvolver="of_squares",
        squares=SQUARES[:n_square],
    )
    assert list(calls) == [], "each of these squares must be cleaned once"
    n_iter = sum(n for n, code in of_squares if code != MODEL_UPDATE_DIVERGENCE)
    assert results["stop_code"] == [of_plane]
    assert results["iterations_performed"] == [n_iter]
    assert results["n_point_components"] == [2 * n_iter]
