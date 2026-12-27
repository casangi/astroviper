"""The steps of a residual update that go over all pixels of the image, in threads."""

import tracemalloc

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.image_analysis import (
    transform_polarization_basis as basis,
)
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform import (
    direct_fourier_transform as dft,
)
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.residual_update import predict_sky_model
from astroviper.processing_functions.imaging.residual_update.make_residual_image import (
    make_residual_image,
)
from astroviper.processing_functions.imaging.utils import row_blocks
from tests.unit.processing_functions.imaging import mosaic_test_data as data
from tests.unit.processing_functions.imaging.gridders.layered_gridder_cases import (
    THREADS,
    as_stokes_planes,
    grid_images,
    layered_case,
)

DIMS = ("time", "frequency", "polarization", "l", "m")


@pytest.mark.parametrize("correlations", [["RR", "RL", "LR", "LL"], ["RR", "LL"]])
def test_the_threads_do_not_change_the_normalized_stokes_images(
    monkeypatch, correlations
):
    """In blocks of three of the 7 lines. A plane without weights is divided by 1. The images
    of four correlations are complex, those of two are real."""
    monkeypatch.setattr(row_blocks, "_BLOCK_PIXELS", 3 * 10)
    monkeypatch.setattr(basis, "_LINES", 3)
    rng = np.random.default_rng(1)
    sums = rng.normal(size=(1, 2, len(correlations), 7, 10)).astype(np.float32)
    if len(correlations) == 4:
        sums = sums + 1j * sums[..., ::-1]
    weight = rng.uniform(1.0, 2.0, sums.shape[:3])
    weight[0, 1, 0] = 0.0
    results = []
    for threads in (1, 3):
        img_xds = xr.Dataset(
            {"SKY": (DIMS, sums.copy(), {"type": "sky"}), "WEIGHT": (DIMS[:3], weight)},
            coords={"polarization": correlations},
            attrs={
                "data_groups": {
                    "residual": {"sky": "SKY", "visibility_normalization": "WEIGHT"}
                }
            },
        )
        dft.normalize_dft_image(img_xds, processing_function_threads=threads)
        divided = img_xds.SKY.values.copy()
        basis.transform_polarization_basis(
            img_xds, "stokes", processing_function_threads=threads
        )
        results.append((divided, img_xds.SKY.values))
    for one, three in zip(*results, strict=True):
        np.testing.assert_array_equal(one, three)
    divisor = np.where(weight == 0.0, 1.0, weight)[..., None, None]
    np.testing.assert_array_equal(divided, (sums / divisor).astype(sums.dtype))
    of = dict(zip(correlations, np.moveaxis(divided, 2, 0), strict=True))
    stokes = [of["RR"] + of["LL"], of["RR"] - of["LL"]]
    if len(correlations) == 4:
        stokes[1:1] = [of["RL"] + of["LR"], 1j * (of["LR"] - of["RL"])]
    np.testing.assert_allclose(
        img_xds.SKY, 0.5 * np.stack(stokes, axis=2).real, rtol=0, atol=2e-7
    )


@pytest.mark.parametrize("gridder", ["w_projection", "a_projection", "aw_projection"])
def test_the_gridders_normalize_in_their_threads(monkeypatch, gridder):
    calls = []
    monkeypatch.setattr(
        dft, "normalize_dft_image", lambda *args, **kwargs: calls.append(kwargs)
    )
    arguments = {
        "image_params": {},
        "gcf_xds": None,
        "image_data_group_in_name": "residual",
        "image_data_group_out_name": "residual",
        "image_data_group_out_modified": {"sky": "SKY_RESIDUAL"},
        "overwrite": True,
        "image_data_variables_keep": [],
        "processing_function_threads": 3,
        "fft_backend": "scipy",
        "complex_dtype": np.complex64,
    }
    GRIDDERS[gridder].uv_to_image(None, **arguments)
    assert calls == [{"uv_sampling": False, "processing_function_threads": 3}]
    # The Stokes planes are made while the visibilities are gridded, or not at all.
    for name in (gridder, "direct_fourier_transform"):
        with pytest.raises(ValueError, match=f"to_stokes: {name} has no uv grid"):
            GRIDDERS[name].uv_to_image(None, **arguments, to_stokes=True)


def test_measurement_sets_share_the_search_for_the_pixels(monkeypatch):
    """The second pixel has flux in the channel of the second Measurement Set only: there the
    first one, which has no beam at this pixel, does not see it."""
    monkeypatch.setattr(row_blocks, "_BLOCK_PIXELS", 5 * 30)
    tangent_point, frequency = (1.0, 0.9), [1.1e9, 1.2e9]
    mosaics = [
        data.make_mosaic("circular", tangent_point, [(0.01, 0.0)], frequency=(value,))
        for value in frequency
    ]
    img_xds = data.make_image(tangent_point, 24, 30, 5e-3, frequency)
    pixels = [(10, 16), (9, 14)]
    stokes = np.array([(1.0, 0.1, -0.06, 0.02), (0.0, 0.0, 0.1, 0.0)])
    model = np.zeros((1, 2, 4, 24, 30))
    model[0, :, :, 10, 16], model[0, 1, :, 9, 14] = 0.5 * stokes[0], 0.5 * stokes[1]
    beam = np.full(model.shape, 0.5)
    beam[0, 0, :, 9, 14] = 0.0
    img_xds["PRIMARY_BEAM"], img_xds["SKY_MODEL"] = (DIMS, beam), (DIMS, model)
    img_xds.attrs["data_groups"]["model"] = {
        "sky": "SKY_MODEL",
        "primary_beam": "PRIMARY_BEAM",
    }
    searches = []
    search = predict_sky_model._pixels_to_predict

    def count(sky_model, threads):
        searches.append(threads)
        return search(sky_model, threads)

    monkeypatch.setattr(predict_sky_model, "_pixels_to_predict", count)
    predict_sky_model.predict_sky_model_visibilities(
        {f"ms_{i}": mosaic.ms_xdt for i, mosaic in enumerate(mosaics)},
        img_xds,
        {"antenna_responses": {f"ms_{i}": m.response for i, m in enumerate(mosaics)}},
        "corrected",
        instrument_polarization_basis="circular",
        processing_function_threads=3,
        complex_dtype=np.complex128,
    )
    assert searches == [3]
    lm = [(img_xds.l.values[i], img_xds.m.values[k]) for i, k in pixels]
    for mosaic, n_seen in zip(mosaics, (1, 2), strict=True):
        response = data.exact_responses(mosaic, tangent_point, lm[:n_seen])
        exact = np.einsum("...sd,ds", response, stokes[:n_seen])
        np.testing.assert_allclose(
            mosaic.ms_xdt.VISIBILITY_CYCLE_MODEL, exact, rtol=0.0, atol=1e-11
        )


def _residual_image(case, ps_xdt, img_xds, threads=THREADS):
    """``SKY_RESIDUAL`` in single precision, with its labels and attributes."""
    img_xds = img_xds.copy()
    img_xds.attrs = img_xds.attrs | {"data_groups": {"residual": {}}}
    make_residual_image(
        {name: ms_xds.copy() for name, ms_xds in ps_xdt.items()},
        img_xds,
        {"fft_padding": 1.2},
        case.gcf_xds,
        case.group,
        processing_function_threads=threads,
        complex_dtype=np.complex64,
        gridder=case.gridder.name,
    )
    return img_xds.SKY_RESIDUAL


@pytest.mark.parametrize("name", ["w_projection", "round beam"])
def test_the_residual_image_of_measurement_sets_with_different_correlations(name):
    """The gridder takes those with the same order together. If all have one order, the image
    of a correlation is complete at once and goes into its Stokes planes: the same bits as
    with the four images in memory. This must not be done for the image of some sets."""
    case = layered_case(name)
    threads = 1 if name == "w_projection" else THREADS
    options = {"dtype": np.complex64, "threads": threads}
    expected = as_stokes_planes(case, *grid_images(case, case.parts, **options))
    residual = _residual_image(case, case.parts, case.img_xds, threads)
    np.testing.assert_array_equal(residual, expected)

    first, *others = case.parts
    reordered = {first: case.parts[first].isel(polarization=[3, 1, 2, 0])}
    reordered |= {name: case.parts[name] for name in others}
    of_groups = _residual_image(case, reordered, case.img_xds, threads)
    atol = 1e-5 * np.abs(expected).max()
    np.testing.assert_allclose(of_groups, expected, rtol=0, atol=atol)
    for image in (residual, of_groups):
        assert image.polarization.values.tolist() == ["I", "Q", "U", "V"]
        assert image.attrs == {"type": "sky"}


def test_the_residual_image_takes_the_memory_of_one_correlation():
    """The Stokes planes of two channels, a padded uv plane, the sum of the layers of one
    image, and the factors of the pixels of a quadrant. Complex images of all correlations
    would take 32 bytes more for each pixel."""
    case = layered_case("w_projection")
    n = 1000
    axis = np.arange(n) - n // 2
    cell = np.abs(np.diff(case.img_xds.l.values[:2])) * case.img_xds.sizes["l"] / n
    img_xds = case.img_xds.isel(l=np.zeros(n, int), m=np.zeros(n, int))
    img_xds = img_xds.assign_coords(l=-cell * axis, m=cell * axis)
    _residual_image(case, case.parts, case.img_xds)  # the tables that stay in memory
    tracemalloc.start()
    try:
        residual = _residual_image(case, case.parts, img_xds)
        added = tracemalloc.get_traced_memory()[1] / n**2
    finally:
        tracemalloc.stop()
    assert residual.nbytes == 32 * n**2
    assert added < 32 + 16 * 1.2**2 + 16 + 10 + 16
