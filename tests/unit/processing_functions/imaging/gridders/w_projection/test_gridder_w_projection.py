"""GridderWProjection makes the images and visibilities of the direct Fourier transform.

The images are wide (``1 - n`` up to 0.05) and the baselines have a w term of four
turns at the image corner, with both signs of w. The references are the exact
transforms of the gridder ``"direct_fourier_transform"``, single sources written out
here, the anti-alias gridder for w = 0, and the relation between a transform and its
adjoint. The measured differences are given as those of Linux x86-64.
"""

import numpy as np
import pytest
import xarray as xr
import xradio.image.image_xds  # noqa: F401  (registers xr_img)
from scipy.constants import speed_of_light

from astroviper.processing_functions import fft
from astroviper.processing_functions.imaging.config_check.gridding import (
    check_gridding_kernel,
)
from astroviper.processing_functions.imaging.gridders.anti_alias.gridder_anti_alias import (
    GridderAntiAlias,
)
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.gridder_direct_fourier_transform import (
    GridderDirectFourierTransform as DFT,
)
from astroviper.processing_functions.imaging.gridders.w_projection import (
    gridder_w_projection,
)
from astroviper.processing_functions.imaging.gridders.w_projection.gridder_w_projection import (
    GridderWProjection,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    kept_half_width,
    map_error,
)
from astroviper.processing_functions.imaging.normalization import fourier_transform
from tests.utils.traced_memory import traced_memory

FREQUENCIES = np.array([1.0e9, 1.1e9, 1.3e9])
# Channel 0 goes to plane 0, the channels 1 and 2 to plane 1.
FREQUENCY_MAP = np.array([0, 1, 1])
CORRELATIONS = {2: ["RR", "LL"], 4: ["RR", "RL", "LR", "LL"]}
CELL = 4e-3
IMAGE_SIZE = (96, 120)
TURNS = 4.0
FFT_PADDING = 1.2
VISIBILITY_DIMS = ("time", "baseline_id", "frequency", "polarization")
REAL_OF = {np.complex64: np.float32, np.complex128: np.float64}
METHODS = ("grid", "grid_uv_sampling")

CASES = pytest.mark.parametrize("complex_dtype", [np.complex64, np.complex128])
N_CORRELATIONS = pytest.mark.parametrize("n_correlations", [2, 4])


def _n(l, m):  # noqa: E741
    return np.sqrt(1 - l**2 - m**2)


def _image(n_correlations, image_size=IMAGE_SIZE, cell=CELL):
    n_l, n_m = image_size
    image = xr.Dataset(
        coords={
            "time": [0.0],
            "frequency": FREQUENCIES[:2],
            "polarization": CORRELATIONS[n_correlations],
            "l": (np.arange(n_l) - n_l // 2) * -cell,
            "m": (np.arange(n_m) - n_m // 2) * cell,
        }
    )
    image.attrs = {"type": "image_dataset", "data_groups": {}}
    return image


def _corner(image):
    """The largest ``1 - n`` of the pixels, 1 for an image beyond the sphere."""
    r2 = float((image.l**2 + image.m**2).max())
    return 1 - np.sqrt(max(1 - r2, 0))


def _measurement_set(uvw_wavelengths, visibilities, n_correlations):
    """``uvw_wavelengths`` at the highest frequency."""
    ms_xds = xr.Dataset(
        {
            "VISIBILITY": (VISIBILITY_DIMS, visibilities),
            "UVW": (
                ("time", "baseline_id", "uvw_label"),
                uvw_wavelengths * speed_of_light / FREQUENCIES.max(),
            ),
        },
        coords={
            "frequency": FREQUENCIES,
            "polarization": CORRELATIONS[n_correlations],
        },
    )
    ms_xds.attrs["data_groups"] = {
        "base": {"correlated_data": "VISIBILITY", "uvw": "UVW"}
    }
    return ms_xds


def _random_measurement_set(
    image, seed=0, turns=TURNS, n_time=4, n_baseline=60, uv_cells=0.4
):
    """Random visibilities and weights, with u and v up to ``uv_cells`` over the cell
    of the image and ``turns`` turns of the w term at its corner, for both signs of w."""
    rng = np.random.default_rng(seed)
    n_correlations = image.sizes["polarization"]
    shape = (n_time, n_baseline, FREQUENCIES.size, n_correlations)
    cell = float(image.m[1] - image.m[0])
    uvw = rng.uniform(-1, 1, (n_time, n_baseline, 3))
    uvw *= [uv_cells / cell, uv_cells / cell, turns / _corner(image)]
    visibilities = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    # The weights of the correlations differ, those of RL and LR too.
    weights = rng.random(shape) + 0.1
    return _measurement_set(uvw, visibilities, n_correlations), weights


def _accumulate(
    gridder,
    method,
    ms_xds,
    weights,
    image,
    complex_dtype=np.complex128,
    params=None,
    threads=1,
    into=None,
    frequency_map=FREQUENCY_MAP,
    **options,
):
    """The accumulated array and the normalization of ``grid`` or ``grid_uv_sampling``,
    added to those of ``into``."""
    uv_sampling = method == "grid_uv_sampling"
    shape, dtype, _, _ = gridder.grid_layout(
        image,
        (1, 2, image.sizes["polarization"]),
        uv_sampling,
        FFT_PADDING,
        complex_dtype,
    )
    grid, normalization = into or (np.zeros(shape, dtype), np.zeros(shape[:3]))
    getattr(gridder, method)(
        ms_xds,
        image,
        gridder.make_gcf_xds(params, FFT_PADDING),
        weights,
        np.zeros(ms_xds.sizes["time"], dtype=int),
        frequency_map,
        np.arange(image.sizes["polarization"]),
        grid,
        normalization,
        "base",
        FFT_PADDING,
        threads,
        **options,
    )
    return grid, normalization


def _normalized(*args, **kwargs):
    grid, normalization = _accumulate(*args, **kwargs)
    return grid / normalization[..., None, None]


def _predict(
    gridder,
    ms_xds,
    image,
    model,
    params=None,
    threads=1,
    fft_padding=FFT_PADDING,
    **options,
):
    """The model visibilities of ``model``, written into ``ms_xds``."""
    gridder.degrid(
        ms_xds,
        image,
        gridder.make_gcf_xds(params, fft_padding),
        model,
        np.zeros(ms_xds.sizes["time"], dtype=int),
        FREQUENCY_MAP,
        np.arange(image.sizes["polarization"]),
        "base",
        "model",
        None,
        True,
        fft_padding,
        threads,
        "",
        **options,
    )
    return ms_xds["VISIBILITY_MODEL"].values


def _random_model(image, complex_dtype, seed=1, n_sources=100):
    """Sources at random pixels, complex with four correlations."""
    rng = np.random.default_rng(seed)
    n_correlations, n_l, n_m = (image.sizes[d] for d in ("polarization", "l", "m"))
    model = np.zeros((1, 2, n_correlations, n_l, n_m), dtype=np.complex128)
    pixels = (rng.integers(n_l, size=n_sources), rng.integers(n_m, size=n_sources))
    flux = rng.standard_normal((2, *model.shape[:3], n_sources))
    model[..., pixels[0], pixels[1]] = flux[0] + 1j * flux[1]
    if n_correlations == 2:
        return model.real.astype(REAL_OF[complex_dtype])
    return model.astype(complex_dtype)


def _kernel_error(params=None):
    """The largest error of the kernel along one axis of the image that is kept."""
    x = np.linspace(0, kept_half_width(FFT_PADDING), 201)
    return map_error(GridderWProjection.make_gcf_xds(params, FFT_PADDING), x).max()


def _difference(values, reference):
    """The largest difference, relative to the largest reference value."""
    return np.abs(values - reference).max() / np.abs(reference).max()


# --------------------------------------------------------------------------
# Interface
# --------------------------------------------------------------------------


def test_it_accumulates_into_images_with_the_kernel_of_the_anti_alias_gridder():
    """The roles are those of the direct Fourier transform, the kernel and its recipe
    those of the anti-alias gridder."""
    for constant, value in (
        ("name", "w_projection"),
        ("normalization", "sum_of_weights"),
        ("gcf_terms", ("anti_alias",)),
        ("applies_w_term", True),
        ("n_power", 1),
        ("grid_roles", DFT.grid_roles),
        ("grid_uv_sampling_roles", DFT.grid_uv_sampling_roles),
        ("degrid_role", "sky"),
        ("degrid_dims", ("l", "m")),
    ):
        assert getattr(GridderWProjection, constant) == value
    recipe = {"type": "exponential_semicircle", "support": 7}
    for params in (None, recipe):
        assert GridderWProjection.resolve_gridding_kernel_params(
            params
        ) == GridderAntiAlias.resolve_gridding_kernel_params(params)
        xr.testing.assert_identical(
            GridderWProjection.make_gcf_xds(params, FFT_PADDING),
            GridderAntiAlias.make_gcf_xds(params, FFT_PADDING),
        )


# --------------------------------------------------------------------------
# Against the direct Fourier transform
# --------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
@CASES
@N_CORRELATIONS
def test_the_image_is_the_direct_fourier_transform(
    method, n_correlations, complex_dtype
):
    """Measured: at most 1.2e-5 for the image and 2e-6 for the point spread function in
    both precisions; the largest error of the kernel is 1.5e-5."""
    image = _image(n_correlations)
    ms_xds, weights = _random_measurement_set(image)
    exact = _normalized(DFT, method, ms_xds, weights, image)
    actual = _normalized(
        GridderWProjection, method, ms_xds, weights, image, complex_dtype
    )
    assert np.iscomplexobj(actual) == (method == "grid" and n_correlations == 4)
    assert _difference(actual, exact) <= _kernel_error()


@pytest.mark.parametrize("turns", [TURNS, 1e-4])
@CASES
@N_CORRELATIONS
def test_the_prediction_is_the_direct_fourier_transform(
    n_correlations, complex_dtype, turns
):
    """Measured: at most 6e-6 in both precisions. A small w term counts too: 1e-4 turns
    make a difference of 2e-4."""
    image = _image(n_correlations)
    ms_xds, _ = _random_measurement_set(image, turns=turns)
    model = _random_model(image, complex_dtype)
    actual = _predict(GridderWProjection, ms_xds.copy(), image, model)
    assert actual.dtype == np.complex128
    exact = _predict(DFT, ms_xds.copy(), image, model)
    assert _difference(actual, exact) <= _kernel_error()


@pytest.mark.parametrize("method", METHODS)
def test_the_comparisons_see_the_w_term(method):
    """Without w the images of the data of these tests are others."""
    image = _image(2)
    ms_xds, weights = _random_measurement_set(image)
    exact = _normalized(DFT, method, ms_xds, weights, image)
    ms_xds.UVW[..., 2] = 0
    assert _difference(_normalized(DFT, method, ms_xds, weights, image), exact) > 0.1


@pytest.mark.parametrize("image_size", [(75, 98), (64, 51)])
def test_odd_image_sizes_and_a_gap_in_w(image_size):
    """The w terms of two of the times are larger by 30 turns at the image corner."""
    image = _image(2, image_size)
    ms_xds, weights = _random_measurement_set(image)
    ms_xds.UVW[:2, :, 2] += 30 / _corner(image) * speed_of_light / FREQUENCIES.max()
    for method in METHODS:
        exact = _normalized(DFT, method, ms_xds, weights, image)
        actual = _normalized(GridderWProjection, method, ms_xds, weights, image)
        assert _difference(actual, exact) <= _kernel_error()
    model = _random_model(image, np.complex128)
    exact = _predict(DFT, ms_xds.copy(), image, model)
    actual = _predict(GridderWProjection, ms_xds.copy(), image, model)
    assert _difference(actual, exact) <= _kernel_error()


@pytest.mark.parametrize(
    "params",
    [
        {"type": "exponential_semicircle", "support": 7},
        {"type": "prolate_spheroidal_casa"},
    ],
    ids=["exponential_semicircle", "casa"],
)
def test_other_kernels(params):
    """A kernel with a linear and one with a nearest lookup of its table. The errors
    along u, v and w add up; measured: at most 1.1 times the error along one axis."""
    image = _image(2)
    ms_xds, weights = _random_measurement_set(image)
    exact = _normalized(DFT, "grid", ms_xds, weights, image)
    actual = _normalized(
        GridderWProjection, "grid", ms_xds, weights, image, params=params
    )
    assert _difference(actual, exact) <= 3 * _kernel_error(params)
    model = _random_model(image, np.complex128)
    exact = _predict(DFT, ms_xds.copy(), image, model)
    actual = _predict(GridderWProjection, ms_xds.copy(), image, model, params)
    assert _difference(actual, exact) <= 3 * _kernel_error(params)


def test_a_finer_kernel_takes_both_to_a_millionth():
    """The layers have no error of their own: with a kernel whose error is 1.9e-7 the
    results of a single precision image are within 1.4e-7 and 5e-8 of the exact ones."""
    params = {"type": "exponential_semicircle", "support": 13, "oversampling": 10000}
    image = _image(4)
    ms_xds, weights = _random_measurement_set(image)
    model = _random_model(image, np.complex64)
    data = (ms_xds, weights, image, np.complex64)
    for actual, exact in (
        (
            _normalized(GridderWProjection, "grid", *data, params),
            _normalized(DFT, "grid", ms_xds, weights, image),
        ),
        (
            _predict(GridderWProjection, ms_xds.copy(), image, model, params),
            _predict(DFT, ms_xds.copy(), image, model),
        ),
    ):
        assert _difference(actual, exact) <= 5e-7


@pytest.mark.parametrize("turns", [0.15, 1.0])
def test_the_kernel_of_casa_without_padding(turns):
    """The error of this kernel reaches 1 at the edge of an image without padding.
    Neither the phase centre, at one end of the range along w, nor a source inside of
    the image whose w term is as large as that error may get it. Measured: rms errors
    of at most 1e-2, as for the anti-alias gridder at the inner source."""
    image = _image(2)
    ms_xds, _ = _random_measurement_set(image, turns=turns)
    for pixel in ((48, 60), (82, 102)):
        model = np.zeros((1, 2, 2, *IMAGE_SIZE))
        model[..., pixel[0], pixel[1]] = 1.0
        exact = _predict(DFT, ms_xds.copy(), image, model)
        actual = _predict(
            GridderWProjection,
            ms_xds.copy(),
            image,
            model,
            {"type": "prolate_spheroidal_casa"},
            fft_padding=1.0,
        )
        assert np.sqrt(np.mean(np.abs(actual - exact) ** 2)) <= 2e-2


def test_a_kernel_that_is_too_wide_for_the_padding_is_refused():
    """The corrections of three axes multiply in the corner of the image; the
    anti-alias gridder takes the same kernel, with two."""
    params = {"type": "exponential_semicircle", "support": 13}
    assert GridderAntiAlias.make_gcf_xds(params, 1.05)
    assert GridderWProjection.make_gcf_xds(params, 1.1)
    with pytest.raises(ValueError, match="support 13 is too wide.*fft_padding=1.05"):
        check_gridding_kernel("w_projection", params, fft_padding=1.05)


def test_the_samples_that_are_left_out():
    """Samples with a NaN or a zero weight, a NaN visibility or a NaN w count
    neither in the image nor in the normalization; a visibility of zero counts."""
    image = _image(4)
    ms_xds, weights = _random_measurement_set(image)
    weights[0, 3] = np.nan
    weights[1, 5, 1] = 0.0
    weights[2, 7, 0, 2] = np.nan
    ms_xds.VISIBILITY[3, 9, 2] = np.nan
    ms_xds.VISIBILITY[:2] = 0.0
    ms_xds.UVW[2, 11, 2] = np.nan
    for method in METHODS:
        exact = _normalized(DFT, method, ms_xds, weights, image)
        actual = _normalized(GridderWProjection, method, ms_xds, weights, image)
        assert np.isfinite(actual).all()
        assert _difference(actual, exact) <= _kernel_error()


def test_a_plane_without_samples_is_zero():
    """One whose weights are zero, and one without a channel."""
    image = _image(2)
    ms_xds, weights = _random_measurement_set(image)
    none_in_channel_0 = weights.copy()
    none_in_channel_0[..., 0, :] = 0.0
    for used_weights, frequency_map in (
        (none_in_channel_0, FREQUENCY_MAP),
        (weights, np.array([1, 1, 1])),
    ):
        grid, normalization = _accumulate(
            GridderWProjection,
            "grid",
            ms_xds,
            used_weights,
            image,
            frequency_map=frequency_map,
        )
        assert (grid[:, 0] == 0).all() and (normalization[:, 0] == 0).all()
        assert (np.abs(grid[:, 1]).max(axis=(-2, -1)) > 0).all()


# --------------------------------------------------------------------------
# Single sources, without another transform as the reference
# --------------------------------------------------------------------------


@pytest.mark.parametrize("pixel", [(48, 60), (70, 40), (1, 118), (0, 0)])
def test_a_source_has_the_flux_density_n_s(pixel):
    """A source of flux density S gives the image n S at its pixel, and the model
    n S gives the visibilities of the source, at the phase centre and up to the
    corner, where the w term makes four turns. Measured: at most 1e-6 and 4e-5."""
    image = _image(4)
    ms_xds, weights = _random_measurement_set(image)
    l, m = float(image.l[pixel[0]]), float(image.m[pixel[1]])  # noqa: E741
    n = _n(l, m)
    flux = np.array([1.0, 0.2 - 0.1j, 0.2 + 0.1j, 0.8])
    uvw = ms_xds.UVW.values[:, :, None] * (FREQUENCIES / speed_of_light)[:, None]
    phase = 2 * np.pi * (uvw @ [l, m, n - 1])
    ms_xds["VISIBILITY"] = (VISIBILITY_DIMS, np.exp(1j * phase)[..., None] * flux)

    images = _normalized(GridderWProjection, "grid", ms_xds, weights, image)
    difference = images[0, :, :, pixel[0], pixel[1]] - n * flux
    assert np.abs(difference).max() <= 2e-6

    model = np.zeros(images.shape, dtype=np.complex128)
    model[..., pixel[0], pixel[1]] = n * flux
    visibilities = _predict(GridderWProjection, ms_xds, image, model)
    assert np.abs(visibilities - ms_xds.VISIBILITY.values).max() <= 5e-5


# --------------------------------------------------------------------------
# The adjoint pair
# --------------------------------------------------------------------------


def test_grid_and_degrid_are_adjoint():
    """``<grid(V), M / n**2> = <W S V, degrid(M)>``: the image has the factor n, the
    prediction 1 / n and the division by S, the stencil sums of a sample along u and
    v. S is the normalization of the sample alone with a weight of 1."""
    image = _image(4)
    ms_xds, weights = _random_measurement_set(image, n_time=1, n_baseline=12)
    model = _random_model(image, np.complex128)
    stencil_sums = np.empty(weights.shape)
    for baseline in range(12):
        one = ms_xds.isel(baseline_id=[baseline])
        for channel in range(FREQUENCIES.size):
            weight = np.zeros((1, 1, FREQUENCIES.size, 4))
            weight[:, :, channel] = 1.0
            _, normalization = _accumulate(
                GridderWProjection, "grid_uv_sampling", one, weight, image
            )
            stencil_sums[0, baseline, channel] = normalization.sum(axis=(0, 1))

    grid, normalization = _accumulate(
        GridderWProjection, "grid", ms_xds, weights, image
    )
    np.testing.assert_allclose(
        normalization.sum(axis=(0, 1)),
        (weights * stencil_sums).sum(axis=(0, 1, 2)),
        rtol=1e-12,
    )
    in_the_image = np.vdot(model / _n(image.l, image.m).values ** 2, grid)
    in_the_samples = np.vdot(
        _predict(GridderWProjection, ms_xds, image, model),
        weights * stencil_sums * ms_xds.VISIBILITY.values,
    )
    assert abs(in_the_image - in_the_samples) <= 1e-12 * abs(in_the_samples)


# --------------------------------------------------------------------------
# The layers in w
# --------------------------------------------------------------------------


def _anti_alias_image(ms_xds, weights, image, uv_sampling):
    """The image or the point spread function of the anti-alias gridder."""
    gridder = GridderAntiAlias
    method = "grid_uv_sampling" if uv_sampling else "grid"
    roles = getattr(gridder, f"{method}_roles")
    grid, normalization = _accumulate(gridder, method, ms_xds, weights, image)
    img_xds = image.copy()
    dims = ("time", "frequency", "polarization")
    img_xds.attrs["data_groups"] = {"residual": dict(roles)}
    for name, dimensions, values in zip(
        roles.values(), ((*dims, "u", "v"), dims), (grid, normalization), strict=True
    ):
        img_xds[name] = (dimensions, values)
    role = "point_spread_function" if uv_sampling else "sky"
    gridder.uv_to_image(
        img_xds,
        {"fft_padding": FFT_PADDING, "image_size": list(IMAGE_SIZE)},
        gridder.make_gcf_xds(None, FFT_PADDING),
        "residual",
        "residual",
        {role: "IMAGE"},
        True,
        [],
        1,
        "scipy",
        np.complex128,
    )
    return img_xds["IMAGE"].transpose(*dims, "l", "m").values


@pytest.mark.parametrize("uv_sampling", [False, True], ids=METHODS)
@N_CORRELATIONS
def test_without_w_the_image_is_n_times_that_of_the_anti_alias_gridder(
    n_correlations, uv_sampling
):
    image = _image(n_correlations)
    ms_xds, weights = _random_measurement_set(image, turns=0.0)
    actual = _normalized(
        GridderWProjection, METHODS[uv_sampling], ms_xds, weights, image
    )
    expected = _n(image.l, image.m).values * _anti_alias_image(
        ms_xds, weights, image, uv_sampling
    )
    assert _difference(actual, expected) <= 1e-12


@N_CORRELATIONS
def test_without_w_the_prediction_is_that_of_the_anti_alias_gridder(n_correlations):
    """Of the model divided by ``n``."""
    image = _image(n_correlations)
    ms_xds, _ = _random_measurement_set(image, turns=0.0)
    model = _random_model(image, np.complex128)
    actual = _predict(GridderWProjection, ms_xds.copy(), image, model)

    dims = ("time", "frequency", "polarization", "l", "m")
    img_xds = image.assign(SKY_MODEL=(dims, model / _n(image.l, image.m).values))
    img_xds.attrs["data_groups"] = {"model": {"sky": "SKY_MODEL"}}
    GridderAntiAlias.image_to_uv(
        img_xds,
        {"fft_padding": FFT_PADDING, "image_size": list(IMAGE_SIZE)},
        GridderAntiAlias.make_gcf_xds(None, FFT_PADDING),
        "frequency",
        "model",
        "model",
        {"visibility": "MODEL_UV"},
        True,
        None,
        1,
        "scipy",
        None,
        np.complex128,
        None,
    )
    expected = _predict(GridderAntiAlias, ms_xds, image, img_xds["MODEL_UV"].values)
    assert _difference(actual, expected) <= 1e-12


def _count_layers(monkeypatch, ms_xds, weights, image):
    """The FFTs of the first image plane of one correlation."""
    calls = []
    transform = fourier_transform.ifft_uv_to_lm

    def counted(*args, **kwargs):
        calls.append(None)
        return transform(*args, **kwargs)

    monkeypatch.setattr(fourier_transform, "ifft_uv_to_lm", counted)
    weights = weights.copy()
    weights[..., 1:, :] = 0
    weights[..., 1:] = 0
    _accumulate(GridderWProjection, "grid", ms_xds, weights, image)
    return len(calls)


def test_the_number_of_layers_follows_from_the_data(monkeypatch):
    """One layer without a w term above the error of the kernel, 2e-6 rad in the middle
    of the image; otherwise the range of w over ``0.95 / (fft_padding R)`` plus the
    support of 9 layers, and no layer in a gap between the samples."""
    image = _image(2)
    distance = 0.95 / (FFT_PADDING * _corner(image))
    for turns, expected in ((1e-7, 1), (1e-5, 9)):
        ms_xds, weights = _random_measurement_set(image, turns=turns)
        assert _count_layers(monkeypatch, ms_xds, weights, image) == expected

    def layers(w):
        """``w`` of the samples in layer distances at the first frequency."""
        scale = FREQUENCIES.max() / FREQUENCIES[0] * distance
        uvw = ms_xds.UVW.values * FREQUENCIES.max() / speed_of_light
        uvw[..., 2] = np.resize(w, uvw.shape[:2]) * scale
        data = _measurement_set(uvw, ms_xds.VISIBILITY.values, 2)
        return _count_layers(monkeypatch, data, weights, image)

    assert layers([-20.2, 0.3]) == 18
    assert layers(np.linspace(-20.2, 0.3, 240)) == 9 + 20


# --------------------------------------------------------------------------
# What the callers rely on
# --------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_the_measurement_sets_of_an_image_add_up_with_their_weights(method):
    """One set needs many layers, the other one without a w term a single one. The
    values of the kernel along w add up to 1 in both, also for a kernel whose stencil
    sum is 2.8: the normalization is that of the anti-alias gridder."""
    params = {"type": "exponential_semicircle", "support": 9}
    image = _image(2)
    data = [
        _random_measurement_set(image, seed, turns)
        for seed, turns in enumerate((TURNS, 0.0))
    ]

    def accumulate(gridder, params):
        sums = None
        for ms_xds, weights in data:
            sums = _accumulate(
                gridder, method, ms_xds, weights, image, params=params, into=sums
            )
        return sums

    grid, normalization = accumulate(GridderWProjection, params)
    exact, sum_of_weights = accumulate(DFT, None)
    assert _difference(
        grid / normalization[..., None, None],
        exact / sum_of_weights[..., None, None],
    ) <= 3 * _kernel_error(params)
    _, expected = accumulate(GridderAntiAlias, params)
    np.testing.assert_allclose(normalization, expected, rtol=1e-12)


@CASES
def test_samples_that_are_not_predicted_keep_their_values(complex_dtype):
    """Those beyond the uv grid, with a NaN in uvw, or NaN themselves. The others are
    those of a new variable, also when the present one is single precision."""
    image = _image(2)
    ms_xds, _ = _random_measurement_set(image)
    ms_xds.UVW[0, 0, 0] = 2.0 / CELL * speed_of_light / FREQUENCIES.max()
    ms_xds.UVW[1, 1, 2] = np.nan
    model = _random_model(image, np.complex128)
    new = _predict(GridderWProjection, ms_xds.copy(), image, model)
    present = np.full(ms_xds.VISIBILITY.shape, 0.3 - 0.2j, complex_dtype)
    present[2, 2, 1, 0] = np.nan
    ms_xds["VISIBILITY_MODEL"] = (VISIBILITY_DIMS, present.copy())
    kept = np.zeros(present.shape, dtype=bool)
    kept[0, 0] = kept[1, 1] = kept[2, 2, 1, 0] = True

    actual = _predict(GridderWProjection, ms_xds, image, model)
    assert actual.dtype == complex_dtype
    np.testing.assert_array_equal(
        actual, np.where(kept, present, new.astype(complex_dtype))
    )
    assert (new[~kept] != 0).all()
    assert ms_xds.attrs["data_groups"]["model"]["correlated_data"] == "VISIBILITY_MODEL"


@pytest.mark.parametrize("method", [*METHODS, "degrid"])
def test_the_samples_are_read_in_blocks(monkeypatch, method):
    """Blocks of 20 rows, one of them without uvw, change the results by rounding
    only. The memory grows with the rows by less than 40 of the 168 bytes that a row
    of the measurement set has: there are no copies of all samples."""
    image = _image(2, (30, 40), cell=1e-2)
    model = _random_model(image, np.complex128)

    def data(n_time):
        ms_xds, weights = _random_measurement_set(image, n_time=n_time, n_baseline=50)
        ms_xds["VISIBILITY_MODEL"] = (VISIBILITY_DIMS, np.ones(weights.shape, complex))
        return ms_xds, weights

    def run(ms_xds, weights):
        if method == "degrid":
            return _predict(GridderWProjection, ms_xds, image, model)
        return _accumulate(GridderWProjection, method, ms_xds, weights, image)[0]

    ms_xds, weights = data(4)
    ms_xds.UVW[2, 20:40] = np.nan
    expected = run(ms_xds, weights).copy()
    monkeypatch.setattr(gridder_w_projection, "_BLOCK_SIZE", 40)
    assert _difference(run(ms_xds, weights), expected) <= 1e-10

    monkeypatch.setattr(gridder_w_projection, "_BLOCK_SIZE", 500)
    peaks = []
    for n_time in (10, 60):
        ms_xds, weights = data(n_time)
        peaks.append(traced_memory(lambda one=(ms_xds, weights): run(*one))[0])
    assert peaks[1] - peaks[0] <= 40 * 50 * 50


def test_pixels_beyond_the_celestial_sphere():
    """They are zero in the image and not read from a model; the others are right."""
    image = _image(2, (24, 36), cell=0.07)
    beyond = image.l.values[:, None] ** 2 + image.m.values**2 >= 1
    assert beyond[0, 0] and not beyond[12, 18]
    ms_xds, weights = _random_measurement_set(image, uv_cells=0.3)
    images = _normalized(GridderWProjection, "grid", ms_xds, weights, image)
    assert (images[..., beyond] == 0).all()

    l, m = float(image.l[4]), float(image.m[11])  # noqa: E741
    assert _n(l, m) < 0.7
    uvw = ms_xds.UVW.values[:, :, None] * (FREQUENCIES / speed_of_light)[:, None]
    phase = 2 * np.pi * (uvw @ [l, m, _n(l, m) - 1])
    model = np.zeros(images.shape)
    model[..., 4, 11] = _n(l, m)
    model[..., beyond] = np.nan
    visibilities = _predict(GridderWProjection, ms_xds, image, model)
    assert np.abs(visibilities - np.exp(1j * phase)[..., None]).max() <= 2e-5


@pytest.mark.parametrize("threads, kernels", [(3, None), (3, "ref1"), (3, "fast")])
def test_threads_and_other_implementations_of_the_kernels(threads, kernels):
    """The images and visibilities agree to rounding, which the corrections of the
    image corners raise to 1e-11 where threads add in another order."""
    if kernels == "fast":
        pytest.importorskip("astroviper._kernels.fast.grid._grid_fast_ext")
    options = {"threads": threads, "kernels": kernels}
    image = _image(4)
    ms_xds, weights = _random_measurement_set(image)
    for method in METHODS:
        data = (GridderWProjection, method, ms_xds, weights, image)
        expected, expected_sum = _accumulate(*data)
        grid, normalization = _accumulate(*data, **options)
        assert _difference(grid, expected) <= 1e-10
        assert _difference(normalization, expected_sum) <= 1e-13
    model = _random_model(image, np.complex128)
    expected = _predict(GridderWProjection, ms_xds.copy(), image, model)
    actual = _predict(GridderWProjection, ms_xds, image, model, **options)
    assert _difference(actual, expected) <= 1e-13


@pytest.mark.parametrize("fft_backend", ["numpy", "scipy", "pyfftw"])
def test_the_ffts_run_in_the_library_of_the_run(monkeypatch, fft_backend):
    if fft_backend == "pyfftw":
        pytest.importorskip("pyfftw")
    image = _image(2)
    ms_xds, weights = _random_measurement_set(image)
    model = _random_model(image, np.complex128)
    expected = [
        _accumulate(GridderWProjection, method, ms_xds, weights, image)[0]
        for method in METHODS
    ]
    expected.append(_predict(GridderWProjection, ms_xds.copy(), image, model))

    libraries = []
    for name in ("fft2", "ifft2"):
        transform = getattr(fft, name)

        def recorded(*args, transform=transform, **kwargs):
            libraries.append(kwargs["fft_backend"])
            return transform(*args, **kwargs)

        monkeypatch.setattr(fft, name, recorded)
    for method, reference in zip(METHODS, expected, strict=False):
        actual, _ = _accumulate(
            GridderWProjection,
            method,
            ms_xds,
            weights,
            image,
            fft_backend=fft_backend,
        )
        assert _difference(actual, reference) <= 1e-10
    actual = _predict(GridderWProjection, ms_xds, image, model, fft_backend=fft_backend)
    assert _difference(actual, expected[-1]) <= 1e-12
    assert len(libraries) > 3 and set(libraries) == {fft_backend}


@pytest.mark.parametrize(
    "method, images", [("grid", 2.1), ("grid_uv_sampling", 1.6), ("degrid", 1.1)]
)
def test_one_padded_plane_is_in_memory_at_a_time(method, images):
    """Beside it there are only the sum of the layers and one quadrant of each factor of
    the pixels: less than ``images`` complex images, whatever the number of layers and
    planes."""
    image = _image(4, (384, 400), cell=1e-3)
    ms_xds, weights = _random_measurement_set(image, turns=1, n_time=1, n_baseline=30)
    model = _random_model(image, np.complex128)
    held = 0

    def run():
        nonlocal held
        if method == "degrid":
            _predict(GridderWProjection, ms_xds, image, model)
        else:
            grid, _ = _accumulate(GridderWProjection, method, ms_xds, weights, image)
            held = grid.nbytes

    peak, _ = traced_memory(run)
    assert peak - held <= 16 * (480 * 480 + images * 384 * 400)


def test_a_plane_map_that_does_not_fit_is_refused():
    image = _image(2)
    ms_xds, weights = _random_measurement_set(image)
    arguments = [
        ms_xds,
        image,
        GridderWProjection.make_gcf_xds(None, FFT_PADDING),
        weights,
        np.zeros(4, dtype=int),
        np.array([0, 1, 2]),
        np.arange(2),
        np.zeros((1, 2, 2, *IMAGE_SIZE)),
        np.zeros((1, 2, 2)),
        "base",
        FFT_PADDING,
        1,
    ]
    for method in METHODS:
        with pytest.raises(ValueError, match="frequency_map must give each"):
            getattr(GridderWProjection, method)(*arguments)
