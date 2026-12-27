# run using eg
# python -m pytest ../astroviper/tests/domain/imaging/test_fft_ifft.py

import tracemalloc
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.fft
import xarray as xr

from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
    transform_polarization_basis,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    CASA_GRIDDING_KERNEL_PARAMS,
    correction_1D,
    make_gridding_kernel,
)
from astroviper.processing_functions.imaging.normalization.fourier_transform import (
    fft_lm_to_uv,
    ifft_uv_to_lm,
)
from astroviper.processing_functions.imaging.normalization.normalize_image import (
    fft_norm_img_xds,
    ifft_norm_img_xds,
)
from astroviper.processing_functions.imaging.utils import row_blocks


class FFTTest(unittest.TestCase):
    def test_fft_ifft_round_trip(self):
        sky_lm = np.zeros((128, 128))
        sky_lm[64, 64] = 1
        axes = (0, 1)
        aperture_uv = fft_lm_to_uv(sky_lm, axes)
        sky_lm_round_trip = ifft_uv_to_lm(aperture_uv, axes)
        self.assertTrue(
            np.max(np.abs(sky_lm - sky_lm_round_trip)) < 1e-10, "Round trip failed"
        )
        sky_lm[50, 40] = 1
        aperture_uv = fft_lm_to_uv(sky_lm, axes)
        sky_lm_round_trip = ifft_uv_to_lm(aperture_uv, axes)
        self.assertTrue(
            np.max(np.abs(sky_lm - sky_lm_round_trip)) < 1e-10, "Round trip failed"
        )


def test_forward_image_fft_does_not_open_a_matplotlib_window(monkeypatch):
    """The worker-side FFT path has no interactive plotting side effect."""

    def fail_show():
        raise AssertionError("fft_norm_img_xds called matplotlib.pyplot.show()")

    monkeypatch.setattr(plt, "show", fail_show)
    image = xr.Dataset(
        {
            "SKY_MODEL": (
                ("time", "frequency", "polarization", "l", "m"),
                np.ones((1, 1, 1, 4, 4)),
            )
        },
        coords={
            "time": [0],
            "frequency": [1.5e9],
            "polarization": ["I"],
            "l": np.arange(4),
            "m": np.arange(4),
        },
        attrs={
            "type": "image_dataset",
            "data_groups": {"model": {"sky": "SKY_MODEL"}},
        },
    )

    fft_norm_img_xds(
        image,
        {"image_size": [4, 4], "fft_padding": 1.0},
        fft_backend="scipy",
        gcf_xds=make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS),
    )

    assert image["VISIBILITY_MODEL"].shape == (1, 1, 1, 4, 4)


class FFTDtypeAndOverwriteTest(unittest.TestCase):
    """Guards for the 2026-08-16 multi-cycle OOM regression: the degrid path
    must stay in the image's complex precision (no float64-kernel promotion to
    complex128) and must be able to transform a plane in its own buffer."""

    def test_fft_preserves_single_precision(self):
        plane = np.zeros((64, 64), dtype=np.complex64)
        plane[32, 32] = 1
        uv = fft_lm_to_uv(plane, complex_dtype=np.complex64)
        self.assertEqual(uv.dtype, np.complex64)

    def test_inplace_kernel_division_does_not_promote(self):
        # The fft_norm_img_xds inner loop divides the complex64 plane by
        # float64 kernel arrays IN PLACE; the dtype must not change (the
        # out-of-place spelling promotes to complex128 and allocates two
        # full-grid temporaries).
        plane = np.ones((16, 16), dtype=np.complex64)
        kernel = np.linspace(1.0, 2.0, 16)  # float64, as produced by the GCF
        plane /= kernel[:, None]
        plane /= kernel[None, :]
        self.assertEqual(plane.dtype, np.complex64)

    def test_overwrite_input_matches_default(self):
        rng = np.random.default_rng(7)
        plane = (
            rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))
        ).astype(np.complex64)
        expected = fft_lm_to_uv(plane.copy(), complex_dtype=np.complex64)
        got = fft_lm_to_uv(plane, complex_dtype=np.complex64, overwrite_input=True)
        np.testing.assert_array_equal(got, expected)

    def test_default_preserves_input(self):
        plane = np.ones((32, 32), dtype=np.complex64)
        original = plane.copy()
        fft_lm_to_uv(plane, complex_dtype=np.complex64)
        np.testing.assert_array_equal(plane, original)


class FourCorrelationSkyTest(unittest.TestCase):
    """The sky of four correlations stays complex through the inverse FFT (a cross
    hand is not conjugate symmetric on its own); two hands and the PSF are real."""

    def _image(self, labels, seed=0):
        import xarray as xr

        n_uv, n_pol = 20, len(labels)
        rng = np.random.default_rng(seed)
        # four planes drawn once, so that the two-hand grids are the first two of them
        grid = rng.normal(size=(1, 1, 4, n_uv, n_uv)) + 1j * rng.normal(
            size=(1, 1, 4, n_uv, n_uv)
        )
        grid = np.ascontiguousarray(grid[:, :, :n_pol])
        img_xds = xr.Dataset(
            {
                "VISIBILITY": (("time", "frequency", "polarization", "u", "v"), grid),
                "VISIBILITY_NORMALIZATION": (
                    ("time", "frequency", "polarization"),
                    np.full((1, 1, n_pol), 2.0),
                ),
                "UV_SAMPLING": (
                    ("time", "frequency", "polarization", "u", "v"),
                    grid.copy(),
                ),
                "UV_SAMPLING_NORMALIZATION": (
                    ("time", "frequency", "polarization"),
                    np.full((1, 1, n_pol), 2.0),
                ),
            },
            coords={"polarization": labels},
        )
        img_xds.attrs["type"] = "image_dataset"  # required by the xradio accessor
        img_xds.attrs["data_groups"] = {
            "residual": {
                "visibility": "VISIBILITY",
                "visibility_normalization": "VISIBILITY_NORMALIZATION",
                "uv_sampling": "UV_SAMPLING",
                "uv_sampling_normalization": "UV_SAMPLING_NORMALIZATION",
            }
        }
        return img_xds

    def _transform(self, labels):
        from astroviper.processing_functions.imaging.normalization.normalize_image import (
            ifft_norm_img_xds,
        )

        image = self._image(labels)
        ifft_norm_img_xds(
            image,
            image_params={"image_size": [16, 16]},
            image_data_group_in_name="residual",
            image_data_group_out_name="residual",
            image_data_group_out_modified={
                "sky": "SKY_RESIDUAL",
                "point_spread_function": "POINT_SPREAD_FUNCTION",
            },
            fft_backend="scipy",
            gcf_xds=make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS),
        )
        return image

    def test_sky_is_complex_for_four_correlations_only(self):
        four = self._transform(["XX", "XY", "YX", "YY"])
        two = self._transform(["XX", "YY"])
        self.assertEqual(four["SKY_RESIDUAL"].dtype, np.complex128)
        self.assertEqual(four["POINT_SPREAD_FUNCTION"].dtype, np.float64)
        self.assertEqual(two["SKY_RESIDUAL"].dtype, np.float64)
        self.assertEqual(two["POINT_SPREAD_FUNCTION"].dtype, np.float64)
        self.assertEqual(four["SKY_RESIDUAL"].shape, (1, 1, 4, 16, 16))
        # the same grids: the two-hand image is the real part of the first planes
        np.testing.assert_array_equal(
            two["SKY_RESIDUAL"].values, four["SKY_RESIDUAL"].values[:, :, :2].real
        )
        self.assertGreater(np.abs(four["SKY_RESIDUAL"].values.imag).max(), 0.0)
        np.testing.assert_array_equal(
            two["POINT_SPREAD_FUNCTION"].values,
            four["POINT_SPREAD_FUNCTION"].values[:, :, :2],
        )


def _sky_from_uv_grid(correlations, grid, threads=1, **options):
    """The image dataset with the sky of a uv grid ``[4, n_u, n_v]``. It has a sky of the
    same precision before."""
    dims = ("time", "frequency", "polarization")
    shape = (1, 1, len(correlations))
    n = grid.shape[-1] - 4
    img_xds = xr.Dataset(
        {
            "GRID": ((*dims, "u", "v"), grid[None, None].copy()),
            "NORM": (dims, np.arange(4.0)[: shape[2]].reshape(shape)),
            "SKY": ((*dims, "l", "m"), np.ones((*shape, n, n), grid.real.dtype)),
        },
        coords={"polarization": correlations},
        attrs={
            "type": "image_dataset",
            "data_groups": {
                "residual": {"visibility": "GRID", "visibility_normalization": "NORM"}
            },
        },
    )
    ifft_norm_img_xds(
        img_xds,
        {"image_size": [n, n]},
        "residual",
        "residual",
        {"sky": "SKY"},
        processing_function_threads=threads,
        complex_dtype=grid.dtype,
        gcf_xds=make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS),
        **options,
    )
    return img_xds


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize(
    "correlations", [["RR", "RL", "LR", "LL"], ["YY", "XX", "YX", "XY"]]
)
def test_the_correlations_go_into_their_stokes_planes_one_by_one(
    correlations, dtype, threads, monkeypatch
):
    """The same bits as with the complex images of all correlations in memory. The first
    correlation has no weight."""
    monkeypatch.setattr(row_blocks, "_BLOCK_PIXELS", 3 * 16)
    rng = np.random.default_rng(3)
    grid = (rng.normal(size=(4, 20, 20)) + 1j * rng.normal(size=(4, 20, 20))).astype(
        dtype
    )
    together = _sky_from_uv_grid(correlations, grid, threads)
    assert together.SKY.dtype == dtype
    transform_polarization_basis(together, "stokes")
    one_by_one = _sky_from_uv_grid(correlations, grid, threads, to_stokes=True)
    assert one_by_one.SKY.dtype == grid.real.dtype
    np.testing.assert_array_equal(one_by_one.SKY, together.SKY)
    assert one_by_one.polarization.values.tolist() == correlations


def test_the_stokes_planes_are_all_that_is_added_to_the_uv_grid():
    """Four planes of 4 bytes, and rows of an image. The complex images take 32 bytes."""
    n = 1004
    grid = np.ones((4, n, n), np.complex64)
    correlations = ["XX", "XY", "YX", "YY"]
    _sky_from_uv_grid(correlations, grid[:, :20, :20], to_stokes=True)  # the imports
    tracemalloc.start()
    try:
        img_xds = _sky_from_uv_grid(correlations, grid, to_stokes=True)
        added = tracemalloc.get_traced_memory()[1] / n**2 - 32
    finally:
        tracemalloc.stop()
    assert img_xds.SKY.nbytes == 16 * 1000**2
    assert added < 16 + 4


def test_the_uv_planes_of_a_sky_model_are_made_in_their_own_memory():
    """To assign a result to the plane whose memory it has would take one more plane."""
    n = 1000
    dims = ("time", "frequency", "polarization", "l", "m")
    img_xds = xr.Dataset(
        {"SKY": (dims, np.ones((1, 1, 4, n, n), np.float32))},
        coords={"polarization": ["I", "Q", "U", "V"]},
        attrs={"type": "image_dataset", "data_groups": {"model": {"sky": "SKY"}}},
    )
    tracemalloc.start()
    try:
        fft_norm_img_xds(
            img_xds,
            {"image_size": [n, n], "fft_padding": 1.0},
            "model",
            "model",
            {"visibility": "GRID"},
            complex_dtype=np.complex64,
            gcf_xds=make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS),
            new_polarization_basis="linear",
        )
        added = tracemalloc.get_traced_memory()[1] / n**2
    finally:
        tracemalloc.stop()
    assert img_xds.GRID.nbytes == 4 * 8 * n**2
    assert added < 32 + 4


def test_two_correlations_are_not_made_stokes_planes_here():
    with pytest.raises(
        ValueError, match="four correlations; the image has .'XX', 'YY'"
    ):
        _sky_from_uv_grid(["XX", "YY"], np.ones((2, 20, 20), complex), to_stokes=True)


def _shift_transform(x, axes, inverse, complex_dtype):
    """The definition the transforms implement, without the checkerboard fold:
    ``fftshift(F(ifftshift(x)))``."""
    transform = scipy.fft.ifft2 if inverse else scipy.fft.fft2
    x = np.asarray(x, dtype=complex_dtype)
    return scipy.fft.fftshift(
        transform(scipy.fft.ifftshift(x, axes=axes), axes=axes), axes=axes
    )


# Every parity of n0/2 and n1/2 on two even axes (the checkerboard fold), square
# planes, and odd axes (the rolls).
PLANE_SHAPES = [
    (8, 12),  # n0/2 and n1/2 even
    (10, 12),  # n0/2 odd: n0/2 + n1/2 odd
    (12, 10),  # n1/2 odd: n0/2 + n1/2 odd
    (10, 14),  # both odd
    (90, 120),  # the padded grid of a 74 x 100 image at fft_padding 1.2 (45 + 60)
    (16, 16),
    (10, 10),
    (9, 12),
    (12, 9),
    (11, 13),
]


@pytest.mark.parametrize("backend", ["numpy", "scipy", "pyfftw"])
@pytest.mark.parametrize("complex_dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape", PLANE_SHAPES, ids=str)
def test_transforms_are_the_shifted_transforms(shape, complex_dtype, backend):
    """ifft_uv_to_lm and fft_lm_to_uv equal fftshift(F(ifftshift(x))) for every
    plane shape, on one plane and on a stack of planes, with and without
    overwrite_input: the checkerboard fold of two even axes carries no factor
    (-1)**(n0/2 + n1/2) (it negated planes where that sum is odd)."""
    rng = np.random.default_rng(sum(shape))
    tolerance = 1e-5 if complex_dtype == np.complex64 else 1e-12
    for stack, axes in (((), (0, 1)), ((3, 2), (-2, -1))):
        full_shape = stack + shape
        x = (
            rng.standard_normal(full_shape) + 1j * rng.standard_normal(full_shape)
        ).astype(complex_dtype)
        for inverse, transform, kwargs in (
            (True, ifft_uv_to_lm, {}),
            (False, fft_lm_to_uv, {"complex_dtype": complex_dtype}),
        ):
            expected = _shift_transform(x, axes, inverse, complex_dtype)
            for overwrite_input in (False, True):
                given = x.copy()
                got = transform(
                    given,
                    axes,
                    fft_backend=backend,
                    overwrite_input=overwrite_input,
                    **kwargs,
                )
                assert got.dtype == complex_dtype
                assert got.shape == full_shape
                np.testing.assert_allclose(
                    got, expected, rtol=0, atol=tolerance * np.abs(expected).max()
                )
                if not overwrite_input:
                    np.testing.assert_array_equal(given, x)


@pytest.mark.parametrize("backend", ["numpy", "scipy", "pyfftw"])
@pytest.mark.parametrize("shape", [(90, 120), (120, 90), (10, 14), (16, 16)], ids=str)
def test_centre_point_transforms_to_plus_one(shape, backend):
    """A unit point at the centre pixel (n0/2, n1/2), the phase centre of an
    image and the uv origin of a grid, transforms to +1 everywhere, and +1
    everywhere back to the point, in both directions (the fold gave -1 on a
    90 x 120 plane)."""
    point = np.zeros(shape, dtype=np.complex128)
    point[shape[0] // 2, shape[1] // 2] = 1.0
    ones = np.ones(shape, dtype=np.complex128)
    n = point.size
    for got, expected in (
        (fft_lm_to_uv(point, fft_backend=backend), ones),
        (ifft_uv_to_lm(point, fft_backend=backend) * n, ones),
        (ifft_uv_to_lm(ones, fft_backend=backend), point),
        (fft_lm_to_uv(ones, fft_backend=backend) / n, point),
    ):
        np.testing.assert_allclose(got, expected, atol=1e-12)


@pytest.mark.parametrize("shape", [(16, 16), (10, 10), (90, 90)], ids=str)
def test_square_planes_fold_as_before(shape):
    """On a square plane the two centring signs (-1)**(n/2) cancel: both
    transforms are, bit for bit, the uncentred cb * F(cb * x) the fold computed
    before its sign was corrected."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    cb = np.ones(shape[0])
    cb[1::2] = -1.0

    def uncentred(transform):
        work = x * cb[:, None]
        work *= cb[None, :]
        out = transform(work, axes=(-2, -1), workers=1, overwrite_x=True)
        out *= cb[:, None]
        out *= cb[None, :]
        return out

    np.testing.assert_array_equal(
        ifft_uv_to_lm(x, fft_backend="scipy"), uncentred(scipy.fft.ifft2)
    )
    np.testing.assert_array_equal(
        fft_lm_to_uv(x, fft_backend="scipy"), uncentred(scipy.fft.fft2)
    )


@pytest.mark.parametrize("backend", ["numpy", "scipy", "pyfftw"])
def test_rectangular_point_spread_function_and_dirty_image_are_positive(backend):
    """ifft_norm_img_xds on the 90 x 120 padded grid of a 74 x 100 image
    (fft_padding 1.2, n0/2 + n1/2 = 105 odd): positive uv weights give a point
    spread function, and the visibilities of a 1 Jy point source at the phase
    centre a dirty image, that peak at +1 at the centre pixel (both were
    negated)."""
    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )

    image_size = [74, 100]
    n_u, n_v = (int(n) for n in padded_grid_size(image_size, 1.2))
    assert (n_u, n_v) == (90, 120)
    u = np.arange(n_u)[:, None] - n_u // 2
    v = np.arange(n_v)[None, :] - n_v // 2
    weights = np.exp(-(u**2 + v**2) / 50.0)  # a smooth, positive sampling
    grid = np.broadcast_to(weights, (1, 1, 2, n_u, n_v)).astype(np.complex128)
    total = np.full((1, 1, 2), weights.sum())
    dims = ("time", "frequency", "polarization", "u", "v")
    img_xds = xr.Dataset(
        {
            "VISIBILITY": (dims, grid.copy()),
            "VISIBILITY_NORMALIZATION": (dims[:3], total),
            "UV_SAMPLING": (dims, grid.copy()),
            "UV_SAMPLING_NORMALIZATION": (dims[:3], total.copy()),
        },
        coords={"polarization": ["XX", "YY"]},
        attrs={
            "type": "image_dataset",
            "data_groups": {
                "residual": {
                    "visibility": "VISIBILITY",
                    "visibility_normalization": "VISIBILITY_NORMALIZATION",
                    "uv_sampling": "UV_SAMPLING",
                    "uv_sampling_normalization": "UV_SAMPLING_NORMALIZATION",
                }
            },
        },
    )
    kernel = make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS)
    ifft_norm_img_xds(
        img_xds,
        image_params={"image_size": image_size},
        image_data_group_in_name="residual",
        image_data_group_out_name="residual",
        fft_backend=backend,
        gcf_xds=kernel,
    )
    centre = correction_1D(kernel, n_u)[n_u // 2] * correction_1D(kernel, n_v)[n_v // 2]
    for name in ("POINT_SPREAD_FUNCTION", "SKY_RESIDUAL"):
        image = img_xds[name].values[0, 0]
        assert image.shape == (2, 74, 100)
        np.testing.assert_allclose(image[:, 37, 50], 1.0 / centre, rtol=1e-12)
        assert (image[:, 37, 50] == image.max(axis=(-2, -1))).all()


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("shape,axes", [((18, 24), (-2, -1)), ((6, 3, 10), (0, 2))])
def test_fftw_unaligned_transform_uses_line_scratch(
    dtype, inverse, shape, axes, monkeypatch
):
    import pyfftw

    original_allocator = pyfftw.empty_aligned
    allocations = []

    def allocate_line(size, **kwargs):
        allocations.append(size)
        assert isinstance(size, int) and size <= max(shape)
        return original_allocator(size, **kwargs)

    rng = np.random.default_rng(42)
    values = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    transform = ifft_uv_to_lm if inverse else fft_lm_to_uv
    kwargs = dict(fft_plane_dims=axes, fft_backend="pyfftw", overwrite_input=True)
    if not inverse:
        kwargs["complex_dtype"] = dtype
    reference = transform(values.copy(), **kwargs)
    monkeypatch.setattr(pyfftw, "empty_aligned", allocate_line)
    for offset in range(1, np.dtype(dtype).alignment):
        backing = bytearray([0xA5]) * (values.nbytes + offset + 1)
        unaligned = np.ndarray(shape, dtype=dtype, buffer=backing, offset=offset)
        unaligned[...] = values
        result = transform(unaligned, **kwargs)
        assert np.shares_memory(result, unaligned)
        np.testing.assert_allclose(result, reference, rtol=2e-5, atol=2e-5)
        assert backing[:offset] == bytes([0xA5]) * offset
        assert backing[-1] == 0xA5
    assert allocations


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("shape,axes", [((18, 24), (-2, -1)), ((6, 3, 10), (0, 2))])
def test_numpy_unaligned_transform_stays_in_place(dtype, inverse, shape, axes):
    """Under "numpy" an unaligned array is transformed in its own memory, within 8
    eps of the peak of the aligned array's transform: one aligned row at a time
    can round otherwise than 8 lines at a time, as on Linux aarch64."""
    rng = np.random.default_rng(42)
    values = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    transform = ifft_uv_to_lm if inverse else fft_lm_to_uv
    kwargs = dict(fft_plane_dims=axes, fft_backend="numpy", overwrite_input=True)
    if not inverse:
        kwargs["complex_dtype"] = dtype
    reference = transform(values.copy(), **kwargs)
    for offset in range(1, np.dtype(dtype).alignment):
        backing = bytearray([0xA5]) * (values.nbytes + offset + 1)
        unaligned = np.ndarray(shape, dtype=dtype, buffer=backing, offset=offset)
        unaligned[...] = values
        result = transform(unaligned, **kwargs)
        assert np.shares_memory(result, unaligned)
        bound = 8 * np.finfo(dtype).eps * np.abs(reference).max()
        assert np.abs(result - reference).max() <= bound
        assert backing[:offset] == bytes([0xA5]) * offset
        assert backing[-1] == 0xA5


def test_numpy_unaligned_plane_takes_one_row():
    """Under "numpy" an unaligned 64 x 8192 complex64 plane is transformed through
    one aligned row, without a plane-sized realignment copy: the peak stays within
    that row, NumPy's three 8192-element buffers of the checkerboard multiplies and
    4 KiB. A block of 8 of these rows (512 KiB) is about twice the bound, so blocks
    of 8 lines would exceed it."""
    import tracemalloc

    rng = np.random.default_rng(64)
    shape = (64, 8192)
    values = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    work = _spilled(values.astype(np.complex64))
    # Untraced: a process's first call of the FFT module imports config_check.
    ifft_uv_to_lm(work, fft_backend="numpy", overwrite_input=True)
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        ifft_uv_to_lm(work, fft_backend="numpy", overwrite_input=True)
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    row, buffers = 8192 * 8, 3 * 8192 * 8
    assert peak <= row + buffers + 4096


def _spilled(values):
    """``values`` copied into a view at byte offset 1, not aligned for its dtype."""
    backing = bytearray(values.nbytes + 2)
    view = np.ndarray(values.shape, dtype=values.dtype, buffer=backing, offset=1)
    view[...] = values
    return view


def _plane(n, dtype):
    rng = np.random.default_rng(n)
    return (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(
        dtype
    )


def _both_transforms(values, threads, layout, fft_backend):
    """ifft_uv_to_lm and fft_lm_to_uv of ``values``, each in place on a copy."""
    results = []
    for transform, extra in (
        (ifft_uv_to_lm, {}),
        (fft_lm_to_uv, {"complex_dtype": values.dtype}),
    ):
        work = values.copy() if layout == "aligned" else _spilled(values)
        result = transform(
            work,
            processing_function_threads=threads,
            fft_backend=fft_backend,
            overwrite_input=True,
            **extra,
        )
        results.append(result.copy())
    return results


@pytest.mark.parametrize("transform", [ifft_uv_to_lm, fft_lm_to_uv])
def test_fftw_unaligned_transform_passes_the_thread_count(transform, monkeypatch):
    """On an unaligned plane the line path makes one plan per axis, each given
    the count by keyword."""
    import pyfftw

    real = pyfftw.FFTW
    threads = []

    def plan(*args, **kwargs):
        threads.append(kwargs.get("threads", "not by keyword"))
        return real(*args, **kwargs)

    monkeypatch.setattr(pyfftw, "FFTW", plan)
    extra = {"complex_dtype": np.complex128} if transform is fft_lm_to_uv else {}
    transform(
        _spilled(_plane(160, np.complex128)),
        processing_function_threads=3,
        fft_backend="pyfftw",
        overwrite_input=True,
        **extra,
    )
    assert threads == [3, 3]


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize(
    "n, layout",
    [
        (n, layout)
        for n in (60, 80, 120, 160, 300, 600)
        for layout in ("aligned", "spilled")
    ]
    + [(63, "aligned"), (143, "aligned"), (192, "spilled")],
)
def test_pyfftw_with_three_threads_stays_within_rounding(n, layout, dtype):
    """pyFFTW with 3 threads stays within 8 eps of the peak of one thread: on the
    padded grids of the numerical harness, aligned and spilled (the line path), and
    on 143 aligned and 192 spilled. On arm64 with pyFFTW 0.15.1 it gives the bits of
    one thread, which change from 5 threads on at 143 and 192 (measured); on the
    Linux CI (x86_64) 3 threads change them at some of these sizes."""
    values = _plane(n, dtype)
    for one, three in zip(
        _both_transforms(values, 1, layout, "pyfftw"),
        _both_transforms(values, 3, layout, "pyfftw"),
        strict=True,
    ):
        bound = 8 * np.finfo(dtype).eps * np.abs(one).max()
        assert np.abs(three - one).max() <= bound


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("n", [60, 160, 182, 183, 256, 512])
def test_scipy_with_three_workers_stays_within_rounding(n, dtype):
    """scipy.fft with 3 workers stays within 8 eps of the peak of one worker;
    its bits may depend on the workers at some of these sizes."""
    values = _plane(n, dtype)
    for one, three in zip(
        _both_transforms(values, 1, "aligned", "scipy"),
        _both_transforms(values, 3, "aligned", "scipy"),
        strict=True,
    ):
        bound = 8 * np.finfo(dtype).eps * np.abs(one).max()
        assert np.abs(three - one).max() <= bound


def _in_order_of_the_fft(image):
    """The planes (last two axes) of an image as ``centred_image=False`` has them: the
    pixel x from the centre at the index x modulo the size, times (-1)**x."""
    for axis in (-2, -1):
        n = image.shape[axis]
        offset = np.arange(n)
        offset = np.where(offset < n // 2, offset, offset - n)
        sign = 1.0 - 2.0 * (offset % 2)
        image = np.take(image, offset + n // 2, axis=axis)
        image = image * (sign if axis == -1 else sign[:, None])
    return image


@pytest.mark.parametrize("overwrite_input", [False, True])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape", [(18, 24), (16, 16), (2, 30, 10)], ids=str)
@pytest.mark.parametrize("fft_backend", ["numpy", "scipy", "pyfftw"])
def test_an_image_that_is_not_centred(fft_backend, shape, dtype, overwrite_input):
    """Both transforms of an image in the order of the FFT, whole and with the rows and
    columns that count alone."""
    rng = np.random.default_rng(4)
    values = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    rows, columns = [slice(0, 4), slice(shape[-2] - 5, shape[-2])], slice(3, 9)
    in_columns, in_rows = np.zeros(shape[-1], bool), np.zeros((shape[-2], 1), bool)
    in_columns[columns] = True
    for part in rows:
        in_rows[part] = True
    everywhere = np.ones(shape, dtype=bool)
    in_double = {"fft_backend": fft_backend}
    options = {
        "fft_backend": fft_backend,
        "processing_function_threads": 2,
        "overwrite_input": overwrite_input,
        "centred_image": False,
    }
    bound = 8 * np.finfo(dtype).eps
    for counts, lines in (
        ((everywhere, everywhere), {}),
        ((in_columns, in_rows), {"image_rows": rows, "uv_columns": columns}),
    ):
        grid, needed = values * counts[0], np.broadcast_to(counts[1], shape)
        expected = _in_order_of_the_fft(ifft_uv_to_lm(grid, **in_double))
        image = ifft_uv_to_lm(grid.astype(dtype), **options, **lines)
        assert image.dtype == dtype
        error = np.abs(image - expected)[needed].max()
        assert error <= bound * np.abs(expected).max()

        image, needed = values * counts[1], np.broadcast_to(counts[0], shape)
        # The new order of the new order is the old one, but for this sign.
        sign = (-1.0) ** ((shape[-2] + shape[-1]) // 2)
        expected = fft_lm_to_uv(sign * _in_order_of_the_fft(image), **in_double)
        grid = fft_lm_to_uv(
            image.astype(dtype), complex_dtype=dtype, **options, **lines
        )
        assert grid.dtype == dtype
        error = np.abs(grid - expected)[needed].max()
        assert error <= bound * np.abs(expected).max()


@pytest.mark.parametrize("transform", [ifft_uv_to_lm, fft_lm_to_uv])
def test_an_image_that_is_not_centred_has_even_sizes(transform):
    with pytest.raises(ValueError, match=r"even sizes; received the shape \(8, 9\)"):
        transform(np.ones((8, 9), np.complex128), centred_image=False)


@pytest.mark.parametrize("shape", [(8, 12), (9, 12), (11, 13)], ids=str)
@pytest.mark.parametrize("fft_backend", ["numpy", "scipy", "pyfftw"])
def test_both_transforms_hand_on_their_fft_backend(fft_backend, shape, monkeypatch):
    """On even and odd planes ifft_uv_to_lm and fft_lm_to_uv call the FFT module's
    transform with their fft_backend."""
    from astroviper.processing_functions import fft

    seen = []
    for name in ("fft2", "ifft2"):
        real = getattr(fft, name)

        def spy(*args, _real=real, **kwargs):
            seen.append(kwargs["fft_backend"])
            return _real(*args, **kwargs)

        monkeypatch.setattr(fft, name, spy)
    x = np.ones(shape, dtype=np.complex128)
    ifft_uv_to_lm(x.copy(), fft_backend=fft_backend)
    fft_lm_to_uv(x.copy(), fft_backend=fft_backend)
    assert seen == [fft_backend, fft_backend]
