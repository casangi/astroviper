"""
Images and visibilities of the gridder ``w_projection`` on the GPU, selected by
``kernels="w_image=gpu"``.

``w_projection_image`` and ``w_projection_predict`` take the arguments of the reference
(``processing_functions/imaging/gridders/w_projection/gridder_w_projection.py``) and add the
same images and visibilities: all layers in w, with their FFTs and the factors of the pixels.
The module ``_layers`` says how, and ``cuda/layers.cu`` has the kernels.

Precision. All is in double precision, as in the reference. The images and visibilities agree
to 1e-9 of the largest one (measured: 2e-10), and for images in single precision to their
rounding. Two runs give the same bits, also with another ``gpu_memory_limit``, as long as the
GPU takes the call (the path ``"gpu"`` below).

Each call takes one path, reported to the kernel switch for its trace line:

``"gpu"``
    The GPU ran the call. Its trace line also has ``init_s``, the seconds that the call spent
    on the first use of CUDA and on the kernels, ``device_s``, the seconds from the first copy
    to the device to the end, and ``versions`` of the CUDA driver, runtime and NVRTC.
``"routed"``
    The reference ran it, with the ``grid`` and the ``fft`` that ``kernels`` selects, for the
    ``reason``: ``"empty"`` (no samples), ``"floor"`` (fewer cells than ``gpu_min_size``) or
    ``"does not fit"`` (into the device memory; logged once).
``"declined"``
    The reference ran it, because the images do not have one shape and one dtype, float32,
    float64, complex64 or complex128, or for a gridding kernel wider than 15 cells or a uv grid
    of more than 65536 x 65536 cells.

An error of the device is not repeated on the CPU: it raises ``RuntimeError``, with a note
whether part of the results are written.

Device memory. A call holds one padded plane in double precision and the work area of its FFT,
one image in double precision, the samples (their visibilities, weights and numbers), and up to
200 MB for a batch of samples.
"""

import functools

import numpy as np

from astroviper._kernels.gpu import _layers
from astroviper._kernels.gpu._layers import (
    DECLINED,
    GPU,
    ROUTED,
    Declined,
    Routed,
    cover,
    launch,
)

__all__ = [
    "DECLINED",
    "DEFAULT_MIN_SIZE",
    "GPU",
    "ROUTED",
    "bind",
    "check_environment",
    "w_projection_image",
    "w_projection_predict",
]

#: The default of ``gpu_min_size``: the cells of the uv grids of all images and layers, and those
#: of the samples.
DEFAULT_MIN_SIZE = 2**22

_KERNEL = "w_image"
_SPEED_OF_LIGHT = 299792458.0
# The widest gridding kernel and the size of struct Sample_w of cuda/layers.cu.
_SUPPORT, _SAMPLE_BYTES = 15, 288

# struct Inputs_w and struct Factor_w of cuda/layers.cu
_INPUTS = np.dtype(
    [(name, "u8") for name in ("uvw", "u_scale", "v_scale", "w_scale")]
    + [(name, "u8") for name in ("along_uv", "along_w")]
    + [(name, "i8") for name in ("n_frequency", "n_correlation", "n_u", "n_v")]
    + [(name, "i8") for name in ("support", "oversampling", "linear")]
    + [(name, "i8") for name in ("oversampling_w", "n_along_w")]
    + [("phase", "f8")]
)
_FACTOR = np.dtype(
    [(name, "u8") for name in ("correction_l", "correction_m", "spline")]
    + [("n_interval", "i8"), ("intervals_per_unit", "f8")]
    + [(name, "f8") for name in ("x_per_n", "x_at_one", "sign", "layer")]
)


def w_projection_image(*args, **kwargs):
    """``w_projection_image`` of the reference, with the same arguments: adds the images of the
    samples of some Measurement Sets."""
    _call("w_projection_image", None, None, args, kwargs)


def w_projection_predict(*args, **kwargs):
    """``w_projection_predict`` of the reference, with the same arguments: adds the
    visibilities of model images."""
    _call("w_projection_predict", None, None, args, kwargs)


_ENTRIES = {
    "w_projection_image": w_projection_image,
    "w_projection_predict": w_projection_predict,
}


def bind(entry, *, gpu_min_size=None, gpu_memory_limit=None):
    """Entry ``entry`` of this module with its options.

    Parameters
    ----------
    entry : str
        ``"w_projection_image"`` or ``"w_projection_predict"``.
    gpu_min_size : int or None
        The reference runs the calls with fewer cells (see ``DEFAULT_MIN_SIZE``, the value of
        None).
    gpu_memory_limit : int, str or None
        The most device memory that a call may use, as ``kernels["gpu_memory_limit"]``
        gives it: a number of bytes, or ``"<p>%"`` of the device's memory. None: no
        limit but that of CuPy.

    Returns
    -------
    callable
        The entry, with the reference's arguments.

    Raises
    ------
    TypeError, ValueError
        For another entry (``ValueError``) or an invalid option.
    """
    return _layers.bind(_KERNEL, entry, _ENTRIES, _call, gpu_min_size, gpu_memory_limit)


def check_environment():
    """The checks that touch no device: CuPy is installed and finds NVRTC, the CUDA headers
    and cuFFT (``RuntimeError``)."""
    _layers.check_environment()


def _call(entry, floor, limit, args, kwargs):
    """One call, with the options of :func:`bind`."""
    _layers.run(
        functools.partial(_KernelCall, entry == "w_projection_image"),
        _KERNEL,
        entry,
        DEFAULT_MIN_SIZE if floor is None else floor,
        limit,
        args,
        kwargs,
    )


class _KernelCall(_layers.LayeredCall):
    """A call, from the arguments of the reference by name."""

    suffix = "w"
    sample_bytes = _SAMPLE_BYTES
    receptor_bytes = 8  # what a sample adds to the normalization

    def __init__(
        self, is_image, images, correlation, sample_sets, img_xds, gcf_xds, fft_padding,
        processing_function_threads, normalization=None, **_,
    ):  # fmt: skip
        from astroviper.processing_functions.imaging.gridders.w_projection.gridder_w_projection import (
            kernel_arguments,
            layer_axes,
        )

        images = list(images)
        if not images or not sample_sets:
            raise Routed("empty")
        n_uv, (table, _, cell_lm), kernel = kernel_arguments(
            img_xds, gcf_xds, fft_padding, processing_function_threads
        )
        if kernel["support"] > _SUPPORT:
            raise Declined
        self.normalization = normalization
        self.correlation = [int(c) for c in correlation]
        self.axes_of_layers = axes = layer_axes(
            sample_sets, img_xds, gcf_xds, fft_padding, n_uv, -1 if is_image else 1
        )
        threads = processing_function_threads
        sets = [self._samples(is_image, samples, threads) for samples in sample_sets]
        nearest = {number for samples in sets for number in samples.numbers.tolist()}
        reach = range(-axes.half_support, axes.half_support + 1)
        # The layers of an image cancel in part: their sum is in double precision.
        image_dtype = images[0].dtype
        if is_image:
            image_dtype = np.result_type(image_dtype, float)
        super().__init__(
            is_image, images, img_xds, n_uv, np.complex128, image_dtype, sets,
            sorted({number + step for number in nearest for step in reach}), axes.half_support,
            [kernel["support"]] * 2, processing_function_threads,
        )  # fmt: skip
        along_w, oversampling_w, _ = axes.kernel
        self.arrays = {
            "along_uv": table,
            "along_w": along_w,
            "correction_l": _whole_axis(axes.correction_l, self.shape[0]),
            "correction_m": _whole_axis(axes.correction_m, self.shape[1]),
            "spline": np.zeros(0),
        }
        if axes.correction_w is not None:
            self.arrays["spline"] = axes.correction_w.c
        self.arrays = {
            k: np.ascontiguousarray(a, float) for k, a in self.arrays.items()
        }
        self.shared_bytes = [array.nbytes for array in self.arrays.values()]
        self.shared_bytes += [8 * self.n_batch, 8]
        self.of_kernel = {
            "n_u": self.n_uv[0],
            "n_v": self.n_uv[1],
            "support": kernel["support"],
            "oversampling": kernel["oversampling"],
            "linear": kernel["interpolation"],
            "oversampling_w": oversampling_w,
            "n_along_w": len(along_w),
            "phase": axes.phase / (2 * np.pi),
        }
        for samples in sets:
            for name, n, cell in zip(
                ("u_scale", "v_scale"), self.n_uv, cell_lm, strict=True
            ):
                samples.arrays[name] = -(samples.frequency * cell * n) / _SPEED_OF_LIGHT

    def _samples(self, is_image, samples, threads):
        """A set of the call, for the device."""
        uvw = np.ascontiguousarray(samples.uvw, float)
        w_scale = samples.frequency / (_SPEED_OF_LIGHT * self.axes_of_layers.distance)
        in_image = samples.channel_factor.any(axis=0)

        def layers_of(times):
            number = np.floor(uvw[times, :, 2:] * w_scale + 0.5)
            is_used = np.isfinite(uvw[times]).all(axis=-1)[..., None] & in_image
            if is_image:
                # Samples with the weight 0 or NaN have no layers.
                weight = samples.weight[times]
                is_used &= ((weight != 0) & ~np.isnan(weight)).any(axis=-1)
            return number, is_used

        shape = (*uvw.shape[:2], *samples.frequency.shape)
        data = samples.weight if is_image else samples.visibility
        prepared = _layers.Samples(
            shape, data.shape[-1], layers_of, samples.channel_factor, threads
        )
        prepared.visibility, prepared.frequency = samples.visibility, samples.frequency
        prepared.arrays |= {"uvw": uvw, "w_scale": np.ascontiguousarray(w_scale, float)}
        if is_image:
            prepared.arrays["weight"] = prepared.gather(samples.weight, float)
        if is_image and samples.visibility is not None:
            dtype = np.result_type(samples.visibility, np.complex64)
            prepared.arrays["visibility"] = prepared.gather(samples.visibility, dtype)
        return prepared

    # ------------------------------------------------------------------- on the device
    def names(self):
        place = {"place": "place_w<float2>", "place_double": "place_w<double2>"}
        if not self.is_image:
            return {"place": "place_w<double2>", "degrid": "degrid_w"}
        return place | {"list_tiles": "list_tiles<Sample_w>", "grid": "grid_w"}

    def upload(self, there):
        cp = there.cp
        for name, array in self.arrays.items():
            setattr(there, name, cp.asarray(array))
        there.normalization = cp.zeros(self.n_batch)
        there.of_image = cp.zeros(())

    def inputs(self, there, samples):
        inputs = np.zeros((), _INPUTS)
        for name in ("uvw", "u_scale", "v_scale", "w_scale"):
            inputs[name] = getattr(samples, name).data.ptr
        for name in ("along_uv", "along_w"):
            inputs[name] = getattr(there, name).data.ptr
        for name, value in self.of_kernel.items():
            inputs[name] = value
        inputs["n_frequency"] = samples.w_scale.size
        inputs["n_correlation"] = samples.of_host.n_correlation
        return inputs

    def place(self, there, samples, batch, plane, number):
        n = batch.stop - batch.start
        visibility = getattr(samples, "visibility", None)
        kernel = there.kernels.place
        if visibility is not None:
            if visibility.dtype == np.complex128:
                kernel = there.kernels.place_double
            visibility = visibility[batch]
        weight = samples.weight[batch] if self.is_image else None
        cover(
            kernel, n, samples.inputs, float(number), self.correlation[plane],
            samples.channel_factor[plane], samples.index[batch], visibility, weight, n,
            there.samples, there.count, there.normalization,
        )  # fmt: skip
        if self.is_image:
            there.of_image += there.normalization[:n].sum()

    def grid(self, there, samples, pairs, launches):
        for first_pair, n_tile in launches:
            launch(
                there.kernels.grid, (n_tile,), _layers.TILE**2,
                there.samples, pairs, first_pair, *self.n_uv, there.uv,
            )  # fmt: skip

    def finish_image(self, there, plane):
        self.normalization[plane] += float(there.of_image)
        there.of_image.fill(0)

    def degrid(self, there, samples, batch, plane):
        n = batch.stop - batch.start
        cover(
            there.kernels.degrid, n, samples.inputs, self.correlation[plane], there.samples, n,
            there.uv, samples.result[batch],
        )  # fmt: skip

    def factor(self, there, number):
        axes, spline = self.axes_of_layers, self.arrays["spline"]
        of_axes = (there.correction_l, there.correction_m, there.spline)
        n_interval = spline.shape[-1] if spline.size else 0
        intervals_per_unit = 0.0
        if n_interval:
            knots = axes.correction_w.x
            intervals_per_unit = 1.0 / (knots[1] - knots[0])
        return np.array(
            (
                *(array.data.ptr for array in of_axes), n_interval, intervals_per_unit,
                axes.x_per_n, axes.x_at_one, -1.0 if self.is_image else 1.0, number,
            ),
            _FACTOR,
        )  # fmt: skip


def _whole_axis(values, n_pixels):
    """The values at all pixels of an axis, from those at the distances from its centre."""
    return values[np.abs(np.arange(n_pixels) - n_pixels // 2)]


def _prewarm(limit=None):
    """Compiles the kernels and runs them on small calls, for images and models in single
    precision and for models in double precision; ``RuntimeError`` if the GPU does not run one
    of them."""
    import xarray as xr

    from astroviper.processing_functions.imaging.gridders.w_projection.gridder_w_projection import (
        GridderWProjection,
        WSamples,
    )

    axis = 1e-4 * np.arange(-32, 32)
    img_xds = xr.Dataset(
        coords={"l": -axis, "m": axis}, attrs={"type": "image_dataset"}
    )
    fft_padding = 1.2
    gcf_xds = GridderWProjection.make_gcf_xds(None, fft_padding)
    shape = (1, 1, 1, 1)
    samples = WSamples(
        visibility=np.zeros(shape, np.complex64),
        weight=np.ones(shape),
        uvw=np.zeros((1, 1, 3)),
        frequency=np.array([1e9]),
        channel_factor=np.ones((1, 1)),
    )
    calls = [
        _KernelCall(
            is_image, [np.ones((64, 64), dtype)], [0], [samples], img_xds, gcf_xds,
            fft_padding, 1, np.zeros(1),
        )
        for is_image, dtype in ((True, "c8"), (False, "f4"), (False, "f8"))
    ]  # fmt: skip
    _layers.prewarm(calls, _KERNEL, limit)
