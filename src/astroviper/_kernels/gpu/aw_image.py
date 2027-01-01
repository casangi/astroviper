"""
Images and visibilities with the beams of the antennas on the GPU, selected by
``kernels="aw_image=gpu"``.

``aw_projection_image`` and ``aw_projection_predict`` take the arguments of the reference
(``processing_functions/imaging/gridders/aw_projection/aw_projection_image.py``) and add the
same images and visibilities: all layers in w, with their FFTs and the factors of the pixels.
The module ``_layers`` says how, and ``cuda/layers.cu`` has the kernels.

Precision. Images in single precision are calculated in single precision, with the sums, the
places of the samples and their phases in double precision. The difference from the reference
is at most 5e-6 of the largest pixel, and its rms 1e-6 (measured: 5e-7 and 4e-8). For
visibilities these are parts of the largest visibility. This holds for tables that change
little between two nodes and are small at the limit of their support, as those of
``make_aw_term``, and as long as the rounding of the sums of the reference is smaller (see
``aw_projection_grid``). Images in double precision are calculated in double precision, and
agree to 1e-12, or to 1e-15 times the largest phase in turns if that is more. Two runs give
the same bits, also with another ``gpu_memory_limit``, as long as the GPU takes the call (the
path ``"gpu"`` below).

Each call takes one path, reported to the kernel switch for its trace line:

``"gpu"``
    The GPU ran the call. Its trace line also has ``init_s``, the seconds that the call spent
    on the first use of CUDA and on the kernels, ``device_s``, the seconds from the first copy
    to the device to the end, and ``versions`` of the CUDA driver, runtime and NVRTC.
``"routed"``
    The reference ran it, with the ``aw`` and the ``fft`` that ``kernels`` selects, for the
    ``reason``: ``"empty"`` (no samples), ``"floor"`` (fewer cells than ``gpu_min_size``) or
    ``"does not fit"`` (into the device memory; logged once).
``"declined"``
    The reference ran it, because the images do not have one shape and one dtype, float32,
    float64, complex64 or complex128, or for a uv grid of more than 65536 x 65536 cells or
    more than 2**18 nodes of w in its tables.

Arguments that the C++ kernels of the reference refuse raise their errors, before anything is
written. An error of the device is not repeated on the CPU: it raises ``RuntimeError``, with
a note whether part of the results are written.

Device memory. A call holds one plane of the size of the uv grid and the work area of its FFT,
one image, the tables and the samples (32 bytes in single precision for four correlations, and
8 for its number and 8 for its weight; for a prediction 64 and 8), and up to 300 MB for a batch
of samples.
"""

import functools
import itertools

import numpy as np

from astroviper._kernels.gpu import _layers
from astroviper._kernels.gpu._layers import (
    DECLINED,
    GPU,
    ROUTED,
    Routed,
    cover,
    launch,
    upload,
)

__all__ = [
    "DECLINED",
    "DEFAULT_MIN_SIZE",
    "GPU",
    "ROUTED",
    "aw_projection_image",
    "aw_projection_predict",
    "bind",
    "check_environment",
]

#: The default of ``gpu_min_size``: the cells of the uv grids of all images and layers, and those
#: of the samples.
DEFAULT_MIN_SIZE = 2**22

_KERNEL = "aw_image"
_SPEED_OF_LIGHT = 299792458.0
# The threads of a block of degrid_aw(), and the sizes of struct Sample_aw and struct Receptors of
# cuda/layers.cu.
_DEGRID_THREADS = 128
_PLANES = 8  # kPlanes of cuda/layers.cu
_SAMPLE_BYTES, _RECEPTOR_BYTES = {"float": 288, "double": 496}, 144

# struct Inputs_aw and struct Factor_aw of cuda/layers.cu
_ARRAYS = ("uvw", "frequency", "antenna1", "antenna2", "phase_center_lm", "pointing_lm")
_ARRAYS += ("antenna_axes", "receptor_angle", "corrected_angle", "beam_model_map")
_ARRAYS += ("table_index", "table_frequency", "table_support", "table_step")
_INTEGERS = ("antenna1", "antenna2", "beam_model_map", "table_index")
_INPUTS = np.dtype(
    [(name, "u8") for name in (*_ARRAYS, "table")]
    + [(name, "i8") for name in ("n_baseline", "n_frequency", "n_correlation")]
    + [(name, "i8") for name in ("n_antenna", "n_table_time", "n_model")]
    + [(name, "i8") for name in ("n_w", "n_x", "n_y", "n_element", "n_u", "n_v")]
    + [(name, "i8") for name in ("w_term", "circular_receptors")]
    + [(name, "i8") for name in ("turns_receptors", "round_beam")]
    + [("image_center_lm", "f8", 2), ("cell_uv", "f8", 2)]
    + [("correlation_index", "i8", 4), ("mueller_element", "i8", 16)]
    + [("first_element", "i8", 5)]
)
_FACTOR = np.dtype([("w", "f8")])


def aw_projection_image(*args, **kwargs):
    """``aw_projection_image`` of the reference, with the same arguments: adds the images of
    the samples of some Measurement Sets."""
    _call("aw_projection_image", None, None, args, kwargs)


def aw_projection_predict(*args, **kwargs):
    """``aw_projection_predict`` of the reference, with the same arguments: adds the
    visibilities of model images."""
    _call("aw_projection_predict", None, None, args, kwargs)


_ENTRIES = {
    "aw_projection_image": aw_projection_image,
    "aw_projection_predict": aw_projection_predict,
}


def bind(entry, *, gpu_min_size=None, gpu_memory_limit=None):
    """Entry ``entry`` of this module with its options.

    Parameters
    ----------
    entry : str
        ``"aw_projection_image"`` or ``"aw_projection_predict"``.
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
        functools.partial(_BeamCall, entry == "aw_projection_image"),
        _KERNEL,
        entry,
        DEFAULT_MIN_SIZE if floor is None else floor,
        limit,
        args,
        kwargs,
    )


class _BeamCall(_layers.LayeredCall):
    """A call, from the arguments of the reference by name."""

    suffix = "aw"

    def __init__(
        self, is_image, images, plane_correlation_index, sample_sets, img_xds, gcf_xds, n_uv,
        processing_function_threads, **_,
    ):  # fmt: skip
        from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_image import (
            kernel_arguments,
            not_empty,
        )
        from astroviper.processing_functions.imaging.gridders.aw_projection.pixel_images import (
            PixelImage,
        )

        images, sample_sets = list(images), not_empty(sample_sets)
        if not images or not sample_sets:
            raise Routed("empty")
        self.arguments = kernel_arguments(sample_sets, img_xds, gcf_xds, n_uv)
        for samples, arguments in zip(sample_sets, self.arguments, strict=True):
            _check(is_image, samples, arguments, n_uv)
        self.n_uv, self.dtype = (
            tuple(n_uv),
            np.result_type(images[0].dtype, np.complex64),
        )
        self.correlation = [int(c) for c in plane_correlation_index]
        if not is_image and all(isinstance(i, PixelImage) for i in images):
            # The Taylor terms of a correlation share the kernels of the samples.
            self.most_together = min(
                _PLANES,
                max(self.correlation.count(c) for c in set(self.correlation)),
            )
        shared = self.arguments[0]
        # The tables that the samples use, and the order of their elements on the device: those
        # of one correlation of the sky are together.
        used = [arguments["table_index"].ravel() for arguments in self.arguments]
        used = np.unique(np.concatenate(used))
        self.used = used[used >= 0]
        self.table, element = shared["table"], shared["mueller_element"]
        self.is_round = element.size == 0
        self.n_node = 1 if self.is_round else self.used.size * self.table.shape[1]
        self.order = np.lexsort((element // 4, element % 4))
        self.element = element[self.order]
        self.first_element = np.searchsorted(self.element % 4, np.arange(5))
        width = shared["w_layer_width"]
        self.w_layers = {
            int(np.floor(w_layer / width)): float(w_layer)
            for samples in sample_sets
            for w_layer in samples.w_layers
        }
        sets = [
            self._samples(is_image, samples, arguments, processing_function_threads)
            for samples, arguments in zip(sample_sets, self.arguments, strict=True)
        ]
        super().__init__(
            is_image, images, img_xds, n_uv, self.dtype, images[0].dtype, sets,
            sorted(self.w_layers), 0, self._n_cell(), processing_function_threads,
        )  # fmt: skip
        self.sample_bytes = _SAMPLE_BYTES[self.real]
        self.receptor_bytes = 0 if is_image else _RECEPTOR_BYTES
        self.start_bytes = 2 * self.dtype.itemsize
        # The tables, and two times the values at a node of w' for the copy.
        self.shared_bytes = [self.table[0].nbytes * self.used.size]
        self.shared_bytes += [self.table[0, 0].nbytes] * 2

    def _n_cell(self):
        """The most cells of a sample along u and v: the reference refuses a uv grid that has
        fewer."""
        shared, support, n_pointing = self.arguments[0], 0.0, 1.0
        of_table = shared["table_support"].max(axis=1) / shared["table_frequency"]
        for arguments in self.arguments:
            largest = np.max(of_table[self.used], initial=0.0)
            support = max(support, largest * arguments["frequency"].max())
            n = np.sqrt(1.0 - np.sum(arguments["pointing_lm"] ** 2, axis=-1))
            n_pointing = np.min(n, initial=n_pointing, where=np.isfinite(n))
        # An ellipse of the grid is longer than the circle in the table by 1 / n.
        return np.floor(2.0 * support / n_pointing / np.abs(shared["cell_uv"])) + 1.0

    def _samples(self, is_image, samples, arguments, threads):
        """A set of the call, for the device."""
        width, uvw = arguments["w_layer_width"], samples.uvw
        n_center = np.sqrt(1.0 - np.sum(samples.phase_center_lm**2, axis=-1))
        of_set = np.floor(samples.w_layers / width)

        def layers_of(times):
            # In the order of the reference, which decides in this way on the layer of a sample.
            w = np.abs(uvw[times, :, 2:] * samples.frequency / _SPEED_OF_LIGHT)
            w *= n_center[times, None, None]
            with np.errstate(invalid="ignore"):
                number = np.floor(w / width)
            is_known = np.isfinite(uvw[times]).all(axis=-1)
            return number, np.isin(number, of_set) & is_known[..., None]

        def weight(piece):
            # The correlations of a sample have the same weight. A sample is left out if one of
            # them is 0 or not finite.
            is_used = (np.isfinite(piece) & (piece != 0)).all(axis=-1)
            return np.where(is_used, piece[:, 0], 0.0)

        *shape, n_correlation = samples.visibility.shape
        prepared = _layers.Samples(
            shape, n_correlation, layers_of, samples.channel_factor, threads
        )
        prepared.visibility = samples.visibility
        if is_image:
            prepared.arrays |= {
                "visibility": prepared.gather(samples.visibility, self.dtype),
                "weight": prepared.gather(samples.weight, float, weight),
            }
        prepared.arrays |= {
            name: np.ascontiguousarray(
                arguments[name], np.int64 if name in _INTEGERS else float
            )
            for name in _ARRAYS
        }
        # Only the used tables are on the device.
        for name in ("table_frequency", "table_support", "table_step"):
            prepared.arrays[name] = prepared.arrays[name][self.used]
        index = prepared.arrays["table_index"]
        prepared.arrays["table_index"] = np.where(
            index < 0, -1, np.searchsorted(self.used, index)
        )
        prepared.inputs = self._inputs(arguments, n_correlation)
        return prepared

    def _inputs(self, arguments, n_correlation):
        """``struct Inputs_aw`` of a set, without the addresses."""
        inputs = np.zeros((), _INPUTS)
        inputs["n_baseline"] = arguments["antenna1"].size
        inputs["n_frequency"] = arguments["frequency"].size
        inputs["n_correlation"] = n_correlation
        inputs["n_antenna"] = arguments["beam_model_map"].size
        inputs["n_table_time"], _, inputs["n_model"], _ = arguments["table_index"].shape
        for name, size in zip(
            ("n_w", "n_x", "n_y", "n_element", "n_u", "n_v"),
            (*self.table.shape[1:], *self.n_uv),
            strict=True,
        ):
            inputs[name] = size
        for name in ("w_term", "circular_receptors", "image_center_lm", "cell_uv"):
            inputs[name] = arguments[name]
        # XX and YY alone cannot be turned from one pair of axes to another.
        inputs["turns_receptors"] = (
            arguments["circular_receptors"] or n_correlation == 4 or not self.is_round
        )
        inputs["round_beam"] = self.is_round
        inputs["correlation_index"][:n_correlation] = arguments["correlation_index"]
        inputs["mueller_element"][: self.element.size] = self.element
        inputs["first_element"] = (
            [0, 1, 1, 1, 1] if self.is_round else self.first_element
        )
        return inputs

    # ------------------------------------------------------------------- on the device
    def names(self):
        real, is_round = self.real, "true" if self.is_round else "false"
        are_together = "true" if self.most_together > 1 else "false"
        if not self.is_image:
            return {
                "place": f"place_aw<{real}>",
                "degrid": f"degrid_aw<{real}, {is_round}, {are_together}>",
            }
        return {
            "place": f"place_aw<{real}>",
            "list_tiles": f"list_tiles<Sample_aw<{real}>>",
            "start": f"start_aw<{real}>",
            "grid": f"grid_aw<{real}, {is_round}>",
        }

    def upload(self, there):
        cp = there.cp
        n_w, n_x, n_y, n_element = self.table.shape[1:]
        there.table = cp.empty(self.table[0].size * self.used.size, np.complex64)
        groups = [
            slice(a, b) for a, b in itertools.pairwise(self.first_element) if a < b
        ]
        for place, number in enumerate(self.used):
            table = there.table[place * self.table[0].size :]
            for node in range(n_w):
                values = upload(cp, self.table[number, node])
                for group in groups or [slice(0, 1)]:
                    n = group.stop - group.start
                    first = (group.start * n_w + node * n) * n_x * n_y
                    elements = cp.asarray(self.order[group]) if groups else group
                    of_group = values[..., elements]
                    table[first : first + of_group.size] = of_group.ravel()
                    del of_group
                del values

    def inputs(self, there, samples):
        inputs = samples.of_host.inputs.copy()
        for name in _ARRAYS:
            inputs[name] = getattr(samples, name).data.ptr
        inputs["table"] = there.table.data.ptr
        return inputs

    def place(self, there, samples, batch, plane, number):
        data = (None, None, there.receptors)
        if self.is_image:
            data = (samples.visibility[batch], samples.weight[batch], None)
        *visibility_and_weight, receptors = data
        n = batch.stop - batch.start
        factor = samples.channel_factor[plane]
        if self.most_together > 1:
            factor = samples.is_used
        cover(
            there.kernels.place, n, samples.inputs, self.w_layers[number],
            self.correlation[plane], factor, samples.index[batch],
            *visibility_and_weight, n, there.samples, there.count, receptors,
        )  # fmt: skip

    def grid(self, there, samples, pairs, launches):
        starts = there.cp.empty((pairs.size, self.start_bytes), np.uint8)
        cover(
            there.kernels.start,
            pairs.size,
            there.samples,
            pairs,
            pairs.size,
            *self.n_uv,
            starts,
        )
        for first_pair, n_tile in launches:
            launch(
                there.kernels.grid, (n_tile,), _layers.TILE**2,
                samples.inputs, there.samples, pairs, starts, first_pair, there.uv,
            )  # fmt: skip

    def degrid(self, there, samples, batch, plane):
        n = batch.stop - batch.start
        order = there.cp.argsort(there.count[:n], kind="stable")
        together = self.most_together > 1
        launch(
            there.kernels.degrid, (n,), _DEGRID_THREADS,
            samples.inputs, self.correlation[plane], there.samples, there.receptors, order,
            there.uv, samples.result[batch],
            len(samples.plane_factor) if together else 1,
            samples.plane_factor if together else None, samples.index[batch],
        )  # fmt: skip

    def group_planes(self, planes, size):
        """The planes of a correlation, ``size`` of them at most."""
        for correlation in dict.fromkeys(self.correlation[plane] for plane in planes):
            same = [p for p in planes if self.correlation[p] == correlation]
            yield from itertools.batched(same, size)

    def factor(self, there, number):
        w_layer = self.w_layers[number]
        return np.array((w_layer if self.is_image else -w_layer,), _FACTOR)


def _check(is_image, samples, arguments, n_uv):
    """Raises the errors of the reference for the arguments of a set: its C++ kernel checks
    them all, for each layer. With baselines that are not finite it has nothing to calculate."""
    from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_grid import (
        aw_projection_degrid,
        aw_projection_grid,
    )

    arguments = arguments | {"uvw": np.full(np.shape(samples.uvw), np.nan)}
    no_planes = np.empty((1, 1, 0, *n_uv), np.complex64)
    for w_layer in samples.w_layers:
        options = {"plane_correlation_index": np.empty(0, int), "w_layer": w_layer}
        if is_image:
            outputs = (
                no_planes,
                np.empty((1, 1, 0)),
                samples.visibility,
                samples.weight,
            )
            aw_projection_grid(*outputs, **options, **arguments)
        else:
            aw_projection_degrid(samples.visibility, no_planes, **options, **arguments)


def _prewarm(limit=None):
    """Compiles the kernels and runs them on small calls, for images and models in single
    precision and for models in double precision, with a round beam and with Jones matrices;
    ``RuntimeError`` if the GPU does not run one of them."""
    import xarray as xr

    from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_image import (
        AWSamples,
    )
    from astroviper.processing_functions.imaging.gridders.aw_projection.pixel_images import (
        PixelImages,
    )

    axis = 1e-4 * np.arange(-16, 16)
    img_xds = xr.Dataset(coords={"l": -axis, "m": axis})
    data = np.zeros((1, 1, 1, 4), np.complex64)
    samples = AWSamples(
        visibility=data,
        weight=np.ones(data.shape),
        uvw=np.zeros((1, 1, 3)),
        frequency=np.array([1e9]),
        correlation_index=np.arange(4),
        antenna1=np.array([0]),
        antenna2=np.array([1]),
        phase_center_lm=np.zeros((1, 2)),
        pointing_lm=np.zeros((1, 2, 2)),
        antenna_axes=np.broadcast_to(np.eye(2), (1, 2, 2, 2)),
        receptor_angle=np.zeros((1, 2)),
        corrected_angle=np.zeros((1, 2)),
        circular_receptors=True,
        beam_model_map=np.zeros(2, int),
        table_index=np.zeros((1, 1, 1, 1), int),
        w_layers=np.zeros(1),
        channel_factor=np.ones((1, 1)),
    )
    calls = []
    for element, n_y in ((np.arange(0), 1), (np.arange(16), 9)):
        table = np.ones((1, 2, 9, n_y, max(1, element.size)), np.complex64)
        gcf_xds = xr.Dataset(
            {
                "A_TERM": (("table", "w", "x", "y", "element"), table),
                "TABLE_FREQUENCY": ("table", np.array([1e9])),
                "SUPPORT": (("table", "w"), np.full((1, 2), 600.0)),
                "TABLE_STEP": (("table", "axis"), np.array([[200.0, 200.0, 1.0]])),
                "MUELLER_ELEMENT": ("mueller_element", element),
            },
            attrs={"w_layer_width": np.inf},
        )
        for is_image, dtype in ((True, "c8"), (False, "f4"), (False, "f8")):
            images = [np.ones((32, 32), dtype)]
            calls.append(
                _BeamCall(
                    is_image, images, [0], [samples], img_xds, gcf_xds, (40, 40), 1
                )
            )
        # Two Taylor terms with some pixels share the kernels of the samples.
        terms = PixelImages(
            np.ones((2, 1, 1), np.complex64), np.array([16]), np.array([16]), (32, 32)
        )
        calls.append(
            _BeamCall(
                False,
                [terms[0, 0, 0], terms[0, 1, 0]],
                [0, 0],
                [samples._replace(channel_factor=np.ones((2, 1)))],
                img_xds,
                gcf_xds,
                (40, 40),
                1,
            )
        )
    _layers.prewarm(calls, _KERNEL, limit)
