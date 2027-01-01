"""
What ``aw_image=gpu`` and ``w_image=gpu`` have in common: images and visibilities
through uv grids with layers in w, calculated by ``cuda/layers.cu``. ``fft=gpu`` runs its
``subtract_convolution`` with the functions for the start of a call, the device memory and the
copies (:func:`run`, :func:`check_fit`, :func:`upload` and :class:`Adder`).

How a call with layers works:

* One image, and one plane with the uv grid of one of its layers, are on the device at
  a time, with the work area of the FFT. An image gets all its layers there. Then it is
  added to that of the call, in blocks of rows.
* The samples of all Measurement Sets are on the device for the whole call, sorted by
  their layers. A layer takes them in batches, whose size does not depend on the device
  memory.
* For an image the samples of a batch are sorted into tiles of the uv grid. A thread
  calculates one cell and adds the samples of its tile in the order of the data. So
  there are no atomic additions, and two runs give the same bits.
* The factors of the pixels of a layer are calculated on the device from the
  coordinates of the image.
* A prediction adds to the visibilities of the call after its last layer. Some images of it can
  have their planes on the device at a time, if they have only some pixels with flux: then
  they share the kernels of the samples. They are fewer if the device memory is too small, which
  changes the rounding.

:func:`run` hands a call to the reference before anything is written if it is too small,
or if it does not fit into the device memory that it may use
(:meth:`LayeredCall.device_bytes`). A call takes all its device memory before it begins, so
that it cannot run out of it after the first image is written.

An image goes to main memory by way of two page-locked buffers of up to 32 MiB. CuPy keeps
them for the next call, because it takes longer to allocate them than to copy an image. They
are freed when the kernels need device memory (``Device.reclaim``).
"""

import functools
import inspect
import itertools
import logging
import math
import time
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from astroviper._kernels._switch import impl, report_path
from astroviper._kernels.gpu import _runtime

GPU, ROUTED, DECLINED = "gpu", "routed", "declined"

_logger = logging.getLogger("astroviper.kernels")
# The cells of a tile along u and v, and the lowest bit of the node in a pair: kTile and
# kNodeShift of cuda/layers.cu.
TILE, _NODE_SHIFT = 16, 46
_THREADS = 256  # of a block of the short kernels
_MAX_GRID = 65535  # blocks along the second axis of a launch
# The most samples, and pairs of a sample and a tile, of a batch. Twice as many are no faster.
_BATCH, _PAIRS = 2**17, 2**21
# The most tiles of a uv grid, and nodes of the tables, for which struct Pair of cuda/layers.cu
# has room.
_MAX_TILES, _MAX_NODES = 2**24, 2**18
# Of the buffers in main memory between the images and the device, of which there are two, and
# of the pieces of the other large arrays.
_PIECE_BYTES = 2**25
# Samples whose layers a thread finds at a time.
_BLOCK = 2**18
# struct Pixels of cuda/layers.cu
_PIXELS = np.dtype(
    [(name, "i8") for name in ("n_l", "n_m", "n_u", "n_v")]
    + [(name, "u8") for name in ("square_l", "square_m")]
)
C_NAMES = {"f4": "float", "f8": "double", "c8": "float2", "c16": "double2"}
_warned = set()  # the kernels for which a call that does not fit was logged


class Routed(Exception):
    """The reference shall run the call, for the reason in the text. Nothing is written."""


class Declined(Exception):
    """The device does not take these arguments. The reference shall run the call."""


class Pieces(NamedTuple):
    """An array for the device that is not as a whole in main memory."""

    shape: tuple
    dtype: np.dtype
    #: Gives the part of the array for a slice of its first axis.
    read: callable

    @property
    def nbytes(self):
        return math.prod(self.shape) * np.dtype(self.dtype).itemsize


def slices(n, size):
    return [slice(begin, min(begin + size, n)) for begin in range(0, n, size)]


# ------------------------------------------------------------------------------ the entries
def bind(kernel, entry, entries, call, gpu_min_size, gpu_memory_limit):
    """``bind`` of a GPU module: ``entries[entry]`` with the options.

    ``call(entry, floor, limit, args, kwargs)`` runs a call of the module."""
    if entry not in entries:
        names = ", ".join(sorted(entries))
        raise ValueError(f"{entry!r} is not an entry of {kernel}=gpu: {names}")
    floor, limit = _runtime.bind_options(gpu_min_size, gpu_memory_limit)
    if floor is None and limit is None:
        return entries[entry]

    @functools.wraps(entries[entry])
    def bound(*args, **kwargs):
        call(entry, floor, limit, args, kwargs)

    return bound


def check_environment():
    """The checks that touch no device: CuPy is installed and finds NVRTC, the CUDA headers
    and cuFFT (``RuntimeError``)."""
    _runtime.check_environment()
    _runtime.check_cufft()


def run(prepare, kernel, entry, floor, limit, args, kwargs):
    """Runs a call of an entry on the device, or by the reference.

    ``prepare`` makes a :class:`LayeredCall` from the arguments of the reference by name. For
    arguments that the reference refuses it raises the error of the reference."""
    reference = impl(kernel, entry, "ref")
    bound = inspect.signature(reference).bind(*args, **kwargs)
    bound.apply_defaults()
    try:
        _run_on_device(prepare(**bound.arguments), kernel, floor, limit)
        return
    except Declined:
        report_path(kernel, DECLINED)
    except Routed as reason:
        report_path(kernel, ROUTED, reason=str(reason))
    reference(*args, **kwargs)


def _run_on_device(call, kernel, floor, limit):
    if call.size == 0:
        raise Routed("empty")
    if call.size < floor:
        raise Routed("floor")
    start = time.perf_counter()
    device = _runtime.require_device()
    stats = {"init_s": time.perf_counter() - start, "versions": device.versions}
    out_of_memory = device.cp.cuda.memory.OutOfMemoryError
    with device.lock, device.cp.cuda.Device(device.id), device.stream:
        try:
            call.run(device, limit, stats)
        except BaseException as error:
            _runtime.clear_frames(error)  # a kept exception must not keep the buffers
            if isinstance(error, Routed):
                raise
            if device.is_out_of_memory(error) and not call.writes:
                why = f"too little device memory is left ({error})"
                raise _does_not_fit(kernel, why) from None
            failed = error
            if isinstance(error, (out_of_memory, *device.errors, *device.fft_errors)):
                failed = RuntimeError(f"{kernel}=gpu: CUDA error: {error}")
            written = "part of the results may be" if call.writes else "nothing is"
            failed.add_note(f"{kernel}=gpu: {written} written")
            if failed is error:
                raise
            raise failed from error
        finally:
            device.pool.free_all_blocks()
            report_path(kernel, GPU, **stats)


def prewarm(calls, kernel, limit):
    """Runs some :class:`LayeredCall`, to compile their kernels; ``RuntimeError`` if the GPU does
    not run one of them."""
    for call in calls:
        try:
            _run_on_device(call, kernel, 0, limit)
        except Routed as reason:
            message = f"{kernel}=gpu: the GPU did not run the prewarm's call ({reason})"
            raise RuntimeError(message) from None


def check_fit(kernel, device, limit, needed):
    """:class:`Routed` unless ``needed`` bytes of device memory are available for a call, if
    necessary without what the kernels keep there between their calls."""
    while True:
        free, cap = device.available(limit)
        if needed <= free:
            return
        if not device.reclaim():
            raise _does_not_fit(
                kernel,
                f"a call needs {needed} bytes of device memory, {free} are available "
                f"({_runtime.limit_text(cap)})",
            )


def _does_not_fit(kernel, why):
    """The :class:`Routed` of a call for which the device memory does not suffice."""
    if kernel not in _warned:
        _warned.add(kernel)
        _logger.warning(
            "%s=gpu: %s; the CPU runs such calls (logged once)", kernel, why
        )
    return Routed("does not fit")


# --------------------------------------------------------------------------------- a call
class Samples:
    """The samples of a Measurement Set for the device: sorted by their layers, and within a
    layer in the order of the data.

    Parameters
    ----------
    shape : tuple of int
        ``(n_time, n_baseline, n_frequency)``.
    n_correlation : int
    layers_of : callable
        Gives the number of the layer of each sample and whether it is used, two arrays
        ``[n, n_baseline, n_frequency]``, for a slice of the times.
    channel_factor : numpy.ndarray, [n_plane, n_frequency]
    processing_function_threads : int, optional
        The result does not depend on them.
    """

    #: ``[*shape, n_correlation]``, the array to which a prediction adds.
    visibility = None

    def __init__(
        self,
        shape,
        n_correlation,
        layers_of,
        channel_factor,
        processing_function_threads=1,
    ):
        from astroviper.processing_functions.imaging.utils.row_blocks import (
            for_row_blocks,
        )

        self.shape, self.n_correlation = tuple(shape), n_correlation
        self.channel_factor = np.ascontiguousarray(channel_factor, float)
        per_row = max(1, math.prod(self.shape[1:]))

        def sort_block(rows):
            """The samples of some times by their layers: ``{number of the layer: index}``."""
            number, is_used = layers_of(rows)
            index = np.flatnonzero(is_used)
            number = number.ravel()[index].astype(np.int32)
            order = np.argsort(number, kind="stable")
            numbers, first = np.unique(number[order], return_index=True)
            index = index[order] + rows.start * per_row
            ends = itertools.pairwise([*first.tolist(), index.size])
            return {
                n: index[a:b] for n, (a, b) in zip(numbers.tolist(), ends, strict=True)
            }

        blocks = for_row_blocks(
            sort_block, (shape[0], per_row), processing_function_threads, _BLOCK
        )
        numbers = sorted(set().union(*blocks))
        # The blocks of a layer one after the other have the order of the data.
        of_layers = [[b[number] for b in blocks if number in b] for number in numbers]
        #: The numbers of the used samples in an array of the shape ``shape``.
        self.index = np.concatenate(
            [np.zeros(0, np.int64), *itertools.chain(*of_layers)]
        )
        #: The numbers of the layers, and where the samples of each of them begin.
        self.numbers = np.array(numbers, dtype=np.int32)
        sizes = [sum(map(len, of_layer)) for of_layer in of_layers]
        self._first = np.cumsum([0, *sizes])
        #: The arrays for the device: numpy.ndarray or :class:`Pieces`.
        self.arrays = {"index": self.index, "channel_factor": self.channel_factor}

    def of_layer(self, number, reach=0):
        """The samples with layers from ``number - reach`` to ``number + reach``, as a slice of
        ``index``."""
        begin = np.searchsorted(self.numbers, number - reach)
        end = np.searchsorted(self.numbers, number + reach, "right")
        return slice(int(self._first[begin]), int(self._first[end]))

    def gather(self, values, dtype, take=None):
        """The :class:`Pieces` ``[n_used, n_correlation]`` of ``values``, an array of the shape
        of the visibilities. With ``take`` they are ``[n_used]``, ``take(piece)``."""

        def read(rows):
            piece = values[np.unravel_index(self.index[rows], self.shape)]
            return piece if take is None else take(piece)

        shape = (self.index.size, self.n_correlation)
        return Pieces(shape if take is None else shape[:1], np.dtype(dtype), read)


class LayeredCall:
    """A call, for images or for a prediction. The gridders have a subclass each.

    Parameters
    ----------
    is_image : bool
        Whether the call makes images, not a prediction.
    images : list of numpy.ndarray or PixelImage, [n_l, n_m]
        Those of the call, for a prediction also
        :class:`~astroviper.processing_functions.imaging.gridders.aw_projection.pixel_images.PixelImage`: :class:`Declined` unless they have the shape of ``img_xds`` and one
        dtype of ``C_NAMES``.
    img_xds : xarray.Dataset
    n_uv : sequence of int
        Size of a plane: :class:`Declined` for odd numbers, and for more than ``_MAX_TILES``.
    dtype : numpy.dtype or type
        Of the planes: complex64 or complex128.
    image_dtype : numpy.dtype or type
        Of an image on the device.
    sets : list of Samples
    numbers : sequence of int
        The layers.
    reach : int
        How far the layer of a sample can be from the layers that it reaches.
    n_cell : sequence of int
        The most cells of a sample along u and along v.
    processing_function_threads : int
        They add the images and the visibilities on the device to those of the call, and find
        the layers of the samples.
    """

    #: The end of the names of the kernels: ``place_aw`` and so on.
    suffix = None
    #: The bytes of a sample, of what a prediction needs beside it, and of what an image needs
    #: for a pair of a sample and a tile.
    sample_bytes = receptor_bytes = start_bytes = 0
    #: The bytes of each array of :meth:`upload`.
    shared_bytes = ()
    #: The nodes of the tables: :class:`Declined` for more than ``_MAX_NODES``.
    n_node = 1
    #: The most images of a prediction whose planes are on the device at a time. Above 1 all of
    #: them are of the class PixelImage.
    most_together = 1

    def __init__(
        self, is_image, images, img_xds, n_uv, dtype, image_dtype, sets, numbers, reach,
        n_cell, processing_function_threads,
    ):  # fmt: skip
        self.is_image, self.images = is_image, images
        self.axes = [img_xds.l.values, img_xds.m.values]
        self.shape = tuple(axis.size for axis in self.axes)
        if any(
            image.shape != self.shape
            or image.dtype != images[0].dtype
            or image.dtype.str[1:] not in C_NAMES
            or not image.dtype.isnative
            for image in images
        ):
            raise Declined
        self.n_uv = tuple(int(n) for n in n_uv)
        if any(n % 2 for n in self.n_uv):
            raise Declined  # the reference refuses them
        of_grid = math.prod(-(-n // TILE) for n in self.n_uv)
        if of_grid > _MAX_TILES or self.n_node > _MAX_NODES:
            raise Declined
        self.dtype, self.image_dtype = np.dtype(dtype), np.dtype(image_dtype)
        self.sets, self.numbers, self.reach = sets, list(numbers), reach
        self.threads = processing_function_threads
        #: Whether outputs may have changed.
        self.writes = False
        #: The planes on the device at a time, at most ``most_together``.
        self.n_together = self.most_together
        # A sample can have cells in one more tile at the edge of the grid if that is not at the
        # end of a tile.
        n_tile = math.prod(
            -(-int(n) // TILE) + 1 + (size % TILE > 0)
            for n, size in zip(n_cell, self.n_uv, strict=True)
        )
        most = [
            of_layer.stop - of_layer.start
            for samples in sets
            for of_layer in (samples.of_layer(number, reach) for number in self.numbers)
        ]
        self.n_batch = min(_BATCH, max(1, _PAIRS // n_tile), max(most, default=0))
        self.n_pair = self.n_batch * n_tile
        # The unit of ``gpu_min_size``: the cells of the uv grids of all images and layers, and
        # those of all samples.
        of_grids = len(self.numbers) * math.prod(self.n_uv)
        of_samples = sum(most) * math.prod(int(n) for n in n_cell)
        self.size = len(self.images) * (of_grids + of_samples) if any(most) else 0

    # -------------------------------------------------------- what a gridder has of its own
    def names(self):
        """The names of the kernels ``place``, ``list_tiles`` and ``grid`` of an image, or of
        ``place`` and ``degrid`` of a prediction, and of others that the gridder needs, with
        their template arguments: a dict."""
        raise NotImplementedError

    def upload(self, there):
        """Copies what the call needs beside ``Samples.arrays`` to the device."""

    def inputs(self, there, samples):
        """The struct of ``samples``, a set on the device, for the kernels."""
        raise NotImplementedError

    def place(self, there, samples, batch, plane, number):
        """Launches the kernel that places the samples of a batch."""
        raise NotImplementedError

    def grid(self, there, samples, pairs, launches):
        """Launches the kernel that grids the sorted ``pairs``, once for each of the
        ``launches``: the first pairs of its tiles, and their number."""
        raise NotImplementedError

    def degrid(self, there, samples, batch, plane):
        """Launches the kernel that adds the samples of a batch to ``samples.result``."""
        raise NotImplementedError

    def factor(self, there, number):
        """The struct of the factors of the pixels of a layer."""
        raise NotImplementedError

    # ----------------------------------------------------------------- the device memory
    @property
    def batch_bytes(self):
        """The device memory that a batch takes at most, beside the arrays that all batches
        use."""
        # Of a pair itself, whether it is the first one of a tile, and four numbers of the tiles.
        # Of a sample the number of its last pair, or its place in the order of a prediction. The
        # functions of CuPy need buffers of the same size to sort, and small ones.
        of_pairs = self.n_pair * (self.start_bytes + 48) if self.is_image else 0
        return of_pairs + 28 * self.n_batch + 256 * _runtime.POOL_UNIT

    def device_bytes(self, fft_work_bytes):
        """The device memory of the call, at most."""
        plane = math.prod(self.n_uv) * self.dtype.itemsize
        arrays = [self.n_together * plane, fft_work_bytes]
        arrays += [math.prod(self.shape) * self.image_dtype.itemsize]
        arrays += [axis.nbytes for axis in self.axes]
        arrays += [
            self.n_batch * n for n in (self.sample_bytes, self.receptor_bytes, 4)
        ]
        arrays += [a.nbytes for samples in self.sets for a in samples.arrays.values()]
        if not self.is_image:
            arrays += [16 * s.index.size * s.n_correlation for s in self.sets]
        arrays += [*self.shared_bytes, self.batch_bytes]
        return sum(map(_runtime.pool_bytes, arrays))

    # ---------------------------------------------------------------------------- the run
    def run(self, device, limit, stats):
        """Runs the call, under the device lock. ``stats`` receives the times for the trace
        line."""
        start = time.perf_counter()
        there = SimpleNamespace(cp=device.cp, kernels=self._kernels(device))
        begin = time.perf_counter()
        stats["init_s"] += begin - start
        work = device.fft_work_size(*self.n_uv, self.dtype)
        free, _ = device.available(limit)
        while self.n_together > 1 and self.device_bytes(work) > free:
            self.n_together -= 1
        check_fit(f"{self.suffix}_image", device, limit, self.device_bytes(work))
        self._allocate(there, device)
        if self.is_image:
            self._make_images(there)
        else:
            self._predict(there)
        stats["device_s"] = time.perf_counter() - begin

    @property
    def real(self):
        """The C++ type of the parts of the planes."""
        return C_NAMES[f"f{self.dtype.itemsize // 2}"]

    def _kernels(self, device):
        names = self.names()
        if self.is_image:
            names["begin_tiles"] = "begin_tiles"
        pixel = C_NAMES[self.image_dtype.str[1:]]
        layer = "add_layer" if self.is_image else "set_layer"
        names[layer] = f"{layer}<{self.real}, {pixel}, Factor_{self.suffix}>"
        module = device.module("layers", tuple(names.values()))
        return SimpleNamespace(**{key: module[name] for key, name in names.items()})

    def _allocate(self, there, device):
        cp = there.cp
        there.planes = cp.empty((self.n_together, *self.n_uv), self.dtype)
        there.uv = there.planes[0]
        there.plan = device.fft_plan(there.uv)
        there.image = cp.empty(self.shape, self.image_dtype)
        there.squares = [cp.asarray(axis**2) for axis in self.axes]
        there.pixels = np.array(
            (*self.shape, *self.n_uv, *(a.data.ptr for a in there.squares)), _PIXELS
        )
        if self.is_image:
            there.adder = Adder(cp, self.shape, self.image_dtype, self.threads)
        there.samples = cp.empty((self.n_batch, self.sample_bytes), np.uint8)
        there.receptors = cp.empty((self.n_batch, self.receptor_bytes), np.uint8)
        there.count = cp.empty(self.n_batch, np.int32)
        self.upload(there)
        there.sets = [self._upload_set(there, samples) for samples in self.sets]
        # The pool of CuPy keeps this block for the arrays of the batches.
        cp.empty(self.batch_bytes, np.uint8)

    def _upload_set(self, there, samples):
        arrays = {name: upload(there.cp, a) for name, a in samples.arrays.items()}
        on_device = SimpleNamespace(of_host=samples, **arrays)
        if not self.is_image:
            shape = (samples.index.size, samples.n_correlation)
            on_device.result = there.cp.zeros(shape, np.complex128)
        on_device.inputs = self.inputs(there, on_device)
        return on_device

    def _batches(self, there, planes, number):
        """Yields the batches with samples of a layer for some images."""
        for samples in there.sets:
            if samples.of_host.channel_factor[list(planes)].any():
                reach = samples.of_host.of_layer(number, self.reach)
                for batch in slices(reach.stop - reach.start, self.n_batch):
                    yield (
                        samples,
                        slice(reach.start + batch.start, reach.start + batch.stop),
                    )

    def _make_images(self, there):
        for plane, image in enumerate(self.images):
            there.image.fill(0)
            has_samples = False
            for number in self.numbers:
                batches = list(self._batches(there, [plane], number))
                if not batches:
                    continue
                has_samples = True
                there.uv.fill(0)
                for samples, batch in batches:
                    self._grid_batch(there, samples, batch, plane, number)
                self._transform_to_image(there, number)
            if has_samples:
                self.writes = True
            self.finish_image(there, plane)
            if has_samples:
                there.adder.add(there.image, image)

    def finish_image(self, there, plane):
        """Called after the last layer of an image, before its pixels go to main memory."""

    def _grid_batch(self, there, samples, batch, plane, number):
        """Adds the samples of a batch to the uv grid."""
        cp, kernels = there.cp, there.kernels
        n = batch.stop - batch.start
        self.place(there, samples, batch, plane, number)
        last_pair = cp.cumsum(there.count[:n], dtype=np.int64)
        n_pair = int(last_pair[-1])
        if n_pair == 0:
            return
        pairs = cp.empty(n_pair, np.uint64)
        cover(kernels.list_tiles, n, there.samples, last_pair, n, *self.n_uv, pairs)
        pairs.sort()
        is_first = cp.empty(n_pair, bool)
        cover(kernels.begin_tiles, n_pair, pairs, n_pair, is_first)
        first_pair = cp.flatnonzero(is_first)
        node = (pairs[first_pair] >> np.uint64(_NODE_SHIFT)).get()
        first_pair = cp.append(first_pair, n_pair)
        # The tiles of each node have a launch. Two launches do not run at the same time, so
        # they can write to the same cells.
        ends = [0, *(np.flatnonzero(np.diff(node)) + 1).tolist(), node.size]
        launches = [(first_pair[a:], b - a) for a, b in itertools.pairwise(ends)]
        self.grid(there, samples, pairs, launches)

    def _transform_to_image(self, there, number):
        there.plan.fft(there.uv, there.uv, 1)
        self._cover_image(there, "add_layer", there.uv, number, there.image)

    def _transform_to_uv(self, there, number, uv):
        uv.fill(0)
        self._cover_image(there, "set_layer", there.image, number, uv)
        there.plan.fft(uv, uv, -1)

    def _cover_image(self, there, name, source, number, target):
        """Launches a kernel over the pixels of the image, for a layer."""
        n_l, n_m = self.shape
        grid = (-(-n_m // _THREADS), min(n_l, _MAX_GRID))
        launch(
            getattr(there.kernels, name), grid, _THREADS,
            source, there.pixels, self.factor(there, number), target,
        )  # fmt: skip

    def _predict(self, there):
        with_flux = [plane for plane, image in enumerate(self.images) if image.any()]
        for planes in self.group_planes(with_flux, self.n_together):
            plane, are_together = planes[0], self.most_together > 1
            if are_together:
                self._set_plane_factors(there, planes)
            else:
                self._upload_image(there, self.images[plane])
            for number in self.numbers:
                batches = list(self._batches(there, planes, number))
                if not batches:
                    continue
                for uv, of_uv in zip(there.planes, planes, strict=False):
                    if are_together:
                        # One image is on the device at a time. Its few pixels cost nothing.
                        self._upload_image(there, self.images[of_uv])
                    self._transform_to_uv(there, number, uv)
                for samples, batch in batches:
                    self.place(there, samples, batch, plane, number)
                    self.degrid(there, samples, batch, plane)
        self.writes = True
        for samples in there.sets:
            self.add_result(samples.of_host, samples.result)

    def group_planes(self, planes, size):
        """Yields the planes of a prediction that are on the device at a time."""
        for plane in planes:
            yield (plane,)

    def _set_plane_factors(self, there, planes):
        """Copies to the device what each of the ``planes`` counts in the channels of the sets,
        and which channels have a plane that counts."""
        for samples in there.sets:
            factor = samples.of_host.channel_factor[list(planes)]
            samples.plane_factor = there.cp.asarray(factor)
            samples.is_used = there.cp.asarray(factor.any(axis=0).astype(float))

    def _upload_image(self, there, image):
        if isinstance(image, np.ndarray):
            there.image.set(image)
            return
        # A PixelImage has only the pixels with flux.
        there.image.fill(0)
        pixels = (there.cp.asarray(index) for index in (image.l_index, image.m_index))
        there.image[tuple(pixels)] = there.cp.asarray(image.values)

    def add_result(self, samples, result):
        """Adds the ``result [n_used, n_correlation]`` on the device to the visibilities of a
        set."""
        from astroviper.processing_functions.imaging.utils.row_blocks import (
            for_row_blocks,
        )

        for rows in slices(*_pieces(result)):
            index, values = samples.index[rows], result[rows].get()

            def add(block, index=index, values=values):
                # Each sample is there once, so that the threads write to different places.
                used = np.unravel_index(index[block], samples.shape)
                samples.visibility[used] += values[block]

            for_row_blocks(add, values.shape, self.threads)


# --------------------------------------------------------------------- the device's helpers
def launch(kernel, grid, threads, *arguments):
    """Launches a kernel with blocks of ``threads`` threads. A number becomes an i64 or a
    double."""
    kinds = {int: np.int64, float: np.float64}
    kernel(grid, (threads,), [kinds.get(type(a), lambda x: x)(a) for a in arguments])


def cover(kernel, n, *arguments):
    """Launches a short kernel over ``n`` items."""
    launch(kernel, (-(-n // _THREADS),), _THREADS, *arguments)


def _pieces(array):
    """``(n, size)`` for :func:`slices` along the first axis: pieces of ``_PIECE_BYTES``."""
    of_row = math.prod(array.shape[1:]) * np.dtype(array.dtype).itemsize
    return array.shape[0], max(1, _PIECE_BYTES // max(1, of_row))


def upload(cp, array):
    """A numpy.ndarray or :class:`Pieces` on the device. ``cupy.asarray`` would take page-locked
    memory of its size."""
    on_device = cp.empty(array.shape, array.dtype)
    read = array.read if isinstance(array, Pieces) else array.__getitem__
    for rows in slices(*_pieces(array)):
        on_device[rows].set(np.ascontiguousarray(read(rows), array.dtype))
    return on_device


class Adder:
    """Adds images on the device to those in main memory, by way of two page-locked buffers: the
    device writes the rows for one of them while the threads of the processor add the other
    one."""

    def __init__(self, cp, shape, dtype, threads):
        n_rows = min(shape[0], max(1, _PIECE_BYTES // (shape[1] * dtype.itemsize)))
        n = n_rows * shape[1]
        self._rows, self._threads = slices(shape[0], n_rows), threads
        self._stream = cp.cuda.get_current_stream()
        memory = [cp.cuda.alloc_pinned_memory(n * dtype.itemsize) for _ in range(2)]
        self._buffers = [
            np.frombuffer(m, dtype, n).reshape(-1, shape[1]) for m in memory
        ]

    def add(self, on_device, image):
        from astroviper.processing_functions.imaging.utils.row_blocks import (
            for_row_blocks,
        )
        from astroviper.processing_functions.imaging.utils.stokes_planes import (
            add_to_image,
        )

        def copy(i):
            """Begins the copy of the rows with the number i into their buffer."""
            rows = self._rows[i]
            buffer = self._buffers[i % 2][: rows.stop - rows.start]
            on_device[rows].get(out=buffer, blocking=False)
            return buffer, self._stream.record()

        following = copy(0)
        for i, rows in enumerate(self._rows):
            buffer, copied = following
            if i + 1 < len(self._rows):
                following = copy(i + 1)
            copied.synchronize()

            def add(block, first=rows.start, buffer=buffer):
                values = buffer[block]
                of_image = slice(first + block.start, first + block.start + len(values))
                add_to_image(image, of_image, values)

            for_row_blocks(add, buffer.shape, self._threads)
