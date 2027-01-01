"""The images and the visibilities of the gridders with the beams of the antennas.

:func:`aw_projection_image` and :func:`aw_projection_predict` are the loop over the w layers:
the kernels of
:mod:`~astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_grid`
take the visibilities of a layer to a uv grid and back. Here are the layers, the FFTs and the
factor ``n exp(-2 pi i w_layer (n - 1))`` of the image of a layer. This image stays complex
until it has the factor, also for RR, LL, XX and YY. There is no correction for a gridding
kernel, because the beam is the kernel.

:func:`add_aw_projection_image` and :func:`predict_aw_projection_visibilities` read the
Measurement Sets and write into them. They are the methods of
:class:`~astroviper.processing_functions.imaging.gridders.aw_projection.gridder_aw_projection.GridderAWProjection`
and
:class:`~astroviper.processing_functions.imaging.gridders.a_projection.gridder_a_projection.GridderAProjection`.

The uv grid is wide enough that no copy of a beam reaches the image
(:func:`~astroviper.processing_functions.imaging.utils.fft_sizing.beam_grid_size`), so
``fft_padding`` is not used. It has the size that the data of the call need, or that of all
data of the image (:func:`keep_uv_grid`). The beams are smaller at a higher frequency. So a
pointing can have a beam that reaches the image in one channel only. In the other channels
its visibilities are not gridded, but their weights count in the normalization, as in
:func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_weight_sums`.
The imager of a mosaic takes these weights away before
(:func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`).

The table for predictions can have several frequencies for a channel of the image. Each
channel of the data then takes the nearest, from the same uv planes.
"""

import heapq
import math
from itertools import batched, groupby, repeat
from typing import NamedTuple

import numpy as np
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.jones_beams import (
    beam_without_end,
)
from astroviper.processing_functions.antenna_beams.round_beam import make_round_beam
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_grid import (
    aw_projection_degrid,
    aw_projection_grid,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
    TABLE_TOLERANCE,
    largest_table_size,
    nearest_table,
    radius_with_sidelobes,
)
from astroviper.processing_functions.imaging.utils.fft_sizing import (
    beam_grid_size,
    beam_reaches_image,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.imaging.utils.image_blocks import (
    clear_planes,
    for_blocks_of_image,
    parts_of_axis,
)
from astroviper.processing_functions.imaging.utils.plane_mapping import (
    checked_measurement_set_maps,
)
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks
from astroviper.processing_functions.imaging.utils.stokes_planes import (
    add_to_image,
    images_of_planes,
)
from astroviper.utils.polarization_labels import polarization_index

# Memory (bytes) for the uv planes of one call of a kernel with Jones matrices. A call reads
# the table once for all its planes, so two planes in one call take half of the time of two
# calls. Two planes of the VLASS fit, with 11664 x 11520 cells in single precision.
_UV_PLANES_BYTES = int(2.5 * 2**30)


class AWSamples(NamedTuple):
    """Samples of one Measurement Set, for :func:`aw_projection_image` and
    :func:`aw_projection_predict`.

    Those without a comment are the arguments with the same names of
    :func:`~astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_grid.aw_projection_grid_numpy`.
    """

    #: ``[n_time, n_baseline, n_frequency, n_correlation]``, Jy. A prediction adds to it, in
    #: complex128.
    visibility: np.ndarray
    #: The same shape. A prediction does not read it.
    weight: np.ndarray | None
    uvw: np.ndarray
    frequency: np.ndarray
    correlation_index: np.ndarray
    antenna1: np.ndarray
    antenna2: np.ndarray
    phase_center_lm: np.ndarray
    pointing_lm: np.ndarray
    antenna_axes: np.ndarray
    receptor_angle: np.ndarray
    corrected_angle: np.ndarray
    circular_receptors: bool
    beam_model_map: np.ndarray
    #: ``[n_time | 1, 1, n_model, n_model]``, the tables of one frequency.
    table_index: np.ndarray
    #: The middle of each w layer that has samples, wavelengths. Samples of other layers are
    #: left out.
    w_layers: np.ndarray
    #: ``[n_plane, n_frequency]``, what each channel counts in each image.
    channel_factor: np.ndarray


def aw_projection_image(
    images,
    plane_correlation_index,
    sample_sets,
    img_xds,
    gcf_xds,
    n_uv,
    processing_function_threads=1,
    *,
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Add the images of the samples of some Measurement Sets.

    Every w layer of an image has one FFT, for the samples of all sets. The uv planes of one
    layer are in memory at a time: one with a round beam, with Jones matrices as many images
    as fit into 2.5 GiB.

    Parameters
    ----------
    images : sequence of numpy.ndarray, [n_plane][n_l, n_m]
        Changed in place. A real image gets the real part. An image that is no array, from
        :func:`~astroviper.processing_functions.imaging.utils.stokes_planes.images_of_planes`,
        gets the sum of all layers at once.
    plane_correlation_index : numpy.ndarray of int, [n_plane]
        Number (0 to 3) in ``RR, RL, LR, LL`` or ``XX, XY, YX, YY`` of each image.
    sample_sets : sequence of AWSamples
        A channel between the frequencies of two tables can be in two sets, each with the
        weight of its table in ``channel_factor``. This costs two calls of the kernel, and no
        FFT. A set without times, baselines or channels is left out.
    img_xds : xarray.Dataset
        Image dataset; its ``l`` and ``m`` coordinates give the pixels.
    gcf_xds : xarray.Dataset
        The table, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term.make_aw_term`.
    n_uv : tuple of int
        Size of the uv grid, for all sets, from
        :func:`~astroviper.processing_functions.imaging.utils.fft_sizing.beam_grid_size`.
    processing_function_threads : int, optional
        Threads of the kernel, of the FFTs and of the factors of the pixels.
    fft_backend : str, optional
        FFT library (see :mod:`astroviper.processing_functions.fft`).
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Notes
    -----
    Images with the same row of ``channel_factor`` and different correlations share a call of
    the kernel. So the kernel runs once for each Taylor term.
    """
    from astroviper.processing_functions.imaging.normalization.fourier_transform import (
        ifft_uv_to_lm,
    )

    if kernels is not None:
        from astroviper._kernels import resolve

        ifft_uv_to_lm = resolve(kernels, "fft", "ifft_uv_to_lm")
    sample_sets = not_empty(sample_sets)
    if not sample_sets:
        return
    arguments = kernel_arguments(sample_sets, img_xds, gcf_xds, n_uv)
    fft_options = _fft_options(
        sample_sets, img_xds, gcf_xds, n_uv, processing_function_threads, fft_backend
    )
    pixels = _pixels(img_xds)
    uv_planes = _allocate_uv_planes(gcf_xds, len(images), n_uv, images[0].dtype)
    for planes in batched(range(len(images)), len(uv_planes)):
        planes = list(planes)
        uv = uv_planes[: len(planes)]
        sums = [
            image
            if isinstance(image, np.ndarray)
            else np.zeros(image.shape, image.dtype)
            for image in (images[plane] for plane in planes)
        ]
        for w_layer in _all_w_layers(sample_sets):
            clear_planes(uv, processing_function_threads)
            for samples, shared in zip(sample_sets, arguments, strict=True):
                if w_layer not in samples.w_layers:
                    continue
                for call, factor in _calls(
                    samples.channel_factor[planes], plane_correlation_index[planes]
                ):
                    aw_projection_grid(
                        uv[call][None, None],
                        np.zeros((1, 1, len(planes[call]))),
                        samples.visibility,
                        _times_factor(samples.weight, factor),
                        plane_correlation_index=plane_correlation_index[planes[call]],
                        w_layer=w_layer,
                        processing_function_threads=processing_function_threads,
                        kernels=kernels,
                        **shared,
                    )
            _add_images_of_layer(
                sums,
                [ifft_uv_to_lm(uv_plane, **fft_options) for uv_plane in uv],
                pixels,
                w_layer,
                processing_function_threads,
            )
        if planes[-1] + 1 == len(images):
            del uv, uv_planes
        for plane in planes:
            _add_sum_of_layers(images[plane], sums.pop(0), processing_function_threads)


def aw_projection_predict(
    sample_sets,
    images,
    plane_correlation_index,
    img_xds,
    gcf_xds,
    n_uv,
    processing_function_threads=1,
    *,
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Add the visibilities of model images to the samples of some Measurement Sets.

    The adjoint of :func:`aw_projection_image`.

    Parameters
    ----------
    sample_sets : sequence of AWSamples
        Changed in place: ``visibility`` gets the sum over the images, each times the factor
        of the channel.
    images : sequence of numpy.ndarray or PixelImage, [n_plane][n_l, n_m]
        They are only read. One that is zero costs nothing.
    plane_correlation_index, img_xds, gcf_xds, n_uv, processing_function_threads, fft_backend
        As for :func:`aw_projection_image`.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    from astroviper.processing_functions.imaging.normalization.fourier_transform import (
        fft_lm_to_uv,
    )

    if kernels is not None:
        from astroviper._kernels import resolve

        fft_lm_to_uv = resolve(kernels, "fft", "fft_lm_to_uv")
    sample_sets = not_empty(sample_sets)
    arguments = kernel_arguments(sample_sets, img_xds, gcf_xds, n_uv)
    with_flux = [plane for plane, image in enumerate(images) if image.any()]
    if not (sample_sets and with_flux):
        return
    fft_options = _fft_options(
        sample_sets, img_xds, gcf_xds, n_uv, processing_function_threads, fft_backend
    )
    pixels = _pixels(img_xds)
    uv_planes = _allocate_uv_planes(gcf_xds, len(with_flux), n_uv, images[0].dtype)
    for planes in batched(with_flux, len(uv_planes)):
        planes = list(planes)
        uv = uv_planes[: len(planes)]
        for w_layer in _all_w_layers(sample_sets):
            clear_planes(uv, processing_function_threads)
            _set_images_of_layer(
                uv,
                [images[plane] for plane in planes],
                pixels,
                w_layer,
                processing_function_threads,
            )
            for uv_plane in uv:
                transformed = fft_lm_to_uv(
                    uv_plane, complex_dtype=uv.dtype, **fft_options
                )
                # The result can be in the memory of the plane, as with scipy.fft. To
                # assign it to itself takes the memory of one more plane, and time.
                if not np.may_share_memory(transformed, uv_plane):
                    uv_plane[...] = transformed
            for samples, shared in zip(sample_sets, arguments, strict=True):
                if w_layer not in samples.w_layers:
                    continue
                for call, factor in _calls(
                    samples.channel_factor[planes], plane_correlation_index[planes]
                ):
                    is_one = (factor == 1.0).all()
                    visibility = samples.visibility
                    if not is_one:
                        visibility = np.zeros_like(visibility)
                    aw_projection_degrid(
                        visibility,
                        uv[call][None, None],
                        plane_correlation_index=plane_correlation_index[planes[call]],
                        w_layer=w_layer,
                        processing_function_threads=processing_function_threads,
                        kernels=kernels,
                        **shared,
                    )
                    if not is_one:
                        visibility *= factor[:, None]
                        np.add(samples.visibility, visibility, out=samples.visibility)


def add_aw_projection_image(
    ps_xdt,
    img_xds,
    gcf_xds,
    weights,
    time_map,
    frequency_map,
    polarization_map,
    grid,
    normalization,
    ms_data_group_in_name,
    processing_function_threads,
    *,
    channel_factor=None,
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Add the images of the visibilities to ``grid``.

    The body of :meth:`LayeredGridder.grid_measurement_sets` for the gridders with the beams
    of the antennas, with the parameters of that method.
    """
    make_images = aw_projection_image
    if kernels is not None:
        from astroviper._kernels import resolve

        make_images = resolve(kernels, "aw_image", "aw_projection_image")
    for ms_xds in ps_xdt.values():
        _check_products(ms_xds, gcf_xds)
    time_map, frequency_map, polarization_map, factors = checked_measurement_set_maps(
        ps_xdt,
        img_xds,
        grid.shape[:3],
        time_map,
        frequency_map,
        polarization_map,
        channel_factor,
    )
    visibilities, parts_of_data = {}, {}
    for name, ms_xds in ps_xdt.items():
        ms_data_group_in = ms_xds.attrs["data_groups"][ms_data_group_in_name]
        visibilities[name] = ms_xds[ms_data_group_in["correlated_data"]].values
        is_used = np.isfinite(weights[name]) & (weights[name] != 0)
        is_used &= np.isfinite(visibilities[name])
        parts_of_data[name] = _parts_of_data(
            ms_xds,
            img_xds,
            gcf_xds,
            ms_data_group_in,
            time_map[name],
            frequency_map[name],
            is_used.all(axis=-1),
        )

    for planes, parts in _images_with_data(
        parts_of_data,
        None if channel_factor is None else grid.shape[1],
        polarization_map,
    ):
        sample_sets = []
        for name, part in parts:
            part_weights = weights[name][:, :, part.channels]
            factor = factors[name][[plane[1] for plane in planes]][:, part.channels]
            # The correlations of an image plane have the same factors.
            for first in range(0, len(planes), polarization_map.size):
                sums = _times_factor(part_weights, factor[first])[part.samples].sum(
                    axis=0, dtype=np.float64
                )
                for plane, value in zip(planes[first:], sums, strict=False):
                    normalization[plane] += value
            sample_sets.append(
                AWSamples(
                    visibility=visibilities[name][:, :, part.channels],
                    weight=part_weights,
                    w_layers=part.w_layers,
                    channel_factor=factor,
                    **part.arguments,
                )
            )
        make_images(
            images_of_planes(
                grid, planes, np.array([normalization[plane] for plane in planes])
            ),
            np.resize(sample_sets[0].correlation_index, len(planes)),
            sample_sets,
            img_xds,
            gcf_xds,
            _largest([part.n_uv for _, part in parts]),
            processing_function_threads,
            fft_backend=fft_backend,
            kernels=kernels,
        )


def predict_aw_projection_visibilities(
    ps_xdt,
    img_xds,
    gcf_xds,
    grid,
    time_map,
    frequency_map,
    polarization_map,
    ms_data_group_in_name,
    ms_data_group_out_name,
    ms_data_group_out_modified,
    overwrite,
    processing_function_threads,
    description,
    *,
    channel_factor=None,
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Predict the visibilities of the images ``grid``.

    The body of :meth:`LayeredGridder.degrid_measurement_sets` for the gridders with the
    beams of the antennas, with the parameters of that method. ``grid`` can have all four
    correlations if the data have two: the beams of the antennas take Q and U into RR and LL.
    It can also be a
    :class:`~astroviper.processing_functions.imaging.gridders.aw_projection.pixel_images.PixelImages`.
    """
    from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform import (
        model_visibilities,
    )
    from astroviper.utils.data_group_tools import create_data_groups_in_and_out

    predict = aw_projection_predict
    if kernels is not None:
        from astroviper._kernels import resolve

        predict = resolve(kernels, "aw_image", "aw_projection_predict")
    for ms_xds in ps_xdt.values():
        _check_products(ms_xds, gcf_xds)
    if ms_data_group_out_modified is None:
        ms_data_group_out_modified = {"correlated_data": "VISIBILITY_MODEL"}
    ms_data_groups = {
        name: create_data_groups_in_and_out(
            ms_xds,
            data_group_in_name=ms_data_group_in_name,
            data_group_out_name=ms_data_group_out_name,
            data_group_out_modified=dict(ms_data_group_out_modified),
            overwrite=overwrite,
        )
        for name, ms_xds in ps_xdt.items()
    }
    time_map, frequency_map, polarization_map, factors = checked_measurement_set_maps(
        ps_xdt,
        img_xds,
        grid.shape[:3],
        time_map,
        frequency_map,
        polarization_map,
        channel_factor,
    )
    n_polarization = grid.shape[2]
    for ms_xds in ps_xdt.values():
        plane_correlation_index = _correlations_of_model(
            ms_xds, n_polarization, polarization_map
        )
    output_visibilities, parts_of_data = {}, {}
    for name, ms_xds in ps_xdt.items():
        ms_data_group_in, ms_data_group_out = ms_data_groups[name]
        output_visibilities[name] = model_visibilities(
            ms_xds,
            ms_data_group_in,
            ms_data_group_out,
            ms_data_group_out_name,
            description=description,
        ).values
        parts_of_data[name] = _parts_of_data(
            ms_xds,
            img_xds,
            gcf_xds,
            ms_data_group_in,
            time_map[name],
            frequency_map[name],
        )

    for planes, parts in _images_with_data(
        parts_of_data,
        None if channel_factor is None else grid.shape[1],
        range(n_polarization),
    ):
        sample_sets = [
            AWSamples(
                visibility=np.zeros(
                    (*part.samples.shape, polarization_map.size), complex
                ),
                weight=None,
                w_layers=part.w_layers,
                channel_factor=factors[name][[plane[1] for plane in planes]][
                    :, part.channels
                ],
                **part.arguments,
            )
            for name, part in parts
        ]
        predict(
            sample_sets,
            [grid[plane] for plane in planes],
            np.resize(plane_correlation_index, len(planes)),
            img_xds,
            gcf_xds,
            _largest([part.n_uv for _, part in parts]),
            processing_function_threads,
            fft_backend=fft_backend,
            kernels=kernels,
        )
        for (name, part), samples in zip(parts, sample_sets, strict=True):
            _copy_samples(
                output_visibilities[name],
                part,
                samples.visibility,
                processing_function_threads,
            )


def aw_projection_sizes(
    img_xds,
    pointing_lm,
    packed_beam_models,
    n_element=0,
    tolerance=TABLE_TOLERANCE,
    beam_radius=None,
    processing_function_threads=1,
):
    """The uv grid and the table of a gridder with the beams of the antennas. An application
    needs their sizes before it reads the data, for the memory of its tasks.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image, or a window of it. Its pixels are used, and its lowest frequency, where the
        beams are widest.
    pointing_lm : numpy.ndarray, [..., 2]
        Direction cosines ``(l, m)`` in which the antennas point.
    packed_beam_models : list of dict
        With one channel, at the lowest frequency of the image.
    n_element : int, optional
        Number of the elements of the Mueller matrix in the table. 0 (default): a round beam.
    tolerance : float, optional
        Of the table of the Jones matrices.
    beam_radius : float, rad, optional
        Where the beams end at the lowest frequency. ``None`` (default): where those of the
        gridder end. A table for predictions can have a larger radius.
    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels.

    Returns
    -------
    n_uv : tuple of int
        Size of a uv plane, for
        :func:`~astroviper.processing_functions.imaging.gridders.gridder_bytes.gridder_bytes`.
    table : int
        Bytes for each channel of the image. The table of a round beam, below 1 MB, is
        given as 0.

    Raises
    ------
    ValueError
        If there can be no table with these beam models.
    """
    frequency = float(np.min(img_xds.frequency.values))
    if beam_radius is None:
        # The beams of a gridder go on beyond the ends of the models.
        packed_beam_models = [beam_without_end(model) for model in packed_beam_models]
    if beam_radius is None and n_element:
        # Without pointings there are no sidelobes to add.
        beam_radius = radius_with_sidelobes(
            dict(enumerate(packed_beam_models)),
            frequency,
            img_xds,
            np.empty((0, 2)),
            tolerance,
        )
    elif beam_radius is None:
        radius, _ = make_round_beam(
            packed_beam_models,
            np.arange(len(packed_beam_models)),
            np.array([frequency]),
            # The radius depends little on the elevation.
            np.pi / 4,
            processing_function_threads,
        )
        beam_radius = radius[-1]
    n_uv = beam_grid_size(img_xds, pointing_lm, beam_radius)
    table = 0
    if n_element:
        pixel = [abs(float(img_xds[axis][1] - img_xds[axis][0])) for axis in ("l", "m")]
        table = largest_table_size(
            packed_beam_models,
            frequency,
            n_element,
            beam_radius,
            tolerance,
            min(1.0 / (n * d) for n, d in zip(n_uv, pixel, strict=True)),
            processing_function_threads,
        )
    return n_uv, table


def keep_uv_grid(gcf_xds, ps_xdt, img_xds):
    """Keep in the tables of a gridder which uv grid all data of an image need, in place.

    The gridder chooses its uv grid for the data of a call: it grows with the beams, which
    are widest at the lowest frequency, and with the distance of the pointings. With the
    variables of this function it takes one uv grid for each image channel. The images of
    parts of the data then add up to the image of all data to rounding, if all parts are
    gridded with the same tables.

    Parameters
    ----------
    gcf_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term.make_aw_term`,
        for ``img_xds``. It gets ``UV_GRID_SIZE`` ``(frequency, uv_axis)`` and
        ``LARGEST_BEAM_RADIUS`` ``(frequency)``, rad: where the beams end at the lowest
        frequency of the data of an image channel. Pointings farther from the image than
        this are left out.
    ps_xdt : xarray.DataTree or dict
        The Measurement Sets ``{name: node}`` with all data of the image and with
        ``tangent_plane_geometry_xds``.
    img_xds : xarray.Dataset
        The image. Its coordinates are read.
    """
    radius = np.zeros(img_xds.sizes["frequency"])
    n_uv = np.zeros((radius.size, 2), dtype=np.int64)
    frequency_maps = {
        name: get_frequency_map(img_xds, ms_xdt) for name, ms_xdt in ps_xdt.items()
    }
    for name, ms_xdt in ps_xdt.items():
        _, of_channel = _table_and_radius(
            gcf_xds, ms_xdt.frequency.values, frequency_maps[name]
        )
        np.maximum.at(radius, frequency_maps[name], of_channel)
    for name, ms_xdt in ps_xdt.items():
        antenna1, antenna2 = baseline_antennas(ms_xdt)
        pointing_lm = ms_xdt["tangent_plane_geometry_xds"].POINTING_LM.values
        pointing_lm = 0.5 * (pointing_lm[:, antenna1] + pointing_lm[:, antenna2])
        pointing_lm = pointing_lm[np.isfinite(pointing_lm).all(axis=-1)]
        for channel in np.unique(frequency_maps[name]):
            size = beam_grid_size(img_xds, pointing_lm, radius[channel])
            n_uv[channel] = np.maximum(n_uv[channel], size)
    gcf_xds["UV_GRID_SIZE"] = (("frequency", "uv_axis"), n_uv)
    gcf_xds["LARGEST_BEAM_RADIUS"] = ("frequency", radius, {"units": "rad"})


def _table_and_radius(gcf_xds, frequency, frequency_map):
    """For each channel of the data the number of the frequency from which it takes its
    table, and the radius (rad) at which its beams end: they get wider with the wavelength."""
    table_frequency = gcf_xds.frequency.values
    table_of_channel = nearest_table(
        table_frequency, gcf_xds.IMAGE_CHANNEL.values, frequency, frequency_map
    )
    radius = gcf_xds.BEAM_RADIUS.values[table_of_channel]
    return table_of_channel, radius * table_frequency[table_of_channel] / frequency


def check_center_of_uv_sampling(img_xds):
    """Refuse an image for the point spread function whose centre is not the tangent point.

    The gridder of the point spread function has the transform without a phase: its peak is
    at the pixel ``n // 2`` of each axis, and its w term has ``l = m = 0`` there.

    Parameters
    ----------
    img_xds : xarray.Dataset

    Raises
    ------
    ValueError
    """
    for axis in ("l", "m"):
        values = img_xds[axis].values
        center = values[values.size // 2]
        if abs(center) > 0.01 * abs(values[1] - values[0]):
            raise ValueError(
                f"The point spread function needs an image with {axis} = 0 at the pixel "
                f"{values.size // 2}, its centre, got {center:.6g} rad."
            )


class _Part(NamedTuple):
    """The data of a Measurement Set that belong to one time and frequency of the image, and
    take their beams from the tables at one frequency."""

    #: Time and frequency plane of the image.
    plane: tuple[int, int]
    #: The channels of the data.
    channels: slice | np.ndarray
    #: ``[n_time, n_baseline, n_channel]`` bool, the visibilities to image or to predict.
    #: The kernels take those with a beam that reaches the image.
    samples: np.ndarray
    #: Size of the uv grid.
    n_uv: tuple[int, int]
    #: The middle of each w layer that the kernels have to take, wavelengths.
    w_layers: np.ndarray
    #: The other fields of :class:`AWSamples`, but for the visibilities, their weights and
    #: the factors of the channels.
    arguments: dict


def _check_products(ms_xds, gcf_xds):
    """Refuse data and kernels without what ``make_wide_field_products`` adds."""
    for name, has_it in (
        ("tangent_plane_geometry_xds", "tangent_plane_geometry_xds" in ms_xds.children),
        ("gcf_xds.A_TERM", "A_TERM" in gcf_xds),
    ):
        if not has_it:
            raise KeyError(
                f"A gridder with the beams of the antennas needs {name}, from "
                "make_wide_field_products."
            )


def _parts_of_data(
    ms_xds, img_xds, gcf_xds, ms_data_group_in, time_map, frequency_map, is_used=True
):
    """Yield the data of each time and frequency plane of the image, a :class:`_Part` for each
    frequency of the tables.

    ``is_used``, ``[n_time, n_baseline, n_frequency]`` bool, is ``False`` for visibilities to
    leave out. Those whose baseline is not finite, or with an antenna without a direction,
    are always left out. A Measurement Set without times, baselines or channels has no part.
    """
    geometry = ms_xds["tangent_plane_geometry_xds"]
    uvw = ms_xds[ms_data_group_in["uvw"]].values
    frequency = ms_xds.frequency.values
    if not (uvw.size and frequency.size):
        return
    antenna1, antenna2 = baseline_antennas(ms_xds)
    phase_center_lm = geometry.PHASE_CENTER_LM.values
    of_antennas = {
        name: geometry[name].values
        for name in ("POINTING_LM", "ANTENNA_AXES", "RECEPTOR_ANGLE", "CORRECTED_ANGLE")
    }
    is_known = np.all(
        [
            np.isfinite(values).reshape(*values.shape[:2], -1).all(axis=-1)
            for values in of_antennas.values()
        ],
        axis=0,
    )
    is_known = is_known[:, antenna1] & is_known[:, antenna2]
    is_known &= np.isfinite(uvw).all(axis=-1)
    is_used = np.broadcast_to(
        is_used & is_known[..., None], (*is_known.shape, frequency.size)
    )
    # The kernels take the mean pointing of the two antennas.
    pointing_lm = of_antennas["POINTING_LM"]
    pointing_lm = 0.5 * (pointing_lm[:, antenna1] + pointing_lm[:, antenna2])
    n_center = np.sqrt(1.0 - np.sum(phase_center_lm**2, axis=-1))
    w_layer_width = gcf_xds.attrs["w_layer_width"]
    has_w_term = bool(np.isfinite(w_layer_width))
    arguments = {
        "correlation_index": polarization_index(ms_xds.polarization.values),
        "antenna1": antenna1,
        "antenna2": antenna2,
        "phase_center_lm": phase_center_lm,
        # The kernels refuse NaN, also for an antenna that no visibility has.
        **{name.lower(): np.nan_to_num(values) for name, values in of_antennas.items()},
        "circular_receptors": geometry.attrs["circular_receptors"],
        "beam_model_map": geometry.BEAM_MODEL_MAP.values,
    }
    table_of_channel, beam_radius = _table_and_radius(gcf_xds, frequency, frequency_map)
    # keep_uv_grid: the data can be a part of those of the image.
    has_uv_grid = "UV_GRID_SIZE" in gcf_xds
    for plane in np.ndindex(time_map.max() + 1, frequency_map.max() + 1):
        channels = np.flatnonzero(frequency_map == plane[1])
        if not channels.size:
            continue
        radius = beam_radius[channels].max()
        if has_uv_grid:
            radius = gcf_xds.LARGEST_BEAM_RADIUS.values[plane[1]]
        samples = is_used[:, :, channels] & (time_map == plane[0])[:, None, None]
        reaches_image = beam_reaches_image(img_xds, pointing_lm, radius)
        is_gridded = samples & reaches_image[..., None]
        has_data = is_gridded.any(axis=-1)
        n_uv = (
            tuple(gcf_xds.UV_GRID_SIZE.values[plane[1]].tolist())
            if has_uv_grid
            else beam_grid_size(img_xds, pointing_lm[has_data], radius)
        )
        # In the order of the kernels, which decide in this way on the layer of a visibility.
        w = np.abs(uvw[..., 2:] * frequency[channels] / SPEED_OF_LIGHT)
        w *= n_center[:, None, None]
        uvw_with_data = np.where(has_data[..., None], uvw, np.nan)
        parts = []
        for i_table in np.unique(table_of_channel[channels]):
            numbers = np.flatnonzero(table_of_channel[channels] == i_table)
            of_table = _as_slice(numbers)
            w_of_table = w[:, :, of_table][is_gridded[:, :, of_table]]
            layer = np.unique(np.floor(w_of_table / w_layer_width))
            parts.append(
                _Part(
                    plane,
                    _as_slice(channels[numbers]),
                    samples[:, :, of_table],
                    n_uv,
                    (layer + 0.5) * w_layer_width if has_w_term else layer,
                    {
                        **arguments,
                        "uvw": uvw_with_data,
                        "frequency": frequency[channels[numbers]],
                        "table_index": gcf_xds.TABLE_INDEX.values[:, [i_table]],
                    },
                )
            )
        # This function waits at the yield until the images are made.
        del w, w_of_table
        yield from parts


def _copy_samples(output, part, visibility, processing_function_threads):
    """Write the ``visibility`` of the samples of a :class:`_Part` into those of its
    Measurement Set, in threads."""

    def copy(times):
        # With a slice of channels this is a view, else a copy.
        values = output[times][:, :, part.channels]
        is_used = part.samples[times][..., None]
        np.copyto(values, visibility[times], casting="same_kind", where=is_used)
        if not isinstance(part.channels, slice):
            output[times, :, part.channels] = values

    shape = len(visibility), max(1, math.prod(visibility.shape[1:]))
    for_row_blocks(copy, shape, processing_function_threads)


def _as_slice(numbers):
    """Increasing numbers as a slice, which takes a view of an array, if there are no gaps."""
    if numbers[-1] - numbers[0] + 1 == numbers.size:
        return slice(numbers[0], numbers[-1] + 1)
    return numbers


def _correlations_of_model(ms_xds, n_planes, polarization_map):
    """The number (0 to 3) of the correlation of each plane of a model."""
    correlation_index = polarization_index(ms_xds.polarization.values)
    if n_planes == correlation_index.size:
        planes = np.empty(n_planes, np.int64)
        planes[polarization_map] = correlation_index
        return planes
    if n_planes == 4 and np.array_equal(polarization_map, correlation_index):
        return np.arange(4)
    raise ValueError(
        "The model must have the correlations of the data, or all four in the order RR, "
        f"RL, LR, LL or XX, XY, YX, YY. It has {n_planes} planes, and polarization_map is "
        f"{polarization_map.tolist()} for {ms_xds.polarization.values.tolist()}."
    )


def _images_with_data(parts_of_data, n_term, polarizations):
    """Yield the images that share their FFTs, with the data of all Measurement Sets for them.

    Parameters
    ----------
    parts_of_data : dict of iterators
        ``{name: _parts_of_data(...)}``.
    n_term : int or None
        Number of Taylor terms, which get the data of all frequencies together. ``None`` for
        the channels of a cube, which have their own data and tables.
    polarizations : iterable of int
        Polarization planes of the images.

    Yields
    ------
    planes : list of tuple of int
        Time, frequency (or Taylor) and polarization plane of each image.
    parts : list of tuple
        Name and :class:`_Part` of the data.
    """

    def of_images(named_part):
        return named_part[1].plane[: 2 if n_term is None else 1]

    # Each iterator gives its parts in the order of the planes.
    merged = heapq.merge(
        *(zip(repeat(name), parts) for name, parts in parts_of_data.items()),
        key=of_images,
    )
    for plane, parts in groupby(merged, key=of_images):
        planes = [plane] if n_term is None else [(*plane, i) for i in range(n_term)]
        yield [(*plane, i) for plane in planes for i in polarizations], list(parts)


def _largest(sizes):
    """The largest size along each axis."""
    return tuple(int(max(along_axis)) for along_axis in zip(*sizes, strict=True))


def not_empty(sample_sets):
    """The sets that have times, baselines and channels."""
    return [
        samples
        for samples in sample_sets
        if samples.uvw.size and samples.frequency.size
    ]


def _all_w_layers(sample_sets):
    """The middles of the w layers of all sets, in their order."""
    return np.unique(np.concatenate([samples.w_layers for samples in sample_sets]))


def _calls(channel_factor, plane_correlation_index):
    """Yield the images, a slice, that share a call of the kernel, and their factor of each
    channel. A kernel takes one weight for a sample and a correlation once, so these are images
    with the same factors and different correlations. Images whose factors are all 0 need no
    call."""
    first, n_plane = 0, len(channel_factor)
    for last in range(1, n_plane + 1):
        if (
            last == n_plane
            or (channel_factor[last] != channel_factor[first]).any()
            or plane_correlation_index[last] in plane_correlation_index[first:last]
        ):
            if channel_factor[first].any():
                yield slice(first, last), channel_factor[first]
            first = last


def _times_factor(values, factor):
    """``values [n_time, n_baseline, n_frequency, n_correlation]`` times the ``factor`` of
    each channel; ``values`` themselves if this is 1."""
    return values if (factor == 1.0).all() else values * factor[:, None]


def kernel_arguments(sample_sets, img_xds, gcf_xds, n_uv):
    """For each set what both kernels take, apart from the visibilities, their weights, the
    correlations of the planes and ``w_layer``."""
    w_layer_width = gcf_xds.attrs["w_layer_width"]
    axes = [img_xds.l.values, img_xds.m.values]
    shared = {
        "table": gcf_xds.A_TERM.values,
        "table_frequency": gcf_xds.TABLE_FREQUENCY.values,
        "table_support": gcf_xds.SUPPORT.values,
        "table_step": gcf_xds.TABLE_STEP.values,
        "mueller_element": gcf_xds.MUELLER_ELEMENT.values,
        "w_layer_width": w_layer_width,
        "w_term": bool(np.isfinite(w_layer_width)),
        "image_center_lm": np.array([axis[len(axis) // 2] for axis in axes]),
        "cell_uv": np.array(
            [
                -1.0 / (n * (axis[1] - axis[0]))
                for n, axis in zip(n_uv, axes, strict=True)
            ]
        ),
    }
    arguments = []
    for samples in sample_sets:
        of_set = samples._asdict()
        for name in ("visibility", "weight", "w_layers", "channel_factor"):
            del of_set[name]
        arguments.append(
            {
                **of_set,
                # Each call of a kernel has one time and one frequency plane.
                "time_map": np.zeros(len(samples.uvw), np.int64),
                "frequency_map": np.zeros(samples.frequency.size, np.int64),
                **shared,
            }
        )
    return arguments


def _allocate_uv_planes(gcf_xds, n_image, n_uv, image_dtype):
    """``[n_plane, n_u, n_v]``, the uv planes of one call of a kernel, in the precision of
    the images."""
    dtype = np.result_type(image_dtype, np.complex64)
    has_jones_matrices = gcf_xds.sizes["mueller_element"] > 0
    return np.empty(
        (uv_planes_at_once(has_jones_matrices, n_image, n_uv, dtype), *n_uv), dtype
    )


def uv_planes_at_once(has_jones_matrices, n_image, n_uv, dtype):
    """The number of uv planes of one call of a kernel: one for a round beam, and those that
    fit into the memory for Jones matrices. The images do not depend on it."""
    if not has_jones_matrices:
        return 1
    of_plane = math.prod(n_uv) * np.dtype(dtype).itemsize
    return min(n_image, max(1, _UV_PLANES_BYTES // of_plane))


def _fft_options(
    sample_sets, img_xds, gcf_xds, n_uv, processing_function_threads, fft_backend
):
    """The arguments of both FFTs: the image is not centred, and only the rows with pixels
    and the columns with cells of the samples count."""
    return {
        "processing_function_threads": processing_function_threads,
        "fft_backend": fft_backend,
        "overwrite_input": True,
        "centred_image": False,
        "image_rows": [
            in_plane for _, in_plane, _ in parts_of_axis(img_xds.sizes["l"], n_uv[0])
        ],
        "uv_columns": _uv_columns(sample_sets, img_xds, gcf_xds, n_uv[1]),
    }


def _uv_columns(sample_sets, img_xds, gcf_xds, n_v):
    """The columns of the uv grid with the cells of all samples, as a slice.

    The equations are those of
    :func:`~astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_grid.aw_projection_grid_numpy`
    along v, at the highest frequency.
    """
    w_layer_width = gcf_xds.attrs["w_layer_width"]
    reach = 0.0
    for samples in sample_sets:
        frequency = samples.frequency.max()
        v, w = np.moveaxis(samples.uvw, -1, 0)[1:] * (frequency / SPEED_OF_LIGHT)
        pointing_lm, axes = (
            0.5 * (values[:, samples.antenna1] + values[:, samples.antenna2])
            for values in (samples.pointing_lm, samples.antenna_axes)
        )
        n_pointing = np.sqrt(1.0 - np.sum(pointing_lm**2, axis=-1))
        determinant = np.abs(
            axes[..., 0, 0] * axes[..., 1, 1] - axes[..., 0, 1] * axes[..., 1, 0]
        )
        tables = np.unique(samples.table_index)
        half_width = (
            gcf_xds.SUPPORT.values[tables].max()
            * (frequency / gcf_xds.TABLE_FREQUENCY.values[tables].min())
            * np.hypot(axes[..., 0, 1], axes[..., 1, 1])
        )
        # The axes of antennas without a direction are 0 or NaN.
        with np.errstate(divide="ignore", invalid="ignore"):
            half_width /= np.sqrt(determinant * n_pointing)
        w_rest = w_layer_width if np.isfinite(w_layer_width) else np.abs(w)
        of_samples = (
            np.abs(v + w * samples.phase_center_lm[:, None, 1])
            + np.abs(pointing_lm[..., 1]) * w_rest / n_pointing
            + half_width
        )
        reach = np.max(of_samples, initial=reach, where=np.isfinite(of_samples))
    m = img_xds.m.values
    # One more cell for the rounding.
    n_reach = int(np.ceil(reach * n_v * abs(m[1] - m[0]))) + 1
    # The cells beyond the edge of the grid are those at the other edge.
    is_part = 2 * n_reach + 1 < n_v
    return slice(n_v // 2 - n_reach, n_v // 2 + n_reach + 1) if is_part else slice(n_v)


class _Pixels(NamedTuple):
    """What the factors of all w layers need of the pixels of an image."""

    #: ``l**2`` and ``m**2``.
    square_l: np.ndarray
    square_m: np.ndarray
    #: The signs of an image that is not centred, ``(-1)**x``, along l and m.
    sign_l: np.ndarray
    sign_m: np.ndarray


def _pixels(img_xds):
    """The :class:`_Pixels` of an image."""
    axes = (img_xds.l.values, img_xds.m.values)
    return _Pixels(
        *(axis**2 for axis in axes),
        *(1.0 - 2.0 * ((np.arange(axis.size) - axis.size // 2) % 2) for axis in axes),
    )


def _add_images_of_layer(
    images, layer_images, pixels, w_layer, processing_function_threads
):
    """Add the ``layer_images`` of a w layer, as the FFT gives them, times their factor to the
    ``images``."""
    layer_shape, dtype = layer_images[0].shape, layer_images[0].dtype
    # The inverse FFT divides by the number of cells.
    n_cell = layer_images[0].size

    def add(rows, columns):
        in_image, in_plane, _ = rows
        factor = _factor_of_layer(pixels, in_image, w_layer, -1, dtype, n_cell)
        for image, layer_image in zip(images, layer_images, strict=True):
            for of_image, of_plane, _ in columns:
                part = layer_image[in_plane, of_plane] * factor[:, of_image]
                image[in_image, of_image] += (
                    part if np.iscomplexobj(image) else part.real
                )

    for_blocks_of_image(add, images[0].shape, layer_shape, processing_function_threads)


def _add_sum_of_layers(image, image_sum, processing_function_threads):
    """Add ``image_sum`` to an image that is no array. An array has the layers already."""
    if not isinstance(image, np.ndarray):
        for_row_blocks(
            lambda rows: add_to_image(image, rows, image_sum[rows]),
            image.shape,
            processing_function_threads,
        )


def _set_images_of_layer(
    layer_images, images, pixels, w_layer, processing_function_threads
):
    """Write the ``images``, times the factor of a w layer, into ``layer_images``, as the FFT
    takes them."""
    layer_shape, dtype = layer_images[0].shape, layer_images.dtype
    all_inside = pixels.square_l.max() + pixels.square_m.max() < 1.0

    def write(rows, columns):
        in_image, in_plane, _ = rows
        factor = _factor_of_layer(pixels, in_image, w_layer, 1, dtype)
        for layer_image, image in zip(layer_images, images, strict=True):
            for of_image, of_plane, _ in columns:
                of_pixels = factor[:, of_image]
                np.multiply(
                    image[in_image, of_image],
                    of_pixels,
                    out=layer_image[in_plane, of_plane],
                    # Pixels outside of the celestial sphere can be NaN.
                    where=True if all_inside else of_pixels != 0,
                    dtype=dtype,
                )

    for_blocks_of_image(
        write, images[0].shape, layer_shape, processing_function_threads
    )


def _factor_of_layer(pixels, rows, w_layer, sign, dtype, scale=1.0):
    """``scale n exp(sign 2 pi i w_layer (n - 1))`` of the pixels of some rows of the image,
    with the signs of an image that is not centred, and zero outside of the celestial
    sphere. It is real for ``w_layer = 0``."""
    square = pixels.square_l[rows, None] + pixels.square_m
    n = np.subtract(1.0, square)
    np.maximum(n, 0.0, out=n)
    np.sqrt(n, out=n)
    real_dtype = np.zeros(0, dtype).real.dtype
    amplitude = (n * pixels.sign_m).astype(real_dtype)
    amplitude *= scale * pixels.sign_l[rows, None]
    if w_layer == 0.0:
        return amplitude
    n += 1.0
    turns = np.divide(square, n, out=square)
    turns *= -sign * w_layer
    # Whole turns take digits from single precision.
    turns -= np.rint(turns)
    turns *= 2.0 * np.pi
    phase = turns.astype(real_dtype)
    factor = np.empty(phase.shape, dtype)
    np.multiply(np.cos(phase), amplitude, out=factor.real)
    np.multiply(np.sin(phase), amplitude, out=factor.imag)
    return factor
