"""The images and the visibilities of the gridders with the beams of the antennas.

:class:`~astroviper.processing_functions.imaging.gridders.aw_projection.gridder_aw_projection.GridderAWProjection`
and
:class:`~astroviper.processing_functions.imaging.gridders.a_projection.gridder_a_projection.GridderAProjection`
share these functions. The kernels of
:mod:`~astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_grid`
take the visibilities of one w layer to a uv grid and back. Here are the layers, the FFTs
and the factor ``n exp(-2 pi i w_layer (n - 1))`` of the image of a layer. This image stays
complex until it has the factor, also for RR, LL, XX and YY. There is no correction for a
gridding kernel, because the beam is the kernel.

The uv grid is wide enough that no copy of a beam reaches the image
(:func:`~astroviper.processing_functions.imaging.utils.fft_sizing.beam_grid_size`), so
``fft_padding`` is not used. The beams are smaller at a higher frequency. So a pointing can
have a beam that reaches the image in one channel only. In the other channels its
visibilities are not gridded, but their weights count in the normalization, as in
:func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_weight_sums`.
The imager of a mosaic takes these weights away before
(:func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`).

The table for predictions can have several frequencies for a channel of the image. Each
channel of the data then takes the nearest, from the same uv planes.
"""

from itertools import batched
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
from astroviper.processing_functions.imaging.utils.plane_mapping import (
    checked_plane_maps,
)
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks
from astroviper.utils.polarization_labels import polarization_index

# Memory (bytes) for the uv planes of one call of a kernel with Jones matrices. A call reads
# the table once for all its planes, so two planes in one call take half of the time of two
# calls. Two planes of the VLASS fit, with 11664 x 11520 cells in single precision.
_UV_PLANES_BYTES = int(2.5 * 2**30)


def add_aw_projection_image(
    ms_xds,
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
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Add the image of the visibilities to ``grid``.

    The body of :meth:`Gridder.grid` for the gridders with the beams of the antennas, with
    the parameters of that method.
    """
    from astroviper.processing_functions.imaging.normalization.fourier_transform import (
        ifft_uv_to_lm,
        remove_padding,
    )

    if kernels is not None:
        from astroviper._kernels import resolve

        ifft_uv_to_lm = resolve(kernels, "fft", "ifft_uv_to_lm")
    _check_products(ms_xds, gcf_xds)
    ms_data_group_in = ms_xds.attrs["data_groups"][ms_data_group_in_name]
    time_map, frequency_map, polarization_map = checked_plane_maps(
        ms_xds, grid.shape[:3], time_map, frequency_map, polarization_map
    )
    visibility = ms_xds[ms_data_group_in["correlated_data"]].values
    is_used = np.isfinite(weights) & (weights != 0) & np.isfinite(visibility)
    correlation_index = polarization_index(ms_xds.polarization.values)

    for part in _parts_of_data(
        ms_xds,
        img_xds,
        gcf_xds,
        ms_data_group_in,
        time_map,
        frequency_map,
        is_used.all(axis=-1),
    ):
        for data in part.of_tables:
            sum_of_weights = weights[:, :, data.channels][data.samples].sum(
                axis=0, dtype=np.float64
            )
            for correlation, image_plane in enumerate(polarization_map):
                normalization[(*part.plane, image_plane)] += sum_of_weights[correlation]
        uv_planes = _allocate_uv_planes(part, gcf_xds, len(polarization_map), grid)
        for correlations in batched(range(len(polarization_map)), len(uv_planes)):
            correlations = list(correlations)
            uv = uv_planes[: len(correlations)]
            for w_layer in part.w_layers:
                uv[...] = 0
                for data in part.of_tables:
                    aw_projection_grid(
                        uv[None, None],
                        np.zeros((1, 1, len(uv))),
                        visibility[:, :, data.channels],
                        weights[:, :, data.channels],
                        plane_correlation_index=correlation_index[correlations],
                        w_layer=w_layer,
                        processing_function_threads=processing_function_threads,
                        **data.arguments,
                    )
                images = [
                    remove_padding(
                        ifft_uv_to_lm(
                            uv_plane,
                            processing_function_threads=processing_function_threads,
                            fft_backend=fft_backend,
                            overwrite_input=True,
                        ),
                        grid.shape[3:],
                    )
                    for uv_plane in uv
                ]
                _add_images_of_layer(
                    grid[part.plane],
                    polarization_map[correlations],
                    images,
                    # The inverse FFT divides by the number of cells.
                    uv[0].size,
                    img_xds,
                    w_layer,
                    processing_function_threads,
                )


def predict_aw_projection_visibilities(
    ms_xds,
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
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Predict the visibilities of the images ``grid``.

    The body of :meth:`Gridder.degrid` for the gridders with the beams of the antennas, with
    the parameters of that method. ``grid`` can have all four correlations if the data have
    two: the beams of the antennas take Q and U into RR and LL.
    """
    from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform import (
        model_visibilities,
    )
    from astroviper.processing_functions.imaging.normalization.fourier_transform import (
        fft_lm_to_uv,
        remove_padding,
    )
    from astroviper.utils.data_group_tools import create_data_groups_in_and_out

    if kernels is not None:
        from astroviper._kernels import resolve

        fft_lm_to_uv = resolve(kernels, "fft", "fft_lm_to_uv")
    _check_products(ms_xds, gcf_xds)
    if ms_data_group_out_modified is None:
        ms_data_group_out_modified = {"correlated_data": "VISIBILITY_MODEL"}
    ms_data_group_in, ms_data_group_out = create_data_groups_in_and_out(
        ms_xds,
        data_group_in_name=ms_data_group_in_name,
        data_group_out_name=ms_data_group_out_name,
        data_group_out_modified=dict(ms_data_group_out_modified),
        overwrite=overwrite,
    )
    time_map, frequency_map, polarization_map = checked_plane_maps(
        ms_xds, grid.shape[:3], time_map, frequency_map, polarization_map
    )
    plane_correlation_index = _correlations_of_model(
        ms_xds, grid.shape[2], polarization_map
    )
    output_visibilities = model_visibilities(
        ms_xds,
        ms_data_group_in,
        ms_data_group_out,
        ms_data_group_out_name,
        description=description,
    ).values

    for part in _parts_of_data(
        ms_xds, img_xds, gcf_xds, ms_data_group_in, time_map, frequency_map
    ):
        predicted = [
            np.zeros((*data.samples.shape, len(polarization_map)), complex)
            for data in part.of_tables
        ]
        uv_planes = _allocate_uv_planes(part, gcf_xds, grid.shape[2], grid)
        # A model without linear polarization has planes that add nothing.
        with_flux = [i for i in range(grid.shape[2]) if grid[(*part.plane, i)].any()]
        for planes in batched(with_flux, len(uv_planes)):
            planes = list(planes)
            uv = uv_planes[: len(planes)]
            for w_layer in part.w_layers:
                uv[...] = 0
                _set_images_of_layer(
                    remove_padding(uv, grid.shape[3:]),
                    grid[part.plane],
                    planes,
                    img_xds,
                    w_layer,
                    processing_function_threads,
                )
                for uv_plane in uv:
                    transformed = fft_lm_to_uv(
                        uv_plane,
                        processing_function_threads=processing_function_threads,
                        fft_backend=fft_backend,
                        complex_dtype=uv.dtype,
                        overwrite_input=True,
                    )
                    # The result can be in the memory of the plane, as with scipy.fft. To
                    # assign it to itself takes the memory of one more plane, and time.
                    if not np.may_share_memory(transformed, uv_plane):
                        uv_plane[...] = transformed
                for data, of_table in zip(part.of_tables, predicted, strict=True):
                    aw_projection_degrid(
                        of_table,
                        uv[None, None],
                        plane_correlation_index=plane_correlation_index[planes],
                        w_layer=w_layer,
                        processing_function_threads=processing_function_threads,
                        **data.arguments,
                    )
        for data, of_table in zip(part.of_tables, predicted, strict=True):
            values = output_visibilities[:, :, data.channels]
            values[data.samples] = of_table[data.samples]
            output_visibilities[:, :, data.channels] = values


def aw_projection_bytes(
    img_xds,
    pointing_lm,
    packed_beam_models,
    n_polarization,
    complex_dtype,
    n_element=0,
    tolerance=TABLE_TOLERANCE,
    beam_radius=None,
    processing_function_threads=1,
):
    """Largest memory of a gridder with the beams of the antennas, beside the images and the
    data. An application needs it before it reads the data, for the number of its tasks.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image, or a window of it. Its pixels are used, and its lowest frequency, where the
        beams are widest.
    pointing_lm : numpy.ndarray, [..., 2]
        Direction cosines ``(l, m)`` in which the antennas point.
    packed_beam_models : list of dict
        With one channel, at the lowest frequency of the image.
    n_polarization : int
        Number of the polarization planes of the image.
    complex_dtype : numpy.dtype
        Of the images, as in the imager.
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
    uv_planes : int
        Bytes, once for any number of channels.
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
    dtype = np.result_type(complex_dtype, np.complex64)
    n_plane = _planes_in_one_call(n_uv, dtype, n_element, n_polarization)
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
    return n_plane * int(np.prod(n_uv)) * dtype.itemsize, table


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


class _DataOfTable(NamedTuple):
    """The data of a part whose beams come from the tables at one frequency."""

    #: The channels of the data.
    channels: slice | np.ndarray
    #: ``[n_time, n_baseline, n_channel]`` bool, the visibilities to image or to predict.
    #: The kernels take those with a beam that reaches the image.
    samples: np.ndarray
    #: What both kernels take, apart from the correlations of the planes and ``w_layer``.
    arguments: dict


class _Part(NamedTuple):
    """The data that belong to one time and frequency plane of the image."""

    #: Time and frequency plane of the image.
    plane: tuple[int, int]
    #: Size of the uv grid.
    n_uv: tuple[int, int]
    #: The middle of each w layer that the kernels have to take, wavelengths.
    w_layers: np.ndarray
    of_tables: list[_DataOfTable]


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
    """Yield the data of each time and frequency plane of the image, as :class:`_Part`.

    ``is_used``, ``[n_time, n_baseline, n_frequency]`` bool, is ``False`` for visibilities to
    leave out. Those whose baseline is not finite, or with an antenna without a direction,
    are always left out.
    """
    geometry = ms_xds["tangent_plane_geometry_xds"]
    antenna1, antenna2 = baseline_antennas(ms_xds)
    uvw = ms_xds[ms_data_group_in["uvw"]].values
    frequency = ms_xds.frequency.values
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
    axes = [img_xds.l.values, img_xds.m.values]
    arguments = {
        # Each call of a kernel has one time and one frequency plane.
        "time_map": np.zeros(time_map.size, np.int64),
        "correlation_index": polarization_index(ms_xds.polarization.values),
        "antenna1": antenna1,
        "antenna2": antenna2,
        "phase_center_lm": phase_center_lm,
        # The kernels refuse NaN, also for an antenna that no visibility has.
        **{name.lower(): np.nan_to_num(values) for name, values in of_antennas.items()},
        "circular_receptors": geometry.attrs["circular_receptors"],
        "beam_model_map": geometry.BEAM_MODEL_MAP.values,
        "table": gcf_xds.A_TERM.values,
        "table_frequency": gcf_xds.TABLE_FREQUENCY.values,
        "table_support": gcf_xds.SUPPORT.values,
        "table_step": gcf_xds.TABLE_STEP.values,
        "mueller_element": gcf_xds.MUELLER_ELEMENT.values,
        "w_layer_width": w_layer_width,
        "w_term": has_w_term,
        "image_center_lm": np.array([axis[len(axis) // 2] for axis in axes]),
    }
    table_frequency = gcf_xds.frequency.values
    # The number of the frequency from which a channel of the data takes its table.
    table_of_channel = nearest_table(
        table_frequency, gcf_xds.IMAGE_CHANNEL.values, frequency, frequency_map
    )
    # The beam gets wider with the wavelength.
    beam_radius = gcf_xds.BEAM_RADIUS.values[table_of_channel]
    beam_radius = beam_radius * table_frequency[table_of_channel] / frequency
    for plane in np.ndindex(time_map.max() + 1, frequency_map.max() + 1):
        channels = np.flatnonzero(frequency_map == plane[1])
        if not channels.size:
            continue
        radius = beam_radius[channels].max()
        samples = is_used[:, :, channels] & (time_map == plane[0])[:, None, None]
        reaches_image = beam_reaches_image(img_xds, pointing_lm, radius)
        is_gridded = samples & reaches_image[..., None]
        has_data = is_gridded.any(axis=-1)
        n_uv = beam_grid_size(img_xds, pointing_lm[has_data], radius)
        # In the order of the kernels, which decide in this way on the layer of a visibility.
        w = np.abs(uvw[..., 2:] * frequency[channels] / SPEED_OF_LIGHT)
        w *= n_center[:, None, None]
        layer = np.unique(np.floor(w[is_gridded] / w_layer_width))
        of_plane = {
            **arguments,
            "uvw": np.where(has_data[..., None], uvw, np.nan),
            "cell_uv": np.array(
                [
                    -1.0 / (n * (axis[1] - axis[0]))
                    for n, axis in zip(n_uv, axes, strict=True)
                ]
            ),
        }
        of_tables = []
        for i_table in np.unique(table_of_channel[channels]):
            numbers = np.flatnonzero(table_of_channel[channels] == i_table)
            of_table = {
                "frequency": frequency[channels[numbers]],
                "frequency_map": np.zeros(numbers.size, np.int64),
                "table_index": gcf_xds.TABLE_INDEX.values[:, [i_table]],
            }
            of_tables.append(
                _DataOfTable(
                    _as_slice(channels[numbers]),
                    samples[:, :, _as_slice(numbers)],
                    of_plane | of_table,
                )
            )
        yield _Part(
            plane,
            n_uv,
            (layer + 0.5) * w_layer_width if has_w_term else layer,
            of_tables,
        )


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


def _allocate_uv_planes(part, gcf_xds, n_polarization, grid):
    """``[n_plane, n_u, n_v]``, the uv planes of one call of a kernel, in the precision of
    ``grid``."""
    dtype = np.result_type(grid.dtype, np.complex64)
    n_plane = _planes_in_one_call(
        part.n_uv, dtype, gcf_xds.sizes["mueller_element"], n_polarization
    )
    return np.empty((n_plane, *part.n_uv), dtype)


def _planes_in_one_call(n_uv, dtype, n_element, n_polarization):
    """One plane for a round beam, and those that fit into the memory for Jones matrices. The
    images do not depend on the number."""
    if not n_element:
        return 1
    n_plane = _UV_PLANES_BYTES // (int(np.prod(n_uv)) * dtype.itemsize)
    return min(max(1, n_plane), n_polarization)


def _add_images_of_layer(
    grid, planes, images, scale, img_xds, w_layer, processing_function_threads
):
    """Add the ``images`` of a w layer, times their factor and ``scale``, to the ``planes``
    of ``grid``."""

    def add(rows):
        factor = scale * _factor_of_layer(img_xds, rows, w_layer, -1, images[0].dtype)
        for plane, image in zip(planes, images, strict=True):
            part = image[rows] * factor
            grid[plane, rows] += part if np.iscomplexobj(grid) else part.real

    for_row_blocks(add, grid.shape[-2:], processing_function_threads)


def _set_images_of_layer(
    images, grid, planes, img_xds, w_layer, processing_function_threads
):
    """Write the ``planes`` of ``grid``, times the factor of a w layer, into ``images``."""

    def write(rows):
        factor = _factor_of_layer(img_xds, rows, w_layer, 1, images.dtype)
        for image, plane in zip(images, planes, strict=True):
            np.multiply(
                grid[plane, rows],
                factor,
                out=image[rows],
                where=factor != 0,
                dtype=images.dtype,
            )

    for_row_blocks(write, grid.shape[-2:], processing_function_threads)


def _factor_of_layer(img_xds, rows, w_layer, sign, dtype):
    """``n exp(sign 2 pi i w_layer (n - 1))`` of the pixels of some rows of the image, zero
    outside of the celestial sphere. It is real for ``w_layer = 0``."""
    square = img_xds.l.values[rows, None] ** 2 + img_xds.m.values**2
    n = np.sqrt(np.maximum(1.0 - square, 0.0))
    real_dtype = np.zeros(0, dtype).real.dtype
    if w_layer == 0.0:
        return n.astype(real_dtype)
    turns = -w_layer * square / (1.0 + n)
    # Whole turns take digits from single precision.
    turns -= np.rint(turns)
    phase = (sign * 2.0 * np.pi * turns).astype(real_dtype)
    factor = np.empty(n.shape, dtype)
    factor.real, factor.imag = n * np.cos(phase), n * np.sin(phase)
    return factor
