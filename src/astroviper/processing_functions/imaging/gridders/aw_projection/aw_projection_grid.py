"""Gridding and degridding of visibilities with the beams of the antennas and the w term.

A visibility ``V`` of the antennas ``i`` and ``j`` is a 2 x 2 matrix over their receptors.
Its baseline ``(u, v, w)`` is in wavelengths, in the axes of the tangent point of the
image. The antennas point at ``p = (l_p, m_p, n_p)``, and ``w_layer`` is the middle of a w
layer. The phase of a source at ``(l, m, n)`` has these parts, without an approximation::

    delta_w = w - w_layer,    w_rest = delta_w / n_p,
    uv_pointing = (u, v) - w_rest (l_p, m_p)

    u l + v m + w (n - 1) =   uv_pointing . (l, m)          a place in the uv grid
                            + w_rest (cos(theta) - 1)       in the table
                            + w_layer (n - 1)               the screen of the layer
                            + w_rest - delta_w              a number

``theta`` is the angle of the source from the pointing. The gridder adds to the cell at
``uv_pointing + q``, for the correlation ``(c, d)`` of the sky::

    W F_i^H [sum_ab T_ij[ab, cd](nu, w') (P_i V P_j^H)_ab] F_j exp(2 pi i turns)
    nu = q A^-1,    w' = w_rest - q . (l_p, m_p)

- ``T`` is the table of
  :mod:`~astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term`.
  ``A`` are the derivatives of the azimuth and the elevation with ``l`` and ``m`` at the
  pointing. ``w'`` changes with ``q``, because the tangent plane has an angle to the plane
  of the offsets from the pointing.
- ``P`` takes back the correction of the data for the angle of the receptors at the phase
  centre, and ``F`` turns the sky into the receptors at the pointing
  (:func:`~astroviper.processing_functions.antenna_beams.jones_beams.receptor_rotation`).
  The angle of ``F`` is relative to the axis ``m`` of the tangent point. So Q and U have
  the same axes for all pointings.
- ``turns`` moves the beam to the pointing, the sky to the middle of the image, and the
  phase centre of the data to the tangent point.

The image of a layer, with its middle at ``(l_0, m_0)``, is::

    n exp(-2 pi i w_layer (n - 1)) sum_g grid(g) exp(-2 pi i [u_g (l - l_0) + v_g (m - m_0)])

``n`` belongs to ``(l, m)``, from the tangent point. The factor ``n`` is there because the
table holds integrals over the solid angle ``dl dm / n``. In the sum over the layers a
source has its flux times the beam of the gridder.

In the pixels, which are at whole steps from ``(l_0, m_0)``, this sum does not change if a
cell moves by the width of the grid. So a kernel that reaches beyond an edge of the grid
goes on at the other edge, and a sample can have any ``u`` and ``v``.

There are two approximations. The antennas of a baseline have their mean pointing and
their mean axes: if their pointings differ by 1 % of wavelength / diameter, this is an
error of 2e-3 of the visibility. ``F`` belongs to the pointing and not to each source: this
is an error of up to ``theta |(l_p, m_p)|`` of Q and U.

A sample with ``w < 0`` is replaced by ``V^H`` at ``-(u, v, w)`` with the antennas
exchanged. This is the same measurement, so all layers have ``w >= 0``.

The degridder is the adjoint: with the same table ``Re sum conj(V) W degrid(G)`` is
``Re sum conj(grid(V)) G``, to rounding, for all ``V`` and ``G``. This is true for the real
part only, because the replacement of ``w < 0`` is not linear for complex factors.
"""

import numpy as np
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.jones_beams import receptor_rotation


def aw_projection_grid(
    grid,
    normalization,
    visibility,
    weight,
    uvw,
    frequency,
    time_map,
    frequency_map,
    correlation_index,
    plane_correlation_index,
    antenna1,
    antenna2,
    phase_center_lm,
    pointing_lm,
    antenna_axes,
    receptor_angle,
    corrected_angle,
    circular_receptors,
    beam_model_map,
    table,
    table_index,
    table_frequency,
    table_support,
    table_step,
    mueller_element,
    w_layer,
    w_layer_width,
    w_term,
    image_center_lm,
    cell_uv,
    processing_function_threads=1,
    *,
    kernels: str | dict | None = None,
):
    """Add the visibilities of one w layer to a uv grid, with the C++ kernel.

    The parameters and the result, to rounding, are those of
    :func:`aw_projection_grid_numpy`. ``grid`` and ``table`` must be C-contiguous. The result
    does not depend on ``processing_function_threads``; a number below 1 gives one thread.

    With a ``grid`` of complex64 the kernel calculates in single precision. Each sample is
    added to the sums in its cells, and each addition rounds a sum. So the error grows with the
    number of samples in a cell. For samples with the same phase, all in the same cells, it was
    5e-7 of the largest value with 1,000 samples, 3e-6 with 10,000 and 8e-5 with 100,000. The
    gridder only makes the residual image, and its error is a part of that residual. A model
    that follows the error is corrected in the next residual update, because the prediction is
    exact. So the error does not limit the restored image. ``kernels="aw_image=gpu"`` sums in
    double precision.

    Parameters
    ----------
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Raises
    ------
    RuntimeError
        For an array with a wrong shape or dtype, and for values that the equations do not
        allow. Then no output changes.
    ValueError
        As :func:`aw_projection_grid_numpy`.
    TypeError
        For indices that are not integers.
    """
    from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_grid_cpp import (
        aw_projection_grid as _kernel,
    )

    if kernels is not None:
        from astroviper._kernels import resolve

        _kernel = resolve(kernels, "aw", "aw_projection_grid")
    _kernel(
        grid,
        normalization,
        visibility,
        weight,
        *_for_cpp(
            uvw, frequency, time_map, frequency_map, correlation_index, plane_correlation_index,
            antenna1, antenna2, phase_center_lm, pointing_lm, antenna_axes, receptor_angle,
            corrected_angle, circular_receptors, beam_model_map, table, table_index,
            table_frequency, table_support, table_step, mueller_element, w_layer, w_layer_width,
            w_term, image_center_lm, cell_uv,
        ),
        processing_function_threads,
    )  # fmt: skip


def aw_projection_degrid(
    visibility,
    grid,
    uvw,
    frequency,
    time_map,
    frequency_map,
    correlation_index,
    plane_correlation_index,
    antenna1,
    antenna2,
    phase_center_lm,
    pointing_lm,
    antenna_axes,
    receptor_angle,
    corrected_angle,
    circular_receptors,
    beam_model_map,
    table,
    table_index,
    table_frequency,
    table_support,
    table_step,
    mueller_element,
    w_layer,
    w_layer_width,
    w_term,
    image_center_lm,
    cell_uv,
    processing_function_threads=1,
    *,
    kernels: str | dict | None = None,
):
    """Add the visibilities of one w layer from a uv grid, with the C++ kernel.

    The parameters and the result, to rounding, are those of
    :func:`aw_projection_degrid_numpy`. ``visibility`` must be C-contiguous. A visibility is
    the sum of some hundred cells, so its rounding does not grow with the number of samples.
    All else is as in :func:`aw_projection_grid`.

    Parameters
    ----------
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_grid_cpp import (
        aw_projection_degrid as _kernel,
    )

    if kernels is not None:
        from astroviper._kernels import resolve

        _kernel = resolve(kernels, "aw", "aw_projection_degrid")
    _kernel(
        visibility,
        grid,
        *_for_cpp(
            uvw, frequency, time_map, frequency_map, correlation_index, plane_correlation_index,
            antenna1, antenna2, phase_center_lm, pointing_lm, antenna_axes, receptor_angle,
            corrected_angle, circular_receptors, beam_model_map, table, table_index,
            table_frequency, table_support, table_step, mueller_element, w_layer, w_layer_width,
            w_term, image_center_lm, cell_uv,
        ),
        processing_function_threads,
    )  # fmt: skip


def _for_cpp(*values):
    """The arguments that both kernels share, with the dtype and the layout that the C++
    kernel reads. The table stays as it is, because it can be too large for a copy."""
    floats, integers = np.float64, np.int64
    dtypes = [
        *[floats] * 2,  # uvw, frequency
        *[integers] * 6,  # to antenna2
        *[floats] * 5,  # to corrected_angle
        None,  # circular_receptors
        integers,  # beam_model_map
        None,  # table
        integers,  # table_index
        *[floats] * 3,  # to table_step
        integers,  # mueller_element
        *[None] * 3,  # w_layer, w_layer_width, w_term
        *[floats] * 2,  # image_center_lm, cell_uv
    ]
    # "same_kind" refuses an index that is not an integer.
    return [
        value
        if dtype is None
        else np.asarray(value).astype(dtype, order="C", casting="same_kind", copy=False)
        for value, dtype in zip(values, dtypes, strict=True)
    ]


def aw_projection_grid_numpy(
    grid,
    normalization,
    visibility,
    weight,
    uvw,
    frequency,
    time_map,
    frequency_map,
    correlation_index,
    plane_correlation_index,
    antenna1,
    antenna2,
    phase_center_lm,
    pointing_lm,
    antenna_axes,
    receptor_angle,
    corrected_angle,
    circular_receptors,
    beam_model_map,
    table,
    table_index,
    table_frequency,
    table_support,
    table_step,
    mueller_element,
    w_layer,
    w_layer_width,
    w_term,
    image_center_lm,
    cell_uv,
):
    """Add the visibilities of one w layer to a uv grid, by the equations of the module.

    Parameters
    ----------
    grid : numpy.ndarray, [n_time_image, n_frequency_image, n_polarization, n_u, n_v]
        complex64 or complex128. Changed in place. The cell ``(n_u // 2, n_v // 2)`` is at
        ``u = v = 0``.
    normalization : numpy.ndarray, [n_time_image, n_frequency_image, n_polarization]
        float64. Changed in place: the weights of the samples are added.
    visibility : numpy.ndarray, [n_time, n_baseline, n_frequency, n_correlation], Jy
        A sample with a value that is not finite is left out.
    weight : numpy.ndarray, [n_time, n_baseline, n_frequency, n_correlation]
        Imaging weights. The correlations of a sample have the same weight; the first one
        is taken. A sample is left out if one of them is 0 or not finite.
    uvw : numpy.ndarray, [n_time, n_baseline, 3], m
        Role ``uvw`` of a data group with one tangent point for all pointings
        (:func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_tangent_plane_data_group`),
        or the stored baselines if the phase centre is the tangent point. A sample with a
        value that is not finite is left out.
    frequency : numpy.ndarray, [n_frequency], Hz
    time_map, frequency_map : numpy.ndarray, [n_time] and [n_frequency] int
        Plane of the grid for each time and channel of the data.
    correlation_index, plane_correlation_index : numpy.ndarray of int
        Number (0 to 3) in ``RR, RL, LR, LL`` or ``XX, XY, YX, YY`` of each correlation of
        the data, ``[n_correlation]``, and of the grid, ``[n_polarization]``.
    antenna1, antenna2 : numpy.ndarray, [n_baseline] int
    phase_center_lm : numpy.ndarray, [n_time, 2]
        This argument and the next six are the variables of ``tangent_plane_geometry_xds``
        (:func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_tangent_plane_geometry`).
        An antenna without data can have no direction: ``NaN`` in this and the next three.
        Its samples are left out.
    pointing_lm : numpy.ndarray, [n_time, n_antenna, 2]
    antenna_axes : numpy.ndarray, [n_time, n_antenna, 2, 2]
    receptor_angle, corrected_angle : numpy.ndarray, [n_time, n_antenna], rad
    circular_receptors : bool
    beam_model_map : numpy.ndarray, [n_antenna] int
    table : numpy.ndarray, [n_table, n_w, n_x, n_y, n_element]
        This argument and the next five are the variables of
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term.make_aw_term`.
    table_index : numpy.ndarray, [n_time | 1, n_frequency_image, n_model, n_model] int
    table_frequency : numpy.ndarray, [n_table], Hz
    table_support : numpy.ndarray, [n_table, n_w], wavelengths
    table_step : numpy.ndarray, [n_table, 3], wavelengths
    mueller_element : numpy.ndarray, [n_element] int
        Empty for the table of a round beam.
    w_layer, w_layer_width : float, wavelengths
        Middle and width of the w layer. Samples of other layers are left out. Without the
        w term an infinite width takes all samples.
    w_term : bool
        ``False`` leaves out the w term about the pointing: ``w' = 0`` in the table.
    image_center_lm : numpy.ndarray, [2]
        ``(l, m)`` of the pixel ``(n_l // 2, n_m // 2)`` of the image.
    cell_uv : numpy.ndarray, [2], wavelengths
        Steps of the grid, ``-1 / (n_u * step of l)`` and ``-1 / (n_v * step of m)``.

    Raises
    ------
    ValueError
        If the table is wider than the grid, or ends before the largest ``w'`` of the layer.
        Then no output changes.

    Notes
    -----
    XX and YY alone cannot be turned from one pair of axes to another. With the table of a
    round beam they stay as they are.
    """
    samples = _samples_of_layer(
        grid.shape[-2:], uvw, frequency, frequency_map, correlation_index, antenna1, antenna2,
        phase_center_lm, pointing_lm, antenna_axes, receptor_angle, corrected_angle,
        circular_receptors, beam_model_map, table, table_index, table_frequency, table_support,
        table_step, mueller_element, w_layer, w_layer_width, w_term, image_center_lm, cell_uv,
    )  # fmt: skip
    for sample, exchanged, cells, kernel, corrected, receptors in samples:
        i_time, _, i_frequency = sample
        weights = weight[sample]
        usable = np.isfinite(weights) & (weights != 0) & np.isfinite(visibility[sample])
        if not usable.all():
            continue
        data = np.zeros(4, dtype=np.complex128)
        data[correlation_index] = visibility[sample]
        data = data.reshape(2, 2)
        if exchanged:
            data = data.conj().T
        data = corrected[0] @ data @ corrected[1].conj().T
        sky = np.einsum("uvabcd,ab->uvcd", kernel, data)
        sky = (receptors[0].conj().T @ sky @ receptors[1]).reshape(*sky.shape[:2], 4)
        plane = (time_map[i_time], frequency_map[i_frequency])
        grid[plane][(slice(None), *cells)] += weights[0] * np.moveaxis(
            sky[..., plane_correlation_index], -1, 0
        )
        normalization[plane] += weights[0]


def aw_projection_degrid_numpy(
    visibility,
    grid,
    uvw,
    frequency,
    time_map,
    frequency_map,
    correlation_index,
    plane_correlation_index,
    antenna1,
    antenna2,
    phase_center_lm,
    pointing_lm,
    antenna_axes,
    receptor_angle,
    corrected_angle,
    circular_receptors,
    beam_model_map,
    table,
    table_index,
    table_frequency,
    table_support,
    table_step,
    mueller_element,
    w_layer,
    w_layer_width,
    w_term,
    image_center_lm,
    cell_uv,
):
    """Add the visibilities of one w layer from a uv grid: the adjoint of the gridder.

    Parameters
    ----------
    visibility : numpy.ndarray, [n_time, n_baseline, n_frequency, n_correlation], Jy
        complex64 or complex128. Changed in place: the samples of the layer are added.
    grid : numpy.ndarray, [n_time_image, n_frequency_image, n_polarization, n_u, n_v]
        ``sum n B exp(2 pi i [u_g (l - l_0) + v_g (m - m_0) + w_layer (n - 1)])`` over the
        pixels of the model, with the flux ``B`` in the correlations of the grid.

    Notes
    -----
    The other arguments and the errors are those of :func:`aw_projection_grid_numpy`.
    """
    samples = _samples_of_layer(
        grid.shape[-2:], uvw, frequency, frequency_map, correlation_index, antenna1, antenna2,
        phase_center_lm, pointing_lm, antenna_axes, receptor_angle, corrected_angle,
        circular_receptors, beam_model_map, table, table_index, table_frequency, table_support,
        table_step, mueller_element, w_layer, w_layer_width, w_term, image_center_lm, cell_uv,
    )  # fmt: skip
    for sample, exchanged, cells, kernel, corrected, receptors in samples:
        i_time, _, i_frequency = sample
        plane = (time_map[i_time], frequency_map[i_frequency])
        sky = np.zeros((*kernel.shape[:2], 4), dtype=np.complex128)
        sky[..., plane_correlation_index] = np.moveaxis(
            grid[plane][(slice(None), *cells)], 0, -1
        )
        sky = receptors[0] @ sky.reshape(*sky.shape[:2], 2, 2) @ receptors[1].conj().T
        data = np.einsum("uvabcd,uvcd->ab", kernel.conj(), sky)
        data = corrected[0].conj().T @ data @ corrected[1]
        if exchanged:
            data = data.conj().T
        visibility[sample] += data.ravel()[correlation_index]


def _samples_of_layer(
    n_cells,
    uvw,
    frequency,
    frequency_map,
    correlation_index,
    antenna1,
    antenna2,
    phase_center_lm,
    pointing_lm,
    antenna_axes,
    receptor_angle,
    corrected_angle,
    circular_receptors,
    beam_model_map,
    table,
    table_index,
    table_frequency,
    table_support,
    table_step,
    mueller_element,
    w_layer,
    w_layer_width,
    w_term,
    image_center_lm,
    cell_uv,
):
    """What the gridder and the degridder have in common, for each sample of a w layer.

    Yields the index of the sample (time, baseline, channel), whether its antennas are
    exchanged, the indices of its cells, ``[n_u, n_v, a, b, c, d]`` the kernel with its
    phase, and for both antennas ``[2, 2, 2]`` the matrices ``P`` and ``F``.
    """
    _check_table(
        n_cells, frequency, frequency_map, pointing_lm, table_index, table_frequency,
        table_support, table_step, w_layer, w_layer_width, w_term, cell_uv,
    )  # fmt: skip
    n_cells, cell_uv = np.array(n_cells), np.asarray(cell_uv)
    basis = ("R", "L") if circular_receptors else ("X", "Y")
    turns_data = (
        circular_receptors or len(correlation_index) == 4 or mueller_element.size
    )
    for sample in np.ndindex(*uvw.shape[:2], len(frequency)):
        i_time, i_baseline, i_frequency = sample
        uvw_sample = uvw[i_time, i_baseline] * frequency[i_frequency] / SPEED_OF_LIGHT
        antennas = [antenna1[i_baseline], antenna2[i_baseline]]
        of_antennas = (pointing_lm, antenna_axes, receptor_angle, corrected_angle)
        values = [uvw_sample, *(x[i_time, antennas] for x in of_antennas)]
        if not all(np.isfinite(x).all() for x in values):
            continue
        exchanged = uvw_sample[2] < 0.0
        if exchanged:
            uvw_sample, antennas = -uvw_sample, antennas[::-1]
        # From the role uvw to the axes of the tangent point.
        center = phase_center_lm[i_time]
        n_center = np.sqrt(1.0 - center @ center)
        uv = uvw_sample[:2] + uvw_sample[2] * center
        w = uvw_sample[2] * n_center
        if np.floor(w / w_layer_width) != np.floor(w_layer / w_layer_width):
            continue

        pointing = pointing_lm[i_time, antennas].mean(axis=0)
        n_pointing = np.sqrt(1.0 - pointing @ pointing)
        axes = antenna_axes[i_time, antennas].mean(axis=0)
        # The mean of axes that are turned against each other is too short. The
        # determinant of the axes at one pointing is 1 / n. So a factor on all axes has no
        # effect: the beams are at the directions of the catalogue, not at those that a
        # moving array sees, and the weight matrix takes them there, too.
        axes /= np.sqrt(abs(np.linalg.det(axes)) * n_pointing)
        delta_w = w - w_layer
        w_rest = delta_w / n_pointing
        uv_pointing = uv - w_rest * pointing

        # The table has w' >= 0. The other half is in the table of the exchanged models.
        other_half = w_term and w_rest < 0.0
        i_model, j_model = beam_model_map[antennas]
        if other_half:
            i_model, j_model = j_model, i_model
        index_time = i_time if len(table_index) > 1 else 0
        i_table = table_index[index_time, frequency_map[i_frequency], i_model, j_model]
        # The beam is wider at lower frequencies.
        ratio = table_frequency[i_table] / frequency[i_frequency]
        w_position = 0.0
        if w_term:
            w_position = abs(w_rest) * ratio**2 / table_step[i_table, 2]
        w_nodes, _ = _nodes(w_position, table.shape[1])
        support = table_support[i_table, w_nodes].max()

        # A circle in the table is an ellipse in the grid, with these half widths in cells.
        half_width = support / ratio * np.linalg.norm(axes, axis=0) / np.abs(cell_uv)
        middle = (uv_pointing / cell_uv + n_cells // 2) % n_cells
        # Numbers of cells. They go on beyond the edges of the grid.
        along_u, along_v = (
            np.arange(np.ceil(i - half), np.floor(i + half) + 1)
            for i, half in zip(middle, half_width, strict=True)
        )
        cells = np.stack(np.meshgrid(along_u, along_v, indexing="ij"), axis=-1)
        offset = (cells - middle) * cell_uv
        cells = np.moveaxis(cells.astype(int) % n_cells, -1, 0)
        nu = offset @ np.linalg.inv(axes) * ratio
        inside = np.linalg.norm(nu, axis=-1) <= support
        # Over the cells w' changes a little: to first order in the same interval.
        w_fraction = np.full(inside.shape, w_position - w_nodes[0])
        if w_term:
            w_change = offset @ pointing * ratio**2 / table_step[i_table, 2]
            w_fraction += w_change if other_half else -w_change
        kernel = _look_up(
            table[i_table],
            table_step[i_table],
            w_nodes,
            w_fraction,
            -nu if other_half else nu,
            mueller_element,
        )
        if other_half:
            kernel = kernel.conj().transpose(0, 1, 3, 2, 5, 4)
        turns = (
            offset @ (pointing - image_center_lm)
            - uv_pointing @ image_center_lm
            + uvw_sample[:2] @ center
            + uvw_sample[2] * (1.0 - n_center)
            - w_rest
            + delta_w
        )
        cell_area = abs(cell_uv[0] * cell_uv[1])
        phase = cell_area * ratio**2 * inside * np.exp(2j * np.pi * turns)
        kernel *= phase[..., None, None, None, None]

        corrected = receptors = np.stack([np.eye(2), np.eye(2)])
        if turns_data:
            corrected = receptor_rotation(corrected_angle[i_time, antennas], basis)
            receptors = receptor_rotation(receptor_angle[i_time, antennas], basis)
        yield sample, exchanged, cells, kernel, corrected, receptors


def _check_table(
    n_cells,
    frequency,
    frequency_map,
    pointing_lm,
    table_index,
    table_frequency,
    table_support,
    table_step,
    w_layer,
    w_layer_width,
    w_term,
    cell_uv,
):
    """Refuse a table that is wider than the grid, or that ends before the largest ``w'`` of
    the samples of the w layer."""
    n_pointing = np.sqrt(1.0 - np.sum(pointing_lm**2, axis=-1))
    n_pointing = np.min(n_pointing, initial=1.0, where=np.isfinite(n_pointing))
    tables = table_index[:, frequency_map]
    used = tables >= 0
    ratio = table_frequency[tables] / frequency[:, None, None]
    # An ellipse of the grid is longer than the circle in the table by 1 / n.
    support = np.max(table_support.max(axis=1)[tables] / ratio, where=used, initial=0.0)
    width = np.floor(2.0 * support / n_pointing / np.abs(cell_uv)) + 1.0
    if (width > n_cells).any():
        raise ValueError(
            f"The table needs up to {width[0]:.0f} x {width[1]:.0f} cells of the uv grid, "
            f"which has only {n_cells[0]} x {n_cells[1]}."
        )
    if w_term:
        in_layer = w_layer % w_layer_width
        largest_w = max(in_layer, w_layer_width - in_layer) / n_pointing
        ends = (table_support.shape[1] - 1) * table_step[tables, 2] / ratio**2
        end = np.min(ends, where=used, initial=np.inf)
        # make_aw_term makes the layers 1e-9 wider than the data.
        if largest_w > end * (1.0 + 1e-6):
            raise ValueError(
                f"The w layer needs w' up to {largest_w:.6g} wavelengths, and the table "
                f"ends at {end:.6g}."
            )


def _nodes(position, n):
    """The two samples of an axis with ``n`` samples around ``position``, and the weight of
    the second one in a linear interpolation."""
    lower = np.clip(np.floor(position).astype(int), 0, max(n - 2, 0))
    return np.stack([lower, np.minimum(lower + 1, n - 1)]), position - lower


def _look_up(table, step, w_nodes, w_fraction, nu, mueller_element):
    """``[n_u, n_v, a, b, c, d]``: the table ``[n_w, n_x, n_y, n_element]`` of a pair of
    beam models, interpolated linearly to ``nu [n_u, n_v, 2]``, and to ``w_fraction [n_u,
    n_v]`` between the two ``w_nodes``."""
    _, n_x, n_y, _ = table.shape
    if mueller_element.size:
        x_nodes, x_fraction = _nodes(nu[..., 0] / step[0] + n_x // 2, n_x)
        y_nodes, y_fraction = _nodes(nu[..., 1] / step[1] + n_y // 2, n_y)
    else:
        x_nodes, x_fraction = _nodes(np.linalg.norm(nu, axis=-1) / step[0], n_x)
        y_nodes, y_fraction = _nodes(np.zeros(nu.shape[:2]), n_y)
    values = 0.0
    for i_w, i_x, i_y in np.ndindex(2, 2, 2):
        weight = (
            (w_fraction if i_w else 1.0 - w_fraction)
            * (x_fraction if i_x else 1.0 - x_fraction)
            * (y_fraction if i_y else 1.0 - y_fraction)
        )
        values += weight[..., None] * table[w_nodes[i_w], x_nodes[i_x], y_nodes[i_y]]
    kernel = np.zeros((*nu.shape[:2], 16), dtype=np.complex128)
    kernel[..., mueller_element if mueller_element.size else [0, 5, 10, 15]] = values
    return kernel.reshape(*nu.shape[:2], 2, 2, 2, 2)
