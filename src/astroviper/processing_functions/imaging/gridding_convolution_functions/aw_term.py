"""The beams of the antennas and the w term as one gridding convolution function.

A gridder that takes its kernel from this table gives each visibility the beam of its two
antennas while it grids it. So data of many pointings go into one image. The table of the
beam models ``i`` and ``j`` holds::

    T_ij[ab, cd](nu, w') = int conj(J_i,ac(x)) J_j,bd(x) cut(|x|)
                               exp(2 pi i [nu x - w' (cos(theta) - 1)]) dOmega

- ``x`` is the offset from the pointing along azimuth and elevation, in direction cosines,
  and ``theta`` the angle from the pointing. The integral is over the solid angle,
  ``dOmega = dx / cos(theta)``. ``nu`` is a place in the uv plane along the axes of ``x``,
  in wavelengths.
- ``J`` is the Jones matrix of a beam model between its receptors. ``a`` and ``b`` are the
  receptors of the data, ``c`` and ``d`` those of the sky.
- ``w'`` is the w coordinate that is left when the pointing and the middle of the w layer
  are taken out. The table holds ``w' >= 0``. The other half is
  ``T_ij[ab, cd](nu, w') = conj(T_ji[ba, dc](-nu, -w'))``.
- ``cut`` lets the beam end at ``beam_radius``, because the FFT repeats it with the width
  of the uv grid as period. For an image this is no error: the weight matrix has the same
  beam. But predicted visibilities miss what the antennas see beyond it, about 4e-3 of the
  rms for sources all over a mosaic and a tolerance of 1e-3. A table for predictions has a
  larger radius (:func:`radius_for_predictions`).

A beam that ends with an edge has a transform without an end: the visibilities of a source
at the edge. A gridder gets beams that go on there
(:func:`~astroviper.processing_functions.visibility_prediction.antenna_response.antenna_response_without_ends`),
as the weight matrix has them. For predictions the table gets too large, and is refused.

A gridder that needs no more than a weight for each pointing takes the round beam of the
array (:mod:`~astroviper.processing_functions.antenna_beams.round_beam`) in place of the
product of the Jones matrices: one number for all correlations, which depends on the
length of ``nu`` only.

One table serves all pointings, parallactic angles and grids, because its steps and its
support are in wavelengths. For data at a frequency ``f`` beside the frequency ``f_t`` of
the table, ``T_f(nu, w') = q**2 T(q nu, q**2 w')`` with ``q = f_t / f``: the beam gets
wider with the wavelength. Measured beams also change in other ways, for the VLA by 1e-4 to
2e-4 of the rms in 1 MHz. In an image this is no error, because the weight matrix has the
beams of the table (:func:`beam_models_of_table`). Predictions have more tables where the
channels of the data need them (:func:`groups_of_tables`).

The gridders interpolate linearly along ``nu`` and ``w'``. On average this multiplies the
beam with ``sinc**2`` of the offset in units of 1 / step, along each axis. The table holds
the transform of the beam divided by this factor. What remains is an error with the rms
``1.5 (step * offset)**2``, which sets the steps.
"""

from collections.abc import Mapping
from functools import lru_cache
from itertools import batched

import numpy as np
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions import fft
from astroviper.processing_functions.antenna_beams.jones_beams import (
    aperture_diameters,
    join_packed_models,
    mueller_elements,
    packed_model_at_channels,
)
from astroviper.processing_functions.antenna_beams.jones_beams_cpp import (
    sample_jones_cpp,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.utils.fft_sizing import (
    beam_grid_size,
    next_fft_friendly_size,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.utils.param_docs import shares_param_docs
from astroviper.utils.value_checks import require_shape

# Radius of the products of two beams for a tolerance of 1e-3, in wavelength / diameter,
# and its change with the tolerance: 4.4 for 1e-4. A smaller radius makes the support of
# the table wider, a larger one the grid. In between, the number of cells for each
# visibility has its minimum.
_PRODUCT_RADIUS = 3.0
_PRODUCT_RADIUS_POWER = -1.0 / 6.0
# Part of the radius from which on the cut lets the product fall to zero.
_CUT_START = 0.8
# The radius for predictions is searched in steps of this factor, with this number of places
# in the image along each axis, and of pointings.
_RADIUS_STEP = 1.02
_N_PLACE, _N_POINTING = 65, 200
# The raster of the products has this number of steps in one turn of the transform at the
# edge of the table: the next copy of the transform is then four times this edge away. A
# beam that ends with an edge has a wider transform: for it the raster gets finer.
_RASTER_STEPS = 6
# Range of the transform of a round beam in which its support is searched, times radius.
# What is lost behind the range does not count, so the support must not be close to its end.
_ROUND_RANGE = 20
_ROUND_MAX_SUPPORT = 18
# Largest size of the tables of a channel of the image, in bytes, for all pairs of beam
# models. A pair of beams without an edge needs up to 800 MB for a tolerance of 1e-4. The
# limit gives the number of the values of w', for the support at w' = 0. The w term widens
# the support, so that one table alone can have more: 1.6 times as much in a test.
MAX_TABLE_SIZE = 2 << 30
# The bytes of a value of a table, which is complex64.
_VALUE_SIZE = 8
# Rings around the pointing at which the beams of two channels are compared.
_N_RING = 12
# Between two tables the interpolation is checked at this number of channels.
_N_BETWEEN_TABLES = 16
# Tolerance of the table of a gridder. The weight sums need it, too.
TABLE_TOLERANCE = 1e-3
_WAYS_WITHOUT_TABLE = (
    "Without these tables, a gridder can take a round beam (mueller_selection=None), and "
    "the direct sum (predict='dft') predicts the visibilities of any beam."
)
_WHAT_WORKS = f"All 16 elements are always possible. {_WAYS_WITHOUT_TABLE}"


@shares_param_docs
def make_aw_term(
    ps_xdt,
    img_xds,
    antenna_responses,
    ms_data_group_in_name,
    round_beam=None,
    mueller_selection=None,
    tolerance=TABLE_TOLERANCE,
    n_w_layers=None,
    w_term=True,
    beam_radius=None,
    table_frequency=None,
    is_interpolated=False,
    processing_function_threads=1,
):
    """Make the table of the module docstring for the channels of an image.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``tangent_plane_geometry_xds``
        (:func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_tangent_plane_geometry`).
        Their largest ``|w|`` sets the w layers. There are tables only for the pairs of
        beam models that a baseline has.
    img_xds : xarray.Dataset
        Image, or a window of it.
    antenna_responses : dict
        ``{name: antenna response}`` from
        :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`,
        all with the same beam models. For images from
        :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.antenna_response_without_ends`.
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is gridded.
    round_beam : tuple of numpy.ndarray, optional
        ``(radius, power_beam)`` from
        :func:`~astroviper.processing_functions.antenna_beams.round_beam.make_round_beam`,
        for the frequencies of the image: the beam that the gridder applies to the
        image of each pointing. For data beside the frequency of their image channel
        it is narrower or wider by the ratio of the two frequencies. ``None``
        (default): not a round beam.
    mueller_selection : sequence of int, optional
        Elements of the Mueller matrix, 0 to 15, for a table with the Jones matrices of the
        beam models: ``4 * (correlation of the data) + (correlation of the sky)``. With an
        element ``(ab, cd)`` it must hold ``(ba, dc)``, which belongs to the exchanged
        antennas, and for linear receptors all 16. Give either this or ``round_beam``.
    tolerance : float, optional
        Allowed error of the convolution function, as the rms over the beam in units of
        the rms of the beam. It holds where the beam is not cut: to 0.8 ``beam_radius``,
        and everywhere for the round beam. The cut is the same for a beam model that
        itself ends at ``beam_radius``. A gridder predicts a source beyond 0.8
        ``beam_radius`` too weak: it needs the direct sum.
    n_w_layers : int, optional
        Number of w layers for the data with the largest ``|w|``. It changes the time and
        the memory, not the result. ``None`` (default): the smallest number for which the
        w term makes ``SUPPORT`` at most 4 cells of the uv grid larger, the table has at
        most 17 values of ``w'``, and a channel of the image at most 2 GiB with the support
        at ``w' = 0``. For the round beam these are 16 cells and 257 values.
    w_term : bool, optional
        ``False`` leaves the w term out of the table: one value, ``w' = 0``, and one layer
        for all data.
    beam_radius : numpy.ndarray, [n_frequency], rad, optional
        The distance from the pointing at which the products of the Jones matrices end at
        each frequency of the tables. ``None`` (default): :func:`radius_of_beam_products`,
        for images. For predictions: :func:`radius_for_predictions`. A round beam has its
        own radius.
    table_frequency : numpy.ndarray, [n_frequency], Hz, optional
        Frequencies of the tables for an image with one channel, and for all channels of
        ``ps_xdt``: each takes the nearest. ``None`` (default): one frequency for each
        channel of the image, its own.
    is_interpolated : bool, optional
        Whether each channel of ``ps_xdt`` takes the two tables of ``table_frequency``
        between which it is (:func:`tables_beside`), not the nearest one: the ``w`` of the
        data is in the range of both. ``False`` by default.
    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels. A distributed application resolves ``0`` (auto) once, before
        its checks, to the CPUs per Dask worker thread of the host with the
        fewest, at least 1 (1 where these are not known, as under MPI), and
        warns when a host's worker threads times the count exceed its CPUs
        (see
        :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).
        Node tasks and processing functions do not resolve ``0``; those that
        check the count refuse it. Given a count below 1, a C++ kernel and the
        PSF fit run one thread, and the Python FFTs pass the count to scipy.fft
        and pyfftw, whose scipy interfaces refuse ``0`` and read a negative
        ``n`` (down to ``-os.cpu_count()``) as ``os.cpu_count() + 1 + n``.
        numpy.fft takes no count: under ``"numpy"`` the Python FFTs run one
        thread.

    Returns
    -------
    xarray.Dataset
        - ``A_TERM`` ``(table, w, x, y, element)`` complex64, rad**2. ``x`` and ``y`` are
          ``nu`` along azimuth and elevation, with ``nu = 0`` at ``n // 2``. With the round
          beam ``x`` is the length of ``nu``, from 0, and ``y`` and ``element`` have the
          size 1.
        - ``MUELLER_ELEMENT`` ``(mueller_element)`` int64: the elements of ``A_TERM``.
          Empty for the round beam.
        - ``TABLE_INDEX`` ``(time, frequency, beam_model_1, beam_model_2)`` int64: the
          table for an ordered pair of beam models, -1 for a pair that no baseline has.
          There is one ``time``, for all data. The coordinate ``frequency`` is that of the
          tables.
        - ``IMAGE_CHANNEL`` ``(frequency)`` int64: the channel of the image for which a
          frequency has tables (:func:`nearest_table`).
        - ``TABLE_FREQUENCY`` ``(table)`` float64, Hz.
        - ``TABLE_STEP`` ``(table, table_axis)`` float64, wavelengths: steps of ``x``,
          ``y`` and ``w``.
        - ``SUPPORT`` ``(table, w)`` float64, wavelengths: the length of ``nu`` beyond
          which less than a third of ``tolerance`` is lost.
        - ``BEAM_RADIUS`` ``(frequency)`` float64, rad: the distance from the pointing at
          which the beam ends.

        The attributes are ``w_layer_width`` (wavelengths; infinite without the w term),
        ``beam_radius`` (rad; the largest ``BEAM_RADIUS``), ``tolerance`` and
        ``mueller_selection``.

    Raises
    ------
    KeyError
        If ``antenna_responses`` does not have a Measurement Set of ``ps_xdt``.
    ValueError
        If the pixels of the image are so large that its uv plane is not wide enough for a
        table. If not exactly one of ``round_beam`` and ``mueller_selection`` is given, for a
        round beam with ``beam_radius`` or ``table_frequency``, for a selection without the
        exchanged elements, for a wrong shape or value, or if the numbers of beam models
        differ. For Jones matrices also if a beam model depends on the elevation, if its
        beam would reach the horizon, or if the tables of a channel would have more than
        2 GiB: for a beam that ends with an edge, for many beam models, or with a small
        ``n_w_layers``.

    Notes
    -----
    A layer ``k`` holds the data with ``k <= w / w_layer_width < k + 1``, after those with
    ``w < 0`` were replaced by their conjugates at ``-(u, v, w)``.

    The packed beam models have the values for the channels of the data. A table takes
    those of the channel that is nearest to the channel of the image.
    """
    responses = _own_responses(ps_xdt, antenna_responses)
    if (round_beam is None) == (mueller_selection is None):
        raise ValueError("Give either round_beam or mueller_selection.")
    if not 0.0 < tolerance < 1.0:
        raise ValueError(f"tolerance must be between 0 and 1, got {tolerance!r}.")
    if n_w_layers is not None and (n_w_layers < 1 or not w_term):
        raise ValueError(
            "n_w_layers must be None or at least 1, and None without the w term, got "
            f"{n_w_layers!r}."
        )
    frequency = img_xds.frequency.values
    image_channel = np.arange(frequency.size)
    if table_frequency is not None:
        if frequency.size > 1:
            raise ValueError(
                "table_frequency is only for an image with one channel, got one with "
                f"{frequency.size}."
            )
        frequency = np.asarray(table_frequency)
        image_channel = np.zeros(frequency.size, dtype=np.int64)
    if round_beam is not None:
        if beam_radius is not None or table_frequency is not None:
            raise ValueError(
                "beam_radius and table_frequency are only for mueller_selection. A round "
                f"beam has its own radius, got {beam_radius} and {table_frequency}."
            )
        elements = np.empty(0, dtype=np.int64)
        beams, pair_table = _round_beams(
            round_beam, frequency.size, responses, tolerance
        )
    else:
        elements = elements_of_table(mueller_selection, responses)
        beams, pair_table = _beam_products(
            ps_xdt,
            responses,
            elements,
            frequency,
            image_channel,
            beam_radius,
            tolerance,
            processing_function_threads,
        )
    w_layer_width, w_values = np.inf, [np.zeros(1) for _ in beams]
    *w_range, stretch = _w_range(
        ps_xdt,
        img_xds,
        ms_data_group_in_name,
        frequency,
        image_channel,
        is_interpolated,
    )
    if w_term:
        w_layer_width, w_values = _w_layers(
            beams,
            *w_range,
            n_w_layers,
            _uv_cell(ps_xdt, img_xds, max(beam.radius for beam in beams)),
        )

    # Tables follow each other: the pairs of the first frequency, then those of the second.
    support, size = _support_and_size(beams, w_values)
    _check_pixels(img_xds, np.max(support.max(axis=(1, 2)) * stretch))
    n_table, n_w = support.shape[1:]
    table = _empty_table((len(beams), n_table, n_w, *size, max(elements.size, 1)))
    for of_frequency, beam, w in zip(table, beams, w_values, strict=True):
        beam.fill_table(of_frequency, w)
    table_index = pair_table + n_table * np.arange(len(beams))[:, None, None]
    beam_radius = np.array([beam.radius for beam in beams])
    return xr.Dataset(
        {
            "A_TERM": (
                ("table", "w", "x", "y", "element"),
                table.reshape(-1, *table.shape[2:]),
                {"units": "rad2"},
            ),
            "MUELLER_ELEMENT": ("mueller_element", elements),
            "TABLE_INDEX": (
                ("time", "frequency", "beam_model_1", "beam_model_2"),
                np.where(pair_table < 0, -1, table_index)[None],
            ),
            "IMAGE_CHANNEL": ("frequency", image_channel),
            "TABLE_FREQUENCY": (
                "table",
                np.repeat(frequency, n_table).astype(np.float64),
                {"units": "Hz"},
            ),
            "TABLE_STEP": (
                ("table", "table_axis"),
                np.repeat([beam.step for beam in beams], n_table, axis=0),
                {"units": "wavelength"},
            ),
            "SUPPORT": (
                ("table", "w"),
                support.reshape(-1, n_w),
                {"units": "wavelength"},
            ),
            "BEAM_RADIUS": ("frequency", beam_radius, {"units": "rad"}),
        },
        coords={"frequency": frequency, "table_axis": ["x", "y", "w"]},
        attrs={
            "w_layer_width": float(w_layer_width),
            "beam_radius": float(beam_radius.max()),
            "tolerance": float(tolerance),
            "mueller_selection": elements.tolist(),
        },
    )


def nearest_table(table_frequency, image_channel, frequency, channel_map):
    """For each channel of the data the frequency of the tables that it takes.

    Parameters
    ----------
    table_frequency : numpy.ndarray, [n_table_frequency], Hz
        Coordinate ``frequency`` of the dataset of :func:`make_aw_term`.
    image_channel : numpy.ndarray, [n_table_frequency] int
        Its ``IMAGE_CHANNEL``.
    frequency : numpy.ndarray, [n_frequency], Hz
        The channels of the data.
    channel_map : numpy.ndarray, [n_frequency] int
        The channel of the image for each of them.

    Returns
    -------
    numpy.ndarray, [n_frequency] int64
        Numbers on the axis of ``table_frequency``.
    """
    distance = np.abs(np.subtract.outer(frequency, table_frequency))
    distance[np.not_equal.outer(channel_map, image_channel)] = np.inf
    return np.argmin(distance, axis=1)


def tables_beside(table_frequency, frequency):
    """The two tables between which each channel of the data is, for a linear interpolation.

    Parameters
    ----------
    table_frequency : numpy.ndarray, [n_table_frequency], Hz
        Increasing.
    frequency : numpy.ndarray, [n_frequency], Hz
        The channels of the data.

    Returns
    -------
    tables : numpy.ndarray, [n_frequency, 2] int
        Numbers on the axis of ``table_frequency``. Both are the same for a channel at the
        frequency of a table, and for one below the first or above the last.
    factors : numpy.ndarray, [n_frequency, 2]
        How much each of them counts: 1 and 0 where both are the same.
    distance : numpy.ndarray, [n_frequency], Hz
        From the nearer one.
    """
    last = len(table_frequency) - 1
    upper = np.searchsorted(table_frequency, frequency).clip(0, last)
    lower = np.where(table_frequency[upper] <= frequency, upper, upper - 1).clip(0)
    tables = np.stack([lower, upper], axis=1)
    distance = np.abs(table_frequency[tables] - np.asarray(frequency)[:, None])
    factors = np.divide(
        distance[:, ::-1],
        distance.sum(axis=1, keepdims=True),
        out=np.tile([1.0, 0.0], (len(frequency), 1)),
        where=(lower != upper)[:, None],
    )
    return tables, factors, distance.min(axis=1)


def split_aw_term_params(gridding_kernel_params, has_w_term):
    """Separate the parameters of the table from those of the anti-alias kernel.

    A gridder with the beams of the antennas has both: the anti-alias kernel is that of its
    point spread function.

    Parameters
    ----------
    gridding_kernel_params : dict or None
        The parameters of the gridder. Not changed.
    has_w_term : bool
        Whether the table has the w term. Without it there is no ``n_w_layers``.

    Returns
    -------
    aw_term_params : dict
        ``mueller_selection`` and ``n_w_layers`` as :func:`make_aw_term` takes them:
        ``None`` or a list of integers in increasing order, and ``None`` or an integer.
    anti_alias_params : dict or None
        The other parameters, for
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`.

    Raises
    ------
    ValueError
        For values that :func:`make_aw_term` cannot take.
    """
    from astroviper.processing_functions.imaging.config_check.common import (
        require_integer,
    )

    names = ["mueller_selection"] + ["n_w_layers"] * has_w_term
    aw_term_params = dict.fromkeys(names)
    if not isinstance(gridding_kernel_params, Mapping):
        return aw_term_params, gridding_kernel_params
    anti_alias_params = dict(gridding_kernel_params)
    for name in names:
        aw_term_params[name] = anti_alias_params.pop(name, None)
    selection = aw_term_params["mueller_selection"]
    if selection is not None:
        aw_term_params["mueller_selection"] = _with_exchanged(
            selection, "gridding_kernel_params['mueller_selection']"
        ).tolist()
    n_w_layers = aw_term_params.get("n_w_layers")
    if n_w_layers is not None:
        try:
            require_integer(
                "gridding_kernel_params['n_w_layers']", n_w_layers, minimum=1
            )
        except TypeError as error:
            raise ValueError(str(error)) from error
        aw_term_params["n_w_layers"] = int(n_w_layers)
    return aw_term_params, anti_alias_params


def _with_exchanged(mueller_selection, name):
    """The elements in increasing order. With ``(ab, cd)`` there must be ``(ba, dc)``.
    ``name`` is that of the selection in the message."""
    elements = np.unique(mueller_elements(mueller_selection))
    a, b, c, d = np.unravel_index(elements, (2, 2, 2, 2))
    exchanged = np.ravel_multi_index((b, a, d, c), (2, 2, 2, 2))
    missing = np.setdiff1d(exchanged, elements)
    if missing.size:
        raise ValueError(
            f"{name} must hold for each element (ab, cd) also (ba, dc), got "
            f"{elements.tolist()}, which has no {missing.tolist()}. {_WHAT_WORKS}"
        )
    return elements


def _empty_table(shape):
    """A complex64 array that begins at a cache line (64 bytes). The kernels read two
    neighbours of 16 elements at a time. These are then on 4 lines instead of 5."""
    n_value = int(np.prod(shape))
    values = np.empty(n_value + 8, dtype=np.complex64)
    first = -values.ctypes.data % 64 // values.itemsize
    return values[first : first + n_value].reshape(shape)


def elements_of_table(mueller_selection, antenna_responses, name="mueller_selection"):
    """The elements of the Mueller matrix in increasing order, if a table can have them.

    Parameters
    ----------
    mueller_selection : sequence of int
        As for :func:`make_aw_term`.
    antenna_responses : dict
        ``{name: antenna response}`` as for :func:`make_aw_term`.
    name : str, optional
        What an error calls the selection.

    Returns
    -------
    numpy.ndarray, [n_element] int64

    Raises
    ------
    ValueError
        For a selection without the exchanged elements, or not all 16 elements for linear
        receptors, or if a beam model of an antenna depends on the elevation.
    """
    elements = _with_exchanged(mueller_selection, name)
    circular = all(r["circular_receptors"] for r in antenna_responses.values())
    if not circular and elements.size != 16:
        raise ValueError(
            f"{name} must hold all 16 elements for linear receptors, because they mix "
            f"when the antennas turn, got {elements.tolist()}. {_WHAT_WORKS}"
        )
    for response in antenna_responses.values():
        for i_model in np.unique(response["beam_model_map"]):
            if np.size(response["beam_models"][i_model].get("elevation", 0.0)) > 1:
                raise ValueError(
                    f"The beam model {i_model} depends on the elevation, and a table of "
                    f"Jones matrices has no elevation. {_WAYS_WITHOUT_TABLE}"
                )
    return elements


def largest_table_size(
    packed_models,
    frequency,
    n_element,
    beam_radius,
    tolerance,
    uv_cell,
    processing_function_threads=1,
):
    """The largest size of the tables of Jones matrices at one frequency, before the data are
    known: each beam model has baselines with each other, and ``w`` can be large.

    Parameters
    ----------
    packed_models : list of dict
        Beam models with one channel, at ``frequency``.
    frequency : float, Hz
    n_element : int
        Number of the elements of the Mueller matrix.
    beam_radius : float, rad
        As for :func:`make_aw_term`.
    tolerance : float
        As for :func:`make_aw_term`.
    uv_cell : float
        Side of a cell of the uv grid, in wavelengths.
    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels.

    Returns
    -------
    int
        Bytes.

    Raises
    ------
    ValueError
        If there can be no table, as for :func:`make_aw_term`.
    """
    numbers = np.arange(len(packed_models))
    pairs = np.stack(np.meshgrid(numbers, numbers, indexing="ij"), axis=-1)
    products = _BeamProducts(
        dict(enumerate(packed_models)),
        pairs.reshape(-1, 2),
        frequency,
        np.arange(n_element),
        beam_radius,
        tolerance,
        MAX_TABLE_SIZE,
        processing_function_threads,
    )
    return products.largest_size(uv_cell)


@shares_param_docs
def check_beam_products(
    packed_models,
    pairs,
    frequency,
    elements,
    tolerance=TABLE_TOLERANCE,
    beam_radius=None,
    processing_function_threads=1,
    is_interpolated=False,
):
    """Refuse beam models for which :func:`make_aw_term` can have no table with Jones
    matrices. This makes no table, and takes less than 0.1 s for a few beam models.

    Parameters
    ----------
    packed_models : dict
        ``{number: packed beam model}``, each with one channel, at ``frequency``.
    pairs : numpy.ndarray, [n_pair, 2] int
        From :func:`pairs_of_beam_models`.
    frequency : float, Hz
    elements : numpy.ndarray, [n_element] int
        From :func:`elements_of_table`.
    tolerance : float, optional
        As for :func:`make_aw_term`.
    beam_radius : float, rad, optional
        For the table of predictions that of :func:`radius_with_sidelobes`. ``None``
        (default): that of :func:`radius_of_beam_products`, for a gridder.
    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels. A distributed application resolves ``0`` (auto) once, before
        its checks, to the CPUs per Dask worker thread of the host with the
        fewest, at least 1 (1 where these are not known, as under MPI), and
        warns when a host's worker threads times the count exceed its CPUs
        (see
        :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).
        Node tasks and processing functions do not resolve ``0``; those that
        check the count refuse it. Given a count below 1, a C++ kernel and the
        PSF fit run one thread, and the Python FFTs pass the count to scipy.fft
        and pyfftw, whose scipy interfaces refuse ``0`` and read a negative
        ``n`` (down to ``-os.cpu_count()``) as ``os.cpu_count() + 1 + n``.
        numpy.fft takes no count: under ``"numpy"`` the Python FFTs run one
        thread.
    is_interpolated : bool, optional
        As for :func:`make_aw_term`: the tables at two frequencies are in memory together.

    Raises
    ------
    ValueError
        If a beam would reach the horizon, or if the tables would have more than 2 GiB. Those
        at two frequencies get half of it each, and need more w layers then. They are refused
        if there would be more than twice as many.
    """
    if beam_radius is None:
        beam_radius = _product_radius(packed_models.values(), frequency, tolerance)
    products = _BeamProducts(
        packed_models,
        pairs,
        frequency,
        elements,
        beam_radius,
        tolerance,
        MAX_TABLE_SIZE,
        processing_function_threads,
    )
    if is_interpolated:
        products.require_two_tables()


def _own_responses(ps_xdt, antenna_responses):
    """The antenna responses of these Measurement Sets, which must have the same number of
    beam models."""
    missing = [name for name in ps_xdt if name not in antenna_responses]
    if missing:
        raise KeyError(
            f"antenna_responses has no {missing}; it has {list(antenna_responses)}."
        )
    responses = {name: antenna_responses[name] for name in ps_xdt}
    n_models = {name: len(r["beam_models"]) for name, r in responses.items()}
    if len(set(n_models.values())) != 1:
        raise ValueError(
            f"The numbers of beam models must be the same everywhere, got {n_models}."
        )
    return responses


def _round_beams(round_beam, n_frequency, responses, tolerance):
    """The round beam of each channel, and the one table for all pairs of beam models."""
    radius, power_beam = round_beam
    require_shape(
        "power_beam",
        power_beam,
        "n_frequency, n_radius",
        n_frequency=n_frequency,
        n_radius=len(radius),
    )
    beams = [_RoundBeam(radius, of_channel, tolerance) for of_channel in power_beam]
    n_model = len(next(iter(responses.values()))["beam_models"])
    return beams, np.zeros((n_model, n_model), dtype=np.int64)


def _beam_products(
    ps_xdt,
    responses,
    elements,
    frequency,
    image_channel,
    beam_radius,
    tolerance,
    processing_function_threads,
):
    """The products of the beams at each frequency, and the table for each pair of models."""
    if beam_radius is None:
        beam_radius = radius_of_beam_products(ps_xdt, frequency, responses, tolerance)
    require_shape("beam_radius", beam_radius, "n_frequency", n_frequency=len(frequency))
    pairs = pairs_of_beam_models(ps_xdt, responses)
    beams = [
        _BeamProducts(
            _models_at_frequency(ps_xdt, responses, np.unique(pairs), of_table),
            pairs,
            of_table,
            elements,
            radius,
            tolerance,
            # A channel of the image can have tables at several frequencies.
            MAX_TABLE_SIZE // np.count_nonzero(image_channel == channel),
            processing_function_threads,
        )
        for of_table, channel, radius in zip(
            frequency, image_channel, beam_radius, strict=True
        )
    ]
    n_model = len(next(iter(responses.values()))["beam_models"])
    pair_table = np.full((n_model, n_model), -1, dtype=np.int64)
    pair_table[tuple(pairs.T)] = np.arange(len(pairs))
    return beams, pair_table


def pairs_of_beam_models(ps_xdt, antenna_responses):
    """The pairs of beam models that need a table.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``antenna_xds``.
    antenna_responses : dict
        ``{name: antenna response}``, of which ``beam_model_map`` is used.

    Returns
    -------
    numpy.ndarray, [n_pair, 2] int
        The numbers of the beam models of the first and the second antenna of a baseline, in
        both orders. Each pair is there once.
    """
    pairs = []
    for name, ms_xdt in ps_xdt.items():
        antennas = np.stack(baseline_antennas(ms_xdt), axis=-1)
        of_ms = antenna_responses[name]["beam_model_map"][antennas]
        pairs += [of_ms, of_ms[:, ::-1]]
    return np.unique(np.concatenate(pairs), axis=0)


def _models_at_frequency(ps_xdt, responses, numbers, frequency):
    """``{number: packed beam model}``, at the channel of the data that is nearest."""
    name, channel = _nearest_channel(ps_xdt, frequency)
    models = responses[name]["beam_models"]
    return {int(i): packed_model_at_channels(models[i], [channel]) for i in numbers}


def radius_of_beam_products(
    ps_xdt, table_frequency, antenna_responses, tolerance=TABLE_TOLERANCE
):
    """Radius at which the products of two beams end in a table of Jones matrices.

    Parameters
    ----------
    ps_xdt, antenna_responses, tolerance
        As for :func:`make_aw_term`.
    table_frequency : numpy.ndarray, [n_frequency], Hz

    Returns
    -------
    numpy.ndarray, [n_frequency], rad
        ``BEAM_RADIUS`` of :func:`make_aw_term` with ``mueller_selection``.
    """
    responses = _own_responses(ps_xdt, antenna_responses)
    numbers = np.unique(pairs_of_beam_models(ps_xdt, responses))
    return np.array(
        [
            _product_radius(
                _models_at_frequency(ps_xdt, responses, numbers, frequency).values(),
                frequency,
                tolerance,
            )
            for frequency in table_frequency
        ]
    )


@shares_param_docs
def radius_for_predictions(
    ps_xdt,
    img_xds,
    antenna_responses,
    table_frequency,
    tolerance,
    processing_function_threads=1,
):
    """Radius at which the products of two beams end in a table for predictions.

    Parameters
    ----------
    ps_xdt, img_xds, antenna_responses, tolerance
        As for :func:`make_aw_term`.
    table_frequency : numpy.ndarray, [n_frequency], Hz
    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels. A distributed application resolves ``0`` (auto) once, before
        its checks, to the CPUs per Dask worker thread of the host with the
        fewest, at least 1 (1 where these are not known, as under MPI), and
        warns when a host's worker threads times the count exceed its CPUs
        (see
        :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).
        Node tasks and processing functions do not resolve ``0``; those that
        check the count refuse it. Given a count below 1, a C++ kernel and the
        PSF fit run one thread, and the Python FFTs pass the count to scipy.fft
        and pyfftw, whose scipy interfaces refuse ``0`` and read a negative
        ``n`` (down to ``-os.cpu_count()``) as ``os.cpu_count() + 1 + n``.
        numpy.fft takes no count: under ``"numpy"`` the Python FFTs run one
        thread.

    Returns
    -------
    numpy.ndarray, [n_frequency], rad
        ``beam_radius`` of :func:`make_aw_term`, from :func:`radius_with_sidelobes`.
    """
    numbers = np.unique(pairs_of_beam_models(ps_xdt, antenna_responses))
    pointing_lm = _pointings(ps_xdt)
    return np.array(
        [
            radius_with_sidelobes(
                _models_at_frequency(ps_xdt, antenna_responses, numbers, frequency),
                frequency,
                img_xds,
                pointing_lm,
                tolerance,
                processing_function_threads,
            )
            for frequency in table_frequency
        ]
    )


@shares_param_docs
def radius_with_sidelobes(
    packed_models,
    frequency,
    img_xds,
    pointing_lm,
    tolerance,
    processing_function_threads=1,
):
    """Radius at which the products of two beams may end for a sky model in an image.

    The visibilities of a model miss what the antennas see beyond the end of the beams, for
    example a source at the edge of a mosaic in the sidelobes of the antennas that point to
    the other side. This is the smallest radius for which that is less than a third of the
    tolerance, as the rms over the pointings, for a sky with the same brightness everywhere
    in the image. It is not smaller than :func:`radius_of_beam_products`.

    Parameters
    ----------
    packed_models : dict
        ``{number: packed beam model}``, each with one channel, at ``frequency``.
    frequency : float, Hz
    img_xds : xarray.Dataset
        Its pixels are used.
    pointing_lm : numpy.ndarray, [n_pointing, 2]
        Direction cosines ``(l, m)`` in which the antennas point. 200 of them count.
    tolerance : float
        As for :func:`make_aw_term`.
    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels. A distributed application resolves ``0`` (auto) once, before
        its checks, to the CPUs per Dask worker thread of the host with the
        fewest, at least 1 (1 where these are not known, as under MPI), and
        warns when a host's worker threads times the count exceed its CPUs
        (see
        :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).
        Node tasks and processing functions do not resolve ``0``; those that
        check the count refuse it. Given a count below 1, a C++ kernel and the
        PSF fit run one thread, and the Python FFTs pass the count to scipy.fft
        and pyfftw, whose scipy interfaces refuse ``0`` and read a negative
        ``n`` (down to ``-os.cpu_count()``) as ``os.cpu_count() + 1 + n``.
        numpy.fft takes no count: under ``"numpy"`` the Python FFTs run one
        thread.

    Returns
    -------
    float, rad
    """
    radius = _product_radius(packed_models.values(), frequency, tolerance)
    if not len(pointing_lm):
        # No antenna has data.
        return radius
    pointing_lm = pointing_lm[
        np.linspace(0, len(pointing_lm) - 1, _N_POINTING).astype(int)
    ]
    l, m = (  # noqa: E741
        np.linspace(*img_xds[axis].values[[0, -1]], _N_PLACE)[:, None]
        for axis in ("l", "m")
    )
    distance = np.hypot(
        (l - pointing_lm[:, 0])[:, None], (m - pointing_lm[:, 1])[None]
    ).ravel()
    # The offset from the pointing is the sine of an angle.
    farthest = min(distance.max(), 1.0)
    # Ten rings in the width of a sidelobe of the largest antenna.
    largest = max(aperture_diameters(model)[1] for model in packed_models.values())
    n_ring = int(np.ceil(farthest / (0.1 * SPEED_OF_LIGHT / frequency / largest)))
    n_place, edges = np.histogram(distance, n_ring, (0.0, farthest))
    offset = 0.5 * (edges[1:] + edges[:-1])
    lm = _directions_on_rings(offset)
    seen = []
    for model in packed_models.values():
        jones = sample_jones_cpp(model, lm, frequency, 0.0, processing_function_threads)
        power = np.sum(np.abs(jones) ** 2, axis=(1, 2)) ** 2
        seen.append(n_place * power.reshape(n_ring, -1).sum(axis=1))
    while True:
        missing = (1.0 - cut_of_beam_products(offset / radius)) ** 2
        if all(
            np.sum(of_model * missing) <= (tolerance / 3.0) ** 2 * np.sum(of_model)
            for of_model in seen
        ):
            return radius
        radius *= _RADIUS_STEP


def _directions_on_rings(offset):
    """``[16 * n, 2]``, for each of the ``n`` offsets 16 places on the ring around 0."""
    angle = np.arange(16) * np.pi / 8.0
    direction = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    return (offset[:, None, None] * direction).reshape(-1, 2)


@shares_param_docs
def groups_of_tables(
    ps_xdt,
    img_xds,
    antenna_responses,
    ms_data_group_in_name,
    mueller_selection,
    tolerance,
    processing_function_threads=1,
    is_interpolated=False,
):
    """The frequencies of the tables that predictions need for one channel of the image.

    A table is right for a channel of the data if the products of the beams there differ
    from those of the table by less than a third of the tolerance (rms over the beam). The
    tables are at the fewest channels of the data that are enough for all others.

    With ``is_interpolated`` a channel takes the linear interpolation between the two tables
    beside it. Then there is one at the first channel, one at the last, and between them so
    many that the products differ by at most the tolerance. The beams of a model that was
    made for some frequencies change in another way beyond each of them: there the tables are
    close to each other.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        As for :func:`make_aw_term`, with the channels of the data that belong to the
        channel of the image. The antenna responses have the same channels.
    img_xds, antenna_responses, ms_data_group_in_name, mueller_selection, tolerance
        As for :func:`make_aw_term`. Of the image only the pixels are used.
    is_interpolated : bool, optional
        As for :func:`make_aw_term`.
    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels. A distributed application resolves ``0`` (auto) once, before
        its checks, to the CPUs per Dask worker thread of the host with the
        fewest, at least 1 (1 where these are not known, as under MPI), and
        warns when a host's worker threads times the count exceed its CPUs
        (see
        :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).
        Node tasks and processing functions do not resolve ``0``; those that
        check the count refuse it. Given a count below 1, a C++ kernel and the
        PSF fit run one thread, and the Python FFTs pass the count to scipy.fft
        and pyfftw, whose scipy interfaces refuse ``0`` and read a negative
        ``n`` (down to ``-os.cpu_count()``) as ``os.cpu_count() + 1 + n``.
        numpy.fft takes no count: under ``"numpy"`` the Python FFTs run one
        thread.

    Returns
    -------
    list of numpy.ndarray, [n_frequency], Hz
        ``table_frequency`` for one call of :func:`make_aw_term` each. The tables of a call
        have at most 2 GiB, unless one alone has more. With ``is_interpolated`` two groups
        that follow each other have one frequency in common, so that one of them has both
        tables of a channel.

    Raises
    ------
    KeyError, ValueError
        As :func:`make_aw_term`, if there can be no table. With ``is_interpolated`` also if
        the tables at two frequencies cannot be in memory together, as for
        :func:`check_beam_products`, and a channel is between them.
    """
    responses = _own_responses(ps_xdt, antenna_responses)
    elements = elements_of_table(mueller_selection, responses)
    frequency, n_channel = _frequencies_of_tables(
        ps_xdt, responses, tolerance, processing_function_threads, is_interpolated
    )
    # Far from each other, the one at the lowest frequency is the largest.
    measured = frequency[[0 if is_interpolated else frequency.size // 2]]
    image_channel = np.zeros(1, dtype=np.int64)
    beams, _ = _beam_products(
        ps_xdt,
        responses,
        elements,
        measured,
        image_channel,
        radius_for_predictions(
            ps_xdt,
            img_xds,
            responses,
            measured,
            tolerance,
            processing_function_threads,
        ),
        tolerance,
        processing_function_threads,
    )
    *w_range, stretch = _w_range(
        ps_xdt, img_xds, ms_data_group_in_name, measured, image_channel
    )
    uv_cell = _uv_cell(ps_xdt, img_xds, beams[0].radius)
    # The support is proportional to the frequency: this is that of the highest one.
    _check_pixels(img_xds, beams[0].largest_support(uv_cell) * stretch[0])
    if frequency.size == 1:
        return [frequency]
    _, w_values = _w_layers(beams, *w_range, None, uv_cell)
    support, size = _support_and_size(beams, w_values)
    n_value = support.size * np.prod(size) * elements.size
    n_together = max(1, MAX_TABLE_SIZE // (_VALUE_SIZE * n_value))
    if not is_interpolated or n_channel == frequency.size:
        return [np.array(group) for group in batched(frequency, n_together)]
    if n_together == 1:
        beams[0].require_two_tables()
        n_together = 2
    return [
        frequency[first : first + n_together]
        for first in range(0, frequency.size - 1, n_together - 1)
    ]


def _frequencies_of_tables(
    ps_xdt, responses, tolerance, processing_function_threads, is_interpolated
):
    """The channels of the data (Hz) whose tables are right for all others, and the number of
    all channels."""
    frequency = np.unique(
        np.concatenate([ms_xdt.frequency.values for ms_xdt in ps_xdt.values()])
    )
    pairs = pairs_of_beam_models(ps_xdt, responses)
    numbers = np.unique(pairs)

    @lru_cache(maxsize=4)
    def models(channel):
        return _models_at_frequency(ps_xdt, responses, numbers, frequency[channel])

    middle = frequency.size // 2
    # In units of the wavelength, to where the cut of the products begins.
    radius = _CUT_START * _product_radius(
        models(middle).values(), frequency[middle], tolerance
    )
    ring = radius * frequency[middle] * (np.arange(_N_RING) + 0.5) / _N_RING
    scaled_lm = _directions_on_rings(ring)

    @lru_cache(maxsize=4)
    def products(channel):
        """``[n_pair, n_place, 16]``. Each ring has the weight of its area."""
        jones = {
            number: sample_jones_cpp(
                model,
                scaled_lm / frequency[channel],
                frequency[channel],
                0.0,
                processing_function_threads,
            ).reshape(-1, 4)
            for number, model in models(channel).items()
        }
        of_pairs = np.stack(
            [
                np.einsum("pi,pj->pij", jones[one].conj(), jones[two]).reshape(-1, 16)
                for one, two in pairs.tolist()
            ]
        )
        return of_pairs * np.sqrt(np.hypot(*scaled_lm.T))[:, None]

    if is_interpolated:
        tables = _tables_for_interpolation(frequency, products, tolerance)
        return frequency[tables], frequency.size

    def is_right(table, channel):
        own = products(channel)
        difference = np.linalg.norm(products(table) - own)
        return difference <= tolerance / 3.0 * np.linalg.norm(own)

    if all(is_right(middle, channel) for channel in range(frequency.size)):
        return frequency[[middle]], frequency.size
    tables, first = [], 0
    while first < frequency.size:
        table = first
        while table + 1 < frequency.size and is_right(table + 1, first):
            table += 1
        tables.append(table)
        first = table + 1
        while first < frequency.size and is_right(table, first):
            first += 1
    return frequency[tables], frequency.size


def _tables_for_interpolation(frequency, products, tolerance):
    """Numbers of the channels with a table if the others take a linear interpolation.
    ``products`` gives the products of the beams for the number of a channel."""

    def is_right(first, last):
        # What a bend of the beams at one frequency adds to the error falls to both sides of it
        # down to 0 at the tables: these channels miss at most a few per cent of it.
        between = np.linspace(first + 1, last - 1, _N_BETWEEN_TABLES).round()
        for channel in np.unique(between.astype(int)).tolist():
            part = (frequency[channel] - frequency[first]) / (
                frequency[last] - frequency[first]
            )
            own = products(channel)
            found = (1.0 - part) * products(first) + part * products(last)
            if np.linalg.norm(found - own) > tolerance * np.linalg.norm(own):
                return False
        return True

    tables = [0]
    while tables[-1] < frequency.size - 1:
        # The farthest channel, by bisection. Nothing is between a channel and the next one.
        right, wrong = tables[-1] + 1, frequency.size
        while wrong - right > 1:
            middle = (right + wrong) // 2
            if is_right(tables[-1], middle):
                right = middle
            else:
                wrong = middle
        tables.append(right)
    return tables


def beam_models_of_table(ps_xdt, img_xds, antenna_responses, channels=None):
    """The beams that a gridder with a table of Jones matrices gives to the data.

    The table has the beam models at one frequency for each channel of the image. For data
    beside this frequency the beams get wider with the wavelength, and do not change in
    another way.

    Parameters
    ----------
    ps_xdt, img_xds, antenna_responses
        As for :func:`make_aw_term`.
    channels : dict, optional
        ``{name: (image_channel, frequency)}``, both ``[n_channel]``: the channels that the
        beam models are packed for, each with the number of its image channel and its
        frequency (Hz). ``None`` (default): those of each Measurement Set.

    Returns
    -------
    dict
        ``{name: list of dict}``: the beam models of each antenna response, packed for these
        channels, with the values that the table has.
    """
    nearest = [
        _nearest_channel(ps_xdt, frequency) for frequency in img_xds.frequency.values
    ]
    if channels is None:
        channels = {
            name: (get_frequency_map(img_xds, ms_xdt), ms_xdt.frequency.values)
            for name, ms_xdt in ps_xdt.items()
        }
    beam_models = {}
    for name, (image_channel, frequency) in channels.items():
        of_table = [nearest[channel] for channel in image_channel]
        beam_models[name] = [
            join_packed_models(
                [
                    packed_model_at_channels(
                        antenna_responses[of_name]["beam_models"][i_model], [channel]
                    )
                    for of_name, channel in of_table
                ],
                frequency,
            )
            for i_model in range(len(antenna_responses[name]["beam_models"]))
        ]
    return beam_models


def _product_radius(models, frequency, tolerance):
    """The radius (rad) of the products of packed beam models at one frequency."""
    models, wavelength = list(models), SPEED_OF_LIGHT / frequency
    smallest = min(aperture_diameters(model)[0] for model in models)
    radius = _PRODUCT_RADIUS * (tolerance / 1e-3) ** _PRODUCT_RADIUS_POWER
    return min(
        radius * wavelength / smallest,
        *(model["max_rad_1GHz"] * 1e9 / frequency for model in models),
    )


def cut_of_beam_products(offset):
    """The factor that lets the products of two beams end, from 1 to 0, for offsets from the
    pointing in units of the radius."""
    fall = (offset - _CUT_START) / (1.0 - _CUT_START)
    return np.cos(0.5 * np.pi * np.clip(fall, 0.0, 1.0)) ** 2


def _nearest_channel(ps_xdt, frequency):
    """Name of the Measurement Set and number of its channel next to ``frequency``."""
    distance = {
        name: np.abs(ms_xdt.frequency.values - frequency)
        for name, ms_xdt in ps_xdt.items()
    }
    name = min(distance, key=lambda name: distance[name].min())
    return name, int(np.argmin(distance[name]))


def _w_range(
    ps_xdt,
    img_xds,
    ms_data_group_in_name,
    table_frequency,
    image_channel,
    is_interpolated=False,
):
    """The largest ``|w|`` of the data, and for each frequency of the tables the largest
    ``w'`` if all data are in one layer, both in wavelengths, and the largest factor from
    the support of the table to that on the uv grid."""
    largest_w, scale = 1.0, np.ones(len(table_frequency))
    stretch = np.ones(len(table_frequency))
    for ms_xdt in ps_xdt.values():
        data_group = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
        geometry = ms_xdt["tangent_plane_geometry_xds"]
        uvw = ms_xdt[data_group["uvw"]].transpose("time", "baseline_id", ...).values
        # The role uvw of a mosaic has w / n at the phase centre.
        n_center = np.sqrt(1.0 - np.sum(geometry.PHASE_CENTER_LM.values**2, axis=-1))
        w = np.abs(uvw[..., 2] * n_center[:, None])
        w = np.max(w, initial=0.0, where=np.isfinite(w))
        frequency = ms_xdt.frequency.values
        largest_w = max(largest_w, w * frequency.max() / SPEED_OF_LIGHT)
        n_pointing = np.sqrt(1.0 - np.sum(geometry.POINTING_LM.values**2, axis=-1))
        # An antenna without data can have no direction.
        n_pointing = np.min(n_pointing, initial=1.0, where=np.isfinite(n_pointing))
        if is_interpolated:
            tables = tables_beside(table_frequency, frequency)[0].T
        else:
            # An image with one channel takes all channels of the data.
            channel_map = np.zeros(frequency.size, dtype=np.int64)
            if img_xds.sizes["frequency"] > 1:
                channel_map = get_frequency_map(img_xds, ms_xdt)
            tables = [
                nearest_table(table_frequency, image_channel, frequency, channel_map)
            ]
        for table in tables:
            ratio = table_frequency[table] / frequency
            np.maximum.at(scale, table, ratio**2 / n_pointing)
            np.maximum.at(stretch, table, 1.0 / ratio / n_pointing)
    return largest_w, 0.5 * largest_w * scale, stretch


def _pointings(ps_xdt):
    """``[n, 2]``, the pointings of all antennas and times. An antenna without data can have
    no direction: it is left out."""
    pointing_lm = np.concatenate(
        [
            ms_xdt["tangent_plane_geometry_xds"].POINTING_LM.values.reshape(-1, 2)
            for ms_xdt in ps_xdt.values()
        ]
    )
    return pointing_lm[np.isfinite(pointing_lm).all(axis=-1)]


def _check_pixels(img_xds, support):
    """Refuse pixels that are too large for tables with this ``support`` on the uv grid, in
    wavelengths. The width of the uv plane is 1 / pixel, whatever the size of the grid."""
    pixel = max(abs(float(img_xds[axis][1] - img_xds[axis][0])) for axis in ("l", "m"))
    if 2.0 * support * pixel >= 1.0:
        raise ValueError(
            f"The pixels of the image must be smaller than {0.5 / support:.4g} rad for a "
            f"gridder with these beams, got {pixel:.4g} rad: the transform of the beams is "
            "wider than the uv plane of the image."
        )


def _uv_cell(ps_xdt, img_xds, beam_radius):
    """The smaller side of a cell of the uv grid for these pointings, in wavelengths."""
    size = beam_grid_size(img_xds, _pointings(ps_xdt), beam_radius)
    pixel = [abs(float(img_xds[axis][1] - img_xds[axis][0])) for axis in ("l", "m")]
    return min(1.0 / (n * d) for n, d in zip(size, pixel, strict=True))


def _w_layers(beams, largest_w, w_rest, n_w_layers, uv_cell):
    """Width of the w layers, and for each frequency the values of ``w'`` of its table.

    ``w_rest`` is the largest ``w'`` of each frequency for one layer, and ``uv_cell`` the
    side of a cell of the uv grid. All in wavelengths.

    Fewer layers need fewer FFTs, but a wider support needs more time in the kernel. These
    are the seconds of both for one channel of the VLASS (303000 visibilities, four images of
    7200 x 7200 pixels, 4 threads), with a star for the number that the limits give::

        layers                       1    2    3    4    5    6    8    9
        round beam                  10*  13   16   21        30
        round beam, 4 times the w   28   22   24*  28        39        54
        Jones matrices                   68   58   49   46*  49   55
    """
    # The w term may widen the support by this length.
    limit = beams[0].max_w_cells * uv_cell
    for beam in beams:
        # Then the second value of w' does not need more than this limit.
        beam.step[2] = min(beam.step[2], limit / beam.radius)
    step = np.array([beam.step[2] for beam in beams])
    n_cell = np.max(w_rest / step)
    w_values_in_memory = min(beam.w_values_in_memory for beam in beams)
    if n_w_layers is None:
        n_value = min(np.ceil(n_cell) + 1, beams[0].max_w_values, w_values_in_memory)
        allowed = [
            _allowed_w(beam, beam.step[2] * np.arange(n_value), limit) for beam in beams
        ]
        n_w_layers = np.ceil(np.max(w_rest / allowed))
    elif n_cell / n_w_layers > w_values_in_memory - 1:
        raise ValueError(
            f"With n_w_layers={n_w_layers} the tables of a channel of the image would have "
            f"more than {MAX_TABLE_SIZE >> 20} MB. Give at least "
            f"{np.ceil(n_cell / (w_values_in_memory - 1)):.0f}."
        )
    n_value = np.ceil(np.max(w_rest / n_w_layers / step)) + 1
    # A little more than the largest w, so that no other layer begins there.
    width = largest_w * (1.0 + 1e-9) / n_w_layers
    return width, [of_channel * np.arange(n_value) for of_channel in step]


def _support_and_size(beams, w_values):
    """The support ``[n_frequency, n_pair, n_w]`` (wavelengths) of the tables, and the
    numbers of samples along ``x`` and ``y`` that are enough for all of them."""
    support = np.stack(
        [beam.support(w) for beam, w in zip(beams, w_values, strict=True)]
    )
    sizes = [beam.size(np.max(s)) for beam, s in zip(beams, support, strict=True)]
    return support, np.max(sizes, axis=0)


def _allowed_w(beam, w, limit):
    """The last of the values of ``w'`` that widens no table by more than ``limit``."""
    support = beam.support(w)
    wider = np.max(support - support[:, :1], axis=0)
    return w[max(np.flatnonzero(wider <= limit)[-1], 1)]


def _table_step(offset, power, tolerance):
    """Step of a table along the axis that belongs to ``offset``, for a third of the
    tolerance. ``power`` is the square of the beam at the offsets."""
    fourth_moment = np.sum(power * offset**4) / np.sum(power)
    return np.sqrt(tolerance / 3.0 / 1.5 / np.sqrt(fourth_moment))


def _radius_of_support(radius, power, tolerance):
    """The smallest radius beyond which less than a third of the tolerance is lost.

    ``power`` is the square of the transform for equal parts of the uv plane.
    """
    order = np.argsort(-radius)
    lost = np.cumsum(power[order])
    return radius[order[np.argmax(lost > (tolerance / 3.0) ** 2 * lost[-1])]]


def _transform_power(product, one_minus_cos, w, offset, processing_function_threads):
    """The lengths of ``nu`` on a raster, and the square of the transform of ``product``,
    ``[n_element, n, n]``, with the w term there."""
    # Zeros around the product give two samples in the finest structure.
    shape = (2 * offset.size, 2 * offset.size)
    nu = fft.fftfreq(shape[0], offset[1] - offset[0])
    wave = np.exp(2j * np.pi * w * one_minus_cos)
    power = np.zeros(shape)
    for of_element in product:
        transform = fft.fft2(
            of_element * wave,
            shape,
            processing_function_threads=processing_function_threads,
            fft_backend="scipy",
        )
        power += np.abs(transform) ** 2
    return np.hypot(nu[:, None], nu).ravel(), power.ravel()


class _RoundBeam:
    """The transform of the round beam of a channel, a function of the length of ``nu``."""

    # The limits of _w_layers. The table is small, also with many values of w'.
    max_w_cells, max_w_values, w_values_in_memory = 16, 257, np.inf

    def __init__(self, radius, power_beam, tolerance):
        self.radius = radius[min(np.flatnonzero(power_beam)[-1] + 1, len(radius) - 1)]
        self._offset, self._tolerance = np.asarray(radius), tolerance
        self._one_minus_cos = 1.0 - np.sqrt(1.0 - self._offset**2)
        # The trapezoidal rule for rings, with its correction for the slope of the
        # integrand in the middle.
        width = radius[1] - radius[0]
        area = 2.0 * np.pi * self._offset * width / (1.0 - self._one_minus_cos)
        area[0] = np.pi * width**2 / 6.0
        self._beam = power_beam * area
        power = power_beam**2 * area
        step = _table_step(self._offset, power, tolerance)
        self.step = np.array(
            [step, step, _table_step(self._one_minus_cos, power, tolerance)]
        )

    def _transform(self, w, shape):
        """``[n_length, n_w]``. ``shape [n_length, n_radius]`` is the integral over the
        angle, a function of ``2 pi`` times length and radius."""
        phase = 2.0 * np.pi * np.outer(self._one_minus_cos, w)
        return shape @ (self._beam[:, None] * np.exp(1j * phase))

    def support(self, w):
        """``[1, n_w]``"""
        from scipy.special import j0

        end = _ROUND_RANGE / self.radius + w[-1] * self.radius
        length = np.arange(0.0, end, self.step[0])
        shape = j0(2.0 * np.pi * np.outer(length, self._offset))
        transform = self._transform(w, shape)
        power = np.abs(transform) ** 2 * length[:, None]
        support = [_radius_of_support(length, p, self._tolerance) for p in power.T]
        limit = _ROUND_MAX_SUPPORT / self.radius + w[-1] * self.radius
        if max(support) > limit:
            raise ValueError(
                f"The transform of the round beam is wider than {limit:.4g} wavelengths "
                f"for tolerance={self._tolerance:g}: the end of the beam at "
                f"{self.radius:.4g} rad is not smooth enough. Give a larger tolerance."
            )
        return np.array([support])

    def size(self, support):
        """Numbers of samples along ``x`` and ``y``."""
        return int(np.ceil(support / self.step[0])) + 2, 1

    def fill_table(self, table, w):
        """``table`` is ``[1, n_w, n_x, 1, 1]``."""
        from scipy.special import j0, j1

        n_x = table.shape[2]
        z = 2.0 * np.pi * self.step[0] * np.outer(np.arange(n_x), self._offset)
        # The mean factor of the interpolation is 1 + step**2 / 12 times the second
        # derivative, which is j1(z) / z - j0(z) for j0(z).
        j1_over_z = np.divide(j1(z), z, out=np.full_like(z, 0.5), where=z > 0.0)
        change = (2.0 * np.pi * self.step[0] * self._offset) ** 2 / 12.0
        shape = j0(z) - change * (j1_over_z - j0(z))
        shape /= np.sinc(self.step[2] * self._one_minus_cos) ** 2
        table[0, :, :, 0, 0] = self._transform(w, shape).T


class _BeamProducts:
    """The transforms of the products of two Jones matrices at one frequency, for the
    ordered ``pairs`` ``[n_pair, 2]`` of the beam models ``{number: packed model}``.

    ``max_size`` is the limit for the tables of all pairs, in bytes.
    """

    # The limits of _w_layers. A larger table does not fit into the cache.
    max_w_cells, max_w_values = 4, 17

    def __init__(
        self,
        models,
        pairs,
        frequency,
        elements,
        radius,
        tolerance,
        max_size,
        processing_function_threads,
    ):
        self._models, self._pairs, self._frequency = models, pairs.tolist(), frequency
        self._elements, self._tolerance = elements, tolerance
        self._max_size, self._threads = max_size, processing_function_threads
        self.radius = radius
        diameters = {i: aperture_diameters(model) for i, model in models.items()}
        if not radius < 1.0:
            smallest = min(diameters, key=lambda i: diameters[i][0])
            raise ValueError(
                f"The beam model {self._name(smallest)} is too wide for a table at "
                f"{frequency:.6g} Hz: the products of the beams would end at "
                f"{radius:.4g} rad from the pointing, behind the horizon. "
                f"{_WAYS_WITHOUT_TABLE}"
            )
        largest = max(diameter for _, diameter in diameters.values())
        self._aperture = largest / (SPEED_OF_LIGHT / frequency)
        self._raster_steps = _RASTER_STEPS
        offset, one_minus_cos, *raster = self._raster(0.0)
        power = np.zeros_like(one_minus_cos)
        for pair in self._pairs:
            for of_element in self._product(*raster, pair):
                power += np.abs(of_element) ** 2
        self.step = np.array(
            [
                _table_step(offset[:, None], power, tolerance),
                _table_step(offset, power, tolerance),
                _table_step(one_minus_cos, power, tolerance),
            ]
        )
        while not self._raster_is_fine_enough():
            self._raster_steps *= 2

    def _name(self, number):
        """The name of a beam model in a message."""
        model = self._models[number]
        return f"{number} ({model.get('func', model['kind'])})"

    def _raster_is_fine_enough(self):
        """If the circle of the support is in the range of the transform. Refuses the models
        if their tables would be too large."""
        offset, one_minus_cos, *raster = self._raster(0.0)
        largest = 0.0
        for pair in self._pairs:
            transform = _transform_power(
                self._product(*raster, pair), one_minus_cos, 0.0, offset, self._threads
            )
            largest = max(largest, _radius_of_support(*transform, self._tolerance))
            self.w_values_in_memory = self._max_size // self._size_of_one_w(largest)
            # The w term needs two values.
            if self.w_values_in_memory < 2:
                self._refuse(pair)
        return largest <= 0.5 * self._raster_steps * self._aperture

    def _size_of_one_w(self, support):
        """The bytes of the tables of all pairs for one value of ``w'``."""
        n_value = len(self._pairs) * self._elements.size * np.prod(self.size(support))
        return _VALUE_SIZE * n_value

    def _refuse(self, pair):
        """The error for tables that are too large, with a pair of beam models that needs
        this size."""
        n_value = self._max_size / (2 * _VALUE_SIZE * self._elements.size)
        largest = 0.5 * np.sqrt(
            n_value / len(self._pairs) * self.step[0] * self.step[1]
        )
        # A raster with twice the range shows how much is lost.
        self._raster_steps *= 2
        offset, one_minus_cos, *raster = self._raster(0.0)
        length, power = _transform_power(
            self._product(*raster, pair), one_minus_cos, 0.0, offset, self._threads
        )
        reached = 3.0 * np.sqrt(np.sum(power[length > largest]) / np.sum(power))
        names = []
        for number in dict.fromkeys(pair):
            end = self._models[number]["max_rad_1GHz"] * 1e9 / self._frequency
            names.append(
                self._name(number)
                + f", which ends at {end:.4g} rad" * bool(np.isfinite(end))
            )
        raise ValueError(
            "The tables for the products of the beams would have more than "
            f"{self._max_size >> 20} MB at {self._frequency:.6g} Hz with "
            f"tolerance={self._tolerance:g} and {len(self._pairs)} pair(s) of beam models. "
            f"With this size the error is {reached:.1e} for the beam model "
            f"{' and '.join(names)}. A beam that ends with an edge needs large tables. A "
            "larger tolerance helps and, for an aperture model, "
            "beam_params['beyond_valid_radius']='extrapolate'. "
            f"{_WAYS_WITHOUT_TABLE}"
        )

    def _raster(self, largest_w):
        """The beams on a raster that is fine enough for ``w'`` up to ``largest_w``.

        Returns the offsets ``[n]`` along both axes, ``1 - cos(theta)`` ``[n, n]``, and what
        :meth:`_product` takes: the solid angle of a pixel times the cut ``[n, n]`` and
        ``{number: Jones matrices [2, 2, n, n]}``.
        """
        # The w term has this change of its phase, in turns, at the edge of the beam.
        slope = largest_w * self.radius / np.sqrt(1.0 - self.radius**2)
        steps = self._raster_steps * (self._aperture + slope)
        n = next_fft_friendly_size(np.ceil(2.0 * self.radius * steps), even=True)
        width = 2.0 * self.radius / n
        offset = (np.arange(n) + 0.5 - n / 2) * width
        square = offset[:, None] ** 2 + offset**2
        cosine = np.sqrt(1.0 - np.minimum(square, self.radius**2))
        cut = cut_of_beam_products(np.sqrt(square) / self.radius)
        lm = np.stack(np.meshgrid(offset, offset, indexing="ij"), axis=-1)
        jones = {
            number: sample_jones_cpp(
                model, lm.reshape(-1, 2), self._frequency, 0.0, self._threads
            )[:, 0].T.reshape(2, 2, n, n)
            for number, model in self._models.items()
        }
        return offset, 1.0 - cosine, cut * width**2 / cosine, jones

    def _product(self, solid_angle, jones, pair):
        """``[n_element, n, n]``, the products of the Jones matrices of a pair."""
        a, b, c, d = np.unravel_index(self._elements, (2, 2, 2, 2))
        one, two = pair
        return jones[one][a, c].conj() * jones[two][b, d] * solid_angle

    def support(self, w):
        """``[n_pair, n_w]``"""
        offset, one_minus_cos, *raster = self._raster(w[-1])
        support = np.empty((len(self._pairs), len(w)))
        for i_pair, pair in enumerate(self._pairs):
            product = self._product(*raster, pair)
            for i_w, of_table in enumerate(w):
                transform = _transform_power(
                    product, one_minus_cos, of_table, offset, self._threads
                )
                support[i_pair, i_w] = _radius_of_support(*transform, self._tolerance)
        return support

    def largest_support(self, uv_cell):
        """The largest support (wavelengths) that :func:`_w_layers` gives to the tables, for
        data with any ``w``."""
        return np.max(self.support(np.zeros(1))) + self.max_w_cells * uv_cell

    def largest_size(self, uv_cell):
        """The bytes of the tables of all pairs with this support."""
        n_value = min(self.max_w_values, self.w_values_in_memory)
        return int(n_value * self._size_of_one_w(self.largest_support(uv_cell)))

    def require_two_tables(self):
        """Refuse tables at two frequencies that do not fit into the memory together. Each has
        half of it. With half of the values of ``w'`` there are twice as many w layers."""
        if self.w_values_in_memory // 2 <= self.max_w_values // 2:
            raise ValueError(
                f"The tables for the products of the beams at two frequencies near "
                f"{self._frequency / 1e9:.6g} GHz would have more than "
                f"{MAX_TABLE_SIZE >> 20} MB with tolerance={self._tolerance:g} and "
                f"{len(self._pairs)} pair(s) of beam models. A larger tolerance helps. "
                f"{_WAYS_WITHOUT_TABLE}"
            )

    def size(self, support):
        """Numbers of samples along ``x`` and ``y``, odd."""
        return tuple(2 * int(np.ceil(support / step)) + 3 for step in self.step[:2])

    def fill_table(self, table, w):
        """``table`` is ``[n_pair, n_w, n_x, n_y, n_element]``."""
        offset, one_minus_cos, *raster = self._raster(w[-1])
        to_x, to_y = (
            np.exp(2j * np.pi * step * np.outer(np.arange(n) - n // 2, offset))
            for step, n in zip(self.step[:2], table.shape[2:4], strict=True)
        )
        waves = np.exp(2j * np.pi * w[:, None, None] * one_minus_cos)
        for of_pair, pair in zip(table, self._pairs, strict=True):
            product = self._product(*raster, pair)
            product /= np.sinc(self.step[0] * offset[:, None]) ** 2
            product /= np.sinc(self.step[1] * offset) ** 2
            product /= np.sinc(self.step[2] * one_minus_cos) ** 2
            for i_w, i_element in np.ndindex(len(w), len(product)):
                of_pair[i_w, ..., i_element] = (
                    to_x @ (product[i_element] * waves[i_w]) @ to_y.T
                )
