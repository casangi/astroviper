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
  rms for sources all over a mosaic and a tolerance of 1e-3.

A gridder that needs no more than a weight for each pointing takes the round beam of the
array (:mod:`~astroviper.processing_functions.antenna_beams.round_beam`) in place of the
product of the Jones matrices: one number for all correlations, which depends on the
length of ``nu`` only.

One table serves all pointings, parallactic angles and grids, because its steps and its
support are in wavelengths. For data at a frequency ``f`` beside the frequency ``f_t`` of
the table, ``T_f(nu, w') = q**2 T(q nu, q**2 w')`` with ``q = f_t / f``: the beam gets
wider with the wavelength.

The gridders interpolate linearly along ``nu`` and ``w'``. On average this multiplies the
beam with ``sinc**2`` of the offset in units of 1 / step, along each axis. The table holds
the transform of the beam divided by this factor. What remains is an error with the rms
``1.5 (step * offset)**2``, which sets the steps.
"""

from collections.abc import Mapping

import numpy as np
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions import fft
from astroviper.processing_functions.antenna_beams.jones_beams import (
    aperture_diameters,
    join_packed_models,
    mueller_elements,
    packed_model_at_channel,
)
from astroviper.processing_functions.antenna_beams.jones_beams_cpp import (
    sample_jones_cpp,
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
# The raster of the products has this number of steps in one turn of the transform at the
# edge of the table: the next copy of the transform is then four times this edge away. A
# beam that ends with an edge has a wider transform: for it the raster gets finer.
_RASTER_STEPS = 6
# Range of the transform of a round beam in which its support is searched, times radius.
# What is lost behind the range does not count, so the support must not be close to its end.
_ROUND_RANGE = 20
_ROUND_MAX_SUPPORT = 18
# Largest size of the table for a pair of beam models in one channel, in bytes. Beams
# without an edge need up to 800 MB for a tolerance of 1e-4.
_MAX_PAIR_SIZE = 1 << 30
# Tolerance of the table of a gridder. The weight sums need it, too.
_TOLERANCE = 1e-3
_WHAT_WORKS = "Take all 16 elements, or None for one round beam."


@shares_param_docs
def make_aw_term(
    ps_xdt,
    img_xds,
    antenna_responses,
    ms_data_group_in_name,
    round_beam=None,
    mueller_selection=None,
    tolerance=_TOLERANCE,
    n_w_layers=None,
    w_term=True,
    processing_function_threads=1,
):
    """Make the table of the module docstring for the channels of an image.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``tangent_plane_geometry_xds``
        (:func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_tangent_plane_geometry`).
        Their largest ``|w|`` sets the w layers.
    img_xds : xarray.Dataset
        Image, or a window of it.
    antenna_responses : dict
        ``{name: antenna response}`` from
        :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`,
        all with the same beam models.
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
        most 17 values of ``w'``, and a pair of beam models has at most 1 GB in a channel.
        For the round beam these are 16 cells and 257 values.
    w_term : bool, optional
        ``False`` leaves the w term out of the table: one value, ``w' = 0``, and one layer
        for all data.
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
          table for an ordered pair of beam models in a channel of the image, -1 for
          models that no antenna has. There is one ``time``, for all data.
        - ``TABLE_FREQUENCY`` ``(table)`` float64, Hz: that of the image channel.
        - ``TABLE_STEP`` ``(table, table_axis)`` float64, wavelengths: steps of ``x``,
          ``y`` and ``w``.
        - ``SUPPORT`` ``(table, w)`` float64, wavelengths: the length of ``nu`` beyond
          which less than a third of ``tolerance`` is lost.
        - ``BEAM_RADIUS`` ``(frequency)`` float64, rad: the distance from the pointing at
          which the beam ends in a channel of the image.

        The attributes are ``w_layer_width`` (wavelengths; infinite without the w term),
        ``beam_radius`` (rad; the largest ``BEAM_RADIUS``), ``tolerance`` and
        ``mueller_selection``.

    Raises
    ------
    KeyError
        If ``antenna_responses`` does not have a Measurement Set of ``ps_xdt``.
    ValueError
        If not exactly one of ``round_beam`` and ``mueller_selection`` is given, for a
        selection without the exchanged elements, for a wrong shape or value, or if the
        numbers of beam models differ. Also if a pair of beam models would have more than
        1 GB in a channel: for a beam that ends with an edge, or with a small
        ``n_w_layers``.
    NotImplementedError
        For Jones matrices of a beam model that depends on the elevation.

    Notes
    -----
    A layer ``k`` holds the data with ``k <= w / w_layer_width < k + 1``, after those with
    ``w < 0`` were replaced by their conjugates at ``-(u, v, w)``.

    The packed beam models have the values for the channels of the data. A table takes
    those of the channel that is nearest to the channel of the image.
    """
    missing = [name for name in ps_xdt if name not in antenna_responses]
    if missing:
        raise KeyError(
            f"antenna_responses has no {missing}; it has {list(antenna_responses)}."
        )
    if (round_beam is None) == (mueller_selection is None):
        raise ValueError("Give either round_beam or mueller_selection.")
    if not 0.0 < tolerance < 1.0:
        raise ValueError(f"tolerance must be between 0 and 1, got {tolerance!r}.")
    if n_w_layers is not None and (n_w_layers < 1 or not w_term):
        raise ValueError(
            "n_w_layers must be None or at least 1, and None without the w term, got "
            f"{n_w_layers!r}."
        )
    responses = {name: antenna_responses[name] for name in ps_xdt}
    n_models = {name: len(r["beam_models"]) for name, r in responses.items()}
    if len(set(n_models.values())) != 1:
        raise ValueError(
            f"The numbers of beam models must be the same everywhere, got {n_models}."
        )
    n_model = next(iter(n_models.values()))
    if round_beam is not None:
        elements = np.empty(0, dtype=np.int64)
        beams, pair_table = _round_beams(
            round_beam, img_xds.sizes["frequency"], n_model, tolerance
        )
    else:
        elements = elements_of_table(mueller_selection, responses)
        beams, pair_table = _beam_products(
            ps_xdt,
            img_xds.frequency.values,
            responses,
            elements,
            n_model,
            tolerance,
            processing_function_threads,
        )
    beam_radius = max(beam.radius for beam in beams)
    w_layer_width, w_values = np.inf, [np.zeros(1) for _ in beams]
    if w_term:
        largest_w, w_rest = _w_range(ps_xdt, img_xds, ms_data_group_in_name)
        limit = beams[0].max_w_cells * _uv_cell(ps_xdt, img_xds, beam_radius)
        w_layer_width, w_values = _w_layers(beams, largest_w, w_rest, n_w_layers, limit)

    # Tables follow each other: the pairs of the first channel, then those of the second.
    support = np.stack(
        [beam.support(w) for beam, w in zip(beams, w_values, strict=True)]
    )
    size = np.max(
        [beam.size(np.max(s)) for beam, s in zip(beams, support, strict=True)], axis=0
    )
    n_table, n_w = support.shape[1:]
    table = _empty_table((len(beams), n_table, n_w, *size, max(elements.size, 1)))
    for of_channel, beam, w in zip(table, beams, w_values, strict=True):
        beam.fill_table(of_channel, w)
    table_index = pair_table + n_table * np.arange(len(beams))[:, None, None]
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
            "TABLE_FREQUENCY": (
                "table",
                np.repeat(img_xds.frequency.values, n_table).astype(np.float64),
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
            "BEAM_RADIUS": (
                "frequency",
                np.array([beam.radius for beam in beams]),
                {"units": "rad"},
            ),
        },
        coords={"frequency": img_xds.frequency.values, "table_axis": ["x", "y", "w"]},
        attrs={
            "w_layer_width": float(w_layer_width),
            "beam_radius": float(beam_radius),
            "tolerance": float(tolerance),
            "mueller_selection": elements.tolist(),
        },
    )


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
        aw_term_params["mueller_selection"] = _with_exchanged(selection).tolist()
    n_w_layers = aw_term_params.get("n_w_layers")
    if n_w_layers is not None:
        try:
            require_integer("n_w_layers", n_w_layers, minimum=1)
        except TypeError as error:
            raise ValueError(str(error)) from error
        aw_term_params["n_w_layers"] = int(n_w_layers)
    return aw_term_params, anti_alias_params


def _with_exchanged(mueller_selection):
    """The elements in increasing order. With ``(ab, cd)`` there must be ``(ba, dc)``."""
    elements = np.unique(mueller_elements(mueller_selection))
    a, b, c, d = np.unravel_index(elements, (2, 2, 2, 2))
    exchanged = np.ravel_multi_index((b, a, d, c), (2, 2, 2, 2))
    missing = np.setdiff1d(exchanged, elements)
    if missing.size:
        raise ValueError(
            "mueller_selection must hold for each element (ab, cd) also (ba, dc), got "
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


def elements_of_table(mueller_selection, antenna_responses):
    """The elements of the Mueller matrix in increasing order, if a table can have them.

    Parameters
    ----------
    mueller_selection : sequence of int
        As for :func:`make_aw_term`.
    antenna_responses : dict
        ``{name: antenna response}`` as for :func:`make_aw_term`.

    Returns
    -------
    numpy.ndarray, [n_element] int64

    Raises
    ------
    ValueError
        For a selection without the exchanged elements, or not all 16 elements for linear
        receptors.
    NotImplementedError
        If a beam model of an antenna depends on the elevation.
    """
    elements = _with_exchanged(mueller_selection)
    circular = all(r["circular_receptors"] for r in antenna_responses.values())
    if not circular and elements.size != 16:
        raise ValueError(
            "mueller_selection must hold all 16 elements for linear receptors, because "
            f"they mix when the antennas turn, got {elements.tolist()}. {_WHAT_WORKS}"
        )
    for response in antenna_responses.values():
        for i_model in np.unique(response["beam_model_map"]):
            if np.size(response["beam_models"][i_model].get("elevation", 0.0)) > 1:
                raise NotImplementedError(
                    f"The beam model {i_model} depends on the elevation, and the table "
                    "of its Jones matrices has no elevation. mueller_selection must be "
                    f"None, which takes a round beam, got {elements.tolist()}."
                )
    return elements


def _round_beams(round_beam, n_frequency, n_model, tolerance):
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
    return beams, np.zeros((n_model, n_model), dtype=np.int64)


def _beam_products(
    ps_xdt,
    image_frequency,
    responses,
    elements,
    n_model,
    tolerance,
    processing_function_threads,
):
    """The products of the beams of each channel, and the table for each pair of models."""
    used = _used_models(responses)
    beams = [
        _BeamProducts(
            _models_at_frequency(ps_xdt, responses, frequency),
            used,
            frequency,
            elements,
            tolerance,
            processing_function_threads,
        )
        for frequency in image_frequency
    ]
    pair_table = np.full((n_model, n_model), -1, dtype=np.int64)
    pair_table[np.ix_(used, used)] = np.arange(used.size**2).reshape(used.size, -1)
    return beams, pair_table


def _used_models(responses):
    """The numbers of the beam models that an antenna has."""
    return np.unique(np.concatenate([r["beam_model_map"] for r in responses.values()]))


def _models_at_frequency(ps_xdt, responses, frequency):
    """The beam models that an antenna has, at the channel of the data that is nearest."""
    name, channel = _nearest_channel(ps_xdt, frequency)
    models = responses[name]["beam_models"]
    return [
        packed_model_at_channel(models[i], channel) for i in _used_models(responses)
    ]


def radius_of_beam_products(
    ps_xdt, image_frequency, antenna_responses, tolerance=_TOLERANCE
):
    """Radius at which the products of two beams end in a table of Jones matrices.

    Parameters
    ----------
    ps_xdt, antenna_responses, tolerance
        As for :func:`make_aw_term`.
    image_frequency : numpy.ndarray, [n_frequency], Hz

    Returns
    -------
    numpy.ndarray, [n_frequency], rad
        ``BEAM_RADIUS`` of :func:`make_aw_term` with ``mueller_selection``.
    """
    return np.array(
        [
            _product_radius(
                _models_at_frequency(ps_xdt, antenna_responses, frequency),
                frequency,
                tolerance,
            )
            for frequency in image_frequency
        ]
    )


def beam_models_of_table(ps_xdt, img_xds, antenna_responses):
    """The beams that a gridder with a table of Jones matrices gives to the data.

    The table has the beam models at one frequency for each channel of the image. For data
    beside this frequency the beams get wider with the wavelength, and do not change in
    another way.

    Parameters
    ----------
    ps_xdt, img_xds, antenna_responses
        As for :func:`make_aw_term`.

    Returns
    -------
    dict
        ``{name: list of dict}``: the beam models of each antenna response, packed for the
        channels of its Measurement Set, with the values that the table has.
    """
    nearest = [
        _nearest_channel(ps_xdt, frequency) for frequency in img_xds.frequency.values
    ]
    beam_models = {}
    for name, ms_xdt in ps_xdt.items():
        channels = [nearest[channel] for channel in get_frequency_map(img_xds, ms_xdt)]
        beam_models[name] = [
            join_packed_models(
                [
                    packed_model_at_channel(
                        antenna_responses[of_name]["beam_models"][i_model], channel
                    )
                    for of_name, channel in channels
                ],
                ms_xdt.frequency.values,
            )
            for i_model in range(len(antenna_responses[name]["beam_models"]))
        ]
    return beam_models


def _product_radius(models, frequency, tolerance):
    """The radius (rad) of the products of packed beam models at one frequency."""
    wavelength = SPEED_OF_LIGHT / frequency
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


def _w_range(ps_xdt, img_xds, ms_data_group_in_name):
    """The largest ``|w|`` of the data, and for each channel of the image the largest
    ``w'`` for a table if all data are in one layer. Both in wavelengths."""
    largest_w, scale = 1.0, np.ones(img_xds.sizes["frequency"])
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
        channel = get_frequency_map(img_xds, ms_xdt)
        ratio = img_xds.frequency.values[channel] / frequency
        np.maximum.at(scale, channel, ratio**2 / n_pointing)
    return largest_w, 0.5 * largest_w * scale


def _uv_cell(ps_xdt, img_xds, beam_radius):
    """The smaller side of a cell of the uv grid for these pointings, in wavelengths."""
    pointing_lm = np.concatenate(
        [
            ms_xdt["tangent_plane_geometry_xds"].POINTING_LM.values.reshape(-1, 2)
            for ms_xdt in ps_xdt.values()
        ]
    )
    size = beam_grid_size(img_xds, pointing_lm, beam_radius)
    pixel = [abs(float(img_xds[axis][1] - img_xds[axis][0])) for axis in ("l", "m")]
    return min(1.0 / (n * d) for n, d in zip(size, pixel, strict=True))


def _w_layers(beams, largest_w, w_rest, n_w_layers, limit):
    """Width of the w layers, and for each channel the values of ``w'`` of its table.

    ``w_rest`` is the largest ``w'`` of each channel for one layer, and ``limit`` the length
    by which the w term may widen the support. All in wavelengths.

    Fewer layers need fewer FFTs, but a wider support needs more time in the kernel. These
    are the seconds of both for one channel of the VLASS (303000 visibilities, four images of
    7200 x 7200 pixels, 4 threads), with a star for the number that the limits give::

        layers                       1    2    3    4    5    6    8    9
        round beam                  10*  13   16   21        30
        round beam, 4 times the w   28   22   24*  28        39        54
        Jones matrices                   68   58   49   46*  49   55
    """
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
            f"With n_w_layers={n_w_layers} the table for a pair of beam models would have "
            f"more than {_MAX_PAIR_SIZE >> 20} MB in a channel. Give at least "
            f"{np.ceil(n_cell / (w_values_in_memory - 1)):.0f}."
        )
    n_value = np.ceil(np.max(w_rest / n_w_layers / step)) + 1
    # A little more than the largest w, so that no other layer begins there.
    width = largest_w * (1.0 + 1e-9) / n_w_layers
    return width, [of_channel * np.arange(n_value) for of_channel in step]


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


def _transform_power(products, one_minus_cos, w, offset, processing_function_threads):
    """The lengths of ``nu`` on a raster, and the square of the transform of ``products``,
    ``[n_element, n, n]``, with the w term there."""
    # Zeros around the products give two samples in the finest structure.
    shape = (2 * offset.size, 2 * offset.size)
    nu = fft.fftfreq(shape[0], offset[1] - offset[0])
    wave = np.exp(2j * np.pi * w * one_minus_cos)
    transform = fft.fft2(
        products * wave,
        shape,
        processing_function_threads=processing_function_threads,
        fft_backend="scipy",
    )
    power = np.sum(np.abs(transform) ** 2, axis=0)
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
    """The transforms of the products of two Jones matrices at one frequency, for all
    ordered pairs of the beam models."""

    # The limits of _w_layers. A larger table does not fit into the cache.
    max_w_cells, max_w_values = 4, 17

    def __init__(
        self,
        models,
        model_numbers,
        frequency,
        elements,
        tolerance,
        processing_function_threads,
    ):
        self._models, self._frequency = models, frequency
        self._elements, self._tolerance = elements, tolerance
        self._threads = processing_function_threads
        self._names = [
            f"{i} ({model.get('func', model['kind'])})"
            for i, model in zip(model_numbers, models, strict=True)
        ]
        self.radius = _product_radius(models, frequency, tolerance)
        largest = max(aperture_diameters(model)[1] for model in models)
        self._aperture = largest / (SPEED_OF_LIGHT / frequency)
        self._raster_steps = _RASTER_STEPS
        offset, one_minus_cos, product = self._products(0.0)
        power = np.sum(np.abs(product) ** 2, axis=(0, 1))
        self.step = np.array(
            [
                _table_step(offset[:, None], power, tolerance),
                _table_step(offset, power, tolerance),
                _table_step(one_minus_cos, power, tolerance),
            ]
        )
        while not self._raster_is_fine_enough():
            self._raster_steps *= 2

    def _raster_is_fine_enough(self):
        """If the circle of the support is in the range of the transform. Refuses the models
        if their table would be too large."""
        support = self.support(np.zeros(1))[:, 0]
        size_of_one_w = 8 * self._elements.size * np.prod(self.size(support.max()))
        self.w_values_in_memory = _MAX_PAIR_SIZE // size_of_one_w
        # The w term needs two values.
        if self.w_values_in_memory < 2:
            self._refuse(np.argmax(support))
        return support.max() <= 0.5 * self._raster_steps * self._aperture

    def _refuse(self, i_pair):
        """The error for a pair of beam models with a table that is too large."""
        n_value = _MAX_PAIR_SIZE / (2 * 8 * self._elements.size)
        largest = 0.5 * np.sqrt(n_value * self.step[0] * self.step[1])
        # A raster with twice the range shows how much is lost.
        self._raster_steps *= 2
        offset, one_minus_cos, products = self._products(0.0)
        length, power = _transform_power(
            products[i_pair], one_minus_cos, 0.0, offset, self._threads
        )
        reached = 3.0 * np.sqrt(np.sum(power[length > largest]) / np.sum(power))
        one, two = divmod(i_pair, len(self._models))
        raise ValueError(
            f"The table for the beam models {self._names[one]} and {self._names[two]} at "
            f"{self._frequency:.6g} Hz would have more than {_MAX_PAIR_SIZE >> 20} MB for "
            f"tolerance={self._tolerance:g}. With this size it reaches {reached:.1e}. Give "
            "a larger tolerance or, if the beam of an aperture model ends with an edge at "
            "its valid radius, beyond_valid_radius='extrapolate'. The direct sum predicts "
            "the visibilities of any beam."
        )

    def _products(self, largest_w):
        """The products on a raster that is fine enough for ``w'`` up to ``largest_w``.

        Returns the offsets ``[n]`` along both axes, ``1 - cos(theta)`` ``[n, n]`` and the
        products times the solid angle of a pixel ``[n_pair, n_element, n, n]``.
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
        jones = np.stack(
            [
                sample_jones_cpp(
                    model, lm.reshape(-1, 2), self._frequency, 0.0, self._threads
                )[:, 0].T
                for model in self._models
            ]
        ).reshape(-1, 2, 2, n, n)
        a, b, c, d = np.unravel_index(self._elements, (2, 2, 2, 2))
        product = jones[:, None, a, c].conj() * jones[None, :, b, d]
        product *= cut * width**2 / cosine
        return offset, 1.0 - cosine, product.reshape(-1, a.size, n, n)

    def support(self, w):
        """``[n_pair, n_w]``"""
        offset, one_minus_cos, products = self._products(w[-1])
        support = np.empty((len(products), len(w)))
        for i_pair, i_w in np.ndindex(support.shape):
            transform = _transform_power(
                products[i_pair], one_minus_cos, w[i_w], offset, self._threads
            )
            support[i_pair, i_w] = _radius_of_support(*transform, self._tolerance)
        return support

    def size(self, support):
        """Numbers of samples along ``x`` and ``y``, odd."""
        return tuple(2 * int(np.ceil(support / step)) + 3 for step in self.step[:2])

    def fill_table(self, table, w):
        """``table`` is ``[n_pair, n_w, n_x, n_y, n_element]``."""
        offset, one_minus_cos, products = self._products(w[-1])
        products /= np.sinc(self.step[0] * offset[:, None]) ** 2
        products /= np.sinc(self.step[1] * offset) ** 2
        products /= np.sinc(self.step[2] * one_minus_cos) ** 2
        to_x, to_y = (
            np.exp(2j * np.pi * step * np.outer(np.arange(n) - n // 2, offset))
            for step, n in zip(self.step[:2], table.shape[2:4], strict=True)
        )
        for i_pair, i_w in np.ndindex(table.shape[:2]):
            wave = np.exp(2j * np.pi * w[i_w] * one_minus_cos)
            for i_element, product in enumerate(products[i_pair]):
                table[i_pair, i_w, ..., i_element] = to_x @ (product * wave) @ to_y.T
