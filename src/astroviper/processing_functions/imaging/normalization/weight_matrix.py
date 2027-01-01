"""The weight matrix of an image: from the weighted sum of the data to flat noise and flat sky.

The data see a source through the beams of the antennas: away from the pointing its
Stokes parameters are weaker, and mixed. A gridder leaves this in the image. One matrix
for each direction takes it out, once, after the gridding.

For a direction with ``n = sqrt(1 - l**2 - m**2)``, ``S`` are the Stokes parameters of a
source, and ``T`` takes them to the correlations. ``V_k`` is a visibility, ``M_k`` its
Mueller matrix, ``W_k`` its imaging weight and ``w_k`` its weight, ``1 / sigma**2`` of the
real part. ``G_k`` is the beam that the gridder applies to the visibility, 1 for a gridder
without one. ``a`` is the power of ``n`` that the gridder leaves in the image of a source
(``n_power``). Each correlation has its own sums::

    I_W = n^a Re T^-1 [sum_k G_k^H W_k V_k exp(-2 pi i phase_k)] / sum_k W_k     image of the gridder
    D   = n^a Re T^-1 [sum_k G_k^H W_k M_k T] / sum_k W_k                    I_W = D S at a source
    N   = n^(2 a) Re T^-1 [sum_k G_k^H W_k^2 / w_k G_k] T^-H / (sum_k W_k)^2 covariance of the noise

    sigma_I = sqrt([D^-1 N D^-T]_II)     noise of Stokes I in D^-1 I_W
    P       = min(sigma_I) / sigma_I     effective primary beam
    F       = P D^-1

``F I_W`` is the **flat noise** image: its noise in Stokes I is the same everywhere, and a
source has the value ``P S``. ``F I_W / P`` is the **flat sky** image, with the value
``S``. ``D`` and ``N`` get 1e-5 of their largest Stokes I element on the diagonal, so that
``F`` is finite where no beam reaches. The minimum of ``sigma_I`` is that of the raster
below, which is a little larger than the image: if the best place is outside of the image,
``P`` is below 1 everywhere in it.

The flat noise image also tells how much a change ``x`` of ``P S`` lowers the sum of
``W_k`` times the squared residual visibilities: by ``2 B sum x F I_W`` over the pixels for
a small one, where ``B`` is the sum of ``W_k |M_k,II|^2`` over the parallel hands at the best
place. With natural weights ``B`` is ``1 / min(sigma_I)^2``.

In Q, U and V the noise of ``F I_W`` is about the same where ``P`` is above 0.01. Near the
first null of the beams a gridder without a beam makes it many times larger: for a Stokes
parameter of the cross hands ``D`` has the mean of the product of the beams of the two
receptors. This product changes its sign with the parallactic angle there, so that its mean
can be 0.

Of the effects of measured data
(:mod:`~astroviper.processing_functions.visibility_prediction.data_effects`) ``M_k`` has the
apparent directions and frequencies at the beams, and not the means over a channel and an
integration, whose loss depends on the baseline: the cycles correct it, as the residual
images show it. The gridders apply their beams at the directions of the catalogue, and so
does ``G_k``. The flux density is right in any case, because ``D`` has the products of both.

With two correlations the matrices are 2 x 2: Stokes I and V, or I and Q. A source has the
values ``P S`` then only if the other two Stokes parameters, which the data do not tell, are
0 or do not leak into these.

A beam model can end where it still has power, and ``D`` has a step there. The splines below
cannot follow a step. So the sums take beams that go on, also for ``G_k``
(:func:`~astroviper.processing_functions.antenna_beams.jones_beams.beam_without_end`), and
:func:`cut_primary_beam` multiplies ``P`` at the pixels by the part of the response in Stokes
I that is left with the ends::

    c = sum_k G_k W_k M_k,II (both antennas of k have a beam there) / sum_k G_k W_k M_k,II

The noise is the same with and without ends, so ``c P`` is the effective primary beam of the
data. ``F I_W`` has the value ``c P S`` at a source, apart from leakage between the Stokes
parameters if the beams of the antennas differ. Where ``P`` is 0 no baseline sees the sky:
nothing is cleaned there, and the flat sky image is NaN.

:func:`make_weight_sums` makes the sums at the nodes of a raster and
:func:`make_normalization` makes ``F`` and ``P`` from them, on a finer raster. Between the
nodes are cubic splines. A continuum image has one ``F`` and one ``P`` for all of its image
channels
(:mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization`).

Q and U refer here, as in ``I_W`` and ``F I_W``, to the axis ``m`` of the image, carried from
the tangent point to the direction. So the matrices are smooth, also near a pole of the sky,
and a source has the same Q and U in all sidelobes of its image, as the cycles subtract it.
:func:`~astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north.turn_polarization_to_north`
turns the images to north at the pixel after the cycles.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT
from scipy.interpolate import (
    BSpline,
    CubicSpline,
    RectBivariateSpline,
    make_interp_spline,
)

from astroviper.processing_functions.antenna_beams.jones_beams import (
    aperture_diameters,
    beam_at_frequencies,
    beam_without_end,
    sample_jones_on_rings,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    directional_cosines,
    inverse_sin_project,
    meridian_convergence,
    sin_project,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
    select_transform_matrix,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
    beam_models_of_table,
    cut_of_beam_products,
    elements_of_table,
    radius_of_beam_products,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.imaging.utils.plane_mapping import (
    get_polarization_map,
    get_time_map,
)
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks
from astroviper.processing_functions.imaging.weight_statistics import valid_sample_mask
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    ANTENNA_ANGLES,
    EFFECTS_IN_TIME,
    antenna_response_without_ends,
    mean_antenna_response,
)
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    image_reference_direction,
    turn_of_north,
)
from astroviper.processing_functions.visibility_prediction.point_source_visibilities import (
    add_point_source_visibilities,
)
from astroviper.utils.param_docs import shares_param_docs
from astroviper.utils.polarization_labels import polarization_index
from astroviper.utils.value_checks import require_shape

# Step of the raster of the sums, in units of wavelength / diameter of the largest
# aperture. The beam of an aperture has no finer structure than this ratio: the splines have
# errors of 1e-4 of the sum of weights. Beam polynomials have a kink where they reach 0 and
# CASA's Airy disk a narrow peak at its centre: with half of this step their errors are below
# 1e-3 where the power is above 0.05.
_RASTER_STEP = 0.11
# Steps of the raster of F and P in one step of the sums. Where the beam is weak, F is much
# steeper than D: with one step, a source at 10 % of the beam would have an error of 1e-2.
_FINE_STEPS = 3
_REGULARIZATION = 1e-5
# Integrations see the same beam if the pointings differ by less than this part of
# wavelength / diameter, and the angles by less than this (rad). Together they get their
# mean geometry. The error is of second order, up to 3e-4 of the sum of weights, but of
# first order, up to 3e-3, if the flags of a correlation change between them.
_SAME_POINTING = 0.01
_SAME_ANGLE = 0.1
# Integrations look at one place of the sky if the mean pointings of the array differ by less
# than this part of wavelength / diameter. Channels have one end of the beam if their
# frequencies differ by less than about this part, and beam models are of one kind if their
# ends and their diameters do.
_ONE_PLACE = 0.25
_ONE_END = 0.02
_ONE_KIND = 0.1
# About so many directions of antennas at one place tell which part of the baselines sees a
# pixel. A part of the response below the last number is not known well enough and counts as
# none.
_N_DIRECTIONS = 128
_SMALLEST_PART = 0.01
# Memory of the arrays for one block of data, pixels in one block of the image, and numbers in
# one block of pixels and antennas, which stays in the cache of a core.
_BLOCK_BYTES = 32 << 20
_BLOCK_PIXELS = 1 << 16
_BLOCK_ANTENNAS = 1 << 17
# Radii of the table of the cut. Its linear interpolation has an error of 4e-6.
_CUT_RADII = 2001
# Where the sums take the beams.
BEAM_FREQUENCIES = ("data", "image")
# The parts of an antenna response with an axis of integrations.
_PER_INTEGRATION = (*ANTENNA_ANGLES, "pointing_ra_dec", "phase_center_ra_dec")


@shares_param_docs
def make_weight_sums(
    ps_xdt,
    img_xds,
    antenna_responses,
    ms_data_group_in_name,
    processing_function_threads=1,
    *,
    round_beam=None,
    gridding_mueller_selection=None,
    raster_frequency=None,
    beam_frequency="data",
    kernels: str | dict | None = None,
    margin=0.0,
):
    """Sum the weights and the Mueller matrices of the data at the nodes of a raster.

    The prediction of the visibilities makes the Mueller matrices, too: each node is a
    source with 1 Jy in one Stokes parameter, on baselines of length zero. There is one
    antenna for each beam model
    (:func:`~astroviper.processing_functions.visibility_prediction.antenna_response.mean_antenna_response`),
    and successive integrations that see the same beam are one. No beam ends here, also not
    that of the gridder (:func:`cut_primary_beam`).

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        At least one Measurement Set, ``{name: node}``, with the roles ``weight``,
        ``weight_imaging`` and ``flag`` in the data group, and with ``antenna_xds``. The
        samples count that the gridders take: those of
        :func:`~astroviper.processing_functions.imaging.weight_statistics.valid_sample_mask`
        without autocorrelations. A gridder also leaves out a sample whose visibility or
        ``u``, ``v``, ``w`` is not finite: its imaging weight must be ``NaN``.
    img_xds : xarray.Dataset
        Image with one time. The planes are correlations or Stokes parameters. Only the
        coordinates count. The sums of parts of the band can be added if each part gets
        the coordinates of the whole band: its sums are 0 in the other image channels.
    antenna_responses : dict
        ``{name: antenna response}`` from
        :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`.
        All of their beam models set the raster, also those without an antenna or without
        a Measurement Set in ``ps_xdt``: the sums of parts of the data can be added if
        each part gets the responses of all parts. Its own ones are enough if all parts
        have the same beam models, with apertures that do not change with the frequency
        or with ``raster_frequency``.
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged.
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
    round_beam : tuple of numpy.ndarray, optional
        ``(radius, power_beam)`` from
        :func:`~astroviper.processing_functions.antenna_beams.round_beam.make_round_beam`,
        for the frequencies of the image: the beam that the gridder applies to the
        image of each pointing. For data beside the frequency of their image channel
        it is narrower or wider by the ratio of the two frequencies. ``None``
        (default): not a round beam.
    gridding_mueller_selection : sequence of int, optional
        For a gridder that applies the Jones matrices of the beam models: the elements of
        the Mueller matrix in its table
        (:func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term.make_aw_term`).
        ``None`` (default): not such a gridder.
    raster_frequency : float, optional, Hz
        Frequency that sets the step of the raster, at least the highest one of the
        image: the same for all parts of a band whose sums are added. The apertures are
        then the largest of the whole beam models and not those at the channels of the
        data. ``None`` (default): the highest frequency of ``img_xds``.
    beam_frequency : {"data", "image"}, optional
        ``"data"`` (default): each channel of the data has its own beams. ``"image"``:
        one set of beams for all channels of a Measurement Set that go into the same
        image channel, and one ``round_beam``, at the mean of their frequencies, weighted
        with the imaging weights. For a continuum image: this is much faster, and an image
        channel that is 6.5 % of its frequency wide gets an error of about 1e-3 of the sum
        of weights, which the imaging cycles take out. The sums of an image channel then do
        not depend on the other channels in ``ps_xdt``. Not with
        ``gridding_mueller_selection``.
    kernels : str, dict or None, optional
        Implementations of the compute kernels: the DFT prediction (``dft``),
        the DFT imaging (``dft_image``), the Hogbom and Asp model updates
        (``hogbom``, ``asp``), the uv <-> lm FFTs, and in the model update of
        a mosaic the subtraction of many components by FFTs (``fft``), the
        gridder (``grid``), the gridder with the beams of the antennas (``aw``), the
        gridders with w layers as a whole (``aw_image``, ``w_image``), the
        imaging-weight gridder (``weights``) and the visibilities
        of point sources with the beam of each antenna (``vis``). It does not
        choose the gridding convolution kernel (the table that ``grid``
        convolves with). ``None`` (default) calls the reference kernels, as
        without this parameter. A string selects implementations: an optional
        leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
        tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
        stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
        bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``, ``aw=fast``,
        ``aw_image=gpu``, ``w_image=gpu``,
        ``dft_image=fast``, ``dft_image=gpu``, ``vis=fast`` and ``vis=gpu``,
        which agree to rounding, and ``grid=fast`` and ``grid=gpu``, which give
        ``grid=ref1``'s bits on the calls they take; a call they decline (a
        float32 ``weight`` or a strided ``vis_data``, for example: see
        :mod:`astroviper._kernels.fast.grid`) runs the reference as given, on
        ``processing_function_threads`` threads. ``vis=gpu`` calculates in single
        precision only: where double precision is needed, as in the simulator, it
        runs ``vis=fast``.
        ``grid=ref1`` is the reference gridder at one thread, whose grids do
        not change from run to run. A dict holds the string under ``"selection"``
        with the options ``"gpu_min_size"`` (a dict ``{kernel: size}``: for each
        kernel, the size, in its unit, below which a ``gpu`` call of it runs on
        the CPU), ``"gpu_memory_limit"`` (bytes, or a percentage such as
        ``"50%"``, of the device memory; a ``gpu`` call that does not fit in it or
        in the free device memory runs on the CPU) and ``"trace"`` (a directory
        for one JSON line per kernel call); see :mod:`astroviper._kernels`.
    margin : float, rad, optional
        The raster goes this far beyond the image, for images of places beside it.

    Returns
    -------
    xarray.Dataset
        ``WEIGHT_MATRIX_SUM`` ``(time, frequency, correlation, stokes, l_raster,
        m_raster)`` complex128, ``sum G^H W M T``; ``NOISE_MATRIX_SUM`` ``(time,
        frequency, correlation, correlation_in, l_raster, m_raster)`` complex128,
        ``sum G^H W^2 / w G``; ``SUM_OF_WEIGHTS`` ``(time, frequency, correlation)``
        float64, ``sum W``; and ``FREQUENCY_SUM`` ``(time, frequency)`` float64 in Hz, the
        sum of ``W`` times the frequency over all samples and correlations, for the mean
        frequency of the data. The scalar coordinate ``raster_step`` (rad) is the distance
        of the nodes, and ``n_margin_nodes`` how many at each end are there for the
        margin only.

    Raises
    ------
    KeyError
        If ``antenna_responses`` does not have a Measurement Set of ``ps_xdt``.
    ValueError
        If there is no Measurement Set, if an antenna response has other times, antennas
        or correlations than its Measurement Set, not the Mueller elements that take each
        correlation to itself, or directions or angles that are not finite for an antenna
        with data, if the correlations of two Measurement Sets differ, if times,
        correlations or frequencies do not fit the image, if the round beam does not have
        the frequencies of the image, if both beams of a gridder are given, for elements
        that its table cannot have, for Jones matrices in the gridder of a beam model that
        depends on the elevation, if the image has no reference direction, or for a
        ``raster_frequency`` or ``beam_frequency`` that is not allowed.

    Notes
    -----
    A gridder with a beam also turns the data from north at the phase centre into the axes
    of the image, because Q and U of different pointings have different axes. So here the
    receptors have their angle from the axis ``m`` as the angle that is corrected. Data
    with XX and YY only cannot be turned. With Jones matrices the turn belongs to ``G``,
    and the data keep their axes.
    """
    if not ps_xdt:
        raise ValueError("ps_xdt has no Measurement Set.")
    if round_beam is not None and gridding_mueller_selection is not None:
        raise ValueError("Give only one of round_beam and gridding_mueller_selection.")
    if beam_frequency not in BEAM_FREQUENCIES:
        raise ValueError(
            f"beam_frequency must be one of {BEAM_FREQUENCIES}, got {beam_frequency!r}."
        )
    if beam_frequency == "image" and gridding_mueller_selection is not None:
        raise ValueError(
            "beam_frequency='image' is not possible with gridding_mueller_selection: such "
            "a gridder has other beams for each channel of the data."
        )
    highest_frequency = img_xds.frequency.values.max()
    if raster_frequency is not None and not raster_frequency >= highest_frequency:
        raise ValueError(
            "raster_frequency must be at least the highest frequency of img_xds, "
            f"{highest_frequency} Hz, got {raster_frequency!r}."
        )
    missing = [name for name in ps_xdt if name not in antenna_responses]
    if missing:
        raise KeyError(
            f"antenna_responses has no {missing}; it has {list(antenna_responses)}."
        )
    labels = {name: ms.polarization.values.tolist() for name, ms in ps_xdt.items()}
    if len({frozenset(names) for names in labels.values()}) != 1:
        raise ValueError(f"The correlations must be the same everywhere, got {labels}.")
    image_channel = {}
    for name, ms_xdt in ps_xdt.items():
        get_time_map(img_xds, ms_xdt)
        get_polarization_map(img_xds, ms_xdt)
        image_channel[name] = get_frequency_map(img_xds, ms_xdt)
        expected = (
            (ms_xdt.sizes["time"], ms_xdt["antenna_xds"].sizes["antenna_name"]),
            polarization_index(labels[name]).tolist(),
        )
        found = (
            antenna_responses[name]["parallactic_angle"].shape,
            np.array(antenna_responses[name]["correlation_index"]).tolist(),
        )
        if found != expected:
            raise ValueError(
                f"antenna_responses[{name!r}] must have the (times, antennas) and the "
                f"numbers of the correlations {expected} of the Measurement Set, got "
                f"{found}."
            )
        # Without the element that takes a correlation to itself, D is nearly singular.
        diagonal = 5 * polarization_index(labels[name])
        selection = antenna_responses[name]["mueller_selection"]
        if not np.isin(diagonal, selection).all():
            raise ValueError(
                f"antenna_responses[{name!r}] must have the Mueller elements "
                f"{diagonal.tolist()} for the correlations {labels[name]}, got the "
                f"mueller_selection {np.array(selection).tolist()}."
            )
    if round_beam is not None:
        radius, power_beam = round_beam
        require_shape(
            "power_beam",
            power_beam,
            "n_frequency, n_radius",
            n_frequency=img_xds.sizes["frequency"],
            n_radius=len(radius),
        )
    responses = {
        name: antenna_response_without_ends(antenna_responses[name]) for name in ps_xdt
    }
    gridder_elements = None
    if gridding_mueller_selection is not None:
        gridder_elements = elements_of_table(
            gridding_mueller_selection, responses, "gridding_mueller_selection"
        )
        beams_of_gridder = beam_models_of_table(ps_xdt, img_xds, responses)
        round_beam = _cut_of_table(ps_xdt, img_xds, responses)
    reference_direction = _reference_direction(img_xds)
    to_stokes, correlations, stokes = select_transform_matrix(
        frozenset(next(iter(labels.values()))), "stokes"
    )
    resolution = _beam_resolution(
        antenna_responses,
        highest_frequency if raster_frequency is None else raster_frequency,
        at_all_frequencies=raster_frequency is not None,
    )
    raster_step = _raster_step(antenna_responses, resolution)
    n_margin_nodes = int(np.ceil(margin / raster_step))
    l_raster, m_raster = (
        _raster_nodes(img_xds[axis].values, raster_step, n_margin_nodes)
        for axis in ("l", "m")
    )
    sources = _unit_sources(
        l_raster, m_raster, reference_direction, correlations, stokes
    )

    raster = (len(l_raster), len(m_raster))
    plane = (img_xds.sizes["frequency"], len(correlations))
    n_node = raster[0] * raster[1]
    matrix_sum = np.zeros((n_node, *plane, len(stokes)), dtype=np.complex128)
    noise_sum, sum_of_weights = np.zeros((n_node, *plane)), np.zeros(plane)
    frequency_sum = np.zeros(plane[0])
    if gridder_elements is not None:
        noise_sum = np.zeros((n_node, *plane, len(correlations)), np.complex128)
    for name, ms_xdt in ps_xdt.items():
        pairs, *weights = _sum_weights(
            ms_xdt,
            ms_xdt.attrs["data_groups"][ms_data_group_in_name],
            [labels[name].index(label) for label in correlations],
            responses[name]["beam_model_map"],
            noise_of_pairs=gridder_elements is not None,
        )
        if not weights[0].any():
            continue
        parts = [
            _DataWithBeams(
                image_channel[name],
                ms_xdt.frequency.values,
                *weights,
                responses[name]["beam_models"],
            )
        ]
        if beam_frequency == "image":
            parts = _at_mean_frequencies(
                parts[0], antenna_responses[name]["beam_models"]
            )
        for part in parts:
            weight = part.pair_weight.sum(axis=(0, 1))
            np.add.at(sum_of_weights, part.image_channel, weight)
            np.add.at(
                frequency_sum, part.image_channel, weight.sum(axis=1) * part.frequency
            )
            # From here on the correlations have the order of the matrix.
            response = {
                **responses[name],
                "correlation_index": polarization_index(correlations),
                "beam_models": part.beam_models,
            }
            antenna_weight = part.antenna_weight.sum(axis=-1)
            if (
                round_beam is not None
                and gridder_elements is None
                and (response["circular_receptors"] or len(correlations) == 4)
            ):
                response["corrected_angle"] = response[
                    "receptor_position_angle"
                ] - meridian_convergence(
                    reference_direction, response["pointing_ra_dec"]
                )
            mean_response = mean_antenna_response(response, antenna_weight)
            if not all(
                np.isfinite(mean_response[key]).all() for key in _PER_INTEGRATION
            ):
                raise ValueError(
                    f"antenna_responses[{name!r}] must have finite values of "
                    f"{_PER_INTEGRATION} for all antennas with data."
                )
            group = _integration_groups(
                mean_response, antenna_weight.any(axis=1), resolution
            )
            first = np.unique(group, return_index=True)[1]
            beam_of_gridder = None
            if round_beam is not None:
                # The gridder takes the mean pointing of the two antennas of a baseline:
                # over all baselines this is the mean of the antennas.
                of_all = {**response, "beam_model_map": 0 * response["beam_model_map"]}
                pointing = mean_antenna_response(of_all, antenna_weight, group)
                beam_of_gridder = _round_beam_at_nodes(
                    round_beam,
                    part.image_channel,
                    part.frequency / img_xds.frequency.values[part.image_channel],
                    pointing["pointing_ra_dec"][:, 0],
                    sources[1],
                )
            arguments = (
                part.image_channel,
                sources,
                mean_antenna_response(response, antenna_weight, group),
                pairs,
                np.add.reduceat(part.pair_weight, first),
                np.add.reduceat(part.noise, first),
                part.frequency,
                beam_of_gridder,
                processing_function_threads,
            )
            if gridder_elements is None:
                _add_mueller_matrices(
                    matrix_sum, noise_sum, *arguments, kernels=kernels
                )
            else:
                # Its beams are at the directions of the catalogue.
                for effect in EFFECTS_IN_TIME:
                    response.pop(effect, None)
                response["beam_models"] = beams_of_gridder[name]
                response["mueller_selection"] = gridder_elements
                of_gridder = mean_antenna_response(response, antenna_weight, group)
                _add_products_of_mueller_matrices(
                    matrix_sum,
                    noise_sum,
                    *arguments,
                    to_stokes,
                    of_gridder,
                    kernels=kernels,
                )

    if gridder_elements is None:
        noise_matrix = np.einsum("nfc,cd->fcdn", noise_sum, np.eye(plane[1]))
    else:
        noise_matrix = np.moveaxis(noise_sum, 0, -1)
    planes = ("time", "frequency", "correlation")
    return xr.Dataset(
        {
            "WEIGHT_MATRIX_SUM": (
                (*planes, "stokes", "l_raster", "m_raster"),
                np.moveaxis(matrix_sum, 0, -1).reshape(1, *plane, len(stokes), *raster),
            ),
            "NOISE_MATRIX_SUM": (
                (*planes, "correlation_in", "l_raster", "m_raster"),
                noise_matrix.reshape(1, *plane, plane[1], *raster).astype(
                    np.complex128
                ),
            ),
            "SUM_OF_WEIGHTS": (planes, sum_of_weights[None]),
            "FREQUENCY_SUM": (planes[:2], frequency_sum[None], {"units": "Hz"}),
        },
        coords={
            "time": img_xds.time.values,
            "frequency": img_xds.frequency.values,
            "correlation": correlations,
            "correlation_in": correlations,
            "stokes": stokes,
            "l_raster": l_raster,
            "m_raster": m_raster,
            "raster_step": raster_step,
            "n_margin_nodes": n_margin_nodes,
        },
    )


def make_normalization(
    weight_sums_xds, n_power=0, with_margin=False, applies_beam=False
):
    """The matrix to flat noise, the effective primary beam and the noise of an image.

    Parameters
    ----------
    weight_sums_xds : xarray.Dataset
        From :func:`make_weight_sums`, for all data of the image.
    n_power : int, optional
        Power of ``n = sqrt(1 - l**2 - m**2)`` that the gridder leaves in the image of a
        source, ``n_power`` of its class: 0 (default) for ``anti_alias``,
        ``aw_projection`` and ``a_projection``, 1 for ``direct_fourier_transform`` and
        ``w_projection``.
    with_margin : bool, optional
        ``False`` (default): the raster ends without the margin of the sums, and the
        result is the same as if they had none. ``True``: it ends with the margin, for
        images of places beside the image. Then ``P`` is 1 at the best place of the
        larger raster, and the splines are a little different at the edge of the image.
    applies_beam : bool, optional
        True if the gridder has multiplied its image by the beams, ``applies_beam`` of its
        class. Only ``WEIGHT_AT_BEST_PLACE`` depends on it.

    Returns
    -------
    xarray.Dataset
        On a raster with smaller steps ``FLAT_NOISE_MATRIX`` ``(time, frequency, stokes,
        stokes_in, l_raster, m_raster)``, ``F`` of the module docstring, and
        ``PRIMARY_BEAM`` ``(time, frequency, l_raster, m_raster)``, ``P``.
        ``SENSITIVITY`` ``(frequency, polarization)``, Jy/beam, is the noise of the flat
        noise image where ``P`` is 1; in Stokes I it is the noise everywhere.
        ``WEIGHT_AT_BEST_PLACE`` ``(time, frequency)`` is ``B``. All are float64.

        A channel in which a correlation has no weights, or no beam reaches the raster,
        has zeros in ``F``, ``P`` and ``B`` and an infinite ``SENSITIVITY``.

    Raises
    ------
    ValueError
        If nodes of the raster are missing, as in the sum of two datasets with different
        rasters, or if a sum is not finite.
    """
    n_margin_nodes = int(weight_sums_xds.get("n_margin_nodes", 0))
    if n_margin_nodes and not with_margin:
        inside = slice(n_margin_nodes, -n_margin_nodes)
        weight_sums_xds = weight_sums_xds.isel(l_raster=inside, m_raster=inside)
    l_raster, m_raster = fine_raster(weight_sums_xds)
    *matrices, stokes = matrices_on_fine_raster(
        weight_sums_xds, weight_sums_xds.SUM_OF_WEIGHTS.values, n_power
    )
    flat_noise_matrix, primary_beam, sensitivity = make_flat_noise_matrix(*matrices)
    planes = ("time", "frequency")
    return xr.Dataset(
        {
            "FLAT_NOISE_MATRIX": (
                (*planes, "stokes", "stokes_in", "l_raster", "m_raster"),
                np.moveaxis(flat_noise_matrix, (-2, -1), (2, 3)),
            ),
            "PRIMARY_BEAM": ((*planes, "l_raster", "m_raster"), primary_beam),
            "WEIGHT_AT_BEST_PLACE": (
                planes,
                weight_at_best_place(
                    weight_sums_xds, flat_noise_matrix, primary_beam, applies_beam
                ),
            ),
            "SENSITIVITY": (
                ("frequency", "polarization"),
                sensitivity[0],
                {"units": "Jy/beam"},
            ),
        },
        coords={
            "time": weight_sums_xds.time.values,
            "frequency": weight_sums_xds.frequency.values,
            "stokes": stokes,
            "stokes_in": stokes,
            "polarization": stokes,
            "l_raster": l_raster,
            "m_raster": m_raster,
        },
    )


def fine_raster(weight_sums_xds):
    """The nodes of the raster of ``F`` and ``P``.

    Parameters
    ----------
    weight_sums_xds : xarray.Dataset
        From :func:`make_weight_sums`.

    Returns
    -------
    list of numpy.ndarray, rad
        Along ``l`` and ``m``. Every third node is one of the sums.

    Raises
    ------
    ValueError
        If nodes of the sums are missing.
    """
    raster_step = weight_sums_xds.get("raster_step", np.nan)
    raster = []
    for axis in ("l_raster", "m_raster"):
        values = weight_sums_xds[axis].values
        # xarray adds datasets with different rasters at the nodes that both have, and
        # leaves out a coordinate that is not the same in both.
        if (
            len(values) < 2
            or not np.allclose(np.diff(values), raster_step, atol=0.0)
            or "n_margin_nodes" not in weight_sums_xds.coords
        ):
            raise ValueError(
                f"weight_sums_xds must have all nodes of one raster along {axis}, got "
                f"{values} rad: only sums with the same raster can be added."
            )
        n_fine = _FINE_STEPS * (len(values) - 1) + 1
        raster.append(np.linspace(values[0], values[-1], n_fine))
    return raster


def matrices_on_fine_raster(weight_sums_xds, sum_of_weights, n_power):
    """``D`` and ``N`` of the module docstring at the nodes of :func:`fine_raster`.

    Parameters
    ----------
    weight_sums_xds : xarray.Dataset
        From :func:`make_weight_sums`.
    sum_of_weights : numpy.ndarray, [n_time, n_frequency, n_correlation]
        What the images of the correlations are divided by. The matrices of a plane are 0
        if one of its correlations has the sum 0.
    n_power : int
        See :func:`make_normalization`.

    Returns
    -------
    weight_matrix, noise_matrix, noise_limit : numpy.ndarray
        ``[n_time, n_frequency, n_l_raster, n_m_raster, n_stokes, n_stokes]`` float64:
        ``D``, ``N``, and a covariance below which the splines of ``N`` are not right.
    stokes : list of str

    Raises
    ------
    ValueError
        If nodes of the sums are missing, or if a sum is not finite.
    """
    nodes = [weight_sums_xds[axis].values for axis in ("l_raster", "m_raster")]
    raster = fine_raster(weight_sums_xds)
    for name in ("WEIGHT_MATRIX_SUM", "NOISE_MATRIX_SUM", "SUM_OF_WEIGHTS"):
        if not np.isfinite(weight_sums_xds[name].values).all():
            raise ValueError(
                f"weight_sums_xds.{name} must be finite, got NaN or infinite values."
            )

    n_squared = 1.0 - raster[0][:, None] ** 2 - raster[1] ** 2
    n_factor = np.sqrt(np.maximum(n_squared, 0.0)) ** n_power

    def on_fine_raster(matrix):
        for axis in (-2, -1):
            matrix = CubicSpline(nodes[axis], matrix, axis=axis)(raster[axis])
        return matrix

    to_stokes, _, stokes = select_transform_matrix(
        frozenset(weight_sums_xds.correlation.values.tolist()), "stokes"
    )
    # T^-1 / sum W, [time, frequency, stokes, correlation].
    sum_of_weights = sum_of_weights[:, :, None]
    has_data = np.all(sum_of_weights > 0, axis=-1, keepdims=True)
    to_stokes = to_stokes / np.where(has_data, sum_of_weights, np.inf)
    # At the nodes, [time, frequency, stokes, stokes_in, l_raster, m_raster].
    weight_matrix = np.einsum(
        "tfsc,tfcqlm->tfsqlm", to_stokes, weight_sums_xds.WEIGHT_MATRIX_SUM.values
    ).real
    noise_matrix = np.einsum(
        "tfsc,tfcdlm,tfqd->tfsqlm",
        to_stokes,
        weight_sums_xds.NOISE_MATRIX_SUM.values,
        to_stokes.conj(),
    ).real
    # Behind the end of a beam the splines of N swing below 0. The square of the splines of
    # its root cannot, but it is less exact where N is small: half of it is the limit.
    least = 1e-12 * noise_matrix.max(axis=(2, 3, 4, 5), keepdims=True)
    noise_root = np.linalg.cholesky(
        np.moveaxis(noise_matrix, (2, 3), (-2, -1))
        + (least + np.finfo(float).tiny) * np.eye(len(stokes))
    )
    noise_root = np.moveaxis(noise_root, (-2, -1), (2, 3))
    # On the fine raster, [time, frequency, l_raster, m_raster, stokes, stokes_in].
    weight_matrix, noise_matrix, noise_root = (
        np.moveaxis(on_fine_raster(matrix) * n_factor**power, (2, 3), (-2, -1))
        for matrix, power in ((weight_matrix, 1), (noise_matrix, 2), (noise_root, 1))
    )
    noise_limit = 0.5 * noise_root @ np.swapaxes(noise_root, -1, -2)
    return weight_matrix, noise_matrix, noise_limit, stokes


def make_flat_noise_matrix(weight_matrix, noise_matrix, noise_limit):
    """``F`` and ``P`` of the module docstring from ``D`` and ``N``.

    Parameters
    ----------
    weight_matrix, noise_matrix, noise_limit : numpy.ndarray
        From :func:`matrices_on_fine_raster`. Changed in place: they get the
        regularization, and the unit matrix in a plane that no beam reaches.

    Returns
    -------
    flat_noise_matrix : numpy.ndarray
        ``F``, in the shape of ``weight_matrix``.
    primary_beam : numpy.ndarray, [n_time, n_frequency, n_l_raster, n_m_raster]
        ``P``.
    sensitivity : numpy.ndarray, [n_time, n_frequency, n_stokes]
        Noise of the flat noise image where ``P`` is 1. ``F`` and ``P`` are 0 and this is
        infinite in a plane that no beam reaches.
    """
    unit_matrix = np.eye(weight_matrix.shape[-1])
    empty = ~(weight_matrix[..., 0, 0].max(axis=(2, 3)) > 0)
    for matrix in (weight_matrix, noise_matrix, noise_limit):
        matrix[empty] = unit_matrix
        largest = matrix[..., 0, 0].max(axis=(2, 3), keepdims=True)
        matrix += _REGULARIZATION * largest[..., None, None] * unit_matrix

    to_flat_sky = np.linalg.inv(weight_matrix)
    variance, variance_limit = (
        np.einsum("...ij,...jk,...ik->...i", to_flat_sky, matrix, to_flat_sky)
        for matrix in (noise_matrix, noise_limit)
    )
    noise = np.sqrt(np.maximum(variance, variance_limit))
    primary_beam = noise[..., 0].min(axis=(2, 3), keepdims=True) / noise[..., 0]
    sensitivity = np.max(noise * (primary_beam == 1.0)[..., None], axis=(2, 3))
    primary_beam[empty] = 0.0
    sensitivity[empty] = np.inf
    return primary_beam[..., None, None] * to_flat_sky, primary_beam, sensitivity


def weight_at_best_place(
    weight_sums_xds, flat_noise_matrix, primary_beam, has_squared_beams
):
    """``B`` of the module docstring from ``F`` and ``P``.

    Parameters
    ----------
    weight_sums_xds : xarray.Dataset
        ``SUM_OF_WEIGHTS`` from :func:`make_weight_sums`, for the channels of the two arrays:
        for a continuum image their sum over all channels.
    flat_noise_matrix : numpy.ndarray, [n_time, n_frequency, n_l, n_m, n_stokes, n_stokes]
    primary_beam : numpy.ndarray, [n_time, n_frequency, n_l, n_m]
    has_squared_beams : bool
        Whether ``D`` has the power beam of the data twice, as with a gridder that applies
        it, and not once.

    Returns
    -------
    numpy.ndarray, [n_time, n_frequency]
        0 in a plane that no beam reaches.
    """
    correlations = polarization_index(weight_sums_xds.correlation.values)
    of_hands = weight_sums_xds.SUM_OF_WEIGHTS.values[..., np.isin(correlations, (0, 3))]
    # F is 1 / D there.
    is_best = primary_beam == 1.0
    to_flat_sky = np.max(flat_noise_matrix[..., 0, 0] * is_best, axis=(2, 3))
    response = np.divide(
        1.0, to_flat_sky, out=np.zeros_like(to_flat_sky), where=to_flat_sky > 0
    )
    return of_hands.sum(axis=2) * response ** (1 if has_squared_beams else 2)


def effective_primary_beam(normalization_xds, img_xds):
    """The effective primary beam at the pixels of an image, for beams that do not end.

    Parameters
    ----------
    normalization_xds : xarray.Dataset
        From :func:`make_normalization`.
    img_xds : xarray.Dataset
        Image with the frequencies of ``normalization_xds``, inside its raster.

    Returns
    -------
    numpy.ndarray, [n_frequency, n_l, n_m] float32
        ``P`` of the module docstring, for all Stokes parameters.

    Raises
    ------
    ValueError
        If the image has other frequencies or is larger than the raster.
    """
    l_splines, along_m = _splines_at_pixels(
        normalization_xds, "PRIMARY_BEAM", img_xds, np.float32
    )
    primary_beam = np.empty(
        (img_xds.sizes["frequency"], img_xds.sizes["l"], img_xds.sizes["m"]), np.float32
    )
    for plane, values in zip(primary_beam, along_m[0], strict=True):
        # Beside a null of the beam the splines can swing below 0.
        np.maximum(l_splines @ values, 0.0, out=plane)
    return primary_beam


def cut_primary_beam(
    primary_beam,
    ps_xdt,
    img_xds,
    antenna_responses,
    ms_data_group_in_name,
    processing_function_threads=1,
    *,
    round_beam=None,
    gridding_mueller_selection=None,
):
    """Multiply the primary beam by the part of the response that is left with the ends of
    the beams, in place.

    This is ``c`` of the module docstring, with sums over all Measurement Sets, channels,
    pairs of beam models and places of the sky. Beam models with nearly the same diameter
    and end get one response, but each keeps its own end.

    If the antennas of one beam model point to directions that differ, only some of their
    baselines see a pixel near the end of the beam. This part has errors of up to 0.1: it
    comes from about 128 of the directions at a place, and the weight of a baseline is there
    the product of those of its antennas. The errors change the speed of the imaging cycles,
    not their result. A ``P`` that is too large makes the cycles slow, but one that is less
    than half of the right one lets them grow.

    Parameters
    ----------
    primary_beam : numpy.ndarray, [n_frequency, n_l, n_m]
        From :func:`effective_primary_beam`. It becomes 0 where less than a hundredth of
        the response is left, and where the gridder gives no data. It does not change if no
        beam model has an end.
    ps_xdt : xarray.DataTree or dict
        The Measurement Sets of :func:`make_weight_sums`.
    img_xds : xarray.Dataset
        The image, with a reference direction.
    antenna_responses : dict
        ``{name: antenna response}``, with the beams of the prediction.
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged.
    processing_function_threads : int, optional
        Number of threads, each of which changes another block of pixels. A count
        below 1 runs one thread.
    round_beam, gridding_mueller_selection : optional
        The beam that the gridder applies, as for :func:`make_weight_sums`.
    """
    if all(
        np.isinf(model["max_rad_1GHz"])
        for response in antenna_responses.values()
        for model in response["beam_models"]
    ):
        return
    l, m = img_xds.l.values, img_xds.m.values  # noqa: E741
    reference_direction = _reference_direction(img_xds)
    resolution = _beam_resolution(antenna_responses, img_xds.frequency.values.max())
    has_jones_matrices = gridding_mueller_selection is not None
    if has_jones_matrices:
        responses = {
            name: antenna_response_without_ends(antenna_responses[name])
            for name in ps_xdt
        }
        round_beam = _cut_of_table(ps_xdt, img_xds, responses)
    views = [[] for _ in primary_beam]
    for name, ms_xdt in ps_xdt.items():
        for channel, view in _views_of_the_sky(
            ms_xdt,
            ms_xdt.attrs["data_groups"][ms_data_group_in_name],
            antenna_responses[name],
            get_frequency_map(img_xds, ms_xdt),
            reference_direction,
            resolution,
            _unit_vectors(l[[0, -1]], m[[0, -1]]),
            img_xds.frequency.values,
            round_beam,
            has_jones_matrices,
        ):
            views[channel].append(view)

    def cut(block):
        pixels = _unit_vectors(l[block[0]], m[block[1]])
        for plane, of_channel in zip(primary_beam, views, strict=True):
            part = _part_of_the_response(pixels, of_channel)
            plane[block] *= part.reshape(plane[block].shape)

    n_side = int(_BLOCK_PIXELS**0.5)
    blocks = [
        np.s_[row : row + n_side, column : column + n_side]
        for row in range(0, len(l), n_side)
        for column in range(0, len(m), n_side)
    ]
    with ThreadPoolExecutor(max(1, processing_function_threads)) as pool:
        # The list raises the error of a block here.
        list(pool.map(cut, blocks))


@shares_param_docs
def apply_flat_noise_matrix(
    img_xds,
    normalization_xds,
    image_data_group_name="residual",
    processing_function_threads=1,
):
    """Turn the weighted sum of the data, as a gridder makes it, into a flat noise image.

    Divided by :func:`effective_primary_beam`, the result is the flat sky image.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image in Stokes parameters with the frequencies of ``normalization_xds``, inside
        its raster. Changed in place: the values of the role ``sky`` of the data group
        become ``F I_W`` of the module docstring, in their dtype.
    normalization_xds : xarray.Dataset
        From :func:`make_normalization`.
    image_data_group_name : str, optional
        Data group of the image.
    processing_function_threads : int, optional
        Number of threads, each of which changes another block of rows. A count
        below 1 runs one thread.

    Raises
    ------
    ValueError
        If the image has other Stokes parameters or frequencies, or is larger than the
        raster.
    """
    image = _values_of_image(img_xds, normalization_xds, image_data_group_name)
    _multiply_by_flat_noise_matrix(
        image, image, img_xds, normalization_xds, processing_function_threads
    )


def flat_noise_stokes_i(
    img_xds,
    normalization_xds,
    image_data_group_name="residual",
    processing_function_threads=1,
):
    """Stokes I of the flat noise image of :func:`apply_flat_noise_matrix`.

    Parameters
    ----------
    img_xds : xarray.Dataset
        As for :func:`apply_flat_noise_matrix`. It stays as it is.
    normalization_xds : xarray.Dataset
        From :func:`make_normalization`.
    image_data_group_name : str, optional
        Data group of the image.
    processing_function_threads : int, optional
        Number of threads, each of which calculates another block of rows. A count
        below 1 runs one thread.

    Returns
    -------
    numpy.ndarray, [time, frequency, l, m]
        In the dtype of the image.

    Raises
    ------
    ValueError
        As :func:`apply_flat_noise_matrix`.
    """
    image = _values_of_image(img_xds, normalization_xds, image_data_group_name)
    stokes_i = np.empty((*image.shape[:2], 1, *image.shape[3:]), image.dtype)
    _multiply_by_flat_noise_matrix(
        stokes_i, image, img_xds, normalization_xds, processing_function_threads
    )
    return stokes_i[:, :, 0]


def _values_of_image(img_xds, normalization_xds, image_data_group_name):
    """The values ``[time, frequency, polarization, l, m]`` of the role ``sky`` of a data
    group, which must have the Stokes parameters of ``normalization_xds``."""
    stokes = normalization_xds.stokes.values.tolist()
    if img_xds.polarization.values.tolist() != stokes:
        raise ValueError(
            f"img_xds must have the Stokes parameters {stokes} of normalization_xds, got "
            f"{img_xds.polarization.values.tolist()}."
        )
    sky = img_xds[img_xds.attrs["data_groups"][image_data_group_name]["sky"]]
    return sky.transpose("time", "frequency", "polarization", "l", "m").values


def _multiply_by_flat_noise_matrix(
    product, image, img_xds, normalization_xds, processing_function_threads
):
    """Write the first Stokes parameters of ``F`` times ``image``, as many as ``product``
    has, to ``product``. It can be ``image`` itself."""
    l_splines, along_m = _splines_at_pixels(
        normalization_xds, "FLAT_NOISE_MATRIX", img_xds, image.dtype
    )
    multiply_stokes_planes(
        image,
        l_splines,
        along_m[:, :, : product.shape[2]],
        processing_function_threads,
        product,
    )


def multiply_stokes_planes(
    image, l_splines, along_m, processing_function_threads=1, product=None
):
    """Multiply the Stokes parameters of each pixel by the matrix there.

    Parameters
    ----------
    image : numpy.ndarray, [n_time, n_plane, n_stokes, n_l, n_m]
        The planes are image channels or Taylor terms. Changed in place without
        ``product``.
    l_splines, along_m : scipy.sparse.sparray, numpy.ndarray
        The matrices from :func:`splines_at_pixels`, with the first axes ``[n_time,
        n_plane, n_stokes, n_stokes]`` of ``along_m``.
    processing_function_threads : int, optional
        Number of threads, each of which changes another block of rows. A count
        below 1 runs one thread.
    product : numpy.ndarray or None, optional
        Array for the products, with as many Stokes parameters as the matrices have rows.
        ``None`` writes them into ``image``.
    """
    if product is None:
        product = image

    # No dense matrix product here: OpenBLAS built with OpenMP returns wrong products when
    # threads of one process call it at once.
    def multiply(rows):
        splines = l_splines[rows]
        for time, plane in np.ndindex(image.shape[:2]):
            block = image[time, plane, :, rows]
            product[time, plane, :, rows] = [
                sum(
                    (splines @ element) * values
                    for element, values in zip(row_of_matrix, block, strict=True)
                )
                for row_of_matrix in along_m[time, plane]
            ]

    for_row_blocks(multiply, image.shape[-2:], processing_function_threads)


def _reference_direction(img_xds):
    """``[2]`` right ascension and declination (rad) of ``l = m = 0``."""
    reference = image_reference_direction(img_xds)
    if reference is None:
        raise ValueError(
            "img_xds must have a reference direction (coordinate_system_info)."
        )
    return reference[0]


def _cut_of_table(ps_xdt, img_xds, responses):
    """What the products of the beams in the table of a gridder have in common for all
    correlations, as a round beam. The ``responses`` have beams without ends."""
    beam_radius = radius_of_beam_products(ps_xdt, img_xds.frequency.values, responses)
    radius = np.linspace(0.0, beam_radius.max(), _CUT_RADII)
    return radius, cut_of_beam_products(radius / beam_radius[:, None])


def _unit_vectors(l, m):  # noqa: E741
    """``(l, m, n)`` at the points of a grid, [3, n_l * n_m]."""
    l, m = (axis.ravel() for axis in np.meshgrid(l, m, indexing="ij"))  # noqa: E741
    return np.stack([l, m, np.sqrt(np.maximum(1.0 - l**2 - m**2, 0.0))])


def _beam_resolution(antenna_responses, frequency, at_all_frequencies=False):
    """Wavelength / diameter (rad) of the largest aperture, at the channels of the beam
    models or ``at_all_frequencies`` of them."""
    diameter = max(
        aperture_diameters(model, at_all_frequencies)[1]
        for response in antenna_responses.values()
        for model in response["beam_models"]
    )
    return SPEED_OF_LIGHT / (frequency * diameter)


def _raster_step(antenna_responses, resolution):
    """Step (rad) of the raster of the sums, see ``_RASTER_STEP``."""
    half = any(
        model["kind"] == "polynomial" or model.get("func") == "casa_airy"
        for response in antenna_responses.values()
        for model in response["beam_models"]
    )
    return _RASTER_STEP * resolution / (2.0 if half else 1.0)


def _raster_nodes(pixels, step, n_margin_nodes):
    """Five or more multiples of ``step``, with one more than needed at each end: in its
    last interval a spline is less exact. Those of the margin come on top at both ends."""
    first = np.floor(pixels.min() / step) - 1
    last = max(np.ceil(pixels.max() / step) + 1, first + 4)
    return step * np.arange(first - n_margin_nodes, last + n_margin_nodes + 1)


def _unit_sources(l_raster, m_raster, reference_direction, correlations, stokes):
    """Sources at the nodes with 1 Jy in one Stokes parameter, Q and U relative to the
    axis ``m``: the flux in the four correlations, relative to north, ``[n_node,
    n_stokes, 4]``, and the direction, ``[n_node, 2]`` in rad."""
    basis = "circular" if "RR" in correlations else "linear"
    to_correlations, labels, _ = select_transform_matrix(frozenset("IQUV"), basis)
    lm = np.stack(np.meshgrid(l_raster, m_raster, indexing="ij"), axis=-1)
    lm = lm.reshape(-1, 2)
    turn = 2.0 * turn_of_north(l_raster, m_raster, reference_direction).ravel()
    flux = np.tile(np.eye(4), (len(lm), 1, 1))  # [n_node, stokes, stokes to north]
    flux[:, 1, 1] = flux[:, 2, 2] = np.cos(turn)
    flux[:, 1, 2] = np.sin(turn)
    flux[:, 2, 1] = -np.sin(turn)
    # Outside of the celestial sphere there is no flux, and any direction will do.
    outside = np.sum(lm**2, axis=-1) >= 1.0
    flux[outside] = lm[outside] = 0.0
    flux = flux[:, [labels.index(label) for label in stokes]] @ to_correlations.T
    return flux, inverse_sin_project(reference_direction, lm)


def _sum_weights(ms_xdt, data_group, order, beam_model_map, noise_of_pairs=False):
    """Sums of the imaging weights of an MSv4, without its autocorrelations.

    ``order`` are the numbers of the correlations. Returns the pairs of beam models, [2,
    n_pair]; ``sum W`` of each pair, [n_time, n_pair, n_frequency, n_correlation], and of
    each antenna, [n_time, n_antenna, n_frequency]; and ``sum W^2 / w``, [n_time,
    n_frequency, n_correlation], or with ``noise_of_pairs`` that of each pair.
    """
    antennas = np.array(baseline_antennas(ms_xdt))
    cross = antennas[0] != antennas[1]
    antennas = antennas[:, cross]
    model = np.unique(beam_model_map, return_inverse=True)[1]
    pairs, pair = np.unique(model[antennas], axis=1, return_inverse=True)
    n_time = ms_xdt.sizes["time"]
    plane = (ms_xdt.sizes["frequency"], len(order))
    pair_weight = np.zeros((n_time, pairs.shape[1], *plane))
    antenna_weight = np.zeros((n_time, len(model), plane[0]))
    noise = np.zeros(pair_weight.shape if noise_of_pairs else (n_time, *plane))
    # The arrays here take about 40 bytes for a sample.
    n_block = max(1, _BLOCK_BYTES // max(1, 40 * pair.size * plane[0] * plane[1]))
    for start in range(0, n_time, n_block):
        times = slice(start, start + n_block)
        weight, weight_imaging, flag = (
            ms_xdt[data_group[role]]
            .isel(time=times)
            .transpose("time", "baseline_id", "frequency", "polarization")
            .values[:, cross][..., order]
            for role in ("weight", "weight_imaging", "flag")
        )
        valid = valid_sample_mask(weight, weight_imaging, flag)
        weight_imaging = np.where(valid, weight_imaging, 0.0).astype(np.float64)
        noise_of_sample = weight_imaging**2 / np.where(valid, weight, 1.0)
        time = np.arange(n_time)[times, None]
        if noise_of_pairs:
            np.add.at(noise, (time, pair), noise_of_sample)
        else:
            noise[times] = np.sum(noise_of_sample, axis=1)
        np.add.at(pair_weight, (time, pair), weight_imaging)
        for antenna in antennas:
            np.add.at(antenna_weight, (time, antenna), weight_imaging.sum(axis=3))
    return pairs, pair_weight, antenna_weight, noise


class _DataWithBeams(NamedTuple):
    """Weights of an MSv4 as :func:`_sum_weights` gives them, with the beams of its channels."""

    image_channel: np.ndarray  # [n_frequency]
    frequency: np.ndarray  # [n_frequency]
    pair_weight: np.ndarray  # [n_time, n_pair, n_frequency, n_correlation]
    antenna_weight: np.ndarray  # [n_time, n_antenna, n_frequency]
    noise: np.ndarray  # [n_time, n_frequency, n_correlation], or with an axis of pairs
    beam_models: list  # packed for the frequencies, without ends


def _at_mean_frequencies(data, beam_models):
    """Yield the :class:`_DataWithBeams` of one image channel after the other, as if they
    had one channel at the mean frequency of their data.

    ``beam_models`` are packed for the frequencies of ``data``, with their ends: how far a
    beam without its end goes then depends on this image channel alone.
    """
    weight = data.pair_weight.sum(axis=(0, 1, 3))
    for channel in np.unique(data.image_channel[weight > 0]):
        one = data.image_channel == channel
        frequency = np.array([np.average(data.frequency[one], weights=weight[one])])
        yield _DataWithBeams(
            np.array([channel]),
            frequency,
            data.pair_weight[:, :, one].sum(axis=2, keepdims=True),
            data.antenna_weight[:, :, one].sum(axis=2, keepdims=True),
            data.noise[:, one].sum(axis=1, keepdims=True),
            [
                beam_without_end(beam_at_frequencies(model, frequency))
                for model in beam_models
            ],
        )


def _integration_groups(
    antenna_response,
    has_data,
    resolution,
    same_pointing=_SAME_POINTING,
    same_angle=_SAME_ANGLE,
):
    """``[n_time]`` number, from 0, of the group of each integration: successive ones
    that see the same beam as the first of the group. ``has_data`` is ``[n_time]``."""
    pointing = directional_cosines(antenna_response["pointing_ra_dec"])
    angles = np.stack([antenna_response[key] for key in ANTENNA_ANGLES], axis=-1)
    on_circle = np.exp(1j * angles)
    group = np.zeros(len(pointing), dtype=int)
    first = np.argmax(has_data)
    for time in np.flatnonzero(has_data):
        distance = np.linalg.norm(pointing[time] - pointing[first], axis=-1).max()
        turn = np.abs(on_circle[time] - on_circle[first]).max()
        if distance > same_pointing * resolution or turn > same_angle:
            first = time
            group[time:] += 1
    return group


class _View(NamedTuple):
    """Baselines between two kinds of antennas that look at one place of the sky.

    The directions are unit vectors in the frame ``(l, m, n)`` of the image, and an angle is
    given by its cosine.
    """

    center: np.ndarray  # [3], the mean of the directions
    angle: np.ndarray  # [n_node], from the centre
    response: np.ndarray  # [n_node], sum G W M_II there, for beams that go on
    reach: float  # angle beyond which this response is 0
    direction: np.ndarray  # [n_time, n_antenna, 3]
    end: np.ndarray  # [n_antenna], angle at which the beam ends
    # [n_time, n_antenna], weight as the first and as the second antenna of a baseline: the
    # products of all pairs of different antennas have the sum 1.
    first: np.ndarray
    second: np.ndarray
    all_see: float  # angle within which all baselines see the sky
    none_sees: float  # angle beyond which none does


def _views_of_the_sky(
    ms_xdt,
    data_group,
    antenna_response,
    image_channel,
    reference_direction,
    resolution,
    corners,
    image_frequency,
    round_beam,
    has_jones_matrices,
):
    """Yield the data of an MSv4 as ``(channel of the image, _View)``.

    ``corners``, [3, n_corner], are the unit vectors to the corners of the image. The
    gridder applies ``round_beam``, if there is one, with ``has_jones_matrices`` together
    with the beams of the antennas.
    """
    numbers, model = np.unique(antenna_response["beam_model_map"], return_inverse=True)
    models = [antenna_response["beam_models"][number] for number in numbers]
    ends = np.array([packed["max_rad_1GHz"] for packed in models])
    sizes = np.log([ends, [aperture_diameters(packed)[1] for packed in models]])
    _, first_of_kind, kind = np.unique(
        np.round(sizes / _ONE_KIND), axis=1, return_index=True, return_inverse=True
    )
    kind = kind[model]  # of each antenna
    parallel_hands = np.isin(polarization_index(ms_xdt.polarization.values), (0, 3))
    pairs, pair_weight, antenna_weight, _ = _sum_weights(
        ms_xdt, data_group, np.flatnonzero(parallel_hands), kind
    )
    pair_weight = pair_weight.sum(axis=-1)
    used = antenna_weight.any(axis=-1)
    if not used.any():
        return
    array = {**antenna_response, "beam_model_map": np.zeros_like(model)}
    place = _integration_groups(
        mean_antenna_response(array, antenna_weight.sum(axis=-1)),
        used.any(axis=1),
        resolution,
        _ONE_PLACE,
        np.inf,
    )
    ra_dec = np.broadcast_to(antenna_response["pointing_ra_dec"], (*used.shape, 2))
    towards_center = np.sum(
        directional_cosines(ra_dec) * directional_cosines(reference_direction), axis=-1
    )
    direction = np.concatenate(
        [sin_project(reference_direction, ra_dec), towards_center[..., None]], axis=-1
    )

    # The response of each kind is the mean around the beam axis, up to the farthest corner
    # of the image. It tells how much the kinds and the places count.
    frequency = ms_xdt.frequency.values
    corner = np.min(np.einsum("ui,ic->uc", direction[used], corners))
    farthest = np.sqrt(1.0 - max(corner, 0.0) ** 2)
    sine = np.linspace(farthest, 0.0, int(farthest / (0.05 * resolution)) + 2)
    elevation = np.mean(antenna_response["elevation"], where=used)
    jones = [
        sample_jones_on_rings(
            beam_without_end(models[number]), sine, frequency, elevation
        )
        for number in first_of_kind
    ]
    beam_of_gridder = np.ones((len(frequency), len(sine)))
    if round_beam is not None:
        ratio = frequency / image_frequency[image_channel]
        beam_of_gridder = _round_beam_at(round_beam, sine, image_channel, ratio).T
    end = np.sqrt(1.0 - np.minimum(ends[model] / (frequency[:, None] / 1e9), 1.0) ** 2)

    band = np.stack([image_channel, np.round(np.log(frequency) / _ONE_END)])
    band = np.unique(band, axis=1, return_inverse=True)[1]
    for pair, weight_of_pair in zip(
        pairs.T, np.moveaxis(pair_weight, 1, 0), strict=True
    ):
        response = np.einsum("rafe,rafe->fr", jones[pair[0]], jones[pair[1]].conj())
        response = response.real / (2 * jones[0].shape[1])
        response = beam_of_gridder * response ** (1 + has_jones_matrices)
        for i_band in np.unique(band[weight_of_pair.any(axis=0)]):
            channels = np.flatnonzero((band == i_band) & weight_of_pair.any(axis=0))
            # The beams end farthest out at the lowest frequency.
            channel = channels[np.argmin(frequency[channels])]
            weight = weight_of_pair[:, channels].sum(axis=1)
            of_antenna = antenna_weight[..., channels].sum(axis=-1)
            for i_place in np.unique(place[weight > 0]):
                times = np.flatnonzero((weight > 0) & (place == i_place))
                view = _view(
                    np.sqrt(1.0 - sine**2),
                    response[channel],
                    direction[times],
                    end[channel],
                    *(of_antenna[times] * (kind == number) for number in pair),
                    weight[times],
                )
                yield image_channel[channel], view


def _view(angle, response, direction, end, first, second, weight):
    """A :class:`_View` from the sums of weights ``weight``, [n_time], of its baselines, and
    those of its antennas of the first and of the second kind, [n_time, n_antenna]."""
    first_node = np.argmax(response != 0.0)
    reach = angle[first_node - 1] if first_node > 0 else -1.0
    response = weight.sum() * response
    antennas = (first + second).any(axis=0)
    step = -(-len(weight) * np.sum(antennas) // _N_DIRECTIONS)
    first, second = first[::step, antennas], second[::step, antennas]
    weight, end = weight[::step], end[antennas]
    used = first + second > 0.0
    direction = np.where(used[..., None], direction[::step, antennas], 0.0)
    products = first.sum(axis=1) * second.sum(axis=1) - np.sum(first * second, axis=1)
    center = direction.sum(axis=(0, 1))
    center /= np.linalg.norm(center)
    offset = np.arccos(np.einsum("tai,i->ta", direction, center).clip(-1.0, 1.0))
    inner, outer = np.arccos(end) - offset, np.arccos(end) + offset
    # The angles are rounded by 1e-8.
    all_see = np.min(inner, initial=np.pi, where=used) - 1e-7
    none_sees = 1e-7 + min(
        np.max(outer, initial=0.0, where=weights > 0.0) for weights in (first, second)
    )
    return _View(
        center,
        angle,
        response,
        reach,
        direction,
        end,
        first * (weight / weight.sum() / products)[:, None],
        second,
        np.cos(all_see) if all_see > 0.0 else np.inf,
        np.cos(min(none_sees, np.pi)),
    )


def _part_of_the_response(pixels, views):
    """``c`` of the module docstring at the pixels, [n_pixel].

    ``pixels``, [3, n_pixel], are unit vectors. There are no products of dense matrices, as
    in :func:`apply_flat_noise_matrix`.
    """
    left, whole = np.zeros((2, pixels.shape[1]))
    center = pixels.sum(axis=1)
    center /= np.linalg.norm(center)
    size = np.arccos(min(np.einsum("ip,i->p", pixels, center).min(), 1.0))
    for view in views:
        # Most of the places of a mosaic are too far from these pixels.
        distance = np.arccos(min(np.sum(center * view.center), 1.0)) - size
        if np.cos(max(distance, 0.0)) <= view.reach:
            continue
        angle = np.einsum("ip,i->p", pixels, view.center)
        part = (angle > view.all_see).astype(np.float64)
        rim = np.flatnonzero((angle <= view.all_see) & (angle >= view.none_sees))
        n_block = 1 + rim.size * view.first.size // _BLOCK_ANTENNAS
        for some in np.array_split(rim, n_block):
            part[some] = _part_that_sees(pixels[:, some], view)
        response = np.interp(angle, view.angle, view.response)
        left += response * part
        whole += response
    with np.errstate(divide="ignore", invalid="ignore"):
        left /= whole
    # NaN: the response of the beams that go on is 0.
    left[~(left >= _SMALLEST_PART)] = 0.0
    return np.minimum(left, 1.0)


def _part_that_sees(pixels, view):
    """Part of the baselines of a view whose two antennas have a beam at each pixel."""
    seen = np.einsum("tai,ip->tap", view.direction, pixels) > view.end[:, None]
    seen = seen.astype(np.float64)
    first = np.einsum("tap,ta->tp", seen, view.first)
    second = np.einsum("tap,ta->tp", seen, view.second)
    # An antenna and itself are no baseline.
    itself = np.einsum("tap,ta->p", seen, view.first * view.second)
    return np.einsum("tp,tp->p", first, second) - itself


def _round_beam_at_nodes(
    round_beam, image_channel, frequency_ratio, pointing_ra_dec, node_ra_dec
):
    """The power beam that the gridder applies, as a function of the numbers of
    integrations and of nodes, [n_item] each, with the result [n_item, n_frequency].

    ``pointing_ra_dec`` is [n_time, 2] and ``node_ra_dec`` [n_node, 2].
    """

    def beam(time, node):
        offset = sin_project(pointing_ra_dec[time], node_ra_dec[node])
        distance = np.linalg.norm(offset, axis=-1)
        return _round_beam_at(round_beam, distance, image_channel, frequency_ratio)

    return beam


def _round_beam_at(round_beam, distance, image_channel, frequency_ratio):
    """The power beam that the gridder applies at each ``distance`` (rad) from the pointing,
    [n_distance, n_frequency]. The beam of an image channel gets narrower with the frequency
    of the data, by ``frequency_ratio``."""
    radius, power_beam = round_beam
    return np.stack(
        [
            np.interp(distance * ratio, radius, power_beam[channel], right=0.0)
            for ratio, channel in zip(frequency_ratio, image_channel, strict=True)
        ],
        axis=-1,
    )


def _add_mueller_matrices(
    matrix_sum,
    noise_sum,
    image_channel,
    sources,
    antenna_response,
    pairs,
    pair_weight,
    noise,
    frequency,
    beam_of_gridder,
    processing_function_threads,
    *,
    kernels: str | dict | None = None,
):
    """Add ``sum G^H W M T`` of an MSv4 to ``matrix_sum``, [n_node, n_image_channel,
    n_correlation, n_stokes], and ``sum G^H W^2 / w G`` to ``noise_sum``, [n_node,
    n_image_channel, n_correlation], in place.

    The weights, [n_time, n_pair, n_frequency, n_correlation], have the times and the
    pairs of antennas of the antenna response; ``noise``, [n_time, n_frequency,
    n_correlation], is ``sum W^2 / w``. ``kernels`` is that of :func:`make_weight_sums`.
    """
    for time, node, beam in _blocks_of_nodes(
        sources, antenna_response, pair_weight.shape, beam_of_gridder
    ):
        plane = (node[:, None], image_channel)
        np.add.at(noise_sum, plane, beam[..., None] ** 2 * noise[time])
        visibility = _mueller_matrices(
            sources,
            time,
            node,
            beam,
            antenna_response,
            pairs,
            frequency,
            processing_function_threads,
            kernels=kernels,
        )
        np.add.at(
            matrix_sum,
            plane,
            np.einsum("nspfc,npfc->nfcs", visibility, pair_weight[time]),
        )


def _add_products_of_mueller_matrices(
    matrix_sum,
    noise_sum,
    image_channel,
    sources,
    antenna_response,
    pairs,
    pair_weight,
    noise,
    frequency,
    cut,
    processing_function_threads,
    to_stokes,
    gridder_response,
    *,
    kernels: str | dict | None = None,
):
    """:func:`_add_mueller_matrices` for a gridder with the Jones matrices of the antennas.

    Here ``noise_sum`` is [n_node, n_image_channel, n_correlation, n_correlation], and
    ``noise`` has an axis of pairs, like the weights. ``cut`` is what the beam of the
    gridder has in common for all correlations. ``gridder_response`` is the antenna response
    with the beam models and the elements of the Mueller matrix that the gridder applies.
    """
    for time, node, beam in _blocks_of_nodes(
        sources, antenna_response, pair_weight.shape, cut
    ):
        of_data, of_gridder = (
            _mueller_matrices(
                sources,
                time,
                node,
                np.ones((len(time), 1)),
                response,
                pairs,
                frequency,
                processing_function_threads,
                kernels=kernels,
            )
            for response in (antenna_response, gridder_response)
        )
        gridder = np.einsum("nspfc,sd->npfcd", of_gridder, to_stokes)
        gridder *= beam[:, None, :, None, None]
        plane = (node[:, None], image_channel)
        weighted = gridder.conj() * noise[time][..., None]
        np.add.at(noise_sum, plane, np.einsum("npfcd,npfce->nfde", weighted, gridder))
        weighted = of_data * pair_weight[time][:, None]
        np.add.at(
            matrix_sum, plane, np.einsum("npfcd,nspfc->nfds", gridder.conj(), weighted)
        )


def _blocks_of_nodes(sources, antenna_response, weight_shape, beam_of_gridder):
    """Yield numbers of integrations and of nodes, [n_item] each, and the beam of the
    gridder, [n_item, n_frequency], some at a time, for all nodes that it reaches."""
    n_node, n_stokes, _ = sources[0].shape
    n_time, n_pair, *plane = weight_shape
    # Visibility and uvw of a pair, direction and angles of an antenna, and the source.
    n_bytes = n_pair * (16 * plane[0] * plane[1] + 24)
    n_bytes += 64 * len(antenna_response["beam_models"]) + 64 * plane[0] + 64
    n_block = max(1, _BLOCK_BYTES // (n_stokes * n_bytes))
    for start in range(0, n_time * n_node, n_block):
        item = np.arange(start, min(start + n_block, n_time * n_node))
        time, node = np.divmod(item, n_node)
        beam = np.ones((len(item), 1))
        if beam_of_gridder is not None:
            beam = beam_of_gridder(time, node)
            # A node outside of the celestial sphere has no flux.
            inside = beam.any(axis=1) & sources[0][node].any(axis=(1, 2))
            time, node, beam = time[inside], node[inside], beam[inside]
            if not len(time):
                continue
        yield time, node, beam


def _mueller_matrices(
    sources,
    time,
    node,
    factor,
    antenna_response,
    pairs,
    frequency,
    processing_function_threads,
    *,
    kernels: str | dict | None = None,
):
    """``M T`` at the integrations ``time`` and the nodes ``node``, times ``factor``,
    [n_item, n_frequency], as [n_item, n_stokes, n_pair, n_frequency, n_correlation].

    The prediction adds up its sources, so each node with each Stokes parameter at each time
    is there a time of its own. ``kernels`` is that of :func:`make_weight_sums`.
    """
    flux, ra_dec = sources
    n_stokes, n_pair = flux.shape[1], pairs.shape[1]
    plane = (len(frequency), len(antenna_response["correlation_index"]))
    of_item = np.repeat(time, n_stokes)
    visibility = np.zeros((len(of_item), n_pair, *plane), np.complex128)
    response = dict(antenna_response)
    for key in (*_PER_INTEGRATION, *EFFECTS_IN_TIME):
        if key in antenna_response:
            response[key] = antenna_response[key][of_item]
    add_point_source_visibilities(
        visibility,
        np.zeros((len(of_item), n_pair, 3)),
        *pairs,
        frequency,
        (flux[node][:, :, None] * factor[:, None, :, None]).reshape(
            1, len(of_item), -1, 4
        ),
        np.repeat(ra_dec[node], n_stokes, axis=0)[:, None],
        response,
        processing_function_threads,
        kernels=kernels,
    )
    return visibility.reshape(len(time), n_stokes, n_pair, *plane)


def _splines_at_pixels(normalization_xds, name, img_xds, dtype):
    """:func:`splines_at_pixels` of a variable of ``normalization_xds``, for an image with
    the same frequencies."""
    frequency = normalization_xds.frequency.values
    if not np.array_equal(img_xds.frequency.values, frequency):
        raise ValueError(
            f"img_xds must have the frequencies {frequency} Hz of normalization_xds, got "
            f"{img_xds.frequency.values} Hz."
        )
    return splines_at_pixels(
        normalization_xds[name], img_xds.l.values, img_xds.m.values, dtype
    )


def splines_at_pixels(on_raster, l, m, dtype=np.float64):  # noqa: E741
    """Cubic splines through the nodes of a raster, at the pixels of an image.

    Parameters
    ----------
    on_raster : xarray.DataArray, (..., l_raster, m_raster)
        A variable of :func:`make_normalization` or of
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`.
    l, m : numpy.ndarray, rad
        Axes of the image, inside of the raster.
    dtype : numpy.dtype, optional

    Returns
    -------
    l_splines : scipy.sparse.sparray, [n_l, n_l_raster]
        The B-splines along ``l``: only four of them are not 0 at a pixel.
    along_m : numpy.ndarray, [..., n_l_raster, n_m]
        ``l_splines[rows] @ along_m[...]`` has the values at the pixels of some rows. The
        image of the whole raster takes much more memory than the two.

    Raises
    ------
    ValueError
        If a pixel is outside of the raster.
    """
    l_raster, m_raster = _raster_around(on_raster, l, m)
    values = on_raster.values
    along_m = np.empty((*values.shape[:-1], len(m)), dtype)
    for element in np.ndindex(values.shape[:-2]):
        l_splines = make_interp_spline(l_raster, values[element])
        along_m[element] = CubicSpline(m_raster, l_splines.c, axis=1)(m)
    basis = BSpline.design_matrix(l, l_splines.t, l_splines.k)
    return basis.astype(dtype), along_m


def values_at_points(on_raster, l, m):  # noqa: E741
    """The cubic splines of :func:`splines_at_pixels` at single points.

    Parameters
    ----------
    on_raster : xarray.DataArray, (..., l_raster, m_raster)
    l, m : numpy.ndarray, [n_point], rad
        Coordinates of each point, inside of the raster.

    Returns
    -------
    numpy.ndarray, [..., n_point] float64

    Raises
    ------
    ValueError
        If a point is outside of the raster.
    """
    raster = _raster_around(on_raster, l, m)
    values = np.empty((*on_raster.shape[:-2], len(l)))
    for element in np.ndindex(values.shape[:-1]):
        splines = RectBivariateSpline(*raster, on_raster.values[element])
        values[element] = splines.ev(l, m)
    return values


def _raster_around(on_raster, l, m):  # noqa: E741
    """The nodes along ``l`` and ``m``, checked to be around all pixels."""
    raster = on_raster.l_raster.values, on_raster.m_raster.values
    for axis, pixels, nodes in zip("lm", (l, m), raster, strict=True):
        if len(pixels) and (pixels.min() < nodes[0] or pixels.max() > nodes[-1]):
            raise ValueError(
                f"The axis {axis} of img_xds must be inside of the raster of "
                f"normalization_xds, {nodes[0]} to {nodes[-1]} rad, got {pixels.min()} to "
                f"{pixels.max()} rad."
            )
    return raster
