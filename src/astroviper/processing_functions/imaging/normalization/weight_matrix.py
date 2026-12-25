"""The weight matrix of an image: from the weighted sum of the data to flat noise and flat sky.

The data see a source through the beams of the antennas: away from the pointing its
Stokes parameters are weaker, and mixed. A gridder without a beam leaves this in the
image. One matrix for each direction takes it out, once, after the gridding.

For a direction with ``n = sqrt(1 - l**2 - m**2)``, ``S`` are the Stokes parameters of a
source, and ``T`` takes them to the correlations. ``V_k`` is a visibility, ``M_k`` its
Mueller matrix, ``W_k`` its imaging weight and ``w_k`` its weight, ``1 / sigma**2`` of the
real part. ``a`` is the power of ``n`` that the gridder leaves in the image of a source
(``n_power``). Each correlation has its own sums::

    I_W = n^a Re T^-1 [sum_k W_k V_k exp(-2 pi i phase_k)] / sum_k W_k  image of the gridder
    D   = n^a Re T^-1 [sum_k W_k M_k T] / sum_k W_k                     I_W = D S at a source
    N   = n^(2 a) Re T^-1 [sum_k W_k^2 / w_k] T^-H / (sum_k W_k)^2      covariance of the noise

    sigma_I = sqrt([D^-1 N D^-T]_II)     noise of Stokes I in D^-1 I_W
    P       = min(sigma_I) / sigma_I     effective primary beam
    F       = P D^-1

``F I_W`` is the **flat noise** image: its noise in Stokes I is the same everywhere, and a
source has the value ``P S``. ``F I_W / P`` is the **flat sky** image, with the value
``S``. ``D`` and ``N`` get 1e-5 of their largest Stokes I element on the diagonal, so that
``F`` is finite where no beam reaches. The minimum of ``sigma_I`` is that of the raster
below, which is a little larger than the image: if the best place is outside of the image,
``P`` is below 1 everywhere in it.

With two correlations the matrices are 2 x 2: Stokes I and V, or I and Q. A source has the
values ``P S`` then only if the other two Stokes parameters, which the data do not tell, are
0 or do not leak into these.

A beam model can end where it still has power, and ``D`` has a step there. The splines below
cannot follow a step. So the sums take the beams without their ends
(:func:`~astroviper.processing_functions.antenna_beams.jones_beams.beam_without_end`), and
:func:`cut_primary_beam` multiplies ``P`` at the pixels by ``c``, the part of the data whose
two antennas have a beam there. If the beams are equal, the data have ``c D`` and ``F`` does
not change. Where ``P`` is 0 no antenna sees the sky: nothing is cleaned there, and the flat
sky image is NaN.

:func:`make_weight_sums` makes the sums at the nodes of a raster and
:func:`make_normalization` makes ``F`` and ``P`` from them, on a finer raster. Between the
nodes are cubic splines.

Q and U refer here, as in ``I_W`` and ``F I_W``, to the axis ``m`` of the image, carried from
the tangent point to the direction. So the matrices are smooth, also near a pole of the sky,
and a source has the same Q and U in all sidelobes of its image, as the cycles subtract it.
:func:`~astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north.turn_polarization_to_north`
turns the images to north at the pixel after the cycles.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT
from scipy.interpolate import BSpline, CubicSpline, make_interp_spline

from astroviper.processing_functions.antenna_beams.jones_beams import beam_without_end
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    directional_cosines,
    inverse_sin_project,
    sin_project,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
    select_transform_matrix,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.imaging.utils.plane_mapping import (
    get_polarization_map,
    get_time_map,
)
from astroviper.processing_functions.imaging.weight_statistics import valid_sample_mask
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    ANTENNA_ANGLES,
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
# Integrations look at one place of the sky if the pointings differ by less than this part of
# wavelength / diameter. At most so many of them tell which part of the baselines sees a
# pixel, and a smaller part than the last number counts as none.
_ONE_PLACE = 0.1
_N_INTEGRATIONS = 16
_SMALLEST_PART = 0.01
# Memory of the arrays for one block of data, and pixels in one block of the image.
_BLOCK_BYTES = 32 << 20
_BLOCK_PIXELS = 1 << 16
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
    kernels: str | dict | None = None,
):
    """Sum the weights and the Mueller matrices of the data at the nodes of a raster.

    The prediction of the visibilities makes the Mueller matrices, too: each node is a
    source with 1 Jy in one Stokes parameter, on baselines of length zero. There is one
    antenna for each beam model
    (:func:`~astroviper.processing_functions.visibility_prediction.antenna_response.mean_antenna_response`),
    and successive integrations that see the same beam are one. No beam ends here
    (:func:`cut_primary_beam`).

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        At least one Measurement Set, ``{name: node}``, with the roles ``weight``,
        ``weight_imaging`` and ``flag`` in the data group, and with ``antenna_xds``. The
        samples count that the gridders take: those of
        :func:`~astroviper.processing_functions.imaging.weight_statistics.valid_sample_mask`
        without autocorrelations.
    img_xds : xarray.Dataset
        Image with one time. The planes are correlations or Stokes parameters.
    antenna_responses : dict
        ``{name: antenna response}`` from
        :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`.
        All of their beam models set the raster, also those without an antenna or without
        a Measurement Set in ``ps_xdt``: the sums of parts of the data can be added if
        each part gets the responses of all parts. Its own ones are enough if all parts
        have the same beam models, with apertures that do not change with the frequency.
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
    kernels : str, dict or None, optional
        Implementations of the compute kernels: the DFT prediction (``dft``),
        the DFT imaging (``dft_image``), the Hogbom and Asp model updates
        (``hogbom``, ``asp``), the uv <-> lm FFTs (``fft``), the gridder
        (``grid``), the imaging-weight gridder (``weights``) and the visibilities
        of point sources with the beam of each antenna (``vis``). It does not
        choose the gridding convolution kernel (the table that ``grid``
        convolves with). ``None`` (default) calls the reference kernels, as
        without this parameter. A string selects implementations: an optional
        leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
        tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
        stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
        bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``,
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

    Returns
    -------
    xarray.Dataset
        ``WEIGHT_MATRIX_SUM`` ``(time, frequency, correlation, stokes, l_raster,
        m_raster)`` complex128, ``sum W M T``; ``NOISE_MATRIX_SUM`` ``(time, frequency,
        correlation, correlation_in, l_raster, m_raster)`` complex128, ``sum W^2 / w``;
        ``SUM_OF_WEIGHTS`` ``(time, frequency, correlation)`` float64. The scalar
        coordinate ``raster_step`` (rad) is the distance of the nodes.

    Raises
    ------
    KeyError
        If ``antenna_responses`` does not have a Measurement Set of ``ps_xdt``.
    ValueError
        If there is no Measurement Set, if an antenna response has other times, antennas
        or correlations than its Measurement Set, not the Mueller elements that take each
        correlation to itself, or directions or angles that are not finite for an antenna
        with data, if the correlations of two Measurement Sets differ, if times,
        correlations or frequencies do not fit the image, or if the image has no
        reference direction.
    """
    if not ps_xdt:
        raise ValueError("ps_xdt has no Measurement Set.")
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
    reference_direction = _reference_direction(img_xds)
    _, correlations, stokes = select_transform_matrix(
        frozenset(next(iter(labels.values()))), "stokes"
    )
    resolution = _beam_resolution(img_xds, antenna_responses)
    raster_step = _raster_step(antenna_responses, resolution)
    l_raster, m_raster = (
        _raster_nodes(img_xds[axis].values, raster_step) for axis in ("l", "m")
    )
    sources = _unit_sources(
        l_raster, m_raster, reference_direction, correlations, stokes
    )

    raster = (len(l_raster), len(m_raster))
    plane = (img_xds.sizes["frequency"], len(correlations))
    matrix_sum = np.zeros(
        (raster[0] * raster[1], *plane, len(stokes)), dtype=np.complex128
    )
    noise_sum, sum_of_weights = np.zeros(plane), np.zeros(plane)
    for name, ms_xdt in ps_xdt.items():
        # From here on the correlations have the order of the matrix.
        response = {
            **antenna_responses[name],
            "correlation_index": polarization_index(correlations),
            "beam_models": [
                beam_without_end(model)
                for model in antenna_responses[name]["beam_models"]
            ],
        }
        pairs, pair_weight, antenna_weight, noise = _sum_weights(
            ms_xdt,
            ms_xdt.attrs["data_groups"][ms_data_group_in_name],
            [labels[name].index(label) for label in correlations],
            response["beam_model_map"],
        )
        if not pair_weight.any():
            continue
        np.add.at(noise_sum, image_channel[name], noise)
        np.add.at(sum_of_weights, image_channel[name], pair_weight.sum(axis=(0, 1)))
        mean_response = mean_antenna_response(response, antenna_weight)
        if not all(np.isfinite(mean_response[key]).all() for key in _PER_INTEGRATION):
            raise ValueError(
                f"antenna_responses[{name!r}] must have finite values of "
                f"{_PER_INTEGRATION} for all antennas with data."
            )
        group = _integration_groups(
            mean_response, antenna_weight.any(axis=1), resolution
        )
        _add_mueller_matrices(
            matrix_sum,
            image_channel[name],
            sources,
            mean_antenna_response(response, antenna_weight, group),
            pairs,
            np.add.reduceat(pair_weight, np.unique(group, return_index=True)[1]),
            ms_xdt.frequency.values,
            processing_function_threads,
            kernels=kernels,
        )

    noise_matrix = np.einsum(
        "fc,cd,lm->fcdlm", noise_sum, np.eye(plane[1]), np.ones(raster)
    )
    planes = ("time", "frequency", "correlation")
    return xr.Dataset(
        {
            "WEIGHT_MATRIX_SUM": (
                (*planes, "stokes", "l_raster", "m_raster"),
                np.moveaxis(matrix_sum, 0, -1).reshape(1, *plane, len(stokes), *raster),
            ),
            "NOISE_MATRIX_SUM": (
                (*planes, "correlation_in", "l_raster", "m_raster"),
                noise_matrix[None].astype(np.complex128),
            ),
            "SUM_OF_WEIGHTS": (planes, sum_of_weights[None]),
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
        },
    )


def make_normalization(weight_sums_xds, n_power=0):
    """The matrix to flat noise, the effective primary beam and the noise of an image.

    Parameters
    ----------
    weight_sums_xds : xarray.Dataset
        From :func:`make_weight_sums`, for all data of the image.
    n_power : int, optional
        Power of ``n = sqrt(1 - l**2 - m**2)`` that the gridder leaves in the image of a
        source: 0 (default) for ``anti_alias``, 1 for ``direct_fourier_transform`` and
        ``w_projection``.

    Returns
    -------
    xarray.Dataset
        On a raster with smaller steps ``FLAT_NOISE_MATRIX`` ``(time, frequency, stokes,
        stokes_in, l_raster, m_raster)``, ``F`` of the module docstring, and
        ``PRIMARY_BEAM`` ``(time, frequency, l_raster, m_raster)``, ``P``.
        ``SENSITIVITY`` ``(frequency, polarization)``, Jy/beam, is the noise of the flat
        noise image where ``P`` is 1; in Stokes I it is the noise everywhere. All are
        float64.

        A channel in which a correlation has no weights, or no beam reaches the raster,
        has zeros in ``F`` and ``P`` and an infinite ``SENSITIVITY``.

    Raises
    ------
    ValueError
        If nodes of the raster are missing, as in the sum of two datasets with different
        rasters, or if a sum is not finite.
    """
    raster_step = weight_sums_xds.get("raster_step", np.nan)
    nodes, raster = [], []
    for axis in ("l_raster", "m_raster"):
        values = weight_sums_xds[axis].values
        # xarray adds datasets with different rasters at the nodes that both have.
        if len(values) < 2 or not np.allclose(np.diff(values), raster_step, atol=0.0):
            raise ValueError(
                f"weight_sums_xds must have all nodes of one raster along {axis}, got "
                f"{values} rad: only sums with the same raster can be added."
            )
        nodes.append(values)
        n_fine = _FINE_STEPS * (len(values) - 1) + 1
        raster.append(np.linspace(values[0], values[-1], n_fine))

    n_squared = 1.0 - raster[0][:, None] ** 2 - raster[1] ** 2
    n_factor = np.sqrt(np.maximum(n_squared, 0.0)) ** n_power

    def on_fine_raster(matrix):
        for axis in (-2, -1):
            matrix = CubicSpline(nodes[axis], matrix, axis=axis)(raster[axis])
        return matrix

    to_stokes, _, stokes = select_transform_matrix(
        frozenset(weight_sums_xds.correlation.values.tolist()), "stokes"
    )
    # T^-1 / sum W, [time, frequency, stokes, correlation]; 0 for a channel without data.
    sum_of_weights = weight_sums_xds.SUM_OF_WEIGHTS.values[:, :, None]
    has_data = np.all(sum_of_weights > 0, axis=-1, keepdims=True)
    to_stokes = to_stokes / np.where(has_data, sum_of_weights, np.inf)
    weight_matrix = np.einsum(
        "tfsc,tfcqlm->tfsqlm", to_stokes, weight_sums_xds.WEIGHT_MATRIX_SUM.values
    ).real
    noise_matrix = np.einsum(
        "tfsc,tfcdlm,tfqd->tfsqlm",
        to_stokes,
        weight_sums_xds.NOISE_MATRIX_SUM.values,
        to_stokes.conj(),
    ).real
    # On the fine raster, [time, frequency, l_raster, m_raster, stokes, stokes_in].
    weight_matrix = np.moveaxis(
        on_fine_raster(weight_matrix) * n_factor, (2, 3), (-2, -1)
    )
    noise_matrix = np.moveaxis(
        on_fine_raster(noise_matrix) * n_factor**2, (2, 3), (-2, -1)
    )
    empty = weight_matrix[..., 0, 0].max(axis=(2, 3)) <= 0
    for matrix in (weight_matrix, noise_matrix):
        matrix[empty] = np.eye(len(stokes))
        largest = matrix[..., 0, 0].max(axis=(2, 3), keepdims=True)
        matrix += _REGULARIZATION * largest[..., None, None] * np.eye(len(stokes))

    to_flat_sky = np.linalg.inv(weight_matrix)
    sigma = np.sqrt(
        np.einsum("...ij,...jk,...ik->...i", to_flat_sky, noise_matrix, to_flat_sky)
    )
    primary_beam = sigma[..., 0].min(axis=(2, 3), keepdims=True) / sigma[..., 0]
    sensitivity = np.max(sigma * (primary_beam == 1.0)[..., None], axis=(2, 3))
    primary_beam[empty] = 0.0
    sensitivity[empty] = np.inf
    flat_noise_matrix = primary_beam[..., None, None] * to_flat_sky
    planes = ("time", "frequency")
    return xr.Dataset(
        {
            "FLAT_NOISE_MATRIX": (
                (*planes, "stokes", "stokes_in", "l_raster", "m_raster"),
                np.moveaxis(flat_noise_matrix, (-2, -1), (2, 3)),
            ),
            "PRIMARY_BEAM": ((*planes, "l_raster", "m_raster"), primary_beam),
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
            "l_raster": raster[0],
            "m_raster": raster[1],
        },
    )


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
):
    """Multiply the primary beam by the part of the data that sees each pixel, in place.

    A baseline sees a pixel if both of its antennas have a beam there. The part is taken
    from the integrations of a Measurement Set that look at one place of the sky, at the
    lowest of their frequencies in a channel of the image. If the data look at several
    places, or have several Measurement Sets, the largest part counts: a ``P`` that is
    too large makes the imaging cycles slow, and one that is less than half of the right
    one lets them grow.

    Parameters
    ----------
    primary_beam : numpy.ndarray, [n_frequency, n_l, n_m]
        From :func:`effective_primary_beam`. It becomes 0 where less than one of a
        hundred baselines has a beam, and does not change if no beam model has an end.
    ps_xdt : xarray.DataTree or dict
        The Measurement Sets of :func:`make_weight_sums`.
    img_xds : xarray.Dataset
        The image, with a reference direction.
    antenna_responses : dict
        ``{name: antenna response}``, with the beams of the prediction.
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged.
    processing_function_threads : int, optional
        Number of threads, each of which changes another block of rows. A count
        below 1 runs one thread.
    """
    if all(
        np.isinf(model["max_rad_1GHz"])
        for response in antenna_responses.values()
        for model in response["beam_models"]
    ):
        return
    reference_direction = _reference_direction(img_xds)
    resolution = _beam_resolution(img_xds, antenna_responses)
    views = []
    for name, ms_xdt in ps_xdt.items():
        views += _views_of_the_sky(
            ms_xdt,
            ms_xdt.attrs["data_groups"][ms_data_group_in_name],
            antenna_responses[name],
            get_frequency_map(img_xds, ms_xdt),
            reference_direction,
            resolution,
        )
    l, m = img_xds.l.values, img_xds.m.values  # noqa: E741

    def cut(rows):
        pixels = np.stack(np.broadcast_arrays(l[rows, None], m, 0.0), axis=-1)
        pixels[..., 2] = np.sqrt(np.maximum(1.0 - np.sum(pixels**2, axis=-1), 0.0))
        for channel, plane in enumerate(primary_beam):
            part = _part_that_sees(pixels.reshape(-1, 3), views, channel)
            plane[rows] *= part.reshape(pixels.shape[:2])

    n_rows = max(1, _BLOCK_PIXELS // len(m))
    blocks = [slice(row, row + n_rows) for row in range(0, len(l), n_rows)]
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
    stokes = normalization_xds.stokes.values.tolist()
    if img_xds.polarization.values.tolist() != stokes:
        raise ValueError(
            f"img_xds must have the Stokes parameters {stokes} of normalization_xds, got "
            f"{img_xds.polarization.values.tolist()}."
        )
    sky = img_xds[img_xds.attrs["data_groups"][image_data_group_name]["sky"]]
    image = sky.transpose("time", "frequency", "polarization", "l", "m").values
    l_splines, along_m = _splines_at_pixels(
        normalization_xds, "FLAT_NOISE_MATRIX", img_xds, image.dtype
    )

    # No dense matrix product here: OpenBLAS built with OpenMP returns wrong products when
    # threads of one process call it at once.
    def change(rows):
        splines = l_splines[rows]
        for time, frequency in np.ndindex(image.shape[:2]):
            block = image[time, frequency, :, rows]
            block[:] = [
                sum(
                    (splines @ element) * plane
                    for element, plane in zip(row_of_matrix, block, strict=True)
                )
                for row_of_matrix in along_m[time, frequency]
            ]

    n_l, n_m = image.shape[-2:]
    n_rows = max(1, _BLOCK_PIXELS // n_m)
    blocks = [slice(row, row + n_rows) for row in range(0, n_l, n_rows)]
    with ThreadPoolExecutor(max(1, processing_function_threads)) as pool:
        # The list raises the error of a block here.
        list(pool.map(change, blocks))


def _reference_direction(img_xds):
    """``[2]`` right ascension and declination (rad) of ``l = m = 0``."""
    reference = image_reference_direction(img_xds)
    if reference is None:
        raise ValueError(
            "img_xds must have a reference direction (coordinate_system_info)."
        )
    return reference[0]


def _beam_resolution(img_xds, antenna_responses):
    """Wavelength / diameter (rad) of the largest aperture, at the highest frequency."""
    diameter = max(
        2.0 * np.max(model["radius"] * np.maximum(model["axis_ratio"], 1.0))
        if model["kind"] == "aperture"
        else model["dish_diameter"]
        for response in antenna_responses.values()
        for model in response["beam_models"]
    )
    return SPEED_OF_LIGHT / (img_xds.frequency.values.max() * diameter)


def _raster_step(antenna_responses, resolution):
    """Step (rad) of the raster of the sums, see ``_RASTER_STEP``."""
    half = any(
        model["kind"] == "polynomial" or model.get("func") == "casa_airy"
        for response in antenna_responses.values()
        for model in response["beam_models"]
    )
    return _RASTER_STEP * resolution / (2.0 if half else 1.0)


def _raster_nodes(pixels, step):
    """Five or more multiples of ``step``, with one more than needed at each end: in its
    last interval a spline is less exact."""
    first = np.floor(pixels.min() / step) - 1
    last = max(np.ceil(pixels.max() / step) + 1, first + 4)
    return step * np.arange(first, last + 1)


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


def _sum_weights(ms_xdt, data_group, order, beam_model_map):
    """Sums of the imaging weights of an MSv4, without its autocorrelations.

    ``order`` are the numbers of the correlations. Returns the pairs of beam models, [2,
    n_pair]; ``sum W`` of each pair, [n_time, n_pair, n_frequency, n_correlation], and of
    each antenna, [n_time, n_antenna]; and ``sum W^2 / w``, [n_frequency, n_correlation].
    """
    antennas = np.array(baseline_antennas(ms_xdt))
    cross = antennas[0] != antennas[1]
    antennas = antennas[:, cross]
    model = np.unique(beam_model_map, return_inverse=True)[1]
    pairs, pair = np.unique(model[antennas], axis=1, return_inverse=True)
    n_time = ms_xdt.sizes["time"]
    plane = (ms_xdt.sizes["frequency"], len(order))
    pair_weight = np.zeros((n_time, pairs.shape[1], *plane))
    antenna_weight = np.zeros((n_time, len(model)))
    noise = np.zeros(plane)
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
        noise += np.sum(weight_imaging**2 / np.where(valid, weight, 1.0), axis=(0, 1))
        time = np.arange(n_time)[times, None]
        np.add.at(pair_weight, (time, pair), weight_imaging)
        for antenna in antennas:
            np.add.at(antenna_weight, (time, antenna), weight_imaging.sum(axis=(2, 3)))
    return pairs, pair_weight, antenna_weight, noise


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


def _views_of_the_sky(
    ms_xdt, data_group, antenna_response, image_channel, reference_direction, resolution
):
    """The places of the sky that the antennas of an MSv4 look at, one after the other.

    A list of ``(direction, weight, radius)``: the unit vectors of the pointings in the
    frame ``(l, m, n)`` of the image, [n_time, n_antenna, 3]; the weights of the antennas,
    [n_time, n_antenna], whose products are the weights of the baselines; and for each
    channel of the image that has data the radius (sine of the angle) at which the beam
    of each antenna ends, ``{channel: [n_antenna]}``.
    """
    beam_model_map = antenna_response["beam_model_map"]
    correlations = np.arange(ms_xdt.sizes["polarization"])
    weight = _sum_weights(ms_xdt, data_group, correlations, beam_model_map)[2]
    has_data = weight.any(axis=1)
    if not has_data.any():
        return []
    group = _integration_groups(
        mean_antenna_response(antenna_response, weight),
        has_data,
        resolution,
        _ONE_PLACE,
        np.inf,
    )
    ends = np.array(
        [model["max_rad_1GHz"] for model in antenna_response["beam_models"]]
    )
    frequency = ms_xdt.frequency.values
    radius = {
        channel: ends[beam_model_map]
        / (frequency[image_channel == channel].min() / 1e9)
        for channel in np.unique(image_channel)
    }
    ra_dec = np.broadcast_to(antenna_response["pointing_ra_dec"], (*weight.shape, 2))
    towards_center = np.sum(
        directional_cosines(ra_dec) * directional_cosines(reference_direction), axis=-1
    )
    direction = np.concatenate(
        [sin_project(reference_direction, ra_dec), towards_center[..., None]], axis=-1
    )
    views = []
    for number in np.unique(group[has_data]):
        times = np.flatnonzero(has_data & (group == number))
        times = times[:: -(-len(times) // _N_INTEGRATIONS)]
        of_times = weight[times]
        of_times = of_times / np.sqrt(of_times.sum(axis=1, keepdims=True))
        views.append((direction[times], of_times, radius))
    return views


def _part_that_sees(pixels, views, channel):
    """Part of the baselines whose two antennas have a beam at each pixel, [n_pixel].

    ``pixels``, [n_pixel, 3], are unit vectors like the pointings of ``views``, from
    :func:`_views_of_the_sky`. The largest part of all views counts. There are no products
    of dense matrices, as in :func:`apply_flat_noise_matrix`.
    """
    part = np.zeros(len(pixels))
    rims = []
    for direction, weight, radius in views:
        if channel not in radius:
            continue
        # The cosine of the angle at which a beam ends, at most 90 degrees.
        edge = np.sqrt(np.maximum(1.0 - radius[channel] ** 2, 0.0))
        used = weight > 0
        center = np.sum(np.where(used[..., None], direction, 0.0), axis=(0, 1))
        center /= np.linalg.norm(center)
        distance, offset = (
            np.arccos(np.clip(np.einsum("...i,i->...", vectors, center), -1.0, 1.0))
            for vectors in (pixels, direction)
        )
        nearest = np.min(np.arccos(edge) - offset, initial=np.inf, where=used)
        farthest = np.max(np.arccos(edge) + offset, initial=0.0, where=used)
        # All antennas see a pixel around the centre. The angles are rounded by 1e-8.
        part[distance < nearest - 1e-7] = 1.0
        rims.append((distance < farthest + 1e-7, direction, weight, edge))

    def of_baselines(weight):
        squares = np.einsum("...a,...a->...", weight, weight)
        return np.sum(weight.sum(axis=-1) ** 2 - squares, axis=-1)

    for rim, direction, weight, edge in rims:
        rim = np.flatnonzero(rim & (part < 1.0))
        n_block = 1 + 32 * rim.size * weight.size // _BLOCK_BYTES
        for some in np.array_split(rim, n_block):
            cosine = np.einsum(
                "pi,ij->pj", pixels[some], direction.reshape(-1, 3).T
            ).reshape(-1, *weight.shape)
            seen = np.multiply(cosine > edge, weight, out=cosine)
            part[some] = np.maximum(
                part[some], of_baselines(seen) / of_baselines(weight)
            )
    part[part < _SMALLEST_PART] = 0.0
    return part


def _add_mueller_matrices(
    matrix_sum,
    image_channel,
    sources,
    antenna_response,
    pairs,
    pair_weight,
    frequency,
    processing_function_threads,
    *,
    kernels: str | dict | None = None,
):
    """Add ``sum W M T`` of an MSv4 to ``matrix_sum``, [n_node, n_image_channel,
    n_correlation, n_stokes], in place.

    The weights, [n_time, n_pair, n_frequency, n_correlation], have the times and the
    pairs of antennas of the antenna response. The prediction adds up its sources, so
    each node with each Stokes parameter at each time is there a time of its own.
    ``kernels`` is that of :func:`make_weight_sums`.
    """
    flux, ra_dec = sources
    n_node, n_stokes, _ = flux.shape
    n_time, n_pair, *plane = pair_weight.shape
    # Visibility and uvw of a pair, direction and angles of an antenna, and the source.
    n_bytes = n_pair * (16 * plane[0] * plane[1] + 24)
    n_bytes += 64 * len(antenna_response["beam_models"]) + 128
    n_block = max(1, _BLOCK_BYTES // (n_stokes * n_bytes))
    for start in range(0, n_time * n_node, n_block):
        item = np.arange(start, min(start + n_block, n_time * n_node))
        time, node = np.divmod(item, n_node)
        of_item = np.repeat(time, n_stokes)
        visibility = np.zeros((len(of_item), n_pair, *plane), np.complex128)
        response = dict(antenna_response)
        for key in _PER_INTEGRATION:
            response[key] = antenna_response[key][of_item]
        add_point_source_visibilities(
            visibility,
            np.zeros((len(of_item), n_pair, 3)),
            *pairs,
            frequency,
            flux[node].reshape(1, -1, 1, 4),
            np.repeat(ra_dec[node], n_stokes, axis=0)[:, None],
            response,
            processing_function_threads,
            kernels=kernels,
        )
        visibility = visibility.reshape(len(item), n_stokes, n_pair, *plane)
        np.add.at(
            matrix_sum,
            (node[:, None], image_channel),
            np.einsum("nspfc,npfc->nfcs", visibility, pair_weight[time]),
        )


def _splines_at_pixels(normalization_xds, name, img_xds, dtype):
    """Cubic splines through a variable of ``normalization_xds``, as two factors.

    The first is a sparse matrix, [n_l, n_l_raster], with the B-splines along ``l``: only
    four of them are not 0 at a pixel. The second is an array, [time, frequency, ...,
    n_l_raster, n_m]. Their product has the values at the pixels.
    """
    frequency = normalization_xds.frequency.values
    if not np.array_equal(img_xds.frequency.values, frequency):
        raise ValueError(
            f"img_xds must have the frequencies {frequency} Hz of normalization_xds, got "
            f"{img_xds.frequency.values} Hz."
        )
    for axis in ("l", "m"):
        pixels, nodes = img_xds[axis].values, normalization_xds[f"{axis}_raster"].values
        if pixels.min() < nodes[0] or pixels.max() > nodes[-1]:
            raise ValueError(
                f"The axis {axis} of img_xds must be inside of the raster of "
                f"normalization_xds, {nodes[0]} to {nodes[-1]} rad, got {pixels.min()} to "
                f"{pixels.max()} rad."
            )
    values = normalization_xds[name].values
    along_m = np.empty((*values.shape[:-1], img_xds.sizes["m"]), dtype)
    for element in np.ndindex(values.shape[:-2]):
        l_splines = make_interp_spline(
            normalization_xds.l_raster.values, values[element]
        )
        m_splines = CubicSpline(normalization_xds.m_raster.values, l_splines.c, axis=1)
        along_m[element] = m_splines(img_xds.m.values)
    basis = BSpline.design_matrix(img_xds.l.values, l_splines.t, l_splines.k)
    return basis.astype(dtype), along_m
