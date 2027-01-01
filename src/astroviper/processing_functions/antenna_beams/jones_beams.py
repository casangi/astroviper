"""Jones matrices of the antenna beam models, on the sky and for the visibility kernels.

Beam models are described in
:mod:`astroviper.processing_functions.antenna_beams.beam_models`.

* :func:`pack_beam_models` flattens a list of models into the plain arrays that
  the visibility kernels take, resolved to the channels of the data;
  :func:`beam_at_frequencies` takes such a model to other frequencies,
  :func:`beam_without_end` takes the end from it, and
  :func:`aperture_diameters` gives the diameters of its aperture;
* :func:`sample_jones` gives the Jones matrix of a packed model in the basis of
  the receptors, at directions in the frame of the antenna, and
  :func:`sample_jones_on_rings` around its axis;
* :func:`beam_model_effects` tells what a packed model has: squint, leakage, or a
  beam that is not round;
* :func:`receptor_rotation` turns the polarization of the sky into the basis of
  the receptors, and :func:`apply_mueller` applies the selected elements of the
  Mueller matrix of two antennas to a flux;
* :func:`make_jones_beam` and :func:`make_mueller_matrix` make images of both,
  for one or several parallactic angles.

A Jones matrix is stored as the row-major vector ``[J_pp, J_pq, J_qp, J_qq]``
with ``(p, q) = (R, L)`` or ``(X, Y)``: ``J_pq`` is the response of receptor
``p`` to polarization ``q``. The 16 Mueller elements are numbered row-wise,
``M[f // 4, f % 4] = J1[a] conj(J2[b])`` with ``(a, b) = MAP_MUELLER_TO_JONES[f]``.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import numpy as np
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.aperture_models import (
    FREQUENCY_INTERPOLATIONS,
    aperture_model_at_frequencies,
    aperture_model_response,
    ellipse_diameters,
    pack_aperture_model,
)
from astroviper.processing_functions.antenna_beams.beam_models import beam_model_kind
from astroviper.processing_functions.antenna_beams.jones_beams_cpp import (
    sample_jones_cpp,
)
from astroviper.processing_functions.antenna_beams.symmetric_beams import (
    nearest_frequency_index,
    outside_beam_cut,
    pack_symmetric_beam_model,
    symmetric_beam_response,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    antenna_frame_coordinates,
)
from astroviper.utils.polarization_labels import (
    normalize_polarization,
    polarization_basis,
    polarization_index,
)

MAP_MUELLER_TO_JONES = np.array(
    [
        [0, 0], [0, 1], [1, 0], [1, 1],
        [0, 2], [0, 3], [1, 2], [1, 3],
        [2, 0], [2, 1], [3, 0], [3, 1],
        [2, 2], [2, 3], [3, 2], [3, 3],
    ]
)  # fmt: skip

# The Jones matrices that make_jones_beam holds before they go into the image.
_IMAGE_BLOCK_BYTES = 8 << 20

BEYOND_VALID_RADIUS = ("zero", "extrapolate")

DEFAULT_BEAM_PARAMS = {
    "mueller_selection": list(range(16)),
    "frequency_interpolation": "linear",
    "beyond_valid_radius": "zero",
}


def mueller_elements(mueller_selection: Sequence[int]) -> np.ndarray:
    """The numbers of elements of the Mueller matrix, as they are given.

    Parameters
    ----------
    mueller_selection : sequence of int

    Returns
    -------
    np.ndarray, [n_element] int64

    Raises
    ------
    ValueError
        For anything but one or more integers from 0 to 15.
    """
    elements = np.ravel(mueller_selection)
    if (
        elements.dtype.kind not in "iu"
        or elements.size == 0
        or elements.min() < 0
        or elements.max() > 15
    ):
        raise ValueError(
            "mueller_selection must hold the numbers (0 to 15) of elements of the 4x4 "
            f"Mueller matrix, got {mueller_selection!r}."
        )
    return elements.astype(np.int64)


def resolve_beam_params(beam_params: dict | None) -> dict:
    """Beam parameters with the defaults of :data:`DEFAULT_BEAM_PARAMS` filled in.

    Parameters
    ----------
    beam_params : dict, optional
        ``mueller_selection``, and ``frequency_interpolation`` and
        ``beyond_valid_radius`` for :func:`pack_beam_models`.

    Returns
    -------
    dict
        A new dict; ``mueller_selection`` holds each selected element once, in
        increasing order.

    Raises
    ------
    ValueError
        For an unknown key or value.
    """
    unknown = sorted(set(beam_params or {}) - set(DEFAULT_BEAM_PARAMS))
    if unknown:
        raise ValueError(
            f"beam_params: unknown keys {unknown}; expected {list(DEFAULT_BEAM_PARAMS)}."
        )
    params = {**DEFAULT_BEAM_PARAMS, **(beam_params or {})}
    params["mueller_selection"] = np.unique(
        mueller_elements(params["mueller_selection"])
    )
    for name, allowed in (
        ("frequency_interpolation", FREQUENCY_INTERPOLATIONS),
        ("beyond_valid_radius", BEYOND_VALID_RADIUS),
    ):
        if params[name] not in allowed:
            raise ValueError(
                f"beam_params: {name} must be one of {allowed}, got {params[name]!r}."
            )
    return params


def pack_beam_models(
    beam_models: Sequence,
    frequency: np.ndarray,
    frequency_interpolation: str = "linear",
    beyond_valid_radius: str = "zero",
) -> list[dict]:
    """The plain values of beam models at the channels of the data, for the visibility kernels.

    Parameters
    ----------
    beam_models : sequence of dict or xr.Dataset
        Analytic models, aperture models and beam polynomials
        (:mod:`~astroviper.processing_functions.antenna_beams.beam_models`).
    frequency : np.ndarray, [n_frequency], Hz
    frequency_interpolation : {"linear", "nearest"}
        For the aperture models
        (:func:`~astroviper.processing_functions.antenna_beams.aperture_models.pack_aperture_model`).
    beyond_valid_radius : {"zero", "extrapolate"}
        The beam of an aperture model beyond its ``max_radius_1ghz``: zero, or the
        far field of the fitted aperture field, with sidelobes at the right places,
        but not measured there. Analytic models and beam polynomials always end at
        their own radius, which is a part of the model.

    Returns
    -------
    list of dict
        From :func:`~astroviper.processing_functions.antenna_beams.aperture_models.pack_aperture_model`
        or :func:`~astroviper.processing_functions.antenna_beams.symmetric_beams.pack_symmetric_beam_model`,
        in the order of ``beam_models``. Row ``i`` of each array over the
        frequency belongs to channel ``i``, and ``frequency`` holds the channels. An
        analytic model has neither: it holds for every frequency.
    """
    if beyond_valid_radius not in BEYOND_VALID_RADIUS:
        raise ValueError(
            f"beyond_valid_radius must be one of {BEYOND_VALID_RADIUS}, "
            f"got {beyond_valid_radius!r}."
        )
    packed_models = [
        pack_aperture_model(model, frequency, frequency_interpolation)
        if beam_model_kind(model) == "zernike_polynomial_coefficients"
        else pack_symmetric_beam_model(model, frequency)
        for model in beam_models
    ]
    if beyond_valid_radius == "extrapolate":
        for packed_model in packed_models:
            if packed_model["kind"] == "aperture":
                packed_model["max_rad_1GHz"] = np.inf
    return packed_models


def beam_without_end(packed_model: dict) -> dict:
    """A packed beam model that goes on beyond its end, for a beam without a step there.

    It goes on until its power, the mean over the directions around the pointing, has a
    minimum in one of the channels, at most by two wavelengths / diameter. Farther out it
    would have sidelobes that the antenna does not have, and their voltage is negative. A
    model that ends in a rising sidelobe keeps its end: the step there is small.

    Parameters
    ----------
    packed_model : dict
        One element of :func:`pack_beam_models`.

    Returns
    -------
    dict
        The model with another ``max_rad_1GHz``, or the same if it has no end. Within its
        own radius the response is the same, apart from the steps of a sampled beam (CASA's
        Airy disk, or a polynomial with ``n_sample``): they get longer by the same factor
        as the radius.
    """
    end = packed_model["max_rad_1GHz"]
    if np.isinf(end):
        return packed_model
    farthest = end + 2.0 * SPEED_OF_LIGHT / 1e9 / aperture_diameters(packed_model)[1]
    longer = {**packed_model, "max_rad_1GHz": farthest}
    # The beam of an analytic model has the same shape at every frequency.
    frequency = packed_model.get("frequency", np.array([1e9]))
    in_ghz = frequency / 1e9
    radius = np.linspace(end / in_ghz.max(), farthest / in_ghz.min(), 101)
    elevation = np.mean(packed_model.get("elevation", 0.0))
    jones = sample_jones_on_rings(longer, radius, frequency, elevation)
    power = np.sum(np.abs(jones) ** 2, axis=-1).mean(axis=1)  # [n_radius, n_frequency]
    at_1ghz = radius[:-1, None] * in_ghz
    grows = (np.diff(power, axis=0) > 0.0) & (at_1ghz >= end)
    longer["max_rad_1GHz"] = float(np.min(at_1ghz, initial=farthest, where=grows))
    return longer


def packed_model_at_channels(packed_model: dict, channels: Sequence[int]) -> dict:
    """The values of a packed beam model at some of its channels.

    Parameters
    ----------
    packed_model : dict
        One element of :func:`pack_beam_models`.
    channels : sequence of int

    Returns
    -------
    dict
        A packed beam model with these channels, in their order.
    """
    channels = np.asarray(channels)
    selected = dict(packed_model)
    if "frequency" in packed_model:
        selected["frequency"] = packed_model["frequency"][channels]
    if packed_model["kind"] == "aperture":
        for name in ("coefficients", "radius", "axis_ratio"):
            selected[name] = packed_model[name][:, channels]
    elif packed_model["kind"] == "polynomial":
        selected["coefficients"] = packed_model["coefficients"][channels]
    return selected


def join_packed_models(packed_models: Sequence[dict], frequency: np.ndarray) -> dict:
    """One packed beam model for several channels, from its values at one channel each.

    Parameters
    ----------
    packed_models : sequence of dict
        From :func:`packed_model_at_channels`, all of the same beam model.
    frequency : np.ndarray, [n_frequency], Hz
        The channels that take these values, in the same order. They can be others than
        those of ``packed_models``.

    Returns
    -------
    dict
        A packed beam model for the channels ``frequency``.
    """
    joined = dict(packed_models[0])
    if "frequency" in joined:
        joined["frequency"] = np.asarray(frequency, dtype=np.float64)
    # In an aperture model the first axis is that of the elevations.
    channel_axis = 1 if joined["kind"] == "aperture" else 0
    for name in {"coefficients", "radius", "axis_ratio"} & joined.keys():
        joined[name] = np.concatenate(
            [model[name] for model in packed_models], axis=channel_axis
        )
    return joined


def beam_at_frequencies(packed_model: dict, frequency: np.ndarray) -> dict:
    """A packed beam model at other frequencies than those that it was packed for.

    Parameters
    ----------
    packed_model : dict
        One element of :func:`pack_beam_models`.
    frequency : np.ndarray, [n_frequency], Hz
        Between the channels of ``packed_model``.

    Returns
    -------
    dict
        An aperture model is interpolated linearly between its channels
        (:func:`~astroviper.processing_functions.antenna_beams.aperture_models.aperture_model_at_frequencies`),
        a beam polynomial takes the coefficients of the nearest channel, and an analytic
        model holds for every frequency.
    """
    frequency = np.atleast_1d(np.asarray(frequency, dtype=np.float64))
    if packed_model["kind"] == "aperture":
        return aperture_model_at_frequencies(packed_model, frequency)
    if packed_model["kind"] == "polynomial":
        nearest = nearest_frequency_index(frequency, packed_model["frequency"])
        return join_packed_models(
            [packed_model_at_channels(packed_model, nearest)], frequency
        )
    return packed_model


def aperture_diameters(
    packed_model: dict, at_all_frequencies: bool = False
) -> tuple[float, float]:
    """The smallest and the largest diameter of the aperture of an antenna.

    Parameters
    ----------
    packed_model : dict
        One element of :func:`pack_beam_models`.
    at_all_frequencies : bool, optional
        True: over all frequencies of the beam model, the same numbers whatever channels
        it was packed for. False (default): over these channels.

    Returns
    -------
    tuple of float, m
        Over the elevations and directions of an aperture model, too.
    """
    if packed_model["kind"] != "aperture":
        return packed_model["dish_diameter"], packed_model["dish_diameter"]
    if at_all_frequencies:
        return packed_model["diameters"]
    return ellipse_diameters(packed_model["radius"], packed_model["axis_ratio"])


def sample_jones(
    packed_model: dict, lm: np.ndarray, frequency: np.ndarray, elevation: np.ndarray
) -> np.ndarray:
    """Jones matrix of a packed beam model in the basis of the receptors.

    Analytic models and beam polynomials have the voltage pattern of
    :func:`~astroviper.processing_functions.antenna_beams.symmetric_beams.symmetric_beam_response`
    on the diagonal.

    Parameters
    ----------
    packed_model : dict
        One element of :func:`pack_beam_models`, for the same channels.
    lm : np.ndarray, [n, 2]
        Direction cosines from the direction in which the antenna points,
        towards increasing azimuth and increasing elevation.
    frequency : np.ndarray, [n_frequency], Hz
        That of the size of the beam at each channel. The coefficients are those of the channel,
        also if this is another frequency than the one for which the model was packed.
    elevation : np.ndarray, [n] or a scalar, rad
        Elevation of the antenna, for an aperture model that depends on it.

    Returns
    -------
    np.ndarray, [n, n_frequency, 4] complex128
        ``[J_pp, J_pq, J_qp, J_qq]``; zero beyond ``max_rad_1GHz / (frequency / 1 GHz)``.
    """
    lm = np.atleast_2d(np.asarray(lm, dtype=np.float64))
    frequency = np.atleast_1d(np.asarray(frequency, dtype=np.float64))
    l, m = lm[:, 0, None], lm[:, 1, None]  # noqa: E741
    if packed_model["kind"] == "aperture":
        jones = aperture_model_response(packed_model, lm, frequency, elevation)
    else:
        of_channels = packed_model
        if packed_model["kind"] == "polynomial":  # else it takes the row of the nearest
            of_channels = {**packed_model, "frequency": frequency}
        jones = np.zeros((lm.shape[0], frequency.size, 4), dtype=np.complex128)
        jones[..., 0] = symmetric_beam_response(of_channels, l, m, frequency)
        jones[..., 3] = jones[..., 0]
    jones[outside_beam_cut(packed_model, l, m, frequency)] = 0.0
    return jones


def sample_jones_on_rings(
    packed_model: dict, radius: np.ndarray, frequency: np.ndarray, elevation: float
) -> np.ndarray:
    """Jones matrices of a packed beam model in eight directions around its axis.

    Parameters
    ----------
    packed_model : dict
        One element of :func:`pack_beam_models`, for the same ``frequency``.
    radius : np.ndarray, [n_radius]
        Distances from the direction in which the antenna points (sine of the angle).
    frequency : np.ndarray, [n_frequency], Hz
    elevation : float, rad

    Returns
    -------
    np.ndarray, [n_radius, 8, n_frequency, 4] complex128
        As from :func:`sample_jones`.
    """
    azimuth = np.pi / 4.0 * np.arange(8)
    lm = radius[:, None, None] * np.stack([np.cos(azimuth), np.sin(azimuth)], axis=-1)
    jones = sample_jones_cpp(packed_model, lm.reshape(-1, 2), frequency, elevation)
    return jones.reshape(len(radius), len(azimuth), *jones.shape[1:])


def receptor_rotation(
    angle: np.ndarray, polarization_basis: tuple[str, str]
) -> np.ndarray:
    """Jones matrix of receptors that are turned on the sky.

    Parameters
    ----------
    angle : np.ndarray, rad
        Position angle, from north through east, of receptor X, or of the
        reference direction of the receptors R and L.
    polarization_basis : {("R", "L"), ("X", "Y")}

    Returns
    -------
    np.ndarray, [*angle.shape, 2, 2] complex128
        From the polarization in the basis of receptors at angle 0 to that of
        the receptors at ``angle``.
    """
    angle = np.asarray(angle, dtype=np.float64)
    matrix = np.zeros(angle.shape + (2, 2), dtype=np.complex128)
    if polarization_basis == ("X", "Y"):
        matrix[..., 0, 0] = matrix[..., 1, 1] = np.cos(angle)
        matrix[..., 0, 1] = np.sin(angle)
        matrix[..., 1, 0] = -matrix[..., 0, 1]
    elif polarization_basis == ("R", "L"):
        matrix[..., 0, 0] = np.exp(-1j * angle)
        matrix[..., 1, 1] = np.exp(1j * angle)
    else:
        raise ValueError(
            "polarization_basis must be ('R', 'L') or ('X', 'Y'), got "
            f"{polarization_basis!r}."
        )
    return matrix


def apply_mueller(
    jones_1: np.ndarray,
    jones_2: np.ndarray,
    flux: np.ndarray,
    mueller_selection: np.ndarray,
) -> np.ndarray:
    """Apply the Mueller matrix of two Jones matrices to fluxes in four correlations.

    Parameters
    ----------
    jones_1, jones_2 : np.ndarray, [..., 4] complex
        Jones matrices of the two antennas of a baseline (broadcastable).
    flux : np.ndarray, [..., 4]
        Flux in the instrumental correlations (broadcastable).
    mueller_selection : np.ndarray of int
        Mueller elements to apply; the others are zero. All 16 give
        ``J1 F J2^H`` with ``F`` the flux as a 2x2 matrix.

    Returns
    -------
    np.ndarray, [..., 4] complex
        ``M @ flux`` for the selected elements.
    """
    jones_1 = np.asarray(jones_1)
    jones_2 = np.asarray(jones_2)
    flux = np.asarray(flux)
    shape = np.broadcast(jones_1[..., 0], jones_2[..., 0], flux[..., 0]).shape
    out = np.zeros(shape + (4,), dtype=np.complex128)
    for f in np.asarray(mueller_selection, dtype=np.int64):
        a, b = MAP_MUELLER_TO_JONES[f]
        row, col = divmod(int(f), 4)
        out[..., row] += jones_1[..., a] * np.conj(jones_2[..., b]) * flux[..., col]
    return out


def make_jones_beam(
    beam_model: dict | xr.Dataset,
    frequency: np.ndarray,
    l: np.ndarray,  # noqa: E741
    m: np.ndarray,
    polarization: Sequence[str],
    parallactic_angle: np.ndarray = 0.0,
    antenna_receptor_angle: float = 0.0,
    elevation: float | None = None,
    frequency_interpolation: str = "linear",
    beyond_valid_radius: str = "zero",
    processing_function_threads: int = 1,
    implementation: str = "cpp",
) -> xr.Dataset:
    """Image of the Jones matrix of an antenna with an altitude azimuth mount.

    The matrix is the one that
    :func:`~astroviper.processing_functions.visibility_prediction.point_source_visibilities.add_point_source_visibilities`
    applies for an antenna that points at the centre of the image: from the
    polarization of the sky to data that are corrected for the parallactic angle.
    The polarization axes of the sky are north and east at the centre of the
    image, carried along great circles; those of that function are north and
    east at the source, which differ by
    :func:`~astroviper.processing_functions.coordinates.coordinate_transforms.meridian_convergence`.

    Parameters
    ----------
    beam_model : dict or xr.Dataset
        See :mod:`~astroviper.processing_functions.antenna_beams.beam_models`.
    frequency : np.ndarray, [n_frequency], Hz
    l, m : np.ndarray, [n_l] and [n_m]
        Direction cosines of the pixels, towards east and north.
    polarization : sequence of str
        Elements of the matrix in the result, from ``RR, RL, LR, LL`` or
        ``XX, XY, YX, YY``.
    parallactic_angle : np.ndarray, [n_parallactic_angle] or a scalar, rad
    antenna_receptor_angle : float, rad
        As for :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`.
    elevation : float, rad, optional
        Needed for an aperture model that depends on the elevation.
    frequency_interpolation : {"linear", "nearest"}
    beyond_valid_radius : {"zero", "extrapolate"}
        For an aperture model, see :func:`pack_beam_models`.
    processing_function_threads : int
        Threads of the C++ kernel (the NumPy implementation does not use it).
    implementation : {"cpp", "numpy"}
        The C++ function of the visibility kernel or :func:`sample_jones`, with
        the same result to rounding.

    Returns
    -------
    xr.Dataset
        ``JONES[parallactic_angle, frequency, polarization, l, m]`` (complex128),
        zero beyond the valid radius of the model, if it is not extrapolated.
    """
    polarization = normalize_polarization(polarization)
    basis = polarization_basis(polarization)
    frequency = np.atleast_1d(np.asarray(frequency, dtype=np.float64))
    angles = np.atleast_1d(np.asarray(parallactic_angle, dtype=np.float64))
    l = np.asarray(l, dtype=np.float64)  # noqa: E741
    m = np.asarray(m, dtype=np.float64)
    packed_model = pack_beam_models(
        [beam_model], frequency, frequency_interpolation, beyond_valid_radius
    )[0]
    check_receptors(packed_model, basis)
    if elevation is None:
        if packed_model["kind"] == "aperture" and packed_model["elevation"].size > 1:
            raise ValueError("The aperture model depends on the elevation: give it.")
        elevation = np.pi / 2
    if not np.isfinite(elevation):
        raise ValueError(f"elevation must be finite, got {elevation}.")
    n_block = 1 + 64 * frequency.size * l.size * m.size // _IMAGE_BLOCK_BYTES
    if implementation == "cpp":
        from astroviper.processing_functions.antenna_beams.jones_beams_cpp import (
            sample_jones_cpp,
        )

        sample = functools.partial(
            sample_jones_cpp, processing_function_threads=processing_function_threads
        )
    elif implementation == "numpy":
        sample, n_block = sample_jones, l.size
    else:
        raise ValueError(
            f"implementation must be 'numpy' or 'cpp', got {implementation!r}."
        )

    planes = polarization_index(polarization)
    jones = np.empty(
        (angles.size, frequency.size, len(planes), l.size, m.size), dtype=np.complex128
    )
    for i_angle, angle in enumerate(angles):
        rotation = receptor_rotation(angle + antenna_receptor_angle, basis)
        # takes [J_pp, J_pq, J_qp, J_qq] to the elements of rotation^H J rotation
        turn = np.kron(rotation.conj(), rotation)[:, planes]
        for rows in np.array_split(np.arange(l.size), n_block):
            lm = np.stack(antenna_frame_coordinates(l[rows, None], m, angle), axis=-1)
            block = sample(packed_model, lm.reshape(-1, 2), frequency, elevation)
            block = np.einsum("...i,ij->...j", block, turn)
            jones[i_angle, :, :, rows] = block.reshape(
                rows.size, m.size, frequency.size, len(planes)
            ).transpose(0, 2, 3, 1)
    xds = xr.Dataset(
        {
            "JONES": (
                ("parallactic_angle", "frequency", "polarization", "l", "m"),
                jones,
            )
        },
        coords={
            "parallactic_angle": angles,
            "frequency": frequency,
            "polarization": np.asarray(polarization, dtype=str),
            "l": l,
            "m": m,
        },
        attrs={
            "antenna_receptor_angle": float(antenna_receptor_angle),
            "elevation": float(elevation),
        },
    )
    xds.parallactic_angle.attrs.update({"units": "rad"})
    xds.frequency.attrs.update({"units": "Hz", "type": "spectral_coord"})
    return xds


def beam_model_effects(packed_model: dict) -> list[str]:
    """What a beam model has besides a round beam that is the same for both receptors.

    Parameters
    ----------
    packed_model : dict
        One element of :func:`pack_beam_models`.

    Returns
    -------
    list of str
        - ``"squint"``: the beams of the two receptors are different,
        - ``"leakage"``: a receptor has a response to the polarization of the other one,
        - ``"rotation"``: the beam changes on the sky with the parallactic angle, because
          it is not round or has leakage.

        Coefficients below 1e-6 of the largest one do not count.
    """
    if packed_model["kind"] != "aperture":
        return []
    coefficients = packed_model["coefficients"]
    smallest = 1e-6 * np.abs(coefficients).max()

    def is_there(values):
        return np.abs(values).max(initial=0.0) > smallest

    squint = is_there(coefficients[..., 0] - coefficients[..., 3])
    leakage = is_there(coefficients[..., 1:3])
    is_round = not is_there(
        coefficients[:, :, packed_model["azimuthal_frequency"] != 0]
    ) and np.allclose(packed_model["axis_ratio"], 1.0, rtol=0.0, atol=1e-6)
    return [
        effect
        for effect, has_it in (
            ("squint", squint),
            ("leakage", leakage),
            ("rotation", leakage or not is_round),
        )
        if has_it
    ]


def check_receptors(packed_model: dict, polarization_basis: tuple[str, str]) -> None:
    """Refuse an aperture model with other receptors than the correlations of the data.

    Parameters
    ----------
    packed_model : dict
        One element of :func:`pack_beam_models`.
    polarization_basis : {("R", "L"), ("X", "Y")}

    Raises
    ------
    ValueError
    """
    receptors = packed_model.get("polarization_basis", polarization_basis)
    if receptors != polarization_basis:
        raise ValueError(
            f"The aperture model has the receptors {receptors}, and the correlations "
            f"are those of {polarization_basis}."
        )


def check_beam_model_map(
    beam_model_map: Sequence[int], n_beam_model: int, n_antenna: int
) -> np.ndarray:
    """The index of the beam model of every antenna, ``int64``.

    Raises
    ------
    ValueError
        If ``beam_model_map`` does not have an index ``0 .. n_beam_model - 1`` for
        each of the ``n_antenna`` antennas.
    """
    index = np.asarray(beam_model_map)
    if index.shape != (n_antenna,) or not np.isin(index, np.arange(n_beam_model)).all():
        raise ValueError(
            f"beam_model_map must have an index 0 .. {n_beam_model - 1} of a beam model "
            f"for each of the {n_antenna} antennas, got {beam_model_map}."
        )
    return index.astype(np.int64)


def make_mueller_matrix(
    jones_xds_1: xr.Dataset, jones_xds_2: xr.Dataset, mueller_selection: Sequence[int]
) -> xr.Dataset:
    """Images of the selected elements of the Mueller matrix ``J1 (x) conj(J2)``.

    Parameters
    ----------
    jones_xds_1, jones_xds_2 : xr.Dataset
        From :func:`make_jones_beam`, with the elements that the selection
        needs, on the same ``frequency``, ``l`` and ``m`` and with the
        parallactic angles of the two antennas in the same order.
    mueller_selection : sequence of int
        Row-wise flattened 4x4 element indices.

    Returns
    -------
    xr.Dataset
        ``MUELLER[parallactic_angle, frequency, mueller_element, l, m]``, with
        the elements of the Jones matrices ``polarization_1`` and
        ``polarization_2`` and the angles ``parallactic_angle_1`` and
        ``parallactic_angle_2`` as coordinates.

    Raises
    ------
    ValueError
        If the images do not hold the elements or are not on the same axes.
    """
    for axis in ("frequency", "l", "m"):
        if not np.array_equal(jones_xds_1[axis].values, jones_xds_2[axis].values):
            raise ValueError(f"The two Jones images differ in {axis!r}.")
    if jones_xds_1.sizes["parallactic_angle"] != jones_xds_2.sizes["parallactic_angle"]:
        raise ValueError("The two Jones images differ in the number of angles.")
    selection = mueller_elements(mueller_selection)
    element_1, element_2 = MAP_MUELLER_TO_JONES[selection].T

    def planes(jones_xds, elements):
        available = polarization_index(jones_xds.polarization.values).tolist()
        missing = sorted(set(elements.tolist()) - set(available))
        if missing:
            raise ValueError(
                f"Mueller elements {selection.tolist()} need the elements {missing} of "
                f"the Jones matrix, and the images hold {available}."
            )
        return [available.index(e) for e in elements]

    planes_1 = planes(jones_xds_1, element_1)
    planes_2 = planes(jones_xds_2, element_2)
    jones_1, jones_2 = jones_xds_1.JONES.values, jones_xds_2.JONES.values
    n_angle, n_frequency, _, n_l, n_m = jones_1.shape
    mueller = np.empty((n_angle, n_frequency, selection.size, n_l, n_m), np.complex128)
    for i, (plane_1, plane_2) in enumerate(zip(planes_1, planes_2, strict=True)):
        np.conj(jones_2[:, :, plane_2], out=mueller[:, :, i])
        mueller[:, :, i] *= jones_1[:, :, plane_1]
    return xr.Dataset(
        {
            "MUELLER": (
                ("parallactic_angle", "frequency", "mueller_element", "l", "m"),
                mueller,
            )
        },
        coords={
            "parallactic_angle_1": (
                "parallactic_angle",
                jones_xds_1.parallactic_angle.values,
            ),
            "parallactic_angle_2": (
                "parallactic_angle",
                jones_xds_2.parallactic_angle.values,
            ),
            "frequency": jones_xds_1.frequency.values,
            "mueller_element": selection,
            "polarization_1": (
                "mueller_element",
                jones_xds_1.polarization.values[planes_1],
            ),
            "polarization_2": (
                "mueller_element",
                jones_xds_2.polarization.values[planes_2],
            ),
            "l": jones_xds_1.l.values,
            "m": jones_xds_1.m.values,
        },
    )
