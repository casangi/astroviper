"""The beam model of each antenna, and checks of the models against the data of a run.

:func:`beam_model_of_antennas` finds the model of each antenna. The checks refuse
what cannot be calculated, before an application writes anything, and log a warning
where a model is used outside of the range for which it was made.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import xarray as xr

from astroviper.processing_functions.antenna_beams.jones_beams import (
    check_beam_model_map,
    check_receptors,
    pack_beam_models,
)
from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    calculate_elevations,
    calculate_zenith_directions,
)
from astroviper.utils.polarization_labels import polarization_basis


def beam_model_of_antennas(
    beam_model_map: Sequence[int] | Mapping[str, int] | None,
    antenna_name: Sequence[str],
    n_beam_model: int,
) -> np.ndarray:
    """The number of the beam model of each antenna.

    Parameters
    ----------
    beam_model_map : sequence of int, [n_antenna], or dict, or None
        The numbers in the order of ``antenna_name``, or ``{antenna name: number}``.
        A dict may also have other antennas, so that one dict serves Measurement
        Sets with different antennas. ``None``: all antennas have the only model.
    antenna_name : sequence of str, [n_antenna]
    n_beam_model : int
        Number of beam models.

    Returns
    -------
    np.ndarray, [n_antenna] int64

    Raises
    ------
    ValueError
        For antennas without a number or with one that is not
        ``0 .. n_beam_model - 1``, and for ``None`` if there is not one model.
    """
    names = np.asarray(antenna_name, dtype=str).tolist()
    if beam_model_map is None:
        if n_beam_model != 1:
            raise ValueError(
                f"There are {n_beam_model} beam models: beam_model_map must tell which "
                "one each antenna has."
            )
        beam_model_map = [0] * len(names)
    elif isinstance(beam_model_map, Mapping):
        missing = [name for name in names if name not in beam_model_map]
        if missing:
            raise ValueError(
                f"beam_model_map has no beam model for the antennas {missing}."
            )
        beam_model_map = [beam_model_map[name] for name in names]
    if np.shape(beam_model_map) == (len(names),):
        unknown = {
            name: number
            for name, number in zip(names, beam_model_map, strict=True)
            if number not in range(n_beam_model)
        }
        if unknown:
            raise ValueError(
                f"beam_model_map must have the numbers 0 .. {n_beam_model - 1} of beam "
                f"models, got {unknown}."
            )
    return check_beam_model_map(beam_model_map, n_beam_model, len(names))


def check_beam_models(
    beam_models: Sequence[dict | xr.Dataset],
    beam_model_map: np.ndarray,
    beam_params: dict,
    frequency: np.ndarray,
    polarization: Sequence[str],
    antenna_name: np.ndarray,
) -> list[dict]:
    """Refuse beam models that the visibility kernels cannot use.

    Logs the antennas of each aperture model, which may describe only some of a
    telescope, and warns of channels outside its frequencies.

    Parameters
    ----------
    beam_models : sequence of dict or xr.Dataset
        The models in memory
        (:func:`~astroviper.utils.io.antenna_response_model.load_beam_models`).
    beam_model_map : np.ndarray, [n_antenna] int
        Index into ``beam_models`` for each antenna.
    beam_params : dict
        From :func:`~astroviper.processing_functions.antenna_beams.jones_beams.resolve_beam_params`.
    frequency : np.ndarray, [n_frequency], Hz
    polarization : sequence of str
        Correlations of the data.
    antenna_name : np.ndarray, [n_antenna] str

    Returns
    -------
    list of dict
        The packed models at the first and the last channel, for :func:`check_mounts`
        and :func:`check_elevations`. Each has its own valid radius
        (``max_rad_1GHz``), also if ``beam_params`` extrapolates the beam.

    Raises
    ------
    ValueError
    """
    import toolviper.utils.logger as logger

    ends = np.asarray(frequency)[[0, -1]]
    packed_models = pack_beam_models(
        beam_models, ends, beam_params["frequency_interpolation"]
    )
    for i_model in np.unique(beam_model_map):
        packed_model = packed_models[i_model]
        check_receptors(packed_model, polarization_basis(polarization))
        if packed_model["kind"] != "aperture":
            continue
        attrs = beam_models[i_model].attrs
        described = " ".join(
            str(attrs[key])
            for key in ("telescope_name", "antenna_type")
            if key in attrs
        )
        logger.info(
            f"Beam model {i_model} describes the antennas "
            f"{described or '(not said)'}; it is used for "
            f"{', '.join(antenna_name[beam_model_map == i_model])}."
        )
        first, last = packed_model["frequency_range"]
        if ends.min() < first or ends.max() > last:
            logger.warning(
                f"Beam model {i_model} is for {first / 1e9:.6g} to {last / 1e9:.6g} GHz "
                f"and the channels span {ends.min() / 1e9:.6g} to {ends.max() / 1e9:.6g} "
                "GHz: outside it is taken at the nearest end, with the wavelength of the "
                "channel."
            )
    return packed_models


def check_mounts(
    mount: np.ndarray,
    pointing_ra_dec: np.ndarray | None,
    packed_beam_models: list[dict],
    beam_model_map: np.ndarray,
) -> None:
    """Refuse antennas whose orientation on the sky is needed but not known.

    An aperture model is given in the axes of an altitude azimuth mount. The
    receptors have the orientation for which the data are corrected at the phase
    centre; how it differs where an antenna points depends on the mount.

    Parameters
    ----------
    mount : np.ndarray, [n_antenna] str
        ``antenna_xds.mount``.
    pointing_ra_dec : np.ndarray or None
        ``None`` if every antenna points at the phase centre. The values are not
        used.
    packed_beam_models : list of dict
        From :func:`check_beam_models`.
    beam_model_map : np.ndarray, [n_antenna] int

    Raises
    ------
    ValueError
    """
    is_aperture = np.array(
        [model["kind"] == "aperture" for model in packed_beam_models]
    )
    of_aperture_models = mount[is_aperture[beam_model_map]]
    of_own_pointing = mount if pointing_ra_dec is not None else mount[:0]
    for what, mounts, known in [
        ("An aperture model", of_aperture_models, ["ALT-AZ"]),
        ("pointing_ra_dec", of_own_pointing, ["ALT-AZ", "EQUATORIAL"]),
    ]:
        unknown = sorted(set(mounts.tolist()) - set(known))
        if unknown:
            raise ValueError(
                f"{what} needs antennas with the mount {' or '.join(known)} "
                f"(antenna_xds.mount), got {unknown}."
            )


def check_elevations(
    time: np.ndarray,
    horizon_position: np.ndarray,
    pointing_ra_dec: np.ndarray,
    direction_frame: str,
    packed_beam_models: list[dict],
    beam_model_map: np.ndarray,
) -> None:
    """Warn of antennas below the horizon and outside the elevations of their beam model.

    Parameters
    ----------
    time : np.ndarray, [n_time]
        UTC (ISO strings or unix seconds).
    horizon_position : np.ndarray, [n_antenna, 3], m
        Position over whose horizon the elevation of each antenna counts, from
        :func:`~astroviper.processing_functions.coordinates.calculate_parallactic_angles.azimuth_axis_positions`
        without ``mount``: the axis of an equatorial mount is not its vertical.
    pointing_ra_dec : np.ndarray, [n_time | 1, n_antenna | 1, 2], rad
        An antenna without a direction (NaN) does not count.
    direction_frame : {"icrs", "fk5"}
        Frame of ``pointing_ra_dec``.
    packed_beam_models : list of dict
        From :func:`check_beam_models`.
    beam_model_map : np.ndarray, [n_antenna] int
    """
    import toolviper.utils.logger as logger

    n_time = len(time)
    pointing_ra_dec = np.broadcast_to(
        pointing_ra_dec, (n_time, *pointing_ra_dec.shape[1:])
    )
    elevation = np.concatenate(
        [
            calculate_elevations(
                calculate_zenith_directions(
                    time[block], horizon_position, direction_frame
                ),
                pointing_ra_dec[block],
            )
            for block in (slice(i, i + 1000) for i in range(0, n_time, 1000))
        ]
    )
    elevation = np.degrees(elevation)
    if np.any(elevation < 0):
        logger.warning(
            f"{np.mean(elevation < 0):.1%} of the pointings (each antenna at each time) "
            "are below the horizon, the lowest at the elevation "
            f"{np.nanmin(elevation):.1f} deg."
            + (
                " The times, the positions of the antennas and the directions do not fit "
                "each other."
                if np.nanmax(elevation) < 0
                else ""
            )
        )
    for i_model in np.unique(beam_model_map):
        grid = np.degrees(packed_beam_models[i_model].get("elevation", [0.0]))
        of_model = elevation[:, beam_model_map == i_model]
        if grid.size > 1 and np.any((of_model < grid[0]) | (of_model > grid[-1])):
            logger.warning(
                f"Beam model {i_model} is for elevations of {grid[0]:.1f} to "
                f"{grid[-1]:.1f} deg and its antennas have {np.nanmin(of_model):.1f} to "
                f"{np.nanmax(of_model):.1f} deg: outside it is taken at the nearest end."
            )
