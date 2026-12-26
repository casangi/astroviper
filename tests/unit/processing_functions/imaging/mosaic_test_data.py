"""A small mosaic, as datasets for the imager and as vectors for the exact interferometer.

The array has two types of antenna with squint and leakage, whose beams are about 1 degree
wide. Each antenna has its own pointing error, its own parallactic angles and, by its type,
its own receptor angle.
"""

from types import SimpleNamespace

import numpy as np
import xarray as xr

from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.coordinates.observation_geometry import (
    apparent_uvw_scale,
)
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    make_antenna_response,
)
from astroviper.processing_functions.visibility_prediction.data_effects import (
    measurement_effects,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

STOKES = ["I", "Q", "U", "V"]
CORRELATIONS = {
    "circular": ["RR", "RL", "LR", "LL"],
    "linear": ["XX", "XY", "YX", "YY"],
}
TO_CORRELATIONS = {
    "circular": np.array([[1, 0, 0, 1], [0, 1, 1j, 0], [0, 1, -1j, 0], [1, 0, 0, -1]]),
    "linear": np.array([[1, 1, 0, 0], [0, 0, 1, 1j], [0, 0, 1, -1j], [1, -1, 0, 0]]),
}
DIMS = ("time", "baseline_id", "frequency", "polarization")


def to_ra_dec(direction):
    """Right ascension and declination of unit vectors ``[..., 3]``."""
    x, y, z = np.moveaxis(np.asarray(direction), -1, 0)
    return np.stack([np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))], axis=-1)


def direction_at(center_ra_dec, lm):
    """Unit vector ``[3]`` of the direction cosines ``lm`` (east, north) at a direction."""
    center = exact.unit_vector(center_ra_dec)
    north, east = exact.north_and_east(center)
    l, m = lm  # noqa: E741
    return l * east + m * north + np.sqrt(1.0 - l**2 - m**2) * center


def make_mosaic(
    basis,
    tangent_point,
    phase_center_lm,
    beam_model_map=(0, 1, 1, 0),
    n_time=3,
    frequency=(1.1e9,),
    order=(0, 1, 2, 3),
    pointing_error=3e-4,
    baseline_length=90.0,
    models=None,
    zenith_step=0.02,
    velocity=None,
    seed=1,
):
    """An MSv4 with ``n_time`` integrations of each phase centre, in turn over the sky.

    Returns the MSv4 (``ms_xdt``, data group ``corrected``), its antenna response and
    ``truth``, the arguments of the exact interferometer for the same antennas. All
    correlations of a sample have the same weight. ``order`` are the correlations of the
    data. The errors of the pointings are in rad. ``baseline_length`` is the largest
    coordinate of a baseline in m, or that of ``u``, ``v`` and ``w``. The zeniths of two
    antennas that follow each other have a distance of ``zenith_step`` rad. With a
    ``velocity`` ``[3]``, in units of that of light, the array moves, and the data have what
    the effect "aberration" gives them.
    """
    rng = np.random.default_rng(seed)
    models = models or [aperture_model(1), aperture_model(2, elevation=(0.5, 0.9, 1.3))]
    beam_model_map = np.array(beam_model_map)
    n_antenna, n_center = len(beam_model_map), len(phase_center_lm)
    # Each phase centre is observed at n_time hour angles.
    center = np.tile(np.arange(n_center), n_time)
    phase_center = to_ra_dec(
        [direction_at(tangent_point, phase_center_lm[i]) for i in center]
    )
    error = rng.uniform(-1.0, 1.0, (center.size, n_antenna, 2)) * pointing_error
    pointing = to_ra_dec(
        [
            [direction_at(p, e) for e in of_time]
            for p, of_time in zip(phase_center, error, strict=True)
        ]
    )
    hour_angle = np.linspace(-0.6, 0.6, center.size)[:, None]
    hour_angle = hour_angle + zenith_step * np.arange(n_antenna)
    zenith = exact.unit_vector(
        np.stack([tangent_point[0] + hour_angle, np.full(hour_angle.shape, 0.6)], -1)
    )
    receptor_angle = np.array([0.7, -1.2, 0.3])[beam_model_map]
    antenna1, antenna2 = np.triu_indices(n_antenna, 1)
    labels = [CORRELATIONS[basis][i] for i in order]
    shape = (center.size, antenna1.size, len(frequency), len(order))
    uvw = rng.uniform(-1.0, 1.0, (*shape[:2], 3)) * baseline_length
    weight = np.repeat(rng.uniform(1.0, 2.0, (*shape[:3], 1)), len(order), axis=-1)
    weight_imaging = weight * rng.uniform(0.5, 3.0, (*shape[:3], 1))
    antenna_name = np.array([f"ea{i:02d}" for i in range(n_antenna)])
    roles = {
        "correlated_data": "VISIBILITY",
        "weight": "WEIGHT",
        "weight_imaging": "WEIGHT_IMAGING",
        "flag": "FLAG",
        "uvw": "UVW",
    }
    ms_xdt = xr.DataTree(
        xr.Dataset(
            {
                "VISIBILITY": (DIMS, np.zeros(shape, complex)),
                "WEIGHT": (DIMS, weight),
                "WEIGHT_IMAGING": (DIMS, weight_imaging),
                "FLAG": (DIMS, np.zeros(shape, bool)),
                "UVW": (("time", "baseline_id", "uvw_label"), uvw),
            },
            coords={
                "time": np.arange(center.size, dtype=float),
                "frequency": np.array(frequency),
                "polarization": labels,
                "baseline_antenna1_name": ("baseline_id", antenna_name[antenna1]),
                "baseline_antenna2_name": ("baseline_id", antenna_name[antenna2]),
            },
            attrs={"data_groups": {"corrected": roles}},
        )
    )
    ms_xdt["antenna_xds"] = xr.DataTree(
        xr.Dataset(coords={"antenna_name": antenna_name})
    )
    ms_xdt["observation_geometry_xds"] = xr.DataTree(
        xr.Dataset(
            {
                "PHASE_CENTER_RA_DEC": (("time", "sky_dir_label"), phase_center),
                "POINTING_RA_DEC": (
                    ("time", "antenna_name", "sky_dir_label"),
                    pointing,
                ),
                "ZENITH_DIRECTION": (
                    ("time", "antenna_name", "cartesian_pos_label"),
                    zenith,
                ),
                "ANTENNA_RECEPTOR_ANGLE": ("antenna_name", receptor_angle),
                "BEAM_MODEL_MAP": ("antenna_name", beam_model_map),
            },
            attrs={
                "frame": "icrs",
                "pointing": "pointing_table",
                "parallactic_angle_site": "antenna",
            },
        )
    )
    if velocity is not None:
        velocity = np.tile(velocity, (center.size, 1))
        scale = apparent_uvw_scale(velocity, phase_center)
        ms_xdt["UVW"] = ms_xdt.UVW * xr.Variable(("time", "uvw_label"), scale)
        geometry_xdt = ms_xdt["observation_geometry_xds"]
        geometry_xdt["ARRAY_VELOCITY"] = xr.Variable(
            ("time", "cartesian_pos_label"), velocity
        )
        geometry_xdt["FREQUENCY_FACTOR"] = xr.Variable("time", np.ones(center.size))
    response = make_antenna_response(
        labels,
        phase_center,
        pointing,
        zenith,
        beam_model_map,
        pack_beam_models(
            [as_dataset(model, CORRELATIONS[basis]) for model in models], frequency
        ),
        np.arange(16),
        receptor_angle,
        measurement_effects(ms_xdt["observation_geometry_xds"]),
    )
    truth = {
        "uvw": uvw,
        "antenna1": antenna1,
        "antenna2": antenna2,
        "frequency": np.array(frequency),
        "circular": basis == "circular",
        "phase_center_ra_dec": phase_center,
        "pointing_ra_dec": pointing,
        "zenith": zenith,
        "receptor_angle": receptor_angle,
        "models": models,
        "beam_model_map": beam_model_map,
        "velocity": velocity,
    }
    return SimpleNamespace(
        ms_xdt=ms_xdt,
        response=response,
        truth=truth,
        order=list(order),
        to_correlations=TO_CORRELATIONS[basis],
    )


def axis_m_to_north(tangent_point, direction):
    """Angle from north to the axis ``m`` of an image, carried from its tangent point to a
    direction, through east."""
    start = exact.unit_vector(tangent_point)
    axis = exact.carried(exact.north_and_east(start)[0], start, direction)
    north, east = exact.north_and_east(direction)
    return np.arctan2(axis @ east, axis @ north)


def exact_responses(mosaic, tangent_point, lm, elements=tuple(range(16))):
    """``[n_time, n_baseline, n_frequency, n_correlation, 4, n_direction]`` data of sources
    with 1 Jy in one Stokes parameter, with Q and U relative to the axis ``m`` of an image.

    ``lm`` ``[n_direction, 2]`` are the direction cosines of the sources at the tangent
    point, and ``elements`` the elements of the Mueller matrix that the antennas have.
    """
    has_element = np.isin(np.arange(16), elements).reshape(4, 4)
    responses = []
    for direction in [direction_at(tangent_point, of_source) for of_source in lm]:
        terms = exact.mueller_terms(
            flux=np.ones((1, 4)),
            source_ra_dec=to_ra_dec([direction]),
            **mosaic.truth,
        )
        angle = 2.0 * axis_m_to_north(tangent_point, direction)
        to_north = np.eye(4)
        to_north[1:3, 1:3] = [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
        response = (terms * has_element) @ mosaic.to_correlations @ to_north
        responses.append(response[..., mosaic.order, :])
    return np.stack(responses, axis=-1)


def exact_visibilities(mosaic, directions, stokes):
    """``[n_time, n_baseline, n_frequency, n_correlation]`` data of point sources at the
    unit vectors ``directions``. ``stokes`` is ``[n_source, 4]``, Jy, for north at each."""
    visibility = exact.mueller_terms(
        flux=np.asarray(stokes) @ mosaic.to_correlations.T,
        source_ra_dec=to_ra_dec(directions),
        **mosaic.truth,
    ).sum(axis=-1)
    return visibility[..., mosaic.order]


def make_image(
    tangent_point,
    n_l,
    n_m,
    cell,
    frequency=(1.1e9,),
    polarization=STOKES,
    center=(0.0, 0.0),
):
    """An image without data. ``l`` falls along its axis; ``center`` is ``(l, m)`` of the
    pixel ``(n_l // 2, n_m // 2)``."""
    reference = {
        "data": list(tangent_point),
        "attrs": {"frame": "icrs", "units": "rad"},
    }
    return xr.Dataset(
        coords={
            "time": [0.0],
            "frequency": np.array(frequency),
            "polarization": list(polarization),
            "l": center[0] - (np.arange(n_l) - n_l // 2) * cell,
            "m": center[1] + (np.arange(n_m) - n_m // 2) * cell,
        },
        attrs={
            "data_groups": {"residual": {}},
            "coordinate_system_info": {"reference_direction": reference},
        },
    )
