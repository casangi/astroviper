"""A small field in the visibilities of the exact interferometer, for the imager with beam models.

Nine antennas of two types, with squint and leakage, look at four sources at centres of
pixels, three of them polarized. Each antenna has its own pointing error, receptor angle
and zenith, and the parallactic angles change by tens of degrees. The beams were measured
to 5 arcmin from the centre only, inside of three of the sources.
"""

from __future__ import annotations

from functools import cache

import astropy.units as u
import numpy as np
import xarray as xr
import zarr
from astropy.coordinates import EarthLocation, get_body_barycentric_posvel
from astropy.time import Time
from scipy.interpolate import RectBivariateSpline
from xradio.image import make_empty_sky_image

from astroviper.processing_functions.antenna_beams.aperture_models import (
    make_aperture_model_xds,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
    calculate_observation_geometry,
)
from astroviper.processing_functions.imaging.image_cube_single_field import (
    image_cube_single_field,
)
from astroviper.processing_functions.imaging.imager_registry import IMAGERS
from astroviper.processing_functions.simulation.calculate_uvw import (
    calculate_antenna_uvw,
)
from astroviper.processing_functions.simulation.measurement_set_layout import (
    make_empty_visibility_xds,
    make_field_and_source_xds,
    make_frequency_coordinate,
    make_pointing_xds,
    make_time_coordinate,
)
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    PointSources,
    has_point_source_list,
    make_point_source_list,
    set_point_sources_of_channel,
)
from astroviper.utils.io.measurement_set_v4 import (
    create_empty_measurement_set_v4_on_disk,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
)

ARCMIN = np.pi / 180 / 60
CELL = ARCMIN / 3
IMAGE_SIZE = [48, 64]
FREQUENCY = 3.0e9
CENTER = (1.0, 0.2)  # rad
CORRELATIONS = {
    "circular": ["RR", "RL", "LR", "LL"],
    "linear": ["XX", "XY", "YX", "YY"],
}
TO_CORRELATIONS = {
    "circular": np.array([[1, 0, 0, 1], [0, 1, 1j, 0], [0, 1, -1j, 0], [1, 0, 0, -1]]),
    "linear": np.array([[1, 1, 0, 0], [0, 0, 1, 1j], [0, 0, 1, -1j], [1, -1, 0, 0]]),
}
# Pixel along l and m, and Stokes I, Q, U, V in Jy, with Q and U relative to north.
SOURCES = (
    ((21, 38), (1.0, 0.1, -0.06, 0.02)),
    ((31, 15), (0.5, -0.04, 0.1, -0.03)),
    ((9, 26), (0.4, 0.0, 0.0, 0.0)),
    ((40, 45), (0.3, 0.05, 0.02, 0.04)),
)
DIMS = ("time", "baseline_id", "frequency", "polarization")
# The stored field is high above the VLA at the time of the data. Its first source has
# this spectrum over the channels of the image; the others have a flat one.
VLA_CENTER = (4.9, 0.3)  # rad
STORED_FREQUENCY = np.array([3.0e9, 3.1e9])
SPECTRUM = np.array([1.0, 1.5])
VLA_POSITION = [-1601185.4, -5041977.5, 3554875.9]  # ITRF, m


def beam_model(seed, end=np.inf, elevation=(0.4, 0.9, 1.5)):
    """Plain form of an aperture model of a 25 m antenna, for the exact interferometer.

    An antenna has no beam from ``end`` (rad) on, at :data:`FREQUENCY`.
    """
    model = aperture_model(seed, elevation)
    return {
        **model,
        "frequency": np.array([2.5e9, 3.1e9, 3.6e9]),
        "radius": model["radius"] * 12.5 / 7.0,
        "max_radius_1ghz": end * FREQUENCY / 1e9,
    }


BEAM_MODELS = [beam_model(1), beam_model(2)]
# A gridder with the Jones matrices of the antennas needs beams that do not change with the
# elevation.
FIXED_BEAM_MODELS = [beam_model(seed, elevation=(np.pi / 2,)) for seed in (1, 2)]
# Beams that are ten times as wide.
MODELS_OF_SMALL_DISHES = [
    {**model, "radius": 0.1 * model["radius"]} for model in BEAM_MODELS
]


def at_one_frequency_without_leakage(model):
    """A model of :func:`beam_model` as it is at 3.1 GHz, the nearest of its frequencies to
    :data:`FREQUENCY`, and without the response of a receptor to the other one."""
    of_frequency = {
        name: model[name][:, 1:2] for name in ("coefficients", "radius", "axis_ratio")
    }
    # Jones matrices are relative to the one on the axis, which term 0 gives.
    on_axis = of_frequency["coefficients"][..., [list(model["index"]).index(0)]]
    relative = np.einsum(
        "efab,efbcj->efacj",
        np.linalg.inv(on_axis[..., 0]),
        of_frequency["coefficients"],
    )
    of_frequency["coefficients"] = relative * np.eye(2)[..., None]
    return {**model, **of_frequency, "frequency": model["frequency"][1:2]}


def models_that_differ_much(factor):
    """:data:`FIXED_BEAM_MODELS` with higher terms that are ``factor`` times as large."""
    models = [
        {**model, "coefficients": np.array(model["coefficients"])}
        for model in FIXED_BEAM_MODELS
    ]
    for model in models:
        model["coefficients"][..., 1:] *= factor
    return models


# The parameters with which the imager uses :data:`BEAM_MODELS` as those models.
SIMPLER_BEAMS = {
    "frequency_interpolation": "nearest",
    "mueller_selection": [0, 5, 10, 15],
}


def beam_dataset(model, basis, valid_radius=5 * ARCMIN, dish_diameter=25.0):
    """The dataset of a model of :func:`beam_model`, as the imager takes it.

    ``valid_radius`` (rad) is that at :data:`FREQUENCY`.
    """
    # An axis with one elevation is left out.
    has_elevation = model["elevation"].size > 1
    rows = slice(None) if has_elevation else 0
    coefficients = model["coefficients"][rows]
    return make_aperture_model_xds(
        coefficients.reshape(*coefficients.shape[:-3], 4, coefficients.shape[-1]),
        model["frequency"],
        CORRELATIONS[basis],
        model["index"],
        model["radius"][rows],
        dish_diameter=dish_diameter,
        max_radius_1ghz=valid_radius * FREQUENCY / 1e9,
        telescope_name="synthetic",
        zernike_axis_ratio=model["axis_ratio"][rows],
        elevation=model["elevation"] if has_elevation else None,
    )


def velocity_of_the_vla(time):
    """``[n_time, 3]`` velocity of the VLA against the barycentre of the solar system from
    astropy, in units of the speed of light along the axes of ICRS. ``time`` in unix seconds,
    UTC."""
    obstime = Time(time, format="unix", scale="utc")
    _, earth = get_body_barycentric_posvel("earth", obstime)
    vla = EarthLocation.from_geocentric(*VLA_POSITION, unit=u.m)
    _, rotation = vla.get_gcrs_posvel(obstime)
    return (earth.xyz + rotation.xyz).to_value(u.m / u.s).T / exact.SPEED_OF_LIGHT


def pole_of_date(time):
    """``[3]`` unit vector of the axis of the Earth along the axes of ICRS at ``time`` (unix
    seconds). The precession moves it by 2004.19 arcsec in a century towards the right
    ascension 0; the nutation, up to 5e-5 rad, is left out."""
    centuries = (time - 946728000.0) / (
        36525 * 86400
    )  # since the noon of 2000 January 1
    angle = np.radians(2004.19 / 3600) * centuries
    return np.array([np.sin(angle), 0.0, np.cos(angle)])


def observe(
    basis="circular",
    beam_model_map=(0, 1, 0, 0, 1, 0, 1, 1, 0),
    center=CENTER,
    frequency=(FREQUENCY,),
    order=(0, 1, 2, 3),
    n_time=12,
    sources=SOURCES,
    seed=1,
    models=BEAM_MODELS,
    pointing_error=0.3 * ARCMIN,
    vertical_spread=0.1,
    phase_center=None,
    image_size=IMAGE_SIZE,
    cell=CELL,
    longest_hour_angle=1.1,
    time=None,
    scan_rate=None,
    ground=None,
    **effects,
):
    """A Measurement Set v4 with the visibilities of the exact interferometer.

    ``order`` are the correlations of the data, and ``models`` are :data:`BEAM_MODELS` or two
    others. The baselines are those of antennas on the ground, 20 to 370 m long, and no two
    weights are equal. ``pointing_error`` is the rms (rad) along each axis. The verticals of
    the antennas are up to ``vertical_spread`` (rad) from that of the array in each
    coordinate: 0.1 is an array of 1300 km. ``center`` is the centre of the image of
    ``image_size`` pixels of the size ``cell`` (rad) that have the sources, and
    ``phase_center`` ``[n_time, 2]`` (rad) is that of each time, by default the same.
    ``longest_hour_angle`` (rad) is that of the first and of the last time, at the latitude
    0.6. ``ground`` ``[n_antenna, 2]`` (m) are the places of the antennas to the north and to
    the east, by default those of :func:`spiral`.

    By default the array is at rest. With ``time`` ``[n_time]`` (unix seconds, UTC) it has the
    velocity of the VLA at these times, and the frequencies are those that it measures.
    ``effects`` are the options of :func:`exact_interferometer.mueller_terms` for the width of
    a channel and the length of an integration. If each integration has its own length, data are
    missing in those that are shorter than the longest one. With ``scan_rate`` ``[2]`` (rad/s
    on the sky, to east and north) the antennas move while they observe, with pointing errors
    that stay: in each row of integrations without a gap over the mean of its phase centres.
    """
    rng = np.random.default_rng(seed)
    n_antenna = len(beam_model_map)
    center = np.asarray(center, dtype=np.float64)
    phase_center = np.broadcast_to(
        center if phase_center is None else phase_center, (n_time, 2)
    )
    hour_angle = np.linspace(-longest_hour_angle, longest_hour_angle, n_time)
    # The vertical of each antenna is its own, as on a large array.
    of_antenna = vertical_spread * rng.uniform(-1.0, 1.0, (2, n_antenna))
    vertical = np.stack(
        np.broadcast_arrays(
            center[0] + hour_angle[:, None] + of_antenna[0], 0.6 + of_antenna[1]
        ),
        axis=-1,
    )
    ground = spiral(n_antenna) if ground is None else ground
    antenna1, antenna2 = np.triu_indices(n_antenna, 1)
    uvw = np.empty((n_time, antenna1.size, 3))
    for t in range(n_time):
        direction = exact.unit_vector(phase_center[t])
        north, east = exact.north_and_east(direction)
        up = exact.unit_vector([center[0] + hour_angle[t], 0.6])
        position = ground @ np.stack(exact.north_and_east(up))
        baseline = position[antenna1] - position[antenna2]
        uvw[t] = baseline @ np.stack([east, north, direction], axis=-1)
    error = rng.normal(0.0, pointing_error, (n_time, n_antenna, 2))
    error[..., 0] /= np.cos(phase_center[:, 1:])
    pointing = phase_center[:, None] + error
    if scan_rate is not None:
        row = np.cumsum(
            np.diff(time, prepend=time[0]) > 1.5 * np.max(effects["integration_time"])
        )
        middle, center_of_row = (
            np.array([values[row == i].mean(axis=0) for i in row])
            for values in (time, phase_center)
        )
        rate = np.tile(scan_rate, (n_time, 1))
        rate[:, 0] /= np.cos(center_of_row[:, 1])
        way = center_of_row + (time - middle)[:, None] * rate
        pointing = way[:, None] + error[row]
        effects["pointing_rate"] = np.broadcast_to(rate[:, None], pointing.shape)
    geometry = {
        "phase_center_ra_dec": phase_center.copy(),
        "pointing_ra_dec": pointing,
        "zenith": exact.unit_vector(vertical),
        "receptor_angle": np.array([0.7, -1.2])[list(beam_model_map)],
        "beam_model_map": np.array(beam_model_map),
    }
    if time is not None:
        effects.update(velocity=velocity_of_the_vla(time), pole=pole_of_date(time[0]))
    mueller = exact.mueller_terms(
        uvw,
        antenna1,
        antenna2,
        frequency,
        basis == "circular",
        # The shapes are right without sources, too. Then the visibilities are 0.
        np.reshape([TO_CORRELATIONS[basis] @ stokes for _, stokes in sources], (-1, 4)),
        np.reshape(
            [source_ra_dec(center, pixel, image_size, cell) for pixel, _ in sources],
            (-1, 2),
        ),
        models=models,
        **geometry,
        **effects,
    )
    visibility = np.ascontiguousarray(mueller.sum(axis=-1)[..., list(order)])
    roles = {
        "correlated_data": "VISIBILITY",
        "weight": "WEIGHT",
        "flag": "FLAG",
        "uvw": "UVW",
    }
    names = np.array([f"ea{i:02d}" for i in range(n_antenna)])
    ms_xdt = xr.DataTree(
        xr.Dataset(
            {
                "VISIBILITY": (DIMS, visibility),
                "WEIGHT": (DIMS, rng.uniform(1.0, 2.0, visibility.shape)),
                "FLAG": (DIMS, np.zeros(visibility.shape, bool)),
                "UVW": (("time", "baseline_id", "uvw_label"), uvw),
            },
            coords={
                "time": np.arange(n_time, dtype=np.float64) if time is None else time,
                "baseline_id": np.arange(antenna1.size),
                "baseline_antenna1_name": ("baseline_id", names[antenna1]),
                "baseline_antenna2_name": ("baseline_id", names[antenna2]),
                "frequency": np.array(frequency),
                "polarization": [CORRELATIONS[basis][i] for i in order],
                "uvw_label": ["u", "v", "w"],
            },
            attrs={"data_groups": {"base": roles}},
        )
    )
    for axis, width in {
        "frequency": "channel_width",
        "time": "integration_time",
    }.items():
        if width in effects:
            ms_xdt[axis].attrs[width] = {
                "attrs": {},
                "data": float(np.max(effects[width])),
                "dims": [],
            }
    if np.ndim(effects.get("integration_time", 0.0)):
        ms_xdt["EFFECTIVE_INTEGRATION_TIME"] = xr.Variable(
            ("time", "baseline_id"),
            np.repeat(effects["integration_time"][:, None], antenna1.size, axis=1),
        )
    antenna_xds = xr.Dataset(coords={"antenna_name": names})
    if time is not None:
        ms_xdt.time.attrs.update(units="s", scale="utc", format="unix")
        ms_xdt.frequency.attrs["observer"] = "TOPO"
        antenna_xds["ANTENNA_POSITION"] = (
            ("antenna_name", "cartesian_pos_label"),
            np.tile(VLA_POSITION, (n_antenna, 1)),
        )
    ms_xdt["antenna_xds"] = xr.DataTree(antenna_xds)
    ms_xdt["observation_geometry_xds"] = xr.DataTree(
        xr.Dataset(
            {
                "PHASE_CENTER_RA_DEC": (
                    ("time", "sky_dir_label"),
                    geometry["phase_center_ra_dec"],
                ),
                "POINTING_RA_DEC": (
                    ("time", "antenna_name", "sky_dir_label"),
                    geometry["pointing_ra_dec"],
                ),
                "ZENITH_DIRECTION": (
                    ("time", "antenna_name", "cartesian_pos_label"),
                    geometry["zenith"],
                ),
                "ANTENNA_RECEPTOR_ANGLE": ("antenna_name", geometry["receptor_angle"]),
                "BEAM_MODEL_MAP": ("antenna_name", geometry["beam_model_map"]),
            },
            coords={"antenna_name": names},
            attrs={
                "frame": "icrs",
                "pointing": "pointing_table",
                "parallactic_angle_site": "antenna",
            },
        )
    )
    return ms_xdt


def spiral(n_antenna=9):
    """Places on the ground (m) up to 215 m from the centre, with the golden angle."""
    number = np.arange(n_antenna)
    radius = 15.0 + 200.0 * (number / (n_antenna - 1)) ** 1.5
    return radius[:, None] * np.stack([np.cos(2.4 * number), np.sin(2.4 * number)], 1)


def three_arms():
    """Places on the ground (m) of 27 antennas on three arms of 215 m, spaced as those of the
    VLA. The point spread function of such an array has a wide foot."""
    radius = 215.0 * (np.arange(1, 10) / 9.0) ** 1.716
    angle = np.deg2rad([-5.0, 115.0, 236.0])[:, None]
    places = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1)
    return places.reshape(-1, 2)


def with_spread_weights(ms_xdt, spread=1.5, seed=3):
    """A copy of a Measurement Set whose weights have a factor for each time and baseline, with
    a log-normal distribution of the width ``spread``. Briggs weights are far from natural
    ones then."""
    ms_xdt = ms_xdt.copy(deep=True)
    shape = (ms_xdt.sizes["time"], ms_xdt.sizes["baseline_id"], 1, 1)
    ms_xdt.WEIGHT.values[:] *= np.exp(
        spread * np.random.default_rng(seed).normal(size=shape)
    )
    return ms_xdt


def write_small_field(folder, models=BEAM_MODELS):
    """Write the field as the VLA sees it, in two Measurement Sets with different antennas,
    times and channels, and its beam models, :data:`BEAM_MODELS` or two others.

    Antennas with an odd number on their arm have the second beam model, another dish
    diameter and turned receptors. A flag in one correlation hides four wrong samples.

    Returns the arguments of the application ``image_cube_single_field`` for an image of
    :data:`STORED_FREQUENCY`, of which the first channel gets two of the second set. The
    first source is a known one: the image holds the others.
    """
    ps_store = str(folder / "small_field.ps.zarr")
    names = [f"{arm}{number:02d}" for arm in "NEW" for number in range(1, 7)]
    beam_model_map = {name: int(name[1:]) % 2 for name in names}
    for ms_name, first_channel, n_channel, n_time, antennas in (
        ("first", 3.03e9, 2, 7, ["N01", "W03", "E02", "N04", "W05", "E05", "N06", "W04"]),
        ("second", 2.98e9, 3, 5, ["W01", "E05", "N03", "E04", "N06", "W04"]),
    ):  # fmt: skip
        write_measurement_set(
            ps_store,
            ms_name,
            {name: beam_model_map[name] for name in antennas},
            first_channel + 5e7 * np.arange(n_channel),
            n_time,
            models=models,
        )
    return application_arguments(folder, ps_store, beam_model_map, models=models)


def mask_of(sources, image_size=IMAGE_SIZE):
    """The parameter ``clean_mask`` with the pixels of the sources only. With it an error of
    the predicted visibilities stays in the residual image; without it the model gets false
    pixels, which hide it."""
    mask = np.zeros(image_size, dtype=bool)
    for pixel, _ in sources:
        mask[pixel] = True
    return mask


def image_params(
    center=CENTER,
    frequency=(FREQUENCY,),
    stokes="IQUV",
    image_size=IMAGE_SIZE,
    cell=CELL,
):
    """The parameter ``image_params`` for the images of the field."""
    return {
        "image_size": image_size,
        "cell_size": np.array([-cell, cell]),
        "phase_direction": np.array(center),
        "polarization_coords": list(stokes),
        "frequency_coords": np.array(frequency),
        "time_coords": [0],
        "fft_padding": 1.2,
    }


def write_beam_models(folder, models, **options):
    """Write beam models for circular receptors, and return their paths. ``options`` are those
    of :func:`beam_dataset`."""
    paths = []
    for number, model in enumerate(models):
        path = str(folder / f"dish_{number}.arm.zarr")
        beam_dataset(model, "circular", **options).to_zarr(
            path, group="model", consolidated=False
        )
        paths.append(f"{path}/model")
    return paths


def application_arguments(
    folder,
    ps_store,
    beam_model_map,
    sources=SOURCES,
    image_size=IMAGE_SIZE,
    models=BEAM_MODELS,
):
    """Write the beam models, and return the arguments that image a stored field without its
    first source."""
    zarr.consolidate_metadata(ps_store)
    beam_models = write_beam_models(folder, models)
    pixel, stokes = sources[0]
    flux = TO_CORRELATIONS["circular"] @ stokes
    return {
        "ps_store": ps_store,
        "beam_models": beam_models,
        "beam_model_map": beam_model_map,
        "sky_components": [
            {
                "kind": "point",
                "flux": SPECTRUM[:, None] * flux,
                "ra_dec": source_ra_dec(VLA_CENTER, pixel, image_size),
            }
        ],
        "image_params": image_params(
            VLA_CENTER, STORED_FREQUENCY, image_size=image_size
        ),
        "imaging_weights_params": {"weighting": "natural"},
        "cycle_control_params": CYCLE_CONTROLS,
        "instrument_polarization_basis": "circular",
        "processing_set_data_group_name": "base",
        "restore": True,
        "restoration_output": "both",
    }


def write_measurement_set(
    ps_store,
    ms_name,
    beam_model_map,
    frequency,
    n_time,
    phase_center=VLA_CENTER,
    pointing_offset=0.0,
    sources=SOURCES,
    image_size=IMAGE_SIZE,
    models=BEAM_MODELS,
    cell=CELL,
    sources_at=None,
    effects=None,
    stretch=1.0,
):
    """One Measurement Set v4 of a stored field. ``beam_model_map`` has the names of its
    antennas, and ``phase_center`` ``[n_time, 2]`` (rad) is that of each time. All antennas
    point ``pointing_offset`` ``[n_time, 2]`` (rad on the sky) beside it. ``sources_at``, a
    function of the frequency, takes the place of ``sources``, whose flux densities are those
    of the two image channels. ``effects``, the options ``channel_width`` and
    ``integration_time`` of :func:`exact_interferometer.mueller_terms`, are those of an array
    with the velocity of the VLA. Without them it is at rest. The antennas stand ``stretch``
    times as far from each other as in the configuration D."""
    antenna_xds = read_telescope_layout("vla.d", polarization_type=["R", "L"])
    antenna_xds = antenna_xds.sel(antenna_name=list(beam_model_map))
    if stretch != 1.0:
        position = antenna_xds.ANTENNA_POSITION
        middle = position.mean("antenna_name")
        antenna_xds["ANTENNA_POSITION"] = position.copy(
            data=(middle + stretch * (position - middle)).transpose(*position.dims)
        )
    n_antenna = len(beam_model_map)
    numbers = np.array(list(beam_model_map.values()))
    receptor_angle = np.array([0.7, -1.2])[numbers]
    antenna_xds["ANTENNA_RECEPTOR_ANGLE"][:] = receptor_angle[:, None]
    # No Airy disk of a telescope fits these antennas.
    antenna_xds["ANTENNA_DISH_DIAMETER"][:] = np.array([25.0, 18.0])[numbers]
    time = make_time_coordinate(
        {
            "time_start": "2026-03-01T11:10:00",
            "time_delta": 3e4 / n_time,
            "n_samples": n_time,
        }
    )
    channels = {
        "freq_start": frequency[0],
        "freq_delta": frequency[1] - frequency[0],
        "n_channels": len(frequency),
    }
    phase_center = np.broadcast_to(phase_center, (n_time, 2))
    field_center, field_index = np.unique(phase_center, axis=0, return_inverse=True)
    field_name = np.array([f"field_{i}" for i in range(len(field_center))])
    rng = np.random.default_rng(n_time)
    pointing = rng.normal(0.0, 0.3 * ARCMIN, (n_antenna, n_time, 2)) + pointing_offset
    pointing[..., 0] /= np.cos(VLA_CENTER[1])
    pointing = phase_center[:, None] + pointing.transpose(1, 0, 2)
    path = create_empty_measurement_set_v4_on_disk(
        ps_store,
        ms_name,
        make_empty_visibility_xds(
            time,
            make_frequency_coordinate(channels),
            CORRELATIONS["circular"],
            antenna_xds,
            field_name[field_index.ravel()],
        ),
        antenna_xds,
        make_field_and_source_xds(field_name, field_center, "icrs"),
        parallel_coords={},
        double_precision=False,
        pointing_xds=make_pointing_xds(
            pointing, time, antenna_xds.antenna_name.values, "icrs"
        ),
    )
    ms_xdt = xr.open_datatree(path, engine="zarr", consolidated=False)
    position = antenna_xds.ANTENNA_POSITION.values
    uvw = calculate_antenna_uvw(
        position, position.mean(axis=0), ms_xdt.time.values, phase_center
    )
    antenna1, antenna2 = baseline_antennas(ms_xdt)
    uvw = uvw[:, antenna1] - uvw[:, antenna2]
    zenith = calculate_observation_geometry(ms_xdt, "base", "icrs")["zenith_direction"]
    of_moving_array = {}
    if effects is not None:
        times = ms_xdt.time.values
        of_moving_array = {
            **effects,
            "velocity": velocity_of_the_vla(times),
            "pole": pole_of_date(times[0]),
        }

    def visibilities(sources, frequency=frequency):
        return exact.mueller_terms(
            uvw,
            antenna1,
            antenna2,
            frequency,
            True,
            np.array([TO_CORRELATIONS["circular"] @ stokes for _, stokes in sources]),
            np.array(
                [
                    source_ra_dec(VLA_CENTER, pixel, image_size, cell)
                    for pixel, _ in sources
                ]
            ),
            phase_center,
            pointing,
            zenith,
            receptor_angle,
            models,
            numbers,
            **of_moving_array,
        ).sum(axis=-1)

    if sources_at is None:
        image_channel = np.abs(frequency[:, None] - STORED_FREQUENCY).argmin(axis=1)
        visibility = SPECTRUM[image_channel][:, None] * visibilities(sources[:1])
        visibility += visibilities(sources[1:])
    else:
        visibility = np.concatenate(
            [visibilities(sources_at(nu), np.array([nu])) for nu in frequency], axis=2
        )
    flag = np.zeros(visibility.shape, bool)
    flag[1, 2, 0, 1] = True
    visibility[1, 2, 0] = 100.0
    group = zarr.open_group(path, mode="r+")
    group["VISIBILITY"][:] = visibility
    group["UVW"][:] = uvw
    group["WEIGHT"][:] = rng.uniform(1.0, 2.0, visibility.shape)
    group["FLAG"][:] = flag
    if effects is not None:
        for axis, name in (
            ("frequency", "channel_width"),
            ("time", "integration_time"),
        ):
            width = {"attrs": {}, "data": effects[name], "dims": []}
            group[axis].attrs[name] = width
        group["frequency"].attrs["observer"] = "TOPO"


def source_ra_dec(center, pixel, image_size=IMAGE_SIZE, cell=CELL):
    """Right ascension and declination (rad) of a place in the image. The number of a pixel
    is its centre, and other numbers are places between the pixels."""
    direction = exact.unit_vector(center)
    north, east = exact.north_and_east(direction)
    l = -(pixel[0] - image_size[0] // 2) * cell  # noqa: E741
    m = (pixel[1] - image_size[1] // 2) * cell
    x, y, z = l * east + m * north + np.sqrt(1.0 - l**2 - m**2) * direction
    return np.array([np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))])


def angle_of_axis_m_at(center, pixel, image_size=IMAGE_SIZE, cell=CELL):
    """Position angle (rad, through east) of the axis ``m`` at a place as in
    :func:`source_ra_dec`.

    The axis is north at the tangent point, carried along the great circle to the place.
    """
    direction = exact.unit_vector(center)
    north, _ = exact.north_and_east(direction)
    there = exact.unit_vector(source_ra_dec(center, pixel, image_size, cell))
    axis = exact.carried(north, direction, there)
    north_there, east_there = exact.north_and_east(there)
    return np.arctan2(axis @ east_there, axis @ north_there)


@cache
def angle_of_axis_m(center, image_size=tuple(IMAGE_SIZE), cell=CELL, pixels=None):
    """Position angle (rad, through east) of the axis ``m`` at each pixel of the image. With
    a tuple of ``pixels`` it is that of these, and NaN elsewhere.

    The axis is north at the tangent point, carried along the great circle to the pixel.
    """
    angle = np.full(image_size, np.nan)
    for pixel in np.ndindex(*image_size) if pixels is None else pixels:
        angle[pixel] = angle_of_axis_m_at(center, pixel, image_size, cell)
    return angle


CYCLE_CONTROLS = {
    "max_iter": 100000,
    "max_cycles": 14,
    "threshold": 1e-7,
    "gain": 0.3,
    # Each model update cleans down to a third of the peak.
    "psf_sidelobe_factor": 2.0,
    "min_psf_fraction": 0.33,
    "max_psf_fraction": 0.33,
    "max_iter_per_cycle": -1,
}


def empty_image(
    polarization,
    center=CENTER,
    frequency=(FREQUENCY,),
    direction_reference="icrs",
    image_size=IMAGE_SIZE,
    cell=CELL,
):
    """The image of the small field before the imaging, in correlations."""
    return make_empty_sky_image(
        phase_center=np.array(center),
        image_size=image_size,
        cell_size=np.array([-cell, cell]),
        frequency_coords=np.array(frequency),
        pol_coords=polarization,
        time_coords=[0],
        direction_reference=direction_reference,
    )


def image_arguments(
    measurement_sets,
    basis="circular",
    center=CENTER,
    stokes="IQUV",
    frequency=(FREQUENCY,),
    cycle_controls=None,
    weighting=None,
    image_size=IMAGE_SIZE,
    cell=CELL,
    **options,
):
    """The arguments of ``image_cube_single_field`` for copies of Measurement Sets, with the
    beam models: those with a place and those with a name."""
    options = {
        "beam_models": [beam_dataset(model, basis) for model in BEAM_MODELS],
        "single_precision_image": False,
        "image_data_variables_keep": ["sky_residual", "sky_model"],
        "restoration_output": "both",
        **options,
    }
    of_data = measurement_sets[0].polarization.values
    arguments = (
        xr.DataTree.from_dict(
            {
                f"ms_{i}": ms_xdt.copy(deep=True)
                for i, ms_xdt in enumerate(measurement_sets)
            }
        ),
        empty_image(
            [label for label in CORRELATIONS[basis] if label in of_data],
            center,
            frequency,
            image_size=image_size,
            cell=cell,
        ),
        image_params(center, frequency, stokes, image_size, cell),
        weighting or {"weighting": "natural"},
        {**CYCLE_CONTROLS, **(cycle_controls or {})},
    )
    return arguments, {
        "processing_set_data_group_name": "base",
        "instrument_polarization_basis": basis,
        "restore": True,
        **options,
    }


def with_noise(ms_xdt, noise):
    """Add noise to the visibilities in place, and return the Measurement Set. The images of
    Stokes I and V of a single field get this noise in each channel (Jy per beam)."""
    rng = np.random.default_rng(5)
    weight = ms_xdt.WEIGHT.values
    of_channel = weight[..., [0, 3]].sum(axis=(0, 1, 3))[:, None]
    noise = np.broadcast_to(noise, len(of_channel))[:, None]
    parts = rng.normal(size=(2, *weight.shape))
    sigma = noise * np.sqrt(of_channel / weight)
    ms_xdt.VISIBILITY.values[:] += sigma * (parts[0] + 1j * parts[1])
    return ms_xdt


def image(measurement_sets, *args, **kwargs):
    """Image Measurement Sets with ``image_cube_single_field``, with the arguments from
    :func:`image_arguments`.

    Returns the image, the timing frame and the convergence record. The data stay as they
    are.
    """
    arguments, options = image_arguments(measurement_sets, *args, **kwargs)
    timing_df, record = image_cube_single_field(*arguments, **options)
    return arguments[1], timing_df, record


def list_in_model_updates(
    monkeypatch,
    imager,
    sources,
    factors=(1.2, 1.0),
    center=CENTER,
    image_size=IMAGE_SIZE,
):
    """Let each model update of a registered imager put sources between the pixels into the
    list of point sources, in place of a fit, and take what the deconvolver has found within
    three pixels of them out of the pixels.

    Stokes I is too large by the factor of the first, the second ... update; the last factor
    is that of all later ones, too. In Q, U and V, where such an error can be smaller than
    the sidelobes of the other sources, its repair would not lower the residual at once.
    """
    registered, factors_left = IMAGERS[imager], list(factors)
    ra_dec = np.array(
        [source_ra_dec(center, pixel, image_size) for pixel, _ in sources]
    )
    flux = np.array([flux for _, flux in sources], dtype=np.float64)

    def model_update(img_xds, *args, **kwargs):
        result = registered.model_update(img_xds, *args, **kwargs)
        if not has_point_source_list(img_xds):
            make_point_source_list(img_xds, len(sources) + 2)
        for pixel, _ in sources:
            near = tuple(slice(round(i) - 3, round(i) + 4) for i in pixel)
            img_xds.SKY_MODEL.values[(..., *near)] = 0.0
        factor = factors_left.pop(0) if len(factors_left) > 1 else factors_left[0]
        for channel in range(img_xds.sizes["frequency"]):
            listed = PointSources(flux * [factor, 1.0, 1.0, 1.0], ra_dec)
            set_point_sources_of_channel(img_xds, (0, channel), listed)
        return result

    changed = type(registered)(
        "Listed", (registered,), {"model_update": staticmethod(model_update)}
    )
    monkeypatch.setitem(IMAGERS, imager, changed)


def clean_beam(img_xds, pixel, beam):
    """The Gaussian ``beam``, ``[major, minor, position angle]`` (rad) or images of them, with
    its peak at a pixel."""
    major, minor, angle = beam
    l = (img_xds.l.values - img_xds.l.values[pixel[0]])[:, None]  # noqa: E741
    m = img_xds.m.values - img_xds.m.values[pixel[1]]
    along = (l * np.sin(angle) + m * np.cos(angle)) / major
    across = (l * np.cos(angle) - m * np.sin(angle)) / minor
    return np.exp(-4.0 * np.log(2.0) * (along**2 + across**2))


def errors(img_xds, sources=SOURCES):
    """Errors of an image where the primary beam is above 0.1, over the brightest source.

    Three arrays with the largest error for each channel and Stokes parameter: of the
    residual, of the flux densities of the model, in all pixels and in its list of point
    sources, and of the restored images, with the primary beam correction and without it.
    The model can have a source at the centre of a pixel in the pixels and in the list, but
    one at a place between the pixels (:func:`source_ra_dec`) only in the list. The clean
    beam keeps the angle of a source from the axis ``m`` of the image, so that from north
    changes across it.
    """
    planes = img_xds.isel(time=0).transpose("frequency", "polarization", "l", "m", ...)
    stokes = ["IQUV".index(label) for label in planes.polarization.values]
    restored, times_beam = np.zeros((2, *planes.SKY_MODEL.shape))
    beam = planes.BEAM_FIT_PARAMS_SKY_RESTORED.values[..., None, None]
    major, minor, angle = np.moveaxis(beam, 2, 0)
    center = tuple(planes.coordinate_system_info["reference_direction"]["data"])
    image_size = planes.SKY_MODEL.shape[2:]
    axis_m = angle_of_axis_m(center, image_size)
    for pixel, flux in sources:
        turn = axis_m - angle_of_axis_m_at(center, pixel, image_size)
        turned = (flux[1] + 1j * flux[2]) * np.exp(2j * turn)
        flux = np.stack(
            np.broadcast_arrays(flux[0], turned.real, turned.imag, flux[3])
        )[stokes]
        l, m = (  # noqa: E741
            axis - np.interp(number, np.arange(axis.size), axis)
            for axis, number in zip(
                (planes.l.values, planes.m.values), pixel, strict=True
            )
        )
        along = (l[:, None] * np.sin(angle) + m * np.cos(angle)) / major
        across = (l[:, None] * np.cos(angle) - m * np.sin(angle)) / minor
        source = flux * np.exp(-4.0 * np.log(2.0) * (along**2 + across**2))
        restored += source
        times_beam += _primary_beam_at(planes, pixel) * source
    strong = planes.PRIMARY_BEAM.values > 0.1
    found = {
        "residual": [(planes.SKY_RESIDUAL.values, 0.0)],
        "restored": [(planes.SKY_RESTORED_PRIMARY_BEAM_CORRECTED.values, restored)],
    }
    if "SKY_RESTORED" in planes:
        found["restored"].append((planes.SKY_RESTORED.values, times_beam))
    largest = {
        name: np.max(
            [np.where(strong, np.abs(image - truth), 0.0) for image, truth in images],
            axis=(0, 3, 4),
        )
        for name, images in found.items()
    }
    largest["model"] = _errors_of_model(planes, center, sources, stokes, strong)
    brightest = np.max([np.array(flux)[stokes] for _, flux in sources])
    return {name: error / brightest for name, error in largest.items()}


def errors_of_places(img_xds, sources):
    """How far the nearest listed point source is from each source, in pixels:
    ``[n_frequency, n_source]``."""
    planes = img_xds.isel(time=0)
    center = tuple(planes.coordinate_system_info["reference_direction"]["data"])
    image_size = [planes.sizes["l"], planes.sizes["m"]]
    ra_dec = [source_ra_dec(center, pixel, image_size) for pixel, _ in sources]
    listed = exact.unit_vector(planes.POINT_SOURCE_RA_DEC.values)[:, :, None]
    distance = np.linalg.norm(listed - exact.unit_vector(np.array(ra_dec)), axis=3)
    return np.nanmin(distance, axis=1) / CELL


def _primary_beam_at(planes, pixel):
    """The primary beam of each channel at a place, ``[n_frequency, 1, 1, 1]``, from one
    spline through all pixels."""
    values = []
    for beam in np.nan_to_num(planes.PRIMARY_BEAM.values[:, 0]):
        spline = RectBivariateSpline(*map(np.arange, beam.shape), beam, kx=5, ky=5)
        values.append(spline.ev(*pixel))
    return np.reshape(values, (-1, 1, 1, 1))


def _errors_of_model(planes, center, sources, stokes, strong):
    """The largest error of the flux densities of the model for each channel and Stokes
    parameter.

    The flux of a source is that of its pixel, if it is at the centre of one, and all that is
    listed less than a pixel from it. Every other pixel and listed source is an error."""
    pixels = np.where(strong, planes.SKY_MODEL.values, 0.0)
    pixels /= np.where(strong, planes.PRIMARY_BEAM.values, 1.0)
    listed, places = (
        np.zeros((*pixels.shape[:2], 1)),
        np.full((len(pixels), 1, 2), np.nan),
    )
    if "POINT_SOURCE_FLUX" in planes:
        listed = np.nan_to_num(planes.POINT_SOURCE_FLUX.values)
        places = planes.POINT_SOURCE_RA_DEC.values
    ra_dec = [source_ra_dec(center, pixel, pixels.shape[2:]) for pixel, _ in sources]
    distance = exact.unit_vector(places)[:, :, None] - exact.unit_vector(
        np.array(ra_dec)
    )
    # NaN for an unused place of the list, which is near no source.
    is_near = np.linalg.norm(distance, axis=3) < CELL
    largest = np.abs(listed * ~is_near.any(axis=2)[:, None]).max(axis=2)
    for source, (pixel, flux) in enumerate(sources):
        found = np.einsum("fps,fs->fp", listed, is_near[..., source])
        if not any(number % 1 for number in pixel):
            found += pixels[(..., *pixel)]
            pixels[(..., *pixel)] = 0.0
        error = np.abs(found - np.array(flux)[stokes])
        nearest = tuple(round(number) for number in pixel)
        largest = np.maximum(largest, np.where(strong[(..., *nearest)], error, 0.0))
    return np.maximum(largest, np.abs(pixels).max(axis=(2, 3)))
