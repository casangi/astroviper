"""A small field in the visibilities of the exact interferometer, for the imager with beam models.

Nine antennas of two types, with squint and leakage, look at four sources at centres of
pixels, three of them polarized. Each antenna has its own pointing error, receptor angle
and zenith, and the parallactic angles change by tens of degrees. The beams were measured
to 5 arcmin from the centre only, inside of three of the sources.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from xradio.image import make_empty_sky_image

from astroviper.processing_functions.antenna_beams.aperture_models import (
    make_aperture_model_xds,
)
from astroviper.processing_functions.imaging.image_cube_single_field import (
    image_cube_single_field,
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


def beam_model(seed):
    """Plain form of an aperture model of a 25 m antenna, for the exact interferometer."""
    model = aperture_model(seed, elevation=(0.4, 0.9, 1.5))
    return {
        **model,
        "frequency": np.array([2.5e9, 3.1e9, 3.6e9]),
        "radius": model["radius"] * 12.5 / 7.0,
        "max_radius_1ghz": np.inf,
    }


BEAM_MODELS = [beam_model(1), beam_model(2)]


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


# The parameters with which the imager uses :data:`BEAM_MODELS` as those models.
SIMPLER_BEAMS = {
    "frequency_interpolation": "nearest",
    "mueller_selection": [0, 5, 10, 15],
}


def beam_dataset(model, basis, valid_radius=5 * ARCMIN):
    """The dataset of a model of :func:`beam_model`, as the imager takes it.

    ``valid_radius`` (rad) is that at :data:`FREQUENCY`.
    """
    shape = model["coefficients"].shape
    return make_aperture_model_xds(
        model["coefficients"].reshape(*shape[:2], 4, shape[-1]),
        model["frequency"],
        CORRELATIONS[basis],
        model["index"],
        model["radius"],
        dish_diameter=25.0,
        max_radius_1ghz=valid_radius * FREQUENCY / 1e9,
        telescope_name="synthetic",
        zernike_axis_ratio=model["axis_ratio"],
        elevation=model["elevation"],
    )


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
):
    """A Measurement Set v4 with the visibilities of the exact interferometer.

    ``order`` are the correlations of the data. The baselines are those of antennas on
    the ground, 20 to 370 m long, and no two weights are equal.
    """
    rng = np.random.default_rng(seed)
    n_antenna = len(beam_model_map)
    center = np.asarray(center, dtype=np.float64)
    hour_angle = np.linspace(-1.1, 1.1, n_time)
    # The vertical of each antenna is its own, as on a large array.
    vertical = np.stack(
        np.broadcast_arrays(
            center[0] + hour_angle[:, None] + rng.uniform(-0.1, 0.1, n_antenna),
            0.6 + rng.uniform(-0.1, 0.1, n_antenna),
        ),
        axis=-1,
    )
    # On a spiral with the golden angle.
    number = np.arange(n_antenna)
    radius = 15.0 + 200.0 * (number / (n_antenna - 1)) ** 1.5
    ground = radius[:, None] * np.stack([np.cos(2.4 * number), np.sin(2.4 * number)], 1)
    direction = exact.unit_vector(center)
    north, east = exact.north_and_east(direction)
    antenna1, antenna2 = np.triu_indices(n_antenna, 1)
    uvw = np.empty((n_time, antenna1.size, 3))
    for t in range(n_time):
        up = exact.unit_vector([center[0] + hour_angle[t], 0.6])
        position = ground @ np.stack(exact.north_and_east(up))
        baseline = position[antenna1] - position[antenna2]
        uvw[t] = baseline @ np.stack([east, north, direction], axis=-1)
    pointing_error = rng.normal(0.0, 0.3 * ARCMIN, (n_time, n_antenna, 2))
    pointing_error[..., 0] /= np.cos(center[1])
    geometry = {
        "phase_center_ra_dec": np.tile(center, (n_time, 1)),
        "pointing_ra_dec": center + pointing_error,
        "zenith": exact.unit_vector(vertical),
        "receptor_angle": np.array([0.7, -1.2])[list(beam_model_map)],
        "beam_model_map": np.array(beam_model_map),
    }
    mueller = exact.mueller_terms(
        uvw,
        antenna1,
        antenna2,
        frequency,
        basis == "circular",
        np.array([TO_CORRELATIONS[basis] @ stokes for _, stokes in sources]),
        np.array([source_ra_dec(center, pixel) for pixel, _ in sources]),
        models=models,
        **geometry,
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
                "time": np.arange(n_time, dtype=np.float64),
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
    ms_xdt["antenna_xds"] = xr.DataTree(xr.Dataset(coords={"antenna_name": names}))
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
            attrs={"frame": "icrs", "parallactic_angle_site": "antenna"},
        )
    )
    return ms_xdt


def source_ra_dec(center, pixel):
    """Right ascension and declination (rad) of the centre of a pixel of the image."""
    direction = exact.unit_vector(center)
    north, east = exact.north_and_east(direction)
    l = -(pixel[0] - IMAGE_SIZE[0] // 2) * CELL  # noqa: E741
    m = (pixel[1] - IMAGE_SIZE[1] // 2) * CELL
    x, y, z = l * east + m * north + np.sqrt(1.0 - l**2 - m**2) * direction
    return np.array([np.arctan2(y, x), np.arcsin(z)])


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
    polarization, center=CENTER, frequency=(FREQUENCY,), direction_reference="icrs"
):
    """The image of the small field before the imaging, in correlations."""
    return make_empty_sky_image(
        phase_center=np.array(center),
        image_size=IMAGE_SIZE,
        cell_size=np.array([-CELL, CELL]),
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
    **options,
):
    """The arguments of ``image_cube_single_field`` for copies of Measurement Sets, with the
    beam models: those with a place and those with a name."""
    options = {
        "beam_models": [beam_dataset(model, basis) for model in BEAM_MODELS],
        "single_precision_image": False,
        "image_data_variables_keep": ["sky_residual", "sky_model"],
        "restoration_output": "both",
        # The other method needs as many pixels along l as along m.
        "psf_fitting_method": "casa",
        **options,
    }
    arguments = (
        xr.DataTree.from_dict(
            {
                f"ms_{i}": ms_xdt.copy(deep=True)
                for i, ms_xdt in enumerate(measurement_sets)
            }
        ),
        empty_image(measurement_sets[0].polarization.values, center, frequency),
        {
            "image_size": IMAGE_SIZE,
            "cell_size": np.array([-CELL, CELL]),
            "phase_direction": np.array(center),
            "polarization_coords": list(stokes),
            "frequency_coords": np.array(frequency),
            "time_coords": [0],
            "fft_padding": 1.2,
        },
        weighting or {"weighting": "natural"},
        {**CYCLE_CONTROLS, **(cycle_controls or {})},
    )
    return arguments, {
        "processing_set_data_group_name": "base",
        "instrument_polarization_basis": basis,
        "restore": True,
        **options,
    }


def image(measurement_sets, *args, **kwargs):
    """Image Measurement Sets with ``image_cube_single_field``, with the arguments from
    :func:`image_arguments`.

    Returns the image, the timing frame and the convergence record. The data stay as they
    are.
    """
    arguments, options = image_arguments(measurement_sets, *args, **kwargs)
    timing_df, record = image_cube_single_field(*arguments, **options)
    return arguments[1], timing_df, record


def errors(img_xds, sources=SOURCES):
    """Errors of an image where the primary beam is above 0.1, over the brightest source.

    Three arrays with the largest error for each channel and Stokes parameter: of the
    residual, of the flux densities of the model in all pixels, and of the restored image
    with the primary beam correction.
    """
    planes = img_xds.isel(time=0).transpose("frequency", "polarization", "l", "m", ...)
    stokes = ["IQUV".index(label) for label in planes.polarization.values]
    model = np.zeros(planes.SKY_MODEL.shape)
    restored = np.zeros(planes.SKY_MODEL.shape)
    beam = planes.BEAM_FIT_PARAMS_SKY_RESTORED.values[..., None, None]
    major, minor, angle = np.moveaxis(beam, 2, 0)
    for (i_l, i_m), flux in sources:
        flux = np.array(flux)[stokes, None, None]
        model[:, :, i_l, i_m] = flux[:, 0, 0]
        l = (planes.l.values - planes.l.values[i_l])[:, None]  # noqa: E741
        m = planes.m.values - planes.m.values[i_m]
        along = (l * np.sin(angle) + m * np.cos(angle)) / major
        across = (l * np.cos(angle) - m * np.sin(angle)) / minor
        restored += flux * np.exp(-4.0 * np.log(2.0) * (along**2 + across**2))
    primary_beam = planes.PRIMARY_BEAM.values
    found = {
        "residual": (planes.SKY_RESIDUAL.values, 0.0),
        "model": (planes.SKY_MODEL.values / primary_beam, model),
        "restored": (planes.SKY_RESTORED_PRIMARY_BEAM_CORRECTED.values, restored),
    }
    return {
        name: np.max(np.abs(image - truth) * (primary_beam > 0.1), axis=(2, 3))
        / model.max()
        for name, (image, truth) in found.items()
    }
