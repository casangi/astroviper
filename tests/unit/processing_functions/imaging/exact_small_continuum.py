"""The small field over a wide band, and the continuum imager with beam models step by step.

The sources of :mod:`.exact_small_field` get Taylor terms: ``S(nu) = sum_t S_t x**t`` with
``x = nu / REFERENCE_FREQUENCY - 1`` or its logarithm. The antennas have beams that shrink with
the frequency, with squint and leakage, and their own pointing errors.

:func:`prepare` and :func:`update_residual` call the processing functions as a graph does: one
image channel after the other, in one task or more. :func:`imaging_cycle` makes one imaging
cycle and :func:`clean` all of them, for which :data:`WIDE_FIELD` has room for sources beside
each other out to the edge of the beams.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
import zarr

from astroviper.processing_functions.imaging.imager_registry import IMAGERS
from astroviper.processing_functions.imaging.imaging_conclude.restore_taylor_sky import (
    restore_taylor_sky,
)
from astroviper.processing_functions.imaging.imaging_setup.fit_point_spread_function_continuum import (
    point_spread_function_gaussian_fit_continuum,
)
from astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions import (
    make_regions,
)
from astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions import (
    install_taylor_regions,
    join_round_beams,
    largest_side_lobe_of_terms,
    make_taylor_region_functions,
    needs_round_beam,
)
from astroviper.processing_functions.imaging.imaging_setup.taylor_setup_sums import (
    WEIGHT_SUMS,
)
from astroviper.processing_functions.imaging.model_update_continuum_wide_field import (
    model_update_continuum_wide_field,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    make_taylor_normalization,
    turn_taylor_residual,
)
from astroviper.processing_functions.imaging.residual_update.taylor_sky_sums import (
    make_taylor_sums,
)
from astroviper.processing_functions.imaging.residual_update_continuum_wide_field import (
    continuum_wide_field_setup,
    residual_update_continuum_wide_field,
)
from astroviper.processing_functions.imaging.utils.clean_mask import install_clean_mask
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    calculate_frequency_boundaries,
)
from astroviper.utils.data_group_tools import set_data_group_roles_xds
from tests.unit.processing_functions.imaging import exact_small_field as field

REFERENCE_FREQUENCY = 3.0e9
IMAGER = IMAGERS["continuum_mvc_wide_field"]
# The data channels of each image channel, which has their mean frequency.
GROUPS = ((2.1e9, 2.13e9, 2.16e9), (2.95e9, 3.0e9), (3.8e9, 3.9e9))
DATA_FREQUENCY = tuple(nu for group in GROUPS for nu in group)
IMAGE_FREQUENCY = tuple(np.mean(group) for group in GROUPS)
# Pixel, and for each Taylor term Stokes I, Q, U and V in Jy.
SOURCES = (
    ((21, 38), ((1.0, 0.1, -0.06, 0.02), (-0.7, 0.05, 0.1, 0.0))),
    ((31, 15), ((0.5, -0.04, 0.1, -0.03), (0.3, 0.02, -0.05, 0.02))),
    ((9, 26), ((0.4, 0.0, 0.0, 0.0), (-0.4, 0.03, 0.0, 0.0))),
)

# The field for whole imaging cycles: 38 x 32 arcmin and 2 to 4 GHz, one data channel in each
# image channel.
WIDE_FIELD = {"image_size": (96, 80), "cell": 0.4 * field.ARCMIN}
WIDE_BAND = tuple(np.linspace(2.05e9, 3.95e9, 8))
CYCLE_CONTROLS = {
    "max_iter": 1000000,
    "max_cycles": 12,
    "threshold": 0.0,
    "gain": 0.1,
    "psf_sidelobe_factor": 1.0,
    "min_psf_fraction": 0.5,
    "max_psf_fraction": 0.8,
    "max_iter_per_cycle": -1,
    # Without a threshold it is not the default. These data have no noise.
    "refinement_fraction": 0.1,
}


def phase_centers(n_time, center=field.CENTER, step=19):
    """Right ascension and declination ``[n_time, 2]`` (rad) of 3 x 3 phase centres of a
    mosaic in :data:`WIDE_FIELD`, one after the other. ``step`` is their distance in pixels, by
    default 7.6 arcmin."""
    middle = [size // 2 for size in WIDE_FIELD["image_size"]]
    centers = [
        field.source_ra_dec(center, (middle[0] + i, middle[1] + j), **WIDE_FIELD)
        for j in (-step, 0, step)
        for i in (-step, 0, step)
    ]
    return np.resize(centers, (n_time, 2))


def scaling_beam_model(seed):
    """Plain form of an antenna of 25 m, for :data:`WIDE_BAND`, whose beam, squint and leakage
    scale with the wavelength and are like those of the VLA: its receptors look 0.03 lambda
    / D to opposite sides of the axis, and the leakage is a few per cent at half power."""
    model = field.beam_model(seed)
    # The first terms are 1, the two slopes, and the quadratic ones.
    assert model["index"][:6].tolist() == [0, 1, 2, 3, 4, 5]
    coefficients = np.zeros_like(model["coefficients"])
    turn = np.exp(1j * seed)
    for receptor, sign in enumerate((1, -1)):
        own = coefficients[:, :, receptor, receptor]
        own[..., 0] = 1.0
        own[..., 1:3] = -0.047j * sign * np.array([turn.imag, turn.real])
        leakage = coefficients[:, :, receptor, 1 - receptor]
        leakage[..., [1, 2, 3, 5]] = turn * np.array(
            [0.04j, 0.03 * sign, -0.05, 0.05j * sign]
        )
    return {
        **model,
        "frequency": np.array([2.0e9, 3.0e9, 4.0e9]),
        "coefficients": coefficients,
        "radius": np.full_like(model["radius"], 12.5),
        "axis_ratio": np.ones_like(model["axis_ratio"]),
    }


SCALING_BEAM_MODELS = [scaling_beam_model(1), scaling_beam_model(2)]
# The same beams at one elevation, for the tables of a gridder or a degridder.
FIXED_BEAM_MODELS = [
    model
    | {
        name: model[name][:1]
        for name in ("elevation", "coefficients", "radius", "axis_ratio")
    }
    for model in SCALING_BEAM_MODELS
]


def taylor_variable(frequency, name="frequency"):
    """The variable ``x`` of the Taylor terms."""
    ratio = np.asarray(frequency) / REFERENCE_FREQUENCY
    return np.log(ratio) if name == "log_frequency" else ratio - 1.0


def observe(frequency, sources=SOURCES, basis="circular", name="frequency", **options):
    """A Measurement Set with the exact visibilities of sources with Taylor terms.

    Q and U of ``sources`` are relative to the axis ``m`` of the image, as in the model of
    the imager. ``options`` are those of :func:`.exact_small_field.observe`.
    """
    geometry = {name: options[name] for name in WIDE_FIELD if name in options}
    sources_at = sources_of_channel(
        sources, options.get("center", field.CENTER), name, **geometry
    )
    ms_xdt = field.observe(basis, frequency=tuple(frequency), sources=(), **options)
    for channel, nu in enumerate(frequency):
        of_channel = field.observe(
            basis, frequency=(nu,), sources=sources_at(nu), **options
        )
        ms_xdt.VISIBILITY.values[:, :, channel] = of_channel.VISIBILITY.values[:, :, 0]
    return ms_xdt


def sources_of_channel(sources, center, name="frequency", **geometry):
    """A function that gives the sources, with Q and U relative to north, at a frequency.
    ``geometry`` has the size of the image and of its pixels."""
    axis_m = field.angle_of_axis_m(
        center, pixels=tuple(pixel for pixel, _ in sources), **geometry
    )

    def at(frequency):
        x, found = taylor_variable(frequency, name), []
        for pixel, terms in sources:
            i, q, u, v = np.polynomial.polynomial.polyval(x, np.array(terms))
            linear = (q + 1j * u) * np.exp(2j * axis_m[pixel])
            found.append((pixel, (i, linear.real, linear.imag, v)))
        return tuple(found)

    return at


def write_wide_field(
    folder,
    sources,
    measurement_sets=(("first", WIDE_BAND, 6),),
    n_taylor_terms=2,
    models=SCALING_BEAM_MODELS,
    name="frequency",
    effects=None,
    stretch=1.0,
    phase_center=None,
):
    """Write :data:`WIDE_FIELD` as the VLA sees it, and its beam models.

    ``measurement_sets`` has the name, the frequencies in equal steps and the number of
    integrations of each one. Antennas with an odd number on their arm have the second beam
    model and another dish diameter. ``name`` is the variable of the Taylor terms, and
    ``effects`` and ``stretch`` are those of :func:`.exact_small_field.write_measurement_set`.
    The pixels are ``stretch`` times as small. ``phase_center`` has the places ``[n_time, 2]``
    (rad) of the integrations of a Measurement Set by its name; the others look at the centre
    of the image. Returns the arguments of ``image_continuum_single_field``.
    """
    ps_store = str(folder / "wide_field.ps.zarr")
    geometry = {**WIDE_FIELD, "cell": WIDE_FIELD["cell"] / stretch}
    names = ["N01", "N02", "N03", "N04", "W01", "W02", "W03", "E02", "E03"]
    beam_model_map = {name: int(name[1:]) % 2 for name in names}
    for ms_name, frequency, n_time in measurement_sets:
        field.write_measurement_set(
            ps_store,
            ms_name,
            beam_model_map,
            np.asarray(frequency),
            n_time,
            (phase_center or {}).get(ms_name, field.VLA_CENTER),
            models=models,
            sources_at=sources_of_channel(sources, field.VLA_CENTER, name, **geometry),
            effects=effects,
            stretch=stretch,
            **geometry,
        )
    zarr.consolidate_metadata(ps_store)
    frequency = np.unique(np.concatenate([nu for _, nu, _ in measurement_sets]))
    return {
        "ps_store": ps_store,
        "beam_models": field.write_beam_models(folder, models, valid_radius=np.inf),
        "beam_model_map": beam_model_map,
        "image_params": image_params(
            n_taylor_terms,
            frequency,
            field.VLA_CENTER,
            taylor_variable=name,
            **geometry,
        ),
        "imaging_weights_params": {"weighting": "natural"},
        "cycle_control_params": CYCLE_CONTROLS,
        "deconvolver": "mtmfs",
        "instrument_polarization_basis": "circular",
        "processing_set_data_group_name": "base",
        "restore": True,
        "restoration_output": "both",
    }


def image_params(
    n_taylor_terms,
    image_frequency,
    center=field.CENTER,
    image_size=tuple(field.IMAGE_SIZE),
    cell=field.CELL,
    **options,
):
    """The parameters of the continuum image."""
    return {
        "image_size": list(image_size),
        "cell_size": np.array([-cell, cell]),
        "phase_direction": np.array(center),
        "polarization_coords": list("IQUV"),
        "frequency_coords": np.asarray(image_frequency),
        "time_coords": [0],
        "fft_padding": 1.2,
        "n_taylor_terms": n_taylor_terms,
        "reference_frequency": REFERENCE_FREQUENCY,
        **options,
    }


def channels_of(measurement_sets, params, image_channel):
    """``{name: node}`` with the data of an image channel, and its empty image."""
    frequency = params["frequency_coords"]
    boundaries = calculate_frequency_boundaries(frequency)
    ps_xdt = {}
    for number, ms_xdt in enumerate(measurement_sets):
        nearest = np.abs(ms_xdt.frequency.values[:, None] - frequency).argmin(axis=1)
        if np.any(nearest == image_channel):
            ps_xdt[f"ms_{number}"] = ms_xdt.isel(frequency=nearest == image_channel)
    img_xds = field.empty_image(
        measurement_sets[0].polarization.values,
        tuple(params["phase_direction"]),
        (frequency[image_channel],),
        image_size=params["image_size"],
        cell=params["cell_size"][1],
    )
    img_xds.frequency.attrs["frequency_boundaries"] = boundaries
    return ps_xdt, img_xds


def prepare(
    measurement_sets,
    params,
    basis="circular",
    n_tasks=1,
    beam_models=None,
    beam_params=None,
    weighting=None,
    single_precision_image=False,
    primary_beam_limit=0.05,
    gridder="direct_fourier_transform",
    psf_region_size=None,
    imager=IMAGER.name,
    skip_channel=None,
    **options,
):
    """The setup of all image channels, and the products of the whole band.

    Returns the image with its products that do not change, and what
    :func:`update_residual` takes. With ``psf_region_size`` each region of the image has its
    own point spread functions.
    With ``skip_channel`` omit a channel from both sums, keeping the same band.
    With it are the sums ``weight_sums_xds`` for the Taylor
    terms of a known sky.
    """
    if beam_models is None:
        beam_models = [
            field.beam_dataset(model, basis, np.inf) for model in field.BEAM_MODELS
        ]
    indices = np.arange(len(params["frequency_coords"]))
    tasks = np.array_split(indices[indices != skip_channel], n_tasks)
    sums, channels, region_weights = [], [None] * len(indices), {}
    for task in tasks:
        sums_xds = None
        for image_channel in task:
            ps_xdt, img_xds = channels_of(measurement_sets, params, image_channel)
            _, products = continuum_wide_field_setup(
                ps_xdt,
                img_xds,
                params,
                weighting or {"weighting": "natural"},
                beam_models,
                beam_params,
                imager,
                taylor_setup_sums_xds=sums_xds,
                cycle_control_params={
                    "primary_beam_limit": primary_beam_limit,
                    "psf_region_size": psf_region_size,
                },
                processing_set_data_group_name="base",
                single_precision_image=single_precision_image,
                gridder=gridder,
                **options,
            )
            sums_xds = products["taylor_setup_sums_xds"]
            # A gridder with a beam also has tables.
            names = {"antenna_responses", "gcf_xds"} & set(products)
            channels[image_channel] = ps_xdt, {name: products[name] for name in names}
            for name, of_data in (products["region_weights"] or {}).items():
                region_weights[image_channel, name] = of_data
        sums.append(sums_xds)
    img_xds = add_up(sums, IMAGER.additive_variables(gridder, True, False, {}))
    # The images of the setup take the place of the sums.
    weight_sums_xds = img_xds[list(WEIGHT_SUMS)]
    taylor_normalization_xds = make_taylor_normalization(img_xds)
    config = {
        "setup_products": {"taylor_normalization_xds": taylor_normalization_xds},
        "image_data_group_in_name": "residual",
        "processing_function_threads": 1,
        "primary_beam_limit": primary_beam_limit,
        "gridder": gridder,
    }
    IMAGERS[imager].combine(img_xds, config, {}, initialize_static_products=True)
    if psf_region_size is not None:
        round_beam = None
        if imager == "continuum_mvc_mosaic" and needs_round_beam(region_weights):
            round_beam = join_round_beams(
                [channel[1]["gcf_xds"] for channel in channels if channel is not None],
                taylor_normalization_xds.image_channel.values,
            )
        config["setup_products"] |= make_functions_of_regions(
            img_xds,
            taylor_normalization_xds,
            region_weights,
            psf_region_size,
            primary_beam_limit,
            round_beam,
        )
    return img_xds, {
        "weight_sums_xds": weight_sums_xds,
        "config": config,
        "channels": channels,
        "tasks": tasks,
        "params": params,
        "options": {
            "imager": imager,
            "single_precision_image": single_precision_image,
            "gridder": gridder,
            **options,
        },
    }


def make_functions_of_regions(
    img_xds,
    taylor_normalization_xds,
    region_weights,
    psf_region_size,
    primary_beam_limit,
    round_beam=None,
):
    """The regions of an image and their functions, as a model update takes them. Also fits
    the clean beam."""
    point_spread_function_gaussian_fit_continuum(img_xds)
    regions_xds = make_regions(
        img_xds, psf_region_size, primary_beam_limit, taylor_normalization_xds
    )
    functions = [
        make_taylor_region_functions(
            region_weights,
            regions_xds,
            region,
            taylor_normalization_xds,
            img_xds,
            round_beam,
        )
        for region in range(regions_xds.sizes["region"])
    ]
    cell = [np.diff(img_xds[axis].values[:2]).item() for axis in ("l", "m")]
    install_taylor_regions(
        img_xds,
        regions_xds,
        psf_region_size,
        [len(factor) for _, factor in functions],
        [largest_side_lobe_of_terms(*of_region, cell) for of_region in functions],
    )
    return {"regions_xds": regions_xds, "read_region": functions.__getitem__}


def add_up(sums, names):
    """The sums of the tasks, added as the reduction of a graph adds them."""
    total = sums[0]
    for other in sums[1:]:
        for name in names:
            total[name].values[...] += other[name].values
    return total


def update_residual(prepared, sky_xds=None):
    """The sums of a residual update over all image channels."""
    params, config = prepared["params"], prepared["config"]
    normalization = config["setup_products"]["taylor_normalization_xds"]
    single = prepared["options"]["single_precision_image"]
    sums = []
    for task in prepared["tasks"]:
        sums_xds = None
        for image_channel in task:
            ps_xdt, products = prepared["channels"][image_channel]
            _, img_xds = channels_of(list(ps_xdt.values()), params, image_channel)
            if sums_xds is None:
                sums_xds = make_taylor_sums(img_xds, normalization, single)
            residual_update_continuum_wide_field(
                ps_xdt,
                img_xds,
                sums_xds,
                params,
                {**products, "taylor_normalization_xds": normalization},
                sky_xds,
                processing_set_data_group_name="base",
                **prepared["options"],
            )
        sums.append(sums_xds)
    names = IMAGER.additive_variables(prepared["options"]["gridder"], False, False, {})
    return add_up(sums, names)


def add_residual(img_xds, prepared, sky_xds=None):
    """The residual update of a sky model, up to ``SKY_RESIDUAL`` in ``img_xds``."""
    sums_xds = update_residual(prepared, sky_xds)
    for name in sums_xds.data_vars:
        img_xds[name] = sums_xds[name]
    roles = sums_xds.attrs["data_groups"]["residual"]
    set_data_group_roles_xds(img_xds, "residual", roles)
    IMAGER.combine(img_xds, prepared["config"], {}, initialize_static_products=False)


def keep_in_memory():
    """The two functions of ``model_update_continuum_wide_field`` that keep the residual of
    before, for a run without files."""
    kept = {}
    return {
        "read_previous_residual": lambda rows: kept["residual"][..., rows, :],
        "write_previous_residual": lambda residual: kept.update(
            residual=residual.copy()
        ),
    }


def imaging_cycle(
    img_xds,
    prepared,
    before=None,
    cycle_controls=None,
    clean_mask=None,
    **options,
):
    """A residual update and what follows it, in the order of the graph of the application.

    ``before`` is what the call before has returned, ``None`` for the first one, and
    ``options`` are arguments of ``model_update_continuum_wide_field``, with the two of
    :func:`keep_in_memory`, the same ones in all calls.
    """
    before = before or {}
    setup_products = prepared["config"]["setup_products"]
    normalization = setup_products["taylor_normalization_xds"]
    states = ("cycle_control_state", "imaging_dict", "auto_mask_state", "model_history")
    add_residual(img_xds, prepared, before.get("sky_xds"))
    if clean_mask is not None:
        install_clean_mask(img_xds, clean_mask)
    turn_taylor_residual(img_xds, normalization, True)
    return model_update_continuum_wide_field(
        img_xds,
        setup_products,
        before.get("sky_xds"),
        {**CYCLE_CONTROLS, **(cycle_controls or {})},
        **{name: before.get(name) for name in states},
        **options,
    )


def clean(img_xds, prepared, cycle_controls=None, clean_mask=None, **options):
    """Whole imaging cycles.

    ``img_xds`` and ``prepared`` are those of :func:`prepare` with the fit of the beam
    (``point_spread_function_gaussian_fit_continuum``), and ``options`` are arguments of
    ``model_update_continuum_wide_field``. Returns the last sky model, which belongs to the
    residual in ``img_xds``, and what the last call of :func:`imaging_cycle` has returned.
    """
    options |= keep_in_memory()
    result = {"outcome": None}
    while result["outcome"] != "converged":
        result = imaging_cycle(
            img_xds, prepared, result, cycle_controls, clean_mask, **options
        )
    normalization = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    turn_taylor_residual(img_xds, normalization, False)
    return result["sky_xds"], result


def restored_terms(img_xds, prepared, sky_xds):
    """The restored Taylor terms ``[taylor_term, polarization, l, m]``, in Jy/beam before the
    correction for the primary beam."""
    img_xds = img_xds.copy()
    img_xds.attrs = {**img_xds.attrs}
    IMAGER.install_model(img_xds, sky_xds)
    restore_taylor_sky(img_xds, prepared["config"]["setup_products"])
    return img_xds[img_xds.attrs["data_groups"]["restored"]["sky"]].values[0]


def errors_of_terms(img_xds, prepared, sky_xds, sources):
    """The largest error of the restored terms where the primary beam is above 0.1.

    ``[taylor_term, polarization]``, as a part of the brightest apparent source. The truth is
    the sky of ``sources`` with the same clean beam.
    """
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    found = restored_terms(img_xds, prepared, sky_xds)
    without_residual = img_xds.copy()
    residual = img_xds.SKY_RESIDUAL
    without_residual["SKY_RESIDUAL"] = residual.copy(data=np.zeros_like(residual))
    truth = restored_terms(without_residual, prepared, sky(img_xds, sources))
    error = np.abs(found - truth)[..., primary_beam > 0.1].max(axis=-1)
    return error / brightest_source(primary_beam, sources)


def true_restored_terms(img_xds, sources, with_primary_beam=True):
    """What the restored Taylor terms ``[taylor_term, polarization, l, m]`` of an image are for
    the sky of ``sources``, with Q and U relative to north at each pixel.

    ``sources`` are as for :func:`observe`. The clean beam keeps the angle of a source from
    the axis ``m``, so that from north changes across it: near a pole by a lot.
    """
    beam = img_xds.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values.reshape(-1, 3)[0]
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    terms = np.moveaxis([terms for _, terms in sources], 0, -1)
    images = np.zeros((*terms.shape[:2], *primary_beam.shape))
    for (pixel, _), of_source in zip(sources, np.moveaxis(terms, -1, 0), strict=True):
        factor = primary_beam[pixel] if with_primary_beam else 1.0
        images += (
            of_source[..., None, None] * factor * field.clean_beam(img_xds, pixel, beam)
        )
    axis_m = field.angle_of_axis_m(
        tuple(img_xds.coordinate_system_info["reference_direction"]["data"]),
        primary_beam.shape,
        abs(img_xds.l.values[1] - img_xds.l.values[0]),
    )
    linear = (images[:, 1] + 1j * images[:, 2]) * np.exp(2j * axis_m)
    images[:, 1], images[:, 2] = linear.real, linear.imag
    return images


def brightest_source(primary_beam, sources):
    """The largest flux density at the reference frequency times the primary beam (Jy)."""
    return max(primary_beam[pixel] * terms[0][0] for pixel, terms in sources)


def sky(img_xds, sources=SOURCES):
    """The sky of :func:`observe` in the pixels of an image."""
    terms = np.array([terms for _, terms in sources], dtype=np.float64)
    i_l, i_m = np.array([pixel for pixel, _ in sources], dtype=np.int32).T
    return xr.Dataset(
        {
            "L_INDEX": ("pixel", i_l),
            "M_INDEX": ("pixel", i_m),
            "SKY": (("pixel", "taylor_term", "polarization"), terms),
        },
        coords={
            "l": img_xds.l,
            "m": img_xds.m,
            "taylor_term": np.arange(terms.shape[1]),
            "polarization": list("IQUV"),
        },
        attrs={"coordinate_system_info": img_xds.attrs["coordinate_system_info"]},
    )
