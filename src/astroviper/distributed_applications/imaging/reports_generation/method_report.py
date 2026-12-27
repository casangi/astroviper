"""How an imaging run was made, for its report: the grid, the w term and the limit of the
primary beam that follow from its parameters, the effects that it corrects, its beam
models, and the samples beyond the uv grid."""

from __future__ import annotations

import numpy as np

_ARCSEC = 180.0 / np.pi * 3600.0
_ARCMIN = 180.0 / np.pi * 60.0
# At most so many beam models are named in the summary.
_MAX_NAMES = 4
# The elements of the 4x4 Mueller matrix that take each correlation to itself. The others
# have leakage.
_WITHOUT_LEAKAGE = (0, 5, 10, 15)
# Below a table with the rows of correction_rows.
NOT_CORRECTED = (
    "No run corrects Faraday rotation in the ionosphere, errors of the beam models and of "
    "the calibration, or sources that change."
)
# The width of the beam of an antenna at half power, in wavelengths over the diameter of its
# dish: 1.02 for the VLA, 1.13 for ALMA.
_WIDTH_OF_A_BEAM = 1.1
_DECONVOLVER_NAMES = {
    "hogbom": "Högbom CLEAN (hogbom)",
    "hogbom_many_threads": "Högbom CLEAN (hogbom_many_threads)",
    "mtmfs": "multi-term CLEAN (mtmfs)",
}
# How the channels of a continuum run become Taylor terms: {continuum_mode: text}.
_CONTINUUM_MODES = {
    "mvc": "MVC: the channels are imaged one by one, then joined to Taylor terms",
    "mfs": "MFS: all channels are gridded together, one uv grid for each Taylor term",
}
_GRIDDER_NAMES = {
    "anti_alias": "gridding with an anti-aliasing kernel",
    "w_projection": "w projection",
    "a_projection": "A projection: gridding with the beams of the antennas",
    "aw_projection": "AW projection: gridding with the beams of the antennas and the w "
    "term",
    "direct_fourier_transform": "direct Fourier transform, without a grid",
}
# The record of a run with beam models (return_dict["measurement_equation"]) in words:
# {entry: quantity}.
_ASSUMPTIONS = {
    "prediction": "Model visibilities",
    "gridder": "Transform",
    "beam_params": "Parameters of the beams",
    "data_effects": "Effects of measured data that the model visibilities have",
    "primary_beam": "Primary beam",
    "primary_beam_limit": "Limit of the primary beam",
    "polarization_frame": "Direction of Stokes Q and U",
    "polarization_threshold_fraction": "Lowest stop level of a Stokes plane",
    "pointing": "Directions of the antennas",
    "pointing_offset": "Pointings of the antennas",
    "parallactic_angle_correction": "Parallactic angle taken out of the data",
    "parallactic_angle_site": "Place of the parallactic angle",
    "largest_w_phase": "Largest phase of the w term",
    "sky_components": "Known sources taken out of the data",
    "tangent_point_ra_dec": "Tangent point of the image",
    "n_phase_center": "Phase centres whose beams reach the image",
    "n_time_outside_image": "Integrations whose beams do not reach the image",
    "n_psf_region": "Point spread functions",
}
_POINTINGS = {
    "pointing_table": "from the pointing table",
    "phase_center": "all at the phase centre",
}
_PLACES_OF_THE_ANGLE = {
    "antenna": "the one of each antenna",
    "array": "the middle of the array, for all antennas",
}
# A phase of the w term, in turns, that is only the rounding of the uvw coordinates: those
# with w = 0 have some 1e-16 left after the turn to the plane of the image.
_ROUNDING_OF_A_PHASE = 1e-9


# The step labels of the node task timing for a gridder that makes the images
# itself, its FFTs included: {timing key: label}.
_IMAGE_STEP_LABELS = {
    "T_prep_uv_sampling_grid": "image of the uv sampling (PSF)",
    "T_prep_fft_norm": "normalize (PSF)",
    "T_degrid": "predict (model->vis)",
    "T_fft_degrid": "fft (degrid; part of predict)",
    "T_uv_sampling_grid": "uv-sampling grid (not used)",
    "T_vis_grid": "image (vis->image)",
    "T_fft_grid": "normalize (image)",
}
# The same for the direct Fourier transform, which has no kernel and no FFT.
_DFT_STEP_LABELS = {
    "T_prep_gcf": "gcf kernel (not used by the DFT)",
    "T_prep_uv_sampling_grid": "DFT of the uv sampling (PSF)",
    "T_prep_fft_norm": "normalize (PSF)",
    "T_gcf": "gcf kernel (not used by the DFT)",
    "T_degrid": "DFT predict (model->vis)",
    "T_fft_degrid": "fft (degrid; not used by the DFT)",
    "T_uv_sampling_grid": "uv-sampling grid (not used by the DFT)",
    "T_vis_grid": "DFT image (vis->image)",
    "T_fft_grid": "normalize (image)",
}


def grid_of_run(parameters):
    """What the report needs of the run's imaging transform, from its
    parameters: ``{"gridder", "kernel", "dft": bool, "cell_size", "n_uv",
    "support", "is_of_psf"}`` (the gridder's class; the last ones for a gridded run with an
    image grid), or None without them. ``"is_of_psf"`` tells that the uv grid is only that
    of the point spread function: a gridder with the beams of the antennas has another one
    for the images.

    Parameters
    ----------
    parameters : dict or None
        The arguments of the run.
    """
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )

    if parameters is None:
        return None
    gridder = GRIDDERS[parameters.get("gridder", "anti_alias")]
    kernel = gridder.resolve_gridding_kernel_params(
        parameters.get("gridding_kernel_params")
    )
    grid = {"gridder": gridder, "dft": kernel is None, "kernel": kernel}
    image_params = parameters.get("image_params") or {}
    if not grid["dft"] and {"image_size", "cell_size"} <= set(image_params):
        grid["cell_size"] = tuple(
            float(cell) for cell in np.ravel(image_params["cell_size"])
        )
        grid["n_uv"] = tuple(
            int(n)
            for n in padded_grid_size(
                np.ravel(image_params["image_size"]),
                image_params.get("fft_padding", 1.2),
            )
        )
        grid["support"] = int(kernel["support"])
        grid["is_of_psf"] = gridder.applies_beam
    return grid


def derived_parameters(parameters, grid, measurement_equation=None):
    """The image grid, the imaging transform, the w term, the uv grid and the model
    visibilities of the run, worked out from its parameters and from the record of a run
    with beam models.

    Parameters
    ----------
    parameters : dict
        The arguments of the run.
    grid : dict or None
        From :func:`grid_of_run`.
    measurement_equation : dict, optional
        ``return_dict["measurement_equation"]``.
    """
    from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
        uv_grid_limit,
    )

    if parameters is None:
        return None
    derived = {}
    image_params = parameters.get("image_params") or {}
    if {"image_size", "cell_size"} <= set(image_params):
        size = [int(n) for n in np.ravel(image_params["image_size"])]
        cell = np.abs(np.asarray(image_params["cell_size"], dtype=np.float64).ravel())
        derived["image"] = (
            f"{size[0]} x {size[1]} pixels of {cell[0] * _ARCSEC:.6g} x "
            f"{cell[1] * _ARCSEC:.6g} arcsec, {size[0] * cell[0] * _ARCMIN:.4g} x "
            f"{size[1] * cell[1] * _ARCMIN:.4g} arcmin"
        )
    if grid["dft"]:
        derived["imaging transform"] = (
            "the direct Fourier transform (gridder 'direct_fourier_transform'): "
            "every sample, no uv grid"
        )
        derived["w term"] = "applied (the exact transform)"
    else:
        if grid["gridder"].applies_beam:
            elements = grid["kernel"]["mueller_selection"]
            transform = "which gives the data " + (
                "the mean round power beam of the antennas"
                if elements is None
                else f"the elements {elements} of the Mueller matrix of their beams"
            )
        else:
            transform = "with the gridding kernel " + ", ".join(
                f"{key} {value}" for key, value in grid["kernel"].items()
            )
        derived["imaging transform"] = f"the {grid['gridder'].name} gridder {transform}"
        derived["w term"] = (
            "applied, to the error of the gridding kernel"
            if grid["gridder"].applies_w_term
            else "not corrected (the gridder takes no w term)"
        )
        if "n_uv" in grid:
            u_limit, v_limit = uv_grid_limit(
                grid["cell_size"], grid["n_uv"], grid["support"]
            )
            name = "uv grid"
            if grid["is_of_psf"]:
                name = "uv grid of the point spread function"
            derived[name] = (
                f"{grid['n_uv'][0]} x {grid['n_uv'][1]} cells (fft_padding "
                f"{image_params.get('fft_padding', 1.2)}); the samples within "
                f"|u| < {u_limit / 1e3:.6g} and |v| < {v_limit / 1e3:.6g} thousand "
                "wavelengths are gridded"
            )
    if image_params.get("n_taylor_terms") is not None:
        reference = f"{float(image_params['reference_frequency']) / 1e9:.9g} GHz"
        derived["Taylor terms"] = (
            f"{image_params['n_taylor_terms']}, the factors of the powers of x = "
            f"(frequency - {reference}) / {reference}"
        )
    if measurement_equation is not None:
        derived["model visibilities"] = (
            f"{measurement_equation['prediction']}, through the beam models of the "
            "antennas, with the w term"
        )
    return derived


def node_task_timing_phases(grid, phases=None):
    """The phase layout of the node task timing: ``phases``, by default those of the node
    task of a cube, with the steps of a gridder that makes the images itself named as
    such.

    Parameters
    ----------
    grid : dict or None
        From :func:`grid_of_run`.
    phases : list, optional
    """
    from astroviper.processing_functions.imaging.utils import IMAGING_TIMING_PHASES

    phases = phases or IMAGING_TIMING_PHASES
    if grid is None or "sky" not in grid["gridder"].grid_roles:
        return phases
    labels = _DFT_STEP_LABELS if grid["dft"] else _IMAGE_STEP_LABELS
    return [
        (
            title,
            total_key,
            [(labels.get(key, label), key) for label, key in steps],
        )
        for title, total_key, steps in phases
    ]


def deconvolver_text(parameters):
    """The deconvolver in words, as ``"Asp (Coral)"``.

    Parameters
    ----------
    parameters : dict
        The arguments of the run.
    """
    deconvolver = parameters.get("deconvolver", "hogbom")
    if deconvolver == "asp":
        controls = parameters.get("cycle_control_params") or {}
        # Coral takes components with the shape of the residual, too.
        return "Asp (Coral)" if controls.get("asp_residual_components", True) else "Asp"
    text = _DECONVOLVER_NAMES.get(deconvolver, str(deconvolver))
    scales = (parameters.get("cycle_control_params") or {}).get("scales")
    if deconvolver == "mtmfs" and scales is not None:
        text += f", scales {', '.join(f'{scale:g}' for scale in scales)} pixels"
    return text


def _automatic_mask_text(parameters):
    """The thresholds of the automatic mask in words, and which signs it takes."""
    from astroviper.processing_functions.image_analysis.make_auto_mask import (
        SIDELOBE_THRESHOLD,
        complete_auto_mask_params,
    )

    params = complete_auto_mask_params(
        parameters["auto_mask_params"],
        wide_field=parameters.get("beam_models") is not None,
    )
    times = "\N{MULTIPLICATION SIGN}"
    negative_threshold = params["negative_threshold"]
    if negative_threshold is None:
        signs = "positive emission in I, both signs in Q, U and V"
    elif negative_threshold:
        signs = f"negative emission above {negative_threshold:g} {times} the noise, too"
    else:
        signs = "only positive emission"
    sidelobe_threshold, residual = params["sidelobe_threshold"], "largest residual"
    if sidelobe_threshold is None:
        # Then the residual is the largest one of the signs that the mask takes.
        sidelobe_threshold = SIDELOBE_THRESHOLD
        if negative_threshold is None:
            residual += " (in Stokes I of the largest positive one)"
        elif not negative_threshold:
            residual = "largest positive residual"
    return (
        f"automatic: what is above {params['noise_threshold']:g} {times} the noise and "
        f"above {sidelobe_threshold:g} {times} the largest sidelobe of the {residual}, "
        f"grown down to {params['low_noise_threshold']:g} {times} the noise; {signs}"
    )


def method_rows(images, parameters, is_deconvolved=True):
    """How the image was made, for the table of
    :func:`~astroviper.distributed_applications.imaging.reports_generation.summary_report.add_summary`.

    Parameters
    ----------
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
    parameters : dict
        The arguments of the run.
    is_deconvolved : bool, optional
        An image of the data as they are has neither a deconvolver nor a clean mask, though
        the arguments of its run name them.

    Returns
    -------
    list of tuple of str
        The quantity and its value, which is empty if there is nothing to tell.
    """
    gridder = parameters.get("gridder", "anti_alias")
    weights = parameters.get("imaging_weights_params") or {}
    weighting = str(weights.get("weighting", "natural"))
    if weighting.startswith("briggs"):
        weighting = weighting.replace("briggs", "Briggs", 1)
        if "robust" in weights:
            weighting = f"{weighting}, robust {weights['robust']:g}"
    deconvolver, levels = deconvolver_text(parameters), _levels_text(parameters)
    if not is_deconvolved:
        deconvolver = mask = "none"
        levels = ""
    elif parameters.get("clean_mask") is not None:
        mask = f"given: {parameters['clean_mask']}"
    elif parameters.get("auto_mask_params") is not None:
        mask = _automatic_mask_text(parameters)
    else:
        mask = f"none: {searched_area(parameters)}"
    continuum = []
    if images.axis == "taylor_term":
        mode = parameters.get("continuum_mode", "mvc")
        continuum = [("Continuum", _CONTINUUM_MODES[mode])]
    return [
        *continuum,
        ("Transform", _GRIDDER_NAMES.get(gridder, str(gridder))),
        ("Weights", weighting),
        ("Deconvolver", deconvolver),
        ("Levels of a model update", levels),
        ("Clean mask", mask),
    ]


def _levels_text(parameters):
    """Down to which parts of the largest residual one model update cleans, in words."""
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        complete_cycle_control_params,
    )

    controls = complete_cycle_control_params(
        parameters.get("cycle_control_params") or {},
        wide_field=parameters.get("beam_models") is not None,
        deconvolver=parameters.get("deconvolver", "hogbom"),
    )
    if controls.get("refinement_fraction") is None:
        return "one level"
    return (
        f"two: at least {controls['min_psf_fraction']:g} of the largest residual for new "
        f"sources, {controls['refinement_fraction']:g} for the point sources that the "
        "model has"
    )


def correction_rows(
    images, parameters, grid, measurement_equation=None, run_input=None
):
    """Which effects of the instrument the run corrected, for the table of
    :func:`~astroviper.distributed_applications.imaging.reports_generation.summary_report.add_summary`.

    The effects and their order are the same for all runs, so that the rows of two runs
    can be compared; a mosaic has two more. The last rows are those of measured data
    (:func:`~astroviper.processing_functions.imaging.utils.data_effect_rows.data_effect_rows`).
    :data:`NOT_CORRECTED` names the effects that no run corrects.

    Parameters
    ----------
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
    parameters : dict
        The arguments of the run.
    grid : dict
        Of :func:`grid_of_run`.
    measurement_equation : dict, optional
        The attribute of the image of a run with beam models of the antennas
        (:func:`~astroviper.processing_functions.imaging.config_check.wide_field.check_wide_field_data`).
    run_input : astroviper.distributed_applications.imaging.reports_generation.input_report.RunInput, optional
        For the sizes of the effects of measured data.

    Returns
    -------
    list of tuple of str
        The effect, and "corrected" or "not corrected" with some words on how, or why
        there is nothing to correct.
    """
    from astroviper.distributed_applications.reports.figure_style import number_text

    gridder_has_w_term = grid["dft"] or grid["gridder"].applies_w_term
    has_polarization = bool({"Q", "U"} & set(images.stokes))
    if measurement_equation is None:
        beam = _round_beam_text(parameters.get("primary_beam_params"))
        primary_beam = (
            f"not corrected in the visibilities; the restored image is divided by {beam}"
            if images.corrected
            else f"not corrected: the images are the sky times {beam}"
        )
        if images.axis == "taylor_term":
            primary_beam = _beam_of_taylor_terms_text(images, parameters, beam)
        texts = {
            "w term": "not corrected",
            "Primary beam": primary_beam,
            "Squint": "not corrected",
            "Off-axis leakage": "not corrected",
            "Beam rotation": "not corrected",
            "Pointing of the antennas": "not corrected",
            "Direction of Q and U": "not corrected",
        }
        if grid["dft"]:
            texts["w term"] = "corrected, exactly for each baseline and pixel"
        elif gridder_has_w_term:
            texts["w term"] = "corrected by the gridder, to the error of its kernel"
    else:
        models = measurement_equation["beam_models"]
        name = "beam model" if len(models) == 1 else "beam models"
        effects = [model.get("effects") for model in models]

        def of_models(effect, text):
            """``text``, if the beam models have the effect."""
            if None in effects:  # an older run did not record them
                return f"{text}, as far as it is in the beam models"
            if any(effect in of_model for of_model in effects):
                return text
            return f"not in the {name}"

        each = "for each antenna and integration"
        w_term = "corrected, exactly for each baseline and pixel in the prediction"
        if "degridder" in measurement_equation.get("prediction", ""):
            w_term = (
                "corrected in the prediction, exactly for the brightest pixels of the "
                "sky model and by the degridder for the others"
            )
        if not gridder_has_w_term:
            w_term += "; the gridder leaves it out"
        turns = measurement_equation.get("largest_w_phase")
        if turns is not None and turns < _ROUNDING_OF_A_PHASE:
            w_term = "none: its phase is 0 in all data"
        elif turns is not None:
            w_term += f"; its largest phase is {number_text(turns, 3)} turns"
        texts = {
            "w term": w_term,
            "Primary beam": _beam_of_models_text(images, models),
            "Squint": of_models("squint", "corrected, with a beam for each receptor"),
            "Off-axis leakage": of_models(
                "leakage", _leakage_text(parameters.get("beam_params"), images.stokes)
            ),
            "Beam rotation": of_models(
                "rotation", f"corrected, with the parallactic angle {each}"
            ),
            "Pointing of the antennas": "not corrected: all antennas at the phase centre"
            if parameters.get("pointing") == "phase_center"
            else f"corrected, from the pointing table, {each}",
            "Direction of Q and U": "corrected, to north at each pixel"
            if {"Q", "U"} <= set(images.stokes)
            else "corrected in part: the turn to north needs both Q and U",
        }
    if not has_polarization:
        texts["Direction of Q and U"] = "no Q and U in the image"
    if images.phase_centers is not None:
        texts["Tangent planes of the pointings"] = (
            "corrected: u, v, w turned and the phases moved to the plane of the image"
        )
        texts["Point spread function of each place"] = _regions_text(
            measurement_equation or {}
        )
    return [
        *texts.items(),
        *_rows_of_measured_data(images, measurement_equation, run_input),
    ]


def _rows_of_measured_data(images, measurement_equation, run_input):
    """The effects of measured data: whether the model visibilities have each of them, and
    how much it changes the image of a source in these data if they do not."""
    from scipy.constants import speed_of_light

    from astroviper.processing_functions.imaging.utils.data_effect_rows import (
        data_effect_rows,
    )

    frequency = images.frequency
    if images.data_frequency is not None:
        frequency = images.data_frequency
    frequency = float(np.mean(frequency))
    of_data = dict.fromkeys(
        (
            "channel_width",
            "integration_time",
            "longest_baseline",
            "distance",
            "beam_width",
            "pointing_motion",
        )
    )
    if (
        run_input is not None
        and run_input.dish_diameter is not None
        and np.isfinite(run_input.longest_baseline)
    ):
        width = _WIDTH_OF_A_BEAM * speed_of_light / frequency / run_input.dish_diameter
        farthest = np.hypot(np.abs(images.l).max(), np.abs(images.m).max())
        of_data = {
            "channel_width": run_input.channel_width,
            "integration_time": run_input.integration_time,
            "longest_baseline": run_input.longest_baseline,
            # The beams reach about one width far. In a mosaic the sources are nearer.
            "distance": min(width, float(farthest))
            if images.phase_centers is None
            else 0.42 * width,
            "beam_width": width,
            "pointing_motion": run_input.pointing_motion,
        }
    data_effects = (measurement_equation or {}).get("data_effects")
    return [
        (row["name"], ". ".join(filter(None, (row["state"], row["text"]))))
        for row in data_effect_rows(data_effects, frequency, **of_data)
    ]


def _regions_text(measurement_equation):
    """The point spread functions of the model updates of a mosaic, in words."""
    n_regions = measurement_equation.get("n_psf_region", 1)
    if n_regions == 1:
        return "not corrected in the model updates: one for the whole image"
    size = _square_text(measurement_equation["psf_region_size"])
    return (
        f"corrected in the model updates, with one for each of {n_regions} regions of "
        f"{size}"
    )


def _beam_of_taylor_terms_text(images, parameters, beam):
    """How a continuum run treats the primary beam ``beam`` of all antennas, in words."""
    if parameters.get("continuum_mode", "mvc") == "mvc":
        return (
            f"corrected at each frequency in the fit of the Taylor terms, with {beam}; "
            + (
                "the restored image is divided by the mean of these beams"
                if images.corrected
                else "the images are the sky times the mean of these beams"
            )
        )
    if images.corrected:
        return (
            "not corrected in the visibilities; the restored image is divided by the "
            f"Taylor terms of {beam}"
        )
    return f"not corrected: the images are the sky times {beam}"


def _round_beam_text(primary_beam_params):
    """The primary beam of a run without beam models of the antennas, in words."""
    params = primary_beam_params or {}
    model = params.get("beam_model", {})
    # The beam of the telescope "vla" and a model that is not a dictionary are polynomials.
    is_airy_disk = (
        params.get("telescope") != "vla"
        and isinstance(model, dict)
        and model.get("func", "airy") != "none"
    )
    return f"one {'Airy disk' if is_airy_disk else 'round beam'} for all antennas"


def _beam_of_models_text(images, models):
    """How a run with beam models of the antennas treats the primary beam, in words."""
    # The name of a model of a dish is its function and its diameter.
    if all(model["name"].split(",")[0] == "none" for model in models):
        return "none: the beam of the antennas is 1 everywhere"
    return f"corrected at each frequency, with {_models_text(models)}; " + (
        "the restored image is divided by the primary beam"
        if images.corrected
        else "the images are the sky times the primary beam"
    )


def _models_text(models):
    """The number of the beam models of the antennas and their names."""
    names = list(dict.fromkeys(model["name"] for model in models))
    if len(names) > _MAX_NAMES:
        names[_MAX_NAMES:] = [f"{len(names) - _MAX_NAMES} others"]
    names = ", ".join(names)
    if len(models) == 1:
        return f"one beam model for all antennas ({names})"
    return f"{len(models)} beam models for the antennas ({names})"


def _leakage_text(beam_params, stokes):
    """How a run corrected the leakage of its beam models, in words."""
    from astroviper.processing_functions.imaging.config_check.wide_field import (
        resolve_imaging_beam_params,
    )

    terms = resolve_imaging_beam_params(beam_params)["mueller_selection"]
    if len(stokes) < 4:
        return "not corrected: that needs Stokes I, Q, U and V in the image"
    if np.isin(terms, _WITHOUT_LEAKAGE).all():
        return "not corrected: only the Mueller terms without leakage"
    if len(terms) < 16:
        return f"corrected in part, with {len(terms)} of the 16 Mueller terms"
    return "corrected, with all 16 Mueller terms"


def add_measurement_equation(document, images, measurement_equation):
    """The beam models of the antennas and what the imaging with them assumed, in words.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
    measurement_equation : dict
        ``return_dict["measurement_equation"]``
        (:func:`~astroviper.processing_functions.imaging.config_check.wide_field.check_wide_field_data`).
        An entry that this function does not know is written with its name.
    """
    import pandas as pd

    document.subsection("Beam models of the antennas")
    frequency = images.frequency
    if images.data_frequency is not None:
        frequency = images.data_frequency
    highest = float(np.max(frequency)) / 1e9
    rows = [
        _row_of_beam_model(model, highest)
        for model in measurement_equation["beam_models"]
    ]
    document.table(
        pd.DataFrame(rows).set_index("beam model"),
        caption=f"The radii are those at {highest:.6g} GHz, the highest frequency of the "
        "image, from the direction in which an antenna points.",
    )
    with document.fold("What the imaging with the beam models assumed", in_pdf=True):
        document.table(
            pd.DataFrame(
                _assumption_rows(images, measurement_equation), columns=["", "value"]
            ).set_index("")
        )


def _row_of_beam_model(model, frequency):
    """What the record tells of a beam model, the radii at ``frequency`` (GHz)."""
    from astroviper.distributed_applications.reports.figure_style import number_text

    def radius(name):
        if model[name] is None:
            return "without a limit"
        return number_text(model[name] / frequency * _ARCMIN, 3)

    row = {"beam model": model["number"], "name": model["name"]}
    if "n_antenna" in model:
        row["antennas"] = model["n_antenna"]
    if "effects" in model:
        row["effects"] = ", ".join(model["effects"]) or "none"
    row["known out to (arcmin)"] = radius("max_rad_1GHz")
    row["used out to (arcmin)"] = radius("largest_used_rad_1GHz")
    row["beyond its data"] = "extrapolated" if model["extrapolated"] else "not used"
    return row


def _assumption_rows(images, measurement_equation):
    """The entries of the record but for the beam models: ``[(quantity, value)]``."""
    from astropy.coordinates import SkyCoord

    from astroviper.distributed_applications.reports.figure_style import number_text
    from astroviper.distributed_applications.reports.report import parameter_text

    record = dict(measurement_equation)
    del record["beam_models"]
    # Parts of the rows of other entries.
    region_size = record.pop("psf_region_size", None)
    frame = record.pop("tangent_point_frame", None)
    if frame is None:
        frame = "icrs" if images.centre is None else images.centre[1]

    def direction(ra_dec):
        """In the frame of the image."""
        ra_dec = SkyCoord(*ra_dec, unit="rad", frame=frame)
        return f"{ra_dec.to_string('hmsdms', precision=2)} ({frame})"

    in_words = {
        "data_effects": lambda names: ", ".join(names) or "none",
        "gridder": lambda name: _GRIDDER_NAMES.get(name, name),
        "pointing": lambda name: _POINTINGS.get(name, name),
        "parallactic_angle_site": lambda name: _PLACES_OF_THE_ANGLE.get(name, name),
        "pointing_offset": lambda angle: (
            "90 % of them are at most "
            f"{number_text(angle * _ARCSEC, 3)} arcsec from the phase centre"
        ),
        "polarization_threshold_fraction": lambda part: (
            f"{part:g} of the highest one of the planes of a channel"
        ),
        "largest_w_phase": lambda turns: (
            f"{number_text(turns, 3)} turns, at the "
            "farthest pixel that the sky model can use"
        ),
        "sky_components": lambda sources: (
            "; ".join(
                f"{source['name'] or source['kind']} at {direction(source['ra_dec'])}, "
                f"{number_text(source['largest_flux'], 3)} Jy"
                for source in sources
            )
            or "none"
        ),
        "tangent_point_ra_dec": direction,
        "n_psf_region": lambda n_regions: (
            f"{n_regions} for the model updates, each for "
            f"a region of {_square_text(region_size)}"
        ),
    }
    return [
        (
            _ASSUMPTIONS.get(name, name.replace("_", " ").capitalize()),
            in_words[name](value)
            if name in in_words
            else (value if isinstance(value, str) else parameter_text(value)),
        )
        for name, value in record.items()
    ]


def _square_text(side):
    """``"2 x 2 arcmin"`` for the side of a square in radians."""
    from astroviper.distributed_applications.reports.figure_style import (
        angle_unit,
        number_text,
    )

    unit, factor = angle_unit(side)
    size = number_text(side * factor, 3)
    return f"{size} \N{MULTIPLICATION SIGN} {size} {unit}"


def _limit_of_the_search(parameters):
    """The level of the primary beam down to which a run without a clean mask seeks the
    emission; 0 for the whole image."""
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        complete_cycle_control_params,
    )

    parameters = parameters or {}
    if parameters.get("primary_beam_limit") is not None:  # of a continuum run
        return float(parameters["primary_beam_limit"])
    controls = complete_cycle_control_params(
        parameters.get("cycle_control_params") or {},
        wide_field=parameters.get("beam_models") is not None,
    )
    return float(controls.get("primary_beam_limit") or 0.0)


def searched_area(parameters):
    """Where a run without a clean mask seeks the emission, in words.

    Parameters
    ----------
    parameters : dict
        The arguments of the run.
    """
    limit = _limit_of_the_search(parameters)
    if not limit:
        return "the whole image"
    return f"where the primary beam is at or above {limit:g}"


def primary_beam_limit(parameters):
    """The level of the primary beam down to which an image is corrected for it, and the
    report compares it and seeks its sources: 0.2, as the imager takes it, for a run without
    a limit.

    Parameters
    ----------
    parameters : dict or None
        The arguments of the run.
    """
    return _limit_of_the_search(parameters) or 0.2


# The samples that the node tasks of a run with a report counted.
_UV_GRID_COLUMNS = [
    "uv_grid_samples",
    "uv_grid_samples_outside",
    "uv_grid_weight",
    "uv_grid_weight_outside",
]


def _uv_grid_samples(return_dict):
    """The sums of :data:`_UV_GRID_COLUMNS`, or ``None`` if they were not counted."""
    frame = return_dict.get("timing_node_tasks")
    if frame is None or not set(_UV_GRID_COLUMNS) <= set(frame.columns):
        return None
    return frame[_UV_GRID_COLUMNS].sum().to_numpy(float)


def n_samples_used(return_dict):
    """The visibilities that a run put on the uv grid, or ``None`` if it did not count
    them.

    Parameters
    ----------
    return_dict : dict
        Of the run.
    """
    found = _uv_grid_samples(return_dict)
    return None if found is None else int(found[0] - found[1])


def add_uv_grid_coverage(document, return_dict, grid):
    """The samples beyond the uv grid, which the gridders leave out (the
    ``uv_grid_*`` columns of the node task timing of a run with a report).

    Parameters
    ----------
    document : Report
    return_dict : dict
        Of the run.
    grid : dict or None
        From :func:`grid_of_run`.
    """
    from astroviper.distributed_applications.reports.figure_style import (
        limit_text,
        part_text,
    )
    from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
        largest_cell,
        uv_grid_limit,
    )

    document.subsection("uv grid")
    if grid is not None and grid["dft"]:
        document.text(
            "The direct Fourier transform images every sample: no uv grid "
            "leaves samples out."
        )
        return
    found = _uv_grid_samples(return_dict)
    if found is None:
        document.note(
            "The samples beyond the uv grid were not counted: only a run that makes a "
            "report counts them."
        )
        return
    samples, outside, weight, weight_outside = found
    limit = ""
    if grid is not None and "n_uv" in grid:
        u_limit, v_limit = uv_grid_limit(
            grid["cell_size"], grid["n_uv"], grid["support"]
        )
        limit = (
            f" (|u| < {u_limit / 1e3:.6g}, |v| < {v_limit / 1e3:.6g} thousand "
            "wavelengths at this cell)"
        )
    if not outside:
        document.text(
            f"Every one of the {int(samples):,} samples lies on the uv grid{limit}."
        )
        return
    left_out = "the image and the point spread function"
    if grid is not None and grid.get("is_of_psf"):
        left_out = "the point spread function"
    text = (
        f"{int(outside):,} of {int(samples):,} samples ({part_text(outside / samples)}), "
        f"{part_text(weight_outside / weight)} of the imaging weight, lie beyond the uv "
        f"grid{limit} and were left out of {left_out}: the beam is broader than the "
        "data's."
    )
    frame = return_dict["timing_node_tasks"]
    uv_max = (
        frame["uv_grid_uv_max"].max() if "uv_grid_uv_max" in frame.columns else None
    )
    if uv_max and grid is not None and "n_uv" in grid:
        # At the same size of the grid.
        cell = largest_cell(uv_max, grid["n_uv"], grid["support"])
        text += (
            f" The samples reach {uv_max / 1e3:.6g} thousand wavelengths: a cell of at "
            f"most {limit_text(cell * _ARCSEC)} arcsec keeps them all."
        )
    document.note(text)
