"""How an imaging run was made, for its report: the grid, the w term and the limit of the
primary beam that follow from its parameters, the effects that it corrects, and the
samples beyond the uv grid."""

from __future__ import annotations

import numpy as np

_ARCSEC = 180.0 / np.pi * 3600.0
# At most so many beam models are named in the summary.
_MAX_NAMES = 4
# The elements of the 4x4 Mueller matrix that take each correlation to itself. The others
# have leakage.
_WITHOUT_LEAKAGE = (0, 5, 10, 15)
# Below a table with the rows of correction_rows.
NOT_CORRECTED = (
    "No run corrects smearing in channel and time, the motion of the beams within an "
    "integration, Faraday rotation in the ionosphere, errors of the beam models and of "
    "the calibration, or sources that change."
)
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
    "direct_fourier_transform": "direct Fourier transform, without a grid",
}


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
    "support"}`` (the gridder's class; the last three for a gridded run with an
    image grid), or None without them."""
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
    return grid


def derived_parameters(parameters, grid):
    """The image grid, the imaging transform, the w term, the uv grid and the model
    visibilities of the run, worked out from its parameters."""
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
            f'{size[0]} x {size[1]} pixels of {cell[0] * _ARCSEC:.6g}" x '
            f"{cell[1] * _ARCSEC:.6g}\", {size[0] * cell[0] * _ARCSEC / 60:.4g}' x "
            f"{size[1] * cell[1] * _ARCSEC / 60:.4g}'"
        )
    if grid["dft"]:
        derived["imaging transform"] = (
            "the direct Fourier transform (gridder 'direct_fourier_transform'): "
            "every sample, no uv grid"
        )
        derived["w term"] = "applied (the exact transform)"
    else:
        has_beam = grid["gridder"].applies_beam
        if has_beam:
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
            derived["uv grid"] = (
                f"{grid['n_uv'][0]} x {grid['n_uv'][1]} cells (fft_padding "
                f"{image_params.get('fft_padding', 1.2)}); the samples within "
                f"|u| < {u_limit / 1e3:.6g} and |v| < {v_limit / 1e3:.6g} kilo "
                "wavelengths are gridded"
                + (" for the point spread function" if has_beam else "")
            )
    if image_params.get("n_taylor_terms") is not None:
        reference = f"{float(image_params['reference_frequency']) / 1e9:.9g} GHz"
        derived["Taylor terms"] = (
            f"{image_params['n_taylor_terms']}, the factors of the powers of x = "
            f"(frequency - {reference}) / {reference}"
        )
    if parameters.get("beam_models") is not None:
        derived["model visibilities"] = (
            "through the beam models of the antennas, with the w term: the direct sum over "
            "the pixels of the sky model, or for its faint pixels the degridder "
            "(visibility_prediction_params)"
        )
    return derived


def node_task_timing_phases(grid, phases=None):
    """The phase layout of the node task timing: ``phases``, by default those of the node
    task of a cube, with the steps of a gridder that makes the images itself named as
    such."""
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
    """The deconvolver in words, as ``"Asp (Coral)"``."""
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


def method_rows(images, parameters):
    """How the image was made, for the table of
    :func:`~astroviper.distributed_applications.imaging.reports_generation.imaging_report.add_summary`.

    Parameters
    ----------
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
    parameters : dict
        The arguments of the run.

    Returns
    -------
    list of tuple of str
        The quantity and its value.
    """
    gridder = parameters.get("gridder", "anti_alias")
    weights = parameters.get("imaging_weights_params") or {}
    weighting = str(weights.get("weighting", "natural"))
    if weighting.startswith("briggs"):
        weighting = weighting.replace("briggs", "Briggs", 1)
        if "robust" in weights:
            weighting = f"{weighting}, robust {weights['robust']:g}"
    if parameters.get("clean_mask") is not None:
        mask = f"given: {parameters['clean_mask']}"
    elif parameters.get("auto_mask_params") is not None:
        mask = "automatic (auto_mask_params)"
    else:
        mask = f"none: where the primary beam is above {images.primary_beam_limit:g}"
    continuum = []
    if images.axis == "taylor_term":
        mode = parameters.get("continuum_mode", "mvc")
        continuum = [("Continuum", _CONTINUUM_MODES[mode])]
    return [
        *continuum,
        ("Transform", _GRIDDER_NAMES.get(gridder, str(gridder))),
        ("Weights", weighting),
        ("Deconvolver", deconvolver_text(parameters)),
        ("Clean mask", mask),
    ]


def correction_rows(images, parameters, grid, measurement_equation=None):
    """Which effects of the instrument the run corrected, for the table of
    :func:`~astroviper.distributed_applications.imaging.reports_generation.imaging_report.add_summary`.

    The effects and their order are the same for all runs, so that the rows of two runs
    can be compared. :data:`NOT_CORRECTED` names the effects that no run corrects.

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

    Returns
    -------
    list of tuple of str
        The effect, and "corrected" or "not corrected" with some words on how, or why
        there is nothing to correct.
    """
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
                return f"{text}, as far as it is in the {name}"
            if any(effect in of_model for of_model in effects):
                return text
            return f"not in the {name}"

        each = "for each antenna and integration"
        texts = {
            "w term": "corrected, exactly for each baseline and pixel in the prediction"
            + ("" if gridder_has_w_term else "; the gridder leaves it out"),
            "Primary beam": f"corrected at each frequency, with {_models_text(models)}; "
            + (
                "the restored image is divided by the primary beam"
                if images.corrected
                else "the images are the sky times the primary beam"
            ),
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
    return list(texts.items())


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


def primary_beam_limit(parameters):
    """The level of the primary beam down to which the run images the sky."""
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
    # The imager takes 0.2 for the corrected image if there is no limit.
    return float(controls.get("primary_beam_limit") or 0.2)


def add_uv_grid_coverage(document, return_dict, grid):
    """The samples beyond the uv grid, which the gridders leave out (the
    ``uv_grid_*`` columns of the node task timing of a run with a report)."""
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
    frame = return_dict.get("timing_node_tasks")
    columns = [
        "uv_grid_samples",
        "uv_grid_samples_outside",
        "uv_grid_weight",
        "uv_grid_weight_outside",
    ]
    if frame is None or not set(columns) <= set(frame.columns):
        document.note(
            "The samples beyond the uv grid were not counted (the node tasks "
            "count them for a report)."
        )
        return
    samples, outside, weight, weight_outside = frame[columns].sum().to_numpy(float)
    limit = ""
    if grid is not None and "n_uv" in grid:
        u_limit, v_limit = uv_grid_limit(
            grid["cell_size"], grid["n_uv"], grid["support"]
        )
        limit = (
            f" (|u| < {u_limit / 1e3:.6g}, |v| < {v_limit / 1e3:.6g} kilo "
            "wavelengths at this cell)"
        )
    if not outside:
        document.text(
            f"Every one of the {int(samples):,} samples lies on the uv grid{limit}."
        )
        return
    text = (
        f"{int(outside):,} of {int(samples):,} samples ({outside / samples:.3%}), "
        f"{weight_outside / weight:.3%} of the imaging weight, lie beyond the uv "
        f"grid{limit} and were left out of the image and the point spread "
        "function: the beam is broader than the data's."
    )
    uv_max = (
        frame["uv_grid_uv_max"].max() if "uv_grid_uv_max" in frame.columns else None
    )
    if uv_max and grid is not None and "n_uv" in grid:
        # The cell at which the farthest sample is gridded (same grid size).
        keep = largest_cell(uv_max, grid["n_uv"], grid["support"])
        text += (
            f" The samples reach {uv_max / 1e3:.6g} kilo wavelengths: a cell of at "
            f'most {keep * _ARCSEC:.4g}" keeps them all.'
        )
    document.note(text)
