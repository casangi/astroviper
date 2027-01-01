"""The section of a report on the convergence of the deconvolution, and what the summary
tells of the work of a run."""

from __future__ import annotations

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
    MAX_CHANNELS_IN_TABLES,
    MAX_CHANNELS_WITH_IMAGES,
    SOURCES_PER_FIGURE,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    MAX_SOURCES,
    all_text,
    and_text,
    plane_name,
    planes_text,
    sentence,
    span_text,
    times_noise_text,
)

# The planes of the figures of the imaging cycles and of the fit, and of the table of the
# first residual: about this many, of channels spread over the band.
MAX_CONVERGENCE_PLANES = 24
MAX_FIRST_RESIDUAL_PLANES = 8
MAX_FIT_LINES = 24
# At most this many planes of the deconvolution record in the tables and printed; beyond
# them, the worst and the median. At most so many planes are listed for the few readers
# who need all of them.
MAX_RECORD_PLANES = 12
MAX_LISTED_PLANES = 64

# Why the deconvolution of a plane ended, and why a model update did, in words:
# {stop code: text} (astroviper.processing_functions.imaging.utils.cycle_control).
_IMAGING_STOP_TEXTS = {
    0: "not finished",
    1: "limit of the iterations reached",
    2: "threshold reached",
    4: "nothing left to subtract",
    5: "diverged",
    7: "no pixel in the mask",
    9: "limit of the cycles reached",
    10: "the residual looks like noise",
}
_MODEL_UPDATE_STOP_TEXTS = {
    0: "did not run",
    1: "iteration limit of the cycle",
    2: "threshold of the cycle",
    4: "divergence",
    5: "test of the deconvolver itself",
}


# Of a run with beam models, which turns Q and U after the cycles.
_AXES_OF_THE_RECORD = (
    "Q and U of the record of the deconvolution refer to the axis m of the image, those "
    "of the images and of their statistics to north at each pixel."
)


def _threshold(parameters, shape):
    """The run's threshold ``[n_frequency, n_stokes]`` from its
    ``cycle_control_params`` (a number, one per Stokes plane or one per
    plane), or None."""
    controls = (parameters or {}).get("cycle_control_params") or {}
    try:
        return np.broadcast_to(
            np.asarray(controls["threshold"], dtype=np.float64), shape
        ).copy()
    except (KeyError, TypeError, ValueError):
        return None


def threshold_of_plane(parameters, images, channel, stokes):
    """The brightness in Jy/beam down to which a run deconvolved a plane, ``None`` without
    such a threshold.

    Parameters
    ----------
    parameters : dict or None
        The arguments of the run.
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
    channel : int
        That of Taylor terms does not count.
    stokes : str
    """
    n_channels = images.n_channels if images.axis == "frequency" else 1
    threshold = _threshold(parameters, (n_channels, len(images.stokes)))
    if threshold is None:
        return None
    row = channel if images.axis == "frequency" else 0
    value = float(threshold[row, images.stokes.index(stokes)])
    return value if value > 0 else None


def _name_of_the_area(parameters):
    """What the pixels are called in which a run sought the emission."""
    parameters = parameters or {}
    masks = (parameters.get(name) for name in ("clean_mask", "auto_mask_params"))
    return "cleaned area" if all(mask is None for mask in masks) else "mask"


def _threshold_text(parameters, threshold):
    """What a reader must know of the threshold in the table of the planes: a plane may end
    a little above it."""
    from astroviper.processing_functions.imaging.utils.cycle_control_heuristics import (
        THRESHOLD_TOLERANCE,
    )

    if threshold is None:
        return ""
    if not np.any(threshold > 0):
        return " The run had no threshold (0)."
    controls = parameters["cycle_control_params"]
    tolerance = controls.get("threshold_tolerance", THRESHOLD_TOLERANCE)
    above = f" or at most {100 * tolerance:g} % above it" if tolerance else ""
    return (
        " The threshold is that of the run; a plane has reached it when its largest "
        f"residual in the {_name_of_the_area(parameters)} is below it{above}."
    )


def _record(return_dict, images):
    """The deconvolution record of time 0, one row for each plane of the channels with
    data, or None. Its index holds the channel and the Stokes plane, of Taylor terms, which
    have one record, the Stokes plane only."""
    import pandas as pd

    from astroviper.processing_functions.imaging.utils import imaging_dict_to_dataframe

    deconvolution = return_dict.get("deconvolution")
    if not deconvolution:
        return None
    if "taylor_normalization_xds" in return_dict:
        # The shared plots have one value per Stokes plane and update.
        # Plot term 0 of the flux and the fit over all data channels.
        # The per-term tables read the complete record separately.
        deconvolution = {
            key: _continuum_history(fields) for key, fields in deconvolution.items()
        }
    record = imaging_dict_to_dataframe(deconvolution)
    record = record[record["time_index"] == 0]
    record = record[~record["chan"].isin(images.channels_without_data)]
    if record.empty:
        return None
    # The record of a plane without a model update has no label.
    record = record.assign(stokes=[images.stokes[int(pol)] for pol in record["pol"]])
    record = record.sort_values(["chan", "pol"])
    if images.axis == "taylor_term":
        record.index = pd.Index(record["stokes"].astype(str), name="Stokes")
    else:
        record.index = pd.MultiIndex.from_arrays(
            [record["chan"].astype(int), record["stokes"].astype(str)],
            names=["channel", "Stokes"],
        )
    return record


def _continuum_history(fields):
    result = dict(fields)
    for name in (
        "model_flux",
        "model_flux_positive",
        "model_flux_negative",
        "start_model_flux",
    ):
        if name in fields:
            result[name] = [np.ravel(value)[0] for value in fields[name]]
    for name in ("n_valid", "chi_squared"):
        if name in fields:
            result[name] = [np.sum(value) for value in fields[name]]
    return result


def _list(value):
    """A per-cycle field of the record as a float array (empty for none)."""
    if not isinstance(value, (list, tuple, np.ndarray)):
        return np.array([], dtype=np.float64)
    return np.asarray(
        [np.nan if entry is None else entry for entry in value], dtype=np.float64
    )


def _magnitude(value):
    """The absolute value of a number of the record, NaN for a plane that has none."""
    return np.nan if value is None else abs(float(value))


def _spread(record, limit, kept=()):
    """At most ``limit`` rows of ``record``, every Stokes plane of the
    channels taken evenly from first to last, and those of the channels ``kept``."""
    channels = np.unique(record["chan"])
    n_stokes = max(1, record["pol"].nunique())
    n_channels = max(1, limit // n_stokes)
    if len(channels) > n_channels:
        channels = channels[
            np.linspace(0, len(channels) - 1, n_channels).round().astype(int)
        ]
        channels = np.append(channels, np.asarray(kept, dtype=int))
    return record[record["chan"].isin(channels)]


def _telling_channels(record):
    """The channel whose model has the most flux and that with the largest residual at the
    end, of the first Stokes plane."""
    planes = record[record["pol"] == record["pol"].min()]
    channels = []
    for name, magnitude in (("model_flux", _last_abs), ("peakres_final", _magnitude)):
        if name not in planes:  # The record of a dirty image has no model.
            continue
        values = planes[name].map(magnitude).to_numpy(dtype=np.float64)
        if np.isfinite(values).any():
            channels.append(int(planes["chan"].iloc[int(np.nanargmax(values))]))
    return channels


def _of_plane(values, row, stokes):
    """The value of ``[n_channel, n_stokes]`` for the plane of a record row, or None."""
    try:
        return float(values[int(row["chan"]), stokes.index(str(row["stokes"]))])
    except (TypeError, IndexError, ValueError):
        return None


def _has_fit(row):
    """Whether a model update has fitted listed point sources to a plane."""
    return bool(np.any(_list(row.get("n_fitted_point_sources")) > 0))


def _idle_text(record, images):
    """The planes without an iteration and without a fit of listed point sources in words,
    ``""`` if there are none."""
    has_fit = np.array([_has_fit(row) for _, row in record.iterrows()], dtype=bool)
    idle = record[~(record["iter_total"] > 0) & ~has_fit]
    return ", ".join(
        plane_name(label)
        # The planes of all Taylor terms have one record.
        + (
            images.in_channels(sorted(of_label["chan"]))
            if images.frequency.size > 1
            else ""
        )
        for label, of_label in idle.groupby("stokes", sort=False)
    )


# The stop codes of a plane that is not finished, and what stopped it.
_DIVERGED = 5
_STOPPED_BY = {
    0: "were not finished",
    1: "stopped at the limit of the iterations",
    _DIVERGED: "diverged",
    9: "stopped at the limit of the cycles",
}


def open_planes_problem(return_dict, images):
    """A sentence on the planes whose deconvolution diverged, or stopped at a limit with more
    than noise in the area that it cleaned; ``""`` without one.

    Parameters
    ----------
    return_dict : dict
        Of the run.
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
    """
    record = _record(return_dict, images)
    if record is None or images.noise is None or "stop_code_imaging" not in record:
        return ""
    largest = np.array([_magnitude(value) for value in record["peakres_final"]])
    noise = np.array(
        [
            images.noise_of_residual(
                int(row["chan"]) if images.axis == "frequency" else 0,
                [str(row["stokes"])],
            )
            for _, row in record.iterrows()
        ]
    )
    # A plane of zeros has no noise.
    times_noise = np.full(largest.shape, np.nan)
    np.divide(largest, noise, out=times_noise, where=noise > 0)
    channel = record["chan"].to_numpy(int) * (images.axis == "frequency")
    # The pixels in which the largest residual was sought: those of the mask.
    n_pixels = np.full(len(record), len(images.l) * len(images.m))
    for number, pixels in enumerate(map(_list, record.get("masksum", []))):
        if pixels.size:
            n_pixels[number] = pixels[-1]
    texts = []
    n_channels = record["chan"].nunique()
    for code, what in _STOPPED_BY.items():
        is_open = (record["stop_code_imaging"] == code).to_numpy()
        if not np.isfinite(times_noise[is_open]).any():
            continue
        largest = np.nanmax(times_noise[is_open])
        limit = images.limit_of_noise(
            n_pixels[is_open, np.newaxis], channel[is_open], of_residual=True
        )
        is_noise = largest <= limit
        if is_noise and code != _DIVERGED:
            continue
        n_open = record["stokes"][is_open].value_counts()
        planes = []
        for count in sorted(set(n_open), reverse=True):
            text = planes_text([x for x in images.stokes if n_open.get(x) == count])
            if n_channels > 1:
                text += " of " + (
                    all_text(n_channels, "channels")
                    if count == n_channels
                    else f"{count} of the {n_channels} channels"
                )
            planes.append(text)
        texts.append(
            f"{and_text(planes)} {what}; the largest residual in the cleaned area is "
            f"{'' if is_noise else 'still '}{times_noise_text(largest)}"
            f"{', which noise alone can reach' if is_noise else ''}."
        )
    return " ".join(texts)


def deconvolution_sentence(return_dict, parameters, images):
    """How the image was deconvolved and why this ended, a sentence.

    Parameters
    ----------
    return_dict : dict
        Of the run.
    parameters : dict or None
        The arguments of the run.
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
    """
    from astroviper.distributed_applications.imaging.reports_generation.method_report import (
        deconvolver_text,
    )
    from astroviper.distributed_applications.reports.figure_style import count_text

    record = _record(return_dict, images)
    if record is None:
        return "The image is that of the data as they are, without a deconvolution."
    text = "Deconvolved"
    if parameters is not None:
        mask = "an automatic mask"
        if parameters.get("clean_mask") is not None:
            mask = "a given mask"
        elif parameters.get("auto_mask_params") is None:
            mask = "no mask"
        text += f" with {deconvolver_text(parameters)} and {mask}"
    cycles = record["n_cycles"].astype(int)
    span = span_text(cycles.min(), cycles.max())
    cycles = count_text(int(span), "cycles") if span.isdigit() else f"{span} cycles"
    return f"{text} in {cycles}; it ended because: {_reasons_text(record)}."


def _add_cycles(document, record, threshold, stokes, images):
    """The figures of the imaging cycles: one for each channel of an image with few
    channels, else one with a row for each Stokes plane, or one for each Stokes plane if
    the mask changes."""
    from astroviper.distributed_applications.reports.report_plots import (
        plot_cycle_convergence,
    )

    n_channels = record["chan"].nunique()
    chosen = _spread(record, MAX_CONVERGENCE_PLANES, _telling_channels(record))
    planes = []
    for _, row in chosen.iterrows():
        start = _list(row.get("start_peakres"))
        channel = f"channel {int(row['chan'])}"
        if not start.size or not (row.get("iter_total") or _has_fit(row)):
            continue
        n_updates = start.size
        planes.append(
            {
                "stokes": str(row["stokes"]),
                "channel": channel,
                "peak": np.append(np.abs(start), _magnitude(row["peakres_final"])),
                "cycle_threshold": _list(row.get("threshold_per_cycle"))[:n_updates],
                "refinement_threshold": _list(
                    row.get("refinement_threshold_per_cycle")
                )[:n_updates],
                "threshold": _of_plane(threshold, row, stokes),
                "iterations": _list(row.get("iter_done"))[:n_updates],
                "model_flux": _list(row.get("model_flux"))[:n_updates],
                "mask_pixels": _list(row.get("masksum"))[:n_updates],
            }
        )
    mask_changes = any(len(set(plane["mask_pixels"])) > 1 for plane in planes)
    title = "The imaging cycles"
    spread = (
        " Channels that are spread over the band, that with the most flux in the model, "
        "and that with the largest residual at the end."
        if len(chosen) < len(record)
        else ""
    )
    explanation = None
    if "n_fitted_point_sources" in record:
        explanation = (
            "Iterations are the components that a model update puts on the pixels of the "
            "model; its flux also has the point sources that are fitted beside them."
        )
    # {ending of the name of the figure: (what it shows, its planes)}
    figures = {}
    if n_channels <= MAX_CHANNELS_WITH_IMAGES:
        for number in record["chan"].unique():
            of_channel = [p for p in planes if p["channel"] == f"channel {number}"]
            ending = f"_channel_{number}" if n_channels > 1 else ""
            figures[ending] = (sentence(images.channel_text(int(number))), of_channel)
    elif mask_changes:
        for label in dict.fromkeys(plane["stokes"] for plane in planes):
            of_label = [plane for plane in planes if plane["stokes"] == label]
            text = plane_name(label)
            figures["_" + text.lower().replace(" ", "_")] = (text, of_label)
    else:
        figures[""] = ("", planes)
    for ending, (subtitle, shown) in figures.items():
        if not shown:
            continue
        if spread:
            subtitle = f"{subtitle}.{spread}" if subtitle else spread.strip()
        document.figure(
            plot_cycle_convergence(
                shown, title, subtitle or None, explanation=explanation
            ),
            f"imaging_cycles{ending}",
        )
    idle = _idle_text(record, images)
    if idle:
        document.note(f"Not deconvolved (no iteration): {idle}.")


# The statistics of the first residual (the dirty image) and of the last one:
# (column, record field, index of its cycle: 0 the first, -1 the last, and whether it is a
# statistic of the pixels of the mask).
_FIRST_RESIDUAL_COLUMNS = (
    ("dirty image, peak", "start_peakres", 0, True),
    ("largest in the {area}", "start_max_in_mask", 0, True),
    ("smallest in the {area}", "start_min_in_mask", 0, True),
    ("rms in the {area}", "start_rms_in_mask", 0, True),
    ("rms outside", "start_rms_outside_mask", 0, False),
    ("last residual, peak", "peakres", -1, True),
    ("its rms in the {area}", "rms_in_mask", -1, True),
    ("its rms outside", "rms_outside_mask", -1, False),
)


def _has_mask(row, cycle):
    """Whether the mask of a plane had a pixel in a cycle: without one the record has 0
    for the statistics of its pixels. True if the record does not tell."""
    pixels = _list(row.get("masksum"))
    return not pixels.size or bool(pixels[cycle] > 0)


def _add_first_residual(document, parameters, record):
    """The statistics of the first residual (the dirty image) next to those
    of the last residual, plane by plane."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import (
        columns_in_one_unit,
    )

    record = _spread(record, MAX_FIRST_RESIDUAL_PLANES)
    rows = []
    for _, row in record.iterrows():
        values = []
        for _, field, cycle, is_of_mask in _FIRST_RESIDUAL_COLUMNS:
            of_cycles = _list(row.get(field))
            is_known = of_cycles.size and (not is_of_mask or _has_mask(row, cycle))
            values.append(of_cycles[cycle] if is_known else np.nan)
        rows.append(values)
    area = _name_of_the_area(parameters)
    names = [column.format(area=area) for column, *_ in _FIRST_RESIDUAL_COLUMNS]
    values = np.asarray(rows, dtype=np.float64).T
    frame = pd.DataFrame(
        columns_in_one_unit(dict(zip(names, values, strict=True))), index=record.index
    )
    document.table(
        frame.dropna(axis="columns", how="all"),
        caption="The first residual, which is the dirty image, against the last one."
        + (
            " The cleaned area is that in which the deconvolver sought the emission."
            if area != "mask"
            else ""
        )
        + (
            f" At most {MAX_FIRST_RESIDUAL_PLANES} planes, of channels spread over the "
            "band."
            if record["chan"].nunique() > 1
            else ""
        ),
    )
    with document.fold("How to get the dirty image"):
        document.text(
            "The imager keeps no dirty image. A run without iterations writes it as its "
            "residual."
        )


def _last(value):
    """The last entry of a per-cycle field of the record (NaN without one)."""
    values = _list(value)
    return float(values[-1]) if values.size else np.nan


def _last_abs(value):
    return abs(_last(value))


def _stop_text(description, code, descriptions):
    """The meaning of a stop code: the record's description, else the table's."""
    if isinstance(description, str) and description:
        return description
    try:
        return descriptions.get(int(code), "")
    except (TypeError, ValueError):
        return ""


def _worst_and_median(record):
    """The rows of the plane with the largest final residual and of the median plane of
    every Stokes parameter; all rows of a short record."""
    if len(record) <= MAX_RECORD_PLANES:
        return record
    picks = []
    for _, planes in record.groupby("stokes", sort=False):
        ordered = planes.assign(
            final=planes["peakres_final"].map(_magnitude)
        ).sort_values("final", kind="stable")
        picks += [ordered.index[-1], ordered.index[len(ordered) // 2]]
    return record.loc[list(dict.fromkeys(picks))]


def _deconvolution_table(record, threshold, noise, stokes):
    """Why and where the deconvolution of each plane ended, a table with a row for each
    plane."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import (
        columns_in_one_unit,
    )

    rows = [row for _, row in record.iterrows()]
    residuals = {
        "largest residual, start": [
            _magnitude(row.get("peakres_start")) if _has_mask(row, 0) else np.nan
            for row in rows
        ],
        "at the end": [
            _magnitude(row.get("peakres_final")) if _has_mask(row, -1) else np.nan
            for row in rows
        ],
        "at the end, whole image": [
            _last_abs(row.get("peakres_nomask")) for row in rows
        ],
        # No column for a run without a threshold.
        "threshold": [
            _number(_of_plane(threshold, row, stokes)) or np.nan for row in rows
        ],
        "noise": [_number(_of_plane(noise, row, stokes)) for row in rows],
    }
    columns = {
        "why it ended": [_why(row) for row in rows],
        "imaging cycles": pd.array(record["n_cycles"], dtype="Int64"),
        "iterations": pd.array(record["iter_total"], dtype="Int64"),
        # No column for a run without them.
        "windows that diverged": pd.array(
            [n or pd.NA for n in _diverged_windows(record)], dtype="Int64"
        ),
        **columns_in_one_unit(residuals),
    }
    frame = pd.DataFrame(columns).set_index(record.index)
    return frame.dropna(axis="columns", how="all")


def _diverged_windows(record):
    """In how many windows of a mosaic the deconvolver diverged, for each plane, all model
    updates together."""
    return [
        int(np.nansum(_list(value)))
        for value in record.get("n_diverged_windows", [None] * len(record))
    ]


def _model_table(record, parts, area):
    """The pixels of the ``area`` (:func:`_name_of_the_area`) and the flux of the model of
    each plane. ``parts`` holds the part of the model that lies in sources for some of the
    planes ``(channel, Stokes)``."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import (
        columns_in_one_unit,
        part_text,
    )

    rows = [row for _, row in record.iterrows()]
    masks = [_list(row.get("masksum")) for row in rows]
    fluxes = {
        "flux of the model": "model_flux",
        "positive": "model_flux_positive",
        "negative": "model_flux_negative",
    }
    fluxes = {
        title: [_last(row.get(name)) for row in rows] for title, name in fluxes.items()
    }
    columns = {
        f"pixels of the {area}, first cycle": pd.array(
            [int(mask[0]) if mask.size else pd.NA for mask in masks], dtype="Int64"
        ),
        "last cycle": pd.array(
            [int(mask[-1]) if mask.size else pd.NA for mask in masks], dtype="Int64"
        ),
        **_columns_of_the_list(rows),
        **columns_in_one_unit(fluxes, "Jy"),
        "part of the flux in sources": [
            "" if not np.isfinite(parts.get(key, np.nan)) else part_text(parts[key], 3)
            for key in zip(record["chan"].astype(int), record["stokes"], strict=True)
        ],
    }
    frame = pd.DataFrame(columns).set_index(record.index)
    if not any(frame["part of the flux in sources"]):
        frame = frame.drop(columns="part of the flux in sources")
    return frame


def _columns_of_the_list(rows):
    """The number of the point sources that the sky model lists beside its pixels at the end,
    for a run with such a list."""
    import pandas as pd

    listed = [_last(row.get("n_listed_point_sources")) for row in rows]
    if not np.isfinite(listed).any():
        return {}
    numbers = [int(number) if np.isfinite(number) else pd.NA for number in listed]
    return {"listed point sources": pd.array(numbers, dtype="Int64")}


def _number(value):
    return np.nan if value is None else value


def _why(row):
    """Why the deconvolution of a plane ended, in words."""
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_STOP_DESCRIPTIONS,
    )

    code = row.get("stop_code_imaging")
    try:
        return _IMAGING_STOP_TEXTS[int(code)]
    except (KeyError, TypeError, ValueError):
        return _stop_text(row.get("stop_description"), code, IMAGING_STOP_DESCRIPTIONS)


def _add_record(
    document, record, parameters, threshold, noise, stokes, parts, pixels_of_noise
):
    """The deconvolution record as tables of the planes, of a long record the worst and the
    median of every Stokes plane.

    ``parts`` is ``{(channel, Stokes): ModelInSources}``, and ``pixels_of_noise`` the
    attribute of the images."""
    parts = {key: found.part for key, found in parts.items()}
    area = _name_of_the_area(parameters)
    changes = ", which an automatic mask changes," if area == "mask" else ""
    empty = " (empty for a mask without a pixel)" if area == "mask" else ""
    shown = _worst_and_median(record)
    which = (
        "Each plane."
        if len(shown) == len(record)
        else f"The plane with the largest residual and the median plane of the "
        f"{record['chan'].nunique()} channels, for each Stokes parameter."
    )
    document.table(
        _deconvolution_table(shown, threshold, noise, stokes),
        caption=f"{which} The largest residual without its sign: in the {area} at the start "
        f"of the first model update and at the end{empty}, and in the whole image at the "
        "end. The noise is the robust rms of the residual"
        f"{', ' * bool(pixels_of_noise)}{pixels_of_noise}."
        f"{_threshold_text(parameters, threshold)}"
        + (
            " A window is a part of the mosaic that a model update cleans alone. Of one "
            "that diverged only the components up to its smallest residual are in the "
            "model."
            if any(_diverged_windows(shown))
            else ""
        ),
    )
    document.table(
        _model_table(shown, parts, area),
        caption=f"The pixels of the {area}{changes} and the flux of the model (the sky "
        "times the primary beam"
        + ", with the listed point sources" * ("n_listed_point_sources" in shown)
        + ") with its positive and its negative part"
        + (
            ". The part in sources is that of the absolute values of the model that lies "
            "at most one beam away from pixels above 5 times the noise, for the channels "
            "whose images are shown."
            if parts
            else "."
        ),
    )
    if len(shown) < len(record) <= MAX_LISTED_PLANES:
        with document.fold("Why and where the deconvolution of every plane ended"):
            document.table(_deconvolution_table(record, threshold, noise, stokes))
        with document.fold(
            f"The pixels of the {area} and the flux of the model of every plane"
        ):
            document.table(_model_table(record, parts, area))


def _add_printed_record(document, return_dict, record):
    """The record of the planes of the tables, as
    :func:`~astroviper.processing_functions.imaging.utils.print_imaging_dict` prints it."""
    from astroviper.processing_functions.imaging.utils import format_imaging_dict

    shown = _worst_and_median(record)
    keys = set(zip(shown["pol"].astype(int), shown["chan"].astype(int), strict=True))
    planes = {
        key: fields
        for key, fields in return_dict["deconvolution"].items()
        if getattr(key, "time", 0) == 0
        and (int(getattr(key, "pol", -1)), int(getattr(key, "chan", -1))) in keys
    }
    which = (
        "every plane"
        if len(shown) == len(record)
        else "the worst and the median plane of every Stokes plane"
    )
    with document.fold(f"The record of {which}"):
        document.text("return_dict['deconvolution'], as print_imaging_dict prints it.")
        document.preformatted(format_imaging_dict(planes))


# The fields of the record on the components of Asp: {field: column}. The first ones are
# counts, which can be summed over the model updates.
_ASP_COUNTS = {
    "n_point_components": "points",
    "n_scale_components": "Gaussians",
    "n_residual_components": "shaped like the residual",
    "n_significance_components": "by their significance",
    "n_hogbom_runs": "runs of Hogbom",
    "n_switch_point_scales": "switches to points",
    "n_switch_fused": "fused switches",
    "n_switch_no_change": "switches without a change",
    "iter_done": "iterations",
}
_ASP_FLUXES = {
    "model_flux": "flux of the model (Jy)",
    "model_flux_positive": "positive (Jy)",
    "model_flux_negative": "negative (Jy)",
}


def _add_asp(document, parameters, record):
    """In a fold for few readers, the Asp options of the run and the components of every
    kind of the planes, of a long record those of the worst and the median of every Stokes
    plane: summed over the model updates, and for each of them."""
    with document.fold("The options of Asp and the components that it subtracted"):
        _add_components_of_asp(document, parameters, record)


def _add_components_of_asp(document, parameters, record):
    """What :func:`_add_asp` puts into its fold."""
    import pandas as pd

    controls = (parameters or {}).get("cycle_control_params") or {}
    options = {key: value for key, value in controls.items() if key.startswith("asp_")}
    if options:
        from astroviper.distributed_applications.reports.report import parameter_text

        document.table(
            pd.DataFrame(
                {"value": [parameter_text(value) for value in options.values()]},
                index=pd.Index(list(options), name="Asp option"),
            ),
            caption="The options that the call set in cycle_control_params; the others "
            "take the deconvolver's defaults (asp_largest_scale -1: Asp's own largest "
            "scale).",
        )
    record = _worst_and_median(record)
    updates = _asp_updates(record)
    if updates is None:
        document.note("No plane was deconvolved: no Asp components.")
        return
    counts = [column for column in _ASP_COUNTS.values() if column in updates]
    sums = updates[counts].groupby(level=record.index.names, sort=False)
    document.table(
        sums.sum().astype("Int64"),
        caption="The components that Asp subtracted, of every kind, its switches and its "
        "iterations, summed over the model updates.",
    )
    with document.fold(
        "The same for each model update, with the flux of the model after it"
    ):
        document.table(updates, float_format="{:.6g}")
    scales = [
        np.asarray(entry, dtype=np.float64).ravel()
        for value in record.get("iteration_component_scale", [])
        if isinstance(value, list)
        for entry in value
        if entry is not None
    ]
    if scales:
        values, counts = np.unique(np.concatenate(scales), return_counts=True)
        document.text(
            "The scales of the components (pixels: count): "
            + ", ".join(
                f"{value:g}: {count}"
                for value, count in zip(values, counts, strict=True)
            )
            + "."
        )
    else:
        document.note(
            "The run recorded the numbers of the components, not their scales. (With its "
            "parameter record_iteration_history it records the scale of each one.)"
        )


def _asp_updates(record):
    """The components of Asp of each model update of the planes of a record, a table with
    a row for each of them, or ``None`` without a model update."""
    import pandas as pd

    rows = {}
    for plane, row in record.iterrows():
        plane = plane if isinstance(plane, tuple) else (plane,)
        for update in range(_list(row.get("start_peakres")).size):
            values = {}
            for field, column in {**_ASP_COUNTS, **_ASP_FLUXES}.items():
                series = _list(row.get(field))
                values[column] = series[update] if update < series.size else np.nan
            rows[(*plane, update + 1)] = values
    if not rows:
        return None
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index = pd.MultiIndex.from_tuples(
        frame.index, names=[*record.index.names, "model update"]
    )
    return frame


def _add_model_fit(document, record):
    """The figure of chi squared after each residual update, if the record has it: its
    fields ``chi_squared``, the sum over the samples of the weight times the square of the
    absolute value of the residual visibility, and ``n_valid``, the number of the samples
    that are not flagged. A run that can take a model update back records in
    ``chi_squared_kept`` what the kept model has, which is an estimate where only a part of
    the change of the sky model was kept (``model_step``)."""
    from astroviper.distributed_applications.reports.report_plots import (
        plot_fit_of_the_model,
    )

    if not {"chi_squared", "n_valid"} <= set(record):
        return
    kept = "chi_squared_kept" if "chi_squared_kept" in record else "chi_squared"
    is_estimate = _estimated_fits(record)
    lines = {}
    for _, row in _spread(record, MAX_FIT_LINES).iterrows():
        chi_squared, n_valid = _list(row[kept]), _list(row["n_valid"])
        # A sample has a real and an imaginary part.
        values = np.divide(
            chi_squared,
            2.0 * n_valid,
            out=np.full(chi_squared.shape, np.nan),
            where=n_valid > 0,
        )
        if np.isfinite(values).any():
            key = (int(row["chan"]), tuple(values))
            lines.setdefault(key, []).append(str(row["stokes"]))
    if not lines:
        return
    n_channels = record["chan"].nunique()
    named = []
    for (channel, values), labels in lines.items():
        name = ", ".join([plane_name(labels[0]), *labels[1:]])
        if n_channels > 1:
            name = f"channel {channel}" + (f", {name}" if len(labels) == 1 else "")
        named.append(
            {
                "name": name,
                "values": np.asarray(values),
                "is_estimate": is_estimate.get(channel),
            }
        )
    document.figure(
        plot_fit_of_the_model(named, "How well the model fits the data"),
        "fit_of_the_model",
    )


def _estimated_fits(record):
    """Which values of ``chi_squared_kept`` of each channel are estimates: only a part of
    the change of the sky model of one of its planes was kept (``model_step`` below 1). An
    older record has a single number, that of the last change."""
    if not {"model_step", "chi_squared_kept"} <= set(record):
        return {}
    found = {}
    for channel, planes in record.groupby("chan"):
        for _, row in planes.iterrows():
            of_plane = np.zeros(len(_list(row["chi_squared_kept"])), dtype=bool)
            steps = np.atleast_1d(np.asarray(row["model_step"], dtype=np.float64))
            n_known = min(len(steps), len(of_plane))
            of_plane[len(of_plane) - n_known :] = steps[len(steps) - n_known :] < 1.0
            found[int(channel)] = found.get(int(channel), False) | of_plane
    return found


def _tell_models_without_sources(document, images, parts):
    """A note on the planes whose model holds much flux that lies in no source."""
    from astroviper.distributed_applications.reports.figure_style import (
        brightness_text,
        part_text,
    )

    texts = []
    for (channel, label), found in parts.items():
        if found.is_elsewhere:
            place = f" in channel {channel}" if images.axis == "frequency" else ""
            texts.append(
                f"{part_text(found.part)} of the {brightness_text(found.flux, 'Jy')} of "
                f"{plane_name(label)}{place}"
            )
    if texts:
        document.note(
            "Much of the model lies in no source. Sources above 5 times the noise hold "
            f"only {', '.join(texts)} (sums of the absolute values). The last cycles "
            "cleaned noise, or emission that is fainter than the noise of one beam."
        )


def work_rows(return_dict, images):
    """What the run did, for the table of
    :func:`~astroviper.distributed_applications.imaging.reports_generation.summary_report.add_summary`.

    Parameters
    ----------
    return_dict : dict
        Of the run.
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
    """
    from astroviper.distributed_applications.reports.figure_style import (
        count_text,
        duration_text,
    )

    rows = []
    record = _record(return_dict, images)
    if record is None:
        rows.append(
            ("Deconvolution", "none: the images are those of the data as they are")
        )
    else:
        cycles = record.groupby("chan")["n_cycles"].max().astype(int)
        n_channels = len(cycles)
        text = f"{cycles.min()}"
        if cycles.min() != cycles.max():
            text += f" to {cycles.max()}"
        if n_channels > 1:
            text += f" in each of the {n_channels} channels, {cycles.sum()} in all"
        rows.append(("Imaging cycles", text))
        iterations = (
            record.groupby("stokes", sort=False)["iter_total"].sum().astype(int)
        )
        text = ", ".join(
            f"{label} {count_text(count, '')}" for label, count in iterations.items()
        )
        if len(iterations) > 1:
            text += f"; together {count_text(iterations.sum(), '')}"
        if n_channels > 1:
            text += ", of all channels"
        rows.append(("Iterations", text))
        rows.append(("Why it ended", _reasons_text(record)))
        rows += _changed_course_rows(record, images)
        rows += _fit_of_point_sources_rows(record, return_dict)
    timing = return_dict.get("timing_distributed_application") or {}
    if timing.get("T_total") is not None:
        text = duration_text(float(timing["T_total"]))
        tasks = return_dict.get("timing_node_tasks")
        if tasks is not None:
            text += f", {len(tasks)} node task{'s' if len(tasks) != 1 else ''}"
        rows.append(("Run time", text))
    return rows


# At most so many channels are named in a row of the summary.
_MAX_NAMED_CHANNELS = 5


def _changed_course_rows(record, images):
    """The channels that went on with one level of the cleaning, or got an earlier sky model
    back, because the residual visibilities had got larger."""
    rows = []
    for field, quantity, text, why in (
        (
            "one_level_after",
            "Went on with one level",
            "after {}",
            "the fit of the model had got worse",
        ),
        (
            "n_model_updates_kept",
            "Best model taken back",
            "that after {}",
            "the later ones fitted worse",
        ),
    ):
        if field not in record:
            continue
        found = record.groupby("chan")[field].first().dropna().astype(int)
        if found.empty:
            continue
        texts = [
            text.format(f"{number} model update{'s' * (number != 1)}")
            for number in found
        ]
        if images.axis == "frequency" and images.n_channels > 1:
            texts = [
                f"channel {channel} {of_channel}"
                for channel, of_channel in zip(found.index, texts, strict=True)
            ]
        others = len(texts) - _MAX_NAMED_CHANNELS
        if others > 0:
            texts[_MAX_NAMED_CHANNELS:] = [f"{others} other{'s' * (others > 1)}"]
        rows.append((quantity, f"{and_text(texts)}: {why}"))
    return rows


def _fit_of_point_sources_rows(record, return_dict):
    """How often the run fitted the point sources that its sky model lists beside its pixels,
    and how long this took; ``[]`` for a run without a list."""
    from astroviper.distributed_applications.reports.figure_style import (
        count_text,
        duration_text,
    )

    if "n_fitted_point_sources" not in record:
        return []
    fitted = [_list(value) for value in record["n_fitted_point_sources"]]
    n_updates = max(values.size for values in fitted)
    of_updates = np.zeros((len(fitted), n_updates))
    for of_plane, values in zip(of_updates, fitted, strict=True):
        of_plane[: values.size] = values
    n_fits = np.count_nonzero(of_updates.any(axis=0))
    text = "no source was found"
    if n_fits:
        text = (
            f"up to {count_text(int(of_updates.max()), 'sources')} of a plane at once, in "
            f"{n_fits} of the {count_text(n_updates, 'model updates')}"
        )
    tasks = return_dict.get("timing_node_tasks")
    if tasks is not None and "T_fit_point_sources" in tasks:
        text += f"; {duration_text(float(tasks['T_fit_point_sources'].sum()))}"
        text += " in all node tasks together" * (len(tasks) > 1)
    return [("Fit of the point sources", text)]


def _reasons_text(record):
    """Why the deconvolution of the planes ended: each reason with its planes."""
    n_channels = record["chan"].nunique()
    reasons = {}
    for _, row in record.iterrows():
        counts = reasons.setdefault(_why(row) or "not recorded", {})
        counts[str(row["stokes"])] = counts.get(str(row["stokes"]), 0) + 1
    if len(reasons) == 1:
        return f"{next(iter(reasons))} (all planes)"
    texts = []
    for reason, counts in reasons.items():
        planes = []
        for number in sorted(set(counts.values()), reverse=True):
            labels = ", ".join(label for label in counts if counts[label] == number)
            if number < n_channels:
                labels += f" in {number} of {n_channels} channels"
            planes.append(labels)
        texts.append(f"{reason} ({'; '.join(planes)})")
    return ", ".join(texts)


def add_convergence(document, return_dict, parameters, images, channel):
    """The section on the deconvolution: why and where it ended, the history of its
    cycles, the first residual against the last one, the clean mask and the components. For
    a run without a deconvolution it is a sentence.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    return_dict : dict
        Of the run.
    parameters : dict or None
        The arguments of the run.
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
    channel : int
        The channel with the most flux.
    """
    from astroviper.distributed_applications.reports.report import guarded

    document.section("Convergence")
    guarded(
        document,
        "The section on the deconvolution",
        _add_deconvolution,
        return_dict,
        parameters,
        images,
        channel,
    )
    if not return_dict.get("deconvolution"):
        return
    guarded(
        document,
        "The section on the clean mask",
        _add_mask,
        parameters,
        images,
        channel,
    )


def _add_deconvolution(document, return_dict, parameters, images, channel):
    """The part of :func:`add_convergence` that tells the record of the deconvolution."""
    from astroviper.distributed_applications.reports.report import guarded
    from astroviper.distributed_applications.reports.report_plots import (
        plot_deconvolution_summary,
    )
    from astroviper.processing_functions.imaging.utils import (
        deconvolution_per_channel,
    )

    statistics = (return_dict.get("image_statistics") or {}).get("sky_residual")
    if statistics is None:
        document.note("No image statistics of the residual were recorded.")
        return
    per_channel = deconvolution_per_channel(return_dict)
    if per_channel is None:
        document.note(
            "No deconvolution: the residual is the image of the data as they are."
        )
        return
    stokes = list(per_channel["stokes"])
    n_channels = len(per_channel["frequency"])
    threshold = _threshold(parameters, (n_channels, len(stokes)))
    if threshold is not None and not np.any(np.isfinite(per_channel["threshold"])):
        # The record holds the threshold of each model update only.
        per_channel = {**per_channel, "threshold": threshold}
    if return_dict.get("measurement_equation") is not None and "Q" in stokes:
        document.text(_AXES_OF_THE_RECORD)
    summary = None
    if n_channels > MAX_CHANNELS_IN_TABLES:
        summary = plot_deconvolution_summary(
            **_without_empty_channels(per_channel, images),
            imaging_stop_descriptions=_IMAGING_STOP_TEXTS,
            model_update_stop_descriptions=_MODEL_UPDATE_STOP_TEXTS,
            subtitle=images.text_on_empty_channels,
        )
    if summary is not None:
        document.figure(
            summary,
            "deconvolution_of_the_channels",
            caption="A model update that did not run is not counted.",
        )
    updates = [
        fields
        for fields in return_dict["deconvolution"].values()
        if _list(fields.get("start_peakres")).size
    ]
    if updates and not any("model_update_stop_code" in fields for fields in updates):
        document.note("The deconvolver does not record why each model update ended.")
    record = _record(return_dict, images)
    if record is None:
        return
    channels = [channel]
    if images.axis == "taylor_term" and "taylor_normalization_xds" in return_dict:
        document.text(
            "The deconvolution works on all Taylor terms together. A residual here is the "
            "size of its orthonormal terms at a pixel: the root of the sum of their "
            "squares. They are combinations of the terms that have the same noise. The "
            "summary and the images give the residual of each fitted Taylor term, which "
            "the restored image holds."
            if images.n_channels > 1
            else "The deconvolution works on the weighted mean of the residuals of the "
            "channels."
        )
    elif images.axis == "taylor_term":
        document.text(
            "The deconvolution works on the residual of Taylor term 0, the weighted mean "
            "of the residuals of the channels, and all numbers here are those of this "
            "image. The summary gives those of the residual of the fitted Taylor terms, "
            "which the restored image holds."
            if images.n_channels > 1
            else "The deconvolution works on the weighted mean of the residuals of the "
            "channels."
        )
    elif images.n_channels <= MAX_CHANNELS_WITH_IMAGES:
        channels = range(images.n_channels)
    parts = guarded(
        document,
        "The check of the model against the sources",
        lambda _: {
            (shown, label): found
            for shown in channels
            for label, found in images.model_in_sources(shown).items()
        },
    )
    noise = statistics.get("mad_sigma")
    if noise is not None:
        noise = noise.isel(time=0).transpose("frequency", "polarization").values
    guarded(
        document,
        "The tables of the deconvolution",
        _add_record,
        record,
        parameters,
        threshold,
        noise,
        stokes,
        parts or {},
        images.pixels_of_noise,
    )
    _tell_models_without_sources(document, images, parts or {})
    guarded(
        document,
        "The printed record of the deconvolution",
        _add_printed_record,
        return_dict,
        record,
    )
    if images.axis == "frequency" and not np.any(np.isfinite(per_channel["entropy"])):
        document.note(
            "The entropy of the final residual is left out: only a run that makes a "
            "report works it out, and only for a residual whose peak is not far above "
            "its rms."
        )
    guarded(document, "The figure of chi squared", _add_model_fit, record)
    guarded(
        document,
        "The figure of the imaging cycles",
        _add_cycles,
        record,
        threshold,
        stokes,
        images,
    )
    guarded(
        document,
        "The table of the first residual",
        _add_first_residual,
        parameters,
        record,
    )
    if "n_residual_components" in record:
        guarded(document, "The Asp section", _add_asp, parameters, record)


def _without_empty_channels(per_channel, images):
    """The numbers of each channel of ``deconvolution_per_channel`` with NaN for the
    channels without data: a gap in every curve."""
    counts = per_channel["model_update_stop_code_counts"].items()
    gaps = {
        name: images.without_empty_channels(values)
        for name, values in per_channel.items()
        if name not in ("frequency", "stokes", "model_update_stop_code_counts")
    }
    gaps["model_update_stop_code_counts"] = {
        code: images.without_empty_channels(values) for code, values in counts
    }
    return {**per_channel, **gaps}


def clean_mask(parameters, images, channel, label=None):
    """The clean mask of a plane as bool ``[n_l, n_m]`` and where it is from: the file that
    the run got, else the mask that it kept; ``(None, None)`` without one.

    Parameters
    ----------
    parameters : dict or None
        The arguments of the run.
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
    channel : int
    label : str, optional
        The Stokes plane, the first one by default.
    """
    from astroviper.distributed_applications.imaging.driver_steps import (
        load_clean_mask,
    )
    from astroviper.distributed_applications.reports.report import file_name

    given = (parameters or {}).get("clean_mask")
    if given is not None:
        shape = (len(images.l), len(images.m))
        return load_clean_mask(given, shape), f"that of the file {file_name(given)}"
    if "MASK" in images.images:
        label = images.stokes[images.first_plane] if label is None else label
        plane = images.planes("MASK", channel, label)
        origin = f"that of {plane_name(label)} in the last cycle"
        return np.asarray(plane.values) > 0.5, origin
    return None, None


def _add_mask(document, parameters, images, channel):
    """The clean mask over the restored image, the residual inside and outside of it, and
    cut-outs of its largest regions."""
    from scipy.ndimage import label as label_regions

    from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
        noise_and_beam,
    )
    from astroviper.distributed_applications.imaging.reports_generation.method_report import (
        searched_area,
    )
    from astroviper.distributed_applications.reports.figure_style import (
        brightness_text,
        count_text,
    )
    from astroviper.distributed_applications.reports.report_plots import plot_mask

    document.subsection("Clean mask")
    mask, origin = clean_mask(parameters, images, channel)
    if mask is None:
        automatic = (parameters or {}).get("auto_mask_params") is not None
        document.note(
            "The automatic mask was not kept. (A run keeps that of the last cycle if its "
            "parameter image_data_variables_keep has 'mask'.) The number of its pixels "
            "is given above."
            if automatic
            else "No clean mask. The area in which the deconvolver sought the emission: "
            f"{searched_area(parameters)}."
        )
        return
    stokes = images.stokes[images.first_plane]
    if not mask.any():
        document.note(
            f"The mask, {origin}, holds no pixel{images.in_channel(channel)}: there "
            "the deconvolution had nothing to do."
        )
        return
    shown = next(
        (name for name in (images.restored, "SKY_RESIDUAL") if name in images.images),
        None,
    )
    if shown is None:
        document.note("No restored image or residual was kept to draw the mask on.")
        return
    regions, n_regions = label_regions(mask)
    look = noise_and_beam(images, shown, channel, [stokes])
    beam, beam_name = look.pop("beam", None), "fitted beam"
    if beam is None and images.beams is not None:
        beam, beam_name = images.beam(channel), "restoring beam"
    if shown == images.restored:
        look["relative_noise"] = images.relative_noise(channel)
    document.figure(
        plot_mask(
            images.planes(shown, channel, stokes).values,
            mask,
            images.l,
            images.m,
            "The clean mask over the "
            + ("residual" if shown == "SKY_RESIDUAL" else "restored image"),
            f"{plane_name(stokes)}, {images.channel_text(channel)}. The mask has "
            f"{count_text(int(mask.sum()), 'pixels')} in "
            f"{count_text(n_regions, 'regions')}.",
            beam=beam,
            beam_name=beam_name,
            blank=images.text_on_blank_pixels,
            **look,
        ),
        "clean_mask",
        caption=f"The mask is {origin}.",
    )
    if "SKY_RESIDUAL" in images.images:
        residual = np.abs(images.planes("SKY_RESIDUAL", channel, stokes).values)
        largest = [
            f"{brightness_text(np.nanmax(residual[chosen], initial=0.0))} {place} of it"
            for chosen, place in ((mask, "inside"), (~mask, "outside"))
            if chosen.any()
        ]
        document.text(
            f"The largest residual of {plane_name(stokes)}{images.in_channel(channel)}, "
            f"seen from the mask, is {' and '.join(largest)}."
        )
    _add_regions_of_mask(document, images, channel, shown, mask, regions)


def _add_regions_of_mask(document, images, channel, shown, mask, regions):
    """Cut-outs of the largest regions of the clean mask."""
    from scipy.ndimage import find_objects

    from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
        image_panel,
        noise_and_beam,
    )
    from astroviper.distributed_applications.reports.figure_style import (
        place_text,
        sky_frame,
    )
    from astroviper.distributed_applications.reports.report_plots import plot_sources

    stokes = images.stokes[images.first_plane]
    sizes = np.bincount(regions.ravel())[1:]
    boxes = find_objects(regions)
    # The shape of a region is seen from about ten pixels on.
    largest = [
        boxes[index]
        for index in np.argsort(-sizes, kind="stable")[:MAX_SOURCES]
        if sizes[index] < 0.25 * mask.size
    ]
    margin = 8
    frame = sky_frame(images.l, images.m)
    cut_outs = []
    for number, box in enumerate(largest, start=1):
        l_pixels, m_pixels = (
            slice(max(0, axis.start - margin), axis.stop + margin) for axis in box
        )
        l, m = images.l[l_pixels], images.m[m_pixels]  # noqa: E741
        centre = (float(l.mean()), float(m.mean()))
        cut_outs.append(
            {
                "title": f"Region {number}, {place_text(*centre, frame)}",
                "l": l,
                "m": m,
                "centre": centre,
                "panels": [],
                "pixels": (l_pixels, m_pixels),
            }
        )
    for name in dict.fromkeys((shown, "SKY_RESIDUAL", "SKY_MODEL")):
        if name not in images.images:
            continue
        plane = images.planes(name, channel, stokes).values
        own = noise_and_beam(images, name, channel, [stokes])
        for cut_out in cut_outs:
            pixels = cut_out["pixels"]
            panel = image_panel(
                name,
                plane[pixels].copy(),
                True if name == "SKY_RESIDUAL" else None,
                **own,
            )
            panel["contours"] = [(mask[pixels].astype(float), (0.5,), "-")]
            cut_out["panels"].append(panel)
    for start in range(0, len(cut_outs), SOURCES_PER_FIGURE):
        document.figure(
            plot_sources(
                cut_outs[start : start + SOURCES_PER_FIGURE],
                "The largest regions of the clean mask",
                f"{plane_name(stokes)}, {images.channel_text(channel)}",
                "Line: edge of the mask.",
                beam=images.beam(channel) if images.beams is not None else None,
                blank=images.text_on_blank_pixels,
            ),
            f"mask_regions_from_{start + 1}",
        )
