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
    plane_name,
    sentence,
)

# The planes of the figures of the imaging cycles and of the fit, and of the table of the
# first residual: at most this many, of channels spread over the image.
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


def _threshold_text(parameters, threshold):
    """What a reader must know of the threshold in the table of the planes: a plane may end
    a little above it."""
    from astroviper.distributed_applications.reports.figure_style import part_text
    from astroviper.processing_functions.imaging.utils.cycle_control_heuristics import (
        THRESHOLD_TOLERANCE,
    )

    if threshold is None:
        return ""
    if not np.any(threshold > 0):
        return " The run had no threshold (0)."
    controls = parameters["cycle_control_params"]
    tolerance = controls.get("threshold_tolerance", THRESHOLD_TOLERANCE)
    above = f" or at most {part_text(tolerance)} above it" if tolerance else ""
    return (
        " The threshold is that of the run; a plane has reached it when its largest "
        f"residual inside of the mask is below it{above}."
    )


def _record(return_dict, images):
    """The deconvolution record of time 0, one row for each plane, or None. Its index holds
    the channel and the Stokes plane, of Taylor terms, which have one record, the Stokes
    plane only."""
    import pandas as pd

    from astroviper.processing_functions.imaging.utils import imaging_dict_to_dataframe

    deconvolution = return_dict.get("deconvolution")
    if not deconvolution:
        return None
    record = imaging_dict_to_dataframe(deconvolution)
    record = record[record["time_index"] == 0]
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


def _spread(record, limit):
    """At most ``limit`` rows of ``record``, every Stokes plane of the
    channels taken evenly from first to last."""
    channels = np.unique(record["chan"])
    n_stokes = max(1, record["pol"].nunique())
    keep = max(1, limit // n_stokes)
    if len(channels) > keep:
        channels = channels[
            np.unique(np.linspace(0, len(channels) - 1, keep).round().astype(int))
        ]
    return record[record["chan"].isin(channels)]


def _of_plane(values, row, stokes):
    """The value of ``[n_channel, n_stokes]`` for the plane of a record row, or None."""
    try:
        return float(values[int(row["chan"]), stokes.index(str(row["stokes"]))])
    except (TypeError, IndexError, ValueError):
        return None


def _place(images, channel):
    """``", channel 3"``, to follow the name of a plane; ``""`` for a Taylor term, whose
    planes have one record."""
    return f", channel {int(channel)}" if images.axis == "frequency" else ""


def _add_cycles(document, record, threshold, stokes, images):
    """The figures of the imaging cycles: one for each channel of an image with few
    channels, else one with a row for each Stokes plane, or one for each Stokes plane if
    the mask changes."""
    from astroviper.distributed_applications.reports.report_plots import (
        plot_cycle_convergence,
    )

    n_channels = record["chan"].nunique()
    chosen = _spread(record, MAX_CONVERGENCE_PLANES)
    planes, idle = [], []
    for _, row in chosen.iterrows():
        start = _list(row.get("start_peakres"))
        channel = f"channel {int(row['chan'])}"
        if not start.size or not row.get("iter_total"):
            idle.append(f"{plane_name(row['stokes'])}{_place(images, row['chan'])}")
            continue
        n_updates = start.size
        planes.append(
            {
                "stokes": str(row["stokes"]),
                "channel": channel,
                "peak": np.append(np.abs(start), _magnitude(row["peakres_final"])),
                "cycle_threshold": _list(row.get("threshold_per_cycle"))[:n_updates],
                "threshold": _of_plane(threshold, row, stokes),
                "iterations": _list(row.get("iter_done"))[:n_updates],
                "model_flux": _list(row.get("model_flux"))[:n_updates],
                "mask_pixels": _list(row.get("masksum"))[:n_updates],
            }
        )
    mask_changes = any(len(set(plane["mask_pixels"])) > 1 for plane in planes)
    title = "The imaging cycles"
    spread = (
        " Channels that are spread over the image." if len(chosen) < len(record) else ""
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
            plot_cycle_convergence(shown, title, subtitle or None),
            f"imaging_cycles{ending}",
        )
    if idle:
        document.note(
            "Not deconvolved (no iteration): "
            + ", ".join(idle[:8])
            + (" and others" if len(idle) > 8 else "")
            + "."
        )


# The statistics of the first residual (the dirty image) and of the last one:
# (column, record field, index of its cycle: 0 the first, -1 the last).
_FIRST_RESIDUAL_COLUMNS = (
    ("dirty image, peak", "start_peakres", 0),
    ("largest in the mask", "start_max_in_mask", 0),
    ("smallest in the mask", "start_min_in_mask", 0),
    ("rms in the mask", "start_rms_in_mask", 0),
    ("rms outside", "start_rms_outside_mask", 0),
    ("last residual, peak", "peakres", -1),
    ("its rms in the mask", "rms_in_mask", -1),
    ("its rms outside", "rms_outside_mask", -1),
)


def _add_first_residual(document, record):
    """The statistics of the first residual (the dirty image) next to those
    of the last residual, plane by plane."""
    import pandas as pd

    record = _spread(record, MAX_FIRST_RESIDUAL_PLANES)
    rows = []
    for _, row in record.iterrows():
        series = [_list(row.get(field)) for _, field, _ in _FIRST_RESIDUAL_COLUMNS]
        rows.append(
            [
                values[cycle] if values.size else np.nan
                for values, (_, _, cycle) in zip(
                    series, _FIRST_RESIDUAL_COLUMNS, strict=True
                )
            ]
        )
    values, unit = _scaled(rows)
    frame = pd.DataFrame(
        values,
        columns=[column for column, _, _ in _FIRST_RESIDUAL_COLUMNS],
        index=record.index,
    )
    document.table(
        frame.dropna(axis="columns", how="all"),
        caption=f"The first residual, which is the dirty image, against the last one, in "
        f"{unit}. The imager keeps no dirty image; a run with max_iter=0 writes it as its "
        "residual. The mask is the clean mask, without one the primary beam above its "
        "limit."
        + (
            f" At most {MAX_FIRST_RESIDUAL_PLANES} planes, of channels spread over the "
            "cube."
            if record["chan"].nunique() > 1
            else ""
        ),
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


def _scaled(values, unit="Jy/beam"):
    """Values in a unit in which they are short, and the name of this unit."""
    from astroviper.distributed_applications.reports.figure_style import (
        brightness_unit,
    )

    values = np.asarray(values, dtype=np.float64)
    factor, name = brightness_unit(np.nanmax(np.abs(values), initial=0.0), unit)
    return values * factor, name.replace(" per ", "/")


def _deconvolution_table(record, threshold, noise, stokes):
    """Why and where the deconvolution of each plane ended, a table with a row for each
    plane."""
    import pandas as pd

    start, unit = _scaled(
        [_magnitude(row.get("peakres_start")) for _, row in record.iterrows()]
    )
    residuals, end_unit = _scaled(
        [
            [
                _magnitude(row.get("peakres_final")),
                _last_abs(row.get("peakres_nomask")),
                _number(_of_plane(threshold, row, stokes)),
                _number(_of_plane(noise, row, stokes)),
            ]
            for _, row in record.iterrows()
        ]
    )
    columns = {
        "why it ended": [_why(row) for _, row in record.iterrows()],
        "imaging cycles": pd.array(record["n_cycles"], dtype="Int64"),
        "iterations": pd.array(record["iter_total"], dtype="Int64"),
        f"largest residual, start ({unit})": start,
        f"at the end ({end_unit})": residuals[:, 0],
        f"at the end, whole image ({end_unit})": residuals[:, 1],
        f"threshold ({end_unit})": residuals[:, 2],
        f"noise ({end_unit})": residuals[:, 3],
    }
    frame = pd.DataFrame(columns).set_index(record.index)
    return frame.dropna(axis="columns", how="all")


def _model_table(record, parts):
    """The pixels of the mask and the flux of the model of each plane. ``parts`` holds the
    part of the model that lies in sources for some of the planes ``(channel, Stokes)``."""
    import pandas as pd

    masks = [_list(row.get("masksum")) for _, row in record.iterrows()]
    flux, unit = _scaled(
        [
            [
                _last(row.get(name))
                for name in ("model_flux", "model_flux_positive", "model_flux_negative")
            ]
            for _, row in record.iterrows()
        ],
        "Jy",
    )
    columns = {
        "pixels of the mask, first cycle": pd.array(
            [int(mask[0]) if mask.size else pd.NA for mask in masks], dtype="Int64"
        ),
        "last cycle": pd.array(
            [int(mask[-1]) if mask.size else pd.NA for mask in masks], dtype="Int64"
        ),
        f"flux of the model ({unit})": flux[:, 0],
        f"positive ({unit})": flux[:, 1],
        f"negative ({unit})": flux[:, 2],
        "part of the flux in sources": [
            ""
            if not np.isfinite(parts.get(key, np.nan))
            else f"{100 * parts[key]:.3g} %"
            for key in zip(record["chan"].astype(int), record["stokes"], strict=True)
        ],
    }
    frame = pd.DataFrame(columns).set_index(record.index)
    if not any(frame["part of the flux in sources"]):
        frame = frame.drop(columns="part of the flux in sources")
    return frame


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


def _add_record(document, record, parameters, threshold, noise, stokes, parts):
    """The deconvolution record as tables of the planes, of a long record the worst and the
    median of every Stokes plane.

    ``parts`` is ``{(channel, Stokes): ModelInSources}``."""
    parts = {key: found.part for key, found in parts.items()}
    shown = _worst_and_median(record)
    which = (
        "Each plane."
        if len(shown) == len(record)
        else f"The plane with the largest residual and the median plane of the "
        f"{record['chan'].nunique()} channels, for each Stokes parameter."
    )
    document.table(
        _deconvolution_table(shown, threshold, noise, stokes),
        caption=f"{which} The largest residual without its sign: inside of the mask at "
        "the start of the first model update and at the end, and in the whole image at "
        f"the end. The noise is the robust rms of the residual."
        f"{_threshold_text(parameters, threshold)}",
    )
    document.table(
        _model_table(shown, parts),
        caption="The pixels of the mask, which an automatic mask changes, and the flux of "
        "the model (the sky times the primary beam) with its positive and its negative part"
        + (
            ". The part in sources is that of the absolute values of the model that lies "
            "at most one beam away from pixels above 5 times the noise."
            if parts
            else "."
        ),
    )
    if len(shown) < len(record) <= MAX_LISTED_PLANES:
        document.details(
            "The same for all planes",
            _deconvolution_table(record, threshold, noise, stokes).to_string()
            + "\n\n"
            + _model_table(record, parts).to_string(),
        )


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
    document.details(
        "The record of "
        + (
            "every plane"
            if len(shown) == len(record)
            else "the worst and the median plane of every Stokes plane"
        )
        + " (return_dict['deconvolution']), as print_imaging_dict prints it",
        format_imaging_dict(planes),
    )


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
    """The Asp options of the run and the components of every kind of the planes, of a long
    record those of the worst and the median of every Stokes plane: summed over the model
    updates, and, for few readers, for each of them."""
    import pandas as pd

    document.subsection("Asp")
    controls = (parameters or {}).get("cycle_control_params") or {}
    options = {key: value for key, value in controls.items() if key.startswith("asp_")}
    if options:
        from astroviper.distributed_applications.reports.report import parameter_text

        document.table(
            pd.DataFrame(
                {"value": [parameter_text(value) for value in options.values()]},
                index=pd.Index(list(options), name="Asp option"),
            ),
            caption="The Asp options the call set (cycle_control_params); the others "
            "take the deconvolver's defaults (asp_largest_scale -1: Asp's own "
            "largest scale).",
        )
    else:
        document.note("The call set no Asp option: every one takes its default.")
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
    document.details(
        "The same for each model update, with the flux of the model after it",
        updates.to_string(float_format="{:.6g}".format, na_rep=""),
    )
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
            "The record keeps the counts of the scales, not their sizes: "
            "record_iteration_history records the scale of every component."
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
    ``chi_squared_kept`` what the kept model has."""
    from astroviper.distributed_applications.reports.report_plots import (
        plot_fit_of_the_model,
    )

    if not {"chi_squared", "n_valid"} <= set(record):
        return
    kept = "chi_squared_kept" if "chi_squared_kept" in record else "chi_squared"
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
        named.append({"name": name, "values": np.asarray(values)})
    document.figure(
        plot_fit_of_the_model(named, "How well the model fits the data"),
        "fit_of_the_model",
    )


def _tell_models_without_sources(document, images, parts):
    """A note on the planes whose model holds much flux that lies in no source."""
    texts = []
    for (channel, label), found in parts.items():
        if found.is_elsewhere:
            (flux,), unit = _scaled([found.flux], "Jy")
            place = f" in channel {channel}" if images.axis == "frequency" else ""
            texts.append(
                f"{100 * found.part:.2g} % of the {flux:.3g} {unit} of "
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
    :func:`~astroviper.distributed_applications.imaging.reports_generation.imaging_report.add_summary`.

    Parameters
    ----------
    return_dict : dict
        Of the run.
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
    """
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
        text = ", ".join(f"{label} {count}" for label, count in iterations.items())
        if len(iterations) > 1:
            text += f"; together {iterations.sum()}"
        rows.append(("Iterations", text))
        rows.append(("Why it ended", _reasons_text(record)))
    timing = return_dict.get("timing_distributed_application") or {}
    if timing.get("T_total") is not None:
        text = _duration_text(float(timing["T_total"]))
        tasks = return_dict.get("timing_node_tasks")
        if tasks is not None:
            text += f", {len(tasks)} node task{'s' if len(tasks) != 1 else ''}"
        rows.append(("Run time", text))
    return rows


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


def _duration_text(seconds):
    """``"26 min 49 s"``, ``"2 h 5 min"`` or ``"12.3 s"``."""
    if seconds < 60:
        return f"{seconds:.3g} s"
    minutes, rest = divmod(round(seconds), 60)
    if minutes < 60:
        return f"{minutes} min {rest} s"
    hours, minutes = divmod(round(seconds / 60), 60)
    return f"{hours} h {minutes} min"


def add_convergence(document, return_dict, parameters, images, channel):
    """The section on the deconvolution: why and where it ended, the history of its
    cycles, the first residual against the last one, the clean mask and the components.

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
            "No deconvolution (max_iter=0 or max_cycles=0): the residual is the image of "
            "the data as they are."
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
    if n_channels > MAX_CHANNELS_IN_TABLES:
        document.figure(
            plot_deconvolution_summary(
                **per_channel,
                imaging_stop_descriptions=_IMAGING_STOP_TEXTS,
                model_update_stop_descriptions=_MODEL_UPDATE_STOP_TEXTS,
            ),
            "deconvolution_of_the_channels",
            caption="A model update that did not run is not counted.",
        )
    if not any(
        "model_update_stop_code" in fields
        for fields in return_dict["deconvolution"].values()
    ):
        document.note("The deconvolver does not record why each model update ended.")
    record = _record(return_dict, images)
    if record is None:
        return
    channels = [channel]
    if images.axis == "taylor_term":
        document.text(
            "The deconvolution works on the residual of Taylor term 0, the weighted mean "
            "of the residuals of the channels, and all numbers here are those of this "
            "image."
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
            "The entropy of the final residual is not a number for every plane, and is "
            "left out: it is worked out only for a residual whose peak is at most "
            "entropy_max_snr times its rms (and only for a run made with a report)."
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
    guarded(document, "The table of the first residual", _add_first_residual, record)
    if "n_residual_components" in record:
        guarded(document, "The Asp section", _add_asp, parameters, record)


def _clean_mask(parameters, images, channel):
    """The clean mask of a channel as a bool plane ``[n_l, n_m]`` and where it is from:
    the file that the run got, else the mask that it kept (of the first Stokes plane);
    ``(None, None)`` without one."""
    from astroviper.distributed_applications.imaging.driver_steps import (
        load_clean_mask,
    )

    clean_mask = (parameters or {}).get("clean_mask")
    if clean_mask is not None:
        shape = (len(images.l), len(images.m))
        return load_clean_mask(clean_mask, shape), f"clean_mask {clean_mask}"
    if "MASK" in images.images:
        label = images.stokes[images.first_plane]
        plane = images.planes("MASK", channel, label)
        return np.asarray(
            plane.values
        ) > 0.5, f"the MASK of {plane_name(label)} that was kept"
    return None, None


def _add_mask(document, parameters, images, channel):
    """The clean mask over the restored image, the residual inside and outside of it, and
    cut-outs of its largest regions."""
    from scipy.ndimage import label as label_regions

    from astroviper.distributed_applications.reports.figure_style import count_text
    from astroviper.distributed_applications.reports.report_plots import plot_mask

    document.subsection("Clean mask")
    mask, origin = _clean_mask(parameters, images, channel)
    if mask is None:
        automatic = (parameters or {}).get("auto_mask_params") is not None
        document.note(
            "The automatic mask was not kept: image_data_variables_keep with 'mask' "
            "writes that of the last cycle. The number of its pixels is given above."
            if automatic
            else "No clean mask: the deconvolver sought the emission where the primary "
            "beam is at or above primary_beam_limit."
        )
        return
    shown = next(
        (name for name in (images.restored, "SKY_RESIDUAL") if name in images.images),
        None,
    )
    if shown is None:
        document.note("No restored image or residual was kept to draw the mask on.")
        return
    stokes = images.stokes[images.first_plane]
    regions, n_regions = label_regions(mask)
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
            beam=images.beam(channel) if images.beams is not None else None,
        ),
        "clean_mask",
        caption=f"The mask is {origin}.",
    )
    if "SKY_RESIDUAL" in images.images:
        residual = np.abs(images.planes("SKY_RESIDUAL", channel, stokes).values)
        (inside, outside), unit = _scaled(
            [
                np.nanmax(residual[chosen], initial=0.0) if chosen.any() else np.nan
                for chosen in (mask, ~mask)
            ]
        )
        document.text(
            f"The largest residual of {plane_name(stokes)}{images.in_channel(channel)} "
            f"is {inside:.4g} {unit} inside of the mask and {outside:.4g} {unit} outside "
            "of it."
        )
    _add_regions_of_mask(document, images, channel, shown, mask, regions)


def _add_regions_of_mask(document, images, channel, shown, mask, regions):
    """Cut-outs of the largest regions of the clean mask."""
    from scipy.ndimage import find_objects

    from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
        image_panel,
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
        noise = images.noise_of_residual(channel, [stokes])
        for cut_out in cut_outs:
            pixels = cut_out["pixels"]
            panel = image_panel(
                name,
                plane[pixels].copy(),
                True if name == "SKY_RESIDUAL" else None,
                noise=None if name == "SKY_MODEL" or not noise > 0 else noise,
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
            ),
            f"mask_regions_from_{start + 1}",
        )
