"""The section of a report on the convergence of the deconvolution."""

from __future__ import annotations

import numpy as np

# The planes of the convergence figure and of the first residual table: at
# most this many, spread over the channels.
MAX_CONVERGENCE_PLANES = 24
MAX_FIRST_RESIDUAL_PLANES = 8

# At most this many channels: what belongs to a channel is a table, not a figure.
MAX_CHANNELS_IN_TABLES = 2
# At most this many planes of the deconvolution record printed in full or tabulated;
# beyond them, the worst and the median.
MAX_RECORD_PRINTED_PLANES = 8
MAX_RECORD_TABLE_PLANES = 64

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


def _record(return_dict, stokes):
    """The deconvolution record of time 0, one row for each plane, or None. ``stokes``
    holds the labels of the image's planes: the record of a plane without a model update
    has none."""
    from astroviper.processing_functions.imaging.utils import imaging_dict_to_dataframe

    deconvolution = return_dict.get("deconvolution")
    if not deconvolution:
        return None
    record = imaging_dict_to_dataframe(deconvolution)
    record = record[record["time_index"] == 0]
    if record.empty:
        return None
    record = record.assign(stokes=[stokes[int(pol)] for pol in record["pol"]])
    return record.sort_values(["chan", "pol"])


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


def _plane_threshold(threshold, row, stokes):
    """The run's threshold of the plane of a record row, or None."""
    try:
        return float(threshold[int(row["chan"]), stokes.index(str(row["stokes"]))])
    except (TypeError, IndexError, ValueError):
        return None


# Of a run with beam models: the end of the captions of the record of the cycles.
_AXES_OF_THE_RECORD = (
    " Q and U of the record refer to the axis m of the image, those of the images "
    "and of the statistics to north at the pixel."
)


def _add_convergence(document, record, threshold, stokes, axes=""):
    """The peak residual, the thresholds, the iterations and the model flux of
    every imaging cycle of the deconvolved planes. ``axes`` ends the caption."""
    from astroviper.distributed_applications.reports.report_plots import (
        plot_cycle_convergence,
    )

    spread = len(_spread(record, MAX_CONVERGENCE_PLANES)) < len(record)
    record = _spread(record, MAX_CONVERGENCE_PLANES)
    planes, idle = [], []
    for _, row in record.iterrows():
        start = _list(row.get("start_peakres"))
        channel = f"channel {int(row['chan'])}"
        if not start.size or not row.get("iter_total"):
            idle.append(f"Stokes {row['stokes']}, {channel}")
            continue
        iterations = _list(row.get("iter_done"))[: start.size]
        planes.append(
            {
                "stokes": str(row["stokes"]),
                "channel": channel,
                "peak": np.append(np.abs(start), abs(float(row["peakres_final"]))),
                "cycle_threshold": _list(row.get("threshold_per_cycle"))[: start.size],
                "threshold": _plane_threshold(threshold, row, stokes),
                "iterations": iterations,
                "model_flux": _list(row.get("model_flux"))[: start.size],
            }
        )
    if planes:
        document.figure(
            plot_cycle_convergence(
                planes,
                "The imaging cycles",
                "Channels spread over the cube"
                if spread
                else planes[0]["channel"].capitalize()
                if len({plane["channel"] for plane in planes}) == 1
                else None,
            ),
            "imaging_cycles",
            caption=axes.strip() or None,
        )
    if idle:
        document.note(
            "Not deconvolved (no iteration): "
            + ", ".join(idle[:8])
            + (" and others" if len(idle) > 8 else "")
            + "."
        )


# The statistics of the first residual (the dirty image) and of the final one:
# (column, record field, index of its cycle: 0 the first, -1 the last).
_FIRST_RESIDUAL_COLUMNS = (
    ("dirty peak", "start_peakres", 0),
    ("dirty max in mask", "start_max_in_mask", 0),
    ("dirty min in mask", "start_min_in_mask", 0),
    ("dirty RMS in mask", "start_rms_in_mask", 0),
    ("dirty RMS outside mask", "start_rms_outside_mask", 0),
    ("final peak", "peakres", -1),
    ("final RMS in mask", "rms_in_mask", -1),
    ("final RMS outside mask", "rms_outside_mask", -1),
)


def _add_first_residual(document, record, axes=""):
    """The statistics of the first residual (the dirty image) next to those
    of the final residual, plane by plane. ``axes`` ends the caption."""
    import pandas as pd

    record = _spread(record, MAX_FIRST_RESIDUAL_PLANES)
    rows = {}
    for _, row in record.iterrows():
        values = {}
        for column, field, cycle in _FIRST_RESIDUAL_COLUMNS:
            series = _list(row.get(field))
            values[column] = series[cycle] if series.size else np.nan
        rows[(int(row["chan"]), str(row["stokes"]))] = values
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=["channel", "Stokes"])
    document.table(
        frame,
        caption="The first residual, which is the dirty image (the imager keeps no "
        "dirty image; a run with max_iter=0 writes it as its residual), against "
        "the final residual (Jy/beam; the mask is the clean mask, the primary "
        "beam mask without one)"
        + (
            f"; at most {MAX_FIRST_RESIDUAL_PLANES} planes, of channels spread over "
            "the cube"
            if record["chan"].nunique() > 1
            else ""
        )
        + "."
        + axes,
        float_format="{:.6g}",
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


def _add_record(document, return_dict, record, axes=""):
    """The deconvolution record (``return_dict["deconvolution"]``): a row per
    plane (at most :data:`MAX_RECORD_TABLE_PLANES`, else the worst and the
    median plane of every Stokes plane) and the planes as
    :func:`~astroviper.processing_functions.imaging.utils.print_imaging_dict`
    prints them (all of at most :data:`MAX_RECORD_PRINTED_PLANES`, else the
    worst and the median). ``axes`` ends the caption of the table."""
    import pandas as pd

    from astroviper.processing_functions.imaging.utils import format_imaging_dict
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_STOP_DESCRIPTIONS,
    )

    rows = []
    for _, row in record.iterrows():
        masksum = _list(row.get("masksum"))
        code = row.get("stop_code_imaging")
        rows.append(
            {
                "channel": int(row["chan"]),
                "Stokes": str(row["stokes"]),
                "pol": int(row["pol"]),
                "imaging cycles": row.get("n_cycles"),
                "iterations": row.get("iter_total"),
                "|peak| at the start, in the mask": _magnitude(
                    row.get("peakres_start")
                ),
                "|peak| final, in the mask": _magnitude(row.get("peakres_final")),
                "|peak| final, whole image": _last_abs(row.get("peakres_nomask")),
                "mask pixels, first cycle": masksum[0] if masksum.size else np.nan,
                "mask pixels, last cycle": masksum[-1] if masksum.size else np.nan,
                "model flux (Jy)": _last(row.get("model_flux")),
                "positive (Jy)": _last(row.get("model_flux_positive")),
                "negative (Jy)": _last(row.get("model_flux_negative")),
                "stop code": code,
                "why": _stop_text(
                    row.get("stop_description"), code, IMAGING_STOP_DESCRIPTIONS
                ),
            }
        )
    table = pd.DataFrame(rows)
    selected = table
    if len(table) > MAX_RECORD_PRINTED_PLANES:
        # The worst (largest final peak) and the median plane of every Stokes.
        picks = []
        for _, planes in table.groupby("Stokes", sort=False):
            ordered = planes.sort_values("|peak| final, in the mask", kind="stable")
            picks += [ordered.index[-1], ordered.index[len(ordered) // 2]]
        selected = table.loc[list(dict.fromkeys(picks))]
    shown = table if len(table) <= MAX_RECORD_TABLE_PLANES else selected
    document.table(
        shown.drop(columns="pol").set_index(["channel", "Stokes"]),
        caption="The deconvolution record (return_dict['deconvolution']), a row per "
        "plane"
        + (
            f": the worst (largest final peak) and the median of the {len(table)} "
            "planes of every Stokes plane"
            if shown is selected and len(table) > MAX_RECORD_PRINTED_PLANES
            else ""
        )
        + ": imaging cycles, iterations, the absolute peak residual inside the "
        "mask at the start of the first model update and at the end, and of the "
        "whole final residual (peakres_nomask: outside the mask too), the pixels "
        "of the mask in the first and in the last cycle, which a mask that is made "
        "automatically changes, the final model flux with its positive and negative parts, "
        "and the stop code with its meaning." + axes,
        float_format="{:.6g}",
    )
    keys = set(zip(selected["pol"], selected["channel"], strict=True))
    data = return_dict["deconvolution"]
    planes = {
        key: fields
        for key, fields in data.items()
        if getattr(key, "time", 0) == 0
        and (int(getattr(key, "pol", -1)), int(getattr(key, "chan", -1))) in keys
    }
    document.preformatted(format_imaging_dict(planes))
    document._caption(
        "The record of "
        + (
            "every plane"
            if len(table) <= MAX_RECORD_PRINTED_PLANES
            else "the worst and the median plane of every Stokes plane"
        )
        + ", as print_imaging_dict prints it: the parameters and, per imaging "
        "cycle, the history."
    )


# The per-model-update fields of the record in the Asp table: (field, column).
_ASP_FIELDS = (
    ("n_point_components", "point"),
    ("n_scale_components", "scale"),
    ("n_residual_components", "residual-shaped"),
    ("n_significance_components", "significance"),
    ("n_hogbom_runs", "Hogbom runs"),
    ("n_switch_point_scales", "switches to points"),
    ("n_switch_fused", "fused switches"),
    ("n_switch_no_change", "no-change switches"),
    ("iter_done", "iterations"),
    ("model_flux", "model flux (Jy)"),
    ("model_flux_positive", "positive (Jy)"),
    ("model_flux_negative", "negative (Jy)"),
)


def _add_asp(document, parameters, record):
    """The Asp options of the run and, per model update of the deconvolved
    planes (all of at most :data:`MAX_RECORD_PRINTED_PLANES`, else the worst
    and the median of every Stokes plane), the components of every kind, the
    switches, the iterations and the model flux with its positive and
    negative parts."""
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
    if len(record) > MAX_RECORD_PRINTED_PLANES:
        picks = []
        for _, planes in record.groupby("stokes", sort=False):
            ordered = planes.assign(
                final=planes["peakres_final"].map(_magnitude)
            ).sort_values("final", kind="stable")
            picks += [ordered.index[-1], ordered.index[len(ordered) // 2]]
        record = record.loc[list(dict.fromkeys(picks))]
    rows = {}
    for _, row in record.iterrows():
        n_updates = _list(row.get("start_peakres")).size
        if not n_updates:
            continue
        for update in range(n_updates):
            values = {}
            for field, column in _ASP_FIELDS:
                series = _list(row.get(field))
                values[column] = series[update] if update < series.size else np.nan
            rows[(int(row["chan"]), str(row["stokes"]), update + 1)] = values
    if not rows:
        document.note("No plane was deconvolved: no Asp components.")
        return
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index = pd.MultiIndex.from_tuples(
        frame.index, names=["channel", "Stokes", "model update"]
    )
    document.table(
        frame,
        caption="Per model update: the components Asp subtracted of every kind, its "
        "switches, the iterations and the model flux after it with its positive and "
        "negative parts. The record keeps the counts of the scales, not their sizes: "
        "the scale of every component is recorded with record_iteration_history.",
        float_format="{:.6g}",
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


def _deconvolution_table(per_channel):
    """What :func:`~astroviper.distributed_applications.reports.report_plots.plot_deconvolution_summary`
    draws, as a table with a row for each plane."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import (
        brightness_unit,
    )

    stokes = list(per_channel["stokes"])
    shape = (len(per_channel["frequency"]), len(stokes))
    codes = np.asarray(per_channel["imaging_stop_code"], np.float64).ravel()
    cycles = np.repeat(np.asarray(per_channel["imaging_cycles"], np.float64), shape[1])
    columns = {
        "why it ended": [
            _IMAGING_STOP_TEXTS.get(code, "not recorded")
            for code in np.nan_to_num(codes, nan=-1).astype(int)
        ],
        "cycles": pd.array(cycles, dtype="Int64"),
        "iterations": pd.array(
            np.asarray(per_channel["iterations"], np.float64).ravel(), dtype="Int64"
        ),
    }
    for name, key in (
        ("largest residual, start", "peakres_start"),
        ("largest residual, end", "peakres_final"),
        ("threshold", "threshold"),
        ("residual rms", "residual_rms"),
    ):
        values = np.asarray(per_channel[key], np.float64)
        values = np.abs(np.broadcast_to(values, shape)).ravel()
        if np.isfinite(values).any():
            factor, unit = brightness_unit(np.nanmax(values))
            unit = unit.replace(" per ", "/")
            columns[f"{name} ({unit})"] = values * factor
    planes = [(channel, label) for channel in range(shape[0]) for label in stokes]
    return pd.DataFrame(
        columns, index=pd.MultiIndex.from_tuples(planes, names=["channel", "Stokes"])
    )


def add_deconvolution(document, return_dict, parameters=None):
    from astroviper.distributed_applications.reports.report import guarded
    from astroviper.distributed_applications.reports.report_plots import (
        plot_deconvolution_summary,
    )
    from astroviper.processing_functions.imaging.utils import (
        deconvolution_per_channel,
    )

    document.subsection("Deconvolution")
    if (return_dict.get("image_statistics") or {}).get("sky_residual") is None:
        document.note("No image statistics of the residual were recorded.")
        return
    per_channel = deconvolution_per_channel(return_dict)
    if per_channel is None:
        document.note(
            "No deconvolution (max_iter=0 or max_cycles=0): no stop codes, "
            "iterations or imaging cycles; the RMS of the residual (the dirty "
            "image) is in the image statistics."
        )
        return
    stokes = list(per_channel["stokes"])
    threshold = _threshold(parameters, (len(per_channel["frequency"]), len(stokes)))
    if threshold is not None and not np.any(np.isfinite(per_channel["threshold"])):
        # The record holds the threshold of each model update only.
        per_channel = {**per_channel, "threshold": threshold}
    with_beam_models = return_dict.get("measurement_equation") is not None
    axes = _AXES_OF_THE_RECORD if with_beam_models and "Q" in stokes else ""
    if len(per_channel["frequency"]) <= MAX_CHANNELS_IN_TABLES:
        document.table(
            _deconvolution_table(per_channel),
            caption="The deconvolution of each plane. Cycles: the imaging cycles of the "
            "channel. The largest residual is that inside of the mask, at the start of the "
            "first model update and at the end." + axes,
        )
    else:
        document.figure(
            plot_deconvolution_summary(
                **per_channel,
                imaging_stop_descriptions=_IMAGING_STOP_TEXTS,
                model_update_stop_descriptions=_MODEL_UPDATE_STOP_TEXTS,
            ),
            "deconvolution_of_the_channels",
            caption="A model update that did not run is not counted." + axes,
        )
    if not any(
        "model_update_stop_code" in fields
        for fields in return_dict["deconvolution"].values()
    ):
        document.note("The deconvolver recorded no model update stop codes.")
    if not np.any(np.isfinite(per_channel["entropy"])):
        document.note(
            "The final residual entropy is not a number for every plane: it is "
            "worked out only for a residual whose peak is at most entropy_max_snr "
            "times its RMS (and only for a run made with a report)."
        )
    record = _record(return_dict, stokes)
    if record is not None:
        guarded(
            document,
            "The imaging cycles figure",
            _add_convergence,
            record,
            threshold,
            stokes,
            axes,
        )
        guarded(document, "The first residual table", _add_first_residual, record, axes)
        guarded(
            document,
            "The deconvolution record",
            _add_record,
            return_dict,
            record,
            axes,
        )
        if "n_residual_components" in record:
            guarded(document, "The Asp section", _add_asp, parameters, record)
