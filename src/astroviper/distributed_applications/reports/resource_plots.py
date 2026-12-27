"""Plots of the per-task resource-usage series recorded by graphviper's monitor.

When a distributed application is run with ``monitor_resources_seconds`` set
(e.g. :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.image_cube_single_field`),
its ``return_dict["timing_node_tasks"]`` frame carries one sampled series per
node task as list-valued columns: ``time_seconds`` (relative to the task's own
start), ``cpu_percent`` (whole worker process incl. OpenMP threads, so >100%
is normal; newer graphviper also records the cumulative ``cpu_seconds``),
``memory_rss_bytes``, the cumulative syscall-level I/O counters
``read_chars`` / ``write_chars`` (Linux only; network filesystems such as
Lustre included), the scalar ``sample_interval_seconds`` and the wall-clock
anchor ``start_unixtime``.

Four complementary views:

* :func:`plot_task_resource_usage` -- tasks aligned at their OWN start
  (t=0 = task start): a subsample of individual task curves plus the average
  over the tasks. "What does a typical task do?"
* :func:`plot_cluster_resource_usage` -- tasks placed at their wall-clock
  position via ``start_unixtime`` and SUMMED over the tasks, as bin means:
  busy cores, total RSS, aggregate I/O rate. "What was the whole cluster
  doing at each moment of the run?"
* :func:`plot_core_resource_usage` -- the same bins per worker slot (a core
  when workers are single-threaded, one per core): the peak, mean, median
  and minimum over the slots of CPU, RSS and the read/write rates. "How
  evenly were the cores loaded?"
* :func:`plot_task_stream` -- a Dask-dashboard-style per-worker-process
  timeline: one lane per worker slot, each task drawn as load / science /
  write segments, plus a running-task utilization panel, a logged
  efficiency decomposition and -- given the application's own step list
  (``timing_phases``) -- a strip of the distributed application's setup
  (every driver step before the compute call), compute and finalize steps,
  so the timeline accounts for the entire distributed application call.
  Unlike the three views above it needs only the
  wall-clock anchor ``start_unixtime`` (recorded by the node task itself),
  NOT the monitor's sampled series, so it works with
  ``monitor_resources_seconds=None``.

The task-time figures read the node tasks' timings:
:func:`plot_task_time_drift` (the drift of the non-I/O task time within a
run, with the worker state and the page faults),
:func:`plot_fault_time_correlation`, :func:`plot_task_time_distribution`,
:func:`plot_task_phase_times`, :func:`plot_task_times_per_host` and
:func:`plot_task_maps` (per task on the grid of its chunks).

All accept the full return dict or the ``timing_node_tasks`` frame directly,
and skip gracefully (with a logged note) when the needed columns are absent.
:func:`performance_measures` gives the performance measures of a run (the
RADPS benchmarking memo's speedups and parallel efficiencies), which the task
stream logs. The worker slots, hosts and memory come from the run's
``return_dict["compute_resources"]``
(:func:`~astroviper.utils.data_partitioning.get_compute_resources`), or from
a ``compute_resources`` argument, which replaces it.

Over several runs, :func:`plot_scaling` draws the performance measures, the
total time or the throughput, and :func:`plot_efficiency_loss_decomposition`
splits each run's wall clock into useful work and losses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import toolviper.utils.logger as logger

from astroviper.distributed_applications.reports.figure_style import (
    COLORS,
    FIGURE_WIDTH,
    GRID,
    INK,
    MUTED,
    TEXT_SIZE,
    TITLE_SIZE,
    add_color_bar,
    color_scale,
    count_text,
    finish_figure,
    image_title,
    in_report_style,
    line_style,
    number_text,
    page_figure,
    panel_title,
    text_width,
    wrap_text,
)

__all__ = [
    "performance_measures",
    "phase_name",
    "plot_task_resource_usage",
    "plot_cluster_resource_usage",
    "plot_core_resource_usage",
    "plot_task_time_drift",
    "plot_fault_time_correlation",
    "plot_task_time_distribution",
    "plot_task_phase_times",
    "plot_task_times_per_host",
    "plot_task_maps",
    "plot_task_stream",
    "plot_scaling",
    "plot_efficiency_loss_decomposition",
    "plot_application_task_stream",
    "assign_task_stream_lanes",
    "IMAGING_TASK_STREAM_COLUMNS",
]

# The node task timing columns plot_task_stream draws by default, those of the
# imaging node task: the task's total time, the columns of its load segment
# and the column of its write segment.
IMAGING_TASK_STREAM_COLUMNS = {
    "task": "T_image_cube_task",
    "load": ("T_make_empty_image", "T_load"),
    "write": "T_write",
}

# The parts of a task in the task stream.
_LOAD_COLOR, _WRITE_COLOR, _SCIENCE_COLOR, _POST_COLOR = COLORS[:4]
_PRE_COLOR = MUTED
# The default phases of a task (_segment_columns): their names in a figure and colors.
_SEGMENTS = {
    "load": ("loading", _LOAD_COLOR),
    "non-I/O": ("processing", _SCIENCE_COLOR),
    "write": ("writing", _WRITE_COLOR),
}

# The x axis of the figures over the wall clock of the run.
_WALL_CLOCK_LABEL = "Time since the start of the first task (s)"

_DRIVER_SETUP_LABEL = "setup"
_DRIVER_COMPUTE_LABEL = "computation"
_DRIVER_UNTIMED_LABEL = "not timed"
# Everything before compute is drawn as ONE light-red "setup" segment (its
# per-step breakdown goes to the logged summary and the HTML tooltip); the
# compute window is near-white so it reads as "see the panels below", the
# finalize steps get pale colors from the palette, untimed gaps gray.
_DRIVER_SETUP_COLOR = "#fbb4ae"
_DRIVER_STEP_COLORS = [
    "#8dd3c7",
    "#bebada",
    "#80b1d3",
    "#fdb462",
    "#b3de69",
    "#fccde5",
    "#bc80bd",
    "#ccebc5",
    "#ffed6f",
]
_DRIVER_COMPUTE_COLOR = "#eef3fa"
_DRIVER_UNTIMED_COLOR = "#d9d9d9"


def _driver_steps(timing_phases):
    """The ``(label, key)`` steps of a phase layout before and after its
    ``T_compute_dask_graph`` step, in layout order."""
    steps = [step for _, _, phase_steps in timing_phases for step in phase_steps]
    keys = [key for _, key in steps]
    if "T_compute_dask_graph" not in keys:
        raise ValueError(
            "timing_phases has no T_compute_dask_graph step, so its steps "
            "cannot be placed before and after the compute call."
        )
    split = keys.index("T_compute_dask_graph")
    return steps[:split], steps[split + 1 :]


# Look of the performance figures. The two windows of the performance measures
# (RADPS benchmarking memo): map reduce (t3 - t1) and end to end (t3 - t0).
_WINDOW_NAMES = {"map_reduce": "map reduce", "end_to_end": "end to end"}
_WINDOW_STYLES = {
    "map_reduce": {"marker": "o", "color": "C0"},
    "end_to_end": {"marker": "s", "color": "C1"},
}
# The ideal reference (S = p, E = 1) of every speedup and efficiency figure.
_IDEAL_LINE = {"linestyle": "--", "color": "black"}
# Symbols and legend labels of the measures of performance_measures: absolute
# (the run's own work W over its window) and relative (to the baseline run).
_MEASURE_SYMBOLS = {
    "speedup_map_reduce": r"$S^{mr}$",
    "speedup_end_to_end": r"$S^{e2e}$",
    "speedup_map_reduce_relative": r"$S^{mr,rel}$",
    "speedup_end_to_end_relative": r"$S^{e2e,rel}$",
    "parallel_efficiency_map_reduce": r"$E^{mr}$",
    "parallel_efficiency_end_to_end": r"$E^{e2e}$",
    "parallel_efficiency_map_reduce_relative": r"$E^{mr,rel}$",
    "parallel_efficiency_end_to_end_relative": r"$E^{e2e,rel}$",
}
_MEASURE_LABELS = {
    "speedup_map_reduce": r"map reduce: $S^{mr} = W/(t_3-t_1)$",
    "speedup_end_to_end": r"end to end: $S^{e2e} = W/(t_3-t_0)$",
    "speedup_map_reduce_relative": (
        r"map reduce: $S^{mr,rel} = p_{\min}\,(t_3-t_1)_{\min}/(t_3-t_1)$"
    ),
    "speedup_end_to_end_relative": (
        r"end to end: $S^{e2e,rel} = p_{\min}\,(t_3-t_0)_{\min}/(t_3-t_0)$"
    ),
    "parallel_efficiency_map_reduce": r"map reduce: $E^{mr} = S^{mr}/p$",
    "parallel_efficiency_end_to_end": r"end to end: $E^{e2e} = S^{e2e}/p$",
    "parallel_efficiency_map_reduce_relative": (
        r"map reduce: $E^{mr,rel} = S^{mr,rel}/p$"
    ),
    "parallel_efficiency_end_to_end_relative": (
        r"end to end: $E^{e2e,rel} = S^{e2e,rel}/p$"
    ),
}
# Weak scaling: the relative measures scale the baseline's ideal window by the
# work ratio W/W0.
_WEAK_RELATIVE_LABELS = {
    "speedup_map_reduce_relative": (
        r"map reduce: $S^{mr,rel} = p_0\,(W/W_0)\,(t_3-t_1)_0/(t_3-t_1)$"
    ),
    "speedup_end_to_end_relative": (
        r"end to end: $S^{e2e,rel} = p_0\,(W/W_0)\,(t_3-t_0)_0/(t_3-t_0)$"
    ),
    "parallel_efficiency_map_reduce_relative": _MEASURE_LABELS[
        "parallel_efficiency_map_reduce_relative"
    ],
    "parallel_efficiency_end_to_end_relative": _MEASURE_LABELS[
        "parallel_efficiency_end_to_end_relative"
    ],
}
# The parts of the wall clock in the efficiency-loss decomposition, bottom to
# top: name and colour.
_LOSS_PARTS = (
    ("useful work", "#009E73"),
    ("ramp", "tab:blue"),
    ("in-window gaps", "tab:cyan"),
    ("straggler tail", "tab:red"),
    ("pre-map", "tab:gray"),
    ("post-map", "tab:purple"),
    ("fixed costs", "tab:brown"),
)


def _driver_timeline(driver_timing, compute_start, compute_end, t0_abs, timing_phases):
    """Place the driver's setup/finalize steps on the run's wall clock.

    ``driver_timing`` is the application's ``timing_distributed_application``
    dict (or the same keys pulled from a benchmark overall row) and
    ``timing_phases`` its phase layout, the application's
    ``DISTRIBUTED_APPLICATION_TIMING_PHASES``: the steps before
    ``T_compute_dask_graph`` are the setup, those after it the finalize steps
    (:func:`_driver_steps`), listed in layout order. EVERYTHING before the
    measured compute start is drawn as one "setup" segment (starting at the
    absolute ``application_start_unixtime`` anchor when recorded, else at
    compute start minus the summed setup steps); the
    finalize steps run forward from the compute end, with any leftover time
    before the ``application_end_unixtime`` anchor shown as an "(untimed)"
    gray segment, so the timeline spans the ENTIRE application call.

    Returns ``(segments, app_start_rel, app_end_rel, color_of, setup_detail)``
    -- segments as ``(label, start, end)`` in seconds relative to ``t0_abs``
    (the first task start), ``color_of`` mapping each label to its color and
    ``setup_detail`` the per-step ``(label, seconds)`` breakdown of the setup
    segment -- or None when ``driver_timing``, ``timing_phases`` or the
    compute anchors are unavailable.
    """
    if (
        not driver_timing
        or timing_phases is None
        or compute_start is None
        or compute_end is None
    ):
        return None

    def get(key):
        value = driver_timing.get(key)
        if value is None:
            return None
        value = float(value)
        return None if np.isnan(value) else value

    pre_steps, post_steps = _driver_steps(timing_phases)
    pre = [(lbl, get(k)) for lbl, k in pre_steps if get(k) is not None]
    post = [(lbl, get(k)) for lbl, k in post_steps if get(k) is not None]
    if not pre and not post:
        return None

    rel_cs, rel_ce = compute_start - t0_abs, compute_end - t0_abs
    setup_start = rel_cs - sum(dur for _, dur in pre)
    app_start = get("application_start_unixtime")
    app_start_rel = setup_start if app_start is None else app_start - t0_abs
    setup_detail = list(pre)
    if app_start is not None and setup_start - app_start_rel > 0.05:
        setup_detail.insert(0, (_DRIVER_UNTIMED_LABEL, setup_start - app_start_rel))
    segments = []
    if rel_cs - app_start_rel > 0:
        segments.append((_DRIVER_SETUP_LABEL, app_start_rel, rel_cs))
    segments.append((_DRIVER_COMPUTE_LABEL, rel_cs, rel_ce))
    cursor = rel_ce
    for lbl, dur in post:
        segments.append((lbl, cursor, cursor + dur))
        cursor += dur
    app_end = get("application_end_unixtime")
    app_end_rel = cursor if app_end is None else app_end - t0_abs
    if app_end is not None and app_end_rel - cursor > 0.05:
        segments.append((_DRIVER_UNTIMED_LABEL, cursor, app_end_rel))

    color_of, palette = {}, iter(_DRIVER_STEP_COLORS * 3)
    for lbl, _, _ in segments:
        if lbl not in color_of:
            if lbl == _DRIVER_SETUP_LABEL:
                color_of[lbl] = _DRIVER_SETUP_COLOR
            elif lbl == _DRIVER_COMPUTE_LABEL:
                color_of[lbl] = _DRIVER_COMPUTE_COLOR
            elif lbl == _DRIVER_UNTIMED_LABEL:
                color_of[lbl] = _DRIVER_UNTIMED_COLOR
            else:
                color_of[lbl] = next(palette)
    return segments, app_start_rel, app_end_rel, color_of, setup_detail


def _task_columns(task_columns):
    """The node task timing columns: ``task_columns`` over the imager's."""
    return {**IMAGING_TASK_STREAM_COLUMNS, **(task_columns or {})}


def _with_imaging_task_columns(tasks, task_columns):
    """A copy of ``tasks`` with the ``task_columns`` timings under the imager's
    column names, which the task stream draws. A load column the frame lacks
    is left out of the load segment, with a logged note."""
    columns = _task_columns(task_columns)
    for column in columns["load"]:
        if column not in tasks.columns:
            logger.info(
                f"task stream: no {column} column; left out of the load segment"
            )
    load = [column for column in columns["load"] if column in tasks.columns]
    task = tasks[columns["task"]]
    load_time = tasks[load].sum(axis=1) if load else 0.0
    write_time = tasks[columns["write"]] if columns["write"] else 0.0
    tasks = tasks.copy()
    tasks["T_image_cube_task"] = task
    tasks["T_make_empty_image"] = 0.0
    tasks["T_load"] = load_time
    tasks["T_write"] = write_time
    return tasks


def _as_timing_frame(source):
    """Accept an application return dict or the timing_node_tasks frame."""
    if isinstance(source, dict):
        source = source["timing_node_tasks"]
    if not isinstance(source, pd.DataFrame):
        raise TypeError(
            "expected the application return dict or its 'timing_node_tasks' "
            f"DataFrame, got {type(source).__name__}"
        )
    return source.reset_index(drop=True)


def _cpu_seconds(row):
    """Cumulative CPU seconds of a task's worker process at each sample.

    From graphviper's ``cpu_seconds`` series when recorded. Older series only
    have ``cpu_percent``, the average over each sample's interval, so
    cpu_percent[k] * (t[k] - t[k-1]) rebuilds the increments; their sample 0
    covered only the microseconds after psutil's baseline call (0 or up to
    ~15,000 %) and is left out.
    """
    c = row.get("cpu_seconds")
    if isinstance(c, (list, np.ndarray)):
        return np.asarray(c, dtype=float)
    t = np.asarray(row["time_seconds"], dtype=float)
    pct = np.asarray(row["cpu_percent"], dtype=float)
    return np.concatenate(([0.0], np.cumsum(pct[1:] / 100.0 * np.diff(t))))


def _cpu_percent_series(t, c, interval):
    """CPU % over each sample interval from the cumulative CPU seconds ``c``,
    with graphviper's edge rule: a last interval shorter than half the sample
    interval is merged into the one before, and sample 0, which has no
    interval, repeats sample 1."""
    if len(t) > 2 and t[-1] - t[-2] < 0.5 * interval:
        t, c = np.delete(t, -2), np.delete(c, -2)
    if len(t) < 2:
        return t, np.zeros_like(t)
    dt = np.diff(t)
    pct = np.divide(100.0 * np.diff(c), dt, out=np.zeros_like(dt), where=dt > 0)
    return t, np.concatenate((pct[:1], pct))


def _time_integral(t, v):
    """Cumulative trapezoid integral of ``v`` over ``t``, 0 at the first sample."""
    return np.concatenate(([0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))))


def _bin_increments(edges, offset, t_rel, cumulative):
    """Increase of a task's cumulative series within each bin of ``edges``
    (run clock); 0 in bins before the task starts and after it ends."""
    return np.diff(np.interp(edges - offset, t_rel, cumulative))


def _display_bins(span, interval, period, bin_seconds=None):
    """Bin edges over the run [0, span]: about 600 bins of a whole number of
    sample intervals. Once a bin would be longer than a quarter of the task
    period it is a whole number of task periods instead, so the bin means do
    not alias the workers' lockstep reads and write bursts. ``bin_seconds``,
    when given, replaces that choice, up to half the run so that there are
    at least two bins. The last bin ends at ``span``; one shorter than half
    a bin is merged into the bin before.
    Returns (bin width, edges)."""
    b = span / 600 if bin_seconds is None else min(bin_seconds, span / 2)
    if bin_seconds is None and period > 0 and b > 0.25 * period:
        b = period * max(1, round(b / period))
    binw = interval * max(1, round(b / interval))
    edges = np.append(np.arange(0.0, span, binw), span)
    if len(edges) > 2 and edges[-1] - edges[-2] < 0.5 * binw:
        edges = np.delete(edges, -2)
    return binw, edges


def _running_task_count(starts, ends):
    """The number of running tasks from their start and end times: returns
    ``(event_times, running)``, the count after each event in time order."""
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)
    events = np.concatenate([starts, ends])
    deltas = np.concatenate([np.ones(len(starts)), -np.ones(len(ends))])
    order = np.argsort(events, kind="stable")
    return events[order], np.cumsum(deltas[order])


def _non_io_task_time(tasks, task_columns=None):
    """Every task's time outside its load and write segments (seconds): the
    task column minus the load columns present (NaN skipped) and the write
    column (see :data:`IMAGING_TASK_STREAM_COLUMNS`)."""
    columns = _task_columns(task_columns)
    load = [column for column in columns["load"] if column in tasks.columns]
    value = tasks[columns["task"]].to_numpy(dtype=float)
    if load:
        value = value - tasks[load].sum(axis=1).to_numpy(dtype=float)
    if columns["write"]:
        value = value - tasks[columns["write"]].to_numpy(dtype=float)
    return value


def _task_start_bins(tasks, values, n_bins):
    """The median of ``values`` (one per task) in ``n_bins`` quantile bins of
    the tasks' ``start_unixtime``; tasks with a non-finite value or start are
    left out. Returns a DataFrame with one row per bin: ``bin``, ``hours``
    (the mean start in the bin, hours after the first start), ``fraction``
    (the bin's position in the run, ``(bin + 0.5) / n_bins``) and
    ``median``."""
    start = tasks["start_unixtime"].to_numpy(dtype=float)
    values = np.asarray(values, dtype=float)
    keep = np.isfinite(start) & np.isfinite(values)
    if not keep.any():
        return pd.DataFrame(columns=["bin", "hours", "fraction", "median"])
    start, values = start[keep], values[keep]
    binned = (
        pd.DataFrame(
            {
                "bin": pd.qcut(start, n_bins, labels=False, duplicates="drop"),
                "hours": (start - start.min()) / 3600,
                "value": values,
            }
        )
        .groupby("bin")
        .agg(hours=("hours", "mean"), median=("value", "median"))
        .reset_index()
    )
    binned["fraction"] = (binned["bin"] + 0.5) / n_bins
    return binned[["bin", "hours", "fraction", "median"]]


def _is_series(value):
    """Whether a timing-frame cell holds a sampled series."""
    return isinstance(value, (list, np.ndarray))


def _per_task_totals(tasks):
    """Per-task totals of the monitor's series, aligned with ``tasks``: the
    CPU seconds (``cpu_seconds``), the mean CPU over the task (%,
    ``mean_cpu_percent``), the peak resident memory (``peak_rss_gib``) and
    the GiB read and written (``read_gib``, ``written_gib``); NaN where a
    series is absent or has fewer than 2 samples."""
    names = ("cpu_seconds", "mean_cpu_percent", "peak_rss_gib", "read_gib")
    rows = []
    for _, row in tasks.iterrows():
        totals = dict.fromkeys((*names, "written_gib"), np.nan)
        t = row.get("time_seconds")
        cpu = row.get("cpu_seconds")
        if not _is_series(cpu):
            cpu = row.get("cpu_percent")
        if _is_series(t) and len(t) >= 2 and _is_series(cpu) and len(cpu) >= 2:
            c = _cpu_seconds(row)
            totals["cpu_seconds"] = c[-1] - c[0]
            span = float(t[-1] - t[0])
            if span > 0:
                totals["mean_cpu_percent"] = 100.0 * totals["cpu_seconds"] / span
        rss = row.get("memory_rss_bytes")
        if _is_series(rss) and len(rss) >= 2:
            totals["peak_rss_gib"] = float(np.max(rss)) / 2**30
        for column, key in (("read_chars", "read_gib"), ("write_chars", "written_gib")):
            c = row.get(column)
            if _is_series(c) and len(c) >= 2:
                totals[key] = (float(c[-1]) - float(c[0])) / 2**30
        rows.append(totals)
    return pd.DataFrame(rows, index=tasks.index, columns=[*names, "written_gib"])


def _compute_resources(source, compute_resources):
    """The compute resources of a run: ``compute_resources`` when given (it
    replaces the recorded ones), else the return dict's
    ``"compute_resources"``; ``{}`` when neither is known. Checked with
    :func:`~astroviper.utils.data_partitioning.check_compute_resources`."""
    from astroviper.utils.data_partitioning import check_compute_resources

    if compute_resources is not None:
        resources = compute_resources
    elif isinstance(source, dict):
        resources = source.get("compute_resources") or {}
    else:
        resources = {}
    if resources:
        check_compute_resources(resources)
    return resources


def _n_worker_slots(resources, map_tasks):
    """p, the tasks that can run at once, and where it comes from: the
    recorded ``n_worker_slots``, else the lanes of the map tasks
    (:func:`assign_task_stream_lanes` of a frame with ``start_unixtime``,
    ``T_image_cube_task``, ``hostname`` and, when recorded, the execution
    identity). Returns ``(n_worker_slots, "recorded" or "lane packing")``."""
    if resources.get("n_worker_slots") is not None:
        return int(resources["n_worker_slots"]), "recorded"
    return assign_task_stream_lanes(map_tasks)[2], "lane packing"


def _n_hosts(resources):
    """The recorded number of hosts with workers; None when not recorded."""
    return resources.get("n_hosts")


def _hosts_text(n_hosts):
    """``"1 host"``, ``"2 hosts"``."""
    return count_text(n_hosts, "hosts")


def _host_worker_layout(resources, hostname):
    """``(n_workers, n_worker_slots)`` of the host ``hostname``: from the
    recorded ``hosts``, else the totals spread evenly over ``n_hosts``; None
    when a value is not known."""
    hosts = resources.get("hosts")
    if hosts:
        host = hosts.get(hostname) or {}
        n_workers, n_slots = host.get("n_workers"), host.get("n_worker_slots")
    else:
        n_hosts = resources.get("n_hosts")
        n_workers, n_slots = resources.get("n_workers"), resources.get("n_worker_slots")
        if not n_hosts or n_workers is None or n_slots is None:
            return None
        n_workers, n_slots = n_workers / n_hosts, n_slots / n_hosts
    if not n_workers or n_slots is None:
        return None
    return n_workers, n_slots


def _shared_cumulative(c, d):
    """A cumulative per-process series rebased to 0 at its first sample, each
    increment divided by that sample's divisor ``d`` (a scalar 1.0 when the
    task owns its worker process; see :func:`_worker_share_divisors`)."""
    inc = np.diff(np.asarray(c, dtype=float))
    if not np.isscalar(d):
        inc = inc / np.asarray(d, dtype=float)[1:]
    return np.concatenate(([0.0], np.cumsum(inc)))


def _worker_share_divisors(df, compute_resources):
    """Per-task arrays (aligned with each task's ``time_seconds`` samples) of
    the estimated number of concurrent tasks sharing the task's worker process.

    The monitor samples the WHOLE worker process, so when a worker runs
    several task threads at once every concurrent task in that worker reports
    the same process-wide series: summing over tasks overcounts, and a single
    task's series is not its own. Dividing each sample by this factor makes
    per-task values approximately the task's share and makes cluster-wide
    sums count each process once. With ``(w, s)`` the workers and worker
    slots of the task's host (:func:`_host_worker_layout`) and ``k(t)`` the
    tasks running on that host at wall-clock instant t, the factor assumes
    the scheduler spreads tasks evenly over a host's workers:

        share(t) = clip(k(t) / w, 1, s / w)

    This is exact for W workers x 1 thread (share = 1) and 1 worker x T
    threads (share = k).

    Returns None when no correction is needed (every host has one slot per
    worker) or none is possible (layout of a host unknown, no hostname or no
    ``start_unixtime``), logging a warning when the threads per worker
    exceed 1.
    """
    n_workers = compute_resources.get("n_workers")
    n_slots = compute_resources.get("n_worker_slots")
    threads = n_slots / n_workers if n_workers and n_slots else None
    layouts = {}
    if "hostname" in df.columns:
        layouts = {
            host: _host_worker_layout(compute_resources, host)
            for host in df["hostname"].unique()
        }
    if not layouts or any(layout is None for layout in layouts.values()):
        if threads is not None and threads > 1:
            logger.warning(
                f"WARNING: {threads:g} task threads share each worker process, "
                "but the compute resources give no layout of the workers on "
                "every host: the sums count each worker process once per "
                "concurrent task (overcounted)."
            )
        return None
    if all(s / w <= 1 for w, s in layouts.values()):
        return None
    if "start_unixtime" not in df.columns or df["start_unixtime"].isna().any():
        logger.warning(
            "WARNING: task threads share each worker process but not every "
            "task has a start_unixtime to estimate its share: the series are "
            "the raw, process-wide (overcounted) ones."
        )
        return None
    starts = df["start_unixtime"].to_numpy(dtype=float)
    ends = starts + np.array([t[-1] for t in df["time_seconds"]], dtype=float)
    hosts = df["hostname"].to_numpy()
    divisors = [None] * len(df)
    for host, (w, s) in layouts.items():
        idx = np.flatnonzero(hosts == host)
        s_sorted = np.sort(starts[idx])
        e_sorted = np.sort(ends[idx])
        for i in idx:
            t_abs = starts[i] + np.asarray(df["time_seconds"].iloc[i], dtype=float)
            k = np.searchsorted(s_sorted, t_abs, side="right") - np.searchsorted(
                e_sorted, t_abs, side="left"
            )
            divisors[i] = np.clip(k / w, 1.0, max(1.0, s / w))
    return divisors


def _binned_maximum(df, edges, column, scale, divisors):
    """The maximum of a task series in each bin of ``edges`` (run clock, 0 at
    the first task start) over the samples in the bin and the values
    interpolated at the edges a task spans (for bins shorter than the sample
    interval); NaN in bins without a task. Each sample is multiplied by
    ``scale`` and divided by its divisor (:func:`_worker_share_divisors`)."""
    starts = df["start_unixtime"].to_numpy(dtype=float)
    run_t0 = starts.min()
    n_bins = len(edges) - 1
    maximum = np.full(n_bins, np.nan)
    for i in range(len(df)):
        t_rel = np.asarray(df["time_seconds"].iloc[i], dtype=float)
        offset = starts[i] - run_t0
        d = divisors[i] if divisors is not None else 1.0
        v = np.asarray(df[column].iloc[i], dtype=float) * scale / d
        k = np.searchsorted(edges, offset + t_rel, side="right") - 1
        ok = (k >= 0) & (k < n_bins)
        np.fmax.at(maximum, k[ok], v[ok])
        at_edges = np.flatnonzero((edges >= offset) & (edges <= offset + t_rel[-1]))
        v_edges = np.interp(edges[at_edges] - offset, t_rel, v)
        for kk in (at_edges, at_edges - 1):
            ok = (kk >= 0) & (kk < n_bins)
            np.fmax.at(maximum, kk[ok], v_edges[ok])
    return maximum


def _performance_figure(figsize, n_rows=1, n_columns=1, **subplot_kwargs):
    """A figure of the performance look and its axes, without pyplot:
    returns ``(Figure, axes)`` from ``Figure.subplots``."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=figsize)
    return figure, figure.subplots(n_rows, n_columns, **subplot_kwargs)


def _wall_clock_figure(n_main_panels, panel_height=2.2):
    """A figure over the run's wall clock: ``n_main_panels`` panels of
    ``panel_height`` inches and below them the strip of the running tasks,
    sharing x, gridded. Returns ``(Figure, main axes, strip axis)``."""
    figure, axes = page_figure(
        n_main_panels * panel_height + 0.9,
        n_main_panels + 1,
        1,
        sharex=True,
        height_ratios=[panel_height] * n_main_panels + [0.8],
    )
    for ax in axes[:, 0]:
        ax.grid(True, **GRID)
        ax.set_axisbelow(True)
    axes[-1, 0].set_xlabel(_WALL_CLOCK_LABEL)
    axes[-1, 0].set_ylabel("Running\ntasks")
    return figure, list(axes[:-1, 0]), axes[-1, 0]


def _figure_save_paths(save_path, keys):
    """``{key: PNG path}`` of the figures ``keys`` for ``save_path`` (``{}``
    for None): the field ``{figure}`` in it is replaced by the key. Raises
    ValueError for several figures and no field, so a call can refuse before
    it draws."""
    if save_path is None:
        return {}
    keys = list(keys)
    if len(keys) > 1 and "{figure}" not in save_path:
        raise ValueError(
            f"save_path {save_path!r} needs the field {{figure}}, replaced by "
            f"each of the figures {keys}."
        )
    return {key: save_path.replace("{figure}", key) for key in keys}


def _save_figures(figures, save_path):
    """Save the figures ``{key: Figure or None}`` as PNG (dpi 150, tight box)
    at the paths of :func:`_figure_save_paths` and log each path."""
    for key, path in _figure_save_paths(save_path, figures).items():
        if figures[key] is not None:
            figures[key].savefig(path, dpi=150, bbox_inches="tight")
            logger.info(f"wrote {path}")


def _note_lines(notes):
    """``notes`` (a str, a sequence of str or None) as a list without empty ones."""
    if isinstance(notes, str):
        notes = [notes]
    return [note for note in (notes or ()) if note]


def _add_notes(figure, notes):
    """Write ``notes`` (a str or a sequence of str; empty ones skipped) along
    the bottom of ``figure``."""
    notes = _note_lines(notes)
    if notes:
        figure.text(
            0.5,
            0.005,
            "\n".join(notes),
            ha="center",
            va="bottom",
            fontsize=9,
            color="dimgray",
        )


def _number_text(value):
    """A tick number: an integer without decimals."""
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:g}"


def _parallelism_ticks(ax, x, parallelism, x_label):
    """Two-line x ticks at the unique ``x``: the value over the worker slots p
    of the runs there (``/``-joined when they differ), and the label
    ``x_label + " (total parallel workers)"``. No change when no run has a
    p."""
    slots = {}
    for value, p in zip(x, parallelism, strict=True):
        if p is not None and np.isfinite(p):
            slots.setdefault(value, set()).add(int(p))
    if not slots:
        return
    ticks = sorted(slots)
    ax.set_xticks(
        ticks,
        [
            f"{_number_text(v)}\n{'/'.join(str(p) for p in sorted(slots[v]))}"
            for v in ticks
        ],
    )
    ax.set_xlabel(x_label + " (total parallel workers)")


def _value_ticks(ax, x, x_label):
    """x ticks at exactly the values ``x``, comma-formatted, and the label."""
    ax.set_xticks(list(x), [f"{v:,}" for v in x])
    ax.set_xlabel(x_label)


def _node_units_axis(ax, parallelism, n_nodes):
    """A right-hand axis of a worker-unit speedup in node units (worker units
    over the worker slots per node), added only when the runs share one
    number of worker slots per node; returns it, or None."""
    per_node = np.unique(
        np.round(np.asarray(parallelism, dtype=float) / np.asarray(n_nodes, float), 6)
    )
    if len(per_node) != 1:
        return None
    slots = float(per_node[0])
    secondary = ax.secondary_yaxis(
        "right", functions=(lambda v: v / slots, lambda v: v * slots)
    )
    secondary.set_ylabel(f"Speedup (node units, {slots:g} workers/node)")
    return secondary


def _band_or_auto(values, band, inside=0.95):
    """``band`` if at least ``inside`` of the finite ``values`` fall in it, else
    None (autoscale): a fixed band of one data set leaves others blank."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not band or not len(v):
        return band
    return band if np.mean((v >= band[0]) & (v <= band[1])) >= inside else None


def _band_or_minimum_span(ax, values, band):
    """y-limits of a binned median-time panel: ``band`` when the values fit it
    (:func:`_band_or_auto`), else a range around the median at least as wide,
    relative to it, as the 35-55 s band is around 45 s (+-22 %), so a 1 %
    wobble looks like 1 % in every figure."""
    band = _band_or_auto(values, band)
    if band:
        ax.set_ylim(*band)
        return
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v):
        c = float(np.median(v))
        half = max(0.22 * abs(c), 0.55 * float(v.max() - v.min()))
        ax.set_ylim(c - half, c + half)


def _placed_on_wall_clock(df, caller):
    """Whether the tasks' series can be placed on the run's wall clock; logs
    why not."""
    if "cpu_percent" not in df.columns:
        logger.info(
            f"{caller}: no resource series recorded "
            "(monitoring off or psutil missing); skipping."
        )
        return False
    if "start_unixtime" not in df.columns or df["start_unixtime"].isna().all():
        logger.info(
            f"{caller}: no start_unixtime column (recorded "
            "with an older graphviper); tasks cannot be placed on the run's "
            "wall clock -- use plot_task_resource_usage instead."
        )
        return False
    n_missing = int(df["start_unixtime"].isna().sum())
    if n_missing:
        logger.warning(
            f"{caller}: {n_missing} of {len(df)} tasks have no start_unixtime "
            "and cannot be placed on the run's wall clock; skipping."
        )
        return False
    # The wall-clock bins are whole sample intervals: a run shorter than two
    # of them has at most one bin, which draws no line.
    interval = float(df["sample_interval_seconds"].iloc[0])
    starts = df["start_unixtime"].to_numpy(dtype=float)
    ends = starts + np.array([t[-1] for t in df["time_seconds"]], dtype=float)
    span = float(ends.max() - starts.min())
    if span < 2.0 * interval:
        logger.info(
            f"{caller}: the tasks span {span:.3g} s of wall clock, less than two "
            f"sample intervals of the resource monitor ({interval:g} s), too "
            "few to draw on the run's wall clock (the per-task figures show "
            "the samples); skipping."
        )
        return False
    return True


def _binned_task_series(df, slot=None, bin_seconds=None, divisors=None):
    """Bin sums of the tasks' cumulative series on the run's wall clock, on
    the bins of :func:`_display_bins`.

    Returns ``(binw, edges, sums)``. ``sums[key]`` has one row per slot
    (task i adds to row ``slot[i]``; all tasks to row 0 when ``slot`` is
    None) and holds the task-seconds (``running``), CPU seconds (``cpu``),
    the time integral of RSS in GiB s (``rss``) and, when recorded, the GiB
    read and written (``read``, ``write``) in each bin. With ``divisors``
    (:func:`_worker_share_divisors`) every CPU, RSS and I/O sample counts as
    the task's share of its worker process.
    """
    interval = float(df["sample_interval_seconds"].iloc[0])
    starts = df["start_unixtime"].to_numpy(dtype=float)
    rel_end = np.array([t[-1] for t in df["time_seconds"]], dtype=float)
    run_t0 = starts.min()
    span = (starts + rel_end).max() - run_t0
    period = float(np.median([t[-1] - t[0] for t in df["time_seconds"]]))
    binw, edges = _display_bins(span, interval, period, bin_seconds)
    slot = np.zeros(len(df), dtype=int) if slot is None else np.asarray(slot)
    io = {"read": "read_chars", "write": "write_chars"}
    if "read_chars" not in df.columns or df["read_chars"].isna().all():
        io = {}
    sums = {
        key: np.zeros((slot.max() + 1, len(edges) - 1))
        for key in ("running", "cpu", "rss", *io)
    }
    for i, row in df.iterrows():
        t_rel = np.asarray(row["time_seconds"], dtype=float)
        offset = starts[i] - run_t0
        s = slot[i]
        d = 1.0 if divisors is None else divisors[i]
        sums["running"][s] += _bin_increments(edges, offset, t_rel, t_rel - t_rel[0])
        cpu = _cpu_seconds(row)
        cpu = cpu - cpu[0] if divisors is None else _shared_cumulative(cpu, d)
        sums["cpu"][s] += _bin_increments(edges, offset, t_rel, cpu)
        rss = np.asarray(row["memory_rss_bytes"], dtype=float) / 2**30 / d
        sums["rss"][s] += _bin_increments(
            edges, offset, t_rel, _time_integral(t_rel, rss)
        )
        for key, col in io.items():
            c = np.asarray(row[col], dtype=float)
            c = c - c[0] if divisors is None else _shared_cumulative(c, d)
            sums[key][s] += _bin_increments(edges, offset, t_rel, c / 2**30)
    return binw, edges, sums


def _plot_task_series(
    ax,
    df,
    column,
    scale=1.0,
    color=COLORS[0],
    name="",
    max_task_lines=200,
    subtract_first=False,
    divisors=None,
):
    """Draw one task-aligned series on ``ax``: a subsample of tasks as faint
    lines plus the average over the tasks.

    ``subtract_first`` rebases each task's series to its first sample -- needed
    for the I/O counters, which are cumulative over the WORKER PROCESS lifetime
    (a task run late in a sweep starts far into its worker's counter). Such
    cumulative series are averaged over ALL tasks at every time, a finished
    task holding its total; instantaneous series (CPU%, RSS) are averaged over
    the tasks still running, drawn only while at least 5 % of the tasks run.
    ``cpu_percent`` is derived from the cumulative CPU seconds
    (:func:`_cpu_seconds`), so the monitor's first and last samples over
    near-zero intervals do not spike. ``divisors``
    (:func:`_worker_share_divisors`) turn the process-wide samples into the
    task's approximate share: RSS is divided sample by sample, the cumulative
    series (CPU seconds, I/O counters) have their increments shared out.

    The y-axis is clipped to the 99.5th percentile of the plotted values (or
    the average's peak if larger); it never shrinks a series drawn before.
    ``name`` stands in front of the labels of the two kinds of line.
    """
    interval = float(df["sample_interval_seconds"].iloc[0])
    grid = np.arange(0.0, max(t[-1] for t in df["time_seconds"]) + interval, interval)
    total, count = np.zeros_like(grid), np.zeros_like(grid)
    show = range(0, len(df), max(1, len(df) // max_task_lines))
    # Many lines on top of each other are fainter than a few.
    alpha = float(np.clip(8.0 / len(show), 0.08, 0.5))
    shown_values = []
    for i, row in df.iterrows():
        t = np.asarray(row["time_seconds"], dtype=float)
        d = 1.0 if divisors is None else divisors[i]
        if column == "cpu_percent":
            t, v = _cpu_percent_series(
                t, _shared_cumulative(_cpu_seconds(row), d), interval
            )
            v = v * scale
        elif subtract_first:
            v = _shared_cumulative(np.asarray(row[column], dtype=float) * scale, d)
        else:
            v = np.asarray(row[column], dtype=float) * scale / d
        if i in show:
            ax.plot(
                t,
                v,
                color=color,
                alpha=alpha,
                linewidth=0.7,
                label=None if shown_values else f"{name}single tasks",
            )
            shown_values.append(v)
        if subtract_first:
            total += np.interp(grid, t, v)
            count += 1
        else:
            mask = grid <= t[-1]
            total[mask] += np.interp(grid[mask], t, v)
            count[mask] += 1
    mean = np.divide(
        total,
        count,
        out=np.full_like(total, np.nan),
        where=count >= (1 if subtract_first else 0.05 * len(df)),
    )
    ax.plot(grid, mean, color=color, linewidth=2.0, label=f"{name}mean")
    top = 1.1 * float(
        max(np.nanpercentile(np.concatenate(shown_values), 99.5), np.nanmax(mean))
    )
    if len(ax.lines) > len(show) + 1:
        top = max(top, float(ax.get_ylim()[1]))
    ax.set_ylim(bottom=0.0, top=top)


def _is_recorded(df, column):
    """Whether a series of the resource monitor was recorded; logs if not."""
    if column in df and not df[column].isna().all():
        return True
    logger.info(
        f"No {column!r} series recorded (monitoring off, psutil missing, "
        "or counter unavailable on this platform)."
    )
    return False


def _legend_handles(*axes, color=None):
    """The labelled artists of ``axes`` for the legend of a figure, each label once.
    A faint line is shown at a strength that can be seen, and all lines in ``color`` if it
    is given."""
    from copy import copy

    handles = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            if label in handles:
                continue
            if hasattr(handle, "get_alpha") and (handle.get_alpha() or 1.0) < 0.35:
                handle = copy(handle)
                handle.set_alpha(0.35)
            if color is not None:
                handle = copy(handle)
                handle.set_color(color)
            handles[label] = handle
    return list(handles.values())


@in_report_style
def plot_task_resource_usage(
    source,
    max_task_lines=200,
    compute_resources=None,
    filesystem_label="network file systems",
    save_path=None,
):
    """Task-aligned CPU / memory / I/O plots (one figure each).

    Every task's clock starts at its own beginning. The bold CPU and memory
    curves are the average over the tasks still running at each instant, so
    they are not diluted by tasks that already finished; the bold I/O curves
    average every task, a finished task holding its total, so they end at the
    mean per-task volume. When several task threads share one worker process
    (``n_worker_slots`` above ``n_workers`` of the compute resources), the
    monitor's process-wide samples are shared out over the tasks running in
    the worker at each instant, so a curve is the task's approximate share.

    Parameters
    ----------
    source : dict or pandas.DataFrame
        The application return dict, or its ``timing_node_tasks`` frame.
    max_task_lines : int, optional
        How many individual task curves to draw behind the average.
    compute_resources : dict, optional
        Replaces the run's ``return_dict["compute_resources"]``
        (:func:`~astroviper.utils.data_partitioning.get_compute_resources`):
        the worker layout for the shares, ``n_hosts`` for the subtitles and
        ``processing_function_threads`` for the per-task capacity line (drawn
        when it is at least 1).
    filesystem_label : str, optional
        The file systems the I/O counters count, for the I/O figure.
    save_path : str, optional
        PNG path with the field ``{figure}``, replaced by ``cpu``, ``memory``
        and ``io``; saved at dpi 150 with a tight bounding box.

    Returns
    -------
    dict
        ``{"cpu": ax, "memory": ax, "io": ax}`` (values are None for series
        that were not recorded).

    Raises
    ------
    ValueError
        When ``save_path`` lacks the field ``{figure}``.
    """
    _figure_save_paths(save_path, ("cpu", "memory", "io"))
    df = _as_timing_frame(source)
    resources = _compute_resources(source, compute_resources)
    divisors = None
    if "cpu_percent" in df.columns:
        divisors = _worker_share_divisors(df, resources)
    n_hosts = _n_hosts(resources)
    subtitle = count_text(len(df), "tasks")
    if n_hosts:
        subtitle += f" on {_hosts_text(n_hosts)}"
    process = (
        "the worker process, divided among the tasks that share it"
        if divisors is not None
        else "the worker process with all its threads"
    )
    running = (
        "The mean is over the tasks that still run, while at least 5 % of them do."
    )
    options = {"max_task_lines": max_task_lines, "divisors": divisors}

    def _figure(title, ylabel, series, explanation, capacity=None):
        series = [entry for entry in series if _is_recorded(df, entry[0])]
        if not series:
            return None
        figure, axes = page_figure(2.4)
        ax = axes[0, 0]
        for column, color, name, look in series:
            _plot_task_series(ax, df, column, color=color, name=name, **look, **options)
        if capacity is not None:
            label, value = capacity
            ax.axhline(value, color=MUTED, linestyle="--", linewidth=1.0, label=label)
            ax.set_ylim(top=max(ax.get_ylim()[1], 1.05 * value))
        ax.set_xlabel("Time since the start of the task (s)")
        ax.set_ylabel(ylabel)
        ax.grid(True, **GRID)
        ax.set_axisbelow(True)
        finish_figure(figure, title, subtitle, explanation, _legend_handles(ax))
        return ax

    threads = resources.get("processing_function_threads")
    capacity = None
    if threads is not None and threads >= 1:
        capacity = (f"{count_text(threads, 'threads')} of a task", 100.0 * threads)
    in_gib = {"scale": 1 / 2**30}
    largest = max(
        (
            float(np.max(series) - series[0]) / 2**30
            for column in ("read_chars", "write_chars")
            if column in df
            for series in df[column].dropna()
        ),
        default=0.0,
    )
    data_unit, factor = _data_unit(largest)
    # I/O counters are cumulative over the worker process -> rebase per task.
    counters = {"scale": factor / 2**30, "subtract_first": True}
    axes = {
        "cpu": _figure(
            "CPU of the tasks, from the start of each task",
            "CPU (%)",
            [("cpu_percent", COLORS[0], "", {})],
            f"CPU of {process}; 100 % is one core. {running}",
            capacity,
        ),
        "memory": _figure(
            "Memory of the tasks, from the start of each task",
            "Resident memory (GiB)",
            [("memory_rss_bytes", COLORS[0], "", in_gib)],
            f"Memory of {process}. {running}",
        ),
        "io": _figure(
            "Data read and written by the tasks, from the start of each task",
            f"Data ({data_unit})",
            [
                ("read_chars", COLORS[0], "read: ", counters),
                ("write_chars", COLORS[1], "write: ", counters),
            ],
            f"Data of {process}, as the system calls count it ({filesystem_label} "
            "included). A task that has ended keeps its total in the mean.",
        ),
    }
    _save_figures(
        {key: None if ax is None else ax.figure for key, ax in axes.items()}, save_path
    )
    return axes


def _data_text(gib):
    """An amount of data (GiB) in the unit in which its number is short."""
    unit, factor = _data_unit(gib)
    return f"{gib * factor:.3g} {unit}"


def _data_unit(gib):
    """The unit in which an amount of data or a rate (GiB) has a short number."""
    return next(
        (unit, factor)
        for unit, factor in (("TiB", 1 / 1024), ("GiB", 1.0), ("MiB", 1024.0))
        if abs(gib) * factor >= 1.0 or unit == "MiB"
    )


def _io_summary(rate, edges, n_running, n_per):
    """The I/O footer line of one direction: the total moved, the mean rate
    while at least 95 % of the peak number of tasks run (from the first to the
    last such bin) and the largest bin inside that window. ``rate`` is in GiB/s
    per host for ``n_per`` hosts, or the cluster rate for ``n_per = None``."""
    width = np.diff(edges)
    full = np.flatnonzero(n_running >= 0.95 * n_running.max())
    i0, i1 = full[0], full[-1]
    steady = slice(i0, i1 + 1)

    def _rate(x):
        if n_per is None or n_per == 1:
            return f"{_data_text(x)}/s"
        return f"{_data_text(x)}/s per host ({_data_text(x * n_per)}/s on all)"

    mean = float(np.average(rate[steady], weights=width[steady]))
    return (
        f"{_data_text((rate * width).sum() * (n_per or 1))} in all; "
        f"{_rate(mean)} on average and {_rate(float(rate[steady].max()))} at most "
        f"while the run was full ({edges[i0]:.0f} to {edges[i1 + 1]:.0f} s)."
    )


@in_report_style
def plot_cluster_resource_usage(
    source,
    compute_resources=None,
    per_host=False,
    node_samples=None,
    filesystem_label="network file systems",
    io_notes=None,
    save_path=None,
):
    """Cluster-wide CPU / memory / I/O over the RUN's wall clock.

    Each task's series is placed at its actual wall-clock position using
    ``start_unixtime`` and the quantities are SUMMED over the tasks: busy
    cores, total RSS of task-running worker processes (idle workers are not
    counted), and the aggregate read/write rate (GiB/s). Every curve is a
    mean over bins of about 1/600 of the run (a whole number of sample
    intervals; a line at the 1 s sample interval over a long run is a solid
    band of second-long bursts), taken from a cumulative series (CPU
    seconds, bytes, the time integral of RSS), so it conserves that
    quantity; once a bin would exceed a quarter of the task period it spans
    whole task periods (:func:`_display_bins`). Every figure also shows the
    mean number of running tasks in a strip below. When several task threads
    share one worker process, the process-wide samples are shared out over
    the tasks running in the worker (:func:`_worker_share_divisors`), so the
    sums count every worker process once.

    The capacity lines come from the compute resources: on the CPU figure the
    hosts' logical CPUs (dashed) and the worker slots times the processing
    function threads (dotted, when at least 1 and different); on the memory
    figure the hosts' memory (dashed) and the workers' memory limit (dotted,
    when different). A value that is not known is not drawn. The text below the
    I/O figure gives, per direction, the total moved, the mean rate while at
    least 95 % of the peak number of tasks run and the largest bin mean in
    that window; it is logged too.

    Parameters
    ----------
    source : dict or pandas.DataFrame
        The application return dict, or its ``timing_node_tasks`` frame.
        Needs the ``start_unixtime`` column (from the graphviper monitor);
        cross-node placement relies on NTP-synced node clocks.
    compute_resources : dict, optional
        Replaces the run's ``return_dict["compute_resources"]``
        (:func:`~astroviper.utils.data_partitioning.get_compute_resources`).
    per_host : bool, optional
        Divide the sums, the running tasks and the capacity lines by the
        number of hosts (``n_hosts``), so runs on different numbers of hosts
        plot on one scale.
    node_samples : pandas.DataFrame, optional
        A sampler of the whole host (``unixtime`` and ``busy_cores``, each the
        mean over the interval before it) of a run on one host: its busy cores
        are drawn as a black dashed line, and the text below the figure gives
        their mean excess over the worker processes (application, scheduler,
        operating system).
    filesystem_label : str, optional
        The file systems the I/O counters count, for the text below the I/O
        figure.
    io_notes : sequence of str, optional
        Further lines below the I/O figure (e.g. a file system health note).
    save_path : str, optional
        PNG path with the field ``{figure}``, replaced by ``cpu``, ``memory``
        and ``io``; saved at dpi 150 with a tight bounding box.

    Returns
    -------
    dict
        ``{"cpu": ax, "memory": ax, "io": ax}`` (``io`` is None when the I/O
        counters were not recorded), or None when ``start_unixtime`` is absent.

    Raises
    ------
    ValueError
        For ``per_host=True`` when the number of hosts is not recorded, and
        when ``save_path`` lacks the field ``{figure}``.
    """
    _figure_save_paths(save_path, ("cpu", "memory", "io"))
    df = _as_timing_frame(source)
    resources = _compute_resources(source, compute_resources)
    n_hosts = _n_hosts(resources)
    if per_host and not n_hosts:
        raise ValueError(
            "per_host=True needs the number of hosts, compute_resources"
            "['n_hosts'], which is not known for this run."
        )
    if not _placed_on_wall_clock(df, "plot_cluster_resource_usage"):
        return None

    divisors = _worker_share_divisors(df, resources)
    per = n_hosts if per_host else 1
    binw, edges, sums = _binned_task_series(df, divisors=divisors)
    grid = 0.5 * (edges[:-1] + edges[1:])
    width = np.diff(edges)
    acc = {key: v[0] / (width * per) for key, v in sums.items()}
    n_running = acc.pop("running")
    of_whom = "per host" if per_host else "of all tasks"
    subtitle = f"Means over {binw:g} s"
    if n_hosts:
        subtitle = f"{_hosts_text(n_hosts)}, {subtitle[0].lower()}{subtitle[1:]}"
    processes = "worker processes that run a task" + (
        "; a process that several tasks share counts once"
        if divisors is not None
        else ""
    )

    node_cpu = None
    if node_samples is not None:
        if n_hosts == 1 and len(node_samples) > 1:
            # Each node sample is the mean over the interval before it, so the
            # cumulative busy core-seconds bin exactly; bins the samples do not
            # cover stay NaN.
            ut = node_samples["unixtime"].to_numpy(dtype=float) - float(
                df["start_unixtime"].min()
            )
            busy = node_samples["busy_cores"].to_numpy(dtype=float)
            cumulative = np.concatenate(([0.0], np.cumsum(busy[1:] * np.diff(ut))))
            node_cpu = np.diff(np.interp(edges, ut, cumulative)) / width
            node_cpu[(edges[:-1] < ut[0]) | (edges[1:] > ut[-1])] = np.nan
        else:
            logger.info(
                "plot_cluster_resource_usage: node_samples describe one host; "
                f"this run's n_hosts is {n_hosts}, so they are not drawn."
            )

    def _per(value, scale=1.0):
        return None if value is None else value * scale / per

    cpu_capacities = []
    host_cpus = _per(resources.get("n_logical_cpus"))
    if host_cpus is not None:
        cpu_capacities.append(
            (f"logical CPUs of the hosts ({host_cpus:g})", host_cpus, "--")
        )
    threads = resources.get("processing_function_threads")
    n_slots = resources.get("n_worker_slots")
    if threads is not None and threads >= 1 and n_slots is not None:
        worker_cores = n_slots * threads / per
        if host_cpus is None or not np.isclose(worker_cores, host_cpus):
            cpu_capacities.append(
                (
                    f"{count_text(f'{n_slots / per:g}', 'worker slots')} "
                    "\N{MULTIPLICATION SIGN} "
                    f"{count_text(threads, 'threads')} ({worker_cores:g} cores)",
                    worker_cores,
                    ":",
                )
            )
    memory_capacities = []
    host_memory = _per(resources.get("memory_total_bytes"), 1 / 2**30)
    if host_memory is not None:
        memory_capacities.append(
            (f"memory of the hosts ({host_memory:.3g} GiB)", host_memory, "--")
        )
    worker_memory = _per(resources.get("worker_memory_limit_bytes"), 1 / 2**30)
    if worker_memory is not None and (
        host_memory is None or not np.isclose(worker_memory, host_memory)
    ):
        memory_capacities.append(
            (
                f"memory limit of the workers ({worker_memory:.3g} GiB)",
                worker_memory,
                ":",
            )
        )

    def _figure(title, ylabel, curves, explanation, capacities=()):
        figure, (ax,), strip = _wall_clock_figure(1)
        for label, y, style in curves:
            ax.plot(grid, y, linewidth=1.2, label=label, **style)
        for label, y, dash in capacities:
            ax.axhline(y, color=MUTED, linestyle=dash, linewidth=1.0, label=label)
        top = max([np.nanmax(y) for _, y, _ in curves] + [y for _, y, _ in capacities])
        ax.set_ylim(0.0, 1.08 * top if top > 0 else 1.0)
        ax.set_ylabel(ylabel)
        strip.plot(grid, n_running, color=MUTED, linewidth=1)
        strip.set_ylim(0.0, 1.1 * n_running.max())
        _count_ticks(strip.yaxis, 3)
        if per_host:
            strip.set_ylabel("Running tasks\nper host")
        finish_figure(figure, title, subtitle, explanation, _legend_handles(ax))
        return ax

    axes = {}
    cpu_curves = [("worker processes", acc["cpu"], {"color": COLORS[0]})]
    explanation = f"Sum over the {processes}."
    if node_cpu is not None:
        cpu_curves.append(
            ("all processes of the host", node_cpu, {"color": INK, "linestyle": "--"})
        )
        explanation += (
            " The other processes of the host (application, scheduler, operating "
            f"system) use {np.nanmean(node_cpu - acc['cpu']):.2f} cores on average."
        )
    axes["cpu"] = _figure(
        f"CPU {of_whom} over the run",
        "Busy cores",
        cpu_curves,
        explanation,
        cpu_capacities,
    )
    axes["memory"] = _figure(
        f"Memory {of_whom} over the run",
        "Resident memory (GiB)",
        [("worker processes", acc["rss"], {"color": COLORS[0]})],
        f"Sum over the {processes}. The memory of a worker without a task is not "
        "recorded.",
        memory_capacities,
    )
    if "read" in acc:
        io_lines = [
            f"{name}: "
            + _io_summary(acc[name], edges, n_running, n_hosts if per_host else None)
            for name in ("read", "write")
        ]
        logger.info("plot_cluster_resource_usage: I/O\n    " + "\n    ".join(io_lines))
        unit, factor = _data_unit(max(acc["read"].max(), acc["write"].max()))
        axes["io"] = _figure(
            f"Data rate {of_whom} over the run",
            f"Rate ({unit}/s)",
            [
                ("read", acc["read"] * factor, {"color": COLORS[0]}),
                (
                    "write",
                    acc["write"] * factor,
                    {"color": COLORS[1], "linestyle": "--"},
                ),
            ],
            "\n".join(
                [
                    *(line[0].upper() + line[1:] for line in io_lines),
                    f"Counted by the system calls ({filesystem_label} included).",
                    *(io_notes or ()),
                ]
            ),
        )
    else:
        axes["io"] = None
        logger.info("(no read_chars/write_chars series; skipping the cluster I/O plot)")

    _save_figures(
        {key: None if ax is None else ax.figure for key, ax in axes.items()}, save_path
    )
    return axes


# Statistics over the worker slots of plot_core_resource_usage: key, legend
# label, line style, line width.
_SLOT_STATISTICS = (
    ("peak", "largest", "--", 1.0),
    ("mean", "mean", "-", 1.8),
    ("median", "median", "-.", 1.0),
    ("min", "smallest", ":", 1.3),
)


def _over_slots(v):
    """Peak, mean, median and minimum over the rows (worker slots) of ``v``
    in each column, ignoring NaN; NaN in a column without values."""
    ok = ~np.isnan(v).all(axis=0)
    stats = {}
    for key, f in (
        ("peak", np.nanmax),
        ("mean", np.nanmean),
        ("median", np.nanmedian),
        ("min", np.nanmin),
    ):
        stats[key] = np.full(v.shape[1], np.nan)
        stats[key][ok] = f(v[:, ok], axis=0)
    return stats


def _source_list(source, labels, labels_required=False):
    """The sources of a figure and their labels: ``([(source, label), ...],
    several)``. ``source`` is one return dict or frame, or a list or tuple of
    them (``several``); ``labels`` is aligned with a sequence, or None, or a
    one-element sequence for one source."""
    if isinstance(source, (list, tuple)):
        if labels is None:
            if labels_required:
                raise ValueError(f"{len(source)} sources need labels, one per source.")
            labels = [None] * len(source)
        if len(labels) != len(source):
            raise ValueError(
                f"labels has {len(labels)} entries for {len(source)} sources."
            )
        return list(zip(source, labels, strict=True)), True
    if labels is not None and len(labels) != 1:
        raise ValueError(f"labels has {len(labels)} entries for one source.")
    return [(source, None if labels is None else labels[0])], False


def _memory_per_slot(resources, key):
    """``resources[key]`` (bytes) per worker slot in GiB: the minimum over the
    recorded hosts, else the total over ``n_worker_slots``; None when not
    known."""
    hosts = resources.get("hosts")
    if hosts:
        values = [
            None
            if host.get(key) is None or not host.get("n_worker_slots")
            else host[key] / host["n_worker_slots"]
            for host in hosts.values()
        ]
        return None if None in values else min(values) / 2**30
    if resources.get(key) is None or not resources.get("n_worker_slots"):
        return None
    return resources[key] / resources["n_worker_slots"] / 2**30


@in_report_style
def plot_core_resource_usage(
    source,
    labels=None,
    group="slot",
    statistics=("peak", "mean", "median", "min"),
    quantities=("cpu", "memory", "read", "write"),
    time_unit="seconds",
    compute_resources=None,
    bin_seconds=None,
    notes=None,
    save_path=None,
):
    """Per-core (or per-host) CPU / memory / I/O over the RUN's wall clock:
    statistics over the worker slots or the hosts in each bin.

    ``group="slot"``: a worker slot runs one task at a time: a thread of a
    Dask worker, whose tasks are packed into slots within the worker (a worker
    keeps its name when its nanny restarts the process), else the recorded
    (host, process, thread), else interval packing within each host
    (:func:`assign_task_stream_lanes`). With single-threaded workers, one per
    core, a slot is a core; the figures say worker slot because a slot whose
    tasks run several threads uses several cores. Each slot's CPU (all
    threads of its worker process, so OpenMP threads can take it above
    100 %), resident memory and read/write rates are bin means, by default on
    the bins of :func:`plot_cluster_resource_usage`; for CPU and I/O the mean
    over the slots times the number of slots is the cluster total. A slot
    between tasks counts as 0 % CPU and no I/O. Its memory is not monitored
    then, so the memory statistics are over the slots that ran a task in the
    bin, each averaged over its running time.

    ``group="host"``: the rows are the hosts (``hostname``): each host's busy
    cores, the resident memory of its task-running workers and its read and
    write rates (GiB/s), all summed over its tasks as bin means.

    Every figure also shows the mean number of running tasks in a strip
    below.

    Parameters
    ----------
    source : dict or pandas.DataFrame, or a list of them
        The application return dict, or its ``timing_node_tasks`` frame; a
        list or tuple of them is overlaid, one colour per source. Needs the
        ``start_unixtime`` column of every task.
    labels : sequence of str, optional
        One legend label per source; required for several sources.
    group : {"slot", "host"}, optional
        The rows the statistics are taken over.
    statistics : sequence of str, optional
        Which of ``"peak"``, ``"mean"``, ``"median"`` and ``"min"`` to draw.
        With one source and both ``"min"`` and ``"peak"``, the band between
        them is filled.
    quantities : sequence of str, optional
        Which of ``"cpu"``, ``"memory"``, ``"read"`` and ``"write"`` to draw:
        a CPU figure, a memory figure and an I/O figure with a write panel
        and/or a read panel (in that order).
    time_unit : {"seconds", "hours"}, optional
        The unit of the wall-clock axis.
    compute_resources : dict, optional
        Replaces the run's ``return_dict["compute_resources"]``
        (:func:`~astroviper.utils.data_partitioning.get_compute_resources`).
        For ``group="slot"`` and one source the memory figure shows the host
        memory per worker slot (dashed) and the worker memory limit per slot
        (dotted, when different), each the minimum over the recorded hosts;
        several sources draw no such lines and take no ``compute_resources``.
    bin_seconds : float, optional
        Bin width, rounded to whole sample intervals and at most half the
        run; by default the bins of :func:`plot_cluster_resource_usage`. A
        slot's I/O comes in bursts (each task's reads and writes): in bins of
        at least a task period the peak and minimum differ from the mean by
        about one burst over the bin width; in narrower bins the minimum
        drops towards 0 and the peak towards the rate of a single burst.
    notes : str or sequence of str, optional
        Lines along the bottom of every figure.
    save_path : str, optional
        PNG path, with the field ``{figure}`` (replaced by ``cpu``,
        ``memory`` and ``io``) when several figures are drawn; saved at
        dpi 150 with a tight bounding box.

    Returns
    -------
    dict
        ``{"cpu": ax, "memory": ax, "io": ax}`` (``io`` is the first I/O
        panel; a value is None when not requested or not recorded), or None
        when no source's tasks can be placed on the wall clock.

    Raises
    ------
    ValueError
        For an unknown ``group``, statistic, quantity or ``time_unit``,
        several sources without as many labels or with ``compute_resources``,
        a ``hostname``-less frame with ``group="host"``, and a ``save_path``
        without the field ``{figure}`` for several figures.
    """
    if group not in ("slot", "host"):
        raise ValueError(f"group must be 'slot' or 'host'; got {group!r}.")
    if time_unit not in ("seconds", "hours"):
        raise ValueError(f"time_unit must be 'seconds' or 'hours'; got {time_unit!r}.")
    known = [key for key, *_ in _SLOT_STATISTICS]
    if not statistics or set(statistics) - set(known):
        raise ValueError(f"statistics must be a non-empty subset of {known}.")
    if not quantities or set(quantities) - {"cpu", "memory", "read", "write"}:
        raise ValueError(
            "quantities must be a non-empty subset of ('cpu', 'memory', 'read', "
            "'write')."
        )
    entries, several = _source_list(source, labels, labels_required=True)
    if several and compute_resources is not None:
        raise ValueError(
            "compute_resources gives the memory lines of one source; several "
            "sources draw none."
        )
    io_keys = [key for key in ("write", "read") if key in quantities]
    keys = [key for key in ("cpu", "memory") if key in quantities]
    keys += ["io"] if io_keys else []
    _figure_save_paths(save_path, keys)

    unit = "slots" if group == "slot" else "hosts"
    runs = []
    for src, label in entries:
        df = _as_timing_frame(src)
        if not _placed_on_wall_clock(df, "plot_core_resource_usage"):
            continue
        if group == "slot":
            identity = ["hostname", "process_pid", "thread_native_id", "start_unixtime"]
            lanes = df[[c for c in identity if c in df.columns]].assign(
                T_image_cube_task=[t[-1] for t in df["time_seconds"]]
            )
            if "hostname" not in lanes.columns:
                lanes["hostname"] = ""
            if "worker_name" in df.columns and df["worker_name"].notna().all():
                lanes["hostname"] = (
                    lanes["hostname"].astype(str) + "/" + df["worker_name"].astype(str)
                )
                lanes = lanes.drop(
                    columns=["process_pid", "thread_native_id"], errors="ignore"
                )
            lanes, _, n_rows = assign_task_stream_lanes(lanes)
            rows = lanes["row"].to_numpy()
        else:
            if "hostname" not in df.columns:
                raise ValueError(
                    "group='host' needs the tasks' hostname column, which this "
                    "run did not record."
                )
            names, rows = np.unique(df["hostname"].astype(str), return_inverse=True)
            n_rows = len(names)
        binw, edges, sums = _binned_task_series(df, rows, bin_seconds)
        width = np.diff(edges)
        x = 0.5 * (edges[:-1] + edges[1:])
        if time_unit == "hours":
            x = x / 3600
        if group == "slot":
            running = sums["running"]
            values = {
                "cpu": 100.0 * sums["cpu"] / width,
                "memory": np.divide(
                    sums["rss"],
                    running,
                    out=np.full_like(running, np.nan),
                    where=running > 1e-6 * width,
                ),
            }
        else:
            values = {
                "cpu": sums["cpu"] / width,
                "memory": sums["rss"] / width,
            }
        for key in io_keys:
            if key in sums:
                values[key] = sums[key] / width
        runs.append(
            {
                "label": label,
                "x": x,
                "binw": binw,
                "n_rows": n_rows,
                "values": values,
                "n_running": sums["running"].sum(axis=0) / width,
                "resources": _compute_resources(src, compute_resources),
            }
        )
    if not runs:
        return None

    slot = group == "slot"
    one = len(runs) == 1 and not several
    widths = "/".join(f"{width:g}" for width in dict.fromkeys(r["binw"] for r in runs))
    unit = "worker slots" if slot else "hosts"
    counts = " / ".join(str(run["n_rows"]) for run in runs)
    if all(run["n_rows"] == 1 for run in runs):
        unit = unit[:-1]
    subtitle = f"{counts} {unit}, means over {widths} s"
    drawn = [
        (key, label, dash, line_width)
        for key, label, dash, line_width in _SLOT_STATISTICS
        if key in statistics
    ]
    names = [label for _, label, _, _ in drawn]
    listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    band = one and "min" in statistics and "peak" in statistics
    explanation = (
        f"{listed[0].upper()}{listed[1:]} value over the {'slots' if slot else 'hosts'} "
        "at each time"
        + ("; the band lies between the largest and the smallest." if band else ".")
    )

    def _figure(title, panels, comment=""):
        figure, axs, strip = _wall_clock_figure(
            len(panels), 2.2 if len(panels) == 1 else 1.7
        )
        for ax, (key, color, ylabel, references) in zip(axs, panels, strict=True):
            top = 0.0
            for i, run in enumerate(runs):
                stats = _over_slots(run["values"][key])
                run_color = color if one else COLORS[i % len(COLORS)]
                if band:
                    ax.fill_between(
                        run["x"],
                        stats["min"],
                        stats["peak"],
                        color=run_color,
                        alpha=0.15,
                        lw=0,
                    )
                for stat, label, dash, line_width in drawn:
                    ax.plot(
                        run["x"],
                        stats[stat],
                        color=run_color,
                        ls=dash,
                        lw=line_width,
                        label=label if one else f"{run['label']}: {label}",
                    )
                    top = max(top, float(np.nanmax(stats[stat])))
            for label, value, dash in references:
                ax.axhline(value, color=MUTED, ls=dash, lw=1.0, label=label)
                top = max(top, value)
            ax.set_ylim(0.0, 1.08 * top if top > 0 else 1.0)
            ax.set_ylabel(ylabel)
        top = 0.0
        for i, run in enumerate(runs):
            strip.plot(
                run["x"],
                run["n_running"],
                color=MUTED if one else COLORS[i % len(COLORS)],
                linewidth=1,
            )
            top = max(top, float(run["n_running"].max()))
        if one and slot:
            top = runs[0]["n_rows"]
        strip.set_ylim(0.0, 1.1 * top)
        _count_ticks(strip.yaxis, 3)
        if time_unit == "hours":
            strip.set_xlabel(_WALL_CLOCK_LABEL.replace("(s)", "(hours)"))
        # The panels of one source draw the same lines, each in another color.
        same = one and len(axs) > 1
        handles = _legend_handles(
            *(axs[:1] if one else axs), color=INK if same else None
        )
        finish_figure(
            figure,
            title,
            subtitle,
            "\n".join([" ".join([explanation, comment]).strip(), *_note_lines(notes)]),
            handles,
        )
        return axs[0]

    axes = {"cpu": None, "memory": None, "io": None}
    of_each = "of each worker slot" if slot else "of each host"
    if "cpu" in quantities:
        axes["cpu"] = _figure(
            f"CPU {of_each} over the run",
            [
                (
                    "cpu",
                    COLORS[0],
                    "CPU (%)" if slot else "Busy cores",
                    [("one core (100 %)", 100.0, "--")] if slot else [],
                )
            ],
            "A slot runs one task at a time, with all its threads; between two tasks "
            "its CPU counts as 0."
            if slot
            else "",
        )
    if "memory" in quantities:
        references = []
        if slot and one:
            resources = runs[0]["resources"]
            host_memory = _memory_per_slot(resources, "memory_total_bytes")
            worker_memory = _memory_per_slot(resources, "worker_memory_limit_bytes")
            if host_memory is not None:
                references.append(
                    (
                        f"memory of the host for one slot ({host_memory:.3g} GiB)",
                        host_memory,
                        "--",
                    )
                )
            if worker_memory is not None and (
                host_memory is None or not np.isclose(worker_memory, host_memory)
            ):
                references.append(
                    (
                        f"memory limit of a slot ({worker_memory:.3g} GiB)",
                        worker_memory,
                        ":",
                    )
                )
        axes["memory"] = _figure(
            f"Memory {of_each} over the run",
            [("memory", COLORS[0], "Resident memory (GiB)", references)],
            "Only the slots that run a task count."
            if slot
            else "Only the workers that run a task count.",
        )
    if io_keys:
        if all(key in run["values"] for run in runs for key in io_keys):
            unit, factor = _data_unit(
                max(np.nanmax(run["values"][key]) for run in runs for key in io_keys)
            )
            for run in runs:
                run["values"].update(
                    {key: factor * run["values"][key] for key in io_keys}
                )
            axes["io"] = _figure(
                f"Data rate {of_each} over the run",
                [
                    (key, color, f"{key.capitalize()} ({unit}/s)", [])
                    for key, color in (("write", COLORS[1]), ("read", COLORS[0]))
                    if key in io_keys
                ],
                "Counted by the system calls, network file systems included.",
            )
        else:
            logger.info(
                "(no read_chars/write_chars series; skipping the per-slot I/O plot)"
            )

    _save_figures(
        {key: axes[key].figure for key in keys if axes[key] is not None}, save_path
    )
    return axes


def _column_values(tasks, column, task_columns):
    """One value per task of a column spec: a column name, a tuple of names
    (summed, NaN skipped) or ``"non_io_task_time"``
    (:func:`_non_io_task_time`); None when a column is absent."""
    if column == "non_io_task_time":
        return _non_io_task_time(tasks, task_columns)
    names = list(column) if isinstance(column, tuple) else [column]
    if any(name not in tasks.columns for name in names):
        return None
    if isinstance(column, tuple):
        return tasks[names].sum(axis=1).to_numpy(dtype=float)
    return tasks[column].to_numpy(dtype=float)


def _segment_columns(tasks, task_columns):
    """The default phase columns: the task stream's load, non-I/O and write
    segments (:data:`IMAGING_TASK_STREAM_COLUMNS`), those present."""
    columns = _task_columns(task_columns)
    load = tuple(column for column in columns["load"] if column in tasks.columns)
    segments = {}
    if load:
        segments["load"] = load
    segments["non-I/O"] = "non_io_task_time"
    if columns["write"] and columns["write"] in tasks.columns:
        segments["write"] = columns["write"]
    return segments


_STATISTIC_FUNCTIONS = {"median": np.nanmedian, "mean": np.nanmean}


def _statistic_function(statistic):
    """The NaN-skipping reduction of ``"median"`` or ``"mean"``."""
    if statistic not in _STATISTIC_FUNCTIONS:
        raise ValueError(f"statistic must be 'median' or 'mean'; got {statistic!r}.")
    return _STATISTIC_FUNCTIONS[statistic]


def _drift_panel_figsize(n_panels, several):
    """The figure size of :func:`plot_task_time_drift`."""
    if n_panels == 1 or several:
        return (9, 6)
    return (11, 4 + 2 * n_panels)


def plot_task_time_drift(
    source,
    labels=None,
    panels=("task_time",),
    n_bins=24,
    x_axis="hours",
    task_columns=None,
    compute_resources=None,
    task_time_band=None,
    memory_band_gib=None,
    io_rate_band=None,
    fault_band_millions=None,
    notes=None,
    title=None,
    save_path=None,
):
    """The drift of the task time within a run: the median non-I/O task time
    (:func:`_non_io_task_time`) in quantile bins of the task starts, and what
    the workers did meanwhile.

    Panels, in this order:

    * ``"task_time"``: the bin medians of the non-I/O task time;
    * ``"worker_state"``: the mean resident memory of the running tasks and
      its maximum, and the read and write rates per host (right axis), as
      bin means on the run's wall clock (the bins of
      :func:`plot_cluster_resource_usage`; shared out over the tasks of a
      worker process, :func:`_worker_share_divisors`);
    * ``"page_faults"``: the bin medians of the minor page faults per task;
    * ``"huge_page_coverage"``: the transparent-huge-page coverage of the
      per-task buffer churn they imply: with the largest bin median F_max
      taken as the all-4-KiB regime, a bin median F implies the fraction
      ``(F_max - F) / (F_max (1 - 1/512))`` of the churn served as 2 MiB
      pages (meaningful when the run reaches the plateau).

    Parameters
    ----------
    source : dict or pandas.DataFrame, or a list of them
        The application return dict or its ``timing_node_tasks`` frame; a
        list or tuple of them (then only the ``"task_time"`` panel), one line
        per source. A source without ``start_unixtime`` is skipped.
    labels : sequence of str, optional
        One label per source, required for several sources; sources with the
        same label share a colour and a legend entry.
    panels : sequence of str, optional
        A subset of ``"task_time"``, ``"worker_state"``, ``"page_faults"``
        and ``"huge_page_coverage"``, drawn in that order.
    n_bins : int, optional
        The number of quantile bins of the task starts.
    x_axis : {"hours", "fraction"}, optional
        The x of a bin: its mean start in hours after the first task start,
        or its position in the run, ``(bin + 0.5) / n_bins`` (not with the
        ``"worker_state"`` panel).
    task_columns : dict, optional
        The node task's columns (as for :func:`plot_task_stream`); None for
        the imager's.
    compute_resources : dict, optional
        Replaces the run's ``return_dict["compute_resources"]``: the worker
        layout and ``n_hosts`` of the ``"worker_state"`` panel.
    task_time_band, memory_band_gib, io_rate_band, fault_band_millions : tuple of float, optional
        Fixed y limits of the task time (s), the memory (GiB), the I/O rates
        (GiB/s per host) and the page faults (millions), used when at least
        95 % of the values fall inside (:func:`_band_or_auto`); the task time
        otherwise spans at least +-22 % around its median.
    notes : str or sequence of str, optional
        Lines along the bottom of the figure.
    title : str, optional
        The title of the top panel.
    save_path : str, optional
        PNG path; saved at dpi 150 with a tight bounding box.

    Returns
    -------
    matplotlib.figure.Figure or None
        None when no source has ``start_unixtime``, or a page-fault panel was
        asked for and the run recorded no ``minor_page_faults``.

    Raises
    ------
    ValueError
        For unknown panels or ``x_axis``, several sources with other panels
        than ``"task_time"``, ``x_axis="fraction"`` with ``"worker_state"``,
        and a monitored ``"worker_state"`` panel without a known number of
        hosts.
    """
    order = ("task_time", "worker_state", "page_faults", "huge_page_coverage")
    if not panels or set(panels) - set(order):
        raise ValueError(f"panels must be a non-empty subset of {order}.")
    panels = [panel for panel in order if panel in panels]
    if x_axis not in ("hours", "fraction"):
        raise ValueError(f"x_axis must be 'hours' or 'fraction'; got {x_axis!r}.")
    if x_axis == "fraction" and "worker_state" in panels:
        raise ValueError("x_axis='fraction' cannot place the worker_state bins.")
    entries, several = _source_list(source, labels, labels_required=True)
    if several and panels != ["task_time"]:
        raise ValueError("Several sources take panels=('task_time',) only.")

    runs = []
    for src, label in entries:
        tasks = _as_timing_frame(src)
        if (
            "start_unixtime" not in tasks.columns
            or tasks["start_unixtime"].isna().all()
        ):
            logger.info(
                "plot_task_time_drift: no start_unixtime; "
                f"{label or 'the run'} is skipped."
            )
            continue
        runs.append((src, label, tasks))
    if not runs:
        return None

    faults = None
    if {"page_faults", "huge_page_coverage"} & set(panels):
        tasks = runs[0][2]
        if (
            "minor_page_faults" not in tasks.columns
            or tasks["minor_page_faults"].isna().all()
        ):
            logger.info(
                "plot_task_time_drift: no minor_page_faults recorded; skipping."
            )
            return None
        faults = _task_start_bins(
            tasks, tasks["minor_page_faults"].to_numpy(dtype=float), n_bins
        )

    figure, axes = _performance_figure(
        _drift_panel_figsize(len(panels), several),
        len(panels),
        1,
        sharex=True,
        squeeze=False,
        gridspec_kw={"hspace": 0.08},
    )
    axes = dict(zip(panels, axes[:, 0], strict=True))

    ax = axes.get("task_time")
    if ax is not None:
        colors = {}
        values = []
        for _, label, tasks in runs:
            binned = _task_start_bins(
                tasks, _non_io_task_time(tasks, task_columns), n_bins
            )
            values.append(binned["median"].to_numpy(dtype=float))
            if several:
                new = label not in colors
                colors.setdefault(label, f"C{len(colors)}")
                ax.plot(
                    binned[x_axis],
                    binned["median"],
                    marker="o",
                    markersize=4,
                    color=colors[label],
                    label=label if new else None,
                )
            else:
                ax.plot(
                    binned[x_axis],
                    binned["median"],
                    marker="o",
                    color="tab:red",
                    label=label,
                )
        _band_or_minimum_span(ax, np.concatenate(values), task_time_band)
        ax.set_ylabel("Median non_io_task_time (s)")
        if several or runs[0][1] is not None:
            ax.legend(fontsize=8)

    ax = axes.get("worker_state")
    if ax is not None:
        src, _, tasks = runs[0]
        resources = _compute_resources(src, compute_resources)
        monitored = (
            "memory_rss_bytes" in tasks.columns
            and not tasks["memory_rss_bytes"].isna().all()
        )
        lim = memory_band_gib
        if monitored:
            n_hosts = _n_hosts(resources)
            if not n_hosts:
                raise ValueError(
                    "The worker_state panel needs the number of hosts, "
                    "compute_resources['n_hosts'], for the rates per host."
                )
            divisors = _worker_share_divisors(tasks, resources)
            binw, edges, sums = _binned_task_series(tasks, divisors=divisors)
            hours = 0.5 * (edges[:-1] + edges[1:]) / 3600
            width = np.diff(edges)
            running, rss = sums["running"][0], sums["rss"][0]
            rss_mean = np.divide(
                rss, running, out=np.full_like(rss, np.nan), where=running > 0
            )
            rss_max = _binned_maximum(
                tasks, edges, "memory_rss_bytes", 1 / 2**30, divisors
            )
            lim = _band_or_auto(rss_max, memory_band_gib)
            ax.plot(hours, rss_mean, color="tab:blue", label="mean worker RSS (GiB)")
            ax.plot(
                hours,
                rss_max,
                color="tab:blue",
                linestyle="--",
                linewidth=0.9,
                alpha=0.7,
                label="max worker RSS (GiB)",
            )
            handles, names = ax.get_legend_handles_labels()
            if "read" in sums:
                ax_io = ax.twinx()
                rates = {
                    key: sums[key][0] / width / n_hosts for key in ("read", "write")
                }
                for key, color in (("read", "tab:gray"), ("write", "tab:orange")):
                    ax_io.plot(
                        hours,
                        rates[key],
                        color=color,
                        alpha=0.7,
                        linewidth=0.8,
                        label=f"{key} rate (GiB/s/host)",
                    )
                io_lim = _band_or_auto(
                    np.r_[rates["read"], rates["write"]], io_rate_band
                )
                if io_lim:
                    ax_io.set_ylim(*io_lim)
                ax_io.set_ylabel(f"I/O rate per host (GiB/s; {binw:g} s bin means)")
                more_handles, more_names = ax_io.get_legend_handles_labels()
                handles, names = handles + more_handles, names + more_names
            ax.legend(
                handles,
                names,
                fontsize=8,
                loc="upper left",
                bbox_to_anchor=(1.08, 1.0),
            )
        else:
            ax.annotate(
                "no monitoring data recorded\n"
                "(run made without monitor_resources_seconds)",
                xy=(0.5, 0.5),
                xycoords="axes fraction",
                ha="center",
                va="center",
                fontsize=11,
                color="gray",
            )
        if lim:
            ax.set_ylim(*lim)
        ax.set_ylabel("Mean worker RSS (GiB)", color="tab:blue")

    ax = axes.get("page_faults")
    if ax is not None:
        millions = faults["median"] / 1e6
        ax.plot(faults[x_axis], millions, marker="o", color="tab:blue")
        lim = _band_or_auto(millions, fault_band_millions)
        if lim:
            ax.set_ylim(*lim)
        ax.set_ylabel("Median minor page faults\nper task (millions)")

    ax = axes.get("huge_page_coverage")
    if ax is not None:
        f_max = faults["median"].max()
        coverage = ((f_max - faults["median"]) / (f_max * (1 - 1 / 512))).clip(0, 1)
        ax.plot(faults[x_axis], 100 * coverage, marker="o", color="tab:green")
        ax.set_ylim(0.0, 100.0)
        ax.set_ylabel("Implied THP coverage (%)")

    top = axes[panels[0]]
    heading = (
        title if title is not None else "Within-Run Drift of the Non-I/O Task Time"
    )
    if "huge_page_coverage" in panels:
        heading += (
            f" (per-task churn at plateau ~{faults['median'].max() * 4096 / 2**30:.0f}"
            " GiB)"
        )
    top.set_title(heading)
    for ax in axes.values():
        ax.grid(True, color="lightgray", alpha=0.5)
    axes[panels[-1]].set_xlabel(
        "Wall-clock time since first task start (hours)"
        if x_axis == "hours"
        else "Position in the run (fraction of tasks started)"
    )
    _add_notes(figure, notes)
    _save_figures({"figure": figure}, save_path)
    return figure


def plot_fault_time_correlation(
    source,
    labels=None,
    task_columns=None,
    task_time_band=None,
    fault_axis_max_millions=None,
    max_points=None,
    notes=None,
    title=None,
    save_path=None,
):
    """The non-I/O task time (:func:`_non_io_task_time`) of every task against
    its minor page faults, with a straight-line fit over all tasks: the slope
    is the task time per fault (about 1.4 µs for an anonymous 4 KiB fault),
    the intercept the fault-free task time.

    Parameters
    ----------
    source : dict or pandas.DataFrame, or a list of them
        The application return dict or its ``timing_node_tasks`` frame, or a
        list or tuple of them, overlaid in one colour per source. A source
        with fewer than 10 tasks with finite values is skipped.
    labels : sequence of str, optional
        One label per source, required for several sources.
    task_columns : dict, optional
        The node task's columns (as for :func:`plot_task_stream`); None for
        the imager's.
    task_time_band : tuple of float, optional
        Fixed y limits (s), used when at least 95 % of the task times fall
        inside (:func:`_band_or_auto`).
    fault_axis_max_millions : float, optional
        The x axis spans at least ``[0, fault_axis_max_millions]``.
    max_points : int, optional
        Draw every ``max(1, n // max_points)``-th task (the fit uses all).
    notes : str or sequence of str, optional
        Lines along the bottom of the figure.
    title : str, optional
        The title.
    save_path : str, optional
        PNG path; saved at dpi 150 with a tight bounding box.

    Returns
    -------
    matplotlib.figure.Figure or None
        None when no source has enough tasks with page faults.
    """
    entries, several = _source_list(source, labels, labels_required=True)
    runs = []
    for src, label in entries:
        tasks = _as_timing_frame(src)
        if "minor_page_faults" not in tasks.columns:
            logger.info(
                f"plot_fault_time_correlation: {label or 'the run'} has no "
                "minor_page_faults; skipped."
            )
            continue
        faults = tasks["minor_page_faults"].to_numpy(dtype=float) / 1e6
        times = _non_io_task_time(tasks, task_columns)
        ok = np.isfinite(faults) & np.isfinite(times)
        if ok.sum() < 10:
            logger.info(
                f"plot_fault_time_correlation: {label or 'the run'} has fewer "
                "than 10 tasks with page faults; skipped."
            )
            continue
        runs.append((label, faults[ok], times[ok]))
    if not runs:
        return None

    figure, ax = _performance_figure((9, 6) if several else (9, 7))
    for i, (label, faults, times) in enumerate(runs):
        step = max(1, len(faults) // max_points) if max_points else 1
        slope, intercept = np.polyfit(faults, times, 1)
        r = np.corrcoef(faults, times)[0, 1]
        xs = np.linspace(0, faults.max(), 50)
        if several:
            color = f"C{i}"
            ax.scatter(faults[::step], times[::step], s=4, alpha=0.25, color=color)
            ax.plot(
                xs,
                intercept + slope * xs,
                color=color,
                linewidth=2,
                label=f"{label}: {slope:.2f} s/Mfault, r={r:.2f}",
            )
        else:
            ax.scatter(
                faults[::step],
                times[::step],
                s=2,
                alpha=0.08,
                color="tab:blue",
                rasterized=True,
                linewidths=0,
            )
            ax.plot(
                xs,
                intercept + slope * xs,
                color="tab:red",
                label=(
                    f"fit: {intercept:.1f} s + {slope:.2f} s/Mfault "
                    f"(= {slope:.2f} µs/fault),  r = {r:.3f}"
                ),
            )
    ax.set_xlim(
        0, max(fault_axis_max_millions or 0, 1.05 * max(f.max() for _, f, _ in runs))
    )
    lim = _band_or_auto(np.concatenate([t for *_, t in runs]), task_time_band)
    if lim:
        ax.set_ylim(*lim)
    ax.set_xlabel("Minor page faults per task (millions)")
    ax.set_ylabel("non_io_task_time (s)")
    ax.set_title(title if title is not None else "Task Time vs Page Faults")
    ax.grid(True, color="lightgray", alpha=0.5)
    ax.legend()
    _add_notes(figure, notes)
    _save_figures({"figure": figure}, save_path)
    return figure


# The quantities of plot_task_time_distribution: the title and the label of the axis.
_TASK_QUANTITIES = {
    "task_time": ("Time of the tasks", "Time of a task (s)"),
    "non_io_task_time": (
        "Time of the tasks without loading and writing",
        "Time of a task without loading and writing (s)",
    ),
    "read_rate": ("Read rate of the tasks", "Read rate of a task (MiB/s)"),
}


def _task_quantity(tasks, quantity, task_columns, read_time_column):
    """One value per task of a quantity of :data:`_TASK_QUANTITIES`; the read rate is the
    data read over ``read_time_column``, by default the task column. Returns ``(values,
    GiB read)``; the values are None when the needed columns are absent, the GiB read is
    the total for the read rate, else 0."""
    columns = _task_columns(task_columns)
    if quantity == "task_time":
        return _column_values(tasks, columns["task"], task_columns), 0.0
    if quantity == "non_io_task_time":
        return _non_io_task_time(tasks, task_columns), 0.0
    if quantity == "read_rate":
        time_column = read_time_column or columns["task"]
        if "read_chars" not in tasks.columns or time_column not in tasks.columns:
            return None, 0.0
        read_gib = _per_task_totals(tasks)["read_gib"].to_numpy(dtype=float)
        rate = read_gib * 1024 / tasks[time_column].to_numpy(dtype=float)
        return rate, float(np.nansum(read_gib))
    raise ValueError(
        f"quantity must be one of {list(_TASK_QUANTITIES)}; got {quantity!r}."
    )


def _count_ticks(axis, n_ticks=5):
    """Put the ticks of a matplotlib axis with a number of tasks, on which everything is
    drawn, at whole numbers: at least three, if it has as many."""
    from matplotlib.ticker import MaxNLocator

    low, high = sorted(axis.get_view_interval())
    n_whole = int(np.floor(high) - np.ceil(low)) + 1
    axis.set_major_locator(
        MaxNLocator(
            nbins=n_ticks,
            integer=True,
            steps=[1, 2, 5, 10],
            min_n_ticks=min(max(n_whole, 1), 3),
        )
    )


def _source_styles(n_sources):
    """The look of the lines of several sources: color, marker and dash
    (:func:`~astroviper.distributed_applications.reports.figure_style.line_style`), or for
    many sources, which have an order (a scaling series), a color scale."""
    from matplotlib import colormaps

    if n_sources <= len(COLORS):
        return [line_style(index) for index in range(n_sources)]
    # The light end of the color scale has too little contrast to the page.
    shades = colormaps["viridis"](np.linspace(0.0, 0.7, n_sources))
    return [
        {**line_style(index), "color": tuple(shade)}
        for index, shade in enumerate(shades)
    ]


@in_report_style
def plot_task_time_distribution(
    source,
    labels=None,
    quantity="task_time",
    kind="cdf",
    pooled=False,
    panel_labels=None,
    bins=50,
    log_counts=False,
    quantile_line=0.95,
    read_time_column=None,
    task_columns=None,
    notes=None,
    title=None,
    save_path=None,
):
    """The distribution of a per-task quantity: the empirical CDF or the
    histogram, one curve per source.

    The upper percentiles of the task time set the end of the map tasks, so
    the right-hand edge of a CDF is the straggler tail; the dotted line marks
    the 95th percentile the performance measures use.

    Parameters
    ----------
    source : dict or pandas.DataFrame, or a list of them
        The application return dict or its ``timing_node_tasks`` frame, or a
        list or tuple of them.
    labels : sequence of str, optional
        One label per source; required for several sources unless
        ``pooled=True``. Sources with the same label are drawn as one
        histogram.
    quantity : {"task_time", "non_io_task_time", "read_rate"}, optional
        The task column, the time outside the load and write segments
        (:func:`_non_io_task_time`), or the read rate in MiB/s (the GiB read,
        from the ``read_chars`` series, over ``read_time_column``).
    kind : {"cdf", "histogram"}, optional
        The empirical CDF (sorted values against their rank over the count) or
        the histogram: filled for one source or ``pooled``, else step histograms
        on shared bin edges, one per distinct label.
    pooled : bool, optional
        One histogram of all sources' tasks.
    panel_labels : sequence of str, optional
        One panel title per source, for step histograms only: one panel per
        distinct value, stacked and sharing x.
    bins : int or sequence of float, optional
        Histogram bins; for step histograms the number of shared edges
        ``linspace(min, max, bins)`` over all values, or the edges themselves.
    log_counts : bool, optional
        A logarithmic count axis.
    quantile_line : float, optional
        The fraction marked on the CDF (None: no line).
    read_time_column : str, optional
        The time column of the read rate; None for the task column.
    task_columns : dict, optional
        The node task's columns (as for :func:`plot_task_stream`); None for
        the imager's.
    notes : str or sequence of str, optional
        Lines along the bottom of the figure.
    title : str, optional
        The title.
    save_path : str, optional
        PNG path; saved at dpi 150 with a tight bounding box.

    Returns
    -------
    matplotlib.figure.Figure or None
        None when no source has finite values of the quantity.

    Raises
    ------
    ValueError
        For an unknown ``quantity`` or ``kind``, several sources without
        labels (unless pooled), and ``panel_labels`` that are not one per
        source of step histograms.
    """
    if kind not in ("cdf", "histogram"):
        raise ValueError(f"kind must be 'cdf' or 'histogram'; got {kind!r}.")
    entries, several = _source_list(
        source, labels, labels_required=not (kind == "histogram" and pooled)
    )
    steps = kind == "histogram" and several and not pooled
    if panel_labels is not None and not (steps and len(panel_labels) == len(entries)):
        raise ValueError(
            "panel_labels takes one panel title per source and goes with step "
            "histograms (kind='histogram', several sources, pooled=False)."
        )
    panel_of = [None] * len(entries) if panel_labels is None else list(panel_labels)
    runs = []
    total_read_gib = 0.0
    for (src, label), panel in zip(entries, panel_of, strict=True):
        values, read_gib = _task_quantity(
            _as_timing_frame(src), quantity, task_columns, read_time_column
        )
        if values is None:
            continue
        total_read_gib += read_gib
        values = values[np.isfinite(values)]
        if len(values):
            runs.append((label, panel, values))
    if not runs:
        logger.info(f"plot_task_time_distribution: no {quantity} values; skipping.")
        return None
    default_title, axis_label = _TASK_QUANTITIES[quantity]
    subtitle = count_text(sum(len(values) for *_, values in runs), "tasks")
    if quantity == "read_rate":
        subtitle += (
            f", {_data_text(total_read_gib)} read in all (counted by the system calls)"
        )
    explanation = []
    handles = None

    if kind == "cdf":
        figure, axes = page_figure(2.2)
        axes = list(axes[:, 0])
        for (label, _, values), style in zip(
            runs, _source_styles(len(runs)), strict=True
        ):
            values = np.sort(values)
            axes[0].plot(
                values,
                np.arange(1, len(values) + 1) / len(values),
                drawstyle="steps-post",
                color=style["color"],
                linestyle="-" if len(runs) == 1 else style["linestyle"],
                linewidth=1.2,
                marker=style["marker"] if len(values) <= 60 or len(runs) > 1 else None,
                markevery=max(1, len(values) // 12) if len(values) > 60 else 1,
                markersize=3.5,
                label=label if label is not None else count_text(len(values), "tasks"),
            )
        explanation.append(
            "A curve gives the fraction of the tasks whose value is at most the one "
            "on the axis."
        )
        if quantile_line is not None:
            axes[0].axhline(quantile_line, color=MUTED, linestyle=":", linewidth=1)
            explanation.append(f"Dotted: {100 * quantile_line:g} % of the tasks.")
        axes[0].set_ylim(0.0, 1.05)
        axes[0].set_ylabel("Fraction of the tasks")
        if several or runs[0][0] is not None:
            handles = _legend_handles(axes[0])
    elif pooled or not several:
        figure, axes = page_figure(2.2)
        axes = list(axes[:, 0])
        axes[0].hist(np.concatenate([v for *_, v in runs]), bins=bins, color=COLORS[0])
        axes[0].set_ylabel("Number of tasks")
    else:
        all_values = np.concatenate([v for *_, v in runs])
        edges = (
            np.linspace(all_values.min(), all_values.max(), bins)
            if np.isscalar(bins)
            else np.asarray(bins, dtype=float)
        )
        panel_names = list(dict.fromkeys(panel for _, panel, _ in runs))
        figure, axes = page_figure(
            1.9 * len(panel_names), len(panel_names), 1, sharex=True
        )
        axes = list(axes[:, 0])
        names = list(dict.fromkeys(label for label, _, _ in runs))
        styles = dict(zip(names, _source_styles(len(names)), strict=True))
        for ax, panel in zip(axes, panel_names, strict=True):
            grouped = {}
            for label, run_panel, values in runs:
                if run_panel == panel:
                    grouped.setdefault(label, []).append(values)
            for label, parts in grouped.items():
                ax.hist(
                    np.concatenate(parts),
                    bins=edges,
                    histtype="step",
                    linewidth=1.2,
                    color=styles[label]["color"],
                    linestyle=styles[label]["linestyle"],
                    label=str(label),
                )
            ax.set_ylabel("Number of tasks")
            if panel is not None:
                panel_title(ax, panel)
        handles = _legend_handles(*axes)
    for ax in axes:
        ax.grid(True, **GRID)
        ax.set_axisbelow(True)
        if kind == "histogram":
            if log_counts:
                ax.set_yscale("log")
            else:
                _count_ticks(ax.yaxis)
    axes[-1].set_xlabel(axis_label)
    finish_figure(
        figure,
        title or default_title,
        subtitle,
        "\n".join([" ".join(explanation), *_note_lines(notes)]).strip(),
        handles,
    )
    _save_figures({"figure": figure}, save_path)
    return figure


@in_report_style
def plot_task_phase_times(
    source,
    labels=None,
    columns=None,
    statistic="median",
    layout="grouped",
    task_columns=None,
    notes=None,
    title=None,
    save_path=None,
):
    """The time of the node task's phases: a statistic over the tasks per
    phase and source, or every task's phases.

    Parameters
    ----------
    source : dict or pandas.DataFrame, or a list of them
        The application return dict or its ``timing_node_tasks`` frame, or a
        list or tuple of them.
    labels : sequence of str, optional
        One label per source; required for several sources.
    columns : dict, optional
        ``{legend label: column spec}``: a column name, a tuple of names
        (summed) or ``"non_io_task_time"`` (:func:`_non_io_task_time`); an
        entry whose columns are absent is left out. By default the task
        stream's load, non-I/O and write segments.
    statistic : {"median", "mean"}, optional
        The statistic over the tasks (not used by ``layout="per_task"``).
    layout : {"grouped", "stacked", "per_task"}, optional
        ``"grouped"``: one row per phase with one bar per source, the
        statistic in seconds, and for several sources in a second panel its
        share of the source's statistic of the task column (written at the bars
        of one source). ``"stacked"``: one bar per source, the phases
        stacked, the total written at its end. ``"per_task"`` (one source): every
        task's phases stacked, the tasks sorted by the task column, with the
        median task time.
    task_columns : dict, optional
        The node task's columns (as for :func:`plot_task_stream`); None for
        the imager's.
    notes : str or sequence of str, optional
        Lines along the bottom of the figure.
    title : str, optional
        The title.
    save_path : str, optional
        PNG path; saved at dpi 150 with a tight bounding box.

    Returns
    -------
    matplotlib.figure.Figure or None
        None when no column is present.

    Raises
    ------
    ValueError
        For an unknown ``statistic`` or ``layout``, ``layout="per_task"``
        with several sources and several sources without labels.
    """
    reduce = _statistic_function(statistic)
    if layout not in ("grouped", "stacked", "per_task"):
        raise ValueError(
            f"layout must be 'grouped', 'stacked' or 'per_task'; got {layout!r}."
        )
    entries, several = _source_list(source, labels, labels_required=True)
    if layout == "per_task" and several:
        raise ValueError("layout='per_task' draws one source.")
    task_column = _task_columns(task_columns)["task"]
    frames = [_as_timing_frame(src) for src, _ in entries]
    if columns is None:
        columns = _segment_columns(frames[0], task_columns)
    values = [
        {
            name: values
            for name, values in (
                (name, _column_values(tasks, spec, task_columns))
                for name, spec in columns.items()
            )
            if values is not None
        }
        for tasks in frames
    ]
    names = [name for name in columns if all(name in v for v in values)]
    for name in columns:
        if name not in names:
            logger.info(
                f"plot_task_phase_times: no {columns[name]} column; {name} left out."
            )
    if not names:
        return None
    label_of = [label if label is not None else "" for _, label in entries]
    legend = several or entries[0][1] is not None
    styles = _source_styles(len(frames) if layout == "grouped" else len(names))
    if layout != "grouped":
        colors = [
            _SEGMENTS[name][1] if name in _SEGMENTS else style["color"]
            for name, style in zip(names, styles, strict=True)
        ]
    counts = " / ".join(str(len(tasks)) for tasks in frames)
    single = all(len(tasks) == 1 for tasks in frames)
    subtitle = "One task" if single else f"{statistic.capitalize()} of {counts} tasks"
    task_seconds = [
        float(reduce(tasks[task_column].to_numpy(dtype=float))) for tasks in frames
    ]
    explanation = ""

    if layout == "grouped":
        # One source has room for its numbers and its shares in one panel.
        one = len(frames) == 1
        rows = [wrap_text(phase_name(name), 3.0 if one else 2.0) for name in names]
        n_lines = max(row.count("\n") + 1 for row in rows)
        row_height = max(0.15 * n_lines + 0.05, 0.12 * len(frames) + 0.08)
        figure, axes = page_figure(
            row_height * len(names) + 0.45, 1, 1 if one else 2, sharey=True
        )
        axes = list(axes[0])
        y = np.arange(len(names))
        height = 0.76 / len(frames)
        for i, (run, style) in enumerate(zip(values, styles, strict=True)):
            seconds = np.array([reduce(run[name]) for name in names])
            shares = 100 * seconds / task_seconds[i]
            offsets = y - 0.38 + (i + 0.5) * height
            for ax, widths in zip(axes, (seconds, shares), strict=False):
                ax.barh(
                    offsets,
                    widths,
                    height,
                    color=style["color"],
                    edgecolor="white",
                    linewidth=0.4,
                    label=label_of[i],
                )
            if one:
                _write_bar_values(
                    axes[0],
                    offsets,
                    seconds,
                    [
                        f"{_seconds_text(value)} ({number_text(share, 2)} %)"
                        for value, share in zip(seconds, shares, strict=True)
                    ],
                )
        axes[0].set_yticks(y, rows)
        axes[0].set_ylim(len(names) - 0.5, -0.5)
        axes[0].set_xlabel("Time in a task (s)")
        if one:
            whole = "the time" if single else f"the {statistic} time"
            subtitle += (
                f"; in brackets the part of {whole} of a task, "
                f"{_seconds_text(task_seconds[0])}"
            )
        else:
            axes[1].set_xlabel(f"Part of the {statistic} time of a task (%)")
        handles = _legend_handles(axes[0]) if legend else None
        default_title = "Time of the steps of a task"
        grid = "x"
    elif layout == "stacked":
        figure, axes = page_figure(0.32 * len(frames) + 0.55)
        axes = [axes[0, 0]]
        left = np.zeros(len(frames))
        for name, color in zip(names, colors, strict=True):
            widths = np.array([reduce(run[name]) for run in values], dtype=float)
            axes[0].barh(
                np.arange(len(frames)),
                widths,
                0.6,
                left=left,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                label=phase_name(name),
            )
            left += widths
        _write_bar_values(
            axes[0], np.arange(len(frames)), left, [_seconds_text(s) for s in left]
        )
        axes[0].set_yticks(
            np.arange(len(frames)), [wrap_text(label, 1.5) for label in label_of]
        )
        axes[0].set_ylim(len(frames) - 0.5, -0.5)
        axes[0].set_xlabel("Time in a task (s)")
        handles = _legend_handles(axes[0])
        default_title = "Time of the steps of a task"
        explanation = "The number is the sum of the steps."
        grid = "x"
    else:
        tasks = frames[0].assign(
            **{f"__phase_{j}": values[0][name] for j, name in enumerate(names)}
        )
        order = tasks.sort_values(task_column, ignore_index=True)
        x = np.arange(len(order))
        figure, axes = page_figure(2.4)
        axes = [axes[0, 0]]
        bottom = np.zeros(len(order))
        for j, (name, color) in enumerate(zip(names, colors, strict=True)):
            heights = order[f"__phase_{j}"].to_numpy(dtype=float)
            axes[0].bar(
                x,
                heights,
                width=1.0,
                bottom=bottom,
                color=color,
                label=phase_name(name),
            )
            bottom += heights
        axes[0].stairs(
            order[task_column],
            np.arange(len(order) + 1) - 0.5,
            color=INK,
            linewidth=1.0,
            label="whole task",
        )
        median = float(order[task_column].median())
        axes[0].axhline(
            median,
            color=INK,
            ls="--",
            lw=1.0,
            label=f"median of the task time ({number_text(median, 3)} s)",
        )
        axes[0].set_xlabel("Tasks, sorted by their time")
        axes[0].set_ylabel("Time (s)")
        handles = _legend_handles(axes[0])
        subtitle = count_text(len(order), "tasks")
        default_title = "Time of the steps of each task"
        explanation = "White below the line: time of the task outside of these steps."
        grid = "y"
    for ax in axes:
        ax.grid(True, axis=grid, **GRID)
        ax.set_axisbelow(True)
    finish_figure(
        figure,
        title or default_title,
        subtitle,
        "\n".join([explanation, *_note_lines(notes)]).strip(),
        handles,
    )
    _save_figures({"figure": figure}, save_path)
    return figure


def phase_name(name):
    """A phase for a figure or a text: the headings of the phase layouts, written in
    capitals, as ordinary words.

    Parameters
    ----------
    name : str

    Returns
    -------
    str
    """
    if name in _SEGMENTS:
        return _SEGMENTS[name][0]
    heading, bracket, rest = str(name).partition("(")
    if heading.isupper() and len(heading.strip()) > 3:
        words = heading.split(" ")
        heading = " ".join(w if w in _ABBREVIATIONS else w.lower() for w in words)
        heading = heading[0].upper() + heading[1:]
    return heading + bracket + rest


# They stay in capitals in the name of a phase.
_ABBREVIATIONS = ("I/O", "FFT", "PSF", "MFS", "MVC", "Q", "U")


def _write_bar_values(ax, y, widths, texts):
    """Write ``texts`` at the ends of horizontal bars, with room for them."""
    widths = np.nan_to_num(np.asarray(widths, dtype=float))
    # The panel is about 3.5 inches wide.
    room = 1.0 - (max(text_width(text) for text in texts) + 0.1) / 3.5
    top = float(widths.max())
    ax.set_xlim(0.0, top / room if top > 0 else 1.0)
    for position, width, text in zip(y, widths, texts, strict=True):
        ax.annotate(
            text,
            (width, position),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize=TEXT_SIZE,
        )


_HOST_MARKERS = ("o", "s", "^", "D", "v", "<", ">", "p", "h", "*")


def plot_task_times_per_host(
    source,
    labels=None,
    columns=None,
    statistic="mean",
    kind="lines",
    sort="total",
    task_columns=None,
    notes=None,
    title=None,
    save_path=None,
):
    """Task times per host (the short ``hostname``), pooled over the
    sources, to spot slow hosts.

    Parameters
    ----------
    source : dict or pandas.DataFrame, or a list of them
        The application return dict or its ``timing_node_tasks`` frame, or a
        list or tuple of them (pooled).
    labels : sequence of str, optional
        One label per source; ``kind="tasks"`` colours the tasks by it.
    columns : dict, optional
        ``{legend label: column spec}`` (as for
        :func:`plot_task_phase_times`). By default the task stream's load,
        non-I/O and write segments and the task column for
        ``kind="lines"``, the task column otherwise.
    statistic : {"mean", "median"}, optional
        The statistic over a host's tasks.
    kind : {"lines", "bars", "tasks"}, optional
        ``"lines"``: one marker line per column over the hosts (the task
        column grey). ``"bars"`` (one column): horizontal bars, the first
        host on top. ``"tasks"`` (one column): every task as a point, the
        per-host median in black.
    sort : {"total", "name"}, optional
        Hosts by the statistic of the task column, largest first, or by
        name.
    task_columns : dict, optional
        The node task's columns (as for :func:`plot_task_stream`); None for
        the imager's.
    notes : str or sequence of str, optional
        Lines along the bottom of the figure.
    title : str, optional
        The title.
    save_path : str, optional
        PNG path; saved at dpi 150 with a tight bounding box.

    Returns
    -------
    matplotlib.figure.Figure or None
        None when the tasks have no ``hostname`` or no column is present.

    Raises
    ------
    ValueError
        For an unknown ``statistic``, ``kind`` or ``sort``, and several
        columns with ``kind="bars"`` or ``"tasks"``.
    """
    from matplotlib import colormaps

    _statistic_function(statistic)
    if kind not in ("lines", "bars", "tasks"):
        raise ValueError(f"kind must be 'lines', 'bars' or 'tasks'; got {kind!r}.")
    if sort not in ("total", "name"):
        raise ValueError(f"sort must be 'total' or 'name'; got {sort!r}.")
    entries, _ = _source_list(source, labels)
    task_column = _task_columns(task_columns)["task"]
    frames = []
    for i, (src, _) in enumerate(entries):
        tasks = _as_timing_frame(src)
        if "hostname" not in tasks.columns:
            logger.info("plot_task_times_per_host: no hostname column; skipping.")
            return None
        frames.append(tasks.assign(__source=i))
    tasks = pd.concat(frames, ignore_index=True)
    if columns is None:
        columns = (
            {**_segment_columns(tasks, task_columns), task_column: task_column}
            if kind == "lines"
            else {task_column: task_column}
        )
    if kind != "lines" and len(columns) != 1:
        raise ValueError(f"kind={kind!r} draws one column; got {list(columns)}.")
    table = pd.DataFrame({"host": tasks["hostname"].astype(str).str.split(".").str[0]})
    names = []
    for name, spec in columns.items():
        values = _column_values(tasks, spec, task_columns)
        if values is None:
            logger.info(f"plot_task_times_per_host: no {spec} column; {name} left out.")
            continue
        table[name] = values
        names.append(name)
    if not names:
        return None
    table["__task"] = tasks[task_column].to_numpy(dtype=float)
    per_host = table.groupby("host")[[*names, "__task"]].agg(statistic)
    per_host = (
        per_host.sort_values("__task", ascending=False)
        if sort == "total"
        else per_host.sort_index()
    )
    hosts = list(per_host.index)
    statistic_title = statistic.capitalize()
    order_note = (
        f"sorted by {statistic} total task time"
        if sort == "total"
        else "sorted by name"
    )

    if kind == "lines":
        x = np.arange(len(hosts))
        figure, ax = _performance_figure((max(12, 0.22 * len(hosts)), 7))
        n_colored = 0
        for name, spec in zip(names, (columns[n] for n in names), strict=True):
            if spec == task_column:
                ax.plot(
                    x, per_host[name], marker=".", color="gray", alpha=0.5, label=name
                )
            else:
                ax.plot(
                    x,
                    per_host[name],
                    marker=_HOST_MARKERS[n_colored % len(_HOST_MARKERS)],
                    color=f"C{n_colored}",
                    label=name,
                )
                n_colored += 1
        ax.set_xticks(x, hosts, rotation=90, fontsize=7)
        ax.set_xlabel(f"Host ({order_note})")
        ax.set_ylabel(f"{statistic_title} Task Time (seconds)")
        ax.set_title(title or f"{statistic_title} Task Times per Host")
        ax.grid(True, color="lightgray")
        ax.legend()
        figure.tight_layout(rect=(0, 0.04, 1, 1) if notes else (0, 0, 1, 1))
    elif kind == "bars":
        name = names[0]
        y = np.arange(len(hosts))[::-1]  # the first host on top
        figure, ax = _performance_figure((7, max(5, 0.2 * len(hosts))))
        ax.barh(y, per_host[name].to_numpy(dtype=float), color="C1")
        ax.set_yticks(y, hosts, fontsize=8)
        ax.set_xlabel(name)
        ax.set_title(title or f"{statistic_title} task time per host")
        ax.grid(True, axis="x", color="lightgray")
        ax.set_axisbelow(True)
        figure.tight_layout()
    else:
        name = names[0]
        host_x = pd.Series(np.arange(len(hosts)), index=hosts)
        x = table["host"].map(host_x).to_numpy()
        figure, ax = _performance_figure((16, 7))
        cmap = colormaps["tab10"]
        label_of = [label for _, label in entries]
        groups = list(dict.fromkeys(label_of))
        source_group = np.array([groups.index(label_of[i]) for i in tasks["__source"]])
        for g, label in enumerate(groups):
            rows = source_group == g
            ax.scatter(
                x[rows],
                table[name].to_numpy()[rows],
                s=1,
                alpha=0.05,
                color=cmap(g % 10),
                rasterized=True,
                linewidths=0,
            )
            if label is not None:
                ax.scatter([], [], s=12, color=cmap(g % 10), label=str(label))
        medians = table.groupby("host")[name].median()
        ax.scatter(
            host_x[medians.index],
            medians,
            s=3,
            color="black",
            label="per-host median",
            zorder=3,
        )
        step = max(1, len(hosts) // 40)
        ax.set_xticks(
            host_x.iloc[::step], list(host_x.index[::step]), rotation=90, fontsize=6
        )
        ax.set_xlabel(
            f"Host ({len(hosts)} hosts, {order_note}; every {step}th labeled)"
        )
        ax.set_ylabel(name)
        ax.set_title(title or f"{name} per host (every task)")
        ax.grid(True, color="lightgray", alpha=0.5)
        ax.legend(fontsize=8, markerscale=2)
    _add_notes(figure, notes)
    _save_figures({"figure": figure}, save_path)
    return figure


# The quantities of plot_task_maps: title of the panel, name and unit at the color bar.
_TASK_MAP_PANELS = {
    "task_time": ("Time of the task", "Time", "s"),
    "peak_rss": ("Largest memory of the worker process", "Memory", "GiB"),
    "read": ("Data read (counted by the system calls)", "Data", "GiB"),
    "cpu": ("Mean CPU of the task (100 % is one core)", "CPU", "%"),
}


@in_report_style
def plot_task_maps(
    source,
    n_mapping_parallelism=None,
    quantities=("task_time", "peak_rss", "read", "cpu"),
    task_columns=None,
    title=None,
    save_path=None,
):
    """Per-task quantities on the grid of the node tasks' chunk indices.

    The node task ``task_id`` works on the chunks
    ``numpy.unravel_index(task_id, tuple(n_mapping_parallelism.values()))``;
    the first parallel axis runs up the rows, the second across. Structure
    in rows or columns points at the data layout (shards, file system
    targets) rather than at a slow host.

    Parameters
    ----------
    source : dict or pandas.DataFrame
        The application return dict, or its ``timing_node_tasks`` frame
        (then ``n_mapping_parallelism`` is needed).
    n_mapping_parallelism : dict, optional
        ``{parallel axis: number of chunks}`` of the run, two axes; None for
        the return dict's ``"n_mapping_parallelism"``.
    quantities : sequence of str, optional
        Which of ``"task_time"`` (the task column), ``"peak_rss"`` (GiB),
        ``"read"`` (GiB read) and ``"cpu"`` (the mean CPU over the task, %;
        :func:`_per_task_totals`) to draw; those not recorded are left out.
    task_columns : dict, optional
        The node task's columns (as for :func:`plot_task_stream`); None for
        the imager's.
    title : str, optional
        The figure title.
    save_path : str, optional
        PNG path; saved at dpi 150 with a tight bounding box.

    Returns
    -------
    matplotlib.figure.Figure or None
        None (with a logged reason) when the grid is not recorded or has
        other than two axes, or no quantity is recorded.

    Raises
    ------
    ValueError
        For an unknown quantity.
    """
    if not quantities or set(quantities) - set(_TASK_MAP_PANELS):
        raise ValueError(
            f"quantities must be a non-empty subset of {list(_TASK_MAP_PANELS)}."
        )
    if n_mapping_parallelism is None and isinstance(source, dict):
        n_mapping_parallelism = source.get("n_mapping_parallelism")
    if not n_mapping_parallelism or any(
        n is None for n in n_mapping_parallelism.values()
    ):
        logger.info(
            "plot_task_maps: the chunk grid (n_mapping_parallelism) is not recorded."
        )
        return None
    if len(n_mapping_parallelism) != 2:
        logger.info(
            "plot_task_maps: task maps need two parallel axes; this run was "
            f"mapped over {list(n_mapping_parallelism)}."
        )
        return None
    tasks = _as_timing_frame(source)
    if "task_id" not in tasks.columns:
        logger.info("plot_task_maps: the tasks have no task_id column.")
        return None
    (axis_0, n_0), (axis_1, n_1) = n_mapping_parallelism.items()
    task_id = tasks["task_id"].to_numpy(dtype=int)
    if task_id.min() < 0 or task_id.max() >= n_0 * n_1:
        logger.warning(
            f"plot_task_maps: task ids {task_id.min()}-{task_id.max()} do not fit "
            f"the {n_0} x {n_1} chunk grid."
        )
        return None
    rows, cols = np.unravel_index(task_id, (n_0, n_1))
    series = {}
    if "task_time" in quantities:
        series["task_time"] = _column_values(
            tasks, _task_columns(task_columns)["task"], task_columns
        )
    if {"peak_rss", "read", "cpu"} & set(quantities):
        totals = _per_task_totals(tasks)
        for key, column in (
            ("peak_rss", "peak_rss_gib"),
            ("read", "read_gib"),
            ("cpu", "mean_cpu_percent"),
        ):
            if key in quantities:
                series[key] = totals[column].to_numpy(dtype=float)
    panels = [
        key
        for key in quantities
        if series.get(key) is not None and np.isfinite(series[key]).any()
    ]
    if not panels:
        logger.info("plot_task_maps: none of the quantities is recorded.")
        return None
    ratio = n_0 / n_1
    n_columns = min(2, len(panels))
    n_rows = int(np.ceil(len(panels) / n_columns))
    width = (FIGURE_WIDTH - 0.3) / n_columns - 0.9
    # A grid that is much longer than wide is stretched; the others are drawn as they are,
    # and can be narrower than their place.
    height = float(np.clip(width * ratio, 1.0, 2.6))
    is_stretched = not 0.35 <= ratio <= 3
    grid_width = width if is_stretched else min(width, height / ratio)
    figure, axes = page_figure(
        n_rows * (height + 0.55), n_rows, n_columns, compress=True
    )
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    for ax, key in zip(axes.flat, panels, strict=False):
        title_of_panel, quantity, unit = _TASK_MAP_PANELS[key]
        factor = 1.0
        if unit == "GiB":
            unit, factor = _data_unit(np.nanmax(series[key]))
        grid = np.full((n_0, n_1), np.nan)
        grid[rows, cols] = series[key] * factor
        # The colors span at least a tenth of the largest value: tasks that are almost
        # equal look almost equal.
        shown = np.append(grid, 0.9 * np.nanmax(grid))
        image = ax.imshow(
            grid,
            origin="lower",
            aspect="auto" if is_stretched else "equal",
            interpolation="nearest",
            **color_scale(shown),
        )
        ax.set_facecolor("#c9ced4")
        _count_ticks(ax.xaxis, max(1, int(width / 0.5)))
        _count_ticks(ax.yaxis, max(1, int(height / 0.3)))
        image_title(ax, title_of_panel, grid_width)
        add_color_bar(figure, image, ax, f"{quantity} ({unit})", height)
        ax.set_xlabel(f"Chunk along {axis_1}")
        ax.set_ylabel(f"Chunk along {axis_0}")
    finish_figure(
        figure,
        title or "The tasks at the places of their chunks",
        f"{n_0} \N{MULTIPLICATION SIGN} {n_1} chunks along {axis_0} and {axis_1}",
        "Each field of a map is a task. Rows or columns that differ point to the layout "
        "of the data on disk, single fields to a slow worker.",
    )
    _save_figures({"figure": figure}, save_path)
    return figure


def assign_task_stream_lanes(tasks):
    """Assign each task to a per-host worker lane; returns
    ``(frame, hosts, n_lanes)`` where the frame gains ``start``/``end``
    (seconds since the first task) and ``host_idx``/``lane``/``row`` columns
    (row = global y position in the stream).

    When the frame carries the recorded execution identity
    (``process_pid`` + ``thread_native_id``, written by the node and reduce
    tasks), a lane IS one (process, thread) slot --
    exact, and reduce rows recorded with the same identity land on the lane
    they truly ran on. Frames without identity fall back to first-fit
    interval packing within each host (valid because every worker slot runs
    one task at a time).
    """
    t = tasks.copy()
    if "task_failed_phase" in t.columns and t["task_failed_phase"].notna().any():
        logger.info(
            f"note: {t['task_failed_phase'].notna().sum()} failed tasks included "
            "in the stream (their spans are real wall time)"
        )
    t0 = t["start_unixtime"].min()
    t["start"] = t["start_unixtime"] - t0
    t["end"] = t["start"] + t["T_image_cube_task"]
    hosts = sorted(t["hostname"].unique())
    t["host_idx"] = t["hostname"].map(hosts.index)
    t["lane"] = -1
    lane_offset, offsets = {}, 0

    has_identity = (
        {"process_pid", "thread_native_id"} <= set(t.columns)
        and t["process_pid"].notna().all()
        and t["thread_native_id"].notna().all()
    )
    for h in hosts:
        idx = t.index[t["hostname"] == h]
        if has_identity:
            # True lanes: one per (process, thread), ordered by first activity.
            sub = t.loc[idx]
            first = (
                sub.groupby(["process_pid", "thread_native_id"])["start"]
                .min()
                .sort_values()
            )
            lane_of = {key: ln for ln, key in enumerate(first.index)}
            t.loc[idx, "lane"] = [
                lane_of[(p, th)]
                for p, th in zip(
                    sub["process_pid"], sub["thread_native_id"], strict=False
                )
            ]
            n_lanes_h = len(lane_of)
        else:
            busy_until = []  # per-lane end time
            order = t.loc[idx].sort_values("start").index
            for i in order:
                s = t.at[i, "start"]
                for ln, bu in enumerate(busy_until):
                    if bu <= s + 1e-6:
                        t.at[i, "lane"] = ln
                        busy_until[ln] = t.at[i, "end"]
                        break
                else:
                    t.at[i, "lane"] = len(busy_until)
                    busy_until.append(t.at[i, "end"])
            n_lanes_h = len(busy_until)
        lane_offset[h] = offsets
        offsets += n_lanes_h
    t["row"] = [
        lane_offset[h] + ln for h, ln in zip(t["hostname"], t["lane"], strict=False)
    ]
    return t, hosts, offsets


def _performance_measures_of_run(
    source, compute_resources, timing_phases, task_columns, fixed_non_io_compute
):
    """The performance measures of one run; see :func:`performance_measures`."""
    tasks = _as_timing_frame(source)
    columns = _task_columns(task_columns)
    resources = _compute_resources(source, compute_resources)
    timing, reduce_tasks = {}, None
    if isinstance(source, dict):
        timing = source.get("timing_distributed_application") or {}
        records = source.get("timing_reduce_nodes")
        if records is not None and len(records):
            reduce_tasks = pd.DataFrame(records)

    def recorded(key):
        value = timing.get(key)
        return np.nan if value is None else float(value)

    durations = tasks[columns["task"]].to_numpy(dtype=float)
    placed = (
        len(tasks) > 0
        and "start_unixtime" in tasks.columns
        and bool(tasks["start_unixtime"].notna().all())
    )
    p, provenance = np.nan, None
    if resources.get("n_worker_slots") is not None or placed:
        identity = ("start_unixtime", "hostname", "process_pid", "thread_native_id")
        lanes = tasks[[c for c in identity if c in tasks.columns]].assign(
            T_image_cube_task=durations
        )
        p, provenance = _n_worker_slots(resources, lanes)

    work_measured = float(tasks[columns["task"]].sum())
    work_map, fixed_compute_shift = work_measured, 0.0
    if fixed_non_io_compute is not None:
        io_columns = [c for c in columns["load"] if c in tasks.columns]
        if columns["write"]:
            io_columns.append(columns["write"])
        work_map = float(tasks[io_columns].sum(axis=1).sum()) + (
            fixed_non_io_compute * len(tasks)
        )
        fixed_compute_shift = (work_measured - work_map) / p
    work_reduce = 0.0
    if reduce_tasks is not None:
        work_reduce = float(
            (reduce_tasks["end_unixtime"] - reduce_tasks["start_unixtime"]).sum()
        )
    work = work_map + work_reduce

    compute_start = recorded("compute_start_unixtime")
    t3 = recorded("compute_end_unixtime")
    t0, t0_reconstructed = recorded("application_start_unixtime"), False
    if np.isnan(t0) and timing_phases is not None and np.isfinite(compute_start):
        pre_steps, _ = _driver_steps(timing_phases)
        step_times = [recorded(key) for _, key in pre_steps]
        t0 = compute_start - sum(v for v in step_times if np.isfinite(v))
        t0_reconstructed = True
    compute_time = recorded("T_compute_dask_graph")
    total_time = recorded("T_total")

    placed_measures = dict.fromkeys(
        (
            "first_task_start_unixtime",
            "map_end_unixtime",
            "task_window",
            "pre_map",
            "post_map",
            "map_busy_fraction",
            "time_to_95_percent_busy",
            "p95_task_end",
            "idle_ramp",
            "idle_in_window",
            "idle_tail",
        ),
        np.nan,
    )
    if placed:
        starts = tasks["start_unixtime"].to_numpy(dtype=float)
        t1 = float(starts.min())
        t2 = float(np.nanmax(starts + durations))
        rel_starts, rel_ends = starts - t1, starts + durations - t1
        task_window = t2 - t1
        event_times, running = _running_task_count(rel_starts, rel_ends)
        reach = running >= 0.95 * p
        to_busy = float(event_times[np.argmax(reach)]) if reach.any() else np.nan
        p95_task_end = float(np.quantile(rel_ends, 0.95))

        def idle(a, b):
            if b <= a:
                return 0.0
            busy = np.clip(
                np.minimum(rel_ends, b) - np.maximum(rel_starts, a), 0.0, None
            )
            return (b - a) - float(np.nansum(busy)) / p

        ramp_end = 0.0 if np.isnan(to_busy) else to_busy
        tail_start = max(p95_task_end, ramp_end)
        if np.isfinite(compute_start):
            pre_map, post_map = t1 - compute_start, t3 - t2
        else:
            pre_map, post_map = 0.0, compute_time - task_window
        placed_measures = {
            "first_task_start_unixtime": t1,
            "map_end_unixtime": t2,
            "task_window": task_window,
            "pre_map": pre_map,
            "post_map": post_map,
            "map_busy_fraction": work_measured / (p * task_window),
            "time_to_95_percent_busy": to_busy,
            "p95_task_end": p95_task_end,
            "idle_ramp": idle(0.0, ramp_end),
            "idle_in_window": idle(ramp_end, tail_start),
            "idle_tail": idle(tail_start, task_window),
        }
    t1 = placed_measures["first_task_start_unixtime"]
    map_reduce_window = t3 - t1 - fixed_compute_shift
    end_to_end_window = t3 - t0 - fixed_compute_shift
    speedup_map_reduce = work / map_reduce_window
    speedup_end_to_end = work / end_to_end_window
    return {
        "n_worker_slots": p,
        "n_worker_slots_reconstructed": provenance == "lane packing",
        "n_map_tasks": len(tasks),
        "n_reduce_tasks": 0 if reduce_tasks is None else len(reduce_tasks),
        "work_map": work_map,
        "work_reduce": work_reduce,
        "work": work,
        "ideal_time": work / p,
        "task_time_median": float(np.nanmedian(durations)) if len(tasks) else np.nan,
        "task_time_max": float(np.nanmax(durations)) if len(tasks) else np.nan,
        "application_start_unixtime": t0,
        "application_start_reconstructed": t0_reconstructed,
        "first_task_start_unixtime": t1,
        "map_end_unixtime": placed_measures["map_end_unixtime"],
        "compute_start_unixtime": compute_start,
        "compute_end_unixtime": t3,
        "fixed_compute_shift": fixed_compute_shift,
        "task_window": placed_measures["task_window"],
        "map_reduce_window": map_reduce_window,
        "end_to_end_window": end_to_end_window,
        "driver_setup_before_first_task": t1 - t0,
        "pre_map": placed_measures["pre_map"],
        "post_map": placed_measures["post_map"],
        "T_compute_dask_graph": compute_time,
        "T_total": total_time,
        "fixed_costs": total_time - compute_time,
        "map_busy_fraction": placed_measures["map_busy_fraction"],
        "time_to_95_percent_busy": placed_measures["time_to_95_percent_busy"],
        "p95_task_end": placed_measures["p95_task_end"],
        "idle_ramp": placed_measures["idle_ramp"],
        "idle_in_window": placed_measures["idle_in_window"],
        "idle_tail": placed_measures["idle_tail"],
        "speedup_map_reduce": speedup_map_reduce,
        "speedup_end_to_end": speedup_end_to_end,
        "parallel_efficiency_map_reduce": speedup_map_reduce / p,
        "parallel_efficiency_end_to_end": speedup_end_to_end / p,
    }


def performance_measures(
    source,
    compute_resources=None,
    scaling="strong",
    timing_phases=None,
    task_columns=None,
    fixed_non_io_compute=None,
):
    """The performance measures of the RADPS benchmarking memo for one or
    several runs of a distributed application.

    The map tasks run from t1 (the first task start) to t2 (the end of the
    last map task); the compute call, with the reduce, ends at t3; the
    application starts at t0. The work W is the summed time of the map and
    reduce tasks, p the number of worker slots (tasks that can run at once),
    and the speedups over the map reduce window ``W / (t3 - t1)`` and the end
    to end window ``W / (t3 - t0)`` in worker units, with the parallel
    efficiencies ``S / p``.

    Parameters
    ----------
    source : dict, pandas.DataFrame or sequence of dict
        The application's return dict (``"timing_node_tasks"``,
        ``"timing_distributed_application"``, ``"timing_reduce_nodes"`` and
        ``"compute_resources"`` when recorded) or its ``timing_node_tasks``
        frame, for one run; a sequence of return dicts for several runs.
    compute_resources : dict or sequence, optional
        Replaces the recorded ``return_dict["compute_resources"]`` (keys of
        :data:`~astroviper.utils.data_partitioning.COMPUTE_RESOURCES_KEYS`,
        e.g. ``{"n_worker_slots": 112}`` for a run that recorded none); for
        several runs a sequence aligned with ``source``, None entries meaning
        the recorded value. p is its ``n_worker_slots``; without one the map
        tasks are packed into lanes (:func:`assign_task_stream_lanes`).
    scaling : str, optional
        ``"strong"`` (default) or ``"weak"``, for the relative measures of
        several runs: strong scaling compares with the first usable run of
        the lowest p, ``S_rel = p_b (t3 - t1)_b / (t3 - t1)``; weak scaling
        with the first usable run, ``S_rel = p_b (W / W_b) (t3 - t1)_b /
        (t3 - t1)`` (the same for the end to end window).
    timing_phases : list of tuple, optional
        The phase layout of ``"timing_distributed_application"``, the
        application's ``DISTRIBUTED_APPLICATION_TIMING_PHASES``. Used only
        when ``application_start_unixtime`` was not recorded: t0 is then the
        compute start minus the recorded steps before ``T_compute_dask_graph``.
    task_columns : dict, optional
        The node task timing columns, as for :func:`plot_task_stream`
        (``None``: the imager's, :data:`IMAGING_TASK_STREAM_COLUMNS`); load
        columns the frame lacks are left out.
    fixed_non_io_compute : float, optional
        Seconds. Every map task is counted as its load and write time plus
        this fixed non-I/O compute, and both windows are shortened by the
        removed excess compute per worker slot, ``fixed_compute_shift``.

    Returns
    -------
    dict or pandas.DataFrame
        For one run a dict (times in seconds, ``*_unixtime`` absolute):
        ``n_worker_slots`` (p), ``n_worker_slots_reconstructed`` (True when
        lane-packed), ``n_map_tasks``, ``n_reduce_tasks``, ``work_map``,
        ``work_reduce``, ``work`` (W), ``ideal_time`` (W / p),
        ``task_time_median``, ``task_time_max``,
        ``application_start_unixtime`` (t0), ``application_start_reconstructed``,
        ``first_task_start_unixtime`` (t1), ``map_end_unixtime`` (t2),
        ``compute_start_unixtime``, ``compute_end_unixtime`` (t3),
        ``fixed_compute_shift``, ``task_window`` (t2 - t1),
        ``map_reduce_window`` (t3 - t1 - shift), ``end_to_end_window``
        (t3 - t0 - shift), ``driver_setup_before_first_task`` (t1 - t0),
        ``pre_map`` (t1 - compute start; 0 without that anchor), ``post_map``
        (t3 - t2; without the compute start, ``T_compute_dask_graph`` minus
        the task window), ``T_compute_dask_graph``, ``T_total``,
        ``fixed_costs`` (``T_total - T_compute_dask_graph``),
        ``map_busy_fraction`` (measured map work / (p (t2 - t1))),
        ``time_to_95_percent_busy`` (from t1 until 95 % of p run; NaN if
        never), ``p95_task_end`` (95th percentile of the map task ends, from
        t1), the idle worker time per worker during the ramp (until 95 %
        busy), inside the window and in the straggler tail (after
        ``p95_task_end``) ``idle_ramp``, ``idle_in_window``, ``idle_tail``
        (with W of the map tasks over p they sum to the task window), and
        ``speedup_map_reduce``, ``speedup_end_to_end``,
        ``parallel_efficiency_map_reduce``,
        ``parallel_efficiency_end_to_end``. A value that cannot be worked out
        is NaN: without ``start_unixtime`` every time placed on the run's
        wall clock, and p when it was not recorded. For several runs a
        DataFrame, one row per run in input order, with the columns
        ``speedup_map_reduce_relative``, ``speedup_end_to_end_relative``,
        ``parallel_efficiency_map_reduce_relative`` and
        ``parallel_efficiency_end_to_end_relative`` added (NaN for a run
        whose map reduce window is not finite).

    Raises
    ------
    ValueError
        For an unknown ``scaling``, a ``compute_resources`` for several runs
        that is not a sequence aligned with ``source``, or a
        ``timing_phases`` without a ``T_compute_dask_graph`` step.
    """
    if scaling not in ("strong", "weak"):
        raise ValueError(f"scaling must be 'strong' or 'weak'; got {scaling!r}.")
    if isinstance(source, (dict, pd.DataFrame)):
        return _performance_measures_of_run(
            source, compute_resources, timing_phases, task_columns, fixed_non_io_compute
        )
    sources = list(source)
    if compute_resources is None:
        overrides = [None] * len(sources)
    elif isinstance(compute_resources, dict) or len(compute_resources) != len(sources):
        raise ValueError(
            "For several runs compute_resources is a sequence aligned with "
            "source (None entries: the recorded compute resources)."
        )
    else:
        overrides = list(compute_resources)
    measures = pd.DataFrame(
        [
            _performance_measures_of_run(
                run, override, timing_phases, task_columns, fixed_non_io_compute
            )
            for run, override in zip(sources, overrides, strict=True)
        ]
    )
    usable = np.isfinite(measures["map_reduce_window"].to_numpy(dtype=float))
    for window in ("map_reduce", "end_to_end"):
        measures[f"speedup_{window}_relative"] = np.nan
    if usable.any():
        if scaling == "strong":
            base = measures.loc[usable, "n_worker_slots"].astype(float).idxmin()
        else:
            base = measures.index[usable][0]
        ratio = measures["work"] / measures.at[base, "work"] if scaling == "weak" else 1
        for window in ("map_reduce", "end_to_end"):
            relative = (
                measures.at[base, "n_worker_slots"]
                * ratio
                * measures.at[base, f"{window}_window"]
                / measures[f"{window}_window"]
            )
            measures[f"speedup_{window}_relative"] = relative.where(usable)
    for window in ("map_reduce", "end_to_end"):
        measures[f"parallel_efficiency_{window}_relative"] = (
            measures[f"speedup_{window}_relative"] / measures["n_worker_slots"]
        )
    return measures


def plot_application_task_stream(source, title=None, save_path=None):
    """Plot every distributed graph in one vertically stacked task stream.

    :func:`plot_task_stream` shows the last graph; this function reads
    ``source["timing_graphs"]`` and gives each graph its own panel.  Panels are independently time-scaled so
    short weighting graphs remain readable beside longer imaging-cycle graphs.

    Parameters
    ----------
    source : dict
        Continuum application result containing ``timing_graphs``. Each record
        supplies ``stage``, structured ``stage_kind``,
        a ``timing_node_tasks`` or ``timing_finalization`` frame, and
        compute-window anchors.
    title : str, optional
        Overall figure title.
    save_path : str, optional
        PNG path. The figure is returned whether or not it is saved.

    Returns
    -------
    matplotlib.figure.Figure or None
        Stacked task-stream figure, or ``None`` when no graph records can be
        plotted.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    if not isinstance(source, dict):
        raise TypeError(
            "plot_application_task_stream expects an application result dict"
        )
    graph_records = source.get("timing_graphs")
    if not graph_records:
        logger.info("plot_application_task_stream: no timing_graphs records; skipping.")
        return None

    prepared = []
    required = {"hostname", "start_unixtime", "T_image_cube_task"}
    for record in graph_records:
        tasks = record.get("timing_node_tasks")
        if tasks is None:
            tasks = record.get("timing_finalization")
        if not isinstance(tasks, pd.DataFrame) or tasks.empty:
            continue
        if not required.issubset(tasks.columns):
            logger.info(
                "plot_application_task_stream: graph "
                f"{record.get('stage', '<unnamed>')!r} lacks "
                f"{sorted(required - set(tasks.columns))}; skipping."
            )
            continue
        tasks = tasks.copy()
        for column in ("T_make_empty_image", "T_load", "T_write"):
            if column not in tasks:
                tasks[column] = 0.0
        stream, hosts, n_lanes = assign_task_stream_lanes(tasks)
        prepared.append((record, stream, hosts, n_lanes))

    if not prepared:
        return None

    heights = [max(2.2, 0.42 * n_lanes + 1.2) for _, _, _, n_lanes in prepared]
    fig, axes = plt.subplots(
        len(prepared),
        1,
        figsize=(16, sum(heights)),
        squeeze=False,
        gridspec_kw={"height_ratios": heights, "hspace": 0.55},
    )
    axes = axes[:, 0]

    for graph_index, (record, stream, _hosts, n_lanes) in enumerate(prepared, start=1):
        ax = axes[graph_index - 1]
        first_task = float(stream["start_unixtime"].min())
        compute_start = record.get("compute_start_unixtime")
        compute_end = record.get("compute_end_unixtime")
        offset = max(0.0, first_task - float(compute_start or first_task))
        stream = stream.copy()
        stream["start"] += offset
        stream["end"] += offset
        task_end = float(stream["end"].max())
        graph_duration = record.get("T_compute")
        if (
            graph_duration is None
            and compute_start is not None
            and compute_end is not None
        ):
            graph_duration = float(compute_end) - float(compute_start)
        graph_duration = max(float(graph_duration or task_end), task_end)

        if offset > 0:
            ax.axvspan(0, offset, color=_PRE_COLOR, alpha=0.18, lw=0)
        if graph_duration > task_end:
            ax.axvspan(task_end, graph_duration, color=_POST_COLOR, alpha=0.20, lw=0)

        for _, row in stream.iterrows():
            y = row["row"] - 0.42
            load_end = row["start"] + row["T_make_empty_image"] + row["T_load"]
            write_start = max(load_end, row["end"] - row["T_write"])
            for start, end, color in (
                (row["start"], load_end, _LOAD_COLOR),
                (load_end, write_start, _SCIENCE_COLOR),
                (write_start, row["end"], _WRITE_COLOR),
            ):
                if end > start:
                    ax.add_patch(
                        plt.Rectangle((start, y), end - start, 0.84, color=color, lw=0)
                    )

        stage = str(record.get("stage", f"graph {graph_index}"))
        stage_kind = record.get("stage_kind")
        if stage_kind == "imaging_cycle":
            post_label = "reduce + model update"
        elif stage_kind == "final" and record.get("includes_restoration", False):
            post_label = "reduce + restoration"
        elif stage_kind == "final":
            post_label = "reduce + finalization"
        else:
            post_label = "reduce / gather"
        if graph_duration - task_end > 0.04 * graph_duration:
            ax.text(
                0.5 * (task_end + graph_duration),
                max(n_lanes - 0.5, 0),
                post_label,
                ha="center",
                va="top",
                fontsize=8,
                color="#8a4a6d",
            )

        bounds = stream.groupby("host_idx")["row"].max().sort_index()
        for bound in bounds.values[:-1]:
            ax.axhline(bound + 0.5, color="#dddddd", lw=0.4)
        ax.set_yticks(range(n_lanes), [f"worker {i + 1}" for i in range(n_lanes)])
        ax.set_ylim(-0.6, n_lanes - 0.4)
        ax.set_xlim(0, graph_duration * 1.005 if graph_duration else 1)
        ax.set_title(
            f"Graph {graph_index}: {stage} — {len(stream)} tasks, "
            f"{graph_duration:.1f} s",
            loc="left",
            fontsize=10,
        )
        ax.set_xlabel("time since this graph's compute started (s)")
        ax.grid(axis="x", color="lightgray", alpha=0.4)

    axes[0].legend(
        handles=[
            Patch(color=_LOAD_COLOR, label="load"),
            Patch(color=_SCIENCE_COLOR, label="science"),
            Patch(color=_WRITE_COLOR, label="write"),
            Patch(color=_PRE_COLOR, alpha=0.3, label="before first map task"),
            Patch(color=_POST_COLOR, alpha=0.3, label="reduce / append / gather"),
        ],
        loc="upper right",
        fontsize=8,
        ncols=5,
    )
    fig.suptitle(title or "Continuum application task streams by graph", fontsize=14)
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"wrote {save_path}")
    return fig


def _write_task_stream_html(
    t,
    hosts,
    n_lanes,
    n_worker_slots,
    ev_t,
    running,
    pre_rel,
    post_end_rel,
    makespan,
    ideal,
    T_compute,
    pre_label,
    post_label,
    title,
    html_path,
    driver=None,
    add_time_labels=False,
):
    """Write a standalone interactive HTML task stream: the same panels as
    the matplotlib figure (including the driver strip when ``driver`` -- the
    :func:`_driver_timeline` result -- is given), drawn as inline SVG with a
    JavaScript tooltip that shows a bar's timing details on hover. Pure SVG +
    vanilla JS -- no extra dependencies, works offline. One <rect> per task
    segment, so the file grows with the task count (~a few MB for a 15k-task
    run)."""
    import html as _html

    # ---- geometry (pixels) ----
    left, top = 190, 44
    bottom = 166 if add_time_labels else 72  # room for the t_0..t_3 marks
    inner_w = 1500
    util_h, gap = 110, 16
    driver_h, dgap = (36, 14) if driver is not None else (0, 0)
    top_u = top + driver_h + dgap  # top of the utilization panel
    lane_px = max(3.0, min(14.0, 9000.0 / max(n_lanes, 1)))
    stream_h = lane_px * n_lanes
    width = left + inner_w + 20
    height = top_u + util_h + gap + stream_h + bottom

    x0 = min(pre_rel, 0.0) if pre_rel is not None else 0.0
    x1 = (
        post_end_rel
        if post_end_rel is not None
        else max(T_compute or 0.0, makespan, float(t["end"].max()))
    )
    app_total = None
    if driver is not None:
        d_segs, app_start_rel, app_end_rel, d_colors, d_setup = driver
        app_total = app_end_rel - app_start_rel
        x0 = min(x0, app_start_rel)
        x1 = max(x1, app_end_rel)
    x1 *= 1.005
    sx = inner_w / (x1 - x0)

    def X(sec):
        return left + (sec - x0) * sx

    def Y(row):  # stream panel: row 0 at the bottom, like the matplotlib figure
        return top_u + util_h + gap + stream_h - (row + 1) * lane_px

    out = [
        f'<!DOCTYPE html><html><head><meta charset="utf-8">'
        f"<title>{_html.escape(title or 'task stream')}</title>",
        """<style>
body { font-family: sans-serif; margin: 12px; }
rect[data-i]:hover { stroke: #000; stroke-width: 0.8px; }
#tt { position: fixed; display: none; background: #fffef5; border: 1px solid
      #888; border-radius: 3px; padding: 5px 8px; font-size: 18px;
      pointer-events: none; box-shadow: 2px 2px 5px rgba(0,0,0,0.25);
      white-space: pre; z-index: 10; }
.axis { font-size: 22px; fill: #333; }
.host { font-size: 18px; fill: #333; }
.note { font-size: 22px; fill: #555; }
.tm { font-weight: bold; pointer-events: none; }
.dt { font-weight: bold; pointer-events: none; fill: #fff;
      stroke: #555; stroke-width: 2.5px; paint-order: stroke; }
</style></head><body>""",
        f"<h3 style='margin:4px 0;font-size:30px'>{_html.escape(title or 'task stream')}</h3>",
        f"<div style='font-size:22px;color:#444;margin-bottom:6px'>"
        f"ideal {ideal:.0f} s | task window {makespan:.0f} s"
        + (f" | T_compute {T_compute:.0f} s" if T_compute else "")
        + (f" | application {app_total:.0f} s" if app_total is not None else "")
        + " &mdash; hover a bar for that task's timing</div>",
        f'<svg width="{width}" height="{height:.0f}" '
        f'xmlns="http://www.w3.org/2000/svg">',
    ]

    # ---- driver strip (application setup/finalize steps) ----
    if driver is not None:
        out.append(
            f'<text class="axis" x="{left - 8}" '
            f'y="{top + driver_h / 2 + 8:.0f}" text-anchor="end">driver</text>'
        )
        for lbl, s, e in d_segs:
            text = f"driver: {lbl} · {e - s:.1f} s"
            if lbl == _DRIVER_SETUP_LABEL:  # per-step breakdown on hover
                text += "".join(f"\n  {sl} · {dur:.1f} s" for sl, dur in d_setup)
            info = _html.escape(text).replace("\n", "&#10;")
            out.append(
                f'<rect x="{X(s):.1f}" y="{top}" '
                f'width="{max((e - s) * sx, 0.5):.1f}" height="{driver_h}" '
                f'fill="{d_colors[lbl]}" data-i="{info}"/>'
            )
            if (e - s) * sx > 13 * len(lbl) + 16:  # name the wide segments
                out.append(
                    f'<text class="note" x="{X((s + e) / 2):.1f}" '
                    f'y="{top + driver_h / 2 + 8:.0f}" text-anchor="middle">'
                    f"{_html.escape(lbl)}</text>"
                )

    # Pre/post shaded regions, spanning the utilization + stream panels.
    panels_y0, panels_y1 = top_u, top_u + util_h + gap + stream_h

    def _vspan(a, b, color, opacity):
        out.append(
            f'<rect x="{X(a):.1f}" y="{panels_y0}" '
            f'width="{(b - a) * sx:.1f}" height="{panels_y1 - panels_y0:.1f}" '
            f'fill="{color}" fill-opacity="{opacity}"/>'
        )

    if pre_rel is not None:
        _vspan(pre_rel, 0.0, _PRE_COLOR, 0.20)
        _vspan(makespan, post_end_rel, _POST_COLOR, 0.25)
    elif T_compute:
        _vspan(makespan, T_compute, _POST_COLOR, 0.25)

    # ---- utilization panel ----
    r_max = max(float(np.max(running)), float(n_worker_slots))

    def uy(v):
        return top_u + util_h - v / (1.08 * r_max) * util_h

    pts = [f"{X(ev_t[0]):.1f},{uy(0):.1f}"]
    for i in range(len(ev_t)):  # step-after curve
        y = f"{uy(running[i]):.1f}"
        pts.append(f"{X(ev_t[i]):.1f},{pts[-1].split(',')[1]}")
        pts.append(f"{X(ev_t[i]):.1f},{y}")
    out.append(
        f'<polyline points="{" ".join(pts)}" fill="none" '
        f'stroke="{_LOAD_COLOR}" stroke-width="1"/>'
    )
    out.append(
        f'<line x1="{left}" y1="{uy(n_worker_slots):.1f}" x2="{left + inner_w}" '
        f'y2="{uy(n_worker_slots):.1f}" stroke="#666" stroke-dasharray="5,4"/>'
    )
    out.append(
        f'<text class="note" x="{left + 4}" y="{uy(n_worker_slots) - 4:.1f}">'
        f"p = {n_worker_slots} worker slots</text>"
    )
    out.append(
        f'<text class="axis" x="{left - 8}" y="{top_u + util_h / 2:.0f}" '
        f'text-anchor="end">running<tspan x="{left - 8}" dy="24">tasks'
        f"</tspan></text>"
    )

    # ---- stream panel: one rect per segment, timing in data-i ----
    def _rect(s, e, row, color, info):
        if e <= s:
            return
        h = lane_px * 0.9
        info = _html.escape(info).replace("\n", "&#10;")
        out.append(
            f'<rect x="{X(s):.1f}" y="{Y(row) + lane_px * 0.05:.1f}" '
            f'width="{max((e - s) * sx, 0.5):.1f}" height="{h:.1f}" '
            f'fill="{color}" data-i="{info}"/>'
        )

    def _tau(r):  # Δτ_i duration mark centered on a task bar (map or reduce)
        fs = max(8.0, min(22.0, lane_px + 6.0))
        y = Y(r["row"]) + lane_px / 2 + fs / 3
        y -= 0.30 * lane_px * int(r.get("tau_level", 0))  # de-collision dodge
        out.append(
            f'<text class="dt" x="{X((r["start"] + r["end"]) / 2):.1f}" '
            f'y="{y:.1f}" '
            f'text-anchor="middle" font-size="{fs:.0f}">'
            f'Δτ<tspan dy="{fs / 4:.0f}" font-size="{0.75 * fs:.0f}">'
            f"{int(r['tau_index'])}</tspan></text>"
        )

    for _, r in t.iterrows():
        host = str(r["hostname"]).split(".")[0]
        task = r.get("task_id")
        task = "" if task is None or pd.isna(task) else f"task {int(task)} · "
        failed = ""
        if "task_failed_phase" in t.columns and pd.notna(r.get("task_failed_phase")):
            failed = f" — FAILED in {r['task_failed_phase']}"
        span = (
            f"{task}{host}{failed}\nwindow {r['start']:.1f} – {r['end']:.1f} s"
            f" (task total {r['end'] - r['start']:.1f} s)"
        )
        if r["kind"] == "reduce":
            _rect(
                r["start"],
                r["end"],
                r["row"],
                _POST_COLOR,
                f"reduce node · {r['end'] - r['start']:.1f} s\n{span}",
            )
            if add_time_labels:
                _tau(r)
            continue
        load_end = r["start"] + r["T_make_empty_image"] + r["T_load"]
        write_start = r["end"] - r["T_write"]
        _rect(
            r["start"],
            load_end,
            r["row"],
            _LOAD_COLOR,
            f"load · {load_end - r['start']:.1f} s\n{span}",
        )
        _rect(
            load_end,
            write_start,
            r["row"],
            _SCIENCE_COLOR,
            f"science · {write_start - load_end:.1f} s\n{span}",
        )
        _rect(
            write_start,
            r["end"],
            r["row"],
            _WRITE_COLOR,
            f"write · {r['end'] - write_start:.1f} s\n{span}",
        )
        if add_time_labels:
            _tau(r)

    # Host separators + sparse host labels (same sparsity as the PNG).
    bounds = t.groupby("host_idx")["row"].max().sort_index()
    for b in bounds.values[:-1]:
        y = Y(b + 0.5) + lane_px / 2
        out.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + inner_w}" '
            f'y2="{y:.1f}" stroke="#ddd" stroke-width="0.6"/>'
        )
    step = max(1, len(hosts) // 24)
    for hi in range(0, len(hosts), step):
        rows = t.loc[t["host_idx"] == hi, "row"]
        out.append(
            f'<text class="host" x="{left - 6}" '
            f'y="{Y(rows.mean()) + lane_px / 2 + 6:.1f}" '
            f'text-anchor="end">{_html.escape(hosts[hi].split(".")[0])}'
            f"</text>"
        )

    # X axis: ticks at a "nice" interval targeting ~12 of them.
    raw = (x1 - x0) / 12
    mag = 10 ** np.floor(np.log10(raw))
    tick = float(min((m for m in (1, 2, 5, 10) if m * mag >= raw), default=10) * mag)
    ax_y = panels_y1
    out.append(
        f'<line x1="{left}" y1="{ax_y:.1f}" x2="{left + inner_w}" '
        f'y2="{ax_y:.1f}" stroke="#333"/>'
    )
    v = np.ceil(x0 / tick) * tick
    while v <= x1:
        out.append(
            f'<line x1="{X(v):.1f}" y1="{ax_y:.1f}" x2="{X(v):.1f}" '
            f'y2="{ax_y + 5:.1f}" stroke="#333"/>'
        )
        out.append(
            f'<text class="axis" x="{X(v):.1f}" y="{ax_y + 28:.1f}" '
            f'text-anchor="middle">{v + 0.0:g}</text>'
        )
        v += tick
    if add_time_labels:  # bold t_0..t_3 efficiency-derivation marks
        marks = [(0.0, "1"), (makespan, "2")]
        if driver is not None:
            marks.append((app_start_rel, "0"))
        t3 = post_end_rel if post_end_rel is not None else (T_compute or None)
        if t3 is not None:
            marks.append((t3, "3"))
        marks.sort(key=lambda m: m[0])
        last_x = None  # nearly coincident marks (e.g. t_2/t_3) dodge to a 2nd row
        for x, sub in marks:
            dodged = last_x is not None and (X(x) - X(last_x)) < 44
            out.append(
                f'<text class="axis tm" x="{X(x):.1f}" '
                f'y="{ax_y + (104 if dodged else 66):.1f}" '
                f'text-anchor="middle" font-size="28" font-style="italic">t'
                f'<tspan dy="6" font-size="20">{sub}</tspan></text>'
            )
            last_x = None if dodged else x
    out.append(
        f'<text class="axis" x="{left + inner_w / 2:.0f}" '
        f'y="{ax_y + (150 if add_time_labels else 56):.1f}" '
        f'text-anchor="middle">time since first task start (s)</text>'
    )

    # Legend.
    lx = left
    entries = [
        ("load", _LOAD_COLOR),
        ("science", _SCIENCE_COLOR),
        ("write", _WRITE_COLOR),
        ("reduce node", _POST_COLOR),
        (pre_label, _PRE_COLOR),
        (post_label, _POST_COLOR),
    ]
    for label, color in entries:
        out.append(
            f'<rect x="{lx}" y="12" width="20" height="20" fill="{color}"'
            f' fill-opacity="0.8"/>'
        )
        out.append(
            f'<text class="axis" x="{lx + 26}" y="29">{_html.escape(label)}</text>'
        )
        lx += 26 + 12 * len(label) + 30

    out.append("</svg>")
    out.append("""<div id="tt"></div><script>
const tt = document.getElementById('tt');
document.querySelector('svg').addEventListener('mousemove', e => {
  const d = e.target.dataset && e.target.dataset.i;
  if (!d) { tt.style.display = 'none'; return; }
  tt.textContent = d;
  tt.style.display = 'block';
  tt.style.left = Math.min(e.clientX + 14, window.innerWidth - 320) + 'px';
  tt.style.top = (e.clientY + 14) + 'px';
});
document.querySelector('svg').addEventListener('mouseleave',
  () => { tt.style.display = 'none'; });
</script></body></html>""")

    with open(html_path, "w") as f:
        f.write("\n".join(out))
    logger.info(f"wrote {html_path}")
    return html_path


def _draw_bars(ax, start, end, rows, color, height=0.86):
    """Draw horizontal bars from ``start`` to ``end`` about the heights ``rows``, all in
    one color, as one artist: a run has tens of thousands of them."""
    from matplotlib.collections import PolyCollection

    start, end, rows = (np.asarray(v, dtype=float) for v in (start, end, rows))
    low, high = rows - 0.5 * height, rows + 0.5 * height
    corners = np.stack(
        [
            np.stack(corner, axis=-1)
            for corner in ((start, low), (end, low), (end, high), (start, high))
        ],
        axis=1,
    )
    ax.add_collection(
        PolyCollection(corners, facecolors=color, edgecolors="none", linewidths=0),
        autolim=False,
    )


def _draw_application_strip(ax, segments, colors, seconds_per_inch):
    """Draw the steps of the application as a strip, with their names where they fit, and
    give the entries of the legend: the steps that can be seen, in their order in time,
    with their durations."""
    from matplotlib.patches import Patch, Rectangle

    durations = {}
    for label, start, end in segments:
        ax.add_patch(
            Rectangle(
                (start, 0),
                end - start,
                1,
                facecolor=colors[label],
                edgecolor=INK,
                linewidth=0.4,
            )
        )
        durations[label] = durations.get(label, 0.0) + (end - start)
        if (end - start) / seconds_per_inch > 1.1 * text_width(label) + 0.06:
            ax.text(
                0.5 * (start + end),
                0.47,
                label,
                ha="center",
                va="center",
                fontsize=TEXT_SIZE,
            )
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0.5], ["application"])
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0)
    ax.spines[:].set_visible(False)
    return [
        Patch(
            facecolor=colors[label],
            edgecolor=INK,
            linewidth=0.4,
            label=f"{label} ({_seconds_text(seconds)})",
        )
        for label, seconds in durations.items()
        if seconds >= 0.05
    ]


def _seconds_text(seconds):
    """A duration with the digits that matter."""
    return f"{seconds:.0f} s" if seconds >= 100 else f"{number_text(seconds, 3)} s"


def _draw_task_lanes(ax, tasks, n_lanes, height):
    """Draw the tasks of a task stream (from :func:`assign_task_stream_lanes`) in their
    lanes, with the number of the host in the order of the names. ``height`` inches is the
    room for the numbers."""
    mapped = tasks[tasks["kind"] == "map"]
    load_end = mapped["start"] + mapped["T_make_empty_image"] + mapped["T_load"]
    write_start = mapped["end"] - mapped["T_write"]
    rows = mapped["row"]
    _draw_bars(ax, mapped["start"], load_end, rows, _LOAD_COLOR)
    _draw_bars(ax, load_end, np.maximum(write_start, load_end), rows, _SCIENCE_COLOR)
    _draw_bars(ax, write_start, mapped["end"], rows, _WRITE_COLOR)
    reduced = tasks[tasks["kind"] == "reduce"]
    if len(reduced):
        _draw_bars(ax, reduced["start"], reduced["end"], reduced["row"], _POST_COLOR)
    last_rows = tasks.groupby("host_idx")["row"].max().sort_index()
    for row in last_rows.values[:-1]:
        ax.axhline(row + 0.5, color=GRID["color"], lw=0.4)
    step = int(np.ceil(len(last_rows) / max(1, height // 0.17)))
    shown = range(0, len(last_rows), step)
    ax.set_yticks(
        [tasks.loc[tasks["host_idx"] == index, "row"].mean() for index in shown],
        [f"host {index + 1}" for index in shown],
    )
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, n_lanes - 0.4)


def _add_time_marks(ax, marks, span):
    """Write the names of times (``{name: time}``) in bold below the x axis; names that
    are closer than a name is wide go to a second row."""
    import matplotlib.transforms as mtransforms

    transform = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    last = None
    ax.xaxis.labelpad = 14  # below the names
    for name, time in sorted(marks.items(), key=lambda mark: mark[1]):
        lower = last is not None and time - last < 0.04 * span
        ax.annotate(
            rf"$\mathbf{{{name}}}$",
            (time, 0.0),
            xycoords=transform,
            xytext=(0, -25 if lower else -14),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=TITLE_SIZE,
        )
        if lower:
            ax.xaxis.labelpad = 25
        last = None if lower else time


def _add_duration_labels(ax, tasks, span):
    """Write the name of its duration on each task of a task stream; a name that would
    touch the one before it in the lane moves up or down. ``tasks`` gets the column
    ``tau_level`` with the move (-1, 0 or 1)."""
    import matplotlib.patheffects as path_effects

    stroke = [path_effects.withStroke(linewidth=1.5, foreground=INK)]
    tasks["tau_level"] = 0
    last_in_lane = {}  # row -> (centre, level) of the name before
    for index, task in tasks.sort_values(["row", "start"]).iterrows():
        centre = 0.5 * (task["start"] + task["end"])
        before = last_in_lane.get(task["row"])
        level = 0
        if before is not None and centre - before[0] < 0.045 * span:
            level = 1 if before[1] != 1 else -1
        last_in_lane[task["row"]] = (centre, level)
        tasks.at[index, "tau_level"] = level
        ax.text(
            centre,
            task["row"] + 0.30 * level,
            rf"$\mathbf{{\Delta\tau_{{{int(task['tau_index'])}}}}}$",
            ha="center",
            va="center",
            fontsize=TITLE_SIZE,
            color="white",
            path_effects=stroke,
        )


def _model_updates_of_graphs(source, t0_abs):
    """The start and the end of the model update of each graph in ``timing_graphs`` of a
    return dict, in seconds after ``t0_abs``. It is the last task of its graph."""
    if not isinstance(source, dict):
        return []
    model_updates = []
    for graph in source.get("timing_graphs") or []:
        frame = graph.get("timing_model_update")
        end = graph.get("compute_end_unixtime")
        if frame is not None and end is not None:
            end = end - t0_abs
            duration = float(frame["T_model_update_node_task"].sum())
            model_updates.append((end - duration, end))
    return model_updates


@in_report_style
def plot_task_stream(
    source,
    compute_resources=None,
    timing_phases=None,
    anchor_source=None,
    add_time_labels=False,
    title=None,
    save_path=None,
    html_path=None,
    task_columns=None,
):
    """Dask-dashboard-style task stream: per-worker-process timeline of a run.

    Reconstructs one lane per worker slot from the per-task wall-clock anchor
    ``start_unixtime`` and the ``T_*`` phase durations, draws each task as
    load (blue) / science (green) / write (orange) segments -- white gaps are
    worker slots with nothing to do -- with a running-task utilization panel
    on top, and logs the efficiency decomposition (the performance measures
    of :func:`performance_measures`: ideal time, ramp-up, straggler tail,
    pre/post-map regions, parallel efficiencies). Works for both compute
    backends.

    Given the application's step list (``timing_phases``), a thin strip of the
    application is added above the utilization panel: one light-red setup
    segment covering everything before the compute call (the steps of
    ``timing_phases`` before ``T_compute_dask_graph`` -- broken down per step
    in the logged summary and in the HTML tooltip), the compute window, and
    the finalize steps after it, placed on the same wall clock, so the plot
    accounts for the ENTIRE time the distributed application was running, not
    just the task window. The legend gives the duration of each of its steps
    that takes at least 0.05 s.

    Parameters
    ----------
    source : dict or pandas.DataFrame
        The application return dict, or its ``timing_node_tasks`` frame.
        Needs the ``start_unixtime`` column of every task (recorded by the
        node task with or without resource monitoring);
        cross-node placement relies on NTP-synced node clocks. From the full
        return dict the reduce-node rows (``timing_reduce_nodes``, drawn on
        the worker lane they ran on), the compute-window anchors and the
        driver steps (``timing_distributed_application``) and the worker
        slots (``compute_resources``) are taken, and of a run of several
        graphs the model update that ends each of them (``timing_graphs``). A
        bare frame has no reduce rows and no anchors.
    compute_resources : dict, optional
        Replaces the recorded ``return_dict["compute_resources"]``, e.g.
        ``{"n_worker_slots": 112}`` for a run that recorded none. p is its
        ``n_worker_slots``; without one it is reconstructed by packing the
        map tasks into lanes.
    timing_phases : list of tuple, optional
        The phase layout of the driver timing, the application's
        ``DISTRIBUTED_APPLICATION_TIMING_PHASES``: its steps before
        ``T_compute_dask_graph`` make up the setup segment and its per-step
        breakdown, those after it the finalize segments; it also gives t0 of
        a run that did not record ``application_start_unixtime``. ``None``
        (default): no driver strip.
    anchor_source : str, optional
        Provenance note for the compute anchors, echoed in the log.
    add_time_labels : bool, optional
        Annotate the timeline with the bold time marks used when deriving the
        efficiencies: below the x-axis ``t_0`` (start of the driver setup;
        needs the driver strip), ``t_1`` (first task start, x = 0), ``t_2``
        (end of the mapping stage) and ``t_3`` (end of the reduce / post-map
        region), plus each task's duration label ``Δτ_i`` centered on its bar
        -- map AND measured reduce tasks alike (map tasks keep their recorded
        task number, reduce tasks are numbered on in start order), matching
        the paper's ``W = Σ Δτ_i``. Meant for small pedagogical runs (e.g.
        the tutorial notebook) -- with thousands of tasks the per-task labels
        overlap. Applied to the interactive HTML twin as well. Default False.
    title : str, optional
        The title (e.g. a run name); "Task stream" by default.
    save_path : str, optional
        If set, save the figure there (PNG) and log the path.
    html_path : str, optional
        If set, also write a standalone INTERACTIVE version there: the same
        two panels as inline SVG with a hover tooltip giving each bar's
        timing (segment duration, task id, host, task window, total task
        time). Pure SVG + vanilla JavaScript -- no extra dependencies, works
        offline; one SVG element per task segment, so the file grows with the
        task count (~a few MB for a 15k-task run).
    task_columns : dict, optional
        The node task timing columns drawn, for node tasks other than the
        imager's: ``"task"`` (the task's total time), ``"load"`` (the columns
        summed into the load segment) and ``"write"`` (the write segment;
        ``None`` for none), e.g. ``{"task": "T_simulate_task", "load": [],
        "write": "T_write"}``. Missing keys keep the imager's columns
        (:data:`IMAGING_TASK_STREAM_COLUMNS`); ``None`` (default) draws the
        imager's.

    Returns
    -------
    matplotlib.figure.Figure or None
        The figure, or None when ``start_unixtime`` is absent (run recorded
        before the anchor existed) or missing for some tasks.
    """
    from matplotlib.patches import Patch

    tasks = _as_timing_frame(source)
    if "start_unixtime" not in tasks.columns or tasks["start_unixtime"].isna().all():
        logger.info(
            "plot_task_stream: no start_unixtime column (run recorded before "
            "the wall-clock anchor was added); cannot place tasks on the run "
            "timeline -- skipping."
        )
        return None
    n_missing = int(tasks["start_unixtime"].isna().sum())
    if n_missing:
        logger.warning(
            f"plot_task_stream: {n_missing} of {len(tasks)} tasks have no "
            "start_unixtime and cannot be placed on the run's wall clock; skipping."
        )
        return None
    measures = performance_measures(
        source,
        compute_resources,
        timing_phases=timing_phases,
        task_columns=task_columns,
    )
    if task_columns is not None:
        tasks = _with_imaging_task_columns(tasks, task_columns)
    reduce_frame = compute_start = compute_end = driver_timing = None
    if isinstance(source, dict):
        records = source.get("timing_reduce_nodes")
        if records is not None and len(records):
            reduce_frame = pd.DataFrame(records)
        timing = source.get("timing_distributed_application") or {}
        if timing.get("compute_start_unixtime") is not None:
            compute_start = float(timing["compute_start_unixtime"])
            compute_end = float(timing["compute_end_unixtime"])
            anchor_source = anchor_source or "measured"
        driver_timing = timing or None
    T_compute = measures["T_compute_dask_graph"]
    T_compute = None if np.isnan(T_compute) else T_compute

    pre_label = "pre-map: worker imports + graph submit"
    post_label = "post-map: reduce residue + gather/save"
    # Fold measured reduce nodes (when recorded) into the lane assignment: they
    # run on the same worker processes (dask) / the manager (MPI), one at a
    # time, so they share the per-host lane pool with the map tasks.
    tasks = tasks.copy()
    tasks["kind"] = "map"
    if reduce_frame is not None and len(reduce_frame):
        red_rows = pd.DataFrame(
            {
                "hostname": reduce_frame["hostname"],
                "start_unixtime": reduce_frame["start_unixtime"],
                "T_image_cube_task": (
                    reduce_frame["end_unixtime"] - reduce_frame["start_unixtime"]
                ),
                "T_make_empty_image": 0.0,
                "T_load": 0.0,
                "T_write": 0.0,
                "kind": "reduce",
            }
        )
        # Carry the recorded execution identity through, so each reduce lands on
        # the worker lane it actually ran on -- including a dedicated lane for
        # the MPI manager, which runs no map tasks.
        for col in ("process_pid", "thread_native_id", "worker_name"):
            if col in reduce_frame.columns:
                red_rows[col] = reduce_frame[col].values
        tasks = pd.concat([tasks, red_rows], ignore_index=True)
    t, hosts, n_lanes = assign_task_stream_lanes(tasks)
    # Δτ index over ALL tasks in START order: map tasks numbered as they
    # started, then the reduce tasks numbered on, also in start order. Used by
    # the add_time_labels marks and consistent with the paper's W = Σ Δτ_i,
    # which includes the reduce tasks. The index is a label, not a channel id:
    # the scheduler does not dispatch tasks in task_id order, so numbering by
    # task_id put Δτ_0 wherever channel 0 happened to run (e.g. in the second
    # wave) instead of on the first task started.
    m = t["kind"] == "map"
    map_order = t.loc[m].sort_values("start_unixtime", kind="stable").index
    t.loc[map_order, "tau_index"] = np.arange(len(map_order))
    nxt = len(map_order)
    red_order = t.loc[~m].sort_values("start_unixtime", kind="stable").index
    t.loc[red_order, "tau_index"] = np.arange(nxt, nxt + len(red_order))
    t["tau_index"] = t["tau_index"].astype(int)
    tm = t[t["kind"] == "map"]
    tr = t[t["kind"] == "reduce"]
    makespan = tm["end"].max()
    # The parallelism p of the paper's Performance Measures section: the
    # recorded worker slots, else a MAP-ONLY packing pass (in the combined
    # packing, reduce nodes borrow idle map lanes and bump map tasks into
    # overflow lanes, so combined lane counts overstate the workers). The
    # ideal time T_ideal = W / p, with W = Σ Δτ_i over ALL tasks (map +
    # measured reduce).
    n_worker_slots = measures["n_worker_slots"]
    ideal = measures["ideal_time"]

    # Utilization curve from start/end events (map tasks only; reduce gets its
    # own curve below when recorded).
    ev_t, running = _running_task_count(tm["start"].values, tm["end"].values)

    t0_abs = tasks["start_unixtime"].min()
    pre_rel = post_end_rel = None
    if compute_start is not None:
        pre_rel = compute_start - t0_abs  # negative seconds
        post_end_rel = compute_end - t0_abs
    driver = _driver_timeline(
        driver_timing, compute_start, compute_end, t0_abs, timing_phases
    )
    # t_3 of the efficiency derivation: end of the reduce / post-map region
    # (falls back to T_compute when the absolute anchors are missing).
    t3_rel = post_end_rel if post_end_rel is not None else (T_compute or None)
    if driver_timing and driver is None:
        if timing_phases is None:
            logger.info(
                "plot_task_stream: no timing_phases given; the driver strip is "
                "left out."
            )
        elif compute_start is None:
            logger.info(
                "plot_task_stream: driver timings given but no absolute compute "
                "anchors; cannot place the driver strip on the run timeline."
            )
    if title:
        logger.info(f"run: {title}")
    provenance = (
        "lane packing" if measures["n_worker_slots_reconstructed"] else "recorded"
    )
    logger.info(
        f"  parallelism p              : {n_worker_slots} worker slots "
        f"({provenance}; {_hosts_text(len(hosts))}, {n_lanes} reconstructed lanes)"
    )
    logger.info(
        f"  T_ideal = W / p            : {ideal:8.1f} s "
        f"(W = Σ Δτ_i = {measures['work']:.1f} s over {measures['n_map_tasks']} "
        f"map + {measures['n_reduce_tasks']} reduce tasks)"
    )
    task_window = measures["task_window"]
    logger.info(
        f"  task-window makespan       : {task_window:8.1f} s "
        f"(+{task_window - measures['work_map'] / n_worker_slots:.1f} s "
        f"ramp/gaps/tail, {100 * measures['map_busy_fraction']:.1f}% busy "
        "inside window)"
    )
    if T_compute:
        if pre_rel is not None:
            logger.info(
                f"  T_compute (map+reduce)     : {T_compute:8.1f} s = "
                f"{measures['pre_map']:.1f} s PRE first task ({pre_label}) + "
                f"{task_window:.1f} s task window + "
                f"{measures['post_map']:.1f} s POST ({post_label})"
                + (f"   [anchors: {anchor_source}]" if anchor_source else "")
            )
        else:
            logger.info(
                f"  T_compute (map+reduce)     : {T_compute:8.1f} s "
                f"(+{measures['post_map']:.1f} s outside the task window)"
            )
    if driver is not None:
        d_segs, app_start_rel, app_end_rel, d_colors, d_setup = driver
        app_total = app_end_rel - app_start_rel
        setup = pre_rel - app_start_rel
        finalize = app_end_rel - post_end_rel
        compute_span = post_end_rel - pre_rel
        logger.info(
            f"  application total          : {app_total:8.1f} s = "
            f"{setup:.1f} s driver setup + {compute_span:.1f} s compute + "
            f"{finalize:.1f} s finalize (entire distributed application call)"
        )
        steps = " | ".join(
            [f"{lbl} {dur:.1f}" for lbl, dur in d_setup if dur >= 0.1]
            + [
                f"{lbl} {e - s:.1f}"
                for lbl, s, e in d_segs
                if lbl not in (_DRIVER_SETUP_LABEL, _DRIVER_COMPUTE_LABEL)
                and e - s >= 0.1
            ]
        )
        if steps:
            logger.info(f"  driver steps (s)           : {steps}")
    # The two absolute parallel efficiencies of the paper's Performance
    # Measures section, in the t_0..t_3 / Δτ_i notation of add_time_labels:
    # T_ideal = W / p over the map-reduce window (t_1 = first task start = 0
    # .. t_3 = end of reduce) resp. the end-to-end window (t_0 = application
    # start .. t_3). W includes the reduce tasks.
    if np.isfinite(measures["parallel_efficiency_map_reduce"]):
        logger.info(
            f"  E map-reduce               : "
            f"{100 * measures['parallel_efficiency_map_reduce']:8.1f} %   "
            "[= (W / p) / (t_3 - t_1)]"
        )
    if np.isfinite(measures["parallel_efficiency_end_to_end"]):
        logger.info(
            f"  E end-to-end               : "
            f"{100 * measures['parallel_efficiency_end_to_end']:8.1f} % "
            f"  [= (W / p) / (t_3 - t_0)]"
        )
    # Ramp and tail: time to reach 95% of the worker slots / time the last 5%
    # of tasks spend after the 95th-percentile end.
    logger.info(
        f"  ramp to 95% busy           : {measures['time_to_95_percent_busy']:8.1f} s"
    )
    logger.info(
        f"  straggler tail (p95->last) : "
        f"{task_window - measures['p95_task_end']:8.1f} s"
    )
    if len(tr):
        busy_r = tr["T_image_cube_task"].sum()
        inside = np.clip(np.minimum(tr["end"], makespan) - tr["start"], 0, None)
        overlap = float(inside.sum() / busy_r) if busy_r else 0.0
        logger.info(
            f"  reduce nodes (measured)    : {len(tr)} calls, {busy_r:8.1f} s "
            f"busy, window {tr['start'].min():.1f}-{tr['end'].max():.1f} s, "
            f"{100 * overlap:.0f}% of reduce busy inside the map window"
        )

    # ---------------- figure ---------------------------------------------- #
    left = pre_rel if pre_rel is not None else 0.0
    right = (
        post_end_rel
        if post_end_rel is not None
        else max(T_compute or 0, makespan, t["end"].max())
    )
    if driver is not None:
        left = min(left, app_start_rel)
        right = max(right, app_end_rel)
    span = right - left
    lanes_height = float(np.clip(0.12 * n_lanes + 0.5, 0.9, 4.0))
    heights = [0.9, lanes_height] if driver is None else [0.24, 0.9, lanes_height]
    figure, axes = page_figure(
        sum(heights) + 0.45, len(heights), 1, sharex=True, height_ratios=heights
    )
    ax_u, ax = axes[-2, 0], axes[-1, 0]
    ax.set_xlim(left - 0.01 * span, right + 0.01 * span)

    ax_u.fill_between(ev_t, running, step="post", color=_LOAD_COLOR, alpha=0.25, lw=0)
    ax_u.plot(
        ev_t,
        running,
        drawstyle="steps-post",
        color=_LOAD_COLOR,
        lw=1,
        label="running tasks",
    )
    if len(tr):
        reduce_t, reducing = _running_task_count(tr["start"].values, tr["end"].values)
        ax_u.plot(
            reduce_t,
            reducing,
            drawstyle="steps-post",
            color=_POST_COLOR,
            lw=1.2,
            ls=(0, (3, 1)),
            label="running reductions",
        )
    ax_u.axhline(
        n_worker_slots,
        color=MUTED,
        ls="--",
        lw=1,
        label=count_text(n_worker_slots, "worker slots"),
    )
    ax_u.set_ylim(0.0, 1.1 * max(n_worker_slots, float(running.max())))
    ax_u.set_ylabel("Running\ntasks")
    _count_ticks(ax_u.yaxis, 4)
    ax_u.grid(True, **GRID)
    ax_u.set_axisbelow(True)

    _draw_task_lanes(ax, t, n_lanes, lanes_height)
    ax.set_xlabel(_WALL_CLOCK_LABEL)
    ax.set_ylabel(f"{count_text(n_lanes, 'lanes')} by host")
    handles = [
        Patch(color=_LOAD_COLOR, label="loading"),
        Patch(color=_SCIENCE_COLOR, label="processing"),
        Patch(color=_WRITE_COLOR, label="writing"),
    ]
    if len(tr):
        handles.append(Patch(color=_POST_COLOR, label="reduction (joins the results)"))
    # The time of the computation outside of the tasks: before the first one only with
    # the anchors of the computation.
    outside = []
    if pre_rel is not None:
        outside = [
            (pre_rel, 0.0, _PRE_COLOR, "before the first task"),
            (makespan, post_end_rel, _POST_COLOR, "after the last task"),
        ]
    elif T_compute:
        outside = [(makespan, T_compute, _POST_COLOR, "after the last task")]
    for start, end, color, label in outside:
        for panel in (ax_u, ax):
            panel.axvspan(start, end, color=color, alpha=0.2, lw=0)
        handles.append(
            Patch(
                color=color, alpha=0.3, label=f"{label} ({_seconds_text(end - start)})"
            )
        )
    model_updates = _model_updates_of_graphs(source, t0_abs)
    if model_updates:
        style = {"facecolor": "none", "edgecolor": MUTED, "hatch": "////", "lw": 0}
        for start, end in model_updates:
            for panel in (ax_u, ax):
                panel.axvspan(start, end, **style)
        total = sum(end - start for start, end in model_updates)
        handles.append(Patch(**style, label=f"model updates ({_seconds_text(total)})"))
    handles += _legend_handles(ax_u)
    if driver is not None:
        handles += _draw_application_strip(
            axes[0, 0], d_segs, d_colors, span / (FIGURE_WIDTH - 1.0)
        )
    if add_time_labels:
        # Bold marks of the derivation of the efficiencies: t_0..t_3 under the x axis and
        # each task's duration on its bar.
        marks = {"t_1": 0.0, "t_2": makespan}
        if driver is not None:
            marks["t_0"] = app_start_rel
        if t3_rel is not None:
            marks["t_3"] = t3_rel
        _add_time_marks(ax, marks, span)
        _add_duration_labels(ax, t, span)

    times = [
        f"ideal time {_seconds_text(ideal)}",
        f"first to last task {_seconds_text(makespan)}",
    ]
    if T_compute:
        times.append(f"computation {_seconds_text(T_compute)}")
    if driver is not None:
        times.append(f"application {_seconds_text(app_total)}")
    # A number stays on one line with its unit.
    times = ["\N{NO-BREAK SPACE}".join(text.rsplit(" ", 1)) for text in times]
    counts = count_text(len(tm), "tasks")
    if len(tr):
        counts += f" and {count_text(len(tr), 'reductions')}"
    finish_figure(
        figure,
        title or "Task stream",
        f"{counts} on {count_text(n_worker_slots, 'worker slots')} of "
        f"{_hosts_text(len(hosts))}: {', '.join(times)}",
        "Each bar is a task in the lane of the worker slot that ran it; a slot without a "
        "task is white. "
        + (
            "A model update is one task, which runs when those of its imaging cycle have "
            "ended. "
            if model_updates
            else ""
        )
        + "The ideal time is the summed time of the tasks divided by the number of worker "
        "slots.",
        handles,
    )
    _save_figures({"figure": figure}, save_path)
    if html_path is not None:
        _write_task_stream_html(
            t,
            hosts,
            n_lanes,
            n_worker_slots,
            ev_t,
            running,
            pre_rel,
            post_end_rel,
            makespan,
            ideal,
            T_compute,
            pre_label,
            post_label,
            title,
            html_path,
            driver=driver,
            add_time_labels=add_time_labels,
        )
    return figure


_SCALING_TITLES = {
    "total_time": "Total Time",
    "speedup": "Speedup: absolute (work-based)",
    "speedup_relative": "Speedup: relative (baseline-normalized)",
    "parallel_efficiency": "Parallel efficiency: absolute (work-based)",
    "parallel_efficiency_relative": (
        "Parallel efficiency: relative (baseline-normalized)"
    ),
    "throughput": "Delivered Throughput and Allocation Cost",
}
_TIME_UNIT_SECONDS = {"hours": 3600.0, "minutes": 60.0, "seconds": 1.0}


def _aligned_with_runs(values, n_runs, name):
    """``values`` as a list with one entry per run; refuses a dict or another
    length."""
    if isinstance(values, (dict, str)) or len(values) != n_runs:
        raise ValueError(
            f"{name} must be a sequence with one entry per run ({n_runs})."
        )
    return list(values)


def _runs_and_resources(source, compute_resources, caller):
    """The runs of a multi-run figure, each one's compute resources
    (:func:`_compute_resources`) and the per-run overrides passed on to
    :func:`performance_measures`."""
    if isinstance(source, (dict, pd.DataFrame)):
        raise ValueError(
            f"{caller}: source must be a sequence of return dicts, one per run."
        )
    runs = list(source)
    if not runs:
        raise ValueError(f"{caller}: source holds no run.")
    overrides = (
        None
        if compute_resources is None
        else _aligned_with_runs(compute_resources, len(runs), "compute_resources")
    )
    resources = [
        _compute_resources(run, None if overrides is None else overrides[i])
        for i, run in enumerate(runs)
    ]
    return runs, resources, overrides


def _scale_point_label(n_hosts, n_worker_slots):
    """A bar label: the hosts over the worker slots p (the hosts alone when
    p is not known)."""
    if n_worker_slots is None or not np.isfinite(n_worker_slots):
        return str(n_hosts)
    return f"{n_hosts}\n{int(n_worker_slots)}"


def plot_scaling(
    source,
    quantity,
    x=None,
    compute_resources=None,
    sweep_labels=None,
    scaling="strong",
    total_time=None,
    time_unit="hours",
    x_label="Number of Nodes",
    x_tick_labels="n_worker_slots",
    reference_points=None,
    timing_phases=None,
    task_columns=None,
    fixed_non_io_compute=None,
    notes=None,
    title=None,
    save_path=None,
):
    """Plot one scaling quantity of several runs of a distributed application.

    The quantities are the total time, the speedups and parallel efficiencies
    of the RADPS benchmarking memo (:func:`performance_measures`) over the map
    reduce window (t3 - t1) and the end to end window (t3 - t0), absolute or
    relative to a baseline run, and the throughput with the cost in
    node-hours. Runs with equal ``sweep_labels`` form a sweep, drawn as one
    line (one line per window for the speedups and efficiencies) in input
    order; the relative measures are relative to the sweep's baseline. One
    sweep is coloured by window, several sweeps by sweep.

    Parameters
    ----------
    source : sequence of dict
        The return dicts of the runs (``"timing_node_tasks"``,
        ``"timing_distributed_application"``, ``"timing_reduce_nodes"`` and
        ``"compute_resources"``), in plotting order.
    quantity : str
        ``"total_time"``, ``"speedup"``, ``"speedup_relative"``,
        ``"parallel_efficiency"``, ``"parallel_efficiency_relative"`` or
        ``"throughput"`` (channels per second of ``total_time``, the sum of
        the node tasks' ``n_channels``, over the cost ``n_hosts *
        total_time`` in node-hours).
    x : sequence, optional
        The x value of every run, e.g. the number of channels of a weak
        scaling; default the hosts ``n_hosts`` of each run's compute
        resources.
    compute_resources : sequence of dict, optional
        One entry per run replacing its recorded
        ``return_dict["compute_resources"]``; None entries keep the recorded
        ones (see :func:`performance_measures`).
    sweep_labels : sequence of str, optional
        The sweep of every run; default one sweep labelled ``"measured"``.
    scaling : str, optional
        ``"strong"`` (default) or ``"weak"``: the baseline of the relative
        measures (see :func:`performance_measures`). Weak scaling also starts
        the total-time axis at 0 and fits the speedup axis to the data.
    total_time : sequence of float, optional
        The wall clock of every run in seconds, e.g. a benchmark harness's;
        default each run's ``T_total``.
    time_unit : str, optional
        ``"hours"`` (default), ``"minutes"`` or ``"seconds"``, for the total
        time.
    x_label : str, optional
        The x axis label.
    x_tick_labels : str, optional
        ``"n_worker_slots"`` (default): ticks at the x values with the worker
        slots p of the runs there below them; ``"values"``: ticks at the x
        values.
    reference_points : list of dict, optional
        Reference measurements drawn on the total-time figure, each
        ``{"label": str, "x": sequence, "total_time": sequence}`` (seconds),
        e.g. ``[{"label": "CASA Memo 13", "x": [72], "total_time": [11194]}]``.
    timing_phases : list of tuple, optional
        The application's ``DISTRIBUTED_APPLICATION_TIMING_PHASES``, to
        rebuild t0 of runs that did not record ``application_start_unixtime``.
    task_columns : dict, optional
        The node task timing columns, as for :func:`plot_task_stream`.
    fixed_non_io_compute : float, optional
        Seconds of non-I/O compute per map task (see
        :func:`performance_measures`); the total-time figure is shortened by
        the same ``fixed_compute_shift`` as the windows. The throughput is
        always that of the measured total time.
    notes : str or sequence of str, optional
        Notes written along the bottom of the figure.
    title : str, optional
        The figure title; default a title naming the quantity.
    save_path : str, optional
        If set, the figure is saved there (PNG, dpi 150, tight bounding box)
        and the path logged; the field ``{figure}`` in it is replaced by
        ``quantity``.

    Returns
    -------
    matplotlib.figure.Figure or None
        The figure, or None (with a logged note) when no run has the
        quantity: a speedup or efficiency needs a finite map reduce window
        (the tasks' ``start_unixtime`` and the ``compute_end_unixtime``
        anchor), the throughput the ``n_channels`` column.

    Raises
    ------
    ValueError
        For an unknown ``quantity``, ``scaling``, ``time_unit`` or
        ``x_tick_labels``, a ``source`` that is not a sequence of runs, a
        per-run argument without one entry per run, or a run without a
        recorded ``n_hosts`` when ``x`` is not given or for the throughput.
    """
    if quantity not in _SCALING_TITLES:
        raise ValueError(
            f"quantity must be one of {list(_SCALING_TITLES)}; got {quantity!r}."
        )
    if time_unit not in _TIME_UNIT_SECONDS:
        raise ValueError(
            f"time_unit must be one of {list(_TIME_UNIT_SECONDS)}; got {time_unit!r}."
        )
    if x_tick_labels not in ("n_worker_slots", "values"):
        raise ValueError(
            "x_tick_labels must be 'n_worker_slots' or 'values'; got "
            f"{x_tick_labels!r}."
        )
    runs, resources, overrides = _runs_and_resources(
        source, compute_resources, "plot_scaling"
    )
    n_runs = len(runs)
    n_hosts = [_n_hosts(r) for r in resources]
    if None in n_hosts and quantity == "throughput":
        raise ValueError(
            "plot_scaling: the node-hours need the n_hosts of every run's "
            "compute resources; pass compute_resources."
        )
    if None in n_hosts and x is None:
        raise ValueError(
            "plot_scaling: x defaults to the n_hosts of every run's compute "
            "resources, which not every run records; pass x or compute_resources."
        )
    x_values = n_hosts if x is None else _aligned_with_runs(x, n_runs, "x")
    x_plot = np.asarray(x_values, dtype=float)
    sweep_labels = (
        ["measured"] * n_runs
        if sweep_labels is None
        else _aligned_with_runs(sweep_labels, n_runs, "sweep_labels")
    )
    sweeps = {}
    for i, label in enumerate(sweep_labels):
        sweeps.setdefault(label, []).append(i)
    frames = []
    for index in sweeps.values():
        measures = performance_measures(
            [runs[i] for i in index],
            None if overrides is None else [overrides[i] for i in index],
            scaling=scaling,
            timing_phases=timing_phases,
            task_columns=task_columns,
            fixed_non_io_compute=fixed_non_io_compute,
        )
        measures.index = index
        frames.append(measures)
    measures = pd.concat(frames).sort_index()
    p = measures["n_worker_slots"].to_numpy(dtype=float)
    seconds = (
        measures["T_total"].to_numpy(dtype=float)
        if total_time is None
        else np.asarray(
            _aligned_with_runs(total_time, n_runs, "total_time"), dtype=float
        )
    )

    if quantity == "throughput":
        n_channels = np.full(n_runs, np.nan)
        for i, run in enumerate(runs):
            tasks = _as_timing_frame(run)
            if "n_channels" in tasks.columns:
                n_channels[i] = float(tasks["n_channels"].sum())
        throughput = n_channels / seconds
        node_hours = np.asarray(n_hosts, dtype=float) * seconds / 3600
        drawn = np.isfinite(throughput) & np.isfinite(node_hours) & np.isfinite(x_plot)
        if not drawn.any():
            logger.info(
                "plot_scaling: no run has the n_channels column and a finite "
                "total time; no throughput figure."
            )
            return None
        figure, (ax_throughput, ax_cost) = _performance_figure(
            (9, 10), 2, 1, sharex=True, gridspec_kw={"hspace": 0.06}
        )
        for sweep, index in sweeps.items():
            index = [i for i in index if drawn[i]]
            if not index:
                continue
            if len(sweeps) == 1:
                ax_throughput.plot(x_plot[index], throughput[index], marker="o")
                ax_cost.plot(
                    x_plot[index], node_hours[index], marker="o", color="tab:orange"
                )
            else:
                (line,) = ax_throughput.plot(
                    x_plot[index], throughput[index], marker="o", label=sweep
                )
                ax_cost.plot(
                    x_plot[index],
                    node_hours[index],
                    marker="o",
                    color=line.get_color(),
                    label=sweep,
                )
        ax_throughput.set_ylabel("Throughput (channels / s)")
        ax_throughput.set_ylim(bottom=0)
        ax_throughput.set_title(title or _SCALING_TITLES[quantity])
        if len(sweeps) > 1:
            ax_throughput.legend()
        ax_cost.set_ylabel("Cost of the run (node-hours)")
        ax_cost.set_ylim(bottom=0)
        for ax in (ax_throughput, ax_cost):
            ax.grid(True, color="lightgray")
        ax = ax_cost
    elif quantity == "total_time":
        shift = (
            measures["fixed_compute_shift"].to_numpy(dtype=float)
            if fixed_non_io_compute is not None
            else 0.0
        )
        y = (seconds - shift) / _TIME_UNIT_SECONDS[time_unit]
        drawn = np.isfinite(y) & np.isfinite(x_plot)
        if not drawn.any():
            logger.info("plot_scaling: no run has a finite total time; no figure.")
            return None
        figure, ax = _performance_figure((8, 8))
        for sweep, index in sweeps.items():
            index = [i for i in index if drawn[i]]
            if index:
                ax.plot(x_plot[index], y[index], marker="o", label=sweep)
        for reference in reference_points or ():
            reference_x = np.asarray(reference["x"], dtype=float)
            ax.plot(
                reference_x,
                np.asarray(reference["total_time"], dtype=float)
                / _TIME_UNIT_SECONDS[time_unit],
                marker="X",
                markersize=10,
                linestyle="--" if len(reference_x) > 1 else "none",
                label=reference["label"],
            )
        ax.set_ylabel(f"Total Time ({time_unit})")
        if scaling == "weak":
            ax.set_ylim(bottom=0)
    else:
        measure = "speedup" if quantity.startswith("speedup") else "parallel_efficiency"
        relative = quantity.endswith("_relative")
        keys = {
            window: f"{measure}_{window}" + ("_relative" if relative else "")
            for window in _WINDOW_NAMES
        }
        values = {
            window: measures[key].to_numpy(dtype=float) for window, key in keys.items()
        }
        usable = np.isfinite(measures["map_reduce_window"].to_numpy(dtype=float))
        usable &= np.isfinite(x_plot)
        if not usable.any():
            logger.info(
                "plot_scaling: no run has a finite map reduce window (tasks "
                "with start_unixtime and the compute_end_unixtime anchor); "
                f"no {quantity} figure."
            )
            return None
        figure, ax = _performance_figure((8, 8))
        if len(sweeps) == 1:
            labels = (
                _WEAK_RELATIVE_LABELS
                if scaling == "weak" and relative
                else _MEASURE_LABELS
            )
            for window, key in keys.items():
                ax.plot(
                    x_plot[usable],
                    values[window][usable],
                    label=labels[key],
                    **_WINDOW_STYLES[window],
                )
        else:
            for sweep, index in sweeps.items():
                index = [i for i in index if usable[i]]
                if not index:
                    continue
                (line,) = ax.plot(
                    x_plot[index],
                    values["map_reduce"][index],
                    marker=_WINDOW_STYLES["map_reduce"]["marker"],
                    label=f"{sweep}, {_WINDOW_NAMES['map_reduce']} "
                    f"({_MEASURE_SYMBOLS[keys['map_reduce']]})",
                )
                ax.plot(
                    x_plot[index],
                    values["end_to_end"][index],
                    marker=_WINDOW_STYLES["end_to_end"]["marker"],
                    linestyle="--",
                    color=line.get_color(),
                    label=f"{sweep}, {_WINDOW_NAMES['end_to_end']} "
                    f"({_MEASURE_SYMBOLS[keys['end_to_end']]})",
                )
        plotted = np.concatenate([values[window][usable] for window in keys])
        if measure == "speedup":
            ideal = sorted(set(zip(x_plot[usable], p[usable], strict=True)))
            ax.plot(
                [value for value, _ in ideal],
                [slots for _, slots in ideal],
                label=r"ideal ($S = p$)",
                **_IDEAL_LINE,
            )
            if scaling == "weak":
                plotted = np.concatenate([plotted, p[usable]])
                ax.set_ylim(0.95 * np.nanmin(plotted), 1.02 * np.nanmax(plotted))
            ax.set_ylabel("Speedup (worker units)")
            hosts = [n_hosts[i] for i in np.flatnonzero(usable)]
            if None not in hosts:
                _node_units_axis(ax, p[usable], hosts)
        else:
            ax.axhline(1.0, label=r"ideal ($E = 1$)", **_IDEAL_LINE)
            ax.set_ylim(
                min(0.75, 0.95 * np.nanmin(plotted)),
                max(1.02, 1.02 * np.nanmax(plotted)),
            )
            ax.set_ylabel("Parallel Efficiency")

    ax.set_xlabel(x_label)
    if x_tick_labels == "n_worker_slots":
        _parallelism_ticks(ax, x_values, p, x_label)
    else:
        _value_ticks(ax, sorted(set(x_values)), x_label)
    if quantity != "throughput":
        ax.set_title(title or _SCALING_TITLES[quantity])
        ax.grid(True, color="lightgray")
        ax.legend()
        ax.set_aspect(1.0 / ax.get_data_ratio())
    _add_notes(figure, notes)
    _save_figures({quantity: figure}, save_path)
    return figure


def plot_efficiency_loss_decomposition(
    source,
    compute_resources=None,
    breakdown="losses",
    timing_phases=None,
    task_columns=None,
    notes=None,
    title=None,
    save_path=None,
):
    """Stacked bars of where the wall clock of every run of a distributed
    application goes.

    ``breakdown="losses"`` splits each run's ``T_total`` into the useful work
    (the map work over the worker slots, ``work_map / n_worker_slots``) and
    the loss sources of :func:`performance_measures`: the idle worker time
    during the ramp (until 95 % of the slots are busy), inside the window and
    in the straggler tail (after 95 % of the map tasks ended), the time before
    the first map task (``pre_map``) and after the last one (``post_map``)
    inside the compute call, and the fixed costs outside it (``T_total -
    T_compute_dask_graph``). Useful work and idle time make up the map window
    exactly. A second panel shows the losses as a percentage of ``T_total``.

    ``breakdown="driver_steps"`` stacks the application's own driver steps
    outside the compute call (the steps of ``timing_phases`` except
    ``T_compute_dask_graph``, recorded in
    ``return_dict["timing_distributed_application"]``), largest mean at the
    bottom; the stack is the fixed costs of the losses breakdown.

    Parameters
    ----------
    source : sequence of dict
        The return dicts of the runs, one bar per run in input order.
    compute_resources : sequence of dict, optional
        One entry per run replacing its recorded
        ``return_dict["compute_resources"]``; None entries keep the recorded
        ones. The bars are labelled with each run's ``n_hosts`` and
        ``n_worker_slots``.
    breakdown : str, optional
        ``"losses"`` (default) or ``"driver_steps"``.
    timing_phases : list of tuple, optional
        The application's ``DISTRIBUTED_APPLICATION_TIMING_PHASES``; needed
        for ``"driver_steps"``.
    task_columns : dict, optional
        The node task timing columns, as for :func:`plot_task_stream`.
    notes : str or sequence of str, optional
        Notes written along the bottom of the figure.
    title : str, optional
        The figure title; default a title naming the breakdown.
    save_path : str, optional
        If set, the figure is saved there (PNG, dpi 150, tight bounding box)
        and the path logged; the field ``{figure}`` in it is replaced by
        ``breakdown``.

    Returns
    -------
    matplotlib.figure.Figure or None
        The figure, or None (with a logged note) when no run can be drawn:
        the losses need the tasks' ``start_unixtime``, the driver steps a
        recorded step.

    Raises
    ------
    ValueError
        For an unknown ``breakdown``, ``"driver_steps"`` without
        ``timing_phases``, a ``source`` that is not a sequence of runs, a
        ``compute_resources`` without one entry per run, or a run without a
        recorded ``n_hosts``.
    """
    if breakdown not in ("losses", "driver_steps"):
        raise ValueError(
            f"breakdown must be 'losses' or 'driver_steps'; got {breakdown!r}."
        )
    if breakdown == "driver_steps" and timing_phases is None:
        raise ValueError(
            "breakdown='driver_steps' needs the application's timing_phases."
        )
    runs, resources, overrides = _runs_and_resources(
        source, compute_resources, "plot_efficiency_loss_decomposition"
    )
    n_hosts = [_n_hosts(r) for r in resources]
    if None in n_hosts:
        raise ValueError(
            "plot_efficiency_loss_decomposition: not every run records n_hosts "
            "in its compute resources; pass compute_resources."
        )

    if breakdown == "losses":
        measures = performance_measures(
            runs,
            overrides,
            timing_phases=timing_phases,
            task_columns=task_columns,
        )
        drawn = []
        for i in range(len(runs)):
            if np.isfinite(measures.at[i, "task_window"]):
                drawn.append(i)
            else:
                logger.info(
                    f"plot_efficiency_loss_decomposition: skipping run {i} "
                    f"({n_hosts[i]} hosts): no start_unixtime anchor."
                )
        if not drawn:
            logger.info("plot_efficiency_loss_decomposition: nothing to plot.")
            return None
        m = measures.loc[drawn]
        parts = [
            (m["work_map"] / m["n_worker_slots"]).to_numpy(dtype=float),
            *(
                m[key].to_numpy(dtype=float)
                for key in (
                    "idle_ramp",
                    "idle_in_window",
                    "idle_tail",
                    "pre_map",
                    "post_map",
                    "fixed_costs",
                )
            ),
        ]
        labels = [
            _scale_point_label(n_hosts[i], measures.at[i, "n_worker_slots"])
            for i in drawn
        ]
        x = np.arange(len(drawn))
        figure, (ax_time, ax_percent) = _performance_figure(
            (11, 10), 2, 1, sharex=True, gridspec_kw={"hspace": 0.06}
        )
        bottom = np.zeros(len(drawn))
        for (name, color), seconds in zip(_LOSS_PARTS, parts, strict=True):
            ax_time.bar(
                x, seconds / 3600, bottom=bottom / 3600, color=color, label=name
            )
            bottom += seconds
        ax_time.set_ylabel("Wall-clock time (hours)")
        ax_time.set_title(
            title
            or "Where the Wall Clock Goes: T_total split into useful work and "
            "loss sources"
        )
        ax_time.legend(fontsize=8)
        total = m["T_total"].to_numpy(dtype=float)
        bottom = np.zeros(len(drawn))
        for (name, color), seconds in zip(_LOSS_PARTS[1:], parts[1:], strict=True):
            percent = 100 * seconds / total
            ax_percent.bar(x, percent, bottom=bottom, color=color, label=name)
            bottom += percent
        ax_percent.set_ylabel("Losses (% of T_total; useful work excluded)")
        axes = (ax_time, ax_percent)
    else:
        from matplotlib import colormaps

        keys = [
            key
            for _, _, steps in timing_phases
            for _, key in steps
            if key != "T_compute_dask_graph"
        ]
        timings = [run.get("timing_distributed_application") or {} for run in runs]
        values = np.array(
            [
                [np.nan if t.get(key) is None else float(t[key]) for t in timings]
                for key in keys
            ]
        ).reshape(len(keys), len(runs))
        recorded = [k for k in range(len(keys)) if np.isfinite(values[k]).any()]
        if not recorded:
            logger.info(
                "plot_efficiency_loss_decomposition: no run records a driver "
                "step of timing_phases; nothing to plot."
            )
            return None
        recorded.sort(key=lambda k: -np.nanmean(values[k]))
        labels = [
            _scale_point_label(n_hosts[i], resources[i].get("n_worker_slots"))
            for i in range(len(runs))
        ]
        x = np.arange(len(runs))
        figure, ax_steps = _performance_figure((11, 7))
        tab20 = colormaps["tab20"]
        bottom = np.zeros(len(runs))
        for i, k in enumerate(recorded):
            seconds = np.nan_to_num(values[k])
            ax_steps.bar(x, seconds, bottom=bottom, color=tab20(i % 20), label=keys[k])
            bottom += seconds
        ax_steps.set_ylabel("Time (s)")
        ax_steps.set_title(
            title
            or "Distributed-Application Fixed Costs per Scale Point "
            "(compute call excluded)"
        )
        ax_steps.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
        axes = (ax_steps,)
    axes[-1].set_xticks(x, labels)
    axes[-1].set_xlabel("Number of Nodes (total parallel workers)")
    for ax in axes:
        ax.grid(True, axis="y", color="lightgray")
        ax.set_axisbelow(True)
    _add_notes(figure, notes)
    _save_figures({breakdown: figure}, save_path)
    return figure
