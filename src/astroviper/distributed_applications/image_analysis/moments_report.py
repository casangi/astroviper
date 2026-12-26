"""Report of a :func:`~astroviper.distributed_applications.image_analysis.moments.moments` run."""

from __future__ import annotations

# The node task timing columns of the task stream; the streamed read is drawn as load.
MOMENTS_TASK_STREAM_COLUMNS = {
    "task": "T_moments_task",
    "load": ("T_load", "T_stream_read"),
    "write": "T_write",
}
# The phases of a node task: T_moments = T_stream_read + T_accumulate on the
# streamed path; the slab path (median) records no split (NaN), its T_load
# reads the slab.
STREAMED_TASK_PHASE_COLUMNS = ("T_load", "T_stream_read", "T_accumulate", "T_write")
SLAB_TASK_PHASE_COLUMNS = ("T_load", "T_moments", "T_write")
_PHASE_NAMES = {
    "T_stream_read": "reading and decompressing",
    "T_accumulate": "summing the moments",
    "T_moments": "calculating the moments",
    "T_write": "writing",
}
# The moments of a map over frequency in words: title and quantity.
_MOMENT_TEXTS = {
    "mean": ("Mean brightness over frequency", "Mean brightness"),
    "integrated": ("Brightness integrated over frequency", "Integral"),
    "weighted_coord": (
        "Mean frequency, weighted with the brightness",
        "Mean frequency",
    ),
    "weighted_dispersion_coord": (
        "Dispersion of the frequency, weighted with the brightness",
        "Dispersion of the frequency",
    ),
    "median": ("Median brightness over frequency", "Median brightness"),
    "median_coord": (
        "Frequency that divides the integrated brightness into halves",
        "Frequency",
    ),
    "standard_deviation": (
        "Standard deviation of the brightness over frequency",
        "Standard deviation",
    ),
    "rms": ("Rms brightness over frequency", "Rms brightness"),
    "abs_mean_dev": (
        "Mean absolute deviation of the brightness over frequency",
        "Mean absolute deviation",
    ),
    "maximum": ("Largest brightness over frequency", "Largest brightness"),
    "maximum_coord": ("Frequency of the largest brightness", "Frequency"),
    "minimum": ("Smallest brightness over frequency", "Smallest brightness"),
    "minimum_coord": ("Frequency of the smallest brightness", "Frequency"),
}


def moments_report(return_dict, report="html", figure_formats=("png",)):
    """Make the report of a ``moments`` run.

    The processing section is the one of every distributed application
    (:func:`~astroviper.distributed_applications.reports.report.add_processing_section`), with the node
    tasks named after their chunks of the parallel axes, followed by the task
    maps: per task on the grid of two parallel axes, the task time and, for a
    monitored run, the peak resident memory, the bytes read and the mean CPU
    (:func:`~astroviper.distributed_applications.reports.resource_plots.plot_task_maps`; a note for a
    run over another number of axes). The results section holds every node
    task's phases, the tasks sorted by their time
    (:func:`~astroviper.distributed_applications.reports.resource_plots.plot_task_phase_times`: the read,
    the accumulation and the write of the streamed path, the load, the moments
    and the write of the slab path), the distribution of the tasks' read rate
    when the monitor recorded the I/O counters (Linux), and the moment maps
    per Stokes plane, read from the store written, when they are ``(l, m)``
    images: the store holds one frequency and more than one ``l`` and ``m`` (a
    moment over ``frequency``); otherwise a note. A store with several times is
    drawn at its first time.

    Parameters
    ----------
    return_dict : dict
        The return dict of ``moments``.
    report : str, optional
        ``"html"`` (default), ``"pdf"`` or ``"notebook"``.
    figure_formats : sequence of {"png", "pdf"}, optional
        The files that ``"html"`` and ``"pdf"`` write of each figure
        (:class:`~astroviper.distributed_applications.reports.report.Report`). Default
        ``("png",)``.

    Returns
    -------
    str or None
        The path of the report written (``<name>_report.html`` or ``.pdf``
        next to ``return_dict["moments_image_store"]``); ``None`` for
        ``"notebook"``.
    """
    import datetime

    from astroviper.distributed_applications.image_analysis.moments import (
        DISTRIBUTED_APPLICATION_TIMING_PHASES,
    )
    from astroviper.distributed_applications.reports.report import (
        Report,
        add_processing_section,
        report_path,
    )

    store = return_dict["moments_image_store"]
    path = report_path(store, report)
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    with Report(
        "moments report",
        report,
        path,
        subtitle=f"Moment maps {store}, report made {stamp}.",
        figure_formats=figure_formats,
    ) as document:
        add_processing_section(
            document,
            return_dict,
            DISTRIBUTED_APPLICATION_TIMING_PHASES,
            task_columns=MOMENTS_TASK_STREAM_COLUMNS,
            task_name=_task_name(return_dict["n_mapping_parallelism"]),
        )
        _add_task_maps(document, return_dict)
        document.section("Results")
        _add_task_phase_times(document, return_dict)
        _add_read_rate(document, return_dict)
        _add_moment_maps(document, store)
    return path


def _task_name(n_mapping_parallelism):
    """What a node task works on: ``"m chunk"`` or ``"(l, m) chunk"``."""
    axes = list(n_mapping_parallelism)
    if len(axes) == 1:
        return f"{axes[0]} chunk"
    return f"({', '.join(axes)}) chunk"


def _task_phase_columns(timing_node_tasks):
    """The phase columns of the node tasks: :data:`STREAMED_TASK_PHASE_COLUMNS`
    when every task recorded a finite ``T_stream_read`` and ``T_accumulate``,
    else :data:`SLAB_TASK_PHASE_COLUMNS`."""
    import numpy as np

    if all(
        column in timing_node_tasks.columns
        and np.isfinite(timing_node_tasks[column].to_numpy(dtype=float)).all()
        for column in ("T_stream_read", "T_accumulate")
    ):
        return STREAMED_TASK_PHASE_COLUMNS
    return SLAB_TASK_PHASE_COLUMNS


def _add_task_maps(document, return_dict):
    from astroviper.distributed_applications.reports.report import captured
    from astroviper.distributed_applications.reports.resource_plots import (
        plot_task_maps,
    )

    document.subsection("Task maps")
    figure, printed = captured(
        plot_task_maps, return_dict, task_columns=MOMENTS_TASK_STREAM_COLUMNS
    )
    if figure is None:
        document.note("Task maps: " + (printed or "not recorded."))
        return
    (axis_0, _), (axis_1, n_1) = return_dict["n_mapping_parallelism"].items()
    document.figure(
        figure,
        "task_maps",
        caption=f"The task_id of a field is its row (along {axis_0}) x {n_1} + its "
        f"column (along {axis_1}).",
    )


def _add_task_phase_times(document, return_dict):
    from astroviper.distributed_applications.reports.report import captured
    from astroviper.distributed_applications.reports.resource_plots import (
        plot_task_phase_times,
    )

    document.subsection("Task phase times")
    columns = _task_phase_columns(return_dict["timing_node_tasks"])
    streamed = columns is STREAMED_TASK_PHASE_COLUMNS
    names = {
        "T_load": "opening the image and planning"
        if streamed
        else "loading the chunk of the image",
        **_PHASE_NAMES,
    }
    figure, printed = captured(
        plot_task_phase_times,
        return_dict,
        columns={names[column]: column for column in columns},
        layout="per_task",
        task_columns=MOMENTS_TASK_STREAM_COLUMNS,
    )
    if figure is None:
        document.note("Task phase times: " + (printed or "not recorded."))
        return
    document.figure(
        figure,
        "task_steps_of_each_task",
        caption="From bottom to top the columns "
        + ", ".join(columns)
        + " of the timing of the node tasks.",
    )


def _add_read_rate(document, return_dict):
    from astroviper.distributed_applications.reports.report import captured
    from astroviper.distributed_applications.reports.resource_plots import (
        plot_task_time_distribution,
    )

    document.subsection("Read rate")
    timing_node_tasks = return_dict["timing_node_tasks"]
    if "read_chars" not in timing_node_tasks.columns:
        document.note(
            "The read rate was not recorded: it needs monitor_resources_seconds "
            "and the I/O counters of the monitor, which exist on Linux only."
        )
        return
    # The read is in T_moments on the streamed path, in T_load on the slab path.
    streamed = _task_phase_columns(timing_node_tasks) is STREAMED_TASK_PHASE_COLUMNS
    read_time_column = "T_moments" if streamed else "T_load"
    figure, printed = captured(
        plot_task_time_distribution,
        return_dict,
        quantity="read_rate",
        kind="histogram",
        bins=int(min(max(2.0 * len(timing_node_tasks) ** 0.5, 5), 40)),
        read_time_column=read_time_column,
        task_columns=MOMENTS_TASK_STREAM_COLUMNS,
    )
    if figure is None:
        document.note("Read rate: " + (printed or "not recorded."))
        return
    document.figure(
        figure,
        "task_read_rate",
        caption="The data that the worker process read during the task over "
        f"{read_time_column}. The counter (read_chars) is the worker process's, at "
        "the system call: reads served from the page cache count, and so do those of "
        "other tasks the worker runs at the same time.",
    )


def _add_moment_maps(document, store):
    import os

    import xarray as xr

    from astroviper.distributed_applications.reports.report_plots import (
        plot_stokes_images,
    )

    document.subsection("Moment maps")
    fits_files = sorted(f for f in os.listdir(store) if f.endswith(".fits"))
    if fits_files:
        from xradio.image import open_image

        moment_xds = xr.Dataset(
            {
                f[: -len(".fits")]: open_image({"sky": os.path.join(store, f)})["SKY"]
                for f in fits_files
            }
        )
    else:
        moment_xds = xr.open_zarr(store)
    n_frequency, n_l, n_m = (moment_xds.sizes[dim] for dim in ("frequency", "l", "m"))
    if n_frequency != 1 or n_l < 2 or n_m < 2:
        document.note(
            f"The moment maps are not (l, m) images (frequency {n_frequency}, "
            f"l {n_l}, m {n_m}); not drawn."
        )
        return
    names = (
        [f[: -len(".fits")] for f in fits_files]
        if fits_files
        else [
            group["sky"]
            for name, group in moment_xds.attrs["data_groups"].items()
            if name.startswith("moment_")
        ]
    )
    n_time = moment_xds.sizes["time"]
    for name in names:
        moment = name.lower().rpartition("moment_")[2]
        title, quantity = _MOMENT_TEXTS.get(moment, (name, "Moment"))
        maps = moment_xds[name].isel(time=0, frequency=0)
        document.figure(
            plot_stokes_images(
                maps,
                title,
                f"The first of {n_time} times" if n_time > 1 else None,
                quantity=quantity,
                unit=maps.attrs.get("units", ""),
            ),
            f"moment_{moment}",
            caption=f"The data variable {name} of {store}.",
        )
