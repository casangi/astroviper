"""Records of graph nodes: where they ran, their timing rows and their logs."""


def execution_identity():
    """Where the calling graph node runs.

    The reports place each node on the worker thread that ran it.

    Returns
    -------
    dict
        ``hostname``, ``process_pid``, ``thread_native_id`` and ``worker_name``
        (``None`` outside a Dask worker, for example on an MPI rank).
    """
    import os
    import socket
    import threading

    try:
        from dask.distributed import get_worker

        worker_name = str(get_worker().name)
    except (ImportError, ValueError):
        worker_name = None
    return {
        "hostname": socket.gethostname(),
        "process_pid": os.getpid(),
        "thread_native_id": threading.get_native_id(),
        "worker_name": worker_name,
    }


def with_resource_usage(timing, usage):
    """The timing row of a node task with the series of the resource monitor.

    Parameters
    ----------
    timing : pandas.DataFrame
        One row.
    usage : dict or None
        ``resource_usage`` that GraphVIPER's monitor added to the result of the
        task. A list becomes one cell of the row, a scalar a column.

    Returns
    -------
    pandas.DataFrame
        A new frame; ``timing`` itself for ``usage=None``.
    """
    if usage is None:
        return timing
    timing = timing.copy()
    for key, value in usage.items():
        timing[key] = [value] if isinstance(value, list) else value
    return timing


def gather_timing(input_data):
    """The timing rows and the reduce records of the inputs of a reduce node.

    Parameters
    ----------
    input_data : list of dict
        Results of node tasks or of reduce nodes, each with ``timing_node_tasks``
        (a frame, or ``None`` for no rows) and, optionally, ``resource_usage`` and
        ``timing_reduce_nodes``.

    Returns
    -------
    timing_node_tasks : pandas.DataFrame
        The rows of all inputs, concatenated once.
    timing_reduce_nodes : list of dict
        The records of the reduce nodes below this one.
    """
    import pandas as pd

    timing, records = [], []
    for item in input_data:
        if item["timing_node_tasks"] is not None:
            timing.append(
                with_resource_usage(
                    item["timing_node_tasks"], item.get("resource_usage")
                )
            )
        records.extend(item.get("timing_reduce_nodes", []))
    if not timing:
        return pd.DataFrame(), records
    return pd.concat(timing, ignore_index=True), records


def reduce_record(start_unixtime, input_data, combined):
    """The timing record of a reduce node.

    Parameters
    ----------
    start_unixtime : float
        When the node started (:func:`time.time`).
    input_data : list
        Its inputs.
    combined : pandas.DataFrame
        The timing rows it returns.

    Returns
    -------
    dict
    """
    import time

    end_unixtime = time.time()
    return {
        "start_unixtime": start_unixtime,
        "end_unixtime": end_unixtime,
        "T_reduce_node": end_unixtime - start_unixtime,
        **execution_identity(),
        "n_inputs": len(input_data),
        "n_rows_out": len(combined),
    }


def peak_resident_bytes():
    """Peak resident memory of this process."""
    import resource
    import sys

    if sys.platform.startswith("linux"):
        # getrusage begins with the peak of the process that has started this one, which for a
        # worker of a Dask cluster is the whole application.
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return 1024 * int(line.split()[1])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # kB on Linux, bytes on macOS
    return int(peak if sys.platform == "darwin" else peak * 1024)


def write_task_kill_switch_log(
    timing_df, task_total_time, threshold, image_store, task_id, hostname
):
    """Write an overrunning node task's timing breakdown next to its output.

    Parameters
    ----------
    timing_df : pandas.DataFrame
        Per-stage timing information for the node task.
    task_total_time : float
        Total task wall time in seconds.
    threshold : float
        Configured kill-switch threshold in seconds.
    image_store : str
        Output image-store path; its parent receives the log.
    task_id : int or str
        Graph task identifier.
    hostname : str
        Host on which the task ran.

    Returns
    -------
    str
        Written path, or a diagnostic placeholder if writing failed.
    """
    import os
    import time

    try:
        parent = os.path.dirname(os.path.abspath(image_store)) or "."
        stamp = time.strftime("%Y%m%d_%H%M%S")
        pid = os.getpid()
        path = os.path.join(
            parent, f"KILL_SWITCH_task_{task_id}_{hostname}_{pid}_{stamp}.log"
        )
        lines = [
            "TASK TIME KILL SWITCH TRIPPED",
            f"task_id: {task_id}",
            f"hostname: {hostname}",
            f"pid: {pid}",
            f"task wall time: {task_total_time:.2f} s   (threshold: {threshold} s)",
            f"image_store: {image_store}",
            "",
            "per-task timing breakdown:",
            timing_df.to_string(index=False),
        ]
        with open(path, "w") as log_file:
            log_file.write("\n".join(str(line) for line in lines) + "\n")
        return path
    except Exception as exc:
        # Logging must never hide the kill-switch exception that prompted it.
        return f"(failed to write kill-switch log: {exc!r})"
