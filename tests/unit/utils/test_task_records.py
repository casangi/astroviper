"""The records of graph nodes: identity, timing rows, reduce records."""

import os
import socket
import subprocess
import sys
import threading

import pandas as pd

from astroviper.utils import task_records
from astroviper.utils.task_records import (
    execution_identity,
    gather_timing,
    peak_resident_bytes,
    reduce_record,
    with_resource_usage,
)


def test_execution_identity_outside_a_dask_worker():
    assert execution_identity() == {
        "hostname": socket.gethostname(),
        "process_pid": os.getpid(),
        "thread_native_id": threading.get_native_id(),
        "worker_name": None,
    }


def test_execution_identity_names_the_dask_worker():
    from dask.distributed import Client

    with Client(
        n_workers=1, threads_per_worker=1, processes=False, dashboard_address=None
    ) as client:
        identity = client.submit(execution_identity, pure=False).result()
        (worker,) = client.scheduler_info()["workers"].values()
    assert identity["worker_name"] == str(worker["name"])


def test_resource_usage_becomes_columns_of_a_copy():
    """A list series becomes one cell of the one-row frame and a scalar
    broadcasts; the frame given is left as it was."""
    timing = pd.DataFrame({"task_id": [7], "T_load": [0.5]})
    frame = with_resource_usage(
        timing, {"cpu_percent": [10.0, 20.0], "sample_interval_seconds": 0.25}
    )
    pd.testing.assert_frame_equal(
        frame,
        pd.DataFrame(
            {
                "task_id": [7],
                "T_load": [0.5],
                "cpu_percent": [[10.0, 20.0]],
                "sample_interval_seconds": [0.25],
            }
        ),
    )
    pd.testing.assert_frame_equal(
        timing, pd.DataFrame({"task_id": [7], "T_load": [0.5]})
    )
    assert with_resource_usage(timing, None) is timing


def _row(task_id):
    return pd.DataFrame({"task_id": [task_id]})


def test_gather_timing_of_tasks_and_reduced_inputs():
    """Rows keep the order of the inputs, a monitor's series become cells, and
    the records of the reduce nodes below are collected."""
    task = {"timing_node_tasks": _row(0), "resource_usage": {"cpu_percent": [1.0, 2.0]}}
    reduced = {
        "timing_node_tasks": pd.concat([_row(1), _row(2)]),
        "timing_reduce_nodes": [{"n_inputs": 2}],
    }
    timing, records = gather_timing([task, {"timing_node_tasks": None}, reduced])
    assert list(timing["task_id"]) == [0, 1, 2]
    assert list(timing.index) == [0, 1, 2]
    assert timing["cpu_percent"].iloc[0] == [1.0, 2.0]
    assert records == [{"n_inputs": 2}]


def test_gather_timing_without_rows():
    timing, records = gather_timing([{"timing_node_tasks": None}])
    assert timing.empty and records == []


def test_reduce_record():
    record = reduce_record(5.0, [None] * 3, pd.DataFrame({"task_id": range(7)}))
    assert record["start_unixtime"] == 5.0
    assert record["T_reduce_node"] == record["end_unixtime"] - 5.0
    assert (record["n_inputs"], record["n_rows_out"]) == (3, 7)
    assert record["process_pid"] == os.getpid()


def test_peak_resident_bytes():
    """More than this interpreter with pandas needs at least, less than 1 TB. A process that
    this one starts has a peak of its own: that of an interpreter without a library."""
    peak = peak_resident_bytes()
    assert 10e6 < peak < 1e12
    code = "import runpy, sys; print(runpy.run_path(sys.argv[1])[sys.argv[2]]())"
    found = subprocess.run(
        [sys.executable, "-c", code, task_records.__file__, "peak_resident_bytes"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(found.stdout) < 0.5 * peak
