"""Dask workers get the kernel selection with their tasks, as the ``kernels`` argument.

One real ToolVIPER ``local_client`` with two worker processes, in a fresh
interpreter whose values (the trace directory, the Dask directory) arrive
through its command line. The cluster starts before any selection exists.
Then:

1. default ``hogbom_clean`` calls, as tasks (``client.submit``) and on the
   workers' event loops (``client.run``), import nothing from
   ``astroviper._kernels`` and write no trace;
2. the same calls with ``kernels={"selection": "hogbom=ref", "trace": d}``,
   on the first worker only, run the selection there: its trace file holds
   one ``("hogbom", "clean_cube", "ref")`` line per call, from the task
   thread and from the event loop, while the second worker, which ran only
   default calls, has still imported nothing and written nothing;
3. the second worker runs the selection too (one line per call);
4. default calls afterwards write nothing more: a worker that ran a selected
   call carries nothing into a default call.

Every call gives the same result. The client process resolves nothing: it
never imports ``astroviper._kernels`` and writes no trace.
"""

import json

import pytest

SCRIPT = r'''
import hashlib, json, os, sys, threading
from pathlib import Path

import numpy as np
from toolviper.dask.client import local_client

from astroviper.processing_functions.imaging.model_update import deconvolve

ARGS = json.loads(sys.argv[1])
SELECTED = {"selection": "hogbom=ref", "trace": ARGS["trace"]}


def hogbom_inputs():
    n = 16
    yy, xx = np.mgrid[0:n, 0:n]
    psf = np.exp(-((yy - n // 2) ** 2 + (xx - n // 2) ** 2) / (2 * 1.5**2))
    psf = np.broadcast_to(psf, (1, 1, 1, n, n)).copy()
    residual = 3.0 * np.roll(psf, (-3, -2), axis=(3, 4))
    residual += 2.0 * np.roll(psf, (2, 1), axis=(3, 4))
    return {
        "residual_cube": residual,
        "psf_cube": psf,
        "model_cube": np.zeros_like(residual),
        "deconvolve_params": {"gain": 0.2, "max_iter": 25, "threshold": 0.0},
    }


def digest(result):
    h = hashlib.sha256()
    for key in sorted(result):
        value = np.asarray(result[key])
        h.update(f"{key}{value.dtype.str}{value.shape}".encode())
        h.update(value.tobytes() if value.dtype != object else repr(value).encode())
    return h.hexdigest()


def on_loop(kernels):
    """One call on the worker's event loop (client.run)."""
    from astroviper.processing_functions.imaging.model_update import deconvolve

    extra = {} if kernels is None else {"kernels": kernels}
    result = deconvolve.hogbom_clean(**hogbom_inputs(), **extra)
    return {
        "pid": os.getpid(),
        "thread": threading.get_ident(),
        "iterations": int(np.sum(result["iterations_performed"])),
        "digest": digest(result),
    }


def imported():
    return sorted(m for m in sys.modules if m.split(".")[:2] == ["astroviper", "_kernels"])


def records():
    """{pid: [(kernel, entry, impl, error, thread)]} of the trace directory."""
    out = {}
    for path in sorted(Path(ARGS["trace"]).glob("kernels-*.jsonl")):
        for r in map(json.loads, path.read_text().splitlines()):
            line = [r["kernel"], r["entry"], r["impl"], r["error"], r["thread"]]
            out.setdefault(str(r["pid"]), []).append(line)
    return out


client = local_client(
    cores=2, memory_limit="1GiB", dask_local_dir=ARGS["dask_dir"],
    dashboard_address=None,
)
try:
    w0, w1 = sorted(client.scheduler_info()["workers"])
    pids = client.run(os.getpid)
    out = {"driver": os.getpid(), "pids": [pids[w0], pids[w1]], "phases": {}}

    def phase(name, plan):
        """Run ``plan`` [(worker, kernels)]: one task and one event-loop call each."""
        calls = []
        for worker, kernels in plan:
            extra = {} if kernels is None else {"kernels": kernels}
            task = client.submit(
                deconvolve.hogbom_clean, **hogbom_inputs(), **extra,
                workers=[worker], pure=False,
            )
            result = task.result()
            calls.append({
                "worker": [w0, w1].index(worker),
                "selected": kernels is not None,
                "task_iterations": int(np.sum(result["iterations_performed"])),
                "task_digest": digest(result),
                "loop": client.run(on_loop, kernels, workers=[worker])[worker],
            })
        state = client.run(imported)
        out["phases"][name] = {
            "calls": calls,
            "imported": [state[w0], state[w1]],
            "records": records(),
        }

    phase("default", [(w0, None), (w1, None)])
    phase("selected_w0", [(w0, SELECTED), (w1, None)])
    phase("selected_w1", [(w1, SELECTED)])
    phase("default_after", [(w0, None), (w1, None)])
finally:
    cluster = client.cluster
    client.close()
    cluster.close()
out["driver_imported"] = imported()
print("RESULT", json.dumps(out))
'''

#: The script's output, computed once per session (by the first test).
_OUTCOME = {}

LINE = ["hogbom", "clean_cube", "ref", None]


@pytest.fixture
def outcome(run_python, tmp_path_factory):
    if not _OUTCOME:
        base = tmp_path_factory.mktemp("dask_parameter")
        args = {"trace": str(base / "trace"), "dask_dir": str(base / "dask")}
        out = run_python("-c", SCRIPT, json.dumps(args))
        _OUTCOME.update(json.loads(out.rpartition("RESULT ")[2]))
    return _OUTCOME


def _lines(outcome, phase, worker):
    """The trace lines of a worker after a phase, without their thread."""
    pid = str(outcome["pids"][worker])
    return [line[:4] for line in outcome["phases"][phase]["records"].get(pid, [])]


def test_the_cluster_has_two_worker_processes(outcome):
    assert len(set(outcome["pids"])) == 2
    assert outcome["driver"] not in outcome["pids"]


def test_default_calls_import_nothing_and_trace_nothing(outcome):
    default = outcome["phases"]["default"]
    assert default["imported"] == [[], []]
    assert default["records"] == {}


def test_a_selection_after_the_cluster_started_runs_in_its_worker(outcome):
    phase = outcome["phases"]["selected_w0"]
    assert _lines(outcome, "selected_w0", 0) == [LINE, LINE]
    # one line from the task thread, one from the event loop that ran on_loop
    threads = [line[4] for line in phase["records"][str(outcome["pids"][0])]]
    loop_thread = phase["calls"][0]["loop"]["thread"]
    assert sorted(t == loop_thread for t in threads) == [False, True]
    assert "astroviper._kernels" in phase["imported"][0]


def test_a_worker_that_ran_only_default_calls_stays_untouched(outcome):
    phase = outcome["phases"]["selected_w0"]
    assert phase["imported"][1] == []
    assert _lines(outcome, "selected_w0", 1) == []


def test_each_worker_traces_one_line_per_selected_call(outcome):
    assert _lines(outcome, "selected_w1", 0) == [LINE, LINE]
    assert _lines(outcome, "selected_w1", 1) == [LINE, LINE]


def test_default_calls_after_a_selection_trace_nothing_more(outcome):
    assert (
        outcome["phases"]["default_after"]["records"]
        == (outcome["phases"]["selected_w1"]["records"])
    )


def test_the_client_resolves_nothing(outcome):
    assert outcome["driver_imported"] == []
    for phase in outcome["phases"].values():
        assert str(outcome["driver"]) not in phase["records"]


def test_every_call_gives_the_reference_result(outcome):
    calls = [c for phase in outcome["phases"].values() for c in phase["calls"]]
    assert len(calls) == 7
    assert sum(c["selected"] for c in calls) == 2
    assert calls[0]["task_iterations"] > 0
    digests = {c["task_digest"] for c in calls} | {c["loop"]["digest"] for c in calls}
    assert len(digests) == 1
    for call in calls:
        assert call["loop"]["pid"] == outcome["pids"][call["worker"]]
