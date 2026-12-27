"""grid=gpu in Dask workers (grid-gpu section 10.12): a 2-worker
``LocalCluster`` of spawned processes, each task given
``kernels={"selection": "grid=gpu", "gpu_min_size": {"grid": 0},
"gpu_memory_limit": 2**30, "trace": ...}`` (the floor at 0, a 1 GiB limit;
the value is in the subprocess's arguments), in a subprocess (one cluster
per process).

The driver submits to each worker one task per entry, each calling the entry
that ``resolve`` gives for that value (as the call sites do) with the arrays
of a small case (a 64 x 64 grid of 2 polarizations, 270 samples). The grids
and normalizations that the workers write are ref1's bit for bit, and their
degridded visibilities the reference's, both computed in the driver; every
gridder record of the workers' trace files ran on the GPU (implementation
and path ``"gpu"``), and the driver traced none. Skips without CuPy or a
CUDA device.

A task makes its complex arrays, and those it writes, anew (with NumPy's own
dtype), as a task that makes its own grid does: the dtype of an array that
Dask unpickles equals NumPy's but is not it, and grid=gpu's binding mirror
takes a grid or a degrid's ``vis_data`` only of NumPy's own complex dtypes
(as the reference binding did before main's #460; it declines another).
"""

import json
import socket
from pathlib import Path

import pytest

from astroviper._kernels.gpu import _runtime

ROOT = str(Path(__file__).resolve().parents[3])
PYTHONPATH = ROOT  # given as the fixture's keyword (Python's own variable)
WORKERS = 2

DRIVER = """
import json, os, sys
import dask

# the workers are spawned processes (the default of distributed, set here explicitly)
dask.config.set({"distributed.worker.multiprocessing-method": "spawn"})
from distributed import Client, LocalCluster
from distributed.utils import get_mp_context

from astroviper._kernels import impl
from tests.unit.kernels import grid_cases as gc

KERNELS, WORK = json.loads(sys.argv[1]), sys.argv[2]


def in_worker(entry, kernels, args, kwargs, written):
    import os

    import numpy as np

    from astroviper._kernels import resolve

    # An unpickled array's dtype is equal to NumPy's own but not it, and the
    # binding mirror takes a grid or vis_data only of NumPy's own complex dtypes (its
    # .is()): the task makes the complex arrays, and the written ones, anew
    # (astype of the scalar type: a copy of NumPy's own dtype, as a task that makes
    # its own grid has), the others are read as shipped.
    numpys = args[0].dtype is np.dtype(args[0].dtype.type)
    args = [a.astype(a.dtype.type) if i in written or a.dtype.kind == "c" else a
            for i, a in enumerate(args)]
    resolve(kernels, "grid", entry)(*args, **kwargs)
    return {"pid": os.getpid(), "written": [args[i] for i in written],
            "numpys_dtype": numpys}


case = gc.random_case(71, "base", support=7, oversampling=100, interpolation=1,
                      plane=(64, 64), rows=(3, 30, 3, 2), arange_pols=True)
expected, tasks = {}, []
for entry in gc.ENTRIES:
    call = case.call(entry, threads=1)
    call.run(impl("grid", entry, "ref" if entry == "anti_alias_degrid" else "ref1"))
    expected[entry] = [call.values[name] for name in gc.WRITTEN[entry]]
    written = [gc.PARAMETERS[entry].index(name) for name in gc.WRITTEN[entry]]
    tasks.append((entry, case.call(entry, threads=6), written))

cluster = LocalCluster(n_workers=2, threads_per_worker=1, processes=True,
                       dashboard_address=None, memory_limit="2GiB",
                       local_directory=os.path.join(WORK, "dask"))
client = Client(cluster)
try:
    shipped = []
    for address in sorted(client.scheduler_info()["workers"]):
        for entry, call, written in tasks:
            future = client.submit(in_worker, entry, KERNELS, call.args,
                                   call.kwargs, written, workers=[address],
                                   allow_other_workers=False, pure=False)
            got = future.result()
            bitwise = all(gc.same_bits(a, b) for a, b in zip(got.pop("written"), expected[entry]))
            shipped.append(got | {"entry": entry, "bitwise": bitwise})
finally:
    client.close()
    cluster.close()
print("RESULT", json.dumps({"driver": os.getpid(), "shipped": shipped,
                            "start_method": get_mp_context().get_start_method()}))
"""


@pytest.fixture(scope="module")
def device():
    """The CUDA device: the test skips without CuPy or a device."""
    try:
        return _runtime.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


def test_dask_workers_grid_on_the_gpu(
    device, run_python, tmp_path, record_testsuite_property
):
    trace = tmp_path / "trace"
    kernels = {
        "selection": "grid=gpu",
        "gpu_min_size": {"grid": 0},
        "gpu_memory_limit": 2**30,
        "trace": str(trace),
    }
    out = run_python(
        "-c", DRIVER, json.dumps(kernels), str(tmp_path), PYTHONPATH=PYTHONPATH
    )
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result["start_method"] == "spawn"
    shipped = result["shipped"]
    numpys = [s.pop("numpys_dtype") for s in shipped]
    record_testsuite_property("shipped_grid_dtype_is_numpys", json.dumps(numpys))
    assert len(shipped) == 3 * WORKERS
    assert all(s["bitwise"] for s in shipped), shipped
    pids = {s["pid"] for s in shipped}
    assert len(pids) == WORKERS and result["driver"] not in pids
    host = socket.gethostname()
    records = {}  # pid -> gridder records of that process
    for path in trace.glob(f"kernels-{host}-*.jsonl"):
        pid = int(path.stem.rpartition("-")[2])
        lines = path.read_text().splitlines()
        records[pid] = [r for r in map(json.loads, lines) if r["kernel"] == "grid"]
    assert records.keys() == pids
    for pid, calls in records.items():
        assert sorted(r["entry"] for r in calls) == sorted(
            s["entry"] for s in shipped if s["pid"] == pid
        )
        assert {(r["impl"], r["path"], r["error"]) for r in calls} == {
            ("gpu", "gpu", None)
        }, (pid, calls)
