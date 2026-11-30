"""``weights=fast`` and ``weights=gpu`` in Dask workers: a 2-worker
``LocalCluster`` of spawned processes, each task given the selection's
``kernels`` value (in the subprocess's arguments; for ``weights=gpu`` the
floor at 0 and a 1 GiB limit), in a subprocess (one cluster per process).

The driver submits to each worker one task per call, each calling the entry
that ``resolve`` gives for that value (as the call sites do) on the arrays of
small cases of both entries (float32 and float64 grids, both cell rules,
special values), as Dask ships them (unpickled: their dtypes are equal to
NumPy's but not NumPy's, which the reference and both implementations take),
and then on copies of every input at an odd byte offset (Dask may hand a
worker views of the frames it received at any offset). The arrays that the
workers write are the reference's (computed in the driver) bit for bit; every
weights record of the workers' trace files ran the selection (implementation
and path ``"fast"``, or ``"gpu"``), and the driver traced none. The GPU case
skips without CuPy or a CUDA device.
"""

import json
import socket
from pathlib import Path

import pytest

from astroviper._kernels.gpu import _runtime

pytest.importorskip(
    "astroviper._kernels.fast.weights._weights_fast_ext",
    reason="fast imaging-weight module not built",
)

ROOT = str(Path(__file__).resolve().parents[3])
WORKERS = 2

DRIVER = """
import json, os, sys
import dask

dask.config.set({"distributed.worker.multiprocessing-method": "spawn"})
from distributed import Client, LocalCluster
import numpy as np

from tests.unit.kernels import weights_cases as wc
from astroviper.processing_functions.imaging.imaging_weighting.grid_imaging_weights_cpp import (
    _grid_imaging_weights_ext as reference,
)

KERNELS, WORK = json.loads(sys.argv[1]), sys.argv[2]


def in_worker(entry, kernels, kwargs, written, moved):
    import os

    import numpy as np

    from astroviper._kernels import resolve

    def at_offset(array, offset):
        buffer = np.zeros(array.nbytes + 16, np.uint8)
        copy = buffer[offset : offset + array.nbytes].view(array.dtype).reshape(array.shape)
        copy[...] = array
        return copy

    kwargs = dict(kwargs)
    misaligned = []
    for name, value in kwargs.items():
        if isinstance(value, np.ndarray) and (moved or name in written):
            kwargs[name] = at_offset(value, 3 if moved else 0)
            if not kwargs[name].flags.aligned:
                misaligned.append(name)
    with np.errstate(all="ignore"):
        resolve(kernels, "weights", entry)(**kwargs)
    return {"pid": os.getpid(), "written": [kwargs[n].tobytes() for n in written],
            "misaligned": sorted(misaligned)}


cases = []
for entry in wc.ENTRIES:
    for truncate in (False, True):
        for dtype in (np.float32, np.float64):
            cases.append(wc.random_case(90, entry, truncate=truncate, grid_dtype=dtype,
                                        special=True, n_baseline=120))
expected = []
for case in cases:
    oracle = wc.random_case(90, case.entry, truncate=case.kwargs["truncate_uv_cells"],
                            grid_dtype=case.kwargs["grid" if case.entry.startswith("grid") else
                                                   "grid_imaging_weight"].dtype.type,
                            special=True, n_baseline=120)
    with np.errstate(all="ignore"):
        getattr(reference, case.entry)(**oracle.kwargs)
    expected.append([oracle.kwargs[n].tobytes() for n in wc.WRITTEN[case.entry]])

cluster = LocalCluster(n_workers=2, threads_per_worker=1, processes=True,
                       dashboard_address=None, memory_limit="2GiB",
                       local_directory=os.path.join(WORK, "dask"))
client = Client(cluster)
try:
    shipped = []
    for address in sorted(client.scheduler_info()["workers"]):
        for case, want in zip(cases, expected):
            for moved in (False, True):
                kwargs = {k: v for k, v in case.kwargs.items()}
                future = client.submit(in_worker, case.entry, KERNELS, kwargs,
                                       list(wc.WRITTEN[case.entry]), moved, workers=[address],
                                       allow_other_workers=False, pure=False)
                got = future.result()
                bitwise = got.pop("written") == want
                shipped.append(got | {"entry": case.entry, "moved": moved, "bitwise": bitwise})
finally:
    client.close()
    cluster.close()
print("RESULT", json.dumps({"driver": os.getpid(), "shipped": shipped}))
"""


@pytest.fixture(scope="module")
def device():
    try:
        return _runtime.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


def _run(run_python, tmp_path, kernels):
    out = run_python("-c", DRIVER, json.dumps(kernels), str(tmp_path), PYTHONPATH=ROOT)
    return json.loads(out.rpartition("RESULT ")[2])


def _check(result, trace, impl, path):
    shipped = result["shipped"]
    assert len(shipped) == 8 * 2 * WORKERS
    assert all(s["bitwise"] for s in shipped), [s for s in shipped if not s["bitwise"]]
    assert all(s["misaligned"] for s in shipped if s["moved"])
    pids = {s["pid"] for s in shipped}
    assert len(pids) == WORKERS and result["driver"] not in pids
    host = socket.gethostname()
    records = {}
    for file in trace.glob(f"kernels-{host}-*.jsonl"):
        pid = int(file.stem.rpartition("-")[2])
        lines = file.read_text().splitlines()
        records[pid] = [r for r in map(json.loads, lines) if r["kernel"] == "weights"]
    assert {pid for pid, r in records.items() if r} == pids
    for pid, calls in records.items():
        assert sorted(r["entry"] for r in calls) == sorted(
            s["entry"] for s in shipped if s["pid"] == pid
        )
        assert {(r["impl"], r["path"], r["error"]) for r in calls} == {
            (impl, path, None)
        }


def test_dask_workers_run_weights_fast(run_python, tmp_path):
    trace = tmp_path / "trace"
    kernels = {"selection": "weights=fast", "trace": str(trace)}
    _check(_run(run_python, tmp_path, kernels), trace, "fast", "fast")


def test_dask_workers_run_weights_gpu(device, run_python, tmp_path):
    trace = tmp_path / "trace"
    kernels = {
        "selection": "weights=gpu",
        "gpu_min_size": {"weights": 0},
        "gpu_memory_limit": 2**30,
        "trace": str(trace),
    }
    _check(_run(run_python, tmp_path, kernels), trace, "gpu", "gpu")
