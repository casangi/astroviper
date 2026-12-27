"""``dft=gpu`` in Dask workers (GD4 §9's ``test_dft_gpu_dask.py``), through the
kernels parameter (``test_dft_fast_dask.py``'s pattern): each worker task
calls the entry that ``resolve(kernels, "dft", "dft_predict")`` gives for
``kernels = {"selection": "dft=gpu", "gpu_min_size": {"dft": 0},
"gpu_memory_limit": <limit>, "trace": <a directory of its own>}``, a value
shipped with the task, with keyword arguments, on arrays made in the driver
(a worker process receives them pickled, at whatever offsets Dask's frames
give them: misaligned ones are read through aligned copies).

Two clusters of 2 workers x 2 threads, each in a fresh interpreter whose
values come through argv (the trace directory, the memory limit, the cluster
kind, Dask's local directory; no environment read): a
``distributed.LocalCluster`` in the driver's process (``processes=False``),
and one of worker processes started by spawn (``dask.config.set``; CUDA does
not survive a fork). The tasks run one at a time, so that no call finds the
device busy.

* w != 0 (a 5 % sparse model: engine R by L3b's rule): every trace line is
  ``"gpu"``, and each result is bitwise the driver's in-process reference.
* w = 0: every trace line is ``"gpu_s"`` (path S on the GPU, L4b), and each
  result is bitwise ``dft=fast``'s in the driver.

The tests skip without CuPy, a device or distributed.
"""

import json

import pytest

from astroviper._kernels.gpu import _runtime

pytest.importorskip("distributed", reason="distributed is not installed")
pytest.importorskip(
    "astroviper._kernels.fast.dft._dft_fast_ext",
    reason="fast DFT module not built",
    exc_type=ModuleNotFoundError,
)

#: The device memory that every GPU call may use (and CuPy's pool limit in
#: the gates' sessions).
LIMIT = 6442450944

#: argv: the trace directory, the memory limit, the cluster kind ("threads"
#: or "spawn") and Dask's local directory.
DRIVER = r"""
import json
import os
import sys

import dask
import distributed
import numpy as np

from astroviper._kernels.fast import dft as fastdft
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp import (
    _direct_fourier_transform_ext as reference,
)

trace, limit, kind, local = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]


def predict(arrays, initial, kernels):
    import os

    import numpy as np

    from astroviper._kernels import resolve

    vis = np.array(initial)  # a writable vis_data of the worker's
    resolve(kernels, "dft", "dft_predict")(
        **arrays, vis_data=vis, processing_function_threads=2
    )
    aligned = all(a.flags.aligned for a in arrays.values())
    return vis, aligned, os.getpid()


def case(seed, w):
    rng = np.random.default_rng(seed)
    n = 48
    l = np.array([(i - n // 2) * -2e-5 for i in range(n)])
    uvw = rng.uniform(-1e3, 1e3, (3, 40, 3))
    if not w:
        uvw[..., 2] = 0.0
    arrays = {
        "model": rng.uniform(-1e-3, 1e-3, (2, 1, 2, n, n)),
        "uvw": uvw,
        "frequency_coord": np.array([1.0e11, 1.1e11]),
        "frequency_map": np.zeros(2, np.int64),
        "time_map": np.array([0, 1, 1], np.int64),
        "pol_map": np.arange(2, dtype=np.int64),
        "l": l,
        "m": -l,
    }
    if w:  # 95 % of the pixels zeroed: engine R by L3b's rule, the path "gpu" (a dense
        # plane on these centred l, m takes engine O, which dft=gpu leaves to dft=fast)
        arrays["model"] *= rng.uniform(size=(n, n)) < 0.05
    initial = np.full((3, 40, 2, 2), 0.25 - 0.5j)
    initial[1, 7, 0, 1] = complex(np.nan, 1.0)
    expected = initial.copy()
    run = reference.dft_predict if w else fastdft.dft_predict
    run(**arrays, vis_data=expected, processing_function_threads=2)
    return arrays, initial, expected


cases = {True: case(1, True), False: case(2, False)}
dask.config.set({"distributed.worker.multiprocessing-method": "spawn"})
assert kind in ("threads", "spawn"), kind
cluster = distributed.LocalCluster(
    n_workers=2,
    threads_per_worker=2,
    processes=kind == "spawn",
    dashboard_address=None,
    local_directory=local,
    memory_limit="2GiB" if kind == "spawn" else 0,  # in-process: the driver's own
)
client = distributed.Client(cluster)
results = []
try:
    workers = sorted(client.scheduler_info()["workers"])
    tasks = [(w, address) for w in (True, False) for address in workers]
    for index, (w, address) in enumerate(tasks):
        arrays, initial, expected = cases[w]
        kernels = {
            "selection": "dft=gpu",
            "gpu_min_size": {"dft": 0},
            "gpu_memory_limit": limit,
            "trace": os.path.join(trace, str(index)),
        }
        future = client.submit(
            predict, arrays, initial, kernels,
            workers=[address], allow_other_workers=False, pure=False,
        )
        vis, aligned, pid = future.result()
        results.append({
            "index": index, "w": w, "worker": address, "pid": pid, "aligned": aligned,
            "bitwise": vis.tobytes() == expected.tobytes(),
        })
finally:
    client.close()
    cluster.close()
print("RESULT", json.dumps({"driver": os.getpid(), "workers": workers, "results": results}))
"""


@pytest.fixture(scope="module")
def device():
    pytest.importorskip("cupy", reason="CuPy is not installed")
    try:
        return _runtime.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


@pytest.mark.parametrize("cluster", ("threads", "spawn"))
def test_dask_workers_run_dft_gpu(device, run_python, tmp_path, request, cluster):
    trace, local = tmp_path / "trace", tmp_path / "dask"
    output = run_python(
        "-c", DRIVER, str(trace), str(LIMIT), cluster, str(local), timeout=600
    )
    result = json.loads(output.rpartition("RESULT ")[2])
    results = result["results"]
    # whether the shipped arrays arrived aligned, in a junit XML
    request.node.user_properties.append(("aligned", [r["aligned"] for r in results]))
    assert len(result["workers"]) == 2 and len(results) == 4
    assert {(r["w"], r["worker"]) for r in results} == {
        (w, address) for w in (True, False) for address in result["workers"]
    }
    pids = {r["pid"] for r in results}
    if cluster == "threads":
        assert pids == {result["driver"]}
    else:
        assert len(pids) == 2 and result["driver"] not in pids
    for r in results:
        assert r["bitwise"], r
        (path,) = (trace / str(r["index"])).glob("kernels-*.jsonl")
        (line,) = path.read_text().splitlines()
        record = json.loads(line)
        assert (record["kernel"], record["impl"], record["error"]) == (
            "dft",
            "gpu",
            None,
        )
        assert record["pid"] == r["pid"]
        assert record["path"] == ("gpu" if r["w"] else "gpu_s"), record
