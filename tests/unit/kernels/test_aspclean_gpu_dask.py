"""T10 (asp-gpu DESIGN §11): asp=gpu in a Dask worker.

A driver in a subprocess starts a ``LocalCluster`` of one spawned worker
process (``processes=True``, multiprocessing method ``spawn``: CUDA does not
survive a fork) with 2 threads, and one with 6. The worker runs node tasks:
each gets an image dataset made in the driver (two channels of a point sky
under a Gaussian PSF, a disk mask; the fused threshold above the peak makes
the Hogbom runs long) and runs ``deconvolve(algorithm="asp")`` on it, the
production path to ``aspclean.clean_cube``, in place, with ``kernels`` asp=gpu
with the floor at 0 and the trace; the driver's own runs take asp=ref and the
trace (both values in the driver's arguments). Dask rebuilds the arrays it ships as views
of the frames it received, so the PSF and the mask may arrive misaligned (they
are read in place; the residual, which the task writes, is copied first).

First one task runs alone, with ``processing_function_threads`` = the worker's
threads, so both planes hold slots at once; then one task per worker thread is
submitted at once, each at one thread: the process runs one GPU call at a time
(``_runtime.claim``), so the calls that find the device held do not wait but
run on asp=fast (``reason="device_busy"``). Every task's residual, model and
``ImagingDict`` are the driver's asp=ref run on the same dataset at the same
thread count, bit for bit; every Asp record of the worker's trace has impl
``gpu``, the lone task's path ``"gpu"`` and each concurrent one's ``"gpu"`` or
``"routed"`` with ``device_busy``, at least one ``"gpu"``; the driver's records
are the reference's. Each device call's ``device_s`` is above 0 and below
its wall (the wall includes the GIL wait of a busy worker, DESIGN §17); the
alignment each array arrived with is recorded per task, for a failure's
message. Without CuPy or a CUDA device the test skips.

The driver runs with one BLAS thread, as Dask's nanny starts its workers
(``distributed.nanny.pre-spawn-environ``, whose BLAS settings the driver
reports): ``deconvolve``'s residual statistics sum squares with ``np.dot``,
whose last bit depends on the BLAS thread count (``rms_in_mask`` one ulp apart
otherwise, with the residual and the model the same bits).
"""

import json
import socket

import pytest

pytest.importorskip(
    "astroviper._kernels.fast.aspclean._aspclean_dev_ext",
    reason="asp=gpu's host module not built",
)


@pytest.fixture(scope="module")
def device():
    """The GPU of this process (the worker needs one): skips without CuPy or
    a CUDA device."""
    from astroviper._kernels.gpu import aspclean

    try:
        return aspclean.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


DRIVER = """
import json, os, sys
import dask
import numpy as np
import xarray as xr
from distributed import Client, LocalCluster

from astroviper.processing_functions.imaging.deconvolution import deconvolve

THREADS, WORK = int(sys.argv[1]), sys.argv[2]
REFERENCE, GPU = json.loads(sys.argv[3]), json.loads(sys.argv[4])  # the driver's, the worker's kernels
N, CHANNELS = 192, 2


def dataset(seed):
    # Two channels of a point sky under a Gaussian PSF, a disk mask (float64, so asp_clean passes it on as is).
    yy, xx = np.mgrid[0:N, 0:N]
    psf = np.exp(-((xx - N // 2) ** 2 + (yy - N // 2) ** 2) / 8.0)
    kernel = np.fft.rfft2(np.fft.ifftshift(psf))
    rng = np.random.default_rng(seed)
    planes = []
    for _ in range(CHANNELS):
        sky = np.zeros((N, N))
        ys, xs = rng.integers(N // 5, N - N // 5, (2, 24))
        np.add.at(sky, (ys, xs), rng.uniform(2e-3, 1e-2, 24))
        noise = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((N, N))) * kernel, (N, N))
        planes.append(np.fft.irfft2(np.fft.rfft2(sky) * kernel, (N, N)) + 2e-5 * noise / noise.std())
    shape = (1, CHANNELS, 1, N, N)
    disk = ((xx - N // 2) ** 2 + (yy - N // 2) ** 2 < (0.4 * N) ** 2).astype(np.float64)
    dims = ["time", "frequency", "polarization", "l", "m"]
    xds = xr.Dataset(
        {
            "RESIDUAL": (dims, np.stack(planes).reshape(shape)),
            "POINT_SPREAD_FUNCTION": (dims, np.ascontiguousarray(np.broadcast_to(psf, shape))),
            "MASK_RESIDUAL": (dims, np.ascontiguousarray(np.broadcast_to(disk, shape))),
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": (dims[:3], np.full(shape[:3], 0.2)),
        },
        coords={"time": [0.0], "frequency": 1.0e9 + 1.0e6 * np.arange(CHANNELS), "polarization": ["I"],
                "l": np.linspace(-0.01, 0.01, N), "m": np.linspace(-0.01, 0.01, N)},
    )
    xds.attrs["data_groups"] = {"residual": {
        "sky": "RESIDUAL", "point_spread_function": "POINT_SPREAD_FUNCTION",
        "max_sidelobe_point_spread_function": "MAX_SIDELOBE_POINT_SPREAD_FUNCTION", "mask": "MASK_RESIDUAL"}}
    peak = float(np.abs(xds["RESIDUAL"].values[..., disk > 0.99]).max())
    params = {"gain": 0.3, "max_iter": 150, "threshold": 1e-7, "asp_fused_threshold": 2.0 * peak}
    return xds, params


def node_task(xds, params, threads, kernels):
    # The node task of a worker: the model update of its dataset, in place.
    import os
    import threading
    import time

    from astroviper.processing_functions.imaging.deconvolution import deconvolve

    aligned = {name: bool(xds[name].values.flags.aligned) for name in xds.data_vars}
    xds["RESIDUAL"] = xds["RESIDUAL"].copy(deep=True)  # written in place: a writeable copy of what Dask delivered
    t0 = time.time()
    imaging_dict = deconvolve(xds, algorithm="asp", deconvolve_params=params,
                              processing_function_threads=threads, kernels=kernels)
    return {"residual": xds["RESIDUAL"].values, "model": xds["SKY_MODEL"].values,
            "imaging": imaging_dict.data, "aligned": aligned, "pid": os.getpid(),
            "thread": threading.get_ident(), "t_start": t0, "t_end": time.time()}


def same(a, b):
    # The same values with the same types, numbers and arrays byte for byte.
    if type(a) is not type(b):
        return False
    if isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in b)
    if isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(b, (np.ndarray, np.generic, bool, int, float, complex)):
        a, b = np.asarray(a), np.asarray(b)
        return (a.dtype, a.shape) == (b.dtype, b.shape) and a.tobytes() == b.tobytes()
    return a == b


def expected(seed, threads):
    xds, params = dataset(seed)
    imaging_dict = deconvolve(xds, algorithm="asp", deconvolve_params=params, processing_function_threads=threads,
                              kernels=REFERENCE)
    return {"residual": xds["RESIDUAL"].values, "model": xds["SKY_MODEL"].values, "imaging": imaging_dict.data}


def check(got, want):
    return {"bitwise": all(same(got[k], want[k]) for k in want), "pid": got["pid"], "aligned": got["aligned"],
            "thread": got["thread"], "t_start": got["t_start"], "t_end": got["t_end"],
            "iterations": int(sum(sum(entry["iter_done"]) for entry in want["imaging"].values()))}


dask.config.set({"distributed.worker.multiprocessing-method": "spawn"})
cluster = LocalCluster(
    n_workers=1, threads_per_worker=THREADS, processes=True, dashboard_address=None,
    local_directory=os.path.join(WORK, "dask"), memory_limit="4GiB",
)
client = Client(cluster)
try:
    (address,) = client.scheduler_info()["workers"]
    submit = dict(workers=[address], allow_other_workers=False, pure=False)
    # the BLAS settings the nanny gives the worker's process at its start
    worker_blas = client.run(lambda: {k: str(v) for k, v in dask.config.get(
        "distributed.nanny.pre-spawn-environ").items() if k.endswith("_NUM_THREADS")})
    alone = check(client.submit(node_task, *dataset(0), THREADS, GPU, **submit).result(), expected(0, THREADS))
    futures = [client.submit(node_task, *dataset(seed), 1, GPU, **submit) for seed in range(1, THREADS + 1)]
    together = [check(f.result(), expected(seed, 1)) for seed, f in zip(range(1, THREADS + 1), futures)]
finally:
    client.close()
    cluster.close()
print("RESULT", json.dumps({"driver": os.getpid(), "alone": alone, "together": together,
                           "worker_blas": list(worker_blas.values()),
                           "method": dask.config.get("distributed.worker.multiprocessing-method")}))
"""


#: One BLAS thread in the driver, as in Dask's workers (see the docstring).
ONE_BLAS_THREAD = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


@pytest.mark.parametrize("threads", [2, 6], ids=lambda t: f"1x{t}")
def test_a_node_task_in_a_spawned_worker_is_the_reference(
    device, run_python, tmp_path, threads
):
    """T10 at one worker of ``threads`` threads: bitwise asp=ref, path "gpu"
    for the lone task and "gpu" or "device_busy" for the concurrent ones."""
    trace = tmp_path / "trace"
    reference = {"selection": "asp=ref", "trace": str(trace)}
    gpu = {"selection": "asp=gpu", "gpu_min_size": {"asp": 0}, "trace": str(trace)}
    out = run_python(
        "-c",
        DRIVER,
        str(threads),
        str(tmp_path),
        json.dumps(reference),
        json.dumps(gpu),
        timeout=600,
        **ONE_BLAS_THREAD,
    )
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result["method"] == "spawn"
    assert result["worker_blas"] == [ONE_BLAS_THREAD]
    tasks = [result["alone"], *result["together"]]
    assert len(tasks) == threads + 1
    assert all(t["bitwise"] for t in tasks), tasks
    assert all(t["iterations"] > 0 for t in tasks)
    (worker,) = {t["pid"] for t in tasks}
    assert worker != result["driver"]
    # the concurrent tasks ran in the worker's threads at once
    assert len({t["thread"] for t in result["together"]}) == threads
    assert max(t["t_start"] for t in result["together"]) < min(
        t["t_end"] for t in result["together"]
    )
    host = socket.gethostname()
    records = {}  # pid -> Asp records of that process, in call order
    for path in trace.glob(f"kernels-{host}-*.jsonl"):
        pid = int(path.stem.rpartition("-")[2])
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        records[pid] = sorted(
            (r for r in lines if r["kernel"] == "asp"), key=lambda r: r["t_start"]
        )
    assert records.keys() == {result["driver"], worker}
    driver = records[result["driver"]]
    assert len(driver) == threads + 1
    assert {(r["entry"], r["impl"], r["path"], r["error"]) for r in driver} == {
        ("clean_cube", "ref", "ref", None)
    }
    first, *others = records[worker]
    assert len(others) == threads
    assert all(
        (r["entry"], r["impl"], r["error"]) == ("clean_cube", "gpu", None)
        for r in records[worker]
    )
    assert first["path"] == "gpu" and first["slots"] == 2, first
    assert first["device_planes"] == 2 and first["device_iterations"] > 0, first
    paths = [(r["path"], r.get("reason")) for r in others]
    assert set(paths) <= {("gpu", None), ("routed", "device_busy")}, paths
    assert ("gpu", None) in paths
    for r in records[worker]:
        if r["path"] == "gpu":
            assert r["replays"] == 0 and 0 < r["device_s"] < r["wall_s"], r
