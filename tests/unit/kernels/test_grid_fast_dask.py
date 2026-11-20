"""The fast gridder and degridder in Dask workers: a 2-worker ToolVIPER
``local_client`` under ``ASTROVIPER_KERNELS=grid=fast`` with the trace, in a
subprocess (one cluster per process).

The driver makes the calls of one random case (2,000 samples of 2
polarizations on 64 x 64 planes, support 7, NaN, infinite and zero data
included): ``anti_alias_grid`` on complex128 and complex64 grids with
complex128 and complex64 visibilities (user decision U3),
``anti_alias_grid_uv_sampling`` on both grids and ``anti_alias_degrid`` on
three grid x visibility dtype pairs, each with
``processing_function_threads=2`` (which the thread cap by work makes one
for calls this small), and submits them to each worker. Dask can hand a
worker the arrays it ships as views of the frames it received, at arbitrary
offsets, which the fast path reads in place: a worker makes each call twice,
on the inputs as they arrived and on copies of them at odd byte offsets of
buffers (the test prints the inputs that each call read misaligned).

A worker makes the grids and its outputs as a task does, with NumPy's own
dtype descriptors: unpickling copies a descriptor, and the reference binding
tests a grid's dtype (and the degrid's vis_data's) by identity with NumPy's,
so that it raises on a grid shipped as it arrived (and the fast path
declines it). The gridders' grid and normalization are fresh arrays
(aligned, as the fast path requires of them); the degrid's grid and
visibilities are copies at odd byte offsets of buffers (read and written at
any alignment). A worker calls the entries through the hooked shim, and its
outputs are those of the driver's ``grid=ref1`` run of the same calls (the
reference at one thread), NaN-aware bit for bit, its inputs unchanged.
Every gridder call in the workers' trace files has impl ``fast`` and path
``fast``; none declines, and the driver traces none. The test runs the
workers under the instruction set of its own session
(``ASTROVIPER_KERNELS_ISA``, if set, is passed on).
"""

import json
import os
import socket
from pathlib import Path

import pytest

pytest.importorskip(
    "astroviper._kernels.fast.grid._grid_fast_ext",
    reason="fast gridder module not built",
)

from astroviper._kernels.fast.grid import ISA  # noqa: E402

DRIVER = """
import json, os, sys
import numpy as np
from toolviper.dask.client import local_client

sys.path.insert(0, sys.argv[1])
from tests.unit.kernels import grid_cases as gc
from astroviper._kernels import impl


def run_calls(calls):
    import os
    import numpy as np
    from astroviper._kernels.fast.grid import ISA
    from astroviper.processing_functions.imaging.gridders import (
        anti_alias_grid_cpp as gridder,
    )

    def native(array, offset=None):
        # A copy with NumPy's own descriptor of its dtype, which the reference
        # binding requires of a grid (and of the degrid's vis_data) by
        # identity, where unpickling copies it; with an offset, at that byte
        # offset of a buffer (misaligned).
        dtype = np.dtype(array.dtype.type)
        if offset is None:
            copy = np.empty(array.shape, dtype)
        else:
            buffer = np.zeros(array.nbytes + 8, np.uint8)
            copy = buffer[offset : offset + array.nbytes].view(dtype)
            copy = copy.reshape(array.shape)
        copy[...] = array
        return copy

    done = []
    for (entry, names, shipped_args, kwargs), moved in [
        (call, moved) for call in calls for moved in (False, True)
    ]:
        args = list(shipped_args)
        if entry != "anti_alias_degrid":
            written = [0, 1]
            args[0], args[1] = native(args[0]), native(args[1])
        else:
            written = [1]
            args[0], args[1] = native(args[0], 5), native(args[1], 3)
        inputs = [
            i for i, a in enumerate(args) if i not in written and isinstance(a, np.ndarray)
        ]
        if moved:  # the inputs at odd byte offsets, as Dask may hand them
            for i in inputs:
                args[i] = native(args[i], 1 + 2 * (i % 4))
        before = {i: args[i].tobytes() for i in inputs}
        getattr(gridder, entry)(*args, **kwargs)
        done.append({
            "outputs": [args[i].copy() for i in written],
            "output_aligned": [bool(args[i].flags.aligned) for i in written],
            "inputs_unchanged": all(args[i].tobytes() == before[i] for i in inputs),
            "inputs": sorted(names[i] for i in inputs),
            "misaligned_inputs": sorted(names[i] for i in inputs if not args[i].flags.aligned),
        })
    return done, ISA, os.getpid()


c64, c128 = np.complex64, np.complex128
GRID, UV, DEGRID = gc.ENTRIES
VARIANTS = [
    (GRID, c128, c128), (GRID, c128, c64), (GRID, c64, c64),
    (UV, c128, c128), (UV, c64, c128),
    (DEGRID, c128, c128), (DEGRID, c64, c128), (DEGRID, c64, c64),
]
case = gc.random_case(
    20261126, "mixed", support=7, oversampling=100, interpolation=1,
    plane=(64, 64), rows=(2, 250, 4, 2),
)
assert case.samples == 2000
calls, expected = [], []
for entry, grid_dtype, vis_dtype in VARIANTS:
    call = case.call(entry, grid_dtype, vis_dtype, threads=2)
    names = [p for p in gc.PARAMETERS[entry] if p in call.values][: len(call.args)]
    calls.append((entry, names, call.args, call.kwargs))
    reference = case.call(entry, grid_dtype, vis_dtype, threads=2)
    with np.errstate(all="ignore"):
        reference.run(impl("grid", entry, "ref1"))
    expected.append([reference.values[name] for name in gc.WRITTEN[entry]])

work = os.environ["WORK_DIR"]
client = local_client(
    cores=2, memory_limit="1GiB", dask_local_dir=os.path.join(work, "dask"),
    dashboard_address=None,
)
try:
    workers = []
    for address in sorted(client.scheduler_info()["workers"]):
        future = client.submit(
            run_calls, calls, workers=[address], allow_other_workers=False, pure=False,
        )
        done, isa, pid = future.result()
        twice = [e for e in expected for _ in range(2)]  # as shipped, then moved
        workers.append({
            "pid": pid,
            "isa": isa,
            "bitwise": [
                all(gc.same_bits(a, b, nan_payload=False) for a, b in zip(d["outputs"], e))
                for d, e in zip(done, twice, strict=True)
            ],
            "output_aligned": [d["output_aligned"] for d in done],
            "inputs_unchanged": [d["inputs_unchanged"] for d in done],
            "inputs": [d["inputs"] for d in done],
            "misaligned_inputs": [d["misaligned_inputs"] for d in done],
        })
finally:
    cluster = client.cluster
    client.close()
    cluster.close()
entries = [v[0] for v in VARIANTS for _ in range(2)]
result = {"driver": os.getpid(), "entries": entries, "workers": workers}
print("RESULT", json.dumps(result))
"""


def test_dask_workers_run_the_fast_gridder(run_python, tmp_path):
    trace = tmp_path / "trace"
    isa = {k: os.environ[k] for k in ("ASTROVIPER_KERNELS_ISA",) if os.environ.get(k)}
    root = str(Path(__file__).parents[3])
    out = run_python(
        "-c",
        DRIVER,
        root,
        ASTROVIPER_KERNELS="grid=fast",
        ASTROVIPER_KERNELS_TRACE=str(trace),
        WORK_DIR=str(tmp_path),
        **isa,
    )
    result = json.loads(out.rpartition("RESULT ")[2])
    workers, entries = result["workers"], result["entries"]
    for worker in workers:  # the inputs that each call read misaligned
        misaligned = zip(entries, worker["misaligned_inputs"], strict=True)
        print(worker["pid"], list(misaligned))
    assert len({w["pid"] for w in workers}) == len(workers) == 2
    assert {w["isa"] for w in workers} == {ISA}  # this session's instruction set
    degrid = [i for i, e in enumerate(entries) if e == "anti_alias_degrid"]
    for worker in workers:
        assert all(worker["bitwise"]), worker
        assert all(worker["inputs_unchanged"]), worker
        assert [worker["output_aligned"][i] for i in degrid] == [[False]] * len(degrid)
        assert all("grid" in worker["misaligned_inputs"][i] for i in degrid)
        # every second call: every input array misaligned
        assert worker["misaligned_inputs"][1::2] == worker["inputs"][1::2]
    host = socket.gethostname()
    records = {}  # pid -> gridder records of that process
    for path in trace.glob(f"kernels-{host}-*.jsonl"):
        pid = int(path.stem.rpartition("-")[2])
        lines = path.read_text().splitlines()
        records[pid] = [r for r in map(json.loads, lines) if r["kernel"] == "grid"]
    assert {w["pid"] for w in workers} == {pid for pid, r in records.items() if r}
    for worker in workers:
        calls = records[worker["pid"]]
        assert [r["entry"] for r in calls] == entries
        assert {(r["impl"], r["path"], r["error"]) for r in calls} == {
            ("fast", "fast", None)
        }
