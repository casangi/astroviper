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
for calls this small), and the three entries (complex128) on a case of
43,200 samples (support 7, 2 polarizations), which the cap leaves on 2
threads, so that a team of the fast path (its start barrier, block barriers
and band tickets) runs inside a Dask worker; it submits them to each worker.
For those three a worker also runs each call through the private entry
``_grid_blocked`` on fresh outputs, which reports its threads (2) and gives
the same bits. Dask can hand a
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
    from astroviper._kernels.fast.grid import ISA, _grid_fast_ext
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
    for (entry, names, shipped_args, kwargs, team), moved in [
        (call, moved) for call in calls for moved in (False, True)
    ]:
        args = list(shipped_args)
        if entry != "anti_alias_degrid":
            written, offsets = [0, 1], {0: None, 1: None}
        else:
            written, offsets = [1], {0: 5, 1: 3}
        for i, offset in offsets.items():
            args[i] = native(args[i], offset)
        inputs = [
            i for i, a in enumerate(args) if i not in written and isinstance(a, np.ndarray)
        ]
        if moved:  # the inputs at odd byte offsets, as Dask may hand them
            for i in inputs:
                args[i] = native(args[i], 1 + 2 * (i % 4))
        before = {i: args[i].tobytes() for i in inputs}
        getattr(gridder, entry)(*args, **kwargs)
        blocked = None
        if team:  # the same call on fresh outputs through the private entry
            again = list(args)
            for i in written:
                again[i] = native(shipped_args[i], offsets[i])
            path, stats = _grid_fast_ext._grid_blocked(entry, *again, **kwargs)
            blocked = {"path": path, "threads": stats["threads"],
                       "outputs": [again[i].copy() for i in written]}
        done.append({
            "outputs": [args[i].copy() for i in written],
            "blocked": blocked,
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
# n * n_pol * S^2 >> 21 == 2: the cap leaves these calls on 2 threads
team_case = gc.random_case(
    20261132, "mixed", support=7, oversampling=100, interpolation=1,
    plane=(64, 64), rows=(4, 2700, 4, 2),
)
assert team_case.samples == 43200 and (43200 * 2 * 7**2) >> 21 == 2
TEAM_VARIANTS = [(GRID, c128, c128), (UV, c128, c128), (DEGRID, c128, c128)]
calls, expected = [], []
for (entry, grid_dtype, vis_dtype), source, team in [
    *((v, case, False) for v in VARIANTS), *((v, team_case, True) for v in TEAM_VARIANTS)
]:
    call = source.call(entry, grid_dtype, vis_dtype, threads=2)
    names = [p for p in gc.PARAMETERS[entry] if p in call.values][: len(call.args)]
    calls.append((entry, names, call.args, call.kwargs, team))
    reference = source.call(entry, grid_dtype, vis_dtype, threads=2)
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
            "team": [  # the private entry's path, threads and bits, team calls only
                [d["blocked"]["path"], d["blocked"]["threads"], all(
                    gc.same_bits(a, b, nan_payload=False)
                    for a, b in zip(d["blocked"]["outputs"], e)
                )]
                for d, e in zip(done, twice, strict=True) if d["blocked"] is not None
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
entries = [v[0] for v in VARIANTS + TEAM_VARIANTS for _ in range(2)]
result = {"driver": os.getpid(), "entries": entries, "workers": workers}
print("RESULT", json.dumps(result))
"""


def _cpus():
    """The CPUs of this process's affinity mask, as the fast path counts them
    (where Python cannot read the mask, the CPU count)."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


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
    team_threads = min(2, _cpus())
    for worker in workers:
        assert all(worker["bitwise"]), worker
        # the 43,200-sample calls (as shipped, then moved) on a team of 2
        assert worker["team"] == [["fast", team_threads, True]] * 6, worker["team"]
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
