"""Paths S and B in Dask workers: a 2-worker ToolVIPER ``local_client`` under
``ASTROVIPER_KERNELS=dft=fast`` with the trace, in a subprocess (one cluster
per process).

* A predict submitted to each worker with a 128 x 128 model made in the
  driver: Dask deserialises the arrays it ships as views of the frames it
  received, at arbitrary offsets (misaligned), which path S reads through
  aligned copies; each worker's result is the driver's, bit for bit.
* A 64 x 64 sky-image simulate with ``uvw_params={"w_term": False}``: its DFT
  calls run in the workers on the image they load.

Every DFT call of the workers' trace files takes path S, none declines.

The ``w_term=True`` variant runs the same driver with w != 0 in the shipped
predicts and ``uvw_params={"w_term": True}`` in the simulate, once under
``dft=fast`` and once with ``ASTROVIPER_KERNELS`` unset (the reference arm):
every DFT call of the workers takes path B. The driver's ``decide()`` names
engine O for the shipped predict's dense centred model (the engine rule's),
whose worker results are bitwise the driver's (engine O invariant across
processes and misaligned frames); against the reference arm the shipped
predict is within the triangle of (1_O) and engine R's bound, computed in
NumPy (test_dft_fast_o.py's ``_triangle_violations``), and the simulated
``VISIBILITY`` within 1e-10 of the largest reference value (the w term itself
is about 2e-4 of it), both arms finite and non-zero.
"""

import json
import socket

import numpy as np
import pytest

from tests.unit.kernels.test_dft_fast_o import _triangle_violations

pytest.importorskip(
    "astroviper._kernels.fast.dft._dft_fast_ext", reason="fast DFT module not built"
)

DRIVER = """
import hashlib, json, os
import numpy as np
from astropy.coordinates import SkyCoord
from toolviper.dask.client import local_client
from xradio.image import make_empty_sky_image, write_image
from xradio.measurement_set import open_processing_set

import astroviper.distributed_applications as distributed_applications
from astroviper._kernels.fast.dft import _dft_fast_ext as fast_ext
from astroviper.processing_functions.imaging.gridders import direct_fourier_transform_cpp as shim
from astroviper.utils.beam_models import airy_disk_model
from astroviper.utils.telescope_layout import read_telescope_layout


def predict(model, uvw, frequency, maps, l, m):
    import os
    import numpy as np
    from astroviper.processing_functions.imaging.gridders import (
        direct_fourier_transform_cpp as shim,
    )
    vis = np.zeros(uvw.shape[:2] + (frequency.size, maps[2].size), np.complex128)
    shim.dft_predict(model, vis, uvw, frequency, *maps, l, m)
    return vis, bool(model.flags.aligned), os.getpid()


w_term = os.environ["W_TERM"] == "1"
rng = np.random.default_rng(0)
n = 128
l = np.array([(i - n // 2) * -2e-5 for i in range(n)])
m = np.array([(j - n // 2) * 2e-5 for j in range(n)])
model = np.ascontiguousarray(np.broadcast_to(rng.uniform(0, 1e-3, (n, n)), (1, 1, 2, n, n)))
uvw = rng.uniform(-1e3, 1e3, (3, 40, 3))
if not w_term:
    uvw[..., 2] = 0.0
frequency = np.array([1e11])
maps = (np.zeros(1, np.int64), np.zeros(3, np.int64), np.arange(2, dtype=np.int64))
expected = np.zeros((3, 40, 1, 2), np.complex128)
shim.dft_predict(model, expected, uvw, frequency, *maps, l, m)
path, engines = fast_ext.decide(model, expected, uvw, frequency, *maps, l, m)

center = SkyCoord(ra="19h59m28.5s", dec="+40d44m01.5s", frame="fk5")
phase_center = np.array([[center.ra.rad, center.dec.rad]])
arcsec = np.pi / (180 * 3600)
image = make_empty_sky_image(
    phase_center=phase_center[0], image_size=[64, 64],
    cell_size=[-10 * arcsec, 10 * arcsec], frequency_coords=[3.2e9],
    pol_coords=["I"], time_coords=[0],
)
sky = np.zeros((1, 1, 1, 64, 64))
sky[0, 0, 0, 24:40, 20:44] = rng.uniform(0, 1e-3, (16, 24))
image["SKY"] = (("time", "frequency", "polarization", "l", "m"), sky)
work = os.environ["WORK_DIR"]
np.savez(
    os.path.join(work, "shipped.npz"), model=model, uvw=uvw, frequency_coord=frequency,
    frequency_map=maps[0], time_map=maps[1], pol_map=maps[2], l=l, m=m, vis=expected,
)
write_image(image, os.path.join(work, "model.img.zarr"), out_format="zarr", overwrite=True)

client = local_client(
    cores=2, memory_limit="1GiB", dask_local_dir=os.path.join(work, "dask"),
    dashboard_address=None,
)
try:
    shipped = []
    for address in sorted(client.scheduler_info()["workers"]):
        future = client.submit(
            predict, model, uvw, frequency, maps, l, m,
            workers=[address], allow_other_workers=False, pure=False,
        )
        vis, aligned, pid = future.result()
        shipped.append({"pid": pid, "aligned": aligned,
                        "bitwise": vis.tobytes() == expected.tobytes()})
    simulated = distributed_applications.simulation.simulate_processing_set(
        ps_store=os.path.join(work, "sim.ps.zarr"),
        antenna_xds=read_telescope_layout("vla.d", antenna_selection=list(range(8))),
        time_params={"time_start": "2019-10-03T19:00:00.000", "time_delta": 1800.0,
                     "n_samples": 4},
        frequency_params={"freq_start": 3e9, "freq_delta": 0.2e9, "n_channels": 3,
                          "channel_width": 1e7, "spectral_window_name": "SBand"},
        polarization=["RR", "LL"],
        point_source_flux=None,
        point_source_ra_dec=None,
        sky_model_image=os.path.join(work, "model.img.zarr"),
        phase_center_ra_dec=phase_center,
        beam_models=[airy_disk_model("vla_nvss")],
        beam_model_map=np.zeros(8, int),
        n_time_chunks=2,
        n_frequency_chunks=3,
        uvw_params={"w_term": w_term},
        noise_params=None,
        overwrite=True,
    )
finally:
    cluster = client.cluster
    client.close()
    cluster.close()
xds = open_processing_set(os.path.join(work, "sim.ps.zarr"))[simulated["ms_name"]].ds
np.save(os.path.join(work, "visibility.npy"), xds.VISIBILITY.values)
print("RESULT", json.dumps({
    "driver": os.getpid(), "shipped": shipped,
    "expected": hashlib.sha256(expected.tobytes()).hexdigest(),
    "decide": [path, list(engines)],
    "max_abs_w": float(np.nanmax(np.abs(xds.UVW.values[..., 2]))),
}))
"""


def _worker_calls(trace, result):
    """The DFT trace records of the workers, checking that each shipped
    predict ran in a worker."""
    host = socket.gethostname()
    records = {}  # pid -> DFT records of that process
    for path in trace.glob(f"kernels-{host}-*.jsonl"):
        pid = int(path.stem.rpartition("-")[2])
        lines = path.read_text().splitlines()
        records[pid] = [r for r in map(json.loads, lines) if r["kernel"] == "dft"]
    workers = {pid: r for pid, r in records.items() if pid != result["driver"]}
    assert {s["pid"] for s in result["shipped"]} <= workers.keys()
    return [record for worker in workers.values() for record in worker]


def _run(run_python, work, w_term, **kernels):
    """The driver's RESULT, run in ``work`` with ``W_TERM`` and ``kernels``;
    each shipped predict ran in its own worker and gave the driver's bits."""
    work.mkdir(exist_ok=True)
    out = run_python(
        "-c", DRIVER, WORK_DIR=str(work), W_TERM=str(int(w_term)), **kernels
    )
    result = json.loads(out.rpartition("RESULT ")[2])
    shipped = result["shipped"]
    assert len({s["pid"] for s in shipped}) == len(shipped) == 2
    assert all(s["bitwise"] for s in shipped)
    return result


def test_dask_workers_take_path_s(run_python, tmp_path):
    trace = tmp_path / "trace"
    result = _run(
        run_python,
        tmp_path,
        False,
        ASTROVIPER_KERNELS="dft=fast",
        ASTROVIPER_KERNELS_TRACE=str(trace),
    )
    calls = _worker_calls(trace, result)
    assert result["decide"] == ["S", ["S"]]
    assert {(r["impl"], r["path"], r["error"]) for r in calls} == {("fast", "S", None)}
    assert len(calls) > len(result["shipped"])  # the simulate's calls ran there too


#: The shipped predict's arrays that shipped.npz holds besides its result.
SHIPPED = ("model", "uvw", "frequency_coord", "frequency_map", "time_map", "pol_map")
SHIPPED += ("l", "m")


def test_dask_workers_take_path_b_within_the_bounds_of_the_reference_arm(
    run_python, tmp_path
):
    """``w_term=True``: every worker call takes path B; the shipped predict's
    dense centred model takes engine O (decide), whose worker results are
    bitwise the driver's (checked in ``_run``) and within the triangle of
    (1_O) and engine R's bound of the reference arm's; the simulated
    VISIBILITY within 1e-10 of the reference arm's largest value."""
    trace = tmp_path / "trace"
    fast = _run(
        run_python,
        tmp_path / "fast",
        True,
        ASTROVIPER_KERNELS="dft=fast",
        ASTROVIPER_KERNELS_TRACE=str(trace),
    )
    ref = _run(run_python, tmp_path / "ref", True)  # ASTROVIPER_KERNELS unset
    assert fast["max_abs_w"] > 0 and ref["max_abs_w"] == fast["max_abs_w"]
    assert fast["decide"] == ref["decide"] == ["B", ["O"]]
    calls = _worker_calls(trace, fast)
    assert {(r["impl"], r["path"], r["error"]) for r in calls} == {("fast", "B", None)}
    assert len(calls) > len(fast["shipped"])  # the simulate's calls ran there too
    shipped = {arm: np.load(tmp_path / arm / "shipped.npz") for arm in ("fast", "ref")}
    call = {k: shipped["fast"][k] for k in SHIPPED}
    for k in SHIPPED:
        assert shipped["ref"][k].tobytes() == call[k].tobytes(), k
    v_o, v_ref = shipped["fast"]["vis"], shipped["ref"]["vis"]
    assert np.isfinite(v_o).all() and v_o.tobytes() != v_ref.tobytes()  # engine O ran
    assert _triangle_violations(call, v_o, v_ref) == 0
    vis = {arm: np.load(tmp_path / arm / "visibility.npy") for arm in ("fast", "ref")}
    assert vis["fast"].dtype == vis["ref"].dtype
    assert vis["fast"].shape == vis["ref"].shape
    for arm in ("fast", "ref"):
        assert np.isfinite(vis[arm]).all() and np.count_nonzero(vis[arm]) > 0, arm
    largest = np.abs(vis["ref"]).max()
    assert np.abs(vis["fast"] - vis["ref"]).max() <= 1e-10 * largest
