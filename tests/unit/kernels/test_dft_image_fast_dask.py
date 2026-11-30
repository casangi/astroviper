"""``dft_image=fast`` in Dask workers (dft-image-fast DESIGN 9.1 item 13).

One fresh interpreter, whose values (its work, Dask and trace directories)
arrive through its command line, simulates a small processing set (6 ALMA
antennas, 4 times, two channels 4 % apart, four linear correlations, a
polarized point source off centre, the w term on) and starts a ToolVIPER
``local_client`` of two worker processes, spawned, one thread each. The
selection is a ``kernels`` value, ``{"selection": "dft_image=fast", "trace":
<the trace directory>}``, which the interpreter gets with its command line
and hands to every task as an argument (the processing functions' ``kernels``
parameter, or ``resolve`` for a shipped call): no environment variable is
read or set, no cluster starts under one and no entry is rebound
(INTEGRATION_DFT_IMAGE_PARAMS 2.4 rule 5). Each worker runs, as tasks:

* :func:`image_products` of a 64 x 64 MT-MFS continuum residual update with
  two Taylor terms (``residual_update_continuum_single_field`` with the DFT:
  the Taylor PSFs by ``dft_image_uv_sampling``, the Taylor residuals by
  ``dft_image``, double precision) and of a 2-channel cube
  (``imaging_setup_single_field`` and ``residual_update_cube_single_field``
  with the DFT, single precision), on the true w and with w zeroed;
* :func:`shipped_call`: a ``dft_image`` and a ``dft_image_uv_sampling`` call
  of the shared corpus, whose arrays reach the task pickled (Dask's frames)
  and are pickled again there into buffers at odd addresses.

Every ``dft_image`` trace line of the workers says ``"I"`` (no decline, no
error), and every other kernel's ``ref``; each worker's DFT products are
those of the same calls in the driver process with the same value, bit for
bit, and with w zeroed the reference's (``kernels=None``); the misaligned
image and normalization of a shipped call are written in place with the
bits of the call in process. Cap: 4 GiB (guarded, as the other kernel
tests).
"""

import json
from pathlib import Path

import pytest

pytest.importorskip(
    "astroviper._kernels.fast.dft_image._dft_image_fast_ext",
    reason="fast DFT imager module not built",
)

SHIM = "astroviper.processing_functions.imaging.gridders.direct_fourier_transform_cpp"
ENTRIES = ("dft_image", "dft_image_uv_sampling")
DFT = {"type": "dft"}
PHASE_CENTER = (4.267, -0.4014257279586958)  # rad: 23 degrees south
CELL = 0.7 * 3.141592653589793 / (180 * 3600)
SIZE = 64
FREQUENCIES = (100e9, 104e9)
CORRELATIONS = ["XX", "XY", "YX", "YY"]
#: XX, XY, YX, YY of Stokes (1, 0.2, -0.1, 0.05) Jy, linear feeds.
FLUX = (1.2, -0.1 + 0.05j, -0.1 - 0.05j, 0.8)
#: The imaging products of a map task and the corpus calls shipped to a task.
PRODUCTS = ("continuum", "cube")
SHIPPED = ("complex64_mixed", "uv_float32_true")


# ----------------------------------------- helpers (driver and workers)
def digest(array):
    """dtype, shape and SHA-256 of the bytes of ``array``."""
    import hashlib

    import numpy as np

    array = np.ascontiguousarray(array)
    sha = hashlib.sha256(array.tobytes()).hexdigest()
    return f"{array.dtype.str}{list(array.shape)}{sha}"


def _empty_image(frequencies):
    from xradio.image import make_empty_sky_image

    return make_empty_sky_image(
        phase_center=list(PHASE_CENTER),
        image_size=[SIZE, SIZE],
        cell_size=[-CELL, CELL],
        frequency_coords=list(frequencies),
        pol_coords=CORRELATIONS,
        time_coords=[0],
        do_sky_coords=False,
    )


def simulate(work_dir):
    """The processing set of the module docstring, in ``work_dir``; returns
    its store."""
    import os

    import dask
    import numpy as np

    import astroviper.distributed_applications as distributed_applications
    from astroviper.utils.beam_models import airy_disk_model
    from astroviper.utils.coordinate_transforms import inverse_sin_project
    from astroviper.utils.telescope_layout import read_telescope_layout

    image = _empty_image(FREQUENCIES[:1])
    lm = np.array([image.l.values[SIZE // 2 + 13], image.m.values[SIZE // 2 - 9]])
    phase_center = np.array(PHASE_CENTER)
    antenna_xds = read_telescope_layout(
        "alma.cycle8.1", antenna_selection=list(range(6))
    )
    store = os.path.join(work_dir, "point.ps.zarr")
    with dask.config.set(scheduler="synchronous"):
        distributed_applications.simulation.simulate_processing_set(
            ps_store=store,
            antenna_xds=antenna_xds,
            time_params={
                "time_start": "2019-10-03T19:00:00.000",
                "time_delta": 600.0,
                "n_samples": 4,
            },
            frequency_params={
                "freq_start": FREQUENCIES[0],
                "freq_delta": FREQUENCIES[1] - FREQUENCIES[0],
                "n_channels": len(FREQUENCIES),
                "channel_width": 2e6,
            },
            polarization=CORRELATIONS,
            sky_components=[
                {
                    "kind": "point",
                    "flux": np.array(FLUX),
                    "ra_dec": inverse_sin_project(phase_center, lm),
                }
            ],
            phase_center_ra_dec=phase_center[None, :],
            beam_models=[airy_disk_model("alma")],
            beam_model_map=np.zeros(antenna_xds.sizes["antenna_name"], int),
            uvw_params={"w_term": True},
            n_time_chunks=1,
            n_frequency_chunks=1,
            overwrite=True,
        )
    return store


def image_products(product, store, w_zeroed, kernels):
    """The DFT products of one map task (see the module docstring) on the
    processing set ``store``, loaded here, its w zeroed if ``w_zeroed``, with
    the processing functions' ``kernels`` (``None``: the reference):
    ``{"pid", "w_max", "products": {variable: digest}}`` for the residual,
    the PSF and their normalizations."""
    import os

    import numpy as np
    from xradio.measurement_set import load_processing_set

    from astroviper.processing_functions.imaging.image_continuum_single_field import (
        residual_update_continuum_single_field,
    )
    from astroviper.processing_functions.imaging.residual_update import (
        imaging_setup_single_field,
        residual_update_cube_single_field,
    )

    ps_xdt = load_processing_set(store)
    w_max = 0.0
    for ms_xdt in ps_xdt.values():
        if w_zeroed:
            uvw = ms_xdt["UVW"].values.copy()
            uvw[..., 2] = 0.0
            ms_xdt["UVW"] = ms_xdt["UVW"].copy(data=uvw)
        w_max = max(w_max, float(np.max(np.abs(ms_xdt["UVW"].values[..., 2]))))
    image_params = {
        "image_size": [SIZE, SIZE],
        "cell_size": [-CELL, CELL],
        "phase_direction": np.array(PHASE_CENTER),
        "time_coords": [0],
        "polarization_coords": ["I", "Q", "U", "V"],
        "fft_padding": 1.2,
    }
    common = dict(
        processing_set_data_group_name="base",
        processing_function_threads=1,
        fft_backend="scipy",
        gridding_kernel_params=DFT,
        kernels=kernels,
    )
    if product == "continuum":
        image_params |= {
            "frequency_coords": np.array(FREQUENCIES),
            "n_taylor_terms": 2,
            "reference_frequency": float(np.mean(FREQUENCIES)),
        }
        img_xds, _ = residual_update_continuum_single_field(
            ps_xdt,
            _empty_image(FREQUENCIES),
            image_params,
            {"weighting": "natural"},
            continuum_mode="mfs",
            single_precision_image=False,
            is_first_cycle=True,
            **common,
        )
    else:
        common["single_precision_image"] = True
        img_xds, _ = imaging_setup_single_field(
            ps_xdt,
            _empty_image(FREQUENCIES),
            image_params,
            {"weighting": "natural"},
            **common,
        )
        img_xds, _ = residual_update_cube_single_field(
            ps_xdt, img_xds, image_params, model_exists=False, **common
        )
    names = [
        name
        for name in sorted(img_xds.data_vars)
        if name in ("SKY_RESIDUAL", "POINT_SPREAD_FUNCTION") or "NORMALIZATION" in name
    ]
    return {
        "pid": os.getpid(),
        "w_max": w_max,
        "products": {name: digest(img_xds[name].values) for name in names},
    }


def repickled_at_odd_address(array):
    """``array`` through pickle protocol 5, its buffer received at an odd
    address: writable and misaligned."""
    import pickle

    buffers = []
    data = pickle.dumps(array, protocol=5, buffer_callback=buffers.append)
    views = []
    for buffer in buffers:
        raw = buffer.raw()
        store = bytearray(raw.nbytes + 1)
        store[1:] = raw
        views.append(memoryview(store)[1:])
    return pickle.loads(data, buffers=views)


def shipped_call(entry, values, kernels):
    """One call of ``entry`` as ``kernels`` selects it (``resolve``, as a call
    site does) with ``values`` (by parameter name, as the task received them),
    each array pickled again into a buffer at an odd address: ``{"pid",
    "received_aligned", "misaligned", "image", "normalization"}`` (digests of
    the arrays the call wrote in place)."""
    import os

    import numpy as np

    from astroviper._kernels import resolve
    from tests.unit.kernels import dft_image_cases as cases

    arrays = {k for k, v in values.items() if isinstance(v, np.ndarray)}
    received = {k: bool(values[k].flags.aligned) for k in sorted(arrays)}
    moved = {
        k: repickled_at_odd_address(v) if k in arrays else v for k, v in values.items()
    }
    image, normalization = moved["image"], moved["normalization"]
    with np.errstate(all="ignore"):
        cases.Call(entry, moved).run(resolve(kernels, "dft_image", entry))
    return {
        "pid": os.getpid(),
        "received_aligned": received,
        "misaligned": sorted(
            k for k in arrays if not moved[k].flags.aligned and moved[k].flags.writeable
        ),
        "arrays": sorted(arrays),
        "image": digest(image),
        "normalization": digest(normalization),
    }


def in_process_call(name):
    """Digests of the image and normalization of the corpus case ``name``
    run by ``dft_image=fast`` in this process, on its own arrays."""
    import numpy as np

    from astroviper._kernels.fast import dft_image as fast
    from tests.unit.kernels import dft_image_cases as cases

    call = cases.case(name)
    with np.errstate(all="ignore"):
        call.run(fast.bind(call.entry))
    return {k: digest(call.values[k]) for k in ("image", "normalization")}


# ------------------------------------------------------------- the driver
SCRIPT = r"""
import json, os, sys

import dask
from toolviper.dask.client import local_client

from tests.unit.kernels import dft_image_cases as cases
from tests.unit.kernels import test_dft_image_fast_dask as helpers

ARGS = json.loads(sys.argv[1])
KERNELS = ARGS["kernels"]
store = helpers.simulate(ARGS["work"])
runs = [f"{p}-{z}" for p in helpers.PRODUCTS for z in ("true_w", "w_zeroed")]


def products(run, kernels):
    product, w = run.split("-")
    return helpers.image_products(product, store, w == "w_zeroed", kernels)


out = {"driver": os.getpid()}
# in this process: the reference (kernels=None), then dft_image=fast
out["reference"] = {
    run: products(run, None) for run in runs if run.endswith("w_zeroed")
}
out["fast"] = {run: products(run, KERNELS) for run in runs}
out["in_process_calls"] = {name: helpers.in_process_call(name) for name in helpers.SHIPPED}
dask.config.set({"distributed.worker.multiprocessing-method": "spawn"})
out["method"] = dask.config.get("distributed.worker.multiprocessing-method")
client = local_client(
    cores=2, memory_limit="1GiB", dask_local_dir=ARGS["dask"], dashboard_address=None
)
try:
    info = client.scheduler_info()["workers"]
    workers = sorted(info)
    out["nthreads"] = [info[w]["nthreads"] for w in workers]
    pids = client.run(os.getpid)
    out["pids"] = [pids[w] for w in workers]
    out["workers"] = []
    for worker in workers:
        def task(function, *args):
            return client.submit(
                function, *args, workers=[worker], allow_other_workers=False, pure=False
            ).result()

        shipped = {}
        for name in helpers.SHIPPED:
            call = cases.case(name)
            shipped[name] = task(helpers.shipped_call, call.entry, call.values, KERNELS)
        done = {}
        for run in runs:
            product, w = run.split("-")
            zeroed = w == "w_zeroed"
            done[run] = task(helpers.image_products, product, store, zeroed, KERNELS)
        out["workers"].append({"products": done, "shipped": shipped})
finally:
    cluster = client.cluster
    client.close()
    cluster.close()
print("RESULT", json.dumps(out))
"""

#: The script's output and the trace records, computed once per session.
_OUTCOME = {}


@pytest.fixture
def outcome(run_python, tmp_path_factory):
    if not _OUTCOME:
        base = tmp_path_factory.mktemp("dft_image_fast_dask")
        trace = base / "trace"
        kernels = {"selection": "dft_image=fast", "trace": str(trace)}
        args = {"work": str(base), "dask": str(base / "dask"), "kernels": kernels}
        out = run_python("-c", SCRIPT, json.dumps(args), timeout=900)
        _OUTCOME.update(json.loads(out.rpartition("RESULT ")[2]))
        _OUTCOME["records"] = [
            json.loads(line)
            for path in sorted(Path(trace).glob("kernels-*.jsonl"))
            for line in path.read_text().splitlines()
        ]
    return _OUTCOME


def test_two_spawned_workers_of_one_thread(outcome):
    assert outcome["method"] == "spawn"
    assert outcome["nthreads"] == [1, 1]
    assert len(set(outcome["pids"])) == 2 and outcome["driver"] not in outcome["pids"]


def _imager_records(records):
    """The ``dft_image`` records of ``records``, after checking that every
    other record ran its kernel's reference without an error."""
    others = {(r["impl"], r["error"]) for r in records if r["kernel"] != "dft_image"}
    assert others <= {("ref", None)}
    return [r for r in records if r["kernel"] == "dft_image"]


def test_every_worker_call_executes_engine_ir(outcome):
    for pid in outcome["pids"]:
        records = _imager_records([r for r in outcome["records"] if r["pid"] == pid])
        lines = {(r["kernel"], r["impl"], r["path"], r["error"]) for r in records}
        assert lines == {("dft_image", "fast", "I", None)}, pid
        assert {r["entry"] for r in records} == set(ENTRIES), pid
        # 2 shipped calls, and at least one call of each entry per run
        assert len(records) >= len(SHIPPED) + 2 * 2 * len(PRODUCTS), pid
    driver = [r for r in outcome["records"] if r["pid"] == outcome["driver"]]
    assert {(r["path"], r["error"]) for r in _imager_records(driver)} == {("I", None)}


def test_each_workers_products_are_the_drivers_bit_for_bit(outcome):
    for worker in outcome["workers"]:
        assert worker["products"].keys() == outcome["fast"].keys()
        for run, done in worker["products"].items():
            assert done["pid"] in outcome["pids"]
            assert done["products"] == outcome["fast"][run]["products"], run
            names = set(done["products"])
            assert {"SKY_RESIDUAL", "POINT_SPREAD_FUNCTION"} <= names, run
            assert any("NORMALIZATION" in name for name in names), run
            assert (done["w_max"] == 0.0) is run.endswith("w_zeroed"), run


def test_with_w_zeroed_the_products_are_the_references(outcome):
    assert sorted(outcome["reference"]) == ["continuum-w_zeroed", "cube-w_zeroed"]
    for run, reference in outcome["reference"].items():
        assert outcome["fast"][run]["products"] == reference["products"], run


def test_shipped_misaligned_arrays_are_written_in_place(outcome):
    for worker in outcome["workers"]:
        for name, shipped in worker["shipped"].items():
            assert shipped["misaligned"] == shipped["arrays"], name
            assert {"image", "normalization"} <= set(shipped["arrays"]), name
            expected = outcome["in_process_calls"][name]
            assert shipped["image"] == expected["image"], name
            assert shipped["normalization"] == expected["normalization"], name
