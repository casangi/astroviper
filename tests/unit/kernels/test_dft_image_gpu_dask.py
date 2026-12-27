"""``dft_image=gpu`` in Dask workers (dft-image-gpu DESIGN, test 9).

One fresh interpreter per cluster, whose values (its work, Dask and trace
directories, the cluster kind and the GPU imager's bind options) arrive
through its command line, simulates the unit fixtures of the imager's
drivers: the wide-field point source of
``tests/unit/processing_functions/imaging/gridders/direct_fourier_transform/test_direct_fourier_transform.py``
(``wide_100MHz``: 64 x 64 pixels, four linear correlations, 8 ALMA antennas,
6 times, the w term on) and the two-channel point source of
``tests/unit/processing_functions/imaging/test_continuum_dft.py`` (w on).
It runs their products in the driver with the reference shim's two imager
entries rebound to the fast imager's engine IR (the in-process IR, as the
GPU's CPU routes run it: ``_image_part(rows=(0, n_l),
write_normalization=True, engine="I")``, since ``bind(entry)`` takes engine
XA on folding grids, and ``dft_image=gpu`` writes IR's bytes), then
starts a ``LocalCluster`` of 2 workers x 2 threads, threads (in the driver's
process) or processes (spawned). The workers' selection is a ``kernels``
value, ``{"selection": "dft_image=gpu", "gpu_min_size": {"dft_image": 0},
"trace": <the trace directory>}``, which the driver gets with its command
line and hands to every task as an argument (the processing functions'
``kernels`` parameter, or ``resolve`` for a shipped call): no environment
variable is read or set, no cluster starts under one and no worker's entry
is rebound (INTEGRATION_DFT_IMAGE_PARAMS 2.4 rule 5). Each worker runs, as
tasks, one at a time (the device serves one call at a time; a concurrent
call would route ``device_busy``, test 12 of the unit file):

* :func:`cube_products`: ``imaging_setup_single_field`` (the PSF by
  ``dft_image_uv_sampling``) and ``make_undeconvolved_image_single_field`` with
  the DFT gridder (``dft_image``), normalised, double precision;
* :func:`continuum_products`: the first MT-MFS residual update of two Taylor
  terms (``residual_update_continuum_single_field`` with the DFT gridder, which
  runs ``make_undeconvolved_image_continuum_single_field`` and the continuum
  PSF), double precision;
* :func:`shipped_call`: two calls of the shared corpus, one with keyword
  arguments, whose arrays reach the task pickled (Dask's frames) and are
  pickled again there into buffers at odd addresses.

Every ``dft_image`` trace line of the workers says ``"gpu"`` (no route, no
decline, no error), and every other kernel's ``ref``; the shim's entries stay
the extension's in every worker; every product and shipped output is the
driver's in-process IR, bit for bit (``dft_image=gpu`` writes IR's bytes,
C1); the misaligned image and normalization of a shipped call are written in
place. The tests skip without CuPy, a CUDA device or the built fast imager
(GD §8), and fail without the fast imager under ``--kernels-expect-fast``; a
driver that fails fails every test of its cluster, run once. Cap: 4 GiB
(guarded, as the other kernel tests).
"""

import importlib
import json
from pathlib import Path

import pytest

from tests.unit.kernels.conftest import OPTIONS

SHIM = "astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp"
ENTRIES = ("dft_image", "dft_image_uv_sampling")
MODULES = {
    "fast": "astroviper._kernels.fast.dft_image",
    "gpu": "astroviper._kernels.gpu.dft_image",
}
#: The workers' ``kernels`` value without its trace: every call on the GPU.
KERNELS = {"selection": "dft_image=gpu", "gpu_min_size": {"dft_image": 0}}
CLUSTERS = ("threads", "spawn")
_UNIT = "tests.unit.processing_functions.imaging"
#: The cube fixture's field (``test_direct_fourier_transform.FIELDS``).
FIELD = "wide_100MHz"
#: The corpus calls shipped to a task: one with every argument by keyword.
SHIPPED = ("keywords", "uv_float32_true")
THREADS = 2


# ----------------------------------------- helpers (driver and workers)
def _traced(entry, reference, impl, target, trace_dir):
    import functools

    from astroviper._kernels import _switch

    @functools.wraps(reference)
    def wrapper(*args, **kwargs):
        return _switch._call_traced(
            trace_dir, "dft_image", entry, impl, target, args, kwargs
        )

    wrapper.__module__ = SHIM
    wrapper.__qualname__ = entry
    return wrapper


def rebind_shim(impl, options, trace_dir):
    """Make the shim's ``dft_image`` and ``dft_image_uv_sampling``
    ``dft_image=<impl>`` in this process (``bind(entry, **options)`` of the
    GPU imager; for ``"fast"``, its engine IR with ``options``' ``isa``
    whatever the grid's fold, as the GPU's CPU routes run it (U-I2 (b),
    ``cases.engine_i``: ``_image_part(rows=(0, n_l), write_normalization=True,
    engine="I")``), its path reported to the trace and the reference run
    for a call it declines), each call traced to ``trace_dir``; their
    callers import them from the shim at call time (the driver's in-process
    IR, a test oracle, not a selection). Returns the process id."""
    import functools
    import importlib
    import os

    from astroviper._kernels import _switch
    from tests.unit.kernels import dft_image_cases as cases

    module = importlib.import_module(MODULES[impl])
    shim = importlib.import_module(SHIM)
    extension = importlib.import_module(f"{SHIM}._direct_fourier_transform_ext")
    report = functools.partial(_switch.report_path, "dft_image")
    for entry in ENTRIES:
        reference = getattr(extension, entry)
        if impl == "fast":
            target = cases.engine_i(
                module, entry, on_decline=reference, report=report, **options
            )
        else:
            target = module.bind(entry, **options)
        setattr(shim, entry, _traced(entry, reference, impl, target, trace_dir))
    return os.getpid()


def restore_shim():
    """The shim's own entries (the extension's) again."""
    import importlib

    shim = importlib.import_module(SHIM)
    extension = importlib.import_module(f"{SHIM}._direct_fourier_transform_ext")
    for entry in ENTRIES:
        setattr(shim, entry, getattr(extension, entry))


def shim_entries():
    """Whether each of the shim's two imager entries is the extension's."""
    import importlib

    shim = importlib.import_module(SHIM)
    extension = importlib.import_module(f"{SHIM}._direct_fourier_transform_ext")
    return [getattr(shim, e) is getattr(extension, e) for e in ENTRIES]


def digest(array):
    """dtype, shape and SHA-256 of the bytes of ``array``."""
    import hashlib

    import numpy as np

    array = np.ascontiguousarray(array)
    sha = hashlib.sha256(array.tobytes()).hexdigest()
    return f"{array.dtype.str}{list(array.shape)}{sha}"


def simulate(work_dir):
    """The two unit fixtures in ``work_dir`` (a path): ``{"cube": store,
    "continuum": store}``."""
    import importlib

    cube = importlib.import_module(
        f"{_UNIT}.gridders.direct_fourier_transform.test_direct_fourier_transform"
    )
    continuum = importlib.import_module(f"{_UNIT}.test_continuum_dft")
    return {
        "cube": cube._simulate(work_dir, FIELD, True)[0],
        "continuum": continuum._simulate(work_dir, True, 2),
    }


def _products(img_xds, ps_xdt):
    """``{"pid", "w_max", "products": {variable: digest}}`` of the images,
    the PSFs and their normalizations of ``img_xds``."""
    import os

    import numpy as np

    w_max = max(
        float(np.max(np.abs(ms_xdt["UVW"].values[..., 2])))
        for ms_xdt in ps_xdt.values()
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


def cube_products(store, kernels=None):
    """``make_undeconvolved_image_single_field`` with the DFT gridder,
    normalised, after the imaging setup (its PSF by the DFT) on the cube fixture
    ``store``, loaded here, with the processing functions' ``kernels``."""
    import importlib

    from xradio.measurement_set import load_processing_set

    from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform import (
        normalize_dft_image,
    )
    from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
        imaging_setup_single_field,
    )
    from astroviper.processing_functions.imaging.residual_update.make_undeconvolved_image import (
        make_undeconvolved_image_single_field,
    )

    unit = importlib.import_module(
        f"{_UNIT}.gridders.direct_fourier_transform.test_direct_fourier_transform"
    )
    ps_xdt = load_processing_set(store)
    img_xds = unit._empty_image(FIELD)
    imaging_setup_single_field(
        ps_xdt,
        img_xds,
        unit._image_params(FIELD),
        {"weighting": "natural"},
        processing_set_data_group_name="base",
        single_precision_image=False,
        fft_backend="scipy",
        processing_function_threads=THREADS,
        kernels=kernels,
        gridder=unit.DFT,
    )
    make_undeconvolved_image_single_field(
        ps_xdt,
        img_xds,
        unit._image_params(FIELD),
        None,
        ms_data_group_in_name="base",
        processing_function_threads=THREADS,
        gridder=unit.DFT,
        kernels=kernels,
    )
    normalize_dft_image(img_xds, "residual", uv_sampling=False)
    return _products(img_xds, ps_xdt)


def continuum_products(store, kernels=None):
    """The first MT-MFS residual update (two Taylor terms, its residual by
    ``make_undeconvolved_image_continuum_single_field`` with the DFT gridder) on the
    continuum fixture ``store``, loaded here, with the processing functions'
    ``kernels``, normalised as the append node does (the unit file's
    ``_residual_update``, with ``kernels``)."""
    import importlib

    from xradio.measurement_set import load_processing_set

    from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform import (
        normalize_dft_image,
    )
    from astroviper.processing_functions.imaging.residual_update_continuum_single_field import (
        residual_update_continuum_single_field,
    )

    unit = importlib.import_module(f"{_UNIT}.test_continuum_dft")
    ps_xdt = load_processing_set(store)
    frequencies = next(iter(ps_xdt.values())).frequency.values
    image_params = unit._image_params(frequencies)
    img_xds = unit._empty_image(image_params["frequency_coords"])
    residual_update_continuum_single_field(
        ps_xdt,
        img_xds,
        image_params,
        {"weighting": "natural"},
        imager="continuum_single_field",
        processing_set_data_group_name="base",
        single_precision_image=False,
        processing_function_threads=THREADS,
        fft_backend="scipy",
        is_first_cycle=True,
        model_uv_xds=None,
        kernels=kernels,
        gridder=unit.DFT,
    )
    normalize_dft_image(img_xds, "residual", uv_sampling=False)
    normalize_dft_image(img_xds, "residual", uv_sampling=True)
    return _products(img_xds, ps_xdt)


#: The imaging products of a task, by fixture.
PRODUCTS = {"cube": cube_products, "continuum": continuum_products}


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


def shipped_call(entry, values, positional, kernels):
    """One call of ``entry`` as ``kernels`` selects it (``resolve``, as a call
    site does) with ``values`` (by parameter name, as the task received them;
    the first ``positional`` by position, the rest by keyword), each array
    pickled again into a buffer at an odd address: ``{"pid", "misaligned",
    "arrays", "image", "normalization"}`` (digests of the arrays the call
    wrote in place)."""
    import os

    import numpy as np

    from astroviper._kernels import resolve
    from tests.unit.kernels import dft_image_cases as cases

    arrays = {k for k, v in values.items() if isinstance(v, np.ndarray)}
    moved = {
        k: repickled_at_odd_address(v) if k in arrays else v for k, v in values.items()
    }
    with np.errstate(all="ignore"):
        cases.Call(entry, moved, positional).run(resolve(kernels, "dft_image", entry))
    return {
        "pid": os.getpid(),
        "misaligned": sorted(
            k for k in arrays if not moved[k].flags.aligned and moved[k].flags.writeable
        ),
        "arrays": sorted(arrays),
        "image": digest(moved["image"]),
        "normalization": digest(moved["normalization"]),
    }


def in_process_call(name):
    """Digests of the image and normalization of the corpus case ``name``
    run through the shim (as rebound) in this process, on its own arrays."""
    import importlib

    import numpy as np

    from tests.unit.kernels import dft_image_cases as cases

    call = cases.case(name)
    shim = importlib.import_module(SHIM)
    with np.errstate(all="ignore"):
        call.run(getattr(shim, call.entry))
    return {k: digest(call.values[k]) for k in ("image", "normalization")}


# ------------------------------------------------------------- the driver
SCRIPT = r"""
import json, os, sys
from pathlib import Path

import dask
from distributed import Client, LocalCluster

from tests.unit.kernels import dft_image_cases as cases
from tests.unit.kernels import test_dft_image_gpu_dask as helpers

ARGS = json.loads(sys.argv[1])
KERNELS = ARGS["kernels"]
stores = helpers.simulate(Path(ARGS["work"]))
out = {"driver": os.getpid()}
# in this process: engine IR (the fast imager's _image_part(engine="I"), U-I2 (b))
helpers.rebind_shim("fast", {}, ARGS["trace_ir"])
try:
    out["ir"] = {p: helpers.PRODUCTS[p](stores[p]) for p in helpers.PRODUCTS}
    out["ir_shipped"] = {n: helpers.in_process_call(n) for n in helpers.SHIPPED}
finally:
    helpers.restore_shim()
processes = ARGS["cluster"] == "spawn"
if processes:
    dask.config.set({"distributed.worker.multiprocessing-method": "spawn"})
out["method"] = dask.config.get("distributed.worker.multiprocessing-method")
cluster = LocalCluster(
    n_workers=2,
    threads_per_worker=helpers.THREADS,
    processes=processes,
    dashboard_address=None,
    local_directory=ARGS["dask"],
    memory_limit=0,
)
client = Client(cluster)
try:
    info = client.scheduler_info()["workers"]
    workers = sorted(info)
    out["nthreads"] = [info[w]["nthreads"] for w in workers]
    before = client.run(helpers.shim_entries)
    out["before"] = [before[w] for w in workers]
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
            shipped[name] = task(
                helpers.shipped_call, call.entry, call.values, call.positional, KERNELS
            )
        done = {p: task(helpers.PRODUCTS[p], stores[p], KERNELS) for p in helpers.PRODUCTS}
        out["workers"].append({"products": done, "shipped": shipped})
    after = client.run(helpers.shim_entries)  # no task rebinds an entry
    out["after"] = [after[w] for w in workers]
finally:
    client.close()
    cluster.close()
print("RESULT", json.dumps(out))
"""

#: The script's output and the trace records (or its failure), per cluster,
#: once per session.
_OUTCOMES = {}


def _records(trace):
    return [
        json.loads(line)
        for path in sorted(Path(trace).glob("kernels-*.jsonl"))
        for line in path.read_text().splitlines()
    ]


@pytest.fixture(scope="module")
def device():
    """The GPU tests skip without CuPy or a device (GD §8), and without the
    fast imager, whose IR is the driver's oracle and which the GPU imager
    needs (P22): its package's import raises ``ModuleNotFoundError`` naming
    the extension (L9's ``f149eb43``); a fast imager that is built but does
    not import (any other import error) fails, and so does a build without it
    under ``--kernels-expect-fast``."""
    try:
        importlib.import_module(MODULES["fast"])
    except ModuleNotFoundError as e:
        names = (MODULES["fast"], f"{MODULES['fast']}._dft_image_fast_ext")
        if e.name not in names or OPTIONS["expect_fast"]:
            raise
        pytest.skip("the fast DFT imager (_dft_image_fast_ext) is not built")
    from astroviper._kernels.gpu import _runtime

    try:
        return _runtime.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


@pytest.fixture(params=CLUSTERS)
def outcome(request, device, run_python, tmp_path_factory):
    cluster = request.param
    if cluster not in _OUTCOMES:
        base = tmp_path_factory.mktemp(f"dft_image_gpu_dask_{cluster}")
        args = {
            "cluster": cluster,
            "work": str(base),
            "dask": str(base / "dask"),
            "trace": str(base / "trace"),
            "trace_ir": str(base / "trace_ir"),
            "kernels": KERNELS | {"trace": str(base / "trace")},
        }
        done = run_python("-c", SCRIPT, json.dumps(args), check=False, timeout=900)
        if done.returncode != 0:  # kept: the other tests fail without a re-run
            _OUTCOMES[cluster] = (
                f"the {cluster} driver exited with {done.returncode}:\n{done.stderr}"
            )
        else:
            result = json.loads(done.stdout.rpartition("RESULT ")[2])
            result["cluster"] = cluster
            result["records"] = _records(args["trace"])
            result["records_ir"] = _records(args["trace_ir"])
            _OUTCOMES[cluster] = result
    if isinstance(_OUTCOMES[cluster], str):
        pytest.fail(_OUTCOMES[cluster])
    return _OUTCOMES[cluster]


def test_two_workers_of_two_threads_start_with_the_references_entries(outcome):
    assert outcome["nthreads"] == [THREADS, THREADS]
    if outcome["cluster"] == "spawn":
        assert outcome["method"] == "spawn"
        assert len(set(outcome["pids"])) == 2
        assert outcome["driver"] not in outcome["pids"]
    else:  # in the driver's process
        assert outcome["pids"] == [outcome["driver"]] * 2
    # nothing inherited, and no entry rebound: the value travels with the tasks
    assert outcome["before"] == outcome["after"] == [[True, True], [True, True]]


def _imager_records(records):
    """The ``dft_image`` records of ``records``, after checking that every
    other record (a kernel the value's trace reaches) ran its kernel's
    reference without an error."""
    others = {(r["impl"], r["error"]) for r in records if r["kernel"] != "dft_image"}
    assert others <= {("ref", None)}
    return [r for r in records if r["kernel"] == "dft_image"]


def test_every_worker_call_runs_on_the_gpu(outcome):
    records = _imager_records(outcome["records"])
    lines = {(r["kernel"], r["impl"], r["path"], r["error"]) for r in records}
    assert lines == {("dft_image", "gpu", "gpu", None)}
    assert {r["pid"] for r in records} == set(outcome["pids"])
    # per worker: the shipped calls and at least one call of each entry per product
    minimum = len(SHIPPED) + 2 * len(PRODUCTS)
    assert len(records) >= len(outcome["workers"]) * minimum
    for pid in set(outcome["pids"]):
        assert {r["entry"] for r in records if r["pid"] == pid} == set(ENTRIES)
    assert all(r["samples"] > 0 and r["mode"] == "P" for r in records)
    ir = outcome["records_ir"]
    assert {(r["impl"], r["path"], r["error"], r["pid"]) for r in ir} == {
        ("fast", "I", None, outcome["driver"])
    }


def test_each_workers_products_are_the_in_process_irs_bit_for_bit(outcome):
    for worker in outcome["workers"]:
        assert worker["products"].keys() == outcome["ir"].keys() == PRODUCTS.keys()
        for product, done in worker["products"].items():
            assert done["pid"] in outcome["pids"]
            assert done["products"] == outcome["ir"][product]["products"], product
            names = set(done["products"])
            assert {"SKY_RESIDUAL", "POINT_SPREAD_FUNCTION"} <= names, product
            assert any("NORMALIZATION" in name for name in names), product
            assert done["w_max"] > 0.0, product  # the w term on


def test_shipped_misaligned_arrays_are_written_in_place_with_irs_bits(outcome):
    for worker in outcome["workers"]:
        assert worker["shipped"].keys() == set(SHIPPED)
        for name, shipped in worker["shipped"].items():
            assert shipped["pid"] in outcome["pids"]
            assert shipped["misaligned"] == shipped["arrays"], name
            assert {"image", "normalization"} <= set(shipped["arrays"]), name
            expected = outcome["ir_shipped"][name]
            assert shipped["image"] == expected["image"], name
            assert shipped["normalization"] == expected["normalization"], name
