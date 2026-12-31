"""``dft_image=fast`` in Dask workers (dft-image-fast DESIGN 9.1 item 13).

One fresh interpreter, whose values (its work, Dask and trace directories)
arrive through its command line, simulates a small processing set (6 ALMA
antennas, 24 times, two channels 4 % apart, four linear correlations, a
polarized point source off centre, the w term on; 24 times so that every
image plane of the products holds more kept samples than engine XA's sample
floors, ``XA_MIN_SAMPLES``) and starts a ToolVIPER
``local_client`` of two worker processes, spawned, one thread each. The
selection is a ``kernels`` value, ``{"selection": "dft_image=fast", "trace":
<the trace directory>}``, which the interpreter gets with its command line
and hands to every task as an argument, its trace in a directory of the
task's own (the processing functions' ``kernels`` parameter, or ``resolve``
for a shipped call): no environment variable is read or set, no cluster
starts under one and no worker's entry is rebound
(INTEGRATION_DFT_IMAGE_PARAMS 2.4 rule 5). Each worker runs, as tasks:

* :func:`image_products` of a 64 x 64 MT-MFS continuum residual update with
  two Taylor terms (``residual_update_continuum_single_field`` with the DFT:
  the Taylor PSFs by ``dft_image_uv_sampling``, the Taylor residuals by
  ``dft_image``, double precision) and of a 2-channel cube
  (``imaging_setup_single_field`` and ``ImagerCubeSingleField.residual_update``
  with the DFT, single precision), on the true w and with w zeroed;
* :func:`shipped_call`: a ``dft_image`` and a ``dft_image_uv_sampling`` call
  of the shared corpus, whose arrays reach the task pickled (Dask's frames)
  and are pickled again there into buffers at odd addresses.

Each task's calls are traced to a directory of their own, so that every
``dft_image`` trace line names the path its task's calls take by the routing
rule (no decline, no error), and every other kernel's line its ``ref``:
engine XA (``"X"``) for the products, on the true w and with w zeroed,
whose 64 x 64 grid folds and whose planes are above the sample floors, and
engine IR (``"I"``) for the shipped corpus calls (12 x 10 grids, which do
not fold). Each worker's DFT products are those of the same calls in the
driver process, bit for bit, each run there with a value of its own, the
shim's entries made the functions that ``resolve`` gives for it, each call
recorded (:func:`rebind_shim`). In the driver, with w zeroed, engine IR (the
shim rebound to the GPU imager's whole-call route, ``_image_part(rows=(0,
n_l), write_normalization=True, engine="I")``,
:func:`rebind_shim_engine_i`) gives the reference's products
(``kernels=None``); and every call that engine XA ran, on the true w (its N
part) and with w zeroed, is checked there: ``xa_twin``'s bits and within
the bound (1_X) (``oracles_image.xa_bound``). Both rebindings are the
driver's in-process test helpers, not selections. The misaligned image and
normalization of a shipped call are written in place with the bits of the
call in process. Cap: 4 GiB (guarded, as the other kernel tests).
"""

import json
from pathlib import Path

import pytest

pytest.importorskip(
    "astroviper._kernels.fast.dft_image._dft_image_fast_ext",
    reason="fast DFT imager module not built",
    exc_type=ModuleNotFoundError,
)

SHIM = "astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp"
ENTRIES = ("dft_image", "dft_image_uv_sampling")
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
def _recording(entry, reference, target, recorded):
    import functools

    import numpy as np

    from tests.unit.kernels import dft_image_cases as cases

    @functools.wraps(reference)
    def wrapper(*args, **kwargs):
        before = {  # the call's arguments before it writes
            k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v
            for k, v in cases.named(entry, args, kwargs).items()
        }
        result = target(*args, **kwargs)
        after = cases.named(entry, args, kwargs)
        outputs = {k: np.array(after[k], copy=True) for k in cases.WRITTEN}
        recorded.append((entry, before, outputs))
        return result

    wrapper.__module__ = SHIM
    wrapper.__qualname__ = entry
    return wrapper


def rebind_shim(kernels, recorded):
    """Make the shim's ``dft_image`` and ``dft_image_uv_sampling``, in this
    process, the functions that ``resolve(kernels, "dft_image", entry)``
    gives (as a call site resolves them: traced to ``kernels``' trace), each
    call appended to the list ``recorded`` as ``(entry, arguments before,
    outputs after)``; their callers import them from the shim at call time
    (the driver's record of its calls, a test helper, not a selection)."""
    import importlib

    from astroviper._kernels import resolve

    shim = importlib.import_module(SHIM)
    extension = importlib.import_module(f"{SHIM}._direct_fourier_transform_ext")
    for entry in ENTRIES:
        reference = getattr(extension, entry)
        target = resolve(kernels, "dft_image", entry)
        setattr(shim, entry, _recording(entry, reference, target, recorded))


def rebind_shim_engine_i():
    """Make the shim's two imager entries engine IR of ``dft_image=fast`` in
    this process, whatever the grid's fold: the GPU imager's whole-call route
    ``_image_part(rows=(0, n_l), write_normalization=True, engine="I")``
    (``cases.engine_i``), and the reference binding for a call it declines
    (not traced; the driver's in-process oracle, a test helper, not a
    selection: no ``kernels`` value selects engine IR)."""
    import functools
    import importlib

    from astroviper._kernels.fast import dft_image as fast
    from tests.unit.kernels import dft_image_cases as cases

    shim = importlib.import_module(SHIM)
    extension = importlib.import_module(f"{SHIM}._direct_fourier_transform_ext")

    def engine_i(entry):
        reference = getattr(extension, entry)
        route = cases.engine_i(fast, entry, on_decline=reference)

        @functools.wraps(reference)
        def wrapper(*args, **kwargs):
            route(*args, **kwargs)

        wrapper.__module__ = SHIM
        wrapper.__qualname__ = entry
        return wrapper

    for entry in ENTRIES:
        setattr(shim, entry, engine_i(entry))


def check_recorded(recorded):
    """For each recorded call (:func:`rebind_shim`): its path by ``decide``
    on its arguments, whether its outputs are ``xa_twin``'s bit for bit, and
    the largest error over (1_X)'s bound (``oracles_image.xa_bound``; > 1
    fails), its shape, kept samples and those with w != 0."""
    import numpy as np

    from astroviper._kernels.fast import dft_image as fast
    from tests.unit.kernels import dft_image_cases as cases
    from tests.unit.kernels import dft_image_twin as twin
    from tests.unit.kernels import oracles, oracles_image

    def words(a):
        a = np.ascontiguousarray(a)
        parts = (a.real, a.imag) if a.dtype.kind == "c" else (a,)
        return [np.ascontiguousarray(p).view(f"u{p.dtype.itemsize}") for p in parts]

    def same(a, b):
        return a.shape == b.shape and all(
            np.array_equal(x, y) for x, y in zip(words(a), words(b), strict=True)
        )

    checked = []
    for entry, before, outputs in recorded:
        call = cases.Call(
            entry,
            {
                k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v
                for k, v in before.items()
            },
        )
        path, info = fast.decide(entry, *call.args, **call.kwargs)
        with np.errstate(all="ignore"):
            twin.xa_twin(entry, *call.args, **call.kwargs)
        twin_equal = all(same(call.values[k], outputs[k]) for k in cases.WRITTEN)
        prior, pol_map = before["image"], before["pol_map"]
        fresh = cases.Call(entry, before)
        oracle = oracles_image.image(entry, *fresh.args, **fresh.kwargs)
        want = oracles_image.expected(oracle, prior, pol_map)
        counts = oracles_image.xa_counts(entry, *fresh.args, **fresh.kwargs)
        bound = oracles_image.xa_bound(oracle, prior, pol_map, prior.dtype, counts)
        image = outputs["image"]
        parts = (image.real, image.imag) if image.dtype.kind == "c" else (image,)
        worst, untouched = 0.0, True
        for got, exact, limit in zip(parts, want, bound, strict=False):
            error = np.abs(got.astype(oracles.LONG) - exact).astype(np.float64)
            untouched = untouched and bool(np.all(error[limit == 0] == 0))
            written = limit > 0
            if written.any():
                worst = max(worst, float(np.max(error[written] / limit[written])))
        checked.append(
            {
                "entry": entry,
                "path": path,
                "samples": info["samples"],
                "w_samples": int(np.sum(counts[1])),
                "shape": list(image.shape),
                "dtype": image.dtype.name,
                "twin_equal": twin_equal,
                "excess_1x": worst,
                "untouched_kept": untouched,
            }
        )
    return checked


def restore_shim():
    """The shim's own entries (the extension's) again."""
    import importlib

    shim = importlib.import_module(SHIM)
    extension = importlib.import_module(f"{SHIM}._direct_fourier_transform_ext")
    for entry in ENTRIES:
        setattr(shim, entry, getattr(extension, entry))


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
        direction_reference="icrs",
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
    from astroviper.processing_functions.antenna_beams.beam_models import (
        airy_disk_model,
    )
    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        inverse_sin_project,
    )
    from astroviper.processing_functions.simulation.telescope_layout import (
        read_telescope_layout,
    )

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
                "n_samples": 24,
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
    the processing functions' ``kernels`` (``None``: the shim's entries):
    ``{"pid", "w_max", "products": {variable: digest}}`` for the residual,
    the PSF and their normalizations."""
    import os

    import numpy as np
    from xradio.measurement_set import load_processing_set

    from astroviper.processing_functions.imaging.imager_cube_single_field import (
        ImagerCubeSingleField,
    )
    from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
        imaging_setup_single_field,
    )
    from astroviper.processing_functions.imaging.residual_update_continuum_single_field import (
        residual_update_continuum_single_field,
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
        gridder="direct_fourier_transform",
        kernels=kernels,
    )
    if product == "continuum":
        image_params |= {
            "frequency_coords": np.array(FREQUENCIES),
            "n_taylor_terms": 2,
            "reference_frequency": float(np.mean(FREQUENCIES)),
        }
        img_xds = _empty_image(FREQUENCIES)
        residual_update_continuum_single_field(
            ps_xdt,
            img_xds,
            image_params,
            {"weighting": "natural"},
            imager="continuum_single_field",
            primary_beam_params={"telescope": "alma"},
            single_precision_image=False,
            is_first_cycle=True,
            **common,
        )
    else:
        common["single_precision_image"] = True
        img_xds = _empty_image(FREQUENCIES)
        imaging_setup_single_field(
            ps_xdt,
            img_xds,
            image_params,
            {"weighting": "natural"},
            primary_beam_params={"telescope": "alma"},
            **common,
        )
        ImagerCubeSingleField.residual_update(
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


def products(run, kernels=None):
    product, w = run.split("-")
    return helpers.image_products(product, store, w == "w_zeroed", kernels)


def value(label):
    # the command line's kernels value, traced to a directory of its own
    return {**KERNELS, "trace": os.path.join(KERNELS["trace"], label)}


out = {"driver": os.getpid()}
zeroed = [run for run in runs if run.endswith("w_zeroed")]
# in this process (kernels=None): the reference (the shim's own entries),
# engine IR, then dft_image=fast (each run with a value of its own, its calls
# recorded)
out["reference"] = {run: products(run) for run in zeroed}
helpers.rebind_shim_engine_i()
out["engine_i"] = {run: products(run) for run in zeroed}
helpers.restore_shim()
recorded, out["fast"] = [], {}
for run in runs:
    helpers.rebind_shim(value(f"driver-{run}"), recorded)
    out["fast"][run] = products(run)
helpers.restore_shim()
out["xa_calls"] = helpers.check_recorded(recorded)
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
    for index, worker in enumerate(workers):
        def task(label, function, *args):
            # the task's kernels value, its calls traced to a directory of its own
            kernels = value(f"worker{index}-{label}")
            return client.submit(
                function, *args, kernels, workers=[worker], allow_other_workers=False,
                pure=False,
            ).result()

        shipped = {}
        for name in helpers.SHIPPED:
            call = cases.case(name)
            shipped[name] = task(name, helpers.shipped_call, call.entry, call.values)
        done = {}
        for run in runs:
            product, w = run.split("-")
            done[run] = task(run, helpers.image_products, product, store, w == "w_zeroed")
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
        _OUTCOME["records"] = {
            directory.name: [
                json.loads(line)
                for path in sorted(directory.glob("kernels-*.jsonl"))
                for line in path.read_text().splitlines()
            ]
            for directory in sorted(Path(trace).iterdir())
            if directory.is_dir()
        }
    return _OUTCOME


#: The path of every call of a task or run by the routing rule: the products
#: (true w and w zeroed) take engine XA (the 64 x 64 grid folds, and every
#: plane is above the sample floors); the shipped corpus calls engine IR
#: (12 x 10 grids, F = 2.86).
def _routed_path(label):
    if label.endswith(("true_w", "w_zeroed")):
        return "X"
    return "I"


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


def test_every_call_executes_the_routed_engine(outcome):
    """Per task (each worker's) and per run (the driver's), every
    ``dft_image`` trace line names the routing rule's path, without a
    decline or an error, and every other kernel's line its reference."""
    labels = [*SHIPPED, *(f"{p}-{w}" for p in PRODUCTS for w in ("true_w", "w_zeroed"))]
    records = outcome["records"]
    assert set(records) == {
        *(f"worker{i}-{label}" for i in range(2) for label in labels),
        *(f"driver-{label}" for label in labels if label not in SHIPPED),
    }
    for directory, lines in records.items():
        where, _, label = directory.partition("-")
        pid = (
            outcome["driver"] if where == "driver" else outcome["pids"][int(where[6:])]
        )
        assert lines and {r["pid"] for r in lines} == {pid}, directory
        lines = _imager_records(lines)
        expected = {("dft_image", "fast", _routed_path(label), None)}
        paths = {(r["kernel"], r["impl"], r["path"], r["error"]) for r in lines}
        assert paths == expected, directory
        if label in SHIPPED:
            assert len(lines) == 1, directory
        else:  # at least one call of each entry per run
            assert {r["entry"] for r in lines} == set(ENTRIES), directory
    paths = {r["path"] for lines in records.values() for r in _imager_records(lines)}
    assert paths == {"I", "X"}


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


def test_with_w_zeroed_engine_ir_gives_the_references_products(outcome):
    assert sorted(outcome["reference"]) == ["continuum-w_zeroed", "cube-w_zeroed"]
    assert outcome["engine_i"].keys() == outcome["reference"].keys()
    for run, reference in outcome["reference"].items():
        assert outcome["engine_i"][run]["products"] == reference["products"], run


def test_engine_xa_is_its_twin_and_within_its_bound(outcome):
    """Every call of the driver's runs (recorded), on the true w and with w
    zeroed: engine XA, its outputs ``xa_twin``'s bit for bit and within
    (1_X), the elements it does not write kept; both entries, double and
    single precision."""
    calls = outcome["xa_calls"]
    assert {c["entry"] for c in calls} == set(ENTRIES)
    assert {c["dtype"] for c in calls} >= {"complex128", "complex64"}
    for with_w in (False, True):  # both entries with and without the N part
        entries = {c["entry"] for c in calls if (c["w_samples"] > 0) is with_w}
        assert entries == set(ENTRIES), with_w
    for call in calls:
        assert call["path"] == "X" and call["samples"] > 0, call
        assert call["twin_equal"] and call["untouched_kept"], call
        assert call["excess_1x"] <= 1.0, call


def test_shipped_misaligned_arrays_are_written_in_place(outcome):
    for worker in outcome["workers"]:
        for name, shipped in worker["shipped"].items():
            assert shipped["misaligned"] == shipped["arrays"], name
            assert {"image", "normalization"} <= set(shipped["arrays"]), name
            expected = outcome["in_process_calls"][name]
            assert shipped["image"] == expected["image"], name
            assert shipped["normalization"] == expected["normalization"], name
