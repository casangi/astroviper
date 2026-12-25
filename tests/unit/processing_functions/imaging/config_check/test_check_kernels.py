"""Validation of the ``kernels`` parameter.

``check_kernels`` and the blocks that call it in the residual-update and
model-update validators refuse a malformed value with the documented message,
an implementation that is not built and a ``gpu`` one without CuPy; ``None``
returns at once and imports nothing; the caller's mapping is not changed. The
distributed applications' schemas take a ``str``, a ``dict`` or ``None``.
"""

import importlib.util
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import MappingProxyType

import pytest

import astroviper
from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_SINGLE_FIELD,
    CUBE_SINGLE_FIELD,
    check_config,
    check_model_update,
    check_residual_update,
)
from astroviper.processing_functions.imaging.config_check.common import (
    check_kernels,
)

MODES = pytest.mark.parametrize(
    "mode", [CUBE_SINGLE_FIELD, CONTINUUM_SINGLE_FIELD], ids=["cube", "continuum"]
)
CHECKS = pytest.mark.parametrize(
    "check",
    [check_kernels, check_residual_update, check_model_update, check_config],
    ids=lambda check: check.__name__,
)


def run(check, kernels, mode):
    """``check_kernels(kernels)``, or a validator of a configuration that
    holds only ``kernels``."""
    if check is check_kernels:
        return check_kernels(kernels)
    return check({"kernels": kernels}, mode=mode)


SYNTAX = "expected '<impl>' or '<kernel>=<impl>', lowercase, without spaces"
LIMIT = (
    "expected a byte count > 0 (such as 6442450944) or a percentage of the "
    "device memory (such as '25%')"
)
PATH = Path("kernels-trace")

#: Every malformed value of the documented table, with its exception.
INVALID = [
    (["fast"], TypeError, "kernels must be None, a str or a dict, not list"),
    (3, TypeError, "kernels must be None, a str or a dict, not int"),
    (
        "",
        ValueError,
        "kernels='': expected a selection such as 'fast' (None selects the "
        "reference kernels)",
    ),
    ("Fast", ValueError, f"kernels='Fast', token 'Fast': {SYNTAX}"),
    (
        "hogbom = gpu",
        ValueError,
        f"kernels='hogbom = gpu', token 'hogbom = gpu': {SYNTAX}",
    ),
    ("*=fast", ValueError, f"kernels='*=fast', token '*=fast': {SYNTAX}"),
    (
        "hogbom=gpu:g2",
        ValueError,
        f"kernels='hogbom=gpu:g2', token 'hogbom=gpu:g2': {SYNTAX}",
    ),
    (
        "fast,hogbom=gpux",
        ValueError,
        "kernels='fast,hogbom=gpux', token 'hogbom=gpux': unknown implementation "
        "'gpux'; implementations: fast, gpu, ref, ref1",
    ),
    (
        "hogbum=fast",
        ValueError,
        "kernels='hogbum=fast', token 'hogbum=fast': unknown kernel 'hogbum'; "
        "kernels: asp, aw, aw_image, dft, dft_image, fft, grid, hogbom, vis, w_image, weights",
    ),
    (
        "pol=fast",
        ValueError,
        "kernels='pol=fast', token 'pol=fast': kernel 'pol' is reserved, not "
        "implemented yet",
    ),
    (
        "asp=ref1",
        ValueError,
        "kernels='asp=ref1', token 'asp=ref1': 'asp' has no implementation 'ref1'; "
        "its implementations: fast, gpu, ref",
    ),
    (
        "hogbom=gpu,fast",
        ValueError,
        "kernels='hogbom=gpu,fast', token 'fast': a bare implementation must be "
        "the first token",
    ),
    (
        "hogbom=gpu,hogbom=fast",
        ValueError,
        "kernels='hogbom=gpu,hogbom=fast': kernel 'hogbom' is named twice",
    ),
    (
        {"trce": "trace"},
        ValueError,
        "kernels: unknown key 'trce'; keys: gpu_memory_limit, gpu_min_size, "
        "selection, trace",
    ),
    (
        {"selection": {"hogbom": "gpu"}},
        TypeError,
        "kernels['selection'] must be a str, not dict",
    ),
    (
        {"selection": "Fast"},
        ValueError,
        f"kernels['selection']='Fast', token 'Fast': {SYNTAX}",
    ),
    (
        {"trace": PATH},
        TypeError,
        f"kernels['trace'] must be None or a str, not {type(PATH).__name__}",
    ),
    ({"trace": ""}, ValueError, "kernels['trace']='': expected a directory path"),
    (
        {"gpu_min_size": 0},
        TypeError,
        "kernels['gpu_min_size'] must be a dict {kernel: int}, not int",
    ),
    (
        {"gpu_min_size": {"hogbum": 0}},
        ValueError,
        "kernels['gpu_min_size']: kernel 'hogbum' has no gpu implementation; "
        "kernels with one: asp, aw_image, dft, dft_image, fft, grid, hogbom, vis, w_image, weights",
    ),
    (
        {"gpu_min_size": {"hogbom": -1}},
        ValueError,
        "kernels['gpu_min_size']['hogbom']=-1: expected an integer >= 0",
    ),
    (
        {"gpu_min_size": {"hogbom": True}},
        TypeError,
        "kernels['gpu_min_size']['hogbom']=True: expected an integer >= 0, not bool",
    ),
    (
        {"gpu_memory_limit": "4GiB"},
        ValueError,
        f"kernels['gpu_memory_limit']='4GiB': {LIMIT}",
    ),
    ({"gpu_memory_limit": 0}, ValueError, f"kernels['gpu_memory_limit']=0: {LIMIT}"),
]

#: Values that select the reference kernels only, so they need no fast or gpu
#: build; the options are accepted whatever the selection.
VALID = [
    "ref",
    "dft=ref",
    "ref,hogbom=ref,fft=ref",
    {},
    {"selection": "ref"},
    {
        "selection": "dft=ref",
        "gpu_min_size": {"hogbom": 0, "fft": 16384},
        "gpu_memory_limit": 6442450944,
    },
    {"gpu_memory_limit": "25%", "trace": None},
]


@pytest.fixture
def fresh_selection(monkeypatch):
    """Empty caches of the kernel switch for one test, so that its imports run
    again (an earlier test of the session may have resolved the same
    implementation)."""
    from astroviper._kernels import _switch

    for name in ("_resolved", "_bound", "_choices", "_plans", "_originals"):
        monkeypatch.setattr(_switch, name, {})
    monkeypatch.setattr(_switch, "_logged", set())


@MODES
@CHECKS
@pytest.mark.parametrize(
    "kernels,error,message", INVALID, ids=[repr(row[0]) for row in INVALID]
)
def test_a_malformed_value_raises_the_documented_error(
    check, mode, kernels, error, message
):
    before = deepcopy(kernels)
    with pytest.raises(error) as raised:
        run(check, kernels, mode)
    assert type(raised.value) is error
    assert str(raised.value) == message
    assert kernels == before


@MODES
@CHECKS
@pytest.mark.parametrize("kernels", VALID, ids=repr)
def test_a_valid_value_passes_unchanged(check, mode, kernels):
    before = deepcopy(kernels)
    assert run(check, kernels, mode) is None
    assert kernels == before


@MODES
@CHECKS
def test_none_and_an_absent_value_pass(check, mode):
    assert run(check, None, mode) is None
    if check is not check_kernels:
        assert check({}, mode=mode) is None


def test_none_imports_nothing():
    """In a fresh interpreter, ``None`` reaches every validator without
    importing ``astroviper._kernels``; a value does import it."""
    code = """
import sys

from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_SINGLE_FIELD,
    CUBE_SINGLE_FIELD,
    check_config,
    check_model_update,
    check_residual_update,
)
from astroviper.processing_functions.imaging.config_check.common import (
    check_kernels,
)


def loaded():
    return sorted(
        m for m in sys.modules
        if m == "astroviper._kernels" or m.startswith("astroviper._kernels.")
    )


check_kernels(None)
for mode in (CUBE_SINGLE_FIELD, CONTINUUM_SINGLE_FIELD):
    for check in (check_residual_update, check_model_update, check_config):
        check({"kernels": None}, mode=mode)
before = loaded()
check_kernels("ref")
print(before, "astroviper._kernels" in loaded())
"""
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "[] True"


@MODES
@CHECKS
def test_an_implementation_that_is_not_built(fresh_selection, monkeypatch, check, mode):
    module = "astroviper._kernels.fast.hogbom"
    monkeypatch.setitem(sys.modules, module, None)  # as when it is not built
    with pytest.raises(ImportError) as raised:
        run(check, "hogbom=fast", mode)
    assert str(raised.value) == (
        f"kernels: hogbom=fast: module {module} is not available (not built, or "
        "skipped at configure time for the compiler, its floating-point flags or "
        "the module's compile probe; see the build's 'AstroVIPER: skipping' "
        "messages)"
    )
    assert raised.value.name == module


@MODES
@CHECKS
def test_a_gpu_implementation_without_cupy(fresh_selection, monkeypatch, check, mode):
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: None if name == "cupy" else find_spec(name, *args),
    )
    with pytest.raises(RuntimeError) as raised:
        run(check, {"selection": "hogbom=gpu", "gpu_min_size": {"hogbom": 0}}, mode)
    assert str(raised.value) == (
        "kernels: hogbom=gpu: CuPy is not available (install the gpu extra, pip "
        "install 'astroviper[gpu]', on Linux x86-64 or aarch64): no module named 'cupy'"
    )


@MODES
@CHECKS
def test_the_trace_directory_must_be_writable(tmp_path, check, mode):
    trace = tmp_path / "trace"
    assert run(check, {"selection": "ref", "trace": str(trace)}, mode) is None
    assert trace.is_dir() and list(trace.iterdir()) == []
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    with pytest.raises(OSError) as raised:
        run(check, {"trace": str(blocker)}, mode)
    assert str(raised.value).startswith(
        f"kernels['trace']={str(blocker)!r}: cannot write a trace file there: "
    )


@MODES
def test_the_callers_mapping_is_not_changed(tmp_path, mode):
    floors = {"hogbom": 0}
    kernels = {
        "selection": "ref",
        "gpu_min_size": floors,
        "trace": str(tmp_path / "trace"),
    }
    config = {"kernels": kernels, "fft_backend": "scipy"}
    before = deepcopy(config)
    for check in (check_residual_update, check_model_update, check_config):
        assert check(config, mode=mode) is None
        assert check(MappingProxyType(config), mode=mode) is None
    assert config == before
    assert config["kernels"] is kernels and kernels["gpu_min_size"] is floors


#: The distributed applications' schemas and the function each one describes.
SCHEMAS = {
    "distributed_applications/imaging/parameter_json/image_cube_single_field.param.json": (
        "image_cube_single_field"
    ),
    "distributed_applications/imaging/parameter_json/image_continuum_single_field.param.json": (
        "image_continuum_single_field"
    ),
    "distributed_applications/imaging/parameter_json/point_spread_function_cube_single_field.param.json": (
        "point_spread_function_cube_single_field"
    ),
    "distributed_applications/imaging/parameter_json/image_cube_single_field_delphi.param.json": (
        "image_cube_single_field_delphi"
    ),
    "distributed_applications/simulation/simulate_processing_set.param.json": (
        "simulate_processing_set"
    ),
}


@pytest.mark.parametrize("path,function", SCHEMAS.items(), ids=SCHEMAS.values())
def test_the_schemas_take_a_str_a_dict_or_none(path, function):
    from toolviper.utils.protego import Protego

    schema = json.loads((Path(astroviper.__file__).parent / path).read_text())
    rule = schema[function]["kernels"]
    assert rule == {"type": ["str", "dict"], "nullable": True}
    # The rule alone, with the validator the drivers' decorator uses (the
    # simulate schema's other rules need the data types its decorator adds).
    validator = Protego()
    validator.schema = {"kernels": rule}
    for kernels in ("fast", "fast,hogbom=gpu", {"selection": "fast"}, None):
        assert validator.validate({"kernels": kernels}), validator.errors
    for kernels in (3, ["fast"], True, 1.5):
        assert not validator.validate({"kernels": kernels})
        assert set(validator.errors) == {"kernels"}


def test_deconvolve_refuses_a_bad_value_before_it_changes_the_dataset():
    """``deconvolve`` validates ``kernels`` (``input_checked=False``) before it
    adds a model to ``img_xds``: the dataset keeps its variables and groups."""
    import numpy as np

    from astroviper.processing_functions.imaging.model_update.deconvolve import (
        deconvolve,
    )
    from tests.unit.processing_functions.imaging.model_update.test_deconvolution import (
        _make_img_xds,
    )

    xds = _make_img_xds()
    before = (
        sorted(xds.data_vars),
        json.dumps(xds.attrs["data_groups"], sort_keys=True, default=str),
    )
    residual = np.array(xds["RESIDUAL"].values, copy=True)
    with pytest.raises(ValueError) as raised:
        deconvolve(
            img_xds=xds,
            deconvolve_params={"gain": 0.1, "max_iter": 5},
            kernels="hogbom=gpux",
        )
    assert str(raised.value).startswith(
        "kernels='hogbom=gpux', token 'hogbom=gpux': unknown implementation 'gpux'"
    )
    after = (
        sorted(xds.data_vars),
        json.dumps(xds.attrs["data_groups"], sort_keys=True, default=str),
    )
    assert after == before
    assert np.array_equal(xds["RESIDUAL"].values, residual)


@pytest.mark.parametrize(
    "name", ["deconvolve", "hogbom_clean", "hogbom_clean_many_threads", "asp_clean"]
)
def test_the_deconvolution_entry_points_run_the_whole_check(tmp_path, name):
    """The four entry points of ``model_update/deconvolve.py`` that validate run
    ``check_kernels`` (not only the parse at the call site): a ``trace`` that
    cannot be a directory raises ``OSError`` before the call changes its
    inputs, as ``check_model_update`` raises it."""
    import numpy as np

    from astroviper.processing_functions.imaging.model_update import deconvolve
    from tests.unit.processing_functions.imaging.model_update.test_deconvolution import (
        _make_img_xds,
    )

    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    kernels = {"selection": "ref", "trace": str(blocker)}
    params = {"gain": 0.1, "max_iter": 5}
    if name == "deconvolve":
        xds = _make_img_xds()
        variables = sorted(xds.data_vars)
        with pytest.raises(OSError, match="cannot write a trace file there"):
            deconvolve.deconvolve(
                img_xds=xds, deconvolve_params=params, kernels=kernels
            )
        assert sorted(xds.data_vars) == variables
        return
    residual = np.zeros((1, 1, 1, 16, 16))
    residual[..., 8, 8] = 1.0
    psf = np.zeros_like(residual)
    psf[..., 8, 8] = 1.0
    model = np.zeros_like(residual)
    with pytest.raises(OSError, match="cannot write a trace file there"):
        getattr(deconvolve, name)(
            residual.copy(), psf, model, deconvolve_params=params, kernels=kernels
        )
    assert not model.any()
