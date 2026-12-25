"""The forwards of ``kernels`` from one distributed application to another, and
from the simulator to its kernel, run rather than read
(``test_kernels_threading.py`` checks them statically, and the test plugin's
parameter path sets every driver's default, so it does not see them).

* ``image_cube_single_field_delphi`` hands its value to its PSF pass and to
  both refits, writes it into its parameters file (and its provenance), and
  ``image_cube_single_field(parameters_file=...)`` replays it from the file.
* The report of ``simulate_processing_set`` hands it to its PSF driver call.
* ``simulate_processing_set`` hands it to the kernel ``vis``, through its node task
  and the processing functions.

The PSF driver is the stand-in of the delphi tests (``psf_calls``), on their
small simulated processing set (``ps_store``).
"""

import functools
import inspect
import json
import sys
import types

import numpy as np
import pytest

from astroviper.distributed_applications.imaging.image_cube_single_field import (
    _apply_parameters_file,
    image_cube_single_field,
    read_parameters_file,
)
from tests.unit.distributed_applications.imaging.test_image_cube_single_field_delphi import (  # noqa: F401 (fixtures)
    PSF_MODULE,
    delphi_module,
    ps_store,
    psf_calls,
)
from tests.unit.distributed_applications.simulation.test_simulate_processing_set import (
    run as simulate,
)

#: A value with every key, as a user may give it (``"ref"``: nothing to build).
KERNELS = {
    "selection": "ref",
    "gpu_min_size": {"hogbom": 0, "fft": 4096},
    "gpu_memory_limit": "50%",
}


def test_delphi_forwards_kernels_to_its_psf_passes_and_its_parameters_file(
    ps_store,  # noqa: F811 (the fixture)
    psf_calls,  # noqa: F811 (the fixture)
    tmp_path,
):
    kernels = KERNELS | {"trace": str(tmp_path / "trace")}
    given = json.loads(json.dumps(kernels))
    image_store = str(tmp_path / "cube.img.zarr")
    parameters = delphi_module.image_cube_single_field_delphi(
        ps_store,
        image_store,
        calculate_parameters_only=True,
        n_sigma=3.0,
        kernels=kernels,
    )
    assert kernels == given  # the caller's value is not changed
    # The PSF pass and its two refits.
    assert len(psf_calls) == 3
    assert all(call["kernels"] == kernels for call in psf_calls)
    assert parameters["image_cube_single_field"]["kernels"] == kernels
    assert parameters["provenance"]["delphi_inputs"]["kernels"] == kernels
    path = f"{image_store}.parameters.json"
    with open(path) as file:
        assert json.load(file)["image_cube_single_field"]["kernels"] == kernels
    assert read_parameters_file(path)["kernels"] == kernels

    # The replay: the imager called with the file alone gets the value.
    replayed = []

    @functools.wraps(image_cube_single_field)  # the imager's signature
    def imager(*args, **kwargs):
        bound = inspect.signature(image_cube_single_field).bind(*args, **kwargs)
        replayed.append(bound.arguments)
        return {}

    _apply_parameters_file(imager)(parameters_file=path)
    (arguments,) = replayed
    assert arguments["kernels"] == kernels


def test_the_simulate_report_forwards_kernels_to_its_psf_driver(monkeypatch, tmp_path):
    """``_add_point_spread_function`` calls the PSF driver with the report's
    ``kernels`` (the call is recorded, then stopped)."""
    from astroviper.distributed_applications.simulation import (
        simulate_processing_set_report as report,
    )

    class Recorded(Exception):
        pass

    calls = []

    def point_spread_function_cube_single_field(**kwargs):
        calls.append(kwargs)
        raise Recorded

    module = types.ModuleType(PSF_MODULE)
    module.point_spread_function_cube_single_field = (
        point_spread_function_cube_single_field
    )
    monkeypatch.setitem(sys.modules, PSF_MODULE, module)
    document = types.SimpleNamespace(
        subsection=lambda *args, **kwargs: None,
        note=lambda *args, **kwargs: None,
        figure=lambda *args, **kwargs: None,
    )
    observation = {"polarization": ["XX", "YY"], "frequency": np.array([1e9, 1.1e9])}
    grid = ([16, 16], [-1e-6, 1e-6], [0.0, 0.0])
    for noise_params in (None, {"mode": "stand-in"}):
        calls.clear()
        with pytest.raises(Recorded):
            report._add_point_spread_function(
                document,
                "simulated.ps.zarr",
                observation,
                grid,
                ["I"],
                noise_params,
                str(tmp_path),
                1,
                "dask",
                None,
                None,
                "pyfftw",
                kernels=KERNELS,
            )
        (call,) = calls
        assert call["kernels"] is KERNELS


def test_the_simulator_forwards_kernels_to_the_visibility_kernel(tmp_path):
    """Each of the two node tasks calls the kernel once with the driver's value,
    which writes a line of the trace."""
    trace = tmp_path / "trace"
    simulate(
        tmp_path,
        n_time_chunks=1,
        n_frequency_chunks=2,
        kernels=KERNELS | {"trace": str(trace)},
    )
    lines = [line for path in trace.iterdir() for line in path.open()]
    calls = [json.loads(line) for line in lines]
    assert [(call["kernel"], call["entry"], call["impl"]) for call in calls] == [
        ("vis", "calculate_visibilities", "ref")
    ] * 2
