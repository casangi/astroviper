"""The estimate of the memory of the gridders with layers in w, against the peak of the
resident memory of the process, which also counts the arrays of the C++ kernels."""

import ctypes
import gc
import sys
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels.gpu import _runtime
from astroviper.processing_functions.imaging.gridders.gridder_bytes import gridder_bytes
from astroviper.processing_functions.imaging.utils.fft_sizing import (
    beam_grid_size,
    padded_grid_size,
)
from tests.unit.processing_functions.imaging.gridders.layered_gridder_cases import (
    layered_case,
)

THREADS = 2
# The correlations of an image with this number of planes.
CORRELATIONS = {1: [0], 2: [0, 3], 4: [0, 1, 2, 3]}


def with_pixels(img_xds, n_pixels):
    """An image of the same part of the sky with other pixels."""
    axes = {}
    for name in ("l", "m"):
        axis = img_xds[name].values
        cell = (axis[1] - axis[0]) * axis.size / n_pixels
        axes[name] = axis[axis.size // 2] + (np.arange(n_pixels) - n_pixels // 2) * cell
    return img_xds.drop_dims(["l", "m"]).assign_coords(axes)


def resident_peak(function):
    """Bytes at the peak of the resident memory during a call, above those before it."""

    def status(name):
        lines = Path("/proc/self/status").read_text().splitlines()
        return 1024 * next(int(x.split()[1]) for x in lines if x.startswith(name))

    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
    # The peak begins here again.
    Path("/proc/self/clear_refs").write_text("5")
    before = status("VmRSS")
    function()
    return status("VmHWM") - before


@pytest.mark.skipif(
    sys.platform != "linux" or not hasattr(ctypes.CDLL(None), "malloc_trim"),
    reason="reads the memory of the process from Linux and glibc",
)
@pytest.mark.parametrize(
    "name, n_pixels, dtype, n_polarization, options",
    [
        ("w_projection", 600, np.complex128, 4, {}),
        ("w_projection", 2400, np.complex64, 1, {"model_dtype": np.complex64}),
        ("round beam", 600, np.complex64, 4, {"n_time": 10_000, "kernels": "aw=fast"}),
        ("round beam", 2400, np.complex128, 2, {"n_term": 2}),
        ("Jones matrices", 600, np.complex128, 1, {}),
        ("Jones matrices", 1500, np.complex64, 4, {"kernels": "aw=fast"}),
        ("w_projection", 2400, np.complex128, 1, {"kernels": "w_image=gpu"}),
        (
            "w_projection", 1200, np.complex64, 4,
            {"n_time": 5000, "model_dtype": np.complex64, "kernels": "w_image=gpu"},
        ),
        (
            "Jones matrices", 1500, np.complex64, 4,
            {"n_time": 20_000, "kernels": "aw_image=gpu"},
        ),
    ],
)  # fmt: skip
def test_the_estimate_is_an_upper_limit_near_the_peak(
    name, n_pixels, dtype, n_polarization, options
):
    options = {"n_time": 2, "n_term": 1, "model_dtype": np.complex128, **options}
    kernels, n_term = options.get("kernels"), options["n_term"]
    on_device = kernels is not None and kernels.endswith("=gpu")
    if on_device:
        try:
            device = _runtime.require_device()
        except RuntimeError as error:
            pytest.skip(str(error))
    elif kernels is not None:
        pytest.importorskip("astroviper._kernels.fast.aw._aw_fast_ext")
    case = layered_case(name)
    img_xds = with_pixels(case.img_xds, n_pixels)
    ms_xds = case.parts["low channels"].isel(
        polarization=CORRELATIONS[n_polarization],
        time=np.resize([0, 1], options["n_time"]),
    )
    visibility_shape = ms_xds.VISIBILITY.shape
    ms_xds["VISIBILITY_MODEL"] = ms_xds.VISIBILITY.astype(options["model_dtype"])
    shape, dtype, *_ = case.gridder.grid_layout(
        img_xds, (1, n_term, n_polarization), False, 1.2, dtype
    )
    # Ones: the pages of new zeros take no memory.
    grid, normalization = np.ones(shape, dtype), np.zeros(shape[:3])
    ps_xdt = {"ms": ms_xds}
    maps = (
        {"ms": np.zeros(visibility_shape[0], int)},
        {"ms": np.zeros(visibility_shape[2], int)},
        np.arange(n_polarization),
    )
    keywords = {"kernels": kernels}
    if n_term > 1:
        keywords["channel_factor"] = {"ms": np.array([[1.0, 1.0], [-0.1, 0.1]])}

    def grid_images():
        weights = {"ms": ms_xds.WEIGHT_IMAGING.values}
        case.gridder.grid_measurement_sets(
            ps_xdt, img_xds, case.gcf_xds, weights, *maps, grid, normalization,
            case.group, 1.2, THREADS, **keywords,
        )  # fmt: skip

    def predict():
        case.gridder.degrid_measurement_sets(
            ps_xdt, img_xds, case.gcf_xds, grid, *maps, case.group, "model", None, True,
            1.2, THREADS, "", **keywords,
        )  # fmt: skip

    if name == "w_projection":
        n_uv = padded_grid_size([n_pixels, n_pixels], 1.2)
    else:
        pointing_lm = ms_xds["tangent_plane_geometry_xds"].POINTING_LM.values
        radius = case.gcf_xds.BEAM_RADIUS.values[0] * (
            case.gcf_xds.frequency.values[0] / ms_xds.frequency.values[0]
        )
        n_uv = beam_grid_size(img_xds, pointing_lm, radius)
    estimates = gridder_bytes(
        "w_projection" if name == "w_projection" else "aw_projection",
        shape,
        dtype,
        n_uv,
        (visibility_shape[0] * visibility_shape[1], *visibility_shape[2:]),
        has_jones_matrices=name == "Jones matrices",
        has_channel_factor=n_term > 1,
        model_dtype=options["model_dtype"],
        processing_function_threads=THREADS,
        kernels=kernels,
    )
    for call, estimate in zip((grid_images, predict), estimates, strict=True):
        if on_device:
            # The numbers do not have the start of the device and of its kernels.
            call()
            device.reclaim()
        peak = resident_peak(call)
        assert peak <= estimate
        is_small = n_pixels < 1000 or on_device
        assert estimate <= (peak + 150e6 if is_small else 1.3 * peak)


def test_the_uv_planes_on_the_device():
    """They are not in main memory. But the CPU may run a call with a small uv grid."""

    def estimate(n, kernels):
        return gridder_bytes(
            "aw_projection", (1, 1, 4, n, n), np.complex64, (n, n), (1000, 1, 4),
            has_jones_matrices=True, kernels=kernels,
        )  # fmt: skip

    planes = 4 * 8 * 4000**2
    for cpu, gpu in zip(
        estimate(4000, "aw=fast"), estimate(4000, "aw_image=gpu"), strict=True
    ):
        assert planes < cpu < 1.3 * planes
        assert 0 < gpu < 0.3 * planes
    small = zip(estimate(1000, None), estimate(1000, "aw_image=gpu"), strict=True)
    assert all(cpu <= gpu for cpu, gpu in small)


def test_a_gridder_without_an_estimate_is_refused():
    with pytest.raises(KeyError, match="No estimate for the gridder 'anti_alias'"):
        gridder_bytes("anti_alias", (1, 1, 1, 8, 8), complex, (8, 8), (1, 1, 1))
