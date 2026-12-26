"""With ``kernels=None`` the kernel call sites run the reference and nothing more.

The call sites (``hogbom_clean``, ``hogbom_clean_many_threads``,
``asp_clean``, the DFT's prediction ``get_visibility_grid_single_field``,
``ifft_norm_img_xds``, ``fft_norm_img_xds``, ``feather_core``, the gridder's
``add_visibility_grid_single_field``, ``add_uv_sampling_grid_single_field``
and ``get_visibility_grid_single_field``, the imaging-weight wrappers
``grid_imaging_weights`` and ``degrid_imaging_weights``, the DFT imager's
``add_visibility_grid_single_field`` and
``add_uv_sampling_grid_continuum_single_field``, the simulator's
``calculate_visibilities``, the wrappers ``aw_projection_grid`` and
``aw_projection_degrid`` of the gridder with beams, and ``subtract_response``; the
``[dft]`` sites with ``gridder="direct_fourier_transform"``)
are called in one fresh interpreter on tiny inputs, first with their
defaults, and ``check_config`` validates a configuration whose ``kernels`` is ``None`` in
both modes. Then ``astroviper._kernels`` has not been imported, the shims'
entries are the extension objects, the FFT functions are ``fourier_transform``'s
own and feather's names are the same objects. Each default result (the outputs and
the inputs the call changes in place, apart from the write dates of data
groups) is byte-equal to the same call with ``kernels`` selecting the
reference of every kernel with a trace: ``resolve`` then returns the
reference entry wrapped by its trace, whose lines show that each site called
the entries it should. A malformed value is refused at each site, before the
site changes its inputs except at the gridder's sites and the DFT imager's
gridding site, which resolve their entry where the reference imports it (the
DFT imager's in its gridder method), after they have added their output
variables (the drivers check ``kernels`` before any call).
"""

import json

import pytest

from tests.unit.kernels.conftest import ALL_REF, SELF_HOOKED, SHIMS

SCRIPT = r'''
import hashlib, json, sys, types
from importlib import import_module
from pathlib import Path

import numpy as np
import xarray as xr

from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.imaging import feather
from astroviper.processing_functions.imaging.model_update import deconvolve
from astroviper.processing_functions.imaging.model_update.subtract_response import subtract_response
from astroviper.processing_functions.imaging.normalization import normalize_image as fft
from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_SINGLE_FIELD,
    CUBE_SINGLE_FIELD,
    check_config,
)
from astroviper.processing_functions.imaging.residual_update.make_visibility_grid import (
    add_visibility_grid_single_field,
)
from astroviper.processing_functions.imaging.residual_update.make_visibility_grid import (
    get_visibility_grid_single_field,
)
from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_grid import (
    aw_projection_degrid,
    aw_projection_grid,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.gcf_prolate_spheroidal import (
    create_prolate_spheroidal_kernel_1D,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    CASA_GRIDDING_KERNEL_PARAMS,
    as_gridding_kernel,
    make_gridding_kernel,
)
from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.grid_imaging_weights import (
    degrid_imaging_weights,
    grid_imaging_weights,
)
from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
    add_uv_sampling_grid_continuum_single_field,
    add_uv_sampling_grid_single_field,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.simulation.calculate_visibilities import (
    calculate_visibilities,
)
from astroviper.utils.data_group_tools import modify_data_groups_xds
from tests.unit.processing_functions.imaging.degrid_test_datasets import (
    OVERSAMPLING,
    SUPPORT,
    build_datasets,
)
from tests.unit.processing_functions.imaging.gridders.aw_projection.aw_projection_test_data import (
    kernel_arguments,
    round_beam_case,
    w_layers,
)

ARGS = json.loads(sys.argv[1])
DFT = "direct_fourier_transform"


def undated(attrs):
    """``attrs`` without the ``"date"`` stamps that data groups get when written."""
    if isinstance(attrs, dict):
        return {k: undated(v) for k, v in attrs.items() if k != "date"}
    return attrs


def digest(value):
    """sha256 of the bytes, dtypes and shapes of every array in ``value``."""
    h = hashlib.sha256()

    def add(v):
        if isinstance(v, xr.Dataset):
            add(json.dumps(undated(v.attrs), sort_keys=True, default=repr))
            for name in sorted(v.variables):
                add(str(name))
                add(list(v[name].dims))
                add(v[name].values)
        elif isinstance(v, np.ndarray):
            if v.dtype == object:
                add(repr(v.tolist()))
                return
            a = np.ascontiguousarray(v)
            h.update(f"{a.dtype.str}{a.shape}".encode())
            h.update(a.tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=str):
                add(str(k))
                add(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(f"{type(v).__name__}{len(v)}".encode())
            for x in v:
                add(x)
        elif isinstance(v, (str, int, float, complex, type(None), np.generic)):
            h.update(repr(v).encode())
        else:  # an object the calls only read (the gridding kernel)
            h.update(type(v).__qualname__.encode())

    add(value)
    return h.hexdigest()


def gaussian_cube(n=16, npol=2):
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:n, 0:n]
    psf = np.exp(-((yy - n // 2) ** 2 + (xx - n // 2) ** 2) / (2 * 1.5**2))
    psf = np.broadcast_to(psf, (1, 1, npol, n, n)).copy()
    residual = 0.01 * rng.standard_normal((1, 1, npol, n, n))
    for y, x, flux in ((5, 6, 3.0), (10, 9, 2.0)):
        residual += flux * np.roll(psf, (y - n // 2, x - n // 2), axis=(3, 4))
    return residual, psf


def hogbom_inputs():
    residual, psf = gaussian_cube()
    return {
        "residual_cube": residual,
        "psf_cube": psf,
        "model_cube": np.zeros_like(residual),
        "deconvolve_params": {"gain": 0.2, "max_iter": 25, "threshold": 0.0},
    }


def asp_inputs():
    residual = np.zeros((1, 1, 1, 32, 32), dtype=np.float32)
    residual[0, 0, 0, 16, 16] = 5.0
    residual[0, 0, 0, 9, 20] = 2.0
    psf = np.zeros_like(residual)
    psf[0, 0, 0, 16, 16] = 1.0
    return {
        "residual_cube": residual,
        "psf_cube": psf,
        "model_cube": np.zeros_like(residual),
        "deconvolve_params": {
            "gain": 0.5,
            "max_iter": 20,
            "threshold": 0.01,
            "asp_fused_threshold": 0.5,
            "asp_psf_width": 1.0,
        },
    }


def dft_inputs():
    rng = np.random.default_rng(1)
    n, polarization = 8, ["XX", "YY"]
    l = (np.arange(n) - n // 2) * 1e-4
    sky = np.zeros((1, 1, 2, n, n))
    sky[0, 0, :, 5, 2] = [1.0, 0.5]
    sky[0, 0, :, 1, 6] = [0.25, 0.75]
    img_xds = xr.Dataset(
        {"SKY": (("time", "frequency", "polarization", "l", "m"), sky)},
        coords={
            "time": [0],
            "frequency": [1e9],
            "polarization": polarization,
            "l": l,
            "m": l,
        },
        attrs={"type": "image_dataset", "data_groups": {"model": {"sky": "SKY"}}},
    )
    uvw = rng.normal(size=(2, 5, 3)) * np.array([300.0, 300.0, 30.0])
    ms_xds = xr.Dataset(
        {
            "VISIBILITY": (
                ("time", "baseline_id", "frequency", "polarization"),
                np.zeros((2, 5, 2, 2), np.complex128),
            ),
            "UVW": (("time", "baseline_id", "uvw_label"), uvw),
        },
        coords={
            "time": np.arange(2),
            "baseline_id": np.arange(5),
            "frequency": [0.99e9, 1.01e9],
            "polarization": polarization,
            "uvw_label": ["u", "v", "w"],
        },
    )
    ms_xds.attrs["data_groups"] = {}
    modify_data_groups_xds(
        ms_xds,
        data_group_out_name="base",
        data_group_out={"correlated_data": "VISIBILITY", "uvw": "UVW"},
        description="Prediction samples.",
    )
    return {
        "ms_xds": ms_xds,
        "gcf_xds": None,
        "img_xds": img_xds,
        "gridder": DFT,
        "frequency_map": get_frequency_map(img_xds, ms_xds),
    }


def dft_image_inputs(continuum):
    """The inputs of an imager site: 2 times x 5 baselines x 2 channels x 2
    polarizations into an 8 x 8 image; ``continuum``: the continuum site's two
    planes of the uv sampling (the point spread functions), else the image of
    the visibilities."""

    def make():
        rng = np.random.default_rng(5)
        polarization = ["XX", "YY"]
        dims = ("time", "baseline_id", "frequency", "polarization")
        shape = (2, 5, 2, 2)
        visibility = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        uvw = rng.normal(size=(2, 5, 3)) * np.array([300.0, 300.0, 30.0])
        ms_xds = xr.Dataset(
            {
                "VISIBILITY": (dims, visibility),
                "UVW": (("time", "baseline_id", "uvw_label"), uvw),
                "WEIGHT_IMAGING": (dims, rng.uniform(0.5, 2.0, shape)),
            },
            coords={
                "time": np.arange(2),
                "baseline_id": np.arange(5),
                "frequency": [0.99e9, 1.01e9],
                "polarization": polarization,
                "uvw_label": ["u", "v", "w"],
            },
        )
        ms_xds.attrs["data_groups"] = {}
        modify_data_groups_xds(
            ms_xds,
            data_group_out_name="base",
            data_group_out={
                "correlated_data": "VISIBILITY",
                "uvw": "UVW",
                "weight_imaging": "WEIGHT_IMAGING",
            },
            description="Imaging samples.",
        )
        l = (np.arange(8) - 4) * 1e-4
        img_xds = xr.Dataset(
            coords={
                "time": [0],
                "frequency": [1e9],
                "polarization": polarization,
                "l": l,
                "m": l,
            },
            attrs={"type": "image_dataset", "data_groups": {"residual": {}}},
        )
        inputs = {"gcf_xds": None, "img_xds": img_xds, "gridder": DFT}
        if continuum:
            planes = {"n_psf_taylor_terms": 2, "reference_frequency": 1e9}
            return inputs | planes | {"ms_xdt": ms_xds}
        collapse = {"frequency_map": np.zeros(2, np.int64), "n_frequency_planes": 1}
        return inputs | {"ms_xds": ms_xds} | collapse

    return make


def ifft_inputs():
    rng = np.random.default_rng(2)
    shape = (1, 1, 2, 20, 20)
    grid = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    img_xds = xr.Dataset(
        {
            "VISIBILITY": (("time", "frequency", "polarization", "u", "v"), grid),
            "VISIBILITY_NORMALIZATION": (
                ("time", "frequency", "polarization"),
                np.full((1, 1, 2), 2.0),
            ),
            "UV_SAMPLING": (
                ("time", "frequency", "polarization", "u", "v"),
                grid.copy(),
            ),
            "UV_SAMPLING_NORMALIZATION": (
                ("time", "frequency", "polarization"),
                np.full((1, 1, 2), 2.0),
            ),
        },
        coords={"polarization": ["XX", "YY"]},
        attrs={
            "type": "image_dataset",
            "data_groups": {
                "residual": {
                    "visibility": "VISIBILITY",
                    "visibility_normalization": "VISIBILITY_NORMALIZATION",
                    "uv_sampling": "UV_SAMPLING",
                    "uv_sampling_normalization": "UV_SAMPLING_NORMALIZATION",
                }
            },
        },
    )
    return {
        "img_xds": img_xds,
        "image_params": {"image_size": [16, 16]},
        "image_data_group_in_name": "residual",
        "image_data_group_out_name": "residual",
        "image_data_group_out_modified": {
            "sky": "SKY_RESIDUAL",
            "point_spread_function": "POINT_SPREAD_FUNCTION",
        },
        "fft_backend": "scipy",
        "gcf_xds": make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS),
    }


def fft_inputs():
    rng = np.random.default_rng(3)
    img_xds = xr.Dataset(
        {
            "SKY_MODEL": (
                ("time", "frequency", "polarization", "l", "m"),
                rng.normal(size=(1, 1, 2, 8, 8)),
            )
        },
        coords={
            "time": [0],
            "frequency": [1.5e9],
            "polarization": ["XX", "YY"],
            "l": np.arange(8),
            "m": np.arange(8),
        },
        attrs={"type": "image_dataset", "data_groups": {"model": {"sky": "SKY_MODEL"}}},
    )
    return {
        "img_xds": img_xds,
        "image_params": {"image_size": [8, 8], "fft_padding": 1.2},
        "fft_backend": "scipy",
        "gcf_xds": make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS),
    }


def feather_image(beam):
    cell = 1.0e-3
    l = (np.arange(32) - 16) * cell
    ll, mm = np.meshgrid(l, l, indexing="ij")
    sky = np.exp(-(ll**2 + mm**2) / (2.0 * (5 * cell) ** 2))
    xds = xr.Dataset(
        {
            "SKY": (
                ["time", "frequency", "polarization", "l", "m"],
                sky[None, None, None].astype(np.float32),
            ),
            "BEAM_FIT_PARAMS_SKY": (
                ["time", "frequency", "polarization", "beam_params_label"],
                np.array(beam, dtype=np.float64)[None, None, None],
            ),
        },
        coords={
            "time": [0.0],
            "frequency": [1.0e9],
            "polarization": ["I"],
            "l": l,
            "m": l,
            "beam_params_label": ["major", "minor", "pa"],
        },
    )
    xds["BEAM_FIT_PARAMS_SKY"].attrs["units"] = "rad"
    return xds


def feather_inputs():
    return {
        "sd_xds": feather_image((0.04, 0.04, 0.0)),
        "int_xds": feather_image((0.01, 0.01, 0.0)),
    }


def gridder_inputs(ms_name, degrid=False):
    """The inputs of a gridder site: two channels, two polarizations, 16
    baselines (the degridder's test datasets), the prolate spheroidal kernel,
    the cube's frequency map and, unless ``degrid``, its number of planes."""

    def make():
        ms_xds, img_xds, _ = build_datasets(n_chan=2)
        ms_xds["VISIBILITY"].values[...] = 1.0 + 0.5j
        # add_visibility_grid / add_uv_sampling_grid read the "residual" group
        img_xds.attrs["data_groups"]["residual"] = {}
        kernel = create_prolate_spheroidal_kernel_1D(OVERSAMPLING, SUPPORT)
        inputs = {
            ms_name: ms_xds,
            "gcf_xds": as_gridding_kernel(kernel),
            "img_xds": img_xds,
            "frequency_map": get_frequency_map(img_xds, ms_xds),
        }
        if degrid:
            return inputs
        return inputs | {"n_frequency_planes": img_xds.sizes["frequency"]}

    return make


def weights_inputs(degrid):
    """The inputs of an imaging-weight site: 4 baselines, 2 channels, a 16 x 16
    grid of 2 planes (the inputs of the wrappers' own tests)."""

    def make():
        rng = np.random.default_rng(4)
        uvw = np.zeros((1, 4, 3))
        uvw[..., :2] = rng.uniform(-50.0, 50.0, (1, 4, 2))
        common = {
            "uvw": uvw,
            "data_weight": rng.uniform(0.5, 2.0, (1, 4, 2, 1)),
            "freq_chan": np.linspace(1.0e9, 1.1e9, 2),
            "n_uv": np.array([16, 16]),
            "delta_lm": np.array([-1.0e-5, 1.0e-5]),
        }
        if degrid:
            grid = rng.uniform(0.0, 3.0, (2, 1, 16, 16))
            return {"grid_imaging_weight": grid, "briggs_factors": np.ones((2, 2, 1))} | common
        return {"grid": np.zeros((2, 1, 16, 16)), "sum_weight": np.zeros((2, 1))} | common

    return make


def vis_inputs():
    """One source at two times on the three baselines of three Airy disks."""
    frequency = np.array([1.0e9, 1.1e9])
    airy = {"func": "airy", "dish_diameter": 12.0, "max_rad_1GHz": 0.1}
    return {
        "uvw": np.random.default_rng(6).normal(0, 100, (2, 3, 3)),
        "antenna1": np.array([0, 0, 1]),
        "antenna2": np.array([1, 2, 2]),
        "frequency": frequency,
        "polarization": ["XX", "YY"],
        "point_source_flux": np.array([[[[1.0, 0.1, 0.1, 0.9]]]]),
        "point_source_ra_dec": np.array([[[1.001, 0.501]]]),
        "phase_center_ra_dec": np.array([[1.0, 0.5]]),
        "pointing_ra_dec": None,
        "beam_model_map": np.zeros(3, int),
        "packed_beam_models": pack_beam_models([airy], frequency),
        "zenith_direction": np.broadcast_to([0.6, 0.0, 0.8], (2, 3, 3)),
        "mueller_selection": np.arange(16),
    }


def aw_inputs(degrid):
    """The first w layer of a mosaic of three pointings with a round beam."""

    def make():
        case = round_beam_case("circular", (0, 1, 2, 3), (1.1e9,))
        ms_xds = case.mosaic.ms_xdt
        shared, n_uv = kernel_arguments(ms_xds, case.img_xds, case.aw_term_xds)
        shared["w_layer"] = w_layers(shared)[0]
        grid = np.zeros((1, 1, 4, *n_uv), complex)
        visibility = np.zeros(ms_xds.VISIBILITY.shape, complex)
        if degrid:
            grid += 1.0
            return {"visibility": visibility, "grid": grid} | shared
        return {
            "grid": grid,
            "normalization": np.zeros((1, 1, 4)),
            "visibility": visibility + 1.0,
            "weight": ms_xds.WEIGHT_IMAGING.values,
        } | shared

    return make


def response_inputs():
    """So many components that their response comes from FFTs."""
    return {
        "residual": np.zeros((1, 24, 24)),
        "components": np.ones((1, 3, 3)),
        "first": np.array([4, 5]),
        "psfs": np.random.default_rng(8).normal(size=(1, 16, 16)),
    }


def array_peak(name):
    def effect(inputs, result):
        return float(np.abs(inputs[name] if result is None else result).max())

    return effect


def clean_effect(inputs, result):
    return int(np.sum(result["iterations_performed"]))


def peak(name, of_inputs=None):
    def effect(inputs, result):
        xds = inputs[of_inputs] if of_inputs else result
        return float(np.abs(xds[name].values).max())

    return effect


SITES = {
    "hogbom_clean": (deconvolve.hogbom_clean, hogbom_inputs, clean_effect),
    "hogbom_clean_many_threads": (
        deconvolve.hogbom_clean_many_threads,
        hogbom_inputs,
        clean_effect,
    ),
    "asp_clean": (deconvolve.asp_clean, asp_inputs, clean_effect),
    "get_visibility_grid_single_field[dft]": (
        get_visibility_grid_single_field,
        dft_inputs,
        peak("VISIBILITY_MODEL", "ms_xds"),
    ),
    "ifft_norm_img_xds": (fft.ifft_norm_img_xds, ifft_inputs, peak("SKY_RESIDUAL", "img_xds")),
    "fft_norm_img_xds": (fft.fft_norm_img_xds, fft_inputs, peak("VISIBILITY_MODEL", "img_xds")),
    "feather_core": (feather.feather_core, feather_inputs, peak("SKY")),
    "add_visibility_grid_single_field": (
        add_visibility_grid_single_field,
        gridder_inputs("ms_xds"),
        peak("VISIBILITY_NORMALIZATION", "img_xds"),
    ),
    "add_uv_sampling_grid_single_field": (
        add_uv_sampling_grid_single_field,
        gridder_inputs("ms_xdt"),
        peak("UV_SAMPLING_NORMALIZATION", "img_xds"),
    ),
    "get_visibility_grid_single_field": (
        get_visibility_grid_single_field,
        gridder_inputs("ms_xds", degrid=True),
        peak("VISIBILITY_MODEL", "ms_xds"),
    ),
    "grid_imaging_weights": (
        grid_imaging_weights,
        weights_inputs(False),
        array_peak("sum_weight"),
    ),
    "degrid_imaging_weights": (
        degrid_imaging_weights,
        weights_inputs(True),
        array_peak("data_weight"),
    ),
    "add_visibility_grid_single_field[dft]": (
        add_visibility_grid_single_field,
        dft_image_inputs(False),
        peak("SKY_RESIDUAL", "img_xds"),
    ),
    "add_uv_sampling_grid_continuum_single_field[dft]": (
        add_uv_sampling_grid_continuum_single_field,
        dft_image_inputs(True),
        peak("POINT_SPREAD_FUNCTION", "img_xds"),
    ),
    "calculate_visibilities": (calculate_visibilities, vis_inputs, array_peak(None)),
    "aw_projection_grid": (aw_projection_grid, aw_inputs(False), array_peak("grid")),
    "aw_projection_degrid": (
        aw_projection_degrid,
        aw_inputs(True),
        array_peak("visibility"),
    ),
    "subtract_response": (subtract_response, response_inputs, array_peak("residual")),
}


def run(name, **kernels):
    """The digest of the call's result and of its inputs after the call."""
    function, make, effect = SITES[name]
    inputs = make()
    result = function(**inputs, **kernels)
    return digest([inputs, result]), effect(inputs, result)


def identity():
    out = {}
    for kernel, (shim, ext, entries) in ARGS["shims"].items():
        module = import_module(shim)
        extension = import_module(f"{shim}.{ext}")
        out[kernel] = all(getattr(module, e) is getattr(extension, e) for e in entries)
    for kernel, (name, entries, callers) in ARGS["self_hooked"].items():
        module = import_module(name)
        functions = [getattr(module, e) for e in entries]
        own = all(
            type(f) is types.FunctionType
            and (f.__module__, f.__code__.co_filename) == (name, module.__file__)
            and not hasattr(f, "__wrapped__")
            for f in functions
        )
        # A caller has those that it uses, at least one.
        of_callers = [
            [getattr(c, e) is f for e, f in zip(entries, functions) if hasattr(c, e)]
            for c in map(import_module, callers)
        ]
        out[kernel] = own and all(same and all(same) for same in of_callers)
    return out


out = {"default": {}, "effect": {}}
for name in SITES:
    out["default"][name], out["effect"][name] = run(name)
for mode in (CUBE_SINGLE_FIELD, CONTINUUM_SINGLE_FIELD):
    check_config({"kernels": None}, mode=mode)
out["modules"] = sorted(
    m for m in sys.modules if m.split(".")[:2] == ["astroviper", "_kernels"]
)
out["identity_default"] = identity()

out["ref"], out["traces"] = {}, {}
for name in SITES:
    trace = Path(ARGS["trace"]) / name
    kernels = {"selection": ARGS["all_ref"], "trace": str(trace)}
    out["ref"][name], _ = run(name, kernels=kernels)
    out["traces"][name] = sorted(
        [r["kernel"], r["entry"], r["impl"], r["error"]]
        for f in sorted(trace.glob("kernels-*.jsonl"))
        for r in map(json.loads, f.read_text().splitlines())
    )
out["identity_ref"] = identity()

out["refused"] = {}
for name, value in [(name, "Fast") for name in SITES] + [
    ("hogbom_clean", 3),
    ("hogbom_clean", {"trce": "x"}),
]:
    function, make, _ = SITES[name]
    inputs = make()
    before = digest(inputs)
    try:
        function(**inputs, kernels=value)
        outcome = None
    except Exception as e:
        outcome = [type(e).__name__, str(e), digest(inputs) == before]
    out["refused"][f"{name} {value!r}"] = outcome
print(json.dumps(out))
'''

#: Every site called once with its defaults, in the order of the script.
SITES = (
    "hogbom_clean",
    "hogbom_clean_many_threads",
    "asp_clean",
    "get_visibility_grid_single_field[dft]",
    "ifft_norm_img_xds",
    "fft_norm_img_xds",
    "feather_core",
    "add_visibility_grid_single_field",
    "add_uv_sampling_grid_single_field",
    "get_visibility_grid_single_field",
    "grid_imaging_weights",
    "degrid_imaging_weights",
    "add_visibility_grid_single_field[dft]",
    "add_uv_sampling_grid_continuum_single_field[dft]",
    "calculate_visibilities",
    "aw_projection_grid",
    "aw_projection_degrid",
    "subtract_response",
)


def _trace(kernel, entry, count=1):
    return [[kernel, entry, "ref", None]] * count


#: The trace lines of each site under the all-reference selection: one per
#: entry call (the FFT sites transform one plane per call: two variables of
#: two polarizations, one variable of two; feather transforms whole cubes; the
#: continuum imager site transforms its two planes in two calls).
TRACES = {
    "hogbom_clean": _trace("hogbom", "clean_cube"),
    "hogbom_clean_many_threads": _trace("hogbom", "clean_cube_many_threads"),
    "asp_clean": _trace("asp", "clean_cube"),
    "get_visibility_grid_single_field[dft]": _trace("dft", "dft_predict"),
    "ifft_norm_img_xds": _trace("fft", "ifft_uv_to_lm", 4),
    "fft_norm_img_xds": _trace("fft", "fft_lm_to_uv", 2),
    "feather_core": sorted(
        _trace("fft", "fft_lm_to_uv", 2) + _trace("fft", "ifft_uv_to_lm")
    ),
    "add_visibility_grid_single_field": _trace("grid", "anti_alias_grid"),
    "add_uv_sampling_grid_single_field": _trace("grid", "anti_alias_grid_uv_sampling"),
    "get_visibility_grid_single_field": _trace("grid", "anti_alias_degrid"),
    "grid_imaging_weights": _trace("weights", "grid_imaging_weights"),
    "degrid_imaging_weights": _trace("weights", "degrid_imaging_weights"),
    "add_visibility_grid_single_field[dft]": _trace("dft_image", "dft_image"),
    "add_uv_sampling_grid_continuum_single_field[dft]": _trace(
        "dft_image", "dft_image_uv_sampling", 2
    ),
    "calculate_visibilities": _trace("vis", "calculate_visibilities"),
    "aw_projection_grid": _trace("aw", "aw_projection_grid"),
    "aw_projection_degrid": _trace("aw", "aw_projection_degrid"),
    "subtract_response": _trace("fft", "subtract_convolution"),
}

SYNTAX = "expected '<impl>' or '<kernel>=<impl>', lowercase, without spaces"

#: The gridder sites and the DFT imager's gridding site, which refuse a
#: malformed value after they have added their output variables (see the
#: module docstring).
LATE_CHECK = (
    "add_visibility_grid_single_field",
    "add_uv_sampling_grid_single_field",
    "get_visibility_grid_single_field",
    "add_visibility_grid_single_field[dft]",
)

#: What each site raises for a malformed value, with the inputs unchanged
#: (for the sites of LATE_CHECK, the error only).
REFUSED = {
    f"{site} 'Fast'": ["ValueError", f"kernels='Fast', token 'Fast': {SYNTAX}", True]
    for site in SITES
} | {
    "hogbom_clean 3": [
        "TypeError",
        "kernels must be None, a str or a dict, not int",
        True,
    ],
    "hogbom_clean {'trce': 'x'}": [
        "ValueError",
        "kernels: unknown key 'trce'; keys: gpu_memory_limit, gpu_min_size, "
        "selection, trace",
        True,
    ],
}

#: The script's output, computed once per session (by the first test).
_OUTCOME = {}


@pytest.fixture
def outcome(run_python, tmp_path_factory):
    if not _OUTCOME:
        trace = tmp_path_factory.mktemp("default_path") / "trace"
        args = {
            "shims": SHIMS,
            "self_hooked": SELF_HOOKED,
            "all_ref": ALL_REF,
            "trace": str(trace),
        }
        out = run_python("-c", SCRIPT, json.dumps(args))
        _OUTCOME.update(json.loads(out.strip().splitlines()[-1]))
    return _OUTCOME


def test_default_calls_import_nothing_from_the_kernels_package(outcome):
    assert outcome["modules"] == []


def test_default_calls_leave_the_reference_entries_in_place(outcome):
    kernels = SHIMS.keys() | SELF_HOOKED.keys()
    assert outcome["identity_default"] == {k: True for k in kernels}


@pytest.mark.parametrize("site", SITES)
def test_default_results_equal_the_reference_entries(outcome, site):
    assert outcome["effect"][site] > 0  # each call did some work
    assert outcome["default"][site] == outcome["ref"][site]


@pytest.mark.parametrize("site", SITES)
def test_selected_calls_go_through_the_selection(outcome, site):
    assert outcome["traces"][site] == TRACES[site]


def test_resolving_rebinds_no_entry(outcome):
    kernels = SHIMS.keys() | SELF_HOOKED.keys()
    assert outcome["identity_ref"] == {k: True for k in kernels}


def _refusal(key, outcome):
    return outcome[:2] if key.split()[0] in LATE_CHECK else outcome


def test_a_malformed_value_is_refused_before_the_inputs_change(outcome):
    got = {k: _refusal(k, v) for k, v in outcome["refused"].items()}
    assert got == {k: _refusal(k, v) for k, v in REFUSED.items()}
