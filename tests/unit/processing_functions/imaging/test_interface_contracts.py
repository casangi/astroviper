"""Every registered imager, gridder and deconvolver keeps the contract of its family.

An imager's family is its ``imaging_kind``: ``"cube"``, the subclasses of
``ImagerCube``, or ``"continuum"``, those of ``ImagerContinuum``. A
deconvolver's is its ``model_basis``: ``"pixels"``, the subclasses of
``DeconvolverPixels``, or ``"taylor_terms"``, those of
``DeconvolverTaylorTerms``. The gridders form one family, the subclasses of
``Gridder``. For every registered class the tests check that it implements
the methods of its family with the signatures (parameter names, order, kinds
and defaults) that the family's base class declares and returns the family's
structures: the gridders and deconvolvers on tiny inputs, the imagers with
the stage functions they call replaced by recorders. Called with distinct
values that are not the defaults, every argument of an imager method reaches
a stage function under its own name, except those that ``NOT_FORWARDED``
lists.
"""

import collections
import importlib
import inspect
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import xradio.image.image_xds  # noqa: F401  (registers xr_img)

from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_SINGLE_FIELD,
)
from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
    check_model_products,
)
from astroviper.processing_functions.imaging.gridders.gridder_base import Gridder
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
    make_aw_term,
)
from astroviper.processing_functions.imaging.imager_base import Imager
from astroviper.processing_functions.imaging.imager_continuum_base import (
    ImagerContinuum,
)
from astroviper.processing_functions.imaging.imager_cube_base import ImagerCube
from astroviper.processing_functions.imaging.imager_registry import IMAGERS
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_base import (
    DeconvolverPixels,
    DeconvolverTaylorTerms,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)

# The imager imports this module in a call. If that were the first import, while a test has
# replaced a function that the module imports, it would keep the replacement.
from astroviper.processing_functions.imaging.residual_update import (  # noqa: F401
    predict_sky_model,
)
from astroviper.processing_functions.imaging.utils.plane_mapping import (
    get_polarization_map,
    get_time_map,
)
from tests.utils.continuum_images import make_runaway_taylor_image

# --------------------------------------------------------------------------
# The families: their base classes and the signatures of the gridders
# --------------------------------------------------------------------------

GRIDDER = {
    "resolve_gridding_kernel_params": "(gridding_kernel_params)",
    "make_gcf_xds": "(gridding_kernel_params, fft_padding)",
    "grid_layout": "(img_xds, leading_shape, uv_sampling, fft_padding, complex_dtype)",
    "grid": (
        "(ms_xds, img_xds, gcf_xds, weights, time_map, frequency_map,"
        " polarization_map, grid, normalization, ms_data_group_in_name, fft_padding,"
        " processing_function_threads, *, fft_backend='scipy', kernels=None)"
    ),
    "grid_uv_sampling": (
        "(ms_xds, img_xds, gcf_xds, weights, time_map, frequency_map,"
        " polarization_map, grid, normalization, ms_data_group_in_name, fft_padding,"
        " processing_function_threads, *, fft_backend='scipy', kernels=None)"
    ),
    "degrid": (
        "(ms_xds, img_xds, gcf_xds, grid, time_map, frequency_map,"
        " polarization_map, ms_data_group_in_name,"
        " ms_data_group_out_name, ms_data_group_out_modified, overwrite,"
        " fft_padding, processing_function_threads, description, *,"
        " fft_backend='scipy', kernels=None)"
    ),
    "uv_to_image": (
        "(img_xds, image_params, gcf_xds, image_data_group_in_name,"
        " image_data_group_out_name, image_data_group_out_modified, overwrite,"
        " image_data_variables_keep, processing_function_threads, fft_backend,"
        " complex_dtype, *, to_stokes=False, kernels=None)"
    ),
    "image_to_uv": (
        "(img_xds, image_params, gcf_xds, plane_dim, image_data_group_in_name,"
        " image_data_group_out_name, image_data_group_out_modified, overwrite,"
        " image_data_variables_keep, processing_function_threads, fft_backend,"
        " data_variables_to_process, complex_dtype, new_polarization_basis, *,"
        " kernels=None)"
    ),
}

IMAGER_FAMILIES = {"cube": ImagerCube, "continuum": ImagerContinuum}
DECONVOLVER_FAMILIES = {
    "pixels": DeconvolverPixels,
    "taylor_terms": DeconvolverTaylorTerms,
}


def _signature(function):
    """The signature of ``function`` without annotations, as a string."""
    signature = inspect.signature(function)
    return str(
        signature.replace(
            parameters=[
                parameter.replace(annotation=parameter.empty)
                for parameter in signature.parameters.values()
            ],
            return_annotation=signature.empty,
        )
    )


def _methods(cls):
    """The names of the static methods of ``cls``, inherited ones included."""
    return {
        name
        for name in dir(cls)
        if isinstance(inspect.getattr_static(cls, name), staticmethod)
    }


def _is_declaration(function):
    """Whether ``function`` is an abstract method of its interface."""
    return getattr(function, "__isabstractmethod__", False)


def _check_family(cls, base):
    """``cls`` derives from ``base``, the base class of its family, and has an
    implementation of every method of ``base`` with the signature there."""
    assert issubclass(cls, base)
    for method in _methods(base):
        function = getattr(cls, method)
        assert not _is_declaration(function), method
        assert _signature(function) == _signature(getattr(base, method)), method


def test_the_base_classes_declare_the_references():
    assert _methods(Imager) == set()
    assert _methods(Gridder) == set(GRIDDER)
    for method in GRIDDER:
        assert _signature(getattr(Gridder, method)) == GRIDDER[method]


@pytest.mark.parametrize("name", list(IMAGERS))
def test_every_imager_implements_its_family(name):
    imager = IMAGERS[name]
    _check_family(imager, IMAGER_FAMILIES[imager.imaging_kind])


@pytest.mark.parametrize("name", list(DECONVOLVERS))
def test_every_deconvolver_implements_its_family(name):
    deconvolver = DECONVOLVERS[name]
    _check_family(deconvolver, DECONVOLVER_FAMILIES[deconvolver.model_basis])


@pytest.mark.parametrize("name", list(GRIDDERS))
def test_every_gridder_implements_the_gridder_family(name):
    _check_family(GRIDDERS[name], Gridder)


# --------------------------------------------------------------------------
# Return structures of the gridders and deconvolvers, on tiny inputs
# --------------------------------------------------------------------------

N_PIXELS = 8
FFT_PADDING = 1.2
FREQUENCIES = np.array([1.0e9, 1.1e9])
VISIBILITY_DIMS = ("time", "baseline_id", "frequency", "polarization")
PLANE_DIMS = ("time", "frequency", "polarization")


def _tiny_measurement_set():
    rng = np.random.default_rng(0)
    shape = (2, 3, FREQUENCIES.size, 2)
    uvw = rng.uniform(-300.0, 300.0, (2, 3, 3))
    uvw[..., 2] = 0.0
    ms_xds = xr.Dataset(
        {
            "VISIBILITY": (
                VISIBILITY_DIMS,
                rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
            ),
            "UVW": (("time", "baseline_id", "uvw_label"), uvw),
            "WEIGHT_IMAGING": (VISIBILITY_DIMS, np.ones(shape)),
        },
        coords={"frequency": FREQUENCIES, "polarization": ["XX", "YY"]},
    )
    ms_xds.attrs["data_groups"] = {
        "corrected": {
            "correlated_data": "VISIBILITY",
            "uvw": "UVW",
            "weight_imaging": "WEIGHT_IMAGING",
        }
    }
    return ms_xds


def _with_beam(gridder, ms_xds, img_xds, gcf_xds):
    """The data and the kernels as the setup makes them for a gridder with a beam: three
    antennas that point at the middle of the image, with a round beam of 1e-3 rad."""
    axes = ("time", "antenna_name")
    ms_xdt = xr.DataTree(
        ms_xds.assign_coords(
            baseline_antenna1_name=("baseline_id", ["a", "a", "b"]),
            baseline_antenna2_name=("baseline_id", ["b", "c", "c"]),
        )
    )
    ms_xdt["antenna_xds"] = xr.DataTree(
        xr.Dataset(coords={"antenna_name": ["a", "b", "c"]})
    )
    ms_xdt["tangent_plane_geometry_xds"] = xr.DataTree(
        xr.Dataset(
            {
                "PHASE_CENTER_LM": (("time", "lm"), np.zeros((2, 2))),
                "POINTING_LM": ((*axes, "lm"), np.zeros((2, 3, 2))),
                "ANTENNA_AXES": (
                    (*axes, "antenna_axis", "lm"),
                    np.tile(np.eye(2), (2, 3, 1, 1)),
                ),
                "RECEPTOR_ANGLE": (axes, np.zeros((2, 3))),
                "CORRECTED_ANGLE": (axes, np.zeros((2, 3))),
                "BEAM_MODEL_MAP": ("antenna_name", [0, 0, 0]),
            },
            attrs={"circular_receptors": False},
        )
    )
    radius = np.linspace(0.0, 1e-3, 100)
    power_beam = (1.0 - (radius / radius[-1]) ** 2) ** 2
    aw_term_xds = make_aw_term(
        {"ms": ms_xdt},
        img_xds,
        {"ms": {"beam_models": [{}]}},
        "corrected",
        round_beam=(radius, np.tile(power_beam, (FREQUENCIES.size, 1))),
        w_term="w_term" in gridder.gcf_terms,
    )
    return ms_xdt, gcf_xds.assign(aw_term_xds.data_vars).assign_attrs(aw_term_xds.attrs)


def _tiny_image():
    image = xr.Dataset(
        coords={
            "time": [0.0],
            "frequency": FREQUENCIES,
            "polarization": ["XX", "YY"],
            "l": (np.arange(N_PIXELS) - N_PIXELS // 2) * -2.0e-5,
            "m": (np.arange(N_PIXELS) - N_PIXELS // 2) * 2.0e-5,
        }
    )
    image.attrs = {"type": "image_dataset", "data_groups": {"residual": {}}}
    return image


@pytest.mark.parametrize("name", list(GRIDDERS))
def test_every_gridder_returns_the_structures_of_the_family(name):
    """One sequence of calls, driven by the gridder's constants, as a caller makes it."""
    gridder = GRIDDERS[name]
    ms_xds = _tiny_measurement_set()
    img_xds = _tiny_image()
    gcf_xds = gridder.make_gcf_xds(None, FFT_PADDING)
    assert (gcf_xds is None) == (not gridder.gcf_terms)
    assert (gridder.resolve_gridding_kernel_params(None) is None) == (gcf_xds is None)
    if gridder.applies_beam:
        ms_xds, gcf_xds = _with_beam(gridder, ms_xds, img_xds, gcf_xds)
    time_map = get_time_map(img_xds, ms_xds)
    frequency_map = np.arange(FREQUENCIES.size)
    polarization_map = get_polarization_map(img_xds, ms_xds)
    image_params = {"image_size": [N_PIXELS, N_PIXELS], "fft_padding": FFT_PADDING}
    for method, uv_sampling, roles in (
        ("grid", False, gridder.grid_roles),
        ("grid_uv_sampling", True, gridder.grid_uv_sampling_roles),
    ):
        layout = gridder.grid_layout(
            img_xds, (1, FREQUENCIES.size, 2), uv_sampling, FFT_PADDING, np.complex128
        )
        assert isinstance(layout, tuple) and len(layout) == 4
        shape, dtype, spatial_dims, variable_type = layout
        assert isinstance(dtype, np.dtype)
        assert shape[:3] == (1, FREQUENCIES.size, 2)
        values = np.zeros(shape, dtype=dtype)
        assert isinstance(spatial_dims, tuple) and len(spatial_dims) == 2
        assert variable_type is None or isinstance(variable_type, str)
        normalization = np.zeros((1, FREQUENCIES.size, 2))
        returned = getattr(gridder, method)(
            ms_xds,
            img_xds,
            gcf_xds,
            ms_xds.WEIGHT_IMAGING.values,
            time_map,
            frequency_map,
            polarization_map,
            values,
            normalization,
            "corrected",
            FFT_PADDING,
            1,
        )
        assert returned is None
        assert values.any() and normalization.any()
        grid_name, normalization_name = roles.values()
        img_xds[grid_name] = ((*PLANE_DIMS, *spatial_dims), values)
        if variable_type is not None:
            img_xds[grid_name].attrs["type"] = variable_type
        img_xds[normalization_name] = (PLANE_DIMS, normalization)
    img_xds.attrs["data_groups"]["residual"] = {
        **gridder.grid_roles,
        **gridder.grid_uv_sampling_roles,
    }
    returned = gridder.uv_to_image(
        img_xds,
        image_params,
        gcf_xds,
        "residual",
        "residual",
        {"sky": "SKY_RESIDUAL", "point_spread_function": "POINT_SPREAD_FUNCTION"},
        True,
        [],
        1,
        "numpy",
        np.complex128,
    )
    assert returned is None
    assert {"SKY_RESIDUAL", "POINT_SPREAD_FUNCTION"} <= set(img_xds.data_vars)

    model_xds = _tiny_image()
    model_xds["SKY_MODEL"] = (
        (*PLANE_DIMS, "l", "m"),
        np.ones((1, FREQUENCIES.size, 2, N_PIXELS, N_PIXELS)),
    )
    model_xds.attrs["data_groups"] = {"model": {"sky": "SKY_MODEL"}}
    returned = gridder.image_to_uv(
        model_xds,
        image_params,
        gcf_xds,
        "frequency",
        "model",
        "model_uv",
        {"visibility": "VISIBILITY_MODEL"},
        True,
        ["sky"],
        1,
        "numpy",
        ["sky"],
        np.complex128,
        None,
    )
    assert returned is None
    model = model_xds[model_xds.attrs["data_groups"]["model_uv"][gridder.degrid_role]]
    returned = gridder.degrid(
        ms_xds,
        model_xds,
        gcf_xds,
        model.values,
        time_map,
        frequency_map,
        polarization_map,
        "corrected",
        "model",
        {"correlated_data": "VISIBILITY_MODEL"},
        True,
        FFT_PADDING,
        1,
        "Model visibilities.",
    )
    assert returned is None
    assert np.abs(ms_xds.VISIBILITY_MODEL.values).sum() > 0


@pytest.mark.parametrize("name", list(DECONVOLVERS))
def test_every_deconvolver_returns_the_structures_of_its_family(name):
    deconvolver = DECONVOLVERS[name]
    if deconvolver.model_basis == "pixels":
        n = 16
        yy, xx = np.mgrid[0:n, 0:n]
        psf = np.exp(-((yy - n // 2) ** 2 + (xx - n // 2) ** 2) / (2 * 1.5**2))
        psf = np.broadcast_to(psf, (1, 1, 2, n, n)).copy()
        residual = 3.0 * np.roll(psf, (-3, -2), axis=(3, 4))
        model = np.zeros_like(residual)
        results = deconvolver.deconvolve(
            residual, psf, model, {"gain": 0.2, "max_iter": 5, "threshold": 0.0}
        )
        assert isinstance(results, dict)
        assert {"iterations_performed", "stop_code"} <= set(results)
        for key, value in results.items():
            assert np.shape(value) == (1, 1, 2), key
        assert model.any()
        residual_da = xr.DataArray(residual)
        assert deconvolver.prepare_restoration(residual_da, xr.DataArray(psf)) is (
            residual_da
        )
    else:
        assert deconvolver.model_basis == "taylor_terms"
        img_xds = make_runaway_taylor_image()
        params = {"gain": 0.1, "max_iter": 3}
        img_xds.attrs["input_validation"] = {
            "model_products": check_model_products(
                img_xds,
                {"deconvolver": name, "cycle_control_params": params},
                mode=CONTINUUM_SINGLE_FIELD,
                image_data_group_in_name="residual",
                image_data_group_out_name="model",
            )
        }
        returned = deconvolver.deconvolve(
            img_xds,
            params,
            "SKY_RESIDUAL",
            "POINT_SPREAD_FUNCTION",
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION",
            "residual",
            "model",
        )
        assert isinstance(returned, tuple) and len(returned) == 2
        imaging_dict, timing_df = returned
        assert isinstance(imaging_dict, dict) and imaging_dict
        assert isinstance(timing_df, pd.DataFrame) and len(timing_df) == 1
        assert img_xds.SKY_MODEL.any()
        residual_da = img_xds.SKY_RESIDUAL
        restoration = deconvolver.prepare_restoration(
            residual_da, img_xds.POINT_SPREAD_FUNCTION
        )
        assert isinstance(restoration, xr.DataArray)
        assert restoration is not residual_da
        assert restoration.dims == residual_da.dims
        assert restoration.shape == residual_da.shape

        psf = np.zeros((3, 16, 16))
        psf[0, 8, 8], psf[2, 8, 8] = 1.0, 0.1
        residual = np.zeros((2, 16, 16))
        residual[1, 5, 6] = 0.1
        model = np.zeros_like(residual)
        result = deconvolver.clean_plane(
            residual, psf, model, np.ones((16, 16)), 5, 0.05, params, all_terms=True
        )
        assert isinstance(result, dict)
        assert {"iterations_performed", "stop_code", "peak_residual"} <= set(result)
        assert 0 < model[1, 5, 6] < 1
        np.testing.assert_allclose(residual[1, 5, 6], 0.1 * (1 - model[1, 5, 6]))
        before = residual.copy()
        args = (residual, psf, model, np.ones((16, 16)), 5, 0.0, params)
        result = deconvolver.clean_plane(*args, all_terms=True, update_residual=False)
        assert result["iterations_performed"] == 5
        np.testing.assert_array_equal(residual, before)


# --------------------------------------------------------------------------
# The imagers: forwarding and return structures, the stage functions recorded
# --------------------------------------------------------------------------

# What only an imager with the beam model of each antenna takes.
BEAMS_OF_THE_SETUP = {
    "beam_models": "refused",
    "beam_params": "refused",
    "taylor_setup_sums_xds": "refused",
    "psf_region_size": "refused",
    "restoring_beam": "refused",
}
# The arguments of each imager method that do not reach a stage function
# under their own names: "unused"; "refused", every value but ``None`` is an
# error; "read", the method uses the value itself (to decide, to derive what it
# passes on, or to return it); or "as <name>", passed on unchanged under another
# name. A method not listed forwards every argument under its own name.
NOT_FORWARDED = {
    "cube_single_field": {
        "imaging_setup": {"cycle_control_params": "read"},
        "residual_update": {
            "model_exists": "read",
            "processing_set_data_group_name": "as ms_data_group_in_name",
            "single_precision_image": "read",
            "input_checked": "read",
            "setup_products": "read",
            # Of the model visibilities with beam models, which are another case below.
            "visibility_prediction_params": "unused",
        },
        "imaging_conclude": {
            "cycle_control_params": "read",
            "model_exists": "read",
            "restore": "read",
            "image_data_variables_keep": "read",
        },
    },
    "cube_mosaic": {
        "imaging_setup": {
            "cycle_control_params": "read",
            "processing_set_data_group_name": "as ms_data_group_in_name",
        },
        "residual_update": {
            "model_exists": "read",
            "processing_set_data_group_name": "unused",
            "single_precision_image": "read",
            "input_checked": "read",
        },
        "imaging_conclude": {
            "cycle_control_params": "read",
            "model_exists": "read",
            "restore": "read",
            "image_data_variables_keep": "read",
        },
    },
    "continuum_single_field": {
        "imaging_setup": {"single_precision_image": "read", **BEAMS_OF_THE_SETUP},
        "residual_update": {
            "model_uv_xds": "as model_xds",
            "model_xds": "unused",
            "primary_beam_xds": "unused",
            "processing_set_data_group_name": "as ms_data_group_in_name",
            "instrument_polarization_basis": "unused",
            "image_data_variables_keep": "unused",
            "observed_visibility_grid_xds": "unused",
            "sky_xds": "refused",
            "setup_products": "refused",
            "visibility_prediction_params": "refused",
        },
        "prepare_combine": {
            "img_xds": "read",
            "image_params": "unused",
            "primary_beam_xds": "unused",
            "single_precision_image": "unused",
            "processing_function_threads": "unused",
            "fft_backend": "unused",
            "visibility_memory_mode": "unused",
            "is_first_cycle": "unused",
            "primary_beam_limit": "unused",
            "imager_params": "unused",
            "gridder": "unused",
            "gridding_kernel_params": "unused",
            "kernels": "unused",
            "taylor_sums_xds": "refused",
            "setup_products": "refused",
        },
        "additive_variables": {
            "gridder": "read",
            "is_first_cycle": "read",
            "restore": "read",
            "imager_params": "unused",
        },
        "combine": {
            "config": "read",
            "static_xds": "unused",
            "initialize_static_products": "read",
        },
        "static_products": {
            "config": "read",
            "static_image_variable_names": "read",
        },
        "fit_primary_beam_taylor": {"input_data": "read", "input_params": "read"},
        "prepare_model_uv": {"input_params": "read"},
        "imaging_conclude": {
            "primary_beam_key": "unused",
            "input_checked": "read",
            "setup_products": "refused",
        },
        "model_update": {"setup_products": "refused", "sky_xds": "refused"},
    },
    "continuum_mvc_single_field": {
        "imaging_setup": {
            "single_precision_image": "read",
            "image_data_variables_keep": "unused",
            "make_primary_beam_taylor": "unused",
            "input_checked": "read",
            **BEAMS_OF_THE_SETUP,
        },
        "residual_update": {
            "model_uv_xds": "unused",
            "processing_set_data_group_name": "as ms_data_group_in_name",
            "image_data_variables_keep": "unused",
            "observed_visibility_grid_xds": "as observed_grid_xds",
            "sky_xds": "refused",
            "setup_products": "refused",
            "visibility_prediction_params": "refused",
        },
        "prepare_combine": {
            "gridder": "read",
            "primary_beam_xds": "read",
            "single_precision_image": "read",
            "visibility_memory_mode": "read",
            "is_first_cycle": "read",
            "imager_params": "read",
            "taylor_sums_xds": "refused",
            "setup_products": "refused",
        },
        "additive_variables": {
            "gridder": "unused",
            "is_first_cycle": "read",
            "restore": "unused",
            "imager_params": "read",
        },
        "combine": {
            "img_xds": "as contributions",
            "config": "read",
            "static_xds": "unused",
            "initialize_static_products": "read",
        },
        "static_products": {
            "img_xds": "read",
            "config": "read",
            "static_image_variable_names": "read",
        },
        "fit_primary_beam_taylor": {"input_data": "read", "input_params": "unused"},
        "prepare_model_uv": {
            "model_xds": "unused",
            "input_params": "unused",
            "input_checked": "unused",
        },
        "imaging_conclude": {"input_checked": "read", "setup_products": "refused"},
        "model_update": {"setup_products": "refused", "sky_xds": "refused"},
    },
    "continuum_mvc_wide_field": {
        "imaging_setup": {
            "single_precision_image": "read",
            "image_data_variables_keep": "unused",
            "make_primary_beam_taylor": "unused",
            "input_checked": "read",
            "restoring_beam": "read",
        },
        "residual_update": {
            "model_uv_xds": "unused",
            "model_xds": "unused",
            "primary_beam_xds": "unused",
            "processing_set_data_group_name": "as ms_data_group_in_name",
            "instrument_polarization_basis": "unused",
            "image_data_variables_keep": "unused",
            "visibility_memory_mode": "unused",
            "observed_visibility_grid_xds": "unused",
            "image_data_group_in_name": "unused",
            "input_checked": "read",
        },
        "prepare_combine": {
            "gridder": "read",
            "primary_beam_xds": "unused",
            "single_precision_image": "read",
            "visibility_memory_mode": "unused",
            "is_first_cycle": "unused",
            "primary_beam_limit": "unused",
            "imager_params": "unused",
            "setup_products": "read",
        },
        "additive_variables": {
            "gridder": "unused",
            "is_first_cycle": "read",
            "restore": "unused",
            "imager_params": "unused",
        },
        "combine": {
            "config": "read",
            "static_xds": "unused",
            "initialize_static_products": "read",
        },
        "static_products": {
            "img_xds": "unused",
            "config": "unused",
            "static_image_variable_names": "read",
        },
        "fit_primary_beam_taylor": {"input_data": "unused", "input_params": "unused"},
        "prepare_model_uv": {
            "model_xds": "unused",
            "input_params": "unused",
            "input_checked": "unused",
        },
        "imaging_conclude": {
            "primary_beam_key": "unused",
            "deconvolver": "unused",
            "input_checked": "read",
        },
        "model_update": {
            "image_data_group_out_name": "unused",
            "input_checked": "read",
            "product_config": "unused",
            "hessian_cache": "unused",
            "setup_products": "read",
        },
        "install_model": {"model_xds": "as sky_xds"},
    },
}
# The imager of a mosaic calls the methods of the one of a single field, or inherits them.
NOT_FORWARDED["continuum_mvc_mosaic"] = {
    **NOT_FORWARDED["continuum_mvc_wide_field"],
    "imaging_setup": {
        "processing_set_data_group_name": "as ms_data_group_in_name",
    },
    "residual_update": {"processing_set_data_group_name": "unused"},
    "combine": {},
    "model_update": {},
    "imaging_conclude": {},
}

# Distinct values, none a default, for the arguments of these names.
DISTINCT = {
    "processing_function_threads": 7,
    "fft_backend": "numpy",
    "kernels": "fast",
    "input_checked": True,
    "single_precision_image": False,
    "instrument_polarization_basis": "circular",
    "psf_fitting_method": "casa",
    "gridder": "direct_fourier_transform",
    "processing_set_data_group_name": "ps_in",
    "ps_data_group_name": "ps_imaging",
    "image_data_group_in_name": "image_in",
    "image_data_group_out_name": "image_out",
    "image_data_group_name": "image_group",
    "image_data_group_in_residual_name": "residual_in",
    "restoration_output": "both",
    "visibility_memory_mode": "in_memory",
    "imager_params": {"mvc_model_update_approximation": "channel_psf"},
    "primary_beam_limit": 0.35,
    "model_exists": True,
    "is_first_cycle": False,
    "restore": True,
}

IMAGING = "astroviper.processing_functions.imaging"
SETUP = f"{IMAGING}.imaging_setup.imaging_setup"
PSF = f"{IMAGING}.imaging_setup.make_point_spread_function"
VISIBILITY_MODEL = f"{IMAGING}.residual_update.make_visibility_model"
SKY_MODEL_PREDICTION = f"{IMAGING}.residual_update.predict_sky_model"
CHI_SQUARED = f"{IMAGING}.residual_update.chi_squared"
MOSAIC_CHECKS = f"{IMAGING}.config_check.mosaic"
TANGENT_PLANE = f"{IMAGING}.imaging_setup.tangent_plane_geometry"
MOSAIC_WEIGHTS = (
    "astroviper.processing_functions.imaging.imaging_setup.imaging_weighting."
    "mosaic_imaging_weights"
)
MOSAIC_BEAM = f"{IMAGING}.imaging_setup.mosaic_beam"
REGION_PSF = f"{IMAGING}.imaging_setup.make_region_point_spread_functions"
WEIGHT_MATRIX = f"{IMAGING}.normalization.weight_matrix"
RESIDUAL_VISIBILITIES = f"{IMAGING}.residual_update.calculate_residual_visibilities"
UNDECONVOLVED = f"{IMAGING}.residual_update.make_undeconvolved_image"
RESIDUAL_GRID = f"{IMAGING}.residual_update.make_residual_visibility_grid"
RESIDUAL_UPDATE = f"{IMAGING}.residual_update.residual_update"
MODEL_UPDATE = f"{IMAGING}.model_update.model_update"
UPDATE_TAYLOR_SKY = f"{IMAGING}.model_update.update_taylor_sky"
RESTORE = f"{IMAGING}.imaging_conclude.restore"
POLARIZATION_TO_NORTH = f"{IMAGING}.imaging_conclude.polarization_to_north"
UTILS = f"{IMAGING}.utils"
CONTINUUM_BASE = f"{IMAGING}.imager_continuum_base"
TAYLOR_PLANES = f"{IMAGING}.utils.taylor_planes"
UV_GRID = f"{IMAGING}.utils.uv_grid_coverage"
MFS = f"{IMAGING}.imager_continuum_single_field"
MVC = f"{IMAGING}.imager_continuum_mvc_single_field"
WIDE_FIELD = f"{IMAGING}.imager_continuum_mvc_wide_field"
CONTINUUM_MOSAIC = f"{IMAGING}.imager_continuum_mvc_mosaic"
TAYLOR_SETUP = f"{IMAGING}.imaging_setup.taylor_setup_sums"
TAYLOR_REGIONS = f"{IMAGING}.imaging_setup.taylor_region_functions"
WIDE_FIELD_PRODUCTS = f"{IMAGING}.imaging_setup.wide_field_products"
TAYLOR_PREDICTION = f"{IMAGING}.residual_update.predict_taylor_sky"
TAYLOR_SUMS = f"{IMAGING}.residual_update.taylor_sky_sums"
TAYLOR_NORMALIZATION = f"{IMAGING}.normalization.taylor_normalization"
RESTORE_TAYLOR_SKY = f"{IMAGING}.imaging_conclude.restore_taylor_sky"
RESIDUAL_CHECKS = f"{IMAGING}.config_check.param_check_residual_update"
CONTINUUM_PRIMARY_BEAM = f"{IMAGING}.primary_beam.continuum_primary_beam"
AUTO_MASK = "astroviper.processing_functions.image_analysis.make_auto_mask"
POLARIZATION = (
    "astroviper.processing_functions.image_analysis.transform_polarization_basis"
)
TAYLOR_DIMS = ("time", "taylor_term", "polarization", "l", "m")

# What a builder gives the test: the check of the return value, the values of
# the arguments the method reads, the entries of dict arguments that must
# reach a stage function under their own names, and the arguments that this
# branch of the method forwards although ``NOT_FORWARDED`` lists them.
Case = collections.namedtuple(
    "Case", "check overrides entries forwarded", defaults=((),)
)


class _Token:
    """A distinct value that the method passes on without looking at it."""

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"<{self.name}>"


class _Unused:
    """The value of an argument the method must not use: any use fails."""

    def __init__(self, name):
        object.__setattr__(self, "_name", name)

    def __repr__(self):
        return f"<unused {object.__getattribute__(self, '_name')}>"

    def _refuse(self, *args, **kwargs):
        raise AssertionError(f"{self!r} was used")

    __getattr__ = __setattr__ = __call__ = __bool__ = __eq__ = __hash__ = _refuse
    __iter__ = __len__ = __getitem__ = __contains__ = __str__ = __format__ = _refuse


class _Stages:
    """Stage functions replaced by recorders of the arguments they receive."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.calls = []
        self.not_called = []

    def recorder(self, function, returns):
        """A recorder with the signature of ``function`` that returns
        ``returns``, or ``returns(*args)`` when it is a function."""
        signature = inspect.signature(function)
        name = function.__qualname__
        self.not_called.append(name)

        def record(*args, **kwargs):
            if name in self.not_called:
                self.not_called.remove(name)
            self.calls.append(signature.bind(*args, **kwargs).arguments)
            return returns(*args) if inspect.isfunction(returns) else returns

        return record

    def replace(self, module, name, returns):
        module = importlib.import_module(module)
        self.monkeypatch.setattr(
            module, name, self.recorder(getattr(module, name), returns)
        )


def _tuple(result, length):
    assert isinstance(result, tuple) and len(result) == length
    return result


def _is(expected):
    def check(result):
        assert result is expected

    return check


def _taylor_plane():
    return xr.DataArray(np.ones((1, 2, 1, 2, 2)), dims=TAYLOR_DIMS)


def _passes_on(module, name):
    """A method that returns what the one stage function it calls returns."""

    def build(stages):
        result = _Token(f"result of {name}")
        stages.replace(module, name, result)
        return Case(_is(result), {}, {})

    return build


def _changes_in_place(module, name):
    """A method that changes its image in place through the one stage function
    it calls, and returns nothing."""

    def build(stages):
        stages.replace(module, name, None)
        return Case(_is(None), {}, {})

    return build


def _cube_imaging_setup(stages):
    setup_df = pd.DataFrame({"T_setup": [0.0]})
    subtraction_psf = _Token("subtraction PSF")
    responses = _Token("antenna responses")
    stages.replace(
        SETUP,
        "imaging_setup_single_field",
        (setup_df, {"antenna_responses": responses}),
    )
    stages.replace(
        PSF,
        "make_subtraction_point_spread_function_single_field",
        (subtraction_psf, None),
    )

    def check(result):
        timing_df, setup_products = _tuple(result, 2)
        assert timing_df is setup_df
        assert list(timing_df) == ["T_setup", "T_subtraction_psf"]
        assert setup_products == {
            "deconvolve_params": {"subtraction_psf_cube": subtraction_psf},
            "antenna_responses": responses,
        }

    overrides = {
        "img_xds": xr.Dataset(coords={"polarization": ["XX", "YY"]}),
        "cycle_control_params": {"exact_psf_subtraction": True, "max_iter": 5},
    }
    return Case(check, overrides, {})


def _cube_residual_update(stages, beam_models=False):
    """A later cycle: the operations of the stage, in the order of the method."""
    stokes = {"polarization": ["I"]}
    img_xds = xr.Dataset(
        {"SKY_RESIDUAL": (TAYLOR_DIMS, np.zeros((1, 1, 1, 2, 2)))},
        coords=stokes,
        attrs={
            "type": "image_dataset",
            "data_groups": {
                DISTINCT["image_data_group_out_name"]: {"sky": "SKY_RESIDUAL"}
            },
        },
    )
    dims = ("time", "frequency", "polarization", "l", "m")
    model = xr.DataArray([[[[[0.0, 1.0], [2.0, 0.0]]]]], stokes, dims, name="SKY_MODEL")
    grid_df = pd.DataFrame({"T_vis_grid": [0.5]})

    def make_residual_image(image):
        if beam_models:  # the prediction, here a recorder, deletes the old image
            del image["SKY_RESIDUAL"]
        assert "SKY_RESIDUAL" not in image
        image["SKY_RESIDUAL"] = _taylor_plane()
        group = image.attrs["data_groups"][DISTINCT["image_data_group_out_name"]]
        group["sky"] = "SKY_RESIDUAL"

    class RecordingGridder:
        grid_roles = GRIDDERS["anti_alias"].grid_roles
        make_gcf_xds = stages.recorder(Gridder.make_gcf_xds, _Token("gcf_xds"))
        uv_to_image = stages.recorder(Gridder.uv_to_image, make_residual_image)

    stages.monkeypatch.setitem(GRIDDERS, DISTINCT["gridder"], RecordingGridder)
    if beam_models:
        parts = ("direct_sum", "degridder_table", "degridder", "degridder_error")
        timing = {f"T_{part}": 0.01 * i for i, part in enumerate(parts, 1)}
        stages.replace(
            SKY_MODEL_PREDICTION,
            "predict_sky_model_visibilities",
            (model, {"T_transform_pol": 0.2, "T_degrid": 0.3, **timing}),
        )
        stages.replace(WEIGHT_MATRIX, "apply_flat_noise_matrix", None)
        stages.replace(CHI_SQUARED, "add_chi_squared", None)
    else:
        stages.replace(
            VISIBILITY_MODEL,
            "predict_model_visibilities_single_field",
            (model, 0.1, 0.2, 0.3),
        )
    stages.replace(RESIDUAL_VISIBILITIES, "calculate_residual_visibilities", None)
    stages.replace(UNDECONVOLVED, "make_undeconvolved_image_single_field", grid_df)
    stages.replace(POLARIZATION, "transform_polarization_basis", None)

    def check(timing_df):
        assert isinstance(timing_df, pd.DataFrame)
        assert img_xds.SKY_RESIDUAL.attrs == (
            {"sky_convention": "flat_noise", "linear_polarization_axis": "m"}
            if beam_models
            else {}
        )
        assert img_xds.SKY_MODEL.identical(model)
        # The cycles with beam models keep the sky model as a list of its pixels.
        kept = overrides["setup_products"].get("model_pixels", {})
        assert {plane: p.pixels.tolist() for plane, p in kept.items()} == (
            {(0, 0, 0): [1, 2]} if beam_models else {}
        )
        assert list(timing_df) == [
            "T_gcf",
            "T_degrid",
            "T_fft_degrid",
            "T_residual_vis",
            *(timing if beam_models else []),
            "T_grid",
            "T_fft_grid",
            "T_transform_pol",
            *(["T_flat_noise"] if beam_models else []),
            "T_vis_grid",
            *(["T_chi_squared"] if beam_models else []),
        ]
        if beam_models:
            assert timing_df[list(timing)].iloc[0].to_dict() == timing
            to_delete = "image_data_variables_delete"
            assert [c[to_delete] for c in stages.calls if to_delete in c] == [
                ["SKY_RESIDUAL"]
            ]
        assert timing_df.T_fft_degrid[0] == (0.0 if beam_models else 0.1)
        assert timing_df.T_degrid[0] == 0.3
        assert timing_df.T_transform_pol[0] >= 0.2 and len(timing_df) == 1

    overrides = {
        "img_xds": img_xds,
        "image_params": {"fft_padding": 1.3},
        "setup_products": {"deconvolve_params": {}},
    }
    entries = {"image_params": ("fft_padding",)}
    if not beam_models:
        return Case(check, overrides, entries)
    overrides["setup_products"].update(
        antenna_responses=_Token("antenna_responses"),
        normalization_xds=_Token("normalization_xds"),
    )
    entries["setup_products"] = ("normalization_xds",)
    return Case(
        check,
        overrides,
        entries,
        forwarded=("setup_products", "visibility_prediction_params"),
    )


def _cube_residual_update_with_beam_models(stages):
    return _cube_residual_update(stages, beam_models=True)


def _mosaic_imaging_setup(stages, with_regions=True):
    """With the default size of the regions, or without regions."""
    setup_df = pd.DataFrame({"T_wide_field_products": [2.0], "T_weights": [3.0]})
    products = {"antenna_responses": _Token("antenna responses")}
    side_lobe = (("time", "frequency", "polarization"), np.full((1, 2, 4), 0.1))
    group = {"max_sidelobe_point_spread_function": "SIDE_LOBE"}
    img_xds = xr.Dataset(
        {"SIDE_LOBE": side_lobe},
        coords={"frequency": ("frequency", [1.4e9, 1.5e9], {"units": "Hz"})},
        attrs={"data_groups": {DISTINCT["image_data_group_out_name"]: group}},
    )
    region_psf_xds = xr.Dataset(
        {
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": (
                ("time", "frequency", "region"),
                [[[0.2, 0.3], [0.5, 0.4]]],
            )
        }
    )
    stages.replace(TANGENT_PLANE, "add_tangent_plane_data_group", None)
    stages.replace(MOSAIC_CHECKS, "find_times_that_reach_image", {})
    if with_regions:
        controls = {"max_iter": 5, "primary_beam_limit": 0.3}
        stages.replace(MOSAIC_BEAM, "default_psf_region_size", 0.01)
        stages.replace(REGION_PSF, "region_margin", 0.002)
        stages.replace(REGION_PSF, "make_region_point_spread_functions", region_psf_xds)
        of_setup = {**products, "normalization_with_margin_xds": _Token("margin")}
    else:
        controls = {"max_iter": 5, "psf_region_size": None}
        of_setup = products
    has_weights = _Token("whether the data have imaging weights")
    stages.replace(MOSAIC_WEIGHTS, "prepare_mosaic_imaging_weights", has_weights)
    stages.replace(SETUP, "imaging_setup_single_field", (setup_df, of_setup))

    def check(result):
        timing_df, setup_products = _tuple(result, 2)
        assert timing_df is setup_df and timing_df.T_wide_field_products[0] >= 2.0
        assert timing_df.T_weights[0] >= 3.0
        assert ("T_region_psf" in timing_df) == with_regions
        deconvolve_params = {"region_psf_xds": region_psf_xds} if with_regions else {}
        assert setup_products == {"deconvolve_params": deconvolve_params, **products}
        _, add_group, *of_size, make_weights, setup = stages.calls[
            : 6 if with_regions else 4
        ]
        assert make_weights["ms_data_group_name"] == "tangent_plane"
        assert setup["has_imaging_weights"] is has_weights
        assert add_group["ms_data_group_out_name"] == "tangent_plane"
        assert setup["processing_set_data_group_name"] == "tangent_plane"
        assert setup["psf_beam_overlap"] is True
        assert setup["margin"] == (0.002 if with_regions else 0.0)
        if with_regions:
            make_psfs = stages.calls[6]
            assert of_size[0]["frequency"] == 1.5e9
            assert of_size[1]["psf_region_size"] == make_psfs["psf_region_size"] == 0.01
            assert make_psfs["ms_data_group_in_name"] == "tangent_plane"
            # The largest of all regions, for all polarizations.
            largest = img_xds.MAX_SIDELOBE_ALL_REGIONS
            assert largest.dims == img_xds.SIDE_LOBE.dims
            assert largest.values.tolist() == [[4 * [0.3], 4 * [0.5]]]
            assert img_xds.frequency.attrs == {"units": "Hz"}

    two_phase_centers = (("time", "sky_dir_label"), [[1.0, 0.5], [1.01, 0.5]])
    geometry_xds = xr.Dataset({"PHASE_CENTER_RA_DEC": two_phase_centers})
    overrides = {
        "ps_xdt": {"ms_0": {"observation_geometry_xds": geometry_xds}},
        "img_xds": img_xds,
        "cycle_control_params": controls,
    }
    entries = {"cycle_control_params": ("primary_beam_limit",)} if with_regions else {}
    return Case(check, overrides, entries)


def _mosaic_imaging_setup_without_regions(stages):
    return _mosaic_imaging_setup(stages, with_regions=False)


def _mosaic_residual_update(stages):
    case = _cube_residual_update(stages, beam_models=True)

    def check(timing_df):
        case.check(timing_df)
        groups = [
            call[name]
            for call in stages.calls
            for name in ("ms_data_group_in_name", "ms_data_group_in_observed")
            if name in call
        ]
        assert groups == ["tangent_plane"] * 2 + ["cycle_residual"] * 2

    # A mosaic always has beam models.
    return case._replace(check=check, forwarded=())


def _cube_imaging_conclude(stages, beam_models=False):
    restore_df = pd.DataFrame({"T_restore": [0.5]})
    stages.replace(RESTORE, "restore_image", restore_df)
    residual = _taylor_plane()
    if beam_models:
        residual.attrs["sky_convention"] = "flat_noise"
        stages.replace(POLARIZATION_TO_NORTH, "turn_polarization_to_north", None)
    overrides = {
        "img_xds": xr.Dataset(
            {"SKY_RESIDUAL": residual},
            attrs={"data_groups": {"residual": {"sky": "SKY_RESIDUAL"}}},
        ),
        "cycle_control_params": {"primary_beam_limit": 0.3},
        "image_data_variables_keep": ["sky_model"],
    }

    def check(timing_df):
        assert list(timing_df) == ["T_restore", "T_polarization_to_north"]
        assert timing_df.T_restore.tolist() == [0.5]

    return Case(check if beam_models else _is(restore_df), overrides, {})


def _cube_imaging_conclude_with_beam_models(stages):
    return _cube_imaging_conclude(stages, beam_models=True)


def _continuum_setup(stages):
    """The preparation both continuum setups start with; their image_params."""
    stages.replace(SETUP, "prepare_continuum_setup", (0.5, True))
    stages.replace(SETUP, "continuum_setup_timing", lambda *args: args)
    return {"n_taylor_terms": 2, "reference_frequency": 1.4e9}


def _continuum_setup_check(psf_df):
    def check(result):
        timing, setup_products = _tuple(result, 2)
        assert setup_products == {}
        T_weights, T_psf, T_primary_beam, n_terms, frequency, calculated, df = timing
        assert (T_weights, n_terms, frequency, calculated) == (0.5, 2, 1.4e9, True)
        assert df is psf_df
        assert isinstance(T_psf, float) and isinstance(T_primary_beam, float)

    return check


def _mfs_imaging_setup(stages):
    image_params = _continuum_setup(stages)
    psf_df = pd.DataFrame({"T_psf": [0.0]})
    stages.replace(PSF, "make_point_spread_function_continuum_single_field", psf_df)
    stages.replace(MFS, "mfs_channel_imaging_weight_sums", _Token("weight sums"))
    stages.replace(SETUP, "convert_primary_beam_to_reference_frequency", None)
    overrides = {"make_primary_beam_taylor": True, "image_params": image_params}
    return Case(_continuum_setup_check(psf_df), overrides, {})


def _continuum_residual_update(stages):
    """The inputs and the timing frame that both continuum residual updates use."""
    inputs = (2, 1.4e9, np.complex128, 1.3, _Token("gcf_xds"), 0.25)
    stages.replace(RESIDUAL_UPDATE, "continuum_gridding_inputs", inputs)
    stages.replace(
        RESIDUAL_UPDATE, "continuum_residual_update_timing", lambda *args: args
    )


def _continuum_residual_update_check(grid_df):
    def check(timing):
        T_gcf, T_degrid, T_residual_vis, T_grid, n_terms, _, df = timing
        assert df is grid_df
        assert (T_gcf, T_residual_vis, n_terms) == (0.25, 0.5, 2)
        assert isinstance(T_degrid, float) and isinstance(T_grid, float)

    return check


def _mfs_residual_update(stages):
    _continuum_residual_update(stages)
    grid_df = pd.DataFrame()
    stages.replace(
        VISIBILITY_MODEL, "make_visibility_model_continuum_single_field", None
    )
    stages.replace(RESIDUAL_VISIBILITIES, "residual_visibilities_to_grid", ("ps", 0.5))
    stages.replace(
        UNDECONVOLVED, "make_undeconvolved_image_continuum_single_field", grid_df
    )
    check = _continuum_residual_update_check(grid_df)
    return Case(check, {"img_xds": xr.Dataset()}, {})


def _mfs_prepare_combine(stages):
    def check(T_local_ifft):
        assert T_local_ifft == 0.0

    return Case(check, {"img_xds": xr.Dataset()}, {})


def _additive_variables(stages):
    def check(result):
        assert isinstance(result, tuple) and result
        assert all(isinstance(name, str) for name in result)

    return Case(check, {}, {})


def _mfs_combine(stages):
    img_xds = xr.Dataset({"SKY_RESIDUAL": (TAYLOR_DIMS, np.zeros((1, 2, 1, 2, 2)))})
    gridder = SimpleNamespace(
        make_gcf_xds=stages.recorder(Gridder.make_gcf_xds, _Token("gcf_xds")),
        uv_to_image=stages.recorder(Gridder.uv_to_image, None),
    )
    stages.monkeypatch.setitem(GRIDDERS, DISTINCT["gridder"], gridder)
    stages.replace(TAYLOR_PLANES, "check_continuum_taylor_layout", None)
    config = {
        "gridding_kernel_params": _Token("gridding_kernel_params"),
        "image_data_variables_keep": _Token("image_data_variables_keep"),
        "processing_function_threads": DISTINCT["processing_function_threads"],
        "fft_backend": DISTINCT["fft_backend"],
        "complex_dtype": _Token("complex_dtype"),
        "kernels": DISTINCT["kernels"],
    }
    passed_on = tuple(config)
    config.update(
        gridder=DISTINCT["gridder"],
        image_params={"fft_padding": 1.3},
        n_taylor_terms=2,
        reference_frequency=1.4e9,
        image_data_group_in_name=DISTINCT["image_data_group_name"],
    )
    overrides = {
        "img_xds": img_xds,
        "config": config,
        "initialize_static_products": True,
    }
    return Case(_is(None), overrides, {"config": passed_on})


def _mfs_static_products(stages):
    stages.replace(MFS, "finalize_reference_primary_beam", None)

    def check(result):
        image_names, names = _tuple(result, 2)
        assert (
            image_names == names == ("SKY", "UV_SAMPLING", "UV_SAMPLING_NORMALIZATION")
        )

    overrides = {
        "config": {
            "image_data_variables_keep": ["uv_sampling"],
            "reference_frequency": 1.4e9,
            "image_data_group_in_name": DISTINCT["image_data_group_name"],
        },
        "static_image_variable_names": ("SKY",),
    }
    return Case(check, overrides, {})


def _fit_primary_beam_taylor(module, name, input_params):
    def build(stages):
        fit = xr.DataArray(np.zeros(1), dims="x", name="PRIMARY_BEAM_TAYLOR")
        stages.replace(module, name, fit)

        def check(result):
            assert isinstance(result, xr.Dataset)
            assert list(result.data_vars) == ["PRIMARY_BEAM_TAYLOR"]

        overrides = {"input_data": {"image": xr.Dataset()}}
        if input_params is not None:
            overrides["input_params"] = dict(input_params)
        entries = {"input_params": ("primary_beam_limit",)} if input_params else {}
        return Case(check, overrides, entries)

    return build


def _mfs_prepare_model_uv(stages):
    model_uv_xds = _Token("model_uv_xds")
    stages.replace(MFS, "prepare_model_uv_continuum_single_field", model_uv_xds)
    keys = (
        "image_params",
        "instrument_polarization_basis",
        "single_precision_image",
        "processing_function_threads",
        "fft_backend",
        "gridding_kernel_params",
        "kernels",
        "gridder",
    )
    input_params = {key: DISTINCT.get(key, _Token(key)) for key in keys}
    return Case(
        _is(model_uv_xds), {"input_params": input_params}, {"input_params": keys}
    )


def _continuum_imaging_conclude(stages, module, correction):
    """The continuum restore: the shared steps of restore.py around the
    imager's own correction for the primary beam (``correction`` of
    ``module``), which ``restoration_output="both"`` asks for."""
    img_xds = xr.Dataset(
        {"SKY_RESIDUAL": _taylor_plane(), "SKY_MODEL": _taylor_plane()}
    )
    prepared = _Token("prepared arrays")
    timing_df = _Token("timing frame")
    stages.replace(
        RESTORE, "resolve_continuum_restoration_products", ("SKY_RESIDUAL", "SKY_MODEL")
    )
    stages.replace(RESTORE, "resolve_restoration_continuum_mode", "mode")
    stages.replace(RESTORE, "prepare_continuum_restoration", prepared)
    stages.replace(module, correction, ({}, {}, None, None))
    stages.replace(RESTORE, "write_continuum_restoration", timing_df)
    return Case(_is(timing_df), {"img_xds": img_xds, "restoration_output": "both"}, {})


def _mfs_imaging_conclude(stages):
    return _continuum_imaging_conclude(
        stages, MFS, "restore_mfs_primary_beam_corrected"
    )


def _mvc_imaging_setup(stages):
    image_params = _continuum_setup(stages)
    psf_df = pd.DataFrame({"T_psf": [0.0]})
    img_xds = xr.Dataset(
        {"BEAM": xr.DataArray(np.ones(1))},
        attrs={
            "data_groups": {
                DISTINCT["image_data_group_out_name"]: {"primary_beam": "BEAM"}
            }
        },
    )
    stages.replace(PSF, "grid_point_spread_function_single_field", psf_df)
    stages.replace(
        CONTINUUM_PRIMARY_BEAM,
        "make_continuum_primary_beam_single_field",
        pd.DataFrame({"T_primary_beam": [0.25]}),
    )

    setup_check = _continuum_setup_check(psf_df)

    def check(result):
        setup_check(result)
        assert result[0][2] == 0.25
        assert img_xds.BEAM.attrs["continuum_mode"] == "mvc"

    overrides = {"img_xds": img_xds, "image_params": image_params}
    return Case(check, overrides, {})


def _mvc_residual_update(stages):
    _continuum_residual_update(stages)
    grid_df = pd.DataFrame()
    stages.replace(MVC, "prepare_model_uv_mvc_single_field", _Token("model uv"))
    stages.replace(VISIBILITY_MODEL, "make_visibility_model_single_field", None)
    stages.replace(RESIDUAL_VISIBILITIES, "residual_visibilities_to_grid", ("ps", 0.5))
    stages.replace(UNDECONVOLVED, "make_undeconvolved_image_single_field", grid_df)
    stages.replace(RESIDUAL_GRID, "form_residual_grid_from_cache", None)
    check = _continuum_residual_update_check(grid_df)
    overrides = {
        "img_xds": xr.Dataset(coords={"frequency": FREQUENCIES}),
        "image_params": {"fft_padding": 1.3},
    }
    return Case(check, overrides, {})


def _mvc_prepare_combine(stages):
    plane = xr.DataArray(
        np.ones((1, 2, 1, 2, 2)), dims=("time", "frequency", "polarization", "l", "m")
    )
    img_xds = xr.Dataset(
        {
            "SKY_RESIDUAL_MVC_CUBE": plane,
            "PRIMARY_BEAM": plane,
            "VISIBILITY_NORMALIZATION": plane.isel(l=0, m=0, drop=True),
        },
        attrs={
            "data_groups": {
                "residual": {
                    "sky": "SKY_RESIDUAL_MVC_CUBE",
                    "primary_beam": "PRIMARY_BEAM",
                    "visibility_normalization": "VISIBILITY_NORMALIZATION",
                }
            }
        },
    )
    gridder = SimpleNamespace(
        make_gcf_xds=stages.recorder(Gridder.make_gcf_xds, _Token("gcf_xds")),
        uv_to_image=stages.recorder(Gridder.uv_to_image, None),
    )
    stages.monkeypatch.setitem(GRIDDERS, DISTINCT["gridder"], gridder)
    contributions = xr.Dataset({"MVC_SUM": xr.DataArray(np.zeros(1), dims="x")})
    stages.replace(MVC, "make_mvc_taylor_normal_equation_contributions", contributions)

    def check(T_local_ifft):
        assert isinstance(T_local_ifft, float) and "MVC_SUM" in img_xds

    keys = ("n_taylor_terms", "reference_frequency")
    image_params = {"fft_padding": 1.3, **{key: _Token(key) for key in keys}}
    overrides = {"img_xds": img_xds, "image_params": image_params}
    return Case(check, overrides, {"image_params": keys})


def _mvc_combine(stages):
    group = DISTINCT["image_data_group_name"]
    img_xds = xr.Dataset(attrs={"data_groups": {group: {}}})
    psf = xr.DataArray(
        np.zeros((1, 3, 1, 2, 2)),
        dims=("time", "psf_taylor_order", "polarization", "l", "m"),
    )
    beam = xr.DataArray(np.ones((1, 1, 2, 2)), dims=("time", "polarization", "l", "m"))
    stages.replace(
        MVC, "finalize_mvc_taylor_normal_equations", (_taylor_plane(), psf, beam)
    )

    def check(result):
        assert result is None
        assert set(img_xds.data_vars) == {
            "SKY_RESIDUAL",
            "POINT_SPREAD_FUNCTION",
            "PRIMARY_BEAM",
        }

    overrides = {
        "img_xds": img_xds,
        "config": {
            "n_taylor_terms": 2,
            "reference_frequency": 1.4e9,
            "image_data_group_in_name": group,
            "imager_params": DISTINCT["imager_params"],
        },
        "initialize_static_products": True,
    }
    return Case(check, overrides, {})


def _mvc_static_products(stages):
    beam = xr.DataArray(
        np.ones((1, 1, 1, 2, 2)), dims=("time", "frequency", "polarization", "l", "m")
    )
    img_xds = xr.Dataset({"PRIMARY_BEAM": beam})
    names = ("SKY",)

    def check(result):
        image_names, static_names = _tuple(result, 2)
        assert image_names is names and static_names is names

    overrides = {
        "img_xds": img_xds,
        "config": {"imager_params": DISTINCT["imager_params"]},
        "static_image_variable_names": names,
    }
    return Case(check, overrides, {})


def _mvc_prepare_model_uv(stages):
    return Case(_is(None), {}, {})


def _mvc_imaging_conclude(stages):
    return _continuum_imaging_conclude(
        stages, MVC, "restore_mvc_primary_beam_corrected"
    )


def _wide_field_imaging_setup(stages):
    psf_df = pd.DataFrame({"T_psf": [0.0]})
    timing_df = pd.DataFrame({"T_setup": [0.0]})
    responses = _Token("antenna responses")
    sums_xds = _Token("sums of the setup")
    stages.replace(UV_GRID, "uv_grid_of_image", _Token("uv grid"))
    stages.replace(SETUP, "prepare_continuum_setup", (0.5, True))
    stages.replace(SETUP, "continuum_setup_timing", timing_df)
    stages.replace(PSF, "first_correlation", _Token("first correlation"))
    stages.replace(PSF, "make_point_spread_function_single_field", psf_df)
    stages.replace(WIDE_FIELD_PRODUCTS, "make_antenna_responses", responses)
    stages.replace(WEIGHT_MATRIX, "make_weight_sums", _Token("sums of weights"))
    stages.replace(TAYLOR_SETUP, "add_taylor_setup_sums", None)
    region_weights = _Token("weights of the regions")
    stages.replace(TAYLOR_REGIONS, "make_region_weights", region_weights)

    def check(result):
        returned_df, setup_products = _tuple(result, 2)
        assert returned_df is timing_df
        assert list(timing_df) == ["T_setup", "T_wide_field_products"]
        assert setup_products == {
            "antenna_responses": responses,
            "taylor_setup_sums_xds": sums_xds,
            "region_weights": region_weights,
        }

    overrides = {
        "ps_xdt": {},
        "img_xds": xr.Dataset(
            coords={"polarization": ["XX", "YY"], "frequency": FREQUENCIES[:1]}
        ),
        "image_params": {"n_taylor_terms": 2, "reference_frequency": 1.4e9},
        "taylor_setup_sums_xds": sums_xds,
    }
    return Case(check, overrides, {})


def _wide_field_residual_update(stages):
    _continuum_residual_update(stages)
    grid_df = pd.DataFrame()
    stages.replace(UV_GRID, "uv_grid_of_image", _Token("uv grid"))
    stages.replace(TAYLOR_PREDICTION, "predict_taylor_sky", {"T_degrid": 0.4})
    stages.replace(RESIDUAL_VISIBILITIES, "residual_visibilities_to_grid", ("ps", 0.5))
    stages.replace(CHI_SQUARED, "add_chi_squared", None)
    stages.replace(TAYLOR_SUMS, "add_sum_of_weights", None)
    stages.replace(UNDECONVOLVED, "make_undeconvolved_image_single_field", grid_df)
    normalization = xr.Dataset(
        coords={"frequency": [1.4e9]}, attrs={"taylor_variable": "frequency"}
    )
    overrides = {
        "ps_xdt": {},
        "setup_products": {"taylor_normalization_xds": normalization},
    }
    return Case(_continuum_residual_update_check(grid_df), overrides, {})


def _wide_field_prepare_combine(stages):
    class RecordingGridder:
        make_gcf_xds = stages.recorder(Gridder.make_gcf_xds, _Token("gcf_xds"))
        uv_to_image = stages.recorder(Gridder.uv_to_image, None)

    stages.monkeypatch.setitem(GRIDDERS, DISTINCT["gridder"], RecordingGridder)
    stages.replace(TAYLOR_SUMS, "add_taylor_sky_sums", None)

    def check(T_local_ifft):
        assert isinstance(T_local_ifft, float)

    products = {"taylor_normalization_xds": _Token("normalization")}
    overrides = {"image_params": {"fft_padding": 1.3}, "setup_products": products}
    entries = {"setup_products": ("taylor_normalization_xds",)}
    return Case(check, overrides, entries)


def _continuum_model_update(stages):
    """The imagers without beam models have their model in the image."""
    result = _Token("statistics"), _Token("timing")
    stages.replace(MODEL_UPDATE, "model_update_continuum_single_field", result)

    def check(returned):
        assert _tuple(returned, 3) == (*result, None)

    return Case(check, {}, {})


def _wide_field_model_update(stages):
    sky_xds, statistics, timing_df = map(_Token, ("sky", "statistics", "timing"))
    stages.replace(
        UPDATE_TAYLOR_SKY, "update_taylor_sky", (sky_xds, statistics, timing_df)
    )

    def check(returned):
        assert _tuple(returned, 3) == (statistics, timing_df, sky_xds)

    names = ("taylor_normalization_xds", "regions_xds", "read_region")
    products = {name: _Token(name) for name in names}
    return Case(check, {"setup_products": products}, {"setup_products": names})


def _wide_field_combine(stages, initialize_static_products=True):
    """The images of the setup, or the residual image of an imaging cycle."""
    keys = ("primary_beam_limit", "processing_function_threads")
    config = {
        "setup_products": {
            "taylor_normalization_xds": xr.Dataset(
                {"MEAN_FREQUENCY": ("image_channel", FREQUENCIES)},
                coords={"frequency": [1.4e9], "taylor_term": [0, 1]},
            )
        },
        "image_data_group_in_name": _Token("image_data_group_name"),
        "gridder": DISTINCT["gridder"],
        **{key: DISTINCT[key] for key in keys},
    }
    if initialize_static_products:
        img_xds = xr.Dataset(
            {
                "SUM_OF_WEIGHTS": (
                    ("time", "frequency", "correlation"),
                    np.ones((1, 2, 2)),
                )
            },
            coords={"polarization": ["I", "V"]},
        )
        record = {"largest_rotation_measure": {"0.01": None}}
        warnings = ["beam models end"]
        stages.replace(RESIDUAL_CHECKS, "check_spectral_sampling", None)
        stages.replace(TAYLOR_SETUP, "make_taylor_setup_images", warnings)
        stages.replace(TAYLOR_NORMALIZATION, "describe_taylor_terms", record)
    else:
        img_xds, keys = xr.Dataset(), keys[1:]
        stages.replace(TAYLOR_NORMALIZATION, "make_taylor_residual", None)

    def check(result):
        assert result is None
        if initialize_static_products:
            assert img_xds.attrs["taylor_terms"] == {**record, "warnings": warnings}

    overrides = {
        "img_xds": img_xds,
        "config": config,
        "initialize_static_products": initialize_static_products,
    }
    return Case(check, overrides, {"config": keys})


def _wide_field_combine_of_a_cycle(stages):
    return _wide_field_combine(stages, initialize_static_products=False)


def _wide_field_static_products(stages):
    names = ("SKY",)

    def check(result):
        image_names, static_names = _tuple(result, 2)
        assert image_names is names and static_names == ("SKY", "N_TAYLOR_TERMS")

    return Case(check, {"static_image_variable_names": names}, {})


def _wide_field_fit_primary_beam_taylor(stages):
    return Case(_is(None), {}, {})


def _replace_method_of_one_field(stages, method, returns):
    """The imager of a mosaic calls a recorder in the place of the method of one field."""
    function = getattr(IMAGERS["continuum_mvc_wide_field"], method)
    stages.monkeypatch.setattr(
        importlib.import_module(CONTINUUM_MOSAIC),
        "ImagerContinuumMvcWideField",
        SimpleNamespace(**{method: stages.recorder(function, returns)}),
    )


def _continuum_mosaic_imaging_setup(stages):
    timing_df = pd.DataFrame({"T_wide_field_products": [2.0], "T_weights": [3.0]})
    products = {"gcf_xds": xr.Dataset(coords={"frequency": FREQUENCIES[:1]})}
    reaches_image = {
        "ms_0": xr.DataArray(
            [[True], [False]],
            dims=("time", "image_frequency"),
            coords={"beam_radius": ("image_frequency", [0.01])},
        )
    }
    stages.replace(MOSAIC_CHECKS, "find_times_that_reach_image", reaches_image)
    stages.replace(TANGENT_PLANE, "add_mosaic_data_group", None)
    stages.replace(MOSAIC_WEIGHTS, "prepare_mosaic_imaging_weights", True)
    _replace_method_of_one_field(stages, "imaging_setup", (timing_df, products))

    def check(result):
        returned_df, setup_products = _tuple(result, 2)
        assert returned_df is timing_df and timing_df.T_wide_field_products[0] >= 2.0
        assert timing_df.T_weights[0] >= 3.0
        assert setup_products is products
        distance = products["gcf_xds"].LARGEST_POINTING_DISTANCE
        assert distance.values.tolist() == [0.01]
        _, add_group, make_weights, setup = stages.calls
        assert add_group["reaches_image"] is reaches_image
        assert make_weights["ms_data_group_name"] == "tangent_plane"
        assert setup["processing_set_data_group_name"] == "tangent_plane"
        assert setup["input_checked"] is True

    return Case(check, {}, {})


def _continuum_mosaic_residual_update(stages):
    result = _Token("result of one field")
    _replace_method_of_one_field(stages, "residual_update", result)

    def check(returned):
        assert returned is result
        (call,) = stages.calls
        assert call["processing_set_data_group_name"] == "tangent_plane"
        assert call["input_checked"] is True

    return Case(check, {}, {})


def _continuum_mosaic_combine(stages):
    _replace_method_of_one_field(stages, "combine", None)
    img_xds = xr.Dataset()

    def check(result):
        assert result is None
        assert img_xds.attrs == {"imager": "continuum_mvc_mosaic"}

    overrides = {"img_xds": img_xds, "initialize_static_products": True}
    return Case(check, overrides, {})


def _of_one_field(method):
    """A method that returns what that of the imager of one field returns."""

    def build(stages):
        result = _Token(f"result of {method}")
        _replace_method_of_one_field(stages, method, result)
        return Case(_is(result), {}, {})

    return build


BUILDERS = {
    ("cube_single_field", "imaging_setup"): _cube_imaging_setup,
    ("cube_single_field", "residual_update"): _cube_residual_update,
    ("cube_single_field", "auto_mask"): _passes_on(AUTO_MASK, "make_auto_mask"),
    ("cube_single_field", "residual_imaging_dict"): _passes_on(
        UTILS, "build_residual_imaging_dict"
    ),
    ("cube_single_field", "model_update"): _passes_on(
        MODEL_UPDATE, "model_update_cube_single_field"
    ),
    ("cube_single_field", "imaging_conclude"): _cube_imaging_conclude,
    ("cube_mosaic", "imaging_setup"): _mosaic_imaging_setup,
    ("cube_mosaic", "residual_update"): _mosaic_residual_update,
    ("cube_mosaic", "model_update"): _passes_on(
        MODEL_UPDATE, "model_update_cube_single_field"
    ),
    ("continuum_single_field", "imaging_setup"): _mfs_imaging_setup,
    ("continuum_single_field", "residual_update"): _mfs_residual_update,
    ("continuum_single_field", "prepare_combine"): _mfs_prepare_combine,
    ("continuum_single_field", "additive_variables"): _additive_variables,
    ("continuum_single_field", "combine"): _mfs_combine,
    ("continuum_single_field", "static_products"): _mfs_static_products,
    ("continuum_single_field", "fit_primary_beam_taylor"): _fit_primary_beam_taylor(
        MFS,
        "fit_mfs_primary_beam_taylor",
        {"make_primary_beam_taylor": True, "primary_beam_limit": 0.3},
    ),
    ("continuum_single_field", "prepare_model_uv"): _mfs_prepare_model_uv,
    ("continuum_single_field", "imaging_conclude"): _mfs_imaging_conclude,
    ("continuum_mvc_single_field", "imaging_setup"): _mvc_imaging_setup,
    ("continuum_mvc_single_field", "residual_update"): _mvc_residual_update,
    ("continuum_mvc_single_field", "prepare_combine"): _mvc_prepare_combine,
    ("continuum_mvc_single_field", "additive_variables"): _additive_variables,
    ("continuum_mvc_single_field", "combine"): _mvc_combine,
    ("continuum_mvc_single_field", "static_products"): _mvc_static_products,
    ("continuum_mvc_single_field", "fit_primary_beam_taylor"): (
        _fit_primary_beam_taylor(MVC, "fit_mvc_primary_beam_taylor", None)
    ),
    ("continuum_mvc_single_field", "prepare_model_uv"): _mvc_prepare_model_uv,
    ("continuum_mvc_single_field", "imaging_conclude"): _mvc_imaging_conclude,
    ("continuum_mvc_wide_field", "imaging_setup"): _wide_field_imaging_setup,
    ("continuum_mvc_wide_field", "residual_update"): _wide_field_residual_update,
    ("continuum_mvc_wide_field", "prepare_combine"): _wide_field_prepare_combine,
    ("continuum_mvc_wide_field", "additive_variables"): _additive_variables,
    ("continuum_mvc_wide_field", "combine"): _wide_field_combine,
    ("continuum_mvc_wide_field", "static_products"): _wide_field_static_products,
    ("continuum_mvc_wide_field", "fit_primary_beam_taylor"): (
        _wide_field_fit_primary_beam_taylor
    ),
    ("continuum_mvc_wide_field", "prepare_model_uv"): _mvc_prepare_model_uv,
    ("continuum_mvc_wide_field", "imaging_conclude"): _passes_on(
        RESTORE_TAYLOR_SKY, "restore_taylor_sky"
    ),
}
# The methods that the imager of a mosaic inherits.
for _name in ("auto_mask", "residual_imaging_dict", "imaging_conclude"):
    BUILDERS["cube_mosaic", _name] = BUILDERS["cube_single_field", _name]
# The methods that ImagerContinuum implements for the continuum imagers.
for _name in (
    "continuum_single_field",
    "continuum_mvc_single_field",
    "continuum_mvc_wide_field",
):
    BUILDERS.update(
        {
            (_name, "auto_mask"): _passes_on(
                CONTINUUM_BASE, "make_auto_mask_continuum"
            ),
            (_name, "residual_imaging_dict"): _passes_on(
                CONTINUUM_BASE, "build_continuum_residual_imaging_dict"
            ),
            (_name, "model_update"): _continuum_model_update,
            (_name, "accumulate_model"): _passes_on(
                CONTINUUM_BASE, "accumulate_continuum_model"
            ),
            (_name, "install_model"): _changes_in_place(
                CONTINUUM_BASE, "install_continuum_model"
            ),
        }
    )
# The imager with beam models has its own.
BUILDERS.update(
    {
        ("continuum_mvc_wide_field", "auto_mask"): _passes_on(
            WIDE_FIELD, "make_auto_mask_taylor_terms"
        ),
        ("continuum_mvc_wide_field", "residual_imaging_dict"): _passes_on(
            WIDE_FIELD, "build_continuum_residual_imaging_dict"
        ),
        ("continuum_mvc_wide_field", "model_update"): _wide_field_model_update,
        ("continuum_mvc_wide_field", "install_model"): _changes_in_place(
            TAYLOR_PREDICTION, "install_taylor_sky"
        ),
    }
)
BUILDERS.update(
    {
        ("continuum_mvc_mosaic", _method): _build
        for (_name, _method), _build in BUILDERS.items()
        if _name == "continuum_mvc_wide_field"
    }
)
BUILDERS.update(
    {
        ("continuum_mvc_mosaic", "imaging_setup"): _continuum_mosaic_imaging_setup,
        ("continuum_mvc_mosaic", "residual_update"): _continuum_mosaic_residual_update,
        ("continuum_mvc_mosaic", "combine"): _continuum_mosaic_combine,
        ("continuum_mvc_mosaic", "model_update"): _of_one_field("model_update"),
        ("continuum_mvc_mosaic", "imaging_conclude"): _of_one_field("imaging_conclude"),
    }
)

IMAGER_METHODS = [
    (name, method)
    for name, imager in IMAGERS.items()
    for method in sorted(_methods(IMAGER_FAMILIES[imager.imaging_kind]))
]
# Branches of a method that call other stage functions.
BRANCHES = [
    pytest.param(
        "cube_single_field",
        "residual_update",
        _cube_residual_update_with_beam_models,
        id="cube_single_field-residual_update-beam_models",
    ),
    pytest.param(
        "cube_single_field",
        "imaging_conclude",
        _cube_imaging_conclude_with_beam_models,
        id="cube_single_field-imaging_conclude-beam_models",
    ),
    pytest.param(
        "cube_mosaic",
        "imaging_setup",
        _mosaic_imaging_setup_without_regions,
        id="cube_mosaic-imaging_setup-without_regions",
    ),
    pytest.param(
        "continuum_mvc_wide_field",
        "combine",
        _wide_field_combine_of_a_cycle,
        id="continuum_mvc_wide_field-combine-cycle",
    ),
]


def test_every_method_of_every_imager_has_a_case():
    assert set(BUILDERS) == set(IMAGER_METHODS)
    assert set(NOT_FORWARDED) <= set(IMAGERS)
    for name, methods in NOT_FORWARDED.items():
        assert set(methods) <= _methods(IMAGERS[name])


@pytest.mark.parametrize(
    "name, method, build",
    [
        *(
            pytest.param(*key, BUILDERS.get(key), id="-".join(key))
            for key in IMAGER_METHODS
        ),
        *BRANCHES,
    ],
)
def test_imager_methods_forward_their_arguments_and_return_their_structures(
    monkeypatch, name, method, build
):
    function = getattr(IMAGERS[name], method)
    not_forwarded = dict(NOT_FORWARDED.get(name, {}).get(method, {}))
    parameters = inspect.signature(function).parameters
    assert set(not_forwarded) <= set(parameters)
    stages = _Stages(monkeypatch)
    case = build(stages)
    for parameter in case.forwarded:
        del not_forwarded[parameter]
    values = {}
    for parameter in parameters:
        if not_forwarded.get(parameter) == "unused":
            values[parameter] = _Unused(parameter)
        elif not_forwarded.get(parameter) == "refused":
            values[parameter] = None
        elif parameter in case.overrides:
            values[parameter] = case.overrides[parameter]
        else:
            values[parameter] = DISTINCT.get(parameter, _Token(parameter))

    # A method that several imagers inherit does not know which one it is.
    imager = f"imager '{name}'" if method in vars(IMAGERS[name]) else "imager"
    for parameter, how in not_forwarded.items():
        if how == "refused":
            with pytest.raises(
                ValueError, match=f"{imager} has no beam models: {parameter} must be"
            ):
                function(**{**values, parameter: _Unused(parameter)})
    assert stages.calls == []
    case.check(function(**values))

    assert stages.not_called == []
    received = [item for call in stages.calls for item in call.items()]

    def reached(argument, value):
        return any(key == argument and item is value for key, item in received)

    for parameter, value in values.items():
        how = not_forwarded.get(parameter, "forwarded")
        if how == "refused":
            continue
        if how == "forwarded":
            assert reached(parameter, value), parameter
            continue
        assert not reached(parameter, value), parameter
        if how.startswith("as "):
            assert reached(how[3:], value), parameter
        elif how == "unused":
            assert not any(item is value for _, item in received), parameter
        else:
            assert how == "read", parameter
    for parameter, keys in case.entries.items():
        for key in keys:
            assert reached(key, values[parameter][key]), (parameter, key)
