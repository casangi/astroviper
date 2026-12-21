"""Every registered imager, gridder and deconvolver keeps the contract of its family.

An imager's family is its ``imaging_kind``: ``"cube"``, or ``"continuum"``,
the subclasses of ``ImagerContinuum``. A deconvolver's is its ``model_basis``:
``"pixels"``, the subclasses of ``DeconvolverPixels``, or ``"taylor_terms"``,
those of ``DeconvolverTaylorTerms``. The gridders form one family, the
subclasses of ``Gridder``. For every registered class the tests check that it
implements the methods of its family with the signatures (parameter names,
order, kinds and defaults) that the family's base class declares, for an
imager those of the family's reference below, and returns the family's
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
from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    make_gridding_kernel,
)
from astroviper.processing_functions.imaging.imager_base import Imager
from astroviper.processing_functions.imaging.imager_continuum_base import (
    ImagerContinuum,
)
from astroviper.processing_functions.imaging.imager_registry import IMAGERS
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_base import (
    DeconvolverPixels,
    DeconvolverTaylorTerms,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from tests.utils.continuum_images import make_runaway_taylor_image

# --------------------------------------------------------------------------
# The reference signature of each method of each family, without annotations
# --------------------------------------------------------------------------

CUBE = {
    "imaging_setup": (
        "(ps_xdt, img_xds, image_params, imaging_weights_params,"
        " cycle_control_params, processing_set_data_group_name='corrected',"
        " single_precision_image=True, processing_function_threads=1,"
        " fft_backend='pyfftw', image_data_variables_keep=None,"
        " image_data_group_out_name='residual', psf_fitting_method='astroviper',"
        " gridding_kernel_params=None, primary_beam_params=None, *,"
        " kernels=None, input_checked=False, gridder='anti_alias')"
    ),
    "residual_update": (
        "(ps_xdt, img_xds, image_params, model_exists,"
        " processing_set_data_group_name='corrected',"
        " instrument_polarization_basis='linear', single_precision_image=True,"
        " processing_function_threads=1, fft_backend='pyfftw',"
        " image_data_variables_keep=None, image_data_group_in_name='model',"
        " image_data_group_out_name='residual', last_residual_update=False,"
        " gridding_kernel_params=None, *, kernels=None, input_checked=False,"
        " gridder='anti_alias')"
    ),
    "combine": "(img_xds)",
    "auto_mask": (
        "(img_xds, auto_mask_params, primary_beam_limit=0.0,"
        " planes_stopped=None, threshold_reached=None,"
        " processing_function_threads=1, image_data_group_in_name='residual',"
        " image_data_group_out_name='residual',"
        " image_data_group_out_modified=None, fft_backend='scipy', *,"
        " input_checked=False)"
    ),
    "residual_imaging_dict": (
        "(img_xds, image_data_group_in_name, cycle_control_params)"
    ),
    "model_update": (
        "(img_xds, deconvolver, deconvolve_params, model_exists,"
        " processing_function_threads=1, image_data_group_in_name='residual',"
        " image_data_group_out_name='model', *, kernels=None,"
        " input_checked=False)"
    ),
    "imaging_conclude": (
        "(img_xds, cycle_control_params, model_exists, restore,"
        " restoration_output, restoring_beam, image_data_variables_keep,"
        " processing_function_threads, fft_backend, *, input_checked=False)"
    ),
}

CONTINUUM = {
    "imaging_setup": (
        "(ps_xdt, img_xds, image_params, n_taylor_terms, reference_frequency,"
        " processing_set_data_group_name, ps_data_group_name,"
        " image_data_group_out_name, image_data_variables_keep,"
        " make_primary_beam_taylor, gridding_kernel_params,"
        " processing_function_threads, fft_backend, complex_dtype,"
        " float_dtype, *, gridder, kernels=None)"
    ),
    "residual_update": (
        "(ps_xdt, img_xds, model_uv_xds, image_params, is_first_cycle,"
        " model_xds, primary_beam_xds, instrument_polarization_basis,"
        " single_precision_image, processing_function_threads, fft_backend,"
        " visibility_memory_mode, observed_visibility_grid_xds,"
        " image_data_group_in_name, image_data_group_out_name,"
        " gridding_kernel_params, n_taylor_terms, reference_frequency,"
        " complex_dtype, ps_data_group_name, fft_padding, gcf_xds, *, gridder,"
        " kernels=None)"
    ),
    "prepare_combine": (
        "(img_xds, image_params, primary_beam_xds, single_precision_image,"
        " processing_function_threads, fft_backend, visibility_memory_mode,"
        " is_first_cycle, primary_beam_limit, mvc_model_update_approximation,"
        " gridding_kernel_params, *, kernels=None)"
    ),
    "additive_variables": (
        "(gridder, is_first_cycle, restore, mvc_model_update_approximation)"
    ),
    "combine": (
        "(img_xds, input_params, config, image_params, n_taylor_terms,"
        " reference_frequency, image_data_group_name,"
        " mvc_model_update_approximation, residual_output_name, gridder, *,"
        " initialize_static_products)"
    ),
    "static_products": (
        "(img_xds, input_params, reference_frequency, image_data_group_name,"
        " mvc_model_update_approximation, static_image_variable_names)"
    ),
    "fit_primary_beam_taylor": "(input_data, input_params)",
    "auto_mask": (
        "(img_xds, auto_mask_params, auto_mask_state=None,"
        " primary_beam_limit=0.0, threshold_reached=None,"
        " processing_function_threads=1, image_data_group_in_name='residual',"
        " image_data_group_out_name='residual', fft_backend='scipy', *,"
        " input_checked=False)"
    ),
    "residual_imaging_dict": (
        "(img_xds, image_data_group_in_name, cycle_control_params)"
    ),
    "model_update": (
        "(img_xds, deconvolver, deconvolve_params, is_first_cycle=True,"
        " processing_function_threads=1, image_data_group_in_name='residual',"
        " image_data_group_out_name='model',"
        " write_back_deconvolver_residual=False, *, kernels=None,"
        " input_checked=False, product_config=None, hessian_cache=None)"
    ),
    "accumulate_model": (
        "(model_increment_xds, previous_model_xds, model_state_variables,"
        " input_checked=False)"
    ),
    "prepare_model_uv": "(model_xds, input_params, *, input_checked=False)",
    "install_model": "(img_xds, model_xds)",
    "imaging_conclude": (
        "(img_xds, image_data_group_in_residual_name,"
        " processing_function_threads, primary_beam_limit, primary_beam_key,"
        " restoration_output, restoring_beam, fft_backend,"
        " restoration_residual_da, image_dims, residual_ordered,"
        " model_ordered, taylor_coord, beam_taylor, pixel_size)"
    ),
}

GRIDDER = {
    "new_grid": "(img_xds, leading_shape, uv_sampling, fft_padding, complex_dtype)",
    "grid": (
        "(ms_xds, img_xds, gcf_xds, weights, frequency_map, grid,"
        " normalization, ms_data_group_in_name, fft_padding,"
        " processing_function_threads, *, kernels=None)"
    ),
    "grid_uv_sampling": (
        "(ms_xds, img_xds, gcf_xds, weights, frequency_map, grid,"
        " normalization, ms_data_group_in_name, fft_padding,"
        " processing_function_threads, *, kernels=None)"
    ),
    "degrid": (
        "(ms_xds, img_xds, gcf_xds, grid, frequency_map, ms_data_group_in_name,"
        " ms_data_group_out_name, ms_data_group_out_modified, overwrite,"
        " fft_padding, processing_function_threads, description, *,"
        " kernels=None)"
    ),
    "uv_to_image": (
        "(img_xds, image_params, gcf_xds, image_data_group_in_name,"
        " image_data_group_out_name, image_data_group_out_modified, overwrite,"
        " image_data_variables_keep, processing_function_threads, fft_backend,"
        " complex_dtype, *, kernels=None)"
    ),
    "image_to_uv": (
        "(img_xds, image_params, gcf_xds, plane_dim, image_data_group_in_name,"
        " image_data_group_out_name, image_data_group_out_modified, overwrite,"
        " image_data_variables_keep, processing_function_threads, fft_backend,"
        " data_variables_to_process, complex_dtype, new_polarization_basis, *,"
        " kernels=None)"
    ),
}

IMAGER_FAMILIES = {"cube": CUBE, "continuum": CONTINUUM}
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
    """Whether ``function`` only raises ``NotImplementedError``."""
    return function.__code__.co_names == ("NotImplementedError",)


def _check_family(cls, base):
    """``cls`` derives from ``base``, the base class of its family, and has an
    implementation of every method of ``base`` with the signature there."""
    assert issubclass(cls, base)
    for method in _methods(base):
        function = getattr(cls, method)
        assert not _is_declaration(function), method
        assert _signature(function) == _signature(getattr(base, method)), method


def test_the_base_classes_declare_the_references():
    assert _methods(Imager) == set(CUBE) | set(CONTINUUM)
    for method in _methods(Imager):
        reference = CUBE if method in CUBE else CONTINUUM
        assert _signature(getattr(Imager, method)) == reference[method], method
    for method in _methods(ImagerContinuum) & set(vars(ImagerContinuum)):
        assert _signature(getattr(ImagerContinuum, method)) == CONTINUUM[method]
    assert _methods(Gridder) == set(GRIDDER)
    for method in GRIDDER:
        assert _signature(getattr(Gridder, method)) == GRIDDER[method]


@pytest.mark.parametrize("name", list(IMAGERS))
def test_every_imager_implements_its_family(name):
    imager = IMAGERS[name]
    assert imager.imaging_kind in IMAGER_FAMILIES
    assert issubclass(imager, ImagerContinuum) == (imager.imaging_kind == "continuum")
    reference = IMAGER_FAMILIES[imager.imaging_kind]
    for method in _methods(Imager):
        function = getattr(imager, method)
        assert _is_declaration(function) == (method not in reference), method
        if method in reference:
            assert _signature(function) == reference[method], method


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
    gcf_xds = (
        make_gridding_kernel(None, FFT_PADDING)
        if "anti_alias" in gridder.gcf_terms
        else None
    )
    frequency_map = np.arange(FREQUENCIES.size)
    image_params = {"image_size": [N_PIXELS, N_PIXELS], "fft_padding": FFT_PADDING}
    for method, uv_sampling, roles in (
        ("grid", False, gridder.grid_roles),
        ("grid_uv_sampling", True, gridder.grid_uv_sampling_roles),
    ):
        allocation = gridder.new_grid(
            img_xds, (1, FREQUENCIES.size, 2), uv_sampling, FFT_PADDING, np.complex128
        )
        assert isinstance(allocation, tuple) and len(allocation) == 3
        values, spatial_dims, variable_type = allocation
        assert isinstance(values, np.ndarray) and not values.any()
        assert values.shape[:3] == (1, FREQUENCIES.size, 2)
        assert isinstance(spatial_dims, tuple) and len(spatial_dims) == 2
        assert variable_type is None or isinstance(variable_type, str)
        normalization = np.zeros((1, FREQUENCIES.size, 2))
        returned = getattr(gridder, method)(
            ms_xds,
            img_xds,
            gcf_xds,
            ms_xds.WEIGHT_IMAGING.values,
            frequency_map,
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
    assert returned is img_xds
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
    assert returned is model_xds
    model = model_xds[model_xds.attrs["data_groups"]["model_uv"][gridder.degrid_role]]
    returned = gridder.degrid(
        ms_xds,
        model_xds,
        gcf_xds,
        model.values,
        frequency_map,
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


# --------------------------------------------------------------------------
# The imagers: forwarding and return structures, the stage functions recorded
# --------------------------------------------------------------------------

# The arguments of each imager method that do not reach a stage function
# under their own names: "unused"; "read", the method uses the value itself
# (to decide, to derive what it passes on, or to return it); or "as <name>",
# passed on unchanged under another name. A method not listed forwards every
# argument under its own name.
NOT_FORWARDED = {
    "cube_single_field": {
        "imaging_setup": {"cycle_control_params": "read"},
        "residual_update": {
            "model_exists": "read",
            "processing_set_data_group_name": "as ms_data_group_in_name",
            "single_precision_image": "read",
            "last_residual_update": "unused",
            "input_checked": "read",
        },
        "combine": {"img_xds": "read"},
        "imaging_conclude": {
            "cycle_control_params": "read",
            "model_exists": "read",
            "restore": "read",
            "image_data_variables_keep": "read",
        },
    },
    "continuum_single_field": {
        "imaging_setup": {"ps_data_group_name": "as ms_data_group_in_name"},
        "residual_update": {
            "model_uv_xds": "as model_xds",
            "is_first_cycle": "read",
            "model_xds": "unused",
            "primary_beam_xds": "unused",
            "instrument_polarization_basis": "unused",
            "single_precision_image": "unused",
            "fft_backend": "unused",
            "observed_visibility_grid_xds": "unused",
            "gridding_kernel_params": "unused",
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
            "mvc_model_update_approximation": "unused",
            "gridding_kernel_params": "unused",
            "kernels": "unused",
        },
        "additive_variables": {
            "gridder": "read",
            "is_first_cycle": "read",
            "restore": "read",
            "mvc_model_update_approximation": "unused",
        },
        "combine": {
            "input_params": "unused",
            "config": "read",
            "n_taylor_terms": "as expected_count",
            "reference_frequency": "read",
            "image_data_group_name": "as image_data_group_in_name",
            "mvc_model_update_approximation": "unused",
            "residual_output_name": "read",
            "gridder": "read",
            "initialize_static_products": "read",
        },
        "static_products": {
            "input_params": "read",
            "mvc_model_update_approximation": "unused",
            "static_image_variable_names": "read",
        },
        "fit_primary_beam_taylor": {"input_data": "read", "input_params": "read"},
        "prepare_model_uv": {"input_params": "read"},
        "imaging_conclude": {
            "image_data_group_in_residual_name": "as data_group_name",
            "primary_beam_limit": "as limit",
            "primary_beam_key": "unused",
            "restoration_output": "read",
            "restoration_residual_da": "read",
            "image_dims": "read",
            "residual_ordered": "as apparent_da",
            "model_ordered": "as apparent_da",
            "taylor_coord": "unused",
            "beam_taylor": "read",
        },
    },
    "continuum_mvc_single_field": {
        "imaging_setup": {
            "n_taylor_terms": "unused",
            "reference_frequency": "unused",
            "processing_set_data_group_name": "unused",
            "ps_data_group_name": "as ms_data_group_in_name",
            "image_data_variables_keep": "unused",
            "make_primary_beam_taylor": "unused",
            "fft_backend": "unused",
            "gridder": "unused",
        },
        "residual_update": {
            "model_uv_xds": "unused",
            "is_first_cycle": "read",
            "observed_visibility_grid_xds": "as observed_grid_xds",
            "n_taylor_terms": "unused",
            "reference_frequency": "unused",
            "fft_padding": "unused",
            "gridder": "unused",
        },
        "prepare_combine": {
            "primary_beam_xds": "read",
            "single_precision_image": "read",
            "visibility_memory_mode": "read",
            "is_first_cycle": "read",
        },
        "additive_variables": {
            "gridder": "unused",
            "is_first_cycle": "read",
            "restore": "unused",
            "mvc_model_update_approximation": "read",
        },
        "combine": {
            "img_xds": "as contributions",
            "input_params": "read",
            "config": "unused",
            "image_params": "unused",
            "n_taylor_terms": "read",
            "reference_frequency": "read",
            "image_data_group_name": "read",
            "mvc_model_update_approximation": "read",
            "residual_output_name": "unused",
            "gridder": "unused",
            "initialize_static_products": "read",
        },
        "static_products": {
            "img_xds": "read",
            "input_params": "unused",
            "reference_frequency": "unused",
            "image_data_group_name": "unused",
            "mvc_model_update_approximation": "read",
            "static_image_variable_names": "read",
        },
        "fit_primary_beam_taylor": {"input_data": "read", "input_params": "unused"},
        "prepare_model_uv": {
            "model_xds": "unused",
            "input_params": "unused",
            "input_checked": "unused",
        },
        "imaging_conclude": {
            "image_data_group_in_residual_name": "as data_group_name",
            "primary_beam_key": "as role",
            "restoration_residual_da": "read",
            "image_dims": "read",
        },
    },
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
    "mvc_model_update_approximation": "channel_psf",
    "primary_beam_limit": 0.35,
    "model_exists": True,
    "is_first_cycle": False,
    "last_residual_update": True,
    "write_back_deconvolver_residual": True,
    "restore": True,
}

IMAGING = "astroviper.processing_functions.imaging"
SETUP = f"{IMAGING}.imaging_setup.imaging_setup"
PSF = f"{IMAGING}.imaging_setup.make_point_spread_function"
VISIBILITY_MODEL = f"{IMAGING}.residual_update.make_visibility_model"
RESIDUAL_VISIBILITIES = f"{IMAGING}.residual_update.calculate_residual_visibilities"
UNDECONVOLVED = f"{IMAGING}.residual_update.make_undeconvolved_image"
RESIDUAL_GRID = f"{IMAGING}.residual_update.make_residual_visibility_grid"
MODEL_UPDATE = f"{IMAGING}.model_update.model_update"
RESTORE = f"{IMAGING}.imaging_conclude.restore"
UTILS = f"{IMAGING}.utils"
CONTINUUM_BASE = f"{IMAGING}.imager_continuum_base"
MFS = f"{IMAGING}.imager_continuum_single_field"
MVC = f"{IMAGING}.imager_continuum_mvc_single_field"
CONTINUUM_PRIMARY_BEAM = f"{IMAGING}.primary_beam.continuum_primary_beam"
KERNEL = f"{IMAGING}.gridding_convolution_functions.anti_alias_term"
ANTI_ALIAS = f"{IMAGING}.gridders.anti_alias.gridder_anti_alias"
AUTO_MASK = "astroviper.processing_functions.image_analysis.make_auto_mask"
POLARIZATION = (
    "astroviper.processing_functions.image_analysis.transform_polarization_basis"
)
TAYLOR_DIMS = ("time", "taylor_term", "polarization", "l", "m")

# What a builder gives the test: the check of the return value, the values of
# the arguments the method reads, and the entries of dict arguments that must
# reach a stage function under their own names.
Case = collections.namedtuple("Case", "check overrides entries")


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


def _cube_imaging_setup(stages):
    setup = (xr.Dataset(), pd.DataFrame({"T_setup": [0.0]}))
    subtraction_psf = _Token("subtraction PSF")
    stages.replace(SETUP, "imaging_setup_single_field", setup)
    stages.replace(
        PSF,
        "make_subtraction_point_spread_function_single_field",
        (subtraction_psf, None),
    )

    def check(result):
        img_xds, timing_df, setup_deconvolve_params = _tuple(result, 3)
        assert img_xds is setup[0] and timing_df is setup[1]
        assert list(timing_df) == ["T_setup", "T_subtraction_psf"]
        assert setup_deconvolve_params == {"subtraction_psf_cube": subtraction_psf}

    overrides = {
        "img_xds": xr.Dataset(coords={"polarization": ["XX", "YY"]}),
        "cycle_control_params": {"exact_psf_subtraction": True, "max_iter": 5},
    }
    return Case(check, overrides, {})


def _cube_residual_update(stages):
    """A later cycle: the operations of the stage, in the order of the method."""
    img_xds = xr.Dataset(
        {"SKY_RESIDUAL": (TAYLOR_DIMS, np.zeros((1, 1, 1, 2, 2)))},
        attrs={
            "type": "image_dataset",
            "data_groups": {
                DISTINCT["image_data_group_out_name"]: {"sky": "SKY_RESIDUAL"}
            },
        },
    )
    predicted = xr.Dataset()
    model = _taylor_plane().rename("SKY_MODEL")
    grid_df = pd.DataFrame({"T_vis_grid": [0.5]})
    gridder = SimpleNamespace(
        gcf_terms=("anti_alias",),
        uv_to_image=stages.recorder(Gridder.uv_to_image, lambda img_xds: img_xds),
    )
    stages.monkeypatch.setitem(GRIDDERS, DISTINCT["gridder"], gridder)
    stages.replace(KERNEL, "make_gridding_kernel", _Token("gcf_xds"))
    stages.replace(
        VISIBILITY_MODEL,
        "predict_model_visibilities_single_field",
        (predicted, model, 0.1, 0.2, 0.3),
    )
    stages.replace(RESIDUAL_VISIBILITIES, "calculate_residual_visibilities", None)
    stages.replace(
        UNDECONVOLVED, "make_undeconvolved_image_single_field", (predicted, grid_df)
    )
    stages.replace(
        POLARIZATION, "transform_polarization_basis", lambda img_xds: img_xds
    )

    def check(result):
        returned, timing_df = _tuple(result, 2)
        assert "SKY_RESIDUAL" not in img_xds
        assert returned is predicted
        assert returned.SKY_MODEL.identical(model)
        assert list(timing_df) == [
            "T_gcf",
            "T_degrid",
            "T_fft_degrid",
            "T_residual_vis",
            "T_grid",
            "T_fft_grid",
            "T_transform_pol",
            "T_vis_grid",
        ]
        assert timing_df.T_fft_degrid[0] == 0.1 and timing_df.T_degrid[0] == 0.3
        assert timing_df.T_transform_pol[0] >= 0.2 and len(timing_df) == 1

    overrides = {"img_xds": img_xds, "image_params": {"fft_padding": 1.3}}
    return Case(check, overrides, {"image_params": ("fft_padding",)})


def _cube_combine(stages):
    img_xds = xr.Dataset()
    return Case(_is(img_xds), {"img_xds": img_xds}, {})


def _cube_imaging_conclude(stages):
    restored = (xr.Dataset(), pd.DataFrame())
    stages.replace(RESTORE, "restore_image", restored)

    def check(result):
        img_xds, timing_df = _tuple(result, 2)
        assert img_xds is restored[0] and timing_df is restored[1]

    overrides = {
        "cycle_control_params": {"primary_beam_limit": 0.3},
        "image_data_variables_keep": ["sky_model"],
    }
    return Case(check, overrides, {})


def _mfs_imaging_setup(stages):
    psf = (xr.Dataset(), pd.DataFrame({"T_psf": [0.0]}))
    beam = xr.Dataset()
    stages.replace(PSF, "make_point_spread_function_continuum_single_field", psf)
    stages.replace(SETUP, "mfs_channel_imaging_weight_sums", _Token("weight sums"))
    stages.replace(SETUP, "convert_primary_beam_to_reference_frequency", beam)

    def check(result):
        img_xds, psf_df, T_psf, T_primary_beam = _tuple(result, 4)
        assert img_xds is beam and psf_df is psf[1]
        assert isinstance(T_psf, float) and isinstance(T_primary_beam, float)

    return Case(check, {"make_primary_beam_taylor": True}, {})


def _continuum_residual_update_check(grid, final):
    def check(result):
        img_xds, T_degrid, T_residual_vis, T_grid, grid_df = _tuple(result, 5)
        assert img_xds is final and grid_df is grid[1]
        assert T_residual_vis == 0.5
        assert isinstance(T_degrid, float) and isinstance(T_grid, float)

    return check


def _mfs_residual_update(stages):
    grid = (xr.Dataset(), pd.DataFrame())
    stages.replace(
        VISIBILITY_MODEL, "make_visibility_model_continuum_single_field", None
    )
    stages.replace(RESIDUAL_VISIBILITIES, "residual_visibilities_to_grid", ("ps", 0.5))
    stages.replace(
        UNDECONVOLVED, "make_undeconvolved_image_continuum_single_field", grid
    )
    check = _continuum_residual_update_check(grid, grid[0])
    return Case(check, {"img_xds": xr.Dataset()}, {})


def _mfs_prepare_combine(stages):
    img_xds = xr.Dataset()

    def check(result):
        returned, T_local_ifft = _tuple(result, 2)
        assert returned is img_xds and T_local_ifft == 0.0

    return Case(check, {"img_xds": img_xds}, {})


def _additive_variables(stages):
    def check(result):
        assert isinstance(result, tuple) and result
        assert all(isinstance(name, str) for name in result)

    return Case(check, {}, {})


def _mfs_combine(stages):
    img_xds = xr.Dataset({"SKY_RESIDUAL": (TAYLOR_DIMS, np.zeros((1, 2, 1, 2, 2)))})
    gridder = SimpleNamespace(
        gcf_terms=("anti_alias",),
        uv_to_image=stages.recorder(Gridder.uv_to_image, lambda img_xds: img_xds),
    )
    stages.monkeypatch.setitem(GRIDDERS, DISTINCT["gridder"], gridder)
    stages.replace(KERNEL, "make_gridding_kernel", _Token("gcf_xds"))
    stages.replace(CONTINUUM_BASE, "check_continuum_taylor_layout", None)
    config = {
        "gridding_kernel_params": _Token("gridding_kernel_params"),
        "image_data_variables_keep": _Token("image_data_variables_keep"),
        "processing_function_threads": DISTINCT["processing_function_threads"],
        "fft_backend": DISTINCT["fft_backend"],
        "complex_dtype": _Token("complex_dtype"),
        "kernels": DISTINCT["kernels"],
    }
    overrides = {
        "img_xds": img_xds,
        "config": config,
        "image_params": {"fft_padding": 1.3},
        "n_taylor_terms": 2,
        "reference_frequency": 1.4e9,
        "residual_output_name": "SKY_RESIDUAL",
        "initialize_static_products": True,
    }
    return Case(_is(img_xds), overrides, {"config": tuple(config)})


def _mfs_static_products(stages):
    beam = xr.Dataset()
    stages.replace(MFS, "_finalize_reference_primary_beam", beam)

    def check(result):
        img_xds, image_names, names = _tuple(result, 3)
        assert img_xds is beam
        assert (
            image_names == names == ("SKY", "UV_SAMPLING", "UV_SAMPLING_NORMALIZATION")
        )

    overrides = {
        "input_params": {"image_data_variables_keep": ["uv_sampling"]},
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


def _restore_overrides():
    return {
        "img_xds": xr.Dataset({"PRIMARY_BEAM_IN": _taylor_plane()}),
        "image_dims": TAYLOR_DIMS,
        "restoration_residual_da": _taylor_plane(),
        "residual_ordered": _taylor_plane(),
        "model_ordered": _taylor_plane(),
        "beam_taylor": _taylor_plane(),
    }


def _mfs_imaging_conclude(stages):
    stages.replace(RESTORE, "resolve_restoration_product", "PRIMARY_BEAM_IN")
    stages.replace(RESTORE, "divide_taylor_polynomials", _taylor_plane())
    stages.replace(RESTORE, "restore_image_arrays", ({}, {"apparent": 0.25}))
    stages.replace(RESTORE, "require_backend_product", _Token("restored"))

    def check(result):
        products, timing, residual, primary_beam = _tuple(result, 4)
        assert set(products) == {"apparent", "primary_beam_corrected"}
        assert timing == {"apparent": 0.25, "primary_beam_corrected": 0.25}
        assert isinstance(residual, xr.DataArray)
        assert isinstance(primary_beam, xr.DataArray)

    return Case(check, _restore_overrides(), {})


def _mvc_imaging_setup(stages):
    psf = (xr.Dataset(), pd.DataFrame({"T_psf": [0.0]}))
    beam = xr.Dataset(
        {"BEAM": xr.DataArray(np.ones(1))},
        attrs={
            "data_groups": {
                DISTINCT["image_data_group_out_name"]: {"primary_beam": "BEAM"}
            }
        },
    )
    stages.replace(PSF, "make_point_spread_function_mvc_single_field", psf)
    stages.replace(
        CONTINUUM_PRIMARY_BEAM,
        "make_continuum_primary_beam_single_field",
        (beam, pd.DataFrame({"T_primary_beam": [0.25]})),
    )

    def check(result):
        img_xds, psf_df, T_psf, T_primary_beam = _tuple(result, 4)
        assert img_xds is beam and psf_df is psf[1]
        assert isinstance(T_psf, float) and T_primary_beam == 0.25

    keys = ("list_dish_diameters", "list_blockage_diameters")
    image_params = {key: _Token(key) for key in keys}
    return Case(check, {"image_params": image_params}, {"image_params": keys})


def _mvc_residual_update(stages):
    grid = (xr.Dataset(), pd.DataFrame())
    residual = xr.Dataset()
    stages.replace(MVC, "prepare_model_uv_mvc_single_field", _Token("model uv"))
    stages.replace(VISIBILITY_MODEL, "make_visibility_model_single_field", None)
    stages.replace(RESIDUAL_VISIBILITIES, "residual_visibilities_to_grid", ("ps", 0.5))
    stages.replace(MVC, "make_undeconvolved_image_mvc_single_field", grid)
    stages.replace(RESIDUAL_GRID, "form_residual_grid_from_cache", residual)
    check = _continuum_residual_update_check(grid, residual)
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
        attrs={"data_groups": {"residual": {"primary_beam": "PRIMARY_BEAM"}}},
    )
    gridder = SimpleNamespace(
        uv_to_image=stages.recorder(Gridder.uv_to_image, lambda img_xds: img_xds)
    )
    stages.monkeypatch.setattr(
        importlib.import_module(ANTI_ALIAS), "GridderAntiAlias", gridder
    )
    stages.replace(KERNEL, "make_gridding_kernel", _Token("gcf_xds"))
    contributions = xr.Dataset({"MVC_SUM": xr.DataArray(np.zeros(1), dims="x")})
    stages.replace(MVC, "make_mvc_taylor_normal_equation_contributions", contributions)

    def check(result):
        returned, T_local_ifft = _tuple(result, 2)
        assert returned is img_xds and "MVC_SUM" in returned
        assert isinstance(T_local_ifft, float)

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
        assert isinstance(result, xr.Dataset)
        assert set(result.data_vars) == {
            "SKY_RESIDUAL",
            "POINT_SPREAD_FUNCTION",
            "PRIMARY_BEAM",
        }

    overrides = {
        "img_xds": img_xds,
        "n_taylor_terms": 2,
        "reference_frequency": 1.4e9,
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
        returned, image_names, static_names = _tuple(result, 3)
        assert returned is img_xds and image_names is names and static_names is names

    overrides = {"img_xds": img_xds, "static_image_variable_names": names}
    return Case(check, overrides, {})


def _mvc_prepare_model_uv(stages):
    return Case(_is(None), {}, {})


def _mvc_imaging_conclude(stages):
    restored = ({"apparent": _Token("restored")}, {"apparent": 0.25})
    stages.replace(RESTORE, "resolve_restoration_product", "PRIMARY_BEAM_IN")
    stages.replace(RESTORE, "repeat_for_taylor", _taylor_plane())
    stages.replace(RESTORE, "restore_taylor_terms", restored)

    def check(result):
        products, timing, residual, primary_beam = _tuple(result, 4)
        assert products is restored[0] and timing is restored[1]
        assert isinstance(residual, xr.DataArray)
        assert isinstance(primary_beam, xr.DataArray)

    overrides = _restore_overrides()
    overrides["img_xds"] = xr.Dataset(
        {"PRIMARY_BEAM_IN": _taylor_plane().isel(taylor_term=[0])}
    )
    return Case(check, overrides, {})


BUILDERS = {
    ("cube_single_field", "imaging_setup"): _cube_imaging_setup,
    ("cube_single_field", "residual_update"): _cube_residual_update,
    ("cube_single_field", "combine"): _cube_combine,
    ("cube_single_field", "auto_mask"): _passes_on(AUTO_MASK, "make_auto_mask"),
    ("cube_single_field", "residual_imaging_dict"): _passes_on(
        UTILS, "build_residual_imaging_dict"
    ),
    ("cube_single_field", "model_update"): _passes_on(
        MODEL_UPDATE, "model_update_cube_single_field"
    ),
    ("cube_single_field", "imaging_conclude"): _cube_imaging_conclude,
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
}
# The methods that ImagerContinuum implements for every continuum imager.
for _name in ("continuum_single_field", "continuum_mvc_single_field"):
    BUILDERS.update(
        {
            (_name, "auto_mask"): _passes_on(
                CONTINUUM_BASE, "make_auto_mask_continuum"
            ),
            (_name, "residual_imaging_dict"): _passes_on(
                CONTINUUM_BASE, "build_continuum_residual_imaging_dict"
            ),
            (_name, "model_update"): _passes_on(
                MODEL_UPDATE, "model_update_mtmfs_single_field"
            ),
            (_name, "accumulate_model"): _passes_on(
                CONTINUUM_BASE, "accumulate_continuum_model"
            ),
            (_name, "install_model"): _passes_on(
                CONTINUUM_BASE, "install_continuum_model"
            ),
        }
    )

IMAGER_METHODS = [
    (name, method)
    for name, imager in IMAGERS.items()
    for method in IMAGER_FAMILIES[imager.imaging_kind]
]


def test_every_method_of_every_imager_has_a_case():
    assert set(BUILDERS) == set(IMAGER_METHODS)
    assert set(NOT_FORWARDED) <= set(IMAGERS)
    for name, methods in NOT_FORWARDED.items():
        assert set(methods) <= set(IMAGER_FAMILIES[IMAGERS[name].imaging_kind])


@pytest.mark.parametrize("name, method", IMAGER_METHODS)
def test_imager_methods_forward_their_arguments_and_return_their_structures(
    monkeypatch, name, method
):
    function = getattr(IMAGERS[name], method)
    not_forwarded = NOT_FORWARDED.get(name, {}).get(method, {})
    parameters = inspect.signature(function).parameters
    assert set(not_forwarded) <= set(parameters)
    stages = _Stages(monkeypatch)
    case = BUILDERS[name, method](stages)
    values = {}
    for parameter in parameters:
        if not_forwarded.get(parameter) == "unused":
            values[parameter] = _Unused(parameter)
        elif parameter in case.overrides:
            values[parameter] = case.overrides[parameter]
        else:
            values[parameter] = DISTINCT.get(parameter, _Token(parameter))

    case.check(function(**values))

    assert stages.not_called == []
    received = [item for call in stages.calls for item in call.items()]

    def reached(argument, value):
        return any(key == argument and item is value for key, item in received)

    for parameter, value in values.items():
        how = not_forwarded.get(parameter, "forwarded")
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
