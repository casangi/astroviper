"""Data for the gridders with layers in w, and calls of their functions for several Measurement
Sets: what the tests of these gridders and of the kernels for all layers share.

All data have both signs of w and several w layers.
"""

from functools import cache
from types import SimpleNamespace

import numpy as np
import xarray as xr

from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
    transform_polarization_basis,
)
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform import (
    normalize_dft_image,
)
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.utils.stokes_planes import StokesPlanes
from tests.unit.processing_functions.imaging.gridders.aw_projection.aw_projection_test_data import (
    make_case,
    make_table,
    random_samples,
    round_beam_case,
)
from tests.unit.processing_functions.imaging.gridders.w_projection import (
    test_gridder_w_projection as w_projection,
)

FOUR = (0, 1, 2, 3)
# Channels 0 and 1 belong to image channel 0, channel 2 to image channel 1.
FREQUENCIES = {"frequency": (1.05e9, 1.1e9, 1.42e9), "image_frequency": (1.1e9, 1.4e9)}
CASES = ["w_projection", "a_projection", "round beam", "Jones matrices"]
THREADS = 2


@cache
def layered_case(name):
    """A gridder, an image, the products of the gridder, and two Measurement Sets: other
    times and channels of one observation. The second has no data in the last w layers."""
    if name == "w_projection":
        img_xds = w_projection._image(4)
        ms_xds, weights = w_projection._random_measurement_set(img_xds)
        img_xds["frequency"] = [1.05e9, 1.3e9]
        ms_xds["WEIGHT_IMAGING"] = (w_projection.VISIBILITY_DIMS, weights)
        ms_xds.data_groups["base"]["weight_imaging"] = "WEIGHT_IMAGING"
        for antenna in ("baseline_antenna1_name", "baseline_antenna2_name"):
            names = [f"{antenna} {i}" for i in range(ms_xds.sizes["baseline_id"])]
            ms_xds[antenna] = ("baseline_id", names)
        group, uvw = "base", ms_xds.UVW
        products = GRIDDERS[name].make_gcf_xds(None, 1.2)
    else:
        if name == "a_projection":
            case = round_beam_case(
                "circular", FOUR, w_term=False, center_lm=(0.0, 0.0),
                baseline_length=np.array([30.0, 30.0, 0.0]), **FREQUENCIES,
            )  # fmt: skip
        elif name == "round beam":
            case = round_beam_case("circular", FOUR, **FREQUENCIES)
        else:
            case = make_case("circular", **FREQUENCIES)
            case.aw_term_xds = make_table(
                case, mueller_selection=range(16), n_w_layers=3
            )
        img_xds, ms_xds, products = case.img_xds, case.ps_xdt["a"], case.aw_term_xds
        group, uvw = "tangent_plane", ms_xds.UVW_TANGENT_PLANE
        shape = ms_xds.VISIBILITY.shape
        ms_xds.VISIBILITY[:] = random_samples(np.random.default_rng(1), shape)
    uvw[2:, :, 2] *= 0.2
    return SimpleNamespace(
        gridder=GRIDDERS[name if name in GRIDDERS else "aw_projection"],
        img_xds=img_xds,
        gcf_xds=products,
        group=group,
        together={"all": ms_xds},
        parts={
            "first times": ms_xds.isel(time=slice(0, 2)),
            "low channels": ms_xds.isel(time=slice(2, None), frequency=slice(0, 2)),
            "last channel": ms_xds.isel(time=slice(2, None), frequency=slice(2, 3)),
        },
    )


def maps_of(case, ps_xdt):
    """The planes of the image for the times, and for the channels, of each set."""
    image_frequency = case.img_xds.frequency.values[:, None]
    time_map, frequency_map = {}, {}
    for name, ms_xds in ps_xdt.items():
        time_map[name] = np.zeros(ms_xds.sizes["time"], int)
        distance = np.abs(ms_xds.frequency.values - image_frequency)
        frequency_map[name] = distance.argmin(axis=0)
    return time_map, frequency_map


def grid_images(
    case,
    ps_xdt,
    n_plane=2,
    weight_factor=None,
    time_map=None,
    dtype=np.complex128,
    to_stokes=False,
    threads=THREADS,
    **options,
):
    """The images ``[n_time, n_plane, n_correlation, n_l, n_m]`` and their normalization.
    ``weight_factor``, ``{name: [n_frequency]}``, multiplies the weights. With ``to_stokes``
    the images are Stokes planes."""
    n_time = 1 if time_map is None else 2
    shape, dtype, *_ = case.gridder.grid_layout(
        case.img_xds, (n_time, n_plane, 4), False, 1.2, dtype
    )
    image, normalization = np.zeros(shape, dtype), np.zeros(shape[:3])
    grid = image
    if to_stokes:
        image = image.real.copy()
        grid = StokesPlanes(image, case.img_xds.polarization.values.tolist(), dtype)
    zeros, frequency_map = maps_of(case, ps_xdt)
    weights = {name: ms.WEIGHT_IMAGING.values for name, ms in ps_xdt.items()}
    if weight_factor:
        weights = {
            name: weight * weight_factor[name][:, None]
            for name, weight in weights.items()
        }
    case.gridder.grid_measurement_sets(
        ps_xdt, case.img_xds, case.gcf_xds, weights, time_map or zeros, frequency_map,
        np.arange(4), grid, normalization, case.group, 1.2, threads, **options,
    )  # fmt: skip
    return image, normalization


def as_stokes_planes(case, images, normalization):
    """The images of :func:`grid_images`, each divided by its sum of weights, in Stokes
    parameters: the steps of the imager for images of all correlations in memory."""
    of_group = {"sky": "SKY", "visibility_normalization": "WEIGHT"}
    dims = ("time", "frequency", "polarization", "l", "m")
    img_xds = xr.Dataset(
        {"SKY": (dims, images.copy()), "WEIGHT": (dims[:3], normalization)},
        coords={"polarization": case.img_xds.polarization.values},
        attrs={"data_groups": {"residual": of_group}},
    )
    normalize_dft_image(img_xds)
    transform_polarization_basis(img_xds, "stokes")
    return img_xds.SKY.values


def degrid_model(case, ps_xdt, model, time_map=None, **options):
    """``{name: visibilities}`` of the images ``model``."""
    zeros, frequency_map = maps_of(case, ps_xdt)
    ps_xdt = {name: ms_xds.copy() for name, ms_xds in ps_xdt.items()}
    case.gridder.degrid_measurement_sets(
        ps_xdt, case.img_xds, case.gcf_xds, model, time_map or zeros, frequency_map,
        np.arange(4), case.group, "model", None, True, 1.2, THREADS, "", **options,
    )  # fmt: skip
    return {name: ms.VISIBILITY_MODEL.values for name, ms in ps_xdt.items()}


def random_model(case, n_time=1, n_plane=2):
    shape = (n_time, n_plane, 4, case.img_xds.sizes["l"], case.img_xds.sizes["m"])
    return random_samples(np.random.default_rng(2), shape)


def assert_same(actual, expected, tolerance=1e-10):
    """Up to rounding: the layers of w_projection cancel in part at the image corner."""
    atol = tolerance * np.abs(expected).max()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)
