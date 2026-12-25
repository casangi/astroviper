"""What the tests of the gridder with a beam share: small mosaics with their tables, the
arguments of the kernels, and sums over the cells of the uv grid in place of the FFTs."""

from functools import cache
from types import SimpleNamespace

import numpy as np

from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.antenna_beams.round_beam import make_round_beam
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
    make_aw_term,
)
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    add_tangent_plane_data_group,
    add_tangent_plane_geometry,
)
from astroviper.processing_functions.imaging.utils.fft_sizing import beam_grid_size
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.utils.polarization_labels import polarization_index
from tests.unit.processing_functions.imaging.mosaic_test_data import (
    CORRELATIONS,
    make_image,
    make_mosaic,
)
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

IMAGE_FREQUENCY = 1.1e9


def make_case(
    basis,
    center_lm=(0.12, -0.09),
    frequency=(IMAGE_FREQUENCY + 5e6,),
    order=(0, 1, 2, 3),
    image_frequency=(IMAGE_FREQUENCY,),
    offsets=((0.012, 0.004), (-0.011, 0.013), (0.0, -0.012)),
    **options,
):
    """Three phase centres half a beam apart, at two hour angles each, and an image around
    them with its middle at ``center_lm``. The data are 5 MHz beside the image. The antennas
    have two models with squint and leakage, own receptor angles, and one zenith."""
    tangent_point = np.array([0.4, {"circular": 1.1, "linear": -0.35}[basis]])
    center_lm = np.array(center_lm)
    options = {
        "models": [aperture_model(1), aperture_model(2)],
        "pointing_error": 0.0,
        "zenith_step": 0.0,
        "baseline_length": np.array([90.0, 90.0, 400.0]),
        **options,
    }
    mosaic = make_mosaic(
        basis,
        tangent_point,
        center_lm + np.array(offsets),
        n_time=2,
        frequency=frequency,
        order=order,
        **options,
    )
    img_xds = make_image(
        tangent_point, 144, 156, 5e-4, image_frequency,
        [CORRELATIONS[basis][i] for i in order], center_lm + [0.004, -0.007],
    )  # fmt: skip
    ps_xdt = {"a": mosaic.ms_xdt}
    add_tangent_plane_data_group(ps_xdt, img_xds)
    add_tangent_plane_geometry(ps_xdt, img_xds, {"a": mosaic.response})
    return SimpleNamespace(
        mosaic=mosaic, img_xds=img_xds, ps_xdt=ps_xdt, tangent_point=tangent_point
    )


def make_table(case, **options):
    return make_aw_term(
        case.ps_xdt,
        case.img_xds,
        {"a": case.mosaic.response},
        "tangent_plane",
        **options,
    )


@cache
def table_case(basis):
    """A case with the table of all 16 elements, for a tolerance of 1e-3."""
    case = make_case(basis)
    case.aw_term_xds = make_table(case, mueller_selection=range(16), n_w_layers=3)
    return case


def lose_directions(arguments):
    """Take away the direction, an axis or an angle of one antenna at four times. Returns
    which samples have both directions, ``[n_time, n_baseline]``."""
    lost = {
        "pointing_lm": 2,
        "antenna_axes": 3,
        "receptor_angle": 0,
        "corrected_angle": 1,
    }
    has_direction = np.ones(arguments["uvw"].shape[:2], bool)
    for i_time, (name, antenna) in enumerate(lost.items(), start=1):
        arguments[name] = arguments[name].copy()
        arguments[name][i_time, antenna, ...] = np.nan
        for antennas in (arguments["antenna1"], arguments["antenna2"]):
            has_direction[i_time, antennas == antenna] = False
    return has_direction


def round_beam_case(
    basis, order, frequency, center_lm=(0.2, -0.15), w_term=True, **options
):
    """A case with the table and the ``round_beam`` of two antenna types, of which one needs
    its elevation. All antennas have own pointings and zeniths."""
    models = [aperture_model(1), aperture_model(2, elevation=(0.5, 0.9, 1.3))]
    case = make_case(
        basis, center_lm, frequency, order,
        models=models, pointing_error=3e-4, zenith_step=0.02, **options,
    )  # fmt: skip
    image_frequency = case.img_xds.frequency.values
    packed = pack_beam_models(
        [as_dataset(model, CORRELATIONS[basis]) for model in models], image_frequency
    )
    case.round_beam = make_round_beam(packed, [0, 1, 1, 0], image_frequency, 0.9)
    case.aw_term_xds = make_table(
        case,
        round_beam=case.round_beam,
        n_w_layers=3 if w_term else None,
        w_term=w_term,
    )
    return case


def random_samples(rng, shape):
    return rng.normal(size=(*shape, 2)) @ [1.0, 1.0j]


def kernel_arguments(ms_xdt, img_xds, aw_term_xds, w_term=True):
    """The arguments that ``aw_projection_grid`` and ``aw_projection_degrid`` share, apart
    from ``w_layer``, by name, and the size of the uv grid. The planes of the grid have the
    correlations of the data in the opposite order."""
    geometry = ms_xdt["tangent_plane_geometry_xds"]
    antenna1, antenna2 = baseline_antennas(ms_xdt)
    n_uv = beam_grid_size(
        img_xds, geometry.POINTING_LM.values, aw_term_xds.attrs["beam_radius"]
    )
    axes = [img_xds.l.values, img_xds.m.values]
    pixel = np.array([axis[1] - axis[0] for axis in axes])
    order = polarization_index(ms_xdt.polarization.values)
    arguments = {
        "uvw": ms_xdt.UVW_TANGENT_PLANE.values,
        "frequency": ms_xdt.frequency.values,
        "time_map": np.zeros(ms_xdt.sizes["time"], np.int64),
        "frequency_map": get_frequency_map(img_xds, ms_xdt),
        "correlation_index": order,
        "plane_correlation_index": order[::-1],
        "antenna1": antenna1,
        "antenna2": antenna2,
        "phase_center_lm": geometry.PHASE_CENTER_LM.values,
        "pointing_lm": geometry.POINTING_LM.values,
        "antenna_axes": geometry.ANTENNA_AXES.values,
        "receptor_angle": geometry.RECEPTOR_ANGLE.values,
        "corrected_angle": geometry.CORRECTED_ANGLE.values,
        "circular_receptors": geometry.attrs["circular_receptors"],
        "beam_model_map": geometry.BEAM_MODEL_MAP.values,
        "table": aw_term_xds.A_TERM.values,
        "table_index": aw_term_xds.TABLE_INDEX.values,
        "table_frequency": aw_term_xds.TABLE_FREQUENCY.values,
        "table_support": aw_term_xds.SUPPORT.values,
        "table_step": aw_term_xds.TABLE_STEP.values,
        "mueller_element": aw_term_xds.MUELLER_ELEMENT.values,
        "w_layer_width": aw_term_xds.attrs["w_layer_width"],
        "w_term": w_term,
        "image_center_lm": np.array([axis[len(axis) // 2] for axis in axes]),
        "cell_uv": -1.0 / (n_uv * pixel),
    }
    return arguments, n_uv


def w_layers(arguments):
    """The middle of each w layer that has data."""
    if np.isinf(arguments["w_layer_width"]):
        return [0.0]
    n = np.sqrt(1.0 - np.sum(arguments["phase_center_lm"] ** 2, axis=-1))
    w = np.abs(arguments["uvw"][..., 2] * n[:, None])
    w = np.multiply.outer(w[np.isfinite(w)], arguments["frequency"] / 299792458.0)
    layers = np.unique(np.floor(w / arguments["w_layer_width"]))
    return (layers + 0.5) * arguments["w_layer_width"]


def _waves(arguments, n_uv, lm, w_layer):
    """``n exp(-2 pi i (u l + v m + w_layer (n - 1)))`` for the cells and the directions
    ``lm``, as the factors ``[n_direction, n_u]`` and ``[n_direction, n_v]``."""
    along_u, along_v = (
        np.exp(-2j * np.pi * cell * np.outer(offset, np.arange(n) - n // 2))
        for offset, n, cell in zip(
            (lm - arguments["image_center_lm"]).T,
            n_uv,
            arguments["cell_uv"],
            strict=True,
        )
    )
    n = np.sqrt(1.0 - np.sum(lm**2, axis=-1))
    return along_u * (n * np.exp(-2j * np.pi * w_layer * (n - 1.0)))[:, None], along_v


def image_of(grid_function, visibility, weight, arguments, n_uv, lm):
    """The sum of the images of all w layers in the directions ``lm``, ``[n_polarization,
    n_direction]``, and the sum of the weights, ``[n_polarization]``."""
    n_polarization = len(arguments["plane_correlation_index"])
    image, normalization = 0.0, np.zeros((1, 1, n_polarization))
    for w_layer in w_layers(arguments):
        grid = np.zeros((1, 1, n_polarization, *n_uv), complex)
        grid_function(
            grid, normalization, visibility, weight, w_layer=w_layer, **arguments
        )
        waves = _waves(arguments, n_uv, lm, w_layer)
        image = image + np.einsum(
            "su,puv,sv->ps", waves[0], grid[0, 0], waves[1], optimize=True
        )
    return image, normalization[0, 0]


def visibilities_of(degrid_function, flux, arguments, n_uv, lm):
    """The visibilities of sources in the directions ``lm`` with ``flux`` ``[n_polarization,
    n_direction]``."""
    shape = (*arguments["uvw"].shape[:2], len(arguments["frequency"]))
    visibility = np.zeros((*shape, len(arguments["correlation_index"])), complex)
    for w_layer in w_layers(arguments):
        waves = [wave.conj() for wave in _waves(arguments, n_uv, lm, w_layer)]
        grid = np.einsum("su,ps,sv->puv", waves[0], flux, waves[1], optimize=True)
        degrid_function(visibility, grid[None, None], w_layer=w_layer, **arguments)
    return visibility
