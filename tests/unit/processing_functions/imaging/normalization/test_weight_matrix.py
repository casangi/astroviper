"""Weight matrix, flat noise and flat sky against the exact interferometer."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.antenna_beams.beam_models import (
    read_beam_polynomial_coefficients,
)
from astroviper.processing_functions.antenna_beams.jones_beams import (
    pack_beam_models,
    sample_jones,
)
from astroviper.processing_functions.antenna_beams.round_beam import make_round_beam
from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
    transform_polarization_basis,
)
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
    make_aw_term,
)
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    add_tangent_plane_data_group,
    add_tangent_plane_geometry,
)
from astroviper.processing_functions.imaging.normalization import weight_matrix
from astroviper.processing_functions.imaging.normalization.weight_matrix import (
    apply_flat_noise_matrix,
    cut_primary_beam,
    effective_primary_beam,
    flat_noise_stokes_i,
    make_normalization,
    make_weight_sums,
)
from astroviper.processing_functions.imaging.residual_update.make_undeconvolved_image import (
    make_undeconvolved_image_single_field,
)
from astroviper.processing_functions.visibility_prediction import (
    point_source_visibilities,
)
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    antenna_response_without_ends,
    make_antenna_response,
)
from tests.unit.kernels.vis_cases import needs_fast_kernel
from tests.unit.processing_functions.imaging.gridders.gridder_pointing_images import (
    GridderPointingImages,
)
from tests.unit.processing_functions.imaging.mosaic_test_data import (
    direction_at,
    exact_visibilities,
    make_image,
    make_mosaic,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

STOKES = ["I", "Q", "U", "V"]
CENTER = [1.0, -0.35]  # rad
CORRELATIONS = {
    "circular": ["RR", "RL", "LR", "LL"],
    "linear": ["XX", "XY", "YX", "YY"],
}
TO_CORRELATIONS = {
    "circular": np.array([[1, 0, 0, 1], [0, 1, 1j, 0], [0, 1, -1j, 0], [1, 0, 0, -1]]),
    "linear": np.array([[1, 1, 0, 0], [0, 0, 1, 1j], [0, 0, 1, -1j], [1, -1, 0, 0]]),
}
DIMS = ("time", "baseline_id", "frequency", "polarization")
# Two types of antenna with leakage and squint. Their beams are about 1 degree wide.
MODELS = [aperture_model(1), aperture_model(2, elevation=(0.5, 0.9, 1.3))]


def _observation(
    basis,
    declination,
    beam_model_map,
    pointing_error,
    n_time=4,
    frequency=(1.1e9,),
    order=(0, 1, 2, 3),
    scan_step=0.0,
    velocity=(0.0, 0.0, 0.0),
    seed=1,
):
    """An MSv4 of all baselines, also of each antenna with itself, its antenna response
    and the arguments of the exact interferometer for the same antennas.

    Each antenna has its own pointing error, each type its own receptor angle. The
    parallactic angles change by tens of degrees, and no two weights are equal.
    ``order`` are the correlations of the data. The array scans in declination with
    ``scan_step`` (rad) between two times. With a ``velocity``, in units of that of light, it
    measures 1.01 times the frequencies of the data, at which the beams are smaller. Their
    illumination is that of the channel.
    """
    rng = np.random.default_rng(seed)
    n_antenna = len(beam_model_map)
    center = np.array([1.0, declination])
    offset = rng.uniform(-1, 1, (n_time, n_antenna, 2)) * pointing_error
    offset[..., 0] /= np.cos(declination)
    offset[..., 1] += scan_step * (np.arange(n_time)[:, None] % 9 - 4)
    hour_angle = np.linspace(-0.6, 0.6, n_time)[:, None] + 0.02 * np.arange(n_antenna)
    factor = 1.01 if np.any(velocity) else 1.0
    effects = {
        "array_velocity": np.tile(velocity, (n_time, 1)),
        "frequency_factor": np.full(n_time, factor),
    }
    truth = {
        "frequency": factor * np.array(frequency),
        "velocity": effects["array_velocity"],
        "phase_center_ra_dec": np.tile(center, (n_time, 1)),
        "pointing_ra_dec": center + offset,
        "zenith": exact.unit_vector(
            np.stack([1.0 + hour_angle, np.full(hour_angle.shape, 0.6)], axis=-1)
        ),
        "receptor_angle": np.array([0.7, -1.2])[beam_model_map],
        "beam_model_map": np.array(beam_model_map),
    }
    labels = [CORRELATIONS[basis][i] for i in order]
    response = make_antenna_response(
        labels,
        center,
        truth["pointing_ra_dec"],
        truth["zenith"],
        truth["beam_model_map"],
        pack_beam_models(
            [as_dataset(model, CORRELATIONS[basis]) for model in MODELS], frequency
        ),
        np.arange(16),
        truth["receptor_angle"],
        effects if np.any(velocity) else None,
    )

    antenna1, antenna2 = np.triu_indices(n_antenna)
    shape = (n_time, antenna1.size, len(frequency), len(order))
    weight = rng.uniform(1.0, 2.0, shape)
    weight_imaging = rng.uniform(0.5, 3.0, shape) * np.linspace(1, 2, shape[-1])
    flag = np.zeros(shape, bool)
    # Between the first two antennas: samples that do not count, and a missing row.
    weight[0, 1, 0, 1] = 0.0
    flag[1, 1, 0, 0] = True
    weight_imaging[2, 1, 0, 1] = np.nan
    weight[-1, 1] = weight_imaging[-1, 1] = np.nan
    flag[-1, 1] = True
    antennas = np.array([f"ea{i:02d}" for i in range(n_antenna)])
    roles = {"weight": weight, "weight_imaging": weight_imaging, "flag": flag}
    ms_xdt = xr.DataTree(
        xr.Dataset(
            {name.upper(): (DIMS, values) for name, values in roles.items()},
            coords={
                "time": np.arange(n_time),
                "frequency": np.array(frequency),
                "polarization": labels,
                "baseline_antenna1_name": ("baseline_id", antennas[antenna1]),
                "baseline_antenna2_name": ("baseline_id", antennas[antenna2]),
            },
            attrs={"data_groups": {"base": {name: name.upper() for name in roles}}},
        )
    )
    ms_xdt["antenna_xds"] = xr.DataTree(xr.Dataset(coords={"antenna_name": antennas}))
    used = ~flag & np.isfinite(weight_imaging) & (weight > 0)
    used &= (antenna1 != antenna2)[:, None, None]
    return SimpleNamespace(
        ms_xdt=ms_xdt,
        response=response,
        order=list(order),
        used=used,
        to_correlations=TO_CORRELATIONS[basis],
        truth={
            **truth,
            "uvw": np.zeros((*shape[:2], 3)),
            "antenna1": antenna1,
            "antenna2": antenna2,
            "circular": basis == "circular",
            "flux": np.ones((1, 4)),
            "models": [
                {**model, "frequency": factor * model["frequency"]} for model in MODELS
            ],
        },
        weight=np.where(used, weight, np.inf),
        weight_imaging=np.where(used, weight_imaging, 0.0),
    )


def _image(center, n_l, n_m, cell, frequency=(1.1e9,), stokes=STOKES):
    """An image of zeros. ``l`` falls along its axis, the reference is not in the middle."""
    shape = (1, len(frequency), len(stokes), n_l, n_m)
    dims = ("time", "frequency", "polarization", "l", "m")
    reference = {"data": list(center), "attrs": {"frame": "icrs", "units": "rad"}}
    return xr.Dataset(
        {"SKY_RESIDUAL": (dims, np.zeros(shape))},
        coords={
            "time": [0.0],
            "frequency": np.array(frequency),
            "polarization": stokes,
            "l": -(np.arange(n_l) - n_l // 2) * cell,
            "m": (np.arange(n_m) - n_m // 2) * cell,
        },
        attrs={
            "data_groups": {"residual": {"sky": "SKY_RESIDUAL"}},
            "coordinate_system_info": {"reference_direction": reference},
        },
    )


def _direction(center, l, m):  # noqa: E741
    """Unit vector of the direction cosines to the east and to the north of a direction."""
    center = exact.unit_vector(center)
    north, east = exact.north_and_east(center)
    return l * east + m * north + np.sqrt(1.0 - l**2 - m**2) * center


def _axis_to_north(center, direction):
    """``[4, 4]`` from Stokes parameters relative to the axis ``m`` of an image, carried
    to a direction, to those relative to north there."""
    start = exact.unit_vector(center)
    axis = exact.carried(exact.north_and_east(start)[0], start, direction)
    north, east = exact.north_and_east(direction)
    turn = 2.0 * np.arctan2(axis @ east, axis @ north)
    matrix = np.eye(4)
    matrix[1:3, 1:3] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    return matrix


def _response(observation, direction, uvw=None):
    """``M T``, ``[n_time, n_baseline, n_frequency, n_correlation, 4]``: the correlations
    of the data for 1 Jy in each Stokes parameter, relative to north, of a source, with
    its fringes on the baselines ``uvw`` (m)."""
    truth = dict(observation.truth)
    if uvw is not None:
        truth["uvw"] = uvw
    ra_dec = [np.arctan2(direction[1], direction[0]), np.arcsin(direction[2])]
    mueller = exact.mueller_terms(source_ra_dec=np.array([ra_dec]), **truth)
    return (mueller @ observation.to_correlations)[..., observation.order, :]


@pytest.mark.parametrize(
    "basis, declination, velocity",
    [
        ("linear", -0.35, (0.0, 0.0, 0.0)),
        ("circular", 1.4, (0.0, 0.0, 0.0)),
        ("circular", 1.4, (0.006, -0.005, 0.007)),
    ],
)
def test_matrices_are_those_of_the_exact_beams(
    basis, declination, velocity, monkeypatch
):
    """At the nodes, for two Measurement Sets with other antennas, channels and orders of
    correlations. Each antenna has its own beam model: there is no mean beam."""
    options = {"velocity": velocity}
    observations = {
        "a": _observation(
            basis,
            declination,
            [0, 1],
            5e-3,
            5,
            (1.08e9, 1.12e9, 1.3e9),
            (3, 0, 1, 2),
            **options,
        ),
        "b": _observation(
            basis, declination, [1, 0], 5e-3, 4, (1.3e9,), seed=2, **options
        ),
    }
    img_xds = _image([1.0, declination], 7, 4, 4e-3, (1.1e9, 1.3e9))
    ps_xdt = {name: observation.ms_xdt for name, observation in observations.items()}
    responses = {name: observations[name].response for name in observations}
    sums = make_weight_sums(ps_xdt, img_xds, responses, "base", 2)

    assert min(sums.sizes["l_raster"], sums.sizes["m_raster"]) >= 5
    assert sums.correlation.values.tolist() == CORRELATIONS[basis]
    planes = (sums.sizes["frequency"], 4)
    of_channel = {"a": [0, 0, 1], "b": [1]}
    sum_of_weights, noise = np.zeros(planes), np.zeros(planes)
    for name, observation in observations.items():
        for i, channel in enumerate(of_channel[name]):
            weight_imaging = observation.weight_imaging[:, :, i]
            squared = weight_imaging**2 / observation.weight[:, :, i]
            sum_of_weights[channel, observation.order] += weight_imaging.sum((0, 1))
            noise[channel, observation.order] += squared.sum((0, 1))
    np.testing.assert_allclose(sums.SUM_OF_WEIGHTS[0], sum_of_weights, rtol=1e-12)
    np.testing.assert_allclose(
        sums.NOISE_MATRIX_SUM[0, ..., 2, 1], noise[..., None] * np.eye(4), rtol=1e-12
    )

    normalization = make_normalization(sums).isel(time=0)
    to_stokes = np.linalg.inv(TO_CORRELATIONS[basis]) / sum_of_weights[:, None]
    covariance = (to_stokes * noise[:, None] @ to_stokes.conj().mT).real
    for node in [(0, 0), (4, 5), (-1, 2), (7, -1)]:
        l, m = sums.l_raster.values[node[0]], sums.m_raster.values[node[1]]  # noqa: E741
        direction = _direction([1.0, declination], l, m)
        expected = np.zeros((*planes, 4), complex)
        for name, observation in observations.items():
            weight_imaging = observation.weight_imaging[..., None]
            weighted = weight_imaging * _response(observation, direction)
            for i, channel in enumerate(of_channel[name]):
                expected[channel, observation.order] += weighted[:, :, i].sum((0, 1))
        expected = expected @ _axis_to_north([1.0, declination], direction)
        found = sums.WEIGHT_MATRIX_SUM.values[(0, ..., *node)]
        np.testing.assert_allclose(found, expected, rtol=0, atol=1e-10)

        # P is inverse to the noise of Stokes I in the flat sky image, and F D = P.
        matrix = (to_stokes @ expected).real
        flat_sky = np.linalg.inv(matrix)
        noise_i = np.sqrt((flat_sky @ covariance @ flat_sky.mT)[:, 0, 0])
        at_node = normalization.sel(l_raster=l, m_raster=m, method="nearest")
        primary_beam = at_node.PRIMARY_BEAM.values
        np.testing.assert_allclose(
            primary_beam, at_node.SENSITIVITY[:, 0] / noise_i, atol=2e-5
        )
        np.testing.assert_allclose(
            at_node.FLAT_NOISE_MATRIX.values @ matrix,
            primary_beam[:, None, None] * np.eye(4),
            atol=2e-5,
        )

    # The sums of parts of the data, made in small blocks, add up.
    monkeypatch.setattr(weight_matrix, "_BLOCK_BYTES", 1000)
    first, second = (
        make_weight_sums({name: ps_xdt[name]}, img_xds, responses, "base")
        for name in ps_xdt
    )
    xr.testing.assert_allclose(first + second, sums, rtol=1e-12)
    # A Measurement Set without a valid sample adds nothing.
    ps_xdt["b"].FLAG[:] = True
    sums = make_weight_sums(ps_xdt, img_xds, responses, "base")
    xr.testing.assert_allclose(sums, first, rtol=1e-12)


def test_sums_of_the_parts_of_a_band_add_up():
    """Each part has the beam models for its own channels, whose apertures change with the
    frequency, and the image of the whole band. An image channel gets the beams at the mean
    frequency of its data, between two channels: one of them has fewer data."""
    frequency = np.array([1.02, 1.04, 1.1, 1.13, 1.21, 1.25, 1.4, 1.44]) * 1e9
    observation = _observation(
        "linear", CENTER[1], [0, 1], 5e-3, frequency=frequency, order=(3, 0, 1, 2)
    )
    observation.ms_xdt.FLAG[:3, :, 3] = True
    observation.weight_imaging[:3, :, 3] = 0.0
    img_xds = _image(CENTER, 7, 4, 4e-3, frequency.reshape(4, 2).mean(axis=1))
    datasets = [as_dataset(model, CORRELATIONS["linear"]) for model in MODELS]

    def sums(channels, **options):
        response = {
            **observation.response,
            "beam_models": pack_beam_models(datasets, frequency[channels]),
        }
        ps_xdt = {"a": observation.ms_xdt.isel(frequency=channels)}
        return make_weight_sums(ps_xdt, img_xds, {"a": response}, "base", **options)

    parts = slice(0, 4), slice(4, 8)
    options = {"raster_frequency": frequency[-1], "beam_frequency": "image"}
    whole = sums(slice(0, 8), **options)
    first, second = (sums(part, **options) for part in parts)
    for name, values in whole.items():
        limit = 1e-13 * float(abs(values).max())
        np.testing.assert_allclose(
            first[name] + second[name], values, rtol=0, atol=limit
        )
    # Without the frequency of the raster its step is that of the channels of each part.
    largest = max((2.0 * model["radius"]).max() for model in MODELS)
    step = 0.11 * exact.SPEED_OF_LIGHT / (frequency[-1] * largest)
    assert float(whole.raster_step) == pytest.approx(step, rel=1e-12)
    assert sums(parts[0]).raster_step != sums(parts[1]).raster_step

    weight = observation.weight_imaging.sum(axis=(0, 1, 3)).reshape(4, 2)
    of_channel = frequency.reshape(4, 2)
    mean = (weight * of_channel).sum(axis=1) / weight.sum(axis=1)
    found = whole.FREQUENCY_SUM[0] / whole.SUM_OF_WEIGHTS[0].sum("correlation")
    np.testing.assert_allclose(found, mean, rtol=1e-14)
    assert mean[1] < of_channel[1].mean() - 5e6
    at_mean = SimpleNamespace(
        truth={**observation.truth, "frequency": mean},
        to_correlations=observation.to_correlations,
        order=observation.order,
    )
    weight_imaging = observation.weight_imaging.reshape(4, 3, 4, 2, 4).sum(axis=3)
    for node in [(0, 0), (4, 3)]:
        direction = _direction(
            CENTER, whole.l_raster.values[node[0]], whole.m_raster.values[node[1]]
        )
        seen = _response(at_mean, direction) @ _axis_to_north(CENTER, direction)
        expected = np.einsum("tbfc,tbfcs->fcs", weight_imaging, seen)
        np.testing.assert_allclose(
            whole.WEIGHT_MATRIX_SUM.values[(0, ..., *node)][:, observation.order],
            expected,
            atol=1e-10,
        )


def _scaling_model(seed):
    """An aperture that is the same at all frequencies, and at all elevations."""
    model = aperture_model(seed)
    n_frequency = model["frequency"].size
    changes = {
        name: np.repeat(model[name][:, :1], n_frequency, axis=1)
        for name in ("coefficients", "radius", "axis_ratio")
    }
    return {**model, **changes}


@needs_fast_kernel
@pytest.mark.parametrize("has_jones_matrices", [False, True])
def test_the_beam_of_a_gridder_at_the_mean_frequency_of_an_image_channel(
    has_jones_matrices,
):
    """The sums are those of data with one channel at that frequency, which has the weights
    of both channels. One of them has fewer data. The array scans, so the beam of the
    gridder counts. With Jones matrices it is that of the nearest channel of the data, but
    narrower or wider by the ratio of the frequencies: here the beam of each channel."""
    channels, image_frequency = np.array([1.02e9, 1.1e9]), [1.06e9]
    observation = _observation(
        "linear", CENTER[1], [0, 1], 2e-3, frequency=channels, scan_step=3e-3
    )
    observation.ms_xdt.FLAG[:3, :, 1] = True
    observation.weight_imaging[:3, :, 1] = 0.0
    img_xds = _image(CENTER, 7, 4, 4e-3, image_frequency)
    dish = {"dish_diameter": 25.0, "blockage_diameter": 2.0, "max_rad_1GHz": 0.0132}
    round_beam = make_round_beam(
        pack_beam_models([{"func": "airy", **dish}], image_frequency),
        [0],
        image_frequency,
    )
    models, of_gridder = MODELS, {"round_beam": round_beam}
    if has_jones_matrices:
        models = [_scaling_model(1), _scaling_model(2)]
        of_gridder = {"gridding_mueller_selection": range(16)}
    datasets = [as_dataset(model, CORRELATIONS["linear"]) for model in models]

    def sums(ms_xdt, **options):
        packed = pack_beam_models(datasets, ms_xdt.frequency.values)
        responses = {"a": {**observation.response, "beam_models": packed}}
        return make_weight_sums(
            {"a": ms_xdt},
            img_xds,
            responses,
            "base",
            **of_gridder,
            raster_frequency=image_frequency[0],
            **options,
        )

    weight = observation.weight_imaging.sum(axis=2, keepdims=True)
    variance = observation.weight_imaging**2 / observation.weight
    variance = variance.sum(axis=2, keepdims=True)
    mean = np.average(channels, weights=observation.weight_imaging.sum((0, 1, 3)))
    has_data = weight > 0
    one_channel = observation.ms_xdt.isel(frequency=[0])
    one_channel.dataset = one_channel.to_dataset().assign(
        frequency=[mean],
        FLAG=(DIMS, ~has_data),
        WEIGHT_IMAGING=(DIMS, weight),
        WEIGHT=(DIMS, weight**2 / np.where(has_data, variance, 1.0)),
    )
    found = sums(observation.ms_xdt, beam_frequency="image")
    for name, expected in sums(one_channel).items():
        np.testing.assert_allclose(
            found[name], expected, rtol=0, atol=1e-12 * float(abs(expected).max())
        )


def test_fast_kernel_gives_the_same_sums(tmp_path):
    observation = _observation("circular", -0.35, [0, 1], 5e-3)
    arguments = (
        {"a": observation.ms_xdt},
        _image(CENTER, 7, 4, 4e-3),
        {"a": observation.response},
        "base",
    )
    kernels = {"selection": "vis=fast", "trace": str(tmp_path)}
    sums = make_weight_sums(*arguments, kernels=kernels)
    calls = [json.loads(line) for path in tmp_path.iterdir() for line in path.open()]
    assert {(call["kernel"], call["path"]) for call in calls} == {("vis", "fast")}
    expected = make_weight_sums(*arguments)
    scale = float(abs(expected.WEIGHT_MATRIX_SUM).max())
    xr.testing.assert_allclose(sums, expected, rtol=1e-12, atol=1e-12 * scale)


def _normalization(observation, img_xds, n_power=0, **options):
    ps_xdt, responses = {"a": observation.ms_xdt}, {"a": observation.response}
    sums = make_weight_sums(ps_xdt, img_xds, responses, "base", **options)
    return sums, make_normalization(sums, n_power)


def _image_a_source(observation, img_xds, direction, stokes):
    """The image, in Stokes parameters, of the data of a source by the direct Fourier
    transform."""
    uvw = np.random.default_rng(3).uniform(-90, 90, observation.truth["uvw"].shape)
    ms_xds = observation.ms_xdt.to_dataset().assign(
        VISIBILITY=(DIMS, _response(observation, direction, uvw) @ stokes),
        UVW=(("time", "baseline_id", "uvw_label"), uvw),
    )
    # As the calculation of the imaging weights leaves them.
    ms_xds["WEIGHT_IMAGING"] = ms_xds.WEIGHT_IMAGING.where(observation.used)
    ms_xds.attrs["data_groups"] = {
        "base": {
            "correlated_data": "VISIBILITY",
            "uvw": "UVW",
            "weight_imaging": "WEIGHT_IMAGING",
        }
    }
    img_xds = img_xds.drop_vars("SKY_RESIDUAL").assign_coords(
        polarization=ms_xds.polarization.values
    )
    img_xds.attrs = {**img_xds.attrs, "data_groups": {"residual": {}}}
    _grid(img_xds, xr.DataTree(ms_xds), None, "base", "direct_fourier_transform")
    return img_xds


def _grid(img_xds, ms_xdt, gcf_xds, ms_data_group_in_name, gridder):
    """Give an image with the correlations of the data the variable ``SKY_RESIDUAL``, and
    turn it into Stokes parameters."""
    make_undeconvolved_image_single_field(
        {"a": ms_xdt},
        img_xds,
        {},
        gcf_xds,
        ms_data_group_in_name,
        "residual",
        gridder=gridder,
    )
    GRIDDERS[gridder].uv_to_image(
        img_xds,
        image_params={},
        gcf_xds=None,
        image_data_group_in_name="residual",
        image_data_group_out_name="residual",
        image_data_group_out_modified={"sky": "SKY_RESIDUAL"},
        overwrite=True,
        image_data_variables_keep=None,
        processing_function_threads=1,
        fft_backend="scipy",
        complex_dtype=np.complex128,
    )
    transform_polarization_basis(img_xds, "stokes", overwrite=True)


@pytest.mark.parametrize(
    "basis, declination, order, stokes",
    [
        ("circular", 1.4, [0, 1, 2, 3], [1.0, 0.3, -0.5, 0.2]),
        ("linear", 1.4, [0, 1, 2, 3], [0.8, -0.4, 0.2, -0.1]),
        ("circular", -0.35, [0, 3], [1.0, 0.0, 0.0, -0.3]),
        ("linear", 1.5, [0, 3], [1.0, 0.4, 0.0, 0.0]),
    ],
)
def test_a_source_gets_its_flux_times_the_primary_beam(
    basis, declination, order, stokes, monkeypatch
):
    """A source at three pixels, each time alone in the data, near a pole of the sky and
    with two correlations. ``stokes`` are relative to the axis ``m``: there XX and YY,
    which do not tell U, need a source without U. The four antennas have pointing errors
    of 1/200 of the beam: the matrix has the mean pointing, which is good enough for such
    errors."""
    monkeypatch.setattr(weight_matrix, "_BLOCK_PIXELS", 10)
    observation = _observation(basis, declination, [0, 1, 1, 0], 1e-4, order=order)
    planes = np.flatnonzero(stokes)
    empty = _image([1.0, declination], 8, 5, 4.5e-3, stokes=[STOKES[i] for i in planes])
    _, normalization = _normalization(observation, empty, n_power=1)
    primary_beam = effective_primary_beam(normalization, empty)[0]
    for i, j in [(0, 4), (6, 0), (3, 2)]:
        direction = _direction([1.0, declination], empty.l.values[i], empty.m.values[j])
        flux = _axis_to_north([1.0, declination], direction) @ stokes
        img_xds = _image_a_source(observation, empty, direction, flux)
        img_xds["SKY_RESIDUAL"] = img_xds.SKY_RESIDUAL.astype(np.float32)
        expected = primary_beam[i, j] * np.array(stokes)[planes]
        before = img_xds.SKY_RESIDUAL.values[0, 0, :, i, j].copy()
        stokes_i = flat_noise_stokes_i(img_xds, normalization)
        apply_flat_noise_matrix(img_xds, normalization, processing_function_threads=2)
        np.testing.assert_array_equal(stokes_i, img_xds.SKY_RESIDUAL.values[:, :, 0])
        after = img_xds.SKY_RESIDUAL.values[0, 0, :, i, j]
        assert after.dtype == np.float32
        assert np.abs(before - expected).max() > 2e-3
        np.testing.assert_allclose(after, expected, atol=5e-4)


def test_noise_is_flat_in_the_flat_noise_image():
    """The images are so small that all of their pixels see the same beam. Each pixel
    gets its own draw of the noise of the visibilities."""
    observation = _observation("circular", -0.35, [0, 1, 1], 3e-3)
    field = _image(CENTER, 9, 8, 3e-3)
    sums, normalization = _normalization(observation, field)
    rng = np.random.default_rng(4)
    weight, weight_imaging = observation.weight, observation.weight_imaging
    uvw = rng.uniform(-300.0, 300.0, weight.shape[:2] + (3,))
    sigma = np.where(np.isfinite(weight), weight, 1.0) ** -0.5
    to_stokes = np.linalg.inv(observation.to_correlations)
    levels = []
    for l, m in [(0.0, 0.0), (-6e-3, 9e-3), (12e-3, -6e-3)]:  # noqa: E741
        small = _image(CENTER, 90, 100, 1e-9)
        small = small.assign_coords(l=small.l + l, m=small.m + m)
        shape = (9000, *weight.shape)
        noise = sigma * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
        path = uvw @ [l, m, np.sqrt(1.0 - l**2 - m**2) - 1.0]
        fringe = np.exp(-2j * np.pi * path * 1.1e9 / exact.SPEED_OF_LIGHT)
        image = np.einsum("tbfc,ntbfc,tb->nc", weight_imaging, noise, fringe)
        image = (image / weight_imaging.sum((0, 1, 2)) @ to_stokes.T).real

        variance = np.diagonal(sums.NOISE_MATRIX_SUM.values[0, 0, :, :, 0, 0])
        variance = variance / sums.SUM_OF_WEIGHTS.values[0, 0] ** 2
        covariance = (to_stokes * variance @ to_stokes.conj().T).real
        np.testing.assert_allclose(
            np.cov(image.T), covariance, atol=0.05 * covariance[0, 0]
        )
        small.SKY_RESIDUAL[0, 0] = image.T.reshape(4, 90, 100)
        apply_flat_noise_matrix(small, normalization)
        levels.append(small.SKY_RESIDUAL[0, 0].std(dim=("l", "m")).values)
    sensitivity = normalization.SENSITIVITY.values[0]
    np.testing.assert_allclose([level[0] for level in levels], sensitivity[0], rtol=0.03)  # fmt: skip
    np.testing.assert_allclose(levels[0], sensitivity, rtol=0.03)


def test_one_round_beam_over_the_whole_sky():
    """A dish of two wavelengths, whose image has a factor n, with some nodes of the
    raster outside of the celestial sphere. The second channel has no RL."""
    dish = {"dish_diameter": 0.6, "blockage_diameter": 0.1}
    frequency = (1.0e9, 1.2e9)
    observation = _observation("circular", -0.35, [0, 0], 0.0, frequency=frequency)
    observation.truth["models"] = [{**dish, "max_radius_1ghz": 2.0}]
    observation.response["beam_models"] = pack_beam_models(
        [{"func": "airy", "max_rad_1GHz": 2.0, **dish}], frequency
    )
    observation.ms_xdt.FLAG[:, :, 1, 1] = True
    observation.used[:, :, 1, 1] = False
    empty = _image(CENTER, 12, 9, 0.13, frequency)
    sums, normalization = _normalization(observation, empty, n_power=1)
    assert (sums.l_raster**2 + sums.m_raster**2).max() > 1.0
    primary_beam = effective_primary_beam(normalization, empty)
    power = np.zeros((12, 9))
    for i, j in np.ndindex(12, 9):
        l, m = empty.l.values[i], empty.m.values[j]  # noqa: E741
        beam = exact.jones_matrix(observation.truth["models"][0], l, m, 1.0e9, 0.0)
        power[i, j] = abs(beam[0, 0]) ** 2
    np.testing.assert_allclose(primary_beam[0], power, atol=1e-4)
    # For one pointing it does not depend on the beam of a gridder, where this is strong.
    round_beam = make_round_beam(observation.response["beam_models"], [0], frequency)
    _, with_beam = _normalization(observation, empty, 1, round_beam=round_beam)
    of_gridder, strong = effective_primary_beam(with_beam, empty)[0], power > 0.05
    np.testing.assert_allclose(of_gridder[strong], power[strong], atol=1e-3)

    stokes = np.array([1.0, 0.4, -0.3, 0.2])  # relative to the axis m
    for i, j in [(9, 6), (4, 2)]:
        direction = _direction(CENTER, empty.l.values[i], empty.m.values[j])
        flux = _axis_to_north(CENTER, direction) @ stokes
        img_xds = _image_a_source(observation, empty, direction, flux)
        apply_flat_noise_matrix(img_xds, normalization)
        value = img_xds.SKY_RESIDUAL.values[0, :, :, i, j]
        np.testing.assert_allclose(value[0], power[i, j] * stokes, atol=1e-5)
        assert not value[1].any()

    assert not primary_beam[1].any()
    assert not normalization.FLAT_NOISE_MATRIX[0, 1].any()
    variance = (observation.weight_imaging**2 / observation.weight).sum((0, 1))[0]
    variance = variance / observation.weight_imaging.sum((0, 1))[0] ** 2
    i_v, q_u = np.sqrt((variance[[0, 1]] + variance[[3, 2]]) / 4.0)
    np.testing.assert_allclose(
        normalization.SENSITIVITY, [[i_v, q_u, q_u, i_v], [np.inf] * 4], rtol=1e-4
    )


@pytest.mark.parametrize(
    "beam_model",
    [
        read_beam_polynomial_coefficients("EVLA_"),
        {
            "func": "casa_airy",
            "dish_diameter": 25.0,
            "blockage_diameter": 2.0,
            "max_rad_1GHz": 0.0132,
        },
    ],
    ids=["polynomial", "casa_airy"],
)
def test_beams_that_are_not_those_of_an_aperture(beam_model):
    """The polynomial has a kink at its end and the Airy disk of CASA a narrow peak at
    its centre. Both beams end inside of the image, whose pixels are between the nodes.

    The image channel has the beams at the mean frequency of its two channels of the data,
    the polynomial with the coefficients of the nearer one."""
    channels = np.array([1.04e9, 1.1e9])
    observation = _observation("circular", -0.35, [0, 0], 0.0, frequency=channels)
    observation.response["beam_models"] = pack_beam_models([beam_model], channels)
    empty = _image(CENTER, 160, 4, 1.8e-4, [1.07e9])
    empty = empty.assign_coords(m=[0.0, 3e-4, 7e-4, 5e-3])
    _, normalization = _normalization(observation, empty, beam_frequency="image")
    primary_beam = effective_primary_beam(normalization, empty)[0]
    mean = np.average(channels, weights=observation.weight_imaging.sum((0, 1, 3)))
    nearest = channels[np.abs(channels - mean).argmin()]
    (packed,) = pack_beam_models([beam_model], [nearest])
    lm = np.stack(np.meshgrid(empty.l, empty.m, indexing="ij"), axis=-1)
    jones = sample_jones(packed, lm.reshape(-1, 2), np.array([mean]), 0.0)
    power = np.abs(jones[:, 0, 0].reshape(primary_beam.shape)) ** 2
    assert (power == 0.0).any()
    strong = power > 0.05
    np.testing.assert_allclose(primary_beam[strong], power[strong], atol=1e-3)
    np.testing.assert_allclose(primary_beam, power, atol=1e-2)
    assert primary_beam.min() >= 0.0


@pytest.mark.parametrize("scan_step", [0.0, 4e-3])
@pytest.mark.parametrize("n_beams", [1, 2])
def test_the_primary_beam_ends_with_the_beams_of_the_antennas(
    n_beams, scan_step, monkeypatch
):
    """The beams end where they have 0.7 of their power, a step for the splines, and those of
    a second type of antenna farther out. In the second channel all beams end nearer to the
    pointing, and the second type has no data. Pointing errors as large as a pixel hide a
    source from a part of the baselines, and in a scan the antennas look at nine places.

    The primary beam is the flux of a source in the image, and 0 where nothing sees it."""
    monkeypatch.setattr(weight_matrix, "_BLOCK_PIXELS", 10)
    frequency = (1.1e9, 1.21e9)
    labels = CORRELATIONS["circular"]
    models = [
        {**model, "max_radius_1ghz": end}
        for model, end in zip(MODELS, (0.0088, 0.0121), strict=True)
    ]
    of_antenna = np.array([0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0]) * (n_beams - 1)
    observation = _observation(
        "circular", CENTER[1], of_antenna, 6e-4, 9, frequency, scan_step=scan_step
    )
    observation.truth["models"] = models
    antenna1, antenna2 = observation.truth["antenna1"], observation.truth["antenna2"]
    # The last antenna has no data, and its pointing is not known.
    no_data = np.zeros(observation.used.shape, bool)
    no_data[:, (antenna1 == 12) | (antenna2 == 12)] = True
    no_data[:, of_antenna[antenna1] + of_antenna[antenna2] > 0, 1] = True
    observation.ms_xdt.FLAG.values[no_data] = True
    observation.used[no_data] = False
    observation.weight_imaging[no_data] = 0.0
    pointing = observation.response["pointing_ra_dec"].copy()
    pointing[:, 12] = np.nan
    observation.response["pointing_ra_dec"] = pointing
    datasets = [as_dataset(model, labels) for model in models]
    observation.response["beam_models"] = pack_beam_models(datasets, frequency)

    # The scan is along m, from -16 to 16 mrad.
    empty = _image(CENTER, 3, 40, 1.4e-3 if scan_step else 8e-4, frequency)
    ps_xdt, responses = {"a": observation.ms_xdt}, {"a": observation.response}
    _, normalization = _normalization(observation, empty, n_power=1)
    beams_that_go_on = effective_primary_beam(normalization, empty)
    primary_beam = beams_that_go_on.copy()
    cut_primary_beam(primary_beam, ps_xdt, empty, responses, "base", 2)
    # The same data in a Measurement Set for each channel, and one without a valid sample.
    ps_xdt = {i: observation.ms_xdt.isel(frequency=[i]) for i in (0, 1)}
    responses = {
        i: {
            **observation.response,
            "beam_models": pack_beam_models(datasets, frequency[i : i + 1]),
        }
        for i in (0, 1)
    }
    ps_xdt["flagged"] = observation.ms_xdt.copy(deep=True)
    ps_xdt["flagged"].FLAG[:] = True
    responses["flagged"] = observation.response
    of_parts = beams_that_go_on.copy()
    cut_primary_beam(of_parts, ps_xdt, empty, responses, "base")
    # In a scan the place of an integration depends a little on the channels.
    np.testing.assert_allclose(of_parts, primary_beam, atol=5e-3 if scan_step else 1e-6)

    stokes = np.array([1.0, 0.3, -0.5, 0.2])  # relative to the axis m
    pixels = np.arange(0, 40, 2)
    found = []
    for pixel in pixels:
        direction = _direction(CENTER, empty.l.values[1], empty.m.values[pixel])
        flux = _axis_to_north(CENTER, direction) @ stokes
        img_xds = _image_a_source(observation, empty, direction, flux)
        apply_flat_noise_matrix(img_xds, normalization)
        found.append(img_xds.SKY_RESIDUAL.values[0, :, :, 1, pixel])
    found = np.array(found)
    beam = primary_beam[:, 1, pixels].T
    np.testing.assert_allclose(
        found, beam[..., None] * stokes, atol=0.05 if scan_step else 0.015
    )
    np.testing.assert_array_equal(found.any(axis=-1), beam > 0.0)


@pytest.mark.parametrize("with_beam, limit", [(False, 1e-3), (True, 0.02)])
def test_the_weight_at_the_best_place(with_beam, limit):
    """The pointing is beside the image and its raster. The matrix of a gridder with a beam
    has the beams there twice. A round beam ends softly: it is 1 % below them."""
    dish = {"dish_diameter": 25.0, "blockage_diameter": 2.0}
    packed = pack_beam_models(
        [{"func": "airy", "max_rad_1GHz": 0.0132, **dish}], [1.1e9]
    )
    observation = _observation("circular", -0.35, [0, 0], 0.0)
    observation.truth["models"] = [{**dish, "max_radius_1ghz": 0.0132}]
    observation.response["beam_models"] = packed
    field = _image(CENTER, 12, 9, 2e-4)
    field = field.assign_coords(l=field.l + 8e-3)
    options = {}
    if with_beam:
        options["round_beam"] = make_round_beam(packed, [0], field.frequency.values)

    def weight_and_noise():
        sums, _ = _normalization(observation, field, **options)
        normalization = make_normalization(sums, applies_beam=with_beam)
        best = normalization.PRIMARY_BEAM[0, 0].argmax(("l_raster", "m_raster"))
        l, m = (normalization[name][best[name]].item() for name in best)  # noqa: E741
        noise = normalization.SENSITIVITY.values[0, 0]
        return (
            normalization.WEIGHT_AT_BEST_PLACE.item(),
            noise,
            _direction(CENTER, l, m),
        )

    weight, _, direction = weight_and_noise()
    hands = [0, 3]
    of_source = np.abs(_response(observation, direction)[..., hands, 0])
    assert 0.5 < of_source.min() and of_source.max() < 0.7
    expected = np.sum(observation.weight_imaging[..., hands] * of_source**2)
    assert weight == pytest.approx(expected, rel=limit)

    # Natural weights, the same for both hands: the weight is that of the noise.
    data = observation.ms_xdt
    data.WEIGHT[..., 3] = data.WEIGHT[..., 0]
    data.FLAG[..., 3] = data.FLAG[..., 0]
    data["WEIGHT_IMAGING"] = data.WEIGHT.copy()
    weight, noise, _ = weight_and_noise()
    assert weight * noise**2 == pytest.approx(1.0, rel=limit)


def test_only_finite_sums_with_one_raster_can_be_added():
    """The largest aperture sets the raster, here the long axis of an ellipse, also in a
    part of the data in which no antenna has it."""
    parts = []
    for beam_model_map in ([0, 0], [1, 1]):
        observation = _observation("circular", -0.35, beam_model_map, 0.0)
        large = observation.response["beam_models"][1]
        large["axis_ratio"] = 2.0 * large["axis_ratio"]
        parts.append(_normalization(observation, _image(CENTER, 9, 10, 4e-3))[0])
    first, second = parts
    resolution = (
        exact.SPEED_OF_LIGHT / 1.1e9 / (2.0 * large["radius"] * large["axis_ratio"])
    )
    np.testing.assert_allclose(first.raster_step, 0.11 * resolution.min())
    make_normalization(first + second)

    # Every third node of one raster is every fourth node of the other.
    axes = ("l_raster", "m_raster", "raster_step")
    other = second.assign_coords({axis: 0.75 * second[axis] for axis in axes})
    for total in (first + other, first + other + second):
        assert min(total.sizes["l_raster"], total.sizes["m_raster"]) > 4
        with pytest.raises(ValueError, match="only sums with the same raster"):
            make_normalization(total)
    for name in ("WEIGHT_MATRIX_SUM", "NOISE_MATRIX_SUM", "SUM_OF_WEIGHTS"):
        total = first.copy(deep=True)
        total[name].values.flat[0] = np.nan
        with pytest.raises(ValueError, match=f"{name} must be finite"):
            make_normalization(total)


def test_a_margin_does_not_change_the_normalization_of_the_image():
    """And with the margin there is one for the places beside the image: that of a larger
    image, up to the best place of the raster, where ``P`` is 1."""
    observation = _observation("linear", -0.35, [0, 1, 0], 2e-3)
    # The larger image has 5 more pixels of 2e-3 rad at each end.
    img_xds, larger_xds = (_image(CENTER, 2 * n, 2 * n + 2, 2e-3) for n in (4, 9))
    of_image, normalization_xds = _normalization(observation, img_xds)
    sums, with_the_same_sums = _normalization(observation, img_xds, margin=0.01)
    n_margin_nodes = np.ceil(0.01 / of_image.raster_step)
    assert sums.n_margin_nodes == n_margin_nodes
    assert sums.sizes["l_raster"] == of_image.sizes["l_raster"] + 2 * n_margin_nodes
    xr.testing.assert_identical(with_the_same_sums, normalization_xds)

    with_margin = make_normalization(sums, with_margin=True)
    of_larger_image = _normalization(observation, larger_xds)[1]
    found, expected = (
        effective_primary_beam(xds, larger_xds)[0]
        for xds in (with_margin, of_larger_image)
    )
    np.testing.assert_allclose(found, expected, rtol=1e-3)
    assert expected.min() < 0.6 * expected.max()

    with pytest.raises(ValueError, match="only sums with the same raster"):
        make_normalization(sums + of_image)


@pytest.mark.parametrize(
    "step, n_predicted, tolerance", [(0.0, range(5, 20), 5e-4), (2e-4, [59], 1e-12)]
)
def test_integrations_that_see_the_same_beam_are_one(
    step, n_predicted, tolerance, monkeypatch
):
    """Integrations along 50 degrees of parallactic angle on one place, and a slow scan
    that moves by 1/60 of the beam in each integration."""
    observation = _observation("circular", -0.35, [0, 1], 0.0, 60, scan_step=step)
    times = set()

    def add_point_source_visibilities(*arguments, **options):
        times.update(arguments[7]["parallactic_angle"][:, 0])
        point_source_visibilities.add_point_source_visibilities(*arguments, **options)

    monkeypatch.setattr(
        weight_matrix, "add_point_source_visibilities", add_point_source_visibilities
    )
    sums, _ = _normalization(observation, _image(CENTER, 7, 4, 4e-3))
    assert len(times) in n_predicted
    l, m = sums.l_raster.values[4], sums.m_raster.values[-3]  # noqa: E741
    direction = _direction(CENTER, l, m)
    weighted = observation.weight_imaging[..., None] * _response(observation, direction)
    expected = weighted.sum((0, 1, 2)) @ _axis_to_north(CENTER, direction)
    np.testing.assert_allclose(
        sums.WEIGHT_MATRIX_SUM.values[0, 0, :, :, 4, -3],
        expected,
        atol=tolerance * observation.weight_imaging.sum((0, 1, 2)).max(),
    )
    noise = (observation.weight_imaging**2 / observation.weight).sum((0, 1, 2))
    np.testing.assert_allclose(
        sums.NOISE_MATRIX_SUM[0, 0, ..., 4, -3], np.diag(noise), rtol=1e-12
    )


@pytest.mark.parametrize(
    "change, error, message",
    [
        (lambda a: a["ps_xdt"].clear(), ValueError, "has no Measurement Set"),
        (lambda a: a.update(antenna_responses={}), KeyError, r"has no \['a'\]"),
        (
            lambda a: a["ps_xdt"].update(
                b=_observation("linear", -0.35, [0, 1], 0.0).ms_xdt
            ),
            ValueError,
            "must be the same everywhere",
        ),
        (
            lambda a: a["antenna_responses"]["a"].update(correlation_index=[0, 3]),
            ValueError,
            r"\(\(4, 2\), \[0, 1, 2, 3\]\) of the Measurement Set, got \(\(4, 2\), \[0, 3\]\)",
        ),
        (
            lambda a: a["antenna_responses"]["a"].update(
                parallactic_angle=np.zeros((4, 3))
            ),
            ValueError,
            r"got \(\(4, 3\), ",
        ),
        (
            lambda a: a["antenna_responses"]["a"].update(mueller_selection=[0, 5, 15]),
            ValueError,
            r"the Mueller elements \[0, 5, 10, 15\] for .* got .* \[0, 5, 15\]",
        ),
        (
            lambda a: a["antenna_responses"]["a"].update(
                elevation=np.full((4, 2), np.nan)
            ),
            ValueError,
            r"antenna_responses\['a'\] must have finite values",
        ),
        (
            lambda a: a.update(
                img_xds=a["img_xds"].drop_vars("time").isel(time=[0, 0])
            ),
            ValueError,
            "one image time plane",
        ),
        (
            lambda a: a.update(img_xds=_image(CENTER, 7, 4, 4e-3, (1.0e9, 1.05e9))),
            ValueError,
            "half an image channel",
        ),
        (
            lambda a: a.update(img_xds=_image(CENTER, 7, 4, 4e-3, stokes=["I", "V"])),
            ValueError,
            "2 image polarizations for 4",
        ),
        (
            lambda a: a["img_xds"].attrs.pop("coordinate_system_info"),
            ValueError,
            "reference direction",
        ),
        (
            lambda a: a.update(round_beam=(np.zeros(5), np.zeros((2, 5)))),
            ValueError,
            r"power_beam must have shape .* = \[1, 5\], got \(2, 5\)",
        ),
        (
            lambda a: a.update(gridding_mueller_selection=range(16)),
            ValueError,
            "beam model 1 depends on the elevation",
        ),
        (
            lambda a: a.update(round_beam=(), gridding_mueller_selection=range(16)),
            ValueError,
            "only one of round_beam and gridding_mueller_selection",
        ),
        (
            lambda a: a.update(raster_frequency=1.09e9),
            ValueError,
            "at least the highest frequency of img_xds, 1100000000.0 Hz, got 1090000000.0",
        ),
        (
            lambda a: a.update(beam_frequency="mean"),
            ValueError,
            r"one of \('data', 'image'\), got 'mean'",
        ),
    ],
)
def test_data_that_do_not_fit_are_refused(change, error, message):
    observation = _observation("circular", -0.35, [0, 1], 0.0)
    arguments = {
        "ps_xdt": {"a": observation.ms_xdt},
        "img_xds": _image(CENTER, 7, 4, 4e-3),
        "antenna_responses": {"a": observation.response, "b": observation.response},
        "ms_data_group_in_name": "base",
    }
    change(arguments)
    with pytest.raises(error, match=message):
        make_weight_sums(**arguments)


@pytest.mark.parametrize(
    "image, message",
    [
        ({"frequency": (1.2e9,)}, "must have the frequencies"),
        ({"stokes": ["I", "V", "Q", "U"]}, "must have the Stokes parameters"),
        ({"n_l": 70}, "The axis l of img_xds must be inside"),
        ({"n_m": 70}, "The axis m of img_xds must be inside"),
    ],
)
def test_an_image_that_does_not_fit_stays_as_it_is(image, message):
    observation = _observation("circular", -0.35, [0, 1], 0.0)
    size = {"n_l": 7, "n_m": 4, "cell": 4e-3}
    _, normalization = _normalization(observation, _image(CENTER, **size))
    img_xds = _image(CENTER, **{**size, **image})
    img_xds.SKY_RESIDUAL[:] = 1.0
    with pytest.raises(ValueError, match=message):
        apply_flat_noise_matrix(img_xds, normalization)
    assert (img_xds.SKY_RESIDUAL == 1.0).all()


# ----------------------------------------------------------------------------
# a mosaic, with a gridder that applies a beam
# ----------------------------------------------------------------------------
FREQUENCY = (1.0e9, 1.1e9)


def _mosaic(
    basis,
    declination,
    middle,
    monkeypatch,
    polarization=STOKES,
    gridder="pointing_images",
    mueller_selection=None,
    finer=1,
    **observation,
):
    """3 x 3 phase centres, half a resolution of the antennas apart, each at three hour
    angles, with pointing errors of 1/50 of the resolution. The image has the channels of
    ``FREQUENCY`` and 24 x 26 pixels around ``middle``, ``(l, m)`` in the axes of the
    tangent point, or smaller ones, ``finer`` times as many along each axis. The gridder
    applies a round beam, or the Mueller elements ``mueller_selection``.

    Returns the mosaic, the image, the normalization, and two functions of another image:
    the flat noise image, ``[frequency, polarization, l, m]``, of visibilities, and its
    primary beam."""
    monkeypatch.setitem(GRIDDERS, "pointing_images", GridderPointingImages)
    tangent_point = np.array([1.0, np.radians(declination)])
    offset = 0.01 * np.array([[i, j] for i in (1, 0, -1) for j in (-1, 0, 1)])
    mosaic = make_mosaic(
        basis, tangent_point, middle + offset, pointing_error=4e-4, **observation
    )
    field = make_image(
        tangent_point,
        24 * finer,
        26 * finer,
        3e-3 / finer,
        FREQUENCY,
        polarization,
        middle,
    )
    models = [
        as_dataset(model, CORRELATIONS[basis]) for model in mosaic.truth["models"]
    ]
    round_beam = make_round_beam(
        pack_beam_models(models, field.frequency.values),
        mosaic.truth["beam_model_map"],
        field.frequency.values,
        mosaic.response["elevation"].mean(),
    )
    gcf_xds = xr.Dataset(
        {"ROUND_BEAM": (("frequency", "radius"), round_beam[1])},
        coords={"radius": round_beam[0]},
    )
    ps_xdt, responses = {"a": mosaic.ms_xdt}, {"a": mosaic.response}
    add_tangent_plane_data_group(ps_xdt, field)
    add_tangent_plane_geometry(ps_xdt, field, responses)
    beam = {"round_beam": round_beam}
    if mueller_selection is not None:
        beam = {"gridding_mueller_selection": mueller_selection}
    normalization = make_normalization(
        make_weight_sums(ps_xdt, field, responses, "tangent_plane", 2, **beam)
    )
    if "a_term" in GRIDDERS[gridder].gcf_terms:
        of_gridder = {"a": antenna_response_without_ends(mosaic.response)}
        recipe = beam.get("round_beam"), mueller_selection
        gcf_xds = make_aw_term(ps_xdt, field, of_gridder, "tangent_plane", *recipe)

    def flat_noise_image(visibility, image):
        mosaic.ms_xdt.VISIBILITY[:] = visibility
        image = image.assign_coords(polarization=mosaic.ms_xdt.polarization.values)
        image.attrs = {**image.attrs, "data_groups": {"residual": {}}}
        _grid(image, mosaic.ms_xdt, gcf_xds, "tangent_plane", gridder)
        apply_flat_noise_matrix(image, normalization)
        return image.SKY_RESIDUAL.values[0]

    def primary_beam(image):
        values = effective_primary_beam(normalization, image)
        cut_primary_beam(values, ps_xdt, image, responses, "tangent_plane", **beam)
        return values

    return mosaic, field, normalization, flat_noise_image, primary_beam


# The Mueller elements that take each correlation to itself.
DIAGONAL = [0, 5, 10, 15]


@pytest.mark.parametrize(
    "gridder, selection, basis, declination, middle, order, frequency, stokes",
    [
        ("pointing_images", None, "circular", -20, (0, 0), [0, 1, 2, 3], (1.09e9, 1.11e9), [1, 0.3, -0.5, 0.2]),
        ("pointing_images", None, "linear", -20, (-0.2, 0.1), [3, 1, 2, 0], FREQUENCY, [0.8, -0.4, 0.2, -0.1]),
        ("pointing_images", None, "circular", 75, (0.1, -0.2), [0, 1, 2, 3], (1.1e9,), [0.8, -0.4, 0.2, -0.1]),
        ("pointing_images", None, "linear", 75, (0, 0), [0, 1, 2, 3], (1.09e9, 1.11e9), [1, 0.3, -0.5, 0.2]),
        ("pointing_images", None, "linear", 75, (0, 0), [0, 3], (1.1e9,), [1.0, 0.0, 0.0, 0.0]),
        ("aw_projection", None, "circular", 75, (0.1, -0.2), [0, 1, 2, 3], (1.1e9,), [0.8, -0.4, 0.2, -0.1]),
        ("aw_projection", None, "linear", 75, (0, 0), [0, 3], (1.1e9,), [1.0, 0.0, 0.0, 0.0]),
        ("aw_projection", range(16), "circular", -20, (0, 0), [0, 1, 2, 3], (1.09e9, 1.11e9), [1, 0.3, -0.5, 0.2]),
        ("aw_projection", range(16), "linear", 75, (0.1, -0.2), [3, 1, 2, 0], (1.09e9, 1.11e9), [1, 0.3, -0.5, 0.2]),
        ("aw_projection", range(16), "linear", 75, (0, 0), [0, 3], (1.1e9,), [1.0, 0.0, 0.0, 0.0]),
        ("aw_projection", DIAGONAL, "circular", 75, (0, 0), [0, 1, 2, 3], FREQUENCY, [0.8, -0.4, 0.2, -0.1]),
    ],
)  # fmt: skip
def test_a_source_in_a_mosaic_gets_its_flux_times_the_primary_beam(
    gridder,
    selection,
    basis,
    declination,
    middle,
    order,
    frequency,
    stokes,
    monkeypatch,
):
    """Each source alone in the data, with Q and U relative to the axis m. The data have a
    channel for each of the image, or one or two for the second of the image. Far from the
    tangent point the projection makes the beams narrower, by 2.5 %."""
    # The Jones matrices of a gridder have no elevation.
    fixed = [aperture_model(1), aperture_model(2)]
    mosaic, field, _, flat_noise_image, primary_beam_at = _mosaic(
        basis,
        declination,
        np.array(middle),
        monkeypatch,
        STOKES if len(order) == 4 else STOKES[:2],
        gridder,
        selection,
        order=order,
        frequency=frequency,
        beam_model_map=(0, 1, 1),
        models=None if selection is None else fixed,
    )
    # The mean pointing of the antennas has the weights of all channels together. For three
    # baselines with random weights this is most of the error. The table of the beams has an
    # error of 1e-3.
    limit = 6e-4 if gridder == "pointing_images" else 1e-3
    places = np.add(middle, [(0.003, -0.006), (-0.021, 0.012), (-0.006, 0.024)])
    in_mosaic, error = _primary_beam_and_errors(
        mosaic, field, flat_noise_image, primary_beam_at, places, stokes
    )
    assert np.abs(error).max() < limit, error
    assert in_mosaic[0, 1] > 0.8 and 0.1 < in_mosaic[:, 1].min() < 0.35
    assert in_mosaic[:, 0].any() == (FREQUENCY[0] in frequency)


def _primary_beam_and_errors(
    mosaic, field, flat_noise_image, primary_beam_at, places, stokes
):
    """For a source at each of the ``places``, ``(l, m)`` in the axes of the tangent point,
    alone in the data: the primary beam, ``[n_place, n_frequency]``, and the errors of the
    flat noise image (Jy), ``[n_place, n_frequency, n_polarization]``."""
    tangent_point = field.coordinate_system_info["reference_direction"]["data"]
    primary_beams, errors = [], []
    for place in places:
        window = make_image(tangent_point, 3, 2, 8e-4, FREQUENCY, center=place)
        window = window.sel(polarization=field.polarization)
        direction = direction_at(tangent_point, place)
        flux = _axis_to_north(tangent_point, direction) @ stokes
        visibility = exact_visibilities(mosaic, [direction], [flux])
        found = flat_noise_image(visibility, window)[..., 1, 1]
        primary_beams.append(primary_beam_at(window)[:, 1, 1])
        errors.append(found - np.outer(primary_beams[-1], stokes[: found.shape[1]]))
    return np.array(primary_beams), np.array(errors)


@pytest.mark.parametrize("selection", [None, range(16)])
def test_a_source_in_the_mosaic_of_an_array_that_moves(selection, monkeypatch):
    """With 1 % of the speed of light. The gridder has its beams at the directions of the
    catalogue, where they are up to 1 % too strong or too weak. The normalization knows it."""
    products = _mosaic(
        "circular",
        -20,
        np.zeros(2),
        monkeypatch,
        gridder="aw_projection",
        mueller_selection=selection,
        frequency=(1.1e9,),
        beam_model_map=(0, 1, 1),
        models=[aperture_model(1), aperture_model(2)],
        velocity=(0.004, 0.006, -0.007),
    )
    mosaic, field, _, *functions = products
    places = [(-0.021, 0.012), (-0.006, 0.024), (0.02, -0.018)]
    stokes = [1.0, 0.3, -0.5, 0.2]
    _, error = _primary_beam_and_errors(mosaic, field, *functions, places, stokes)
    assert np.abs(error).max() < 4e-4, error


@pytest.mark.parametrize(
    "gridder, selection", [("pointing_images", None), ("aw_projection", range(16))]
)
def test_a_mosaic_with_beams_that_end_where_they_have_power(
    gridder, selection, monkeypatch
):
    """An antenna sees a source up to 0.0125 rad from its pointing, where it has half of its
    power, and the pointings are 0.01 rad apart: one to five of the nine see a source, and
    none the last one. The beam of the gridder goes on, and gives the other pointings a
    weight, too."""
    mosaic, field, _, flat_noise_image, primary_beam_at = _mosaic(
        "circular",
        -20,
        np.zeros(2),
        monkeypatch,
        STOKES,
        gridder,
        selection,
        finer=3,
        models=[{**aperture_model(i), "max_radius_1ghz": 0.01375} for i in (1, 2)],
    )
    tangent_point = field.coordinate_system_info["reference_direction"]["data"]
    stokes = np.array([1.0, 0.1, -0.2, 0.05])
    beam = []
    for i in range(9):
        place = 0.003 * i * np.array([1.0, 0.7])
        window = make_image(tangent_point, 3, 2, 8e-4, FREQUENCY, center=place)
        direction = direction_at(tangent_point, place)
        flux = _axis_to_north(tangent_point, direction) @ stokes
        visibility = exact_visibilities(mosaic, [direction], [flux])
        found = flat_noise_image(visibility, window)[1, :, 1, 1]
        beam.append(primary_beam_at(window)[1, 1, 1])
        np.testing.assert_allclose(found, beam[-1] * stokes, rtol=0, atol=0.03)
        assert found.any() == (beam[-1] > 0.0)
    assert max(beam) > 0.8 and 0.1 < min(b for b in beam if b > 0.0) < 0.3
    assert beam[-1] == 0.0


def test_the_antennas_of_other_data_change_nothing(monkeypatch):
    """A part of the data can come with the antenna responses of all. Those of another
    Measurement Set have beams that end earlier."""
    mosaic, field, *_ = _mosaic(
        "circular", 40, np.zeros(2), monkeypatch, n_time=1, beam_model_map=(0, 0)
    )
    beam = {"func": "airy", "dish_diameter": 14.0}
    of_own, of_other = (
        {**mosaic.response, "beam_models": 2 * pack_beam_models([model], [1.1e9])}
        for model in ({**beam, "max_rad_1GHz": None}, {**beam, "max_rad_1GHz": 0.02})
    )
    sums = [
        make_weight_sums(
            {"a": mosaic.ms_xdt},
            field,
            responses,
            "tangent_plane",
            gridding_mueller_selection=range(16),
        )
        for responses in ({"a": of_own}, {"a": of_own, "b": of_other})
    ]
    xr.testing.assert_identical(*sums)


@pytest.mark.parametrize(
    "gridder, selection, size, cell",
    [
        ("pointing_images", None, (44, 48), 1.6e-3),
        ("aw_projection", range(16), (88, 96), 8e-4),
    ],
)
def test_the_noise_of_a_mosaic_is_flat(gridder, selection, size, cell, monkeypatch):
    """The mean of ten images of noise alone, over all pixels that a beam reaches. It has
    a scatter of 1 %."""
    mosaic, field, normalization, flat_noise_image, primary_beam_at = _mosaic(
        "circular",
        75,
        np.zeros(2),
        monkeypatch,
        STOKES,
        gridder,
        selection,
        beam_model_map=(0, 1, 1, 0, 1, 0, 0),
        baseline_length=120.0,
        models=[aperture_model(1), aperture_model(2)],
    )
    tangent_point = field.coordinate_system_info["reference_direction"]["data"]
    image = make_image(tangent_point, *size, cell, FREQUENCY)
    inside = primary_beam_at(image)[1] > 0.1
    sigma = mosaic.ms_xdt.WEIGHT.values**-0.5
    rng = np.random.default_rng(4)
    variance = 0.0
    for _ in range(10):
        noise = rng.normal(size=sigma.shape) + 1j * rng.normal(size=sigma.shape)
        pixels = flat_noise_image(sigma * noise, image)[1, 0, inside]
        variance += np.mean(pixels**2) / 10
    np.testing.assert_allclose(
        np.sqrt(variance), normalization.SENSITIVITY[1, 0], rtol=0.03
    )


@pytest.mark.parametrize("max_rad_1GHz", [0.0132, 0.009])
def test_a_beam_that_ends_before_its_first_minimum(max_rad_1GHz):
    """For one pointing the effective primary beam is the power of the antennas, whatever
    the beam of the gridder. The beams end at 0.008 or 0.2 of their power. The splines of
    the noise are below 0 in places, the noise is not."""
    dish = {"dish_diameter": 25.0, "blockage_diameter": 2.0}
    packed = pack_beam_models(
        [{"func": "airy", "max_rad_1GHz": max_rad_1GHz, **dish}], [1.1e9]
    )
    observation = _observation("circular", -0.35, [0, 0], 0.0)
    observation.response["beam_models"] = packed
    field = _image(CENTER, 120, 3, 2.4e-4)
    round_beam = make_round_beam(packed, [0], field.frequency.values)
    _, normalization = _normalization(observation, field, round_beam=round_beam)
    primary_beam = effective_primary_beam(normalization, field)
    ps_xdt, responses = {"a": observation.ms_xdt}, {"a": observation.response}
    cut_primary_beam(
        primary_beam, ps_xdt, field, responses, "base", round_beam=round_beam
    )

    model = {**dish, "max_radius_1ghz": max_rad_1GHz}
    power = np.zeros((120, 3))
    for i, j in np.ndindex(120, 3):
        l, m = field.l.values[i], field.m.values[j]  # noqa: E741
        power[i, j] = abs(exact.jones_matrix(model, l, m, 1.1e9, 0.0)[0, 0]) ** 2
    np.testing.assert_allclose(primary_beam[0], power, atol=3e-3)
    np.testing.assert_array_equal(primary_beam[0] == 0.0, power == 0.0)

    weight_imaging = observation.weight_imaging
    variance = (weight_imaging**2 / observation.weight).sum((0, 1, 2))
    variance /= weight_imaging.sum((0, 1, 2)) ** 2
    i_v, q_u = np.sqrt((variance[[0, 1]] + variance[[3, 2]]) / 4.0)
    np.testing.assert_allclose(
        normalization.SENSITIVITY[0], [i_v, q_u, q_u, i_v], rtol=3e-3
    )
