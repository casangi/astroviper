"""The functions of the regions of a continuum image: against sources of the exact
interferometer, against sums over the samples of a mosaic with their exact phases, and what a
clean needs of them."""

import json

import numpy as np
import pytest
import toolviper.utils.logger as logger
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.round_beam import round_beam_overlap
from astroviper.processing_functions.imaging.imaging_setup import (
    make_region_point_spread_functions,
)
from astroviper.processing_functions.imaging.imaging_setup.fit_point_spread_function_continuum import (
    point_spread_function_gaussian_fit_continuum,
)
from astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions import (
    make_regions,
    region_psf_bytes,
)
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    add_tangent_plane_data_group,
    add_tangent_plane_geometry,
)
from astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions import (
    install_taylor_regions,
    join_round_beams,
    largest_side_lobe_of_terms,
    make_region_weights,
    make_taylor_region_functions,
    needs_round_beam,
)
from astroviper.processing_functions.imaging.imaging_setup.wide_field_products import (
    make_antenna_responses,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    count_orthonormal_terms,
    turn_taylor_residual,
)
from astroviper.processing_functions.imaging.normalization.weight_matrix import (
    values_at_points,
)
from tests.unit.processing_functions.imaging import exact_small_continuum as continuum
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.simulation import exact_interferometer as exact

REGION_SIZE = 5.3 * field.ARCMIN
FREQUENCY = np.array(continuum.WIDE_BAND)


def _observe(pixel=(48, 40), spectrum=(1.0,), **options):
    """The wide field with one source, whose Stokes I has a spectrum of Taylor terms."""
    terms = np.zeros((3, 4))
    terms[: len(spectrum), 0] = spectrum
    return continuum.observe(
        FREQUENCY,
        [(tuple(int(i) for i in pixel), terms)],
        models=continuum.SCALING_BEAM_MODELS,
        n_time=6,
        **continuum.WIDE_FIELD,
        **options,
    )


@pytest.fixture(scope="module")
def wide_field():
    """The image with its products for the whole band, what the helpers need for the residual
    update, the weights of the regions and the regions."""
    img_xds, prepared = continuum.prepare(
        [_observe()],
        continuum.image_params(3, FREQUENCY, **continuum.WIDE_FIELD),
        beam_models=[
            field.beam_dataset(model, "circular", np.inf)
            for model in continuum.SCALING_BEAM_MODELS
        ],
    )
    point_spread_function_gaussian_fit_continuum(img_xds)
    region_weights = {}
    for channel, (ps_xdt, _) in enumerate(prepared["channels"]):
        _, channel_xds = continuum.channels_of(
            list(ps_xdt.values()), prepared["params"], channel
        )
        ((name, weights_xds),) = make_region_weights(
            ps_xdt, channel_xds, "base", REGION_SIZE
        ).items()
        region_weights[name, channel] = weights_xds
    normalization = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    regions_xds = make_regions(img_xds, REGION_SIZE, 0.05, normalization)
    return img_xds, prepared, region_weights, regions_xds


def test_the_places_of_the_regions(wide_field):
    """One set of squares, each with a pixel that all Taylor terms reach."""
    img_xds, prepared, _, regions_xds = wide_field
    normalization = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    n_terms = count_orthonormal_terms(normalization, img_xds)
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    # 5.3 arcmin are 13 pixels: 8 squares along l and 7 along m.
    assert regions_xds.sizes["square"] == 8 * 7
    assert regions_xds.sizes["region"] == regions_xds.SQUARE_OF_REGION.size > 30
    places = regions_xds.REGION_CENTER_PIXEL.values[0]
    squares = regions_xds.SQUARE_PIXELS.values[regions_xds.SQUARE_OF_REGION.values]
    for (i, j), (first_l, last_l, first_m, last_m) in zip(places, squares, strict=True):
        assert first_l <= i < last_l and first_m <= j < last_m
        of_square = np.s_[first_l:last_l, first_m:last_m]
        can_be_cleaned = primary_beam[of_square] >= 0.05
        assert n_terms[i, j] == n_terms[of_square][can_be_cleaned].max()
        assert primary_beam[i, j] >= 0.05


def test_the_functions_end_with_strong_side_lobes(wide_field, monkeypatch):
    """Those of a small image are whole. If they are not, strong side lobes of the image beyond
    their end give a warning."""
    img_xds, prepared, *_ = wide_field
    normalization = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    messages = []
    monkeypatch.setattr(logger, "warning", messages.append)

    def bytes_and_half_window():
        """What an application counts before the run, with five orders for three terms, and
        the window."""
        n_bytes, shape = region_psf_bytes(
            img_xds, REGION_SIZE, np.inf, np.zeros((1, 2)), 3.4, n_taylor_terms=3
        )
        regions_xds = make_regions(img_xds, REGION_SIZE, 0.05, normalization)
        half = regions_xds.HALF_WINDOW_PIXELS.values[0]
        np.testing.assert_array_equal(2 * half, shape)
        assert n_bytes == 8 * 7 * 5 * 4 * np.prod(shape)
        return n_bytes, half

    # Eight major axes of the clean beam are more than three regions.
    is_beyond = np.ones((96, 80), dtype=bool)
    is_beyond[48 - 28 : 48 + 28, 40 - 28 : 40 + 28] = False
    img_xds = img_xds.copy(deep=True)
    psf = img_xds.POINT_SPREAD_FUNCTION.transpose(..., "l", "m").values
    rms = np.sqrt(np.mean(psf[0, 0, 0, is_beyond] ** 2))
    psf[..., is_beyond] *= 0.03 * psf[0, 0, 0, 48, 40] / rms
    n_bytes, half = bytes_and_half_window()
    np.testing.assert_array_equal(half, [96, 80])
    assert not messages
    monkeypatch.setattr(
        make_region_point_spread_functions, "_WHOLE_FUNCTIONS_BYTES", n_bytes - 1
    )
    _, half = bytes_and_half_window()
    np.testing.assert_array_equal(half, [28, 28])
    assert len(messages) == 1 and "an RMS of 0.030 of its peak" in messages[0]
    psf[..., is_beyond] *= 0.0199 / 0.03
    bytes_and_half_window()
    assert len(messages) == 1


def test_a_region_is_at_a_pixel_with_the_most_terms(wide_field, monkeypatch):
    """A square in which only one pixel beside the middle has all terms."""
    img_xds, prepared, _, _ = wide_field
    n_terms = np.full((96, 80), 2, np.uint8)
    n_terms[50, 33] = 3
    monkeypatch.setattr(
        make_region_point_spread_functions,
        "count_orthonormal_terms",
        lambda *args: n_terms,
    )
    normalization = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    regions_xds = make_regions(img_xds, REGION_SIZE, 0.05, normalization)
    without = make_regions(img_xds, REGION_SIZE, 0.05)
    places, plain = (
        xds.REGION_CENTER_PIXEL.values[0] for xds in (regions_xds, without)
    )
    (moved,) = np.flatnonzero((places != plain).any(axis=1))
    assert tuple(places[moved]) == (50, 33)


def test_what_an_image_keeps_of_its_regions(wide_field):
    """The level of all regions comes from the largest of their side lobes. The record, an
    attribute of the image on disk, has the rest."""
    img_xds, _, _, regions_xds = wide_field
    img_xds = img_xds.copy(deep=True)
    n_region = regions_xds.sizes["region"]
    side_lobes = np.linspace(0.1, 0.3, n_region)[::-1]
    n_terms = np.arange(n_region) % 3 + 1
    install_taylor_regions(img_xds, regions_xds, REGION_SIZE, n_terms, side_lobes)
    name = img_xds.attrs["data_groups"]["residual"]["max_sidelobe_all_regions"]
    assert img_xds[name].dims == ("time", "frequency", "polarization")
    np.testing.assert_array_equal(img_xds[name], np.full((1, 1, 4), 0.3))
    before = wide_field[0].attrs["taylor_terms"]
    record = json.loads(json.dumps(img_xds.attrs["taylor_terms"]))
    assert {**record, "regions": None} == {**before, "regions": None}
    assert record["regions"] == {
        "psf_region_size": REGION_SIZE,
        "n_psf_region": n_region,
        "center_pixel": regions_xds.REGION_CENTER_PIXEL.values[0].tolist(),
        "n_taylor_terms": n_terms.tolist(),
        "max_sidelobe": side_lobes.tolist(),
    }


def _region_at(regions_xds, primary_beam, power):
    """The region whose place has the primary beam nearest to ``power``."""
    place = regions_xds.REGION_CENTER_PIXEL.values[0]
    return int(np.argmin(np.abs(primary_beam[tuple(place.T)] - power)))


def _matrices(functions, n_terms):
    """``[Q_(t+q)]`` ``[t, q, l, m]``."""
    return functions[np.add.outer(np.arange(n_terms), np.arange(n_terms))]


@pytest.mark.parametrize("power", [0.07, 0.35, 0.95])
def test_a_source_of_the_exact_interferometer(wide_field, power):
    """The orthonormal terms around a source of 1 Jy at the place of a region, and around one
    2 arcmin from it, for which the functions are nearly right."""
    img_xds, prepared, region_weights, regions_xds = wide_field
    normalization = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    region = _region_at(regions_xds, img_xds.PRIMARY_BEAM.values[0, 0, 0], power)
    functions, factor = make_taylor_region_functions(
        region_weights, regions_xds, region, normalization, img_xds
    )
    assert functions.shape == (5, 2 * 96, 2 * 80) and functions.dtype == np.float32
    np.testing.assert_allclose(functions[:3, 96, 80], [1.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(
        factor @ factor.T, _matrices(functions, 3)[..., 96, 80], atol=1e-6
    )
    inverse = np.linalg.inv(factor)
    place = regions_xds.REGION_CENTER_PIXEL.values[0, region]
    for offset, largest in ((0, 0), 0.05), ((5, 0), 0.1):
        source = place + offset
        ms_xdt = _observe(source, (1.0, -0.8, 0.7))
        for channel, (ps_xdt, _) in enumerate(prepared["channels"]):
            for of_channel in ps_xdt.values():
                of_channel.VISIBILITY[:] = ms_xdt.VISIBILITY.values[:, :, [channel]]
        continuum.add_residual(img_xds, prepared)
        turn_taylor_residual(img_xds, normalization, True)
        terms = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0, :, 0]
        at_source = terms[:, *source]
        near = np.ix_(*(np.arange(i - 3, i + 4) for i in source))
        in_window = tuple(
            axis - i + half
            for axis, i, half in zip(near, source, (96, 80), strict=True)
        )
        expected = np.einsum(
            "ta,ablm,qb,q->tlm",
            inverse,
            _matrices(functions, 3)[:, :, *in_window],
            inverse,
            at_source,
        )
        difference = np.linalg.norm(terms[:, *near] - expected, axis=0)
        assert difference.max() < largest * np.linalg.norm(at_source)
        # At the pixel of the source they are right, whatever its spectrum.
        assert difference[3, 3] < 1e-6 * np.linalg.norm(at_source)


@pytest.mark.parametrize("power", [0.07, 0.6])
def test_a_clean_can_only_reduce_the_residual(wide_field, power):
    """The matrix of the responses of 7 x 7 sources beside each other has no negative
    eigenvalue."""
    img_xds, prepared, region_weights, regions_xds = wide_field
    functions, factor = make_taylor_region_functions(
        region_weights,
        regions_xds,
        _region_at(regions_xds, img_xds.PRIMARY_BEAM.values[0, 0, 0], power),
        prepared["config"]["setup_products"]["taylor_normalization_xds"],
        img_xds,
    )
    i, j = np.indices((7, 7)).reshape(2, -1)
    between = _matrices(functions, len(factor))[
        :, :, 96 + np.subtract.outer(i, i), 80 + np.subtract.outer(j, j)
    ]
    n = len(factor) * i.size
    eigenvalues = np.linalg.eigvalsh(np.float64(between.swapaxes(1, 2).reshape(n, n)))
    assert eigenvalues[0] > -1e-6 * eigenvalues[-1]


def test_a_channel_below_0_has_no_part_in_the_functions(wide_field):
    """The splines of the parts of the channels can swing below 0 where one of them ends."""
    img_xds, prepared, region_weights, regions_xds = wide_field
    normalization = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    found = []
    for size in (0.0, -0.01):
        part = normalization.TAYLOR_FIT_WEIGHT.copy(deep=True)
        part[{"image_channel": -1}] = size * part.max()
        normalization = normalization.assign(TAYLOR_FIT_WEIGHT=part)
        found.append(
            make_taylor_region_functions(
                region_weights, regions_xds, 0, normalization, img_xds
            )
        )
    np.testing.assert_equal(*found)


@pytest.mark.parametrize("n_terms", [1, 3])
def test_the_largest_side_lobe_of_any_spectrum(n_terms):
    """Orders with a main lobe of 4 x 2 pixels and side lobes made by hand: the response of
    the terms at a pixel is a matrix, and its largest eigenvalue is the side lobe. At another
    pixel all eigenvalues are a little smaller, and the sum of their squares is larger."""
    offset = np.array([(1.0, -0.6), (0.6, 1.0)]) @ np.mgrid[-60:60, -50:50].reshape(
        2, -1
    )
    distance = np.hypot(*(offset / [[4.0], [2.0]]) / np.hypot(1.0, 0.6))
    lobe = (0.5 ** (4.0 * distance**2)).reshape(120, 100)
    # The last order is wider, and that is no side lobe.
    wider = (0.5 ** (4.0 * (distance / 1.3) ** 2)).reshape(120, 100)
    functions = np.stack([lobe, 0.0 * lobe, lobe, 0.1 * lobe, 1.8 * wider])
    functions = functions[: 2 * n_terms - 1]
    of_order = np.array([0.02, -0.15, 0.1, 0.12, -0.2])[: 2 * n_terms - 1]
    functions[:, 80, 20] = of_order
    functions[0, 30, 30] = 0.05
    orders = np.add.outer(np.arange(n_terms), np.arange(n_terms))
    factor = np.linalg.cholesky(functions[:, 60, 50][orders])
    inverse = np.linalg.inv(factor)
    expected = np.abs(np.linalg.eigvalsh(inverse @ of_order[orders] @ inverse.T)).max()
    if n_terms == 3:
        functions[:, 25, 80] = 0.9 * expected * functions[:, 60, 50]
    found = largest_side_lobe_of_terms(functions, factor, [-1e-5, 1e-5])
    # The Gaussian fit of order 0 sees these lobes a little.
    assert found == pytest.approx(expected if n_terms == 3 else 0.05, rel=0.02)
    if n_terms == 3:
        assert expected > 0.2


# --- a mosaic -------------------------------------------------------------------------------------

CENTER = (1.0, np.radians(-20.0))
IMAGE_SIZE = (60, 48)
POINTINGS = np.array([(18, 14), (40, 14), (28, 36), (28, 36)])
# Two groups of channels in the first image channel.
MOSAIC_FREQUENCY = np.array([2.0e9, 2.02e9, 2.2e9, 2.22e9, 3.0e9, 3.05e9])
MOSAIC_IMAGE_FREQUENCY = np.array([2.11e9, 3.025e9])


def _mosaic():
    """Two Measurement Sets with one time for each pointing and random weights, on the tangent
    plane. The fifth channel counts a tenth of its neighbour. The first Measurement Set has the
    autocorrelations of two antennas, too. An antenna without data points away. A baseline has
    no direction."""
    phase_center = [field.source_ra_dec(CENTER, p, IMAGE_SIZE) for p in POINTINGS]
    ms_xdt = field.observe(
        center=CENTER,
        frequency=MOSAIC_FREQUENCY,
        n_time=4,
        sources=(),
        phase_center=np.array(phase_center),
        image_size=IMAGE_SIZE,
    )
    rng = np.random.default_rng(7)
    weight = np.repeat(rng.uniform(1, 2, (*ms_xdt.WEIGHT.shape[:3], 1)), 4, axis=-1)
    weight[:, :, 4] *= 0.1
    ms_xdt["WEIGHT_IMAGING"] = ms_xdt.WEIGHT.copy(data=weight)
    ms_xdt.attrs["data_groups"]["base"]["weight_imaging"] = "WEIGHT_IMAGING"
    ms_xdt.FLAG.values[1, 5, 2:4] = True
    ms_xdt.WEIGHT.values[2, 7] = np.nan
    names = [ms_xdt[f"baseline_antenna{i}_name"].values for i in (1, 2)]
    ms_xdt.FLAG.values[:, (names[0] == "ea08") | (names[1] == "ea08")] = True
    ms_xdt["observation_geometry_xds"].POINTING_RA_DEC.values[:, 8] += 0.2
    ms_xdt.UVW.values[3, 9] = np.nan
    ms_xdt.WEIGHT.values[3, 9] = np.nan
    names[1][3:5] = names[0][3:5]
    ps_xdt = {
        "first": ms_xdt.isel(time=slice(0, 3)),
        "second": ms_xdt.isel(time=slice(3, None), frequency=slice(1, None)),
    }
    img_xds = field.empty_image(
        ms_xdt.polarization.values,
        CENTER,
        MOSAIC_IMAGE_FREQUENCY,
        image_size=IMAGE_SIZE,
    )
    add_tangent_plane_data_group(ps_xdt, img_xds, "base")
    beams = [
        field.beam_dataset(model, "circular", np.inf) for model in field.BEAM_MODELS
    ]
    responses = make_antenna_responses(ps_xdt, img_xds, beams, None, "tangent_plane")
    add_tangent_plane_geometry(ps_xdt, img_xds, responses, "tangent_plane")
    return ps_xdt, img_xds


def test_the_round_beams_of_a_mosaic():
    """The tables of three image channels, two of them made together, on common radii. One
    image channel has no data."""
    tables = [
        xr.Dataset(
            {"ROUND_BEAM": (("frequency", "radius"), beams)},
            {"frequency": frequency, "radius": radius},
        )
        for beams, frequency, radius in (
            ([[1.0, 0.5, 0.0], [1.0, 0.4, 0.0]], [3.0e9, 3.2e9], [0.0, 2.0, 4.0]),
            ([[1.0, 0.0]], [2.0e9], [0.0, 6.0]),
        )
    ]
    radius, power_beam = join_round_beams(
        tables, np.array([2.0e9, 2.5e9, 3.0e9, 3.2e9])
    )
    np.testing.assert_array_equal(radius, [0.0, 2.0, 4.0, 6.0])
    np.testing.assert_allclose(
        power_beam,
        [
            [1.0, 2 / 3, 1 / 3, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.5, 0.0, 0.0],
            [1.0, 0.4, 0.0, 0.0],
        ],
        atol=1e-15,
    )


def test_one_phase_centre_needs_no_round_beam():
    centers = {name: np.full((3, 2), 0.01) for name in ("first", "second")}
    region_weights = {
        name: xr.Dataset({"PHASE_CENTER_LM": (("time", "lm"), of_times)})
        for name, of_times in centers.items()
    }
    assert not needs_round_beam(region_weights)
    centers["second"][1, 0] = 0.02
    assert needs_round_beam(region_weights)


def _change_of_path(ms_xdt, place, steps):
    """``[time, baseline, step]`` how far the path of a source changes with the ``steps``
    ``[n, 2]`` (pixels), if it changes everywhere as at the pixel ``place`` (m)."""
    ra_dec = [
        [field.source_ra_dec(CENTER, place + sign * step, IMAGE_SIZE) for step in steps]
        for sign in (1e-3, -1e-3)
    ]
    source = 0.5e3 * np.subtract(*exact.unit_vector(np.array(ra_dec)))
    centers = ms_xdt["observation_geometry_xds"].PHASE_CENTER_RA_DEC.values
    path = []
    for uvw, center in zip(ms_xdt.UVW.values, centers, strict=True):
        direction = exact.unit_vector(center)
        north, east = exact.north_and_east(direction)
        axes = np.stack([source @ east, source @ north, source @ direction])
        path.append(uvw @ axes)
    return np.array(path)


@pytest.mark.parametrize(
    "region_size, n_group, atol, kernels",
    [(500.0, 6, 2e-6, None), (28.0, 3, 1e-3, None), (5.3, 2, 3e-3, "fast")],
)
def test_the_sums_over_the_samples_of_a_mosaic(
    wide_field, region_size, n_group, atol, kernels
):
    """With a round beam. The phase of each sample changes with the direction as that of a
    source of the exact interferometer near the place of the region. Each channel has its own
    frequency, or two and four of them have one."""
    ps_xdt, img_xds = _mosaic()
    region_weights = make_region_weights(
        ps_xdt, img_xds, "tangent_plane", region_size * field.ARCMIN
    )
    assert region_weights["first"].sizes["channel_group"] == n_group
    # The parts of the image channels in the sums are those of two channels of the field.
    _, prepared, _, _ = wide_field
    raster_xds = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    channels = np.array([0, 4])
    normalization = raster_xds.isel(image_channel=channels).assign_coords(
        image_channel=MOSAIC_IMAGE_FREQUENCY
    )
    # Two frequencies determine two Taylor terms.
    normalization["TAYLOR_MOMENTS"] = xr.zeros_like(normalization.TAYLOR_MOMENTS)
    x = normalization.TAYLOR_VARIABLE.values
    part_on_raster = normalization.TAYLOR_FIT_WEIGHT
    for order in range(5):
        normalization.TAYLOR_MOMENTS.loc[{"psf_taylor_order": order}] = (
            part_on_raster * xr.DataArray(x**order, dims="image_channel")
        ).sum("image_channel") / part_on_raster.sum("image_channel")
    place = np.array([22, 20])
    regions_xds = xr.Dataset(
        {"REGION_CENTER_PIXEL": (("frequency", "region", "lm"), place[None, None])},
        coords={
            "l_window": -field.CELL * np.arange(-40, 40),
            "m_window": field.CELL * np.arange(-36, 36),
        },
    )
    radius = np.linspace(0.0, 20.0 * field.ARCMIN, 200)
    width = 10.0 * field.ARCMIN * 3.0e9 / MOSAIC_IMAGE_FREQUENCY
    power_beam = 0.5 ** (radius / width[:, None]) ** 2
    arguments = region_weights, regions_xds, 0, normalization, img_xds
    functions, factor = make_taylor_region_functions(
        *arguments, (radius, power_beam), 2, kernels=kernels
    )
    assert functions.shape == (3, 80, 72)
    np.testing.assert_allclose(factor, np.eye(2), atol=1e-6)

    lm = np.stack([img_xds.l.values[[place[0]]], img_xds.m.values[[place[1]]]])
    part = values_at_points(part_on_raster, *lm)[:, 0]
    part /= part.sum()
    x = x - part @ x
    x /= np.sqrt(part @ x**2)
    steps = np.array([(0, 0), (3, 1), (-9, 6), (12, 20), (-20, -10), (31, -30)])
    sums, weights = np.zeros((2, len(steps))), np.zeros(2)
    for ms_xdt in ps_xdt.values():
        path = np.nan_to_num(_change_of_path(ms_xdt, place, steps))
        pointing = ms_xdt["observation_geometry_xds"].POINTING_RA_DEC.values[:, :8]
        distance = np.array(
            [
                np.hypot(*(np.mean([_lm(p) for p in of_time], axis=0) - lm[:, 0]))
                for of_time in pointing
            ]
        )
        is_cross = (
            ms_xdt.baseline_antenna1_name.values != ms_xdt.baseline_antenna2_name.values
        )
        for channel, frequency in enumerate(ms_xdt.frequency.values):
            j = int(frequency > 2.5e9)
            weight = ms_xdt.WEIGHT_IMAGING.values[:, :, channel, 0] * is_cross
            weight[ms_xdt.FLAG.values[:, :, channel, 0]] = 0.0
            weight[np.isnan(ms_xdt.WEIGHT.values[:, :, channel, 0])] = 0.0
            weight *= np.interp(distance, radius, power_beam[j])[:, None] ** 2
            phase = 2 * np.pi * path * frequency / SPEED_OF_LIGHT
            sums[j] += np.einsum("tb,tbd->d", weight, np.cos(phase))
            weights[j] += weight.sum()
    mean_beam = part @ power_beam
    overlap = round_beam_overlap(radius, mean_beam, field.CELL * np.hypot(*steps.T))
    of_order = part * x ** np.arange(3)[:, None]
    expected = overlap * (of_order @ (sums / weights[:, None]))
    found = functions[:, *(steps + (40, 36)).T]
    np.testing.assert_allclose(found, expected, rtol=0, atol=atol)

    with pytest.raises(
        ValueError, match=r"No data see the region 0, at the pixel \(22"
    ):
        make_taylor_region_functions(*arguments, (radius[:20], power_beam[:, :20]))


def _lm(ra_dec):
    """Direction cosines about the centre of the mosaic."""
    north, east = exact.north_and_east(exact.unit_vector(CENTER))
    direction = exact.unit_vector(ra_dec)
    return np.array([direction @ east, direction @ north])
