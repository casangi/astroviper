"""Unit tests for the residual update of the cube imager.

The residual update must work for whichever measurement-set data group is
imaged (``processing_set_data_group_name``), not only ``"base"``: the loaders
hand the node task a processing set that holds only the requested group, and
the imaging driver's default group is ``"corrected"``. A residual update with a
sky model degrids that model; the degrid has to read the ``uvw`` of the imaged
group, and the ``model`` visibility group it registers has to inherit the imaged
group's roles.

All data are small and synthetic (no downloads).
"""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    CASA_GRIDDING_KERNEL_PARAMS,
    as_gridding_kernel,
    correction,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.gcf_prolate_spheroidal import (
    create_prolate_spheroidal_kernel_1D,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.kernel_lookup import (
    stencil_values,
)
from astroviper.processing_functions.imaging.imager_cube_single_field import (
    ImagerCubeSingleField,
)
from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
    imaging_setup_single_field,
)
from astroviper.processing_functions.imaging.residual_update.make_visibility_model import (
    make_visibility_model_single_field,
)
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)
from tests.unit.processing_functions.imaging import exact_small_field as small_field
from tests.unit.processing_functions.imaging.degrid_test_datasets import (
    OVERSAMPLING,
    SUPPORT,
)
from tests.unit.processing_functions.imaging.degrid_test_datasets import (
    build_datasets as _build_degrid_datasets,
)

# Variables of the three MSv4 groups of the converter, and of one with the name of a result.
MS_DATA_GROUPS = {
    name: {
        "correlated_data": correlated_data,
        "flag": "FLAG",
        "weight": "WEIGHT",
        "uvw": "UVW",
    }
    for name, correlated_data in {
        "base": "VISIBILITY",
        "corrected": "VISIBILITY_CORRECTED",
        "model": "VISIBILITY_MODEL",
        "residual": "VISIBILITY_RESIDUAL",
    }.items()
}

FREQUENCY = 1.4e9
IMAGE_SIZE = [32, 32]
CELL_SIZE = np.array([-1.0e-4, 1.0e-4])  # rad
UV_EXTENT = 150.0  # metres; well inside the padded uv grid for this cell size


def _point_source_processing_set(
    data_group_name, n_time=8, n_antenna=4, polarization=("XX", "YY")
):
    """A one-MSv4 processing set observing a 1 Jy unpolarized point source.

    The source sits at the phase centre, so every ``XX``/``YY`` visibility is
    ``1 + 0j``. As a loader returns it, the measurement set holds only the
    variables and the data group named ``data_group_name``.
    """
    rng = np.random.default_rng(0)
    antennas = [f"a{i}" for i in range(n_antenna)]
    pairs = [(a, b) for i, a in enumerate(antennas) for b in antennas[i + 1 :]]
    n_baseline = len(pairs)
    shape = (n_time, n_baseline, 1, len(polarization))

    uvw = np.zeros((n_time, n_baseline, 3))
    uvw[..., :2] = rng.uniform(-UV_EXTENT, UV_EXTENT, (n_time, n_baseline, 2))

    data_group = MS_DATA_GROUPS[data_group_name]
    vis_dims = ("time", "baseline_id", "frequency", "polarization")
    ms_xds = xr.Dataset(
        data_vars={
            data_group["correlated_data"]: (
                vis_dims,
                np.ones(shape, dtype=np.complex128),
            ),
            data_group["flag"]: (vis_dims, np.zeros(shape, dtype=bool)),
            data_group["weight"]: (vis_dims, np.ones(shape)),
            data_group["uvw"]: (("time", "baseline_id", "uvw_label"), uvw),
        },
        coords={
            "time": np.arange(n_time, dtype=float),
            "baseline_id": np.arange(n_baseline),
            "baseline_antenna1_name": ("baseline_id", [a for a, _ in pairs]),
            "baseline_antenna2_name": ("baseline_id", [b for _, b in pairs]),
            "frequency": [FREQUENCY],
            "polarization": list(polarization),
            "uvw_label": ["u", "v", "w"],
        },
        attrs={"data_groups": {data_group_name: dict(data_group)}},
    )
    return xr.DataTree.from_dict({"ms_0": ms_xds})


def _empty_image(polarization=("XX", "YY")):
    from xradio.image import make_empty_sky_image

    return make_empty_sky_image(
        phase_center=np.array([1.0, 0.5]),
        image_size=IMAGE_SIZE,
        cell_size=CELL_SIZE,
        frequency_coords=[FREQUENCY],
        pol_coords=list(polarization),
        time_coords=[0],
        do_sky_coords=False,
    )


def _add_point_source_model(img_xds, flux=1.0):
    """Register a ``model`` image group holding ``flux`` Jy (Stokes I) at the centre.

    Creates the group the way the model update does: in = ``residual``,
    out = ``model`` with the ``sky`` role renamed to ``SKY_MODEL``.
    """
    _, data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name="residual",
        data_group_out_name="model",
        data_group_out_modified={"sky": "SKY_MODEL"},
        overwrite=True,
    )
    model = xr.zeros_like(img_xds["SKY_RESIDUAL"])
    centre = {
        "polarization": "I",
        "l": img_xds.l.values[np.argmin(np.abs(img_xds.l.values))],
        "m": img_xds.m.values[np.argmin(np.abs(img_xds.m.values))],
    }
    model.loc[centre] = flux
    img_xds[data_group_out["sky"]] = model
    modify_data_groups_xds(
        img_xds,
        data_group_out_name="model",
        data_group_out=data_group_out,
        description="Point-source test model.",
    )
    return img_xds


@pytest.mark.parametrize("data_group_name", MS_DATA_GROUPS)
def test_residual_update_with_model_uses_the_imaged_data_group(data_group_name):
    """A cycle with a sky model degrids against the imaged group, not ``base``.

    Regression: ``make_visibility_model_single_field`` used to drop the group
    name, so the degridder fell back to ``"base"`` and every deconvolution
    with another group (the driver's default ``"corrected"`` included) failed
    with ``Data group base not found``.
    """
    ps_xdt = _point_source_processing_set(data_group_name)
    image_params = {
        "image_size": IMAGE_SIZE,
        "cell_size": CELL_SIZE,
        "phase_direction": np.array([1.0, 0.5]),
        "time_coords": [0],
        "polarization_coords": ["I", "Q"],
        "fft_padding": 1.2,
    }
    common = dict(
        processing_set_data_group_name=data_group_name,
        single_precision_image=False,
        fft_backend="scipy",
    )

    img_xds = _empty_image()
    imaging_setup_single_field(
        ps_xdt,
        img_xds,
        image_params,
        {"weighting": "natural"},
        primary_beam_params={"telescope": "alma"},
        **common,
    )
    ImagerCubeSingleField.residual_update(
        ps_xdt, img_xds, image_params, model_exists=False, **common
    )
    dirty_peak = float(np.abs(img_xds["SKY_RESIDUAL"].sel(polarization="I")).max())
    assert dirty_peak > 0.5

    # One model update's worth of model: the true source.
    img_xds = _add_point_source_model(img_xds)
    ImagerCubeSingleField.residual_update(
        ps_xdt, img_xds, image_params, model_exists=True, **common
    )

    ms_xdt = ps_xdt["ms_0"]
    imaged_group = MS_DATA_GROUPS[data_group_name]
    ms_data_groups = ms_xdt.attrs["data_groups"]
    # The residual group inherits the imaged group's roles. The model visibilities
    # do not stay in the memory.
    for role in ("flag", "weight", "uvw"):
        assert ms_data_groups["cycle_residual"][role] == imaged_group[role]
    assert set(ms_data_groups) == {data_group_name, "cycle_residual"}
    assert "VISIBILITY_CYCLE_MODEL" not in ms_xdt
    observed = imaged_group["correlated_data"]
    assert ms_data_groups[data_group_name]["correlated_data"] == observed
    np.testing.assert_array_equal(
        ms_xdt[observed],
        _point_source_processing_set(data_group_name)["ms_0"][observed],
    )

    # Degridding the true source predicts the observed visibilities, so the
    # residual visibilities and the residual image are (close to) zero.
    residual = ms_xdt.VISIBILITY_CYCLE_RESIDUAL.values
    np.testing.assert_allclose(residual, 0.0, rtol=0, atol=1e-2)
    residual_peak = float(np.abs(img_xds["SKY_RESIDUAL"]).max())
    assert residual_peak < 1e-2 * dirty_peak


@pytest.mark.parametrize(
    "polarization,stokes",
    [(["XX", "YY"], ["I", "Q"]), (["XX", "XY", "YX", "YY"], ["I", "Q", "U", "V"])],
)
def test_a_kept_uv_grid_is_not_added_to(polarization, stokes):
    """Every residual update makes its own uv grid: with the grid kept in the
    image dataset the residuals are those without it, bit for bit."""
    image_params = {
        "image_size": IMAGE_SIZE,
        "cell_size": CELL_SIZE,
        "phase_direction": np.array([1.0, 0.5]),
        "time_coords": [0],
        "polarization_coords": stokes,
        "fft_padding": 1.2,
    }
    common = dict(processing_set_data_group_name="base", fft_backend="scipy")
    residuals = {}
    for keep in ((), ("visibility",)):
        ps_xdt = _point_source_processing_set("base", polarization=polarization)
        img_xds = _empty_image(polarization)
        imaging_setup_single_field(
            ps_xdt,
            img_xds,
            image_params,
            {"weighting": "natural"},
            primary_beam_params={"telescope": "alma"},
            **common,
        )
        residuals[keep] = []
        for cycle in range(3):
            ImagerCubeSingleField.residual_update(
                ps_xdt,
                img_xds,
                image_params,
                model_exists=cycle > 0,
                image_data_variables_keep=list(keep),
                **common,
            )
            assert ("VISIBILITY" in img_xds) == bool(keep)
            residuals[keep].append(img_xds["SKY_RESIDUAL"].values.copy())
            if cycle == 0:
                img_xds = _add_point_source_model(img_xds)
    np.testing.assert_array_equal(residuals[()], residuals["visibility",])


@pytest.mark.parametrize(
    "polarization,stokes",
    [(["XX", "YY"], ["I", "Q"]), (["XX", "XY", "YX", "YY"], ["I", "Q", "U", "V"])],
)
def test_kept_normalizations_stay_in_the_correlation_basis(
    monkeypatch, polarization, stokes
):
    """The setup and every residual update turn the image to Stokes but leave
    the normalizations of the kept uv grids as the gridder made them, the sums
    of each correlation."""
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )

    gridder_class = GRIDDERS["anti_alias"]
    normalization_roles = {
        "point_spread_function": "uv_sampling_normalization",
        "sky": "visibility_normalization",
    }
    made = {}

    class Spy(gridder_class):
        @staticmethod
        def uv_to_image(img_xds, **kwargs):
            (role,) = kwargs["image_data_group_out_modified"]
            name = img_xds.attrs["data_groups"][kwargs["image_data_group_in_name"]][
                normalization_roles[role]
            ]
            made[name] = img_xds[name].values.copy()
            return gridder_class.uv_to_image(img_xds, **kwargs)

    monkeypatch.setitem(GRIDDERS, "anti_alias", Spy)
    image_params = {
        "image_size": IMAGE_SIZE,
        "cell_size": CELL_SIZE,
        "phase_direction": np.array([1.0, 0.5]),
        "time_coords": [0],
        "polarization_coords": stokes,
        "fft_padding": 1.2,
    }
    common = dict(
        processing_set_data_group_name="base",
        single_precision_image=False,
        fft_backend="scipy",
    )
    ps_xdt = _point_source_processing_set("base", polarization=polarization)
    img_xds = _empty_image(polarization)
    imaging_setup_single_field(
        ps_xdt,
        img_xds,
        image_params,
        {"weighting": "natural"},
        primary_beam_params={"telescope": "alma"},
        image_data_variables_keep=["uv_sampling"],
        **common,
    )
    assert "UV_SAMPLING" in img_xds
    np.testing.assert_array_equal(
        img_xds["UV_SAMPLING_NORMALIZATION"], made["UV_SAMPLING_NORMALIZATION"]
    )
    for cycle in range(2):
        ImagerCubeSingleField.residual_update(
            ps_xdt,
            img_xds,
            image_params,
            model_exists=cycle > 0,
            image_data_variables_keep=["visibility"],
            **common,
        )
        assert list(img_xds.polarization.values) == stokes
        assert "VISIBILITY" in img_xds
        for name in ("UV_SAMPLING_NORMALIZATION", "VISIBILITY_NORMALIZATION"):
            np.testing.assert_array_equal(img_xds[name], made[name])
        if cycle == 0:
            img_xds = _add_point_source_model(img_xds)


@pytest.mark.parametrize(
    "polarization,basis,stokes",
    [
        (["XX", "YY"], "linear", ["I", "Q"]),
        (["RR", "LL"], "circular", ["I", "V"]),
        (["XX", "XY", "YX", "YY"], "linear", ["I", "Q", "U", "V"]),
        (["RR", "RL", "LR", "LL"], "circular", ["I", "Q", "U", "V"]),
    ],
)
@pytest.mark.parametrize("single_precision_image", [True, False])
def test_residual_update_leaves_the_model_unchanged(
    polarization, basis, stokes, single_precision_image
):
    """The model reaches the next model update as it was: the residual update
    keeps it out of the image's round trip to the correlation basis and back,
    which rounds with Q, U or V in the model (here normal deviates in every
    Stokes plane; uniform ones lie on a grid on which that round trip is
    exact in double precision)."""
    ps_xdt = _point_source_processing_set("base", polarization=polarization)
    image_params = {
        "image_size": IMAGE_SIZE,
        "cell_size": CELL_SIZE,
        "phase_direction": np.array([1.0, 0.5]),
        "time_coords": [0],
        "polarization_coords": stokes,
        "fft_padding": 1.2,
    }
    common = dict(
        processing_set_data_group_name="base",
        single_precision_image=single_precision_image,
        fft_backend="scipy",
    )
    img_xds = _empty_image(polarization)
    imaging_setup_single_field(
        ps_xdt,
        img_xds,
        image_params,
        {"weighting": "natural"},
        primary_beam_params={"telescope": "alma"},
        **common,
    )
    common["instrument_polarization_basis"] = basis
    ImagerCubeSingleField.residual_update(
        ps_xdt, img_xds, image_params, model_exists=False, **common
    )
    img_xds = _add_point_source_model(img_xds)
    model = img_xds["SKY_MODEL"]
    model.values[...] = np.random.default_rng(1).standard_normal(model.shape)
    before = model.copy(deep=True)

    ImagerCubeSingleField.residual_update(
        ps_xdt, img_xds, image_params, model_exists=True, **common
    )

    xr.testing.assert_identical(img_xds["SKY_MODEL"], before)
    assert list(img_xds.polarization.values) == stokes
    assert img_xds.attrs["data_groups"]["model"]["sky"] == "SKY_MODEL"


def _without_tables(ps_xdt, img_xds, setup_products):
    setup_products["gcf_xds"] = None


def _without_directions(ps_xdt, img_xds, setup_products):
    del ps_xdt["ms_0"]["tangent_plane_geometry_xds"]


def _with_a_model_that_is_not_finite(ps_xdt, img_xds, setup_products):
    img_xds.SKY_MODEL[0, 0, 1, 20, 30] = np.nan


@pytest.mark.parametrize(
    "gridder, change, error, message",
    [
        ("aw_projection", _without_tables, KeyError, "ROUND_BEAM"),
        ("aw_projection", _without_directions, KeyError, "'ms_0'.*tangent_plane_geom"),
        ("aw_projection", _with_a_model_that_is_not_finite, ValueError, "not finite"),
        ("w_projection", _with_a_model_that_is_not_finite, ValueError, "not finite"),
    ],
)
def test_a_refused_residual_update_changes_nothing(gridder, change, error, message):
    """With the beams of the antennas. The residual image is still there, too."""
    (ps_xdt, img_xds, image_params, *_), options = small_field.image_arguments(
        [small_field.observe(n_time=1, sources=small_field.SOURCES[:1])]
    )
    common = {
        "processing_set_data_group_name": "base",
        "single_precision_image": False,
        "gridder": gridder,
    }
    _, setup_products = ImagerCubeSingleField.imaging_setup(
        ps_xdt,
        img_xds,
        image_params,
        {"weighting": "natural"},
        None,
        beam_models=options["beam_models"],
        psf_fitting_method="casa",
        **common,
    )
    common["instrument_polarization_basis"] = "circular"
    common["setup_products"] = setup_products
    ImagerCubeSingleField.residual_update(
        ps_xdt, img_xds, image_params, False, **common
    )
    img_xds["SKY_MODEL"] = xr.zeros_like(img_xds.SKY_RESIDUAL)
    img_xds.SKY_MODEL[0, 0, :, 24, 32] = 1.0
    img_xds.attrs["data_groups"]["model"] = {
        **img_xds.attrs["data_groups"]["residual"],
        "sky": "SKY_MODEL",
    }
    change(ps_xdt, img_xds, setup_products)
    before = ps_xdt.copy(deep=True), img_xds.copy(deep=True)
    with pytest.raises(error, match=message):
        ImagerCubeSingleField.residual_update(
            ps_xdt, img_xds, image_params, True, **common
        )
    assert ps_xdt.identical(before[0]) and img_xds.identical(before[1])


def test_imaging_setup_uses_the_primary_beam_params():
    """primary_beam_params reach the primary beam of the setup (the VLA beam here),
    which the transform to Stokes leaves alone, also through image_cube_single_field."""
    from astroviper.processing_functions.antenna_beams.beam_models import (
        EVLA_BEAM_POLYNOMIAL_MAX_RAD_1GHZ,
        read_beam_polynomial_coefficients,
    )
    from astroviper.processing_functions.antenna_beams.symmetric_beams import (
        polynomial_beam_response,
    )
    from astroviper.processing_functions.imaging.image_cube_single_field import (
        image_cube_single_field,
    )

    image_params = {
        "image_size": IMAGE_SIZE,
        "cell_size": CELL_SIZE,
        "phase_direction": np.array([1.0, 0.5]),
        "time_coords": [0],
        "polarization_coords": ["I", "Q"],
        "fft_padding": 1.2,
    }
    common = dict(
        processing_set_data_group_name="base",
        single_precision_image=False,
        fft_backend="scipy",
    )
    beams = {}
    for name in ("alma", "vla"):
        img_xds = _empty_image()
        imaging_setup_single_field(
            _point_source_processing_set("base"),
            img_xds,
            image_params,
            {"weighting": "natural"},
            primary_beam_params={"telescope": name},
            **common,
        )
        beams[name] = img_xds["PRIMARY_BEAM"].values[0, 0]
    expected = polynomial_beam_response(
        _empty_image().l.values[:, None],
        _empty_image().m.values[None, :],
        FREQUENCY,
        read_beam_polynomial_coefficients("EVLA_").BPC.sel(frequency=1424e6).values[0],
        EVLA_BEAM_POLYNOMIAL_MAX_RAD_1GHZ,
        ipower=2,
        n_sample=None,
    )
    for plane in beams["vla"]:  # I and Q
        np.testing.assert_array_equal(plane, expected)
    assert not np.allclose(beams["vla"], beams["alma"])

    img_xds = _empty_image()
    image_cube_single_field(
        _point_source_processing_set("base"),
        img_xds,
        image_params,
        {"weighting": "natural"},
        {
            "max_iter": 0,
            "max_cycles": 0,
            "threshold": 0.0,
            "gain": 0.1,
            "psf_sidelobe_factor": 1.5,
            "max_iter_per_cycle": -1,
            "min_psf_fraction": 0.05,
            "max_psf_fraction": 0.8,
        },
        primary_beam_params={"telescope": "vla"},
        image_data_variables_keep=["primary_beam"],
        **common,
    )
    for plane in img_xds["PRIMARY_BEAM"].values[0, 0]:
        np.testing.assert_array_equal(plane, expected)


def _offset_point_source_processing_set(l0, m0, n_uv, n_visibility=3000):
    """A unit point source at ``(l0, m0)`` observed at random uv points (w = 0)."""
    rng = np.random.default_rng(1)
    u_max = (
        0.45 / CELL_SIZE[1]
    )  # wavelengths: 0.45 of the half width of the padded grid
    uv = rng.uniform(-u_max, u_max, (1, n_visibility, 2))
    uvw = np.concatenate(
        [uv * 299792458.0 / FREQUENCY, np.zeros((1, n_visibility, 1))], axis=-1
    )
    fringe = np.exp(2j * np.pi * (uv[0, :, 0] * l0 + uv[0, :, 1] * m0))
    vis = np.repeat(fringe[None, :, None, None], 2, axis=-1)
    data_group = MS_DATA_GROUPS["base"]
    vis_dims = ("time", "baseline_id", "frequency", "polarization")
    ms_xds = xr.Dataset(
        data_vars={
            data_group["correlated_data"]: (vis_dims, vis),
            data_group["flag"]: (vis_dims, np.zeros(vis.shape, dtype=bool)),
            data_group["weight"]: (vis_dims, np.ones(vis.shape)),
            data_group["uvw"]: (("time", "baseline_id", "uvw_label"), uvw),
        },
        coords={
            "time": [0.0],
            "baseline_id": np.arange(n_visibility),
            "baseline_antenna1_name": (
                "baseline_id",
                [f"a{i}" for i in range(n_visibility)],
            ),
            "baseline_antenna2_name": (
                "baseline_id",
                [f"b{i}" for i in range(n_visibility)],
            ),
            "frequency": [FREQUENCY],
            "polarization": ["XX", "YY"],
            "uvw_label": ["u", "v", "w"],
        },
        attrs={"data_groups": {"base": dict(data_group)}},
    )
    return xr.DataTree.from_dict({"ms_0": ms_xds})


def _degrid_error(kernel, x, y, n_offsets=4000):
    """RMS over sub cell offsets of degridded / true - 1 for a source at (x, y).

    Per axis the degridder returns the stencil response divided by its stencil
    sum and by the correction; the two axes multiply.
    """
    offsets = -0.5 + (np.arange(n_offsets) + 0.5) / n_offsets
    attrs = kernel["ANTI_ALIAS"].attrs
    values = stencil_values(
        kernel["ANTI_ALIAS"].values,
        attrs["support"],
        attrs["oversampling"],
        attrs["interpolation"],
        offsets,
    )
    rel = np.arange(attrs["support"]) - attrs["support"] // 2
    moments = []
    for pos in (x, y):
        response = values @ np.exp(2j * np.pi * rel * pos)
        ratio = response * np.exp(2j * np.pi * offsets * pos) / values.sum(axis=1)
        ratio /= correction(kernel, np.array([pos]))[0]
        moments.append((np.mean(np.abs(ratio) ** 2), np.mean(ratio)))
    (sq_x, mean_x), (sq_y, mean_y) = moments
    return np.sqrt(sq_x * sq_y - 2.0 * (mean_x * mean_y).real + 1.0)


@pytest.mark.parametrize(
    "gridding_kernel_params",
    [
        None,
        CASA_GRIDDING_KERNEL_PARAMS,
        {
            "type": "exponential_semicircle",
            "support": 7,
            "oversampling": 1000,
            "interpolation": "nearest",
        },
        {
            "type": "exponential_semicircle",
            "support": 7,
            "oversampling": 100,
            "interpolation": "linear",
        },
        {
            "type": "least_misfit",
            "support": 7,
            "oversampling": 1000,
            "interpolation": "linear",
        },
    ],
)
@pytest.mark.parametrize("offset", [(30, 0), (40, 20)])
def test_residual_of_the_true_model_is_the_degrid_error(gridding_kernel_params, offset):
    """The residual visibilities of the true model are the map error of the kernel applied."""
    from xradio.image import make_empty_sky_image

    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        make_gridding_kernel,
    )
    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )

    image_size = [128, 128]
    img_xds = make_empty_sky_image(
        phase_center=np.array([1.0, 0.5]),
        image_size=image_size,
        cell_size=CELL_SIZE,
        frequency_coords=[FREQUENCY],
        pol_coords=["XX", "YY"],
        time_coords=[0],
        do_sky_coords=False,
    )
    i, j = image_size[0] // 2 + offset[0], image_size[1] // 2 + offset[1]
    n_uv = padded_grid_size(image_size, 1.2)[0]
    ps_xdt = _offset_point_source_processing_set(
        img_xds.l.values[i], img_xds.m.values[j], n_uv
    )
    image_params = {
        "image_size": image_size,
        "cell_size": CELL_SIZE,
        "phase_direction": np.array([1.0, 0.5]),
        "time_coords": [0],
        "polarization_coords": ["I", "Q"],
        "fft_padding": 1.2,
    }
    common = dict(
        processing_set_data_group_name="base",
        single_precision_image=False,
        fft_backend="scipy",
        gridding_kernel_params=gridding_kernel_params,
    )
    imaging_setup_single_field(
        ps_xdt,
        img_xds,
        image_params,
        {"weighting": "natural"},
        primary_beam_params={"telescope": "alma"},
        **common,
    )
    ImagerCubeSingleField.residual_update(
        ps_xdt, img_xds, image_params, model_exists=False, **common
    )
    img_xds = _add_point_source_model(img_xds, flux=0.0)
    img_xds["SKY_MODEL"].values[0, 0, 0, i, j] = 1.0
    ImagerCubeSingleField.residual_update(
        ps_xdt, img_xds, image_params, model_exists=True, **common
    )
    residual = ps_xdt["ms_0"]["VISIBILITY_CYCLE_RESIDUAL"].values[0, :, 0, 0]
    kernel = make_gridding_kernel(gridding_kernel_params, 1.2)
    expected = _degrid_error(kernel, offset[0] / n_uv, offset[1] / n_uv)
    np.testing.assert_allclose(
        np.sqrt(np.mean(np.abs(residual) ** 2)), expected, rtol=0.05
    )


@pytest.mark.parametrize("data_group_name", ["base", "corrected"])
def test_make_visibility_model_reads_the_input_data_group(data_group_name):
    """Every MS is degridded against ``ms_data_group_in_name``."""
    ms_list = []
    for seed in range(2):
        ms_xds, img_xds, _ = _build_degrid_datasets(seed=seed)
        # Rename the helper's "base" group to the group under test.
        ms_xds.attrs["data_groups"] = {
            data_group_name: ms_xds.attrs["data_groups"]["base"]
        }
        ms_list.append(ms_xds)
    ps_xdt = xr.DataTree.from_dict({f"ms_{i}": ms for i, ms in enumerate(ms_list)})
    cgk_1D = create_prolate_spheroidal_kernel_1D(OVERSAMPLING, SUPPORT)

    make_visibility_model_single_field(
        ps_xdt,
        img_xds,
        as_gridding_kernel(cgk_1D),
        ms_data_group_in_name=data_group_name,
    )

    for ms_xdt in ps_xdt.values():
        model_group = ms_xdt.attrs["data_groups"]["model"]
        assert model_group["correlated_data"] == "VISIBILITY_MODEL"
        assert model_group["uvw"] == "UVW"
        assert model_group["weight_imaging"] == "WEIGHT_IMAGING"
        # The helper's uniform 2+0j UV model degrids to a constant.
        np.testing.assert_allclose(
            ms_xdt["VISIBILITY_MODEL"].values, 2.0 + 0.0j, rtol=0, atol=1e-5
        )


def test_make_visibility_model_missing_input_data_group_raises():
    """An input group the measurement set does not hold is reported, not guessed."""
    ms_xds, img_xds, _ = _build_degrid_datasets()
    ps_xdt = xr.DataTree.from_dict({"ms_0": ms_xds})
    cgk_1D = create_prolate_spheroidal_kernel_1D(OVERSAMPLING, SUPPORT)

    with pytest.raises(ValueError, match="Data group corrected not found"):
        make_visibility_model_single_field(
            ps_xdt,
            img_xds,
            as_gridding_kernel(cgk_1D),
            ms_data_group_in_name="corrected",
        )


def test_direct_cube_setup_checks_fitter_before_input_access():
    from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
        imaging_setup_single_field,
    )

    with pytest.raises(ValueError, match="psf_fitting_method"):
        imaging_setup_single_field(
            None, None, {"fft_padding": 1.2}, {}, psf_fitting_method="bad"
        )
