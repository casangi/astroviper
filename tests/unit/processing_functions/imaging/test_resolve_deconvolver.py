import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.imaging.utils.imaging_dict import Key

pytest.importorskip("jubik.instruments.resolve.fast_deconvolution")


def _update(image, name, params, previous_model_xds=None, deconvolver_state=None):
    if previous_model_xds is not None:
        image["SKY_MODEL"] = previous_model_xds.SKY_MODEL.copy(deep=True)
    return DECONVOLVERS[name].deconvolve(
        image,
        {**params, "deconvolver_state": deconvolver_state},
        "SKY_RESIDUAL",
        "POINT_SPREAD_FUNCTION",
        "MAX_SIDELOBE_POINT_SPREAD_FUNCTION",
        "residual",
        "model",
    )


def _continuum_image(shape=(12, 12)):
    yy, xx = np.indices(shape)
    psf = np.exp(-((xx - shape[1] // 2) ** 2 + (yy - shape[0] // 2) ** 2) / 2)
    residual = np.zeros(shape)
    residual[shape[0] // 2, shape[1] // 2] = 1.0
    coords = {
        "time": [0.0],
        "taylor_term": [0],
        "psf_taylor_order": [0],
        "polarization": ["I"],
        "l": np.arange(shape[0], dtype=float),
        "m": np.arange(shape[1], dtype=float),
    }
    xds = xr.Dataset(
        {
            "SKY_RESIDUAL": (
                ("time", "taylor_term", "polarization", "l", "m"),
                residual[None, None, None],
            ),
            "POINT_SPREAD_FUNCTION": (
                ("time", "psf_taylor_order", "polarization", "l", "m"),
                psf[None, None, None],
            ),
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": (
                ("time", "polarization"),
                np.asarray([[0.1]]),
            ),
            "VISIBILITY_NORMALIZATION": (
                ("time", "taylor_term", "polarization"),
                np.asarray([[[100.0]]]),
            ),
            "PRIMARY_BEAM": (
                ("time", "frequency", "polarization", "l", "m"),
                np.ones((1, 1, 1, *shape)),
            ),
        },
        coords=coords,
        attrs={
            "reference_frequency": 1.0e9,
            "data_groups": {
                "residual": {
                    "sky": "SKY_RESIDUAL",
                    "point_spread_function": "POINT_SPREAD_FUNCTION",
                    "visibility_normalization": "VISIBILITY_NORMALIZATION",
                    "primary_beam": "PRIMARY_BEAM",
                }
            },
        },
    )
    return xds


def test_resolve_reports_per_cycle_depth():
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        MODEL_UPDATE_THRESHOLD_PER_CYCLE,
    )

    image = _continuum_image()
    original = image.SKY_RESIDUAL.copy(deep=True)
    stats, _, state = _update(
        image,
        "resolve",
        {
            "threshold_per_cycle": np.array([[[10.0]]]),
            "resolve": {"n_vi_iterations": 0, "prior_mean": 0.1},
        },
    )
    assert state is None
    assert stats[Key(0, 0, 0)]["iter_done"] == [0]
    xr.testing.assert_equal(original, image.SKY_RESIDUAL)
    assert (
        stats[Key(0, 0, 0)]["stop_code"].model_update
        == MODEL_UPDATE_THRESHOLD_PER_CYCLE
    )


def test_resolve_continuum_backend_returns_increment_and_state():
    image = _continuum_image()
    stats, timing, state = _update(
        image,
        "resolve",
        {
            "threshold": 0.0,
            "resolve": {
                "n_vi_iterations": 0,
                "prior_mean": 0.1,
                "seed": 7,
            },
        },
    )

    assert state.major_cycle == 1
    assert "T_resolve" in timing
    assert "SKY_MODEL" in image
    assert "SKY_POSTERIOR_STD" in image
    assert "SKY_POSTERIOR_MEAN" in image
    assert np.isfinite(image["SKY_MODEL"]).all()
    np.testing.assert_allclose(image["SKY_MODEL"], image["SKY_POSTERIOR_MEAN"])
    assert image.attrs["resolve_deconvolution"]["backend"] == "resolve"
    assert image.attrs["resolve_deconvolution"]["mask_policy"].startswith("freeze")
    assert image.attrs["resolve_deconvolution"]["noise_covariance_scale"] == 0.01
    assert image.attrs["resolve_deconvolution"]["noise_kernel"]["mode"] == "fitted"
    assert (
        image.attrs["resolve_deconvolution"]["noise_kernel"]["minimum_eigenvalue"] > 0
    )
    assert stats[Key(0, 0, 0)]["iter_done"] == [0]


def test_resolve_continuum_backend_allows_clipped_noise_kernel():
    image = _continuum_image()

    _update(
        image,
        "resolve",
        {
            "threshold": 0.0,
            "resolve": {
                "n_vi_iterations": 0,
                "prior_mean": 0.1,
                "noise_kernel_mode": "clipped",
            },
        },
    )

    assert image.attrs["resolve_deconvolution"]["noise_kernel"]["mode"] == "clipped"


def test_resolve_continuum_backend_constructs_primary_beam_mask():
    image = _continuum_image()
    image["PRIMARY_BEAM"].data[..., :3, :] = 0.1

    _update(
        image,
        "resolve",
        {
            "threshold": 0.0,
            "primary_beam_limit": 0.2,
            "resolve": {"n_vi_iterations": 0, "prior_mean": 0.1, "seed": 7},
        },
    )

    assert np.any(image["SKY_MODEL"].values[..., 3:, :])
    assert not np.any(image["SKY_MODEL"].values[..., :3, :])


def test_resolve_continuum_backend_reuses_first_automatic_noise_scale():
    from jubik.instruments.resolve import ResolveDeconvolver

    ResolveDeconvolver.clear_convolution_cache()
    first_image = _continuum_image()
    _, _, first_state = _update(
        first_image,
        "resolve",
        {
            "threshold": 0.0,
            "resolve": {"n_vi_iterations": 0, "prior_mean": 0.1},
        },
    )

    second_image = _continuum_image()
    second_image["VISIBILITY_NORMALIZATION"].data[...] = 50.0
    _, timing, second_state = _update(
        second_image,
        "resolve",
        {
            "threshold": 0.0,
            "resolve": {"n_vi_iterations": 0, "prior_mean": 0.1},
        },
        previous_model_xds=first_image,
        deconvolver_state=first_state,
    )

    assert first_state.noise_covariance_scale == 0.01
    assert second_state.noise_covariance_scale == 0.01
    np.testing.assert_allclose(second_image.SKY_MODEL, second_image.SKY_POSTERIOR_MEAN)
    assert second_image.attrs["resolve_deconvolution"]["noise_covariance_scale"] == 0.01
    assert (
        second_image.attrs["resolve_deconvolution"]["diagnostics"]["operator_changed"]
        is False
    )
    assert bool(timing["resolve_operator_cache_hit"].iloc[0]) is True


def test_resolve_continuum_backend_uses_registered_mvc_weight_sum():
    image = _continuum_image().drop_vars("VISIBILITY_NORMALIZATION")
    image["MVC_RESIDUAL_WEIGHT_SUM"] = (
        ("time", "polarization"),
        np.asarray([[250.0]]),
    )
    image.attrs["data_groups"]["residual"]["visibility_normalization"] = (
        "MVC_RESIDUAL_WEIGHT_SUM"
    )

    _, _, state = _update(
        image,
        "resolve",
        {
            "threshold": 0.0,
            "resolve": {"n_vi_iterations": 0, "prior_mean": 0.1},
        },
    )

    assert state.noise_covariance_scale == 1.0 / 250.0
    assert image.attrs["resolve_deconvolution"]["noise_covariance_scale"] == (
        1.0 / 250.0
    )


def test_resolve_continuum_backend_rejects_missing_automatic_noise_scale():
    image = _continuum_image().drop_vars("VISIBILITY_NORMALIZATION")

    with np.testing.assert_raises_regex(
        ValueError,
        "requires a positive image-noise normalization",
    ):
        _update(
            image,
            "resolve",
            {
                "threshold": 0.0,
                "resolve": {"n_vi_iterations": 0, "prior_mean": 0.1},
            },
        )


def test_resolve_continuum_backend_accepts_explicit_noise_scale_without_weights():
    image = _continuum_image().drop_vars("VISIBILITY_NORMALIZATION")

    _, _, state = _update(
        image,
        "resolve",
        {
            "threshold": 0.0,
            "resolve": {
                "n_vi_iterations": 0,
                "prior_mean": 0.1,
                "noise_covariance_scale": 0.25,
            },
        },
    )

    assert state.noise_covariance_scale == 0.25


def test_resolve_continuum_backend_rejects_multiple_taylor_terms():
    image = _continuum_image()
    residual = image["SKY_RESIDUAL"]
    image = image.drop_dims("taylor_term")
    image["SKY_RESIDUAL"] = xr.concat(
        [residual, residual], dim="taylor_term"
    ).assign_coords(taylor_term=[0, 1])

    with np.testing.assert_raises_regex(NotImplementedError, "requires nterms=1"):
        _update(
            image,
            "resolve",
            {"resolve": {"n_vi_iterations": 0}},
        )


@pytest.mark.parametrize("mode", ["mfs", "mvc"])
def test_resolve_off_axis_intrinsic_sky_and_apparent_response(mode):
    from scipy.signal import convolve2d

    image = _continuum_image()
    residual = image.SKY_RESIDUAL.values[0, 0, 0]
    psf = image.POINT_SPREAD_FUNCTION.values[0, 0, 0]
    gain = np.ones_like(residual)
    gain[:, :5] = 0.5
    if mode == "mfs":
        # The fitted gain may differ from the monochromatic reference beam.
        image["PRIMARY_BEAM_TAYLOR"] = image.SKY_RESIDUAL.copy(
            data=gain[None, None, None]
        )
        image.PRIMARY_BEAM_TAYLOR.attrs["continuum_mode"] = "mfs"
    else:
        image.PRIMARY_BEAM.values[...] = gain
    residual.fill(0)
    residual[6, 3] = 0.5
    before = residual.copy()
    _, _, state = _update(
        image,
        "resolve",
        {
            "resolve": {
                "n_vi_iterations": 1,
                "n_samples": 1,
                "maxiter": 2,
                "cg_maxiter": 2,
                "seed": 7,
            }
        },
    )
    assert state.prior_mean == 1.0
    intrinsic = image.SKY_POSTERIOR_MEAN.values[0, 0, 0]
    np.testing.assert_allclose(intrinsic, state.previous_mean)
    np.testing.assert_allclose(image.SKY_MODEL.values[0, 0, 0], gain * intrinsic)
    assert image.SKY_POSTERIOR_STD.values[0, 0, 0, 6, 3] > 0
    # Independent linear convolution, cropped around the centered PSF.
    nx, ny = psf.shape
    dirty_model = convolve2d(gain * intrinsic, psf, mode="full")[
        nx // 2 : nx // 2 + nx, ny // 2 : ny // 2 + ny
    ]
    np.testing.assert_allclose(before - residual, dirty_model, atol=1e-10)
