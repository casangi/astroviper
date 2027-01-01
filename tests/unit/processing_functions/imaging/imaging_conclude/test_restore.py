"""Unit tests for :mod:`astroviper.processing_functions.imaging.imaging_conclude.restore`.

The tests build synthetic image datasets (no downloaded data) and check that
``restore_image``:

- restores ``model * clean_beam + residual`` with a unit-peak beam,
- builds the clean beam with the same orientation/size convention as the PSF
  Gaussian fit (validated by a round-trip through
  :func:`point_spread_function_gaussian_fit`),
- preserves dtype, registers the restored data group, and does not mutate the
  input residual/model variables,
- falls back to the residual where the beam is undefined or the model is empty.
"""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.imaging_conclude import (
    restore as restore_module,
)
from astroviper.processing_functions.imaging.imaging_conclude.restore import (
    _inverse_rfft2,
    _multiply_by_correcting_transform,
    clean_beam_grid,
    clean_beam_kernel_ft,
    convolve_with_clean_beam,
    elliptical_gaussian_kernel,
    peaks_at_restoring_beam,
    primary_beam_corrected_plane,
    restore_image,
    restore_image_arrays,
)


def _make_restore_xds(
    nt=1,
    nf=1,
    npol=2,
    ny=64,
    nx=64,
    beams=None,
    residual=None,
    model=None,
    dtype=np.float32,
    delta=1.0e-3,
):
    """Build a minimal image Dataset with residual + model data groups.

    ``beams`` maps ``(t, f)`` -> ``(major_fwhm_rad, minor_fwhm_rad, pa_rad)`` and
    is broadcast across polarizations.  Defaults: an 8x4 pixel beam at pa=0,
    a single unit point source at the centre of the model, and a zero residual.
    """
    if residual is None:
        residual = np.zeros((nt, nf, npol, ny, nx), dtype=dtype)
    if model is None:
        model = np.zeros((nt, nf, npol, ny, nx), dtype=dtype)
        model[:, :, :, ny // 2, nx // 2] = 1.0

    if beams is None:
        beams = {
            (t, f): (8.0 * delta, 4.0 * delta, 0.0)
            for t in range(nt)
            for f in range(nf)
        }

    beam_arr = np.full((nt, nf, npol, 3), np.nan, dtype=np.float64)
    for (t, f), (maj, mn, pa) in beams.items():
        beam_arr[t, f, :, :] = [maj, mn, pa]

    coords = {
        "time": np.arange(nt, dtype=np.float64),
        "frequency": 1.0e9 + 1.0e6 * np.arange(nf),
        "polarization": ["I", "Q", "U", "V"][:npol],
        "l": (np.arange(ny) - ny // 2) * (-delta),  # negative increment (RA-like)
        "m": (np.arange(nx) - nx // 2) * delta,
        "beam_params_label": ["major", "minor", "pa"],
    }
    dims_lm = ["time", "frequency", "polarization", "l", "m"]
    data_vars = {
        "SKY_RESIDUAL": (dims_lm, residual),
        "SKY_MODEL": (dims_lm, model),
        "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION": (
            ["time", "frequency", "polarization", "beam_params"],
            beam_arr,
        ),
    }
    xds = xr.Dataset(data_vars, coords=coords)
    xds.attrs["data_groups"] = {
        "residual": {
            "sky": "SKY_RESIDUAL",
            "beam_fit_params_point_spread_function": "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
        },
        "model": {"sky": "SKY_MODEL"},
    }
    return xds


# ---------------------------------------------------------------------------
# elliptical_gaussian_kernel
# ---------------------------------------------------------------------------


class TestEllipticalGaussianKernel:
    def test_unit_peak_at_centre(self):
        k = elliptical_gaussian_kernel(64, 64, 8.0, 4.0, 0.0, np.float64)
        assert k[32, 32] == pytest.approx(1.0)
        assert k.max() == pytest.approx(1.0)
        assert np.unravel_index(np.argmax(k), k.shape) == (32, 32)

    def test_fwhm_along_axes_pa_zero(self):
        # The fit measures pa from m (axis 1) towards l (axis 0), so pa=0 puts
        # the major axis along m (axis 1) and the minor along l (axis 0).
        major_pix, minor_pix = 8.0, 4.0
        k = elliptical_gaussian_kernel(80, 80, major_pix, minor_pix, 0.0, np.float64)
        c = 40
        # Half-power point is at +FWHM/2 from the centre along each axis.
        assert k[c, c + 4] == pytest.approx(0.5, abs=1e-6)  # along m (major, 8 px)
        assert k[c + 2, c] == pytest.approx(0.5, abs=1e-6)  # along l (minor, 4 px)

    def test_orientation_pa_rotates_major_axis(self):
        # pa = pi/2 -> major axis rotates onto l (axis 0).
        k = elliptical_gaussian_kernel(80, 80, 8.0, 4.0, np.pi / 2, np.float64)
        c = 40
        assert k[c + 4, c] == pytest.approx(0.5, abs=1e-6)  # major now along l
        assert k[c, c + 2] == pytest.approx(0.5, abs=1e-6)  # minor now along m

    def test_dtype(self):
        k = elliptical_gaussian_kernel(16, 16, 4.0, 4.0, 0.0, np.float32)
        assert k.dtype == np.float32


# ---------------------------------------------------------------------------
# restore_image
# ---------------------------------------------------------------------------


class TestRestoreImage:
    def test_point_source_restored_to_unit_peak_beam(self):
        # Unit point source at centre, zero residual -> restored == the
        # centred unit-peak clean beam.
        delta = 1.0e-3
        xds = _make_restore_xds(beams={(0, 0): (8.0 * delta, 4.0 * delta, 0.0)})
        restore_image(xds)
        restored = xds["SKY_RESTORED"].values
        expected = elliptical_gaussian_kernel(64, 64, 8.0, 4.0, 0.0, np.float32)
        for pp in range(restored.shape[2]):
            np.testing.assert_allclose(restored[0, 0, pp], expected, atol=1e-5)

    def test_additivity_restored_is_convolved_model_plus_residual(self):
        delta = 1.0e-3
        rng = np.random.default_rng(0)
        residual = rng.standard_normal((1, 1, 2, 64, 64)).astype(np.float32) * 0.01
        model = np.zeros((1, 1, 2, 64, 64), dtype=np.float32)
        model[0, 0, :, 32, 32] = 3.0  # flux-3 point source
        xds = _make_restore_xds(
            beams={(0, 0): (8.0 * delta, 4.0 * delta, 0.0)},
            residual=residual.copy(),
            model=model.copy(),
        )
        restore_image(xds)
        restored = xds["SKY_RESTORED"].values
        beam = elliptical_gaussian_kernel(64, 64, 8.0, 4.0, 0.0, np.float32)
        for pp in range(2):
            expected = 3.0 * beam + residual[0, 0, pp]
            np.testing.assert_allclose(restored[0, 0, pp], expected, atol=1e-5)
            # Peak of the convolved model is the source flux (unit-peak beam).
            assert (restored[0, 0, pp] - residual[0, 0, pp]).max() == pytest.approx(
                3.0, abs=1e-5
            )

    def test_round_trips_through_psf_gaussian_fit(self):
        # Build a clean beam, restore a unit point source (zero residual) so the
        # restored image *is* that beam, then fit it back and check the recovered
        # [major, minor, pa] match -- this validates the construction convention
        # against point_spread_function_gaussian_fit.
        from astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit import (
            point_spread_function_gaussian_fit,
        )

        delta = 1.0e-3
        major_pix, minor_pix, pa = 9.0, 5.0, 0.6
        xds = _make_restore_xds(
            npol=1,
            ny=128,
            nx=128,
            beams={(0, 0): (major_pix * delta, minor_pix * delta, pa)},
            dtype=np.float64,
            delta=delta,
        )
        restore_image(xds)
        beam_img = xds["SKY_RESTORED"].values  # the centred clean beam

        # Feed the restored beam back in as a PSF and fit it.
        psf_xds = xr.Dataset(
            {
                "POINT_SPREAD_FUNCTION": (
                    ["time", "frequency", "polarization", "l", "m"],
                    beam_img,
                )
            },
            coords={
                k: xds.coords[k]
                for k in ("time", "frequency", "polarization", "l", "m")
            },
        )
        psf_xds.attrs["data_groups"] = {
            "image": {"point_spread_function": "POINT_SPREAD_FUNCTION"}
        }
        point_spread_function_gaussian_fit(
            psf_xds,
            image_data_group_in_name="image",
            image_data_group_out_name="image",
        )
        params = psf_xds["BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"].values[0, 0, 0]
        rec_major, rec_minor, rec_pa = params
        assert rec_major == pytest.approx(major_pix * delta, rel=0.05)
        assert rec_minor == pytest.approx(minor_pix * delta, rel=0.05)
        assert rec_pa == pytest.approx(pa, abs=0.05)

    def test_returns_timing_frame(self):
        # Self-times like the other imaging processing functions: a one-row
        # frame with a non-negative T_restore (seconds).
        xds = _make_restore_xds()
        return_df = restore_image(xds)
        assert list(return_df.columns) == ["T_restore"]
        assert len(return_df) == 1
        assert float(return_df["T_restore"].iloc[0]) >= 0.0

    def test_registers_restored_data_group_and_preserves_dtype(self):
        xds = _make_restore_xds(dtype=np.float32)
        restore_image(xds)
        assert "restored" in xds.attrs["data_groups"]
        assert xds.attrs["data_groups"]["restored"]["sky"] == "SKY_RESTORED"
        # Inherited the residual group's beam-fit role.
        assert (
            xds.attrs["data_groups"]["restored"][
                "beam_fit_params_point_spread_function"
            ]
            == "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
        )
        assert xds["SKY_RESTORED"].dtype == np.float32

    def test_does_not_mutate_inputs(self):
        xds = _make_restore_xds()
        residual0 = xds["SKY_RESIDUAL"].values.copy()
        model0 = xds["SKY_MODEL"].values.copy()
        restore_image(xds)
        np.testing.assert_array_equal(xds["SKY_RESIDUAL"].values, residual0)
        np.testing.assert_array_equal(xds["SKY_MODEL"].values, model0)

    def test_consume_model_matches_default_and_drops_model(self):
        # consume_model=True must give a bit-identical restored image while
        # reusing the model cube's buffer and removing the model variable.
        delta = 1.0e-3
        rng = np.random.default_rng(3)
        residual = rng.standard_normal((1, 1, 2, 64, 64)).astype(np.float32) * 0.01
        model = np.zeros((1, 1, 2, 64, 64), dtype=np.float32)
        model[0, 0, :, 32, 32] = 3.0
        beams = {(0, 0): (8.0 * delta, 4.0 * delta, 0.3)}

        xds_default = _make_restore_xds(
            beams=beams, residual=residual.copy(), model=model.copy()
        )
        restore_image(xds_default)

        xds_consume = _make_restore_xds(
            beams=beams, residual=residual.copy(), model=model.copy()
        )
        model_buffer = xds_consume["SKY_MODEL"].values
        restore_image(xds_consume, consume_model=True)

        np.testing.assert_array_equal(
            xds_consume["SKY_RESTORED"].values, xds_default["SKY_RESTORED"].values
        )
        assert np.shares_memory(xds_consume["SKY_RESTORED"].values, model_buffer)
        assert "SKY_MODEL" not in xds_consume
        np.testing.assert_array_equal(xds_consume["SKY_RESIDUAL"].values, residual)

    def test_consume_model_dtype_mismatch_falls_back(self):
        # Model/residual dtype mismatch: the buffer cannot be reused, so the
        # restore must fall back to allocating and preserve the model.
        delta = 1.0e-3
        rng = np.random.default_rng(4)
        residual = rng.standard_normal((1, 1, 1, 32, 32)).astype(np.float32) * 0.01
        model = np.zeros((1, 1, 1, 32, 32), dtype=np.float64)
        model[0, 0, :, 16, 16] = 2.0
        beams = {(0, 0): (6.0 * delta, 3.0 * delta, 0.0)}

        xds_default = _make_restore_xds(
            npol=1,
            ny=32,
            nx=32,
            beams=beams,
            residual=residual.copy(),
            model=model.copy(),
        )
        restore_image(xds_default)

        xds_consume = _make_restore_xds(
            npol=1,
            ny=32,
            nx=32,
            beams=beams,
            residual=residual.copy(),
            model=model.copy(),
        )
        restore_image(xds_consume, consume_model=True)

        np.testing.assert_array_equal(
            xds_consume["SKY_RESTORED"].values, xds_default["SKY_RESTORED"].values
        )
        assert "SKY_MODEL" in xds_consume
        np.testing.assert_array_equal(xds_consume["SKY_MODEL"].values, model)

    def test_nan_beam_falls_back_to_residual(self):
        rng = np.random.default_rng(1)
        residual = rng.standard_normal((1, 1, 2, 32, 32)).astype(np.float32)
        model = np.zeros((1, 1, 2, 32, 32), dtype=np.float32)
        model[0, 0, :, 16, 16] = 5.0
        # Beam left as NaN (no entry in beams -> NaN row).
        xds = _make_restore_xds(
            ny=32, nx=32, beams={}, residual=residual.copy(), model=model.copy()
        )
        restore_image(xds)
        # Undefined beam -> restored == residual (model not restored).
        np.testing.assert_array_equal(xds["SKY_RESTORED"].values, residual)

    def test_empty_model_plane_gives_residual(self):
        delta = 1.0e-3
        rng = np.random.default_rng(2)
        residual = rng.standard_normal((1, 1, 1, 32, 32)).astype(np.float32)
        model = np.zeros((1, 1, 1, 32, 32), dtype=np.float32)  # nothing cleaned
        xds = _make_restore_xds(
            npol=1,
            ny=32,
            nx=32,
            beams={(0, 0): (6.0 * delta, 6.0 * delta, 0.0)},
            residual=residual.copy(),
            model=model.copy(),
        )
        restore_image(xds)
        np.testing.assert_array_equal(xds["SKY_RESTORED"].values, residual)


class TestEllipticalGaussianUvTaper:
    """The analytic uv taper is the Fourier transform of the image-plane kernel."""

    def test_matches_fft_of_kernel(self):
        from astroviper.processing_functions.imaging.imaging_conclude.restore import (
            elliptical_gaussian_uv_taper,
        )

        ny = nx = 128
        major, minor, pa = 9.0, 4.0, 0.6  # FWHM in pixels, pa in radians
        kernel = elliptical_gaussian_kernel(ny, nx, major, minor, pa, np.float64)
        kernel_ft = np.fft.fftshift(np.abs(np.fft.fft2(np.fft.ifftshift(kernel))))
        kernel_ft /= kernel_ft.max()
        # Pixel-index frequencies; the sky l axis runs opposite to the l pixel
        # index, so u = -f_l while v = +f_m.
        u = -np.fft.fftshift(np.fft.fftfreq(ny))[:, None]
        v = np.fft.fftshift(np.fft.fftfreq(nx))[None, :]
        taper = elliptical_gaussian_uv_taper(u, v, major, minor, pa)
        np.testing.assert_allclose(kernel_ft, taper, atol=1e-8)

    def test_unit_at_origin_and_even(self):
        from astroviper.processing_functions.imaging.imaging_conclude.restore import (
            elliptical_gaussian_uv_taper,
        )

        assert elliptical_gaussian_uv_taper(0.0, 0.0, 1e-5, 5e-6, 0.3) == 1.0
        u = np.array([100.0, -3000.0])
        v = np.array([-200.0, 1500.0])
        np.testing.assert_allclose(
            elliptical_gaussian_uv_taper(u, v, 1e-5, 5e-6, 0.3),
            elliptical_gaussian_uv_taper(-u, -v, 1e-5, 5e-6, 0.3),
        )


# ---------------------------------------------------------------------------
# primary beam correction in the restore pass
# ---------------------------------------------------------------------------


def _with_primary_beam(xds, primary_beam_limit=0.2):
    """Add a primary beam that falls off across the image to the residual group.

    The beam power falls linearly from 1 at the centre to 0 at the corner, so
    it crosses ``primary_beam_limit`` inside the image and varies across the
    clean beam.
    """
    ny, nx = xds["SKY_RESIDUAL"].shape[-2:]
    radius = np.hypot(
        *np.meshgrid(np.arange(ny) - ny // 2, np.arange(nx) - nx // 2, indexing="ij")
    )
    power = np.clip(1.0 - radius / (0.75 * max(ny, nx)), 0.0, None)
    shape = xds["SKY_RESIDUAL"].shape
    xds["PRIMARY_BEAM"] = xr.DataArray(
        np.broadcast_to(power, shape).astype(xds["SKY_RESIDUAL"].dtype).copy(),
        dims=xds["SKY_RESIDUAL"].dims,
    )
    xds.attrs["data_groups"]["residual"]["primary_beam"] = "PRIMARY_BEAM"
    return xds


class TestPrimaryBeamCorrectionInRestore:
    delta = 1.0e-3
    beams = {(0, 0): (8.0 * delta, 4.0 * delta, 0.3)}

    def _inputs(self, dtype=np.float32, seed=5):
        rng = np.random.default_rng(seed)
        residual = rng.standard_normal((1, 1, 2, 64, 64)).astype(dtype) * 0.01
        model = np.zeros((1, 1, 2, 64, 64), dtype=dtype)
        model[0, 0, :, 20, 44] = (
            3.0  # off centre, where the primary beam has a gradient
        )
        return residual, model

    def test_exact_for_the_model_part(self):
        # A point source of flux F: the corrected image is F x B(x - x0)
        # plus R / P, whatever the primary beam does across the clean beam.
        residual, model = self._inputs()
        xds = _with_primary_beam(
            _make_restore_xds(beams=self.beams, residual=residual, model=model)
        )
        primary_beam = xds["PRIMARY_BEAM"].values
        return_df = restore_image(xds, restoration_output="both")
        corrected = xds["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"].values
        inside = primary_beam >= 0.2
        # the true sky convolved with the beam: the restored image of the
        # model divided by the primary beam at the source, with no residual
        true_flux = model / np.where(inside, primary_beam, np.nan)
        reference_xds = _make_restore_xds(
            beams=self.beams,
            residual=np.zeros_like(residual),
            model=np.nan_to_num(true_flux).astype(model.dtype),
        )
        restore_image(reference_xds)
        reference = reference_xds["SKY_RESTORED"].values
        expected = reference + residual / primary_beam
        np.testing.assert_allclose(
            corrected[inside], expected[inside], rtol=1e-5, atol=1e-6
        )
        assert np.isnan(corrected[~inside]).all()
        assert xds.attrs["data_groups"]["restored"]["sky_primary_beam_corrected"] == (
            "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"
        )
        assert list(return_df.columns) == ["T_restore", "T_correct_sky_by_primary_beam"]
        # the restored image itself is unchanged by the correction
        plain_xds = _make_restore_xds(beams=self.beams, residual=residual, model=model)
        restore_image(plain_xds)
        plain = plain_xds["SKY_RESTORED"].values
        np.testing.assert_array_equal(xds["SKY_RESTORED"].values, plain)

    def test_differs_from_dividing_the_restored_image_beside_a_source(self):
        # Dividing the restored image (the CASA convention) carries the
        # gradient of the primary beam across the clean beam; the two agree
        # at the source pixel only.
        residual, model = self._inputs()
        residual[...] = 0.0
        xds = _with_primary_beam(
            _make_restore_xds(beams=self.beams, residual=residual, model=model)
        )
        primary_beam = xds["PRIMARY_BEAM"].values
        restore_image(xds, restoration_output="both")
        corrected = xds["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"].values
        divided = xds["SKY_RESTORED"].values / primary_beam
        np.testing.assert_allclose(
            corrected[0, 0, 0, 20, 44], divided[0, 0, 0, 20, 44], rtol=1e-6
        )
        assert not np.allclose(
            corrected[0, 0, 0, 16:25, 40:49], divided[0, 0, 0, 16:25, 40:49], rtol=1e-3
        )

    def test_consume_model_gives_the_same_corrected_image(self):
        residual, model = self._inputs()
        reference = _with_primary_beam(
            _make_restore_xds(
                beams=self.beams, residual=residual.copy(), model=model.copy()
            )
        )
        restore_image(reference, restoration_output="both")
        consumed = _with_primary_beam(
            _make_restore_xds(
                beams=self.beams, residual=residual.copy(), model=model.copy()
            )
        )
        restore_image(consumed, consume_model=True, restoration_output="both")
        np.testing.assert_array_equal(
            consumed["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"].values,
            reference["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"].values,
        )
        assert "SKY_MODEL" not in consumed

    def test_corrected_only_core_matches_cube_primary_beam_output(self):
        """Selecting only the corrected core output preserves cube numerics."""
        residual, model = self._inputs()
        xds = _with_primary_beam(
            _make_restore_xds(beams=self.beams, residual=residual, model=model)
        )
        restore_image(xds, restoration_output="both")

        products, _ = restore_image_arrays(
            residual,
            model,
            xds.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values,
            self.delta,
            primary_beam=xds.PRIMARY_BEAM.values,
            primary_beam_limit=0.2,
            output="primary_beam_corrected",
        )

        assert set(products) == {"primary_beam_corrected"}
        np.testing.assert_array_equal(
            products["primary_beam_corrected"],
            xds.SKY_RESTORED_PRIMARY_BEAM_CORRECTED.values,
        )

    def test_zero_limit_excludes_zero_and_nonfinite_primary_beam_pixels(self):
        """A zero cutoff cannot feed zero-beam NaNs through the model FFT."""
        residual, model = self._inputs()
        xds = _with_primary_beam(
            _make_restore_xds(beams=self.beams, residual=residual, model=model)
        )
        primary_beam = xds.PRIMARY_BEAM.values
        primary_beam[..., 0, 0] = np.nan

        restore_image(
            xds,
            restoration_output="both",
            primary_beam_limit=0.0,
        )
        corrected = xds.SKY_RESTORED_PRIMARY_BEAM_CORRECTED.values
        supported = np.isfinite(primary_beam) & (primary_beam > 0.0)

        assert np.isfinite(corrected[supported]).all()
        assert np.isnan(corrected[~supported]).all()

    def test_limit_dtype_and_missing_beam(self):
        residual, model = self._inputs(dtype=np.float64)
        xds = _with_primary_beam(
            _make_restore_xds(
                beams=self.beams, residual=residual, model=model, dtype=np.float64
            )
        )
        restore_image(xds, restoration_output="both", primary_beam_limit=0.6)
        corrected = xds["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"]
        assert corrected.dtype == np.float64
        assert np.isnan(corrected.values[xds["PRIMARY_BEAM"].values < 0.6]).all()
        # no clean beam: the model is not restored and not convolved
        residual, model = self._inputs()
        xds = _with_primary_beam(
            _make_restore_xds(
                beams={(0, 0): (np.nan, np.nan, 0.0)}, residual=residual, model=model
            )
        )
        restore_image(xds, restoration_output="both")
        primary_beam = xds["PRIMARY_BEAM"].values
        inside = primary_beam >= 0.2
        expected = (model + residual) / primary_beam
        np.testing.assert_allclose(
            xds["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"].values[inside],
            expected[inside],
            rtol=1e-6,
        )

    def test_needs_the_primary_beam(self):
        residual, model = self._inputs()
        xds = _make_restore_xds(beams=self.beams, residual=residual, model=model)
        with pytest.raises(KeyError, match="primary_beam"):
            restore_image(xds, restoration_output="both")


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "shape",
    [
        (64, 64),
        (63, 50),
        (50, 63),
        (500, 480),
        (127, 131),  # primes: Bluestein plans on both axes
        (1009, 1013),
        (6000, 1),
    ],
)
def test_inverse_rfft2_is_irfft2_bit_for_bit(shape, dtype, workers):
    """restore_image's two-step inverse real FFT (no hidden copy of the half
    spectrum) gives exactly scipy.fft.irfft2's result, for even, odd and prime
    sizes, both image dtypes and more than one worker."""
    import scipy.fft

    rng = np.random.default_rng(sum(shape))
    plane = rng.standard_normal(shape).astype(dtype)
    beam = np.exp(-rng.uniform(0.0, 3.0, size=(shape[0], shape[1] // 2 + 1)))
    spectrum = scipy.fft.rfft2(plane)
    spectrum *= beam.astype(dtype)
    expected = scipy.fft.irfft2(spectrum, s=shape, workers=workers)
    result = _inverse_rfft2(spectrum.copy(), shape, workers, "scipy")
    assert result.dtype == expected.dtype == dtype
    assert result.shape == expected.shape == shape
    assert result.tobytes() == expected.tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("library", ["numpy", "scipy"])
def test_the_rows_in_parts_give_the_bits_of_whole_planes(library, dtype, monkeypatch):
    """The clean beam and the convolution with it, on the grid of the image and on a larger
    one, against the transforms of whole planes."""
    import scipy.fft

    of_planes = {"numpy": np.fft, "scipy": scipy.fft}[library]
    monkeypatch.setattr(restore_module, "_SMALL_PLANE", 0)
    monkeypatch.setattr(restore_module, "_PIXELS_AT_ONCE", 1)  # 64 rows at a time
    shape, beam = (331, 210), (7.0, 4.5, 0.6)
    plane = np.random.default_rng(8).standard_normal(shape).astype(dtype)
    for grid in (shape, (352, 216)):
        beam_plane = elliptical_gaussian_kernel(*grid, *beam, dtype)
        expected = of_planes.rfft2(np.fft.ifftshift(beam_plane))
        kernel_ft = clean_beam_kernel_ft(beam, *grid, 1.0, dtype, 1, library)
        assert kernel_ft.tobytes() == expected.tobytes()

        padded = np.zeros(grid, dtype)
        padded[: shape[0], : shape[1]] = plane
        spectrum = of_planes.rfft2(padded) * kernel_ft
        expected = of_planes.irfft2(spectrum, s=grid)[: shape[0], : shape[1]]
        result = convolve_with_clean_beam(plane, kernel_ft, 1, library)
        if library == "scipy":
            np.testing.assert_array_equal(result, expected)
        else:  # numpy scales both steps of its inverse transform
            np.testing.assert_allclose(result, expected, rtol=0, atol=1e-5)
        in_place = plane.copy()
        assert (
            convolve_with_clean_beam(in_place, kernel_ft, 1, library, out=in_place)
            is in_place
        )
        np.testing.assert_array_equal(in_place, result)


def test_a_restoration_needs_two_half_spectra_beside_its_images(monkeypatch):
    """That of the clean beam and that of the image, each as large as a plane of the grid.
    The plane of the clean beam, the image with zeros beyond its edges and the convolution
    exist only in parts."""
    monkeypatch.setattr(restore_module, "_PIXELS_AT_ONCE", 1)  # 64 rows at a time
    shape, beam = (1500, 1600), (6.0, 4.0, 0.3)
    rng = np.random.default_rng(3)
    images = rng.standard_normal((2, 1, 1, 1, *shape)).astype(np.float32)
    primary_beam = np.linspace(0.05, 1.0, shape[1], dtype=np.float32)
    primary_beam = np.broadcast_to(primary_beam, images[0].shape)
    beams = np.broadcast_to(beam, (1, 1, 1, 3))
    grid = clean_beam_grid(beam, shape, 1.0, images[1])
    assert grid > shape
    tracemalloc.start()
    products, _ = restore_image_arrays(
        *images, beams, 1.0, primary_beam=primary_beam, output="both"
    )
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    of_images = sum(image.nbytes for image in products.values())
    assert len(products) == 2
    assert peak - of_images < 2.25 * grid[0] * grid[1] * 4


@pytest.mark.parametrize("output", ["apparent", "primary_beam_corrected", "both"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("consume_model", [False, True])
@pytest.mark.parametrize("restoring_beam", [None, [10.0e-3, 6.0e-3, 0.0]])
def test_cube_restoration_selector_matches_both_products(
    output, dtype, consume_model, restoring_beam
):
    image = _make_restore_xds(ny=16, nx=16)
    image["SKY_MODEL"][:] = 0
    image["SKY_MODEL"].values[..., 8, 8] = 2
    image["SKY_RESIDUAL"][:] = 0.1
    image = image.astype(dtype)
    image["PRIMARY_BEAM"] = xr.full_like(image.SKY_RESIDUAL, 0.5)
    image.PRIMARY_BEAM.values[..., 0, :] = 0
    image.attrs["data_groups"]["residual"]["primary_beam"] = "PRIMARY_BEAM"
    reference = image.copy(deep=True)
    restore_image(reference, restoration_output="both", restoring_beam=restoring_beam)
    model = image.SKY_MODEL.copy(deep=True)
    restore_image(
        image,
        restoration_output=output,
        consume_model=consume_model,
        restoring_beam=restoring_beam,
    )
    apparent = output in ("apparent", "both")
    corrected = output in ("primary_beam_corrected", "both")
    assert ("SKY_RESTORED" in image) == apparent
    assert ("SKY_RESTORED_PRIMARY_BEAM_CORRECTED" in image) == corrected
    for name in ("SKY_RESTORED", "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"):
        if name in image:
            if restoring_beam is not None and output == "apparent":
                # One inverse transform of both terms; "both" has one per term.
                atol = 10 * np.finfo(dtype).eps * float(np.abs(reference[name]).max())
                np.testing.assert_allclose(
                    image[name], reference[name], rtol=0, atol=atol
                )
            else:
                np.testing.assert_array_equal(image[name], reference[name])
            assert image[name].dtype == dtype
    assert image.attrs["data_groups"]["restored"]["sky"] == (
        "SKY_RESTORED" if apparent else "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"
    )
    if not apparent or not consume_model:
        xr.testing.assert_identical(image.SKY_MODEL, model)


@pytest.mark.parametrize("output", [True, False, "unknown", None])
def test_cube_restoration_rejects_invalid_selector_before_product_access(output):
    with pytest.raises(ValueError, match="restoration_output"):
        restore_image(None, restoration_output=output)


# ---------------------------------------------------------------------------
# restoring_beam: every plane restored to one target beam
# ---------------------------------------------------------------------------

DELTA = 1.0e-3
PSF_PIXELS = (8.0, 4.0, 0.3)
TARGET_PIXELS = (10.0, 6.0, 0.7)
TARGET = [TARGET_PIXELS[0] * DELTA, TARGET_PIXELS[1] * DELTA, TARGET_PIXELS[2]]
OUTPUTS = ["apparent", "primary_beam_corrected", "both"]


def _radians(beam_pixels):
    return (beam_pixels[0] * DELTA, beam_pixels[1] * DELTA, beam_pixels[2])


def _target_inputs(dtype, nf=1, beams=None, seed=11, shape=(64, 64)):
    """Two polarizations of noise, off-centre point sources and a primary beam
    that crosses its cutoff; every plane has the PSF beam ``PSF_PIXELS``."""
    rng = np.random.default_rng(seed)
    residual = (0.01 * rng.standard_normal((1, nf, 2, *shape))).astype(dtype)
    model = np.zeros((1, nf, 2, *shape), dtype=dtype)
    model[0, :, :, 20, 43] = 3.0
    model[0, :, 1, 40, 25] = -1.5
    if beams is None:
        beams = {(0, f): _radians(PSF_PIXELS) for f in range(nf)}
    return _with_primary_beam(
        _make_restore_xds(
            nf=nf,
            ny=shape[0],
            nx=shape[1],
            beams=beams,
            residual=residual,
            model=model,
            dtype=dtype,
        )
    )


def _pixel_size(xds):
    """The pixel size ``restore_image`` takes from the ``l`` coordinate."""
    return abs(float(xds.l.values[1] - xds.l.values[0]))


def _covariance_pixels(major, minor, pa):
    """Covariance (pixels^2) of a beam in pixels; the major axis lies along
    ``(sin pa, -cos pa)`` in ``(l index, m index)``."""
    sigma = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    e = np.array([np.sin(pa), -np.cos(pa)])
    f = np.array([np.cos(pa), np.sin(pa)])
    return (major * sigma) ** 2 * np.outer(e, e) + (minor * sigma) ** 2 * np.outer(f, f)


def _correcting_transform(ny, nx, psf, target):
    """H on the ``rfft2`` grid in float64, from beams in pixels."""
    d = _covariance_pixels(*target) - _covariance_pixels(*psf)
    f0 = np.fft.fftfreq(ny)[:, None]
    f1 = np.fft.rfftfreq(nx)[None, :]
    q = d[0, 0] * f0**2 + 2.0 * d[0, 1] * f0 * f1 + d[1, 1] * f1**2
    ratio = (target[0] * target[1]) / (psf[0] * psf[1])
    return ratio * np.exp(-2.0 * np.pi**2 * q)


def _divided(plane, primary_beam_plane, outside, dtype=np.float64):
    """``plane / P`` where the primary beam is not below the 0.2 cutoff,
    ``outside`` elsewhere, at ``dtype``."""
    return np.divide(
        plane,
        primary_beam_plane,
        out=np.full(plane.shape, outside, dtype=dtype),
        where=primary_beam_plane >= 0.2,
    )


def _restored(xds, output, consume_model, restoring_beam):
    restore_image(
        xds,
        restoration_output=output,
        consume_model=consume_model,
        restoring_beam=restoring_beam,
    )
    return {
        name: xds[name].values
        for name in ("SKY_RESTORED", "SKY_RESTORED_PRIMARY_BEAM_CORRECTED")
        if name in xds
    }


@pytest.mark.parametrize("output", OUTPUTS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("consume_model", [False, True])
def test_none_restores_each_plane_with_its_own_beam(output, dtype, consume_model):
    """``restoring_beam=None`` is today's per-plane restore, bit for bit."""
    beams = {(0, 0): _radians(PSF_PIXELS), (0, 1): (6.0e-3, 5.0e-3, 1.2)}
    xds = _target_inputs(dtype, nf=2, beams=beams)
    residual = xds.SKY_RESIDUAL.values.copy()
    model = xds.SKY_MODEL.values.copy()
    primary_beam = xds.PRIMARY_BEAM.values.copy()
    pixel_size = _pixel_size(xds)
    restored = _restored(xds, output, consume_model, None)
    for f, q in np.ndindex(2, 2):
        kernel_ft = clean_beam_kernel_ft(beams[(0, f)], 64, 64, pixel_size, dtype, 1)
        if output != "primary_beam_corrected":
            expected = convolve_with_clean_beam(model[0, f, q], kernel_ft, 1)
            expected += residual[0, f, q]
            np.testing.assert_array_equal(restored["SKY_RESTORED"][0, f, q], expected)
        if output != "apparent":
            expected = primary_beam_corrected_plane(
                primary_beam[0, f, q],
                0.2,
                model[0, f, q],
                residual[0, f, q],
                kernel_ft=kernel_ft,
            )
            np.testing.assert_array_equal(
                restored["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"][0, f, q], expected
            )


@pytest.mark.parametrize("output", OUTPUTS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("consume_model", [False, True])
def test_target_equal_to_the_psf_beam_gives_the_none_result(
    output, dtype, consume_model
):
    reference = _restored(_target_inputs(dtype, nf=2), output, consume_model, None)
    xds = _target_inputs(dtype, nf=2)
    residual = xds.SKY_RESIDUAL.copy(deep=True)
    restored = _restored(xds, output, consume_model, list(_radians(PSF_PIXELS)))
    assert restored.keys() == reference.keys()
    for name, value in restored.items():
        np.testing.assert_array_equal(value, reference[name])
    xr.testing.assert_identical(xds.SKY_RESIDUAL, residual)


@pytest.mark.parametrize("output", OUTPUTS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("consume_model", [False, True])
@pytest.mark.parametrize("nan_pixel", [False, True])
@pytest.mark.parametrize("shape", [(64, 64), (64, 75)])
def test_target_restore_matches_the_float64_construction(
    output, dtype, consume_model, nan_pixel, shape
):
    """The model convolved with the sampled target beam plus the residual
    multiplied by H. The corrected plane is ``(M / P) * B_T + (R_0 / P) * K``:
    the residual, like the model, is divided by the primary beam before it is
    convolved, with ``R_0`` zero outside the cutoff and at a NaN residual
    pixel, where the planes are NaN. CASA's order for the residual,
    ``(R_0 * K) / P``, is off by more than 100 times the tolerance."""
    xds = _target_inputs(dtype, shape=shape)
    if nan_pixel:
        xds.SKY_RESIDUAL.values[0, 0, 0, 10, 50] = np.nan
    residual = xds.SKY_RESIDUAL.values.astype(np.float64)
    model = xds.SKY_MODEL.values.astype(np.float64)
    primary_beam = xds.PRIMARY_BEAM.values.astype(np.float64)
    restored = _restored(xds, output, consume_model, TARGET)
    kernel_ft = clean_beam_kernel_ft(TARGET, *shape, _pixel_size(xds), np.float64, 1)
    transform = _correcting_transform(*shape, PSF_PIXELS, TARGET_PIXELS)
    tolerance = 1e-6 if dtype == np.float32 else 1e-12

    def convolved(plane, spectrum):
        return np.fft.irfft2(np.fft.rfft2(plane) * spectrum, s=shape)

    for q in range(2):
        finite = np.isfinite(residual[0, 0, q])
        residual_zero = np.where(finite, residual[0, 0, q], 0.0)
        primary_beam_plane = primary_beam[0, 0, q]
        model_part = convolved(
            _divided(model[0, 0, q], primary_beam_plane, 0.0), kernel_ft
        )
        expected = {
            "SKY_RESTORED": np.where(
                finite,
                convolved(model[0, 0, q], kernel_ft)
                + convolved(residual_zero, transform),
                np.nan,
            ),
            "SKY_RESTORED_PRIMARY_BEAM_CORRECTED": np.where(
                (primary_beam_plane >= 0.2) & finite,
                model_part
                + convolved(
                    _divided(residual_zero, primary_beam_plane, 0.0), transform
                ),
                np.nan,
            ),
        }
        for name, value in restored.items():
            assert value.dtype == dtype
            np.testing.assert_array_equal(
                np.isnan(value[0, 0, q]), np.isnan(expected[name])
            )
            error = np.nanmax(np.abs(value[0, 0, q] - expected[name]))
            assert error <= tolerance * np.nanmax(np.abs(expected[name]))
        corrected = expected["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"]
        casa_order = model_part + _divided(
            convolved(residual_zero, transform), primary_beam_plane, 0.0
        )
        assert np.nanmax(np.abs(casa_order - corrected)) > 100 * tolerance * np.nanmax(
            np.abs(corrected)
        )


@pytest.mark.parametrize("output", OUTPUTS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("restoring_beam", [None, TARGET])
def test_the_beam_of_a_source_at_an_edge_stays_there(output, dtype, restoring_beam):
    """A source in the middle of the first channel, and in the second one sources in a
    corner and beside an edge: each image is the sum of their Gaussians, and nothing comes
    back at the opposite edges."""
    beam = PSF_PIXELS if restoring_beam is None else TARGET_PIXELS
    xds = _target_inputs(dtype, nf=2, shape=(48, 63))
    xds.SKY_RESIDUAL.values[...] = 0
    xds.SKY_MODEL.values[...] = 0
    xds.PRIMARY_BEAM.values[...] = 0.5
    gaussian = elliptical_gaussian_kernel(96, 126, *beam, np.float64)
    expected = np.zeros((2, 48, 63))
    for channel, i_l, i_m, flux in (
        (0, 24, 31, 2.0),
        (1, 1, 62, 3.0),
        (1, 30, 0, -1.5),
    ):
        xds.SKY_MODEL.values[:, channel, :, i_l, i_m] = flux
        expected[channel] += flux * gaussian[48 - i_l : 96 - i_l, 63 - i_m : 126 - i_m]
    restored = _restored(xds, output, False, restoring_beam)
    for name, image in restored.items():
        truth = expected if name == "SKY_RESTORED" else expected / 0.5
        error = np.abs(image[0, :, 1] - truth).max()
        assert error < 5e-7 * np.abs(truth).max()


@pytest.mark.parametrize(
    ("beam", "inner"),
    [((10.0, 10.0, 0.0), (24, 24)), ((10.0, 3.0, 0.0), (7, 24))],
    ids=["round", "along m"],
)
def test_the_grid_is_larger_only_for_a_source_near_an_edge(beam, inner):
    """A beam has 1e-7 of its peak 2.4 FWHM from its centre. A source with so many pixels
    between it and the edges leaves the image on its own grid."""
    shape = np.array([64, 70])
    first, last = np.array(inner), shape - 1 - inner
    for pixel in (first, last):
        model = np.zeros((2, *shape))
        model[1, *pixel] = 1.0
        assert clean_beam_grid(beam, shape, 1.0, model) == (64, 70)
    room = clean_beam_grid(beam, shape, 1.0)
    assert (np.array(room) >= shape + inner).all()
    for pixel, step in ((first, -1), (last, 1)):
        for axis in (0, 1):
            nearer = pixel.copy()
            nearer[axis] += step
            model = np.zeros((2, *shape))
            model[1, *nearer] = 1.0
            assert clean_beam_grid(beam, shape, 1.0, model) == room


def test_correcting_transform_takes_the_psf_beam_to_the_target():
    """A sky made with the sampled PSF beam, times H, is the sky made with the
    sampled target beam; the opposite sign of the cross term is not. 288 rows
    span two row blocks, and the odd number of columns needs ``nx``."""
    ny, nx = 288, 95
    psf, target = (10.0, 6.0, 0.4), (14.0, 9.0, 0.9)
    sky = np.zeros((ny, nx))
    sky[100, 40], sky[200, 61], sky[31, 18] = 1.0, -0.5, 2.0

    def made_with(beam):
        kernel = elliptical_gaussian_kernel(ny, nx, *beam, np.float64)
        return np.fft.irfft2(
            np.fft.rfft2(sky) * np.fft.rfft2(np.fft.ifftshift(kernel)), s=(ny, nx)
        )

    residual, expected = made_with(psf), made_with(target)
    got = restore_image_arrays(
        residual[None, None, None],
        np.zeros((1, 1, 1, ny, nx)),
        np.array(psf)[None, None, None],
        1.0,
        restoring_beam=target,
    )[0]["apparent"][0, 0, 0]
    assert np.abs(got - expected).max() <= 1e-12 * np.abs(expected).max()

    flipped = (_covariance_pixels(*target) - _covariance_pixels(*psf)) * [
        [1.0, -1.0],
        [-1.0, 1.0],
    ]
    spectrum = np.fft.rfft2(residual)
    _multiply_by_correcting_transform(
        spectrum, flipped, (target[0] * target[1]) / (psf[0] * psf[1]), nx
    )
    wrong = np.fft.irfft2(spectrum, s=(ny, nx))
    assert np.abs(wrong - expected).max() > 1e-2 * np.abs(expected).max()


@pytest.mark.parametrize("larger", [1.01, 1.3, 2.5])
def test_peaks_at_a_restoring_beam(larger):
    """Of two point spread functions with a wide foot. With the covariances ``S`` of a Gaussian
    and ``D`` of the correcting one the convolution leaves ``sqrt(det S / det(S + D))`` of its
    peak."""
    beam, target = (6.0, 4.5, 0.4), (6.0 * larger, 4.5 * larger, 0.4)
    functions = (
        ((0.8, (5.0, 3.6, 0.9)), (0.2, (30.0, 21.0, -0.5))),
        ((0.7, (8.0, 5.0, 0.2)), (0.3, (60.0, 40.0, 1.2))),
    )
    images = xr.DataArray(
        [
            sum(
                part * elliptical_gaussian_kernel(301, 280, *gaussian, np.float32)
                for part, gaussian in function
            )
            for function in functions
        ],
        dims=("psf_taylor_order", "l", "m"),
    )
    correcting = _covariance_pixels(*target) - _covariance_pixels(*beam)
    expected = np.zeros((2, 2))
    for index in np.ndindex(expected.shape):
        # The noise is convolved with the correcting Gaussian from both sides.
        n_times = index[0] + 1
        for part, gaussian in functions[index[1]]:
            covariance = _covariance_pixels(*gaussian)
            wider = covariance + n_times * correcting
            ratio = np.linalg.det(covariance) / np.linalg.det(wider)
            expected[index] += larger ** (2 * n_times) * part * np.sqrt(ratio)
    found = peaks_at_restoring_beam(images, beam, target, 1.0)
    np.testing.assert_allclose(found, expected, atol=1e-4)
    assert peaks_at_restoring_beam(images, beam, beam, 1.0) is None


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_correcting_transform_makes_no_subnormal_values(dtype):
    """A correcting Gaussian of 40 x 30 px takes H down to exp(-1e4) at the
    highest frequencies, below the smallest normal number of either dtype."""
    covariance = _covariance_pixels(40.0, 30.0, 0.3)
    spectrum = np.ones((256, 129), dtype=dtype)
    _multiply_by_correcting_transform(spectrum, covariance, 1.5, 256)
    magnitude = np.abs(spectrum)
    tiny = np.finfo(dtype).tiny
    assert not ((magnitude > 0) & (magnitude < tiny / np.finfo(dtype).eps ** 2)).any()
    assert magnitude[0, 0] == np.float32(1.5) and (magnitude == 0).any()


@pytest.mark.parametrize("output", ["apparent", "both"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_point_source_in_the_residual_keeps_its_peak(output, dtype):
    """CASA Memo 10, Fig. 2: with the target axes doubled a point source left
    in the residual keeps its peak (Jy per target beam), not 0.25. The
    primary beam is 1 across the source, which the corrected plane divides
    before the convolution."""
    residual = elliptical_gaussian_kernel(64, 64, *PSF_PIXELS, dtype)
    xds = _with_primary_beam(
        _make_restore_xds(
            npol=1,
            beams={(0, 0): _radians(PSF_PIXELS)},
            residual=residual[None, None, None].copy(),
            model=np.zeros((1, 1, 1, 64, 64), dtype=dtype),
            dtype=dtype,
        )
    )
    xds.PRIMARY_BEAM.values[...] = 1.0
    doubled = [2 * PSF_PIXELS[0] * DELTA, 2 * PSF_PIXELS[1] * DELTA, PSF_PIXELS[2]]
    restored = _restored(xds, output, False, doubled)
    apparent = restored["SKY_RESTORED"]
    assert np.unravel_index(np.argmax(apparent), apparent.shape) == (0, 0, 0, 32, 32)
    for value in restored.values():
        assert value[0, 0, 0, 32, 32] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("output", OUTPUTS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("consume_model", [False, True])
def test_a_nan_residual_pixel_is_the_only_nonfinite_pixel(output, dtype, consume_model):
    xds = _target_inputs(dtype)
    xds.SKY_RESIDUAL.values[0, 0, 0, 10, 50] = np.nan
    inside = xds.PRIMARY_BEAM.values >= 0.2
    restored = _restored(xds, output, consume_model, TARGET)
    expected = np.zeros(inside.shape, dtype=bool)
    expected[0, 0, 0, 10, 50] = True
    for name, value in restored.items():
        if name == "SKY_RESTORED":
            np.testing.assert_array_equal(~np.isfinite(value), expected)
        else:
            np.testing.assert_array_equal(~np.isfinite(value) & inside, expected)
            assert np.isnan(value[~inside]).all()


@pytest.mark.parametrize("output", ["primary_beam_corrected", "both"])
def test_an_overflowing_quotient_is_the_only_nonfinite_pixel(output):
    """At ``primary_beam_limit=0`` (with a target it passes only with
    ``input_checked=True``) a residual of 10 over a primary beam of 1e-38
    overflows ``R / P`` in single precision. That pixel is left out of the
    transform and NaN, as a non-finite residual pixel; the rest of the
    corrected plane stays finite."""
    xds = _target_inputs(np.float32)
    xds.PRIMARY_BEAM.values[0, 0, 0, 30, 30] = 1e-38
    xds.SKY_RESIDUAL.values[0, 0, 0, 30, 30] = 10.0
    expected = ~(xds.PRIMARY_BEAM.values > 0)
    expected[0, 0, 0, 30, 30] = True
    with np.errstate(over="ignore"):
        restore_image(
            xds,
            restoration_output=output,
            restoring_beam=TARGET,
            primary_beam_limit=0.0,
            input_checked=True,
        )
    corrected = xds.SKY_RESTORED_PRIMARY_BEAM_CORRECTED.values
    np.testing.assert_array_equal(np.isnan(corrected), expected)
    assert np.isfinite(corrected[~expected]).all()


@pytest.mark.parametrize("fft_backend", ["numpy", "scipy", "pyfftw"])
@pytest.mark.parametrize("output", ["primary_beam_corrected", "both"])
def test_corrected_restore_to_a_target_keeps_one_spectrum_besides_the_beam(
    output, fft_backend, monkeypatch
):
    """Each term of the corrected plane, and of the apparent plane made with
    it, has its own inverse transform: as without a target, at most the clean
    beam's transform and one more spectrum are live. One inverse transform of
    both terms kept a third spectrum, which took one plane more physical
    memory than without a target on macOS."""
    import weakref

    live, counts = [], []
    half_spectrum = restore_module._half_spectrum

    def counted(*args):
        spectrum = half_spectrum(*args)
        live.append(weakref.ref(spectrum))
        counts.append(sum(ref() is not None for ref in live))
        return spectrum

    monkeypatch.setattr(restore_module, "_half_spectrum", counted)
    for restoring_beam in (None, TARGET):
        live.clear()
        counts.clear()
        restore_image(
            _target_inputs(np.float32),
            restoration_output=output,
            restoring_beam=restoring_beam,
            fft_backend=fft_backend,
        )
        assert max(counts) == 2


@pytest.mark.parametrize("output", OUTPUTS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("consume_model", [False, True])
def test_planes_not_contained_or_without_a_fit_keep_their_residual(
    output, dtype, consume_model, monkeypatch
):
    """Their model is restored with the target and their residual added as it
    is; one warning names them, with the growth factor."""
    import toolviper.utils.logger as logger

    messages = []
    monkeypatch.setattr(logger, "warning", messages.append)
    beams = {
        (0, 0): _radians(PSF_PIXELS),
        (0, 1): _radians((12.0, 4.0, TARGET_PIXELS[2])),
        (0, 2): (np.nan, np.nan, np.nan),
    }
    xds = _target_inputs(dtype, nf=3, beams=beams)
    residual = xds.SKY_RESIDUAL.values.copy()
    model = xds.SKY_MODEL.values.copy()
    primary_beam = xds.PRIMARY_BEAM.values.copy()
    restored = _restored(xds, output, consume_model, TARGET)
    kernel_ft = clean_beam_kernel_ft(TARGET, 64, 64, _pixel_size(xds), dtype, 1)
    for f, q in np.ndindex(3, 2):
        if f == 0:
            continue
        if output != "primary_beam_corrected":
            expected = convolve_with_clean_beam(model[0, f, q], kernel_ft, 1)
            expected += residual[0, f, q]
            np.testing.assert_array_equal(restored["SKY_RESTORED"][0, f, q], expected)
        if output != "apparent":
            expected = primary_beam_corrected_plane(
                primary_beam[0, f, q],
                0.2,
                model[0, f, q],
                residual[0, f, q],
                kernel_ft=kernel_ft,
            )
            np.testing.assert_array_equal(
                restored["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"][0, f, q], expected
            )
    frequency = xds.frequency.values.tolist()
    assert len(messages) == 1
    assert "(time index, frequency in Hz)" in messages[0]
    assert f"[((0, {frequency[1]}), 1.2" in messages[0]
    assert f"Without a PSF fit: [(0, {frequency[2]})]" in messages[0]


@pytest.mark.parametrize("output", OUTPUTS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_target_equal_within_the_tolerance_scales_the_residual(
    output, dtype, monkeypatch
):
    """D is zero after clipping: H is the area ratio, applied without a
    transform, to the residual and to the residual divided by the primary
    beam."""
    import astroviper.processing_functions.imaging.imaging_conclude.restore as restore

    def no_transform(*args):
        raise ValueError("the correcting transform was evaluated")

    monkeypatch.setattr(restore, "_multiply_by_correcting_transform", no_transform)
    major, minor, pa = _radians(PSF_PIXELS)
    target = [major * (1 - 1e-9), minor * (1 - 1e-9), pa]
    xds = _target_inputs(dtype)
    residual = xds.SKY_RESIDUAL.values.copy()
    model = xds.SKY_MODEL.values.copy()
    primary_beam = xds.PRIMARY_BEAM.values.copy()
    restored = _restored(xds, output, False, target)
    kernel_ft = clean_beam_kernel_ft(target, 64, 64, _pixel_size(xds), dtype, 1)
    ratio = dtype((target[0] * target[1]) / (major * minor))
    for q in range(2):
        if output != "apparent":
            primary_beam_plane = primary_beam[0, 0, q]
            expected = convolve_with_clean_beam(
                _divided(model[0, 0, q], primary_beam_plane, 0, dtype), kernel_ft, 1
            )
            expected += (
                _divided(residual[0, 0, q], primary_beam_plane, np.nan, dtype) * ratio
            )
            np.testing.assert_array_equal(
                restored["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"][0, 0, q], expected
            )
            assert np.isfinite(expected[primary_beam_plane >= 0.2]).all()
        if output != "primary_beam_corrected":
            expected = convolve_with_clean_beam(model[0, 0, q], kernel_ft, 1)
            expected += residual[0, 0, q] * ratio
            np.testing.assert_array_equal(restored["SKY_RESTORED"][0, 0, q], expected)


def test_restored_beam_variable_holds_the_target_in_every_plane():
    beams = {
        (0, 0): _radians(PSF_PIXELS),
        (0, 1): (0.0, 0.0, 0.0),  # a flagged channel
        (0, 2): (np.nan, np.nan, np.nan),  # a failed fit
    }
    xds = _target_inputs(np.float32, nf=3, beams=beams)
    residual = xds.SKY_RESIDUAL.copy(deep=True)
    restore_image(xds, restoration_output="both", restoring_beam=TARGET)
    restored_beam = xds.BEAM_FIT_PARAMS_SKY_RESTORED
    psf_beam = xds.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION
    assert restored_beam.dtype == np.float64
    # Labelled as xradio's BeamFitParamsArray, whose writers require it.
    assert restored_beam.dims == (*psf_beam.dims[:-1], "beam_params_label")
    assert restored_beam.beam_params_label.values.tolist() == ["major", "minor", "pa"]
    xr.testing.assert_identical(restored_beam.frequency, psf_beam.frequency)
    np.testing.assert_array_equal(
        restored_beam.values, np.broadcast_to(TARGET, psf_beam.shape)
    )
    assert restored_beam.attrs == {"type": "beam_fit_params_sky", "units": "rad"}
    restored_group = xds.attrs["data_groups"]["restored"]
    assert restored_group["beam_fit_params_sky"] == "BEAM_FIT_PARAMS_SKY_RESTORED"
    assert "restoring beam" in restored_group["description"]
    xr.testing.assert_identical(xds.SKY_RESIDUAL, residual)


@pytest.mark.parametrize("beam_polarization_index", [0, 1])
def test_without_a_target_the_restored_beam_holds_the_beams_the_restore_applied(
    beam_polarization_index,
):
    """The PSF beam of ``beam_polarization_index`` in every polarization, as
    the restore applies it. The planes without a fit, the zeros of a flagged
    channel and the NaN of a failed fit, hold the first beam of largest area,
    channel 3's, as tclean labels them: not the first fit's, not a
    neighbour's, not the later one of the same area."""
    pixels = [
        (8.0, 4.0, 0.3),
        (0.0, 0.0, 0.0),  # a flagged channel
        (7.0, 5.0, 0.1),
        (10.0, 4.5, 0.2),  # the largest area
        (8.0, 5.0, 1.0),
        (np.nan, np.nan, np.nan),  # a failed fit
        (10.0, 4.5, -0.4),  # the same area, later
    ]
    beams = {(0, f): _radians(beam) for f, beam in enumerate(pixels)}
    xds = _target_inputs(np.float32, nf=len(pixels), beams=beams)
    psf = xds.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION
    psf[:, :, 1, :2] *= 1.25  # another beam in polarization 1
    applied = psf.values[:, :, beam_polarization_index].copy()
    restore_image(
        xds,
        restoration_output="both",
        beam_polarization_index=beam_polarization_index,
    )
    applied[0, [1, 5]] = applied[0, 3]
    restored_beam = xds.BEAM_FIT_PARAMS_SKY_RESTORED
    assert restored_beam.dims == (*psf.dims[:-1], "beam_params_label")
    assert restored_beam.attrs == {"type": "beam_fit_params_sky", "units": "rad"}
    for polarization in range(2):
        np.testing.assert_array_equal(restored_beam.values[:, :, polarization], applied)
    restored_group = xds.attrs["data_groups"]["restored"]
    assert restored_group["beam_fit_params_sky"] == "BEAM_FIT_PARAMS_SKY_RESTORED"


def test_without_a_target_and_without_a_fit_the_restored_beam_keeps_the_fit():
    """A plane of a call without any fit, as the cube imager restores a flagged
    channel, keeps its null fit for the driver to fill once every channel is
    written; the image is the residual."""
    xds = _target_inputs(np.float32, beams={(0, 0): (0.0, 0.0, 0.0)})
    restore_image(xds)
    np.testing.assert_array_equal(xds.BEAM_FIT_PARAMS_SKY_RESTORED.values, 0.0)
    np.testing.assert_array_equal(xds.SKY_RESTORED.values, xds.SKY_RESIDUAL.values)


def test_planes_without_a_fit_take_the_tclean_beam():
    """With no fit in any plane the given beam, tclean's circle of 1e-6 arcsec
    at 0 degrees, else the beams as they are; the beams themselves when every
    plane has a fit."""
    from astroviper.utils.io.planes_without_fit import (
        NO_FIT_BEAM,
        fill_planes_without_fit,
    )

    fitted = np.array([[[[2.0, 1.0, 0.1]], [[3.0, 2.0, 0.2]]]])
    assert fill_planes_without_fit(fitted, NO_FIT_BEAM) is fitted
    null = np.array([[[[0.0, 0.0, 0.0]], [[np.nan, np.nan, np.nan]]]])
    assert fill_planes_without_fit(null) is null
    np.testing.assert_array_equal(
        fill_planes_without_fit(null, NO_FIT_BEAM),
        np.broadcast_to(NO_FIT_BEAM, null.shape),
    )
    np.testing.assert_allclose(
        np.degrees(NO_FIT_BEAM) * [3600.0, 3600.0, 1.0], [1e-6, 1e-6, 0.0]
    )


def test_restores_to_two_targets_keep_the_beam_of_each_group():
    """A second restore into another group refuses to replace the beam the
    first group records unless it is given its own variable or overwrite."""
    xds = _target_inputs(np.float32)
    wide = [TARGET[0] * 1.5, TARGET[1] * 1.5, TARGET[2]]
    restore_image(
        xds,
        image_data_group_out_restore_name="restored_small",
        image_data_group_out_modified={"sky": "SKY_RESTORED_SMALL"},
        restoring_beam=TARGET,
        overwrite=False,
    )
    with pytest.raises(ValueError, match="BEAM_FIT_PARAMS_SKY_RESTORED"):
        restore_image(
            xds,
            image_data_group_out_restore_name="restored_large",
            image_data_group_out_modified={"sky": "SKY_RESTORED_LARGE"},
            restoring_beam=wide,
            overwrite=False,
        )
    restore_image(
        xds,
        image_data_group_out_restore_name="restored_large",
        image_data_group_out_modified={
            "sky": "SKY_RESTORED_LARGE",
            "beam_fit_params_sky": "BEAM_FIT_PARAMS_SKY_RESTORED_LARGE",
        },
        restoring_beam=wide,
        overwrite=False,
    )
    groups = xds.attrs["data_groups"]
    for group, target in (("restored_small", TARGET), ("restored_large", wide)):
        beam = xds[groups[group]["beam_fit_params_sky"]].values
        np.testing.assert_array_equal(beam, np.broadcast_to(target, beam.shape))
    assert (
        groups["restored_large"]["beam_fit_params_sky"]
        == "BEAM_FIT_PARAMS_SKY_RESTORED_LARGE"
    )


def test_a_second_restore_never_replaces_the_beam_another_group_records():
    """With overwrite, a restore to a target into another group would replace
    the beams that the first restore, without a target, applied to its sky."""
    xds = _target_inputs(np.float32)
    restore_image(xds)
    beam = xds.BEAM_FIT_PARAMS_SKY_RESTORED.values.copy()
    with pytest.raises(ValueError, match=r"of data group\(s\) \['restored'\]"):
        restore_image(
            xds,
            image_data_group_out_restore_name="restored_again",
            image_data_group_out_modified={"sky": "SKY_RESTORED_AGAIN"},
            restoring_beam=TARGET,
        )
    np.testing.assert_array_equal(xds.BEAM_FIT_PARAMS_SKY_RESTORED.values, beam)
    assert "restored_again" not in xds.attrs["data_groups"]
    # The group's own beam is replaced by a restore into the same group.
    restore_image(xds, restoring_beam=TARGET)
    restored_beam = xds.BEAM_FIT_PARAMS_SKY_RESTORED.values
    np.testing.assert_array_equal(
        restored_beam, np.broadcast_to(TARGET, restored_beam.shape)
    )


def test_restoring_beam_is_checked_on_a_direct_call():
    with pytest.raises(ValueError, match="common_beam"):
        restore_image(_target_inputs(np.float32), restoring_beam="common")


def test_restoring_beam_in_arcseconds_is_refused_on_a_direct_call():
    """[1.2, 1.0, 0.5] meant as arcseconds, on 64 x 64 pixels of 1 mrad: the
    target would contain every PSF beam and pass without a warning."""
    with pytest.raises(ValueError, match=r"not smaller than the image \(0.064"):
        restore_image(_target_inputs(np.float32), restoring_beam=[1.2, 1.0, 0.5])


def test_the_integrated_flux_is_that_of_the_model():
    """With pixels that are not square the beam would have another area."""
    pixel, major, minor = 1.0e-3, 9.0, 6.0
    xds = _make_restore_xds(
        beams={(0, 0): (major * pixel, minor * pixel, 0.6)}, dtype=np.float64
    )
    narrow = xds.assign_coords(m=xds.m / 2)
    restore_image(xds)
    beam_area = np.pi * major * minor / (4 * np.log(2))
    flux = xds["SKY_RESTORED"].sum(["l", "m"]) / beam_area
    np.testing.assert_allclose(flux, 1.0, rtol=1e-7)
    with pytest.raises(ValueError, match="square pixels, not pixels of 206.2"):
        restore_image(narrow)


@pytest.mark.parametrize("output", ["primary_beam_corrected", "both"])
def test_a_corrected_restore_to_a_target_refuses_a_cutoff_below_1e_3(output):
    """Accepted: the cutoff 1e-3, the apparent image alone and no target."""
    for limit in (0.0, 1e-4, np.nextafter(1e-3, 0.0)):
        with pytest.raises(ValueError, match="below 1e-3"):
            restore_image(
                _target_inputs(np.float32),
                restoration_output=output,
                restoring_beam=TARGET,
                primary_beam_limit=limit,
            )
        restore_image(
            _target_inputs(np.float32), restoring_beam=TARGET, primary_beam_limit=limit
        )
        restore_image(
            _target_inputs(np.float32),
            restoration_output=output,
            primary_beam_limit=limit,
        )
    restore_image(
        _target_inputs(np.float32),
        restoration_output=output,
        restoring_beam=TARGET,
        primary_beam_limit=1e-3,
    )


@pytest.mark.parametrize("fft_backend", ["numpy", "scipy", "pyfftw"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [64, 182, 200, 256])
def test_restore_transforms_with_three_workers_stay_within_rounding(
    n, dtype, fft_backend
):
    """The clean beam's transform, the convolution with it and the primary beam
    corrected plane with 3 workers give the bits of one under "pyfftw" (measured
    at these sizes) and "numpy" (one thread), and stay within 8 eps of the peak of
    one worker under "scipy", whose bits may depend on the workers at some of
    these sizes."""
    rng = np.random.default_rng(1)
    delta = 1e-6
    beam = np.array([4.0 * delta, 2.5 * delta, 0.4])
    plane = rng.standard_normal((n, n)).astype(dtype)
    primary_beam = np.linspace(0.05, 1.0, n * n).reshape(n, n).astype(dtype)

    def run(workers):
        kernel_ft = clean_beam_kernel_ft(beam, n, n, delta, dtype, workers, fft_backend)
        convolved = convolve_with_clean_beam(
            plane.copy(), kernel_ft, workers, fft_backend
        )
        corrected = primary_beam_corrected_plane(
            primary_beam,
            0.2,
            plane.copy(),
            plane.copy(),
            kernel_ft=kernel_ft,
            workers=workers,
            fft_backend=fft_backend,
        )
        return kernel_ft, convolved, corrected

    for one, three in zip(run(1), run(3), strict=True):
        if fft_backend != "scipy":
            np.testing.assert_array_equal(three, one)
            continue
        finite = np.isfinite(one)
        np.testing.assert_array_equal(np.isfinite(three), finite)
        bound = 8 * np.finfo(one.dtype).eps * np.abs(one[finite]).max()
        assert np.abs(three[finite] - one[finite]).max() <= bound


def _fft_backends_seen(monkeypatch):
    """(function, fft_backend) of every call of the FFT module's restore and mask
    forms, in call order."""
    from astroviper.processing_functions import fft

    seen = []
    for name in ("rfft2", "irfft2", "fft", "ifft", "rfft", "irfft", "set_workers"):
        real = getattr(fft, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            seen.append((_name, kwargs["fft_backend"]))
            return _real(*args, **kwargs)

        monkeypatch.setattr(fft, name, spy)
    return seen


@pytest.mark.parametrize("fft_backend", ["numpy", "pyfftw"])
@pytest.mark.parametrize("restoring_beam", [None, TARGET])
@pytest.mark.parametrize("output", OUTPUTS)
def test_the_restore_runs_every_transform_in_its_fft_backend(
    output, restoring_beam, fft_backend, monkeypatch
):
    """Every transform of restore_image, with and without a target beam and for
    each output, runs in the library of its fft_backend."""
    seen = _fft_backends_seen(monkeypatch)
    restore_image(
        _target_inputs(np.float32),
        restoration_output=output,
        restoring_beam=restoring_beam,
        fft_backend=fft_backend,
    )
    assert seen and {value for _, value in seen} == {fft_backend}


@pytest.mark.parametrize("fft_backend", ["numpy", "pyfftw"])
def test_the_primary_beam_corrected_plane_runs_in_its_fft_backend(
    fft_backend, monkeypatch
):
    n, delta = 64, 1e-3
    rng = np.random.default_rng(3)
    plane = rng.standard_normal((n, n)).astype(np.float32)
    primary_beam = np.linspace(0.05, 1.0, n * n).reshape(n, n).astype(np.float32)
    kernel_ft = clean_beam_kernel_ft(
        [4.0 * delta, 2.5 * delta, 0.4], n, n, delta, np.float32, 1, fft_backend
    )
    seen = _fft_backends_seen(monkeypatch)
    primary_beam_corrected_plane(
        primary_beam,
        0.2,
        plane.copy(),
        plane.copy(),
        kernel_ft=kernel_ft,
        workers=1,
        fft_backend=fft_backend,
    )
    assert seen and {value for _, value in seen} == {fft_backend}


@pytest.mark.parametrize("fft_backend", ["SciPy", "pyFFTW"])
def test_an_unknown_fft_backend_is_refused(fft_backend, monkeypatch):
    """The check block refuses it before any transform; a checked call at the
    module's first transform."""
    seen = _fft_backends_seen(monkeypatch)
    with pytest.raises(ValueError, match="fft_backend"):
        restore_image(_target_inputs(np.float32), fft_backend=fft_backend)
    assert seen == []
    with pytest.raises(ValueError, match="fft_backend"):
        restore_image(
            _target_inputs(np.float32), fft_backend=fft_backend, input_checked=True
        )
    assert seen == [("rfft2", fft_backend)]
