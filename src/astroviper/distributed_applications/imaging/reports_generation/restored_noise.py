"""The noise of the restored image of a run that got a ``restoring_beam``."""

from __future__ import annotations

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    robust_rms,
)

_FITTED_BEAMS = "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
# The beam is fitted to pixels that are not farther than this from the centre of a point
# spread function.
_PIXELS_OF_THE_FIT = 64


def with_fitted_beams(
    img_xds, fitting_method="astroviper", processing_function_threads=1
):
    """The images of a run with the beams of its point spread functions.

    A run that makes no report does not keep these fits. They are then made here of the
    point spread functions that it kept, as the imager makes them
    (:func:`~astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit.point_spread_function_gaussian_fit`),
    one channel after the other.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The opened images of a cube or of Taylor terms. Not changed.
    fitting_method : {"astroviper", "casa"}, optional
        The ``psf_fitting_method`` of the run.
    processing_function_threads : int, optional
        Threads of the fits.

    Returns
    -------
    xarray.Dataset
        ``img_xds`` itself if it has the fits, or no point spread function.
    """
    from astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit import (
        point_spread_function_gaussian_fit,
    )

    if _FITTED_BEAMS in img_xds or "POINT_SPREAD_FUNCTION" not in img_xds:
        return img_xds
    near = {
        axis: slice(
            max(0, img_xds.sizes[axis] // 2 - _PIXELS_OF_THE_FIT),
            img_xds.sizes[axis] // 2 + _PIXELS_OF_THE_FIT,
        )
        for axis in ("l", "m")
    }
    psf = img_xds["POINT_SPREAD_FUNCTION"].isel(near)
    # All Taylor terms have one point spread function.
    axes = [axis for axis in ("time", "frequency", "polarization") if axis in psf.dims]
    if "frequency" not in axes:
        psf = psf.drop_vars("frequency", errors="ignore").expand_dims("frequency")
    psf = psf.transpose("time", "frequency", "polarization", "l", "m")
    beams = np.empty((*psf.shape[:3], 3))
    for time, channel in np.ndindex(beams.shape[:2]):
        fitted = psf[time : time + 1, channel : channel + 1].load().to_dataset()
        fitted.attrs["data_groups"] = {
            "image": {"point_spread_function": "POINT_SPREAD_FUNCTION"}
        }
        point_spread_function_gaussian_fit(
            fitted,
            fitting_method=fitting_method,
            processing_function_threads=processing_function_threads,
            input_checked=True,
        )
        beams[time, channel] = fitted[_FITTED_BEAMS].values[0, 0]
    if "frequency" not in axes:
        beams = beams[:, 0]
    return img_xds.assign({_FITTED_BEAMS: ((*axes, "beam_params_label"), beams)})


class RestoredNoise:
    """The noise of the restored image of a run that got a ``restoring_beam``.

    The restoration takes the residual of each channel from the beam of its point spread
    function to this beam before it adds it to the model. The restored image then has
    another noise than the residual that the run writes, often a much larger one. This
    noise is measured: the function that restores the image
    (:func:`~astroviper.processing_functions.imaging.imaging_conclude.restore.restore_image_arrays`)
    makes the restored image of the residual alone, and its robust rms is the noise.

    Without a ``restoring_beam`` both images have the same noise, and this class is not
    needed. It is a class because the opened images, the beams and the noises that were
    measured on them belong together: each noise is measured once.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The images of the run as
        :class:`~astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages`
        takes them: ``SKY_RESIDUAL`` and ``BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION``, if the
        run kept them.
    restoring_beam : array_like, [3]
        ``[major, minor, position angle]`` in radians, as the run got it.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library of the convolutions.
    processing_function_threads : int
        Threads of the FFTs.
    primary_beam_limit : float, optional
        For the images of a run with beam models of the antennas, which have noise only
        where the primary beam is at least this
        (:func:`~astroviper.processing_functions.image_analysis.make_mask.primary_beam_support`).
        By default all pixels have it.
    """

    def __init__(
        self,
        img_xds,
        restoring_beam,
        *,
        fft_backend,
        processing_function_threads,
        primary_beam_limit=None,
    ):
        from astroviper.processing_functions.image_analysis.common_beam import (
            correcting_covariance,
        )

        self.images = img_xds.isel(time=0)
        self.stokes = [str(label) for label in img_xds["polarization"].values]
        self.axis = "frequency" if "frequency" in img_xds.dims else "taylor_term"
        self.restoring_beam = np.asarray(restoring_beam, dtype=np.float64)
        self.primary_beam_limit = primary_beam_limit
        self.cell_size = abs(float(img_xds["l"][1] - img_xds["l"][0]))
        self.fft = {
            "fft_backend": fft_backend,
            "processing_function_threads": processing_function_threads,
        }
        self._beams = None
        if _FITTED_BEAMS in img_xds:
            # The restoration takes the beam of the first polarization for all planes. All
            # Taylor terms have the same beam.
            beams = self.images[_FITTED_BEAMS].isel(polarization=0).values
            self._beams = np.broadcast_to(beams, (img_xds.sizes[self.axis], 3))
            covariance, _, state = correcting_covariance(
                self._beams, self.restoring_beam
            )
            self._is_changed = (state == "contained") & covariance.any(axis=(1, 2))
        # {(channel, Stokes plane): noise}
        self._levels = {}

    def beam_of_residual(self, channel):
        """The beam ``[major, minor, position angle]`` in radians of the residual of a
        channel, if the restoration took the residual from it to the restoring beam;
        ``None`` if the restored image holds the residual as it is: both beams are the
        same, the restoring beam does not contain that of the channel, or this is not
        known.

        Parameters
        ----------
        channel : int
        """
        if self._beams is None or not self._is_changed[channel]:
            return None
        return self._beams[channel]

    def why_unknown(self, channel):
        """What the run would have to keep for the noise of the restored image of a
        channel, in words; ``""`` if the noise is known.

        Parameters
        ----------
        channel : int
        """
        if self._beams is None:
            return "the point spread function (point_spread_function) or its beam fits"
        if self._is_changed[channel] and "SKY_RESIDUAL" not in self.images:
            return "the residual (sky_residual)"
        noise_ends = self.primary_beam_limit is not None
        if self._is_changed[channel] and noise_ends and not self._has_primary_beam:
            return "the primary beam (primary_beam)"
        return ""

    @property
    def _has_primary_beam(self):
        return "PRIMARY_BEAM" in self.images

    def _pixels_with_noise(self, channel):
        """The pixels of a channel that have noise, ``None`` for all of them."""
        from astroviper.processing_functions.image_analysis.make_mask import (
            primary_beam_support,
        )

        if self.primary_beam_limit is None:
            return None
        level = self.images["PRIMARY_BEAM"].isel(polarization=0)
        level = level.isel({self.axis: channel}, missing_dims="ignore")
        level = level.transpose("l", "m").values
        return primary_beam_support(level, self.primary_beam_limit)

    def residual(self, channel, index):
        """The plane ``index`` of the residual of a channel ``[n_l, n_m]`` in Jy/beam at
        the restoring beam, as the restored image holds it.

        Parameters
        ----------
        channel : int
        index : int
        """
        from astroviper.processing_functions.imaging.imaging_conclude.restore import (
            restore_image_arrays,
        )

        plane = self.images["SKY_RESIDUAL"].isel({self.axis: channel})
        plane = plane.isel(polarization=index).transpose("l", "m").values
        beam = self.beam_of_residual(channel)
        if beam is None:
            return plane
        residual = plane[None, None, None]
        restored, _ = restore_image_arrays(
            residual,
            np.zeros_like(residual),  # the model
            beam[None, None, None],
            self.cell_size,
            restoring_beam=self.restoring_beam,
            **self.fft,
        )
        return restored["apparent"][0, 0, 0]

    def level(self, channel, stokes):
        """The noise in Jy/beam of the plane ``stokes`` of a restored channel, before the
        correction for the primary beam.

        Parameters
        ----------
        channel : int
        stokes : str
        """
        if (channel, stokes) not in self._levels:
            residual = self.residual(channel, self.stokes.index(stokes))
            pixels = self._pixels_with_noise(channel)
            self._levels[channel, stokes] = robust_rms(residual, pixels)
        return self._levels[channel, stokes]
