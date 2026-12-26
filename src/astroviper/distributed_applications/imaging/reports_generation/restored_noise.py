"""The noise of the restored image of a run that got a ``restoring_beam``."""

from __future__ import annotations

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    robust_rms,
)

_FITTED_BEAMS = "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"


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
    """

    def __init__(
        self, img_xds, restoring_beam, *, fft_backend, processing_function_threads
    ):
        from astroviper.processing_functions.image_analysis.common_beam import (
            correcting_covariance,
        )

        self.images = img_xds.isel(time=0)
        self.stokes = [str(label) for label in img_xds["polarization"].values]
        self.axis = "frequency" if "frequency" in img_xds.dims else "taylor_term"
        self.restoring_beam = np.asarray(restoring_beam, dtype=np.float64)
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
            return (
                "the beam fits of the point spread function "
                "(beam_fit_params_point_spread_function)"
            )
        if self._is_changed[channel] and "SKY_RESIDUAL" not in self.images:
            return "the residual (sky_residual)"
        return ""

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
            self._levels[channel, stokes] = robust_rms(residual)
        return self._levels[channel, stokes]
