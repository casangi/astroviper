"""The Taylor terms of a continuum image as the sections of its report take them.

A continuum image has Taylor terms in the place of channels
(:mod:`~astroviper.processing_functions.image_analysis.taylor_terms`): its report has the
sections of the other imaging reports with the axis ``taylor_term``
(:mod:`~astroviper.distributed_applications.imaging.reports_generation.run_images`).
"""

from __future__ import annotations

from functools import cached_property
from typing import NamedTuple

import numpy as np

from astroviper.distributed_applications.imaging.reports_generation.known_sky_report import (
    KnownSkyComparison,
)

# The images of a continuum store under the names that the sections know.
_NAMES = {
    "SKY_RESTORED_FLAT_SKY": "SKY_RESTORED_PRIMARY_BEAM_CORRECTED",
    "SKY_RESTORED_FLAT_NOISE": "SKY_RESTORED",
}
# Those that they take as they are.
_SAME_NAMES = (
    "SKY_MODEL",
    "PRIMARY_BEAM_TAYLOR",
    "ALPHA",
    "ALPHA_ERROR",
    "BETA",
    "MASK",
    "BEAM_FIT_PARAMS_SKY_RESTORED",
)
_AXES = ("time", "taylor_term", "polarization", "l", "m")
# Those that have statistics.
_IMAGES_WITH_STATISTICS = (
    "SKY_RESTORED_PRIMARY_BEAM_CORRECTED",
    "SKY_RESTORED",
    "SKY_RESIDUAL",
    "SKY_MODEL",
)
# The radii at which the primary beams of the channels are calculated; between them they
# are interpolated.
_N_RADII = 4096
# The spectral index is given where Taylor term 0 is brighter than so many times its noise,
# and where the error of the index is not larger than this: channels that lie close together
# say nothing about it.
INDEX_TIMES_NOISE = 10.0
LARGEST_INDEX_ERROR = 1.0


class ContinuumChannels(NamedTuple):
    """The channels of a continuum image.

    Attributes
    ----------
    frequency : numpy.ndarray, [n_frequency]
        Hz.
    weights : numpy.ndarray, [n_frequency, n_stokes]
        Sums of the imaging weights.
    noise : numpy.ndarray, [n_frequency, n_stokes]
        Noise of the image of each channel that the weights give, in Jy/beam.
    are_recorded : bool
        Whether the run recorded the weights and the noise. If not, the weights are those
        that the point spread functions allow, the noise is that of natural weights, and
        both have no unit.
    continuum_mode : str
        ``"mvc"`` or ``"mfs"``.
    mvc_model_update_approximation : str
    image_params : dict
        Those of the run with its primary beam
        (:func:`~astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam.resolve_continuum_primary_beam`).
    """

    frequency: np.ndarray
    weights: np.ndarray
    noise: np.ndarray
    are_recorded: bool
    continuum_mode: str
    mvc_model_update_approximation: str
    image_params: dict

    @property
    def reference_frequency(self):
        """In Hz."""
        return float(self.image_params["reference_frequency"])

    @property
    def n_taylor_terms(self):
        return int(self.image_params["n_taylor_terms"])

    @property
    def x(self):
        """The variable of the Taylor terms at each channel."""
        from astroviper.processing_functions.image_analysis.taylor_terms import (
            taylor_variable,
        )

        return taylor_variable(self.frequency, self.reference_frequency)

    @property
    def fits_each_pixel(self):
        """Whether the terms are fitted at each pixel with the primary beams of the
        channels as weights, so that their noise changes with the place."""
        return (
            self.continuum_mode == "mvc"
            and self.mvc_model_update_approximation == "local_beam_moments"
        )

    def primary_beam(self, distance):
        """The primary beam of the channels at some distances from its centre in radians,
        ``[n_frequency, n_distance]``."""
        from astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam import (
            continuum_primary_beam_image,
        )

        return continuum_primary_beam_image(
            self.image_params, distance, np.zeros(1), self.frequency
        )[:, :, 0]


def continuum_channels(return_dict, parameters, image_params, image):
    """The channels of a run (:class:`ContinuumChannels`).

    Parameters
    ----------
    return_dict : dict
        Of the run. Its entry ``"weight_statistics"`` holds the weights of the channels, if
        the run had a report.
    parameters : dict
        The arguments of the run.
    image_params : dict
        Those of the run with its primary beam.
    image : xarray.Dataset
        The image of the run.
    """
    from astroviper.processing_functions.image_analysis.taylor_terms import (
        channel_weights_of_moments,
        taylor_variable,
    )

    stokes = [str(label) for label in image["polarization"].values]
    frequency = np.atleast_1d(np.asarray(image_params["frequency_coords"], np.float64))
    recorded = return_dict.get("weight_statistics")
    if recorded is not None:
        recorded = recorded.sel(polarization=stokes).transpose(
            "frequency", "polarization"
        )
        frequency = np.asarray(recorded["frequency"].values, dtype=np.float64)
        weights = np.nan_to_num(recorded["SUM_OF_WEIGHTS"].values)
        noise = recorded["SENSITIVITY"].values
    else:
        moments = np.zeros((1, len(stokes)))
        moments[0] = 1.0
        if "POINT_SPREAD_FUNCTION" in image:
            centre = image["POINT_SPREAD_FUNCTION"].isel(
                time=0, l=image.sizes["l"] // 2, m=image.sizes["m"] // 2
            )
            moments = centre.transpose("psf_taylor_order", "polarization").values
        x = taylor_variable(frequency, image_params["reference_frequency"])
        weights = np.stack(
            [channel_weights_of_moments(of_plane, x) for of_plane in moments.T], axis=1
        )
        noise = np.sqrt(
            np.divide(1.0, weights, out=np.zeros_like(weights), where=weights > 0)
        )
    return ContinuumChannels(
        frequency,
        weights,
        noise,
        recorded is not None,
        parameters.get("continuum_mode", "mvc"),
        parameters.get("mvc_model_update_approximation", "local_beam_moments"),
        image_params,
    )


def taylor_images(image, deconvolver, primary_beam_limit, continuum_mode):
    """The images of a continuum run as one dataset for the sections of a report.

    The variables have the names of those of a cube, and the axis ``taylor_term`` in the
    place of ``frequency``; what is the same for all terms, such as the beam, does not have
    it.

    Parameters
    ----------
    image : xarray.Dataset
        ``return_dict["image"]`` of the run, or its opened image store.
    deconvolver : str
        That of the run.
    primary_beam_limit : float
    continuum_mode : {"mvc", "mfs"}

    Returns
    -------
    xarray.Dataset
        ``SKY_RESIDUAL`` is the residual that the restored image holds
        (``prepare_restoration`` of the deconvolver), not the right-hand sides of the
        equations of the Taylor terms, which the run writes under this name; without the
        point spread function it is not known and left out. An MVC image has no residual
        where the primary beam is not above its limit: it is NaN there.
    """
    from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
        DECONVOLVERS,
    )

    names = [name for name in (*_NAMES, *_SAME_NAMES) if name in image]
    images = image[names].rename(
        {name: _NAMES[name] for name in names if name in _NAMES}
    )
    axes = {name: image[name] for name in _AXES}
    images = images.assign_coords({**axes, "frequency": reference_frequency_of(image)})
    if "PRIMARY_BEAM" in image:
        images["PRIMARY_BEAM"] = image["PRIMARY_BEAM"].isel(frequency=0, drop=True)
    beams = "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
    if beams in image:
        of_beams = image[beams]
        if "beam_params_label" not in of_beams.dims:
            of_beams = of_beams.rename(beam_params="beam_params_label")
        images[beams] = of_beams.assign_coords(
            beam_params_label=["major", "minor", "pa"]
        )
    if "POINT_SPREAD_FUNCTION" in image:
        psf = image["POINT_SPREAD_FUNCTION"]
        images["POINT_SPREAD_FUNCTION"] = psf.isel(psf_taylor_order=0, drop=True)
        if "SKY_RESIDUAL" in image:
            residual = DECONVOLVERS[deconvolver].prepare_restoration(
                image["SKY_RESIDUAL"], psf
            )
            images["SKY_RESIDUAL"] = residual
    if continuum_mode == "mvc" and "PRIMARY_BEAM" in images:
        inside = images["PRIMARY_BEAM"] > primary_beam_limit
        for name in ("SKY_RESIDUAL", "SKY_RESTORED"):
            if name in images:
                images[name] = images[name].where(inside)
    return images


def statistics_of_taylor_images(images, primary_beam_limit, noise=None):
    """The statistics of the images of all Taylor terms, as a cube run records those of its
    channels.

    Parameters
    ----------
    images : xarray.Dataset
        From :func:`taylor_images`.
    primary_beam_limit : float
    noise : TaylorNoise, optional
        Gives ``mad_sigma`` of the residual, the noise in the centre of the primary beam,
        and ``sensitivity``, that which the weights give, if the run recorded them.

    Returns
    -------
    dict
        ``{image variable key: statistics}`` of
        :func:`~astroviper.processing_functions.image_analysis.plane_statistics.calculate_plane_statistics`,
        with the dimensions ``(time, taylor_term, polarization)``.
    """
    names = [name for name in _IMAGES_WITH_STATISTICS if name in images]
    if not names:
        return {}
    planes = images[names].rename(taylor_term="channel")
    if "PRIMARY_BEAM" in images:
        level = images["PRIMARY_BEAM"].expand_dims(channel=planes.sizes["channel"])
        planes["PRIMARY_BEAM"] = level
    statistics = _plane_statistics(planes, names, primary_beam_limit)
    statistics = {
        key: found.rename(frequency="taylor_term") for key, found in statistics.items()
    }
    if noise is not None:
        residual = statistics["sky_residual"]
        residual["mad_sigma"] = noise.levels.drop_vars(["taylor_term", "polarization"])
        if noise.channels.are_recorded:
            calculated = np.sqrt(np.diagonal(noise.calculated, axis1=1, axis2=2))
            residual["sensitivity"] = (noise.levels.dims, calculated.T[None])
    return statistics


def statistics_of_the_deconvolution(image, primary_beam_limit, continuum_mode):
    """The statistics of the residual that the deconvolution works on, that of Taylor term
    0 as the run writes it, as a cube run with one channel records them.

    Parameters
    ----------
    image : xarray.Dataset
        ``return_dict["image"]`` of the run, or its opened image store.
    primary_beam_limit : float
    continuum_mode : {"mvc", "mfs"}

    Returns
    -------
    dict
        With the key ``"sky_residual"`` and the dimensions ``(time, frequency,
        polarization)``.
    """
    planes = image[["SKY_RESIDUAL"]].isel(taylor_term=[0]).drop_vars("taylor_term")
    planes = planes.rename_dims(taylor_term="channel")
    if "PRIMARY_BEAM" in image:
        level = image["PRIMARY_BEAM"].drop_vars("frequency")
        planes["PRIMARY_BEAM"] = level.rename(frequency="channel")
        if continuum_mode == "mvc":
            # An MVC image has no residual where the primary beam is not above its limit.
            planes["SKY_RESIDUAL"] = planes["SKY_RESIDUAL"].where(
                planes["PRIMARY_BEAM"] > primary_beam_limit
            )
    statistics = _plane_statistics(planes, ["SKY_RESIDUAL"], primary_beam_limit)
    frequency = [reference_frequency_of(image)]
    return {
        key: found.assign_coords(frequency=frequency)
        for key, found in statistics.items()
    }


def _plane_statistics(planes, names, primary_beam_limit):
    """The statistics of some images with the dimension ``channel``, which are those of a
    cube with the dimension ``frequency``."""
    from astroviper.processing_functions.image_analysis.plane_statistics import (
        calculate_plane_statistics,
    )

    cube = planes.drop_vars(["frequency", "channel"], errors="ignore")
    cube = cube.rename_dims(channel="frequency").transpose(
        "time", "frequency", "polarization", "l", "m"
    )
    return calculate_plane_statistics(
        cube.compute(),
        [name.lower() for name in names],
        primary_beam_limit=primary_beam_limit,
    )


def reference_frequency_of(image):
    """The reference frequency (Hz) of a continuum image."""
    if image.sizes.get("frequency") == 1:
        return float(image["frequency"].values[0])
    for owner in (image, *image.data_vars.values()):
        if "reference_frequency" in owner.attrs:
            return float(owner.attrs["reference_frequency"])
    return np.nan


class TaylorNoise:
    """The noise of the Taylor terms of an image.

    The robust rms of the residual gives the noise of each term. How the noises of two
    terms depend on each other, and how the noise of an MVC image changes with the place,
    follows from the weights and the primary beams of the channels
    (:func:`~astroviper.processing_functions.image_analysis.taylor_terms.taylor_noise_covariance`).

    Parameters
    ----------
    images : xarray.Dataset
        From :func:`taylor_images`, with ``SKY_RESIDUAL``.
    channels : ContinuumChannels
    primary_beam_limit : float

    Attributes
    ----------
    levels : xarray.DataArray
        The noise of each term in Jy/beam, for an MVC image in the centre of the primary
        beam, with the dimensions ``(time, taylor_term, polarization)``.
    calculated : numpy.ndarray, [n_stokes, n_taylor_terms, n_taylor_terms]
        The covariance that the weights give there, in (Jy/beam)**2 if the run recorded
        them.
    """

    def __init__(self, images, channels, primary_beam_limit):
        import xarray as xr

        from astroviper.processing_functions.image_analysis.taylor_terms import (
            taylor_noise_covariance,
        )

        self.images = images.isel(time=0)
        self.channels = channels
        self.primary_beam_limit = primary_beam_limit
        self.stokes = [str(label) for label in images["polarization"].values]
        self.calculated = np.stack(
            [
                taylor_noise_covariance(
                    weights, noise, channels.x, channels.n_taylor_terms
                )
                for weights, noise in zip(
                    channels.weights.T, channels.noise.T, strict=True
                )
            ]
        )
        self._profiles = {}
        terms = images["taylor_term"].values
        self.levels = xr.DataArray(
            [
                [
                    [
                        _robust_rms(self.flat_residual(term, index))
                        for index in range(len(self.stokes))
                    ]
                    for term in range(len(terms))
                ]
            ],
            dims=("time", "taylor_term", "polarization"),
            coords={"taylor_term": terms, "polarization": self.stokes},
        )

    def flat_residual(self, term, index):
        """The residual of a term and of the Stokes plane ``index``, divided by the noise
        that it has at each pixel as a part of that in the centre; NaN where the primary
        beam is not above the limit."""
        plane = self.images["SKY_RESIDUAL"].isel(taylor_term=term, polarization=index)
        plane = plane.transpose("l", "m").values
        if "PRIMARY_BEAM" not in self.images:
            return plane
        with np.errstate(invalid="ignore"):
            return self._inside(plane) / np.sqrt(self._shape(term, term, index))

    def covariance(self, term, other, stokes, corrected):
        """The covariance of the noise of two Taylor terms in (Jy/beam)**2; that of a term
        with itself is the square of its noise.

        Parameters
        ----------
        term, other : int
        stokes : list of str
            The mean of these planes is given.
        corrected : bool
            Of the image that is corrected for the primary beam.

        Returns
        -------
        float or numpy.ndarray, [n_l, n_m]
            NaN at the pixels where the image has no value.
        """
        has_beam = "PRIMARY_BEAM" in self.images
        if not corrected or not has_beam:
            covariance = self._apparent(term, other, stokes)
            return self._inside(covariance) if np.ndim(covariance) else covariance
        if self.channels.continuum_mode == "mfs" and (
            "PRIMARY_BEAM_TAYLOR" in self.images
        ):
            from astroviper.processing_functions.image_analysis.taylor_terms import (
                covariance_after_beam_division,
            )

            terms = range(self.channels.n_taylor_terms)
            apparent = [[self._apparent(i, j, stokes) for j in terms] for i in terms]
            beam = self.images["PRIMARY_BEAM_TAYLOR"].isel(polarization=0)
            beam = beam.transpose("taylor_term", "l", "m").values
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                covariance = covariance_after_beam_division(apparent, beam, term, other)
            # The division has a result down to the limit of its own beam, term 0.
            return np.where(beam[0] >= self.primary_beam_limit, covariance, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            covariance = self._apparent(term, other, stokes) / self._primary_beam() ** 2
        return self._inside(covariance)

    def _inside(self, values):
        """Values at the pixels, NaN where the primary beam is not above its limit."""
        return np.where(self._primary_beam() > self.primary_beam_limit, values, np.nan)

    def _apparent(self, term, other, stokes):
        """The covariance for the image that is not corrected for the primary beam."""
        levels = self.levels.isel(time=0).sel(polarization=stokes)
        levels = np.sqrt((levels**2).mean("polarization")).values
        index = self.stokes.index(stokes[0])
        return levels[term] * levels[other] * self._shape(term, other, index)

    def _primary_beam(self):
        level = self.images["PRIMARY_BEAM"].isel(polarization=0)
        return level.transpose("l", "m").values

    def _shape(self, term, other, index):
        """The covariance of two terms of the image that is not corrected for the primary
        beam, with the noise of each term in the centre as its unit: a number, but for an
        MVC image that has a fit at each pixel."""
        unit = np.sqrt(
            self.calculated[index][term, term] * self.calculated[index][other, other]
        )
        if not self.channels.fits_each_pixel or "PRIMARY_BEAM" not in self.images:
            return self.calculated[index][term, other] / unit
        radii, covariance = self._profile(index)
        at_pixels = np.interp(self._distance(), radii, covariance[:, term, other])
        return at_pixels / unit * self._primary_beam() ** 2

    def _distance(self):
        """The distance of the pixels from the centre of the primary beam in radians."""
        return np.hypot(self.images["l"].values[:, None], self.images["m"].values)

    def _profile(self, index):
        """The covariance ``[n_radius, n_terms, n_terms]`` of the terms of the sky against
        the distance from the centre of the primary beam."""
        from astroviper.processing_functions.image_analysis.taylor_terms import (
            taylor_noise_covariance,
        )

        if index not in self._profiles:
            distance = self._distance()[self._primary_beam() > self.primary_beam_limit]
            radii = np.linspace(0.0, distance.max(initial=0.0), _N_RADII)
            self._profiles[index] = (
                radii,
                taylor_noise_covariance(
                    self.channels.weights[:, index],
                    self.channels.noise[:, index],
                    self.channels.x,
                    self.channels.n_taylor_terms,
                    self.channels.primary_beam(radii),
                ),
            )
        return self._profiles[index]


class KnownTaylorTerms(KnownSkyComparison):
    """The Taylor terms of a continuum image against those of the known sky.

    The terms of the known sky are those that a perfect image has
    (:func:`~astroviper.processing_functions.image_analysis.taylor_terms.known_sky_taylor_terms`).
    The errors of all terms are parts of the peak of term 0.

    Parameters
    ----------
    img_xds : xarray.Dataset
        From :func:`taylor_images`.
    known_sky_image : str
        With a plane for each frequency, or one for all.
    channels : ContinuumChannels
    **options
        Those of
        :class:`~astroviper.distributed_applications.imaging.reports_generation.known_sky_report.KnownSkyComparison`.
    """

    def __init__(self, img_xds, known_sky_image, channels, **options):
        self.channels = channels
        self.peak = None
        super().__init__(img_xds, known_sky_image, **options)
        if self.statistics is not None and self.n_channels > 1:
            left = self.terms.remainder[self.first_plane]
            brightest = np.abs(self.terms.values[0, self.first_plane]).max(initial=0.0)
            self.notes.append(_what_the_polynomial_leaves(left, brightest))

    @property
    def frequency_of_the_channels(self):
        return self.channels.frequency

    @property
    def known_sky_text(self):
        n_channels = len(self.channels.frequency)
        times_beam = "PRIMARY_BEAM" in self.images and not self.corrected
        if self.channels.continuum_mode == "mfs":
            what = "true sky times the primary beam" if times_beam else "true sky"
            weights = "with the weights of the channels"
        else:
            what = "true sky"
            weights = "with the weights of the channels and of their primary beams"
        if self.n_channels == 1:
            text = (
                f"One Taylor term cannot describe a spectrum: it is compared with the "
                f"mean of the {what} at the frequencies of the {n_channels} channels, "
                f"{weights}, as in the deconvolution."
            )
            they_are = "It is"
        else:
            text = (
                f"The true Taylor terms are the polynomial of {self.n_channels} terms "
                f"that is nearest to the spectrum of the {what} at the frequencies of the "
                f"{n_channels} channels, {weights}, as in the deconvolution."
            )
            they_are = "They are"
        if times_beam and self.channels.continuum_mode == "mvc":
            text += f" {they_are} multiplied by the mean primary beam of the channels."
        return f"{text} {they_are} convolved with the restoring beam."

    @cached_property
    def terms(self):
        """The terms of the known sky
        (:class:`~astroviper.processing_functions.image_analysis.taylor_terms.SkyTaylorTerms`)."""
        from astroviper.processing_functions.image_analysis.taylor_terms import (
            known_sky_taylor_terms,
        )

        radii = np.linspace(
            0.0, np.hypot(*(np.abs(a).max() for a in (self.l, self.m))), _N_RADII
        )
        beams = self.channels.primary_beam(radii)

        def primary_beam_at(channel, pixels):
            distance = np.hypot(self.l[pixels[0]], self.m[pixels[1]])
            return np.interp(distance, radii, beams[channel])

        return known_sky_taylor_terms(
            lambda channel: self.plane_of_the_known_sky(channel).values,
            primary_beam_at,
            self.channels.frequency,
            self.channels.weights,
            reference_frequency=self.channels.reference_frequency,
            n_taylor_terms=self.n_channels,
            continuum_mode=self.channels.continuum_mode,
            apparent=not self.corrected,
            mvc_model_update_approximation=self.channels.mvc_model_update_approximation,
            primary_beam_limit=self.primary_beam_limit,
        )

    def known_sky_plane(self, channel, stokes=None):
        import xarray as xr

        planes = xr.DataArray(
            self.terms.planes(channel),
            dims=("polarization", "l", "m"),
            coords={"polarization": self.stokes, "l": self.l, "m": self.m},
        )
        return planes if stokes is None else planes.sel(polarization=stokes)

    def compare(self, channel, stokes=None, **options):
        # The terms of an MFS image and those of the known sky hold the same power of the
        # primary beam already.
        is_mvc = self.channels.continuum_mode == "mvc"
        comparison = super().compare(
            channel, stokes, peak=self.peak, apply_primary_beam=is_mvc, **options
        )
        if self.peak is None:
            # Of all planes of term 0, which are compared first.
            self.peak = float(comparison["PEAK"])
        return comparison

    def level_of_known_sky(self, channel):
        if self.channels.continuum_mode == "mfs":
            return None
        return super().level_of_known_sky(channel)

    def _choose_images(self):
        if not super()._choose_images():
            return False
        if self.channels.continuum_mode == "mfs" and self.corrected:
            self._correct_the_model()
        return True

    def _correct_the_model(self):
        """Divide the model of an MFS image by the polynomial of the primary beam, as the
        restore divides the image."""
        from astroviper.processing_functions.imaging.imaging_conclude.restore import (
            divide_taylor_polynomials,
        )

        if "SKY_MODEL" not in self.images:
            return
        self.images = self.images.drop_vars("SKY_MODEL")
        if "PRIMARY_BEAM_TAYLOR" in self.img_xds:
            corrected = divide_taylor_polynomials(
                self.img_xds["SKY_MODEL"],
                self.img_xds["PRIMARY_BEAM_TAYLOR"],
                self.primary_beam_limit,
                outside_value=0.0,
            )
            self.images["SKY_MODEL"] = corrected.isel(time=0)

    def _choose_channels(self):
        self.brightest = self.worst = 0
        self.bright = np.ones(self.statistics.sizes[self.axis], dtype=bool)

    def _channel_of_the_flux(self):
        distance = np.abs(self.channels.frequency - self.channels.reference_frequency)
        return int(np.argmin(distance))


def _what_the_polynomial_leaves(left, brightest):
    """The note on how well the Taylor terms can describe the known sky, in Jy/pixel."""
    from astroviper.distributed_applications.reports.figure_style import part_text

    part = left / brightest if brightest else 0.0
    return (
        "The spectra of the true sky are not exactly polynomials: the true Taylor terms "
        f"leave at most {part_text(part)} of its brightest pixel (the rms over the "
        "channels). This is no error of the image, and not in F."
    )


class SpectralIndex:
    """The spectral index of a Taylor image, Taylor term 1 divided by term 0, and its
    error from the noise.

    Parameters
    ----------
    terms : list of numpy.ndarray
        The Taylor terms 0 and 1 of one Stokes plane in Jy/beam, at some pixels.
    noise : TaylorNoise
        Of the image.
    stokes : str
        The Stokes plane.
    corrected : bool
        Whether the terms are corrected for the primary beam.
    pixels : tuple, optional
        Which pixels ``(l, m)`` of the image these are, two slices or two arrays of
        numbers; all of them by default.

    Attributes
    ----------
    value, error : numpy.ndarray
        The index and one standard deviation of it, with the shape of the terms; NaN where
        term 0 is not brighter than :data:`INDEX_TIMES_NOISE` times its noise, or where
        the error is above :data:`LARGEST_INDEX_ERROR`.
    why_unknown : str
        If no pixel has an index: why, a sentence. Else empty.
    """

    def __init__(self, terms, noise, stokes, corrected, pixels=(slice(None),) * 2):
        from astroviper.distributed_applications.reports.figure_style import (
            number_text,
            part_text,
        )
        from astroviper.processing_functions.image_analysis.taylor_terms import (
            spectral_index_error,
        )

        def covariance(term, other):
            of_image = noise.covariance(term, other, [stokes], corrected)
            return of_image[pixels] if np.ndim(of_image) else of_image

        both = covariance(0, 1)
        matrix = [[covariance(0, 0), both], [both, covariance(1, 1)]]
        with np.errstate(divide="ignore", invalid="ignore"):
            is_bright = terms[0] > INDEX_TIMES_NOISE * np.sqrt(matrix[0][0])
            error = np.where(is_bright, spectral_index_error(*terms, matrix), np.nan)
            is_known = error <= LARGEST_INDEX_ERROR
            self.value = np.where(is_known, terms[1] / terms[0], np.nan)
        self.error = np.where(is_known, error, np.nan)
        self.why_unknown = ""
        if not is_bright.any():
            self.why_unknown = "No source is bright enough for a spectral index."
        elif not is_known.any():
            band = np.ptp(noise.channels.x)
            self.why_unknown = (
                "The channels lie too close together for a spectral index: they cover "
                f"{part_text(band)} of the reference frequency, and the error of the "
                f"index is at least {number_text(np.nanmin(error), 2)}."
            )

    def columns(self, places):
        """The index at the pixels ``places [n, 2]``, a column for the table of the
        sources."""
        from astroviper.distributed_applications.imaging.reports_generation.imaging_report import (
            with_noise,
        )

        pixels = tuple(np.asarray(places).T)
        numbers = zip(self.value[pixels], self.error[pixels], strict=True)
        return {"spectral index": [with_noise(*number) for number in numbers]}


def _robust_rms(plane):
    """The robust rms of the finite pixels of a plane."""
    import xarray as xr

    from astroviper.processing_functions.image_analysis.statistics import (
        create_statistics_state,
        statistics_mad_sigma,
    )

    state = create_statistics_state(
        xr.DataArray(plane, dims=("l", "m")), ("l", "m"), statistics=("mad_sigma",)
    )
    return float(statistics_mad_sigma(state))
